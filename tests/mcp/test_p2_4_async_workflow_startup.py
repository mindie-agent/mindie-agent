# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression tests for P2-4: async MCP `mindie_workflow` start startup validation, redaction, and handoff."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from textwrap import dedent
from typing import Any

import pytest
from mindie_agent.core.api import pid_is_alive
from mindie_agent.core.cli_kit import bound_agent_text_output
from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.mcp.api import AdapterFamily, DialectVariant
from mindie_agent.mcp.schemas import (
    MAX_TOOLS_LIST_BYTES,
    MAX_TOOLS_LIST_TOKENS,
    build_tool_schemas,
)
from mindie_agent.mcp.server import (
    WorkflowToolHandler,
    build_default_workflow_handler,
    create_server,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MCP_DIR = REPO_ROOT / "mindie_agent" / "mcp"

ALL_FAMILY_DIALECTS: tuple[tuple[AdapterFamily, DialectVariant], ...] = (
    ("canonical", "canonical"),
    ("canonical", "opencode"),
    ("claude_wb", "cc"),
    ("agy", "agy"),
    ("codex", "codex"),
    ("kimi", "kimi"),
)


@pytest.fixture(autouse=True)
def _isolate_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    iso = tmp_path / "iso_mcp_p2_4"
    for key, sub in (
        ("HOME", "home"),
        ("USERPROFILE", "home"),
        ("APPDATA", "appdata"),
        ("LOCALAPPDATA", "localappdata"),
        ("XDG_CONFIG_HOME", "xdg_cfg"),
        ("XDG_DATA_HOME", "xdg_data"),
        ("XDG_CACHE_HOME", "xdg_cache"),
        ("MINDIE_CONFIG_HOME", "mindie_cfg"),
        ("MINDIE_DATA_HOME", "mindie_data"),
        ("MINDIE_DIAGNOSTICS_ROOT", "mindie_diag"),
        ("REMOTE_DEV_AUTH_DIR", "auth"),
        ("UV_CACHE_DIR", "uv_cache"),
        ("TMPDIR", "tmp"),
    ):
        monkeypatch.setenv(key, str(iso / sub))
    monkeypatch.setenv("MINDIE_OFFLINE", "1")
    monkeypatch.setenv("MINDIE_DISABLE_UPDATE_CHECK", "1")
    return iso


def _rpc_roundtrip(
    requests: list[dict[str, Any]],
    *,
    data_home: Path,
    surface: str = "workflow",
    cli_host: str = "dsh",
    workflow_handler: WorkflowToolHandler | None = None,
) -> list[dict[str, Any]]:
    raw_in = b"".join(json.dumps(req, separators=(",", ":")).encode("utf-8") + b"\n" for req in requests)
    out = io.BytesIO()
    srv = create_server(
        cli_host=cli_host,
        surface=surface,  # type: ignore[arg-type]
        in_stream=io.BytesIO(raw_in),
        out_stream=out,
        workflow_handler=workflow_handler,
        data_home=data_home,
        expose_admin=False,
        enable_update_check=False,
        eof_drain_s=25.0,
        read_soft_cap=8,
        mut_soft_cap=6,
    )
    assert srv.serve() == 0
    replies = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
    assert all(reply["jsonrpc"] == "2.0" for reply in replies)
    assert sorted(reply["id"] for reply in replies) == sorted(
        request["id"] for request in requests if "id" in request
    )
    return replies


def _use_workflow_entrypoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, script: str) -> None:
    """Supply an executable module for the real `python -m mindie_agent workflow` invocation."""
    package = tmp_path / "workflow-entrypoint" / "mindie_agent"
    package.mkdir(parents=True)
    source = REPO_ROOT / "mindie_agent"
    initializer = (source / "__init__.py").read_text(encoding="utf-8")
    (package / "__init__.py").write_text(f"{initializer}\n__path__.append({str(source)!r})\n", encoding="utf-8")
    (package / "__main__.py").write_text(dedent(script), encoding="utf-8")
    # Keep repository imports available and let PYTHONPATH take priority over the working directory.
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(package.parent), str(REPO_ROOT))))
    monkeypatch.setenv("PYTHONSAFEPATH", "1")


def _assert_child_reaped(pid: int) -> None:
    assert not pid_is_alive(pid)
    if sys.platform == "linux":
        assert not (Path("/proc") / str(pid)).exists(), f"Child {pid} was not reaped"


def _release_workflow_child(release: Path, pid_file: Path, handler: WorkflowToolHandler) -> None:
    release.touch()
    if pid_file.is_file():
        pid = int(pid_file.read_text(encoding="utf-8"))
        deadline = time.monotonic() + 10.0
        while pid_is_alive(pid) and time.monotonic() < deadline:
            time.sleep(0.025)
        # A subsequent request prunes the handler's exited child handles.
        handler({"action": "list"}, "op_cleanup")
        _assert_child_reaped(pid)


@pytest.mark.tier1
def test_async_workflow_start_rejects_missing_model_and_invalid_args_immediately(tmp_path: Path) -> None:
    """Async start for model-advisor without model (and other invalid args) returns isError=True, NEVER RUNNING."""
    data_home = tmp_path / "mcp_invalid_args"
    cases: list[tuple[int, dict[str, Any], str]] = [
        (1, {"action": "start", "workflow": "model-advisor"}, "INVALID_ARGUMENTS"),
        (2, {"action": "start", "workflow": "model-advisor", "params": {"model": "   "}}, "INVALID_ARGUMENTS"),
        (
            3,
            {"action": "start", "workflow": "model-advisor", "params": {"model": "demo", "num_cards": 0}},
            "INVALID_ARGUMENTS",
        ),
        (
            4,
            {"action": "start", "workflow": "model-advisor", "params": {"model": "demo", "sku_memory_gb": -8}},
            "INVALID_ARGUMENTS",
        ),
        (5, {"action": "start", "workflow": "model-ceiling"}, "INVALID_ARGUMENTS"),
        (
            6,
            {"action": "start", "workflow": "model-ceiling", "params": {"model": "demo", "deployment_mode": "auto"}},
            "INVALID_DEPLOYMENT_MODE",
        ),
        (
            7,
            {"action": "start", "workflow": "calibrate-stack", "params": {"profile": "nonexistent_profile"}},
            "INVALID_ARGUMENTS",
        ),
        (
            8,
            {"action": "start", "workflow": "profile-capture", "params": {"mode": "unsupported_mode"}},
            "INVALID_ARGUMENTS",
        ),
    ]
    reqs = [
        {"jsonrpc": "2.0", "id": req_id, "method": "tools/call", "params": {"name": "mindie_workflow", "arguments": args}}
        for req_id, args, _ in cases
    ]
    resps = _rpc_roundtrip(reqs, data_home=data_home)
    by_id = {r["id"]: r["result"] for r in resps}

    for req_id, _args, expected_code in cases:
        res = by_id[req_id]
        assert res["isError"] is True, f"case {req_id} must fail immediately: {res}"
        body = json.loads(res["content"][0]["text"])
        assert body["ok"] is False
        assert body["state"] == "FAILED"
        assert body["persisted"] is False
        assert body["campaign_id"] is None
        assert body["error_code"] == expected_code

    campaigns_dir = data_home / "campaigns"
    assert not campaigns_dir.exists() or list(campaigns_dir.iterdir()) == []


@pytest.mark.tier1
def test_async_workflow_start_captures_immediate_child_failure_redacts_and_reaps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Immediate non-zero child exit returns redacted isError=True (not RUNNING) and reaps child cleanly."""
    message_ip = "10." + "24.36.48"
    data_home = tmp_path / "mcp_child_fail"
    sensitive_key = "10." + "18.22.123"
    sensitive_value = message_ip
    repair: dict[str, Any] = {sensitive_key: sensitive_value}
    for _ in range(20):
        repair = {"items": [repair]}

    child_error = json.dumps({
        "error_code": "INVALID_ARGUMENTS",
        "message": f"Host rack06 at {message_ip} rejected missing --model",
        "remediation": f"Retry without rack08 or {message_ip}",
        "input_repair": repair,
    })
    _use_workflow_entrypoint(tmp_path, monkeypatch, f"""
        import os
        import sys
        from pathlib import Path

        assert sys.argv[1] == 'workflow'
        workflow = sys.argv[2]
        assert workflow in ('model-advisor', 'calibrate-stack')
        (Path({str(tmp_path)!r}) / (workflow + '.pid')).write_text(str(os.getpid()), encoding='utf-8')
        if workflow == 'model-advisor':
            print({child_error!r})
            sys.exit(2)
        print('fatal bootstrap error on rack08 ({message_ip})', file=sys.stderr)
        sys.exit(1)
    """)

    resps1 = _rpc_roundtrip(
        [
            {
                "jsonrpc": "2.0",
                "id": 101,
                "method": "tools/call",
                "params": {
                    "name": "mindie_workflow",
                    "arguments": {
                        "action": "start",
                        "workflow": "model-advisor",
                        "campaign_id": "camp-fail-json",
                        "params": {"model": "/tmp/demo"},
                    },
                },
            }
        ],
        data_home=data_home,
    )
    resps2 = _rpc_roundtrip(
        [
            {
                "jsonrpc": "2.0",
                "id": 102,
                "method": "tools/call",
                "params": {
                    "name": "mindie_workflow",
                    "arguments": {
                        "action": "start",
                        "workflow": "calibrate-stack",
                        "campaign_id": "camp-fail-stderr",
                        "params": {"profile": "quick"},
                    },
                },
            }
        ],
        data_home=data_home,
    )
    by_id = {r["id"]: r["result"] for r in (*resps1, *resps2)}

    # 1. JSON child error parsed, redacted, and reaped.
    res1 = by_id[101]
    assert res1["isError"] is True
    wire1 = res1["content"][0]["text"]
    body1 = json.loads(wire1)
    assert body1["ok"] is False
    assert body1["state"] == "FAILED"
    assert body1["persisted"] is False
    assert body1["campaign_id"] is None
    assert body1["exit_code"] == 2
    assert body1["error_code"] == "INVALID_ARGUMENTS"
    for leaked in ("rack06", "rack08", message_ip):
        assert leaked not in wire1, f"Sensitive token {leaked!r} leaked in MCP error: {wire1}"
    assert "[REDACTED:" in wire1
    leaf = body1["input_repair"]
    for _ in range(20):
        leaf = leaf["items"][0]
    (redacted_key, redacted_value), = leaf.items()
    assert redacted_key.startswith("[REDACTED:")
    assert redacted_value.startswith("[REDACTED:")
    assert sensitive_key not in wire1 and sensitive_value not in wire1

    # 2. Non-JSON stderr error captured, redacted, and reaped.
    res2 = by_id[102]
    assert res2["isError"] is True
    wire2 = res2["content"][0]["text"]
    body2 = json.loads(wire2)
    assert body2["ok"] is False
    assert body2["state"] == "FAILED"
    assert body2["persisted"] is False
    assert body2["campaign_id"] is None
    assert body2["exit_code"] == 1
    assert body2["error_code"] == "WORKFLOW_STARTUP_FAILED"
    for leaked in ("rack08", message_ip):
        assert leaked not in wire2, f"Sensitive token {leaked!r} leaked in MCP stderr error: {wire2}"
    assert "[REDACTED:" in wire2

    # 3. Both exited children were cleanly reaped (zero zombies / leaked processes).
    for workflow in ("model-advisor", "calibrate-stack"):
        _assert_child_reaped(int((tmp_path / f"{workflow}.pid").read_text(encoding="utf-8")))


@pytest.mark.tier1
def test_async_workflow_start_real_cli_startup_error_redacts_and_fails(tmp_path: Path) -> None:
    """A CLI failure before campaign creation returns an error with rack and IPv4 redaction."""
    private_ip = "10." + "20.30.40"
    data_home = tmp_path / "mcp_real_child_fail"
    handler = build_default_workflow_handler(data_home=data_home)
    spec = tmp_path / "rack06" / private_ip / "spec.json"
    spec.parent.mkdir(parents=True)
    spec.write_text("[]\n", encoding="utf-8")

    def start(sync: bool) -> tuple[dict[str, Any], str, dict[str, Any]]:
        [reply] = _rpc_roundtrip([{
            "jsonrpc": "2.0", "id": 150, "method": "tools/call",
            "params": {"name": "mindie_workflow", "arguments": {
                "action": "start", "workflow": "profile-capture", "campaign_id": "invalid-profile-spec",
                "params": {"spec": str(spec), "sync": sync},
            }},
        }], data_home=data_home, workflow_handler=handler)
        result = reply["result"]
        wire = result["content"][0]["text"]
        return result, wire, json.loads(wire)

    res, wire, body = start(sync=False)
    if body["state"] == "START_UNCONFIRMED":
        assert res["isError"] is True and body["error_code"] == "WORKFLOW_START_UNCONFIRMED"
        assert body["persisted"] is False and body["effect_state"] == "unknown"
        # The CLI can outlive the startup window on a busy worker. Reap it before checking its error synchronously.
        pid = int(body["pid"])
        deadline = time.monotonic() + 10.0
        while pid_is_alive(pid) and time.monotonic() < deadline:
            time.sleep(0.025)
        listed = handler({"action": "list"}, "op_profile_failure")
        _assert_child_reaped(pid)
        assert listed["total"] == 0
        res, wire, body = start(sync=True)
    assert res["isError"] is True
    assert body["ok"] is False
    assert body["state"] == "FAILED", body
    assert body["persisted"] is False
    assert body["campaign_id"] is None
    assert body["exit_code"] != 0
    assert body["error_code"] == "VALIDATION_ERROR", body
    assert "rack06" not in wire
    assert private_ip not in wire
    assert "[REDACTED:INTERNAL_HOST]" in wire
    assert "[REDACTED:PRIVATE_IP]" in wire


@pytest.mark.tier1
def test_async_workflow_start_valid_long_running_returns_running_trackable_and_no_pipe_deadlock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valid async start returns RUNNING promptly once campaign persists, drains >128 KiB output, and leaks 0 procs."""
    data_home = tmp_path / "mcp_valid_async"
    state_dir = data_home / "campaigns"
    cid = "camp-async-live-1"
    pid_file, release, completed = (tmp_path / name for name in ("child.pid", "release", "completed"))
    _use_workflow_entrypoint(tmp_path, monkeypatch, f"""
        import os
        import sys
        import threading
        import time
        from pathlib import Path

        assert sys.argv[1:3] == ['workflow', 'model-advisor']
        assert Path(sys.prefix) == Path({sys.prefix!r})
        Path({str(pid_file)!r}).write_text(str(os.getpid()), encoding='utf-8')
        from mindie_agent.workflows.api import (
            CampaignSpec, StageSpec, UnitExecutionResult, UnitState, WorkflowType, WorkUnitSpec,
        )
        from mindie_agent.workflows.kernel import CampaignKernel

        cid = sys.argv[sys.argv.index('--campaign-id') + 1]
        state_dir = Path(sys.argv[sys.argv.index('--state-dir') + 1])
        spec = CampaignSpec(
            workflow_type=WorkflowType.MODEL_ADVISOR,
            campaign_id=cid,
            stages=(StageSpec(stage_id='S1', stage_order=0),),
            units=(WorkUnitSpec(unit_id='u1', stage_id='S1', unit_order=0, params={{'k': 1}}),),
        )

        def execute(_ctx):
            # Bound the child lifetime even if a pipe write blocks.
            watchdog = threading.Timer(10, os._exit, args=(1,))
            watchdog.daemon = True
            watchdog.start()
            print('O' * (96 * 1024), flush=True)
            print('E' * (96 * 1024), file=sys.stderr, flush=True)
            while not Path({str(release)!r}).exists():
                time.sleep(0.025)
            watchdog.cancel()
            return UnitExecutionResult(state=UnitState.SUCCEEDED, summary={{'ok': True}})

        summary = CampaignKernel(state_dir=state_dir).run(spec, execute, install_signal_handlers=False)
        assert summary.state.value == 'SUCCEEDED'
        Path({str(completed)!r}).touch()
    """)
    handler = build_default_workflow_handler(data_home=data_home)
    try:
        t0 = time.monotonic()
        [start] = _rpc_roundtrip([{
            "jsonrpc": "2.0", "id": 201, "method": "tools/call",
            "params": {"name": "mindie_workflow", "arguments": {
                "action": "start", "workflow": "model-advisor", "campaign_id": cid,
                "params": {"model": "demo_model"},
            }},
        }], data_home=data_home, workflow_handler=handler)
        elapsed_s = time.monotonic() - t0
        start_result = start["result"]
        start_doc = json.loads(start_result["content"][0]["text"])
        assert start_result["isError"] is False, start_doc
        assert start_doc["ok"] is True
        assert start_doc["state"] == "RUNNING"
        assert start_doc["mode"] == "async"
        assert start_doc["campaign_id"] == cid
        assert start_doc["persisted"] is True
        assert start_doc["probe_status"] == "confirmed" and start_doc["effect_state"] == "unknown"
        conn = open_database(state_dir / cid / "campaign.sqlite3", policy=SqlitePolicy(create=False, readonly=True))
        assert conn is not None
        try:
            assert conn.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        finally:
            conn.close()
        assert start_doc["pid"] == int(pid_file.read_text(encoding="utf-8"))
        assert pid_is_alive(start_doc["pid"])
        assert start_doc["handle"] == cid
        assert elapsed_s < 1.2

        statuses = _rpc_roundtrip([
            {
                "jsonrpc": "2.0", "id": req_id, "method": "tools/call",
                "params": {"name": "mindie_workflow", "arguments": {
                    "action": "status", "campaign_id": campaign_ref,
                }},
            }
            for req_id, campaign_ref in ((202, start_doc["handle"]), (203, cid))
        ], data_home=data_home, workflow_handler=handler)
        for status in statuses:
            result = status["result"]
            assert result["isError"] is False
            status_doc = json.loads(result["content"][0]["text"])
            assert status_doc["campaign_id"] == cid
            assert status_doc["state"] == "RUNNING"
    finally:
        _release_workflow_child(release, pid_file, handler)

    assert completed.is_file(), "Child did not finish after writing to both pipes"


@pytest.mark.tier1
@pytest.mark.case_timeout(60)
@pytest.mark.parametrize("sync", [False, True])
def test_real_workflow_start_persists_model_advisor(tmp_path: Path, sync: bool) -> None:
    """Verify the live advisor's persisted receipts and its admission failure on pressured hosts."""
    data_home = tmp_path / "mcp_real_advisor"
    model_dir = tmp_path / "tiny_llama"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "hidden_size": 512,
                "num_hidden_layers": 1,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "intermediate_size": 1024,
                "vocab_size": 1024,
                "torch_dtype": "bfloat16",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    cid = "camp-real-advisor"
    ledger = data_home / "campaigns" / cid / "campaign.sqlite3"
    handler = build_default_workflow_handler(data_home=data_home)

    def call(req_id: int, arguments: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        [reply] = _rpc_roundtrip([{
            "jsonrpc": "2.0", "id": req_id, "method": "tools/call",
            "params": {"name": "mindie_workflow", "arguments": {"campaign_id": cid, **arguments}},
        }], data_home=data_home, workflow_handler=handler)
        result = reply["result"]
        return result, json.loads(result["content"][0]["text"])

    def assert_admission_denied(result: dict[str, Any], receipt: dict[str, Any]) -> None:
        assert result["isError"] is True
        assert receipt["error_code"] == "LOCAL_RAM_CIRCUIT_BREAKER", json.dumps(receipt)
        assert (receipt["state"], receipt["campaign_id"], receipt["persisted"]) == ("FAILED", None, False)
        assert receipt["exit_code"] != 0
        assert not ledger.exists()

    params = {
        "model": str(model_dir), "num_cards": 1, "max_model_len": 128,
        "max_num_seqs": 1, "analytical_only": True,
    }
    arguments = {"action": "start", "workflow": "model-advisor", "params": {**params, "sync": sync}}
    res, body = call(301, arguments)
    if body.get("error_code") == "LOCAL_RAM_CIRCUIT_BREAKER":
        assert_admission_denied(res, body)
        return
    assert body["campaign_id"] == cid, json.dumps(body)
    if sync:
        assert res["isError"] is False and body["persisted"] is True
        assert (body["mode"], body["state"], body["effect_state"]) == ("sync", "SUCCEEDED", "completed")
        assert body["payload"]["campaign_id"] == cid
        assert ledger.is_file()
        return
    if body["state"] == "START_UNCONFIRMED":
        assert res["isError"] is True and body["effect_state"] == "unknown"
    else:
        assert res["isError"] is False and body["persisted"] is True
        assert body["state"] in ("RUNNING", "SUCCEEDED")
    assert body["handle"] == cid
    child_pid = int(body["pid"])

    # Wait for the causal advisor workflow to finish and exit cleanly.
    deadline = time.monotonic() + 25.0
    while time.monotonic() < deadline:
        if not pid_is_alive(child_pid):
            break
        time.sleep(0.05)

    status_result, st_doc = call(302, {"action": "status", "campaign_id": body["handle"]})
    _assert_child_reaped(child_pid)
    if status_result["isError"]:
        assert body["state"] == "START_UNCONFIRMED"
        assert st_doc["error_code"] == "CAMPAIGN_NOT_FOUND", st_doc
        assert not ledger.exists()
        # A late pre-campaign failure has no status receipt. Recheck admission synchronously.
        result, receipt = call(304, {**arguments, "params": {**params, "sync": True}})
        assert_admission_denied(result, receipt)
        return
    assert st_doc["state"] == "SUCCEEDED", st_doc
    assert ledger.is_file()

    result, resumed = call(303, {"action": "resume", "params": {"retry_failed": True}})
    assert (resumed["action"], resumed["mode"], resumed["campaign_id"]) == ("resume", "async", cid)
    assert resumed["persisted"] is True
    if resumed["state"] == "START_UNCONFIRMED":
        assert result["isError"] is True and resumed["probe_status"] == "existing_campaign"
    else:
        assert result["isError"] is False and resumed["state"] in ("RUNNING", "SUCCEEDED")
    assert resumed["handle"] == cid
    deadline = time.monotonic() + 25.0
    while pid_is_alive(int(resumed["pid"])) and time.monotonic() < deadline:
        time.sleep(0.05)
    result, status = call(305, {"action": "status"})
    assert result["isError"] is False and status["state"] == "SUCCEEDED"
    _assert_child_reaped(int(resumed["pid"]))


@pytest.mark.tier0
def test_mcp_schema_byte_budgets_and_router_line_budget_intact() -> None:
    """Confirm kb <= 954 B, default 0 B workflow, --surface workflow <= 450 B, and router.py < 250 lines."""
    for fam, dial in ALL_FAMILY_DIALECTS:
        kb_tools = build_tool_schemas(fam, dial, surface="kb", expose_admin=False)
        kb_bytes = sum(len(json.dumps(t, separators=(",", ":")).encode("utf-8")) for t in kb_tools)
        assert kb_bytes <= 954

        all_tools = build_tool_schemas(fam, dial, surface="all", expose_admin=False)
        assert len(all_tools) == 11
        assert "mindie_workflow" not in {t["name"] for t in all_tools}
        all_bytes = len(json.dumps({"tools": list(all_tools)}, separators=(",", ":")).encode("utf-8"))
        assert all_bytes <= MAX_TOOLS_LIST_BYTES
        assert math.ceil(all_bytes / 3.5) <= MAX_TOOLS_LIST_TOKENS

        wf_tools = build_tool_schemas(fam, dial, surface="workflow", expose_admin=False)
        assert len(wf_tools) == 1
        assert wf_tools[0]["name"] == "mindie_workflow"
        assert "sim" in wf_tools[0]["inputSchema"]["properties"]["workflow"]["enum"]
        wf_bytes = len(json.dumps({"tools": list(wf_tools)}, separators=(",", ":")).encode("utf-8"))
        assert wf_bytes <= 450

    lic_spec = importlib.util.spec_from_file_location(
        "check_license_headers_p2_4", REPO_ROOT / "scripts" / "ci" / "check_license_headers.py"
    )
    assert lic_spec is not None and lic_spec.loader is not None
    lic_mod = importlib.util.module_from_spec(lic_spec)
    lic_spec.loader.exec_module(lic_mod)
    router_biz_lines = lic_mod.strip_license_header((MCP_DIR / "router.py").read_text(encoding="utf-8")).splitlines()
    assert len(router_biz_lines) < 250


@pytest.mark.tier1
@pytest.mark.parametrize("stdout", [
    "", "{malformed", "[]", None,
    json.dumps({
        "schema": "mindie.result/1", "op_id": "op_child", "exit_code": 0, "is_error": False,
        "outcome": "succeeded", "effect_state": "completed", "submission": "committed",
        "payload": {"campaign_id": "lost-receipt", "state": "SUCCEEDED", "persisted": True},
    }),
])
def test_sync_workflow_rejects_exit_zero_without_expected_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stdout: str | None,
) -> None:
    effect = tmp_path / "child-effect"
    if stdout is None:
        summary = {
            "schema": "mindie-workflow-summary/1", "campaign_id": "lost-receipt",
            "workflow_type": "model-advisor", "state": "SUCCEEDED", "exit_code": 0,
            "dry_run": False, "persisted": True, "corrupt": False, "counts": {"SUCCEEDED": 1},
        }
        original = json.dumps({**summary, "large_field": "x" * 10_000})
        bounded = bound_agent_text_output(original, max_bytes=1024, op_id="op_child")
        pointer = bounded.spill
        assert pointer is not None
        spilled = Path(pointer.path)
        assert hashlib.sha256(spilled.read_bytes()).hexdigest() == pointer.sha256
        spilled.write_text(json.dumps({**summary, "large_field": "y" * 10_000}), encoding="utf-8")
        stdout = json.dumps({
            "schema": "mindie.result/1", "op_id": "op_child", "exit_code": 0, "is_error": False,
            "outcome": "succeeded", "effect_state": "completed", "submission": "committed",
            "payload": summary, "spill": asdict(pointer),
        })

    _use_workflow_entrypoint(tmp_path, monkeypatch, f"""
        import sys
        from pathlib import Path

        assert sys.argv[1:3] == ['workflow', 'model-advisor']
        assert sys.argv[-1] == '--json'
        Path({str(effect)!r}).touch()
        sys.stdout.write({stdout!r})
    """)
    [reply] = _rpc_roundtrip([{
        "jsonrpc": "2.0", "id": 401, "method": "tools/call",
        "params": {"name": "mindie_workflow", "arguments": {
            "action": "start", "workflow": "model-advisor", "campaign_id": "lost-receipt",
            "params": {"model": "demo", "sync": True},
        }},
    }], data_home=tmp_path)
    result = reply["result"]
    body = json.loads(result["content"][0]["text"])
    assert effect.is_file()
    assert result["isError"] is True and body["child_exit_code"] == 0
    assert body["error_code"] == "WORKFLOW_RECEIPT_INVALID"
    assert body["receipt_unconfirmed"] is True and body["persisted"] is False
    assert body["outcome"] == body["effect_state"] == "unknown"


@pytest.mark.tier1
@pytest.mark.parametrize("corrupt", [False, True])
def test_live_child_without_usable_campaign_reports_start_unconfirmed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, corrupt: bool,
) -> None:
    cid = "unconfirmed"
    pid_file = tmp_path / "child.pid"
    release = tmp_path / "release"
    _use_workflow_entrypoint(tmp_path, monkeypatch, f"""
        import os
        import sys
        import time
        from pathlib import Path

        assert sys.argv[1:3] == ['workflow', 'model-advisor']
        if {corrupt!r}:
            cid = sys.argv[sys.argv.index('--campaign-id') + 1]
            state_dir = Path(sys.argv[sys.argv.index('--state-dir') + 1])
            ledger = state_dir / cid / 'campaign.sqlite3'
            ledger.parent.mkdir(parents=True)
            ledger.write_bytes(b'invalid SQLite')
        Path({str(pid_file)!r}).write_text(str(os.getpid()), encoding='utf-8')
        deadline = time.monotonic() + 15
        while not Path({str(release)!r}).exists():
            assert time.monotonic() < deadline, 'Parent did not release the workflow child'
            time.sleep(0.025)
    """)
    handler = build_default_workflow_handler(data_home=tmp_path)
    try:
        [reply] = _rpc_roundtrip([{
            "jsonrpc": "2.0", "id": 402, "method": "tools/call",
            "params": {"name": "mindie_workflow", "arguments": {
                "action": "start", "workflow": "model-advisor", "campaign_id": cid,
                "params": {"model": "demo"},
            }},
        }], data_home=tmp_path, workflow_handler=handler)
        result = reply["result"]
        body = json.loads(result["content"][0]["text"])
        assert result["isError"] is True and body["ok"] is False and body["persisted"] is False
        assert body["state"] == "START_UNCONFIRMED" and body["effect_state"] == "unknown"
        assert body["pid"] == int(pid_file.read_text(encoding="utf-8"))
        assert pid_is_alive(body["pid"])
        assert body["handle"] == cid
        assert body["probe_status"] == ("probe_failed" if corrupt else "campaign_not_found")
        [status] = _rpc_roundtrip([{
            "jsonrpc": "2.0", "id": 403, "method": "tools/call",
            "params": {"name": "mindie_workflow", "arguments": {
                "action": "status", "campaign_id": body["handle"],
            }},
        }], data_home=tmp_path, workflow_handler=handler)
        assert status["result"]["isError"] is False
        status_doc = json.loads(status["result"]["content"][0]["text"])
        assert (status_doc["campaign_id"], status_doc["state"], status_doc["persisted"]) == (
            cid, "START_UNCONFIRMED", False,
        )
        assert status_doc["probe_status"] == body["probe_status"]
    finally:
        _release_workflow_child(release, pid_file, handler)
