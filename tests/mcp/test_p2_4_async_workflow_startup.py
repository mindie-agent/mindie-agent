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
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.core.api import ProcessSpec, SpawnSpec, pid_is_alive, run_owned, spawn_owned
from mindie_agent.core.cli_kit import bound_agent_text_output
from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.mcp import server as mcp_server_mod
from mindie_agent.mcp.api import AdapterFamily, DialectVariant
from mindie_agent.mcp.schemas import (
    MAX_TOOLS_LIST_BYTES,
    MAX_TOOLS_LIST_TOKENS,
    build_tool_schemas,
)
from mindie_agent.mcp.server import create_server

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
) -> list[dict[str, Any]]:
    raw_in = b"".join(json.dumps(req, separators=(",", ":")).encode("utf-8") + b"\n" for req in requests)
    out = io.BytesIO()
    srv = create_server(
        cli_host=cli_host,
        surface=surface,  # type: ignore[arg-type]
        in_stream=io.BytesIO(raw_in),
        out_stream=out,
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
    retry_ip = "192.168." + "10.99"

    data_home = tmp_path / "mcp_child_fail"
    spawned: list[Any] = []
    real_spawn = spawn_owned

    sensitive_key = "10." + "18.22.123"
    sensitive_value = "192.168." + "48.201"
    repair: dict[str, Any] = {sensitive_key: sensitive_value}
    for _ in range(20):
        repair = {"items": [repair]}

    scripts = [
        (
            "import json, sys; "
            "print(json.dumps({'error_code': 'INVALID_ARGUMENTS', "
            f"'message': 'Host rack06 at {message_ip} rejected missing --model', "
            f"'remediation': 'Retry without rack08 or {retry_ip}', "
            f"'input_repair': {repair!r}" + "})); "
            "sys.exit(2)"
        ),
        (
            "import sys; "
            f"sys.stderr.write('fatal bootstrap error on rack08 ({retry_ip})\\n'); "
            "sys.exit(1)"
        ),
    ]

    def _spawn_failing_child(spec: SpawnSpec) -> Any:
        code = scripts[0] if "model-advisor" in spec.argv else scripts[1]
        proc = real_spawn(
            SpawnSpec(
                argv=(sys.executable, "-B", "-c", code),
                env_overrides=spec.env_overrides,
                stdin_pipe=spec.stdin_pipe,
                stdout_pipe=spec.stdout_pipe,
                stderr_pipe=spec.stderr_pipe,
                start_new_session=spec.start_new_session,
                kill_tree=spec.kill_tree,
                pdeathsig=spec.pdeathsig,
            )
        )
        spawned.append(proc)
        return proc

    monkeypatch.setattr(mcp_server_mod, "spawn_owned", _spawn_failing_child)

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
    for leaked in ("rack06", "rack08", message_ip, retry_ip):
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
    for leaked in ("rack08", retry_ip):
        assert leaked not in wire2, f"Sensitive token {leaked!r} leaked in MCP stderr error: {wire2}"
    assert "[REDACTED:" in wire2

    # 3. Both exited children were cleanly reaped (zero zombies / leaked processes).
    assert len(spawned) == 2
    for proc in spawned:
        assert proc.poll() is not None
        assert not pid_is_alive(proc.pid)


@pytest.mark.tier1
def test_async_workflow_start_real_unmocked_child_startup_error_redacts_and_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unmocked real child failing before campaign creation returns isError=True with rack/IPv4 redaction."""
    monkeypatch.setattr(mcp_server_mod, "_WORKFLOW_ASYNC_STARTUP_WINDOW_S", 5.0)
    private_ip = "10." + "20.30.40"

    data_home = tmp_path / "mcp_real_child_fail"
    resps = _rpc_roundtrip(
        [
            {
                "jsonrpc": "2.0",
                "id": 150,
                "method": "tools/call",
                "params": {
                    "name": "mindie_workflow",
                    "arguments": {
                        "action": "start",
                        "workflow": "profile-capture",
                        "params": {"spec": f"/nonexistent/rack06/{private_ip}/spec.yaml"},
                    },
                },
            }
        ],
        data_home=data_home,
    )
    res = resps[0]["result"]
    assert res["isError"] is True
    wire = res["content"][0]["text"]
    body = json.loads(wire)
    assert body["ok"] is False
    assert body["state"] == "FAILED"
    assert body["persisted"] is False
    assert body["campaign_id"] is None
    assert body["exit_code"] != 0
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
    spawned: list[Any] = []
    real_spawn = spawn_owned

    child_script = tmp_path / "fake_long_workflow.py"
    child_script.write_text(
        "import sys, time\n"
        "from pathlib import Path\n"
        "from mindie_agent.workflows.api import (\n"
        "    CampaignSpec, StageSpec, UnitContext, UnitExecutionResult, UnitState, WorkflowType, WorkUnitSpec,\n"
        ")\n"
        "from mindie_agent.workflows.kernel import CampaignKernel\n"
        "state_dir, cid = Path(sys.argv[1]), sys.argv[2]\n"
        "spec = CampaignSpec(\n"
        "    workflow_type=WorkflowType.MODEL_ADVISOR,\n"
        "    campaign_id=cid,\n"
        "    stages=(StageSpec(stage_id='S1', stage_order=0),),\n"
        "    units=(WorkUnitSpec(unit_id='u1', stage_id='S1', unit_order=0, params={'k': 1}),),\n"
        ")\n"
        "def _exec(_ctx: UnitContext) -> UnitExecutionResult:\n"
        "    sys.stdout.write('O' * (96 * 1024) + '\\n')\n"
        "    sys.stdout.flush()\n"
        "    sys.stderr.write('E' * (96 * 1024) + '\\n')\n"
        "    sys.stderr.flush()\n"
        "    time.sleep(2)\n"
        "    return UnitExecutionResult(state=UnitState.SUCCEEDED, summary={'ok': True})\n"
        "CampaignKernel(state_dir=state_dir).run(spec, _exec, install_signal_handlers=False)\n",
        encoding="utf-8",
    )

    def _spawn_valid_child(spec: SpawnSpec) -> Any:
        proc = real_spawn(
            SpawnSpec(
                argv=(sys.executable, "-B", str(child_script), str(state_dir), cid),
                env_overrides=spec.env_overrides,
                stdin_pipe=spec.stdin_pipe,
                stdout_pipe=spec.stdout_pipe,
                stderr_pipe=spec.stderr_pipe,
                start_new_session=spec.start_new_session,
                kill_tree=spec.kill_tree,
                pdeathsig=spec.pdeathsig,
            )
        )
        spawned.append(proc)
        return proc

    monkeypatch.setattr(mcp_server_mod, "spawn_owned", _spawn_valid_child)

    t0 = time.monotonic()
    resps_start = _rpc_roundtrip(
        [
            {
                "jsonrpc": "2.0",
                "id": 201,
                "method": "tools/call",
                "params": {
                    "name": "mindie_workflow",
                    "arguments": {
                        "action": "start",
                        "workflow": "model-advisor",
                        "campaign_id": cid,
                        "params": {"model": "/tmp/demo_model"},
                    },
                },
            }
        ],
        data_home=data_home,
    )
    elapsed_s = time.monotonic() - t0
    resps_status = _rpc_roundtrip(
        [
            {
                "jsonrpc": "2.0",
                "id": 202,
                "method": "tools/call",
                "params": {
                    "name": "mindie_workflow",
                    "arguments": {"action": "status", "campaign_id": cid},
                },
            }
        ],
        data_home=data_home,
    )
    by_id = {r["id"]: r["result"] for r in (*resps_start, *resps_status)}

    try:
        assert by_id[201]["isError"] is False
        start_doc = json.loads(by_id[201]["content"][0]["text"])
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
        assert start_doc["pid"] == spawned[0].pid
        assert start_doc["handle"] == f"wf-pid-{spawned[0].pid}"
        assert elapsed_s < 1.2

        assert by_id[202]["isError"] is False
        status_doc = json.loads(by_id[202]["content"][0]["text"])
        assert status_doc["campaign_id"] == cid
        assert status_doc["state"] in ("RUNNING", "SUCCEEDED")

        # Child finishes cleanly without pipe deadlock on >128 KiB stdout/stderr.
        rc = spawned[0].wait(timeout=10.0)
        assert rc == 0
    finally:
        for proc in spawned:
            proc.close()

    assert not pid_is_alive(spawned[0].pid)


@pytest.mark.tier1
@pytest.mark.case_timeout(60)
@pytest.mark.parametrize("sync", [False, True])
def test_real_workflow_start_persists_model_advisor(tmp_path: Path, sync: bool) -> None:
    """Exercise the live workflow CLI and verify persisted campaign receipts."""
    data_home = tmp_path / "mcp_real_advisor"
    model_dir = tmp_path / "tiny_llama"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "hidden_size": 4096,
                "num_hidden_layers": 32,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "intermediate_size": 11008,
                "vocab_size": 32000,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    cid = "camp-real-advisor"

    resps = _rpc_roundtrip(
        [
            {
                "jsonrpc": "2.0",
                "id": 301,
                "method": "tools/call",
                "params": {
                    "name": "mindie_workflow",
                    "arguments": {
                        "action": "start",
                        "workflow": "model-advisor",
                        "campaign_id": cid,
                        "params": {"model": str(model_dir), "analytical_only": True, "sync": sync},
                    },
                },
            }
        ],
        data_home=data_home,
    )
    res = resps[0]["result"]
    body = json.loads(res["content"][0]["text"])
    assert body["campaign_id"] == cid
    if sync:
        assert res["isError"] is False and body["persisted"] is True
        assert (body["mode"], body["state"], body["effect_state"]) == ("sync", "SUCCEEDED", "completed")
        assert body["payload"]["campaign_id"] == cid
        assert (data_home / "campaigns" / cid / "campaign.sqlite3").is_file()
        return
    if body["state"] == "START_UNCONFIRMED":
        assert res["isError"] is True and body["effect_state"] == "unknown"
    else:
        assert res["isError"] is False and body["persisted"] is True
        assert body["state"] in ("RUNNING", "SUCCEEDED")
    child_pid = int(body["pid"])

    # Wait until the fast analytical workflow reaches SUCCEEDED and exits cleanly.
    deadline = time.monotonic() + 25.0
    final_state = body["state"]
    while time.monotonic() < deadline:
        st_resps = _rpc_roundtrip(
            [
                {
                    "jsonrpc": "2.0",
                    "id": 302,
                    "method": "tools/call",
                    "params": {
                        "name": "mindie_workflow",
                        "arguments": {"action": "status", "campaign_id": cid},
                    },
                }
            ],
            data_home=data_home,
        )
        status_result = st_resps[0]["result"]
        st_doc = json.loads(status_result["content"][0]["text"])
        if status_result["isError"]:
            assert st_doc["error_code"] == "CAMPAIGN_NOT_FOUND"
            time.sleep(0.05)
            continue
        final_state = st_doc["state"]
        if final_state == "SUCCEEDED" and not pid_is_alive(child_pid):
            break
        time.sleep(0.05)

    assert final_state == "SUCCEEDED"
    assert not pid_is_alive(child_pid)

    [reply] = _rpc_roundtrip(
        [{
            "jsonrpc": "2.0", "id": 303, "method": "tools/call",
            "params": {
                "name": "mindie_workflow",
                "arguments": {"action": "resume", "campaign_id": cid, "params": {"retry_failed": True}},
            },
        }],
        data_home=data_home,
    )
    result = reply["result"]
    resumed = json.loads(result["content"][0]["text"])
    assert (resumed["action"], resumed["mode"], resumed["campaign_id"]) == ("resume", "async", cid)
    assert resumed["persisted"] is True
    if resumed["state"] == "START_UNCONFIRMED":
        assert result["isError"] is True and resumed["probe_status"] == "existing_campaign"
    else:
        assert result["isError"] is False and resumed["state"] in ("RUNNING", "SUCCEEDED")
    assert resumed["handle"] == f'wf-pid-{resumed["pid"]}'
    deadline = time.monotonic() + 25.0
    while pid_is_alive(int(resumed["pid"])) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not pid_is_alive(int(resumed["pid"]))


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

    def child(spec: ProcessSpec):
        assert spec.argv[-1] == "--json"
        script = "from pathlib import Path; import sys; Path(sys.argv[1]).touch(); sys.stdout.write(sys.argv[2])"
        return run_owned(replace(spec, argv=(sys.executable, "-B", "-c", script, str(effect), stdout)))

    monkeypatch.setattr(mcp_server_mod, "run_owned", child)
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
    ledger = tmp_path / "campaigns" / cid / "campaign.sqlite3"
    script = "import sys, time; from pathlib import Path; p = Path(sys.argv[1]); "
    if corrupt:
        script += "p.parent.mkdir(parents=True); p.write_bytes(b'invalid SQLite'); "
    script += "time.sleep(4)"
    spawned = []

    def child(spec: SpawnSpec):
        proc = spawn_owned(replace(spec, argv=(sys.executable, "-B", "-c", script, str(ledger))))
        spawned.append(proc)
        return proc

    monkeypatch.setattr(mcp_server_mod, "spawn_owned", child)
    try:
        [reply] = _rpc_roundtrip([{
            "jsonrpc": "2.0", "id": 402, "method": "tools/call",
            "params": {"name": "mindie_workflow", "arguments": {
                "action": "start", "workflow": "model-advisor", "campaign_id": cid,
                "params": {"model": "demo"},
            }},
        }], data_home=tmp_path)
        result = reply["result"]
        body = json.loads(result["content"][0]["text"])
        [proc] = spawned
        assert proc.poll() is None and body["pid"] == proc.pid
        assert result["isError"] is True and body["ok"] is False and body["persisted"] is False
        assert body["state"] == "START_UNCONFIRMED" and body["effect_state"] == "unknown"
        assert body["probe_status"] == ("probe_failed" if corrupt else "campaign_not_found")
    finally:
        for proc in spawned:
            proc.terminate_tree()
            proc.close()
