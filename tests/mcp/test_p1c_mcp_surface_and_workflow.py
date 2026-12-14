# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave P1C Track 2 regressions for MCP additive surfaces, workflow strictness, schema hints, and update state."""

from __future__ import annotations

import io
import json
import math
import re
import shutil
import ssl
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.core.api import (
    Deadline,
    ExitCode,
    ProcessSpec,
    RequestContext,
    register_trace_sink,
    run_owned,
)
from mindie_agent.install.api import ALL_HOST_IDS
from mindie_agent.install.channel import read_cached_channel_entry
from mindie_agent.knowledge.api import generate_mcp_tool_schemas
from mindie_agent.mcp import __main__ as mcp_main
from mindie_agent.mcp.api import (
    AdapterFamily,
    DialectVariant,
    KernelExecutor,
    KernelOp,
    KernelResult,
    RemoteLsOp,
)
from mindie_agent.mcp.host_detect import parse_surface, resolve_host_session
from mindie_agent.mcp.router import InProcessKernelExecutor, MCPRouter
from mindie_agent.mcp.schemas import (
    FORBIDDEN_HOST_CONTROLS,
    MAX_TOOLS_LIST_BYTES,
    MAX_TOOLS_LIST_TOKENS,
    build_tool_metadata,
    build_tool_schemas,
    compute_watchdog_budget_s,
    lookup_repair_hint,
)
from mindie_agent.mcp.server import create_server
from mindie_agent.workflows import kernel as wf_kernel
from mindie_agent.workflows.api import (
    CampaignSpec,
    CampaignState,
    StageSpec,
    UnitContext,
    UnitExecutionResult,
    UnitState,
    WorkflowRunOptions,
    WorkflowType,
    WorkUnitSpec,
)

ALL_FAMILY_DIALECTS: tuple[tuple[AdapterFamily, DialectVariant, str], ...] = (
    ("canonical", "canonical", "dsh"),
    ("canonical", "opencode", "oc"),
    ("claude_wb", "cc", "cc"),
    ("agy", "agy", "agy"),
    ("codex", "codex", "codex"),
    ("kimi", "kimi", "kimi"),
)


@pytest.fixture(autouse=True)
def _isolate_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    iso = tmp_path / "iso_p1c_mcp"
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
        ("MINDIE_CACHE_HOME", "mindie_cache"),
        ("MINDIE_DIAGNOSTICS_ROOT", "mindie_diag"),
        ("REMOTE_DEV_AUTH_DIR", "auth"),
        ("UV_CACHE_DIR", "uv_cache"),
        ("TMPDIR", "tmp"),
    ):
        monkeypatch.setenv(key, str(iso / sub))
    monkeypatch.setenv("MINDIE_OFFLINE", "1")
    monkeypatch.setenv("MINDIE_DISABLE_UPDATE_CHECK", "1")
    monkeypatch.delenv("MINDIE_CHANNEL_URL", raising=False)
    monkeypatch.delenv("MINDIE_UPDATE_CHANNEL_URL", raising=False)
    return iso


def _rpc_roundtrip(
    requests: list[dict[str, Any]],
    *,
    surface: str = "workflow",
    cli_host: str = "dsh",
    data_home: Path | None = None,
    executor: KernelExecutor | None = None,
    enable_update_check: bool = False,
) -> list[dict[str, Any]]:
    raw_in = b"".join(json.dumps(req, separators=(",", ":")).encode("utf-8") + b"\n" for req in requests)
    out = io.BytesIO()
    srv = create_server(
        cli_host=cli_host,
        surface=surface,  # type: ignore[arg-type]
        in_stream=io.BytesIO(raw_in),
        out_stream=out,
        executor=executor,
        data_home=data_home,
        expose_admin=False,
        enable_update_check=enable_update_check,
        eof_drain_s=25.0,
        read_soft_cap=8,
        mut_soft_cap=10,
    )
    assert srv.serve() == 0
    return [json.loads(ln) for ln in out.getvalue().splitlines() if ln.strip()]


def _seed_unknown_campaign(state_dir: Path, cid: str = "camp-p1c-unknown") -> Path:
    kernel = wf_kernel.CampaignKernel(state_dir=state_dir)
    spec = CampaignSpec(
        workflow_type=WorkflowType.CALIBRATE_STACK,
        campaign_id=cid,
        stages=(StageSpec(stage_id="S1", stage_order=0),),
        units=(WorkUnitSpec(unit_id="u1", stage_id="S1", unit_order=0, params={"k": 1}),),
    )

    def _unknown_exec(_ctx: UnitContext) -> UnitExecutionResult:
        return UnitExecutionResult(
            state=UnitState.UNKNOWN_EXTERNAL,
            error_code="REMOTE_DROP",
            message="ssh connection dropped mid-run",
        )

    summary = kernel.run(spec, _unknown_exec, install_signal_handlers=False)
    assert summary.state is CampaignState.NEEDS_RECONCILE
    return state_dir / cid


@pytest.mark.tier0
def test_p1c_additive_surface_all_comma_workflow_and_backward_compat(
    tmp_path: Path, remote_kernel: InProcessKernelExecutor,
) -> None:
    """P0-4 / Codex #17: Additive `--surface all,workflow` exposes 11 default + mindie_workflow while keeping defaults intact."""
    assert parse_surface("all") == "all"
    assert parse_surface("workflow") == "workflow"
    assert parse_surface("workflow-only") == "workflow"
    assert parse_surface("all,workflow") == "all,workflow"
    assert parse_surface("workflow,all") == "all,workflow"
    assert parse_surface("remote,workflow") == "remote,workflow"
    assert parse_surface("kb,workflow") == "kb,workflow"
    assert parse_surface("kb,remote") == "all"
    assert parse_surface("kb,remote,workflow") == "all,workflow"
    ns = mcp_main.build_parser().parse_args(["serve", "--host", "codex", "--surface", "all,workflow"])
    assert (ns.host, ns.surface) == ("codex", "all,workflow")

    for bad in ("", "all,", ",workflow", "all,bogus", "all,workflow-only"):
        with pytest.raises(ValueError, match="--surface"):
            parse_surface(bad)

    sample_file = tmp_path / "sample.py"
    sample_file.write_text("answer = 42\n", encoding="utf-8")
    path = str(sample_file)
    for fam, dial, cli_host in ALL_FAMILY_DIALECTS:
        # Default --surface all: strictly 11 tools, <= 6500 B, +0 B workflow tools.
        all_tools = build_tool_schemas(fam, dial, surface="all", expose_admin=False)
        assert len(all_tools) == 11
        assert "mindie_workflow" not in {t["name"] for t in all_tools}
        all_bytes = len(json.dumps({"tools": list(all_tools)}, separators=(",", ":")).encode("utf-8"))
        assert all_bytes <= MAX_TOOLS_LIST_BYTES
        assert math.ceil(all_bytes / 3.5) <= MAX_TOOLS_LIST_TOKENS

        # Standalone --surface workflow: strictly 1 tool <= 450 B with reconcile.
        wf_tools = build_tool_schemas(fam, dial, surface="workflow", expose_admin=False)
        assert len(wf_tools) == 1
        assert wf_tools[0]["name"] == "mindie_workflow"
        assert "reconcile" in wf_tools[0]["inputSchema"]["properties"]["action"]["enum"]
        assert "sim" in wf_tools[0]["inputSchema"]["properties"]["workflow"]["enum"]
        wf_bytes = len(json.dumps({"tools": list(wf_tools)}, separators=(",", ":")).encode("utf-8"))
        assert wf_bytes <= 450

        # Additive --surface all,workflow: 12 tools (all 11 default + mindie_workflow).
        combo_tools = build_tool_schemas(fam, dial, surface="all,workflow", expose_admin=False)
        assert len(combo_tools) == 12
        combo_names = {t["name"] for t in combo_tools}
        assert "kb_query" in combo_names and "mindie_workflow" in combo_names
        combo_meta = build_tool_metadata(fam, dial, surface="all,workflow", expose_admin=False)
        assert set(combo_meta) == combo_names

        # Live stdio session on --surface all,workflow runs tools/list, kb_query, remote tool, and mindie_workflow together!
        remote_sample = {
            "dsh": ("remote_read", {"path": path}),
            "oc": ("remote_read", {"path": path}),
            "cc": ("remote_Read", {"file_path": path}),
            "agy": ("remote_read_file", {"Path": path}),
            "codex": ("remote_read", {"path": path}),
            "kimi": ("remote_Read", {"path": path}),
        }[cli_host]
        resps = _rpc_roundtrip(
            [
                {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "kb_query", "arguments": {"query": "aclgraph"}}},
                {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": remote_sample[0], "arguments": remote_sample[1]}},
                {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "mindie_workflow", "arguments": {"action": "list"}}},
            ],
            surface="all,workflow",
            cli_host=cli_host,
            data_home=tmp_path / f"data_{cli_host}",
            executor=remote_kernel,
        )
        by_id = {r["id"]: r["result"] for r in resps}
        assert len(by_id[1]["tools"]) == 12
        assert by_id[2]["isError"] is False
        assert by_id[3]["isError"] is False
        assert "answer = 42" in by_id[3]["content"][0]["text"]
        assert by_id[4]["isError"] is False
        assert json.loads(by_id[4]["content"][0]["text"])["action"] == "list"


@pytest.mark.tier1
def test_p1c_workflow_reconcile_action_via_mcp(tmp_path: Path) -> None:
    """P0-4 / Codex #19: mindie_workflow exposes `reconcile` and resolves UNKNOWN_EXTERNAL cleanly."""
    data_home = tmp_path / "mcp_reconcile"
    state_dir = data_home / "campaigns"
    cid = "camp-reconcile-1"
    _seed_unknown_campaign(state_dir, cid=cid)

    resps = _rpc_roundtrip(
        [
            # Unknown key inside reconcile params -> rejected with input_repair listing valid keys.
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "mindie_workflow",
                    "arguments": {
                        "action": "reconcile",
                        "campaign_id": cid,
                        "params": {"unit": "u1", "resolved": "retryable", "evidence": "ok", "bogus": 1},
                    },
                },
            },
            # Missing required evidence -> rejected with input_repair.
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "mindie_workflow",
                    "arguments": {
                        "action": "reconcile",
                        "campaign_id": cid,
                        "params": {"unit": "u1", "resolved": "retryable"},
                    },
                },
            },
            # Valid reconcile -> resolves UNKNOWN_EXTERNAL to FAILED_RETRYABLE.
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "mindie_workflow",
                    "arguments": {
                        "action": "reconcile",
                        "campaign_id": cid,
                        "params": {
                            "unit": "u1",
                            "resolved": "retryable",
                            "evidence": "Verified remote process exited with no side effects",
                        },
                    },
                },
            },
        ],
        surface="workflow",
        data_home=data_home,
    )
    by_id = {r["id"]: r["result"] for r in resps}

    assert by_id[1]["isError"] is True
    err1 = json.loads(by_id[1]["content"][0]["text"])
    assert err1["error_code"] == "invalid_argument"
    assert err1["input_repair"]["field"] == "params.bogus"
    assert "evidence" in err1["input_repair"]["suggestion"]

    assert by_id[2]["isError"] is True
    err2 = json.loads(by_id[2]["content"][0]["text"])
    assert err2["error_code"] == "invalid_argument"
    assert err2["input_repair"]["field"] == "params.evidence"

    assert by_id[3]["isError"] is False
    ok3 = json.loads(by_id[3]["content"][0]["text"])
    assert ok3["ok"] is True
    assert ok3["action"] == "reconcile"
    assert ok3["previous_state"] == "UNKNOWN_EXTERNAL"
    assert ok3["resolved_state"] == "FAILED_RETRYABLE"


@pytest.mark.tier1
def test_p1c_workflow_strict_params_and_real_cli_dry_runs(tmp_path: Path) -> None:
    data_home = tmp_path / "mcp_strict_wf"
    state_dir = data_home / "campaigns"
    cid_unk = "camp-strict-unk"
    _seed_unknown_campaign(state_dir, cid=cid_unk)

    resps = _rpc_roundtrip(
        [
            # 1. Unknown key on start -> rejected with input_repair listing valid keys (NEVER silently dropped!).
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "mindie_workflow",
                    "arguments": {
                        "action": "start",
                        "workflow": "model-ceiling",
                        "params": {"model": "qwen3", "bogus_param": "ascend-a2", "dry_run": True},
                    },
                },
            },
            # 2. Unknown key on list -> rejected with input_repair.
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "mindie_workflow",
                    "arguments": {"action": "list", "params": {"unknown_filter": "x"}},
                },
            },
            # 3. RT-P2-001: String "false" for dry_run MUST be rejected strictly (no string-to-bool coercion!).
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "mindie_workflow",
                    "arguments": {
                        "action": "start",
                        "workflow": "calibrate-stack",
                        "campaign_id": "camp-str-false",
                        "params": {"profile": "quick", "dry_run": "false"},
                    },
                },
            },
            # 4. Non-boolean garbage for dry_run -> rejected with input_repair!
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "mindie_workflow",
                    "arguments": {
                        "action": "start",
                        "workflow": "calibrate-stack",
                        "params": {"profile": "quick", "dry_run": "definitely_maybe"},
                    },
                },
            },
            # 5. RT-P2-001: String "false" for reconcile_confirmed rejected with invalid_argument; bool False hits guard.
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "mindie_workflow",
                    "arguments": {
                        "action": "resume",
                        "campaign_id": cid_unk,
                        "params": {"reconcile_confirmed": "false"},
                    },
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 50,
                "method": "tools/call",
                "params": {
                    "name": "mindie_workflow",
                    "arguments": {
                        "action": "resume",
                        "campaign_id": cid_unk,
                        "params": {"reconcile_confirmed": False},
                    },
                },
            },
            # 6. Structured JSON array for `shapes` MUST be JSON-encoded (double quotes), NEVER Python repr!
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "mindie_workflow",
                    "arguments": {
                        "action": "start",
                        "workflow": "profile-capture",
                        "campaign_id": "camp-shapes-json",
                        "params": {
                            "mode": "msprof",
                            "command": "python infer.py",
                            "dry_run": True,
                            "shapes": [{"batch": 1, "seq": 1024}, {"batch": 4, "seq": 2048}],
                        },
                    },
                },
            },
            # 7. Mirror ALL calibrate-stack CLI flags (s4_capture_cmd, s4_trace_dir, require_sim_alignment, target->--host).
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "mindie_workflow",
                    "arguments": {
                        "action": "start",
                        "workflow": "calibrate-stack",
                        "campaign_id": "camp-cal-flags",
                        "params": {
                            "profile": "standard",
                            "target": "ascend-a2",
                            "s4_capture_cmd": "python run_1layer.py --out {output_dir}",
                            "s4_trace_dir": str(tmp_path / "s4_traces"),
                            "dry_run": True,
                            "with_1layer": True,
                            "enable_phase_b": True,
                            "require_sim_alignment": True,
                        },
                    },
                },
            },
            # 8. Conflicting target + host on calibrate-stack -> rejected cleanly!
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {
                    "name": "mindie_workflow",
                    "arguments": {
                        "action": "start",
                        "workflow": "calibrate-stack",
                        "params": {"target": "box-a", "host": "box-b"},
                    },
                },
            },
        ],
        surface="workflow",
        data_home=data_home,
    )
    by_id = {r["id"]: r["result"] for r in resps}

    # 1. Unknown key `bogus_param` on model-ceiling rejected with input_repair listing valid keys.
    assert by_id[1]["isError"] is True
    b1 = json.loads(by_id[1]["content"][0]["text"])
    assert b1["error_code"] == "invalid_argument"
    assert b1["input_repair"]["field"] == "params.bogus_param"
    assert "solve_mode" in b1["input_repair"]["suggestion"]

    # 2. Unknown key on list rejected with input_repair.
    assert by_id[2]["isError"] is True
    b2 = json.loads(by_id[2]["content"][0]["text"])
    assert b2["error_code"] == "invalid_argument"
    assert b2["input_repair"]["field"] == "params.unknown_filter"
    assert "limit" in b2["input_repair"]["suggestion"]

    # 3. RT-P2-001: dry_run="false" rejected strictly (no spawn, no coercion).
    assert by_id[3]["isError"] is True
    b3 = json.loads(by_id[3]["content"][0]["text"])
    assert b3["error_code"] == "invalid_argument"
    assert b3["input_repair"]["field"] == "params.dry_run"
    assert not (state_dir / "camp-str-false").exists()

    # 4. Invalid boolean rejected.
    assert by_id[4]["isError"] is True
    b4 = json.loads(by_id[4]["content"][0]["text"])
    assert b4["error_code"] == "invalid_argument"
    assert b4["input_repair"]["field"] == "params.dry_run"

    # 5. RT-P2-001: reconcile_confirmed="false" rejected at parameter validator; bool False hits reconcile guard.
    assert by_id[5]["isError"] is True
    b5 = json.loads(by_id[5]["content"][0]["text"])
    assert b5["error_code"] == "invalid_argument"
    assert b5["input_repair"]["field"] == "params.reconcile_confirmed"

    assert by_id[50]["isError"] is True
    b50 = json.loads(by_id[50]["content"][0]["text"])
    assert b50["error_code"] == "UNKNOWN_EXTERNAL_RECONCILE_REQUIRED"
    assert "has no attribute" not in b50["message"]
    assert "reconcile" in b50["message"].lower() or "unknown_external" in b50["message"].lower()

    assert {reply["id"] for reply in resps if reply["jsonrpc"] == "2.0"} == {1, 2, 3, 4, 5, 50, 6, 7, 8}
    for req_id, workflow, campaign in (
        (6, "profile-capture", "camp-shapes-json"), (7, "calibrate-stack", "camp-cal-flags"),
    ):
        result = by_id[req_id]
        body = json.loads(result["content"][0]["text"])
        assert result["isError"] is False, body
        assert (body["workflow"], body["mode"], body["exit_code"]) == (workflow, "sync", 0)
        assert body["payload"]["ephemeral_dry_run"] is True
        assert body["payload"]["counts"]["total"] == body["payload"]["counts"]["would_execute"]
        assert not (state_dir / campaign).exists()
    assert json.loads(by_id[6]["content"][0]["text"])["payload"]["counts"]["total"] == 6

    # 8. Conflicting target + host rejected.
    assert by_id[8]["isError"] is True
    b8 = json.loads(by_id[8]["content"][0]["text"])
    assert b8["error_code"] == "invalid_argument"


@pytest.mark.tier1
def test_p1c_workflow_cooperative_abort_no_deadlock(
    tmp_path: Path,
) -> None:
    """P1-3 / P0-4: MCP abort calls kernel.abort_campaign with unified cancel.request.json protocol and zero deadlock."""
    data_home = tmp_path / "mcp_abort"
    state_dir = data_home / "campaigns"
    cid = "camp-abort-active"
    cdir = _seed_unknown_campaign(state_dir, cid=cid)

    # Case A: Active lock held past wait_s -> kernel writes canonical cancel.request.json and MCP returns pending receipt.
    t0 = time.monotonic()
    with wf_kernel._campaign_lock(cdir, lock_wait_s=0.0):
        resps_locked = _rpc_roundtrip(
            [
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {
                        "name": "mindie_workflow",
                        "arguments": {
                            "action": "abort",
                            "campaign_id": cid,
                            "params": {"reason": "user_cancelled", "wait_s": 0.05},
                        },
                    },
                }
            ],
            surface="workflow",
            data_home=data_home,
        )
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0
    assert resps_locked[0]["result"]["isError"] is False
    doc_locked = json.loads(resps_locked[0]["result"]["content"][0]["text"])
    assert doc_locked["ok"] is True
    assert doc_locked["abort_requested"] is True
    assert doc_locked["pending"] is True
    assert doc_locked["state"] == "ABORT_REQUESTED"
    req_file = wf_kernel.cancel_request_path(cdir)
    assert req_file.name == "cancel.request.json"
    assert req_file.is_file()
    assert doc_locked["cancel_signal_path"] == str(req_file)
    assert not (cdir / "abort.request.json").exists()
    req_body = json.loads(req_file.read_text(encoding="utf-8"))
    assert req_body["schema"] == "mindie-campaign-cancel-request/1"
    assert req_body["campaign_id"] == cid
    assert req_body["reason"] == "user_cancelled"

    # Case B: Once lock is released, MCP abort finalizes pending-abort campaign to ABORTED and cleans cancel.request.json.
    resps_final = _rpc_roundtrip(
        [
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "mindie_workflow",
                    "arguments": {
                        "action": "abort",
                        "campaign_id": cid,
                        "params": {"reason": "finalize_after_lock"},
                    },
                },
            }
        ],
        surface="workflow",
        data_home=data_home,
    )
    assert resps_final[0]["result"]["isError"] is False
    doc_final = json.loads(resps_final[0]["result"]["content"][0]["text"])
    assert doc_final["state"] == "ABORTED"
    assert doc_final["exit_code"] == int(ExitCode.CANCELLED)
    assert not req_file.exists()
    assert not (cdir / "abort.request.json").exists()

    # Case C: Live locked controller observes canonical cancel.request.json written via MCP abort and stops cleanly!
    live_cid = "camp-abort-live-ctrl"
    live_spec = CampaignSpec(
        workflow_type=WorkflowType.PROFILE_CAPTURE,
        campaign_id=live_cid,
        env_fingerprint_id="env-live-abort",
        stages=(StageSpec(stage_id="S1", stage_order=0),),
        units=(
            WorkUnitSpec(unit_id="u1", stage_id="S1", unit_order=0),
            WorkUnitSpec(unit_id="u2", stage_id="S1", unit_order=1, upstream_unit_ids=("u1",)),
        ),
    )
    u1_started = threading.Event()
    executed: list[str] = []
    holder: dict[str, Any] = {}

    def _live_exec(ctx: UnitContext) -> UnitExecutionResult:
        executed.append(ctx.unit_spec.unit_id)
        if ctx.unit_spec.unit_id == "u1":
            u1_started.set()
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                if ctx.check_cancelled():
                    ctx.raise_if_cancelled()
                time.sleep(0.01)
        return UnitExecutionResult(state=UnitState.SUCCEEDED)

    def _run_bg() -> None:
        holder["summary"] = wf_kernel.CampaignKernel(state_dir).run(
            live_spec,
            _live_exec,
            options=WorkflowRunOptions(state_dir=state_dir, campaign_id=live_cid),
            install_signal_handlers=False,
        )

    th = threading.Thread(target=_run_bg, daemon=True)
    th.start()
    assert u1_started.wait(timeout=5.0)
    resps_live = _rpc_roundtrip(
        [
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "mindie_workflow",
                    "arguments": {
                        "action": "abort",
                        "campaign_id": live_cid,
                        "params": {"reason": "live_mcp_cancel", "wait_s": 3.0},
                    },
                },
            }
        ],
        surface="workflow",
        data_home=data_home,
    )
    th.join(timeout=5.0)
    assert not th.is_alive()
    assert resps_live[0]["result"]["isError"] is False
    doc_live = json.loads(resps_live[0]["result"]["content"][0]["text"])
    assert doc_live["state"] == "ABORTED"
    assert doc_live["exit_code"] == int(ExitCode.CANCELLED)
    assert holder["summary"].state is CampaignState.ABORTED
    assert executed == ["u1"]
    live_cdir = state_dir / live_cid
    assert not wf_kernel.cancel_request_path(live_cdir).exists()
    assert not (live_cdir / "abort.request.json").exists()


@pytest.mark.tier0
def test_p1c_all_repair_hint_keys_exist_in_family_schemas_and_kimi_fix() -> None:
    """P1-4: Fix Kimi remote_Bash background->run_in_background AND verify EVERY input_repair key exists in real schema."""
    _, kimi_hint = lookup_repair_hint("bash", "background", family="kimi")
    assert "run_in_background=true" in kimi_hint.suggestion
    assert " background=true" not in f" {kimi_hint.suggestion}"

    probe_keys: tuple[str, ...] = (
        "StartLine",
        "EndLine",
        "line_offset",
        "n_lines",
        "offset",
        "limit",
        "column_offset",
        "pages",
        "outline",
        "overwrite",
        "append",
        "mode",
        "Target",
        "Replacement",
        "oldString",
        "newString",
        "old_string",
        "new_string",
        "timeout",
        "timeoutMs",
        "yield_time_ms",
        "yield_ms",
        "WaitMsBeforeAsync",
        "background",
        "run_in_background",
        "cmd",
        "command",
        "CommandLine",
        "environment_id",
        "wait",
        "wait_ms",
        "host",
        "port",
        "user",
        "container",
        "file_path",
        "filePath",
        "Path",
        "path",
        "_mindie_bind_id",
        *sorted(FORBIDDEN_HOST_CONTROLS),
    )
    assign_re = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*=")

    for fam, dial, _cli_host in ALL_FAMILY_DIALECTS:
        tools = build_tool_schemas(fam, dial, surface="all", expose_admin=False)
        metas = build_tool_metadata(fam, dial, surface="all", expose_admin=False)
        for tool in tools:
            name = tool["name"]
            canon_op = metas[name].canonical_op
            if canon_op.startswith("kb_"):
                continue
            props = set(tool["inputSchema"]["properties"])
            for bad_key in probe_keys:
                if bad_key in props:
                    continue
                _code, hint = lookup_repair_hint(canon_op, bad_key, family=fam)
                if hint.expected != "<omit>":
                    assert hint.expected in props, (
                        f"{fam}/{name} ({canon_op}) rejected {bad_key!r} -> expected {hint.expected!r} "
                        f"not in schema props {sorted(props)}"
                    )
                for match in assign_re.finditer(hint.suggestion):
                    suggested_key = match.group(1)
                    assert suggested_key in props, (
                        f"{fam}/{name} ({canon_op}) rejected {bad_key!r} -> suggestion {hint.suggestion!r} "
                        f"names key {suggested_key!r} not in schema props {sorted(props)}"
                    )


@pytest.mark.tier0
def test_p1c_compute_watchdog_budget_dispatches_by_family_not_threshold() -> None:
    """P1-5: compute_watchdog_budget_s dispatches ms vs s strictly by host family/dialect, never raw_t > 600."""
    cc_meta = build_tool_metadata("claude_wb", "cc")["remote_Bash"]
    oc_meta = build_tool_metadata("canonical", "opencode")["remote_bash"]
    kimi_meta = build_tool_metadata("kimi", "kimi")["remote_Bash"]

    # Claude/WB: timeout is in ms (500ms = 0.5s -> clamped up to default 120s, NOT 500s!).
    assert compute_watchdog_budget_s(cc_meta, {"command": "echo hi", "timeout": 500}, family="claude_wb") == (120.0, 150.0)
    assert compute_watchdog_budget_s(cc_meta, {"command": "sleep 200", "timeout": 300_000}, family="claude_wb") == (300.0, 330.0)

    # OpenCode: timeout caps the watchdog in ms, with a 1s floor.
    assert compute_watchdog_budget_s(oc_meta, {"command": "echo hi", "timeout": 500}, family="oc") == (1.0, 31.0)
    assert compute_watchdog_budget_s(
        oc_meta, {"command": "echo hi", "timeout": 500}, family="canonical", dialect="opencode"
    ) == (1.0, 31.0)
    assert compute_watchdog_budget_s(
        oc_meta, {"command": "sleep 200", "timeout": 300_000}, family="canonical", dialect="opencode"
    ) == (120.0, 150.0)

    # Kimi: timeout is in seconds (300s -> 300s, 900s -> capped at 600s, NEVER misread as 0.9s!).
    assert compute_watchdog_budget_s(kimi_meta, {"command": "sleep 200", "timeout": 300}, family="kimi") == (300.0, 330.0)
    assert compute_watchdog_budget_s(kimi_meta, {"command": "train", "timeout": 900}, family="kimi") == (600.0, 630.0)


@pytest.mark.tier0
def test_p1c_kb_property_descriptions_within_954_bytes_and_password_target_hints() -> None:
    """P1-6 & Codex #30: KB property descriptions fit <= 954 B; password & target hints match CLI contract."""
    kb_tools = build_tool_schemas("canonical", "canonical", surface="kb", expose_admin=False)
    kb_by_name = {t["name"]: t for t in kb_tools}
    kb_sum = sum(len(json.dumps(t, separators=(",", ":")).encode("utf-8")) for t in kb_tools)
    kb_arr = len(json.dumps(list(kb_tools), separators=(",", ":")).encode("utf-8"))
    assert kb_sum <= 954
    assert kb_arr <= 954

    # SDK hints stay available. The compact host projection may remove prose
    # only, preserving every machine-readable constraint in both contracts.
    for tool in generate_mcp_tool_schemas():
        schema = tool["inputSchema"]
        assert any(
            isinstance(prop.get("description"), str) and prop["description"].strip()
            for prop in schema["properties"].values()
        )
        for prop in schema["properties"].values():
            prop.pop("description", None)
        assert kb_by_name[tool["name"]]["inputSchema"] == schema
        assert schema["additionalProperties"] is False
        assert schema["properties"]["conditions"]["type"] == "object"

    # Password rejection hints in BOTH schemas.py and router.py use `mindie remote auth setup <target> --prompt`.
    _, pw_hint = lookup_repair_hint("bash", "password", family="canonical")
    assert "mindie remote auth setup <target> --prompt" in pw_hint.suggestion

    router = MCPRouter()
    router.bind_session(resolve_host_session(cli_host="dsh"))
    pw_resp = router.call_tool("remote_bash", {"command": "ls", "password": "secret"})
    assert pw_resp["isError"] is True
    pw_body = json.loads(pw_resp["content"][0]["text"])
    assert "mindie remote auth setup <target> --prompt" in pw_body["input_repair"]["suggestion"]

    # Target syntax clearly specifies `<registered-alias>` and `host:port` (never misleading `host[:port]`).
    remote_tools = build_tool_schemas("canonical", "canonical", surface="remote", expose_admin=False)
    target_desc = remote_tools[0]["inputSchema"]["properties"]["target"]["description"]
    assert "<registered-alias>" in target_desc
    assert "host:port" in target_desc
    assert "host[:port]" not in target_desc


@pytest.mark.tier1
def test_p1c_update_check_unified_cache_state_and_channel_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MCP maintenance fetches the saved channel and gives the environment override precedence."""
    cfg_home = tmp_path / "cfg"
    data_home = tmp_path / "data"
    cache_home = tmp_path / "cache"
    cfg_home.mkdir(parents=True)
    data_home.mkdir(parents=True)
    cache_home.mkdir(parents=True)
    monkeypatch.setenv("MINDIE_CONFIG_HOME", str(cfg_home))
    monkeypatch.setenv("MINDIE_DATA_HOME", str(data_home))
    monkeypatch.setenv("MINDIE_CACHE_HOME", str(cache_home))
    monkeypatch.setenv("REMOTE_DEV_STATE_DIR", str(tmp_path / "remote-state"))

    state_path = cache_home / "update-state.json"
    config_path = cfg_home / "config.json"
    config_path.write_text("{malformed", encoding="utf-8")
    monkeypatch.delenv("MINDIE_CHANNEL_URL", raising=False)
    monkeypatch.setenv("MINDIE_UPDATE_CHANNEL_URL", "https://legacy.example/release-channel.json")
    monkeypatch.delenv("MINDIE_DISABLE_UPDATE_CHECK", raising=False)
    monkeypatch.setenv("MINDIE_OFFLINE", "0")
    srv = create_server(in_stream=io.BytesIO(), out_stream=io.BytesIO(), data_home=data_home)
    snapshots = []
    register_trace_sink(snapshots.append)
    try:
        srv._run_update_check(data_home)
    finally:
        register_trace_sink(None)
    [failure] = [snapshot for snapshot in snapshots if snapshot.command_or_tool == "mcp.update_check"]
    assert failure.error_code == "CHANNEL_CONFIG_INVALID"
    assert failure.outcome.value == "failed"
    assert "Invalid saved channel configuration" in failure.original_error
    assert not state_path.exists()

    release_base = "https://gitcode.com/Ascend/MindIE-Agent/releases/download/v9.9.9"
    channel = {
        "schema": "mindie-release-channel/1",
        "version": "9.9.9",
        "revision": 99,
        "published_at": "2026-12-01T00:00:00Z",
        "package": {
            "wheelhouse_url": f"{release_base}/mindie-agent-9.9.9-wheelhouse.tar.gz",
            "wheelhouse_sha256": "a" * 64,
            "wheelhouse_bytes": 4096,
            "sha256sums_url": f"{release_base}/SHA256SUMS",
        },
        "corpora": {
            "repo": "Ascend/MindIE-Agent", "snapshot_tag": "v9.9.9",
            "bundle_url": f"{release_base}/mindie-corpora-9.9.9.tar.gz",
            "bundle_sha256": "b" * 64, "bundle_bytes": 2048,
        },
        "host_compat": {host: ">=0.1.0" for host in ALL_HOST_IDS},
    }
    manifests = {
        "/saved/release-channel.json": channel,
        "/override/release-channel.json": {**channel, "revision": 100},
    }
    requested_paths: list[str] = []

    class ReleaseHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            requested_paths.append(self.path)
            if self.path not in manifests:
                self.send_error(404)
                return
            body = json.dumps(manifests[self.path]).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    openssl = shutil.which("openssl")
    assert openssl is not None, "OpenSSL is required for the loopback update-channel TLS test"
    cert_config = tmp_path / "openssl.cnf"
    cert_config.write_text(
        "[req]\nprompt = no\ndistinguished_name = dn\nx509_extensions = tls\n"
        "[dn]\nCN = 127.0.0.1\n[tls]\n"
        "subjectAltName = IP:127.0.0.1\n"
        "basicConstraints = critical,CA:TRUE\n"
        "keyUsage = critical,digitalSignature,keyEncipherment,keyCertSign\n"
        "subjectKeyIdentifier = hash\n"
        "extendedKeyUsage = serverAuth\n",
        encoding="utf-8", newline="\n",
    )
    cert, key = tmp_path / "channel.pem", tmp_path / "channel.key"
    generated = run_owned(ProcessSpec(
        (openssl, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
         "-config", str(cert_config), "-out", str(cert), "-keyout", str(key)),
        Deadline.from_timeout(15),
    ))
    assert generated.exit_code == 0, generated.stderr
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(cert, key)
    monkeypatch.setenv("MINDIE_CA_BUNDLE", str(cert))
    monkeypatch.delenv("MINDIE_INSECURE_TLS", raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")

    out = io.BytesIO()
    srv = create_server(
        in_stream=io.BytesIO(b'{"jsonrpc":"2.0","id":1,"method":"ping"}\n'),
        out_stream=out, data_home=data_home, enable_update_check=False,
    )
    with HTTPServer(("127.0.0.1", 0), ReleaseHandler) as httpd:
        httpd.socket = tls.wrap_socket(httpd.socket, server_side=True)
        origin = f"https://127.0.0.1:{httpd.server_port}"
        saved_url = f"{origin}/saved/release-channel.json"
        env_url = f"{origin}/override/release-channel.json"
        config_path.write_text(json.dumps({"channel_url": saved_url}), encoding="utf-8")
        monkeypatch.setenv("MINDIE_UPDATE_CHANNEL_URL", f"{origin}/legacy/release-channel.json")
        worker = threading.Thread(target=httpd.serve_forever, daemon=True)
        worker.start()
        try:
            monkeypatch.setenv("MINDIE_OFFLINE", "1")
            srv._run_update_check(data_home)
            assert not state_path.exists()
            assert requested_paths == []

            monkeypatch.setenv("MINDIE_OFFLINE", "0")
            srv._run_update_check(data_home)
            srv._run_update_check(data_home)
            assert requested_paths == ["/saved/release-channel.json"]
            written = json.loads(state_path.read_text(encoding="utf-8"))
            assert written["schema"] == "mindie-update-state/1"
            assert written["channel_url"] == saved_url
            assert (written["available_version"], written["available_revision"]) == ("9.9.9", 99)

            monkeypatch.setenv("MINDIE_CHANNEL_URL", env_url)
            config_path.write_text("{malformed", encoding="utf-8")
            srv._run_update_check(data_home)
            assert requested_paths == ["/saved/release-channel.json", "/override/release-channel.json"]
            written = json.loads(state_path.read_text(encoding="utf-8"))
            assert written["channel_url"] == env_url
            assert (written["available_version"], written["available_revision"]) == ("9.9.9", 100)
            cached = read_cached_channel_entry(channel_url=env_url, cache_home=cache_home)
            assert cached is not None and cached.channel.revision == 100
        finally:
            httpd.shutdown()
            worker.join(timeout=2)
            assert not worker.is_alive()
    assert not (data_home / "runtime" / "update-check-state.json").exists()
    assert srv.serve() == 0
    assert json.loads(out.getvalue()) == {"jsonrpc": "2.0", "id": 1, "result": {}}


@pytest.mark.tier1
def test_p1c_rt_live_009_missing_campaign_returns_clean_campaign_not_found(tmp_path: Path) -> None:
    """RT-LIVE-009 [P0]: CampaignNotFoundError on missing campaign returns CAMPAIGN_NOT_FOUND, never AttributeError/unknown."""
    data_home = tmp_path / "mcp_missing_camp"
    missing_id = "wf_does_not_exist"
    reqs = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "mindie_workflow", "arguments": {"action": "status", "campaign_id": missing_id}},
        },
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "mindie_workflow", "arguments": {"action": "inspect", "campaign_id": missing_id}},
        },
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "mindie_workflow", "arguments": {"action": "abort", "campaign_id": missing_id}},
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "mindie_workflow", "arguments": {"action": "resume", "campaign_id": missing_id}},
        },
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "mindie_workflow",
                "arguments": {
                    "action": "reconcile",
                    "campaign_id": missing_id,
                    "params": {"unit": "u1", "resolved": "retryable", "evidence": "verified"},
                },
            },
        },
    ]
    resps = _rpc_roundtrip(reqs, surface="workflow", cli_host="codex", data_home=data_home)
    by_id = {r["id"]: r["result"] for r in resps}
    for req_id in (1, 2, 3, 4, 5):
        res = by_id[req_id]
        assert res["isError"] is True
        wire = res["content"][0]["text"]
        assert "AttributeError" not in wire
        assert "has no attribute" not in wire
        assert "ps -ef" not in wire
        body = json.loads(wire)
        assert body["error_code"] == "CAMPAIGN_NOT_FOUND", f"req {req_id} got {body}"
        assert body["effect_state"] == "not_applied"
        assert body["submission_state"] == "not_sent"
        assert body["outcome"] == "failed"
        assert body["reportable"] is False
        assert body.get("reconcile_command") is None
        assert missing_id in body["message"]
        assert "workflow list" in str(body.get("remediation") or "")


@pytest.mark.tier1
def test_p1c_rt_live_018_default_pool_calls_no_premature_saturation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    remote_kernel: InProcessKernelExecutor,
) -> None:
    """Default MCP lanes admit eight reads and four mutations independently."""
    monkeypatch.delenv("MINDIE_MCP_READ_WORKERS", raising=False)
    monkeypatch.delenv("MINDIE_MCP_MUT_WORKERS", raising=False)

    read_barrier = threading.Barrier(8, timeout=3.0)
    mut_barrier = threading.Barrier(4, timeout=3.0)

    class SynchronizedExecutor:
        def execute(self, op: KernelOp, ctx: RequestContext) -> KernelResult:
            barrier = read_barrier if isinstance(op, RemoteLsOp) else mut_barrier
            barrier.wait()
            return remote_kernel.execute(op, ctx)

    listing = {"name": "remote_ls", "arguments": {"path": str(tmp_path)}}
    # Establish the worker connection before testing simultaneous dispatch.
    [warmup] = _rpc_roundtrip(
        [{"jsonrpc": "2.0", "id": 0, "method": "tools/call", "params": listing}],
        surface="all", executor=remote_kernel, data_home=tmp_path / "data_pool",
    )
    assert warmup["result"]["isError"] is False, warmup

    # 1. Eight reads and four simultaneous mutations using the default pool settings.
    reqs: list[dict[str, Any]] = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}]
    for i in range(8):
        reqs.append(
            {
                "jsonrpc": "2.0",
                "id": 10 + i,
                "method": "tools/call",
                "params": listing,
            }
        )
    write_paths = [tmp_path / f"new-{i}.txt" for i in range(4)]
    for i, path in enumerate(write_paths):
        reqs.append(
            {
                "jsonrpc": "2.0",
                "id": 30 + i,
                "method": "tools/call",
                "params": {"name": "remote_write", "arguments": {"path": str(path), "content": "x"}},
            }
        )
    raw_in = b"".join(json.dumps(r, separators=(",", ":")).encode("utf-8") + b"\n" for r in reqs)
    out = io.BytesIO()
    srv = create_server(
        cli_host="dsh",
        surface="all",
        in_stream=io.BytesIO(raw_in),
        out_stream=out,
        executor=SynchronizedExecutor(),
        data_home=tmp_path / "data_pool",
        expose_admin=False,
        enable_update_check=False,
        eof_drain_s=10.0,
    )
    assert srv.serve() == 0
    msgs = [json.loads(ln) for ln in out.getvalue().splitlines() if ln.strip()]
    by_id = {m["id"]: m["result"] for m in msgs}
    for rid in (*range(10, 18), *range(30, 34)):
        assert by_id[rid]["isError"] is False, f"Concurrent call id={rid} saturated/failed: {by_id[rid]}"
    assert [path.read_text(encoding="utf-8") for path in write_paths] == ["x"] * 4

    # 2. Pipeline 12 workflow reads in batches within the default eight-request cap.
    for request_ids in (range(100, 108), range(108, 112)):
        wf_in = b"".join(
            json.dumps({
                "jsonrpc": "2.0", "id": req_id, "method": "tools/call",
                "params": {"name": "mindie_workflow", "arguments": {"action": "list"}},
            }).encode("utf-8") + b"\n"
            for req_id in request_ids
        )
        wf_out = io.BytesIO()
        wf_srv = create_server(
            cli_host="codex", surface="workflow", in_stream=io.BytesIO(wf_in), out_stream=wf_out,
            data_home=tmp_path / "data_wf_burst", expose_admin=False, enable_update_check=False,
            eof_drain_s=10.0,
        )
        assert wf_srv.serve() == 0
        wf_msgs = [json.loads(line) for line in wf_out.getvalue().splitlines()]
        assert sorted(msg["id"] for msg in wf_msgs) == list(request_ids)
        for msg in wf_msgs:
            assert msg["result"]["isError"] is False, msg
