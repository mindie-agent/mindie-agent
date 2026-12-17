# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier-0/Tier-1 tests for opt-in MCP `--surface workflow` (`mindie_workflow`, <= 450 B, zero _meta)."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import io
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.mcp import __main__ as mcp_main
from mindie_agent.mcp.api import AdapterFamily, DialectVariant
from mindie_agent.mcp.host_detect import VALID_SURFACES, parse_surface
from mindie_agent.mcp.schemas import (
    FORBIDDEN_HOST_CONTROLS,
    MAX_TOOLS_LIST_BYTES,
    MAX_TOOLS_LIST_TOKENS,
    build_tool_metadata,
    build_tool_schemas,
)
from mindie_agent.mcp.server import create_server
from mindie_agent.workflows.api import (
    CampaignSpec,
    CampaignState,
    FailureClass,
    StageSpec,
    UnitContext,
    UnitExecutionResult,
    UnitState,
    WorkflowType,
    WorkUnitSpec,
)
from mindie_agent.workflows.kernel import CampaignKernel

REPO_ROOT = Path(__file__).resolve().parents[2]
MCP_DIR = REPO_ROOT / "mindie_agent" / "mcp"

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
    iso = tmp_path / "iso_mcp_wf"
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
    surface: str = "workflow",
    cli_host: str = "dsh",
    workflow_handler: Any = None,
    data_home: Path | None = None,
) -> list[dict[str, Any]]:
    raw_in = b"".join(
        json.dumps(req, separators=(",", ":")).encode("utf-8") + b"\n" for req in requests
    )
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
        eof_drain_s=20.0,
        read_soft_cap=8,
        mut_soft_cap=6,
    )
    assert srv.serve() == 0
    return [json.loads(ln) for ln in out.getvalue().splitlines() if ln.strip()]


def _snapshot_tree(root: Path) -> dict[str, tuple[int, int]]:
    if not root.exists():
        return {}
    snap: dict[str, tuple[int, int]] = {}
    for p in sorted(root.rglob("*")):
        st = p.stat()
        mtime = 0 if p.name.endswith("-shm") else st.st_mtime_ns
        snap[p.relative_to(root).as_posix()] = (st.st_size, mtime)
    return snap


def _seed_sample_campaigns(state_dir: Path) -> dict[str, str]:
    kernel = CampaignKernel(state_dir=state_dir)

    spec_ok = CampaignSpec(
        workflow_type=WorkflowType.CALIBRATE_STACK,
        campaign_id="camp-mcp-ok",
        stages=(StageSpec(stage_id="S1", stage_order=0),),
        units=(WorkUnitSpec(unit_id="u1", stage_id="S1", unit_order=0, params={"idx": 1}),),
    )

    def _ok_exec(ctx: UnitContext) -> UnitExecutionResult:
        out_f = ctx.work_dir / "u1.json"
        out_f.parent.mkdir(parents=True, exist_ok=True)
        out_f.write_text('{"ok":true}\n', encoding="utf-8")
        art = ctx.register_artifact(name="u1_out", path=out_f, kind="report")
        return UnitExecutionResult(state=UnitState.SUCCEEDED, artifacts=(art,), summary={"ok": True})

    assert kernel.run(spec_ok, _ok_exec, install_signal_handlers=False).state is CampaignState.SUCCEEDED

    spec_part = CampaignSpec(
        workflow_type=WorkflowType.CALIBRATE_STACK,
        campaign_id="camp-mcp-partial",
        max_failures=1,
        stages=(StageSpec(stage_id="S1", stage_order=0),),
        units=(WorkUnitSpec(unit_id="u_retry", stage_id="S1", unit_order=0, params={"k": 1}, max_retries=0),),
    )

    def _fail_retry(_ctx: UnitContext) -> UnitExecutionResult:
        return UnitExecutionResult(
            state=UnitState.FAILED_RETRYABLE,
            failure_class=FailureClass.RETRYABLE_TRANSIENT,
            error_code="TRANSIENT",
            message="temporary error",
        )

    assert kernel.run(spec_part, _fail_retry, install_signal_handlers=False).state is CampaignState.PARTIAL
    return {"ok": "camp-mcp-ok", "partial": "camp-mcp-partial"}


@pytest.mark.tier0
def test_workflow_surface_schema_budget_and_default_surface_zero_overhead() -> None:
    """The opt-in workflow schema includes sim within the existing 450 B budget."""
    assert "workflow" in VALID_SURFACES
    assert parse_surface("workflow") == "workflow"
    ns = mcp_main.build_parser().parse_args(["serve", "--host", "codex", "--surface", "workflow"])
    assert (ns.host, ns.surface) == ("codex", "workflow")
    assert "workflow" in mcp_main.build_parser().format_help()

    for fam, dial, cli_host in ALL_FAMILY_DIALECTS:
        # 1. Opt-in --surface workflow: 1 tool, <= 450 B, includes reconcile action.
        wf_tools = build_tool_schemas(fam, dial, surface="workflow", expose_admin=False)
        assert len(wf_tools) == 1
        assert wf_tools[0]["name"] == "mindie_workflow"
        wf_compact = json.dumps({"tools": list(wf_tools)}, separators=(",", ":")).encode("utf-8")
        assert len(wf_compact) <= 450, f"workflow surface exceeded 450 B: {len(wf_compact)}"
        assert "reconcile" in wf_tools[0]["inputSchema"]["properties"]["action"]["enum"]
        assert "sim" in wf_tools[0]["inputSchema"]["properties"]["workflow"]["enum"]
        assert wf_tools[0]["inputSchema"]["additionalProperties"] is False

        wf_meta = build_tool_metadata(fam, dial, surface="workflow", expose_admin=False)
        assert set(wf_meta) == {"mindie_workflow"}
        m = wf_meta["mindie_workflow"]
        assert m.readonly_actions == frozenset({"status", "list", "inspect"})
        assert m.action_param == "action"
        assert m.default_timeout_s == 30.0
        assert m.cleanup_grace_s == 10.0
        assert m.max_timeout_s == 120.0

        # 2. Default --surface all: +0 B workflow tools, exact 11/12 tools within ceilings.
        all_tools = build_tool_schemas(fam, dial, surface="all", expose_admin=False)
        assert len(all_tools) == 11
        assert "mindie_workflow" not in {t["name"] for t in all_tools}
        all_compact = json.dumps({"tools": list(all_tools)}, separators=(",", ":")).encode("utf-8")
        assert len(all_compact) <= MAX_TOOLS_LIST_BYTES
        assert math.ceil(len(all_compact) / 3.5) <= MAX_TOOLS_LIST_TOKENS

        all_adm = build_tool_schemas(fam, dial, surface="all", expose_admin=True)
        assert len(all_adm) == 12
        assert "mindie_workflow" not in {t["name"] for t in all_adm}
        all_adm_compact = json.dumps({"tools": list(all_adm)}, separators=(",", ":")).encode("utf-8")
        assert len(all_adm_compact) <= MAX_TOOLS_LIST_BYTES
        assert math.ceil(len(all_adm_compact) / 3.5) <= MAX_TOOLS_LIST_TOKENS

        kb_tools = build_tool_schemas(fam, dial, surface="kb", expose_admin=False)
        kb_bytes = sum(len(json.dumps(t, separators=(",", ":")).encode("utf-8")) for t in kb_tools)
        assert kb_bytes <= 954

        # 3. Live JSON-RPC tools/list on --surface workflow returns exact 1 tool <= 450 B.
        resps = _rpc_roundtrip(
            [{"jsonrpc": "2.0", "id": 1, "method": "tools/list"}],
            surface="workflow",
            cli_host=cli_host,
        )
        assert len(resps) == 1
        tools_wire = resps[0]["result"]["tools"]
        assert len(tools_wire) == 1
        assert tools_wire[0]["name"] == "mindie_workflow"
        assert len(json.dumps({"tools": tools_wire}, separators=(",", ":")).encode("utf-8")) <= 450


@pytest.mark.tier1
def test_cold_calls_list_status_inspect_dry_run_and_abort(
    tmp_path: Path,
) -> None:
    """Observe, dry-run, and abort workflows using cold JSON-RPC tools/call frames."""
    data_home = tmp_path / "mcp_data"
    state_dir = data_home / "campaigns"

    # 1. Cold `list` on absent state_dir writes 0 bytes (zero-write read-only).
    resps_empty = _rpc_roundtrip(
        [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "mindie_workflow", "arguments": {"action": "list"}},
            }
        ],
        surface="workflow",
        data_home=data_home,
    )
    assert resps_empty[0]["result"]["isError"] is False
    body_empty = json.loads(resps_empty[0]["result"]["content"][0]["text"])
    assert body_empty["total"] == 0
    assert body_empty["campaigns"] == []
    assert not data_home.exists()

    # 2. Seed campaigns and run read-only list/status/inspect with 0 disk mutations.
    ids = _seed_sample_campaigns(state_dir)
    before = _snapshot_tree(data_home)
    resps_ro = _rpc_roundtrip(
        [
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {"name": "mindie_workflow", "arguments": {"action": "list"}},
            },
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {
                    "name": "mindie_workflow",
                    "arguments": {"action": "status", "campaign_id": ids["ok"]},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {
                    "name": "mindie_workflow",
                    "arguments": {"action": "inspect", "campaign_id": ids["ok"]},
                },
            },
        ],
        surface="workflow",
        data_home=data_home,
    )
    by_id = {r["id"]: r["result"] for r in resps_ro}
    assert by_id[10]["isError"] is False
    assert json.loads(by_id[10]["content"][0]["text"])["total"] == 2
    assert by_id[11]["isError"] is False
    assert json.loads(by_id[11]["content"][0]["text"])["state"] == "SUCCEEDED"
    assert by_id[12]["isError"] is False
    assert len(json.loads(by_id[12]["content"][0]["text"])["units"]) == 1
    assert _snapshot_tree(data_home) == before

    # 3. `start` with dry_run=True runs fast in-process with 0 disk writes.
    resps_dry = _rpc_roundtrip(
        [
            {
                "jsonrpc": "2.0",
                "id": 20,
                "method": "tools/call",
                "params": {
                    "name": "mindie_workflow",
                    "arguments": {
                        "action": "start",
                        "workflow": "calibrate-stack",
                        "params": {"profile": "quick", "dry_run": True},
                    },
                },
            }
        ],
        surface="workflow",
        data_home=data_home,
    )
    assert resps_dry[0]["result"]["isError"] is False
    dry_doc = json.loads(resps_dry[0]["result"]["content"][0]["text"])
    assert dry_doc["ok"] is True
    assert dry_doc["mode"] == "sync"
    assert dry_doc["workflow"] == "calibrate-stack"
    assert dry_doc["campaign_id"] is None
    assert dry_doc["persisted"] is False
    assert dry_doc["ephemeral_dry_run"] is True
    assert dry_doc["effect_state"] == "not_applied"
    assert isinstance(dry_doc.get("next_action"), str) and "dry_run" in dry_doc["next_action"]
    assert dry_doc["payload"]["campaign_id"] is None
    assert dry_doc["payload"]["persisted"] is False
    assert dry_doc["payload"]["ephemeral_dry_run"] is True
    assert dry_doc["payload"]["resume_command"] == ""
    assert _snapshot_tree(data_home) == before

    # 4. Abort a persisted campaign through its real ledger.
    [reply] = _rpc_roundtrip(
        [{
            "jsonrpc": "2.0", "id": 32, "method": "tools/call",
            "params": {
                "name": "mindie_workflow",
                "arguments": {
                    "action": "abort", "campaign_id": ids["partial"], "params": {"reason": "mcp-stop-test"},
                },
            },
        }],
        surface="workflow", data_home=data_home,
    )
    assert (reply["jsonrpc"], reply["id"]) == ("2.0", 32)
    assert reply["result"]["isError"] is False
    aborted = json.loads(reply["result"]["content"][0]["text"])
    assert (aborted["state"], aborted["campaign_id"]) == ("ABORTED", ids["partial"])
    status = CampaignKernel(state_dir).status(ids["partial"])
    assert status and status.state is CampaignState.ABORTED


@pytest.mark.tier0
def test_workflow_surface_di_callback_64k_spill_and_security_guards(tmp_path: Path) -> None:
    """DI callback works, oversized (>64 KiB) payloads emit SpillPointer, and reserved/forbidden keys fail."""
    data_home = tmp_path / "spill_data"
    seen_calls: list[tuple[Mapping[str, Any], str]] = []

    def _custom_handler(args: Mapping[str, Any], op_id: str) -> dict[str, Any]:
        seen_calls.append((dict(args), op_id))
        if args.get("action") == "resume":
            return {
                "ok": True,
                "action": "resume",
                "campaign_id": args.get("campaign_id"),
                "giant_table": "X" * 80_000,
            }
        return {"ok": True, "action": args.get("action"), "op_id": op_id}

    resps = _rpc_roundtrip(
        [
            # 1. Normal DI call
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "mindie_workflow", "arguments": {"action": "list"}},
            },
            # 2. Oversized > 64 KiB payload -> truncated + SpillPointer
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "mindie_workflow",
                    "arguments": {"action": "resume", "campaign_id": "big-camp"},
                },
            },
            # 3. Reserved _mindie_* key at top-level -> forbidden_reserved_key
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "mindie_workflow",
                    "arguments": {"action": "list", "_mindie_bind_id": "forged"},
                },
            },
            # 4. Forbidden host control inside params -> forbidden_host_control
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "mindie_workflow",
                    "arguments": {
                        "action": "start",
                        "workflow": "calibrate-stack",
                        "params": {"dangerouslyDisableSandbox": True},
                    },
                },
            },
            # 5. Forbidden password key at top-level -> forbidden_host_control
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "mindie_workflow",
                    "arguments": {"action": "list", "password": "secret"},
                },
            },
            # 6. Unknown tool on workflow surface -> unknown_tool
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "remote_read", "arguments": {"path": "/etc/hostname"}},
            },
        ],
        surface="workflow",
        workflow_handler=_custom_handler,
        data_home=data_home,
    )
    by_id = {r["id"]: r["result"] for r in resps}

    assert by_id[1]["isError"] is False
    assert json.loads(by_id[1]["content"][0]["text"])["ok"] is True
    assert len(seen_calls) == 2

    # Spill verification (< 64 KiB wire text + real spill file with matching sha256)
    assert by_id[2]["isError"] is False
    wire_text = by_id[2]["content"][0]["text"]
    assert len(wire_text.encode("utf-8")) < 64 * 1024
    spill_doc = json.loads(wire_text)
    assert spill_doc["truncated"] is True
    assert spill_doc["campaign_id"] == "big-camp"
    spill_path = Path(spill_doc["spill"]["path"])
    assert spill_path.is_file()
    spilled = spill_path.read_bytes()
    assert len(spilled) == spill_doc["spill"]["bytes"] > 64 * 1024
    assert hashlib.sha256(spilled).hexdigest() == spill_doc["spill"]["sha256"]
    assert json.loads(spilled)["giant_table"] == "X" * 80_000

    # Security rejections (handler NEVER invoked on rejected calls -> len(seen_calls) stays 2)
    assert by_id[3]["isError"] is True
    assert json.loads(by_id[3]["content"][0]["text"])["error_code"] == "forbidden_reserved_key"

    assert by_id[4]["isError"] is True
    assert json.loads(by_id[4]["content"][0]["text"])["error_code"] == "forbidden_host_control"

    assert by_id[5]["isError"] is True
    assert json.loads(by_id[5]["content"][0]["text"])["error_code"] == "forbidden_host_control"

    assert by_id[6]["isError"] is True
    assert json.loads(by_id[6]["content"][0]["text"])["error_code"] == "unknown_tool"
    assert {"dangerouslyDisableSandbox", "password"} <= FORBIDDEN_HOST_CONTROLS


@pytest.mark.tier0
def test_mcp_router_budget_and_zero_static_workflow_imports() -> None:
    """router.py stays <250 business lines and mcp/** has 0 static `mindie_agent.workflows` imports."""
    lic_spec = importlib.util.spec_from_file_location(
        "check_license_headers", REPO_ROOT / "scripts" / "ci" / "check_license_headers.py"
    )
    assert lic_spec is not None and lic_spec.loader is not None
    lic_mod = importlib.util.module_from_spec(lic_spec)
    lic_spec.loader.exec_module(lic_mod)

    router_src = (MCP_DIR / "router.py").read_text(encoding="utf-8")
    router_biz_lines = lic_mod.strip_license_header(router_src).splitlines()
    assert len(router_biz_lines) < 250, f"router.py exceeded 250 lines: {len(router_biz_lines)}"

    violations: list[str] = []
    for py_file in sorted(MCP_DIR.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "mindie_agent.workflows" or alias.name.startswith("mindie_agent.workflows."):
                        violations.append(f"{py_file.name}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module and (
                node.module == "mindie_agent.workflows" or node.module.startswith("mindie_agent.workflows.")
            ):
                violations.append(f"{py_file.name}:{node.lineno}: from {node.module}")
    assert violations == [], "Static mcp -> workflows import violation:\n" + "\n".join(violations)
