# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave 3 Pass 1 deep-review regression tests for mcp/{server,router,adapters}.py."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path

import pytest
from mindie_agent.mcp import api as m
from mindie_agent.mcp.host_detect import resolve_host_session
from mindie_agent.mcp.router import MCPRouter
from mindie_agent.mcp.server import create_server


@pytest.mark.tier1
def test_w3_mcp_server_sweep_truncated_and_broken_pipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. _run_update_check calls sweep_trash without invalid min_age_s kwarg.
    trash_dir = tmp_path / "runtime" / ".trash"
    trash_dir.mkdir(parents=True)
    monkeypatch.setenv("MINDIE_OFFLINE", "1")
    srv = create_server(in_stream=io.BytesIO(), out_stream=io.BytesIO(), data_home=tmp_path, enable_update_check=False)
    srv._run_update_check(tmp_path, tmp_path / "cache")

    # 2. Truncated Content-Length frame exits non-zero (1) instead of 0.
    msg = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}).encode("utf-8")
    trunc = f"Content-Length: {len(msg)}\r\n\r\n".encode("ascii") + msg[:-1]
    srv_trunc = create_server(in_stream=io.BytesIO(trunc), out_stream=io.BytesIO(), data_home=tmp_path, enable_update_check=False)
    assert srv_trunc.serve() == 1

    # 3. Broken output pipe during tool execution exits non-zero (1).
    call_line = json.dumps({
        "jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": {"name": "kb_query", "arguments": {"query": "aclgraph"}},
    }).encode() + b"\n"
    reader_fd, writer_fd = os.pipe()
    os.close(reader_fd)
    receipts: list[m.KernelResult] = []
    with os.fdopen(writer_fd, "wb", buffering=0) as out:
        srv_broken = create_server(
            cli_host="dsh", in_stream=io.BytesIO(call_line), out_stream=out,
            on_receipt=receipts.append, data_home=tmp_path, enable_update_check=False, eof_drain_s=10.0,
        )
        assert srv_broken.serve() == 1
    [receipt] = receipts
    assert isinstance(receipt, m.KbResult)


@pytest.mark.tier1
def test_w3_mcp_search_filters_and_codex_shell(remote_kernel, tmp_path: Path) -> None:
    for name in ("server.py", "router.py", "ignore.txt"):
        (tmp_path / name).write_text("MCPRouter\n", encoding="utf-8")
    router = MCPRouter(executor=remote_kernel)
    router.bind_session(resolve_host_session(cli_host="agy"))

    result = router.call_tool("remote_find_by_name", {
        "Pattern": "*", "SearchDirectory": str(tmp_path), "Extensions": ["py"],
    })
    assert result["isError"] is False
    glob = json.loads(result["content"][0]["text"])
    assert {item["rel_path"] for item in glob["matches"]} == {"server.py", "router.py"}
    assert glob["total_matched"] == 2

    result = router.call_tool("remote_grep_search", {
        "Query": "MCPRouter", "SearchPath": str(tmp_path), "MatchPerLine": False,
        "Includes": ["server.py", "router.py"], "Excludes": ["server.py"],
    })
    assert result["isError"] is False
    assert json.loads(result["content"][0]["text"])["files"] == ["router.py"]

    shell = tmp_path / "record-shell"
    shell.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n', encoding="utf-8")
    shell.chmod(0o755)
    codex = MCPRouter(executor=remote_kernel)
    codex.bind_session(resolve_host_session(cli_host="codex"))
    for login, flag in ((False, "-c"), (True, "-lc")):
        result = codex.call_tool("remote_exec_command", {
            "cmd": "printf ok", "shell": str(shell), "login": login,
        })
        assert result["isError"] is False
        body = json.loads(result["content"][0]["text"])
        assert (body["exit_code"], body["stdout"]) == (0, f"{flag}\nprintf ok\n")


@pytest.mark.tier0
def test_w3_qa_mcp_kb_schema_keywords_minimum_and_intent_guidance() -> None:
    """Offline regressions for W2-PATROL-011, 012, 013 within <=5500 B & <=954 B KB budget."""
    from mindie_agent.mcp.schemas import build_tool_schemas

    for family, dialect in (
        ("codex", "codex"),
        ("canonical", "canonical"),
        ("claude_wb", "cc"),
        ("agy", "agy"),
        ("kimi", "kimi"),
    ):
        tools = build_tool_schemas(family, dialect, surface="all", expose_admin=False)  # type: ignore[arg-type]
        by_name = {t["name"]: t for t in tools}
        compact = json.dumps({"tools": list(tools)}, separators=(",", ":")).encode("utf-8")
        if family == "codex":
            assert len(compact) <= 5_500, f"codex schema exceeded 5500 B: {len(compact)}"

        kb_bytes = sum(len(json.dumps(by_name[k], separators=(",", ":")).encode("utf-8")) for k in ("kb_query", "kb_explain"))
        assert kb_bytes <= 954, f"KB schema exceeded 954 B: {kb_bytes}"

        for tool_name, maximum in (("kb_query", 64_000), ("kb_explain", 128_000)):
            tool = by_name[tool_name]
            # The wire name identifies both tools even where an optional description is absent.
            assert tool["name"].startswith("kb_")
            assert len(json.dumps(tool, separators=(",", ":")).encode("utf-8")) <= 450
            props = tool["inputSchema"]["properties"]
            assert props["conditions"]["type"] == "object"
            assert props["token_budget"] == {"type": "integer", "minimum": 256, "maximum": maximum}

        exp_desc = by_name["kb_explain"]["description"].lower()
        assert "apply" in exp_desc and "condition" in exp_desc and "reference" in exp_desc and "@rev" in exp_desc


@pytest.mark.tier0
def test_w3_patrol_004_kb_query_invalid_node_prefix_and_readonly_error_honesty() -> None:
    """W3-PATROL-004 & Iron Rule #2: invalid node_prefix returns invalid_argument + input_repair; read-only tools never emit unknown/uncertain."""
    class _FailingExec:
        def __init__(self, exc: BaseException) -> None:
            self._exc = exc

        def execute(self, op: m.KernelOp, ctx: object) -> m.KernelResult:
            del op, ctx
            raise self._exc

    # 1. Across all 5 host families, kb_query(node_prefix='mindie://') & malformed prefixes fail before execution.
    for cli_host in ("codex", "dsh", "cc", "agy", "kimi"):
        router = MCPRouter(executor=_FailingExec(AssertionError("executor must not be called")))
        router.bind_session(resolve_host_session(cli_host=cli_host))
        for bad_prefix in ("mindie://", "http://vllm-ascend", "file:///etc", "../etc", "UPPER", "a//b", "_common/sub", "con"):
            resp = router.call_tool(
                "kb_query",
                {"query": "HCCL timeout", "navigation_only": True, "node_prefix": bad_prefix},
            )
            assert resp["isError"] is True
            payload = json.loads(resp["content"][0]["text"])
            assert payload["error_code"] == "invalid_argument"
            assert payload["submission_state"] == "not_sent"
            assert payload["outcome"] == "failed"
            assert payload["reportable"] is False
            repair = payload.get("input_repair")
            assert isinstance(repair, dict) and repair["field"] == "node_prefix" and repair["suggestion"]

        # Out-of-ceiling token_budget is also rejected cleanly before execution.
        over_resp = router.call_tool("kb_query", {"query": "HCCL timeout", "token_budget": 999_999})
        assert over_resp["isError"] is True
        over_payload = json.loads(over_resp["content"][0]["text"])
        assert over_payload["error_code"] == "invalid_argument"
        assert over_payload["submission_state"] == "not_sent"
        assert over_payload["outcome"] == "failed"
        assert over_payload["reportable"] is False
        assert over_payload["input_repair"]["field"] == "token_budget"

    # 2. adapt_error() Five Iron Rule #2 audit: raw ValueError/TimeoutError/RuntimeError on read-only tools.
    val_router = MCPRouter(executor=_FailingExec(ValueError("bad read-only arg")))
    val_router.bind_session(resolve_host_session(cli_host="codex"))
    for ro_tool, ro_args in (
        ("kb_query", {"query": "aclgraph"}),
        ("kb_explain", {"refs": ["unit-abc@1"]}),
        ("remote_read", {"path": "/tmp/a.py"}),
    ):
        r = val_router.call_tool(ro_tool, ro_args)
        assert r["isError"] is True
        body = json.loads(r["content"][0]["text"])
        assert body["error_code"] == "invalid_argument"
        assert body["submission_state"] == "not_sent"
        assert body["outcome"] == "failed"
        assert body["reportable"] is False

    # Read-only timeout/internal error never marks outcome='unknown' or submission_state='uncertain'.
    to_router = MCPRouter(executor=_FailingExec(TimeoutError("read timed out")))
    to_router.bind_session(resolve_host_session(cli_host="dsh"))
    ro_to = json.loads(to_router.call_tool("remote_read", {"path": "/tmp/a.py"})["content"][0]["text"])
    assert ro_to["error_code"] == "timeout"
    assert ro_to["submission_state"] == "not_sent"
    assert ro_to["outcome"] == "failed"
    assert ro_to["reportable"] is False

    # Mutating tool timeout still honestly preserves uncertain/unknown.
    mut_to = json.loads(to_router.call_tool("remote_bash", {"command": "echo hi"})["content"][0]["text"])
    assert mut_to["error_code"] == "timeout"
    assert mut_to["submission_state"] == "uncertain"
    assert mut_to["outcome"] == "unknown"


@pytest.mark.tier1
def test_mcp_probe_campaign_summary_clean_wal_readonly_zero_sidecars(
    tmp_path: Path,
) -> None:
    from mindie_agent.mcp.server import _probe_campaign_summary
    from mindie_agent.workflows import kernel as wf_kernel
    from mindie_agent.workflows.api import (
        CampaignSpec,
        StageSpec,
        UnitExecutionResult,
        UnitState,
        WorkflowRunOptions,
        WorkflowType,
        WorkUnitSpec,
    )

    state_dir = tmp_path / "wf_state"
    spec = CampaignSpec(
        workflow_type=WorkflowType.PROFILE_CAPTURE,
        campaign_id="mcp-ro-1",
        env_fingerprint_id="env-ro",
        stages=(StageSpec(stage_id="S1", stage_order=0),),
        units=(WorkUnitSpec(unit_id="u1", stage_id="S1", unit_order=0),),
    )
    k = wf_kernel.CampaignKernel(state_dir)
    summary = k.run(
        spec,
        lambda _ctx: UnitExecutionResult(state=UnitState.SUCCEEDED),
        options=WorkflowRunOptions(state_dir=state_dir, campaign_id="mcp-ro-1"),
    )
    assert summary.state.value == "SUCCEEDED"
    cdir = k.campaign_dir("mcp-ro-1")
    db_path = cdir / "campaign.sqlite3"
    assert db_path.is_file()
    assert not (cdir / "campaign.sqlite3-shm").exists()
    assert not (cdir / "campaign.sqlite3-wal").exists()
    if not (hasattr(os, "geteuid") and os.geteuid() == 0):
        os.chmod(cdir, 0o555)
    try:
        outcome, probed = _probe_campaign_summary(wf_kernel, cdir)
        assert outcome == "confirmed"
        assert probed is not None and probed.campaign_id == "mcp-ro-1"
        assert not (cdir / "campaign.sqlite3-shm").exists()
        assert not (cdir / "campaign.sqlite3-wal").exists()
    finally:
        os.chmod(cdir, 0o755)


@pytest.mark.tier0
def test_xray08_mcp_per_tool_schemas_and_default_calls_within_450_bytes() -> None:
    """XRAY-08: Every MCP tool schema across all 6 dialects and default/error calls stay <= 450 B."""
    from mindie_agent.mcp.schemas import build_tool_schemas

    for family, dialect in (
        ("canonical", "canonical"),
        ("canonical", "opencode"),
        ("codex", "codex"),
        ("claude_wb", "cc"),
        ("agy", "agy"),
        ("kimi", "kimi"),
    ):
        for surface in ("all", "workflow", "all,workflow"):
            tools = build_tool_schemas(family, dialect, surface=surface, expose_admin=False)  # type: ignore[arg-type]
            for tool in tools:
                encoded = json.dumps(tool, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                assert len(encoded) <= 450, f"{family}/{dialect}/{surface}/{tool['name']}={len(encoded)} B"
                for prop_name, prop_schema in tool["inputSchema"]["properties"].items():
                    if prop_schema.get("type") == "array":
                        assert "items" in prop_schema, f"{family}/{dialect}/{tool['name']}.{prop_name} missing items"

    router = MCPRouter()
    router.bind_session(resolve_host_session(cli_host="dsh"))
    for name, args in (
        ("kb_query", {"query": "OOM"}),
        ("kb_query", {"query": "OOM", "navigation_only": True}),
        ("kb_explain", {"refs": []}),
        ("kb_explain", {}),
        ("kb_explain", {"refs": ["nonexistent"]}),
        ("remote_glob", {"pattern": "*.py"}),
        ("remote_ls", {"path": "/tmp"}),
        ("nonexistent", {}),
        ("remote_job", {"action": "list"}),
    ):
        resp = router.call_tool(name, args)
        text = resp["content"][0]["text"]
        assert len(text.encode("utf-8")) <= 450, f"{name}({args})={len(text.encode('utf-8'))} B: {text}"
