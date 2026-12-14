# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave H1 TRUE-RED regressions for MCP watchdog slot race, DFX trace outcome, KB dedup, and KB schema budget."""

from __future__ import annotations

import io
import json
import os
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.core.api import (
    CancellationToken,
    Deadline,
    EffectState,
    OpTraceSnapshot,
    OutcomeState,
    RequestContext,
    SpawnSpec,
    SubmissionState,
    new_cancellation_token,
    register_trace_sink,
    spawn_owned,
    trace_operation,
)
from mindie_agent.core.cli_kit import AGENT_TEXT_MAX_BYTES
from mindie_agent.knowledge.api import KbExplainRequest
from mindie_agent.knowledge.query_engine import create_read_engine
from mindie_agent.mcp.api import (
    KbQueryOp,
    KbResult,
    KernelExecutionError,
    KernelOp,
    KernelResult,
    RemoteTextResult,
    RemoteWriteOp,
    SurfaceMode,
)
from mindie_agent.mcp.host_detect import resolve_host_session
from mindie_agent.mcp.router import InProcessKernelExecutor, MCPRouter
from mindie_agent.mcp.schemas import MAX_TOOLS_LIST_BYTES, build_tool_schemas
from mindie_agent.mcp.server import create_server
from mindie_agent.remote.api import AuthProfile, RpcStreamType, TargetSpec
from mindie_agent.remote.ssh_pool import (
    RpcConnection,
    RpcConnectionPool,
    decode_frame_from_stream,
    decode_frame_payload,
    encode_frame,
)


def _jsonl(obj: dict[str, Any]) -> bytes:
    return json.dumps(obj, separators=(",", ":")).encode("utf-8") + b"\n"


@pytest.mark.tier1
def test_h1_codex_p1_12_atomic_watchdog_slot_transition_zero_capacity_leak() -> None:
    """Codex P1 #12: Watchdog winning latch mid-write + worker finishing during write MUST NOT leak a wedged slot."""
    worker_started = threading.Event()
    worker_finish = threading.Event()
    watchdog_in_write = threading.Event()
    allow_watchdog_write_return = threading.Event()
    call2_started = threading.Event()

    class _BlockingOutStream:
        """Binary output stream that pauses the watchdog write on id=10 so worker finishes mid-write."""

        def __init__(self) -> None:
            self._buf = io.BytesIO()
            self._lock = threading.Lock()

        def write(self, data: bytes) -> int:
            is_id10_timeout = b'"id":10' in data and b'"isError":true' in data
            with self._lock:
                n = self._buf.write(data)
            if is_id10_timeout:
                watchdog_in_write.set()
                allow_watchdog_write_return.wait(timeout=3.0)
            return n

        def flush(self) -> None:
            pass

        def getvalue(self) -> bytes:
            with self._lock:
                return self._buf.getvalue()

    class _RaceExecutor:
        def execute(self, op: KernelOp, ctx: RequestContext) -> KernelResult:
            if getattr(op, "path", "") == "/race1":
                worker_started.set()
                worker_finish.wait(timeout=3.0)
                return RemoteTextResult(op_id=ctx.op_id, payload={"path": "/race1"})
            call2_started.set()
            return RemoteTextResult(op_id=ctx.op_id, payload={"path": "/after_race"})

    r_fd, w_fd = os.pipe()
    in_stream = os.fdopen(r_fd, "rb", buffering=0)
    out_stream = _BlockingOutStream()
    srv = create_server(
        cli_host="dsh",
        in_stream=in_stream,
        out_stream=out_stream,  # type: ignore[arg-type]
        executor=_RaceExecutor(),
        enable_update_check=False,
        eof_drain_s=1.0,
        watchdog_override_s=(0.03, 0.08),
        read_soft_cap=1,
    )
    server_thread = threading.Thread(target=srv.serve, daemon=True)
    server_thread.start()
    try:
        os.write(w_fd, _jsonl({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}))
        os.write(
            w_fd,
            _jsonl(
                {
                    "jsonrpc": "2.0",
                    "id": 10,
                    "method": "tools/call",
                    "params": {"name": "remote_read", "arguments": {"path": "/race1"}},
                }
            ),
        )
        assert worker_started.wait(timeout=2.0)
        # Wait until watchdog has entered out_stream.write() for id=10 timeout.
        assert watchdog_in_write.wait(timeout=2.0), "Watchdog hard timeout did not fire"

        # Now let worker finish COMPLETELY while watchdog is still paused inside write()!
        worker_finish.set()
        time.sleep(0.15)
        # Now let watchdog finish returning from write()!
        allow_watchdog_write_return.set()
        time.sleep(0.1)

        # Zero capacity leak: wedged_count MUST be 0, and Call #2 on read_soft_cap=1 MUST succeed!
        assert srv._read_pool.wedged_count == 0, (
            f"Codex P1 #12 capacity leak: read_pool.wedged_count={srv._read_pool.wedged_count} != 0"
        )

        os.write(
            w_fd,
            _jsonl(
                {
                    "jsonrpc": "2.0",
                    "id": 11,
                    "method": "tools/call",
                    "params": {"name": "remote_read", "arguments": {"path": "/after_race"}},
                }
            ),
        )
        assert call2_started.wait(timeout=2.0), (
            "Call #2 was blocked/rejected due to leaked wedged slot on read_soft_cap=1"
        )
    finally:
        worker_finish.set()
        allow_watchdog_write_return.set()
        os.close(w_fd)
        server_thread.join(timeout=3.0)

    msgs = [json.loads(line) for line in out_stream.getvalue().splitlines() if line.strip()]
    by_id = {m.get("id"): m for m in msgs}
    assert by_id[10]["result"]["isError"] is True
    assert by_id[11]["result"]["isError"] is False


@pytest.mark.tier1
def test_h1_codex_p1_13_mcp_failures_record_non_succeeded_dfx_traces() -> None:
    """Codex P1 #13: isError:true MCP calls MUST record outcome='failed'/'unknown' in DFX traces, never 'succeeded'."""
    snapshots: list[OpTraceSnapshot] = []
    register_trace_sink(snapshots.append)
    try:
        class _MixedExecutor:
            def execute(self, op: KernelOp, ctx: RequestContext) -> KernelResult:
                if isinstance(op, KbQueryOp):
                    return KbResult(op_id=ctx.op_id, payload={"hits": []})
                if isinstance(op, RemoteWriteOp):
                    raise TimeoutError("ssh dropped during write")
                raise KernelExecutionError(
                    "remote file missing",
                    error_code="remote_file_not_found",
                    submission_state=SubmissionState.NOT_SENT,
                    outcome=OutcomeState.FAILED,
                )

        reqs = (
            _jsonl({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            # 1. Input validation error (AdapterInputError -> failed / not_applied)
            + _jsonl(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "remote_read", "arguments": {}},
                }
            )
            # 2. Read-only KernelExecutionError -> failed
            + _jsonl(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "remote_read", "arguments": {"path": "/missing"}},
                }
            )
            # 3. Mutating TimeoutError -> unknown / unknown
            + _jsonl(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {"name": "remote_write", "arguments": {"path": "/x", "content": "hi"}},
                }
            )
            # 4. Successful kb_query -> succeeded / completed
            + _jsonl(
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {"name": "kb_query", "arguments": {"query": "aclgraph"}},
                }
            )
        )
        out = io.BytesIO()
        srv = create_server(
            cli_host="dsh",
            in_stream=io.BytesIO(reqs),
            out_stream=out,
            executor=_MixedExecutor(),
            enable_update_check=False,
        )
        assert srv.serve() == 0

        msgs = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
        by_id = {m["id"]: m for m in msgs}
        assert by_id[2]["result"]["isError"] is True
        assert by_id[3]["result"]["isError"] is True
        assert by_id[4]["result"]["isError"] is True
        assert by_id[5]["result"]["isError"] is False

        assert len(snapshots) == 4
        by_op_id = {s.op_id: s for s in snapshots}

        op2 = json.loads(by_id[2]["result"]["content"][0]["text"])["op_id"]
        op3 = json.loads(by_id[3]["result"]["content"][0]["text"])["op_id"]
        op4 = json.loads(by_id[4]["result"]["content"][0]["text"])["op_id"]
        op5 = json.loads(by_id[5]["result"]["content"][0]["text"])["op_id"]

        assert by_op_id[op2].outcome is OutcomeState.FAILED
        assert by_op_id[op2].effect_state is EffectState.NOT_APPLIED
        assert by_op_id[op2].error_code == "invalid_argument"

        assert by_op_id[op3].outcome is OutcomeState.FAILED
        assert by_op_id[op3].effect_state is EffectState.NOT_APPLIED
        assert by_op_id[op3].error_code == "remote_file_not_found"

        assert by_op_id[op4].outcome is OutcomeState.UNKNOWN
        assert by_op_id[op4].effect_state is EffectState.UNKNOWN
        assert by_op_id[op4].error_code == "timeout"

        assert by_op_id[op5].outcome is OutcomeState.SUCCEEDED
        assert by_op_id[op5].effect_state is EffectState.COMPLETED

        # Direct MCPRouter.call_tool() inside trace_operation also records failed outcome.
        snapshots.clear()
        router = MCPRouter(executor=_MixedExecutor())
        router.bind_session(resolve_host_session(cli_host="dsh"))
        with trace_operation("remote_read", surface="mcp", op_id="op_direct_fail"):
            res = router.call_tool("remote_read", {"path": "/missing"}, op_id="op_direct_fail")
        assert res["isError"] is True
        assert len(snapshots) == 1
        assert snapshots[0].outcome is OutcomeState.FAILED
        assert snapshots[0].error_code == "remote_file_not_found"
    finally:
        register_trace_sink(None)


@pytest.mark.tier1
def test_h1_mcp_persistent_session_kb_dedup_and_explain_anti_compaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RC3A-CTX02-MCP-DEDUP-001: InProcessKernelExecutor enables session dedup (>=60% turn-2 drop) while preserving kb_explain re-hydration."""
    feeds_root = tmp_path / "feeds"
    unit_dir = feeds_root / "nodes" / "vllm-ascend" / "aclgraph"
    unit_dir.mkdir(parents=True)
    long_body = (
        "## Root Cause & Remediation\n\n"
        + ("Unset ASCEND_LAUNCH_BLOCKING=1 before capturing ACLGraph streams on Ascend910_93. " * 25)
        + "\n"
    )
    unit_md = (
        "---\n"
        "schema: mindie-graded-unit/1\n"
        "id: unit-ez9999-mcp-dedup\n"
        "revision: 1\n"
        "tier: L2\n"
        "category: sop\n"
        "status: active\n"
        "evidence_strength: reproduced_empirical\n"
        "title: Fix EZ9999 Stream Capture Launch Blocking\n"
        "summary: Unset ASCEND_LAUNCH_BLOCKING=1 before capturing ACLGraph streams.\n"
        "triggers:\n"
        "  keywords:\n"
        "    - ez9999\n"
        "    - aclgraph\n"
        "    - launchblocking\n"
        "  error_signatures:\n"
        "    - EZ9999\n"
        "conditions:\n"
        "  soc:\n"
        "    - Ascend910_93\n"
        "inherits_from: []\n"
        "replaced_by: []\n"
        "provenance:\n"
        "  source_type: experiment\n"
        "  source_locator: ascend/vllm-ascend@abcdef1234567:vllm_ascend/worker.py\n"
        "---\n"
        f"{long_body}"
    )
    (unit_dir / "unit-ez9999-mcp-dedup.md").write_text(unit_md, encoding="utf-8", newline="\n")
    (feeds_root / "corpus-manifest.json").write_text(
        json.dumps({"schema": "mindie-corpus/3", "corpus_version": "0.2.0"}),
        encoding="utf-8",
    )

    monkeypatch.setenv("MINDIE_KB_HOME", str(tmp_path / "kb_home"))
    monkeypatch.setenv("MINDIE_KB_FEEDS_ROOT", str(feeds_root))

    executor = InProcessKernelExecutor()
    eng = executor._get_kb_engine()
    assert getattr(eng, "_session_dedup", None) is not None, (
        "InProcessKernelExecutor._get_kb_engine() must pass enable_session_dedup=True"
    )

    router = MCPRouter(executor=executor)
    router.bind_session(resolve_host_session(cli_host="dsh"))

    q_args = {
        "query": "EZ9999 aclgraph launchblocking",
        "conditions": {"soc": "Ascend910_93"},
        "navigation_only": False,
    }
    turn1 = router.call_tool("kb_query", q_args)
    turn2 = router.call_tool("kb_query", q_args)

    assert turn1["isError"] is False, turn1["content"]
    assert turn2["isError"] is False, turn2["content"]
    t1_text = turn1["content"][0]["text"]
    t2_text = turn2["content"][0]["text"]
    t1_payload = json.loads(t1_text)
    t2_payload = json.loads(t2_text)

    assert len(t1_payload["units"]) >= 1
    assert len(t2_payload["units"]) == 0
    assert t2_payload["known_ref_hits"], "Turn 2 identical kb_query must record known_ref_hits"
    reduction = 1.0 - (len(t2_text.encode("utf-8")) / len(t1_text.encode("utf-8")))
    assert reduction >= 0.60, f"Expected >=60% byte reduction on Turn 2, got {reduction:.2%}"

    # Explicit kb_explain anti-compaction re-hydration MUST still return full unit body!
    target_ref = t1_payload["units"][0]["ref"]
    turn3 = router.call_tool(
        "kb_explain",
        {"refs": [target_ref], "conditions": {"soc": "Ascend910_93"}},
    )
    assert turn3["isError"] is False
    t3_payload = json.loads(turn3["content"][0]["text"])
    assert len(t3_payload["units"]) == 1, "Explicit kb_explain must re-hydrate full body after session dedup"
    assert "ASCEND_LAUNCH_BLOCKING=1" in t3_payload["units"][0]["body"]


@pytest.mark.tier0
def test_h1_kb_combined_mcp_schema_strictly_le_954_bytes() -> None:
    """RC3A-CTX01-KB-SCHEMA-BYTES-001: Combined kb_query + kb_explain MCP schema JSON stays <= 954 B."""
    for fam, dial in (
        ("canonical", "canonical"),
        ("canonical", "opencode"),
        ("claude_wb", "cc"),
        ("agy", "agy"),
        ("codex", "codex"),
        ("kimi", "kimi"),
    ):
        all_tools = build_tool_schemas(fam, dial, surface="all", expose_admin=False)  # type: ignore[arg-type]
        all_bytes = len(json.dumps({"tools": list(all_tools)}, separators=(",", ":")).encode("utf-8"))
        assert all_bytes <= MAX_TOOLS_LIST_BYTES

        kb_tools = build_tool_schemas(fam, dial, surface="kb", expose_admin=False)  # type: ignore[arg-type]
        combined_array_bytes = len(json.dumps(list(kb_tools), separators=(",", ":")).encode("utf-8"))
        sum_bytes = sum(len(json.dumps(t, separators=(",", ":")).encode("utf-8")) for t in kb_tools)
        assert combined_array_bytes <= 954, (
            f"{fam}/{dial} combined KB JSON array is {combined_array_bytes} B > 954 B"
        )
        assert sum_bytes <= 954


def _run_mcp_stdio_session(
    cli_host: str,
    calls: list[tuple[int, str, dict[str, Any]]],
    *,
    surface: SurfaceMode = "all",
    data_home: Path | None = None,
) -> dict[int, dict[str, Any]]:
    """Run a sequential persistent MCP stdio JSON-RPC session with default InProcessKernelExecutor."""
    in_r, in_w = os.pipe()
    out_r, out_w = os.pipe()
    in_stream = os.fdopen(in_r, "rb", buffering=0)
    out_stream = os.fdopen(out_w, "wb", buffering=0)
    reply_stream = os.fdopen(out_r, "rb")
    srv = create_server(
        cli_host=cli_host, surface=surface, data_home=data_home,
        in_stream=in_stream, out_stream=out_stream, enable_update_check=False,
    )

    def serve() -> None:
        with in_stream, out_stream:
            assert srv.serve() == 0

    server_thread = threading.Thread(target=serve, daemon=True)
    server_thread.start()
    results: dict[int, dict[str, Any]] = {}
    try:
        def _rpc(payload: dict[str, Any]) -> dict[str, Any]:
            os.write(in_w, _jsonl(payload))
            raw = reply_stream.readline()
            assert raw, f"MCP server closed stream before replying to {payload}"
            return json.loads(raw)

        init_msg = _rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        results[int(init_msg["id"])] = init_msg
        for req_id, tool_name, arguments in calls:
            msg = _rpc(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "method": "tools/call",
                    "params": {"name": tool_name, "arguments": arguments},
                }
            )
            assert msg["id"] == req_id
            results[req_id] = msg
    finally:
        os.close(in_w)
        server_thread.join(timeout=3.0)
        reply_stream.close()
    assert not server_thread.is_alive()
    return results


@pytest.mark.tier1
def test_h1_mcp_session_dedup_multi_unit_no_card_backfill_with_and_without_conditions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RC3A-CTX02-MCP-DEDUP-001: >=20-unit MCP session deduplicates both cards and units without unknown_cards backfill."""
    feeds_root = tmp_path / "feeds"
    common_dir = feeds_root / "nodes" / "vllm-ascend" / "_common"
    hccl_dir = feeds_root / "nodes" / "vllm-ascend" / "hccl"
    common_dir.mkdir(parents=True)
    hccl_dir.mkdir(parents=True)

    (common_dir / "unit-hccl-l1.md").write_text(
        "---\n"
        "schema: mindie-graded-unit/1\n"
        "id: unit-hccl-l1\n"
        "revision: 1\n"
        "tier: L1\n"
        "category: axiom\n"
        "status: active\n"
        "evidence_strength: hardware_spec\n"
        "title: HCCL 507015 L1 Transport Baseline\n"
        "summary: Check HCCS and RoCE link health before tuning collective timeout.\n"
        "triggers:\n"
        "  keywords: [hccl, timeout, '507015', baseline]\n"
        "  error_signatures: ['507015']\n"
        "conditions:\n"
        "  soc: [Ascend910_93]\n"
        "inherits_from: []\n"
        "replaced_by: []\n"
        "provenance:\n"
        "  source_type: experiment\n"
        "  source_locator: ascend/vllm-ascend@abcdef1234567:hccl_l1.md\n"
        "---\n"
        "## L1 Baseline\n\n"
        + ("Verify HCCS/RoCE link stability before adjusting HCCL_EXEC_TIMEOUT. " * 20)
        + "\n",
        encoding="utf-8",
        newline="\n",
    )

    for idx in range(1, 5):
        (hccl_dir / f"unit-hccl-matched-{idx:02d}.md").write_text(
            "---\n"
            "schema: mindie-graded-unit/1\n"
            f"id: unit-hccl-matched-{idx:02d}\n"
            "revision: 1\n"
            "tier: L2\n"
            "category: sop\n"
            "status: active\n"
            "evidence_strength: reproduced_empirical\n"
            f"title: HCCL 507015 Matched SOP #{idx}\n"
            f"summary: Matched remediation #{idx} for HCCL 507015 timeout and rank barrier skew.\n"
            "triggers:\n"
            f"  keywords: [hccl, timeout, '507015', matched{idx}]\n"
            "  error_signatures: ['507015']\n"
            "conditions:\n"
            "  soc: [Ascend910_93]\n"
            "  framework: [vllm-ascend]\n"
            "inherits_from: [unit-hccl-l1]\n"
            "replaced_by: []\n"
            "provenance:\n"
            "  source_type: experiment\n"
            f"  source_locator: ascend/vllm-ascend@abcdef1234567:matched_{idx}.md\n"
            "---\n"
            f"## Matched SOP #{idx}\n\n"
            + (f"Matched remediation step {idx} for HCCL 507015 collective watchdog timeout. " * 28)
            + "\n",
            encoding="utf-8",
            newline="\n",
        )

    for idx in range(1, 19):
        (hccl_dir / f"unit-hccl-unknown-{idx:02d}.md").write_text(
            "---\n"
            "schema: mindie-graded-unit/1\n"
            f"id: unit-hccl-unknown-{idx:02d}\n"
            "revision: 1\n"
            "tier: L2\n"
            "category: sop\n"
            "status: active\n"
            "evidence_strength: reproduced_empirical\n"
            f"title: HCCL 507015 Extended Diagnostic #{idx}\n"
            f"summary: Extended HCCL 507015 collective timeout note #{idx} for multi-rank diagnostics.\n"
            "triggers:\n"
            f"  keywords: [hccl, timeout, '507015', diagnostic{idx}]\n"
            "  error_signatures: ['507015']\n"
            "conditions:\n"
            "  soc: [Ascend910_93]\n"
            "  framework: [vllm-ascend]\n"
            f"  cann: ['8.{idx}.RC1']\n"
            "inherits_from: []\n"
            "replaced_by: []\n"
            "provenance:\n"
            "  source_type: experiment\n"
            f"  source_locator: ascend/vllm-ascend@abcdef1234567:unknown_{idx}.md\n"
            "---\n"
            f"## Extended Diagnostic #{idx}\n\n"
            + (f"Inspect rank {idx} plog and switch ECN counters for HCCL 507015 timeouts. " * 20)
            + "\n",
            encoding="utf-8",
            newline="\n",
        )

    (feeds_root / "corpus-manifest.json").write_text(
        json.dumps({"schema": "mindie-corpus/3", "corpus_version": "0.2.0"}),
        encoding="utf-8",
    )
    monkeypatch.setenv("MINDIE_KB_HOME", str(tmp_path / "kb_home"))
    monkeypatch.setenv("MINDIE_KB_FEEDS_ROOT", str(feeds_root))

    # 1. Persistent stdio MCP session WITHOUT conditions (cards-only Turn 1 -> >=60% drop on Turn 2).
    q_nocond = {"query": "hccl timeout 507015", "token_budget": 3000, "navigation_only": False}
    msgs_nc = _run_mcp_stdio_session("codex", [(10, "kb_query", q_nocond), (11, "kb_query", q_nocond)])
    t1_nc_txt = msgs_nc[10]["result"]["content"][0]["text"]
    t2_nc_txt = msgs_nc[11]["result"]["content"][0]["text"]
    t1_nc, t2_nc = json.loads(t1_nc_txt), json.loads(t2_nc_txt)
    assert len(t1_nc["units"]) == 0 and len(t1_nc["cards"]) >= 8
    assert len(t2_nc["units"]) == 0 and len(t2_nc["cards"]) == 0
    assert len(t2_nc["known_ref_hits"]) == len(t1_nc["cards"])
    assert len(t2_nc_txt.encode("utf-8")) / len(t1_nc_txt.encode("utf-8")) <= 0.40

    # 2. Persistent stdio MCP session WITH conditions (units Turn 1 -> >=60% drop, 0 unknown backfill!).
    q_cond = {
        "query": "hccl timeout 507015",
        "conditions": {"soc": "Ascend910_93", "framework": "vllm-ascend"},
        "token_budget": 3200,
        "navigation_only": False,
    }
    msgs_c = _run_mcp_stdio_session(
        "dsh",
        [
            (20, "kb_query", q_cond),
            (21, "kb_query", q_cond),
            (22, "kb_explain", {"refs": ["unit-hccl-matched-01"], "conditions": q_cond["conditions"]}),
        ],
    )
    t1_c_txt = msgs_c[20]["result"]["content"][0]["text"]
    t2_c_txt = msgs_c[21]["result"]["content"][0]["text"]
    t3_c_txt = msgs_c[22]["result"]["content"][0]["text"]
    t1_c, t2_c, t3_c = json.loads(t1_c_txt), json.loads(t2_c_txt), json.loads(t3_c_txt)
    assert len(t1_c["units"]) >= 3
    assert len(t2_c["units"]) == 0 and len(t2_c["cards"]) == 0
    assert len(t2_c["known_ref_hits"]) >= len(t1_c["units"])
    assert len(t2_c_txt.encode("utf-8")) / len(t1_c_txt.encode("utf-8")) <= 0.40
    assert len(t3_c["units"]) == 1 and len(t3_c["units"][0]["body"]) > 100


@pytest.mark.tier1
def test_h1_mcp_ctx02_real_506_unit_corpus_four_turns_and_budgets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RC3A-CTX02-MCP-DEDUP-001: Live 4-turn CTX02 verification against real 506-unit corpora/."""
    corpora_root = Path(__file__).resolve().parents[2] / "corpora"
    if not (corpora_root / "corpus-manifest.json").is_file() or not (corpora_root / "nodes").is_dir():
        pytest.fail(f"CTX02 requires the checked-in corpus manifest and nodes under {corpora_root}")

    monkeypatch.setenv("MINDIE_KB_HOME", str(tmp_path / "kb_home"))
    monkeypatch.setenv("MINDIE_KB_FEEDS_ROOT", str(corpora_root))
    reference = create_read_engine(feeds_root=corpora_root)

    scenarios: tuple[tuple[str, dict[str, Any], str, dict[str, Any] | None], ...] = (
        (
            "no_conditions",
            {"query": "hccl timeout 507015", "token_budget": 4000, "navigation_only": False},
            "hccl collective communication timeout error",
            None,
        ),
        (
            "with_conditions",
            {
                "query": "aclgraph stream capture",
                "conditions": {"soc": "Ascend910_93", "framework": "vllm-ascend", "cann": "8.1.RC1"},
                "token_budget": 4000,
                "navigation_only": False,
            },
            "aclgraph stream capture memory",
            {"soc": "Ascend910_93", "framework": "vllm-ascend", "cann": "8.1.RC1"},
        ),
    )

    for host in ("codex", "dsh"):
        for label, q1_args, overlap_query, explain_cond in scenarios:
            router = MCPRouter(executor=InProcessKernelExecutor())
            router.bind_session(resolve_host_session(cli_host=host))

            # Turn 1: full initial query
            t1_resp = router.call_tool("kb_query", q1_args)
            assert t1_resp["isError"] is False
            t1_txt = t1_resp["content"][0]["text"]
            t1_payload = json.loads(t1_txt)
            b1 = len(t1_txt.encode("utf-8"))
            r1_refs = [u["ref"] for u in t1_payload["units"]] + [c["ref"] for c in t1_payload["cards"]]
            assert r1_refs, f"{host}/{label}: Turn 1 returned no refs"

            # Turn 2: identical call in same persistent MCP session -> B2/B1 <= 0.40 & known_ref_hits > 0
            t2_resp = router.call_tool("kb_query", q1_args)
            assert t2_resp["isError"] is False
            t2_txt = t2_resp["content"][0]["text"]
            t2_payload = json.loads(t2_txt)
            b2 = len(t2_txt.encode("utf-8"))
            ratio = b2 / b1
            assert ratio <= 0.40, (
                f"{host}/{label}: Turn-2 ratio {ratio:.4f} ({b2}B / {b1}B) exceeds 0.40 ceiling"
            )
            assert len(t2_payload["known_ref_hits"]) > 0
            assert t2_payload["units"] == []
            assert t2_payload["cards"] == []

            # Turn 3: overlapping query with explicit known_refs=R1 -> <=16000 B, hits>0, 0 duplicate R1
            q3_args = {**q1_args, "query": overlap_query, "known_refs": r1_refs}
            t3_resp = router.call_tool("kb_query", q3_args)
            assert t3_resp["isError"] is False
            t3_txt = t3_resp["content"][0]["text"]
            t3_payload = json.loads(t3_txt)
            b3 = len(t3_txt.encode("utf-8"))
            assert b3 <= 16_000, f"{host}/{label}: Turn-3 bytes {b3} > 16000"
            assert len(t3_payload["known_ref_hits"]) > 0
            r1_set = set(r1_refs)
            assert not any(u["ref"] in r1_set for u in t3_payload["units"])
            assert not any(c["ref"] in r1_set for c in t3_payload["cards"])

            # Turn 4: request enough tokens to rehydrate the selected unit and its prerequisites.
            exp_args: dict[str, Any] = {"refs": [r1_refs[0]], "token_budget": 64_000}
            if explain_cond is not None:
                exp_args["conditions"] = explain_cond
            # The SDK provides the full closure. MCP can deliver it across several
            # bounded messages, but each nonterminal page must make progress.
            full = reference.kb_explain(KbExplainRequest(
                refs=(r1_refs[0],), conditions=explain_cond, token_budget=exp_args["token_budget"],
            ))
            assert full.budget_met and [u.ref for u in full.units] == exp_args["refs"]
            required = {u.ref: u.body for u in full.requires}
            delivered = {
                u["ref"]: u["body"] for result in (t1_payload, t3_payload)
                for u in result["units"] if u["ref"] in required
            }
            for _ in range(len(required) - len(delivered) + 1):
                t4_resp = router.call_tool("kb_explain", exp_args)
                assert t4_resp["isError"] is False
                text = t4_resp["content"][0]["text"]
                assert len(text.encode("utf-8")) <= AGENT_TEXT_MAX_BYTES
                t4_payload = json.loads(text)
                assert t4_payload["usage"]["snapshot_digest"] == full.usage.snapshot_digest
                assert set(t4_payload["known_ref_hits"]) == delivered.keys()
                for dep in t4_payload["requires"]:
                    assert dep["ref"] not in delivered
                    assert dep["body"] and dep["body"] == required[dep["ref"]]
                    delivered[dep["ref"]] = dep["body"]
                if t4_payload["budget_met"]:
                    break
                assert t4_payload["truncated"] and not t4_payload["ready_to_apply"]
                assert t4_payload["requires"] and not t4_payload["units"]
                assert all(not dep["ready_to_apply"] for dep in t4_payload["requires"])
                assert t4_payload["budget_excluded"] == exp_args["refs"]
                assert "kb_explain" in t4_payload["continuation_hint"]
            assert t4_payload["budget_met"] is True
            [unit] = t4_payload["units"]
            assert unit["ref"] == r1_refs[0] and len(unit["body"]) > 100
            assert delivered == required and unit["body"] == full.units[0].body
            assert t4_payload["ready_to_apply"] == full.ready_to_apply

        # Default MCP surface exposes zero workflow tools.
        all_tools = build_tool_schemas(
            "codex" if host == "codex" else "canonical",
            "codex" if host == "codex" else "canonical",
            surface="all",
            expose_admin=False,
        )
        assert not [t["name"] for t in all_tools if "workflow" in t["name"]]


@pytest.mark.tier1
def test_rt_p2_001_strict_bool_rejects_all_non_bools_zero_disk_writes(tmp_path: Path) -> None:
    """RT-P2-001: Reject strings/ints/lists/dicts on every MCP bool param and bools on int params with 0 disk writes."""
    data_home = tmp_path / "strict_bool_data"
    bad_bools: tuple[Any, ...] = ("true", "false", "True", "FALSE", "0", "1", 0, 1, 1.0, [], {})

    calls: list[tuple[int, str, dict[str, Any]]] = []
    for index, bad in enumerate(bad_bools):
        req_id = 10 + 3 * index
        calls.extend([
            (req_id, "mindie_workflow", {
                "action": "start", "workflow": "calibrate-stack", "params": {"profile": "quick", "dry_run": bad},
            }),
            (req_id + 1, "remote_exec_command", {"cmd": "echo hi", "tty": bad}),
            (req_id + 2, "remote_edit", {
                "path": str(tmp_path / "a.py"),
                "edits": [{"old_string": "a", "new_string": "b", "replace_all": bad}],
            }),
        ])
    calls.extend([
        (900, "remote_read", {"path": str(tmp_path / "a.py"), "offset": True}),
        (901, "kb_query", {"query": "hccl", "token_budget": True}),
        (902, "mindie_workflow", {"action": "list", "params": {"limit": True}}),
        (903, "mindie_workflow", {"action": "abort", "campaign_id": "camp-1", "params": {"wait_s": False}}),
    ])

    replies = _run_mcp_stdio_session("codex", calls, surface="all,workflow", data_home=data_home)
    by_id = {req_id: replies[req_id]["result"] for req_id, _, _ in calls}
    for rid, res in by_id.items():
        assert res["isError"] is True, f"req {rid} should fail strictly"
        body = json.loads(res["content"][0]["text"])
        assert body["error_code"] == "invalid_argument", f"req {rid}: {body}"
        assert body["effect_state"] == "not_applied"
    assert not data_home.exists() or list(data_home.rglob("*")) == []


@pytest.mark.tier1
def test_rt_p2_015_workflow_dry_run_ephemeral_no_fake_campaign_id(tmp_path: Path) -> None:
    """RT-P2-015: dry_run=True returns campaign_id=None, persisted=False, ephemeral_dry_run=True, next_action."""
    data_home = tmp_path / "dry_run_data"
    arguments = {
        "action": "start",
        "workflow": "calibrate-stack",
        "params": {"profile": "quick", "dry_run": True},
    }
    replies = _run_mcp_stdio_session(
        "codex",
        [
            (2, "mindie_workflow", arguments),
            (3, "mindie_workflow", {**arguments, "campaign_id": "explicit-dry-1"}),
        ],
        surface="workflow",
        data_home=data_home,
    )
    for rid in (2, 3):
        result = replies[rid]["result"]
        body = json.loads(result["content"][0]["text"])
        assert result["isError"] is False, body
        assert body["campaign_id"] is None
        assert body["persisted"] is False
        assert body["ephemeral_dry_run"] is True
        assert body["effect_state"] == "not_applied"
        assert "status" in body["next_action"] and "dry_run" in body["next_action"]
        assert body["payload"]["campaign_id"] is None
        assert body["payload"]["persisted"] is False
        assert body["payload"]["ephemeral_dry_run"] is True
        assert body["payload"]["resume_command"] == ""
    assert not data_home.exists() or list(data_home.rglob("*")) == []


@pytest.mark.tier1
def test_rt_p2_022_uniform_mcp_effect_state_parity(
    remote_kernel: InProcessKernelExecutor, tmp_path: Path, isolate_host_environment: Path,
) -> None:
    router = MCPRouter(executor=remote_kernel)
    router.bind_session(resolve_host_session(cli_host="codex"))
    (tmp_path / "read.txt").write_text("hello", encoding="utf-8")
    for tool, args, field, expected in (
        ("remote_read", {"path": str(tmp_path / "read.txt")}, "content", "hello"),
        ("remote_apply_patch", {
            "patch": "*** Begin Patch\n*** Add File: added.txt\n+patched\n*** End Patch\n",
        }, "format", "codex_freeform"),
        ("remote_exec_command", {"cmd": "printf ok", "workdir": str(tmp_path)}, "stdout", "ok"),
    ):
        resp = router.call_tool(tool, args)
        body = json.loads(resp["content"][0]["text"])
        assert resp["isError"] is False, body
        assert body["effect_state"] == "completed"
        assert body[field] == expected
        if tool == "remote_apply_patch":
            [edit] = body["files_changed"]
            assert Path(edit["path"]) == tmp_path / "added.txt"
            assert edit["action"] == "add"
    assert (tmp_path / "added.txt").read_text(encoding="utf-8") == "patched\n"

    # Forward the worker's real MDRP frames over a socket. Drop the selected
    # acknowledgement only after the worker has completed the operation.
    worker = Path(__file__).resolve().parents[2] / "mindie_agent" / "remote" / "rpc_worker.py"
    drop_reply_for: CancellationToken | None = None

    def connect(target: TargetSpec, _profile: AuthProfile | None, auth_hash: str, _deadline: Deadline) -> RpcConnection:
        proc = spawn_owned(SpawnSpec(
            (sys.executable, "-I", "-u", str(worker)),
            env_overrides=(
                ("MINDIE_SUBREAPER_RUN_DIR", str(isolate_host_environment / "sr")),
                ("MINDIE_REMOTE_LOCK_DIR", str(isolate_host_environment / "locks")),
            ),
        ))
        assert proc.stdin is not None and proc.stdout is not None
        client, relay = socket.socketpair()
        stream = client.makefile("rb")
        client.close()

        def forward() -> None:
            with relay:
                while True:
                    try:
                        frame = decode_frame_from_stream(proc.stdout)
                    except (EOFError, ValueError):
                        return
                    token = drop_reply_for
                    if token is not None and not token.is_cancelled and frame.stream_type is RpcStreamType.RPC_RESP:
                        metadata, _ = decode_frame_payload(frame)
                        assert metadata["ok"] is True, metadata
                        token.cancel("worker reply lost after dispatch")
                    else:
                        try:
                            relay.sendall(encode_frame(frame))
                        except TimeoutError:
                            raise
                        except BrokenPipeError:
                            return

        thread = threading.Thread(target=forward, daemon=True)
        thread.start()
        relays.append(thread)
        return RpcConnection(
            pool_key=target.pool_key(auth_hash), stdin=proc.stdin, stdout=stream,
            stderr=proc.stderr, process=proc,
        )

    relays: list[threading.Thread] = []
    pool = RpcConnectionPool(connector=connect)
    router = MCPRouter(executor=InProcessKernelExecutor(rpc_pool=pool))
    router.bind_session(resolve_host_session(cli_host="codex"))
    try:
        for tool, args, effect, outcome, submission in (
            ("remote_read", {"path": str(tmp_path / "read.txt")}, EffectState.FAILED,
             OutcomeState.FAILED, SubmissionState.NOT_SENT),
            ("remote_apply_patch", {"patch": "*** Begin Patch\n*** Add File: lost.txt\n+patched\n*** End Patch\n"},
             EffectState.UNKNOWN, OutcomeState.UNKNOWN, SubmissionState.UNCERTAIN),
            ("remote_exec_command", {"cmd": "printf ran > ran.txt", "workdir": str(tmp_path), "confirm": True},
             EffectState.UNKNOWN, OutcomeState.UNKNOWN, SubmissionState.UNCERTAIN),
        ):
            drop_reply_for = new_cancellation_token()
            response = router.call_tool(tool, args, cancel_token=drop_reply_for)
            body = json.loads(response["content"][0]["text"])
            assert response["isError"] is True, body
            assert body["error_code"] == "rpc_cancelled_in_flight", body
            assert (body["effect_state"], body["outcome"], body["submission_state"]) == (effect, outcome, submission)
            assert bool(body.get("reconcile_command")) is (effect is EffectState.UNKNOWN)
    finally:
        pool.close_all()
        for thread in relays:
            thread.join(timeout=5)
            assert not thread.is_alive()
    assert (tmp_path / "lost.txt").read_bytes() == b"patched\n"
    assert (tmp_path / "ran.txt").read_bytes() == b"ran"
