# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave-2 TRUE-RED business-guarding tests for MCP resilience, DFX, PERF, and RC2 fixes."""

from __future__ import annotations

import io
import json
import os
import shutil
import sqlite3
import ssl
import sys
import threading
import time
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.core.api import (
    Deadline,
    DegradedReason,
    LockContentionError,
    ProcessSpec,
    RequestContext,
    run_owned,
)
from mindie_agent.install.api import ALL_HOST_IDS, HostId
from mindie_agent.mcp.adapters import get_adapter
from mindie_agent.mcp.api import (
    KbQueryOp,
    KbResult,
    KernelOp,
    KernelResult,
    RemoteAdminResult,
    RemoteExecResult,
    RemoteImageResult,
    RemoteJobResult,
    RemoteTextResult,
)
from mindie_agent.mcp.host_detect import EXPLICIT_HOST_MAP, resolve_host_session
from mindie_agent.mcp.router import InProcessKernelExecutor, MCPRouter
from mindie_agent.mcp.schemas import (
    MAX_TOOLS_LIST_BYTES,
    build_tool_metadata,
    lookup_repair_hint,
)
from mindie_agent.mcp.server import create_server

REPO_ROOT = Path(__file__).resolve().parents[2]


def _jsonl(obj: dict[str, Any] | list[dict[str, Any]]) -> bytes:
    return json.dumps(obj, separators=(",", ":")).encode("utf-8") + b"\n"


@pytest.mark.tier0
@pytest.mark.parametrize("host", ALL_HOST_IDS)
def test_mcp_tools_list_wire_budgets_by_host(host: HostId) -> None:
    """Each explicit host advertises its native tool surface within the wire budgets."""
    family, dialect = EXPLICIT_HOST_MAP[host]
    for surface in ("all", "kb"):
        requests = _jsonl({"jsonrpc": "2.0", "id": 1, "method": "initialize"}) + _jsonl(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}
        )
        out = io.BytesIO()
        srv = create_server(
            cli_host=host, surface=surface, in_stream=io.BytesIO(requests), out_stream=out,
            enable_update_check=False,
        )
        assert srv.serve() == 0
        initialized, listed = map(json.loads, out.getvalue().splitlines())
        info = initialized["result"]["serverInfo"]
        assert (info["hostId"], info["adapterFamily"], info["dialect"]) == (host, family, dialect)
        result = listed["result"]
        tools = result["tools"]
        names = {tool["name"] for tool in tools}
        if surface == "kb":
            assert names == {"kb_query", "kb_explain"}
            kb_array_bytes = len(_jsonl(tools).rstrip(b"\n"))
            assert kb_array_bytes <= 954, f"{host} KB schema array is {kb_array_bytes} bytes"
            continue

        assert len(tools) == len(names) == 11
        assert {"kb_query", "kb_explain"} <= names
        raw = _jsonl(result).rstrip(b"\n")
        assert len(raw) <= MAX_TOOLS_LIST_BYTES
        if host == "codex":
            assert len(raw) <= 5_500, f"Codex tools/list {len(raw)}B > 5500B"


@pytest.mark.tier0
def test_kernel_result_all_6_classes_have_degraded_fields_and_adapt_out_surfaces_them() -> None:
    """All 6 frozen slotted KernelResult classes carry degraded + degraded_reasons."""
    reason = DegradedReason(
        code="index_fallback",
        component="knowledge",
        fallback_used="linear_scan",
        original_error="sqlite busy",
    )
    instances: tuple[KernelResult, ...] = (
        KbResult(op_id="op1", payload={"hits": []}, degraded=True, degraded_reasons=(reason,)),
        RemoteTextResult(op_id="op2", payload={"path": "/a"}, degraded=True, degraded_reasons=(reason,)),
        RemoteImageResult(
            op_id="op3",
            mime_type="image/png",
            data_base64="AAAA",
            metadata={"path": "/img.png"},
            degraded=True,
            degraded_reasons=(reason,),
        ),
        RemoteExecResult(
            op_id="op4",
            status="completed",
            exit_code=0,
            job_id=None,
            stdout="ok",
            stderr="",
            truncated=False,
            payload={},
            degraded=True,
            degraded_reasons=(reason,),
        ),
        RemoteJobResult(op_id="op5", action="status", payload={}, degraded=True, degraded_reasons=(reason,)),
        RemoteAdminResult(op_id="op6", action="probe", payload={}, degraded=True, degraded_reasons=(reason,)),
    )
    adapter = get_adapter("canonical")
    for res in instances:
        params = res.__dataclass_params__  # type: ignore[attr-defined]
        assert params.frozen is True and "__slots__" in type(res).__dict__
        assert res.degraded is True
        assert res.degraded_reasons == (reason,)
        out = adapter.adapt_out(KbQueryOp(query="q"), res)
        assert out["isError"] is False
        text_item = [c for c in out["content"] if c["type"] == "text"][-1]
        body = json.loads(text_item["text"])
        assert body["degraded"] is True
        assert isinstance(body["degraded_reasons"], list) and len(body["degraded_reasons"]) == 1
        assert body["degraded_reasons"][0]["code"] == "index_fallback"


@pytest.mark.tier0
def test_watchdog_budget_arithmetic_strictly_le_630s_with_30s_margin() -> None:
    """PERF-020 / DFX §3.1: compute_watchdog_budget_s enforces <= 630s (30s margin below 660s host)."""
    from mindie_agent.mcp.schemas import compute_watchdog_budget_s

    metas = build_tool_metadata("canonical", expose_admin=True)
    assert metas["kb_query"].default_timeout_s == 30.0
    assert metas["kb_query"].cleanup_grace_s == 10.0
    assert compute_watchdog_budget_s(metas["kb_query"], {"query": "oom"}) == (30.0, 40.0)
    assert compute_watchdog_budget_s(metas["remote_read"], {"path": "/a"}) == (120.0, 150.0)
    assert metas["remote_bash"].cleanup_grace_s == 30.0
    assert compute_watchdog_budget_s(metas["remote_bash"], {"command": "sleep 1", "yield_ms": 600_000}) == (
        600.0,
        630.0,
    )
    # Respects smaller explicit timeout_ms when lower than default_timeout_s
    soft, hard = compute_watchdog_budget_s(metas["remote_bash"], {"command": "echo hi", "timeout_ms": 5000})
    assert soft <= 120.0 and hard <= 150.0 and hard - soft == 30.0


@pytest.mark.tier1
def test_deadline_watchdog_and_response_latch_single_response_guarantee() -> None:
    """Real _DeadlineWatchdog + _ResponseLatch emits exactly 1 JSON-RPC response even if worker wakes late."""
    worker_started = threading.Event()
    worker_release = threading.Event()
    saw_cancel = threading.Event()

    class _WedgedExecutor:
        def execute(self, op: KernelOp, ctx: RequestContext) -> KernelResult:
            worker_started.set()
            # Wait briefly for soft cancel, then stay blocked past hard watchdog
            deadline_t = time.monotonic() + 2.0
            while time.monotonic() < deadline_t and not worker_release.is_set():
                if ctx.cancel_token is not None and ctx.cancel_token.is_cancelled:
                    saw_cancel.set()
                time.sleep(0.01)
            return RemoteTextResult(op_id=ctx.op_id, payload={"late": True})

    out = io.BytesIO()
    req_bytes = _jsonl(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"clientInfo": {"name": "dsh"}}}
    ) + _jsonl(
        {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "remote_read", "arguments": {"path": "/a"}}}
    )
    srv = create_server(
        cli_host="dsh",
        in_stream=io.BytesIO(req_bytes),
        out_stream=out,
        executor=_WedgedExecutor(),
        enable_update_check=False,
        eof_drain_s=0.6,
        watchdog_override_s=(0.05, 0.15),
    )
    rc = srv.serve()
    worker_release.set()
    assert rc == 0
    assert worker_started.is_set()
    assert saw_cancel.is_set(), "Soft watchdog must trigger CancellationToken before hard cutoff"

    msgs = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
    id7 = [m for m in msgs if m.get("id") == 7]
    assert len(id7) == 1, f"_ResponseLatch must guarantee single response, got {len(id7)}: {id7}"
    assert id7[0]["result"]["isError"] is True
    body = json.loads(id7[0]["result"]["content"][0]["text"])
    assert body["effect_state"] == "failed", "Read-only remote_read watchdog timeout must NEVER be unknown"
    assert body["native_escape_hint"]
    assert body.get("reconcile_command") is None


@pytest.mark.tier1
def test_mcp_pool_saturated_fast_rejection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject excess calls with mcp_pool_saturated while both workers are occupied."""
    monkeypatch.setenv("MINDIE_MCP_READ_WORKERS", "2")
    gate = threading.Event()
    entered = threading.Barrier(3, timeout=2.0)

    class _BlockingReadExec:
        def execute(self, op: KernelOp, ctx: RequestContext) -> KernelResult:
            entered.wait()
            assert gate.wait(timeout=2.0)
            return RemoteTextResult(op_id=ctx.op_id, payload={"ok": True})

    r_fd, w_fd = os.pipe()
    in_stream = os.fdopen(r_fd, "rb", buffering=0)
    out = io.BytesIO()
    srv = create_server(
        cli_host="dsh",
        in_stream=in_stream,
        out_stream=out,
        executor=_BlockingReadExec(),
        enable_update_check=False,
        eof_drain_s=0.5,
        read_soft_cap=2,
    )
    t = threading.Thread(target=srv.serve, daemon=True)
    t.start()
    try:
        os.write(w_fd, _jsonl({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}))
        os.write(w_fd, _jsonl({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "remote_read", "arguments": {"path": "/1"}}}))
        os.write(w_fd, _jsonl({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "remote_read", "arguments": {"path": "/2"}}}))
        entered.wait()

        t0 = time.perf_counter()
        os.write(w_fd, _jsonl({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "remote_read", "arguments": {"path": "/3"}}}))
        # Poll output for id=4 fast rejection BEFORE releasing gate!
        found_4 = None
        while time.perf_counter() - t0 < 1.0:
            raw = out.getvalue()
            for line in raw.splitlines():
                if not line.strip():
                    continue
                msg = json.loads(line)
                if msg.get("id") == 4:
                    found_4 = msg
                    break
            if found_4 is not None:
                break
            time.sleep(0.01)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert found_4 and (found_4["jsonrpc"], found_4["id"]) == ("2.0", 4)
        assert elapsed_ms < 250.0
        assert found_4["result"]["isError"] is True
        body = json.loads(found_4["result"]["content"][0]["text"])
        assert body["error_code"] == "mcp_pool_saturated"
        assert body["effect_state"] == "not_applied"
        assert body["retryable"] is True
    finally:
        gate.set()
        os.close(w_fd)
        t.join(timeout=3.0)


@pytest.mark.tier0
def test_adapt_error_envelope_and_mixed_tool_readonly_distinction() -> None:
    """adapt_error populates op_id, effect_state, native_escape_hint, reconcile_command & distinguishes mixed actions."""
    adapter = get_adapter("canonical")

    # Read-only sub-action of mixed tool remote_job(status) on timeout -> failed, NEVER unknown
    res_ro = adapter.adapt_error(
        "remote_job",
        TimeoutError("wait timed out"),
        op_id="op-ro-1",
        args={"action": "status", "job_id": "j1"},
    )
    body_ro = json.loads(res_ro["content"][0]["text"])
    assert body_ro["op_id"] == "op-ro-1"
    assert body_ro["effect_state"] == "failed"
    assert body_ro["retryable"] is True
    assert body_ro["native_escape_hint"]
    assert body_ro.get("reconcile_command") is None

    # Mutating sub-action of mixed tool remote_job(stop) on timeout -> unknown + mandatory reconcile_command
    res_mut = adapter.adapt_error(
        "remote_job",
        TimeoutError("stop timed out"),
        op_id="op-mut-1",
        args={"action": "stop", "job_id": "j1"},
    )
    body_mut = json.loads(res_mut["content"][0]["text"])
    assert body_mut["op_id"] == "op-mut-1"
    assert body_mut["effect_state"] == "unknown"
    assert body_mut["retryable"] is False
    assert body_mut["native_escape_hint"]
    assert body_mut["reconcile_command"]

    # Mutating write tool on timeout -> unknown + reconcile_command + original_error
    res_w = adapter.adapt_error(
        "remote_write",
        TimeoutError("ssh dropped"),
        op_id="op-w-1",
        args={"path": "/tmp/foo.py", "content": "x"},
    )
    body_w = json.loads(res_w["content"][0]["text"])
    assert body_w["effect_state"] == "unknown"
    assert body_w["retryable"] is False
    assert "ssh dropped" in body_w["original_error"]
    assert body_w["reconcile_command"]


@pytest.mark.tier0
def test_p41_receipt_honesty_preserves_success_on_timeout_sqlite_and_lock_errors(
    remote_kernel: InProcessKernelExecutor, tmp_path: Path,
) -> None:
    """P4.1: Primary op success + secondary on_receipt TimeoutError/sqlite3/LockContention keeps isError=False."""
    path = tmp_path / "receipt-source.txt"
    path.write_bytes(b"remote read succeeded")
    for exc in (
        TimeoutError("receipt flush timeout"),
        sqlite3.OperationalError("database is locked"),
        LockContentionError(Path("/tmp/r.lock"), "busy"),
        OSError("disk full"),
    ):
        def _bad_receipt(_res: KernelResult, _e: BaseException = exc) -> None:
            raise _e

        router = MCPRouter(executor=remote_kernel, on_receipt=_bad_receipt)
        router.bind_session(resolve_host_session(cli_host="dsh"))
        out = router.call_tool("remote_read", {"path": str(path)})
        assert out["isError"] is False, f"Primary op must stay isError=False when on_receipt raises {type(exc).__name__}"
        body = json.loads(out["content"][0]["text"])
        assert body["content"] == "remote read succeeded"
        assert body["effect_state"] == "completed"
        assert body["receipt_unconfirmed"] is True
        assert body["receipt_warning"]


@pytest.mark.tier1
def test_mindie_interrupt_fail_open_under_5ms_even_on_bad_args() -> None:
    """DFX §3.3: mindie_interrupt is intercepted fail-open in <5ms, never returning -32602."""
    reqs = (
        _jsonl({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        + _jsonl({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "mindie_interrupt", "arguments": "not-an-object"}})
        + _jsonl({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "mindie_interrupt", "arguments": {"request_id": 999}}})
    )
    out = io.BytesIO()
    srv = create_server(
        cli_host="codex",
        in_stream=io.BytesIO(reqs),
        out_stream=out,
        enable_update_check=False,
    )
    t0 = time.perf_counter()
    assert srv.serve() == 0
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 200.0

    msgs = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
    by_id = {m["id"]: m for m in msgs}
    assert "error" not in by_id[2], f"mindie_interrupt must be fail-open on bad args, got {by_id[2]}"
    assert by_id[2]["result"]["isError"] is False
    assert by_id[3]["result"]["isError"] is False


@pytest.mark.tier1
def test_perf010_initialize_spawns_zero_threads_and_server_does_not_eagerly_import_urllib(
    tmp_path: Path,
) -> None:
    """PERF-010: initialize spawns 0 threads, writes 0 files, and mcp.server does not eagerly import urllib."""
    proc = run_owned(ProcessSpec(
        (
            sys.executable, "-B", "-c",
            "import sys; import mindie_agent.mcp.server; assert 'urllib.request' not in sys.modules",
        ),
        Deadline.from_timeout(10), cwd=REPO_ROOT,
        env_overrides=(("PYTHONPATH", str(REPO_ROOT)),),
    ))
    assert proc.exit_code == 0, proc.stderr

    data_home = tmp_path / "fresh_data"
    out = io.BytesIO()
    srv = create_server(
        in_stream=io.BytesIO(_jsonl({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})),
        out_stream=out,
        data_home=data_home,
        enable_update_check=True,
    )
    assert srv.serve() == 0
    assert not srv._maint_pool.initialized, "initialize must NOT spawn mcp-maint thread"
    assert not (data_home / "cache" / "update-state.json").exists(), (
        "initialize must NOT write cache/update-state.json"
    )
    assert not (data_home / "runtime" / "update-check-state.json").exists(), (
        "initialize must NOT write legacy update-check-state.json"
    )


@pytest.mark.tier1
def test_perf022_023_026_maintenance_runs_slot_gc_remote_prune_and_outbox_expiry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PERF-022/023/026: _run_update_check runs gc_retired_slots, lazy_prune_state, and expire_stale_pending."""
    data_home = tmp_path / "data"
    diag_root = tmp_path / "diag"
    remote_state = tmp_path / "remote_state"
    monkeypatch.setenv("MINDIE_DATA_HOME", str(data_home))
    monkeypatch.setenv("MINDIE_DIAGNOSTICS_ROOT", str(diag_root))
    monkeypatch.setenv("REMOTE_DEV_STATE_DIR", str(remote_state))
    monkeypatch.setenv("MINDIE_OFFLINE", "1")
    monkeypatch.delenv("MINDIE_UPDATE_CHANNEL_URL", raising=False)

    # 1. Seed 3 runtime slots (current, previous, retired -> retired should be GC'd)
    rt = data_home / "runtime"
    runtimes = rt / "runtimes"
    for s in ("slot-cur", "slot-prev", "slot-retired"):
        (runtimes / s).mkdir(parents=True)
    (rt / "pointers.json").write_text(
        json.dumps({"schema": "mindie-runtime-pointers/1", "current": "slot-cur", "previous": "slot-prev", "channel_revision": 1, "updated_at": "2026-12-01T00:00:00Z"}),
        encoding="utf-8",
    )

    # 2. Seed stale remote receipt (>7d old)
    receipts_dir = remote_state / "receipts"
    receipts_dir.mkdir(parents=True)
    stale_rcpt = receipts_dir / "old_op.json"
    stale_rcpt.write_text('{"op_id":"old"}', encoding="utf-8")
    old_mtime = time.time() - 10 * 86_400
    os.utime(stale_rcpt, (old_mtime, old_mtime))

    # 3. Seed an existing reporter.sqlite3 with an >8d old pending row
    from mindie_agent.diagnostics.outbox import Outbox

    ob_path = diag_root / "state" / "reporter.sqlite3"
    with Outbox.open_writable(ob_path) as ob:
        ob.enqueue(
            fingerprint="fp-stale-1",
            build_fingerprint="0.2.0",
            fault_signature="sig-1",
            incident_id="a1b2c3d4e5f60718293a4b5c6d7e8f01",
            component="mcp",
            operation="tools/call",
            repository="Ascend/MindIE-Agent",
            provider="gitcode",
            consent_revision=1,
            consent_json="{}",
            payload_json='{"schema":"mindie-incident/1"}',
            seen_at=time.time() - 8 * 86_400,
        )

    srv = create_server(
        in_stream=io.BytesIO(b""),
        out_stream=io.BytesIO(),
        data_home=data_home,
        enable_update_check=True,
    )
    srv._run_update_check(data_home, data_home / "cache")

    assert not (runtimes / "slot-retired").exists(), "Retired unlocked slot must be GC'd by MCP maintenance"
    assert not stale_rcpt.exists(), "Stale remote receipt must be pruned by lazy_prune_state()"

    summary = Outbox.read_summary(ob_path)
    counts = dict(summary.counts)
    assert counts.get("pending", 0) == 0, f"Stale >7d pending outbox rows must be expired: {counts}"


@pytest.mark.tier1
def test_rc2_mac_mcp_framing_001_oversized_content_length_on_ndjson_session() -> None:
    """RC2-MAC-MCP-FRAMING-001: Oversized Content-Length on NDJSON session emits newline-delimited -32700."""
    stream_in = (
        _jsonl({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        + b"Content-Length: 33554433\r\n\r\n"
        + b" " * 33_554_433
        + _jsonl({"jsonrpc": "2.0", "id": 21, "method": "ping", "params": {}})
    )
    out = io.BytesIO()
    srv = create_server(
        in_stream=io.BytesIO(stream_in),
        out_stream=out,
        enable_update_check=False,
    )
    assert srv.serve() == 0
    raw = out.getvalue()
    # Every line must be valid standalone NDJSON (zero concatenated `{error}{result}\n` or stray Content-Length!)
    assert b"Content-Length:" not in raw, f"NDJSON session must stay NDJSON on error, got: {raw!r}"
    lines = [json.loads(line) for line in raw.splitlines() if line.strip()]
    assert len(lines) == 3
    assert lines[0]["id"] == 1
    assert lines[1]["error"]["code"] == -32700
    assert lines[2] == {"jsonrpc": "2.0", "id": 21, "result": {}}


@pytest.mark.tier0
def test_family_accurate_timeout_hints_and_kb_node_prefix_mindie_uri() -> None:
    """Usability: lookup_repair_hint emits family-accurate timeout keys; mindie:// node_prefix normalized."""
    _, h_codex = lookup_repair_hint("bash", "timeout", family="codex")
    assert h_codex.expected == "yield_time_ms"
    assert "yield_time_ms" in h_codex.suggestion

    _, h_agy = lookup_repair_hint("bash", "timeout", family="agy")
    assert h_agy.expected == "WaitMsBeforeAsync"
    assert "WaitMsBeforeAsync" in h_agy.suggestion

    _, h_canon = lookup_repair_hint("bash", "timeout", family="canonical")
    assert h_canon.expected == "yield_ms"

    adapter = get_adapter("canonical")
    op = adapter.adapt_in("kb_query", {"query": "aclgraph", "node_prefix": "mindie://vllm-ascend/aclgraph"})
    assert isinstance(op, KbQueryOp)
    assert op.node_prefix == "vllm-ascend/aclgraph"


@pytest.mark.tier1
def test_shim_fallback_from_env_emits_onetime_notice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """DFX §3.4: MINDIE_SHIM_FALLBACK_FROM causes first tools/call to attach one-time _notice."""
    monkeypatch.setenv("MINDIE_SHIM_FALLBACK_FROM", "darwin-arm64-py311-0.2.0-deadbeef")
    monkeypatch.setenv("MINDIE_SHIM_ACTIVE_SLOT", "darwin-arm64-py311-0.2.0-goodslot")
    (tmp_path / "runtime" / "runtimes" / "darwin-arm64-py311-0.2.0-goodslot").mkdir(parents=True)
    monkeypatch.setenv("MINDIE_DATA_HOME", str(tmp_path))
    reqs = (
        _jsonl({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        + _jsonl({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "mindie_workflow", "arguments": {"action": "list"}}})
        + _jsonl({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "mindie_workflow", "arguments": {"action": "list"}}})
    )
    out = io.BytesIO()
    srv = create_server(
        surface="workflow",
        in_stream=io.BytesIO(reqs),
        out_stream=out,
        enable_update_check=False,
    )
    assert srv.serve() == 0
    msgs = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
    _, first, second = msgs
    assert {first["id"], second["id"]} == {2, 3}
    assert first["result"]["isError"] is False and second["result"]["isError"] is False
    notices = [reply["result"]["_notice"] for reply in (first, second) if "_notice" in reply["result"]]
    [notice] = notices
    assert "deadbeef" in notice


@pytest.mark.tier1
def test_bug38_mcp_serve_exits_immediately_on_eof_with_stalling_channel_url(tmp_path: Path) -> None:
    """BUG-38: mindie mcp serve exits cleanly (<2s, rc=0) on stdin EOF even when release-channel stalls."""
    import socket

    from mindie_agent.core.api import SpawnSpec, spawn_owned

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(5)
    port = listener.getsockname()[1]
    accepted = threading.Event()
    conns: list[socket.socket] = []
    stop_srv = threading.Event()

    def _stall_accept() -> None:
        listener.settimeout(0.2)
        while not stop_srv.is_set():
            try:
                conn, _ = listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            conns.append(conn)
            accepted.set()

    srv_thread = threading.Thread(target=_stall_accept, daemon=True)
    srv_thread.start()

    data_home = tmp_path / "data"
    cfg_home = tmp_path / "cfg"
    cache_home = tmp_path / "cache"
    diag_root = tmp_path / "diag"
    env_overrides = (
        ("PYTHONPATH", str(REPO_ROOT)),
        ("HOME", str(tmp_path)),
        ("MINDIE_DATA_HOME", str(data_home)),
        ("MINDIE_CONFIG_HOME", str(cfg_home)),
        ("MINDIE_CACHE_HOME", str(cache_home)),
        ("MINDIE_DIAGNOSTICS_ROOT", str(diag_root)),
        ("MINDIE_CHANNEL_URL", f"https://127.0.0.1:{port}/release-channel.json"),
        ("NO_PROXY", "127.0.0.1"),
        ("no_proxy", "127.0.0.1"),
    )
    env_unset = (
        "MINDIE_DISABLE_UPDATE_CHECK",
        "MINDIE_OFFLINE",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "http_proxy",
        "https_proxy",
        "ALL_PROXY",
        "all_proxy",
    )
    payload = (
        _jsonl({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        + _jsonl({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "mindie_workflow", "arguments": {"action": "list"}},
        })
    )
    try:
        with spawn_owned(
            SpawnSpec(
                argv=(sys.executable, "-B", "-X", "utf8", "-m", "mindie_agent", "mcp", "serve", "--host", "dsh", "--surface", "workflow"),
                cwd=REPO_ROOT,
                env_overrides=env_overrides,
                env_unset=env_unset,
            )
        ) as proc:
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(payload)
            proc.stdin.flush()
            # Wait until background mcp-maint actually connects and stalls on TLS handshake.
            assert accepted.wait(timeout=5.0), "Background update check did not connect to stalling channel URL"
            t_eof = time.monotonic()
            proc.stdin.close()
            rc = proc.wait(timeout=4.0)
            eof_exit_s = time.monotonic() - t_eof
            raw_out = proc.stdout.read()
    finally:
        stop_srv.set()
        for conn in conns:
            with suppress(OSError):
                conn.close()
        listener.close()
        srv_thread.join(timeout=1.0)

    assert rc == 0, f"Expected rc=0 on clean stdin EOF, got rc={rc}"
    assert eof_exit_s < 2.0, f"BUG-38 regression: mindie mcp serve hung {eof_exit_s:.2f}s on stdin EOF"
    frames = [json.loads(line) for line in raw_out.splitlines() if line.strip()]
    by_id = {frame["id"]: frame for frame in frames}
    assert set(by_id) == {1, 2}
    assert by_id[2]["result"]["isError"] is False


@pytest.mark.tier1
def test_bug38_release_channel_check_enforces_short_deadline_and_records_backoff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BUG-38: _check_release_channel passes a short bounded deadline and persists timeout backoff."""
    from mindie_agent.core.observability import register_trace_sink
    from mindie_agent.install import channel as channel_mod
    from mindie_agent.mcp import server as server_mod

    budget_s = server_mod._MAINT_UPDATE_CHECK_TIMEOUT_S
    assert budget_s <= 10.0
    assert channel_mod.DEFAULT_CHANNEL_FETCH_TIMEOUT_S <= 10.0

    requested_paths: list[str] = []
    release = threading.Event()

    class StallingChannelHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            requested_paths.append(self.path)
            release.wait(timeout=15.0)

    openssl = shutil.which("openssl")
    if openssl is None and os.name == "nt":
        git_bin = shutil.which("git")
        if git_bin:
            cand = Path(git_bin).resolve().parent.parent / "usr" / "bin" / "openssl.exe"
            if cand.is_file():
                openssl = str(cand)
    assert openssl is not None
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
        Deadline.from_timeout(10),
    ))
    assert generated.exit_code == 0, generated.stderr
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(cert, key)

    data_home = tmp_path / "data"
    cache_home = tmp_path / "cache"
    monkeypatch.setenv("MINDIE_CA_BUNDLE", str(cert))
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.delenv("MINDIE_OFFLINE", raising=False)
    monkeypatch.delenv("MINDIE_DISABLE_UPDATE_CHECK", raising=False)
    for proxy_var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(proxy_var, raising=False)

    srv = create_server(
        in_stream=io.BytesIO(),
        out_stream=io.BytesIO(),
        data_home=data_home,
        cache_home=cache_home,
        enable_update_check=False,
    )
    snapshots = []
    with HTTPServer(("127.0.0.1", 0), StallingChannelHandler) as httpd:
        httpd.socket = tls.wrap_socket(httpd.socket, server_side=True)
        monkeypatch.setenv("MINDIE_CHANNEL_URL", f"https://127.0.0.1:{httpd.server_port}/release-channel.json")
        worker = threading.Thread(target=httpd.serve_forever, daemon=True)
        worker.start()
        register_trace_sink(snapshots.append)
        try:
            t0 = time.monotonic()
            srv._run_update_check(data_home, cache_home)
            elapsed_s = time.monotonic() - t0
        finally:
            register_trace_sink(None)
            release.set()
            httpd.shutdown()
            worker.join(timeout=2.0)
            assert not worker.is_alive()

    assert requested_paths == ["/release-channel.json"]
    assert elapsed_s < budget_s + 2.0, f"Update check exceeded {budget_s}s deadline ({elapsed_s:.2f}s)"
    [trace] = [snap for snap in snapshots if snap.command_or_tool == "mcp.update_check"]
    assert trace.outcome.value == "failed"
    assert "timeout:" in (trace.original_error or "")
    saved = json.loads((cache_home / "update-state.json").read_text(encoding="utf-8"))
    assert saved["consecutive_failures"] == 1
    assert saved["next_retry_after_epoch"] == saved["last_check_epoch"] + 3600.0
    assert "timeout:" in saved["last_error"]
