# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""TRACK1-FINAL-POLISH regressions for H1H2 P2-6 (MCP atomic response claim before DFX trace flush)."""

from __future__ import annotations

import io
import json
import os
import threading
from typing import Any

import pytest

from mindie_agent.core.api import (
    OpTraceSnapshot,
    OutcomeState,
    RequestContext,
    register_trace_sink,
)
from mindie_agent.mcp.api import KernelOp, KernelResult, RemoteTextResult
from mindie_agent.mcp.server import create_server


def _jsonl(obj: dict[str, Any]) -> bytes:
    return json.dumps(obj, separators=(",", ":")).encode("utf-8") + b"\n"


@pytest.mark.tier1
def test_t1p_slow_trace_sink_cannot_let_watchdog_send_error_with_succeeded_trace() -> None:
    """H1H2 P2-6: Worker claims response slot atomically BEFORE finalizing/flushing DFX trace."""
    sink_entered = threading.Event()
    release_sink = threading.Event()
    snapshots: list[OpTraceSnapshot] = []

    def _blocking_sink(snap: OpTraceSnapshot) -> None:
        snapshots.append(snap)
        sink_entered.set()
        release_sink.wait(timeout=3.0)

    class _FastExecutor:
        def execute(self, op: KernelOp, ctx: RequestContext) -> KernelResult:
            del op
            return RemoteTextResult(op_id=ctx.op_id, payload={"ok": True, "value": "fast"})

    register_trace_sink(_blocking_sink)
    r_fd, w_fd = os.pipe()
    in_stream = os.fdopen(r_fd, "rb", buffering=0)
    out_stream = io.BytesIO()
    srv = create_server(
        cli_host="dsh",
        in_stream=in_stream,
        out_stream=out_stream,
        executor=_FastExecutor(),
        enable_update_check=False,
        eof_drain_s=1.5,
        watchdog_override_s=(0.02, 0.06),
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
                    "id": 42,
                    "method": "tools/call",
                    "params": {"name": "remote_read", "arguments": {"path": "/ok"}},
                }
            ),
        )
        assert sink_entered.wait(timeout=2.0), "Trace sink was not invoked"
        # Stay blocked well past the 60ms hard watchdog deadline!
        threading.Event().wait(timeout=0.18)
        release_sink.set()
    finally:
        release_sink.set()
        os.close(w_fd)
        server_thread.join(timeout=3.0)
        register_trace_sink(None)

    msgs = [json.loads(line) for line in out_stream.getvalue().splitlines() if line.strip()]
    by_id = {m.get("id"): m for m in msgs}
    assert 42 in by_id
    # Wire outcome and DFX trace outcome MUST match (both success, never isError=true + succeeded!)
    assert by_id[42]["result"]["isError"] is False, (
        f"Watchdog overwrote response during slow trace flush: {by_id[42]}"
    )
    assert len(snapshots) == 1
    assert snapshots[0].outcome is OutcomeState.SUCCEEDED


@pytest.mark.tier1
def test_t1p_watchdog_winning_before_worker_records_timeout_trace_not_succeeded() -> None:
    """When hard watchdog wins before worker completes call_tool, trace MUST record watchdog timeout."""
    worker_started = threading.Event()
    release_worker = threading.Event()
    snapshots: list[OpTraceSnapshot] = []

    class _SlowExecutor:
        def execute(self, op: KernelOp, ctx: RequestContext) -> KernelResult:
            del op
            worker_started.set()
            release_worker.wait(timeout=3.0)
            return RemoteTextResult(op_id=ctx.op_id, payload={"late": True})

    register_trace_sink(snapshots.append)
    r_fd, w_fd = os.pipe()
    in_stream = os.fdopen(r_fd, "rb", buffering=0)
    out_stream = io.BytesIO()
    srv = create_server(
        cli_host="dsh",
        in_stream=in_stream,
        out_stream=out_stream,
        executor=_SlowExecutor(),
        enable_update_check=False,
        eof_drain_s=1.5,
        watchdog_override_s=(0.02, 0.06),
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
                    "id": 99,
                    "method": "tools/call",
                    "params": {"name": "remote_read", "arguments": {"path": "/slow"}},
                }
            ),
        )
        assert worker_started.wait(timeout=2.0)
        # Wait past the 60ms hard watchdog so watchdog wins the latch first.
        threading.Event().wait(timeout=0.16)
        release_worker.set()
    finally:
        release_worker.set()
        os.close(w_fd)
        server_thread.join(timeout=3.0)
        register_trace_sink(None)

    msgs = [json.loads(line) for line in out_stream.getvalue().splitlines() if line.strip()]
    by_id = {m.get("id"): m for m in msgs}
    assert by_id[99]["result"]["isError"] is True
    assert len(snapshots) == 1
    assert snapshots[0].outcome is OutcomeState.FAILED
    assert snapshots[0].error_code == "mcp_watchdog_timeout"
