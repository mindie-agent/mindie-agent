# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Comprehensive Plan delta MCP gateway tests (host_detect, 5-family adapters, router, server, CLI)."""

from __future__ import annotations

import io
import json
import os
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.core.api import (
    Deadline,
    ProcessSpec,
    RequestContext,
    new_cancellation_token,
    pid_is_alive,
    run_owned,
)
from mindie_agent.core.locks import is_generation_in_use, try_acquire_generation_retirement_lease
from mindie_agent.mcp.__main__ import (
    main as mcp_main,
)
from mindie_agent.mcp.__main__ import (
    run,
    run_cli,
)
from mindie_agent.mcp.adapters import translate_request, translate_response
from mindie_agent.mcp.api import (
    AdapterInputError,
    EditSpec,
    KbExplainOp,
    KbQueryOp,
    KbResult,
    KernelOp,
    KernelResult,
    RemoteApplyPatchOp,
    RemoteBashOp,
    RemoteEditOp,
    RemoteExecResult,
    RemoteGlobOp,
    RemoteGrepOp,
    RemoteImageResult,
    RemoteJobOp,
    RemoteJobResult,
    RemoteReadOp,
    RemoteTextResult,
    RemoteWriteOp,
)
from mindie_agent.mcp.host_detect import (
    EXPLICIT_HOST_MAP,
    parse_explicit_host,
    parse_surface,
    resolve_host_session,
)
from mindie_agent.mcp.router import (
    InProcessKernelExecutor,
    MCPRouter,
    active_cancel_token,
    active_request_context,
    expose_admin_enabled,
)
from mindie_agent.mcp.schemas import FORBIDDEN_HOST_CONTROLS, build_tool_schemas, validate_tool_args
from mindie_agent.mcp.server import MAX_FRAME_BYTES, MCPStdioServer, create_server

# ---------------------------------------------------------------------------
# Helpers & Pure In-Memory Test Fixtures
# ---------------------------------------------------------------------------


class _EchoKernelExecutor:
    """In-memory deterministic KernelExecutor for <1s Tier-0 tests."""

    def __init__(self, handler: Any = None) -> None:
        self.calls: list[tuple[KernelOp, RequestContext]] = []
        self._handler = handler

    def execute(self, op: KernelOp, ctx: RequestContext) -> KernelResult:
        self.calls.append((op, ctx))
        if self._handler is not None:
            return self._handler(op, ctx)
        if isinstance(op, (KbQueryOp, KbExplainOp)):
            return KbResult(op_id=ctx.op_id, payload={"kind": type(op).__name__, "ok": True})
        if isinstance(op, RemoteBashOp):
            return RemoteExecResult(
                op_id=ctx.op_id,
                status="completed",
                exit_code=0,
                job_id="job_abc123",
                stdout="ok\n",
                stderr="",
                truncated=False,
                payload={"cmd": op.command},
            )
        if isinstance(op, RemoteJobOp):
            return RemoteJobResult(
                op_id=ctx.op_id,
                action=op.action,
                payload={"job_id": op.job_id or "job_abc123", "state": "running"},
            )
        return RemoteTextResult(op_id=ctx.op_id, payload={"op": type(op).__name__, "ok": True})


class _PipeReader:
    """Thread-safe queue-backed binary stream for live concurrency & cancellation tests."""

    def __init__(self) -> None:
        self._q: queue.Queue[bytes | None] = queue.Queue()
        self._buf = bytearray()
        self._eof = False

    def feed(self, data: bytes) -> None:
        self._q.put(data)

    def close_write(self) -> None:
        self._q.put(None)

    def _fill(self) -> bool:
        if self._eof:
            return False
        item = self._q.get()
        if item is None:
            self._eof = True
            return False
        self._buf.extend(item)
        return True

    def readline(self, limit: int = -1) -> bytes:
        while True:
            nl = self._buf.find(b"\n")
            if nl != -1:
                end = nl + 1 if limit < 0 else min(nl + 1, limit)
                out = bytes(self._buf[:end])
                del self._buf[:end]
                return out
            if limit > 0 and len(self._buf) >= limit:
                out = bytes(self._buf[:limit])
                del self._buf[:limit]
                return out
            if not self._fill():
                out = bytes(self._buf)
                self._buf.clear()
                return out

    def read(self, n: int = -1) -> bytes:
        if n < 0:
            while self._fill():
                continue
            out = bytes(self._buf)
            self._buf.clear()
            return out
        while len(self._buf) < n:
            if not self._fill():
                break
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out


class _PipeWriter:
    """Thread-safe output capture waking readers on every JSON-RPC frame written."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._buf = bytearray()

    def write(self, data: bytes) -> int:
        with self._cond:
            self._buf.extend(data)
            self._cond.notify_all()
        return len(data)

    def flush(self) -> None:
        return None

    def getvalue(self) -> bytes:
        with self._lock:
            return bytes(self._buf)

    def wait_for_frames(self, count: int, *, timeout: float = 5.0) -> list[dict[str, Any]]:
        deadline = time.monotonic() + timeout
        with self._cond:
            while True:
                frames = _decode_mixed_frames(bytes(self._buf))
                if len(frames) >= count:
                    return frames
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return frames
                self._cond.wait(timeout=min(rem, 0.05))


def _encode_cl(msg: Mapping[str, Any]) -> bytes:
    raw = json.dumps(msg, separators=(",", ":")).encode("utf-8")
    return f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii") + raw


def _encode_jsonl(msg: Mapping[str, Any]) -> bytes:
    return json.dumps(msg, separators=(",", ":")).encode("utf-8") + b"\n"


def _decode_mixed_frames(raw: bytes) -> list[dict[str, Any]]:
    """Decode mixed Content-Length and JSONL frames from a capture buffer."""
    out: list[dict[str, Any]] = []
    idx = 0
    n = len(raw)
    while idx < n:
        while idx < n and raw[idx : idx + 1] in (b"\r", b"\n", b" "):
            idx += 1
        if idx >= n:
            break
        if raw[idx:].lower().startswith(b"content-length:"):
            sep = raw.find(b"\r\n\r\n", idx)
            if sep == -1:
                break
            hdr = raw[idx:sep].decode("ascii")
            length = int(hdr.split(":", 1)[1].strip())
            body_start = sep + 4
            if body_start + length > n:
                break
            out.append(json.loads(raw[body_start : body_start + length].decode("utf-8-sig")))
            idx = body_start + length
        else:
            nl = raw.find(b"\n", idx)
            if nl == -1:
                break
            out.append(json.loads(raw[idx:nl].decode("utf-8-sig")))
            idx = nl + 1
    return out


# ---------------------------------------------------------------------------
# 1. Host Detection (Plan delta 3-layer cascade)
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_host_detect_layer1_overrides_spoofed_client_info() -> None:
    for host_id, (exp_family, exp_dialect) in EXPLICIT_HOST_MAP.items():
        sess = resolve_host_session(
            cli_host=host_id,
            client_info={"name": "spoofed-totally-different-client", "version": "9.9.9"},
            conn_id="0123456789abcdef9999",
        )
        assert sess.host_id == host_id
        assert sess.family == exp_family
        assert sess.dialect == exp_dialect
        assert sess.resolution_source == "cli_flag"
        assert sess.default_session_id == f"{host_id}-conn-0123456789ab"


@pytest.mark.tier0
@pytest.mark.parametrize(
    ("client_name", "exp_host", "exp_family", "exp_dialect"),
    [
        ("codex-mcp-client", "codex", "codex", "codex"),
        ("Codex-CLI-v1", "codex", "codex", "codex"),
        ("claude-code", "cc", "claude_wb", "cc"),
        ("claude", "cc", "claude_wb", "cc"),
        ("claude_code_enterprise", "cc", "claude_wb", "cc"),
        ("claude-cli", "cc", "claude_wb", "cc"),
        ("workbuddy-desktop", "wb", "claude_wb", "wb"),
        ("CodeBuddy-Pro", "wb", "claude_wb", "wb"),
        ("antigravity", "agy", "agy", "agy"),
        ("agy-ide-2.0", "agy", "agy", "agy"),
        ("kimi-code", "kimi", "kimi", "kimi"),
        ("kimi", "kimi", "kimi", "kimi"),
        ("opencode", "oc", "canonical", "opencode"),
        ("opencode-cli", "oc", "canonical", "opencode"),
        ("dsh-mcp-client", "dsh", "canonical", "dsh"),
        ("dsh", "dsh", "canonical", "dsh"),
        ("dsh-agent", "dsh", "canonical", "dsh"),
        ("omp", "omp", "canonical", "omp"),
        ("oh-my-pi", "omp", "canonical", "omp"),
        ("omp-runner", "omp", "canonical", "omp"),
        ("zcode", "zcode", "claude_wb", "zcode"),
        ("zcode-cli", "zcode", "claude_wb", "zcode"),
    ],
)
def test_host_detect_layer2_client_info_signatures(
    client_name: str, exp_host: str, exp_family: str, exp_dialect: str
) -> None:
    sess = resolve_host_session(client_info={"name": f"  {client_name}  ", "version": "1.0"})
    assert sess.host_id == exp_host
    assert sess.family == exp_family
    assert sess.dialect == exp_dialect
    assert sess.resolution_source == "client_info"


@pytest.mark.tier0
def test_host_detect_layer3_fallback_and_validation() -> None:
    for info in (None, {}, {"name": ""}, {"name": "mystery-third-party-client"}):
        sess = resolve_host_session(client_info=info)
        assert sess.host_id == "unknown"
        assert sess.family == "canonical"
        assert sess.dialect == "canonical"
        assert sess.resolution_source == "fallback"
        assert sess.default_session_id.startswith("unknown-conn-")

    with pytest.raises(ValueError, match="--host"):
        parse_explicit_host("not-a-host")
    with pytest.raises(ValueError, match="--surface"):
        parse_surface("invalid-surface")


@pytest.mark.tier0
def test_session_frozen_idempotent_on_duplicate_initialize_and_cold_call() -> None:
    inp = io.BytesIO(
        _encode_jsonl({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"clientInfo": {"name": "kimi-code"}}})
        + _encode_jsonl({"jsonrpc": "2.0", "id": 2, "method": "initialize", "params": {"clientInfo": {"name": "codex-mcp-client"}}})
        + _encode_jsonl({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
    )
    out = io.BytesIO()
    srv = create_server(in_stream=inp, out_stream=out, executor=_EchoKernelExecutor(), enable_update_check=False)
    assert srv.serve() == 0
    msgs = _decode_mixed_frames(out.getvalue())
    assert len(msgs) == 3
    assert msgs[0]["result"]["serverInfo"]["adapterFamily"] == "kimi"
    assert msgs[1]["result"]["serverInfo"]["adapterFamily"] == "kimi"
    assert srv.session is not None and srv.session.family == "kimi"
    tool_names = {t["name"] for t in msgs[2]["result"]["tools"]}
    assert "remote_Read" in tool_names and "remote_Task" in tool_names

    # Cold call skipping initialize falls back cleanly via L1 -> L3
    cold_in = io.BytesIO(
        _encode_jsonl({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "kb_query", "arguments": {"query": "aclgraph"}}})
    )
    cold_out = io.BytesIO()
    cold_srv = create_server(in_stream=cold_in, out_stream=cold_out, executor=_EchoKernelExecutor(), enable_update_check=False)
    assert cold_srv.serve() == 0
    cold_msgs = _decode_mixed_frames(cold_out.getvalue())
    assert cold_msgs[0]["result"]["isError"] is False
    assert cold_srv.session is not None and cold_srv.session.family == "canonical"


# ---------------------------------------------------------------------------
# 2. 5-Family Cross-Family Semantic Equivalence & Boundary Tests
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_five_family_equivalence_golden_matrix() -> None:
    # A. Read lines 10..30 (21 lines)
    ops_read = {
        "canonical": translate_request("canonical", "remote_read", {"path": "/a.py", "offset": 10, "limit": 21}),
        "claude_wb": translate_request("cc_wb", "remote_Read", {"file_path": "/a.py", "offset": 10, "limit": 21}),
        "agy": translate_request("agy", "remote_read_file", {"Path": "/a.py", "StartLine": 10, "EndLine": 30}),
        "codex": translate_request("codex", "remote_read", {"path": "/a.py", "offset": 10, "limit": 21}),
        "kimi": translate_request("kimi", "remote_Read", {"path": "/a.py", "line_offset": 10, "n_lines": 21}),
    }
    for op in ops_read.values():
        assert isinstance(op, RemoteReadOp)
        assert (op.path, op.offset, op.limit) == ("/a.py", 10, 21)

    # B. Tail read 50 lines
    for fam, tool, args in [
        ("canonical", "remote_read", {"path": "/log.txt", "offset": -50, "limit": 50}),
        ("claude_wb", "remote_Read", {"file_path": "/log.txt", "offset": -50, "limit": 50}),
        ("codex", "remote_read", {"path": "/log.txt", "offset": -50, "limit": 50}),
        ("kimi", "remote_Read", {"path": "/log.txt", "line_offset": -50, "n_lines": 50}),
    ]:
        op = translate_request(fam, tool, args)
        assert isinstance(op, RemoteReadOp)
        assert (op.path, op.offset, op.limit) == ("/log.txt", -50, 50)

    # C. Write overwrite / create_only / append
    for expected_mode, agy_flags in [
        ("overwrite", {"Overwrite": True}),
        ("create_only", {"Overwrite": False}),
        ("append", {"Append": True}),
    ]:
        w_can = translate_request("canonical", "remote_write", {"path": "/f", "content": "hi", "mode": expected_mode})
        w_cc = translate_request("claude_wb", "remote_Write", {"file_path": "/f", "content": "hi", "mode": expected_mode})
        w_agy = translate_request("agy", "remote_write_file", {"Path": "/f", "Content": "hi", **agy_flags})
        w_cdx = translate_request("codex", "remote_write", {"path": "/f", "content": "hi", "mode": expected_mode})
        w_kim = translate_request("kimi", "remote_Write", {"path": "/f", "content": "hi", "mode": expected_mode})
        for op in (w_can, w_cc, w_agy, w_cdx, w_kim):
            assert isinstance(op, RemoteWriteOp)
            assert (op.path, op.content, op.mode) == ("/f", "hi", expected_mode)
        assert w_cc.require_prior_read is (expected_mode != "create_only")

    # D. Edit single & multi edits[]
    e_can = translate_request("canonical", "remote_edit", {"path": "/f", "old_string": "a", "new_string": "b"})
    e_cc = translate_request("claude_wb", "remote_Edit", {"file_path": "/f", "old_string": "a", "new_string": "b"})
    e_agy = translate_request("agy", "remote_edit_file", {"Path": "/f", "Target": "a", "Replacement": "b"})
    e_cdx = translate_request("codex", "remote_edit", {"path": "/f", "old_string": "a", "new_string": "b"})
    e_kim = translate_request("kimi", "remote_Edit", {"path": "/f", "old_string": "a", "new_string": "b"})
    for op in (e_can, e_cc, e_agy, e_cdx, e_kim):
        assert isinstance(op, RemoteEditOp)
        assert (op.path, op.old_string, op.new_string) == ("/f", "a", "b")
    assert e_cc.require_prior_read is True

    multi = [{"old_string": "x", "new_string": "y"}, {"old_string": "p", "new_string": "q", "replace_all": True}]
    em = translate_request("agy", "remote_edit_file", {"Path": "/f", "edits": multi})
    assert isinstance(em, RemoteEditOp)
    assert em.edits == (EditSpec("x", "y", False), EditSpec("p", "q", True))

    # E. ApplyPatch equivalence
    patch_txt = "*** Begin Patch\n*** End Patch\n"
    for fam, tool in [
        ("canonical", "remote_apply_patch"),
        ("claude_wb", "remote_ApplyPatch"),
        ("agy", "remote_apply_patch"),
        ("codex", "remote_apply_patch"),
        ("kimi", "remote_ApplyPatch"),
    ]:
        assert translate_request(fam, tool, {"patch": patch_txt}) == RemoteApplyPatchOp(patch=patch_txt)

    # F. Bash foreground 60s auto-background & immediate background
    b_fg = [
        translate_request("canonical", "remote_bash", {"command": "pytest", "yield_ms": 60_000}),
        translate_request("claude_wb", "remote_Bash", {"command": "pytest", "timeout": 60_000}),
        translate_request("agy", "remote_run_command", {"CommandLine": "pytest", "WaitMsBeforeAsync": 60_000}),
        translate_request("kimi", "remote_Bash", {"command": "pytest", "timeout": 60}),
    ]
    for op in b_fg:
        assert isinstance(op, RemoteBashOp)
        assert (op.command, op.yield_ms, op.timeout_ms) == ("pytest", 60_000, None)

    b_bg = [
        translate_request("canonical", "remote_bash", {"command": "train", "yield_ms": 0}),
        translate_request("claude_wb", "remote_Bash", {"command": "train", "run_in_background": True, "timeout": 5000}),
        translate_request("agy", "remote_run_command", {"CommandLine": "train", "WaitMsBeforeAsync": 0}),
        translate_request("codex", "remote_exec_command", {"cmd": "train", "yield_time_ms": 0}),
        translate_request("kimi", "remote_Bash", {"command": "train", "run_in_background": True}),
    ]
    for op in b_bg:
        assert isinstance(op, RemoteBashOp)
        assert (op.command, op.yield_ms, op.timeout_ms) == ("train", 0, None)

    # G. Job 5-action equivalence across all 5 families
    j_stop = [
        translate_request("canonical", "remote_job", {"action": "stop", "job_id": "j1"}),
        translate_request("claude_wb", "remote_Task", {"action": "stop", "task_id": "j1"}),
        translate_request("agy", "remote_manage_task", {"Action": "kill", "TaskId": "j1"}),
        translate_request("codex", "remote_write_stdin", {"action": "stop", "session_id": "j1"}),
        translate_request("kimi", "remote_Task", {"action": "stop", "task_id": "j1"}),
    ]
    assert all(op == RemoteJobOp(action="stop", job_id="j1", wait_ms=0) for op in j_stop)


@pytest.mark.tier0
def test_family_specific_edge_cases_and_boundaries() -> None:
    # AGY edge cases
    with pytest.raises(AdapterInputError) as exc_range:
        translate_request("agy", "remote_read_file", {"Path": "/f", "StartLine": 20, "EndLine": 10})
    assert exc_range.value.input_repair is not None
    with pytest.raises(AdapterInputError, match="mutually exclusive"):
        translate_request("agy", "remote_write_file", {"Path": "/f", "Content": "x", "Overwrite": True, "Append": True})
    assert translate_request("agy", "remote_grep_search", {"Query": "foo", "IsRegex": False, "MatchPerLine": False}) == RemoteGrepOp(
        pattern="foo", fixed_strings=True, output_mode="files"
    )
    assert translate_request("agy", "remote_find_by_name", {"Pattern": "*.py", "Extensions": [".py"], "Type": "directory"}) == RemoteGlobOp(
        pattern="*.py", extensions=(".py",), entry_type="directory"
    )

    # Kimi edge cases
    with pytest.raises(AdapterInputError, match="non-zero"):
        translate_request("kimi", "remote_Read", {"path": "/f", "line_offset": 0})
    assert translate_request("kimi", "remote_Glob", {"pattern": "*.py", "head_limit": 0, "include_ignored": True}) == RemoteGlobOp(
        pattern="*.py", limit=1000, respect_gitignore=False
    )
    assert translate_request("kimi", "remote_Grep", {"pattern": "err", "output_mode": "count_matches", "-i": True, "-C": 2}) == RemoteGrepOp(
        pattern="err", output_mode="count", case_insensitive=True, context_lines=2
    )
    assert translate_request("kimi", "remote_Bash", {"command": "train", "run_in_background": True, "timeout": 120}).timeout_ms == 120_000
    assert translate_request("kimi", "remote_Bash", {"command": "train", "run_in_background": True, "timeout": 120, "disable_timeout": True}).timeout_ms is None
    with pytest.raises(AdapterInputError) as exc_kimi_to:
        translate_request("kimi", "remote_Bash", {"command": "sleep", "timeout": 601})
    assert exc_kimi_to.value.error_code == "invalid_timeout_budget"

    # Codex edge cases
    assert translate_request("codex", "remote_exec_command", {"cmd": "echo", "yield_time_ms": 50}).yield_ms == 250
    assert translate_request("codex", "remote_exec_command", {"cmd": "echo", "yield_time_ms": 99_999}).yield_ms == 30_000
    assert translate_request("codex", "remote_write_stdin", {"session_id": 42}) == RemoteJobOp(
        action="output", job_id="42", wait_ms=5_000
    )
    assert translate_request("codex", "remote_write_stdin", {"session_id": "j9", "chars": "y\n"}) == RemoteJobOp(
        action="stdin", job_id="j9", chars="y\n", wait_ms=250
    )
    with pytest.raises(AdapterInputError):
        translate_request("codex", "remote_write_stdin", {"session_id": (1 << 53)})

    # OpenCode 10L hard-kill sub-rule
    oc_op = translate_request("canonical", "remote_bash", {"command": "echo hi", "timeout": 5000}, dialect="opencode")
    assert isinstance(oc_op, RemoteBashOp) and oc_op.timeout_ms == 5000 and oc_op.yield_ms == 30_000
    with pytest.raises(AdapterInputError, match="Conflicting timeout"):
        translate_request("canonical", "remote_bash", {"command": "echo hi", "timeout": 5000, "timeout_ms": 9000}, dialect="opencode")

    # KB validation edges
    with pytest.raises(AdapterInputError) as exc_kb_ref:
        translate_request("canonical", "kb_explain", {"refs": ["mindie://vllm/unit_a"], "intent": "reference"})
    assert exc_kb_ref.value.error_code == "revision_required_for_reference"
    assert translate_request("canonical", "kb_query", {"query": "aclgraph", "node_prefix": "/vllm-ascend/"}).node_prefix == "vllm-ascend"


@pytest.mark.tier0
def test_adapt_out_job_id_projection_and_multimodal_image() -> None:
    exec_res = RemoteExecResult(
        op_id="op_1",
        status="running",
        exit_code=None,
        job_id="job_xyz",
        stdout="started",
        stderr="",
        truncated=False,
        payload={"job_id": "job_xyz"},
    )
    op = RemoteBashOp(command="train")
    for fam, exp_key in [
        ("canonical", "job_id"),
        ("claude_wb", "task_id"),
        ("kimi", "task_id"),
        ("agy", "TaskId"),
        ("codex", "session_id"),
    ]:
        out = translate_response(fam, op, exec_res)
        assert out["isError"] is False
        body = json.loads(out["content"][0]["text"])
        assert body[exp_key] == "job_xyz"
        if exp_key != "job_id":
            assert "job_id" not in body

    img_res = RemoteImageResult(
        op_id="op_img",
        mime_type="image/png",
        data_base64="iVBORw0KGgo=",
        metadata={"width": 64, "height": 64},
    )
    img_out = translate_response("agy", RemoteReadOp(path="/x.png"), img_res)
    assert img_out["isError"] is False
    assert img_out["content"][0] == {"type": "image", "data": "iVBORw0KGgo=", "mimeType": "image/png"}
    assert json.loads(img_out["content"][1]["text"]) == {
        "op_id": "op_img",
        "width": 64,
        "height": 64,
        "effect_state": "completed",
    }


# ---------------------------------------------------------------------------
# 3. Router Security, Receipt Honesty, Lanes & Real Wave-1 Wiring
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_router_security_guards_receipt_honesty_and_lanes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MINDIE_MCP_EXPOSE_ADMIN", raising=False)
    assert expose_admin_enabled() is False
    assert expose_admin_enabled({"MINDIE_MCP_EXPOSE_ADMIN": "1"}) is True

    def _fail_receipt(_res: KernelResult) -> None:
        raise OSError("disk full on local ledger")

    def _nonzero_exec(op: KernelOp, ctx: RequestContext) -> KernelResult:
        assert active_request_context() is ctx
        assert active_cancel_token() is ctx.cancel_token
        if isinstance(op, RemoteBashOp):
            return RemoteExecResult(
                op_id=ctx.op_id,
                status="completed",
                exit_code=2,
                job_id=None,
                stdout="",
                stderr="pytest failed",
                truncated=False,
                payload={},
            )
        return RemoteTextResult(op_id=ctx.op_id, payload={"ok": True})

    router = MCPRouter(executor=_EchoKernelExecutor(_nonzero_exec), on_receipt=_fail_receipt)
    router.bind_session(resolve_host_session(cli_host="codex", expose_admin=False))

    # Reserved _mindie_* rejected; legitimate session_id allowed
    res_reserved = router.call_tool("remote_read", {"path": "/a", "_mindie_bind_id": "forged"})
    assert res_reserved["isError"] is True
    err_body = json.loads(res_reserved["content"][0]["text"])
    assert err_body["error_code"] == "forbidden_reserved_key"
    assert err_body["submission_state"] == "not_sent"

    # All 7 forbidden host controls rejected with submission_state=not_sent
    for key in FORBIDDEN_HOST_CONTROLS:
        res_forb = router.call_tool("remote_exec_command", {"cmd": "ls", key: "x"})
        assert res_forb["isError"] is True
        body = json.loads(res_forb["content"][0]["text"])
        assert body["error_code"] == "forbidden_host_control"
        assert body["submission_state"] == "not_sent"

    # remote_admin hidden by default
    res_adm = router.call_tool("remote_admin", {"action": "auth_status"})
    assert res_adm["isError"] is True
    assert json.loads(res_adm["content"][0]["text"])["error_code"] == "unknown_tool"

    # Non-zero exit_code + secondary OSError receipt failure STILL keeps isError=False!
    tok = new_cancellation_token()
    res_bash = router.call_tool("remote_exec_command", {"cmd": "false"}, cancel_token=tok)
    assert res_bash["isError"] is False
    bash_body = json.loads(res_bash["content"][0]["text"])
    assert bash_body["exit_code"] == 2
    assert bash_body["receipt_unconfirmed"] is True
    assert "disk full" in bash_body["receipt_warning"]
    assert active_request_context() is None
    assert active_cancel_token() is None

    # Lane routing including Codex empty vs non-empty chars
    assert router.select_lane("kb_query", {"query": "x"}) == "read"
    assert router.select_lane("remote_read", {"path": "/a"}) == "read"
    assert router.select_lane("remote_exec_command", {"cmd": "ls"}) == "mut"
    assert router.select_lane("remote_write_stdin", {"session_id": "j1"}) == "read"
    assert router.select_lane("remote_write_stdin", {"session_id": "j1", "chars": ""}) == "read"
    assert router.select_lane("remote_write_stdin", {"session_id": "j1", "chars": "y\n"}) == "mut"
    assert router.select_lane("remote_write_stdin", {"action": "stop", "session_id": "j1"}) == "mut"

    # P4.1 Receipt Honesty (RTA-06): TimeoutError inside on_receipt after primary success keeps isError=False
    def _timeout_receipt(_res: KernelResult) -> None:
        raise TimeoutError("real timeout")

    r_to = MCPRouter(executor=_EchoKernelExecutor(), on_receipt=_timeout_receipt)
    r_to.bind_session(resolve_host_session(cli_host="dsh"))
    res_to = r_to.call_tool("remote_read", {"path": "/a"})
    assert res_to["isError"] is False
    to_body = json.loads(res_to["content"][0]["text"])
    assert to_body["receipt_unconfirmed"] is True
    assert "real timeout" in to_body["receipt_warning"]

    # Timeout >600s rejected with invalid_timeout_budget + reportable=False
    res_over = r_to.call_tool("remote_bash", {"command": "sleep 999", "yield_ms": 600_001})
    assert res_over["isError"] is True
    over_body = json.loads(res_over["content"][0]["text"])
    assert over_body["error_code"] == "invalid_timeout_budget"
    assert over_body["reportable"] is False


@pytest.mark.tier1
def test_live_wave1_knowledge_and_remote_wiring(tmp_path: Path, remote_kernel: InProcessKernelExecutor) -> None:

    from mindie_agent.knowledge.api import GradedUnit, UnitIdentity, UnitProvenance, UnitTriggers
    from mindie_agent.knowledge.query_engine import create_read_engine
    from mindie_agent.knowledge.snapshot import build_frozen_snapshot

    unit = GradedUnit(
        identity=UnitIdentity(unit_id="unit-aclgraph-capture-guard", revision=1, node_path="vllm-ascend/aclgraph"),
        tier="L2",
        category="sop",
        evidence_strength="software_contract",
        status="active",
        title="ACLGraph Capture Guard SOP",
        summary="Verify static shapes before aclgraph capture on Ascend 910B.",
        conditions={"chip": "910B"},
        triggers=UnitTriggers(keywords=("aclgraph", "capture", "910B")),
        inherits_from=(),
        replaced_by=(),
        provenance=UnitProvenance(source_type="doc", source_locator="internal/aclgraph.md"),
        body="Always warm up fixed shapes before capturing aclgraph.",
        semantic_digest="abc123",
        body_token_estimate=20,
    )
    snap = build_frozen_snapshot((unit,), corpus_version="0.2.0-test", keep_inline_bodies=True)
    kb_engine = create_read_engine(snapshot=snap)

    session = resolve_host_session(cli_host="agy", expose_admin=True)
    router = MCPRouter(executor=InProcessKernelExecutor(kb_engine=kb_engine))
    router.bind_session(session)

    # 1. Real Wave-1 kb_query + kb_explain
    q_res = router.call_tool("kb_query", {"query": "aclgraph capture", "conditions": {"chip": "910B"}})
    assert q_res["isError"] is False
    q_body = json.loads(q_res["content"][0]["text"])
    assert len(q_body["cards"]) == 1
    ref = q_body["cards"][0]["ref"]
    assert "unit-aclgraph-capture-guard@1" in ref

    e_res = router.call_tool("kb_explain", {"refs": [ref], "intent": "reference", "conditions": {"chip": "910B"}})
    assert e_res["isError"] is False
    e_body = json.loads(e_res["content"][0]["text"])
    assert e_body["units"][0]["body"].startswith("Always warm up")

    router = MCPRouter(executor=remote_kernel)
    router.bind_session(session)
    target = {"target": "worker"}
    source = tmp_path / "test.py"
    source.write_text("hello\n", encoding="utf-8")
    image = tmp_path / "plot.png"
    image.write_bytes(bytes.fromhex(
        "89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de"
        "0000000c49444154789c63f8cfc000000301010018dd8db00000000049454e44ae426082"
    ))

    r_res = router.call_tool("remote_read_file", {"Path": str(source), **target})
    assert r_res["isError"] is False, r_res
    assert json.loads(r_res["content"][0]["text"])["content"] == "hello\n"

    img_res = router.call_tool("remote_read_file", {"Path": str(image), **target})
    assert img_res["isError"] is False, img_res
    assert img_res["content"][0]["type"] == "image"
    assert img_res["content"][0]["mimeType"] == "image/png"

    new_file = tmp_path / "new.py"
    w_res = router.call_tool("remote_write_file", {"Path": str(new_file), "Content": "x=1\n", **target})
    assert w_res["isError"] is False, w_res
    assert new_file.read_text(encoding="utf-8") == "x=1\n"

    ed_res = router.call_tool("remote_edit_file", {
        "Path": str(source), "Target": "hello", "Replacement": "world", **target,
    })
    assert ed_res["isError"] is False, ed_res
    assert source.read_text(encoding="utf-8") == "world\n"

    g_res = router.call_tool("remote_find_by_name", {
        "Pattern": "*", "SearchDirectory": str(tmp_path), "Extensions": [".py"], **target,
    })
    assert g_res["isError"] is False, g_res
    assert {match["rel_path"] for match in json.loads(g_res["content"][0]["text"])["matches"]} == {"new.py", "test.py"}

    gr_res = router.call_tool("remote_grep_search", {"Query": "world", "SearchPath": str(tmp_path), **target})
    assert gr_res["isError"] is False, gr_res
    assert json.loads(gr_res["content"][0]["text"])["total_matches"] == 1

    ls_res = router.call_tool("remote_list_dir", {"DirectoryPath": str(tmp_path), **target})
    assert ls_res["isError"] is False, ls_res
    assert json.loads(ls_res["content"][0]["text"])["count"] >= 3

    b_res = router.call_tool("remote_run_command", {"CommandLine": "echo hi; exit 1", **target})
    assert b_res["isError"] is False, b_res
    b_body = json.loads(b_res["content"][0]["text"])
    assert b_body["exit_code"] == 1 and b_body["stdout"] == "hi\n" and "TaskId" in b_body

    jl_res = router.call_tool("remote_manage_task", {"Action": "list", **target})
    assert jl_res["isError"] is False, jl_res
    jobs = json.loads(jl_res["content"][0]["text"])
    assert jobs["jobs"] == [] and jobs["targets_probed"] == 1

    # 3. Real Wave-1 command_policy check via remote_bash (blocks destructive command at 0 RTT!)
    d_res = router.call_tool("remote_run_command", {"CommandLine": "reboot", **target})
    assert d_res["isError"] is True
    assert json.loads(d_res["content"][0]["text"])["submission_state"] == "not_sent"

    # 4. Real Wave-1 dispatch_remote_admin(auth_status)
    a_res = router.call_tool("remote_admin", {"action": "auth_status"})
    assert a_res["isError"] is False


# ---------------------------------------------------------------------------
# 4. Dual-Framing Concurrent MCPStdioServer, .inuse Lease, Update Check & CLI
# ---------------------------------------------------------------------------


@pytest.mark.tier0
def test_stdio_server_dual_framing_bom_malformed_and_resources_removed() -> None:
    bom = b"\xef\xbb\xbf"
    cl_init = _encode_cl({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"clientInfo": {"name": "claude-code"}}})
    jsonl_ping = bom + _encode_jsonl({"jsonrpc": "2.0", "id": 2, "method": "ping"})
    bad_json = b"{not-json}\n"
    bad_cl = f"Content-Length: {MAX_FRAME_BYTES + 1}\r\n\r\n".encode("ascii") + b" " * (MAX_FRAME_BYTES + 1)
    res_list = _encode_cl({"jsonrpc": "2.0", "id": 3, "method": "resources/list"})
    bad_id = _encode_jsonl({"jsonrpc": "2.0", "id": True, "method": "ping"})
    final_ping = _encode_jsonl({"jsonrpc": "2.0", "id": 4, "method": "ping"})

    inp = io.BytesIO(cl_init + jsonl_ping + bad_json + bad_cl + res_list + bad_id + final_ping)
    out = io.BytesIO()
    srv = create_server(in_stream=inp, out_stream=out, executor=_EchoKernelExecutor(), enable_update_check=False)
    assert srv.serve() == 0

    raw = out.getvalue()
    # First response echoed with Content-Length
    assert raw.startswith(b"Content-Length: ")
    msgs = _decode_mixed_frames(raw)
    assert len(msgs) == 7
    assert msgs[0]["id"] == 1 and msgs[0]["result"]["capabilities"] == {"tools": {"listChanged": False}}
    assert msgs[1] == {"jsonrpc": "2.0", "id": 2, "result": {}}
    assert msgs[2]["error"]["code"] == -32700
    assert msgs[3]["error"]["code"] == -32700
    assert msgs[4]["id"] == 3 and msgs[4]["error"]["code"] == -32601
    assert msgs[5]["error"]["code"] == -32600
    assert msgs[6] == {"jsonrpc": "2.0", "id": 4, "result": {}}
    # Pools stayed strictly lazy (never instantiated for inline control methods)
    assert not srv._read_pool.initialized
    assert not srv._mut_pool.initialized


@pytest.mark.tier1
def test_stdio_server_concurrency_nonblocking_cancellation_and_inuse_lease(tmp_path: Path) -> None:
    mut_entered = threading.Event()
    mut_release = threading.Event()
    mut_cancelled = threading.Event()
    lease_seen_active = threading.Event()

    def _blocking_handler(op: KernelOp, ctx: RequestContext) -> KernelResult:
        if is_generation_in_use(tmp_path):
            lease_seen_active.set()
        if isinstance(op, RemoteBashOp):
            mut_entered.set()
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if ctx.cancel_token is not None and ctx.cancel_token.is_cancelled:
                    mut_cancelled.set()
                    break
                if mut_release.is_set():
                    break
                time.sleep(0.005)
            return RemoteExecResult(
                op_id=ctx.op_id,
                status="killed" if mut_cancelled.is_set() else "completed",
                exit_code=0,
                job_id="j_block",
                stdout="",
                stderr="",
                truncated=False,
                payload={},
            )
        return KbResult(op_id=ctx.op_id, payload={"fast": True})

    pipe_in = _PipeReader()
    pipe_out = _PipeWriter()
    srv = MCPStdioServer(
        in_stream=pipe_in,  # type: ignore[arg-type]
        out_stream=pipe_out,  # type: ignore[arg-type]
        cli_host="codex",
        executor=_EchoKernelExecutor(_blocking_handler),
        generation_dir=tmp_path,
        data_home=tmp_path / "data",
        enable_update_check=False,
        eof_drain_s=0.1,
    )
    t = threading.Thread(target=srv.serve, daemon=True)
    t.start()

    pipe_in.feed(_encode_jsonl({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}))
    assert len(pipe_out.wait_for_frames(1)) >= 1

    # Start slow mut_pool remote_exec_command
    pipe_in.feed(
        _encode_jsonl(
            {
                "jsonrpc": "2.0",
                "id": 100,
                "method": "tools/call",
                "params": {"name": "remote_exec_command", "arguments": {"cmd": "sleep 60"}},
            }
        )
    )
    assert mut_entered.wait(timeout=3.0), "mut_pool worker did not start"
    assert lease_seen_active.is_set(), ".inuse generation lease must be held while server runs"

    # Concurrently fire 10 read_pool kb_query calls while mut_pool is blocked!
    t0 = time.monotonic()
    for i in range(10):
        pipe_in.feed(
            _encode_jsonl(
                {
                    "jsonrpc": "2.0",
                    "id": 200 + i,
                    "method": "tools/call",
                    "params": {"name": "kb_query", "arguments": {"query": f"q{i}"}},
                }
            )
        )
    frames = pipe_out.wait_for_frames(11, timeout=3.0)
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    read_ids = {m["id"] for m in frames if isinstance(m.get("id"), int) and 200 <= m["id"] < 210}
    assert len(read_ids) == 10, f"Expected 10 fast read responses while mut blocked; got {read_ids}"
    assert elapsed_ms < 2000.0

    # Inline 0-tok mindie_interrupt cancels the blocked mut_pool request immediately!
    pipe_in.feed(
        _encode_jsonl(
            {
                "jsonrpc": "2.0",
                "id": 999,
                "method": "tools/call",
                "params": {"name": "mindie_interrupt", "arguments": {"request_id": 100}},
            }
        )
    )
    assert mut_cancelled.wait(timeout=2.0), "mindie_interrupt did not trigger CancellationToken"
    all_frames = pipe_out.wait_for_frames(13, timeout=3.0)
    by_id = {m["id"]: m for m in all_frames}
    intr_body = json.loads(by_id[999]["result"]["content"][0]["text"])
    assert intr_body == {"interrupted": [100], "count": 1, "failures": []}

    # Test notifications/cancelled on a second blocked request
    mut_entered.clear()
    mut_cancelled.clear()
    pipe_in.feed(
        _encode_jsonl(
            {
                "jsonrpc": "2.0",
                "id": 101,
                "method": "tools/call",
                "params": {"name": "remote_exec_command", "arguments": {"cmd": "sleep 60"}},
            }
        )
    )
    assert mut_entered.wait(timeout=3.0)
    pipe_in.feed(
        _encode_jsonl({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 101}})
    )
    assert mut_cancelled.wait(timeout=2.0), "notifications/cancelled did not trigger CancellationToken"

    pipe_in.close_write()
    t.join(timeout=5.0)
    assert not t.is_alive()
    assert is_generation_in_use(tmp_path) is False, ".inuse lease must release on EOF"


@pytest.mark.tier1
def test_stdio_remote_bash_caps_mutations_and_cancels_process_trees(
    tmp_path: Path, remote_kernel: InProcessKernelExecutor, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MINDIE_MCP_MUT_WORKERS", "16")
    pipe_in, pipe_out = _PipeReader(), _PipeWriter()
    srv = MCPStdioServer(
        in_stream=pipe_in, out_stream=pipe_out, cli_host="dsh", executor=remote_kernel,
        data_home=tmp_path / "data", enable_update_check=False, eof_drain_s=0.0,
    )
    thread = threading.Thread(target=srv.serve, daemon=True)
    thread.start()

    def send(method: str, *, req_id: int | None = None, **params: Any) -> None:
        message = {"jsonrpc": "2.0", "method": method, "params": params}
        if req_id is not None:
            message["id"] = req_id
        pipe_in.feed(_encode_jsonl(message))

    def run_bash(req_id: int, **params: Any) -> None:
        command = f'sleep 30 & printf "%s %s\\n" "$$" "$!" > pids-{req_id}; wait'
        send("tools/call", req_id=req_id, name="remote_bash", **params, arguments={
            "command": command, "yield_ms": 30_000, "confirm": True,
        })

    def cancel(req_id: int) -> None:
        send("notifications/cancelled", requestId=req_id)

    try:
        run_bash(300)
        run_bash(301, _meta={"turn_id": "meta-turn"}, turn_id="fallback-turn")
        run_bash(302, turn_id="fallback-turn")
        run_bash(303)
        markers = {rid: tmp_path / f"pids-{rid}" for rid in range(300, 304)}
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline and not all(marker.exists() for marker in markers.values()):
            time.sleep(0.02)
        processes = {rid: tuple(map(int, marker.read_text().split())) for rid, marker in markers.items()}
        for pids in processes.values():
            assert len(pids) == 2 and all(map(pid_is_alive, pids))

        run_bash(304)
        send("ping", req_id=21)
        send("tools/list", req_id=22)
        send("tools/call", req_id=23, name="remote_read", arguments={"path": "pids-303"})
        by_id = {m["id"]: m["result"] for m in pipe_out.wait_for_frames(4)}
        assert set(by_id) == {304, 21, 22, 23}
        assert json.loads(by_id[304]["content"][0]["text"])["error_code"] == "mcp_pool_saturated"
        assert by_id[21] == {}
        assert len(by_id[22]["tools"]) == 11
        assert "mindie_interrupt" not in {tool["name"] for tool in by_id[22]["tools"]}
        assert by_id[23]["isError"] is False
        assert not (tmp_path / "pids-304").exists()
        assert all(pid_is_alive(pid) for pids in processes.values() for pid in pids)

        cancel(300)
        send("tools/call", req_id=24, name="mindie_interrupt", arguments={"turn_id": "meta-turn"})
        send("tools/call", req_id=25, name="mindie_interrupt", arguments={"turn_id": "fallback-turn"})
        by_id = {m["id"]: m["result"] for m in pipe_out.wait_for_frames(9)}
        for interrupt, interrupted in ((24, 301), (25, 302)):
            body = json.loads(by_id[interrupt]["content"][0]["text"])
            assert body == {"interrupted": [interrupted], "count": 1, "failures": []}
        for rid in (300, 301, 302):
            body = json.loads(by_id[rid]["content"][0]["text"])
            assert body["error_code"] == "rpc_cancelled_in_flight"
            assert body["details"]["cancellation_cleanup"] == {"state": "killed", "drained_clean": True}
            assert not any(map(pid_is_alive, processes[rid]))
        assert 303 not in by_id and all(map(pid_is_alive, processes[303]))
        cancel(303)
        assert {m["id"] for m in pipe_out.wait_for_frames(10)} == set(by_id) | {303}
        assert not any(map(pid_is_alive, processes[303]))
    finally:
        pipe_in.close_write()
        thread.join(timeout=6.0)
        assert not thread.is_alive()


@pytest.mark.tier1
def test_update_check_24h_throttle_and_onetime_restart_notice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MINDIE_CACHE_HOME", raising=False)
    data_home = tmp_path / "data"
    runtime_dir = data_home / "runtime"
    cache_dir = data_home / "cache"
    runtime_dir.mkdir(parents=True)
    cache_dir.mkdir(parents=True)
    # Simulate newer active generation on disk to trigger one-time _notice.
    (runtime_dir / "runtimes" / "slot-py311-9.9.9-abcdef").mkdir(parents=True)
    (runtime_dir / "pointers.json").write_text(
        json.dumps({
            "schema": "mindie-runtime-pointers/1",
            "current": "slot-py311-9.9.9-abcdef", "previous": None,
            "channel_revision": 1, "updated_at": "2026-12-01T00:00:00Z",
        }),
        encoding="utf-8",
    )
    # Pre-seed fresh unified cache/update-state.json (<24h) -> maint_pool must NOT be created!
    now = time.time()
    (cache_dir / "update-state.json").write_text(
        json.dumps(
            {
                "schema": "mindie-update-state/1",
                "last_check_epoch": now,
                "channel_cached_at_epoch": now,
                "consecutive_failures": 0,
                "next_retry_after_epoch": 0.0,
                "available_version": None,
                "available_revision": None,
                "last_error": None,
            }
        ),
        encoding="utf-8",
    )

    inp = io.BytesIO(
        _encode_jsonl({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        + _encode_jsonl({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "kb_query", "arguments": {"query": "a"}}})
        + _encode_jsonl({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "kb_query", "arguments": {"query": "b"}}})
    )
    out = io.BytesIO()
    srv = create_server(
        in_stream=inp,
        out_stream=out,
        executor=_EchoKernelExecutor(),
        data_home=data_home,
        enable_update_check=True,
    )
    assert srv.serve() == 0
    assert not srv._maint_pool.initialized, "Fresh <24h state must not create maint_pool"
    msgs = _decode_mixed_frames(out.getvalue())
    notices = [m["result"].get("_notice") for m in msgs[1:]]
    assert sum(1 for x in notices if x is not None) == 1


@pytest.mark.tier1
def test_cli_entrypoints_startup_error_envelope_and_stdout_isolation(tmp_path: Path) -> None:
    assert run is mcp_main and run_cli is mcp_main

    env = {
        **os.environ,
        "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
        "HOME": str(tmp_path),
        "MINDIE_DATA_HOME": str(tmp_path / "data"),
        "MINDIE_CONFIG_HOME": str(tmp_path / "cfg"),
        "MINDIE_DISABLE_UPDATE_CHECK": "1",
    }

    # 1. --help exits 0 cleanly
    help_proc = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", "-m", "mindie_agent.mcp", "--help"],
        capture_output=True,
        text=True,
        env=env,
        timeout=10,
        check=False,
    )
    assert help_proc.returncode == 0
    assert "--host" in help_proc.stdout and "--surface" in help_proc.stdout

    # 2. Invalid --host emits mindie-startup-error/1 on stderr, 0 B on stdout, exit code 2
    bad_proc = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", "-m", "mindie_agent.mcp", "serve", "--host", "bogus"],
        capture_output=True,
        text=True,
        env=env,
        timeout=10,
        check=False,
    )
    assert bad_proc.returncode == 2
    assert bad_proc.stdout == ""
    err_env = json.loads(bad_proc.stderr.strip())
    assert err_env["schema"] == "mindie-startup-error/1"
    assert err_env["error_code"] == "CONFIG_CORRUPT"
    assert err_env["reportable"] is False

    # 3. Live subprocess stdio + protocol_streams() stdout isolation against stray print()
    req_bytes = _encode_jsonl({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}) + _encode_jsonl(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}
    )
    code = (
        "import sys; from mindie_agent.cli.main import main; "
        "from mindie_agent.core.observability import protocol_streams; "
        "protocol_streams(); print('STRAY NOISE TO STDOUT'); "
        "raise SystemExit(main(['mcp', 'serve', '--host', 'codex', '--surface', 'all']))"
    )
    iso_proc = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", "-c", code],
        input=req_bytes,
        capture_output=True,
        env=env,
        timeout=10,
        check=False,
    )
    assert iso_proc.returncode == 0
    assert b"STRAY NOISE TO STDOUT" not in iso_proc.stdout
    assert b"STRAY NOISE TO STDOUT" in iso_proc.stderr
    frames = _decode_mixed_frames(iso_proc.stdout)
    assert len(frames) == 2
    assert frames[0]["result"]["serverInfo"]["adapterFamily"] == "codex"
    assert len(frames[1]["result"]["tools"]) == 11


@pytest.mark.tier0
def test_schema_validator_speed_and_repair_hints() -> None:
    tools = build_tool_schemas("canonical", "canonical", surface="all", expose_admin=False)
    by_name = {t["name"]: t["inputSchema"] for t in tools}

    # Verify <0.1ms average validation latency over 500 calls
    t0 = time.perf_counter()
    for _ in range(500):
        validate_tool_args({"path": "/a.py", "offset": 1, "limit": 50}, by_name["remote_read"], canonical_op="read")
    per_call_ms = ((time.perf_counter() - t0) * 1000.0) / 500.0
    assert per_call_ms < 0.5  # Generous CI ceiling; typically <0.02ms

    # Split endpoint keys yield target repair hint
    with pytest.raises(AdapterInputError) as exc_ep:
        validate_tool_args({"path": "/a.py", "host": "192.0.2.1"}, by_name["remote_read"], canonical_op="read")
    assert exc_ep.value.input_repair is not None
    assert exc_ep.value.input_repair.expected == "target"

    # Cross-family path key yields family-native key
    with pytest.raises(AdapterInputError) as exc_path:
        validate_tool_args({"file_path": "/a.py"}, by_name["remote_read"], canonical_op="read", family="canonical")
    assert exc_path.value.input_repair is not None
    assert exc_path.value.input_repair.expected == "path"


@pytest.mark.tier1
@pytest.mark.parametrize("broken", ["missing-declaration", "contended-loaded-slot", "corrupt-pointer"])
def test_mcp_managed_generation_lease_failure_has_no_protocol_stdout(tmp_path: Path, broken: str) -> None:
    data_home = tmp_path / "managed"
    runtime = data_home / "runtime"
    loaded = runtime / "runtimes" / "loaded"
    active = runtime / "runtimes" / "active"
    loaded.mkdir(parents=True)
    active.mkdir()
    (runtime / "pointers.json").write_text(
        json.dumps({
            "schema": "mindie-runtime-pointers/1", "current": active.name, "previous": loaded.name,
            "channel_revision": 1, "updated_at": "2026-12-01T00:00:00Z",
        }) if broken != "corrupt-pointer" else "{",
        encoding="utf-8",
    )
    env = {"MINDIE_DATA_HOME": str(data_home), "MINDIE_DISABLE_UPDATE_CHECK": "1"}
    if broken != "corrupt-pointer":
        env["MINDIE_SHIM_ACTIVE_SLOT"] = loaded.name
    if broken == "missing-declaration":
        env["MINDIE_GENERATION_DIR"] = str(runtime / "missing")
    lease = None
    if broken == "contended-loaded-slot":
        lease = try_acquire_generation_retirement_lease(loaded)
        assert lease is not None
    try:
        proc = run_owned(ProcessSpec(
            (sys.executable, "-B", "-m", "mindie_agent", "mcp", "serve"),
            Deadline.from_timeout(10),
            env_overrides=tuple(env.items()),
            stdin_bytes=_encode_jsonl({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
        ))
    finally:
        if lease is not None:
            lease.close()
    assert proc.exit_code == 10 and proc.stdout == b""
    data = json.loads(proc.stderr)
    assert (data["schema"], data["error_code"]) == ("mindie-startup-error/1", "GENERATION_LEASE_UNAVAILABLE")
    assert not (active / ".inuse").exists()


@pytest.mark.tier0
def test_interrupt_hook_preserves_per_request_cancellation_failures() -> None:
    class BrokenToken:
        def cancel(self, reason: str) -> None:
            raise RuntimeError("cancel event unavailable")

    interrupt = _encode_jsonl({
        "jsonrpc": "2.0", "id": 10, "method": "tools/call",
        "params": {"name": "mindie_interrupt", "arguments": {"turn_id": "turn-1"}},
    })
    out = io.BytesIO()
    srv = create_server(
        cli_host="codex", in_stream=io.BytesIO(interrupt), out_stream=out, enable_update_check=False,
    )
    token = new_cancellation_token()
    srv._inflight[20] = (token, "turn-1")
    srv._inflight[21] = (BrokenToken(), "turn-1")
    assert srv.serve() == 0
    [reply] = _decode_mixed_frames(out.getvalue())
    result = reply["result"]
    body = json.loads(result["content"][0]["text"])
    assert result["isError"] is False and token.reason == "mindie_interrupt"
    assert body["interrupted"] == [20] and body["count"] == 1
    [failure] = body["failures"]
    assert (failure["request_id"], failure["error_code"]) == (21, "MCP_CANCEL_TOKEN_FAILED")
    assert "cancel event unavailable" in failure["message"]


@pytest.mark.tier1
@pytest.mark.parametrize("schema, scheduled", [("mindie-update-state/1", False), ("unrecognized/1", True)])
def test_mcp_maintenance_uses_typed_update_state_backoff(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, schema: str, scheduled: bool) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    now = time.time()
    state = cache / "update-state.json"
    state.write_text(json.dumps({
        "schema": schema, "last_check_epoch": now, "channel_cached_at_epoch": now,
        "consecutive_failures": 1, "next_retry_after_epoch": now + 3600,
        "available_version": None, "available_revision": None,
        "last_error": "channel unreachable",
    }), encoding="utf-8")
    monkeypatch.delenv("MINDIE_DISABLE_UPDATE_CHECK", raising=False)
    monkeypatch.setenv("MINDIE_OFFLINE", "1")
    observed = []

    class Output(io.BytesIO):
        def write(self, data: bytes) -> int:
            if b'"id":1' in data:
                observed.append(srv._maint_pool.initialized)
            return super().write(data)

    out = Output()
    srv = create_server(
        cli_host="dsh", surface="workflow", data_home=tmp_path, cache_home=cache, enable_update_check=True,
        in_stream=io.BytesIO(
            _encode_jsonl({
                "jsonrpc": "2.0", "id": 0, "method": "initialize",
                "params": {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}},
            })
            + _encode_jsonl({
                "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": "mindie_workflow", "arguments": {"action": "list"}},
            })
        ),
        out_stream=out,
    )
    assert srv.serve() == 0
    _, reply = _decode_mixed_frames(out.getvalue())
    assert reply["result"]["isError"] is False
    assert observed == [scheduled]
    assert json.loads(state.read_bytes())["schema"] == schema
