# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""E2E integration for eight MCP hosts, dual framing, cancellation, concurrent KB reads, and RPC images."""

from __future__ import annotations

import base64
import concurrent.futures
import contextlib
import json
import os
import shlex
import struct
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml
from mindie_agent.core.api import (
    Deadline,
    SpawnSpec,
    atomic_write_text,
    spawn_owned,
)
from mindie_agent.knowledge.api import UNIT_SCHEMA_VERSION, KbQueryRequest
from mindie_agent.knowledge.query_engine import create_read_engine
from mindie_agent.knowledge.snapshot import build_snapshot, write_snapshot
from mindie_agent.mcp.host_detect import EXPLICIT_HOST_MAP
from mindie_agent.mcp.router import InProcessKernelExecutor
from mindie_agent.mcp.server import MCPStdioServer
from mindie_agent.remote import (
    AuthProfile,
    RpcConnection,
    RpcConnectionPool,
    TargetSpec,
)
from mindie_agent.remote.target import clear_caches, clear_target_resolvers
from tests.conftest import ISOLATED_ENV_KEYS

REPO_ROOT = Path(__file__).resolve().parents[2]
RPC_WORKER_PATH = REPO_ROOT / "mindie_agent" / "remote" / "rpc_worker.py"
HOST_REMOTE_TOOLS = {
    "agy": ("remote_read_file", "Path", "remote_run_command"),
    "cc": ("remote_Read", "file_path", "remote_Bash"),
    "codex": ("remote_read", "path", "remote_exec_command"),
    "dsh": ("remote_read", "path", "remote_bash"),
    "kimi": ("remote_Read", "path", "remote_Bash"),
    "oc": ("remote_read", "path", "remote_bash"),
    "omp": ("remote_read", "path", "remote_bash"),
    "wb": ("remote_Read", "file_path", "remote_Bash"),
    "zcode": ("remote_Read", "file_path", "remote_Bash"),
}

pytestmark = pytest.mark.usefixtures("isolated_mcp_environment")


@pytest.fixture
def isolated_mcp_environment(isolate_host_environment: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    isolated_keys = {*ISOLATED_ENV_KEYS, "MINDIE_DISABLE_FSYNC", "MINDIE_PYTEST_CASE_TIMEOUT"}
    for key in tuple(os.environ):
        normalized = key.upper()
        if normalized.startswith(("MINDIE_", "REMOTE_DEV_", "XDG_")) and normalized not in isolated_keys:
            monkeypatch.delenv(key)


def _make_png(width: int, height: int) -> bytes:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", len(ihdr)) + b"IHDR" + ihdr + b"\x00\x00\x00\x00"


def _seed_local_kb(data_home: Path) -> Path:
    """Create a real local graded KB corpus under <data_home>/kb with built snapshot."""
    kb_root = data_home / "kb"
    local_root = kb_root / "local"
    units = [
        (
            "ascend/aclgraph",
            "unit-aclgraph-guard",
            "L2",
            "sop",
            "ACLGraph Capture Determinism Guard",
            "Keep ASCEND_LAUNCH_BLOCKING=0 during ACLGraph capture on Ascend 910_93.",
            ["aclgraph", "capture", "blocking", "910_93"],
            "## Procedure\n\nDisable ASCEND_LAUNCH_BLOCKING during graph capture to avoid 161001 faults.\n",
        ),
        (
            "ascend/hccl",
            "unit-hccl-timeout",
            "L3",
            "workflow",
            "HCCL Collective Timeout Triage",
            "Diagnose EL0004 collective timeouts and stale /dev/shm/hccl* artifacts.",
            ["hccl", "timeout", "EL0004", "shm"],
            "## Diagnosis\n\nCheck earliest rank failure timestamp and inspect /dev/shm/hccl* ownership.\n",
        ),
        (
            "ascend/hbm",
            "unit-hbm-oom-preflight",
            "L1",
            "axiom",
            "HBM Pre-flight Weight Fit Check",
            "Run 8-byte safetensors header preflight to catch MoE fake-quant HBM OOM.",
            ["hbm", "oom", "safetensors", "moe"],
            "## Overview\n\nInspect safetensors headers before allocating NPU device contexts.\n",
        ),
    ]
    for node_path, uid, tier, category, title, summary, keywords, body in units:
        fm = {
            "schema": UNIT_SCHEMA_VERSION,
            "id": uid,
            "revision": 1,
            "tier": tier,
            "category": category,
            "evidence_strength": "reproduced_empirical",
            "title": title,
            "summary": summary,
            "conditions": {"soc": ["Ascend910_93"]},
            "triggers": {"keywords": keywords, "error_signatures": []},
            "provenance": {
                "source_type": "commit",
                "source_locator": "vllm-ascend@abcdef123456:vllm_ascend/worker.py",
            },
        }
        md = f"---\n{yaml.safe_dump(fm, sort_keys=False, allow_unicode=True).rstrip()}\n---\n\n{body}"
        out = local_root / "nodes" / node_path / f"{uid}.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(out, md)

    snap = build_snapshot(local_root=local_root)
    write_snapshot(snap, kb_root / "snapshots")
    return kb_root


def _encode_cl(msg: dict[str, Any]) -> bytes:
    body = json.dumps(msg, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body


def _encode_jsonl(msg: dict[str, Any]) -> bytes:
    return json.dumps(msg, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"


def _read_exact(stream: Any, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError(f"Unexpected EOF after {len(buf)}/{n} bytes")
        buf.extend(chunk)
    return bytes(buf)


def _read_mcp_frame(stream: Any) -> tuple[str, dict[str, Any]]:
    """Read one Content-Length or NDJSON frame from a binary stream, returning (framing, obj)."""
    while True:
        line = stream.readline()
        if not line:
            raise EOFError("EOF waiting for MCP frame")
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith(b"content-length:"):
            length = int(stripped.split(b":", 1)[1].strip())
            while True:
                hline = stream.readline()
                if not hline:
                    raise EOFError("EOF inside MCP headers")
                if hline in (b"\r\n", b"\n"):
                    break
            body = _read_exact(stream, length)
            return ("content-length", json.loads(body.decode("utf-8")))
        return ("jsonl", json.loads(stripped.decode("utf-8")))


def _assert_aclgraph_query(result: dict[str, Any]) -> None:
    assert result["isError"] is False, result
    body = json.loads(result["content"][0]["text"])
    cards = body["cards"]
    if isinstance(cards, dict):
        cards = cards["items_preview"]
    assert "unit-aclgraph-guard" in {card["unit_id"] for card in cards}, body


def _isolated_subprocess_env(data_home: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["MINDIE_DATA_HOME"] = str(data_home)
    env["MINDIE_DISABLE_UPDATE_CHECK"] = "1"
    env["MINDIE_DISABLE_FSYNC"] = "1"
    return env


@contextlib.contextmanager
def _local_rpc_worker_pool(tmp_path: Path) -> Iterator[tuple[RpcConnectionPool, str, Path, list[str]]]:
    """Launch the POSIX RPC worker over MDRP v2 pipes."""
    from mindie_agent.remote.subreaper_daemon import uds_call

    workspace = tmp_path / "remote_workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    lock_dir = tmp_path / "remote_locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    recorded_ops: list[str] = []

    class _CountingRpcConnection(RpcConnection):
        def call(self, op: str, *args: Any, **kwargs: Any) -> Any:
            recorded_ops.append(op)
            return super().call(op, *args, **kwargs)

    def _connector(
        target: TargetSpec,
        profile: AuthProfile | None,
        auth_hash: str,
        deadline: Deadline,
    ) -> RpcConnection:
        del profile, deadline
        proc = spawn_owned(
            SpawnSpec(
                argv=(sys.executable, "-I", "-B", "-u", str(RPC_WORKER_PATH)),
                env_overrides=(
                    ("MINDIE_REMOTE_LOCK_DIR", str(lock_dir)),
                    ("MINDIE_SUBREAPER_RUN_DIR", str(sr_run)),
                    ("MINDIE_DISABLE_FSYNC", "1"),
                ),
                stdin_pipe=True,
                stdout_pipe=True,
                stderr_pipe=True,
                start_new_session=True,
                kill_tree=True,
            )
        )
        assert proc.stdin is not None and proc.stdout is not None
        return _CountingRpcConnection(
            pool_key=target.pool_key(auth_hash),
            stdin=proc.stdin,
            stdout=proc.stdout,
            stderr=proc.stderr,
            process=proc,
        )

    with tempfile.TemporaryDirectory(prefix="msr-mcp-", dir=None if sys.platform == "win32" else "/tmp") as run_dir:
        sr_run = Path(run_dir)
        clear_caches()
        clear_target_resolvers()
        pool = RpcConnectionPool(connector=_connector)
        target_str = f"tester@127.0.0.1:2222:{workspace}"
        try:
            yield (pool, target_str, workspace, recorded_ops)
        finally:
            clear_caches()
            clear_target_resolvers()
            pool.close_all()
            sock = sr_run / "daemon.sock"
            if sock.exists():
                reply = uds_call(sock, {"op": "shutdown"}, timeout_s=2.0)
                assert reply["shutting_down"] is True, reply


@pytest.mark.tier1
@pytest.mark.parametrize("host_flag", tuple(EXPLICIT_HOST_MAP))
def test_mcp_stdio_subprocess_handshake_all_eight_hosts(tmp_path: Path, host_flag: str) -> None:
    """Run the MCP CLI handshake and query a real KB without client hooks or metadata."""
    expected_family, expected_dialect = EXPLICIT_HOST_MAP[host_flag]
    expected_read_tool, _, expected_exec_tool = HOST_REMOTE_TOOLS[host_flag]
    data_home = tmp_path / f"data_{host_flag}"
    _seed_local_kb(data_home)
    env = _isolated_subprocess_env(data_home)

    proc = spawn_owned(
        SpawnSpec(
            argv=(sys.executable, "-B", "-X", "utf8", "-m", "mindie_agent.mcp", "--host", host_flag),
            env_overrides=tuple(env.items()),
            stdin_pipe=True,
            stdout_pipe=True,
            stderr_pipe=True,
            start_new_session=True,
            kill_tree=True,
        )
    )
    try:
        assert proc.stdin is not None and proc.stdout is not None
        # Zero _meta, zero prior hooks: standard initialize -> tools/list -> ping -> kb_query
        proc.stdin.write(
            _encode_jsonl(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-11-25",
                        "capabilities": {},
                        "clientInfo": {"name": "e2e-harness", "version": "0.2.0"},
                    },
                }
            )
        )
        proc.stdin.write(_encode_jsonl({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}))
        proc.stdin.write(_encode_jsonl({"jsonrpc": "2.0", "id": 3, "method": "ping", "params": {}}))
        proc.stdin.write(
            _encode_jsonl(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "kb_query",
                        "arguments": {
                            "query": "aclgraph capture blocking",
                            "conditions": {"soc": "Ascend910_93"},
                        },
                    },
                }
            )
        )
        proc.stdin.flush()
        proc.stdin.close()

        frames: dict[int, dict[str, Any]] = {}
        for _ in range(4):
            framing, msg = _read_mcp_frame(proc.stdout)
            assert framing == "jsonl"
            frames[int(msg["id"])] = msg

        rc = proc.wait(timeout=10.0)
        assert rc == 0

        assert frames.keys() == {1, 2, 3, 4}
        srv_info = frames[1]["result"]["serverInfo"]
        assert srv_info["hostId"] == host_flag
        assert srv_info["adapterFamily"] == expected_family
        assert srv_info["dialect"] == expected_dialect

        tool_names = [t["name"] for t in frames[2]["result"]["tools"]]
        assert len(tool_names) == 11, f"Expected 11 resident tools for {host_flag}, got {tool_names}"
        assert "kb_query" in tool_names and "kb_explain" in tool_names
        assert expected_read_tool in tool_names and expected_exec_tool in tool_names
        assert "mindie_interrupt" not in tool_names
        assert "remote_admin" not in tool_names

        assert frames[3]["result"] == {}

        _assert_aclgraph_query(frames[4]["result"])
    finally:
        if proc.poll() is None:
            proc.terminate_tree(grace_s=0.5)
        proc.close()


@pytest.mark.tier1
def test_mcp_stdio_subprocess_dual_framing_concurrency(tmp_path: Path) -> None:
    """Interleaved Content-Length and NDJSON concurrent requests preserve exact per-request framing."""
    data_home = tmp_path / "data_dual"
    _seed_local_kb(data_home)
    env = _isolated_subprocess_env(data_home)
    # RC3a DFX enforces default read_soft_cap=4; opt into 8 read workers strictly for this 10-request concurrency test.
    env["MINDIE_MCP_READ_WORKERS"] = "8"

    proc = spawn_owned(
        SpawnSpec(
            argv=(sys.executable, "-B", "-X", "utf8", "-m", "mindie_agent.mcp", "--host", "oc"),
            env_overrides=tuple(env.items()),
            stdin_pipe=True,
            stdout_pipe=True,
            stderr_pipe=True,
            start_new_session=True,
            kill_tree=True,
        )
    )
    try:
        assert proc.stdin is not None and proc.stdout is not None
        expected_framing: dict[int, str] = {1: "content-length"}
        proc.stdin.write(
            _encode_cl(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": "2025-11-25", "capabilities": {}},
                }
            )
        )
        proc.stdin.flush()
        f1, r1 = _read_mcp_frame(proc.stdout)
        assert f1 == "content-length" and r1["id"] == 1

        # Pipeline 10 concurrent mixed-framing requests (5 Content-Length + 5 NDJSON)
        for req_id in range(10, 20):
            use_cl = (req_id % 2) == 0
            expected_framing[req_id] = "content-length" if use_cl else "jsonl"
            if req_id in (10, 11):
                req = {"jsonrpc": "2.0", "id": req_id, "method": "ping", "params": {}}
            else:
                req = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "method": "tools/call",
                    "params": {
                        "name": "kb_query",
                        "arguments": {"query": "hccl timeout EL0004"},
                    },
                }
            proc.stdin.write(_encode_cl(req) if use_cl else _encode_jsonl(req))
        proc.stdin.flush()
        proc.stdin.close()

        seen: dict[int, tuple[str, dict[str, Any]]] = {}
        for _ in range(10):
            framing, msg = _read_mcp_frame(proc.stdout)
            rid = int(msg["id"])
            assert framing == expected_framing[rid], (
                f"Request {rid} sent as {expected_framing[rid]} got reply framed as {framing}"
            )
            seen[rid] = (framing, msg)

        assert set(seen.keys()) == set(range(10, 20))
        for rid in range(12, 20):
            assert seen[rid][1]["result"]["isError"] is False
        assert proc.wait(timeout=10.0) == 0
    finally:
        if proc.poll() is None:
            proc.terminate_tree(grace_s=0.5)
        proc.close()


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform == "win32", reason="local POSIX RPC worker and subreaper")
def test_mcp_read_pool_unblocked_while_mut_pool_busy_and_notifications_cancelled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Saturated mut_pool never blocks read_pool; notifications/cancelled cancels in-flight task."""
    data_home = tmp_path / "data_pools"
    kb_root = _seed_local_kb(data_home)
    kb_engine = create_read_engine(kb_root=kb_root)
    monkeypatch.setenv("MINDIE_MCP_MUT_WORKERS", "2")
    monkeypatch.setenv("MINDIE_MCP_READ_WORKERS", "4")

    with _local_rpc_worker_pool(tmp_path) as (pool, target_str, workspace, _ops):
        c2s_r, c2s_w = os.pipe()
        s2c_r, s2c_w = os.pipe()
        srv_in = os.fdopen(c2s_r, "rb", buffering=0)
        cli_out = os.fdopen(c2s_w, "wb", buffering=0)
        cli_in = os.fdopen(s2c_r, "rb", buffering=0)
        srv_out = os.fdopen(s2c_w, "wb", buffering=0)

        server = MCPStdioServer(
            in_stream=srv_in,
            out_stream=srv_out,
            cli_host="oc",
            executor=InProcessKernelExecutor(kb_engine=kb_engine, rpc_pool=pool),
            data_home=data_home,
            enable_update_check=False,
            eof_drain_s=0.5,
        )
        srv_thread = threading.Thread(target=server.serve, daemon=True)
        srv_thread.start()

        try:
            cli_out.write(
                _encode_jsonl(
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {"protocolVersion": "2025-11-25", "capabilities": {}},
                    }
                )
            )
            _, init_resp = _read_mcp_frame(cli_in)
            assert init_resp["id"] == 1

            # Saturate all 2 mut_pool workers with slow remote_bash calls (IDs 100, 101)
            for mid in (100, 101):
                marker = workspace / f"started-{mid}"
                command = shlex.join((
                    sys.executable, "-I", "-c",
                    f"from pathlib import Path; import time; Path({str(marker)!r}).touch(); time.sleep(30)",
                ))
                cli_out.write(
                    _encode_jsonl(
                        {
                            "jsonrpc": "2.0",
                            "id": mid,
                            "method": "tools/call",
                            "params": {
                                "name": "remote_bash",
                                "arguments": {"target": target_str, "command": command, "yield_ms": 20000},
                            },
                        }
                    )
                )
                deadline = time.monotonic() + 6.0
                while not marker.is_file() and time.monotonic() < deadline:
                    time.sleep(0.02)
                assert marker.is_file(), f"Remote workload {mid} must be running"

            # While mut_pool is 100% saturated, fire 4 concurrent kb_query calls on read_pool!
            t_read_start = time.monotonic()
            for rid in (200, 201, 202, 203):
                cli_out.write(
                    _encode_jsonl(
                        {
                            "jsonrpc": "2.0",
                            "id": rid,
                            "method": "tools/call",
                            "params": {
                                "name": "kb_query",
                                "arguments": {"query": "hbm safetensors"},
                            },
                        }
                    )
                )

            read_replies: dict[int, dict[str, Any]] = {}
            for _ in range(4):
                _, msg = _read_mcp_frame(cli_in)
                assert int(msg["id"]) in (200, 201, 202, 203), (
                    f"Expected read_pool reply while mut_pool busy, got {msg}"
                )
                assert msg["result"]["isError"] is False
                payload = json.loads(msg["result"]["content"][0]["text"])
                raw_c = payload["cards"]
                cards_list = (raw_c.get("items_preview") or raw_c.get("items") or []) if isinstance(raw_c, dict) else raw_c
                assert "unit-hbm-oom-preflight" in {card["unit_id"] for card in cards_list}
                read_replies[int(msg["id"])] = msg
            read_elapsed = time.monotonic() - t_read_start
            assert read_elapsed < 5.0, f"read_pool blocked by busy mut_pool ({read_elapsed:.2f}s)"
            assert len(read_replies) == 4

            # Cancel in-flight request 100 via standard MCP notifications/cancelled
            t_cancel = time.monotonic()
            cli_out.write(
                _encode_jsonl(
                    {
                        "jsonrpc": "2.0",
                        "method": "notifications/cancelled",
                        "params": {"requestId": 100, "reason": "user_abort"},
                    }
                )
            )
            _, cancel_reply = _read_mcp_frame(cli_in)
            assert cancel_reply["id"] == 100
            assert (time.monotonic() - t_cancel) < 1.0
            assert cancel_reply["result"]["isError"] is True
            err_body = json.loads(cancel_reply["result"]["content"][0]["text"])
            assert err_body["error_code"] == "rpc_cancelled_in_flight"
            assert err_body["submission_state"] == "uncertain"

            # Cancel remaining in-flight request 101 via inline 0-tok mindie_interrupt
            cli_out.write(
                _encode_jsonl(
                    {
                        "jsonrpc": "2.0",
                        "id": 300,
                        "method": "tools/call",
                        "params": {"name": "mindie_interrupt", "arguments": {"request_id": 101}},
                    }
                )
            )
            remaining: dict[int, dict[str, Any]] = {}
            for _ in range(2):
                _, msg = _read_mcp_frame(cli_in)
                remaining[int(msg["id"])] = msg
            int_body = json.loads(remaining[300]["result"]["content"][0]["text"])
            assert int_body["interrupted"] == [101]
            assert remaining[101]["result"]["isError"] is True
            interrupted_body = json.loads(remaining[101]["result"]["content"][0]["text"])
            assert interrupted_body["error_code"] == "rpc_cancelled_in_flight"
        finally:
            with contextlib.suppress(OSError):
                cli_out.close()
            srv_thread.join(timeout=5.0)
            for fh in (srv_in, cli_in, srv_out):
                with contextlib.suppress(OSError):
                    fh.close()
            assert not srv_thread.is_alive()


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform == "win32", reason="rpc_worker local POSIX subreaper exec test")
def test_mcp_notifications_cancelled_aborts_live_rpc_worker_inflight_call(tmp_path: Path) -> None:
    """notifications/cancelled must abort an in-flight call on a real rpc_worker.py in <2s."""
    data_home = tmp_path / "data_cancel_rpc"
    kb_root = _seed_local_kb(data_home)
    kb_engine = create_read_engine(kb_root=kb_root)

    with _local_rpc_worker_pool(tmp_path) as (pool, target_str, _workspace, _ops):
        c2s_r, c2s_w = os.pipe()
        s2c_r, s2c_w = os.pipe()
        srv_in = os.fdopen(c2s_r, "rb", buffering=0)
        cli_out = os.fdopen(c2s_w, "wb", buffering=0)
        cli_in = os.fdopen(s2c_r, "rb", buffering=0)
        srv_out = os.fdopen(s2c_w, "wb", buffering=0)

        server = MCPStdioServer(
            in_stream=srv_in,
            out_stream=srv_out,
            cli_host="oc",
            executor=InProcessKernelExecutor(kb_engine=kb_engine, rpc_pool=pool),
            data_home=data_home,
            enable_update_check=False,
            eof_drain_s=0.5,
        )
        srv_thread = threading.Thread(target=server.serve, daemon=True)
        srv_thread.start()
        try:
            cli_out.write(
                _encode_jsonl(
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {"protocolVersion": "2025-11-25", "capabilities": {}},
                    }
                )
            )
            _, init_resp = _read_mcp_frame(cli_in)
            assert init_resp["id"] == 1

            # Dispatch a real 8-second remote_bash over real rpc_worker.py + subreaper_daemon
            cli_out.write(
                _encode_jsonl(
                    {
                        "jsonrpc": "2.0",
                        "id": 50,
                        "method": "tools/call",
                        "params": {
                            "name": "remote_bash",
                            "arguments": {
                                "target": target_str,
                                "command": f"{sys.executable} -I -c 'import time; time.sleep(8)'",
                                "yield_ms": 8000,
                            },
                        },
                    }
                )
            )
            time.sleep(0.35)
            t_cancel = time.monotonic()
            cli_out.write(
                _encode_jsonl(
                    {
                        "jsonrpc": "2.0",
                        "method": "notifications/cancelled",
                        "params": {"requestId": 50, "reason": "e2e_cancel_live_rpc"},
                    }
                )
            )
            _, resp = _read_mcp_frame(cli_in)
            cancel_elapsed = time.monotonic() - t_cancel
            assert resp["id"] == 50
            assert cancel_elapsed < 2.5, (
                f"In-flight live rpc_worker call ignored notifications/cancelled ({cancel_elapsed:.2f}s)"
            )
            assert resp["result"]["isError"] is True
        finally:
            with contextlib.suppress(OSError):
                cli_out.close()
            srv_thread.join(timeout=6.0)
            for fh in (srv_in, cli_in, srv_out):
                with contextlib.suppress(OSError):
                    fh.close()


@pytest.mark.tier1
def test_kb_query_16_threads_concurrent_zero_write_locks(tmp_path: Path) -> None:
    """16-thread concurrent kb_query performs strictly zero disk writes and takes 0 write locks."""
    data_home = tmp_path / "data_16t"
    kb_root = _seed_local_kb(data_home)

    before_tree = sorted(
        (p.relative_to(kb_root).as_posix(), p.stat().st_size, p.stat().st_mtime_ns)
        for p in kb_root.rglob("*")
        if p.is_file()
    )
    engine = create_read_engine(kb_root=kb_root)
    queries = (
        ("aclgraph capture blocking", "unit-aclgraph-guard"),
        ("hccl timeout EL0004", "unit-hccl-timeout"),
        ("hbm safetensors moe", "unit-hbm-oom-preflight"),
    )

    def _worker(tid: int) -> list[str]:
        hits: list[str] = []
        for idx in range(10):
            q_text, expected_uid = queries[(tid + idx) % len(queries)]
            resp = engine.kb_query(
                KbQueryRequest(
                    query=q_text,
                    conditions={"soc": "Ascend910_93"},
                )
            )
            ids = [c.unit_id for c in resp.cards]
            assert expected_uid in ids, f"Thread {tid} missed {expected_uid} in {ids}"
            hits.append(ids[0])
        return hits

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        futs = [pool.submit(_worker, tid) for tid in range(16)]
        results = [f.result(timeout=30.0) for f in futs]

    assert len(results) == 16 and all(len(r) == 10 for r in results)

    after_tree = sorted(
        (p.relative_to(kb_root).as_posix(), p.stat().st_size, p.stat().st_mtime_ns)
        for p in kb_root.rglob("*")
        if p.is_file()
    )
    assert after_tree == before_tree, "kb_query mutated files or created locks under kb_root!"
    assert not list(kb_root.rglob("*.sqlite*"))
    assert not list(kb_root.rglob("*.lock"))


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform == "win32", reason="local rpc_worker requires POSIX fcntl")
@pytest.mark.parametrize("host_flag", tuple(EXPLICIT_HOST_MAP))
def test_mcp_remote_read_png_returns_1rtt_image_content_block(tmp_path: Path, host_flag: str) -> None:
    """Real MCPStdioServer -> InProcessKernelExecutor -> real rpc_worker.py reads PNG in 1 RTT."""
    data_home = tmp_path / "data_png"
    kb_root = _seed_local_kb(data_home)
    kb_engine = create_read_engine(kb_root=kb_root)
    read_tool, path_key, _ = HOST_REMOTE_TOOLS[host_flag]

    with _local_rpc_worker_pool(tmp_path) as (pool, target_str, workspace, recorded_ops):
        png_bytes = _make_png(128, 64)
        png_file = workspace / "roofline.png"
        png_file.write_bytes(png_bytes)

        c2s_r, c2s_w = os.pipe()
        s2c_r, s2c_w = os.pipe()
        srv_in = os.fdopen(c2s_r, "rb", buffering=0)
        cli_out = os.fdopen(c2s_w, "wb", buffering=0)
        cli_in = os.fdopen(s2c_r, "rb", buffering=0)
        srv_out = os.fdopen(s2c_w, "wb", buffering=0)

        server = MCPStdioServer(
            in_stream=srv_in,
            out_stream=srv_out,
            cli_host=host_flag,
            executor=InProcessKernelExecutor(kb_engine=kb_engine, rpc_pool=pool),
            data_home=data_home,
            enable_update_check=False,
            eof_drain_s=0.5,
        )
        srv_thread = threading.Thread(target=server.serve, daemon=True)
        srv_thread.start()
        try:
            cli_out.write(
                _encode_cl(
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {"protocolVersion": "2025-11-25", "capabilities": {}},
                    }
                )
            )
            _, r1 = _read_mcp_frame(cli_in)
            assert r1["id"] == 1

            cli_out.write(
                _encode_cl(
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {
                            "name": read_tool,
                            "arguments": {"target": target_str, path_key: "roofline.png"},
                        },
                    }
                )
            )
            framing, r2 = _read_mcp_frame(cli_in)
            assert framing == "content-length" and r2["id"] == 2
            result = r2["result"]
            assert result["isError"] is False

            # Strictly 1 RPC RTT (RPC_BIN split frame, zero extra round-trips)
            assert recorded_ops == ["read"], f"Expected strictly 1-RTT read, got ops={recorded_ops}"

            content = result["content"]
            assert len(content) == 2
            img_block = content[0]
            assert img_block["type"] == "image"
            assert img_block["mimeType"] == "image/png"
            assert base64.b64decode(img_block["data"]) == png_bytes

            meta_block = json.loads(content[1]["text"])
            assert meta_block["kind"] == "image"
            assert meta_block["transport"] == "rpc_bin"
            assert meta_block["width"] == 128
            assert meta_block["height"] == 64
        finally:
            with contextlib.suppress(OSError):
                cli_out.close()
            srv_thread.join(timeout=5.0)
            for fh in (srv_in, cli_in, srv_out):
                with contextlib.suppress(OSError):
                    fh.close()
            assert not srv_thread.is_alive()
