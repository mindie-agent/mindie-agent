# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier-1 integration & unit tests for Sub-Wave 1.2 remote ops, rpc_worker, patch, search, media, and CLI."""

from __future__ import annotations

import ast
import base64
import concurrent.futures
import contextlib
import hashlib
import io
import json
import os
import posixpath
import re
import shlex
import shutil
import stat
import struct
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.coord.host_queue_client import load_host_queue_payload
from mindie_agent.core.api import (
    Deadline,
    ExitCode,
    OutcomeState,
    SpawnSpec,
    SubmissionState,
    spawn_owned,
)
from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.remote import (
    AuthProfile,
    EditHunk,
    GrepOutputMode,
    ImageRegion,
    JobAction,
    JobLifecycleState,
    RemoteApplyPatchRequest,
    RemoteBashRequest,
    RemoteEditRequest,
    RemoteError,
    RemoteGlobRequest,
    RemoteGrepRequest,
    RemoteJobRequest,
    RemoteJobState,
    RemoteLsRequest,
    RemoteReadRequest,
    RemoteWriteRequest,
    RpcConnection,
    RpcConnectionPool,
    SubreaperExitHook,
    SubreaperStartSpec,
    TargetSpec,
    WriteMode,
    apply_patch_local,
    build_head_tail_preview,
    cli_run,
    dispatch_remote_admin,
    endpoint_key_for_target,
    fold_repeated_lines,
    go_gated_job,
    inspect_image_bytes,
    parse_patch,
    prepare_gated_job,
    remote_apply_patch,
    remote_bash,
    remote_edit,
    remote_glob,
    remote_grep,
    remote_job,
    remote_ls,
    remote_probe,
    remote_read,
    remote_read_bytes,
    remote_write,
    render_image,
    sniff_image_magic,
    stop_remote_job,
)
from mindie_agent.remote import rpc_worker as rw_mod
from mindie_agent.remote.artifact_stream import ArtifactStream
from mindie_agent.remote.cli import run as run_remote_cli
from mindie_agent.remote.ops_files import ensure_rpc_pool
from mindie_agent.remote.ops_search import DEFAULT_SENSITIVE_PATTERNS, is_sensitive_rel_path
from mindie_agent.remote.target import (
    clear_caches,
    clear_target_resolvers,
    resolve_target,
    upsert_job_state,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RPC_WORKER_PATH = REPO_ROOT / "mindie_agent" / "remote" / "rpc_worker.py"
SUBREAPER_PATH = REPO_ROOT / "mindie_agent" / "remote" / "subreaper_daemon.py"


# ---------------------------------------------------------------------------
# Helpers: synthetic valid image builders (zero external dependencies)
# ---------------------------------------------------------------------------
def _make_png(width: int, height: int) -> bytes:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", len(ihdr)) + b"IHDR" + ihdr + b"\x00\x00\x00\x00"


def _make_jpeg(width: int, height: int) -> bytes:
    # SOI + SOF0 segment + EOI
    sof0_body = struct.pack(">BHHB", 8, height, width, 3) + b"\x01\x11\x00\x02\x11\x01\x03\x11\x01"
    sof0 = b"\xff\xc0" + struct.pack(">H", len(sof0_body) + 2) + sof0_body
    return b"\xff\xd8" + sof0 + b"\xff\xd9"


def _make_gif(width: int, height: int) -> bytes:
    return b"GIF89a" + struct.pack("<HH", width, height) + b"\x00\x00\x00;"


def _make_bmp(width: int, height: int) -> bytes:
    header = b"BM" + struct.pack("<IHHI", 54, 0, 0, 54)
    dib = struct.pack("<IiiHHIIIIII", 40, width, height, 1, 24, 0, 0, 0, 0, 0, 0)
    return header + dib


def _make_webp_vp8x(width: int, height: int) -> bytes:
    w_m1 = (width - 1).to_bytes(3, "little")
    h_m1 = (height - 1).to_bytes(3, "little")
    vp8x = b"VP8X" + struct.pack("<I", 10) + b"\x00\x00\x00\x00" + w_m1 + h_m1
    return b"RIFF" + struct.pack("<I", 4 + len(vp8x)) + b"WEBP" + vp8x


def _make_webp_vp8l(width: int, height: int) -> bytes:
    bits = ((width - 1) & 0x3FFF) | (((height - 1) & 0x3FFF) << 14)
    vp8l = b"VP8L" + struct.pack("<I", 5) + b"\x2f" + struct.pack("<I", bits)
    return b"RIFF" + struct.pack("<I", 4 + len(vp8l)) + b"WEBP" + vp8l


# ---------------------------------------------------------------------------
# Fixtures: zero host pollution + REAL local piped `rpc_worker.py`
# ---------------------------------------------------------------------------
@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    state = tmp_path / "state"
    locks = tmp_path / "locks"
    # Keep AF_UNIX socket directory strictly under macOS 104-byte sun_path limit
    sr_run = Path(tempfile.mkdtemp(prefix="msr-", dir=None if sys.platform == "win32" else "/tmp"))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(home / ".local" / "share"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(home / ".cache"))
    monkeypatch.setenv("MINDIE_CONFIG_HOME", str(home / ".mindie"))
    monkeypatch.setenv("MINDIE_DATA_HOME", str(state))
    monkeypatch.setenv("REMOTE_DEV_STATE_DIR", str(state / "remote-dev"))
    monkeypatch.setenv("MINDIE_REMOTE_LOCK_DIR", str(locks))
    monkeypatch.setenv("MINDIE_SUBREAPER_RUN_DIR", str(sr_run))
    monkeypatch.setenv("MINDIE_DISABLE_FSYNC", "1")
    clear_caches()
    clear_target_resolvers()
    try:
        yield tmp_path
    finally:
        clear_caches()
        clear_target_resolvers()
        sock = sr_run / "daemon.sock"
        if sock.exists():
            from mindie_agent.remote.subreaper_daemon import uds_call

            with contextlib.suppress(Exception):
                uds_call(sock, {"op": "shutdown"}, timeout_s=2.0)
        shutil.rmtree(sr_run, ignore_errors=True)


@pytest.fixture()
def loopback_ssh(isolated_env: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Execute the SSH remote command locally through a real POSIX shell."""
    if os.name != "posix":
        pytest.skip("POSIX SSH command fixture")
    from mindie_agent.remote.ssh_pool import get_rpc_pool

    ssh = isolated_env / "ssh"
    ssh.write_text('#!/bin/sh\nfor arg do command=$arg; done\nexec /bin/sh -c "$command"\n', encoding="utf-8")
    ssh.chmod(0o755)
    monkeypatch.setenv("PATH", str(isolated_env), prepend=os.pathsep)
    monkeypatch.setenv("SUBREAPER_JOBS_DIR", str(isolated_env / "jobs"))
    try:
        yield ssh
    finally:
        get_rpc_pool().close_all()


@pytest.fixture()
def local_worker_pool(isolated_env: Path) -> Iterator[tuple[RpcConnectionPool, str, Path]]:
    """Launch a REAL `python3 -I -u rpc_worker.py` process connected over MDRP v2 pipes."""
    workspace = isolated_env / "remote_root"
    workspace.mkdir(parents=True, exist_ok=True)
    lock_dir = isolated_env / "locks"
    sr_run = Path(os.environ["MINDIE_SUBREAPER_RUN_DIR"])

    def _spawn_local_worker(
        target: TargetSpec,
        profile: AuthProfile | None,
        auth_hash: str,
        deadline: Deadline,
    ) -> RpcConnection:
        del profile, deadline
        proc = spawn_owned(
            SpawnSpec(
                argv=(sys.executable, "-I", "-u", str(RPC_WORKER_PATH)),
                env_overrides=(
                    ("MINDIE_REMOTE_LOCK_DIR", str(lock_dir)),
                    ("MINDIE_SUBREAPER_RUN_DIR", str(sr_run)),
                    ("MINDIE_DISABLE_FSYNC", "1"),
                    ("HOME", str(isolated_env / "home")),
                ),
                stdin_pipe=True,
                stdout_pipe=True,
                stderr_pipe=True,
                start_new_session=True,
                kill_tree=True,
            )
        )
        assert proc.stdin is not None and proc.stdout is not None
        return RpcConnection(
            pool_key=target.pool_key(auth_hash),
            stdin=proc.stdin,
            stdout=proc.stdout,
            stderr=proc.stderr,
            process=proc,
        )

    pool = RpcConnectionPool(connector=_spawn_local_worker)
    target_str = f"tester@127.0.0.1:2222:{workspace}"
    try:
        yield (pool, target_str, workspace)
    finally:
        # Shut down any lazy-started subreaper_daemon cleanly so no background test process lingers
        sock = sr_run / "daemon.sock"
        if sock.exists():
            from mindie_agent.remote.subreaper_daemon import uds_call

            with contextlib.suppress(Exception):
                uds_call(sock, {"op": "shutdown"}, timeout_s=2.0)
        pool.close_all()


# ---------------------------------------------------------------------------
# 1. Standalone payload invariant + Dual-lane concurrency + CTRL_CANCEL + LRU
# ---------------------------------------------------------------------------
@pytest.mark.tier0
def test_rpc_worker_zero_mindie_imports() -> None:
    tree = ast.parse(RPC_WORKER_PATH.read_text(encoding="utf-8"), filename=str(RPC_WORKER_PATH))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("mindie_agent"), f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("mindie_agent"), f"Forbidden import: {node.module}"


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform != "linux", reason="Linux PR_SET_PDEATHSIG follows the spawning thread")
@pytest.mark.parametrize("use_ssh", [False, True], ids=["worker", "ssh"])
def test_rpc_pool_outlives_first_request_thread(
    local_worker_pool: tuple[RpcConnectionPool, str, Path], loopback_ssh: Path, use_ssh: bool,
) -> None:
    injected, target, workspace = local_worker_pool
    pool = ensure_rpc_pool() if use_ssh else injected
    spec = resolve_target(target)
    deadline = Deadline.from_timeout(10.0)

    def request() -> RpcConnection:
        conn = pool.acquire(spec, deadline=deadline)
        result = conn.call("stat", {"path": str(workspace)}, deadline=deadline)
        assert result.ok and result.result["is_dir"] and result.req_id == 1
        return conn

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as callers:
        first = callers.submit(request).result(timeout=deadline.remaining_s())

    # Joining the caller must leave the original worker available for request 2.
    assert first._process is not None
    with pytest.raises(TimeoutError):
        first._process.wait(timeout=0.15)
    second = pool.acquire(spec, deadline=deadline)
    assert second is first
    result = second.call("stat", {"path": str(workspace)}, deadline=deadline)
    assert result.ok and result.result["is_dir"] and result.req_id == 2

    pool.close_all()
    assert not first.is_alive and first.exit_code() is not None
    assert pool.pool_size() == 0
    assert request() is not first


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform != "linux", reason="Linux pooled child ownership")
@pytest.mark.parametrize("interrupt", ["deadline", "close", "queued"])
def test_rpc_pool_releases_late_worker_and_reuses_slot(
    local_worker_pool: tuple[RpcConnectionPool, str, Path], interrupt: str,
) -> None:
    from mindie_agent.remote.ssh_pool import read_only, repair_allowed

    injected, target, workspace = local_worker_pool
    spec = resolve_target(target)
    started, release = threading.Event(), threading.Event()
    workers: list[RpcConnection] = []
    contexts: list[bool] = []

    def connect(t: TargetSpec, p: AuthProfile | None, key: str, deadline: Deadline) -> RpcConnection:
        assert injected._connector is not None
        contexts.append(repair_allowed())
        conn = injected._connector(t, p, key, deadline)
        workers.append(conn)
        if len(workers) == 1:
            started.set()
            assert release.wait(timeout=8.0)
        return conn

    pool = RpcConnectionPool(max_slots=1, connector=connect)

    def acquire_read_only(timeout: float) -> RpcConnection:
        with read_only():
            return pool.acquire(spec, deadline=Deadline.from_timeout(timeout))

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as callers:
        pending = callers.submit(acquire_read_only, 10.0 if interrupt == "close" else 1.5)
        try:
            assert started.wait(timeout=4.0)
            if interrupt != "close":
                assert isinstance(pending.exception(timeout=3.0), TimeoutError)
            if interrupt == "queued":
                # The expired caller released its slot but its connector still owns the only thread.
                pending = callers.submit(acquire_read_only, 10.0)
                budget = Deadline.from_timeout(2.0)
                with pool._cond:
                    while not pool._connecting_slots:
                        assert not budget.is_expired()
                        pool._cond.wait(timeout=0.01)
            if interrupt != "deadline":
                callers.submit(pool.close_all).result(timeout=2.0)
                # The new pool can acquire its only slot before the old connector returns.
                current = pool.acquire(spec, deadline=Deadline.from_timeout(3.0))
                if interrupt == "close":
                    release.set()
                with pytest.raises(RemoteError) as failure:
                    pending.result(timeout=2.0)
                assert failure.value.code == "rpc_pool_closed"
                assert failure.value.submission_state is SubmissionState.NOT_SENT
                release.set()
            else:
                release.set()
                current = pool.acquire(spec, deadline=Deadline.from_timeout(3.0))
            assert workers[0]._process is not None
            workers[0]._process.wait(timeout=2.0)
            assert contexts == [False, True]
            assert workers[0].exit_code() is not None
            assert workers[1] is current and pool.pool_size() == 1
            assert current.call("stat", {"path": str(workspace)}, deadline=Deadline.from_timeout(2.0)).ok
        finally:
            release.set()
            pool.close_all()


@pytest.mark.tier1
def test_rpc_worker_dual_lane_control_never_starved_and_cancel_fast(
    local_worker_pool: tuple[RpcConnectionPool, str, Path],
) -> None:
    pool, target_str, workspace = local_worker_pool
    spec = TargetSpec(host="127.0.0.1", port=2222, user="tester", cwd=str(workspace))

    # Warm connection & verify ready metadata
    conn = pool.acquire(spec, deadline=Deadline.from_timeout(10.0))
    assert conn.ready_info is not None
    assert conn.ready_info["protocol"] == 2

    # Launch a slow work-lane python call and cancel via control lane (CTRL_CANCEL)
    slow_code = "import time; time.sleep(30); print('should-not-finish')"
    started = time.monotonic()

    def _run_slow() -> Any:
        return conn.call_python(slow_code, deadline=Deadline.from_timeout(10.0))

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        fut = ex.submit(_run_slow)
        time.sleep(0.15)
        # Find active req_id and send CTRL_CANCEL directly over control lane
        with conn._state_lock:
            active_ids = list(conn._pending.keys())
        assert active_ids
        cancel_t0 = time.monotonic()
        conn.send_cancel(active_ids[0])
        resp = fut.result(timeout=3.0)
        cancel_elapsed = time.monotonic() - cancel_t0
        assert cancel_elapsed < 1.5
        assert resp.ok is True
        assert resp.result.get("cancelled") is True
    assert (time.monotonic() - started) < 4.0

    # Verify LRU-32 source deduplication: 2nd call reuses cached code_key without resending source
    echo_src = "import json; print(json.dumps({'val': ARGS.get('x', 0) + 1}))"
    r1 = conn.call_python(echo_src, args={"x": 41}, deadline=Deadline.from_timeout(5.0))
    assert r1.ok and json.loads(r1.result["stdout"]) == {"val": 42}
    r2 = conn.call_python(echo_src, args={"x": 99}, deadline=Deadline.from_timeout(5.0))
    assert r2.ok and json.loads(r2.result["stdout"]) == {"val": 100}

    # Unknown code_key returns ERR_UNKNOWN_CODE_KEY with NOT_SENT
    r_miss = conn.call("python", {"code_key": "0" * 64, "args": {}}, deadline=Deadline.from_timeout(5.0))
    assert not r_miss.ok
    assert r_miss.error_code == "ERR_UNKNOWN_CODE_KEY"
    assert r_miss.submission_state is SubmissionState.NOT_SENT

    # Saturate all 8 work-lane threads and prove control-lane CTRL_CANCEL responds <500ms
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [
            ex.submit(
                conn.call_python,
                "import time; time.sleep(20)",
                deadline=Deadline.from_timeout(10.0),
            )
            for _ in range(8)
        ]
        time.sleep(0.25)
        with conn._state_lock:
            pending_ids = list(conn._pending.keys())
        assert len(pending_ids) == 8
        t_cancel = time.monotonic()
        for rid in pending_ids:
            conn.send_cancel(rid)
        results = [f.result(timeout=4.0) for f in futs]
        assert (time.monotonic() - t_cancel) < 2.0
        assert all(r.ok and r.result.get("cancelled") is True for r in results)
    _ = target_str


# ---------------------------------------------------------------------------
# 2. 64-Bucket Sorted Locking Without Unlink (Deadlock-Free Stress Test)
# ---------------------------------------------------------------------------
@pytest.mark.tier1
def test_64_bucket_sorted_locks_deadlock_free_and_never_unlinked(isolated_env: Path) -> None:
    lock_dir = isolated_env / "bucket_locks"
    mgr = rw_mod.BucketLockManager(lock_dir=lock_dir)
    work = isolated_env / "files"
    work.mkdir()
    paths = [str(work / f"f{i}.txt") for i in range(12)]
    buckets = [rw_mod.bucket_index_for_path(p)[0] for p in paths]
    assert all(0 <= b < 64 for b in buckets)

    errors: list[Exception] = []

    def _worker(order: list[str]) -> None:
        try:
            for _ in range(15):
                with mgr.lock_paths(order, timeout_s=5.0) as locked:
                    assert list(locked) == sorted(locked)
                    time.sleep(0.001)
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_worker, args=(paths,))
    t2 = threading.Thread(target=_worker, args=(list(reversed(paths)),))
    t1.start()
    t2.start()
    t1.join(timeout=15.0)
    t2.join(timeout=15.0)
    assert not t1.is_alive() and not t2.is_alive()
    assert not errors

    # Verify bucket files were created and NEVER unlinked after release
    for b in set(buckets):
        bfile = lock_dir / f"bucket-{b:02d}.lock"
        assert bfile.is_file(), f"Bucket lock file must never be unlinked: {bfile}"


# ---------------------------------------------------------------------------
# 3. ops_files: 4 MiB Tier Boundary, Single-Pass Hash, Tail Seek, Read-Before-Write, Edit, Receipt Honesty
# ---------------------------------------------------------------------------
@pytest.mark.tier1
def test_ops_files_4mib_tier_boundary_tail_seek_and_read_before_write(
    local_worker_pool: tuple[RpcConnectionPool, str, Path],
    isolated_env: Path,
) -> None:
    pool, target_str, workspace = local_worker_pool
    state_dir = isolated_env / "state" / "remote-dev"

    # Tier A (<= 4 MiB): single-pass SHA-256 + read ledger + inline read-before-write
    small = workspace / "small.txt"
    small.write_text("line1\nline2\nline3\n", encoding="utf-8")
    expected_sha = hashlib.sha256(b"line1\nline2\nline3\n").hexdigest()

    # Refused before prior read when require_prior_read=True
    w_denied = remote_write(
        RemoteWriteRequest(
            path=str(small),
            content="hijack\n",
            target=target_str,
            require_prior_read=True,
        ),
        pool=pool,
        state_dir=state_dir,
    )
    assert w_denied.is_error
    assert w_denied.error_code == "prior_read_required"
    assert w_denied.submission is SubmissionState.NOT_SENT

    # Read populates local read_ledger with SHA-256
    r_small = remote_read(RemoteReadRequest(path=str(small), target=target_str), pool=pool, state_dir=state_dir)
    assert not r_small.is_error
    assert r_small.payload is not None
    assert r_small.payload["tier"] == "inline_hash"
    assert r_small.payload["sha256"] == expected_sha
    assert r_small.payload["content"] == "line1\nline2\nline3\n"

    # Now write with require_prior_read=True succeeds in 1 RTT
    w_ok = remote_write(
        RemoteWriteRequest(
            path=str(small),
            content="line1\nline2-updated\nline3\n",
            target=target_str,
            require_prior_read=True,
        ),
        pool=pool,
        state_dir=state_dir,
    )
    assert not w_ok.is_error
    assert w_ok.payload is not None
    assert "-line2" in (w_ok.payload.get("unified_diff") or "")

    # External disk tamper triggers inline concurrent_modification_conflict
    small.write_text("external-edit\n", encoding="utf-8")
    w_conflict = remote_write(
        RemoteWriteRequest(
            path=str(small),
            content="stale-overwrite\n",
            target=target_str,
            require_prior_read=True,
        ),
        pool=pool,
        state_dir=state_dir,
    )
    assert w_conflict.is_error
    assert w_conflict.error_code == "concurrent_modification_conflict"

    # WriteMode.CREATE_ONLY rejects existing file; WriteMode.APPEND streams without full overwrite
    w_create_dup = remote_write(
        RemoteWriteRequest(path=str(small), content="x", target=target_str, mode=WriteMode.CREATE_ONLY),
        pool=pool,
        state_dir=state_dir,
    )
    assert w_create_dup.is_error and w_create_dup.error_code == "file_already_exists"

    w_append = remote_write(
        RemoteWriteRequest(path=str(small), content="appended-line\n", target=target_str, mode=WriteMode.APPEND),
        pool=pool,
        state_dir=state_dir,
    )
    assert not w_append.is_error
    assert small.read_text(encoding="utf-8") == "external-edit\nappended-line\n"

    # Symlink overwrite strictly refused inside 64-bucket lock
    sym = workspace / "sym_target.txt"
    sym.symlink_to(small)
    w_sym = remote_write(
        RemoteWriteRequest(path=str(sym), content="nope", target=target_str),
        pool=pool,
        state_dir=state_dir,
    )
    assert w_sym.is_error and w_sym.error_code == "refuse_overwrite_symlink"

    # Tier B (> 4 MiB): skip SHA-256 + fast reverse-seek tail read
    big = workspace / "big_log.txt"
    chunk_line = ("X" * 95 + "\n").encode("ascii")
    repeat_n = (4 * 1024 * 1024 // len(chunk_line)) + 2000
    with open(big, "wb") as fh:
        fh.write(chunk_line * repeat_n)
        for i in range(1, 6):
            fh.write(f"TAIL_MARKER_{i}\n".encode("ascii"))
    assert big.stat().st_size > 4 * 1024 * 1024

    t0 = time.monotonic()
    r_big_tail = remote_read(
        RemoteReadRequest(path=str(big), target=target_str, offset=-5, limit=5),
        pool=pool,
        state_dir=state_dir,
    )
    tail_ms = (time.monotonic() - t0) * 1000.0
    assert not r_big_tail.is_error
    assert r_big_tail.payload is not None
    assert r_big_tail.payload["tier"] == "large_stream"
    assert r_big_tail.payload["sha256"] is None
    assert r_big_tail.payload["content"] == "".join(f"TAIL_MARKER_{i}\n" for i in range(1, 6))
    assert tail_ms < 2000.0

    # Receipt Honesty (INV-REM-04): unwritable state_dir preserves is_error=False + receipt_unconfirmed=True
    ro_state = isolated_env / "ro_state_file"
    ro_state.write_text("not-a-directory", encoding="utf-8")
    r_honest = remote_read(
        RemoteReadRequest(path=str(small), target=target_str),
        pool=pool,
        state_dir=ro_state,
    )
    assert r_honest.outcome is OutcomeState.SUCCEEDED
    assert r_honest.is_error is False
    assert r_honest.exit_code is ExitCode.OK
    assert r_honest.receipt_unconfirmed is True
    assert r_honest.receipt_warning is not None


@pytest.mark.tier1
def test_ops_files_multi_edit_line_delta_crlf_and_ls_preview(
    local_worker_pool: tuple[RpcConnectionPool, str, Path],
    isolated_env: Path,
) -> None:
    pool, target_str, workspace = local_worker_pool
    state_dir = isolated_env / "state" / "remote-dev"

    src = workspace / "crlf_file.py"
    src.write_bytes(b"line1\r\nline2\r\nline3\r\nline4\r\n")

    # Multi-hunk edit expanding line 2 into 3 lines; hunk #2 uses original line 4 adjusted by line_delta!
    e_ok = remote_edit(
        RemoteEditRequest(
            path=str(src),
            target=target_str,
            edits=(
                EditHunk(old_string="line2", new_string="line2a\nline2b\nline2c", start_line=2, end_line=2),
                EditHunk(old_string="line4", new_string="LINE4_DONE", start_line=4, end_line=4),
            ),
            normalize_crlf=True,
        ),
        pool=pool,
        state_dir=state_dir,
    )
    assert not e_ok.is_error
    assert src.read_bytes() == b"line1\r\nline2a\r\nline2b\r\nline2c\r\nline3\r\nLINE4_DONE\r\n"

    # Atomic abort: if edit #2 fails, edit #1 must NOT touch disk
    before = src.read_bytes()
    e_fail = remote_edit(
        RemoteEditRequest(
            path=str(src),
            target=target_str,
            edits=(
                EditHunk(old_string="line1", new_string="CHANGED"),
                EditHunk(old_string="NON_EXISTENT_STRING", new_string="X"),
            ),
        ),
        pool=pool,
        state_dir=state_dir,
    )
    assert e_fail.is_error and e_fail.error_code == "edit_target_not_found"
    assert src.read_bytes() == before

    # remote_ls
    (workspace / ".hidden_file").write_text("h", encoding="utf-8")
    (workspace / "sub").mkdir()
    (workspace / "sub" / "nested.txt").write_text("n", encoding="utf-8")
    ls_res = remote_ls(RemoteLsRequest(path=str(workspace), target=target_str, max_depth=2), pool=pool)
    assert not ls_res.is_error and ls_res.payload is not None
    rels = [e["rel_path"] for e in ls_res.payload["entries"]]
    assert "crlf_file.py" in rels
    assert "sub/nested.txt" in rels
    assert ".hidden_file" not in rels

    # Preview folding helper
    folded = fold_repeated_lines("dup\n" * 6 + "end\n")
    assert "repeated 4 more times" in folded
    preview_txt, trunc, omitted = build_head_tail_preview("A" * 60_000, head_bytes=1024, tail_bytes=2048)
    assert trunc and omitted > 50_000 and "bytes omitted" in preview_txt


# ---------------------------------------------------------------------------
# 4. ops_patch: Freeform + Unified Diff + Move mode + Atomic Rollback
# ---------------------------------------------------------------------------
@pytest.mark.tier1
@pytest.mark.parametrize(
    ("initial", "hunk", "expected", "digest", "unified"),
    [
        pytest.param(
            b"\xef\xbb\xbfalpha\r\nbravo\r\n", "@@\n-alpha\n+omega\n",
            b"\xef\xbb\xbfomega\r\nbravo\r\n",
            "8a2cbfd4fddb0a85cf2231c242285baacf929dc3725107f6c06dd72b1b1230d8", False, id="bom-freeform",
        ),
        pytest.param(
            b"\xef\xbb\xbfalpha\r\nbravo\r\n", "@@ -1,2 +1,2 @@\n-alpha\n+omega\n bravo\n",
            b"\xef\xbb\xbfomega\r\nbravo\r\n",
            "8a2cbfd4fddb0a85cf2231c242285baacf929dc3725107f6c06dd72b1b1230d8", True, id="bom-unified",
        ),
        pytest.param(
            b"\xef\xbb\xbfalpha\r\nbravo\r\n\x00\xff\xfe\x80A\r\n", "@@\n-bravo\n+delta\n",
            b"\xef\xbb\xbfalpha\r\ndelta\r\n\x00\xff\xfe\x80A\r\n",
            "2fb182baa31e5bcef9696d40864d9348b8fb7bfe8cd2f507d6540ce74b2428d9", False, id="binary",
        ),
        pytest.param(
            b"\xef\xbb\xbfalpha\r\nbravo\r\nuntouched LF\n", "@@\n-bravo\n+delta\n",
            b"\xef\xbb\xbfalpha\r\ndelta\r\nuntouched LF\n",
            "00f296ac9d17e0f74658366b967f0db646b6790b3bc804107cb2b9314bcbaaa5", False, id="mixed-newlines",
        ),
        pytest.param(
            b"\xef\xbb\xbfalpha\r\nbravo\r\nuntouched LF\n",
            "@@ -2,2 +2,2 @@\n-bravo\n+delta\n untouched LF\n",
            b"\xef\xbb\xbfalpha\r\ndelta\r\nuntouched LF\n",
            "00f296ac9d17e0f74658366b967f0db646b6790b3bc804107cb2b9314bcbaaa5", True, id="mixed-context",
        ),
        pytest.param(
            b"head\r\nold\ntail\r\n", "@@ -1,3 +1,3 @@\n head\r\n-old\n+new\r\n tail\r\n",
            b"head\r\nnew\r\ntail\r\n",
            "bf07e06c7577a2b0f956f0609ef8e7cd17fa12a841e503c851ba54ae49742868", True, id="explicit-crlf",
        ),
        pytest.param(
            b"head\r\nold\r\ntail\r\n", "@@ -1,3 +1,3 @@\n head\r\n-old\r\n+new\n tail\r\n",
            b"head\r\nnew\ntail\r\n",
            "31ad117114688c0616b992243214e230a56c1cb0f33ac5ccb69026783ed48eb0", True, id="explicit-lf",
        ),
        pytest.param(
            b"head\r\nold\ntail\r\n", "@@ -1,3 +1,3 @@\n head\r\n-old\n+old\r\n tail\r\n",
            b"head\r\nold\r\ntail\r\n",
            "d51e46d6b28165f869111046d39d2262fe9bf9939368a50e33c2f1d8d69da332", True, id="crlf-only",
        ),
        pytest.param(
            b"head\nold", "@@ -1,2 +1,2 @@\n head\n-old\n\\\\ No newline at end of file\n"
            "+new\n\\\\ No newline at end of file\n",
            b"head\nnew",
            "b3ef3401d516353b8de7120d401decbb1155380615270cd033f300b4488d2afb", True, id="audit-no-newline",
        ),
        pytest.param(
            b"head\nold", "@@ -1,2 +1,3 @@\n head\n old\n\\ No newline at end of file\n"
            "+added\n\\ No newline at end of file\n",
            b"head\nold\nadded",
            "cfed8e5e9ba9b675aceb4ef0ce7eb8bd1b90ff14d2185098a49e4596e3fc8b3a", True, id="append-unterminated",
        ),
        pytest.param(
            b"head\nold", "@@ -1,2 +1,2 @@\r\n head\r\n-old\r\n\\ No newline at end of file\r\n"
            "+new\r\n\\ No newline at end of file\r\n",
            b"head\nnew",
            "b3ef3401d516353b8de7120d401decbb1155380615270cd033f300b4488d2afb", True, id="crlf-transport-no-newline",
        ),
        pytest.param(
            b"head\nold\n", "@@ -1,2 +1,2 @@\n head\n-old\n+old\n\\ No newline at end of file\n",
            b"head\nold",
            "8ee0d1d5280dcef4ccb01a4e5617fc7bba158415a0c2382da7dc65f975808e85", True, id="remove-newline",
        ),
        pytest.param(
            b"head\nold\ntail", "@@\n-old\n+new\n tail\n*** End of File\n",
            b"head\nnew\ntail",
            "ad5a5b7e693f391ff4e79107a4a9ea014382959e92c708f2a0a3ab86738ae767", False, id="freeform-eof",
        ),
    ],
)
def test_remote_patch_preserves_untouched_bytes(
    local_worker_pool: tuple[RpcConnectionPool, str, Path],
    initial: bytes,
    hunk: str,
    expected: bytes,
    digest: str,
    unified: bool,
) -> None:
    pool, target, workspace = local_worker_pool
    path = workspace / "fidelity.txt"
    path.write_bytes(initial)
    patch_text = (
        f"--- a/fidelity.txt\n+++ b/fidelity.txt\n{hunk}" if unified
        else f"*** Begin Patch\n*** Update File: fidelity.txt\n{hunk}*** End Patch\n"
    )
    result = remote_apply_patch(RemoteApplyPatchRequest(patch=patch_text, target=target), pool=pool)
    assert result.outcome == OutcomeState.SUCCEEDED
    assert result.submission == SubmissionState.COMMITTED
    (change,) = result.payload["files_changed"]
    assert (change["action"], change["size"], change["sha256"]) == ("update", len(expected), digest)
    assert path.read_bytes() == expected
    path.write_bytes(initial)
    apply_patch_local(patch_text, root=str(workspace), cwd=str(workspace), lock_dir=workspace / "locks")
    assert path.read_bytes() == expected


@pytest.mark.tier1
def test_unified_patch_requires_context_when_original_has_multiple_lines(local_worker_pool) -> None:
    pool, target, workspace = local_worker_pool
    path = workspace / "context.txt"
    patch = "--- a/context.txt\n+++ b/context.txt\n@@ -2,2 +2,2 @@\n-one\n-two\n+ONE\n+TWO\n"
    original = b"head\none\ntwo\ntail\n"
    path.write_bytes(original)
    result = remote_apply_patch(RemoteApplyPatchRequest(patch=patch, target=target), pool=pool)
    assert result.error_code == "patch_empty_context"
    assert result.submission is SubmissionState.NOT_SENT
    with pytest.raises(RemoteError) as local_error:
        apply_patch_local(patch, root=str(workspace), cwd=str(workspace), lock_dir=workspace / "locks")
    assert local_error.value.code == "patch_empty_context"
    assert path.read_bytes() == original


@pytest.mark.tier1
@pytest.mark.parametrize(("original", "hunk"), [
    (b"", "@@ -0,0 +1 @@\n+updated\n"),
    (b"old\n", "@@ -1 +1 @@\n-old\n+updated\n"),
])
def test_unified_patch_can_replace_empty_and_single_line_files(local_worker_pool, original, hunk) -> None:
    pool, target, workspace = local_worker_pool
    path = workspace / "whole.txt"
    patch = f"--- a/whole.txt\n+++ b/whole.txt\n{hunk}"
    path.write_bytes(original)
    result = remote_apply_patch(RemoteApplyPatchRequest(patch=patch, target=target), pool=pool)
    assert result.outcome is OutcomeState.SUCCEEDED
    assert path.read_bytes() == b"updated\n"
    path.write_bytes(original)
    apply_patch_local(patch, root=str(workspace), cwd=str(workspace), lock_dir=workspace / "locks")
    assert path.read_bytes() == b"updated\n"


@pytest.mark.tier1
@pytest.mark.parametrize("as_json", [False, True])
def test_remote_read_small_rpc_image_stays_inline(local_worker_pool, capsys, as_json) -> None:
    pool, target, workspace = local_worker_pool
    path = workspace / "image.png"
    image = _make_png(1, 1).ljust(256 * 1024, b"\0")
    path.write_bytes(image)
    args = ["read", "--target", target, "--path", str(path)]
    if as_json:
        args.append("--json")
    assert cli_run(args, pool=pool) == ExitCode.OK
    output = json.loads(capsys.readouterr().out)
    if as_json:
        assert output["spill"] is None
        output = output["payload"]
    assert output["transport"] == "rpc_bin"
    assert base64.b64decode(output["base64_data"]) == image
    assert not (Path(os.environ["MINDIE_DATA_HOME"]) / "spills").exists()


@pytest.mark.tier1
def test_remote_probe_inspects_symlinked_virtualenv(local_worker_pool, tmp_path) -> None:
    import venv

    pool, target, _ = local_worker_pool
    base_python = Path(sys.executable).resolve()
    env_root = tmp_path / "venv"
    venv.EnvBuilder(symlinks=True).create(env_root)
    venv_python = env_root / "bin" / "python3"
    assert venv_python.resolve() == base_python
    site = env_root / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    metadata = site / "probe_fixture-1.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: probe-fixture\nVersion: 1.0\n", encoding="utf-8")
    result = remote_probe(
        target=target,
        python_candidates=(str(base_python), str(venv_python)),
        required_distributions=("probe-fixture",),
        pool=pool,
    )
    assert result.status == "selected"
    assert result.selected_python == str(venv_python)


@pytest.mark.tier1
def test_remote_edit_preserves_binary_tail(local_worker_pool: tuple[RpcConnectionPool, str, Path]) -> None:
    pool, target, workspace = local_worker_pool
    path = workspace / "edit.txt"
    path.write_bytes(b"\xef\xbb\xbfalpha\r\nbravo\r\n\x00\xff\xfe\x80A\r\n")
    result = remote_edit(RemoteEditRequest(
        path=str(path), target=target, edits=(EditHunk(old_string="bravo", new_string="delta"),),
        normalize_crlf=False,
    ), pool=pool)
    assert result.outcome == OutcomeState.SUCCEEDED
    assert result.submission == SubmissionState.COMMITTED
    assert result.payload["replacements"] == 1
    assert result.payload["sha256"] == "2fb182baa31e5bcef9696d40864d9348b8fb7bfe8cd2f507d6540ce74b2428d9"
    assert path.read_bytes() == b"\xef\xbb\xbfalpha\r\ndelta\r\n\x00\xff\xfe\x80A\r\n"


@pytest.mark.tier1
def test_remote_patch_file_preserves_explicit_crlf(
    local_worker_pool: tuple[RpcConnectionPool, str, Path], tmp_path: Path,
) -> None:
    pool, target, workspace = local_worker_pool
    path = workspace / "target.txt"
    path.write_bytes(b"head\r\nold\ntail\r\n")
    patch_file = tmp_path / "change.patch"
    patch_file.write_bytes(
        b"--- a/target.txt\n+++ b/target.txt\n@@ -1,3 +1,3 @@\n head\r\n-old\n+new\r\n tail\r\n"
    )
    status = run_remote_cli(
        ("apply-patch", "--target", target, "--patch-file", str(patch_file), "--json"), pool=pool,
    )
    assert status == 0
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "bf07e06c7577a2b0f956f0609ef8e7cd17fa12a841e503c851ba54ae49742868"
    )


@pytest.mark.tier1
def test_ops_patch_freeform_unified_and_atomic_rollback(
    local_worker_pool: tuple[RpcConnectionPool, str, Path],
    isolated_env: Path,
) -> None:
    pool, target_str, workspace = local_worker_pool
    state_dir = isolated_env / "state" / "remote-dev"

    # Prepare executable script + file to delete
    script = workspace / "run.sh"
    script.write_text("#!/bin/sh\necho old\n", encoding="utf-8")
    os.chmod(script, 0o755)
    obsolete = workspace / "obsolete.txt"
    obsolete.write_text("bye\n", encoding="utf-8")

    # 1. Codex Freeform: Update + Move to (preserving 0o755) + Add + Delete over REAL rpc_worker
    freeform_patch = (
        "*** Begin Patch\n"
        "*** Update File: run.sh\n"
        "*** Move to: bin/run_v2.sh\n"
        "@@\n"
        " #!/bin/sh\n"
        "-echo old\n"
        "+echo new\n"
        "*** Add File: notes/added.txt\n"
        "+hello patch\n"
        "*** Delete File: obsolete.txt\n"
        "*** End Patch\n"
    )
    p1 = remote_apply_patch(
        RemoteApplyPatchRequest(patch=freeform_patch, target=target_str),
        pool=pool,
        state_dir=state_dir,
    )
    assert not p1.is_error, f"Freeform patch failed: {p1.message}"
    moved = workspace / "bin" / "run_v2.sh"
    assert not script.exists()
    assert moved.read_text(encoding="utf-8") == "#!/bin/sh\necho new\n"
    assert stat.S_IMODE(moved.stat().st_mode) == 0o755
    assert (workspace / "notes" / "added.txt").read_text(encoding="utf-8") == "hello patch\n"
    assert not obsolete.exists()

    # 2. Standard Unified Diff (update + add) over REAL rpc_worker
    unified_patch = (
        "diff --git a/notes/added.txt b/notes/added.txt\n"
        "--- a/notes/added.txt\n"
        "+++ b/notes/added.txt\n"
        "@@ -1,1 +1,2 @@\n"
        " hello patch\n"
        "+second line\n"
        "diff --git a/dev/null b/notes/extra.txt\n"
        "--- /dev/null\n"
        "+++ b/notes/extra.txt\n"
        "@@ -0,0 +1,1 @@\n"
        "+extra\n"
    )
    p2 = remote_apply_patch(
        RemoteApplyPatchRequest(patch=unified_patch, target=target_str),
        pool=pool,
        state_dir=state_dir,
    )
    assert not p2.is_error, f"Unified diff failed: {p2.message}"
    assert (workspace / "notes" / "added.txt").read_text(encoding="utf-8") == "hello patch\nsecond line\n"
    assert (workspace / "notes" / "extra.txt").read_text(encoding="utf-8") == "extra\n"

    # 3. Hunk failure on 2nd file leaves 1st file completely untouched (0 disk writes)
    bad_hunk_patch = (
        "*** Begin Patch\n"
        "*** Update File: notes/added.txt\n"
        "@@\n"
        " hello patch\n"
        "-second line\n"
        "+mutated\n"
        "*** Update File: notes/extra.txt\n"
        "@@\n"
        "-DOES_NOT_EXIST\n"
        "+boom\n"
        "*** End Patch\n"
    )
    p_fail = remote_apply_patch(
        RemoteApplyPatchRequest(patch=bad_hunk_patch, target=target_str),
        pool=pool,
        state_dir=state_dir,
    )
    assert p_fail.is_error and p_fail.error_code == "patch_hunk_mismatch"
    assert (workspace / "notes" / "added.txt").read_text(encoding="utf-8") == "hello patch\nsecond line\n"

    # 4. Commit-time OSError triggers FULL atomic rollback (content, mode, newly created dirs removed)
    before_bytes = moved.read_bytes()
    rollback_patch = (
        "*** Begin Patch\n"
        "*** Update File: bin/run_v2.sh\n"
        "@@\n"
        " #!/bin/sh\n"
        "-echo new\n"
        "+echo partial\n"
        "*** Add File: brand_new_dir/sub/fail.txt\n"
        "+should rollback\n"
        "*** End Patch\n"
    )
    write_count = {"n": 0}

    def _fail_second_write(path: str, data: bytes, mode: int) -> os.stat_result:
        write_count["n"] += 1
        if write_count["n"] == 2:
            raise OSError("ENOSPC simulated")
        p = Path(path)
        p.write_bytes(data)
        os.chmod(p, mode)
        return p.stat()

    with pytest.raises(RemoteError) as exc_info:
        apply_patch_local(
            rollback_patch,
            root=str(workspace),
            cwd=str(workspace),
            lock_dir=isolated_env / "locks",
            _write_hook=_fail_second_write,
        )
    assert exc_info.value.code == "patch_commit_failed_rolled_back"
    assert exc_info.value.details.get("rolled_back") is True
    assert moved.read_bytes() == before_bytes
    assert stat.S_IMODE(moved.stat().st_mode) == 0o755
    assert not (workspace / "brand_new_dir").exists()

    # 5. Context-free blind unified diff update rejected
    with pytest.raises(RemoteError) as blind_err:
        parse_patch("--- a/foo.txt\n+++ b/foo.txt\n@@ -1,0 +1,1 @@\n+blind\n")
    assert blind_err.value.code == "patch_empty_context"


# ---------------------------------------------------------------------------
# 5. ops_search: glob and ripgrep ignore and sensitive filtering
# ---------------------------------------------------------------------------
@pytest.mark.tier1
def test_ops_search_glob_gitignore_sensitive_and_ripgrep(
    local_worker_pool: tuple[RpcConnectionPool, str, Path],
    isolated_env: Path,
) -> None:
    pool, target_str, workspace = local_worker_pool
    outside = isolated_env / "outside_secret.txt"
    outside.write_text("SECRET_NEEDLE outside\n", encoding="utf-8")

    (workspace / ".gitignore").write_text("ignored_dir/\n*.log\n!keep.log\n", encoding="utf-8")
    (workspace / "ignored_dir").mkdir()
    (workspace / "ignored_dir" / "deep.py").write_text("NEEDLE ignored\n", encoding="utf-8")
    (workspace / "drop.log").write_text("NEEDLE drop\n", encoding="utf-8")
    (workspace / "keep.log").write_text("NEEDLE keep\n", encoding="utf-8")
    (workspace / "src").mkdir()
    (workspace / "src" / "main.py").write_text("line0\nNEEDLE one\nline2\nNEEDLE two\n", encoding="utf-8")
    (workspace / "src" / "binary.dat").write_bytes(b"\x00\x01NEEDLE\x00\x02")
    # Sensitive credential files
    (workspace / ".env").write_text("API_KEY=NEEDLE\n", encoding="utf-8")
    (workspace / "server.pem").write_text("NEEDLE_PEM\n", encoding="utf-8")
    (workspace / ".aws").mkdir()
    (workspace / ".aws" / "credentials").write_text("NEEDLE_AWS\n", encoding="utf-8")
    # Escaping symlink
    (workspace / "escape_link.txt").symlink_to(outside)

    # glob with real-time .gitignore pruning + default sensitive exclusion
    g_res = remote_glob(
        RemoteGlobRequest(pattern="**/*", path=str(workspace), target=target_str, hidden=True),
        pool=pool,
    )
    assert not g_res.is_error and g_res.payload is not None
    rels = {m["rel_path"] for m in g_res.payload["matches"]}
    assert "src/main.py" in rels
    assert "keep.log" in rels
    assert "drop.log" not in rels
    assert "ignored_dir/deep.py" not in rels
    assert ".env" not in rels
    assert "server.pem" not in rels
    assert ".aws/credentials" not in rels

    # include_sensitive=True exposes credential files explicitly
    g_sens = remote_glob(
        RemoteGlobRequest(
            pattern="**/*",
            path=str(workspace),
            target=target_str,
            hidden=True,
            include_sensitive=True,
        ),
        pool=pool,
    )
    assert not g_sens.is_error and g_sens.payload is not None
    rels_sens = {m["rel_path"] for m in g_sens.payload["matches"]}
    assert ".env" in rels_sens and "server.pem" in rels_sens

    if shutil.which("rg") is None:
        pytest.skip("Ripgrep is required for the grep integration")

    os.utime(workspace / "keep.log", (1_700_000_000, 1_700_000_000))
    os.utime(workspace / "src" / "main.py", (1_700_000_001, 1_700_000_001))
    gr_content = remote_grep(
        RemoteGrepRequest(
            pattern="NEEDLE",
            path=str(workspace),
            target=target_str,
            output_mode=GrepOutputMode.CONTENT,
            context_before=1,
            context_after=1,
        ),
        pool=pool,
    )
    assert not gr_content.is_error and gr_content.payload is not None
    assert gr_content.payload["engine"] == "rg"
    matched_rels = {m["rel_path"] for m in gr_content.payload["matches"]}
    assert "src/main.py" in matched_rels
    assert "keep.log" in matched_rels
    assert "src/binary.dat" not in matched_rels  # NUL-byte binary skipped
    assert "ignored_dir/deep.py" not in matched_rels  # .gitignore pruned
    assert "server.pem" not in matched_rels  # sensitive excluded
    first_main = next(m for m in gr_content.payload["matches"] if m["rel_path"] == "src/main.py")
    assert first_main["before"] == [{"line_number": 1, "text": "line0"}]
    assert first_main["after"] == [{"line_number": 3, "text": "line2"}]

    gr_files = remote_grep(
        RemoteGrepRequest(
            pattern="needle",
            path=str(workspace),
            target=target_str,
            output_mode=GrepOutputMode.FILES,
            case_insensitive=True,
        ),
        pool=pool,
    )
    assert not gr_files.is_error and gr_files.payload is not None
    assert set(gr_files.payload["files"]) == {"src/main.py", "keep.log"}

    gr_count = remote_grep(
        RemoteGrepRequest(
            pattern="NEEDLE",
            path=str(workspace),
            target=target_str,
            output_mode=GrepOutputMode.COUNT,
            sort_by_mtime=True,
        ),
        pool=pool,
    )
    assert not gr_count.is_error and gr_count.payload is not None
    count_map = {c["rel_path"]: c["count"] for c in gr_count.payload["counts"]}
    assert count_map["src/main.py"] == 2
    assert count_map["keep.log"] == 1
    assert [c["rel_path"] for c in gr_count.payload["counts"]] == ["src/main.py", "keep.log"]
    assert gr_count.payload["engine"] == gr_content.payload["engine"]


# ---------------------------------------------------------------------------
# 6. media_image: 6-Format Magic Sniffing, Bounds, Degradation, & 1-RTT RPC_BIN
# ---------------------------------------------------------------------------
@pytest.mark.tier0
def test_media_image_magic_sniffing_bounds_and_graceful_degradation() -> None:
    cases = [
        (_make_png(320, 240), "image/png", "png", 320, 240),
        (_make_jpeg(640, 480), "image/jpeg", "jpeg", 640, 480),
        (_make_gif(128, 64), "image/gif", "gif", 128, 64),
        (_make_bmp(50, 75), "image/bmp", "bmp", 50, 75),
        (_make_webp_vp8x(800, 600), "image/webp", "webp", 800, 600),
        (_make_webp_vp8l(400, 300), "image/webp", "webp", 400, 300),
        (b'<svg xmlns="http://www.w3.org/2000/svg" width="120" height="80"></svg>', "image/svg+xml", "svg", 120, 80),
    ]
    for raw, mime, fmt, w, h in cases:
        assert sniff_image_magic(raw) == mime
        meta = inspect_image_bytes(raw)
        assert meta.mime == mime and meta.format == fmt and meta.width == w and meta.height == h
        rendered = render_image(raw, allow_sips=False, allow_pillow=False, allow_imagemagick=False)
        assert rendered.backend == "passthrough" and rendered.data == raw

    # Anti-bomb pixel ceiling (>50 MP rejected)
    with pytest.raises(RemoteError) as bomb:
        inspect_image_bytes(_make_png(10_000, 6_000))
    assert bomb.value.code == "image_pixel_limit_exceeded"

    # Graceful degradation when no scaler available: <=4 MiB oversize PNG without crop degrades cleanly
    oversize_png = _make_png(2400, 1800)
    degraded = render_image(
        oversize_png,
        max_edge=1568,
        allow_sips=False,
        allow_pillow=False,
        allow_imagemagick=False,
    )
    assert degraded.backend == "degraded_passthrough"
    assert degraded.degraded_warning == "no_local_image_scaler"
    assert degraded.data == oversize_png

    # Region crop without any local scaler fails honestly with remediation
    with pytest.raises(RemoteError) as no_crop:
        render_image(
            oversize_png,
            region=ImageRegion(x=0, y=0, width=100, height=100),
            allow_sips=False,
            allow_pillow=False,
            allow_imagemagick=False,
        )
    assert no_crop.value.code == "image_scaler_unavailable"


@pytest.mark.tier1
def test_remote_read_image_1rtt_rpc_bin_and_read_bytes(
    local_worker_pool: tuple[RpcConnectionPool, str, Path],
    isolated_env: Path,
) -> None:
    pool, target_str, workspace = local_worker_pool
    png_bytes = _make_png(100, 80)
    img_path = workspace / "chart.png"
    img_path.write_bytes(png_bytes)

    res = remote_read(
        RemoteReadRequest(path=str(img_path), target=target_str),
        pool=pool,
        state_dir=isolated_env / "state" / "remote-dev",
    )
    assert not res.is_error and res.payload is not None
    assert res.payload["kind"] == "image"
    assert res.payload["transport"] == "rpc_bin"
    assert res.payload["mime"] == "image/png"
    assert res.payload["width"] == 100 and res.payload["height"] == 80

    # Also verify artifact_stream.remote_read_bytes against real rpc_worker `read_bytes`
    spec = TargetSpec(host="127.0.0.1", port=2222, user="tester", cwd=str(workspace))
    raw_out, meta = remote_read_bytes(spec, str(img_path), pool=pool)
    assert raw_out == png_bytes
    assert meta["transport"] == "rpc_bin"


# ---------------------------------------------------------------------------
# 7. ops_exec: exec_fast, background job, prepare+go+exit_hooks, probe, admin
# ---------------------------------------------------------------------------
@pytest.mark.tier1
@pytest.mark.skipif(os.name != "posix", reason="The subreaper uses POSIX sockets and job locks")
def test_ops_exec_policy_fastlane_background_gated_exit_hooks_and_probe(
    local_worker_pool: tuple[RpcConnectionPool, str, Path],
    isolated_env: Path,
) -> None:
    import fcntl

    pool, target_str, workspace = local_worker_pool
    state_dir = isolated_env / "state" / "remote-dev"
    sr_run = os.environ["MINDIE_SUBREAPER_RUN_DIR"]
    sr_jobs = str(isolated_env / "sr_jobs")

    # 1. 0-RTT command_policy blocks destructive commands on bash & job stdin
    blocked = remote_bash(
        RemoteBashRequest(command="mkfs.ext4 /dev/sdb1", target=target_str),
        pool=pool,
        state_dir=state_dir,
    )
    assert blocked.is_error
    assert blocked.exit_code is ExitCode.PRECONDITION_DENIED
    assert blocked.submission is SubmissionState.NOT_SENT

    blocked_stdin = remote_job(
        RemoteJobRequest(action=JobAction.STDIN, job_id="job_x", chars="reboot\n", target=target_str),
        pool=pool,
        state_dir=state_dir,
    )
    assert blocked_stdin.is_error
    assert blocked_stdin.exit_code is ExitCode.PRECONDITION_DENIED

    # 2. FastLane (exec_fast): 0-exit AND non-zero exit both keep is_error=False (INV-REM-04!)
    ok_fast = remote_bash(
        RemoteBashRequest(command="printf 'hello-fast\\n'", target=target_str, cwd=str(workspace), yield_ms=5000),
        pool=pool,
        state_dir=state_dir,
        subreaper_run_dir=sr_run,
        subreaper_jobs_dir=sr_jobs,
    )
    assert not ok_fast.is_error and ok_fast.payload is not None
    assert ok_fast.payload["mode"] == "fast_done"
    assert ok_fast.payload["exit_code"] == 0
    assert ok_fast.payload["stdout"] == "hello-fast\n"

    nz_fast = remote_bash(
        RemoteBashRequest(command="echo fail-msg >&2; exit 7", target=target_str, cwd=str(workspace), yield_ms=5000),
        pool=pool,
        state_dir=state_dir,
        subreaper_run_dir=sr_run,
        subreaper_jobs_dir=sr_jobs,
    )
    assert nz_fast.outcome is OutcomeState.SUCCEEDED
    assert nz_fast.is_error is False
    assert nz_fast.exit_code is ExitCode.OK
    assert nz_fast.payload is not None and nz_fast.payload["exit_code"] == 7

    # 3. Managed background job: yield_ms=0 -> status -> wait_event output -> stop
    bg = remote_bash(
        RemoteBashRequest(
            command="echo bg_line_1; exec cat",
            target=target_str,
            cwd=str(workspace),
            yield_ms=0,
            interactive=True,
        ),
        pool=pool,
        state_dir=state_dir,
        subreaper_run_dir=sr_run,
        subreaper_jobs_dir=sr_jobs,
    )
    assert not bg.is_error and bg.payload is not None
    assert bg.payload["mode"] == "background"
    bg_job_id = str(bg.payload["job_id"])

    out_res = remote_job(
        RemoteJobRequest(action=JobAction.OUTPUT, target=target_str, job_id=bg_job_id, wait_ms=3000, cursor=0),
        pool=pool,
        state_dir=state_dir,
        subreaper_run_dir=sr_run,
        subreaper_jobs_dir=sr_jobs,
    )
    assert not out_res.is_error and out_res.payload is not None
    assert "bg_line_1" in out_res.payload["stdout"]

    st_res = remote_job(
        RemoteJobRequest(action=JobAction.STATUS, target=target_str, job_id=bg_job_id),
        pool=pool,
        state_dir=state_dir,
        subreaper_run_dir=sr_run,
        subreaper_jobs_dir=sr_jobs,
    )
    assert not st_res.is_error and st_res.payload is not None
    assert st_res.payload["job_id"] == bg_job_id
    assert st_res.payload["state"] is JobLifecycleState.RUNNING

    spec = TargetSpec(host="127.0.0.1", port=2222, user="tester", cwd=str(workspace))
    ep_key = endpoint_key_for_target(spec)
    upsert_job_state(
        RemoteJobState(job_id="job_done_local", target_key=ep_key, state=JobLifecycleState.COMPLETED, exit_code=0),
        state_dir=state_dir,
    )
    list_res = remote_job(
        RemoteJobRequest(action=JobAction.LIST, target=target_str),
        pool=pool,
        state_dir=state_dir,
        subreaper_run_dir=sr_run,
        subreaper_jobs_dir=sr_jobs,
    )
    assert not list_res.is_error and list_res.payload is not None
    assert [job["job_id"] for job in list_res.payload["jobs"]] == [bg_job_id]
    assert list_res.payload["scope"] == "tracked"
    assert list_res.payload["remote_verified"] is True
    assert list_res.payload["targets_probed"] == 1

    stop_res = remote_job(
        RemoteJobRequest(action=JobAction.STOP, target=target_str, job_id=bg_job_id, grace_ms=1000),
        pool=pool,
        state_dir=state_dir,
        subreaper_run_dir=sr_run,
        subreaper_jobs_dir=sr_jobs,
    )
    assert not stop_res.is_error and stop_res.payload is not None
    assert stop_res.payload["state"] is JobLifecycleState.KILLED

    # 3b. Interactive stdin + UTF-8 + eof round-trip via real subreaper_daemon
    inter = remote_bash(
        RemoteBashRequest(
            command="cat",
            target=target_str,
            cwd=str(workspace),
            yield_ms=0,
            interactive=True,
        ),
        pool=pool,
        state_dir=state_dir,
        subreaper_run_dir=sr_run,
        subreaper_jobs_dir=sr_jobs,
    )
    assert not inter.is_error and inter.payload is not None
    inter_id = str(inter.payload["job_id"])
    in_res = remote_job(
        RemoteJobRequest(
            action=JobAction.STDIN,
            target=target_str,
            job_id=inter_id,
            chars="你好-utf8-stdin\n",
            eof=True,
        ),
        pool=pool,
        state_dir=state_dir,
        subreaper_run_dir=sr_run,
        subreaper_jobs_dir=sr_jobs,
    )
    assert not in_res.is_error and in_res.payload is not None
    assert in_res.payload["written_chars"] == len("你好-utf8-stdin\n")
    out_inter = remote_job(
        RemoteJobRequest(
            action=JobAction.OUTPUT,
            target=target_str,
            job_id=inter_id,
            wait_ms=3000,
            cursor=0,
        ),
        pool=pool,
        state_dir=state_dir,
        subreaper_run_dir=sr_run,
        subreaper_jobs_dir=sr_jobs,
    )
    assert not out_inter.is_error and out_inter.payload is not None
    assert "你好-utf8-stdin" in out_inter.payload["stdout"]

    # 4. Two-phase prepare_gated_job -> go_gated_job with a deployed HostQueue release helper
    from mindie_agent.coord import host_queue_remote as hqr

    hq_state_dir = isolated_env / "hq_state"
    db_path = hq_state_dir / "queue.sqlite3"
    acq = hqr.handle_request(
        {
            "protocol_version": 2,
            "action": "submit-acquire",
            "host_state_dir": str(hq_state_dir),
            "lease_id": "lease-42",
            "owner": "tester",
            "mode": "compile",
            "compile_slots": 1,
        },
        listening_ports=[],
        compile_budget_override={
            "memory_limit_mb": 8192,
            "cpu_quota_cores": 4.0,
            "total_workers": 4,
            "jobs_per_slot": 2,
        },
    )
    assert acq["ok"] is True and acq["lease"]["state"] == "active"

    host_queue_script = isolated_env / "hq.py"
    host_queue_script.write_bytes(load_host_queue_payload().source_bytes)
    host_queue_script.chmod(0o700)
    hook = SubreaperExitHook(
        hook_id="hk-1",
        kind="hostqueue_release",
        db_path=str(db_path),
        lease_id="lease-42",
        coordination_epoch=acq["coordination_epoch"],
        fence_token=int(acq["lease"]["fence_token"]),
        host_queue_script=str(host_queue_script),
        quiet=True,
    )
    prep = prepare_gated_job(
        spec,
        SubreaperStartSpec(
            job_id="gated_job_1",
            command='read -r gate && [ "$gate" = finish ] && [ "$ASCEND_RT_VISIBLE_DEVICES" = 0,1 ]',
            cwd=str(workspace),
            gated=True,
            interactive=True,
            exit_hooks=(hook,),
        ),
        pool=pool,
        state_dir=state_dir,
        subreaper_run_dir=sr_run,
        subreaper_jobs_dir=sr_jobs,
    )
    assert prep.state is JobLifecycleState.PREPARED
    lock_path = Path(sr_jobs) / prep.job_id / "job.lock"
    lock_inode = lock_path.stat().st_ino

    go_st = go_gated_job(
        spec,
        "gated_job_1",
        extra_env=(("ASCEND_RT_VISIBLE_DEVICES", "0,1"),),
        exit_hooks=(hook,),
        pool=pool,
        state_dir=state_dir,
        subreaper_run_dir=sr_run,
        subreaper_jobs_dir=sr_jobs,
    )
    assert go_st.state is JobLifecycleState.RUNNING
    with lock_path.open("rb") as lock, pytest.raises(BlockingIOError):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    sent = remote_job(
        RemoteJobRequest(action=JobAction.STDIN, target=target_str, job_id=prep.job_id, chars="finish\n", eof=True),
        pool=pool,
        state_dir=state_dir,
        subreaper_run_dir=sr_run,
        subreaper_jobs_dir=sr_jobs,
    )
    assert not sent.is_error and sent.payload is not None
    assert sent.payload["written_chars"] == len("finish\n")
    finished = remote_job(
        RemoteJobRequest(
            action=JobAction.OUTPUT, target=target_str, job_id=prep.job_id, wait_ms=5000, cursor=0, stderr_cursor=0,
        ),
        pool=pool,
        state_dir=state_dir,
        subreaper_run_dir=sr_run,
        subreaper_jobs_dir=sr_jobs,
    )
    assert not finished.is_error and finished.payload is not None
    assert finished.payload["eof"] is True
    assert finished.payload["state"] is JobLifecycleState.COMPLETED
    assert finished.payload["exit_code"] == 0
    with lock_path.open("rb") as lock:
        assert os.fstat(lock.fileno()).st_ino == lock_inode
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    final_st = stop_remote_job(
        spec,
        "gated_job_1",
        grace_ms=1000,
        drain_ms=4000,
        pool=pool,
        state_dir=state_dir,
        subreaper_run_dir=sr_run,
        subreaper_jobs_dir=sr_jobs,
    )
    assert final_st.state is JobLifecycleState.COMPLETED
    assert final_st.drained_clean is True
    assert final_st.exit_hooks_receipt is not None
    (receipt,) = final_st.exit_hooks_receipt["hooks"]
    assert receipt["hook_id"] == hook.hook_id and receipt["status"] == "ok"
    detail = json.loads(receipt["detail"])
    assert detail["coordination_epoch"] == hook.coordination_epoch
    assert detail["lease"]["lease_id"] == hook.lease_id
    assert detail["lease"]["fence_token"] == hook.fence_token
    conn_sql = open_database(db_path, policy=SqlitePolicy(readonly=True))
    assert conn_sql is not None
    with contextlib.closing(conn_sql):
        assert conn_sql.execute("SELECT state FROM leases WHERE lease_id = ?", (hook.lease_id,)).fetchone() == ("released",)

    # 5. remote_probe: 4-way concurrent early-stop Python discovery
    probe_res = remote_probe(spec, pool=pool, deadline=Deadline.from_timeout(15.0))
    assert probe_res.status == "selected"
    assert probe_res.selected_python is not None
    assert probe_res.python_version is not None
    assert probe_res.arch is not None

    # 6. dispatch_remote_admin whitelist enforcement
    denied_admin = dispatch_remote_admin("auth_setup", target_str, {"password": "secret"})
    assert denied_admin.is_error and denied_admin.exit_code is ExitCode.PRECONDITION_DENIED
    denied_secret = dispatch_remote_admin("probe", target_str, {"password": "leak"})
    assert denied_secret.is_error and denied_secret.exit_code is ExitCode.PRECONDITION_DENIED
    ok_admin = dispatch_remote_admin("probe", target_str, {}, pool=pool)
    assert not ok_admin.is_error and ok_admin.payload is not None and ok_admin.payload["status"] == "selected"


# ---------------------------------------------------------------------------
# 8. CLI (`remote {auth, probe, artifact, validate, read/write/apply-patch/bash}`)
# ---------------------------------------------------------------------------
@pytest.mark.tier0
def test_remote_edit_usage_errors_agree_across_surfaces(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    from mindie_agent.mcp.server import create_server

    path = tmp_path / "unchanged.txt"
    path.write_text("original\n", encoding="utf-8")
    tool_result = remote_edit(RemoteEditRequest(path=str(path)))
    assert cli_run(["edit", "--path", str(path), "--json"]) == tool_result.exit_code == ExitCode.USAGE_ERROR
    output = json.loads(capsys.readouterr().out)
    assert output["schema"] == "mindie.result/1"
    assert output["error_code"] == tool_result.error_code == "invalid_edit_request"
    assert output["exit_code"] == ExitCode.USAGE_ERROR

    # A well-formed edit gets to the same target resolver on all three surfaces.
    target = "unregistered-edit-host"
    request = RemoteEditRequest(path=str(path), target=target, old_string="original", new_string="updated")
    invalid_target = remote_edit(request)
    assert invalid_target.exit_code == ExitCode.USAGE_ERROR
    rc = cli_run([
        "edit", "--path", str(path), "--target", target,
        "--old-string", "original", "--new-string", "updated", "--json",
    ])
    assert rc == ExitCode.USAGE_ERROR
    cli_error = json.loads(capsys.readouterr().out)
    server = create_server(cli_host="dsh", in_stream=io.BytesIO(), out_stream=io.BytesIO())
    server._ensure_session()
    reply = server.router.call_tool("remote_edit", {
        "path": str(path), "target": target, "old_string": "original", "new_string": "updated",
    })
    mcp_error = json.loads(reply["content"][0]["text"])
    assert mcp_error["error_code"] == cli_error["error_code"] == invalid_target.error_code == "target_port_required"
    assert mcp_error["details"]["exit_code"] == cli_error["exit_code"] == ExitCode.USAGE_ERROR
    assert path.read_text(encoding="utf-8") == "original\n"


@pytest.mark.tier1
@pytest.mark.parametrize("raw", [
    "设备编号,耗时\r\n".encode() + b"0,42\r\n" * 150,
    b"\xef\xbb\xbffirst\r\nsecond\nthird\rfourth",
    b"",
])
def test_remote_cli_write_content_file_bytes(local_worker_pool, isolated_env, capsys, raw):
    pool, target, workspace = local_worker_pool
    source = isolated_env / "轨迹.csv"
    source.write_bytes(raw)
    remote = workspace / source.name
    target_args = ["--target", target, "--json"]

    assert cli_run(["write", *target_args, "--path", str(remote), "--content-file", str(source)], pool=pool) == 0
    assert json.loads(capsys.readouterr().out)["is_error"] is False
    assert remote.read_bytes() == raw

    assert cli_run(["artifact", "manifest", *target_args, "--remote-path", str(remote)], pool=pool) == 0
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["entries"][0]["sha256"] == hashlib.sha256(raw).hexdigest()
    assert manifest["entries"][0]["size"] == len(raw)

    pulled = isolated_env / "pulled.csv"
    assert cli_run([
        "artifact", "pull", *target_args, "--remote-path", str(remote), "--local-path", str(pulled),
    ], pool=pool) == 0
    assert json.loads(capsys.readouterr().out)["total_bytes"] == len(raw)
    assert pulled.read_bytes() == raw


@pytest.mark.tier1
def test_remote_cli_rejects_invalid_content_file_before_ssh(local_worker_pool, isolated_env, capsys):
    pool, target, workspace = local_worker_pool
    source = isolated_env / "invalid.txt"
    source.write_bytes(b"first\r\n\xff\r\n")
    remote = workspace / source.name
    assert cli_run([
        "write", "--target", target, "--path", str(remote), "--content-file", str(source), "--json",
    ], pool=pool) == ExitCode.USAGE_ERROR
    assert json.loads(capsys.readouterr().out)["error_code"] == "INVALID_ARGUMENTS"
    assert pool.pool_size() == 0
    assert not remote.exists()


@pytest.mark.tier0
@pytest.mark.parametrize("path", [
    "~/.ssh/id_fixture", "/home/example/.ssh/id_fixture", "/etc/./shadow", "//etc/gshadow",
    "/tmp/project/../.env", "/tmp/project/.aws/subdir/config",
])
def test_sensitive_path_is_blocked_locally(path, local_worker_pool, capsys):
    pool, _, _ = local_worker_pool
    assert DEFAULT_SENSITIVE_PATTERNS == rw_mod.DEFAULT_SENSITIVE_PATTERNS
    assert is_sensitive_rel_path(posixpath.normpath(path))
    assert rw_mod._is_sensitive_rel_path(posixpath.normpath(path))
    assert cli_run([
        "read", "--target", "tester@127.0.0.1:2222", "--path", path, "--json",
    ], pool=pool) == ExitCode.PRECONDITION_DENIED
    response = json.loads(capsys.readouterr().out)
    assert response["error_code"] == "sensitive_path_blocked"
    assert response["submission"] == "not_sent"
    assert pool.pool_size() == 0


@pytest.mark.tier1
def test_shipped_read_workers_check_resolved_paths(loopback_ssh, isolated_env, capsys):
    target = "tester@127.0.0.1:2222"
    spec = resolve_target(target)
    pool = ensure_rpc_pool()
    keys = isolated_env / ".ssh"
    keys.mkdir()
    dummy = keys / "id_fixture"
    dummy.write_bytes(b"disposable credential fixture\n")
    visible = isolated_env / "visible.txt"
    visible.symlink_to(dummy)

    for op in ("read", "read_bytes"):
        response = pool.call_builtin(spec, op, {"path": str(visible)})
        assert response.error_code == "sensitive_path_blocked"
        assert response.binary_data == b""
        assert not response.result
    assert cli_run(["read", "--target", target, "--path", str(visible), "--json"], pool=pool) == 10
    assert json.loads(capsys.readouterr().out)["error_code"] == "sensitive_path_blocked"
    with pytest.raises(RemoteError, match="sensitive path is blocked") as error:
        remote_read_bytes(spec, str(visible), pool=pool)
    assert error.value.code == "sensitive_path_blocked"

    workspace = isolated_env / "project"
    workspace.mkdir()
    outside = workspace / "outside.txt"
    outside.symlink_to(dummy)
    response = pool.call_builtin(spec, "read", {"path": str(outside), "root": str(workspace)})
    assert response.error_code == "path_escape"

    # The streaming request must check again if the path changes after the RPC.
    large = isolated_env / "large.txt"
    original = b"x" * (rw_mod.TIER_BYTES_THRESHOLD + 1)
    large.write_bytes(original)
    visible.unlink()
    visible.symlink_to(large)
    data, meta = remote_read_bytes(spec, str(visible), pool=pool)
    assert data == original and meta["transport"] == "artifact_stream"
    initial = pool.call_builtin(spec, "read_bytes", {"path": str(visible)})
    assert initial.ok and initial.result["needs_stream"]
    visible.unlink()
    visible.symlink_to(dummy)
    with ArtifactStream.open_ssh(spec) as stream, pytest.raises(RemoteError) as error:
        stream.pull_single_to_bytes(str(visible))
    assert error.value.code == "sensitive_path_blocked"


@pytest.mark.tier1
def test_remote_cli_commands_and_file_inputs(
    local_worker_pool: tuple[RpcConnectionPool, str, Path],
    isolated_env: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pool, target_str, workspace = local_worker_pool

    # 1. `validate --json` (local core contract validation without sleep(2))
    rc_val = cli_run(["validate", "--json"], pool=pool)
    out_val = json.loads(capsys.readouterr().out)
    assert rc_val == 0
    assert out_val["ok"] is True
    assert out_val["passed"] == out_val["total"] >= 4

    # 2. `auth status --json`
    rc_auth = cli_run(["auth", "status", "--json"], pool=pool)
    out_auth = json.loads(capsys.readouterr().out)
    assert rc_auth == 0
    assert isinstance(out_auth, dict)

    # 3. `probe <target> --json`
    rc_probe = cli_run(["probe", target_str, "--json"], pool=pool)
    out_probe = json.loads(capsys.readouterr().out)
    assert rc_probe == 0
    assert out_probe["status"] == "selected"

    # 4. `write --content-file` + `read --json` + `apply-patch --patch-file` + `artifact manifest`
    content_file = isolated_env / "body.txt"
    content_file.write_text("alpha\nbeta\n", encoding="utf-8")
    target_file = workspace / "cli_doc.txt"

    rc_w = cli_run(
        ["write", "--target", target_str, "--path", str(target_file), "--content-file", str(content_file), "--json"],
        pool=pool,
    )
    out_w = json.loads(capsys.readouterr().out)
    assert rc_w == 0 and out_w["is_error"] is False

    patch_file = isolated_env / "chg.patch"
    patch_file.write_text(
        "*** Begin Patch\n*** Update File: cli_doc.txt\n@@\n alpha\n-beta\n+BETA_CLI\n*** End Patch\n",
        encoding="utf-8",
    )
    rc_p = cli_run(["apply-patch", "--target", target_str, "--patch-file", str(patch_file), "--json"], pool=pool)
    out_p = json.loads(capsys.readouterr().out)
    assert rc_p == 0 and out_p["is_error"] is False

    rc_r = cli_run(["read", "--target", target_str, "--path", str(target_file), "--json"], pool=pool)
    out_r = json.loads(capsys.readouterr().out)
    assert rc_r == 0 and out_r["payload"]["content"] == "alpha\nBETA_CLI\n"

    rc_man = cli_run(["artifact", "manifest", "--target", target_str, "--remote-path", str(workspace), "--json"], pool=pool)
    out_man = json.loads(capsys.readouterr().out)
    assert rc_man == 0 and any(e["rel_path"] == "cli_doc.txt" for e in out_man["entries"])

    # 5. `bash` blocked destructive command maps cleanly to exit code 10 (PRECONDITION_DENIED)
    rc_deny = cli_run(["bash", "--target", target_str, "--command", "sudo reboot", "--json"], pool=pool)
    out_deny = json.loads(capsys.readouterr().out)
    assert rc_deny == int(ExitCode.PRECONDITION_DENIED)
    assert out_deny["is_error"] is True

    # 6. `--input-file` JSON payload support on `ls` + `glob` + `grep`.
    glob_json = isolated_env / "glob_req.json"
    glob_json.write_text(json.dumps({"target": target_str, "path": str(workspace), "pattern": "*.txt"}), encoding="utf-8")
    rc_gl = cli_run(["glob", "--input-file", str(glob_json), "--json"], pool=pool)
    out_gl = json.loads(capsys.readouterr().out)
    assert rc_gl == 0 and any(m["path"].endswith("cli_doc.txt") for m in out_gl["payload"]["matches"])
    in_json = isolated_env / "grep_req.json"
    in_json.write_text(
        json.dumps({"target": target_str, "path": str(workspace), "pattern": "BETA_CLI", "output_mode": "files_with_matches"}),
        encoding="utf-8",
    )
    rc_gr = cli_run(["grep", "--input-file", str(in_json), "--json"], pool=pool)
    out_gr = json.loads(capsys.readouterr().out)
    assert rc_gr == 0
    assert "cli_doc.txt" in out_gr["payload"]["files"]


@pytest.mark.tier1
@pytest.mark.skipif(os.name != "posix", reason="Uses the POSIX SSH loopback fixture")
def test_remote_cli_diagnose_connection_retries_without_mux(
    loopback_ssh: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    trace = loopback_ssh.with_name("ssh_stages")
    quoted_trace = shlex.quote(str(trace))
    loopback_ssh.write_bytes(
        (
            "#!/bin/sh\n"
            "for arg do\n"
            "    command=$arg\n"
            "    case \"$arg\" in\n"
            "        -v) verbose=yes ;;\n"
            "        ControlMaster=*) master=${arg#*=} ;;\n"
            "        ControlPath=*) control_path=${arg#*=} ;;\n"
            "        ControlPersist=*) persist=${arg#*=} ;;\n"
            "    esac\n"
            "done\n"
            '[ "$verbose" = yes ] || exit 2\n'
            'if [ "$master" = auto ] && [ -n "$control_path" ] && [ "$control_path" != none ]; then\n'
            f"    printf 'mux\\n' >> {quoted_trace}\n"
            "    printf 'mux_client_request_session: session request failed\\n' >&2\n"
            "    exit 255\n"
            "fi\n"
            '[ "$master" = no ] && [ "$control_path" = none ] && [ "$persist" = no ] || exit 2\n'
            f"printf 'direct\\n' >> {quoted_trace}\n"
            "printf 'debug1: Connection established.\\ndebug1: Authenticated to loopback.\\n' >&2\n"
            'exec /bin/sh -c "$command"\n'
        ).encode()
    )
    assert cli_run(["probe", "tester@127.0.0.1:2222", "--diagnose-connection", "--json"]) == int(ExitCode.OK)
    report = json.loads(capsys.readouterr().out)
    assert trace.read_text(encoding="utf-8").splitlines() == ["mux", "direct"]
    assert re.fullmatch(r"host-[0-9a-f]{12}:2222:tester:host", report["target_key"])
    assert report["stage1_mux_ok"] is False and report["stage2_direct_ok"] is True
    assert report["tcp_connected"] is True and report["authenticated"] is True
    assert report["diagnosis"] == "mux_stale_or_blocked_direct_ok"


@pytest.mark.tier1
def test_remote_cli_bash_propagates_nonzero_exit_in_text_mode_only(
    local_worker_pool,
    isolated_env: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pool, target, workspace = local_worker_pool
    _ = isolated_env

    rc_ok = cli_run(
        ["bash", "--target", target, "--cwd", str(workspace), "--command", "printf 'ok-line\\n'"],
        pool=pool,
    )
    cap_ok = capsys.readouterr()
    assert rc_ok == int(ExitCode.OK)
    assert cap_ok.out == "ok-line\n"
    assert cap_ok.err == ""

    rc_fail = cli_run(
        [
            "bash",
            "--target",
            target,
            "--cwd",
            str(workspace),
            "--command",
            "printf 'out-line\\n'; printf 'err-line\\n' >&2; exit 7",
        ],
        pool=pool,
    )
    cap_fail = capsys.readouterr()
    assert rc_fail == int(ExitCode.RUNTIME_ERROR)
    assert cap_fail.out == "out-line\n"
    assert cap_fail.err == "err-line\n"

    # `--json` preserves INV-REM-04: transport succeeded (rc=0) with remote exit_code=7 in payload.
    rc_json = cli_run(
        [
            "bash",
            "--target",
            target,
            "--cwd",
            str(workspace),
            "--json",
            "--command",
            "printf 'err-json\\n' >&2; exit 7",
        ],
        pool=pool,
    )
    cap_json = capsys.readouterr()
    assert rc_json == int(ExitCode.OK)
    assert cap_json.err == ""
    env = json.loads(cap_json.out)
    assert env["outcome"] == "succeeded"
    assert env["is_error"] is False
    assert env["exit_code"] == 0
    assert env["payload"]["exit_code"] == 7
    assert env["payload"]["stderr"] == "err-json\n"
