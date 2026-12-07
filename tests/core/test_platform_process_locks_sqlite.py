# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify cross-platform process, lock, file I/O, and SQLite behavior."""

from __future__ import annotations

import ast
import ctypes
import errno
import os
import shutil
import signal
import socket
import sqlite3
import sys
import tarfile
import threading
import time
import zipfile
from contextlib import ExitStack, closing, suppress
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from textwrap import dedent
from uuid import uuid4

import pytest
from mindie_agent.core import io as core_io
from mindie_agent.core import locks, outcome, platform, process, sqlite

REPO_ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = REPO_ROOT / "mindie_agent" / "core"
GIB = 1024**3
CHILD_TIMEOUT_S = 5.0


def _spawn_python(script: str, *paths: Path) -> process.OwnedProcess:
    return process.spawn_owned(process.SpawnSpec(
        (sys.executable, "-c", dedent(script), *map(str, paths)),
        cwd=REPO_ROOT,
    ))


def _wait_for_child_file(child: process.OwnedProcess, marker: Path) -> None:
    deadline = outcome.Deadline.from_timeout(CHILD_TIMEOUT_S)
    while not marker.is_file():
        assert child.poll() is None, f"Child exited before creating {marker.name}"
        assert not deadline.is_expired(), f"Child did not create {marker.name}"
        time.sleep(0.01)


@pytest.mark.tier0
@pytest.mark.parametrize(
    ("pressure_level", "swap_total_gib", "swap_used_hundredths_gib", "reason"),
    [
        pytest.param(1, 4, 329, None, id="normal-dynamic-swap"),
        pytest.param(2, 0, 0, "Local macOS kernel memory pressure is WARN (level 2)", id="warn-without-swap"),
        pytest.param(4, 4, 100, "Local macOS kernel memory pressure is CRITICAL (level 4)", id="critical"),
        pytest.param(
            1, 14, 1350, "Local macOS swap uses 84.4% of physical RAM (limit 80%)", id="swap-over-ram-limit",
        ),
    ],
)
def test_darwin_circuit_breaker_uses_ram_relative_swap_and_kernel_pressure(
    pressure_level: int,
    swap_total_gib: int,
    swap_used_hundredths_gib: int,
    reason: str | None,
) -> None:
    host = platform.PlatformKind.DARWIN
    total_ram = 16 * GIB
    swap_total = swap_total_gib * GIB
    swap_used = swap_used_hundredths_gib * GIB // 100
    swap = platform.LocalSwapUsage(
        total_bytes=swap_total,
        used_bytes=swap_used,
        free_bytes=swap_total - swap_used,
        used_pct=swap_used / total_ram * 100,
        platform=host,
        metric_kind="darwin_dynamic_swap",
        vm_pressure_level=pressure_level,
    )

    result = platform.check_local_ram_circuit_breaker(
        platform_override=host, memory_snapshot=(total_ram, 8 * GIB), swap_snapshot=swap,
    )
    assert result.ok is (reason is None)
    assert result.swap_saturated is (reason is not None)
    assert result.swap_metric_kind == "darwin_dynamic_swap"
    assert (result.swap_total_bytes, result.swap_used_bytes, result.swap_used_pct) == (swap_total, swap_used, swap.used_pct)
    assert result.vm_pressure_level == pressure_level
    assert result.remediation == (
        f"{reason}; offload to a remote Linux/Ascend server via '--target auto' or '--target <alias>'."
        if reason else None
    )


@pytest.mark.tier1
def test_local_swap_probe_uses_current_os() -> None:
    host = platform.current_platform()
    swap = platform.read_local_swap_usage()
    assert swap.platform is host

    if sys.platform == "darwin":
        assert host is platform.PlatformKind.DARWIN
        total_ram, available_ram = platform._read_darwin_memory()
        assert 0 <= available_ram <= total_ram
        assert 0 <= swap.used_bytes <= swap.total_bytes
        assert 0 <= swap.free_bytes <= swap.total_bytes
        assert swap.used_pct == pytest.approx(swap.used_bytes / total_ram * 100)
        assert swap.vm_pressure_level >= 0
        assert swap.metric_kind == "darwin_dynamic_swap"
    elif sys.platform == "win32":
        assert host is platform.PlatformKind.WIN32
        assert swap.metric_kind == "commit_charge"
        assert swap.commit_total_bytes > 0
        assert swap.commit_used_bytes + swap.commit_free_bytes == swap.commit_total_bytes
    else:
        assert host in (platform.PlatformKind.LINUX, platform.PlatformKind.WSL2)
        assert swap.metric_kind == "swap"
        assert swap.used_bytes + swap.free_bytes == swap.total_bytes
        expected_pct = round(swap.used_bytes / swap.total_bytes * 100, 2) if swap.total_bytes else 0
        assert swap.used_pct == expected_pct


@pytest.mark.tier1
@pytest.mark.parametrize(
    ("free_kib", "used_pct", "saturated"),
    [(734003, 82.5, True), (838861, 80.0, True), (851968, 79.69, False)],
)
def test_linux_fixed_swap_threshold(tmp_path: Path, free_kib: int, used_pct: float, saturated: bool) -> None:
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        f"MemTotal: 16777216 kB\nMemAvailable: 8388608 kB\nSwapTotal: 4194304 kB\nSwapFree: {free_kib} kB\n",
        encoding="ascii",
    )
    cgroup = tmp_path / "cgroup"
    cgroup.write_text("", encoding="ascii")

    host = platform.PlatformKind.LINUX
    result = platform.check_local_ram_circuit_breaker(
        platform_override=host, meminfo_path=meminfo, cgroup_path=cgroup,
        swap_snapshot=platform.read_local_swap_usage(plat=host, meminfo_path=meminfo),
    )
    assert (result.total_bytes, result.available_bytes) == (16 * GIB, 8 * GIB)
    assert result.ok is (not saturated)
    assert result.swap_saturated is saturated
    assert result.swap_metric_kind == "swap"
    assert result.swap_used_pct == used_pct


@pytest.mark.tier1
@pytest.mark.parametrize(("total", "available", "required", "saturated"), [
    (2048, 512, 2, False),
    (2048, 511, 2, True),
    (128, 32, 8, False),
    (128, 32, 9, True),
    (96, 31, 2, True),
])
def test_linux_swap_threshold_with_physical_headroom(
    tmp_path: Path, total: int, available: int, required: int, saturated: bool,
) -> None:
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        f"MemTotal: {total * GIB // 1024} kB\nMemAvailable: {available * GIB // 1024} kB\n"
        "SwapTotal: 4194304 kB\nSwapFree: 0 kB\n",
        encoding="ascii",
    )
    cgroup = tmp_path / "cgroup"
    cgroup.write_text("", encoding="ascii")

    host = platform.PlatformKind.LINUX
    result = platform.check_local_ram_circuit_breaker(
        min_available_bytes=required * GIB, platform_override=host, meminfo_path=meminfo, cgroup_path=cgroup,
        swap_snapshot=platform.read_local_swap_usage(plat=host, meminfo_path=meminfo),
    )
    assert result.swap_used_pct == 100.0
    assert result.swap_saturated is saturated
    assert result.ok is (not saturated)


@pytest.mark.tier1
@pytest.mark.skipif(os.name != "posix", reason="WSL mountinfo requires absolute POSIX paths")
def test_wsl2_which_native_double_call_and_concurrent_threads_no_deadlock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PERF-001 / RC2-WSL2-WHICH-DEADLOCK-001: 2nd cache-hit which_native on WSL2 must not deadlock."""
    bin_dir = tmp_path / "linux_bin"
    bin_dir.mkdir()
    tool = bin_dir / "mytool"
    tool.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    os.chmod(tool, 0o755)

    real_root = os.path.realpath(str(tmp_path))
    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_text(
        f"22 1 8:16 / {real_root} rw,relatime - ext4 /dev/sdb rw\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu-24.04")
    monkeypatch.setenv("PATH", str(bin_dir))
    host = platform.PlatformKind.WSL2

    results: list[Path | None] = []
    errors: list[BaseException] = []

    def _worker() -> None:
        try:
            for _ in range(5):
                results.append(platform.which_native("mytool", mountinfo_path=mountinfo, platform_override=host))
        except BaseException as exc:  # pragma: no cover - surfaced in main thread
            errors.append(exc)

    threads = [threading.Thread(target=_worker, daemon=True) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=2.0)

    alive = [t for t in threads if t.is_alive()]
    assert not alive, "which_native deadlocked on WSL2 cache-hit / concurrent mountinfo lookup!"
    assert not errors, f"Unexpected worker error: {errors!r}"
    assert len(results) == 20
    assert all(r == tool for r in results)


@pytest.mark.tier1
@pytest.mark.skipif(os.name != "posix", reason="WSL mountinfo requires absolute POSIX paths")
def test_wsl2_mnt_cmd_shim_crlf_and_exe_filtered_but_clean_posix_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[LOST-07]: Reject non-PE npm cmd-shim CRLF/.exe/cygpath scripts on WSL2 /mnt/<drive>."""
    drvfs_dir = tmp_path / "mnt_c_npm"
    drvfs_dir.mkdir()
    linux_dir = tmp_path / "usr_bin"
    linux_dir.mkdir()

    # npm cmd-shim with CRLF + cygpath / node.exe (NOT starting with MZ)
    npm_shim = drvfs_dir / "codex"
    npm_shim.write_bytes(
        b"#!/bin/sh\r\n"
        b'basedir=$(dirname "$(echo "$0" | sed -e \'s,\\\\,/,g\')")\r\n'
        b'case `uname` in *CYGWIN*|*MINGW*) basedir=`cygpath -w "$basedir"`;; esac\r\n'
        b'"$basedir/node.exe" "$basedir/node_modules/codex/bin.js" "$@"\r\n'
    )
    os.chmod(npm_shim, 0o755)

    # Windows drive-letter batch/shell shim without CRLF
    win_drive_shim = drvfs_dir / "wincli"
    win_drive_shim.write_bytes(b'#!/bin/sh\nexec "C:\\Program Files\\tool\\bin.exe" "$@"\n')
    os.chmod(win_drive_shim, 0o755)

    # Real native Linux binary later on PATH
    native_codex = linux_dir / "codex"
    native_codex.write_text("#!/bin/sh\necho native\n", encoding="utf-8")
    os.chmod(native_codex, 0o755)

    real_drvfs = os.path.realpath(str(drvfs_dir))
    real_linux = os.path.realpath(str(linux_dir))
    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_text(
        f"22 1 8:16 / {real_linux} rw,relatime - ext4 /dev/sdb rw\n"
        f"23 1 0:44 / {real_drvfs} rw,noatime - 9p drvfs rw\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu-24.04")
    monkeypatch.setenv("PATH", f"{drvfs_dir}{os.pathsep}{linux_dir}")

    assert platform.is_wsl_windows_shim(npm_shim) is True
    assert platform.is_wsl_windows_shim(win_drive_shim) is True
    assert platform.is_wsl_windows_shim(native_codex) is False

    host = platform.PlatformKind.WSL2
    assert platform.which_native("codex", mountinfo_path=mountinfo, platform_override=host) == native_codex
    assert platform.which_native("wincli", mountinfo_path=mountinfo, platform_override=host) is None

    db_path = drvfs_dir / "state" / "ledger.sqlite3"
    with pytest.raises(outcome.DrvFSUnsupportedError):
        sqlite.open_database(db_path, mountinfo_path=mountinfo)
    assert not db_path.parent.exists()


@pytest.mark.tier1
@pytest.mark.parametrize("metadata", [None, "", "invalid record", "22 1 8:1 / /unrelated rw - ext4 none rw"])
def test_wsl_unknown_mount_denies_writable_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, metadata: str | None,
) -> None:
    monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu")
    mountinfo = tmp_path / "mountinfo"
    if metadata is not None:
        mountinfo.write_text(metadata, encoding="utf-8")
    db_path = tmp_path / "state" / "ledger.sqlite3"
    with pytest.raises(platform.PlatformProbeError) as unavailable:
        sqlite.open_database(db_path, mountinfo_path=mountinfo)
    assert unavailable.value.error_code == "WSL_MOUNT_TYPE_UNKNOWN"
    cause = FileNotFoundError if metadata is None else ValueError
    assert isinstance(unavailable.value.__cause__, cause)
    assert not db_path.parent.exists()


@pytest.mark.tier0
def test_to_win_extended_path_and_budget_and_scoop_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RC2-WIN11-KB-MAXPATH-006 / Swarm E §3.2: extended-length path >=240 chars and Scoop git."""
    host = platform.PlatformKind.WIN32

    short_path = r"C:\models\short.txt"
    assert platform.to_win_extended_path(short_path, platform_override=host) == short_path

    long_drive = "C:\\models\\" + ("subdir\\" * 36) + "unit.md"
    assert len(long_drive) >= 240
    ext_drive = platform.to_win_extended_path(long_drive, platform_override=host)
    assert ext_drive.startswith("\\\\?\\C:\\")
    # Idempotent if already prefixed
    assert platform.to_win_extended_path(ext_drive, platform_override=host) == ext_drive

    long_unc = "\\\\fileserver\\share\\" + ("deep\\" * 46) + "unit.md"
    assert len(long_unc) >= 240
    ext_unc = platform.to_win_extended_path(long_unc, platform_override=host)
    assert ext_unc.startswith("\\\\?\\UNC\\fileserver\\share\\")

    # Path budget check when LongPathsEnabled=0
    ok_short, msg_short = platform.check_win_path_budget(
        r"C:\ma", platform_override=host, long_paths_enabled=False,
    )
    assert ok_short is True and msg_short is None
    ok_long, msg_long = platform.check_win_path_budget(
        "C:\\" + ("x" * 120), platform_override=host, long_paths_enabled=False,
    )
    assert ok_long is False and "MINDIE_DATA_HOME" in (msg_long or "")

    # Scoop git discovery on Win32 ([LOST-08])
    scoop_root = tmp_path / "scoop"
    scoop_git_dir = scoop_root / "apps" / "git" / "current" / "cmd"
    scoop_git_dir.mkdir(parents=True)
    scoop_git = scoop_git_dir / "git.exe"
    shutil.copyfile(sys.executable, scoop_git)

    monkeypatch.setenv("PATH", "")
    monkeypatch.setenv("PATHEXT", ".exe")
    monkeypatch.setenv("SCOOP", str(scoop_root))
    monkeypatch.delenv("ProgramFiles", raising=False)
    monkeypatch.delenv("ProgramFiles(x86)", raising=False)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    assert platform.resolve_git(platform_override=host) == scoop_git


@pytest.mark.tier1
@pytest.mark.parametrize("capture_limit", [4096, 256 * 1024])
def test_owned_python_process_round_trips_binary_input(capture_limit: int) -> None:
    script = """
        import signal
        import sys
        from mindie_agent.core import process

        expected = signal.SIGKILL if sys.platform == "linux" else None
        assert process.SpawnSpec(("python",)).pdeathsig == expected
        sys.stdout.buffer.write(sys.stdin.buffer.read())
        sys.stderr.buffer.write(b"child diagnostic")
    """
    payload = bytes(range(256)) * 512
    result = process.run_owned(process.ProcessSpec(
        (sys.executable, "-c", dedent(script)),
        outcome.Deadline.from_timeout(CHILD_TIMEOUT_S),
        cwd=REPO_ROOT,
        stdin_bytes=payload,
        max_capture_bytes=capture_limit,
    ))
    assert result.exit_code == 0, result.stderr
    assert result.outcome is outcome.OutcomeState.SUCCEEDED
    assert result.stdout == payload[:capture_limit]
    assert result.stderr == b"child diagnostic"
    assert result.stdout_truncated is (capture_limit < len(payload))
    assert not result.stderr_truncated
    assert result.output_errors == ()


@pytest.mark.tier0
@pytest.mark.skipif(sys.platform != "win32", reason="Requires native CreatePipe handles")
@pytest.mark.parametrize("parent_reads", [False, True])
def test_win32_make_pipe_buffer_and_handle_inheritance(parent_reads: bool) -> None:
    kernel32 = process._load_win32_kernel32()
    read_handle, write_handle = process._win32_make_pipe(kernel32, parent_reads=parent_reads)
    try:
        get_pipe_info = kernel32.GetNamedPipeInfo
        get_pipe_info.argtypes = [ctypes.c_void_p, *([ctypes.POINTER(ctypes.c_uint32)] * 4)]
        get_pipe_info.restype = ctypes.c_int
        buffer_size = ctypes.c_uint32()
        assert get_pipe_info(read_handle, None, ctypes.byref(buffer_size), None, None)
        assert buffer_size.value >= 65536

        get_flags = kernel32.GetHandleInformation
        get_flags.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        get_flags.restype = ctypes.c_int
        for handle, inherits in ((read_handle, not parent_reads), (write_handle, parent_reads)):
            flags = ctypes.c_uint32()
            assert get_flags(handle, ctypes.byref(flags))
            assert bool(flags.value & 1) is inherits
    finally:
        process._win32_close_handle(kernel32, read_handle)
        process._win32_close_handle(kernel32, write_handle)


@pytest.mark.tier0
def test_filelock_default_and_core_dependencies() -> None:
    assert locks.DEFAULT_LOCK_TIMEOUT_S == 10.0
    tree = ast.parse((CORE_DIR / "locks.py").read_text(encoding="utf-8"))
    core_deps = {
        node.module.split(".")[2]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("mindie_agent.core.")
    }
    assert core_deps == {"outcome", "platform"}


@pytest.fixture
def drvfs_mount() -> Path:
    mount = Path("/mnt/c")
    if not mount.is_dir() or not platform.is_wsl_drvfs(mount):
        pytest.skip("Requires a WSL DrvFS mount at /mnt/c")
    return mount


@pytest.mark.tier1
@pytest.mark.parametrize(("entrypoint", "generation"), [
    ("FileLock", False),
    ("try_singleflight_lock", False),
    ("try_acquire_existing_file_lock", False),
    ("acquire_generation_lease", True),
    ("try_acquire_generation_retirement_lease", True),
    ("is_generation_in_use", True),
])
def test_locks_reject_drvfs_before_opening(
    drvfs_mount: Path, entrypoint: str, generation: bool,
) -> None:
    slot = drvfs_mount / f"mindie-lock-test-{uuid4().hex}"
    lock_path = slot / (".inuse" if generation else "resource.lock")
    target = lock_path.parent if generation else lock_path

    try:
        with pytest.raises(outcome.DrvFSUnsupportedError) as denied, ExitStack() as stack:
            result = getattr(locks, entrypoint)(target)
            if result is not None and entrypoint != "is_generation_in_use":
                stack.enter_context(result)
        assert denied.value.error_code == "DRVFS_UNSUPPORTED"
        assert denied.value.path == lock_path
        assert denied.value.mount_fs == "drvfs"
        assert not slot.exists()
    finally:
        if slot.exists():
            shutil.rmtree(slot)


@pytest.mark.tier1
def test_generation_lease_rejects_drvfs_before_adopting_inherited_fd(
    tmp_path: Path, drvfs_mount: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    existing = drvfs_mount / "Windows" / "System32" / "cmd.exe"
    assert existing.is_file(), f"Expected Windows cmd.exe on DrvFS mount: {existing}"
    inuse_path = tmp_path / ".inuse"
    inuse_path.symlink_to(existing)
    with inuse_path.open("rb") as marker:
        monkeypatch.setenv("MINDIE_INUSE_FD", str(marker.fileno()))
        with pytest.raises(outcome.DrvFSUnsupportedError) as denied:
            locks.acquire_generation_lease(tmp_path, inheritable=True)
        assert denied.value.error_code == "DRVFS_UNSUPPORTED"
        assert not os.get_inheritable(marker.fileno())


@pytest.mark.tier1
def test_filelock_reports_cross_process_contention_and_wait_time(tmp_path: Path) -> None:
    lock_path = tmp_path / "resource.lock"
    ready = tmp_path / "ready"
    script = """
        import os
        import sys
        from mindie_agent.core.io import atomic_write_text
        from mindie_agent.core.locks import FileLock

        with FileLock(sys.argv[1]):
            atomic_write_text(sys.argv[2], str(os.getpid()))
            assert sys.stdin.buffer.read(1) == b"x"
    """
    hook_calls: list[tuple[str, float]] = []
    locks.register_lock_wait_hook(lambda key, ms: hook_calls.append((key, ms)))
    try:
        with _spawn_python(script, lock_path, ready) as holder:
            _wait_for_child_file(holder, ready)
            assert holder.stdin is not None
            # A Windows venv can launch the interpreter in a separate process.
            holder_pid = int(core_io.read_text_utf8(ready))
            assert process.pid_is_alive(holder_pid)
            raw = lock_path.read_bytes()
            assert len(raw) <= 16
            assert int(raw) == holder_pid
            assert locks.try_singleflight_lock(lock_path) is None

            started = time.monotonic()
            with (
                pytest.raises(outcome.LockContentionError, match="Cancelled") as cancelled,
                locks.FileLock(lock_path, cancel_check=lambda: time.monotonic() - started >= 0.05),
            ):
                pytest.fail("acquired a lock held by another process")
            assert time.monotonic() - started < 1.5
            assert cancelled.value.effect_state is outcome.EffectState.NOT_APPLIED
            assert cancelled.value.retryable is True
            assert cancelled.value.holder_pid == holder_pid

            waiter = locks.FileLock(lock_path, deadline=outcome.Deadline.from_timeout(0.12))
            started = time.monotonic()
            with pytest.raises(outcome.LockContentionError, match="Timed out") as timed_out, waiter:
                pytest.fail("acquired a lock held by another process")
            assert 0.08 <= time.monotonic() - started < 1.5
            assert timed_out.value.error_code == "LOCK_DEFERRED"
            assert timed_out.value.exit_code == 11
            assert f"(holder_pid={holder_pid})" in str(timed_out.value)
            assert timed_out.value.holder_pid == holder_pid
            assert waiter.wait_ms >= 80
            assert (str(lock_path), waiter.wait_ms) in hook_calls

            checks = 0

            def release_after_contention() -> bool:
                nonlocal checks
                checks += 1
                if checks == 4:
                    holder.stdin.write(b"x")
                    holder.stdin.flush()
                return False

            with locks.FileLock(
                lock_path,
                deadline=outcome.Deadline.from_timeout(2.0),
                cancel_check=release_after_contention,
            ) as held:
                assert int(lock_path.read_bytes().splitlines()[0]) == os.getpid()
                assert held.wait_ms >= 30
                assert (str(lock_path), held.wait_ms) in hook_calls
            assert holder.wait(timeout=CHILD_TIMEOUT_S) == 0
    finally:
        locks.register_lock_wait_hook(None)


@pytest.mark.tier0
@pytest.mark.skipif(sys.platform != "win32", reason="Requires native LockFileEx and UnlockFileEx")
def test_win32_lock_prototypes_use_pointer_sized_handles() -> None:
    kernel32 = locks._get_win32_kernel32()
    assert kernel32.LockFileEx.argtypes == [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
    ]
    assert kernel32.LockFileEx.restype is ctypes.c_int
    assert kernel32.UnlockFileEx.argtypes == [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
    ]
    assert kernel32.UnlockFileEx.restype is ctypes.c_int


@pytest.mark.tier0
@pytest.mark.parametrize("winerror", [1, 50])
def test_win32_lock_classifies_unsupported_backends(winerror: int) -> None:
    with pytest.raises(locks.LockBackendUnsupportedError) as failure:
        locks._classify_win32_lock_error(winerror, nonblocking=True)
    assert failure.value.error_code == "LOCK_BACKEND_UNSUPPORTED"
    assert failure.value.exit_code == 10
    assert failure.value.winerror == winerror
    assert "--data-home" in failure.value.remediation and "MINDIE_DATA_HOME" in failure.value.remediation


@pytest.mark.tier0
@pytest.mark.parametrize("winerror", [5, 997])
def test_win32_lock_classifies_unexpected_errors(winerror: int) -> None:
    with pytest.raises(OSError) as failure:
        locks._classify_win32_lock_error(winerror, nonblocking=True)
    if sys.platform == "win32":
        assert failure.value.winerror == winerror
    else:
        assert failure.value.errno == errno.EIO


@pytest.mark.tier0
@pytest.mark.skipif(sys.platform != "win32", reason="UnlockFileEx reports an already unlocked byte range")
@pytest.mark.parametrize("generation", [False, True])
def test_win32_unlock_error_surfaces_and_closes_owning_descriptor(tmp_path: Path, generation: bool) -> None:
    with ExitStack() as stack:
        if generation:
            held = stack.enter_context(locks.acquire_generation_lease(tmp_path))
            fd = held.fd
        else:
            held = stack.enter_context(locks.FileLock(tmp_path / "update.lock"))
            fd = held._fd
        assert fd is not None
        locks._os_unlock_fd(fd, generation=generation)
        with pytest.raises(OSError) as failure:
            held.close()
        assert failure.value.winerror == 158  # ERROR_NOT_LOCKED
        with pytest.raises(OSError) as closed:
            os.fstat(fd)
        assert closed.value.errno == errno.EBADF


@pytest.mark.tier1
def test_acquire_generation_lease_adopts_mindie_inuse_fd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DFX §1.3: acquire_generation_lease adopts valid MINDIE_INUSE_FD referring to slot/.inuse."""
    slot_dir = tmp_path / "slot-v2"
    slot_dir.mkdir()
    initial = locks.acquire_generation_lease(slot_dir, inheritable=True)
    monkeypatch.setenv("MINDIE_INUSE_FD", str(initial.fd))
    adopted = locks.acquire_generation_lease(slot_dir)
    try:
        assert adopted.fd == initial.fd
        assert locks.is_generation_in_use(slot_dir) is True
    finally:
        adopted.close()
    assert locks.is_generation_in_use(slot_dir) is False


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform != "win32", reason="Requires native LockFileEx byte-range contention")
@pytest.mark.parametrize("offset", [0, 0x7FFF0000], ids=["launcher", "legacy-core"])
def test_win32_generation_retirement_detects_existing_lease_ranges(tmp_path: Path, offset: int) -> None:
    ready = tmp_path / "ready"
    script = f"""
        import ctypes
        import msvcrt
        import sys
        from pathlib import Path
        from mindie_agent.core.locks import _get_win32_kernel32, _WinOverlapped

        with open(sys.argv[1], "wb") as marker:
            handle = msvcrt.get_osfhandle(marker.fileno())
            overlapped = _WinOverlapped(Offset={offset})
            kernel32 = _get_win32_kernel32()
            if not kernel32.LockFileEx(handle, 1, 0, 1, 0, ctypes.byref(overlapped)):
                raise ctypes.WinError(ctypes.get_last_error())
            Path(sys.argv[2]).touch()
            assert sys.stdin.buffer.read(1) == b"x"
    """
    with _spawn_python(script, tmp_path / ".inuse", ready) as holder:
        _wait_for_child_file(holder, ready)
        assert locks.is_generation_in_use(tmp_path)
        assert locks.try_acquire_generation_retirement_lease(tmp_path) is None
        assert holder.stdin is not None
        holder.stdin.write(b"x")
        holder.stdin.flush()
        assert holder.wait(timeout=CHILD_TIMEOUT_S) == 0

    assert not locks.is_generation_in_use(tmp_path)
    retirement = locks.try_acquire_generation_retirement_lease(tmp_path)
    assert retirement is not None
    with retirement, pytest.raises(outcome.LockContentionError):
        locks.acquire_generation_lease(tmp_path)


# =============================================================================
# 4. core/io.py — transparent to_win_extended_path wiring
# =============================================================================


@pytest.mark.tier1
def test_core_io_reads_extracts_and_retires_deep_paths(tmp_path: Path) -> None:
    working = tmp_path.joinpath(*(["long-directory-component"] * 13))
    assert len(str(working)) > 260

    f1 = working / "alpha.bin"
    core_io.atomic_write_bytes(f1, b"hello-bytes")
    assert core_io.safe_read_bounded(f1, root=working, max_bytes=64).data == b"hello-bytes"

    f2 = working / "beta.txt"
    core_io.atomic_write_text(f2, "hello-text")

    res = core_io.safe_read_bounded(f2, root=working, max_bytes=1024, compute_sha256=True)
    assert res.data == b"hello-text" and res.sha256 == sha256(b"hello-text").hexdigest()

    # 2. safe_extract_archive (both ZIP and TAR)
    zip_path = tmp_path / "bundle.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("nested/item.txt", "zip-body")
    out_zip = core_io.safe_extract_archive(zip_path, working / "unzipped")
    assert len(out_zip) == 1 and core_io.read_text_utf8(out_zip[0]) == "zip-body"

    tar_path = tmp_path / "bundle.tar.gz"
    src_file = tmp_path / "src_tar.txt"
    src_file.write_text("tar-body", encoding="utf-8")
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(src_file, arcname="deep/tar_item.txt")
    out_tar = core_io.safe_extract_archive(tar_path, working / "untarred")
    assert len(out_tar) == 1 and core_io.read_text_utf8(out_tar[0]) == "tar-body"

    # 3. retire_to_trash & sweep_trash
    slot = working / "old-slot"
    core_io.atomic_write_text(slot / "marker.txt", "old")
    trash = working / ".trash"
    retired = core_io.retire_to_trash(slot, trash)
    assert not Path(platform.to_win_extended_path(slot)).exists()
    assert core_io.read_text_utf8(retired / "marker.txt") == "old"

    swept = core_io.sweep_trash(trash)
    assert swept == 1
    assert not Path(platform.to_win_extended_path(retired)).exists()


# =============================================================================
# 5. core/sqlite.py — WAL size bounds & cancel_token progress_handler
# =============================================================================


@pytest.mark.tier1
def test_sqlite_wal_bounds_and_cancel_token_interrupts_heavy_query(tmp_path: Path) -> None:
    """PERF-025 & DFX §3.5: PRAGMA wal_autocheckpoint=1000, journal_size_limit=64MiB, cancel_token."""
    db_path = tmp_path / "state.sqlite3"
    token = process.new_cancellation_token()
    conn = sqlite.open_database(db_path, cancel_token=token)
    assert conn and db_path.is_file()
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        assert conn.execute("PRAGMA busy_timeout").fetchone() == (5000,)
        wal_auto = conn.execute("PRAGMA wal_autocheckpoint;").fetchone()[0]
        journal_limit = conn.execute("PRAGMA journal_size_limit;").fetchone()[0]
        assert wal_auto == 1000
        assert journal_limit == 67_108_864

        def _cancel_soon() -> None:
            time.sleep(0.05)
            token.cancel("user_cancelled")

        t = threading.Thread(target=_cancel_soon, daemon=True)
        t.start()
        t0 = time.monotonic()
        with pytest.raises(TimeoutError, match="cancel"):
            conn.execute(
                "WITH RECURSIVE cnt(x) AS (VALUES(1) UNION ALL SELECT x+1 FROM cnt WHERE x < 100000000) "
                "SELECT sum(x) FROM cnt;"
            ).fetchone()
        t.join(timeout=1.0)
        assert (time.monotonic() - t0) < 3.0
    finally:
        conn.close()


@pytest.mark.tier1
def test_sqlite_wal_readers_and_writer_deadline_under_cross_process_contention(tmp_path: Path) -> None:
    db_path = tmp_path / "state.sqlite3"
    ready = tmp_path / "ready"
    script = """
        import sys
        from contextlib import closing
        from pathlib import Path
        from mindie_agent.core.sqlite import open_database, transaction

        with closing(open_database(sys.argv[1])) as conn:
            conn.execute("CREATE TABLE entries (id INTEGER PRIMARY KEY)")
            conn.execute("INSERT INTO entries VALUES (1)")
            with transaction(conn):
                conn.execute("INSERT INTO entries VALUES (2)")
                Path(sys.argv[2]).touch()
                assert sys.stdin.buffer.read(1) == b"x"
    """
    with _spawn_python(script, db_path, ready) as writer:
        _wait_for_child_file(writer, ready)
        assert writer.stdin is not None
        assert db_path.with_suffix(".sqlite3-wal").is_file()
        conn = sqlite.open_database(db_path)
        assert conn is not None
        with closing(conn):
            assert conn.execute("PRAGMA journal_mode").fetchone() == ("wal",)
            assert conn.execute("SELECT id FROM entries").fetchall() == [(1,)]

            started = time.monotonic()
            deadline = outcome.Deadline.from_timeout(0.20)
            with (
                pytest.raises(TimeoutError, match="interrupted by deadline") as blocked,
                sqlite.transaction(conn, deadline=deadline),
            ):
                pytest.fail("began a write while another process held the WAL writer lock")
            assert time.monotonic() - started < 2.0
            assert isinstance(blocked.value.__cause__, sqlite3.OperationalError)
            assert blocked.value.__cause__.sqlite_errorcode == sqlite3.SQLITE_BUSY
            assert not conn.in_transaction

            writer.stdin.write(b"x")
            writer.stdin.flush()
            assert writer.wait(timeout=CHILD_TIMEOUT_S) == 0
            with sqlite.transaction(conn):
                conn.execute("INSERT INTO entries VALUES (3)")
            assert conn.execute("SELECT id FROM entries ORDER BY id").fetchall() == [(1,), (2,), (3,)]


@pytest.mark.tier1
def test_invalid_generation_lease_cannot_be_reported_as_unused(tmp_path: Path) -> None:
    slot = tmp_path / "generation"
    slot.mkdir()
    assert locks.is_generation_in_use(slot) is False
    (slot / ".inuse").mkdir()
    with pytest.raises(outcome.PreconditionError) as failure:
        locks.is_generation_in_use(slot)
    assert failure.value.error_code == "GENERATION_LEASE_PROBE_UNAVAILABLE"
    assert isinstance(failure.value.__cause__, OSError)
    assert (slot / ".inuse").is_dir()


@pytest.mark.tier1
def test_process_capture_preserves_child_output_when_pipe_closes_during_drain() -> None:
    script = "import sys; sys.stdout.buffer.write(b'head')"
    with _spawn_python(script) as child:
        stream = child.stdout
        assert stream is not None
        capture = process.BoundedPipeCapture()
        reader = threading.Thread(
            target=capture.drain_stream,
            args=(stream, 1024),
            kwargs={"consume_chunk": lambda _chunk: stream.close()},
            daemon=True,
        )
        reader.start()
        reader.join(timeout=CHILD_TIMEOUT_S)
        assert not reader.is_alive()
        assert child.wait(timeout=CHILD_TIMEOUT_S) == 0

        assert process.finalize_pipe_capture(capture, reader) == (b"head", True)
        assert isinstance(capture.read_error, ValueError)
        assert process._pipe_read_errors(capture, process.BoundedPipeCapture()) == (
            ("stdout", f"ValueError: {capture.read_error}"),
        )


@pytest.mark.tier1
def test_linux_signature_parser_preserves_boot_and_stat_probe_failures(tmp_path: Path) -> None:
    pid = os.getpid()
    proc = tmp_path / str(pid)
    proc.mkdir()
    stat_file = proc / "stat"
    boot_file = tmp_path / "boot_id"
    live = f"{pid} (command with a ) in name) S " + "0 " * 18 + "4027\n"
    stat_file.write_text(live, encoding="ascii")

    for missing_or_invalid in (None, "", "unknown"):
        if missing_or_invalid is not None:
            boot_file.write_text(missing_or_invalid, encoding="ascii")
        with pytest.raises(outcome.PreconditionError) as no_boot:
            process._linux_signature(pid, proc_root=tmp_path, boot_id_path=boot_file)
        assert no_boot.value.error_code == "BOOT_ID_UNAVAILABLE"
        cause = FileNotFoundError if missing_or_invalid is None else ValueError
        assert isinstance(no_boot.value.__cause__, cause)

    boot_id = "1e4d6715-1185-49ad-9521-948c010a6ec8"
    boot_file.write_text(boot_id, encoding="ascii")
    signature, alive = process._linux_signature(pid, proc_root=tmp_path, boot_id_path=boot_file)
    assert alive and signature is not None
    assert signature.start_token == f"4027:{boot_id}"

    stat_file.write_text(f"{pid} (malformed) S\n", encoding="ascii")
    with pytest.raises(outcome.PreconditionError, match="Malformed") as bad_stat:
        process._linux_signature(pid, proc_root=tmp_path, boot_id_path=boot_file)
    assert bad_stat.value.error_code == "PROCESS_PROBE_UNAVAILABLE"

    stat_file.unlink()
    stat_file.mkdir()
    with pytest.raises(outcome.PreconditionError) as unreadable:
        process._linux_signature(pid, proc_root=tmp_path, boot_id_path=boot_file)
    assert unreadable.value.error_code == "PROCESS_PROBE_UNAVAILABLE"
    assert isinstance(unreadable.value.__cause__, (IsADirectoryError, PermissionError))
    stat_file.rmdir()

    stat_file.write_text(live.replace(") S ", ") Z "), encoding="ascii")
    assert process._linux_signature(pid, proc_root=tmp_path, boot_id_path=boot_file) == (None, False)


@pytest.mark.tier1
def test_process_signature_distinguishes_live_and_exited_child() -> None:
    script = "import sys; sys.stdin.buffer.read(1)"
    with _spawn_python(script) as child:
        signature = process.process_start_signature(child.pid)
        assert signature is not None
        assert signature.pid == child.pid
        assert signature.platform is platform.current_platform()
        assert process.pid_start_token(child.pid) == signature.start_token
        assert process.pid_is_alive(child.pid, expected_signature=signature)
        assert not process.pid_is_alive(
            child.pid, expected_signature=replace(signature, start_token=signature.start_token + "-stale"),
        )

        assert child.stdin is not None
        child.stdin.close()
        assert child.wait(timeout=CHILD_TIMEOUT_S) == 0
        assert not process.pid_is_alive(child.pid, expected_signature=signature)
        assert process.process_start_signature(child.pid) is None


@pytest.mark.tier0
def test_atomic_replace_failure_cleans_temp_and_preserves_target(tmp_path: Path) -> None:
    target = tmp_path / "progress"
    target.mkdir()
    marker = target / "marker.txt"
    marker.write_text("previous contents", encoding="utf-8")

    with pytest.raises(OSError):
        core_io.atomic_write_text(target, "new contents", win32_ntfs=False)
    assert list(tmp_path.iterdir()) == [target]
    assert core_io.read_text_utf8(marker) == "previous contents"
    with pytest.raises(FileNotFoundError):
        core_io.read_text_utf8(tmp_path / "missing.txt")


def _hold_win32_file_without_sharing(stack: ExitStack, target: Path) -> None:
    kernel32 = process._load_win32_kernel32()
    handle = kernel32.CreateFileW(
        platform.to_win_extended_path(target), 0x80000000, 0, None, 3, 0x80, None,
    )
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    stack.callback(process._win32_close_handle, kernel32, handle)


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform != "win32", reason="Requires native Windows file sharing and CRT open errors")
@pytest.mark.parametrize("operation", ["read", "replace"])
def test_win32_io_retries_real_sharing_failure_then_succeeds(tmp_path: Path, operation: str) -> None:
    target = tmp_path / "progress.txt"
    target.write_text("original", encoding="utf-8")

    with ExitStack() as sharing_lock:
        _hold_win32_file_without_sharing(sharing_lock, target)
        errors: list[PermissionError] = []

        def read(path: Path) -> str:
            try:
                return path.read_text(encoding="utf-8")
            except PermissionError as exc:
                errors.append(exc)
                sharing_lock.close()
                raise

        def atomic_replace(source: str, destination: str) -> None:
            try:
                os.replace(source, destination)
            except PermissionError as exc:
                errors.append(exc)
                sharing_lock.close()
                raise

        if operation == "read":
            assert core_io.read_text_utf8(target, read_fn=read) == "original"
            assert len(errors) == 1
            assert errors[0].errno == errno.EACCES
            assert getattr(errors[0], "winerror", None) is None
        else:
            core_io.atomic_write_text(target, "updated", replace_fn=atomic_replace)
            assert len(errors) == 1
            assert errors[0].winerror in {5, 32, 33}
            assert target.read_text(encoding="utf-8") == "updated"

    assert list(tmp_path.iterdir()) == [target]


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform != "win32", reason="Requires native Windows file sharing and CRT open errors")
def test_win32_io_exhausts_retry_budget_and_preserves_target(tmp_path: Path) -> None:
    target = tmp_path / "progress.txt"
    target.write_text("original", encoding="utf-8")

    with ExitStack() as sharing_lock:
        _hold_win32_file_without_sharing(sharing_lock, target)
        budget = 0.06
        started = time.monotonic()
        with pytest.raises(PermissionError) as read_failure:
            core_io.read_text_utf8(target, retry_budget_s=budget)
        assert read_failure.value.errno == errno.EACCES
        assert getattr(read_failure.value, "winerror", None) is None
        assert budget <= time.monotonic() - started < 1.5

        started = time.monotonic()
        with pytest.raises(PermissionError):
            core_io.atomic_write_text(target, "updated", retry_budget_s=budget)
        assert budget <= time.monotonic() - started < 1.5
        assert list(tmp_path.iterdir()) == [target]

    assert target.read_text(encoding="utf-8") == "original"


@pytest.mark.tier0
def test_core_has_no_pep765_control_flow_in_finally() -> None:
    def _find_pep765(node: ast.AST, *, in_loop: bool) -> list[tuple[int, str]]:
        hits: list[tuple[int, str]] = []
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                continue
            if isinstance(child, ast.Return):
                hits.append((child.lineno, "return"))
                continue
            if isinstance(child, (ast.Break, ast.Continue)) and not in_loop:
                hits.append((child.lineno, type(child).__name__.lower()))
                continue
            next_in_loop = in_loop or isinstance(child, (ast.For, ast.AsyncFor, ast.While))
            hits.extend(_find_pep765(child, in_loop=next_in_loop))
        return hits

    repo_pkg = Path(__file__).resolve().parents[2] / "mindie_agent"
    violations: list[str] = []
    for py_file in sorted(repo_pkg.rglob("*.py")):
        source_text = py_file.read_text(encoding="utf-8")
        if "finally" not in source_text:
            continue
        tree = ast.parse(source_text, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Try, getattr(ast, "TryStar", ast.Try))) and node.finalbody:
                for stmt in node.finalbody:
                    if isinstance(stmt, ast.Return):
                        violations.append(f"{py_file.relative_to(repo_pkg)}:{stmt.lineno}: return in finally")
                    elif isinstance(stmt, (ast.Break, ast.Continue)):
                        violations.append(
                            f"{py_file.relative_to(repo_pkg)}:{stmt.lineno}: {type(stmt).__name__.lower()} in finally"
                        )
                    else:
                        for lineno, kind in _find_pep765(
                            stmt, in_loop=isinstance(stmt, (ast.For, ast.AsyncFor, ast.While))
                        ):
                            violations.append(f"{py_file.relative_to(repo_pkg)}:{lineno}: {kind} in finally")
    assert violations == [], f"PEP 765 control flow in finally blocks found: {violations}"

@pytest.mark.tier0
def test_stdin_stream_preserves_socket_write_timeout() -> None:
    sender, receiver = socket.socketpair()
    with sender, receiver:
        sender.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        sender.settimeout(0.05)
        with sender.makefile("wb", buffering=0) as stream:
            with pytest.raises(TimeoutError):
                process._write_stdin_stream(stream, b"x" * (1024 * 1024))
            assert stream.closed


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform != "linux", reason="Linux PR_SET_PDEATHSIG orphan-zero check")
def test_host_safety_p0_run_owned_linux_kills_child_within_2s_on_parent_sigkill(tmp_path: Path) -> None:
    pid_file = tmp_path / "grandchild.pid"
    grandchild_code = """
        import os
        import sys
        import time
        from pathlib import Path

        pid_file = Path(sys.argv[1])
        staging = pid_file.with_suffix(".tmp")
        staging.write_text(str(os.getpid()), encoding="ascii")
        staging.replace(pid_file)
        time.sleep(60)
    """
    parent_code = f"""
        import sys
        from mindie_agent.core.outcome import Deadline
        from mindie_agent.core.process import ProcessSpec, run_owned

        run_owned(ProcessSpec(
            (sys.executable, "-c", {dedent(grandchild_code)!r}, sys.argv[1]),
            Deadline.from_timeout(30),
        ))
    """
    with _spawn_python(parent_code, pid_file) as parent:
        grandchild: process.ProcessStartSignature | None = None
        try:
            _wait_for_child_file(parent, pid_file)
            grandchild = process.process_start_signature(int(pid_file.read_text(encoding="ascii")))
            assert grandchild is not None

            parent.send_signal(signal.SIGKILL)
            assert parent.wait(timeout=2.0) == -signal.SIGKILL

            deadline = outcome.Deadline.from_timeout(2.0)
            while process.pid_is_alive(grandchild.pid, expected_signature=grandchild):
                assert not deadline.is_expired(), "Grandchild survived its parent's SIGKILL"
                time.sleep(0.02)
        finally:
            if grandchild is not None and process.pid_is_alive(grandchild.pid, expected_signature=grandchild):
                with suppress(ProcessLookupError):
                    os.kill(grandchild.pid, signal.SIGKILL)


@pytest.mark.tier0
def test_host_safety_p0_profiler_explicit_jobs_bounded() -> None:
    """HOST-SAFETY-P0: explicit profiler --jobs cannot spawn unbounded thread bombs."""
    from mindie_agent.profiler.analyze import analyze_windows, inventory

    assert inventory._resolve_jobs(10_000, 4) == 4
    assert inventory._resolve_jobs(10_000, 500) == 64
    assert analyze_windows._resolve_jobs(10_000, 3) == 3
    assert analyze_windows._resolve_jobs(10_000, 500) == 64


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform != "linux", reason="Requires the Linux pidfd_open syscall")
def test_linux_raw_pidfd_detects_live_child_hidden_from_procfs(tmp_path: Path) -> None:
    script = "import sys; sys.stdin.buffer.read(1)"
    with _spawn_python(script) as child:
        # None selects the real libc syscall even if Python exposes os.pidfd_open.
        fd = process._open_linux_pidfd(child.pid, pidfd_open_fn=None)
        os.close(fd)
        with pytest.raises(outcome.PreconditionError) as hidden:
            process._linux_signature(child.pid, proc_root=tmp_path, pidfd_open_fn=None)
        assert hidden.value.error_code == "PROCESS_PROBE_UNAVAILABLE"
        assert isinstance(hidden.value.__cause__, FileNotFoundError)

        assert child.stdin is not None
        child.stdin.close()
        assert child.wait(timeout=CHILD_TIMEOUT_S) == 0
        assert process._linux_signature(child.pid, proc_root=tmp_path, pidfd_open_fn=None) == (None, False)


@pytest.mark.tier0
def test_win32_build_cmdline_batbadbut_and_env_path(tmp_path: Path) -> None:
    """CVE-2024-24576: batch shims quote cmd.exe metachars, reject unsafe chars, and honor env PATH."""
    shim_dir = tmp_path / "bin"
    shim_dir.mkdir()
    shim = shim_dir / "tool.cmd"
    shim.write_text("@echo off\r\n", encoding="ascii")

    env = {
        "PATH": str(shim_dir),
        "PATHEXT": os.pathsep.join((".com", ".exe", ".bat", ".cmd")),
        "COMSPEC": "cmd.exe",
    }
    assert platform.which_native("tool", platform_override=platform.PlatformKind.WIN32, env=env) == shim
    assert platform.which_native(str(shim_dir / "tool"), platform_override=platform.PlatformKind.WIN32, env=env) == shim

    cmdline = process._win32_build_cmdline([str(shim), "a&echo PWNED", "c|d", "x>y", "dir\\"], env)
    assert cmdline.startswith('cmd.exe /d /s /c "')
    assert '"a&echo PWNED"' in cmdline
    assert '"c|d"' in cmdline
    assert '"x>y"' in cmdline
    assert '"dir\\\\"' in cmdline

    for bad in ('a"&calc.exe', "%COMSPEC%", "a!b", "a\nb", "a\rb", "a\x00b"):
        with pytest.raises(ValueError, match="unsafe cmd.exe character"):
            process._win32_build_cmdline([str(shim), bad], env)


@pytest.mark.tier0
def test_generation_lease_direct_construction_closes_idempotently(tmp_path: Path) -> None:
    """Direct GenerationLease construction closes FD once and stays idempotent on repeat close()."""
    inuse = tmp_path / ".inuse"
    fd = os.open(inuse, os.O_CREAT | os.O_RDWR, 0o600)
    assert locks._os_lock_fd(fd, shared=True, nonblocking=True, generation=True) is True
    lease = locks.GenerationLease(slot_dir=tmp_path, inuse_path=inuse, fd=fd)
    lease.close()
    lease.close()
    with pytest.raises(OSError):
        os.fstat(fd)


@pytest.mark.tier0
def test_generation_lease_sequential_fd_reuse_closes_second_lease(tmp_path: Path) -> None:
    """Sequential leases on the same slot reusing the same FD number must both release cleanly."""
    slot = tmp_path / "slot-fd-reuse"
    slot.mkdir()
    first = locks.acquire_generation_lease(slot)
    first.close()
    second = locks.acquire_generation_lease(slot)
    second.close()
    assert first.inuse_path == second.inuse_path
    with pytest.raises(OSError):
        os.fstat(second.fd)
    assert locks.is_generation_in_use(slot) is False
