# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave-1 TRUE-RED business-guarding tests for platform, process, locks, io, and sqlite."""

from __future__ import annotations

import ast
import ctypes
import os
import subprocess
import sys
import tarfile
import threading
import time
import zipfile
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.core import io as core_io
from mindie_agent.core import locks, outcome, platform, process, sqlite

REPO_ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = REPO_ROOT / "mindie_agent" / "core"


# =============================================================================
# 1. core/platform.py — WSL2 deadlock, cmd-shim filter, mountinfo degrade, Win extended paths
# =============================================================================


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform != "linux", reason="WSL2 executable discovery uses Linux PATH semantics")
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

    results: list[Path | None] = []
    errors: list[BaseException] = []

    def _worker() -> None:
        try:
            for _ in range(5):
                results.append(platform.which_native("mytool", mountinfo_path=mountinfo))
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
@pytest.mark.skipif(sys.platform != "linux", reason="WSL2 executable discovery uses Linux PATH semantics")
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

    # Must skip the DrvFS npm cmd-shim and resolve the native Linux executable
    assert platform.which_native("codex", mountinfo_path=mountinfo) == native_codex
    assert platform.which_native("wincli", mountinfo_path=mountinfo) is None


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
    monkeypatch.setattr(platform, "current_platform", lambda: platform.PlatformKind.WIN32)

    short_path = r"C:\models\short.txt"
    assert platform.to_win_extended_path(short_path) == short_path

    long_drive = "C:\\models\\" + ("subdir\\" * 36) + "unit.md"
    assert len(long_drive) >= 240
    ext_drive = platform.to_win_extended_path(long_drive)
    assert ext_drive.startswith("\\\\?\\C:\\")
    # Idempotent if already prefixed
    assert platform.to_win_extended_path(ext_drive) == ext_drive

    long_unc = "\\\\fileserver\\share\\" + ("deep\\" * 46) + "unit.md"
    assert len(long_unc) >= 240
    ext_unc = platform.to_win_extended_path(long_unc)
    assert ext_unc.startswith("\\\\?\\UNC\\fileserver\\share\\")

    # Path budget check when LongPathsEnabled=0
    monkeypatch.setattr(platform, "is_win_long_paths_enabled", lambda: False)
    ok_short, msg_short = platform.check_win_path_budget(r"C:\ma")
    assert ok_short is True and msg_short is None
    ok_long, msg_long = platform.check_win_path_budget("C:\\" + ("x" * 120))
    assert ok_long is False and "MINDIE_DATA_HOME" in (msg_long or "")

    # Scoop git discovery on Win32 ([LOST-08])
    scoop_root = tmp_path / "scoop"
    scoop_git_dir = scoop_root / "apps" / "git" / "current" / "cmd"
    scoop_git_dir.mkdir(parents=True)
    fake_git = scoop_git_dir / "git.exe"
    fake_git.write_bytes(b"MZ" + b"\x00" * 64)

    monkeypatch.setenv("PATH", "")
    monkeypatch.setenv("PATHEXT", ".exe")
    monkeypatch.setenv("SCOOP", str(scoop_root))
    monkeypatch.delenv("ProgramFiles", raising=False)
    monkeypatch.delenv("ProgramFiles(x86)", raising=False)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    resolved_git = platform.resolve_git()
    assert resolved_git == fake_git


# =============================================================================
# 2. core/process.py — Win32 import safety & 65536 pipe buffer
# =============================================================================


@pytest.mark.tier1
def test_core_process_imports_cleanly_without_os_setsid_or_signal_sigkill() -> None:
    """RC2-WIN11-IMPORT-SETSID-001 / REQ-001 / REQ-040: process.py imports on Win32 without setsid/SIGKILL."""
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    script = (
        "import os, signal, sys\n"
        "sys.platform = 'win32'\n"
        "if hasattr(os, 'setsid'):\n"
        "    delattr(os, 'setsid')\n"
        "if hasattr(signal, 'SIGKILL'):\n"
        "    delattr(signal, 'SIGKILL')\n"
        "import mindie_agent.core.process as p\n"
        "assert p._DEFAULT_PDEATHSIG is None\n"
        "assert hasattr(p, 'run_owned') and hasattr(p, 'spawn_owned')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"process.py failed Win32-simulated import:\n{proc.stderr}"


@pytest.mark.tier0
def test_win32_make_pipe_requests_65536_byte_buffer() -> None:
    """PERF-003: _win32_make_pipe must pass nSize=65536 (not 0/4KiB) to CreatePipe."""
    captured_sizes: list[int] = []

    class _FakeKernel32:
        def CreatePipe(self, read_p: Any, write_p: Any, sa_p: Any, n_size: int) -> int:
            captured_sizes.append(int(n_size))
            return 1

        def SetHandleInformation(self, handle: Any, mask: int, flags: int) -> int:
            return 1

    process._win32_make_pipe(_FakeKernel32(), parent_reads=False)
    assert captured_sizes == [65536], f"Expected CreatePipe nSize=65536, got {captured_sizes}"


# =============================================================================
# 3. core/locks.py — bounded default, cancel_check, wait_ms, hook, PID sidecar, Win64 prototypes, MINDIE_INUSE_FD
# =============================================================================


@pytest.mark.tier1
def test_filelock_bounded_default_cancel_check_wait_ms_hook_and_pid_sidecar(
    tmp_path: Path,
) -> None:
    """DFX §1.3 / §3.5 / RTA-02: bounded FileLock, cancel_check, wait_ms, hook, <=16B <pid> sidecar."""
    assert locks.DEFAULT_LOCK_TIMEOUT_S == 10.0

    # AST dependency lock: core/locks.py MUST import ONLY {'outcome', 'platform'} from core.*
    tree = ast.parse((CORE_DIR / "locks.py").read_text(encoding="utf-8"))
    core_deps: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("mindie_agent.core."):
            core_deps.add(node.module.split(".")[2])
    assert core_deps == {"outcome", "platform"}, f"core/locks.py core deps violated: {core_deps}"

    lock_path = tmp_path / "resource.lock"
    hook_calls: list[tuple[str, float]] = []
    locks.register_lock_wait_hook(lambda key, ms: hook_calls.append((key, ms)))
    try:
        # 1. Exclusive lock writes <= 16 B `<pid>\n` sidecar
        with locks.FileLock(lock_path) as held:
            assert held.wait_ms >= 0.0
            raw = lock_path.read_bytes()
            assert len(raw) <= 16
            assert raw.splitlines()[0].decode("ascii").strip() == str(os.getpid())

            # 2. cancel_check aborts promptly while contended
            cancel_flag = False

            def _trigger_cancel() -> None:
                time.sleep(0.05)
                nonlocal cancel_flag
                cancel_flag = True

            t_cancel = threading.Thread(target=_trigger_cancel, daemon=True)
            t_cancel.start()
            t0 = time.monotonic()
            with (
                pytest.raises(outcome.LockContentionError) as cancel_exc,
                locks.FileLock(
                    lock_path,
                    cancel_check=lambda: cancel_flag,
                ),
            ):
                pass
            t_cancel.join(timeout=1.0)
            assert (time.monotonic() - t0) < 1.5
            assert cancel_exc.value.effect_state is outcome.EffectState.NOT_APPLIED
            assert cancel_exc.value.retryable is True

            # An explicit deadline bounds a competing acquisition.
            t1 = time.monotonic()
            with (
                pytest.raises(outcome.LockContentionError) as timeout_exc,
                locks.FileLock(lock_path, deadline=outcome.Deadline.from_timeout(0.12)),
            ):
                pass
            elapsed = time.monotonic() - t1
            assert 0.08 <= elapsed < 1.5
            assert str(os.getpid()) in str(timeout_exc.value)

        # 4. Contention wait_ms and hook observation when lock releases mid-wait
        holder = locks.FileLock(lock_path)
        holder.__enter__()

        def _release_soon() -> None:
            time.sleep(0.06)
            holder.close()

        t_rel = threading.Thread(target=_release_soon, daemon=True)
        t_rel.start()
        with locks.FileLock(lock_path, deadline=outcome.Deadline.from_timeout(2.0)) as waiter:
            assert waiter.wait_ms >= 30.0
        t_rel.join(timeout=1.0)
        assert any(ms >= 30.0 for _, ms in hook_calls)
    finally:
        locks.register_lock_wait_hook(None)


@pytest.mark.tier0
def test_win64_lockfileex_prototypes_use_c_void_p_handle() -> None:
    """PERF-017 / REQ-004: Win64 LockFileEx/UnlockFileEx declare explicit c_void_p argtypes."""

    class _DummyFn:
        argtypes: Any = None
        restype: Any = None

    class _DummyKernel32:
        def __init__(self) -> None:
            self.LockFileEx = _DummyFn()
            self.UnlockFileEx = _DummyFn()

    k32 = _DummyKernel32()
    locks._configure_win32_lock_prototypes(k32)
    assert k32.LockFileEx.argtypes == [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    assert k32.LockFileEx.restype is ctypes.c_int
    assert k32.UnlockFileEx.argtypes == [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    assert k32.UnlockFileEx.restype is ctypes.c_int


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
@pytest.mark.skipif(os.name == "nt", reason="POSIX Popen pipe transport")
def test_process_capture_reports_read_failure_after_child_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    start = subprocess.Popen

    class FailingPipe:
        def __init__(self, original):
            self.original = original
            self.read_prefix = False

        def read(self, size):
            if self.read_prefix:
                raise OSError("stdout read fault")
            self.read_prefix = True
            return self.original.read(min(size, 4))

        def close(self):
            self.original.close()

    def attach_fault(*args, **kwargs):
        child = start(*args, **kwargs)
        child.stdout = FailingPipe(child.stdout)
        return child

    monkeypatch.setattr(process.subprocess, "Popen", attach_fault)
    result = process.run_owned(process.ProcessSpec(
        (sys.executable, "-c", "import sys; sys.stdout.buffer.write(b'headtail')"),
        outcome.Deadline.from_timeout(5),
    ))
    assert result.exit_code == 0 and result.stdout == b"head"
    assert result.outcome is outcome.OutcomeState.FAILED
    assert result.stdout_truncated and not result.stderr_truncated and not result.timed_out
    assert result.output_errors == (("stdout", "OSError: stdout read fault"),)


@pytest.mark.tier1
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux procfs process signatures")
def test_pid_signature_preserves_boot_and_process_probe_failures(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    pid = 2**31 - 1
    proc = tmp_path / str(pid)
    proc.mkdir()
    stat_file = proc / "stat"
    boot_file = tmp_path / "boot_id"
    monkeypatch.setattr(process, "_LINUX_PROC_ROOT", tmp_path)
    monkeypatch.setattr(process, "_LINUX_BOOT_ID_PATH", boot_file)
    monkeypatch.setattr(process, "_BOOT_ID_CACHE", None)
    live = f"{pid} (command with a ) in name) S " + "0 " * 18 + "4027\n"
    stat_file.write_text(live, encoding="ascii")

    for missing_or_invalid in (None, "", "unknown"):
        if missing_or_invalid is not None:
            boot_file.write_text(missing_or_invalid, encoding="ascii")
        with pytest.raises(outcome.PreconditionError) as no_boot:
            process.process_start_signature(pid)
        assert no_boot.value.error_code == "BOOT_ID_UNAVAILABLE"
        cause = FileNotFoundError if missing_or_invalid is None else ValueError
        assert isinstance(no_boot.value.__cause__, cause)

    boot_id = "1e4d6715-1185-49ad-9521-948c010a6ec8"
    boot_file.write_text(boot_id, encoding="ascii")
    signature = process.process_start_signature(pid)
    assert signature.start_token == f"4027:{boot_id}"
    assert process.pid_is_alive(pid, expected_signature=signature)

    stat_file.write_text(f"{pid} (malformed) S\n", encoding="ascii")
    with pytest.raises(outcome.PreconditionError, match="Malformed") as bad_stat:
        process.pid_is_alive(pid, expected_signature=signature)
    assert bad_stat.value.error_code == "PROCESS_PROBE_UNAVAILABLE"
    stat_file.unlink()
    stat_file.mkdir()
    with pytest.raises(outcome.PreconditionError) as unreadable:
        process.pid_is_alive(pid)
    assert unreadable.value.error_code == "PROCESS_PROBE_UNAVAILABLE"
    assert isinstance(unreadable.value.__cause__, IsADirectoryError)
    stat_file.rmdir()

    stat_file.write_text(live.replace(") S ", ") Z "), encoding="ascii")
    assert not process.pid_is_alive(pid, expected_signature=signature)
    stat_file.unlink()
    assert not process.pid_is_alive(pid)

    with pytest.raises(outcome.PreconditionError) as hidden:
        process.pid_is_alive(os.getpid())
    assert hidden.value.error_code == "PROCESS_PROBE_UNAVAILABLE"
    assert isinstance(hidden.value.__cause__, FileNotFoundError)
