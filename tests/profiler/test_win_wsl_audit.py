# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression tests for Windows CP936/CREATE_NO_WINDOW, WSL2 native lookup, and TimeoutError honesty."""
from __future__ import annotations

import ast
import errno
import inspect
import io
import os
import shutil
import signal
import sqlite3
import sys
import tarfile
import time
from contextlib import closing
from pathlib import Path
from textwrap import dedent

import pytest
from mindie_agent.core import platform, process
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, SpawnSpec, run_owned, spawn_owned
from mindie_agent.profiler.abi import kernel_inventory
from mindie_agent.profiler.capture import native_capture_shm
from mindie_agent.profiler.sources import _host_exec, atomic_io, storage_locks
from mindie_agent.profiler.sources.errors import ProfilerLockTimeoutError, ProfilerUsageError
from tests.profiler import vllm_online_evidence


def _function_ast(path: str, name: str) -> ast.FunctionDef:
    return next(
        node for node in ast.parse(Path(path).read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def _executable(path: Path) -> Path:
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def test_normalize_git_repo_arg_strips_only_safe_extended_prefixes() -> None:
    drive = r"\\?\C:\Work\张三\repo"
    unc = r"\\?\UNC\server\share\repo"
    expected = (r"C:\Work\张三\repo", r"\\server\share\repo") if os.name == "nt" else (drive, unc)
    assert _host_exec.normalize_git_repo_arg(drive) == expected[0]
    assert _host_exec.normalize_git_repo_arg(unc) == expected[1]
    for unsafe in (
        r"\\?\Volume{01234567-89ab-cdef-0123-456789abcdef}\repo",
        r"\\?\C:\Work\张三\repo.",
        r"\\?\C:\trusted.\repo",
        r"\\?\C:\trusted \repo",
        r"\\?\C:\dir\NUL\repo",
        r"\\?\C:\dir\..\repo",
        r"\\?\C:\dir/sub\repo",
    ):
        assert _host_exec.normalize_git_repo_arg(unsafe) == unsafe
    assert _host_exec._valid_win32_components(["Work", "张三", "repo"]) is True
    assert _host_exec._valid_win32_components(["server", "share", "aux.txt"]) is False
    assert _host_exec._valid_win32_components(["dir", "..", "repo"]) is False


def test_utf8_python_env_overrides_inherited_cp936() -> None:
    inherited = {"PYTHONIOENCODING": "cp936", "PYTHONUTF8": "0"}
    env = _host_exec.utf8_python_env(inherited)
    assert env["PYTHONUTF8"] == "1"
    assert env["PYTHONIOENCODING"] == "utf-8"
    assert inherited == {"PYTHONIOENCODING": "cp936", "PYTHONUTF8": "0"}
    outcome = run_owned(ProcessSpec(
        argv=(sys.executable, "-c",
              "import sys; print(sys.flags.utf8_mode); print(sys.stdout.encoding); print('昇腾算子分析')"),
        env_overrides=tuple(env.items()),
        deadline=Deadline.from_timeout(5.0),
    ))
    assert outcome.exit_code == 0
    assert outcome.stdout.decode("utf-8").splitlines() == ["1", "utf-8", "昇腾算子分析"]


@pytest.mark.skipif(os.name == "nt", reason="POSIX symlink and PATH semantics")
def test_host_exec_explicit_relpath_symlink_dotdot_and_pe_edge_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ext4_root = tmp_path / "ext4"
    ext4_sub = ext4_root / "sub"
    decoy_bin = ext4_root / "bin"
    drv_dir = tmp_path / "mnt_c"
    ext4_sub.mkdir(parents=True)
    decoy_bin.mkdir()
    (drv_dir / "nested").mkdir(parents=True)
    decoy_git = _executable(decoy_bin / "git")
    link = ext4_sub / "escape"
    link.symlink_to(drv_dir / "nested", target_is_directory=True)

    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_text(
        "30 1 8:1 / / rw,relatime - ext4 /dev/sdb rw\n"
        f"40 30 0:35 / {drv_dir.resolve()} rw,noatime - 9p drvfs rw,aname=drvfs\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("WSL_DISTRO_NAME", "test-distro")
    escaped = f"{link}/../tool"
    assert _host_exec._strict_realpath(escaped) == str(drv_dir / "tool")
    assert platform.is_wsl_drvfs(escaped, mountinfo_path=mountinfo) is True
    assert platform.is_wsl_drvfs(decoy_git, mountinfo_path=mountinfo) is False
    assert _host_exec.which_native("git", path=str(decoy_bin)) == str(decoy_git)
    assert _host_exec.which_native("git", path=f"{link}/../bin") is None

    large_pe = tmp_path / "large_pe"
    buf = bytearray(0x1400)
    buf[0:2] = b"MZ"
    buf[0x3C:0x40] = (0x1200).to_bytes(4, "little")
    buf[0x1200:0x1204] = b"PE\x00\x00"
    large_pe.write_bytes(buf)
    assert _host_exec.is_pe_executable(large_pe) is True
    large_pe.write_bytes(buf[:0x1200])
    assert _host_exec.is_pe_executable(large_pe) is False

    cwd_dir = tmp_path / "cwd"
    cwd_dir.mkdir()
    _executable(cwd_dir / "git")
    _executable(cwd_dir / "gcc")
    monkeypatch.chdir(cwd_dir)
    monkeypatch.setenv("PATH", "")
    assert _host_exec.which_native("./gcc") == "./gcc"
    assert _host_exec.which_native("git") is None
    assert _host_exec.which_native("git", path=".") == str(cwd_dir / "git")
    monkeypatch.delenv("PATH", raising=False)
    assert _host_exec.which_native("git") == shutil.which("git", path=os.defpath)


def test_which_native_skips_pe_and_preserves_timeout_on_posix_and_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    pe_dir = tmp_path / "Windows tools"
    pe_dir.mkdir()
    git_exe = pe_dir / "git.exe"
    pe_bytes = bytearray(128)
    pe_bytes[0:2] = b"MZ"
    pe_bytes[0x3C:0x40] = (64).to_bytes(4, "little")
    pe_bytes[64:68] = b"PE\x00\x00"
    git_exe.write_bytes(pe_bytes)
    monkeypatch.setenv("PATHEXT", ".COM;.EXE;.BAT;.CMD")

    assert _host_exec._which_windows("git", path=f'"{pe_dir}"') == str(git_exe)
    assert _host_exec._which_windows("git", path="") is None
    if sys.platform == "win32":
        assert _host_exec.which_native("git", path=f'"{pe_dir}"') == str(git_exe)
    else:
        lin_dir = tmp_path / "native_bin"
        lin_dir.mkdir()
        native_git = _executable(lin_dir / "git")
        pe_git = pe_dir / "git"
        pe_git.write_bytes(pe_bytes)
        pe_git.chmod(0o755)
        assert _host_exec.which_native("git", path=os.pathsep.join(map(str, (pe_dir, lin_dir)))) == str(native_git)
        assert _host_exec.which_native("git", path=str(pe_dir)) is None
        assert _host_exec.which_native(str(pe_git)) is None
        assert _host_exec.which_native("git.exe", path=str(pe_dir)) is None

    probe = _function_ast(_host_exec.__file__, "_is_regular_file")
    stat_probe = next(node for node in probe.body if isinstance(node, ast.Try))
    assert [ast.unparse(handler.type) for handler in stat_probe.handlers] == ["TimeoutError", "OSError"]
    assert isinstance(stat_probe.handlers[0].body[0], ast.Raise)


def test_terminate_process_group_reaps_parent_and_child(tmp_path: Path) -> None:
    ready = tmp_path / "child.pid"
    code = (
        "import pathlib, subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        "pathlib.Path(sys.argv[1]).write_text(str(child.pid), encoding='ascii')\n"
        "time.sleep(30)\n"
    )
    with _host_exec.popen_subprocess(
        [sys.executable, "-c", code, str(ready)],
        new_process_group=True,
        **({"start_new_session": True} if os.name != "nt" else {}),
    ) as parent:
        cleanup_needed = True
        try:
            until = time.monotonic() + 5.0
            while time.monotonic() < until and (not ready.is_file() or ready.stat().st_size == 0):
                time.sleep(0.01)
            child_pid = int(ready.read_text(encoding="ascii"))
            assert parent.poll() is None
            assert process.pid_is_alive(child_pid)
            receipt = vllm_online_evidence.terminate_process_group(parent, grace_s=3.0, kill_timeout_s=3.0)
            cleanup_needed = False
            assert receipt["term_sent"] is True
            assert receipt["cleanup_error"] is None
            assert receipt["pid"] == parent.pid
            assert receipt["exit_code"] is not None
            assert receipt["exit_code"] == parent.poll()
            if os.name != "nt":
                assert receipt["exit_code"] == -signal.SIGTERM
            else:
                assert receipt["kill_sent"] is True
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and process.pid_is_alive(child_pid):
                time.sleep(0.02)
            assert not process.pid_is_alive(child_pid)
        finally:
            if cleanup_needed:
                vllm_online_evidence.terminate_process_group(parent, grace_s=1.0, kill_timeout_s=1.0)


def test_capture_shm_controller_lock_cleanup_on_unlock_timeout(tmp_path: Path) -> None:
    shm_file = tmp_path / "capture.shm"
    lock_path = tmp_path / ".capture.shm.ctl.lock"
    with native_capture_shm.CaptureShmSession(
        shm_file, create=True, unlink_on_close=True, exclusive_controller=True,
    ) as session:
        key = str(shm_file.resolve())
        assert key in native_capture_shm._ACTIVE_CONTROLLERS
        assert lock_path.is_file()
        data_fd, lock_fd = session._fd, session._ctl_lock_fd
        assert data_fd is not None and lock_fd is not None
        code = (
            "import sys\n"
            "from mindie_agent.profiler.sources.storage_locks import exclusive_lock\n"
            "with exclusive_lock(sys.argv[1], timeout_s=0.1, require_os=True):\n"
            "    print('unexpected controller lock acquisition')\n"
        )
        probe = run_owned(ProcessSpec(
            argv=(sys.executable, "-B", "-c", code, str(lock_path)),
            cwd=Path(__file__).resolve().parents[2], deadline=Deadline.from_timeout(5.0),
        ))
        assert probe.exit_code == 1
        assert b"ProfilerLockTimeoutError: timed out" in probe.stderr
        assert probe.stdout == b""
        with pytest.raises(ProfilerUsageError, match="already has an active controller"):
            native_capture_shm.CaptureShmSession(
                shm_file, create=False, unlink_on_close=False, exclusive_controller=True,
            )
    for fd in (data_fd, lock_fd):
        with pytest.raises(OSError) as error:
            os.fstat(fd)
        assert error.value.errno == errno.EBADF
    assert key not in native_capture_shm._ACTIVE_CONTROLLERS
    assert not shm_file.exists()
    assert not lock_path.exists()

    with native_capture_shm.CaptureShmSession(
        shm_file, create=True, unlink_on_close=True, exclusive_controller=True,
    ) as replacement:
        assert replacement.view.header.magic == native_capture_shm.MINDIE_CAPTURE_MAGIC

    release = ast.parse(dedent(inspect.getsource(native_capture_shm.CaptureShmSession._release_controller_lock)))
    unlocked = next(
        node for node in ast.walk(release)
        if isinstance(node, ast.Try) and ast.unparse(node.body[0]) == "unlock_fd(lfd)"
    )
    assert ast.unparse(unlocked.finalbody[0]) == "close_lock_fd(lfd)"
    cleanup = release.body[0].body[0]
    assert isinstance(cleanup, ast.Try)
    assert "_ACTIVE_CONTROLLERS.discard(self._ctl_lock_key)" in ast.unparse(cleanup.finalbody[0])


@pytest.mark.skipif(os.name == "nt", reason="Cross-process contention test uses POSIX flock")
def test_controller_open_failure_rolls_back_registration_after_os_contention(tmp_path: Path) -> None:
    path = tmp_path / "capture.shm"
    lock = tmp_path / ".capture.shm.ctl.lock"
    ready = tmp_path / "held"
    command = (
        sys.executable, "-c",
        "import fcntl, pathlib, sys\n"
        "with open(sys.argv[1], 'wb') as handle:\n"
        "    fcntl.flock(handle, fcntl.LOCK_EX)\n"
        "    pathlib.Path(sys.argv[2]).touch()\n"
        "    sys.stdin.read()\n",
        str(lock), str(ready),
    )
    with spawn_owned(SpawnSpec(argv=command)) as child:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not ready.is_file():
            time.sleep(0.01)
        assert ready.is_file()
        with pytest.raises(ProfilerUsageError, match="already has an active controller"):
            native_capture_shm.CaptureShmSession(path, create=True, unlink_on_close=True, exclusive_controller=True)
        assert str(path.resolve()) not in native_capture_shm._ACTIVE_CONTROLLERS
        assert not path.exists()
        with (
            pytest.raises(ProfilerLockTimeoutError, match="timed out"),
            storage_locks.exclusive_lock(lock, timeout_s=0.05, require_os=True),
        ):
            pytest.fail("acquired a controller lock held by another process")
        assert child.stdin is not None
        child.stdin.close()
        assert child.wait(timeout=5) == 0
    with native_capture_shm.CaptureShmSession(path, create=True, unlink_on_close=True, exclusive_controller=True):
        assert path.is_file()


def _write_archive(path: Path, *, first_row: str) -> None:
    header = "Device_id,Name,Type,Start Time(us),Duration(us),Stream Id,Task Id,Context Id\n"
    with tarfile.open(path, "w:gz") as archive:
        for name, row in {
            "rank_0/kernel_details.csv": first_row,
            "rank_1/kernel_details.csv": "1,Add,Vector,20.0,3.0,1,2,1\n",
        }.items():
            payload = (header + row).encode("utf-8")
            member = tarfile.TarInfo(name)
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))


def test_kernel_inventory_invalidates_archive_before_propagating_timeout(tmp_path: Path) -> None:
    archive = tmp_path / "sample.tar.gz"
    out_dir = tmp_path / "out"
    manifest = {
        "roots": [str(archive)],
        "contexts": [{
            "prefix": str(tmp_path),
            "context": {"hardware_key": "Ascend950", "environment_key": "csv-fixture", "split": "unassigned"},
        }],
    }
    first_row = "0,MatMulV2,MatMul,10.0,5.0,1,1,1\n"
    _write_archive(archive, first_row=first_row)
    baseline = kernel_inventory.build_inventory(manifest, out_dir, timeout_s=5.0)
    assert baseline["failures"] == []
    assert baseline["source_actions"] == {"completed": 2, "reused": 0}
    members = {"rank_0/kernel_details.csv", "rank_1/kernel_details.csv"}
    with closing(sqlite3.connect(out_dir / "kernels.sqlite")) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        assert dict(conn.execute("SELECT member, status FROM sources")) == dict.fromkeys(members, "completed")
        assert conn.execute("SELECT COUNT(*) FROM events").fetchone() == (2,)
        assert conn.execute("SELECT COUNT(*) FROM costs").fetchone() == (2,)

        # The header-only first member finishes before the deadline check on
        # the second member's first row. The whole archive must be invalidated.
        _write_archive(archive, first_row="")
        failed = kernel_inventory.build_inventory(manifest, out_dir, timeout_s=0.0)
        reason = "kernel inventory: source exceeded 0s"
        assert failed["failures"] == [{"source": str(archive), "error": reason}]
        assert failed["source_actions"] == {"completed": 1, "reused": 0}
        assert dict(conn.execute("SELECT member, status FROM sources")) == dict.fromkeys(members, "failed")
        assert conn.execute("SELECT DISTINCT error FROM sources").fetchall() == [(reason,)]
        assert conn.execute("SELECT COUNT(*) FROM costs").fetchone() == (0,)
        assert conn.execute("SELECT COUNT(*) FROM events").fetchone() == (0,)
        assert conn.execute("SELECT COUNT(*) FROM event_sources").fetchone() == (0,)
        _write_archive(archive, first_row=first_row)
        recovered = kernel_inventory.build_inventory(manifest, out_dir, timeout_s=5.0)
        assert recovered["source_actions"] == {"completed": 2, "reused": 0}
        assert recovered["failures"] == []
        assert conn.execute("SELECT COUNT(*) FROM costs").fetchone() == (2,)

    # The CSV budget reports ProfilerQueryError. Filesystem TimeoutError must
    # instead escape build_inventory after the same archive-wide cleanup.
    inventory = _function_ast(kernel_inventory.__file__, "build_inventory")
    timeout_handler = next(
        node for node in ast.walk(inventory)
        if isinstance(node, ast.ExceptHandler) and ast.unparse(node.type) == "TimeoutError"
    )
    cleanup, reraised = timeout_handler.body
    assert ast.unparse(cleanup) == "_invalidate_source_archive(connection, path, str(exc))"
    assert isinstance(reraised, ast.Raise) and reraised.exc is None


def test_atomic_io_purges_recycled_committed_inodes_and_handles_nt_branches(tmp_path: Path) -> None:
    target = tmp_path / "index.json"
    installed: list[tuple[int, int]] = []
    assert atomic_io.safe_write_bytes(target, b'{"v":1}\n', installed_out=installed) is True
    assert installed == [atomic_io.inode_of(target)]
    assert atomic_io.safe_write_bytes(target, b'{"v":2}\n', protected=set(installed)) is False
    assert atomic_io.read_regular_bytes(target) == b'{"v":1}\n'
    assert atomic_io.safe_write_bytes(target, b'{"v":2}\n') is True
    assert atomic_io.read_regular_bytes(target) == b'{"v":2}\n'
    assert atomic_io.inode_of(target) != installed[0]

    anchor, relative = atomic_io._anchor_for(tmp_path)
    assert anchor.joinpath(*relative) == tmp_path
    link = tmp_path / "linked.json"
    atomic_io._link_nofollow(target, link)
    assert os.path.samefile(target, link)
    assert atomic_io.read_regular_bytes(link) == b'{"v":2}\n'

    publish = _function_ast(atomic_io.__file__, "safe_write_bytes")
    sole_link = next(
        node for node in ast.walk(publish)
        if isinstance(node, ast.If) and ast.unparse(node.test) == "temp_info.st_nlink == 1"
    )
    assert "_COMMITTED_INODES.discard(temp_inode)" in ast.unparse(sole_link)
    assert "protected_set.discard(temp_inode)" in ast.unparse(sole_link)
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.tier1
@pytest.mark.skipif(os.name == "nt", reason="POSIX directory symlinks without elevated Windows privileges")
def test_bug91_atomic_io_anchors_darwin_system_symlinks_while_blocking_child_symlinks(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "repro.py"
    assert atomic_io.safe_write_bytes(target, b"print('ok')\n") is True
    assert atomic_io.read_regular_bytes(target) == b"print('ok')\n"
    outside = tmp_path / "outside"
    outside.mkdir()
    evil = tmp_path / "evil_sym"
    evil.symlink_to(outside, target_is_directory=True)
    assert atomic_io.validate_directory(evil) is False
    assert atomic_io.safe_write_bytes(evil / "escaped.py", b"bad\n") is False
    assert not (outside / "escaped.py").exists()

    if sys.platform == "darwin":
        assert atomic_io._anchor_for(Path("/var/folders/ab/cd/T/tmp99/sub")) == (
            Path("/var"), ("folders", "ab", "cd", "T", "tmp99", "sub"),
        )
        assert atomic_io._anchor_for(Path("/etc/mindie/sub")) == (Path("/etc"), ("mindie", "sub"))
        assert atomic_io.validate_directory(Path("/var"), forbidden=(Path("/var"),)) is False
    else:
        # Linux anchors /tmp explicitly, including when pytest puts tmp_path there.
        temp = Path("/tmp")
        assert atomic_io._anchor_for(temp / "nested") == (temp, ("nested",))
        assert atomic_io._anchor_for(Path("/var/mindie/sub")) == (Path("/"), ("var", "mindie", "sub"))
        anchor = temp if evil.is_relative_to(temp) else Path("/")
        assert atomic_io._anchor_for(evil) == (anchor, evil.relative_to(anchor).parts)
