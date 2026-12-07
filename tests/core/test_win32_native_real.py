# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Native Windows process and storage regressions, plus the WSL2 storage guard."""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import time
from contextlib import closing
from ctypes import wintypes
from pathlib import Path
from shutil import rmtree
from textwrap import dedent
from uuid import uuid4

import pytest
from mindie_agent.core import process
from mindie_agent.core import sqlite as core_sqlite
from mindie_agent.core.locks import FileLock
from mindie_agent.core.outcome import Deadline, DrvFSUnsupportedError
from mindie_agent.core.platform import is_wsl_drvfs

pytestmark = pytest.mark.tier1


def _run_python(
    script: str, *args: str, cwd: Path | None = None, env: tuple[tuple[str, str], ...] = (),
) -> bytes:
    result = process.run_owned(
        process.ProcessSpec(
            argv=(sys.executable, "-c", dedent(script), *args),
            deadline=Deadline.from_timeout(10),
            cwd=cwd,
            env_overrides=env,
        ),
    )
    assert result.exit_code == 0 and not result.timed_out, (result.stdout, result.stderr)
    return result.stdout


@pytest.mark.skipif(sys.platform != "win32", reason="Requires native Windows Job Objects")
def test_win32_job_kills_child_and_grandchildren_after_abrupt_parent_termination(tmp_path: Path) -> None:
    import _winapi

    child_code = dedent("""
        import json
        import os
        import subprocess
        import sys
        import time
        from pathlib import Path

        children = [
            subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            for _ in range(2)
        ]
        ready = Path(sys.argv[1])
        staging = ready.with_suffix(".tmp")
        staging.write_text(json.dumps([os.getpid(), *(p.pid for p in children)]), encoding="utf-8")
        staging.replace(ready)
        time.sleep(30)
    """)
    launcher_code = dedent("""
        import sys
        import time
        from mindie_agent.core.process import SpawnSpec, spawn_owned

        child = spawn_owned(SpawnSpec(argv=(sys.executable, "-c", *sys.argv[1:])))
        time.sleep(30)
    """)
    ready = tmp_path / "descendants.json"
    # Give the launcher no job of its own so only its child's job can reap the descendants.
    with process.spawn_owned(
        process.SpawnSpec(
            argv=(sys.executable, "-c", launcher_code, child_code, str(ready)),
            kill_tree=False,
        ),
    ) as launcher:
        deadline = Deadline.from_timeout(10)
        while not ready.is_file():
            assert launcher.poll() is None, "Launcher exited before its descendants were ready"
            assert not deadline.is_expired(), "Descendants did not report their PIDs"
            time.sleep(0.01)

        pids = json.loads(ready.read_text(encoding="utf-8"))
        assert len(set(pids)) == 3
        process_terminate = 0x0001
        handles: dict[int, int] = {}
        try:
            for pid in pids:
                handle = _winapi.OpenProcess(_winapi.SYNCHRONIZE | process_terminate, False, pid)
                handles[pid] = handle
                assert _winapi.WaitForSingleObject(handle, 0) == _winapi.WAIT_TIMEOUT

            assert launcher.terminate_tree() == 137
            orphan_pids = [
                pid
                for pid, handle in handles.items()
                if _winapi.WaitForSingleObject(handle, 2_000) != _winapi.WAIT_OBJECT_0
            ]
            assert not orphan_pids, f"Descendants survived parent termination: {orphan_pids}"
        finally:
            for handle in handles.values():
                try:
                    if _winapi.WaitForSingleObject(handle, 0) == _winapi.WAIT_TIMEOUT:
                        _winapi.TerminateProcess(handle, 1)
                        _winapi.WaitForSingleObject(handle, 2_000)
                finally:
                    _winapi.CloseHandle(handle)


@pytest.mark.skipif(sys.platform != "win32", reason="Requires native Windows console APIs")
def test_win32_core_process_create_no_window_leaves_children_without_console_window() -> None:
    harness = dedent("""
        import subprocess
        import sys
        from mindie_agent.core.outcome import Deadline
        from mindie_agent.core.process import ProcessSpec, SpawnSpec, run_owned, spawn_owned

        probe = (
            "import ctypes; from ctypes import wintypes; "
            "window = ctypes.windll.kernel32.GetConsoleWindow; window.restype = wintypes.HWND; "
            "print(bool(window()))"
        )
        argv = (sys.executable, "-c", probe)
        inherited = subprocess.run(argv, capture_output=True, check=True, timeout=5)
        assert inherited.stdout.strip() == b"True", inherited

        outcome = run_owned(ProcessSpec(argv=argv, deadline=Deadline.from_timeout(5)))
        assert outcome.exit_code == 0, outcome
        assert outcome.stdout.strip() == b"False", outcome
        with spawn_owned(SpawnSpec(argv=argv)) as child:
            assert child.wait(timeout=5) == 0
            assert child.stdout.read().strip() == b"False"
    """)
    startup = subprocess.STARTUPINFO()
    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = subprocess.SW_HIDE
    result = subprocess.run(
        [sys.executable, "-c", harness],
        creationflags=subprocess.CREATE_NEW_CONSOLE,
        startupinfo=startup,
        capture_output=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)


def _filesystem_type(file_path: Path) -> str:
    import msvcrt

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    query = kernel32.GetVolumeInformationByHandleW
    query.argtypes = [
        wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD,
        wintypes.LPDWORD, wintypes.LPDWORD, wintypes.LPDWORD,
        wintypes.LPWSTR, wintypes.DWORD,
    ]
    query.restype = wintypes.BOOL
    fs_name = ctypes.create_unicode_buffer(32)
    with file_path.open("rb") as stream:
        handle = msvcrt.get_osfhandle(stream.fileno())
        if not query(handle, None, 0, None, None, None, fs_name, len(fs_name)):
            raise ctypes.WinError(ctypes.get_last_error())
    return fs_name.value


@pytest.mark.skipif(sys.platform != "win32", reason="Requires native Windows LockFileEx and NTFS")
def test_win32_lockfileex_and_wal_contend_across_processes_on_ntfs(tmp_path: Path) -> None:
    db_path = tmp_path / "ledger.sqlite3"
    lock_path = tmp_path / "ledger.lock"
    contender = """
        import sqlite3
        import sys
        from contextlib import closing
        from mindie_agent.core.locks import try_singleflight_lock
        from mindie_agent.core.sqlite import SqlitePolicy, open_database, transaction

        db_path, lock_path, phase = sys.argv[1:]
        lock = try_singleflight_lock(lock_path)
        with closing(open_database(db_path, policy=SqlitePolicy(busy_timeout_ms=50))) as db:
            assert db.execute("PRAGMA journal_mode").fetchone() == ("wal",)
            if phase == "held":
                assert lock is None
                assert db.execute("SELECT id FROM items").fetchall() == [(1,)]
                try:
                    with transaction(db):
                        db.execute("INSERT INTO items VALUES (3)")
                except sqlite3.OperationalError as exc:
                    assert exc.sqlite_errorcode == sqlite3.SQLITE_BUSY, exc
                else:
                    raise AssertionError("Second writer acquired the WAL write lock")
            else:
                assert lock is not None
                with lock, transaction(db):
                    db.execute("INSERT INTO items VALUES (3)")
    """
    volume_probe = tmp_path / "volume-probe"
    volume_probe.touch()
    assert _filesystem_type(volume_probe) == "NTFS"

    with closing(core_sqlite.open_database(db_path)) as writer:
        writer.execute("CREATE TABLE items (id INTEGER PRIMARY KEY)")
        writer.execute("INSERT INTO items VALUES (1)")
        with FileLock(lock_path), core_sqlite.transaction(writer):
            writer.execute("INSERT INTO items VALUES (2)")
            assert db_path.with_name(db_path.name + "-wal").is_file()
            _run_python(contender, str(db_path), str(lock_path), "held")

        _run_python(contender, str(db_path), str(lock_path), "released")
        assert writer.execute("SELECT id FROM items ORDER BY id").fetchall() == [(1,), (2,), (3,)]


@pytest.mark.skipif(sys.platform != "win32", reason="Requires native Windows Unicode path I/O")
@pytest.mark.parametrize(("encoding", "utf8_mode"), [("cp936", "0"), ("utf-8", "1")])
def test_win32_chinese_path_with_spaces_under_cp936_and_utf8(
    tmp_path: Path, encoding: str, utf8_mode: str,
) -> None:
    directory = tmp_path / "中文 目录"
    directory.mkdir()
    name = "数据 文件.txt"
    content = "你好，世界"
    stdout = _run_python(
        """
        import codecs
        import sys
        from pathlib import Path
        from mindie_agent.core.cli_kit import reconfigure_stdio_utf8
        from mindie_agent.core.io import atomic_write_text, read_text_utf8_sig

        directory, filename, content, encoding = sys.argv[1:]
        assert Path.cwd().samefile(directory)
        assert codecs.lookup(sys.stdout.encoding).name == codecs.lookup(encoding).name
        atomic_write_text(filename, "\\ufeff" + content)
        print(read_text_utf8_sig(filename), flush=True)
        reconfigure_stdio_utf8()
        print(read_text_utf8_sig(filename), flush=True)
        """,
        str(directory), name, content, encoding,
        cwd=directory,
        env=(
            ("PYTHONIOENCODING", encoding),
            ("PYTHONUTF8", utf8_mode),
            ("PYTHONPATH", str(Path(__file__).resolve().parents[2])),
        ),
    )
    assert (directory / name).read_bytes() == ("\ufeff" + content).encode("utf-8")
    assert stdout.splitlines() == [content.encode(encoding), content.encode("utf-8")]


@pytest.mark.skipif(sys.platform != "linux", reason="Requires Linux mountinfo")
def test_writable_sqlite_fails_closed_on_drvfs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    windows_mount = Path("/mnt/c")
    mountinfo_path = None
    if windows_mount.is_dir() and is_wsl_drvfs(windows_mount):
        db_path = windows_mount / f"mindie-test-{uuid4().hex}" / "ledger.sqlite3"
    else:
        monkeypatch.setenv("WSL_DISTRO_NAME", "mindie-test")
        mountinfo_path = tmp_path / "mountinfo"
        windows_mount = tmp_path / "Windows mount"
        escaped_mount = os.fspath(windows_mount.resolve()).replace(" ", r"\040")
        mountinfo_path.write_text(
            "30 1 8:1 / / rw - ext4 /dev/root rw\n"
            f"31 30 0:42 / {escaped_mount} rw - 9p C: rw,aname=drvfs\n",
            encoding="utf-8",
        )
        assert not is_wsl_drvfs(tmp_path / "native.sqlite3", mountinfo_path=mountinfo_path)
        db_path = windows_mount / "ledger.sqlite3"

    try:
        with (
            pytest.raises(DrvFSUnsupportedError) as failure,
            closing(core_sqlite.open_database(db_path, mountinfo_path=mountinfo_path)),
        ):
            pytest.fail("A writable SQLite connection was opened on DrvFS")
        assert failure.value.error_code == "DRVFS_UNSUPPORTED"
        assert failure.value.path == db_path
        assert not db_path.parent.exists()
    finally:
        if mountinfo_path is None and db_path.parent.exists():
            rmtree(db_path.parent)
