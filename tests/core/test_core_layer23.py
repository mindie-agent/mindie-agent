# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Production unit tests for Layer 2/3 core engines: process, sqlite, io, redact, consent."""

from __future__ import annotations

import ctypes
import dataclasses
import hashlib
import json
import os
import shutil
import signal
import sqlite3
import stat
import sys
import tarfile
import time
import zipfile
from ipaddress import IPv4Address
from pathlib import Path
from typing import Any

import pytest
import yaml
from mindie_agent.core import (
    api as core_api,
)
from mindie_agent.core import (
    consent,
    process,
    redact,
)
from mindie_agent.core import (
    io as core_io,
)
from mindie_agent.core import (
    sqlite as core_sqlite,
)
from mindie_agent.core.locks import FileLock
from mindie_agent.core.outcome import (
    Deadline,
    DrvFSUnsupportedError,
    ExitCode,
    LockContentionError,
    OutcomeState,
    PreconditionError,
)

_GITHUB_PAT = "ghp_" + "1234567890abcdefghij1234567890abcd"


def _make_fake_gitleaks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, script_body: str,
) -> Path:
    if sys.platform == "win32":
        monkeypatch.setenv("MINDIE_TEST_PYTHON", sys.executable)
        (tmp_path / f"{name}.py").write_text(script_body + "\n", encoding="utf-8")
        wrapper = tmp_path / f"{name}.cmd"
        wrapper.write_text(
            '@"%MINDIE_TEST_PYTHON%" "%~dpn0.py" %*\n@exit /b %errorlevel%\n',
            encoding="ascii",
        )
        return wrapper
    script = tmp_path / name
    script.write_text(f"#!{sys.executable}\n{script_body}\n", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script


# =============================================================================
# 1. core/process.py
# =============================================================================


@pytest.mark.skipif(os.name == "nt", reason="Uses a child in the parent's POSIX process group")
def test_run_owned_deadline_covers_inherited_output_pipes() -> None:
    child = "import time; time.sleep(10)"
    parent = f"import subprocess, sys; subprocess.Popen([sys.executable, '-c', {child!r}])"
    result = process.run_owned(
        process.ProcessSpec(
            argv=(sys.executable, "-c", parent),
            deadline=Deadline.from_timeout(0.5),
        )
    )

    assert result.outcome is OutcomeState.FAILED
    assert result.exit_code == 0
    assert result.timed_out
    assert result.stdout_truncated
    assert result.stderr_truncated
    assert result.elapsed_ms < 1500


def test_run_owned_normal_stdin_env_and_loopback_proxy() -> None:
    code = (
        "import os, sys;"
        "data = sys.stdin.read();"
        "sys.stdout.write(data + '|' + os.environ.get('MINDIE_TEST_VAR', '') + '|' + os.environ.get('NO_PROXY', ''));"
        "sys.stderr.write('err-line');"
    )
    out = process.run_owned(
        process.ProcessSpec(
            argv=(sys.executable, "-c", code),
            deadline=Deadline.from_timeout(10.0),
            env_overrides=(("MINDIE_TEST_VAR", "ok42"),),
            stdin_bytes=b"hello-stdin",
            bypass_proxy_loopback=True,
        )
    )
    assert out.outcome is OutcomeState.SUCCEEDED
    assert out.exit_code == 0
    assert not out.timed_out
    assert not out.cancelled
    assert out.pid is not None and out.pid > 0
    text = out.stdout.decode("utf-8")
    assert text.startswith("hello-stdin|ok42|")
    assert "127.0.0.1" in text and "localhost" in text
    assert out.stderr == b"err-line"


def test_run_owned_nonzero_exit_reports_failed_without_timeout() -> None:
    out = process.run_owned(
        process.ProcessSpec(
            argv=(sys.executable, "-c", "import sys; sys.exit(7)"),
            deadline=Deadline.from_timeout(10.0),
        )
    )
    assert out.outcome is OutcomeState.FAILED
    assert out.exit_code == 7
    assert not out.timed_out
    assert not out.cancelled


def test_run_owned_timeout_kills_process_tree(tmp_path: Path) -> None:
    grandchild_pid_file = tmp_path / "grandchild.pid"
    leader_code = (
        "import pathlib, subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"pathlib.Path({str(grandchild_pid_file)!r}).write_text(str(child.pid), encoding='utf-8')\n"
        "time.sleep(60)\n"
    )
    out = process.run_owned(
        process.ProcessSpec(
            argv=(sys.executable, "-c", leader_code),
            deadline=Deadline.from_timeout(1.0, cleanup_grace_s=0.3),
            kill_tree=True,
        )
    )
    assert out.outcome is OutcomeState.FAILED
    assert out.timed_out is True
    assert not out.cancelled
    assert out.pid and out.pid > 0
    assert not process.pid_is_alive(out.pid)
    gc_pid = int(grandchild_pid_file.read_text(encoding="utf-8"))
    deadline_wait = time.monotonic() + 2.0
    while process.pid_is_alive(gc_pid) and time.monotonic() < deadline_wait:
        time.sleep(0.05)
    assert not process.pid_is_alive(gc_pid)


def test_run_owned_cancellation_token_stops_process() -> None:
    token = process.new_cancellation_token()
    import threading

    def _cancel_soon() -> None:
        time.sleep(0.15)
        token.cancel("user_abort")

    t = threading.Thread(target=_cancel_soon, daemon=True)
    t.start()
    out = process.run_owned(
        process.ProcessSpec(
            argv=(sys.executable, "-c", "import time; time.sleep(30)"),
            deadline=Deadline.from_timeout(10.0, cleanup_grace_s=0.2),
            cancel_token=token,
        )
    )
    t.join(timeout=2.0)
    assert out.outcome is OutcomeState.FAILED
    assert out.cancelled is True
    assert out.timed_out is False
    assert out.reportable is False
    assert token.reason == "user_abort"


def test_run_owned_large_output_truncation_does_not_sigkill() -> None:
    code = "import sys; sys.stdout.buffer.write(b'A' * (128 * 1024)); sys.stdout.buffer.flush()"
    out = process.run_owned(
        process.ProcessSpec(
            argv=(sys.executable, "-c", code),
            deadline=Deadline.from_timeout(10.0),
            max_capture_bytes=1024,
        )
    )
    assert out.outcome is OutcomeState.SUCCEEDED
    assert out.exit_code == 0
    assert out.stdout_truncated is True
    assert len(out.stdout) == 1024
    assert out.stdout == b"A" * 1024

    out_disp = process.run_owned(
        process.ProcessSpec(
            argv=(sys.executable, "-c", code),
            deadline=Deadline.from_timeout(10.0),
            max_capture_bytes=16 * 1024 * 1024,
            display_max_bytes=256,
        )
    )
    assert out_disp.outcome is OutcomeState.SUCCEEDED
    assert out_disp.exit_code == 0
    assert out_disp.stdout_truncated is True
    assert len(out_disp.stdout) == 256


def test_run_owned_require_gui_pe32_rejects_non_pe(tmp_path: Path) -> None:
    dummy = tmp_path / "not_pe.bin"
    dummy.write_bytes(b"NOT_A_PE_BINARY")
    with pytest.raises(PreconditionError) as exc_info:
        process.run_owned(
            process.ProcessSpec(
                argv=(str(dummy),),
                deadline=Deadline.from_timeout(5.0),
                require_gui_pe32=True,
            )
        )
    assert exc_info.value.error_code == "PE32_GUI_SUBSYSTEM_REQUIRED"


def test_pid_is_alive_and_start_signature() -> None:
    my_pid = os.getpid()
    sig = process.process_start_signature(my_pid)
    assert sig and sig.pid == my_pid
    assert sig.start_token == process.pid_start_token(my_pid)
    assert process.pid_is_alive(my_pid) is True
    assert process.pid_is_alive(my_pid, expected_signature=sig) is True

    wrong_sig = process.ProcessStartSignature(
        pid=my_pid,
        start_token="bad-semver",
        platform=sig.platform,
    )
    assert process.pid_is_alive(my_pid, expected_signature=wrong_sig) is False

    short = process.run_owned(
        process.ProcessSpec(
            argv=(sys.executable, "-c", "pass"),
            deadline=Deadline.from_timeout(5.0),
        )
    )
    assert short.exit_code == 0 and short.pid and short.pid > 0
    assert process.pid_is_alive(short.pid) is False
    assert process.pid_is_alive(0) is False
    assert process.pid_is_alive(-5) is False
    assert process.pid_is_alive(99999999) is False


def test_spawn_owned_exports_and_contract_types() -> None:
    assert core_api.SpawnSpec is process.SpawnSpec
    assert core_api.OwnedProcess is process.OwnedProcess
    assert core_api.spawn_owned is process.spawn_owned
    for sym in ("SpawnSpec", "OwnedProcess", "spawn_owned"):
        assert sym in process.__all__
        assert sym in core_api.__all__

    assert dataclasses.is_dataclass(process.SpawnSpec)
    assert process.SpawnSpec.__dataclass_params__.frozen is True  # type: ignore[attr-defined]
    assert "__slots__" in process.SpawnSpec.__dict__

    assert not dataclasses.is_dataclass(process.OwnedProcess)
    assert "__slots__" in process.OwnedProcess.__dict__

    default_spec = process.SpawnSpec(argv=(sys.executable, "-c", "pass"))
    expected_pdeathsig = signal.SIGKILL if sys.platform == "linux" else None
    assert default_spec.pdeathsig == expected_pdeathsig


def test_spawn_owned_streaming_duplex_env_cwd_and_wait(tmp_path: Path) -> None:
    code = (
        "import os, sys\n"
        "cwd_and_env = '|'.join((os.getcwd(), os.environ['SPAWN_KEY'], os.environ['NO_PROXY']))\n"
        "sys.stderr.buffer.write(cwd_and_env.encode('utf-8'))\n"
        "sys.stderr.buffer.flush()\n"
        "while True:\n"
        "    hdr = sys.stdin.buffer.read(4)\n"
        "    if not hdr:\n"
        "        break\n"
        "    n = int.from_bytes(hdr, 'big')\n"
        "    payload = sys.stdin.buffer.read(n)\n"
        "    sys.stdout.buffer.write(hdr + payload[::-1])\n"
        "    sys.stdout.buffer.flush()\n"
    )
    spec = process.SpawnSpec(
        argv=(sys.executable, "-u", "-c", code),
        cwd=tmp_path,
        env_overrides=(("SPAWN_KEY", "stream99"),),
        bypass_proxy_loopback=True,
    )
    with process.spawn_owned(spec) as proc:
        assert proc.pid > 0
        assert not hasattr(proc, "__dict__")
        assert proc.stdin and proc.stdin.writable()
        assert proc.stdout and proc.stdout.readable()
        assert proc.stderr and proc.stderr.readable()
        assert proc.poll() is None
        assert proc.returncode is None
        assert process.pid_is_alive(proc.pid) is True

        for frame in (b"hello\x00world\n", b"\r\nMDRP-v2-bin\xff"):
            hdr = len(frame).to_bytes(4, "big")
            proc.stdin.write(hdr + frame)
            proc.stdin.flush()
            resp_hdr = proc.stdout.read(4)
            assert resp_hdr == hdr
            resp_body = proc.stdout.read(len(frame))
            assert resp_body == frame[::-1]

        proc.stdin.close()
        child_cwd, spawn_key, no_proxy = proc.stderr.read().decode("utf-8").split("|")
        assert Path(child_cwd).resolve() == tmp_path.resolve()
        assert spawn_key == "stream99"
        assert "127.0.0.1" in no_proxy and "localhost" in no_proxy
        rc = proc.wait(timeout=5.0)
        assert rc == 0
        assert proc.returncode == 0
        assert proc.poll() == 0

    assert proc.stdin.closed and proc.stdout.closed and proc.stderr.closed
    assert process.pid_is_alive(proc.pid) is False


def test_spawn_owned_devnull_streams_and_wait_timeout_signal() -> None:
    devnull_spec = process.SpawnSpec(
        argv=(
            sys.executable,
            "-c",
            "import sys; assert sys.stdin.read() == ''; print('discarded'); sys.stderr.write('discarded')",
        ),
        stdin_pipe=False,
        stdout_pipe=False,
        stderr_pipe=False,
    )
    with process.spawn_owned(devnull_spec) as proc:
        assert proc.stdin is None
        assert proc.stdout is None
        assert proc.stderr is None
        assert proc.wait(timeout=5.0) == 0

    sleep_spec = process.SpawnSpec(
        argv=(sys.executable, "-c", "import time; time.sleep(30)"),
        stdin_pipe=False,
        stdout_pipe=False,
        stderr_pipe=False,
    )
    expected_exit = 137 if sys.platform == "win32" else -signal.SIGTERM
    with process.spawn_owned(sleep_spec) as proc:
        with pytest.raises(TimeoutError):
            proc.wait(timeout=0.05)
        assert proc.poll() is None
        proc.send_signal(signal.SIGTERM)
        rc = proc.wait(timeout=5.0)
        assert rc == expected_exit
        assert proc.returncode == expected_exit
        # Idempotent signal on exited process must not raise.
        proc.send_signal(signal.SIGTERM)


def test_spawn_owned_terminate_tree_kills_leader_and_grandchild(tmp_path: Path) -> None:
    gc_pid_file = tmp_path / "gc.pid"
    code = (
        "import pathlib, signal, subprocess, sys, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"pathlib.Path({str(gc_pid_file)!r}).write_text(str(child.pid), encoding='utf-8')\n"
        "sys.stdout.buffer.write(b'READY\\n')\n"
        "sys.stdout.buffer.flush()\n"
        "time.sleep(60)\n"
    )
    expected_exit = 137 if sys.platform == "win32" else -signal.SIGKILL
    proc = process.spawn_owned(process.SpawnSpec(argv=(sys.executable, "-u", "-c", code)))
    try:
        assert proc.stdout and proc.stdout.readable()
        assert proc.stdout.readline() == b"READY\n"
        gc_pid = int(gc_pid_file.read_text(encoding="utf-8").strip())
        assert process.pid_is_alive(proc.pid) is True
        assert process.pid_is_alive(gc_pid) is True

        rc = proc.terminate_tree(grace_s=0.15)
        assert rc == expected_exit
        assert proc.returncode == expected_exit
        assert process.pid_is_alive(proc.pid) is False

        deadline_wait = time.monotonic() + 2.0
        while process.pid_is_alive(gc_pid) and time.monotonic() < deadline_wait:
            time.sleep(0.02)
        assert process.pid_is_alive(gc_pid) is False

        # Second terminate_tree and close are idempotent.
        assert proc.terminate_tree(grace_s=0.05) == expected_exit
    finally:
        proc.close()
        proc.close()


def test_spawn_owned_context_exit_reaps_on_exception_and_no_new_session() -> None:
    child_pid = 0
    with (
        pytest.raises(RuntimeError, match="abort-block"),
        process.spawn_owned(
            process.SpawnSpec(
                argv=(sys.executable, "-c", "import time; time.sleep(30)"),
                start_new_session=False,
                kill_tree=True,
            )
        ) as proc,
    ):
        child_pid = proc.pid
        assert process.pid_is_alive(child_pid) is True
        raise RuntimeError("abort-block")

    assert child_pid > 0
    assert process.pid_is_alive(child_pid) is False
    assert process.pid_is_alive(os.getpid()) is True


@pytest.mark.skipif(sys.platform == "win32", reason="Requires POSIX pass_fds")
def test_spawn_owned_posix_pass_fds_guardian_pipe() -> None:
    r_fd, w_fd = os.pipe()
    child_code = (
        f"import os, sys; data = os.read({r_fd}, 64); os.close({r_fd}); "
        "sys.stdout.buffer.write(data); sys.stdout.buffer.flush()"
    )
    try:
        with process.spawn_owned(
            process.SpawnSpec(
                argv=(sys.executable, "-u", "-c", child_code),
                stdin_pipe=False,
                stdout_pipe=True,
                stderr_pipe=True,
                pass_fds=(r_fd,),
            )
        ) as proc:
            os.close(r_fd)
            r_fd = -1
            os.write(w_fd, b"REG 4242\n")
            os.close(w_fd)
            w_fd = -1
            assert proc.stdout and proc.stdout.readable()
            assert proc.stdout.read() == b"REG 4242\n"
            assert proc.wait(timeout=5.0) == 0
    finally:
        for fd in (r_fd, w_fd):
            if fd >= 0:
                os.close(fd)


@pytest.mark.skipif(sys.platform == "win32", reason="Requires POSIX signal.SIGKILL")
def test_linux_preexec_hook_setsid_prctl_and_ppid_guard() -> None:
    events: list[tuple[Any, ...]] = []

    def _setsid() -> int:
        events.append(("setsid",))
        return 100

    def _prctl(option: int, arg2: int, arg3: int, arg4: int, arg5: int) -> int:
        events.append(("prctl", option, arg2, arg3, arg4, arg5))
        return 0

    def _exit(code: int) -> None:
        events.append(("exit", code))

    hook_ok = process._build_linux_preexec_fn(
        start_new_session=True,
        pdeathsig=signal.SIGKILL,
        expected_ppid=4242,
        prctl_fn=_prctl,
        setsid_fn=_setsid,
        getppid_fn=lambda: 4242,
        exit_fn=_exit,
    )
    hook_ok()
    assert events == [
        ("setsid",),
        ("prctl", process._LINUX_PR_SET_PDEATHSIG, int(signal.SIGKILL), 0, 0, 0),
    ]

    events.clear()
    hook_orphan = process._build_linux_preexec_fn(
        start_new_session=False,
        pdeathsig=signal.SIGTERM,
        expected_ppid=4242,
        prctl_fn=_prctl,
        setsid_fn=_setsid,
        getppid_fn=lambda: 1,
        exit_fn=_exit,
    )
    hook_orphan()
    assert events == [
        ("prctl", process._LINUX_PR_SET_PDEATHSIG, int(signal.SIGTERM), 0, 0, 0),
        ("exit", 137),
    ]


def test_spawn_owned_validation_and_require_gui_pe32(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="argv"):
        process.spawn_owned(process.SpawnSpec(argv=()))
    with pytest.raises(ValueError, match="memory_limit_bytes"):
        process.spawn_owned(
            process.SpawnSpec(argv=(sys.executable, "-c", "pass"), memory_limit_bytes=0)
        )
    with pytest.raises(ValueError, match="pdeathsig"):
        process.spawn_owned(
            process.SpawnSpec(argv=(sys.executable, "-c", "pass"), pdeathsig=-1)
        )
    with pytest.raises(ValueError, match="pass_fds"):
        process.spawn_owned(
            process.SpawnSpec(argv=(sys.executable, "-c", "pass"), pass_fds=(-1,))
        )

    dummy = tmp_path / "not_pe.bin"
    dummy.write_bytes(b"NOT_A_PE_BINARY")
    with pytest.raises(PreconditionError) as exc_info:
        process.spawn_owned(process.SpawnSpec(argv=(str(dummy),), require_gui_pe32=True))
    assert exc_info.value.error_code == "PE32_GUI_SUBSYSTEM_REQUIRED"


@pytest.mark.skipif(sys.platform != "win32", reason="Requires native Win32 Job Objects")
def test_spawn_owned_win32_job_object_lifecycle() -> None:
    memory_limit = 128 * 1024 * 1024
    child_code = "import sys; sys.stdout.buffer.write(b'ready\\n'); sys.stdin.buffer.read()"
    spec = process.SpawnSpec(
        argv=(sys.executable, "-u", "-c", child_code),
        stderr_pipe=False,
        memory_limit_bytes=memory_limit,
    )
    with process.spawn_owned(spec) as owned:
        assert owned.stdin and owned.stdin.writable()
        assert owned.stdout and owned.stdout.readline() == b"ready\n"
        assert owned.stderr is None
        assert process.pid_is_alive(owned.pid)
        assert owned.poll() is None
        with pytest.raises(TimeoutError):
            owned.wait(timeout=0.01)

        info = process._WinJobExtendedLimitInfo()
        query = ctypes.WinDLL("kernel32", use_last_error=True).QueryInformationJobObject
        query.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
        query.restype = ctypes.c_int
        assert owned._win_h_job
        assert query(
            owned._win_h_job, process._WIN_JOB_EXTENDED_LIMIT_INFO,
            ctypes.byref(info), ctypes.sizeof(info), None,
        )
        assert info.BasicLimitInformation.LimitFlags == (
            process._WIN_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            | process._WIN_JOB_OBJECT_LIMIT_JOB_MEMORY
        )
        assert info.JobMemoryLimit == memory_limit

        assert owned.terminate_tree(grace_s=0.1) == 137
        assert owned.returncode == 137
        assert not process.pid_is_alive(owned.pid)

    owned.close()
    assert owned.stdin.closed and owned.stdout.closed


@pytest.mark.skipif(sys.platform != "win32", reason="Requires native Win32 process creation")
def test_spawn_owned_win32_recovers_after_missing_executable(tmp_path: Path) -> None:
    missing = tmp_path / "missing.exe"
    with pytest.raises(FileNotFoundError):
        process.spawn_owned(process.SpawnSpec(argv=(str(missing),)))

    with process.spawn_owned(process.SpawnSpec(argv=(sys.executable, "-c", "pass"))) as owned:
        assert owned.wait(timeout=5.0) == 0


# =============================================================================
# 2. core/sqlite.py
# =============================================================================


def test_open_database_create_false_and_readonly_return_none_without_creating(tmp_path: Path) -> None:
    missing = tmp_path / "nested" / "absent.sqlite3"
    assert core_sqlite.open_database(missing, policy=core_sqlite.SqlitePolicy(create=False)) is None
    assert not missing.exists()
    assert not missing.parent.exists()

    assert core_sqlite.open_database(missing, policy=core_sqlite.SqlitePolicy(readonly=True)) is None
    assert not missing.exists()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux mountinfo paths model WSL2 mounts")
def test_open_database_blocks_wsl_drvfs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "drvfs.sqlite3"
    mountinfo = tmp_path / "mountinfo"
    mount_point = str(tmp_path.resolve()).replace(" ", r"\040")
    mountinfo.write_text(f"20 1 0:42 / {mount_point} rw - 9p drvfs rw\n", encoding="utf-8")
    monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu")
    with pytest.raises(DrvFSUnsupportedError) as exc_info:
        core_sqlite.open_database(db_path, mountinfo_path=mountinfo)
    assert exc_info.value.error_code == "DRVFS_UNSUPPORTED"
    assert exc_info.value.reportable is False
    assert exc_info.value.exit_code is ExitCode.PRECONDITION_DENIED
    assert {p.name for p in tmp_path.iterdir()} == {"mountinfo"}


def test_open_database_wal_pragmas_and_readonly_query_only(tmp_path: Path) -> None:
    db_path = tmp_path / "state" / "app.sqlite3"
    conn = core_sqlite.open_database(db_path)
    assert conn and db_path.is_file()
    try:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        busy = conn.execute("PRAGMA busy_timeout;").fetchone()[0]
        fk = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        assert str(mode).lower() == "wal"
        assert int(busy) == 5000
        assert int(fk) == 1
        conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT);")
        conn.execute("INSERT INTO items (name) VALUES ('ok');")
    finally:
        conn.close()

    ro_conn = core_sqlite.open_database(db_path, policy=core_sqlite.SqlitePolicy(readonly=True))
    assert ro_conn and not ro_conn.in_transaction
    try:
        assert ro_conn.execute("SELECT name FROM items;").fetchone() == ("ok",)
        assert int(ro_conn.execute("PRAGMA query_only;").fetchone()[0]) == 1
        with pytest.raises(sqlite3.OperationalError):
            ro_conn.execute("INSERT INTO items (name) VALUES ('blocked');")
    finally:
        ro_conn.close()


def test_open_database_deadline_progress_interrupts_to_timeout_error(tmp_path: Path) -> None:
    db_path = tmp_path / "slow.sqlite3"
    dl = Deadline.from_timeout(0.08, cleanup_grace_s=0.05)
    conn = core_sqlite.open_database(
        db_path,
        policy=core_sqlite.SqlitePolicy(progress_steps=100),
        deadline=dl,
    )
    assert conn and db_path.is_file()
    try:
        with pytest.raises(TimeoutError):
            conn.execute(
                "WITH RECURSIVE c(x) AS (VALUES(1) UNION ALL SELECT x + 1 FROM c WHERE x < 50000000) "
                "SELECT sum(x) FROM c;"
            ).fetchall()
    finally:
        conn.close()


def test_open_database_corrupt_db_propagates_without_unlink(tmp_path: Path) -> None:
    corrupt = tmp_path / "corrupt.sqlite3"
    raw = b"not a valid sqlite3 database file header"
    corrupt.write_bytes(raw)
    with pytest.raises(sqlite3.DatabaseError):
        core_sqlite.open_database(corrupt)
    assert corrupt.exists()
    assert corrupt.read_bytes() == raw


# =============================================================================
# 3. core/io.py
# =============================================================================


def test_atomic_write_and_cleanup_on_failure(tmp_path: Path) -> None:
    target = tmp_path / "config.txt"
    core_io.atomic_write_text(target, "v1\n", mode=0o600)
    core_io.atomic_write_text(target, "v2\n", mode=0o600)
    assert core_io.read_text_utf8(target) == "v2\n"

    directory_target = tmp_path / "active"
    directory_target.mkdir()
    marker = directory_target / "manifest.json"
    marker.write_text('{"generation": 1}', encoding="utf-8")
    with pytest.raises(OSError):
        core_io.atomic_write_text(directory_target, "unexpected replacement")
    assert json.loads(marker.read_bytes()) == {"generation": 1}
    assert set(tmp_path.iterdir()) == {target, directory_target}


def test_atomic_write_fsyncs_before_replace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "config.txt"
    monkeypatch.delenv("MINDIE_DISABLE_FSYNC")
    core_io.atomic_write_bytes(target, b"previous\n")
    calls: list[tuple[str, bytes]] = []

    def record_fsync(fd: int) -> None:
        os.fsync(fd)
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            calls.append(("directory", target.read_bytes()))
        else:
            pending, = tmp_path.glob(".config.txt.*.tmp")
            assert os.path.samestat(os.fstat(fd), pending.stat())
            assert pending.read_bytes() == b"durable\n"
            calls.append(("file", target.read_bytes()))

    core_io.atomic_write_bytes(target, b"durable\n", fsync_fn=record_fsync)

    expected_calls = [("file", b"previous\n")]
    if os.name != "nt":
        expected_calls.append(("directory", b"durable\n"))
    assert calls == expected_calls
    assert target.read_bytes() == b"durable\n"
    assert set(tmp_path.iterdir()) == {target}


def test_safe_extract_archive_rejects_traversal_and_windows_device_names(tmp_path: Path) -> None:
    good_zip = tmp_path / "good.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("pkg/hello.txt", "world")
    extracted = core_io.safe_extract_archive(good_zip, tmp_path / "out_good")
    assert len(extracted) == 1
    assert extracted[0].read_text(encoding="utf-8") == "world"

    for bad_name in ("../escape.txt", "sub/../../escape.txt", "/abs/path.txt", "CON", "dir/nul.txt", "COM1.log"):
        bad_zip = tmp_path / f"bad_{abs(hash(bad_name))}.zip"
        with zipfile.ZipFile(bad_zip, "w") as zf:
            zf.writestr(bad_name, "evil")
        with pytest.raises(PreconditionError):
            core_io.safe_extract_archive(bad_zip, tmp_path / "out_bad")

    bad_tar = tmp_path / "symlink.tar"
    with tarfile.open(bad_tar, "w") as tf:
        info = tarfile.TarInfo("link_out")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tf.addfile(info)
    with pytest.raises(PreconditionError):
        core_io.safe_extract_archive(bad_tar, tmp_path / "out_tar")

    big_zip = tmp_path / "big.zip"
    with zipfile.ZipFile(big_zip, "w") as zf:
        zf.writestr("data.bin", b"X" * 4096)
    with pytest.raises(PreconditionError) as size_exc:
        core_io.safe_extract_archive(big_zip, tmp_path / "out_big", max_uncompressed_bytes=1024)
    assert size_exc.value.error_code == "ARCHIVE_SIZE_LIMIT"


def test_safe_read_bounded_allows_in_root_symlink_and_blocks_escape(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"top-secret")

    inside = root / "payload.bin"
    payload = b"0123456789abcdef" * 10
    inside.write_bytes(payload)

    in_link = root / "alias.bin"
    in_link.symlink_to(inside)
    res = core_io.safe_read_bounded(in_link, root=root, max_bytes=16, compute_sha256=True)
    assert res.truncated is True
    assert res.data == payload[:16]
    assert res.total_bytes == len(payload)
    assert res.sha256 == hashlib.sha256(payload).hexdigest()

    esc_link = root / "escape.txt"
    esc_link.symlink_to(outside)
    with pytest.raises(PreconditionError) as exc_info:
        core_io.safe_read_bounded(esc_link, root=root, max_bytes=64)
    assert exc_info.value.error_code == "PATH_OUTSIDE_ROOT"


def test_retire_sweep_trash_and_uv_cache(tmp_path: Path) -> None:
    slot = tmp_path / "slot_1"
    slot.mkdir()
    (slot / "marker.txt").write_text("old", encoding="utf-8")
    trash = tmp_path / ".trash"
    retired = core_io.retire_to_trash(slot, trash)
    assert not slot.exists()
    assert retired.exists()
    assert core_io.sweep_trash(trash) == 1
    assert list(trash.iterdir()) == []

    uv_cache = core_io.pin_uv_cache_dir(tmp_path)
    assert uv_cache.is_dir() and uv_cache.parent == tmp_path.resolve()


def test_source_fingerprint_real_git_and_honest_failure(tmp_path: Path) -> None:
    missing_fp = core_io.source_fingerprint(
        tmp_path / "nonexistent_repo",
        native_libs=(tmp_path / "missing.so",),
    )
    assert missing_fp.git_head is None
    assert missing_fp.dirty is None
    assert missing_fp.native_lib_sha256 == ()
    assert any("missing" in r for r in missing_fp.unavailable_reasons)

    git_bin = shutil.which("git")
    assert git_bin, "git is required to verify source fingerprints"

    repo = tmp_path / "sample_repo"
    repo.mkdir()
    lib_file = tmp_path / "libascend.so"
    lib_file.write_bytes(b"ELF-fake-native-lib-content")
    dl = Deadline.from_timeout(10.0)
    for args in (
        ("init",),
        ("config", "user.name", "Test"),
        ("config", "user.email", "test@example.com"),
    ):
        r = process.run_owned(process.ProcessSpec(argv=(str(git_bin), "-C", str(repo), *args), deadline=dl))
        assert r.outcome is OutcomeState.SUCCEEDED
    (repo / "a.txt").write_text("hello\n", encoding="utf-8")
    for args in (("add", "a.txt"), ("commit", "-m", "init")):
        r = process.run_owned(process.ProcessSpec(argv=(str(git_bin), "-C", str(repo), *args), deadline=dl))
        assert r.outcome is OutcomeState.SUCCEEDED

    fp_clean = core_io.source_fingerprint(repo, native_libs=(lib_file,))
    head = process.run_owned(process.ProcessSpec(
        (git_bin, "-C", str(repo), "rev-parse", "HEAD"), dl,
    ))
    assert head.exit_code == 0, head.stderr
    assert fp_clean.git_head == head.stdout.decode("ascii").strip()
    assert fp_clean.dirty is False
    assert len(fp_clean.native_lib_sha256) == 1
    assert fp_clean.native_lib_sha256[0][1] == hashlib.sha256(lib_file.read_bytes()).hexdigest()

    (repo / "a.txt").write_text("modified\n", encoding="utf-8")
    fp_dirty = core_io.source_fingerprint(repo)
    assert fp_dirty.dirty is True


# =============================================================================
# 4. core/redact.py
# =============================================================================


def test_redact_local_pem_cross_chunk_splits() -> None:
    # Split inside BEGIN header, body, and END footer across 3 chunks.
    c1 = "header\n-----BEGIN RSA "
    c2 = "PRIVATE KEY-----\nMIIEowIBAAKCAQEAsecretBody123456\n-----END RSA "
    c3 = "PRIVATE KEY-----\ntrailer-ok\n"

    st = redact.PemStreamState()
    r1, st = redact.redact_local(c1, pem_state=st)
    assert r1.redacted_text == "header\n"
    assert st.carry_tail == "-----BEGIN RSA "
    assert st.in_pem_block is False

    r2, st = redact.redact_local(c2, pem_state=st)
    assert "[REDACTED:PEM_KEY]" in r2.redacted_text
    assert "MIIEowIBAAKCAQEAsecretBody123456" not in r2.redacted_text
    assert st.in_pem_block is True
    assert any(f.source == "pem" for f in r2.findings)

    r3, st = redact.redact_local(c3, pem_state=st)
    assert st.in_pem_block is False
    assert "trailer-ok" in r3.redacted_text
    assert "PRIVATE KEY" not in r3.redacted_text


def test_redact_local_r2_r4_cloud_cjk_passwords_and_rfc5737_whitelist() -> None:
    jwt = "eyJ" + "hbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abcDEF1234567890"
    github_fine_pat = "github_pat_" + "11AAAAAA01234567890123_abcdefghij"
    gitlab_pat = "glpat-" + "abcdef12345678901234"
    url_password = "SuperPass" + "99"
    aws_access_key = "AKIA" + "IOSFODNN7EXAMPLE"
    employee_id = "a" + "00123456"
    private_ip = "10." + "20.30.40"
    private_172_ip = "172.16." + "5.9"
    private_192_ip = "192.168." + "1.88"
    mac_home = "/Users/" + "alice/"
    linux_home = "/home/" + "bob/"
    windows_home = "C:\\Users\\" + "carol\\"
    software_version = "v10." + "0.1.2"
    huawei_access_key = "HPUA" + "1234567890ABCDEF"
    huawei_secret_key = "ABCDEFGHIJKLMNOPQRSTUVWXYZ" + "0123456789abcd"
    aliyun_access_key = "LTAI" + "5tAbCdEfGhIjKlMnOpQr"
    private_key_id = "1234567890abcdef" * 2
    passphrase = "my secret " + "with spaces!"

    sample = "\n".join(
        [
            f"Authorization: Bearer {jwt}",
            f"token={_GITHUB_PAT}",
            f"fine={github_fine_pat}",
            f"gl={gitlab_pat}",
            f"url=https://admin:{url_password}@git.example.com/repo.git",
            f"aws={aws_access_key}",
            f"hw_ak={huawei_access_key}",
            f"hw_sk={huawei_secret_key}",
            f"aliyun={aliyun_access_key}",
            json.dumps({"private_key_id": private_key_id}),
            f"host=remote_3 ticket=DTS20260401123456 工号：{employee_id}",
            "commit_sha=a12345678",
            f"mac={mac_home}code/app.py lin={linux_home}work/x.py win={windows_home}proj\\y.py",
            f"priv_ips={private_ip} {private_172_ip} {private_192_ip}",
            f"rfc5737=192.0.2.10 198.51.100.20 203.0.113.30 loop=127.0.0.1 v6=::1 ver={software_version}",
            "数据库密码：华为内部超长秘密口令!@#2026",
            f'admin_password="{passphrase}"',
            "real_ctr=ascend-dev-worker01",
            "public_wiki=CANN-Infer-Wiki scratch=/tmp/mindie-npu-test-stage1-034f88c5/op.py",
            "if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token",
        ]
    )
    res, _ = redact.redact_local(sample)
    out = res.redacted_text

    # Secrets & PII removed
    for secret in (
        jwt,
        _GITHUB_PAT,
        github_fine_pat,
        gitlab_pat,
        url_password,
        aws_access_key,
        huawei_access_key,
        huawei_secret_key,
        aliyun_access_key,
        private_key_id,
        "remote_3",
        "DTS20260401123456",
        employee_id,
        mac_home,
        linux_home,
        windows_home,
        private_ip,
        private_172_ip,
        private_192_ip,
        "华为内部超长秘密口令",
        passphrase,
        "ascend-dev-worker01",
    ):
        assert secret not in out, f"Leaked secret remained: {secret}"

    # RFC 5737, loopback, version, non-contextual hex, wiki/tmp/tokenizer preserved
    for safe in (
        "192.0.2.10",
        "198.51.100.20",
        "203.0.113.30",
        "127.0.0.1",
        "::1",
        software_version,
        "commit_sha=a12345678",
        "CANN-Infer-Wiki",
        "/tmp/mindie-npu-test-stage1-034f88c5/op.py",
        "tokenizer.pad_token = tokenizer.eos_token",
    ):
        assert safe in out, f"False positive redacted safe token: {safe}"

    sources = {f.source for f in res.findings}
    assert {"r2", "r4", "cloud", "password"} <= sources


def test_redact_escaped_json_secrets_without_breaking_document() -> None:
    jwt = "eyJ" + "hbGciOiJIUzI1NiJ9.eyJzdWIiOiJkZW1vIn0.synthetic-Signature-"
    ssh_target = "buildoperator@10." + "21.31.41"
    payload = {
        "log": f"auth attempt\n{jwt}\nretry\t{ssh_target}:2222",
        "password": 'first "quoted" part\nsecond \\ part and apostrophe \'',
        "DATABASE_PASSWORD": 'db-value "quoted"\nDB tail',
        "Cookie": 'sid="synthetic"; tail=keep-out',
        "private_key_id": 'first-half "quoted"\nlast-half',
        "win_path": r"C:\Users\testuser\project\app.py",
        "doc_ip": "192.0.2.42",
    }
    source = json.dumps(payload, indent=2)
    expected = {
        "log": "auth attempt\n[REDACTED:JWT]\nretry\t[REDACTED:SSH_TARGET]:2222",
        "password": "[REDACTED:PASSWORD]",
        "DATABASE_PASSWORD": "[REDACTED:ENV_SECRET]",
        "Cookie": "[REDACTED:COOKIE]",
        "private_key_id": "[REDACTED:GCP_SECRET]",
        "win_path": r"C:\Users\[REDACTED:USER]\project\app.py",
        "doc_ip": "192.0.2.42",
    }

    result, _ = redact.redact_local(source)
    assert json.loads(result.redacted_text) == expected

    state = redact.PemStreamState()
    fragments = []
    for char in source:
        fragment, state = redact.redact_local(char, pem_state=state)
        fragments.append(fragment.redacted_text)
    assert state.in_pem_block is False
    tail, _ = redact.redact_local(state.carry_tail)
    assert "".join(fragments) + tail.redacted_text == result.redacted_text


def test_redact_yaml_multiline_literal_and_quoted_secrets() -> None:
    jwt = "eyJ" + "hbGciOiJIUzI1NiJ9.eyJzdWIiOiJkZW1vIn0.synthetic_Signature-"
    private_10 = IPv4Address(bytes((10, 21, 31, 41)))
    private_172 = IPv4Address(bytes((172, 20, 31, 41)))
    private_192 = IPv4Address(bytes((192, 168, 31, 41)))
    targets = (f"builder@{private_10}", f"runner@{private_172}", f"operator@{private_192}", "worker@remote_14")
    fqdn = f"builder@{private_10}.example.net"
    source = (
        "password: 'literal ''quoted'' secret'\n"
        "transcript: |\n"
        f"  {jwt}\n"
        f"  {' '.join(targets)}\n"
        "  -----BEGIN PRIVATE KEY-----\n"
        "  synthetic-key-body\n"
        "  -----END PRIVATE KEY-----\n"
        "version: v10.21.31.41\n"
        "example: builder@192.0.2.42\n"
        "short_host: builder@10.21.31\n"
        f"fqdn: {fqdn}\n"
    )
    result, _ = redact.redact_local(source)

    assert yaml.safe_load(result.redacted_text) == {
        "password": "[REDACTED:PASSWORD]",
        "transcript": (
            "[REDACTED:JWT]\n"
            + " ".join(["[REDACTED:SSH_TARGET]"] * len(targets))
            + "\n[REDACTED:PEM_KEY]\n"
        ),
        "version": "v10.21.31.41",
        "example": "builder@192.0.2.42",
        "short_host": "builder@10.21.31",
        "fqdn": fqdn,
    }
    assert [finding.length for finding in result.findings if finding.rule_id == "r4_ssh_user_host"] == [
        len(target) for target in targets
    ]
    repeated, _ = redact.redact_local(result.redacted_text)
    assert repeated.redacted_text == result.redacted_text
    assert repeated.findings == ()


def test_redact_repeated_log_lines_preserve_paths_and_container_boundaries() -> None:
    roles = ("dev", "prod", "test", "ci", "train", "infer", "node", "pod")
    containers = [f"Ascend{left}{role.upper()}{right}abc" for role in roles for left in "-_" for right in "-_"]
    header = "/Users/" + "devuser/build C:/Users/" + "otheruser/build ascend_node"
    line = header + " " + " ".join(containers)
    single, _ = redact.redact_local(line)
    assert "devuser" not in single.redacted_text and "otheruser" not in single.redacted_text
    assert "ascend_node" in single.redacted_text
    assert single.redacted_text.count("[REDACTED:CONTAINER_NAME]") == len(containers)
    repeated, _ = redact.redact_local((line + "\n") * 16)
    assert repeated.redacted_text == (single.redacted_text + "\n") * 16
    assert len(repeated.findings) == 16 * len(single.findings)
    assert all(f.line in range(1, 17) for f in repeated.findings)


def test_redact_local_16kib_under_5ms() -> None:
    private_path = "/Users/" + "devuser/proj/run.py"
    log_ip = "10." + "12.34.56"

    line = (
        "2026-04-01 INFO worker=ascend_node status=ok lat_ms=1.42 "
        f"doc_ip=192.0.2.15 path={private_path} ip={log_ip} "
        f"tok={_GITHUB_PAT} 密码：测试口令99\n"
    )
    chunk_16k = (line * ((16 * 1024 // len(line.encode("utf-8"))) + 1))[: 16 * 1024]
    # Warmup on a single core so Linux ondemand cpufreq reaches peak clock before timing 7 samples.
    orig_affinity: set[int] | None = None
    if sys.platform.startswith("linux"):
        allowed = os.sched_getaffinity(0)
        if len(allowed) > 1:
            ordered = sorted(allowed)
            orig_affinity = allowed
            os.sched_setaffinity(0, {ordered[os.getpid() % len(ordered)]})
    try:
        warm_until = time.perf_counter() + 0.08
        while time.perf_counter() < warm_until:
            redact.redact_local(chunk_16k)
        samples = []
        for _ in range(7):
            res, _ = redact.redact_local(chunk_16k)
            samples.append(res.elapsed_ms)
    finally:
        if orig_affinity is not None and sys.platform.startswith("linux"):
            os.sched_setaffinity(0, orig_affinity)
    median_ms = sorted(samples)[len(samples) // 2]
    assert median_ms < 5.0, f"16 KiB redact_local median {median_ms:.2f} ms >= 5.0 ms"


def test_redact_outbound_fail_closed_matrix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sample_file = tmp_path / "note.md"
    personal_path = "/Users/" + "alice/work/file.py"
    sample_file.write_text(f"Clean note with path {personal_path}\n", encoding="utf-8")

    # 1. Missing gitleaks -> Fail-Closed
    monkeypatch.delenv("MINDIE_GITLEAKS_BIN", raising=False)
    monkeypatch.setenv("PATH", "")
    res_missing = redact.redact_outbound([sample_file])
    assert len(res_missing) == 1
    assert res_missing[0].blocked is True
    assert res_missing[0].scanner_layer == "outbound_dual"
    assert res_missing[0].block_reason and "gitleaks_missing" in res_missing[0].block_reason

    # 2. Version < 8.30.1 -> Fail-Closed
    gl_old = _make_fake_gitleaks(tmp_path, monkeypatch, "gl_old", "import sys; print('v8.29.0')")
    res_old = redact.redact_outbound([sample_file], gitleaks_bin=gl_old)
    assert res_old[0].blocked is True
    assert res_old[0].gitleaks_version == "8.29.0"
    assert res_old[0].block_reason and "too_old" in res_old[0].block_reason

    # 3. Timeout -> Fail-Closed
    gl_slow = _make_fake_gitleaks(
        tmp_path,
        monkeypatch,
        "gl_slow",
        "import sys, time\n"
        "if 'version' in sys.argv: print('8.30.1')\n"
        "else: time.sleep(5)\n",
    )
    res_timeout = redact.redact_outbound(
        [sample_file],
        gitleaks_bin=gl_slow,
        deadline=Deadline.from_timeout(1.0, cleanup_grace_s=0.1),
    )
    assert res_timeout[0].blocked is True
    assert res_timeout[0].block_reason == "gitleaks_scan_timeout"

    # 4. Gitleaks detects secret -> Fail-Closed with gitleaks finding
    gl_detect = _make_fake_gitleaks(
        tmp_path,
        monkeypatch,
        "gl_detect",
        "import json, pathlib, sys\n"
        "if 'version' in sys.argv:\n"
        "    print('8.30.1'); sys.exit(0)\n"
        "src = pathlib.Path(sys.argv[sys.argv.index('--source') + 1])\n"
        "first = sorted(src.iterdir())[0]\n"
        "print(json.dumps([{'RuleID': 'generic-api-key', 'File': str(first), 'StartLine': 1, 'StartColumn': 5, 'Secret': 'xyz'}]))\n"
        "sys.exit(1)\n",
    )
    res_leak = redact.redact_outbound([sample_file], gitleaks_bin=gl_detect)
    assert res_leak[0].blocked is True
    assert res_leak[0].gitleaks_version == "8.30.1"
    assert any(f.source == "gitleaks" and f.rule_id == "generic-api-key" for f in res_leak[0].findings)

    # 5. Gitleaks 8.30.1 passes clean -> allowed
    gl_ok = _make_fake_gitleaks(
        tmp_path,
        monkeypatch,
        "gl_ok",
        "import sys\n"
        "if 'version' in sys.argv: print('8.30.1')\n"
        "sys.exit(0)\n",
    )
    res_ok = redact.redact_outbound([sample_file], gitleaks_bin=gl_ok)
    assert res_ok[0].blocked is False
    assert res_ok[0].block_reason is None
    assert res_ok[0].gitleaks_version == "8.30.1"
    assert "/Users/[REDACTED:USER]/" in res_ok[0].redacted_text


def test_multiword_passphrase_redacts_through_the_assignment_delimiter() -> None:
    phrase = "several fixture words 汉字"
    text = (
        f"passphrase={phrase}; source=192.0.2.10\n"
        f"passphrase: '{phrase}; punctuation' next=visible\n"
        f'passphrase: "{phrase}"\n'
    )
    result, _ = redact.redact_local(text)
    assert result.redacted_text == (
        "passphrase=[REDACTED:PASSWORD]; source=192.0.2.10\n"
        "passphrase: '[REDACTED:PASSWORD]' next=visible\n"
        'passphrase: "[REDACTED:PASSWORD]"\n'
    )
    assert not redact.redact_local(result.redacted_text)[0].findings


def test_outbound_gitleaks_rejects_allow_pragma_and_ignores_config_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    scanner = _make_fake_gitleaks(
        tmp_path, monkeypatch, "scanner",
        "import os, pathlib, sys\n"
        "assert not any(key.startswith('GITLEAKS_') for key in os.environ)\n"
        "if 'version' in sys.argv:\n"
        "    print('8.30.1'); sys.exit(0)\n"
        "assert '--ignore-gitleaks-allow' in sys.argv\n"
        "config = pathlib.Path(sys.argv[sys.argv.index('--config') + 1])\n"
        "ignore = pathlib.Path(sys.argv[sys.argv.index('--gitleaks-ignore-path') + 1])\n"
        "assert 'useDefault = true' in config.read_text()\n"
        "assert ignore.read_bytes() == b''\n",
    )
    monkeypatch.setenv("GITLEAKS_CONFIG", "untrusted.toml")
    monkeypatch.setenv("GITLEAKS_CONFIG_TOML", "[extend]\nuseDefault = false\n")
    monkeypatch.setenv("GITLEAKS_OTHER", "untrusted")
    clean, bypass = tmp_path / "clean.md", tmp_path / "bypass.md"
    clean.write_text("ordinary evidence\n", encoding="utf-8")
    bypass.write_text("passphrase=fixture words # " + "gitleaks:allow\n", encoding="utf-8")
    good, blocked = redact.redact_outbound((clean, bypass), gitleaks_bin=scanner)
    assert not good.blocked
    assert blocked.blocked and blocked.block_reason == "gitleaks_allow_pragma"
    assert blocked.findings[0].rule_id == "gitleaks_allow_pragma"


def test_scan_source_files_and_root_confinement(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    src = repo / "app.py"
    src.write_text(f"TOKEN = '{_GITHUB_PAT}'\n", encoding="utf-8")
    findings = redact.scan_source_files(["app.py"], repo_root=repo)
    assert any(f.rule_id == "r2_github_pat" and f.path == "app.py" for f in findings)

    outside = tmp_path / "outside.py"
    outside.write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(PreconditionError):
        redact.scan_source_files([outside], repo_root=repo)


# =============================================================================
# 5. core/consent.py
# =============================================================================


def test_consent_write_handles_real_lock_contention_and_retry(tmp_path: Path) -> None:
    original = consent.write_consent(
        tier=consent.ConsentTier.LOCAL_ASSIST, updated_by="setup", config_home=tmp_path,
    )
    with FileLock(tmp_path / "privacy.lock"):
        with pytest.raises(LockContentionError) as blocked:
            consent.write_consent(
                tier=consent.ConsentTier.LOCAL_ONLY, project_roots=[], updated_by="withdrawal",
                config_home=tmp_path, deadline=Deadline.from_timeout(0.05),
            )
        assert blocked.value.error_code == "LOCK_DEFERRED"
        assert consent.read_consent(config_home=tmp_path).record == original

    withdrawn = consent.write_consent(
        tier=consent.ConsentTier.LOCAL_ONLY, project_roots=[], updated_by="withdrawal",
        config_home=tmp_path,
    )
    decision = consent.read_consent(config_home=tmp_path)
    assert decision.state is consent.ConsentState.WITHDRAWN
    assert decision.record == withdrawn
    assert withdrawn.choice_revision == original.choice_revision + 1


def test_consent_three_state_machine_and_monotonic_revision(tmp_path: Path) -> None:
    cfg = tmp_path / "cfg"
    queue_file = cfg / "pending_queue.jsonl"

    # Missing -> WITHDRAWN without creating privacy.json
    d0 = consent.read_consent(config_home=cfg)
    assert d0.state is consent.ConsentState.WITHDRAWN
    assert d0.record is None
    assert not (cfg / "privacy.json").exists()

    # Write revision 1 -> 2 -> 3 monotonically
    proj_a = tmp_path / "proj_a"
    proj_b = tmp_path / "proj_b"
    proj_a.mkdir()
    proj_b.mkdir()

    r1 = consent.write_consent(
        tier=consent.ConsentTier.LOCAL_ASSIST,
        project_roots=[str(proj_a)],
        updated_by="cli",
        config_home=cfg,
    )
    assert r1.choice_revision == 1
    assert r1.schema == "mindie-consent/1"

    assert consent.evaluate_consent("kb_distill_local", project_path=proj_a / "x.py", config_home=cfg).state is consent.ConsentState.ALLOWED
    assert consent.evaluate_consent("kb_distill_local", project_path=proj_b / "y.py", config_home=cfg).state is consent.ConsentState.WITHDRAWN
    assert consent.evaluate_consent("kb_publish_public", project_path=proj_a, config_home=cfg).state is consent.ConsentState.WITHDRAWN
    assert consent.evaluate_consent("diag_report_public", config_home=cfg).state is consent.ConsentState.WITHDRAWN

    r2 = consent.write_consent(
        tier=consent.ConsentTier.CONTRIBUTE_ALL,
        updated_by="cli",
        config_home=cfg,
    )
    assert r2.choice_revision == 2
    assert r2.project_roots == r1.project_roots
    assert consent.evaluate_consent("kb_publish_public", project_path=proj_a, config_home=cfg).state is consent.ConsentState.ALLOWED
    # REQ-026: fail-closed when project_roots is non-empty and project_path is None
    assert consent.evaluate_consent("diag_report_public", config_home=cfg).state is consent.ConsentState.WITHDRAWN
    assert consent.evaluate_consent("diag_report_public", project_path=proj_a, config_home=cfg).state is consent.ConsentState.ALLOWED

    r3 = consent.write_consent(
        tier=consent.ConsentTier.LOCAL_ONLY,
        updated_by="user",
        config_home=cfg,
    )
    assert r3.choice_revision == 3
    assert (cfg / "privacy.lock").exists()
    assert consent.read_consent(config_home=cfg).state is consent.ConsentState.WITHDRAWN
    # Stage 4 §3.4(D) / AC-KB-09: local-only permits zero-network local redacted distillation,
    # while keeping public KB publish and public diagnostics reporting strictly withdrawn.
    assert consent.evaluate_consent("kb_distill_local", project_path=proj_a, config_home=cfg).state is consent.ConsentState.ALLOWED
    assert consent.evaluate_consent("kb_publish_public", project_path=proj_a, config_home=cfg).state is consent.ConsentState.WITHDRAWN
    assert consent.evaluate_consent("diag_report_public", config_home=cfg).state is consent.ConsentState.WITHDRAWN

    # Corrupt JSON -> UNAVAILABLE, preserving corrupt privacy.json AND pending queue intact
    queue_file.write_text('{"queued": 1}\n', encoding="utf-8")
    corrupt_bytes = "{broken json"
    (cfg / "privacy.json").write_text(corrupt_bytes, encoding="utf-8")

    d_corrupt = consent.read_consent(config_home=cfg)
    assert d_corrupt.state is consent.ConsentState.UNAVAILABLE
    assert d_corrupt.record is None
    assert consent.evaluate_consent("diag_report_public", config_home=cfg).state is consent.ConsentState.UNAVAILABLE
    assert (cfg / "privacy.json").read_text(encoding="utf-8") == corrupt_bytes
    assert queue_file.read_text(encoding="utf-8") == '{"queued": 1}\n'

    # Invalid schema -> UNAVAILABLE without deleting file
    bad_schema = json.dumps({"schema": "wrong/0", "tier": "contribute-all"})
    (cfg / "privacy.json").write_text(bad_schema, encoding="utf-8")
    assert consent.read_consent(config_home=cfg).state is consent.ConsentState.UNAVAILABLE
    assert (cfg / "privacy.json").read_text(encoding="utf-8") == bad_schema
