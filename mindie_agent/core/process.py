# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Managed subprocess execution and safe PID liveness primitives.

[Role] Sole subprocess-spawning engine (run_owned, spawn_owned) and cross-platform PID liveness /
start-signature verification without raw kill-zero probes.
[Invariants]
- Imports only Tier-0/Tier-1 core modules (outcome, platform, result) and Python stdlib.
- Windows spawns use CreateProcessW(CREATE_NO_WINDOW | CREATE_SUSPENDED) bound to a
  nested Job Object (KILL_ON_JOB_CLOSE) before ResumeThread; zero console popups.
- POSIX spawns use start_new_session=True (and Linux PR_SET_PDEATHSIG + ppid guard for
  spawn_owned), killpg(SIGTERM -> grace -> SIGKILL), and decoupled bounded pipe draining to EOF.
- All I/O exception handlers check `except TimeoutError: raise` before `except OSError:`.
[Timeouts & Locks] All waits are bounded by Deadline/timeout and optional CancellationToken;
OwnedProcess uses a lightweight internal RLock only around handle/state transitions.
[Side-Effect Policy] Zero side effects on import; run_owned reaps trees before return and
OwnedProcess context exit/close terminates and reaps live process trees cleanly.
"""

from __future__ import annotations

import contextlib
import ctypes
import errno
import os
import platform
import select
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, BinaryIO, Literal, Protocol, cast
from uuid import UUID

from mindie_agent.core.outcome import Deadline, OutcomeState, PreconditionError
from mindie_agent.core.platform import (
    _WINDOWS_CTYPES,
    PlatformKind,
    _native_pointer,
    _NativeFunction,
    _notify_degraded,
    current_platform,
    verify_pe32_gui_subsystem,
    which_native,
)
from mindie_agent.core.result import CancellationToken

__all__ = [
    "BoundedPipeCapture",
    "Deadline",
    "finalize_pipe_capture",
    "terminate_posix_process",
    "terminate_win32_process",
    "CancellationToken",
    "ProcessSpec",
    "ProcessOutcome",
    "ProcessStartSignature",
    "SpawnSpec",
    "OwnedProcess",
    "new_cancellation_token",
    "run_owned",
    "spawn_owned",
    "process_start_signature",
    "pid_start_token",
    "pid_is_alive",
]

_CHUNK_BYTES = 65536
_LOOPBACK_NO_PROXY = ("127.0.0.1", "localhost", "::1")
_PROC_PIDTBSDINFO = 3
_MACOS_SZOMB = 5
_LINUX_PR_SET_PDEATHSIG = 1
_DEFAULT_PDEATHSIG: int | None = (
    cast(int | None, getattr(signal, "SIGKILL", None)) if sys.platform == "linux" else None
)
_WIN_PIPE_BUFFER_SIZE = 65536
_WIN_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_WIN_STILL_ACTIVE = 259
_WIN_ERROR_ACCESS_DENIED = 5
_WIN_CREATE_NO_WINDOW = 0x08000000
_WIN_CREATE_SUSPENDED = 0x00000004
_WIN_CREATE_UNICODE_ENVIRONMENT = 0x00000400
_WIN_STARTF_USESTDHANDLES = 0x00000100
_WIN_HANDLE_FLAG_INHERIT = 0x00000001
_WIN_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
_WIN_JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
_WIN_JOB_EXTENDED_LIMIT_INFO = 9
_WIN_WAIT_OBJECT_0 = 0x00000000
_WIN_WAIT_TIMEOUT = 0x00000102
_WIN_INFINITE = 0xFFFFFFFF
_WIN_GENERIC_READ = 0x80000000
_WIN_GENERIC_WRITE = 0x40000000
_WIN_FILE_SHARE_READ = 0x00000001
_WIN_FILE_SHARE_WRITE = 0x00000002
_WIN_OPEN_EXISTING = 3
_WIN_INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

_LINUX_PROC_ROOT = Path("/proc")
_LINUX_BOOT_ID_PATH = _LINUX_PROC_ROOT / "sys/kernel/random/boot_id"
_BOOT_ID_CACHE: str | None = None
_DARWIN_LIBC: ctypes.CDLL | None = None
_LINUX_LIBC: ctypes.CDLL | None = None
if TYPE_CHECKING:
    _WinHandle = ctypes.c_void_p | int
_WIN32_KERNEL32: _Win32Kernel | None = None


class _Win32Kernel(Protocol):
    CreatePipe: _NativeFunction[int]
    CreateFileW: _NativeFunction[_WinHandle | None]
    SetHandleInformation: _NativeFunction[int]
    CreateProcessW: _NativeFunction[int]
    CreateJobObjectW: _NativeFunction[_WinHandle | None]
    SetInformationJobObject: _NativeFunction[int]
    AssignProcessToJobObject: _NativeFunction[int]
    ResumeThread: _NativeFunction[int]
    WaitForSingleObject: _NativeFunction[int]
    TerminateJobObject: _NativeFunction[int]
    TerminateProcess: _NativeFunction[int]
    GenerateConsoleCtrlEvent: _NativeFunction[int]
    GetExitCodeProcess: _NativeFunction[int]
    CloseHandle: _NativeFunction[int]


class _Win32ProcessIdentity(Protocol):
    OpenProcess: _NativeFunction[int | None]
    GetExitCodeProcess: _NativeFunction[int]
    GetProcessTimes: _NativeFunction[int]
    CloseHandle: _NativeFunction[int]


class _Win32CRT(Protocol):
    def open_osfhandle(self, handle: int, flags: int, /) -> int: ...


class _ThreadSafeCancellationToken:
    """Default thread-safe CancellationToken implementation."""

    __slots__ = ("_event", "_lock", "_reason", "_waiters")

    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._reason: str | None = None
        self._waiters: set[threading.Event] = set()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def cancel(self, reason: str = "cancelled") -> None:
        with self._lock:
            if self._reason is None:
                self._reason = reason
            self._event.set()
            waiters = tuple(self._waiters)
        for ev in waiters:
            ev.set()

    @property
    def reason(self) -> str | None:
        with self._lock:
            return self._reason

    def _register_waiter(self, ev: threading.Event) -> None:
        with self._lock:
            if self._event.is_set():
                ev.set()
            else:
                self._waiters.add(ev)

    def _unregister_waiter(self, ev: threading.Event) -> None:
        with self._lock:
            self._waiters.discard(ev)


def new_cancellation_token() -> CancellationToken:
    """Create a new thread-safe CancellationToken."""
    return _ThreadSafeCancellationToken()


@dataclass(frozen=True, slots=True)
class ProcessSpec:
    """Managed subprocess execution specification with decoupled 16 MiB capture cap."""

    argv: tuple[str, ...]
    deadline: Deadline
    cwd: Path | None = None
    env_overrides: tuple[tuple[str, str], ...] = ()
    env_unset: tuple[str, ...] = ()
    stdin_bytes: bytes | None = None
    max_capture_bytes: int = 16 * 1024 * 1024
    display_max_bytes: int | None = None
    memory_limit_bytes: int | None = None
    kill_tree: bool = True
    bypass_proxy_loopback: bool = False
    require_gui_pe32: bool = False
    cancel_token: CancellationToken | None = None


@dataclass(frozen=True, slots=True)
class ProcessOutcome:
    """Immutable result of a managed subprocess invocation."""

    outcome: OutcomeState
    exit_code: int | None
    stdout: bytes
    stderr: bytes
    stdout_truncated: bool
    stderr_truncated: bool
    timed_out: bool
    cancelled: bool
    elapsed_ms: float
    pid: int | None = None
    reportable: bool = True
    output_errors: tuple[tuple[Literal["stdout", "stderr"], str], ...] = ()


@dataclass(frozen=True, slots=True)
class ProcessStartSignature:
    """OS-verified PID + process creation identity defending against PID reuse."""

    pid: int
    start_token: str
    platform: PlatformKind


@dataclass(frozen=True, slots=True)
class SpawnSpec:
    """Long-lived managed subprocess specification for streaming pipe ownership."""

    argv: tuple[str, ...]
    cwd: Path | None = None
    env_overrides: tuple[tuple[str, str], ...] = ()
    env_unset: tuple[str, ...] = ()
    stdin_pipe: bool = True
    stdout_pipe: bool = True
    stderr_pipe: bool = True
    start_new_session: bool = True
    kill_tree: bool = True
    pdeathsig: int | None = _DEFAULT_PDEATHSIG
    pass_fds: tuple[int, ...] = ()
    memory_limit_bytes: int | None = None
    bypass_proxy_loopback: bool = False
    require_gui_pe32: bool = False


class OwnedProcess:
    """Live managed subprocess handle with streaming pipes and tree-termination ownership."""

    __slots__ = (
        "_pid",
        "_stdin",
        "_stdout",
        "_stderr",
        "_kill_tree",
        "_start_new_session",
        "_returncode",
        "_closed",
        "_lock",
        "_proc",
        "_win_kernel32",
        "_win_h_process",
        "_win_h_job",
        "_win_active_waits",
        "_win_close_pending",
        "_last_terminate_error",
    )

    def __init__(
        self,
        *,
        pid: int,
        stdin: BinaryIO | None,
        stdout: BinaryIO | None,
        stderr: BinaryIO | None,
        kill_tree: bool,
        start_new_session: bool,
        proc: subprocess.Popen[bytes] | None = None,
        win_kernel32: _Win32Kernel | None = None,
        win_h_process: _WinHandle | None = None,
        win_h_job: _WinHandle | None = None,
    ) -> None:
        self._pid = int(pid)
        self._stdin = stdin
        self._stdout = stdout
        self._stderr = stderr
        self._kill_tree = kill_tree
        self._start_new_session = start_new_session
        self._returncode: int | None = None
        self._closed = False
        self._lock = threading.RLock()
        self._proc = proc
        self._win_kernel32 = win_kernel32
        self._win_h_process = win_h_process
        self._win_h_job = win_h_job
        self._win_active_waits = 0
        self._win_close_pending = False
        self._last_terminate_error: str | None = None

    @property
    def pid(self) -> int:
        return self._pid

    @property
    def stdin(self) -> BinaryIO | None:
        return self._stdin

    @property
    def stdout(self) -> BinaryIO | None:
        return self._stdout

    @property
    def stderr(self) -> BinaryIO | None:
        return self._stderr

    @property
    def returncode(self) -> int | None:
        if self._returncode is not None:
            return self._returncode
        if self._proc is not None:
            return self._proc.returncode
        return None

    def __repr__(self) -> str:
        return f"OwnedProcess(pid={self._pid}, returncode={self.returncode!r})"

    def _close_win_job_locked(self) -> None:
        if self._win_h_job:
            _win32_close_handle(cast(_Win32Kernel, self._win_kernel32), self._win_h_job)
            self._win_h_job = None

    def _close_win_handles_locked(self) -> None:
        self._close_win_job_locked()
        if self._win_h_process:
            if self._win_active_waits == 0:
                _win32_close_handle(cast(_Win32Kernel, self._win_kernel32), self._win_h_process)
                self._win_h_process = None
                self._win_close_pending = False
            else:
                self._win_close_pending = True

    def poll(self) -> int | None:
        """Check whether the child has exited without blocking; return exit code or None."""
        returncode = self._returncode
        if returncode is not None:
            return returncode
        if self._proc is not None:
            rc = self._proc.poll()
            if rc is not None:
                self._returncode = rc
            return rc
        with self._lock:
            if self._returncode is not None:
                return self._returncode
            h_proc = self._win_h_process
            if not h_proc:
                return self._returncode
            kernel32 = cast(_Win32Kernel, self._win_kernel32)
            wait_rc = kernel32.WaitForSingleObject(h_proc, 0)
            if wait_rc == _WIN_WAIT_TIMEOUT:
                return None
            raw_code = ctypes.c_uint32(0)
            if kernel32.GetExitCodeProcess(h_proc, ctypes.byref(raw_code)):
                self._returncode = int(raw_code.value)
            else:
                self._returncode = -1
            return self._returncode

    def wait(self, timeout: float | None = None) -> int:
        """Wait for child termination and return exit code; raises TimeoutError on timeout."""
        if self._returncode is not None:
            return self._returncode
        if self._proc is not None:
            try:
                rc = self._proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError(f"Process {self._pid} did not exit within {timeout}s") from exc
            self._returncode = rc
            return rc
        return self._wait_win32(timeout)

    def _wait_win32(self, timeout: float | None) -> int:
        with self._lock:
            if self._returncode is not None:
                return self._returncode
            h_proc = self._win_h_process
            if not h_proc:
                raise OSError(f"Process handle already closed for pid {self._pid}")
            self._win_active_waits += 1
        kernel32 = cast(_Win32Kernel, self._win_kernel32)
        try:
            deadline_mono = None if timeout is None else (time.monotonic() + max(0.0, timeout))
            while True:
                if deadline_mono is None:
                    wait_ms = _WIN_INFINITE
                else:
                    rem = deadline_mono - time.monotonic()
                    wait_ms = 0 if rem <= 0.0 else max(1, min(int(rem * 1000), 0x7FFFFFFF))
                wait_rc = kernel32.WaitForSingleObject(h_proc, wait_ms)
                if wait_rc == _WIN_WAIT_OBJECT_0:
                    break
                if wait_rc == _WIN_WAIT_TIMEOUT:
                    if deadline_mono is None or time.monotonic() >= deadline_mono:
                        raise TimeoutError(f"Process {self._pid} did not exit within {timeout}s")
                    continue
                raise _win32_error()
            raw_code = ctypes.c_uint32(0)
            if kernel32.GetExitCodeProcess(h_proc, ctypes.byref(raw_code)):
                rc = int(raw_code.value)
            else:
                rc = -1
            with self._lock:
                self._returncode = rc
                return rc
        finally:
            with self._lock:
                self._win_active_waits -= 1
                if self._win_close_pending and self._win_active_waits == 0:
                    self._close_win_handles_locked()

    def send_signal(self, sig: int) -> None:
        """Send an OS signal to the child process if it is still running."""
        if self.poll() is not None:
            return
        if self._proc is not None:
            try:
                self._proc.send_signal(sig)
            except TimeoutError:
                raise
            except OSError as exc:
                if exc.errno == errno.ESRCH:
                    return
                if exc.errno == errno.EPERM and self.poll() is not None:
                    return
                raise
            return
        with self._lock:
            if self._returncode is not None or not self._win_h_process:
                return
            kernel32 = cast(_Win32Kernel, self._win_kernel32)
            term_sigs: set[int] = {signal.SIGTERM}
            signal_members: Mapping[str, object] = vars(signal)
            sigkill = cast(int | None, signal_members.get("SIGKILL"))
            if sigkill is not None:
                term_sigs.add(sigkill)
            if sig in term_sigs:
                if self._kill_tree and self._win_h_job:
                    kernel32.TerminateJobObject(self._win_h_job, 137)
                else:
                    kernel32.TerminateProcess(self._win_h_process, 137)
                return
            ctrl_sigs = {
                s
                for s in (
                    cast(int | None, signal_members.get("CTRL_C_EVENT")),
                    cast(int | None, signal_members.get("CTRL_BREAK_EVENT")),
                )
                if s is not None
            }
            if sig in ctrl_sigs:
                kernel32.GenerateConsoleCtrlEvent(int(sig), int(self._pid))
                return
            raise ValueError(f"Unsupported signal on Windows: {sig}")

    def terminate_tree(self, grace_s: float = 0.5) -> int | None:
        """Terminate the managed process (and its process tree when kill_tree=True) and reap it."""
        grace = max(0.0, grace_s)
        if self._proc is not None:
            return self._terminate_tree_posix(grace)
        return self._terminate_tree_win32(grace)

    def _terminate_tree_posix(self, grace: float) -> int | None:
        assert self._proc is not None
        use_pgid = self._kill_tree and self._start_new_session
        if self.poll() is not None:
            if use_pgid and _signal_posix_target(self._proc, signal.SIGTERM, use_pgid=True):
                if grace > 0.0:
                    time.sleep(grace)
                _signal_posix_target(self._proc, signal.SIGKILL, use_pgid=True)
            return self._returncode

        _signal_posix_target(self._proc, signal.SIGTERM, use_pgid=use_pgid)
        if grace > 0.0:
            with contextlib.suppress(subprocess.TimeoutExpired):
                self._proc.wait(timeout=grace)

        if self._proc.poll() is None:
            _signal_posix_target(self._proc, signal.SIGKILL, use_pgid=use_pgid)
            try:
                self._proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                _signal_posix_target(self._proc, signal.SIGKILL, use_pgid=use_pgid)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    self._proc.wait(timeout=2.0)
        elif use_pgid:
            # Leader exited during grace; sweep any SIGTERM-ignoring grandchildren in the pgid.
            _signal_posix_target(self._proc, signal.SIGKILL, use_pgid=True)

        self._returncode = self._proc.returncode
        return self._returncode

    def _terminate_tree_win32(self, grace: float) -> int | None:
        with self._lock:
            h_job = self._win_h_job
            h_proc = self._win_h_process
            if h_job:
                terminate_win32_process(cast(_Win32Kernel, self._win_kernel32), h_proc, job_handle=h_job)
                self._close_win_job_locked()
            elif h_proc and self._returncode is None:
                terminate_win32_process(cast(_Win32Kernel, self._win_kernel32), h_proc)
        if h_proc and self.poll() is None:
            try:
                self._wait_win32(max(grace, 5.0))
            except TimeoutError as exc:
                self._last_terminate_error = f"win32_terminate_wait_timeout:{exc}"
            except OSError as exc:
                _notify_degraded("win32_terminate_wait_failed", f"{type(exc).__name__} (errno={exc.errno})")
        with self._lock:
            self._close_win_handles_locked()
            return self._returncode

    def close(self) -> None:
        """Close all stdio pipes, terminate/reap if still running, and release OS handles."""
        for stream in (self._stdin, self._stdout, self._stderr):
            if stream is None:
                continue
            try:
                stream.close()
            except TimeoutError:
                raise
            except (OSError, ValueError) as exc:
                _notify_degraded("process_stream_close_failed", f"{type(exc).__name__} (errno={exc.errno if isinstance(exc, OSError) else None})")
        if self.poll() is None:
            self.terminate_tree()
        with self._lock:
            if self._proc is None:
                self._close_win_handles_locked()
            self._closed = True

    def __enter__(self) -> OwnedProcess:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class BoundedPipeCapture:
    """Drains a binary pipe completely to EOF while bounding retained memory."""

    __slots__ = ("_buf", "read_error", "truncated", "total_bytes")

    def __init__(self) -> None:
        self._buf = bytearray()
        self.read_error: OSError | ValueError | None = None
        self.truncated = False
        self.total_bytes = 0

    def drain_stream(
        self,
        stream: BinaryIO | None,
        limit_bytes: int,
        *,
        consume_chunk: Callable[[bytes], None] | None = None,
    ) -> None:
        """Drain and close a pipe, delivering chunks even after the retention cap."""
        if stream is None:
            return
        read: object
        read = getattr(stream, "read1", stream.read)
        read_chunk = cast(Callable[[int], bytes], read)
        try:
            while True:
                try:
                    chunk = read_chunk(_CHUNK_BYTES)
                except TimeoutError as exc:
                    self.read_error = exc
                    raise
                except (OSError, ValueError) as exc:
                    self.read_error = exc
                    break
                if not chunk:
                    break
                self.total_bytes += len(chunk)
                remaining = max(0, limit_bytes - len(self._buf))
                self._buf.extend(chunk[:remaining])
                self.truncated |= len(chunk) > remaining
                if consume_chunk is not None:
                    consume_chunk(chunk)
        finally:
            try:
                stream.close()
            except TimeoutError:
                raise
            except OSError as exc:
                _notify_degraded("output_stream_close_failed", f"{type(exc).__name__} (errno={exc.errno})")

    def finalize(self, display_max_bytes: int | None) -> tuple[bytes, bool]:
        if display_max_bytes is not None:
            cap = max(0, display_max_bytes)
            if len(self._buf) > cap:
                return bytes(self._buf[:cap]), True
            return bytes(self._buf), self.truncated or (self.total_bytes > cap)
        return bytes(self._buf), self.truncated


def finalize_pipe_capture(
    capture: BoundedPipeCapture, reader: threading.Thread, display_max_bytes: int | None = None,
) -> tuple[bytes, bool]:
    """Return retained output and mark failed or still-running readers as incomplete."""
    incomplete = reader.is_alive() or capture.read_error is not None
    output, truncated = capture.finalize(display_max_bytes)
    return output, truncated or incomplete


def _pipe_read_errors(
    stdout: BoundedPipeCapture, stderr: BoundedPipeCapture,
) -> tuple[tuple[Literal["stdout", "stderr"], str], ...]:
    errors: list[tuple[Literal["stdout", "stderr"], str]] = []
    streams: tuple[tuple[Literal["stdout", "stderr"], BoundedPipeCapture], ...] = (
        ("stdout", stdout), ("stderr", stderr),
    )
    for name, capture in streams:
        if (error := capture.read_error) is not None:
            errors.append((name, f"{type(error).__name__}: {error}"))
    return tuple(errors)


def _build_env(spec: ProcessSpec | SpawnSpec) -> dict[str, str]:
    env = dict(os.environ)
    if spec.env_unset:
        if os.name == "nt":
            unset_upper = {k.upper() for k in spec.env_unset}
            for existing_key in [k for k in env if k.upper() in unset_upper]:
                del env[existing_key]
        else:
            for key in spec.env_unset:
                env.pop(key, None)
    for key, value in spec.env_overrides:
        env[key] = value
    if spec.bypass_proxy_loopback:
        for var in ("NO_PROXY", "no_proxy"):
            existing = [item.strip() for item in env.get(var, "").split(",") if item.strip()]
            for host in _LOOPBACK_NO_PROXY:
                if host not in existing:
                    existing.append(host)
            env[var] = ",".join(existing)
    return env


def _signal_posix_target(
    proc: subprocess.Popen[bytes],
    sig: int,
    *,
    use_pgid: bool,
) -> bool:
    """Deliver a POSIX signal to a process group or process, tolerating ESRCH/EPERM."""
    try:
        if use_pgid:
            os.killpg(proc.pid, sig)
        else:
            proc.send_signal(sig)
        return True
    except TimeoutError:
        raise
    except OSError as exc:
        if exc.errno in (errno.ESRCH, errno.EPERM):
            return False
        return False


_LINUX_SYS_PIDFD_OPEN = 434
_LINUX_PIDFD_UNIFIED_ARCHES = frozenset(
    {"x86_64", "amd64", "aarch64", "arm64", "riscv64", "i386", "i686", "armv7l", "ppc64le", "s390x"}
)


def _get_linux_libc() -> ctypes.CDLL:
    global _LINUX_LIBC
    if _LINUX_LIBC is None:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.prctl.argtypes = [
            ctypes.c_int,
            ctypes.c_ulong,
            ctypes.c_ulong,
            ctypes.c_ulong,
            ctypes.c_ulong,
        ]
        libc.prctl.restype = ctypes.c_int
        if hasattr(libc, "syscall"):
            libc.syscall.restype = ctypes.c_long
        _LINUX_LIBC = libc
    return _LINUX_LIBC


def _get_linux_prctl() -> Callable[[int, int, int, int, int], int]:
    """Resolve libc.prctl in the parent process prior to fork."""
    return cast(Callable[[int, int, int, int, int], int], _get_linux_libc().prctl)


class _PidfdUnset:
    pass


_PIDFD_UNSET = _PidfdUnset()


def _open_linux_pidfd(
    pid: int,
    *,
    pidfd_open_fn: Callable[[int], int] | _PidfdUnset | None = _PIDFD_UNSET,
) -> int:
    """Open a Linux pidfd via os.pidfd_open or raw SYS_pidfd_open=434 (for uv/manylinux Python builds)."""
    open_pidfd = (
        cast(Callable[[int], int] | None, getattr(os, "pidfd_open", None))
        if pidfd_open_fn is _PIDFD_UNSET else cast(Callable[[int], int] | None, pidfd_open_fn)
    )
    if open_pidfd is not None:
        return int(open_pidfd(pid))
    if pid <= 0 or pid > 0x7FFFFFFF:
        raise OverflowError("pid out of range")
    if platform.machine().lower() not in _LINUX_PIDFD_UNIFIED_ARCHES:
        raise OSError(errno.ENOSYS, "SYS_pidfd_open syscall number unsupported on architecture")
    libc = _get_linux_libc()
    syscall_fn: object
    syscall_fn = getattr(libc, "syscall", None)
    syscall = cast(_NativeFunction[int] | None, syscall_fn)
    if syscall is None:
        raise OSError(errno.ENOSYS, "libc.syscall unavailable")
    ctypes.set_errno(0)
    fd = int(syscall(ctypes.c_long(_LINUX_SYS_PIDFD_OPEN), ctypes.c_int(pid), ctypes.c_uint(0)))
    if fd < 0:
        err = ctypes.get_errno() or errno.ENOSYS
        raise OSError(err, os.strerror(err))
    return fd


@contextlib.contextmanager
def _linux_exit_poller(pid: int) -> Iterator[select.poll | None]:
    """Wake on Linux child exit without relying on Popen.wait's timed polling."""
    host_platform = sys.platform
    if not host_platform.startswith("linux"):
        yield None
        return
    try:
        fd = _open_linux_pidfd(pid)
    except TimeoutError:
        raise
    except OSError as exc:
        _notify_degraded("process_exit_poll_unavailable", str(exc))
        yield None
        return
    try:
        poller = select.poll()
        poller.register(fd, select.POLLIN)
        yield poller
    finally:
        os.close(fd)


def _build_linux_preexec_fn(
    *,
    start_new_session: bool,
    pdeathsig: int,
    expected_ppid: int,
    prctl_fn: Callable[[int, int, int, int, int], object],
    setsid_fn: Callable[[], int] | None = None,
    getppid_fn: Callable[[], int] = os.getppid,
    exit_fn: Callable[[int], object] = os._exit,
) -> Callable[[], None]:
    """Build Linux post-fork hook: optional setsid -> PR_SET_PDEATHSIG -> ppid guard."""
    sig = int(pdeathsig)
    resolved_setsid = setsid_fn if setsid_fn is not None else cast(Callable[[], int] | None, getattr(os, "setsid", None))
    if start_new_session and resolved_setsid is None:
        raise RuntimeError("os.setsid is unavailable on this platform")

    def _preexec() -> None:
        if start_new_session and resolved_setsid is not None:
            resolved_setsid()
        prctl_fn(_LINUX_PR_SET_PDEATHSIG, sig, 0, 0, 0)
        if getppid_fn() != expected_ppid:
            exit_fn(137)

    return _preexec


def _resolve_gui_target(exe: str) -> Path:
    candidate = Path(exe)
    if candidate.exists():
        return candidate
    resolved = which_native(exe)
    return resolved if resolved is not None else candidate


def _write_stdin_stream(stream: BinaryIO | None, data: bytes) -> None:
    if stream is None:
        return
    try:
        view = memoryview(data)
        offset = 0
        while offset < len(view):
            written = cast(int | None, stream.write(view[offset : offset + _CHUNK_BYTES]))
            if written is None:
                offset += _CHUNK_BYTES
            elif written <= 0:
                break
            else:
                offset += written
        stream.flush()
    except TimeoutError:
        raise
    except OSError as exc:
        _notify_degraded("stdin_write_failed", f"{type(exc).__name__} (errno={exc.errno})")
        return
    finally:
        try:
            stream.close()
        except TimeoutError:
            raise
        except OSError as exc:
            _notify_degraded("stdin_close_failed", f"{type(exc).__name__} (errno={exc.errno})")


def terminate_posix_process(
    proc: subprocess.Popen[bytes],
    *,
    kill_tree: bool,
    grace_s: float,
    readers: tuple[threading.Thread, ...] = (),
) -> None:
    """Terminate and reap a POSIX child, optionally draining through the grace period."""
    def _signal_target(sig: int) -> None:
        try:
            if kill_tree:
                os.killpg(proc.pid, sig)
            else:
                proc.send_signal(sig)
        except TimeoutError:
            raise
        except OSError as exc:
            _notify_degraded("process_signal_failed", f"{type(exc).__name__} (errno={exc.errno})")
            return

    _signal_target(signal.SIGTERM)
    deadline_grace = time.monotonic() + max(0.0, min(grace_s, 5.0))
    remaining = max(0.0, deadline_grace - time.monotonic())
    if remaining > 0.0:
        try:
            proc.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            _signal_target(signal.SIGKILL)

    if kill_tree:
        for reader in readers:
            rem_join = max(0.0, deadline_grace - time.monotonic())
            if rem_join > 0.0:
                reader.join(timeout=rem_join)
        _signal_target(signal.SIGKILL)
    elif proc.poll() is None:
        _signal_target(signal.SIGKILL)

    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        _signal_target(signal.SIGKILL)
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired as exc:
            _notify_degraded("process_exit_unconfirmed", type(exc).__name__)
            return


def _run_owned_posix(
    spec: ProcessSpec,
    env: dict[str, str],
    started_monotonic: float,
) -> ProcessOutcome:
    preexec_fn: Callable[[], None] | None = None
    popen_new_session = True
    host_platform = sys.platform
    if host_platform == "linux":
        prctl_fn = _get_linux_prctl()
        preexec_fn = _build_linux_preexec_fn(
            start_new_session=True,
            pdeathsig=signal.SIGKILL,
            expected_ppid=os.getpid(),
            prctl_fn=prctl_fn,
        )
        popen_new_session = False
    try:
        proc = subprocess.Popen(
            list(spec.argv),
            stdin=subprocess.PIPE if spec.stdin_bytes is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(spec.cwd) if spec.cwd is not None else None,
            env=env,
            start_new_session=popen_new_session,
            preexec_fn=preexec_fn,
            close_fds=True,
        )
    except TimeoutError:
        raise
    except OSError as exc:
        elapsed_ms = (time.monotonic() - started_monotonic) * 1000.0
        return ProcessOutcome(
            outcome=OutcomeState.FAILED,
            exit_code=None,
            stdout=b"",
            stderr=f"{type(exc).__name__}: {exc}".encode("utf-8", errors="replace"),
            stdout_truncated=False,
            stderr_truncated=False,
            timed_out=False,
            cancelled=False,
            elapsed_ms=elapsed_ms,
            pid=None,
            reportable=True,
        )

    out_cap = BoundedPipeCapture()
    err_cap = BoundedPipeCapture()
    out_thread = threading.Thread(
        target=out_cap.drain_stream,
        args=(proc.stdout, spec.max_capture_bytes),
        daemon=True,
    )
    err_thread = threading.Thread(
        target=err_cap.drain_stream,
        args=(proc.stderr, spec.max_capture_bytes),
        daemon=True,
    )
    out_thread.start()
    err_thread.start()

    in_thread: threading.Thread | None = None
    if spec.stdin_bytes is not None:
        in_thread = threading.Thread(
            target=_write_stdin_stream,
            args=(proc.stdin, spec.stdin_bytes),
            daemon=True,
        )
        in_thread.start()

    timed_out = False
    cancelled = False
    with _linux_exit_poller(proc.pid) as poller:
        while proc.poll() is None:
            if spec.cancel_token is not None and spec.cancel_token.is_cancelled:
                cancelled = True
                break
            remaining = spec.deadline.remaining_s()
            if spec.deadline.is_expired() or remaining <= 0.0:
                timed_out = True
                break
            wait_slice = min(remaining, 0.02 if spec.cancel_token is not None else 0.2)
            if poller is not None:
                poller.poll(max(1, int(wait_slice * 1000)))
                continue
            try:
                proc.wait(timeout=max(0.001, wait_slice))
                break
            except subprocess.TimeoutExpired:
                continue

    if timed_out or cancelled:
        terminate_posix_process(
            proc,
            kill_tree=spec.kill_tree,
            grace_s=spec.deadline.cleanup_grace_s,
            readers=(out_thread, err_thread),
        )

    out_thread.join(timeout=0.0 if cancelled else max(0.0, spec.deadline.remaining_s()))
    err_thread.join(timeout=0.0 if cancelled else max(0.0, spec.deadline.remaining_s()))
    stdout_incomplete = out_thread.is_alive()
    stderr_incomplete = err_thread.is_alive()
    if (stdout_incomplete or stderr_incomplete) and not (timed_out or cancelled):
        timed_out = True
        if spec.kill_tree:
            _signal_posix_target(proc, signal.SIGKILL, use_pgid=True)
            out_thread.join(timeout=0.2)
            err_thread.join(timeout=0.2)
    if in_thread is not None:
        in_thread.join(timeout=0.0 if cancelled else max(0.0, min(1.0, spec.deadline.remaining_s())))

    exit_code = cast(int | None, proc.returncode)
    stdout_bytes, stdout_truncated = finalize_pipe_capture(out_cap, out_thread, spec.display_max_bytes)
    stderr_bytes, stderr_truncated = finalize_pipe_capture(err_cap, err_thread, spec.display_max_bytes)
    elapsed_ms = (time.monotonic() - started_monotonic) * 1000.0
    output_errors = _pipe_read_errors(out_cap, err_cap)
    succeeded = not timed_out and not cancelled and exit_code == 0 and not output_errors

    return ProcessOutcome(
        outcome=OutcomeState.SUCCEEDED if succeeded else OutcomeState.FAILED,
        exit_code=exit_code,
        stdout=stdout_bytes,
        stderr=stderr_bytes,
        stdout_truncated=stdout_truncated or stdout_incomplete,
        stderr_truncated=stderr_truncated or stderr_incomplete,
        timed_out=timed_out,
        cancelled=cancelled,
        elapsed_ms=elapsed_ms,
        pid=proc.pid,
        reportable=not cancelled,
        output_errors=output_errors,
    )


class _WinSecurityAttributes(ctypes.Structure):
    _fields_ = [
        ("nLength", ctypes.c_uint32),
        ("lpSecurityDescriptor", ctypes.c_void_p),
        ("bInheritHandle", ctypes.c_int),
    ]


class _WinStartupInfoW(ctypes.Structure):
    cb: int
    dwFlags: int
    hStdInput: _WinHandle | None
    hStdOutput: _WinHandle | None
    hStdError: _WinHandle | None

    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("lpReserved", ctypes.c_wchar_p),
        ("lpDesktop", ctypes.c_wchar_p),
        ("lpTitle", ctypes.c_wchar_p),
        ("dwX", ctypes.c_uint32),
        ("dwY", ctypes.c_uint32),
        ("dwXSize", ctypes.c_uint32),
        ("dwYSize", ctypes.c_uint32),
        ("dwXCountChars", ctypes.c_uint32),
        ("dwYCountChars", ctypes.c_uint32),
        ("dwFillAttribute", ctypes.c_uint32),
        ("dwFlags", ctypes.c_uint32),
        ("wShowWindow", ctypes.c_uint16),
        ("cbReserved2", ctypes.c_uint16),
        ("lpReserved2", ctypes.c_void_p),
        ("hStdInput", ctypes.c_void_p),
        ("hStdOutput", ctypes.c_void_p),
        ("hStdError", ctypes.c_void_p),
    ]


class _WinProcessInformation(ctypes.Structure):
    hProcess: int | None
    hThread: int | None
    dwProcessId: int

    _fields_ = [
        ("hProcess", ctypes.c_void_p),
        ("hThread", ctypes.c_void_p),
        ("dwProcessId", ctypes.c_uint32),
        ("dwThreadId", ctypes.c_uint32),
    ]


class _WinIoCounters(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class _WinJobBasicLimitInfo(ctypes.Structure):
    LimitFlags: int

    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", ctypes.c_uint32),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", ctypes.c_uint32),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", ctypes.c_uint32),
        ("SchedulingClass", ctypes.c_uint32),
    ]


class _WinJobExtendedLimitInfo(ctypes.Structure):
    BasicLimitInformation: _WinJobBasicLimitInfo
    JobMemoryLimit: int

    _fields_ = [
        ("BasicLimitInformation", cast(type[ctypes.Structure], _WinJobBasicLimitInfo)),
        ("IoInfo", cast(type[ctypes.Structure], _WinIoCounters)),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


def _win32_last_error() -> int:
    get_err = cast(Callable[[], int] | None, getattr(ctypes, "get_last_error", None))
    return int(get_err()) if get_err is not None else 0


def _win32_error(code: int | None = None) -> OSError:
    err = _win32_last_error() if code is None else code
    win_err = cast(Callable[[int], OSError] | None, getattr(ctypes, "WinError", None))
    if win_err is not None:
        return win_err(err)
    return OSError(err, f"Win32 error {err}")


def _load_win32_kernel32() -> _Win32Kernel:
    global _WIN32_KERNEL32
    if _WIN32_KERNEL32 is not None:
        return _WIN32_KERNEL32
    kernel32 = cast(_Win32Kernel, _WINDOWS_CTYPES.WinDLL("kernel32", use_last_error=True))
    kernel32.CreatePipe.argtypes = [
        _native_pointer(ctypes.c_void_p),
        _native_pointer(ctypes.c_void_p),
        _native_pointer(cast(type[ctypes.Structure], _WinSecurityAttributes)),
        ctypes.c_uint32,
    ]
    kernel32.CreatePipe.restype = ctypes.c_int
    kernel32.CreateFileW.argtypes = [
        ctypes.c_wchar_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        _native_pointer(cast(type[ctypes.Structure], _WinSecurityAttributes)),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    kernel32.CreateFileW.restype = ctypes.c_void_p
    kernel32.SetHandleInformation.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
    kernel32.SetHandleInformation.restype = ctypes.c_int
    kernel32.CreateProcessW.argtypes = [
        ctypes.c_wchar_p,
        ctypes.c_wchar_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_wchar_p,
        _native_pointer(cast(type[ctypes.Structure], _WinStartupInfoW)),
        _native_pointer(cast(type[ctypes.Structure], _WinProcessInformation)),
    ]
    kernel32.CreateProcessW.restype = ctypes.c_int
    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
    kernel32.CreateJobObjectW.restype = ctypes.c_void_p
    kernel32.SetInformationJobObject.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint32,
    ]
    kernel32.SetInformationJobObject.restype = ctypes.c_int
    kernel32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    kernel32.AssignProcessToJobObject.restype = ctypes.c_int
    kernel32.ResumeThread.argtypes = [ctypes.c_void_p]
    kernel32.ResumeThread.restype = ctypes.c_uint32
    kernel32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    kernel32.WaitForSingleObject.restype = ctypes.c_uint32
    kernel32.TerminateJobObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    kernel32.TerminateJobObject.restype = ctypes.c_int
    kernel32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    kernel32.TerminateProcess.restype = ctypes.c_int
    kernel32.GenerateConsoleCtrlEvent.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    kernel32.GenerateConsoleCtrlEvent.restype = ctypes.c_int
    kernel32.GetExitCodeProcess.argtypes = [ctypes.c_void_p, _native_pointer(ctypes.c_uint32)]
    kernel32.GetExitCodeProcess.restype = ctypes.c_int
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = ctypes.c_int
    _WIN32_KERNEL32 = kernel32
    return kernel32


def terminate_win32_process(
    kernel32: _Win32Kernel, process_handle: ctypes.c_void_p | int | None, *,
    job_handle: ctypes.c_void_p | int | None = None,
) -> None:
    """Terminate a Win32 job or process through a caller-owned native handle."""
    if job_handle:
        kernel32.TerminateJobObject(job_handle, 137)
    elif process_handle:
        kernel32.TerminateProcess(process_handle, 137)


def _win32_close_handle(kernel32: _Win32Kernel, handle: ctypes.c_void_p | int | None) -> None:
    if handle:
        kernel32.CloseHandle(handle)


def _win32_make_pipe(
    kernel32: _Win32Kernel,
    *,
    parent_reads: bool,
    buffer_size: int = _WIN_PIPE_BUFFER_SIZE,
) -> tuple[ctypes.c_void_p, ctypes.c_void_p]:
    sa = _WinSecurityAttributes(ctypes.sizeof(cast(type[ctypes.Structure], _WinSecurityAttributes)), None, 1)
    read_h = ctypes.c_void_p()
    write_h = ctypes.c_void_p()
    if not kernel32.CreatePipe(
        ctypes.byref(read_h),
        ctypes.byref(write_h),
        ctypes.byref(sa),
        int(buffer_size),
    ):
        raise _win32_error()
    non_inherit = read_h if parent_reads else write_h
    if not kernel32.SetHandleInformation(non_inherit, _WIN_HANDLE_FLAG_INHERIT, 0):
        err = _win32_last_error()
        _win32_close_handle(kernel32, read_h)
        _win32_close_handle(kernel32, write_h)
        raise _win32_error(err)
    return read_h, write_h


def _win32_open_nul(kernel32: _Win32Kernel, *, writable: bool) -> ctypes.c_void_p:
    sa = _WinSecurityAttributes(ctypes.sizeof(cast(type[ctypes.Structure], _WinSecurityAttributes)), None, 1)
    access = _WIN_GENERIC_WRITE if writable else _WIN_GENERIC_READ
    handle = kernel32.CreateFileW(
        "NUL",
        access,
        _WIN_FILE_SHARE_READ | _WIN_FILE_SHARE_WRITE,
        ctypes.byref(sa),
        _WIN_OPEN_EXISTING,
        0,
        None,
    )
    if not handle or handle == _WIN_INVALID_HANDLE_VALUE:
        raise _win32_error()
    return ctypes.c_void_p(handle) if isinstance(handle, int) else handle


def _win32_assign_job(
    kernel32: _Win32Kernel,
    h_process: _WinHandle | None,
    *,
    memory_limit_bytes: int | None,
) -> _WinHandle:
    h_job = kernel32.CreateJobObjectW(None, None)
    if not h_job:
        raise _win32_error()
    try:
        limit_flags = _WIN_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        job_info = _WinJobExtendedLimitInfo()
        if memory_limit_bytes is not None:
            limit_flags |= _WIN_JOB_OBJECT_LIMIT_JOB_MEMORY
            job_info.JobMemoryLimit = int(memory_limit_bytes)
        job_info.BasicLimitInformation.LimitFlags = limit_flags
        if not kernel32.SetInformationJobObject(
            h_job,
            _WIN_JOB_EXTENDED_LIMIT_INFO,
            ctypes.byref(job_info),
            ctypes.sizeof(job_info),
        ):
            raise _win32_error()
        if not kernel32.AssignProcessToJobObject(h_job, h_process):
            raise _win32_error()
        return h_job
    except BaseException:
        _win32_close_handle(kernel32, h_job)
        raise


def _win32_wrap_pipe_handle(
    kernel32: _Win32Kernel,
    msvcrt_mod: _Win32CRT,
    handle: ctypes.c_void_p | int,
    *,
    writable: bool,
) -> BinaryIO:
    """Transfer OS handle ownership to a Python BinaryIO stream without double-close."""
    o_binary = cast(int, getattr(os, "O_BINARY", 0))
    flags = o_binary if writable else (os.O_RDONLY | o_binary)
    raw_handle = int(cast(int, handle.value)) if isinstance(handle, ctypes.c_void_p) else int(handle)
    try:
        fd = msvcrt_mod.open_osfhandle(raw_handle, flags)
    except BaseException:
        _win32_close_handle(kernel32, handle)
        raise
    try:
        return os.fdopen(fd, "wb" if writable else "rb")
    except BaseException:
        try:
            os.close(fd)
        except TimeoutError:
            raise
        except OSError as exc:
            _notify_degraded("pipe_fd_close_failed", f"{type(exc).__name__} (errno={exc.errno})")
        raise


_WIN32_CMD_UNSAFE_CHARS = frozenset("\r\n\x00\"%!")
_WIN32_CMD_QUOTE_CHARS = frozenset(" \t&|<>^();,=")


def _win32_quote_cmd_arg(arg: str, *, is_executable: bool = False) -> str:
    """Safely quote a single argument for cmd.exe /d /s /c batch dispatch (CVE-2024-24576)."""
    bad = next((ch for ch in arg if ch in _WIN32_CMD_UNSAFE_CHARS), None)
    if bad is not None:
        raise ValueError(
            f"Windows batch argument contains unsafe cmd.exe character {bad!r}; "
            "cannot safely pass through cmd.exe two-pass batch expansion"
        )
    if not is_executable and arg and not arg.endswith("\\") and not any(ch in _WIN32_CMD_QUOTE_CHARS for ch in arg):
        return arg
    trailing_bs = len(arg) - len(arg.rstrip("\\"))
    escaped = arg + ("\\" * trailing_bs)
    return f'"{escaped}"'


def _win32_build_cmdline(argv: Sequence[str], env: Mapping[str, str]) -> str:
    """Build CreateProcessW command line, routing .cmd/.bat/.ps1 shims via cmd.exe/powershell.exe."""
    args = [str(part) for part in argv]
    if not args:
        return ""
    exe = args[0]
    exe_path = Path(exe)
    if not exe_path.suffix:
        resolved = which_native(exe, env=env)
        if resolved is not None:
            exe = str(resolved)
            exe_path = resolved
            args[0] = exe
    suffix = exe_path.suffix.lower()
    if suffix in (".cmd", ".bat"):
        comspec = env.get("COMSPEC") or env.get("ComSpec") or os.environ.get("COMSPEC") or "cmd.exe"
        quoted = [_win32_quote_cmd_arg(args[0], is_executable=True)]
        quoted.extend(_win32_quote_cmd_arg(part) for part in args[1:])
        inner = " ".join(quoted)
        return f'{subprocess.list2cmdline([comspec, "/d", "/s", "/c"])} "{inner}"'
    if suffix == ".ps1":
        ps_bin = which_native("powershell.exe", env=env) or which_native("pwsh.exe", env=env)
        ps_exe = str(ps_bin) if ps_bin is not None else "powershell.exe"
        return subprocess.list2cmdline(
            [ps_exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", *args]
        )
    return subprocess.list2cmdline(args)


def _run_owned_win32(
    spec: ProcessSpec,
    env: dict[str, str],
    started_monotonic: float,
) -> ProcessOutcome:
    """Windows CreateProcessW(CREATE_NO_WINDOW | CREATE_SUSPENDED) + nested Job Object."""
    import msvcrt

    crt = cast(_Win32CRT, msvcrt)
    kernel32 = _load_win32_kernel32()
    in_r = in_w = out_r = out_w = err_r = err_w = None
    h_job: _WinHandle | None = None
    pi = _WinProcessInformation()
    pid: int | None = None
    try:
        in_r, in_w = _win32_make_pipe(kernel32, parent_reads=False)
        out_r, out_w = _win32_make_pipe(kernel32, parent_reads=True)
        err_r, err_w = _win32_make_pipe(kernel32, parent_reads=True)

        si = _WinStartupInfoW()
        si.cb = ctypes.sizeof(cast(type[ctypes.Structure], _WinStartupInfoW))
        si.dwFlags = _WIN_STARTF_USESTDHANDLES
        si.hStdInput = in_r
        si.hStdOutput = out_w
        si.hStdError = err_w

        cmdline = ctypes.create_unicode_buffer(_win32_build_cmdline(spec.argv, env))
        env_block = "\0".join(f"{k}={v}" for k, v in env.items()) + "\0\0"
        env_buf = ctypes.create_unicode_buffer(env_block)
        cwd_str = str(spec.cwd) if spec.cwd is not None else None
        flags = _WIN_CREATE_NO_WINDOW | _WIN_CREATE_SUSPENDED | _WIN_CREATE_UNICODE_ENVIRONMENT

        ok = kernel32.CreateProcessW(
            None,
            cmdline,
            None,
            None,
            1,
            flags,
            ctypes.byref(env_buf),
            cwd_str,
            ctypes.byref(si),
            ctypes.byref(pi),
        )
        if not ok:
            raise _win32_error()
        pid = int(pi.dwProcessId)

        _win32_close_handle(kernel32, in_r)
        _win32_close_handle(kernel32, out_w)
        _win32_close_handle(kernel32, err_w)
        in_r = out_w = err_w = None

        if spec.kill_tree or spec.memory_limit_bytes is not None:
            h_job = _win32_assign_job(
                kernel32,
                pi.hProcess,
                memory_limit_bytes=spec.memory_limit_bytes,
            )

        if kernel32.ResumeThread(pi.hThread) == 0xFFFFFFFF:
            raise _win32_error()
        _win32_close_handle(kernel32, pi.hThread)
        pi.hThread = None

        handle_out = out_r
        out_r = None
        out_stream = _win32_wrap_pipe_handle(kernel32, crt, handle_out, writable=False)
        handle_err = err_r
        err_r = None
        err_stream = _win32_wrap_pipe_handle(kernel32, crt, handle_err, writable=False)
        in_stream: BinaryIO | None = None
        if spec.stdin_bytes is not None:
            handle_in = in_w
            in_w = None
            in_stream = _win32_wrap_pipe_handle(kernel32, crt, handle_in, writable=True)
        else:
            _win32_close_handle(kernel32, in_w)
            in_w = None

        out_cap = BoundedPipeCapture()
        err_cap = BoundedPipeCapture()
        out_thread = threading.Thread(
            target=out_cap.drain_stream,
            args=(out_stream, spec.max_capture_bytes),
            daemon=True,
        )
        err_thread = threading.Thread(
            target=err_cap.drain_stream,
            args=(err_stream, spec.max_capture_bytes),
            daemon=True,
        )
        out_thread.start()
        err_thread.start()

        in_thread: threading.Thread | None = None
        if in_stream is not None and spec.stdin_bytes is not None:
            in_thread = threading.Thread(
                target=_write_stdin_stream,
                args=(in_stream, spec.stdin_bytes),
                daemon=True,
            )
            in_thread.start()

        timed_out = False
        cancelled = False
        while True:
            if spec.cancel_token is not None and spec.cancel_token.is_cancelled:
                cancelled = True
                break
            remaining = spec.deadline.remaining_s()
            if spec.deadline.is_expired() or remaining <= 0.0:
                timed_out = True
                break
            slice_ms = max(1, int(min(remaining, 0.05) * 1000))
            wait_rc = kernel32.WaitForSingleObject(pi.hProcess, slice_ms)
            if wait_rc == _WIN_WAIT_OBJECT_0:
                break
            if wait_rc != _WIN_WAIT_TIMEOUT:
                break

        if timed_out or cancelled:
            if h_job:
                terminate_win32_process(kernel32, pi.hProcess, job_handle=h_job)
                _win32_close_handle(kernel32, h_job)
                h_job = None
            else:
                terminate_win32_process(kernel32, pi.hProcess)
            kernel32.WaitForSingleObject(pi.hProcess, 5000)

        out_thread.join(timeout=0.0 if cancelled else max(0.0, spec.deadline.remaining_s()))
        err_thread.join(timeout=0.0 if cancelled else max(0.0, spec.deadline.remaining_s()))
        stdout_incomplete = out_thread.is_alive()
        stderr_incomplete = err_thread.is_alive()
        if (stdout_incomplete or stderr_incomplete) and not (timed_out or cancelled):
            timed_out = True
            if spec.kill_tree and h_job:
                terminate_win32_process(kernel32, pi.hProcess, job_handle=h_job)
        if in_thread is not None:
            in_thread.join(timeout=0.0 if cancelled else max(0.0, min(1.0, spec.deadline.remaining_s())))

        raw_code = ctypes.c_uint32(0)
        exit_code: int | None = None
        if kernel32.GetExitCodeProcess(pi.hProcess, ctypes.byref(raw_code)):
            exit_code = int(raw_code.value)

        stdout_bytes, stdout_truncated = finalize_pipe_capture(out_cap, out_thread, spec.display_max_bytes)
        stderr_bytes, stderr_truncated = finalize_pipe_capture(err_cap, err_thread, spec.display_max_bytes)
        elapsed_ms = (time.monotonic() - started_monotonic) * 1000.0
        output_errors = _pipe_read_errors(out_cap, err_cap)
        succeeded = not timed_out and not cancelled and exit_code == 0 and not output_errors

        return ProcessOutcome(
            outcome=OutcomeState.SUCCEEDED if succeeded else OutcomeState.FAILED,
            exit_code=exit_code,
            stdout=stdout_bytes,
            stderr=stderr_bytes,
            stdout_truncated=stdout_truncated or stdout_incomplete,
            stderr_truncated=stderr_truncated or stderr_incomplete,
            timed_out=timed_out,
            cancelled=cancelled,
            elapsed_ms=elapsed_ms,
            pid=pid,
            reportable=not cancelled,
            output_errors=output_errors,
        )
    except TimeoutError:
        raise
    except OSError as exc:
        terminate_win32_process(kernel32, pi.hProcess, job_handle=h_job)
        elapsed_ms = (time.monotonic() - started_monotonic) * 1000.0
        return ProcessOutcome(
            outcome=OutcomeState.FAILED,
            exit_code=None,
            stdout=b"",
            stderr=f"{type(exc).__name__}: {exc}".encode("utf-8", errors="replace"),
            stdout_truncated=False,
            stderr_truncated=False,
            timed_out=False,
            cancelled=False,
            elapsed_ms=elapsed_ms,
            pid=pid,
            reportable=True,
        )
    finally:
        for h in (in_r, in_w, out_r, out_w, err_r, err_w, pi.hThread, pi.hProcess, h_job):
            _win32_close_handle(kernel32, h)


def _spawn_owned_posix(spec: SpawnSpec, env: dict[str, str]) -> OwnedProcess:
    """Spawn a long-lived streaming POSIX child with session isolation and Linux PR_SET_PDEATHSIG."""
    preexec_fn: Callable[[], None] | None = None
    popen_new_session = spec.start_new_session
    host_platform = sys.platform
    if host_platform == "linux" and spec.pdeathsig is not None and spec.pdeathsig > 0:
        prctl_fn = _get_linux_prctl()
        preexec_fn = _build_linux_preexec_fn(
            start_new_session=spec.start_new_session,
            pdeathsig=spec.pdeathsig,
            expected_ppid=os.getpid(),
            prctl_fn=prctl_fn,
        )
        popen_new_session = False

    proc = subprocess.Popen(
        list(spec.argv),
        stdin=subprocess.PIPE if spec.stdin_pipe else subprocess.DEVNULL,
        stdout=subprocess.PIPE if spec.stdout_pipe else subprocess.DEVNULL,
        stderr=subprocess.PIPE if spec.stderr_pipe else subprocess.DEVNULL,
        cwd=str(spec.cwd) if spec.cwd is not None else None,
        env=env,
        start_new_session=popen_new_session,
        preexec_fn=preexec_fn,
        pass_fds=spec.pass_fds,
        close_fds=True,
    )
    return OwnedProcess(
        pid=proc.pid,
        stdin=cast(BinaryIO | None, proc.stdin),
        stdout=cast(BinaryIO | None, proc.stdout),
        stderr=cast(BinaryIO | None, proc.stderr),
        kill_tree=spec.kill_tree,
        start_new_session=spec.start_new_session,
        proc=proc,
    )


def _spawn_owned_win32(
    spec: SpawnSpec,
    env: dict[str, str],
    *,
    kernel32: _Win32Kernel | None = None,
    msvcrt_mod: _Win32CRT | None = None,
) -> OwnedProcess:
    """Spawn a long-lived windowless Win32 child bound to a nested KILL_ON_JOB_CLOSE Job Object."""
    if msvcrt_mod is None:
        import msvcrt as _msvcrt

        msvcrt_mod = cast(_Win32CRT, _msvcrt)
    k32 = _load_win32_kernel32() if kernel32 is None else kernel32

    in_r = in_w = out_r = out_w = err_r = err_w = None
    h_job: _WinHandle | None = None
    pi = _WinProcessInformation()
    in_stream: BinaryIO | None = None
    out_stream: BinaryIO | None = None
    err_stream: BinaryIO | None = None
    try:
        if spec.stdin_pipe:
            in_r, in_w = _win32_make_pipe(k32, parent_reads=False)
        else:
            in_r = _win32_open_nul(k32, writable=False)

        if spec.stdout_pipe:
            out_r, out_w = _win32_make_pipe(k32, parent_reads=True)
        else:
            out_w = _win32_open_nul(k32, writable=True)

        if spec.stderr_pipe:
            err_r, err_w = _win32_make_pipe(k32, parent_reads=True)
        else:
            err_w = _win32_open_nul(k32, writable=True)

        si = _WinStartupInfoW()
        si.cb = ctypes.sizeof(cast(type[ctypes.Structure], _WinStartupInfoW))
        si.dwFlags = _WIN_STARTF_USESTDHANDLES
        si.hStdInput = in_r
        si.hStdOutput = out_w
        si.hStdError = err_w

        cmdline = ctypes.create_unicode_buffer(_win32_build_cmdline(spec.argv, env))
        env_block = "\0".join(f"{k}={v}" for k, v in env.items()) + "\0\0"
        env_buf = ctypes.create_unicode_buffer(env_block)
        cwd_str = str(spec.cwd) if spec.cwd is not None else None
        flags = _WIN_CREATE_NO_WINDOW | _WIN_CREATE_SUSPENDED | _WIN_CREATE_UNICODE_ENVIRONMENT

        ok = k32.CreateProcessW(
            None,
            cmdline,
            None,
            None,
            1,
            flags,
            ctypes.byref(env_buf),
            cwd_str,
            ctypes.byref(si),
            ctypes.byref(pi),
        )
        if not ok:
            raise _win32_error()

        _win32_close_handle(k32, in_r)
        _win32_close_handle(k32, out_w)
        _win32_close_handle(k32, err_w)
        in_r = out_w = err_w = None

        if spec.kill_tree or spec.memory_limit_bytes is not None:
            h_job = _win32_assign_job(
                k32,
                pi.hProcess,
                memory_limit_bytes=spec.memory_limit_bytes,
            )

        if in_w is not None:
            handle = in_w
            in_w = None
            in_stream = _win32_wrap_pipe_handle(k32, msvcrt_mod, handle, writable=True)
        if out_r is not None:
            handle = out_r
            out_r = None
            out_stream = _win32_wrap_pipe_handle(k32, msvcrt_mod, handle, writable=False)
        if err_r is not None:
            handle = err_r
            err_r = None
            err_stream = _win32_wrap_pipe_handle(k32, msvcrt_mod, handle, writable=False)

        if k32.ResumeThread(pi.hThread) == 0xFFFFFFFF:
            raise _win32_error()
        _win32_close_handle(k32, pi.hThread)
        pi.hThread = None

        owned = OwnedProcess(
            pid=int(pi.dwProcessId),
            stdin=in_stream,
            stdout=out_stream,
            stderr=err_stream,
            kill_tree=spec.kill_tree,
            start_new_session=spec.start_new_session,
            win_kernel32=k32,
            win_h_process=pi.hProcess,
            win_h_job=h_job,
        )
        # Ownership transferred to OwnedProcess; prevent finally block from closing them.
        in_stream = out_stream = err_stream = None
        pi.hProcess = None
        h_job = None
        return owned
    except BaseException:
        if pi.hProcess:
            if h_job:
                k32.TerminateJobObject(h_job, 137)
            else:
                k32.TerminateProcess(pi.hProcess, 137)
        for stream in (in_stream, out_stream, err_stream):
            if stream is not None:
                try:
                    stream.close()
                except TimeoutError:
                    raise
                except (OSError, ValueError) as exc:
                    _notify_degraded("spawn_stream_close_failed", f"{type(exc).__name__} (errno={exc.errno if isinstance(exc, OSError) else None})")
        raise
    finally:
        for h in (in_r, in_w, out_r, out_w, err_r, err_w, pi.hThread, pi.hProcess, h_job):
            _win32_close_handle(k32, h)


def spawn_owned(spec: SpawnSpec) -> OwnedProcess:
    """Spawn a long-lived managed subprocess with live streaming pipes and tree ownership."""
    if not spec.argv:
        raise ValueError("SpawnSpec.argv must not be empty")
    if spec.memory_limit_bytes is not None and spec.memory_limit_bytes <= 0:
        raise ValueError("SpawnSpec.memory_limit_bytes must be > 0")
    if spec.pdeathsig is not None and spec.pdeathsig < 0:
        raise ValueError("SpawnSpec.pdeathsig must be >= 0")
    if any(not isinstance(fd, int) or isinstance(fd, bool) or fd < 0 for fd in spec.pass_fds):
        raise ValueError("SpawnSpec.pass_fds must contain non-negative integer file descriptors")

    if spec.require_gui_pe32:
        exe_target = _resolve_gui_target(spec.argv[0])
        if not verify_pe32_gui_subsystem(exe_target):
            raise PreconditionError(
                "PE32_GUI_SUBSYSTEM_REQUIRED",
                f"Executable is not a Windows PE32 GUI (Subsystem=2) binary: {exe_target}",
                "Point SpawnSpec.argv[0] to a GUI-subsystem binary (e.g. pythonw.exe) "
                "or disable require_gui_pe32.",
            )

    env = _build_env(spec)
    host_platform = sys.platform
    if host_platform == "win32":
        if spec.pass_fds:
            raise ValueError("SpawnSpec.pass_fds is only supported on POSIX platforms")
        return _spawn_owned_win32(spec, env)
    return _spawn_owned_posix(spec, env)


def run_owned(spec: ProcessSpec) -> ProcessOutcome:
    """Execute a subprocess with managed tree termination, deadline, and bounded capture."""
    if not spec.argv:
        raise ValueError("ProcessSpec.argv must not be empty")
    if spec.max_capture_bytes < 0:
        raise ValueError("ProcessSpec.max_capture_bytes must be >= 0")

    started = time.monotonic()

    if spec.require_gui_pe32:
        exe_target = _resolve_gui_target(spec.argv[0])
        if not verify_pe32_gui_subsystem(exe_target):
            raise PreconditionError(
                "PE32_GUI_SUBSYSTEM_REQUIRED",
                f"Executable is not a Windows PE32 GUI (Subsystem=2) binary: {exe_target}",
                "Point ProcessSpec.argv[0] to a GUI-subsystem binary (e.g. pythonw.exe) "
                "or disable require_gui_pe32.",
            )

    if spec.cancel_token is not None and spec.cancel_token.is_cancelled:
        return ProcessOutcome(
            outcome=OutcomeState.FAILED,
            exit_code=None,
            stdout=b"",
            stderr=b"",
            stdout_truncated=False,
            stderr_truncated=False,
            timed_out=False,
            cancelled=True,
            elapsed_ms=(time.monotonic() - started) * 1000.0,
            pid=None,
            reportable=False,
        )

    if spec.deadline.is_expired():
        return ProcessOutcome(
            outcome=OutcomeState.FAILED,
            exit_code=None,
            stdout=b"",
            stderr=b"",
            stdout_truncated=False,
            stderr_truncated=False,
            timed_out=True,
            cancelled=False,
            elapsed_ms=(time.monotonic() - started) * 1000.0,
            pid=None,
            reportable=True,
        )

    env = _build_env(spec)
    host_platform = sys.platform
    if host_platform == "win32":
        return _run_owned_win32(spec, env, started)
    return _run_owned_posix(spec, env, started)


class _ProcBsdInfo(ctypes.Structure):
    """macOS XNU struct proc_bsdinfo (sizeof == 136 bytes)."""

    pbi_pid: int
    pbi_status: int
    pbi_start_tvsec: int
    pbi_start_tvusec: int

    _fields_ = [
        ("pbi_flags", ctypes.c_uint32),
        ("pbi_status", ctypes.c_uint32),
        ("pbi_xstatus", ctypes.c_uint32),
        ("pbi_pid", ctypes.c_uint32),
        ("pbi_ppid", ctypes.c_uint32),
        ("pbi_uid", ctypes.c_uint32),
        ("pbi_gid", ctypes.c_uint32),
        ("pbi_ruid", ctypes.c_uint32),
        ("pbi_rgid", ctypes.c_uint32),
        ("pbi_svuid", ctypes.c_uint32),
        ("pbi_svgid", ctypes.c_uint32),
        ("rfu_1", ctypes.c_uint32),
        ("pbi_comm", ctypes.c_char * 16),
        ("pbi_name", ctypes.c_char * 32),
        ("pbi_nfiles", ctypes.c_uint32),
        ("pbi_pgid", ctypes.c_uint32),
        ("pbi_pjobc", ctypes.c_uint32),
        ("e_tdev", ctypes.c_uint32),
        ("e_tpgid", ctypes.c_uint32),
        ("pbi_nice", ctypes.c_int32),
        ("pbi_start_tvsec", ctypes.c_uint64),
        ("pbi_start_tvusec", ctypes.c_uint64),
    ]


def _get_darwin_libc() -> ctypes.CDLL:
    global _DARWIN_LIBC
    if _DARWIN_LIBC is None:
        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
        libc.proc_pidinfo.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_int,
        ]
        libc.proc_pidinfo.restype = ctypes.c_int
        _DARWIN_LIBC = libc
    return _DARWIN_LIBC


def _process_probe_error(code: str, detail: str) -> PreconditionError:
    return PreconditionError(code, detail, "Restore access to OS process identity telemetry and retry.")


def _linux_boot_id(*, boot_id_path: Path | None = None) -> str:
    global _BOOT_ID_CACHE
    if boot_id_path is None and _BOOT_ID_CACHE is not None:
        return _BOOT_ID_CACHE
    target = _LINUX_BOOT_ID_PATH if boot_id_path is None else boot_id_path
    try:
        boot_id = target.read_text(encoding="ascii").strip()
        parsed = UUID(boot_id)
        if str(parsed) != boot_id or parsed.int == 0:
            raise ValueError("Invalid boot UUID")
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        raise _process_probe_error(
            "BOOT_ID_UNAVAILABLE", f"Cannot verify Linux boot identity: {exc}",
        ) from exc
    if boot_id_path is None:
        _BOOT_ID_CACHE = boot_id
    return boot_id


def _confirm_linux_disappearance(
    pid: int,
    missing_stat: FileNotFoundError | ProcessLookupError,
    *,
    proc_root: Path | None = None,
    pidfd_opener: Callable[[int], int] | None = None,
    pidfd_open_fn: Callable[[int], int] | _PidfdUnset | None = _PIDFD_UNSET,
) -> None:
    # procfs can hide live processes while the kernel still knows about their PID.
    eff_proc = _LINUX_PROC_ROOT if proc_root is None else proc_root
    try:
        fd = (
            pidfd_opener(pid)
            if pidfd_opener is not None
            else _open_linux_pidfd(pid, pidfd_open_fn=pidfd_open_fn)
        )
    except TimeoutError:
        raise
    except (OSError, OverflowError) as exc:
        if isinstance(exc, ProcessLookupError):
            return
        if (
            isinstance(exc, OSError) and exc.errno in (errno.EINVAL, errno.ENOSYS)
            and (eff_proc / "self" / "stat").is_file()
            and not (eff_proc / str(pid)).exists()
        ):
            return
        raise _process_probe_error(
            "PROCESS_PROBE_UNAVAILABLE", f"Cannot verify that Linux PID {pid} has exited: {exc}",
        ) from exc
    os.close(fd)
    raise _process_probe_error(
        "PROCESS_PROBE_UNAVAILABLE", f"Linux PID {pid} still exists but its stat record is unavailable",
    ) from missing_stat


def _linux_signature(
    pid: int,
    *,
    proc_root: Path | None = None,
    boot_id_path: Path | None = None,
    stat_reader: Callable[[Path], str] | None = None,
    pidfd_opener: Callable[[int], int] | None = None,
    pidfd_open_fn: Callable[[int], int] | _PidfdUnset | None = _PIDFD_UNSET,
) -> tuple[ProcessStartSignature | None, bool]:
    eff_proc = _LINUX_PROC_ROOT if proc_root is None else proc_root
    stat_path = eff_proc / str(pid) / "stat"
    try:
        raw = (
            stat_path.read_text(encoding="utf-8", errors="surrogateescape")
            if stat_reader is None
            else stat_reader(stat_path)
        )
    except TimeoutError:
        raise
    except (FileNotFoundError, ProcessLookupError) as exc:
        _confirm_linux_disappearance(
            pid,
            exc,
            proc_root=eff_proc,
            pidfd_opener=pidfd_opener,
            pidfd_open_fn=pidfd_open_fn,
        )
        return None, False
    except OSError as exc:
        raise _process_probe_error(
            "PROCESS_PROBE_UNAVAILABLE", f"Cannot read process {pid} stat: {exc}",
        ) from exc

    prefix = f"{pid} ("
    rparen = raw.rfind(")")
    fields = raw[rparen + 1:].split()
    if (not raw.startswith(prefix) or rparen < len(prefix) or raw[rparen + 1:rparen + 2] != " "
            or len(fields) < 20 or fields[0] not in ("R", "S", "D", "Z", "T", "t", "X", "x", "K", "W", "P", "I")
            or not fields[19].isascii() or not fields[19].isdecimal()):
        raise _process_probe_error(
            "PROCESS_PROBE_UNAVAILABLE", f"Malformed Linux stat record for process {pid}",
        )
    if fields[0] in ("Z", "X", "x"):
        return None, False
    token = f"{fields[19]}:{_linux_boot_id(boot_id_path=boot_id_path)}"
    return ProcessStartSignature(pid=pid, start_token=token, platform=current_platform()), True


def _darwin_signature(pid: int) -> tuple[ProcessStartSignature | None, bool]:
    try:
        libc = _get_darwin_libc()
    except TimeoutError:
        raise
    except (OSError, AttributeError) as exc:
        raise _process_probe_error(
            "PROCESS_PROBE_UNAVAILABLE", f"Cannot load Darwin process telemetry: {exc}",
        ) from exc

    info = _ProcBsdInfo()
    ctypes.set_errno(0)
    size = ctypes.sizeof(info)
    ret = cast(_NativeFunction[int], libc.proc_pidinfo)(int(pid), _PROC_PIDTBSDINFO, 0, ctypes.byref(info), size)
    if ret != size:
        err = ctypes.get_errno()
        if ret <= 0 and err == errno.ESRCH:
            return None, False
        error = OSError(err, os.strerror(err)) if err else ValueError(f"Short proc_pidinfo result: {ret}")
        raise _process_probe_error(
            "PROCESS_PROBE_UNAVAILABLE", f"Cannot verify Darwin process {pid}: {error}",
        ) from error
    if info.pbi_pid != pid or info.pbi_status == 0:
        raise _process_probe_error(
            "PROCESS_PROBE_UNAVAILABLE", f"Invalid Darwin process record for PID {pid}",
        )
    if info.pbi_status == _MACOS_SZOMB:
        return None, False
    if not info.pbi_start_tvsec or info.pbi_start_tvusec >= 1_000_000:
        raise _process_probe_error(
            "PROCESS_PROBE_UNAVAILABLE", f"Invalid Darwin process start time for PID {pid}",
        )
    token = f"{info.pbi_start_tvsec}.{info.pbi_start_tvusec}"
    return ProcessStartSignature(pid=pid, start_token=token, platform=PlatformKind.DARWIN), True


def _win32_signature(pid: int) -> tuple[ProcessStartSignature | None, bool]:
    class _FileTime(ctypes.Structure):
        dwLowDateTime: int
        dwHighDateTime: int

        _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]

    kernel32 = cast(_Win32ProcessIdentity, _WINDOWS_CTYPES.WinDLL("kernel32", use_last_error=True))
    kernel32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.GetExitCodeProcess.argtypes = [ctypes.c_void_p, _native_pointer(ctypes.c_uint32)]
    kernel32.GetExitCodeProcess.restype = ctypes.c_int
    kernel32.GetProcessTimes.argtypes = [
        ctypes.c_void_p,
        _native_pointer(cast(type[ctypes.Structure], _FileTime)),
        _native_pointer(cast(type[ctypes.Structure], _FileTime)),
        _native_pointer(cast(type[ctypes.Structure], _FileTime)),
        _native_pointer(cast(type[ctypes.Structure], _FileTime)),
    ]
    kernel32.GetProcessTimes.restype = ctypes.c_int
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = ctypes.c_int

    handle = kernel32.OpenProcess(_WIN_PROCESS_QUERY_LIMITED_INFORMATION, 0, int(pid))
    if not handle:
        last_err = _WINDOWS_CTYPES.get_last_error()
        return None, (last_err == _WIN_ERROR_ACCESS_DENIED)
    try:
        exit_code = ctypes.c_uint32(0)
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
            return None, False
        if exit_code.value != _WIN_STILL_ACTIVE:
            return None, False
        creation = _FileTime()
        exit_t = _FileTime()
        kernel_t = _FileTime()
        user_t = _FileTime()
        if not kernel32.GetProcessTimes(
            handle,
            ctypes.byref(creation),
            ctypes.byref(exit_t),
            ctypes.byref(kernel_t),
            ctypes.byref(user_t),
        ):
            return None, True
        creation_u64 = (int(creation.dwHighDateTime) << 32) | int(creation.dwLowDateTime)
        sig = ProcessStartSignature(
            pid=pid,
            start_token=str(creation_u64),
            platform=PlatformKind.WIN32,
        )
        return sig, True
    finally:
        kernel32.CloseHandle(handle)


def _probe_pid(pid: int) -> tuple[ProcessStartSignature | None, bool]:
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return None, False
    host_platform = sys.platform
    if host_platform == "win32":
        return _win32_signature(pid)
    if host_platform == "darwin":
        return _darwin_signature(pid)
    return _linux_signature(pid)


def process_start_signature(pid: int) -> ProcessStartSignature | None:
    """Return the OS-verified start signature when available."""
    sig, _ = _probe_pid(pid)
    return sig


def pid_start_token(pid: int) -> str | None:
    """Return the start token from the OS-verified signature when available."""
    sig = process_start_signature(pid)
    return sig.start_token if sig is not None else None


def pid_is_alive(pid: int, *, expected_signature: ProcessStartSignature | None = None) -> bool:
    """Check whether pid is alive (and optionally matches expected_signature) without kill-zero."""
    sig, alive = _probe_pid(pid)
    if expected_signature is not None:
        return (
            sig is not None
            and sig.pid == expected_signature.pid
            and sig.start_token == expected_signature.start_token
            and sig.platform == expected_signature.platform
        )
    return alive
