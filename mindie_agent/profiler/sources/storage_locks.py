# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Advisory cross-process locks for bounded storage caches.

[Role]
  Serialize storage mutations (cache eviction, reproducer retention, trace
  sidecar publication) across threads in one process and across processes that
  share the same cache directory.

[Invariants]
  * Core supplies POSIX flock and Win32 first-byte advisory locking.
  * A per-path process-local ``threading.RLock`` always precedes the OS lock,
    so two threads can never race on one file-descriptor lock.
  * A nested acquisition by the same thread is re-entrant and never re-locks
    the OS file; callers may compose guarded helpers safely.
  * Lock files are empty leaves on POSIX and one-byte leaves on Windows; they
    are created on demand and never removed while a holder depends on them.
  * A held OS lock is the liveness proof: a marker whose non-blocking exclusive
    probe succeeds has no live holder, regardless of its mtime.
  * Every filesystem failure is honest: a non-blocking caller receives
    ``False`` on contention or OS error, while a blocking caller polls with
    bounded exponential backoff up to ``timeout_s`` and raises
    ``ProfilerLockTimeoutError`` on contention timeout (never yielding ``True``
    when an OS lock could not be acquired).

[Timeouts & Locks]
  Non-blocking acquisition is a single attempt.  Blocking acquisition polls the
  non-blocking OS primitive with exponential backoff (5 ms -> 50 ms) up to
  ``timeout_s`` (default 10 s); an OS crash releases the advisory lock
  automatically.

[Side-Effect Policy]
  Creates the requested 0-byte lock file; never writes payload bytes and never
  deletes a lock path.
"""

from __future__ import annotations

import contextlib
import ctypes
import ctypes.util
import errno
import importlib.util
import os
import stat
import struct
import sys
import threading
import time
from collections.abc import Iterator
from typing import Any

from mindie_agent.core import locks, process
from mindie_agent.core.outcome import Deadline

from . import _dfx_trace
from .events import ProfilerLockTimeoutError

_REGISTRY_LOCK = threading.Lock()
_THREAD_LOCKS: dict[str, threading.RLock] = {}
_HELD = threading.local()
_LOCK_FILE_MODE = stat.S_IRUSR | stat.S_IWUSR
_DEFAULT_LOCK_TIMEOUT_S = 10.0
_LOCK_BACKOFF_INITIAL_S = 0.005
_LOCK_BACKOFF_MAX_S = 0.050
_DARWIN_PROC_PIDTBSDINFO = 3
_DARWIN_BSDINFO_SIZE = 136
_DARWIN_SZOMB = 5
_MAX_C_INT = 0x7FFFFFFF
_DARWIN_LIBC: Any = None


def _thread_lock(key: str) -> threading.RLock:
    with _REGISTRY_LOCK:
        return _THREAD_LOCKS.setdefault(key, threading.RLock())


def _ensure_nt_lock_byte(fd: int) -> None:
    """Grow empty Win11 lock files to 1 byte before calling ``msvcrt.locking``."""
    if os.fstat(fd).st_size == 0:
        os.lseek(fd, 0, os.SEEK_SET)
        if os.write(fd, b"\0") != 1:
            raise OSError("short write initializing the Windows lock byte")


def _os_lock(fd: int, *, blocking: bool, exclusive: bool = True) -> None:
    if os.name == "nt":
        _ensure_nt_lock_byte(fd)
        if locks.os.name != "nt":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK if not blocking else msvcrt.LK_LOCK, 1)
            return
    if not locks._os_lock_fd(fd, shared=not exclusive and os.name != "nt", nonblocking=not blocking):
        raise BlockingIOError(errno.EAGAIN, "Lock is held")


def open_lock_file(path: str | os.PathLike[str], *, create: bool = True,
                   append: bool = False) -> int | None:
    """Open one private lock leaf without following a final symlink.

    Windows byte-range locks require a non-empty region, so the leaf grows to a
    single byte there.  POSIX leaves stay empty.  ``append`` gives lease writers
    an atomic end-of-file write offset.
    """

    flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    if create:
        flags |= os.O_CREAT
    if append:
        flags |= os.O_APPEND
    fd = None
    try:
        fd = os.open(os.fspath(path), flags, _LOCK_FILE_MODE)
        if os.name == "nt":
            _ensure_nt_lock_byte(fd)
    except TimeoutError:
        if fd is not None:
            close_lock_fd(fd)
        raise
    except FileNotFoundError:
        if fd is not None:
            close_lock_fd(fd)
        return None
    except OSError as exc:
        _dfx_trace.record_degraded("lock_file_open_failed", str(exc))
        if fd is not None:
            close_lock_fd(fd)
        return None
    return fd


def try_lock_fd(fd: int, *, exclusive: bool = True) -> bool:
    """Try one non-blocking OS lock; ``False`` means held or unsupported."""

    try:
        _os_lock(fd, blocking=False, exclusive=exclusive)
    except TimeoutError:
        raise
    except OSError as exc:
        if not _is_lock_contention(exc):
            _dfx_trace.record_degraded("lock_fd_acquire_failed", str(exc))
        return False
    return True


def unlock_fd(fd: int) -> None:
    """Release an advisory lock held by ``fd``; failures stay best effort."""

    try:
        locks._os_unlock_fd(fd)
    except TimeoutError:
        raise
    except OSError as exc:
        _dfx_trace.record_degraded("lock_fd_unlock_failed", str(exc))


def close_lock_fd(fd: int) -> None:
    """Close one lock descriptor; failures stay best effort."""

    try:
        locks._close_fd_safe(fd)
    except TimeoutError:
        raise
    except OSError as exc:
        _dfx_trace.record_degraded("lock_fd_close_failed", str(exc))


_WIN_SYNCHRONIZE = 0x00100000
_WIN_WAIT_OBJECT_0 = 0x00000000
_WIN_WAIT_TIMEOUT = 0x00000102


def _windows_process_exited(pid: int) -> bool | None:
    if "_winapi" not in sys.modules and importlib.util.find_spec("_winapi") is None:
        _dfx_trace.record_degraded("windows_process_api_unavailable")
        return None
    import _winapi
    access = int(getattr(_winapi, "SYNCHRONIZE", _WIN_SYNCHRONIZE))
    try:
        handle = _winapi.OpenProcess(access, False, pid)
    except TimeoutError:
        raise
    except OSError as exc:
        # CPython 3.13 no longer exports ERROR_INVALID_PARAMETER from _winapi;
        # Windows maps Win32 87/5 onto the portable EINVAL/EACCES errno values.
        invalid = getattr(_winapi, "ERROR_INVALID_PARAMETER", None)
        denied = getattr(_winapi, "ERROR_ACCESS_DENIED", None)
        if exc.errno == errno.EINVAL or (invalid is not None and exc.winerror == invalid):
            return True
        if exc.errno == errno.EACCES or (denied is not None and exc.winerror == denied):
            return False
        _dfx_trace.record_degraded("windows_process_open_failed", str(exc))
        return None
    try:
        wait_rc = _winapi.WaitForSingleObject(handle, 0)
        wait_object_0 = int(getattr(_winapi, "WAIT_OBJECT_0", _WIN_WAIT_OBJECT_0))
        wait_timeout = int(getattr(_winapi, "WAIT_TIMEOUT", _WIN_WAIT_TIMEOUT))
        if wait_rc == wait_object_0:
            return True
        if wait_rc == wait_timeout:
            return False
        return None
    except TimeoutError:
        raise
    except OSError as exc:
        _dfx_trace.record_degraded("windows_process_wait_failed", str(exc))
        return None
    finally:
        _winapi.CloseHandle(handle)


def _linux_proc_process_alive(pid: int) -> bool | None:
    try:
        with open(f"/proc/{pid}/stat", encoding="ascii", errors="replace") as handle:
            stat_text = handle.read()
    except FileNotFoundError:
        return False
    except ProcessLookupError:
        _dfx_trace.record_degraded("linux_process_stat_disappeared", f"pid={pid}")
        return False
    except PermissionError:
        _dfx_trace.record_degraded("linux_process_stat_permission_denied", f"pid={pid}")
        return True
    except TimeoutError:
        raise
    except OSError as exc:
        _dfx_trace.record_degraded("linux_process_stat_failed", str(exc))
        return None
    prefix, separator, rest = stat_text.rpartition(")")
    state = rest.strip().split(maxsplit=1)
    if not prefix or not separator or not state:
        _dfx_trace.record_degraded("linux_process_stat_invalid", f"pid={pid}")
        return None
    return state[0] not in {"Z", "X", "x"}


def _darwin_libc() -> Any:
    global _DARWIN_LIBC
    if _DARWIN_LIBC is not None:
        return _DARWIN_LIBC
    for candidate in ("/usr/lib/libSystem.B.dylib", ctypes.util.find_library("c")):
        if not candidate:
            continue
        try:
            _DARWIN_LIBC = ctypes.CDLL(candidate, use_errno=True)
            return _DARWIN_LIBC
        except TimeoutError:
            raise
        except OSError as exc:
            _dfx_trace.record_degraded("darwin_process_library_load_failed", str(exc))
            continue
    return None


def _darwin_process_exited(pid: int) -> bool | None:
    if pid > _MAX_C_INT:
        return True
    libc = _darwin_libc()
    if libc is None:
        return None
    proc_pidinfo = getattr(libc, "proc_pidinfo", None)
    if proc_pidinfo is None:
        return None
    buf = ctypes.create_string_buffer(_DARWIN_BSDINFO_SIZE)
    ctypes.set_errno(0)
    ret = int(
        proc_pidinfo(
            ctypes.c_int(pid),
            ctypes.c_int(_DARWIN_PROC_PIDTBSDINFO),
            ctypes.c_uint64(0),
            buf,
            ctypes.c_int(_DARWIN_BSDINFO_SIZE),
        )
    )
    if ret <= 0:
        err = ctypes.get_errno()
        if err == errno.ESRCH:
            return True
        if err == errno.EPERM:
            return False
        return None
    if ret >= 8:
        _flags, status = struct.unpack_from("=II", buf.raw, 0)
        return status == _DARWIN_SZOMB
    return False


def process_exited(pid: int) -> bool | None:
    """Prove a process dead; ``None`` means uncertain, so callers must keep state."""

    if pid <= 0:
        return True
    if os.name == "nt":
        return _windows_process_exited(pid)
    if sys.platform == "darwin" or sys.platform.startswith("linux") or os.path.isdir("/proc"):
        if process.pid_is_alive(pid):
            return False
        # Core's false result also covers probe errors. Retention needs proof
        # of exit before it can reclaim a lease.
        if sys.platform == "darwin":
            return _darwin_process_exited(pid)
        alive = _linux_proc_process_alive(pid)
        return None if alive is None else not alive
    return None


def _is_lock_contention(exc: OSError) -> bool:
    if isinstance(exc, BlockingIOError):
        return True
    if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EINTR):
        return True
    return os.name == "nt" and exc.errno in (errno.EACCES, errno.EDEADLK)


@contextlib.contextmanager
def exclusive_lock(
    path: str | os.PathLike[str],
    *,
    blocking: bool = True,
    require_os: bool = False,
    timeout_s: float | None = _DEFAULT_LOCK_TIMEOUT_S,
) -> Iterator[bool]:
    """Yield ``True`` when the OS + thread lock is held, ``False`` on non-blocking contention or OS error.

    Never yields ``True`` on ``OSError``. When ``blocking=True``, polls with
    bounded exponential backoff (5 ms -> 50 ms) up to ``timeout_s`` and raises
    ``ProfilerLockTimeoutError`` on lock contention timeout.
    """

    key = os.path.abspath(os.fspath(path))
    wait_budget = max(
        0.0,
        float(_DEFAULT_LOCK_TIMEOUT_S if timeout_s is None else timeout_s),
    )
    depths = getattr(_HELD, "depths", None)
    if depths is None:
        depths = {}
        _HELD.depths = depths
    held = depths.get(key)
    if held and held[0] > 0 and (held[1] or not require_os):
        depths[key] = (held[0] + 1, held[1])
        try:
            yield True
        finally:
            cur = depths.get(key)
            if cur and cur[0] > 1:
                depths[key] = (cur[0] - 1, cur[1])
            else:
                depths.pop(key, None)
        return
    started = time.monotonic()
    guard = _thread_lock(key)
    if blocking:
        acquired_guard = guard.acquire(blocking=True, timeout=wait_budget)
        if not acquired_guard:
            elapsed_ms = (time.monotonic() - started) * 1000.0
            _dfx_trace.record_lock_wait(key, elapsed_ms)
            _dfx_trace.record_degraded("lock_timeout", f"{os.path.basename(key)}>{wait_budget:.2f}s")
            raise ProfilerLockTimeoutError(
                f"timed out after {wait_budget:.2f}s waiting for thread lock: {key}"
            )
    elif not guard.acquire(blocking=False):
        yield False
        return
    fd = None
    os_locked = False
    locked = False
    try:
        deadline = Deadline(started + wait_budget) if blocking else None
        try:
            fd = os.open(key, os.O_CREAT | os.O_RDWR | getattr(os, "O_BINARY", 0), _LOCK_FILE_MODE)
        except TimeoutError:
            raise
        except OSError as exc:
            _dfx_trace.record_degraded("lock_open_failed", f"{type(exc).__name__}: {exc}")
            fd = None
        if fd is None:
            locked = False
            if blocking:
                _dfx_trace.record_lock_wait(key, (time.monotonic() - started) * 1000.0)
        else:
            backoff_s = _LOCK_BACKOFF_INITIAL_S
            while True:
                try:
                    _os_lock(fd, blocking=False)
                    os_locked = True
                    locked = True
                    break
                except TimeoutError:
                    raise
                except OSError as exc:
                    if deadline is None:
                        locked = False
                        break
                    if not _is_lock_contention(exc):
                        _dfx_trace.record_degraded("lock_os_error", f"{type(exc).__name__}: {exc}")
                        locked = False
                        break
                    remaining = deadline.remaining_s()
                    if remaining <= 0.0:
                        elapsed_ms = (time.monotonic() - started) * 1000.0
                        _dfx_trace.record_lock_wait(key, elapsed_ms)
                        _dfx_trace.record_degraded(
                            "lock_timeout", f"{os.path.basename(key)}>{wait_budget:.2f}s"
                        )
                        raise ProfilerLockTimeoutError(
                            f"timed out after {wait_budget:.2f}s waiting for lock: {key}"
                        ) from exc
                    time.sleep(min(backoff_s, remaining))
                    backoff_s = min(backoff_s * 2.0, _LOCK_BACKOFF_MAX_S)
            if blocking:
                _dfx_trace.record_lock_wait(key, (time.monotonic() - started) * 1000.0)
        if locked:
            depths[key] = (1, os_locked)
        yield locked
    finally:
        depths.pop(key, None)
        try:
            if fd is not None:
                try:
                    if os_locked:
                        unlock_fd(fd)
                finally:
                    close_lock_fd(fd)
        finally:
            guard.release()


__all__ = ["close_lock_fd", "exclusive_lock", "open_lock_file", "process_exited",
           "try_lock_fd", "unlock_fd"]
