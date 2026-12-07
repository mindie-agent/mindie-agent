# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier-1 cross-process OS file locks (never unlink) and .inuse generation leases.

[Role] Provides bounded FileLock, singleflight try-lock, and shared .inuse handle leases for generation GC.
[Invariants]
- NEVER unlinks lock files or .inuse files (eliminates inode-replacement race conditions).
- Always closes file descriptors on timeout or acquisition failure (zero FD leak).
- Depends strictly on Tier-0 modules (outcome, platform) — NEVER imports observability (RTA-02).
- Default FileLock(deadline=None) is bounded by DEFAULT_LOCK_TIMEOUT_S = 10.0.
- Win64 LockFileEx/UnlockFileEx declare explicit c_void_p prototypes and use_last_error=True.
- Always handles TimeoutError before OSError.
"""

from __future__ import annotations

import ctypes
import errno
import logging
import os
import stat
import sys
import threading
import time
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, ParamSpec, Protocol, TypeVar, cast

from mindie_agent.core.outcome import (
    Deadline,
    DrvFSUnsupportedError,
    LockContentionError,
    PreconditionError,
)
from mindie_agent.core.platform import (
    _notify_degraded,
    is_wsl_drvfs,
    strip_extended_path_prefix,
    to_win_extended_path,
)

if sys.platform != "win32":
    import fcntl

    if TYPE_CHECKING:
        class _Msvcrt(Protocol):
            def get_osfhandle(self, fd: int, /) -> int: ...
            def open_osfhandle(self, handle: int, flags: int, /) -> int: ...

        msvcrt: _Msvcrt
else:
    import msvcrt

__all__ = (
    "DEFAULT_LOCK_TIMEOUT_S",
    "FileLock",
    "GenerationLease",
    "LockBackendUnsupportedError",
    "acquire_generation_lease",
    "is_generation_in_use",
    "register_lock_wait_hook",
    "try_singleflight_lock",
    "try_acquire_existing_file_lock",
    "try_acquire_generation_retirement_lease",
)

DEFAULT_LOCK_TIMEOUT_S: float = 10.0

_LOCKFILE_FAIL_IMMEDIATELY = 0x00000001
_LOCKFILE_EXCLUSIVE_LOCK = 0x00000002
_WIN_FILE_LOCK_RANGE = (0x7FFF0000, 1)  # Leave the PID sidecar readable under mandatory NTFS locks.
# Cover both the launcher lease at byte zero and older core leases at the sentinel byte.
_WIN_GENERATION_LOCK_RANGE = (0, _WIN_FILE_LOCK_RANGE[0] + 1)
_ERROR_INVALID_FUNCTION = 1
_ERROR_LOCK_VIOLATION = 33
_ERROR_NOT_SUPPORTED = 50
_POLL_INITIAL_S = 0.005
_POLL_MAX_S = 0.050
_PID_SIDECAR_MAX_BYTES = 16

_P = ParamSpec("_P")
_R_co = TypeVar("_R_co", covariant=True)


class _WinFunction(Protocol[_P, _R_co]):
    argtypes: list[type[object]]
    restype: type[object]

    def __call__(self, *args: _P.args, **kwargs: _P.kwargs) -> _R_co: ...


class _Kernel32(Protocol):
    LockFileEx: _WinFunction[[int, int, int, int, int, object], int]
    UnlockFileEx: _WinFunction[[int, int, int, int, object], int]
    CreateFileW: _WinFunction[[str, int, int, None, int, int, None], int]
    GetFileInformationByHandleEx: _WinFunction[[int, int, object, int], int]
    CloseHandle: _WinFunction[[int], int]


class _WinCtypes(Protocol):
    def WinDLL(self, name: str, *, use_last_error: bool) -> _Kernel32: ...
    def WinError(self, code: int, /) -> OSError: ...
    def get_last_error(self) -> int: ...


LockWaitHook = Callable[[str, float], None]
_LOCK_WAIT_HOOK: LockWaitHook | None = None
_WIN32_KERNEL32: _Kernel32 | None = None
_GENERATION_LEASE_LOCK = threading.Lock()


def register_lock_wait_hook(cb: LockWaitHook | None) -> None:
    """Register a dependency-inverted lock wait observer callback(lock_key, wait_ms) (RTA-02)."""
    global _LOCK_WAIT_HOOK
    _LOCK_WAIT_HOOK = cb


def _notify_lock_wait(lock_key: str, wait_ms: float) -> None:
    hook = _LOCK_WAIT_HOOK
    if hook is None:
        return
    try:
        hook(lock_key, wait_ms)
    except TimeoutError:
        raise
    except Exception as exc:
        logging.getLogger(__name__).warning("Lock wait observer failed: %s", type(exc).__name__)
        return


class _WinOverlapped(ctypes.Structure):
    _fields_ = [
        ("Internal", ctypes.c_void_p),
        ("InternalHigh", ctypes.c_void_p),
        ("Offset", ctypes.c_uint32),
        ("OffsetHigh", ctypes.c_uint32),
        ("hEvent", ctypes.c_void_p),
    ]


def _configure_win32_lock_prototypes(kernel32: _Kernel32) -> _Kernel32:
    """Declare explicit 64-bit-safe ctypes prototypes on Win32 LockFileEx / UnlockFileEx."""
    kernel32.LockFileEx.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    kernel32.LockFileEx.restype = ctypes.c_int
    kernel32.UnlockFileEx.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    kernel32.UnlockFileEx.restype = ctypes.c_int
    return kernel32


def _get_win32_kernel32() -> _Kernel32:
    global _WIN32_KERNEL32
    if _WIN32_KERNEL32 is None:
        k32 = cast(_WinCtypes, ctypes).WinDLL("kernel32", use_last_error=True)
        _WIN32_KERNEL32 = _configure_win32_lock_prototypes(k32)
    return _WIN32_KERNEL32


class LockBackendUnsupportedError(PreconditionError):
    """A correctly formed Win32 lock request was rejected by its filesystem."""

    def __init__(self, winerror: int) -> None:
        super().__init__(
            "LOCK_BACKEND_UNSUPPORTED",
            f"LockFileEx is unsupported on this storage (winerror={winerror}).",
            "Choose a runtime root on lock-capable storage with --data-home or MINDIE_DATA_HOME.",
        )
        self.winerror = winerror


def _classify_win32_lock_error(err: int, *, nonblocking: bool) -> bool:
    """Classify a failed Win32 LockFileEx call; return False on nonblocking contention or raise."""
    if nonblocking and err == _ERROR_LOCK_VIOLATION:
        return False
    if err in (_ERROR_INVALID_FUNCTION, _ERROR_NOT_SUPPORTED):
        raise LockBackendUnsupportedError(err)
    win_err: Callable[[int], OSError] | None = getattr(ctypes, "WinError", None)
    if win_err is not None:
        raise win_err(err)
    raise OSError(errno.EIO, f"Win32 LockFileEx failed (winerror={err})")


def _os_lock_fd(fd: int, *, shared: bool, nonblocking: bool, generation: bool = False) -> bool:
    """Attempt to acquire an OS lock on fd; return True if acquired, False if contended."""
    if sys.platform != "win32":
        flags = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
        if nonblocking:
            flags |= fcntl.LOCK_NB
        try:
            fcntl.flock(fd, flags)
            return True
        except TimeoutError:
            raise
        except OSError as exc:
            if nonblocking and (
                isinstance(exc, BlockingIOError) or exc.errno in {errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES}
            ):
                return False
            raise
    else:
        return _win32_lock_fd(fd, shared=shared, nonblocking=nonblocking, generation=generation)


def _win32_lock_fd(fd: int, *, shared: bool, nonblocking: bool, generation: bool) -> bool:
    handle = msvcrt.get_osfhandle(fd)
    flags = 0 if shared else _LOCKFILE_EXCLUSIVE_LOCK
    if nonblocking:
        flags |= _LOCKFILE_FAIL_IMMEDIATELY
    offset, length = _WIN_GENERATION_LOCK_RANGE if generation else _WIN_FILE_LOCK_RANGE
    overlapped = _WinOverlapped(Offset=offset)
    kernel32 = _get_win32_kernel32()
    if kernel32.LockFileEx(handle, flags, 0, length, 0, ctypes.byref(overlapped)):
        return True
    return _classify_win32_lock_error(cast(_WinCtypes, ctypes).get_last_error(), nonblocking=nonblocking)


def _os_unlock_fd(fd: int, *, generation: bool = False) -> None:
    """Release an OS lock on fd without unlinking the underlying file."""
    if sys.platform != "win32":
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except TimeoutError:
            raise
        except OSError as exc:
            _notify_degraded("lock_unlock_failed", f"{type(exc).__name__} (errno={exc.errno})")
            return
    else:
        _win32_unlock_fd(fd, generation=generation)


def _win32_unlock_fd(fd: int, *, generation: bool) -> None:
    handle: int | None = None
    try:
        handle = msvcrt.get_osfhandle(fd)
    except TimeoutError:
        raise
    except OSError as exc:
        if exc.errno != errno.EBADF:
            raise
    if handle is None:
        return
    offset, length = _WIN_GENERATION_LOCK_RANGE if generation else _WIN_FILE_LOCK_RANGE
    overlapped = _WinOverlapped(Offset=offset)
    kernel32 = _get_win32_kernel32()
    if not kernel32.UnlockFileEx(handle, 0, length, 0, ctypes.byref(overlapped)):
        win_ctypes = cast(_WinCtypes, ctypes)
        raise win_ctypes.WinError(win_ctypes.get_last_error())


def _close_fd_safe(fd: int) -> None:
    try:
        os.close(fd)
    except TimeoutError:
        raise
    except OSError as exc:
        if exc.errno != errno.EBADF:
            raise


def _unlock_and_close_fd(fd: int, *, generation: bool = False) -> None:
    try:
        _os_unlock_fd(fd, generation=generation)
    finally:
        _close_fd_safe(fd)


def _open_lock_file(path: Path) -> int:
    if is_wsl_drvfs(path):
        raise DrvFSUnsupportedError(path, "drvfs")
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_CREAT | os.O_RDWR
    if hasattr(os, "O_CLOEXEC"):
        cloexec: int = os.O_CLOEXEC
        flags |= cloexec
    return os.open(path, flags, 0o600)


def _write_pid_sidecar(fd: int) -> None:
    """Write <=16 B `<pid>\\n` to an exclusively held lock file without ftruncate syscalls."""
    payload = f"{os.getpid()}\n".encode("ascii")[:_PID_SIDECAR_MAX_BYTES]
    try:
        if hasattr(os, "pwrite"):
            write_at: Callable[[int, bytes, int], int] = os.pwrite
            write_at(fd, payload, 0)
        else:
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, payload)
    except TimeoutError:
        raise
    except OSError as exc:
        _notify_degraded("lock_pid_write_failed", f"{type(exc).__name__} (errno={exc.errno})")
        return


def _read_holder_pid(path: Path) -> int | None:
    """Best-effort read of the <=16 B `<pid>\\n` sidecar written by the current exclusive holder."""
    try:
        with open(path, "rb") as fh:
            raw = fh.read(_PID_SIDECAR_MAX_BYTES)
    except TimeoutError:
        raise
    except OSError as exc:
        _notify_degraded("lock_pid_read_failed", f"{type(exc).__name__} (errno={exc.errno})")
        return None
    if not raw:
        return None
    first_line = raw.splitlines()[0].decode("ascii", errors="ignore").strip()
    if first_line.isdigit():
        return int(first_line)
    return None


@dataclass(frozen=True, slots=True)
class GenerationLease:
    """Shared .inuse handle lease preventing generation GC from retiring an active slot."""

    slot_dir: Path
    inuse_path: Path
    fd: int
    _closed: list[bool] = field(default_factory=lambda: [False], init=False, repr=False, hash=False)

    def __eq__(self, other: object) -> bool:
        if type(self) is not type(other):
            return NotImplemented
        return (self.slot_dir, self.inuse_path, self.fd) == (other.slot_dir, other.inuse_path, other.fd)

    def close(self) -> None:
        """Release the shared .inuse lease idempotently and close the FD without unlinking .inuse."""
        with _GENERATION_LEASE_LOCK:
            if self._closed[0]:
                return
            self._closed[0] = True
        _unlock_and_close_fd(self.fd, generation=True)

    def __enter__(self) -> GenerationLease:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None,
    ) -> None:
        self.close()


def _new_generation_lease(slot_dir: Path, inuse_path: Path, fd: int) -> GenerationLease:
    return GenerationLease(slot_dir=slot_dir, inuse_path=inuse_path, fd=fd)


class FileLock(AbstractContextManager["FileLock"]):
    """Bounded cross-process OS file lock that never unlinks its lock file and closes FD on timeout."""

    __slots__ = (
        "_cancel_check",
        "_deadline",
        "_fd",
        "_lock_path",
        "_pre_acquired",
        "_shared",
        "_wait_ms",
    )

    def __init__(
        self,
        lock_path: Path | str,
        *,
        shared: bool = False,
        deadline: Deadline | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> None:
        self._lock_path = Path(strip_extended_path_prefix(lock_path))
        self._shared = shared
        self._deadline = deadline
        self._cancel_check = cancel_check
        self._fd: int | None = None
        self._pre_acquired = False
        self._wait_ms: float = 0.0

    @property
    def lock_path(self) -> Path:
        return self._lock_path

    @property
    def wait_ms(self) -> float:
        return self._wait_ms

    def _acquire_once_nonblocking(self) -> bool:
        t0 = time.monotonic()
        fd = _open_lock_file(self._lock_path)
        try:
            if not _os_lock_fd(fd, shared=self._shared, nonblocking=True):
                return False
            if not self._shared:
                _write_pid_sidecar(fd)
            self._wait_ms = (time.monotonic() - t0) * 1000.0
            _notify_lock_wait(str(self._lock_path), self._wait_ms)
            self._fd = fd
            return True
        finally:
            if self._fd != fd:
                _close_fd_safe(fd)

    def __enter__(self) -> FileLock:
        if self._pre_acquired and self._fd is not None:
            self._pre_acquired = False
            return self
        if self._fd is not None:
            raise RuntimeError(f"FileLock already acquired: {self._lock_path}")

        effective_deadline = (
            self._deadline
            if self._deadline is not None
            else Deadline.from_timeout(DEFAULT_LOCK_TIMEOUT_S)
        )
        t0 = time.monotonic()
        fd = _open_lock_file(self._lock_path)
        try:
            delay = _POLL_INITIAL_S
            while True:
                if self._cancel_check is not None and self._cancel_check():
                    self._wait_ms = (time.monotonic() - t0) * 1000.0
                    _notify_lock_wait(str(self._lock_path), self._wait_ms)
                    raise LockContentionError(
                        self._lock_path,
                        "Cancelled while waiting for file lock",
                        holder_pid=_read_holder_pid(self._lock_path),
                    )
                if _os_lock_fd(fd, shared=self._shared, nonblocking=True):
                    if not self._shared:
                        _write_pid_sidecar(fd)
                    self._wait_ms = (time.monotonic() - t0) * 1000.0
                    _notify_lock_wait(str(self._lock_path), self._wait_ms)
                    self._fd = fd
                    return self
                remaining = effective_deadline.remaining_s()
                if remaining <= 0.0:
                    self._wait_ms = (time.monotonic() - t0) * 1000.0
                    _notify_lock_wait(str(self._lock_path), self._wait_ms)
                    raise LockContentionError(
                        self._lock_path,
                        "Timed out waiting for file lock",
                        holder_pid=_read_holder_pid(self._lock_path),
                    )
                time.sleep(min(delay, remaining))
                delay = min(delay * 2.0, _POLL_MAX_S)
        finally:
            if self._fd != fd:
                _close_fd_safe(fd)

    def close(self) -> None:
        """Unlock and close the underlying FD without unlinking the lock file."""
        fd = self._fd
        self._fd = None
        self._pre_acquired = False
        if fd is not None:
            _unlock_and_close_fd(fd)

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None,
    ) -> None:
        self.close()


def try_singleflight_lock(lock_path: Path | str) -> FileLock | None:
    """Acquire an exclusive lock without blocking; return held FileLock or None if contended."""
    lock = FileLock(lock_path, shared=False, deadline=None)
    if not lock._acquire_once_nonblocking():
        return None
    lock._pre_acquired = True
    return lock


def _try_adopt_inuse_fd(inuse_path: Path, *, inheritable: bool) -> int | None:
    raw = os.environ.get("MINDIE_INUSE_FD", "").strip()
    if not raw or not raw.isdigit():
        return None
    fd = int(raw)
    try:
        fd_st = os.fstat(fd)
        path_st = os.stat(inuse_path)
    except TimeoutError:
        raise
    except OSError as exc:
        _notify_degraded("inherited_lock_probe_failed", f"{type(exc).__name__} (errno={exc.errno})")
        return None
    if not os.path.samestat(fd_st, path_st):
        return None
    try:
        os.set_inheritable(fd, inheritable)
    except TimeoutError:
        raise
    except OSError as exc:
        _notify_degraded("inherited_lock_config_failed", f"{type(exc).__name__} (errno={exc.errno})")
        return None
    return fd


def acquire_generation_lease(slot_dir: Path | str, *, inheritable: bool = False) -> GenerationLease:
    """Acquire (or adopt via MINDIE_INUSE_FD) a shared .inuse lease on slot_dir."""
    slot_path = Path(strip_extended_path_prefix(slot_dir))
    inuse_path = slot_path / ".inuse"
    if is_wsl_drvfs(inuse_path):
        raise DrvFSUnsupportedError(inuse_path, "drvfs")
    adopted_fd = _try_adopt_inuse_fd(inuse_path, inheritable=inheritable)
    if adopted_fd is not None:
        return _new_generation_lease(slot_path, inuse_path, adopted_fd)

    fd = _open_lock_file(inuse_path)
    try:
        if not _os_lock_fd(fd, shared=True, nonblocking=True, generation=True):
            raise LockContentionError(inuse_path, "Generation slot is locked for retirement")
        os.set_inheritable(fd, inheritable)
    except BaseException:
        _close_fd_safe(fd)
        raise
    return _new_generation_lease(slot_path, inuse_path, fd)


def is_generation_in_use(slot_dir: Path | str) -> bool:
    """Return True iff another process holds a shared .inuse lease on slot_dir (never creates .inuse)."""
    slot_path = Path(strip_extended_path_prefix(slot_dir))
    inuse_path = slot_path / ".inuse"
    try:
        fd = _try_lock_regular_file(inuse_path, shared=False, read_only=False, create=False, generation=True)
    except TimeoutError:
        raise
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise PreconditionError(
            "GENERATION_LEASE_PROBE_UNAVAILABLE", f"Cannot probe {inuse_path}: {exc}",
            "Restore access to the generation lease before retrying removal.",
        ) from exc
    if fd is None:
        return True
    _unlock_and_close_fd(fd, generation=True)
    return False


def _open_win32_nofollow(path: Path, *, create: bool, read_only: bool) -> int:
    kernel32 = _get_win32_kernel32()
    win_ctypes = cast(_WinCtypes, ctypes)
    kernel32.CreateFileW.argtypes = [
        ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
    ]
    kernel32.CreateFileW.restype = ctypes.c_void_p
    kernel32.GetFileInformationByHandleEx.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32,
    ]
    kernel32.GetFileInformationByHandleEx.restype = ctypes.c_int
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = ctypes.c_int
    access = 0x80000000 if read_only else 0xC0000000  # GENERIC_READ | optional GENERIC_WRITE
    # Share read/write/delete so a directory can be renamed while the lease remains held.
    handle = kernel32.CreateFileW(to_win_extended_path(path), access, 7, None, 4 if create else 3, 0x00200000, None)
    if handle == ctypes.c_void_p(-1).value:
        raise win_ctypes.WinError(win_ctypes.get_last_error())
    try:
        info = (ctypes.c_uint32 * 2)()  # FILE_ATTRIBUTE_TAG_INFO
        if not kernel32.GetFileInformationByHandleEx(handle, 9, ctypes.byref(info), ctypes.sizeof(info)):
            raise win_ctypes.WinError(win_ctypes.get_last_error())
        if info[0] & 0x440:  # device or reparse point
            raise OSError(errno.ELOOP, "Lock path is a reparse point or device", path)
        binary_flag: int = getattr(os, "O_BINARY")  # noqa: B009
        return msvcrt.open_osfhandle(handle, binary_flag | (os.O_RDONLY if read_only else os.O_RDWR))
    except BaseException:
        kernel32.CloseHandle(handle)
        raise


def _try_lock_regular_file(
    path: Path, *, shared: bool, read_only: bool, create: bool, generation: bool = False,
) -> int | None:
    if is_wsl_drvfs(path):
        raise DrvFSUnsupportedError(path, "drvfs")
    if sys.platform == "win32":
        fd = _open_win32_nofollow(path, create=create, read_only=read_only)
    else:
        flags = (os.O_RDONLY if read_only else os.O_RDWR) | os.O_NOFOLLOW | os.O_NONBLOCK
        fd = os.open(path, flags | (os.O_CREAT if create else 0), 0o600)
    acquired = False
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode):
            raise OSError(errno.EINVAL, "Lock path must be a regular file", path)
        acquired = _os_lock_fd(fd, shared=shared, nonblocking=True, generation=generation)
        if acquired:
            try:
                current = os.stat(to_win_extended_path(path), follow_symlinks=False)
                if not stat.S_ISREG(current.st_mode) or not os.path.samestat(current, opened):
                    raise OSError(errno.EAGAIN, "Lock file changed during acquisition", path)
            except BaseException:
                acquired = False
                raise
            return fd
        return None
    finally:
        if not acquired:
            _close_fd_safe(fd)


def try_acquire_existing_file_lock(
    path: Path | str, *, shared: bool = False, read_only: bool = False,
) -> FileLock | None:
    """Attempt a lock without creating files or writing PID data. Missing files raise."""
    lock = FileLock(path, shared=shared)
    fd = _try_lock_regular_file(lock.lock_path, shared=shared, read_only=read_only, create=False)
    if fd is None:
        return None
    lock._fd = fd
    lock._pre_acquired = True
    return lock


def try_acquire_generation_retirement_lease(slot_dir: Path | str) -> GenerationLease | None:
    """Try an exclusive .inuse lease, creating the marker inside an existing slot if needed."""
    slot_path = Path(strip_extended_path_prefix(slot_dir))
    inuse_path = slot_path / ".inuse"
    fd = _try_lock_regular_file(inuse_path, shared=False, read_only=False, create=True, generation=True)
    return None if fd is None else _new_generation_lease(slot_path, inuse_path, fd)
