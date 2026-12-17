#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Standalone persistent Linux remote MDRP v2 RPC worker (`python3 -I -u`).

[Invariants]
- ZERO `mindie_agent.*` imports (100% pure stdlib standalone remote payload).
- Dual-lane concurrency: `work` lane (8 threads, BoundedSemaphore(32)) and isolated
  `control` lane (2 threads, BoundedSemaphore(8)) so CTRL_CANCEL & subreaper control
  never starve behind saturated work ops (<100ms response).
- 6 Isolation Invariants (I1-I6): `-I -u` isolated startup, zero process-global mutation
  (no os.chdir/os.umask/os.environ writes in built-in ops), strict path/symlink root checks,
  streaming 64 KiB I/O with hard per-op memory ceilings, start_new_session + active_pgids
  killpg cleanup, and closed 10-op + subreaper.* + isolated python whitelist.
- 64 fixed lock buckets (`bucket-00.lock`..`bucket-63.lock`) acquired in ascending order
  with in-process WeakValueDictionary fast locks; bucket files are NEVER unlinked.
- ZERO raw `os.kill(pid, 0)` calls anywhere.

[Timeouts & Locks]
- Frame stdout writes guarded by `_write_lock`; inflight cancel table guarded by `_inflight_lock`.
- 64-bucket locks support monotonic deadlines and release strictly in reverse acquisition order.

[Side-Effect Policy]
- Mutates only validated target paths, lock directory, and optional remote subreaper UDS state.
"""

from __future__ import annotations

import base64
import codecs
import collections
import concurrent.futures
import contextlib
import difflib
import errno
import fnmatch
import glob as glob_mod
import hashlib
import heapq
import json
import logging
import os
import platform
import posixpath
import re
import shutil
import signal
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import weakref
import zlib
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

fcntl: Any = None
msvcrt: Any = None
if os.name == "nt":
    import msvcrt as _msvcrt

    msvcrt = _msvcrt
else:
    import fcntl as _fcntl

    fcntl = _fcntl

# ---------------------------------------------------------------------------
# MDRP v2 Wire Protocol Constants (must stay byte-identical to remote/api.py)
# ---------------------------------------------------------------------------
RPC_WIRE_MAGIC: bytes = b"MDRP"
RPC_WIRE_VERSION: int = 2
RPC_MAX_FRAME_PAYLOAD: int = 36 * 1024 * 1024
MDRP_HEADER_STRUCT = struct.Struct("!4sBBHQI")
MDRP_HEADER_SIZE = MDRP_HEADER_STRUCT.size  # 20 bytes
_META_LEN_STRUCT = struct.Struct("!I")
_UDS_LEN_STRUCT = struct.Struct("!I")
UDS_MAX_FRAME_BYTES: int = 4 * 1024 * 1024

STREAM_RPC_REQ = 0x01
STREAM_RPC_RESP = 0x02
STREAM_RPC_BIN = 0x03
STREAM_CTRL_CANCEL = 0x04
STREAM_EVENT_WAKE = 0x05

FLAG_NONE = 0x0000
FLAG_LANE_CONTROL = 0x0001
FLAG_BINARY_SPLIT = 0x0002
FLAG_END_OF_STREAM = 0x0004
FLAG_COMPRESSED_ZLIB = 0x0008

TIER_BYTES_THRESHOLD: int = 4 * 1024 * 1024
MAX_READ_BYTES_CAP: int = 32 * 1024 * 1024
MAX_EDIT_FILE_BYTES: int = 16 * 1024 * 1024
MAX_PATCH_SNAPSHOT_BYTES: int = 32 * 1024 * 1024
MAX_RUN_CAPTURE_BYTES: int = 16 * 1024 * 1024
MAX_UNIFIED_DIFF_BYTES: int = 12 * 1024
MAX_RG_STDERR_BYTES: int = 16 * 1024
STREAM_HASH_CHUNK_BYTES: int = 64 * 1024
RPC_SOURCE_CACHE_LIMIT: int = 32
LOCK_BUCKET_COUNT: int = 64

WORK_LANE_THREADS: int = 8
WORK_LANE_LIMIT: int = 32
CONTROL_LANE_THREADS: int = 2
CONTROL_LANE_LIMIT: int = 8


DEFAULT_SENSITIVE_PATTERNS: tuple[str, ...] = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "id_rsa",
    "id_rsa.*",
    "id_ed25519",
    "id_ed25519.*",
    ".aws",
    ".aws/**",
    ".gcp",
    ".gcp/**",
    "credentials.json",
    ".netrc",
    ".ssh/id_*",
    "*/.ssh/id_*",
    "etc/shadow",
    "etc/gshadow",
)

_CONTROL_OPS: frozenset[str] = frozenset(
    {
        "subreaper.ping",
        "subreaper.status",
        "subreaper.batch_status",
        "subreaper.tail",
        "subreaper.stop",
        "subreaper.stdin",
        "subreaper.wait_event",
        "subreaper.prepare",
        "subreaper.go",
        "subreaper.gc_tick",
    }
)


# ---------------------------------------------------------------------------
# Worker-local structured errors
# ---------------------------------------------------------------------------
class WorkerOpError(Exception):
    """Structured operator failure serialized cleanly into an MDRP v2 error response."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        submission_state: str = "not_sent",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.submission_state = submission_state
        self.details = details or {}


# ---------------------------------------------------------------------------
# MDRP v2 Wire Framing (zero mindie_agent imports)
# ---------------------------------------------------------------------------
class TruncatedFrameError(EOFError):
    """Raised when EOF occurs mid-header or mid-payload of an MDRP v2 frame."""


def _read_exact(stream: BinaryIO, n: int, *, allow_clean_eof: bool = False) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            if len(buf) == 0 and allow_clean_eof:
                raise EOFError(f"EOF after 0/{n} bytes")
            raise TruncatedFrameError(f"Truncated MDRP frame after {len(buf)}/{n} bytes")
        buf.extend(chunk)
    return bytes(buf)


def encode_frame(
    stream_type: int,
    req_id: int,
    payload: bytes,
    *,
    flags: int = FLAG_NONE,
) -> bytes:
    if len(payload) > RPC_MAX_FRAME_PAYLOAD:
        raise WorkerOpError(
            "frame_payload_too_large",
            f"Frame payload {len(payload)} exceeds ceiling {RPC_MAX_FRAME_PAYLOAD}",
        )
    header = MDRP_HEADER_STRUCT.pack(
        RPC_WIRE_MAGIC,
        RPC_WIRE_VERSION,
        stream_type,
        flags & 0xFFFF,
        req_id,
        len(payload),
    )
    return header + payload


def encode_json_frame(
    stream_type: int,
    req_id: int,
    body: dict[str, Any],
    *,
    flags: int = FLAG_NONE,
) -> bytes:
    raw = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return encode_frame(stream_type, req_id, raw, flags=flags)


def encode_binary_split_frame(
    req_id: int,
    meta: dict[str, Any],
    raw_bytes: bytes,
    *,
    stream_type: int = STREAM_RPC_BIN,
    flags: int = FLAG_NONE,
) -> bytes:
    meta_bytes = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    payload = _META_LEN_STRUCT.pack(len(meta_bytes)) + meta_bytes + raw_bytes
    return encode_frame(
        stream_type,
        req_id,
        payload,
        flags=flags | FLAG_BINARY_SPLIT,
    )


def decode_frame_from_stream(stream: BinaryIO) -> tuple[int, int, int, bytes]:
    hdr = _read_exact(stream, MDRP_HEADER_SIZE, allow_clean_eof=True)
    magic, version, stream_type, flags, req_id, payload_len = MDRP_HEADER_STRUCT.unpack(hdr)
    if magic != RPC_WIRE_MAGIC:
        raise ValueError(f"Bad MDRP magic: {magic!r}")
    if version != RPC_WIRE_VERSION:
        raise ValueError(f"Unsupported MDRP version: {version}")
    if payload_len > RPC_MAX_FRAME_PAYLOAD:
        raise ValueError(f"Payload length {payload_len} exceeds limit {RPC_MAX_FRAME_PAYLOAD}")
    payload = _read_exact(stream, payload_len, allow_clean_eof=False) if payload_len > 0 else b""
    return (stream_type, flags, req_id, payload)


def decode_frame_payload(flags: int, payload: bytes) -> tuple[dict[str, Any], bytes]:
    data = payload
    if flags & FLAG_COMPRESSED_ZLIB:
        decomp = zlib.decompressobj()
        data = decomp.decompress(payload, RPC_MAX_FRAME_PAYLOAD + 1)
        if len(data) > RPC_MAX_FRAME_PAYLOAD or decomp.unconsumed_tail:
            raise ValueError("Decompressed MDRP payload exceeds limit")
        tail = decomp.flush(RPC_MAX_FRAME_PAYLOAD + 1 - len(data))
        if len(data) + len(tail) > RPC_MAX_FRAME_PAYLOAD:
            raise ValueError("Decompressed MDRP payload exceeds limit")
        data += tail
        if not decomp.eof or decomp.unused_data:
            raise ValueError("Truncated or malformed zlib stream in MDRP payload")
    if flags & FLAG_BINARY_SPLIT:
        if len(data) < 4:
            raise ValueError("BINARY_SPLIT frame shorter than 4 bytes")
        (meta_len,) = _META_LEN_STRUCT.unpack_from(data, 0)
        if 4 + meta_len > len(data):
            raise ValueError("BINARY_SPLIT meta_len out of bounds")
        meta = json.loads(data[4 : 4 + meta_len].decode("utf-8"))
        if not isinstance(meta, dict):
            raise ValueError("BINARY_SPLIT metadata must be a JSON object")
        return (meta, data[4 + meta_len :])
    if not data:
        return ({}, b"")
    obj = json.loads(data.decode("utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("MDRP payload must be a JSON object")
    return (obj, b"")


# ---------------------------------------------------------------------------
# Invariant I3: Path normalization, root enforcement, symlink policy
# ---------------------------------------------------------------------------
def _fsync_disabled() -> bool:
    return os.environ.get("MINDIE_DISABLE_FSYNC", "").strip() == "1"


def _is_win_native_path(path: str) -> bool:
    return os.name == "nt" and ((len(path) >= 2 and path[1] == ":") or path.startswith("\\\\"))


def _pmod(path: str):
    return os.path if _is_win_native_path(path) else posixpath


def _lock_fd_nb(fd: int) -> None:
    if fcntl is not None:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    elif msvcrt is not None:  # pragma: no cover - Windows local worker compatibility
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except TimeoutError:
            raise
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EDEADLK):
                raise BlockingIOError(errno.EAGAIN, str(exc)) from exc
            raise


def _unlock_fd(fd: int) -> None:
    if fcntl is not None:
        fcntl.flock(fd, fcntl.LOCK_UN)
    elif msvcrt is not None:  # pragma: no cover - Windows local worker compatibility
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)


def _is_within_root(candidate_real: str, root_real: str) -> bool:
    if _is_win_native_path(candidate_real) or _is_win_native_path(root_real):
        cand_c = os.path.normcase(os.path.normpath(candidate_real))
        root_c = os.path.normcase(os.path.normpath(root_real))
        cand_drive, _ = os.path.splitdrive(cand_c)
        root_drive, _ = os.path.splitdrive(root_c)
        if cand_drive != root_drive:
            return False
        if os.path.isabs(cand_c) != os.path.isabs(root_c):
            return False
        return os.path.commonpath([cand_c, root_c]) == root_c
    root_norm = root_real.rstrip("/") or "/"
    cand_norm = candidate_real.rstrip("/") or "/"
    if root_norm == "/":
        return cand_norm.startswith("/")
    return cand_norm == root_norm or cand_norm.startswith(root_norm + "/")


def _resolve_checked_path(
    path: str,
    root: str | None = None,
    *,
    follow_final_symlink: bool = True,
    return_resolved: bool = False,
) -> str:
    """Enforce Invariant I3: absolute path, zero NUL, root containment, symlink rules."""
    if not isinstance(path, str) or not path:
        raise WorkerOpError("path_policy_error", "Path must be a non-empty string")
    if "\x00" in path:
        raise WorkerOpError("path_policy_error", "Path must not contain NUL bytes")
    pm = _pmod(path)
    if not (posixpath.isabs(path) or (_is_win_native_path(path) and os.path.isabs(path))):
        raise WorkerOpError(
            "path_policy_error",
            f"Path must be absolute: {path!r}",
            details={"path": path},
        )
    norm = pm.normpath(path)
    root_real = os.path.realpath(root) if root else None

    if not follow_final_symlink:
        # Check deepest existing ancestor for parent containment (supports create_dirs=True)
        parent = pm.dirname(norm)
        probe = parent
        while probe and probe != "/" and pm.dirname(probe) != probe and not os.path.lexists(probe):
            probe = pm.dirname(probe)
        parent_real = os.path.realpath(probe) if os.path.lexists(probe) else probe
        if root_real is not None:
            rel_tail = pm.relpath(parent, probe) if probe != parent else ""
            effective_parent = (
                parent_real if not rel_tail or rel_tail == "." else pm.normpath(pm.join(parent_real, rel_tail))
            )
            if not _is_within_root(parent_real, root_real) or not _is_within_root(effective_parent, root_real):
                raise WorkerOpError(
                    "path_escape",
                    f"Target parent {parent!r} escapes root {root!r}",
                    details={"path": norm, "root": root},
                )
        # Refuse symlink overwrite at target itself
        try:
            lst = os.lstat(norm)
        except FileNotFoundError:
            lst = None
        except TimeoutError:
            raise
        except OSError as exc:
            raise WorkerOpError("path_stat_error", f"Cannot lstat {norm!r}: {exc}") from exc
        if lst is not None and stat.S_ISLNK(lst.st_mode):
            raise WorkerOpError(
                "refuse_overwrite_symlink",
                f"Refusing to write/mutate symlink target: {norm!r}",
                details={"path": norm},
            )
        return norm

    # Read/traverse path: allow valid in-root symlink, reject dangling or escaping symlink
    try:
        lst = os.lstat(norm)
    except FileNotFoundError:
        lst = None
    except TimeoutError:
        raise
    except OSError as exc:
        raise WorkerOpError("path_stat_error", f"Cannot lstat {norm!r}: {exc}") from exc

    if lst is not None and stat.S_ISLNK(lst.st_mode) and not os.path.exists(norm):
        raise WorkerOpError(
            "dangling_symlink",
            f"Refusing dangling symlink: {norm!r}",
            details={"path": norm},
        )

    real = os.path.realpath(norm)
    if root_real is not None and not _is_within_root(real, root_real):
        raise WorkerOpError(
            "path_escape",
            f"Path {norm!r} resolves outside root {root!r}",
            details={"path": norm, "resolved": real, "root": root},
        )
    return real if return_resolved else norm


# ---------------------------------------------------------------------------
# 64 Fixed Hash-Bucket Cross-Process Locks (bucket-00..63.lock, NEVER unlinked)
# ---------------------------------------------------------------------------
def default_lock_dir() -> Path:
    override = os.environ.get("MINDIE_REMOTE_LOCK_DIR", "").strip()
    if override:
        return Path(override)
    return Path.home() / ".cache" / "remote-dev" / "locks"


def bucket_index_for_path(abs_path: str) -> tuple[int, str]:
    """Compute canonical (bucket_idx 0..63, norm_key) using realpath(parent)/basename."""
    pm = _pmod(abs_path)
    norm = pm.normpath(abs_path)
    parent = pm.dirname(norm)
    base = pm.basename(norm)
    parent_real = os.path.realpath(parent) if os.path.lexists(parent) else parent
    if _is_win_native_path(parent_real):
        norm_key = os.path.normcase(os.path.join(parent_real, base))
    else:
        norm_key = f"{parent_real.rstrip('/')}/{base}" if parent_real != "/" else f"/{base}"
    idx = hashlib.sha256(norm_key.encode("utf-8")).digest()[0] & 0x3F
    return (idx, norm_key)


class BucketLockManager:
    """Two-layer lock: Layer A in-process WeakValueDictionary + Layer B 64-bucket flock."""

    def __init__(self, lock_dir: Path | None = None) -> None:
        self._lock_dir = lock_dir
        self._map_guard = threading.Lock()
        self._path_locks: weakref.WeakValueDictionary[str, threading.Lock] = (
            weakref.WeakValueDictionary()
        )

    @property
    def lock_dir(self) -> Path:
        return self._lock_dir if self._lock_dir is not None else default_lock_dir()

    def _get_path_lock(self, norm_key: str) -> threading.Lock:
        with self._map_guard:
            lk = self._path_locks.get(norm_key)
            if lk is None:
                lk = threading.Lock()
                self._path_locks[norm_key] = lk
            return lk

    @contextlib.contextmanager
    def lock_paths(
        self,
        paths: Sequence[str],
        *,
        timeout_s: float = 30.0,
        cancel_event: threading.Event | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> Iterator[tuple[int, ...]]:
        """Acquire Layer A thread locks + Layer B 64-bucket flocks in ascending order.

        Bucket files (`bucket-00.lock`..`bucket-63.lock`) are NEVER unlinked.
        Honors optional `cancel_event` / `cancel_check` promptly during lock contention.
        """
        def _is_cancelled() -> bool:
            if cancel_event is not None and cancel_event.is_set():
                return True
            return bool(cancel_check is not None and cancel_check())

        if _is_cancelled():
            raise WorkerOpError(
                "cancelled",
                "Operation cancelled before acquiring path locks",
                submission_state="not_sent",
                details={"cancelled": True, "stage": "pre_lock"},
            )

        if not paths:
            yield ()
            return

        pairs = [bucket_index_for_path(p) for p in paths]
        sorted_keys = sorted({norm_key for _, norm_key in pairs})
        sorted_buckets = tuple(sorted({idx for idx, _ in pairs}))
        deadline_mono = time.monotonic() + max(0.05, float(timeout_s))

        # Layer A: in-process thread locks in strict lexicographical norm_key order
        acquired_thread_locks: list[threading.Lock] = []
        acquired_fds: list[int] = []
        try:
            for key in sorted_keys:
                lk = self._get_path_lock(key)
                while True:
                    if _is_cancelled():
                        raise WorkerOpError(
                            "cancelled",
                            f"Cancelled while waiting for in-process path lock on {key}",
                            submission_state="not_sent",
                            details={"cancelled": True, "stage": "lock_wait_thread", "path": key},
                        )
                    rem = deadline_mono - time.monotonic()
                    if rem <= 0.0:
                        raise TimeoutError(f"Timed out acquiring in-process path lock for {key}")
                    slice_s = min(0.01, rem) if (cancel_event is not None or cancel_check is not None) else rem
                    if lk.acquire(timeout=slice_s):
                        acquired_thread_locks.append(lk)
                        break

            # Layer B: cross-process 64-bucket flock in strict ascending bucket order (0..63)
            ldir = self.lock_dir
            ldir.mkdir(parents=True, exist_ok=True)
            with contextlib.suppress(OSError):
                os.chmod(ldir, 0o700)

            open_flags = os.O_CREAT | os.O_RDWR
            if hasattr(os, "O_CLOEXEC"):
                open_flags |= os.O_CLOEXEC

            for idx in sorted_buckets:
                bpath = ldir / f"bucket-{idx:02d}.lock"
                fd = os.open(bpath, open_flags, 0o600)
                backoff = 0.001
                locked = False
                try:
                    while True:
                        if _is_cancelled():
                            raise WorkerOpError(
                                "cancelled",
                                f"Cancelled while waiting for bucket-{idx:02d}.lock",
                                submission_state="not_sent",
                                details={"cancelled": True, "stage": "lock_wait_flock", "bucket": idx},
                            )
                        try:
                            _lock_fd_nb(fd)
                            locked = True
                            break
                        except BlockingIOError:
                            if _is_cancelled():
                                raise WorkerOpError(
                                    "cancelled",
                                    f"Cancelled while waiting for bucket-{idx:02d}.lock",
                                    submission_state="not_sent",
                                    details={"cancelled": True, "stage": "lock_wait_flock", "bucket": idx},
                                ) from None
                            rem = deadline_mono - time.monotonic()
                            if rem <= 0.0:
                                raise TimeoutError(
                                    f"Timed out acquiring bucket-{idx:02d}.lock after {timeout_s:.2f}s"
                                ) from None
                            wait_s = min(backoff, max(0.001, rem))
                            if cancel_event is not None:
                                cancel_event.wait(wait_s)
                            else:
                                time.sleep(wait_s)
                            backoff = min(0.02, backoff * 1.5)
                        except TimeoutError:
                            raise
                        except OSError as exc:
                            if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                                if _is_cancelled():
                                    raise WorkerOpError(
                                        "cancelled",
                                        f"Cancelled while waiting for bucket-{idx:02d}.lock",
                                        submission_state="not_sent",
                                        details={"cancelled": True, "stage": "lock_wait_flock", "bucket": idx},
                                    ) from exc
                                rem = deadline_mono - time.monotonic()
                                if rem <= 0.0:
                                    raise TimeoutError(
                                        f"Timed out acquiring bucket-{idx:02d}.lock"
                                    ) from exc
                                wait_s = min(backoff, max(0.001, rem))
                                if cancel_event is not None:
                                    cancel_event.wait(wait_s)
                                else:
                                    time.sleep(wait_s)
                                backoff = min(0.02, backoff * 1.5)
                            else:
                                raise
                finally:
                    if not locked:
                        os.close(fd)
                acquired_fds.append(fd)

            yield sorted_buckets
        finally:
            # Strict reverse order unlock; NEVER unlink bucket files
            for fd in reversed(acquired_fds):
                with contextlib.suppress(OSError):
                    _unlock_fd(fd)
                with contextlib.suppress(OSError):
                    os.close(fd)
            for lk in reversed(acquired_thread_locks):
                lk.release()


def _signal_pgid(pgid: int, sig: signal.Signals) -> None:
    if hasattr(os, "killpg"):
        os.killpg(pgid, sig)
    else:  # pragma: no cover - Windows local worker compatibility
        os.kill(pgid, signal.SIGTERM)


# ---------------------------------------------------------------------------
# Inflight cancellation & subprocess group management (Invariant I5)
# ---------------------------------------------------------------------------
@dataclass
class InflightToken:
    req_id: int
    cancel_event: threading.Event = field(default_factory=threading.Event)
    active_pgids: set[int] = field(default_factory=set)
    active_sockets: set[socket.socket] = field(default_factory=set)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def register_pgid(self, pgid: int) -> bool:
        with self.lock:
            if self.cancel_event.is_set():
                return False
            self.active_pgids.add(pgid)
            return True

    def unregister_pgid(self, pgid: int) -> None:
        with self.lock:
            self.active_pgids.discard(pgid)

    def register_socket(self, sock: socket.socket) -> bool:
        with self.lock:
            if self.cancel_event.is_set():
                return False
            self.active_sockets.add(sock)
            return True

    def unregister_socket(self, sock: socket.socket) -> None:
        with self.lock:
            self.active_sockets.discard(sock)

    def cancel(self) -> None:
        with self.lock:
            self.cancel_event.set()
            pgids = list(self.active_pgids)
            socks = list(self.active_sockets)
        for sock in socks:
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
            with contextlib.suppress(OSError):
                sock.close()
        if not pgids:
            return
        for pgid in pgids:
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                _signal_pgid(pgid, signal.SIGTERM)
        # Escalate to SIGKILL asynchronously after 250ms grace so cancel lane stays <100ms
        def _escalate() -> None:
            time.sleep(0.25)
            with self.lock:
                still = list(self.active_pgids)
            kill_sig = getattr(signal, "SIGKILL", signal.SIGTERM)
            for pgid in still:
                with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                    _signal_pgid(pgid, kill_sig)

        t = threading.Thread(target=_escalate, daemon=True)
        t.start()


def _kill_pgid_now(pgid: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        _signal_pgid(pgid, getattr(signal, "SIGKILL", signal.SIGTERM))


# ---------------------------------------------------------------------------
# Streaming I/O, magic sniffing, unified diff, atomic replace helpers
# ---------------------------------------------------------------------------
def _sniff_image_mime(head: bytes) -> str | None:
    if len(head) >= 8 and head[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if len(head) >= 3 and head[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if len(head) >= 6 and head[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    if len(head) >= 2 and head[:2] == b"BM":
        return "image/bmp"
    stripped = head.lstrip()
    if stripped.startswith(b"<svg") or (stripped.startswith(b"<?xml") and b"<svg" in stripped[:512]):
        return "image/svg+xml"
    return None


def _hash_stream(fh: BinaryIO) -> tuple[str, int]:
    h = hashlib.sha256()
    total = 0
    while True:
        chunk = fh.read(STREAM_HASH_CHUNK_BYTES)
        if not chunk:
            break
        h.update(chunk)
        total += len(chunk)
    return (h.hexdigest(), total)


def _stream_sha256(path: str) -> tuple[str, int]:
    with open(path, "rb") as fh:
        return _hash_stream(fh)


def _fsync_dir(dir_path: str) -> None:
    if _fsync_disabled() or os.name == "nt":
        return
    try:
        dfd = os.open(dir_path, os.O_RDONLY)
    except TimeoutError:
        raise
    except OSError as exc:
        logging.getLogger(__name__).warning("directory_open_failed: %s", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
        return
    try:
        os.fsync(dfd)
    except TimeoutError:
        raise
    except OSError as exc:
        logging.getLogger(__name__).warning("directory_fsync_failed: %s", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
    finally:
        os.close(dfd)


def _atomic_write_bytes(target_path: str, data: bytes, *, mode: int | None = None) -> os.stat_result:
    pm = _pmod(target_path)
    parent = pm.dirname(target_path) or "/"
    base = pm.basename(target_path)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{base}.", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            view = memoryview(data)
            off = 0
            while off < len(view):
                n = fh.write(view[off : off + STREAM_HASH_CHUNK_BYTES])
                off += n
            fh.flush()
            if not _fsync_disabled():
                os.fsync(fh.fileno())
        if mode is not None:
            os.chmod(tmp_name, mode & 0o7777)
        os.replace(tmp_name, target_path)
        _fsync_dir(parent)
        return os.stat(target_path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def _bounded_unified_diff(
    old_text: str,
    new_text: str,
    path: str,
    *,
    max_bytes: int = MAX_UNIFIED_DIFF_BYTES,
) -> tuple[str, bool]:
    diff_iter = difflib.unified_diff(
        old_text.splitlines(keepends=True),
        new_text.splitlines(keepends=True),
        fromfile=f"a{path}" if path.startswith("/") else f"a/{path}",
        tofile=f"b{path}" if path.startswith("/") else f"b/{path}",
        n=3,
    )
    parts: list[str] = []
    used = 0
    truncated = False
    for line in diff_iter:
        encoded_len = len(line.encode("utf-8", errors="replace"))
        if used + encoded_len > max_bytes:
            truncated = True
            break
        parts.append(line)
        used += encoded_len
    return ("".join(parts), truncated)


def _detect_encoding_from_head(head: bytes) -> str:
    if head.startswith(b"\xff\xfe"):
        return "utf-16-le"
    if head.startswith(b"\xfe\xff"):
        return "utf-16-be"
    if head.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    return "utf-8"


def _check_prior_read_locked(
    norm_path: str,
    st: os.stat_result,
    *,
    require_prior_read: bool,
    has_prior_read: bool,
    expected_sha256: str | None,
    expected_stat: Sequence[int] | None,
) -> None:
    """Verify inline read-before-write assertion while holding the 64-bucket write lock."""
    if not (require_prior_read or expected_sha256 is not None or expected_stat is not None):
        return
    if require_prior_read and not has_prior_read and expected_sha256 is None and expected_stat is None:
        raise WorkerOpError(
            "prior_read_required",
            f"Refusing to mutate existing file {norm_path!r} without a prior read",
            details={"path": norm_path},
        )
    if expected_sha256 is not None:
        actual_sha, _ = _stream_sha256(norm_path)
        if actual_sha != expected_sha256:
            raise WorkerOpError(
                "concurrent_modification_conflict",
                f"File {norm_path!r} changed since last read (SHA-256 mismatch)",
                details={
                    "path": norm_path,
                    "expected_sha256": expected_sha256,
                    "actual_sha256": actual_sha,
                },
            )
    elif expected_stat is not None:
        if len(expected_stat) != 3:
            raise WorkerOpError("invalid_expected_stat", "expected_stat must have 3 ints (ino, size, mtime_ns)")
        actual_tuple = (st.st_ino, st.st_size, st.st_mtime_ns)
        exp_tuple = (int(expected_stat[0]), int(expected_stat[1]), int(expected_stat[2]))
        if actual_tuple != exp_tuple:
            raise WorkerOpError(
                "concurrent_modification_conflict",
                f"File {norm_path!r} changed since last read (stat mismatch)",
                details={
                    "path": norm_path,
                    "expected_stat": list(exp_tuple),
                    "actual_stat": list(actual_tuple),
                },
            )


# ---------------------------------------------------------------------------
# Op 1: `read` (Unified 4 MiB tiered single-pass hash / tail-read seek / image)
# ---------------------------------------------------------------------------
def _open_resolved_read_fd(path: str, flags: int) -> int:
    # Refuse symlinks swapped into the already resolved path.
    components = path.lstrip("/").split("/")
    dir_flags = (os.O_PATH if sys.platform.startswith("linux") else os.O_RDONLY) | os.O_DIRECTORY
    dir_fd = os.open("/", dir_flags)
    try:
        for component in components[:-1]:
            child_fd = os.open(component, dir_flags | os.O_NOFOLLOW, dir_fd=dir_fd)
            os.close(dir_fd)
            dir_fd = child_fd
        return os.open(components[-1] or ".", flags | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
    finally:
        os.close(dir_fd)


def _open_direct_read(path: str, root: str | None) -> BinaryIO:
    resolved = _resolve_checked_path(path, root, return_resolved=True)
    if _is_sensitive_rel_path(posixpath.normpath(path)) or _is_sensitive_rel_path(resolved):
        raise WorkerOpError("sensitive_path_blocked", "Direct read of a sensitive path is blocked")
    try:
        return open(resolved, "rb", opener=_open_resolved_read_fd)
    except FileNotFoundError as exc:
        raise WorkerOpError("file_not_found", f"File not found: {path}") from exc
    except TimeoutError:
        raise
    except OSError as exc:
        raise WorkerOpError("file_open_error", f"Cannot open {path}: {exc}") from exc


def _tail_lines_reverse_seek(fh: BinaryIO, file_size: int, count: int) -> tuple[bytes, int]:
    """Read last `count` lines via backward 64 KiB seek chunks (O(tail) I/O for >4 MiB files)."""
    if count <= 0 or file_size == 0:
        return (b"", 0)
    chunks: list[bytes] = []
    newlines = 0
    pos = file_size
    while pos > 0 and newlines <= count:
        step = min(STREAM_HASH_CHUNK_BYTES, pos)
        pos -= step
        fh.seek(pos)
        buf = fh.read(step)
        if not buf:
            break
        chunks.append(buf)
        newlines += buf.count(b"\n")
    return b"".join(reversed(chunks)), pos


def _mark_decode_error(exc: UnicodeDecodeError) -> tuple[str, int]:
    # Strict UTF decoders never emit surrogate code points. Record each replaced span's width.
    return chr(0xDC00 + exc.end - exc.start), exc.end


codecs.register_error("mindie_read_cursor", _mark_decode_error)


def _text_prefix_bytes(raw: bytes | bytearray, encoding: str, prefix: str) -> int:
    bom_bytes = 0
    if encoding == "utf-8-sig":
        bom_bytes = len(codecs.BOM_UTF8) if raw.startswith(codecs.BOM_UTF8) else 0
        encoding = "utf-8"
    if "\ufffd" not in prefix:
        return bom_bytes + len(prefix.encode(encoding))
    marked = raw[bom_bytes:].decode(encoding, errors="mindie_read_cursor")[:len(prefix)]
    return bom_bytes + sum(
        ord(ch) - 0xDC00 if "\udc01" <= ch <= "\udc04" else len(ch.encode(encoding))
        for ch in marked
    )


def _op_read(params: dict[str, Any], token: InflightToken) -> tuple[dict[str, Any], bytes]:
    del token
    path = str(params["path"])
    norm_path = posixpath.normpath(path)
    with _open_direct_read(path, params.get("root")) as fh:
        pre_st = os.fstat(fh.fileno())
        if not stat.S_ISREG(pre_st.st_mode):
            raise WorkerOpError("not_a_regular_file", f"Target is not a regular file: {norm_path}")

        pre_tuple = (pre_st.st_ino, pre_st.st_size, pre_st.st_mtime_ns)
        tier_a = pre_st.st_size <= TIER_BYTES_THRESHOLD
        sha256_hex: str | None = None
        truncated = False
        start_line = 1
        total_lines: int | None = None
        raw_start = 0
        preceding_lines: list[str] = []
        next_byte_offset: int | None = None

        first_chunk = fh.read(STREAM_HASH_CHUNK_BYTES)
        img_mime = _sniff_image_mime(first_chunk[:512])
        if img_mime is not None:
            if pre_st.st_size > MAX_READ_BYTES_CAP:
                raise WorkerOpError(
                    "image_too_large",
                    f"Image {norm_path} ({pre_st.st_size} bytes) exceeds 32 MiB ceiling",
                    details={"size": pre_st.st_size, "limit": MAX_READ_BYTES_CAP},
                )
            if pre_st.st_size <= TIER_BYTES_THRESHOLD:
                h = hashlib.sha256()
                buf = bytearray(first_chunk)
                h.update(first_chunk)
                while True:
                    chunk = fh.read(STREAM_HASH_CHUNK_BYTES)
                    if not chunk:
                        break
                    h.update(chunk)
                    buf.extend(chunk)
                return (
                    {
                        "kind": "image",
                        "path": norm_path,
                        "mime": img_mime,
                        "size": pre_st.st_size,
                        "ino": pre_st.st_ino,
                        "mtime_ns": pre_st.st_mtime_ns,
                        "sha256": h.hexdigest(),
                        "needs_stream": False,
                    },
                    bytes(buf),
                )
            return (
                {
                    "kind": "image",
                    "path": norm_path,
                    "mime": img_mime,
                    "size": pre_st.st_size,
                    "ino": pre_st.st_ino,
                    "mtime_ns": pre_st.st_mtime_ns,
                    "sha256": None,
                    "needs_stream": True,
                },
                b"",
            )

        encoding = _detect_encoding_from_head(first_chunk[:512])
        offset = int(params.get("offset", 1))
        limit = max(1, int(params.get("limit", 200)))
        max_chars_raw = params.get("max_chars")
        max_chars = int(max_chars_raw) if max_chars_raw is not None else None
        byte_offset_raw = params.get("byte_offset")
        byte_offset = int(byte_offset_raw) if byte_offset_raw is not None else None
        max_bytes_raw = params.get("max_bytes")
        max_bytes = int(max_bytes_raw) if max_bytes_raw is not None else None

        if tier_a:
            # Tier A (<= 4 MiB): strictly SINGLE-OPEN, SINGLE-PASS streaming read (SHA-256 + slice)
            h = hashlib.sha256()
            if byte_offset is not None:
                b_start = max(0, byte_offset)
                b_cap = max_bytes if max_bytes is not None else TIER_BYTES_THRESHOLD
                b_end = b_start + max(0, b_cap)
                collected = bytearray()
                pos = 0
                chunk = first_chunk
                while chunk:
                    h.update(chunk)
                    c_end = pos + len(chunk)
                    if c_end > b_start and pos < b_end:
                        s0 = max(0, b_start - pos)
                        s1 = min(len(chunk), b_end - pos)
                        collected.extend(chunk[s0:s1])
                    pos = c_end
                    chunk = fh.read(STREAM_HASH_CHUNK_BYTES)
                sha256_hex = h.hexdigest()
                raw, raw_start = collected, b_start
                content = raw.decode(encoding if b_start == 0 else encoding.removesuffix("-sig"), errors="replace")
                truncated = b_end < pos
                lines_returned = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
            else:
                raw_all = bytearray()
                chunk = first_chunk
                while chunk:
                    h.update(chunk)
                    raw_all.extend(chunk)
                    chunk = fh.read(STREAM_HASH_CHUNK_BYTES)
                sha256_hex = h.hexdigest()
                raw = raw_all
                full_text = raw.decode(encoding, errors="replace")
                lines = full_text.splitlines(keepends=True)
                total_lines = len(lines)
                if offset < 0:
                    tail_n = abs(offset)
                    selected = lines[-tail_n:] if tail_n > 0 else []
                    if limit < len(selected):
                        selected = selected[:limit]
                        truncated = True
                    start_line = max(1, total_lines - tail_n + 1)
                else:
                    idx0 = max(0, offset - 1)
                    selected = lines[idx0 : idx0 + limit]
                    start_line = idx0 + 1
                    truncated = (idx0 + len(selected)) < total_lines
                if max_chars is not None:
                    preceding_lines = lines[:start_line - 1]
                content = "".join(selected)
                lines_returned = len(selected)
        else:
            # Tier B (> 4 MiB): skip full-file SHA-256; bounded forward stream or reverse-seek tail
            if byte_offset is not None:
                b_start = max(0, byte_offset)
                b_cap = min(max_bytes if max_bytes is not None else 256 * 1024, TIER_BYTES_THRESHOLD)
                fh.seek(b_start)
                raw = fh.read(b_cap)
                raw_start = b_start
                content = raw.decode(encoding if b_start == 0 else encoding.removesuffix("-sig"), errors="replace")
                truncated = (b_start + len(raw)) < pre_st.st_size
                lines_returned = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
            elif offset < 0:
                tail_n = abs(offset)
                raw, raw_start = _tail_lines_reverse_seek(fh, pre_st.st_size, tail_n)
                text = raw.decode(encoding if raw_start == 0 else encoding.removesuffix("-sig"), errors="replace")
                lines = text.splitlines(keepends=True)
                selected = lines[-tail_n:]
                if max_chars is not None:
                    preceding_lines = lines[:-tail_n]
                if limit < len(selected):
                    selected = selected[:limit]
                    truncated = True
                start_line = -tail_n
                content = "".join(selected)
                lines_returned = len(selected)
            else:
                fh.seek(0)
                idx0 = max(0, offset - 1)
                target_end = idx0 + limit
                selected_lines: list[str] = []
                bytes_cap = max_bytes if max_bytes is not None else TIER_BYTES_THRESHOLD
                collected_bytes = 0
                raw = bytearray()
                for line_idx, raw_line in enumerate(fh):
                    if line_idx < idx0:
                        raw_start += len(raw_line)
                        continue
                    if line_idx >= target_end or (collected_bytes + len(raw_line) > bytes_cap and selected_lines):
                        truncated = True
                        break
                    line_encoding = encoding if raw_start + collected_bytes == 0 else encoding.removesuffix("-sig")
                    selected_lines.append(raw_line.decode(line_encoding, errors="replace"))
                    if max_chars is not None:
                        raw.extend(raw_line)
                    collected_bytes += len(raw_line)
                start_line = idx0 + 1
                content = "".join(selected_lines)
                lines_returned = len(selected_lines)

    if max_chars is not None and max_chars >= 0 and len(content) > max_chars:
        next_char = content[max_chars]
        content = content[:max_chars]
        if byte_offset is not None:
            lines_returned = content.count("\n")
        else:
            ends_line = content[-1:].splitlines() == [""] and not (
                content.endswith("\r") and next_char == "\n"
            )
            lines_returned = len(content.splitlines()) - int(bool(content) and not ends_line)
        window_encoding = encoding if raw_start == 0 else encoding.removesuffix("-sig")
        next_byte_offset = raw_start + _text_prefix_bytes(raw, window_encoding, "".join(preceding_lines) + content)
        truncated = True

    concurrent_modification = False
    try:
        post_st = os.stat(norm_path)
        concurrent_modification = (post_st.st_ino, post_st.st_size, post_st.st_mtime_ns) != pre_tuple
    except TimeoutError:
        raise
    except OSError:
        concurrent_modification = True

    return (
        {
            "kind": "text",
            "path": norm_path,
            "content": content,
            "encoding": encoding,
            "size": pre_st.st_size,
            "ino": pre_st.st_ino,
            "mtime_ns": pre_st.st_mtime_ns,
            "sha256": sha256_hex,
            "tier": "inline_hash" if tier_a else "large_stream",
            "start_line": start_line,
            "lines_returned": lines_returned,
            "total_lines": total_lines,
            "truncated": truncated,
            **({"next_byte_offset": next_byte_offset} if next_byte_offset is not None else {}),
            "concurrent_modification": concurrent_modification,
        },
        b"",
    )


# ---------------------------------------------------------------------------
# Op 2: `write` (64-bucket lock + inline read-before-write + streaming append)
# ---------------------------------------------------------------------------
def _op_write(
    params: dict[str, Any],
    token: InflightToken,
    lock_mgr: BucketLockManager,
) -> tuple[dict[str, Any], bytes]:
    if token.cancel_event.is_set():
        raise WorkerOpError(
            "cancelled",
            "write cancelled before lock acquisition",
            submission_state="not_sent",
            details={"cancelled": True, "op": "write", "stage": "pre_lock"},
        )
    norm_path = _resolve_checked_path(str(params["path"]), params.get("root"), follow_final_symlink=False)
    content = str(params.get("content", ""))
    mode = str(params.get("mode", "overwrite"))
    if mode not in ("overwrite", "create_only", "append"):
        raise WorkerOpError("invalid_write_mode", f"Unsupported write mode: {mode!r}")
    create_dirs = bool(params.get("create_dirs", True))
    require_prior_read = bool(params.get("require_prior_read", False))
    has_prior_read = bool(params.get("has_prior_read", False))
    expected_sha256 = params.get("expected_sha256")
    expected_stat = params.get("expected_stat")

    data = content.encode("utf-8")
    parent = posixpath.dirname(norm_path) or "/"

    with lock_mgr.lock_paths([norm_path], cancel_event=token.cancel_event):
        # Re-check target symlink inside bucket lock (eliminates TOCTOU)
        try:
            lst = os.lstat(norm_path)
        except FileNotFoundError:
            lst = None
        except TimeoutError:
            raise
        except OSError as exc:
            raise WorkerOpError("stat_error", f"Cannot lstat {norm_path}: {exc}") from exc

        if lst is not None:
            if stat.S_ISLNK(lst.st_mode):
                raise WorkerOpError(
                    "refuse_overwrite_symlink",
                    f"Refusing to write symlink target: {norm_path!r}",
                )
            if stat.S_ISDIR(lst.st_mode):
                raise WorkerOpError("target_is_directory", f"Target path is a directory: {norm_path!r}")
            if mode == "create_only":
                raise WorkerOpError("file_already_exists", f"Target already exists: {norm_path!r}")
            _check_prior_read_locked(
                norm_path,
                lst,
                require_prior_read=require_prior_read,
                has_prior_read=has_prior_read,
                expected_sha256=str(expected_sha256) if expected_sha256 is not None else None,
                expected_stat=expected_stat,
            )
        elif expected_sha256 is not None or expected_stat is not None:
            raise WorkerOpError(
                "concurrent_modification_conflict",
                f"Target file {norm_path!r} does not exist (CAS precondition mismatch)",
                details={"path": norm_path},
            )

        if token.cancel_event.is_set():
            raise WorkerOpError(
                "cancelled",
                f"Write on {norm_path!r} cancelled before filesystem mutation",
                submission_state="not_sent",
                details={"cancelled": True, "op": "write", "stage": "pre_commit", "path": norm_path},
            )

        if not os.path.isdir(parent):
            if create_dirs:
                os.makedirs(parent, exist_ok=True)
            else:
                raise WorkerOpError("parent_dir_missing", f"Parent directory does not exist: {parent!r}")

        if mode == "append":
            # Strictly O(len(content)) memory: NEVER reads existing file into memory
            flags = os.O_WRONLY | os.O_APPEND
            if lst is None:
                flags |= os.O_CREAT
            if hasattr(os, "O_NOFOLLOW"):
                flags |= os.O_NOFOLLOW
            fd = os.open(norm_path, flags, 0o644)
            try:
                view = memoryview(data)
                off = 0
                while off < len(view):
                    n = os.write(fd, view[off : off + STREAM_HASH_CHUNK_BYTES])
                    if n <= 0:
                        break
                    off += n
                if not _fsync_disabled():
                    os.fsync(fd)
                new_st = os.fstat(fd)
            finally:
                os.close(fd)
            new_sha: str | None = None
            if new_st.st_size <= TIER_BYTES_THRESHOLD:
                new_sha, _ = _stream_sha256(norm_path)
            return (
                {
                    "path": norm_path,
                    "mode": mode,
                    "bytes_written": len(data),
                    "size": new_st.st_size,
                    "ino": new_st.st_ino,
                    "mtime_ns": new_st.st_mtime_ns,
                    "sha256": new_sha,
                    "unified_diff": None,
                    "diff_truncated": False,
                },
                b"",
            )

        old_text: str | None = None
        preserve_mode: int | None = None
        if lst is not None:
            preserve_mode = stat.S_IMODE(lst.st_mode)
            if lst.st_size <= TIER_BYTES_THRESHOLD:
                with open(norm_path, "rb") as fh:
                    old_text = fh.read().decode("utf-8", errors="replace")

        new_st = _atomic_write_bytes(norm_path, data, mode=preserve_mode)
        new_sha = hashlib.sha256(data).hexdigest() if len(data) <= TIER_BYTES_THRESHOLD else None
        diff_text: str | None = None
        diff_truncated = False
        if old_text is not None:
            diff_text, diff_truncated = _bounded_unified_diff(old_text, content, norm_path)
        elif len(data) <= TIER_BYTES_THRESHOLD:
            diff_text, diff_truncated = _bounded_unified_diff("", content, norm_path)

        return (
            {
                "path": norm_path,
                "mode": mode,
                "bytes_written": len(data),
                "size": new_st.st_size,
                "ino": new_st.st_ino,
                "mtime_ns": new_st.st_mtime_ns,
                "sha256": new_sha,
                "unified_diff": diff_text,
                "diff_truncated": diff_truncated,
            },
            b"",
        )


# ---------------------------------------------------------------------------
# Op 3: `edit` (single & atomic sequential edits[] with dynamic line_delta)
# ---------------------------------------------------------------------------
def _apply_edit_hunk(
    text: str,
    *,
    old_string: str,
    new_string: str,
    replace_all: bool,
    start_line: int | None,
    end_line: int | None,
    line_delta: int,
    edit_index: int,
) -> tuple[str, int, int]:
    if not old_string:
        raise WorkerOpError(
            "edit_empty_old_string",
            f"Edit #{edit_index} has empty old_string",
            details={"edit_index": edit_index},
        )
    if old_string == new_string:
        raise WorkerOpError(
            "edit_no_change",
            f"Edit #{edit_index} old_string equals new_string",
            details={"edit_index": edit_index},
        )

    if start_line is not None or end_line is not None:
        lines = text.splitlines(keepends=True)
        total = len(lines)
        s_idx = max(0, (start_line + line_delta - 1)) if start_line is not None else 0
        e_idx = min(total, (end_line + line_delta)) if end_line is not None else total
        if s_idx > e_idx or s_idx >= total:
            raise WorkerOpError(
                "edit_line_range_out_of_bounds",
                f"Edit #{edit_index} line window [{s_idx + 1}, {e_idx}] out of bounds (total {total})",
                details={"edit_index": edit_index, "total_lines": total},
            )
        prefix = "".join(lines[:s_idx])
        window = "".join(lines[s_idx:e_idx])
        suffix = "".join(lines[e_idx:])
    else:
        prefix = ""
        window = text
        suffix = ""

    count = window.count(old_string)
    if count == 0:
        raise WorkerOpError(
            "edit_target_not_found",
            f"Edit #{edit_index} target string not found",
            details={"edit_index": edit_index},
        )
    if not replace_all and count > 1:
        raise WorkerOpError(
            "edit_target_ambiguous",
            f"Edit #{edit_index} matched {count} occurrences; set replace_all=True or narrow line bounds",
            details={"edit_index": edit_index, "matches": count},
        )

    if replace_all:
        new_window = window.replace(old_string, new_string)
        replacements = count
    else:
        new_window = window.replace(old_string, new_string, 1)
        replacements = 1

    old_nl = old_string.count("\n")
    new_nl = new_string.count("\n")
    delta = (new_nl - old_nl) * replacements
    return (prefix + new_window + suffix, replacements, delta)


def _op_edit(
    params: dict[str, Any],
    token: InflightToken,
    lock_mgr: BucketLockManager,
) -> tuple[dict[str, Any], bytes]:
    if token.cancel_event.is_set():
        raise WorkerOpError(
            "cancelled",
            "edit cancelled before lock acquisition",
            submission_state="not_sent",
            details={"cancelled": True, "op": "edit", "stage": "pre_lock"},
        )
    norm_path = _resolve_checked_path(str(params["path"]), params.get("root"), follow_final_symlink=False)
    edits_raw = params.get("edits")
    if not isinstance(edits_raw, list) or not edits_raw:
        raise WorkerOpError("edit_empty_edits", "At least one edit hunk is required")

    normalize_crlf = bool(params.get("normalize_crlf", True))
    require_prior_read = bool(params.get("require_prior_read", False))
    has_prior_read = bool(params.get("has_prior_read", False))
    expected_sha256 = params.get("expected_sha256")
    expected_stat = params.get("expected_stat")

    with lock_mgr.lock_paths([norm_path], cancel_event=token.cancel_event):
        try:
            lst = os.lstat(norm_path)
        except FileNotFoundError as exc:
            raise WorkerOpError("file_not_found", f"Cannot edit missing file: {norm_path!r}") from exc
        except TimeoutError:
            raise
        except OSError as exc:
            raise WorkerOpError("stat_error", f"Cannot lstat {norm_path}: {exc}") from exc

        if stat.S_ISLNK(lst.st_mode):
            raise WorkerOpError("refuse_overwrite_symlink", f"Refusing to edit symlink: {norm_path!r}")
        if not stat.S_ISREG(lst.st_mode):
            raise WorkerOpError("not_a_regular_file", f"Target is not a regular file: {norm_path!r}")
        if lst.st_size > MAX_EDIT_FILE_BYTES:
            raise WorkerOpError(
                "edit_file_too_large",
                f"File {norm_path!r} ({lst.st_size} bytes) exceeds 16 MiB edit ceiling",
                details={"size": lst.st_size, "limit": MAX_EDIT_FILE_BYTES},
            )

        _check_prior_read_locked(
            norm_path,
            lst,
            require_prior_read=require_prior_read,
            has_prior_read=has_prior_read,
            expected_sha256=str(expected_sha256) if expected_sha256 is not None else None,
            expected_stat=expected_stat,
        )

        with open(norm_path, "rb") as fh:
            raw_bytes = fh.read()
        orig_text = raw_bytes.decode("utf-8", errors="surrogateescape")
        had_crlf = "\r\n" in orig_text
        working = orig_text.replace("\r\n", "\n") if normalize_crlf else orig_text

        total_replacements = 0
        line_delta = 0
        for idx, item in enumerate(edits_raw):
            if token.cancel_event.is_set():
                raise WorkerOpError(
                    "cancelled",
                    f"Edit on {norm_path!r} cancelled before filesystem mutation",
                    submission_state="not_sent",
                    details={"cancelled": True, "op": "edit", "stage": "staging", "path": norm_path},
                )
            if not isinstance(item, dict):
                raise WorkerOpError("invalid_edit_hunk", f"Edit #{idx} must be an object")
            old_s = str(item.get("old_string", ""))
            new_s = str(item.get("new_string", ""))
            if normalize_crlf:
                old_s = old_s.replace("\r\n", "\n")
                new_s = new_s.replace("\r\n", "\n")
            working, reps, delta = _apply_edit_hunk(
                working,
                old_string=old_s,
                new_string=new_s,
                replace_all=bool(item.get("replace_all", False)),
                start_line=int(item["start_line"]) if item.get("start_line") is not None else None,
                end_line=int(item["end_line"]) if item.get("end_line") is not None else None,
                line_delta=line_delta,
                edit_index=idx,
            )
            total_replacements += reps
            line_delta += delta

        final_text = working.replace("\n", "\r\n") if (normalize_crlf and had_crlf) else working
        final_bytes = final_text.encode("utf-8", errors="surrogateescape")
        if token.cancel_event.is_set():
            raise WorkerOpError(
                "cancelled",
                f"Edit on {norm_path!r} cancelled before filesystem mutation",
                submission_state="not_sent",
                details={"cancelled": True, "op": "edit", "stage": "pre_commit", "path": norm_path},
            )
        new_st = _atomic_write_bytes(norm_path, final_bytes, mode=stat.S_IMODE(lst.st_mode))
        new_sha = hashlib.sha256(final_bytes).hexdigest() if len(final_bytes) <= TIER_BYTES_THRESHOLD else None
        diff_text, diff_truncated = _bounded_unified_diff(
            raw_bytes.decode("utf-8", errors="replace"),
            final_bytes.decode("utf-8", errors="replace"),
            norm_path,
        )

        return (
            {
                "path": norm_path,
                "replacements": total_replacements,
                "size": new_st.st_size,
                "ino": new_st.st_ino,
                "mtime_ns": new_st.st_mtime_ns,
                "sha256": new_sha,
                "unified_diff": diff_text,
                "diff_truncated": diff_truncated,
            },
            b"",
        )


# ---------------------------------------------------------------------------
# Op 4: `apply_patch` (Zero-git virtual{} transactional Freeform + Unified Diff)
# ---------------------------------------------------------------------------
@dataclass
class _PatchHunk:
    old_lines: list[str]
    new_lines: list[str]
    context_lines: list[tuple[int, int]] = field(default_factory=list)
    old_start: int | None = None  # 1-based hint for Unified Diff
    context_header: str | None = None
    is_eof: bool = False
    new_endings: list[str | None] = field(default_factory=list)


@dataclass
class _PatchFileOp:
    kind: str  # "add" | "delete" | "update"
    src_path: str
    dst_path: str
    hunks: list[_PatchHunk] = field(default_factory=list)
    new_content: str | None = None


_UNIFIED_HUNK_RE = re.compile(r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@(.*)$")
_NO_NEWLINE_MARKERS = (r"\ No newline at end of file", r"\\ No newline at end of file")


def _strip_diff_prefix(raw_path: str) -> str:
    cleaned = raw_path.strip().split("\t", 1)[0].strip()
    if cleaned.startswith('"') and cleaned.endswith('"') and len(cleaned) >= 2:
        cleaned = cleaned[1:-1]
    if cleaned.startswith("a/") or cleaned.startswith("b/"):
        return cleaned[2:]
    return cleaned


def _parse_codex_freeform_patch(patch_text: str) -> list[_PatchFileOp]:
    lines = patch_text.replace("\r\n", "\n").split("\n")
    # Locate *** Begin Patch
    start_idx = -1
    for i, ln in enumerate(lines):
        if ln.strip() == "*** Begin Patch":
            start_idx = i + 1
            break
    if start_idx < 0:
        raise WorkerOpError("patch_parse_error", "Missing '*** Begin Patch' header")

    ops: list[_PatchFileOp] = []
    i = start_idx
    found_end = False
    while i < len(lines):
        line = lines[i]
        if line.strip() == "*** End Patch":
            found_end = True
            break
        if line.startswith("*** Add File:"):
            dst = line[len("*** Add File:") :].strip()
            if not dst:
                raise WorkerOpError("patch_parse_error", "Empty path in '*** Add File:'")
            i += 1
            added_lines: list[str] = []
            while i < len(lines) and not lines[i].startswith("*** "):
                ln = lines[i]
                if ln.startswith("+"):
                    added_lines.append(ln[1:])
                elif ln == "":
                    # Tolerate blank trailing line before next marker
                    if i + 1 < len(lines) and lines[i + 1].startswith("*** "):
                        i += 1
                        break
                    added_lines.append("")
                else:
                    raise WorkerOpError(
                        "patch_parse_error",
                        f"Add File line must start with '+': {ln!r}",
                    )
                i += 1
            content = "\n".join(added_lines) + ("\n" if added_lines else "")
            ops.append(_PatchFileOp(kind="add", src_path=dst, dst_path=dst, new_content=content))
            continue

        if line.startswith("*** Delete File:"):
            src = line[len("*** Delete File:") :].strip()
            if not src:
                raise WorkerOpError("patch_parse_error", "Empty path in '*** Delete File:'")
            ops.append(_PatchFileOp(kind="delete", src_path=src, dst_path=src))
            i += 1
            continue

        if line.startswith("*** Update File:"):
            src = line[len("*** Update File:") :].strip()
            if not src:
                raise WorkerOpError("patch_parse_error", "Empty path in '*** Update File:'")
            dst = src
            i += 1
            if i < len(lines) and lines[i].startswith("*** Move to:"):
                dst = lines[i][len("*** Move to:") :].strip()
                if not dst:
                    raise WorkerOpError("patch_parse_error", "Empty path in '*** Move to:'")
                i += 1
            hunks: list[_PatchHunk] = []
            cur_old: list[str] | None = None
            cur_new: list[str] | None = None
            cur_context: list[tuple[int, int]] = []
            cur_hdr: str | None = None
            cur_eof = False

            def _flush_hunk(target_hunks: list[_PatchHunk] = hunks) -> None:
                nonlocal cur_old, cur_new, cur_context, cur_hdr, cur_eof
                if cur_old is not None and cur_new is not None and (cur_old or cur_new):
                    target_hunks.append(
                        _PatchHunk(
                            old_lines=cur_old,
                            new_lines=cur_new,
                            context_lines=cur_context,
                            context_header=cur_hdr,
                            is_eof=cur_eof,
                        )
                    )
                cur_old = None
                cur_new = None
                cur_context = []
                cur_hdr = None
                cur_eof = False

            while i < len(lines):
                ln = lines[i]
                if ln == "*** End of File":
                    cur_eof = True
                    i += 1
                    break
                if ln.startswith("*** "):
                    break
                if ln == "@@" or ln.startswith("@@ "):
                    _flush_hunk()
                    cur_old = []
                    cur_new = []
                    hdr = ln[2:].strip()
                    cur_hdr = hdr or None
                elif ln.startswith(" ") or ln.startswith("-") or ln.startswith("+"):
                    if cur_old is None or cur_new is None:
                        cur_old = []
                        cur_new = []
                    tag = ln[0]
                    body = ln[1:]
                    if tag == " ":
                        cur_context.append((len(cur_old), len(cur_new)))
                        cur_old.append(body)
                        cur_new.append(body)
                    elif tag == "-":
                        cur_old.append(body)
                    else:
                        cur_new.append(body)
                elif ln == "":
                    if i + 1 < len(lines) and (
                        lines[i + 1].startswith("*** ") or lines[i + 1].startswith("@@")
                    ):
                        i += 1
                        continue
                    if cur_old is not None and cur_new is not None:
                        cur_context.append((len(cur_old), len(cur_new)))
                        cur_old.append("")
                        cur_new.append("")
                else:
                    raise WorkerOpError(
                        "patch_parse_error",
                        f"Unexpected line in Update File hunk: {ln!r}",
                    )
                i += 1
            _flush_hunk()
            if not hunks and src == dst:
                raise WorkerOpError(
                    "patch_parse_error",
                    f"Update File {src!r} contains no hunks and no Move to target",
                )
            ops.append(_PatchFileOp(kind="update", src_path=src, dst_path=dst, hunks=hunks))
            continue

        if not line.strip():
            i += 1
            continue
        raise WorkerOpError("patch_parse_error", f"Unexpected Freeform patch directive: {line!r}")

    if not found_end:
        raise WorkerOpError("patch_parse_error", "Missing '*** End Patch' terminator")
    if not ops:
        raise WorkerOpError("patch_parse_error", "Patch contains no file operations")
    return ops


def _parse_unified_diff_patch(patch_text: str) -> list[_PatchFileOp]:
    lines = patch_text.split("\n")
    ops: list[_PatchFileOp] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        rename_from: str | None = None
        rename_to: str | None = None
        if line.startswith("diff --git "):
            i += 1
            while i < len(lines) and not lines[i].startswith("--- ") and not lines[i].startswith("diff --git "):
                if lines[i].startswith("rename from "):
                    rename_from = lines[i][len("rename from ") :].strip()
                elif lines[i].startswith("rename to "):
                    rename_to = lines[i][len("rename to ") :].strip()
                i += 1
            if rename_from and rename_to and (i >= len(lines) or not lines[i].startswith("--- ")):
                ops.append(_PatchFileOp(kind="update", src_path=rename_from, dst_path=rename_to))
                continue
            if i >= len(lines) or not lines[i].startswith("--- "):
                continue

        if lines[i].startswith("--- "):
            old_hdr = lines[i][4:].strip()
            if i + 1 >= len(lines) or not lines[i + 1].startswith("+++ "):
                raise WorkerOpError("patch_parse_error", "Unified diff '---' missing matching '+++'")
            new_hdr = lines[i + 1][4:].strip()
            i += 2

            is_add = old_hdr.split("\t", 1)[0].strip() == "/dev/null"
            is_delete = new_hdr.split("\t", 1)[0].strip() == "/dev/null"
            src_path = rename_from or ("" if is_add else _strip_diff_prefix(old_hdr))
            dst_path = rename_to or ("" if is_delete else _strip_diff_prefix(new_hdr))
            if is_add:
                src_path = dst_path
            if is_delete:
                dst_path = src_path

            hunks: list[_PatchHunk] = []
            while i < len(lines) and not lines[i].startswith("diff --git ") and not lines[i].startswith("--- "):
                m = _UNIFIED_HUNK_RE.match(lines[i])
                if not m:
                    if not lines[i].strip():
                        i += 1
                        continue
                    break
                old_start = int(m.group(1))
                old_count = int(m.group(2)) if m.group(2) is not None else 1
                new_count = int(m.group(4)) if m.group(4) is not None else 1
                i += 1
                h_old: list[str] = []
                h_new: list[str] = []
                h_endings: list[str | None] = []
                h_context: list[tuple[int, int]] = []
                has_crlf = False
                seen_old = 0
                seen_new = 0
                while i < len(lines) and (seen_old < old_count or seen_new < new_count):
                    ln = lines[i]
                    if i + 1 < len(lines) and lines[i + 1].removesuffix("\r") in _NO_NEWLINE_MARKERS:
                        body = ln[1:].removesuffix("\r") if lines[i + 1].endswith("\r") else ln[1:]
                        ending = ""
                        i += 1
                    else:
                        body = ln[1:].removesuffix("\r")
                        ending = "\r\n" if ln.endswith("\r") else "\n"
                    has_crlf |= ending == "\r\n"
                    if ln.startswith(" "):
                        h_context.append((seen_old, seen_new))
                        h_old.append(body)
                        h_new.append(body)
                        h_endings.append(ending)
                        seen_old += 1
                        seen_new += 1
                    elif ln.startswith("-"):
                        h_old.append(body)
                        seen_old += 1
                    elif ln.startswith("+"):
                        h_new.append(body)
                        h_endings.append(ending)
                        seen_new += 1
                    elif ln == "" and seen_old < old_count and seen_new < new_count:
                        h_context.append((seen_old, seen_new))
                        h_old.append("")
                        h_new.append("")
                        h_endings.append(ending)
                        seen_old += 1
                        seen_new += 1
                    else:
                        break
                    i += 1
                # LF-only patch text may have been normalized before submission.
                # An explicit CRLF on either side lets us distinguish an LF change.
                if not has_crlf:
                    h_endings = [None if ending == "\n" else ending for ending in h_endings]
                hunks.append(_PatchHunk(
                    old_lines=h_old, new_lines=h_new, context_lines=h_context, old_start=old_start,
                    new_endings=h_endings,
                ))

            if is_add:
                content = "".join(
                    line + (ending if ending is not None else "\n") for hk in hunks
                    for line, ending in zip(hk.new_lines, hk.new_endings, strict=True)
                )
                ops.append(_PatchFileOp(kind="add", src_path=dst_path, dst_path=dst_path, new_content=content))
            elif is_delete:
                ops.append(_PatchFileOp(kind="delete", src_path=src_path, dst_path=src_path, hunks=hunks))
            else:
                if not hunks and src_path == dst_path:
                    raise WorkerOpError("patch_parse_error", f"Unified diff for {src_path!r} has no hunks")
                for hk in hunks:
                    if not hk.old_lines and hk.old_start != 0:
                        raise WorkerOpError(
                            "patch_empty_context",
                            f"Refusing context-free blind hunk on {src_path!r}",
                        )
                ops.append(_PatchFileOp(kind="update", src_path=src_path, dst_path=dst_path, hunks=hunks))
            continue

        i += 1

    if not ops:
        raise WorkerOpError("patch_parse_error", "No valid patch operations recognized")
    return ops


def parse_patch_text(patch_text: str) -> tuple[str, list[_PatchFileOp]]:
    """Auto-detect and parse Codex Freeform or Unified Diff into unified IR."""
    if not isinstance(patch_text, str) or not patch_text.strip():
        raise WorkerOpError("patch_empty", "Patch text must be non-empty")
    if "*** Begin Patch" in patch_text:
        return ("codex_freeform", _parse_codex_freeform_patch(patch_text))
    return ("unified_diff", _parse_unified_diff_patch(patch_text))


def _find_hunk_index(
    file_lines: list[str],
    old_lines: list[str],
    *,
    hint_start: int | None = None,
    context_header: str | None = None,
    is_eof: bool = False,
) -> int:
    """Locate hunk position with exact match first, then rstrip fallback."""
    n = len(old_lines)
    total = len(file_lines)
    if n == 0:
        return total if is_eof else max(0, (hint_start - 1) if hint_start else 0)
    if n > total:
        return -1

    # Search anchor narrowing when context_header provided
    min_idx = 0
    if context_header:
        for idx, fline in enumerate(file_lines):
            if fline.strip() == context_header.strip():
                min_idx = idx
                break

    def _search(predicate: Any) -> int:
        if is_eof and predicate(file_lines[total - n : total], old_lines):
            return total - n
        if hint_start is not None:
            guess = max(min_idx, min(total - n, hint_start - 1))
            if predicate(file_lines[guess : guess + n], old_lines):
                return guess
            # Expand outward from hint_start
            for delta in range(1, total + 1):
                lo = guess - delta
                hi = guess + delta
                if lo >= min_idx and predicate(file_lines[lo : lo + n], old_lines):
                    return lo
                if hi <= total - n and predicate(file_lines[hi : hi + n], old_lines):
                    return hi
            return -1
        matches = [
            idx
            for idx in range(min_idx, total - n + 1)
            if predicate(file_lines[idx : idx + n], old_lines)
        ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            return matches[0]
        return -1

    idx = _search(lambda a, b: a == b)
    if idx >= 0:
        return idx
    # Fallback: trailing whitespace tolerant match
    return _search(lambda a, b: [x.rstrip() for x in a] == [y.rstrip() for y in b])


def _apply_hunks_to_bytes(
    path: str, raw: bytes, hunks: Sequence[_PatchHunk], *, require_context: bool = False,
) -> bytes:
    encoding = "utf-8-sig" if raw.startswith(codecs.BOM_UTF8) else "utf-8"
    split_lines = raw.decode(encoding, errors="surrogateescape").split("\n")
    tail = split_lines.pop()
    endings = ["\r\n" if line.endswith("\r") else "\n" for line in split_lines]
    default_ending = "\r\n" if "\r\n" in endings else "\n"
    file_lines = [line.removesuffix("\r") for line in split_lines]
    if tail:
        file_lines.append(tail)
        endings.append("")

    whole_short_file = len(hunks) == 1 and len(file_lines) <= 1
    if require_context:
        for h_idx, hk in enumerate(hunks):
            if not hk.context_lines and not (whole_short_file and len(hk.old_lines) == len(file_lines)):
                raise WorkerOpError(
                    "patch_empty_context",
                    f"Unified diff hunk #{h_idx} on {path!r} requires an unchanged context line",
                    details={"path": path, "hunk_index": h_idx},
                )
    line_delta = 0
    for h_idx, hk in enumerate(hunks):
        hint = (hk.old_start + line_delta) if hk.old_start is not None else None
        pos = _find_hunk_index(
            file_lines,
            hk.old_lines,
            hint_start=hint,
            context_header=hk.context_header,
            is_eof=hk.is_eof,
        )
        if pos < 0:
            raise WorkerOpError(
                "patch_hunk_mismatch",
                f"Hunk #{h_idx} failed to match in {path!r}",
                details={"path": path, "hunk_index": h_idx},
            )
        old_len, new_len = len(hk.old_lines), len(hk.new_lines)
        replacement = list(hk.new_lines)
        replacement_endings: list[str] = []
        old_start = new_start = 0
        for old_end, new_end in (*hk.context_lines, (old_len, new_len)):
            for offset in range(new_end - new_start):
                ending = hk.new_endings[new_start + offset] if hk.new_endings else None
                if ending is not None:
                    replacement_endings.append(ending)
                    continue
                # Replacement lines inherit the endings of the removed lines.
                # Insertions inherit the nearest preceding ending, when available.
                source = max(0, pos + min(old_start + offset, old_end - 1))
                ending = endings[source] if source < len(endings) else ""
                replacement_endings.append(ending or default_ending)
            if old_end < old_len:
                replacement[new_end] = file_lines[pos + old_end]
                replacement_endings.append(endings[pos + old_end])
            old_start, new_start = old_end + 1, new_end + 1
        file_lines[pos : pos + old_len] = replacement
        endings[pos : pos + old_len] = replacement_endings
        line_delta += new_len - old_len

    # Inserting after an unterminated line makes a separator necessary.
    for idx in range(len(endings) - 1):
        endings[idx] = endings[idx] or default_ending
    out = "".join(line + ending for line, ending in zip(file_lines, endings, strict=True))
    return out.encode(encoding, errors="surrogateescape")


@dataclass
class _BeforeSnapshot:
    existed: bool
    raw_bytes: bytes = b""
    mode: int = 0o644


@dataclass
class _VirtualFile:
    existed: bool
    deleted: bool
    content_bytes: bytes
    mode: int
    action: str  # "add" | "update" | "delete"
    moved_from: str | None = None


def _op_apply_patch(
    params: dict[str, Any],
    token: InflightToken,
    lock_mgr: BucketLockManager,
) -> tuple[dict[str, Any], bytes]:
    if token.cancel_event.is_set():
        raise WorkerOpError(
            "cancelled",
            "apply_patch cancelled before lock acquisition",
            submission_state="not_sent",
            details={"cancelled": True, "op": "apply_patch", "stage": "pre_lock"},
        )
    patch_text = str(params.get("patch", ""))
    root = params.get("root")
    cwd = params.get("cwd") or root or "/"

    patch_format, raw_ops = parse_patch_text(patch_text)

    def _resolve_op_path(p: str) -> str:
        pm = _pmod(str(cwd))
        full = p if (posixpath.isabs(p) or (_is_win_native_path(p) and os.path.isabs(p))) else pm.join(str(cwd), p)
        return _resolve_checked_path(full, root, follow_final_symlink=False)

    resolved_ops: list[_PatchFileOp] = []
    all_paths: list[str] = []
    for op in raw_ops:
        s_abs = _resolve_op_path(op.src_path)
        d_abs = _resolve_op_path(op.dst_path)
        resolved_ops.append(
            _PatchFileOp(
                kind=op.kind,
                src_path=s_abs,
                dst_path=d_abs,
                hunks=op.hunks,
                new_content=op.new_content,
            )
        )
        all_paths.append(s_abs)
        if d_abs != s_abs:
            all_paths.append(d_abs)

    # Acquire 64-bucket locks strictly in ascending bucket order across ALL touched paths
    with lock_mgr.lock_paths(all_paths, cancel_event=token.cancel_event) as acquired_buckets:
        before_state: dict[str, _BeforeSnapshot] = {}
        virtual: dict[str, _VirtualFile] = {}
        snapshot_bytes_used = 0

        def _capture_before(path: str) -> _BeforeSnapshot:
            nonlocal snapshot_bytes_used
            if path in before_state:
                return before_state[path]
            try:
                lst = os.lstat(path)
            except FileNotFoundError:
                snap = _BeforeSnapshot(existed=False)
                before_state[path] = snap
                return snap
            except TimeoutError:
                raise
            except OSError as exc:
                raise WorkerOpError("stat_error", f"Cannot lstat {path}: {exc}") from exc

            if stat.S_ISLNK(lst.st_mode):
                raise WorkerOpError(
                    "refuse_overwrite_symlink",
                    f"Refusing to patch symlink: {path!r}",
                    details={"path": path},
                )
            if not stat.S_ISREG(lst.st_mode):
                raise WorkerOpError("not_a_regular_file", f"Target is not a regular file: {path!r}")
            if snapshot_bytes_used + lst.st_size > MAX_PATCH_SNAPSHOT_BYTES:
                raise WorkerOpError(
                    "patch_budget_exceeded",
                    f"Patch snapshot exceeds {MAX_PATCH_SNAPSHOT_BYTES} bytes budget",
                    details={"budget_bytes": MAX_PATCH_SNAPSHOT_BYTES},
                )
            with open(path, "rb") as fh:
                raw = fh.read()
            snapshot_bytes_used += len(raw)
            snap = _BeforeSnapshot(existed=True, raw_bytes=raw, mode=stat.S_IMODE(lst.st_mode))
            before_state[path] = snap
            return snap

        # Phase 1: Pure in-memory virtual{} transactional staging (0 disk mutations)
        for op in resolved_ops:
            if token.cancel_event.is_set():
                raise WorkerOpError(
                    "cancelled",
                    "Patch staging cancelled before commit phase",
                    submission_state="not_sent",
                    details={
                        "cancelled": True,
                        "op": "apply_patch",
                        "stage": "staging",
                        "buckets": list(acquired_buckets),
                    },
                )
            if op.kind == "add":
                snap = _capture_before(op.dst_path)
                cur = virtual.get(op.dst_path)
                already_present = (cur is not None and not cur.deleted) or (cur is None and snap.existed)
                if already_present:
                    raise WorkerOpError(
                        "patch_add_target_exists",
                        f"Add File target already exists: {op.dst_path!r}",
                        details={"path": op.dst_path},
                    )
                new_bytes = (op.new_content or "").encode("utf-8")
                if snapshot_bytes_used + len(new_bytes) > MAX_PATCH_SNAPSHOT_BYTES:
                    raise WorkerOpError("patch_budget_exceeded", "Patch content exceeds 32 MiB budget")
                snapshot_bytes_used += len(new_bytes)
                virtual[op.dst_path] = _VirtualFile(
                    existed=snap.existed,
                    deleted=False,
                    content_bytes=new_bytes,
                    mode=0o644,
                    action="add",
                )
            elif op.kind == "delete":
                snap = _capture_before(op.src_path)
                cur = virtual.get(op.src_path)
                present = (cur is not None and not cur.deleted) or (cur is None and snap.existed)
                if not present:
                    raise WorkerOpError(
                        "patch_delete_missing",
                        f"Delete File target does not exist: {op.src_path!r}",
                        details={"path": op.src_path},
                    )
                if op.hunks:
                    existing_bytes = cur.content_bytes if cur is not None else snap.raw_bytes
                    _apply_hunks_to_bytes(op.src_path, existing_bytes, op.hunks)
                virtual[op.src_path] = _VirtualFile(
                    existed=snap.existed,
                    deleted=True,
                    content_bytes=b"",
                    mode=snap.mode,
                    action="delete",
                )
            else:  # update (with optional Move to)
                src_snap = _capture_before(op.src_path)
                src_cur = virtual.get(op.src_path)
                if src_cur is not None:
                    if src_cur.deleted:
                        raise WorkerOpError(
                            "patch_update_missing",
                            f"Update File target already deleted: {op.src_path!r}",
                        )
                    src_bytes = src_cur.content_bytes
                    src_mode = src_cur.mode
                else:
                    if not src_snap.existed:
                        raise WorkerOpError(
                            "patch_update_missing",
                            f"Update File target does not exist: {op.src_path!r}",
                            details={"path": op.src_path},
                        )
                    src_bytes = src_snap.raw_bytes
                    src_mode = src_snap.mode

                if op.hunks:
                    updated_bytes = _apply_hunks_to_bytes(
                        op.src_path, src_bytes, op.hunks, require_context=patch_format == "unified_diff",
                    )
                else:
                    updated_bytes = src_bytes
                if op.dst_path != op.src_path:
                    dst_snap = _capture_before(op.dst_path)
                    dst_cur = virtual.get(op.dst_path)
                    dst_present = (dst_cur is not None and not dst_cur.deleted) or (
                        dst_cur is None and dst_snap.existed
                    )
                    if dst_present:
                        raise WorkerOpError(
                            "patch_move_target_exists",
                            f"Move destination already exists: {op.dst_path!r}",
                            details={"src_path": op.src_path, "dst_path": op.dst_path},
                        )
                    virtual[op.src_path] = _VirtualFile(
                        existed=src_snap.existed,
                        deleted=True,
                        content_bytes=b"",
                        mode=src_mode,
                        action="delete",
                    )
                    virtual[op.dst_path] = _VirtualFile(
                        existed=dst_snap.existed,
                        deleted=False,
                        content_bytes=updated_bytes,
                        mode=src_mode,  # Explicitly preserve st_mode on Move to
                        action="move",
                        moved_from=op.src_path,
                    )
                else:
                    virtual[op.dst_path] = _VirtualFile(
                        existed=src_snap.existed,
                        deleted=False,
                        content_bytes=updated_bytes,
                        mode=src_mode,
                        action="update",
                    )

        # Re-check cancellation immediately before the first filesystem mutation (Phase 2 commit).
        if token.cancel_event.is_set():
            raise WorkerOpError(
                "cancelled",
                "Patch application cancelled before commit phase",
                submission_state="not_sent",
                details={
                    "cancelled": True,
                    "op": "apply_patch",
                    "stage": "pre_commit",
                    "buckets": list(acquired_buckets),
                },
            )

        # Phase 2: Atomic commit with full rollback on ANY OSError
        created_dirs: list[str] = []
        committed_paths: list[str] = []

        def _ensure_parent_dirs(path: str) -> None:
            pm = _pmod(path)
            parent = pm.dirname(path) or "/"
            missing: list[str] = []
            cur_p = parent
            while cur_p and cur_p != "/" and pm.dirname(cur_p) != cur_p and not os.path.exists(cur_p):
                missing.append(cur_p)
                cur_p = pm.dirname(cur_p)
            for d in reversed(missing):
                os.mkdir(d)
                created_dirs.append(d)

        def _rollback() -> list[str]:
            rb_errors: list[str] = []
            for p in reversed(committed_paths):
                snap = before_state.get(p)
                pm = _pmod(p)
                try:
                    if snap is None or not snap.existed:
                        if os.path.lexists(p):
                            os.unlink(p)
                    else:
                        os.makedirs(pm.dirname(p) or "/", exist_ok=True)
                        _atomic_write_bytes(p, snap.raw_bytes, mode=snap.mode)
                except TimeoutError:
                    raise
                except OSError as rb_exc:
                    rb_errors.append(f"{p}: {rb_exc}")
            for d in reversed(created_dirs):
                with contextlib.suppress(OSError):
                    os.rmdir(d)
            return rb_errors

        files_changed: list[dict[str, Any]] = []
        try:
            # Write/replace additions & updates first, then perform deletions
            writes = [(p, vf) for p, vf in virtual.items() if not vf.deleted]
            deletes = [(p, vf) for p, vf in virtual.items() if vf.deleted]

            for path, vf in writes:
                _ensure_parent_dirs(path)
                st = _atomic_write_bytes(path, vf.content_bytes, mode=vf.mode)
                committed_paths.append(path)
                sha_hex = (
                    hashlib.sha256(vf.content_bytes).hexdigest()
                    if len(vf.content_bytes) <= TIER_BYTES_THRESHOLD
                    else None
                )
                entry: dict[str, Any] = {
                    "path": path,
                    "action": vf.action,
                    "size": st.st_size,
                    "ino": st.st_ino,
                    "mtime_ns": st.st_mtime_ns,
                    "mode": stat.S_IMODE(st.st_mode),
                    "sha256": sha_hex,
                }
                if vf.moved_from:
                    entry["src_path"] = vf.moved_from
                files_changed.append(entry)

            for path, _vf in deletes:
                if os.path.lexists(path):
                    os.unlink(path)
                    _fsync_dir(posixpath.dirname(path) or "/")
                    committed_paths.append(path)
                files_changed.append({"path": path, "action": "delete"})
        except TimeoutError as exc:
            if committed_paths:
                raise WorkerOpError(
                    "worker_timeout",
                    f"Patch commit timed out after mutating {len(committed_paths)} path(s): {exc}",
                    submission_state="uncertain",
                    details={
                        "committed_paths": list(committed_paths),
                        "buckets": list(acquired_buckets),
                    },
                ) from exc
            raise
        except OSError as exc:
            rb_errors = _rollback()
            raise WorkerOpError(
                "patch_commit_failed_rolled_back",
                f"Patch commit failed ({exc}); rolled back {len(committed_paths)} paths",
                submission_state="not_sent" if not rb_errors else "uncertain",
                details={
                    "rolled_back": not rb_errors,
                    "rollback_errors": rb_errors,
                    "buckets": list(acquired_buckets),
                },
            ) from exc

        return (
            {
                "format": patch_format,
                "files_changed": files_changed,
                "buckets": list(acquired_buckets),
            },
            b"",
        )


# ---------------------------------------------------------------------------
# Op 5: `ls` (Streaming os.scandir + lstat, bounded heap/limit, <30ms)
# ---------------------------------------------------------------------------
def _op_ls(params: dict[str, Any], token: InflightToken) -> tuple[dict[str, Any], bytes]:
    norm_path = _resolve_checked_path(str(params["path"]), params.get("root"), follow_final_symlink=True)
    show_all = bool(params.get("all", False))
    max_depth = max(1, int(params.get("max_depth", 1)))
    limit = max(1, int(params.get("limit", 200)))
    ignore_globs = [str(g) for g in (params.get("ignore_globs") or ())]


    entries: list[dict[str, Any]] = []
    truncated = False

    def _walk_dir(dir_path: str, rel_prefix: str, depth: int) -> None:
        nonlocal truncated
        if token.cancel_event.is_set() or truncated:
            return
        try:
            with os.scandir(dir_path) as it:
                children = sorted(it, key=lambda e: e.name)
        except TimeoutError:
            raise
        except OSError as exc:
            code = "not_a_directory" if isinstance(exc, NotADirectoryError) and depth == 1 else "ls_failed"
            raise WorkerOpError(code, f"Cannot list {dir_path}: {exc}", details={"path": dir_path}) from exc

        for de in children:
            if token.cancel_event.is_set():
                return
            name = de.name
            if not show_all and name.startswith("."):
                continue
            rel = f"{rel_prefix}/{name}" if rel_prefix else name
            if any(fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(rel, pat) for pat in ignore_globs):
                continue
            try:
                lst = de.stat(follow_symlinks=False)
            except TimeoutError:
                raise
            except OSError as exc:
                raise WorkerOpError(
                    "ls_failed", f"Cannot stat {de.path}: {exc}", details={"path": de.path},
                ) from exc
            is_link = stat.S_ISLNK(lst.st_mode)
            is_dir = stat.S_ISDIR(lst.st_mode)
            kind = "symlink" if is_link else ("dir" if is_dir else "file")
            if len(entries) >= limit:
                truncated = True
                return
            item: dict[str, Any] = {
                "name": name,
                "rel_path": rel,
                "type": kind,
                "size": lst.st_size,
                "mtime_ns": lst.st_mtime_ns,
                "mode": stat.S_IMODE(lst.st_mode),
                "is_symlink": is_link,
            }
            if is_link:
                try:
                    item["symlink_target"] = os.readlink(de.path)
                except TimeoutError:
                    raise
                except OSError as exc:
                    raise WorkerOpError(
                        "ls_failed", f"Cannot read link {de.path}: {exc}", details={"path": de.path},
                    ) from exc
            entries.append(item)
            # Never recurse into symlinks
            if is_dir and not is_link and depth < max_depth:
                _walk_dir(de.path, rel, depth + 1)

    _walk_dir(norm_path, "", 1)
    return (
        {
            "path": norm_path,
            "entries": entries,
            "count": len(entries),
            "truncated": truncated,
        },
        b"",
    )


# ---------------------------------------------------------------------------
# Real-time directory-scoped .gitignore + sensitive filter for glob
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _GitignoreRule:
    base_rel: str  # "" for search root, or "sub/dir"
    pattern: str
    negated: bool
    dir_only: bool
    anchored: bool


def _load_gitignore_rules(dir_path: str, base_rel: str) -> list[_GitignoreRule]:
    gi_path = posixpath.join(dir_path, ".gitignore")
    rules: list[_GitignoreRule] = []
    try:
        with open(gi_path, encoding="utf-8") as fh:
            for raw in fh:
                line = raw.rstrip("\r\n")
                if not line or line.lstrip().startswith("#"):
                    continue
                negated = line.startswith("!")
                if negated:
                    line = line[1:]
                dir_only = line.endswith("/")
                if dir_only:
                    line = line[:-1]
                anchored = line.startswith("/")
                if anchored:
                    line = line[1:]
                if not line:
                    continue
                rules.append(
                    _GitignoreRule(
                        base_rel=base_rel,
                        pattern=line,
                        negated=negated,
                        dir_only=dir_only,
                        anchored=anchored,
                    )
                )
    except TimeoutError:
        raise
    except (OSError, UnicodeError) as exc:
        if isinstance(exc, FileNotFoundError) and not os.path.islink(gi_path):
            return []
        raise WorkerOpError(
            "gitignore_read_failed", f"Cannot read {gi_path}: {exc}", details={"path": gi_path},
        ) from exc
    return rules


def _match_gitignore_rule(rule: _GitignoreRule, rel_path: str, is_dir: bool) -> bool:
    if rule.dir_only and not is_dir:
        return False
    if rule.base_rel:
        prefix = rule.base_rel + "/"
        if not rel_path.startswith(prefix):
            return False
        sub_rel = rel_path[len(prefix) :]
    else:
        sub_rel = rel_path
    pat = rule.pattern
    if rule.anchored or "/" in pat:
        return fnmatch.fnmatch(sub_rel, pat)
    base = posixpath.basename(sub_rel)
    return fnmatch.fnmatch(base, pat) or fnmatch.fnmatch(sub_rel, pat)


def _is_gitignored(rule_stack: list[list[_GitignoreRule]], rel_path: str, is_dir: bool) -> bool:
    ignored = False
    for frame in rule_stack:
        for rule in frame:
            if _match_gitignore_rule(rule, rel_path, is_dir):
                ignored = not rule.negated
    return ignored


def _is_sensitive_rel_path(path: str) -> bool:
    norm = path.lstrip("/")
    name = posixpath.basename(norm)
    parts = norm.split("/")
    return any(
        pat[:-3] in parts if pat.endswith("/**") else
        fnmatch.fnmatchcase(name, pat) or fnmatch.fnmatchcase(norm, pat)
        for pat in DEFAULT_SENSITIVE_PATTERNS
    )


def _glob_pattern_matches(rel_path: str, pattern: str) -> bool:
    """Match POSIX relative path against glob pattern supporting `**` segments."""
    pat = pattern.lstrip("/")
    if "**" not in pat:
        if "/" in pat:
            return fnmatch.fnmatch(rel_path, pat)
        return fnmatch.fnmatch(posixpath.basename(rel_path), pat) or fnmatch.fnmatch(rel_path, pat)

    # Convert ** glob cleanly to regex
    regex_parts: list[str] = ["^"]
    i = 0
    n = len(pat)
    while i < n:
        if pat[i : i + 3] == "**/":
            regex_parts.append("(?:.*/)?")
            i += 3
        elif pat[i : i + 2] == "**":
            regex_parts.append(".*")
            i += 2
        elif pat[i] == "*":
            regex_parts.append("[^/]*")
            i += 1
        elif pat[i] == "?":
            regex_parts.append("[^/]")
            i += 1
        else:
            regex_parts.append(re.escape(pat[i]))
            i += 1
    regex_parts.append("$")
    return re.match("".join(regex_parts), rel_path) is not None


def _iter_filtered_tree(
    search_root: str,
    *,
    root_boundary: str | None,
    respect_gitignore: bool,
    hidden: bool,
    include_sensitive: bool,
    excludes: Sequence[str],
    max_depth: int | None,
    token: InflightToken,
    coverage_errors: list[dict[str, str]] | collections.deque[dict[str, str]],
    follow_symlinks: bool = True,
) -> Iterator[tuple[str, str, bool, os.stat_result]]:
    """Yield (abs_path, rel_path, is_dir, stat) with real-time .gitignore pruning & root checks."""
    effective_root = root_boundary if root_boundary else search_root
    root_real = os.path.realpath(effective_root)
    try:
        root_st = os.stat(search_root)
    except TimeoutError:
        raise
    except OSError as exc:
        raise WorkerOpError(
            "glob_root_unavailable", f"Cannot stat search root {search_root}: {exc}",
            details={"path": search_root},
        ) from exc
    if not stat.S_ISDIR(root_st.st_mode):
        raise WorkerOpError("not_a_directory", f"Glob root is not a directory: {search_root!r}")
    visited_dirs = {(root_st.st_dev, root_st.st_ino)}

    rule_stack: list[list[_GitignoreRule]] = []

    def _walk(cur_dir: str, rel_dir: str, depth: int) -> Iterator[tuple[str, str, bool, os.stat_result]]:
        if token.cancel_event.is_set():
            return
        pushed = False
        if respect_gitignore:
            rules = _load_gitignore_rules(cur_dir, rel_dir)
            if rules:
                rule_stack.append(rules)
                pushed = True
        try:
            try:
                with os.scandir(cur_dir) as items:
                    for de in items:
                        if token.cancel_event.is_set():
                            return
                        name = de.name
                        if name == ".git":
                            continue
                        if not hidden and name.startswith("."):
                            continue
                        rel = f"{rel_dir}/{name}" if rel_dir else name
                        if not include_sensitive and _is_sensitive_rel_path(rel):
                            continue
                        if any(fnmatch.fnmatch(name, ex) or fnmatch.fnmatch(rel, ex) for ex in excludes):
                            continue

                        try:
                            lst = de.stat(follow_symlinks=False)
                        except TimeoutError:
                            raise
                        except OSError as exc:
                            coverage_errors.append({"path": de.path, "operation": "lstat", "error": str(exc)})
                            continue

                        is_link = stat.S_ISLNK(lst.st_mode)
                        if is_link:
                            if not follow_symlinks:
                                continue
                            try:
                                real_target = os.path.realpath(de.path)
                                if not _is_within_root(real_target, root_real):
                                    # External targets are outside the requested coverage.
                                    continue
                                eff_st = os.stat(de.path)
                            except TimeoutError:
                                raise
                            except OSError as exc:
                                coverage_errors.append({"path": de.path, "operation": "stat_target", "error": str(exc)})
                                continue
                        else:
                            eff_st = lst

                        is_dir = stat.S_ISDIR(eff_st.st_mode)
                        if respect_gitignore and _is_gitignored(rule_stack, rel, is_dir):
                            # Real-time prune: do NOT descend into ignored directories!
                            continue

                        yield (de.path, rel, is_dir, eff_st)

                        if is_dir and (max_depth is None or depth < max_depth):
                            dir_id = (eff_st.st_dev, eff_st.st_ino)
                            if dir_id not in visited_dirs:
                                visited_dirs.add(dir_id)
                                yield from _walk(de.path, rel, depth + 1)
                                visited_dirs.discard(dir_id)
            except TimeoutError:
                raise
            except OSError as exc:
                if depth == 1:
                    raise WorkerOpError(
                        "glob_root_unavailable", f"Cannot list search root {cur_dir}: {exc}",
                        details={"path": cur_dir},
                    ) from exc
                coverage_errors.append({"path": cur_dir, "operation": "scandir", "error": str(exc)})
        finally:
            if pushed:
                rule_stack.pop()

    yield from _walk(search_root, "", 1)


# ---------------------------------------------------------------------------
# Op 6: `glob` (Real-time .gitignore pruning + bounded O(limit+offset) heap)
# ---------------------------------------------------------------------------
class _RevStr:
    __slots__ = ("val",)

    def __init__(self, val: str) -> None:
        self.val = val

    def __lt__(self, other: _RevStr) -> bool:
        return self.val > other.val

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _RevStr) and self.val == other.val


def _op_glob(params: dict[str, Any], token: InflightToken) -> tuple[dict[str, Any], bytes]:
    search_root = _resolve_checked_path(str(params["path"]), params.get("root"), follow_final_symlink=True)
    pattern = str(params["pattern"])
    limit = max(1, int(params.get("limit", 100)))
    offset = max(0, int(params.get("offset", 0)))
    respect_gitignore = bool(params.get("respect_gitignore", True))
    excludes = [str(x) for x in (params.get("excludes") or ())]
    extensions = tuple("." + str(ext).lstrip(".") for ext in params.get("extensions") or ())
    max_depth_raw = params.get("max_depth")
    max_depth = int(max_depth_raw) if max_depth_raw is not None else None
    entry_type = str(params.get("entry_type", "any"))
    hidden = bool(params.get("hidden", False))
    include_sensitive = bool(params.get("include_sensitive", False))

    cap = offset + limit
    # Max-heap of smallest `cap` lexicographical rel_paths => O(offset + limit) memory
    heap: list[tuple[_RevStr, dict[str, Any]]] = []
    total_matched = 0
    coverage_errors: list[dict[str, str]] = []

    for abs_p, rel, is_dir, st in _iter_filtered_tree(
        search_root,
        root_boundary=params.get("root"),
        respect_gitignore=respect_gitignore,
        hidden=hidden,
        include_sensitive=include_sensitive,
        excludes=excludes,
        max_depth=max_depth,
        token=token,
        coverage_errors=coverage_errors,
    ):
        if entry_type == "file" and is_dir:
            continue
        if entry_type == "dir" and not is_dir:
            continue
        if not _glob_pattern_matches(rel, pattern):
            continue
        if extensions and not rel.endswith(extensions):
            continue
        total_matched += 1
        rec = {
            "path": abs_p,
            "rel_path": rel,
            "type": "dir" if is_dir else "file",
            "size": st.st_size,
            "mtime_ns": st.st_mtime_ns,
        }
        key = _RevStr(rel)
        if len(heap) < cap:
            heapq.heappush(heap, (key, rec))
        elif rel < heap[0][0].val:
            heapq.heapreplace(heap, (key, rec))

    ordered = [item[1] for item in sorted(heap, key=lambda x: x[0].val)]
    page = ordered[offset : offset + limit]
    truncated = total_matched > (offset + len(page))
    return (
        {
            "path": search_root,
            "pattern": pattern,
            "matches": page,
            "total_matched": total_matched,
            "incomplete": bool(coverage_errors),
            "coverage_errors": coverage_errors,
            "truncated": truncated,
            "offset": offset,
            "limit": limit,
        },
        b"",
    )


# ---------------------------------------------------------------------------
# Op 7: `grep` (ripgrep JSON, bounded result pages)
# ---------------------------------------------------------------------------
def _grep_path_matches(rel: str, includes: Sequence[str], excludes: Sequence[str]) -> bool:
    return (not includes or any(_glob_pattern_matches(rel, pat) for pat in includes)) and not any(
        _glob_pattern_matches(rel, pat) for pat in excludes
    )


def _grep_with_rg(
    rg_bin: str,
    search_root: str,
    *,
    pattern: str,
    file_glob: str | None,
    output_mode: str,
    case_insensitive: bool,
    fixed_strings: bool,
    ctx_before: int,
    ctx_after: int,
    hidden: bool,
    include_sensitive: bool,
    limit: int,
    offset: int,
    token: InflightToken,
    includes: Sequence[str] = (),
    excludes: Sequence[str] = (),
    respect_gitignore: bool = True,
    sort_by_mtime: bool = False,
) -> dict[str, Any]:
    argv = [rg_bin, "--no-config", "--json", "--color", "never"]
    if sort_by_mtime:
        argv.extend(["--sortr", "modified"])
    if case_insensitive:
        argv.append("-i")
    if fixed_strings:
        argv.append("-F")
    if hidden:
        argv.append("--hidden")
    argv.append("--no-require-git" if respect_gitignore else "--no-ignore")
    if ctx_before > 0:
        argv.extend(["-B", str(ctx_before)])
    if ctx_after > 0:
        argv.extend(["-A", str(ctx_after)])
    if not include_sensitive:
        for pat in DEFAULT_SENSITIVE_PATTERNS:
            argv.extend(["--glob", f"!{pat}"])
    argv.extend(["--", pattern, search_root])

    try:
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
    except TimeoutError:
        raise
    except OSError as exc:
        raise WorkerOpError("grep_dependency_unavailable", f"Cannot start ripgrep: {exc}") from exc
    pgid = proc.pid
    if not token.register_pgid(pgid):
        _kill_pgid_now(pgid)
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()
        proc.wait()
        raise WorkerOpError("cancelled", "grep cancelled before execution", submission_state="not_sent")

    stderr_buf = bytearray()
    stderr_truncated = False
    stderr_error: OSError | ValueError | None = None

    def _drain_stderr() -> None:
        nonlocal stderr_truncated, stderr_error
        err_stream = proc.stderr
        if err_stream is None:
            return
        try:
            while True:
                chunk = err_stream.read(4096)
                if not chunk:
                    break
                rem = MAX_RG_STDERR_BYTES - len(stderr_buf)
                if rem > 0:
                    stderr_buf.extend(chunk[:rem])
                    if len(chunk) > rem:
                        stderr_truncated = True
                else:
                    stderr_truncated = True
        except TimeoutError as exc:
            stderr_error = exc
        except (OSError, ValueError) as exc:
            stderr_error = exc

    stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
    stderr_thread.start()

    cap = offset + limit
    matches: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    before: collections.deque[dict[str, Any]] = collections.deque(maxlen=max(0, ctx_before))
    pending: collections.deque[dict[str, Any]] = collections.deque()
    total_lines = 0
    stopped_for_cancel = False
    wait_timed_out = False
    parse_warnings: list[str] = []

    try:
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            if token.cancel_event.is_set():
                stopped_for_cancel = True
                _kill_pgid_now(pgid)
                break
            try:
                ev = json.loads(raw_line)
                ev_type = ev["type"]
                if ev_type in ("begin", "end"):
                    before.clear()
                    pending.clear()
                    continue
                if ev_type not in ("match", "context"):
                    continue
                data = ev["data"]
                raw_path = data["path"]
                fpath = raw_path["text"] if "text" in raw_path else os.fsdecode(base64.b64decode(raw_path["bytes"]))
                lno = data["line_number"]
                raw_text = data["lines"]
                line = raw_text["text"] if "text" in raw_text else base64.b64decode(raw_text["bytes"]).decode("utf-8", "replace")
                line = line.rstrip("\r\n")
            except (KeyError, TypeError, ValueError) as exc:
                if len(parse_warnings) < 16:
                    parse_warnings.append(f"rg_invalid_event:{exc}")
                continue
            rel = posixpath.basename(fpath) if fpath == search_root else posixpath.relpath(fpath, search_root)
            if (
                (file_glob and not _glob_pattern_matches(rel, file_glob))
                or (not include_sensitive and _is_sensitive_rel_path(rel))
                or not _grep_path_matches(rel, includes, excludes)
            ):
                continue
            if ev_type == "match":
                total_lines += 1
                if output_mode in ("files", "count"):
                    counts[rel] = counts.get(rel, 0) + 1
            if output_mode != "content":
                continue
            line_rec = {"line_number": lno, "text": line}
            while pending and lno - pending[0]["line_number"] > ctx_after:
                pending.popleft()
            for rec in pending:
                rec["after"].append(line_rec)
            if ev_type == "match" and len(matches) < cap:
                rec = {"path": fpath, "rel_path": rel, **line_rec}
                if ctx_before > 0:
                    rec["before"] = [prev for prev in before if lno - prev["line_number"] <= ctx_before]
                if ctx_after > 0:
                    rec["after"] = []
                    pending.append(rec)
                matches.append(rec)
            before.append(line_rec)
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            wait_timed_out = True
            _kill_pgid_now(pgid)
            with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                proc.wait(timeout=2.0)
    finally:
        token.unregister_pgid(pgid)
        if proc.stdout is not None:
            proc.stdout.close()
        stderr_thread.join(timeout=2.0)
        if proc.stderr is not None:
            proc.stderr.close()

    if stopped_for_cancel or token.cancel_event.is_set():
        raise WorkerOpError(
            "cancelled",
            "grep cancelled during execution",
            submission_state="not_sent",
            details={"cancelled": True, "op": "grep"},
        )

    rc = proc.returncode
    stderr_text = bytes(stderr_buf).decode("utf-8", errors="replace").strip()

    if wait_timed_out:
        raise WorkerOpError(
            "grep_rg_timeout",
            f"rg did not exit cleanly within grace window: {stderr_text or 'timeout'}",
            submission_state="not_sent",
            details={
                "rg_exit_code": rc,
                "stderr": stderr_text,
                "stderr_truncated": stderr_truncated,
                "incomplete": True,
            },
        )

    if rc == 2 and "regex parse error" in stderr_text.lower():
        raise WorkerOpError(
            "invalid_regex", f"Invalid grep regex: {stderr_text}",
            details={"rg_exit_code": rc, "stderr": stderr_text, "incomplete": True},
        )
    if stderr_error is not None or stderr_thread.is_alive():
        parse_warnings.append(f"rg_stderr_unavailable:{stderr_error}")
    incomplete = rc == 2 or bool(stderr_text or parse_warnings or stderr_truncated)
    if rc not in (0, 1, 2):
        raise WorkerOpError(
            "grep_rg_failed",
            f"rg terminated unexpectedly (exit_code={rc}): {stderr_text or 'no stderr'}",
            submission_state="not_sent",
            details={
                "rg_exit_code": rc,
                "stderr": stderr_text,
                "stderr_truncated": stderr_truncated,
                "incomplete": True,
            },
        )

    def _attach_rg_meta(payload: dict[str, Any]) -> dict[str, Any]:
        payload["incomplete"] = incomplete
        payload["rg_exit_code"] = rc
        if incomplete or stderr_text:
            payload["stderr"] = stderr_text
            payload["stderr_truncated"] = stderr_truncated
        if parse_warnings:
            payload["warnings"] = parse_warnings
        return payload

    if output_mode == "files":
        page = list(counts)[offset : offset + limit]
        return _attach_rg_meta(
            {
                "engine": "rg",
                "output_mode": "files",
                "files": page,
                "total_matches": len(counts),
                "truncated": len(counts) > offset + len(page),
            }
        )
    if output_mode == "count":
        items = list(counts.items()) if sort_by_mtime else sorted(counts.items())
        page_items = items[offset : offset + limit]
        return _attach_rg_meta(
            {
                "engine": "rg",
                "output_mode": "count",
                "counts": [{"rel_path": k, "count": v} for k, v in page_items],
                "total_matches": total_lines,
                "truncated": len(items) > offset + len(page_items),
            }
        )
    page_m = matches[offset : offset + limit]
    return _attach_rg_meta(
        {
            "engine": "rg",
            "output_mode": "content",
            "matches": page_m,
            "total_matches": total_lines,
            "truncated": total_lines > offset + len(page_m),
        }
    )


# The regex process keeps backtracking bounded and lets cancellation interrupt re.search.
_GREP_REGEX_WORKER = """
import json, re, signal, sys

pattern, ignore_case = json.loads(sys.argv[1])
try:
    regex = re.compile(pattern, re.IGNORECASE if ignore_case else 0)
except (re.error, OverflowError, RecursionError) as exc:
    print(json.dumps(str(exc)), flush=True)
    sys.exit(2)

print("null", flush=True)
for batch in sys.stdin.buffer:
    signal.alarm(2)
    flags = "".join("1" if regex.search(line) else "0" for line in json.loads(batch))
    signal.alarm(0)
    print(flags, flush=True)
"""

_GREP_PY_MAX_LINE_BYTES = 64 * 1024
_GREP_PY_BATCH_LINES = 32


def _grep_python_file(
    fh: BinaryIO,
    proc: subprocess.Popen[bytes],
    token: InflightToken,
    *,
    path: str,
    rel: str,
    cap: int,
    ctx_before: int,
    ctx_after: int,
    capture_chars: int,
) -> tuple[int, list[dict[str, Any]]]:
    assert proc.stdin is not None and proc.stdout is not None
    before: collections.deque[dict[str, Any]] = collections.deque(maxlen=ctx_before)
    pending: collections.deque[dict[str, Any]] = collections.deque()
    records: list[dict[str, Any]] = []
    line_number = count = 0
    while not token.cancel_event.is_set():
        lines: list[str] = []
        for _ in range(_GREP_PY_BATCH_LINES):
            raw = fh.readline(_GREP_PY_MAX_LINE_BYTES + 1)
            if not raw:
                break
            if b"\x00" in raw:
                return 0, []
            if len(raw) > _GREP_PY_MAX_LINE_BYTES:
                raise WorkerOpError("grep_line_too_long", f"Line exceeds Python grep limit in {rel!r}")
            lines.append(raw.decode("utf-8", errors="replace").rstrip("\r\n"))
        if not lines:
            return count, records

        proc.stdin.write(json.dumps(lines).encode("ascii") + b"\n")
        proc.stdin.flush()
        flags = proc.stdout.readline(len(lines) + 1).rstrip(b"\n")
        if len(flags) != len(lines):
            if token.cancel_event.is_set():
                break
            raise WorkerOpError("grep_regex_budget_exceeded", f"Regex worker stopped while searching {rel!r}")
        for idx, text in enumerate(lines):
            line_number += 1
            matched = flags[idx] == ord("1")
            count += matched
            if not cap:
                continue
            line = {"line_number": line_number, "text": text[:capture_chars]}
            if len(text) > capture_chars:
                line["text_truncated"] = True
            while pending and line_number - pending[0]["line_number"] > ctx_after:
                pending.popleft()
            for record in pending:
                record["after"].append(line)
            if matched and len(records) < cap:
                record = {"path": path, "rel_path": rel, **line}
                if ctx_before:
                    record["before"] = list(before)
                if ctx_after:
                    record["after"] = []
                    pending.append(record)
                records.append(record)
            before.append(line)
    raise WorkerOpError("cancelled", "grep cancelled")


def _grep_with_python(
    search_root: str,
    *,
    pattern: str,
    file_glob: str | None,
    output_mode: str,
    case_insensitive: bool,
    fixed_strings: bool,
    ctx_before: int,
    ctx_after: int,
    hidden: bool,
    include_sensitive: bool,
    limit: int,
    offset: int,
    token: InflightToken,
    includes: Sequence[str],
    excludes: Sequence[str],
    respect_gitignore: bool,
    sort_by_mtime: bool,
    root_boundary: str | None,
    root_stat: os.stat_result,
) -> dict[str, Any]:
    ctx_before, ctx_after = max(0, ctx_before), max(0, ctx_after)
    cap = offset + limit
    line_slots = cap * (1 + ctx_before + ctx_after) if output_mode == "content" else cap
    if cap > 4096 or line_slots > 64 * 1024 or len(pattern) > 4096:
        raise WorkerOpError("grep_input_too_large", "Python grep page, context or regex exceeds its search budget")
    capture_chars = (2 * 1024 * 1024) // line_slots

    errors: collections.deque[dict[str, str]] = collections.deque(maxlen=16)
    real_root = _resolve_checked_path(search_root, root_boundary, return_resolved=True)
    if stat.S_ISDIR(root_stat.st_mode):
        paths = _iter_filtered_tree(
            real_root, root_boundary=real_root, respect_gitignore=respect_gitignore,
            hidden=hidden, include_sensitive=include_sensitive, excludes=(), max_depth=None,
            token=token, coverage_errors=errors, follow_symlinks=False,
        )
    else:
        paths = iter(((real_root, posixpath.basename(search_root), False, root_stat),))

    # Retain a bounded page, ordered by descending mtime when requested and by path otherwise.
    heap: list[tuple[int, _RevStr, int, Any]] = []
    total_lines = total_files = 0
    expression = re.escape(pattern) if fixed_strings else pattern
    with subprocess.Popen(
        [sys.executable, "-I", "-B", "-u", "-c", _GREP_REGEX_WORKER, json.dumps([expression, case_insensitive])],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, start_new_session=True,
    ) as proc:
        assert proc.stdout is not None
        if not token.register_pgid(proc.pid):
            _kill_pgid_now(proc.pid)
            raise WorkerOpError("cancelled", "grep cancelled")
        try:
            status = proc.stdout.readline()
            if not status:
                raise WorkerOpError("cancelled" if token.cancel_event.is_set() else "grep_worker_failed", "Python grep worker stopped before scanning")
            error = json.loads(status)
            if error is not None:
                raise WorkerOpError("grep_invalid_pattern", error)
            for path, rel, _, st in paths:
                if (
                    not stat.S_ISREG(st.st_mode)
                    or (not include_sensitive and _is_sensitive_rel_path(rel))
                    or (file_glob and not _glob_pattern_matches(rel, file_glob))
                    or not _grep_path_matches(rel, includes, excludes)
                ):
                    continue
                try:
                    with open(path, "rb", opener=_open_resolved_read_fd) as fh:
                        if not stat.S_ISREG(os.fstat(fh.fileno()).st_mode):
                            continue
                        count, matches = _grep_python_file(
                            fh, proc, token, path=path, rel=rel, cap=cap if output_mode == "content" else 0,
                            ctx_before=ctx_before, ctx_after=ctx_after, capture_chars=capture_chars,
                        )
                except BrokenPipeError as exc:
                    code = "cancelled" if token.cancel_event.is_set() else "grep_worker_failed"
                    raise WorkerOpError(code, f"Python grep worker stopped while searching {rel!r}") from exc
                except TimeoutError:
                    raise
                except OSError as exc:
                    errors.append({"path": path, "operation": "read", "error": str(exc)})
                    continue
                if not count:
                    continue
                total_lines += count
                total_files += 1
                if output_mode == "files":
                    matches = [rel]
                elif output_mode == "count":
                    matches = [{"rel_path": rel, "count": count}]
                for idx, record in enumerate(matches):
                    item = (st.st_mtime_ns if sort_by_mtime else 0, _RevStr(rel), -idx, record)
                    if len(heap) < cap:
                        heapq.heappush(heap, item)
                    else:
                        heapq.heappushpop(heap, item)
        finally:
            token.unregister_pgid(proc.pid)
            if proc.poll() is None:
                _kill_pgid_now(proc.pid)

    if token.cancel_event.is_set():
        raise WorkerOpError("cancelled", "grep cancelled")
    page = [item[-1] for item in sorted(heap, reverse=True)[offset : offset + limit]]
    page_total = total_lines if output_mode == "content" else total_files
    return {
        "engine": "python_re",
        "output_mode": output_mode,
        {"content": "matches", "files": "files", "count": "counts"}[output_mode]: page,
        "total_matches": total_files if output_mode == "files" else total_lines,
        "truncated": page_total > offset + len(page),
        "incomplete": bool(errors),
        **({"coverage_errors": list(errors)} if errors else {}),
    }


def _op_grep(params: dict[str, Any], token: InflightToken) -> tuple[dict[str, Any], bytes]:
    search_root = _resolve_checked_path(str(params["path"]), params.get("root"), follow_final_symlink=True)
    try:
        root_stat = os.stat(search_root)
    except TimeoutError:
        raise
    except OSError as exc:
        raise WorkerOpError(
            "grep_root_unavailable", f"Cannot stat search path {search_root}: {exc}",
            details={"path": search_root},
        ) from exc
    pattern = str(params["pattern"])
    if not pattern:
        raise WorkerOpError("grep_empty_pattern", "grep pattern must be non-empty")

    output_mode = str(params.get("output_mode", "content"))
    if output_mode not in ("content", "files", "count"):
        raise WorkerOpError("invalid_grep_mode", f"Invalid grep output_mode: {output_mode!r}")

    ctx_lines = max(0, int(params.get("context_lines", 0)))
    ctx_before = int(params["context_before"]) if params.get("context_before") is not None else ctx_lines
    ctx_after = int(params["context_after"]) if params.get("context_after") is not None else ctx_lines
    case_insensitive = bool(params.get("case_insensitive", False))
    fixed_strings = bool(params.get("fixed_strings", False))
    hidden = bool(params.get("hidden", False))
    include_sensitive = bool(params.get("include_sensitive", False))
    sort_by_mtime = bool(params.get("sort_by_mtime", False))
    limit = max(1, int(params.get("limit", 200)))
    offset = max(0, int(params.get("offset", 0)))
    file_glob = str(params["glob"]) if params.get("glob") else None
    includes = tuple(params.get("includes") or ())
    excludes = tuple(params.get("excludes") or ())
    respect_gitignore = bool(params.get("respect_gitignore", True))

    rg_bin = shutil.which("rg")
    if rg_bin is None:
        res = _grep_with_python(
            search_root, pattern=pattern, file_glob=file_glob, output_mode=output_mode,
            case_insensitive=case_insensitive, fixed_strings=fixed_strings, ctx_before=ctx_before,
            ctx_after=ctx_after, hidden=hidden, include_sensitive=include_sensitive,
            sort_by_mtime=sort_by_mtime, limit=limit, offset=offset, token=token,
            includes=includes, excludes=excludes, respect_gitignore=respect_gitignore,
            root_boundary=params.get("root"), root_stat=root_stat,
        )
        return (res, b"")

    res = _grep_with_rg(
        rg_bin, search_root,
        pattern=pattern,
        file_glob=file_glob,
        output_mode=output_mode,
        case_insensitive=case_insensitive,
        fixed_strings=fixed_strings,
        ctx_before=ctx_before,
        ctx_after=ctx_after,
        hidden=hidden,
        include_sensitive=include_sensitive,
        sort_by_mtime=sort_by_mtime,
        limit=limit,
        offset=offset,
        token=token,
        includes=includes,
        excludes=excludes,
        respect_gitignore=respect_gitignore,
    )
    return (res, b"")


# ---------------------------------------------------------------------------
# Op 8: `stat`, Op 9: `read_bytes`, Op 10: `artifact_manifest`, Op 11: `probe`
# ---------------------------------------------------------------------------
def _op_stat(params: dict[str, Any], token: InflightToken) -> tuple[dict[str, Any], bytes]:
    del token
    norm_path = _resolve_checked_path(str(params["path"]), params.get("root"), follow_final_symlink=True)
    compute_sha = bool(params.get("compute_sha256", False))
    try:
        lst = os.lstat(norm_path)
        st = os.stat(norm_path)
    except FileNotFoundError:
        return ({"exists": False, "path": norm_path}, b"")
    except TimeoutError:
        raise
    except OSError as exc:
        raise WorkerOpError("stat_error", f"Cannot stat {norm_path}: {exc}") from exc

    sha_hex: str | None = None
    if compute_sha and stat.S_ISREG(st.st_mode) and st.st_size <= TIER_BYTES_THRESHOLD:
        sha_hex, _ = _stream_sha256(norm_path)
    return (
        {
            "exists": True,
            "path": norm_path,
            "is_file": stat.S_ISREG(st.st_mode),
            "is_dir": stat.S_ISDIR(st.st_mode),
            "is_symlink": stat.S_ISLNK(lst.st_mode),
            "size": st.st_size,
            "ino": st.st_ino,
            "mtime_ns": st.st_mtime_ns,
            "mode": stat.S_IMODE(st.st_mode),
            "sha256": sha_hex,
        },
        b"",
    )


def _op_read_bytes(params: dict[str, Any], token: InflightToken) -> tuple[dict[str, Any], bytes]:
    del token
    path = str(params["path"])
    norm_path = posixpath.normpath(path)
    max_inline = min(int(params.get("max_inline_bytes", TIER_BYTES_THRESHOLD)), TIER_BYTES_THRESHOLD)
    max_bytes = min(int(params.get("max_bytes", MAX_READ_BYTES_CAP)), MAX_READ_BYTES_CAP)
    with _open_direct_read(path, params.get("root")) as fh:
        st = os.fstat(fh.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise WorkerOpError("not_a_regular_file", f"Target is not a regular file: {norm_path}")
        if st.st_size > max_bytes:
            raise WorkerOpError(
                "read_bytes_limit_exceeded",
                f"File {norm_path} ({st.st_size} bytes) exceeds max_bytes {max_bytes}",
                details={"size": st.st_size, "max_bytes": max_bytes},
            )
        if st.st_size > max_inline:
            return (
                {
                    "path": norm_path,
                    "size": st.st_size,
                    "ino": st.st_ino,
                    "mtime_ns": st.st_mtime_ns,
                    "needs_stream": True,
                },
                b"",
            )

        h = hashlib.sha256()
        buf = bytearray()
        inline_cap = min(max_inline, max_bytes)
        while True:
            to_read = min(STREAM_HASH_CHUNK_BYTES, inline_cap + 1 - len(buf))
            chunk = fh.read(to_read)
            if not chunk:
                break
            h.update(chunk)
            buf.extend(chunk)
            if len(buf) > inline_cap:
                if len(buf) > max_bytes:
                    raise WorkerOpError(
                        "read_bytes_limit_exceeded",
                        f"File {norm_path} grew beyond max_bytes {max_bytes}",
                        details={"size": len(buf), "max_bytes": max_bytes},
                    )
                cur_st = os.fstat(fh.fileno())
                if cur_st.st_size > max_bytes:
                    raise WorkerOpError(
                        "read_bytes_limit_exceeded",
                        f"File {norm_path} ({cur_st.st_size} bytes) exceeds max_bytes {max_bytes}",
                        details={"size": cur_st.st_size, "max_bytes": max_bytes},
                    )
                return (
                    {
                        "path": norm_path,
                        "size": max(cur_st.st_size, len(buf)),
                        "ino": cur_st.st_ino,
                        "mtime_ns": cur_st.st_mtime_ns,
                        "needs_stream": True,
                    },
                    b"",
                )
    return (
        {
            "path": norm_path,
            "size": len(buf),
            "ino": st.st_ino,
            "mtime_ns": st.st_mtime_ns,
            "sha256": h.hexdigest(),
            "needs_stream": False,
        },
        bytes(buf),
    )


def _op_artifact_manifest(params: dict[str, Any], token: InflightToken) -> tuple[dict[str, Any], bytes]:
    path = str(params["path"])
    norm_path = posixpath.normpath(path)
    boundary = params.get("root") or posixpath.dirname(norm_path)
    root_real = _resolve_checked_path(path, boundary, return_resolved=True)
    if not os.path.exists(root_real):
        raise WorkerOpError("file_not_found", f"Artifact path does not exist: {norm_path}")

    entries: list[dict[str, Any]] = []
    warnings: list[str] = []
    skipped_count = 0
    total_bytes = 0

    if os.path.isfile(root_real):
        with open(root_real, "rb", opener=_open_resolved_read_fd) as fh:
            st = os.fstat(fh.fileno())
            if not stat.S_ISREG(st.st_mode):
                raise WorkerOpError("not_a_regular_file", f"Target is not a regular file: {norm_path}")
            sha_hex, sz = _hash_stream(fh)
        entries.append(
            {
                "rel_path": ".",
                "size": sz,
                "sha256": sha_hex,
                "mode": stat.S_IMODE(st.st_mode),
                "mtime_ns": st.st_mtime_ns,
                "is_symlink": os.path.islink(norm_path),
                "symlink_target": None,
            }
        )
        total_bytes = sz
        return (
            {
                "root_path": norm_path,
                "entries": entries,
                "total_bytes": total_bytes,
                "skipped_count": 0,
                "warnings": [],
            },
            b"",
        )

    visited_dirs: set[tuple[int, int]] = set()
    rst = os.stat(root_real)
    visited_dirs.add((rst.st_dev, rst.st_ino))

    def _scan(cur_dir: str, rel_prefix: str) -> None:
        nonlocal skipped_count, total_bytes
        if token.cancel_event.is_set():
            return
        try:
            with os.scandir(cur_dir) as it:
                children = sorted(it, key=lambda d: d.name)
        except TimeoutError:
            raise
        except OSError as exc:
            warnings.append(f"scandir_failed:{rel_prefix or '.'}:{exc}")
            skipped_count += 1
            return

        for de in children:
            if token.cancel_event.is_set():
                return
            rel = f"{rel_prefix}/{de.name}" if rel_prefix else de.name
            try:
                lst = de.stat(follow_symlinks=False)
            except TimeoutError:
                raise
            except OSError:
                skipped_count += 1
                continue
            is_link = stat.S_ISLNK(lst.st_mode)
            symlink_target: str | None = None
            read_path = de.path
            if is_link:
                if not os.path.exists(de.path):
                    skipped_count += 1
                    warnings.append(f"dangling_symlink:{rel}")
                    continue
                real_t = os.path.realpath(de.path)
                if not _is_within_root(real_t, root_real):
                    skipped_count += 1
                    warnings.append(f"symlink_escape:{rel}")
                    continue
                symlink_target = posixpath.relpath(real_t, root_real)
                read_path = real_t
                eff_st = os.stat(read_path)
            else:
                eff_st = lst

            if stat.S_ISDIR(eff_st.st_mode):
                dir_id = (eff_st.st_dev, eff_st.st_ino)
                if dir_id in visited_dirs:
                    skipped_count += 1
                    warnings.append(f"symlink_cycle:{rel}")
                    continue
                visited_dirs.add(dir_id)
                _scan(read_path, rel)
                visited_dirs.discard(dir_id)
            elif stat.S_ISREG(eff_st.st_mode):
                with open(read_path, "rb", opener=_open_resolved_read_fd) as fh:
                    eff_st = os.fstat(fh.fileno())
                    if not stat.S_ISREG(eff_st.st_mode):
                        skipped_count += 1
                        continue
                    sha_hex, sz = _hash_stream(fh)
                total_bytes += sz
                entries.append(
                    {
                        "rel_path": rel,
                        "size": sz,
                        "sha256": sha_hex,
                        "mode": stat.S_IMODE(eff_st.st_mode),
                        "mtime_ns": eff_st.st_mtime_ns,
                        "is_symlink": is_link,
                        "symlink_target": symlink_target,
                    }
                )

    _scan(root_real, "")
    return (
        {
            "root_path": norm_path,
            "entries": entries,
            "total_bytes": total_bytes,
            "skipped_count": skipped_count,
            "warnings": warnings,
        },
        b"",
    )


# Import-free metadata inspection script (NEVER imports torch/torch_npu/vllm/mindie!)
_PROBE_PYTHON_SNIPPET = r"""
import importlib.metadata as md, json, platform, sys, urllib.parse
req = json.loads(sys.argv[1])
found = {}
editable = []
for dist in md.distributions():
    name = (dist.metadata.get("Name") or "").strip()
    if not name:
        continue
    low = name.lower().replace("_", "-")
    found[low] = dist.version
    raw_du = dist.read_text("direct_url.json")
    if raw_du:
        try:
            du = json.loads(raw_du)
            if isinstance(du, dict) and (du.get("dir_info") or {}).get("editable"):
                url = str(du.get("url") or "")
                if url.startswith("file://"):
                    editable.append([name, urllib.parse.unquote(urllib.parse.urlparse(url).path)])
        except Exception:
            pass
missing = [r for r in req if r.lower().replace("_", "-") not in found]
print(json.dumps({
    "executable": sys.executable,
    "version": platform.python_version(),
    "missing": missing,
    "matched": {r: found[r.lower().replace("_", "-")] for r in req if r.lower().replace("_", "-") in found},
    "editable_roots": editable,
}, separators=(",", ":")))
"""


def _read_os_release_pretty() -> str | None:
    try:
        with open("/etc/os-release", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith("PRETTY_NAME="):
                    return line.split("=", 1)[1].strip().strip('"')
    except TimeoutError:
        raise
    except OSError as exc:
        logging.getLogger(__name__).warning("os_release_read_failed: %s", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
        return None
    return None


def _op_probe(params: dict[str, Any], token: InflightToken) -> tuple[dict[str, Any], bytes]:
    started = time.monotonic()
    explicit = [str(x) for x in (params.get("python_candidates") or ()) if x]
    required = [str(x) for x in (params.get("required_distributions") or ()) if x]
    per_cand_timeout = max(0.5, min(5.0, float(params.get("per_candidate_timeout_s", 3.0))))

    # Deduplicated candidates with priority tier (0=MINDIE_PYTHON, 1=active venv/conda/self, 2=explicit, 3=system)
    raw_tiers: list[tuple[int, str]] = []
    mp = os.environ.get("MINDIE_PYTHON", "").strip()
    if mp:
        raw_tiers.append((0, mp))
    for env_key in ("VIRTUAL_ENV", "CONDA_PREFIX"):
        env_dir = os.environ.get(env_key, "").strip()
        if env_dir:
            raw_tiers.append((1, posixpath.join(env_dir, "bin", "python3")))
    raw_tiers.append((1, sys.executable))
    for cand in explicit:
        raw_tiers.append((2, cand))
    for p in sorted(glob_mod.glob("/usr/local/python*/bin/python3")):
        raw_tiers.append((3, p))
    which_py = shutil.which("python3")
    if which_py:
        raw_tiers.append((3, which_py))
    raw_tiers.append((3, "/usr/bin/python3"))

    candidates: list[tuple[int, str]] = []
    seen_paths: set[str] = set()
    for tier, path in raw_tiers:
        if len(candidates) >= 16:
            break
        if not path or not os.path.isfile(path) or not os.access(path, os.X_OK):
            continue
        path = os.path.abspath(path)
        if path in seen_paths:
            continue
        seen_paths.add(path)
        candidates.append((tier, path))

    early_stop = threading.Event()
    req_json = json.dumps(required)
    probe_errors: list[str] = []

    def _inspect_one(tier: int, py_path: str) -> dict[str, Any] | None:
        if early_stop.is_set() or token.cancel_event.is_set():
            return None
        proc = subprocess.Popen(
            [py_path, "-I", "-c", _PROBE_PYTHON_SNIPPET, req_json],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        pgid = proc.pid
        if not token.register_pgid(pgid):
            _kill_pgid_now(pgid)
            proc.wait()
            return None
        try:
            out_b, _ = proc.communicate(timeout=per_cand_timeout)
            if proc.returncode != 0:
                return None
            info = json.loads(out_b.decode("utf-8", errors="replace").strip())
            info["path"] = py_path
            info["priority_tier"] = tier
            info["complete"] = len(info.get("missing") or ()) == 0
            if info["complete"] and tier <= 1:
                early_stop.set()
            return info
        except subprocess.TimeoutExpired:
            _kill_pgid_now(pgid)
            proc.wait()
            return None
        except TimeoutError:
            raise
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            probe_errors.append(f"{py_path}:{type(exc).__name__}:{exc}")
            return None
        finally:
            token.unregister_pgid(pgid)

    results: list[dict[str, Any]] = []
    if candidates:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(_inspect_one, tier, path) for tier, path in candidates]
            for fut in concurrent.futures.as_completed(futs):
                item = fut.result()
                if item is not None:
                    results.append(item)
                if early_stop.is_set():
                    for pending_f in futs:
                        pending_f.cancel()
                    break

    results.sort(key=lambda r: (int(r.get("priority_tier", 9)), str(r.get("path", ""))))
    complete = [r for r in results if r.get("complete")]

    selected: dict[str, Any] | None = None
    status = "unavailable"
    if complete:
        best_tier = int(complete[0]["priority_tier"])
        top_group = [r for r in complete if int(r["priority_tier"]) == best_tier]
        if len(top_group) == 1 or best_tier <= 1:
            selected = top_group[0]
            status = "selected"
        else:
            status = "ambiguous"
    elif results:
        selected = results[0]
        status = "incomplete"

    editable_roots = (
        [(str(a), str(b)) for a, b in selected.get("editable_roots", ())]
        if selected is not None
        else []
    )
    payload: dict[str, Any] = {
        "status": status,
        "selected_python": str(selected["path"]) if selected else None,
        "python_version": str(selected["version"]) if selected else None,
        "editable_roots": editable_roots,
        "candidates": results,
        "os_release": _read_os_release_pretty(),
        "arch": platform.machine(),
        "hostname": platform.node(),
        "elapsed_ms": round((time.monotonic() - started) * 1000.0, 2),
    }
    if probe_errors:
        payload["probe_errors"] = probe_errors
    return (payload, b"")


# ---------------------------------------------------------------------------
# Op 12: Isolated external `op="python"` with LRU-32 source cache
# ---------------------------------------------------------------------------
class _SourceCache:
    def __init__(self, limit: int = RPC_SOURCE_CACHE_LIMIT) -> None:
        self._limit = limit
        self._lock = threading.Lock()
        self._cache: collections.OrderedDict[str, str] = collections.OrderedDict()

    def resolve(self, code_key: str, source: str | None) -> str | None:
        with self._lock:
            if source is not None:
                self._cache[code_key] = source
                self._cache.move_to_end(code_key)
                while len(self._cache) > self._limit:
                    self._cache.popitem(last=False)
                return source
            hit = self._cache.get(code_key)
            if hit is not None:
                self._cache.move_to_end(code_key)
            return hit


_PYTHON_RUNNER_BOOTSTRAP = (
    "import ctypes, json, os, signal, sys\n"
    "if sys.platform == 'linux' and len(sys.argv) > 1:\n"
    "    ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0)\n"
    "    if os.getppid() != int(sys.argv[1]):\n"
    "        os._exit(137)\n"
    "__payload = json.loads(sys.stdin.read())\n"
    "ARGS = __payload.get('args', {})\n"
    "exec(compile(__payload['source'], '<remote_python>', 'exec'), {'__name__': '__main__', 'ARGS': ARGS})\n"
)


def _op_python(
    params: dict[str, Any],
    token: InflightToken,
    source_cache: _SourceCache,
) -> tuple[dict[str, Any], bytes]:
    code_key = str(params.get("code_key") or "")
    source_in = params.get("source")
    source = source_cache.resolve(code_key, str(source_in) if source_in is not None else None)
    if source is None:
        raise WorkerOpError(
            "ERR_UNKNOWN_CODE_KEY",
            f"Unknown cached python code_key {code_key!r}; resend source",
            submission_state="not_sent",
        )

    args = params.get("args") if isinstance(params.get("args"), dict) else {}
    cwd = params.get("cwd")
    if cwd is not None:
        cwd = _resolve_checked_path(str(cwd), params.get("root"), follow_final_symlink=True)

    stdin_blob = json.dumps({"source": source, "args": args}, ensure_ascii=False).encode("utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-I", "-u", "-c", _PYTHON_RUNNER_BOOTSTRAP, str(os.getpid())],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=cwd,
        start_new_session=True,
    )
    pgid = proc.pid
    if not token.register_pgid(pgid):
        _kill_pgid_now(pgid)
        proc.wait()
        raise WorkerOpError("cancelled", "python execution cancelled", submission_state="not_sent")

    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []
    out_trunc = False
    err_trunc = False

    def _drain(pipe: BinaryIO, dest: list[bytes], flag_box: list[bool]) -> None:
        total = 0
        try:
            while True:
                chunk = pipe.read(STREAM_HASH_CHUNK_BYTES)
                if not chunk:
                    break
                rem = MAX_RUN_CAPTURE_BYTES - total
                if rem > 0:
                    dest.append(chunk[:rem])
                    total += min(len(chunk), rem)
                if len(chunk) > rem:
                    flag_box[0] = True
        except TimeoutError:
            raise
        except OSError as exc:
            logging.getLogger(__name__).warning("process_stream_read_failed: %s", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
            return
        finally:
            with contextlib.suppress(OSError):
                pipe.close()

    try:
        assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
        out_flag = [False]
        err_flag = [False]
        t_out = threading.Thread(target=_drain, args=(proc.stdout, out_chunks, out_flag), daemon=True)
        t_err = threading.Thread(target=_drain, args=(proc.stderr, err_chunks, err_flag), daemon=True)
        t_out.start()
        t_err.start()
        try:
            proc.stdin.write(stdin_blob)
            proc.stdin.flush()
        except BrokenPipeError:
            pass
        finally:
            with contextlib.suppress(OSError):
                proc.stdin.close()

        # Blocking event-driven proc.wait() (zero 20Hz polling; cancel lane kills pgid directly)
        rc = proc.wait()
        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)
        out_trunc = out_flag[0]
        err_trunc = err_flag[0]
    finally:
        token.unregister_pgid(pgid)

    return (
        {
            "exit_code": rc,
            "stdout": b"".join(out_chunks).decode("utf-8", errors="replace"),
            "stderr": b"".join(err_chunks).decode("utf-8", errors="replace"),
            "stdout_truncated": out_trunc,
            "stderr_truncated": err_trunc,
            "cancelled": token.cancel_event.is_set(),
        },
        b"",
    )


# ---------------------------------------------------------------------------
# Op 13: `subreaper.*` UDS forwarding + atomic lazy daemon startup
# ---------------------------------------------------------------------------
def _pid_ns_inode() -> int:
    try:
        return int(os.stat("/proc/self/ns/pid").st_ino)
    except TimeoutError:
        raise
    except OSError as exc:
        logging.getLogger(__name__).warning("pid_namespace_probe_failed: %s", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
        return 0


def _default_subreaper_run_dir() -> Path:
    override = os.environ.get("MINDIE_SUBREAPER_RUN_DIR", "").strip()
    if override:
        return Path(override)
    uid = os.getuid() if hasattr(os, "getuid") else 0
    return Path.home() / ".cache" / "remote-dev" / f"subreaper-{uid}-{_pid_ns_inode():x}"


@contextlib.contextmanager
def _socket_address(path: Path) -> Iterator[str]:
    if not sys.platform.startswith("linux") or len(os.fsencode(path)) < 108:
        yield str(path)
        return
    # Linux resolves this short address to the original socket directory.
    fd = os.open(path.parent, os.O_PATH | os.O_DIRECTORY)
    try:
        yield f"/proc/self/fd/{fd}/{path.name}"
    finally:
        os.close(fd)


def _uds_exchange(sock_path: Path, payload: dict[str, Any], token: InflightToken, timeout_s: float) -> dict[str, Any]:
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(raw) > UDS_MAX_FRAME_BYTES:
        raise WorkerOpError("uds_frame_too_large", "subreaper UDS request exceeds 4 MiB")
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(timeout_s)
    if not token.register_socket(sock):
        sock.close()
        raise WorkerOpError("cancelled", "subreaper request cancelled before connect")
    try:
        with _socket_address(sock_path) as address:
            sock.connect(address)
        sock.sendall(_UDS_LEN_STRUCT.pack(len(raw)) + raw)
        hdr = bytearray()
        while len(hdr) < 4:
            chunk = sock.recv(4 - len(hdr))
            if not chunk:
                raise EOFError("subreaper_daemon closed UDS before reply header")
            hdr.extend(chunk)
        (length,) = _UDS_LEN_STRUCT.unpack(bytes(hdr))
        if length > UDS_MAX_FRAME_BYTES:
            raise WorkerOpError("uds_reply_too_large", f"subreaper reply {length} exceeds 4 MiB")
        body = bytearray()
        while len(body) < length:
            chunk = sock.recv(min(65536, length - len(body)))
            if not chunk:
                raise EOFError("subreaper_daemon closed UDS mid-reply")
            body.extend(chunk)
        resp = json.loads(bytes(body).decode("utf-8"))
        if not isinstance(resp, dict):
            raise WorkerOpError("uds_malformed_reply", "subreaper reply must be JSON object")
        return resp
    finally:
        token.unregister_socket(sock)
        with contextlib.suppress(OSError):
            sock.close()


def _cache_subreaper_source(params: dict[str, Any]) -> Path | None:
    source = params.get("subreaper_source")
    if isinstance(source, str) and source:
        cache_script = Path.home() / ".cache" / "remote-dev" / "subreaper_daemon.py"
        source_bytes = source.encode("utf-8")
        try:
            if cache_script.read_bytes() == source_bytes:
                return cache_script
        except FileNotFoundError:
            cache_script.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_bytes(str(cache_script), source_bytes, mode=0o700)
        return cache_script
    return None


def _resolve_subreaper_script(params: dict[str, Any]) -> Path | None:
    explicit = params.get("subreaper_script")
    if explicit and os.path.isfile(str(explicit)):
        return Path(str(explicit))
    cached = _cache_subreaper_source(params)
    if cached is not None:
        return cached
    cache_script = Path.home() / ".cache" / "remote-dev" / "subreaper_daemon.py"
    if cache_script.is_file():
        return cache_script
    if "__file__" in globals():
        sibling = Path(__file__).resolve().with_name("subreaper_daemon.py")
        if sibling.is_file():
            return sibling
    return None


def _ping_capabilities(ping: dict[str, Any]) -> set[str]:
    raw = ping.get("capabilities")
    if isinstance(raw, (list, tuple, set)):
        return {str(c) for c in raw if isinstance(c, str)}
    return set()


def _ping_is_idle(ping: dict[str, Any]) -> bool:
    return int(ping.get("active_jobs", 0) or 0) == 0 and int(ping.get("gated_jobs", 0) or 0) == 0


def _wait_daemon_lock_free(lock_path: Path, token: InflightToken, *, timeout_s: float = 2.0) -> bool:
    deadline = time.monotonic() + max(0.1, timeout_s)
    backoff = 0.005
    open_flags = os.O_CREAT | os.O_RDWR
    if hasattr(os, "O_CLOEXEC"):
        open_flags |= os.O_CLOEXEC
    while time.monotonic() < deadline:
        if token.cancel_event.is_set():
            raise WorkerOpError("cancelled", "Cancelled while upgrading subreaper_daemon")
        try:
            lfd = os.open(lock_path, open_flags, 0o600)
        except TimeoutError:
            raise
        except OSError as exc:
            raise WorkerOpError(
                "subreaper_upgrade_failed",
                f"Cannot open daemon lock {lock_path}: {exc}",
                submission_state="not_sent",
            ) from exc
        try:
            try:
                fcntl.flock(lfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(lfd, fcntl.LOCK_UN)
                return True
            except TimeoutError:
                raise
            except BlockingIOError as exc:
                if exc.errno not in {errno.EAGAIN, errno.EWOULDBLOCK}:
                    raise
                logging.getLogger(__name__).debug("Daemon lock is contended: %s", lock_path)
        finally:
            os.close(lfd)
        time.sleep(backoff)
        backoff = min(0.05, backoff * 1.5)
    return False


def _ensure_subreaper_running(
    run_dir: Path,
    jobs_dir: Path | None,
    params: dict[str, Any],
    token: InflightToken,
    *,
    required_capabilities: tuple[str, ...] = (),
    prefer_upgrade_if_idle: bool = False,
) -> Path:
    sock_path = run_dir / "daemon.sock"
    lock_path = run_dir / "daemon.lock"
    if not params.get("subreaper_script"):
        _cache_subreaper_source(params)
    raw_source = params.get("subreaper_source")
    desired_sha256 = (
        hashlib.sha256(raw_source.encode("utf-8")).hexdigest()
        if isinstance(raw_source, str) and raw_source
        else None
    )

    try:
        ping = _uds_exchange(sock_path, {"op": "ping"}, token, timeout_s=5.0)
        if ping.get("ok"):
            caps = _ping_capabilities(ping)
            missing_req = [cap for cap in required_capabilities if cap not in caps]
            capability_error = (
                "subreaper_lease_gate_unsupported" if "lease_gate" in missing_req
                else "subreaper_observation_unsupported"
            )
            source_stale = desired_sha256 is not None and ping.get("source_sha256") != desired_sha256
            wants_upgrade = bool(missing_req) or source_stale or (
                prefer_upgrade_if_idle
                and (
                    "lease_gate" not in caps
                    or (bool(params.get("subreaper_source")) and "helper_split_streams" not in caps)
                )
            )
            if not wants_upgrade:
                return sock_path
            if not _ping_is_idle(ping):
                if missing_req:
                    raise WorkerOpError(
                        capability_error,
                        (
                            "Running subreaper_daemon lacks required capabilities "
                            f"{missing_req} and cannot be upgraded while active/gated jobs exist"
                        ),
                        submission_state="not_sent",
                    )
                return sock_path
            script_for_upgrade = _resolve_subreaper_script(params)
            if script_for_upgrade is None:
                if missing_req:
                    raise WorkerOpError(
                        capability_error,
                        f"Running subreaper_daemon lacks required capabilities {missing_req} and no upgrade script is available",
                        submission_state="not_sent",
                    )
                return sock_path
            try:
                _uds_exchange(sock_path, {"op": "shutdown"}, token, timeout_s=2.0)
            except TimeoutError:
                raise
            except (OSError, EOFError, WorkerOpError) as exc:
                # The daemon may close the connection before replying. Verify lock release below.
                logging.getLogger(__name__).warning("Daemon shutdown reply unavailable: %s", type(exc).__name__)
            if not _wait_daemon_lock_free(lock_path, token, timeout_s=2.0):
                raise WorkerOpError(
                    "subreaper_upgrade_failed",
                    f"Timed out stopping idle legacy subreaper_daemon at {sock_path} for upgrade",
                    submission_state="not_sent",
                )
    except TimeoutError:
        raise
    except WorkerOpError as exc:
        if exc.code in (
            "subreaper_lease_gate_unsupported", "subreaper_observation_unsupported",
            "subreaper_upgrade_failed", "cancelled",
        ):
            raise
    except (FileNotFoundError, ConnectionRefusedError):
        logging.getLogger(__name__).debug("No daemon listening at %s", sock_path)
    except (OSError, EOFError) as exc:
        logging.getLogger(__name__).warning("Daemon ping failed: %s", type(exc).__name__)

    script_path = _resolve_subreaper_script(params)
    if script_path is None:
        raise WorkerOpError(
            "subreaper_script_missing",
            "Cannot lazy-start subreaper_daemon: no subreaper_daemon.py script or source available",
        )

    run_dir.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(run_dir, 0o700)
    open_flags = os.O_CREAT | os.O_RDWR
    if hasattr(os, "O_CLOEXEC"):
        open_flags |= os.O_CLOEXEC

    # Check non-blocking flock before spawning (atomic single-live race elimination)
    should_spawn = False
    lfd = os.open(lock_path, open_flags, 0o600)
    try:
        try:
            fcntl.flock(lfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            should_spawn = True
            fcntl.flock(lfd, fcntl.LOCK_UN)
        except TimeoutError:
            raise
        except (BlockingIOError, OSError):
            should_spawn = False
    finally:
        os.close(lfd)

    if should_spawn:
        argv = [sys.executable, "-I", "-u", str(script_path), "--run-dir", str(run_dir)]
        if jobs_dir is not None:
            argv.extend(["--jobs-dir", str(jobs_dir)])
        idle_s = params.get("subreaper_idle_exit_s")
        if idle_s is not None:
            argv.extend(["--idle-exit-s", str(idle_s)])
        subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            close_fds=True,
        )

    deadline = time.monotonic() + 2.0
    backoff = 0.005
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        if token.cancel_event.is_set():
            raise WorkerOpError("cancelled", "Cancelled while waiting for subreaper_daemon")
        try:
            ping = _uds_exchange(sock_path, {"op": "ping"}, token, timeout_s=0.5)
            if ping.get("ok"):
                if required_capabilities:
                    caps = _ping_capabilities(ping)
                    missing_req = [cap for cap in required_capabilities if cap not in caps]
                    if missing_req:
                        raise WorkerOpError(
                            "subreaper_lease_gate_unsupported" if "lease_gate" in missing_req
                            else "subreaper_observation_unsupported",
                            f"subreaper_daemon at {sock_path} lacks required capabilities {missing_req}",
                            submission_state="not_sent",
                        )
                return sock_path
        except TimeoutError as exc:
            last_err = exc
        except WorkerOpError as exc:
            if exc.code in ("subreaper_lease_gate_unsupported", "subreaper_observation_unsupported"):
                raise
            last_err = exc
        except (OSError, EOFError) as exc:
            last_err = exc
        time.sleep(backoff)
        backoff = min(0.05, backoff * 1.5)

    raise WorkerOpError(
        "subreaper_start_timeout",
        f"Timed out waiting for subreaper_daemon at {sock_path}: {last_err}",
    )


def _op_subreaper(op_name: str, params: dict[str, Any], token: InflightToken) -> tuple[dict[str, Any], bytes]:
    sub_op = op_name.split(".", 1)[1]
    run_dir_raw = params.get("subreaper_run_dir")
    run_dir = Path(str(run_dir_raw)) if run_dir_raw else _default_subreaper_run_dir()
    jobs_dir_raw = params.get("subreaper_jobs_dir")
    jobs_dir = Path(str(jobs_dir_raw)) if jobs_dir_raw else None

    has_lease = isinstance(params.get("lease_attachment"), dict) and bool(params.get("lease_attachment"))
    required_caps = () if sub_op == "ping" else ("fail_closed_observation",)
    if sub_op in ("go", "prepare"):
        if has_lease:
            required_caps += ("lease_gate",)
        if has_lease or params.get("exit_hooks"):
            required_caps += ("fenced_release_receipts",)
    prefer_upgrade = (
        (sub_op == "prepare" and bool(params.get("gated", True)))
        or sub_op in ("go", "exec_fast")
    )

    sock_path = _ensure_subreaper_running(
        run_dir,
        jobs_dir,
        params,
        token,
        required_capabilities=required_caps,
        prefer_upgrade_if_idle=prefer_upgrade,
    )
    uds_req = {
        k: v
        for k, v in params.items()
        if k not in ("subreaper_run_dir", "subreaper_jobs_dir", "subreaper_script", "subreaper_source", "subreaper_idle_exit_s", "uds_timeout_s")
    }
    uds_req["op"] = sub_op
    timeout_s = float(params.get("uds_timeout_s", 120.0))
    if sub_op == "exec_fast":
        yield_s = float(params.get("yield_ms", 30_000)) / 1000.0
        timeout_s = max(timeout_s, yield_s + 15.0)
    elif sub_op == "wait_event":
        wait_s = float(params.get("wait_ms", 0)) / 1000.0
        timeout_s = max(timeout_s, wait_s + 15.0)
    elif sub_op == "stop":
        drain_s = float(params.get("drain_ms", 15_000)) / 1000.0
        timeout_s = max(timeout_s, drain_s + 30.0)

    try:
        reply = _uds_exchange(sock_path, uds_req, token, timeout_s=timeout_s)
    except TimeoutError as exc:
        raise WorkerOpError(
            "subreaper_uds_timeout",
            f"Timed out waiting for subreaper.{sub_op}: {exc}",
            submission_state="uncertain",
        ) from exc
    except (OSError, EOFError) as exc:
        raise WorkerOpError(
            "subreaper_uds_error",
            f"Failed communicating with subreaper.{sub_op}: {exc}",
            submission_state="uncertain",
        ) from exc

    if not reply.get("ok", False):
        raise WorkerOpError(
            str(reply.get("error_code") or "subreaper_op_error"),
            str(reply.get("error") or f"subreaper.{sub_op} failed"),
            submission_state="committed",
            details=reply,
        )
    return (reply, b"")


# ---------------------------------------------------------------------------
# Dual-Lane RpcWorkerServer (work 8/32 + control 2/8, closed whitelist I6)
# ---------------------------------------------------------------------------
class RpcWorkerServer:
    """Persistent dual-lane MDRP v2 server over binary stdin/stdout streams."""

    def __init__(
        self,
        stdin: BinaryIO,
        stdout: BinaryIO,
        *,
        lock_dir: Path | None = None,
    ) -> None:
        self._stdin = stdin
        self._stdout = stdout
        self._write_lock = threading.Lock()
        self._inflight_lock = threading.Lock()
        self._inflight: dict[int, InflightToken] = {}
        self._lock_mgr = BucketLockManager(lock_dir=lock_dir)
        self._source_cache = _SourceCache(limit=RPC_SOURCE_CACHE_LIMIT)

        self._work_sem = threading.BoundedSemaphore(WORK_LANE_LIMIT)
        self._ctrl_sem = threading.BoundedSemaphore(CONTROL_LANE_LIMIT)
        self._work_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=WORK_LANE_THREADS,
            thread_name_prefix="rpc-work",
        )
        self._ctrl_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=CONTROL_LANE_THREADS,
            thread_name_prefix="rpc-ctrl",
        )

    def _write_wire(self, wire: bytes) -> None:
        with self._write_lock:
            self._stdout.write(wire)
            self._stdout.flush()

    def _emit_ready(self) -> None:
        ready_wire = encode_json_frame(
            STREAM_EVENT_WAKE,
            0,
            {
                "event": "ready",
                "protocol": RPC_WIRE_VERSION,
                "pid": os.getpid(),
                "python_version": platform.python_version(),
                "hostname": platform.node(),
            },
        )
        self._write_wire(ready_wire)

    def _dispatch_op(
        self,
        op: str,
        params: dict[str, Any],
        token: InflightToken,
    ) -> tuple[dict[str, Any], bytes]:
        # Strict closed whitelist (Invariant I6): zero dynamic eval/exec op registration
        if op == "read":
            return _op_read(params, token)
        if op == "write":
            return _op_write(params, token, self._lock_mgr)
        if op == "edit":
            return _op_edit(params, token, self._lock_mgr)
        if op == "apply_patch":
            return _op_apply_patch(params, token, self._lock_mgr)
        if op == "glob":
            return _op_glob(params, token)
        if op == "grep":
            return _op_grep(params, token)
        if op == "ls":
            return _op_ls(params, token)
        if op == "stat":
            return _op_stat(params, token)
        if op == "probe":
            return _op_probe(params, token)
        if op == "read_bytes":
            return _op_read_bytes(params, token)
        if op == "artifact_manifest":
            return _op_artifact_manifest(params, token)
        if op == "python":
            return _op_python(params, token, self._source_cache)
        if op.startswith("subreaper."):
            sub = op.split(".", 1)[1]
            if sub in {
                "ping",
                "exec_fast",
                "prepare",
                "go",
                "status",
                "batch_status",
                "wait_event",
                "tail",
                "stdin",
                "stop",
                "gc_tick",
            }:
                return _op_subreaper(op, params, token)
        raise WorkerOpError(
            "unknown_op",
            f"Unsupported rpc_worker op: {op!r}",
            submission_state="not_sent",
        )

    def _run_request(
        self,
        req_id: int,
        op: str,
        params: dict[str, Any],
        token: InflightToken,
        sem: threading.BoundedSemaphore,
        resp_flags: int,
    ) -> None:
        try:
            if token.cancel_event.is_set():
                raise WorkerOpError(
                    "cancelled",
                    f"Request {req_id} ({op}) cancelled before dispatch",
                    submission_state="not_sent",
                    details={"cancelled": True, "op": op, "req_id": req_id},
                )
            result, raw_bin = self._dispatch_op(op, params, token)
            body = {"ok": True, "result": result}
            if raw_bin:
                wire = encode_binary_split_frame(
                    req_id,
                    body,
                    raw_bin,
                    stream_type=STREAM_RPC_BIN,
                    flags=resp_flags,
                )
            else:
                wire = encode_json_frame(STREAM_RPC_RESP, req_id, body, flags=resp_flags)
            self._write_wire(wire)
        except WorkerOpError as exc:
            wire = encode_json_frame(
                STREAM_RPC_RESP,
                req_id,
                {
                    "ok": False,
                    "error_code": exc.code,
                    "error_message": exc.message,
                    "error_details": exc.details,
                    "submission_state": exc.submission_state,
                },
                flags=resp_flags,
            )
            self._write_wire(wire)
        except TimeoutError as exc:
            wire = encode_json_frame(
                STREAM_RPC_RESP,
                req_id,
                {
                    "ok": False,
                    "error_code": "worker_timeout",
                    "error_message": str(exc),
                    "error_details": {},
                    "submission_state": "not_sent",
                },
                flags=resp_flags,
            )
            self._write_wire(wire)
        except Exception as exc:
            wire = encode_json_frame(
                STREAM_RPC_RESP,
                req_id,
                {
                    "ok": False,
                    "error_code": "worker_internal_error",
                    "error_message": f"{type(exc).__name__}: {exc}",
                    "error_details": {"op": op},
                    "submission_state": "uncertain",
                },
                flags=resp_flags,
            )
            self._write_wire(wire)
        finally:
            with self._inflight_lock:
                self._inflight.pop(req_id, None)
            sem.release()

    def serve_forever(self) -> int:
        self._emit_ready()
        try:
            while True:
                try:
                    stream_type, flags, req_id, payload = decode_frame_from_stream(self._stdin)
                except TruncatedFrameError:
                    return 1
                except EOFError:
                    break
                meta, raw_bin = decode_frame_payload(flags, payload)

                if stream_type == STREAM_CTRL_CANCEL:
                    target_id = int(meta.get("req_id", req_id))
                    with self._inflight_lock:
                        tok = self._inflight.get(target_id)
                    if tok is not None:
                        self._ctrl_pool.submit(tok.cancel)
                    continue

                if stream_type != STREAM_RPC_REQ:
                    continue

                op = str(meta.get("op") or "")
                params = meta.get("params")
                if not isinstance(params, dict):
                    params = {}
                if raw_bin:
                    params = {**params, "_binary_payload": raw_bin}

                is_control = bool(flags & FLAG_LANE_CONTROL) or (op in _CONTROL_OPS)
                sem = self._ctrl_sem if is_control else self._work_sem
                pool = self._ctrl_pool if is_control else self._work_pool
                resp_flags = FLAG_LANE_CONTROL if is_control else FLAG_NONE

                if not sem.acquire(blocking=False):
                    # Backpressure rejection instead of deadlocking reader loop
                    wire = encode_json_frame(
                        STREAM_RPC_RESP,
                        req_id,
                        {
                            "ok": False,
                            "error_code": "lane_overloaded",
                            "error_message": f"RPC {'control' if is_control else 'work'} lane saturated",
                            "error_details": {"op": op},
                            "submission_state": "not_sent",
                        },
                        flags=resp_flags,
                    )
                    self._write_wire(wire)
                    continue

                token = InflightToken(req_id=req_id)
                with self._inflight_lock:
                    self._inflight[req_id] = token
                pool.submit(self._run_request, req_id, op, params, token, sem, resp_flags)
            return 0
        finally:
            with self._inflight_lock:
                active = list(self._inflight.values())
            for tok in active:
                tok.cancel()
            self._ctrl_pool.shutdown(wait=False, cancel_futures=True)
            self._work_pool.shutdown(wait=False, cancel_futures=True)


def main() -> int:
    server = RpcWorkerServer(sys.stdin.buffer, sys.stdout.buffer)
    return server.serve_forever()


if __name__ == "__main__":
    raise SystemExit(main())
