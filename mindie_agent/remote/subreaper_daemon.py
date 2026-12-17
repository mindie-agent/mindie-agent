# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Standalone pure-stdlib remote subreaper daemon (1 per (uid, pid_ns)) managing
fast-lane 0-disk-write execution, in-place background promotion, two-phase prepare/go
lease gating, CappedLog 256 MiB persistent-handle ring logs, SupervisorWakeup event waits,
/proc 4-tuple descendant draining, /proc/net/tcp{,6} port checks, disconnect-resilient
in-place exit_hooks, and bounded paginated GC.

[Invariants]
- ZERO third-party and ZERO mindie_agent.* imports: directly runnable on any remote Linux/POSIX
  host via `python3 -I -u subreaper_daemon.py`.
- Zero subprocess.Popen/run or os.system calls (uses direct POSIX os.fork + os.execvpe + pty)
  and zero raw os.kill(pid, 0) liveness probes.
- Single-threaded selectors.DefaultSelector event loop (<15 MiB RSS target, 0% idle CPU,
  automatic idle exit after 300s with zero active/gated jobs or waiters).
- Lock files (daemon.lock, job.lock) are NEVER unlinked.
- Always checks `except TimeoutError: raise` before `except OSError:`.
[Timeouts & Locks] fcntl.flock(LOCK_EX | LOCK_NB) on daemon.lock; STOP_DRAIN >= STOP_GRACE + 3s;
exit_hooks bounded by timeout_ms (default 15000ms); GC bounded by 300s cooldown + 2.0s budget.
[Side-Effect Policy] Zero side effects on import; filesystem mutations occur only inside the
configured run_dir and jobs_dir when running the daemon.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import hashlib
import json
import math
import os
import re
import selectors
import shlex
import shutil
import signal
import socket
import stat
import struct
import sys
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

fcntl: Any = None
pty: Any = None
termios: Any = None
if os.name != "nt":
    import fcntl as _fcntl
    import pty as _pty
    import termios as _termios

    fcntl = _fcntl
    pty = _pty
    termios = _termios

__all__ = (
    "CAPPED_LOG_BYTES",
    "EXIT_HOOK_TIMEOUT_MS",
    "FAST_RING_BYTES",
    "HEARTBEAT_INTERVAL_S",
    "IDLE_EXIT_S",
    "PREVIEW_HEAD_BYTES",
    "PREVIEW_TAIL_BYTES",
    "REMOTE_DEV_JOB_TOKEN_ENV",
    "SEGMENT_BYTES",
    "STDIN_BUFFER_CAP",
    "STOP_DRAIN_S",
    "STOP_GRACE_S",
    "UDS_MAX_FRAME_BYTES",
    "CappedLog",
    "SubreaperDaemon",
    "check_listening_ports_from_proc",
    "decode_uds_frame_from_sock",
    "default_jobs_dir",
    "default_run_dir",
    "encode_uds_frame",
    "fold_repeated_lines",
    "get_boot_id",
    "get_pid_namespace_inode",
    "main",
    "parse_proc_net_tcp_listening_ports",
    "parse_proc_stat_fields",
    "read_proc_environ_token",
    "scan_matching_descendants",
    "uds_call",
)

# Standalone protocol/limit constants mirroring mindie_agent.remote.api (zero upward import)
REMOTE_DEV_JOB_TOKEN_ENV = "REMOTE_DEV_JOB_TOKEN"
FAST_RING_BYTES = 256 * 1024
CAPPED_LOG_BYTES = 256 * 1024 * 1024
SEGMENT_BYTES = 128 * 1024 * 1024
IDLE_EXIT_S = 300.0
STOP_GRACE_S = 10.0
STOP_DRAIN_S = 15.0
EXIT_HOOK_TIMEOUT_MS = 15000
HEARTBEAT_INTERVAL_S = 30.0
PREVIEW_HEAD_BYTES = 16 * 1024
PREVIEW_TAIL_BYTES = 32 * 1024
_JOB_OUTPUT_BYTES = 30 * 1024
STDIN_BUFFER_CAP = 256 * 1024
PIPE_BUF_SAFE = 512
UDS_MAX_FRAME_BYTES = 4 * 1024 * 1024
PR_SET_CHILD_SUBREAPER = 36
_LOGS_FLUSH_INTERVAL_S = 2.0
_LOGS_FLUSH_BYTES = 1024 * 1024
_GC_COOLDOWN_S = 300.0
_GC_BUDGET_S = 2.0
_GC_PAGE_SIZE = 512
_GC_MAX_AGE_S = 7.0 * 86400.0
_GC_MAX_TERMINAL = 128
_GC_MAX_TOTAL_BYTES = 2 * 1024 * 1024 * 1024
_UDS_HEADER = struct.Struct("!I")

_TERMINAL_STATES = frozenset({"completed", "failed", "killed"})


def _log_warn(msg: str) -> None:
    """Emit a warning line to daemon stderr without crashing on closed/detached pipes."""
    with contextlib.suppress(OSError):
        sys.stderr.write(f"[subreaper_daemon] {msg}\n")
        sys.stderr.flush()


# ---------------------------------------------------------------------------
# Pure stdlib OS/procfs/text helpers
# ---------------------------------------------------------------------------
def _validate_job_id(job_id: str) -> str:
    """Reject path-traversal or control characters in job_id."""
    if (
        not job_id
        or job_id in (".", "..")
        or job_id.startswith(".")
        or "/" in job_id
        or "\\" in job_id
        or "\x00" in job_id
    ):
        raise ValueError(f"Invalid job_id: {job_id!r}")
    return job_id


def _atomic_write_text(path: Path, text: str, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        data = text.encode("utf-8")
        view = memoryview(data)
        off = 0
        while off < len(view):
            n = os.write(fd, view[off:])
            if n <= 0:
                break
            off += n
        if os.environ.get("MINDIE_DISABLE_FSYNC", "").strip() != "1":
            os.fsync(fd)
    except BaseException:
        os.close(fd)
        try:
            Path(tmp).unlink(missing_ok=True)
        except TimeoutError:
            raise
        except OSError as exc:
            _log_warn(f"Temporary state cleanup failed: errno={exc.errno}")
        raise
    os.close(fd)
    os.replace(tmp, path)


def get_pid_namespace_inode() -> int:
    """Return Linux /proc/self/ns/pid inode, or 0 on non-Linux POSIX hosts."""
    try:
        return int(os.stat("/proc/self/ns/pid").st_ino)
    except TimeoutError:
        raise
    except OSError as exc:
        _log_warn(f"pid_namespace_probe_failed: {type(exc).__name__}")
        return 0


def get_boot_id() -> str:
    """Return Linux kernel boot_id, or stable fallback on non-Linux POSIX hosts."""
    try:
        val = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
        if val:
            return val
    except TimeoutError:
        raise
    except OSError as exc:
        _log_warn(f"boot_id_read_failed: {type(exc).__name__}")
    return f"posix-{os.uname().nodename}"


def default_run_dir() -> Path:
    """Return canonical per-(uid, pid_ns) subreaper runtime directory."""
    override = os.environ.get("SUBREAPER_RUN_DIR")
    if override:
        return Path(override).expanduser()
    uid = os.getuid()
    pid_ns = get_pid_namespace_inode()
    return Path.home() / ".cache" / "remote-dev" / f"subreaper-{uid}-{pid_ns:x}"


def default_jobs_dir() -> Path:
    """Return canonical remote job metadata/log directory."""
    override = os.environ.get("SUBREAPER_JOBS_DIR")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".remote-dev" / "jobs"


def parse_proc_stat_fields(stat_text: str) -> tuple[str, int, int, int] | None:
    """Parse /proc/<pid>/stat safely even when comm contains spaces or parentheses.

    Returns (state, ppid, pgid, start_ticks) or None if malformed.
    """
    rparen = stat_text.rfind(")")
    if rparen < 0:
        return None
    fields = stat_text[rparen + 1 :].split()
    # After ')': fields[0]=state, [1]=ppid, [2]=pgrp, ..., [19]=starttime (22nd total field)
    if len(fields) < 20:
        return None
    try:
        state = fields[0]
        ppid = int(fields[1])
        pgid = int(fields[2])
        start_ticks = int(fields[19])
    except ValueError:
        return None
    return (state, ppid, pgid, start_ticks)


class _ProcessObservationError(RuntimeError):
    """Process evidence could not be collected or validated."""


class _HelperExitUnconfirmed(OSError):
    """The helper's completion and output could not be confirmed."""


def _proc_entry_vanished(entry: Path) -> bool:
    try:
        entry.stat()
    except (FileNotFoundError, ProcessLookupError):
        # A missing proc root is unavailable evidence, even if the PID is absent.
        entry.parent.stat()
        return True
    return False


def read_proc_stat(pid: int, proc_root: Path = Path("/proc")) -> tuple[str, int, int, int] | None:
    """Read (state, ppid, pgid, start_ticks) from /proc/<pid>/stat."""
    entry = proc_root / str(pid)
    path = entry / "stat"
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except (FileNotFoundError, ProcessLookupError):
        if _proc_entry_vanished(entry):
            return None
        raise _ProcessObservationError(f"Missing process stat for live entry {entry}") from None
    parsed = parse_proc_stat_fields(text)
    if parsed is None:
        raise _ProcessObservationError(f"Malformed process stat: {path}")
    return parsed


def read_proc_environ_token(
    pid: int,
    env_name: str = REMOTE_DEV_JOB_TOKEN_ENV,
    proc_root: Path = Path("/proc"),
) -> str | None:
    """Read env_name from a same-UID process, surfacing unavailable evidence."""
    entry = proc_root / str(pid)
    try:
        raw = (entry / "environ").read_bytes()
    except (FileNotFoundError, ProcessLookupError):
        if _proc_entry_vanished(entry):
            return None
        raise _ProcessObservationError(f"Missing process environment for live entry {entry}") from None
    prefix = f"{env_name}=".encode()
    for item in raw.split(b"\x00"):
        if item.startswith(prefix):
            return item[len(prefix) :].decode("utf-8", errors="replace")
    return None


def scan_matching_descendants(
    *,
    daemon_pid: int,
    my_uid: int,
    job_pgid: int,
    job_start_ticks: int,
    job_token: str,
    allow_external_busy: bool = False,
    proc_root: Path = Path("/proc"),
) -> list[tuple[int, int]]:
    """Scan same-UID /proc entries for job members & escaped grandchildren.

    Returns list of (pid, start_ticks) snapshots verified strictly under my_uid.
    """
    matches: list[tuple[int, int]] = []
    entries = list(proc_root.iterdir())

    for entry in entries:
        name = entry.name
        if not name.isdigit():
            continue
        pid = int(name)
        if pid == daemon_pid or pid <= 1:
            continue
        try:
            st = os.stat(entry)
        except (FileNotFoundError, ProcessLookupError):
            continue
        if st.st_uid != my_uid:
            continue

        parsed = read_proc_stat(pid, proc_root=proc_root)
        if parsed is None:
            continue
        p_state, _, p_pgid, p_ticks = parsed
        if p_state in ("Z", "X", "x") or (not allow_external_busy and p_ticks < job_start_ticks):
            continue

        pgid_match = not allow_external_busy and p_pgid == job_pgid and p_ticks >= job_start_ticks
        if pgid_match or read_proc_environ_token(pid, proc_root=proc_root) == job_token:
            matches.append((pid, p_ticks))
    return matches


def parse_proc_net_tcp_listening_ports(text: str) -> set[int]:
    """Parse /proc/net/tcp or /proc/net/tcp6 content and return ports in TCP_LISTEN (0A)."""
    ports: set[int] = set()
    for line in text.splitlines()[1:]:
        parts = line.split()
        if len(parts) < 4:
            continue
        if parts[3].upper() != "0A":
            continue
        local_addr = parts[1]
        colon = local_addr.rfind(":")
        if colon < 0:
            continue
        try:
            ports.add(int(local_addr[colon + 1 :], 16))
        except ValueError as exc:
            _log_warn(f"proc_port_invalid: {type(exc).__name__}")
            continue
    return ports


def check_listening_ports_from_proc(
    ports: tuple[int, ...] | list[int],
    *,
    proc_net_dir: Path = Path("/proc/net"),
) -> tuple[int, ...]:
    """Return subset of `ports` currently listening in /proc/net/tcp and /proc/net/tcp6."""
    if not ports:
        return ()
    target_set = {int(p) for p in ports}
    listening: set[int] = set()
    for fname in ("tcp", "tcp6"):
        fpath = proc_net_dir / fname
        try:
            if fpath.is_file():
                listening |= parse_proc_net_tcp_listening_ports(
                    fpath.read_text(encoding="utf-8", errors="replace")
                )
        except TimeoutError:
            raise
        except OSError as exc:
            _log_warn(f"proc_ports_read_failed: {type(exc).__name__}")
            continue
    return tuple(sorted(target_set & listening))


def _skip_utf8_continuations(data: bytes) -> tuple[bytes, int]:
    """Skip up to 3 leading UTF-8 continuation bytes (0x80..0xBF) for clean character alignment."""
    skipped = 0
    limit = min(3, len(data))
    while skipped < limit and (data[skipped] & 0xC0) == 0x80:
        skipped += 1
    return data[skipped:], skipped


def _trim_incomplete_utf8_tail(data: bytes) -> bytes:
    """Drop incomplete trailing UTF-8 multibyte sequence when slicing head preview."""
    if not data:
        return data
    n = len(data)
    # Walk back up to 3 bytes looking for a leading byte whose sequence is cut short
    for back in range(1, min(4, n) + 1):
        b = data[n - back]
        if (b & 0x80) == 0:
            return data
        if (b & 0xC0) == 0xC0:
            if (b & 0xE0) == 0xC0:
                need = 2
            elif (b & 0xF0) == 0xE0:
                need = 3
            elif (b & 0xF8) == 0xF0:
                need = 4
            else:
                return data
            if back < need:
                return data[: n - back]
            return data
    return data


def fold_repeated_lines(text: str) -> str:
    """Collapse >2 consecutive identical lines into `... (repeated N times)`."""
    if not text:
        return text
    lines = text.splitlines(keepends=True)
    if len(lines) <= 2:
        return text
    out: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        cur = lines[i]
        cur_stripped = cur.rstrip("\r\n")
        j = i + 1
        while j < n and lines[j].rstrip("\r\n") == cur_stripped:
            j += 1
        run_len = j - i
        if run_len > 2:
            out.append(cur)
            ending = "\n" if cur.endswith("\n") else ""
            out.append(f"... (repeated {run_len - 1} times){ending}")
        else:
            out.extend(lines[i:j])
        i = j
    return "".join(out)


def _utf8_chunk_prefix(text: str, max_bytes: int) -> tuple[bytes, int]:
    """Return (encoded_bytes <= max_bytes, consumed_chars) aligned strictly on UTF-8 codepoints."""
    if not text or max_bytes <= 0:
        return b"", 0
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return raw, len(text)
    cut = max_bytes
    while cut > 0 and (raw[cut] & 0xC0) == 0x80:
        cut -= 1
    if cut == 0:
        # Single character larger than max_bytes (impossible for PIPE_BUF>=4, guard anyway)
        first = text[0].encode("utf-8")
        return first, 1
    chunk = raw[:cut]
    return chunk, len(chunk.decode("utf-8"))


def _output_json_bytes(text: str) -> int:
    return len(json.dumps(text, ensure_ascii=False).encode("utf-8")) - 2


def _decode_output_chunk(raw: bytes, max_bytes: int, *, final: bool) -> tuple[str, int]:
    clean = raw if final else _trim_incomplete_utf8_tail(raw)
    if not clean and len(raw) >= 4:
        clean = raw
    text = clean.decode("utf-8", errors="replace")
    if _output_json_bytes(text) > max_bytes:
        # Find a byte-aligned prefix whose JSON representation fits the stream budget.
        lo, hi = max_bytes // 6, len(clean)
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            prefix = _trim_incomplete_utf8_tail(raw[:mid])
            if _output_json_bytes(prefix.decode("utf-8", errors="replace")) <= max_bytes:
                lo = mid
            else:
                hi = mid
        clean = _trim_incomplete_utf8_tail(raw[:lo])
        text = clean.decode("utf-8", errors="replace")
    return text, len(clean)


def _get_rss_kb() -> int:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return int(parts[1])
    except TimeoutError:
        raise
    except OSError as exc:
        _log_warn(f"proc_rss_read_failed: {type(exc).__name__}")
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(usage // 1024) if sys.platform == "darwin" else int(usage)
    except TimeoutError:
        raise
    except (ImportError, OSError, ValueError) as exc:
        _log_warn(f"resource_usage_failed: {type(exc).__name__}")
        return 0


def _try_enable_subreaper() -> bool:
    if not sys.platform.startswith("linux"):
        return False
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        rc = libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0)
        return rc == 0
    except TimeoutError:
        raise
    except OSError as exc:
        _log_warn(f"subreaper_enable_failed: {type(exc).__name__}")
        return False


# ---------------------------------------------------------------------------
# UDS framing protocol (4B uint32 BE length + UTF-8 JSON, max 4 MiB)
# ---------------------------------------------------------------------------
def encode_uds_frame(obj: dict[str, Any]) -> bytes:
    """Encode JSON object as 4B uint32 BE length-prefixed UDS frame."""
    body = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(body) > UDS_MAX_FRAME_BYTES:
        raise ValueError(f"UDS frame too large: {len(body)} > {UDS_MAX_FRAME_BYTES}")
    return _UDS_HEADER.pack(len(body)) + body


def _recv_exact(sock: socket.socket, count: int) -> bytes:
    buf = bytearray()
    while len(buf) < count:
        chunk = sock.recv(count - len(buf))
        if not chunk:
            raise EOFError("Unexpected EOF reading UDS frame")
        buf.extend(chunk)
    return bytes(buf)


def decode_uds_frame_from_sock(sock: socket.socket) -> dict[str, Any]:
    """Read one 4B BE length-prefixed JSON frame from a blocking socket."""
    hdr = _recv_exact(sock, 4)
    (length,) = _UDS_HEADER.unpack(hdr)
    if length > UDS_MAX_FRAME_BYTES:
        raise ValueError(f"UDS frame exceeds limit: {length}")
    raw = _recv_exact(sock, length)
    parsed = json.loads(raw.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("UDS frame payload must be a JSON object")
    return parsed


@contextlib.contextmanager
def _socket_address(path: Path) -> Iterator[str]:
    if not sys.platform.startswith("linux") or len(os.fsencode(path)) < 108:
        yield str(path)
        return
    # Match rpc_worker for long paths while keeping the socket in the runtime directory.
    fd = os.open(path.parent, os.O_PATH | os.O_DIRECTORY)
    try:
        yield f"/proc/self/fd/{fd}/{path.name}"
    finally:
        os.close(fd)


def uds_call(sock_path: Path | str, payload: dict[str, Any], *, timeout_s: float = 30.0) -> dict[str, Any]:
    """Perform a single synchronous request/response round-trip over daemon.sock."""
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(timeout_s)
    try:
        with _socket_address(Path(sock_path)) as address:
            sock.connect(address)
        sock.sendall(encode_uds_frame(payload))
        return decode_uds_frame_from_sock(sock)
    finally:
        sock.close()


# ---------------------------------------------------------------------------
# FastLane 256 KiB in-memory ring & Persistent-handle 256 MiB CappedLog
# ---------------------------------------------------------------------------
class _FastRingBuffer:
    """In-memory bounded buffer for FastLane 0-disk-write command capture."""

    __slots__ = ("_chunks", "_cap", "buffered_bytes", "logical_bytes", "overflowed")

    def __init__(self, cap: int = FAST_RING_BYTES) -> None:
        self._chunks: deque[bytes] = deque()
        self._cap = max(1, cap)
        self.buffered_bytes = 0
        self.logical_bytes = 0
        self.overflowed = False

    def append(self, data: bytes) -> bool:
        """Append bytes; return True if total exceeded cap (triggering in-place promotion)."""
        if not data:
            return False
        self.logical_bytes += len(data)
        self._chunks.append(data)
        self.buffered_bytes += len(data)
        if self.logical_bytes > self._cap:
            self.overflowed = True
        return self.overflowed

    def drain_bytes(self) -> bytes:
        data = b"".join(self._chunks)
        self._chunks.clear()
        self.buffered_bytes = 0
        return data

    def peek_bytes(self) -> bytes:
        return b"".join(self._chunks)


class CappedLog:
    """Dual-segment (2 * 128 MiB = 256 MiB default) persistent-handle ring log with honest cursor."""

    __slots__ = (
        "job_dir",
        "stream_name",
        "max_bytes",
        "segment_bytes",
        "active_path",
        "prev_path",
        "ledger_path",
        "_fd",
        "logical_bytes_written",
        "truncated_head_bytes",
        "active_segment_bytes",
        "prev_segment_bytes",
        "_bytes_since_flush",
        "_last_flush_mono",
    )

    def __init__(
        self,
        job_dir: Path,
        stream_name: str,
        *,
        max_bytes: int = CAPPED_LOG_BYTES,
    ) -> None:
        self.job_dir = Path(job_dir)
        self.stream_name = stream_name
        self.max_bytes = max(256, int(max_bytes))
        self.segment_bytes = max(128, self.max_bytes // 2)
        self.active_path = self.job_dir / f"{stream_name}.log"
        self.prev_path = self.job_dir / f"{stream_name}.log.prev"
        self.ledger_path = self.job_dir / "logs.json"
        self._fd: int | None = None
        self.logical_bytes_written = 0
        self.truncated_head_bytes = 0
        self.active_segment_bytes = 0
        self.prev_segment_bytes = 0
        self._bytes_since_flush = 0
        self._last_flush_mono = time.monotonic()

    def open_writer(self) -> None:
        if self._fd is not None:
            return
        self.job_dir.mkdir(parents=True, exist_ok=True)
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
        if hasattr(os, "O_CLOEXEC"):
            flags |= os.O_CLOEXEC
        self._fd = os.open(self.active_path, flags, 0o600)

    def _rotate_segment(self) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
        # Old prev_segment is permanently dropped -> advance truncated_head_bytes honestly
        if self.prev_segment_bytes > 0:
            self.truncated_head_bytes += self.prev_segment_bytes
        if self.active_path.exists():
            os.replace(self.active_path, self.prev_path)
            self.prev_segment_bytes = self.active_segment_bytes
        else:
            self.prev_segment_bytes = 0
        self.active_segment_bytes = 0
        self.open_writer()

    def append(self, data: bytes) -> None:
        """Append bytes using persistent open FD (0 open/flock/stat/close on steady-state writes)."""
        if not data:
            return
        if self._fd is None:
            self.open_writer()
        assert self._fd is not None

        view = memoryview(data)
        offset = 0
        total = len(view)
        rotated = False
        while offset < total:
            space = self.segment_bytes - self.active_segment_bytes
            if space <= 0:
                self._rotate_segment()
                rotated = True
                space = self.segment_bytes
            take = min(space, total - offset)
            chunk = view[offset : offset + take]
            written = 0
            while written < take:
                n = os.write(self._fd, chunk[written:])
                if n <= 0:
                    break
                written += n
            self.active_segment_bytes += written
            self.logical_bytes_written += written
            self._bytes_since_flush += written
            offset += written

        now = time.monotonic()
        if (
            rotated
            or self._bytes_since_flush >= _LOGS_FLUSH_BYTES
            or (now - self._last_flush_mono) >= _LOGS_FLUSH_INTERVAL_S
        ):
            self.flush_ledger()

    def ledger_snapshot(self) -> dict[str, int]:
        return {
            "logical_bytes_written": self.logical_bytes_written,
            "truncated_head_bytes": self.truncated_head_bytes,
            "active_segment_bytes": self.active_segment_bytes,
            "prev_segment_bytes": self.prev_segment_bytes,
        }

    def flush_ledger(self, *, peer: CappedLog | None = None) -> None:
        self._bytes_since_flush = 0
        self._last_flush_mono = time.monotonic()
        existing: dict[str, Any] = {}
        if self.ledger_path.is_file():
            try:
                loaded = json.loads(self.ledger_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    existing = loaded
            except TimeoutError:
                raise
            except (OSError, json.JSONDecodeError) as exc:
                _log_warn(f"ledger read failed ({self.ledger_path}): {type(exc).__name__}: {exc}")
                existing = {}
        existing[self.stream_name] = self.ledger_snapshot()
        if peer is not None:
            existing[peer.stream_name] = peer.ledger_snapshot()
        try:
            _atomic_write_text(
                self.ledger_path,
                json.dumps(existing, separators=(",", ":")) + "\n",
                mode=0o600,
            )
        except TimeoutError:
            raise
        except OSError as exc:
            _log_warn(f"log_ledger_write_failed: {type(exc).__name__}")
            return

    def close(self) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            except TimeoutError:
                raise
            except OSError as exc:
                _log_warn(f"job_log_close_failed: {type(exc).__name__}")
            self._fd = None

    def _read_logical_slice(self, start: int, end: int) -> bytes:
        """Read bytes in logical offset interval [start, end) across prev + active segments."""
        if end <= start:
            return b""
        retained_start = self.truncated_head_bytes
        prev_start = retained_start
        prev_end = prev_start + self.prev_segment_bytes
        act_start = prev_end
        act_end = act_start + self.active_segment_bytes

        lo = max(start, retained_start)
        hi = min(end, act_end)
        if hi <= lo:
            return b""

        chunks: list[bytes] = []
        if lo < prev_end and self.prev_path.is_file():
            seg_lo = lo - prev_start
            seg_hi = min(hi, prev_end) - prev_start
            if seg_hi > seg_lo:
                with self.prev_path.open("rb") as fh:
                    fh.seek(seg_lo)
                    chunks.append(fh.read(seg_hi - seg_lo))

        if hi > act_start and self.active_path.is_file():
            seg_lo = max(lo, act_start) - act_start
            seg_hi = hi - act_start
            if seg_hi > seg_lo:
                with self.active_path.open("rb") as fh:
                    fh.seek(seg_lo)
                    chunks.append(fh.read(seg_hi - seg_lo))
        return b"".join(chunks)

    def read_from_cursor(
        self,
        cursor: int,
        *,
        max_bytes: int = 256 * 1024,
        stream_eof: bool = False,
    ) -> tuple[str, int, bool, int]:
        """Read incrementally from logical `cursor`.

        Returns (text, next_cursor, truncated, truncated_head_bytes).
        """
        clamped = max(0, int(cursor))
        truncated = False
        if clamped < self.truncated_head_bytes:
            clamped = self.truncated_head_bytes
            truncated = True
        if clamped >= self.logical_bytes_written:
            return "", self.logical_bytes_written, truncated, self.truncated_head_bytes

        raw = self._read_logical_slice(clamped, min(self.logical_bytes_written, clamped + max_bytes))
        skipped = 0
        if truncated and raw:
            raw, skipped = _skip_utf8_continuations(raw)
        at_final_end = stream_eof and (clamped + skipped + len(raw) >= self.logical_bytes_written)
        text, consumed = _decode_output_chunk(raw, max_bytes, final=at_final_end)
        next_cursor = clamped + skipped + consumed
        return (
            text,
            next_cursor,
            truncated,
            self.truncated_head_bytes,
        )

    def read_preview(
        self,
        *,
        head_bytes: int = PREVIEW_HEAD_BYTES,
        tail_bytes: int = PREVIEW_TAIL_BYTES,
        full: bool = False,
        tail_lines: int | None = None,
    ) -> tuple[str, int, bool, int, int]:
        """Read bounded head+tail collapsed preview (or full/tail_lines).

        Returns (text, next_cursor, truncated, truncated_head_bytes, preview_omitted_bytes).
        """
        retained_start = self.truncated_head_bytes
        total_end = self.logical_bytes_written
        retained_len = max(0, total_end - retained_start)
        if retained_len == 0:
            return "", total_end, self.truncated_head_bytes > 0, self.truncated_head_bytes, 0

        if full or retained_len <= (head_bytes + tail_bytes):
            raw = self._read_logical_slice(retained_start, total_end)
            if self.truncated_head_bytes > 0:
                raw, _ = _skip_utf8_continuations(raw)
            text = raw.decode("utf-8", errors="replace")
            if tail_lines is not None and tail_lines > 0:
                lines = text.splitlines(keepends=True)
                text = "".join(lines[-tail_lines:])
            elif not full:
                text = fold_repeated_lines(text)
            return text, total_end, self.truncated_head_bytes > 0, self.truncated_head_bytes, 0

        if tail_lines is not None and tail_lines > 0:
            scan_start = max(retained_start, total_end - head_bytes - tail_bytes)
            raw_tail = self._read_logical_slice(scan_start, total_end)
            if scan_start > 0:
                raw_tail, _ = _skip_utf8_continuations(raw_tail)
            lines = raw_tail.decode("utf-8", errors="replace").splitlines(keepends=True)
            omitted = max(0, scan_start - retained_start)
            text = "".join(lines[-tail_lines:])
            return (
                text,
                total_end,
                (self.truncated_head_bytes > 0) or (omitted > 0),
                self.truncated_head_bytes,
                omitted,
            )

        head_raw = self._read_logical_slice(retained_start, retained_start + head_bytes)
        if self.truncated_head_bytes > 0:
            head_raw, _ = _skip_utf8_continuations(head_raw)
        head_raw = _trim_incomplete_utf8_tail(head_raw)

        tail_start = total_end - tail_bytes
        tail_raw = self._read_logical_slice(tail_start, total_end)
        tail_raw, _ = _skip_utf8_continuations(tail_raw)

        omitted = max(0, tail_start - (retained_start + len(head_raw)))
        head_text = fold_repeated_lines(head_raw.decode("utf-8", errors="replace"))
        tail_text = fold_repeated_lines(tail_raw.decode("utf-8", errors="replace"))
        combined = f"{head_text}\n... ({omitted} bytes omitted) ...\n{tail_text}"
        return combined, total_end, True, self.truncated_head_bytes, omitted


def _read_job_stream(
    log: CappedLog | None,
    ring: _FastRingBuffer,
    *,
    cursor: int,
    max_bytes: int,
    preview: bool,
    tail_lines: int | None,
    stream_done: bool,
) -> tuple[str, int, bool, int, int]:
    if log is None:
        data = ring.peek_bytes()
        if not data:
            return "", ring.logical_bytes, False, 0, 0
        start = min(cursor, ring.logical_bytes)
        raw = data[start:start + max_bytes]
        skipped = 0
        if start:
            raw, skipped = _skip_utf8_continuations(raw)
        text, consumed = _decode_output_chunk(
            raw, max_bytes, final=stream_done and start + skipped + len(raw) >= len(data)
        )
        end = start + skipped + consumed
        return text, end, end < ring.logical_bytes, 0, 0
    if not preview or max_bytes <= 64:
        text, end, truncated, head = log.read_from_cursor(
            cursor, max_bytes=max_bytes, stream_eof=stream_done
        )
        return text, end, truncated or end < log.logical_bytes_written, head, 0

    # Leave room for the omission marker inside each stream's share of the reply.
    data_bytes = max(0, max_bytes - 64)
    while True:
        head_bytes = data_bytes // 3
        text, end, truncated, head, omitted = log.read_preview(
            head_bytes=head_bytes, tail_bytes=data_bytes - head_bytes, tail_lines=tail_lines
        )
        size = _output_json_bytes(text)
        if size <= max_bytes:
            return text, end, truncated, head, omitted
        data_bytes = data_bytes * (max_bytes - 64) // size


# ---------------------------------------------------------------------------
# Managed job & UDS client connection records
# ---------------------------------------------------------------------------
@dataclass
class _ClientConn:
    sock: socket.socket
    recv_buf: bytearray = field(default_factory=bytearray)
    expected_len: int | None = None
    parked: bool = False
    closed: bool = False


@dataclass
class _Waiter:
    conn: _ClientConn
    job_id: str
    kind: str  # "fast" | "wait_event" | "stop"
    deadline_mono: float
    cursor: int | None = None
    stderr_cursor: int | None = None
    tail_lines: int | None = None
    filter_pattern: str | None = None
    full: bool = False
    until_exit: bool = False


@dataclass
class _ManagedJob:
    job_id: str
    command: str
    cwd: str
    yield_ms: int
    timeout_ms: int | None
    tty: bool
    interactive: bool
    runtime_env_file: str | None
    extra_env: list[tuple[str, str]]
    max_log_bytes: int
    gated: bool
    gate_deadline_mono: float | None
    lease_attachment: dict[str, Any] | None
    exit_hooks: list[dict[str, Any]]
    description: str | None
    target_key: str
    container_name: str | None = None
    container_id: str | None = None
    container_cwd: str | None = None

    state: str = "running"
    pid: int | None = None
    pgid: int | None = None
    start_ticks: int | None = None
    boot_id: str = ""
    job_token: str = ""
    promoted_to_disk: bool = False
    has_stdin_fifo: bool = False
    job_dir: Path | None = None
    lock_path: Path | None = None
    lock_fd: int | None = None

    stdout_fd: int | None = None
    stderr_fd: int | None = None
    stdin_fd: int | None = None
    fifo_read_fd: int | None = None
    stdin_buf: bytearray = field(default_factory=bytearray)
    stdin_eof_deferred: bool = False

    fast_stdout: _FastRingBuffer = field(default_factory=_FastRingBuffer)
    fast_stderr: _FastRingBuffer = field(default_factory=_FastRingBuffer)
    stdout_log: CappedLog | None = None
    stderr_log: CappedLog | None = None

    started_at: float | None = None
    finished_at: float | None = None
    exit_code: int | None = None
    yield_deadline_mono: float | None = None
    hard_timeout_mono: float | None = None
    stop_grace_deadline_mono: float | None = None
    stop_drain_deadline_mono: float | None = None
    stop_sigkill_sent: bool = False
    last_heartbeat_mono: float = 0.0
    main_exited: bool = False
    drained: bool = False
    drained_clean: bool = True
    drain_observation_error: str | None = None
    exit_hooks_pending: bool = False
    exit_hooks_receipt: dict[str, Any] | None = None
    lease_error: str | None = None
    lease_heartbeat_error: str | None = None
    dfx_dir: str | None = None

    def stdout_logical_bytes(self) -> int:
        if self.stdout_log is not None:
            return self.stdout_log.logical_bytes_written
        return self.fast_stdout.logical_bytes

    def stderr_logical_bytes(self) -> int:
        if self.stderr_log is not None:
            return self.stderr_log.logical_bytes_written
        return self.fast_stderr.logical_bytes

    def stdout_truncated_head_bytes(self) -> int:
        return self.stdout_log.truncated_head_bytes if self.stdout_log is not None else 0

    def stderr_truncated_head_bytes(self) -> int:
        return self.stderr_log.truncated_head_bytes if self.stderr_log is not None else 0

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "target_key": self.target_key,
            "state": self.state,
            "exit_code": self.exit_code,
            "pid": self.pid,
            "start_ticks": self.start_ticks,
            "boot_id": self.boot_id or None,
            "job_token": self.job_token or None,
            "promoted_to_disk": self.promoted_to_disk,
            "tty": self.tty,
            "has_stdin_fifo": self.has_stdin_fifo,
            "stdout_logical_bytes": self.stdout_logical_bytes(),
            "stderr_logical_bytes": self.stderr_logical_bytes(),
            "stdout_truncated_head_bytes": self.stdout_truncated_head_bytes(),
            "stderr_truncated_head_bytes": self.stderr_truncated_head_bytes(),
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "stale_warning": None,
            "exit_hooks_pending": self.exit_hooks_pending,
            "exit_hooks_receipt": self.exit_hooks_receipt,
            "drained": self.drained,
            "drained_clean": self.drained_clean,
            "lease_error": self.lease_error,
            "lease_heartbeat_error": self.lease_heartbeat_error,
            "dfx_dir": self.dfx_dir,
        }


def _job_dfx_dir(job: _ManagedJob, env: dict[str, str]) -> str | None:
    cwd = Path(job.container_cwd or job.cwd)
    if configured := env.get("MINDIE_DFX_DIR"):
        return os.path.normpath(cwd / Path(configured).expanduser())

    # Infer the default only for a direct Sim or Profiler invocation.
    try:
        lexer = shlex.shlex(job.command, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        argv = list(lexer)
    except ValueError as exc:
        _log_warn(f"job_command_parse_failed: {type(exc).__name__}")
        return None
    if any(token and all(char in "();<>|&" for char in token) for token in argv):
        return None
    if argv[:1] == ["exec"]:
        argv = argv[1:]
    if len(argv) < 2:
        return None
    if Path(argv[0]).name in {"mindie", "mindie-agent"}:
        domain, *args = argv[1:]
    elif argv[1:2] == ["-m"] and len(argv) >= 3:
        domain = argv[2].removeprefix("mindie_agent.")
        args = argv[3:]
    else:
        return None
    if domain not in {"sim", "profiler", "prof"}:
        return None
    args = args[:args.index("--")] if "--" in args else args
    paths = {}
    for index, token in enumerate(args):
        option, equals, value = token.partition("=")
        if option == "-o":
            option = "--output"
        if option in {"--dfx-dir", "--out-dir", "--output", "--output-jsonl", "--checkpoint-jsonl", "--xlsx", "--trace"}:
            paths[option] = value if equals else "".join(args[index + 1 : index + 2])
    if explicit := paths.get("--dfx-dir"):
        return os.path.normpath(cwd / Path(explicit).expanduser())
    if out_dir := paths.get("--out-dir"):
        return os.path.normpath(cwd / Path(out_dir).expanduser() / ".mindie_dfx")
    for option in ("--output", "--output-jsonl", "--checkpoint-jsonl", "--xlsx", "--trace"):
        if output := paths.get(option):
            return os.path.normpath(cwd / Path(output).expanduser().parent / ".mindie_dfx")
    return None


# ---------------------------------------------------------------------------
# POSIX child launcher (os.fork + os.execvpe, zero subprocess.Popen)
# ---------------------------------------------------------------------------
def _spawn_posix_command(
    argv: list[str],
    *,
    cwd: str,
    env: dict[str, str],
    use_pty: bool,
    open_stdin_pipe: bool,
) -> tuple[int, int, int | None, int | None]:
    """Fork and exec a child in its own session; return (pid, stdout_fd, stderr_fd, stdin_fd)."""
    if use_pty:
        master_fd, slave_fd = pty.openpty()
        try:
            fcntl.ioctl(slave_fd, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 80, 0, 0))
        except TimeoutError:
            raise
        except OSError as exc:
            _log_warn(f"container_signal_failed: {type(exc).__name__}")
        pid = os.fork()
        if pid == 0:
            try:
                os.close(master_fd)
                os.setsid()
                with contextlib.suppress(OSError):
                    fcntl.ioctl(slave_fd, termios.TIOCSCTTY, 0)
                os.dup2(slave_fd, 0)
                os.dup2(slave_fd, 1)
                os.dup2(slave_fd, 2)
                if slave_fd > 2:
                    os.close(slave_fd)
                with contextlib.suppress(OSError):
                    os.tcsetpgrp(0, os.getpgrp())
                os.chdir(cwd)
                os.execvpe(argv[0], argv, env)
            except BaseException:
                os._exit(127)
        os.close(slave_fd)
        os.set_blocking(master_fd, False)
        return (pid, master_fd, None, master_fd)

    out_r, out_w = os.pipe()
    err_r, err_w = os.pipe()
    in_r: int | None = None
    in_w: int | None = None
    if open_stdin_pipe:
        in_r, in_w = os.pipe()

    pid = os.fork()
    if pid == 0:
        try:
            os.setsid()
            os.close(out_r)
            os.close(err_r)
            if in_w is not None:
                os.close(in_w)
            if in_r is not None:
                os.dup2(in_r, 0)
                os.close(in_r)
            else:
                devnull = os.open(os.devnull, os.O_RDONLY)
                os.dup2(devnull, 0)
                if devnull > 2:
                    os.close(devnull)
            os.dup2(out_w, 1)
            os.dup2(err_w, 2)
            os.close(out_w)
            os.close(err_w)
            os.chdir(cwd)
            os.execvpe(argv[0], argv, env)
        except BaseException:
            os._exit(127)

    os.close(out_w)
    os.close(err_w)
    if in_r is not None:
        os.close(in_r)
    os.set_blocking(out_r, False)
    os.set_blocking(err_r, False)
    if in_w is not None:
        os.set_blocking(in_w, False)
    return (pid, out_r, err_r, in_w)


def _run_short_helper_split_posix(
    argv: list[str],
    *,
    timeout_s: float,
    stdin_bytes: bytes | None = None,
    max_capture_bytes: int = 65536,
    max_stderr_bytes: int = 65536,
    wait_helper_pid: Callable[[int], int | None] | None = None,
) -> tuple[int, str, str]:
    """Run a short helper via posix_spawn (or fork fallback), keeping stdout and stderr strictly separate."""
    exec_env = dict(os.environ)
    exec_path = argv[0] if os.path.sep in argv[0] else (shutil.which(argv[0], path=exec_env.get("PATH")) or argv[0])
    out_r, out_w = os.pipe()
    try:
        err_r, err_w = os.pipe()
    except BaseException:
        os.close(out_r)
        os.close(out_w)
        raise
    in_r: int | None = None
    in_w: int | None = None
    if stdin_bytes is not None:
        try:
            in_r, in_w = os.pipe()
        except BaseException:
            os.close(out_r)
            os.close(out_w)
            os.close(err_r)
            os.close(err_w)
            raise

    def _close_spawn_fds() -> None:
        for fd in (out_r, out_w, err_r, err_w, in_r, in_w):
            if fd is not None:
                with contextlib.suppress(OSError):
                    os.close(fd)

    if hasattr(os, "posix_spawn"):
        file_actions: list[tuple[Any, ...]] = [
            (os.POSIX_SPAWN_CLOSE, out_r),
            (os.POSIX_SPAWN_CLOSE, err_r),
        ]
        if in_w is not None:
            file_actions.append((os.POSIX_SPAWN_CLOSE, in_w))
        if in_r is not None:
            if in_r != 0:
                file_actions.append((os.POSIX_SPAWN_DUP2, in_r, 0))
            if in_r > 2:
                file_actions.append((os.POSIX_SPAWN_CLOSE, in_r))
        else:
            file_actions.append((os.POSIX_SPAWN_OPEN, 0, os.devnull, os.O_RDONLY, 0))
        if out_w != 1:
            file_actions.append((os.POSIX_SPAWN_DUP2, out_w, 1))
        if err_w != 2:
            file_actions.append((os.POSIX_SPAWN_DUP2, err_w, 2))
        if out_w > 2:
            file_actions.append((os.POSIX_SPAWN_CLOSE, out_w))
        if err_w > 2:
            file_actions.append((os.POSIX_SPAWN_CLOSE, err_w))
        try:
            pid = os.posix_spawn(
                exec_path,
                argv,
                exec_env,
                file_actions=file_actions,
                setpgroup=0,
            )
        except BaseException:
            _close_spawn_fds()
            raise
    else:
        try:
            pid = os.fork()
        except BaseException:
            _close_spawn_fds()
            raise
        if pid == 0:
            try:
                os.setsid()
                os.close(out_r)
                os.close(err_r)
                if in_w is not None:
                    os.close(in_w)
                if in_r is not None:
                    if in_r != 0:
                        os.dup2(in_r, 0)
                    if in_r > 2:
                        os.close(in_r)
                else:
                    devnull = os.open(os.devnull, os.O_RDONLY)
                    if devnull != 0:
                        os.dup2(devnull, 0)
                    if devnull > 2:
                        os.close(devnull)
                if out_w != 1:
                    os.dup2(out_w, 1)
                if err_w != 2:
                    os.dup2(err_w, 2)
                if out_w > 2:
                    os.close(out_w)
                if err_w > 2:
                    os.close(err_w)
                os.execve(exec_path, argv, exec_env)
            except BaseException:
                os._exit(127)

    os.close(out_w)
    os.close(err_w)
    if in_r is not None:
        os.close(in_r)
    if in_w is not None:
        try:
            assert stdin_bytes is not None
            view = memoryview(stdin_bytes)
            off = 0
            while off < len(view):
                n = os.write(in_w, view[off:])
                if n <= 0:
                    break
                off += n
        except TimeoutError:
            raise
        except OSError as exc:
            _log_warn(f"short helper stdin write interrupted for {argv[0]}: {exc}")
        finally:
            with contextlib.suppress(OSError):
                os.close(in_w)
    os.set_blocking(out_r, False)
    os.set_blocking(err_r, False)
    deadline = time.monotonic() + max(0.1, timeout_s)
    out_buf = bytearray()
    err_buf = bytearray()
    sel = selectors.DefaultSelector()
    sel.register(out_r, selectors.EVENT_READ, data="out")
    sel.register(err_r, selectors.EVENT_READ, data="err")
    rc: int | None = None
    out_eof = False
    err_eof = False
    out_truncated = False

    def _default_wait_pid(target_pid: int) -> int | None:
        wpid, status = os.waitpid(target_pid, os.WNOHANG)
        return status if wpid == target_pid else None

    wait_fn = wait_helper_pid or _default_wait_pid
    try:
        while rc is None or not out_eof or not err_eof:
            if rc is None:
                try:
                    status = wait_fn(pid)
                except ChildProcessError as exc:
                    raise _HelperExitUnconfirmed(
                        f"Wait status unavailable for helper {argv[0]}"
                    ) from exc
                if status is not None:
                    rc = os.waitstatus_to_exitcode(status)
            if rc is not None and out_eof and err_eof:
                break
            rem = deadline - time.monotonic()
            if rem <= 0:
                if rc is None:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(pid, signal.SIGKILL)
                    reap_deadline = time.monotonic() + 1.0
                    while time.monotonic() < reap_deadline:
                        try:
                            if wait_fn(pid) is not None:
                                break
                        except ChildProcessError:
                            break
                        time.sleep(0.01)
                raise _HelperExitUnconfirmed(f"Helper did not complete before its deadline: {argv[0]}")
            if out_eof and err_eof:
                time.sleep(min(0.01, rem))
                continue
            for key, _ in sel.select(timeout=min(0.05, rem)):
                fd = key.fileobj
                assert isinstance(fd, int)
                try:
                    chunk = os.read(fd, 8192)
                except BlockingIOError:
                    continue
                if key.data == "out":
                    if not chunk:
                        out_eof = True
                        sel.unregister(out_r)
                    else:
                        space = max_capture_bytes - len(out_buf)
                        if space > 0:
                            out_buf.extend(chunk[:space])
                        out_truncated |= len(chunk) > space
                else:
                    if not chunk:
                        err_eof = True
                        sel.unregister(err_r)
                    else:
                        space = max_stderr_bytes - len(err_buf)
                        if space > 0:
                            err_buf.extend(chunk[:space])
    finally:
        sel.close()
        os.close(out_r)
        os.close(err_r)
    if out_truncated:
        raise _HelperExitUnconfirmed(f"Helper output exceeded {max_capture_bytes} bytes: {argv[0]}")
    assert rc is not None
    return (
        rc,
        out_buf.decode("utf-8", errors="replace").strip(),
        err_buf.decode("utf-8", errors="replace").strip(),
    )


def _run_short_helper_posix(
    argv: list[str],
    *,
    timeout_s: float,
    stdin_bytes: bytes | None = None,
    max_capture_bytes: int = 65536,
    wait_helper_pid: Callable[[int], int | None] | None = None,
) -> tuple[int, str]:
    """Run a short helper script via os.posix_spawn (or os.fork fallback) with hard timeout."""
    rc, out, err = _run_short_helper_split_posix(
        argv,
        timeout_s=timeout_s,
        stdin_bytes=stdin_bytes,
        max_capture_bytes=max_capture_bytes,
        wait_helper_pid=wait_helper_pid,
    )
    if out and err:
        return (rc, f"{out}\n{err}")
    return (rc, out or err)


_DAEMON_CAPABILITIES: tuple[str, ...] = (
    "lease_gate",
    "stderr_cursor",
    "container_dispatch",
    "fail_closed_observation",
    "helper_split_streams",
    "fenced_release_receipts",
    "wait_until_exit",
)


def _stat_sig(path: Path) -> tuple[int, int, int]:
    st = os.stat(path)
    return (st.st_ino, st.st_size, st.st_mtime_ns)


def _compute_script_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

_CONTAINER_ID_64_RE = re.compile(r"^[0-9a-fA-F]{64}$")

_LEASE_REJECTION_CODES: frozenset[str] = frozenset(
    {
        "fence_mismatch",
        "lease_expired",
        "epoch_mismatch",
        "device_mismatch",
        "lease_not_found",
        "protocol_version_unsupported",
        "anchor_already_live",
    }
)


def _is_valid_container_id_64(cid: str | None) -> bool:
    return bool(cid and _CONTAINER_ID_64_RE.match(cid))


def _resolve_container_ref_posix(
    container_id: str | None,
    container_name: str | None,
) -> tuple[str | None, str | None]:
    """Resolve and verify a host-side Docker container reference before workload launch."""
    if _is_valid_container_id_64(container_id):
        return (str(container_id), None)
    target = (container_name or container_id or "").strip()
    if not target:
        return (None, None)
    try:
        rc, out, err = _run_short_helper_split_posix(
            ["docker", "inspect", "--format", "{{.Id}} {{.State.Running}}", "--", target],
            timeout_s=5.0,
        )
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        return (None, f"container_inspect_failed:{type(exc).__name__}")
    if rc != 0:
        detail = (err or out)[:160]
        return (None, f"container_inspect_failed:{detail or rc}")
    parts = out.strip().split()
    if len(parts) < 2:
        return (None, "container_inspect_malformed")
    cid, running = parts[0], parts[1].lower() == "true"
    if not _is_valid_container_id_64(cid):
        return (None, "invalid_container_id_64")
    if not running:
        return (None, "container_not_running")
    return (cid, None)


def _scan_container_descendants_posix(container_ref: str, job_token: str) -> list[int]:
    """Return live in-container PIDs carrying REMOTE_DEV_JOB_TOKEN=<job_token>."""
    if not container_ref or not job_token:
        raise _ProcessObservationError("Container process scan lacks container identity or job token")
    script = r"""
tok="$1"
[ -r /proc ] && [ -x /proc ] && [ -d "/proc/$$" ] || exit 2
for p in /proc/[0-9]*; do
    pid="${p#/proc/}"
    [ "$pid" = "$$" ] && continue
    if ! env_text=$(tr '\0' '\n' < "$p/environ" 2>/dev/null); then
        [ ! -d "$p" ] && continue
        printf 'cannot read %s/environ\n' "$p" >&2
        exit 2
    fi
    if printf '%s\n' "$env_text" | grep -Fqx "REMOTE_DEV_JOB_TOKEN=$tok"; then
        printf '%s\n' "$pid"
    else
        [ "$?" -eq 1 ] || exit 2
    fi
done
printf '%s\n' scan_complete
"""
    try:
        rc, out, err = _run_short_helper_split_posix(
            ["docker", "exec", container_ref, "/bin/sh", "-c", script, "_", job_token],
            timeout_s=2.0,
        )
    except TimeoutError:
        raise
    except OSError as exc:
        raise _ProcessObservationError(f"Cannot scan container {container_ref}: {exc}") from exc
    lines = out.splitlines()
    if rc != 0 or not lines or lines[-1] != "scan_complete":
        diag = f"{out} [stderr: {err[:240]}]" if err else out
        raise _ProcessObservationError(f"Container {container_ref} scan unconfirmed (exit {rc}): {diag}")
    try:
        if any(not re.fullmatch(r"[0-9]+", line) for line in lines[:-1]):
            raise ValueError("invalid PID record")
        pids = [int(line) for line in lines[:-1]]
        if any(pid <= 0 for pid in pids):
            raise ValueError("PID must be positive")
        return pids
    except ValueError as exc:
        raise _ProcessObservationError(f"Malformed process scan for container {container_ref}: {exc}") from exc


def _signal_container_descendants_posix(container_ref: str, job_token: str, sig_num: int) -> int:
    """Send signal `sig_num` to all in-container PIDs carrying REMOTE_DEV_JOB_TOKEN=<job_token>."""
    if not container_ref or not job_token:
        return 0
    script = (
        "tok=\"$1\"; sig=\"$2\"; cnt=0; "
        "for p in /proc/[0-9]*; do "
        "pid=\"${p#/proc/}\"; "
        "[ \"$pid\" = \"$$\" ] && continue; "
        "[ -r \"$p/environ\" ] || continue; "
        "if tr '\\0' '\\n' < \"$p/environ\" 2>/dev/null | grep -Fqx \"REMOTE_DEV_JOB_TOKEN=$tok\"; then "
        "kill -\"$sig\" \"$pid\" 2>/dev/null && cnt=$((cnt+1)); "
        "fi; "
        "done; "
        "printf '%s\\n' \"$cnt\""
    )
    try:
        rc, out, _ = _run_short_helper_split_posix(
            ["docker", "exec", container_ref, "/bin/sh", "-c", script, "_", job_token, str(int(sig_num))],
            timeout_s=2.0,
        )
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        _log_warn(f"job_state_write_failed: {type(exc).__name__}")
        return 0
    if rc != 0 or not out:
        return 0
    last = out.splitlines()[-1].strip()
    return int(last) if last.isdigit() else 0


def _parse_helper_json(raw_out: str) -> dict[str, Any] | None:
    """Strictly parse a JSON object emitted by host_queue_script (returns None on non-JSON)."""
    text = raw_out.strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
        return None
    except json.JSONDecodeError as exc:
        candidates = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("{")]
        if not candidates:
            _log_warn(f"host_queue helper output is not valid JSON: {exc}")
            return None
        try:
            parsed = json.loads(candidates[-1])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError as line_exc:
            _log_warn(f"host_queue helper trailing line is not valid JSON: {line_exc}")
            return None


# ---------------------------------------------------------------------------
# SubreaperDaemon single-threaded event loop
# ---------------------------------------------------------------------------
class _DiskJobStateError(ValueError):
    def __init__(self, job_id: str, path: Path, reason: str) -> None:
        super().__init__(f"Cannot load job {job_id!r} from {path}: {reason}")
        self.job_id = job_id
        self.path = path

    def reply(self) -> dict[str, Any]:
        return {
            "ok": False, "error_code": "job_state_corrupt", "error": str(self),
            "job_id": self.job_id, "path": str(self.path),
        }


class SubreaperDaemon:
    """Single-threaded selector-driven subreaper daemon managing remote jobs over UDS."""

    def __init__(
        self,
        *,
        run_dir: Path | None = None,
        jobs_dir: Path | None = None,
        idle_exit_s: float = IDLE_EXIT_S,
    ) -> None:
        self.run_dir = Path(run_dir) if run_dir is not None else default_run_dir()
        self.jobs_dir = Path(jobs_dir) if jobs_dir is not None else default_jobs_dir()
        self.idle_exit_s = max(0.2, float(idle_exit_s))
        self.lock_path = self.run_dir / "daemon.lock"
        self.sock_path = self.run_dir / "daemon.sock"
        self.info_path = self.run_dir / "daemon.json"
        self.uid = os.getuid()
        self.pid_ns = get_pid_namespace_inode()
        self.boot_id = get_boot_id()
        self.pid = os.getpid()
        try:
            parsed_self = read_proc_stat(self.pid) if sys.platform.startswith("linux") else None
        except TimeoutError:
            raise
        except (OSError, _ProcessObservationError) as exc:
            _log_warn(f"Cannot capture subreaper process identity: {exc}")
            parsed_self = None
        self.start_ticks = parsed_self[3] if parsed_self is not None else 0

        self._lock_fd: int | None = None
        self._server_sock: socket.socket | None = None
        self._sel = selectors.DefaultSelector()
        self._sig_r: int | None = None
        self._sig_w: int | None = None
        self._hook_wake_r: int | None = None
        self._hook_wake_w: int | None = None
        self._stop_requested = False

        self._jobs: dict[str, _ManagedJob] = {}
        self._pid_to_job: dict[int, _ManagedJob] = {}
        self._fd_to_stream: dict[int, tuple[_ManagedJob, str]] = {}
        self._clients: dict[int, _ClientConn] = {}
        self._waiters: list[_Waiter] = []
        self._pending_exit_hooks: dict[str, threading.Thread] = {}
        self._hook_results_lock = threading.Lock()
        self._completed_exit_hooks: list[tuple[str, dict[str, Any]]] = []
        self._helper_reap_lock = threading.Lock()
        self._reaped_helper_statuses: dict[int, int] = {}
        self._idle_since: float = time.monotonic()
        script_path = Path(__file__).resolve() if "__file__" in globals() else None
        self._script_path: Path | None = script_path if (script_path is not None and script_path.is_file()) else None
        self.source_sha256: str = _compute_script_sha256(self._script_path) if self._script_path is not None else ""
        self._script_stat_sig: tuple[int, int, int] | None = (
            _stat_sig(self._script_path) if self._script_path is not None else None
        )
        self._last_script_check: float = self._idle_since

    def _acquire_daemon_lock(self) -> bool:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            os.chmod(self.run_dir, 0o700)
        flags = os.O_CREAT | os.O_RDWR
        if hasattr(os, "O_CLOEXEC"):
            flags |= os.O_CLOEXEC
        fd = os.open(self.lock_path, flags, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except TimeoutError:
            raise
        except (BlockingIOError, OSError):
            os.close(fd)
            return False
        self._lock_fd = fd
        return True

    def _setup_signals(self) -> None:
        r_fd, w_fd = os.pipe()
        os.set_blocking(r_fd, False)
        os.set_blocking(w_fd, False)
        self._sig_r = r_fd
        self._sig_w = w_fd
        signal.set_wakeup_fd(w_fd, warn_on_full_buffer=False)

        def _noop_handler(_sig: int, _frame: Any) -> None:
            return

        def _term_handler(_sig: int, _frame: Any) -> None:
            self._stop_requested = True

        signal.signal(signal.SIGCHLD, _noop_handler)
        signal.signal(signal.SIGTERM, _term_handler)
        signal.signal(signal.SIGINT, _term_handler)
        self._sel.register(r_fd, selectors.EVENT_READ, ("signal", None))

    def _setup_hook_wakeup(self) -> None:
        r_fd, w_fd = os.pipe()
        os.set_blocking(r_fd, False)
        os.set_blocking(w_fd, False)
        self._hook_wake_r = r_fd
        self._hook_wake_w = w_fd
        self._sel.register(r_fd, selectors.EVENT_READ, ("hook_wake", None))

    def _drain_hook_wake_pipe(self) -> None:
        if self._hook_wake_r is None:
            return
        while True:
            try:
                data = os.read(self._hook_wake_r, 256)
                if not data:
                    break
            except BlockingIOError:
                break
            except TimeoutError:
                raise
            except OSError:
                break

    def _setup_socket(self) -> None:
        self.sock_path.unlink(missing_ok=True)
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        old_umask = os.umask(0o177)
        try:
            with _socket_address(self.sock_path) as address:
                srv.bind(address)
        finally:
            os.umask(old_umask)
        os.chmod(self.sock_path, 0o600)
        srv.listen(64)
        srv.setblocking(False)
        self._server_sock = srv
        self._sel.register(srv, selectors.EVENT_READ, ("accept", None))

        info = {
            "pid": self.pid,
            "start_ticks": self.start_ticks,
            "boot_id": self.boot_id,
            "uid": self.uid,
            "pid_ns": self.pid_ns,
            "protocol": 2,
            "capabilities": list(_DAEMON_CAPABILITIES),
            "source_sha256": self.source_sha256,
            "started_at": time.time(),
            "subreaper_enabled": _try_enable_subreaper(),
        }
        _atomic_write_text(self.info_path, json.dumps(info, indent=2) + "\n", mode=0o600)

    def serve_forever(self) -> int:
        """Start listening on daemon.sock and run event loop until idle exit or SIGTERM."""
        if not self._acquire_daemon_lock():
            return 0
        self._setup_signals()
        self._setup_hook_wakeup()
        self._setup_socket()
        self._idle_since = time.monotonic()

        try:
            while not self._stop_requested:
                timeout = self._compute_next_timeout()
                try:
                    events = self._sel.select(timeout=timeout)
                except InterruptedError:
                    events = []
                except TimeoutError:
                    raise
                except OSError:
                    break

                for key, mask in events:
                    kind, obj = key.data
                    if kind == "signal":
                        self._drain_signal_pipe()
                    elif kind == "hook_wake":
                        self._drain_hook_wake_pipe()
                        self._drain_completed_exit_hooks()
                    elif kind == "accept":
                        self._accept_clients()
                    elif kind == "client":
                        self._handle_client_readable(obj)
                    elif kind == "job_out":
                        self._handle_job_readable(obj[0], obj[1])
                    elif kind == "job_in" and (mask & selectors.EVENT_WRITE):
                        self._flush_job_stdin(obj)

                self._reap_children()
                self._drain_completed_exit_hooks()
                self._tick_timers()

                if self._is_completely_idle():
                    now_mono = time.monotonic()
                    if self._script_changed_on_disk(now_mono) and not self._has_pending_accept():
                        break
                    if (
                        (now_mono - self._idle_since) >= self.idle_exit_s
                        and not self._has_pending_accept()
                    ):
                        break
                else:
                    self._idle_since = time.monotonic()
            return 0
        finally:
            self._cleanup()

    def _script_changed_on_disk(self, now_mono: float) -> bool:
        if not self.source_sha256 or self._script_path is None or (now_mono - self._last_script_check) < 2.0:
            return False
        self._last_script_check = now_mono
        if not self._script_path.is_file():
            return True
        sig = _stat_sig(self._script_path)
        if sig == self._script_stat_sig:
            return False
        self._script_stat_sig = sig
        return _compute_script_sha256(self._script_path) != self.source_sha256

    def _has_pending_accept(self) -> bool:
        if self._server_sock is None:
            return False
        tmp = selectors.DefaultSelector()
        try:
            tmp.register(self._server_sock, selectors.EVENT_READ)
            return bool(tmp.select(timeout=0.0))
        finally:
            tmp.close()

    def _is_completely_idle(self) -> bool:
        if self._waiters or self._pending_exit_hooks:
            return False
        for job in self._jobs.values():
            if (
                job.state in ("prepared", "running", "stopping")
                or not job.drained
                or job.exit_hooks_pending
            ):
                return False
        return True

    def _compute_next_timeout(self) -> float:
        now = time.monotonic()
        next_at = now + min(5.0, self.idle_exit_s)
        if self._is_completely_idle():
            next_at = min(next_at, self._idle_since + self.idle_exit_s)
        for waiter in self._waiters:
            next_at = min(next_at, waiter.deadline_mono)
        for job in self._jobs.values():
            if job.state == "prepared" and job.gate_deadline_mono is not None:
                next_at = min(next_at, job.gate_deadline_mono)
            if job.state == "running" and not job.promoted_to_disk and job.yield_deadline_mono is not None:
                next_at = min(next_at, job.yield_deadline_mono)
            if job.state == "running" and job.hard_timeout_mono is not None:
                next_at = min(next_at, job.hard_timeout_mono)
            if job.state == "stopping" and not job.exit_hooks_pending:
                if job.stop_grace_deadline_mono is not None and not job.stop_sigkill_sent:
                    next_at = min(next_at, job.stop_grace_deadline_mono)
                if job.stop_drain_deadline_mono is not None:
                    next_at = min(next_at, min(now + 0.05, job.stop_drain_deadline_mono))
            elif job.main_exited and not job.drained and not job.exit_hooks_pending:
                next_at = min(next_at, now + 0.02)
            if job.state == "running" and job.lease_attachment is not None:
                hb = float(job.lease_attachment.get("heartbeat_interval_s", HEARTBEAT_INTERVAL_S))
                next_at = min(next_at, job.last_heartbeat_mono + max(1.0, hb))
        return max(0.005, next_at - now)

    def _drain_signal_pipe(self) -> None:
        if self._sig_r is None:
            return
        while True:
            try:
                data = os.read(self._sig_r, 256)
                if not data:
                    break
            except BlockingIOError:
                break
            except TimeoutError:
                raise
            except OSError:
                break

    def _accept_clients(self) -> None:
        if self._server_sock is None:
            return
        while True:
            try:
                conn_sock, _ = self._server_sock.accept()
            except BlockingIOError:
                break
            except TimeoutError:
                raise
            except OSError:
                break
            conn_sock.setblocking(False)
            conn = _ClientConn(sock=conn_sock)
            self._clients[conn_sock.fileno()] = conn
            self._sel.register(conn_sock, selectors.EVENT_READ, ("client", conn))

    def _close_client(self, conn: _ClientConn) -> None:
        if conn.closed:
            return
        conn.closed = True
        with contextlib.suppress(KeyError, ValueError, OSError):
            self._sel.unregister(conn.sock)
        self._clients.pop(conn.sock.fileno(), None)
        self._waiters = [w for w in self._waiters if w.conn is not conn]
        with contextlib.suppress(OSError):
            conn.sock.close()

    def _send_reply(self, conn: _ClientConn, payload: dict[str, Any]) -> None:
        if conn.closed:
            return
        frame = encode_uds_frame(payload)
        try:
            conn.sock.setblocking(True)
            conn.sock.settimeout(5.0)
            conn.sock.sendall(frame)
            conn.sock.setblocking(False)
            conn.parked = False
        except TimeoutError as exc:
            _log_warn(f"UDS reply timed out; closing client: {exc}")
            self._close_client(conn)
        except OSError:
            self._close_client(conn)

    def _handle_client_readable(self, conn: _ClientConn) -> None:
        try:
            data = conn.sock.recv(65536)
        except TimeoutError:
            raise
        except OSError as exc:
            if isinstance(exc, BlockingIOError):
                return
            _log_warn(f"Client socket read failed: errno={exc.errno}")
            self._close_client(conn)
            return
        if not data:
            self._close_client(conn)
            return
        conn.recv_buf.extend(data)
        while not conn.closed:
            if conn.expected_len is None:
                if len(conn.recv_buf) < 4:
                    return
                (length,) = _UDS_HEADER.unpack(bytes(conn.recv_buf[:4]))
                del conn.recv_buf[:4]
                if length > UDS_MAX_FRAME_BYTES:
                    self._send_reply(conn, {"ok": False, "error": "frame_too_large"})
                    self._close_client(conn)
                    return
                conn.expected_len = length
            if len(conn.recv_buf) < conn.expected_len:
                return
            body = bytes(conn.recv_buf[: conn.expected_len])
            del conn.recv_buf[: conn.expected_len]
            conn.expected_len = None
            try:
                req = json.loads(body.decode("utf-8"))
                if not isinstance(req, dict):
                    raise ValueError("request must be JSON object")
            except Exception as exc:
                _log_warn(f"invalid client JSON frame: {exc}")
                self._send_reply(conn, {"ok": False, "error": f"invalid_json: {exc}"})
                return
            self._dispatch_request(conn, req)

    def _dispatch_request(self, conn: _ClientConn, req: dict[str, Any]) -> None:
        op = str(req.get("op") or "")
        try:
            if op == "ping":
                active = sum(1 for j in self._jobs.values() if j.state in ("running", "stopping"))
                gated = sum(1 for j in self._jobs.values() if j.state == "prepared")
                self._send_reply(
                    conn,
                    {
                        "ok": True,
                        "pid": self.pid,
                        "start_ticks": self.start_ticks,
                        "boot_id": self.boot_id,
                        "uid": self.uid,
                        "pid_ns": self.pid_ns,
                        "active_jobs": active,
                        "gated_jobs": gated,
                        "rss_kb": _get_rss_kb(),
                        "protocol": 2,
                        "capabilities": list(_DAEMON_CAPABILITIES),
                        "source_sha256": self.source_sha256,
                    },
                )
            elif op == "exec_fast":
                self._op_exec_fast(conn, req)
            elif op == "prepare":
                self._op_prepare(conn, req)
            elif op == "go":
                self._op_go(conn, req)
            elif op == "status":
                self._op_status(conn, req)
            elif op == "batch_status":
                self._op_batch_status(conn, req)
            elif op == "wait_event":
                self._op_wait_event(conn, req)
            elif op == "tail":
                self._op_tail(conn, req)
            elif op == "stdin":
                self._op_stdin(conn, req)
            elif op == "stop":
                self._op_stop(conn, req)
            elif op == "gc_tick":
                res = self._run_gc(force=bool(req.get("force", False)))
                self._send_reply(conn, {"ok": True, **res})
            elif op == "shutdown":
                self._send_reply(conn, {"ok": True, "shutting_down": True})
                self._stop_requested = True
            else:
                self._send_reply(conn, {"ok": False, "error": f"unknown_op:{op}"})
        except _DiskJobStateError as exc:
            self._send_reply(conn, exc.reply())
        except Exception as exc:
            _log_warn(f"request op={op!r} failed: {type(exc).__name__}: {exc}")
            self._send_reply(conn, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    # -----------------------------------------------------------------------
    # Job construction, launch, fast-lane & in-place promotion
    # -----------------------------------------------------------------------
    def _build_job_from_req(self, req: dict[str, Any], *, gated_default: bool = False) -> _ManagedJob:
        job_id = _validate_job_id(str(req.get("job_id") or f"job-{uuid.uuid4().hex[:12]}"))
        command = str(req.get("command") or "")
        if not command:
            raise ValueError("command must be non-empty")
        cwd = str(req.get("cwd") or str(Path.home()))
        extra_raw = req.get("extra_env") or ()
        extra_env = [(str(k), str(v)) for k, v in extra_raw]
        hooks_raw = req.get("exit_hooks") or ()
        exit_hooks = [dict(h) for h in hooks_raw if isinstance(h, dict)]
        lease = dict(req["lease_attachment"]) if isinstance(req.get("lease_attachment"), dict) else None
        yield_ms = max(0, int(req.get("yield_ms", 30_000)))
        timeout_raw = req.get("timeout_ms")
        timeout_ms = int(timeout_raw) if timeout_raw is not None else None
        gated = bool(req.get("gated", gated_default))
        gate_deadline_s = float(req.get("gate_deadline_s", 120.0))
        raw_cname = req.get("container_name")
        raw_cid = req.get("container_id")
        raw_ccwd = req.get("container_cwd")
        return _ManagedJob(
            job_id=job_id,
            command=command,
            cwd=cwd,
            yield_ms=yield_ms,
            timeout_ms=timeout_ms,
            tty=bool(req.get("tty", False)),
            interactive=bool(req.get("interactive", False)),
            runtime_env_file=req.get("runtime_env_file"),
            extra_env=extra_env,
            max_log_bytes=max(512, int(req.get("max_log_bytes", CAPPED_LOG_BYTES))),
            gated=gated,
            gate_deadline_mono=(time.monotonic() + gate_deadline_s) if gated else None,
            lease_attachment=lease,
            exit_hooks=exit_hooks,
            description=req.get("description"),
            target_key=str(req.get("target_key") or "local"),
            container_name=str(raw_cname).strip() if isinstance(raw_cname, str) and raw_cname.strip() else None,
            container_id=str(raw_cid).strip() if isinstance(raw_cid, str) and raw_cid.strip() else None,
            container_cwd=str(raw_ccwd).strip() if isinstance(raw_ccwd, str) and raw_ccwd.strip() else None,
            boot_id=self.boot_id,
            job_token=uuid.uuid4().hex,
        )

    def _build_shell_argv_and_env(
        self,
        job: _ManagedJob,
        *,
        open_stdin: bool = False,
    ) -> tuple[list[str], dict[str, str]]:
        cmd = job.command
        if job.runtime_env_file:
            cmd = f"set +eu; . {shlex.quote(job.runtime_env_file)}; {cmd}"
        env = dict(os.environ)
        for k, v in job.extra_env:
            env[k] = v
        env[REMOTE_DEV_JOB_TOKEN_ENV] = job.job_token
        job.dfx_dir = _job_dfx_dir(job, env)
        if job.dfx_dir:
            env["MINDIE_DFX_DIR"] = job.dfx_dir
        container_ref = job.container_id or job.container_name
        if container_ref:
            argv: list[str] = ["docker", "exec"]
            if open_stdin:
                argv.append("-i")
            if job.tty:
                argv.append("-t")
            if job.container_cwd:
                argv.extend(["-w", job.container_cwd])
            seen_keys: set[str] = {REMOTE_DEV_JOB_TOKEN_ENV}
            argv.extend(["-e", REMOTE_DEV_JOB_TOKEN_ENV])
            env_keys = [key for key, _ in job.extra_env]
            if job.dfx_dir:
                env_keys.append("MINDIE_DFX_DIR")
            for k in env_keys:
                if k not in seen_keys:
                    seen_keys.add(k)
                    argv.extend(["-e", k])
            argv.extend([container_ref, "/bin/sh", "-c", cmd])
            return argv, env
        shell = "/bin/bash" if os.path.exists("/bin/bash") else "/bin/sh"
        return [shell, "-c", cmd], env

    def _launch_job_process(self, job: _ManagedJob) -> None:
        open_stdin = job.interactive or job.tty or job.promoted_to_disk
        argv, env = self._build_shell_argv_and_env(job, open_stdin=open_stdin)
        host_cwd = job.cwd
        if (job.container_id or job.container_name) and not os.path.isdir(host_cwd):
            host_cwd = "/tmp"
        pid, out_fd, err_fd, in_fd = _spawn_posix_command(
            argv,
            cwd=host_cwd,
            env=env,
            use_pty=job.tty,
            open_stdin_pipe=open_stdin,
        )
        job.pid = pid
        job.pgid = pid
        try:
            parsed = read_proc_stat(pid) if sys.platform.startswith("linux") else None
        except TimeoutError:
            raise
        except (OSError, _ProcessObservationError) as exc:
            _log_warn(f"Cannot capture process identity for job {job.job_id}: {exc}")
            parsed = None
        job.start_ticks = parsed[3] if parsed is not None else None
        job.started_at = time.time()
        job.last_heartbeat_mono = time.monotonic()
        job.state = "running"
        job.stdout_fd = out_fd
        job.stderr_fd = err_fd
        job.stdin_fd = in_fd
        if job.timeout_ms is not None and job.timeout_ms > 0:
            job.hard_timeout_mono = time.monotonic() + (job.timeout_ms / 1000.0)
        self._pid_to_job[pid] = job
        self._sel.register(out_fd, selectors.EVENT_READ, ("job_out", (job, "stdout")))
        self._fd_to_stream[out_fd] = (job, "stdout")
        if err_fd is not None:
            self._sel.register(err_fd, selectors.EVENT_READ, ("job_out", (job, "stderr")))
            self._fd_to_stream[err_fd] = (job, "stderr")

    def _ensure_stdin_fifo(self, job: _ManagedJob) -> None:
        if job.has_stdin_fifo or job.job_dir is None:
            return
        fifo_path = job.job_dir / "stdin.pipe"
        if not fifo_path.exists():
            os.mkfifo(fifo_path, 0o600)
        flags = os.O_RDONLY | os.O_NONBLOCK
        if hasattr(os, "O_CLOEXEC"):
            flags |= os.O_CLOEXEC
        r_fd = os.open(fifo_path, flags)
        job.fifo_read_fd = r_fd
        job.has_stdin_fifo = True

    def _persist_job_json(self, job: _ManagedJob) -> None:
        if not job.promoted_to_disk or job.job_dir is None:
            return
        try:
            _atomic_write_text(
                job.job_dir / "job.json",
                json.dumps(job.to_state_dict(), ensure_ascii=False, indent=2) + "\n",
                mode=0o600,
            )
        except TimeoutError:
            raise
        except OSError as exc:
            _log_warn(f"gc_job_stat_failed: {type(exc).__name__}")
            return

    def _promote_to_disk(self, job: _ManagedJob) -> None:
        """In-place promotion from FastLane to BgRunning (same PID, zero reparent)."""
        if job.promoted_to_disk:
            return
        job.job_dir = self.jobs_dir / job.job_id
        job.job_dir.mkdir(parents=True, exist_ok=True)
        job.stdout_log = CappedLog(job.job_dir, "stdout", max_bytes=job.max_log_bytes)
        job.stderr_log = CappedLog(job.job_dir, "stderr", max_bytes=job.max_log_bytes)
        job.stdout_log.open_writer()
        job.stderr_log.open_writer()

        buffered_out = job.fast_stdout.drain_bytes()
        buffered_err = job.fast_stderr.drain_bytes()
        if buffered_out:
            job.stdout_log.append(buffered_out)
        if buffered_err:
            job.stderr_log.append(buffered_err)
        job.stdout_log.flush_ledger(peer=job.stderr_log)

        if job.tty or job.interactive:
            self._ensure_stdin_fifo(job)
        job.promoted_to_disk = True
        self._persist_job_json(job)

    def _op_exec_fast(self, conn: _ClientConn, req: dict[str, Any]) -> None:
        job = self._build_job_from_req(req, gated_default=False)
        self._jobs[job.job_id] = job
        immediate_bg = (job.yield_ms == 0) or job.tty or job.interactive or job.gated
        if immediate_bg:
            self._promote_to_disk(job)
            self._launch_job_process(job)
            self._persist_job_json(job)
            self._send_reply(
                conn,
                {
                    "ok": True,
                    "mode": "background",
                    **job.to_state_dict(),
                    "cursor": 0,
                    "stderr_cursor": 0,
                    "stdout": "",
                    "stderr": "",
                },
            )
            return

        # FastLane: zero disk writes, park client until exit or yield_ms or >256 KiB
        self._launch_job_process(job)
        job.yield_deadline_mono = time.monotonic() + (job.yield_ms / 1000.0)
        conn.parked = True
        self._waiters.append(
            _Waiter(
                conn=conn,
                job_id=job.job_id,
                kind="fast",
                deadline_mono=job.yield_deadline_mono,
            )
        )

    def _op_prepare(self, conn: _ClientConn, req: dict[str, Any]) -> None:
        job = self._build_job_from_req(req, gated_default=True)
        job.gated = True
        job.state = "prepared"
        job.job_dir = self.jobs_dir / job.job_id
        job.job_dir.mkdir(parents=True, exist_ok=True)
        job.lock_path = job.job_dir / "job.lock"
        # Pre-create lock file (NEVER unlinked)
        fd = os.open(job.lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        os.close(fd)
        job.promoted_to_disk = True
        job.stdout_log = CappedLog(job.job_dir, "stdout", max_bytes=job.max_log_bytes)
        job.stderr_log = CappedLog(job.job_dir, "stderr", max_bytes=job.max_log_bytes)
        self._jobs[job.job_id] = job
        self._persist_job_json(job)
        self._send_reply(
            conn,
            {
                "ok": True,
                "job_id": job.job_id,
                "state": "prepared",
                "lock_path": str(job.lock_path),
            },
        )

    def _op_go(self, conn: _ClientConn, req: dict[str, Any]) -> None:
        job_id = str(req.get("job_id") or "")
        job = self._jobs.get(job_id)
        if job is None:
            self._send_reply(conn, {"ok": False, "error": f"job_not_found:{job_id}"})
            return
        if job.state != "prepared":
            self._send_reply(conn, {"ok": False, "error": f"job_not_prepared:{job.state}"})
            return
        if job.gate_deadline_mono is not None and time.monotonic() > job.gate_deadline_mono:
            job.state = "killed"
            job.drained = True
            self._persist_job_json(job)
            self._send_reply(conn, {"ok": False, "error": "gate_deadline_expired"})
            return

        if req.get("extra_env"):
            for k, v in req["extra_env"]:
                job.extra_env.append((str(k), str(v)))
        if isinstance(req.get("lease_attachment"), dict):
            job.lease_attachment = dict(req["lease_attachment"])
        if isinstance(req.get("exit_hooks"), list):
            job.exit_hooks = [dict(h) for h in req["exit_hooks"] if isinstance(h, dict)]

        if job.lock_path is not None:
            flags = os.O_CREAT | os.O_RDWR
            if hasattr(os, "O_CLOEXEC"):
                flags |= os.O_CLOEXEC
            lfd = os.open(job.lock_path, flags, 0o600)
            try:
                fcntl.flock(lfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except TimeoutError:
                raise
            except (BlockingIOError, OSError):
                os.close(lfd)
                self._send_reply(conn, {"ok": False, "error": "job_lock_contended"})
                return
            job.lock_fd = lfd

        if job.lease_attachment:
            lease_ok, lease_err, lease_resp = self._verify_and_anchor_lease_before_fork(job)
            if not lease_ok:
                error_code = lease_err or "lease_validation_failed"
                self._release_job_lock_fd(job)
                job.state = "killed"
                job.drained = True
                job.finished_at = time.time()
                job.lease_error = error_code
                self._persist_job_json(job)
                _log_warn(
                    f"lease validation failed before fork for job {job.job_id}: {error_code}"
                )
                self._send_reply(
                    conn,
                    {
                        "ok": False,
                        "error": f"lease_validation_failed:{error_code}",
                        "error_code": error_code,
                        "lease_response": lease_resp,
                    },
                )
                return

        if job.container_id or job.container_name:
            resolved_cid, container_err = _resolve_container_ref_posix(
                job.container_id,
                job.container_name,
            )
            if container_err or not resolved_cid:
                err_code = container_err or "container_not_running"
                self._release_job_lock_fd(job)
                job.state = "killed"
                job.drained = True
                job.finished_at = time.time()
                self._persist_job_json(job)
                self._send_reply(
                    conn,
                    {
                        "ok": False,
                        "error": f"container_dispatch_failed:{err_code}",
                        "error_code": err_code,
                    },
                )
                return
            job.container_id = resolved_cid

        assert job.stdout_log is not None and job.stderr_log is not None
        job.stdout_log.open_writer()
        job.stderr_log.open_writer()
        if job.tty or job.interactive:
            self._ensure_stdin_fifo(job)
        self._launch_job_process(job)
        self._persist_job_json(job)
        self._send_reply(
            conn,
            {
                "ok": True,
                **job.to_state_dict(),
                "lock_path": str(job.lock_path) if job.lock_path else None,
            },
        )

    def _release_job_lock_fd(self, job: _ManagedJob) -> None:
        if job.lock_fd is not None:
            try:
                fcntl.flock(job.lock_fd, fcntl.LOCK_UN)
                os.close(job.lock_fd)
            except TimeoutError:
                raise
            except OSError as exc:
                _log_warn(f"failed to release lock_fd for job {job.job_id}: {exc}")
            job.lock_fd = None

    def _verify_and_anchor_lease_before_fork(
        self,
        job: _ManagedJob,
    ) -> tuple[bool, str | None, dict[str, Any]]:
        la = job.lease_attachment or {}
        script = la.get("host_queue_script")
        if not script or not os.path.isfile(str(script)):
            resp: dict[str, Any] = {
                "ok": False,
                "error_code": "host_queue_script_missing",
                "host_queue_script": str(script or ""),
            }
            return (False, "host_queue_script_missing", resp)

        db_path = str(la.get("db_path", ""))
        host_state_dir = str(la.get("host_state_dir") or (Path(db_path).parent if db_path else ""))
        try:
            fence_token = int(la.get("fence_token", 0))
        except (TypeError, ValueError):
            resp = {"ok": False, "error_code": "invalid_fence_token"}
            return (False, "invalid_fence_token", resp)

        req_payload: dict[str, Any] = {
            "protocol_version": 2,
            "action": "anchor",
            "db_path": db_path,
            "host_state_dir": host_state_dir,
            "lease_id": str(la.get("lease_id", "")),
            "expected_epoch": str(la.get("coordination_epoch", "") or "auto"),
            "fence_token": fence_token,
            "refresh_heartbeat": True,
            "anchor": {
                "host_pid": os.getpid(),
                "start_ticks": self.start_ticks,
                "boot_id": self.boot_id,
                "lock_path": str(job.lock_path) if job.lock_path else None,
            },
        }
        if la.get("expected_phy_ids") is not None:
            req_payload["expected_phy_ids"] = list(la["expected_phy_ids"])

        argv = [sys.executable, "-I", str(script)]
        try:
            rc, out, err = _run_short_helper_split_posix(
                argv,
                timeout_s=5.0,
                stdin_bytes=json.dumps(req_payload, separators=(",", ":")).encode("utf-8"),
                wait_helper_pid=self._wait_helper_pid,
            )
        except TimeoutError:
            raise
        except (OSError, ValueError) as exc:
            resp = {
                "ok": False,
                "error_code": "lease_helper_exec_failed",
                "message": f"{type(exc).__name__}: {exc}",
            }
            return (False, "lease_helper_exec_failed", resp)

        parsed = _parse_helper_json(out)
        if rc == 0 and isinstance(parsed, dict) and parsed.get("ok") is True:
            return (True, None, parsed)

        resp = (
            parsed
            if isinstance(parsed, dict)
            else {
                "ok": False,
                "rc": rc,
                "raw_output": out[:512],
                **({"raw_stderr": err[:512]} if err else {}),
            }
        )
        raw_code = resp.get("error_code")
        error_code = (
            str(raw_code).strip()
            if isinstance(raw_code, str) and raw_code.strip()
            else "lease_validation_failed"
        )
        return (False, error_code, resp)

    # -----------------------------------------------------------------------
    # Status, Tail, WaitEvent (SupervisorWakeup), Stdin, Stop
    # -----------------------------------------------------------------------
    def _load_disk_job_state(self, job_id: str) -> dict[str, Any] | None:
        _validate_job_id(job_id)
        jpath = self.jobs_dir / job_id / "job.json"
        try:
            loaded = json.loads(jpath.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                raise ValueError("expected a JSON object")
            if loaded.get("job_id") != job_id:
                raise ValueError("job_id does not match the requested job")
            if loaded.get("state") not in _TERMINAL_STATES | {"prepared", "running", "stopping", "unknown"}:
                raise ValueError("invalid or missing state")
            if not isinstance(loaded.get("target_key"), str) or not loaded["target_key"].strip():
                raise ValueError("required target_key is missing or invalid")
            finished = loaded.get("finished_at")
            if finished is not None and (type(finished) not in (int, float) or not math.isfinite(finished)):
                raise ValueError("invalid finished_at")
        except FileNotFoundError as exc:
            if not jpath.is_symlink():
                return None
            raise _DiskJobStateError(job_id, jpath, str(exc)) from exc
        except TimeoutError:
            raise
        except (OSError, TypeError, ValueError, OverflowError) as exc:
            raise _DiskJobStateError(job_id, jpath, str(exc)) from exc
        return loaded

    def _op_status(self, conn: _ClientConn, req: dict[str, Any]) -> None:
        job_id = str(req.get("job_id") or "")
        job = self._jobs.get(job_id)
        if job is not None:
            self._send_reply(conn, {"ok": True, "job": job.to_state_dict()})
            return
        disk = self._load_disk_job_state(job_id)
        if disk is not None:
            self._send_reply(conn, {"ok": True, "job": disk})
            return
        self._send_reply(conn, {"ok": False, "error": f"job_not_found:{job_id}"})

    def _op_batch_status(self, conn: _ClientConn, req: dict[str, Any]) -> None:
        job_ids = req.get("job_ids")
        if not isinstance(job_ids, list) or any(not isinstance(job_id, str) for job_id in job_ids):
            self._send_reply(conn, {"ok": False, "error_code": "invalid_job_ids", "error": "job_ids must be a list of strings"})
            return
        statuses: dict[str, dict[str, Any] | None] = {}
        errors: dict[str, dict[str, Any]] = {}
        for jid in job_ids:
            job = self._jobs.get(jid)
            try:
                statuses[jid] = job.to_state_dict() if job is not None else self._load_disk_job_state(jid)
            except _DiskJobStateError as exc:
                errors[jid] = exc.reply()
            except ValueError as exc:
                errors[jid] = {"ok": False, "error_code": "invalid_job_id", "error": str(exc), "job_id": jid}
        self._send_reply(conn, {"ok": True, "statuses": statuses, "errors": errors})

    def _build_output_chunk(
        self,
        job: _ManagedJob,
        *,
        cursor: int | None,
        stderr_cursor: int | None = None,
        tail_lines: int | None = None,
        filter_pattern: str | None,
        full: bool,
    ) -> dict[str, Any]:
        stream_done = job.drained and job.state in _TERMINAL_STATES
        if job.stdout_log is not None and job.stderr_log is not None:
            job.stdout_log.flush_ledger(peer=job.stderr_log)
        out_start = max(0, int(cursor or 0))
        err_start = max(0, int(stderr_cursor or 0))
        err_remaining = max(0, job.stderr_logical_bytes() - err_start)
        out_bytes = _JOB_OUTPUT_BYTES - min(err_remaining * 6, _JOB_OUTPUT_BYTES // 2)
        preview = cursor is None and stderr_cursor is None and (not full or tail_lines is not None)
        out_text, next_cur, out_trunc, out_head_trunc, out_omitted = _read_job_stream(
            job.stdout_log, job.fast_stdout, cursor=out_start, max_bytes=out_bytes, preview=preview,
            tail_lines=tail_lines, stream_done=stream_done,
        )
        err_bytes = _JOB_OUTPUT_BYTES - _output_json_bytes(out_text)
        err_text, next_err_cur, err_trunc, _, err_omitted = _read_job_stream(
            job.stderr_log, job.fast_stderr, cursor=err_start, max_bytes=err_bytes, preview=preview,
            tail_lines=tail_lines, stream_done=stream_done,
        )

        if filter_pattern:
            try:
                regex = re.compile(filter_pattern)
                out_text = "".join(ln for ln in out_text.splitlines(keepends=True) if regex.search(ln))
                err_text = "".join(ln for ln in err_text.splitlines(keepends=True) if regex.search(ln))
            except re.error as exc:
                return {"ok": False, "error": f"invalid_filter_regex: {exc}"}

        eof = (
            job.drained
            and job.state in _TERMINAL_STATES
            and next_cur >= job.stdout_logical_bytes()
            and next_err_cur >= job.stderr_logical_bytes()
        )
        return {
            "ok": True,
            "job_id": job.job_id,
            "state": job.state,
            "stdout": out_text,
            "stderr": err_text,
            "cursor": next_cur,
            "stderr_cursor": next_err_cur,
            "eof": eof,
            "truncated": out_trunc or err_trunc,
            "truncated_head_bytes": out_head_trunc,
            "preview_omitted_bytes": out_omitted + err_omitted,
            "exit_code": job.exit_code,
            "filter_applied": filter_pattern,
            "drained": job.drained,
            "drained_clean": job.drained_clean if job.drained else None,
            "exit_hooks_receipt": job.exit_hooks_receipt,
        }

    def _op_tail(self, conn: _ClientConn, req: dict[str, Any]) -> None:
        job_id = str(req.get("job_id") or "")
        job = self._jobs.get(job_id)
        if job is None:
            self._send_reply(conn, {"ok": False, "error": f"job_not_found:{job_id}"})
            return
        chunk = self._build_output_chunk(
            job,
            cursor=req.get("cursor"),
            stderr_cursor=req.get("stderr_cursor"),
            tail_lines=req.get("tail_lines"),
            filter_pattern=req.get("filter"),
            full=bool(req.get("full", False)),
        )
        self._send_reply(conn, chunk)

    def _op_wait_event(self, conn: _ClientConn, req: dict[str, Any]) -> None:
        job_id = str(req.get("job_id") or "")
        job = self._jobs.get(job_id)
        if job is None:
            self._send_reply(conn, {"ok": False, "error": f"job_not_found:{job_id}"})
            return
        wait_ms = max(0, int(req.get("wait_ms", 0)))
        cursor = req.get("cursor")
        stderr_cursor = req.get("stderr_cursor")
        tail_lines = req.get("tail_lines")
        filter_pattern = req.get("filter")
        full = bool(req.get("full", False))
        until_exit = bool(req.get("until_exit", False))
        if filter_pattern:
            try:
                re.compile(str(filter_pattern))
            except re.error as exc:
                self._send_reply(conn, {"ok": False, "error": f"invalid_filter_regex: {exc}"})
                return

        has_new_out = cursor is not None and job.stdout_logical_bytes() > int(cursor)
        has_new_err = stderr_cursor is not None and job.stderr_logical_bytes() > int(stderr_cursor)
        has_new_bytes = (not until_exit) and (has_new_out or has_new_err)
        is_done = job.drained and job.state in _TERMINAL_STATES
        if wait_ms == 0 or has_new_bytes or is_done:
            self._send_reply(
                conn,
                self._build_output_chunk(
                    job,
                    cursor=cursor,
                    stderr_cursor=stderr_cursor,
                    tail_lines=tail_lines,
                    filter_pattern=filter_pattern,
                    full=full,
                ),
            )
            return

        # Park in SupervisorWakeup table (0 polling!)
        conn.parked = True
        self._waiters.append(
            _Waiter(
                conn=conn,
                job_id=job_id,
                kind="wait_event",
                deadline_mono=time.monotonic() + (wait_ms / 1000.0),
                cursor=cursor,
                stderr_cursor=stderr_cursor,
                tail_lines=tail_lines,
                filter_pattern=filter_pattern,
                full=full,
                until_exit=until_exit,
            )
        )

    def _op_stdin(self, conn: _ClientConn, req: dict[str, Any]) -> None:
        job_id = str(req.get("job_id") or "")
        job = self._jobs.get(job_id)
        if job is None or job.stdin_fd is None or job.state not in ("running",):
            self._send_reply(conn, {"ok": False, "error": f"stdin_unavailable:{job_id}"})
            return
        chars = str(req.get("chars") or "")
        eof = bool(req.get("eof", False))
        written_chars = 0
        remaining_cap = max(0, STDIN_BUFFER_CAP - len(job.stdin_buf))

        pos = 0
        while pos < len(chars) and remaining_cap > 0:
            step = min(PIPE_BUF_SAFE, remaining_cap)
            chunk_bytes, consumed = _utf8_chunk_prefix(chars[pos:], step)
            if not chunk_bytes:
                break
            job.stdin_buf.extend(chunk_bytes)
            pos += consumed
            written_chars += consumed
            remaining_cap -= len(chunk_bytes)

        self._flush_job_stdin(job)
        eof_deferred = False
        if eof:
            if job.stdin_buf:
                job.stdin_eof_deferred = True
                eof_deferred = True
            else:
                self._close_job_stdin(job)

        if job.stdin_buf and job.stdin_fd is not None:
            self._register_stdin_write(job)

        self._send_reply(
            conn,
            {
                "ok": True,
                "written_chars": written_chars,
                "eof_deferred": eof_deferred,
                "buffered_bytes": len(job.stdin_buf),
            },
        )

    def _register_stdin_write(self, job: _ManagedJob) -> None:
        if job.stdin_fd is None or job.stdin_fd == job.stdout_fd:
            return
        try:
            self._sel.get_key(job.stdin_fd)
        except KeyError:
            self._sel.register(job.stdin_fd, selectors.EVENT_WRITE, ("job_in", job))

    def _flush_job_stdin(self, job: _ManagedJob) -> None:
        if job.stdin_fd is None:
            return
        while job.stdin_buf:
            chunk = bytes(job.stdin_buf[:PIPE_BUF_SAFE])
            try:
                n = os.write(job.stdin_fd, chunk)
                if n <= 0:
                    break
                del job.stdin_buf[:n]
            except BlockingIOError:
                break
            except TimeoutError:
                raise
            except OSError:
                job.stdin_buf.clear()
                self._close_job_stdin(job)
                return
        if not job.stdin_buf:
            if job.stdin_fd is not None and job.stdin_fd != job.stdout_fd:
                with contextlib.suppress(KeyError, ValueError, OSError):
                    self._sel.unregister(job.stdin_fd)
            if job.stdin_eof_deferred:
                job.stdin_eof_deferred = False
                self._close_job_stdin(job)

    def _close_job_stdin(self, job: _ManagedJob) -> None:
        if job.stdin_fd is None:
            return
        if job.stdin_fd == job.stdout_fd:
            # PTY master is shared with stdout; send EOF byte (Ctrl-D) instead of closing master
            with contextlib.suppress(OSError):
                os.write(job.stdin_fd, b"\x04")
            return
        with contextlib.suppress(KeyError, ValueError, OSError):
            self._sel.unregister(job.stdin_fd)
        with contextlib.suppress(OSError):
            os.close(job.stdin_fd)
        job.stdin_fd = None

    def _op_stop(self, conn: _ClientConn, req: dict[str, Any]) -> None:
        job_id = str(req.get("job_id") or "")
        job = self._jobs.get(job_id)
        if job is None:
            disk = self._load_disk_job_state(job_id)
            if disk is not None:
                self._send_reply(conn, {"ok": True, "job": disk})
                return
            self._send_reply(conn, {"ok": False, "error": f"job_not_found:{job_id}"})
            return

        if job.drained and job.state in _TERMINAL_STATES:
            self._send_reply(conn, {"ok": True, "job": job.to_state_dict()})
            return

        if job.state == "prepared":
            job.state = "killed"
            job.drained = True
            job.finished_at = time.time()
            self._persist_job_json(job)
            self._send_reply(conn, {"ok": True, "job": job.to_state_dict()})
            return

        grace_ms = int(req.get("grace_ms") or int(STOP_GRACE_S * 1000))
        drain_ms = int(req.get("drain_ms") or int(STOP_DRAIN_S * 1000))
        # Enforce STOP_DRAIN >= STOP_GRACE + 3s invariant
        drain_ms = max(drain_ms, grace_ms + 3000)

        if not job.exit_hooks_pending:
            self._initiate_stop(job, grace_s=grace_ms / 1000.0, drain_s=drain_ms / 1000.0)
        hook_budget_s = (
            sum(max(0.5, int(h.get("timeout_ms") or EXIT_HOOK_TIMEOUT_MS) / 1000.0) for h in job.exit_hooks)
            if job.exit_hooks
            else 0.0
        )
        conn.parked = True
        self._waiters.append(
            _Waiter(
                conn=conn,
                job_id=job.job_id,
                kind="stop",
                deadline_mono=time.monotonic() + (drain_ms / 1000.0) + hook_budget_s + 1.0,
            )
        )

    def _initiate_stop(self, job: _ManagedJob, *, grace_s: float, drain_s: float) -> None:
        if job.state == "stopping":
            return
        job.state = "stopping"
        now = time.monotonic()
        job.stop_grace_deadline_mono = now + max(0.05, grace_s)
        job.stop_drain_deadline_mono = now + max(grace_s + 3.0, drain_s)
        job.stop_sigkill_sent = False
        if job.pgid is not None:
            with contextlib.suppress(OSError):
                os.killpg(job.pgid, signal.SIGTERM)
        container_ref = job.container_id or job.container_name
        if container_ref:
            _signal_container_descendants_posix(container_ref, job.job_token, int(signal.SIGTERM))
        self._persist_job_json(job)

    # -----------------------------------------------------------------------
    # I/O reading, child reaping, 4-tuple drain, port check & exit_hooks
    # -----------------------------------------------------------------------
    def _handle_job_readable(self, job: _ManagedJob, stream_name: str) -> None:
        fd = job.stdout_fd if stream_name == "stdout" else job.stderr_fd
        if fd is None:
            return
        got_bytes = False
        eof = False
        while True:
            try:
                chunk = os.read(fd, 65536)
                if not chunk:
                    eof = True
                    break
                got_bytes = True
                if job.promoted_to_disk:
                    target_log = job.stdout_log if stream_name == "stdout" else job.stderr_log
                    if target_log is not None:
                        target_log.append(chunk)
                else:
                    ring = job.fast_stdout if stream_name == "stdout" else job.fast_stderr
                    overflowed = ring.append(chunk)
                    if overflowed:
                        self._promote_to_disk(job)
                        self._wake_fast_waiters_as_background(job)
            except BlockingIOError:
                break
            except TimeoutError:
                raise
            except OSError:
                eof = True
                break

        if eof:
            self._close_job_stream_fd(job, stream_name)
        if got_bytes:
            self._wake_event_waiters(job)

    def _close_job_stream_fd(self, job: _ManagedJob, stream_name: str) -> None:
        fd = job.stdout_fd if stream_name == "stdout" else job.stderr_fd
        if fd is None:
            return
        with contextlib.suppress(KeyError, ValueError, OSError):
            self._sel.unregister(fd)
        self._fd_to_stream.pop(fd, None)
        with contextlib.suppress(OSError):
            os.close(fd)
        if stream_name == "stdout":
            if job.stdin_fd == fd:
                job.stdin_fd = None
            job.stdout_fd = None
        else:
            job.stderr_fd = None

    def _wait_helper_pid(self, pid: int) -> int | None:
        with self._helper_reap_lock:
            cached = self._reaped_helper_statuses.pop(pid, None)
            if cached is not None:
                return cached
            wpid, status = os.waitpid(pid, os.WNOHANG)
            return status if wpid == pid else None

    def _reap_children(self) -> None:
        while True:
            job_entry: tuple[_ManagedJob, int] | None = None
            with self._helper_reap_lock:
                try:
                    pid, status = os.waitpid(-1, os.WNOHANG)
                except ChildProcessError:
                    break
                except TimeoutError:
                    raise
                except OSError:
                    break
                if pid <= 0:
                    break
                job = self._pid_to_job.pop(pid, None)
                if job is not None:
                    job_entry = (job, status)
                else:
                    self._reaped_helper_statuses[pid] = status
                    while len(self._reaped_helper_statuses) > 256:
                        self._reaped_helper_statuses.pop(next(iter(self._reaped_helper_statuses)))
            if job_entry is not None:
                job, status = job_entry
                job.exit_code = os.waitstatus_to_exitcode(status)
                job.main_exited = True
                # Drain any remaining buffered pipe bytes immediately
                if job.stdout_fd is not None:
                    self._handle_job_readable(job, "stdout")
                if job.stderr_fd is not None:
                    self._handle_job_readable(job, "stderr")

    def _scan_non_proc_descendants(
        self,
        *,
        job_pgid: int,
        job_token: str,
        allow_external_busy: bool,
    ) -> list[int]:
        """Discover matching same-UID descendants on non-/proc POSIX hosts (e.g. macOS) via /bin/ps -E."""
        try:
            rc, out, err = _run_short_helper_split_posix(
                ["/bin/ps", "-E", "-ww", "-u", str(self.uid), "-o", "pid=,pgid=,stat=,command="],
                timeout_s=2.0,
                max_capture_bytes=4 * 1024 * 1024,
                wait_helper_pid=self._wait_helper_pid,
            )
        except TimeoutError:
            raise
        except OSError as exc:
            raise _ProcessObservationError(f"Cannot enumerate processes via ps: {exc}") from exc
        if rc != 0 or not out:
            diag = f"{out} [stderr: {err[:240]}]" if err else out
            raise _ProcessObservationError(f"Process scan via ps unconfirmed (exit {rc}): {diag}")
        needle = f"{REMOTE_DEV_JOB_TOKEN_ENV}={job_token}"
        pids: list[int] = []
        for raw_line in out.splitlines():
            parts = raw_line.strip().split(None, 3)
            if len(parts) < 3 or not parts[0].isdigit() or not parts[1].isdigit():
                raise _ProcessObservationError("Malformed process record from ps")
            pid, pgid, pstat = int(parts[0]), int(parts[1]), parts[2]
            cmd_env = parts[3] if len(parts) == 4 else ""
            if pid == self.pid or pid <= 1 or pstat.startswith(("Z", "X")):
                continue
            token_match = (f" {needle} " in f" {cmd_env} ")
            if allow_external_busy:
                if token_match:
                    pids.append(pid)
            elif pgid == job_pgid or token_match:
                pids.append(pid)
        return pids

    def _kill_matching_descendants_4tuple(self, job: _ManagedJob) -> int:
        """Verify 4-tuple (pid, start_ticks, boot_id, token) and SIGKILL escaped descendants."""
        allow_ext = bool(
            job.lease_attachment and job.lease_attachment.get("allow_external_busy", False)
        )
        if job.pgid is not None and not allow_ext:
            with contextlib.suppress(OSError):
                os.killpg(job.pgid, signal.SIGKILL)
        container_ref = job.container_id or job.container_name
        container_killed = (
            _signal_container_descendants_posix(container_ref, job.job_token, int(signal.SIGKILL))
            if container_ref
            else 0
        )
        if job.pgid is None:
            return container_killed
        if not sys.platform.startswith("linux"):
            alive_count = container_killed
            for pid in self._scan_non_proc_descendants(
                job_pgid=job.pgid,
                job_token=job.job_token,
                allow_external_busy=allow_ext,
            ):
                try:
                    os.kill(pid, signal.SIGKILL)
                    alive_count += 1
                except (ProcessLookupError, PermissionError):
                    continue
            return alive_count
        matches = scan_matching_descendants(
            daemon_pid=self.pid,
            my_uid=self.uid,
            job_pgid=job.pgid,
            job_start_ticks=job.start_ticks or 0,
            job_token=job.job_token,
            allow_external_busy=allow_ext or not job.start_ticks,
        )
        alive_count = container_killed
        for pid, snap_ticks in matches:
            # Real-time 4-tuple re-verification right before SIGKILL to defeat PID reuse
            cur_stat = read_proc_stat(pid)
            if cur_stat is None or cur_stat[3] != snap_ticks:
                continue
            if self.boot_id != job.boot_id:
                continue
            try:
                os.kill(pid, signal.SIGKILL)
                alive_count += 1
            except ProcessLookupError:
                continue
            except PermissionError:
                continue
        return alive_count

    def _has_live_descendants(self, job: _ManagedJob) -> bool:
        if not job.main_exited:
            return True
        container_ref = job.container_id or job.container_name
        if container_ref and _scan_container_descendants_posix(container_ref, job.job_token):
            return True
        if job.pgid is None:
            return False
        allow_ext = bool(
            job.lease_attachment and job.lease_attachment.get("allow_external_busy", False)
        )
        if not sys.platform.startswith("linux"):
            return bool(
                self._scan_non_proc_descendants(
                    job_pgid=job.pgid,
                    job_token=job.job_token,
                    allow_external_busy=allow_ext,
                )
            )
        matches = scan_matching_descendants(
            daemon_pid=self.pid,
            my_uid=self.uid,
            job_pgid=job.pgid,
            job_start_ticks=job.start_ticks or 0,
            job_token=job.job_token,
            allow_external_busy=allow_ext or not job.start_ticks,
        )
        return bool(matches)

    def _observe_live_descendants(self, job: _ManagedJob) -> bool | None:
        try:
            alive = self._has_live_descendants(job)
        except TimeoutError:
            raise
        except (OSError, _ProcessObservationError) as exc:
            job.drain_observation_error = str(exc)
            return None
        job.drain_observation_error = None
        return alive

    def _kill_observed_descendants(self, job: _ManagedJob) -> None:
        try:
            self._kill_matching_descendants_4tuple(job)
        except TimeoutError:
            raise
        except (OSError, _ProcessObservationError) as exc:
            _log_warn(f"Cannot finish signalling descendants for job {job.job_id}: {exc}")
        self._reap_children()

    def _run_exit_hooks_for_snapshot(
        self,
        *,
        job_id: str,
        exit_hooks: list[dict[str, Any]],
        drained_clean: bool,
        drain_observation_error: str | None,
    ) -> dict[str, Any]:
        results: list[dict[str, Any]] = []
        for hook in exit_hooks:
            t0 = time.monotonic()
            hook_id = str(hook.get("hook_id") or "hook")
            kind = str(hook.get("kind") or "")
            quiet_req = bool(hook.get("quiet", True))
            effective_quiet = quiet_req and drained_clean
            timeout_ms = int(hook.get("timeout_ms") or EXIT_HOOK_TIMEOUT_MS)
            entry: dict[str, Any] = {
                "hook_id": hook_id,
                "kind": kind,
                "effective_quiet": effective_quiet,
                "drained_clean": drained_clean,
                "ts": time.time(),
            }
            try:
                if kind != "hostqueue_release":
                    entry["status"] = "error"
                    entry["error"] = f"unsupported_hook_kind:{kind}"
                elif drain_observation_error is not None:
                    entry["status"] = "error"
                    entry["error"] = f"drain_observation_unavailable: {drain_observation_error}"
                else:
                    status, detail = self._run_hostqueue_release_hook(
                        hook,
                        effective_quiet=effective_quiet,
                        timeout_s=max(0.5, timeout_ms / 1000.0),
                    )
                    entry["status"] = status
                    if detail:
                        entry["detail"] = detail
            except (TimeoutError, TypeError, ValueError) as exc:
                entry["status"] = "error"
                entry["error"] = f"{type(exc).__name__}: {exc}"
            entry["duration_ms"] = round((time.monotonic() - t0) * 1000.0, 2)
            results.append(entry)

        return {
            "job_id": job_id,
            "drained_clean": drained_clean,
            "executed_at": time.time(),
            "hooks": results,
        }

    def _persist_exit_hooks_receipt(self, job: _ManagedJob, receipt: dict[str, Any]) -> None:
        job.exit_hooks_receipt = receipt
        if job.job_dir is not None:
            try:
                _atomic_write_text(
                    job.job_dir / "exit_hooks_receipt.json",
                    json.dumps(receipt, ensure_ascii=False, indent=2) + "\n",
                    mode=0o600,
                )
            except TimeoutError:
                raise
            except OSError as exc:
                _log_warn(f"Failed writing exit_hooks_receipt.json for {job.job_id}: {exc}")

    def _execute_exit_hooks(self, job: _ManagedJob) -> dict[str, Any] | None:
        if not job.exit_hooks:
            return None
        receipt = self._run_exit_hooks_for_snapshot(
            job_id=job.job_id,
            exit_hooks=[dict(h) for h in job.exit_hooks],
            drained_clean=job.drained_clean,
            drain_observation_error=job.drain_observation_error,
        )
        self._persist_exit_hooks_receipt(job, receipt)
        return receipt

    def _launch_exit_hooks_async(self, job: _ManagedJob) -> None:
        job_id = job.job_id
        hooks_snapshot = [dict(h) for h in job.exit_hooks]
        drained_clean = job.drained_clean
        drain_err = job.drain_observation_error
        wake_w = self._hook_wake_w

        def _worker() -> None:
            receipt: dict[str, Any] | None = None
            try:
                receipt = self._run_exit_hooks_for_snapshot(
                    job_id=job_id,
                    exit_hooks=hooks_snapshot,
                    drained_clean=drained_clean,
                    drain_observation_error=drain_err,
                )
            except Exception as exc:
                receipt = {
                    "job_id": job_id,
                    "drained_clean": drained_clean,
                    "executed_at": time.time(),
                    "hooks": [
                        {
                            "hook_id": "exit_hooks_worker",
                            "kind": "internal",
                            "status": "error",
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    ],
                }
            finally:
                assert receipt is not None
                with self._hook_results_lock:
                    self._completed_exit_hooks.append((job_id, receipt))
                if wake_w is not None:
                    with contextlib.suppress(BlockingIOError, OSError):
                        os.write(wake_w, b"\x01")

        thread = threading.Thread(target=_worker, name=f"exit-hooks-{job_id[:12]}", daemon=False)
        self._pending_exit_hooks[job_id] = thread
        thread.start()

    def _drain_completed_exit_hooks(self) -> None:
        with self._hook_results_lock:
            if not self._completed_exit_hooks:
                return
            completed = list(self._completed_exit_hooks)
            self._completed_exit_hooks.clear()

        for job_id, receipt in completed:
            thread = self._pending_exit_hooks.pop(job_id, None)
            if thread is not None:
                thread.join(timeout=0.05)
            job = self._jobs.get(job_id)
            if job is None:
                continue
            job.exit_hooks_pending = False
            if job.state == "stopping":
                job.state = "killed"
            elif job.exit_code == 0:
                job.state = "completed"
            else:
                job.state = "failed"
            job.finished_at = job.finished_at or time.time()
            job.drained = True
            self._persist_exit_hooks_receipt(job, receipt)
            self._release_job_lock_fd(job)
            self._persist_job_json(job)
            self._run_gc(force=False)
            self._wake_all_waiters_on_terminal(job)

    def _run_hostqueue_release_hook(
        self,
        hook: dict[str, Any],
        *,
        effective_quiet: bool,
        timeout_s: float,
    ) -> tuple[str, str | None]:
        db_path = str(hook.get("db_path") or "")
        lease_id = str(hook.get("lease_id") or "")
        epoch = str(hook.get("coordination_epoch") or "")
        fence_token = hook.get("fence_token")
        script = hook.get("host_queue_script")
        if not isinstance(script, str) or not script:
            return ("error", "host_queue_script_missing")
        if not db_path or not lease_id or not epoch or type(fence_token) is not int or fence_token <= 0:
            return ("error", "invalid_release_binding")
        try:
            if not stat.S_ISREG(os.stat(db_path).st_mode):
                return ("error", "invalid_hostqueue_db_path")
        except TimeoutError:
            raise
        except OSError as exc:
            return ("error", f"hostqueue_db_unavailable: {exc}")

        host_state_dir = str(hook.get("host_state_dir") or Path(db_path).parent)
        req = {
            "protocol_version": 2,
            "db_path": db_path,
            "host_state_dir": host_state_dir,
            "lease_id": lease_id,
        }
        deadline = time.monotonic() + timeout_s
        argv = [sys.executable, "-I", script]

        def call(action: Literal["release", "status"], **kwargs: Any) -> tuple[int, str, dict[str, Any] | None]:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _HelperExitUnconfirmed("HostQueue hook deadline expired")
            rc, out, err = _run_short_helper_split_posix(
                argv,
                timeout_s=remaining,
                stdin_bytes=json.dumps(
                    {**req, "action": action, "budget_s": max(0.001, remaining - 0.25), **kwargs},
                    separators=(",", ":"),
                ).encode("utf-8"),
                wait_helper_pid=self._wait_helper_pid,
            )
            diag = f"{out} [stderr: {err[:240]}]" if err else out
            try:
                parsed = json.loads(out)
            except json.JSONDecodeError as exc:
                return rc, f"{diag} (invalid HostQueue response JSON: {exc})", None
            if not isinstance(parsed, dict):
                return rc, diag, None
            return rc, (out if rc == 0 and parsed.get("ok") is True else diag), parsed

        def matches_binding(reply: dict[str, Any], lease: Any) -> bool:
            # Earlier helpers identify the queue through the request's DB path and epoch.
            return (
                reply.get("coordination_epoch") == epoch
                and reply.get("host_state_dir", host_state_dir) == host_state_dir
                and isinstance(lease, dict) and lease.get("lease_id") == lease_id
                and type(lease.get("fence_token")) is int and lease["fence_token"] == fence_token
            )

        try:
            rc, out, reply = call("release", expected_epoch=epoch, fence_token=fence_token, quiet=effective_quiet)
            if rc == 0 and reply is not None and reply.get("ok") is True:
                lease = reply.get("lease")
                if not matches_binding(reply, lease):
                    return ("error", f"invalid_release_ack: {out}")
                lease_state = lease.get("state")
                if lease_state == "orphaned_busy":
                    return ("orphaned_busy", out)
                if lease_state == "released":
                    return ("ok", out)
                if lease_state == "expired":
                    return ("already_released", out)
                return ("error", f"invalid_release_ack: {out}")
            if rc == 0 and reply is None:
                return ("error", f"missing_release_ack: {out}")
            code = reply.get("error_code") if reply is not None else None
            if code in ("fence_mismatch", "epoch_mismatch"):
                rc, status_out, status = call("status")
                if (
                    rc == 0 and status is not None and status.get("ok") is True
                    and status.get("initialized") is True
                    and isinstance(status.get("leases"), list) and len(status["leases"]) == 1
                ):
                    lease = status["leases"][0]
                    if (
                        matches_binding(status, lease)
                        and lease.get("state") in ("released", "expired")
                    ):
                        return ("already_released", status_out)
                return ("error", f"stale_release_ownership:{code}: {status_out}")
            return ("error", f"script_rc={rc}: {out}")
        except TimeoutError:
            raise
        except OSError as exc:
            return ("error", f"release_unconfirmed: {exc}")

    def _finalize_job(self, job: _ManagedJob) -> None:
        if job.drained:
            return
        # Close remaining streams & logs
        self._close_job_stream_fd(job, "stdout")
        self._close_job_stream_fd(job, "stderr")
        self._close_job_stdin(job)
        if job.fifo_read_fd is not None:
            with contextlib.suppress(OSError):
                os.close(job.fifo_read_fd)
            job.fifo_read_fd = None

        # Verify service_ports closed via /proc/net/tcp{,6}
        if job.lease_attachment and job.lease_attachment.get("service_ports"):
            still_open = check_listening_ports_from_proc(job.lease_attachment["service_ports"])
            if still_open:
                job.drained_clean = False

        # A cleanly drained job must relinquish its anchor before HostQueue checks it.
        if job.drained_clean:
            self._release_job_lock_fd(job)
        if job.exit_hooks:
            if not job.promoted_to_disk:
                # Exit hooks require receipt persistence on disk if job_dir wasn't created yet
                job.job_dir = self.jobs_dir / job.job_id
                job.job_dir.mkdir(parents=True, exist_ok=True)
            if job.drain_observation_error is None and self._hook_wake_w is not None:
                job.finished_at = time.time()
                if job.stdout_log is not None:
                    job.stdout_log.flush_ledger(peer=job.stderr_log)
                    job.stdout_log.close()
                if job.stderr_log is not None:
                    job.stderr_log.close()
                job.exit_hooks_pending = True
                self._persist_job_json(job)
                self._launch_exit_hooks_async(job)
                return
            if job.state == "stopping":
                job.state = "killed"
            elif job.exit_code == 0:
                job.state = "completed"
            else:
                job.state = "failed"
            job.finished_at = time.time()
            if job.drain_observation_error is not None:
                job.lease_error = f"drain_observation_unavailable: {job.drain_observation_error}"
            if job.stdout_log is not None:
                job.stdout_log.flush_ledger(peer=job.stderr_log)
                job.stdout_log.close()
            if job.stderr_log is not None:
                job.stderr_log.close()
            self._execute_exit_hooks(job)
        else:
            if job.state == "stopping":
                job.state = "killed"
            elif job.exit_code == 0:
                job.state = "completed"
            else:
                job.state = "failed"
            job.finished_at = time.time()
            if job.drain_observation_error is not None:
                job.lease_error = f"drain_observation_unavailable: {job.drain_observation_error}"
            if job.stdout_log is not None:
                job.stdout_log.flush_ledger(peer=job.stderr_log)
                job.stdout_log.close()
            if job.stderr_log is not None:
                job.stderr_log.close()

        job.drained = True
        self._release_job_lock_fd(job)

        self._persist_job_json(job)
        self._run_gc(force=False)
        self._wake_all_waiters_on_terminal(job)

    # -----------------------------------------------------------------------
    # Timer ticks & SupervisorWakeup notifications
    # -----------------------------------------------------------------------
    def _tick_timers(self) -> None:
        now = time.monotonic()
        for job in list(self._jobs.values()):
            # 1. Gated job deadline expiry
            if job.state == "prepared" and job.gate_deadline_mono is not None:
                if now >= job.gate_deadline_mono:
                    job.state = "killed"
                    job.drained = True
                    job.finished_at = time.time()
                    self._persist_job_json(job)
                continue

            # 2. Hard timeout_ms enforcement
            if (
                job.state == "running"
                and not job.main_exited
                and not job.exit_hooks_pending
                and job.hard_timeout_mono is not None
                and now >= job.hard_timeout_mono
            ):
                self._initiate_stop(job, grace_s=STOP_GRACE_S, drain_s=STOP_DRAIN_S)

            # 3. FastLane yield_ms expiry -> in-place promotion to BgRunning (0 reparent!)
            if (
                job.state == "running"
                and not job.promoted_to_disk
                and not job.main_exited
                and job.yield_deadline_mono is not None
                and now >= job.yield_deadline_mono
            ):
                self._promote_to_disk(job)
                self._wake_fast_waiters_as_background(job)

            # 4. Local 30s lease heartbeat (zero SSH traffic)
            if (
                job.state == "running"
                and not job.main_exited
                and not job.exit_hooks_pending
                and job.lease_attachment is not None
            ):
                hb = float(job.lease_attachment.get("heartbeat_interval_s", HEARTBEAT_INTERVAL_S))
                if (now - job.last_heartbeat_mono) >= max(1.0, hb):
                    job.last_heartbeat_mono = now
                    self._send_local_heartbeat(job)

            # 5. Stopping / Draining progression
            if job.state == "stopping" and not job.drained and not job.exit_hooks_pending:
                if (
                    job.stop_grace_deadline_mono is not None
                    and now >= job.stop_grace_deadline_mono
                ):
                    job.stop_sigkill_sent = True
                    self._kill_observed_descendants(job)

                alive = self._observe_live_descendants(job)
                if alive is False:
                    job.drained_clean = True
                    self._finalize_job(job)
                elif job.stop_drain_deadline_mono is not None and now >= job.stop_drain_deadline_mono:
                    job.drained_clean = False
                    self._finalize_job(job)
            elif job.main_exited and not job.drained and not job.exit_hooks_pending:
                alive = self._observe_live_descendants(job)
                if alive is not False:
                    if job.stop_drain_deadline_mono is None:
                        job.stop_drain_deadline_mono = now + STOP_DRAIN_S
                    self._kill_observed_descendants(job)
                    alive = self._observe_live_descendants(job)

                if alive is False or (
                    job.stop_drain_deadline_mono is not None and now >= job.stop_drain_deadline_mono
                ):
                    job.drained_clean = alive is False
                    self._finalize_job(job)

        # Wake timed-out wait_event / stop waiters
        remaining_waiters: list[_Waiter] = []
        for waiter in self._waiters:
            if waiter.conn.closed:
                continue
            if now >= waiter.deadline_mono and waiter.kind in ("wait_event", "stop"):
                job = self._jobs.get(waiter.job_id)
                if job is None:
                    self._send_reply(waiter.conn, {"ok": False, "error": "job_disappeared"})
                elif waiter.kind == "stop":
                    self._send_reply(waiter.conn, {"ok": True, "job": job.to_state_dict()})
                else:
                    self._send_reply(
                        waiter.conn,
                        self._build_output_chunk(
                            job,
                            cursor=waiter.cursor,
                            stderr_cursor=waiter.stderr_cursor,
                            tail_lines=waiter.tail_lines,
                            filter_pattern=waiter.filter_pattern,
                            full=waiter.full,
                        ),
                    )
                continue
            remaining_waiters.append(waiter)
        self._waiters = remaining_waiters

    def _send_local_heartbeat(self, job: _ManagedJob) -> None:
        la = job.lease_attachment
        if not la:
            return
        script = la.get("host_queue_script")
        if not script or not os.path.isfile(str(script)):
            job.lease_heartbeat_error = "host_queue_script_missing"
            _log_warn(
                f"lease heartbeat skipped for job {job.job_id}: host_queue_script missing ({script!r})"
            )
            self._persist_job_json(job)
            return
        db_path = str(la.get("db_path", ""))
        raw_token = la.get("fence_token", 0)
        if isinstance(raw_token, bool) or not isinstance(raw_token, (int, str)):
            fence_token = None
        else:
            try:
                fence_token = int(raw_token)
            except ValueError:
                fence_token = None
        if fence_token is None:
            job.lease_heartbeat_error = "invalid_fence_token"
            _log_warn(f"lease heartbeat invalid fence_token for job {job.job_id}; stopping workload")
            if job.state == "running":
                self._initiate_stop(
                    job,
                    grace_s=float(la.get("stop_grace_s", STOP_GRACE_S)),
                    drain_s=float(la.get("stop_drain_s", STOP_DRAIN_S)),
                )
            else:
                self._persist_job_json(job)
            return
        req_payload: dict[str, Any] = {
            "protocol_version": 2,
            "action": "heartbeat",
            "db_path": db_path,
            "host_state_dir": str(la.get("host_state_dir") or (Path(db_path).parent if db_path else "")),
            "lease_id": str(la.get("lease_id", "")),
            "expected_epoch": str(la.get("coordination_epoch", "") or "auto"),
            "fence_token": fence_token,
        }
        if la.get("expected_phy_ids") is not None:
            req_payload["expected_phy_ids"] = list(la["expected_phy_ids"])
        argv = [sys.executable, "-I", str(script)]
        try:
            rc, out, _ = _run_short_helper_split_posix(
                argv,
                timeout_s=5.0,
                stdin_bytes=json.dumps(req_payload, separators=(",", ":")).encode("utf-8"),
                wait_helper_pid=self._wait_helper_pid,
            )
        except TimeoutError:
            raise
        except (OSError, ValueError) as exc:
            job.lease_heartbeat_error = f"heartbeat_exec_failed:{type(exc).__name__}"
            _log_warn(
                f"lease heartbeat helper failed for job {job.job_id} (lease={la.get('lease_id')}): "
                f"{type(exc).__name__}: {exc}"
            )
            self._persist_job_json(job)
            return

        parsed = _parse_helper_json(out)
        if rc == 0 and isinstance(parsed, dict) and parsed.get("ok") is True:
            return

        if isinstance(parsed, dict) and (
            parsed.get("ok") is False or parsed.get("error_code") in _LEASE_REJECTION_CODES
        ):
            raw_code = parsed.get("error_code")
            err_code = (
                str(raw_code).strip()
                if isinstance(raw_code, str) and raw_code.strip()
                else "heartbeat_rejected"
            )
            job.lease_heartbeat_error = err_code
            _log_warn(
                f"lease heartbeat rejected for job {job.job_id} (lease={la.get('lease_id')}): "
                f"{err_code}; stopping workload"
            )
            grace_s = float(la.get("stop_grace_s", STOP_GRACE_S))
            drain_s = float(la.get("stop_drain_s", STOP_DRAIN_S))
            if job.state == "running":
                self._initiate_stop(job, grace_s=grace_s, drain_s=drain_s)
            else:
                self._persist_job_json(job)
            return

        err_code = f"heartbeat_helper_error:rc={rc}"
        job.lease_heartbeat_error = err_code
        _log_warn(
            f"lease heartbeat unexpected response for job {job.job_id} (lease={la.get('lease_id')}): "
            f"rc={rc} out={out[:200]!r}"
        )
        self._persist_job_json(job)

    def _wake_fast_waiters_as_background(self, job: _ManagedJob) -> None:
        remaining: list[_Waiter] = []
        for waiter in self._waiters:
            if waiter.job_id == job.job_id and waiter.kind == "fast":
                chunk = self._build_output_chunk(
                    job,
                    cursor=0,
                    stderr_cursor=0,
                    filter_pattern=None,
                    full=False,
                )
                self._send_reply(
                    waiter.conn,
                    {
                        "ok": True,
                        "mode": "background",
                        **job.to_state_dict(),
                        "stdout": chunk["stdout"],
                        "stderr": chunk["stderr"],
                        "cursor": chunk["cursor"],
                        "stderr_cursor": chunk["stderr_cursor"],
                        "truncated": chunk["truncated"],
                    },
                )
            else:
                remaining.append(waiter)
        self._waiters = remaining

    def _wake_event_waiters(self, job: _ManagedJob) -> None:
        remaining: list[_Waiter] = []
        for waiter in self._waiters:
            has_new_out = waiter.cursor is None or job.stdout_logical_bytes() > waiter.cursor
            has_new_err = (
                waiter.stderr_cursor is not None and job.stderr_logical_bytes() > waiter.stderr_cursor
            )
            if (
                waiter.job_id == job.job_id
                and waiter.kind == "wait_event"
                and not waiter.until_exit
                and (has_new_out or has_new_err)
            ):
                self._send_reply(
                    waiter.conn,
                    self._build_output_chunk(
                        job,
                        cursor=waiter.cursor,
                        stderr_cursor=waiter.stderr_cursor,
                        tail_lines=waiter.tail_lines,
                        filter_pattern=waiter.filter_pattern,
                        full=waiter.full,
                    ),
                )
                continue
            remaining.append(waiter)
        self._waiters = remaining

    def _wake_all_waiters_on_terminal(self, job: _ManagedJob) -> None:
        remaining: list[_Waiter] = []
        for waiter in self._waiters:
            if waiter.job_id != job.job_id:
                remaining.append(waiter)
                continue
            if waiter.kind == "fast":
                chunk = self._build_output_chunk(
                    job, cursor=0, stderr_cursor=0, filter_pattern=None, full=False
                )
                if chunk["truncated"]:
                    self._promote_to_disk(job)
                    assert job.stdout_log is not None and job.stderr_log is not None
                    job.stdout_log.flush_ledger(peer=job.stderr_log)
                    job.stdout_log.close()
                    job.stderr_log.close()
                else:
                    job.fast_stdout.drain_bytes()
                    job.fast_stderr.drain_bytes()
                self._send_reply(
                    waiter.conn,
                    {
                        "ok": True,
                        "mode": "background" if job.promoted_to_disk else "fast_done",
                        **job.to_state_dict(),
                        "stdout": chunk["stdout"],
                        "stderr": chunk["stderr"],
                        "cursor": chunk["cursor"],
                        "stderr_cursor": chunk["stderr_cursor"],
                        "truncated": chunk["truncated"],
                    },
                )
            elif waiter.kind == "stop":
                self._send_reply(waiter.conn, {"ok": True, "job": job.to_state_dict()})
            else:
                self._send_reply(
                    waiter.conn,
                    self._build_output_chunk(
                        job,
                        cursor=waiter.cursor,
                        stderr_cursor=waiter.stderr_cursor,
                        tail_lines=waiter.tail_lines,
                        filter_pattern=waiter.filter_pattern,
                        full=waiter.full,
                    ),
                )
        self._waiters = remaining

    # -----------------------------------------------------------------------
    # Bounded paginated GC (300s cooldown, 2.0s budget, 6 safety assertions)
    # -----------------------------------------------------------------------
    def _run_gc(self, *, force: bool = False) -> dict[str, int]:
        result = {"removed": 0, "scanned": 0}
        if not self.jobs_dir.is_dir():
            return result
        now = time.time()
        hk_path = self.jobs_dir / ".housekeeping.json"
        if not force and hk_path.is_file():
            try:
                hk = json.loads(hk_path.read_text(encoding="utf-8"))
                if (now - float(hk.get("last_gc_at", 0.0))) < _GC_COOLDOWN_S:
                    return result
            except TimeoutError:
                raise
            except (OSError, json.JSONDecodeError, ValueError) as exc:
                _log_warn(f"housekeeping file unreadable/corrupt ({hk_path}): {type(exc).__name__}: {exc}")

        budget_end = time.monotonic() + _GC_BUDGET_S
        candidates: list[tuple[float, int, Path]] = []
        total_disk = 0
        try:
            with os.scandir(self.jobs_dir) as it:
                for entry in it:
                    if time.monotonic() >= budget_end or result["scanned"] >= _GC_PAGE_SIZE:
                        break
                    if entry.name.startswith(".") or not entry.is_dir(follow_symlinks=False):
                        continue
                    result["scanned"] += 1
                    jdir = Path(entry.path)
                    # Assertion 1: owned by my_uid
                    try:
                        st = entry.stat(follow_symlinks=False)
                    except TimeoutError:
                        raise
                    except OSError as exc:
                        _log_warn(f"gc_job_cleanup_failed: {type(exc).__name__}")
                        continue
                    if st.st_uid != self.uid:
                        continue
                    # Assertion 3: no .retain marker
                    if (jdir / ".retain").exists():
                        continue
                    # Assertion 4: not active in memory
                    mem_job = self._jobs.get(entry.name)
                    if mem_job is not None and (mem_job.state not in _TERMINAL_STATES or not mem_job.drained):
                        continue
                    # Assertion 2: job.json terminal & non-unknown
                    try:
                        jjson = self._load_disk_job_state(entry.name)
                    except ValueError as exc:
                        _log_warn(f"GC retained job directory {jdir}: {exc}")
                        result["state_errors"] = result.get("state_errors", 0) + 1
                        continue
                    if jjson is None or jjson.get("state") not in _TERMINAL_STATES:
                        continue
                    # Assertion 5: job.lock not held
                    lpath = jdir / "job.lock"
                    if lpath.is_file():
                        lfd = os.open(lpath, os.O_RDWR)
                        try:
                            fcntl.flock(lfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            fcntl.flock(lfd, fcntl.LOCK_UN)
                        except TimeoutError:
                            raise
                        except (BlockingIOError, OSError):
                            os.close(lfd)
                            continue
                        os.close(lfd)
                    sz = sum(
                        f.stat().st_size
                        for f in jdir.iterdir()
                        if f.is_file() and not f.is_symlink()
                    )
                    total_disk += sz
                    fin_ts = float(jjson.get("finished_at") or st.st_mtime)
                    candidates.append((fin_ts, sz, jdir))
        except TimeoutError:
            raise
        except OSError:
            return result

        # Sort newest first; keep <=128 and <=7d and <=2 GiB
        candidates.sort(key=lambda item: item[0], reverse=True)
        kept_bytes = 0
        for idx, (fin_ts, sz, jdir) in enumerate(candidates):
            if time.monotonic() >= budget_end:
                break
            expired = (now - fin_ts) > _GC_MAX_AGE_S
            over_count = idx >= _GC_MAX_TERMINAL
            over_disk = (kept_bytes + sz) > _GC_MAX_TOTAL_BYTES
            if expired or over_count or over_disk:
                # Assertion 6: atomic rename to .trash-<job>-<ts> then rmtree
                trash = self.jobs_dir / f".trash-{jdir.name}-{time.time_ns()}"
                try:
                    os.rename(jdir, trash)
                    shutil.rmtree(trash)
                    result["removed"] += 1
                except TimeoutError:
                    raise
                except OSError as exc:
                    _log_warn(f"Job GC cleanup failed for {jdir.name}: errno={exc.errno}")
            else:
                kept_bytes += sz

        with contextlib.suppress(OSError):
            _atomic_write_text(
                hk_path,
                json.dumps({"last_gc_at": now, **result}) + "\n",
                mode=0o600,
            )
        return result

    def _cleanup(self) -> None:
        if self._pending_exit_hooks:
            max_wait_s = max(
                (EXIT_HOOK_TIMEOUT_MS / 1000.0) + 1.0,
                max(
                    (
                        sum(max(0.5, int(h.get("timeout_ms") or EXIT_HOOK_TIMEOUT_MS) / 1000.0) for h in j.exit_hooks)
                        + 1.0
                        for jid, j in self._jobs.items()
                        if jid in self._pending_exit_hooks
                    ),
                    default=0.0,
                ),
            )
            join_deadline = time.monotonic() + max_wait_s
            for thread in list(self._pending_exit_hooks.values()):
                rem = max(0.0, join_deadline - time.monotonic())
                thread.join(timeout=rem)
        self._drain_completed_exit_hooks()
        for job in list(self._jobs.values()):
            self._close_job_stream_fd(job, "stdout")
            self._close_job_stream_fd(job, "stderr")
            self._close_job_stdin(job)
            if job.fifo_read_fd is not None:
                with contextlib.suppress(OSError):
                    os.close(job.fifo_read_fd)
                job.fifo_read_fd = None
            if job.stdout_log is not None:
                job.stdout_log.close()
            if job.stderr_log is not None:
                job.stderr_log.close()
            if job.lock_fd is not None:
                with contextlib.suppress(OSError):
                    fcntl.flock(job.lock_fd, fcntl.LOCK_UN)
                    os.close(job.lock_fd)
                job.lock_fd = None
        for conn in list(self._clients.values()):
            self._close_client(conn)
        if self._server_sock is not None:
            with contextlib.suppress(KeyError, ValueError, OSError):
                self._sel.unregister(self._server_sock)
            with contextlib.suppress(OSError):
                self._server_sock.close()
            self._server_sock = None
        with contextlib.suppress(OSError):
            if self.sock_path.exists():
                self.sock_path.unlink()
        if self._sig_r is not None:
            with contextlib.suppress(ValueError, OSError):
                signal.set_wakeup_fd(-1)
            with contextlib.suppress(KeyError, ValueError, OSError):
                self._sel.unregister(self._sig_r)
            os.close(self._sig_r)
            self._sig_r = None
        if self._sig_w is not None:
            os.close(self._sig_w)
            self._sig_w = None
        if self._hook_wake_r is not None:
            with contextlib.suppress(KeyError, ValueError, OSError):
                self._sel.unregister(self._hook_wake_r)
            os.close(self._hook_wake_r)
            self._hook_wake_r = None
        if self._hook_wake_w is not None:
            os.close(self._hook_wake_w)
            self._hook_wake_w = None
        self._sel.close()
        if self._lock_fd is not None:
            with contextlib.suppress(OSError):
                fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
                os.close(self._lock_fd)
            self._lock_fd = None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Standalone MindIE remote subreaper daemon.")
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--jobs-dir", type=Path, default=None)
    parser.add_argument("--idle-exit-s", type=float, default=IDLE_EXIT_S)
    args = parser.parse_args(argv)
    daemon = SubreaperDaemon(
        run_dir=args.run_dir,
        jobs_dir=args.jobs_dir,
        idle_exit_s=args.idle_exit_s,
    )
    return daemon.serve_forever()


if __name__ == "__main__":
    raise SystemExit(main())
