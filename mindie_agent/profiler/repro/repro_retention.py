# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Bounded retention for the reproducer short root (CAS and diff slots).

[Role]
  Evict expired or excess ``<sha>/repro.py`` + ``manifest.json`` pairs and
  ``diff/<id>/diff.json`` slots from the short root so ``/tmp/mprof`` stays bounded.
[Invariants]
  * Keep <= ``max_entries`` slots per kind and evict slots older than ``max_age_days``.
  * Refuse symlinked or reparse-point roots/slots/leaves; validate regular leaves before
    atomic ``.trash-*`` detach under locks; unexpected payloads keep the whole slot.
  * Active state stays untouched: commit-registry inodes, registered slots, locked
    ``.write-<slot>-*`` markers, held ``.pin-<slot>.lock`` OS locks, and live PID leases.
[Timeouts & Locks]
  The process-local ownership lock plus ``<root>/.retention.lock`` guard eviction,
  pin sealing, reuse verification, and unleased rollback; ``TimeoutError`` propagates.
[Side-Effect Policy]
  Removes only expired/excess slots and owned trash siblings inside the short root;
  never mutates network, caller output paths, or the index leaf.
"""
from __future__ import annotations

import atexit
from collections.abc import Iterator
import contextlib
import json
import re
import io
import logging
import os
from pathlib import Path
import stat
import threading
import time
import uuid

from mindie_agent.core.io import safe_read_bounded
from mindie_agent.core.outcome import PreconditionError
from mindie_agent.profiler.sources.atomic_io import unlink_quiet
from mindie_agent.profiler.sources.storage_locks import (
    close_lock_fd, exclusive_lock, open_lock_file, process_exited, try_lock_fd, unlock_fd,
)

_LOGGER = logging.getLogger(__name__)

PRUNE_MAX_ENTRIES = 64
PRUNE_MAX_AGE_DAYS = 14.0
_SECONDS_PER_DAY = 86400.0
_CAS_LEAVES = ("repro.py", "manifest.json")
_DIFF_DIRECTORY = "diff"
_DIFF_LEAVES = ("diff.json",)
_SLOT_LEAVES = _CAS_LEAVES + _DIFF_LEAVES
_RETENTION_LOCK_NAME = ".retention.lock"
_TRASH_PREFIX = ".trash-"
_WRITE_MARKER_INFIX = ".write-"
_PIN_MARKER_PREFIX = ".pin-"
_LOCK_SUFFIX = ".lock"
_STALE_WRITE_MARKER_S = 3600.0
_REPARSE_ATTRIBUTE = stat.FILE_ATTRIBUTE_REPARSE_POINT
_PINS: dict[tuple[str, str], int] = {}
_PIN_REFS: dict[tuple[str, str], int] = {}
_PIN_LOCAL = threading.local()
_PIN_LOCK = threading.Lock()


def _is_symlink_or_reparse(info: os.stat_result, path: Path | None = None) -> bool:
    """Detect POSIX symlinks and Windows reparse points/junctions."""
    if stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_reparse_tag", 0)):
        return True
    if int(getattr(info, "st_file_attributes", 0) or 0) & _REPARSE_ATTRIBUTE:
        return True
    isjunction = getattr(os.path, "isjunction", None)
    if isjunction is None or path is None:
        return False
    try: return bool(isjunction(path))
    except TimeoutError: raise
    except (OSError, ValueError): return False


def _safe_directory(path: Path) -> bool:
    try: info = os.lstat(path)
    except TimeoutError: raise
    except OSError: return False
    return stat.S_ISDIR(info.st_mode) and not _is_symlink_or_reparse(info, path)


def _live_registered() -> set[Path]:
    return {Path(str(entry.get(key))).parent
            for entry in repro_storage._REGISTRY.values()
            for key in ("artifact_path", "manifest_path") if entry.get(key)}


def _entry_age_seconds(entry: Path, leaves: tuple[str, ...], now: float) -> float | None:
    newest = None
    for name in leaves:
        try: info = os.lstat(entry / name)
        except FileNotFoundError: continue
        except TimeoutError: raise
        except OSError: continue
        if stat.S_ISREG(info.st_mode):
            newest = info.st_mtime if newest is None else max(newest, info.st_mtime)
    if newest is None:
        try: newest = os.lstat(entry).st_mtime
        except TimeoutError: raise
        except OSError: return None
    return max(0.0, now - newest)


def _entry_locked(entry: Path) -> bool:
    markers = (entry / ".lock", entry.with_name(f".{entry.name}.lock"))
    if any(repro_storage.path_lexists(marker) for marker in markers):
        return True
    try: children = list(entry.parent.iterdir())
    except TimeoutError: raise
    except OSError: return True
    prefixes = (f"{_WRITE_MARKER_INFIX}{entry.name}-", f".{entry.name}{_WRITE_MARKER_INFIX}")
    return any(child.name.startswith(prefixes) for child in children)


def _validated_leaves(entry: Path, leaves: tuple[str, ...]) -> dict[Path, tuple[int, int]] | None:
    """Return leaf inode receipts only for a closed set of regular files."""
    try: names = {child.name for child in entry.iterdir()}
    except TimeoutError: raise
    except OSError: return None
    if names != set(leaves):
        return None
    receipts: dict[Path, tuple[int, int]] = {}
    for name in leaves:
        path = entry / name
        try: info = os.lstat(path)
        except TimeoutError: raise
        except OSError: return None
        if not stat.S_ISREG(info.st_mode) or _is_symlink_or_reparse(info, path):
            return None
        receipts[path] = (info.st_dev, info.st_ino)
    return receipts or None


def _owned_slot(entry: Path, leaves: tuple[str, ...], *, slot_name: str) -> bool:
    pattern = r"[0-9a-f]{12}" if leaves == _CAS_LEAVES else r"[A-Za-z0-9_-]+"
    if re.fullmatch(pattern, slot_name) is None:
        return False
    try:
        manifest_name = "manifest.json" if leaves == _CAS_LEAVES else "diff.json"
        manifest = safe_read_bounded(entry / manifest_name, root=entry, max_bytes=4 * 1024 * 1024)
        if manifest.truncated:
            return False
        doc = json.loads(manifest.data)
        if not isinstance(doc, dict):
            return False
        if leaves == _DIFF_LEAVES:
            return doc == {} or doc.get("schema") == "mindie-profiler-diff/1"
        script_path = entry / "repro.py"
        digests = [doc[key] for key in ("repro_sha256", "script_sha256") if key in doc]
        if not digests:
            return script_path.is_file()
        script = safe_read_bounded(script_path, root=entry, max_bytes=4 * 1024 * 1024)
        if script.truncated:
            return False
        digest = repro_storage._sha256(script.data)
        return digest.removeprefix("sha256:")[:12] == slot_name and all(
            declared == digest for declared in digests
        )
    except TimeoutError:
        raise
    except (OSError, ValueError, PreconditionError):
        return False


def _pin_path(entry: Path) -> Path:
    return entry.with_name(f"{_PIN_MARKER_PREFIX}{entry.name}{_LOCK_SUFFIX}")


def _pin_key(entry: Path) -> tuple[str, str]:
    try: base = str(entry.parent.resolve())
    except TimeoutError: raise
    except (OSError, RuntimeError): base = os.path.abspath(entry.parent)
    return base, entry.name


def _close_lock(fd: int) -> None:
    try: unlock_fd(fd)
    finally: close_lock_fd(fd)


def _local_pins() -> dict[tuple[str, str], int]:
    pins = getattr(_PIN_LOCAL, "pins", None)
    if pins is None:
        pins = {}
        _PIN_LOCAL.pins = pins
    return pins


def _hold_pin(entry: Path) -> None:
    """Cache one refcounted shared OS lease so eviction skips a live slot."""
    key = _pin_key(entry)
    with _PIN_LOCK:
        if key not in _PINS:
            while len(_PINS) >= PRUNE_MAX_ENTRIES:
                victim = next((k for k in _PINS if _PIN_REFS.get(k, 0) <= 0), None)
                if victim is None: break
                _PIN_REFS.pop(victim, None)
                _close_lock(_PINS.pop(victim))
            fd = open_lock_file(_pin_path(entry), append=True)
            if fd is None: return
            if not try_lock_fd(fd, exclusive=False):
                close_lock_fd(fd)
                return
            _PINS[key] = fd
        _PIN_REFS[key] = _PIN_REFS.get(key, 0) + 1
        mine = _local_pins()
        mine[key] = mine.get(key, 0) + 1


def _drop_pin(entry: Path) -> None:
    key, fd = _pin_key(entry), None
    with _PIN_LOCK:
        mine = _local_pins()
        own = mine.get(key, 0)
        if own <= 0: return
        if own == 1: mine.pop(key, None)
        else: mine[key] = own - 1
        refs = _PIN_REFS.get(key, 1) - 1
        if refs > 0 and key in _PINS: _PIN_REFS[key] = refs
        else:
            _PIN_REFS.pop(key, None)
            fd = _PINS.pop(key, None)
    if fd is not None: _close_lock(fd)


def _lease_pids(fd: int) -> list[int] | None:
    """Read every PID token; ``None`` means the lease state is unknown."""
    pids: list[int] = []
    carry = b""
    def take(token: bytes) -> None:
        if token.isdigit():
            try: pids.append(int(token))
            except ValueError: pass
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        while True:
            chunk = os.read(fd, io.DEFAULT_BUFFER_SIZE)
            if not chunk:
                break
            normalized = (carry + chunk).replace(b"\0", b" ")
            parts = normalized.split()
            carry = b""
            if normalized and not normalized[-1:].isspace():
                carry = parts.pop() if parts else normalized
            for part in parts:
                take(part)
        if carry:
            take(carry)
    except TimeoutError:
        raise
    except OSError as exc:
        return [] if isinstance(exc, FileNotFoundError) else None
    return list(dict.fromkeys(pids))


def _write_lease_bytes(fd: int, payload: bytes) -> bool:
    view = memoryview(payload)
    while view:
        written = os.write(fd, view)
        if written <= 0:
            return False
        view = view[written:]
    return True


def _rewrite_lease(fd: int, pids: list[int]) -> None:
    end, tail_written = None, False
    try:
        if not pids:
            os.ftruncate(fd, 0)
            return
        end = os.fstat(fd).st_size
        payload = "".join(f"{pid}\n" for pid in pids).encode("ascii")
        newline = payload[-1:]
        os.lseek(fd, end, os.SEEK_SET)
        if not _write_lease_bytes(fd, newline + payload):
            os.ftruncate(fd, end)
            return
        tail_written = True
        os.lseek(fd, 0, os.SEEK_SET)
        if _write_lease_bytes(fd, payload + newline):
            os.ftruncate(fd, len(payload))
    except TimeoutError:
        raise
    except OSError:
        if end is not None and not tail_written:
            try:
                os.ftruncate(fd, end)
            except TimeoutError:
                raise
            except OSError:
                pass


def _seal_fd(fd: int) -> bool:
    start, sealed = None, False
    try:
        start = os.fstat(fd).st_size
        pids = _lease_pids(fd)
        if (pids is not None and os.getpid() in pids) or _write_lease_bytes(
                fd, f"{os.getpid()}\n".encode("ascii")):
            sealed = True
            return True
        return False
    except TimeoutError:
        raise
    except OSError:
        return False
    finally:
        if not sealed and start is not None:
            try:
                os.ftruncate(fd, start)
            except TimeoutError:
                raise
            except OSError:
                pass


def _append_lease(entry: Path) -> bool:
    fd = open_lock_file(_pin_path(entry), append=True)
    if fd is None:
        return False
    try: return _seal_fd(fd)
    finally: close_lock_fd(fd)


def _seal_pin(entry: Path) -> bool:
    """Hand a held shared OS lock off to a PID lease, then release the lock."""
    key, shared = _pin_key(entry), False
    with _PIN_LOCK:
        mine = _local_pins()
        own = mine.get(key, 0)
        if own > 0:
            if own == 1: mine.pop(key, None)
            else: mine[key] = own - 1
            refs = _PIN_REFS.get(key, 1) - 1
            shared = refs > 0 and key in _PINS
            if shared:
                _PIN_REFS[key] = refs
                fd = _PINS[key]
            else:
                _PIN_REFS.pop(key, None)
                fd = _PINS.pop(key, None)
        else: fd = None
    if fd is None: return _append_lease(entry)
    try: return _seal_fd(fd)
    finally:
        if not shared: _close_lock(fd)


def _release_pins() -> None:
    with _PIN_LOCK:
        fds = list(_PINS.values())
        _PINS.clear()
        _PIN_REFS.clear()
    _local_pins().clear()
    for fd in fds: _close_lock(fd)


def _slot_pinned(entry: Path) -> bool:
    """True when a live process holds the OS pin or its PID lease."""

    path = _pin_path(entry)
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return False
    except TimeoutError:
        raise
    except OSError:
        return True
    if not stat.S_ISREG(info.st_mode) or _is_symlink_or_reparse(info, path):
        return True
    fd = open_lock_file(path, create=False)
    if fd is None:
        return True
    free = False
    try:
        free = try_lock_fd(fd, exclusive=True)
        if not free:
            return True
        pids = _lease_pids(fd)
        if pids is None:
            return True  # Unreadable lease: never clear or evict a possibly live slot.
        live = [pid for pid in pids if process_exited(pid) is not True]
        if live:
            if len(live) < len(pids):
                _rewrite_lease(fd, live)
            return True
        _rewrite_lease(fd, live)
        if os.name != "nt":
            unlink_quiet(path)
    finally:
        if free:
            unlock_fd(fd)
        close_lock_fd(fd)
    if free and os.name == "nt":
        unlink_quiet(path)
    return False


def _touch(path: Path) -> None:
    """Refresh one regular leaf; Windows cannot pass ``follow_symlinks``."""

    try:
        if os.utime in os.supports_follow_symlinks:
            os.utime(path, None, follow_symlinks=False)
        else:
            os.utime(path, None)
    except TimeoutError:
        raise
    except (NotImplementedError, OSError, ValueError):
        pass


def _refresh_slot(entry: Path) -> None:
    """Touch regular leaves and the slot directory so reuse restarts the age."""

    for name in _SLOT_LEAVES:
        path = entry / name
        try:
            info = os.lstat(path)
        except FileNotFoundError:
            continue
        except TimeoutError:
            raise
        except OSError:
            continue
        if stat.S_ISREG(info.st_mode) and not _is_symlink_or_reparse(info, path):
            _touch(path)
    try:
        info = os.lstat(entry)
    except TimeoutError:
        raise
    except OSError:
        return
    if stat.S_ISDIR(info.st_mode) and not _is_symlink_or_reparse(info, entry):
        _touch(entry)


def note_reused_slot(leaf: Path, expected_inode: tuple[int, int]) -> bool:
    """Confirm ``leaf`` still owns ``expected_inode`` under the retention lock, then lease."""

    entry = leaf.parent
    base = entry.parent
    if not _safe_directory(base):
        return False
    with exclusive_lock(base / _RETENTION_LOCK_NAME, blocking=True, require_os=True) as locked:
        if not locked:
            return False
        try:
            info = os.lstat(leaf)
        except FileNotFoundError:
            return False
        except TimeoutError:
            raise
        except OSError:
            return False
        if not stat.S_ISREG(info.st_mode) or _is_symlink_or_reparse(info, leaf):
            return False
        if (info.st_dev, info.st_ino) != expected_inode:
            return False
        _refresh_slot(entry)
        return _append_lease(entry)


def note_atomic_read(path: Path, expected_inode: tuple[int, int]) -> bool:
    """Retention hook for ``read_regular_bytes``; False forces caller rebuild on eviction."""

    if path.name != "diff.json" or path.parent.parent.name != _DIFF_DIRECTORY:
        return True
    try:
        return note_reused_slot(path, expected_inode)
    except TimeoutError:
        raise
    except (OSError, ValueError):
        return False


def atomic_write_guard(path: Path):
    """Protect ``<short_root>/diff/<slot>/diff.json`` writes only."""
    if path.name == "diff.json" and path.parent.parent.name == _DIFF_DIRECTORY:
        return retention_write_guard(path.parent, default_committed=False)
    return contextlib.nullcontext([False, True])


def rollback_unleased(path: Path, action, active_exc: BaseException | None = None) -> None:
    """Run ``action`` only when no concurrent reader leased ``<diff>/<slot>``."""
    if path.name not in _DIFF_LEAVES or path.parent.parent.name != _DIFF_DIRECTORY:
        action()
        return
    entry, base = path.parent, path.parent.parent
    try:
        if not _safe_directory(base):
            _drop_pin(entry)
            return
        with exclusive_lock(base / _RETENTION_LOCK_NAME, blocking=True, require_os=True) as locked:
            _drop_pin(entry)
            if locked and _pin_key(entry) not in _PINS and not _slot_pinned(entry):
                action()
    except BaseException as exc:
        if active_exc is None:
            raise
        _LOGGER.warning("Could not roll back unleased reproducer %s: %s", path, exc)


def _create_marker(marker: Path) -> int | None:
    fd = open_lock_file(marker)
    if fd is not None and try_lock_fd(fd, exclusive=True):
        return fd
    if fd is not None:
        close_lock_fd(fd)
    return None


def _drop_marker(marker: Path, fd: int | None) -> None:
    if fd is None:
        return
    try:
        if os.name != "nt":
            unlink_quiet(marker)
            return
    finally:
        _close_lock(fd)
    unlink_quiet(marker)


def _unlink_dead_marker(marker: Path) -> None:
    """Unlink only when the marker lock is free, never while a writer holds it."""

    fd = open_lock_file(marker, create=False)
    if fd is None:
        return
    locked = try_lock_fd(fd, exclusive=True)
    try:
        if locked and os.name != "nt":
            unlink_quiet(marker)
    finally:
        if locked:
            unlock_fd(fd)
        close_lock_fd(fd)
    if locked and os.name == "nt":
        unlink_quiet(marker)


def _detach_slot(entry: Path) -> Path | None:
    """Atomically park a validated slot beside its original path under the retention lock."""
    trash = entry.with_name(f"{_TRASH_PREFIX}{entry.name}-{uuid.uuid4().hex}")
    try:
        os.replace(entry, trash)
    except TimeoutError:
        raise
    except OSError:
        return None
    return trash


def _remove_trash(trash: Path, leaves: tuple[str, ...],
                  expected: dict[Path, tuple[int, int]] | None = None) -> int:
    """Unlink only re-validated regular leaves, then the empty trash directory."""

    try:
        info = os.lstat(trash)
    except TimeoutError:
        raise
    except OSError:
        return 0
    if not stat.S_ISDIR(info.st_mode) or _is_symlink_or_reparse(info, trash):
        return 0
    receipts = _validated_leaves(trash, leaves)
    if receipts is None:
        return 0
    if expected is not None:
        if {path.name: inode for path, inode in receipts.items()} != {path.name: inode for path, inode in expected.items()}:
            return 0
    else:
        stem, _, nonce = trash.name.removeprefix(_TRASH_PREFIX).rpartition("-")
        if re.fullmatch(r"[0-9a-f]{32}", nonce) is None or not _owned_slot(trash, leaves, slot_name=stem):
            return 0
    try:
        current = os.lstat(trash)
    except TimeoutError:
        raise
    except OSError:
        return 0
    if ((current.st_dev, current.st_ino) != (info.st_dev, info.st_ino)
            or not stat.S_ISDIR(current.st_mode)
            or _is_symlink_or_reparse(current, trash)):
        return 0
    for path, inode in receipts.items():
        try:
            current = path.lstat()
            if (current.st_dev, current.st_ino) != inode:
                return 0
            path.unlink()
        except TimeoutError:
            raise
        except OSError:
            return 0
    try:
        trash.rmdir()
    except TimeoutError:
        raise
    except OSError:
        return 0
    return 1


def _sweep_trash(base: Path, leaves: tuple[str, ...]) -> int:
    try:
        children = list(base.glob(f"{_TRASH_PREFIX}*"))
    except TimeoutError:
        raise
    except OSError:
        return 0
    return sum(_remove_trash(child, leaves) for child in children)


def _protected_inode_live(inode: tuple[int, int]) -> bool:
    """True only when a remembered inode still names one of its own paths."""

    if inode not in repro_storage._PROTECTED_INODES:
        return False
    paths = repro_storage._PROTECTED_PATHS.get(inode)
    if not paths:
        return True  # Unknown ownership: preserve the historical protection.
    if any(repro_storage._inode_of(path) == inode for path in paths):
        return True
    with repro_storage._LOCK:
        repro_storage._PROTECTED_INODES.discard(inode)
        repro_storage._PROTECTED_PATHS.pop(inode, None)
    return False


def _evict_entry(base: Path, entry: Path, leaves: tuple[str, ...]) -> int:
    """Re-check live state and atomically detach one slot before unlinking it."""

    with repro_storage._LOCK:
        with exclusive_lock(base / _RETENTION_LOCK_NAME, blocking=False) as locked:
            if not locked or _entry_locked(entry) or _slot_pinned(entry):
                return 0
            resolved = repro_storage._resolved(entry)
            if resolved is None:
                return 0
            slots = set(repro_storage._SLOTS)
            if (resolved in slots or resolved in _live_registered()
                    or repro_storage._in_registered_subtree(resolved, slots)):
                return 0
            if not _safe_directory(entry):
                return 0
            before = entry.lstat()
            receipts = _validated_leaves(entry, leaves)
            if receipts is None or not _owned_slot(entry, leaves, slot_name=entry.name):
                return 0
            if any(_protected_inode_live(inode) for inode in receipts.values()):
                return 0
            try:
                current = entry.lstat()
            except TimeoutError:
                raise
            except OSError:
                return 0
            if (current.st_dev, current.st_ino) != (before.st_dev, before.st_ino) or _validated_leaves(entry, leaves) != receipts:
                return 0
            trash = _detach_slot(entry)
    return _remove_trash(trash, leaves, receipts) if trash is not None else 0


def _sweep_write_markers(base: Path, children: list[Path], now: float) -> None:
    """Drop markers left by a killed writer so its slot can become eligible."""

    try:
        with exclusive_lock(base / _RETENTION_LOCK_NAME, blocking=False) as locked:
            if not locked:
                return
            for child in children:
                if not child.name.startswith(".") or _WRITE_MARKER_INFIX not in child.name:
                    continue
                try:
                    info = os.lstat(child)
                except TimeoutError:
                    raise
                except OSError:
                    continue
                if not stat.S_ISREG(info.st_mode) or _is_symlink_or_reparse(info, child):
                    continue
                if now - info.st_mtime > _STALE_WRITE_MARKER_S:
                    _unlink_dead_marker(child)
    except TimeoutError:
        raise
    except OSError:
        return


def _prune_kind(base: Path, leaves: tuple[str, ...], *, limit: int, max_age_s: float,
                slots: set[Path], registered: set[Path], now: float) -> int:
    if not _safe_directory(base):
        return 0
    try:
        children = list(base.iterdir())
    except TimeoutError:
        raise
    except OSError:
        return 0
    _sweep_write_markers(base, children, now)
    candidates: list[tuple[float, Path]] = []
    for entry in children:
        if entry.name in {repro_storage._INDEX_NAME, _DIFF_DIRECTORY} \
                or entry.name.startswith(_TRASH_PREFIX) or _entry_locked(entry):
            continue
        try:
            info = os.lstat(entry)
        except TimeoutError:
            raise
        except OSError:
            continue
        if not stat.S_ISDIR(info.st_mode) or _is_symlink_or_reparse(info, entry):
            continue
        resolved = repro_storage._resolved(entry)
        if resolved is None or resolved in slots or resolved in registered \
                or repro_storage._in_registered_subtree(resolved, slots):
            continue
        if _validated_leaves(entry, leaves) is None or not _owned_slot(entry, leaves, slot_name=entry.name):
            continue
        age = _entry_age_seconds(entry, leaves, now)
        if age is not None:
            candidates.append((age, entry))
    candidates.sort(key=lambda item: item[0])  # Newest first; age only grows.
    removed = _sweep_trash(base, leaves)
    for index, (age, entry) in enumerate(candidates):
        if age <= max_age_s and index < limit:
            continue
        removed += _evict_entry(base, entry, leaves)
    return removed


@contextlib.contextmanager
def retention_write_guard(entry: Path, *, default_committed: bool = True) -> Iterator[list[bool]]:
    """Hold an OS-locked marker and a shared slot lease across one delivery.

    The marker is created and locked under the cross-process retention lock,
    which eviction holds for its whole re-check/rename section.  The retention
    lock is released before the caller writes leaves, so readers and concurrent
    writers never block; the held marker lock proves the writer is alive even
    when its mtime is older than the stale-marker threshold.  A shared OS pin is
    also acquired before the retention lock is released; on success it is handed
    off to a PID lease that covers the later in-process registration step, and
    leaves are re-touched so a written or reused slot restarts its age.
    """

    base = entry.parent
    try:
        base.mkdir(parents=True, exist_ok=True)
    except TimeoutError:
        raise
    except OSError:
        pass
    marker = base / (f"{_WRITE_MARKER_INFIX}{entry.name}-{os.getpid()}-"
                     f"{uuid.uuid4().hex}{_LOCK_SUFFIX}")
    handle = None
    safe = _safe_directory(base)
    if safe:
        with exclusive_lock(base / _RETENTION_LOCK_NAME, blocking=True, require_os=True) as pre_locked:
            if pre_locked:
                handle = _create_marker(marker)
                if handle is not None: _hold_pin(entry)
                if handle is None or _local_pins().get(_pin_key(entry), 0) <= 0:
                    _drop_pin(entry)
                    safe = False
            else: safe = False
    outcome, completed = [default_committed, safe], False
    try:
        yield outcome
        completed = bool(outcome[0])
    finally:
        try:
            if safe:
                with exclusive_lock(base / _RETENTION_LOCK_NAME, blocking=True, require_os=True) as locked:
                    if not locked:
                        _drop_pin(entry)
                        outcome[0] = False
                    elif completed:
                        try: _refresh_slot(entry)
                        finally:
                            if not _seal_pin(entry):
                                outcome[0] = False
                                if _pin_key(entry) not in _PINS and not _slot_pinned(entry) and not default_committed:
                                    leaves = _DIFF_LEAVES if entry.parent.name == _DIFF_DIRECTORY else _CAS_LEAVES
                                    receipts = _validated_leaves(entry, leaves)
                                    if receipts is not None and not any(
                                            _protected_inode_live(i) for i in receipts.values()):
                                        trash = _detach_slot(entry)
                                        if trash is not None:
                                            _remove_trash(trash, leaves, receipts)
                    else:
                        _drop_pin(entry)
                        _slot_pinned(entry)  # Remove a pin leaf that never got a lease.
            else: outcome[0] = False
        finally: _drop_marker(marker, handle)


def prune_repro_storage(root: str | Path | None = None, *, max_entries: int = PRUNE_MAX_ENTRIES,
                        max_age_days: float = PRUNE_MAX_AGE_DAYS) -> int:
    """Evict expired/excess CAS and diff slots; return the removed slot count."""

    base = Path(root).expanduser() if root is not None else repro_storage.short_root()
    if not _safe_directory(base):
        return 0
    limit, now = max(0, int(max_entries)), time.time()
    max_age_s = max(0.0, float(max_age_days)) * _SECONDS_PER_DAY
    with repro_storage._LOCK:
        slots = set(repro_storage._SLOTS)
        registered = _live_registered()
    removed = _prune_kind(base, _CAS_LEAVES, limit=limit, max_age_s=max_age_s,
                          slots=slots, registered=registered, now=now)
    removed += _prune_kind(base / _DIFF_DIRECTORY, _DIFF_LEAVES, limit=limit, max_age_s=max_age_s,
                           slots=slots, registered=registered, now=now)
    return removed


def opportunistic_prune() -> None:
    """Write-path retention hook; a filesystem ``OSError`` never fails the write."""

    try:
        prune_repro_storage()
    except TimeoutError:
        raise
    except OSError:
        pass


atexit.register(_release_pins)

__all__ = ["PRUNE_MAX_AGE_DAYS", "PRUNE_MAX_ENTRIES", "opportunistic_prune",
           "prune_repro_storage", "retention_write_guard"]

# Deliberately last: ``repro_storage`` re-exports ``prune_repro_storage``, and
# binding the module object here (never its attributes) makes both import
# orders safe without a duplicate storage state machine.
from mindie_agent.profiler.repro import repro_storage  # noqa: E402  (see comment above)
