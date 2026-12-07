# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Cross-process locking and retention for the content-addressed engine cache.

[Role] Serialize cache metadata mutation across threads and processes and bound
  the optional C11 engine cache with oldest-first atomic eviction.
[Invariants] Every metadata mutation runs under one advisory lock file inside
  the cache directory.  Published libraries are immutable and are only renamed
  to a ``.trash-*`` sibling before unlink, so a process that mapped the inode
  keeps a valid handle.  Retention never evicts the caller's ``keep_key``;
  stale snapshots, build temporaries and trash files wait out
  ``STALE_TEMP_SECONDS``.  A manifest payload that is not a JSON object is
  treated as absent instead of trusted.
[Timeouts & Locks] ``fcntl.flock`` on POSIX and ``msvcrt.locking`` on Windows,
  attempted non-blocking in a bounded loop.  The process-local re-entrant
  ``_THREAD_LOCK`` lets a locked loader nest ``build_accel``.  A wait timeout
  raises ``TimeoutError`` instead of silently continuing unlocked.
[Side-Effect Policy] Reads, writes and removes only paths inside the given
  cache directory; no model, hardware or network access.
"""
from __future__ import annotations

import contextlib
import errno
import logging
import os
import shutil
import stat
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot
from mindie_agent.sim.schema.json_wire import decode_json_object

MAX_CACHED_ARTIFACTS = 16
MAX_COMPILER_MARKERS = 16
STALE_TEMP_SECONDS = 3600.0
LOCK_NAME = ".accel_cache.lock"
LOCK_TIMEOUT_SECONDS = 60.0
LOCK_FILE_MODE = 0o600
LOCK_OFFSET = 0
LOCK_BYTES = 1
DEPTH_ZERO = 0
DEPTH_ONE = 1
SINGLE_STEP = 1
MIN_WAIT_SECONDS = 0.0
DIGEST_HEX_LENGTH = 64
NS_PER_SECOND = 1_000_000_000
_LOCK_POLL_SECONDS = 0.01
_BUSY_ERRNOS = {errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK, errno.EDEADLK}

_THREAD_LOCK = threading.RLock()


class _CacheLockState(threading.local):
    def __init__(self) -> None:
        self.depth = DEPTH_ZERO


_LOCK_STATE = _CacheLockState()
_LOG = logging.getLogger(__name__)


def library_extension() -> str:
    return _library_extension_for(sys.platform, os.name)


def _library_extension_for(platform: str, os_name: str) -> str:
    if platform == "darwin":
        return ".dylib"
    if os_name == "nt":
        return ".dll"
    return ".so"


def _lock_descriptor(descriptor: int, *, acquire: bool) -> None:
    if sys.platform == "win32":
        import msvcrt

        os.lseek(descriptor, LOCK_OFFSET, os.SEEK_SET)
        mode = msvcrt.LK_NBLCK if acquire else msvcrt.LK_UNLCK
        msvcrt.locking(descriptor, mode, LOCK_BYTES)
        return
    try:
        import fcntl
    except ImportError as error:  # pragma: no cover - unsupported platform
        raise OSError(errno.ENOTSUP, "advisory file locking unavailable") from error
    mode = fcntl.LOCK_EX | fcntl.LOCK_NB if acquire else fcntl.LOCK_UN
    fcntl.flock(descriptor, mode)


def _release(descriptor: int) -> None:
    try:
        _lock_descriptor(descriptor, acquire=False)
    finally:
        os.close(descriptor)


def _acquire(path: Path, timeout: float) -> int:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(path, os.O_RDWR | os.O_CREAT, LOCK_FILE_MODE)
    except TimeoutError:
        raise
    deadline = time.monotonic() + max(MIN_WAIT_SECONDS, float(timeout))
    while True:
        try:
            _lock_descriptor(descriptor, acquire=True)
            return descriptor
        except TimeoutError:
            os.close(descriptor)
            raise
        except OSError as error:
            if error.errno not in _BUSY_ERRNOS:
                os.close(descriptor)
                raise
            if time.monotonic() >= deadline:
                os.close(descriptor)
                raise TimeoutError(
                    f"accel_cache_lock_timeout:{path}") from error
            time.sleep(_LOCK_POLL_SECONDS)


@contextlib.contextmanager
def cache_lock(
    cache_dir: str | Path, *, timeout: float = LOCK_TIMEOUT_SECONDS, read_only: bool = False,
) -> Iterator[Path]:
    """Hold the cache-directory advisory lock (re-entrant per thread).

    The OS lock is taken only at depth zero; a nested enter records another
    level so a locked loader can call :func:`build_accel` without self-deadlock.
    A concurrent process that waits longer than ``timeout`` raises
    ``TimeoutError`` and never proceeds unlocked.
    """
    path = Path(cache_dir) / LOCK_NAME
    if read_only:
        yield path
        return
    wait = max(MIN_WAIT_SECONDS, float(timeout))
    deadline = time.monotonic() + wait
    if not _THREAD_LOCK.acquire(timeout=wait):
        raise TimeoutError(f"accel_cache_lock_timeout:{path}")
    try:
        depth = _LOCK_STATE.depth
        descriptor = None
        if depth == DEPTH_ZERO:
            remaining = max(MIN_WAIT_SECONDS, deadline - time.monotonic())
            descriptor = _acquire(path, remaining)
        _LOCK_STATE.depth = depth + DEPTH_ONE
        try:
            yield path
        finally:
            _LOCK_STATE.depth = depth
            if descriptor is not None:
                _release(descriptor)
    finally:
        _THREAD_LOCK.release()


def touch_artifact(path: Path) -> None:
    """Refresh mtime on the artifact clock, never moving it backwards.

    ``os.utime(path, None)`` uses ``UTIME_NOW``, which some network/overlay
    filesystems evaluate on a coarser or slightly lagging clock than
    ``time.time()``.  Retention sorts artifact mtimes written by callers that
    stamp with ``time.time()``; an implicit refresh could then still look like
    the oldest entry and be pruned while mapped.  An explicit stamp keeps both
    writers on one clock, and the max guards against a backwards file clock.
    """
    try:
        current = _mtime_ns(path) / NS_PER_SECOND
        stamp = max(time.time(), current)
        os.utime(path, (stamp, stamp))
    except TimeoutError:
        raise
    except OSError as exc:
        _LOG.warning("accel_cache_artifact_refresh_failed: %s: %s", path, exc)


def read_manifest_payload(path: Path) -> Slot[JsonObject]:
    """Parse one manifest object; malformed or non-object JSON is absent."""
    try:
        payload = decode_json_object(path.read_text())
    except FileNotFoundError:
        return EMPTY_SLOT
    except ValueError as exc:
        _LOG.warning("accel_cache_manifest_invalid: %s: %s", path, exc)
        return EMPTY_SLOT
    return Slot.of(payload)


def _mtime_ns(path: Path) -> int:
    return path.stat().st_mtime_ns


def artifact_paths(cache_dir: Path) -> list[Path]:
    """Content-generation libraries: ``<64-hex digest>-<generation>.<ext>``."""
    extension = library_extension()
    artifacts = []
    for path in cache_dir.iterdir():
        name = path.name
        if not name.endswith(extension):
            continue
        stem = name[:-len(extension)]
        digest, separator, generation = stem.partition("-")
        if (separator and len(digest) == DIGEST_HEX_LENGTH
                and all(char in "0123456789abcdef" for char in digest)
                and generation.isdigit()):
            try:
                if stat.S_ISREG(path.stat().st_mode):
                    artifacts.append(path)
            except FileNotFoundError:
                continue
    return artifacts


def _discard_path(path: Path) -> bool:
    """Atomically quarantine then unlink; mapped Windows files are deferred.

    Once ``os.replace(path, trash)`` succeeds, ``path`` is already vacated and
    a later unlink failure leaves only a ``.trash-*`` sibling.  That sibling is
    not a cache artifact and is reclaimed by :func:`prune_engine_cache` after
    ``STALE_TEMP_SECONDS`` so a transient Windows share violation cannot leak
    it forever.
    """
    trash = path.with_name(
        f".trash-{os.getpid()}-{threading.get_ident()}-"
        f"{time.monotonic_ns()}-{path.name}.tmp")
    try:
        os.replace(path, trash)
    except FileNotFoundError:
        return False
    except PermissionError as exc:
        _LOG.warning("accel_cache_eviction_deferred: %s: %s", path, exc)
        return False
    try:
        trash.unlink(missing_ok=True)
    except TimeoutError:
        raise
    except OSError as exc:
        _LOG.warning("accel_cache_trash_cleanup_deferred: %s: %s", trash, exc)
    return True


def _keep_names(artifacts: list[Path], keep_key: Slot[str | Path]) -> set[str]:
    if not keep_key.present:
        return set()
    value = keep_key.value
    if isinstance(value, Path):
        return {value.name}
    text = value
    if any(path.name == text for path in artifacts):
        return {text}
    if len(text) == DIGEST_HEX_LENGTH and all(char in "0123456789abcdef" for char in text):
        matches = [path for path in artifacts
                   if path.name.startswith(text + "-")]
        if matches:
            return {max(matches, key=_mtime_ns).name}
    return {Path(text).name}


def _sweep_stale_temporaries(cache_dir: Path, stale_before: float,
                             removed: list[Path]) -> None:
    """Reclaim old build libraries, trash files and source snapshots."""
    candidates = set(cache_dir.glob("*.tmp"))
    candidates.update(cache_dir.glob("build-*"))
    candidates.update(cache_dir.glob(".trash-*"))
    for temporary in sorted(candidates):
        try:
            if not temporary.is_file():
                continue
            stale = temporary.stat().st_mtime < stale_before
        except TimeoutError:
            raise
        except FileNotFoundError:
            continue
        except OSError as exc:
            _LOG.warning("accel_cache_temporary_inspection_failed: %s: %s", temporary, exc)
            continue
        if stale and _discard_path(temporary):
            removed.append(temporary)
    for directory in sorted(cache_dir.glob("src-*")):
        try:
            if directory.is_symlink() or not directory.is_dir():
                continue
            stale = directory.stat().st_mtime < stale_before
        except TimeoutError:
            raise
        except FileNotFoundError:
            continue
        except OSError as exc:
            _LOG.warning("accel_cache_snapshot_inspection_failed: %s: %s", directory, exc)
            continue
        if not stale:
            continue
        try:
            shutil.rmtree(directory)
        except TimeoutError:
            raise
        except FileNotFoundError:
            continue
        except OSError as exc:
            _LOG.warning("accel_cache_snapshot_cleanup_deferred: %s: %s", directory, exc)
            continue
        removed.append(directory)


def prune_engine_cache(cache_dir: Path, *, keep_key: Slot[str | Path] = EMPTY_SLOT,
                       max_artifacts: int = MAX_CACHED_ARTIFACTS) -> list[Path]:
    """Bound engine libraries and manifests by oldest-first atomic eviction.

    The newest ``max_artifacts`` generation files are retained and the current
    ``keep_key`` (digest, filename or path) is never evicted.  When an older
    Windows process still maps a ``.dll``/``.pyd``, rename or unlink can fail;
    that eviction is deferred and its manifest stays valid for a later run.
    Stale compiler markers beyond 16 entries and temporaries older than one
    hour are reclaimed independently of artifact retention.
    """
    removed: list[Path] = []
    artifacts = artifact_paths(cache_dir)
    keep = _keep_names(artifacts, keep_key)
    def eviction_order(path: Path) -> tuple[int, str]:
        return _mtime_ns(path), path.name

    ordered = sorted(artifacts, key=eviction_order)
    remaining = len(ordered)
    limit = max(DEPTH_ZERO, int(max_artifacts))
    for path in ordered:
        if remaining <= limit:
            break
        if path.name in keep:
            continue
        if not _discard_path(path):
            continue
        removed.append(path)
        remaining -= SINGLE_STEP
        manifest = path.with_suffix(path.suffix + ".json")
        if _discard_path(manifest):
            removed.append(manifest)
    for manifest in sorted(cache_dir.glob("*.json")):
        payload = read_manifest_payload(manifest)
        library = payload.value.get("library") if payload.present else None
        orphan = True
        if isinstance(library, str) and library:
            with contextlib.suppress(FileNotFoundError):
                orphan = not stat.S_ISREG(Path(library).stat().st_mode)
        if orphan and _discard_path(manifest):
            removed.append(manifest)
    markers = sorted(cache_dir.glob("compiler-*.id"),
                     key=_mtime_ns, reverse=True)
    for marker in markers[max(DEPTH_ZERO, int(MAX_COMPILER_MARKERS)):]:
        if _discard_path(marker):
            removed.append(marker)
    _sweep_stale_temporaries(
        cache_dir, time.time() - STALE_TEMP_SECONDS, removed)
    return removed
