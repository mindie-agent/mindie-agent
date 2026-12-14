# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Atomic file I/O, bounded streaming reads, safe archive extraction, trash GC, and fingerprints.

[Role] Tier-2 filesystem & archive safety layer shared across all mindie-agent subsystems.
[Invariants]
- Imports only Tier-0/Tier-1 core modules (outcome, platform, process) and Python stdlib.
- Zero direct subprocess or os.system calls (git queries go exclusively via core.process.run_owned).
- Atomic writes allocate temp files in the target parent directory (same volume) and clean up
  unconditionally on exception; honors MINDIE_DISABLE_FSYNC=1.
- Archive extraction validates every member against path traversal, symlinks/hardlinks,
  Windows reserved device names, and cumulative byte caps before/during writing.
- source_fingerprint never fabricates all-zero fake hashes on failure.
[Timeouts & Locks] External git invocations honor Deadline; no long-lived locks held.
[Side-Effect Policy] Zero side effects on import; all temp files cleaned on error paths.
"""

from __future__ import annotations

import errno
import hashlib
import os
import shutil
import stat
import tarfile
import tempfile
import threading
import time
import zipfile
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Protocol, TypeVar, cast

from mindie_agent.core.outcome import Deadline, OutcomeState, PreconditionError
from mindie_agent.core.platform import (
    _notify_degraded,
    is_subpath,
    resolve_git,
    strip_extended_path_prefix,
    to_win_extended_path,
)

__all__ = [
    "BoundedReadResult",
    "SourceFingerprint",
    "atomic_write_bytes",
    "atomic_write_text",
    "read_text_utf8",
    "read_text_utf8_sig",
    "safe_read_bounded",
    "safe_extract_archive",
    "retire_to_trash",
    "sweep_trash",
    "pin_uv_cache_dir",
    "source_fingerprint",
    "copy_and_hash_stream",
    "read_bounded_fd",
    "sha256_file",
    "sha256_file_with_size",
    "staged_atomic_publish",
]

_CHUNK_BYTES = 65536
_WIN_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)
_WIN_ILLEGAL_CHARS = frozenset(':*?"<>|')
_HEX_CHARS = frozenset("0123456789abcdefABCDEF")
_WIN_TRANSIENT_NTFS_ERRORS = frozenset({5, 32, 33})
_WIN_ATOMIC_REPLACE_RETRY_S = 2.0
_T = TypeVar("_T")


class _WinErrorFields(Protocol):
    winerror: int | None


@dataclass(frozen=True, slots=True)
class BoundedReadResult:
    """Result of a root-confined, memory-bounded file read."""

    path: Path
    data: bytes
    truncated: bool
    total_bytes: int
    sha256: str | None = None


@dataclass(frozen=True, slots=True)
class SourceFingerprint:
    """Honest COOE-05 repository and native-library fingerprint (never fake all-zero hashes)."""

    repo_dir: str
    git_head: str | None
    dirty: bool | None
    native_lib_sha256: tuple[tuple[str, str], ...] = ()
    unavailable_reasons: tuple[str, ...] = ()


def _fsync_disabled() -> bool:
    return os.environ.get("MINDIE_DISABLE_FSYNC", "").strip() == "1"


def _best_effort_fsync_dir(directory: Path, *, fsync_fn: Callable[[int], None] | None = None) -> None:
    if os.name == "nt" or _fsync_disabled():
        return
    eff_fsync = os.fsync if fsync_fn is None else fsync_fn
    directory_flag: int = getattr(os, "O_DIRECTORY", 0)
    flags = os.O_RDONLY | directory_flag
    fd: int | None = None
    try:
        fd = os.open(str(directory), flags)
        eff_fsync(fd)
    except TimeoutError:
        raise
    except OSError as exc:
        _notify_degraded("directory_fsync_failed", f"{type(exc).__name__} (errno={exc.errno})")
        return
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except TimeoutError:
                raise
            except OSError as exc:
                _notify_degraded("directory_fd_close_failed", f"{type(exc).__name__} (errno={exc.errno})")


def _io_path(path: Path | str) -> Path:
    return Path(to_win_extended_path(path))


def _is_win32_ntfs_platform() -> bool:
    return os.name == "nt"


def _is_transient_win32_ntfs_error(exc: OSError) -> bool:
    """Return True for transient Win32 NTFS access/sharing conflicts (WinError 5/32/33 or CRT EACCES)."""
    winerror = None
    with suppress(AttributeError):
        winerror = cast(_WinErrorFields, exc).winerror
    if winerror in _WIN_TRANSIENT_NTFS_ERRORS:
        return True
    return (
        isinstance(exc, PermissionError)
        and winerror is None
        and exc.errno == errno.EACCES
    )


def _retry_win32_ntfs(
    op: Callable[[], _T],
    *,
    retry_budget_s: float | None = None,
    deadline: Deadline | None = None,
    timeout_message: str = "Atomic replace deadline expired",
    win32_ntfs: bool | None = None,
) -> _T:
    """Execute op, retrying transient Win32 NTFS WinError 5/32/33 or CRT EACCES with bounded jittered backoff."""
    is_ntfs = _is_win32_ntfs_platform() if win32_ntfs is None else win32_ntfs
    if not is_ntfs:
        if deadline is not None and deadline.is_expired():
            raise TimeoutError(timeout_message)
        return op()
    eff_budget = _WIN_ATOMIC_REPLACE_RETRY_S if retry_budget_s is None else retry_budget_s
    retry = Deadline.from_timeout(eff_budget, cleanup_grace_s=0.0) if eff_budget > 0.0 else None
    delay = 0.005
    attempt = 0
    while True:
        if deadline is not None and deadline.is_expired():
            raise TimeoutError(timeout_message)
        try:
            return op()
        except TimeoutError:
            raise
        except OSError as exc:
            if not _is_transient_win32_ntfs_error(exc):
                raise
            remaining = retry.remaining_s() if retry is not None else 0.0
            if deadline is not None:
                remaining = min(remaining, deadline.remaining_s())
            if remaining <= 0.0:
                raise
            jitter_ms = (
                os.getpid() ^ threading.get_ident() ^ (time.monotonic_ns() >> 7) ^ (attempt * 13)
            ) & 15
            time.sleep(min(delay + jitter_ms * 0.001, remaining))
            delay = min(delay * 2.0, 0.05)
            attempt += 1


def atomic_write_bytes(
    path: Path | str,
    data: bytes,
    *,
    mode: int | None = None,
    fsync_fn: Callable[[int], None] | None = None,
    replace_fn: Callable[[str, str], object] | None = None,
    retry_budget_s: float | None = None,
    win32_ntfs: bool | None = None,
) -> None:
    """Atomically write bytes to path via same-volume temp file + os.replace()."""
    target = Path(path)
    io_parent = _io_path(target.parent)
    io_target = _io_path(target)
    io_parent.mkdir(parents=True, exist_ok=True)
    eff_fsync = os.fsync if fsync_fn is None else fsync_fn
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=io_parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(data)
            handle.flush()
            if not _fsync_disabled():
                eff_fsync(handle.fileno())
        if mode is not None and os.name != "nt":
            os.chmod(tmp_path, mode)
        src_path = to_win_extended_path(tmp_path)
        dst_path = str(io_target)
        _retry_win32_ntfs(
            lambda: os.replace(src_path, dst_path) if replace_fn is None else replace_fn(src_path, dst_path),
            retry_budget_s=retry_budget_s,
            win32_ntfs=win32_ntfs,
        )
        tmp_path = None
        _best_effort_fsync_dir(target.parent, fsync_fn=fsync_fn)
    finally:
        if tmp_path is not None:
            try:
                os.unlink(to_win_extended_path(tmp_path))
            except TimeoutError:
                raise
            except OSError:
                tmp_path = None


def atomic_write_text(
    path: Path | str,
    text: str,
    *,
    mode: int | None = None,
    replace_fn: Callable[[str, str], object] | None = None,
    retry_budget_s: float | None = None,
    win32_ntfs: bool | None = None,
) -> None:
    """Atomically write UTF-8 text to path via same-volume temp file + os.replace()."""
    atomic_write_bytes(
        path,
        text.encode("utf-8"),
        mode=mode,
        replace_fn=replace_fn,
        retry_budget_s=retry_budget_s,
        win32_ntfs=win32_ntfs,
    )


def read_text_utf8(
    path: Path | str,
    *,
    read_fn: Callable[[Path], str] | None = None,
    retry_budget_s: float | None = None,
    win32_ntfs: bool | None = None,
) -> str:
    """Read a UTF-8 text file cleanly, retrying transient Win32 NTFS replace-race errors."""
    io_target = _io_path(path)
    return _retry_win32_ntfs(
        (lambda: io_target.read_text(encoding="utf-8")) if read_fn is None else (lambda: read_fn(io_target)),
        retry_budget_s=retry_budget_s,
        timeout_message="File read deadline expired",
        win32_ntfs=win32_ntfs,
    )


def read_text_utf8_sig(path: Path | str) -> str:
    """Read a UTF-8 (or UTF-8 with BOM) text file, retrying transient Win32 NTFS replace-race errors."""
    io_target = _io_path(path)
    return _retry_win32_ntfs(
        lambda: io_target.read_text(encoding="utf-8-sig"),
        timeout_message="File read deadline expired",
    )


def safe_read_bounded(
    path: Path | str,
    *,
    root: Path | str,
    max_bytes: int,
    compute_sha256: bool = False,
) -> BoundedReadResult:
    """Stream-read a file confined within root, permitting in-root symlinks only."""
    if max_bytes < 0:
        raise ValueError("max_bytes must be >= 0")

    root_resolved = Path(strip_extended_path_prefix(Path(root).resolve()))
    target_resolved = Path(strip_extended_path_prefix(Path(path).resolve()))

    if not is_subpath(target_resolved, root_resolved):
        raise PreconditionError(
            "PATH_OUTSIDE_ROOT",
            f"Resolved path escapes allowed root {root_resolved}: {path}",
            "Keep file reads strictly inside the authorized root directory.",
        )

    io_target = _io_path(target_resolved)
    if not io_target.exists():
        raise FileNotFoundError(target_resolved)

    st = io_target.stat()
    if not stat.S_ISREG(st.st_mode):
        raise PreconditionError(
            "NOT_REGULAR_FILE",
            f"Target path is not a regular file: {target_resolved}",
            "Provide a regular file path for bounded reading.",
        )

    buf = bytearray()
    truncated = False
    hasher = hashlib.sha256() if compute_sha256 else None
    bytes_read = 0

    with io_target.open("rb") as handle:
        while True:
            if not compute_sha256 and len(buf) >= max_bytes:
                probe = handle.read(1)
                if probe:
                    truncated = True
                    bytes_read += len(probe)
                break
            read_size = _CHUNK_BYTES
            if not compute_sha256:
                read_size = min(_CHUNK_BYTES, max(1, (max_bytes - len(buf)) + 1))
            chunk = handle.read(read_size)
            if not chunk:
                break
            bytes_read += len(chunk)
            if hasher is not None:
                hasher.update(chunk)
            remaining = max_bytes - len(buf)
            if remaining > 0:
                if len(chunk) <= remaining:
                    buf.extend(chunk)
                else:
                    buf.extend(chunk[:remaining])
                    truncated = True
            else:
                truncated = True

    total_bytes = bytes_read if compute_sha256 else max(int(st.st_size), bytes_read)
    return BoundedReadResult(
        path=target_resolved,
        data=bytes(buf),
        truncated=truncated,
        total_bytes=total_bytes,
        sha256=hasher.hexdigest() if hasher is not None else None,
    )


def _validate_archive_member_path(raw_name: str, dest_root: Path) -> Path:
    if not raw_name or "\x00" in raw_name:
        raise PreconditionError(
            "ARCHIVE_UNSAFE_PATH",
            f"Archive entry contains empty or NUL path: {raw_name!r}",
            "Rebuild the archive without malformed paths.",
        )

    normalized = strip_extended_path_prefix(raw_name).replace("\\", "/")
    if normalized.startswith("/") or (len(normalized) >= 2 and normalized[1] == ":"):
        raise PreconditionError(
            "ARCHIVE_ABSOLUTE_PATH",
            f"Archive entry uses an absolute or drive-qualified path: {raw_name!r}",
            "Use relative archive paths without drive letters or leading slashes.",
        )

    raw_parts = [part for part in normalized.split("/") if part and part != "."]
    if not raw_parts:
        return dest_root

    for segment in raw_parts:
        if segment == "..":
            raise PreconditionError(
                "ARCHIVE_PATH_TRAVERSAL",
                f"Archive entry attempts path traversal: {raw_name!r}",
                "Remove parent directory ('..') segments from archive entries.",
            )
        if any(ord(ch) < 32 or ch in _WIN_ILLEGAL_CHARS for ch in segment):
            raise PreconditionError(
                "ARCHIVE_ILLEGAL_CHARACTER",
                f"Archive entry contains illegal filename character: {raw_name!r}",
                "Sanitize control characters and reserved punctuation from archive paths.",
            )
        if segment.endswith((" ", ".")):
            raise PreconditionError(
                "ARCHIVE_RESERVED_NAME",
                f"Archive entry has trailing dot/space unsafe on Windows: {raw_name!r}",
                "Strip trailing dots and spaces from archive member names.",
            )
        stem = segment.rstrip(" .").split(".", 1)[0].upper()
        if stem in _WIN_RESERVED_NAMES:
            raise PreconditionError(
                "ARCHIVE_WINDOWS_DEVICE_NAME",
                f"Archive entry collides with Windows reserved device name: {raw_name!r}",
                "Rename files away from Windows reserved device names (CON, PRN, AUX, NUL, COM1-9, LPT1-9).",
            )

    candidate = (dest_root.joinpath(*raw_parts)).resolve()
    if not is_subpath(candidate, dest_root):
        raise PreconditionError(
            "ARCHIVE_PATH_TRAVERSAL",
            f"Archive entry resolves outside destination root {dest_root}: {raw_name!r}",
            "Ensure all archive entries stay strictly within the extraction root.",
        )
    return candidate


def _extract_zip_safe(
    archive: Path,
    dest_root: Path,
    max_uncompressed_bytes: int,
) -> tuple[Path, ...]:
    extracted: list[Path] = []
    with zipfile.ZipFile(archive, "r") as zf:
        infos = zf.infolist()
        declared_total = 0
        validated: list[tuple[zipfile.ZipInfo, Path, bool]] = []
        for info in infos:
            mode = (info.external_attr >> 16) & 0o170000
            if mode == stat.S_IFLNK:
                raise PreconditionError(
                    "ARCHIVE_SYMLINK_FORBIDDEN",
                    f"ZIP archive contains forbidden symlink entry: {info.filename!r}",
                    "Repackage archive without symbolic links.",
                )
            target = _validate_archive_member_path(info.filename, dest_root)
            is_dir = info.is_dir() or info.filename.endswith("/")
            if not is_dir:
                if info.file_size < 0:
                    raise PreconditionError(
                        "ARCHIVE_UNSAFE_SIZE",
                        f"ZIP entry reports negative size: {info.filename!r}",
                        "Verify archive integrity before extraction.",
                    )
                declared_total += info.file_size
                if declared_total > max_uncompressed_bytes:
                    raise PreconditionError(
                        "ARCHIVE_SIZE_LIMIT",
                        f"ZIP declared size exceeds limit ({max_uncompressed_bytes} bytes).",
                        "Raise max_uncompressed_bytes or provide a smaller archive.",
                    )
            validated.append((info, target, is_dir))

        actual_total = 0
        for info, target, is_dir in validated:
            io_target = _io_path(target)
            if is_dir:
                io_target.mkdir(parents=True, exist_ok=True)
                continue
            _io_path(target.parent).mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, io_target.open("wb") as dst:
                while True:
                    chunk = src.read(_CHUNK_BYTES)
                    if not chunk:
                        break
                    actual_total += len(chunk)
                    if actual_total > max_uncompressed_bytes:
                        dst.close()
                        try:
                            io_target.unlink()
                        except TimeoutError:
                            raise
                        except OSError:
                            actual_total = max_uncompressed_bytes + 1
                        raise PreconditionError(
                            "ARCHIVE_SIZE_LIMIT",
                            f"ZIP uncompressed bytes exceeded limit ({max_uncompressed_bytes} bytes).",
                            "Inspect archive for zip-bomb expansion before extracting.",
                        )
                    dst.write(chunk)
            extracted.append(target)
    return tuple(extracted)


def _extract_tar_safe(
    archive: Path,
    dest_root: Path,
    max_uncompressed_bytes: int,
) -> tuple[Path, ...]:
    extracted: list[Path] = []
    with tarfile.open(_io_path(archive), "r:*") as tf:
        members = tf.getmembers()
        declared_total = 0
        validated: list[tuple[tarfile.TarInfo, Path]] = []
        for member in members:
            if (
                member.issym()
                or member.islnk()
                or member.isdev()
                or member.ischr()
                or member.isblk()
                or member.isfifo()
            ):
                raise PreconditionError(
                    "ARCHIVE_UNSAFE_ENTRY",
                    f"TAR archive contains forbidden link or device entry: {member.name!r}",
                    "Repackage archive with regular files and directories only.",
                )
            target = _validate_archive_member_path(member.name, dest_root)
            if member.isfile():
                if member.size < 0:
                    raise PreconditionError(
                        "ARCHIVE_UNSAFE_SIZE",
                        f"TAR entry reports negative size: {member.name!r}",
                        "Verify archive integrity before extraction.",
                    )
                declared_total += member.size
                if declared_total > max_uncompressed_bytes:
                    raise PreconditionError(
                        "ARCHIVE_SIZE_LIMIT",
                        f"TAR declared size exceeds limit ({max_uncompressed_bytes} bytes).",
                        "Raise max_uncompressed_bytes or provide a smaller archive.",
                    )
            elif not member.isdir():
                raise PreconditionError(
                    "ARCHIVE_UNSAFE_ENTRY",
                    f"TAR archive contains unsupported entry type: {member.name!r}",
                    "Repackage archive with regular files and directories only.",
                )
            validated.append((member, target))

        actual_total = 0
        for member, target in validated:
            io_target = _io_path(target)
            if member.isdir():
                io_target.mkdir(parents=True, exist_ok=True)
                continue
            _io_path(target.parent).mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is None:
                continue
            with src, io_target.open("wb") as dst:
                while True:
                    chunk = src.read(_CHUNK_BYTES)
                    if not chunk:
                        break
                    actual_total += len(chunk)
                    if actual_total > max_uncompressed_bytes:
                        dst.close()
                        try:
                            io_target.unlink()
                        except TimeoutError:
                            raise
                        except OSError:
                            actual_total = max_uncompressed_bytes + 1
                        raise PreconditionError(
                            "ARCHIVE_SIZE_LIMIT",
                            f"TAR uncompressed bytes exceeded limit ({max_uncompressed_bytes} bytes).",
                            "Inspect archive for decompression-bomb expansion before extracting.",
                        )
                    dst.write(chunk)
            extracted.append(target)
    return tuple(extracted)


def safe_extract_archive(
    archive_path: Path | str,
    dest_dir: Path | str,
    *,
    max_uncompressed_bytes: int = 256 * 1024 * 1024,
) -> tuple[Path, ...]:
    """Safely extract a ZIP or TAR archive rejecting traversal, links, and Windows device names."""
    if max_uncompressed_bytes < 0:
        raise ValueError("max_uncompressed_bytes must be >= 0")

    archive = Path(archive_path)
    io_archive = _io_path(archive)
    if not io_archive.is_file():
        raise FileNotFoundError(archive)

    dest_root = Path(dest_dir)
    _io_path(dest_root).mkdir(parents=True, exist_ok=True)
    dest_root = Path(strip_extended_path_prefix(dest_root.resolve()))

    if zipfile.is_zipfile(io_archive):
        return _extract_zip_safe(io_archive, dest_root, max_uncompressed_bytes)
    if tarfile.is_tarfile(io_archive):
        return _extract_tar_safe(archive, dest_root, max_uncompressed_bytes)
    raise PreconditionError(
        "ARCHIVE_UNSUPPORTED",
        f"Unsupported or corrupt archive format: {archive}",
        "Provide a valid ZIP or TAR (.tar/.tar.gz/.tgz/.tar.xz/.tar.bz2) archive.",
    )


def retire_to_trash(slot_dir: Path | str, trash_dir: Path | str) -> Path:
    """Move a retired generation/directory into trash_dir under a unique collision-free name."""
    src = Path(slot_dir)
    trash = Path(trash_dir)
    _io_path(trash).mkdir(parents=True, exist_ok=True)
    dest = trash / f"{src.name}.{os.getpid()}.{time.time_ns()}"
    io_src = to_win_extended_path(src)
    io_dest = to_win_extended_path(dest)
    try:
        os.replace(io_src, io_dest)
    except TimeoutError:
        raise
    except OSError:
        shutil.move(io_src, io_dest)
    return dest


def sweep_trash(trash_dir: Path | str) -> int:
    """Best-effort sweep of retired entries under trash_dir; skips locked/in-use items safely."""
    trash = Path(trash_dir)
    io_trash = _io_path(trash)
    if not io_trash.exists():
        return 0
    swept = 0
    try:
        entries = list(io_trash.iterdir())
    except TimeoutError:
        raise
    except OSError as exc:
        _notify_degraded("trash_scan_failed", f"{type(exc).__name__} (errno={exc.errno})")
        return 0

    for entry in entries:
        io_entry = _io_path(entry)
        try:
            if io_entry.is_dir() and not io_entry.is_symlink():
                shutil.rmtree(str(io_entry))
            else:
                io_entry.unlink(missing_ok=True)
            swept += 1
        except TimeoutError:
            raise
        except OSError as exc:
            _notify_degraded("trash_remove_failed", f"{type(exc).__name__} (errno={exc.errno})")
            continue
    return swept


def pin_uv_cache_dir(target_venv_parent: Path | str) -> Path:
    """Pin a same-volume .uv-cache directory next to target_venv_parent for fast hardlinking."""
    parent = Path(target_venv_parent).resolve()
    cache_dir = parent / ".uv-cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def _is_valid_git_sha(token: str) -> bool:
    if len(token) not in (40, 64):
        return False
    if not all(ch in _HEX_CHARS for ch in token):
        return False
    return any(ch != "0" for ch in token)


def source_fingerprint(
    repo_dir: Path | str,
    *,
    native_libs: Sequence[Path | str] = (),
    deadline: Deadline | None = None,
) -> SourceFingerprint:
    """Collect an honest git + native-library SHA-256 fingerprint without fabricating zeros."""
    # Bounded checkpoint reads run in a stdlib-only worker with no Git runner.
    from mindie_agent.core.process import ProcessSpec, run_owned

    repo_path = Path(repo_dir)
    budget = deadline if deadline is not None else Deadline.from_timeout(15.0)
    reasons: list[str] = []
    git_head: str | None = None
    dirty: bool | None = None

    git_bin = resolve_git()
    if git_bin is None:
        reasons.append("git_not_found")
    elif not repo_path.exists():
        reasons.append("repo_dir_missing")
    else:
        head_out = run_owned(
            ProcessSpec(
                argv=(str(git_bin), "-C", str(repo_path), "rev-parse", "HEAD"),
                deadline=budget,
                max_capture_bytes=64 * 1024,
            )
        )
        if head_out.outcome is OutcomeState.SUCCEEDED:
            candidate = head_out.stdout.decode("utf-8", errors="replace").strip()
            if _is_valid_git_sha(candidate):
                git_head = candidate
            else:
                reasons.append("git_head_invalid")
        elif head_out.timed_out:
            reasons.append("git_head_timeout")
        else:
            reasons.append(f"git_head_failed:exit_{head_out.exit_code}")

        if not budget.is_expired():
            status_out = run_owned(
                ProcessSpec(
                    argv=(str(git_bin), "-C", str(repo_path), "status", "--porcelain"),
                    deadline=budget,
                    max_capture_bytes=2 * 1024 * 1024,
                )
            )
            if status_out.outcome is OutcomeState.SUCCEEDED:
                dirty = bool(status_out.stdout.strip())
            elif status_out.timed_out:
                reasons.append("git_status_timeout")
            else:
                reasons.append(f"git_status_failed:exit_{status_out.exit_code}")
        else:
            reasons.append("git_status_timeout")

    lib_hashes: list[tuple[str, str]] = []
    for raw_lib in native_libs:
        lib_path = Path(raw_lib)
        try:
            digest = sha256_file(lib_path)
            lib_hashes.append((str(lib_path), digest))
        except TimeoutError:
            raise
        except OSError as exc:
            reasons.append(f"native_lib_unreadable:{lib_path}:{type(exc).__name__}")

    return SourceFingerprint(
        repo_dir=str(repo_path),
        git_head=git_head,
        dirty=dirty,
        native_lib_sha256=tuple(lib_hashes),
        unavailable_reasons=tuple(reasons),
    )


def read_bounded_fd(fd: int, max_bytes: int) -> bytes:
    """Read at most max_bytes from the current offset of a caller-owned FD."""
    if max_bytes < 0:
        raise ValueError("max_bytes must be nonnegative")
    data = bytearray()
    while len(data) < max_bytes:
        chunk = os.read(fd, min(_CHUNK_BYTES, max_bytes - len(data)))
        if not chunk:
            break
        data.extend(chunk)
    return bytes(data)


def copy_and_hash_stream(
    source: BinaryIO,
    destination: BinaryIO | None = None,
    *,
    max_bytes: int | None = None,
    deadline: Deadline | None = None,
) -> tuple[str, int]:
    """Copy from the current position and return (SHA-256 hex, byte count)."""
    if max_bytes is not None and max_bytes < 0:
        raise ValueError("max_bytes must be nonnegative")
    digest = hashlib.sha256()
    size = 0
    while True:
        if deadline is not None and deadline.is_expired():
            raise TimeoutError("Stream copy deadline expired")
        request = _CHUNK_BYTES if max_bytes is None else min(_CHUNK_BYTES, max_bytes - size + 1)
        chunk = source.read(request)
        if deadline is not None and deadline.is_expired():
            raise TimeoutError("Stream copy deadline expired")
        if chunk is None:
            raise BlockingIOError("Source would block during stream copy")
        if not chunk:
            return digest.hexdigest(), size
        size += len(chunk)
        if max_bytes is not None and size > max_bytes:
            raise ValueError(f"Stream exceeds {max_bytes} bytes")
        if destination is not None:
            pending = memoryview(chunk)
            while pending:
                if deadline is not None and deadline.is_expired():
                    raise TimeoutError("Stream copy deadline expired")
                written = destination.write(pending)
                if written is None or written <= 0:
                    raise BlockingIOError("Destination made no progress during stream copy")
                pending = pending[written:]
        digest.update(chunk)


def sha256_file_with_size(
    path: Path | str, *, max_bytes: int | None = None, deadline: Deadline | None = None,
) -> tuple[str, int]:
    """Return (SHA-256 hex, byte count) from the same streaming read."""
    with _io_path(path).open("rb") as source:
        return copy_and_hash_stream(source, max_bytes=max_bytes, deadline=deadline)


def sha256_file(path: Path | str, *, deadline: Deadline | None = None) -> str:
    return sha256_file_with_size(path, deadline=deadline)[0]


def staged_atomic_publish(
    path: Path | str,
    source: BinaryIO | Callable[[BinaryIO], object],
    *,
    expected_sha256: str | None = None,
    expected_size: int | None = None,
    max_bytes: int | None = None,
    mode: int | None = None,
    deadline: Deadline | None = None,
    win32_backoff: bool = False,
) -> tuple[str, int]:
    """Stage, verify, and atomically replace a destination with a sibling temp file."""
    if expected_size is not None and expected_size < 0:
        raise ValueError("expected_size must be nonnegative")
    limits = [limit for limit in (max_bytes, expected_size) if limit is not None]
    limit = min(limits) if limits else None
    target = Path(path)
    io_target = _io_path(target)
    io_target.parent.mkdir(parents=True, exist_ok=True)
    staged = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w+b", dir=io_target.parent, prefix=f".{target.name}.", suffix=".tmp", delete=False,
        ) as output:
            staged = Path(output.name)
            # NamedTemporaryFile delegates the binary stream API to its wrapped file.
            stream = cast(BinaryIO, output)
            if callable(source):
                source(stream)
                output.seek(0)
                digest, size = copy_and_hash_stream(stream, max_bytes=limit, deadline=deadline)
            else:
                digest, size = copy_and_hash_stream(source, stream, max_bytes=limit, deadline=deadline)
            if expected_size is not None and expected_size != size:
                raise ValueError(f"Staged size mismatch: expected {expected_size}, got {size}")
            if expected_sha256 is not None and expected_sha256.lower() != digest:
                raise ValueError("Staged SHA-256 mismatch")
            output.flush()
            if not _fsync_disabled():
                os.fsync(output.fileno())
        if mode is not None and os.name != "nt":
            os.chmod(staged, mode)
        staged_path = staged
        _retry_win32_ntfs(
            lambda: os.replace(staged_path, io_target),
            retry_budget_s=1.0 if win32_backoff else 0.0,
            deadline=deadline,
            timeout_message="Atomic publication deadline expired",
        )
        staged = None
        _best_effort_fsync_dir(target.parent)
        return digest, size
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)
