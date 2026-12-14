# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Dedicated triple-no-mux ArtifactStream (256 KiB unified NDJSON + raw byte streaming),
dual-end SHA-256 verification, fsync + atomic os.replace / no-overwrite os.link publication,
commit_possible -> uncertain iron rule, <=4 MiB / <=16 files smart RPC routing, and
remote_read_bytes 1-RTT binary bridge.

[Invariants]
- Depends only on stdlib, mindie_agent.core, and lower mindie_agent.remote modules
  (api, target, auth, ssh_pool).
- Every ArtifactStream SSH command injects TRIPLET_NO_MUX_OPTS (ControlMaster=no,
  ControlPath=none, ControlPersist=no) at the very front of argv (INV-REM-01).
- Streaming memory footprint stays O(ARTIFACT_CHUNK_BYTES = 256 KiB); zero 50ms polling loops.
- Once the final byte chunk of a push is sent (commit_possible=True), ANY subsequent EOF,
  broken pipe, timeout, or transport failure raises UncertainSubmissionError (0 automatic retry).
- Pull defaults to overwrite=False via atomic os.link + unlink (zero manifest.json pollution in
  target local_dir); overwrite=True uses fsync + os.replace with Win AV backoff.
- Always handles `except TimeoutError: raise` before `except OSError:`.
[Timeouts & Locks] Remote push acquires 64-bucket flock (never unlinked); client I/O bounded by
Deadline via selectors (POSIX) / Event-synchronized worker thread (Windows).
[Side-Effect Policy] Zero side effects on import; failed temporary files are always unlinked.
"""

from __future__ import annotations

import contextlib
import fnmatch
import hashlib
import json
import ntpath
import os
import posixpath
import selectors
import stat
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, BinaryIO

from mindie_agent.core.api import (
    Deadline,
    OwnedProcess,
    PlatformKind,
    SpawnSpec,
    SubmissionState,
    current_platform,
    record_degraded,
    spawn_owned,
)
from mindie_agent.core.io import _best_effort_fsync_dir, _fsync_disabled, sha256_file
from mindie_agent.remote.api import (
    ARTIFACT_CHUNK_BYTES,
    ARTIFACT_FAST_MAX_BYTES,
    ARTIFACT_FAST_MAX_FILES,
    MAX_READ_BYTES_CAP,
    TIER_BYTES_THRESHOLD,
    ArtifactEntry,
    ArtifactManifest,
    ContainerMode,
    PathPolicyError,
    RemoteError,
    TargetSpec,
    UncertainSubmissionError,
)
from mindie_agent.remote.auth import load_auth_profile_for_target
from mindie_agent.remote.ssh_pool import (
    TRIPLET_NO_MUX_OPTS,
    MacOSProcessGuardian,
    RpcConnectionPool,
    build_remote_worker_bootstrap,
    build_ssh_argv,
    get_macos_guardian,
    get_rpc_pool,
    wrap_docker_exec_cmd,
)
from mindie_agent.remote.target import validate_remote_path

__all__ = (
    "REMOTE_ARTIFACT_WORKER_SOURCE",
    "TRIPLET_NO_MUX_OPTS",
    "ArtifactPullResult",
    "ArtifactPushResult",
    "ArtifactStream",
    "artifact_manifest",
    "artifact_pull",
    "artifact_push",
    "atomic_replace_with_backoff",
    "build_artifact_stream_ssh_argv",
    "compute_local_manifest",
    "diff_manifests",
    "publish_no_overwrite",
    "remote_read_bytes",
    "should_use_fast_rpc_path",
)

_WIN_REPLACE_RETRY_STEP_S = 0.02
_WIN_REPLACE_RETRY_MAX_S = 0.50

DEFAULT_SENSITIVE_PATTERNS: tuple[str, ...] = (
    ".env", ".env.*", "*.pem", "*.key", "id_rsa", "id_rsa.*", "id_ed25519", "id_ed25519.*",
    ".aws", ".aws/**", ".gcp", ".gcp/**", "credentials.json", ".netrc",
    ".ssh/id_*", "*/.ssh/id_*", "etc/shadow", "etc/gshadow",
)


def is_sensitive_rel_path(rel_path: str) -> bool:
    """Check a normalized POSIX path against the credential exclusion rules."""
    norm = rel_path.lstrip("/")
    name = posixpath.basename(norm)
    parts = norm.split("/")
    return any(
        pat[:-3] in parts if pat.endswith("/**") else
        fnmatch.fnmatchcase(name, pat) or fnmatch.fnmatchcase(norm, pat)
        for pat in DEFAULT_SENSITIVE_PATTERNS
    )


def validate_direct_read_path(path: str, *, root: str | None, cwd: str | None) -> str:
    norm = posixpath.normpath(path)
    if root is not None or cwd is not None or path.startswith("/"):
        norm = validate_remote_path(path, root=root, cwd=cwd)
    if is_sensitive_rel_path(norm):
        raise PathPolicyError("sensitive_path_blocked", "Direct read of a sensitive path is blocked")
    if not norm.startswith("/"):
        return validate_remote_path(path, root=root, cwd=cwd)
    return norm


# Pure-stdlib remote artifact streaming worker (executed via `python3 -I -u`).
# Supports NDJSON + 256 KiB raw byte streaming, 64-bucket flock, lstat symlink refusal,
# dual-end SHA-256 verification, and fsync + os.replace atomic commit.
REMOTE_ARTIFACT_WORKER_SOURCE: str = f"DEFAULT_SENSITIVE_PATTERNS = {DEFAULT_SENSITIVE_PATTERNS!r}\n" + r'''
import fcntl, fnmatch, hashlib, json, os, posixpath, stat, sys, tempfile

CHUNK = 256 * 1024
LOCK_BUCKETS = 64

def _fsync_disabled():
    return os.environ.get("MINDIE_DISABLE_FSYNC", "").strip() == "1"

def _fsync_dir(path):
    if _fsync_disabled():
        return
    flags = getattr(os, "O_RDONLY", 0) | getattr(os, "O_DIRECTORY", 0)
    fd = os.open(path, flags)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)

def _bucket_lock_path(abs_path):
    parent = os.path.dirname(abs_path) or "/"
    base = os.path.basename(abs_path)
    norm_key = f"{os.path.realpath(parent)}/{base}"
    idx = hashlib.sha256(norm_key.encode("utf-8")).digest()[0] & (LOCK_BUCKETS - 1)
    lock_dir = os.path.join(os.path.expanduser("~"), ".cache", "remote-dev", "locks")
    os.makedirs(lock_dir, mode=0o700, exist_ok=True)
    return os.path.join(lock_dir, f"bucket-{idx:02d}.lock")

def _read_exact(stream, n):
    buf = bytearray()
    while len(buf) < n:
        c = stream.read(n - len(buf))
        if not c:
            raise EOFError("unexpected_eof")
        buf.extend(c)
    return bytes(buf)

def _write_json(out, obj):
    out.write((json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8"))
    out.flush()

def _check_root_boundary(path, root_boundary):
    if not root_boundary:
        return True
    rb = os.path.realpath(str(root_boundary))
    cand = os.path.realpath(str(path))
    return cand == rb or cand.startswith(rb.rstrip("/") + "/")

def _drain_put(inp, size):
    rem = size
    while rem > 0:
        _read_exact(inp, min(CHUNK, rem))
        rem -= min(CHUNK, rem)
    inp.readline()

def _handle_put(req, inp, out):
    rel_path = str(req["rel_path"])
    target_path = str(req["target_path"])
    root_boundary = req.get("root")
    size = int(req["size"])
    mode = int(req.get("mode", 0o644)) & 0o777
    overwrite = bool(req.get("overwrite", True))

    parent = os.path.dirname(target_path) or "/"
    if root_boundary:
        probe_dir = parent
        while probe_dir and probe_dir != "/" and not os.path.exists(probe_dir):
            probe_dir = os.path.dirname(probe_dir) or "/"
        if not _check_root_boundary(probe_dir, root_boundary) or not _check_root_boundary(target_path, root_boundary):
            _drain_put(inp, size)
            _write_json(out, {"ok": False, "error": "path_outside_root", "rel_path": rel_path})
            return
    os.makedirs(parent, exist_ok=True)
    if root_boundary and not _check_root_boundary(parent, root_boundary):
        _drain_put(inp, size)
        _write_json(out, {"ok": False, "error": "path_outside_root", "rel_path": rel_path})
        return
    lpath = _bucket_lock_path(target_path)
    lfd = os.open(lpath, os.O_CREAT | os.O_RDWR, 0o600)
    tmp_path = None
    try:
        fcntl.flock(lfd, fcntl.LOCK_EX)
        try:
            st = os.lstat(target_path)
            if stat.S_ISLNK(st.st_mode):
                _drain_put(inp, size)
                _write_json(out, {"ok": False, "error": "refuse_overwrite_symlink", "rel_path": rel_path})
                return
            if not overwrite:
                _drain_put(inp, size)
                _write_json(out, {"ok": False, "error": "target_exists", "rel_path": rel_path})
                return
        except FileNotFoundError:
            pass

        hasher = hashlib.sha256()
        fd, tmp_path = tempfile.mkstemp(prefix=".mindie-art-", suffix=".tmp", dir=parent)
        try:
            rem = size
            while rem > 0:
                chunk = _read_exact(inp, min(CHUNK, rem))
                hasher.update(chunk)
                view = memoryview(chunk)
                off = 0
                while off < len(view):
                    w = os.write(fd, view[off:])
                    if w <= 0:
                        raise OSError("short_write")
                    off += w
                rem -= len(chunk)
            if not _fsync_disabled():
                os.fsync(fd)
        finally:
            os.close(fd)

        tail_line = inp.readline()
        if not tail_line:
            raise EOFError("missing_put_end")
        tail = json.loads(tail_line.decode("utf-8"))
        if tail.get("op") != "put_end":
            raise ValueError("expected_put_end")
        expected_sha = str(tail.get("sha256") or "")
        actual_sha = hasher.hexdigest()
        if expected_sha != actual_sha:
            _write_json(out, {"ok": False, "error": "sha256_mismatch", "rel_path": rel_path, "expected": expected_sha, "actual": actual_sha})
            return

        os.chmod(tmp_path, mode)
        if overwrite:
            os.replace(tmp_path, target_path)
            tmp_path = None
        else:
            os.link(tmp_path, target_path)
        try:
            if tmp_path is not None:
                os.unlink(tmp_path)
                tmp_path = None
            _fsync_dir(parent)
        except Exception as exc:
            _write_json(out, {
                "ok": False, "error": "artifact_publication_uncertain",
                "rel_path": rel_path, "target_path": target_path, "sha256": actual_sha,
                "bytes": size, "submission_state": "uncertain", "detail": str(exc),
            })
            return
        _write_json(out, {"ok": True, "rel_path": rel_path, "sha256": actual_sha, "bytes": size})
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        try:
            fcntl.flock(lfd, fcntl.LOCK_UN)
            os.close(lfd)
        except OSError:
            pass

def _is_sensitive_path(path):
    norm = path.lstrip("/")
    name = posixpath.basename(norm)
    parts = norm.split("/")
    return any(
        pat[:-3] in parts if pat.endswith("/**") else
        fnmatch.fnmatchcase(name, pat) or fnmatch.fnmatchcase(norm, pat)
        for pat in DEFAULT_SENSITIVE_PATTERNS
    )

def _open_direct_read(path, flags):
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

def _handle_get(req, out, *, direct_read=False):
    root = str(req["root_path"])
    entries = list(req.get("entries") or [])
    for rel in entries:
        rel_str = str(rel)
        if not rel_str or "\x00" in rel_str or "\\" in rel_str or rel_str.startswith("/") or ".." in rel_str.split("/"):
            _write_json(out, {"op": "error", "rel_path": rel, "error": "invalid_rel_path"})
            return
        rel_norm = posixpath.normpath(rel_str)
        if rel_norm.startswith("/") or ".." in rel_norm.split("/"):
            _write_json(out, {"op": "error", "rel_path": rel, "error": "invalid_rel_path"})
            return
        full_path = root if rel_norm == "." else os.path.join(root, rel_norm)
        resolved = os.path.realpath(full_path)
        boundary = req.get("root")
        if not direct_read:
            boundary = (boundary or posixpath.dirname(root)) if rel_norm == "." else root
        if not _check_root_boundary(resolved, boundary) or not _check_root_boundary(resolved, req.get("root")):
            _write_json(out, {"op": "error", "rel_path": rel, "error": "path_outside_root"})
            return
        if direct_read and (_is_sensitive_path(posixpath.normpath(full_path)) or _is_sensitive_path(resolved)):
            _write_json(out, {"op": "error", "rel_path": rel, "error": "sensitive_path_blocked"})
            return
        hasher = hashlib.sha256()
        sent = 0
        with open(resolved, "rb", opener=_open_direct_read) as fh:
            st = os.fstat(fh.fileno())
            if not stat.S_ISREG(st.st_mode):
                _write_json(out, {"op": "error", "rel_path": rel, "error": "not_a_regular_file"})
                return
            size = st.st_size
            mode = stat.S_IMODE(st.st_mode)
            _write_json(out, {"op": "file", "rel_path": rel, "size": size, "mode": mode})
            while sent < size:
                chunk = fh.read(min(CHUNK, size - sent))
                if not chunk:
                    raise EOFError("file_truncated_during_get")
                hasher.update(chunk)
                out.write(chunk)
                sent += len(chunk)
        out.flush()
        _write_json(out, {"op": "file_end", "rel_path": rel, "sha256": hasher.hexdigest(), "bytes": size})
    _write_json(out, {"op": "get_done", "ok": True, "count": len(entries)})

def main():
    inp = sys.stdin.buffer
    out = sys.stdout.buffer
    while True:
        line = inp.readline()
        if not line:
            break
        req = json.loads(line.decode("utf-8"))
        op = req.get("op")
        if op == "put":
            _handle_put(req, inp, out)
        elif op == "get":
            _handle_get(req, out)
        elif op == "read":
            _handle_get(req, out, direct_read=True)
        elif op == "quit":
            _write_json(out, {"ok": True, "bye": True})
            break
        else:
            _write_json(out, {"ok": False, "error": f"unknown_op:{op}"})

main()
'''


@dataclass(frozen=True, slots=True)
class ArtifactPushResult:
    """Result of streaming artifact push with dual-end SHA-256 verification."""

    rel_path: str
    target_path: str
    bytes_transferred: int
    sha256: str
    skipped: bool = False
    transport: str = "artifact_stream"


@dataclass(frozen=True, slots=True)
class ArtifactPullResult:
    """Result of streaming artifact pull with zero local manifest.json pollution."""

    local_path: str
    files_transferred: int
    files_skipped: int
    total_bytes: int
    sha256_by_rel: tuple[tuple[str, str], ...] = ()
    transport: str = "artifact_stream"


def should_use_fast_rpc_path(total_bytes: int, file_count: int) -> bool:
    """Return True iff transfer qualifies for <=4 MiB & <=16 files warm RpcConnection fast path."""
    return total_bytes <= ARTIFACT_FAST_MAX_BYTES and file_count <= ARTIFACT_FAST_MAX_FILES


def publish_no_overwrite(tmp_path: Path, dst_path: Path) -> None:
    """Atomically publish tmp_path to dst_path without overwriting existing files (os.link + unlink)."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(tmp_path, dst_path)
    except FileExistsError as exc:
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise RemoteError(
            "artifact_exists_no_overwrite",
            f"Destination already exists and overwrite=False: {dst_path}",
            submission_state=SubmissionState.NOT_SENT,
            details={"path": str(dst_path)},
        ) from exc
    except TimeoutError:
        raise
    except OSError:
        # Cross-filesystem or unsupported hardlink fallback (still check existence strictly)
        if dst_path.exists() or dst_path.is_symlink():
            with contextlib.suppress(OSError):
                tmp_path.unlink()
            raise RemoteError(
                "artifact_exists_no_overwrite",
                f"Destination already exists and overwrite=False: {dst_path}",
                submission_state=SubmissionState.NOT_SENT,
                details={"path": str(dst_path)},
            ) from None
        os.replace(tmp_path, dst_path)
        _best_effort_fsync_dir(dst_path.parent)
        return

    with contextlib.suppress(OSError):
        tmp_path.unlink()
    _best_effort_fsync_dir(dst_path.parent)


def atomic_replace_with_backoff(tmp_path: Path, dst_path: Path) -> None:
    """Atomically replace dst_path with tmp_path, retrying Win32 AV sharing violations up to 0.5s."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    deadline_mono = time.monotonic() + _WIN_REPLACE_RETRY_MAX_S
    while True:
        try:
            os.replace(tmp_path, dst_path)
            _best_effort_fsync_dir(dst_path.parent)
            return
        except TimeoutError:
            raise
        except PermissionError:
            if os.name != "nt" or time.monotonic() >= deadline_mono:
                with contextlib.suppress(OSError):
                    tmp_path.unlink()
                raise
            time.sleep(_WIN_REPLACE_RETRY_STEP_S)
        except OSError:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
            raise


def compute_local_manifest(
    local_root: Path | str,
    *,
    follow_in_root_symlinks: bool = True,
) -> ArtifactManifest:
    """Stream-hash local file or directory into ArtifactManifest with in-root symlink & cycle guard."""
    root = Path(local_root).resolve()
    if not root.exists():
        raise FileNotFoundError(root)
    if root.is_file():
        st = root.stat()
        digest = sha256_file(root)
        entry = ArtifactEntry(
            rel_path=".",
            size=int(st.st_size),
            sha256=digest,
            mode=stat.S_IMODE(st.st_mode),
            mtime_ns=int(st.st_mtime_ns),
        )
        return ArtifactManifest(root_path=str(root), entries=(entry,), total_bytes=int(st.st_size))

    entries: list[ArtifactEntry] = []
    warnings: list[str] = []
    skipped = 0
    total_bytes = 0
    root_real = os.path.realpath(str(root))
    root_st = os.stat(root_real)
    visited_dirs: set[tuple[int, int]] = {(root_st.st_dev, root_st.st_ino)}

    def _walk(cur_dir: Path, rel_prefix: str) -> None:
        nonlocal skipped, total_bytes
        for item in sorted(cur_dir.iterdir(), key=lambda p: p.name):
            rel = f"{rel_prefix}/{item.name}" if rel_prefix else item.name
            try:
                lst = os.lstat(item)
            except TimeoutError:
                raise
            except OSError:
                skipped += 1
                continue

            if stat.S_ISLNK(lst.st_mode):
                if not follow_in_root_symlinks:
                    skipped += 1
                    continue
                target_real = os.path.realpath(str(item))
                if target_real != root_real and not target_real.startswith(root_real + os.sep):
                    skipped += 1
                    warnings.append(f"skipped_symlink_outside_root:{rel}")
                    continue
                try:
                    rst = os.stat(target_real)
                except TimeoutError:
                    raise
                except OSError:
                    skipped += 1
                    warnings.append(f"skipped_dangling_symlink:{rel}")
                    continue
                if stat.S_ISDIR(rst.st_mode):
                    key = (rst.st_dev, rst.st_ino)
                    if key in visited_dirs:
                        skipped += 1
                        warnings.append(f"skipped_symlink_cycle:{rel}")
                        continue
                    visited_dirs.add(key)
                    _walk(Path(target_real), rel)
                elif stat.S_ISREG(rst.st_mode):
                    digest = sha256_file(Path(target_real))
                    sz = int(rst.st_size)
                    total_bytes += sz
                    entries.append(
                        ArtifactEntry(
                            rel_path=rel,
                            size=sz,
                            sha256=digest,
                            mode=stat.S_IMODE(rst.st_mode),
                            mtime_ns=int(rst.st_mtime_ns),
                            is_symlink=True,
                            symlink_target=os.path.relpath(target_real, root_real).replace("\\", "/"),
                        )
                    )
                continue

            if stat.S_ISDIR(lst.st_mode):
                key = (lst.st_dev, lst.st_ino)
                if key in visited_dirs:
                    skipped += 1
                    continue
                visited_dirs.add(key)
                _walk(item, rel)
            elif stat.S_ISREG(lst.st_mode):
                digest = sha256_file(item)
                sz = int(lst.st_size)
                total_bytes += sz
                entries.append(
                    ArtifactEntry(
                        rel_path=rel,
                        size=sz,
                        sha256=digest,
                        mode=stat.S_IMODE(lst.st_mode),
                        mtime_ns=int(lst.st_mtime_ns),
                    )
                )

    _walk(root, "")
    return ArtifactManifest(
        root_path=str(root),
        entries=tuple(entries),
        total_bytes=total_bytes,
        skipped_count=skipped,
        warnings=tuple(warnings),
    )


def diff_manifests(source: ArtifactManifest, dest: ArtifactManifest | None) -> tuple[ArtifactEntry, ...]:
    """Return entries in `source` whose (size, sha256) differs from or is missing in `dest`."""
    if dest is None:
        return source.entries
    dest_index = {e.rel_path: (e.size, e.sha256) for e in dest.entries}
    return tuple(
        entry for entry in source.entries if dest_index.get(entry.rel_path) != (entry.size, entry.sha256)
    )


def build_artifact_stream_ssh_argv(
    target: TargetSpec,
    remote_worker_cmd: str,
    *,
    ssh_bin: str | None = None,
    identity_file: str | None = None,
    identity_sha256: str | None = None,
    platform_override: PlatformKind | None = None,
) -> tuple[str, ...]:
    """Construct SSH argv with triple mux-disable strictly at the front (INV-REM-01)."""
    cmd = remote_worker_cmd
    if target.container_mode is ContainerMode.DOCKER_EXEC:
        if not target.container_id:
            raise RemoteError(
                "unpinned_container_artifact_stream",
                "ArtifactStream on DOCKER_EXEC target requires resolved 64-hex container_id",
                submission_state=SubmissionState.NOT_SENT,
            )
        cmd = wrap_docker_exec_cmd(target.container_id, remote_worker_cmd)
    return build_ssh_argv(
        target,
        cmd,
        ssh_bin=ssh_bin,
        identity_file=identity_file,
        identity_sha256=identity_sha256,
        use_mux=False,
        disable_mux=True,
        platform_override=platform_override,
    )


def _wait_fd_readable(fd: int, deadline: Deadline, label: str) -> None:
    rem = deadline.remaining_s()
    if rem <= 0.0:
        raise TimeoutError(f"ArtifactStream {label} timed out")
    sel = selectors.DefaultSelector()
    try:
        sel.register(fd, selectors.EVENT_READ)
        ready = sel.select(timeout=rem)
    finally:
        sel.close()
    if not ready:
        raise TimeoutError(f"ArtifactStream {label} timed out")


def _read_exact_bounded(stream: BinaryIO, count: int, deadline: Deadline) -> bytes:
    """Read exact `count` bytes honoring Deadline without blocking past timeout."""
    if count == 0:
        return b""
    buf = bytearray()
    fd: int | None = None
    if sys.platform != "win32" and hasattr(stream, "fileno"):
        try:
            fd = stream.fileno()
        except TimeoutError:
            raise
        except (OSError, ValueError):
            fd = None

    if fd is not None:
        old_blocking: bool | None = None
        try:
            old_blocking = os.get_blocking(fd)
            os.set_blocking(fd, False)
        except TimeoutError:
            raise
        except OSError:
            fd = None
        if fd is not None:
            try:
                while len(buf) < count:
                    if deadline.remaining_s() <= 0.0:
                        raise TimeoutError("ArtifactStream read timed out")
                    try:
                        chunk = stream.read(count - len(buf))
                    except BlockingIOError:
                        chunk = None
                    if chunk is None:
                        _wait_fd_readable(fd, deadline, "read")
                        continue
                    if chunk == b"":
                        raise EOFError(f"ArtifactStream EOF after {len(buf)}/{count} bytes")
                    buf.extend(chunk)
                return bytes(buf)
            finally:
                if old_blocking is not None:
                    with contextlib.suppress(OSError):
                        os.set_blocking(fd, old_blocking)

    while len(buf) < count:
        if deadline.remaining_s() <= 0.0:
            raise TimeoutError("ArtifactStream read timed out")
        chunk = stream.read(count - len(buf))
        if not chunk:
            raise EOFError(f"ArtifactStream EOF after {len(buf)}/{count} bytes")
        buf.extend(chunk)
    return bytes(buf)


def _readline_bounded(stream: BinaryIO, deadline: Deadline, *, max_len: int = 1024 * 1024) -> bytes:
    """Read one NDJSON line honoring Deadline without blocking past timeout."""
    if sys.platform != "win32" and hasattr(stream, "fileno"):
        fd: int | None = None
        try:
            fd = stream.fileno()
        except TimeoutError:
            raise
        except (OSError, ValueError):
            fd = None
        if fd is not None:
            old_blocking: bool | None = None
            try:
                old_blocking = os.get_blocking(fd)
                os.set_blocking(fd, False)
            except TimeoutError:
                raise
            except OSError:
                fd = None
            if fd is not None:
                buf = bytearray()
                try:
                    while len(buf) < max_len:
                        if deadline.remaining_s() <= 0.0:
                            raise TimeoutError("ArtifactStream readline timed out")
                        try:
                            chunk = stream.readline(max_len - len(buf))
                        except BlockingIOError:
                            chunk = b""
                        if chunk:
                            buf.extend(chunk)
                            if buf.endswith(b"\n") or len(buf) >= max_len:
                                return bytes(buf)
                            continue
                        # chunk == b"": either EAGAIN or EOF; wait for fd readability then probe 1 byte
                        _wait_fd_readable(fd, deadline, "readline")
                        try:
                            probe = stream.read(1)
                        except BlockingIOError:
                            probe = None
                        if probe is None:
                            continue
                        if probe == b"":
                            if buf:
                                return bytes(buf)
                            raise EOFError("ArtifactStream EOF waiting for NDJSON line")
                        buf.extend(probe)
                        if probe == b"\n" or len(buf) >= max_len:
                            return bytes(buf)
                    return bytes(buf)
                finally:
                    if old_blocking is not None:
                        with contextlib.suppress(OSError):
                            os.set_blocking(fd, old_blocking)
        line = stream.readline(max_len)
        if not line:
            raise EOFError("ArtifactStream EOF waiting for NDJSON line")
        return line

    # Windows / non-fileno fallback: thread + Event wait (zero polling)
    result_box: list[bytes] = []
    err_box: list[BaseException] = []
    done = threading.Event()

    def _reader() -> None:
        try:
            result_box.append(stream.readline(max_len))
        except BaseException as exc:
            err_box.append(exc)
        finally:
            done.set()

    t = threading.Thread(target=_reader, daemon=True)
    t.start()
    if not done.wait(timeout=deadline.remaining_s()):
        raise TimeoutError("ArtifactStream readline timed out")
    if err_box:
        raise err_box[0]
    line = result_box[0] if result_box else b""
    if not line:
        raise EOFError("ArtifactStream EOF waiting for NDJSON line")
    return line



def _is_symlink_or_junction(path: Path) -> bool:
    """Return True if path is a POSIX/Win32 symlink or a Windows NTFS directory junction."""
    if path.is_symlink():
        return True
    is_junction = getattr(path, "is_junction", None)
    return bool(is_junction()) if callable(is_junction) else False


def _resolve_safe_pull_dest(dest_base: Path, rel_path: str) -> Path:
    """Validate an artifact relative path and resolve its local destination strictly inside dest_base."""
    if not isinstance(rel_path, str) or not rel_path or "\x00" in rel_path:
        raise PathPolicyError(
            "artifact_unsafe_rel_path",
            f"Refusing unsafe relative artifact path: {rel_path!r}",
            submission_state=SubmissionState.NOT_SENT,
            details={"rel_path": rel_path},
        )
    if rel_path == ".":
        if _is_symlink_or_junction(dest_base):
            raise PathPolicyError(
                "artifact_unsafe_rel_path",
                f"Refusing symlink/junction artifact destination: {dest_base}",
                submission_state=SubmissionState.NOT_SENT,
                details={"rel_path": rel_path},
            )
        return dest_base

    if "\\" in rel_path or rel_path.startswith("/") or ntpath.splitdrive(rel_path)[0]:
        raise PathPolicyError(
            "artifact_unsafe_rel_path",
            f"Refusing unsafe relative artifact path: {rel_path!r}",
            submission_state=SubmissionState.NOT_SENT,
            details={"rel_path": rel_path},
        )
    raw_parts = rel_path.split("/")
    if any(part == ".." for part in raw_parts):
        raise PathPolicyError(
            "artifact_unsafe_rel_path",
            f"Refusing traversal relative artifact path: {rel_path!r}",
            submission_state=SubmissionState.NOT_SENT,
            details={"rel_path": rel_path},
        )
    norm_rel = posixpath.normpath(rel_path)
    norm_parts = norm_rel.split("/")
    if (
        norm_rel in ("", ".", "/")
        or norm_rel.startswith("/")
        or any(part in ("", ".", "..") or bool(ntpath.splitdrive(part)[0]) for part in norm_parts)
    ):
        raise PathPolicyError(
            "artifact_unsafe_rel_path",
            f"Refusing unsafe relative artifact path: {rel_path!r}",
            submission_state=SubmissionState.NOT_SENT,
            details={"rel_path": rel_path},
        )

    resolved_base = dest_base.resolve()
    cur = dest_base
    for part in norm_parts:
        cur = cur / part
        if _is_symlink_or_junction(cur):
            raise PathPolicyError(
                "artifact_unsafe_rel_path",
                f"Refusing symlink/junction traversal in artifact destination: {rel_path!r}",
                submission_state=SubmissionState.NOT_SENT,
                details={"rel_path": rel_path},
            )

    resolved_dst = cur.resolve()
    if resolved_dst == resolved_base or not resolved_dst.is_relative_to(resolved_base):
        raise PathPolicyError(
            "artifact_unsafe_rel_path",
            f"Refusing artifact destination outside {dest_base}: {rel_path!r}",
            submission_state=SubmissionState.NOT_SENT,
            details={"rel_path": rel_path},
        )
    return cur


def _prepare_safe_pull_parent(dest_base: Path, dst_path: Path, rel_path: str) -> None:
    """Create destination parent directory and re-verify boundary containment before writing."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if rel_path != ".":
        resolved_base = dest_base.resolve()
        if not dst_path.parent.resolve().is_relative_to(resolved_base):
            raise PathPolicyError(
                "artifact_unsafe_rel_path",
                f"Refusing artifact parent directory outside {dest_base}: {rel_path!r}",
                submission_state=SubmissionState.NOT_SENT,
                details={"rel_path": rel_path},
            )

class ArtifactStream:
    """Unified 256 KiB NDJSON + raw byte streaming transport over triple-no-mux SSH stdio."""

    def __init__(
        self,
        *,
        stdin: BinaryIO,
        stdout: BinaryIO,
        stderr: BinaryIO | None = None,
        process: OwnedProcess | None = None,
        guardian: MacOSProcessGuardian | None = None,
        chunk_bytes: int = ARTIFACT_CHUNK_BYTES,
    ) -> None:
        self._stdin = stdin
        self._stdout = stdout
        self._stderr = stderr
        self._process = process
        self._guardian = guardian
        self._chunk_bytes = max(4096, int(chunk_bytes))
        self._closed = False

    @classmethod
    def open_ssh(
        cls,
        target: TargetSpec,
        *,
        ssh_bin: str | None = None,
        python_bin: str | None = None,
    ) -> ArtifactStream:
        """Open a dedicated triple-no-mux SSH ArtifactStream to target."""
        profile = load_auth_profile_for_target(target)
        id_file = profile.identity_file if profile else target.identity_file
        id_hash = profile.identity_sha256 if profile else "default"
        py_exe = python_bin or target.default_python or "python3"
        worker_cmd, stdin_blob = build_remote_worker_bootstrap(
            REMOTE_ARTIFACT_WORKER_SOURCE,
            python_bin=py_exe,
        )
        argv = build_artifact_stream_ssh_argv(
            target,
            worker_cmd,
            ssh_bin=ssh_bin,
            identity_file=id_file,
            identity_sha256=id_hash,
        )
        proc = spawn_owned(
            SpawnSpec(
                argv=argv,
                stdin_pipe=True,
                stdout_pipe=True,
                stderr_pipe=True,
                start_new_session=True,
                kill_tree=True,
            )
        )
        guardian: MacOSProcessGuardian | None = None
        if current_platform() is PlatformKind.DARWIN:
            guardian = get_macos_guardian()
            guardian.register_pgid(proc.pid)

        assert proc.stdin is not None and proc.stdout is not None
        if stdin_blob is not None:
            proc.stdin.write(stdin_blob)
            proc.stdin.flush()
        return cls(
            stdin=proc.stdin,
            stdout=proc.stdout,
            stderr=proc.stderr,
            process=proc,
            guardian=guardian,
        )

    def _write_ndjson(self, obj: dict[str, Any]) -> None:
        line = (json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        self._stdin.write(line)
        self._stdin.flush()

    def push_file(
        self,
        local_path: Path | str,
        rel_path: str,
        target_path: str,
        *,
        overwrite: bool = True,
        mode: int | None = None,
        root: str | None = None,
        deadline: Deadline | None = None,
    ) -> ArtifactPushResult:
        """Stream-push one local file in 256 KiB chunks with dual SHA-256 & commit_possible->uncertain."""
        src = Path(local_path)
        st = src.stat()
        size = int(st.st_size)
        file_mode = stat.S_IMODE(st.st_mode) if mode is None else (mode & 0o777)
        budget = deadline if deadline is not None else Deadline.from_timeout(300.0)
        commit_possible = False

        try:
            put_hdr: dict[str, Any] = {
                "op": "put",
                "rel_path": rel_path,
                "target_path": target_path,
                "size": size,
                "mode": file_mode,
                "overwrite": overwrite,
            }
            if root is not None:
                put_hdr["root"] = root
            self._write_ndjson(put_hdr)
            hasher = hashlib.sha256()
            sent = 0
            with src.open("rb") as fh:
                while sent < size:
                    if budget.is_expired():
                        raise TimeoutError("ArtifactStream push timed out during streaming")
                    chunk = fh.read(min(self._chunk_bytes, size - sent))
                    if not chunk:
                        raise RemoteError(
                            "local_file_truncated",
                            f"Local file truncated while streaming: {src}",
                            submission_state=SubmissionState.NOT_SENT,
                        )
                    hasher.update(chunk)
                    self._stdin.write(chunk)
                    sent += len(chunk)
            self._stdin.flush()

            # Iron rule (SRS-REM-F10 / AC-REM-23): after writing the final chunk, remote may commit!
            commit_possible = True

            local_sha = hasher.hexdigest()
            self._write_ndjson({"op": "put_end", "sha256": local_sha})

            ack_raw = _readline_bounded(self._stdout, budget)
            ack = json.loads(ack_raw.decode("utf-8"))
            if not isinstance(ack, dict):
                raise UncertainSubmissionError(
                    "artifact_push_uncertain",
                    "Malformed non-object ACK after commit_possible=True",
                    details={"rel_path": rel_path, "target_path": target_path},
                )
            if not ack.get("ok"):
                err = str(ack.get("error") or "remote_put_failed")
                if err == "artifact_publication_uncertain":
                    raise UncertainSubmissionError(
                        err,
                        f"Artifact published at {target_path}; directory durability is unconfirmed",
                        details={"rel_path": rel_path, "target_path": target_path, "remote_error": ack},
                    )
                raise RemoteError(
                    err,
                    f"Remote artifact push rejected for {rel_path}: {err}",
                    submission_state=SubmissionState.NOT_SENT,
                    details={"rel_path": rel_path, "remote_error": ack},
                )
            remote_sha = str(ack.get("sha256") or "")
            if remote_sha != local_sha:
                raise RemoteError(
                    "artifact_sha256_mismatch",
                    f"Dual-end SHA-256 mismatch for {rel_path}: local={local_sha}, remote={remote_sha}",
                    submission_state=SubmissionState.UNCERTAIN,
                    details={"rel_path": rel_path, "local_sha256": local_sha, "remote_sha256": remote_sha},
                )
            return ArtifactPushResult(
                rel_path=rel_path,
                target_path=target_path,
                bytes_transferred=size,
                sha256=local_sha,
            )
        except UncertainSubmissionError:
            raise
        except RemoteError:
            raise
        except (EOFError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            if commit_possible:
                raise UncertainSubmissionError(
                    "artifact_push_uncertain",
                    f"Transport failed after commit_possible=True for {target_path}; 0 automatic retries: {exc}",
                    details={
                        "rel_path": rel_path,
                        "target_path": target_path,
                        "commit_possible": True,
                    },
                ) from exc
            raise RemoteError(
                "artifact_push_failed",
                f"Artifact push failed before commit boundary for {rel_path}: {exc}",
                submission_state=SubmissionState.NOT_SENT,
                details={"rel_path": rel_path},
            ) from exc

    def pull_files(
        self,
        remote_root: str,
        entries: tuple[str, ...] | list[str],
        local_dir: Path | str,
        *,
        overwrite: bool = False,
        root: str | None = None,
        expected_entries: dict[str, ArtifactEntry] | None = None,
        deadline: Deadline | None = None,
    ) -> ArtifactPullResult:
        """Stream-pull entries in 256 KiB chunks, verify dual SHA-256, fsync, and publish atomically."""
        budget = deadline if deadline is not None else Deadline.from_timeout(300.0)
        dest_base = Path(local_dir)
        entry_list = list(entries)
        if not entry_list:
            return ArtifactPullResult(
                local_path=str(dest_base),
                files_transferred=0,
                files_skipped=0,
                total_bytes=0,
            )

        for requested_rel in entry_list:
            _resolve_safe_pull_dest(dest_base, requested_rel)

        get_req: dict[str, Any] = {"op": "get", "root_path": remote_root, "entries": entry_list}
        if root is not None:
            get_req["root"] = root
        self._write_ndjson(get_req)
        sha_pairs: list[tuple[str, str]] = []
        seen_rels: set[str] = set()
        total_bytes = 0
        deferred_error: RemoteError | None = None

        for _ in range(len(entry_list)):
            hdr = json.loads(_readline_bounded(self._stdout, budget).decode("utf-8"))
            if hdr.get("op") == "error":
                raise RemoteError(
                    str(hdr.get("error") or "remote_get_failed"),
                    f"Remote artifact pull error: {hdr}",
                    submission_state=SubmissionState.NOT_SENT,
                )
            if hdr.get("op") != "file":
                raise RemoteError(
                    "artifact_protocol_error",
                    f"Expected op='file', got {hdr!r}",
                    submission_state=SubmissionState.NOT_SENT,
                )
            rel_path = str(hdr["rel_path"])
            size = int(hdr["size"])
            mode = int(hdr.get("mode", 0o644)) & 0o777

            dst_path = _resolve_safe_pull_dest(dest_base, rel_path)
            _prepare_safe_pull_parent(dest_base, dst_path, rel_path)
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{dst_path.name}.",
                suffix=".tmp",
                dir=str(dst_path.parent),
            )
            tmp_path: Path | None = Path(tmp_name)
            hasher = hashlib.sha256()
            try:
                try:
                    rem = size
                    while rem > 0:
                        chunk = _read_exact_bounded(self._stdout, min(self._chunk_bytes, rem), budget)
                        hasher.update(chunk)
                        view = memoryview(chunk)
                        off = 0
                        while off < len(view):
                            w = os.write(fd, view[off:])
                            if w <= 0:
                                raise OSError("short_write")
                            off += w
                        rem -= len(chunk)
                    if not _fsync_disabled():
                        os.fsync(fd)
                finally:
                    os.close(fd)

                end_msg = json.loads(_readline_bounded(self._stdout, budget).decode("utf-8"))
                if end_msg.get("op") != "file_end":
                    raise RemoteError(
                        "artifact_protocol_error",
                        f"Expected op='file_end', got {end_msg!r}",
                        submission_state=SubmissionState.NOT_SENT,
                    )
                remote_sha = str(end_msg.get("sha256") or "")
                local_sha = hasher.hexdigest()
                if remote_sha != local_sha:
                    if deferred_error is None:
                        deferred_error = RemoteError(
                            "artifact_sha256_mismatch",
                            f"Dual-end SHA-256 mismatch pulling {rel_path}: local={local_sha}, remote={remote_sha}",
                            submission_state=SubmissionState.NOT_SENT,
                            details={
                                "rel_path": rel_path,
                                "local_sha256": local_sha,
                                "remote_sha256": remote_sha,
                            },
                        )
                    continue

                if expected_entries is not None:
                    exp = expected_entries.get(rel_path)
                    if exp is None or rel_path in seen_rels:
                        if deferred_error is None:
                            deferred_error = RemoteError(
                                "artifact_manifest_mismatch",
                                f"Unexpected or duplicate entry {rel_path!r} from ArtifactStream",
                                submission_state=SubmissionState.NOT_SENT,
                                details={"rel_path": rel_path},
                            )
                        continue
                    if size != exp.size or local_sha != exp.sha256:
                        if deferred_error is None:
                            deferred_error = RemoteError(
                                "artifact_sha256_mismatch",
                                f"Streamed entry {rel_path} does not match manifest "
                                f"(size={size}/{exp.size}, sha256={local_sha}/{exp.sha256})",
                                submission_state=SubmissionState.NOT_SENT,
                                details={
                                    "rel_path": rel_path,
                                    "expected_size": exp.size,
                                    "actual_size": size,
                                    "expected_sha256": exp.sha256,
                                    "actual_sha256": local_sha,
                                },
                            )
                        continue
                seen_rels.add(rel_path)

                if deferred_error is not None:
                    continue

                if os.name != "nt" and tmp_path is not None:
                    with contextlib.suppress(OSError):
                        os.chmod(tmp_path, mode)

                try:
                    assert tmp_path is not None
                    if overwrite:
                        atomic_replace_with_backoff(tmp_path, dst_path)
                    else:
                        publish_no_overwrite(tmp_path, dst_path)
                    tmp_path = None
                except RemoteError as exc:
                    tmp_path = None
                    if deferred_error is None:
                        deferred_error = exc
                    continue
                sha_pairs.append((rel_path, local_sha))
                total_bytes += size
            finally:
                if tmp_path is not None:
                    with contextlib.suppress(OSError):
                        tmp_path.unlink()

        done_msg = json.loads(_readline_bounded(self._stdout, budget).decode("utf-8"))
        if done_msg.get("op") != "get_done" or not done_msg.get("ok"):
            raise RemoteError(
                "artifact_protocol_error",
                f"Expected get_done ACK, got {done_msg!r}",
                submission_state=SubmissionState.NOT_SENT,
            )
        if deferred_error is not None:
            raise deferred_error

        return ArtifactPullResult(
            local_path=str(dest_base),
            files_transferred=len(sha_pairs),
            files_skipped=0,
            total_bytes=total_bytes,
            sha256_by_rel=tuple(sha_pairs),
        )

    def pull_single_to_bytes(
        self,
        remote_path: str,
        *,
        max_bytes: int = MAX_READ_BYTES_CAP,
        root: str | None = None,
        deadline: Deadline | None = None,
    ) -> tuple[bytes, dict[str, Any]]:
        """Stream-pull a single remote file into bounded memory verifying dual-end SHA-256."""
        budget = deadline if deadline is not None else Deadline.from_timeout(120.0)
        get_req: dict[str, Any] = {"op": "read", "root_path": remote_path, "entries": ["."]}
        if root is not None:
            get_req["root"] = root
        self._write_ndjson(get_req)
        hdr = json.loads(_readline_bounded(self._stdout, budget).decode("utf-8"))
        if hdr.get("op") != "file":
            code = str(hdr.get("error", "remote_get_failed"))
            error_type = PathPolicyError if code == "sensitive_path_blocked" else RemoteError
            raise error_type(
                code,
                f"Remote stream read failed: {hdr}",
                submission_state=SubmissionState.NOT_SENT,
            )
        size = int(hdr["size"])
        if size > max_bytes:
            raise RemoteError(
                "read_bytes_limit_exceeded",
                f"Remote file {remote_path} size {size} exceeds max_bytes {max_bytes}",
                submission_state=SubmissionState.NOT_SENT,
                details={"size": size, "max_bytes": max_bytes},
            )
        buf = bytearray()
        hasher = hashlib.sha256()
        rem = size
        while rem > 0:
            chunk = _read_exact_bounded(self._stdout, min(self._chunk_bytes, rem), budget)
            hasher.update(chunk)
            buf.extend(chunk)
            rem -= len(chunk)
        end_msg = json.loads(_readline_bounded(self._stdout, budget).decode("utf-8"))
        if end_msg.get("op") != "file_end":
            raise RemoteError(
                "artifact_protocol_error",
                f"Expected op='file_end', got {end_msg!r}",
                submission_state=SubmissionState.NOT_SENT,
            )
        remote_sha = str(end_msg.get("sha256") or "")
        local_sha = hasher.hexdigest()
        if remote_sha != local_sha:
            raise RemoteError(
                "artifact_sha256_mismatch",
                f"SHA-256 mismatch reading {remote_path}: local={local_sha}, remote={remote_sha}",
                submission_state=SubmissionState.NOT_SENT,
            )
        done_msg = json.loads(_readline_bounded(self._stdout, budget).decode("utf-8"))
        if done_msg.get("op") != "get_done" or not done_msg.get("ok"):
            raise RemoteError(
                "artifact_protocol_error",
                f"Expected get_done ACK, got {done_msg!r}",
                submission_state=SubmissionState.NOT_SENT,
            )
        return (bytes(buf), {"path": remote_path, "size": size, "sha256": local_sha, "transport": "artifact_stream"})

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._write_ndjson({"op": "quit"})
        except TimeoutError as exc:
            record_degraded("artifact_stream_quit_timeout", f"{exc}")
        except OSError as exc:
            record_degraded("artifact_fd_close_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
        with contextlib.suppress(OSError, ValueError):
            self._stdin.close()
        with contextlib.suppress(OSError, ValueError):
            self._stdout.close()
        if self._stderr is not None:
            with contextlib.suppress(OSError, ValueError):
                self._stderr.close()
        if self._process is not None:
            pid = self._process.pid
            try:
                self._process.wait(timeout=1.0)
            except TimeoutError as exc:
                record_degraded("artifact_stream_exit_wait_timeout", f"pid={pid}: {exc}")
            except OSError as exc:
                record_degraded("artifact_directory_fd_close_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
            if self._process.poll() is None:
                with contextlib.suppress(OSError):
                    self._process.terminate_tree(grace_s=0.3)
            with contextlib.suppress(OSError):
                self._process.close()
            if self._guardian is not None:
                self._guardian.unregister_pgid(pid)

    def __enter__(self) -> ArtifactStream:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Smart-routed high-level artifact & remote_read_bytes operations
# ---------------------------------------------------------------------------
def remote_read_bytes(
    target: TargetSpec,
    path: str,
    *,
    max_bytes: int = MAX_READ_BYTES_CAP,
    pool: RpcConnectionPool | None = None,
    deadline: Deadline | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Smart 1-RTT binary read: <=4 MiB via warm RPC_BIN, 4 MiB..max_bytes via ArtifactStream."""
    norm_path = validate_direct_read_path(path, root=target.root, cwd=target.cwd)
    if max_bytes <= 0 or max_bytes > MAX_READ_BYTES_CAP:
        raise ValueError(f"max_bytes must be within 1..{MAX_READ_BYTES_CAP}, got {max_bytes}")
    budget = deadline if deadline is not None else Deadline.from_timeout(120.0)
    rpc_pool = pool if pool is not None else get_rpc_pool()

    target = rpc_pool.pin_stream_target(target, deadline=budget)
    resp = rpc_pool.call_builtin(
        target,
        "read_bytes",
        {
            "path": norm_path,
            "root": target.root,
            "max_inline_bytes": min(TIER_BYTES_THRESHOLD, max_bytes),
            "max_bytes": max_bytes,
        },
        deadline=budget,
    )
    if not resp.ok:
        error_type = PathPolicyError if resp.error_code == "sensitive_path_blocked" else RemoteError
        raise error_type(
            resp.error_code or "read_bytes_failed",
            resp.error_message or f"Failed to read remote bytes: {norm_path}",
            submission_state=SubmissionState.NOT_SENT,
            details=resp.error_details,
        )
    size = int(resp.result.get("size", len(resp.binary_data)))
    if size > max_bytes:
        raise RemoteError(
            "read_bytes_limit_exceeded",
            f"Remote file {norm_path} size {size} exceeds max_bytes {max_bytes}",
            submission_state=SubmissionState.NOT_SENT,
            details={"size": size, "max_bytes": max_bytes},
        )
    if not resp.result.get("needs_stream", False):
        return (resp.binary_data, {**resp.result, "transport": "rpc_bin"})

    with ArtifactStream.open_ssh(target) as stream:
        return stream.pull_single_to_bytes(norm_path, max_bytes=max_bytes, root=target.root, deadline=budget)


def artifact_manifest(
    target: TargetSpec,
    remote_path: str,
    *,
    pool: RpcConnectionPool | None = None,
    deadline: Deadline | None = None,
) -> ArtifactManifest:
    """Collect streaming ArtifactManifest from remote rpc_worker."""
    norm_path = validate_remote_path(remote_path, root=target.root, cwd=target.cwd)
    budget = deadline if deadline is not None else Deadline.from_timeout(120.0)
    rpc_pool = pool if pool is not None else get_rpc_pool()
    resp = rpc_pool.call_builtin(
        target,
        "artifact_manifest",
        {"path": norm_path, "root": target.root},
        deadline=budget,
    )
    if not resp.ok:
        raise RemoteError(
            resp.error_code or "artifact_manifest_failed",
            resp.error_message or f"Failed to collect manifest for {norm_path}",
            submission_state=SubmissionState.NOT_SENT,
            details=resp.error_details,
        )
    entries = tuple(
        ArtifactEntry(
            rel_path=str(item["rel_path"]),
            size=int(item["size"]),
            sha256=str(item["sha256"]),
            mode=int(item.get("mode", 0o644)),
            mtime_ns=int(item.get("mtime_ns", 0)),
            is_symlink=bool(item.get("is_symlink", False)),
            symlink_target=item.get("symlink_target"),
        )
        for item in resp.result.get("entries", ())
    )
    return ArtifactManifest(
        root_path=str(resp.result.get("root_path", norm_path)),
        entries=entries,
        total_bytes=int(resp.result.get("total_bytes", sum(e.size for e in entries))),
        skipped_count=int(resp.result.get("skipped_count", 0)),
        warnings=tuple(str(w) for w in resp.result.get("warnings", ())),
    )


def artifact_pull(
    target: TargetSpec,
    remote_path: str,
    local_path: Path | str,
    *,
    overwrite: bool = False,
    pool: RpcConnectionPool | None = None,
    deadline: Deadline | None = None,
) -> ArtifactPullResult:
    """Pull remote file/dir with (size, sha256) dedup, <=4 MiB/<=16 smart RPC routing, and overwrite=False default."""
    norm_remote = validate_remote_path(remote_path, root=target.root, cwd=target.cwd)
    dest = Path(local_path)
    budget = deadline if deadline is not None else Deadline.from_timeout(300.0)
    rpc_pool = pool if pool is not None else get_rpc_pool()

    target = rpc_pool.pin_stream_target(target, deadline=budget)
    remote_man = artifact_manifest(target, norm_remote, pool=rpc_pool, deadline=budget)
    local_man = compute_local_manifest(dest) if dest.exists() else None
    to_fetch = diff_manifests(remote_man, local_man)
    skipped = len(remote_man.entries) - len(to_fetch)

    if not to_fetch:
        return ArtifactPullResult(
            local_path=str(dest),
            files_transferred=0,
            files_skipped=skipped,
            total_bytes=0,
            transport="dedup_noop",
        )

    net_bytes = sum(e.size for e in to_fetch)
    if should_use_fast_rpc_path(net_bytes, len(to_fetch)):
        source_root = (
            target.root or posixpath.dirname(norm_remote)
            if remote_man.entries[0].rel_path == "."
            else norm_remote
        )
        read_target = replace(target, root=source_root)
        sha_pairs: list[tuple[str, str]] = []
        for entry in to_fetch:
            dst_file = _resolve_safe_pull_dest(dest, entry.rel_path)
            src_remote = (
                norm_remote if entry.rel_path == "." else posixpath.join(norm_remote, entry.rel_path)
            )
            raw_bytes, _ = remote_read_bytes(
                read_target,
                src_remote,
                max_bytes=ARTIFACT_FAST_MAX_BYTES,
                pool=rpc_pool,
                deadline=budget,
            )
            actual_sha = hashlib.sha256(raw_bytes).hexdigest()
            if actual_sha != entry.sha256:
                raise RemoteError(
                    "artifact_sha256_mismatch",
                    f"SHA-256 mismatch on fast-path pull of {entry.rel_path}",
                    submission_state=SubmissionState.NOT_SENT,
                )
            dst_file = _resolve_safe_pull_dest(dest, entry.rel_path)
            _prepare_safe_pull_parent(dest, dst_file, entry.rel_path)
            fd, tmp_name = tempfile.mkstemp(prefix=f".{dst_file.name}.", suffix=".tmp", dir=str(dst_file.parent))
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(raw_bytes)
                    fh.flush()
                    if not _fsync_disabled():
                        os.fsync(fh.fileno())
                if os.name != "nt":
                    with contextlib.suppress(OSError):
                        os.chmod(tmp_path, entry.mode & 0o777)
                if overwrite:
                    atomic_replace_with_backoff(tmp_path, dst_file)
                else:
                    publish_no_overwrite(tmp_path, dst_file)
                tmp_path = None  # type: ignore[assignment]
            finally:
                if tmp_path is not None:
                    with contextlib.suppress(OSError):
                        tmp_path.unlink()
            sha_pairs.append((entry.rel_path, actual_sha))
        return ArtifactPullResult(
            local_path=str(dest),
            files_transferred=len(sha_pairs),
            files_skipped=skipped,
            total_bytes=net_bytes,
            sha256_by_rel=tuple(sha_pairs),
            transport="rpc_bin",
        )

    with ArtifactStream.open_ssh(target) as stream:
        res = stream.pull_files(
            norm_remote,
            [e.rel_path for e in to_fetch],
            dest,
            overwrite=overwrite,
            root=target.root,
            expected_entries={e.rel_path: e for e in to_fetch},
            deadline=budget,
        )
    return ArtifactPullResult(
        local_path=res.local_path,
        files_transferred=res.files_transferred,
        files_skipped=skipped,
        total_bytes=res.total_bytes,
        sha256_by_rel=res.sha256_by_rel,
        transport="artifact_stream",
    )


def artifact_push(
    target: TargetSpec,
    local_path: Path | str,
    remote_path: str,
    *,
    overwrite: bool = True,
    pool: RpcConnectionPool | None = None,
    deadline: Deadline | None = None,
) -> tuple[ArtifactPushResult, ...]:
    """Push local file/dir via triple-no-mux ArtifactStream with dual SHA-256 & uncertain iron rule."""
    norm_remote = validate_remote_path(remote_path, root=target.root, cwd=target.cwd)
    src_root = Path(local_path).resolve()
    budget = deadline if deadline is not None else Deadline.from_timeout(300.0)
    local_man = compute_local_manifest(src_root)

    if target.container_mode is ContainerMode.DOCKER_EXEC:
        rpc_pool = pool if pool is not None else get_rpc_pool()
        target = rpc_pool.pin_stream_target(target, deadline=budget)
    remote_man: ArtifactManifest | None = None
    if pool is not None:
        with contextlib.suppress(RemoteError):
            remote_man = artifact_manifest(target, norm_remote, pool=pool, deadline=budget)

    to_send = diff_manifests(local_man, remote_man)
    skipped_set = {e.rel_path for e in local_man.entries} - {e.rel_path for e in to_send}

    results: list[ArtifactPushResult] = [
        ArtifactPushResult(
            rel_path=e.rel_path,
            target_path=(
                norm_remote if e.rel_path == "." else posixpath.join(norm_remote, e.rel_path)
            ),
            bytes_transferred=0,
            sha256=e.sha256,
            skipped=True,
            transport="dedup_noop",
        )
        for e in local_man.entries
        if e.rel_path in skipped_set
    ]

    if not to_send:
        return tuple(results)

    with ArtifactStream.open_ssh(target) as stream:
        for entry in to_send:
            src_file = src_root if entry.rel_path == "." else src_root.joinpath(*entry.rel_path.split("/"))
            dst_remote = (
                norm_remote if entry.rel_path == "." else posixpath.join(norm_remote, entry.rel_path)
            )
            results.append(
                stream.push_file(
                    src_file,
                    entry.rel_path,
                    dst_remote,
                    overwrite=overwrite,
                    mode=entry.mode,
                    root=target.root,
                    deadline=budget,
                )
            )
    return tuple(results)
