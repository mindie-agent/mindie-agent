# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] mindie-graded-index/3 persistence, local/feeds physical isolation merge, and lock-free hot swap.

[Invariants]
- Physical local/ and feeds/ trees are scanned independently and never overwrite each other on disk.
- Unregistered local units default to origin_tier='local-only'; corrupt registries fail admission.
- Snapshot files carry precomputed metadata, term_freqs, closures, and file_sha256 pointers
  for the 535 L1–L4 units in the corpus, without embedding full Markdown bodies.
- SnapshotManager.current() performs a single os.stat on active-pointer.json for lock-free hot swap,
  and falls back to in-memory indexing when the pointer is absent.
- On-demand body reads always go through core.io.safe_read_bounded + SHA-256 verification + 8 MiB LRU.
- Zero sqlite3 or state_store imports.
[Timeouts & Locks] Lock-free pointer stat on hot reads; atomic os.replace on write_snapshot.
[Side-Effect Policy] The installed feed is materialized once per archive digest in the user KB home.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import shutil
import stat
import tarfile
import tempfile
import zipfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

from mindie_agent.core.io import atomic_write_text, safe_read_bounded, sha256_file
from mindie_agent.core.observability import record_degraded
from mindie_agent.core.outcome import DrvFSUnsupportedError, PreconditionError, StateCorruptError
from mindie_agent.core.platform import (
    is_wsl_drvfs,
    resolve_data_home,
    strip_extended_path_prefix,
    to_win_extended_path,
)
from mindie_agent.knowledge.api import (
    CORPUS_SCHEMA_VERSION,
    INDEX_SCHEMA_VERSION,
    ConditionalAvoidEntry,
    EvidenceStrength,
    GradedUnit,
    OriginTier,
    SourceLayer,
    UnitCategory,
    UnitTier,
)
from mindie_agent.knowledge.index import (
    DEFAULT_BODY_CACHE_MAX_BYTES,
    BoundedBodyCache,
    FrozenKnowledgeSnapshot,
    IndexedUnit,
    IndexIntegrityError,
    assemble_frozen_snapshot_from_indexed,
    build_frozen_snapshot,
)
from mindie_agent.knowledge.model import (
    UnitValidationError,
    canonical_json,
    freeze_mapping,
    parse_origin_tier,
    parse_unit_bytes,
    parse_unit_status,
    split_frontmatter,
)
from mindie_agent.knowledge.tokenizer import (
    VocabBundle,
    default_vocab_bundle,
    load_vocab,
    load_vocab_members,
)
from mindie_agent.knowledge.uri import (
    MAX_UNIT_FILE_BYTES,
    derive_node_path,
    is_windows_reserved_name,
    validate_corpus_relpath,
    validate_unit_id,
)

__all__ = (
    "COMPACT_FEED_MANIFEST_NAME",
    "COMPACT_FEED_SCHEMA_VERSION",
    "CORPORA_EMPTY_REMEDIATION",
    "CORPORA_EMPTY_WARNING",
    "SnapshotManager",
    "build_snapshot",
    "compact_feed_relpath",
    "compact_staged_corpus_dir",
    "deserialize_snapshot",
    "extract_corpora_archive_compact",
    "load_compact_feed_manifest",
    "load_snapshot_from_file",
    "merge_layer_units",
    "read_local_registry",
    "resolve_active_feeds_root",
    "resolve_kb_root",
    "scan_nodes_tree",
    "serialize_snapshot",
    "write_snapshot",
)

COMPACT_FEED_MANIFEST_NAME: str = "compact-paths.json"
COMPACT_FEED_SCHEMA_VERSION: str = "mindie-kb-compact-paths/1"
LOCAL_REGISTRY_SCHEMA_VERSION: str = "mindie-local-registry/1"
_MAX_COMPACT_MANIFEST_BYTES: int = 16 * 1024 * 1024
_MAX_CORPUS_UNCOMPRESSED_BYTES: int = 256 * 1024 * 1024
_COMPACT_CHUNK_BYTES: int = 65_536
_WIN_ILLEGAL_ARCHIVE_CHARS: frozenset[str] = frozenset('<>:"|?*')
CORPORA_EMPTY_WARNING: str = "corpora_empty"
CORPORA_EMPTY_REMEDIATION: str = (
    "Knowledge base has 0 indexed units (no corpora synced). "
    "Sync an offline bundle with `mindie kb sync --offline-bundle <mindie-corpora.tar.gz>` "
    "or sync online with `mindie kb sync --bundle-url <https://...>`."
)

_MAX_POINTER_BYTES: int = 65_536
_MAX_REGISTRY_BYTES: int = 4 * 1024 * 1024
_MAX_SNAPSHOT_BYTES: int = 32 * 1024 * 1024
_RELEASE_ID_RE = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")
_RELEASE_TAG_RE = re.compile(r"[0-9a-f]{16}")
_LEGACY_TAG_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
_FILE_SHA256_RE = re.compile(r"[0-9a-f]{64}")


def resolve_kb_root() -> Path:
    """Resolve the local KB root without creating it (MINDIE_KB_HOME -> $MINDIE_DATA_HOME/kb)."""
    override = os.environ.get("MINDIE_KB_HOME")
    if override and override.strip():
        return Path(override).expanduser()
    return resolve_data_home() / "kb"


def _env_feeds_root() -> Path | None:
    """Resolve an explicit filesystem override without using the working directory."""
    raw = os.environ.get("MINDIE_KB_FEEDS_ROOT")
    if not raw or not raw.strip():
        return None
    candidate = Path(raw.strip()).expanduser()
    if not candidate.is_absolute():
        raise StateCorruptError(candidate, "MINDIE_KB_FEEDS_ROOT must be an absolute path")
    return candidate.resolve()


def _repo_local_corpora_root() -> Path | None:
    """Locate the corpus alongside the source distribution containing this package."""
    repo = Path(__file__).resolve().parents[2]
    corpus = repo / "corpora"
    return corpus if (repo / "pyproject.toml").is_file() and corpus.is_dir() else None


def _read_manifest_corpus_version(feeds_root: Path) -> str | None:
    manifest_path = feeds_root / "corpus-manifest.json"
    manifest = _read_optional_state_object(manifest_path, max_bytes=16_384)
    if manifest is None:
        return None
    return _manifest_corpus_version(manifest, manifest_path)


def _manifest_corpus_version(manifest: object, manifest_path: Path) -> str:
    if not isinstance(manifest, dict):
        raise StateCorruptError(manifest_path, "expected a JSON object")
    if manifest.get("schema") != CORPUS_SCHEMA_VERSION:
        raise StateCorruptError(manifest_path, f"expected {CORPUS_SCHEMA_VERSION} metadata")
    version = manifest.get("corpus_version")
    if not isinstance(version, str) or not version.strip():
        raise StateCorruptError(manifest_path, "missing or invalid corpus_version")
    return version.strip()


def _stat_optional_state_path(path: Path, *, state_root: Path | None = None) -> os.stat_result | None:
    st: os.stat_result | None = None
    try:
        st = os.lstat(to_win_extended_path(path))
    except FileNotFoundError as exc:
        if os.name == "nt":
            # Windows can report a missing child even when an ancestor is a file.
            # Only inspect KB state. A read-only install may have no usable data directory.
            root = path.parent if state_root is None else state_root
            for parent in path.parents:
                if not parent.is_relative_to(root):
                    break
                try:
                    parent_stat = os.stat(to_win_extended_path(parent))
                except FileNotFoundError:
                    continue
                if not stat.S_ISDIR(parent_stat.st_mode):
                    raise NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), str(parent)) from exc
                break
    return st


def _read_optional_state_object(
    path: Path, *, max_bytes: int, state_root: Path | None = None
) -> dict[str, Any] | None:
    st = _stat_optional_state_path(path, state_root=state_root)
    if st is None:
        return None
    if not stat.S_ISREG(st.st_mode):
        raise StateCorruptError(path, "expected a regular file")
    return _read_state_object(path, max_bytes=max_bytes)


def _read_state_object(path: Path, *, max_bytes: int) -> dict[str, Any]:
    try:
        res = safe_read_bounded(path, root=path.parent, max_bytes=max_bytes)
        if res.truncated:
            raise StateCorruptError(path, f"exceeds {max_bytes} bytes")
        data = json.loads(res.data.decode("utf-8"))
    except TimeoutError:
        raise
    except ValueError as exc:
        raise StateCorruptError(path, str(exc)) from exc
    if not isinstance(data, dict):
        raise StateCorruptError(path, "expected a JSON object")
    return data


def is_feed_release_id(value: object) -> bool:
    """Accept full Git object IDs and SHA-256 bundle release IDs."""
    return isinstance(value, str) and _RELEASE_ID_RE.fullmatch(value) is not None


def _feed_pointer_sha(data: Mapping[str, Any], pointer_path: Path) -> str:
    release_sha = data.get("release_sha")
    if not isinstance(release_sha, str) or not is_feed_release_id(release_sha):
        raise StateCorruptError(pointer_path, "invalid release_sha")
    return release_sha


def _require_feed_directory(root: Path, pointer_path: Path) -> None:
    try:
        st = os.lstat(to_win_extended_path(root))
    except FileNotFoundError as exc:
        raise StateCorruptError(pointer_path, f"missing pinned feed release: {root}") from exc
    if not stat.S_ISDIR(st.st_mode):
        raise StateCorruptError(pointer_path, f"invalid pinned feed release directory: {root}")


def _require_feed_tree(root: Path, source: Path) -> None:
    _require_feed_directory(root, source)
    if not (root / "nodes").is_dir() and not (root / COMPACT_FEED_MANIFEST_NAME).is_file():
        raise StateCorruptError(source, f"missing feed units directory or compact manifest: {root}")


def _validate_feed_root(root: Path, source: Path, *, legacy_version: str | None = None) -> str:
    _require_feed_tree(root, source)
    version = _read_manifest_corpus_version(root)
    if version is not None:
        return version
    # Older, unversioned pointers can pin a validated compact index without a corpus manifest.
    if legacy_version is not None and (root / COMPACT_FEED_MANIFEST_NAME).is_file():
        load_compact_feed_manifest(root)
        return legacy_version
    raise StateCorruptError(root / "corpus-manifest.json", "missing corpus manifest")


def _materialize_bundled_feed(archive: Path, kb_root: Path) -> tuple[Path, str]:
    cache = kb_root.resolve() / "bundled"
    root = cache / sha256_file(archive)
    io_root = Path(to_win_extended_path(root))
    if io_root.exists() or io_root.is_symlink():
        return root, _validate_feed_root(root, archive)

    os.makedirs(to_win_extended_path(cache), exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".corp-", dir=to_win_extended_path(cache)) as scratch:
        staged = Path(scratch) / "feed"
        staged.mkdir()
        present_dirs, files_map = _extract_tar_compact(
            Path(to_win_extended_path(archive)), staged,
            max_uncompressed_bytes=_MAX_CORPUS_UNCOMPRESSED_BYTES,
        )
        _write_compact_manifest(staged, present_dirs=present_dirs, files_map=files_map)
        version = _validate_feed_root(staged, archive)
        try:
            os.rename(staged, io_root)
        except TimeoutError:
            raise
        except OSError as exc:
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            # A concurrent reader already published the same archive.
            version = _validate_feed_root(root, archive)
    return root, version


def _reject_wsl_drvfs(*paths: Path | None) -> None:
    for path in paths:
        if path is not None and is_wsl_drvfs(path):
            raise DrvFSUnsupportedError(path, "drvfs")


def resolve_active_feeds_root(
    kb_root: Path,
    *,
    allow_env_override: bool = True,
    allow_repo_fallback: bool = True,
    read_only: bool = False,
) -> tuple[Path | None, str, str]:
    """Resolve the feed source. Read-only callers receive the bundled archive itself."""
    _reject_wsl_drvfs(kb_root)
    if allow_env_override:
        env_root = _env_feeds_root()
        if env_root is not None:
            _reject_wsl_drvfs(env_root)
            return env_root, "", _validate_feed_root(env_root, env_root)

    feeds_dir = kb_root / "feeds"
    pointer_path = feeds_dir / "active-pointer.json"
    data = _read_optional_state_object(pointer_path, max_bytes=_MAX_POINTER_BYTES, state_root=kb_root)
    if data is not None:
        release_sha = _feed_pointer_sha(data, pointer_path)
        tag = release_sha[:16]
        if data.get("release_dir") != tag:
            raise StateCorruptError(
                pointer_path,
                "invalid release_dir; run `mindie kb index --migrate-feed-pointer` for legacy pointers",
            )
        corpus_version = data.get("corpus_version")
        if not isinstance(corpus_version, str) or not corpus_version.strip():
            raise StateCorruptError(pointer_path, "missing or invalid corpus_version")
        release_root = feeds_dir / "r" / tag
        if release_root.resolve() != kb_root.resolve() / "feeds" / "r" / tag:
            raise StateCorruptError(pointer_path, f"pinned feed release must stay inside the release directory: {release_root}")
        version = _validate_feed_root(
            release_root, pointer_path,
            legacy_version=corpus_version if "schema" not in data else None,
        )
        if version != corpus_version:
            raise StateCorruptError(pointer_path, f"corpus_version does not match pinned feed manifest: {release_root}")
        return release_root, release_sha, corpus_version

    if allow_env_override:
        package = Path(__file__).resolve().parent
        bundle_dir = package.parent / "_bundled"
        archive = bundle_dir / "corpora.tar.gz"
        if archive.is_file():
            if read_only:
                return archive, "", ""
            root, version = _materialize_bundled_feed(archive, kb_root)
            return root, "", version
        for bundled in (bundle_dir / "corpora", package / "_bundled" / "corpora"):
            if bundled.exists() or bundled.is_symlink():
                return bundled, "", _validate_feed_root(bundled, bundled)

    if allow_env_override and allow_repo_fallback:
        repo_root = _repo_local_corpora_root()
        if repo_root is not None:
            return repo_root, "", _validate_feed_root(repo_root, repo_root)

    return None, "", "0.2.0"


def migrate_feed_pointer(kb_root: Path) -> Path:
    """Install an existing legacy release at its canonical path and rewrite its active pointer."""
    feeds_dir = kb_root / "feeds"
    pointer_path = feeds_dir / "active-pointer.json"
    data = _read_optional_state_object(pointer_path, max_bytes=_MAX_POINTER_BYTES, state_root=kb_root)
    if data is None:
        raise StateCorruptError(pointer_path, "no active feed pointer to migrate")
    release_sha = _feed_pointer_sha(data, pointer_path)
    tag = release_sha[:16]
    old_tag = data.get("release_dir", tag)
    if isinstance(old_tag, str) and old_tag.startswith(("r/", "r\\")):
        old_tag = old_tag[2:]
    if (
        not isinstance(old_tag, str)
        or _LEGACY_TAG_RE.fullmatch(old_tag) is None
        or is_windows_reserved_name(old_tag)
    ):
        raise StateCorruptError(pointer_path, "invalid legacy release_dir")
    corpus_version = data.get("corpus_version")
    if not isinstance(corpus_version, str) or not corpus_version.strip():
        raise StateCorruptError(pointer_path, "missing or invalid corpus_version")

    release_root = feeds_dir / "r" / tag
    try:
        target_stat = os.lstat(to_win_extended_path(release_root))
    except FileNotFoundError:
        legacy_root = feeds_dir / "releases" / release_sha if old_tag == tag else feeds_dir / "r" / old_tag
        _require_feed_directory(legacy_root, pointer_path)
        release_root.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".m-", dir=release_root.parent) as scratch:
            staged = Path(scratch) / "release"
            if load_compact_feed_manifest(legacy_root, migrating=True) is None:
                compact_staged_corpus_dir(legacy_root, staged)
            else:
                shutil.copytree(to_win_extended_path(legacy_root), to_win_extended_path(staged), symlinks=True)
            scan_nodes_tree(staged, source_layer="feed")
            os.replace(to_win_extended_path(staged), to_win_extended_path(release_root))
    else:
        if not stat.S_ISDIR(target_stat.st_mode):
            raise StateCorruptError(pointer_path, f"invalid pinned feed release directory: {release_root}")
    data["release_dir"] = tag
    atomic_write_text(pointer_path, json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    return release_root


def read_local_registry_entries(local_root: Path) -> dict[str, dict[str, Any]]:
    """Read and validate local registry entries, retaining their publication metadata."""
    registry_path = local_root / "local-registry.json"
    raw = _read_optional_state_object(registry_path, max_bytes=_MAX_REGISTRY_BYTES)
    if raw is None:
        return {}
    if "schema" in raw and raw["schema"] != LOCAL_REGISTRY_SCHEMA_VERSION:
        raise StateCorruptError(registry_path, "invalid registry schema")
    source_map = raw.get("units", raw)
    if not isinstance(source_map, Mapping):
        raise StateCorruptError(registry_path, "'units' must be a JSON object")

    entries: dict[str, dict[str, Any]] = {}
    for uid, entry in source_map.items():
        metadata = dict(entry) if isinstance(entry, Mapping) else {"origin_tier": entry}
        try:
            validate_unit_id(uid)
            metadata["origin_tier"] = parse_origin_tier(metadata.get("origin_tier"))
        except ValueError as exc:
            raise StateCorruptError(registry_path, f"{uid!r}: {exc}") from exc
        entries[uid] = metadata
    return entries


def read_local_registry(local_root: Path) -> dict[str, OriginTier]:
    """Return the recorded origin tier for each registered local unit."""
    return {
        uid: cast(OriginTier, entry["origin_tier"])
        for uid, entry in read_local_registry_entries(local_root).items()
    }


def _safe_compact_suffix(norm_path: str, *, default: str) -> str:
    filename = norm_path.rsplit("/", 1)[-1]
    if "." in filename and not filename.startswith("."):
        ext = "." + filename.rsplit(".", 1)[1].lower()
        if 1 < len(ext) <= 12 and ext[1:].isascii() and ext[1:].isalnum():
            return ext
    return default


def compact_feed_relpath(logical_relpath: str) -> str:
    """Map a logical corpus relative path to a short (<= 80 char) Windows-safe storage path."""
    norm = strip_extended_path_prefix(logical_relpath).replace("\\", "/").lstrip("/")
    while norm.startswith("./"):
        norm = norm[2:]
    if not norm or "\x00" in norm:
        raise ValueError(f"Invalid logical corpus relpath: {logical_relpath!r}")
    if norm == "corpus-manifest.json":
        return norm
    if norm.startswith("nodes/"):
        digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        suffix = _safe_compact_suffix(norm, default=".md" if norm.endswith(".md") else "")
        return f"n/{digest[:2]}/{digest[:16]}{suffix}"
    if norm.startswith("evidence/"):
        digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        suffix = _safe_compact_suffix(norm, default="")
        return f"e/{digest[:2]}/{digest[:16]}{suffix}"
    if norm.startswith("vocab/") and len(norm) <= 64:
        return norm
    if "/" not in norm and len(norm) <= 64:
        return norm
    digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
    suffix = _safe_compact_suffix(norm, default="")
    bucket = "v" if norm.startswith("vocab/") else "x"
    return f"{bucket}/{digest[:2]}/{digest[:16]}{suffix}"


def _allocate_compact_relpath(logical_relpath: str, used: dict[str, str]) -> str:
    cand = compact_feed_relpath(logical_relpath)
    existing = used.get(cand)
    if existing is None or existing == logical_relpath:
        used[cand] = logical_relpath
        return cand
    bucket = "n" if logical_relpath.startswith("nodes/") else (
        "e" if logical_relpath.startswith("evidence/") else (
            "v" if logical_relpath.startswith("vocab/") else "x"
        )
    )
    suffix = _safe_compact_suffix(logical_relpath, default="")
    for salt in range(1, 1024):
        digest = hashlib.sha256(f"{logical_relpath}\0{salt}".encode()).hexdigest()
        alt = f"{bucket}/{digest[:2]}/{digest[:16]}{suffix}"
        if alt not in used:
            used[alt] = logical_relpath
            return alt
    raise ValueError(f"Unable to allocate collision-free compact path for {logical_relpath!r}")


def _validate_archive_logical_relpath(raw_name: str) -> str | None:
    if not raw_name or "\x00" in raw_name:
        raise PreconditionError(
            "ARCHIVE_UNSAFE_PATH",
            f"Archive entry contains empty or NUL path: {raw_name!r}",
            "Rebuild the archive without malformed paths.",
        )
    normalized = raw_name.replace("\\", "/")
    if normalized.startswith("/") or (len(normalized) >= 2 and normalized[1] == ":"):
        raise PreconditionError(
            "ARCHIVE_ABSOLUTE_PATH",
            f"Archive entry uses an absolute or drive-qualified path: {raw_name!r}",
            "Use relative archive paths without drive letters or leading slashes.",
        )
    parts = [part for part in normalized.split("/") if part and part != "."]
    if not parts:
        return None
    for segment in parts:
        if segment == "..":
            raise PreconditionError(
                "ARCHIVE_PATH_TRAVERSAL",
                f"Archive entry attempts path traversal: {raw_name!r}",
                "Remove parent directory ('..') segments from archive entries.",
            )
        if any(ord(ch) < 32 or ch in _WIN_ILLEGAL_ARCHIVE_CHARS for ch in segment):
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
        if is_windows_reserved_name(segment):
            raise PreconditionError(
                "ARCHIVE_WINDOWS_DEVICE_NAME",
                f"Archive entry collides with Windows reserved device name: {raw_name!r}",
                "Rename files away from Windows reserved device names.",
            )
    return "/".join(parts)


def _detect_single_wrapper(entries: Sequence[tuple[str, bool]]) -> str | None:
    file_paths = {rel for rel, is_dir in entries if not is_dir}
    if "corpus-manifest.json" in file_paths:
        return None
    tops = {
        rel.split("/", 1)[0]
        for rel, _ in entries
        if not rel.startswith(".") and rel.split("/", 1)[0] != "__MACOSX"
    }
    if len(tops) == 1:
        wrapper = next(iter(tops))
        if f"{wrapper}/corpus-manifest.json" in file_paths:
            return wrapper
    return None


def _write_compact_manifest(
    dest_root: Path,
    *,
    present_dirs: set[str],
    files_map: dict[str, str],
) -> None:
    if "vocab" in present_dirs:
        os.makedirs(to_win_extended_path(dest_root / "vocab"), exist_ok=True)
    payload = {
        "schema": COMPACT_FEED_SCHEMA_VERSION,
        "dirs": sorted(present_dirs),
        "files": dict(sorted(files_map.items())),
    }
    manifest_path = dest_root / COMPACT_FEED_MANIFEST_NAME
    atomic_write_text(
        manifest_path,
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n",
    )


def _strip_wrapper_prefix(norm: str, wrapper: str | None) -> str | None:
    if wrapper is None:
        return norm or None
    prefix = f"{wrapper}/"
    if norm == wrapper or not norm.startswith(prefix):
        return None
    logical = norm[len(prefix) :]
    return logical or None


def _stream_compact_file(
    src_fh: Any,
    *,
    dest_root: Path,
    logical: str,
    used_compact: dict[str, str],
    files_map: dict[str, str],
    present_dirs: set[str],
    total_written: int,
    max_uncompressed_bytes: int,
    label: str,
) -> int:
    if "/" in logical:
        present_dirs.add(logical.split("/", 1)[0])
    if logical == COMPACT_FEED_MANIFEST_NAME:
        return total_written
    compact_rel = _allocate_compact_relpath(logical, used_compact)
    target = dest_root / compact_rel
    os.makedirs(to_win_extended_path(target.parent), exist_ok=True)
    with open(to_win_extended_path(target), "wb") as dst:
        while chunk := src_fh.read(_COMPACT_CHUNK_BYTES):
            total_written += len(chunk)
            if total_written > max_uncompressed_bytes:
                raise PreconditionError(
                    "ARCHIVE_SIZE_LIMIT",
                    f"{label} uncompressed payload exceeds limit ({max_uncompressed_bytes} bytes).",
                    "Inspect archive for decompression inflation.",
                )
            dst.write(chunk)
    if logical.startswith(("nodes/", "evidence/")) or compact_rel != logical:
        files_map[logical] = compact_rel
    return total_written


def _extract_zip_compact(
    io_archive: Path,
    dest_root: Path,
    *,
    max_uncompressed_bytes: int,
) -> tuple[set[str], dict[str, str]]:
    files_map: dict[str, str] = {}
    used_compact: dict[str, str] = {}
    present_dirs: set[str] = set()
    total_written = 0
    with zipfile.ZipFile(io_archive, "r") as zf:
        validated: list[tuple[zipfile.ZipInfo, str, bool]] = []
        declared_total = 0
        for info in zf.infolist():
            mode = (info.external_attr >> 16) & 0o170000
            if mode == stat.S_IFLNK:
                raise PreconditionError(
                    "ARCHIVE_SYMLINK_FORBIDDEN",
                    f"ZIP archive contains forbidden symlink entry: {info.filename!r}",
                    "Repackage archive without symbolic links.",
                )
            norm = _validate_archive_logical_relpath(info.filename)
            if norm is None:
                continue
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
            validated.append((info, norm, is_dir))

        wrapper = _detect_single_wrapper([(n, d) for _, n, d in validated])
        for info, norm, is_dir in validated:
            logical = _strip_wrapper_prefix(norm, wrapper)
            if logical is None:
                continue
            if is_dir:
                present_dirs.add(logical.split("/", 1)[0])
                if logical == "vocab" or (logical.startswith("vocab/") and len(logical) <= 64):
                    os.makedirs(to_win_extended_path(dest_root / logical), exist_ok=True)
                continue
            with zf.open(info, "r") as src:
                total_written = _stream_compact_file(
                    src,
                    dest_root=dest_root,
                    logical=logical,
                    used_compact=used_compact,
                    files_map=files_map,
                    present_dirs=present_dirs,
                    total_written=total_written,
                    max_uncompressed_bytes=max_uncompressed_bytes,
                    label="ZIP",
                )
    return present_dirs, files_map


def _validated_tar_members(
    tf: tarfile.TarFile, max_uncompressed_bytes: int,
) -> list[tuple[tarfile.TarInfo, str, bool]]:
    validated: list[tuple[tarfile.TarInfo, str, bool]] = []
    declared_total = 0
    for member in tf:
        if member.issym() or member.islnk() or member.isdev() or member.isfifo():
            raise PreconditionError(
                "ARCHIVE_SYMLINK_FORBIDDEN",
                f"TAR archive contains forbidden link or device entry: {member.name!r}",
                "Repackage archive with regular files and directories only.",
            )
        norm = _validate_archive_logical_relpath(member.name)
        if norm is None:
            continue
        if member.isdir():
            validated.append((member, norm, True))
            continue
        if not member.isfile() or member.sparse is not None:
            raise PreconditionError(
                "ARCHIVE_UNSAFE_MEMBER",
                f"TAR archive contains unsupported entry type: {member.name!r}",
                "Repackage archive with regular files and directories only.",
            )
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
        validated.append((member, norm, False))

    wrapper = _detect_single_wrapper([(n, d) for _, n, d in validated])
    return [
        (member, logical, is_dir)
        for member, name, is_dir in validated
        if (logical := _strip_wrapper_prefix(name, wrapper)) is not None
    ]


def read_bundled_feed(archive: Path) -> tuple[dict[str, GradedUnit], VocabBundle, str]:
    """Read units and vocabulary from the wheel archive without materializing the feed."""
    with tarfile.open(to_win_extended_path(archive), "r:gz") as tf:
        files: dict[str, tarfile.TarInfo] = {}
        has_vocab = False
        for member, name, is_dir in _validated_tar_members(tf, _MAX_CORPUS_UNCOMPRESSED_BYTES):
            has_vocab |= name == "vocab" or name.startswith("vocab/")
            if not is_dir:
                if name in files:
                    raise ValueError(f"Duplicate bundled feed path: {name}")
                files[name] = member

        def read_member(member: tarfile.TarInfo, limit: int) -> bytes:
            if member.size > limit:
                raise ValueError(f"Bundled feed member exceeds {limit} bytes: {member.name}")
            with tf.extractfile(member) as src:
                return src.read()

        def read(name: str, limit: int) -> bytes | None:
            member = files.get(name)
            return read_member(member, limit) if member is not None else None

        manifest_path = archive / "corpus-manifest.json"
        manifest = read("corpus-manifest.json", 16_384)
        if manifest is None:
            raise StateCorruptError(manifest_path, "missing corpus manifest")
        version = _manifest_corpus_version(json.loads(manifest), manifest_path)
        units: dict[str, GradedUnit] = {}
        for name, member in files.items():
            if not (name.startswith("nodes/") and name.endswith(".md")):
                continue
            validate_corpus_relpath(name)
            data = read_member(member, MAX_UNIT_FILE_BYTES)
            unit = parse_unit_bytes(
                data, node_path=derive_node_path(name[len("nodes/"):]),
                source_layer="feed", origin_tier="public", relative_path=name,
                file_sha256=hashlib.sha256(data).hexdigest(), reject_crlf=True,
            )
            if unit.unit_id in units:
                raise ValueError(f"Duplicate unit_id {unit.unit_id!r} inside feed layer: {name}")
            units[unit.unit_id] = unit
        vocab = load_vocab_members(lambda name, limit: read(f"vocab/{name}", limit)) if has_vocab else default_vocab_bundle()
    return units, vocab, version


def _extract_tar_compact(
    io_archive: Path,
    dest_root: Path,
    *,
    max_uncompressed_bytes: int,
) -> tuple[set[str], dict[str, str]]:
    files_map: dict[str, str] = {}
    used_compact: dict[str, str] = {}
    present_dirs: set[str] = set()
    total_written = 0
    with tarfile.open(io_archive, "r:*") as tf:
        for member, logical, is_dir in _validated_tar_members(tf, max_uncompressed_bytes):
            if is_dir:
                present_dirs.add(logical.split("/", 1)[0])
                if logical == "vocab" or (logical.startswith("vocab/") and len(logical) <= 64):
                    os.makedirs(to_win_extended_path(dest_root / logical), exist_ok=True)
                continue
            src = tf.extractfile(member)
            if src is None:
                continue
            with src:
                total_written = _stream_compact_file(
                    src,
                    dest_root=dest_root,
                    logical=logical,
                    used_compact=used_compact,
                    files_map=files_map,
                    present_dirs=present_dirs,
                    total_written=total_written,
                    max_uncompressed_bytes=max_uncompressed_bytes,
                    label="TAR",
                )
    return present_dirs, files_map


def extract_corpora_archive_compact(
    archive_path: Path | str,
    dest_dir: Path | str,
    *,
    max_uncompressed_bytes: int = _MAX_CORPUS_UNCOMPRESSED_BYTES,
) -> Path:
    """Extract a ZIP or TAR corpora archive directly into compact hash-bucketed paths (<= 80 chars)."""
    if max_uncompressed_bytes < 0:
        raise ValueError("max_uncompressed_bytes must be >= 0")
    archive = Path(archive_path)
    io_archive = Path(to_win_extended_path(archive))
    if not io_archive.is_file():
        raise FileNotFoundError(archive)

    dest_root = Path(dest_dir)
    os.makedirs(to_win_extended_path(dest_root), exist_ok=True)
    dest_root = Path(strip_extended_path_prefix(dest_root.resolve()))

    if zipfile.is_zipfile(io_archive):
        present_dirs, files_map = _extract_zip_compact(
            io_archive,
            dest_root,
            max_uncompressed_bytes=max_uncompressed_bytes,
        )
        _write_compact_manifest(dest_root, present_dirs=present_dirs, files_map=files_map)
        return dest_root

    if tarfile.is_tarfile(io_archive):
        present_dirs, files_map = _extract_tar_compact(
            io_archive,
            dest_root,
            max_uncompressed_bytes=max_uncompressed_bytes,
        )
        _write_compact_manifest(dest_root, present_dirs=present_dirs, files_map=files_map)
        return dest_root
        return dest_root

    raise PreconditionError(
        "ARCHIVE_UNSUPPORTED",
        f"Unsupported or corrupt archive format: {archive}",
        "Provide a valid ZIP or TAR (.tar/.tar.gz/.tgz/.tar.xz/.tar.bz2) archive.",
    )


def compact_staged_corpus_dir(
    src_dir: Path | str,
    dest_dir: Path | str,
    *,
    git_source: bool = False,
) -> Path:
    """Copy a staged corpus directory (e.g. git clone) into compact hash-bucketed layout under dest_dir."""
    src_root = Path(strip_extended_path_prefix(Path(src_dir).resolve()))
    dest_root = Path(dest_dir)
    os.makedirs(to_win_extended_path(dest_root), exist_ok=True)
    dest_root = Path(strip_extended_path_prefix(dest_root.resolve()))

    files_map: dict[str, str] = {}
    used_compact: dict[str, str] = {}
    present_dirs: set[str] = set()
    ext_src = to_win_extended_path(src_root)

    for dirpath, dirnames, filenames in os.walk(ext_src, followlinks=False):
        cur_plain = Path(strip_extended_path_prefix(dirpath))
        rel_dir_path = cur_plain.relative_to(src_root)
        dirnames[:] = sorted(d for d in dirnames if d != ".git")
        if git_source and rel_dir_path == Path("."):
            dirnames[:] = [d for d in dirnames if d in ("nodes", "vocab", "evidence")]
            filenames = [f for f in filenames if f in ("corpus-manifest.json", "LICENSE")]
        for dname in dirnames:
            dpath_ext = os.path.join(dirpath, dname)
            if os.path.islink(dpath_ext):
                raise ValueError(f"Symlink directory forbidden in staged corpus: {cur_plain / dname}")
            if rel_dir_path == Path("."):
                present_dirs.add(dname)
                if dname == "vocab":
                    os.makedirs(to_win_extended_path(dest_root / "vocab"), exist_ok=True)
        for fname in sorted(filenames):
            fpath_ext = os.path.join(dirpath, fname)
            if os.path.islink(fpath_ext):
                raise ValueError(f"Symlink file forbidden in staged corpus: {cur_plain / fname}")
            logical = (cur_plain / fname).relative_to(src_root).as_posix()
            if logical == COMPACT_FEED_MANIFEST_NAME:
                continue
            if "/" in logical:
                present_dirs.add(logical.split("/", 1)[0])
            compact_rel = _allocate_compact_relpath(logical, used_compact)
            target = dest_root / compact_rel
            os.makedirs(to_win_extended_path(target.parent), exist_ok=True)
            with open(fpath_ext, "rb") as src_fh, open(to_win_extended_path(target), "wb") as dst_fh:
                while chunk := src_fh.read(_COMPACT_CHUNK_BYTES):
                    dst_fh.write(chunk)
            if logical.startswith(("nodes/", "evidence/")) or compact_rel != logical:
                files_map[logical] = compact_rel

    _write_compact_manifest(dest_root, present_dirs=present_dirs, files_map=files_map)
    return dest_root


def _require_direct_layout(layer_root: Path, *, migrating: bool = False) -> None:
    managed_release = (
        layer_root.parent.name == "r"
        and layer_root.parent.parent.name == "feeds"
        and _RELEASE_TAG_RE.fullmatch(layer_root.name) is not None
    )
    if managed_release and not migrating:
        raise IndexIntegrityError(f"Missing compact feed manifest: {layer_root / COMPACT_FEED_MANIFEST_NAME}")
    try:
        os.lstat(to_win_extended_path(layer_root / "n"))
    except FileNotFoundError:
        return
    raise IndexIntegrityError(f"Missing compact feed manifest: {layer_root / COMPACT_FEED_MANIFEST_NAME}")


def load_compact_feed_manifest(
    layer_root: Path, *, migrating: bool = False
) -> tuple[dict[str, str], frozenset[str]] | None:
    """Load `compact-paths.json` from `layer_root` if present, validating safe relative paths."""
    manifest_path = layer_root / COMPACT_FEED_MANIFEST_NAME
    raw = _read_optional_state_object(manifest_path, max_bytes=_MAX_COMPACT_MANIFEST_BYTES)
    if raw is None:
        _require_direct_layout(layer_root, migrating=migrating)
        return None
    if raw.get("schema") != COMPACT_FEED_SCHEMA_VERSION:
        raise IndexIntegrityError(f"Invalid compact feed manifest schema: {manifest_path}")
    raw_files = raw.get("files")
    if not isinstance(raw_files, Mapping):
        raise ValueError(f"{COMPACT_FEED_MANIFEST_NAME} missing 'files' mapping")

    files_map: dict[str, str] = {}
    for logical, compact in raw_files.items():
        if not isinstance(logical, str) or not isinstance(compact, str):
            raise ValueError(f"Invalid entry in {COMPACT_FEED_MANIFEST_NAME}: {logical!r} -> {compact!r}")
        if (
            not logical
            or not compact
            or "\\" in logical
            or "\\" in compact
            or "\x00" in logical
            or "\x00" in compact
            or logical.startswith("/")
            or compact.startswith("/")
            or (len(compact) >= 2 and compact[1] == ":")
            or ".." in compact.split("/")
        ):
            raise ValueError(f"Unsafe path in {COMPACT_FEED_MANIFEST_NAME}: {logical!r} -> {compact!r}")
        files_map[logical] = compact

    raw_dirs = raw.get("dirs")
    dirs_set: set[str] = set()
    if isinstance(raw_dirs, list):
        for item in raw_dirs:
            if isinstance(item, str) and item and "/" not in item and "\\" not in item and item not in (".", ".."):
                dirs_set.add(item)
    return files_map, frozenset(dirs_set)


def scan_nodes_tree(
    layer_root: Path,
    *,
    source_layer: SourceLayer,
    origin_lookup: Callable[[str], OriginTier] | None = None,
) -> dict[str, GradedUnit]:
    """Scan layer_root/nodes/**/*.md (or compact hash-bucketed feeds) safely with strict path/schema guards."""
    compact = load_compact_feed_manifest(layer_root)
    if compact is not None:
        files_map, _ = compact
        n_dir = layer_root / "n"
        ext_n_dir = to_win_extended_path(n_dir)
        if os.path.isdir(ext_n_dir):
            for dirpath, dirnames, filenames in os.walk(ext_n_dir, followlinks=False):
                dirnames.sort()
                for dname in dirnames:
                    if os.path.islink(os.path.join(dirpath, dname)):
                        raise ValueError(f"Symlink directory forbidden inside n/: {Path(dirpath) / dname}")
                for fname in sorted(filenames):
                    if os.path.islink(os.path.join(dirpath, fname)):
                        raise ValueError(f"Symlink unit file forbidden inside n/: {Path(dirpath) / fname}")

        units: dict[str, GradedUnit] = {}
        for logical_rel, compact_rel in sorted(files_map.items()):
            if not (logical_rel.startswith("nodes/") and logical_rel.endswith(".md")):
                continue
            validate_corpus_relpath(logical_rel)
            rel_from_nodes = logical_rel[len("nodes/") :]
            node_path = derive_node_path(rel_from_nodes)
            md_path = layer_root / compact_rel
            if os.path.islink(to_win_extended_path(md_path)):
                raise ValueError(f"Symlink unit file forbidden inside compact feed: {md_path}")
            read_res = safe_read_bounded(
                md_path,
                root=layer_root,
                max_bytes=MAX_UNIT_FILE_BYTES,
                compute_sha256=True,
            )
            if read_res.truncated:
                raise ValueError(
                    f"Unit file exceeds max size ({MAX_UNIT_FILE_BYTES} B): {logical_rel}"
                )
            provisional_origin: OriginTier = "public" if source_layer == "feed" else "local-only"
            unit = parse_unit_bytes(
                read_res.data,
                node_path=node_path,
                source_layer=source_layer,
                origin_tier=provisional_origin,
                relative_path=logical_rel,
                file_sha256=read_res.sha256 or "",
                reject_crlf=True,
            )
            if origin_lookup is not None and source_layer == "local":
                resolved_origin = origin_lookup(unit.unit_id)
                if resolved_origin != unit.origin_tier:
                    unit = parse_unit_bytes(
                        read_res.data,
                        node_path=node_path,
                        source_layer=source_layer,
                        origin_tier=resolved_origin,
                        relative_path=logical_rel,
                        file_sha256=read_res.sha256 or "",
                        reject_crlf=True,
                    )
            if unit.unit_id in units:
                raise ValueError(
                    f"Duplicate unit_id {unit.unit_id!r} inside {source_layer} layer: {logical_rel}"
                )
            units[unit.unit_id] = unit
        return units

    nodes_dir = layer_root / "nodes"
    if not nodes_dir.is_dir():
        return {}

    units = {}
    md_files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(nodes_dir, followlinks=False):
        dirnames.sort()
        for dname in dirnames:
            dpath = Path(dirpath) / dname
            if dpath.is_symlink():
                raise ValueError(f"Symlink directory forbidden inside nodes/: {dpath}")
        for fname in sorted(filenames):
            if not fname.endswith(".md"):
                continue
            fpath = Path(dirpath) / fname
            if fpath.is_symlink():
                raise ValueError(f"Symlink unit file forbidden inside nodes/: {fpath}")
            md_files.append(fpath)

    for md_path in md_files:
        rel_from_layer = md_path.relative_to(layer_root).as_posix()
        validate_corpus_relpath(rel_from_layer)
        rel_from_nodes = md_path.relative_to(nodes_dir).as_posix()
        node_path = derive_node_path(rel_from_nodes)

        read_res = safe_read_bounded(
            md_path,
            root=layer_root,
            max_bytes=MAX_UNIT_FILE_BYTES,
            compute_sha256=True,
        )
        if read_res.truncated:
            raise ValueError(
                f"Unit file exceeds max size ({MAX_UNIT_FILE_BYTES} B): {rel_from_layer}"
            )
        node_origin: OriginTier = "public" if source_layer == "feed" else "local-only"
        unit = parse_unit_bytes(
            read_res.data,
            node_path=node_path,
            source_layer=source_layer,
            origin_tier=node_origin,
            relative_path=rel_from_layer,
            file_sha256=read_res.sha256 or "",
            reject_crlf=True,
        )
        if origin_lookup is not None and source_layer == "local":
            resolved_origin = origin_lookup(unit.unit_id)
            if resolved_origin != unit.origin_tier:
                unit = parse_unit_bytes(
                    read_res.data,
                    node_path=node_path,
                    source_layer=source_layer,
                    origin_tier=resolved_origin,
                    relative_path=rel_from_layer,
                    file_sha256=read_res.sha256 or "",
                    reject_crlf=True,
                )
        if unit.unit_id in units:
            raise ValueError(
                f"Duplicate unit_id {unit.unit_id!r} inside {source_layer} layer: {rel_from_layer}"
            )
        units[unit.unit_id] = unit
    return units


def merge_layer_units(
    feed_units: Mapping[str, GradedUnit],
    local_units: Mapping[str, GradedUnit],
) -> dict[str, GradedUnit]:
    """Merge physically isolated feed and local unit maps without mutating either layer."""
    merged: dict[str, GradedUnit] = {}
    all_ids = sorted(set(feed_units.keys()) | set(local_units.keys()))
    for uid in all_ids:
        feed_u = feed_units.get(uid)
        local_u = local_units.get(uid)
        if feed_u is not None and local_u is None:
            merged[uid] = feed_u
        elif local_u is not None and feed_u is None:
            merged[uid] = local_u
        elif local_u is not None and feed_u is not None:
            if (
                local_u.revision >= feed_u.revision
                or local_u.semantic_digest != feed_u.semantic_digest
            ):
                merged[uid] = local_u
            else:
                merged[uid] = feed_u
    return merged


def _compute_layer_digest(units: Mapping[str, GradedUnit]) -> str:
    if not units:
        return ""
    items = [
        (uid, u.revision, u.node_path, u.file_sha256, u.origin_tier)
        for uid, u in sorted(units.items())
    ]
    return hashlib.sha256(canonical_json(items).encode("utf-8")).hexdigest()


def build_snapshot(
    *,
    kb_root: Path | None = None,
    feeds_root: Path | None = None,
    local_root: Path | None = None,
    vocab_dir: Path | None = None,
    conditional_avoid_pool: Sequence[ConditionalAvoidEntry] = (),
    corpus_version: str | None = None,
    strict_replaced_by: bool = True,
    preloaded_feed_units: Mapping[str, GradedUnit] | None = None,
    preloaded_vocab: VocabBundle | None = None,
) -> FrozenKnowledgeSnapshot:
    """Scan physically isolated feeds/ and local/ trees, validate DAG, and build snapshot."""
    _reject_wsl_drvfs(kb_root, feeds_root, local_root)
    resolved_feeds = feeds_root
    resolved_local = local_root
    feeds_sha = ""
    detected_version = "0.2.0"

    if kb_root is not None:
        if resolved_feeds is None:
            resolved_feeds, feeds_sha, detected_version = resolve_active_feeds_root(kb_root)
        if resolved_local is None:
            cand_local = kb_root / "local"
            if cand_local.is_dir():
                resolved_local = cand_local

    if feeds_root is not None and corpus_version is None:
        detected_version = _read_manifest_corpus_version(feeds_root) or detected_version

    if preloaded_vocab is not None:
        vocab = preloaded_vocab
    else:
        active_vocab_dir = vocab_dir
        if active_vocab_dir is None and resolved_feeds is not None:
            cand_vocab = resolved_feeds / "vocab"
            if cand_vocab.is_dir():
                active_vocab_dir = cand_vocab
        vocab = load_vocab(active_vocab_dir)

    feed_units: dict[str, GradedUnit] = {}
    if preloaded_feed_units is not None:
        feed_units = dict(preloaded_feed_units)
    elif resolved_feeds is not None:
        _require_feed_tree(resolved_feeds, resolved_feeds)
        feed_units = scan_nodes_tree(resolved_feeds, source_layer="feed")

    local_units: dict[str, GradedUnit] = {}
    if resolved_local is not None and resolved_local.is_dir():
        registry = read_local_registry(resolved_local)
        local_units = scan_nodes_tree(
            resolved_local,
            source_layer="local",
            origin_lookup=lambda uid: registry.get(uid, "local-only"),
        )

    merged = merge_layer_units(feed_units, local_units)
    final_feeds_digest = feeds_sha or _compute_layer_digest(feed_units)
    final_local_digest = _compute_layer_digest(local_units)

    return build_frozen_snapshot(
        list(merged.values()),
        vocab=vocab,
        feeds_root=resolved_feeds,
        local_root=resolved_local,
        conditional_avoid_pool=conditional_avoid_pool,
        corpus_version=corpus_version or detected_version,
        feeds_digest=final_feeds_digest,
        local_digest=final_local_digest,
        keep_inline_bodies=False,
        strict_replaced_by=strict_replaced_by,
    )


def _unfreeze_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _unfreeze_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_unfreeze_json(v) for v in value]
    return value


def serialize_snapshot(snapshot: FrozenKnowledgeSnapshot) -> dict[str, Any]:
    """Serialize FrozenKnowledgeSnapshot to mindie-graded-index/3 JSON payload (no bodies)."""
    doc_freq = {term: len(postings) for term, postings in sorted(snapshot.inverted.items())}
    common_by_prefix = {
        prefix: [snapshot.units[idx].unit_id for idx in indices]
        for prefix, indices in sorted(snapshot.common_by_prefix.items())
    }
    avoid_list = [
        {
            "scope_digest": entry.scope_digest,
            "summary": entry.summary,
            "conditions": _unfreeze_json(entry.conditions),
            "reason": entry.reason,
            "recorded_at": entry.recorded_at,
        }
        for entry in snapshot.conditional_avoid_pool
    ]
    units_list = [
        {
            "unit_id": u.unit_id,
            "revision": u.revision,
            "node_path": u.node_path,
            "tier": u.tier,
            "category": u.category,
            "evidence_strength": u.evidence_strength,
            "status": u.status,
            "title": u.title,
            "summary": u.summary,
            "conditions": _unfreeze_json(u.conditions),
            "condition_key": u.condition_key,
            "inherits_from": list(u.inherits_from),
            "closure": list(u.closure),
            "replaced_by": list(u.replaced_by),
            "provenance": _unfreeze_json(u.provenance),
            "semantic_digest": u.semantic_digest,
            "source_layer": u.source_layer,
            "origin_tier": u.origin_tier,
            "relative_path": u.relative_path,
            "file_sha256": u.file_sha256,
            "body_tokens": u.body_tokens,
            "closure_tokens": u.closure_tokens,
            "doc_len": u.doc_len,
            "header_terms": sorted(u.header_terms),
            "path_terms": sorted(u.path_terms),
            "term_freqs": dict(sorted(u.term_freqs.items())),
        }
        for u in snapshot.units
    ]

    return {
        "schema": INDEX_SCHEMA_VERSION,
        "snapshot_digest": snapshot.snapshot_digest,
        "feeds_digest": snapshot.feeds_digest,
        "local_digest": snapshot.local_digest,
        "vocab_digest": snapshot.vocab_digest,
        "corpus_version": snapshot.corpus_version,
        "unit_count": len(snapshot.units),
        "avg_doc_len": round(snapshot.avg_doc_len, 4),
        "doc_freq": doc_freq,
        "common_by_prefix": common_by_prefix,
        "conditional_avoid_pool": avoid_list,
        "units": units_list,
    }


def deserialize_snapshot(
    payload: Mapping[str, Any],
    *,
    feeds_root: Path | None = None,
    local_root: Path | None = None,
    vocab: VocabBundle | None = None,
) -> FrozenKnowledgeSnapshot:
    """Deserialize a mindie-graded-index/3 dict into FrozenKnowledgeSnapshot without re-tokenizing."""
    if payload.get("schema") != INDEX_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported index schema {payload.get('schema')!r}: expected {INDEX_SCHEMA_VERSION!r}"
        )

    active_vocab = vocab
    if active_vocab is None:
        if feeds_root is not None and (feeds_root / "vocab").is_dir():
            active_vocab = load_vocab(feeds_root / "vocab")
        else:
            active_vocab = default_vocab_bundle()

    raw_units = payload.get("units")
    if not isinstance(raw_units, list):
        raise IndexIntegrityError("Snapshot requires a 'units' array")
    unit_count = payload.get("unit_count")
    if type(unit_count) is not int or unit_count != len(raw_units):
        raise IndexIntegrityError("Snapshot 'unit_count' does not match the units array")

    indexed: list[IndexedUnit] = []
    for item in raw_units:
        if not isinstance(item, Mapping):
            raise ValueError("Snapshot unit entry must be a JSON object")
        unit_id = str(item["unit_id"])
        raw_conditions = item.get("conditions")
        if not isinstance(raw_conditions, Mapping):
            raise IndexIntegrityError(f"Snapshot unit {unit_id!r} requires a 'conditions' object")
        conditions = freeze_mapping(raw_conditions)
        cond_key = canonical_json(conditions)
        if item.get("condition_key") != cond_key:
            raise IndexIntegrityError(f"Snapshot unit {unit_id!r} has an invalid condition_key")
        try:
            status = parse_unit_status(item.get("status"))
        except UnitValidationError as exc:
            raise IndexIntegrityError(f"Snapshot unit {unit_id!r}: {exc}") from exc
        inherits_from, closure = item.get("inherits_from"), item.get("closure")
        for field, entries in (("inherits_from", inherits_from), ("closure", closure)):
            if not isinstance(entries, list) or any(not isinstance(entry, str) for entry in entries):
                raise IndexIntegrityError(f"Snapshot unit {unit_id!r} requires a '{field}' array of unit IDs")
        relative_path = item.get("relative_path")
        if not isinstance(relative_path, str):
            raise IndexIntegrityError(f"Snapshot unit {unit_id!r} requires a relative_path string")
        file_sha256 = item.get("file_sha256")
        if not isinstance(file_sha256, str) or _FILE_SHA256_RE.fullmatch(file_sha256) is None:
            raise IndexIntegrityError(f"Snapshot unit {unit_id!r} requires a valid file SHA-256")
        term_freqs_raw = item.get("term_freqs")
        if not isinstance(term_freqs_raw, Mapping) or any(
            not isinstance(term, str) or type(count) is not int or count <= 0
            for term, count in term_freqs_raw.items()
        ):
            raise IndexIntegrityError(f"Snapshot unit {unit_id!r} has invalid term frequencies")
        indexed.append(
            IndexedUnit(
                unit_id=unit_id,
                revision=int(item["revision"]),
                node_path=str(item["node_path"]),
                tier=cast(UnitTier, item["tier"]),
                category=cast(UnitCategory, item["category"]),
                evidence_strength=cast(EvidenceStrength, item["evidence_strength"]),
                status=status,
                title=str(item["title"]),
                summary=str(item["summary"]),
                conditions=conditions,
                condition_key=cond_key,
                inherits_from=tuple(inherits_from),
                closure=tuple(closure),
                replaced_by=tuple(str(x) for x in item.get("replaced_by", ())),
                provenance=freeze_mapping(item.get("provenance", {})),
                semantic_digest=str(item["semantic_digest"]),
                source_layer=cast(SourceLayer, item.get("source_layer", "feed")),
                origin_tier=cast(OriginTier, item.get("origin_tier", "public")),
                relative_path=relative_path,
                file_sha256=file_sha256,
                body_tokens=int(item["body_tokens"]),
                closure_tokens=int(item["closure_tokens"]),
                doc_len=int(item["doc_len"]),
                header_terms=frozenset(str(x) for x in item.get("header_terms", ())),
                path_terms=frozenset(str(x) for x in item.get("path_terms", ())),
                term_freqs=MappingProxyType(dict(term_freqs_raw)),
            )
        )

    raw_avoid = payload.get("conditional_avoid_pool", [])
    avoid_entries: list[ConditionalAvoidEntry] = []
    if isinstance(raw_avoid, list):
        for entry in raw_avoid:
            if not isinstance(entry, Mapping):
                continue
            avoid_entries.append(
                ConditionalAvoidEntry(
                    scope_digest=str(entry["scope_digest"]),
                    summary=str(entry["summary"]),
                    conditions=freeze_mapping(entry.get("conditions", {})),
                    reason=str(entry["reason"]),
                    recorded_at=str(entry["recorded_at"]),
                )
            )

    snapshot = assemble_frozen_snapshot_from_indexed(
        indexed,
        vocab=active_vocab,
        feeds_root=feeds_root,
        local_root=local_root,
        conditional_avoid_pool=avoid_entries,
        corpus_version=(
            payload["corpus_version"].strip()
            if isinstance(payload.get("corpus_version"), str) and payload["corpus_version"].strip()
            else _raise_missing_corpus_version()
        ),
        feeds_digest=str(payload.get("feeds_digest", "")),
        local_digest=str(payload.get("local_digest", "")),
    )
    doc_freq = payload.get("doc_freq")
    if (
        not isinstance(doc_freq, Mapping)
        or any(type(count) is not int for count in doc_freq.values())
        or doc_freq != {term: len(postings) for term, postings in snapshot.inverted.items()}
    ):
        raise IndexIntegrityError("Snapshot 'doc_freq' does not match the postings used to compute IDF")
    if payload.get("vocab_digest") != snapshot.vocab_digest:
        raise IndexIntegrityError(
            "Snapshot vocabulary digest does not match the loaded vocabulary. Rebuild with `mindie kb index`."
        )
    if payload.get("snapshot_digest") != snapshot.snapshot_digest:
        raise IndexIntegrityError("Snapshot SHA-256 digest does not match the reconstructed index")
    return snapshot


def _raise_missing_corpus_version() -> str:
    raise IndexIntegrityError("Snapshot missing valid non-empty 'corpus_version'")


def load_snapshot_from_file(
    path: Path,
    *,
    snapshots_dir: Path,
    feeds_root: Path | None = None,
    local_root: Path | None = None,
    vocab: VocabBundle | None = None,
) -> FrozenKnowledgeSnapshot:
    """Safely load and deserialize a mindie-graded-index/3 snapshot JSON file."""
    read_res = safe_read_bounded(path, root=snapshots_dir, max_bytes=_MAX_SNAPSHOT_BYTES)
    if read_res.truncated:
        raise ValueError(f"Snapshot file exceeds {_MAX_SNAPSHOT_BYTES} bytes: {path}")
    payload = json.loads(read_res.data.decode("utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"Snapshot file must contain a JSON object: {path}")
    return deserialize_snapshot(
        payload,
        feeds_root=feeds_root,
        local_root=local_root,
        vocab=vocab,
    )


def _snapshot_feed_dir(pointer: Mapping[str, Any], pointer_path: Path) -> Path | None:
    if "feed_release_dir" not in pointer:
        raise StateCorruptError(pointer_path, "missing feed_release_dir")
    feed_pin = pointer["feed_release_dir"]
    if feed_pin is None:
        return None
    if not isinstance(feed_pin, str) or not Path(feed_pin).is_absolute():
        raise StateCorruptError(pointer_path, "invalid feed_release_dir")
    return Path(feed_pin)


def _read_previous_snapshot_pointer(
    snapshots_dir: Path, *, migrating_feed_pointer: bool = False
) -> tuple[str, Path | None] | None:
    pointer_path = snapshots_dir / "active-pointer.json"
    pointer = _read_optional_state_object(pointer_path, max_bytes=_MAX_POINTER_BYTES)
    if pointer is None:
        return None
    filename = _snapshot_filename(pointer, pointer_path)
    if migrating_feed_pointer and "feed_release_dir" not in pointer:
        return filename, None
    return filename, _snapshot_feed_dir(pointer, pointer_path)


def _snapshot_filename(pointer: Mapping[str, Any], pointer_path: Path) -> str:
    filename = pointer.get("file")
    if not isinstance(filename, str) or not re.fullmatch(r"index-v3-[0-9a-f]{16}\.json", filename):
        raise StateCorruptError(pointer_path, "invalid snapshot filename")
    return filename


def write_snapshot(
    snapshot: FrozenKnowledgeSnapshot,
    snapshots_dir: Path,
    *,
    max_generations: int = 2,
    migrating_feed_pointer: bool = False,
) -> Path:
    """Atomically write mindie-graded-index/3 snapshot, swap active-pointer.json, and GC old files."""
    _reject_wsl_drvfs(snapshots_dir)
    if max_generations < 1:
        raise ValueError(f"max_generations must be >= 1, got {max_generations}")
    snapshots_dir.mkdir(parents=True, exist_ok=True)
    digest_hex = snapshot.snapshot_digest.removeprefix("sha256:")[:16]
    filename = f"index-v3-{digest_hex}.json"
    target_path = snapshots_dir / filename

    payload = serialize_snapshot(snapshot)
    compact_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    pointer_path = snapshots_dir / "active-pointer.json"
    previous = _read_previous_snapshot_pointer(
        snapshots_dir, migrating_feed_pointer=migrating_feed_pointer
    )
    previous_file = previous[0] if previous is not None else None
    atomic_write_text(target_path, compact_json)

    pointer_payload: dict[str, Any] = {
        "schema": INDEX_SCHEMA_VERSION,
        "snapshot_digest": snapshot.snapshot_digest,
        "file": filename,
        "feed_release_dir": str(snapshot.feeds_root.resolve()) if snapshot.feeds_root else None,
    }
    if previous_file and previous_file != filename:
        pointer_payload["previous_file"] = previous_file
    atomic_write_text(
        pointer_path,
        json.dumps(pointer_payload, ensure_ascii=False, separators=(",", ":")),
    )

    keep_names: set[str] = {filename}
    if previous_file and max_generations >= 2:
        keep_names.add(previous_file)

    candidates: list[tuple[int, Path]] = []
    for entry in snapshots_dir.iterdir():
        if not entry.is_file() or not entry.name.startswith("index-v3-") or not entry.name.endswith(".json"):
            continue
        if entry.name in keep_names:
            continue
        try:
            mtime = entry.stat().st_mtime_ns
        except TimeoutError:
            raise
        except OSError as exc:
            record_degraded("snapshot_gc_stat_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
            continue
        candidates.append((mtime, entry))

    candidates.sort(key=lambda item: item[0], reverse=True)
    extra_slots = max(0, max_generations - len(keep_names))
    for _, stale_path in candidates[extra_slots:]:
        try:
            stale_path.unlink(missing_ok=True)
        except TimeoutError:
            raise
        except OSError as exc:
            record_degraded("snapshot_gc_remove_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
            continue

    return target_path


def read_snapshot_feed_pin(kb_root: Path) -> Path | None:
    """Return the active snapshot's pinned feed for sync retention."""
    previous = _read_previous_snapshot_pointer(kb_root / "snapshots")
    return previous[1] if previous is not None else None


class SnapshotManager:
    """Lock-free single-stat snapshot manager with content-addressed 8 MiB body LRU cache."""

    def __init__(
        self,
        *,
        kb_root: Path | None = None,
        feeds_root: Path | None = None,
        local_root: Path | None = None,
        snapshots_dir: Path | None = None,
        body_cache_max_bytes: int = DEFAULT_BODY_CACHE_MAX_BYTES,
    ) -> None:
        self._kb_root = kb_root
        self._feeds_root = feeds_root
        self._local_root = local_root
        self._snapshots_dir = snapshots_dir
        self._pinned: FrozenKnowledgeSnapshot | None = None
        self._cached: tuple[tuple[Any, ...], FrozenKnowledgeSnapshot] | None = None
        self._body_cache = BoundedBodyCache(max_bytes=body_cache_max_bytes)
        self._compact_map_cache: dict[str, tuple[tuple[int, int, int], dict[str, str]]] = {}

    @classmethod
    def from_snapshot(
        cls,
        snapshot: FrozenKnowledgeSnapshot,
        *,
        body_cache_max_bytes: int = DEFAULT_BODY_CACHE_MAX_BYTES,
    ) -> SnapshotManager:
        """Create a SnapshotManager pinned to an immutable in-memory snapshot."""
        mgr = cls(
            feeds_root=snapshot.feeds_root,
            local_root=snapshot.local_root,
            body_cache_max_bytes=body_cache_max_bytes,
        )
        mgr._pinned = snapshot
        return mgr

    @property
    def body_cache(self) -> BoundedBodyCache:
        return self._body_cache

    def _effective_kb_root(self) -> Path | None:
        if self._kb_root is not None:
            return self._kb_root
        if self._snapshots_dir is None and self._feeds_root is None and self._local_root is None:
            return resolve_kb_root()
        return None

    def _effective_snapshots_dir(self, kb_root: Path | None) -> Path | None:
        if self._snapshots_dir is not None:
            return self._snapshots_dir
        if kb_root is not None:
            return kb_root / "snapshots"
        return None

    def _resolve_local_root(self, kb_root: Path | None) -> Path | None:
        if self._local_root is not None:
            return self._local_root
        if kb_root is not None:
            candidate = kb_root / "local"
            if candidate.is_dir():
                return candidate
        return None

    def current(self, *, read_only: bool = False) -> FrozenKnowledgeSnapshot:
        """Return the active immutable snapshot via single-stat lock-free hot swap."""
        if self._pinned is not None:
            return self._pinned

        kb_root = self._effective_kb_root()
        snapshots_dir = self._effective_snapshots_dir(kb_root)
        explicit_feeds = self._feeds_root if self._feeds_root is not None else _env_feeds_root()
        _reject_wsl_drvfs(kb_root, snapshots_dir, explicit_feeds, self._local_root)

        if snapshots_dir is not None and explicit_feeds is None:
            pointer_path = snapshots_dir / "active-pointer.json"
            state_root = kb_root if self._snapshots_dir is None else snapshots_dir
            st = _stat_optional_state_path(pointer_path, state_root=state_root)

            if st is not None:
                if not stat.S_ISREG(st.st_mode):
                    raise StateCorruptError(pointer_path, "expected a regular file")
                sig: tuple[Any, ...] = (st.st_ino, st.st_mtime_ns, st.st_size)
                cached = self._cached
                if cached is not None and cached[0] == sig:
                    return cached[1]

                ptr_data = _read_state_object(pointer_path, max_bytes=_MAX_POINTER_BYTES)
                feeds_root = _snapshot_feed_dir(ptr_data, pointer_path)
                if feeds_root is not None:
                    if kb_root is not None and feeds_root.is_relative_to((kb_root / "feeds" / "releases").resolve()):
                        raise StateCorruptError(
                            pointer_path, "legacy feed pin; run `mindie kb index --migrate-feed-pointer`"
                        )
                    _require_feed_directory(feeds_root, pointer_path)
                local_root = self._resolve_local_root(kb_root)
                snap_file = snapshots_dir / _snapshot_filename(ptr_data, pointer_path)
                new_snap = load_snapshot_from_file(
                    snap_file,
                    snapshots_dir=snapshots_dir,
                    feeds_root=feeds_root,
                    local_root=local_root,
                )
                if ptr_data.get("snapshot_digest") != new_snap.snapshot_digest:
                    raise StateCorruptError(pointer_path, "snapshot SHA-256 digest does not match the pinned index")
                self._cached = (sig, new_snap)
                return new_snap

        # Build an in-memory snapshot for an absent pointer or an explicit feed override.
        feeds_root = explicit_feeds
        corpus_version = None
        if self._feeds_root is None and explicit_feeds is not None:
            corpus_version = _validate_feed_root(explicit_feeds, explicit_feeds)
        if feeds_root is None and kb_root is not None:
            feeds_root, _, corpus_version = resolve_active_feeds_root(kb_root, read_only=read_only)
        local_root = self._resolve_local_root(kb_root)
        fallback_sig: tuple[Any, ...] = (-1, str(feeds_root or ""), str(local_root or ""))
        cached = self._cached
        if cached is not None and cached[0] == fallback_sig:
            return cached[1]

        if read_only and feeds_root is not None and feeds_root.is_file():
            units, vocab, version = read_bundled_feed(feeds_root)
            new_snap = build_snapshot(
                local_root=local_root, corpus_version=version,
                preloaded_feed_units=units, preloaded_vocab=vocab,
            )
        elif feeds_root is not None or (
            local_root is not None and local_root.is_dir()
        ):
            new_snap = build_snapshot(
                feeds_root=feeds_root,
                local_root=local_root,
                corpus_version=corpus_version,
            )
        else:
            new_snap = assemble_frozen_snapshot_from_indexed(
                (),
                vocab=default_vocab_bundle(),
                feeds_root=feeds_root,
                local_root=local_root,
            )
        self._cached = (fallback_sig, new_snap)
        return new_snap

    def _resolve_unit_path(self, layer_root: Path, logical_relpath: str) -> Path:
        manifest_path = layer_root / COMPACT_FEED_MANIFEST_NAME
        cache_key = str(layer_root)
        cached = self._compact_map_cache.get(cache_key)
        try:
            st = os.lstat(to_win_extended_path(manifest_path))
        except FileNotFoundError:
            if cached is not None:
                raise IndexIntegrityError(f"Missing compact feed manifest: {manifest_path}") from None
            _require_direct_layout(layer_root)
            return layer_root / logical_relpath
        sig = (st.st_ino, st.st_mtime_ns, st.st_size)
        if cached is not None and cached[0] == sig:
            files_map = cached[1]
        else:
            loaded = load_compact_feed_manifest(layer_root)
            if loaded is None:
                raise IndexIntegrityError(f"Missing compact feed manifest: {manifest_path}")
            files_map = loaded[0]
            self._compact_map_cache[cache_key] = (sig, files_map)
        if logical_relpath not in files_map:
            raise IndexIntegrityError(f"{manifest_path} has no registered path for {logical_relpath!r}")
        return layer_root / files_map[logical_relpath]

    def read_unit_body(self, snapshot: FrozenKnowledgeSnapshot, unit: IndexedUnit) -> str:
        """Read and verify a unit Markdown body via core.io.safe_read_bounded + 8 MiB LRU cache."""
        if unit.file_sha256:
            cached_body = self._body_cache.get(unit.file_sha256)
            if cached_body is not None:
                return cached_body

        inline = snapshot.inline_bodies.get(unit.unit_id)
        if inline is not None:
            if unit.file_sha256:
                self._body_cache.put(unit.file_sha256, inline)
            return inline

        layer_root = snapshot.local_root if unit.source_layer == "local" else snapshot.feeds_root
        if layer_root is None:
            raise FileNotFoundError(
                f"Cannot read body for {unit.unit_id!r}: {unit.source_layer} root is unavailable"
            )

        abs_path = self._resolve_unit_path(layer_root, unit.relative_path)
        if not unit.file_sha256:
            raise IndexIntegrityError(f"Missing file SHA-256 for disk-backed unit {unit.unit_id!r}")
        try:
            read_res = safe_read_bounded(
                abs_path,
                root=layer_root,
                max_bytes=MAX_UNIT_FILE_BYTES,
                compute_sha256=True,
            )
        except FileNotFoundError as exc:
            raise IndexIntegrityError(f"Missing indexed unit {unit.unit_id!r} at {abs_path}") from exc
        if read_res.truncated:
            raise ValueError(
                f"Unit file exceeds max size ({MAX_UNIT_FILE_BYTES} B): {unit.relative_path}"
            )
        if read_res.sha256 != unit.file_sha256:
            raise IndexIntegrityError(
                f"Unit SHA-256 mismatch for {unit.unit_id!r}: "
                f"expected {unit.file_sha256}, got {read_res.sha256}"
            )

        text = read_res.data.decode("utf-8")
        _, raw_body = split_frontmatter(text)
        normalized_body = raw_body.strip() + "\n"
        self._body_cache.put(unit.file_sha256, normalized_body)
        return normalized_body
