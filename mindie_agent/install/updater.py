# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Atomic n->n+1->n+2 runtime slot updater, <1s candidate probe, .inuse GC, and 24h check cache.

[Role] Manages immutable isolated `.venv` runtime generations under `$MINDIE_DATA_HOME/runtime/`,
validates candidates with a <1s probe before atomic CAS switching `pointers.json`, enforces
<=2 generations via `core.locks` `.inuse` leases + `.trash/` retirement, and tracks 24h async
update checks with 1h->2h->4h->6h backoff.
[Invariants]
- Never overwrites an active generation slot in place and never unlinks `update.lock`,
  `pointers.lock`, or `.inuse`.
- Rejects WSL2 DrvFS targets upfront (`DrvFSUnsupportedError`, exit 10).
- Never mutates `$MINDIE_CONFIG_HOME/privacy.json` or `machines.json`.
- All subprocess calls go exclusively through `mindie_agent.core.process.run_owned()`.
- Always handles `except TimeoutError: raise` before `except OSError:`.
[Timeouts & Locks] `update.lock` singleflight non-blocking (contention -> LOCK_DEFERRED / exit 11);
`pointers.lock` short CAS critical section; candidate probe default budget (0.3s + 3.0s cold-cache safe).
[Side-Effect Policy] Zero side effects on import; read helpers are strictly read-only.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

try:
    import pwd
except ImportError:  # pragma: no cover
    pwd = None  # type: ignore[assignment]

from mindie_agent import __version__ as _LOADED_VERSION
from mindie_agent.contracts.digest import lookup_sha256sum, parse_sha256sums
from mindie_agent.core.io import (
    atomic_write_text,
    retire_to_trash,
    safe_extract_archive,
    safe_read_bounded,
    sha256_file,
    sweep_trash,
)
from mindie_agent.core.locks import (
    FileLock,
    try_acquire_generation_retirement_lease,
    try_singleflight_lock,
)
from mindie_agent.core.observability import record_degraded
from mindie_agent.core.outcome import (
    Deadline,
    DrvFSUnsupportedError,
    EffectState,
    ExitCode,
    LockContentionError,
    MindieCoreError,
    OutcomeState,
    PreconditionError,
    StateCorruptError,
)
from mindie_agent.core.platform import (
    PlatformKind,
    current_platform,
    is_pe_binary,
    is_wsl_drvfs,
    resolve_cache_home,
    resolve_data_home,
    resolve_effective_cache_home,
    to_win_extended_path,
    which_native,
)
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.core.runtime import (
    is_monotonic_upgrade,
    platform_abi_key,
    runtime_version_info,
)
from mindie_agent.install.api import ALL_HOST_IDS, HostId, HostInstallReceipt
from mindie_agent.install.channel import (
    DEFAULT_CHANNEL_URL,
    MAX_DOWNLOAD_BYTES,
    ChannelError,
    ReleaseChannel,
    discover_offline_bundle,
    discover_sibling_corpora,
    download_channel_corpora,
    download_channel_wheelhouse,
    fetch_release_channel,
    normalize_channel_url,
    read_cached_channel_entry,
    resolve_channel_url,
    validate_channel_url,
    write_cached_channel,
)
from mindie_agent.install.shim import (
    expose_posix_user_bin_symlinks,
    resolve_signed_python,
    write_shim_and_wrapper,
)

__all__ = (
    "CHANNEL_CACHE_TTL_S",
    "POINTERS_SCHEMA",
    "UPDATE_CHECK_INTERVAL_S",
    "UPDATE_STATE_SCHEMA",
    "GcReport",
    "HostRefreshResult",
    "ProbeResult",
    "RollbackResult",
    "RuntimePointers",
    "SlotInterpreterProbeResult",
    "UpdateApplyResult",
    "UpdateCheckResult",
    "UpdateState",
    "apply_install_hosts_in_slot",
    "apply_update",
    "backoff_seconds",
    "build_candidate_slot",
    "cas_switch_pointers",
    "check_for_update",
    "detect_wheelhouse_version",
    "gc_retired_slots",
    "ingest_corpora_archive",
    "probe_candidate_slot",
    "probe_slot_interpreter",
    "read_pointers",
    "read_update_state",
    "resolve_wheelhouse_dir",
    "rollback_pointers",
    "should_check_for_update",
    "slot_python_path",
    "trigger_async_update_check",
    "write_update_state",
)

POINTERS_SCHEMA: Literal["mindie-runtime-pointers/1"] = "mindie-runtime-pointers/1"
UPDATE_STATE_SCHEMA: Literal["mindie-update-state/1"] = "mindie-update-state/1"
CHANNEL_CACHE_TTL_S: float = 6.0 * 3600.0
UPDATE_CHECK_INTERVAL_S: float = 24.0 * 3600.0
_MAX_BACKOFF_HOURS: int = 6
_UNSET: Any = object()
_WHEEL_VER_RE = re.compile(r"^mindie[_-]agent-([^-]+)-.+\.whl$", re.IGNORECASE)
_PROBE_A_PREFIX: bytes = b"__MINDIE_PROBE_A_VER__="
_PROBE_A_SUFFIX: bytes = b"__END__"
_PROBE_A_CODE: str = (
    "import importlib.util,sys,mindie_agent;"
    "_ver=getattr(mindie_agent,'__version__','');"
    "assert isinstance(_ver,str) and _ver.strip() and '\\n' not in _ver and '\\r' not in _ver,'invalid_version';"
    "_exp=sys.argv[1];"
    "assert (not _exp) or _ver==_exp,f'version_mismatch:{_ver!r}!={_exp!r}';"
    "assert 'torch' not in sys.modules and 'torch_npu' not in sys.modules,'torch_imported';"
    "assert sys.argv[2]!='1' or importlib.util.find_spec('mindie_agent.__main__') is not None,'missing_main_module';"
    "sys.stdout.write('__MINDIE_PROBE_A_VER__='+_ver+'__END__')"
)
_PROBE_MCP_STDIN: bytes = (
    b'{"jsonrpc":"2.0","id":1,"method":"initialize",'
    b'"params":{"protocolVersion":"2024-11-05","capabilities":{},'
    b'"clientInfo":{"name":"mindie-probe","version":"1"}}}\n'
    b'{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}\n'
)
_REQUIRED_PROBE_TOOLS: frozenset[str] = frozenset({"kb_query", "kb_explain"})
_FEEDS_POINTER_SCHEMA: Literal["mindie-kb-feeds-pointer/1"] = "mindie-kb-feeds-pointer/1"
_AIRGAP_CLEAR_PIP_ENV: tuple[str, ...] = (
    "PIP_BREAK_SYSTEM_PACKAGES",
    "PIP_CONFIG_FILE",
    "PIP_CONSTRAINT",
    "PIP_EXTRA_INDEX_URL",
    "PIP_FIND_LINKS",
    "PIP_INDEX_URL",
    "PIP_PREFIX",
    "PIP_REQUIREMENT",
    "PIP_ROOT",
    "PIP_TARGET",
    "PIP_USER",
)


@dataclass(frozen=True, slots=True)
class RuntimePointers:
    """Atomic two-slot (`current`, `previous`) generation pointer record."""

    current: str | None
    previous: str | None
    channel_revision: int
    updated_at: str
    schema: Literal["mindie-runtime-pointers/1"] = POINTERS_SCHEMA


@dataclass(frozen=True, slots=True)
class SlotInterpreterProbeResult:
    """Outcome of probing a slot's isolated Python interpreter, `.ready` marker, and `mindie_agent` import."""

    ok: bool
    slot_dir: Path
    python_path: Path
    detected_version: str | None
    elapsed_ms: float
    error_code: str | None = None
    details: str = ""


@dataclass(frozen=True, slots=True)
class ProbeResult:
    """Outcome of the <1s pre-switch candidate slot probe (Probe A + Probe B)."""

    ok: bool
    slot_dir: Path
    expected_version: str
    probe_a_ok: bool
    probe_b_ok: bool
    elapsed_ms: float
    error_code: str | None = None
    details: str = ""


@dataclass(frozen=True, slots=True)
class GcReport:
    """Summary of <=2 generation GC + `.trash/` sweep."""

    kept: tuple[str, ...]
    retired: tuple[str, ...]
    skipped_in_use: tuple[str, ...]
    swept_trash_count: int


@dataclass(frozen=True, slots=True)
class UpdateState:
    """`cache/update-state.json` schema (`mindie-update-state/1`)."""

    last_check_epoch: float
    channel_cached_at_epoch: float
    consecutive_failures: int
    next_retry_after_epoch: float
    available_version: str | None
    available_revision: int | None
    last_error: str | None
    schema: Literal["mindie-update-state/1"] = UPDATE_STATE_SCHEMA
    channel_url: str | None = None
    last_successful_check_epoch: float | None = None

    @property
    def status(self) -> Literal["check_failed", "up_to_date", "update_available"]:
        if self.consecutive_failures:
            return "check_failed"
        return "update_available" if self.available_version is not None else "up_to_date"

    @property
    def last_successful_check(self) -> float | None:
        if not self.consecutive_failures:
            return self.last_check_epoch
        return self.last_successful_check_epoch


@dataclass(frozen=True, slots=True)
class UpdateCheckResult:
    """Result of checking for a monotonically newer release channel."""

    ok: bool
    update_available: bool
    current_version: str
    current_revision: int
    available_version: str | None
    available_revision: int | None
    from_cache: bool
    state: UpdateState | None
    error: str | None = None
    reportable: bool = False


@dataclass(frozen=True, slots=True)
class HostRefreshResult:
    """Readback receipts for a host refresh and any failure to load its registry."""

    receipts: tuple[HostInstallReceipt, ...] = ()
    registry_error: str | None = None

    @property
    def ok(self) -> bool:
        return self.registry_error is None and all(
            receipt.outcome is OutcomeState.SUCCEEDED and receipt.verified and not receipt.receipt_unconfirmed
            for receipt in self.receipts
        )

    @property
    def issues(self) -> tuple[str, ...]:
        if self.registry_error is not None:
            return (self.registry_error,)
        return tuple(
            f"{receipt.host_id}: {receipt.receipt_warning or receipt.message}"
            for receipt in self.receipts
            if receipt.outcome is not OutcomeState.SUCCEEDED or not receipt.verified or receipt.receipt_unconfirmed
        )


class UpdateLockDeferred(LockContentionError):
    """Another process owns the update lock, so no update was attempted."""

    outcome: Literal["deferred"] = "deferred"


@dataclass(frozen=True, slots=True)
class UpdateApplyResult:
    """Result of building, probing, atomically switching, and GCing a runtime generation."""

    outcome: OutcomeState
    slot_id: str | None
    previous_slot_id: str | None
    version: str | None
    channel_revision: int
    probe: ProbeResult | None
    gc: GcReport | None
    pointers: RuntimePointers | None
    exit_code: ExitCode = ExitCode.OK
    error_code: str | None = None
    message: str = ""
    reportable: bool = False
    runtime_switch: EffectState = EffectState.NOT_APPLIED
    host_refresh: HostRefreshResult | None = None


@dataclass(frozen=True, slots=True)
class RollbackResult:
    """Result of explicitly rolling `current` back to `previous`."""

    outcome: OutcomeState
    current_slot_id: str | None
    previous_slot_id: str | None
    pointers: RuntimePointers | None
    exit_code: ExitCode = ExitCode.OK
    error_code: str | None = None
    message: str = ""


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _runtime_paths(data_home: Path) -> tuple[Path, Path, Path, Path, Path, Path]:
    rt = data_home / "runtime"
    return (
        rt,
        rt / "runtimes",
        rt / ".trash",
        rt / "pointers.json",
        rt / "pointers.lock",
        rt / "update.lock",
    )


def slot_python_path(
    slot_dir: Path | str,
    *,
    platform_kind: PlatformKind | None = None,
) -> Path:
    """Return the isolated `.venv` Python path for `slot_dir`."""
    plat = current_platform() if platform_kind is None else platform_kind
    rel = Path(".venv") / ("Scripts" if plat is PlatformKind.WIN32 else "bin") / (
        "python.exe" if plat is PlatformKind.WIN32 else "python"
    )
    return Path(slot_dir) / rel


def _is_safe_slot_id(slot: object) -> bool:
    if not isinstance(slot, str) or not slot.strip():
        return False
    return not any(char in slot for char in "/\\:\x00") and slot not in (".", "..")


def _parse_pointers_obj(raw: object) -> RuntimePointers | None:
    if not isinstance(raw, dict) or raw.get("schema") != POINTERS_SCHEMA:
        return None
    current = raw.get("current")
    previous = raw.get("previous")
    rev = raw.get("channel_revision")
    updated_at = raw.get("updated_at")
    if not _is_safe_slot_id(current) or "previous" not in raw:
        return None
    if previous is not None and not _is_safe_slot_id(previous):
        return None
    if isinstance(rev, bool) or not isinstance(rev, int) or rev < 0:
        return None
    if not isinstance(updated_at, str) or not updated_at.strip():
        return None
    return RuntimePointers(
        current=current,
        previous=previous,
        channel_revision=rev,
        updated_at=updated_at,
    )


def read_pointers(
    data_home: Path | None = None,
    *,
    strict: Literal[True] = True,
) -> RuntimePointers | None:
    """Read canonical runtime pointers. Only a missing file represents uninitialized state."""
    base = resolve_data_home() if data_home is None else Path(data_home)
    pointers_path = base / "runtime" / "pointers.json"
    try:
        try:
            raw = json.loads(pointers_path.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            if pointers_path.is_symlink():
                raise
            return None
        record = _parse_pointers_obj(raw)
        if record is None:
            raise ValueError(f"expected all fields of {POINTERS_SCHEMA}")
        return record
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        raise PreconditionError(
            "CONFIG_CORRUPT",
            f"Invalid runtime pointers at {pointers_path}: {exc}",
            "Restore valid runtime pointers before updating or collecting slots.",
        ) from exc


def _require_empty_slot_inventory(runtimes_dir: Path, *, candidate: str | None = None) -> None:
    try:
        has_slots = any(path.name != candidate for path in runtimes_dir.iterdir())
    except FileNotFoundError:
        has_slots = False
    if has_slots:
        raise PreconditionError(
            "CONFIG_CORRUPT", "Runtime slots exist without pointers; their protection is unknown.",
            "Restore runtime pointers before switching or collecting slots.",
        )


def cas_switch_pointers(
    *,
    data_home: Path | None = None,
    new_current: str,
    channel_revision: int,
    expected_current: str | None = _UNSET,
    deadline: Deadline | None = None,
) -> RuntimePointers:
    """Atomically CAS-switch `runtime/pointers.json` (`current -> previous`, `new_current -> current`)."""
    if not _is_safe_slot_id(new_current):
        raise PreconditionError(
            "INVALID_SLOT_ID",
            f"Unsafe runtime slot id: {new_current!r}",
            "Slot identifiers must be single path segments without slashes or dots.",
        )
    if type(channel_revision) is not int or channel_revision < 0:
        raise ValueError(f"channel_revision must be int >= 0, got {channel_revision!r}")

    base = resolve_data_home() if data_home is None else Path(data_home)
    if is_wsl_drvfs(base):
        raise DrvFSUnsupportedError(base, "drvfs")
    _, runtimes_dir, _, pointers_path, pointers_lock_path, _ = _runtime_paths(base)

    with FileLock(pointers_lock_path, deadline=deadline):
        prior = read_pointers(base)
        if prior is None:
            _require_empty_slot_inventory(runtimes_dir, candidate=new_current)
        actual_current = prior.current if prior is not None else None
        actual_previous = prior.previous if prior is not None else None
        if expected_current is not _UNSET and actual_current != expected_current:
            raise PreconditionError(
                "POINTER_CAS_MISMATCH",
                f"Expected active pointer {expected_current!r}, found {actual_current!r}",
                "Retry the update operation after inspecting active runtime pointers.",
            )
        next_previous = (
            actual_current
            if (actual_current is not None and actual_current != new_current)
            else actual_previous
        )
        updated = RuntimePointers(
            current=new_current,
            previous=next_previous,
            channel_revision=channel_revision,
            updated_at=_utc_now_iso(),
        )
        atomic_write_text(pointers_path, json.dumps(asdict(updated), indent=2) + "\n")
        return updated


def resolve_wheelhouse_dir(source: Path | str, temp_root: Path) -> Path:
    """Return a directory containing `*.whl` files, safely extracting an archive when needed."""
    src = Path(source)
    if not src.exists():
        raise PreconditionError(
            "WHEELHOUSE_MISSING",
            f"Wheelhouse path does not exist: {src}",
            "Provide an existing wheelhouse directory or .tar.gz/.zip archive.",
        )
    if src.is_dir():
        if list(src.glob("*.whl")):
            return src
        subdirs = [p for p in src.iterdir() if p.is_dir() and list(p.glob("*.whl"))]
        if len(subdirs) == 1:
            return subdirs[0]
        raise PreconditionError(
            "WHEELHOUSE_EMPTY",
            f"No .whl files found in wheelhouse directory: {src}",
            "Ensure the wheelhouse contains mindie-agent-*.whl and its dependencies.",
        )

    extract_dir = temp_root / "wheelhouse"
    safe_extract_archive(src, extract_dir, max_uncompressed_bytes=MAX_DOWNLOAD_BYTES * 2)
    if list(extract_dir.glob("*.whl")):
        return extract_dir
    for child in sorted(extract_dir.iterdir()):
        if child.is_dir() and list(child.glob("*.whl")):
            return child
    raise PreconditionError(
        "WHEELHOUSE_EMPTY",
        f"Extracted archive contains no .whl files: {src}",
        "Ensure the wheelhouse archive bundles mindie-agent-*.whl.",
    )


def detect_wheelhouse_version(wheelhouse_dir: Path | str) -> str:
    """Inspect `mindie_agent-*.whl` filenames in `wheelhouse_dir` and return the highest PEP 440 version."""
    from packaging.version import InvalidVersion, Version

    base = Path(wheelhouse_dir)
    versions: list[tuple[Version, str]] = []
    for whl in sorted(base.glob("*.whl")):
        match = _WHEEL_VER_RE.match(whl.name)
        if match is None:
            continue
        raw_ver = match.group(1)
        try:
            versions.append((Version(raw_ver), raw_ver))
        except InvalidVersion:
            continue
    if not versions:
        raise PreconditionError(
            "WHEELHOUSE_INVALID",
            f"No mindie-agent wheel found in {base}",
            "Build or download a wheelhouse containing mindie_agent-<version>-*.whl.",
        )
    versions.sort(key=lambda item: item[0])
    return versions[-1][1]


def _make_slot_id(version: str, salt: str, wheel_set: _WheelSet) -> str:
    digest = hashlib.sha256(f"{version}|{salt}|{os.getpid()}|{time.time_ns()}".encode()).hexdigest()[:8]
    return f"{wheel_set.platform}-{wheel_set.python_abi}-{version}-{digest}"


@contextlib.contextmanager
def _win_safe_tempdir(prefix: str) -> Iterator[Path]:
    tmp = Path(tempfile.mkdtemp(prefix=prefix))
    try:
        yield tmp
    finally:
        ext = to_win_extended_path(tmp)
        if os.path.exists(ext):
            shutil.rmtree(ext, ignore_errors=True)


def _read_corpora_manifest_version(rel_dir: Path) -> str:
    manifest_path = rel_dir / "corpus-manifest.json"
    from packaging.version import Version

    from mindie_agent.knowledge.api import CORPUS_SCHEMA_VERSION

    try:
        source = safe_read_bounded(manifest_path, root=rel_dir, max_bytes=16_384)
        if source.truncated:
            raise ValueError("corpus-manifest.json exceeds 16 KiB")
        raw = json.loads(source.data.decode("utf-8-sig"))
        if not isinstance(raw, dict) or raw.get("schema") != CORPUS_SCHEMA_VERSION:
            raise ValueError(f"expected {CORPUS_SCHEMA_VERSION} metadata")
        version = raw.get("corpus_version")
        if not isinstance(version, str) or not version.strip():
            raise ValueError("missing corpus_version")
        Version(version)
        return version.strip()
    except TimeoutError:
        raise
    except (OSError, ValueError, PreconditionError) as exc:
        raise PreconditionError(
            "CORPORA_MANIFEST_INVALID",
            f"Invalid corpus identity at {manifest_path}: {exc}",
            "Use a corpus archive with a valid corpus-manifest.json.",
        ) from exc


def _warm_kb_snapshot(kb_root: Path, feeds_root: Path, *, corpus_version: str) -> None:
    has_units = (
        os.path.isdir(to_win_extended_path(feeds_root / "nodes"))
        or os.path.isfile(to_win_extended_path(feeds_root / "compact-paths.json"))
        or os.path.isdir(to_win_extended_path(feeds_root / "n"))
    )
    if not has_units:
        return
    try:
        from mindie_agent.knowledge.snapshot import build_snapshot, write_snapshot

        snap = build_snapshot(
            kb_root=kb_root,
            feeds_root=feeds_root,
            corpus_version=corpus_version,
        )
        if snap.units:
            write_snapshot(snap, kb_root / "snapshots")
    except TimeoutError:
        raise
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        record_degraded("KB_SNAPSHOT_WARM_FAILED", f"{type(exc).__name__}: {exc}")


@dataclass(frozen=True, slots=True)
class _StagedCorpora:
    """Verified, extracted candidate corpora waiting for runtime activation before publication."""

    data_home: Path
    kb_root: Path
    feeds_root: Path
    rel_dir: Path
    staging_dir: Path
    release_sha: str
    short_tag: str
    corpus_version: str


def _stage_corpora_archive(
    archive_path: Path | str,
    *,
    data_home: Path | None = None,
    expected_sha256: str | None = None,
) -> _StagedCorpora:
    """Verify SHA-256 and extract candidate corpora without publishing active-pointer.json or snapshot."""
    base = resolve_data_home() if data_home is None else Path(data_home)
    if is_wsl_drvfs(base):
        raise DrvFSUnsupportedError(base, "drvfs")
    src = Path(archive_path)
    if not src.is_file():
        raise PreconditionError(
            "CORPORA_MISSING",
            f"Corpora archive not found: {src}",
            "Provide a valid mindie-corpora-<ver>.tar.gz or pass --skip-corpora.",
        )
    actual_sha = sha256_file(src)
    if expected_sha256 is not None and actual_sha != expected_sha256.strip().lower():
        raise PreconditionError(
            "CHECKSUM_MISMATCH",
            f"Corpora SHA-256 mismatch for {src.name}: expected {expected_sha256}, got {actual_sha}",
            "Re-download corpora archive and verify SHA256SUMS.",
        )

    kb_root = base / "kb"
    feeds_root = kb_root / "feeds"
    short_tag = actual_sha[:16]
    rel_dir = feeds_root / "r" / short_tag
    from mindie_agent.knowledge.snapshot import extract_corpora_archive_compact

    release_parent = to_win_extended_path(rel_dir.parent)
    os.makedirs(release_parent, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".s-", dir=release_parent))
    try:
        extract_corpora_archive_compact(src, staging, max_uncompressed_bytes=MAX_DOWNLOAD_BYTES)
        corpus_version = _read_corpora_manifest_version(staging)
        if rel_dir.exists() and _read_corpora_manifest_version(rel_dir) != corpus_version:
            raise PreconditionError(
                "CORPORA_MANIFEST_INVALID",
                f"Cached corpus identity at {rel_dir} disagrees with the archive.",
                "Restore or remove the damaged cached corpus release before retrying.",
            )
    except BaseException:
        shutil.rmtree(to_win_extended_path(staging))
        raise
    return _StagedCorpora(
        data_home=base,
        kb_root=kb_root,
        feeds_root=feeds_root,
        rel_dir=rel_dir,
        staging_dir=staging,
        release_sha=actual_sha,
        short_tag=short_tag,
        corpus_version=corpus_version,
    )


def _discard_staged_corpora(staged: _StagedCorpora | None) -> None:
    """Retire any unactivated candidate corpus staging directory to `.trash/`."""
    if staged is None:
        return
    if os.path.exists(to_win_extended_path(staged.staging_dir)):
        trash_dir = staged.data_home / "runtime" / ".trash"
        try:
            retire_to_trash(staged.staging_dir, trash_dir)
            sweep_trash(trash_dir)
        except TimeoutError:
            raise
        except OSError:
            shutil.rmtree(to_win_extended_path(staged.staging_dir), ignore_errors=True)


def _publish_staged_corpora(staged: _StagedCorpora) -> Path:
    """Promote staged corpus into `kb/feeds/r/<sha16>`, atomically switch active-pointer.json, and warm snapshot."""
    try:
        if os.path.isdir(to_win_extended_path(staged.rel_dir)):
            if _read_corpora_manifest_version(staged.rel_dir) != staged.corpus_version:
                raise PreconditionError(
                    "CORPORA_MANIFEST_INVALID",
                    f"Cached corpus identity at {staged.rel_dir} disagrees with the archive.",
                    "Restore or remove the damaged cached corpus release before retrying.",
                )
            _discard_staged_corpora(staged)
        else:
            os.replace(to_win_extended_path(staged.staging_dir), to_win_extended_path(staged.rel_dir))
    except BaseException:
        _discard_staged_corpora(staged)
        raise
    atomic_write_text(
        staged.feeds_root / "active-pointer.json",
        json.dumps(
            {
                "schema_version": _FEEDS_POINTER_SCHEMA,
                "release_sha": staged.release_sha,
                "release_dir": staged.short_tag,
                "corpus_version": staged.corpus_version,
                "updated_at": _utc_now_iso(),
            },
            indent=2,
        )
        + "\n",
    )
    _warm_kb_snapshot(staged.kb_root, staged.rel_dir, corpus_version=staged.corpus_version)
    return staged.rel_dir


def ingest_corpora_archive(
    archive_path: Path | str,
    *,
    data_home: Path | None = None,
    expected_sha256: str | None = None,
) -> Path:
    """Verify, extract corpora into `<data_home>/kb/feeds/r/<sha16>`, write active-pointer.json, and warm snapshot."""
    staged = _stage_corpora_archive(
        archive_path,
        data_home=data_home,
        expected_sha256=expected_sha256,
    )
    return _publish_staged_corpora(staged)


@dataclass(frozen=True, slots=True)
class _WheelSet:
    platform: str
    python_abi: str
    wheel_set_sha256: str


def _verify_wheel_checksum(path: Path, digest: str, expected: str | None) -> None:
    if digest != expected:
        raise PreconditionError(
            "WHEELHOUSE_CHECKSUM_MISMATCH",
            f"SHA256SUMS does not match {path.name}: expected {expected}, got {digest}.",
            "Use an intact wheelhouse with matching checksums.",
        )


def _wheel_set(
    wheelhouse: Path, source: Path | str | None, python: Path, deadline: Deadline,
    platform_kind: PlatformKind | None, checksums: dict[str, str] | None = None,
) -> _WheelSet:
    sums_path = wheelhouse / "SHA256SUMS"
    if not sums_path.is_file() and source is not None and Path(source).is_file():
        sums_path = Path(source).parent / "SHA256SUMS"
    if sums_path.is_file():
        try:
            checksums = parse_sha256sums(sums_path.read_text(encoding="utf-8-sig"))
        except (UnicodeError, ValueError) as exc:
            raise PreconditionError(
                "WHEELHOUSE_CHECKSUM_INVALID", f"Invalid {sums_path}: {exc}", "Use the release checksum manifest.",
            ) from exc

    pairs = [(wheel.name, sha256_file(wheel)) for wheel in sorted(wheelhouse.glob("*.whl"))]
    if checksums is not None:
        archive = Path(source) if source is not None and Path(source).is_file() else None
        archive_sum = lookup_sha256sum(checksums, archive.name) if archive is not None else None
        if archive is not None and archive_sum is not None:
            _verify_wheel_checksum(archive, sha256_file(archive), archive_sum)
        if archive_sum is None or any(name.endswith(".whl") for name in checksums):
            for name, digest in pairs:
                _verify_wheel_checksum(wheelhouse / name, digest, lookup_sha256sum(checksums, name))

    platform, abi = platform_abi_key().rsplit("-", 1)
    if platform_kind is not None:
        platform = f"{platform_kind.value}-{platform.split('-', 1)[1]}"
    if not python.samefile(sys.executable):
        probe = run_owned(ProcessSpec(
            argv=(str(python), "-I", "-c", "import sys; print('py%d%d' % sys.version_info[:2])"),
            deadline=deadline,
            max_capture_bytes=1024,
        ))
        abi = probe.stdout.decode("utf-8", "replace").strip()
        if probe.outcome is not OutcomeState.SUCCEEDED or re.fullmatch(r"py[0-9]+", abi) is None:
            raise PreconditionError(
                "PYTHON_UNAVAILABLE", f"Could not identify the ABI of {python}.", "Choose a supported Python interpreter.",
            )
    digest = hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode("utf-8")).hexdigest()
    return _WheelSet(platform, abi, digest)


def _read_slot_ready_marker(slot_dir: Path) -> dict[str, Any] | None:
    path = slot_dir / ".ready"
    if not os.path.lexists(path):
        return None
    loaded = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(loaded, dict):
        raise ValueError("ready_marker_not_object")
    return loaded


def _write_slot_ready_marker(slot_dir: Path, wheel_set: _WheelSet) -> None:
    """Atomically write `<slot_dir>/.ready` pointing to installed `mindie_agent/__init__.py` (DFX §3.4)."""
    hits = sorted((slot_dir / ".venv").rglob("mindie_agent/__init__.py"))
    if not hits:
        raise PreconditionError("SLOT_BUILD_FAILED", f"{slot_dir} lacks the installed MindIE package.", "Rebuild the runtime slot.")
    rel_pkg = hits[0].relative_to(slot_dir).as_posix()
    atomic_write_text(
        slot_dir / ".ready",
        json.dumps(
            {"schema": "mindie-slot-ready/1", "pkg": rel_pkg, **asdict(wheel_set)}, separators=(",", ":"),
        ) + "\n",
    )
    ok, detail = _validate_slot_ready_marker(slot_dir)
    if not ok:
        raise PreconditionError("SLOT_BUILD_FAILED", f"{slot_dir}: {detail}", "Rebuild the runtime slot.")


def _warn_if_no_bundled_corpora(slot_dir: Path) -> None:
    ready = _read_slot_ready_marker(slot_dir)
    if ready is not None:
        pkg_root = (slot_dir / ready["pkg"]).parent
        corpora = pkg_root / "knowledge" / "_bundled" / "corpora"
        if (pkg_root / "_bundled" / "corpora.tar.gz").is_file() or (
            (corpora / "corpus-manifest.json").is_file()
            and ((corpora / "nodes").is_dir() or (corpora / "compact-paths.json").is_file())
        ):
            return
    sys.stderr.write(
        "[WARN] --wheelhouse-dir has no --corpora and no sibling mindie-corpora-*.tar.gz; "
        "0 KB units installed. Remediation: pass --corpora <mindie-corpora-*.tar.gz> "
        "or run 'mindie kb sync --offline-bundle <path>'.\n"
    )


def _find_uv_binary(plat: PlatformKind) -> Path | None:
    """Locate `uv` on PATH or user install directories (`~/.local/bin`, `~/.cargo/bin`, POSIX pwd fallback)."""
    found = which_native("uv")
    if found is not None:
        return found
    try:
        env_home: Path | None = Path.home()
    except RuntimeError:
        env_home = None
    candidates: list[Path] = []
    if plat is PlatformKind.WIN32:
        local_app = os.environ.get("LOCALAPPDATA", "")
        if local_app:
            candidates.append(Path(local_app) / "uv" / "uv.exe")
        if env_home is not None:
            candidates.extend(
                [
                    env_home / ".local" / "bin" / "uv.exe",
                    env_home / ".cargo" / "bin" / "uv.exe",
                ]
            )
    else:
        if env_home is not None:
            candidates.extend(
                [
                    env_home / ".local" / "bin" / "uv",
                    env_home / ".cargo" / "bin" / "uv",
                ]
            )
        real_home: Path | None = None
        if pwd is not None and hasattr(os, "getuid"):
            try:
                pw_dir = pwd.getpwuid(os.getuid()).pw_dir
                if pw_dir:
                    real_home = Path(pw_dir)
            except TimeoutError:
                raise
            except (KeyError, OSError):
                real_home = None
        if real_home is not None and real_home != env_home:
            candidates.extend(
                [
                    real_home / ".local" / "bin" / "uv",
                    real_home / ".cargo" / "bin" / "uv",
                ]
            )
        candidates.append(Path("/usr/local/bin/uv"))
    for cand in candidates:
        try:
            if not cand.is_file():
                continue
            if plat is not PlatformKind.WIN32 and not os.access(cand, os.X_OK):
                continue
            if (
                plat is PlatformKind.WSL2
                and (str(cand).startswith("/mnt/") or is_wsl_drvfs(cand))
                and is_pe_binary(cand)
            ):
                continue
            return cand
        except TimeoutError:
            raise
        except OSError as exc:
            record_degraded("uv_candidate_probe_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
            continue
    return None


def _format_proc_error(res: Any) -> str:
    """Combine stderr and stdout from a failed ProcessResult so diagnostic details are never blank."""
    parts = [
        res.stderr.decode("utf-8", errors="replace").strip(),
        res.stdout.decode("utf-8", errors="replace").strip(),
    ]
    combined = "\n".join(p for p in parts if p)
    return combined or f"process exited with code {res.exit_code} (no output)"


def build_candidate_slot(
    *,
    data_home: Path | None = None,
    wheelhouse_dir: Path | str,
    version: str,
    signed_python: Path | None = None,
    deadline: Deadline | None = None,
    platform_kind: PlatformKind | None = None,
    ca_bundle: Path | str | None = None,
    index_url: str | None = None,
    no_uv: bool = False,
    airgap: bool = False,
    wheel_set: _WheelSet | None = None,
) -> tuple[str, Path]:
    """Build an immutable isolated candidate `.venv` slot from an offline wheelhouse."""
    base = resolve_data_home() if data_home is None else Path(data_home)
    if is_wsl_drvfs(base):
        raise DrvFSUnsupportedError(base, "drvfs")

    plat = current_platform() if platform_kind is None else platform_kind
    budget = deadline if deadline is not None else Deadline.from_timeout(180.0, cleanup_grace_s=5.0)
    python_bin = resolve_signed_python(preferred=signed_python, platform_kind=plat)

    _, runtimes_dir, trash_dir, _, _, _ = _runtime_paths(base)
    runtimes_dir.mkdir(parents=True, exist_ok=True)
    uv_cache_dir = Path(os.path.abspath(os.environ.get("UV_CACHE_DIR") or str(base / "uv-cache")))
    uv_cache_dir.mkdir(parents=True, exist_ok=True)

    wh_path = Path(wheelhouse_dir).resolve()
    if wheel_set is None:
        wheel_set = _wheel_set(wh_path, wh_path, python_bin, budget, plat)
    slot_id = _make_slot_id(version, str(wh_path), wheel_set)
    slot_dir = runtimes_dir / slot_id
    venv_dir = slot_dir / ".venv"
    venv_dir_abs = os.path.abspath(str(venv_dir))
    python_bin_abs = os.path.abspath(str(python_bin))
    slot_dir.mkdir(parents=True, exist_ok=False)

    from mindie_agent.core.net import is_offline_mode

    effective_airgap = is_offline_mode(airgap=airgap)
    env_list: list[tuple[str, str]] = [
        ("UV_CACHE_DIR", str(uv_cache_dir)),
        ("UV_NATIVE_TLS", "true"),
        ("UV_SYSTEM_CERTS", "true"),
        ("UV_PYTHON_DOWNLOADS", "never"),
        ("UV_OFFLINE", "1"),
        ("PIP_DISABLE_PIP_VERSION_CHECK", "1"),
        ("PYTHONPATH", ""),
    ]
    env_unset: tuple[str, ...] = ()
    if effective_airgap:
        env_list.append(("MINDIE_OFFLINE", "1"))
        env_list.append(("PIP_CONFIG_FILE", os.devnull))
        env_list.append(("PIP_NO_INDEX", "1"))
        env_unset = tuple(
            sorted(
                {
                    *_AIRGAP_CLEAR_PIP_ENV,
                    *(k for k in os.environ if k.upper().startswith("PIP_")),
                }
            )
        )
    if ca_bundle is not None:
        ca_str = os.path.abspath(str(ca_bundle))
        env_list.extend(
            [
                ("MINDIE_CA_BUNDLE", ca_str),
                ("SSL_CERT_FILE", ca_str),
                ("REQUESTS_CA_BUNDLE", ca_str),
                ("PIP_CERT", ca_str),
            ]
        )
    if index_url and not effective_airgap:
        env_list.extend([("UV_INDEX_URL", index_url), ("PIP_INDEX_URL", index_url)])
    env_overrides = tuple(env_list)

    try:
        # Windows 11 Smart App Control (WDAC) blocks unsigned Rust trampoline `.exe` files
        # created by `uv venv` and `uv pip` in `.venv\Scripts\` (WinError 4551).
        # Always use signed CPython `-m venv` + `python -m pip` on Windows.
        uv_bin = None if (no_uv or plat is PlatformKind.WIN32) else _find_uv_binary(plat)
        if uv_bin is not None:
            uv_bin_abs = os.path.abspath(str(uv_bin))
            venv_res = run_owned(
                ProcessSpec(
                    argv=(
                        uv_bin_abs,
                        "venv",
                        "--no-python-downloads",
                        "--python",
                        python_bin_abs,
                        venv_dir_abs,
                    ),
                    deadline=budget,
                    env_overrides=env_overrides,
                    env_unset=env_unset,
                )
            )
            if venv_res.outcome is not OutcomeState.SUCCEEDED:
                err_txt = _format_proc_error(venv_res)
                is_dl_block = "python-build-standalone" in err_txt.lower() or "download" in err_txt.lower()
                raise PreconditionError(
                    "UV_DOWNLOAD_BLOCKED" if is_dl_block else "SLOT_BUILD_FAILED",
                    f"uv venv failed for {slot_id} (exit={venv_res.exit_code}): {err_txt}",
                    "Re-run with --no-uv to use stdlib venv + pip, or verify Python 3.11+ availability.",
                )
            cand_py = slot_python_path(slot_dir, platform_kind=plat)
            cand_py_abs = os.path.abspath(str(cand_py))
            pip_argv: list[str] = [
                uv_bin_abs,
                "pip",
                "install",
                "--offline",
                "--no-cache",
                "--no-python-downloads",
                "--native-tls",
                "--python",
                cand_py_abs,
                "--no-index",
                "--find-links",
                str(wh_path),
                "--only-binary=:all:",
            ]
            override_req = wh_path / "requirements.txt"
            if override_req.is_file():
                pip_argv.extend(["--override", "requirements.txt"])
            pip_argv.append("mindie-agent")
            pip_res = run_owned(
                ProcessSpec(
                    argv=tuple(pip_argv),
                    cwd=wh_path,
                    deadline=budget,
                    env_overrides=env_overrides,
                    env_unset=env_unset,
                )
            )
            if pip_res.outcome is OutcomeState.SUCCEEDED:
                # PERF-026: Best-effort bounded uv cache prune after offline install.
                try:
                    run_owned(
                        ProcessSpec(
                            argv=(uv_bin_abs, "cache", "prune"),
                            deadline=Deadline.from_timeout(min(10.0, max(1.0, budget.remaining_s())), cleanup_grace_s=1.0),
                            env_overrides=env_overrides,
                            env_unset=env_unset,
                        )
                    )
                except Exception as exc:
                    record_degraded("UV_CACHE_PRUNE_FAILED", f"{type(exc).__name__}: {exc}")
        else:
            venv_res = run_owned(
                ProcessSpec(
                    argv=(python_bin_abs, "-m", "venv", venv_dir_abs),
                    deadline=budget,
                    env_overrides=env_overrides,
                    env_unset=env_unset,
                )
            )
            if venv_res.outcome is not OutcomeState.SUCCEEDED:
                err_txt = _format_proc_error(venv_res)
                err_low = err_txt.lower()
                is_wdac = plat is PlatformKind.WIN32 and (
                    "4551" in err_low
                    or "application control" in err_low
                    or "smart app control" in err_low
                    or "应用程序控制" in err_txt
                )
                if is_wdac:
                    remediation = (
                        "Windows Smart App Control (WDAC, WinError 4551) blocked an unsigned Python launcher. "
                        "Install official signed CPython 3.11+ from python.org and re-run with `py -3`."
                    )
                elif plat is PlatformKind.WIN32:
                    remediation = (
                        "Verify official signed CPython 3.11+ with stdlib `venv` and `pip` is installed "
                        "(for example `py -3 -m venv --help`), then re-run."
                    )
                else:
                    remediation = (
                        "Install `uv` or the OS python3-venv package (e.g. `apt install python3.12-venv`)."
                    )
                raise PreconditionError(
                    "WIN_APP_CONTROL_BLOCKED" if is_wdac else "SLOT_BUILD_FAILED",
                    f"python -m venv failed for {slot_id} (exit={venv_res.exit_code}): {err_txt}",
                    remediation,
                )
            if plat is PlatformKind.WIN32:
                # MindIE-Agent is strictly headless; remove unused GUI pythonw.exe (frequently blocked by WDAC 4551).
                (venv_dir / "Scripts" / "pythonw.exe").unlink(missing_ok=True)
            cand_py = slot_python_path(slot_dir, platform_kind=plat)
            cand_py_abs = os.path.abspath(str(cand_py))
            pip_res = run_owned(
                ProcessSpec(
                    argv=(
                        cand_py_abs,
                        "-m",
                        "pip",
                        "install",
                        "--no-cache-dir",
                        "--no-index",
                        "--find-links",
                        str(wh_path),
                        "--only-binary=:all:",
                        "--no-build-isolation",
                        "mindie-agent",
                    ),
                    deadline=budget,
                    env_overrides=env_overrides,
                    env_unset=env_unset,
                )
            )

        if pip_res.outcome is not OutcomeState.SUCCEEDED:
            err_txt = _format_proc_error(pip_res)
            is_dl_block = uv_bin is not None and (
                "python-build-standalone" in err_txt.lower() or "download" in err_txt.lower()
            )
            raise PreconditionError(
                "UV_DOWNLOAD_BLOCKED" if is_dl_block else "SLOT_BUILD_FAILED",
                f"Offline wheel install failed for {slot_id} (exit={pip_res.exit_code}): {err_txt}",
                "Re-run with --no-uv or ensure the wheelhouse contains mindie-agent, PyYAML, and packaging wheels.",
            )
        # The public launcher can take its shared generation lease without creating a file.
        atomic_write_text(slot_dir / ".inuse", "", mode=0o644)
        _write_slot_ready_marker(slot_dir, wheel_set)
        return slot_id, slot_dir
    except BaseException:
        if slot_dir.exists():
            retire_to_trash(slot_dir, trash_dir)
            sweep_trash(trash_dir)
        raise


def _parse_mcp_frames(raw: bytes) -> list[dict[str, Any]]:
    """Decode NDJSON or `Content-Length:` framed JSON-RPC stdout payloads."""
    if not raw or raw[:1] not in (b"{", b"C"):
        return []
    messages: list[dict[str, Any]] = []
    if raw[:1] == b"{":
        for line in raw.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped.decode("utf-8"))
            if isinstance(obj, dict):
                messages.append(obj)
        return messages

    pos = 0
    total = len(raw)
    while pos < total:
        while pos < total and raw[pos : pos + 1] in (b"\r", b"\n"):
            pos += 1
        if pos >= total:
            break
        sep = raw.find(b"\r\n\r\n", pos)
        sep_len = 4
        if sep < 0:
            sep = raw.find(b"\n\n", pos)
            sep_len = 2
        if sep < 0:
            break
        headers = raw[pos:sep].decode("ascii", errors="strict")
        length: int | None = None
        for hline in headers.splitlines():
            if hline.lower().startswith("content-length:"):
                length = int(hline.split(":", 1)[1].strip())
        if length is None or length < 0:
            return []
        body_start = sep + sep_len
        body_end = body_start + length
        if body_end > total:
            return []
        obj = json.loads(raw[body_start:body_end].decode("utf-8"))
        if isinstance(obj, dict):
            messages.append(obj)
        pos = body_end
    return messages


def _verify_mcp_probe_stdout(raw: bytes, expected_version: str) -> tuple[bool, str]:
    if not raw or raw[:1] not in (b"{", b"C"):
        return False, f"mcp_stdout_not_clean:first_bytes={raw[:24]!r}"
    try:
        frames = _parse_mcp_frames(raw)
    except (UnicodeDecodeError, ValueError, json.JSONDecodeError) as exc:
        return False, f"mcp_json_parse_failed:{exc}"
    by_id = {frame.get("id"): frame for frame in frames if "id" in frame}
    init_res = (by_id.get(1) or {}).get("result")
    tools_res = (by_id.get(2) or {}).get("result")
    if not isinstance(init_res, dict) or not isinstance(tools_res, dict):
        return False, "mcp_missing_initialize_or_tools_list_response"
    server_info = init_res.get("serverInfo")
    actual_ver = server_info.get("version") if isinstance(server_info, dict) else None
    if actual_ver != expected_version:
        return False, f"mcp_version_mismatch:expected={expected_version!r},actual={actual_ver!r}"
    tools = tools_res.get("tools")
    if not isinstance(tools, list):
        return False, "mcp_tools_not_list"
    names = {t.get("name") for t in tools if isinstance(t, dict) and isinstance(t.get("name"), str)}
    missing = sorted(_REQUIRED_PROBE_TOOLS - names)
    if missing:
        return False, f"mcp_missing_required_tools:{missing}"
    return True, "ok"


def _validate_slot_ready_marker(slot_path: Path) -> tuple[bool, str]:
    """Validate optional `<slot_dir>/.ready` JSON marker matching `shim.py`'s `_ready_ok` contract."""
    try:
        loaded = _read_slot_ready_marker(slot_path)
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        return False, f"ready_marker_invalid:{exc}"
    if loaded is None:
        return True, "ok"
    pkg = loaded.get("pkg")
    if not isinstance(pkg, str) or not pkg.strip():
        return False, "ready_marker_missing_pkg"
    if pkg.startswith(("/", "\\")) or ":" in pkg or ".." in Path(pkg.replace("\\", "/")).parts:
        return False, "ready_marker_unsafe_pkg"
    if Path(pkg.replace("\\", "/")).parts[-2:] != ("mindie_agent", "__init__.py"):
        return False, "ready_marker_not_package_entry"
    target = slot_path / pkg
    try:
        resolved_root = slot_path.resolve(strict=True)
        resolved_target = target.resolve(strict=True)
        resolved_target.relative_to(resolved_root)
    except TimeoutError:
        raise
    except (OSError, ValueError, RuntimeError):
        return False, "ready_marker_pkg_outside_slot"
    if not resolved_target.is_file():
        return False, "ready_marker_pkg_missing"
    return True, "ok"


def probe_slot_interpreter(
    slot_dir: Path | str,
    *,
    expected_version: str | None = None,
    budget_s: float = 2.0,
    platform_kind: PlatformKind | None = None,
    require_main_module: bool = False,
) -> SlotInterpreterProbeResult:
    """Run the canonical isolated interpreter, `.ready` marker, and `mindie_agent` package probe."""
    started = time.monotonic()
    slot_path = Path(slot_dir)
    plat = current_platform() if platform_kind is None else platform_kind
    cand_py = slot_python_path(slot_path, platform_kind=plat)

    ready_ok, ready_detail = _validate_slot_ready_marker(slot_path)
    if not ready_ok:
        elapsed = (time.monotonic() - started) * 1000.0
        return SlotInterpreterProbeResult(
            False, slot_path, cand_py, None, elapsed, "PROBE_FAILED", ready_detail
        )

    try:
        if not cand_py.is_file():
            elapsed = (time.monotonic() - started) * 1000.0
            return SlotInterpreterProbeResult(
                False, slot_path, cand_py, None, elapsed, "PROBE_FAILED", "candidate_python_missing"
            )
        if cand_py.stat().st_size <= 0:
            elapsed = (time.monotonic() - started) * 1000.0
            return SlotInterpreterProbeResult(
                False, slot_path, cand_py, None, elapsed, "PROBE_FAILED", "candidate_python_empty"
            )
        if plat is not PlatformKind.WIN32 and not os.access(cand_py, os.X_OK):
            elapsed = (time.monotonic() - started) * 1000.0
            return SlotInterpreterProbeResult(
                False, slot_path, cand_py, None, elapsed, "PROBE_FAILED", "candidate_python_not_executable"
            )
    except TimeoutError:
        raise
    except OSError as exc:
        elapsed = (time.monotonic() - started) * 1000.0
        return SlotInterpreterProbeResult(
            False, slot_path, cand_py, None, elapsed, "PROBE_FAILED", f"candidate_python_stat_failed:{exc}"
        )

    env = (("PYTHONNOUSERSITE", "1"), ("PYTHONPATH", ""))
    try:
        res_a = run_owned(
            ProcessSpec(
                argv=(
                    str(cand_py),
                    "-I",
                    "-B",
                    "-X",
                    "utf8",
                    "-c",
                    _PROBE_A_CODE,
                    expected_version or "",
                    "1" if require_main_module else "0",
                ),
                deadline=Deadline.from_timeout(budget_s, cleanup_grace_s=0.1),
                env_overrides=env,
                env_unset=("MINDIE_SHIM_ACTIVE_SLOT", "MINDIE_GENERATION_DIR", "MINDIE_INUSE_FD"),
                max_capture_bytes=64 * 1024,
            )
        )
    except TimeoutError:
        raise
    except OSError as exc:
        elapsed = (time.monotonic() - started) * 1000.0
        return SlotInterpreterProbeResult(
            False, slot_path, cand_py, None, elapsed, "PROBE_FAILED", f"probe_a_exec_failed:{exc}"
        )

    elapsed = (time.monotonic() - started) * 1000.0
    if res_a.outcome is not OutcomeState.SUCCEEDED:
        detail = (
            f"probe_a_failed:exit={res_a.exit_code},timed_out={res_a.timed_out},"
            f"stdout={res_a.stdout[:64]!r},stderr={res_a.stderr.decode('utf-8', 'replace').strip()[:160]}"
        )
        return SlotInterpreterProbeResult(False, slot_path, cand_py, None, elapsed, "PROBE_FAILED", detail)

    raw_out = res_a.stdout
    if not raw_out.startswith(_PROBE_A_PREFIX) or not raw_out.endswith(_PROBE_A_SUFFIX):
        detail = f"probe_a_stdout_not_clean:stdout={raw_out[:64]!r}"
        return SlotInterpreterProbeResult(False, slot_path, cand_py, None, elapsed, "PROBE_FAILED", detail)

    ver_bytes = raw_out[len(_PROBE_A_PREFIX) : -len(_PROBE_A_SUFFIX)]
    try:
        detected_ver = ver_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        return SlotInterpreterProbeResult(
            False, slot_path, cand_py, None, elapsed, "PROBE_FAILED", "probe_a_invalid_version_encoding"
        )
    if not detected_ver.strip() or "\n" in detected_ver or "\r" in detected_ver or "__END__" in detected_ver:
        return SlotInterpreterProbeResult(
            False, slot_path, cand_py, None, elapsed, "PROBE_FAILED", f"probe_a_invalid_version:{detected_ver!r}"
        )
    if expected_version is not None and detected_ver != expected_version:
        return SlotInterpreterProbeResult(
            False,
            slot_path,
            cand_py,
            detected_ver,
            elapsed,
            "PROBE_FAILED",
            f"probe_a_version_mismatch:expected={expected_version!r},actual={detected_ver!r}",
        )
    return SlotInterpreterProbeResult(True, slot_path, cand_py, detected_ver, elapsed, None, "ok")


def probe_candidate_slot(
    slot_dir: Path | str,
    *,
    expected_version: str,
    probe_a_budget_s: float = 2.0,
    probe_b_budget_s: float = 3.0,
    platform_kind: PlatformKind | None = None,
) -> ProbeResult:
    """Run the pre-switch candidate probe (Probe A interpreter/import purity + Probe B MCP first byte)."""
    started = time.monotonic()
    slot_path = Path(slot_dir)
    probe_a = probe_slot_interpreter(
        slot_path,
        expected_version=expected_version,
        budget_s=probe_a_budget_s,
        platform_kind=platform_kind,
        require_main_module=True,
    )
    if not probe_a.ok:
        return ProbeResult(
            False,
            slot_path,
            expected_version,
            False,
            False,
            probe_a.elapsed_ms,
            probe_a.error_code or "PROBE_FAILED",
            probe_a.details,
        )

    env = (("PYTHONNOUSERSITE", "1"), ("PYTHONPATH", ""))
    try:
        res_b = run_owned(
            ProcessSpec(
                argv=(
                    str(probe_a.python_path),
                    "-I",
                    "-B",
                    "-X",
                    "utf8",
                    "-m",
                    "mindie_agent",
                    "mcp",
                    "serve",
                    "--surface",
                    "kb",
                ),
                deadline=Deadline.from_timeout(probe_b_budget_s, cleanup_grace_s=0.1),
                env_overrides=env,
                env_unset=("MINDIE_SHIM_ACTIVE_SLOT", "MINDIE_GENERATION_DIR", "MINDIE_INUSE_FD"),
                stdin_bytes=_PROBE_MCP_STDIN,
                max_capture_bytes=256 * 1024,
            )
        )
    except TimeoutError:
        raise
    except OSError as exc:
        elapsed = (time.monotonic() - started) * 1000.0
        return ProbeResult(
            False, slot_path, expected_version, True, False, elapsed, "PROBE_FAILED", f"probe_b_exec_failed:{exc}"
        )

    elapsed = (time.monotonic() - started) * 1000.0
    if res_b.timed_out or res_b.outcome is not OutcomeState.SUCCEEDED:
        detail = f"probe_b_failed:exit={res_b.exit_code},timed_out={res_b.timed_out},stderr={res_b.stderr.decode('utf-8', 'replace').strip()[:160]}"
        return ProbeResult(False, slot_path, expected_version, True, False, elapsed, "PROBE_FAILED", detail)

    mcp_ok, mcp_detail = _verify_mcp_probe_stdout(res_b.stdout, expected_version)
    if not mcp_ok:
        return ProbeResult(False, slot_path, expected_version, True, False, elapsed, "PROBE_FAILED", mcp_detail)
    return ProbeResult(True, slot_path, expected_version, True, True, elapsed, None, "ok")


def gc_retired_slots(
    *,
    data_home: Path | None = None,
    pointers: RuntimePointers | None = None,
) -> GcReport:
    """Enforce <=2 generations (Active + Rollback), skipping slots with active `.inuse` leases."""
    base = resolve_data_home() if data_home is None else Path(data_home)
    _, runtimes_dir, trash_dir, _, _, _ = _runtime_paths(base)
    with FileLock(base / "runtime" / "pointers.lock"):
        return _gc_retired_slots_locked(base, runtimes_dir, trash_dir, pointers)


def _gc_retired_slots_locked(
    base: Path, runtimes_dir: Path, trash_dir: Path, pointers: RuntimePointers | None,
) -> GcReport:
    ptrs = read_pointers(base)
    if pointers is not None and ptrs != pointers:
        raise PreconditionError(
            "POINTER_CAS_MISMATCH", "Runtime pointers changed before slot collection.",
            "Retry after inspecting active runtime pointers.",
        )
    if ptrs is None:
        _require_empty_slot_inventory(runtimes_dir)
    protected: set[str] = set()
    if ptrs is not None:
        if ptrs.current:
            protected.add(ptrs.current)
        if ptrs.previous:
            protected.add(ptrs.previous)

    kept: list[str] = []
    retired: list[str] = []
    skipped_in_use: list[str] = []

    if runtimes_dir.is_dir():
        for entry in sorted(runtimes_dir.iterdir(), key=lambda p: p.name):
            if not entry.is_dir():
                continue
            if entry.name in protected:
                kept.append(entry.name)
                continue
            try:
                if entry.is_symlink() or getattr(entry.lstat(), "st_reparse_tag", 0):
                    skipped_in_use.append(entry.name)
                    continue
                lease = try_acquire_generation_retirement_lease(entry)
            except FileNotFoundError:
                continue
            except TimeoutError:
                raise
            except OSError:
                skipped_in_use.append(entry.name)
                continue
            if lease is None:
                skipped_in_use.append(entry.name)
                continue
            with lease:
                retire_to_trash(entry, trash_dir)
            retired.append(entry.name)

    swept = sweep_trash(trash_dir)
    return GcReport(
        kept=tuple(kept),
        retired=tuple(retired),
        skipped_in_use=tuple(skipped_in_use),
        swept_trash_count=swept,
    )


def backoff_seconds(consecutive_failures: int) -> float:
    """Compute exponential retry backoff: 1h -> 2h -> 4h -> 6h cap."""
    if consecutive_failures <= 0:
        return 0.0
    hours = min(_MAX_BACKOFF_HOURS, 2 ** min(consecutive_failures - 1, 3))
    return float(hours) * 3600.0


def _decode_update_state(raw: object) -> UpdateState:
    from packaging.version import Version

    if not isinstance(raw, dict) or raw.get("schema") != UPDATE_STATE_SCHEMA:
        raise ValueError(f"expected {UPDATE_STATE_SCHEMA}")
    for field in ("last_check_epoch", "channel_cached_at_epoch", "next_retry_after_epoch"):
        value = raw[field]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{field} must be a finite nonnegative number")
    failures = raw["consecutive_failures"]
    if type(failures) is not int or failures < 0:
        raise ValueError("consecutive_failures must be a nonnegative integer")
    for field in ("available_version", "available_revision", "last_error"):
        if field not in raw:
            raise ValueError(f"missing {field}")
    for field in ("available_version", "last_error", "channel_url"):
        value = raw.get(field)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{field} must be null or a nonempty string")
    version = raw["available_version"]
    revision = raw["available_revision"]
    if version is not None:
        Version(version)
    if revision is not None and (type(revision) is not int or revision < 1):
        raise ValueError("available_revision must be null or a positive integer")
    if (version is None) != (revision is None):
        raise ValueError("available_version and available_revision must be recorded together")
    if bool(failures) != (raw["last_error"] is not None):
        raise ValueError("last_error must agree with consecutive_failures")
    if failures and raw["next_retry_after_epoch"] <= raw["last_check_epoch"]:
        raise ValueError("failed checks require a retry deadline after the check")
    channel_url = raw.get("channel_url")
    if channel_url is not None:
        try:
            validate_channel_url(channel_url, allow_file_url=True)
        except ChannelError as exc:
            raise ValueError("channel_url is invalid") from exc
        channel_url = normalize_channel_url(channel_url)
    last_success = raw.get("last_successful_check_epoch")
    if last_success is not None and (
        type(last_success) not in (int, float)
        or not math.isfinite(last_success)
        or last_success < 0
    ):
        raise ValueError("last_successful_check_epoch must be null or a valid check timestamp")
    return UpdateState(
        last_check_epoch=raw["last_check_epoch"],
        channel_cached_at_epoch=raw["channel_cached_at_epoch"],
        consecutive_failures=failures,
        next_retry_after_epoch=raw["next_retry_after_epoch"],
        available_version=version,
        available_revision=revision,
        last_error=raw["last_error"],
        channel_url=channel_url,
        last_successful_check_epoch=last_success,
    )


def read_update_state(*, cache_home: Path | None = None) -> UpdateState | None:
    """Read update evidence. Only a missing file represents an unchecked cache."""
    base = resolve_cache_home() if cache_home is None else Path(cache_home)
    path = base / "update-state.json"
    try:
        try:
            raw = json.loads(path.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            if path.is_symlink():
                raise
            return None
        return _decode_update_state(raw)
    except TimeoutError:
        raise
    except (OSError, KeyError, ValueError, OverflowError) as exc:
        raise PreconditionError(
            "UPDATE_STATE_CORRUPT",
            f"Invalid update state at {path}: {exc}",
            "Back up and remove the invalid update-state.json, then run update check.",
        ) from exc


def write_update_state(state: UpdateState, *, cache_home: Path | None = None) -> Path:
    """Atomically persist update evidence after validating any existing record."""
    base = resolve_cache_home() if cache_home is None else Path(cache_home)
    target = base / "update-state.json"
    payload = asdict(state)
    if isinstance(payload.get("channel_url"), str) and payload["channel_url"].strip():
        payload["channel_url"] = normalize_channel_url(payload["channel_url"])
    _decode_update_state(payload)
    read_update_state(cache_home=base)
    atomic_write_text(target, json.dumps(payload, indent=2) + "\n")
    return target


def should_check_for_update(
    state: UpdateState | None,
    *,
    now_epoch: float | None = None,
    interval_s: float = UPDATE_CHECK_INTERVAL_S,
) -> bool:
    """Return True iff the 24h check interval elapsed, or retry backoff elapsed after a failure."""
    now = time.time() if now_epoch is None else now_epoch
    if state is None:
        return True
    if state.consecutive_failures > 0:
        return now >= state.next_retry_after_epoch
    if state.next_retry_after_epoch > now:
        return False
    return (now - state.last_check_epoch) >= interval_s


def _is_version_equal(current_version: str, target_version: str) -> bool:
    from packaging.version import InvalidVersion, Version

    try:
        return Version(target_version) == Version(current_version)
    except InvalidVersion:
        return target_version.strip() == current_version.strip()


def _current_version_and_revision(data_home: Path) -> tuple[str, int]:
    ptrs = read_pointers(data_home)
    info = runtime_version_info(data_home=data_home)
    cur_ver = info.active_disk_version or info.loaded_version or _LOADED_VERSION
    cur_rev = ptrs.channel_revision if ptrs is not None else 0
    return cur_ver, cur_rev


def check_for_update(
    *,
    channel_url: str | None = None,
    data_home: Path | None = None,
    cache_home: Path | None = None,
    config_home: Path | None = None,
    allow_file_url: bool = False,
    force: bool = False,
    interval_s: float = UPDATE_CHECK_INTERVAL_S,
    now_epoch: float | None = None,
    deadline: Deadline | None = None,
    ca_bundle: Path | str | None = None,
    airgap: bool = False,
) -> UpdateCheckResult:
    """Check for a monotonic upgrade with 6h channel cache, 24h cadence, and 1h->6h backoff."""
    from mindie_agent.core.net import EnterpriseNetworkError, is_offline_mode
    from mindie_agent.core.redact import redact_local

    base_data = resolve_data_home() if data_home is None else Path(data_home)
    base_cache = resolve_effective_cache_home(data_home, cache_home=cache_home, prefer_explicit_data_home=True)
    now = time.time() if now_epoch is None else now_epoch
    cur_ver, cur_rev = _current_version_and_revision(base_data)
    prior_state = read_update_state(cache_home=base_cache)
    explicit_channel = channel_url is not None and bool(channel_url.strip())
    eff_url = validate_channel_url(
        resolve_channel_url(channel_url, config_home=config_home), allow_file_url=allow_file_url,
    )
    eff_url_norm = normalize_channel_url(eff_url)
    prior_url_norm = (
        normalize_channel_url(prior_state.channel_url or DEFAULT_CHANNEL_URL)
        if prior_state is not None
        else None
    )
    same_channel = prior_state is not None and prior_url_norm == eff_url_norm

    if is_offline_mode(airgap=airgap):
        return UpdateCheckResult(
            ok=False,
            update_available=False,
            current_version=cur_ver,
            current_revision=cur_rev,
            available_version=None,
            available_revision=None,
            from_cache=False,
            state=prior_state,
            error="Update check unavailable in offline mode.",
            reportable=False,
        )

    bypass_cached_failure = explicit_channel and prior_state is not None and prior_state.consecutive_failures > 0
    if (
        not force
        and same_channel
        and not bypass_cached_failure
        and not should_check_for_update(prior_state, now_epoch=now, interval_s=interval_s)
    ):
        assert prior_state is not None
        avail = bool(
            prior_state.available_version is not None
            and prior_state.available_revision is not None
            and is_monotonic_upgrade(
                cur_ver, cur_rev, prior_state.available_version, prior_state.available_revision
            )
        )
        return UpdateCheckResult(
            ok=prior_state.consecutive_failures == 0,
            update_available=avail,
            current_version=cur_ver,
            current_revision=cur_rev,
            available_version=prior_state.available_version if avail else None,
            available_revision=prior_state.available_revision if avail else None,
            from_cache=True,
            state=prior_state,
            error=prior_state.last_error,
            reportable=False,
        )

    channel: ReleaseChannel | None = None
    from_cache = False
    cached_at = 0.0
    if not force:
        cached_entry = read_cached_channel_entry(
            channel_url=eff_url,
            cache_home=base_cache,
            allow_file_url=allow_file_url,
            max_age_s=CHANNEL_CACHE_TTL_S,
            now_epoch=now,
        )
        if cached_entry is not None:
            channel = cached_entry.channel
            cached_at = cached_entry.cached_at_epoch
            from_cache = True

    if channel is None:
        prior_entry = read_cached_channel_entry(
            channel_url=eff_url,
            cache_home=base_cache,
            allow_file_url=allow_file_url,
        )
        prior_cached_at = prior_entry.cached_at_epoch if prior_entry is not None else 0.0
        try:
            channel, raw_json = fetch_release_channel(
                eff_url,
                allow_file_url=allow_file_url,
                deadline=deadline,
                ca_bundle=ca_bundle,
                airgap=airgap,
            )
            write_cached_channel(
                raw_json,
                channel_url=eff_url,
                cached_at_epoch=now,
                cache_home=base_cache,
                allow_file_url=allow_file_url,
            )
            cached_at = now
        except TimeoutError as exc:
            failures = (prior_state.consecutive_failures if (prior_state and same_channel) else 0) + 1
            err_clean = redact_local(f"timeout:{exc}")[0].redacted_text
            failed_state = UpdateState(
                last_check_epoch=now,
                channel_cached_at_epoch=prior_cached_at,
                consecutive_failures=failures,
                next_retry_after_epoch=now + backoff_seconds(failures),
                available_version=prior_state.available_version if (prior_state and same_channel) else None,
                available_revision=prior_state.available_revision if (prior_state and same_channel) else None,
                last_error=err_clean,
                channel_url=eff_url_norm,
                last_successful_check_epoch=prior_state.last_successful_check if same_channel and prior_state else None,
            )
            write_update_state(failed_state, cache_home=base_cache)
            return UpdateCheckResult(
                ok=False,
                update_available=False,
                current_version=cur_ver,
                current_revision=cur_rev,
                available_version=None,
                available_revision=None,
                from_cache=False,
                state=failed_state,
                error=failed_state.last_error,
                reportable=False,
            )
        except (ChannelError, EnterpriseNetworkError, OSError) as exc:
            failures = (prior_state.consecutive_failures if (prior_state and same_channel) else 0) + 1
            err_clean = redact_local(str(exc))[0].redacted_text
            failed_state = UpdateState(
                last_check_epoch=now,
                channel_cached_at_epoch=prior_cached_at,
                consecutive_failures=failures,
                next_retry_after_epoch=now + backoff_seconds(failures),
                available_version=prior_state.available_version if (prior_state and same_channel) else None,
                available_revision=prior_state.available_revision if (prior_state and same_channel) else None,
                last_error=err_clean,
                channel_url=eff_url_norm,
                last_successful_check_epoch=prior_state.last_successful_check if same_channel and prior_state else None,
            )
            write_update_state(failed_state, cache_home=base_cache)
            return UpdateCheckResult(
                ok=False,
                update_available=False,
                current_version=cur_ver,
                current_revision=cur_rev,
                available_version=None,
                available_revision=None,
                from_cache=False,
                state=failed_state,
                error=failed_state.last_error,
                reportable=False,
            )

    upgrade = is_monotonic_upgrade(cur_ver, cur_rev, channel.version, channel.revision)
    next_state = UpdateState(
        last_check_epoch=now,
        channel_cached_at_epoch=cached_at,
        consecutive_failures=0,
        next_retry_after_epoch=0.0,
        available_version=channel.version if upgrade else None,
        available_revision=channel.revision if upgrade else None,
        last_error=None,
        channel_url=eff_url_norm,
        last_successful_check_epoch=now,
    )
    write_update_state(next_state, cache_home=base_cache)
    return UpdateCheckResult(
        ok=True,
        update_available=upgrade,
        current_version=cur_ver,
        current_revision=cur_rev,
        available_version=next_state.available_version,
        available_revision=next_state.available_revision,
        from_cache=from_cache,
        state=next_state,
        error=None,
        reportable=False,
    )


def trigger_async_update_check(
    *,
    channel_url: str = DEFAULT_CHANNEL_URL,
    data_home: Path | None = None,
    cache_home: Path | None = None,
    allow_file_url: bool = False,
    timeout_s: float = 10.0,
) -> threading.Thread | None:
    """Non-blocking 24h MCP startup update check; returns None immediately if not yet due."""
    base_cache = resolve_effective_cache_home(data_home, cache_home=cache_home, prefer_explicit_data_home=True)
    prior = read_update_state(cache_home=base_cache)
    if prior is not None:
        eff_url_norm = normalize_channel_url(channel_url)
        prior_url_norm = normalize_channel_url(prior.channel_url or DEFAULT_CHANNEL_URL)
        if prior_url_norm == eff_url_norm and not should_check_for_update(prior):
            return None

    def _worker() -> None:
        try:
            check_for_update(
                channel_url=channel_url,
                data_home=data_home,
                cache_home=base_cache,
                allow_file_url=allow_file_url,
                deadline=Deadline.from_timeout(timeout_s, cleanup_grace_s=1.0),
            )
        except Exception as exc:
            record_degraded("UPDATE_BG_CHECK_FAILED", f"{type(exc).__name__}: {exc}")
            return

    thread = threading.Thread(target=_worker, name="mindie-update-check", daemon=True)
    thread.start()
    return thread


@dataclass(frozen=True, slots=True)
class _HostRefreshTarget:
    host_id: HostId
    surface: str | None


@dataclass(frozen=True, slots=True)
class PendingHostRefresh:
    slot_id: str
    channel_revision: int
    targets: tuple[_HostRefreshTarget, ...]


_PENDING_HOST_REFRESH = ".pending-host-refresh.json"


def read_pending_host_refresh(data_home: Path, pointers: RuntimePointers | None) -> PendingHostRefresh | None:
    if pointers is None or pointers.current is None:
        return None
    path = _runtime_paths(data_home)[1] / pointers.current / _PENDING_HOST_REFRESH
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        targets = raw["targets"]
        version = raw["channel_revision"]
        if raw["slot_id"] != pointers.current or type(version) is not int or not isinstance(targets, list):
            raise ValueError("Invalid pending host refresh identity")
        if version == pointers.channel_revision:
            entries = tuple(_HostRefreshTarget(item["host_id"], item["surface"]) for item in targets)
            if any(item.host_id not in ALL_HOST_IDS or (
                item.surface is not None and not isinstance(item.surface, str)
            ) for item in entries):
                raise ValueError("Invalid pending host refresh target")
            return PendingHostRefresh(pointers.current, version, entries)
    except TimeoutError:
        raise
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise StateCorruptError(path, str(exc)) from exc
    return None


def _capture_host_refresh(data_home: Path, platform_kind: PlatformKind | None) -> tuple[_HostRefreshTarget, ...]:
    from mindie_agent.install.hosts import get_host_installers, read_registered_surface

    targets: list[_HostRefreshTarget] = []
    for hid, drv in get_host_installers(platform_kind=platform_kind).items():
        try:
            detection = drv.detect()
            if drv.verify_readonly(detection).status == "not_installed":
                continue
            surface = read_registered_surface(detection, data_home=data_home, platform_kind=platform_kind)
        except TimeoutError as exc:
            record_degraded("UPDATE_HOST_REFRESH_TIMEOUT", f"{hid}: {exc}")
            targets.append(_HostRefreshTarget(hid, None))
        except (MindieCoreError, OSError, ValueError) as exc:
            record_degraded("UPDATE_HOST_REFRESH_VERIFICATION_FAILED", f"{hid}: {exc}")
            targets.append(_HostRefreshTarget(hid, None))
        else:
            targets.append(_HostRefreshTarget(hid, surface))
    return tuple(targets)


_HOST_REFRESH_DELEGATED_ENV = "_MINDIE_HOST_REFRESH_DELEGATED"

_SLOT_HOST_REFRESH_CODE = (
    "import contextlib, json, sys\n"
    "from pathlib import Path\n"
    "from mindie_agent.core.outcome import Deadline\n"
    "from mindie_agent.core.platform import PlatformKind\n"
    "from mindie_agent.install.updater import (\n"
    "    PendingHostRefresh, _HostRefreshTarget, _refresh_registered_hosts,\n"
    ")\n"
    "req = json.loads(sys.stdin.read())\n"
    "plat = PlatformKind(req['platform_kind']) if req['platform_kind'] is not None else None\n"
    "pending = PendingHostRefresh(\n"
    "    req['slot_id'],\n"
    "    int(req['channel_revision']),\n"
    "    tuple(_HostRefreshTarget(t['host_id'], t['surface']) for t in req['targets']),\n"
    ")\n"
    "real_out = sys.stdout\n"
    "with contextlib.redirect_stdout(sys.stderr):\n"
    "    res = _refresh_registered_hosts(\n"
    "        data_home=Path(req['data_home']),\n"
    "        shim_path=Path(req['shim_path']),\n"
    "        signed_python=Path(req['signed_python']),\n"
    "        pending=pending,\n"
    "        platform_kind=plat,\n"
    "        deadline=Deadline.from_timeout(max(1.0, float(req['remaining_s'])), cleanup_grace_s=1.0),\n"
    "    )\n"
    "payload = {\n"
    "    'registry_error': res.registry_error,\n"
    "    'receipts': [\n"
    "        {\n"
    "            'host_id': r.host_id,\n"
    "            'outcome': r.outcome.value,\n"
    "            'written_paths': [str(p) for p in r.written_paths],\n"
    "            'verified': r.verified,\n"
    "            'message': r.message,\n"
    "            'receipt_unconfirmed': r.receipt_unconfirmed,\n"
    "            'receipt_warning': r.receipt_warning,\n"
    "            'native_discovery': r.native_discovery,\n"
    "            'skipped': r.skipped,\n"
    "        }\n"
    "        for r in res.receipts\n"
    "    ],\n"
    "}\n"
    "real_out.write(json.dumps(payload, ensure_ascii=False) + '\\n')\n"
    "real_out.flush()\n"
)

_SLOT_INSTALL_HOSTS_CODE = (
    "import contextlib, json, sys\n"
    "from pathlib import Path\n"
    "from mindie_agent.core.observability import record_degraded\n"
    "from mindie_agent.core.outcome import Deadline, MindieCoreError, OutcomeState\n"
    "from mindie_agent.core.platform import PlatformKind\n"
    "from mindie_agent.install.api import HostInstallReceipt\n"
    "from mindie_agent.install.hosts import get_host_installers\n"
    "req = json.loads(sys.stdin.read())\n"
    "plat = PlatformKind(req['platform_kind']) if req['platform_kind'] is not None else None\n"
    "shim_path = Path(req['shim_path'])\n"
    "signed_python = Path(req['signed_python'])\n"
    "surface = str(req['surface'])\n"
    "deadline = Deadline.from_timeout(max(1.0, float(req['remaining_s'])), cleanup_grace_s=1.0)\n"
    "real_out = sys.stdout\n"
    "receipts = []\n"
    "with contextlib.redirect_stdout(sys.stderr):\n"
    "    drivers = get_host_installers(platform_kind=plat)\n"
    "    for hid in req['host_ids']:\n"
    "        if deadline.is_expired():\n"
    "            receipt = HostInstallReceipt(hid, OutcomeState.UNKNOWN, (), False, 'Host registration deadline expired.')\n"
    "        else:\n"
    "            try:\n"
    "                drv = drivers[hid]\n"
    "                det = drv.detect()\n"
    "                plan = drv.plan(det, shim_path=shim_path, signed_python=signed_python, surface=surface)\n"
    "                receipt = drv.apply(plan, deadline=deadline)\n"
    "            except TimeoutError as exc:\n"
    "                record_degraded('INSTALL_HOST_REGISTRATION_TIMEOUT', f'{hid}: {exc}')\n"
    "                receipt = HostInstallReceipt(hid, OutcomeState.UNKNOWN, (), False, str(exc))\n"
    "            except (OSError, MindieCoreError, ValueError, KeyError) as exc:\n"
    "                receipt = HostInstallReceipt(hid, OutcomeState.FAILED, (), False, str(exc))\n"
    "        receipts.append(receipt)\n"
    "payload = {\n"
    "    'registry_error': None,\n"
    "    'receipts': [\n"
    "        {\n"
    "            'host_id': r.host_id,\n"
    "            'outcome': r.outcome.value,\n"
    "            'written_paths': [str(p) for p in r.written_paths],\n"
    "            'verified': r.verified,\n"
    "            'message': r.message,\n"
    "            'receipt_unconfirmed': r.receipt_unconfirmed,\n"
    "            'receipt_warning': r.receipt_warning,\n"
    "            'native_discovery': r.native_discovery,\n"
    "            'skipped': r.skipped,\n"
    "        }\n"
    "        for r in receipts\n"
    "    ],\n"
    "}\n"
    "real_out.write(json.dumps(payload, ensure_ascii=False) + '\\n')\n"
    "real_out.flush()\n"
)


def _slot_install_package_root(slot_dir: Path) -> Path | None:
    """Return a slot's installed `mindie_agent` dir when it ships the full install modules."""
    ready_ok, _ = _validate_slot_ready_marker(slot_dir)
    if not ready_ok:
        return None
    ready = _read_slot_ready_marker(slot_dir)
    if ready is not None:
        pkg_root = (slot_dir / ready["pkg"]).parent
    else:
        hits = sorted((slot_dir / ".venv").rglob("mindie_agent/__init__.py"))
        if not hits:
            return None
        pkg_root = hits[0].parent
    if not (pkg_root / "install" / "updater.py").is_file() or not (pkg_root / "install" / "hosts.py").is_file():
        return None
    return pkg_root.resolve()


def _slot_refresh_python(
    data_home: Path,
    slot_id: str,
    platform_kind: PlatformKind | None,
) -> tuple[Path, Path] | None:
    """Return `(slot_dir, slot_python)` when host refresh must delegate to the activated slot."""
    if os.environ.get(_HOST_REFRESH_DELEGATED_ENV) == slot_id:
        return None
    slot_dir = _runtime_paths(data_home)[1] / slot_id
    slot_pkg_root = _slot_install_package_root(slot_dir)
    if slot_pkg_root is None:
        return None
    current_pkg_root = Path(__file__).resolve().parents[1]
    if slot_pkg_root == current_pkg_root:
        return None
    plat = current_platform() if platform_kind is None else platform_kind
    cand_py = slot_python_path(slot_dir, platform_kind=plat)
    if not cand_py.is_file():
        return None
    return slot_dir, cand_py


def _decode_host_refresh_payload(raw_bytes: bytes) -> HostRefreshResult:
    raw = json.loads(raw_bytes.decode("utf-8", errors="strict"))
    if not isinstance(raw, dict):
        raise ValueError("Host refresh payload is not a JSON object.")
    reg_err_obj = raw["registry_error"]
    if reg_err_obj is not None and not isinstance(reg_err_obj, str):
        raise ValueError("Invalid registry_error field.")
    raw_receipts = raw["receipts"]
    if not isinstance(raw_receipts, list):
        raise ValueError("Invalid receipts list.")
    receipts: list[HostInstallReceipt] = []
    for item in raw_receipts:
        if not isinstance(item, dict):
            raise ValueError("Invalid host receipt entry.")
        host_id = item["host_id"]
        if host_id not in ALL_HOST_IDS:
            raise ValueError(f"Unknown host_id {host_id!r} in delegated receipt.")
        raw_paths = item["written_paths"]
        if not isinstance(raw_paths, list) or any(not isinstance(p, str) for p in raw_paths):
            raise ValueError("Invalid written_paths list.")
        raw_warn = item["receipt_warning"]
        if raw_warn is not None and not isinstance(raw_warn, str):
            raise ValueError("Invalid receipt_warning field.")
        raw_disc = item["native_discovery"]
        if raw_disc not in ("verified", "unverified"):
            raise ValueError(f"Invalid native_discovery {raw_disc!r}.")
        receipts.append(
            HostInstallReceipt(
                host_id=host_id,
                outcome=OutcomeState(str(item["outcome"])),
                written_paths=tuple(Path(p) for p in raw_paths),
                verified=bool(item["verified"]),
                message=str(item["message"]),
                receipt_unconfirmed=bool(item["receipt_unconfirmed"]),
                receipt_warning=raw_warn,
                native_discovery=raw_disc,
                skipped=bool(item["skipped"]),
            )
        )
    return HostRefreshResult(receipts=tuple(receipts), registry_error=reg_err_obj)


def _run_delegated_host_script(
    *,
    slot_id: str,
    slot_dir: Path,
    slot_py: Path,
    code: str,
    request_payload: dict[str, object],
    deadline: Deadline,
    timeout_event: str,
) -> HostRefreshResult:
    if deadline.is_expired():
        return HostRefreshResult((), "Host refresh deadline expired.")
    stdin_bytes = json.dumps(request_payload, ensure_ascii=False).encode("utf-8")
    try:
        proc = run_owned(
            ProcessSpec(
                argv=(str(slot_py), "-I", "-B", "-X", "utf8", "-c", code),
                cwd=slot_dir,
                deadline=deadline,
                stdin_bytes=stdin_bytes,
                env_overrides=(
                    ("PYTHONNOUSERSITE", "1"),
                    ("PYTHONPATH", ""),
                    (_HOST_REFRESH_DELEGATED_ENV, slot_id),
                ),
                env_unset=("MINDIE_SHIM_ACTIVE_SLOT", "MINDIE_GENERATION_DIR", "MINDIE_INUSE_FD"),
                max_capture_bytes=2 * 1024 * 1024,
            )
        )
    except TimeoutError as exc:
        record_degraded(timeout_event, f"{slot_id}: {exc}")
        return HostRefreshResult((), f"Active slot {slot_id} host refresh timed out: {exc}")
    except OSError as exc:
        return HostRefreshResult((), f"Could not execute active slot {slot_id} host refresh: {exc}")
    if proc.outcome is not OutcomeState.SUCCEEDED:
        err_txt = _format_proc_error(proc)
        return HostRefreshResult(
            (),
            f"Active slot {slot_id} host refresh failed (exit={proc.exit_code}): {err_txt}",
        )
    try:
        return _decode_host_refresh_payload(proc.stdout)
    except (UnicodeDecodeError, ValueError, KeyError, TypeError) as exc:
        return HostRefreshResult((), f"Active slot {slot_id} returned invalid host refresh receipt: {exc}")


def apply_install_hosts_in_slot(
    *,
    data_home: Path,
    slot_id: str,
    host_ids: tuple[HostId, ...],
    shim_path: Path,
    signed_python: Path,
    surface: str,
    platform_kind: PlatformKind | None,
    deadline: Deadline,
) -> tuple[HostInstallReceipt, ...] | None:
    """Run host registration inside the newly activated slot when it differs from the caller's package."""
    delegated = _slot_refresh_python(data_home, slot_id, platform_kind)
    if delegated is None:
        return None
    slot_dir, slot_py = delegated
    res = _run_delegated_host_script(
        slot_id=slot_id,
        slot_dir=slot_dir,
        slot_py=slot_py,
        code=_SLOT_INSTALL_HOSTS_CODE,
        request_payload={
            "host_ids": list(host_ids),
            "shim_path": str(shim_path),
            "signed_python": str(signed_python),
            "surface": surface,
            "platform_kind": platform_kind.value if platform_kind is not None else None,
            "remaining_s": deadline.remaining_s(),
        },
        deadline=deadline,
        timeout_event="INSTALL_HOST_REGISTRATION_TIMEOUT",
    )
    if res.registry_error is not None:
        return tuple(
            HostInstallReceipt(hid, OutcomeState.FAILED, (), False, res.registry_error)
            for hid in host_ids
        )
    return res.receipts


def _refresh_registered_hosts(
    *,
    data_home: Path,
    shim_path: Path,
    signed_python: Path,
    pending: PendingHostRefresh,
    platform_kind: PlatformKind | None = None,
    deadline: Deadline,
) -> HostRefreshResult:
    """Apply the recorded registration plans using the activated slot and retain only outstanding hosts."""
    delegated = _slot_refresh_python(data_home, pending.slot_id, platform_kind)
    if delegated is not None:
        slot_dir, slot_py = delegated
        return _run_delegated_host_script(
            slot_id=pending.slot_id,
            slot_dir=slot_dir,
            slot_py=slot_py,
            code=_SLOT_HOST_REFRESH_CODE,
            request_payload={
                "data_home": str(data_home),
                "shim_path": str(shim_path),
                "signed_python": str(signed_python),
                "slot_id": pending.slot_id,
                "channel_revision": pending.channel_revision,
                "targets": [{"host_id": t.host_id, "surface": t.surface} for t in pending.targets],
                "platform_kind": platform_kind.value if platform_kind is not None else None,
                "remaining_s": deadline.remaining_s(),
            },
            deadline=deadline,
            timeout_event="UPDATE_HOST_REFRESH_TIMEOUT",
        )

    from mindie_agent.install.hosts import get_host_installers, read_registered_surface

    drivers = get_host_installers(platform_kind=platform_kind)
    receipts: list[HostInstallReceipt] = []
    outstanding: list[_HostRefreshTarget] = []
    for target in pending.targets:
        hid, surface = target.host_id, target.surface
        if deadline.is_expired():
            receipt = HostInstallReceipt(hid, OutcomeState.UNKNOWN, (), False, "Host refresh deadline expired.")
        else:
            try:
                drv = drivers[hid]
                det = drv.detect()
                if surface is None:
                    surface = read_registered_surface(det, data_home=data_home, platform_kind=platform_kind)
                plan = drv.plan(det, shim_path=shim_path, signed_python=signed_python, surface=surface)
                receipt = drv.apply(plan, deadline=deadline)
            except TimeoutError as exc:
                record_degraded("UPDATE_HOST_REFRESH_TIMEOUT", f"{hid}: {exc}")
                receipt = HostInstallReceipt(hid, OutcomeState.UNKNOWN, (), False, str(exc))
            except (MindieCoreError, OSError, ValueError, KeyError) as exc:
                receipt = HostInstallReceipt(hid, OutcomeState.FAILED, (), False, str(exc))
        receipts.append(receipt)
        if receipt.outcome is not OutcomeState.SUCCEEDED or not receipt.verified or receipt.receipt_unconfirmed:
            outstanding.append(_HostRefreshTarget(hid, surface))

    path = _runtime_paths(data_home)[1] / pending.slot_id / _PENDING_HOST_REFRESH
    try:
        if outstanding:
            _write_pending_host_refresh(path, replace(pending, targets=tuple(outstanding)))
        else:
            path.unlink(missing_ok=True)
    except TimeoutError as exc:
        return HostRefreshResult(tuple(receipts), f"Updating pending host refresh timed out: {exc}")
    except OSError as exc:
        return HostRefreshResult(tuple(receipts), f"Could not update pending host refresh: {exc}")
    return HostRefreshResult(tuple(receipts))


def _write_pending_host_refresh(path: Path, pending: PendingHostRefresh) -> None:
    atomic_write_text(path, json.dumps(asdict(pending), indent=2) + "\n")


def _repair_host_refresh(
    *, data_home: Path, pointers: RuntimePointers, shim_path: Path, signed_python: Path,
    platform_kind: PlatformKind | None, deadline: Deadline,
) -> HostRefreshResult:
    assert pointers.current is not None
    pending = read_pending_host_refresh(data_home, pointers)
    if pending is None:
        pending = PendingHostRefresh(
            pointers.current, pointers.channel_revision, _capture_host_refresh(data_home, platform_kind),
        )
        if pending.targets:
            path = _runtime_paths(data_home)[1] / pending.slot_id / _PENDING_HOST_REFRESH
            _write_pending_host_refresh(path, pending)
    return _refresh_registered_hosts(
        data_home=data_home, shim_path=shim_path, signed_python=signed_python, pending=pending,
        platform_kind=platform_kind, deadline=deadline,
    )


def _with_host_refresh(result: UpdateApplyResult, refresh: HostRefreshResult | None) -> UpdateApplyResult:
    if refresh is None or refresh.ok:
        return replace(result, host_refresh=refresh)
    return replace(
        result,
        outcome=OutcomeState.FAILED,
        exit_code=ExitCode.RUNTIME_ERROR,
        error_code="UPDATE_HOST_REFRESH_FAILED",
        message=f"{result.message} Host refresh failed. " + "; ".join(refresh.issues),
        host_refresh=refresh,
    )


def _probe_active_slot_for_repair(
    runtimes_dir: Path,
    prior: RuntimePointers,
    *,
    cur_ver: str,
    probe_a_budget_s: float,
    platform_kind: PlatformKind | None,
) -> tuple[SlotInterpreterProbeResult | None, UpdateApplyResult | None]:
    """Verify the active slot's interpreter/package before `--repair` rewrites shims or hosts."""
    if not prior.current:
        return None, UpdateApplyResult(
            outcome=OutcomeState.FAILED,
            slot_id=None,
            previous_slot_id=prior.previous,
            version=cur_ver,
            channel_revision=prior.channel_revision,
            probe=None,
            gc=None,
            pointers=prior,
            exit_code=ExitCode.PRECONDITION_DENIED,
            error_code="PROBE_FAILED",
            message="Cannot repair in-place: pointers.json has no active current slot.",
            reportable=False,
        )
    active_slot_dir = runtimes_dir / prior.current
    interp = probe_slot_interpreter(
        active_slot_dir,
        budget_s=probe_a_budget_s,
        platform_kind=platform_kind,
        require_main_module=True,
    )
    if not interp.ok:
        failed_probe = ProbeResult(
            False,
            active_slot_dir,
            cur_ver,
            False,
            False,
            interp.elapsed_ms,
            interp.error_code or "PROBE_FAILED",
            interp.details,
        )
        return None, UpdateApplyResult(
            outcome=OutcomeState.FAILED,
            slot_id=prior.current,
            previous_slot_id=prior.previous,
            version=cur_ver,
            channel_revision=prior.channel_revision,
            probe=failed_probe,
            gc=None,
            pointers=prior,
            exit_code=ExitCode.PRECONDITION_DENIED,
            error_code="PROBE_FAILED",
            message=(
                f"Active slot {prior.current} failed pre-repair interpreter probe: {interp.details}. "
                "Re-run with --wheelhouse-dir, --channel-url, or `mindie update rollback`."
            ),
            reportable=False,
        )
    return interp, None


def apply_update(
    *,
    data_home: Path | None = None,
    cache_home: Path | None = None,
    config_home: Path | None = None,
    wheelhouse_dir: Path | str | None = None,
    channel_url: str | None = None,
    allow_file_url: bool = False,
    allow_same_version: bool = False,
    reuse_offline: bool = False,
    repair: bool = False,
    force: bool = False,
    refresh_hosts: bool = True,
    expected_version: str | None = None,
    channel_revision: int | None = None,
    signed_python: Path | None = None,
    probe_a_budget_s: float = 2.0,
    probe_b_budget_s: float = 3.0,
    deadline: Deadline | None = None,
    platform_kind: PlatformKind | None = None,
    bundle_dir: Path | str | None = None,
    corpora_source: Path | str | None = None,
    ca_bundle: Path | str | None = None,
    index_url: str | None = None,
    airgap: bool = False,
    no_uv: bool = False,
    skip_corpora: bool = False,
) -> UpdateApplyResult:
    """Build isolated candidate slot, run probe, atomically CAS switch pointers, ingest corpora, and GC <=2 slots."""
    base_data = resolve_data_home() if data_home is None else Path(data_home)
    base_data = base_data.expanduser().resolve()
    base_cache = resolve_effective_cache_home(data_home, cache_home=cache_home, prefer_explicit_data_home=True)
    if is_wsl_drvfs(base_data):
        raise DrvFSUnsupportedError(base_data, "drvfs")

    budget = deadline if deadline is not None else Deadline.from_timeout(300.0, cleanup_grace_s=5.0)
    _, runtimes_dir, trash_dir, _, _, update_lock_path = _runtime_paths(base_data)
    update_lock = try_singleflight_lock(update_lock_path)
    if update_lock is None:
        raise UpdateLockDeferred(update_lock_path, "Another mindie-agent update is in progress")

    effective_allow_same = allow_same_version or force or repair

    with update_lock:
        prior = read_pointers(base_data)
        if prior is None:
            _require_empty_slot_inventory(runtimes_dir)
        prior_current = prior.current if prior is not None else None
        cur_ver, cur_rev = _current_version_and_revision(base_data)

        # Pure in-place `--repair` with no external source: probe active slot before rewriting shims/hosts!
        if repair and wheelhouse_dir is None and bundle_dir is None and channel_url is None and prior is not None:
            _, repair_err = _probe_active_slot_for_repair(
                runtimes_dir,
                prior,
                cur_ver=cur_ver,
                probe_a_budget_s=probe_a_budget_s,
                platform_kind=platform_kind,
            )
            if repair_err is not None:
                return repair_err
            shim_res = write_shim_and_wrapper(
                data_home=base_data,
                signed_python=signed_python,
                platform_kind=platform_kind,
                config_home=config_home,
            )
            expose_posix_user_bin_symlinks(base_data, platform_kind=platform_kind)
            refreshed = (
                _repair_host_refresh(
                    data_home=base_data,
                    pointers=prior,
                    shim_path=shim_res.shim_path,
                    signed_python=shim_res.signed_python,
                    platform_kind=platform_kind,
                    deadline=budget,
                )
                if refresh_hosts
                else None
            )
            gc_report = gc_retired_slots(data_home=base_data, pointers=prior)
            return _with_host_refresh(UpdateApplyResult(
                outcome=OutcomeState.SUCCEEDED,
                slot_id=prior.current,
                previous_slot_id=prior.previous,
                version=cur_ver,
                channel_revision=cur_rev,
                probe=None,
                gc=gc_report,
                pointers=prior,
                exit_code=ExitCode.OK,
                message=f"Repaired shims for active slot {prior.current} (v{cur_ver}).",
            ), refreshed)

        with _win_safe_tempdir(prefix="mindie-update-") as tmp_root:
            target_version = expected_version
            target_revision = channel_revision if channel_revision is not None else (cur_rev + 1)
            corpora_archive: Path | None = Path(corpora_source) if corpora_source is not None else None
            corpora_sha: str | None = None
            checksums: dict[str, str] | None = None
            warn_missing_corpora = False

            if bundle_dir is not None:
                discovered = discover_offline_bundle(bundle_dir, require_corpora=not skip_corpora and corpora_archive is None)
                wheelhouse_dir = discovered["wheelhouse"]
                checksums = discovered["sha256sums"]
                if corpora_archive is None and discovered["corpora"] is not None:
                    corpora_archive = discovered["corpora"]
                    corpora_sha = discovered["corpora_sha256"]

            if wheelhouse_dir is not None:
                resolved_wh = resolve_wheelhouse_dir(wheelhouse_dir, tmp_root)
                if target_version is None:
                    target_version = detect_wheelhouse_version(resolved_wh)
                if corpora_archive is None and not skip_corpora:
                    sib_corp, sib_sha = discover_sibling_corpora(wheelhouse_dir)
                    if sib_corp is not None:
                        corpora_archive = sib_corp
                        corpora_sha = sib_sha
                    elif bundle_dir is None and os.environ.get("_MINDIE_NO_CORPORA_WARNED") != "1":
                        warn_missing_corpora = True
            else:
                url = resolve_channel_url(channel_url, config_home=config_home)
                channel, raw_json = fetch_release_channel(
                    url,
                    allow_file_url=allow_file_url,
                    deadline=budget,
                    ca_bundle=ca_bundle,
                    airgap=airgap,
                )
                write_cached_channel(
                    raw_json,
                    channel_url=url,
                    cached_at_epoch=time.time(),
                    cache_home=base_cache,
                    allow_file_url=allow_file_url,
                )
                if (
                    prior is not None
                    and not is_monotonic_upgrade(cur_ver, cur_rev, channel.version, channel.revision)
                    and not (effective_allow_same and _is_version_equal(cur_ver, channel.version))
                ):
                    refreshed = None
                    if repair:
                        _, repair_err = _probe_active_slot_for_repair(
                            runtimes_dir,
                            prior,
                            cur_ver=cur_ver,
                            probe_a_budget_s=probe_a_budget_s,
                            platform_kind=platform_kind,
                        )
                        if repair_err is not None:
                            return repair_err
                        shim_res = write_shim_and_wrapper(
                            data_home=base_data,
                            signed_python=signed_python,
                            platform_kind=platform_kind,
                            config_home=config_home,
                        )
                        expose_posix_user_bin_symlinks(base_data, platform_kind=platform_kind)
                        if refresh_hosts:
                            refreshed = _repair_host_refresh(
                                data_home=base_data,
                                pointers=prior,
                                shim_path=shim_res.shim_path,
                                signed_python=shim_res.signed_python,
                                platform_kind=platform_kind,
                                deadline=budget,
                            )
                    return _with_host_refresh(UpdateApplyResult(
                        outcome=OutcomeState.SUCCEEDED,
                        slot_id=prior.current,
                        previous_slot_id=prior.previous,
                        version=cur_ver,
                        channel_revision=cur_rev,
                        probe=None,
                        gc=gc_retired_slots(data_home=base_data, pointers=prior),
                        pointers=prior,
                        exit_code=ExitCode.OK,
                        message=(
                            f"Already up to date (current={cur_ver} rev={cur_rev}, "
                            f"channel={channel.version} rev={channel.revision})."
                        ),
                    ), refreshed)
                dl = download_channel_wheelhouse(
                    channel,
                    tmp_root / "dl",
                    allow_file_url=allow_file_url,
                    deadline=budget,
                    ca_bundle=ca_bundle,
                    airgap=airgap,
                )
                resolved_wh = resolve_wheelhouse_dir(dl.path, tmp_root)
                target_version = channel.version
                target_revision = channel.revision
                if corpora_archive is None and not skip_corpora:
                    dl_corp = download_channel_corpora(
                        channel,
                        tmp_root / "dl",
                        allow_file_url=allow_file_url,
                        deadline=budget,
                        ca_bundle=ca_bundle,
                        airgap=airgap,
                    )
                    corpora_archive = dl_corp.path
                    corpora_sha = channel.corpora.bundle_sha256

            python = resolve_signed_python(preferred=signed_python, platform_kind=platform_kind)
            wheel_set = _wheel_set(resolved_wh, wheelhouse_dir, python, budget, platform_kind, checksums)
            if prior is not None and wheelhouse_dir is not None and (
                reuse_offline or (not (force or repair) and _is_version_equal(cur_ver, target_version))
            ):
                active = runtimes_dir / prior.current
                try:
                    ready = _read_slot_ready_marker(active)
                except TimeoutError:
                    raise
                except (OSError, ValueError) as exc:
                    raise PreconditionError(
                        "WHEEL_SET_CHANGED", f"Cannot read the active slot's .ready metadata: {exc}",
                        "Use --repair or reinstall with --upgrade to replace the active generation.",
                    ) from exc
                matches = (
                    ready is not None and ready.get("schema") == "mindie-slot-ready/1"
                    and all(ready.get(key) == value for key, value in asdict(wheel_set).items())
                )
                if matches and not reuse_offline and _validate_slot_ready_marker(active)[0]:
                    if corpora_source is not None and not skip_corpora:
                        ingest_corpora_archive(corpora_source, data_home=base_data)
                    return UpdateApplyResult(
                        outcome=OutcomeState.SUCCEEDED, slot_id=prior.current, previous_slot_id=prior.previous,
                        version=cur_ver, channel_revision=cur_rev, probe=None, gc=None, pointers=prior,
                        message=f"Already up to date (current={cur_ver} rev={cur_rev}, identical offline wheels).",
                    )
                if reuse_offline and not matches:
                    raise PreconditionError(
                        "WHEEL_SET_CHANGED",
                        "The supplied wheel set does not match the active slot's recorded platform, Python ABI and digest.",
                        "Re-run install with --upgrade to explicitly replace the active generation.",
                    )

            if (
                not reuse_offline
                and prior is not None
                and not is_monotonic_upgrade(cur_ver, cur_rev, target_version, target_revision)
                and not ((effective_allow_same or wheelhouse_dir is not None) and _is_version_equal(cur_ver, target_version))
            ):
                return UpdateApplyResult(
                    outcome=OutcomeState.FAILED,
                    slot_id=prior.current,
                    previous_slot_id=prior.previous,
                    version=target_version,
                    channel_revision=target_revision,
                    probe=None,
                    gc=None,
                    pointers=prior,
                    exit_code=ExitCode.PRECONDITION_DENIED,
                    error_code="DOWNGRADE_FORBIDDEN",
                    message=(
                        f"Refusing non-monotonic downgrade from {cur_ver} (rev {cur_rev}) "
                        f"to {target_version} (rev {target_revision}); use `update rollback`."
                    ),
                    reportable=False,
                )

            if reuse_offline and prior is not None and prior.current:
                active = runtimes_dir / prior.current
                interp, repair_err = _probe_active_slot_for_repair(
                    runtimes_dir, prior, cur_ver=cur_ver, probe_a_budget_s=probe_a_budget_s,
                    platform_kind=platform_kind,
                )
                if repair_err is not None:
                    return replace(repair_err, message=f"{repair_err.message} Reinstall with --upgrade to replace it.")
                assert interp is not None
                if corpora_source is not None and not skip_corpora:
                    ingest_corpora_archive(corpora_source, data_home=base_data)
                if warn_missing_corpora:
                    _warn_if_no_bundled_corpora(active)
                write_shim_and_wrapper(
                    data_home=base_data, signed_python=python, platform_kind=platform_kind, config_home=config_home,
                )
                expose_posix_user_bin_symlinks(base_data, platform_kind=platform_kind)
                return UpdateApplyResult(
                    outcome=OutcomeState.SUCCEEDED, slot_id=prior.current, previous_slot_id=prior.previous,
                    version=interp.detected_version, channel_revision=cur_rev, probe=None, gc=None, pointers=prior,
                    message=f"Reused active local runtime slot {prior.current} (v{interp.detected_version}).",
                )

            slot_id, slot_dir = build_candidate_slot(
                data_home=base_data,
                wheelhouse_dir=resolved_wh,
                version=target_version,
                signed_python=python,
                deadline=budget,
                platform_kind=platform_kind,
                ca_bundle=ca_bundle,
                index_url=index_url,
                no_uv=no_uv,
                airgap=airgap,
                wheel_set=wheel_set,
            )

            staged_corpora: _StagedCorpora | None = None
            if corpora_archive is not None and not skip_corpora:
                try:
                    staged_corpora = _stage_corpora_archive(
                        corpora_archive,
                        data_home=base_data,
                        expected_sha256=corpora_sha,
                    )
                except BaseException:
                    if slot_dir.exists():
                        retire_to_trash(slot_dir, trash_dir)
                        sweep_trash(trash_dir)
                    raise

        activated = False
        pending: PendingHostRefresh | None = None
        try:
            probe = probe_candidate_slot(
                slot_dir,
                expected_version=target_version,
                probe_a_budget_s=probe_a_budget_s,
                probe_b_budget_s=probe_b_budget_s,
                platform_kind=platform_kind,
            )
            if not probe.ok:
                retire_to_trash(slot_dir, trash_dir)
                _discard_staged_corpora(staged_corpora)
                sweep_trash(trash_dir)
                return UpdateApplyResult(
                    outcome=OutcomeState.FAILED,
                    slot_id=slot_id,
                    previous_slot_id=prior_current,
                    version=target_version,
                    channel_revision=target_revision,
                    probe=probe,
                    gc=None,
                    pointers=prior,
                    exit_code=ExitCode.RUNTIME_ERROR,
                    error_code="PROBE_FAILED",
                    message=f"Candidate slot {slot_id} failed pre-switch probe: {probe.details}",
                    reportable=False,
                )

            if warn_missing_corpora:
                _warn_if_no_bundled_corpora(slot_dir)
            shim_res = write_shim_and_wrapper(
                data_home=base_data,
                signed_python=signed_python,
                platform_kind=platform_kind,
                config_home=config_home,
            )
            expose_posix_user_bin_symlinks(base_data, platform_kind=platform_kind)
            if refresh_hosts:
                targets = {target.host_id: target for target in _capture_host_refresh(base_data, platform_kind)}
                prior_pending = read_pending_host_refresh(base_data, prior)
                if prior_pending is not None:
                    for target in prior_pending.targets:
                        if target.surface is not None or target.host_id not in targets:
                            targets[target.host_id] = target
                if targets:
                    pending = PendingHostRefresh(slot_id, target_revision, tuple(targets.values()))
                    _write_pending_host_refresh(slot_dir / _PENDING_HOST_REFRESH, pending)
            new_pointers = cas_switch_pointers(
                data_home=base_data,
                new_current=slot_id,
                channel_revision=target_revision,
                expected_current=prior_current,
                deadline=budget,
            )
            activated = True
        except BaseException:
            if not activated:
                if slot_dir.exists():
                    retire_to_trash(slot_dir, trash_dir)
                _discard_staged_corpora(staged_corpora)
                sweep_trash(trash_dir)
            raise

        if staged_corpora is not None:
            _publish_staged_corpora(staged_corpora)
        refreshed = HostRefreshResult() if refresh_hosts else None
        if pending is not None:
            refreshed = _refresh_registered_hosts(
                data_home=base_data,
                pending=pending,
                shim_path=shim_res.shim_path,
                signed_python=shim_res.signed_python,
                platform_kind=platform_kind,
                deadline=budget,
            )
        post_gc_report: GcReport | None = None
        try:
            post_gc_report = gc_retired_slots(data_home=base_data, pointers=new_pointers)
        except Exception as exc:
            record_degraded("UPDATE_POST_SWITCH_GC_FAILED", f"{type(exc).__name__}: {exc}")
        return _with_host_refresh(UpdateApplyResult(
            outcome=OutcomeState.SUCCEEDED,
            slot_id=new_pointers.current,
            previous_slot_id=new_pointers.previous,
            version=target_version,
            channel_revision=new_pointers.channel_revision,
            probe=probe,
            gc=post_gc_report,
            pointers=new_pointers,
            exit_code=ExitCode.OK,
            message=f"Switched active runtime to {slot_id} (v{target_version}).",
            runtime_switch=EffectState.COMPLETED,
        ), refreshed)


def rollback_pointers(
    *,
    data_home: Path | None = None,
    deadline: Deadline | None = None,
    platform_kind: PlatformKind | None = None,
) -> RollbackResult:
    """Explicitly roll `runtime/pointers.json` back from `current` to `previous`."""
    base = resolve_data_home() if data_home is None else Path(data_home)
    if is_wsl_drvfs(base):
        raise DrvFSUnsupportedError(base, "drvfs")

    budget = deadline if deadline is not None else Deadline.from_timeout(30.0, cleanup_grace_s=5.0)
    _, runtimes_dir, trash_dir, pointers_path, pointers_lock_path, update_lock_path = _runtime_paths(base)
    update_lock = try_singleflight_lock(update_lock_path)
    if update_lock is None:
        raise UpdateLockDeferred(update_lock_path, "Another mindie-agent update is in progress")

    with update_lock, FileLock(pointers_lock_path, deadline=budget):
        prior = read_pointers(base, strict=True)
        if prior is None or not prior.previous:
            return RollbackResult(
                outcome=OutcomeState.FAILED,
                current_slot_id=prior.current if prior else None,
                previous_slot_id=None,
                pointers=prior,
                exit_code=ExitCode.PRECONDITION_DENIED,
                error_code="ROLLBACK_UNAVAILABLE",
                message="No previous generation slot is available for rollback.",
            )
        prev_slot = prior.previous
        prev_py = slot_python_path(runtimes_dir / prev_slot, platform_kind=platform_kind)
        if not prev_py.is_file():
            return RollbackResult(
                outcome=OutcomeState.FAILED,
                current_slot_id=prior.current,
                previous_slot_id=prev_slot,
                pointers=prior,
                exit_code=ExitCode.PRECONDITION_DENIED,
                error_code="ROLLBACK_SLOT_BROKEN",
                message=f"Previous generation slot is missing its Python runtime: {prev_slot}",
            )
        swapped = RuntimePointers(
            current=prev_slot,
            previous=prior.current,
            channel_revision=prior.channel_revision,
            updated_at=_utc_now_iso(),
        )
        atomic_write_text(pointers_path, json.dumps(asdict(swapped), indent=2) + "\n")
        try:
            _gc_retired_slots_locked(base, runtimes_dir, trash_dir, swapped)
        except Exception as exc:
            record_degraded("ROLLBACK_POST_SWITCH_GC_FAILED", f"{type(exc).__name__}: {exc}")
        return RollbackResult(
            outcome=OutcomeState.SUCCEEDED,
            current_slot_id=swapped.current,
            previous_slot_id=swapped.previous,
            pointers=swapped,
            exit_code=ExitCode.OK,
            message=f"Rolled back active runtime from {prior.current} to {swapped.current}.",
        )
