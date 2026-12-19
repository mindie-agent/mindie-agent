# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Offline redacted bundle export (`diag bundle`), orphan-FD-safe prune (`diag prune`),
and strictly zero-disk-write unified health inspection (`doctor` / `diag status`).

[Role] Implements SRS-DIAG-F07 (4-step c62c1a6 orphan-FD-safe retention prune),
SRS-DIAG-F10 (<=1 MiB dual-mode redacted offline support bundle), and
SRS-DIAG-F11 (0-disk-write `mindie-doctor/1` health report + <=150ms tail snapshot).
[Invariants]
- `doctor` and `diag status` perform ZERO disk writes (no mkdir, no open('w'),
  no SQLite DB/WAL/SHM creation, no lock file creation).
- `diag bundle` strictly bounds files (<=128), input (<=8 MiB), events (<=1,000),
  and output (<=1 MiB), projecting ring records and rejecting residual private data
  before delivering JSON or a gzip-compressed tar archive.
- `diag prune` enforces the 4-step POSIX orphan-FD safety gate (300s mtime grace,
  active slot .ring.lock protection, PID liveness via core.process.pid_is_alive
  with zero raw kill-zero, and POSIX non-blocking flock probe) before any unlink.
- All I/O handlers check `except TimeoutError: raise` before `except OSError:`.
[Timeouts & Locks] Local doctor 5.0s (read-only gh hosts.yml check, local_snapshot <=150ms);
remote doctor 15.0s (5.0s local + 8.0s SSH + 2.0s grace); prune honors --budget-sec.
[Side-Effect Policy] Zero side effects on import; doctor/status are strictly read-only.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import re
import stat
import sys
import tarfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, cast

from mindie_agent.core.consent import ConsentDecision, ConsentState, ConsentTier, read_consent
from mindie_agent.core.io import atomic_write_bytes, read_bounded_fd
from mindie_agent.core.locks import try_acquire_existing_file_lock
from mindie_agent.core.observability import record_degraded
from mindie_agent.core.outcome import Deadline, MindieCoreError, OutcomeState, StateCorruptError
from mindie_agent.core.platform import (
    PlatformKind,
    current_platform,
    is_subpath,
    resolve_config_home,
    resolve_data_home,
    resolve_diagnostics_root,
    resolve_machines_path,
    resolve_reporter_db_path,
    which_native,
)
from mindie_agent.core.process import ProcessSpec, ProcessStartSignature, pid_is_alive, run_owned
from mindie_agent.core.redact import has_redaction_findings
from mindie_agent.core.runtime import (
    RuntimeVersionInfo,
    loaded_version,
    platform_abi_key,
    runtime_version_info,
)
from mindie_agent.diagnostics.api import (
    BundleFormat,
    BundleReceipt,
    DoctorCheckItem,
    DoctorReport,
    DoctorSeverity,
    PruneReceipt,
    RecentFailureItem,
    ReportingEligibility,
)
from mindie_agent.diagnostics.classifier import NEVER_REPORTABLE_CATEGORIES
from mindie_agent.diagnostics.context import strip_context_for_public_issue
from mindie_agent.diagnostics.outbox import Outbox
from mindie_agent.diagnostics.ring import (
    DIAGNOSTIC_MASK,
    ENTRY_MAX_BYTES,
    RING_LOCK_FILENAME,
    has_diagnostic_leaks,
    incident_from_dict,
    project_diagnostic_record,
    redact_diagnostic_basename,
    redact_diagnostic_text,
)
from mindie_agent.remote.api import RemoteError, TargetSpec
from mindie_agent.remote.auth import load_auth_profile_for_target
from mindie_agent.remote.ssh_pool import build_ssh_argv, render_shell_ssh_cmd
from mindie_agent.remote.target import target_from_machine_entry

__all__ = (
    "BUNDLE_MAX_ATTACHMENTS",
    "BUNDLE_MAX_ATTACHMENT_BYTES",
    "BUNDLE_MAX_EVENTS",
    "BUNDLE_MAX_FILES",
    "BUNDLE_MAX_INPUT_BYTES",
    "BUNDLE_MAX_OUTPUT_BYTES",
    "BUNDLE_SCHEMA",
    "DOCTOR_LOCAL_TIMEOUT_S",
    "DOCTOR_REMOTE_TIMEOUT_S",
    "DOCTOR_SCHEMA",
    "PRUNE_MAX_AGE_SECONDS",
    "PRUNE_MAX_SCAN_DIRS",
    "PRUNE_MAX_SCAN_FILES",
    "PRUNE_MAX_TOTAL_BYTES",
    "PRUNE_MAX_TOTAL_FILES",
    "PRUNE_RECENT_GRACE_SECONDS",
    "SNAPSHOT_MAX_FILES",
    "SNAPSHOT_MAX_ITEMS",
    "SNAPSHOT_TAIL_BYTES",
    "SNAPSHOT_TIMEOUT_S",
    "SUPPORTED_HOSTS",
    "BundleRedactionError",
    "build_bundle",
    "create_bundle",
    "export_issue_event",
    "export_public_event",
    "has_redaction_findings",
    "local_snapshot",
    "prune_diagnostics",
    "run_diag_status",
    "run_doctor",
)

BUNDLE_SCHEMA: Literal["mindie-diag-bundle/2"] = "mindie-diag-bundle/2"
DOCTOR_SCHEMA: Literal["mindie-doctor/1"] = "mindie-doctor/1"

BUNDLE_MAX_ATTACHMENTS = 16
BUNDLE_MAX_ATTACHMENT_BYTES = 256 * 1024
BUNDLE_MAX_FILES = 128
BUNDLE_MAX_INPUT_BYTES = 8 * 1024 * 1024
BUNDLE_MAX_EVENTS = 1000
BUNDLE_MAX_OUTPUT_BYTES = 1 * 1024 * 1024

PRUNE_MAX_AGE_SECONDS = 7.0 * 24.0 * 3600.0
PRUNE_MAX_TOTAL_BYTES = 128 * 1024 * 1024
PRUNE_MAX_TOTAL_FILES = 512
PRUNE_MAX_SCAN_FILES = 16_384
PRUNE_MAX_SCAN_DIRS = 4_096
PRUNE_RECENT_GRACE_SECONDS = 300.0

DOCTOR_LOCAL_TIMEOUT_S = 5.0
DOCTOR_REMOTE_TIMEOUT_S = 15.0
_GH_HOSTS_MAX_BYTES = 64 * 1024
DOCTOR_REMOTE_SSH_TIMEOUT_S = 8.0
SNAPSHOT_TIMEOUT_S = 0.150
SNAPSHOT_MAX_SCAN_ENTRIES = 256
SNAPSHOT_MAX_FILES = 128
SNAPSHOT_TAIL_BYTES = 1024 * 1024
SNAPSHOT_MAX_READ_BYTES = 8 * 1024 * 1024
SNAPSHOT_MAX_ITEMS = 5

SUPPORTED_HOSTS: tuple[str, ...] = ("codex", "cc", "agy", "dsh", "kimi", "wb", "oc", "omp", "zcode")

_PUBLIC_EVENT_ALLOWLIST: frozenset[str] = frozenset(
    {
        "schema",
        "incident_id",
        "component",
        "operation",
        "status",
        "timestamp_utc",
        "classification",
        "evidence",
        "correlation",
        "pid",
        "component_version",
        "git_commit",
        "attributes",
    }
)
_ACTIVE_SLOT_NAMES: frozenset[str] = frozenset(
    {"slot-0.jsonl", "reportable-0.jsonl", "trace-0.jsonl"}
)
_PID_SIG_RE = re.compile(r"-p(\d+)-s([A-Za-z0-9._:-]+)-")
_PID_ONLY_RE = re.compile(r"-p(\d+)-")
_REMOTE_PROBE_CMD = "uname -srm; npu-smi info -l"

RemoteProbeFn = Callable[[str, Mapping[str, object], Deadline], tuple[bool, str]]


class BundleRedactionError(RuntimeError):
    """Fail-fast error raised if assembled support bundle still matches redaction rules."""

    category = "permission"
    code = "bundle_redaction_blocked"
    error_code = "BUNDLE_REDACTION_BLOCKED"
    reportable = False


def _open_readonly_nofollow(path: Path) -> int | None:
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        fd = os.open(str(path), flags)
    except TimeoutError:
        raise
    except OSError as exc:
        record_degraded("log_open_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            os.close(fd)
            return None
        return fd
    except TimeoutError:
        _close_quiet(fd)
        raise
    except OSError:
        _close_quiet(fd)
        return None


def _close_quiet(fd: int) -> None:
    try:
        os.close(fd)
    except TimeoutError:
        raise
    except OSError as exc:
        record_degraded("log_fd_close_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
        return


def _project_bundle_event(
    rec: Mapping[str, object], *, required_fields: frozenset[str],
) -> dict[str, object] | None:
    if not isinstance(rec, Mapping) or rec.get("schema") != "mindie.diag.event/2":
        return None
    if not required_fields.issubset(rec):
        return None
    return project_diagnostic_record({key: rec[key] for key in _PUBLIC_EVENT_ALLOWLIST if key in rec})


def export_public_event(rec: Mapping[str, object]) -> dict[str, object] | None:
    """Project a local diagnostic record strictly onto the public-bundle field allowlist."""
    return _project_bundle_event(rec, required_fields=frozenset({"incident_id", "component", "operation"}))


_ISSUE_CORRELATION_FIELD = re.compile(r"(?:trace|span|op(?:eration)?|session|incident)[_ -]?id", re.I)
_ISSUE_CORRELATION_TEXT = re.compile(
    rf"""(?i)(?P<label>\b{_ISSUE_CORRELATION_FIELD.pattern}["']?[ \t]*[:=][ \t]*)"""
    r"""(?:"(?:\\[^\r\n]|[^"\\\r\n])*"|'(?:\\[^\r\n]|[^'\\\r\n])*'|[a-z0-9_./+:@-]+)"""
    r"""|(?<![a-f0-9])[a-f0-9]{32}(?![a-f0-9])"""
)


def _mask_issue_correlation(match: re.Match[str]) -> str:
    label = match["label"] or ""
    value_start = match[0][len(label)]
    quote = value_start if value_start in "\"'" else ""
    return f"{label}{quote}[REDACTED:LOCAL_CONTEXT]{quote}"


def _strip_issue_correlations(value: object, *, attributes: bool = False) -> object:
    """Remove correlation fields and tokens from both structured data and log text."""
    match value:
        case Mapping():
            return {
                cast(str, _strip_issue_correlations(key)): _strip_issue_correlations(
                    child, attributes=key == "attributes"
                )
                for key, child in value.items()
                if not _ISSUE_CORRELATION_FIELD.fullmatch(key)
            }
        case list() | tuple():
            cleaned = []
            for item in value:
                match item:
                    case [str() as key, _] if attributes and _ISSUE_CORRELATION_FIELD.fullmatch(key):
                        continue
                cleaned.append(_strip_issue_correlations(item))
            return cleaned
        case str():
            return _ISSUE_CORRELATION_TEXT.sub(_mask_issue_correlation, value)
        case _:
            return value


def _project_issue_context(record: Mapping[str, object]) -> dict[str, object]:
    return strip_context_for_public_issue(cast(dict[str, object], _strip_issue_correlations(record)))


def export_issue_event(rec: Mapping[str, object]) -> dict[str, object] | None:
    """Project a ring or queued issue record, removing local identifiers and timestamps."""
    public = _project_bundle_event(rec, required_fields=frozenset({"component", "operation"}))
    if public is None:
        return None
    return _project_issue_context(public)


def _iter_log_jsonl_files(
    logs_root: Path,
    *,
    max_files: int,
    include_reportable: bool = False,
) -> list[tuple[Path, int, int]]:
    """Collect (path, mtime_ns, size) under logs_root without following directory symlinks."""
    if not logs_root.exists():
        return []
    found: list[tuple[Path, int, int]] = []
    dirs_to_visit: list[Path] = [logs_root]
    visited_dirs = 0

    while dirs_to_visit and len(found) < max_files and visited_dirs < 512:
        current = dirs_to_visit.pop()
        visited_dirs += 1
        try:
            with os.scandir(current) as it:
                for entry in it:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            dirs_to_visit.append(Path(entry.path))
                            continue
                        if not entry.name.endswith(".jsonl"):
                            continue
                        if entry.name.startswith("trace-"):
                            continue
                        if not include_reportable and entry.name.startswith("reportable-"):
                            continue
                        if entry.is_symlink():
                            continue
                        st = entry.stat(follow_symlinks=False)
                        if not stat.S_ISREG(st.st_mode):
                            continue
                        found.append((Path(entry.path), st.st_mtime_ns, st.st_size))
                        if len(found) >= max_files:
                            break
                    except TimeoutError:
                        raise
                    except OSError as exc:
                        record_degraded("log_entry_probe_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
                        continue
        except TimeoutError:
            raise
        except OSError as exc:
            record_degraded("log_directory_scan_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
            continue

    found.sort(key=lambda item: item[1], reverse=True)
    return found


def _read_bundle_input(raw_path: Path | str, *, max_bytes: int, label: str) -> tuple[Path, bytes]:
    """Read a bounded regular file and keep its local path out of errors."""
    try:
        path = Path(raw_path).expanduser()
        if path.is_symlink():
            raise ValueError(f"Refusing to read symlink for {label}")
        fd = _open_readonly_nofollow(path)
        if fd is None:
            raise ValueError(f"Unable to open a regular file for {label}")
        try:
            return path, read_bounded_fd(fd, max_bytes + 1)
        finally:
            _close_quiet(fd)
    except TimeoutError:
        raise
    except (OSError, RuntimeError):
        raise ValueError(f"Unable to read file for {label}") from None


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


_RAW_DUMP_SUFFIXES: frozenset[str] = frozenset(
    {
        ".npu-rep",
        ".bin",
        ".elf",
        ".so",
        ".o",
        ".dump",
        ".om",
        ".cce",
        ".db",
        ".sqlite",
        ".sqlite3",
        ".npy",
        ".npz",
        ".pt",
        ".pth",
        ".tar",
        ".gz",
        ".tgz",
        ".zip",
        ".core",
    }
)
_RAW_DUMP_NAME_RE = re.compile(
    r"^(?:exception_info(?:\.|$)|aicore_dump|aiv_dump|device_dump|asys_output_|core\.)",
    re.IGNORECASE,
)
_RAW_DUMP_DIR_NAMES: frozenset[str] = frozenset({"data-dump", "data_dump", "aicore_error", "extra-info"})
_RAW_DUMP_CONTENT_RE = re.compile(
    r"(?:Begin\s+to\s+dump\s+callback\s+exception|"
    r"exception\s+info\s+dump\s+args\s+data|"
    r"AICORE_ERR_OCCUR_OST|"
    r"The\s+extend\s+info:\s*errcode\s*:|"
    r"\b(?:ifu|ccu|biu|mte|cube|vec|sc|su|l1)\s+error\s+info\s*:|"
    r"\baicore_error_code\s*[:=]|"
    r"={5}\s*npu_check\s+summary\s*={5}|"
    r"={5,}\s*NPU-CHECK\b)",
    re.IGNORECASE,
)


def _reject_raw_business_or_device_dump(path: Path, raw: bytes, *, label: str) -> None:
    """Enforce Plan §1 boundary #2: ``mindie diag`` NEVER parses raw business or device dumps."""
    suffix = path.suffix.lower()
    if suffix in _RAW_DUMP_SUFFIXES:
        raise ValueError(
            f"mindie diag refuses raw business/device dump file ({suffix}) for {label}; "
            "inspect raw dumps with 'mindie dbg exception' or 'mindie dbg triage' and attach only sanitized summaries"
        )
    if _RAW_DUMP_NAME_RE.match(path.name) or any(part.lower() in _RAW_DUMP_DIR_NAMES for part in path.parts):
        raise ValueError(
            f"mindie diag refuses raw business/device dump artifact for {label}; "
            "inspect raw dumps with 'mindie dbg exception' or 'mindie dbg triage' and attach only sanitized summaries"
        )
    head = raw[:8192]
    is_safetensors_binary = (
        len(head) >= 10
        and head[8:9] == b"{"
        and 2 <= int.from_bytes(head[:8], "little") <= 100_000_000
    )
    if (
        head.startswith((b"\x7fELF", b"\x1f\x8b", b"PK\x03\x04", b"SQLite format 3\x00"))
        or (len(head) >= 265 and head[257:262] == b"ustar")
        or is_safetensors_binary
        or b"\x00" in head
    ):
        raise ValueError(
            f"mindie diag refuses binary/raw device dump payload for {label}; "
            "inspect raw dumps with 'mindie dbg exception' or 'mindie dbg triage' and attach only sanitized summaries"
        )
    sample_text = raw[:65536].decode("utf-8", errors="replace")
    if _RAW_DUMP_CONTENT_RE.search(sample_text):
        raise ValueError(
            f"mindie diag refuses raw Ascend device exception/register dump text for {label}; "
            "run 'mindie dbg exception' or 'mindie dbg triage' and pass only sanitized summaries or incident IDs"
        )


def _load_redacted_attachment(
    raw_path: Path | str,
    *,
    mode: Literal["public", "issue"],
    max_bytes: int,
) -> dict[str, object]:
    path, raw = _read_bundle_input(raw_path, max_bytes=max_bytes, label="--file/--include-file")
    _reject_raw_business_or_device_dump(path, raw, label="--file/--include-file")
    # Discard a partial last line before projection so no identifier is split at the read cap.
    truncated = len(raw) > max_bytes
    if truncated:
        raw = raw[:raw.rfind(b"\n", 0, max_bytes) + 1]
    decoded = raw.decode("utf-8", errors="replace").replace("\r\n", "\n")
    content = redact_diagnostic_text(decoded)
    name = redact_diagnostic_basename(path.name)
    entry: dict[str, object] = {
        "name": name,
        "bytes_read": len(raw),
        "truncated": truncated,
        "redactions_applied": int(content != decoded) + int(name != path.name),
        "content": content,
    }
    if mode == "public":
        entry["source_path"] = DIAGNOSTIC_MASK
    else:
        entry = _project_issue_context(entry)
        content = cast(str, entry["content"])
        entry["redactions_applied"] = int(content != decoded) + int(entry["name"] != path.name)
    if len(_json_bytes(entry)) > max_bytes:
        entry["truncated"] = True
        left, right = 0, len(content)
        while left < right:
            mid = (left + right + 1) // 2
            entry["content"] = content[:mid]
            if len(_json_bytes(entry)) <= max_bytes:
                left = mid
            else:
                right = mid - 1
        entry["content"] = content[:left]
    if len(_json_bytes(entry)) > max_bytes:
        raise ValueError("Attachment metadata exceeds the output byte budget")
    return entry


def _load_redacted_triage_input(
    raw_spec: Path | str,
    *,
    mode: Literal["public", "issue"],
    max_bytes: int,
) -> dict[str, object]:
    spec = str(raw_spec)
    if spec == "-":
        if sys.stdin is None:
            raise ValueError("Cannot read --from-triage because stdin is unavailable")
        raw_text = sys.stdin.read(max_bytes + 1)
        label = "<stdin>"
    elif isinstance(raw_spec, str) and spec.lstrip().startswith("{"):
        raw_text = spec
        label = "<inline>"
    else:
        path, raw = _read_bundle_input(raw_spec, max_bytes=max_bytes, label="--from-triage")
        _reject_raw_business_or_device_dump(path, raw, label="--from-triage")
        if len(raw) > max_bytes:
            raise ValueError("--from-triage input exceeds the attachment byte budget")
        raw_text = raw.decode("utf-8", errors="replace")
        label = redact_diagnostic_basename(path.name)
    if len(raw_text.encode("utf-8")) > max_bytes:
        raise ValueError("--from-triage input exceeds the attachment byte budget")
    if "\x00" in raw_text[:8192] or _RAW_DUMP_CONTENT_RE.search(raw_text[:65536]):
        raise ValueError(
            "mindie diag refuses raw Ascend device exception/register dump text for --from-triage; "
            "run 'mindie dbg exception' or 'mindie dbg triage' and pass only sanitized summaries or incident IDs"
        )

    try:
        parsed = json.loads(raw_text)
    except (json.JSONDecodeError, RecursionError):
        raise ValueError("Invalid JSON in --from-triage") from None
    if isinstance(parsed, dict) and parsed.get("schema") == "mindie.result/1":
        if parsed.get("spill") is not None:
            raise ValueError("--from-triage received a spilled result. Pass the file identified by spill.path.")
        parsed = parsed.get("payload")
    if not isinstance(parsed, dict) or parsed.get("schema") != "mindie-triage/2":
        raise ValueError("--from-triage JSON must be a mindie-triage/2 report")

    try:
        report = project_diagnostic_record(parsed, keep_source_basename=mode == "issue")
        entry = {"source": label, "redactions_applied": int(report != parsed), "report": report}
        if mode == "issue":
            entry = _project_issue_context(entry)
            issue_report = cast(dict[str, object], entry["report"])
            issue_report.pop("proc_audit", None)
            issue_report.pop("peak_rss_kib", None)
    except RecursionError:
        raise ValueError("--from-triage report exceeds the nesting limit") from None
    if len(_json_bytes(entry)) > max_bytes:
        raise ValueError("Projected --from-triage report exceeds the attachment byte budget")
    return entry


def _bundle_destination(
    output_path: Path | str | None, bundle_format: BundleFormat | None,
) -> tuple[Path | None, bool, BundleFormat]:
    if bundle_format not in (None, "json", "tar.gz"):
        raise ValueError("Unsupported bundle format")
    if output_path is None:
        if bundle_format == "tar.gz":
            raise ValueError("The tar.gz bundle format requires --output")
        return None, False, "json"

    try:
        path = Path(output_path).expanduser()
    except RuntimeError:
        raise ValueError("Unable to expand the bundle output path") from None
    if path.is_dir() or str(output_path).endswith(("/", "\\")):
        return path, True, bundle_format or "json"
    inferred: BundleFormat = "tar.gz" if path.name.endswith(".tar.gz") else "json"
    if not path.name.endswith(f".{inferred}") or bundle_format not in (None, inferred):
        raise ValueError("Bundle format and output extension must match (.json or .tar.gz)")
    return path, False, inferred


def _encode_bundle_archive(payload: bytes) -> bytes:
    output = io.BytesIO()
    with (
        gzip.GzipFile(filename="", mode="wb", fileobj=output, mtime=0) as compressed,
        tarfile.open(fileobj=compressed, mode="w", format=tarfile.USTAR_FORMAT) as archive,
    ):
        info = tarfile.TarInfo("bundle.json")
        info.mode = 0o600
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    return output.getvalue()


def _verify_bundle_delivery(delivered: bytes, bundle_format: BundleFormat, byte_cap: int) -> None:
    """Read the exact bytes to be delivered, including the unpacked archive member."""
    payload = delivered
    try:
        if bundle_format == "tar.gz":
            with tarfile.open(fileobj=io.BytesIO(delivered), mode="r:gz") as archive:
                member = archive.next()
                if member is None or not member.isreg() or member.name != "bundle.json":
                    raise BundleRedactionError("Diagnostic archive has an invalid member")
                metadata = (member.uid, member.gid, member.uname, member.gname, member.mtime)
                if metadata != (0, 0, "", "", 0) or member.pax_headers:
                    raise BundleRedactionError("Diagnostic archive has non-neutral metadata")
                if not 0 < member.size <= byte_cap:
                    raise BundleRedactionError("Unpacked bundle exceeds the output byte budget")
                content = archive.extractfile(member)
                if content is None:
                    raise BundleRedactionError("Diagnostic archive member is unreadable")
                with content:
                    payload = content.read()
                if archive.next() is not None:
                    raise BundleRedactionError("Diagnostic archive has extra members")
        bundle = json.loads(payload)
    except (tarfile.TarError, EOFError, ValueError, RecursionError):
        raise BundleRedactionError("Assembled support bundle failed delivery verification") from None
    if has_diagnostic_leaks(bundle) or (
        bundle["mode"] == "issue" and _strip_issue_correlations(bundle) != bundle
    ):
        raise BundleRedactionError("Assembled support bundle failed privacy verification")



def build_bundle(
    *,
    logs_root: Path | str | None = None,
    mode: Literal["public", "issue"] = "public",
    operation_id: str | None = None,
    incident_id: str | None = None,
    output_path: Path | str | None = None,
    bundle_format: BundleFormat | None = None,
    include_files: Sequence[Path | str] = (),
    from_triage: Path | str | Sequence[Path | str] | None = None,
    max_output_bytes: int = BUNDLE_MAX_OUTPUT_BYTES,
) -> tuple[BundleReceipt, str]:
    """Build a strictly <=1 MiB redacted offline support bundle (public or issue mode)."""
    root = Path(logs_root) if logs_root is not None else resolve_diagnostics_root() / "logs"
    byte_cap = min(max(1024, max_output_bytes), BUNDLE_MAX_OUTPUT_BYTES)
    destination, directory_target, delivery_format = _bundle_destination(output_path, bundle_format)

    file_list = list(include_files)
    if len(file_list) > BUNDLE_MAX_ATTACHMENTS:
        raise ValueError(
            f"Too many attached files ({len(file_list)} > {BUNDLE_MAX_ATTACHMENTS})"
        )
    if from_triage is None:
        triage_specs: list[Path | str] = []
    elif isinstance(from_triage, (str, Path)):
        triage_specs = [from_triage]
    else:
        triage_specs = list(from_triage)
    if len(triage_specs) > BUNDLE_MAX_ATTACHMENTS:
        raise ValueError(
            f"Too many --from-triage inputs ({len(triage_specs)} > {BUNDLE_MAX_ATTACHMENTS})"
        )

    candidates = _iter_log_jsonl_files(root, max_files=BUNDLE_MAX_FILES, include_reportable=False)
    files_scanned = 0
    input_bytes_read = 0
    events_dropped_redaction = 0
    corrupt_lines = 0
    included_events: list[dict[str, object]] = []
    attachments: list[dict[str, object]] = []
    triage_reports: list[dict[str, object]] = []

    envelope_overhead = len(
        _json_bytes(
            {
                "schema": BUNDLE_SCHEMA,
                "mode": mode,
                "events": [],
                "attachments": [],
                "triage_reports": [],
                "events_dropped_redaction": 999999,
            },
        )
    )
    running_bytes = envelope_overhead + 32

    for spec in triage_specs:
        triage_entry = _load_redacted_triage_input(
            spec,
            mode=mode,
            max_bytes=min(BUNDLE_MAX_ATTACHMENT_BYTES, byte_cap),
        )
        cost = len(_json_bytes(triage_entry)) + 1
        if running_bytes + cost > byte_cap:
            raise ValueError("Attached triage JSON exceeds bundle output byte budget")
        triage_reports.append(triage_entry)
        running_bytes += cost
        files_scanned += 1

    for raw_file in file_list:
        remaining_budget = byte_cap - running_bytes - 1
        if remaining_budget <= 0:
            raise ValueError("Attachments exceed the bundle output byte budget")
        att = _load_redacted_attachment(
            raw_file,
            mode=mode,
            max_bytes=min(BUNDLE_MAX_ATTACHMENT_BYTES, remaining_budget),
        )
        attachments.append(att)
        running_bytes += len(_json_bytes(att)) + 1
        files_scanned += 1

    for file_path, _, _ in candidates:
        if input_bytes_read >= BUNDLE_MAX_INPUT_BYTES or len(included_events) >= BUNDLE_MAX_EVENTS:
            break
        fd = _open_readonly_nofollow(file_path)
        if fd is None:
            continue
        files_scanned += 1
        try:
            remaining_in = BUNDLE_MAX_INPUT_BYTES - input_bytes_read
            raw = read_bounded_fd(fd, remaining_in)
        finally:
            _close_quiet(fd)
        input_bytes_read += len(raw)

        for raw_line in raw[:raw.rfind(b"\n") + 1].split(b"\n"):
            if len(included_events) >= BUNDLE_MAX_EVENTS:
                break
            line = raw_line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line.decode("utf-8", errors="replace"))
            except (json.JSONDecodeError, RecursionError):
                corrupt_lines = corrupt_lines + 1
                continue
            if not isinstance(parsed, dict):
                continue

            if incident_id is not None and parsed.get("incident_id") != incident_id:
                continue
            if operation_id is not None:
                corr = parsed.get("correlation")
                if not isinstance(corr, dict) or corr.get("operation_id") != operation_id:
                    continue

            try:
                projected = export_issue_event(parsed) if mode == "issue" else export_public_event(parsed)
            except RecursionError:
                raise BundleRedactionError("Diagnostic event exceeds the nesting limit") from None
            if projected is None:
                continue
            if has_diagnostic_leaks(projected):
                events_dropped_redaction += 1
                continue

            evt_cost = len(_json_bytes(projected)) + 1
            if running_bytes + evt_cost > byte_cap:
                break
            included_events.append(projected)
            running_bytes += evt_cost

    if corrupt_lines > 0:
        record_degraded("DIAG_BUNDLE_CORRUPT_JSONL", f"skipped={corrupt_lines}")

    bundle_obj: dict[str, object] = {
        "schema": BUNDLE_SCHEMA,
        "mode": mode,
        "events_dropped_redaction": events_dropped_redaction,
        "events": included_events,
    }
    if attachments:
        bundle_obj["attachments"] = attachments
    if triage_reports:
        bundle_obj["triage_reports"] = triage_reports
    bundle_bytes = _json_bytes(bundle_obj) + b"\n"
    if len(bundle_bytes) > byte_cap:
        raise ValueError("Unpacked bundle exceeds the output byte budget")
    delivered = _encode_bundle_archive(bundle_bytes) if delivery_format == "tar.gz" else bundle_bytes
    if len(delivered) > byte_cap:
        raise ValueError("Delivered bundle exceeds the output byte budget")
    _verify_bundle_delivery(delivered, delivery_format, byte_cap)
    sha = hashlib.sha256(delivered).hexdigest()
    if destination is not None:
        if directory_target:
            destination = destination / f"mindie-diag-bundle-{sha[:12]}.{delivery_format}"
        try:
            atomic_write_bytes(destination, delivered, mode=0o600)
        except TimeoutError:
            raise
        except OSError:
            raise ValueError("Unable to publish the diagnostic bundle") from None

    receipt = BundleReceipt(
        schema=BUNDLE_SCHEMA,
        mode=mode,
        files_scanned=files_scanned,
        events_included=len(included_events),
        events_dropped_redaction=events_dropped_redaction,
        output_bytes=len(delivered),
        output_path=str(destination) if destination is not None else None,
        content_sha256=sha,
        attachments_included=len(attachments),
        triage_included=bool(triage_reports),
        format=delivery_format,
    )
    return receipt, bundle_bytes.decode("utf-8")


def create_bundle(
    *,
    logs_root: Path | str | None = None,
    mode: Literal["public", "issue"] = "public",
    operation_id: str | None = None,
    incident_id: str | None = None,
    output_path: Path | str | None = None,
    bundle_format: BundleFormat | None = None,
    include_files: Sequence[Path | str] = (),
    from_triage: Path | str | Sequence[Path | str] | None = None,
    max_output_bytes: int = BUNDLE_MAX_OUTPUT_BYTES,
) -> BundleReceipt:
    """Build (and optionally atomically write) an offline redacted support bundle."""
    receipt, _ = build_bundle(
        logs_root=logs_root,
        mode=mode,
        operation_id=operation_id,
        incident_id=incident_id,
        output_path=output_path,
        bundle_format=bundle_format,
        include_files=include_files,
        from_triage=from_triage,
        max_output_bytes=max_output_bytes,
    )
    return receipt


def _segment_writer_pid_alive(filename: str) -> bool:
    """Step 3: Check PID+start_sig embedded in segment filename using core.process.pid_is_alive."""
    match_sig = _PID_SIG_RE.search(filename)
    if match_sig is not None:
        pid = int(match_sig.group(1))
        sig_token = match_sig.group(2)
        expected = ProcessStartSignature(
            pid=pid,
            start_token=sig_token,
            platform=current_platform(),
        )
        return pid_is_alive(pid, expected_signature=expected)
    match_pid = _PID_ONLY_RE.search(filename)
    if match_pid is not None:
        return pid_is_alive(int(match_pid.group(1)))
    return False


def _scan_dir_entries_safe(directory: Path) -> list[os.DirEntry[str]]:
    try:
        with os.scandir(directory) as it:
            return list(it)
    except TimeoutError:
        raise
    except OSError as exc:
        record_degraded("prune_directory_scan_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
        return []


def _collect_prune_candidates(
    root: Path,
    deadline: Deadline,
) -> tuple[list[tuple[Path, float, int]], list[Path], bool]:
    scanned_files: list[tuple[Path, float, int]] = []
    candidate_dirs: list[Path] = []
    dirs_stack: list[Path] = [root]
    dirs_scanned = 0
    budget_exhausted = False

    while dirs_stack:
        if deadline.is_expired():
            return scanned_files, candidate_dirs, True
        if dirs_scanned >= PRUNE_MAX_SCAN_DIRS or len(scanned_files) >= PRUNE_MAX_SCAN_FILES:
            return scanned_files, candidate_dirs, True
        cur_dir = dirs_stack.pop()
        dirs_scanned += 1
        if cur_dir != root:
            candidate_dirs.append(cur_dir)
        for entry in _scan_dir_entries_safe(cur_dir):
            if deadline.is_expired():
                return scanned_files, candidate_dirs, True
            try:
                if entry.is_dir(follow_symlinks=False):
                    if len(dirs_stack) + dirs_scanned < PRUNE_MAX_SCAN_DIRS:
                        dirs_stack.append(Path(entry.path))
                    continue
                if entry.name == RING_LOCK_FILENAME or entry.is_symlink():
                    continue
                st = entry.stat(follow_symlinks=False)
                if not stat.S_ISREG(st.st_mode):
                    continue
                scanned_files.append((Path(entry.path), float(st.st_mtime), int(st.st_size)))
                if len(scanned_files) >= PRUNE_MAX_SCAN_FILES:
                    budget_exhausted = True
                    break
            except TimeoutError:
                raise
            except OSError as exc:
                record_degraded("prune_entry_probe_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
                continue
    return scanned_files, candidate_dirs, budget_exhausted


def prune_diagnostics(
    *,
    logs_root: Path | str | None = None,
    budget_sec: float = 10.0,
    max_age_seconds: float = PRUNE_MAX_AGE_SECONDS,
    max_total_bytes: int = PRUNE_MAX_TOTAL_BYTES,
    max_total_files: int = PRUNE_MAX_TOTAL_FILES,
    recent_grace_seconds: float = PRUNE_RECENT_GRACE_SECONDS,
    now: float | None = None,
) -> PruneReceipt:
    """Bounded retention prune implementing the 4-step c62c1a6 POSIX orphan-FD safety gate."""
    root = Path(logs_root) if logs_root is not None else resolve_diagnostics_root() / "logs"
    if not root.exists():
        return PruneReceipt(
            files_scanned=0,
            files_removed=0,
            files_skipped_live_writer=0,
            bytes_reclaimed=0,
            dirs_removed=0,
            budget_exhausted=False,
        )

    cur_now = time.time() if now is None else float(now)
    deadline = Deadline.from_timeout(max(0.0, budget_sec), cleanup_grace_s=0.0)
    scanned_files, candidate_dirs, budget_exhausted = _collect_prune_candidates(root, deadline)

    total_bytes = sum(item[2] for item in scanned_files)
    total_files = len(scanned_files)
    # Process oldest first
    scanned_files.sort(key=lambda item: item[1])

    files_removed = 0
    files_skipped_live = 0
    bytes_reclaimed = 0

    for file_path, mtime, size in scanned_files:
        if deadline.is_expired():
            budget_exhausted = True
            break

        age = cur_now - mtime
        over_age = age > max_age_seconds
        over_quota = total_bytes > max_total_bytes or total_files > max_total_files
        if not over_age and not over_quota:
            continue

        # Step 1: Recent modification grace (<300s -> skip)
        if age < recent_grace_seconds:
            files_skipped_live += 1
            continue

        # Step 2: Active fixed slot protection (slot-0.jsonl / reportable-0.jsonl)
        ring_lock = None
        if file_path.name in _ACTIVE_SLOT_NAMES:
            try:
                ring_lock = try_acquire_existing_file_lock(file_path.parent / RING_LOCK_FILENAME)
            except TimeoutError:
                raise
            except OSError:
                files_skipped_live += 1
                continue
            else:
                if ring_lock is None:
                    files_skipped_live += 1
                    continue

        segment_lock = None
        try:
            if _segment_writer_pid_alive(file_path.name):
                files_skipped_live += 1
                continue

            if sys.platform != "win32":
                try:
                    segment_lock = try_acquire_existing_file_lock(file_path, read_only=True)
                except TimeoutError:
                    raise
                except OSError:
                    files_skipped_live += 1
                    continue
                if segment_lock is None:
                    files_skipped_live += 1
                    continue

            try:
                file_path.unlink(missing_ok=True)
            except TimeoutError:
                raise
            except OSError as exc:
                record_degraded("diagnostics_prune_unlink_failed", f"errno={exc.errno}")
                continue

            files_removed += 1
            bytes_reclaimed += size
            total_bytes = max(0, total_bytes - size)
            total_files = max(0, total_files - 1)
        finally:
            if segment_lock is not None:
                segment_lock.close()
            if ring_lock is not None:
                ring_lock.close()

    # Clean up now-empty component subdirectories (never removing logs_root itself)
    dirs_removed = 0
    for d in sorted(candidate_dirs, key=lambda p: len(p.parts), reverse=True):
        if deadline.is_expired():
            budget_exhausted = True
            break
        try:
            os.rmdir(d)
            dirs_removed += 1
        except TimeoutError:
            raise
        except OSError as exc:
            record_degraded("prune_rmdir_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
            continue

    return PruneReceipt(
        files_scanned=len(scanned_files),
        files_removed=files_removed,
        files_skipped_live_writer=files_skipped_live,
        bytes_reclaimed=bytes_reclaimed,
        dirs_removed=dirs_removed,
        budget_exhausted=budget_exhausted,
    )


def _compute_reporting_eligibility(
    record: Mapping[str, object],
    consent: ConsentDecision,
) -> ReportingEligibility:
    raw_cls = record.get("classification")
    cat = raw_cls.get("category") if isinstance(raw_cls, Mapping) else None
    reportable = raw_cls.get("reportable") if isinstance(raw_cls, Mapping) else False
    if not reportable or (isinstance(cat, str) and cat in NEVER_REPORTABLE_CATEGORIES):
        return "never_reportable_category"
    if consent.state is ConsentState.UNAVAILABLE:
        return "consent_unavailable"
    if (
        consent.state is ConsentState.WITHDRAWN
        or consent.record is None
        or consent.record.tier not in (ConsentTier.DIAG_ONLY, ConsentTier.CONTRIBUTE_ALL)
    ):
        return "consent_local_only"
    raw_ev = record.get("evidence")
    if not isinstance(raw_ev, Mapping):
        return "missing_evidence"
    frames = raw_ev.get("stack_frames")
    chain = raw_ev.get("exception_chain")
    if not frames and not chain:
        return "missing_evidence"
    issue_evt = export_issue_event(record)
    if issue_evt is None:
        return "missing_evidence"
    if has_diagnostic_leaks(issue_evt):
        return "redaction_blocked"
    return "eligible"


@dataclass(frozen=True, slots=True)
class _FailureSnapshot:
    items: tuple[RecentFailureItem, ...]
    coverage_complete: bool


def _read_recent_failures(
    root: Path,
    *,
    consent: ConsentDecision | None,
    config_home: Path | str | None = None,
    timeout_s: float,
) -> _FailureSnapshot:
    """Scan up to 8 MiB within the deadline and rank complete records across slots."""
    if not root.exists():
        return _FailureSnapshot((), True)

    deadline = Deadline.from_timeout(max(0.001, timeout_s), cleanup_grace_s=0.0)
    active_consent = (
        consent
        if consent is not None
        else read_consent(config_home=Path(config_home) if config_home is not None else None)
    )

    entries_seen = 0
    coverage_complete = True
    files: list[tuple[Path, int]] = []
    dirs = [root]

    while dirs and entries_seen < SNAPSHOT_MAX_SCAN_ENTRIES and not deadline.is_expired():
        cur = dirs.pop()
        try:
            with os.scandir(cur) as entries:
                for entry in entries:
                    if entries_seen >= SNAPSHOT_MAX_SCAN_ENTRIES or deadline.is_expired():
                        coverage_complete = False
                        break
                    entries_seen += 1
                    if entry.is_dir(follow_symlinks=False):
                        dirs.append(Path(entry.path))
                    elif re.fullmatch(r"slot-\d+\.jsonl", entry.name) and not entry.is_symlink():
                        entry_stat = entry.stat(follow_symlinks=False)
                        if stat.S_ISREG(entry_stat.st_mode):
                            files.append((Path(entry.path), entry_stat.st_mtime_ns))
        except TimeoutError:
            raise
        except OSError as exc:
            coverage_complete = False
            record_degraded("snapshot_directory_scan_failed", type(exc).__name__)

    coverage_complete = coverage_complete and not dirs and len(files) <= SNAPSHOT_MAX_FILES
    files.sort(key=lambda item: item[1], reverse=True)
    newest: dict[str, tuple[datetime, RecentFailureItem]] = {}
    remaining = SNAPSHOT_MAX_READ_BYTES
    corrupt_lines = 0

    for file_path, _ in files[:SNAPSHOT_MAX_FILES]:
        if deadline.is_expired() or remaining <= 0:
            coverage_complete = False
            break
        fd = _open_readonly_nofollow(file_path)
        if fd is None:
            coverage_complete = False
            continue
        try:
            size = os.fstat(fd).st_size
            read_size = min(size, remaining, SNAPSHOT_TAIL_BYTES)
            offset = size - read_size
            if offset:
                coverage_complete = False
                os.lseek(fd, offset, os.SEEK_SET)
            raw = read_bounded_fd(fd, read_size)
        except TimeoutError:
            raise
        except OSError as exc:
            coverage_complete = False
            record_degraded("snapshot_log_read_failed", type(exc).__name__)
            continue
        finally:
            _close_quiet(fd)

        remaining -= len(raw)
        if raw and (len(raw) != read_size or not raw.endswith(b"\n")):
            coverage_complete = False
        complete = raw[:raw.rfind(b"\n") + 1]
        if offset:
            complete = complete.partition(b"\n")[2]
        for raw_line in reversed(complete.split(b"\n")):
            if deadline.is_expired():
                coverage_complete = False
                break
            if len(raw_line) > ENTRY_MAX_BYTES:
                corrupt_lines += 1
                continue
            if not raw_line.strip():
                continue
            try:
                parsed = json.loads(raw_line)
                if not isinstance(parsed, dict):
                    raise ValueError("Expected diagnostic record")
                if parsed.get("schema") != "mindie.diag.event/2" or parsed.get("status") != "error":
                    continue
                incident_id = parsed.get("incident_id")
                stamp = parsed.get("timestamp_utc")
                if not isinstance(incident_id, str) or not isinstance(stamp, str):
                    raise ValueError("Diagnostic record is missing identity or timestamp")
                timestamp = datetime.fromisoformat(stamp)
                if timestamp.tzinfo is None:
                    timestamp = timestamp.replace(tzinfo=UTC)
            except (ValueError, RecursionError):
                corrupt_lines += 1
                continue
            rank = (timestamp, incident_id)
            if incident_id in newest and timestamp <= newest[incident_id][0]:
                continue
            oldest = None
            if len(newest) == SNAPSHOT_MAX_ITEMS and incident_id not in newest:
                oldest = min(newest, key=lambda key: (newest[key][0], key))
                if rank <= (newest[oldest][0], oldest):
                    continue
            try:
                exported = export_public_event(parsed)
            except RecursionError:
                corrupt_lines += 1
                continue
            incident = incident_from_dict(exported) if exported is not None else None
            if incident is None or has_diagnostic_leaks(exported):
                corrupt_lines += 1
                continue
            if oldest is not None:
                del newest[oldest]
            newest[incident_id] = (timestamp, RecentFailureItem(
                incident_id=incident.incident_id,
                timestamp_utc=incident.timestamp_utc,
                component=incident.component,
                operation=incident.operation,
                error_code=incident.classification.reason_code,
                category=incident.classification.category,
                reporting_eligibility=_compute_reporting_eligibility(parsed, active_consent),
            ))

    if corrupt_lines:
        record_degraded("DIAG_RECENT_FAILURES_CORRUPT_JSONL", f"skipped={corrupt_lines}")
    recent = sorted(newest.values(), key=lambda item: (item[0], item[1].incident_id), reverse=True)
    return _FailureSnapshot(
        tuple(item for _, item in recent),
        coverage_complete and corrupt_lines == 0 and not deadline.is_expired(),
    )


def local_snapshot(
    *,
    logs_root: Path | str | None = None,
    consent: ConsentDecision | None = None,
    config_home: Path | str | None = None,
    timeout_s: float = SNAPSHOT_TIMEOUT_S,
) -> tuple[RecentFailureItem, ...]:
    """Return the newest five local incidents within the snapshot read budget."""
    root = Path(logs_root) if logs_root is not None else resolve_diagnostics_root() / "logs"
    return _read_recent_failures(
        root, consent=consent, config_home=config_home, timeout_s=timeout_s,
    ).items


def _scan_log_root_usage(logs_root: Path, deadline: Deadline) -> tuple[int, int]:
    """Read-only total byte/file count under logs_root without following symlinks."""
    if not logs_root.exists():
        return 0, 0
    total_bytes = 0
    total_files = 0
    dirs: list[Path] = [logs_root]
    visited = 0
    while dirs and visited < 512 and not deadline.is_expired():
        cur = dirs.pop()
        visited += 1
        for entry in _scan_dir_entries_safe(cur):
            if deadline.is_expired():
                break
            try:
                if entry.is_dir(follow_symlinks=False):
                    dirs.append(Path(entry.path))
                    continue
                if entry.is_symlink():
                    continue
                st = entry.stat(follow_symlinks=False)
                if stat.S_ISREG(st.st_mode):
                    total_files += 1
                    total_bytes += int(st.st_size)
            except TimeoutError:
                raise
            except OSError as exc:
                record_degraded("log_usage_entry_probe_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
                continue
    return total_bytes, total_files


def _probe_hosts_readonly(home: Path) -> tuple[tuple[str, bool], ...]:
    """Pure read-only existence check of the 8 supported host config locations."""
    host_paths: dict[str, tuple[Path, ...]] = {
        "codex": (home / ".codex" / "config.toml",),
        "cc": (home / ".claude.json", home / ".claude" / "settings.json"),
        "agy": (home / ".gemini" / "antigravity" / "mcp_config.json",),
        "dsh": (home / ".dsh" / "config.json",),
        "kimi": (home / ".kimi" / "config.toml", home / ".kimi" / "mcp.json"),
        "wb": (home / ".workbuddy" / "config.json",),
        "oc": (home / ".config" / "opencode" / "opencode.json",),
        "omp": (home / ".omp" / "config.json",),
        "zcode": (home / ".zcode" / "cli" / "config.json",),
    }
    results: list[tuple[str, bool]] = []
    for host in SUPPORTED_HOSTS:
        detected = False
        for candidate in host_paths.get(host, ()):
            try:
                if candidate.exists():
                    detected = True
                    break
            except TimeoutError:
                raise
            except OSError as exc:
                record_degraded("host_install_probe_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
                continue
        results.append((host, detected))
    return tuple(results)


def _read_machines_sanitized(config_home: Path) -> tuple[dict[str, dict[str, object]], str | None]:
    """Read machines.json strictly read-only, stripping any legacy password fields in memory."""
    machines_path = resolve_machines_path(config_home)
    if not machines_path.exists():
        return {}, None
    try:
        raw = json.loads(machines_path.read_text(encoding="utf-8-sig"))
    except TimeoutError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return {}, f"machines_json_unreadable:{type(exc).__name__}"

    entries: dict[str, dict[str, object]] = {}
    if isinstance(raw, dict):
        source = raw.get("machines", raw) if isinstance(raw.get("machines"), dict) else raw
        for alias, cfg in source.items():
            if not isinstance(alias, str) or not isinstance(cfg, dict):
                continue
            sanitized = {
                str(k): v
                for k, v in cfg.items()
                if str(k).lower() not in ("password", "passwd", "secret", "passphrase")
            }
            entries[alias] = sanitized
    return entries, None


def _doctor_probe_target(
    alias: str, machine_cfg: Mapping[str, object], ssh_key_path: Path,
) -> tuple[TargetSpec, str | None]:
    # Doctor probes the host, even when the registry also defines a container binding.
    host = machine_cfg.get("ssh_host") or machine_cfg.get("host") or machine_cfg.get("hostname")
    endpoint = {key: machine_cfg[key] for key in (
        "ssh_user", "user", "ssh_port", "port", "identity_file", "auth_ref", "proxy_jump",
    ) if key in machine_cfg}
    target = target_from_machine_entry(alias, {**endpoint, "ssh_host": host}, default_host=alias)
    identity_file = target.identity_file
    if identity_file is None:
        profile = load_auth_profile_for_target(target)
        if profile is not None and profile.identity_file:
            identity_file = str(Path(profile.identity_file).expanduser())
        elif ssh_key_path.is_file():
            identity_file = str(ssh_key_path)
    return target, identity_file


def _default_ssh_probe(
    alias: str,
    machine_cfg: Mapping[str, object],
    deadline: Deadline,
    ssh_key_path: Path,
) -> tuple[bool, str]:
    try:
        target, identity_file = _doctor_probe_target(alias, machine_cfg, ssh_key_path)
        argv = build_ssh_argv(
            target, _REMOTE_PROBE_CMD, identity_file=identity_file, disable_mux=True, connect_timeout_s=5.0,
        )
    except RemoteError as exc:
        return False, exc.code or "ssh_argv_build_failed"

    out = run_owned(
        ProcessSpec(
            argv=argv,
            deadline=deadline,
            max_capture_bytes=64 * 1024,
        )
    )
    if out.timed_out:
        return False, "ssh_probe_timeout"
    if out.outcome is OutcomeState.SUCCEEDED:
        first_line = out.stdout.decode("utf-8", errors="replace").splitlines()
        summary = first_line[0].strip()[:120] if first_line else "ok"
        return True, summary
    return False, f"ssh_probe_failed:exit_{out.exit_code}"


_GH_HOSTS_AUTH_RE = re.compile(
    r"^[ \t]+(?:user|oauth_token)[ \t]*:[ \t]*(?P<val>[^#\r\n]+)"
)


def _resolve_gh_hosts_path() -> Path:
    """Resolve GitHub CLI hosts.yml path following gh's documented env precedence."""
    gh_dir = os.environ.get("GH_CONFIG_DIR", "").strip()
    if gh_dir:
        return Path(gh_dir).expanduser() / "hosts.yml"
    xdg_cfg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    if xdg_cfg:
        return Path(xdg_cfg).expanduser() / "gh" / "hosts.yml"
    if current_platform() is PlatformKind.WIN32:
        appdata = os.environ.get("APPDATA", "").strip()
        if appdata:
            return Path(appdata) / "GitHub CLI" / "hosts.yml"
    return Path.home() / ".config" / "gh" / "hosts.yml"


def _probe_gh_cli_readonly() -> tuple[bool, bool, str]:
    """Return (installed, authenticated, detail) purely read-only without spawning `gh`.

    Spawning `gh auth status` creates state/config files (such as `device-id` and
    `config.yml`) and performs outbound HTTPS requests, violating `doctor` and
    `diag status` zero-disk-write and local-only zero-outbound invariants.
    """
    if which_native("gh") is None:
        return False, False, "gh_not_installed"
    hosts_path = _resolve_gh_hosts_path()
    try:
        if not hosts_path.is_file():
            return True, False, "gh_unauthenticated"
        with hosts_path.open("rb") as handle:
            raw = handle.read(_GH_HOSTS_MAX_BYTES)
    except TimeoutError:
        raise
    except OSError as exc:
        record_degraded(
            "DOCTOR_GH_HOSTS_UNREADABLE",
            type(exc).__name__,
            component="diagnostics",
        )
        return True, False, "gh_hosts_unreadable"
    text = raw.decode("utf-8-sig", errors="replace")
    for line in text.splitlines():
        match = _GH_HOSTS_AUTH_RE.match(line)
        if match is None:
            continue
        val = match.group("val").strip().strip("\"'").strip()
        if val and val.lower() not in {"null", "~", "none", "{}"}:
            return True, True, "gh_authenticated"
    return True, False, "gh_unauthenticated"


def _combine_severity(checks: list[DoctorCheckItem]) -> DoctorSeverity:
    if any(c.status == "degraded" for c in checks):
        return "degraded"
    if any(c.status == "attention_needed" for c in checks):
        return "attention_needed"
    return "healthy"


def run_doctor(
    *,
    probe_remote: bool = False,
    remote_alias: str | None = None,
    config_home: Path | str | None = None,
    data_home: Path | str | None = None,
    diagnostics_root: Path | str | None = None,
    cwd: Path | str | None = None,
    remote_probe_fn: RemoteProbeFn | None = None,
) -> DoctorReport:
    """[Cohesive-Pipeline] Execute strictly 0-disk-write installation & diagnostics check (`mindie-doctor/1`)."""
    started = time.perf_counter()
    outer_timeout = DOCTOR_REMOTE_TIMEOUT_S if probe_remote else DOCTOR_LOCAL_TIMEOUT_S
    grace = 2.0 if probe_remote else 0.5
    outer_deadline = Deadline.from_timeout(outer_timeout, cleanup_grace_s=grace)

    cfg_home = Path(config_home) if config_home is not None else resolve_config_home()
    d_home = Path(data_home) if data_home is not None else resolve_data_home()
    diag_root = Path(diagnostics_root) if diagnostics_root is not None else resolve_diagnostics_root()
    logs_root = diag_root / "logs"
    outbox_db = resolve_reporter_db_path(diag_root)
    cur_cwd = Path(cwd) if cwd is not None else Path.cwd()

    checks: list[DoctorCheckItem] = []
    remediations: list[str] = []

    # 1. Runtime & 8-host registration check (read-only)
    pointers_error: str | None = None
    pointers_remediation: str | None = None
    try:
        ver_info = runtime_version_info(data_home=d_home)
    except TimeoutError:
        raise
    except (StateCorruptError, MindieCoreError, OSError) as exc:
        ver_info = RuntimeVersionInfo(
            loaded_version=loaded_version(),
            active_disk_version=None,
            active_slot_id=None,
            previous_slot_id=None,
            restart_required=False,
            platform_abi_key=platform_abi_key(),
        )
        pointers_error = str(exc)
        pointers_remediation = (
            exc.remediation
            if isinstance(exc, MindieCoreError) and exc.remediation
            else "Restore valid runtime pointers before updating or collecting slots."
        )
    host_states = _probe_hosts_readonly(Path.home())
    configured_hosts = sum(1 for _, ok in host_states if ok)
    if pointers_error is not None:
        rt_status: DoctorSeverity = "degraded"
        rt_rem = pointers_remediation
    else:
        rt_status = "attention_needed" if ver_info.restart_required else "healthy"
        rt_rem = (
            "Restart host sessions to load updated active runtime generation."
            if ver_info.restart_required
            else None
        )
    if rt_rem:
        remediations.append(rt_rem)
    rt_details: list[tuple[str, object]] = [
        ("loaded_version", ver_info.loaded_version),
        ("active_disk_version", ver_info.active_disk_version),
        ("active_slot_id", ver_info.active_slot_id),
        ("previous_slot_id", ver_info.previous_slot_id),
        ("restart_required", ver_info.restart_required),
        ("hosts_detected", configured_hosts),
    ]
    if pointers_error is not None:
        rt_details.append(("pointers_error", pointers_error))
    checks.append(
        DoctorCheckItem(
            section="runtime",
            check_id="runtime_version_and_hosts",
            status=rt_status,
            summary=(
                f"mindie-agent {ver_info.loaded_version} ({ver_info.platform_abi_key}); "
                f"runtime pointers unreadable; "
                f"{configured_hosts}/{len(SUPPORTED_HOSTS)} host configs detected"
                if pointers_error is not None
                else f"mindie-agent {ver_info.loaded_version} ({ver_info.platform_abi_key}); "
                f"{configured_hosts}/{len(SUPPORTED_HOSTS)} host configs detected"
            ),
            details=tuple(rt_details),
            remediation=rt_rem,
        )
    )

    # 2. Experience & Privacy (read-only)
    consent = read_consent(config_home=cfg_home)
    tier_label = consent.record.tier.value if consent.record is not None else "local-only"
    cwd_in_scope = True
    if consent.record is not None and consent.record.project_roots:
        cwd_in_scope = any(is_subpath(cur_cwd, r) for r in consent.record.project_roots)
    priv_status: DoctorSeverity = "degraded" if consent.state is ConsentState.UNAVAILABLE else "healthy"
    priv_rem = (
        f"Repair or recreate {cfg_home / 'privacy.json'} (corrupt consent blocks reporting)."
        if consent.state is ConsentState.UNAVAILABLE
        else None
    )
    if priv_rem:
        remediations.append(priv_rem)
    checks.append(
        DoctorCheckItem(
            section="experience_and_privacy",
            check_id="privacy_consent",
            status=priv_status,
            summary=f"tier={tier_label} state={consent.state.value} reason={consent.reason}",
            details=(
                ("tier", tier_label),
                ("state", consent.state.value),
                ("choice_revision", consent.record.choice_revision if consent.record else 0),
                ("project_roots_count", len(consent.record.project_roots) if consent.record else 0),
                ("cwd_in_scope", cwd_in_scope),
            ),
            remediation=priv_rem,
        )
    )

    # 3. Remote NPU inventory & optional bounded SSH probe (read-only)
    machines, machines_err = _read_machines_sanitized(cfg_home)
    ssh_key = cfg_home / "ssh" / "id_ed25519"
    ssh_key_exists = False
    ssh_key_mode_ok = True
    try:
        if ssh_key.exists():
            ssh_key_exists = True
            if os.name != "nt":
                ssh_key_mode_ok = (stat.S_IMODE(ssh_key.stat().st_mode) & 0o077) == 0
    except TimeoutError:
        raise
    except OSError:
        ssh_key_exists = False

    rem_status: DoctorSeverity = "healthy"
    rem_summary = f"{len(machines)} remote machine(s) configured"
    rem_remediation: str | None = None
    rem_details: list[tuple[str, str | int | float | bool | None]] = [
        ("machines_count", len(machines)),
        ("ssh_key_exists", ssh_key_exists),
        ("ssh_key_mode_ok", ssh_key_mode_ok),
    ]
    if machines_err is not None:
        rem_status = "degraded"
        rem_summary = machines_err
        rem_remediation = f"Fix malformed JSON in {resolve_machines_path(cfg_home)}."
    elif ssh_key_exists and not ssh_key_mode_ok:
        rem_status = "attention_needed"
        rem_remediation = f"Restrict key permissions: chmod 600 {ssh_key}"

    if probe_remote:
        target_alias = remote_alias or (next(iter(machines), None) if machines else None)
        if target_alias is None:
            rem_status = "attention_needed"
            rem_summary = "probe_remote requested but no remote machine configured"
            rem_remediation = "Configure a target in ~/.mindie/machines.json or pass --remote <alias>."
        else:
            m_cfg = machines.get(target_alias, {"ssh_host": target_alias})
            try:
                target, identity_file = _doctor_probe_target(target_alias, m_cfg, ssh_key)
                escape_cmd = render_shell_ssh_cmd(target, _REMOTE_PROBE_CMD, identity_file=identity_file)
            except RemoteError as exc:
                escape_cmd = f"# invalid SSH target ({exc.code})"
            rem_details.append(("escape_command", escape_cmd))
            ssh_deadline = Deadline.from_timeout(
                min(DOCTOR_REMOTE_SSH_TIMEOUT_S, max(0.5, outer_deadline.remaining_s() - 1.0)),
                cleanup_grace_s=1.0,
            )
            if remote_probe_fn is not None:
                ok, probe_msg = remote_probe_fn(target_alias, m_cfg, ssh_deadline)
            else:
                ok, probe_msg = _default_ssh_probe(target_alias, m_cfg, ssh_deadline, ssh_key)
            rem_details.append(("probe_alias", target_alias))
            rem_details.append(("probe_ok", ok))
            rem_details.append(("probe_detail", probe_msg))
            if not ok:
                rem_status = "attention_needed"
                rem_summary = f"remote probe failed for {target_alias}: {probe_msg}"
                rem_remediation = f"Verify connectivity directly: {escape_cmd}"
            else:
                rem_summary = f"remote probe ok ({target_alias}): {probe_msg}"

    if rem_remediation:
        remediations.append(rem_remediation)
    checks.append(
        DoctorCheckItem(
            section="remote_npu",
            check_id="remote_inventory_and_ssh",
            status=rem_status,
            summary=rem_summary,
            details=tuple(rem_details),
            remediation=rem_remediation,
        )
    )

    # 4. Issue channel (gh / gitcode) — local-only MUST stay healthy when gh missing/unauth!
    reporting_opted_in = (
        consent.state is ConsentState.ALLOWED
        and consent.record is not None
        and consent.record.tier in (ConsentTier.DIAG_ONLY, ConsentTier.CONTRIBUTE_ALL)
    )
    gh_installed, gh_auth, gh_detail = _probe_gh_cli_readonly()
    gc_installed = which_native("gitcode") is not None

    if not reporting_opted_in:
        ic_status: DoctorSeverity = "healthy"
        ic_summary = (
            "optional_unconfigured"
            if not (gh_installed and gh_auth)
            else f"optional_ready ({gh_detail})"
        )
        ic_rem = None
    else:
        if gh_installed and gh_auth:
            ic_status = "healthy"
            ic_summary = gh_detail
            ic_rem = None
        else:
            ic_status = "attention_needed"
            ic_summary = f"reporting enabled but {gh_detail}"
            ic_rem = "Install and authenticate GitHub CLI (`gh auth login`) or use `--provider gitcode`."
            remediations.append(ic_rem)

    checks.append(
        DoctorCheckItem(
            section="issue_channel",
            check_id="issue_cli_channel",
            status=ic_status,
            summary=ic_summary,
            details=(
                ("reporting_opted_in", reporting_opted_in),
                ("gh_installed", gh_installed),
                ("gh_authenticated", gh_auth),
                ("gitcode_installed", gc_installed),
            ),
            remediation=ic_rem,
        )
    )

    # 5. Diagnostics outbox (strictly create=False, readonly=True) + log usage + <=150ms snapshot
    outbox_summary = Outbox.read_summary(outbox_db, deadline=outer_deadline)
    log_bytes, log_files = _scan_log_root_usage(logs_root, outer_deadline)
    snap_budget = min(SNAPSHOT_TIMEOUT_S, max(0.01, outer_deadline.remaining_s()))
    snapshot = _read_recent_failures(
        logs_root,
        consent=consent,
        timeout_s=snap_budget,
    )

    diag_status: DoctorSeverity = "healthy"
    diag_rem: str | None = None
    if outbox_summary.corrupted:
        diag_status = "degraded"
        diag_rem = f"Outbox database {outbox_db} is corrupted ({outbox_summary.error}); inspect before removing."
        remediations.append(diag_rem)
    elif log_bytes > PRUNE_MAX_TOTAL_BYTES or log_files > PRUNE_MAX_TOTAL_FILES:
        diag_status = "attention_needed"
        diag_rem = "Diagnostics log root exceeds quota; run `mindie-agent diag prune`."
        remediations.append(diag_rem)

    checks.append(
        DoctorCheckItem(
            section="diagnostics",
            check_id="diagnostics_health",
            status=diag_status,
            summary=(
                f"outbox_initialized={outbox_summary.initialized} "
                f"log_files={log_files} log_bytes={log_bytes} recent_failures={len(snapshot.items)}"
            ),
            details=(
                ("outbox_initialized", outbox_summary.initialized),
                ("outbox_corrupted", outbox_summary.corrupted),
                ("outbox_error", outbox_summary.error),
                ("log_root_bytes", log_bytes),
                ("log_root_files", log_files),
                ("recent_failures_count", len(snapshot.items)),
                ("recent_failures_coverage_complete", snapshot.coverage_complete),
            ),
            remediation=diag_rem,
        )
    )

    elapsed_ms = int((time.perf_counter() - started) * 1000.0)
    return DoctorReport(
        schema=DOCTOR_SCHEMA,
        overall_status=_combine_severity(checks),
        generated_at_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        elapsed_ms=elapsed_ms,
        checks=tuple(checks),
        recent_failures=snapshot.items,
        recent_failures_coverage_complete=snapshot.coverage_complete,
        outbox_initialized=outbox_summary.initialized,
        outbox_counts=outbox_summary.counts,
        log_root_bytes=log_bytes,
        log_root_files=log_files,
        remediations=tuple(remediations),
    )


def run_diag_status(
    *,
    config_home: Path | str | None = None,
    data_home: Path | str | None = None,
    diagnostics_root: Path | str | None = None,
    cwd: Path | str | None = None,
) -> DoctorReport:
    """Shared strictly 0-disk-write read-only implementation backing `mindie-agent diag status`."""
    return run_doctor(
        probe_remote=False,
        config_home=config_home,
        data_home=data_home,
        diagnostics_root=diagnostics_root,
        cwd=cwd,
    )
