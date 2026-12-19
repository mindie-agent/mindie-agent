# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""<1ms zero-SQLite non-blocking local fault ring writer (4x1 MiB fixed slots).

[Role] Captures structured DiagnosticIncident records into per-component 4x1 MiB
fixed JSONL ring slots with zero SQLite, zero subprocesses, zero network, and
immediate data-segment FD closure (eliminating c62c1a6 POSIX orphan FDs).
[Invariants]
- NEVER imports diagnostics.outbox or sqlite3.
- Hot write path never blocks on lock contention (0ms immediate drop + warn-once)
  and never raises exceptions into callers.
- Global recorder cache is LRU-bounded to 32 entries, closing evicted .ring.lock FDs.
- Fork-safe on POSIX via os.register_at_fork(after_in_child=...).
- Data segments opened with 0600 and O_EXCL|O_NOFOLLOW on creation, O_NOFOLLOW +
  S_ISREG validation on append, and ALWAYS closed immediately after each write.
- Self-log root (diagnostics-self/) is physically isolated and forces reportable=False.
[Timeouts & Locks] Non-blocking exclusive .ring.lock only (never unlinked).
[Side-Effect Policy] Zero disk/SQLite/network I/O on import; files created lazily
only when record_failure writes an incident.
"""

from __future__ import annotations

import errno
import ipaddress
import json
import os
import re
import stat
import sys
import threading
from collections import OrderedDict, deque
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING, Literal, cast
from urllib.parse import unquote, urlsplit

from mindie_agent.core.consent import ConsentDecision, ConsentRecord, ConsentState, evaluate_consent
from mindie_agent.core.io import _retry_win32_ntfs
from mindie_agent.core.locks import (
    FileLock,
    register_lock_wait_hook,
    try_singleflight_lock,
)
from mindie_agent.core.observability import (
    OpTraceSnapshot,
    record_degraded,
    record_lock_wait,
    register_diagnostic_sink,
    register_trace_sink,
)
from mindie_agent.core.outcome import Deadline, ExitCode, MindieCoreError
from mindie_agent.core.platform import (
    _notify_degraded,
    resolve_config_home,
    resolve_diagnostics_root,
)
from mindie_agent.core.redact import (
    FILE_URL_PATH_PATTERN,
    IPV4_TOKEN_END,
    _is_whitelisted_ip,
    is_ip_literal,
    redact_absolute_paths,
    redact_local,
)
from mindie_agent.core.runtime import (
    installed_build_commit,
    loaded_version,
    register_triage_writer,
)
from mindie_agent.diagnostics.api import (
    CorrelationContext,
    DiagnosticIncident,
    ExceptionEvidence,
    FaultCategory,
    FaultClassification,
    IncidentStatus,
)
from mindie_agent.diagnostics.classifier import update_failure_policy
from mindie_agent.diagnostics.context import (
    OperationScope,
    current_correlation,
    get_self_log_root,
    is_valid_hex32,
    new_hex32,
    operation_context,
)
from mindie_agent.diagnostics.evidence import (
    evidence_from_dict,
    evidence_to_dict,
    exception_evidence,
    validate_evidence,
)

if TYPE_CHECKING:
    from mindie_agent.core.dfx_trace import DfxTraceEvent

__all__ = (
    "DIAG_EVENT_SCHEMA",
    "DIAGNOSTIC_MASK",
    "ENTRY_MAX_BYTES",
    "MAX_RECORDER_CACHE",
    "MAX_SEEN_INCIDENTS",
    "RING_LOCK_FILENAME",
    "SLOT_COUNT",
    "SLOT_MAX_BYTES",
    "ComponentRingRecorder",
    "Recorder",
    "active_consent_scope_key",
    "close_all_recorders",
    "configure",
    "get_recorder",
    "has_diagnostic_leaks",
    "incident_from_dict",
    "incident_to_dict",
    "project_diagnostic_record",
    "record_failure",
    "record_trace_event",
    "record_triage_event",
    "redact_diagnostic_basename",
    "redact_diagnostic_text",
    "uninstall_observability_sink",
)

DIAG_EVENT_SCHEMA: Literal["mindie.diag.event/2"] = "mindie.diag.event/2"
SLOT_COUNT = 4
SLOT_MAX_BYTES = 1_048_576
ENTRY_MAX_BYTES = 16_384
MAX_RECORDER_CACHE = 32
MAX_SEEN_INCIDENTS = 256
RING_LOCK_FILENAME = ".ring.lock"
DEFAULT_SLOW_SPAN_MS = 5000.0

_COMPONENT_SAFE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_SENSITIVE_KEYS: frozenset[str] = frozenset(
    {
        "password",
        "passwd",
        "secret",
        "token",
        "api_key",
        "authorization",
        "cookie",
        "private_key",
        "ssh_key",
        "credential",
        "bearer",
        "env",
        "environ",
        "prompt",
        "stdout",
        "stderr",
        "command",
    }
)
_SENSITIVE_SUBSTRINGS: tuple[str, ...] = (
    "password",
    "passwd",
    "secret",
    "token",
    "api_key",
    "authorization",
    "cookie",
    "private_key",
    "ssh_key",
    "credential",
    "bearer",
)

_LOCK = threading.RLock()
_PID = os.getpid()
_FAILURE_RECORDERS: OrderedDict[tuple[str, str], ComponentRingRecorder] = OrderedDict()
_WARNED_KEYS: set[str] = set()
_CONSENT_CACHE: tuple[str, str, int, int, ConsentDecision] | None = None
_DEFAULT_DIAGNOSTICS_ROOT: Path | None = None


DIAGNOSTIC_MASK = "[REDACTED:DIAGNOSTIC]"
_DIAGNOSTIC_MARKER = re.compile(r"\[REDACTED:[A-Z0-9_]+\]")
_DIAGNOSTIC_URL = re.compile(
    rf"(?i){FILE_URL_PATH_PATTERN}"
    r"""|\b[a-z][a-z0-9+.-]*://[^\s"'\x60<>),;]+"""
)
_DIAGNOSTIC_HOST = re.compile(
    r"(?i)(?<![\w.-])(?:[a-z0-9][a-z0-9-]*\.)+(?:internal|intranet|corp|lan|local|localhost|private|intra\.net|home\.arpa)\b"
    r"|\blocalhost(?=:\d+\b)|(?<![\w.%+-])[\w.%+-]+@[\w.-]+",
)
_DIAGNOSTIC_CONTACT = re.compile(
    r"(?i)(?<![\w.])(?:\+\d{1,3}[ .-]?)?\(?\d{3}\)?[ .-]+\d{3}[ .-]+\d{4}\b"
    r"|(?<![\w.+-])\+\d{8,15}\b"
)
_DIAGNOSTIC_NETWORK_LITERAL = re.compile(
    rf"(?<![\w:.])(?:\d{{1,3}}\.){{3}}\d{{1,3}}{IPV4_TOKEN_END}"
    r"|(?<![\w:])[a-fA-F0-9]*:(?:[a-fA-F0-9]*:)+[a-fA-F0-9]*(?![\w:])"
)
_DIAGNOSTIC_FIELD = re.compile(
    r"(?:^|[_\W])(?:host(?:_?name)?|endpoint(?:_url)?|ip(?:_address)?|addr(?:ess)?|"
    r"email|e_mail|contact|phone|mobile|tel|username|user|login|"
    r"password|passwd|pwd|passphrase|secret|token|api_?key|authorization|cookie|"
    r"credentials?|private_?key|access_?key(?:_id)?|bearer|proxy(?:_url|_?jump)?|"
    r"ssh_target|remote_target|server|password_file|source_path|file_path|local_path|"
    r"邮箱|手机|电话|联系方式|密码|口令|密钥|秘钥)$",
    re.IGNORECASE,
)
_DIAGNOSTIC_ASSIGNMENT = re.compile(
    r"""(?i)(?<![\w.-])(?P<key>[\w-]+)[^\S\r\n]*["']?[^\S\r\n]*[:=：][^\S\r\n]*"""
    r"""(?P<value>"[^"\r\n]*"|'[^'\r\n]*'|\[REDACTED:[A-Z0-9_]+\]|[^\s"'\x60,;<>\]}]+)"""
)
_DIAGNOSTIC_CJK_SECRET = re.compile(
    r"""((?:密码|口令|密钥|秘钥|手机|电话|联系方式)\s*[:=：是为]\s*)"""
    r"""("[^"\r\n]*"|'[^'\r\n]*'|\[REDACTED:[A-Z0-9_]+\]|[^\s"'，；。]+)"""
)
_DIAGNOSTIC_SECRET_FLAG = re.compile(
    r"(?:--(?:[\w-]+-)?(?:password|passwd|passphrase|secret|token|api-key|"
    r"authorization|cookie|credential|private-key|access-key|host|hostname|endpoint|user))",
    re.IGNORECASE,
)
_DIAGNOSTIC_FLAG_VALUE = re.compile(
    rf"""(?i)(?<!\S)({_DIAGNOSTIC_SECRET_FLAG.pattern})(?:=|[ \t]+)"""
    r"""("[^"\r\n]*"|'[^'\r\n]*'|\[REDACTED:[A-Z0-9_]+\]|[^\s"'\x60,;]+)"""
)
_DIAGNOSTIC_AUTH = re.compile(
    r"""(?i)\b(?:authorization["']?[ \t]*[:=][ \t]*["']?(?:bearer|basic)[ \t]+[\w.+/~=-]+"""
    r"""|bearer[ \t]+[\w.+/~=-]{8,})"""
)


def _diagnostic_field_is_private(key: str) -> bool:
    normalized = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", key).replace("-", "_")
    return _DIAGNOSTIC_FIELD.search(normalized) is not None


def _diagnostic_private_ip(value: str) -> bool:
    try:
        addr = ipaddress.ip_address(value)
    except ValueError:
        return False
    return not (addr.is_global or _is_whitelisted_ip(value))


def _diagnostic_url_is_private(value: str) -> bool:
    try:
        parsed = urlsplit(value)
        host = parsed.hostname
    except ValueError as exc:
        _notify_degraded("diagnostic_invalid_url", type(exc).__name__)
        return True
    if parsed.scheme.lower() not in ("http", "https") or parsed.username is not None or not host:
        return True
    host = host.rstrip(".")
    return (
        _diagnostic_private_ip(host)
        or _DIAGNOSTIC_HOST.search(host) is not None
        or ("." not in host and not is_ip_literal(host))
        or host.endswith((".huawei.com", ".hisilicon.com", ".hicloud.com"))
        or any(
            redact_absolute_paths(part, DIAGNOSTIC_MASK) != part
            or _DIAGNOSTIC_HOST.search(part) is not None
            or any(_diagnostic_private_ip(match[0]) for match in _DIAGNOSTIC_NETWORK_LITERAL.finditer(part))
            for part in (parsed.query, parsed.fragment)
        )
    )


def _mask_diagnostic_assignment(match: re.Match[str]) -> str:
    key, value = match.group("key", "value")
    if _diagnostic_field_is_private(key) and not _DIAGNOSTIC_MARKER.fullmatch(value.strip("\"'")):
        prefix = match.string[match.start():match.start("value")]
        if value.startswith(('"', "'")):
            return f"{prefix}{value[0]}{DIAGNOSTIC_MASK}{value[0]}"
        return prefix + DIAGNOSTIC_MASK
    return match.group()


def _decode_diagnostic_text(text: str) -> str:
    for _ in range(3):
        decoded = unquote(text)
        if decoded == text:
            break
        text = decoded
    return text


def redact_diagnostic_text(text: str) -> str:
    """Project incident text, including paths and secrets that source scans intentionally permit."""
    # Inspect escaped URLs before decoding can split them at whitespace in a path.
    if "%" in text:
        text = _DIAGNOSTIC_URL.sub(
            lambda match: DIAGNOSTIC_MASK
            if "%" in match[0] and _diagnostic_url_is_private(_decode_diagnostic_text(match[0]))
            else match[0],
            text,
        )
    text = _decode_diagnostic_text(text).replace("\r\n", "\n")
    urls: list[str] = []

    def protect_url(match: re.Match[str]) -> str:
        value = match.group()
        if _diagnostic_url_is_private(value):
            return DIAGNOSTIC_MASK
        urls.append(value)
        return "\x00"

    text = _DIAGNOSTIC_URL.sub(protect_url, text.replace("\x00", " "))
    text = redact_absolute_paths(text, DIAGNOSTIC_MASK)
    text = _DIAGNOSTIC_HOST.sub(DIAGNOSTIC_MASK, text)
    text = _DIAGNOSTIC_CONTACT.sub(DIAGNOSTIC_MASK, text)
    text = _DIAGNOSTIC_NETWORK_LITERAL.sub(
        lambda match: DIAGNOSTIC_MASK if _diagnostic_private_ip(match.group()) else match.group(),
        text,
    )
    if urls:
        parts = text.split("\x00")
        text = "".join(part + url for part, url in zip(parts, [*urls, ""], strict=True))
    # Mask paths before assignments and flags so a spaced path's tail cannot survive.
    text = _DIAGNOSTIC_AUTH.sub(DIAGNOSTIC_MASK, text)
    text = _DIAGNOSTIC_ASSIGNMENT.sub(_mask_diagnostic_assignment, text)
    text = _DIAGNOSTIC_CJK_SECRET.sub(rf"\1{DIAGNOSTIC_MASK}", text)
    text = _DIAGNOSTIC_FLAG_VALUE.sub(rf"\1={DIAGNOSTIC_MASK}", text)
    return redact_local(text)[0].redacted_text


def redact_diagnostic_basename(path: str) -> str:
    """Keep a display basename when it has no whitespace-delimited path fragments."""
    name = PureWindowsPath(_decode_diagnostic_text(path)).name
    return DIAGNOSTIC_MASK if any(char.isspace() for char in name) else redact_diagnostic_text(name)


def _diagnostic_argv(args: list[object]) -> list[object]:
    projected: list[object] = []
    hide_next = False
    sshpass = False
    for value in args:
        if hide_next:
            projected.append(DIAGNOSTIC_MASK)
            hide_next = False
            continue
        projected.append(value)
        if isinstance(value, str):
            sshpass = sshpass or re.search(r"(?:^|[/\\])sshpass(?:\.exe)?$", value) is not None
            hide_next = bool(_DIAGNOSTIC_SECRET_FLAG.fullmatch(value) or value == "-H" or sshpass and value == "-p")
    return projected


def project_diagnostic_record(
    record: Mapping[str, object], *, keep_source_basename: bool = False,
) -> dict[str, object]:
    """Project diagnostic keys and values, including attribute pairs and subprocess arguments."""
    def project(value: object, field: str = "") -> object:
        if value is not None and _diagnostic_field_is_private(field):
            return DIAGNOSTIC_MASK
        if field == "source_file" and value is not None:
            if keep_source_basename and isinstance(value, str):
                return redact_diagnostic_basename(value)
            return DIAGNOSTIC_MASK
        match value:
            case Mapping():
                return {redact_diagnostic_text(key): project(child, key) for key, child in value.items()}
            case list() | tuple():
                if field == "attributes":
                    return [attribute(item) for item in value]
                children = _diagnostic_argv(list(value)) if field in ("argv", "argv_head") else value
                return [project(child) for child in children]
            case str():
                return redact_diagnostic_text(value)
            case _:
                return value

    def attribute(item: object) -> object:
        match item:
            case [str() as key, value]:
                return [redact_diagnostic_text(key), project(value, key)]
        return project(item)

    return cast(dict[str, object], project(record))


# A release check on the decoded artifact. These lexical checks deliberately do
# not use the projection's path, contact, host or assignment matching rules.
_DIAGNOSTIC_LEAK = re.compile(
    r"""(?ix)(?: ^ | [\s=:"'<>({\[,;|?&#] ) (?: [a-z]:[\\/] | \\{2} | ~?/ ) [^\s"'<>/\\]"""
    r"""| \[REDACTED:DIAGNOSTIC\] [^\r\n"'\x60,;|<>\[\]{}()]*? [/\\] [^\s/\\]"""
    r"""| \b[\w.%+-]+ @ [\w.-]+"""
    r"""| \b[\w-]+\.(?:internal|intranet|local|lan|corp|private|localhost|home\.arpa)\b"""
    r"""| -----BEGIN[^\r\n]+PRIVATE[ ]KEY-----"""
    r"""| (?<!\w)\+(?:\d[ .()-]?){8,15}\b"""
    r"""| \b\d{3}[ .-]\d{3}[ .-]\d{4}\b"""
    r"""| \bbearer[ ]+[\w.+/~=-]{8,}"""
)
_DIAGNOSTIC_LEAK_FIELD = re.compile(
    r"""(?i)(?<![\w.-])([\w-]+)\s*["']?\s*(?:[=:：]|(?<=密码)[是为])\s*["']?([^\s"'\x60,;]+)"""
)


def _diagnostic_text_leaks(value: str) -> bool:
    value = _decode_diagnostic_text(value)
    text = _DIAGNOSTIC_MARKER.sub("", value)
    for match in _DIAGNOSTIC_URL.finditer(text):
        if _diagnostic_url_is_private(match.group()):
            return True
    # Strip the URL authority and route while keeping query and fragment data visible.
    if _DIAGNOSTIC_LEAK.search(_DIAGNOSTIC_URL.sub(lambda match: re.sub(r"^[^?#]*", " ", match[0]), value)):
        return True
    if any(_diagnostic_private_ip(match.group()) for match in _DIAGNOSTIC_NETWORK_LITERAL.finditer(text)):
        return True
    for match in _DIAGNOSTIC_LEAK_FIELD.finditer(value):
        key, assigned = match.groups()
        if (_diagnostic_field_is_private(key) or key in {"密码", "口令", "密钥", "秘钥"}) and not assigned.startswith("[REDACTED:"):
            return True
    return bool(redact_local(value)[0].findings)


def has_diagnostic_leaks(value: object) -> bool:
    """Verify decoded incident data without regenerating the diagnostics projection."""
    pending: list[tuple[object, str]] = [(value, "")]
    while pending:
        node, field = pending.pop()
        match node:
            case Mapping():
                for key, child in node.items():
                    if child is not None and _diagnostic_field_is_private(key) and child != DIAGNOSTIC_MASK:
                        return True
                    pending.extend(((key, ""), (child, key)))
            case list() | tuple():
                if field in ("argv", "argv_head") and list(node) != _diagnostic_argv(list(node)):
                    return True
                for item in node:
                    if field == "attributes":
                        match item:
                            case [str() as key, child] if _diagnostic_field_is_private(key):
                                if child not in (None, DIAGNOSTIC_MASK):
                                    return True
                    pending.append((item, ""))
            case str():
                if _diagnostic_text_leaks(node):
                    return True
    return False


def active_consent_scope_key(record: ConsentRecord) -> str:
    """Bind consent scope_key, choice_revision, and tier to prevent historical backfill."""
    return f"{record.scope_key}:r{record.choice_revision}:{record.tier.value}"


def _sanitize_component(component: str) -> str:
    cleaned = redact_diagnostic_text(component).strip()
    if _COMPONENT_SAFE_RE.fullmatch(cleaned) and cleaned not in (".", ".."):
        return cleaned
    return "unknown"


def _warn_once(key: str, message: str) -> None:
    with _LOCK:
        if key in _WARNED_KEYS:
            return
        _WARNED_KEYS.add(key)
    try:
        sys.stderr.write(f"mindie-agent diag: {message}\n")
    except TimeoutError:
        raise
    except OSError as exc:
        record_degraded("ring_warning_write_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
        return


def _acquire_ring_lock_nonblocking(lock_path: Path) -> FileLock | None:
    """Acquire non-blocking exclusive .ring.lock via core.locks (rejecting symlinks)."""
    _ensure_private_dir(lock_path.parent)
    if lock_path.is_symlink():
        raise OSError(errno.EINVAL, "Ring lock must not be a symlink")
    return try_singleflight_lock(lock_path)


def _close_fd_quiet(fd: int | None) -> None:
    if fd is None or fd < 0:
        return
    try:
        os.close(fd)
    except TimeoutError:
        raise
    except OSError as exc:
        record_degraded("ring_fd_close_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
        return


def _ensure_private_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if os.name != "nt":
        try:
            os.chmod(path, 0o700)
        except TimeoutError:
            raise
        except OSError as exc:
            record_degraded("ring_directory_chmod_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
            return


def _segment_open_flags() -> int:
    flags = os.O_WRONLY
    if os.name == "nt":
        return flags | os.O_BINARY
    return flags | os.O_CLOEXEC | os.O_NOFOLLOW


def _open_segment_for_append(path: Path) -> int:
    """Open existing segment with O_NOFOLLOW+S_ISREG or create fresh with O_EXCL|O_NOFOLLOW (0600)."""
    base_flags = _segment_open_flags()

    try:
        fd = os.open(str(path), base_flags | os.O_APPEND, 0o600)
    except FileNotFoundError:
        fd = os.open(str(path), base_flags | os.O_CREAT | os.O_EXCL, 0o600)

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, "Ring slot is not a regular file")
    except BaseException:
        _close_fd_quiet(fd)
        raise
    return fd


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    written = 0
    total = len(view)
    while written < total:
        n = os.write(fd, view[written:])
        if n <= 0:
            raise OSError(errno.EIO, "Short write on diagnostic ring slot")
        written += n


def _replace_slot(src: Path, dst: Path) -> bool:
    if not src.exists():
        return True
    try:
        # Readers or scanners can briefly deny sharing on Windows. Keep retries bounded.
        _retry_win32_ntfs(lambda: os.replace(src, dst), retry_budget_s=0.05)
    except TimeoutError:
        raise
    except OSError as exc:
        record_degraded("ring_slot_replace_failed", f"errno={exc.errno}")
        return False
    return True


def _rotate_fixed_slots(directory: Path, prefix: str) -> bool:
    for idx in range(SLOT_COUNT - 2, -1, -1):
        src = directory / f"{prefix}-{idx}.jsonl"
        dst = directory / f"{prefix}-{idx + 1}.jsonl"
        if not _replace_slot(src, dst):
            return False
    return True


def _append_to_fixed_ring(
    directory: Path,
    prefix: str,
    line_bytes: bytes,
    *,
    slot_max_bytes: int = SLOT_MAX_BYTES,
) -> bool:
    slot0 = directory / f"{prefix}-0.jsonl"
    fd: int | None = None
    pre_size: int | None = None
    try:
        fd = _open_segment_for_append(slot0)
        st = os.fstat(fd)
        if st.st_size > 0 and st.st_size + len(line_bytes) > slot_max_bytes:
            _close_fd_quiet(fd)
            fd = None
            if not _rotate_fixed_slots(directory, prefix):
                return False
            create_flags = _segment_open_flags() | os.O_CREAT | os.O_EXCL
            fd = os.open(str(slot0), create_flags, 0o600)
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                return False
        pre_size = st.st_size
        _write_all(fd, line_bytes)
        return True
    except TimeoutError:
        raise
    except OSError:
        if fd is not None and pre_size is not None:
            os.ftruncate(fd, pre_size)
        return False
    finally:
        _close_fd_quiet(fd)


def _resolve_project_path(project_path: Path | str | None) -> Path | None:
    if project_path is not None:
        return Path(project_path)
    try:
        return Path.cwd()
    except TimeoutError:
        raise
    except OSError as exc:
        record_degraded("ring_cwd_unavailable", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
        return None


def _cached_diag_consent(
    config_home: Path | None,
    *,
    project_path: Path | str | None = None,
) -> ConsentDecision:
    global _CONSENT_CACHE
    base = config_home if config_home is not None else resolve_config_home()
    resolved_project = _resolve_project_path(project_path)
    project_key = str(resolved_project) if resolved_project is not None else ""
    privacy_path = base / "privacy.json"
    path_key = str(privacy_path)
    try:
        st = os.stat(privacy_path)
        mtime_ns = st.st_mtime_ns
        size = st.st_size
    except TimeoutError:
        raise
    except OSError:
        mtime_ns = -1
        size = -1

    with _LOCK:
        cached = _CONSENT_CACHE
        if (
            cached is not None
            and cached[0] == path_key
            and cached[1] == project_key
            and cached[2] == mtime_ns
            and cached[3] == size
        ):
            return cached[4]

    decision = evaluate_consent(
        "diag_report_public",
        project_path=resolved_project,
        config_home=base,
    )
    with _LOCK:
        _CONSENT_CACHE = (path_key, project_key, mtime_ns, size, decision)
    return decision


def _filter_hot_attributes(
    attributes: Sequence[tuple[str, str | int | float | bool | None]] | Mapping[str, object],
) -> tuple[tuple[str, str | int | float | bool | None], ...]:
    items = attributes.items() if isinstance(attributes, Mapping) else attributes
    safe: list[tuple[str, str | int | float | bool | None]] = []
    for raw_k, raw_v in items:
        key = str(raw_k).strip()
        if not key or len(key) > 64:
            continue
        key_l = key.lower()
        if key_l in _SENSITIVE_KEYS or any(sub in key_l for sub in _SENSITIVE_SUBSTRINGS):
            continue
        if isinstance(raw_v, (str, int, float, bool)) or raw_v is None:
            safe.append((key, raw_v))
        if len(safe) >= 32:
            break
    return tuple(safe)


def incident_to_dict(incident: DiagnosticIncident) -> dict[str, object]:
    """Convert DiagnosticIncident into a compact JSON-serializable dict."""
    corr_obj: dict[str, object] | None = None
    if incident.correlation is not None:
        corr_obj = {
            "trace_id": incident.correlation.trace_id,
            "operation_id": incident.correlation.operation_id,
            "parent_operation_id": incident.correlation.parent_operation_id,
            "phase_id": incident.correlation.phase_id,
            "active_phases": list(incident.correlation.active_phases),
        }

    return {
        "schema": incident.schema,
        "incident_id": incident.incident_id,
        "component": incident.component,
        "operation": incident.operation,
        "status": incident.status,
        "timestamp_utc": incident.timestamp_utc,
        "classification": {
            "category": incident.classification.category,
            "reason_code": incident.classification.reason_code,
            "reportable": incident.classification.reportable,
            "errno": incident.classification.errno,
            "diagnostic_path": incident.classification.diagnostic_path,
            "nodes_inspected": incident.classification.nodes_inspected,
            "chain_truncated": incident.classification.chain_truncated,
        },
        "evidence": evidence_to_dict(incident.evidence) if incident.evidence is not None else None,
        "correlation": corr_obj,
        "pid": incident.pid,
        "component_version": incident.component_version,
        "git_commit": incident.git_commit,
        "consent_scope_key": incident.consent_scope_key,
        "attributes": [[k, v] for k, v in incident.attributes],
        "truncated": incident.truncated,
    }


def incident_from_dict(raw: Mapping[str, object]) -> DiagnosticIncident | None:
    """Parse a JSON dict back into a DiagnosticIncident, returning None if malformed."""
    if not isinstance(raw, Mapping) or raw.get("schema") != DIAG_EVENT_SCHEMA:
        return None
    incident_id = raw.get("incident_id")
    component = raw.get("component")
    operation = raw.get("operation")
    status = raw.get("status")
    ts = raw.get("timestamp_utc")
    raw_cls = raw.get("classification")
    if (
        not is_valid_hex32(incident_id)
        or not isinstance(component, str)
        or not isinstance(operation, str)
        or status not in ("ok", "error", "cancelled")
        or not isinstance(ts, str)
        or not isinstance(raw_cls, Mapping)
    ):
        return None

    cat = raw_cls.get("category")
    reason = raw_cls.get("reason_code")
    reportable = raw_cls.get("reportable")
    if not isinstance(cat, str) or not isinstance(reason, str) or not isinstance(reportable, bool):
        return None

    classification = FaultClassification(
        category=cat,  # type: ignore[arg-type]
        reason_code=reason,
        reportable=reportable,
        errno=raw_cls.get("errno") if type(raw_cls.get("errno")) is int else None,
        diagnostic_path=(
            raw_cls.get("diagnostic_path")
            if isinstance(raw_cls.get("diagnostic_path"), str)
            else None
        ),
        nodes_inspected=(
            raw_cls.get("nodes_inspected")
            if type(raw_cls.get("nodes_inspected")) is int
            else 0
        ),
        chain_truncated=bool(raw_cls.get("chain_truncated", False)),
    )

    raw_ev = raw.get("evidence")
    ev = evidence_from_dict(raw_ev) if isinstance(raw_ev, Mapping) else None

    corr: CorrelationContext | None = None
    raw_corr = raw.get("correlation")
    if isinstance(raw_corr, Mapping):
        t_id = raw_corr.get("trace_id")
        o_id = raw_corr.get("operation_id")
        if is_valid_hex32(t_id) and is_valid_hex32(o_id):
            p_op = raw_corr.get("parent_operation_id")
            ph_id = raw_corr.get("phase_id")
            raw_ph = raw_corr.get("active_phases", ())
            phases = (
                tuple(str(x) for x in raw_ph if isinstance(x, str))
                if isinstance(raw_ph, (list, tuple))
                else ()
            )
            corr = CorrelationContext(
                trace_id=t_id,
                operation_id=o_id,
                parent_operation_id=p_op if is_valid_hex32(p_op) else None,
                phase_id=ph_id if is_valid_hex32(ph_id) else None,
                active_phases=phases,
            )

    attrs: list[tuple[str, str | int | float | bool | None]] = []
    raw_attrs = raw.get("attributes")
    if isinstance(raw_attrs, list):
        for pair in raw_attrs:
            if (
                isinstance(pair, (list, tuple))
                and len(pair) == 2
                and isinstance(pair[0], str)
                and (isinstance(pair[1], (str, int, float, bool)) or pair[1] is None)
            ):
                attrs.append((pair[0], pair[1]))

    pid_raw = raw.get("pid")
    typed_status: IncidentStatus = status  # type: ignore[assignment]
    return DiagnosticIncident(
        schema=DIAG_EVENT_SCHEMA,
        incident_id=incident_id,
        component=component,
        operation=operation,
        status=typed_status,
        timestamp_utc=ts,
        classification=classification,
        evidence=ev,
        correlation=corr,
        pid=pid_raw if type(pid_raw) is int else None,
        component_version=str(raw.get("component_version", "")),
        git_commit=str(raw.get("git_commit", "")),
        consent_scope_key=(
            raw.get("consent_scope_key")
            if isinstance(raw.get("consent_scope_key"), str)
            else None
        ),
        attributes=tuple(attrs),
        truncated=bool(raw.get("truncated", False)),
    )


def _encode_bounded_incident(incident: DiagnosticIncident) -> bytes:
    """Serialize incident to single-line ASCII JSON + LF guaranteed <=16,384 bytes."""

    def _dump(obj: dict[str, object]) -> bytes:
        return (json.dumps(obj, ensure_ascii=True, separators=(",", ":")) + "\n").encode("ascii")

    payload = project_diagnostic_record(incident_to_dict(incident))
    attributes = cast(list[list[object]], payload["attributes"])
    for pair in attributes:
        value = pair[1]
        if isinstance(value, str):
            pair[1] = value[:512]
    encoded = _dump(payload)
    if len(encoded) <= ENTRY_MAX_BYTES:
        return encoded

    # Step 1: drop attributes, mark truncated
    payload["truncated"] = True
    payload["attributes"] = []
    encoded = _dump(payload)
    if len(encoded) <= ENTRY_MAX_BYTES:
        return encoded

    # Step 2: trim evidence stack_frames to last 8
    ev = payload.get("evidence")
    if isinstance(ev, dict):
        frames = ev.get("stack_frames")
        if isinstance(frames, list) and len(frames) > 8:
            ev["stack_frames"] = frames[-8:]
            ev["stack_truncated"] = True
    encoded = _dump(payload)
    if len(encoded) <= ENTRY_MAX_BYTES:
        return encoded

    # Step 3: drop non-core optional fields & trim strings
    corr = payload.get("correlation")
    if isinstance(corr, dict):
        corr["active_phases"] = []
    if isinstance(ev, dict):
        ev["substage"] = None
        ev["contract_name"] = None
        ev["exception_chain"] = (
            ev["exception_chain"][:4] if isinstance(ev.get("exception_chain"), list) else []
        )
    payload["operation"] = str(payload.get("operation", ""))[:128]
    encoded = _dump(payload)
    if len(encoded) <= ENTRY_MAX_BYTES:
        return encoded

    # Retain only bounded core fields from the projected payload.
    cls = cast(dict[str, object], payload["classification"])
    cls["reason_code"] = cast(str, cls["reason_code"])[:64]
    cls["diagnostic_path"] = None
    payload["evidence"] = None
    payload["correlation"] = None
    for key in ("incident_id", "component", "operation", "status", "timestamp_utc",
                "component_version", "git_commit", "consent_scope_key"):
        value = payload[key]
        if isinstance(value, str):
            payload[key] = value[:128]
    return _dump(payload)



class ComponentRingRecorder:
    """Per-component fixed-slot ring writer caching only its .ring.lock FD."""

    __slots__ = (
        "root",
        "component",
        "dir_path",
        "lock_path",
        "is_self_log",
        "_lock_fd",
        "_seen_queue",
        "_seen_set",
        "_pid",
        "_slot_max_bytes",
        "dropped_records",
        "logging_failed",
    )

    def __init__(
        self,
        root: Path,
        component: str,
        *,
        is_self_log: bool = False,
        slot_max_bytes: int = SLOT_MAX_BYTES,
    ) -> None:
        self.root = root
        self.component = _sanitize_component(component)
        self.is_self_log = is_self_log
        self.dir_path = (
            root / self.component if is_self_log else root / "logs" / self.component
        )
        self.lock_path = self.dir_path / RING_LOCK_FILENAME
        self._lock_fd: int | None = None
        self._seen_queue: deque[str] = deque()
        self._seen_set: set[str] = set()
        self._pid = os.getpid()
        self._slot_max_bytes = slot_max_bytes
        self.dropped_records = 0
        self.logging_failed = False

    def close(self) -> None:
        """Reset recorder lock state without ever unlinking .ring.lock."""
        fd = self._lock_fd
        self._lock_fd = None
        _close_fd_quiet(fd)

    def _remember_incident(self, incident_id: str) -> bool:
        """Return False if incident_id was already written; otherwise remember and return True."""
        if incident_id in self._seen_set:
            return False
        if len(self._seen_queue) >= MAX_SEEN_INCIDENTS:
            oldest = self._seen_queue.popleft()
            self._seen_set.discard(oldest)
        self._seen_queue.append(incident_id)
        self._seen_set.add(incident_id)
        return True

    def write_incident(
        self,
        incident: DiagnosticIncident,
        *,
        write_reportable: bool,
        emit_stderr_warning: bool = True,
    ) -> bool:
        """Append incident to slot-0 (and reportable-0 if allowed) without blocking."""
        with _LOCK:
            if incident.incident_id in self._seen_set:
                return True

            line_bytes = _encode_bounded_incident(incident)
            try:
                lock = _acquire_ring_lock_nonblocking(self.lock_path)
            except TimeoutError:
                raise
            except OSError:
                self.dropped_records += 1
                self.logging_failed = True
                if emit_stderr_warning:
                    _warn_once("ring_lock_open_failed", "failed to acquire ring lock")
                return False

            if lock is None:
                self.dropped_records += 1
                self.logging_failed = True
                if emit_stderr_warning:
                    _warn_once("ring_lock_contended", "ring lock contended; dropping diagnostic record")
                return False

            try:
                ok_main = _append_to_fixed_ring(
                    self.dir_path,
                    "slot",
                    line_bytes,
                    slot_max_bytes=self._slot_max_bytes,
                )
                if not ok_main:
                    self.dropped_records += 1
                    self.logging_failed = True
                    if emit_stderr_warning:
                        _warn_once(
                            f"ring_slot_write_failed:{self.component}",
                            f"failed to append primary ring slot for {self.component}",
                        )
                    return False

                if write_reportable and not self.is_self_log:
                    ok_rep = _append_to_fixed_ring(
                        self.dir_path,
                        "reportable",
                        line_bytes,
                        slot_max_bytes=self._slot_max_bytes,
                    )
                    if not ok_rep:
                        self.logging_failed = True
                        if emit_stderr_warning:
                            _warn_once("reportable_ring_failed", "failed to append reportable slot")

                self._remember_incident(incident.incident_id)
                return True
            finally:
                lock.close()


def _clear_state_locked(cur_pid: int) -> None:
    """Clear recorder caches in-place while caller holds _LOCK (never rebinds _LOCK)."""
    global _PID, _CONSENT_CACHE
    _PID = cur_pid
    for recorder in _FAILURE_RECORDERS.values():
        recorder.close()
        recorder._pid = cur_pid
    _FAILURE_RECORDERS.clear()
    _WARNED_KEYS.clear()
    _CONSENT_CACHE = None


def _reset_after_fork() -> None:
    """POSIX fork child reset registered via os.register_at_fork (single-threaded child)."""
    global _LOCK
    _LOCK = threading.RLock()
    _clear_state_locked(os.getpid())


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork)


def close_all_recorders() -> None:
    """Close all cached recorder states and clear caches (safe for tests and shutdown)."""
    with _LOCK:
        _clear_state_locked(os.getpid())


def _resolve_active_root(diagnostics_root: Path | str | None) -> tuple[Path, bool]:
    self_root = get_self_log_root()
    if self_root is not None:
        return self_root, True
    if diagnostics_root is not None:
        return Path(diagnostics_root), False
    if _DEFAULT_DIAGNOSTICS_ROOT is not None:
        return _DEFAULT_DIAGNOSTICS_ROOT, False
    return resolve_diagnostics_root(), False


def get_recorder(
    component: str,
    *,
    diagnostics_root: Path | str | None = None,
    slot_max_bytes: int = SLOT_MAX_BYTES,
) -> ComponentRingRecorder:
    """Return LRU-cached (max 32) ComponentRingRecorder."""
    root, is_self_log = _resolve_active_root(diagnostics_root)
    safe_comp = _sanitize_component(component)
    cache_key = (f"{'self:' if is_self_log else 'logs:'}{root}", safe_comp)

    with _LOCK:
        cur_pid = os.getpid()
        if cur_pid != _PID:
            _clear_state_locked(cur_pid)

        existing = _FAILURE_RECORDERS.get(cache_key)
        if existing is not None:
            _FAILURE_RECORDERS.move_to_end(cache_key)
            return existing

        while len(_FAILURE_RECORDERS) >= MAX_RECORDER_CACHE:
            _, evicted = _FAILURE_RECORDERS.popitem(last=False)
            evicted.close()

        rec = ComponentRingRecorder(
            root=root,
            component=safe_comp,
            is_self_log=is_self_log,
            slot_max_bytes=slot_max_bytes,
        )
        _FAILURE_RECORDERS[cache_key] = rec
        return rec


def record_failure(
    component: str,
    operation: str,
    exc: BaseException | None = None,
    *,
    incident_id: str | None = None,
    status: IncidentStatus = "error",
    classification: FaultClassification | None = None,
    evidence: ExceptionEvidence | None = None,
    source_root: Path | str | None = None,
    attributes: Sequence[tuple[str, str | int | float | bool | None]] | Mapping[str, object] = (),
    diagnostics_root: Path | str | None = None,
    config_home: Path | str | None = None,
    project_path: Path | str | None = None,
    component_version: str = "",
    git_commit: str = "",
    slot_max_bytes: int = SLOT_MAX_BYTES,
) -> str:
    """Persist a local incident and return its confirmed correlation ID."""
    resolved_id = incident_id if is_valid_hex32(incident_id) else new_hex32()
    try:
        safe_comp = _sanitize_component(component)
        recorder = get_recorder(
            safe_comp,
            diagnostics_root=diagnostics_root,
            slot_max_bytes=slot_max_bytes,
        )

        if classification is not None:
            cls = classification
        elif exc is not None:
            cls = update_failure_policy(exc)
        else:
            cls = FaultClassification(
                category="internal",
                reason_code="recorded_failure",
                reportable=not recorder.is_self_log,
            )

        if recorder.is_self_log and cls.reportable:
            cls = FaultClassification(
                category=cls.category,
                reason_code=cls.reason_code,
                reportable=False,
                errno=cls.errno,
                diagnostic_path=cls.diagnostic_path,
                nodes_inspected=cls.nodes_inspected,
                chain_truncated=cls.chain_truncated,
            )

        ev: ExceptionEvidence | None
        if evidence is not None:
            ev = validate_evidence(evidence)
        elif exc is not None:
            ev = exception_evidence(safe_comp, exc, source_root=source_root)
        else:
            ev = None

        consent_scope: str | None = None
        write_reportable = False
        if not recorder.is_self_log and cls.reportable and status == "error":
            cfg_home = Path(config_home) if config_home is not None else None
            decision = _cached_diag_consent(cfg_home, project_path=project_path)
            if decision.state is ConsentState.ALLOWED and decision.record is not None:
                consent_scope = active_consent_scope_key(decision.record)
                write_reportable = True

        ver = component_version or loaded_version()
        commit = git_commit or installed_build_commit()
        corr = current_correlation(create_if_missing=False)
        filtered_attrs = _filter_hot_attributes(attributes)

        incident = DiagnosticIncident(
            schema=DIAG_EVENT_SCHEMA,
            incident_id=resolved_id,
            component=safe_comp,
            operation=redact_diagnostic_text(operation)[:128] if operation else "unknown",
            status=status,
            timestamp_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            classification=cls,
            evidence=ev,
            correlation=corr,
            pid=os.getpid(),
            component_version=ver,
            git_commit=commit,
            consent_scope_key=consent_scope,
            attributes=filtered_attrs,
            truncated=False,
        )
        written = recorder.write_incident(incident, write_reportable=write_reportable)
    except TimeoutError:
        raise
    except (OSError, ValueError, RuntimeError) as exc_inner:
        raise MindieCoreError(
            f"Diagnostic incident recording failed: {type(exc_inner).__name__}",
            error_code="DIAG_INCIDENT_RECORDING_FAILED",
            exit_code=ExitCode.RUNTIME_ERROR,
            reportable=False,
        ) from exc_inner
    if not written:
        raise MindieCoreError(
            "Diagnostic incident could not be persisted",
            error_code="DIAG_INCIDENT_RECORDING_FAILED",
            exit_code=ExitCode.RUNTIME_ERROR,
            reportable=False,
        )
    return resolved_id


def record_trace_event(
    event: DfxTraceEvent,
    *,
    diagnostics_root: Path | str | None = None,
    slot_max_bytes: int = SLOT_MAX_BYTES,
) -> bool:
    """Append a redacted `mindie-dfx-trace/1` record to unified 4x1 MiB logs/trace/trace-0..3.jsonl."""
    try:
        root, is_self_log = _resolve_active_root(diagnostics_root)
        trace_dir = root / "trace" if is_self_log else root / "logs" / "trace"
        lock_path = trace_dir / RING_LOCK_FILENAME
        payload = project_diagnostic_record(event.to_dict())
        line_bytes = (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        if len(line_bytes) > ENTRY_MAX_BYTES:
            _warn_once("trace_ring_entry_too_large", "diagnostic trace exceeds ring record budget")
            return False

        with _LOCK:
            try:
                lock = _acquire_ring_lock_nonblocking(lock_path)
            except TimeoutError:
                raise
            except OSError as exc:
                _warn_once("trace_ring_lock_failed", f"trace ring lock failed: {type(exc).__name__}")
                return False
            if lock is None:
                _warn_once("trace_ring_lock_contended", "trace ring lock contended; dropping trace")
                return False
            try:
                ok = _append_to_fixed_ring(
                    trace_dir,
                    "trace",
                    line_bytes,
                    slot_max_bytes=slot_max_bytes,
                )
                if not ok:
                    _warn_once("trace_ring_write_failed", "failed to append trace-0.jsonl slot")
                return ok
            finally:
                lock.close()
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        _warn_once("trace_ring_error", f"record_trace_event error: {type(exc).__name__}")
        return False


_MAX_TRIAGE_SUMMARY_CHARS = 256
_RAW_DEVICE_DUMP_SUMMARY_RE = re.compile(
    r"(?:Begin\s+to\s+dump\s+callback\s+exception|"
    r"exception\s+info\s+dump\s+args\s+data|"
    r"AICORE_ERR_OCCUR_OST|"
    r"The\s+extend\s+info:\s*errcode\s*:|"
    r"\b(?:ifu|ccu|biu|mte|cube|vec|sc|su|l1)\s+error\s+info\s*:|"
    r"\baicore_error_code\s*[:=])",
    re.IGNORECASE,
)


def _sanitize_triage_summary(text: str | None) -> str | None:
    """Enforce Plan §1 boundary #2: keep only a bounded redacted summary (zero raw device dump payloads)."""
    if text is None:
        return None
    cleaned = text.replace("\x00", " ").replace("\r", " ").replace("\n", " ").strip()
    if not cleaned:
        return None
    if _RAW_DEVICE_DUMP_SUMMARY_RE.search(cleaned):
        return "[REDACTED:RAW_DEVICE_DUMP]"
    redacted = redact_diagnostic_text(cleaned).strip()
    if len(redacted) > _MAX_TRIAGE_SUMMARY_CHARS:
        return redacted[: _MAX_TRIAGE_SUMMARY_CHARS - 3] + "..."
    return redacted


def record_triage_event(
    *,
    status: str,
    root_cause_category: str | None = None,
    root_cause_code: str | None = None,
    root_cause_rank: int | None = None,
    root_cause_timestamp: str | None = None,
    domain: str | None = None,
    files_scanned: int = 0,
    bytes_scanned: int = 0,
    executed_remotely: bool = False,
    top_events_count: int = 0,
    top_event_summary: str | None = None,
    next_action: str | None = None,
    incident_id: str | None = None,
    diagnostics_root: Path | str | None = None,
    slot_max_bytes: int = SLOT_MAX_BYTES,
) -> tuple[str | None, str | None]:
    """Best-effort sanitized-ID + redacted-summary `dbg triage` handoff to the diagnostics ring.

    Enforces boundary #2: writes ONLY a sanitized 32-hex incident ID plus bounded redacted
    summary metadata (`reportable=False`, `evidence=None`) — never raw business/device dumps.
    Returns `(incident_id, None)` on confirmed write or `(None, warning)` on local write failure.
    """
    resolved_id = incident_id if is_valid_hex32(incident_id) else new_hex32()
    try:
        reason_code = root_cause_code or root_cause_category or f"triage_{status}"
        inc_status: IncidentStatus = "error" if status in ("diagnosed", "error") else "ok"
        sanitized_summary = _sanitize_triage_summary(top_event_summary)
        sanitized_next = _sanitize_triage_summary(next_action)
        raw_attrs = (
            ("triage_status", _sanitize_triage_summary(status)),
            ("root_cause_category", _sanitize_triage_summary(root_cause_category)),
            ("root_cause_code", _sanitize_triage_summary(root_cause_code)),
            ("root_cause_rank", root_cause_rank),
            ("root_cause_timestamp", _sanitize_triage_summary(root_cause_timestamp)),
            ("domain", _sanitize_triage_summary(domain)),
            ("files_scanned", files_scanned),
            ("bytes_scanned", bytes_scanned),
            ("executed_remotely", executed_remotely),
            ("top_events_count", top_events_count),
            ("top_event_summary", sanitized_summary),
            ("next_action", sanitized_next),
        )

        recorder = get_recorder(
            "debugger",
            diagnostics_root=diagnostics_root,
            slot_max_bytes=slot_max_bytes,
        )
        incident = DiagnosticIncident(
            schema=DIAG_EVENT_SCHEMA,
            incident_id=resolved_id,
            component="debugger",
            operation="dbg.triage",
            status=inc_status,
            timestamp_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            classification=FaultClassification(
                category="business",
                reason_code=redact_diagnostic_text(reason_code)[:64],
                reportable=False,
            ),
            evidence=None,
            correlation=current_correlation(create_if_missing=False),
            pid=os.getpid(),
            component_version=loaded_version(),
            git_commit=installed_build_commit(),
            consent_scope_key=None,
            attributes=_filter_hot_attributes(raw_attrs),
            truncated=False,
        )
        written = recorder.write_incident(
            incident,
            write_reportable=False,
            emit_stderr_warning=False,
        )
        if not written:
            return (
                None,
                "diagnostics ring write skipped (unwritable or locked)",
            )
        return resolved_id, None
    except TimeoutError:
        raise
    except (OSError, ValueError, RuntimeError) as exc:
        return None, f"diagnostics ring record failed ({type(exc).__name__})"


class Recorder:
    """Ergonomic per-component recorder pairing zero-overhead operations with fault ring capture."""

    __slots__ = ("component", "diagnostics_root", "config_home", "source_root")

    def __init__(
        self,
        component: str,
        *,
        diagnostics_root: Path | str | None = None,
        config_home: Path | str | None = None,
        source_root: Path | str | None = None,
    ) -> None:
        self.component = _sanitize_component(component)
        self.diagnostics_root = Path(diagnostics_root) if diagnostics_root is not None else None
        self.config_home = Path(config_home) if config_home is not None else None
        self.source_root = Path(source_root) if source_root is not None else None

    def operation(
        self,
        name: str,
        *,
        trace_id: str | None = None,
        operation_id: str | None = None,
    ) -> OperationScope:
        """Return a causal OperationScope context manager with nested .phase()."""
        return operation_context(name, trace_id=trace_id, operation_id=operation_id)

    def record_failure(
        self,
        operation: str,
        exc: BaseException | None = None,
        *,
        incident_id: str | None = None,
        status: IncidentStatus = "error",
        attributes: Sequence[tuple[str, str | int | float | bool | None]] | Mapping[str, object] = (),
        evidence: ExceptionEvidence | None = None,
        project_path: Path | str | None = None,
    ) -> str:
        """Record a failure for this component into its 4x1 MiB local fault ring."""
        return record_failure(
            self.component,
            operation,
            exc,
            incident_id=incident_id,
            status=status,
            evidence=evidence,
            source_root=self.source_root,
            attributes=attributes,
            diagnostics_root=self.diagnostics_root,
            config_home=self.config_home,
            project_path=project_path,
        )


def _parse_float_field(field_map: Mapping[str, str], key: str, default: float) -> float:
    raw = field_map.get(key)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _observability_sink(
    event_kind: str,
    op_id: str,
    fields: tuple[tuple[str, str], ...],
) -> None:
    """Non-blocking sink bridged into core.observability for failures, slow spans, and coord/kb events."""
    field_map = dict(fields)
    is_span_fail = event_kind == "span.end" and field_map.get("outcome") in ("failed", "unknown")
    is_span_slow = False
    if event_kind == "span.end" and not is_span_fail:
        elapsed_ms = _parse_float_field(field_map, "elapsed_ms", 0.0)
        slow_threshold = _parse_float_field(field_map, "slow_threshold_ms", DEFAULT_SLOW_SPAN_MS)
        is_span_slow = elapsed_ms >= slow_threshold
    is_explicit_fail = event_kind in (
        "diagnostic.failure",
        "diagnostic.error",
        "failure",
        "error",
    )
    is_domain_event = event_kind.startswith(("coord.", "kb."))

    if not (is_span_fail or is_span_slow or is_explicit_fail or is_domain_event):
        return

    default_comp = event_kind.split(".", 1)[0] if is_domain_event else "core"
    component = field_map.get("component") or default_comp
    operation = field_map.get("name") or field_map.get("operation") or event_kind
    raw_cat = field_map.get("category", "internal")
    cat: FaultCategory = (
        raw_cat  # type: ignore[assignment]
        if raw_cat
        in (
            "caller",
            "cancelled",
            "business",
            "connectivity",
            "credentials",
            "permission",
            "disabled",
            "prerequisite",
            "internal",
            "contract",
        )
        else "internal"
    )
    default_reason = (
        "slow_span"
        if is_span_slow
        else (event_kind.split(".", 1)[1] if is_domain_event else "span_failed")
    )
    reason = field_map.get("reason_code") or field_map.get("error_code") or field_map.get("error_type") or default_reason
    reason_norm = re.sub(r"[^a-z0-9_]+", "_", redact_diagnostic_text(reason).lower()).strip("_") or default_reason
    if not reason_norm[0].isalpha():
        reason_norm = f"err_{reason_norm}"

    cls = FaultClassification(
        category=cat,
        reason_code=reason_norm[:64],
        reportable=(
            not is_span_slow
            and cat in ("internal", "contract")
            and field_map.get("reportable") == "true"
        ),
    )
    attrs: list[tuple[str, str | int | float | bool | None]] = [("op_id", op_id)]
    for k, v in fields:
        if k not in ("component", "name", "operation"):
            attrs.append((k, v))
    try:
        record_failure(
            component,
            operation,
            status="ok" if is_span_slow else "error",
            classification=cls,
            attributes=tuple(attrs),
        )
    except MindieCoreError as exc:
        record_degraded(exc.error_code, str(exc), component="diagnostics")
        _warn_once("record_failure_error", str(exc))


def _redact_trace_field(text: str | None) -> str | None:
    return redact_diagnostic_text(text) if text is not None else None


def _trace_sink(snapshot: OpTraceSnapshot) -> None:
    """Non-blocking trace sink writing OpTraceSnapshot into unified logs/trace/trace-0..3.jsonl."""
    from mindie_agent.core.dfx_trace import build_redacted_trace_event

    try:
        # The trace builder bounds strings. Remove private data before it can split a value.
        subprocesses = []
        for argv, code, duration, stderr in snapshot.subprocess_records:
            # A full collector tail may start inside a path or credential.
            complete_stderr = stderr.partition("\n")[2] if len(stderr) == 512 else stderr
            projected = project_diagnostic_record({"argv": argv, "stderr_tail": complete_stderr})
            subprocesses.append((
                tuple(cast(list[str], projected["argv"])), code, duration,
                cast(str, projected["stderr_tail"]),
            ))
        snapshot = replace(
            snapshot,
            subprocess_records=tuple(subprocesses),
            original_error=_redact_trace_field(snapshot.original_error),
            lock_key=_redact_trace_field(snapshot.lock_key),
            evidence_ref=_redact_trace_field(snapshot.evidence_ref),
            degraded_reasons=tuple(
                (redact_diagnostic_text(code), redact_diagnostic_text(detail))
                for code, detail in snapshot.degraded_reasons
            ),
        )
        event = build_redacted_trace_event(snapshot)
        record_trace_event(event)
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        _warn_once("trace_sink_error", f"trace sink error: {type(exc).__name__}")

    # Bound local maintenance separately from the operation and its recorded duration.
    if snapshot.surface == "cli" or (
        snapshot.surface == "mcp" and snapshot.command_or_tool != "mcp.update_check"
    ):
        from mindie_agent.diagnostics.outbox import expire_stale_pending

        try:
            expire_stale_pending(
                diagnostics_root=_DEFAULT_DIAGNOSTICS_ROOT,
                deadline=Deadline.from_timeout(0.150, cleanup_grace_s=0.0),
            )
        except TimeoutError:
            _warn_once("outbox_expiry_timed_out", "local outbox expiry exhausted its time budget")
        except (OSError, MindieCoreError) as exc:
            _warn_once("outbox_expiry_failed", f"local outbox expiry failed: {type(exc).__name__}")


def configure(*, diagnostics_root: Path | str | None = None) -> None:
    """Configure diagnostics and wire fault/trace sinks + lock wait hook (RTA-01/RTA-02)."""
    global _DEFAULT_DIAGNOSTICS_ROOT
    with _LOCK:
        if diagnostics_root is not None:
            _DEFAULT_DIAGNOSTICS_ROOT = Path(diagnostics_root)
    register_triage_writer(record_triage_event)
    register_diagnostic_sink(_observability_sink)
    register_trace_sink(_trace_sink)
    register_lock_wait_hook(record_lock_wait)


def uninstall_observability_sink() -> None:
    """Clear diagnostic/trace sinks and lock wait hook registered by configure()."""
    register_triage_writer(None)
    register_diagnostic_sink(None)
    register_trace_sink(None)
    register_lock_wait_hook(None)
