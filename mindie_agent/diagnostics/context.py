# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""In-process ContextVar and bounded cross-subprocess causal correlation context.

[Role] Manages 32-hex trace/operation/phase IDs via ContextVar, bounded (<=2048 B)
MINDIE_DIAGNOSTICS_CONTEXT serialization/parsing, self-log root isolation, and
complete public-issue context stripping.
[Invariants]
- Zero disk I/O, zero locks, zero exceptions on malformed or >2048 B env context.
- Depends only on core.observability, diagnostics.api, and Python stdlib.
- strip_context_for_public_issue removes all correlation, PID, timestamp_utc,
  consent_scope_key, and invocation token fields recursively.
[Timeouts & Locks] Pure in-memory ContextVar operations; zero locks.
[Side-Effect Policy] Zero side effects on import or read paths.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from mindie_agent.core.observability import record_degraded
from mindie_agent.diagnostics.api import CorrelationContext

__all__ = (
    "ENV_CONTEXT_KEY",
    "ENV_INVOCATION_TOKEN_KEY",
    "ISSUE_STRIPPED_KEYS",
    "MAX_ACTIVE_PHASES",
    "MAX_CONTEXT_ENV_BYTES",
    "OperationScope",
    "bind_correlation",
    "bind_self_log_root",
    "child_env_with_context",
    "current_correlation",
    "get_self_log_root",
    "is_valid_hex32",
    "new_hex32",
    "operation_context",
    "parse_context_env",
    "serialize_context_env",
    "strip_context_for_public_issue",
    "strip_issue_text",
)

ENV_CONTEXT_KEY = "MINDIE_DIAGNOSTICS_CONTEXT"
ENV_INVOCATION_TOKEN_KEY = "MINDIE_DIAGNOSTICS_INVOCATION_TOKEN"
MAX_CONTEXT_ENV_BYTES = 2048
MAX_ACTIVE_PHASES = 16
_MAX_PHASE_NAME_LEN = 64

_HEX32_RE = re.compile(r"^[0-9a-f]{32}$")

ISSUE_STRIPPED_KEYS: frozenset[str] = frozenset(
    {
        "timestamp_utc",
        "timestamp",
        "root_cause_timestamp",
        "incident_id",
        "incident_ids",
        "diagnostics_incident_id",
        "local_incident_id",
        "correlation",
        "trace_id",
        "operation_id",
        "parent_operation_id",
        "phase_id",
        "active_phases",
        "pid",
        "ppid",
        "process_id",
        "consent_scope_key",
        ENV_INVOCATION_TOKEN_KEY,
        ENV_INVOCATION_TOKEN_KEY.lower(),
        ENV_CONTEXT_KEY,
        ENV_CONTEXT_KEY.lower(),
    }
)
_ISSUE_IDENTIFIER_KEYS = frozenset(
    {"incident_id", "incident_ids", "diagnostics_incident_id", "local_incident_id",
     "trace_id", "operation_id", "parent_operation_id", "phase_id"}
)
_CLOCK_TIME = r"\d{2}:\d{2}:\d{2}(?:\.\d+(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?"
_SYSLOG_TIMESTAMP = (
    rf"^(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[ \t]+\d{{1,2}}[ \t]+{_CLOCK_TIME}"
)
_LOG_TIMESTAMP = rf"(?:{_SYSLOG_TIMESTAMP}|(?<!\d)\d{{4}}-\d{{2}}-\d{{2}}[-T ]{_CLOCK_TIME})"
_ISSUE_LOCAL_TEXT = re.compile(
    rf"{_LOG_TIMESTAMP}|(?<![\d:]){_CLOCK_TIME}(?!\d|:\d)"
    r"""|\b(?:(?:ppid|pid|process[_ -]?id)["']?\s*(?:[:=]\s*|\s+)["']?\d+)"""
    r"""\b|\b(?:(?:diagnostics|local)[_ -]?)?incident[_ -]?id["']?\s*[:=]\s*["']?[\w-]+""",
    re.IGNORECASE | re.MULTILINE,
)
_LOG_HEADER_PID = re.compile(
    r"(\[(?:ERROR|FATAL|CRITICAL|WARNING|WARN|INFO|DEBUG|EVENT)\]\s+\w+\(\s*)\d+(?=\s*,)"
    rf"|({_LOG_TIMESTAMP}[ \t]+(?:(?:\[REDACTED:[A-Z0-9_]+\]|[\w.-]+)[ \t]+)?[\w.-]+\[)\d+(?=\]:)",
    re.IGNORECASE | re.MULTILINE,
)
_ISSUE_ID_TOKEN = re.compile(r"(?<![0-9a-f])[0-9a-f]{32}(?![0-9a-f])", re.IGNORECASE)


def strip_issue_text(text: str) -> str:
    """Remove local timestamps and labeled process and incident IDs from issue text."""
    text = _LOG_HEADER_PID.sub(r"\1\2[REDACTED:LOCAL_CONTEXT]", text)
    return _ISSUE_LOCAL_TEXT.sub("[REDACTED:LOCAL_CONTEXT]", text)

_TRACE_ID: ContextVar[str | None] = ContextVar("mindie_diag_trace_id", default=None)
_OPERATION_ID: ContextVar[str | None] = ContextVar("mindie_diag_operation_id", default=None)
_PARENT_OPERATION_ID: ContextVar[str | None] = ContextVar(
    "mindie_diag_parent_operation_id", default=None
)
_PHASE_ID: ContextVar[str | None] = ContextVar("mindie_diag_phase_id", default=None)
_ACTIVE_PHASES: ContextVar[tuple[str, ...]] = ContextVar("mindie_diag_active_phases", default=())
_SELF_LOG_ROOT: ContextVar[Path | None] = ContextVar("mindie_diag_self_log_root", default=None)


def new_hex32() -> str:
    """Generate a lowercase 32-hex identifier."""
    return uuid.uuid4().hex


def is_valid_hex32(value: object) -> bool:
    """Return True iff value is a 32-character lowercase hexadecimal string."""
    return isinstance(value, str) and _HEX32_RE.fullmatch(value) is not None


def _sanitize_phase_name(name: str) -> str:
    cleaned = name.strip()
    if len(cleaned) > _MAX_PHASE_NAME_LEN:
        return cleaned[:_MAX_PHASE_NAME_LEN]
    return cleaned


def _push_phase(phases: tuple[str, ...], name: str) -> tuple[str, ...]:
    cleaned = _sanitize_phase_name(name)
    if not cleaned:
        return phases[-MAX_ACTIVE_PHASES:]
    updated = (*phases, cleaned)
    if len(updated) > MAX_ACTIVE_PHASES:
        return updated[-MAX_ACTIVE_PHASES:]
    return updated


def get_self_log_root() -> Path | None:
    """Return the active isolated self-log root for reporter self-faults, if bound."""
    return _SELF_LOG_ROOT.get()


@contextmanager
def bind_self_log_root(path: Path | str | None) -> Iterator[Path | None]:
    """Bind an isolated self-log root preventing reporter self-fault recursion."""
    target = Path(path) if path is not None else None
    token = _SELF_LOG_ROOT.set(target)
    try:
        yield target
    finally:
        _SELF_LOG_ROOT.reset(token)


def parse_context_env(raw: str | None) -> CorrelationContext | None:
    """Parse MINDIE_DIAGNOSTICS_CONTEXT (<=2048 B UTF-8) silently returning None if invalid."""
    if not isinstance(raw, str) or not raw:
        return None
    try:
        raw_bytes = raw.encode("utf-8")
    except UnicodeEncodeError as exc:
        record_degraded("diagnostic_context_encoding_invalid", type(exc).__name__)
        return None
    if len(raw_bytes) > MAX_CONTEXT_ENV_BYTES:
        return None
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        record_degraded("DIAG_CONTEXT_ENV_INVALID", f"{type(exc).__name__}: {exc}")
        return None
    if not isinstance(data, dict):
        return None

    trace_id = data.get("trace_id")
    operation_id = data.get("operation_id")
    if not is_valid_hex32(trace_id) or not is_valid_hex32(operation_id):
        return None

    parent_op = data.get("parent_operation_id")
    if parent_op is not None and not is_valid_hex32(parent_op):
        return None

    phase_id = data.get("phase_id")
    if phase_id is not None and not is_valid_hex32(phase_id):
        return None

    raw_phases = data.get("active_phases", ())
    phases: list[str] = []
    if isinstance(raw_phases, list):
        for item in raw_phases[-MAX_ACTIVE_PHASES:]:
            if not isinstance(item, str):
                return None
            cleaned = _sanitize_phase_name(item)
            if cleaned:
                phases.append(cleaned)
    elif raw_phases not in (None, ()):
        return None

    return CorrelationContext(
        trace_id=trace_id,
        operation_id=operation_id,
        parent_operation_id=parent_op,
        phase_id=phase_id,
        active_phases=tuple(phases),
    )


def serialize_context_env(ctx: CorrelationContext | None = None) -> str:
    """Serialize CorrelationContext into compact UTF-8 JSON guaranteed <=2048 B."""
    active = ctx if ctx is not None else current_correlation(create_if_missing=True)
    assert active is not None

    phases = list(active.active_phases[-MAX_ACTIVE_PHASES:])
    phase_id = active.phase_id

    while True:
        payload: dict[str, object] = {
            "trace_id": active.trace_id,
            "operation_id": active.operation_id,
        }
        if active.parent_operation_id is not None:
            payload["parent_operation_id"] = active.parent_operation_id
        if phase_id is not None:
            payload["phase_id"] = phase_id
        if phases:
            payload["active_phases"] = phases

        encoded = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
        if len(encoded.encode("utf-8")) <= MAX_CONTEXT_ENV_BYTES:
            return encoded
        if phases:
            phases.pop(0)
            continue
        if phase_id is not None:
            phase_id = None
            continue
        return json.dumps(
            {"trace_id": active.trace_id, "operation_id": active.operation_id},
            ensure_ascii=True,
            separators=(",", ":"),
        )


def current_correlation(
    *,
    create_if_missing: bool = False,
    env: Mapping[str, str] | None = None,
) -> CorrelationContext | None:
    """Resolve current causal CorrelationContext from ContextVar or bounded env."""
    trace_id = _TRACE_ID.get()
    operation_id = _OPERATION_ID.get()
    if trace_id is not None and operation_id is not None:
        return CorrelationContext(
            trace_id=trace_id,
            operation_id=operation_id,
            parent_operation_id=_PARENT_OPERATION_ID.get(),
            phase_id=_PHASE_ID.get(),
            active_phases=_ACTIVE_PHASES.get(),
        )

    env_map = os.environ if env is None else env
    from_env = parse_context_env(env_map.get(ENV_CONTEXT_KEY))
    if from_env is not None:
        return from_env

    if create_if_missing:
        return CorrelationContext(trace_id=new_hex32(), operation_id=new_hex32())
    return None


@contextmanager
def bind_correlation(ctx: CorrelationContext) -> Iterator[CorrelationContext]:
    """Bind an explicit CorrelationContext into the active ContextVars."""
    t_trace = _TRACE_ID.set(ctx.trace_id)
    t_op = _OPERATION_ID.set(ctx.operation_id)
    t_parent = _PARENT_OPERATION_ID.set(ctx.parent_operation_id)
    t_phase = _PHASE_ID.set(ctx.phase_id)
    t_phases = _ACTIVE_PHASES.set(ctx.active_phases[-MAX_ACTIVE_PHASES:])
    try:
        yield ctx
    finally:
        _ACTIVE_PHASES.reset(t_phases)
        _PHASE_ID.reset(t_phase)
        _PARENT_OPERATION_ID.reset(t_parent)
        _OPERATION_ID.reset(t_op)
        _TRACE_ID.reset(t_trace)


class OperationScope:
    """Lightweight context manager pushing operation and nested phase context."""

    __slots__ = (
        "_name",
        "_trace_id",
        "_operation_id",
        "_tokens",
        "_context",
    )

    def __init__(
        self,
        name: str,
        *,
        trace_id: str | None = None,
        operation_id: str | None = None,
    ) -> None:
        self._name = name
        self._trace_id = trace_id
        self._operation_id = operation_id
        self._tokens: tuple[object, ...] | None = None
        self._context: CorrelationContext | None = None

    @property
    def context(self) -> CorrelationContext:
        if self._context is None:
            raise RuntimeError("OperationScope is not active")
        return self._context

    def __enter__(self) -> OperationScope:
        prior = current_correlation(create_if_missing=False)
        trace_id = (
            self._trace_id
            if is_valid_hex32(self._trace_id)
            else (prior.trace_id if prior is not None else new_hex32())
        )
        parent_op = prior.operation_id if prior is not None else None
        op_id = (
            self._operation_id
            if is_valid_hex32(self._operation_id)
            else new_hex32()
        )
        prior_phases = prior.active_phases if prior is not None else ()
        next_phases = _push_phase(prior_phases, self._name)

        t_trace = _TRACE_ID.set(trace_id)
        t_op = _OPERATION_ID.set(op_id)
        t_parent = _PARENT_OPERATION_ID.set(parent_op)
        t_phase = _PHASE_ID.set(None)
        t_phases = _ACTIVE_PHASES.set(next_phases)
        self._tokens = (t_trace, t_op, t_parent, t_phase, t_phases)
        self._context = CorrelationContext(
            trace_id=trace_id,
            operation_id=op_id,
            parent_operation_id=parent_op,
            phase_id=None,
            active_phases=next_phases,
        )
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        tokens = self._tokens
        self._tokens = None
        if tokens is not None:
            t_trace, t_op, t_parent, t_phase, t_phases = tokens
            _ACTIVE_PHASES.reset(t_phases)  # type: ignore[arg-type]
            _PHASE_ID.reset(t_phase)  # type: ignore[arg-type]
            _PARENT_OPERATION_ID.reset(t_parent)  # type: ignore[arg-type]
            _OPERATION_ID.reset(t_op)  # type: ignore[arg-type]
            _TRACE_ID.reset(t_trace)  # type: ignore[arg-type]

    @contextmanager
    def phase(self, name: str, *, phase_id: str | None = None) -> Iterator[CorrelationContext]:
        """Enter a nested phase pushing name onto active_phases and binding a 32-hex phase_id."""
        pid = phase_id if is_valid_hex32(phase_id) else new_hex32()
        next_phases = _push_phase(_ACTIVE_PHASES.get(), name)
        t_phase = _PHASE_ID.set(pid)
        t_phases = _ACTIVE_PHASES.set(next_phases)
        try:
            ctx = current_correlation(create_if_missing=True)
            assert ctx is not None
            yield ctx
        finally:
            _ACTIVE_PHASES.reset(t_phases)
            _PHASE_ID.reset(t_phase)


def operation_context(
    name: str,
    *,
    trace_id: str | None = None,
    operation_id: str | None = None,
) -> OperationScope:
    """Create a causal OperationScope context manager."""
    return OperationScope(name, trace_id=trace_id, operation_id=operation_id)


def child_env_with_context(
    base_env: Mapping[str, str] | None = None,
    *,
    ctx: CorrelationContext | None = None,
) -> dict[str, str]:
    """Return a copy of base_env carrying bounded MINDIE_DIAGNOSTICS_CONTEXT."""
    merged = dict(os.environ if base_env is None else base_env)
    merged[ENV_CONTEXT_KEY] = serialize_context_env(ctx)
    return merged


def _issue_field(key: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", key).replace("-", "_").lower()


def _local_issue_ids(value: object, field: str = "") -> Iterator[str]:
    match value:
        case Mapping():
            for key, child in value.items():
                yield from _local_issue_ids(child, _issue_field(str(key)))
        case list() | tuple():
            for child in value:
                match child:
                    case [str() as key, item] if field == "attributes":
                        yield from _local_issue_ids(item, _issue_field(key))
                    case _:
                        yield from _local_issue_ids(child, field)
        case str() if field in _ISSUE_IDENTIFIER_KEYS and _ISSUE_ID_TOKEN.fullmatch(value):
            yield value.lower()


def strip_context_for_public_issue(record: Mapping[str, object]) -> dict[str, object]:
    """Remove local identifiers and timestamps from structured fields and retained text."""
    local_ids = frozenset(_local_issue_ids(record))

    def clean_text(text: str) -> str:
        return _ISSUE_ID_TOKEN.sub(
            lambda match: "[REDACTED:LOCAL_CONTEXT]" if match.group().lower() in local_ids else match.group(),
            strip_issue_text(text),
        )

    def clean_record(value: Mapping[str, object]) -> dict[str, object]:
        return {
            clean_text(key): clean(child, _issue_field(key))
            for key, child in value.items()
            if _issue_field(key) not in ISSUE_STRIPPED_KEYS
        }

    def clean(value: object, field: str = "") -> object:
        match value:
            case Mapping():
                return clean_record(value)
            case list() | tuple() if field == "attributes":
                attrs: list[object] = []
                for child in value:
                    match child:
                        case [str() as key, item]:
                            if _issue_field(key) not in ISSUE_STRIPPED_KEYS:
                                attrs.append([clean_text(key), clean(item)])
                        case _:
                            attrs.append(clean(child))
                return attrs
            case list() | tuple():
                return [clean(child) for child in value]
            case str():
                return clean_text(value)
            case _:
                return value

    return clean_record(record)
