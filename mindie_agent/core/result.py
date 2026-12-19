# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier-1 standard result envelope, Receipt Honesty, DFX degradation, spill pointers, and startup errors.

[Role] Defines mindie.result/1 ToolResult, DegradedReason, SpillPointer, RequestContext,
InputRepairHint, and StartupErrorEnvelope.
[Invariants]
- Depends only on Tier-0 modules (outcome, platform).
- attach_receipt_warning preserves is_error=False and exit_code=ExitCode.OK whenever outcome is SUCCEEDED.
- ToolResult enforces degraded <-> bool(degraded_reasons) and effect_state==UNKNOWN -> not retryable & reconcile_command.
- StartupErrorEnvelope always serializes to a single valid JSON line with reportable=False.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from contextlib import suppress
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Generic, Literal, Protocol, TypeVar, cast

from mindie_agent.core.outcome import (
    Deadline,
    EffectState,
    ExitCode,
    LockContentionError,
    MindieCoreError,
    OutcomeState,
    SubmissionState,
    normalize_exit_code,
)

if TYPE_CHECKING:
    from mindie_agent.core.platform import PlatformKind

__all__ = (
    "CancellationToken",
    "DegradedReason",
    "InputRepairHint",
    "RequestContext",
    "SpillPointer",
    "StartupErrorEnvelope",
    "ToolResult",
    "attach_degraded_reason",
    "attach_receipt_warning",
    "build_error_result",
    "http_error_reason",
    "rehydrate_worker_error",
    "serialize_worker_error",
    "unwrap_mindie_result",
)

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class InputRepairHint:
    """Deterministic one-step self-repair hint for missing or invalid inputs (P4.3)."""

    field: str
    problem: str
    expected: str
    suggestion: str
    example: str | None = None


class _RepairableError(Protocol):
    input_repair: Iterable[InputRepairHint]


@dataclass(frozen=True, slots=True)
class SpillPointer:
    """Bounded valid-JSON payload spill pointer emitted when serialized payload exceeds threshold."""

    path: str
    bytes: int
    sha256: str
    preview_fields: tuple[str, ...] = ()
    threshold_bytes: int = 16_384


@dataclass(frozen=True, slots=True)
class DegradedReason:
    """Structured explicit-degradation record attached to results (never silently swallowed)."""

    code: str
    component: str
    fallback_used: str
    original_error: str
    impact: str = ""
    stage: str = ""


class CancellationToken(Protocol):
    """Cross-thread / ContextVar cascading cancellation protocol (implemented by core.process)."""

    @property
    def is_cancelled(self) -> bool: ...

    def cancel(self, reason: str = "cancelled") -> None: ...

    @property
    def reason(self) -> str | None: ...


@dataclass(frozen=True, slots=True)
class RequestContext:
    """Immutable per-invocation CLI/MCP context carrying op_id, deadline, and cancellation."""

    op_id: str
    deadline: Deadline
    surface: Literal["cli", "mcp", "internal"]
    host_id: str | None = None
    cwd: str | None = None
    cancel_token: CancellationToken | None = None


@dataclass(frozen=True, slots=True)
class ToolResult(Generic[T]):
    """mindie.result/1 immutable result envelope with explicit DFX causality & degradation fields."""

    outcome: OutcomeState
    op_id: str
    payload: T | None = None
    schema: Literal["mindie.result/1"] = "mindie.result/1"
    submission: SubmissionState = SubmissionState.COMMITTED
    is_error: bool = False
    exit_code: ExitCode = ExitCode.OK
    error_code: str | None = None
    message: str | None = None
    remediation: str | None = None
    input_repair: tuple[InputRepairHint, ...] = ()
    reportable: bool = True
    receipt_unconfirmed: bool = False
    receipt_warning: str | None = None
    spill: SpillPointer | None = None
    degraded: bool = False
    degraded_reasons: tuple[DegradedReason, ...] = ()
    effect_state: EffectState | None = None
    original_error: str | None = None
    native_escape_hint: str | None = None
    reconcile_command: str | None = None
    retryable: bool = False

    def __post_init__(self) -> None:
        if self.degraded != bool(self.degraded_reasons):
            raise ValueError(
                "ToolResult invariant violated: degraded must be True iff degraded_reasons is non-empty"
            )
        if self.effect_state is EffectState.UNKNOWN:
            if self.retryable is not False:
                raise ValueError(
                    "ToolResult invariant violated: effect_state='unknown' requires retryable=False"
                )
            if not (self.reconcile_command and self.reconcile_command.strip()):
                raise ValueError(
                    "ToolResult invariant violated: effect_state='unknown' requires non-empty reconcile_command"
                )


def attach_receipt_warning(result: ToolResult[T], warning: str) -> ToolResult[T]:
    """Zero-I/O P4.1 Receipt Honesty: keep is_error=False and exit_code=OK on succeeded primary op."""
    if result.outcome is not OutcomeState.SUCCEEDED:
        return result
    return replace(
        result,
        is_error=False,
        exit_code=ExitCode.OK,
        receipt_unconfirmed=True,
        receipt_warning=warning,
    )


def attach_degraded_reason(result: ToolResult[T], *reasons: DegradedReason) -> ToolResult[T]:
    """Return a new ToolResult with explicit degraded=True and appended DegradedReason entries."""
    if not reasons:
        return result
    return replace(
        result,
        degraded=True,
        degraded_reasons=(*result.degraded_reasons, *reasons),
    )


@dataclass(frozen=True, slots=True)
class StartupErrorEnvelope:
    """Structured single-line stderr diagnostic envelope emitted before MCP initialize."""

    error_code: Literal[
        "RUNTIME_MISSING",
        "DRVFS_UNSUPPORTED",
        "PROBE_FAILED",
        "CONFIG_CORRUPT",
        "PERMISSION_DENIED",
    ]
    message: str
    remediation: str
    active_generation: str | None
    platform: PlatformKind
    schema: Literal["mindie-startup-error/1"] = "mindie-startup-error/1"
    reportable: Literal[False] = False

    def to_json_line(self) -> str:
        """Render the envelope as a compact single-line JSON string without trailing newline."""
        fields: dict[str, object] = {
            "schema": self.schema,
            "error_code": self.error_code,
            "message": self.message,
            "remediation": self.remediation,
            "active_generation": self.active_generation,
            "platform": str(self.platform),
            "reportable": self.reportable,
        }
        return json.dumps(fields, ensure_ascii=False, separators=(",", ":"))


def build_error_result(exc: BaseException, *, op_id: str) -> ToolResult[None]:
    """Build the canonical error envelope without generating IDs or performing I/O."""
    if isinstance(exc, KeyboardInterrupt):
        result: ToolResult[None] = ToolResult(
            outcome=OutcomeState.FAILED,
            op_id=op_id,
            submission=SubmissionState.UNCERTAIN,
            is_error=True,
            exit_code=ExitCode.CANCELLED,
            error_code="CANCELLED",
            message="Operation interrupted by user.",
            reportable=False,
            effect_state=EffectState.FAILED,
            original_error="KeyboardInterrupt",
            retryable=False,
        )
    elif isinstance(exc, MindieCoreError):
        if isinstance(exc, LockContentionError) or exc.effect_state is EffectState.NOT_APPLIED:
            outcome = OutcomeState.FAILED
            effect = EffectState.NOT_APPLIED
            submission = SubmissionState.NOT_SENT
            retryable = exc.retryable
            reconcile = exc.reconcile_command
        elif exc.effect_state is EffectState.UNKNOWN or (
            exc.effect_state is None
            and exc.exit_code == ExitCode.UNCERTAIN
            and exc.error_code != "LOCK_DEFERRED"
        ):
            outcome = OutcomeState.UNKNOWN
            effect = EffectState.UNKNOWN
            submission = SubmissionState.UNCERTAIN
            retryable = False
            reconcile = exc.reconcile_command or "Inspect target state before retrying."
        else:
            outcome = OutcomeState.FAILED
            effect = exc.effect_state or EffectState.FAILED
            submission = SubmissionState.NOT_SENT
            retryable = exc.retryable
            reconcile = exc.reconcile_command

        raw_hints: Iterable[InputRepairHint] = ()
        with suppress(AttributeError):
            raw_hints = cast(_RepairableError, exc).input_repair
        repair_hints = tuple(raw_hints)
        result = ToolResult(
            outcome=outcome,
            op_id=op_id,
            submission=submission,
            is_error=True,
            exit_code=exc.exit_code,
            error_code=exc.error_code,
            message=str(exc),
            remediation=exc.remediation or None,
            input_repair=repair_hints,
            reportable=exc.reportable,
            effect_state=effect,
            original_error=str(exc),
            native_escape_hint=exc.native_escape_hint,
            reconcile_command=reconcile,
            retryable=retryable,
        )
    elif isinstance(exc, ValueError):
        result = ToolResult(
            outcome=OutcomeState.FAILED,
            op_id=op_id,
            submission=SubmissionState.NOT_SENT,
            is_error=True,
            exit_code=ExitCode.USAGE_ERROR,
            error_code="VALIDATION_ERROR",
            message=str(exc),
            reportable=False,
            effect_state=EffectState.NOT_APPLIED,
            original_error=str(exc),
            retryable=False,
        )
    else:
        result = ToolResult(
            outcome=OutcomeState.FAILED,
            op_id=op_id,
            submission=SubmissionState.UNCERTAIN,
            is_error=True,
            exit_code=ExitCode.RUNTIME_ERROR,
            error_code=type(exc).__name__,
            message=str(exc) or type(exc).__name__,
            reportable=True,
            effect_state=EffectState.FAILED,
            original_error=f"{type(exc).__name__}: {exc}",
            retryable=False,
        )
    return result


def unwrap_mindie_result(
    payload: Mapping[str, object], *, label: str = "result", max_depth: int = 3,
    reject_unknown: bool = False, default_error_code: str = "UPSTREAM_ERROR",
) -> Mapping[str, object]:
    """Open success envelopes and reject failed or malformed upstream results."""
    if max_depth < 0:
        raise ValueError("max_depth must be nonnegative")
    current = payload
    for _ in range(max_depth):
        schema = str(current.get("schema") or current.get("schema_version") or "").strip()
        inner = current.get("payload")
        if schema != "mindie.result/1" and not (isinstance(inner, Mapping) and "outcome" in current):
            break
        outcome = str(current.get("outcome") or "").lower()
        if current.get("is_error") is True or outcome in ("failed", "error") or (reject_unknown and outcome == "unknown"):
            code = current.get("error_code") or default_error_code
            message = current.get("message") or f"Upstream {label} command failed"
            raise ValueError(f"Upstream {label} envelope reported error ({code}): {message}")
        if not isinstance(inner, Mapping):
            raise ValueError(f"mindie.result/1 envelope has no object 'payload' for {label}")
        current = inner
    return current


def http_error_reason(result: Mapping[str, object]) -> str | None:
    status = result.get("http_status")
    error = result.get("error")
    if isinstance(error, Mapping):
        code = str(error.get("code") or "").strip()
        message = str(error.get("message") or "").strip()
        if code == "http_rejected" and status is not None:
            return f"http_status_{status}"
        if code and message:
            return f"{code}:{message}"
        return code or message or None
    return str(error) if error else None


def serialize_worker_error(exc: BaseException) -> dict[str, str | int]:
    """Encode generic worker failure fields for JSON transport."""
    fields: dict[str, str | int] = {
        "error_type": type(exc).__name__, "error_code": "", "message": str(exc),
    }
    if isinstance(exc, MindieCoreError):
        fields.update(error_code=exc.error_code, exit_code=int(exc.exit_code), remediation=exc.remediation or "")
    return fields


def rehydrate_worker_error(
    error: Mapping[str, object], *, default_message: str = "Worker failed.",
    default_error_code: str = "WORKER_ERROR",
) -> Exception:
    """Decode generic errors. Callers can project domain-specific types first."""
    error_type = error.get("error_type")
    code = str(error.get("error_code") or "")
    message = str(error.get("message") or default_message)
    raw_exit = error.get("exit_code")
    if error_type == "MindieCoreError" or code:
        try:
            exit_code = ExitCode(normalize_exit_code(int(str(raw_exit))))
        except ValueError:
            exit_code = ExitCode.RUNTIME_ERROR
        return MindieCoreError(
            message, error_code=code or default_error_code,
            remediation=str(error.get("remediation") or ""), exit_code=exit_code,
        )
    return ValueError(message) if error_type == "ValueError" else RuntimeError(message)
