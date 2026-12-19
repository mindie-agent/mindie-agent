# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier-1 stdio protocol stream isolation (os.dup/os.dup2), spans, OpTraceCollector, and inverted sinks.

[Role] Protects MCP stdio first-byte cleanliness and provides zero-overhead event/span/trace hooks.
[Invariants]
- Depends strictly on outcome and result; never imports diagnostics, json, redact, or sqlite3.
- emit_event and trace sinks are zero-overhead no-ops when unregistered and never propagate sink errors.
- set_trace_outcome allows non-exception return-value failures to override default SUCCEEDED outcome.
- protocol_streams caches physical FD isolation once per process to avoid redirecting stdout twice.
"""

from __future__ import annotations

import io
import os
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, TextIO

from mindie_agent.core.outcome import EffectState, OutcomeState

if TYPE_CHECKING:
    from mindie_agent.core.result import DegradedReason

__all__ = (
    "DiagnosticSink",
    "OpTraceCollector",
    "OpTraceSnapshot",
    "ProtocolStreams",
    "SpanContext",
    "TraceSink",
    "attach_domain_telemetry",
    "emit_event",
    "generate_op_id",
    "get_active_trace",
    "phase_timer",
    "protocol_streams",
    "record_degraded",
    "record_lock_wait",
    "record_phase_ms",
    "record_subprocess_exec",
    "register_diagnostic_sink",
    "register_trace_sink",
    "set_trace_outcome",
    "start_span",
    "trace_operation",
)

DiagnosticSink = Callable[[str, str, tuple[tuple[str, str], ...]], None]


@dataclass(frozen=True, slots=True)
class ProtocolStreams:
    """Physically isolated MCP protocol streams via os.dup/os.dup2 preventing print() pollution."""

    proto_in: TextIO
    proto_out: TextIO
    diagnostic_err: TextIO


@dataclass(frozen=True, slots=True)
class SpanContext:
    op_id: str
    name: str
    started_monotonic: float
    parent_op_id: str | None = None


@dataclass(frozen=True, slots=True)
class OpTraceSnapshot:
    """Immutable end-of-operation trace snapshot handed to registered trace sinks."""

    op_id: str
    parent_op_id: str | None
    surface: str
    command_or_tool: str
    host_family: str | None
    outcome: OutcomeState
    effect_state: EffectState | None
    degraded: bool
    degraded_reasons: tuple[tuple[str, str], ...]
    phase_timings_ms: tuple[tuple[str, float], ...]
    bottleneck_phase: str | None
    total_ms: float
    slow_threshold_ms: float
    lock_wait_ms: float
    lock_key: str | None
    error_code: str | None
    original_error: str | None
    evidence_ref: str | None
    subprocess_records: tuple[tuple[tuple[str, ...], int | None, float, str], ...] = ()
    domain_telemetry: tuple[tuple[str, object], ...] = ()


TraceSink = Callable[[OpTraceSnapshot], None]


class OpTraceCollector:
    """Thread-safe ContextVar operation trace collector (zero json/redact/disk I/O)."""

    __slots__ = (
        "_domain_telemetry",
        "_lock",
        "_phase_timings_ms",
        "_subprocess_records",
        "command_or_tool",
        "degraded_reasons",
        "effect_state",
        "error_code",
        "evidence_ref",
        "host_family",
        "lock_key",
        "lock_wait_ms",
        "op_id",
        "original_error",
        "outcome",
        "outcome_explicit",
        "parent_op_id",
        "slow_threshold_ms",
        "started_monotonic",
        "surface",
    )

    def __init__(
        self,
        *,
        op_id: str,
        parent_op_id: str | None,
        surface: str,
        command_or_tool: str,
        host_family: str | None,
        slow_threshold_ms: float,
    ) -> None:
        self._lock = threading.Lock()
        self.op_id = op_id
        self.parent_op_id = parent_op_id
        self.surface = surface
        self.command_or_tool = command_or_tool
        self.host_family = host_family
        self.started_monotonic = time.monotonic()
        self.slow_threshold_ms = float(slow_threshold_ms)
        self.outcome = OutcomeState.SUCCEEDED
        self.outcome_explicit = False
        self.effect_state: EffectState | None = None
        self.error_code: str | None = None
        self.original_error: str | None = None
        self.evidence_ref: str | None = None
        self.lock_wait_ms: float = 0.0
        self.lock_key: str | None = None
        self._phase_timings_ms: dict[str, float] = {}
        self.degraded_reasons: list[tuple[str, str]] = []
        self._subprocess_records: list[tuple[tuple[str, ...], int | None, float, str]] = []
        self._domain_telemetry: dict[str, object] = {}

    def record_phase_ms(self, phase_name: str, elapsed_ms: float) -> None:
        ms = max(0.0, float(elapsed_ms))
        with self._lock:
            self._phase_timings_ms[phase_name] = round(
                self._phase_timings_ms.get(phase_name, 0.0) + ms, 3
            )

    def record_lock_wait(self, lock_key: str, wait_ms: float) -> None:
        ms = max(0.0, float(wait_ms))
        with self._lock:
            prev_max = self.lock_wait_ms
            self.lock_wait_ms = round(self.lock_wait_ms + ms, 3)
            if self.lock_key is None or ms >= prev_max:
                self.lock_key = str(lock_key)
            self._phase_timings_ms["lock_wait_ms"] = round(
                self._phase_timings_ms.get("lock_wait_ms", 0.0) + ms, 3
            )

    def record_subprocess_exec(
        self,
        argv: Sequence[str],
        *,
        exit_code: int | None,
        duration_ms: float,
        stderr_tail: str = "",
    ) -> None:
        argv_head = tuple(str(tok) for tok in list(argv)[:8])
        tail = str(stderr_tail)[-512:] if stderr_tail else ""
        with self._lock:
            self._subprocess_records.append((argv_head, exit_code, round(max(0.0, duration_ms), 3), tail))

    def record_degraded(
        self,
        code: str | DegradedReason,
        detail: str = "",
        *,
        component: str = "",
        fallback_used: str = "",
    ) -> None:
        if isinstance(code, str):
            token_code = code
            parts = [p for p in (component, fallback_used, detail) if p]
            token_detail = ":".join(parts)
        else:
            token_code = code.code
            token_detail = f"{code.fallback_used}:{code.original_error}" if code.fallback_used else code.original_error
        with self._lock:
            self.degraded_reasons.append((token_code, token_detail))

    def set_outcome(
        self,
        outcome: OutcomeState,
        *,
        error_code: str | None = None,
        original_error: str | None = None,
        effect_state: EffectState | None = None,
        evidence_ref: str | None = None,
    ) -> None:
        with self._lock:
            self.outcome = outcome
            self.outcome_explicit = True
            if error_code is not None:
                self.error_code = error_code
            if original_error is not None:
                self.original_error = original_error
            if effect_state is not None:
                self.effect_state = effect_state
            if evidence_ref is not None:
                self.evidence_ref = evidence_ref

    def attach_domain_telemetry(self, key: str, data: object) -> None:
        with self._lock:
            self._domain_telemetry[str(key)] = data

    def freeze(self) -> OpTraceSnapshot:
        total_ms = round(max(0.0, (time.monotonic() - self.started_monotonic) * 1000.0), 3)
        with self._lock:
            timings = dict(self._phase_timings_ms)
            leaf_sum = sum(v for k, v in timings.items() if k != "total_ms")
            gap = total_ms - leaf_sum
            if gap > max(50.0, 0.2 * total_ms):
                timings["unattributed_overhead_ms"] = round(gap, 3)
            timings["total_ms"] = total_ms
            non_total = [phase for phase in timings if phase != "total_ms"]
            bottleneck = max(non_total, key=timings.__getitem__) if non_total else None
            return OpTraceSnapshot(
                op_id=self.op_id,
                parent_op_id=self.parent_op_id,
                surface=self.surface,
                command_or_tool=self.command_or_tool,
                host_family=self.host_family,
                outcome=self.outcome,
                effect_state=self.effect_state,
                degraded=bool(self.degraded_reasons),
                degraded_reasons=tuple(self.degraded_reasons),
                phase_timings_ms=tuple(timings.items()),
                bottleneck_phase=bottleneck,
                total_ms=total_ms,
                slow_threshold_ms=self.slow_threshold_ms,
                lock_wait_ms=self.lock_wait_ms,
                lock_key=self.lock_key,
                error_code=self.error_code,
                original_error=self.original_error,
                evidence_ref=self.evidence_ref,
                subprocess_records=tuple(self._subprocess_records),
                domain_telemetry=tuple(self._domain_telemetry.items()),
            )


_LOCK = threading.Lock()
_DIAGNOSTIC_SINK: DiagnosticSink | None = None
_TRACE_SINK: TraceSink | None = None
_CACHED_PROTOCOL_STREAMS: ProtocolStreams | None = None
_CURRENT_OP_ID: ContextVar[str | None] = ContextVar("mindie_agent_current_op_id", default=None)
_ACTIVE_TRACE: ContextVar[OpTraceCollector | None] = ContextVar(
    "mindie_agent_active_trace", default=None
)
_SPAN_OUTCOME_OVERRIDE: ContextVar[list[OutcomeState] | None] = ContextVar(
    "mindie_agent_span_outcome_override", default=None
)


def generate_op_id() -> str:
    """Generate a compact, collision-resistant operation identifier."""
    return f"op_{os.urandom(8).hex()}"


def _exception_attribute(exc: BaseException, name: str) -> object:
    with suppress(AttributeError):
        value: object = getattr(exc, name)  # ALLOWED_REFLECT: Exceptions may supply optional trace metadata.
        return value
    return None


def _try_fileno(stream: TextIO) -> int | None:
    try:
        fd = stream.fileno()
    except TimeoutError:
        raise
    except (AttributeError, io.UnsupportedOperation, OSError, ValueError) as exc:
        error_number = _exception_attribute(exc, "errno")
        record_degraded("stdio_fileno_unavailable", f"{type(exc).__name__} (errno={error_number})")
        return None
    return fd if isinstance(fd, int) and fd >= 0 else None


def _flush_best_effort(stream: TextIO) -> None:
    try:
        stream.flush()
    except TimeoutError:
        raise
    except OSError as exc:
        record_degraded("stdio_flush_failed", f"{type(exc).__name__} (errno={exc.errno})")
        return


def protocol_streams() -> ProtocolStreams:
    """Isolate stdin/stdout for JSON-RPC via os.dup/os.dup2 so stray stdout writes go to stderr."""
    global _CACHED_PROTOCOL_STREAMS
    with _LOCK:
        if _CACHED_PROTOCOL_STREAMS is not None:
            return _CACHED_PROTOCOL_STREAMS

        in_fd = _try_fileno(sys.stdin)
        out_fd = _try_fileno(sys.stdout)
        err_fd = _try_fileno(sys.stderr)
        if in_fd is None or out_fd is None or err_fd is None:
            return ProtocolStreams(
                proto_in=sys.stdin,
                proto_out=sys.stdout,
                diagnostic_err=sys.stderr,
            )

        _flush_best_effort(sys.stdout)
        _flush_best_effort(sys.stderr)

        saved_in = os.dup(in_fd)
        saved_out: int | None = None
        try:
            saved_out = os.dup(out_fd)
            os.dup2(err_fd, out_fd)
            proto_in = os.fdopen(saved_in, "r", encoding="utf-8", errors="replace")
            saved_in = -1
            proto_out = os.fdopen(saved_out, "w", encoding="utf-8", buffering=1)
            saved_out = None
        except BaseException:
            if saved_in >= 0:
                os.close(saved_in)
            if saved_out is not None:
                os.close(saved_out)
            raise

        streams = ProtocolStreams(
            proto_in=proto_in,
            proto_out=proto_out,
            diagnostic_err=sys.stderr,
        )
        _CACHED_PROTOCOL_STREAMS = streams
        return streams


def register_diagnostic_sink(sink: DiagnosticSink | None) -> None:
    """Register or clear the process-wide non-blocking diagnostic event sink."""
    global _DIAGNOSTIC_SINK
    with _LOCK:
        _DIAGNOSTIC_SINK = sink


def register_trace_sink(sink: TraceSink | None) -> None:
    """Register or clear the process-wide structured OpTraceSnapshot sink."""
    global _TRACE_SINK
    with _LOCK:
        _TRACE_SINK = sink


def get_active_trace() -> OpTraceCollector | None:
    """Return the active ContextVar OpTraceCollector or None if untraced."""
    return _ACTIVE_TRACE.get()


def emit_event(event_kind: str, op_id: str, fields: Sequence[tuple[str, str]] = ()) -> None:
    """Emit a structured diagnostic event if a sink is registered; zero-cost no-op otherwise."""
    sink = _DIAGNOSTIC_SINK
    if sink is None:
        return
    normalized = tuple((str(k), str(v)) for k, v in fields)
    try:
        sink(event_kind, op_id, normalized)
    except Exception as exc:
        import logging

        logging.getLogger(__name__).warning("diagnostic_sink_failed: %s", type(exc).__name__)
        return


def _flush_trace_snapshot(snapshot: OpTraceSnapshot) -> None:
    sink = _TRACE_SINK
    if sink is None:
        return
    try:
        sink(snapshot)
    except Exception as exc:
        import logging

        logging.getLogger(__name__).warning("trace_sink_failed: %s", type(exc).__name__)
        return


def _resolve_parent_op_id(parent_op_id: str | None) -> str | None:
    if parent_op_id is not None:
        return parent_op_id
    return _CURRENT_OP_ID.get()


@contextmanager
def _trace_operation_cm(
    command_or_tool: str,
    *,
    surface: str,
    op_id: str | None,
    parent_op_id: str | None,
    host_family: str | None,
    slow_threshold_ms: float,
) -> Iterator[OpTraceCollector]:
    effective_parent = _resolve_parent_op_id(parent_op_id)
    resolved_op_id = op_id or generate_op_id()
    collector = OpTraceCollector(
        op_id=resolved_op_id,
        parent_op_id=effective_parent,
        surface=surface,
        command_or_tool=command_or_tool,
        host_family=host_family,
        slow_threshold_ms=slow_threshold_ms,
    )
    op_token = _CURRENT_OP_ID.set(resolved_op_id)
    trace_token = _ACTIVE_TRACE.set(collector)
    try:
        yield collector
    except BaseException as exc:
        if not collector.outcome_explicit:
            exc_effect = _exception_attribute(exc, "effect_state")
            exc_code = _exception_attribute(exc, "error_code") or type(exc).__name__
            out_state = (
                OutcomeState.UNKNOWN
                if exc_effect is EffectState.UNKNOWN
                else OutcomeState.FAILED
            )
            collector.set_outcome(
                out_state,
                error_code=str(exc_code),
                original_error=f"{type(exc).__name__}: {exc}",
                effect_state=exc_effect if isinstance(exc_effect, EffectState) else None,
            )
        raise
    finally:
        snap = collector.freeze()
        _ACTIVE_TRACE.reset(trace_token)
        _CURRENT_OP_ID.reset(op_token)
        _flush_trace_snapshot(snap)


def trace_operation(
    command_or_tool: str,
    *,
    surface: str = "internal",
    op_id: str | None = None,
    parent_op_id: str | None = None,
    host_family: str | None = None,
    slow_threshold_ms: float = 5000.0,
) -> AbstractContextManager[OpTraceCollector]:
    """Start a ContextVar-scoped operation trace that flushes an OpTraceSnapshot on exit."""
    return _trace_operation_cm(
        command_or_tool,
        surface=surface,
        op_id=op_id,
        parent_op_id=parent_op_id,
        host_family=host_family,
        slow_threshold_ms=slow_threshold_ms,
    )


@contextmanager
def _phase_timer_cm(phase_name: str) -> Iterator[None]:
    t0 = time.monotonic()
    try:
        yield
    finally:
        record_phase_ms(phase_name, (time.monotonic() - t0) * 1000.0)


def phase_timer(phase_name: str) -> AbstractContextManager[None]:
    """Time a named phase into the active OpTraceCollector (zero-cost no-op if untraced)."""
    return _phase_timer_cm(phase_name)


def record_phase_ms(phase_name: str, elapsed_ms: float) -> None:
    """Record phase timing in milliseconds into the active OpTraceCollector."""
    collector = _ACTIVE_TRACE.get()
    if collector is not None:
        collector.record_phase_ms(phase_name, elapsed_ms)


def record_lock_wait(lock_key: str, wait_ms: float) -> None:
    """Record lock wait timing into the active OpTraceCollector (matches locks.LockWaitHook)."""
    collector = _ACTIVE_TRACE.get()
    if collector is not None:
        collector.record_lock_wait(lock_key, wait_ms)


def record_subprocess_exec(
    argv: Sequence[str],
    *,
    exit_code: int | None,
    duration_ms: float,
    stderr_tail: str = "",
) -> None:
    """Record a bounded subprocess execution summary into the active OpTraceCollector."""
    collector = _ACTIVE_TRACE.get()
    if collector is not None:
        collector.record_subprocess_exec(
            argv, exit_code=exit_code, duration_ms=duration_ms, stderr_tail=stderr_tail
        )


def record_degraded(
    code: str | DegradedReason,
    detail: str = "",
    *,
    component: str = "",
    fallback_used: str = "",
) -> None:
    """Record a degradation signal into the active OpTraceCollector."""
    collector = _ACTIVE_TRACE.get()
    if collector is not None:
        collector.record_degraded(code, detail, component=component, fallback_used=fallback_used)


def set_trace_outcome(
    outcome: OutcomeState,
    *,
    error_code: str | None = None,
    original_error: str | None = None,
    effect_state: EffectState | None = None,
    evidence_ref: str | None = None,
) -> None:
    """Explicitly set active trace & span outcome (prevents return-value errors reporting succeeded)."""
    collector = _ACTIVE_TRACE.get()
    if collector is not None:
        collector.set_outcome(
            outcome,
            error_code=error_code,
            original_error=original_error,
            effect_state=effect_state,
            evidence_ref=evidence_ref,
        )
    span_override = _SPAN_OUTCOME_OVERRIDE.get()
    if span_override is not None:
        span_override[:] = [outcome]


def attach_domain_telemetry(key: str, data: object) -> None:
    """Attach structured domain telemetry (e.g. sim_provenance, profiler_integrity) to active trace."""
    collector = _ACTIVE_TRACE.get()
    if collector is not None:
        collector.attach_domain_telemetry(key, data)


@contextmanager
def _span_manager(name: str, parent_op_id: str | None) -> Iterator[SpanContext]:
    effective_parent = _resolve_parent_op_id(parent_op_id)
    span = SpanContext(
        op_id=generate_op_id(),
        name=name,
        started_monotonic=time.monotonic(),
        parent_op_id=effective_parent,
    )
    token = _CURRENT_OP_ID.set(span.op_id)
    override_box: list[OutcomeState] = []
    override_token = _SPAN_OUTCOME_OVERRIDE.set(override_box)
    start_fields: list[tuple[str, str]] = [("name", name)]
    if effective_parent is not None:
        start_fields.append(("parent_op_id", effective_parent))
    emit_event("span.start", span.op_id, tuple(start_fields))
    outcome = OutcomeState.SUCCEEDED
    error_type: str | None = None
    try:
        yield span
    except BaseException as exc:
        outcome = OutcomeState.FAILED
        error_type = type(exc).__name__
        raise
    finally:
        if error_type is None and override_box:
            outcome = override_box[0]
        elapsed_ms = (time.monotonic() - span.started_monotonic) * 1000.0
        end_fields: list[tuple[str, str]] = [
            ("name", name),
            ("outcome", outcome.value),
            ("elapsed_ms", f"{elapsed_ms:.3f}"),
        ]
        if error_type is not None:
            end_fields.append(("error_type", error_type))
        emit_event("span.end", span.op_id, tuple(end_fields))
        _SPAN_OUTCOME_OVERRIDE.reset(override_token)
        _CURRENT_OP_ID.reset(token)


def start_span(
    name: str,
    *,
    parent_op_id: str | None = None,
) -> AbstractContextManager[SpanContext]:
    """Start a traced execution span that emits span.start/span.end via the diagnostic sink."""
    return _span_manager(name, parent_op_id)
