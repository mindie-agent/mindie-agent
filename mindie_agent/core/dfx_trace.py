# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Strictly-lazy Tier-2 DFX trace schema (`mindie-dfx-trace/1`), redaction projection, and child sentinel parsing.

[Role] Translates OpTraceSnapshot into redacted DfxTraceEvent records bounded at <= 16,384 B
and parses child `__MINDIE_DFX_TRACE__` stderr sentinels from mindie_sim / mindie_profiler.
[Invariants]
- Strictly lazy Tier-2 L1 module: NEVER imported by core/__init__.py, core/api.py, or cli/main.py.
- Dependencies strictly <= {outcome, result, observability, redact} + Python stdlib.
- All exported dataclasses are @dataclass(frozen=True, slots=True).
- Every free-text field is passed through core.redact.redact_local() prior to serialization.
- JSONL encoding caps at <= 16,384 B via deterministic cascade trimming without dropping locator keys.
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal, TextIO, cast

from mindie_agent.core.observability import OpTraceSnapshot, record_degraded
from mindie_agent.core.result import DegradedReason

__all__ = (
    "CHILD_ERROR_SCHEMA",
    "DFX_TRACE_MAX_BYTES",
    "build_child_error",
    "build_dfx_trace_sentinel",
    "write_child_error",
    "write_dfx_trace_sentinel",
    "DFX_TRACE_SENTINEL",
    "DfxTraceEvent",
    "ProfilerIntegrity",
    "SimProvenance",
    "SubprocessSummary",
    "TimingSummary",
    "build_redacted_trace_event",
    "dfx_child_env",
    "format_degraded_reason_token",
    "parse_degraded_reason_token",
    "parse_dfx_trace_sentinel",
)

CHILD_ERROR_SCHEMA = "mindie-child-error/1"
DFX_TRACE_SENTINEL = "__MINDIE_DFX_TRACE__"
DFX_TRACE_MAX_BYTES = 16_384
_KNOWN_FALLBACK_SLUGS: frozenset[str] = frozenset(
    {
        "in_process_native",
        "subprocess_external",
        "legacy_replay",
        "stdlib_stream",
        "spill_artifact",
        "bounded_preview",
        "degraded_mode",
        "offload_fallback",
        "python_fallback",
    }
)
_FALLBACK_SLUG_RE = re.compile(r"^[a-z][a-z0-9_]*fallback[a-z0-9_]*$")


@dataclass(frozen=True, slots=True)
class SubprocessSummary:
    """Bounded redacted summary of subprocess execution(s) inside a traced operation."""

    argv_head: tuple[str, ...]
    exit_code: int | None
    duration_ms: float
    stderr_tail: str = ""
    subprocesses_count: int = 1


@dataclass(frozen=True, slots=True)
class TimingSummary:
    """Compact phase timing summary suitable for embedding in tool/CLI/MCP responses."""

    total_ms: float
    bottleneck_phase: str | None
    slow_threshold_ms: float
    is_slow: bool
    phase_timings_ms: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True, slots=True)
class SimProvenance:
    """Calibration & backend provenance emitted by mindie_sim operations."""

    calibration_source: str
    calibrated_ops_ratio: float
    fallback_ops: tuple[str, ...] = ()
    fallback_ops_total: int = 0
    backend_used: str = ""


@dataclass(frozen=True, slots=True)
class ProfilerIntegrity:
    """Trace stream & window completeness metadata emitted by mindie_profiler operations."""

    dropped_records: int = 0
    skipped_corrupt_lines: int = 0
    missing_ranks: tuple[int, ...] = ()
    missing_ranks_total: int = 0
    incomplete_window: bool = False


@dataclass(frozen=True, slots=True)
class DfxTraceEvent:
    """Canonical `mindie-dfx-trace/1` redacted JSONL trace record."""

    op_id: str
    ts_utc: str
    surface: str
    command_or_tool: str
    outcome: str
    total_ms: float
    slow_threshold_ms: float
    schema: Literal["mindie-dfx-trace/1"] = "mindie-dfx-trace/1"
    parent_op_id: str | None = None
    host_family: str | None = None
    effect_state: str | None = None
    degraded: bool = False
    degraded_reasons: tuple[str, ...] = ()
    phase_timings_ms: tuple[tuple[str, float], ...] = ()
    bottleneck_phase: str | None = None
    subprocess_summary: SubprocessSummary | None = None
    lock_wait_ms: float = 0.0
    lock_key: str | None = None
    error_code: str | None = None
    original_error: str | None = None
    evidence_ref: str | None = None
    sim_provenance: SimProvenance | None = None
    profiler_integrity: ProfilerIntegrity | None = None

    def to_dict(self) -> dict[str, object]:
        sub: dict[str, object] | None = None
        if self.subprocess_summary is not None:
            sub = {
                "argv_head": list(self.subprocess_summary.argv_head),
                "exit_code": self.subprocess_summary.exit_code,
                "duration_ms": self.subprocess_summary.duration_ms,
                "stderr_tail": self.subprocess_summary.stderr_tail,
                "subprocesses_count": self.subprocess_summary.subprocesses_count,
            }
        sim_prov: dict[str, object] | None = None
        if self.sim_provenance is not None:
            sim_prov = {
                "calibration_source": self.sim_provenance.calibration_source,
                "calibrated_ops_ratio": self.sim_provenance.calibrated_ops_ratio,
                "fallback_ops": list(self.sim_provenance.fallback_ops),
                "fallback_ops_total": self.sim_provenance.fallback_ops_total,
                "backend_used": self.sim_provenance.backend_used,
            }
        prof_int: dict[str, object] | None = None
        if self.profiler_integrity is not None:
            prof_int = {
                "dropped_records": self.profiler_integrity.dropped_records,
                "skipped_corrupt_lines": self.profiler_integrity.skipped_corrupt_lines,
                "missing_ranks": list(self.profiler_integrity.missing_ranks),
                "missing_ranks_total": max(
                    self.profiler_integrity.missing_ranks_total,
                    len(self.profiler_integrity.missing_ranks),
                ),
                "incomplete_window": self.profiler_integrity.incomplete_window,
            }
        return {
            "schema": self.schema,
            "ts_utc": self.ts_utc,
            "op_id": self.op_id,
            "parent_op_id": self.parent_op_id,
            "surface": self.surface,
            "command_or_tool": self.command_or_tool,
            "host_family": self.host_family,
            "outcome": self.outcome,
            "effect_state": self.effect_state,
            "degraded": self.degraded,
            "degraded_reasons": list(self.degraded_reasons),
            "phase_timings_ms": dict(self.phase_timings_ms),
            "bottleneck_phase": self.bottleneck_phase,
            "total_ms": self.total_ms,
            "slow_threshold_ms": self.slow_threshold_ms,
            "subprocess_summary": sub,
            "lock_wait_ms": self.lock_wait_ms,
            "lock_key": self.lock_key,
            "error_code": self.error_code,
            "original_error": self.original_error,
            "evidence_ref": self.evidence_ref,
            "sim_provenance": sim_prov,
            "profiler_integrity": prof_int,
        }

    def to_json_line(self, *, max_bytes: int = DFX_TRACE_MAX_BYTES) -> str:
        """Encode to single-line compact JSON <= max_bytes via deterministic cascade trimming."""
        obj = self.to_dict()
        raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
        if len(raw.encode("utf-8")) <= max_bytes:
            return raw

        # Cascade 1: trim subprocess stderr_tail
        subprocess_summary = cast(dict[str, object] | None, obj.get("subprocess_summary"))
        if isinstance(subprocess_summary, dict) and subprocess_summary.get("stderr_tail"):
            subprocess_summary["stderr_tail"] = cast(str, subprocess_summary["stderr_tail"])[:64]
            raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
            if len(raw.encode("utf-8")) <= max_bytes:
                return raw

        # Cascade 2: trim sim_provenance fallback_ops & profiler_integrity missing_ranks tails
        sim_provenance = cast(dict[str, object] | None, obj.get("sim_provenance"))
        if isinstance(sim_provenance, dict) and sim_provenance.get("fallback_ops"):
            sim_provenance["fallback_ops"] = cast(list[str], sim_provenance["fallback_ops"])[:8]
            raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
            if len(raw.encode("utf-8")) <= max_bytes:
                return raw
        profiler_integrity = cast(dict[str, object] | None, obj.get("profiler_integrity"))
        if isinstance(profiler_integrity, dict) and profiler_integrity.get("missing_ranks"):
            profiler_integrity["missing_ranks"] = cast(list[int], profiler_integrity["missing_ranks"])[:8]
            raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
            if len(raw.encode("utf-8")) <= max_bytes:
                return raw

        # Cascade 3: shrink degraded_reasons from tail while preserving core locator fields
        reasons: list[str] = list(cast(Iterable[str], obj.get("degraded_reasons", [])))
        while reasons and len(raw.encode("utf-8")) > max_bytes:
            if len(reasons) > 4:
                reasons = [*reasons[: max(1, len(reasons) // 2)], "...(trimmed)"]
            else:
                reasons = [r[:80] for r in reasons[:-1]]
            obj["degraded_reasons"] = reasons
            raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))

        if len(raw.encode("utf-8")) > max_bytes and isinstance(error := obj.get("original_error"), str):
            obj["original_error"] = error[:128]
            raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
        return raw


def _redact_str(text: str | None, *, limit: int = 512) -> str | None:
    if text is None:
        return None
    from mindie_agent.core.redact import redact_local

    res, _ = redact_local(str(text))
    cleaned = res.redacted_text.replace("\r", " ").replace("\n", " ").strip()
    return cleaned[:limit]


def format_degraded_reason_token(reason: DegradedReason | tuple[str, str] | str) -> str:
    """Deterministically project a DegradedReason into a redacted `code:fallback:err[:120]` token."""
    if isinstance(reason, DegradedReason):
        err_clean = _redact_str(reason.original_error, limit=120) or ""
        fb_clean = _redact_str(reason.fallback_used, limit=64) or ""
        return f"{reason.code}:{fb_clean}:{err_clean}" if fb_clean else f"{reason.code}:{err_clean}"
    if isinstance(reason, tuple) and len(reason) >= 2:
        code = str(reason[0])
        detail = _redact_str(str(reason[1]), limit=120) or ""
        return f"{code}:{detail}" if detail else code
    return _redact_str(str(reason), limit=160) or "degraded"


def _is_explicit_fallback_slug(token: str) -> bool:
    return token in _KNOWN_FALLBACK_SLUGS or bool(_FALLBACK_SLUG_RE.fullmatch(token))


def parse_degraded_reason_token(
    raw: object,
    *,
    component: str = "mindie_profiler",
    default_fallback: str = "in_process_native",
    default_impact: str = "",
) -> DegradedReason:
    """Decode a child DFX degraded reason (`DegradedReason`, dict, `code:detail`, or `code:fallback:detail`)."""
    if isinstance(raw, DegradedReason):
        return raw
    if isinstance(raw, Mapping):
        fields = cast(Mapping[str, object], raw)
        return DegradedReason(
            code=str(fields.get("code") or "profiler_degraded"),
            component=str(fields.get("component") or component),
            fallback_used=str(fields.get("fallback_used") or default_fallback),
            original_error=str(
                fields.get("original_error") or fields.get("detail") or fields.get("message") or ""
            ),
            impact=str(fields.get("impact") or default_impact),
        )
    text = str(raw).strip()
    code, sep, rest = text.partition(":")
    resolved_code = code.strip() or "profiler_degraded"
    if not sep:
        return DegradedReason(
            code=resolved_code,
            component=component,
            fallback_used=default_fallback,
            original_error="",
            impact=default_impact,
        )
    mid, sep2, tail = rest.partition(":")
    if sep2 and _is_explicit_fallback_slug(mid.strip()):
        return DegradedReason(
            code=resolved_code,
            component=component,
            fallback_used=mid.strip(),
            original_error=tail.strip(),
            impact=default_impact,
        )
    return DegradedReason(
        code=resolved_code,
        component=component,
        fallback_used=default_fallback,
        original_error=rest.strip(),
        impact=default_impact,
    )


def _coerce_sim_provenance(raw: object) -> SimProvenance | None:
    if isinstance(raw, SimProvenance):
        return raw
    if isinstance(raw, Mapping):
        fields = cast(Mapping[str, object], raw)
        fb = tuple(str(x) for x in cast(Iterable[object], fields.get("fallback_ops", ())))[:32]
        return SimProvenance(
            calibration_source=str(fields.get("calibration_source", "")),
            calibrated_ops_ratio=float(cast(str | int | float, fields.get("calibrated_ops_ratio", 0.0))),
            fallback_ops=fb,
            fallback_ops_total=int(cast(str | int | float, fields.get("fallback_ops_total", len(fb)))),
            backend_used=str(fields.get("backend_used", "")),
        )
    return None


def _coerce_profiler_integrity(raw: object) -> ProfilerIntegrity | None:
    if isinstance(raw, ProfilerIntegrity):
        return raw
    if isinstance(raw, Mapping):
        fields = cast(Mapping[str, object], raw)
        raw_ranks = tuple(int(r) for r in cast(Iterable[str | int | float], fields.get("missing_ranks", ())))
        ranks = raw_ranks[:32]
        raw_total = fields.get("missing_ranks_total")
        total = (
            int(raw_total)
            if isinstance(raw_total, int) and not isinstance(raw_total, bool)
            else len(raw_ranks)
        )
        return ProfilerIntegrity(
            dropped_records=int(cast(str | int | float, fields.get("dropped_records", 0))),
            skipped_corrupt_lines=int(cast(str | int | float, fields.get("skipped_corrupt_lines", 0))),
            missing_ranks=ranks,
            missing_ranks_total=max(total, len(ranks)),
            incomplete_window=bool(fields.get("incomplete_window", False)),
        )
    return None


def build_redacted_trace_event(
    snapshot: OpTraceSnapshot,
    *,
    ts_utc: str | None = None,
) -> DfxTraceEvent:
    """Convert an OpTraceSnapshot into a Layer-1 redacted DfxTraceEvent (`mindie-dfx-trace/1`)."""
    timestamp = ts_utc or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    sub_summary: SubprocessSummary | None = None
    if snapshot.subprocess_records:
        last_argv, last_rc, _, last_stderr = snapshot.subprocess_records[-1]
        total_sub_ms = round(sum(rec[2] for rec in snapshot.subprocess_records), 3)
        redacted_argv = tuple(_redact_str(tok, limit=128) or "" for tok in last_argv[:8])
        redacted_tail = _redact_str(last_stderr, limit=512) or ""
        sub_summary = SubprocessSummary(
            argv_head=redacted_argv,
            exit_code=last_rc,
            duration_ms=total_sub_ms,
            stderr_tail=redacted_tail,
            subprocesses_count=len(snapshot.subprocess_records),
        )

    telemetry_map = dict(snapshot.domain_telemetry)
    sim_prov = _coerce_sim_provenance(telemetry_map.get("sim_provenance"))
    prof_int = _coerce_profiler_integrity(telemetry_map.get("profiler_integrity"))

    return DfxTraceEvent(
        op_id=snapshot.op_id,
        ts_utc=timestamp,
        surface=snapshot.surface,
        command_or_tool=snapshot.command_or_tool,
        outcome=snapshot.outcome.value,
        total_ms=snapshot.total_ms,
        slow_threshold_ms=snapshot.slow_threshold_ms,
        parent_op_id=snapshot.parent_op_id,
        host_family=snapshot.host_family,
        effect_state=snapshot.effect_state.value if snapshot.effect_state is not None else None,
        degraded=snapshot.degraded,
        degraded_reasons=tuple(format_degraded_reason_token(r) for r in snapshot.degraded_reasons),
        phase_timings_ms=snapshot.phase_timings_ms,
        bottleneck_phase=snapshot.bottleneck_phase,
        subprocess_summary=sub_summary,
        lock_wait_ms=snapshot.lock_wait_ms,
        lock_key=_redact_str(snapshot.lock_key, limit=256),
        error_code=snapshot.error_code,
        original_error=_redact_str(snapshot.original_error, limit=512),
        evidence_ref=_redact_str(snapshot.evidence_ref, limit=256),
        sim_provenance=sim_prov,
        profiler_integrity=prof_int,
    )


def dfx_child_env(
    op_id: str,
    *,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build environment variables propagating `op_id` to mindie_sim / mindie_profiler children."""
    env = dict(base_env) if base_env is not None else {}
    env["MINDIE_DFX_OP_ID"] = str(op_id)
    env["MINDIE_DFX_TRACE"] = "1"
    return env


def parse_dfx_trace_sentinel(stderr: str) -> dict[str, object] | None:
    """Extract and redact the last `__MINDIE_DFX_TRACE__ <json>` sentinel line from child stderr."""
    if not stderr or DFX_TRACE_SENTINEL not in stderr:
        return None
    for line in reversed(stderr.splitlines()):
        stripped = line.strip()
        if not stripped.startswith(DFX_TRACE_SENTINEL):
            continue
        remainder = stripped[len(DFX_TRACE_SENTINEL) :].lstrip(" :")
        if not remainder.startswith("{"):
            continue
        from mindie_agent.core.redact import redact_local

        redacted_res, _ = redact_local(remainder)
        try:
            parsed = cast(object, json.loads(redacted_res.redacted_text))
        except json.JSONDecodeError as exc:
            record_degraded("dfx_trace_sentinel_malformed_json", f"{type(exc).__name__}: {exc}")
            continue
        if isinstance(parsed, dict):
            return cast(dict[str, object], parsed)
    return None


def build_child_error(
    exc: BaseException, *, component: str, op_id: str, exit_code: int = 1,
    message: str | None = None,
) -> dict[str, str | int]:
    """Build the six-field child-error document for stderr."""
    from mindie_agent.core.redact import redact_text_local

    return {
        "schema": CHILD_ERROR_SCHEMA,
        "component": redact_text_local(component)[:64],
        "op_id": redact_text_local(op_id)[:64],
        "error_type": redact_text_local(type(exc).__name__)[:64],
        "message": redact_text_local(str(exc) if message is None else message)[:1024],
        "exit_code": int(exit_code),
    }


def build_dfx_trace_sentinel(payload: Mapping[str, object]) -> str:
    """Encode a trace payload as one sentinel-prefixed ASCII JSON line."""
    obj: dict[str, object] = dict(payload)
    return DFX_TRACE_SENTINEL + " " + json.dumps(obj, ensure_ascii=True, allow_nan=False, separators=(",", ":")) + "\n"


def _write_dfx_line(line: str, stream: TextIO | None) -> str:
    target = sys.stderr if stream is None else stream
    target.write(line)
    target.flush()
    return line


def write_dfx_trace_sentinel(payload: Mapping[str, object], *, stream: TextIO | None = None) -> str:
    return _write_dfx_line(build_dfx_trace_sentinel(payload), stream)


def write_child_error(
    exc: BaseException, *, component: str, op_id: str, exit_code: int = 1,
    message: str | None = None, stream: TextIO | None = None, ensure_ascii: bool = True,
) -> str:
    payload = build_child_error(exc, component=component, op_id=op_id, exit_code=exit_code, message=message)
    return _write_dfx_line(json.dumps(payload, ensure_ascii=ensure_ascii, separators=(",", ":")) + "\n", stream)
