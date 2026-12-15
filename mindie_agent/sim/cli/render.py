# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""One-screen high-signal-to-noise renderers (text / md / json) for ``mindie sim``.

[Role] Format predictions, causal explanations, counterfactual comparisons,
  trace reconciliations, grid sweeps, catalog lookups, calibration receipts,
  and ``SimDiagnosticError`` guidance into bounded 1-screen text, Markdown, or
  canonical JSON.
[Invariants] Line 1 of text/md simulation output ALWAYS surfaces the SKU
  calibration badge, degraded warnings count, and unconsumed flags alert.
  Pure read-only formatter; never mutates predictions or performs I/O.
[Timeouts & Locks] Pure in-memory formatting; no I/O or locks.
[Side-Effect Policy] Read-only.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Final, TypeAlias

from mindie_agent.sim.agent import (
    CalibrationBadge,
    ExplainReport,
    ReconcileSummary,
    ServicePrediction,
    StepPrediction,
    SweepResult,
)
from mindie_agent.sim.explain import (
    ONE_SCREEN_MAX_LINES,
    ExplainSummaryPayload,
    RenderFormat,
    render_explain,
)
from mindie_agent.sim.ir.comparison import ModelingComparison
from mindie_agent.sim.schema.json_wire import PlainJsonValue
from mindie_agent.sim.spec import CompositionReceipt, SimDiagnosticError

PlainJsonObject: TypeAlias = dict[str, PlainJsonValue]

_NS_PER_MS: Final[float] = 1_000_000.0
_PERCENT_SCALE: Final[float] = 100.0
_SHORT_HASH: Final[int] = 12
_TOP_LIMIT: Final[int] = 5
_BYTES_PER_GIB: Final[float] = float(1024 ** 3)


def _short(digest: str) -> str:
    return digest[:_SHORT_HASH] if digest else "-"


def _jstrs(items: Sequence[str]) -> list[PlainJsonValue]:
    return [str(x) for x in items]


def _headline(
    badge: CalibrationBadge,
    admission_tier: str,
    degraded: Sequence[str],
    unconsumed: Sequence[str],
) -> str:
    cal = (
        f"[SKU:{badge.sku} | {badge.status} "
        f"{badge.calibrated_primitives}/{badge.total_primitives} | "
        f"tier={admission_tier}]"
    )
    deg = f"[DEGRADED:{len(degraded)} {degraded[0]}]" if degraded else "[DEGRADED:0]"
    if unconsumed:
        preview = ",".join(unconsumed[:4])
        flags = f"[UNCONSUMED_FLAGS:{len(unconsumed)} {preview}]"
    else:
        flags = "[UNCONSUMED_FLAGS:0]"
    return f"{cal} {deg} {flags}"


def _clamp(lines: list[str], limit: int = ONE_SCREEN_MAX_LINES) -> str:
    if len(lines) <= limit:
        return "\n".join(lines)
    omitted = len(lines) - (limit - 1)
    return "\n".join((*lines[: limit - 1], f"... ({omitted} more line(s) truncated)"))


def _merge_warnings(
    pred_warnings: Sequence[str], receipt: CompositionReceipt | None,
) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    sources: list[str] = list(pred_warnings)
    if receipt is not None:
        sources.extend(receipt.warnings)
        sources.extend(
            f"{n.field_path}:{n.requested_value}->{n.effective_value}"
            for n in receipt.normalizations
        )
    for item in sources:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return tuple(out)


def _merge_unconsumed(
    pred_flags: Sequence[str], receipt: CompositionReceipt | None,
) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    sources: list[str] = list(pred_flags)
    if receipt is not None:
        sources.extend(entry.flag for entry in receipt.unconsumed_flags)
    for item in sources:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return tuple(out)


def format_json_document(payload: PlainJsonObject) -> str:
    """Serialize a canonical plain-JSON dictionary with deterministic key ordering."""
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)


def step_prediction_payload(
    pred: StepPrediction,
    *,
    receipt: CompositionReceipt | None = None,
) -> PlainJsonObject:
    """Project ``StepPrediction`` into a clean JSON-safe dictionary."""
    degraded = _merge_warnings((*pred.calibration.warnings, *pred.degraded_warnings), receipt)
    unconsumed = _merge_unconsumed(pred.unconsumed_flags, receipt)
    bn_rows: list[PlainJsonValue] = [
        {
            "resource": res.value,
            "duration_ns": ns,
            "share_pct": round((ns * _PERCENT_SCALE) / pred.span_ns, 2),
        }
        for res, ns in pred.bottlenecks
    ]
    return {
        "schema": "mindie-sim.predict-step/2",
        "mode": "step",
        "phase": pred.phase,
        "admission_tier": pred.admission_tier,
        "span_ns": pred.span_ns,
        "span_ms": round(pred.span_ms, 6),
        "dominant_bottleneck": pred.dominant_bottleneck.value,
        "bottlenecks": bn_rows,
        "memory": {
            "fits_hbm": pred.memory.fits_hbm,
            "hbm_capacity_gib": round(pred.memory.hbm_capacity_bytes / _BYTES_PER_GIB, 3),
            "peak_resident_gib": round(pred.memory.peak_resident_bytes / _BYTES_PER_GIB, 3),
            "weight_gib": round(pred.memory.weight_bytes / _BYTES_PER_GIB, 3),
            "kv_cache_gib": round(pred.memory.kv_cache_bytes / _BYTES_PER_GIB, 3),
            "headroom_gib": round(pred.memory.headroom_bytes / _BYTES_PER_GIB, 3),
            "allocation_digest": pred.memory.allocation_digest,
        },
        "calibration": {
            "sku": pred.calibration.sku,
            "status": pred.calibration.status,
            "calibrated_primitives": pred.calibration.calibrated_primitives,
            "total_primitives": pred.calibration.total_primitives,
            "badge": pred.calibration.label,
        },
        "digests": {
            "spec_digest": pred.spec_digest,
            "resolved_digest": pred.resolved_digest,
            "realized_execution_sha256": pred.realized_execution_sha256,
            "table_sha256": pred.table_sha256,
            "effective_table_sha256": pred.effective_table_sha256,
        },
        "degraded_warnings": _jstrs(degraded),
        "unconsumed_flags": _jstrs(unconsumed),
    }


def render_step_prediction(
    pred: StepPrediction,
    *,
    fmt: RenderFormat,
    receipt: CompositionReceipt | None = None,
) -> tuple[PlainJsonObject, str]:
    """Render a single-step prediction in text, md, or json."""
    payload = step_prediction_payload(pred, receipt=receipt)
    if fmt == "json":
        return payload, format_json_document(payload)
    degraded = _merge_warnings((*pred.calibration.warnings, *pred.degraded_warnings), receipt)
    unconsumed = _merge_unconsumed(pred.unconsumed_flags, receipt)
    summary_payload = ExplainSummaryPayload(
        sku=pred.calibration.sku,
        calibration_status=pred.calibration.status,
        calibrated_primitives=pred.calibration.calibrated_primitives,
        total_primitives=pred.calibration.total_primitives,
        degraded_warnings=degraded,
        unconsumed_flags=unconsumed,
        admission_tier=pred.admission_tier,
        step_time_ns=pred.span_ns,
        spec_digest=pred.spec_digest,
        resolved_digest=pred.resolved_digest,
        realized_execution_sha256=pred.realized_execution_sha256,
        table_sha256=pred.table_sha256,
        effective_table_sha256=pred.effective_table_sha256,
        bottlenecks=tuple((res.value, ns) for res, ns in pred.bottlenecks),
    )
    rendered = render_explain(summary_payload, fmt=fmt)
    mem_line = (
        f"Memory: fits={pred.memory.fits_hbm} "
        f"peak={pred.memory.peak_resident_bytes / _BYTES_PER_GIB:.2f}/"
        f"{pred.memory.hbm_capacity_bytes / _BYTES_PER_GIB:.2f} GiB "
        f"(weights={pred.memory.weight_bytes / _BYTES_PER_GIB:.2f}, "
        f"kv={pred.memory.kv_cache_bytes / _BYTES_PER_GIB:.2f})"
    )
    if fmt == "md":
        mem_line = f"- **Memory**: `{mem_line.removeprefix('Memory: ')}`"
    return payload, f"{rendered}\n{mem_line}"


def render_service_prediction(
    pred: ServicePrediction,
    *,
    fmt: RenderFormat,
    receipt: CompositionReceipt | None = None,
) -> tuple[PlainJsonObject, str]:
    """Render a service-level prediction (TTFT/TPOT/throughput) in text, md, or json."""
    degraded = _merge_warnings((*pred.calibration.warnings, *pred.degraded_warnings), receipt)
    unconsumed = _merge_unconsumed(pred.unconsumed_flags, receipt)
    payload: PlainJsonObject = {
        "schema": "mindie-sim.predict-service/2",
        "mode": "service",
        "deployment_mode": pred.deployment_mode,
        "admission_tier": pred.admission_tier,
        "feasible": pred.feasible,
        "ttft_ms": round(pred.ttft_ms, 4) if pred.ttft_ms is not None else None,
        "tpot_ms": round(pred.tpot_ms, 4) if pred.tpot_ms is not None else None,
        "throughput_tokens_per_s": round(pred.throughput_tokens_per_s, 3),
        "dominant_bottleneck": pred.dominant_bottleneck.value,
        "sla_violations": _jstrs(pred.sla_violations),
        "memory": {
            "fits_hbm": pred.memory.fits_hbm,
            "hbm_capacity_gib": round(pred.memory.hbm_capacity_bytes / _BYTES_PER_GIB, 3),
            "peak_resident_gib": round(pred.memory.peak_resident_bytes / _BYTES_PER_GIB, 3),
        },
        "calibration": {
            "sku": pred.calibration.sku,
            "status": pred.calibration.status,
            "calibrated_primitives": pred.calibration.calibrated_primitives,
            "total_primitives": pred.calibration.total_primitives,
            "badge": pred.calibration.label,
        },
        "digests": {
            "spec_digest": pred.spec_digest,
            "resolved_digest": pred.resolved_digest,
            "realized_execution_sha256": pred.realized_execution_sha256,
            "table_sha256": pred.table_sha256,
            "effective_table_sha256": pred.effective_table_sha256,
        },
        "degraded_warnings": _jstrs(degraded),
        "unconsumed_flags": _jstrs(unconsumed),
    }
    if fmt == "json":
        return payload, format_json_document(payload)
    head = _headline(pred.calibration, pred.admission_tier, degraded, unconsumed)
    ttft = f"{pred.ttft_ms:.3f} ms" if pred.ttft_ms is not None else "-"
    tpot = f"{pred.tpot_ms:.3f} ms" if pred.tpot_ms is not None else "-"
    if fmt == "md":
        lines = [
            f"**{head}**",
            f"- **Service ({pred.deployment_mode})**: `feasible={pred.feasible}` `TTFT={ttft}` `TPOT={tpot}` `throughput={pred.throughput_tokens_per_s:.2f} tok/s`",
            f"- **Dominant Bottleneck**: `{pred.dominant_bottleneck.value}` | `fits_hbm={pred.memory.fits_hbm}`",
            f"- **Digests**: `spec={_short(pred.spec_digest)}` `resolved={_short(pred.resolved_digest)}` `exec={_short(pred.realized_execution_sha256)}`",
        ]
    else:
        lines = [
            head,
            f"Service({pred.deployment_mode}): feasible={pred.feasible} | TTFT={ttft} | TPOT={tpot} | throughput={pred.throughput_tokens_per_s:.2f} tok/s",
            f"Bottleneck: {pred.dominant_bottleneck.value} | fits_hbm={pred.memory.fits_hbm} | peak={pred.memory.peak_resident_bytes / _BYTES_PER_GIB:.2f}/{pred.memory.hbm_capacity_bytes / _BYTES_PER_GIB:.2f} GiB",
            f"Digests: spec={_short(pred.spec_digest)} resolved={_short(pred.resolved_digest)} exec={_short(pred.realized_execution_sha256)}",
        ]
    for violation in pred.sla_violations:
        lines.append(f"SLA_VIOLATION: {violation}")
    return payload, _clamp(lines)


def render_explain_output(
    report: ExplainReport,
    *,
    fmt: RenderFormat,
    receipt: CompositionReceipt | None = None,
    reconcile_summary: ReconcileSummary | None = None,
) -> tuple[PlainJsonObject, str]:
    """Render an ``explain`` report (optionally paired with ``--against-trace``)."""
    pred = report.prediction
    degraded = _merge_warnings((*pred.calibration.warnings, *pred.degraded_warnings), receipt)
    unconsumed = _merge_unconsumed(pred.unconsumed_flags, receipt)
    trace_diff = reconcile_summary.trace_diff if reconcile_summary is not None else None
    summary_payload = ExplainSummaryPayload(
        sku=pred.calibration.sku,
        calibration_status=pred.calibration.status,
        calibrated_primitives=pred.calibration.calibrated_primitives,
        total_primitives=pred.calibration.total_primitives,
        degraded_warnings=degraded,
        unconsumed_flags=unconsumed,
        admission_tier=pred.admission_tier,
        step_time_ns=pred.span_ns,
        spec_digest=pred.spec_digest,
        resolved_digest=pred.resolved_digest,
        realized_execution_sha256=pred.realized_execution_sha256,
        table_sha256=pred.table_sha256,
        effective_table_sha256=pred.effective_table_sha256,
        bottlenecks=tuple((res.value, ns) for res, ns in pred.bottlenecks),
        forward_impacts=(report.forward_impact,) if report.forward_impact is not None else (),
        backward_causes=(report.backward_cause,) if report.backward_cause is not None else (),
        trace_diff=trace_diff,
    )
    rendered = render_explain(summary_payload, fmt=fmt)
    fwd_obj: PlainJsonValue = (
        {
            "spec_field": report.forward_impact.spec_field,
            "affected_share_pct": report.forward_impact.affected_share_pct,
            "total_affected_ns": report.forward_impact.total_affected_ns,
            "kernel_count": len(report.forward_impact.physical_kernels),
        }
        if report.forward_impact is not None
        else None
    )
    back_obj: PlainJsonValue = (
        {
            "target_stage": report.backward_cause.target_stage,
            "target_id": report.backward_cause.target_id,
            "spec_fields": _jstrs([n.node_id for n in report.backward_cause.spec_fields]),
            "policy_decisions": _jstrs([n.node_id for n in report.backward_cause.policy_decisions]),
        }
        if report.backward_cause is not None
        else None
    )
    diff_obj: PlainJsonValue = (
        {
            "exact_order_match": trace_diff.exact_order_match,
            "expected_count": trace_diff.expected_count,
            "observed_count": trace_diff.observed_count,
            "first_divergence_index": trace_diff.first_divergence_index,
            "first_divergence_kind": trace_diff.first_divergence_kind,
            "first_divergence_reason": trace_diff.first_divergence_reason,
            "missing_kernel_count": trace_diff.missing_kernel_count,
            "extra_kernel_count": trace_diff.extra_kernel_count,
            "first_divergence_spec_fields": _jstrs(trace_diff.first_divergence_spec_fields),
            "first_divergence_policy_decisions": _jstrs(trace_diff.first_divergence_policy_decisions),
        }
        if trace_diff is not None
        else None
    )
    payload: PlainJsonObject = {
        "schema": "mindie-sim.explain/2",
        "prediction": step_prediction_payload(pred, receipt=receipt),
        "forward_impact": fwd_obj,
        "backward_cause": back_obj,
        "trace_diff": diff_obj,
    }
    if fmt == "json":
        return payload, format_json_document(payload)
    return payload, rendered


def render_comparison(
    baseline: StepPrediction,
    comparison: ModelingComparison,
    *,
    fmt: RenderFormat,
    receipt: CompositionReceipt | None = None,
) -> tuple[PlainJsonObject, str]:
    """Render a counterfactual ``ModelingComparison`` in text, md, or json."""
    degraded = _merge_warnings((*baseline.calibration.warnings, *baseline.degraded_warnings), receipt)
    unconsumed = _merge_unconsumed(baseline.unconsumed_flags, receipt)
    arms_json: list[PlainJsonValue] = []
    for arm in comparison.counterfactual_arms:
        gain = arm.gain
        arms_json.append({
            "arm_id": arm.arm_id,
            "layer": arm.layer,
            "status": arm.status,
            "admission_tier": arm.admission_tier,
            "pruning_kind": arm.pruning_kind,
            "pruning_reason": arm.pruning_reason,
            "equivalent_to_arm_id": arm.equivalent_to_arm_id,
            "failure_reason": arm.failure_reason,
            "independent_delta_ns": gain.independent_delta_ns if gain is not None else None,
            "realized_execution_sha256": arm.realized_execution_sha256,
            "unverified_assumptions": _jstrs(arm.unverified_assumptions),
        })
    matrix_json: list[PlainJsonValue] = [
        {
            "base_arm_id": row.base_arm_id,
            "added_arm_id": row.added_arm_id,
            "combined_arm_id": row.combined_arm_id,
            "combined_delta_ns": row.breakdown.combined_delta_ns,
            "conditional_incremental_delta_ns": row.breakdown.conditional_incremental_delta_ns,
            "synergy_delta_ns": row.synergy_delta_ns,
        }
        for row in comparison.incremental_matrix
    ]
    npu_json: list[PlainJsonValue] = [
        {
            "arm_id": exp.arm_id,
            "objective": exp.objective,
            "command_hint": exp.command_hint,
            "required_devices": exp.required_devices,
            "expected_metric_delta": exp.expected_metric_delta,
        }
        for exp in comparison.recommended_npu_experiments
    ]
    payload: PlainJsonObject = {
        "schema": "mindie-sim.compare/2",
        "baseline_span_ns": comparison.baseline.span_ns,
        "baseline_span_ms": round(comparison.baseline.span_ns / _NS_PER_MS, 6),
        "target_ns": comparison.target_ns,
        "calibration": {
            "sku": baseline.calibration.sku,
            "status": baseline.calibration.status,
            "calibrated_primitives": baseline.calibration.calibrated_primitives,
            "total_primitives": baseline.calibration.total_primitives,
        },
        "table_sha256": comparison.table_sha256 or comparison.baseline.table_sha256,
        "effective_table_sha256": (
            comparison.effective_table_sha256 or comparison.baseline.effective_table_sha256
        ),
        "arms": arms_json,
        "incremental_matrix": matrix_json,
        "recommended_npu_experiments": npu_json,
        "degraded_warnings": _jstrs(degraded),
        "unconsumed_flags": _jstrs(unconsumed),
    }
    if fmt == "json":
        return payload, format_json_document(payload)
    head = _headline(baseline.calibration, "counterfactual_hypothesis", degraded, unconsumed)
    lines = [
        f"**{head}**" if fmt == "md" else head,
        (
            f"Baseline: {comparison.baseline.span_ns / _NS_PER_MS:.3f} ms | "
            f"Target: {comparison.target_ns / _NS_PER_MS:.3f} ms | "
            f"Arms: {len(comparison.counterfactual_arms)}"
        ),
    ]
    for arm in comparison.counterfactual_arms[:_TOP_LIMIT + 3]:
        delta_txt = (
            f"delta={arm.gain.independent_delta_ns / _NS_PER_MS:+.3f}ms"
            if arm.gain is not None and arm.gain.independent_delta_ns is not None
            else (f"eq={arm.equivalent_to_arm_id}" if arm.equivalent_to_arm_id else arm.failure_reason or arm.pruning_reason or "-")
        )
        prefix = "- " if fmt == "md" else "  "
        lines.append(
            f"{prefix}{arm.arm_id} [{arm.status}/{arm.layer}] {delta_txt} exec={_short(arm.realized_execution_sha256)}"
        )
    if comparison.recommended_npu_experiments:
        top_exp = comparison.recommended_npu_experiments[0]
        lines.append(f"NextNpuExperiment: {top_exp.arm_id} -> {top_exp.objective}")
    return payload, _clamp(lines)


def render_sweep_result(
    result: SweepResult,
    *,
    fmt: RenderFormat,
    sku: str,
    calibration: CalibrationBadge | None,
    partial_budget: PlainJsonObject | None = None,
) -> tuple[PlainJsonObject, str]:
    """Render a ``SweepResult`` in text, md, or json."""
    rows: list[PlainJsonValue] = []
    for pt in result.points:
        pred = pt.prediction
        row: PlainJsonObject = {
            "label": pt.label,
            "status": pt.status,
            "spec_digest": pt.spec_digest,
            "failure_reason": pt.failure_reason,
        }
        match pred:
            case StepPrediction():
                row["span_ns"] = pred.span_ns
                row["span_ms"] = round(pred.span_ms, 6)
                row["dominant_bottleneck"] = pred.dominant_bottleneck.value
                row["fits_hbm"] = pred.memory.fits_hbm
            case ServicePrediction():
                row["ttft_ms"] = round(pred.ttft_ms, 4) if pred.ttft_ms is not None else None
                row["tpot_ms"] = round(pred.tpot_ms, 4) if pred.tpot_ms is not None else None
                row["throughput_tokens_per_s"] = round(pred.throughput_tokens_per_s, 3)
                row["feasible"] = pred.feasible
            case _:
                pass
        rows.append(row)
    payload: PlainJsonObject = {
        "schema": "mindie-sim.sweep/2",
        "sku": sku,
        "candidate_count": len(result.points),
        "pareto_labels": _jstrs(result.pareto_labels),
        "table_sha256": result.table_sha256,
        "effective_table_sha256": result.effective_table_sha256,
        "points": rows,
    }
    if partial_budget is not None:
        payload["domain_outcome"] = "partial"
        payload["error_code"] = "SIM_BUDGET_EXHAUSTED"
        payload["coverage_receipt"] = partial_budget
    if fmt == "json":
        return payload, format_json_document(payload)
    cal_hdr = (
        _headline(calibration, "structural_probe", (), ())
        if calibration is not None
        else f"[SKU:{sku} | sweep] [DEGRADED:0] [UNCONSUMED_FLAGS:0]"
    )
    lines = [
        f"**{cal_hdr}**" if fmt == "md" else cal_hdr,
        f"Sweep: {len(result.points)} candidate(s), {len(result.pareto_labels)} feasible | top={','.join(result.pareto_labels[:3]) or '-'}",
    ]
    for pt in result.points[:_TOP_LIMIT + 3]:
        pred = pt.prediction
        if isinstance(pred, StepPrediction):
            metric = f"{pred.span_ms:.3f} ms ({pred.dominant_bottleneck.value})"
        elif isinstance(pred, ServicePrediction):
            metric = f"TPOT={pred.tpot_ms or 0.0:.3f} ms, thr={pred.throughput_tokens_per_s:.1f} tok/s"
        else:
            metric = pt.failure_reason or pt.status
        prefix = "- " if fmt == "md" else "  "
        lines.append(f"{prefix}{pt.label}: [{pt.status}] {metric}")
    return payload, _clamp(lines)


def render_diagnostic_error(exc: SimDiagnosticError, *, fmt: RenderFormat) -> str:
    """Format a structured ``SimDiagnosticError`` with actionable repair guidance."""
    if fmt == "json":
        return format_json_document({
            "error": True,
            "code": exc.code,
            "field_path": exc.field_path,
            "offending_value": repr(exc.offending_value),
            "reason": exc.reason,
            "suggested_fix": exc.suggested_fix,
        })
    if fmt == "md":
        return (
            f"**Error `{exc.code}`** on `{exc.field_path}` (`{exc.offending_value!r}`): {exc.reason}\n"
            f"- **Suggested fix**: {exc.suggested_fix}"
        )
    return (
        f"Error [{exc.code}] {exc.field_path}={exc.offending_value!r}: {exc.reason}\n"
        f"Suggested fix: {exc.suggested_fix}"
    )


__all__ = [
    "PlainJsonObject",
    "format_json_document",
    "render_comparison",
    "render_diagnostic_error",
    "render_explain_output",
    "render_service_prediction",
    "render_step_prediction",
    "render_sweep_result",
    "step_prediction_payload",
]
