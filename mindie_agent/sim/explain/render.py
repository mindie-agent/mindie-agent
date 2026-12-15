# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""One-screen high-signal-to-noise terminal renderer (text / md / json).

[Role] Present SKU calibration badge, degraded warnings, and unconsumed flag
  alerts prominently on line 1, followed by compact digests, top bottlenecks,
  causal attribution, and ``--against-trace`` first-divergence diagnostics.
[Invariants] Pure read-only formatter; never mutates IR or computes physics.
  Text and Markdown outputs stay bounded within ``max_lines`` (default 24).
[Timeouts & Locks] Pure in-memory string formatting; no I/O or locks.
[Side-Effect Policy] Read-only.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Final, Literal

from mindie_agent.sim.schema.json_wire import PlainJsonValue

from .diff_trace import TraceDiffReport
from .trace_map import BackwardCauseResult, ForwardImpactResult

RenderFormat = Literal["text", "md", "json"]
CalibrationBadgeStatus = Literal[
    "calibrated",
    "partial_calibrated",
    "nominal_uncalibrated",
    "transferred_analytical",
]
ExplainAdmissionTier = Literal[
    "certified_shipping",
    "structural_probe",
    "counterfactual_hypothesis",
]

ONE_SCREEN_MAX_LINES: Final[int] = 24
SHORT_DIGEST_LEN: Final[int] = 12
TOP_BOTTLENECKS_LIMIT: Final[int] = 5
TOP_IMPACTED_KERNELS_LIMIT: Final[int] = 4
_NS_PER_MS: Final[float] = 1_000_000.0
_PERCENT_SCALE: Final[float] = 100.0
_VALID_FORMATS: Final[frozenset[str]] = frozenset({"text", "md", "json"})


@dataclass(frozen=True, slots=True)
class ExplainSummaryPayload:
    """Compact read-only input contract for one-screen causal explain rendering."""

    sku: str
    calibration_status: CalibrationBadgeStatus
    calibrated_primitives: int = 0
    total_primitives: int = 0
    degraded_warnings: tuple[str, ...] = ()
    unconsumed_flags: tuple[str, ...] = ()
    admission_tier: ExplainAdmissionTier = "structural_probe"
    step_time_ns: int | None = None
    spec_digest: str = ""
    resolved_digest: str = ""
    realized_execution_sha256: str = ""
    table_sha256: str = ""
    effective_table_sha256: str = ""
    bottlenecks: tuple[tuple[str, int], ...] = ()
    forward_impacts: tuple[ForwardImpactResult, ...] = ()
    backward_causes: tuple[BackwardCauseResult, ...] = ()
    trace_diff: TraceDiffReport | None = None
    max_lines: int = ONE_SCREEN_MAX_LINES

    def __post_init__(self) -> None:
        if not self.sku.strip():
            raise ValueError("explain_render_sku_required")
        if self.max_lines < 1:
            raise ValueError("explain_render_max_lines_positive")


def _short_hash(digest: str) -> str:
    return digest[:SHORT_DIGEST_LEN] if digest else "-"


def _bottleneck_sort_key(item: tuple[str, int]) -> tuple[int, str]:
    return (-item[1], item[0])


def _headline_tokens(payload: ExplainSummaryPayload) -> tuple[str, str, str]:
    cal_badge = (
        f"[SKU:{payload.sku} | {payload.calibration_status} "
        f"{payload.calibrated_primitives}/{payload.total_primitives} | "
        f"tier={payload.admission_tier}]"
    )
    if payload.degraded_warnings:
        degraded = (
            f"[DEGRADED:{len(payload.degraded_warnings)} "
            f"{payload.degraded_warnings[0]}]"
        )
    else:
        degraded = "[DEGRADED:0]"
    if payload.unconsumed_flags:
        preview = ",".join(payload.unconsumed_flags[:TOP_IMPACTED_KERNELS_LIMIT])
        flags = f"[UNCONSUMED_FLAGS:{len(payload.unconsumed_flags)} {preview}]"
    else:
        flags = "[UNCONSUMED_FLAGS:0]"
    return cal_badge, degraded, flags


def _clamp_lines(lines: list[str], limit: int) -> str:
    if len(lines) <= limit:
        return "\n".join(lines)
    omitted = len(lines) - (limit - 1)
    return "\n".join((*lines[: limit - 1], f"... ({omitted} more line(s) truncated)"))


def _render_text(payload: ExplainSummaryPayload) -> str:
    cal_badge, degraded_badge, flags_badge = _headline_tokens(payload)
    lines: list[str] = [f"{cal_badge} {degraded_badge} {flags_badge}"]
    if payload.step_time_ns is not None:
        lines.append(
            f"Step: {payload.step_time_ns / _NS_PER_MS:.3f} ms ({payload.step_time_ns} ns) | "
            f"spec={_short_hash(payload.spec_digest)} "
            f"resolved={_short_hash(payload.resolved_digest)} "
            f"exec={_short_hash(payload.realized_execution_sha256)}"
        )
    elif payload.spec_digest or payload.resolved_digest or payload.realized_execution_sha256:
        lines.append(
            f"Digests: spec={_short_hash(payload.spec_digest)} "
            f"resolved={_short_hash(payload.resolved_digest)} "
            f"exec={_short_hash(payload.realized_execution_sha256)}"
        )
    if payload.table_sha256 or payload.effective_table_sha256:
        lines.append(
            f"Primitives: table={_short_hash(payload.table_sha256)} "
            f"effective={_short_hash(payload.effective_table_sha256)}"
        )
    if payload.bottlenecks:
        total = payload.step_time_ns or sum(ns for _, ns in payload.bottlenecks)
        ranked = sorted(payload.bottlenecks, key=_bottleneck_sort_key)
        parts = [
            f"{name}={ns / _NS_PER_MS:.3f}ms({(ns * _PERCENT_SCALE / total):.1f}%)"
            if total > 0
            else f"{name}={ns}ns"
            for name, ns in ranked[:TOP_BOTTLENECKS_LIMIT]
        ]
        lines.append("Bottlenecks: " + ", ".join(parts))
    for warning in payload.degraded_warnings[1:]:
        lines.append(f"WARN(degraded): {warning}")
    if len(payload.unconsumed_flags) > TOP_IMPACTED_KERNELS_LIMIT:
        lines.append("WARN(unconsumed_flags): " + ", ".join(payload.unconsumed_flags))
    for impact in payload.forward_impacts:
        k_preview = ", ".join(
            f"{k.kernel_symbol}({k.share_of_total_pct:.1f}%)"
            for k in impact.physical_kernels[:TOP_IMPACTED_KERNELS_LIMIT]
        )
        lines.append(
            f"Forward[{impact.spec_field}]: {len(impact.physical_kernels)} kernel(s), "
            f"{impact.affected_share_pct:.1f}% ({impact.total_affected_ns} ns) -> {k_preview or '-'}"
        )
    for cause in payload.backward_causes:
        specs = ",".join(node.node_id for node in cause.spec_fields) or "-"
        rules = ",".join(node.node_id for node in cause.policy_decisions) or "-"
        lines.append(
            f"Backward[{cause.target_stage}:{cause.target_id}]: "
            f"spec=[{specs}] rules=[{rules}]"
        )
    if payload.trace_diff is not None:
        diff = payload.trace_diff
        status = "MATCH" if diff.exact_order_match else f"DIVERGED@{diff.first_divergence_index}"
        lines.append(
            f"TraceDiff[{status}]: kind={diff.first_divergence_kind} "
            f"missing={diff.missing_kernel_count} extra={diff.extra_kernel_count} "
            f"sig_mismatch={len(diff.signature_mismatches)}"
        )
        if not diff.exact_order_match:
            lines.append(f"  Reason: {diff.first_divergence_reason}")
            if diff.first_divergence_spec_fields or diff.first_divergence_policy_decisions:
                lines.append(
                    f"  RootCause: spec={list(diff.first_divergence_spec_fields)} "
                    f"rules={list(diff.first_divergence_policy_decisions)}"
                )
    return _clamp_lines(lines, payload.max_lines)


def _render_md(payload: ExplainSummaryPayload) -> str:
    cal_badge, degraded_badge, flags_badge = _headline_tokens(payload)
    lines: list[str] = [f"**{cal_badge}** `{degraded_badge}` `{flags_badge}`"]
    if payload.step_time_ns is not None:
        lines.append(
            f"- **Step**: `{payload.step_time_ns / _NS_PER_MS:.3f} ms` (`{payload.step_time_ns} ns`) | "
            f"`spec={_short_hash(payload.spec_digest)}` "
            f"`resolved={_short_hash(payload.resolved_digest)}` "
            f"`exec={_short_hash(payload.realized_execution_sha256)}`"
        )
    if payload.table_sha256 or payload.effective_table_sha256:
        lines.append(
            f"- **Primitive Tables**: `table={_short_hash(payload.table_sha256)}` "
            f"`effective={_short_hash(payload.effective_table_sha256)}`"
        )
    if payload.bottlenecks:
        total = payload.step_time_ns or sum(ns for _, ns in payload.bottlenecks)
        ranked = sorted(payload.bottlenecks, key=_bottleneck_sort_key)
        summary = ", ".join(
            f"`{name}` {ns / _NS_PER_MS:.3f} ms ({(ns * _PERCENT_SCALE / total):.1f}%)"
            if total > 0
            else f"`{name}` {ns} ns"
            for name, ns in ranked[:TOP_BOTTLENECKS_LIMIT]
        )
        lines.append(f"- **Bottlenecks**: {summary}")
    for impact in payload.forward_impacts:
        lines.append(
            f"- **Forward `{impact.spec_field}`**: {len(impact.physical_kernels)} kernel(s), "
            f"`{impact.affected_share_pct:.1f}%` (`{impact.total_affected_ns} ns`)"
        )
    for cause in payload.backward_causes:
        specs = ", ".join(f"`{node.node_id}`" for node in cause.spec_fields) or "`-`"
        rules = ", ".join(f"`{node.node_id}`" for node in cause.policy_decisions) or "`-`"
        lines.append(
            f"- **Backward `{cause.target_stage}:{cause.target_id}`**: "
            f"spec={specs}; rules={rules}"
        )
    if payload.trace_diff is not None:
        diff = payload.trace_diff
        lines.append(
            f"- **Trace Diff**: `exact={diff.exact_order_match}` "
            f"`first_idx={diff.first_divergence_index}` `kind={diff.first_divergence_kind}` "
            f"`missing={diff.missing_kernel_count}` `extra={diff.extra_kernel_count}`"
        )
        if not diff.exact_order_match:
            lines.append(f"  - {diff.first_divergence_reason}")
            if diff.first_divergence_spec_fields or diff.first_divergence_policy_decisions:
                lines.append(
                    f"  - **RootCause**: spec=`{list(diff.first_divergence_spec_fields)}` "
                    f"rules=`{list(diff.first_divergence_policy_decisions)}`"
                )
    return _clamp_lines(lines, payload.max_lines)


def _render_json(payload: ExplainSummaryPayload) -> str:
    cal_badge, degraded_badge, flags_badge = _headline_tokens(payload)
    body: dict[str, PlainJsonValue] = {
        "header": {
            "sku": payload.sku,
            "calibration_status": payload.calibration_status,
            "calibrated_primitives": payload.calibrated_primitives,
            "total_primitives": payload.total_primitives,
            "calibration_badge": cal_badge,
            "degraded_badge": degraded_badge,
            "unconsumed_flags_badge": flags_badge,
            "degraded_warnings": list(payload.degraded_warnings),
            "unconsumed_flags": list(payload.unconsumed_flags),
            "admission_tier": payload.admission_tier,
        },
        "step_time_ns": payload.step_time_ns,
        "digests": {
            "spec_digest": payload.spec_digest,
            "resolved_digest": payload.resolved_digest,
            "realized_execution_sha256": payload.realized_execution_sha256,
            "table_sha256": payload.table_sha256,
            "effective_table_sha256": payload.effective_table_sha256,
        },
        "bottlenecks": [
            {"resource": name, "duration_ns": ns} for name, ns in payload.bottlenecks
        ],
        "forward_impacts": [
            {
                "spec_field": impact.spec_field,
                "total_affected_ns": impact.total_affected_ns,
                "total_step_ns": impact.total_step_ns,
                "affected_share_pct": impact.affected_share_pct,
                "policy_decisions": [node.node_id for node in impact.policy_decisions],
                "logical_ops": [node.node_id for node in impact.logical_ops],
                "physical_kernels": [
                    {
                        "kernel_id": k.kernel_id,
                        "kernel_symbol": k.kernel_symbol,
                        "duration_ns": k.duration_ns,
                        "share_of_total_pct": k.share_of_total_pct,
                        "bottlenecks": list(k.bottlenecks),
                        "explanation": k.explanation,
                    }
                    for k in impact.physical_kernels
                ],
            }
            for impact in payload.forward_impacts
        ],
        "backward_causes": [
            {
                "target_stage": cause.target_stage,
                "target_id": cause.target_id,
                "spec_fields": [node.node_id for node in cause.spec_fields],
                "policy_decisions": [node.node_id for node in cause.policy_decisions],
                "logical_ops": [node.node_id for node in cause.logical_ops],
                "physical_kernels": [node.node_id for node in cause.physical_kernels],
                "engine_events": [node.node_id for node in cause.engine_events],
                "causal_paths": [
                    [[stage, nid] for stage, nid in path] for path in cause.causal_paths
                ],
            }
            for cause in payload.backward_causes
        ],
        "trace_diff": payload.trace_diff.to_dict() if payload.trace_diff is not None else None,
    }
    return json.dumps(body, indent=2, sort_keys=True)


def render_explain(
    payload: ExplainSummaryPayload,
    *,
    fmt: RenderFormat = "text",
) -> str:
    """Render a one-screen high-signal-to-noise causal explanation in text, md, or json."""
    if fmt not in _VALID_FORMATS:
        raise ValueError(f"unsupported_render_format:{fmt}")
    if fmt == "text":
        return _render_text(payload)
    if fmt == "md":
        return _render_md(payload)
    return _render_json(payload)
