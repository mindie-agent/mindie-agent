# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Frozen stdlib contracts for ``mindie profiler op-pipe`` analysis and collection.

[Role]
  Define immutable, self-describing metric and report records for operator-level
  hardware pipe analysis (BIU DB, ``.npu-rep``, 24B ``cycle_timer.hpp`` vs 32B
  ``MCR1`` CycleRing, 5-PIPE ablation, and active ``npu-compute`` collection).

[Invariants]
  * Pure Python stdlib only (no third-party or sibling-engine imports).
  * Every metric explicitly distinguishes ``value | measured_zero | unobserved |
    not_applicable`` and carries source, tool_version, raw/normalized units,
    and sampling_scope.
  * Signed ablation deltas ``delta_drop_us = T_full - T_drop`` are NEVER
    clamped to zero and marginal drops are NEVER summed as an overlap ratio.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

OP_PIPE_SCHEMA = "mindie-op-pipe-report/1"
OP_PIPE_RECEIPT_SCHEMA = "mindie-op-pipe-receipt/1"
CYCLE_TIMER_24B_META_SCHEMA = "mindie-cycle-timer-meta/1"
NPU_COMPUTE_PROVENANCE_SCHEMA = "mindie-npu-compute-provenance/1"

MetricState = Literal["value", "measured_zero", "unobserved", "not_applicable"]
MetricCompleteness = Literal["complete", "partial", "unobserved", "not_applicable"]
OpPipeMode = Literal["analyze", "collect"]
OpPipeVerdict = Literal["pass", "attribution_unknown", "tool_unavailable", "fail"]
HintSeverity = Literal["high", "medium", "low"]
CycleTimer24BKind = Literal["work", "wait", "async"]

_VALID_METRIC_STATES: frozenset[str] = frozenset({"value", "measured_zero", "unobserved", "not_applicable"})
_VALID_COMPLETENESS: frozenset[str] = frozenset({"complete", "partial", "unobserved", "not_applicable"})


def _require_nonempty(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _require_finite_number(value: object, field_name: str) -> float | int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{field_name} must be a finite int or float, got {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class MetricValue:
    """Self-describing operator pipe metric with four explicit measurement states."""

    name: str
    state: MetricState
    value: float | int | None
    source: str
    tool_version: str
    raw_unit: str
    normalized_unit: str
    sampling_scope: str
    numerator: float | int | None = None
    denominator: float | int | None = None
    completeness: MetricCompleteness = "complete"
    missing_reason: str | None = None
    product: str | None = None
    section: str | None = None

    def __post_init__(self) -> None:
        _require_nonempty(self.name, "name")
        _require_nonempty(self.source, "source")
        _require_nonempty(self.tool_version, "tool_version")
        _require_nonempty(self.raw_unit, "raw_unit")
        _require_nonempty(self.normalized_unit, "normalized_unit")
        _require_nonempty(self.sampling_scope, "sampling_scope")
        if self.state not in _VALID_METRIC_STATES:
            raise ValueError(f"unsupported metric state: {self.state!r}")
        if self.completeness not in _VALID_COMPLETENESS:
            raise ValueError(f"unsupported completeness: {self.completeness!r}")
        if self.state in ("unobserved", "not_applicable"):
            if self.value is not None:
                raise ValueError(f"metric {self.name!r} with state={self.state!r} must have value=None")
            _require_nonempty(self.missing_reason or "", f"{self.name}.missing_reason")
        elif self.state == "measured_zero":
            num = _require_finite_number(self.value, f"{self.name}.value")
            if float(num) != 0.0:
                raise ValueError(f"metric {self.name!r} with state='measured_zero' must have value 0, got {num!r}")
        else:
            num = _require_finite_number(self.value, f"{self.name}.value")
            if float(num) == 0.0:
                raise ValueError(
                    f"metric {self.name!r} with value 0 must use state='measured_zero', not 'value'"
                )
        if self.numerator is not None:
            _require_finite_number(self.numerator, f"{self.name}.numerator")
        if self.denominator is not None:
            _require_finite_number(self.denominator, f"{self.name}.denominator")


def metric_from_number(
    name: str,
    value: float | int,
    *,
    source: str,
    tool_version: str,
    raw_unit: str,
    normalized_unit: str,
    sampling_scope: str,
    numerator: float | int | None = None,
    denominator: float | int | None = None,
    completeness: MetricCompleteness = "complete",
    missing_reason: str | None = None,
    product: str | None = None,
    section: str | None = None,
) -> MetricValue:
    """Construct a measured MetricValue, classifying exact zero as ``measured_zero``."""
    num = _require_finite_number(value, f"{name}.value")
    state: MetricState = "measured_zero" if float(num) == 0.0 else "value"
    return MetricValue(
        name=name,
        state=state,
        value=num,
        source=source,
        tool_version=tool_version,
        raw_unit=raw_unit,
        normalized_unit=normalized_unit,
        sampling_scope=sampling_scope,
        numerator=numerator,
        denominator=denominator,
        completeness=completeness,
        missing_reason=missing_reason,
        product=product,
        section=section,
    )


def metric_unobserved(
    name: str,
    *,
    source: str,
    tool_version: str,
    raw_unit: str,
    normalized_unit: str,
    sampling_scope: str,
    missing_reason: str,
    completeness: MetricCompleteness = "unobserved",
    product: str | None = None,
    section: str | None = None,
) -> MetricValue:
    """Construct an explicitly unobserved metric (never zero-filled)."""
    return MetricValue(
        name=name,
        state="unobserved",
        value=None,
        source=source,
        tool_version=tool_version,
        raw_unit=raw_unit,
        normalized_unit=normalized_unit,
        sampling_scope=sampling_scope,
        completeness=completeness,
        missing_reason=missing_reason,
        product=product,
        section=section,
    )


def metric_not_applicable(
    name: str,
    *,
    source: str,
    tool_version: str,
    raw_unit: str,
    normalized_unit: str,
    sampling_scope: str,
    missing_reason: str,
    product: str | None = None,
    section: str | None = None,
) -> MetricValue:
    """Construct an explicitly not-applicable metric (e.g., non-ablatable MTE1)."""
    return MetricValue(
        name=name,
        state="not_applicable",
        value=None,
        source=source,
        tool_version=tool_version,
        raw_unit=raw_unit,
        normalized_unit=normalized_unit,
        sampling_scope=sampling_scope,
        completeness="not_applicable",
        missing_reason=missing_reason,
        product=product,
        section=section,
    )


@dataclass(frozen=True, slots=True)
class OpPipeHint:
    """Actionable hardware-grounded pipe optimization or integrity hint."""

    code: str
    severity: HintSeverity
    bottleneck_pipe: str
    summary: str
    evidence: str
    suggested_mutation: str


@dataclass(frozen=True, slots=True)
class PmuCorrelationAssessment:
    """Explicit guard preventing globalTaskId-only PMU joins across graph replays or overlaps."""

    ok: bool
    reason: str
    join_keys_present: tuple[str, ...]
    missing_keys: tuple[str, ...]
    global_task_id_only_rejected: bool


@dataclass(frozen=True, slots=True)
class PmuRecord:
    """One PMU counter sample record requiring device/stream/kernel/timestamp coherence beyond globalTaskId."""

    global_task_id: str | None = None
    device_id: int | None = None
    stream_id: int | None = None
    kernel_name: str | None = None
    start_ns: int | None = None
    end_ns: int | None = None
    order: int | None = None


@dataclass(frozen=True, slots=True)
class DispatchWindowRecord:
    """One executed device dispatch window used to verify PMU sample correlation coherence."""

    device_id: int
    stream_id: int
    kernel_name: str
    start_ns: int
    end_ns: int
    global_task_id: str | None = None
    order: int | None = None

    def __post_init__(self) -> None:
        if type(self.device_id) is not int or self.device_id < 0:
            raise ValueError("device_id must be a non-negative integer")
        if type(self.stream_id) is not int or self.stream_id < 0:
            raise ValueError("stream_id must be a non-negative integer")
        _require_nonempty(self.kernel_name, "kernel_name")
        if type(self.start_ns) is not int or type(self.end_ns) is not int or self.start_ns < 0 or self.end_ns <= self.start_ns:
            raise ValueError("dispatch window requires 0 <= start_ns < end_ns")


@dataclass(frozen=True, slots=True)
class PmuCoherenceReport:
    """Result of strict record-level PMU <-> dispatch coherence verification."""

    ok: bool
    matched_count: int
    rejected_count: int
    global_task_id_only_rejected: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class NpuRepProvenance:
    """Anti-stale sidecar provenance binding a ``.npu-rep`` artifact to its exact run, SKU, and binary."""

    schema: str
    tool_version: str
    run_id: str | None = None
    sku: str | None = None
    product: str | None = None
    artifact_sha256: str | None = None
    binary_sha256: str | None = None
    binary_path: str | None = None
    report_sha256: str | None = None
    command: tuple[str, ...] = ()
    collected_at_ns: int | None = None

    def __post_init__(self) -> None:
        if self.schema != NPU_COMPUTE_PROVENANCE_SCHEMA:
            raise ValueError(f"unsupported provenance schema: {self.schema!r}")
        _require_nonempty(self.tool_version, "tool_version")
        if self.collected_at_ns is not None and (type(self.collected_at_ns) is not int or self.collected_at_ns < 0):
            raise ValueError("collected_at_ns must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class BiuPipeEntry:
    """Per-pipe metrics from BIU DB analysis with strict separation of full vs subset occupancy."""

    pipe: str
    event_count: int
    total_ticks: int
    union_ticks: int | None
    observed_lanes: tuple[str, ...]
    expected_lane_count: int | None
    occupancy: MetricValue
    observed_subset_occupancy: MetricValue | None
    core_types: tuple[str, ...]
    groups: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class BiuAnalysisResult:
    """Structured BIU hardware pipe report."""

    db_path: str
    mode: Literal["strict_aligned", "db_summary"]
    verdict: OpPipeVerdict
    status: str
    error: str
    tool_version: str
    table_name: str
    columns: tuple[str, ...]
    total_events: int
    window_duration: MetricValue
    expected_lanes: tuple[str, ...]
    observed_lanes: tuple[str, ...]
    missing_expected_lanes: tuple[str, ...]
    clipped_events: int
    dominant_pipe: str | None
    pipes: tuple[BiuPipeEntry, ...]
    hints: tuple[OpPipeHint, ...]
    limitations: tuple[str, ...]
    pmu_correlation: PmuCorrelationAssessment | None = None


@dataclass(frozen=True, slots=True)
class NpuRepSubResult:
    """One isolated sub-result inside an unpacked ``.npu-rep`` directory (never concatenated)."""

    sub_result_id: str
    device_id: str | None
    kernel_name: str | None
    call_index: int | None
    block_id: str | None
    sub_block_id: str | None
    core_type: str | None
    sections: tuple[str, ...]
    pipe_trace_events: int
    pipe_trace_unit: str | None
    metrics: tuple[MetricValue, ...]


@dataclass(frozen=True, slots=True)
class NpuRepAnalysisResult:
    """Structured ``.npu-rep`` analysis report."""

    input_path: str
    unpacked_dir: str | None
    verdict: OpPipeVerdict
    status: str
    error: str
    tool_version: str
    hardware_info: tuple[tuple[str, str], ...]
    sub_results: tuple[NpuRepSubResult, ...]
    limitations: tuple[str, ...]
    product: str | None = None
    detected_sku: str | None = None
    report_sha256: str | None = None
    provenance: NpuRepProvenance | None = None
    provenance_verified: bool | None = None


@dataclass(frozen=True, slots=True)
class CycleTimer24BRecord:
    """One decoded 24-byte ``cycle_timer.hpp`` record (``<QQHHI``)."""

    start_tick: int
    end_tick: int
    phase_id: int
    kind: CycleTimer24BKind
    lane_id: int


@dataclass(frozen=True, slots=True)
class CycleTimer24BMeta:
    """Versioned sidecar metadata (``mindie-cycle-timer-meta/1``) for 24B cycle-timer buffers."""

    schema: str
    cycle_hz: int
    rank: int
    launch_id: int
    records_per_lane: int
    expected_lanes: tuple[int, ...]
    valid_counts_by_lane: tuple[tuple[int, int], ...] = ()
    dropped_counts_by_lane: tuple[tuple[int, int], ...] = ()
    phase_names: tuple[tuple[int, str], ...] = ()


@dataclass(frozen=True, slots=True)
class CyclePhaseMetric:
    """Per-phase cycle breakdown preserving WORK, WAIT, and ASYNC distinctly."""

    phase_id: int
    phase_name: str
    record_count: int
    work_ticks: MetricValue
    wait_ticks: MetricValue
    async_ticks: MetricValue
    wait_share: MetricValue


@dataclass(frozen=True, slots=True)
class CycleAnalysisResult:
    """Unified CycleRing analysis explicitly tagging 24B timer vs 32B MCR1 format."""

    input_path: str
    format_kind: Literal["timer_24b", "mcr1_32b"]
    verdict: OpPipeVerdict
    status: str
    error: str
    tool_version: str
    sampling_scope: str
    completeness: MetricCompleteness
    truncation_verifiable: bool
    overflow_detected: bool
    rank: int | None
    launch_id: int | None
    cycle_hz: int | None
    record_count: int
    observed_lanes: tuple[int, ...]
    expected_lanes: tuple[int, ...]
    missing_expected_lanes: tuple[int, ...]
    phases: tuple[CyclePhaseMetric, ...]
    aic_aiv_work_overlap_ticks: MetricValue
    overall_wait_share: MetricValue
    hints: tuple[OpPipeHint, ...]
    limitations: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class AblationPipeDelta:
    """Signed single-pipe ablation result: ``delta_drop_us = T_full - T_drop`` (NEVER clamped)."""

    pipe: str
    ablated_latency: MetricValue
    delta_drop: MetricValue
    signed_delta_share: MetricValue
    slower_when_ablated: bool
    hidden_by_overlap: bool | None
    raw_samples_us: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class PipeAblationAnalysisResult:
    """5-PIPE ablation decomposition keeping signed deltas and forbidding additive overlap ratios."""

    input_path: str
    verdict: OpPipeVerdict
    status: str
    error: str
    tool_version: str
    baseline_latency: MetricValue
    baseline_samples_us: tuple[float, ...]
    dominant_pipe: str | None
    measured_pipes: tuple[str, ...]
    declared_ablatable_pipes: tuple[str, ...]
    pipes: tuple[AblationPipeDelta, ...]
    non_ablatable_pipes: tuple[MetricValue, ...]
    unobserved_pipes: tuple[MetricValue, ...]
    sum_signed_delta_us: MetricValue
    residual_unexplained_us: MetricValue
    overlap_derivable_from_ablation: Literal[False]
    hints: tuple[OpPipeHint, ...]
    limitations: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class NpuComputeCollectionResult:
    """Result of active ``--collect npu-compute`` execution (strictly isolated from read-only mode)."""

    verdict: OpPipeVerdict
    status: str
    error: str
    tool_version: str
    command: tuple[str, ...]
    metric_set: str | None
    sections: tuple[str, ...]
    exit_code: int | None
    report_path: str | None
    output_dir: str | None
    lease_id: str | None
    unpacked_analysis: NpuRepAnalysisResult | None
    limitations: tuple[str, ...]
    run_id: str | None = None
    sku: str | None = None
    product: str | None = None
    binary_sha256: str | None = None
    artifact_sha256: str | None = None
    report_sha256: str | None = None
    provenance_path: str | None = None
