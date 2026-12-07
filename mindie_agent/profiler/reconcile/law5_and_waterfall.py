# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Law 5 grades and a conserved latency waterfall for matched silicon evidence."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from fractions import Fraction
from math import fsum, isfinite

from mindie_agent.contracts.ir.types import AccuracyTier
from mindie_agent.contracts.reconciliation import (
    ACCURACY_TIER_THRESHOLDS as ACCURACY_TIER_THRESHOLDS,
)
from mindie_agent.contracts.reconciliation import (
    LAW5_BUCKETS,
    MIN_KENDALL_TAU_B,
    P90,
    AccuracyGateSummary,
    CounterfactualDeltaVerdict,
    ExpectedKernelSpec,
    ExpectedStepSummary,
    FiveBucketShareParity,
    Law5BenchmarkVerdict,
    Law5Bucket,
    Law5TolerancePolicy,
    Law5VerdictStatus,
    Layer1OpDiff,
    ObservedKernelRecord,
    ObservedStepAccounting,
    ReconciliationScope,
    ReconciliationWaterfall,
    TopologyRankVerdict,
    effective_ape_pct,
    grade_law5_summary,
    kendall_tau_b,
    percentile,
    within_law5_limit,
)

P95 = 0.95
P99 = 0.99
MAX_WATERFALL_RESIDUAL_NS = 100
HOST_BUBBLE_FLOOR_NS = 200_000
HOST_BUBBLE_PCT = 3
CANCELLATION_NET_PCT = 15
CANCELLATION_GROSS_PCT = 25

_PERCENT_SCALE = 100
_NS_PER_US = 1_000


def exposed_buckets(summary: ExpectedStepSummary) -> dict[str, float]:
    return {
        "cube": summary.exposed_cube_us, "vector": summary.exposed_vector_us, "hbm": summary.exposed_hbm_us,
        "comm": summary.exposed_comm_us, "aicpu": summary.exposed_aicpu_us, "host": summary.exposed_host_bubble_us,
    }


def _nonnegative(value: float) -> bool:
    return type(value) in (int, float) and isfinite(value) and value >= 0


def grade_accuracy(
    tier: AccuracyTier, timings_us: Iterable[tuple[float, float]], *,
    ranking: Sequence[tuple[float, float]] = (),
) -> AccuracyGateSummary:
    """Apply MAPE and raw pointwise limits (INV-POINTWISE-GATE)."""
    errors = []
    unmeasurable = False
    pointwise_breach = False
    limit = ACCURACY_TIER_THRESHOLDS[tier]
    for predicted, observed in timings_us:
        if not _nonnegative(predicted) or not _nonnegative(observed):
            raise ValueError("law5_duration_invalid")
        if observed == 0:
            if predicted == 0:
                errors.append(0.0)
            else:
                unmeasurable = True
            continue
        error = abs((predicted - observed) / observed) * _PERCENT_SCALE
        if isfinite(error):
            errors.append(error)
            if abs(Fraction(predicted) - Fraction(observed)) * _PERCENT_SCALE > Fraction(observed) * limit:
                pointwise_breach = True
        else:
            unmeasurable = True
    mape = fsum(errors) / len(errors) if errors and not unmeasurable else None
    summary = grade_law5_summary(tier, mape, ranking=ranking, require_ranking=bool(ranking))
    if summary.passed and pointwise_breach:
        return replace(summary, passed=False)
    return summary


def grade_exposed_buckets(
    summary: ExpectedStepSummary, observed_us: Mapping[str, float], tier: AccuracyTier,
    *, ranking: Sequence[tuple[float, float]] = (),
) -> tuple[tuple[str, AccuracyGateSummary], ...]:
    predicted_us = exposed_buckets(summary)
    if observed_us.keys() != predicted_us.keys():
        raise ValueError("law5_exposed_buckets_incomplete")
    return tuple((name, grade_accuracy(tier, ((value, observed_us[name]),), ranking=ranking))
                 for name, value in predicted_us.items())


def grade_five_bucket_shares(
    predicted_us: Mapping[Law5Bucket, float],
    observed_us: Mapping[Law5Bucket, float],
    *,
    max_error_pp: float,
) -> FiveBucketShareParity:
    """Compare each share of exposed time on a matched boundary in percentage points."""
    if not _nonnegative(max_error_pp) or max_error_pp > _PERCENT_SCALE:
        raise ValueError("law5_invalid_share_tolerance_pp")
    shares: list[tuple[tuple[Law5Bucket, float], ...]] = []
    complete = True
    for exposures in (predicted_us, observed_us):
        if set(exposures) - set(LAW5_BUCKETS) or any(not _nonnegative(value) for value in exposures.values()):
            raise ValueError("law5_invalid_bucket_exposure")
        total = fsum(exposures.values())
        complete &= len(exposures) == len(LAW5_BUCKETS) and total > 0
        shares.append(tuple((bucket, exposures.get(bucket, 0.0) / total * _PERCENT_SCALE if total else 0.0)
                            for bucket in LAW5_BUCKETS))
    predicted, observed = shares
    status: Law5VerdictStatus = "insufficient_evidence"
    if complete:
        status = "pass" if all(within_law5_limit(abs(a[1] - b[1]), max_error_pp)
                               for a, b in zip(predicted, observed, strict=True)) else "fail"
    return FiveBucketShareParity(predicted, observed, status)


def grade_counterfactual_delta(
    comparison_id: str,
    predicted_us: tuple[float, float] | None,
    observed_us: tuple[float, float] | None,
    *,
    atol_us: float,
    rtol_pct: float = 0.0,
) -> CounterfactualDeltaVerdict:
    """Grade signed variant-minus-baseline deltas from two matched arms."""
    if not comparison_id.strip() or not _nonnegative(atol_us) or not _nonnegative(rtol_pct):
        raise ValueError("law5_invalid_counterfactual_policy")
    for pair in (predicted_us, observed_us):
        if pair is not None and (len(pair) != 2 or any(not _nonnegative(value) or value == 0 for value in pair)):
            raise ValueError("law5_invalid_counterfactual_arm")
    predicted = predicted_us[1] - predicted_us[0] if predicted_us is not None else 0.0
    observed = observed_us[1] - observed_us[0] if observed_us is not None else 0.0
    status: Law5VerdictStatus = "insufficient_evidence"
    if predicted_us is not None and observed_us is not None:
        if within_law5_limit(abs(observed), atol_us):
            passed = within_law5_limit(abs(predicted), atol_us) and within_law5_limit(abs(predicted - observed), atol_us)
        else:
            same_direction = abs(predicted) > atol_us and (predicted > 0) == (observed > 0)
            passed = same_direction and within_law5_limit(
                abs(predicted - observed), max(atol_us, abs(observed) * rtol_pct / _PERCENT_SCALE),
            )
        status = "pass" if passed else "fail"
    return CounterfactualDeltaVerdict(comparison_id, predicted, observed, status)


def _topology_order(timings: Mapping[str, float], tie_atol_us: float) -> tuple[tuple[str, ...], ...]:
    groups: list[list[str]] = []
    fastest = 0.0
    if any(not label.strip() or not _nonnegative(value) or value == 0 for label, value in timings.items()):
        raise ValueError("law5_invalid_topology_timing")
    for value, label in sorted((value, label) for label, value in timings.items()):
        if not groups or not within_law5_limit(value - fastest, tie_atol_us):
            groups.append([])
            fastest = value
        groups[-1].append(label)
    return tuple(tuple(sorted(group)) for group in groups)


def grade_topology_ranks(
    predicted_us: Mapping[str, float], observed_us: Mapping[str, float], *, tie_atol_us: float = 0.0,
) -> TopologyRankVerdict:
    """Compare fastest-first order with explicit tie groups on both sides."""
    if not _nonnegative(tie_atol_us):
        raise ValueError("law5_invalid_topology_tie_tolerance")
    predicted = _topology_order(predicted_us, tie_atol_us)
    observed = _topology_order(observed_us, tie_atol_us)
    status: Law5VerdictStatus = "insufficient_evidence"
    if len(observed_us) > 1 and predicted_us.keys() == observed_us.keys():
        pred_ranks = {name: rank for rank, group in enumerate(predicted) for name in group}
        obs_ranks = {name: rank for rank, group in enumerate(observed) for name in group}
        tau = kendall_tau_b([pred_ranks[name] for name in observed_us], [obs_ranks[name] for name in observed_us])
        status = "insufficient_evidence" if tau is None else ("pass" if tau >= MIN_KENDALL_TAU_B else "fail")
        return TopologyRankVerdict(predicted, observed, status, tau)
    return TopologyRankVerdict(predicted, observed, status)


def grade_benchmark(
    benchmark_id: str,
    scope: ReconciliationScope,
    policy: Law5TolerancePolicy,
    timings_us: Iterable[tuple[float, float]],
    *,
    share_parity: FiveBucketShareParity | None = None,
    counterfactual_deltas: tuple[CounterfactualDeltaVerdict, ...] = (),
    topology_rank: TopologyRankVerdict | None = None,
) -> Law5BenchmarkVerdict:
    """Grade matched ``(predicted, observed)`` durations and any requested parity checks."""
    effective = [effective_ape_pct(predicted, observed, policy)[1] for predicted, observed in timings_us]
    median_pct = percentile(effective, 0.5)
    p90_pct = percentile(effective, P90)
    statuses = [item.status for item in (share_parity, *counterfactual_deltas, topology_rank) if item is not None]
    if median_pct is None or p90_pct is None:
        statuses.append("insufficient_evidence")
    elif not (within_law5_limit(median_pct, policy.median_ape_pct) and within_law5_limit(p90_pct, policy.p90_ape_pct)):
        statuses.append("fail")
    status: Law5VerdictStatus = "pass"
    if "fail" in statuses:
        status = "fail"
    elif "insufficient_evidence" in statuses:
        status = "insufficient_evidence"
    return Law5BenchmarkVerdict(
        benchmark_id, scope, policy, len(effective), median_pct, p90_pct, status,
        share_parity, counterfactual_deltas, topology_rank,
        mape_pct=fsum(effective) / len(effective) if effective else None,
    )


def _ns(us: float) -> int:
    return round(us * _NS_PER_US)


def _overlap_ns(intervals: list[tuple[int, int]]) -> int:
    overlap = 0
    union_end = None
    for left, right in sorted(intervals):
        if union_end is not None:
            overlap += max(0, min(right, union_end) - left)
        union_end = right if union_end is None else max(right, union_end)
    return overlap


def _delta_group(row: Layer1OpDiff) -> str:
    """Assign unmatched rows before service class (INV-CAUSAL-DVFS-WATERFALL)."""
    if row.match_status == "missing_in_silicon":
        return "missing"
    if row.match_status == "extra_in_silicon":
        return "extra"
    if (row.pred_core_type in {"HCCL", "AICPU"} or row.obs_core_type in {"HCCL", "AICPU"}
            or row.family in {"collective", "moe_transport", "hccl_aicpu_schedule"} or row.communication):
        return "communication"
    return "lowering" if row.fuzzy_match else "physics"


def _integer_conservation(summary: ExpectedStepSummary) -> int:
    if not summary.step_span_ns:
        return summary.step_conservation_err_ns
    exposed_ns = sum(map(_ns, exposed_buckets(summary).values()))
    return summary.step_span_ns - summary.idle_or_wait_ns - exposed_ns


def build_waterfall(
    nominal_summary: ExpectedStepSummary, observed_clock_summary: ExpectedStepSummary, accounting: ObservedStepAccounting,
    predicted: tuple[ExpectedKernelSpec, ...], observed: tuple[ObservedKernelRecord, ...], ops: tuple[Layer1OpDiff, ...],
) -> ReconciliationWaterfall:
    """Attribute the total latency delta and independently check both conservation laws."""
    nominal_ns = nominal_summary.step_span_ns or _ns(nominal_summary.step_span_us)
    replay_ns = observed_clock_summary.step_span_ns or _ns(observed_clock_summary.step_span_us)
    measured_ns = _ns(accounting.wall_span_us)
    pred_spans = [row.interval_ns for row in predicted if row.core_type != "LAUNCH"]
    obs_spans = [row.interval_ns for row in observed if row.core_type != "LAUNCH"]
    pred_overlap = _overlap_ns(pred_spans)
    obs_overlap = _overlap_ns(obs_spans)
    pred_busy_ns = sum(right - left for left, right in pred_spans) - pred_overlap
    pred_uncovered_ns = replay_ns - pred_busy_ns
    sums = dict.fromkeys(("lowering", "extra", "missing", "communication", "physics"), 0)
    for op in ops:
        obs_ns = 0 if (op.obs_core_type == "LAUNCH" or op.obs_duration_ns is None) else op.obs_duration_ns
        pred_ns = 0 if (op.pred_core_type == "LAUNCH" or op.pred_duration_ns is None) else op.pred_duration_ns
        sums[_delta_group(op)] += obs_ns - pred_ns
    delta2 = _ns(accounting.uncovered_us) - pred_uncovered_ns
    net_ns = measured_ns - nominal_ns
    deltas = (replay_ns - nominal_ns, delta2, sums["lowering"], sums["extra"], sums["missing"],
              sums["communication"], sums["physics"], pred_overlap - obs_overlap)
    residual = net_ns - sum(deltas)
    integer_error = _integer_conservation(observed_clock_summary)
    flags = []
    if abs(residual) > MAX_WATERFALL_RESIDUAL_NS:
        flags.append("WATERFALL_CONSERVATION_BREACH")
    if integer_error != 0 or _integer_conservation(nominal_summary) != 0:
        flags.append("INTEGER_CONSERVATION_BREACH")
    if delta2 > HOST_BUBBLE_FLOOR_NS and delta2 * _PERCENT_SCALE > measured_ns * HOST_BUBBLE_PCT:
        flags.append("HOST_BUBBLE_BREACH")
    if (measured_ns > 0 and abs(net_ns) * _PERCENT_SCALE < measured_ns * CANCELLATION_NET_PCT
            and sum(map(abs, deltas)) * _PERCENT_SCALE > measured_ns * CANCELLATION_GROSS_PCT):
        flags.append("ERROR_CANCELLATION_DETECTED")
    return ReconciliationWaterfall(*deltas, residual, integer_error, tuple(flags))
