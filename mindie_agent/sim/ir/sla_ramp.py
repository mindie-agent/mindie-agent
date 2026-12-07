# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed SLA ramp evidence and certification for a finite concurrency domain."""
from __future__ import annotations

from bisect import bisect_left
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from math import isfinite
from time import monotonic
from typing import Literal, Protocol

from mindie_agent.contracts.ir.types import Phase

from .bindings import CanonicalValueEncoder
from .total_values import (
    EMPTY_SLOT,
    JsonObject,
    LookupResult,
    Metric,
    ScalarMetric,
    Slot,
    scalar_present,
)


def sla_ramp_probe_budget(upper: int) -> int:
    """Budget both the doubling phase and the final bisection."""
    return 2 * (max(1, upper) - 1).bit_length() + 2

SlaVerdict = Literal["PASS", "FAIL", "UNRESOLVED", "UNCONSTRAINED"]
TailStatus = Literal["certified", "unresolved_tail", "not_applicable"]
SlaMetric = Literal["tpot_ms", "ttft_ms", "step_latency_ms"]


@dataclass(frozen=True, slots=True)
class SolveCandidateReceipt:
    candidate_id: str
    disposition: Literal["exact_pass", "exact_fail", "static_rejection", "capability_gap", "unresolved"]
    limiting_constraint: str = ""

    def wire_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "candidate_id": encode(self.candidate_id),
            "disposition": encode(self.disposition),
            "limiting_constraint": encode(self.limiting_constraint),
        }


@dataclass(frozen=True, slots=True)
class SolveCoverageReceipt:
    status: Literal["complete", "budget_exhausted", "deadline_exceeded", "rss_capped"]
    realized_evals: int
    max_exact_replays: int
    wall_ms: float
    deadline_ms: float
    peak_rss_bytes: int
    max_rss_bytes: int
    covered_frontier_count: int
    unresolved_candidates: int
    unresolved_ranges: tuple[tuple[int, int], ...] = ()
    candidates_pruned_static: int = 0
    beam_pruned_frontier: int = 0
    proof_excluded_domains: tuple[str, ...] = ()
    completed_candidates: int = 0
    candidate_results: tuple[SolveCandidateReceipt, ...] = ()

    def wire_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "status": encode(self.status),
            "realized_evals": encode(self.realized_evals),
            "max_exact_replays": encode(self.max_exact_replays),
            "wall_ms": encode(self.wall_ms),
            "deadline_ms": encode(self.deadline_ms),
            "peak_rss_bytes": encode(self.peak_rss_bytes),
            "max_rss_bytes": encode(self.max_rss_bytes),
            "covered_frontier_count": encode(self.covered_frontier_count),
            "unresolved_candidates": encode(self.unresolved_candidates),
            "unresolved_ranges": encode(self.unresolved_ranges),
            "candidates_pruned_static": encode(self.candidates_pruned_static),
            "beam_pruned_frontier": encode(self.beam_pruned_frontier),
            "proof_excluded_domains": encode(self.proof_excluded_domains),
            "completed_candidates": encode(self.completed_candidates),
            "candidate_results": encode(self.candidate_results),
        }


class SolveBudgetController(Protocol):
    def can_spend_eval(self) -> bool: ...
    def record_eval(self, *, elapsed_ms: float, aggregate_rss_bytes: int) -> None: ...
    def finalize(
        self,
        *,
        covered_frontier_count: int,
        unresolved_candidates: int,
        unresolved_ranges: tuple[tuple[int, int], ...] = (),
        candidates_pruned_static: int = 0,
        beam_pruned_frontier: int = 0,
        proof_excluded_domains: tuple[str, ...] = (),
    ) -> SolveCoverageReceipt: ...


@dataclass(frozen=True, slots=True)
class SlaDimensionResult:
    """Certification witness for one objective with its proof domain."""

    objective: Literal["b_sla_max", "b_goodput_opt", "b_prefix_max", "b_vram_max"]
    incumbent_b: int
    certified_exhaustive: bool
    proof_domain: str = ""
    unresolved_intervals: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True, slots=True)
class SlaOpExposure:
    op_key: str
    exposed_us: float

@dataclass(frozen=True, slots=True)
class _SlaRampPointFields:
    batch_per_dp: int
    step_ns: int
    tpot_mean_ctx_ms: ScalarMetric
    tpot_tail_ctx_ms: ScalarMetric
    goodput_tps_per_allocated_die: float
    hbm_used_bytes: int
    sla_pass: bool
    hbm_pass: bool
    dominant_bound: str
    op_exposures: tuple[SlaOpExposure, ...] = ()


@dataclass(frozen=True, slots=True, init=False)
class SlaRampPoint(_SlaRampPointFields):
    def __init__(
        self,
        batch_per_dp: int,
        step_ns: int,
        tpot_mean_ctx_ms: ScalarMetric,
        tpot_tail_ctx_ms: ScalarMetric,
        goodput_tps_per_allocated_die: float,
        hbm_used_bytes: int,
        sla_pass: bool,
        hbm_pass: bool,
        dominant_bound: str,
        per_op_exposed_us: Iterable[SlaOpExposure | tuple[str, float]] | None = None,
        *, op_exposures: tuple[SlaOpExposure, ...] = (),
    ) -> None:
        _SlaRampPointFields.__init__(
            self,
            batch_per_dp=batch_per_dp,
            step_ns=step_ns,
            tpot_mean_ctx_ms=tpot_mean_ctx_ms,
            tpot_tail_ctx_ms=tpot_tail_ctx_ms,
            goodput_tps_per_allocated_die=goodput_tps_per_allocated_die,
            hbm_used_bytes=hbm_used_bytes,
            sla_pass=sla_pass,
            hbm_pass=hbm_pass,
            dominant_bound=dominant_bound,
            op_exposures=tuple(row if isinstance(row, SlaOpExposure) else SlaOpExposure(*row)
                                       for row in per_op_exposed_us) if per_op_exposed_us is not None else op_exposures,
        )

    @property
    def per_op_exposed_us(self) -> tuple[tuple[str, float], ...]:
        return tuple((row.op_key, row.exposed_us) for row in self.op_exposures)


@dataclass(frozen=True, slots=True)
class SlaProofDomain:
    objective: str
    proof_domain: str

@dataclass(frozen=True, slots=True)
class _SlaRampSeriesFields:
    phase: Phase
    sla_metric: SlaMetric
    sla_target_ms: float
    points: tuple[SlaRampPoint, ...]
    b_prefix_max: int
    b_sla_max: int
    b_vram_max: int
    b_goodput_opt: int
    certified_exhaustive: bool
    unresolved_intervals: tuple[tuple[int, int], ...] = ()
    proof_domain_entries: tuple[SlaProofDomain, ...] = ()
    dimension_results: tuple[SlaDimensionResult, ...] = ()
    unavailable_for_phase: str = ""


@dataclass(frozen=True, slots=True, init=False)
class SlaRampSeries(_SlaRampSeriesFields):
    def __init__(
        self,
        phase: Phase,
        sla_metric: SlaMetric,
        sla_target_ms: float,
        points: tuple[SlaRampPoint, ...],
        b_prefix_max: int,
        b_sla_max: int,
        b_vram_max: int,
        b_goodput_opt: int,
        certified_exhaustive: bool,
        unresolved_intervals: tuple[tuple[int, int], ...] = (),
        proof_domains: Iterable[SlaProofDomain | tuple[str, str]] | None = None,
        dimension_results: tuple[SlaDimensionResult, ...] = (),
        unavailable_for_phase: str = '',
        *, proof_domain_entries: tuple[SlaProofDomain, ...] = (),
    ) -> None:
        _SlaRampSeriesFields.__init__(
            self,
            phase=phase,
            sla_metric=sla_metric,
            sla_target_ms=sla_target_ms,
            points=points,
            b_prefix_max=b_prefix_max,
            b_sla_max=b_sla_max,
            b_vram_max=b_vram_max,
            b_goodput_opt=b_goodput_opt,
            certified_exhaustive=certified_exhaustive,
            unresolved_intervals=unresolved_intervals,
            proof_domain_entries=tuple(row if isinstance(row, SlaProofDomain) else SlaProofDomain(*row)
                                           for row in proof_domains) if proof_domains is not None else proof_domain_entries,
            dimension_results=dimension_results,
            unavailable_for_phase=unavailable_for_phase,
        )

    @property
    def proof_domains(self) -> tuple[tuple[str, str], ...]:
        return tuple((row.objective, row.proof_domain) for row in self.proof_domain_entries)


_Interval = tuple[int, int]


@dataclass(frozen=True, slots=True)
class SlaRampObservation:
    """Evidence at one batch for a fixed deployment and workload.

    PASS requires certified latency evidence. The score is offered-capped passing
    output tokens per second per allocated die. Missing evidence is represented by the metric status.
    """

    sla_verdict: SlaVerdict
    hbm_fits: Metric[bool]
    goodput_tps_per_allocated_die: ScalarMetric = field(default_factory=Metric.unobserved)

    def __post_init__(self) -> None:
        score = self.goodput_tps_per_allocated_die
        if score.status == "present" and (not isfinite(score.value) or score.value < 0):
            raise ValueError("sla_ramp_invalid_goodput")

    @property
    def feasible(self) -> bool | Literal["unresolved"]:
        if self.sla_verdict == "FAIL" or self.hbm_fits.samples == (False,):
            return False
        if self.sla_verdict == "PASS" and self.hbm_fits.samples == (True,):
            return True
        return "unresolved"


@dataclass(frozen=True, slots=True)
class SlaIntervalBounds:
    """Sound bounds covering every integer in one inclusive interval."""

    sla_lower_bound_ms: ScalarMetric = field(default_factory=Metric.unobserved)
    all_oom: bool = False
    goodput_upper_bound_tps_per_allocated_die: ScalarMetric = field(default_factory=Metric.unobserved)

    def __post_init__(self) -> None:
        for value in (self.sla_lower_bound_ms, self.goodput_upper_bound_tps_per_allocated_die):
            if value.status == "present" and not value.value >= 0:
                raise ValueError("sla_ramp_invalid_interval_bound")


@dataclass(frozen=True, slots=True)
class SlaCertificationReceipt:
    b_prefix_max: int
    b_sla_max: int
    b_vram_max: int
    b_goodput_opt: int
    b_sla_certified_global: bool
    sla_verdict: SlaVerdict
    tail_status: TailStatus
    unresolved_intervals: tuple[_Interval, ...]
    dimension_results: tuple[SlaDimensionResult, ...]
    evaluated_batches: tuple[int, ...]
    goodput_tps_per_allocated_die: ScalarMetric = field(default_factory=Metric.unobserved)


def _merge_intervals(intervals: Iterable[_Interval]) -> tuple[_Interval, ...]:
    merged: list[_Interval] = []
    for lo, hi in sorted(intervals):
        if merged and lo <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return tuple(merged)


def _gallop_boundary(
    upper: int, probe: Callable[[int], bool | Literal["unresolved"]], *,
    bracket_hint: Slot[Callable[[int, int], LookupResult[int]]] = EMPTY_SLOT,
    probe_ceiling: bool = False,
) -> tuple[int, int]:
    """Return a passing lower bracket and a failing (or out-of-domain) upper bracket."""
    lo, hi = 0, upper + 1
    batch = 1
    while batch <= upper:
        verdict = probe(batch)
        if verdict == "unresolved":
            return lo, hi
        if not verdict:
            hi = batch
            break
        lo = batch
        if batch == upper:
            return lo, hi
        batch = upper if probe_ceiling else min(upper, batch * 2)
    # A span-derived hint can tighten either side. Cap these probes at
    # the depth of the bisection that follows.
    for _ in range((max(1, upper) - 1).bit_length()):
        if not bracket_hint.present or lo + 1 >= hi:
            break
        hint = bracket_hint.value(lo, hi)
        if not hint.found:
            break
        verdict = probe(hint.value)
        if verdict == "unresolved":
            return lo, hi
        if verdict:
            lo = hint.value
        else:
            hi = hint.value
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        verdict = probe(mid)
        if verdict == "unresolved":
            break
        if verdict:
            lo = mid
        else:
            hi = mid
    return lo, hi


def certify_monotone_sla_ramp(
    upper: int, evaluate: Callable[[int], SlaRampObservation], *,
    evaluate_capacity: Callable[[int], bool], capacity_upper: Slot[int] = EMPTY_SLOT,
    bracket_hint: Slot[Callable[[int, int], LookupResult[int]]] = EMPTY_SLOT,
    deadline_monotonic: Slot[float] = EMPTY_SLOT,
) -> SlaCertificationReceipt:
    """Solve a monotone SLA boundary with independent capacity probes."""
    observations: dict[int, SlaRampObservation] = {}

    def probe_capacity(batch: int) -> bool | Literal["unresolved"]:
        if deadline_monotonic.present and monotonic() >= deadline_monotonic.value:
            return "unresolved"
        return evaluate_capacity(batch)

    cap = min(upper, capacity_upper.value_or(upper))
    # An analytical capacity upper bound is usually already exact.
    capacity_b, cap_fail = (cap, cap + 1) if cap and probe_capacity(cap) is True else _gallop_boundary(cap, probe_capacity)

    def probe(batch: int) -> bool | Literal["unresolved"]:
        if deadline_monotonic.present and monotonic() >= deadline_monotonic.value:
            return "unresolved"
        point = evaluate(batch)
        observations[batch] = point
        return point.feasible

    sla_b, sla_fail = _gallop_boundary(
        capacity_b, probe, bracket_hint=bracket_hint, probe_ceiling=bracket_hint.present,
    )
    capacity_open = ((capacity_b + 1, cap_fail - 1),) if capacity_b + 1 < cap_fail else ()
    sla_ranges = ((sla_b + 1, sla_fail - 1),) if sla_b + 1 < sla_fail else ()
    sla_open = _merge_intervals((*sla_ranges, *capacity_open))
    score, goodput_b = max(
        ((point.goodput_tps_per_allocated_die.value, b) for b, point in observations.items()
         if point.feasible is True and point.goodput_tps_per_allocated_die.status == "present"),
        default=(-1.0, sla_b),
    )
    domain = f"monotone:1..{upper}"
    goodput_open = ((1, sla_b),) if sla_b > 1 else ()
    results = (
        SlaDimensionResult("b_prefix_max", sla_b, not sla_open, domain, sla_open),
        SlaDimensionResult("b_sla_max", sla_b, not sla_open, domain, sla_open),
        SlaDimensionResult("b_goodput_opt", goodput_b, not goodput_open and not sla_open,
                           domain, _merge_intervals((*goodput_open, *sla_open))),
        SlaDimensionResult("b_vram_max", capacity_b, not capacity_open, domain, capacity_open),
    )
    verdict: SlaVerdict = "UNRESOLVED" if sla_open else "PASS" if sla_b else "FAIL"
    return SlaCertificationReceipt(
        sla_b, sla_b, capacity_b, goodput_b, not sla_open, verdict,
        "unresolved_tail" if sla_open else "certified", sla_open, results, tuple(observations),
        scalar_present(score) if score >= 0 else Metric.unobserved(),
    )


def certify_non_monotone_sla_ramp(
    max_batch_per_dp: int,
    evaluate: Callable[[int], SlaRampObservation],
    *,
    sla_target_ms: float,
    interval_bounds: Slot[Callable[[int, int], SlaIntervalBounds]] = EMPTY_SLOT,
    max_evaluations: Slot[int] = EMPTY_SLOT,
    initial_batch_per_dp: Slot[int] = EMPTY_SLOT,
    evaluate_capacity: Slot[Callable[[int], bool]] = EMPTY_SLOT,
    capacity_upper: Slot[int] = EMPTY_SLOT,
    deadline_monotonic: Slot[float] = EMPTY_SLOT,
) -> SlaCertificationReceipt:
    """Certify the prefix, maximum SLA batch, HBM maximum, and goodput optimum.

    SLA and goodput have first claim on the evaluation budget. Capacity can
    reuse point evidence or use an optional capacity-specific evaluation.
    Both passes share bounds and observations.
    Missing point evidence and unvisited batches are returned as inclusive ranges
    for every objective they can still affect. For the prefix, the range identifies
    the first unverified batch. A goodput tie favors higher batch.
    """
    if type(max_batch_per_dp) is not int or max_batch_per_dp < 0:
        raise ValueError("sla_ramp_invalid_max_batch")
    if not isfinite(sla_target_ms) or sla_target_ms <= 0:
        raise ValueError("sla_ramp_invalid_target")
    if max_evaluations.present and (type(max_evaluations.value) is not int or max_evaluations.value < 0):
        raise ValueError("sla_ramp_invalid_evaluation_budget")

    observations: dict[int, SlaRampObservation] = {}
    bounds_cache: dict[_Interval, SlaIntervalBounds] = {}
    feasible_b = vram_b = goodput_b = prefix_b = 0
    best_goodput = -1.0
    evaluations = 0
    capacity_evaluations = 0

    def can_probe(*, capacity_only: bool = False) -> bool:
        used = capacity_evaluations if capacity_only and evaluate_capacity.present else evaluations
        return (
            (not deadline_monotonic.present or monotonic() < deadline_monotonic.value)
            and (not max_evaluations.present or used < max_evaluations.value)
        )

    def probe(b: int, *, capacity_only: bool = False) -> LookupResult[SlaRampObservation]:
        nonlocal feasible_b, vram_b, goodput_b, best_goodput, evaluations, capacity_evaluations
        point = observations.get(b)
        capacity_probe = capacity_only and evaluate_capacity.present
        if point is not None and (not capacity_probe or point.hbm_fits.status == "present"):
            return LookupResult.hit(point)
        if not can_probe(capacity_only=capacity_only):
            return LookupResult.miss() if point is None else LookupResult.hit(point)
        if capacity_only and evaluate_capacity.present:
            capacity_evaluations += 1
            fits = Metric.present(evaluate_capacity.value(b))
            point = (replace(point, hbm_fits=fits) if point is not None
                     else SlaRampObservation("UNCONSTRAINED", fits))
        else:
            evaluations += 1
            point = evaluate(b)
        observations[b] = point
        if point.hbm_fits.samples == (True,):
            vram_b = max(vram_b, b)
        if not capacity_only and point.feasible is True:
            feasible_b = max(feasible_b, b)
            score = point.goodput_tps_per_allocated_die
            if score.status == "present" and (score.value, b) > (best_goodput, goodput_b):
                best_goodput, goodput_b = score.value, b
        return LookupResult.hit(point)

    def bound(lo: int, hi: int) -> SlaIntervalBounds:
        key = (lo, hi)
        if key not in bounds_cache:
            bounds_cache[key] = interval_bounds.value(lo, hi) if interval_bounds.present else SlaIntervalBounds()
        bounds = bounds_cache[key]
        if capacity_upper.present and lo > capacity_upper.value:
            return replace(bounds, all_oom=True)
        return bounds

    def excludes_sla(bounds: SlaIntervalBounds) -> bool:
        floor = bounds.sla_lower_bound_ms
        return bounds.all_oom or (floor.status == "present" and floor.value > sla_target_ms)

    def sample(b: int) -> bool | Literal["unresolved"]:
        if excludes_sla(bound(b, b)):
            return False
        point = probe(b)
        return point.value.feasible if point.found else "unresolved"

    ceiling = min(max_batch_per_dp, capacity_upper.value_or(max_batch_per_dp))
    _gallop_boundary(ceiling, sample)

    initial_batch = initial_batch_per_dp.value_or(0)
    if 1 <= initial_batch <= max_batch_per_dp and not excludes_sla(bound(initial_batch, initial_batch)):
        probe(initial_batch)

    feasible_open: list[_Interval] = []
    goodput_open: list[_Interval] = []
    vram_open: list[_Interval] = []
    evaluated_at_limit: Slot[list[int]] = Slot()

    def search(lo: int, hi: int, feasibility: bool, goodput: bool, capacity: bool) -> None:
        nonlocal evaluated_at_limit
        bounds = bound(lo, hi)
        sla_excluded = excludes_sla(bounds)
        upper = bounds.goodput_upper_bound_tps_per_allocated_die
        feasibility = feasibility and hi > feasible_b and not sla_excluded
        goodput = goodput and not sla_excluded and (upper.status != "present" or (upper.value, hi) > (best_goodput, goodput_b))
        capacity = capacity and hi > vram_b and not bounds.all_oom
        if not (feasibility or goodput or capacity):
            return
        if not can_probe(capacity_only=capacity):
            if not evaluated_at_limit.present:
                evaluated_at_limit = Slot.of(sorted(observations))
            batches = evaluated_at_limit.value
            index = bisect_left(batches, lo)
            if index == len(batches) or batches[index] > hi:
                if feasibility:
                    feasible_open.append((lo, hi))
                if goodput:
                    goodput_open.append((lo, hi))
                if capacity:
                    vram_open.append((lo, hi))
                return
        if lo != hi:
            mid = (lo + hi) // 2
            search(mid + 1, hi, feasibility, goodput, capacity)
            search(lo, mid, feasibility, goodput, capacity)
            return
        point = probe(lo, capacity_only=capacity)
        possibly_feasible = not point.found or point.value.feasible is not False
        if feasibility and possibly_feasible and (not point.found or point.value.feasible == "unresolved"):
            feasible_open.append((lo, hi))
        if goodput and possibly_feasible and (not point.found or point.value.goodput_tps_per_allocated_die.status != "present"
                                              or point.value.feasible == "unresolved"):
            goodput_open.append((lo, hi))
        if capacity and (not point.found or point.value.hbm_fits.status != "present"):
            vram_open.append((lo, hi))

    def first_prefix_gap(lo: int, hi: int) -> LookupResult[tuple[int, bool | Literal["unresolved"]]]:
        if excludes_sla(bound(lo, hi)):
            return LookupResult.hit((lo, False))
        if lo == hi:
            verdict = sample(lo)
            return LookupResult.miss() if verdict is True else LookupResult.hit((lo, verdict))
        mid = (lo + hi) // 2
        left = first_prefix_gap(lo, mid)
        return left if left.found else first_prefix_gap(mid + 1, hi)

    prefix_open: tuple[_Interval, ...] = ()
    if max_batch_per_dp:
        search(1, max_batch_per_dp, feasibility=True, goodput=True, capacity=False)
        gap = first_prefix_gap(1, max_batch_per_dp)
        prefix_b = gap.value[0] - 1 if gap.found else max_batch_per_dp
        if gap.found and gap.value[1] == "unresolved":
            prefix_open = ((gap.value[0], gap.value[0]),)
        search(1, max_batch_per_dp, feasibility=False, goodput=False, capacity=True)

    # Later probes within a pass can dominate earlier unknowns.
    feasible_ranges = _merge_intervals((max(lo, feasible_b + 1), hi) for lo, hi in feasible_open if hi > feasible_b)
    vram_ranges = _merge_intervals((max(lo, vram_b + 1), hi) for lo, hi in vram_open if hi > vram_b)
    goodput_ranges = _merge_intervals(
        (lo, hi) for lo, hi in goodput_open
        if (upper := bound(lo, hi).goodput_upper_bound_tps_per_allocated_die).status != "present"
        or (upper.value, hi) > (best_goodput, goodput_b)
    )
    sla_unresolved = _merge_intervals((*prefix_open, *feasible_ranges, *goodput_ranges))
    domain = f"1..{max_batch_per_dp}" if max_batch_per_dp else "empty"
    results = (
        SlaDimensionResult("b_prefix_max", prefix_b, not prefix_open, domain, prefix_open),
        SlaDimensionResult("b_sla_max", feasible_b, not feasible_ranges, domain, feasible_ranges),
        SlaDimensionResult("b_goodput_opt", goodput_b, not goodput_ranges, domain, goodput_ranges),
        SlaDimensionResult("b_vram_max", vram_b, not vram_ranges, domain, vram_ranges),
    )
    verdict: SlaVerdict = "UNRESOLVED" if sla_unresolved else ("PASS" if feasible_b else "FAIL")
    return SlaCertificationReceipt(
        prefix_b, feasible_b, vram_b, goodput_b, not feasible_ranges, verdict,
        "unresolved_tail" if sla_unresolved else "certified", sla_unresolved, results, tuple(observations),
        goodput_tps_per_allocated_die=(
            scalar_present(best_goodput) if verdict == "PASS" and goodput_b else Metric.unobserved()
        ),
    )
