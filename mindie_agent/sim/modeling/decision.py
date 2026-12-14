# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Assess local optimization scenarios against a measured Engine execution.

[Role] Separate realized marginal savings, conditional local sensitivity and
  mathematical target exclusion for one explicitly compiled alternative.
[Invariants] Overlap is unioned. Missing evidence is never a zero saving.
  Only the verified retained-work lower bound can exclude a target.
[Timeouts & Locks] Linear scans of the selected evidence plus interval sorting.
[Side-Effect Policy] Read-only. Neither compilation nor execution is triggered.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from mindie_agent.sim.ir.bindings import ModelingError, OccurrenceKey, ResourceKey
from mindie_agent.sim.ir.decision_contracts import (
    CandidateDecision,
    DecisionCandidate,
    DecisionLimit,
    FixedEnvironmentProof,
    LocalSensitivity,
    RateSensitivity,
    RetainedWorkProof,
)
from mindie_agent.sim.ir.leaf_program import LeafStageSpec, StageRole
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.step import NS_PER_SECOND

from .attribution import critical_by_occurrence, latency_window
from .contracts import ModelingExecution
from .decision_bounds import BoundInputs, bound_inputs, retained_bound, validate_comparable
from .decision_environment import fixed_environment_bound, screen_service_costs

# Report local service removal at each quartile, including the limiting
# case in which all affected work disappears.
_SERVICE_QUARTILES = 4

__all__ = ["assess_candidate", "critical_by_occurrence", "rank_candidates", "screen_regions"]


@dataclass(frozen=True, slots=True)
class _Baseline:
    execution: ModelingExecution
    bound: Slot[BoundInputs]
    known: frozenset[OccurrenceKey]
    service: Mapping[OccurrenceKey, tuple[tuple[int, int], ...]]
    critical: Mapping[OccurrenceKey, int]
    unattributed_ns: int


def _index(execution: ModelingExecution, plan: Slot[PhysicalKernelPlan]) -> _Baseline:
    bound = plan.map(lambda p: bound_inputs(execution, p))
    known = {leaf.program.occurrence_key for leaf in execution.trace.leaves}
    service: defaultdict[OccurrenceKey, list[tuple[int, int]]] = defaultdict(list)
    for task in execution.tasks:
        if not task.occurrence.present:
            continue
        key = task.occurrence.value
        known.add(key)
        service[key].extend((grant.start_ns, grant.end_ns) for grant in task.grants if grant.start_ns < grant.end_ns)
        role = task.origin.stage_role if isinstance(task.origin, LeafStageSpec) else task.origin
        if task.latency_ms and role is not StageRole.RANK_READY_SKEW:
            service[key].append(latency_window(task))
    if bound.present:
        if not known <= bound.value.ops.keys():
            raise ModelingError("decision_event_owner_not_in_plan")
        known.update(bound.value.ops)
    critical: dict[OccurrenceKey, int] = {}
    unknown = 0
    for item in critical_by_occurrence(execution):
        if item.occurrence.present:
            critical[item.occurrence.value] = item.critical_ns
        else:
            unknown += item.critical_ns
    return _Baseline(
        execution, bound, frozenset(known),
        MappingProxyType({key: tuple(times) for key, times in service.items()}),
        MappingProxyType(critical), unknown,
    )


def _union_ns(baseline: _Baseline, region: frozenset[OccurrenceKey]) -> int:
    total = end = 0
    windows = (window for key in region if key in baseline.service for window in baseline.service[key])
    for lo, hi in sorted(windows):
        if hi > end:
            total += hi - max(lo, end)
            end = hi
    return total


def _empirical(execution: ModelingExecution, region: frozenset[OccurrenceKey]) -> tuple[RateSensitivity, ...]:
    """Price actual baseline traffic separately for each direction and die."""
    table = execution.primitive_table
    if execution.trace.hardware_env.present:
        hw = execution.trace.hardware_env.value
        if table.sku != hw.canonical_sku or any(
            w.startswith("analytical_primitive_transfer:")
            for r in hw.calibration_receipt.entries for w in r.warnings
        ):
            return ()
    cell = table.primitives.get("P01_datacopy")
    if cell is None or not cell.supported:
        return ()
    traffic: Counter[tuple[int, str]] = Counter()
    for leaf in execution.trace.leaves:
        key = leaf.program.occurrence_key
        if key in region and leaf.end_ns <= execution.trace.span_ns:
            traffic[key[2], "hbm_read"] += leaf.dram_read_bytes
            traffic[key[2], "hbm_write"] += leaf.dram_write_bytes
    results: list[RateSensitivity] = []
    for (die, direction), amount in sorted(traffic.items()):
        band = cell.metrics.get(f"{direction}_bytes_per_s")
        if not amount or band is None or band.bound_kind != "rate_upper" or not band.n_samples:
            continue

        def estimate(rate: Slot[float], units: int = amount) -> Slot[int]:
            if not rate.present or rate.value <= 0:
                return EMPTY_SLOT
            return Slot.of(round(units * NS_PER_SECOND / rate.value))

        results.append(RateSensitivity(
            die, ResourceKey(direction), band.observation_id.value_or(cell.evidence_id), band.n_samples, amount,
            estimate(band.p05), estimate(band.p50), estimate(band.p95), estimate(band.p99),
        ))
    return tuple(results)


def _compare(
    base: _Baseline, trial: Slot[ModelingExecution], trial_plan: Slot[PhysicalKernelPlan],
    region: frozenset[OccurrenceKey], screen_costs: Slot[Mapping[OccurrenceKey, int]],
) -> tuple[Slot[RetainedWorkProof], Slot[FixedEnvironmentProof], tuple[DecisionLimit, ...]]:
    if trial.present and (
        base.execution.trace.primitive_table_sha256 != trial.value.trace.primitive_table_sha256
        or base.execution.primitive_table.canonical_envelope_sha256()
        != trial.value.primitive_table.canonical_envelope_sha256()
    ):
        raise ModelingError("decision_primitive_table_mismatch")
    if not base.bound.present:
        return EMPTY_SLOT, EMPTY_SLOT, (DecisionLimit.NO_BASELINE_PLAN,)
    if screen_costs.present:
        original = base.bound.value
        hard, limits = retained_bound(original, original, region, screen_only=True)
        # A missing SKU ceiling limits only the hardware proof. A sealed,
        # unchanged Engine may still supply a conditional service witness.
        eligible = hard.present or limits == (DecisionLimit.NO_HARD_CAPACITY,)
        fixed = (fixed_environment_bound(original, original, region, screen_costs=screen_costs)
                 if eligible else EMPTY_SLOT)
        if eligible and not fixed.present:
            limits += (DecisionLimit.FIXED_ENVIRONMENT_UNPROVEN,)
        return hard, fixed, limits
    if not trial_plan.present:
        return EMPTY_SLOT, EMPTY_SLOT, (DecisionLimit.NO_TRIAL_PLAN,)
    if not trial.present:
        validate_comparable(base.bound.value.plan, trial_plan.value)
        return EMPTY_SLOT, EMPTY_SLOT, (DecisionLimit.NO_TRIAL_TRACE,)
    bound = (base.bound.value if trial.value is base.execution and trial_plan.value is base.bound.value.plan
             else bound_inputs(trial.value, trial_plan.value))
    hard, limits = retained_bound(base.bound.value, bound, region)
    eligible = hard.present or limits == (DecisionLimit.NO_HARD_CAPACITY,)
    fixed = fixed_environment_bound(base.bound.value, bound, region) if eligible else EMPTY_SLOT
    if eligible and not fixed.present:
        limits += (DecisionLimit.FIXED_ENVIRONMENT_UNPROVEN,)
    return hard, fixed, limits


def _assess(
    base: _Baseline, candidate: DecisionCandidate, target_ns: int,
    trial: Slot[ModelingExecution], trial_plan: Slot[PhysicalKernelPlan],
    screen_costs: Slot[Mapping[OccurrenceKey, int]] = EMPTY_SLOT,
) -> CandidateDecision:
    span = base.execution.trace.span_ns
    if type(target_ns) is not int or target_ns <= 0 or span <= 0:
        raise ModelingError("decision_positive_target_and_span_required")
    region = frozenset(candidate.affected_occurrences)
    if not region <= base.known:
        raise ModelingError("decision_unknown_occurrence")
    replay = candidate.replay_ns
    if trial.present:
        recorded = trial.value.trace.span_ns
        if recorded <= 0 or (replay.present and replay.value != recorded):
            raise ModelingError("decision_replay_span_mismatch")
        replay = Slot.of(recorded)
    service = _union_ns(base, region)
    exposed = sum(base.critical[key] for key in region if key in base.critical)
    proof, fixed, limits = _compare(base, trial, trial_plan, region, screen_costs)
    lower = proof.map(lambda p: p.lower_ns)
    if base.unattributed_ns:
        limits += (DecisionLimit.UNATTRIBUTED,)
    if not trial.present and replay.present:
        limits += (DecisionLimit.EMPIRICAL_ONLY,)
    if not service:
        limits += (DecisionLimit.NO_IDENTIFIED_SERVICE,)
    budget = target_ns - candidate.added_cost_ns
    if budget <= 0:
        limits += (DecisionLimit.NO_TARGET_BUDGET,)
    required = max(0, span - budget)
    # A full pass-through of each saved service ns is an optimistic local
    # scenario. Changes in contention may exceed or reverse this prediction.
    sensitivity = tuple(
        LocalSensitivity(quarter / _SERVICE_QUARTILES, saved, saved - candidate.added_cost_ns, budget - span + saved)
        for quarter in range(1, _SERVICE_QUARTILES + 1)
        for saved in (service * quarter // _SERVICE_QUARTILES,)
    ) if service else ()
    gross = replay.map(lambda ns: span - ns)
    return CandidateDecision(
        name=candidate.name, screen_only=screen_costs.present, baseline_ns=span, target_ns=target_ns,
        affected_service_ns=service,
        affected_critical_ns=exposed, unattributed_ns=base.unattributed_ns, required_reduction_ns=required,
        required_region_reduction=Slot.of(required / service) if service else EMPTY_SLOT,
        hard_lower_ns=lower, gain_upper_ns=lower.map(lambda ns: span - ns),
        required_efficiency=lower.map(lambda ns: ns / budget) if budget > 0 else EMPTY_SLOT,
        prunable=lower.present and lower.value > target_ns,
        fixed_environment_lower_ns=fixed.map(lambda p: p.lower_ns),
        fixed_environment_gain_upper_ns=fixed.map(lambda p: span - p.lower_ns),
        conditionally_prunable=fixed.present and fixed.value.lower_ns > target_ns,
        fixed_environment_evidence=fixed,
        added_cost_ns=candidate.added_cost_ns, replay_ns=replay, break_even_ns=gross,
        net_gain_ns=gross.map(lambda ns: ns - candidate.added_cost_ns),
        target_margin_ns=replay.map(lambda ns: budget - ns), sensitivity=sensitivity,
        hard_evidence=proof, empirical=_empirical(base.execution, region), limitations=limits,
    )


def assess_candidate(
    baseline: ModelingExecution, candidate: DecisionCandidate, *, target_ns: int,
    baseline_plan: Slot[PhysicalKernelPlan] = EMPTY_SLOT, trial: Slot[ModelingExecution] = EMPTY_SLOT,
    trial_plan: Slot[PhysicalKernelPlan] = EMPTY_SLOT,
) -> CandidateDecision:
    """Assess a declared change, treating all work inside its region as removable."""
    return _assess(_index(baseline, baseline_plan), candidate, target_ns, trial, trial_plan)


def _priority(result: CandidateDecision) -> tuple[int, int, int, str]:
    # Rank signed replay gains before pending scenarios. Relaxation pruning
    # only applies to un-replayed scenarios; a measured replay uses its net gain.
    if result.net_gain_ns.present:
        return (0, -result.net_gain_ns.value, -result.affected_service_ns, result.name)
    return (2 if result.prunable else 1, -result.affected_critical_ns, -result.affected_service_ns, result.name)


def _screen_priority(result: CandidateDecision) -> tuple[bool, int, int, int, str]:
    bound = result.fixed_environment_gain_upper_ns.value_or(result.baseline_ns)
    return (
        result.prunable or result.conditionally_prunable, -result.affected_critical_ns,
        -bound, -result.affected_service_ns, result.name,
    )


def rank_candidates(decisions: tuple[CandidateDecision, ...]) -> tuple[CandidateDecision, ...]:
    """Rank within one decision scenario, keeping replays separate from relaxations."""
    if len({row.name for row in decisions}) != len(decisions):
        raise ModelingError("decision_invalid_candidate_names")
    if len({(row.baseline_ns, row.target_ns, row.screen_only) for row in decisions}) > 1:
        raise ModelingError("decision_incomparable_scenarios")
    if decisions and decisions[0].screen_only:
        return tuple(sorted(decisions, key=_screen_priority))
    return tuple(sorted(decisions, key=_priority))


def screen_regions(
    baseline: ModelingExecution, candidates: tuple[DecisionCandidate, ...], *, target_ns: int,
    baseline_plan: PhysicalKernelPlan,
) -> tuple[CandidateDecision, ...]:
    """Delete each declared region in isolation, retaining the other physical programs.

    This is a relaxation, not a replay. It makes no claim for a different
    region, new fusion boundaries, changed remaining work or removed outside
    dependencies. The second bound additionally fixes local Engine programs
    and the declared stream discipline. No result includes a replay time.
    """
    if type(target_ns) is not int or target_ns <= 0 or baseline.trace.span_ns <= 0:
        raise ModelingError("decision_positive_target_and_span_required")
    if any(item.replay_ns.present for item in candidates):
        raise ModelingError("decision_screen_cannot_consume_replay")
    if any(not item.affected_occurrences for item in candidates):
        raise ModelingError("decision_screen_empty_region")
    base = _index(baseline, Slot.of(baseline_plan))
    costs = Slot.of(screen_service_costs(base.bound.value))
    return rank_candidates(tuple(
        _assess(base, item, target_ns, EMPTY_SLOT, EMPTY_SLOT, costs) for item in candidates
    ))
