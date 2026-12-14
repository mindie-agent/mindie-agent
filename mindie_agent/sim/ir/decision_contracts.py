# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed decision evidence for a local change to one physical plan."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite

from .bindings import ModelingError, OccurrenceKey, ResourceKey
from .ceiling_ir import DualBoundCertificate
from .modeling_contracts import Bottleneck
from .total_values import EMPTY_SLOT, Slot


class DecisionLimit(StrEnum):
    """Why an exclusion or a local sensitivity calculation is unavailable."""

    NO_BASELINE_PLAN = "no_baseline_plan"
    NO_TRIAL_PLAN = "no_trial_plan"
    NO_TRIAL_TRACE = "no_trial_trace"
    NO_RETAINED_WORK = "no_retained_work"
    CHANGED_OUTSIDE_REGION = "changed_outside_region"
    NO_HARD_CAPACITY = "no_hard_capacity"
    INCONSISTENT_CAPACITY = "inconsistent_capacity"
    NO_IDENTIFIED_SERVICE = "no_identified_service"
    UNATTRIBUTED = "unattributed_service"
    EMPIRICAL_ONLY = "replay_duration_without_trace"
    NO_TARGET_BUDGET = "no_target_budget"
    FIXED_ENVIRONMENT_UNPROVEN = "fixed_environment_unproven"


@dataclass(frozen=True, slots=True)
class DecisionCandidate:
    """Opaque scenario name and the complete set of potentially changed operators.

    Additional cost is an explicit serial overhead scenario, in nanoseconds.
    A replay duration alone allows economic comparisons but cannot prove
    invariant work, target exclusion or equivalence of two workloads.
    """

    name: str
    affected_occurrences: tuple[OccurrenceKey, ...]
    replay_ns: Slot[int] = EMPTY_SLOT
    added_cost_ns: int = 0

    def __post_init__(self) -> None:
        if not self.name.strip() or type(self.added_cost_ns) is not int or self.added_cost_ns < 0:
            raise ModelingError("decision_candidate_invalid")
        if any(type(ns) is not int or ns <= 0 for ns in self.replay_ns.entries):
            raise ModelingError("decision_candidate_invalid_replay")
        if type(self.affected_occurrences) is not tuple or any(
            type(key) is not tuple or len(key) != 4 or not isinstance(key[3], str) or not key[3]
            or any(type(index) is not int or index < 0 for index in (key[0], key[1], key[2]))
            for key in self.affected_occurrences
        ):
            raise ModelingError("decision_candidate_invalid_occurrence")
        if len(set(self.affected_occurrences)) != len(self.affected_occurrences):
            raise ModelingError("decision_candidate_duplicate_occurrence")


@dataclass(frozen=True, slots=True)
class OccurrenceAttribution:
    occurrence: Slot[OccurrenceKey]
    critical_ns: int
    by_resource_ns: tuple[tuple[Bottleneck, int], ...]

    def __post_init__(self) -> None:
        if self.critical_ns != sum(value for _, value in self.by_resource_ns) or self.critical_ns <= 0:
            raise ModelingError("decision_occurrence_time_not_conserved")


@dataclass(frozen=True, slots=True)
class CapacityCut:
    """Mandatory work in one die and one unit, with its independent SKU ceiling."""

    die: int
    resource: ResourceKey
    work: int
    units_per_s: float
    upper_evidence_ref: str
    lower_ns: int

    def __post_init__(self) -> None:
        if (self.die < 0 or self.work <= 0 or not 0 < self.units_per_s < float("inf")
                or not self.upper_evidence_ref or self.lower_ns < 0):
            raise ModelingError("decision_invalid_capacity_cut")


@dataclass(frozen=True, slots=True)
class RetainedWorkProof:
    """A lower bound for the unchanged part of a specific compiled alternative."""

    baseline_sha256: str
    trial_sha256: Slot[str]
    retained_count: int
    cuts: tuple[CapacityCut, ...]
    path: tuple[OccurrenceKey, ...]
    path_ns: int
    certificate: DualBoundCertificate

    @property
    def lower_ns(self) -> int:
        return self.certificate.l_star_lean_ns


@dataclass(frozen=True, slots=True)
class RateSensitivity:
    """Service of the selected observed bytes at sampled rate percentiles.

    The percentile refers to throughput. The projected duration thus falls
    as the percentile rises. This is descriptive evidence only.
    """

    die: int
    resource: ResourceKey
    observation_ref: str
    n_samples: int
    work: int
    at_p05_ns: Slot[int]
    at_p50_ns: Slot[int]
    at_p95_ns: Slot[int]
    at_p99_ns: Slot[int]


@dataclass(frozen=True, slots=True)
class LocalSensitivity:
    """Conditional projection with other work and release times held fixed."""

    reduction: float
    saved_service_ns: int
    net_gain_ns: int
    target_margin_ns: int


@dataclass(frozen=True, slots=True)
class FixedEnvironmentProof:
    """Lower bound conditional on a fixed Engine program outside the change.

    Resource rates, placement, mandatory service DAGs and explicit stream
    contracts stay fixed. Release times, waits, cache pressure and sharing do
    not. This certificate cannot be transferred to another implementation.
    """

    baseline_origin_sha256: str
    trial_origin_sha256: Slot[str]
    primitive_table_sha256: str
    retained_count: int
    path: tuple[OccurrenceKey, ...]
    node_ns: tuple[int, ...]
    lower_ns: int

    def __post_init__(self) -> None:
        if (self.lower_ns <= 0 or self.lower_ns != sum(self.node_ns) or any(ns < 0 for ns in self.node_ns)
                or len(self.path) != len(self.node_ns) or len(set(self.path)) != len(self.path)
                or len(self.path) > self.retained_count):
            raise ModelingError("decision_conditional_path_invalid")


@dataclass(frozen=True, slots=True)
class CandidateDecision:
    name: str
    screen_only: bool
    baseline_ns: int
    target_ns: int
    affected_service_ns: int
    affected_critical_ns: int
    unattributed_ns: int
    required_reduction_ns: int
    required_region_reduction: Slot[float]
    hard_lower_ns: Slot[int]
    gain_upper_ns: Slot[int]
    required_efficiency: Slot[float]
    prunable: bool
    fixed_environment_lower_ns: Slot[int]
    fixed_environment_gain_upper_ns: Slot[int]
    conditionally_prunable: bool
    fixed_environment_evidence: Slot[FixedEnvironmentProof]
    added_cost_ns: int
    replay_ns: Slot[int]
    break_even_ns: Slot[int]
    net_gain_ns: Slot[int]
    target_margin_ns: Slot[int]
    sensitivity: tuple[LocalSensitivity, ...]
    hard_evidence: Slot[RetainedWorkProof]
    empirical: tuple[RateSensitivity, ...]
    limitations: tuple[DecisionLimit, ...]

    def __post_init__(self) -> None:
        if self.screen_only and (self.replay_ns.present or self.net_gain_ns.present):
            raise ModelingError("decision_screen_cannot_claim_replay")
        if any(proof.trial_sha256.present == self.screen_only for proof in self.hard_evidence.entries):
            raise ModelingError("decision_screen_invalid_trial_identity")
        if any(proof.trial_origin_sha256.present == self.screen_only for proof in self.fixed_environment_evidence.entries):
            raise ModelingError("decision_screen_invalid_origin_identity")
        if not 0 <= self.affected_critical_ns <= self.affected_service_ns <= self.baseline_ns:
            raise ModelingError("decision_region_time_not_conserved")
        if not 0 <= self.unattributed_ns <= self.baseline_ns - self.affected_critical_ns:
            raise ModelingError("decision_unattributed_time_invalid")
        if self.hard_lower_ns != self.hard_evidence.map(lambda p: p.lower_ns):
            raise ModelingError("decision_bound_witness_missing")
        if self.gain_upper_ns != self.hard_lower_ns.map(lambda ns: self.baseline_ns - ns):
            raise ModelingError("decision_gain_bound_invalid")
        if self.prunable != (self.hard_lower_ns.present and self.hard_lower_ns.value > self.target_ns):
            raise ModelingError("decision_exclusion_not_proven")
        fixed = self.fixed_environment_lower_ns
        if (fixed != self.fixed_environment_evidence.map(lambda p: p.lower_ns)
                or self.fixed_environment_gain_upper_ns != fixed.map(lambda ns: self.baseline_ns - ns)
                or self.conditionally_prunable != (fixed.present and fixed.value > self.target_ns)):
            raise ModelingError("decision_conditional_bound_invalid")
        if self.break_even_ns != self.replay_ns.map(lambda ns: self.baseline_ns - ns):
            raise ModelingError("decision_break_even_invalid")
        if self.net_gain_ns != self.break_even_ns.map(lambda ns: ns - self.added_cost_ns):
            raise ModelingError("decision_net_gain_invalid")
        if self.target_margin_ns != self.replay_ns.map(lambda ns: self.target_ns - ns - self.added_cost_ns):
            raise ModelingError("decision_margin_invalid")
        if any(not isfinite(r) or r < 0 for r in (*self.required_region_reduction.entries, *self.required_efficiency.entries)):
            raise ModelingError("decision_efficiency_invalid")
