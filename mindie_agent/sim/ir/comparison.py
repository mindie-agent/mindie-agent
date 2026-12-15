# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compact records of a controlled set of physical replays.

[Role] Preserve losses, marginal gains and conditional exclusions alongside
the actual hardware, workload and deployment decisions of each replay.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from typing import Literal

from .bindings import DTypeCode, ModelingError
from .decision_contracts import CandidateDecision
from .leaf_linkage import CaptureMode, StorageFormat
from .modeling_contracts import Bottleneck, GapBreakdown
from .op_enums import KernelFamily
from .total_values import EMPTY_SLOT, Slot

ArmStatus = Literal[
    "evaluated",
    "hard_pruned",
    "conditionally_pruned",
    "deduplicated",
    "failed",
    "infeasible_memory",
]
PruningKind = Literal["none", "hard_physical_bound", "conditional_schedule_bound"]
InterventionLayer = Literal["config", "logical_graph", "physical_plan", "combined"]
CounterfactualAdmissionTier = Literal["counterfactual_hypothesis"]

_VALID_ARM_STATUSES: frozenset[str] = frozenset({
    "evaluated",
    "hard_pruned",
    "conditionally_pruned",
    "deduplicated",
    "failed",
    "infeasible_memory",
})
_VALID_PRUNING_KINDS: frozenset[str] = frozenset({
    "none",
    "hard_physical_bound",
    "conditional_schedule_bound",
})
_VALID_INTERVENTION_LAYERS: frozenset[str] = frozenset({
    "config",
    "logical_graph",
    "physical_plan",
    "combined",
})
COUNTERFACTUAL_ADMISSION_TIER: CounterfactualAdmissionTier = "counterfactual_hypothesis"


def _is_finite_number(value: float) -> bool:
    return type(value) in (int, float) and isfinite(value)


def _is_int(value: int) -> bool:
    return type(value) is int


class WorkClass(StrEnum):
    CUBE = "cube"
    VECTOR = "vector"
    CUBE_VECTOR = "cube_vector"
    TRANSPORT = "transport"
    OTHER = "other"


LocalIntervention = Literal["retile_mn", "hccl_aiv", "hccl_ccu_ms", "share_cast", "share_copy"]


@dataclass(frozen=True, slots=True)
class LocalChange:
    """A single provider substitution, with the same local work on both arms."""

    parent: str
    intervention: LocalIntervention
    changed_kernels: int
    substitution_sha256: str


@dataclass(frozen=True, slots=True)
class MatchedIncrement:
    """Paired comparison after applying one identical provider substitution."""

    control: str
    gain_ns: int
    gain_with_residency_ns: Slot[int]


@dataclass(frozen=True, slots=True)
class Hotspot:
    region: str
    work_class: WorkClass
    family: KernelFamily
    symbol: str
    occurrences: int
    critical_ns: int
    dram_read_bytes: int
    dram_write_bytes: int
    issued_flops: int
    vector_ops: int
    hccl_bytes: int
    by_resource_ns: tuple[tuple[Bottleneck, int], ...]

    def __post_init__(self) -> None:
        if (self.occurrences < 1 or self.critical_ns != sum(ns for _, ns in self.by_resource_ns)
                or min(self.critical_ns, self.dram_read_bytes, self.dram_write_bytes,
                       self.issued_flops, self.vector_ops, self.hccl_bytes) < 0):
            raise ModelingError("comparison_invalid_hotspot")


@dataclass(frozen=True, slots=True)
class ResidentEdge:
    producer_id: str
    consumer_id: str
    port: str
    route: str
    layout: StorageFormat
    resident_bytes: int
    units: tuple[int, ...] = ()
    l1_units: tuple[int, ...] = ()
    dtype: Slot[DTypeCode] = EMPTY_SLOT
    logical_shape: Slot[tuple[int, ...]] = EMPTY_SLOT

    def __post_init__(self) -> None:
        if (self.resident_bytes <= 0
                or any(unit < 0 for unit in (*self.units, *self.l1_units))
                or len(set(self.units)) != len(self.units)
                or len(set(self.l1_units)) != len(self.l1_units)
                or (self.logical_shape.present and any(dim < 0 for dim in self.logical_shape.value))):
            raise ModelingError("comparison_invalid_resident_edge")


@dataclass(frozen=True, slots=True)
class ResidentReplay:
    """One joint replay of disjoint private producer-consumer edges."""

    before_ns: int
    after_ns: int
    pairs: tuple[ResidentEdge, ...]
    dram_delta_bytes: int
    private_bytes: int
    ub_peak_bytes: int
    l1_peak_bytes: int

    @property
    def gain_ns(self) -> int:
        return self.before_ns - self.after_ns

    def __post_init__(self) -> None:
        if not self.pairs or min(self.before_ns, self.after_ns) <= 0 or self.private_bytes < 0:
            raise ModelingError("comparison_invalid_resident_replay")


@dataclass(frozen=True, slots=True)
class ComparedStep:
    name: str
    physical_plan_sha256: str
    origin_receipt_sha256: str
    table_sha256: str
    effective_table_sha256: str
    table_sku: str
    calibrated: int
    primitives: int
    span_ns: int
    fixed_work_lower_ns: int
    practical_lower_ns: int
    critical_path_ns: int
    gaps: GapBreakdown
    by_resource_ns: tuple[tuple[Bottleneck, int], ...]
    hotspots: tuple[Hotspot, ...]
    unattributed_ns: int
    captures: tuple[tuple[CaptureMode, int], ...]
    streams: tuple[tuple[int, int], ...]
    mc2_modes: tuple[tuple[int, int], ...]
    changed_occurrences: int
    resident: Slot[ResidentReplay] = EMPTY_SLOT

    def __post_init__(self) -> None:
        if (self.span_ns != self.unattributed_ns + sum(item.critical_ns for item in self.hotspots)
                or self.span_ns != sum(ns for _, ns in self.by_resource_ns)
                or not 0 <= self.fixed_work_lower_ns <= self.practical_lower_ns <= self.span_ns
                or self.span_ns - self.fixed_work_lower_ns != self.gaps.total_ns
                or any(self.span_ns != row.before_ns for row in self.resident.entries)):
            raise ModelingError("comparison_step_not_conserved")


@dataclass(frozen=True, slots=True)
class ComparedTrial:
    step: ComparedStep
    decision: CandidateDecision
    incremental_after_residency_ns: Slot[int] = EMPTY_SLOT
    local: Slot[LocalChange] = EMPTY_SLOT
    incremental_after_local: Slot[MatchedIncrement] = EMPTY_SLOT

    def __post_init__(self) -> None:
        if self.decision.replay_ns.entries != (self.step.span_ns,) or self.step.name != self.decision.name:
            raise ModelingError("comparison_unbound_trial")
        if self.incremental_after_local.present and not self.local.present:
            raise ModelingError("comparison_missing_local_change")


def resident_increment(control: ComparedStep, trial: ComparedStep) -> Slot[int]:
    a, b = control.resident, trial.resident
    if a.present and b.present and a.value.pairs == b.value.pairs:
        return Slot.of(a.value.after_ns - b.value.after_ns)
    return EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class IncrementalGainBreakdown:
    """Conserved baseline, standalone, combined, and conditional incremental gains."""

    baseline_ns: int
    arm_ns: int | None = None
    independent_delta_ns: int | None = None
    combined_delta_ns: int | None = None
    conditional_incremental_delta_ns: int | None = None
    extra_compute_work: float = 0.0
    extra_comm_work: float = 0.0
    extra_traffic_work: float = 0.0
    base_arm_id: str = ""

    @property
    def realized_delta_ns(self) -> int | None:
        if self.combined_delta_ns is not None:
            return self.combined_delta_ns
        return self.independent_delta_ns

    def __post_init__(self) -> None:
        if not _is_int(self.baseline_ns) or self.baseline_ns <= 0:
            raise ModelingError("comparison_invalid_baseline_ns")
        if not (
            _is_finite_number(self.extra_compute_work)
            and _is_finite_number(self.extra_comm_work)
            and _is_finite_number(self.extra_traffic_work)
        ):
            raise ModelingError("comparison_invalid_extra_work")
        if self.arm_ns is None:
            if (
                self.independent_delta_ns is not None
                or self.combined_delta_ns is not None
                or self.conditional_incremental_delta_ns is not None
            ):
                raise ModelingError("comparison_unexecuted_arm_cannot_report_gain")
            return
        if not _is_int(self.arm_ns) or self.arm_ns <= 0:
            raise ModelingError("comparison_invalid_arm_ns")
        expected_delta = self.baseline_ns - self.arm_ns
        if self.combined_delta_ns is None:
            if self.conditional_incremental_delta_ns is not None:
                raise ModelingError("comparison_conditional_delta_without_combined")
            if self.independent_delta_ns is not None and (
                not _is_int(self.independent_delta_ns) or self.independent_delta_ns != expected_delta
            ):
                raise ModelingError("comparison_independent_delta_not_conserved")
            return
        if not _is_int(self.combined_delta_ns) or self.combined_delta_ns != expected_delta:
            raise ModelingError("comparison_combined_delta_not_conserved")
        has_indep = self.independent_delta_ns is not None
        has_cond = self.conditional_incremental_delta_ns is not None
        if has_indep != has_cond:
            raise ModelingError("comparison_incomplete_conditional_breakdown")
        if (
            self.independent_delta_ns is not None
            and self.conditional_incremental_delta_ns is not None
            and (
                not _is_int(self.independent_delta_ns)
                or not _is_int(self.conditional_incremental_delta_ns)
                or self.combined_delta_ns
                != self.independent_delta_ns + self.conditional_incremental_delta_ns
            )
        ):
            raise ModelingError("comparison_conditional_increment_not_conserved")


@dataclass(frozen=True, slots=True)
class PruningAuditEntry:
    """Explicit screening audit distinguishing hard physical bounds from conditional bounds."""

    arm_id: str
    pruning_kind: PruningKind
    target_ns: int
    lower_bound_ns: int | None
    evidence_ref: str = ""
    reason: str = ""

    def __post_init__(self) -> None:
        if (
            not self.arm_id.strip()
            or self.pruning_kind not in _VALID_PRUNING_KINDS
            or not _is_int(self.target_ns)
            or self.target_ns <= 0
        ):
            raise ModelingError("comparison_invalid_pruning_audit")
        if self.lower_bound_ns is not None and (
            not _is_int(self.lower_bound_ns) or self.lower_bound_ns <= 0
        ):
            raise ModelingError("comparison_invalid_pruning_lower_bound")
        if self.pruning_kind != "none" and (
            self.lower_bound_ns is None or self.lower_bound_ns <= self.target_ns
        ):
            raise ModelingError("comparison_pruning_bound_does_not_exclude_target")


@dataclass(frozen=True, slots=True)
class MinimalNpuExperiment:
    """Smallest hardware validation experiment recommended for a counterfactual hypothesis."""

    arm_id: str
    objective: str
    command_hint: str
    required_devices: int = 1
    unverified_assumptions: tuple[str, ...] = ()
    expected_metric_delta: str = ""

    def __post_init__(self) -> None:
        if (
            not self.arm_id.strip()
            or not self.objective.strip()
            or not _is_int(self.required_devices)
            or self.required_devices < 1
        ):
            raise ModelingError("comparison_invalid_minimal_npu_experiment")


@dataclass(frozen=True, slots=True)
class CounterfactualArmRecord:
    """Complete immutable record of one counterfactual arm, preserving losses and exclusions."""

    arm_id: str
    layer: InterventionLayer
    status: ArmStatus
    pruning_kind: PruningKind = "none"
    pruning_reason: str = ""
    hard_lower_bound_ns: int | None = None
    conditional_lower_bound_ns: int | None = None
    equivalent_to_arm_id: str | None = None
    failure_reason: str = ""
    gain: IncrementalGainBreakdown | None = None
    spec_digest: str = ""
    resolved_digest: str = ""
    realized_execution_sha256: str = ""
    constituent_arm_ids: tuple[str, ...] = ()
    preconditions: tuple[str, ...] = ()
    unverified_assumptions: tuple[str, ...] = ()
    minimal_npu_experiment: MinimalNpuExperiment | None = None
    admission_tier: CounterfactualAdmissionTier = COUNTERFACTUAL_ADMISSION_TIER

    def __post_init__(self) -> None:
        if self.admission_tier != COUNTERFACTUAL_ADMISSION_TIER:
            raise ModelingError(f"counterfactual_admission_tier_forbidden:{self.admission_tier}")
        if (
            not self.arm_id.strip()
            or self.layer not in _VALID_INTERVENTION_LAYERS
            or self.status not in _VALID_ARM_STATUSES
            or self.pruning_kind not in _VALID_PRUNING_KINDS
        ):
            raise ModelingError("comparison_invalid_counterfactual_arm")
        if self.hard_lower_bound_ns is not None and (
            not _is_int(self.hard_lower_bound_ns) or self.hard_lower_bound_ns <= 0
        ):
            raise ModelingError("comparison_invalid_hard_lower_bound")
        if self.conditional_lower_bound_ns is not None and (
            not _is_int(self.conditional_lower_bound_ns) or self.conditional_lower_bound_ns <= 0
        ):
            raise ModelingError("comparison_invalid_conditional_lower_bound")
        if self.status == "evaluated":
            if self.pruning_kind != "none" or self.gain is None or self.gain.arm_ns is None:
                raise ModelingError("comparison_evaluated_arm_missing_gain")
            return
        if self.gain is not None and self.gain.arm_ns is not None:
            raise ModelingError("comparison_unexecuted_arm_cannot_report_gain")
        if self.status == "hard_pruned":
            if self.pruning_kind != "hard_physical_bound" or self.hard_lower_bound_ns is None:
                raise ModelingError("comparison_hard_prune_requires_hard_bound")
        elif self.status == "conditionally_pruned":
            if (
                self.pruning_kind != "conditional_schedule_bound"
                or self.conditional_lower_bound_ns is None
            ):
                raise ModelingError("comparison_conditional_prune_requires_conditional_bound")
        elif self.status == "deduplicated":
            if (
                self.pruning_kind != "none"
                or not self.equivalent_to_arm_id
                or self.equivalent_to_arm_id == self.arm_id
                or not self.realized_execution_sha256
            ):
                raise ModelingError("comparison_invalid_deduplicated_arm")
        elif self.pruning_kind != "none" or not self.failure_reason.strip():
            raise ModelingError("comparison_failed_arm_missing_reason")


@dataclass(frozen=True, slots=True)
class IncrementalMatrixEntry:
    """Exact conditional increment row linking standalone A, standalone B, and combined A+B."""

    base_arm_id: str
    added_arm_id: str
    combined_arm_id: str
    breakdown: IncrementalGainBreakdown
    added_independent_delta_ns: int | None = None
    synergy_delta_ns: int | None = None

    def __post_init__(self) -> None:
        if (
            not self.base_arm_id.strip()
            or not self.added_arm_id.strip()
            or not self.combined_arm_id.strip()
            or self.breakdown.combined_delta_ns is None
        ):
            raise ModelingError("comparison_invalid_incremental_matrix_entry")
        if (
            self.added_independent_delta_ns is not None
            and self.breakdown.conditional_incremental_delta_ns is not None
            and self.synergy_delta_ns is not None
            and self.synergy_delta_ns
            != self.breakdown.conditional_incremental_delta_ns - self.added_independent_delta_ns
        ):
            raise ModelingError("comparison_synergy_delta_not_conserved")


@dataclass(frozen=True, slots=True)
class ModelingComparison:
    baseline: ComparedStep
    target_ns: int
    screens: tuple[CandidateDecision, ...]
    trials: tuple[ComparedTrial, ...]
    counterfactual_arms: tuple[CounterfactualArmRecord, ...] = ()
    pruning_audit: tuple[PruningAuditEntry, ...] = ()
    incremental_matrix: tuple[IncrementalMatrixEntry, ...] = ()
    recommended_npu_experiments: tuple[MinimalNpuExperiment, ...] = ()
    table_sha256: str = ""
    effective_table_sha256: str = ""

    def __post_init__(self) -> None:
        names = {self.baseline.name, *(row.step.name for row in self.trials)}
        if len(names) != len(self.trials) + 1 or self.target_ns <= 0:
            raise ModelingError("comparison_ambiguous_trial")
        if self.table_sha256 and self.table_sha256 != self.baseline.table_sha256:
            raise ModelingError("comparison_primitive_table_mismatch")
        if (
            self.effective_table_sha256
            and self.effective_table_sha256 != self.baseline.effective_table_sha256
        ):
            raise ModelingError("comparison_primitive_table_mismatch")
        for item in (*self.screens, *(row.decision for row in self.trials)):
            if item.baseline_ns != self.baseline.span_ns or item.target_ns != self.target_ns:
                raise ModelingError("comparison_decision_scope_mismatch")
        controls: dict[str, ComparedTrial] = {}
        for row in self.trials:
            if (row.step.table_sha256 != self.baseline.table_sha256
                    or row.step.effective_table_sha256 != self.baseline.effective_table_sha256):
                raise ModelingError("comparison_primitive_table_mismatch")
            if row.incremental_after_residency_ns != resident_increment(self.baseline, row.step):
                raise ModelingError("comparison_resident_intervention_mismatch")
            for change in row.local.entries:
                if (change.parent != self.baseline.name and change.parent not in controls
                        or change.changed_kernels < 1 or not change.substitution_sha256):
                    raise ModelingError("comparison_local_parent_missing")
                for incr in row.incremental_after_local.entries:
                    control = controls.get(incr.control)
                    if control is None or not control.local.present:
                        raise ModelingError("comparison_missing_local_control")
                    ref = control.local.value
                    if (change.parent == self.baseline.name or ref.parent != self.baseline.name
                            or ref.intervention != change.intervention
                            or ref.substitution_sha256 != change.substitution_sha256
                            or ref.changed_kernels != change.changed_kernels
                            or control.step.span_ns - row.step.span_ns != incr.gain_ns
                            or incr.gain_with_residency_ns != resident_increment(control.step, row.step)):
                        raise ModelingError("comparison_unmatched_local_intervention")
            controls[row.step.name] = row
        arm_names = {self.baseline.name, *(arm.arm_id for arm in self.counterfactual_arms)}
        if len(arm_names) != len(self.counterfactual_arms) + 1:
            raise ModelingError("comparison_ambiguous_counterfactual_arm")
        for arm in self.counterfactual_arms:
            if arm.gain is not None and arm.gain.baseline_ns != self.baseline.span_ns:
                raise ModelingError("comparison_counterfactual_baseline_mismatch")
            if arm.status == "hard_pruned" and (
                arm.hard_lower_bound_ns is None or arm.hard_lower_bound_ns <= self.target_ns
            ):
                raise ModelingError("comparison_hard_prune_below_target")
            if arm.status == "conditionally_pruned" and (
                arm.conditional_lower_bound_ns is None
                or arm.conditional_lower_bound_ns <= self.target_ns
            ):
                raise ModelingError("comparison_conditional_prune_below_target")
            if arm.status == "deduplicated" and arm.equivalent_to_arm_id not in arm_names:
                raise ModelingError("comparison_deduplicated_target_missing")
        for audit in self.pruning_audit:
            if audit.target_ns != self.target_ns:
                raise ModelingError("comparison_pruning_audit_target_mismatch")
        for entry in self.incremental_matrix:
            if entry.breakdown.baseline_ns != self.baseline.span_ns:
                raise ModelingError("comparison_matrix_baseline_mismatch")
