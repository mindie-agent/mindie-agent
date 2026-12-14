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
from typing import Literal

from .bindings import DTypeCode, ModelingError
from .decision_contracts import CandidateDecision
from .leaf_linkage import CaptureMode, StorageFormat
from .modeling_contracts import Bottleneck, GapBreakdown
from .op_enums import KernelFamily
from .total_values import EMPTY_SLOT, Slot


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
class ModelingComparison:
    baseline: ComparedStep
    target_ns: int
    screens: tuple[CandidateDecision, ...]
    trials: tuple[ComparedTrial, ...]

    def __post_init__(self) -> None:
        names = {self.baseline.name, *(row.step.name for row in self.trials)}
        if len(names) != len(self.trials) + 1 or self.target_ns <= 0:
            raise ModelingError("comparison_ambiguous_trial")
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
