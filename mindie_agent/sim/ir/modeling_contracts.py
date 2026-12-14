# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Immutable modeling records shared by leaves and read-only projections."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from .bindings import KernelId, ModelingError, PortName, ResourceKey
from .ceiling_ir import FarkasCertificate
from .leaf_program import LeafExecutionProgram

# Bound the number of automatic replays, never expected gains or work.
DEFAULT_MODELING_TRIALS = 8


@dataclass(frozen=True, slots=True)
class MegaKernelFeasibilityProof:
    pipeline_sram_fits: bool
    l1_peak_bytes: int
    l1_budget_bytes: int
    ub_peak_bytes: int
    ub_budget_bytes: int
    double_buffered: bool
    parallelism_safe: bool
    active_parallelism: str
    respected_collective_boundaries: tuple[str, ...]
    varlen_seqlen_safe: bool
    supported_layouts: tuple[str, ...]
    eliminated_intermediate_hbm_bytes: int
    blocking_reasons: tuple[str, ...]
    pool_peaks: tuple[tuple[str, int, int], ...] = ()


class Bottleneck(StrEnum):
    CUBE = "cube"
    VECTOR_ALU = "vector_alu"
    VECTOR_SFU = "vector_sfu"
    VECTOR_REDUCE = "vector_reduce"
    VECTOR_SORT = "vector_sort"
    SIMT = "simt"
    HBM_READ = "hbm_read"
    HBM_WRITE = "hbm_write"
    HBM_TURNAROUND = "hbm_turnaround"
    HBM_SHARED = "hbm_shared"
    L2 = "l2"
    MTE1 = "mte1"
    MTE2 = "mte2"
    MTE3 = "mte3"
    MTE3_UB_L1 = "mte3_ub_l1"
    FIXPIPE = "fixpipe"
    ATOMIC = "atomic"
    SYNC = "sync"
    LAUNCH = "launch"
    HOST_DISPATCH = "host_dispatch"
    AICPU = "aicpu"
    HCCL = "hccl"
    MSO = "mso"
    CCU = "ccu"
    PCIE = "pcie"
    OFFLOAD_SSD = "offload_ssd"
    SCALAR = "scalar"
    UB = "ub"
    SERVICE_LATENCY = "service_latency"
    STREAM_WAIT_BUBBLE = "stream_wait_bubble"


@dataclass(frozen=True, slots=True)
class CriticalInterval:
    task_id: int
    start_ns: int
    end_ns: int
    resource: Bottleneck

    def __post_init__(self) -> None:
        if not isinstance(self.resource, Bottleneck) or not 0 <= self.start_ns < self.end_ns:
            raise ModelingError("invalid_modeling_critical_interval")


@dataclass(frozen=True, slots=True)
class BottleneckBreakdown:
    t_sim_ns: int
    intervals: tuple[CriticalInterval, ...]

    def __post_init__(self) -> None:
        cursor = 0
        for item in self.intervals:
            if item.start_ns != cursor:
                raise ModelingError("modeling_attribution_not_contiguous")
            cursor = item.end_ns
        if cursor != self.t_sim_ns:
            raise ModelingError("modeling_attribution_not_conserved")

    @property
    def by_resource_ns(self) -> tuple[tuple[Bottleneck, int], ...]:
        totals: Counter[Bottleneck] = Counter()
        for interval in self.intervals:
            totals[interval.resource] += interval.end_ns - interval.start_ns
        return tuple((row, totals[row]) for row in Bottleneck)


@dataclass(frozen=True, slots=True)
class GapBreakdown:
    capacity_ns: int
    dependency_ns: int
    contention_ns: int
    wait_ns: int

    def __post_init__(self) -> None:
        if min(self.capacity_ns, self.dependency_ns, self.contention_ns, self.wait_ns) < 0:
            raise ModelingError("modeling_negative_gap")

    @property
    def total_ns(self) -> int:
        return self.capacity_ns + self.dependency_ns + self.contention_ns + self.wait_ns


@dataclass(frozen=True, slots=True)
class ResourceBound:
    resource: ResourceKey
    hardware_ns: int
    installed_ns: int
    capacity_source: Literal["primitive", "engine", "software", "sku", "unproven"]
    upper_evidence_ref: str = ""

    @property
    def row_name(self) -> str:
        key = self.resource.value
        if key.startswith("hex."):
            return bytes.fromhex(key[4:]).decode("utf-8")
        return key

    def __post_init__(self) -> None:
        if (not 0 <= self.hardware_ns <= self.installed_ns
                or (self.capacity_source == "sku") != bool(self.upper_evidence_ref)
                or self.capacity_source in {"unproven", "software"} and self.hardware_ns):
            raise ModelingError("modeling_invalid_resource_bound")


@dataclass(frozen=True, slots=True)
class BoundSummary:
    t_sim_ns: int
    l_hw_global_ns: int
    l_arch_practical_ns: int
    gaps: GapBreakdown
    resources: tuple[ResourceBound, ...]
    farkas: FarkasCertificate
    critical_path_ns: int
    critical_task_ids: tuple[int, ...]
    realized_path_ns: int
    scope: Literal["fixed_issued_work", "fixed_engine_service"] = "fixed_issued_work"

    def __post_init__(self) -> None:
        installed = max((row.installed_ns for row in self.resources), default=0)
        if not (
            0 <= self.l_hw_global_ns <= installed <= self.l_arch_practical_ns <= self.t_sim_ns
            and self.farkas.lower_bound_ns == self.l_hw_global_ns
            and 0 <= self.critical_path_ns <= self.realized_path_ns <= self.t_sim_ns
            and max(installed, self.critical_path_ns) == self.l_arch_practical_ns
            and self.scope in {"fixed_issued_work", "fixed_engine_service"}
            and all(
                row.capacity_source == "software"
                or (row.capacity_source in {"sku", "unproven"}) == (self.scope == "fixed_issued_work")
                for row in self.resources
            )
        ):
            raise ModelingError("modeling_bound_order_invalid")
        realized = max(installed, self.realized_path_ns)
        if self.gaps != GapBreakdown(
            installed - self.l_hw_global_ns,
            self.l_arch_practical_ns - installed,
            realized - self.l_arch_practical_ns,
            self.t_sim_ns - realized,
        ):
            raise ModelingError("modeling_gap_not_conserved")


class OptimizationKind(StrEnum):
    ACL_GRAPH = "acl_graph"
    COMMUNICATION_MODE = "communication_mode"
    L2_WEIGHT_CACHE = "l2_weight_cache"
    AICPU = "aicpu"
    CORE_UTILIZATION = "core_utilization"
    LAYOUT = "layout"
    CAST = "cast"
    QUANTIZATION = "quantization"
    KV_COMPRESSION = "kv_compression"
    MLA_ABSORPTION = "mla_absorption"
    CROSS_HW_OFFLOAD = "cross_hw_offload"


@dataclass(frozen=True, slots=True)
class FusionOpportunity:
    kernel_ids: tuple[KernelId, ...]
    before_ns: int
    after_ns: int
    launches_saved: int
    difficulty: Literal["K1", "K2", "K3"]
    proof: MegaKernelFeasibilityProof

    def __post_init__(self) -> None:
        proof = self.proof
        if not (
            0 <= self.after_ns < self.before_ns and 0 < self.launches_saved < len(self.kernel_ids)
            and len(set(self.kernel_ids)) == len(self.kernel_ids)
            and self.difficulty in {"K1", "K2", "K3"} and proof.eliminated_intermediate_hbm_bytes > 0
            and proof.pipeline_sram_fits and proof.parallelism_safe and proof.varlen_seqlen_safe
            and 0 <= proof.l1_peak_bytes <= proof.l1_budget_bytes
            and 0 <= proof.ub_peak_bytes <= proof.ub_budget_bytes
            and all(0 <= used <= available for _, used, available in proof.pool_peaks)
            and not proof.blocking_reasons
        ):
            raise ModelingError("modeling_unproven_fusion")

    @property
    def delta_ms(self) -> float:
        return (self.before_ns - self.after_ns) / 1_000_000


@dataclass(frozen=True, slots=True)
class OptimizationOpportunity:
    kind: OptimizationKind
    kernel_ids: tuple[KernelId, ...]
    before_ns: int
    after_ns: int
    intervention: Literal["compiled_plan", "retile_mn", "hccl_aiv", "hccl_ccu_ms", "share_cast", "share_copy"] = "compiled_plan"

    def __post_init__(self) -> None:
        if not isinstance(self.kind, OptimizationKind) or not 0 <= self.after_ns < self.before_ns:
            raise ModelingError("modeling_unproven_optimization")

    @property
    def delta_ms(self) -> float:
        return (self.before_ns - self.after_ns) / 1_000_000


@dataclass(frozen=True, slots=True)
class ModelingReport:
    attribution: BottleneckBreakdown
    bounds: BoundSummary
    primitive_table_sha256: str
    fusion_opportunities: tuple[FusionOpportunity, ...] = ()
    optimization_opportunities: tuple[OptimizationOpportunity, ...] = ()
    fusion_candidates: int = 0
    fusion_evaluated: int = 0
    optimization_candidates: int = 0
    optimization_evaluated: int = 0
    physical_plan_sha256: str = ""
    origin_receipt_sha256: str = ""

    @property
    def t_sim_ns(self) -> int:
        return self.attribution.t_sim_ns

    def __post_init__(self) -> None:
        if not (
            len(self.fusion_opportunities) <= self.fusion_evaluated <= self.fusion_candidates
            and len(self.optimization_opportunities) <= self.optimization_evaluated <= self.optimization_candidates
        ):
            raise ModelingError("modeling_invalid_trial_counts")
        if (
            self.t_sim_ns != self.bounds.t_sim_ns
            or any(item.before_ns != self.t_sim_ns for item in self.fusion_opportunities)
            or any(item.before_ns != self.t_sim_ns for item in self.optimization_opportunities)
        ):
            raise ModelingError("modeling_report_scope_mismatch")


@dataclass(frozen=True, slots=True)
class FusedLeafProgram:
    producer: LeafExecutionProgram
    consumer: LeafExecutionProgram
    producer_port: PortName
    resident_bytes: int
    units: tuple[int, ...]
    l1_units: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.resident_bytes <= 0 or not self.units or min(self.units) < 0 or len(set(self.units)) != len(self.units):
            raise ModelingError("modeling_invalid_residency")
