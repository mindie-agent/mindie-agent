# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Finalized evaluation records for read-only projections."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from math import isfinite
from types import MappingProxyType
from typing import Generic, Literal, TypeVar

from mindie_agent.contracts.abi_invocation import AbiInvocationSpec
from mindie_agent.contracts.ir.types import AccuracyTier, DeploymentRole
from mindie_agent.contracts.stage_e_admission import (
    FiveTupleKey,
    ProvenanceTier,
    SimulationAdmissionMode,
)
from mindie_agent.sim.ir.bindings import CanonicalValueEncoder
from mindie_agent.sim.ir.total_values import JsonObject

from .bindings import (
    FabricTier,
    OccurrenceKey,
    ResolvedHardwareEnv,
    _validate_admission_commitment,
    cached_canonical_sha256,
)
from .feature_plan import CaptureSegmentKey, FeatureExecutionReceipt
from .leaf_linkage import CaptureAndCalibrationLineage, CaptureMode
from .leaf_program import ResourceWorkTerms
from .memory_ledger import RankKVPageLease, ResidentMemoryLedger
from .op_enums import KernelFamily
from .pipeline_schedule import KernelMicroarchTelemetry, KernelPipelineSchedule
from .subgraph_conservation import SubgraphConservationReceipt
from .total_values import EMPTY_SLOT, IntMetric, Metric, ScalarMetric, Slot, metric_v1_value

_IterationPlan = TypeVar("_IterationPlan", covariant=True)
_Event = TypeVar("_Event", covariant=True)
_UNOBSERVED_SCALAR: ScalarMetric = Metric.unobserved()
_UNOBSERVED_COUNT: IntMetric = Metric.unobserved()

ReceiptScope = Literal["model", "body", "subgraph"]
BoundType = Literal[
    "aic", "aiv", "aicpu", "hbm", "l2", "link", "host_dma", "launch", "overlap_wait", "zero_work"
]


@dataclass(frozen=True, slots=True)
class _EvaluatedKernelReceiptFields:
    occurrence_key: OccurrenceKey
    aclnn_symbol: str
    family: KernelFamily
    stream_id: int
    core_type: Literal["AIC", "AIV", "MIX", "HCCL", "AICPU", "LAUNCH"]
    start_us: float
    duration_us: float
    l_star_us: float
    gap_vs_l_star_us: float
    compute_ops: float
    hbm_read_bytes: int
    hbm_write_bytes: int
    hbm_total_bytes: int
    link_bytes: int
    mfu: float
    mbu: float
    link_util: float
    bound_type: BoundType
    exposed_us: float = 0.0
    gap_ratio: ScalarMetric = field(default_factory=Metric.unobserved)
    vector_ops: float = 0.0
    l2_hit_bytes: int = 0
    host_dma_bytes: int = 0
    fabric_tier: FabricTier | Literal["none"] = "none"
    vec_mfu: float = 0.0
    read_mbu: float = 0.0
    write_mbu: float = 0.0
    host_dma_util: float = 0.0
    roofline_efficiency: float = 0.0
    cv_overlap_ratio: float = 0.0
    active_feature_flags: tuple[str, ...] = ()
    capture_lineage: Slot[CaptureAndCalibrationLineage] = Slot()
    issued_work: Slot[ResourceWorkTerms] = Slot()
    useful_flops: float = 0.0
    traffic_basis: Literal["executed_leaf", "legacy_declared"] = "legacy_declared"
    l2_miss_bytes: IntMetric = field(default_factory=Metric.unobserved)
    implementation_id: str = ""
    start_ns: int = 0
    end_ns: int = 0
    duration_ns: int = 0
    exposed_ns: int = 0
    host_submit_ns: int = 0
    descriptor_issue_ns: int = 0
    capture_segment_key: Slot[CaptureSegmentKey] = Slot()
    microarch: Slot[KernelMicroarchTelemetry] = Slot()
    pipeline_schedule: Slot[KernelPipelineSchedule] = Slot()
    native_accel_used: bool = False
    native_disabled_reason: str = ""
    abi_invocation: Slot[AbiInvocationSpec] = Slot()


@dataclass(frozen=True, slots=True, init=False)
class EvaluatedKernelReceipt(_EvaluatedKernelReceiptFields):

    def __init__(
        self,
        occurrence_key: OccurrenceKey,
        aclnn_symbol: str,
        family: KernelFamily,
        stream_id: int,
        core_type: Literal['AIC', 'AIV', 'MIX', 'HCCL', 'AICPU', 'LAUNCH'],
        start_us: float,
        duration_us: float,
        l_star_us: float,
        gap_vs_l_star_us: float,
        compute_ops: float,
        hbm_read_bytes: int,
        hbm_write_bytes: int,
        hbm_total_bytes: int,
        link_bytes: int,
        mfu: float,
        mbu: float,
        link_util: float,
        bound_type: BoundType,
        exposed_us: float = 0.0,
        gap_ratio: ScalarMetric = _UNOBSERVED_SCALAR,
        vector_ops: float = 0.0,
        l2_hit_bytes: int = 0,
        host_dma_bytes: int = 0,
        fabric_tier: FabricTier | Literal['none'] = 'none',
        vec_mfu: float = 0.0,
        read_mbu: float = 0.0,
        write_mbu: float = 0.0,
        host_dma_util: float = 0.0,
        roofline_efficiency: float = 0.0,
        cv_overlap_ratio: float = 0.0,
        active_feature_flags: Iterable[str] = (),
        capture_lineage: Slot[CaptureAndCalibrationLineage] = EMPTY_SLOT,
        issued_work: Slot[ResourceWorkTerms] = EMPTY_SLOT,
        useful_flops: float = 0.0,
        traffic_basis: Literal['executed_leaf', 'legacy_declared'] = 'legacy_declared',
        l2_miss_bytes: IntMetric = _UNOBSERVED_COUNT,
        implementation_id: str = '',
        start_ns: int = 0,
        end_ns: int = 0,
        duration_ns: int = 0,
        exposed_ns: int = 0,
        host_submit_ns: int = 0,
        descriptor_issue_ns: int = 0,
        capture_segment_key: Slot[CaptureSegmentKey] = EMPTY_SLOT,
        microarch: Slot[KernelMicroarchTelemetry] = EMPTY_SLOT,
        pipeline_schedule: Slot[KernelPipelineSchedule] = EMPTY_SLOT,
        native_accel_used: bool = False,
        native_disabled_reason: str = '',
        abi_invocation: Slot[AbiInvocationSpec] = EMPTY_SLOT,
    ) -> None:
        _EvaluatedKernelReceiptFields.__init__(
            self,
            occurrence_key=occurrence_key,
            aclnn_symbol=aclnn_symbol,
            family=family,
            stream_id=stream_id,
            core_type=core_type,
            start_us=start_us,
            duration_us=duration_us,
            l_star_us=l_star_us,
            gap_vs_l_star_us=gap_vs_l_star_us,
            compute_ops=compute_ops,
            hbm_read_bytes=hbm_read_bytes,
            hbm_write_bytes=hbm_write_bytes,
            hbm_total_bytes=hbm_total_bytes,
            link_bytes=link_bytes,
            mfu=mfu,
            mbu=mbu,
            link_util=link_util,
            bound_type=bound_type,
            exposed_us=exposed_us,
            gap_ratio=gap_ratio,
            vector_ops=vector_ops,
            l2_hit_bytes=l2_hit_bytes,
            host_dma_bytes=host_dma_bytes,
            fabric_tier=fabric_tier,
            vec_mfu=vec_mfu,
            read_mbu=read_mbu,
            write_mbu=write_mbu,
            host_dma_util=host_dma_util,
            roofline_efficiency=roofline_efficiency,
            cv_overlap_ratio=cv_overlap_ratio,
            active_feature_flags=tuple(sorted(set(active_feature_flags))),
            capture_lineage=capture_lineage,
            issued_work=issued_work,
            useful_flops=useful_flops,
            traffic_basis=traffic_basis,
            l2_miss_bytes=l2_miss_bytes,
            implementation_id=implementation_id,
            start_ns=start_ns,
            end_ns=end_ns,
            duration_ns=duration_ns,
            exposed_ns=exposed_ns,
            host_submit_ns=host_submit_ns,
            descriptor_issue_ns=descriptor_issue_ns,
            capture_segment_key=capture_segment_key,
            microarch=microarch,
            pipeline_schedule=pipeline_schedule,
            native_accel_used=native_accel_used,
            native_disabled_reason=native_disabled_reason,
            abi_invocation=abi_invocation,
        )
        self.__post_init__()

    def __post_init__(self) -> None:
        values = (
            self.start_us, self.duration_us, self.l_star_us, self.gap_vs_l_star_us,
            self.compute_ops, self.useful_flops, self.vector_ops, self.hbm_read_bytes, self.hbm_write_bytes,
            self.l2_hit_bytes, self.link_bytes, self.host_dma_bytes, self.exposed_us,
            self.mfu, self.mbu, self.vec_mfu, self.read_mbu, self.write_mbu,
            self.link_util, self.host_dma_util, self.roofline_efficiency, self.cv_overlap_ratio,
        )
        if not all(map(isfinite, values)) or min(values) < 0:
            raise ValueError("kernel_receipt_invalid_metric")
        misses = self.l2_miss_bytes
        if misses.status == "present" and (type(misses.value) is not int or misses.value < 0):
            raise ValueError("kernel_receipt_invalid_l2_miss_bytes")
        if self.hbm_total_bytes != self.hbm_read_bytes + self.hbm_write_bytes:
            raise ValueError("kernel_receipt_hbm_bytes_mismatch")
        if self.l_star_us > self.duration_us + 1e-6 or self.exposed_us > self.duration_us + 1e-6:
            raise ValueError("kernel_receipt_time_exceeds_duration")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "abi_invocation": encode(self.abi_invocation),
            "aclnn_symbol": encode(self.aclnn_symbol),
            "active_feature_flags": encode(self.active_feature_flags),
            "bound_type": encode(self.bound_type),
            "capture_lineage": encode(self.capture_lineage),
            "capture_segment_key": encode(self.capture_segment_key),
            "compute_ops": encode(self.compute_ops),
            "core_type": encode(self.core_type),
            "cv_overlap_ratio": encode(self.cv_overlap_ratio),
            "descriptor_issue_ns": encode(self.descriptor_issue_ns),
            "duration_ns": encode(self.duration_ns),
            "duration_us": encode(self.duration_us),
            "end_ns": encode(self.end_ns),
            "exposed_ns": encode(self.exposed_ns),
            "exposed_us": encode(self.exposed_us),
            "fabric_tier": encode(self.fabric_tier),
            "family": encode(self.family),
            "gap_ratio": metric_v1_value(self.gap_ratio),
            "gap_vs_l_star_us": encode(self.gap_vs_l_star_us),
            "hbm_read_bytes": encode(self.hbm_read_bytes),
            "hbm_total_bytes": encode(self.hbm_total_bytes),
            "hbm_write_bytes": encode(self.hbm_write_bytes),
            "host_dma_bytes": encode(self.host_dma_bytes),
            "host_dma_util": encode(self.host_dma_util),
            "host_submit_ns": encode(self.host_submit_ns),
            "implementation_id": encode(self.implementation_id),
            "issued_work": encode(self.issued_work),
            "l2_hit_bytes": encode(self.l2_hit_bytes),
            "l2_miss_bytes": metric_v1_value(self.l2_miss_bytes),
            "l_star_us": encode(self.l_star_us),
            "link_bytes": encode(self.link_bytes),
            "link_util": encode(self.link_util),
            "mbu": encode(self.mbu),
            "mfu": encode(self.mfu),
            "microarch": encode(self.microarch),
            "native_accel_used": encode(self.native_accel_used),
            "native_disabled_reason": encode(self.native_disabled_reason),
            "occurrence_key": encode(self.occurrence_key),
            "pipeline_schedule": encode(self.pipeline_schedule),
            "read_mbu": encode(self.read_mbu),
            "roofline_efficiency": encode(self.roofline_efficiency),
            "start_ns": encode(self.start_ns),
            "start_us": encode(self.start_us),
            "stream_id": encode(self.stream_id),
            "traffic_basis": encode(self.traffic_basis),
            "useful_flops": encode(self.useful_flops),
            "vec_mfu": encode(self.vec_mfu),
            "vector_ops": encode(self.vector_ops),
            "write_mbu": encode(self.write_mbu),
        }


@dataclass(frozen=True, slots=True)
class MemoryCapacityReceipt:
    installed_hbm_bytes: int
    usable_hbm_budget_bytes: int
    weights_bytes: int
    kv_cache_bytes: int
    recurrent_and_spec_state_bytes: int
    workspace_bytes: int
    total_used_bytes: int
    headroom_bytes: int
    fits_hbm: bool
    persistent_buffers_bytes: int = 0
    engram_host_dram_bytes: int = 0
    offload_host_dram_bytes: int = 0
    offload_ssd_bytes: int = 0
    ledger: Slot[ResidentMemoryLedger] = Slot()
    comm_buffer_bytes: int = 0
    allocator_fragmentation_bytes: int = 0
    load_peak_hbm_bytes: int = 0

    def __post_init__(self) -> None:
        if self.total_used_bytes != sum((self.weights_bytes, self.kv_cache_bytes,
                                        self.recurrent_and_spec_state_bytes, self.workspace_bytes,
                                        self.persistent_buffers_bytes)):
            raise ValueError("memory_capacity_bytes_mismatch")
        if self.headroom_bytes != self.usable_hbm_budget_bytes - self.total_used_bytes:
            raise ValueError("memory_capacity_headroom_mismatch")
        if self.fits_hbm != (self.headroom_bytes >= 0 and self.load_peak_hbm_bytes <= self.usable_hbm_budget_bytes):
            raise ValueError("memory_capacity_admission_mismatch")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "allocator_fragmentation_bytes": encode(self.allocator_fragmentation_bytes),
            "comm_buffer_bytes": encode(self.comm_buffer_bytes),
            "engram_host_dram_bytes": encode(self.engram_host_dram_bytes),
            "fits_hbm": encode(self.fits_hbm),
            "headroom_bytes": encode(self.headroom_bytes),
            "installed_hbm_bytes": encode(self.installed_hbm_bytes),
            "kv_cache_bytes": encode(self.kv_cache_bytes),
            "ledger": encode(self.ledger),
            "load_peak_hbm_bytes": encode(self.load_peak_hbm_bytes),
            "offload_host_dram_bytes": encode(self.offload_host_dram_bytes),
            "offload_ssd_bytes": encode(self.offload_ssd_bytes),
            "persistent_buffers_bytes": encode(self.persistent_buffers_bytes),
            "recurrent_and_spec_state_bytes": encode(self.recurrent_and_spec_state_bytes),
            "total_used_bytes": encode(self.total_used_bytes),
            "usable_hbm_budget_bytes": encode(self.usable_hbm_budget_bytes),
            "weights_bytes": encode(self.weights_bytes),
            "workspace_bytes": encode(self.workspace_bytes),
        }


MemoryCapacityRole = Literal["prefill", "decode", "colocated"]
_MEMORY_ROLES_BY_MODE: Mapping[DeploymentRole | Literal["pd_disaggregated"], tuple[MemoryCapacityRole, ...]] = MappingProxyType({
    "colocated": ("colocated",),
    "pd_prefill": ("prefill",),
    "pd_decode": ("decode",),
    "pd_disaggregated": ("prefill", "decode"),
})


@dataclass(frozen=True, slots=True)
class RoleMemoryCapacityReceipt:
    """The evaluated HBM capacity payload for one active deployment role."""

    role: MemoryCapacityRole
    receipt: MemoryCapacityReceipt

    def __post_init__(self) -> None:
        if self.role not in ("prefill", "decode", "colocated"):
            raise ValueError(f"unknown_memory_capacity_role:{self.role}")
        if not isinstance(self.receipt, MemoryCapacityReceipt) or not (
            self.receipt.installed_hbm_bytes > 0
            and 0 <= self.receipt.usable_hbm_budget_bytes <= self.receipt.installed_hbm_bytes
        ):
            raise ValueError(f"missing_or_invalid_role_memory_capacity:{self.role}")


def role_memory_capacity_receipts(
    mode: DeploymentRole | Literal["pd_disaggregated"],
    *,
    colocated: Slot[MemoryCapacityReceipt] = EMPTY_SLOT,
    prefill: Slot[MemoryCapacityReceipt] = EMPTY_SLOT,
    decode: Slot[MemoryCapacityReceipt] = EMPTY_SLOT,
) -> tuple[RoleMemoryCapacityReceipt, ...]:
    """Require one evaluated capacity payload for each active role in mode order."""
    expected = _MEMORY_ROLES_BY_MODE.get(mode)
    if expected is None:
        raise ValueError(f"unknown_memory_capacity_deployment_mode:{mode}")
    candidates: tuple[tuple[MemoryCapacityRole, Slot[MemoryCapacityReceipt]], ...] = (
        ("colocated", colocated), ("prefill", prefill), ("decode", decode),
    )
    receipts = tuple(RoleMemoryCapacityReceipt(role, receipt.value) for role, receipt in candidates if receipt.present)
    actual = tuple(item.role for item in receipts)
    if actual != expected:
        raise ValueError(f"memory_capacity_roles_mismatch:{mode}:{actual}!={expected}")
    return receipts


@dataclass(frozen=True, slots=True)
class PerDieSummaryMetrics:
    die_rank: int
    active_span_us: float                  # interval union of kernels on this die
    bubble_ratio: float                    # 1 - active_span_us / step_span_us
    step_mfu: float                        # wall-clock Cube MFU
    step_vec_mfu: float                    # wall-clock Vector MFU
    step_read_mbu: float
    step_write_mbu: float
    step_mbu: float                        # wall-clock coupled HBM MBU
    active_mfu: float                      # conditional Cube MFU (step_mfu / (1 - bubble_ratio))
    active_mbu: float                      # conditional HBM MBU (step_mbu / (1 - bubble_ratio))

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "active_mbu": encode(self.active_mbu),
            "active_mfu": encode(self.active_mfu),
            "active_span_us": encode(self.active_span_us),
            "bubble_ratio": encode(self.bubble_ratio),
            "die_rank": encode(self.die_rank),
            "step_mbu": encode(self.step_mbu),
            "step_mfu": encode(self.step_mfu),
            "step_read_mbu": encode(self.step_read_mbu),
            "step_vec_mfu": encode(self.step_vec_mfu),
            "step_write_mbu": encode(self.step_write_mbu),
        }

@dataclass(frozen=True, slots=True)
class ObsWallTiming:
    """The step wall and its contained forward span on one integer-ns clock."""

    s_ns: int
    a_ns: int
    b_ns: int
    w_ns: int
    host_dispatch_work_exposed_ns: int
    stars_uncovered_issue_ns: int
    stream_sync_edges_ns: int
    d2h_barriers_ns: int
    uncovered_gap_ns: int
    host_dispatch_work_ns: int
    stars_issue_service_ns: int
    stream_sync_service_ns: int
    d2h_barrier_service_ns: int

    def __post_init__(self) -> None:
        exposed = (self.host_dispatch_work_exposed_ns, self.stars_uncovered_issue_ns,
                   self.stream_sync_edges_ns, self.d2h_barriers_ns)
        service = (self.host_dispatch_work_ns, self.stars_issue_service_ns,
                   self.stream_sync_service_ns, self.d2h_barrier_service_ns)
        if any(type(value) is not int for value in (
            self.s_ns, self.a_ns, self.b_ns, self.w_ns, self.uncovered_gap_ns, *exposed, *service
        )):
            raise ValueError("obs_wall_requires_integer_ns")
        if not 0 <= self.s_ns <= self.a_ns <= self.b_ns <= self.w_ns:
            raise ValueError("obs_wall_forward_outside_wall")
        if (min(self.uncovered_gap_ns, *exposed) < 0
                or sum(exposed) + self.uncovered_gap_ns != self.wall_ns - self.forward_ns
                or any(part > total for part, total in zip(exposed, service, strict=True))):
            raise ValueError("obs_wall_complement_does_not_conserve_span")

    @property
    def wall_ns(self) -> int:
        return self.w_ns - self.s_ns

    @property
    def forward_ns(self) -> int:
        return self.b_ns - self.a_ns

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "s_ns": encode(self.s_ns), "a_ns": encode(self.a_ns),
            "b_ns": encode(self.b_ns), "w_ns": encode(self.w_ns),
            "host_dispatch_work_exposed_ns": encode(self.host_dispatch_work_exposed_ns),
            "stars_uncovered_issue_ns": encode(self.stars_uncovered_issue_ns),
            "stream_sync_edges_ns": encode(self.stream_sync_edges_ns),
            "d2h_barriers_ns": encode(self.d2h_barriers_ns),
            "uncovered_gap_ns": encode(self.uncovered_gap_ns),
            "host_dispatch_work_ns": encode(self.host_dispatch_work_ns),
            "stars_issue_service_ns": encode(self.stars_issue_service_ns),
            "stream_sync_service_ns": encode(self.stream_sync_service_ns),
            "d2h_barrier_service_ns": encode(self.d2h_barrier_service_ns),
        }

    wire_fields = canonical_fields


@dataclass(frozen=True, slots=True)
class StepSummaryMetrics:
    step_span_us: float
    l_star_step_us: float
    overlap_efficiency: float
    mfu: float
    mbu: float
    link_util: float
    effective_tokens_per_step: float
    tpot_ms: ScalarMetric
    ttft_ms: ScalarMetric
    goodput_prefill_tps_per_die: float
    goodput_decode_tps_per_die: float
    active_span_us: float = 0.0
    bubble_ratio: float = 0.0
    l_star_resource_cut_us: float = 0.0
    l_star_critical_path_us: float = 0.0
    vec_mfu: float = 0.0
    read_mbu: float = 0.0
    write_mbu: float = 0.0
    active_mbu: float = 0.0
    active_mfu: float = 0.0
    peak_die_mfu: float = 0.0
    peak_die_mbu: float = 0.0
    exposed_cube_us: float = 0.0
    exposed_vector_us: float = 0.0
    exposed_hbm_us: float = 0.0
    exposed_comm_us: float = 0.0
    per_die: tuple[PerDieSummaryMetrics, ...] = ()
    host_dispatch_work_us: float = 0.0
    exposed_host_bubble_us: float = 0.0
    step_span_ns: int = 0
    idle_or_wait_ns: int = 0
    step_conservation_err_ns: int = 0
    exposed_aicpu_us: float = 0.0
    allocated_dies: int = 0
    used_dies: int = 0
    goodput_cluster_tps: float = 0.0
    goodput_tps_per_allocated_die: float = 0.0
    goodput_tps_per_used_die: float = 0.0
    goodput_tps_per_node: float = 0.0
    decode_only_tps_per_decode_die: float = 0.0
    qps: float = 0.0
    hbm_util_of_usable_pct: float = 0.0
    hbm_util_of_capacity_pct: float = 0.0
    tail_status: Literal["pass", "fail", "unconstrained", "unresolved_tail"] = "unconstrained"
    native_op_count: int = 0
    python_continuation_count: int = 0
    native_disabled_reasons: tuple[str, ...] = ()
    rebalance_step_spike_ms: float = 0.0
    obs_wall: Slot[ObsWallTiming] = EMPTY_SLOT

    def __post_init__(self) -> None:
        values = (
            self.step_span_us, self.l_star_step_us, self.overlap_efficiency,
            self.mfu, self.mbu, self.link_util, self.effective_tokens_per_step,
            self.goodput_prefill_tps_per_die, self.goodput_decode_tps_per_die,
            self.host_dispatch_work_us, self.exposed_host_bubble_us,
        )
        if any(not isfinite(value) or value < 0 for value in values):
            raise ValueError("step_summary_invalid_metric")
        if self.l_star_step_us > self.step_span_us + 1e-6:
            raise ValueError("step_summary_lower_bound_exceeds_span")
        # Existing receipts provide only the microsecond fields.
        if self.step_span_ns or self.idle_or_wait_ns or self.step_conservation_err_ns or self.exposed_aicpu_us:
            exposed_us = (
                self.exposed_cube_us, self.exposed_vector_us, self.exposed_hbm_us,
                self.exposed_comm_us, self.exposed_aicpu_us, self.exposed_host_bubble_us,
            )
            exposed_ns = sum(round(duration * 1000) for duration in exposed_us)
            if self.step_conservation_err_ns or exposed_ns + self.idle_or_wait_ns != self.step_span_ns:
                raise ValueError("step_summary_exposed_time_does_not_conserve_span")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "active_mbu": encode(self.active_mbu),
            "active_mfu": encode(self.active_mfu),
            "active_span_us": encode(self.active_span_us),
            "allocated_dies": encode(self.allocated_dies),
            "bubble_ratio": encode(self.bubble_ratio),
            "decode_only_tps_per_decode_die": encode(self.decode_only_tps_per_decode_die),
            "effective_tokens_per_step": encode(self.effective_tokens_per_step),
            "exposed_aicpu_us": encode(self.exposed_aicpu_us),
            "exposed_comm_us": encode(self.exposed_comm_us),
            "exposed_cube_us": encode(self.exposed_cube_us),
            "exposed_hbm_us": encode(self.exposed_hbm_us),
            "exposed_host_bubble_us": encode(self.exposed_host_bubble_us),
            "exposed_vector_us": encode(self.exposed_vector_us),
            "goodput_cluster_tps": encode(self.goodput_cluster_tps),
            "goodput_decode_tps_per_die": encode(self.goodput_decode_tps_per_die),
            "goodput_prefill_tps_per_die": encode(self.goodput_prefill_tps_per_die),
            "goodput_tps_per_allocated_die": encode(self.goodput_tps_per_allocated_die),
            "goodput_tps_per_node": encode(self.goodput_tps_per_node),
            "goodput_tps_per_used_die": encode(self.goodput_tps_per_used_die),
            "hbm_util_of_capacity_pct": encode(self.hbm_util_of_capacity_pct),
            "hbm_util_of_usable_pct": encode(self.hbm_util_of_usable_pct),
            "host_dispatch_work_us": encode(self.host_dispatch_work_us),
            "idle_or_wait_ns": encode(self.idle_or_wait_ns),
            "l_star_critical_path_us": encode(self.l_star_critical_path_us),
            "l_star_resource_cut_us": encode(self.l_star_resource_cut_us),
            "l_star_step_us": encode(self.l_star_step_us),
            "link_util": encode(self.link_util),
            "mbu": encode(self.mbu),
            "mfu": encode(self.mfu),
            "native_disabled_reasons": encode(self.native_disabled_reasons),
            "native_op_count": encode(self.native_op_count),
            "obs_wall": encode(self.obs_wall),
            "overlap_efficiency": encode(self.overlap_efficiency),
            "peak_die_mbu": encode(self.peak_die_mbu),
            "peak_die_mfu": encode(self.peak_die_mfu),
            "per_die": encode(self.per_die),
            "python_continuation_count": encode(self.python_continuation_count),
            "qps": encode(self.qps),
            "read_mbu": encode(self.read_mbu),
            "rebalance_step_spike_ms": encode(self.rebalance_step_spike_ms),
            "step_conservation_err_ns": encode(self.step_conservation_err_ns),
            "step_span_ns": encode(self.step_span_ns),
            "step_span_us": encode(self.step_span_us),
            "tail_status": encode(self.tail_status),
            "tpot_ms": metric_v1_value(self.tpot_ms),
            "ttft_ms": metric_v1_value(self.ttft_ms),
            "used_dies": encode(self.used_dies),
            "vec_mfu": encode(self.vec_mfu),
            "write_mbu": encode(self.write_mbu),
        }



@dataclass(frozen=True, slots=True)
class StepCaptureSummary:
    """Step-wide capture selection and host work for mutable ACLGraph tasks."""

    capture_mode: CaptureMode = "eager"
    capture_bucket: Slot[int] = Slot()
    mutable_task_updates: int = 0
    graph_task_update_us: float = 0.0
    graph_replay_count: int = 0
    fallback_reason: Slot[str] = Slot()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "capture_bucket": encode(self.capture_bucket),
            "capture_mode": encode(self.capture_mode),
            "fallback_reason": encode(self.fallback_reason),
            "graph_replay_count": encode(self.graph_replay_count),
            "graph_task_update_us": encode(self.graph_task_update_us),
            "mutable_task_updates": encode(self.mutable_task_updates),
        }


@dataclass(frozen=True, slots=True)
class EvaluatedOriginReceipt:
    physical_plan_sha256: str
    hardware_env: ResolvedHardwareEnv
    scope: ReceiptScope
    kernels: tuple[EvaluatedKernelReceipt, ...]
    memory: MemoryCapacityReceipt
    summary: StepSummaryMetrics
    dual_cert_bound_us: ScalarMetric
    step_capture_summary: Slot[StepCaptureSummary] = Slot()
    feature_receipt: Slot[FeatureExecutionReceipt] = Slot()
    resolved_deployment_sha256: str = ""
    workload_binding_sha256: str = ""
    layer_occurrence_deltas: tuple[LayerOccurrenceDelta, ...] = ()
    stream_sync_edges: tuple[StepStreamSyncEdge, ...] = ()
    non_kernel_ledger: Slot[NonKernelRecordLedger] = Slot()
    accuracy_verdict: Slot[AccuracyGateVerdict] = Slot()
    schema_version: Literal["sim.origin_receipt/1"] = field(init=False, default="sim.origin_receipt/1")
    admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
    provenance_tier: ProvenanceTier = ProvenanceTier.UNCERTIFIED_STRUCTURAL_PROBE
    five_tuple_key: Slot[FiveTupleKey] = EMPTY_SLOT
    scope_sha256: str = ""
    ledger_sha256: str = ""
    subgraph_conservation: Slot[SubgraphConservationReceipt] = EMPTY_SLOT

    def __post_init__(self) -> None:
        _validate_admission_commitment(
            self.admission_mode, self.provenance_tier, self.five_tuple_key, self.scope_sha256, self.ledger_sha256,
        )

    @property
    def receipt_sha256(self) -> str:
        return cached_canonical_sha256(self)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "accuracy_verdict": encode(self.accuracy_verdict),
            "dual_cert_bound_us": metric_v1_value(self.dual_cert_bound_us),
            "feature_receipt": encode(self.feature_receipt),
            "hardware_env": encode(self.hardware_env),
            "kernels": encode(self.kernels),
            "layer_occurrence_deltas": encode(self.layer_occurrence_deltas),
            "memory": encode(self.memory),
            "non_kernel_ledger": encode(self.non_kernel_ledger),
            "physical_plan_sha256": encode(self.physical_plan_sha256),
            "resolved_deployment_sha256": encode(self.resolved_deployment_sha256),
            "schema_version": encode(self.schema_version),
            "scope": encode(self.scope),
            "step_capture_summary": encode(self.step_capture_summary),
            "stream_sync_edges": encode(self.stream_sync_edges),
            "summary": encode(self.summary),
            "workload_binding_sha256": encode(self.workload_binding_sha256),
            "admission_mode": encode(self.admission_mode),
            "provenance_tier": encode(self.provenance_tier),
            "five_tuple_key": encode(self.five_tuple_key),
            "scope_sha256": encode(self.scope_sha256),
            "ledger_sha256": encode(self.ledger_sha256),
            "subgraph_conservation": encode(self.subgraph_conservation),
        }


@dataclass(frozen=True, slots=True)
class CohortIterationPlan(Generic[_IterationPlan]):
    """Canonically frozen in sim/ir/origin_receipt.py (B0a) and re-exported by sim/hub/spine.py."""

    pool_id: str
    instance_id: int
    plans_by_replica: tuple[tuple[int, _IterationPlan], ...]
    die_map: tuple[tuple[int, int], ...]            # (local_rank, global_physical_die_id)
    chunk_id: int = 0
    pp_microbatch_id: int = 0
    overlap_cohort_id: int = 0
    state_version: int = 0
    workload_binding_sha256: str = ""


@dataclass(frozen=True, slots=True)
class MemoryBindings:
    placement_sha256: str
    cache_state_sha256: str
    kv_page_leases: tuple[RankKVPageLease, ...] = ()
    recurrent_snapshot_bytes_by_die: tuple[tuple[int, int], ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "cache_state_sha256": encode(self.cache_state_sha256),
            "kv_page_leases": encode(self.kv_page_leases),
            "placement_sha256": encode(self.placement_sha256),
            "recurrent_snapshot_bytes_by_die": encode(self.recurrent_snapshot_bytes_by_die),
        }


@dataclass(frozen=True, slots=True)
class RequestCommit(Generic[_Event]):
    request_id: str
    event: _Event

    def __iter__(self) -> Iterator[str | _Event]:
        yield self.request_id
        yield self.event


@dataclass(frozen=True, slots=True)
class IterationEvents(Generic[_Event]):
    replica_completions: tuple[tuple[int, _Event], ...]
    request_commits: tuple[RequestCommit[_Event], ...]
    rank_device_complete: tuple[tuple[int, _Event], ...]
    stage_p2p_events: tuple[tuple[int, _Event], ...]
    origin_receipt_sha256: str = ""


@dataclass(frozen=True, slots=True)
class StepStreamSyncEdge:
    edge_id: int
    sync_kind: Literal["STARS_EventSync", "NotifyRecord_Wait", "AICPUToDevice", "Barrier"]
    src_die: int
    src_stream: str
    src_occurrence_key: tuple[int, int, int, str]
    src_ts_ns: int
    dst_die: int
    dst_stream: str
    dst_occurrence_key: tuple[int, int, int, str]
    dst_ts_ns: int
    capture_segment_key: Slot[CaptureSegmentKey] = Slot()

    @property
    def capture_segment_id(self) -> str:
        return self.capture_segment_key.value.stable_id if self.capture_segment_key.present else ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "capture_segment_key": encode(self.capture_segment_key),
            "dst_die": encode(self.dst_die),
            "dst_occurrence_key": encode(self.dst_occurrence_key),
            "dst_stream": encode(self.dst_stream),
            "dst_ts_ns": encode(self.dst_ts_ns),
            "edge_id": encode(self.edge_id),
            "src_die": encode(self.src_die),
            "src_occurrence_key": encode(self.src_occurrence_key),
            "src_stream": encode(self.src_stream),
            "src_ts_ns": encode(self.src_ts_ns),
            "sync_kind": encode(self.sync_kind),
        }


@dataclass(frozen=True, slots=True)
class LayerOccurrenceDelta:
    layer_index: int
    archetype_layer_index: int
    duration_delta_ns: int
    hbm_bytes_delta: int
    reason: str

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "archetype_layer_index": encode(self.archetype_layer_index),
            "duration_delta_ns": encode(self.duration_delta_ns),
            "hbm_bytes_delta": encode(self.hbm_bytes_delta),
            "layer_index": encode(self.layer_index),
            "reason": encode(self.reason),
        }


@dataclass(frozen=True, slots=True)
class NonKernelRecord:
    """Full causal identity key for SDMA, HCCL wrappers, 0-us EVENT_WAIT, & unknown CANN ops."""

    record_kind: Literal["sdma", "hccl_wrapper", "event_wait", "unknown_cann_op"]
    op_or_event_name: str
    capture_window_id: str
    rank: int
    device_id: int
    stream_id: int
    task_id: int
    event_gen: int
    parent_edge_id: str
    start_ns: int
    duration_ns: int
    join_status: Literal["matched", "ambiguous", "unmatched"] = "matched"

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "capture_window_id": encode(self.capture_window_id),
            "device_id": encode(self.device_id),
            "duration_ns": encode(self.duration_ns),
            "event_gen": encode(self.event_gen),
            "join_status": encode(self.join_status),
            "op_or_event_name": encode(self.op_or_event_name),
            "parent_edge_id": encode(self.parent_edge_id),
            "rank": encode(self.rank),
            "record_kind": encode(self.record_kind),
            "start_ns": encode(self.start_ns),
            "stream_id": encode(self.stream_id),
            "task_id": encode(self.task_id),
        }


@dataclass(frozen=True, slots=True)
class NonKernelRecordLedger:
    records: tuple[NonKernelRecord, ...] = ()
    schema_version: Literal["sim.non_kernel_ledger/2"] = field(
        init=False, default="sim.non_kernel_ledger/2"
    )

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "records": encode(self.records),
            "schema_version": encode(self.schema_version),
        }


@dataclass(frozen=True, slots=True)
class AccuracyGateVerdict:
    """Codifies the Three-Tier 2% / 6% / 12% Accuracy Law."""

    tier: AccuracyTier
    threshold_pct: Literal[2, 6, 12]
    measured_mape_pct: ScalarMetric
    kendall_tau: ScalarMetric = field(default_factory=Metric.unobserved)
    passed: bool = False
    status: Slot[Literal["unmeasurable"]] = Slot()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "kendall_tau": metric_v1_value(self.kendall_tau),
            "measured_mape_pct": metric_v1_value(self.measured_mape_pct),
            "passed": encode(self.passed),
            "status": encode(self.status),
            "threshold_pct": encode(self.threshold_pct),
            "tier": encode(self.tier),
        }


@dataclass(frozen=True, slots=True)
class RepresentativeDetailRef:
    """Seals evaluated-origin lineage for read-only Excel/HTML/Trace rendering (zero re-evaluation!)."""

    origin_receipt_sha256: str
    role: DeploymentRole
    iteration_index: int
    rank: int
    occurrence_key: str

    def wire_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "origin_receipt_sha256": encode(self.origin_receipt_sha256),
            "role": encode(self.role),
            "iteration_index": encode(self.iteration_index),
            "rank": encode(self.rank),
            "occurrence_key": encode(self.occurrence_key),
        }
