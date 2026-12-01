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

from dataclasses import dataclass, field
from math import isfinite
from typing import Literal

from .bindings import FabricTier, OccurrenceKey, ResolvedHardwareEnv, cached_canonical_sha256
from .feature_plan import FeatureExecutionReceipt
from .leaf_linkage import CaptureAndCalibrationLineage, CaptureMode
from .leaf_program import ResourceWorkTerms
from .memory_ledger import ResidentMemoryLedger

ReceiptScope = Literal["model", "body", "subgraph"]
BoundType = Literal[
    "aic", "aiv", "hbm", "l2", "link", "host_dma", "launch", "overlap_wait", "zero_work"
]


@dataclass(frozen=True, slots=True)
class EvaluatedKernelReceipt:
    occurrence_key: OccurrenceKey
    aclnn_symbol: str
    family: str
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
    gap_ratio: float | None = None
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
    active_feature_flags: frozenset[str] = frozenset()
    capture_lineage: CaptureAndCalibrationLineage | None = None
    issued_work: ResourceWorkTerms | None = None
    useful_flops: float = 0.0
    traffic_basis: Literal["executed_leaf", "legacy_declared"] = "legacy_declared"

    def __post_init__(self) -> None:
        values = (
            self.start_us, self.duration_us, self.l_star_us, self.gap_vs_l_star_us,
            self.compute_ops, self.useful_flops, self.vector_ops, self.hbm_read_bytes, self.hbm_write_bytes,
            self.l2_hit_bytes, self.link_bytes, self.host_dma_bytes, self.exposed_us,
            self.mfu, self.mbu, self.vec_mfu, self.read_mbu, self.write_mbu,
            self.link_util, self.host_dma_util, self.roofline_efficiency, self.cv_overlap_ratio,
        )
        if any(not isfinite(value) or value < 0 for value in values):
            raise ValueError("kernel_receipt_invalid_metric")
        if self.hbm_total_bytes != self.hbm_read_bytes + self.hbm_write_bytes:
            raise ValueError("kernel_receipt_hbm_bytes_mismatch")
        if self.l_star_us > self.duration_us + 1e-6 or self.exposed_us > self.duration_us + 1e-6:
            raise ValueError("kernel_receipt_time_exceeds_duration")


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
    ledger: ResidentMemoryLedger | None = None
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

@dataclass(frozen=True, slots=True)
class StepSummaryMetrics:
    step_span_us: float
    l_star_step_us: float
    overlap_efficiency: float
    mfu: float
    mbu: float
    link_util: float
    effective_tokens_per_step: float
    tpot_ms: float | None
    ttft_ms: float | None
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


@dataclass(frozen=True, slots=True)
class StepCaptureSummary:
    """Step-wide capture selection and host work for mutable ACLGraph tasks."""

    capture_mode: CaptureMode = "eager"
    capture_bucket: int | None = None
    mutable_task_updates: int = 0
    graph_task_update_us: float = 0.0
    graph_replay_count: int = 0
    fallback_reason: str | None = None


@dataclass(frozen=True, slots=True)
class EvaluatedOriginReceipt:
    physical_plan_sha256: str
    hardware_env: ResolvedHardwareEnv
    scope: ReceiptScope
    kernels: tuple[EvaluatedKernelReceipt, ...]
    memory: MemoryCapacityReceipt
    summary: StepSummaryMetrics
    dual_cert_bound_us: float | None
    step_capture_summary: StepCaptureSummary | None = None
    feature_receipt: FeatureExecutionReceipt | None = None
    schema_version: Literal["sim.origin_receipt/1"] = field(init=False, default="sim.origin_receipt/1")
    _digest_cache: str = field(default="", init=False, repr=False, compare=False, hash=False)

    @property
    def receipt_sha256(self) -> str:
        return cached_canonical_sha256(self)
