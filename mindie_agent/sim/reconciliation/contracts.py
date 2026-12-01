# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Immutable profiler inputs and four-layer reconciliation results."""

from dataclasses import dataclass
from typing import Literal

from mindie_agent.sim.ir import FabricTier, OccurrenceKey
from mindie_agent.sim.ir.leaf_linkage import CaptureMode, CoreType
from mindie_agent.sim.ir.origin_receipt import ReceiptScope

CollectiveKind = Literal[
    "allgather", "allreduce", "reducescatter", "alltoall", "alltoallv",
    "mc2_dispatch", "mc2_combine", "matmul_allreduce", "pp_p2p", "pcp_dcp", "broadcast", "direct_peer",
]


@dataclass(frozen=True, slots=True)
class ObservedKernel:
    name: str
    kernel_type: str
    core_type: CoreType | None
    start_ns: int
    duration_us: float
    wait_us: float | None = None
    input_shapes: tuple[tuple[int, ...], ...] | None = None
    family: str | None = None
    wire_bytes: int | None = None
    payload_bytes: int | None = None
    collective_kind: CollectiveKind | None = None
    fabric_tier: FabricTier | None = None
    group_size: int | None = None
    rank_durations_us: tuple[float, ...] = ()
    region_id: str | None = None

    @property
    def interval_ns(self) -> tuple[int, int]:
        return self.start_ns, self.start_ns + round(self.duration_us * 1000)


@dataclass(frozen=True, slots=True)
class CaptureAccounting:
    wall_span_us: float
    busy_union_us: float
    activity_sum_us: float
    exposed_comm_us: float
    uncovered_us: float
    host_dispatch_gap_us: float | None = None
    largest_internal_bubble_us: float | None = None
    underfeed_bubble_ratio: float | None = None
    exposed_aicpu_us: float | None = None
    aicpu_exposed_ratio: float | None = None
    block_union_us: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True, slots=True)
class ProfilerCapture:
    capture_uri: str
    capture_sha256: str
    scope: ReceiptScope
    rank: int
    capture_mode: CaptureMode
    kernels: tuple[ObservedKernel, ...]
    accounting: CaptureAccounting
    driver_version: str | None = None
    subgraph_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class CapturePair:
    eager: ProfilerCapture
    aclgraph: ProfilerCapture
    pred_eager_step_us: float
    pred_aclgraph_step_us: float


@dataclass(frozen=True, slots=True)
class Layer1OpDiff:
    occurrence_key: OccurrenceKey | None
    semantic_region: str
    family: str
    pred_aclnn_symbol: str | None
    obs_kernel_name: str | None
    obs_kernel_type: str | None
    match_status: Literal["matched", "missing_in_silicon", "extra_in_silicon"]
    pred_core_type: CoreType | None = None
    obs_core_type: CoreType | None = None
    pred_duration_us: float | None = None
    obs_duration_us: float | None = None
    obs_wait_time_us: float | None = None
    pred_l_star_us: float | None = None
    ratio_obs_over_pred: float | None = None
    ape_pct: float | None = None
    signed_bias_pct: float | None = None
    pred_mfu: float | None = None
    obs_mfu: float | None = None
    pred_mbu: float | None = None
    obs_mbu: float | None = None
    pred_bound_type: str | None = None
    obs_bound_type: str | None = None
    l_star_floor_breach: bool = False
    fuzzy_match: bool = False


@dataclass(frozen=True, slots=True)
class Layer2RegionDiff:
    layer_index: int | None
    region_kind: str
    pred_kernel_count: int
    obs_kernel_count: int
    matched_count: int
    missing_pred_symbols: tuple[str, ...]
    extra_obs_kernels: tuple[str, ...]
    pred_subtotal_us: float
    obs_subtotal_us: float
    subtotal_ape_pct: float | None
    subtotal_signed_bias_pct: float | None
    pred_share_pct: float
    obs_share_pct: float
    region_id: str


@dataclass(frozen=True, slots=True)
class Layer3CommDiff:
    collective_kind: CollectiveKind
    fabric_tier: str
    group_size: int
    pred_wire_bytes: int
    obs_payload_bytes: int | None
    wire_bytes_ratio: float | None
    pred_total_comm_us: float
    obs_total_comm_us: float
    pred_exposed_comm_us: float
    obs_exposed_comm_us: float
    pred_overlap_ratio: float
    obs_overlap_ratio: float
    pred_eff_busbw_gbps: float | None
    obs_eff_busbw_gbps: float | None
    rank_straggler_ratio: float | None
    link_service_gbps: float | None = None


@dataclass(frozen=True, slots=True)
class Layer4HostBubbleDiff:
    capture_mode: CaptureMode
    pred_step_span_us: float
    obs_wall_span_us: float
    pred_device_busy_union_us: float
    obs_device_busy_union_us: float
    pred_exposed_host_bubble_us: float
    obs_exposed_host_bubble_us: float
    obs_largest_internal_bubble_us: float | None
    obs_underfeed_bubble_ratio: float | None
    obs_exposed_aicpu_us: float | None
    obs_median_wait_time_us: float | None
    pred_eager_over_aclgraph_speedup: float | None
    obs_eager_over_aclgraph_speedup: float | None
    suspected_driver_wait_bias: bool
    pred_host_dispatch_work_us: float
    obs_host_dispatch_gap_us: float | None

    @property
    def pred_host_service_us(self) -> float:
        return self.pred_exposed_host_bubble_us

    @property
    def obs_host_service_us(self) -> float:
        return self.obs_exposed_host_bubble_us


@dataclass(frozen=True, slots=True)
class ReconciliationReport:
    schema_version: Literal["mindie-sim.reconciliation-report/2"]
    receipt_sha256: str
    physical_plan_sha256: str
    hardware_env_sha256: str
    scope: ReceiptScope
    sku_id: str
    driver_version: str | None
    capture_uri: str
    capture_sha256: str
    disjoint_from_fit_lineage: bool
    layer1_ops: tuple[Layer1OpDiff, ...]
    layer2_regions: tuple[Layer2RegionDiff, ...]
    layer3_comms: tuple[Layer3CommDiff, ...]
    layer4_host_bubble: Layer4HostBubbleDiff
    overall_step_ape_pct: float | None
    overall_step_signed_bias_pct: float | None
    overall_op_mape_pct: float | None
    overall_op_p90_ape_pct: float | None
    regression_flags: tuple[str, ...]
