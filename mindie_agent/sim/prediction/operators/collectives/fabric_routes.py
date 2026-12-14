# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Ascend route binding, wire contracts and matching hardware observations for HCCL."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field, replace
from itertools import pairwise
from math import isfinite, log2
from typing import Final, Literal

from mindie_agent.sim.ir.bindings import (
    DEFAULT_HCCL_BUFFSIZE_MIB,
    BandStat,
    FabricPortKey,
    FabricTierSpec,
    HcclOpExpansionMode,
    ModelingError,
    PrimitiveBandEntry,
    PrimitiveId,
    ResolvedHardwareEnv,
)
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    LeafStageSpec,
    PipeWorkTerm,
    SyncEdge,
    fabric_pipe_work,
)
from mindie_agent.sim.ir.physical_plan import HcclCommGroup
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot

# Architectural protocol constants (cann/hccl & MC2)
CCU_MEMORY_SLICE_BYTES: Final[int] = 4096
CCU_M2M_LOOP_SLICE_COUNT: Final[int] = 16
CCU_MULTISTREAM_LOOP_SLICE_COUNT: Final[int] = 128
CCU_GROUP_REDUCE_MAX_PIECES: Final[int] = 8
CCU_PEERS_PER_CKE_MASK: Final[int] = 16
CCU_SCHED_MAX_RANKS: Final[int] = 64
CCU_PRESYNC_VARS_REDUCE: Final[int] = 3
CCU_PRESYNC_VARS_GATHER: Final[int] = 2
CCU_POSTSYNC_SYNC_TASKS_PER_PEER: Final[int] = 2
CCU_POSTSYNC_TRANS_TASKS_PER_PEER: Final[int] = 5
UB_MAX_DATA_SIZE_BYTES: Final[int] = 256 * 1024 * 1024
DEFAULT_HCCL_BUFFSIZE_BYTES: Final[int] = DEFAULT_HCCL_BUFFSIZE_MIB * 1024 * 1024
CCU_MULTISTREAM_TWO_RANK_SWITCH_BYTES: Final[int] = 8 * 1024 * 1024
CCU_MULTISTREAM_UBX_MIN_BYTES: Final[int] = 32 * 1024 * 1024
CCU_NON_AR_MAX_TOTAL_BYTES: Final[int] = 2 * 1024 * 1024
_MIB: Final[int] = 1024 * 1024

_P18_SATURATED_MIB: Final = (64, 128)
_P18_BAND_RANKS: Final[tuple[int, ...]] = (2, 4, 8, 16)
_P18_COLLECTIVES: Final[tuple[CollectiveKind, ...]] = ("allreduce", "allgather", "reduce_scatter", "alltoall")
_P18_STARTUP_ENGINES: Final[tuple[str, ...]] = ("SDMA", "AICPU_TS", "AIV", "CCU_SCHED", "CCU_MS")
_P18_AICPU_ENGINES: Final[frozenset[str]] = frozenset({"SDMA", "AICPU_TS"})
_P18_BW_PREFIXES: Final[tuple[str, ...]] = ("", "batched_", "unblocked_")
_NS_PER_US: Final[float] = 1_000.0
_BYTES_PER_GB: Final[float] = 1_000_000_000.0
_A3_GRAPH_PER_RANK_BYTES: Final = 4 * _MIB
_A5_AIV_TWOSHOT_BUFFERS: Final = 5


@dataclass(frozen=True, slots=True)
class CcuSelectorCoefficients:
    """Software terms of HCCL CalcCostCoeff. Physical link rates are independent."""

    revision: str
    mesh_bytes_per_us: float
    circle_bytes_per_us: float
    round_trip_count: int
    round_trip_us: float
    rank_setup_us: float
    level_us: float


# cann/hccl src/ops/op_common/selector/cost_model.cc expresses mesh in
# decimal GB/s and circle in binary GiB/s. The fixed terms are from
# CcuTempAllReduceMeshMem2Mem1D and CcuTempReduceScatterMesh1DMem2Mem.
CCU_MESH_SELECTOR: Final = CcuSelectorCoefficients(
    revision="dc9c317bfc0edc2d0bd5f00fb7b49d0617121f65",
    mesh_bytes_per_us=35.0 * 1_000, circle_bytes_per_us=47.6 * 1024**3 / 1e6,
    round_trip_count=3, round_trip_us=2.0, rank_setup_us=0.6, level_us=2.0,
)
CCU_SCHED_ALLREDUCE_LARGE_MAX_BYTES: Final[int] = 32 * 1024 * 1024
AIV_ONESHOT_MESH_MAX_BYTES: Final[int] = 128 * 1024
AIV_ONESHOT_LARGE_MESH_BYTES: Final[int] = 512 * 1024
AIV_ONESHOT_PCIE_MAX_BYTES: Final[int] = 1024
AIV_ONESHOT_BOARD_MAX_RANKS: Final[int] = 8
AIV_MESH_CLOS_MAX_BYTES: Final[int] = 64 * 1024 * 1024
AIV_NON_AR_MAX_PER_RANK_BYTES: Final[int] = 512 * 1024
A5_AIV_MAX_PER_RANK_BYTES: Final[int] = 8 * _MIB
AIV_MAX_CCL_LOOP_NUM: Final[int] = 8
HCCL_UB_LIMIT_BYTES: Final[int] = 190 * 1024
ARCH22_A3_ONESHOT_BYTES: Final[int] = 190 * 1024
ARCH22_A3_BIG_EAGER_BYTES: Final[int] = 16 * _MIB
_A3_HD_BYTES_PER_RANK: Final[int] = 512 * 1024
_A3_HD_SCRATCH_FACTOR: Final[int] = 4
_A5_CONTROL_BUFFER_BYTES: Final[int] = _MIB
DEVICE_NO_HCCS_LINK_COUNT: Final[int] = 2
HCCL_AIV_TOPO_LEVEL_LIMIT: Final[int] = 3
A5_AICPU_LAUNCH_COMPANION_KERNEL: Final[str] = "HcclLaunchAicpuKernel"
_US_PER_MS: Final[float] = 1_000.0
_MX_BLOCK_ELEMENTS: Final[int] = 32
_MXFP4_BLOCK_STORAGE_BYTES: Final[int] = 17
_MXFP8_BLOCK_STORAGE_BYTES: Final[int] = 33
_SUB_BYTE_HALF_WIDTH: Final[float] = 0.5
_MIN_SLICE_BLOCK_BYTES: Final[int] = 1
_TREE_TWO_PHASE_MULTIPLIER: Final[int] = 2
_HALF_DIVISOR: Final[int] = 2
MC2_FRAME_PAYLOAD_BYTES: Final[int] = 480
MC2_FRAME_WIRE_BYTES: Final[int] = 512
MC2_FRAME_ALIGNMENT_BYTES: Final[int] = 32
MC2_MEGAMOE_RING_DEPTH: Final[int] = 3
MC2_TP_RING_DEPTH: Final[int] = 2
_DIRECT_PEER_ROUND_TRIP_HOPS: Final[float] = 2.0
_MC2_PEER_RENDEZVOUS_ROUNDS: Final[float] = 2.0
AIV_PLACEMENT_PIPES: Final[tuple[Literal["aiv", "mte2_aiv", "mte3"], ...]] = ("aiv", "mte2_aiv", "mte3")
_BAND_STATS: Final[tuple[BandStat, ...]] = ("p50", "certified_upper_capacity")

# Closed literal unions (zero concrete dataclass inheritance)
WireExecutor = Literal["ccu_ms", "ccu_sched", "aiv", "sdma", "rdma_urma", "aicpu_sdma", "aicpu_rdma"]
ExchangeDirection = Literal["tx", "rx"]
CollectiveAlgo = Literal["fullmesh", "direct", "ring", "hd", "recursive_doubling", "nbtree", "pairwise"]
FabricTransportKind = Literal["SIO", "HCCS", "UB", "ROCE", "PCIE"]
WireCollectiveKind = Literal[
    "allreduce", "allgather", "reduce_scatter", "alltoall", "alltoallv",
    "broadcast", "send", "recv", "direct_peer",
]
CollectiveKind = Literal[
    "allreduce", "allgather", "reduce_scatter", "alltoall", "alltoallv",
    "broadcast", "send", "recv", "direct_peer", "mc2_dispatch", "mc2_combine", "state_transfer",
]
Mc2PipelinePattern = Literal["megamoe_wave", "tp_matmul_then_comm", "tp_comm_then_matmul"]
ReduceOpKind = Literal["auto", "none", "sum", "prod", "min", "max", "avg"]
_PortResourceKind = Literal["sio_link", "nic_port", "pcie_rc", "switch_rail", "hccs_port"]
_SyncKind = Literal["data", "control", "barrier_aic", "barrier_aiv", "paired_ffts"]

_PROTO_TRANSPORTS: Final[tuple[tuple[str, FabricTransportKind], ...]] = (
    ("SIO", "SIO"), ("UB", "UB"), ("ROCE", "ROCE"), ("URMA", "ROCE"), ("PCIE", "PCIE"), ("HCCS", "HCCS"),
)
_P2P_COLLECTIVES: Final[frozenset[CollectiveKind]] = frozenset({"send", "recv", "direct_peer"})
_MC2_COLLECTIVES: Final[frozenset[CollectiveKind]] = frozenset({"mc2_dispatch", "mc2_combine"})
_ROLLBACK_AIV_COLLECTIVES: Final[frozenset[CollectiveKind]] = frozenset({"alltoall", "alltoallv", "send", "recv", "direct_peer"})
_CCU_ELIGIBLE_COLLECTIVES: Final[frozenset[CollectiveKind]] = frozenset({"allreduce", "allgather", "reduce_scatter", "alltoall", "alltoallv", "broadcast"})
_REDUCING_COLLECTIVES: Final[frozenset[CollectiveKind]] = frozenset({"allreduce", "reduce_scatter"})
_CCU_MS_REJECTED_DTYPES: Final[frozenset[str]] = frozenset({"int8", "int64", "uint64", "fp64", "float64"})
_CCU_SCHED_REJECTED_DTYPES: Final[frozenset[str]] = frozenset({"int64", "uint64", "fp64", "float64"})
_AIV_REJECTED_DTYPES: Final[frozenset[str]] = frozenset({"uint64", "fp64", "float64"})
_CCU_NON_AR_BOUNDED_COLLECTIVES: Final[frozenset[CollectiveKind]] = frozenset({"allgather", "reduce_scatter"})
_AIV_BOUNDED_COLLECTIVES: Final[frozenset[CollectiveKind]] = frozenset({"allreduce", "alltoall", "allgather", "reduce_scatter"})
_AIV_GRID_COLLECTIVES: Final[frozenset[CollectiveKind]] = frozenset({"allreduce", "allgather", "reduce_scatter"})
_AIV_GRID_PREFIX_TEMPLATE: Final[str] = "d2d_intra_node.aiv_grid.{ranks}.{collective}.{capture}"
_AIV_GRID_MIN_RANKS: Final[int] = 2
_AIV_AR_BUS_FACTOR_SCALE: Final[float] = 2.0
_KIB: Final[int] = 1024
_P19_LOCAL_TIERS: Final[frozenset[str]] = frozenset({"d2d_intra_node", "d2d_intra_package", ""})

_SEL_LOCAL_COPY_RATE: Final = 1_400_000_000_000.0
_SEL_LOCAL_REDUCE_RATE: Final = 900_000_000_000.0
_SEL_CROSS_CHIP_RATE: Final = 56_000_000_000.0
_SEL_AIV_MESH_UTIL_SCALE: Final = 0.65 / 0.85
_SEL_MIN_UTIL: Final = 1e-9
_SEL_RS_CHUNK_MAX_RANKS: Final = 8
_SEL_RS_CHUNK_PEER_WEIGHT: Final = 5
_SEL_RS_FULL_PEER_WEIGHT: Final = 9
_SEL_FIXED_TERMS: Final[dict[str, float]] = {
    "ar_oneshot_c": 1e-6, "ar_twoshot_c": 2e-6, "ag_aiv_c": 10e-6, "ag_aiv_d": 0.4e-6,
    "ag_aicpu_c": 16e-6, "ag_aicpu_d": 0.6e-6 * 9.0, "rs_aiv_c": 1e-6,
    "rs_chunk_c": 2e-6 * 5.0, "rs_aicpu_c": 28e-6, "rs_d_base": 0.5e-6,
}
_UB_UTIL_MESH: Final = ((1 * _MIB, 0.7135), (2 * _MIB, 0.7758), (4 * _MIB, 0.8112), (8 * _MIB, 0.8301), (16 * _MIB, 0.84), (32 * _MIB, 0.8449), (64 * _MIB, 0.8475), (128 * _MIB, 0.8487), (256 * _MIB, 0.8494))
_UB_UTIL_CLOS_AIV: Final = ((128 * _KIB, 0.258), (256 * _KIB, 0.375), (512 * _KIB, 0.485), (1 * _MIB, 0.568), (2 * _MIB, 0.622), (4 * _MIB, 0.652), (8 * _MIB, 0.669), (16 * _MIB, 0.678), (32 * _MIB, 0.682), (64 * _MIB, 0.684), (128 * _MIB, 0.685), (256 * _MIB, 0.686))
_UB_UTIL_CLOS_ONE_JETTY: Final = ((1 * _MIB, 0.217), (2 * _MIB, 0.3453), (4 * _MIB, 0.4904), (8 * _MIB, 0.6207), (16 * _MIB, 0.7159), (32 * _MIB, 0.7753), (64 * _MIB, 0.8089), (128 * _MIB, 0.8268), (256 * _MIB, 0.8361))
_UB_UTIL_CLOS_OTHER: Final = ((128 * _KIB, 0.10388), (256 * _KIB, 0.10388), (512 * _KIB, 0.10388), (1 * _MIB, 0.1855), (2 * _MIB, 0.3), (4 * _MIB, 0.4288), (8 * _MIB, 0.5302), (16 * _MIB, 0.568), (32 * _MIB, 0.6549), (64 * _MIB, 0.7184), (128 * _MIB, 0.7408), (256 * _MIB, 0.7644))
_COLLECTIVE_PHYSICAL_FAMILIES: Final[frozenset[str]] = frozenset({
    "collectives", "allreduce", "allgather", "reduce_scatter", "alltoall",
    "alltoallv", "broadcast", "send", "recv", "pp_p2p", "engram_broadcast", "tp_allreduce",
})
_A5_AICPU_PRIMARY_KERNELS: Final[dict[WireCollectiveKind, str]] = {
    "allreduce": "hcom_allReduce_AicpuKernel", "allgather": "hcom_allGather_AicpuKernel",
    "reduce_scatter": "hcom_reduceScatter_AicpuKernel", "alltoall": "hcom_alltoall_AicpuKernel",
    "alltoallv": "hcom_alltoallv_AicpuKernel", "send": "hcom_send_AicpuKernel",
    "recv": "hcom_receive_AicpuKernel", "broadcast": "hcom_broadcast_AicpuKernel",
}
_ARCH22_AICPU_COMPANION_KERNELS: Final[dict[WireCollectiveKind, str]] = {
    "allreduce": "allreduceAicpuKernel", "allgather": "allgatherAicpuKernel",
    "reduce_scatter": "reduce_scatterAicpuKernel", "alltoall": "alltoallAicpuKernel",
    "alltoallv": "alltoallvAicpuKernel", "send": "sendAicpuKernel",
    "recv": "receiveAicpuKernel", "broadcast": "broadcastAicpuKernel",
}


@dataclass(frozen=True, slots=True)
class AivGridCurveBinding:
    startup_4kb_us: float
    status_sync_us: float
    lat_curve_us: tuple[tuple[int, float], ...]
    busbw_curve_gbps: tuple[tuple[int, float], ...]


@dataclass(frozen=True, slots=True)
class SelectorCostSegment:
    a: float
    b: float
    saved_b: float = 0.0
    b_red: float = 0.0
    c: float = 0.0
    d: float = 0.0
    data_ratio: float = 1.0
    use_one_jetty_table: bool = False
    use_aiv_clos_table: bool = False


@dataclass(frozen=True, slots=True)
class SelectorCandidateCost:
    algorithm: str
    cost_s: float


@dataclass(frozen=True, slots=True)
class SelectorCostDecision:
    executor: WireExecutor
    algorithm_name: str
    cost_s: float
    candidate_costs_s: tuple[SelectorCandidateCost, ...] = ()


@dataclass(frozen=True, slots=True)
class CollectiveThreeStageBudget:
    prepare_us: float
    transport_reduce_us: float
    publish_confirm_us: float
    physical_floor_us: float
    event_target_us: float

    @property
    def non_overlappable_prefix_us(self) -> float:
        return self.prepare_us + self.publish_confirm_us

    @property
    def total_us(self) -> float:
        return self.prepare_us + self.transport_reduce_us + self.publish_confirm_us


@dataclass(frozen=True, slots=True)
class CollectiveSliceSchedule:
    ready_us: tuple[tuple[float, ...], ...]
    t0_us: tuple[float, ...]
    finish_us: tuple[float, ...]
    total_span_us: float


@dataclass(frozen=True, slots=True)
class FabricRouteBinding:
    tier: FabricTierSpec
    ranks: tuple[int, ...]
    local_rank_index: int
    local_die: int
    ranks_per_node: int
    transport: FabricTransportKind
    service_bw_gbps: float
    endpoint_peak_gbps: float
    endpoint_service_gbps: float
    physical_hop_us: float
    startup_eager_us: float
    startup_blocked_us: float
    status_sync_us: float
    event_us: float
    aiv_barrier_us: float
    aic_barrier_us: float
    paired_sync_us: float
    aicpu_launch_floor_ms: float = field(default_factory=float)
    total_aiv_units: int = 0
    atomic_bytes_per_ms: float = field(default_factory=float)
    npugraph_startup_us: float = field(default_factory=float)
    aiv_grid_curve: Slot[AivGridCurveBinding] = EMPTY_SLOT

    def __post_init__(self) -> None:
        if not self.ranks or not (0 <= self.local_rank_index < len(self.ranks)) or self.ranks[self.local_rank_index] != self.local_die:
            raise ModelingError("fabric_route_invalid_rank_binding")
        if self.ranks_per_node < 1 or self.total_aiv_units < 0:
            raise ModelingError("fabric_route_topology_count_invalid")
        if any(not isfinite(r) or r <= 0.0 for r in (self.service_bw_gbps, self.endpoint_peak_gbps, self.endpoint_service_gbps)):
            raise ModelingError("fabric_route_rate_nonpositive")
        if any(not isfinite(v) or v < 0.0 for v in (
            self.physical_hop_us, self.startup_eager_us, self.startup_blocked_us, self.status_sync_us,
            self.event_us, self.aiv_barrier_us, self.aic_barrier_us, self.paired_sync_us,
            self.aicpu_launch_floor_ms, self.npugraph_startup_us,
        )):
            raise ModelingError("fabric_route_latency_invalid")


@dataclass(frozen=True, slots=True)
class DirectedPeerFlow:
    peer_rank_index: int
    byte_count: int
    explicit_port: Slot[FabricPortKey] = EMPTY_SLOT

    def __post_init__(self) -> None:
        if self.peer_rank_index < 0 or self.byte_count < 0:
            raise ModelingError("directed_peer_flow_negative")


@dataclass(frozen=True, slots=True)
class WireRoundTraffic:
    stage_prefix: str
    outgoing: tuple[DirectedPeerFlow, ...]
    incoming: tuple[DirectedPeerFlow, ...]
    reduced_bytes: int = 0
    busiest_pair_bytes: int = 0
    busiest_endpoint_bytes: int = 0
    wire_bytes: int = 0
    status_bytes_per_peer: int = 0
    active_fanout: int = 0
    reduce_prefix: str = ""
    route: Slot[FabricRouteBinding] = EMPTY_SLOT

    def __post_init__(self) -> None:
        if any(c < 0 for c in (self.reduced_bytes, self.busiest_pair_bytes, self.busiest_endpoint_bytes, self.wire_bytes, self.status_bytes_per_peer, self.active_fanout)):
            raise ModelingError("wire_round_traffic_count_negative")


@dataclass(frozen=True, slots=True)
class WireExchangeOptions:
    collective: CollectiveKind
    captured: bool = False
    slice_window_bytes: int = 0
    charge_startup: bool = True
    charge_memory_copy: bool = True
    reduce_precision: ComputePrecision = "bf16"
    reduce_elements_per_block: int = 1
    reduce_block_bytes: int = 2
    ccu_single_loop: bool = False
    ccu_m2m_shard_bytes: Slot[int] = EMPTY_SLOT
    active_aiv_units: int = 0
    aicpu_launch_floor_ms: float = field(default_factory=float)
    charge_aicpu_launch: bool = True
    collective_stage_labels: bool = False
    payload_bytes: int = 0
    reduce_aiv_units: int = 0
    staged_reduction: bool = False
    local_copy_bytes: int = 0
    local_copy_mode: Literal["none", "hd", "ring"] = "none"
    atomic_reduction: bool = True

    def __post_init__(self) -> None:
        if (min(self.slice_window_bytes, self.active_aiv_units, self.payload_bytes, self.reduce_aiv_units, self.local_copy_bytes) < 0
                or self.reduce_elements_per_block < 1 or self.reduce_block_bytes < 1):
            raise ModelingError("wire_exchange_options_invalid")
        if self.ccu_m2m_shard_bytes.present and (
            self.ccu_m2m_shard_bytes.value < 0 or self.collective not in _REDUCING_COLLECTIVES
        ):
            raise ModelingError("ccu_m2m_shard_invalid")
        if not isfinite(self.aicpu_launch_floor_ms) or self.aicpu_launch_floor_ms < 0.0:
            raise ModelingError("wire_exchange_aicpu_launch_floor_invalid")


@dataclass(frozen=True, slots=True)
class AicpuKernelExpansionPlan:
    executor: WireExecutor | Literal[""]
    mode: HcclOpExpansionMode | Literal[""]
    substitute_primary_kernel: str
    companion_kernel: str
    collective: WireCollectiveKind | Literal[""] = ""
    eager_unfold_event_count: int = 0


@dataclass(frozen=True, slots=True)
class WireExchangeEmission:
    stages: tuple[LeafStageSpec, ...]
    sync_edges: tuple[SyncEdge, ...]
    link_floor_us: float
    startup_floor_us: float
    total_tx_bytes: int
    total_rx_bytes: int
    outer_slice_count: int


@dataclass(frozen=True, slots=True)
class Mc2WaveSpec:
    wave_index: int
    dispatch_stage: Slot[LeafStageSpec]
    compute_stages: tuple[LeafStageSpec, ...]
    combine_stage: Slot[LeafStageSpec]
    aic_barrier_after_gmm1: bool = False


@dataclass(frozen=True, slots=True)
class Mc2PipelineConfig:
    pattern: Mc2PipelinePattern
    ring_depth: int
    gmm2_lag: int = 0
    prologue_stages: tuple[LeafStageSpec, ...] = ()
    epilogue_stages: tuple[LeafStageSpec, ...] = ()
    shared_expert_stages: tuple[LeafStageSpec, ...] = ()
    shared_brackets_routed: bool = False

    def __post_init__(self) -> None:
        if self.ring_depth < 1 or self.gmm2_lag not in (0, 1):
            raise ModelingError(f"mc2_pipeline_config_invalid:ring={self.ring_depth}:lag={self.gmm2_lag}")


@dataclass(frozen=True, slots=True)
class PipelinedMc2Dag:
    stages: tuple[LeafStageSpec, ...]
    sync_edges: tuple[SyncEdge, ...]
    link_floor_us: float


def _make_fabric_pipe_term(pipe: Literal["hccl_tx", "hccl_rx"], amount: float, port: FabricPortKey, port_rate: float = 0.0) -> PipeWorkTerm:
    """Single-seam directional fabric port demand constructor."""
    return fabric_pipe_work(pipe, amount, port, port_rate)


def _resolve_band_us(hw: ResolvedHardwareEnv, family: PrimitiveId, metric: str, *, tier_mode: str = "", floor_us: float = 0.0) -> float:
    """Resolve ns to µs, keeping package, node and inter-node observations separate."""
    if family == "P18_hccl_collective_band" and tier_mode:
        hit = hw.primitive_band(family, metric, mode=tier_mode)
        return hit.value / 1_000.0 if hit.found else floor_us
    if family == "P19_direct_peer_window" and tier_mode not in _P19_LOCAL_TIERS:
        modes: tuple[str, ...] = (tier_mode,)
    else:
        modes = (tier_mode, "") if tier_mode else ("",)
    for stat in _BAND_STATS:
        for mode in modes:
            hit = hw.primitive_band(family, metric, mode=mode, stat=stat)
            if hit.found:
                return hit.value / 1_000.0
    return floor_us


def resolve_aicpu_launch_floor_ms(hw: ResolvedHardwareEnv) -> float:
    """Resolve P17 AICPU launch floor in ms via tiered lookup into dispatch_envelope."""
    env_ms = hw.dispatch_envelope.value.aicpu_launch_floor_ms if hw.dispatch_envelope.present else 0.0
    return _resolve_band_us(hw, "P17_aicpu_metadata_launch", "aicpu_base_ns", floor_us=env_ms * _US_PER_MS) / _US_PER_MS


def resolve_stream_event_us(hw: ResolvedHardwareEnv) -> float:
    """Resolve P16 stream event latency in us with dispatch_envelope fallback."""
    env = hw.dispatch_envelope.value if hw.dispatch_envelope.present else None
    return _resolve_band_us(hw, "P16_multistream_core_control", "stream_event_ns", floor_us=env.stream_event_ms * _US_PER_MS if env is not None else 0.0)


def compute_aicpu_launch_ms(base_ms: float, captured: bool, rank_count: int, total_links: int, outer_slices: int, event_us: float) -> float:
    """Compute AICPU launch/orchestration time in ms shared by primary & companion leaves."""
    return base_ms if captured else base_ms + float(max(0, rank_count + total_links + outer_slices)) * (event_us / _US_PER_MS)


def _classify_transport(tier: FabricTierSpec, group: HcclCommGroup) -> FabricTransportKind:
    proto = tier.protocol.upper()
    for prefix, kind in _PROTO_TRANSPORTS:
        if proto.startswith(prefix):
            return kind
    return "ROCE" if group.transport in ("RoCE", "URMA") else ("PCIE" if group.transport in ("PCIe_H2D", "PCIe_D2H") else "HCCS")


def _p18_engine_name(hw: ResolvedHardwareEnv, executor: WireExecutor) -> str | None:
    if executor in {"aicpu_sdma", "sdma"}:
        return "AICPU_TS" if hw.soc_arch == "A5" else "SDMA"
    if executor in {"ccu_ms", "ccu_sched", "aiv"}:
        return executor.upper()
    return None


def _p18_saturated_bus_bps(
    hw: ResolvedHardwareEnv, tier_name: str, engine: str, rank_count: int, collective: CollectiveKind,
) -> float:
    tag = f"{tier_name}.{engine}.{rank_count}.{collective}"
    return max(
        hw.primitive_band("P18_hccl_collective_band", f"{prefix}bus_{size}m_bytes_per_s", mode=tag).value_or(0.0)
        for size in _P18_SATURATED_MIB for prefix in _P18_BW_PREFIXES
    )


def _resolve_tier_npugraph_startup_us(
    hw: ResolvedHardwareEnv, tier_name: str, rank_count: int, aicpu_launch_us: float,
) -> float:
    """Resolve sealed P18 npugraph_startup_ns floor when startup_blocked_ns is unsealed."""
    rank_order = (rank_count, *(r for r in _P18_BAND_RANKS if r != rank_count))
    candidates: list[float] = []
    for engine in _P18_STARTUP_ENGINES:
        deduct = aicpu_launch_us if engine in _P18_AICPU_ENGINES else 0.0
        for ranks in rank_order:
            for coll in _P18_COLLECTIVES:
                hit = hw.primitive_band(
                    "P18_hccl_collective_band", "npugraph_startup_ns", mode=f"{tier_name}.{engine}.{ranks}.{coll}",
                )
                if hit.found and hit.value > 0.0:
                    net = hit.value / _NS_PER_US - deduct
                    if net > 0.0:
                        candidates.append(net)
            if candidates:
                return min(candidates)
    return 0.0


def resolve_fabric_route(hw: ResolvedHardwareEnv, group: HcclCommGroup, *, local_die: int) -> FabricRouteBinding:
    """Resolve physical fabric tier, single-derated rates, and tiered primitive latencies."""
    if not group.ranks or local_die not in group.ranks:
        raise ModelingError(f"fabric_route_invalid_group_or_die:{local_die}:{group.group_id}")
    if not hw.fabric.present:
        raise ModelingError("fabric_route_topology_required")

    fabric, ranks, rank_count = hw.fabric.value, group.ranks, len(group.ranks)
    ranks_per_node, dies_per_pkg = max(1, fabric.ranks_per_node), max(1, fabric.dies_per_package)
    if group.fabric_tier != "infer":
        tier_hit = fabric.tier(group.fabric_tier)
        if not tier_hit.found:
            raise ModelingError(f"fabric_route_tier_undeclared:{group.fabric_tier}")
        tier = tier_hit.value
    else:
        spans_pods = len({d // fabric.superpod_size.value for d in ranks}) > 1 if fabric.superpod_size.present and fabric.superpod_size.value > 0 else False
        tier = fabric.resolve_tier_for_group(
            rank_count, spans_packages=len({d // dies_per_pkg for d in ranks}) > 1,
            spans_nodes=len({d // ranks_per_node for d in ranks}) > 1, spans_pods=spans_pods,
        )

    service_bw = tier.service_bw_gbps
    if not tier.usable_for_override and (rank_count == 2 or tier.semantics == "per_pair"):
        p18_link = hw.primitive_band("P18_hccl_collective_band", "link_bytes_per_s", mode=tier.tier)
        if p18_link.found:
            service_bw = min(service_bw, p18_link.value / 1_000_000_000.0)
    if tier.node_rc_ceiling_gbps.present:
        service_bw = min(service_bw, tier.node_rc_ceiling_gbps.value / float(rank_count))

    peak_gbps = group.effective_rank_peak_gbps if group.effective_rank_peak_gbps > 0.0 else tier.aggregate_physical_peak_gbps(rank_count)
    if hw.soc_arch == "A5" and tier.tier == "d2d_inter_pod":
        # HCCL CLOS routes reserve one of each pair of ports for local switching.
        peak_gbps /= 2
        service_bw /= 2
    hop_us = tier.latency_us + float(tier.switch_hops) * tier.switch_hop_latency_us
    env = hw.dispatch_envelope.value if hw.dispatch_envelope.present else None
    dispatch_us = max(env.host_submit_ms, env.issue_interval_ms) * 1_000.0 if env is not None else 0.0
    status_sync = _resolve_band_us(hw, "P19_direct_peer_window", "status_sync_ns", tier_mode=tier.tier, floor_us=_DIRECT_PEER_ROUND_TRIP_HOPS * hop_us)
    event_us = resolve_stream_event_us(hw)
    aiv_bar = _resolve_band_us(hw, "P13_crosscore_sync", "mode0_aiv_barrier_ns", floor_us=env.aiv_barrier_ms * _US_PER_MS if env is not None and env.aiv_barrier_ms > 0.0 else event_us)
    aic_bar = _resolve_band_us(hw, "P13_crosscore_sync", "mode0_aic_barrier_ns", floor_us=env.aic_barrier_ms * _US_PER_MS if env is not None and env.aic_barrier_ms > 0.0 else aiv_bar)
    paired_us = _resolve_band_us(hw, "P13_crosscore_sync", "mode2_paired_ns", floor_us=env.paired_sync_ms * _US_PER_MS if env is not None and env.paired_sync_ms > 0.0 else aiv_bar)
    aicpu_launch_ms = resolve_aicpu_launch_floor_ms(hw)
    device_startup_floor = max(dispatch_us, _DIRECT_PEER_ROUND_TRIP_HOPS * hop_us + aiv_bar + event_us)
    p18_blocked = hw.primitive_band("P18_hccl_collective_band", "startup_blocked_ns", mode=tier.tier)
    if p18_blocked.found:
        startup_blocked = p18_blocked.value / _NS_PER_US
    else:
        ng_floor = _resolve_tier_npugraph_startup_us(hw, tier.tier, rank_count, aicpu_launch_ms * _US_PER_MS)
        startup_blocked = max(device_startup_floor, ng_floor)
    startup_eager = max(startup_blocked, _resolve_band_us(hw, "P18_hccl_collective_band", "startup_ns", tier_mode=tier.tier, floor_us=device_startup_floor))
    total_aiv = env.aiv_count if env is not None else (hw.microarch.value.aiv_count if hw.microarch.present else 0)
    return FabricRouteBinding(
        tier, ranks, ranks.index(local_die), local_die, ranks_per_node, _classify_transport(tier, group),
        service_bw, peak_gbps, min(peak_gbps, tier.aggregate_physical_peak_gbps(rank_count)
                                    * (service_bw / tier.physical_peak_gbps)), hop_us,
        startup_eager, startup_blocked, status_sync, event_us, aiv_bar, aic_bar, paired_us,
        aicpu_launch_ms, total_aiv,
        hw.primitive_band("P04_mte3_store", "atomic_rmw_bytes_per_s").value_or(0.0) / _US_PER_MS,
    )


def _scaled_p18_service_gbps(hw: ResolvedHardwareEnv, route: FabricRouteBinding, engine: str, collective: CollectiveKind) -> float:
    """Resolve saturated P18 bus cap, scaling by per-link efficiency when exact rank is absent."""
    rank_count = len(route.ranks)
    if (exact := _p18_saturated_bus_bps(hw, route.tier.tier, engine, rank_count, collective)) > 0.0:
        return exact / _BYTES_PER_GB
    alt_collective: CollectiveKind = "allreduce" if collective in _REDUCING_COLLECTIVES else "allgather"
    search_collectives: tuple[CollectiveKind, ...] = (collective,) if collective == alt_collective else (collective, alt_collective)
    service_ratio = route.service_bw_gbps / route.tier.physical_peak_gbps
    for cand_coll in search_collectives:
        obs = [
            (ref_ranks, min(1.0, (bps / _BYTES_PER_GB) / ref_nom))
            for ref_ranks in _P18_BAND_RANKS
            if ref_ranks != rank_count
            and (bps := _p18_saturated_bus_bps(hw, route.tier.tier, engine, ref_ranks, cand_coll)) > 0.0
            and (ref_nom := route.tier.aggregate_physical_peak_gbps(ref_ranks) * service_ratio) > 0.0
        ]
        if not obs:
            continue
        lowers = [item for item in obs if item[0] < rank_count]
        uppers = [item for item in obs if item[0] > rank_count]
        if lowers and uppers:
            (lo_r, lo_eff), (hi_r, hi_eff) = lowers[-1], uppers[0]
            eff = lo_eff + (rank_count - lo_r) / (hi_r - lo_r) * (hi_eff - lo_eff)
        else:
            eff = lowers[-1][1] if lowers else uppers[0][1]
        return route.endpoint_service_gbps * eff
    return 0.0


def _band_entry_name(entry: PrimitiveBandEntry) -> str:
    return entry.band.value


def _scan_aiv_grid_curve(hw: ResolvedHardwareEnv, prefix: str, *, scale: float = 1.0) -> tuple[tuple[int, float], ...]:
    entries = hw.primitive_binding.band_entries
    if hw.primitive_binding.mode == "disabled" or not entries:
        return ()
    idx, points = bisect_left(entries, prefix, key=_band_entry_name), []
    while idx < len(entries) and (name := entries[idx].band.value).startswith(prefix):
        tok, val = name.removeprefix(prefix).removesuffix(".p50"), entries[idx].value
        if tok.isdecimal() and (size := int(tok)) > 0 and isfinite(val) and val > 0.0:
            points.append((size, val * scale))
        idx += 1
    return tuple(sorted(points))


def _log_interp_curve(points: tuple[tuple[int, float], ...], target_bytes: int) -> float:
    if not points:
        return 0.0
    if target_bytes <= points[0][0]:
        return points[0][1]
    if target_bytes >= points[-1][0]:
        return points[-1][1]
    for (b0, v0), (b1, v1) in pairwise(points):
        if target_bytes in (b0, b1):
            return v0 if target_bytes == b0 else v1
        if b0 < target_bytes < b1:
            return v0 + (log2(target_bytes) - log2(b0)) / (log2(b1) - log2(b0)) * (v1 - v0)
    return points[-1][1]


def lookup_aiv_grid_curve(
    hw: ResolvedHardwareEnv, route: FabricRouteBinding, collective: CollectiveKind, *, captured: bool, forced_only: bool = False,
) -> Slot[AivGridCurveBinding]:
    """Resolve sealed A5 UB AIV grid curve for (world_size, collective, capture_mode)."""
    if (hw.soc_arch != "A5" or route.tier.tier != "d2d_intra_node" or route.transport != "UB"
            or collective not in _AIV_GRID_COLLECTIVES or hw.primitive_binding.mode == "disabled"):
        return EMPTY_SLOT
    order = (("aclgraph_full", "aclgraph_env") if forced_only else ("aclgraph_env", "aclgraph_full")) if captured else ("queued_device", "eager")
    for capture in order:
        mode_key = _AIV_GRID_PREFIX_TEMPLATE.format(ranks=len(route.ranks), collective=collective, capture=capture)
        base = f"P18_hccl_collective_band.{mode_key}"
        lat_curve = _scan_aiv_grid_curve(hw, f"{base}.lat_ns.", scale=1.0 / _NS_PER_US)
        busbw_curve = _scan_aiv_grid_curve(hw, f"{base}.busbw_gbps.")
        if lat_curve and busbw_curve:
            hit = hw.primitive_band("P18_hccl_collective_band", "startup_4kb_ns", mode=mode_key)
            return Slot.of(AivGridCurveBinding(hit.value / _NS_PER_US if (hit.found and hit.value > 0.0) else lat_curve[0][1], route.status_sync_us, lat_curve, busbw_curve))
    return EMPTY_SLOT


def _round_cut_us(tier: FabricTierSpec, pair: int, endpoint: int, wire: int, rate_gbps: float) -> float:
    demand = pair if tier.semantics == "per_pair" else (wire if tier.semantics == "shared" else endpoint)
    cut_us = float(demand) / (rate_gbps * float(tier.rails) * _US_PER_MS)
    return max(cut_us, float(wire) / (tier.switch_capacity_gbps.value * _US_PER_MS)) if tier.switch_capacity_gbps.present else cut_us


def resolve_aiv_grid_msg_bytes(route: FabricRouteBinding, options: WireExchangeOptions, total_tx: int) -> int:
    """Resolve collective message byte size matching sealed P18 aiv_expansion_grid curves."""
    count = len(route.ranks)
    if count < _AIV_GRID_MIN_RANKS:
        return 0
    if options.collective == "allreduce":
        return options.payload_bytes if options.payload_bytes > 0 else (round(total_tx * count / (_AIV_AR_BUS_FACTOR_SCALE * (count - 1))) if total_tx > 0 else 0)
    return round(total_tx * count / (count - 1)) if options.collective in {"allgather", "reduce_scatter"} and total_tx > 0 else 0


def _aiv_event_target_us(leg: FabricRouteBinding, collective: CollectiveKind, msg_bytes: int) -> float:
    curve = leg.aiv_grid_curve.value
    if msg_bytes <= curve.lat_curve_us[-1][0]:
        return _log_interp_curve(curve.lat_curve_us, msg_bytes)
    bus_factor = (_AIV_AR_BUS_FACTOR_SCALE if collective == "allreduce" else 1.0) * (len(leg.ranks) - 1) / len(leg.ranks)
    peak = curve.busbw_curve_gbps[-1][1]
    return max(curve.lat_curve_us[-1][1], (msg_bytes * bus_factor) / (peak * _US_PER_MS) if peak > 0.0 else 0.0)


def plan_aiv_three_stage_budget(
    route: FabricRouteBinding, collective: CollectiveKind, msg_bytes: int, total_phys_wire_us: float,
) -> CollectiveThreeStageBudget:
    """Decompose matched full-protocol AIV collective into 3 stages with T = max(T_event, T_physical)."""
    event_us = _aiv_event_target_us(route, collective, msg_bytes)
    prepare_us = min(route.status_sync_us, event_us)
    publish_us = min(route.aiv_barrier_us, max(0.0, event_us - prepare_us))
    prefix_h, phys_wire = prepare_us + publish_us, max(0.0, total_phys_wire_us)
    return CollectiveThreeStageBudget(prepare_us, max(max(0.0, event_us - prefix_h), phys_wire), publish_us, prefix_h + phys_wire, event_us)


def compute_slice_schedule(
    rank_ready_us: tuple[float, ...], slice_transport_us: tuple[float, ...], *, prepare_us: float,
    publish_confirm_us: float, slice_prepare_us: float = 0.0, same_stream: bool = True, cohort_aligned: bool = True,
) -> CollectiveSliceSchedule:
    """Compute per-slice ready[r, c] and wire start t0[c] without duplicating cohort waits."""
    ranks = max(1, len(rank_ready_us))
    if not slice_transport_us:
        return CollectiveSliceSchedule(tuple(() for _ in range(ranks)), (), (), 0.0)
    base_ready = (0.0,) * ranks if cohort_aligned else tuple(max(0.0, t) for t in rank_ready_us)
    ready_grid = [[0.0] * len(slice_transport_us) for _ in range(ranks)]
    t0_list: list[float] = []
    finish_list: list[float] = []
    prev_end = 0.0
    for c_idx, wire_us in enumerate(slice_transport_us):
        for r_idx in range(ranks):
            ready_grid[r_idx][c_idx] = (
                base_ready[r_idx] if c_idx == 0 else prev_end + slice_prepare_us if same_stream
                else max(base_ready[r_idx] + c_idx * slice_prepare_us, ready_grid[r_idx][c_idx - 1] + slice_prepare_us)
            )
        cohort_t = max(ready_grid[r_idx][c_idx] for r_idx in range(ranks))
        start_c = (cohort_t + prepare_us) if c_idx == 0 else max(cohort_t, prev_end)
        prev_end = start_c + max(0.0, wire_us)
        t0_list.append(start_c)
        finish_list.append(prev_end)
    return CollectiveSliceSchedule(tuple(tuple(r) for r in ready_grid), tuple(t0_list), tuple(finish_list), finish_list[-1] + publish_confirm_us - min(base_ready))


def aiv_grid_round_cut_us(
    leg: FabricRouteBinding, collective: CollectiveKind, msg_bytes: int, exchange_count: int,
    s_pair: int, s_end: int, s_wire: int, *, deduct_startup: bool = True, deduct_prefix_us: float = -1.0,
) -> float:
    """Compute per-exchange cut time in us enforcing T = max(T_event, T_physical) without double-billing."""
    phys = max(_round_cut_us(leg.tier, s_pair, s_end, s_wire, leg.service_bw_gbps), s_end / (leg.endpoint_service_gbps * _US_PER_MS))
    event_us = _aiv_event_target_us(leg, collective, msg_bytes)
    prefix_h = max(0.0, deduct_prefix_us) if deduct_prefix_us >= 0.0 else (min(leg.status_sync_us, event_us) if deduct_startup else 0.0)
    return max(phys, max(0.0, event_us - prefix_h) / max(1, exchange_count))


def query_ub_util(
    data_size: int, *, data_ratio: float = 1.0, is_mesh: bool = True, is_aiv: bool = True,
    is_allgather: bool = False, use_one_jetty_table: bool = False, use_aiv_clos_table: bool = False,
) -> float:
    """UB link utilization bucket lookup via d*ratio and first strictly-greater upper bound."""
    ds = int(data_size * data_ratio) or max(0, data_size)
    if not is_mesh and is_allgather and ds < _MIB:
        ds = _MIB
    table = _UB_UTIL_MESH if is_mesh else (_UB_UTIL_CLOS_AIV if use_aiv_clos_table else (_UB_UTIL_CLOS_ONE_JETTY if use_one_jetty_table else _UB_UTIL_CLOS_OTHER))
    util = next((ratio for ub, ratio in table if ub > ds), table[-1][1])
    return max(_SEL_MIN_UTIL, util * _SEL_AIV_MESH_UTIL_SCALE if (is_aiv and not use_aiv_clos_table) else util)


def evaluate_selector_cost(
    segments: tuple[SelectorCostSegment, ...], data_size: int, *, is_mesh: bool = True, is_aiv: bool = True,
    is_allgather: bool = False, support_symmetric_memory: bool = False,
    group_sizes: tuple[int, ...] = (), group_agg_modes: tuple[Literal["sum", "max"], ...] = (),
) -> float:
    """Evaluate CostTable::CalcTotalCost across segments with group sum/max vs sum(D_i)."""
    seg_costs, d_sum = [], 0.0
    for seg in segments:
        util = query_ub_util(data_size, data_ratio=seg.data_ratio, is_mesh=is_mesh, is_aiv=is_aiv, is_allgather=is_allgather, use_one_jetty_table=seg.use_one_jetty_table, use_aiv_clos_table=seg.use_aiv_clos_table)
        b_eff = max(0.0, seg.b - seg.saved_b) if support_symmetric_memory else seg.b
        seg_costs.append((seg.a / util + b_eff + seg.b_red) * float(data_size) + seg.c)
        d_sum += seg.d
    if not group_sizes:
        return max(sum(seg_costs), d_sum)
    total, offset = 0.0, 0
    for idx, g_size in enumerate(group_sizes):
        if chunk := seg_costs[offset : offset + g_size]:
            total += max(chunk) if (idx < len(group_agg_modes) and group_agg_modes[idx] == "max") else sum(chunk)
        offset += g_size
    return max(total + sum(seg_costs[offset:]), d_sum)


def select_a5_ub_collective_algorithm(
    route: FabricRouteBinding, collective: CollectiveKind, payload_bytes: int,
    *, strict_only: bool = False, support_symmetric_memory: bool = False,
) -> SelectorCostDecision:
    """Select A5 UB 1D-mesh collective executor/algorithm via open-source SelectorEngine cost math."""
    ranks, is_mesh = len(route.ranks), route.tier.semantics == "per_pair"
    ic, ir, ix, fx = 1.0 / _SEL_LOCAL_COPY_RATE, 1.0 / _SEL_LOCAL_REDUCE_RATE, 1.0 / _SEL_CROSS_CHIP_RATE, _SEL_FIXED_TERMS
    cands: list[tuple[WireExecutor, str, float]] = []
    if collective == "allreduce":
        for alg, seg in (
            ("AivAllReduceSoleMeshOneShot", SelectorCostSegment(ix, ic + (ranks - 1) * ir, c=fx["ar_oneshot_c"], data_ratio=1.0 / ranks)),
            ("AivAllReduceSoleMeshTwoShot", SelectorCostSegment((2.0 / ranks) * ix, (ic + (ranks - 1) * ir) / ranks, c=fx["ar_twoshot_c"], data_ratio=1.0 / ranks)),
        ):
            cands.append(("aiv", alg, evaluate_selector_cost((seg,), payload_bytes, is_mesh=is_mesh, is_aiv=True, support_symmetric_memory=support_symmetric_memory)))
    elif collective == "allgather":
        cands.append(("aiv", "AivAllGatherSoleMesh", evaluate_selector_cost((SelectorCostSegment(ix, ic, c=fx["ag_aiv_c"], d=fx["ag_aiv_d"] * ranks),), payload_bytes, is_mesh=is_mesh, is_aiv=True, is_allgather=True, support_symmetric_memory=support_symmetric_memory)))
        if not strict_only:
            cands.append(("aicpu_sdma", "AicpuAllGatherSoleMesh", evaluate_selector_cost((SelectorCostSegment(ix, 2.0 * ic, saved_b=ic, c=fx["ag_aicpu_c"], d=fx["ag_aicpu_d"] * (ranks - 1)),), payload_bytes, is_mesh=is_mesh, is_aiv=False, is_allgather=True, support_symmetric_memory=support_symmetric_memory)))
    elif collective == "reduce_scatter":
        shard, peers, w_c, w_f = payload_bytes // max(1, ranks), ranks - 1, _SEL_RS_CHUNK_PEER_WEIGHT, _SEL_RS_FULL_PEER_WEIGHT
        cands.append(("aiv", "AivReduceScatterSoleMesh", evaluate_selector_cost((SelectorCostSegment(ix, ic + peers * ir, c=fx["rs_aiv_c"]),), shard, is_mesh=is_mesh, is_aiv=True, support_symmetric_memory=support_symmetric_memory)))
        if not strict_only:
            if ranks <= _SEL_RS_CHUNK_MAX_RANKS:
                cands.append(("aicpu_sdma", "AicpuReduceScatterSoleMeshChunk", evaluate_selector_cost((SelectorCostSegment(ix, 2.0 * ic, saved_b=ic, c=fx["rs_chunk_c"] * ranks, d=fx["rs_d_base"] * (w_c * peers * peers + 2 * peers * ranks + w_c * peers)),), shard, is_mesh=is_mesh, is_aiv=False, support_symmetric_memory=support_symmetric_memory)))
            cands.append(("aicpu_sdma", "AicpuReduceScatterSoleMesh", evaluate_selector_cost((SelectorCostSegment(ix, ic + peers * ir, c=fx["rs_aicpu_c"], d=fx["rs_d_base"] * (w_f * peers + 1)),), shard, is_mesh=is_mesh, is_aiv=False, support_symmetric_memory=support_symmetric_memory)))
    if not cands:
        return SelectorCostDecision("aiv", "default", 0.0, ())
    best_exec, best_alg, best_cost = cands[0]
    for cand_exec, cand_alg, cand_cost in cands[1:]:
        if cand_cost < best_cost:
            best_exec, best_alg, best_cost = cand_exec, cand_alg, cand_cost
    return SelectorCostDecision(
        best_exec, best_alg, best_cost, tuple(SelectorCandidateCost(alg, cost) for _, alg, cost in cands),
    )


def bind_collective_service(
    hw: ResolvedHardwareEnv, route: FabricRouteBinding, executor: WireExecutor, collective: CollectiveKind,
    *, captured: bool = True, forced_only: bool = False,
) -> FabricRouteBinding:
    """Cap aggregate injection and refine startup from sealed P18 observations."""
    if (route.tier.tier not in {"d2d_intra_package", "d2d_intra_node"}
            or collective not in {"allreduce", "allgather", "reduce_scatter", "alltoall"}
            or route.transport not in {"SIO", "HCCS", "UB"}):
        return route
    if (engine := _p18_engine_name(hw, executor)) is None:
        return route
    updated = route
    if executor == "aiv" and (grid_curve := lookup_aiv_grid_curve(hw, route, collective, captured=captured, forced_only=forced_only)).present:
        grid_startup_us = min(grid_curve.value.startup_4kb_us, route.status_sync_us) if route.status_sync_us > 0.0 else grid_curve.value.startup_4kb_us
        updated = (
            replace(updated, aiv_grid_curve=grid_curve, npugraph_startup_us=grid_startup_us, startup_blocked_us=grid_startup_us)
            if captured else replace(updated, aiv_grid_curve=grid_curve, startup_eager_us=grid_startup_us)
        )
    if not updated.aiv_grid_curve.present:
        ng_hit = hw.primitive_band("P18_hccl_collective_band", "npugraph_startup_ns", mode=f"{route.tier.tier}.{engine}.{len(route.ranks)}.{collective}")
        if ng_hit.found and ng_hit.value > 0.0:
            ng_us = ng_hit.value / _NS_PER_US
            if engine in _P18_AICPU_ENGINES:
                if (net_us := max(0.0, ng_us - route.aicpu_launch_floor_ms * _US_PER_MS)) > updated.startup_blocked_us:
                    updated = replace(updated, startup_blocked_us=net_us, startup_eager_us=max(updated.startup_eager_us, net_us))
            else:
                updated = replace(updated, npugraph_startup_us=ng_us, startup_blocked_us=max(updated.startup_blocked_us, ng_us), startup_eager_us=max(updated.startup_eager_us, ng_us))
    if executor == "ccu_sched" and collective in _REDUCING_COLLECTIVES:
        return updated
    capped_gbps = _scaled_p18_service_gbps(hw, updated, engine, collective)
    return replace(updated, endpoint_service_gbps=capped_gbps) if (capped_gbps and capped_gbps < updated.endpoint_service_gbps) else updated


def resolve_port_key(route: FabricRouteBinding, peer_die: int, direction: ExchangeDirection) -> FabricPortKey:
    return tier_port_key(route.tier, route.local_die, peer_die, route.ranks_per_node, direction, transport=route.transport)


def tier_port_key(
    tier: FabricTierSpec, die: int, peer_die: int, ranks_per_node: int, direction: ExchangeDirection,
    *, transport: FabricTransportKind | None = None,
) -> FabricPortKey:
    """Resolve the directional contention key for a single registered physical port."""
    if transport is None:
        proto = tier.protocol.upper()
        transport = next((channel for prefix, channel in _PROTO_TRANSPORTS if proto.startswith(prefix)), "HCCS")
    if ranks_per_node <= 0:
        raise ModelingError("fabric_port_node_width_invalid")
    if direction not in ("tx", "rx"):
        raise ModelingError(f"fabric_port_direction_invalid:{direction}")
    node, endpoint = die // ranks_per_node, str(die)
    kind: _PortResourceKind
    if transport == "SIO":
        kind, endpoint = "sio_link", f"{die}_to_{peer_die}"
    elif transport == "ROCE":
        kind, endpoint = "nic_port", str(node)
    elif transport == "PCIE":
        kind = "pcie_rc"
    elif tier.semantics == "shared":
        domain_width = max(1, tier.domain_max_ranks)
        domain = die // domain_width
        node, kind, endpoint = domain * domain_width // ranks_per_node, "switch_rail", str(domain)
    else:
        kind = "hccs_port" if transport == "HCCS" else "switch_rail"
        endpoint = f"{die}_to_{peer_die}" if tier.semantics == "per_pair" else endpoint
    return FabricPortKey(kind, node, f"{tier.tier}:{endpoint}", direction)


_UB_MIN_UTIL_BUCKET_BYTES: Final[int] = 128 * 1024
_UB_CLOS_MIN_UTIL_BUCKET_BYTES: Final[int] = 512 * 1024
_UB_CLOS_ALLGATHER_MIN_BYTES: Final[int] = _MIB
_UB_MESH_HALF_SAT_BYTES: Final[int] = 196 * 1024
_UB_MESH_AIV_HALF_SAT_BYTES: Final[int] = 570 * 1024
_UB_CLOS_AIV_HALF_SAT_BYTES: Final[int] = 212 * 1024
_UB_CLOS_HALF_SAT_BYTES: Final[int] = 3200 * 1024


def ub_small_message_util(tier: FabricTierSpec, executor: WireExecutor, collective: CollectiveKind, payload_bytes: int) -> float:
    """Normalized small-message UB link utilization ramp relative to saturated bus rate."""
    if tier.semantics != "per_pair":
        if executor == "aiv":
            eff = max(payload_bytes, _UB_MIN_UTIL_BUCKET_BYTES)
            return eff / (eff + _UB_CLOS_AIV_HALF_SAT_BYTES)
        eff = max(payload_bytes, _UB_CLOS_ALLGATHER_MIN_BYTES if collective == "allgather" else _UB_CLOS_MIN_UTIL_BUCKET_BYTES)
        return eff / (eff + _UB_CLOS_HALF_SAT_BYTES)
    eff = max(payload_bytes, _UB_MIN_UTIL_BUCKET_BYTES)
    return eff / (eff + (_UB_MESH_AIV_HALF_SAT_BYTES if executor == "aiv" else _UB_MESH_HALF_SAT_BYTES))
