# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Unified L3 Ascend fabric, HCCL executor/CCU/AICPU, and pipelined MC2 DAG physics.

Anchored to public ``cann/hccl @ dc9c317bfc0edc2d0bd5f00fb7b49d0617121f65``.
Pure L0 imports only; blind physics derived strictly from ``FabricTierSpec``,
``hw.primitive_band``, and ``hw.dispatch_envelope``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from math import ceil, isfinite, log2
from typing import Final, Literal

from mindie_agent.sim.ir.bindings import (
    BandStat,
    FabricPortKey,
    FabricTierSpec,
    HcclOpExpansionMode,
    ModelingError,
    PrimitiveId,
    ResolvedHardwareEnv,
)
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    DeliveryTerm,
    LeafStageSpec,
    PipePlacement,
    PipeWorkTerm,
    ResourceWorkTerms,
    SyncEdge,
    fabric_pipe_work,
)
from mindie_agent.sim.ir.leaf_specs import CollectiveKernelSpec
from mindie_agent.sim.ir.physical_plan import HcclCommGroup, PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import dtype_bytes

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
DEFAULT_HCCL_BUFFSIZE_BYTES: Final[int] = 512 * 1024 * 1024
CCU_MULTISTREAM_TWO_RANK_SWITCH_BYTES: Final[int] = 8 * 1024 * 1024
CCU_MULTISTREAM_UBX_MIN_BYTES: Final[int] = 32 * 1024 * 1024
CCU_NON_AR_MAX_TOTAL_BYTES: Final[int] = 2 * 1024 * 1024
CCU_SCHED_ALLREDUCE_MAX_BYTES: Final[int] = 16 * 1024 * 1024
CCU_SCHED_ALLREDUCE_LARGE_MAX_BYTES: Final[int] = 32 * 1024 * 1024
AIV_ONESHOT_MESH_MAX_BYTES: Final[int] = 128 * 1024
AIV_ONESHOT_PCIE_MAX_BYTES: Final[int] = 1024
AIV_ONESHOT_BOARD_MAX_RANKS: Final[int] = 8
AIV_MESH_CLOS_MAX_BYTES: Final[int] = 64 * 1024 * 1024
AIV_NON_AR_MAX_PER_RANK_BYTES: Final[int] = 512 * 1024
AIV_MAX_CCL_LOOP_NUM: Final[int] = 8
HCCL_UB_LIMIT_BYTES: Final[int] = 190 * 1024
ARCH22_A3_ONESHOT_BYTES: Final[int] = 190 * 1024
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
_CCU_ELIGIBLE_COLLECTIVES: Final[frozenset[CollectiveKind]] = frozenset({"allreduce", "allgather", "reduce_scatter", "alltoall", "alltoallv"})
_REDUCING_COLLECTIVES: Final[frozenset[CollectiveKind]] = frozenset({"allreduce", "reduce_scatter"})
_CCU_MS_REJECTED_DTYPES: Final[frozenset[str]] = frozenset({"int8", "int64", "uint64", "fp64", "float64"})
_CCU_SCHED_REJECTED_DTYPES: Final[frozenset[str]] = frozenset({"int64", "uint64", "fp64", "float64"})
_AIV_REJECTED_DTYPES: Final[frozenset[str]] = frozenset({"uint64", "fp64", "float64"})
_CCU_NON_AR_BOUNDED_COLLECTIVES: Final[frozenset[CollectiveKind]] = frozenset({"allgather", "reduce_scatter"})
_AIV_NON_AR_BOUNDED_COLLECTIVES: Final[frozenset[CollectiveKind]] = frozenset({"allgather", "reduce_scatter", "alltoallv"})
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

    def __post_init__(self) -> None:
        if not self.ranks or not (0 <= self.local_rank_index < len(self.ranks)) or self.ranks[self.local_rank_index] != self.local_die:
            raise ModelingError("fabric_route_invalid_rank_binding")
        if self.ranks_per_node < 1 or self.total_aiv_units < 0:
            raise ModelingError("fabric_route_topology_count_invalid")
        if any(not isfinite(r) or r <= 0.0 for r in (self.service_bw_gbps, self.endpoint_peak_gbps, self.endpoint_service_gbps)):
            raise ModelingError("fabric_route_rate_nonpositive")
        if any(not isfinite(v) or v < 0.0 for v in (self.physical_hop_us, self.startup_eager_us, self.startup_blocked_us, self.status_sync_us, self.event_us, self.aiv_barrier_us, self.aic_barrier_us, self.paired_sync_us, self.aicpu_launch_floor_ms)):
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
    active_aiv_units: int = 0
    aicpu_launch_floor_ms: float = field(default_factory=float)
    charge_aicpu_launch: bool = True

    def __post_init__(self) -> None:
        if self.slice_window_bytes < 0 or self.active_aiv_units < 0 or self.reduce_elements_per_block < 1 or self.reduce_block_bytes < 1:
            raise ModelingError("wire_exchange_options_invalid")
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
    """Resolve a ns primitive band in us: mode=tier -> mode='' -> certified_upper_capacity -> floor_us."""
    modes: tuple[str, ...] = (tier_mode, "") if tier_mode else ("",)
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
    if not tier.usable_for_override:
        p18_link = hw.primitive_band("P18_hccl_collective_band", "link_bytes_per_s", mode=tier.tier)
        if not p18_link.found and tier.protocol == "HCCS_SW":
            p18_link = hw.primitive_band("P18_hccl_collective_band", "link_bytes_per_s")
        if p18_link.found:
            service_bw = min(service_bw, p18_link.value / 1_000_000_000.0)
    if tier.node_rc_ceiling_gbps.present:
        service_bw = min(service_bw, tier.node_rc_ceiling_gbps.value / float(rank_count))

    peak_gbps = group.effective_rank_peak_gbps if group.effective_rank_peak_gbps > 0.0 else tier.aggregate_physical_peak_gbps(rank_count)
    hop_us = tier.latency_us + float(tier.switch_hops) * tier.switch_hop_latency_us
    env = hw.dispatch_envelope.value if hw.dispatch_envelope.present else None
    dispatch_us = max(env.host_submit_ms, env.issue_interval_ms) * 1_000.0 if env is not None else 0.0
    status_sync = _resolve_band_us(hw, "P19_direct_peer_window", "status_sync_ns", tier_mode=tier.tier, floor_us=_DIRECT_PEER_ROUND_TRIP_HOPS * hop_us)
    event_us = resolve_stream_event_us(hw)
    aiv_bar = _resolve_band_us(hw, "P13_crosscore_sync", "mode0_aiv_barrier_ns", floor_us=env.aiv_barrier_ms * _US_PER_MS if env is not None and env.aiv_barrier_ms > 0.0 else event_us)
    aic_bar = _resolve_band_us(hw, "P13_crosscore_sync", "mode0_aic_barrier_ns", floor_us=env.aic_barrier_ms * _US_PER_MS if env is not None and env.aic_barrier_ms > 0.0 else aiv_bar)
    paired_us = _resolve_band_us(hw, "P13_crosscore_sync", "mode2_paired_ns", floor_us=env.paired_sync_ms * _US_PER_MS if env is not None and env.paired_sync_ms > 0.0 else aiv_bar)
    device_startup_floor = max(dispatch_us, _DIRECT_PEER_ROUND_TRIP_HOPS * hop_us + aiv_bar + event_us)
    startup_blocked = _resolve_band_us(hw, "P18_hccl_collective_band", "startup_blocked_ns", tier_mode=tier.tier, floor_us=device_startup_floor)
    startup_eager = max(startup_blocked, _resolve_band_us(hw, "P18_hccl_collective_band", "startup_ns", tier_mode=tier.tier, floor_us=device_startup_floor))
    total_aiv = env.aiv_count if env is not None else (hw.microarch.value.aiv_count if hw.microarch.present else 0)
    return FabricRouteBinding(
        tier, ranks, ranks.index(local_die), local_die, ranks_per_node, _classify_transport(tier, group),
        service_bw, peak_gbps, peak_gbps * (service_bw / tier.physical_peak_gbps), hop_us,
        startup_eager, startup_blocked, status_sync, event_us, aiv_bar, aic_bar, paired_us,
        resolve_aicpu_launch_floor_ms(hw), total_aiv,
    )


def resolve_port_key(route: FabricRouteBinding, peer_die: int, direction: ExchangeDirection) -> FabricPortKey:
    """Resolve the directional physical fabric contention port key (never 'bidir')."""
    if direction not in ("tx", "rx"):
        raise ModelingError(f"fabric_port_direction_invalid:{direction}")
    tier, die = route.tier, route.local_die
    node, endpoint = die // route.ranks_per_node, str(die)
    kind: _PortResourceKind
    if route.transport == "SIO":
        kind, endpoint = "sio_link", f"{die}->{peer_die}"
    elif route.transport == "ROCE":
        kind, endpoint = "nic_port", str(node)
    elif route.transport == "PCIE":
        kind = "pcie_rc"
    elif tier.semantics == "shared":
        domain_width = max(1, tier.domain_max_ranks)
        domain = die // domain_width
        node, kind, endpoint = domain * domain_width // route.ranks_per_node, "switch_rail", str(domain)
    else:
        kind = "hccs_port" if route.transport == "HCCS" else "switch_rail"
        endpoint = f"{die}->{peer_die}" if tier.semantics == "per_pair" else endpoint
    return FabricPortKey(kind, node, f"{tier.tier}:{endpoint}", direction)


def is_aiv_oneshot_allreduce(route: FabricRouteBinding, payload_bytes: int, *, pcie_mix: bool = False) -> bool:
    """Check HCCL AIV one-shot vs two-shot AllReduce threshold (128 KiB mesh / 1 KiB PCIe)."""
    if payload_bytes <= 0 or len(route.ranks) > AIV_ONESHOT_BOARD_MAX_RANKS or route.tier.scope != "node" or route.transport == "ROCE":
        return False
    return payload_bytes < (AIV_ONESHOT_PCIE_MAX_BYTES if (pcie_mix or route.transport == "PCIE") else AIV_ONESHOT_MESH_MAX_BYTES)


def compute_ccu_max_slice_bytes(ccl_mem_bytes: int, rank_count: int, *, mesh_mem2mem: bool = True) -> int:
    """Compute outer CCL loop max data size per loop aligned to 4 KiB CCU memory slices."""
    if ccl_mem_bytes <= 0 or rank_count < 1:
        raise ModelingError("ccu_slice_window_inputs_invalid")
    per_loop = (ccl_mem_bytes // (rank_count if mesh_mem2mem else 1)) // CCU_MEMORY_SLICE_BYTES * CCU_MEMORY_SLICE_BYTES
    return max(CCU_MEMORY_SLICE_BYTES, min(UB_MAX_DATA_SIZE_BYTES, per_loop))


def resolve_effective_hccl_expansion_mode(op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> HcclOpExpansionMode:
    """Resolve effective HCCL expansion mode from op ABI binding, runtime_env, or SoC default."""
    if op.abi_binding.hccl_expansion_mode.present:
        return op.abi_binding.hccl_expansion_mode.value
    if hw.runtime_env.present:
        return hw.runtime_env.value.hccl_op_expansion_mode
    return "CCU_MS" if hw.soc_arch == "A5" else ("AI_CPU" if hw.soc_arch == "A3" else "HOST")


def resolve_collective_kind(spec: CollectiveKernelSpec, impl_id: str) -> WireCollectiveKind:
    """Normalize PP direct_peer send/recv bindings to their directional wire collective."""
    if spec.comm_axis == "pp" and spec.collective == "direct_peer":
        return "send" if impl_id in ("hcom_send_", "send") else ("recv" if impl_id in ("hcom_receive_", "hcom_recv_", "recv") else "direct_peer")
    return spec.collective


def resolve_allgather_shard_bytes(op: PhysicalKernelOp, payload: int, count: int, block: int = _MIN_SLICE_BLOCK_BYTES, *, strict: bool = False) -> int:
    """Resolve the local per-rank input shard sent to every peer by HcclAllGather."""
    if len(op.inputs) == len(op.outputs) == 1:
        shard, gathered = op.inputs[0].payload_bytes, op.outputs[0].payload_bytes
        if gathered == shard * count and shard % block == 0 and payload in {shard, gathered, gathered - shard}:
            return shard
    if not (op.inputs or op.outputs) and op.abi_binding.launch_path == "hccl" and op.abi_binding.binding_origin == "caller":
        shard, tail = divmod(payload, count * block)
        if tail:
            if strict:
                raise ValueError("collective_allgather_output_requires_equal_rank_shards")
            return payload
        return shard * block
    return payload


def _storage_block_bytes(dtype: str) -> int:
    width = dtype_bytes(dtype.strip().lower())
    if width == _MXFP4_BLOCK_STORAGE_BYTES / _MX_BLOCK_ELEMENTS:
        return _MXFP4_BLOCK_STORAGE_BYTES
    if width == _MXFP8_BLOCK_STORAGE_BYTES / _MX_BLOCK_ELEMENTS:
        return _MXFP8_BLOCK_STORAGE_BYTES
    return _MIN_SLICE_BLOCK_BYTES if width == _SUB_BYTE_HALF_WIDTH else max(_MIN_SLICE_BLOCK_BYTES, int(width))


def _estimate_aicpu_unfold_events(
    spec: CollectiveKernelSpec, collective: WireCollectiveKind, payload_bytes: int,
    route: FabricRouteBinding, hw: ResolvedHardwareEnv,
) -> int:
    count, block = len(route.ranks), _storage_block_bytes(spec.dtype)
    algo: str = spec.algorithm
    if algo == "auto":
        is_rd = (
            collective == "allreduce" and 0 < payload_bytes <= ARCH22_A3_ONESHOT_BYTES
            and not spec.payload_matrix_bytes and (count & (count - 1)) == 0
            and route.tier.scope == "node" and route.tier.protocol == "HCCS_SW"
        )
        algo = "recursive_doubling" if is_rd else ("fullmesh" if route.tier.semantics == "per_pair" else "ring")

    if matrix := spec.payload_matrix_bytes:
        max_pair = round(max((matrix[i][j] for i in range(count) for j in range(count) if i != j), default=0.0))
        total_links = max((sum(1 for j in range(count) if j != i and matrix[i][j] > 0) for i in range(count)), default=0)
    elif collective in _P2P_COLLECTIVES:
        max_pair, total_links = payload_bytes, (1 if (collective != "recv" and payload_bytes > 0) else 0)
    elif collective == "alltoall":
        blocks, tail = divmod(payload_bytes // block, count)
        max_pair, total_links = (blocks + int(tail > 0)) * block, ((count - 1) if payload_bytes > 0 else 0)
    elif algo == "recursive_doubling":
        max_pair, total_links = payload_bytes, ((count.bit_length() - 1) if payload_bytes > 0 else 0)
    elif collective == "broadcast" or algo == "nbtree":
        steps = (count - 1).bit_length()
        max_pair = payload_bytes
        total_links = (_TREE_TWO_PHASE_MULTIPLIER * steps if collective == "allreduce" else steps) if payload_bytes > 0 else 0
    else:
        blocks, tail = divmod(payload_bytes // block, count)
        shards = (payload_bytes,) * count if collective == "allgather" else tuple((blocks + int(i < tail)) * block for i in range(count))
        phases = int(collective != "allgather") + int(collective != "reduce_scatter")
        if algo == "hd":
            half = count // _HALF_DIVISOR
            max_pair = max(sum(shards[:half]), sum(shards[half:]))
            total_links = phases * (count.bit_length() - 1) if payload_bytes > 0 else 0
        else:
            max_pair, total_links = (max(shards) if shards else 0), (phases * (count - 1) if payload_bytes > 0 else 0)

    env = hw.runtime_env.value if hw.runtime_env.present else None
    window = env.effective_buffsize_bytes(spec.comm_axis) if env is not None else spec.chunk_bytes
    if spec.chunk_bytes:
        window = min(window, spec.chunk_bytes) if window else spec.chunk_bytes
    if collective in _P2P_COLLECTIVES:
        packet = min(HCCL_UB_LIMIT_BYTES, window or HCCL_UB_LIMIT_BYTES)
        window = max(block, (packet // block) * block)
    outer_slices = max(1, ceil(max_pair / window)) if (window > 0 and max_pair > 0) else 1
    return count + total_links + outer_slices


def resolve_aicpu_kernel_expansion(op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> AicpuKernelExpansionPlan:
    """Resolve companion AICPU launch kernel and A5 primary kernel substitution for an HCCL collective."""
    spec, abi = op.spec, op.abi_binding
    if op.family not in _COLLECTIVE_PHYSICAL_FAMILIES or not isinstance(spec, CollectiveKernelSpec) or abi.launch_path != "hccl" or not op.hccl_group.present or not hw.fabric.present:
        return AicpuKernelExpansionPlan("", "", "", "")
    collective, group, local_die = resolve_collective_kind(spec, abi.implementation_id), op.hccl_group.value, op.occurrence_key[2]
    if collective == "direct_peer" or len(group.ranks) <= 1 or local_die not in group.ranks:
        return AicpuKernelExpansionPlan("", "", "", "")
    route, mode, block = resolve_fabric_route(hw, group, local_die=local_die), resolve_effective_hccl_expansion_mode(op, hw), _storage_block_bytes(spec.dtype)
    payload_bytes = (
        round(max((sum(row) for row in spec.payload_matrix_bytes), default=0.0))
        if spec.payload_matrix_bytes
        else resolve_allgather_shard_bytes(op, spec.payload_bytes, len(group.ranks), block)
        if collective == "allgather" and spec.payload_bytes
        else spec.payload_bytes
    )
    has_wire_traffic = (
        any(row[j] > 0 for i, row in enumerate(spec.payload_matrix_bytes) for j in range(len(row)) if i != j)
        if spec.payload_matrix_bytes else bool(payload_bytes)
    )
    executor = resolve_hccl_executor(op, hw, route, collective=collective, payload_bytes=payload_bytes, dtype=spec.dtype, reduce_op=spec.reduction_op_kind)
    if (mode in ("HOST", "HOST_TS") or executor not in ("aicpu_sdma", "aicpu_rdma")
            or (hw.soc_arch == "A2" and mode == "AI_CPU" and collective == "allreduce")
            or not (has_wire_traffic or spec.remote_signal_enabled)):
        return AicpuKernelExpansionPlan(executor, mode, "", "")
    unfold_events = _estimate_aicpu_unfold_events(spec, collective, payload_bytes, route, hw)
    if hw.soc_arch == "A5":
        return AicpuKernelExpansionPlan(executor, mode, _A5_AICPU_PRIMARY_KERNELS[collective], A5_AICPU_LAUNCH_COMPANION_KERNEL, collective, unfold_events) if collective in _A5_AICPU_PRIMARY_KERNELS else AicpuKernelExpansionPlan(executor, mode, "", "")
    return AicpuKernelExpansionPlan(executor, mode, "", _ARCH22_AICPU_COMPANION_KERNELS[collective], collective, unfold_events) if collective in _ARCH22_AICPU_COMPANION_KERNELS else AicpuKernelExpansionPlan(executor, mode, "", "")


def resolve_hccl_executor(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, route: FabricRouteBinding, *,
    collective: CollectiveKind, payload_bytes: int, dtype: str, reduce_op: ReduceOpKind = "sum",
    deterministic: bool = False, strict_only: bool = False, ccu_exhausted: bool = False,
    topo_level_count: int = 1, is_2die_full_mesh: bool = False, ubx_clos_mesh_aligned: bool = False,
    pcie_mix_big_clos: bool = False, level2_ub_rtp: bool = False,
) -> WireExecutor:
    """Resolve physical HCCL/MC2 wire executor via SelectorEngine priority & rejection rules."""
    if payload_bytes < 0 or topo_level_count < 1:
        raise ModelingError("hccl_executor_inputs_invalid")
    norm_dtype, norm_reduce = dtype.strip().lower(), reduce_op.strip().lower()
    rank_count, is_rdma = len(route.ranks), route.transport == "ROCE" or level2_ub_rtp
    aicpu_exec: WireExecutor = "aicpu_rdma" if is_rdma else "aicpu_sdma"
    mode = resolve_effective_hccl_expansion_mode(op, hw)
    total_bytes = payload_bytes * rank_count if collective == "allgather" else payload_bytes
    if mode in ("CCU_MS", "CCU_SCHED") and hw.soc_arch != "A5":
        raise ModelingError(f"hccl_ccu_unsupported:{hw.soc_arch}:{mode}")
    if collective in ("mc2_dispatch", "mc2_combine"):
        return "rdma_urma" if is_rdma else ("sdma" if mode == "SDMA" else (aicpu_exec if mode in ("AI_CPU", "HOST", "HOST_TS") else "aiv"))
    if collective == "state_transfer":
        return "rdma_urma" if is_rdma else ("aiv" if mode == "AIV" else "sdma")

    ccu_base = hw.soc_arch == "A5" and not ccu_exhausted and route.transport in ("UB", "HCCS") and collective in _CCU_ELIGIBLE_COLLECTIVES and norm_reduce != "prod"

    def _eligible(cand: WireExecutor) -> bool:
        if cand == "ccu_ms":
            if not ccu_base or norm_dtype in _CCU_MS_REJECTED_DTYPES:
                return False
            if collective in _CCU_NON_AR_BOUNDED_COLLECTIVES and total_bytes > CCU_NON_AR_MAX_TOTAL_BYTES:
                return False
            if collective == "allreduce" and rank_count > CCU_SCHED_MAX_RANKS and payload_bytes > CCU_SCHED_ALLREDUCE_LARGE_MAX_BYTES:
                return False
            if deterministic:
                return collective != "allreduce" and (collective != "reduce_scatter" or (rank_count <= CCU_GROUP_REDUCE_MAX_PIECES and route.tier.semantics == "per_pair"))
            return collective != "allreduce" or not ((rank_count == 2 and payload_bytes >= CCU_MULTISTREAM_TWO_RANK_SWITCH_BYTES) or (ubx_clos_mesh_aligned and payload_bytes < CCU_MULTISTREAM_UBX_MIN_BYTES))
        if cand == "ccu_sched":
            if not ccu_base or norm_dtype in _CCU_SCHED_REJECTED_DTYPES:
                return False
            if collective in _CCU_NON_AR_BOUNDED_COLLECTIVES and total_bytes > CCU_NON_AR_MAX_TOTAL_BYTES:
                return False
            ar_cap = CCU_SCHED_ALLREDUCE_LARGE_MAX_BYTES if (ubx_clos_mesh_aligned or rank_count > CCU_SCHED_MAX_RANKS) else CCU_SCHED_ALLREDUCE_MAX_BYTES
            if collective == "allreduce" and payload_bytes > ar_cap:
                return False
            if (collective == "allreduce" and (deterministic or is_2die_full_mesh)) or (collective in ("allreduce", "alltoallv") and rank_count > CCU_SCHED_MAX_RANKS):
                return False
            return not (collective == "alltoallv" and ((norm_dtype == "int8" and topo_level_count > 1) or route.tier.semantics in ("per_port", "shared")))
        if cand == "aiv":
            if norm_dtype in _AIV_REJECTED_DTYPES or norm_reduce == "prod" or is_rdma or topo_level_count >= HCCL_AIV_TOPO_LEVEL_LIMIT or (deterministic and collective == "allreduce"):
                return False
            if collective in ("send", "recv") and not pcie_mix_big_clos:
                return False
            if collective in _AIV_NON_AR_BOUNDED_COLLECTIVES and not pcie_mix_big_clos and total_bytes > AIV_NON_AR_MAX_PER_RANK_BYTES * rank_count:
                return False
            if collective not in ("allreduce", "alltoall"):
                return True
            if collective == "allreduce" and ubx_clos_mesh_aligned and rank_count <= AIV_ONESHOT_BOARD_MAX_RANKS:
                return payload_bytes <= AIV_MESH_CLOS_MAX_BYTES
            comm_axis = op.spec.comm_axis if isinstance(op.spec, CollectiveKernelSpec) else "tp"
            ccl_buf = hw.runtime_env.value.effective_buffsize_bytes(comm_axis) if hw.runtime_env.present else DEFAULT_HCCL_BUFFSIZE_BYTES
            return payload_bytes <= ccl_buf * AIV_MAX_CCL_LOOP_NUM
        return True

    if pcie_mix_big_clos and collective in _ROLLBACK_AIV_COLLECTIVES:
        if _eligible("aiv"):
            return "aiv"
        raise ModelingError(f"hccl_rollback_aiv_ineligible:{collective}:{norm_dtype}")
    if mode == "SDMA":
        return "rdma_urma" if is_rdma else "sdma"
    if mode in ("AI_CPU", "HOST", "HOST_TS"):
        return aicpu_exec

    # SelectorEngine priority chains: CCU_SCHED NEVER falls back to AIV.
    candidates: tuple[WireExecutor, ...] = (
        (("ccu_ms",) if strict_only else ("ccu_ms", "ccu_sched", aicpu_exec)) if mode == "CCU_MS"
        else (("ccu_sched",) if strict_only else ("ccu_sched", aicpu_exec)) if mode == "CCU_SCHED"
        else (("aiv",) if strict_only else ("aiv", aicpu_exec))
    )
    for cand in candidates:
        if _eligible(cand):
            return cand
    raise ModelingError(f"hccl_executor_strict_only_rejected:{mode}:{collective}")


def _partition_int(total: int, slices: int, index: int) -> int:
    base, rem = divmod(total, slices)
    return base + (1 if index < rem else 0)


def _round_cut_us(tier: FabricTierSpec, pair: int, endpoint: int, wire: int, rate_gbps: float) -> float:
    demand = pair if tier.semantics == "per_pair" else (wire if tier.semantics == "shared" else endpoint)
    cut_us = float(demand) / (rate_gbps * float(tier.rails) * 1_000.0)
    return max(cut_us, float(wire) / (tier.switch_capacity_gbps.value * 1_000.0)) if tier.switch_capacity_gbps.present else cut_us


def _ccu_slice_sync_us(
    route: FabricRouteBinding, executor: Literal["ccu_ms", "ccu_sched"], options: WireExchangeOptions,
    *, slice_shard_bytes: int, fast_single_loop: bool,
) -> tuple[float, float, float]:
    rank_count, peers = len(route.ranks), max(1, len(route.ranks) - 1)
    n_cke = max(1, ceil(peers / CCU_PEERS_PER_CKE_MASK))
    d_reduce = 1 if rank_count <= CCU_GROUP_REDUCE_MAX_PIECES else ceil(log2(rank_count))
    b_pre = CCU_PRESYNC_VARS_REDUCE if options.collective in _REDUCING_COLLECTIVES else CCU_PRESYNC_VARS_GATHER
    ctrl_us, hop_us = route.event_us, route.physical_hop_us
    if fast_single_loop:
        exposed = min(max(1, ceil(max(1, slice_shard_bytes) / CCU_MEMORY_SLICE_BYTES)), CCU_M2M_LOOP_SLICE_COUNT)
        return float(max(0, peers - 1)) * ctrl_us + hop_us, float(d_reduce + exposed - 1) * ctrl_us, hop_us
    if executor == "ccu_ms":
        pre_us = float(b_pre + n_cke + peers - 1) * ctrl_us + float(n_cke) * hop_us
        post_us = float(CCU_POSTSYNC_SYNC_TASKS_PER_PEER * peers) * ctrl_us + hop_us
    else:
        pre_us = float(b_pre * peers + n_cke) * ctrl_us + float(n_cke) * hop_us
        post_per = CCU_POSTSYNC_SYNC_TASKS_PER_PEER if options.captured else CCU_POSTSYNC_TRANS_TASKS_PER_PEER
        post_us = float(post_per * peers) * ctrl_us + hop_us
    return pre_us, (float(d_reduce) * ctrl_us if options.collective in _REDUCING_COLLECTIVES else 0.0), post_us


def _aggregate_port_bytes(route: FabricRouteBinding, flows: tuple[DirectedPeerFlow, ...], direction: ExchangeDirection) -> dict[FabricPortKey, int]:
    totals: defaultdict[FabricPortKey, int] = defaultdict(int)
    for flow in flows:
        if not flow.byte_count:
            continue
        if flow.explicit_port.present:
            port = flow.explicit_port.value
            if port.direction != direction:
                raise ModelingError(f"wire_exchange_explicit_port_direction_mismatch:{port.direction}:{direction}")
        elif flow.peer_rank_index >= len(route.ranks):
            raise ModelingError(f"wire_exchange_peer_rank_out_of_bounds:{flow.peer_rank_index}")
        else:
            port = resolve_port_key(route, route.ranks[flow.peer_rank_index], direction)
        totals[port] += flow.byte_count
    return totals


def _slice_port_terms(
    ports: dict[FabricPortKey, int], pipe: Literal["hccl_tx", "hccl_rx"], slices: int, idx: int,
) -> tuple[list[PipeWorkTerm], int]:
    terms: list[PipeWorkTerm] = []
    total = 0
    for port, total_bytes in ports.items():
        if (part := _partition_int(total_bytes, slices, idx)) > 0:
            terms.append(_make_fabric_pipe_term(pipe, float(part), port, 0.0))
            total += part
    return terms, total


def emit_wire_exchange_stages(
    route: FabricRouteBinding, executor: WireExecutor, rounds: Sequence[WireRoundTraffic], options: WireExchangeOptions,
) -> WireExchangeEmission:
    """Emit directional wire-exchange stages, CCU/AICPU control sync, and 3-pipe AIV masks."""
    if not rounds:
        return WireExchangeEmission((), (), 0.0, 0.0, 0, 0, 1)
    tier = route.tier
    is_ccu, is_aicpu, is_aiv = executor in ("ccu_ms", "ccu_sched"), executor in ("aicpu_sdma", "aicpu_rdma"), executor == "aiv"
    aiv_placement: tuple[PipePlacement, ...] = ()
    if is_aiv and options.active_aiv_units > 0:
        active = min(options.active_aiv_units, route.total_aiv_units) if route.total_aiv_units > 0 else options.active_aiv_units
        aiv_placement = tuple(PipePlacement(pipe, tuple(range(active))) for pipe in AIV_PLACEMENT_PIPES)

    active_rounds: list[tuple[int, WireRoundTraffic, int, int, int]] = []
    max_pair = total_tx = total_rx = total_links = 0
    any_status, link_floor_us = False, 0.0
    for idx, rd in enumerate(rounds):
        rd_tx, rd_rx = sum(f.byte_count for f in rd.outgoing), sum(f.byte_count for f in rd.incoming)
        rd_pair = rd.busiest_pair_bytes or max((f.byte_count for f in (*rd.outgoing, *rd.incoming)), default=0)
        rd_end, rd_wire = rd.busiest_endpoint_bytes or max(rd_tx, rd_rx), rd.wire_bytes or (rd_tx + rd_rx)
        if not (rd_tx or rd_rx or rd_wire or rd.reduced_bytes or rd.status_bytes_per_peer):
            continue
        phys = _round_cut_us(tier, rd_pair, rd_end, rd_wire, tier.physical_peak_gbps)
        link_floor_us += max(phys, float(rd_end) / (route.endpoint_peak_gbps * 1_000.0)) if tier.semantics == "per_pair" else phys
        max_pair, total_tx, total_rx = max(max_pair, rd_pair), total_tx + rd_tx, total_rx + rd_rx
        total_links += rd.active_fanout or sum(1 for f in rd.outgoing if f.byte_count > 0)
        any_status = any_status or rd.status_bytes_per_peer > 0
        active_rounds.append((idx, rd, rd_pair, rd_end, rd_wire))
    if not active_rounds:
        return WireExchangeEmission((), (), 0.0, 0.0, 0, 0, 1)

    eff_win = min(UB_MAX_DATA_SIZE_BYTES, options.slice_window_bytes) if is_ccu else options.slice_window_bytes
    outer_slices = max(1, ceil(max_pair / eff_win)) if (options.slice_window_bytes > 0 and max_pair > 0) else 1
    fast_single = is_ccu and options.ccu_single_loop and options.captured and outer_slices == 1
    mc2_peer_sync_us = max(
        route.startup_blocked_us,
        _MC2_PEER_RENDEZVOUS_ROUNDS * (route.status_sync_us + route.aiv_barrier_us + route.event_us),
    )
    startup_us = (
        0.0 if not options.charge_startup else route.physical_hop_us if is_ccu
        else (route.status_sync_us if any_status else route.physical_hop_us) if executor in ("sdma", "rdma_urma")
        else mc2_peer_sync_us if options.collective in _MC2_COLLECTIVES
        else (route.startup_blocked_us if options.captured else route.startup_eager_us)
    )
    stages: list[LeafStageSpec] = []
    edges: list[SyncEdge] = []
    previous: str | None = None

    def _emit(stage: LeafStageSpec, kind: Literal["data", "control"] = "control") -> None:
        nonlocal previous
        stages.append(stage)
        if previous is not None:
            edges.append(SyncEdge(previous, stage.stage_id, kind))
        previous = stage.stage_id

    if is_aicpu and options.charge_aicpu_launch:
        base_ms = options.aicpu_launch_floor_ms if options.aicpu_launch_floor_ms > 0.0 else route.aicpu_launch_floor_ms
        launch_ms = compute_aicpu_launch_ms(
            base_ms, options.captured, len(route.ranks), total_links, outer_slices, route.event_us,
        )
        _emit(LeafStageSpec("aicpu_p2p_launch" if options.collective in _P2P_COLLECTIVES else "aicpu_launch", ResourceWorkTerms(aicpu_ms=launch_ms), keep_empty=True))
    if not is_ccu and options.charge_startup:
        if is_aiv and startup_us + route.aiv_barrier_us > 0.0:
            _emit(LeafStageSpec("aiv_rendezvous", latency_ms=(startup_us + route.aiv_barrier_us) / 1_000.0, keep_empty=True))
        elif not is_aiv and startup_us > 0.0:
            _emit(LeafStageSpec("wire_startup", latency_ms=startup_us / 1_000.0, keep_empty=True))

    dup_prefix = len({rd.stage_prefix for _, rd, _, _, _ in active_rounds}) != len(active_rounds)
    round_ports = [(_aggregate_port_bytes(route, rd.outgoing, "tx"), _aggregate_port_bytes(route, rd.incoming, "rx")) for _, rd, _, _, _ in active_rounds]

    for s_idx in range(outer_slices):
        s_tag = f".s{s_idx}" if outer_slices > 1 else ""
        ccu_red_us = ccu_post_us = 0.0
        if is_ccu:
            ccu_exec: Literal["ccu_ms", "ccu_sched"] = "ccu_ms" if executor == "ccu_ms" else "ccu_sched"
            pre_us, ccu_red_us, ccu_post_us = _ccu_slice_sync_us(route, ccu_exec, options, slice_shard_bytes=_partition_int(max_pair, outer_slices, s_idx), fast_single_loop=fast_single)
            if options.charge_startup or outer_slices > 1:
                _emit(LeafStageSpec(f"ccu_presync{s_tag}", latency_ms=pre_us / 1_000.0, keep_empty=True))
        for (r_idx, rd, rd_pair, rd_end, rd_wire), (tx_ports, rx_ports) in zip(active_rounds, round_ports, strict=True):
            tag = f"{rd.stage_prefix}.r{r_idx}{s_tag}" if dup_prefix else f"{rd.stage_prefix}{s_tag}"
            tx_terms, s_tx = _slice_port_terms(tx_ports, "hccl_tx", outer_slices, s_idx)
            rx_terms, s_rx = _slice_port_terms(rx_ports, "hccl_rx", outer_slices, s_idx)
            s_pair, s_end = _partition_int(rd_pair, outer_slices, s_idx), _partition_int(rd_end, outer_slices, s_idx)
            s_wire, s_red = _partition_int(rd_wire, outer_slices, s_idx), _partition_int(rd.reduced_bytes, outer_slices, s_idx)
            svc_us = max(_round_cut_us(tier, s_pair, s_end, s_wire, route.service_bw_gbps), float(s_end) / (route.endpoint_service_gbps * 1_000.0))
            transit_us = svc_us + route.physical_hop_us + (route.status_sync_us if rd.status_bytes_per_peer > 0 else 0.0)
            hbm_r, hbm_w = (float(s_tx), float(max(0, s_rx - s_red))) if options.charge_memory_copy else (0.0, 0.0)
            work = ResourceWorkTerms(mte2_aiv_bytes=hbm_r if is_aiv else 0.0, mte3_bytes=hbm_w if is_aiv else 0.0, hbm_read_bytes=hbm_r, hbm_write_bytes=hbm_w, extended=(*tx_terms, *rx_terms))
            deliveries = tuple(DeliveryTerm(k, float(v)) for k, v in (("hccl_tx_bytes", s_tx), ("hccl_rx_bytes", s_rx)) if v > 0)
            _emit(LeafStageSpec(f"{tag}.exchange", work, latency_ms=transit_us / 1_000.0, latency_from_first_service=True, keep_empty=True, placement=aiv_placement, deliveries=deliveries), kind="data")
            if s_red > 0:
                red_ops = (s_red // options.reduce_block_bytes) * options.reduce_elements_per_block
                rb = float(s_red) if options.charge_memory_copy else 0.0
                red_work = ResourceWorkTerms(aiv_ops_by_dtype=((options.reduce_precision, float(red_ops)),) if is_aiv and red_ops > 0 else (), mte2_aiv_bytes=rb if is_aiv else 0.0, mte3_bytes=rb if is_aiv else 0.0, hbm_read_bytes=rb, hbm_write_bytes=rb)
                red_ms = ccu_red_us / 1_000.0 if is_ccu else (route.aiv_barrier_us / 1_000.0 if is_aiv else 0.0)
                _emit(LeafStageSpec(f"{tag}.reduce", red_work, latency_ms=red_ms, keep_empty=True, placement=aiv_placement), kind="data")
        if is_ccu and (options.charge_startup or outer_slices > 1):
            _emit(LeafStageSpec(f"ccu_postsync{s_tag}", latency_ms=ccu_post_us / 1_000.0, keep_empty=True))

    return WireExchangeEmission(tuple(stages), tuple(edges), link_floor_us, startup_us, total_tx, total_rx, outer_slices)


def build_pipelined_mc2_dag(
    route: FabricRouteBinding, waves: Sequence[Mc2WaveSpec], config: Mc2PipelineConfig, *, link_floor_us: float,
) -> PipelinedMc2Dag:
    """Assemble a crash-safe pipelined MC2 DAG with exact lag clamping and AIC tail drain."""
    del route
    if not waves or not isfinite(link_floor_us) or link_floor_us < 0.0:
        raise ModelingError("mc2_dag_inputs_invalid")

    wave_count = len(waves)
    stages: list[LeafStageSpec] = []
    seen_ids: set[str] = set()
    edges: list[SyncEdge] = []
    seen_edges: set[tuple[str, str, str]] = set()

    def _add(stage: LeafStageSpec) -> str:
        if stage.stage_id in seen_ids:
            raise ModelingError(f"mc2_dag_duplicate_stage_id:{stage.stage_id}")
        seen_ids.add(stage.stage_id)
        stages.append(stage)
        return stage.stage_id

    def _add_opt(slot: Slot[LeafStageSpec]) -> str | None:
        return _add(slot.value) if slot.present else None

    def _edge(src: str, dst: str, kind: _SyncKind = "data") -> None:
        if (key := (src, dst, kind)) not in seen_edges:
            seen_edges.add(key)
            edges.append(SyncEdge(src, dst, kind))

    def _chain(seq: Sequence[LeafStageSpec], kind: Literal["data", "control"] = "control") -> tuple[str, ...]:
        ids = tuple(_add(s) for s in seq)
        for i in range(len(ids) - 1):
            _edge(ids[i], ids[i + 1], kind)
        return ids

    pro_ids, shared_ids = _chain(config.prologue_stages, "control"), _chain(config.shared_expert_stages, "control")
    if config.pattern == "megamoe_wave":
        effective_lag = 1 if (config.gmm2_lag == 1 and wave_count >= 2) else 0
        m_waves: list[tuple[str | None, str, str, str, str | None]] = []
        for wave in waves:
            if len(wave.compute_stages) != 3:
                raise ModelingError(f"mc2_megamoe_wave_requires_three_compute_stages:{wave.wave_index}")
            d_id = _add_opt(wave.dispatch_stage)
            g1, act, g2 = (_add(s) for s in wave.compute_stages)
            c_id = _add_opt(wave.combine_stage)
            m_waves.append((d_id, g1, act, g2, c_id))
            if d_id is not None:
                _edge(d_id, g1, "paired_ffts")
            _edge(g1, act, "paired_ffts")
            _edge(act, g2, "paired_ffts")
            if c_id is not None:
                _edge(g2, c_id, "paired_ffts")
            if wave.aic_barrier_after_gmm1:
                _edge(g1, g2, "barrier_aic")
        for w in range(wave_count - 1):
            if (d_cur := m_waves[w][0]) is not None and (d_nxt := m_waves[w + 1][0]) is not None:
                _edge(d_cur, d_nxt, "control")
        if effective_lag == 0:
            for w in range(wave_count):
                _edge(m_waves[w][1], m_waves[w][3], "barrier_aic")
                if w + 1 < wave_count:
                    _edge(m_waves[w][3], m_waves[w + 1][1], "barrier_aic")
        else:
            _edge(m_waves[0][1], m_waves[1][1], "barrier_aic")
            for w in range(1, wave_count):
                _edge(m_waves[w][1], m_waves[w - 1][3], "barrier_aic")
                if w + 1 < wave_count:
                    _edge(m_waves[w - 1][3], m_waves[w + 1][1], "barrier_aic")
            _edge(m_waves[wave_count - 2][3], m_waves[wave_count - 1][3], "barrier_aic")
        for w in range(config.ring_depth, wave_count):
            if (d_cur := m_waves[w][0]) is not None:
                _edge(m_waves[w - config.ring_depth][1], d_cur, "control")
            _edge(m_waves[w - config.ring_depth][3], m_waves[w][2], "control")
        entry_id = m_waves[0][0] if m_waves[0][0] is not None else m_waves[0][1]
        terminals = tuple(c if c is not None else g2 for _, _, _, g2, c in m_waves)
    else:
        comm_first = config.pattern == "tp_comm_then_matmul"
        tp_waves: list[tuple[str, str, str | None]] = []
        for wave in waves:
            if not wave.compute_stages:
                raise ModelingError(f"mc2_tp_wave_requires_compute_stage:{wave.wave_index}")
            if comm_first:
                cid = _add_opt(wave.dispatch_stage if wave.dispatch_stage.present else wave.combine_stage)
                cids = _chain(wave.compute_stages, "data")
                if cid is not None:
                    _edge(cid, cids[0], "data")
            else:
                cids = _chain(wave.compute_stages, "data")
                cid = _add_opt(wave.combine_stage if wave.combine_stage.present else wave.dispatch_stage)
                if cid is not None:
                    _edge(cids[-1], cid, "barrier_aic")
            tp_waves.append((cids[0], cids[-1], cid))
        for w in range(wave_count - 1):
            _edge(tp_waves[w][1], tp_waves[w + 1][0], "barrier_aic")
            if (c_cur := tp_waves[w][2]) is not None and (c_nxt := tp_waves[w + 1][2]) is not None:
                _edge(c_cur, c_nxt, "control")
        for w in range(config.ring_depth, wave_count):
            if comm_first:
                if (c_cur := tp_waves[w][2]) is not None:
                    _edge(tp_waves[w - config.ring_depth][1], c_cur, "control")
            elif (c_prev := tp_waves[w - config.ring_depth][2]) is not None:
                _edge(c_prev, tp_waves[w][0], "control")
        entry_id = tp_waves[0][0]  # In tp_comm_then_matmul, comm_0 overlaps prologue_stages.
        terminals = tuple(last_c if (comm_first or cid is None) else cid for _, last_c, cid in tp_waves)

    if pro_ids:
        _edge(pro_ids[-1], entry_id, "control")
        if shared_ids:
            _edge(pro_ids[-1], shared_ids[0], "control")
    if epi_ids := _chain(config.epilogue_stages, "control"):
        for term_id in terminals:
            _edge(term_id, epi_ids[0], "control")
        if shared_ids:
            _edge(shared_ids[-1], epi_ids[0], "control")
    return PipelinedMc2Dag(tuple(stages), tuple(edges), link_floor_us)
