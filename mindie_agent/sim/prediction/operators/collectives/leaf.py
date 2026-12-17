# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed collective and AICPU-companion schedules unified on L3 fabric physics."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from itertools import accumulate
from math import ceil, isfinite
from typing import Final, Literal

from mindie_agent.contracts.ir.hardware import hbm_service_time
from mindie_agent.sim.ir import (
    FabricPortKey,
    HcclOpExpansionMode,
    ResolvedHardwareEnv,
)
from mindie_agent.sim.ir.bindings import DTypeCode, ResolvedAbiCapability
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    LeafExecutionProgram,
    LeafStageSpec,
    LowerBoundFloor,
    MemoryFootprintDelta,
    PipePlacement,
    ResourceWorkTerms,
    StageRole,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import (
    AicpuCommKernelSpec,
    CollectiveKernelSpec,
    VectorNormKernelSpec,
)
from mindie_agent.sim.ir.op_enums import (
    CollectiveAlgorithm,
    CollectiveKindCode,
    CommunicationEngine,
    DeviceArch,
    DTypeAlias,
    FabricProtocol,
    FabricScope,
    FabricSharing,
    FabricTransport,
    ReductionOpCode,
)
from mindie_agent.sim.ir.physical_plan import (
    HcclCommGroup,
    LaunchPath,
    PhysicalKernelOp,
    PlanCaptureMode,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.collectives.fabric_physics import (
    AIV_PLACEMENT_PIPES,
    ARCH22_A3_BIG_EAGER_BYTES,
    ARCH22_A3_ONESHOT_BYTES,
    CCU_GROUP_REDUCE_MAX_PIECES,
    CCU_M2M_LOOP_SLICE_COUNT,
    CCU_MEMORY_SLICE_BYTES,
    HCCL_UB_LIMIT_BYTES,
    UB_MAX_DATA_SIZE_BYTES,
    DirectedPeerFlow,
    FabricRouteBinding,
    WireExchangeEmission,
    WireExchangeOptions,
    WireExecutor,
    WireRoundTraffic,
    allreduce_loop_bytes,
    bind_collective_service,
    collective_buffer_bytes,
    compute_aicpu_launch_ms,
    compute_ccu_max_slice_bytes,
    emit_wire_exchange_stages,
    is_aiv_oneshot_allreduce,
    resolve_aicpu_launch_floor_ms,
    resolve_allgather_shard_bytes,
    resolve_collective_algorithm,
    resolve_fabric_route,
    resolve_hccl_executor,
    resolve_stream_event_us,
)
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes

_ABI_COLLECTIVES: Final[dict[str, str]] = {
    "engram_broadcast": "broadcast", "HcclBroadcast": "broadcast",
    "hcom_send_": "send", "hcom_receive_": "recv", "hcom_recv_": "recv",
}
_HCCL_SYMBOLS: Final[dict[str, frozenset[str]]] = {
    "broadcast": frozenset({"HcclBroadcast"}), "allreduce": frozenset({"HcclAllreduce", "HcclAllReduce"}),
    "allgather": frozenset({"HcclAllGather"}), "reduce_scatter": frozenset({"HcclReduceScatter"}),
    "send": frozenset({"HcclSend"}), "recv": frozenset({"HcclRecv"}),
}
_VALID_EXPANSION_MODES: Final[frozenset[str]] = frozenset({"AIV", "AI_CPU", "HOST", "HOST_TS", "SDMA", "CCU_MS", "CCU_SCHED"})
_AICPU_COMM_IMPL_ID: Final[str] = "aicpu_comm_companion"
_AICPU_EXPANSION_MODES: Final[dict[str, frozenset[str]]] = {
    "A2": frozenset({"HOST", "HOST_TS", "AI_CPU", "AIV"}),
    "A3": frozenset({"AI_CPU", "AIV", "HOST"}),
    "A5": frozenset({"CCU_MS", "CCU_SCHED", "AIV", "AI_CPU", "HOST"}),
}
_RDMA_TIERS: Final[frozenset[str]] = frozenset({"d2d_inter_node", "d2d_inter_pod"})
_REDUCING_COLLECTIVES: Final[frozenset[str]] = frozenset({"allreduce", "reduce_scatter"})
_P2P: Final[frozenset[str]] = frozenset({"send", "recv", "direct_peer"})
_MX_BLOCK_ELEMENTS: Final[int] = 32
_MXFP4_BLOCK_STORAGE_BYTES: Final[int] = 17
_MXFP8_BLOCK_STORAGE_BYTES: Final[int] = 33
_AIV_MESH_FLAG_ROUNDS: Final[int] = 3
# AivTempAllReduceMesh1DTwoShot::CalNumBlocksWrite, by maximum rank count.
_AIV_TWOSHOT_WRITE_BLOCKS: Final = ((2, 24), (4, 12), (8, 24))
_AIV_TWOSHOT_LARGE_BLOCKS: Final = 36
_PACKAGE_RENDEZVOUS_FLIGHTS: Final[int] = 2
_AIV_RENDEZVOUS_COLLECTIVES: Final[frozenset[str]] = frozenset({"allreduce", "allgather", "reduce_scatter", "alltoall", "alltoallv"})
_AIV_PEER_PRESYNC_BASE_RANKS: Final[int] = 2


@dataclass(frozen=True, slots=True)
class _Round:
    outgoing: tuple[tuple[int, int], ...]
    incoming: tuple[tuple[int, int], ...]
    reduced: int
    busiest_pair: int
    busiest_endpoint: int
    wire: int
    active_fanout: int = 0


def _element_geometry(dtype: str) -> tuple[int, int, ComputePrecision]:
    width = dtype_bytes(dtype)
    if width == _MXFP4_BLOCK_STORAGE_BYTES / _MX_BLOCK_ELEMENTS:
        return _MXFP4_BLOCK_STORAGE_BYTES, _MX_BLOCK_ELEMENTS, "fp32"
    if width == _MXFP8_BLOCK_STORAGE_BYTES / _MX_BLOCK_ELEMENTS:
        return _MXFP8_BLOCK_STORAGE_BYTES, _MX_BLOCK_ELEMENTS, "fp32"
    if width == 0.5:
        return 1, 2, "fp32"
    if dtype in {"bf16", "bfloat16"}:
        return 2, 1, "bf16"
    if dtype in {"fp16", "float16"}:
        return 2, 1, "fp16"
    return int(width), 1, "int8" if dtype in {"int8", "w8a8"} else "fp32"


def _split(size: int, count: int, block: int) -> tuple[int, ...]:
    blocks, tail = divmod(size // block, count)
    return tuple((blocks + (i < tail)) * block for i in range(count))


def _exchange(rows: Iterable[tuple[int, int, int]], count: int, rank: int, *, reduce: bool = False) -> _Round:
    send, recv, fanout = [0] * count, [0] * count, [0] * count
    outgoing: list[tuple[int, int]] = []
    incoming: list[tuple[int, int]] = []
    pair = 0
    for src, dst, size in rows:
        send[src] += size
        recv[dst] += size
        fanout[src] += int(bool(size))
        pair = max(pair, size)
        if size and src == rank:
            outgoing.append((dst, size))
        if size and dst == rank:
            incoming.append((src, size))
    return _Round(
        tuple(outgoing), tuple(incoming), recv[rank] if reduce else 0,
        pair, max(max(send), max(recv)), sum(send), max(fanout),
    )


def _tree(payload: int, count: int, rank: int, *, reduce: bool) -> Iterator[_Round]:
    steps = tuple(1 << bit for bit in range((count - 1).bit_length()))
    for step in steps if reduce else reversed(steps):
        pairs = ((i, i + step) for i in range(0, count - step, 2 * step))
        yield _exchange(((b, a, payload) if reduce else (a, b, payload) for a, b in pairs),
                        count, rank, reduce=reduce)


def _scatter_gather(
    spec: CollectiveKernelSpec, shards: tuple[int, ...], rank: int, algorithm: str, block: int,
) -> Iterator[_Round]:
    count, scatter, gather = len(shards), spec.collective != "allgather", spec.collective != "reduce_scatter"
    if algorithm == "double_ring":
        # Each owner splits at a storage-block boundary. The two halves
        # travel in opposite directions and meet at the same owner.
        halves = tuple(_split(shard, 2, block) for shard in shards)
        for reduce in (True, False):
            for step in range(count - 1):
                distance = step + int(reduce)
                flows = (
                    (src, (src + sign) % count, halves[(src - sign * distance) % count][half])
                    for src in range(count) for half, sign in enumerate((1, -1))
                )
                yield _exchange(flows, count, rank, reduce=reduce)
    elif algorithm == "ring":
        peak, wire, peer, prev = max(shards), sum(shards), (rank + 1) % count, (rank - 1) % count
        if scatter:
            for step in range(count - 1):
                received = shards[(rank - step - 2) % count]
                yield _Round(((peer, shards[(rank - step - 1) % count]),), ((prev, received),),
                             received, peak, peak, wire)
        if gather:
            for step in range(count - 1):
                owner = (rank - step) % count
                yield _Round(((peer, shards[owner]),), ((prev, shards[(owner - 1) % count]),),
                             0, peak, peak, wire)
    elif algorithm == "hd":
        if count & (count - 1):
            raise ValueError("collective_hd_requires_power_of_two")
        offsets = tuple(accumulate(shards, initial=0))
        steps = tuple(1 << bit for bit in range(count.bit_length() - 1))
        for reduce in (True, False):
            if not (scatter if reduce else gather):
                continue
            for step in reversed(steps) if reduce else steps:
                peers = tuple(src ^ step for src in range(count))
                owners = peers if reduce else range(count)
                sizes = (offsets[(owner // step) * step + step] - offsets[(owner // step) * step] for owner in owners)
                rows = ((src, dst, size) for src, (dst, size) in enumerate(zip(peers, sizes, strict=True)))
                yield _exchange(rows, count, rank, reduce=reduce)
    elif algorithm in {"fullmesh", "direct"}:
        peak, total, own = max(shards), sum(shards), shards[rank]
        own_shards = tuple((peer, own) for peer in range(count) if peer != rank)
        peer_shards = tuple((peer, size) for peer, size in enumerate(shards) if peer != rank)
        wire, endpoint = (count - 1) * total, max(total - min(shards), (count - 1) * peak)
        if scatter:
            yield _Round(peer_shards, own_shards, (count - 1) * own, peak, endpoint, wire)
        if gather:
            yield _Round(own_shards, peer_shards, 0, peak, endpoint, wire)
    else:
        raise ValueError(f"collective_algorithm_requires_topology_binding:{algorithm}")


def _local_copy_bytes(spec: CollectiveKernelSpec, count: int, rank: int, block: int) -> int:
    matrix = spec.payload_matrix_bytes
    if matrix:
        if len(matrix) != count or any(len(row) != count for row in matrix):
            raise ValueError("collective_matrix_group_shape_mismatch")
        if any(not isfinite(n) or n < 0 or n != int(n) for row in matrix for n in row):
            raise ValueError("collective_matrix_requires_nonnegative_integer_bytes")
        if any(int(n) % block for row in matrix for n in row):
            raise ValueError("collective_payload_requires_whole_storage_blocks")
        if spec.collective != "alltoallv" and any(matrix[i][i] for i in range(count)):
            raise ValueError("collective_matrix_requires_zero_diagonal")
        return 0 if spec.in_place_alias_witness else int(matrix[rank][rank])
    if spec.collective == "alltoallv":
        raise ValueError("collective_alltoallv_requires_directed_payload_matrix")
    if spec.collective == "alltoall" and not spec.in_place_alias_witness:
        return _split(spec.payload_bytes, count, block)[rank]
    return 0


def _reduces(spec: CollectiveKernelSpec) -> bool:
    reducing = spec.collective in _REDUCING_COLLECTIVES
    if reducing and spec.reduction_op_kind == "none":
        raise ValueError("collective_requires_reduction_op")
    return reducing


def _rounds(spec: CollectiveKernelSpec, count: int, rank: int, block: int, algorithm: str) -> Iterator[_Round]:
    payload = spec.payload_bytes
    if matrix := spec.payload_matrix_bytes:
        yield _exchange(((i, j, int(n)) for i, row in enumerate(matrix) for j, n in enumerate(row) if i != j),
                        count, rank, reduce=_reduces(spec))
        return
    if spec.collective in _P2P:
        if count != 2:
            raise ValueError("collective_direct_peer_requires_two_endpoints")
        send, recv = (payload if spec.collective != "recv" else 0), (payload if spec.collective != "send" else 0)
        yield _Round(((1 - rank, send),), ((1 - rank, recv),), 0, payload, payload, send + recv)
        return
    if spec.collective == "alltoall":
        shards = _split(payload, count, block)
        peer_shards = tuple((peer, size) for peer, size in enumerate(shards) if peer != rank)
        own_shards = tuple((peer, shards[rank]) for peer in range(count) if peer != rank)
        yield _Round(peer_shards, own_shards, 0, max(shards), max(payload - min(shards), (count - 1) * max(shards)),
                     (count - 1) * payload)
        return
    if algorithm == "recursive_doubling":
        if count & (count - 1):
            raise ModelingError("collective_recursive_doubling_requires_power_of_two")
        for bit in range(count.bit_length() - 1):
            step = 1 << bit
            yield _exchange(((src, src ^ step, payload) for src in range(count)), count, rank, reduce=True)
        return
    if spec.collective == "broadcast" or algorithm == "nbtree":
        if spec.collective not in {"broadcast", "allreduce"}:
            raise ValueError("collective_tree_requires_broadcast_or_allreduce")
        if spec.collective == "allreduce":
            yield from _tree(payload, count, rank, reduce=True)
        yield from _tree(payload, count, rank, reduce=False)
        return
    shards = (payload,) * count if spec.collective == "allgather" else _split(payload, count, block)
    yield from _scatter_gather(spec, shards, rank, algorithm, block)


def _memory_work(is_aiv: bool, read: int, write: int) -> ResourceWorkTerms:
    return ResourceWorkTerms(
        mte2_aiv_bytes=read if is_aiv else 0, mte3_bytes=write if is_aiv else 0,
        hbm_read_bytes=read, hbm_write_bytes=write,
    )


def _hbm_floor(hw: ResolvedHardwareEnv, read: int, write: int) -> float:
    if not hw.microarch.present:
        return (read + write) / (hw.hbm_peak_gbps * 1_000.0)
    arch = hw.microarch.value
    r, w = read / (arch.hbm_read_gbps * 1_000.0), write / (arch.hbm_write_gbps * 1_000.0)
    return hbm_service_time(r, w, arch.hbm_rw_alpha)


def _to_wire_round(step: int, phase: _Round, *, reducing: bool, remote_signal: bool) -> WireRoundTraffic:
    return WireRoundTraffic(
        stage_prefix=f"exchange.{step}",
        outgoing=tuple(DirectedPeerFlow(peer, size) for peer, size in phase.outgoing if size > 0),
        incoming=tuple(DirectedPeerFlow(peer, size) for peer, size in phase.incoming if size > 0),
        reduced_bytes=phase.reduced if reducing else 0,
        busiest_pair_bytes=phase.busiest_pair, busiest_endpoint_bytes=phase.busiest_endpoint,
        wire_bytes=phase.wire, status_bytes_per_peer=1 if (remote_signal and phase.wire == 0) else 0,
        active_fanout=phase.active_fanout,
        reduce_prefix=f"reduce.{step}",
    )


def _aiv_rendezvous_us(
    hw: ResolvedHardwareEnv, route: FabricRouteBinding, collective: str, count: int, hop_us: float,
    *, hccs_direct_mesh: bool,
) -> float:
    tier = route.tier
    peer_extra_us = max(0, count - _AIV_PEER_PRESYNC_BASE_RANKS) * (route.event_us + route.aiv_barrier_us)
    if hccs_direct_mesh:
        issue_us = hw.primitive_band("P15_rts_stars", "issue_interval_ns").value_or(0.0) / 1_000.0
        return count * issue_us + _AIV_MESH_FLAG_ROUNDS * (hop_us + route.event_us + route.aiv_barrier_us)
    blocked = hw.primitive_band("P18_hccl_collective_band", "startup_blocked_ns", mode=tier.tier)
    if blocked.found:
        return max(blocked.value / 1_000.0, route.npugraph_startup_us) + peer_extra_us
    flights = _PACKAGE_RENDEZVOUS_FLIGHTS if tier.scope == "package" else 1
    flag_rounds = _AIV_MESH_FLAG_ROUNDS - (1 if collective == "allgather" else 0)
    sync_us = flag_rounds * (route.event_us + route.aiv_barrier_us) + flights * hop_us
    if tier.scope == "package" and collective == "allreduce":
        sync_us += count * hw.primitive_band("P15_rts_stars", "issue_interval_ns").value_or(0.0) / 1_000.0
    elif collective in {"reduce_scatter", "alltoall", "alltoallv"}:
        sync_us += peer_extra_us
    return max(sync_us, route.npugraph_startup_us)


def _route_xor_rounds(
    hw: ResolvedHardwareEnv, group: HcclCommGroup, die: int,
    rounds: tuple[WireRoundTraffic, ...], hop_startup_us: float,
) -> tuple[WireRoundTraffic, ...]:
    """XOR selects a communicator index. Use its physical package for each round."""
    package = hw.fabric.value.dies_per_package
    if package <= 1:
        return rounds
    local_rounds = {
        i for i, rd in enumerate(rounds)
        if (rd.incoming or rd.outgoing) and all(
            die // package == group.ranks[flow.peer_rank_index] // package
            for flow in (*rd.outgoing, *rd.incoming)
        )
    }
    if not local_rounds:
        return rounds
    sio = resolve_fabric_route(
        hw, replace(group, fabric_tier="d2d_intra_package", effective_rank_peak_gbps=0.0),
        local_die=die,
    )
    if hop_startup_us > 0:
        sio = replace(sio, physical_hop_us=hop_startup_us)
    return tuple(replace(rd, route=Slot.of(sio)) if i in local_rounds else rd for i, rd in enumerate(rounds))


def _await_wire_arrivals(
    stages: list[LeafStageSpec], edges: list[SyncEdge],
) -> tuple[list[LeafStageSpec], list[SyncEdge]]:
    """Release a dependent HCCL round only after the last byte arrives.

    A work stage's latency is a concurrent floor. Propagation follows the
    serialization of the last byte and occupies no port. AIV protocol curves
    and synchronized CCU Mem2Mem already suppress the separate hop.
    """
    expanded: list[LeafStageSpec] = []
    arrivals: dict[str, str] = {}
    for stage in stages:
        if stage.stage_role is not StageRole.WIRE_EXCHANGE or not stage.latency_ms or not stage.deliveries:
            expanded.append(stage)
            continue
        received = f"arrival.{stage.stage_id}"
        arrivals[stage.stage_id] = received
        expanded.append(replace(stage, latency_ms=0.0))
        expanded.append(LeafStageSpec(
            received, latency_ms=stage.latency_ms, stage_role=StageRole.PEER_ARRIVAL,
        ))
    if not arrivals:
        return stages, edges
    dependencies = [replace(edge, src_stage=arrivals[edge.src_stage]) if edge.src_stage in arrivals else edge
                    for edge in edges]
    dependencies.extend(SyncEdge(sent, received, "data") for sent, received in arrivals.items())
    return expanded, dependencies


def _expand_p2p_handshake_stages(
    em_stages: list[LeafStageSpec],
    hw: ResolvedHardwareEnv,
    route: FabricRouteBinding,
    executor: WireExecutor,
    collective: str,
    hop_us: float,
    *,
    captured: bool,
) -> tuple[list[LeafStageSpec], list[SyncEdge]]:
    """Expand packetized HCCL P2P slices with per-slot handshake stages."""
    is_aiv = executor == "aiv"
    batch = collective == "direct_peer"
    if executor == "aicpu_sdma":
        blocked_us = hw.primitive_band(
            "P18_hccl_collective_band", "startup_blocked_ns", mode=route.tier.tier,
        ).value_or(0.0) / 1_000.0
        signal_us = blocked_us or route.status_sync_us
    else:
        signal_us = max(route.event_us, hop_us)
    issue_metric = "aclgraph_replay_issue_ns" if captured else "issue_interval_ns"
    aiv_issue_us = (
        hw.primitive_band("P15_rts_stars", issue_metric).value_or(0.0) / 1_000.0
        if is_aiv else 0.0
    )
    out_stages: list[LeafStageSpec] = []
    out_edges: list[SyncEdge] = []
    previous: str | None = None

    def _push(stage: LeafStageSpec, kind: Literal["data", "control"] = "data") -> None:
        nonlocal previous
        out_stages.append(stage)
        if previous is not None:
            out_edges.append(SyncEdge(previous, stage.stage_id, kind))
        previous = stage.stage_id

    step = 0
    for st in em_stages:
        if st.stage_role is not StageRole.WIRE_EXCHANGE:
            _push(st, "control")
            continue
        tx_bytes = round(next((d.amount for d in st.deliveries if d.counter_id == "hccl_tx_bytes"), 0.0))
        rx_bytes = round(next((d.amount for d in st.deliveries if d.counter_id == "hccl_rx_bytes"), 0.0))
        ready_us = signal_us + (route.event_us if batch and step == 0 else 0.0) + (aiv_issue_us if step > 0 else 0.0)
        _push(LeafStageSpec(f"wait_receive_slot.{step}", latency_ms=ready_us / 1_000.0))
        if is_aiv:
            _push(LeafStageSpec(f"pack_send_slot.{step}", _memory_work(True, tx_bytes, tx_bytes), keep_empty=True))
        _push(st)
        _push(LeafStageSpec(f"wait_data_ready.{step}", latency_ms=signal_us / 1_000.0))
        staged_rx = rx_bytes if executor == "aicpu_sdma" else 0
        _push(LeafStageSpec(
            f"signal_slot_consumed.{step}",
            _memory_work(is_aiv, staged_rx, staged_rx),
            latency_ms=signal_us / 1_000.0,
        ))
        step += 1
    if batch and previous is not None and route.event_us > 0.0:
        _push(LeafStageSpec("join_send_recv_streams", latency_ms=route.event_us / 1_000.0))
    return out_stages, out_edges


def _build_aicpu_wire_stages(
    op: PhysicalKernelOp, spec: AicpuCommKernelSpec, hw: ResolvedHardwareEnv, mode: HcclOpExpansionMode, die: int,
) -> tuple[tuple[LeafStageSpec, ...], float]:
    stages: list[LeafStageSpec] = []
    port_floors: defaultdict[tuple[FabricPortKey, str], float] = defaultdict(float)
    captured = op.capture_mode != "eager"
    for index, transfer in enumerate(spec.transfers):
        direction = transfer.direction_on(die)
        tier_name = transfer.route.fabric_tier
        if not hw.fabric.present or not (matched_tier := hw.fabric.value.tier(tier_name)).found:
            raise ModelingError(f"aicpu_comm_tier_undeclared:{tier_name}")
        tier_id = matched_tier.value.tier
        directed_port = replace(transfer.port, direction=direction) if transfer.port.direction == "bidir" else transfer.port
        if directed_port.direction != direction:
            raise ModelingError(f"aicpu_comm_transfer_direction_mismatch:{direction}")
        ranks = (
            op.hccl_group.value.ranks if (op.hccl_group.present and die in op.hccl_group.value.ranks)
            else spec.group_ranks if die in spec.group_ranks
            else tuple(sorted({die, transfer.route.src_die, transfer.route.dst_die}))
        )
        group = (
            op.hccl_group.value
            if (op.hccl_group.present and op.hccl_group.value.fabric_tier == tier_id and die in op.hccl_group.value.ranks)
            else HcclCommGroup(spec.comm_domain or f"aicpu:{tier_id}", ranks,
                               "RoCE" if tier_id in _RDMA_TIERS else "HCCS", fabric_tier=tier_id)
        )
        route = resolve_fabric_route(hw, group, local_die=die)
        is_rdma = route.transport == "ROCE" or directed_port.resource_kind == "nic_port"
        wire_exec: WireExecutor = "rdma_urma" if is_rdma else ("aiv" if mode == "AIV" else "sdma")
        exec_tag = "rdma" if is_rdma else wire_exec
        peer_die = transfer.route.dst_die if direction == "tx" else transfer.route.src_die
        if peer_die not in route.ranks:
            raise ModelingError(f"aicpu_comm_peer_outside_communicator:{peer_die}")
        peer_idx = route.ranks.index(peer_die)
        flow = DirectedPeerFlow(peer_idx, transfer.byte_count, Slot.of(directed_port))
        rd = WireRoundTraffic(
            f"wire_exec.{exec_tag}.{index}", (flow,) if direction == "tx" else (), (flow,) if direction == "rx" else (),
            busiest_pair_bytes=transfer.byte_count, busiest_endpoint_bytes=transfer.byte_count, wire_bytes=transfer.byte_count,
        )
        em = emit_wire_exchange_stages(
            route, wire_exec, (rd,),
            WireExchangeOptions(collective=spec.collective, captured=captured,
                                charge_startup=False),
        )
        (em_stage,) = em.stages
        stages.append(replace(em_stage, stage_id=f"wire_exec.{exec_tag}.{index}"))
        port_floors[(directed_port, tier_id)] += em.link_floor_us
    return tuple(stages), max(port_floors.values(), default=0.0)


def _build_aicpu_comm_program(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, abi: ResolvedAbiCapability,
) -> LeafExecutionProgram:
    spec = op.spec
    if abi.implementation_id != _AICPU_COMM_IMPL_ID or not isinstance(spec, AicpuCommKernelSpec):
        raise ModelingError(f"aicpu_comm_spec_required:{op.occurrence_key}")
    expansion = abi.hccl_expansion_mode
    mode: HcclOpExpansionMode | None = (
        expansion.value if expansion.present
        else (hw.runtime_env.value.hccl_op_expansion_mode if hw.runtime_env.present else None)
    )
    if mode is None or mode not in _AICPU_EXPANSION_MODES[hw.soc_arch]:
        raise ModelingError(f"hccl_op_expansion_mode_invalid:{hw.soc_arch}:{mode}")
    if hw.soc_arch == "A2" and mode == "AI_CPU" and spec.collective == "allreduce":
        raise ModelingError("aicpu_comm_expansion_unsupported:A2:AI_CPU:allreduce")

    expansion_ms = compute_aicpu_launch_ms(
        resolve_aicpu_launch_floor_ms(hw), op.capture_mode == "aclgraph_full",
        spec.eager_unfold_event_count, 0, 0, resolve_stream_event_us(hw),
    )
    wire, link_floor_us = _build_aicpu_wire_stages(op, spec, hw, mode, op.occurrence_key[2])
    stages = (
        LeafStageSpec("comm_ready", keep_empty=True),
        LeafStageSpec("expand_descriptors", ResourceWorkTerms(aicpu_ms=expansion_ms), keep_empty=True, stage_role=StageRole.AICPU),
        LeafStageSpec("expand_ready", keep_empty=True),
        *wire,
        LeafStageSpec("wire_done", keep_empty=True),
        LeafStageSpec("supervisor_teardown", ResourceWorkTerms(aicpu_ms=0.0), keep_empty=True),
        LeafStageSpec("comm_done", keep_empty=True),
    )
    edges: tuple[SyncEdge, ...] = (
        SyncEdge("comm_ready", "expand_descriptors", "control"),
        SyncEdge("expand_descriptors", "expand_ready", "control"),
        *(SyncEdge("expand_ready", stage.stage_id, "control") for stage in wire),
        *(SyncEdge(stage.stage_id, "wire_done", "control") for stage in wire),
        *((SyncEdge("expand_ready", "wire_done", "control"),) if not wire else ()),
        SyncEdge("wire_done", "supervisor_teardown", "control"),
        SyncEdge("supervisor_teardown", "comm_done", "control"),
    )
    capture = op.capture_eligibility.value_or(
        CaptureEligibility(op.capture_mode != "eager", op.capture_mode, "hccl_collective_call"),
    )
    launch_us = expansion_ms * 1_000.0
    read = round(sum(st.work.hbm_read_bytes for st in wire))
    write = round(sum(st.work.hbm_write_bytes for st in wire))
    hbm_us = _hbm_floor(hw, read, write)
    lineage = CaptureAndCalibrationLineage(
        op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol, "AICPU", capture,
        TheoreticalLowerBound(0.0, hbm_us, link_floor_us, launch_us, l_star_us=max(hbm_us, link_floor_us, launch_us)),
        primitive_manifest_sha256=hw.primitive_binding.manifest_sha256, upstream_source_ref=abi.upstream_source_ref,
    )
    send, recv = (
        sum(term.amount for stage in wire for term in stage.deliveries if term.counter_id == counter)
        for counter in ("hccl_tx_bytes", "hccl_rx_bytes")
    )
    total = ResourceWorkTerms(
        aicpu_ms=expansion_ms, hccl_bytes=max(send, recv),
        hbm_read_bytes=read, hbm_write_bytes=write,
        extended=tuple(term for stage in wire for term in stage.work.extended if term.pipe == "sdma"),
        mte2_aiv_bytes=sum(stage.work.mte2_aiv_bytes for stage in wire),
        mte3_bytes=sum(stage.work.mte3_bytes for stage in wire),
    )
    return LeafExecutionProgram(
        op.occurrence_key, op.family, abi.implementation_id, "dag", total, lineage,
        op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "comm_hccl_tp_sp")),
        emitted_ports=op.output_ports, stages=stages, sync_edges=edges,
        memory_delta=MemoryFootprintDelta(
            workspace_peak_bytes=op.workspace_bytes, l2_miss_bytes=read + write,
            hbm_read_bytes=read, hbm_write_bytes=write,
        ),
        floor=LowerBoundFloor(dispatch_floor_ms=expansion_ms, provenance="hardware_invocation"),
    )


def _resolve_slice_window(
    spec: CollectiveKernelSpec, collective: str, executor: WireExecutor, count: int, block: int,
    route: FabricRouteBinding, hw: ResolvedHardwareEnv, abi: ResolvedAbiCapability,
) -> int:
    ccl_buf = collective_buffer_bytes(hw, spec.comm_axis)
    window = min(ccl_buf, spec.chunk_bytes) if spec.chunk_bytes else ccl_buf
    if executor in ("ccu_ms", "ccu_sched"):
        ccu_win = compute_ccu_max_slice_bytes(ccl_buf, count, mesh_mem2mem=(route.tier.semantics == "per_pair"))
        return min(ccu_win, spec.chunk_bytes) if spec.chunk_bytes else ccu_win
    if collective == "allreduce" and not spec.payload_matrix_bytes:
        return allreduce_loop_bytes(spec, route, hw, executor)
    if executor == "aiv" and collective == "alltoallv":
        limit = UB_MAX_DATA_SIZE_BYTES if (hw.soc_arch == "A5" and route.tier.semantics == "per_pair") else HCCL_UB_LIMIT_BYTES
        packet = min(ccl_buf, limit) // count
        if spec.chunk_bytes:
            packet = min(packet, spec.chunk_bytes)
        return max(block, (packet // block) * block)
    if collective in _P2P:
        if collective == "direct_peer" and abi.aclnn_symbol == abi.implementation_id:
            return window
        packet = min(HCCL_UB_LIMIT_BYTES, window or HCCL_UB_LIMIT_BYTES)
        return max(block, (packet // block) * block)
    return window


def _normalize_collective(impl_id: str) -> str:
    match impl_id:
        case "engram_broadcast" | "HcclBroadcast":
            return "broadcast"
        case "hcom_send_":
            return "send"
        case "hcom_receive_" | "hcom_recv_":
            return "recv"
        case _:
            return impl_id


@dataclass(frozen=True, slots=True)
class _CollectivePath:
    """Route and launch decisions shared by the exchange and its synchronization."""

    spec: CollectiveKernelSpec
    route: FabricRouteBinding
    eff_route: FabricRouteBinding
    executor: WireExecutor
    hop: float
    is_aiv: bool
    is_ccu: bool
    captured: bool
    aiv_mesh_reduce: bool
    a3_mesh_pull: bool
    a5_oneshot: bool
    switched_reduce: bool
    aiv_device_rendezvous: bool
    algorithm: str

    @property
    def aiv_oneshot(self) -> bool:
        return self.a3_mesh_pull or self.a5_oneshot


def _collective_path(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, group: HcclCommGroup,
    spec: CollectiveKernelSpec, block: int, reducing: bool,
) -> _CollectivePath:
    collective, count = spec.collective, len(group.ranks)
    if not hw.fabric.present or group.fabric_tier == FabricScope.INFER.value:
        raise ValueError("collective_fabric_tier_required")
    route = resolve_fabric_route(hw, group, local_die=op.occurrence_key[2])
    tier = route.tier
    if collective == CollectiveKindCode.ALLGATHER.value and spec.payload_bytes and not spec.payload_matrix_bytes:
        spec = replace(spec, payload_bytes=resolve_allgather_shard_bytes(op, spec.payload_bytes, count, block, strict=True))
    exec_payload = (
        round(max((sum(row) for row in spec.payload_matrix_bytes), default=0.0))
        if spec.payload_matrix_bytes else spec.payload_bytes
    )
    executor = resolve_hccl_executor(
        op, hw, route, collective=spec.collective, payload_bytes=exec_payload,
        dtype=spec.dtype, reduce_op=spec.reduction_op_kind,
    )
    is_aiv = executor == CommunicationEngine.AIV.value
    is_ccu = executor in (CommunicationEngine.CCU_MS.value, CommunicationEngine.CCU_SCHED.value)
    captured = op.capture_mode == PlanCaptureMode.ACLGRAPH_FULL.value
    route = bind_collective_service(hw, route, executor, spec.collective, captured=captured)
    physical_hop = route.physical_hop_us
    hop = spec.hop_startup_us if spec.hop_startup_us > 0.0 else physical_hop
    eff_route = replace(route, physical_hop_us=hop, aiv_grid_curve=EMPTY_SLOT) if spec.hop_startup_us > 0.0 else route

    aiv_mesh_reduce = (
        is_aiv and collective == CollectiveKindCode.ALLREDUCE.value and spec.payload_bytes > 0 and reducing
        and not spec.payload_matrix_bytes and spec.algorithm == CollectiveAlgorithm.AUTO.value
        and group.transport == FabricTransport.HCCS.value
        and tier.scope == FabricScope.NODE.value
        and (
            tier.semantics == FabricSharing.PER_PAIR.value
            or (hw.soc_arch == DeviceArch.A3.value and tier.protocol == FabricProtocol.HCCS_SW.value)
        )
    )
    a3_mesh_pull = aiv_mesh_reduce and hw.soc_arch == DeviceArch.A3.value and (
        spec.payload_bytes < ARCH22_A3_BIG_EAGER_BYTES if op.capture_mode == PlanCaptureMode.EAGER.value
        else spec.payload_bytes <= ARCH22_A3_ONESHOT_BYTES
    )
    a5_oneshot = aiv_mesh_reduce and hw.soc_arch == DeviceArch.A5.value and is_aiv_oneshot_allreduce(route, spec.payload_bytes)
    aiv_oneshot, switched_reduce = (a3_mesh_pull or a5_oneshot), (a3_mesh_pull and tier.protocol == FabricProtocol.HCCS_SW.value)
    aiv_device_rendezvous = (
        is_aiv and not aiv_oneshot and collective in _AIV_RENDEZVOUS_COLLECTIVES
        and bool(spec.payload_bytes or spec.payload_matrix_bytes) and not spec.hop_startup_us
        and tier.scope in {FabricScope.NODE.value, FabricScope.PACKAGE.value}
    )
    algorithm = resolve_collective_algorithm(spec, route, hw, executor)
    return _CollectivePath(
        spec=spec, route=route, eff_route=eff_route, executor=executor, hop=hop, is_aiv=is_aiv,
        is_ccu=is_ccu, captured=captured, aiv_mesh_reduce=aiv_mesh_reduce, a3_mesh_pull=a3_mesh_pull,
        a5_oneshot=a5_oneshot, switched_reduce=switched_reduce,
        aiv_device_rendezvous=aiv_device_rendezvous, algorithm=algorithm,
    )


def _wire_exchange(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, abi: ResolvedAbiCapability, group: HcclCommGroup,
    path: _CollectivePath, rank: int, block: int, elements: int, precision: ComputePrecision, reducing: bool,
) -> tuple[WireExchangeEmission, tuple[WireRoundTraffic, ...], list[LeafStageSpec], list[SyncEdge]]:
    spec, route, executor = path.spec, path.route, path.executor
    collective, count, ranks = spec.collective, len(group.ranks), group.ranks
    algorithm, tier = path.algorithm, route.tier
    m2m_shard: Slot[int] = EMPTY_SLOT
    if path.aiv_oneshot:
        raw_rounds: tuple[_Round, ...] = (_exchange(
            ((src, dst, spec.payload_bytes) for src in range(count) for dst in range(count) if src != dst),
            count, rank, reduce=True,
        ),)
    elif (executor == CommunicationEngine.CCU_SCHED.value and reducing
          and algorithm in {CollectiveAlgorithm.FULLMESH.value, CollectiveAlgorithm.DIRECT.value}
          and not spec.payload_matrix_bytes and spec.payload_bytes):
        # CcuTempAllReduceMeshMem2Mem1D::CalcSlice rounds down
        # each peer's chunk and assigns the whole tail to rank P-1.
        chunk = spec.payload_bytes // (count * block) * block
        shards = ((chunk,) * (count - 1) + (spec.payload_bytes - chunk * (count - 1),)
                  if collective == CollectiveKindCode.ALLREDUCE.value else _split(spec.payload_bytes, count, block))
        m2m_shard = Slot.of(shards[rank])
        raw_rounds = tuple(_scatter_gather(spec, shards, rank, algorithm, block))
    else:
        raw_rounds = tuple(_rounds(spec, count, rank, block, algorithm))
    wire_rounds = tuple(
        _to_wire_round(step, phase, reducing=reducing, remote_signal=spec.remote_signal_enabled)
        for step, phase in enumerate(raw_rounds) if phase.wire or spec.remote_signal_enabled
    )
    local_copy_mode: Literal["none", "hd", "ring"] = "none"
    if (hw.soc_arch == DeviceArch.A3.value and executor == CommunicationEngine.AICPU_SDMA.value
            and tier.scope == FabricScope.NODE.value
            and wire_rounds and not spec.payload_matrix_bytes):
        if algorithm in {CollectiveAlgorithm.RECURSIVE_DOUBLING.value, CollectiveAlgorithm.HD.value}:
            wire_rounds = _route_xor_rounds(hw, group, ranks[rank], wire_rounds, spec.hop_startup_us)
        if algorithm == CollectiveAlgorithm.RECURSIVE_DOUBLING.value:
            local_copy_mode = "hd"
        elif algorithm == CollectiveAlgorithm.DOUBLE_RING.value:
            local_copy_mode = "ring"
    slice_window = _resolve_slice_window(spec, collective, executor, count, block, route, hw, abi)
    ccu_single_loop = (
        path.is_ccu and path.captured and reducing and collective == CollectiveKindCode.ALLREDUCE.value
        and route.transport == FabricTransport.UB.value
        and tier.semantics == FabricSharing.PER_PAIR.value and not spec.payload_matrix_bytes
        and count <= CCU_GROUP_REDUCE_MAX_PIECES
        and 0 < spec.payload_bytes <= count * CCU_M2M_LOOP_SLICE_COUNT * CCU_MEMORY_SLICE_BYTES
        and (not slice_window or spec.payload_bytes <= count * slice_window)
    )
    p2p_handshake = (
        collective in _P2P
        and not spec.transfer.present
        and abi.launch_path == LaunchPath.HCCL.value
        and executor in {CommunicationEngine.AICPU_SDMA.value, CommunicationEngine.AIV.value}
        and tier.scope in {FabricScope.NODE.value, FabricScope.PACKAGE.value}
        and group.transport == FabricTransport.HCCS.value
    )
    charge_startup = (
        not bool(spec.hop_startup_us) and not path.aiv_oneshot and not path.aiv_device_rendezvous
        and not p2p_handshake
    )
    active_aivs = 0
    if path.is_aiv and collective == CollectiveKindCode.ALLREDUCE.value:
        if hw.soc_arch == DeviceArch.A3.value:
            active_aivs = 2 * count if not path.aiv_oneshot and op.capture_mode == PlanCaptureMode.EAGER.value else count
        elif hw.soc_arch == DeviceArch.A5.value:
            # HCCL AivTempAllReduceMesh1DTwoShot::CalNumBlocksWrite
            active_aivs = count if path.a5_oneshot else next(
                (blocks for limit, blocks in _AIV_TWOSHOT_WRITE_BLOCKS if count <= limit),
                _AIV_TWOSHOT_LARGE_BLOCKS,
            )
    emission = emit_wire_exchange_stages(
        path.eff_route, executor, wire_rounds,
        WireExchangeOptions(
            collective=spec.collective, captured=path.captured, slice_window_bytes=slice_window,
            charge_startup=charge_startup, reduce_precision=precision, reduce_elements_per_block=elements,
            reduce_block_bytes=block, ccu_single_loop=ccu_single_loop, ccu_m2m_shard_bytes=m2m_shard,
            aicpu_launch_floor_ms=route.aicpu_launch_floor_ms,
            charge_aicpu_launch=not spec.aicpu_launch_externalized,
            collective_stage_labels=True, active_aiv_units=active_aivs,
            reduce_aiv_units=1 if path.a5_oneshot else 0,
            staged_reduction=path.a5_oneshot,
            atomic_reduction=(spec.reduction_op_kind != ReductionOpCode.PROD.value and spec.dtype in {
                DTypeCode.FP32, DTypeCode.FP16, DTypeCode.BF16, DTypeCode.INT8, DTypeAlias.INT16.value, DTypeCode.INT32,
            }),
            payload_bytes=spec.payload_bytes if collective == CollectiveKindCode.ALLREDUCE.value and not path.is_ccu
            and not spec.payload_matrix_bytes else 0,
            local_copy_mode=local_copy_mode,
            local_copy_bytes=spec.payload_bytes if local_copy_mode != CollectiveAlgorithm.NONE.value else 0,
        ),
    )
    em_stages, em_edges = list(emission.stages), list(emission.sync_edges)
    if p2p_handshake and em_stages:
        em_stages, em_edges = _expand_p2p_handshake_stages(
            em_stages, hw, path.eff_route, executor, collective, path.hop, captured=op.capture_mode != PlanCaptureMode.EAGER.value,
        )
    if abi.launch_path == LaunchPath.HCCL.value and not spec.transfer.present:
        em_stages, em_edges = _await_wire_arrivals(em_stages, em_edges)
    return emission, wire_rounds, em_stages, em_edges


def _rendezvous_prefix(
    hw: ResolvedHardwareEnv, path: _CollectivePath, count: int, emission: WireExchangeEmission,
    em_stages: list[LeafStageSpec],
) -> tuple[list[LeafStageSpec], list[SyncEdge], int, int]:
    """Account for operand publication and apply uncovered waits to the first wire stage."""
    spec, route, eff_route = path.spec, path.route, path.eff_route
    collective, tier, hop = spec.collective, route.tier, path.hop
    read = write = 0
    prefix_stages: list[LeafStageSpec] = []
    prefix_edges: list[SyncEdge] = []
    prev_prefix: str | None = None
    if path.aiv_device_rendezvous:
        if eff_route.aiv_grid_curve.present:
            if emission.startup_floor_us > 0.0:
                prev_prefix = "aiv_rank_barrier"
                prefix_stages.append(LeafStageSpec(
                    prev_prefix, latency_ms=emission.startup_floor_us / 1_000.0,
                    keep_empty=True, stage_role=StageRole.RANK_BARRIER,
                ))
        else:
            sync_us = _aiv_rendezvous_us(
                hw, eff_route, collective, count, hop,
                hccs_direct_mesh=(path.aiv_mesh_reduce and tier.protocol == FabricProtocol.HCCS_DIRECT_K8_MESH.value),
            )
            reduce_barriers_us = sum(st.latency_ms * 1_000.0 for st in em_stages if st.stage_role is StageRole.WIRE_REDUCE)
            residual_sync_us = max(0.0, sync_us - reduce_barriers_us)
            if collective == CollectiveKindCode.ALLGATHER.value and em_stages:
                em_stages[0] = replace(em_stages[0], latency_ms=max(em_stages[0].latency_ms, residual_sync_us / 1_000.0))
            elif residual_sync_us > 0.0:
                prev_prefix = "aiv_rank_barrier"
                prefix_stages.append(LeafStageSpec(
                    prev_prefix, latency_ms=residual_sync_us / 1_000.0,
                    keep_empty=True, stage_role=StageRole.RANK_BARRIER,
                ))
    if path.aiv_oneshot:
        if path.a3_mesh_pull:
            prefix_stages.append(LeafStageSpec(
                "publish_operand", _memory_work(True, spec.payload_bytes, 2 * spec.payload_bytes),
                latency_ms=route.aiv_barrier_us / 1_000.0 if path.switched_reduce else 0.0,
                stage_role=StageRole.PUBLISH_OPERAND,
                placement=tuple(PipePlacement(p, tuple(range(min(count, route.total_aiv_units or count))))
                                for p in AIV_PLACEMENT_PIPES),
            ))
            if prev_prefix is not None:
                prefix_edges.append(SyncEdge(prev_prefix, "publish_operand"))
            prev_prefix = "publish_operand"
            read += spec.payload_bytes
            write += 2 * spec.payload_bytes
        if path.switched_reduce:
            flag_us = hop + route.event_us + route.aiv_barrier_us
        elif path.a5_oneshot:
            if eff_route.aiv_grid_curve.present:
                flag_us = emission.startup_floor_us
            else:
                peer_extra_us = max(0, count - _AIV_PEER_PRESYNC_BASE_RANKS) * (route.event_us + route.aiv_barrier_us)
                flag_us = max(route.startup_blocked_us, hop) + peer_extra_us
        else:
            flag_us = max(hop, route.event_us)
        prefix_stages.append(LeafStageSpec(
            "wait_rank_flags", latency_ms=flag_us / 1_000.0, keep_empty=True,
            stage_role=StageRole.RANK_BARRIER,
        ))
        if prev_prefix is not None:
            prefix_edges.append(SyncEdge(prev_prefix, "wait_rank_flags"))
        prev_prefix = "wait_rank_flags"
        if path.switched_reduce:
            for idx, st in enumerate(em_stages):
                if st.stage_role is StageRole.WIRE_REDUCE:
                    em_stages[idx] = replace(st, latency_ms=st.latency_ms + route.event_us / 1_000.0)
    if prev_prefix is not None and em_stages:
        prefix_edges.append(SyncEdge(prev_prefix, em_stages[0].stage_id))
    return prefix_stages, prefix_edges, read, write


@dataclass(frozen=True, slots=True)
class CollectiveLeaf:
    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        """Schedule physical collective or AICPU-companion work and enforce INV-COMM-ALGEBRA."""
        abi = op.validate_executable_abi()
        match op.spec:
            case AicpuCommKernelSpec():
                return _build_aicpu_comm_program(op, hw, abi)
            case VectorNormKernelSpec() as vec_spec if op.carries_allreduce_shape():
                spec = CollectiveKernelSpec(
                    collective="allreduce", comm_axis="tp", dtype=vec_spec.input_dtype,
                    payload_bytes=ceil(vec_spec.rows * vec_spec.width * dtype_bytes(vec_spec.input_dtype)),
                )
            case CollectiveKernelSpec() as coll_spec:
                spec = coll_spec
            case _:
                if op.family == "aicpu_comm" or abi.implementation_id == _AICPU_COMM_IMPL_ID:
                    raise ModelingError(f"aicpu_comm_spec_required:{op.occurrence_key}")
                raise ValueError(f"collective_unsupported_binding:{abi.implementation_id}:{op.spec.kind}")
        collective = _normalize_collective(abi.implementation_id)
        if spec.comm_axis == "pp" and spec.collective == "direct_peer" and collective in ("send", "recv"):
            spec = replace(spec, collective="send" if collective == "send" else "recv")
        if collective != spec.collective:
            raise ValueError(f"collective_unsupported_binding:{abi.implementation_id}:{op.spec.kind}")
        if abi.launch_path == "hccl" and collective in _HCCL_SYMBOLS and abi.aclnn_symbol not in _HCCL_SYMBOLS[collective]:
            raise ValueError(f"collective_hccl_symbol_mismatch:{collective}:{abi.aclnn_symbol}")

        env = hw.runtime_env.value if hw.runtime_env.present else None
        group = op.hccl_group.value if op.hccl_group.present else None
        expansion = abi.hccl_expansion_mode
        mode = expansion.value if expansion.present else (env.hccl_op_expansion_mode if env is not None else None)
        if mode is None:
            raise ValueError("collective_requires_hccl_expansion_mode")
        if mode not in _VALID_EXPANSION_MODES:
            raise ValueError(f"collective_expansion_unsupported:{mode}")
        if mode in {"CCU_MS", "CCU_SCHED"} and hw.soc_arch != "A5":
            raise ValueError(f"collective_ccu_unsupported:{hw.soc_arch}")

        capture = op.capture_eligibility.value_or(CaptureEligibility(op.capture_mode != "eager", op.capture_mode, "hccl_collective_call"))
        stream = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "comm_hccl_pp" if spec.comm_axis == "pp" else "comm_hccl_tp_sp"))
        block, elements, precision = _element_geometry(spec.dtype.strip().lower())
        if spec.payload_bytes < 0 or spec.payload_bytes % block:
            raise ValueError("collective_payload_requires_whole_storage_blocks")
        if group is None and (spec.payload_bytes or spec.payload_matrix_bytes or spec.remote_signal_enabled):
            raise ValueError("collective_communicator_required")
        ranks = group.ranks if group is not None else (op.occurrence_key[2],)
        count, rank = len(ranks), ranks.index(op.occurrence_key[2])
        local, reducing, skew_ns = _local_copy_bytes(spec, count, rank, block), _reduces(spec), spec.ready_time_skew_ns
        if not isfinite(skew_ns) or skew_ns < 0 or (skew_ns and count < 2):
            raise ValueError("collective_ready_time_skew_invalid")
        if spec.collective in _P2P and spec.payload_bytes and count != 2:
            raise ValueError("collective_direct_peer_requires_two_endpoints")

        stages: list[LeafStageSpec] = []
        edges: list[SyncEdge] = []
        link_floor = startup = 0.0
        sent = read = write = vector = 0
        is_aiv = mode == "AIV"

        if group is not None and count > 1:
            path = _collective_path(op, hw, group, spec, block, reducing)
            spec, route, is_aiv = path.spec, path.route, path.is_aiv
            emission, wire_rounds, em_stages, em_edges = _wire_exchange(
                op, hw, abi, group, path, rank, block, elements, precision, reducing,
            )
            stages, edges, read, write = _rendezvous_prefix(hw, path, count, emission, em_stages)
            stages.extend(em_stages)
            edges.extend(em_edges)

            if local:
                self_stage = LeafStageSpec("self_copy", _memory_work(is_aiv, local, local))
                read += local
                write += local
                if stages and stages[0].stage_role is StageRole.CCU_PRESYNC:
                    stages.insert(1, self_stage)
                    edges.append(SyncEdge(stages[0].stage_id, self_stage.stage_id))
                    if stages[-1].stage_role is StageRole.CCU_POSTSYNC:
                        edges.append(SyncEdge(self_stage.stage_id, stages[-1].stage_id))
                else:
                    stages.insert(0, self_stage)

            sent = emission.total_rx_bytes if spec.collective == "recv" else emission.total_tx_bytes
            read += round(sum(st.work.hbm_read_bytes for st in em_stages))
            write += round(sum(st.work.hbm_write_bytes for st in em_stages))
            vector = round(sum(st.work.total_aiv_ops for st in em_stages))
            link_floor = emission.link_floor_us
            startup = min(path.hop, route.physical_hop_us) if wire_rounds else 0.0
            if collective == "allreduce" and not spec.payload_matrix_bytes and link_floor > 0.0:
                link_floor = min(link_floor, (2 * (count - 1) * spec.payload_bytes / count) / (route.endpoint_peak_gbps * 1_000.0))
        elif local:
            read = write = local
            stages.append(LeafStageSpec("self_copy", _memory_work(is_aiv, local, local)))

        total = ResourceWorkTerms(
            aicpu_ms=sum(stage.work.aicpu_ms for stage in stages),
            aiv_ops_by_dtype=((precision, vector),) if vector else (),
            mte2_aiv_bytes=sum(st.work.mte2_aiv_bytes for st in stages),
            mte3_bytes=sum(st.work.mte3_bytes for st in stages),
            extended=tuple(term for stage in stages for term in stage.work.extended if term.pipe == "sdma"),
            hbm_read_bytes=read, hbm_write_bytes=write, hccl_bytes=sent,
        )
        compute = total.vector_time_us(dict(hw.vector_peaks_tflops)) if vector and is_aiv else 0.0
        if skew_ns:
            arrival = "wait_rank_ready_skew"
            successors = {edge.dst_stage for edge in edges}
            edges.extend(SyncEdge(arrival, stage.stage_id, "control") for stage in stages if stage.stage_id not in successors)
            stages.insert(0, LeafStageSpec(arrival, latency_ms=skew_ns / 1_000_000.0, stage_role=StageRole.RANK_READY_SKEW))
        hbm = (
            _hbm_floor(hw, min(read, spec.payload_bytes), min(write, spec.payload_bytes))
            if collective == "allreduce" and not spec.payload_matrix_bytes else _hbm_floor(hw, read, write)
        )
        bound = TheoreticalLowerBound(compute, hbm, link_floor, startup, l_star_us=max(compute, hbm, link_floor, startup))
        lineage = CaptureAndCalibrationLineage(
            op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol,
            "AIV" if is_aiv else "HCCL", capture, bound, upstream_source_ref=abi.upstream_source_ref,
        )
        return LeafExecutionProgram(
            op.occurrence_key, op.family, abi.implementation_id, "dag", total, lineage, stream,
            emitted_ports=op.output_ports, stages=tuple(stages), sync_edges=tuple(edges),
            floor=LowerBoundFloor(minimum_ms=link_floor / 1_000.0),
            memory_delta=MemoryFootprintDelta(workspace_peak_bytes=op.workspace_bytes, l2_miss_bytes=read + write, hbm_read_bytes=read, hbm_write_bytes=write),
        )


_COLLECTIVE_LEAF: Final[CollectiveLeaf] = CollectiveLeaf()

COLLECTIVES_DESCRIPTOR = LeafKernelDescriptor(
    "collectives", frozenset({"collective", "vector_norm"}),
    frozenset({"allreduce", "allgather", "reduce_scatter", "alltoall", "alltoallv", "broadcast", "send", "recv", "direct_peer", *_ABI_COLLECTIVES}),
    _COLLECTIVE_LEAF,
    frozenset({"quantized_allreduce", "pcp_w8a8_quantized_allgather", "aclgraph_decode_capture", "async_scheduling", "enable_chunked_prefill"}),
    upstream_sources=("hicann/hccl/src/ops/op_common/selector/selector_engine.cc",),
)

AICPU_COMM_LEAF_DESCRIPTOR = LeafKernelDescriptor("aicpu_comm", frozenset({"aicpu_comm"}), frozenset({_AICPU_COMM_IMPL_ID}), _COLLECTIVE_LEAF)
