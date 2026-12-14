# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Arch22 (A3) MC2 DispatchV2/CombineV2 stage builders and shared EP helpers.

[Role] Model Arch22 MoeDistributeDispatchV2 (SendCumSum+AllToAllDispatch ||
  CalCumSum -> PIPE_ALL -> LocalWindowCopy) and MoeDistributeCombineV2
  (ExpertAlltoAllDispatchCopyAdd -> PIPE_ALL -> LocalWindowCopy) with active
  AIV core placement, window HBM traffic, and declared output scale conservation.
[Invariants] Strictly directional tx/rx fabric flows; no padded capacity
  over-reads on CombineV2; declared output activation_scales ports emit full
  scale-conservation writes.
[Timeouts & Locks] Pure in-memory calculations; no locks or I/O.
[Side-Effect Policy] Returns immutable stage lists, sync edges, and layouts.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil
from typing import Final, Literal, Protocol

from mindie_agent.sim.ir import PortName, ResolvedHardwareEnv
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    DirectionalHbmAccess,
    LeafStageSpec,
    ResourceWorkTerms,
    StageRole,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import MoeDispatchKernelSpec
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.operators.collectives.fabric_physics import (
    CollectiveKind,
    DirectedPeerFlow,
    FabricRouteBinding,
)

from .row_layout import (
    _COUNT_SYNC_RECORD_ELEMS,
    _STATUS_POLL_VECTOR_OPS_PER_EXPERT,
    COMM_QUANT_MODE_INT8,
    COMM_QUANT_MODE_MX,
    COMM_QUANT_OPS_PER_ELEMENT,
    EXPERTS_PER_COUNT_CORE_TARGET,
    FP32_SCALE_BYTES,
    FRAME_FLAG_BYTES,
    INT8_QUANT_OPS,
    INT32_BYTES,
    MAX_COUNT_CORES,
    TRIPLE_META_BYTES,
    UB_ALIGN_BYTES,
    _flag_accesses,
    aiv_triple_placement,
    port_accesses,
    row_bytes,
    wire_row_geometry,
)

__all__ = (
    "PeerTraffic",
    "aiv_count",
    "build_a3_combine_v2",
    "build_a3_dispatch_v2",
    "quantize_ops",
    "resolve_expert_totals",
    "v3_rows",
    "v3_window_writes",
    "window_read",
)

_PREFIX_OPS_PER_ID: Final[int] = 4


@dataclass(frozen=True, slots=True)
class PeerTraffic:
    """Directed EP peer transfer byte totals for one kernel invocation."""

    send: float = 0
    receive: float = 0
    busiest_peer: float = 0

    @property
    def directional_bytes(self) -> float:
        return max(self.send, self.receive)


class _ResolvePeerFlows(Protocol):
    def __call__(
        self,
        op: PhysicalKernelOp,
        spec: MoeDispatchKernelSpec,
        row: int,
        *,
        combine: bool,
        gather: bool,
        status_per_peer: int = 0,
    ) -> tuple[tuple[DirectedPeerFlow, ...], tuple[DirectedPeerFlow, ...], PeerTraffic]: ...


class _EmitMc2Wire(Protocol):
    def __call__(
        self,
        op: PhysicalKernelOp,
        hw: ResolvedHardwareEnv,
        spec: MoeDispatchKernelSpec,
        outgoing: tuple[DirectedPeerFlow, ...],
        incoming: tuple[DirectedPeerFlow, ...],
        traffic: PeerTraffic,
        *,
        stage_prefix: str,
        collective: CollectiveKind,
        off_chip: bool,
        charge_startup: bool,
        routed_chunks: int = 1,
        status_bytes_per_peer: int = 0,
        active_aiv_units: int = 0,
        reduced_bytes: int = 0,
        reduce_precision: ComputePrecision = "bf16",
        reduce_block_bytes: int = 2,
    ) -> tuple[tuple[LeafStageSpec, ...], tuple[SyncEdge, ...], float, FabricRouteBinding | None]: ...


def aiv_count(hw: ResolvedHardwareEnv) -> int:
    if hw.microarch.present:
        return hw.microarch.value.aiv_count
    return hw.dispatch_envelope.value.aiv_count if hw.dispatch_envelope.present else 0


def resolve_expert_totals(spec: MoeDispatchKernelSpec, ep: int) -> tuple[int, int, int]:
    routing = spec.routing.value if spec.routing.present else None
    if routing is not None and routing.num_physical_experts > 0:
        total = routing.num_physical_experts
    elif routing is not None and routing.per_expert_token_counts:
        total = len(routing.per_expert_token_counts) * max(1, ep)
    else:
        total = spec.mc2_experts.value_or(max(1, ep))
    per_rank = max(1, total // max(1, ep))
    return total, per_rank, max(1, ep * per_rank)


def v3_rows(spec: MoeDispatchKernelSpec, top_k: int) -> int:
    if spec.routing.present:
        return spec.routing.value.local_received_tokens
    return spec.local_expert_rows.value_or(ceil(spec.tokens * top_k))


def v3_window_writes(
    stages: tuple[LeafStageSpec, ...], issued: int, received: int, owners: tuple[int, ...],
) -> tuple[LeafStageSpec, ...]:
    """AIV writes UB directly to each peer's window, including the local slot."""
    windows = [s for s in stages if any(t.fabric.present for t in s.work.extended)]
    if not windows:
        windows = [stages[-1]]
    count = len(windows)
    index = 0
    out: list[LeafStageSpec] = []
    for stage in stages:
        if index < count and stage is windows[index]:
            tx = issued // count + (index < issued % count)
            rx = received // count + (index < received % count)
            stage = replace(
                stage,
                work=replace(stage.work, mte3_bytes=tx, hbm_write_bytes=rx),
                placement=aiv_triple_placement(owners),
                coupled=True,
            )
            index += 1
        out.append(stage)
    return tuple(out)


def window_read(die: int, amount: int, sector: int) -> tuple[DirectionalHbmAccess, ...]:
    return (DirectionalHbmAccess(die, "read", amount, amount, 0, amount, sector, amount, "mte2_aiv"),) if amount else ()


def quantize_ops(op: PhysicalKernelOp, spec: MoeDispatchKernelSpec, mode: int, *, combine: bool, gather: bool) -> float:
    materialized = bool(op.input_ports and op.input_ports[0].quant_already_materialized)
    int8_dispatch = not (combine or gather) and mode == COMM_QUANT_MODE_INT8
    quantizes = mode == COMM_QUANT_MODE_MX or (mode == COMM_QUANT_MODE_INT8 and not combine)
    quant = COMM_QUANT_OPS_PER_ELEMENT * spec.tokens * spec.hidden_size if quantizes and not materialized else 0.0
    if int8_dispatch and not materialized:
        quant = spec.tokens * (INT8_QUANT_OPS * spec.hidden_size - 1)
    if combine and mode == COMM_QUANT_MODE_MX:
        quant += (spec.routing.value.local_received_tokens if spec.routing.present else spec.tokens) * spec.hidden_size
    return float(quant)


def _a3_v2_ports(
    op: PhysicalKernelOp, ports: tuple[TensorPortContract, ...], total: int, sector: int,
    direction: Literal["read", "write"], *, rows: int, data_row_bytes: int, combine: bool,
) -> tuple[DirectionalHbmAccess, ...]:
    """Transfer active A3 V2 payload rows & metadata while conserving declared output scale ports."""
    if not ports:
        return port_accesses(op, (), total, sector, direction, payload_only=True)
    pipe: Literal["mte2_aiv", "mte3"] = "mte2_aiv" if direction == "read" else "mte3"
    has_expert_scales = any(p.port_name == "expert_scales" for p in op.input_ports)
    accesses: list[DirectionalHbmAccess] = []
    for port in ports:
        if port.onchip_ub_resident or not port.physical_bytes:
            continue
        size = min(port.payload_bytes, port.physical_bytes)
        name = port.port_name
        if name in {"assist_info", "assist_info_for_combine"}:
            size = min(size, rows * TRIPLE_META_BYTES)
        elif name == "expand_scales":
            size = min(size, rows * FP32_SCALE_BYTES) if has_expert_scales else 0
        elif not combine and direction == "write" and name == "output" and data_row_bytes > 0:
            size = min(size, rows * data_row_bytes)
        elif combine and direction == "read" and name == "weights":
            continue
        if size > 0:
            accesses.append(DirectionalHbmAccess(
                op.occurrence_key[2], direction, size, size, 0, size, sector, size, pipe,
                operand_port=Slot.of(PortName(name)),
            ))
    return tuple(accesses)


def build_a3_dispatch_v2(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, spec: MoeDispatchKernelSpec,
    mode: int, ingress: int, egress: int, *,
    resolve_flows: _ResolvePeerFlows, emit_wire: _EmitMc2Wire,
) -> tuple[tuple[LeafStageSpec, ...], tuple[SyncEdge, ...], float]:
    """Arch22 MoeDistributeDispatchV2: SendCumSum+AllToAllDispatch || CalCumSum -> PIPE_ALL -> LocalWindowCopy."""
    abi = op.abi_binding
    routing = spec.routing.value if spec.routing.present else None
    ep = len(op.hccl_group.value.ranks) if op.hccl_group.present else 1
    n_aiv = aiv_count(hw)
    top_k = routing.top_k if routing is not None else spec.top_k
    total_experts, experts_per_rank, rscv_status_num = resolve_expert_totals(spec, ep)
    tokens, recv_rows = ceil(spec.tokens), v3_rows(spec, top_k)
    ids = tokens * top_k
    if n_aiv >= 2:
        cumsum_cores = min(max(1, total_experts // EXPERTS_PER_COUNT_CORE_TARGET), n_aiv // 2, MAX_COUNT_CORES, rscv_status_num)
        send_limit = max(1, n_aiv - cumsum_cores)
        send_owners = tuple(range(min(send_limit, max(1, ids))))
        count_owners = tuple(range(send_limit, n_aiv))
    else:
        send_owners = tuple(range(max(0, n_aiv)))
        count_owners = send_owners
    drain_owners = tuple(range(max(1, min(n_aiv, recv_rows)))) if n_aiv else ()
    wire, blocks = wire_row_geometry(spec, hw, mode, combine=False, framed=True)
    a3_fullmesh = (
        (abi.mc2_comm_alg in {"fullmesh", "fullmesh_v2"} or spec.mc2_comm_alg == "fullmesh_v2")
        and routing is not None and not spec.native_peer_bytes
    )
    status_per_peer = (
        (spec.status_bytes if spec.status_bytes > 0 else UB_ALIGN_BYTES * len(routing.per_expert_token_counts))
        if a3_fullmesh and routing is not None else 0
    )
    outgoing, incoming, traffic = resolve_flows(op, spec, wire, combine=False, gather=False, status_per_peer=status_per_peer)
    wire_stages, wire_edges, link_us, route = emit_wire(
        op, hw, spec, outgoing, incoming, traffic, stage_prefix="peer_transfer", collective="mc2_dispatch",
        off_chip=False, charge_startup=True, routed_chunks=spec.internal_chunks,
        status_bytes_per_peer=status_per_peer or experts_per_rank * INT32_BYTES, active_aiv_units=len(send_owners),
    )
    wire_stages = v3_window_writes(wire_stages, ids * wire, recv_rows * wire, send_owners)
    sector, die = (hw.microarch.value.l2_sector_bytes if hw.microarch.present else 1), op.occurrence_key[2]
    quantize = quantize_ops(op, spec, mode, combine=False, gather=False)
    prefixes = max(0, ids - top_k)
    send_ops = quantize + float(_PREFIX_OPS_PER_ID * (top_k + ids - 1) * prefixes // 2 - prefixes)
    in_reads = _a3_v2_ports(op, op.input_ports, ingress, sector, "read", rows=tokens, data_row_bytes=0, combine=False)
    in_read_b = sum(a.miss_bytes for a in in_reads)
    send_stage = LeafStageSpec(
        "dispatch_send",
        ResourceWorkTerms(hbm_read_bytes=in_read_b, mte2_aiv_bytes=in_read_b,
                          aiv_ops=send_ops, aiv_ops_by_dtype=(("fp32", send_ops),) if send_ops else ()),
        placement=aiv_triple_placement(send_owners), hbm_accesses=in_reads,
    )
    cumsum_cores = len(count_owners) if n_aiv >= 2 else 1
    s_read = (rscv_status_num + cumsum_cores * cumsum_cores + max(1, n_aiv) * cumsum_cores) * UB_ALIGN_BYTES
    s_write = s_read + total_experts * INT32_BYTES
    s_ops = float(rscv_status_num * _STATUS_POLL_VECTOR_OPS_PER_EXPERT + cumsum_cores * _COUNT_SYNC_RECORD_ELEMS * max(1, n_aiv))
    count_stage = LeafStageSpec(
        "dispatch_count_cumsum",
        ResourceWorkTerms(aiv_ops=s_ops, aiv_ops_by_dtype=(("fp32", s_ops),),
                          hbm_read_bytes=s_read, hbm_write_bytes=s_write, mte2_aiv_bytes=s_read, mte3_bytes=s_write),
        latency_ms=route.aiv_barrier_us / 1_000.0 if route is not None else 0.0,
        placement=aiv_triple_placement(count_owners),
    )
    if mode == COMM_QUANT_MODE_INT8:
        data_out_row = row_bytes(spec.hidden_size, "int8")
    else:
        data_out_row = row_bytes(spec.hidden_size, spec.dispatch_dtype)
    out_writes = _a3_v2_ports(op, op.output_ports, egress, sector, "write", rows=recv_rows, data_row_bytes=data_out_row, combine=False)
    out_write_b = sum(a.aligned_bytes for a in out_writes)
    win_read_b, flag_b = recv_rows * wire, recv_rows * blocks * FRAME_FLAG_BYTES
    f_read, f_write = _flag_accesses(die, flag_b, sector)
    drain_stage = LeafStageSpec(
        "dispatch_local_copy",
        ResourceWorkTerms(hbm_read_bytes=win_read_b + flag_b, hbm_write_bytes=out_write_b + flag_b,
                          mte2_aiv_bytes=win_read_b + flag_b, mte3_bytes=out_write_b + flag_b),
        placement=aiv_triple_placement(drain_owners),
        hbm_accesses=(*f_read, *window_read(die, win_read_b, sector), *out_writes, *f_write),
    )
    extra_stages: list[LeafStageSpec] = []
    edges: list[SyncEdge] = list(wire_edges)
    status_flight_ms = (route.physical_hop_us + route.status_sync_us) / 1_000.0 if route is not None else 0.0
    if status_flight_ms > 0.0:
        flight_stage = LeafStageSpec("dispatch_status_flight", latency_ms=status_flight_ms, keep_empty=True, stage_role=StageRole.RANK_BARRIER)
        extra_stages.append(flight_stage)
        edges.extend((SyncEdge(send_stage.stage_id, flight_stage.stage_id, "control"), SyncEdge(flight_stage.stage_id, count_stage.stage_id, "control")))
    else:
        edges.append(SyncEdge(send_stage.stage_id, count_stage.stage_id, "control"))
    edges.append(SyncEdge(send_stage.stage_id, wire_stages[0].stage_id, "data"))
    bar_ms = route.aiv_barrier_us / 1_000.0 if route is not None else 0.0
    if bar_ms > 0.0:
        pipe_all = LeafStageSpec("dispatch_pipe_all", latency_ms=bar_ms, keep_empty=True, stage_role=StageRole.RANK_BARRIER)
        extra_stages.append(pipe_all)
        edges.extend((
            SyncEdge(wire_stages[-1].stage_id, pipe_all.stage_id, "data"),
            SyncEdge(count_stage.stage_id, pipe_all.stage_id, "control"),
            SyncEdge(pipe_all.stage_id, drain_stage.stage_id, "control"),
        ))
    else:
        edges.extend((SyncEdge(wire_stages[-1].stage_id, drain_stage.stage_id, "data"), SyncEdge(count_stage.stage_id, drain_stage.stage_id, "control")))
    return (send_stage, *wire_stages, count_stage, *extra_stages, drain_stage), tuple(edges), link_us


def build_a3_combine_v2(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, spec: MoeDispatchKernelSpec,
    mode: int, ingress: int, egress: int, *,
    resolve_flows: _ResolvePeerFlows, emit_wire: _EmitMc2Wire,
) -> tuple[tuple[LeafStageSpec, ...], tuple[SyncEdge, ...], float]:
    """Arch22 MoeDistributeCombineV2: ExpertAlltoAllDispatchCopyAdd -> PIPE_ALL -> LocalWindowCopy."""
    routing = spec.routing.value if spec.routing.present else None
    ep = len(op.hccl_group.value.ranks) if op.hccl_group.present else 1
    n_aiv = aiv_count(hw)
    top_k = routing.top_k if routing is not None else spec.top_k
    tokens = ceil(spec.tokens)
    wire, _ = wire_row_geometry(spec, hw, mode, combine=True, framed=True)
    outgoing, incoming, traffic = resolve_flows(op, spec, wire, combine=True, gather=False)
    if routing is not None:
        sent_rows = routing.local_received_tokens
        sent_window_b, recv_rows = sent_rows * wire, tokens * top_k
        recv_window_b = recv_rows * wire
    else:
        sent_window_b = round(traffic.send * ep / (ep - 1)) if ep > 1 and traffic.send > 0.0 else spec.local_expert_rows.value_or(tokens * top_k) * wire
        recv_window_b = round(traffic.receive * ep / (ep - 1)) if ep > 1 and traffic.receive > 0.0 else tokens * top_k * wire
        sent_rows = max(1, ceil(sent_window_b / wire)) if sent_window_b else 0
        recv_rows = max(1, ceil(recv_window_b / wire)) if recv_window_b else 0
    send_owners = tuple(range(max(1, min(n_aiv, sent_rows)))) if n_aiv else ()
    recv_owners = tuple(range(max(1, min(n_aiv, tokens)))) if n_aiv else ()
    wire_stages, wire_edges, link_us, route = emit_wire(
        op, hw, spec, outgoing, incoming, traffic, stage_prefix="peer_transfer", collective="mc2_combine",
        off_chip=False, charge_startup=True, routed_chunks=spec.internal_chunks, active_aiv_units=len(send_owners),
    )
    wire_stages = v3_window_writes(wire_stages, sent_window_b, recv_window_b, send_owners)
    sector, die = (hw.microarch.value.l2_sector_bytes if hw.microarch.present else 1), op.occurrence_key[2]
    in_reads = _a3_v2_ports(op, op.input_ports, ingress, sector, "read", rows=sent_rows, data_row_bytes=0, combine=True)
    in_read_b = sum(a.miss_bytes for a in in_reads)
    quantize = quantize_ops(op, spec, mode, combine=True, gather=False)
    send_stage = LeafStageSpec(
        "combine_send",
        ResourceWorkTerms(hbm_read_bytes=in_read_b, mte2_aiv_bytes=in_read_b,
                          aiv_ops=quantize, aiv_ops_by_dtype=(("fp32", quantize),) if quantize else ()),
        placement=aiv_triple_placement(send_owners), hbm_accesses=in_reads,
    )
    flag_b = recv_rows * UB_ALIGN_BYTES
    f_read, f_write = _flag_accesses(die, flag_b, sector)
    score_ports = tuple(p for p in op.input_ports if p.port_name == "weights")
    score_accesses = port_accesses(op, score_ports, tokens * top_k * FP32_SCALE_BYTES, sector, "read", payload_only=True)
    score_read_b = sum(a.miss_bytes for a in score_accesses)
    out_writes = _a3_v2_ports(op, op.output_ports, egress, sector, "write", rows=tokens, data_row_bytes=0, combine=True)
    out_write_b = sum(a.aligned_bytes for a in out_writes)
    reduction = float(spec.hidden_size * spec.tokens * (2 * top_k - 1))
    recv_read_b = recv_window_b + flag_b + score_read_b
    drain_stage = LeafStageSpec(
        "combine_local_copy",
        ResourceWorkTerms(aiv_ops=reduction, aiv_ops_by_dtype=(("fp32", reduction),) if reduction else (),
                          hbm_read_bytes=recv_read_b, hbm_write_bytes=out_write_b + flag_b,
                          mte2_aiv_bytes=recv_read_b, mte3_bytes=out_write_b + flag_b),
        placement=aiv_triple_placement(recv_owners),
        hbm_accesses=(*f_read, *window_read(die, recv_window_b, sector), *score_accesses, *out_writes, *f_write),
    )
    bar_ms = route.aiv_barrier_us / 1_000.0 if route is not None else 0.0
    if bar_ms > 0.0:
        pipe_all = LeafStageSpec("combine_pipe_all", latency_ms=bar_ms, keep_empty=True, stage_role=StageRole.RANK_BARRIER)
        edges = (
            SyncEdge(send_stage.stage_id, wire_stages[0].stage_id, "data"),
            *wire_edges,
            SyncEdge(wire_stages[-1].stage_id, pipe_all.stage_id, "data"),
            SyncEdge(pipe_all.stage_id, drain_stage.stage_id, "control"),
        )
        return (send_stage, *wire_stages, pipe_all, drain_stage), edges, link_us
    edges = (
        SyncEdge(send_stage.stage_id, wire_stages[0].stage_id, "data"),
        *wire_edges,
        SyncEdge(wire_stages[-1].stage_id, drain_stage.stage_id, "data"),
    )
    return (send_stage, *wire_stages, drain_stage), edges, link_us
