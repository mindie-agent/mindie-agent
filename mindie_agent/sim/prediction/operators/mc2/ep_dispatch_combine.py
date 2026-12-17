# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""EP MC2 DispatchV2/V3 and CombineV2/V3 framing, status sync, and fabric exchange.

[Role] Model A5 480B+32B=512B split-block framing, symmetric STATUS_SPACE count
  and CumSum soft-sync, active AIV core partitioning on (aiv, mte2_aiv, mte3),
  and directional fabric exchange routed through ``fabric_physics.py``.
[Invariants] Strictly directional tx/rx FabricPortKeys; zero legacy cost-scalar reads;
  zero double-scaling of PipeCapTerm against placed AIV cores.
[Timeouts & Locks] Pure in-memory calculations; no locks or I/O.
[Side-Effect Policy] Returns immutable stage lists, sync edges, and layouts.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import replace
from math import ceil
from typing import Final, Literal

from mindie_agent.sim.ir import PortName, ResolvedHardwareEnv
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    DeliveryTerm,
    DirectionalHbmAccess,
    LeafStageSpec,
    PipeCapTerm,
    PipePlacement,
    PipeWorkTerm,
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
    WireExchangeEmission,
    WireExchangeOptions,
    WireRoundTraffic,
    emit_wire_exchange_stages,
    resolve_fabric_route,
    resolve_hccl_executor,
)
from mindie_agent.sim.schema.common import ModelingError, align_up
from mindie_agent.sim.schema.datapath import SourceRef

from .dispatch_v2 import (
    PeerTraffic as _Traffic,
)
from .dispatch_v2 import (
    aiv_count as _aiv_count,
)
from .dispatch_v2 import (
    build_a3_combine_v2 as _build_a3_combine_v2,
)
from .dispatch_v2 import (
    build_a3_dispatch_v2 as _build_a3_dispatch_v2,
)
from .dispatch_v2 import (
    quantize_ops as _quantize_ops,
)
from .dispatch_v2 import (
    resolve_expert_totals as _resolve_expert_totals,
)
from .dispatch_v2 import (
    v3_rows as _v3_rows,
)
from .dispatch_v2 import (
    v3_window_writes as _v3_window_writes,
)
from .dispatch_v2 import (
    window_read as _window_read,
)
from .row_layout import (
    _COMBINE_FLAG_ELEMS_PER_BLOCK,
    _COMBINE_FLAG_MASK_LANES,
    _COUNT_SYNC_RECORD_ELEMS,
    _HIERARCHY_HOP_LEVELS,
    _LOW_BATCH_SEND_FACTOR,
    _MX_COMBINE_MODES,
    _MX_FLAG_BYTES,
    _STATUS_POLL_VECTOR_OPS_PER_EXPERT,
    ALL_TO_ALL_MAX_CORE_NUM,
    COMBINE_MAX_RECV_AIV,
    COMM_QUANT_MODE_INT8,
    COMM_QUANT_MODE_MX,
    COMM_QUANT_MODE_MX_E5M2,
    COMM_QUANT_MODE_PASSTHROUGH,
    COMM_QUANT_OPS_PER_ELEMENT,
    EXPERT_STATUS_RECORD_BYTES,
    EXPERTS_PER_COUNT_CORE_TARGET,
    FLOAT_ROWS,
    FP8_QUANT_OPS,
    FP32_SCALE_BYTES,
    FRAME_FLAG_BYTES,
    FRAME_PAYLOAD_BYTES,
    FRAME_WIRE_BYTES,
    GROUP_SEND_MIN_GROUPS,
    GROUP_SEND_RANK_NUM,
    INT8_QUANT_OPS,
    INT32_BYTES,
    INT64_BYTES,
    MAX_COUNT_CORES,
    MX32_TILE_ELEMS,
    MX_GROUP_SIZE,
    MX_SOURCE,
    PERGROUP_SMOOTH_MAX_CORE_NUM,
    SERIAL_MODE_MAX_BS_PER_RANK,
    SERIAL_MODE_MAX_EP_WORLD_SIZE,
    SOURCE,
    TRIPLE_META_BYTES,
    UB_ALIGN_BYTES,
    RowLayout,
    _flag_accesses,
    _max_batch_per_rank,
    aiv_triple_placement,
    combine_layout,
    dispatch_layout,
    mx32_work,
    native_mc2_quant_mode,
    port_accesses,
    ports_bytes,
    precision,
    row_bytes,
    row_format,
    wire_row_geometry,
)

__all__ = (
    "ALL_TO_ALL_MAX_CORE_NUM", "COMBINE_MAX_RECV_AIV", "COMBINE_V2_A5_SOURCE", "COMBINE_V3_A5_SOURCE",
    "COMM_QUANT_MODE_INT8", "COMM_QUANT_MODE_MX", "COMM_QUANT_MODE_MX_E5M2",
    "COMM_QUANT_MODE_PASSTHROUGH", "COMM_QUANT_OPS_PER_ELEMENT", "DISPATCH_V2_A5_SOURCE",
    "DISPATCH_V3_A5_SOURCE", "EXPERTS_PER_COUNT_CORE_TARGET", "EXPERT_STATUS_RECORD_BYTES", "FLOAT_ROWS",
    "FP32_SCALE_BYTES", "FP8_QUANT_OPS", "FRAME_FLAG_BYTES", "FRAME_PAYLOAD_BYTES", "FRAME_WIRE_BYTES",
    "GROUP_SEND_MIN_GROUPS", "GROUP_SEND_RANK_NUM", "INT32_BYTES", "INT64_BYTES", "INT8_QUANT_OPS",
    "MAX_COUNT_CORES", "MX32_TILE_ELEMS", "MX_GROUP_SIZE", "MX_SOURCE", "PERGROUP_SMOOTH_MAX_CORE_NUM",
    "RowLayout", "SERIAL_MODE_MAX_BS_PER_RANK", "SERIAL_MODE_MAX_EP_WORLD_SIZE", "SOURCE", "SOURCE_REFS",
    "TARGET_BACKEND", "TRIPLE_META_BYTES", "UB_ALIGN_BYTES", "aiv_triple_placement",
    "build_ep_dispatch_combine_program", "combine_layout", "dispatch_layout", "emit_mc2_wire_stages",
    "fold_pure_sync_stages", "merge_wire_emission", "mx32_work", "native_mc2_quant_mode",
    "port_accesses", "ports_bytes", "precision", "resolve_peer_flows", "row_bytes", "row_format",
    "split_wire_emission", "wire_row_geometry",
)

TARGET_BACKEND: Final[str] = "ascend"
_PREFIX_OPS_PER_ID: Final[int] = 4
_COMBINE_CAST_WEIGHT_ADD: Final[int] = 3
_LEADING_SYNC_ROLES: Final[frozenset[StageRole]] = frozenset({
    StageRole.RANK_BARRIER, StageRole.WIRE_STARTUP, StageRole.CCU_PRESYNC, StageRole.CCU_POSTSYNC,
})

_OPS_TRANSFORMER_REPO: Final[str] = "cann/ops-transformer"
_OPS_TRANSFORMER_REV: Final[str] = "db1f92d4c8e678068b6ab546a7179606caafcabf"
DISPATCH_V2_A5_SOURCE: Final[SourceRef] = SourceRef(
    _OPS_TRANSFORMER_REPO, _OPS_TRANSFORMER_REV,
    "mc2/moe_distribute_dispatch_v2/op_kernel/arch35/moe_distribute_dispatch_v2_a5_full_mesh.h",
    "85c3036540b91074581fca9e46844ecaa664410eeba7cf1af4305a3484590d5d",
)
DISPATCH_V3_A5_SOURCE: Final[SourceRef] = SourceRef(
    _OPS_TRANSFORMER_REPO, _OPS_TRANSFORMER_REV,
    "mc2/moe_distribute_dispatch_v3/op_kernel/arch35/moe_distribute_dispatch_v3_apt.cpp",
    "9495bd4fa3ea1ab35541d2cebe6b79e5d49566e06873a1b21e5e6e9418007c36",
)
COMBINE_V2_A5_SOURCE: Final[SourceRef] = SourceRef(
    _OPS_TRANSFORMER_REPO, _OPS_TRANSFORMER_REV,
    "mc2/moe_distribute_combine_v2/op_kernel/arch35/moe_distribute_combine_v2_a5_mte.h",
    "71c45e3ec2e8740fde3d5a15fdf1677c54394bdc968cffb1e2c3b81de71f4ff8",
)
COMBINE_V3_A5_SOURCE: Final[SourceRef] = SourceRef(
    _OPS_TRANSFORMER_REPO, _OPS_TRANSFORMER_REV,
    "mc2/moe_distribute_combine_v3/op_host/op_tiling/arch35/moe_distribute_combine_v3_tiling_a5.cpp",
    "f334e7aadfa7254525589f3f1510b36bdea7490cc74f4564cbaa61ba28cbd8a8",
)
SOURCE_REFS: Final[tuple[SourceRef, ...]] = (
    DISPATCH_V2_A5_SOURCE, DISPATCH_V3_A5_SOURCE, COMBINE_V2_A5_SOURCE, COMBINE_V3_A5_SOURCE,
)

def _flows_from_counters(
    sends: Mapping[int, int], receives: Mapping[int, int],
) -> tuple[tuple[DirectedPeerFlow, ...], tuple[DirectedPeerFlow, ...], _Traffic]:
    outgoing = tuple(DirectedPeerFlow(peer, amount) for peer, amount in sorted(sends.items()) if amount > 0)
    incoming = tuple(DirectedPeerFlow(peer, amount) for peer, amount in sorted(receives.items()) if amount > 0)
    return outgoing, incoming, _Traffic(sum(sends.values()), sum(receives.values()), max((*sends.values(), *receives.values()), default=0))


def resolve_peer_flows(
    op: PhysicalKernelOp, spec: MoeDispatchKernelSpec, row: int, *,
    combine: bool, gather: bool, status_per_peer: int = 0,
) -> tuple[tuple[DirectedPeerFlow, ...], tuple[DirectedPeerFlow, ...], _Traffic]:
    """Resolve directional peer send/receive flows strictly from routing & native matrices."""
    group = op.hccl_group.value if op.hccl_group.present else None
    if group is None or len(group.ranks) < 2:
        return (), (), _Traffic()
    world, local = len(group.ranks), group.ranks.index(op.occurrence_key[2])
    if gather:
        per_peer = ceil(row * spec.tokens)
        sends = {peer: per_peer for peer in range(world) if peer != local and per_peer > 0}
        return _flows_from_counters(sends, dict(sends))
    matrix = spec.native_combine_peer_bytes if combine and spec.stage == "fused_dispatch_ffn_combine" else spec.native_peer_bytes
    if matrix:
        if len(matrix) != world or any(len(peers) != world for peers in matrix):
            raise ValueError("mc2_native_traffic_group_size_mismatch")
        row_sends, row_receives = matrix[local], tuple(peers[local] for peers in matrix)
        if combine and spec.mc2_experts.present and spec.comm_quant_mode in _MX_COMBINE_MODES:
            # Logical routing is hardware-independent and carries the full-row
            # packet size. Only hardware-bound combine may pack scales into flags.
            full = combine_layout(spec.hidden_size, dtype=row_format(spec.combine_dtype),
                                  comm_quant_mode=spec.comm_quant_mode).packet_bytes
            if row != full:
                row_sends = tuple(x * row / full for x in row_sends)
                row_receives = tuple(x * row / full for x in row_receives)
        out_f = tuple(DirectedPeerFlow(p, ceil(row_sends[p])) for p in range(world) if p != local and row_sends[p] > 0)
        in_f = tuple(DirectedPeerFlow(p, ceil(row_receives[p])) for p in range(world) if p != local and row_receives[p] > 0)
        return out_f, in_f, _Traffic(ceil(sum(row_sends)), ceil(sum(row_receives)), ceil(max((*row_sends, *row_receives))))
    routing = spec.routing.value if spec.routing.present else None
    if (
        spec.variant == "megamoe_fused" and routing is not None
        and not routing.ordered_routes and not routing.uniform_source_assignments
        and routing.routing_policy == "balanced"
    ):
        declared = spec.combine_link_bytes if combine else spec.dispatch_link_bytes
        if declared > 0:
            per_peer = ceil(declared / (world - 1))
            flows = tuple(DirectedPeerFlow(peer, per_peer) for peer in range(world) if peer != local)
            return flows, flows, _Traffic(ceil(declared), ceil(declared), per_peer)
    if routing is None:
        if spec.tokens:
            raise ValueError("mc2_communication_requires_ordered_routes")
        return (), (), _Traffic()
    if (
        not routing.ordered_routes
        and not routing.peer_assignment_rows
        and not routing.uniform_source_assignments
        and (spec.tokens or routing.global_routed_tokens)
    ):
        raise ValueError("mc2_communication_requires_ordered_routes")
    if routing.ep_world_size != world:
        raise ValueError("mc2_routing_group_size_mismatch")
    send_counts: Counter[int] = Counter()
    recv_counts: Counter[int] = Counter()
    if not routing.ordered_routes and (routing.peer_assignment_rows or routing.uniform_source_assignments):
        out_cnt, in_cnt, _ = routing.uniform_rank_traffic(local)
        s_peers, r_peers = (in_cnt, out_cnt) if combine else (out_cnt, in_cnt)
        for peer, count in enumerate(s_peers):
            if peer != local and count:
                send_counts[peer] += ceil(count * row)
        for peer, count in enumerate(r_peers):
            if peer != local and count:
                recv_counts[peer] += ceil(count * row)
    else:
        for route in routing.ordered_routes:
            src, dst = (route.destination_rank, route.source_rank) if combine else (route.source_rank, route.destination_rank)
            if src != dst:
                if src == local:
                    send_counts[dst] += row
                if dst == local:
                    recv_counts[src] += row
    if status_per_peer > 0:
        for peer in range(world):
            if peer != local:
                send_counts[peer] += status_per_peer
                recv_counts[peer] += status_per_peer
    elif spec.status_bytes > 0:
        for peer in list(send_counts):
            send_counts[peer] += spec.status_bytes
        for peer in list(recv_counts):
            recv_counts[peer] += spec.status_bytes
    return _flows_from_counters(send_counts, recv_counts)


def _routing_traffic(
    op: PhysicalKernelOp, spec: MoeDispatchKernelSpec, row: int, *,
    combine: bool, gather: bool, status_per_peer: int = 0,
) -> _Traffic:
    return resolve_peer_flows(op, spec, row, combine=combine, gather=gather, status_per_peer=status_per_peer)[2]


def _split_flows(flows: tuple[DirectedPeerFlow, ...], parts: int, idx: int) -> tuple[DirectedPeerFlow, ...]:
    out: list[DirectedPeerFlow] = []
    for flow in flows:
        base, rem = divmod(flow.byte_count, parts)
        if (chunk := base + (1 if idx < rem else 0)) > 0:
            out.append(DirectedPeerFlow(flow.peer_rank_index, chunk, flow.explicit_port))
    return tuple(out)


def _effective_window_bytes(op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> int:
    if not (hw.runtime_env.present and op.hccl_group.present):
        return 0
    axis = op.hccl_group.value.group_id.partition(":")[0]
    return max(0, int(hw.runtime_env.value.effective_buffsize_bytes(axis))) if axis else 0


def _is_pure_sync_stage(stage: LeafStageSpec) -> bool:
    w = stage.work
    return not (
        w.aic_flops or w.aiv_ops or w.aiv_ops_by_dtype or w.extended or w.fabric_work
        or w.hbm_read_bytes or w.hbm_write_bytes or w.mte1_bytes or w.mte2_aic_bytes
        or w.mte2_aiv_bytes or w.mte3_bytes or w.fixpipe_bytes or w.aicpu_ms or stage.hbm_accesses
    )


def fold_pure_sync_stages(
    emission: WireExchangeEmission, *, extra_latency_ms_per_exchange: float = 0.0,
) -> tuple[tuple[LeafStageSpec, ...], tuple[SyncEdge, ...]]:
    """Keep serial startup/rendezvous stages separate from coupled wire exchange; drop zero-work stubs."""
    if not emission.stages:
        return (), ()
    kept: list[LeafStageSpec] = []
    pending_ms = 0.0
    for stage in emission.stages:
        if _is_pure_sync_stage(stage):
            if stage.latency_ms > 0.0:
                if stage.stage_role in _LEADING_SYNC_ROLES:
                    kept.append(stage)
                elif kept and kept[-1].work.extended:
                    kept[-1] = replace(kept[-1], latency_ms=kept[-1].latency_ms + stage.latency_ms)
                else:
                    pending_ms += stage.latency_ms
            continue
        if stage.work.extended:
            add_ms = pending_ms + extra_latency_ms_per_exchange
            pending_ms = 0.0
            kept.append(replace(stage, latency_ms=stage.latency_ms + add_ms) if add_ms > 0.0 else stage)
        else:
            kept.append(stage)
    if pending_ms > 0.0 and kept:
        kept[0] = replace(kept[0], latency_ms=kept[0].latency_ms + pending_ms)
    edges = tuple(
        SyncEdge(
            kept[i].stage_id, kept[i + 1].stage_id,
            "control" if (_is_pure_sync_stage(kept[i]) or _is_pure_sync_stage(kept[i + 1])) else "data",
        )
        for i in range(len(kept) - 1)
    )
    return tuple(kept), edges


def _wire_cap_amount(work: ResourceWorkTerms, pipe: str) -> float:
    if pipe == "hccl":
        return max(term.amount for term in work.extended if term.fabric.present)
    if pipe == "sdma":
        return sum(term.amount for term in work.extended if term.pipe == "sdma")
    if pipe == "hbm_w":
        return work.hbm_write_bytes
    raise ModelingError(f"mc2_wire_cap_not_supported:{pipe}")


def split_wire_emission(
    stage_id: str, emission: WireExchangeEmission,
) -> tuple[LeafStageSpec | None, LeafStageSpec | None, LeafStageSpec | None]:
    """Split a wave's WireExchangeEmission into (leading_sync, exchange, aicpu) stages."""
    if not emission.stages:
        return None, None, None
    aicpu_stage: LeafStageSpec | None = None
    by_resource: defaultdict[PipeWorkTerm, float] = defaultdict(float)
    service_ms: defaultdict[str, float] = defaultdict(float)
    aiv_by_dtype: defaultdict[ComputePrecision, float] = defaultdict(float)
    deliveries_map: defaultdict[str, float] = defaultdict(float)
    hbm_r = hbm_w = mte2_aiv = mte3 = lat_ms = sync_lat_ms = 0.0
    sync_role: StageRole = StageRole.RANK_BARRIER
    placement: tuple[PipePlacement, ...] = ()
    for stage in emission.stages:
        w = stage.work
        if _is_pure_sync_stage(stage):
            if stage.stage_role in _LEADING_SYNC_ROLES and stage.latency_ms > 0.0:
                sync_lat_ms += stage.latency_ms
                sync_role = stage.stage_role
            else:
                lat_ms += stage.latency_ms
            continue
        if w.aicpu_ms > 0.0 and not w.extended:
            aicpu_stage = stage
            continue
        lat_ms += stage.latency_ms
        hbm_r, hbm_w = hbm_r + w.hbm_read_bytes, hbm_w + w.hbm_write_bytes
        mte2_aiv, mte3 = mte2_aiv + w.mte2_aiv_bytes, mte3 + w.mte3_bytes
        for dtype, ops in w.aiv_ops_by_dtype:
            aiv_by_dtype[dtype] += ops
        for term in w.extended:
            by_resource[replace(term, amount=0.0)] += term.amount
        for cap in stage.caps:
            # Sequential protocol rounds share one wave. Preserve their sum
            # of service bounds even if the busiest peer changes. An atomic
            # P04 cap applies to its own writes, not the other round's output.
            service_ms[cap.pipe_name] += _wire_cap_amount(w, cap.pipe_name) / cap.max_rate
        for dlv in stage.deliveries:
            deliveries_map[dlv.counter_id] += dlv.amount
        if stage.placement and not placement:
            placement = stage.placement
    sync_stage = (
        LeafStageSpec(f"{stage_id}_rendezvous", latency_ms=sync_lat_ms, keep_empty=True, stage_role=sync_role)
        if sync_lat_ms > 0.0 else None
    )
    extended = tuple(replace(key, amount=v) for key, v in by_resource.items() if v > 0.0)
    if not extended and not aiv_by_dtype and not hbm_r and not hbm_w and lat_ms <= 0.0:
        return sync_stage, None, aicpu_stage
    work = ResourceWorkTerms(
        aiv_ops=sum(aiv_by_dtype.values()), aiv_ops_by_dtype=tuple(aiv_by_dtype.items()),
        mte2_aiv_bytes=mte2_aiv, mte3_bytes=mte3, hbm_read_bytes=hbm_r, hbm_write_bytes=hbm_w, extended=extended,
    )
    dlvs = tuple(DeliveryTerm(k, v) for k, v in deliveries_map.items() if v > 0.0)
    names: tuple[Literal["hccl", "sdma", "hbm_w"], ...] = ("hccl", "sdma", "hbm_w")
    caps = tuple(PipeCapTerm(pipe, _wire_cap_amount(work, pipe) / cost)
                 for pipe in names if (cost := service_ms[pipe]) > 0)
    exchange = LeafStageSpec(
        stage_id, work, latency_ms=lat_ms, latency_from_first_service=True, coupled=True,
        keep_empty=True, placement=placement, deliveries=dlvs, caps=caps, stage_role=StageRole.WIRE_EXCHANGE,
    )
    return sync_stage, exchange, aicpu_stage


def merge_wire_emission(
    stage_id: str, emission: WireExchangeEmission,
) -> tuple[LeafStageSpec | None, LeafStageSpec | None]:
    """Merge a wave's WireExchangeEmission into one exchange stage + optional nonzero AICPU stage."""
    sync_stage, exchange, aicpu_stage = split_wire_emission(stage_id, emission)
    if sync_stage is None:
        return exchange, aicpu_stage
    if exchange is None:
        return replace(sync_stage, stage_id=stage_id), aicpu_stage
    return replace(exchange, latency_ms=exchange.latency_ms + sync_stage.latency_ms), aicpu_stage


def emit_mc2_wire_stages(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, spec: MoeDispatchKernelSpec,
    outgoing: tuple[DirectedPeerFlow, ...], incoming: tuple[DirectedPeerFlow, ...], traffic: _Traffic, *,
    stage_prefix: str, collective: CollectiveKind, off_chip: bool, charge_startup: bool,
    routed_chunks: int = 1, status_bytes_per_peer: int = 0, active_aiv_units: int = 0,
    reduced_bytes: int = 0, reduce_precision: ComputePrecision = "bf16", reduce_block_bytes: int = 2,
) -> tuple[tuple[LeafStageSpec, ...], tuple[SyncEdge, ...], float, FabricRouteBinding | None]:
    """Emit directional tx/rx wire stages via ``fabric_physics.py`` (never ``bidir``)."""
    if not traffic.directional_bytes and not outgoing and not incoming:
        return (LeafStageSpec(stage_prefix, keep_empty=True),), (), 0.0, None
    if not op.hccl_group.present or op.hccl_group.value.fabric_tier == "infer":
        raise ValueError("mc2_communication_requires_fabric_tier")
    route = resolve_fabric_route(hw, op.hccl_group.value, local_die=op.occurrence_key[2])
    comm_dtype = row_format(spec.combine_dtype if collective == "mc2_combine" else spec.dispatch_dtype)
    executor = resolve_hccl_executor(
        op, hw, route, collective=collective, payload_bytes=round(traffic.directional_bytes),
        dtype=comm_dtype, reduce_op="sum" if reduced_bytes > 0 else "none",
    )
    hierarchy = op.abi_binding.mc2_comm_alg == "hierarchy" or spec.mc2_comm_alg == "hierarchy"
    chunks = max(1, routed_chunks)
    rounds: list[WireRoundTraffic] = []
    for c_idx in range(chunks):
        c_out, c_in = _split_flows(outgoing, chunks, c_idx), _split_flows(incoming, chunks, c_idx)
        base_r, rem_r = divmod(reduced_bytes, chunks)
        c_red = base_r + (1 if c_idx < rem_r else 0)
        tag = f"{stage_prefix}_{c_idx}" if chunks > 1 else stage_prefix
        st_b = status_bytes_per_peer if c_idx == 0 else 0
        if hierarchy:
            rounds.append(WireRoundTraffic(f"{tag}_local", c_out, c_in, status_bytes_per_peer=st_b))
            rounds.append(WireRoundTraffic(f"{tag}_remote", c_out, c_in, reduced_bytes=c_red))
        else:
            rounds.append(WireRoundTraffic(tag, c_out, c_in, reduced_bytes=c_red, status_bytes_per_peer=st_b))
    options = WireExchangeOptions(
        collective=collective, captured=op.capture_mode == "aclgraph_full",
        slice_window_bytes=_effective_window_bytes(op, hw), charge_startup=charge_startup,
        charge_memory_copy=off_chip, reduce_precision=reduce_precision,
        reduce_elements_per_block=1, reduce_block_bytes=max(1, reduce_block_bytes),
        active_aiv_units=active_aiv_units,
    )
    emission = emit_wire_exchange_stages(route, executor, rounds, options)
    extra_bar_ms = (route.aiv_barrier_us / 1_000.0) / _HIERARCHY_HOP_LEVELS if hierarchy else 0.0
    stages, edges = fold_pure_sync_stages(emission, extra_latency_ms_per_exchange=extra_bar_ms)
    return stages, edges, emission.link_floor_us, route


def _source_payload_passes(tokens: int, top_k: int, senders: int) -> int:
    """Count new token loads in arch35 SendIndexRange, without iterating routes."""
    # Two disjoint ranges per sender, each with a new lastTokenId. Longer
    # batches split only the remainder tokens at the midpoint of top-k.
    if tokens // senders >= _LOW_BATCH_SEND_FACTOR:
        return tokens + (tokens % senders if top_k > 1 else 0)
    segments = 2 * senders
    size, tail = divmod(tokens * top_k, segments)
    loads = 0
    for i in range(segments):
        start = i * size + min(i, tail)
        length = size + (i < tail)
        if length:
            loads += (start + length - 1) // top_k - start // top_k + 1
    return loads


def _dispatch_v3_core_partition(
    tokens: float, top_k: int, total_experts: int, rscv_status_num: int, ep: int, n_aiv: int, *,
    enable_group_send: bool, max_bs: int, scaling_down: bool, received: int,
) -> tuple[bool, tuple[int, ...], tuple[int, ...], tuple[int, ...], int, int]:
    """SetTilingDataAndCal and SendToMoeExpert, arch35 full mesh."""
    serial = not scaling_down and max_bs <= SERIAL_MODE_MAX_BS_PER_RANK and ep < SERIAL_MODE_MAX_EP_WORLD_SIZE
    if n_aiv < 2:
        owners = tuple(range(max(0, n_aiv)))
        return serial, owners, owners, owners, 1, ceil(tokens)
    if serial:
        cumsum, senders = min(n_aiv, rscv_status_num), n_aiv
        count_owners = tuple(range(cumsum))
    else:
        cumsum = min(max(1, total_experts // EXPERTS_PER_COUNT_CORE_TARGET), n_aiv // 2, MAX_COUNT_CORES, rscv_status_num)
        group_send = enable_group_send and ep > GROUP_SEND_MIN_GROUPS * GROUP_SEND_RANK_NUM and ep % GROUP_SEND_RANK_NUM == 0
        senders = n_aiv - cumsum if group_send else min(n_aiv - cumsum, ALL_TO_ALL_MAX_CORE_NUM)
        count_owners = tuple(range(senders, n_aiv))
    active = min(senders, max(1, ceil(tokens * top_k)))
    send_owners = tuple(range(senders - active, senders)) if serial else tuple(range(active))
    occupied = rscv_status_num * (1.0 - math.pow(1.0 - 1.0 / rscv_status_num, received))
    drain_owners = tuple(range(max(1, min(n_aiv, ceil(occupied)))))
    passes = _source_payload_passes(ceil(tokens), top_k, senders)
    return serial, send_owners, count_owners, drain_owners, cumsum, passes


def _combine_v3_core_partition(
    tokens: float, received_rows: int, blocks_per_token: int, n_aiv: int, *, subtoken_slice: bool, max_bs: int,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], float]:
    """SplitCoreCal and LocalWindowSplitCoreCal in arch35/*a5_mte.h."""
    if n_aiv < 2:
        owners = tuple(range(max(0, n_aiv)))
        return owners, owners, (), 1.0
    limit = min(COMBINE_MAX_RECV_AIV, n_aiv // 2)
    send = min(n_aiv - max(1, min(max_bs, limit)), received_rows)
    recv = n_aiv - send
    if subtoken_slice:
        recv = max(recv, min(max_bs * blocks_per_token, limit))
    late = n_aiv - recv
    rows = ceil(tokens)
    share = n_aiv * recv
    denominator = share + late * late
    early = min(rows, ceil(rows * share / (denominator * recv)) * recv)
    total = rows
    if subtoken_slice:
        total *= blocks_per_token
        early *= blocks_per_token
        if rows < recv < total:
            early = ceil(total * share / denominator)
    return (tuple(range(send)), tuple(range(late, late + min(early, recv))),
            tuple(range(min(late, total - early))), early / total if total else 1.0)


def _v3_ports(
    op: PhysicalKernelOp, ports: tuple[TensorPortContract, ...], total: int, sector: int,
    direction: Literal["read", "write"], *, rows: int, tokens: int, passes: int, n_aiv: int,
    reuse: bool, combine: bool,
) -> tuple[DirectionalHbmAccess, ...]:
    """Transfer actual payload rows and triples, never the receive allocation."""
    if not ports:
        return port_accesses(op, (), total, sector, direction)
    accesses = []
    for port in ports:
        if port.onchip_ub_resident or not port.physical_bytes:
            continue
        size = port.payload_bytes
        name = port.port_name
        if name == "assist_info_for_combine":
            size = rows * TRIPLE_META_BYTES
        if name == "expand_scales":
            # Not produced unless the optional expertScales input exists.
            size = rows * FP32_SCALE_BYTES if any(p.port_name == "expert_scales" for p in op.input_ports) else 0
        if combine and name == "weights":
            continue  # Owned by the receive-side FP32 weighted reduction.
        if size > port.physical_bytes:
            raise ModelingError(f"mc2_runtime_port_capacity_exceeded:{name}:{size}:{port.physical_bytes}")
        requested = size
        if not combine and direction == "read":
            if name == "ids":
                requested = n_aiv * size
            elif name in {"x", "payload", "norm", "activation", "input"} and tokens:
                requested = passes * size // tokens
        if requested:
            misses = min(requested, size) if reuse else requested
            accesses.append(DirectionalHbmAccess(
                op.occurrence_key[2], direction, requested, requested, requested - misses, misses, sector, misses,
                "mte2_aiv" if direction == "read" else "mte3", operand_port=Slot.of(PortName(name)),
            ))
    return tuple(accesses)


def _v3_quant_ops(mode: int, width: int, passes: int, *, materialized: bool) -> int:
    if materialized or not mode:
        return 0
    if mode in _MX_COMBINE_MODES:
        return passes * sum(mx32_work(align_up(width, MX32_TILE_ELEMS)).values())
    if mode == COMM_QUANT_MODE_INT8:
        return passes * (INT8_QUANT_OPS * width - 1)
    raise ModelingError(f"mc2_quant_mode_unsupported:{mode}")


def _build_a5_dispatch_v3(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, spec: MoeDispatchKernelSpec,
    mode: int, ingress: int, egress: int,
) -> tuple[tuple[LeafStageSpec, ...], tuple[SyncEdge, ...], float]:
    ep = len(op.hccl_group.value.ranks) if op.hccl_group.present else 1
    n_aiv = _aiv_count(hw)
    top_k = spec.routing.value.top_k if spec.routing.present else spec.top_k
    total_experts, experts_per_rank, rscv_status_num = _resolve_expert_totals(spec, ep)
    recv_rows, tokens = _v3_rows(spec, top_k), ceil(spec.tokens)
    ids = tokens * top_k
    use_serial, send_owners, count_owners, drain_owners, n_cumsum, passes = _dispatch_v3_core_partition(
        spec.tokens, top_k, total_experts, rscv_status_num, ep, n_aiv, enable_group_send=spec.enable_group_send,
        max_bs=_max_batch_per_rank(spec), scaling_down=spec.mc2_scaling_down, received=recv_rows,
    )
    wire, blocks = wire_row_geometry(spec, hw, mode, combine=False, framed=True, aiv_count=n_aiv)
    status_record = experts_per_rank * EXPERT_STATUS_RECORD_BYTES
    status_per_peer = 0 if spec.native_peer_bytes else status_record
    outgoing, incoming, traffic = resolve_peer_flows(op, spec, wire, combine=False, gather=False, status_per_peer=status_per_peer)
    wire_stages, wire_edges, link_us, route = emit_mc2_wire_stages(
        op, hw, spec, outgoing, incoming, traffic, stage_prefix="peer_transfer", collective="mc2_dispatch",
        off_chip=False, charge_startup=True, routed_chunks=spec.internal_chunks,
        status_bytes_per_peer=status_record, active_aiv_units=len(send_owners),
    )
    wire_stages = _v3_window_writes(wire_stages, ids * wire, recv_rows * wire, send_owners)
    sector, die = (hw.microarch.value.l2_sector_bytes if hw.microarch.present else 1), op.occurrence_key[2]
    status_b = rscv_status_num * EXPERT_STATUS_RECORD_BYTES
    cumsum_b = (n_cumsum if use_serial else n_cumsum * n_cumsum) * UB_ALIGN_BYTES
    ready_b = 0 if use_serial else max(1, n_aiv) * n_cumsum * UB_ALIGN_BYTES
    s_read = status_b + cumsum_b + ready_b
    s_write = s_read + total_experts * EXPERT_STATUS_RECORD_BYTES
    s_ops = float(rscv_status_num * _STATUS_POLL_VECTOR_OPS_PER_EXPERT + n_cumsum * _COUNT_SYNC_RECORD_ELEMS * (1 if use_serial else max(1, n_aiv)))
    count_stage = LeafStageSpec(
        "dispatch_count_cumsum",
        ResourceWorkTerms(aiv_ops=s_ops, aiv_ops_by_dtype=(("fp32", s_ops),), hbm_read_bytes=s_read, hbm_write_bytes=s_write, mte2_aiv_bytes=s_read, mte3_bytes=s_write),
        latency_ms=route.aiv_barrier_us / 1_000.0 if route is not None else 0.0,
        placement=aiv_triple_placement(count_owners),
    )
    materialized = bool(op.input_ports and op.input_ports[0].quant_already_materialized)
    quantize = _v3_quant_ops(mode, spec.hidden_size, passes, materialized=materialized)
    # CalTokenSendExpertCnt skips the first token. Subsequent prefixes
    # issue Subs, Abs, Mins and a reduction over all preceding IDs.
    prefixes = max(0, ids - top_k)
    prefix_ops = _PREFIX_OPS_PER_ID * (top_k + ids - 1) * prefixes // 2 - prefixes
    frame_ops = ids * blocks * FRAME_PAYLOAD_BYTES // INT32_BYTES
    send_ops = quantize + prefix_ops + frame_ops
    reuse = hw.microarch.present and ingress <= hw.microarch.value.l2_bytes * hw.microarch.value.l2_effective_fraction
    reads = _v3_ports(op, op.input_ports, ingress, sector, "read", rows=recv_rows, tokens=tokens, passes=passes,
                      n_aiv=n_aiv, reuse=reuse, combine=False)
    send_stage = LeafStageSpec(
        "dispatch_send",
        ResourceWorkTerms(hbm_read_bytes=sum(a.miss_bytes for a in reads), mte2_aiv_bytes=sum(a.aligned_bytes for a in reads),
                          aiv_ops=send_ops, aiv_ops_by_dtype=(("fp32", send_ops),) if send_ops else ()),
        placement=aiv_triple_placement(send_owners), hbm_accesses=reads,
        deliveries=(DeliveryTerm("mc2_source_loads", passes), DeliveryTerm("mc2_quant_ops", quantize)),
    )
    flag_b = recv_rows * blocks * FRAME_FLAG_BYTES
    data_b = recv_rows * blocks * FRAME_PAYLOAD_BYTES
    f_read, f_write = _flag_accesses(die, flag_b, sector)
    writes = _v3_ports(op, op.output_ports, egress, sector, "write", rows=recv_rows, tokens=tokens, passes=passes,
                       n_aiv=n_aiv, reuse=False, combine=False)
    publication = sum(a.aligned_bytes for a in writes)
    drain_stage = LeafStageSpec(
        "dispatch_local_copy",
        ResourceWorkTerms(hbm_read_bytes=flag_b + data_b, hbm_write_bytes=publication + flag_b,
                          mte2_aiv_bytes=flag_b + data_b, mte3_bytes=publication + flag_b),
        placement=aiv_triple_placement(drain_owners),
        hbm_accesses=(*f_read, *_window_read(die, data_b, sector), *writes, *f_write),
    )
    extra_stages: list[LeafStageSpec] = []
    edges = list(wire_edges)
    if use_serial:
        edges.append(SyncEdge(count_stage.stage_id, send_stage.stage_id, "control"))
    else:
        status_flight_ms = (
            (route.physical_hop_us + route.status_sync_us) / 1_000.0
            if route is not None else 0.0
        )
        if status_flight_ms > 0.0:
            flight_stage = LeafStageSpec(
                "dispatch_status_flight", latency_ms=status_flight_ms,
                keep_empty=True, stage_role=StageRole.RANK_BARRIER,
            )
            extra_stages.append(flight_stage)
            edges.extend((
                SyncEdge(send_stage.stage_id, flight_stage.stage_id, "control"),
                SyncEdge(flight_stage.stage_id, count_stage.stage_id, "control"),
            ))
        else:
            edges.append(SyncEdge(send_stage.stage_id, count_stage.stage_id, "control"))
    edges.extend((
        SyncEdge(send_stage.stage_id, wire_stages[0].stage_id, "data"),
        SyncEdge(wire_stages[-1].stage_id, drain_stage.stage_id, "data"),
        SyncEdge(count_stage.stage_id, drain_stage.stage_id, "control"),
    ))
    return (count_stage, send_stage, *extra_stages, *wire_stages, drain_stage), tuple(edges), link_us


def _combine_recv_stage(
    op: PhysicalKernelOp, stage_id: str, ops: float, flag_b: int, data_b: int, weights: int,
    egress: int, sector: int, owners: tuple[int, ...],
) -> LeafStageSpec:
    die = op.occurrence_key[2]
    flags, clear = _flag_accesses(die, flag_b, sector)
    scores = tuple(p for p in op.input_ports if p.port_name == "weights")
    accesses = (*flags, *_window_read(die, data_b, sector), *port_accesses(op, scores, weights, sector, "read"),
                *port_accesses(op, op.output_ports, egress, sector, "write"), *clear)
    read = flag_b + data_b + weights
    work = ResourceWorkTerms(
        aiv_ops=ops, aiv_ops_by_dtype=(("fp32", ops),) if ops else (),
        hbm_read_bytes=read, hbm_write_bytes=egress + flag_b, mte2_aiv_bytes=read, mte3_bytes=egress + flag_b,
    )
    return LeafStageSpec(stage_id, work, placement=aiv_triple_placement(owners), hbm_accesses=accesses)


def _build_a5_combine_v3(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, spec: MoeDispatchKernelSpec,
    mode: int, ingress: int, egress: int,
) -> tuple[tuple[LeafStageSpec, ...], tuple[SyncEdge, ...], float]:
    n_aiv = _aiv_count(hw)
    top_k = spec.routing.value.top_k if spec.routing.present else spec.top_k
    sent_rows, tokens = _v3_rows(spec, top_k), ceil(spec.tokens)
    wire, blocks = wire_row_geometry(spec, hw, mode, combine=True, framed=True, aiv_count=n_aiv)
    max_bs = _max_batch_per_rank(spec)
    packed = mode in _MX_COMBINE_MODES and max_bs < n_aiv
    subtoken = mode == COMM_QUANT_MODE_PASSTHROUGH or packed
    send_owners, early_owners, late_owners, frac = _combine_v3_core_partition(
        spec.tokens, sent_rows, blocks, n_aiv, subtoken_slice=subtoken, max_bs=max_bs,
    )
    outgoing, incoming, traffic = resolve_peer_flows(op, spec, wire, combine=True, gather=False)
    wire_stages, wire_edges, link_us, _ = emit_mc2_wire_stages(
        op, hw, spec, outgoing, incoming, traffic, stage_prefix="peer_transfer", collective="mc2_combine",
        off_chip=False, charge_startup=True, routed_chunks=spec.internal_chunks, active_aiv_units=len(send_owners),
    )
    slots = tokens * top_k
    wire_stages = _v3_window_writes(wire_stages, sent_rows * wire, slots * wire, send_owners)
    sector = hw.microarch.value.l2_sector_bytes if hw.microarch.present else 1
    packets = slots * blocks
    flag_b = packets * (_MX_FLAG_BYTES if packed else FRAME_FLAG_BYTES)
    # Copy scale bytes from the 15-byte MX prefix while flag checks and
    # release only touch the 16-byte suffix. One byte remains unused.
    data_b = packets * (FRAME_PAYLOAD_BYTES + (FRAME_PAYLOAD_BYTES // MX_GROUP_SIZE if packed else 0))
    weight_b = slots * FP32_SCALE_BYTES
    # FP32 streaming sum: initialize + cast each slot, weight, accumulate
    # and cast back. Quantized returns also rescale after the conversion.
    total_ops = float(
        spec.hidden_size * tokens * (2 + top_k * (_COMBINE_CAST_WEIGHT_ADD + bool(mode)))
        + 2 * tokens * align_up(top_k * blocks * _COMBINE_FLAG_ELEMS_PER_BLOCK, _COMBINE_FLAG_MASK_LANES)
    )
    reads = _v3_ports(op, op.input_ports, ingress, sector, "read", rows=sent_rows, tokens=tokens, passes=0,
                      n_aiv=n_aiv, reuse=False, combine=True)
    quantize = _v3_quant_ops(mode, spec.hidden_size, sent_rows, materialized=False)
    send_stage = LeafStageSpec(
        "combine_send",
        ResourceWorkTerms(hbm_read_bytes=sum(a.miss_bytes for a in reads), mte2_aiv_bytes=sum(a.aligned_bytes for a in reads),
                          aiv_ops=quantize, aiv_ops_by_dtype=(("fp32", quantize),) if quantize else ()),
        placement=aiv_triple_placement(send_owners), hbm_accesses=reads,
        deliveries=(DeliveryTerm("mc2_quant_ops", quantize),),
    )
    edges = [*wire_edges, SyncEdge(send_stage.stage_id, wire_stages[0].stage_id, "data")]
    e_fl, e_data, e_w, e_eg = (round(x * frac) for x in (flag_b, data_b, weight_b, egress))
    early = _combine_recv_stage(op, "combine_early_recv", total_ops * frac, e_fl, e_data, e_w, e_eg, sector, early_owners)
    edges.append(SyncEdge(wire_stages[-1].stage_id, early.stage_id, "data"))
    if late_owners:
        late = _combine_recv_stage(op, "combine_late_recv", total_ops * (1 - frac), flag_b - e_fl, data_b - e_data,
                                   weight_b - e_w, egress - e_eg, sector, late_owners)
        edges.extend((
            SyncEdge(send_stage.stage_id, late.stage_id, "control"),
            SyncEdge(wire_stages[-1].stage_id, late.stage_id, "data"),
        ))
        return (send_stage, *wire_stages, early, late), tuple(edges), link_us
    return (send_stage, *wire_stages, early), tuple(edges), link_us


def build_ep_dispatch_combine_program(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, spec: MoeDispatchKernelSpec, *, combine: bool, gather: bool,
) -> tuple[tuple[LeafStageSpec, ...], tuple[SyncEdge, ...], float]:
    """Build unfused EP MC2 Dispatch/Combine or Gather/Scatter leaf stages."""
    abi = op.abi_binding
    payload_only = not gather
    ingress = (
        ports_bytes(op.input_ports, op.inputs, payload_only=payload_only)
        if (op.input_ports or op.inputs)
        else ceil(spec.tokens * row_bytes(spec.hidden_size, spec.dtype))
    )
    mode = abi.comm_quant_mode.value if abi.comm_quant_mode.present else spec.comm_quant_mode
    int8_dispatch = not (combine or gather) and mode == COMM_QUANT_MODE_INT8
    out_row = spec.hidden_size + FP32_SCALE_BYTES if int8_dispatch else row_bytes(spec.hidden_size, spec.combine_dtype if combine else spec.dispatch_dtype)
    if op.output_ports or op.outputs:
        egress = ports_bytes(op.output_ports, op.outputs, payload_only=payload_only)
    else:
        egress = ceil((spec.tokens if combine or not spec.routing.present else spec.routing.value.local_received_tokens) * out_row)
    if hw.soc_arch == "A5" and not gather:
        return (_build_a5_combine_v3 if combine else _build_a5_dispatch_v3)(op, hw, spec, mode, ingress, egress)
    if hw.soc_arch == "A3" and not gather:
        return (_build_a3_combine_v2 if combine else _build_a3_dispatch_v2)(
            op, hw, spec, mode, ingress, egress,
            resolve_flows=resolve_peer_flows, emit_wire=emit_mc2_wire_stages,
        )
    quantize = _quantize_ops(op, spec, mode, combine=combine, gather=gather)
    wire, _ = wire_row_geometry(spec, hw, mode, combine=combine, framed=not gather)
    routing = spec.routing.value if spec.routing.present else None
    a3_fullmesh = (
        hw.soc_arch == "A3" and not (combine or gather)
        and (abi.mc2_comm_alg in {"fullmesh", "fullmesh_v2"} or spec.mc2_comm_alg == "fullmesh_v2")
        and routing is not None and not spec.native_peer_bytes
    )
    status_per_peer = (
        (spec.status_bytes if spec.status_bytes > 0 else UB_ALIGN_BYTES * len(routing.per_expert_token_counts))
        if a3_fullmesh and routing is not None else 0
    )
    outgoing, incoming, traffic = resolve_peer_flows(op, spec, wire, combine=combine, gather=gather, status_per_peer=status_per_peer)
    collective: CollectiveKind = ("reduce_scatter" if combine else "allgather") if gather else ("mc2_combine" if combine else "mc2_dispatch")
    wire_stages, wire_edges, link_us, _ = emit_mc2_wire_stages(
        op, hw, spec, outgoing, incoming, traffic, stage_prefix="peer_transfer", collective=collective,
        off_chip=False, charge_startup=True, routed_chunks=spec.internal_chunks, status_bytes_per_peer=status_per_peer,
    )
    top_k = routing.top_k if routing is not None else spec.top_k
    reduction = float(spec.hidden_size * spec.tokens * (2 * top_k - 1)) if combine else 0.0
    sector = hw.microarch.value.l2_sector_bytes if hw.microarch.present else 1
    issue = LeafStageSpec(
        "issue_done",
        ResourceWorkTerms(hbm_read_bytes=ingress, mte2_aiv_bytes=ingress, aiv_ops=quantize, aiv_ops_by_dtype=(("fp32", quantize),) if quantize else ()),
        hbm_accesses=port_accesses(op, op.input_ports, ingress, sector, "read", payload_only=payload_only),
    )
    drain = LeafStageSpec(
        "drain_done",
        ResourceWorkTerms(aiv_ops=reduction, aiv_ops_by_dtype=(("fp32", reduction),) if reduction else (), hbm_write_bytes=egress, mte3_bytes=egress),
        hbm_accesses=port_accesses(op, op.output_ports, egress, sector, "write", payload_only=payload_only),
    )
    edges = (SyncEdge(issue.stage_id, wire_stages[0].stage_id, "data"), *wire_edges, SyncEdge(wire_stages[-1].stage_id, drain.stage_id, "data"))
    return (issue, *wire_stages, drain), edges, link_us
