# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Rank reshard action projection from pure SSA ``LogicalOpNode`` streams.

[Role] Project EP exchange and collective ``ReshardAction`` records directly
  from pure SSA ``LogicalOpNode`` graphs.
[Invariants] Operates exclusively on pure SSA ``LogicalOpNode`` graphs.
[Timeouts & Locks] Bounded LRU caches over immutable tuples; no locks or I/O.
[Side-Effect Policy] Returns immutable ``ReshardAction`` records.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Literal

from mindie_agent.core.memo_scope import IdentityKey, _bounded_lru_cache
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.linear_sharding import QuantFormatSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import PeerTraffic, PeerTrafficRow
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.collectives.port_geometry import (
    CEIL_EPS as _CEIL_EPS,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    COLLECTIVE_FAMILIES as COLLECTIVE_FAMILIES,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    COMPOSITE_MX_PAYLOAD_BYTES as _COMPOSITE_MX_PAYLOAD_BYTES,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    COMPOSITE_MX_QUANT_FORMATS as _COMPOSITE_MX_QUANT_FORMATS,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    EP_EXCHANGE_FAMILIES as _EP_EXCHANGE_FAMILIES,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    INT_ROW_TOL as _INT_ROW_TOL,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    MATRIX_2D_RANK as _MATRIX_2D_RANK,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    MX_BLOCK_GROUP as _MX_BLOCK_GROUP,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    PAIR_LEN as _PAIR_LEN,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    REALIZED_ROUTING_BASES as _REALIZED_ROUTING_BASES,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    SCALE_PORT_NAMES as _SCALE_PORT_NAMES,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    STATISTICAL_TRAFFIC_MODELS as _STATISTICAL_TRAFFIC_MODELS,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    VALID_QUANT_PAYLOAD_BITS as _VALID_QUANT_PAYLOAD_BITS,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    VALID_QUANT_SCALE_BITS as _VALID_QUANT_SCALE_BITS,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    collective_axis as _collective_axis,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    geometry_shape as _geometry_shape,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    is_collective_node as _is_collective_node,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    is_mesh_axis_name as is_mesh_axis_name,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    node_declared_wire_bytes as _node_declared_wire_bytes,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    node_family as _node_family,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    node_primary_dtype_text as _node_primary_dtype_text,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    node_raw_shape as _node_raw_shape,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    node_transport as _transport,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    paired_scale_port as _paired_scale_port,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    parse_declared_group_ranks as _parse_declared_group_ranks,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    payload_elem_bytes as _payload_elem_bytes,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    resolve_allgather_shard_dim_logical as _resolve_allgather_shard_dim_logical,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    resolve_collective_dtype_token as _resolve_collective_dtype_token,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    resolve_collective_elem_bytes as _resolve_collective_elem_bytes,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    resolve_collective_shape_logical as _resolve_collective_shape_logical,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    resolve_ep_source_rank as _resolve_ep_source_rank,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    resolve_mesh_axis_and_width as _resolve_mesh_axis_and_width,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    resolve_op_comm_group_spec_logical as resolve_op_comm_group_spec_logical,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    resolve_transport_rank_groups_logical as resolve_transport_rank_groups_logical,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    scale_dtype_text as _scale_dtype_text,
)
from mindie_agent.sim.prediction.collectives.port_geometry import (
    typed_output_shape as _typed_output_shape,
)
from mindie_agent.sim.schema.common import ModelingError, _elem_bits_for_dtype, dtype_bytes
from mindie_agent.sim.schema.parallel import (
    AxisPartition,
    ParallelSpec,
    ReshardAction,
    TensorShardingSpec,
    derive_reshard,
)

if TYPE_CHECKING:
    from mindie_agent.sim.ir.linear_sharding import CollectiveKind

_COLLECTIVE_FAMILIES = COLLECTIVE_FAMILIES
_is_mesh_axis_name = is_mesh_axis_name

def _matrix_to_directed_edges(
    matrix: Sequence[Sequence[float]], *, group_ranks: tuple[int, ...] = (), scale: float = 1.0, transpose: bool = False,
) -> tuple[tuple[int, int, int], ...]:
    size = len(matrix)
    if size < _PAIR_LEN or any(len(row) != size for row in matrix):
        return ()
    ranks = group_ranks if len(group_ranks) == size else tuple(range(size))
    edges: list[tuple[int, int, int]] = []
    for s_idx in range(size):
        for d_idx in range(size):
            if s_idx == d_idx:
                continue
            raw_val = matrix[d_idx][s_idx] if transpose else matrix[s_idx][d_idx]
            if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
                continue
            val = float(raw_val) * float(scale)
            if val > 0.0 and (nbytes := int(math.ceil(val - _CEIL_EPS))) > 0 and ranks[s_idx] != ranks[d_idx]:
                edges.append((ranks[s_idx], ranks[d_idx], nbytes))
    return tuple(edges)


_UNIFORM_PEER_EDGES_CACHE_LIMIT = 64


@_bounded_lru_cache(maxsize=_UNIFORM_PEER_EDGES_CACHE_LIMIT)
def _cached_uniform_peers_edges(
    vals: tuple[float, ...], direction: str, group_ranks: tuple[int, ...], storage_block_bytes: int,
) -> tuple[tuple[int, int, int], ...]:
    size = len(vals)
    if size < _PAIR_LEN or all(math.isclose(v, vals[0], rel_tol=_INT_ROW_TOL, abs_tol=_CEIL_EPS) for v in vals):
        return ()
    ranks = group_ranks if len(group_ranks) == size else tuple(range(size))
    denom = float(size - 1)
    per_rank_bytes = tuple(
        math.ceil((v / denom) / storage_block_bytes - _CEIL_EPS) * storage_block_bytes if v > 0.0 else 0
        for v in vals
    )
    if direction == "transpose":
        return tuple(
            (ranks[s_idx], ranks[d_idx], d_bytes)
            for s_idx in range(size)
            for d_idx, d_bytes in enumerate(per_rank_bytes)
            if s_idx != d_idx and d_bytes > 0 and ranks[s_idx] != ranks[d_idx]
        )
    return tuple(
        (ranks[s_idx], ranks[d_idx], s_bytes)
        for s_idx, s_bytes in enumerate(per_rank_bytes)
        if s_bytes > 0
        for d_idx in range(size)
        if s_idx != d_idx and ranks[s_idx] != ranks[d_idx]
    )


def _uniform_peers_to_directed_edges(
    traffic: PeerTraffic, *, group_ranks: tuple[int, ...] = (), storage_block_bytes: int = 1,
) -> tuple[tuple[int, int, int], ...]:
    return _cached_uniform_peers_edges(traffic.source_bytes, traffic.direction, group_ranks, storage_block_bytes)


def _peer_byte_matrix(traffic: PeerTraffic) -> tuple[tuple[float, ...], ...]:
    def source_rank(row: PeerTrafficRow) -> int:
        return row.source_rank

    return tuple(
        tuple(p + s for p, s in zip(row.payload_bytes, row.scale_bytes, strict=True))
        if row.scale_bytes and row.payload_bytes else (row.payload_bytes if row.payload_bytes else row.scale_bytes)
        for row in sorted(traffic.rows, key=source_rank)
    )


def _extract_directed_peer_edges(node: LogicalOpNode, *, group_ranks: tuple[int, ...] = ()) -> tuple[tuple[int, int, int], ...]:
    if not node.sharding.peer_traffic.present:
        return ()
    traffic = node.sharding.peer_traffic.value
    if traffic.rows:
        return _matrix_to_directed_edges(_peer_byte_matrix(traffic), group_ranks=group_ranks, transpose=traffic.direction == "transpose")
    if traffic.source_bytes:
        block_bytes, _ = dtype_bytes(_resolve_collective_dtype_token(node)).as_integer_ratio()
        return _uniform_peers_to_directed_edges(traffic, group_ranks=group_ranks, storage_block_bytes=block_bytes)
    return tuple(
        (src, dst, math.ceil(cell.payload_bytes - _CEIL_EPS))
        for cell in traffic.cells
        for src, dst in (((cell.source, cell.destination) if traffic.direction == "forward" else (cell.destination, cell.source)),)
        if src != dst and cell.payload_bytes > _CEIL_EPS
    )


_ENRICHED_RESHARD_CACHE_LIMIT = 64


@_bounded_lru_cache(maxsize=_ENRICHED_RESHARD_CACHE_LIMIT)
def _cached_enriched_reshard_action(
    action: ReshardAction,
    eff_kind: CollectiveKind,
    group_ranks: tuple[int, ...],
    edges_key: IdentityKey[tuple[tuple[int, int, int], ...]],
    src_stg: int | None,
    dst_stg: int | None,
) -> ReshardAction:
    return replace(
        action, kind=eff_kind, group_ranks=group_ranks, directed_peer_bytes=edges_key.value,
        source_stage=Slot.of(src_stg) if src_stg is not None else EMPTY_SLOT,
        destination_stage=Slot.of(dst_stg) if dst_stg is not None else EMPTY_SLOT,
    )


def _enrich_reshard_action(
    action: ReshardAction, node: LogicalOpNode, *, source_stage: int | None = None, destination_stage: int | None = None,
) -> ReshardAction:
    group_ranks = action.group_ranks if action.group_ranks else _parse_declared_group_ranks(node)
    edges = action.directed_peer_bytes if action.directed_peer_bytes else _extract_directed_peer_edges(node, group_ranks=group_ranks)
    cur_src = action.source_stage.value if action.source_stage.present else None
    cur_dst = action.destination_stage.value if action.destination_stage.present else None
    src_stg = cur_src if action.source_stage.present else source_stage
    dst_stg = cur_dst if action.destination_stage.present else destination_stage
    raw_coll = node.sharding.collective.value if node.sharding.collective.present else ""
    eff_kind: CollectiveKind = (
        "alltoallv"
        if (edges and action.kind == "alltoall" and (_node_family(node) == "alltoallv" or raw_coll == "alltoallv"))
        else action.kind
    )
    if (eff_kind == action.kind and group_ranks == action.group_ranks and edges == action.directed_peer_bytes
            and src_stg == cur_src and dst_stg == cur_dst):
        return action
    if edges and not action.directed_peer_bytes:
        return _cached_enriched_reshard_action(
            action, eff_kind, group_ranks, IdentityKey(edges), src_stg, dst_stg,
        )
    return replace(
        action, kind=eff_kind, group_ranks=group_ranks, directed_peer_bytes=edges,
        source_stage=Slot.of(src_stg) if src_stg is not None else EMPTY_SLOT,
        destination_stage=Slot.of(dst_stg) if dst_stg is not None else EMPTY_SLOT,
    )


def _resolve_collective_quant_format(
    node: LogicalOpNode, shape: tuple[int, ...], payload_dtype: str,
) -> QuantFormatSpec | None:
    paired = _paired_scale_port(node, prefer_outputs=_node_family(node) == "allgather")
    if paired is not None and shape:
        payload_port, scale_port = paired
        ref_shape = _geometry_shape(payload_port) or shape
        scale_shape, ndim = _geometry_shape(scale_port), len(ref_shape)
        if ndim >= 1 and scale_shape:
            cols = ref_shape[-1]
            payload_bits = (
                _COMPOSITE_MX_QUANT_FORMATS[payload_dtype].payload_bits
                if payload_dtype in _COMPOSITE_MX_QUANT_FORMATS else _elem_bits_for_dtype(payload_dtype)
            )
            scale_dt = (
                scale_port.dtype.value if scale_port.dtype.present
                else (node.quant.scale_dtype.value if node.quant.scale_dtype.present else DTypeCode.FP8_E8M0)
            )
            scale_bits = _elem_bits_for_dtype(scale_dt.value)
            group_c: int | None = None
            pack = 1
            if len(scale_shape) == ndim - 1 and scale_shape == ref_shape[:-1]:
                group_c = 0
            elif len(scale_shape) >= ndim and scale_shape[:ndim - 1] == ref_shape[:-1]:
                tail = scale_shape[ndim - 1:]
                units = math.prod(tail)
                if units == 1:
                    group_c = 0
                elif cols > 0 and units > 0:
                    pack = tail[1] if (len(tail) == _PAIR_LEN and tail[1] > 1) else 1
                    cand = (
                        node.quant.scale_group.value if node.quant.scale_group.present
                        else (cols // units if cols % units == 0 else math.ceil(cols / units))
                    )
                    if cand > 0 and ((math.ceil(cols / cand) + pack - 1) // pack) * pack == units:
                        group_c = cand
            if group_c is not None and payload_bits in _VALID_QUANT_PAYLOAD_BITS and scale_bits in _VALID_QUANT_SCALE_BITS:
                return QuantFormatSpec(
                    format_id=payload_dtype, payload_bits=payload_bits, activation_bits=payload_bits,
                    scale_dtype=scale_dt, scale_elem_bits=scale_bits, group_shape=(1, group_c), scale_pack_multiple=pack,
                )
    return _COMPOSITE_MX_QUANT_FORMATS.get(payload_dtype)


def _routing_peer_counts(node: LogicalOpNode) -> tuple[tuple[tuple[int, ...], ...], int, str] | None:
    moe = node.execution.moe
    if moe.peer_counts.present:
        matrix, size = moe.peer_counts.value, len(moe.peer_counts.value)
        if size < 1 or any(len(row) != size or any(type(v) is not int or v < 0 for v in row) for row in matrix):
            raise ModelingError("moe_transport_peer_counts_must_be_nonnegative_square_matrix")
        if not 0 <= moe.peer_rank.value_or(-1) < size:
            raise ModelingError("moe_transport_peer_counts_require_valid_representative_rank")
        return matrix, moe.peer_rank.value, moe.peer_basis.text_or(moe.routing_basis.text_or(""))
    realization = moe.routing_realization
    if not realization.present or not realization.value.ordered_routes:
        return None
    size = realization.value.ep_world_size
    cells = [[0] * size for _ in range(size)]
    for route in realization.value.ordered_routes:
        cells[route.source_rank][route.destination_rank] += 1
    return tuple(tuple(row) for row in cells), _resolve_ep_source_rank(node, None), moe.routing_basis.text_or("explicit_token_routing_integer")


def _resolve_ep_width(node: LogicalOpNode, parallel: ParallelSpec) -> int:
    return max(1, _transport(node).moe_ep_size.value_or(node.sharding.comm_group_size.value_or(node.sharding.ep.value_or(parallel.ep))))


def _resolve_ep_payload_spec_logical(
    node: LogicalOpNode, *, shape: tuple[int, ...], is_combine: bool,
) -> tuple[float, int, float, int, int]:
    """Resolve payload element width, scale geometry, and framed row bytes on one SSA node."""
    quant, memory, route = node.quant, node.execution.memory, node.execution.moe.moe_route
    frame = route.value.row_bytes.value_or(0) if route.present else 0
    all_ports = (*node.ports.tensor_inputs, *node.ports.tensor_outputs)
    scale_only = all_ports[0] if all_ports and all(p.port.value in _SCALE_PORT_NAMES for p in all_ports) else None
    scale_op = (
        node.execution.moe.ffn_role == Slot.of("expert_scale_dispatch")
        or memory.payload_kind.text_or("") in {"block_scale", "row_scale"}
        or scale_only is not None
    )
    dtype = quant.combine_dtype if is_combine and quant.combine_dtype.present else quant.payload_dtype
    if scale_op and not dtype.present:
        dtype = quant.scale_dtype
    if scale_only is not None and scale_only.dtype.present:
        raw_dt = scale_only.dtype.value.value
    elif dtype.present:
        raw_dt = dtype.value.value
    elif quant.dispatch_dtype.present and not is_combine:
        raw_dt = quant.dispatch_dtype.value.value
    else:
        raw_dt = _node_primary_dtype_text(node)
    if scale_op:
        eff_shape = _geometry_shape(scale_only) if scale_only is not None else ()
        return float(dtype_bytes(raw_dt)), math.prod((eff_shape if eff_shape else shape)[1:]), 0.0, 0, frame
    paired = None if (is_combine or frame) else _paired_scale_port(node, prefer_outputs=True)
    if paired is not None:
        payload_port, scale_port = paired
        p_shape, s_shape = _geometry_shape(payload_port), _geometry_shape(scale_port)
        p_dt = payload_port.dtype.value.value if payload_port.dtype.present else raw_dt
        width = node.execution.token_work.row_elements.value_or(p_shape[-1] if p_shape else (shape[-1] if shape else 0))
        s_dt = _scale_dtype_text(quant, scale_port)
        return _payload_elem_bytes(p_dt), max(0, width), (float(dtype_bytes(s_dt)) if s_dt else 1.0), (math.prod(s_shape[1:]) if s_shape else 0), frame
    width = node.execution.token_work.row_elements.value_or(shape[-1] if shape else 0)
    if not is_combine and not frame and quant.activation_scale_shape.present and quant.activation_scale_shape.value:
        s_dt = _scale_dtype_text(quant)
        return _payload_elem_bytes(raw_dt), max(0, width), (float(dtype_bytes(s_dt)) if s_dt else 1.0), math.prod(quant.activation_scale_shape.value[1:]), frame
    raw_norm = raw_dt.strip().lower()
    if raw_norm in _COMPOSITE_MX_PAYLOAD_BYTES:
        return _COMPOSITE_MX_PAYLOAD_BYTES[raw_norm], max(0, width), 1.0, math.ceil(width / max(1, quant.scale_group.value_or(_MX_BLOCK_GROUP))), frame
    payload_bytes = float(dtype_bytes(raw_dt))
    row_bytes = memory.row_bytes.value_or(memory.payload_row_bytes.value_or(0.0))
    if not is_combine and not frame and row_bytes > payload_bytes * width and width > 0:
        scale_width = float(dtype_bytes(quant.scale_dtype.value.value)) if quant.scale_dtype.present else 1.0
        return payload_bytes, width, scale_width, round((row_bytes - payload_bytes * width) / scale_width), frame
    return payload_bytes, max(0, width), 0.0, 0, frame


_EpRouteEvidence = (
    tuple[Literal["zero"], tuple[()]]
    | tuple[Literal["none"], None]
    | tuple[Literal["uniform_source_bytes"], tuple[float]]
    | tuple[Literal["expected_bytes"], tuple[float, ...]]
    | tuple[Literal["exact_rows", "exact_bytes"], tuple[int, ...]]
)


def _uniform_peers_outgoing_evidence(
    traffic: PeerTraffic, *, source_rank: int, is_stat: bool, row_bytes: float,
) -> _EpRouteEvidence | None:
    vals = traffic.source_bytes
    if len(vals) < _PAIR_LEN:
        return None
    size, is_transpose = len(vals), traffic.direction == "transpose"
    eff_rank, denom = source_rank % size, float(size - 1)
    off_diag = tuple((vals[d] / denom) if is_transpose else (vals[eff_rank] / denom) for d in range(size) if d != eff_rank)
    if all(val <= 0.0 for val in off_diag):
        return "zero", ()
    if all(math.isclose(v, vals[0], rel_tol=_INT_ROW_TOL, abs_tol=_INT_ROW_TOL) for v in vals) and not is_stat:
        return "uniform_source_bytes", (vals[eff_rank],)
    if is_stat:
        return "expected_bytes", off_diag
    if row_bytes > 0.0 and all(math.isclose(v / row_bytes, float(round(v / row_bytes)), rel_tol=0.0, abs_tol=_INT_ROW_TOL) for v in off_diag if v > 0.0):
        return "exact_rows", tuple(int(round(v / row_bytes)) for v in off_diag if v > 0.0)
    if all(math.isclose(v, float(round(v)), rel_tol=0.0, abs_tol=_INT_ROW_TOL) for v in off_diag if v > 0.0):
        return "exact_bytes", tuple(int(round(v)) for v in off_diag if v > 0.0)
    return "expected_bytes", off_diag


def _extract_peer_route_evidence(
    node: LogicalOpNode, *, source_rank: int, is_combine: bool, row_bytes: float,
) -> _EpRouteEvidence:
    sharding, moe = node.sharding, node.execution.moe
    routing = _routing_peer_counts(node)
    counts = routing[0] if routing is not None else ()
    basis, model = moe.routing_basis.text_or("").strip().lower(), sharding.traffic_model.text_or("").strip().lower()
    is_stat = (
        basis in _STATISTICAL_TRAFFIC_MODELS or model in _STATISTICAL_TRAFFIC_MODELS
        or (sharding.ep_transport_mode.value_or(False) and not counts
            and basis not in _REALIZED_ROUTING_BASES and model not in _REALIZED_ROUTING_BASES)
    )
    if sharding.peer_traffic.present:
        traffic = sharding.peer_traffic.value
        if matrix := _peer_byte_matrix(traffic):
            size = len(matrix)
            if any(len(row) != size for row in matrix):
                raise ModelingError("moe_transport_peer_bytes_must_be_square_matrix")
            rank = source_rank % size
            off_diag = tuple(matrix[p][rank] if traffic.direction == "transpose" else matrix[rank][p] for p in range(size) if p != rank)
            if not any(v > 0.0 for v in off_diag):
                return "zero", ()
            if is_stat:
                return "expected_bytes", off_diag
            if row_bytes > 0.0 and all(math.isclose(v / row_bytes, round(v / row_bytes), rel_tol=0.0, abs_tol=_INT_ROW_TOL) for v in off_diag if v > 0.0):
                return "exact_rows", tuple(round(v / row_bytes) for v in off_diag if v > 0.0)
            return "exact_bytes", tuple(math.ceil(v - _CEIL_EPS) for v in off_diag if v > 0.0)
        if (uniform := _uniform_peers_outgoing_evidence(traffic, source_rank=source_rank, is_stat=is_stat, row_bytes=row_bytes)) is not None:
            return uniform
    if counts:
        rank = source_rank % len(counts)
        row = tuple(counts[p][rank] for p in range(len(counts))) if is_combine else counts[rank]
        outgoing = tuple(v for p, v in enumerate(row) if p != rank and v > 0)
        return ("exact_rows", outgoing) if outgoing else ("zero", ())
    return "none", None


def _reshard_from_active_uniform_bytes(
    src: TensorShardingSpec, dst: TensorShardingSpec, *, tensor_role: str, shape: tuple[int, ...],
    ep_width: int, target_dir_bytes: float, payload_eb: float, row_bytes: float, op_id: str,
) -> ReshardAction:
    uniform_rf = (ep_width - 1) / float(ep_width)
    if target_dir_bytes <= 0.0:
        return derive_reshard(src, dst, elem_bytes=Slot.of(payload_eb), ep_remote_fraction=Slot.of(0.0), op_id=op_id)
    if row_bytes > 0.0 and uniform_rf > 0.0 and shape:
        active_rows_f = target_dir_bytes / (row_bytes * uniform_rf)
        active_rows_i = int(round(active_rows_f))
        if active_rows_i > 0 and math.isclose(active_rows_f, float(active_rows_i), rel_tol=_INT_ROW_TOL, abs_tol=_INT_ROW_TOL):
            active_shape = (active_rows_i, *shape[1:])
            a_src = TensorShardingSpec(tensor_role, active_shape, (AxisPartition("token", "dp", ep_width, dim=Slot.of(0)),))
            a_dst = TensorShardingSpec(tensor_role, active_shape, (AxisPartition("expert", "ep", ep_width, dim=Slot.of(0)),))
            return derive_reshard(a_src, a_dst, elem_bytes=Slot.of(payload_eb), op_id=op_id)
    full_bytes = (float(shape[0]) * row_bytes) if (shape and row_bytes > 0.0) else 0.0
    if full_bytes > 0.0 and 0.0 < (target_dir_bytes / full_bytes) < 1.0:
        return derive_reshard(src, dst, elem_bytes=Slot.of(payload_eb), ep_remote_fraction=Slot.of(target_dir_bytes / full_bytes), op_id=op_id)
    return ReshardAction("alltoall", "ep", ep_width, int(round(target_dir_bytes)), False, "ep_active_uniform_traffic", op_id=op_id)


def _pack_exact_peer_rows(
    src: TensorShardingSpec, dst: TensorShardingSpec, counts: tuple[int, ...], *,
    payload_eb: float, elems_per_row: int, scale_eb: float, scale_elems_per_row: int, framed_row_bytes: int, op_id: str,
) -> ReshardAction:
    if framed_row_bytes > 0:
        return derive_reshard(src, dst, elem_bytes=Slot.of(1), peer_slices=Slot.of(tuple(c * framed_row_bytes for c in counts)), op_id=op_id)
    if scale_elems_per_row > 0 and scale_eb > 0.0:
        peer_bytes = tuple(
            derive_reshard(src, dst, elem_bytes=Slot.of(payload_eb), remote_slice_shape=Slot.of((c * elems_per_row,)), op_id=op_id).directional_bytes_per_rank
            + derive_reshard(src, dst, elem_bytes=Slot.of(scale_eb), remote_slice_shape=Slot.of((c * scale_elems_per_row,)), op_id=op_id).directional_bytes_per_rank
            for c in counts
        )
        return derive_reshard(src, dst, elem_bytes=Slot.of(1), peer_slices=Slot.of(peer_bytes), op_id=op_id)
    return derive_reshard(src, dst, elem_bytes=Slot.of(payload_eb), peer_slices=Slot.of(tuple(c * elems_per_row for c in counts)), op_id=op_id)


def _is_combine_ep_node(node: LogicalOpNode) -> bool:
    route, tr = node.execution.moe.moe_route, _transport(node)
    dispatch, mc2 = tr.moe_dispatch, tr.mc2_phase
    return (
        "moe_reverse_transport" in node.execution.fusion.semantic_effects
        or _node_family(node) in {"mc2_combine", "moe_combine"}
        or node.execution.moe.ffn_role == Slot.of("expert_combine")
        or (route.present and (route.value.route_reverse.value_or(False) or route.value.kind == Slot.of("combine")))
        or (mc2.present and (mc2.value.route_reverse.value_or(False) or mc2.value.kind == Slot.of("combine")))
        or (dispatch.present and dispatch.value.stage == "combine")
        or node.sharding.transpose_of_source_assignments.value_or(False)
        or node.sharding.reverse_of_collective.present
    )


def project_ep_exchange_action_logical(
    node: LogicalOpNode, parallel: ParallelSpec, *, source_rank: int = 0,
) -> ReshardAction:
    """[Cohesive-Pipeline] Single-source L3 publisher of exact per-occurrence EP ``ReshardAction``."""
    if isinstance(source_rank, bool) or not isinstance(source_rank, int) or source_rank < 0:
        raise ModelingError(f"ep_exchange_source_rank_invalid:{source_rank!r}")
    ep_width = _resolve_ep_width(node, parallel)
    if ep_width <= 1:
        return ReshardAction("none", "replicated", 1, 0, False, "ep_single_rank", op_id=node.op_id)
    shape = _node_raw_shape(node) or _typed_output_shape(node)
    is_combine = _is_combine_ep_node(node)
    payload_eb, elems_per_row, scale_eb, scale_elems_per_row, framed_row_bytes = _resolve_ep_payload_spec_logical(
        node, shape=shape, is_combine=is_combine,
    )
    row_bytes = node.execution.memory.row_bytes.value_or(node.execution.memory.payload_row_bytes.value_or(0.0))
    if row_bytes <= 0.0:
        row_bytes = float(framed_row_bytes) if framed_row_bytes > 0 else (float(elems_per_row) * payload_eb + float(scale_elems_per_row) * scale_eb)
    fam = _node_family(node)
    tensor_role, token_dim_slot = (fam if fam else "alltoall"), (Slot.of(0) if shape else EMPTY_SLOT)
    src = TensorShardingSpec(tensor_role, shape, (AxisPartition("token", "dp", ep_width, dim=token_dim_slot),))
    dst = TensorShardingSpec(tensor_role, shape, (AxisPartition("expert", "ep", ep_width, dim=token_dim_slot),))
    evidence = _extract_peer_route_evidence(node, source_rank=source_rank, is_combine=is_combine, row_bytes=row_bytes)
    if evidence[0] == "zero":
        return derive_reshard(src, dst, elem_bytes=Slot.of(payload_eb), ep_remote_fraction=Slot.of(0.0), op_id=node.op_id)
    if evidence[0] == "uniform_source_bytes":
        src_b, uniform_rf_up = evidence[1][0], (ep_width - 1) / float(ep_width)
        if not (bool(shape) and row_bytes > 0.0 and math.isclose(float(shape[0]) * row_bytes * uniform_rf_up, src_b, rel_tol=_INT_ROW_TOL, abs_tol=_INT_ROW_TOL)):
            return _reshard_from_active_uniform_bytes(
                src, dst, tensor_role=tensor_role, shape=shape, ep_width=ep_width,
                target_dir_bytes=src_b, payload_eb=payload_eb, row_bytes=row_bytes, op_id=node.op_id,
            )
    if evidence[0] == "exact_rows":
        return _pack_exact_peer_rows(
            src, dst, evidence[1], payload_eb=payload_eb, elems_per_row=elems_per_row,
            scale_eb=scale_eb, scale_elems_per_row=scale_elems_per_row, framed_row_bytes=framed_row_bytes, op_id=node.op_id,
        )
    if evidence[0] == "exact_bytes":
        return derive_reshard(src, dst, elem_bytes=Slot.of(1), peer_slices=Slot.of(evidence[1]), op_id=node.op_id)
    if evidence[0] == "expected_bytes":
        exp_total = max(0.0, math.fsum(evidence[1]))
        full_bytes = (float(shape[0]) * row_bytes) if (shape and row_bytes > 0.0) else 0.0
        if exp_total <= 0.0:
            return derive_reshard(src, dst, elem_bytes=Slot.of(payload_eb), ep_remote_fraction=Slot.of(0.0), op_id=node.op_id)
        if full_bytes > 0.0 and 0.0 < (exp_total / full_bytes) < 1.0:
            return derive_reshard(src, dst, elem_bytes=Slot.of(payload_eb), ep_remote_fraction=Slot.of(exp_total / full_bytes), op_id=node.op_id)
        return ReshardAction("alltoall", "ep", ep_width, int(exp_total), False, "ep_expected_traffic", op_id=node.op_id)

    declared_wire = _node_declared_wire_bytes(node)
    if declared_wire is not None and declared_wire <= 0.0:
        return derive_reshard(src, dst, elem_bytes=Slot.of(payload_eb), ep_remote_fraction=Slot.of(0.0), op_id=node.op_id)
    uniform_rf, moe = (ep_width - 1) / float(ep_width), node.execution.moe
    source_rows = node.execution.token_work.source_rows.value_or(0.0)
    is_expected_only = (
        moe.routing_basis.text_or("").strip().lower() in _STATISTICAL_TRAFFIC_MODELS
        or node.sharding.traffic_model.text_or("").strip().lower() in _STATISTICAL_TRAFFIC_MODELS
        or node.sharding.ep_transport_mode.value_or(False) or node.sharding.ep_alltoall_overlap_branch.value_or(False)
        or not math.isclose(moe.eplb_peak_to_avg.value_or(1.0), 1.0, rel_tol=0.0, abs_tol=_INT_ROW_TOL)
        or not math.isclose(source_rows, round(source_rows), rel_tol=0.0, abs_tol=_INT_ROW_TOL)
    )
    if is_expected_only:
        full_bytes = float(shape[0]) * row_bytes if shape and row_bytes > 0.0 else 0.0
        eff_rf = declared_wire / full_bytes if (declared_wire is not None and 0.0 < declared_wire < full_bytes) else uniform_rf
        return derive_reshard(src, dst, elem_bytes=Slot.of(payload_eb), ep_remote_fraction=Slot.of(eff_rf), op_id=node.op_id)
    if framed_row_bytes > 0 and shape:
        if shape[0] % ep_width == 0:
            per_peer = (shape[0] // ep_width) * framed_row_bytes
            return derive_reshard(src, dst, elem_bytes=Slot.of(1), peer_slices=Slot.of((per_peer,) * (ep_width - 1)), op_id=node.op_id)
        return derive_reshard(src, dst, elem_bytes=Slot.of(payload_eb), ep_remote_fraction=Slot.of(uniform_rf), op_id=node.op_id)
    if scale_elems_per_row > 0 and scale_eb > 0.0 and shape:
        p_act = derive_reshard(src, dst, elem_bytes=Slot.of(payload_eb), op_id=node.op_id)
        s_shape = (shape[0], scale_elems_per_row)
        s_src = TensorShardingSpec(tensor_role, s_shape, (AxisPartition("token", "dp", ep_width, dim=Slot.of(0)),))
        s_dst = TensorShardingSpec(tensor_role, s_shape, (AxisPartition("expert", "ep", ep_width, dim=Slot.of(0)),))
        s_act = derive_reshard(s_src, s_dst, elem_bytes=Slot.of(scale_eb), op_id=node.op_id)
        total_b = p_act.directional_bytes_per_rank + s_act.directional_bytes_per_rank
        if p_act.irreducible and s_act.irreducible:
            return derive_reshard(src, dst, elem_bytes=Slot.of(1), remote_slice_shape=Slot.of((total_b,)), op_id=node.op_id)
        return ReshardAction("alltoall", "ep", ep_width, total_b, False, "ep_alltoall_reshard", op_id=node.op_id)
    return derive_reshard(src, dst, elem_bytes=Slot.of(payload_eb), op_id=node.op_id)


def _derive_wire_reshard(
    src: TensorShardingSpec, dst: TensorShardingSpec, *, node: LogicalOpNode, shape: tuple[int, ...],
    elem_bytes: float, declared_wire: float | None, quant_format: QuantFormatSpec | None = None,
    pp_delta: int = 0, src_stage: Slot[int] = EMPTY_SLOT, dst_stage: Slot[int] = EMPTY_SLOT,
) -> ReshardAction:
    if declared_wire is not None and declared_wire <= 0.0:
        return derive_reshard(
            src, dst, elem_bytes=Slot.of(elem_bytes), pp_stage_delta=pp_delta, remote_slice_shape=Slot.of((0,)),
            op_id=node.op_id, source_stage=src_stage, destination_stage=dst_stage,
        )
    if shape and math.prod(shape) > 0:
        if quant_format is not None:
            return derive_reshard(src, dst, quant_format=Slot.of(quant_format), op_id=node.op_id)
        return derive_reshard(
            src, dst, elem_bytes=Slot.of(elem_bytes), pp_stage_delta=pp_delta,
            op_id=node.op_id, source_stage=src_stage, destination_stage=dst_stage,
        )
    if declared_wire is not None and declared_wire > 0.0:
        return derive_reshard(
            src, dst, elem_bytes=Slot.of(1), pp_stage_delta=pp_delta,
            remote_slice_shape=Slot.of((int(math.ceil(declared_wire - _CEIL_EPS)),)),
            op_id=node.op_id, source_stage=src_stage, destination_stage=dst_stage,
        )
    return derive_reshard(
        src, dst, elem_bytes=Slot.of(elem_bytes), pp_stage_delta=pp_delta, remote_slice_shape=Slot.of((0,)),
        op_id=node.op_id, source_stage=src_stage, destination_stage=dst_stage,
    )


def _reshard_for_collective_node_logical(
    node: LogicalOpNode, parallel: ParallelSpec, *, source_rank: int | None = None,
) -> ReshardAction | None:
    """Derive one per-occurrence ``ReshardAction`` natively from an SSA ``LogicalOpNode``."""
    fam, elem_bytes, declared_wire = _node_family(node), _resolve_collective_elem_bytes(node), _node_declared_wire_bytes(node)
    if fam == "pp_p2p":
        shape = _resolve_collective_shape_logical(node, _PAIR_LEN)
        src_stage = node.sharding.source_stage.value_or(node.stage)
        dest = node.sharding.destination_stage.value_or(src_stage + 1)
        spec = TensorShardingSpec(tensor_role=fam, logical_shape=shape, partitions=(AxisPartition("stage", "pp", 1),))
        action = _derive_wire_reshard(
            spec, spec, node=node, shape=shape, elem_bytes=elem_bytes, declared_wire=declared_wire,
            pp_delta=(dest - src_stage) if (dest - src_stage) else 1,
            src_stage=Slot.of(src_stage), dst_stage=Slot.of(dest),
        )
        return _enrich_reshard_action(action, node, source_stage=src_stage, destination_stage=dest)
    raw_axis = _collective_axis(node, default="tp" if fam == "tp_allreduce" else "")
    mesh_axis, width = _resolve_mesh_axis_and_width(raw_axis, parallel, node.sharding)
    if width <= 1 or mesh_axis == "replicated":
        return None
    raw_coll = node.sharding.collective.value if node.sharding.collective.present else ""
    if mesh_axis == "ep" and (fam in _EP_EXCHANGE_FAMILIES or raw_coll in {"alltoall", "alltoallv"}):
        return _enrich_reshard_action(project_ep_exchange_action_logical(node, parallel, source_rank=_resolve_ep_source_rank(node, source_rank)), node)
    shape, declared_ranks = _resolve_collective_shape_logical(node, width), _parse_declared_group_ranks(node)
    if fam in {"allreduce", "tp_allreduce"}:
        src = TensorShardingSpec(fam, shape, (AxisPartition("hidden", mesh_axis, width, is_partial_sum=True),), declared_ranks)
        dst = TensorShardingSpec(fam, shape, (AxisPartition("hidden", "replicated", 1),), declared_ranks)
    elif fam in {"reduce_scatter", "matmul_reduce_scatter"}:
        src = TensorShardingSpec(fam, shape, (AxisPartition("hidden", mesh_axis, width, is_partial_sum=True),), declared_ranks)
        dst = TensorShardingSpec(fam, shape, (AxisPartition("seq", mesh_axis, width, dim=Slot.of(0) if shape else EMPTY_SLOT),), declared_ranks)
    elif fam in {"allgather", "allgather_matmul", "all_gather_matmul", "engram_broadcast"}:
        ag_dim = _resolve_allgather_shard_dim_logical(node, shape)
        ag_slot = Slot.of(ag_dim) if ag_dim is not None else EMPTY_SLOT
        src = TensorShardingSpec(fam, shape, (AxisPartition("shard", mesh_axis, width, dim=ag_slot),), declared_ranks)
        dst = TensorShardingSpec(fam, shape, (AxisPartition("shard", "replicated", 1, dim=ag_slot),), declared_ranks)
    elif len(shape) >= _MATRIX_2D_RANK:
        src = TensorShardingSpec(fam, shape, (AxisPartition("dim0", mesh_axis, width, dim=Slot.of(0)),), declared_ranks)
        dst = TensorShardingSpec(fam, shape, (AxisPartition("dim1", mesh_axis, width, dim=Slot.of(1)),), declared_ranks)
    else:
        src = TensorShardingSpec(fam, shape, (AxisPartition("src_shard", mesh_axis, width),), declared_ranks)
        dst = TensorShardingSpec(fam, shape, (AxisPartition("dst_shard", mesh_axis, width),), declared_ranks)
    quant_format = (
        _resolve_collective_quant_format(node, shape, _resolve_collective_dtype_token(node))
        if (shape and math.prod(shape) > 0 and (declared_wire is None or declared_wire > 0.0)) else None
    )
    action = _derive_wire_reshard(
        src, dst, node=node, shape=shape, elem_bytes=elem_bytes, declared_wire=declared_wire, quant_format=quant_format,
    )
    return _enrich_reshard_action(action, node)


def project_rank_reshard_actions_logical(
    nodes: Sequence[LogicalOpNode], *, parallel: ParallelSpec, source_rank: int = 0,
) -> dict[str, ReshardAction]:
    """Project final rank-local per-occurrence ``ReshardAction``s keyed by ``op_id``."""
    actions: dict[str, ReshardAction] = {}
    for node in nodes:
        if _is_collective_node(node) and (action := _reshard_for_collective_node_logical(node, parallel, source_rank=source_rank)) is not None:
            actions[node.op_id] = action
    return actions

reshard_for_collective_node_logical = _reshard_for_collective_node_logical
extract_directed_peer_edges = _extract_directed_peer_edges
resolve_ep_payload_spec_logical = _resolve_ep_payload_spec_logical
