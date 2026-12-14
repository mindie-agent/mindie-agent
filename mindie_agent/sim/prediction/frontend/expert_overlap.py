# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Split expert-parallel exchange and expert work along declared overlap boundaries in SSA."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import SupportsIndex, SupportsInt, TypedDict

from mindie_agent.contracts.ir.types import MeshAxisName
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, parse_dtype_code
from mindie_agent.sim.ir.domain_types import CommunicatorId, PortName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import OpPortContract, PeerTraffic
from mindie_agent.sim.ir.op_domain_contracts import (
    IntSpan,
    MemoryAccessDeclaration,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction import fusion_regions as fr
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder, SsaCollectiveKind
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes

from .expert_parallelism import (
    _EXPLICIT_ROUTING_BASES,
    _INT_ROW_TOL,
    _scale_peer_traffic,
    _validate_overlap,
)


class _ReceivedValueContract(TypedDict):
    producer: str
    output: str
    dtype: str
    shape: tuple[int, ...]
    row_bytes: float
    storage: str
    alias_of: str
    state_version: int | str | None
    binding: str
    binding_name: str


_DOWN_OVERLAP_COLUMN_ALIGNMENT = 64


def down_overlap_columns(width: int, overlap: float) -> tuple[int, int]:
    """Aligned output-column cut shared by expert_down and early/late combine."""
    n = int(width)
    if n < 2 or overlap <= 0.0:
        return n, 0
    raw_n1 = max(1, min(n - 1, round(n * overlap)))
    align = _DOWN_OVERLAP_COLUMN_ALIGNMENT
    n1 = max(align, min(n - align, raw_n1 // align * align)) if (n >= 2 * align and n % align == 0) else raw_n1
    return n1, n - n1


def overlap_row_cut(rows: str | bytes | SupportsInt | SupportsIndex, overlap: float | str) -> tuple[int, int]:
    """The single integer boundary shared by transport, conversion, and gate."""
    try:
        total = int(rows)
    except (TypeError, ValueError) as exc:
        raise ModelingError("ep_alltoall_overlap_rows_invalid") from exc
    value: float = _validate_overlap(overlap)
    if total <= 0:
        return 0, 0
    if total < 2 or value <= 0.0:
        return total, 0
    first = max(1, min(total - 1, int(math.floor(total * (1.0 - value) + 0.5))))
    return first, total - first


def _allocate_rows(byte_rows: Sequence[float], *, row_bytes: float, first: int, total_rows: int) -> tuple[list[float], list[float]]:
    if not row_bytes:
        return [], []
    rows = [v / row_bytes for v in byte_rows]
    declared = math.fsum(rows)
    if declared <= 0.0:
        return [0.0 for _ in rows], [0.0 for _ in rows]
    scale = float(total_rows) / declared
    main, tail, cursor = list[float](), list[float](), 0.0
    for count in (v * scale for v in rows):
        start, stop = cursor, cursor + count
        taken = max(0.0, min(stop, float(first)) - start)
        main.append(taken * float(row_bytes))
        tail.append((count - taken) * float(row_bytes))
        cursor = stop
    return main, tail


def split_peer_traffic_rows(
    traffic: PeerTraffic, *, rows: int, first: int, row_bytes: float, overlap: float | None = None,
) -> tuple[PeerTraffic, PeerTraffic]:
    """Split peer traffic, retaining complete rows in explicit matrix columns."""
    if traffic.source_bytes:
        main_rows, tail_rows = _allocate_rows(traffic.source_bytes, row_bytes=row_bytes, first=first, total_rows=rows)
        return replace(traffic, source_bytes=tuple(main_rows)), replace(traffic, source_bytes=tuple(tail_rows))
    matrix = tuple(row.payload_bytes for row in traffic.rows)
    if traffic.model == Slot.of("matrix") and matrix:
        size = len(matrix)
        main, tail = [[0.0] * size for _ in range(size)], [[0.0] * size for _ in range(size)]
        keep = (1.0 - float(overlap)) if overlap is not None else (first / float(rows) if rows else 0.0)
        for dst in range(size):
            col = [row[dst] for row in matrix]
            col_total = math.fsum(col)
            if col_total <= 0.0:
                continue
            col_rows = col_total / float(row_bytes) if row_bytes else 0.0
            col_int = int(round(col_rows))
            is_int = (
                bool(row_bytes) and col_int > 0
                and math.isclose(col_rows, float(col_int), rel_tol=0.0, abs_tol=_INT_ROW_TOL)
                and all(math.isclose(c / float(row_bytes), float(round(c / float(row_bytes))), rel_tol=0.0, abs_tol=_INT_ROW_TOL) for c in col)
            )
            if is_int:
                cut = 1 if col_int == 1 else max(1, min(col_int - 1, int(math.floor(col_int * keep + 0.5))))
                before, after = _allocate_rows(col, row_bytes=row_bytes, first=cut, total_rows=col_int)
            else:
                before = [c * keep for c in col]
                after = [c - b for c, b in zip(col, before, strict=True)]
            for src in range(size):
                main[src][dst], tail[src][dst] = before[src], after[src]
        sm, st = _scale_peer_traffic(traffic, keep), _scale_peer_traffic(traffic, 1.0 - keep)
        return (
            replace(sm, rows=tuple(replace(r, payload_bytes=tuple(p)) for r, p in zip(sm.rows, main, strict=True))),
            replace(st, rows=tuple(replace(r, payload_bytes=tuple(p)) for r, p in zip(st.rows, tail, strict=True))),
        )
    ratio = first / rows if rows else 0.0
    return _scale_peer_traffic(traffic, ratio), _scale_peer_traffic(traffic, 1.0 - ratio)


def _ports_without_legacy_shapes(
    ports: OpPortContract, *, primary_output: Slot[PortName], output_layout: Slot[TensorLayoutDeclaration],
    native_tensor_view: Slot[TensorGeometry], tensor_outputs: tuple[TensorGeometry, ...],
) -> OpPortContract:
    return replace(
        fr.strip_legacy_port_shapes(ports),
        primary_output=primary_output, output_layout=output_layout,
        native_tensor_view=native_tensor_view, tensor_outputs=tensor_outputs,
    )


def _narrow_layout(layout: TensorLayoutDeclaration, width: int) -> TensorLayoutDeclaration:
    shape = Slot.of((*layout.shape.value[:-1], width)) if layout.shape.present and layout.shape.value else layout.shape
    storage = (
        Slot.of((*layout.storage_shape.value[:-1], width))
        if layout.storage_shape.present and layout.storage_shape.value
        else (shape if shape.present else layout.storage_shape)
    )
    elems = Slot.of(math.prod(storage.value)) if layout.storage_elements.present and storage.present else layout.storage_elements
    return replace(layout, shape=shape, storage_shape=storage, strides=(), storage_elements=elems)


def _narrow_geometry(item: TensorGeometry, width: int, *, ratio: float) -> TensorGeometry:
    return replace(
        item,
        shape=Slot.of((*item.shape.value[:-1], width)) if item.shape.present and item.shape.value else item.shape,
        layout=Slot.of(_narrow_layout(item.layout.value, width)) if item.layout.present else item.layout,
        storage_bytes=Slot.of(round(item.storage_bytes.value * ratio)) if item.storage_bytes.present else item.storage_bytes,
    )


def _collective_kind(family: str) -> SsaCollectiveKind:
    match family:
        case "allgather" | "reduce_scatter" | "allreduce" | "alltoall" | "alltoallv":
            return family
        case _:
            return "alltoall"


def _mesh_axis(raw: str) -> MeshAxisName:
    match raw:
        case ("world" | "external_dp" | "dp" | "pp" | "cp" | "pcp" | "dcp"
              | "tp" | "ep" | "local_tp" | "expert_tp" | "expert_dp" | "replicated" | "custom_subgroup"):
            return raw
        case "etp":
            return "expert_tp"
        case _:
            return "ep"


def _scale_node_portion(
    node: LogicalOpNode, ratio: float, *, suffix: str = "", stream: str | None = None,
    deps: tuple[str, ...] | None = None, peer_traffic: Slot[PeerTraffic] = EMPTY_SLOT,
) -> LogicalOpNode:
    sharding = node.sharding
    if not peer_traffic.present and sharding.peer_traffic.present:
        peer_traffic = Slot.of(_scale_peer_traffic(sharding.peer_traffic.value, ratio))
    coll_id = Slot.of(CommunicatorId(sharding.collective_id.value.value + suffix)) if suffix and sharding.collective_id.present else sharding.collective_id
    return replace(
        node, op_id=node.op_id + suffix,
        data_deps=node.data_deps if deps is None else deps,
        stream=node.stream if stream is None else stream,
        sharding=replace(
            sharding, collective_id=coll_id, peer_traffic=peer_traffic,
            ep_alltoall_overlap_branch=Slot.of(True) if suffix else sharding.ep_alltoall_overlap_branch,
        ),
    )


def declare_received_value_logical(
    node: LogicalOpNode, *, dtype: str, shape: Sequence[int], row_bytes: float, storage: str = "",
    binding: str = "static", binding_name: str = "", state_version: int | str | None = None,
    issued_rows: int | None = None, capacity_rows: int | None = None,
) -> LogicalOpNode:
    """Declare the tensor and write footprint of a receiving collective SSA ``LogicalOpNode``."""
    del binding, binding_name, issued_rows, capacity_rows
    declared_shape = tuple(shape)
    rows, width = declared_shape[0], (declared_shape[1] if len(declared_shape) > 1 else 1)
    dt_code = DTypeCode(dtype)
    output = node.ports.primary_output.value_or(PortName("output"))
    layout_fmt = node.ports.output_layout.value.format if node.ports.output_layout.present else ""
    layout = TensorLayoutDeclaration(shape=Slot.of(declared_shape), storage_shape=Slot.of(declared_shape), format=layout_fmt)
    tensor = TensorGeometry(
        output, dtype=Slot.of(dt_code), shape=Slot.of(declared_shape), layout=Slot.of(layout),
        data_version=Slot.of(state_version) if state_version is not None else EMPTY_SLOT,
    )
    tensor_outputs = tuple(tensor if item.port == output else item for item in node.ports.tensor_outputs) if node.ports.tensor_outputs else ()
    memory = node.execution.memory
    footprint = rows * row_bytes
    accesses = (*memory.memory_accesses, MemoryAccessDeclaration(storage, "write", footprint)) if storage else memory.memory_accesses
    out_spec = TensorSpec(output.value, declared_shape, dt_code, round(footprint))
    logical_outputs = (out_spec, *(s for s in node.logical_outputs if s.name != output.value)) if node.logical_outputs else (out_spec,)
    return replace(
        node, logical_outputs=logical_outputs,
        ports=_ports_without_legacy_shapes(node.ports, primary_output=Slot.of(output), output_layout=Slot.of(layout), native_tensor_view=Slot.of(tensor), tensor_outputs=tensor_outputs),
        quant=replace(node.quant, output_format=Slot.of(op_enums.parse_numeric_format(dtype))),
        execution=replace(
            node.execution,
            memory=replace(memory, payload_row_bytes=Slot.of(row_bytes), payload_edge_bytes=Slot.of(footprint), memory_accesses=accesses),
            token_work=replace(node.execution.token_work, payload_rows=Slot.of(rows), row_elements=Slot.of(width)),
        ),
    )


def received_value_contract_logical(node: LogicalOpNode) -> _ReceivedValueContract:
    """Project a receiving collective SSA node's typed output at the row-view boundary."""
    dtype = node.quant.output_format.text_or(fr.node_primary_dtype(node).value)
    if not dtype:
        raise ModelingError(f"ep_alltoall_received_value_requires_declared_output:{node.op_id}")
    output = node.ports.primary_output.value_or(PortName("output"))
    tensor = node.ports.native_tensor_view.value_or(TensorGeometry(output))
    shape = (
        tensor.shape.value if tensor.shape.present
        else node.ports.output_layout.value.shape.value if node.ports.output_layout.present and node.ports.output_layout.value.shape.present
        else fr.node_primary_shape(node)
    )
    if not shape:
        raise ModelingError(f"ep_alltoall_received_value_requires_declared_shape:{node.op_id}")
    memory = node.execution.memory
    return {
        "producer": node.op_id, "output": output.value, "dtype": dtype, "shape": shape,
        "row_bytes": memory.payload_row_bytes.value_or(shape[-1] * dtype_bytes(dtype)),
        "storage": next((a.buffer for a in reversed(memory.memory_accesses) if a.direction == "write"), ""),
        "alias_of": node.ports.alias_of.value.value if node.ports.alias_of.present else node.op_id,
        "state_version": tensor.data_version.value if tensor.data_version.present else None,
        "binding": "static", "binding_name": "",
    }


def split_ep_alltoall_dispatch_overlap_logical(
    node: LogicalOpNode, options: Mapping[str, float | str], *, rows: int | None = None,
    row_bytes: float | None = None, row_cut: tuple[int, int] | None = None,
) -> tuple[tuple[LogicalOpNode, ...], str | None]:
    """Split an EP AllToAll dispatch ``LogicalOpNode`` by complete destination rows."""
    overlap = float(options["overlap"]) if "overlap" in options else 0.0
    if not options.get("ep_alltoall") or overlap <= 0.0 or options.get("ep") == 1:
        return (node,), None
    sharding, work, memory = node.sharding, node.execution.token_work, node.execution.memory
    primary_sh = fr.node_primary_shape(node)
    if rows is None:
        rows = work.payload_rows.value_or(primary_sh[0] if primary_sh else 0)
    if row_bytes is None:
        fallback_rb = float(primary_sh[-1] * dtype_bytes(fr.node_primary_dtype(node).value)) if primary_sh else 0.0
        row_bytes = memory.payload_row_bytes.value_or(memory.row_bytes.value_or(fallback_rb))
    traffic = sharding.peer_traffic
    is_matrix = traffic.present and traffic.value.model == Slot.of("matrix")
    moe = node.execution.moe
    if is_matrix and (moe.routing_basis.text_or("") in _EXPLICIT_ROUTING_BASES or sharding.traffic_model.text_or("") in _EXPLICIT_ROUTING_BASES):
        main, tail = split_peer_traffic_rows(traffic.value, rows=rows, first=0, row_bytes=row_bytes, overlap=overlap)
        main_n = _scale_node_portion(node, 1.0 - overlap, peer_traffic=Slot.of(main))
        over_n = _scale_node_portion(node, overlap, suffix="_overlap", stream="ep_alltoall_comm_stream", deps=(main_n.op_id,), peer_traffic=Slot.of(tail))
        return (main_n, over_n), over_n.op_id
    if rows < 2:
        main_n = _scale_node_portion(node, 1.0 - overlap)
        over_n = _scale_node_portion(node, overlap, suffix="_overlap", stream="ep_alltoall_comm_stream", deps=(main_n.op_id,))
        return (main_n, over_n), over_n.op_id
    if row_cut is None:
        first, second = overlap_row_cut(rows, overlap)
    else:
        cut_total = int(row_cut[0]) + int(row_cut[1])
        first = int(row_cut[0]) if (cut_total == rows and int(row_cut[0]) >= 1 and int(row_cut[1]) >= 1) else max(
            1, min(rows - 1, int(math.floor(rows * (float(row_cut[0]) / float(cut_total) if cut_total > 0 else 1.0 - overlap) + 0.5))),
        )
        second = rows - first
    main_t: Slot[PeerTraffic] = EMPTY_SLOT
    tail_t: Slot[PeerTraffic] = EMPTY_SLOT
    if traffic.present and not is_matrix:
        main_p, tail_p = split_peer_traffic_rows(traffic.value, rows=rows, first=first, row_bytes=row_bytes)
        main_t, tail_t = Slot.of(main_p), Slot.of(tail_p)

    def mark_rows(part: LogicalOpNode, start: int, stop: int) -> LogicalOpNode:
        return replace(part, sharding=replace(
            part.sharding, ep_alltoall_row_cut=Slot.of(IntSpan(first, second)),
            ep_alltoall_physical_row_start=Slot.of(start), ep_alltoall_physical_row_stop=Slot.of(stop),
        ))

    main_n = mark_rows(_scale_node_portion(node, first / rows, peer_traffic=main_t), 0, first)
    over_n = mark_rows(_scale_node_portion(node, second / rows, suffix="_overlap", stream="ep_alltoall_comm_stream", deps=(main_n.op_id,), peer_traffic=tail_t), first, rows)
    return (main_n, over_n), over_n.op_id


def _with_column_width_logical(node: LogicalOpNode, new_width: int, *, ratio: float, start: int = 0) -> LogicalOpNode:
    width, memory, ports = int(new_width), node.execution.memory, node.ports
    out_layout = ports.output_layout
    if out_layout.present and (out_layout.value.shape.present or out_layout.value.storage_shape.present):
        out_layout = Slot.of(_narrow_layout(out_layout.value, width))
    elif ports.output_shape.present and ports.output_shape.value:
        narrowed = (*ports.output_shape.value[:-1], width)
        out_layout = Slot.of(TensorLayoutDeclaration(shape=Slot.of(narrowed), storage_shape=Slot.of(narrowed), format=out_layout.value.format if out_layout.present else ""))
    native_view = Slot.of(_narrow_geometry(ports.native_tensor_view.value, width, ratio=ratio)) if ports.native_tensor_view.present else ports.native_tensor_view
    tensor_outputs = tuple(_narrow_geometry(i, width, ratio=ratio) for i in ports.tensor_outputs) if ports.tensor_outputs else ()
    narrowed_ports = _ports_without_legacy_shapes(ports, primary_output=ports.primary_output, output_layout=out_layout, native_tensor_view=native_view, tensor_outputs=tensor_outputs)
    upd_exec = replace(node.execution, memory=replace(
        memory,
        payload_row_bytes=Slot.of(memory.payload_row_bytes.value * ratio) if memory.payload_row_bytes.present else memory.payload_row_bytes,
        payload_edge_bytes=Slot.of(memory.payload_edge_bytes.value * ratio) if memory.payload_edge_bytes.present else memory.payload_edge_bytes,
    ))
    base_sh = fr.node_primary_shape(node)
    if not base_sh:
        return replace(node, ports=narrowed_ports, execution=upd_exec)
    comm_kind = _collective_kind(node.semantic_kind)
    raw_axis = node.sharding.comm_axis.value.value if node.sharding.comm_axis.present else (node.sharding.group_axis.value.value if node.sharding.group_axis.present else "ep")
    dt_code = parse_dtype_code(fr.node_primary_dtype(node).value)
    builder = LogicalGraphBuilder(layer_idx=node.layer_idx, role=node.role, stage=node.stage, requests=node.requests)
    src_val = builder.input("x", base_sh, dt_code, producer=NodeId(node.data_deps[0]) if node.data_deps else None)
    narrowed_val = builder.narrow(src_val, axis=-1, start=start, length=width)
    builder.collective(
        narrowed_val, kind=comm_kind, axis=_mesh_axis(raw_axis), group_size=max(1, node.sharding.comm_group_size.value_or(1)),
        dim=0, received_extent=Slot.of(base_sh[0]) if comm_kind == "alltoallv" else EMPTY_SLOT,
        name=node.op_id, accepts_strided=True, stream=node.stream, capture=node.capture,
    )
    built = builder.nodes[-1]
    return replace(
        node, logical_inputs=built.logical_inputs, logical_outputs=built.logical_outputs,
        ports=narrowed_ports, execution=upd_exec,
    )


def split_ep_alltoall_combine_overlap_logical(
    node: LogicalOpNode, options: Mapping[str, float | str], *, overlap_deps: tuple[str, ...],
    main_deps: tuple[str, ...], dispatch_overlap_id: str | None = None, column_split: tuple[int, int] | None = None,
) -> tuple[tuple[LogicalOpNode, ...], str]:
    """Split an EP AllToAll combine ``LogicalOpNode`` along aligned down-projection output columns."""
    overlap = float(options["overlap"]) if "overlap" in options else 0.0
    sharding = node.sharding
    orig_rev = sharding.reverse_of_collective
    if not options.get("ep_alltoall") or overlap <= 0.0 or options.get("ep") == 1:
        return (node,), node.op_id
    base_sh = fr.node_primary_shape(node)
    if column_split is not None:
        n1, n2 = int(column_split[0]), int(column_split[1])
        width = n1 + n2
    elif base_sh:
        width = int(base_sh[-1])
        n1, n2 = down_overlap_columns(width, overlap)
    else:
        width = n1 = n2 = 0
    parts: tuple[CommunicatorId, ...] = (orig_rev.value,) if orig_rev.present else ()
    if parts and dispatch_overlap_id is not None:
        parts = (*parts, CommunicatorId(dispatch_overlap_id))
    if width < 2 or n1 < 1 or n2 < 1:
        if parts and dispatch_overlap_id is not None:
            upd = replace(node, data_deps=tuple(dict.fromkeys((*node.data_deps, dispatch_overlap_id), True)), sharding=replace(sharding, reverse_of_collective_parts=parts))
            return (upd,), upd.op_id
        return (node,), node.op_id

    def mark_cols(part: LogicalOpNode, start: int, stop: int) -> LogicalOpNode:
        return replace(part, sharding=replace(
            part.sharding, ep_alltoall_column_cut=Slot.of(IntSpan(n1, n2)),
            ep_alltoall_column_span=Slot.of(IntSpan(start, stop)), reverse_of_collective_parts=parts,
        ))

    r1, r2 = n1 / width, n2 / width
    over_n = mark_cols(_with_column_width_logical(_scale_node_portion(node, r1, suffix="_overlap", stream="ep_alltoall_comm_stream", deps=overlap_deps or node.data_deps), n1, ratio=r1, start=0), 0, n1)
    main_n = mark_cols(_with_column_width_logical(_scale_node_portion(node, r2, deps=tuple(dict.fromkeys((*main_deps, over_n.op_id), True))), n2, ratio=r2, start=n1), n1, width)
    return (over_n, main_n), main_n.op_id
