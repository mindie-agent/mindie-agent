# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Split expert-parallel exchange and expert work along declared overlap boundaries."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, SupportsIndex, SupportsInt, TypedDict

from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.domain_types import CommunicatorId, PortName
from mindie_agent.sim.ir.op_contracts import OpPortContract, PeerTraffic
from mindie_agent.sim.ir.op_domain_contracts import (
    IntSpan,
    MemoryAccessDeclaration,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_extended_contracts import TransportExecutionDeclaration
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes

from .expert_parallelism import (
    _EXPLICIT_ROUTING_BASES,
    _INT_ROW_TOL,
    _matrix_link_bytes,
    _resolve_exact_row_bytes,
    _scale_peer_traffic,
    _validate_overlap,
)

if TYPE_CHECKING:
    from mindie_agent.sim.schema.operators import OpSpec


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
    alignment = _DOWN_OVERLAP_COLUMN_ALIGNMENT
    n1 = raw_n1
    if n >= 2 * alignment and n % alignment == 0:
        n1 = max(alignment, min(n - alignment, raw_n1 // alignment * alignment))
    return n1, n - n1

def _scale_op_portion(
    op: OpSpec, ratio: float, *, suffix: str = "", stream: str | None = None,
    deps: tuple[str, ...] | None = None, peer_traffic: Slot[PeerTraffic] = EMPTY_SLOT,
    link_bytes_override: float | None = None,
) -> OpSpec:
    sharding = op.sharding
    if not peer_traffic.present and sharding.peer_traffic.present:
        peer_traffic = Slot.of(_scale_peer_traffic(sharding.peer_traffic.value, ratio))
    collective_id = sharding.collective_id
    if suffix and collective_id.present:
        collective_id = Slot.of(CommunicatorId(collective_id.value.value + suffix))
    return replace(
        op,
        op_id=op.op_id + suffix,
        recipe=op.recipe + suffix,
        deps=op.deps if deps is None else deps,
        stream=op.stream if stream is None else stream,
        link_bytes=link_bytes_override if link_bytes_override is not None else op.link_bytes * ratio,
        sharding=replace(
            sharding, collective_id=collective_id, peer_traffic=peer_traffic,
            ep_alltoall_overlap_branch=Slot.of(True) if suffix else sharding.ep_alltoall_overlap_branch,
        ),
    )


def overlap_row_cut(rows: str | bytes | SupportsInt | SupportsIndex, overlap: float | str) -> tuple[int, int]:
    """The single integer boundary shared by transport, conversion and gate.

    Both sides of the boundary are complete assignment rows.  The cut is
    decided once from the received-row count; callers with a different row
    basis (for example the source payload edge) project it through the same
    fraction instead of re-deriving a second split from the overlap ratio.
    """
    try:
        total = int(rows)
    except (TypeError, ValueError) as exc:
        raise ModelingError("ep_alltoall_overlap_rows_invalid") from exc
    value: float = _validate_overlap(overlap)
    if total <= 0:
        return 0, 0
    if total < 2 or value <= 0.0:
        return total, 0
    first = int(math.floor(total * (1.0 - value) + 0.5))
    first = max(1, min(total - 1, first))
    return first, total - first


def _allocate_rows(
    byte_rows: Sequence[float], *,
    row_bytes: float, first: int, total_rows: int,
) -> tuple[list[float], list[float]]:
    """Allocate integer rows in source order to the first/second chunk."""
    if not row_bytes:
        return ([], [])
    rows = [value / row_bytes for value in byte_rows]
    declared = math.fsum(rows)
    if declared <= 0.0:
        return ([0.0 for _ in rows], [0.0 for _ in rows])
    scale = float(total_rows) / declared
    rows = [value * scale for value in rows]
    main, tail = [], []
    cursor = 0.0
    for count in rows:
        start, stop = cursor, cursor + count
        taken = max(0.0, min(stop, float(first)) - start)
        main.append(taken * float(row_bytes))
        tail.append((count - taken) * float(row_bytes))
        cursor = stop
    return main, tail


def split_peer_traffic_rows(
    traffic: PeerTraffic, *, rows: int, first: int, row_bytes: float,
    overlap: float | None = None,
) -> tuple[PeerTraffic, PeerTraffic]:
    """Split peer traffic, retaining complete rows in explicit matrix columns."""
    if traffic.source_bytes:
        main_rows, tail_rows = _allocate_rows(traffic.source_bytes, row_bytes=row_bytes, first=first, total_rows=rows)
        return replace(traffic, source_bytes=tuple(main_rows)), replace(traffic, source_bytes=tuple(tail_rows))
    matrix = tuple(row.payload_bytes for row in traffic.rows)
    if traffic.model == Slot.of("matrix") and matrix:
        size = len(matrix)
        main = [[0.0] * size for _ in range(size)]
        tail = [[0.0] * size for _ in range(size)]
        keep_fraction = (
            (1.0 - float(overlap))
            if overlap is not None
            else (first / float(rows) if rows else 0.0)
        )
        for destination in range(size):
            column = [row[destination] for row in matrix]
            col_total = math.fsum(column)
            if col_total <= 0.0:
                continue
            column_rows = col_total / float(row_bytes) if row_bytes else 0.0
            column_int = int(round(column_rows))
            is_integer_col = (
                bool(row_bytes)
                and column_int > 0
                and math.isclose(column_rows, float(column_int),
                                 rel_tol=0.0, abs_tol=_INT_ROW_TOL)
                and all(
                    math.isclose(
                        cell / float(row_bytes),
                        float(round(cell / float(row_bytes))),
                        rel_tol=0.0, abs_tol=_INT_ROW_TOL,
                    )
                    for cell in column
                )
            )
            if is_integer_col:
                if column_int == 1:
                    cut = 1
                else:
                    cut = int(math.floor(column_int * keep_fraction + 0.5))
                    cut = max(1, min(column_int - 1, cut))
                before, after = _allocate_rows(column, row_bytes=row_bytes,
                                               first=cut, total_rows=column_int)
            else:
                before = [cell * keep_fraction for cell in column]
                after = [cell - b for cell, b in zip(column, before, strict=True)]
            for source in range(size):
                main[source][destination] = before[source]
                tail[source][destination] = after[source]
        scaled_main = _scale_peer_traffic(traffic, keep_fraction)
        scaled_tail = _scale_peer_traffic(traffic, 1.0 - keep_fraction)
        return (
            replace(scaled_main, rows=tuple(
                replace(row, payload_bytes=tuple(payload)) for row, payload in zip(scaled_main.rows, main, strict=True)
            )),
            replace(scaled_tail, rows=tuple(
                replace(row, payload_bytes=tuple(payload)) for row, payload in zip(scaled_tail.rows, tail, strict=True)
            )),
        )
    ratio = first / rows if rows else 0.0
    return _scale_peer_traffic(traffic, ratio), _scale_peer_traffic(traffic, 1.0 - ratio)


def _ports_without_legacy_shapes(
    ports: OpPortContract,
    *,
    primary_output: Slot[PortName],
    output_layout: Slot[TensorLayoutDeclaration],
    native_tensor_view: Slot[TensorGeometry],
    tensor_outputs: tuple[TensorGeometry, ...],
) -> OpPortContract:
    """Reconstruct ``OpPortContract`` without legacy ``output_shape``/``input_shape``."""
    return OpPortContract(
        input_bindings=ports.input_bindings,
        retained_ports=ports.retained_ports,
        control_edges=ports.control_edges,
        alias_of=ports.alias_of,
        activation_producer=ports.activation_producer,
        payload_producer=ports.payload_producer,
        topk_ids_producer=ports.topk_ids_producer,
        primary_output=primary_output,
        source_input=ports.source_input,
        source_output=ports.source_output,
        published_call_output=ports.published_call_output,
        input_rows=ports.input_rows,
        input_tensor_count=ports.input_tensor_count,
        output_count=ports.output_count,
        materialized=ports.materialized,
        component_exit=ports.component_exit,
        materialization=ports.materialization,
        materialization_reason=ports.materialization_reason,
        layout_b=ports.layout_b,
        layout_key=ports.layout_key,
        layout_query=ports.layout_query,
        source_layout=ports.source_layout,
        target_layout=ports.target_layout,
        output_layout=output_layout,
        native_tensor_view=native_tensor_view,
        native_tensor_views=ports.native_tensor_views,
        tensor_inputs=ports.tensor_inputs,
        tensor_outputs=tensor_outputs,
        source_views=ports.source_views,
        compact_indices_shape=ports.compact_indices_shape,
        vision_slice_shape=ports.vision_slice_shape,
        vision_slice_start=ports.vision_slice_start,
        outputs=ports.outputs,
        kv_ports=ports.kv_ports,
        request_shapes=ports.request_shapes,
        packed_projection_slices=ports.packed_projection_slices,
        input_port_versions=ports.input_port_versions,
        output_port_aliases=ports.output_port_aliases,
        producer_link=ports.producer_link,
        affine_realizations=ports.affine_realizations,
    )


def _narrow_layout(layout: TensorLayoutDeclaration, width: int) -> TensorLayoutDeclaration:
    """Narrow a layout's trailing dimension across shape and storage_shape, resetting strides."""
    shape = (
        Slot.of((*layout.shape.value[:-1], width))
        if layout.shape.present and layout.shape.value
        else layout.shape
    )
    storage = (
        Slot.of((*layout.storage_shape.value[:-1], width))
        if layout.storage_shape.present and layout.storage_shape.value
        else (shape if shape.present else layout.storage_shape)
    )
    elements = (
        Slot.of(math.prod(storage.value))
        if layout.storage_elements.present and storage.present
        else layout.storage_elements
    )
    return replace(layout, shape=shape, storage_shape=storage, strides=(), storage_elements=elements)


def _narrow_geometry(item: TensorGeometry, width: int, *, ratio: float) -> TensorGeometry:
    """Narrow a tensor geometry's shape, embedded layout, and storage bytes."""
    return replace(
        item,
        shape=Slot.of((*item.shape.value[:-1], width)) if item.shape.present and item.shape.value else item.shape,
        layout=Slot.of(_narrow_layout(item.layout.value, width)) if item.layout.present else item.layout,
        storage_bytes=Slot.of(round(item.storage_bytes.value * ratio))
        if item.storage_bytes.present else item.storage_bytes,
    )


def declare_received_value(
    op: OpSpec, *, dtype: str, shape: Sequence[int], row_bytes: float, storage: str = "",
    binding: str = "static", binding_name: str = "", state_version: int | str | None = None,
    issued_rows: int | None = None, capacity_rows: int | None = None,
) -> OpSpec:
    """Declare the tensor and write footprint of the receiving collective."""
    declared_shape = tuple(shape)
    rows = declared_shape[0]
    width = declared_shape[1] if len(declared_shape) > 1 else 1
    output = op.ports.primary_output.value_or(PortName("output"))
    layout_format = op.ports.output_layout.value.format if op.ports.output_layout.present else ""
    layout = TensorLayoutDeclaration(
        shape=Slot.of(declared_shape), storage_shape=Slot.of(declared_shape), format=layout_format,
    )
    tensor = TensorGeometry(
        output, dtype=Slot.of(DTypeCode(dtype)), shape=Slot.of(declared_shape), layout=Slot.of(layout),
        data_version=Slot.of(state_version) if state_version is not None else EMPTY_SLOT,
    )
    tensor_outputs = (
        tuple(tensor if item.port == output else item for item in op.ports.tensor_outputs)
        if op.ports.tensor_outputs else ()
    )
    execution = op.execution
    memory = execution.memory
    footprint = rows * row_bytes
    accesses = memory.memory_accesses
    if storage:
        accesses = (*accesses, MemoryAccessDeclaration(storage, "write", footprint))
    return replace(
        op, dtype=dtype,
        ports=_ports_without_legacy_shapes(
            op.ports,
            primary_output=Slot.of(output),
            output_layout=Slot.of(layout),
            native_tensor_view=Slot.of(tensor),
            tensor_outputs=tensor_outputs,
        ),
        quant=replace(op.quant, output_format=Slot.of(op_enums.parse_numeric_format(dtype))),
        execution=replace(
            execution,
            memory=replace(memory, payload_row_bytes=Slot.of(row_bytes),
                           payload_edge_bytes=Slot.of(footprint), memory_accesses=accesses),
            token_work=replace(execution.token_work, payload_rows=Slot.of(rows), row_elements=Slot.of(width)),
        ),
    )


def received_value_contract(op: OpSpec) -> _ReceivedValueContract:
    """Project the collective's own typed output at the row-view caller boundary."""
    dtype = op.quant.output_format.text_or(op.dtype)
    if not dtype:
        raise ModelingError(f"ep_alltoall_received_value_requires_declared_output:{op.op_id}")
    output = op.ports.primary_output.value_or(PortName("output"))
    tensor = op.ports.native_tensor_view.value_or(TensorGeometry(output))
    shape = (
        tensor.shape.value
        if tensor.shape.present
        else op.ports.output_layout.value.shape.value
        if op.ports.output_layout.present and op.ports.output_layout.value.shape.present
        else op.ports.output_shape.value_or(op.local_shape)
    )
    if not shape:
        raise ModelingError(f"ep_alltoall_received_value_requires_declared_shape:{op.op_id}")
    memory = op.execution.memory
    return {
        "producer": op.op_id,
        "output": output.value,
        "dtype": dtype,
        "shape": shape,
        "row_bytes": memory.payload_row_bytes.value_or(shape[-1] * dtype_bytes(dtype)),
        "storage": next((access.buffer for access in reversed(memory.memory_accesses)
                         if access.direction == "write"), ""),
        "alias_of": op.ports.alias_of.value.value if op.ports.alias_of.present else op.op_id,
        "state_version": tensor.data_version.value if tensor.data_version.present else None,
        "binding": "static",
        "binding_name": "",
    }


def split_ep_alltoall_dispatch_overlap(
    op: OpSpec, options: Mapping[str, float | str], *, rows: int | None = None,
    row_bytes: float | None = None, row_cut: tuple[int, int] | None = None,
) -> tuple[tuple[OpSpec, ...], str | None]:
    """Split dispatch by complete destination rows, not by the ratio scalar.

    ``row_cut`` is the integer boundary already chosen on the received-row
    basis.  Cohort-wide explicit matrices split strictly from cohort-wide
    column counts and ``overlap`` so every rank declares identical peer traffic.
    """
    overlap = float(options.get("overlap", 0.0))
    if not options.get("ep_alltoall") or overlap <= 0.0 or options.get("ep") == 1:
        return (op,), None
    sharding = op.sharding
    work = op.execution.token_work
    memory = op.execution.memory
    if rows is None:
        rows = work.payload_rows.value_or(op.local_shape[0] if op.local_shape else 0)
    if row_bytes is None:
        row_bytes = memory.payload_row_bytes.value_or(memory.row_bytes.value_or(_resolve_exact_row_bytes(op) or 0.0))
    traffic = sharding.peer_traffic
    is_matrix = traffic.present and traffic.value.model == Slot.of("matrix")
    moe = op.execution.moe
    if is_matrix and (
        moe.routing_basis.text_or("") in _EXPLICIT_ROUTING_BASES
        or sharding.traffic_model.text_or("") in _EXPLICIT_ROUTING_BASES
    ):
        main, tail = split_peer_traffic_rows(traffic.value, rows=rows, first=0, row_bytes=row_bytes, overlap=overlap)
        transport = op.execution.transport.value_or(TransportExecutionDeclaration())
        basis = transport.peer_volume_basis.text_or(moe.peer_basis.text_or(""))
        rank = moe.peer_rank.value_or(0)
        main_link = _matrix_link_bytes(tuple(row.payload_bytes for row in main.rows), peer_volume_basis=basis, rank=rank)
        tail_link = _matrix_link_bytes(tuple(row.payload_bytes for row in tail.rows), peer_volume_basis=basis, rank=rank)
        main_op = _scale_op_portion(op, 1.0 - overlap, peer_traffic=Slot.of(main), link_bytes_override=main_link)
        over_op = _scale_op_portion(
            op, overlap, suffix="_overlap", stream="ep_alltoall_comm_stream",
            deps=(main_op.op_id,), peer_traffic=Slot.of(tail), link_bytes_override=tail_link,
        )
        return (main_op, over_op), over_op.op_id
    if rows < 2:
        # Keep completion identities across cohort ranks with zero or one statistical row.
        main_op = _scale_op_portion(op, 1.0 - overlap)
        over_op = _scale_op_portion(op, overlap, suffix="_overlap", stream="ep_alltoall_comm_stream", deps=(main_op.op_id,))
        return (main_op, over_op), over_op.op_id
    if row_cut is None:
        first, second = overlap_row_cut(rows, overlap)
    else:
        cut_total = int(row_cut[0]) + int(row_cut[1])
        if cut_total == rows and int(row_cut[0]) >= 1 and int(row_cut[1]) >= 1:
            first = int(row_cut[0])
        else:
            fraction = (float(row_cut[0]) / float(cut_total)
                        if cut_total > 0 else 1.0 - overlap)
            first = max(1, min(rows - 1,
                               int(math.floor(rows * fraction + 0.5))))
        second = rows - first
    main_traffic: Slot[PeerTraffic] = EMPTY_SLOT
    tail_traffic: Slot[PeerTraffic] = EMPTY_SLOT
    if traffic.present and not is_matrix:
        main, tail = split_peer_traffic_rows(traffic.value, rows=rows, first=first, row_bytes=row_bytes)
        main_traffic, tail_traffic = Slot.of(main), Slot.of(tail)

    def mark_rows(part: OpSpec, start: int, stop: int) -> OpSpec:
        return replace(
            part,
            sharding=replace(
                part.sharding, ep_alltoall_row_cut=Slot.of(IntSpan(first, second)),
                ep_alltoall_physical_row_start=Slot.of(start), ep_alltoall_physical_row_stop=Slot.of(stop),
            ),
        )

    main_op = mark_rows(_scale_op_portion(op, first / rows, peer_traffic=main_traffic), 0, first)
    over_op = mark_rows(_scale_op_portion(
        op, second / rows, suffix="_overlap", stream="ep_alltoall_comm_stream",
        deps=(main_op.op_id,), peer_traffic=tail_traffic,
    ), first, rows)
    return (main_op, over_op), over_op.op_id


def _with_column_width(op: OpSpec, new_width: int, *, ratio: float) -> OpSpec:
    """Update a column-split combine op's declared tensor width to its chunk span."""
    width = int(new_width)
    local_shape = (*op.local_shape[:-1], width) if op.local_shape else op.local_shape
    sem_shape = (
        (*op.semantic_shape[:-1], width)
        if op.semantic_shape and len(op.semantic_shape) == len(op.local_shape)
        else op.semantic_shape
    )
    padded_shape = (*op.padded_shape[:-1], width) if op.padded_shape else op.padded_shape
    launch_shape = (
        (*op.launch_shape[:-1], width)
        if op.launch_shape and len(op.launch_shape) == len(op.local_shape)
        else op.launch_shape
    )
    memory = op.execution.memory
    ports = op.ports
    output_layout = ports.output_layout
    if output_layout.present and (
        output_layout.value.shape.present or output_layout.value.storage_shape.present
    ):
        output_layout = Slot.of(_narrow_layout(output_layout.value, width))
    elif ports.output_shape.present and ports.output_shape.value:
        narrowed = (*ports.output_shape.value[:-1], width)
        layout_format = output_layout.value.format if output_layout.present else ""
        output_layout = Slot.of(TensorLayoutDeclaration(
            shape=Slot.of(narrowed), storage_shape=Slot.of(narrowed), format=layout_format,
        ))
    native_view = (
        Slot.of(_narrow_geometry(ports.native_tensor_view.value, width, ratio=ratio))
        if ports.native_tensor_view.present else ports.native_tensor_view
    )
    tensor_outputs = (
        tuple(_narrow_geometry(item, width, ratio=ratio) for item in ports.tensor_outputs)
        if ports.tensor_outputs else ()
    )
    narrowed_ports = _ports_without_legacy_shapes(
        ports,
        primary_output=ports.primary_output,
        output_layout=output_layout,
        native_tensor_view=native_view,
        tensor_outputs=tensor_outputs,
    )
    return replace(
        op, local_shape=local_shape, semantic_shape=sem_shape, padded_shape=padded_shape,
        launch_shape=launch_shape, ports=narrowed_ports,
        execution=replace(op.execution, memory=replace(
            memory,
            payload_row_bytes=Slot.of(memory.payload_row_bytes.value * ratio)
            if memory.payload_row_bytes.present else memory.payload_row_bytes,
            payload_edge_bytes=Slot.of(memory.payload_edge_bytes.value * ratio)
            if memory.payload_edge_bytes.present else memory.payload_edge_bytes,
        )),
    )


def split_ep_alltoall_combine_overlap(
    op: OpSpec, options: Mapping[str, float | str], *, overlap_deps: tuple[str, ...],
    main_deps: tuple[str, ...], dispatch_overlap_id: str | None = None,
    column_split: tuple[int, int] | None = None,
) -> tuple[tuple[OpSpec, ...], str]:
    """Split combine along the actual aligned down-projection output columns."""
    overlap = float(options.get("overlap", 0.0))
    sharding = op.sharding
    orig_reverse = sharding.reverse_of_collective
    if not options.get("ep_alltoall") or overlap <= 0.0 or options.get("ep") == 1:
        return (op,), op.op_id
    if column_split is not None:
        n1, n2 = int(column_split[0]), int(column_split[1])
        width = n1 + n2
    elif op.local_shape:
        width = int(op.local_shape[-1])
        n1, n2 = down_overlap_columns(width, overlap)
    else:
        width = n1 = n2 = 0
    parts: tuple[CommunicatorId, ...] = (orig_reverse.value,) if orig_reverse.present else ()
    if parts and dispatch_overlap_id is not None:
        parts = (*parts, CommunicatorId(dispatch_overlap_id))
    if width < 2 or n1 < 1 or n2 < 1:
        if parts and dispatch_overlap_id is not None:
            updated = replace(
                op, deps=tuple(dict.fromkeys((*op.deps, dispatch_overlap_id), False)),
                sharding=replace(sharding, reverse_of_collective_parts=parts),
            )
            return (updated,), updated.op_id
        return (op,), op.op_id

    def mark_columns(part: OpSpec, start: int, stop: int) -> OpSpec:
        return replace(part, sharding=replace(
            part.sharding, ep_alltoall_column_cut=Slot.of(IntSpan(n1, n2)),
            ep_alltoall_column_span=Slot.of(IntSpan(start, stop)),
            reverse_of_collective_parts=parts,
        ))

    early_ratio, late_ratio = n1 / width, n2 / width
    over_op = _scale_op_portion(
        op, early_ratio, suffix="_overlap", stream="ep_alltoall_comm_stream",
        deps=overlap_deps or op.deps,
    )
    over_op = mark_columns(_with_column_width(over_op, n1, ratio=early_ratio), 0, n1)
    main_op = _scale_op_portion(op, late_ratio, deps=tuple(dict.fromkeys((*main_deps, over_op.op_id), False)))
    main_op = mark_columns(_with_column_width(main_op, n2, ratio=late_ratio), n1, width)
    return (over_op, main_op), main_op.op_id
