# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tensor views and explicit consumer materialization.

[Role] Translate layout requirements into real transfers in the operator DAG.
[Invariants] A view is free only when its address map can be retained.
  A copy reads the selected payload, not the full backing allocation.
  Consumer contracts and dtype determine work, never measured durations.
[Timeouts & Locks] O(active tensor descriptors), no locks or device I/O.
[Side-Effect Policy] Appends operators to the caller's Builder only.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.affine_legalize import (
    BITS_PER_BYTE,
    AffinePortRealization,
    AffinePortReference,
)
from mindie_agent.sim.ir.bindings import (
    BitAffineIndexMap,
    DTypeCode,
    NodeId,
    PortName,
    parse_dtype_code,
)
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    ControlEdgeRecord,
    OpPortContract,
    OpQuantContract,
    PortBindingRecord,
)
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry, TensorLayoutDeclaration
from mindie_agent.sim.ir.op_execution_contracts import EMPTY_OP_EXECUTION_CONTRACT
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.fusion_regions import (
    node_primary_dtype,
)
from mindie_agent.sim.prediction.values.typed import produced_values_logical
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue

if TYPE_CHECKING:
    from .lowering import BuilderCoordinates


_DTYPE_CANONICAL = {
    "float32": "fp32", "bfloat16": "bf16", "float16": "fp16", "hif8": "hifloat8",
    "e8m0": "fp8_e8m0", "mx_fp8": "mxfp8", "mxfp8_e4m3": "mxfp8", "mx_fp4": "mxfp4", "mxfp4_e2m1": "mxfp4",
}
_INT_RANK = {
    "int4": (True, 4), "w4a8": (True, 4), "int8": (True, 8), "w8a8": (True, 8),
    "uint8": (False, 8), "int32": (True, 32), "int64": (True, 64),
}
_INT_BY_SIGNED_WIDTH = {4: "int4", 8: "int8", 32: "int32", 64: "int64"}
_NON_PROMOTING_DTYPES = frozenset({
    "fp4", "fp4_e2m1", "mxfp4", "fp8", "fp8_e4m3", "fp8_e5m2", "fp8_e8m0", "hifloat8", "mxfp8",
})
_FLOAT_BITS = {"fp16": (5, 10), "bf16": (8, 7), "fp32": (8, 23)}
_STANDARD_FLOATS = (("fp16", _FLOAT_BITS["fp16"]), ("bf16", _FLOAT_BITS["bf16"]), ("fp32", _FLOAT_BITS["fp32"]))
_SIGNED_INT_FOR_MIXED_UINT8 = 32


def affine_index(layout: TensorLayout, dtype: str) -> BitAffineIndexMap:
    width = int(BITS_PER_BYTE * dtype_bytes(dtype))
    return BitAffineIndexMap(layout.shape, layout.offset * width,
                             tuple(stride * width for stride in layout.strides), width)


def affine_result(node: LogicalOpNode, realization: AffinePortRealization) -> LogicalOpNode:
    """Publish one zero-kernel affine port transfer on a pure SSA ``LogicalOpNode``."""
    return replace(
        node, semantic_kind="view", logical_attrs=replace(node.logical_attrs, view=EMPTY_SLOT),
        execution=replace(node.execution, lowering=replace(node.execution.lowering, resource_work=EMPTY_SLOT)),
        ports=replace(node.ports, source_layout=EMPTY_SLOT, materialized=Slot.of(False), affine_realizations=(realization,)),
    )


def _canonical_dtype(dtype: str) -> str:
    low = str(dtype).strip().lower()
    return _DTYPE_CANONICAL.get(low, low)


def _promote_dtypes(dtypes: tuple[str, ...]) -> str:
    """Symmetric PyTorch/CANN ``result_type`` promotion across operand dtypes."""
    if not dtypes:
        raise ModelingError("concatenate_flat_requires_values")
    for raw in dtypes:
        dtype_bytes(raw)
    canonical = tuple(_canonical_dtype(raw) for raw in dtypes)
    unique = set(canonical)
    if len(unique) == 1:
        return dtypes[0] if len(set(dtypes)) == 1 else canonical[0]
    if unique & _NON_PROMOTING_DTYPES:
        raise ModelingError(
            "concatenate_flat_unsupported_dtype_promotion:"
            + ",".join(sorted(unique))
        )
    floats = [dt for dt in unique if dt in _FLOAT_BITS]
    if floats:
        if len(floats) == 1:
            return floats[0]
        req_exp = max(_FLOAT_BITS[dt][0] for dt in floats)
        req_man = max(_FLOAT_BITS[dt][1] for dt in floats)
        for candidate, (exp_b, man_b) in _STANDARD_FLOATS:
            if exp_b >= req_exp and man_b >= req_man:
                return candidate
        return "fp32"
    ints = [dt for dt in unique if dt in _INT_RANK]
    if ints:
        if len(ints) == 1:
            return ints[0]
        has_signed = any(_INT_RANK[dt][0] for dt in ints)
        has_unsigned = any(not _INT_RANK[dt][0] for dt in ints)
        max_width = max(_INT_RANK[dt][1] for dt in ints)
        if has_signed and has_unsigned and max_width < _SIGNED_INT_FOR_MIXED_UINT8:
            # PyTorch promotes int8 + uint8 -> int16, which is outside
            # schema/common.py:_DTYPE_BYTES; reject rather than fabricate int32.
            raise ModelingError(
                "concatenate_flat_unsupported_dtype_promotion:"
                + ",".join(sorted(unique))
            )
        return _INT_BY_SIGNED_WIDTH[max_width]
    return "bool"


def _realize_unary_logical(
    node: LogicalOpNode, source: TensorValue, destination: TensorValue | None, *,
    materialize_as_strided: bool, producer_nodes: Sequence[LogicalOpNode],
    write_versions: dict[tuple[str, str], tuple[str, int]],
) -> tuple[LogicalOpNode, tuple[LogicalOpNode, ...]]:
    producer = next((item for item in reversed(producer_nodes) if item.op_id == source.producer), None)
    if producer is None:
        return node, ()
    outputs = produced_values_logical(producer)
    port = next((v for v in outputs if str(v["output"]) == str(source.output)), outputs[0] if source.output == 0 and outputs else None)
    if port is None or "layout" not in port or not source.layout.elements:
        return node, ()
    parent, dense = port["layout"], TensorLayout.contiguous(source.layout.storage_shape)
    if tuple(parent["shape"]) != dense.shape or tuple(parent["strides"]) != dense.strides or parent["offset"] != 0:
        return node, ()
    if not producer.ports.tensor_outputs and producer.ports.output_layout.present:
        ol = producer.ports.output_layout.value
        if (ol.strides and ol.strides != dense.strides) or ol.offset != 0:
            return node, ()
    op_dtype = node_primary_dtype(node).value
    if _canonical_dtype(source.dtype) != _canonical_dtype(port["dtype"]) or (
        _canonical_dtype(source.dtype) != _canonical_dtype(op_dtype) and (destination is not None or not source.layout.is_contiguous)
    ):
        return node, ()
    source_port = str(port["output"])
    node = replace(node, ports=replace(
        node.ports, source_output=Slot.of(PortName(source_port)),
        input_bindings=Slot.of((PortBindingRecord(NodeId(source.producer), PortName(source_port)),)),
    ))
    if destination is not None and not destination.producer and node.ports.published_call_output.present:
        output, = node.ports.tensor_outputs
        return replace(node, ports=replace(node.ports, tensor_outputs=(replace(output, data_version=Slot.of(destination.state_version.value_or(0) + 1)),))), ()
    realization = AffinePortRealization(
        source_port, Slot.of(affine_index(source.layout, source.dtype)),
        required_dtype=_port_dtype(port["dtype"]) if _canonical_dtype(source.dtype) == _canonical_dtype(op_dtype) else _port_dtype(op_dtype),
        intent="dense_copy", materialize_as_strided=materialize_as_strided,
    )
    if destination is None:
        return affine_result(node, realization), ()
    if destination.producer == source.producer:
        return node, ()
    prior = write_versions.get((destination.producer, str(destination.output)))
    previous, version = prior if prior is not None else ("", destination.state_version.value_or(0))
    target_id, target_port = node.op_id + ".destination", PortName("destination")
    target_layout = TensorLayout.contiguous(destination.layout.storage_shape or destination.layout.shape)
    target = TensorGeometry(
        target_port, Slot.of(destination.dtype), Slot.of(target_layout.shape),
        Slot.of(_layout_declaration(target_layout)), data_version=Slot.of(version),
    )
    destination_deps = (destination.producer,) if destination.producer else ()
    destination_ports = OpPortContract(
        source_output=Slot.of(PortName(str(destination.output) if destination.output != 0 else "output")) if destination_deps else EMPTY_SLOT,
        control_edges=Slot.of((ControlEdgeRecord(NodeId(previous)),)) if previous else EMPTY_SLOT,
        tensor_outputs=(target,), materialized=Slot.of(False),
    )
    target_bytes = round(target_layout.elements * dtype_bytes(destination.dtype))
    target_node = replace(
        node, op_id=target_id, semantic_kind="view" if destination_deps else "barrier",
        data_deps=(*destination_deps, previous) if previous else destination_deps,
        control_deps=(previous,) if previous else (),
        logical_outputs=(TensorSpec(target_port.value, target_layout.shape, destination.dtype, target_bytes),),
        ports=destination_ports,
        execution=replace(node.execution, lowering=replace(
            node.execution.lowering, implementation=Slot.of("caller_output_storage"), resource_work=EMPTY_SLOT,
        )),
    )
    if destination.producer:
        write_versions[destination.producer, str(destination.output)] = node.op_id, version + 1
    output, = node.ports.tensor_outputs
    node = replace(
        node, data_deps=(source.producer, target_id), control_deps=(target_id,),
        ports=replace(
            node.ports, control_edges=Slot.of((ControlEdgeRecord(NodeId(target_id)),)),
            tensor_outputs=(replace(output, data_version=Slot.of(version + 1)),),
        ),
    )
    realized = affine_result(node, replace(
        realization, intent="view_write", destination=Slot.of(affine_index(destination.layout, destination.dtype)),
        write_target=Slot.of(AffinePortReference(target_id, target_port.value, Slot.of(version))),
    ))
    return realized, (target_node,)


def _build_materialization_logical(
    *, prefix: str, common: BuilderCoordinates, name: str, values: tuple[TensorValue, ...],
    shape: tuple[int, ...], read: float, write: float, vector: float, dtype: DTypeCode,
    reason: str, target_layout: TensorLayout, destination: TensorValue | None = None,
    materialize_as_strided: bool = False, producer_nodes: Sequence[LogicalOpNode] = (),
    write_versions: dict[tuple[str, str], tuple[str, int]],
) -> tuple[LogicalOpNode, tuple[LogicalOpNode, ...], op_enums.MaterializationReason]:
    target, source = _layout_declaration(target_layout), values[0]
    operands = values if destination is None else (*values, destination)
    deps = tuple({value.producer: None for value in operands if value.producer})
    output = PortName(str(destination.output)) if destination is not None else PortName("0")
    caller_port = output.value.removeprefix("caller:") if output.value.startswith("caller:") else ""
    match reason:
        case ("caller_owned_output" | "concatenate" | "split_qkv_native_output" | "pad" | "alignment"
              | "layout_conversion" | "materialize" | "clone" | "token_slice" | "group_list"
              | "physical_padding" | "fla_BSN_to_BNS"):
            materialization: op_enums.MaterializationReason = reason
        case _:
            materialization = "layout_conversion"
    ports = OpPortContract(
        source_layout=Slot.of(_layout_declaration(source.layout)) if len(values) == 1 else EMPTY_SLOT,
        target_layout=Slot.of(target),
        source_output=Slot.of(PortName(str(source.output))) if len(values) == 1 else EMPTY_SLOT,
        input_bindings=Slot.of(tuple(PortBindingRecord(NodeId(v.producer), PortName(str(v.output))) for v in values if v.producer)),
        source_views=tuple(_tensor_geometry(v) for v in values),
        tensor_outputs=(TensorGeometry(
            output, dtype=Slot.of(dtype), shape=Slot.of(shape), layout=Slot.of(target),
            producer=Slot.of(NodeId(destination.producer)) if destination is not None and destination.producer else EMPTY_SLOT,
        ),),
        materialization_reason=Slot.of(materialization),
        published_call_output=Slot.of(PortName(caller_port)) if caller_port else EMPTY_SLOT,
    )
    quant = OpQuantContract(
        input_format=Slot.of(op_enums.parse_numeric_format(_canonical_dtype(source.dtype))) if len(values) == 1 else EMPTY_SLOT,
        output_format=Slot.of(op_enums.parse_numeric_format(_canonical_dtype(dtype))),
    )
    match common["phase"]:
        case "prefill" | "decode" | "mixed" | "denoise" | "text_encode" | "vae_decode" | "vision_encode" | "draft" | "verify":
            ssa_role: LogicalRole = common["phase"]
        case "draft_prefill":
            ssa_role = "draft"
        case "denoise_step":
            ssa_role = "denoise"
        case "primitive":
            ssa_role = "decode"
        case other:
            raise ModelingError(f"unsupported_ssa_logical_role:{other}")
    rw_terms = ResourceWorkTerms(
        aiv_ops=float(vector), mte2_aiv_bytes=float(read), mte3_bytes=float(write),
        hbm_read_bytes=float(read), hbm_write_bytes=float(write),
    )
    node = LogicalOpNode(
        op_id=f"{prefix}.{name}", semantic_kind="tensor_copy", layer_idx=common["layer"],
        role=ssa_role, logical_inputs=(),
        logical_outputs=(TensorSpec(output.value, shape, dtype, round(target_layout.elements * dtype_bytes(dtype))),),
        data_deps=deps, control_deps=(), quant_role="tensor_copy", ports=ports, quant=quant,
        execution=replace(EMPTY_OP_EXECUTION_CONTRACT, lowering=replace(
            EMPTY_OP_EXECUTION_CONTRACT.lowering, implementation=Slot.of(name), resource_work=Slot.of(rw_terms),
        )),
        stage=common["stage"], requests=common["requests"],
    )
    aux_nodes: tuple[LogicalOpNode, ...] = ()
    if (len(values) == 1 and source.producer
            and (materialize_as_strided or len(source.layout.shape) == len(source.layout.storage_shape))
            and target_layout.shape == source.layout.shape):
        node, aux_nodes = _realize_unary_logical(
            node, source, destination, materialize_as_strided=materialize_as_strided,
            producer_nodes=producer_nodes, write_versions=write_versions,
        )
    return node, aux_nodes, materialization


class LogicalTensorLowering:
    """Pure SSA tensor view and materialization emitter directly onto ``list[LogicalOpNode]``."""

    def __init__(
        self, nodes: list[LogicalOpNode], *, prefix: str, common: BuilderCoordinates,
        activation_dtype: str, contracts: Mapping[str, Mapping[str, str]] | None = None,
    ) -> None:
        self.nodes = nodes
        self.prefix = prefix
        self.common = common
        self.activation_dtype = activation_dtype
        self.contracts = contracts or {}
        self.copies: dict[tuple[TensorValue, DTypeCode], TensorValue] = {}
        self.write_versions: dict[tuple[str, str], tuple[str, int]] = {}

    def result(
        self, producer: str, shape: Iterable[int], dtype: str | DTypeCode | None = None, *, output: str | int = 0,
    ) -> TensorValue:
        return TensorValue(
            producer, _port_dtype(dtype if dtype is not None else self.activation_dtype),
            TensorLayout.contiguous(shape), output,
        )

    def contiguous(
        self, value: TensorValue, name: str, *, reason: str, dtype: str | DTypeCode | None = None,
        materialize_as_strided: bool = False,
    ) -> TensorValue:
        target_dtype = _port_dtype(dtype) if dtype is not None else value.dtype
        if value.layout.is_contiguous and target_dtype == value.dtype:
            return value
        return self.materialize(
            value, name, reason=reason, dtype=target_dtype, materialize_as_strided=materialize_as_strided,
        )

    def materialize(
        self, value: TensorValue, name: str, *, reason: str, dtype: str | DTypeCode | None = None,
        materialize_as_strided: bool = False,
    ) -> TensorValue:
        target_dtype = _port_dtype(dtype) if dtype is not None else value.dtype
        signature = value, target_dtype
        if signature in self.copies:
            return self.copies[signature]
        layout = value.layout
        read = layout.elements * dtype_bytes(value.dtype)
        write = layout.elements * dtype_bytes(target_dtype)
        producer = self._emit_materialization(
            name, (value,), layout.shape, read=read, write=write,
            vector=layout.elements if target_dtype != value.dtype else 0,
            dtype=target_dtype, reason=reason,
            target_layout=TensorLayout.contiguous(layout.shape),
            materialize_as_strided=materialize_as_strided,
        )
        result = self.result(producer, layout.shape, target_dtype)
        self.copies[signature] = result
        return result

    def require(self, value: TensorValue, consumer: str, argument: str, *, name: str) -> TensorValue:
        contract = (
            self.contracts[consumer][argument]
            if consumer in self.contracts and argument in self.contracts[consumer] else "strided"
        )
        if contract == "strided" or contract == "contiguous" and value.layout.is_contiguous:
            return value
        if contract != "contiguous":
            raise ValueError(f"unknown_tensor_layout_contract:{consumer}:{argument}:{contract}")
        return self.materialize(value, name, reason=f"{consumer}.{argument}:contiguous")

    def copy_into(self, value: TensorValue, destination: TensorValue, name: str) -> TensorValue:
        """A caller-owned output is a real write even if the input is contiguous."""
        read = value.layout.elements * dtype_bytes(value.dtype)
        write = value.layout.elements * dtype_bytes(destination.dtype)
        producer = self._emit_materialization(
            name, (value,), value.layout.shape, read=read, write=write,
            vector=value.layout.elements if value.dtype != destination.dtype else 0,
            dtype=destination.dtype, reason="caller_owned_output", target_layout=destination.layout,
            destination=destination,
        )
        result = self.nodes[-1]
        version = result.ports.tensor_outputs[0].data_version
        return replace(destination, producer=producer,
                       state_version=Slot.of(version.value) if version.present and isinstance(version.value, int)
                       else destination.state_version)

    def concatenate_flat(self, values: Iterable[TensorValue], name: str) -> TensorValue:
        """Materialized one-dimensional concatenation; input views retain offsets."""
        items = tuple(values)
        dtype = _port_dtype(_promote_dtypes(tuple(value.dtype for value in items)))
        target_canon = _canonical_dtype(dtype)
        elements = sum(value.layout.elements for value in items)
        read = sum(value.layout.elements * dtype_bytes(value.dtype) for value in items)
        write = elements * dtype_bytes(dtype)
        cast_elems = sum(
            value.layout.elements for value in items
            if _canonical_dtype(value.dtype) != target_canon
        )
        producer = self._emit_materialization(
            name, items, (elements,), read=read, write=write, vector=cast_elems,
            dtype=dtype, reason="concatenate", target_layout=TensorLayout.contiguous((elements,)),
        )
        return self.result(producer, (elements,), dtype)

    def _emit_materialization(
        self, name: str, values: tuple[TensorValue, ...], shape: tuple[int, ...], *,
        read: float, write: float, vector: float, dtype: DTypeCode, reason: str,
        target_layout: TensorLayout, destination: TensorValue | None = None,
        materialize_as_strided: bool = False,
    ) -> str:
        node, aux_nodes, _ = _build_materialization_logical(
            prefix=self.prefix, common=self.common, name=name, values=values, shape=shape,
            read=read, write=write, vector=vector, dtype=dtype, reason=reason,
            target_layout=target_layout, destination=destination,
            materialize_as_strided=materialize_as_strided, producer_nodes=self.nodes,
            write_versions=self.write_versions,
        )
        self.nodes.extend(aux_nodes)
        self.nodes.append(node)
        return node.op_id

    def reshape(self, value: TensorValue, shape: Iterable[int], *, name: str) -> TensorValue:
        view = value.layout.reshape_view(shape)
        if not view.found:
            value = self.materialize(value, name, reason="reshape_crosses_storage_gap")
            view = value.layout.reshape_view(shape)
        return replace(value, layout=view.value)


def _layout_declaration(layout: TensorLayout) -> TensorLayoutDeclaration:
    return TensorLayoutDeclaration(shape=Slot.of(layout.shape), strides=layout.strides, offset=layout.offset, storage_shape=Slot.of(layout.storage_shape))


def _port_dtype(dtype: str | DTypeCode) -> DTypeCode:
    if isinstance(dtype, DTypeCode):
        return dtype
    canonical = _canonical_dtype(dtype)
    return DTypeCode.INT8 if canonical == "w8a8" else (DTypeCode.INT4 if canonical == "w4a8" else parse_dtype_code(canonical))


def _tensor_geometry(value: TensorValue) -> TensorGeometry:
    port = PortName(str(value.output))
    return TensorGeometry(
        port, dtype=Slot.of(value.dtype), shape=Slot.of(value.layout.shape), layout=Slot.of(_layout_declaration(value.layout)),
        producer=Slot.of(NodeId(value.producer)) if value.producer else EMPTY_SLOT, producer_port=Slot.of(port),
    )
