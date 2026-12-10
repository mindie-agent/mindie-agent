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

from collections.abc import Iterable, Mapping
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
from mindie_agent.sim.ir.op_contracts import (
    ControlEdgeRecord,
    OpPortContract,
    OpQuantContract,
    PortBindingRecord,
)
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry, TensorLayoutDeclaration
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.values.typed import produced_values
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue

if TYPE_CHECKING:
    from .lowering import Builder


_DTYPE_CANONICAL = {
    "float32": "fp32",
    "bfloat16": "bf16",
    "float16": "fp16",
    "hif8": "hifloat8",
    "e8m0": "fp8_e8m0",
    "mx_fp8": "mxfp8",
    "mxfp8_e4m3": "mxfp8",
    "mx_fp4": "mxfp4",
    "mxfp4_e2m1": "mxfp4",
}
_INT_RANK = {
    "int4": (True, 4),
    "w4a8": (True, 4),
    "int8": (True, 8),
    "w8a8": (True, 8),
    "uint8": (False, 8),
    "int32": (True, 32),
    "int64": (True, 64),
}
_INT_BY_SIGNED_WIDTH = {4: "int4", 8: "int8", 32: "int32", 64: "int64"}
_NON_PROMOTING_DTYPES = frozenset({
    "fp4", "fp4_e2m1", "mxfp4",
    "fp8", "fp8_e4m3", "fp8_e5m2", "fp8_e8m0", "hifloat8", "mxfp8",
})
_FLOAT_BITS = {
    "fp16": (5, 10),
    "bf16": (8, 7),
    "fp32": (8, 23),
}
_STANDARD_FLOATS = (
    ("fp16", _FLOAT_BITS["fp16"]),
    ("bf16", _FLOAT_BITS["bf16"]),
    ("fp32", _FLOAT_BITS["fp32"]),
)
_SIGNED_INT_FOR_MIXED_UINT8 = 32


def affine_index(layout: TensorLayout, dtype: str) -> BitAffineIndexMap:
    width = int(BITS_PER_BYTE * dtype_bytes(dtype))
    return BitAffineIndexMap(layout.shape, layout.offset * width,
                             tuple(stride * width for stride in layout.strides), width)


def affine_result(op: OpSpec, realization: AffinePortRealization) -> OpSpec:
    """Publish the result of the port transfer as a zero-kernel value."""
    return replace(
        op, family="view", layout="ND", vector_ops=0, hbm_bytes=0, mte2_bytes=0, mte3_bytes=0,
        ports=replace(op.ports, source_layout=EMPTY_SLOT, materialized=Slot.of(False),
                      affine_realizations=(realization,)),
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


class TensorLowering:
    def __init__(self, builder: Builder, contracts: Mapping[str, Mapping[str, str]] | None = None) -> None:
        self.builder = builder
        self.contracts = contracts or {}
        self.copies: dict[tuple[TensorValue, DTypeCode], TensorValue] = {}
        self.write_versions: dict[tuple[str, str], tuple[str, int]] = {}

    def result(
        self, producer: str, shape: Iterable[int], dtype: str | DTypeCode | None = None, *, output: str | int = 0,
    ) -> TensorValue:
        return TensorValue(
            producer, _port_dtype(dtype if dtype is not None else self.builder.model.activation_dtype),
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
        contract = self.contracts.get(consumer, {}).get(argument, "strided")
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
        result = self.builder.ops[-1]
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
        target = _layout_declaration(target_layout)
        operands = values if destination is None else (*values, destination)
        deps = tuple({value.producer: None for value in operands if value.producer})
        source = values[0]
        output = PortName(str(destination.output)) if destination is not None else PortName("0")
        caller_port = output.value.removeprefix("caller:") if output.value.startswith("caller:") else ""
        match reason:
            case ("caller_owned_output" | "concatenate" | "split_qkv_native_output" | "pad"
                  | "alignment" | "layout_conversion" | "materialize" | "clone" | "token_slice"
                  | "group_list" | "physical_padding" | "fla_BSN_to_BNS"):
                materialization: op_enums.MaterializationReason = reason
            case _:
                materialization = "layout_conversion"
        ports = OpPortContract(
            source_layout=Slot.of(_layout_declaration(source.layout)) if len(values) == 1 else EMPTY_SLOT,
            target_layout=Slot.of(target),
            source_output=Slot.of(PortName(str(source.output))) if len(values) == 1 else EMPTY_SLOT,
            input_bindings=Slot.of(tuple(
                PortBindingRecord(NodeId(value.producer), PortName(str(value.output)))
                for value in values if value.producer
            )),
            source_views=tuple(_tensor_geometry(value) for value in values),
            tensor_outputs=(TensorGeometry(
                output, dtype=Slot.of(dtype), shape=Slot.of(shape), layout=Slot.of(target),
                producer=Slot.of(NodeId(destination.producer)) if destination is not None and destination.producer else EMPTY_SLOT,
            ),),
            materialization_reason=Slot.of(materialization),
            published_call_output=Slot.of(PortName(caller_port)) if caller_port else EMPTY_SLOT,
        )
        op = OpSpec(
            precision_abi=EMPTY_SLOT,
            op_id=self.builder.prefix + "." + name, deps=deps, recipe=name, family="tensor_copy",
            semantic_shape=shape, local_shape=shape, padded_shape=shape, launch_shape=shape,
            vector_ops=vector, hbm_bytes=read + write, mte2_bytes=read, mte3_bytes=write,
            dtype=dtype.value, ports=ports, quant=OpQuantContract(
                input_format=Slot.of(op_enums.parse_numeric_format(_canonical_dtype(source.dtype)))
                if len(values) == 1 else EMPTY_SLOT,
                output_format=Slot.of(op_enums.parse_numeric_format(_canonical_dtype(dtype))),
            ),
            notes=(reason,) if reason != materialization else (),
            **self.builder.common,
        )
        if (len(values) == 1 and source.producer
                and (materialize_as_strided or len(source.layout.shape) == len(source.layout.storage_shape))
                and target_layout.shape == source.layout.shape):
            op = self._realize_unary(op, source, destination, materialize_as_strided=materialize_as_strided)
        return self.builder.add(op)

    def _realize_unary(
        self, op: OpSpec, source: TensorValue, destination: TensorValue | None, *, materialize_as_strided: bool,
    ) -> OpSpec:
        producer = next((item for item in reversed(self.builder.ops) if item.op_id == source.producer), None)
        if producer is None:
            return op
        outputs = produced_values(producer)
        port = next((value for value in outputs if str(value["output"]) == str(source.output)),
                    outputs[0] if source.output == 0 and outputs else None)
        if port is None or "layout" not in port or not source.layout.elements:
            return op
        parent = port["layout"]
        dense = TensorLayout.contiguous(source.layout.storage_shape)
        if (tuple(parent["shape"]) != dense.shape or tuple(parent["strides"]) != dense.strides
                or parent["offset"] != 0):
            return op
        if _canonical_dtype(source.dtype) != _canonical_dtype(port["dtype"]):
            return op
        if _canonical_dtype(source.dtype) != _canonical_dtype(op.dtype) and (
            destination is not None or not source.layout.is_contiguous
        ):
            return op
        source_port = str(port["output"])
        op = op.with_ports(replace(
            op.ports, source_output=Slot.of(PortName(source_port)),
            input_bindings=Slot.of((PortBindingRecord(NodeId(source.producer), PortName(source_port)),)),
        ))
        if destination is not None and not destination.producer and op.ports.published_call_output.present:
            output, = op.ports.tensor_outputs
            version = destination.state_version.value_or(0) + 1
            return op.with_ports(replace(
                op.ports, tensor_outputs=(replace(output, data_version=Slot.of(version)),),
            ))
        realization = AffinePortRealization(
            source_port, Slot.of(affine_index(source.layout, source.dtype)),
            required_dtype=_port_dtype(port["dtype"]) if _canonical_dtype(source.dtype) == _canonical_dtype(op.dtype) else _port_dtype(op.dtype),
            intent="dense_copy",
            materialize_as_strided=materialize_as_strided,
        )
        if destination is None:
            return affine_result(op, realization)
        if destination.producer == source.producer:
            return op
        prior = self.write_versions.get((destination.producer, str(destination.output)))
        previous, version = prior if prior is not None else ("", destination.state_version.value_or(0))
        target_id = op.op_id + ".destination"
        target_port = PortName("destination")
        target_layout = TensorLayout.contiguous(destination.layout.storage_shape or destination.layout.shape)
        target = TensorGeometry(
            target_port, Slot.of(destination.dtype),
            Slot.of(target_layout.shape), Slot.of(_layout_declaration(target_layout)), data_version=Slot.of(version),
        )
        destination_deps = (destination.producer,) if destination.producer else ()
        destination_ports = OpPortContract(
            source_output=Slot.of(PortName(str(destination.output) if destination.output != 0 else "output"))
            if destination_deps else EMPTY_SLOT,
            control_edges=Slot.of((ControlEdgeRecord(NodeId(previous)),)) if previous else EMPTY_SLOT,
            tensor_outputs=(target,), materialized=Slot.of(False),
        )
        self.builder.add(replace(
            op, op_id=target_id, family="view" if destination_deps else "barrier", recipe="caller_output_storage",
            deps=(*destination_deps, previous) if previous else destination_deps,
            local_shape=target_layout.shape, ports=destination_ports,
            hbm_bytes=0, mte2_bytes=0, mte3_bytes=0, vector_ops=0,
        ))
        if destination.producer:
            self.write_versions[destination.producer, str(destination.output)] = op.op_id, version + 1
        output, = op.ports.tensor_outputs
        op = replace(op, deps=(source.producer, target_id), ports=replace(
            op.ports, control_edges=Slot.of((ControlEdgeRecord(NodeId(target_id)),)),
            tensor_outputs=(replace(output, data_version=Slot.of(version + 1)),),
        ))
        return affine_result(op, replace(
            realization, intent="view_write", destination=Slot.of(affine_index(destination.layout, destination.dtype)),
            write_target=Slot.of(AffinePortReference(target_id, target_port.value, Slot.of(version))),
        ))

    def reshape(self, value: TensorValue, shape: Iterable[int], *, name: str) -> TensorValue:
        view = value.layout.reshape_view(shape)
        if not view.found:
            value = self.materialize(value, name, reason="reshape_crosses_storage_gap")
            view = value.layout.reshape_view(shape)
        return replace(value, layout=view.value)


def _layout_declaration(layout: TensorLayout) -> TensorLayoutDeclaration:
    return TensorLayoutDeclaration(
        shape=Slot.of(layout.shape), strides=layout.strides, offset=layout.offset,
        storage_shape=Slot.of(layout.storage_shape),
    )


def _port_dtype(dtype: str | DTypeCode) -> DTypeCode:
    if isinstance(dtype, DTypeCode):
        return dtype
    canonical = _canonical_dtype(dtype)
    match canonical:
        case "w8a8":
            return DTypeCode.INT8
        case "w4a8":
            return DTypeCode.INT4
        case _:
            return parse_dtype_code(canonical)


def _tensor_geometry(value: TensorValue) -> TensorGeometry:
    port = PortName(str(value.output))
    return TensorGeometry(
        port, dtype=Slot.of(value.dtype),
        shape=Slot.of(value.layout.shape), layout=Slot.of(_layout_declaration(value.layout)),
        producer=Slot.of(NodeId(value.producer)) if value.producer else EMPTY_SLOT,
        producer_port=Slot.of(port),
    )
