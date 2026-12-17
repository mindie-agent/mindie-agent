# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pointwise vector semantics.

[Role] Bind elementwise, fill, cast, copy and gather operands to SSA terms.
[Invariants] Preserve physical tile ownership, ordered work and byte counts.
[Timeouts & Locks] Bounded arithmetic without I/O or locks.
[Side-Effect Policy] No changes to shared runtime state.
"""

from __future__ import annotations

from dataclasses import replace
from math import ceil, prod
from types import MappingProxyType
from typing import Literal

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    PortName,
)
from mindie_agent.sim.ir.leaf_linkage import (
    TensorPortContract,
)
from mindie_agent.sim.ir.leaf_specs import (
    SpecializedVectorAbi,
    VectorNormKernelSpec,
    vector_cast,
)
from mindie_agent.sim.ir.op_enums import ActivationOp, LeafVariant, NativeImplementation
from mindie_agent.sim.ir.op_semantics import (
    NormPointwiseSemantics,
    VectorOperation,
    VectorPrimitive,
    VectorSemantics,
    VectorTermBinding,
)
from mindie_agent.sim.ir.physical_plan import KernelVariant, PhysicalKernelOp
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format

from .mx_tail import (
    _FP32_BYTES,
)
from .tiles import (
    _bytes_per_element,
)

_NORM = frozenset({"rmsnorm", "add_rmsnorm", "add_rmsnorm_quant", SpecializedVectorAbi.UNIT_OFFSET_RMS, "layernorm"})


_QUANT = frozenset({"quantize", "add_rmsnorm_quant", "swiglu_quant"})
_GATED = frozenset({"swiglu", "swiglu_quant", "silu_mul"})


_INDEX_PORT_NAMES = frozenset({
    "indices", "token_ids", "ids", "index", "slot_mapping", "offsets", "idx", "axis",
})
_INTEGER_DTYPES = frozenset({"int32", "int64", "uint32", "uint64"})
_SMALL_BINARY_SSA_OPS: MappingProxyType[str, tuple[VectorPrimitive, VectorOperation]] = MappingProxyType({
    cann_symbols.Add: ("binary", "add"),
    cann_symbols.Mul: ("binary", "mul"),
    cann_symbols.Div: ("binary", "div"),
    cann_symbols.NeTensor: ("compare", "ne"),
})
_SMALL_SCALAR_SSA_OPS: MappingProxyType[str, tuple[VectorPrimitive, VectorOperation]] = MappingProxyType({
    cann_symbols.Adds: ("binary", "add"),
    cann_symbols.Muls: ("binary", "mul"),
    cann_symbols.Divs: ("binary", "div"),
    cann_symbols.GtScalar: ("compare", "gt"),
})
_SMALL_UNARY_SSA_OPS: MappingProxyType[str, tuple[VectorPrimitive, VectorOperation]] = MappingProxyType({
    cann_symbols.Sigmoid: ("unary", "sigmoid"),
    cann_symbols.Tanh: ("unary", "tanh"),
})
_SMALL_FILL_OPS = frozenset({cann_symbols.InplaceZero, cann_symbols.InplaceFillScalar, "tensor_fill"})
_INDEXED_GATHER_OPS = frozenset({
    cann_symbols.IndexSelect, cann_symbols.Gather, cann_symbols.GatherV2, cann_symbols.Index, "embedding",
})


_SSA_EXCLUDED_VARIANTS = _NORM | _QUANT | _GATED | frozenset({
    "topk_sort", "reduce_sum", "attention_metadata", "qk_rmsnorm_rotary", "gdn_gating",
})


def _synthetic_port(name: str, shape: tuple[int, ...], dtype: DTypeCode) -> TensorPortContract:
    size = ceil(prod(shape) * _bytes_per_element(dtype))
    return TensorPortContract(name, "ND", dtype, shape, shape, size, size)


def _gather_ssa_inputs(
    spec: VectorNormKernelSpec, op: PhysicalKernelOp, out_port: TensorPortContract,
) -> tuple[TensorPortContract, tuple[TensorPortContract, ...]]:
    """Separate gathered payload slice bytes from index tensor ports without reading the full table."""
    src_port: TensorPortContract | None = None
    idx_ports: list[TensorPortContract] = []
    for port in op.input_ports:
        is_index = port.port_name in _INDEX_PORT_NAMES or (
            canonical_format(port.dtype) in _INTEGER_DTYPES and canonical_format(out_port.dtype) not in _INTEGER_DTYPES
        )
        if is_index:
            idx_ports.append(port)
        elif src_port is None:
            src_port = port
        else:
            idx_ports.append(port)
    gathered_bytes = ceil(prod(out_port.logical_shape) * _bytes_per_element(out_port.dtype))
    if src_port is not None:
        gathered_port = replace(
            src_port, dtype=out_port.dtype,
            logical_shape=out_port.logical_shape, physical_shape=out_port.logical_shape,
            payload_bytes=gathered_bytes, physical_bytes=gathered_bytes,
        )
    else:
        gathered_port = _synthetic_port("src", out_port.logical_shape, out_port.dtype)
    if not idx_ports:
        idx_count = (
            prod(out_port.logical_shape) if spec.variant == KernelVariant.GATHER_D.value
            else (spec.rows if spec.rows > 0 else out_port.logical_shape[0])
        )
        idx_dtype = DTypeCode.INT32 if spec.gather_index_dtype_bytes == _FP32_BYTES else DTypeCode.INT64
        idx_ports.append(_synthetic_port("indices", (max(1, idx_count),), idx_dtype))
    return gathered_port, tuple(idx_ports)


def _execution_port(op: PhysicalKernelOp, spec: VectorNormKernelSpec, port: TensorPortContract) -> TensorPortContract:
    # The pointwise kernel traverses the graph's complete launch domain.
    # Keep the unpadded SSA shape and storage on the enclosing physical op.
    cap = op.logical_attrs.abi
    if (spec.variant in {KernelVariant.POINTWISE_ACTIVATION.value, LeafVariant.POINTWISE_ALU.value} and cap.present
            and cap.value.graph_captured.value_or(False) and port.logical_shape
            and port.logical_shape[0] == cap.value.graph_active_query_rows.value_or(0) < spec.rows
            and cap.value.graph_physical_query_rows.value_or(0) == spec.rows
            and port.physical_shape == (spec.rows, *port.logical_shape[1:])):
        return replace(port, logical_shape=port.physical_shape, payload_bytes=port.physical_bytes)
    return port


def _small_op_ssa(spec: VectorNormKernelSpec, op: PhysicalKernelOp) -> VectorSemantics | None:
    """Synthesize explicit VectorSemantics SSA for small aclnn pointwise, fill, cast, copy, and gather ops."""
    if (spec.kv_pointwise_kind.present or spec.pad_geometry.present or spec.dcp_lse_merge.present
            or spec.compression_pool.present or spec.candidate_merge.present or spec.gelu.present
            or spec.kda_gate_width or spec.deepselect_topk.present or spec.rotary.present
            or spec.variant in _SSA_EXCLUDED_VARIANTS or len(op.output_ports) > 1):
        return None
    abi = op.abi_binding
    symbol = abi.aclnn_symbol
    impl = abi.implementation_id
    if symbol == NativeImplementation.PRECOMPUTE_ROPE_COS_SIN_KERNEL.value:
        return None
    if op.output_ports:
        out_port = _execution_port(op, spec, op.output_ports[0])
        shape = out_port.logical_shape
    elif spec.rows > 0 and spec.width > 0:
        shape = (spec.rows, spec.width)
        out_port = _synthetic_port("output", shape, spec.output_dtype)
    else:
        return None
    if not shape or 0 in shape:
        return None

    key = symbol if (
        symbol in _SMALL_BINARY_SSA_OPS or symbol in _SMALL_SCALAR_SSA_OPS or symbol in _SMALL_UNARY_SSA_OPS
        or symbol in _SMALL_FILL_OPS or symbol in _INDEXED_GATHER_OPS
        or symbol in {cann_symbols.Silu, cann_symbols.Clamp, cann_symbols.Cast, cann_symbols.InplaceCopy,
                      cann_symbols.InplaceMaskedFillScalar, cann_symbols.SWhere, cann_symbols.Slice,
                      cann_symbols.ViewCopy, NativeImplementation.FLASH_ATTENTION_GATE.value}
    ) else impl
    return _pointwise_terms(spec, op, out_port, key)


def _pointwise_terms(
    spec: VectorNormKernelSpec, op: PhysicalKernelOp, out_port: TensorPortContract, key: str,
) -> VectorSemantics | None:
    shape, symbol = out_port.logical_shape, op.abi_binding.aclnn_symbol
    target_elements = prod(shape)

    def input_port(index: int, default_dtype: DTypeCode = spec.input_dtype) -> TensorPortContract:
        if index < len(op.input_ports):
            port = _execution_port(op, spec, op.input_ports[index])
            if port.logical_shape and prod(port.logical_shape) > target_elements:
                slice_bytes = ceil(target_elements * _bytes_per_element(port.dtype))
                return replace(
                    port, logical_shape=shape, physical_shape=shape,
                    payload_bytes=slice_bytes, physical_bytes=slice_bytes,
                )
            return port
        return _synthetic_port(f"x{index}", shape, default_dtype)
    if symbol == NativeImplementation.MULS_ADD_KERNEL.value:
        first, second = input_port(0), input_port(1)
        muls_add_terms = (
            VectorTermBinding("scaled", "binary", "mul", ("in_0", 1), shape, first.dtype),
            VectorTermBinding("y", "binary", "add", ("scaled", "in_1"), shape, first.dtype,
                              result_dtype=Slot.of(out_port.dtype)),
        )
        return VectorSemantics(((PortName("in_0"), first), (PortName("in_1"), second)), muls_add_terms, ((PortName("y"), out_port),))
    if key in _SMALL_BINARY_SSA_OPS:
        kind, operation = _SMALL_BINARY_SSA_OPS[key]
        first, second = input_port(0), input_port(1)
        term = VectorTermBinding("y", kind, operation, ("in_0", "in_1"), shape, first.dtype,
                                 result_dtype=Slot.of(out_port.dtype))
        return VectorSemantics(((PortName("in_0"), first), (PortName("in_1"), second)), (term,), ((PortName("y"), out_port),))
    if key in _SMALL_SCALAR_SSA_OPS:
        kind, operation = _SMALL_SCALAR_SSA_OPS[key]
        first = input_port(0)
        term = VectorTermBinding("y", kind, operation, ("in_0", 1), shape, first.dtype,
                                 result_dtype=Slot.of(out_port.dtype))
        return VectorSemantics(((PortName("in_0"), first),), (term,), ((PortName("y"), out_port),))
    if (key == cann_symbols.Sigmoid
            and op.semantics.present and isinstance(sem := op.semantics.value, NormPointwiseSemantics)
            and sem.activation.kind == ActivationOp.CLIPPED_SWIGLU.value):
        first = input_port(0)
        alpha = sem.activation.alpha
        gate_terms: tuple[VectorTermBinding, ...] = (
            (
                VectorTermBinding("scaled", "binary", "mul", ("in_0", alpha), shape, first.dtype),
                VectorTermBinding("s", "unary", "sigmoid", ("scaled",), shape, first.dtype),
                VectorTermBinding("y", "binary", "mul", ("in_0", "s"), shape, first.dtype,
                                  result_dtype=Slot.of(out_port.dtype)),
            )
            if alpha != 1.0
            else (
                VectorTermBinding("s", "unary", "sigmoid", ("in_0",), shape, first.dtype),
                VectorTermBinding("y", "binary", "mul", ("in_0", "s"), shape, first.dtype,
                                  result_dtype=Slot.of(out_port.dtype)),
            )
        )
        return VectorSemantics(((PortName("in_0"), first),), gate_terms, ((PortName("y"), out_port),))
    if key in _SMALL_UNARY_SSA_OPS:
        kind, operation = _SMALL_UNARY_SSA_OPS[key]
        first = input_port(0)
        term = VectorTermBinding("y", kind, operation, ("in_0",), shape, first.dtype,
                                 result_dtype=Slot.of(out_port.dtype))
        return VectorSemantics(((PortName("in_0"), first),), (term,), ((PortName("y"), out_port),))
    if key == cann_symbols.Silu:
        first = input_port(0)
        terms = (
            VectorTermBinding("s", "unary", "sigmoid", ("in_0",), shape, first.dtype),
            VectorTermBinding("y", "binary", "mul", ("in_0", "s"), shape, first.dtype,
                              result_dtype=Slot.of(out_port.dtype)),
        )
        return VectorSemantics(((PortName("in_0"), first),), terms, ((PortName("y"), out_port),))
    if key == cann_symbols.Clamp:
        first = input_port(0)
        terms = (
            VectorTermBinding("lo", "binary", "max", ("in_0", 0), shape, first.dtype),
            VectorTermBinding("y", "binary", "min", ("lo", 1), shape, first.dtype,
                              result_dtype=Slot.of(out_port.dtype)),
        )
        return VectorSemantics(((PortName("in_0"), first),), terms, ((PortName("y"), out_port),))
    if key == NativeImplementation.FLASH_ATTENTION_GATE.value:
        attn, gate = input_port(0), input_port(1)
        gate_shape = gate.logical_shape if gate.logical_shape and 0 not in gate.logical_shape else shape
        terms = (
            VectorTermBinding("g", "unary", "sigmoid", ("in_1",), gate_shape, gate.dtype),
            VectorTermBinding("y", "binary", "mul", ("in_0", "g"), shape, attn.dtype,
                              result_dtype=Slot.of(out_port.dtype)),
        )
        return VectorSemantics(((PortName("in_0"), attn), (PortName("in_1"), gate)), terms, ((PortName("y"), out_port),))
    if key == cann_symbols.SWhere:
        cond, first, second = input_port(0, DTypeCode.BOOL), input_port(1), input_port(2)
        term = VectorTermBinding("y", "select", "where", ("in_0", "in_1", "in_2"), shape, first.dtype,
                                 result_dtype=Slot.of(out_port.dtype))
        return VectorSemantics(
            ((PortName("in_0"), cond), (PortName("in_1"), first), (PortName("in_2"), second)),
            (term,), ((PortName("y"), out_port),),
        )
    if key in _SMALL_FILL_OPS:
        term = VectorTermBinding("y", "fill", "constant", (0,), shape, out_port.dtype)
        return VectorSemantics((), (term,), ((PortName("y"), out_port),))
    if key == cann_symbols.InplaceMaskedFillScalar:
        if len(op.input_ports) >= 2:
            first, mask = input_port(0), input_port(1, DTypeCode.BOOL)
            term = VectorTermBinding("y", "select", "where", ("in_1", "in_0", 0), shape, first.dtype,
                                     result_dtype=Slot.of(out_port.dtype))
            return VectorSemantics(((PortName("in_0"), first), (PortName("in_1"), mask)),
                                   (term,), ((PortName("y"), out_port),))
        mask = input_port(0, DTypeCode.BOOL)
        term = VectorTermBinding("y", "fill", "constant", (0,), shape, out_port.dtype)
        return VectorSemantics(((PortName("in_0"), mask),), (term,), ((PortName("y"), out_port),))
    if key == cann_symbols.Cast or spec.variant == KernelVariant.CAST.value:
        first = input_port(0)
        term = vector_cast("y", "in_0", shape, first.dtype, out_port.dtype)
        return VectorSemantics(((PortName("in_0"), first),), (term,), ((PortName("y"), out_port),))
    if key in {cann_symbols.InplaceCopy, cann_symbols.Slice, cann_symbols.ViewCopy}:
        copy_src: TensorPortContract | None = None
        if key == cann_symbols.InplaceCopy and len(op.input_ports) == 2:
            copy_src = input_port(1)
        elif len(op.input_ports) <= 1:
            copy_src = input_port(0)
        if copy_src is not None:
            required_bytes = ceil(target_elements * _bytes_per_element(copy_src.dtype))
            if (copy_src.dtype == out_port.dtype and copy_src.physical_bytes >= required_bytes
                    and out_port.physical_bytes >= required_bytes):
                move_op: Literal["copy", "slice"] = "slice" if key == cann_symbols.Slice else "copy"
                term = VectorTermBinding("y", "indexed_move", move_op, ("in_0",), shape, copy_src.dtype,
                                         result_shape=Slot.of(shape), result_dtype=Slot.of(out_port.dtype))
                return VectorSemantics(((PortName("in_0"), copy_src),), (term,), ((PortName("y"), out_port),))
    if key in _INDEXED_GATHER_OPS or spec.variant in {KernelVariant.GATHER_D.value, KernelVariant.INDEXED_GATHER.value}:
        gathered, indices = _gather_ssa_inputs(spec, op, out_port)
        inputs = ((PortName("in_0"), gathered), *(
            (PortName(f"idx_{i}"), port) for i, port in enumerate(indices)
        ))
        if indices:
            idx_shape = indices[0].logical_shape if indices[0].logical_shape and 0 not in indices[0].logical_shape else (spec.rows,)
            terms = (
                VectorTermBinding("addr", "binary", "mul", ("idx_0", 1), idx_shape, indices[0].dtype),
                VectorTermBinding("y", "indexed_move", "gather", ("in_0", "addr"), shape, gathered.dtype,
                                  result_dtype=Slot.of(out_port.dtype)),
            )
            return VectorSemantics(inputs, terms, ((PortName("y"), out_port),))
        if gathered.dtype == out_port.dtype:
            term = VectorTermBinding("y", "indexed_move", "copy", ("in_0",), shape, gathered.dtype,
                                     result_shape=Slot.of(shape), result_dtype=Slot.of(out_port.dtype))
            return VectorSemantics(inputs, (term,), ((PortName("y"), out_port),))
    return None
