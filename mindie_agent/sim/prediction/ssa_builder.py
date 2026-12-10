# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Minimal SSA LogicalGraphBuilder and pure shape/scale transfer rules.

[Role] Construct LogicalOpNode SSA graphs directly from typed TensorValue
  handles across the six core planning-compiler primitives, automatically
  attaching AffinePortRealization on view-to-dense consumer boundaries and
  providing a lossless OpSpec bridge for incremental frontend migration.
[Invariants] Every primitive derives output geometry exclusively via pure
  ``infer_outputs``. Zero-copy views (narrow/permute/reshape) emit zero
  kernels and hand off non-dense consumer edges to ``legalize_affine_edge``.
[Timeouts & Locks] Pure O(ops) metadata construction; no I/O or locks.
[Side-Effect Policy] Mutates only builder-owned node lists; all emitted IR
  records and TensorValue handles are frozen.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, NamedTuple, TypeAlias

from mindie_agent.contracts.ir.types import MeshAxisName
from mindie_agent.sim.ir import (
    op_contracts,
    op_domain_contracts,
    op_enums,
    op_execution_contracts,
    op_extended_contracts,
    op_semantics,
)
from mindie_agent.sim.ir.affine_legalize import BITS_PER_BYTE, AffinePortRealization
from mindie_agent.sim.ir.bindings import (
    BitAffineIndexMap,
    DTypeCode,
    ModelingError,
    NodeId,
    PortName,
)
from mindie_agent.sim.ir.cache_abi import dtype_bytes
from mindie_agent.sim.ir.domain_types import AxisName, OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, TensorSpec
from mindie_agent.sim.ir.op_semantics import (
    OpAlgebraicSemantics,
    VectorSemantics,
    VectorTermBinding,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue

_DEFAULT_MX_GROUP_SIZE = 32
_DEFAULT_MX_SCALE_PACK = 2
_DYNAMIC_QUANT_OPS_PER_ELEMENT = 4
_NORM_OPS_PER_ELEMENT = 5
_RESIDUAL_NORM_OPS_PER_ELEMENT = 6
_VALID_ELEMENT_BIT_WIDTHS = frozenset({1, 2, 4, 8, 16, 32, 64})
_DEFAULT_OUTPUT_PORT, _PAYLOAD_PORT, _SCALES_PORT = PortName("output"), PortName("payload"), PortName("activation_scales")
_RESIDUAL_PORT, _VIEW_PORT, _ELEMENTWISE_FAMILY = PortName("residual"), PortName("src"), OpFamilyId("elementwise")
_FP32_VARIANCE_TREE = op_semantics.ReductionTreeSpec(
    (-1,), op_semantics.ReductionOrderKind.PAIRWISE_TREE, 1, DTypeCode.FP32,
    op_semantics.RoundingMode.RNE, op_semantics.SaturationMode.IEEE_OVERFLOW,
)

SsaCollectiveKind: TypeAlias = Literal["allgather", "reduce_scatter", "allreduce"]
SsaNormKind: TypeAlias = Literal["rmsnorm", "add_rmsnorm", "add_rmsnorm_bias", "layernorm", "gated_rmsnorm"]


class QuantPair(NamedTuple):
    payload: TensorValue
    scale: TensorValue


class NormResult(NamedTuple):
    normed: TensorValue
    residual: Slot[TensorValue] = EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class MatmulParams:
    weight_shape: tuple[int, int]
    transpose_b: bool = True
    output_dtype: Slot[DTypeCode] = EMPTY_SLOT
    weight_dtype: Slot[DTypeCode] = EMPTY_SLOT
    compute_dtype: Slot[DTypeCode] = EMPTY_SLOT
    accum_dtype: DTypeCode = DTypeCode.FP32
    has_bias: bool = False


@dataclass(frozen=True, slots=True)
class CollectiveParams:
    kind: SsaCollectiveKind
    axis: MeshAxisName
    group_size: int
    dim: int = 0
    ordered_group_ranks: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class DynamicQuantParams:
    payload_dtype: DTypeCode
    scale_dtype: DTypeCode
    group: int = 0
    pack: int = 1
    mx_block: bool = False


@dataclass(frozen=True, slots=True)
class NormParams:
    kind: SsaNormKind
    has_residual: bool = False
    eps: Slot[float] = EMPTY_SLOT
    gamma_offset: float = 0.0
    has_weight: bool = True
    has_norm_bias: bool = False
    output_dtype: Slot[DTypeCode] = EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class NarrowParams:
    axis: int
    start: int
    length: int


@dataclass(frozen=True, slots=True)
class PermuteParams:
    axes: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ReshapeParams:
    shape: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class VectorSsaParams:
    terms: tuple[VectorTermBinding, ...]
    input_ports: tuple[PortName, ...]
    output_bindings: tuple[tuple[PortName, PortName], ...] = ()
    independent_rows: int = 0
    situ: Slot[op_semantics.ActivationScalarSpec] = EMPTY_SLOT
    native_call: Slot[op_domain_contracts.NativeCallDeclaration] = EMPTY_SLOT
    compute_dtype: Slot[DTypeCode] = EMPTY_SLOT


SsaPrimitiveParams: TypeAlias = (
    MatmulParams | CollectiveParams | DynamicQuantParams | NormParams
    | NarrowParams | PermuteParams | ReshapeParams | VectorSsaParams
)


@dataclass(frozen=True, slots=True)
class InferredTensor:
    port: PortName
    dtype: DTypeCode
    layout: TensorLayout
    is_view: bool = False
    requires_materialization: bool = False

    @property
    def shape(self) -> tuple[int, ...]:
        return self.layout.shape

    @property
    def logical_bytes(self) -> int:
        return _logical_bytes(self.layout.shape, self.dtype)


def _logical_bytes(shape: tuple[int, ...], dtype: DTypeCode) -> int:
    return math.ceil(math.prod(shape) * dtype_bytes(dtype))


def _elem_bits(dtype: DTypeCode) -> int:
    raw = BITS_PER_BYTE * dtype_bytes(dtype)
    rounded = int(round(raw))
    if not math.isclose(raw, float(rounded)) or rounded not in _VALID_ELEMENT_BIT_WIDTHS:
        raise ModelingError(f"unsupported_affine_element_dtype:{dtype.value}")
    return rounded


def scale_tensor_shape(leading_shape: tuple[int, ...], width: int, *, group: int, pack: int = 1) -> tuple[tuple[int, ...], int]:
    """Unified 1D/2D/3D scale tensor geometry and per-row scale count."""
    if width < 0 or group < 0 or pack < 1:
        raise ModelingError(f"invalid_scale_tensor_geometry:width={width}:group={group}:pack={pack}")
    groups = max(1, math.ceil(width / max(1, width if group == 0 else group)))
    if pack > 1:
        packed_pairs = math.ceil(groups / pack)
        return (*leading_shape, packed_pairs, pack), packed_pairs * pack
    return ((*leading_shape, groups), groups) if groups > 1 else (leading_shape, 1)


def bit_affine_index_map(layout: TensorLayout, dtype: DTypeCode) -> BitAffineIndexMap:
    """Project a non-empty strided TensorLayout into bit-addressed affine coordinates."""
    bits = _elem_bits(dtype)
    return BitAffineIndexMap(layout.shape, layout.offset * bits, tuple(s * bits for s in layout.strides), bits)


def _is_affine_view(value: TensorValue) -> bool:
    layout = value.layout
    return bool(value.alias_of) or layout.offset != 0 or not layout.is_contiguous or (bool(layout.storage_shape) and layout.shape != layout.storage_shape)


def build_affine_realization(
    value: TensorValue, port_name: PortName, *, required_dtype: Slot[DTypeCode] = EMPTY_SLOT,
    accepts_strided: bool = False, required_align_bits: int = BITS_PER_BYTE,
    shared_temporary: str = "", operand_port: str | None = None,
) -> AffinePortRealization:
    """Attach an ``AffinePortRealization`` handing a view operand off to ``legalize_affine_edge``."""
    src_dtype = value.dtype
    source_map = Slot.of(bit_affine_index_map(value.layout, src_dtype)) if value.layout.elements > 0 else EMPTY_SLOT
    raw_operand = str(value.output) if operand_port is None else operand_port
    return AffinePortRealization(
        port_name=port_name.value, source=source_map, required_dtype=required_dtype.value_or(src_dtype),
        required_align_bits=required_align_bits, accepts_strided=accepts_strided, intent="auto",
        shared_temporary=shared_temporary, operand_port="" if raw_operand == port_name.value else raw_operand,
    )


def _port_contract(name: PortName, dtype: DTypeCode, shape: tuple[int, ...], producer: str = "") -> TensorPortContract:
    nbytes = _logical_bytes(shape, dtype)
    return TensorPortContract(name.value, "ND", dtype, shape, shape, nbytes, nbytes, producer_op_id=producer)


def _build_vector_semantics(inputs: tuple[TensorValue, ...], params: VectorSsaParams) -> VectorSemantics:
    if len(inputs) != len(params.input_ports):
        raise ModelingError("ssa_vector_input_port_arity_mismatch")
    if not params.terms:
        raise ModelingError("ssa_vector_requires_terms")
    in_contracts = tuple((p, _port_contract(p, v.dtype, v.layout.shape, v.producer)) for p, v in zip(params.input_ports, inputs, strict=True))
    defined = {p.value: (v.layout.shape, v.dtype) for p, v in zip(params.input_ports, inputs, strict=True)}
    for term in params.terms:
        defined[term.result] = (term.output_shape, term.output_dtype)
    bindings = params.output_bindings if params.output_bindings else ((PortName(params.terms[-1].result), _DEFAULT_OUTPUT_PORT),)
    out_contracts: list[tuple[PortName, TensorPortContract]] = []
    for ssa_name, out_port in bindings:
        if ssa_name.value not in defined:
            raise ModelingError(f"ssa_vector_undefined_output:{ssa_name.value}")
        out_shape, out_dtype = defined[ssa_name.value]
        out_contracts.append((ssa_name, _port_contract(out_port, out_dtype, out_shape)))
    return VectorSemantics(in_contracts, params.terms, tuple(out_contracts), situ=params.situ, independent_rows=params.independent_rows)


def _infer_matmul(in_shape: tuple[int, ...], in_dtype: DTypeCode, spec: MatmulParams) -> tuple[InferredTensor, ...]:
    w0, w1 = spec.weight_shape
    if len(in_shape) < 1 or w0 < 0 or w1 < 0:
        raise ModelingError("ssa_matmul_invalid_geometry")
    n_dim, k_dim = (w0, w1) if spec.transpose_b else (w1, w0)
    if in_shape[-1] != k_dim:
        raise ModelingError(f"ssa_matmul_k_dimension_mismatch:{in_shape[-1]}!={k_dim}")
    return (InferredTensor(_DEFAULT_OUTPUT_PORT, spec.output_dtype.value_or(in_dtype), TensorLayout.contiguous((*in_shape[:-1], n_dim))),)


def _infer_collective(in_shape: tuple[int, ...], in_dtype: DTypeCode, spec: CollectiveParams) -> tuple[InferredTensor, ...]:
    if spec.group_size < 1:
        raise ModelingError(f"ssa_collective_invalid_group_size:{spec.group_size}")
    if spec.kind == "allreduce":
        return (InferredTensor(_DEFAULT_OUTPUT_PORT, in_dtype, TensorLayout.contiguous(in_shape)),)
    rank = len(in_shape)
    if rank < 1 or not -rank <= spec.dim < rank:
        raise ModelingError(f"ssa_collective_invalid_dim:{spec.dim}:rank={rank}")
    axis_idx = spec.dim % rank
    extent = in_shape[axis_idx]
    if spec.kind == "reduce_scatter" and extent % spec.group_size != 0:
        raise ModelingError(f"ssa_reduce_scatter_indivisible:extent={extent}:group={spec.group_size}")
    new_extent = extent * spec.group_size if spec.kind == "allgather" else extent // spec.group_size
    return (InferredTensor(_DEFAULT_OUTPUT_PORT, in_dtype, TensorLayout.contiguous((*in_shape[:axis_idx], new_extent, *in_shape[axis_idx + 1:]))),)


def _infer_quant(in_shape: tuple[int, ...], spec: DynamicQuantParams) -> tuple[InferredTensor, ...]:
    if len(in_shape) < 1:
        raise ModelingError("ssa_dynamic_quant_requires_at_least_1d_input")
    scale_shape, _ = scale_tensor_shape(in_shape[:-1], in_shape[-1], group=spec.group, pack=spec.pack)
    return (
        InferredTensor(_PAYLOAD_PORT, spec.payload_dtype, TensorLayout.contiguous(in_shape)),
        InferredTensor(_SCALES_PORT, spec.scale_dtype, TensorLayout.contiguous(scale_shape)),
    )


def _infer_norm(inputs: tuple[TensorValue, ...], in_shape: tuple[int, ...], in_dtype: DTypeCode, spec: NormParams) -> tuple[InferredTensor, ...]:
    if spec.kind in {"add_rmsnorm", "add_rmsnorm_bias"} and not spec.has_residual:
        raise ModelingError(f"ssa_norm_residual_required:{spec.kind}")
    normed = InferredTensor(_DEFAULT_OUTPUT_PORT, spec.output_dtype.value_or(in_dtype), TensorLayout.contiguous(in_shape))
    if not spec.has_residual:
        return (normed,)
    if len(inputs) < 2 or inputs[1].layout.shape != in_shape:
        raise ModelingError(f"ssa_norm_residual_shape_mismatch:{inputs[1].layout.shape if len(inputs) >= 2 else None}!={in_shape}")
    return (normed, InferredTensor(_RESIDUAL_PORT, inputs[1].dtype, TensorLayout.contiguous(in_shape)))


def _infer_narrow(primary: TensorValue, in_dtype: DTypeCode, spec: NarrowParams) -> tuple[InferredTensor, ...]:
    shape, rank = primary.layout.shape, len(primary.layout.shape)
    if rank < 1 or not -rank <= spec.axis < rank:
        raise ModelingError(f"ssa_narrow_invalid_axis:{spec.axis}:rank={rank}")
    axis_idx = spec.axis % rank
    if spec.start < 0 or spec.length < 0 or spec.start + spec.length > shape[axis_idx]:
        raise ModelingError(f"ssa_narrow_out_of_bounds:axis={axis_idx}:start={spec.start}:length={spec.length}:extent={shape[axis_idx]}")
    return (InferredTensor(_DEFAULT_OUTPUT_PORT, in_dtype, primary.layout.narrow(axis_idx, spec.start, spec.length), is_view=True),)


def _infer_permute(primary: TensorValue, in_dtype: DTypeCode, spec: PermuteParams) -> tuple[InferredTensor, ...]:
    rank = len(primary.layout.shape)
    if len(spec.axes) != rank or any(not -rank <= ax < rank for ax in spec.axes):
        raise ModelingError(f"ssa_permute_invalid_axes:{spec.axes}:rank={rank}")
    normalized = tuple(ax % rank for ax in spec.axes)
    if len(set(normalized)) != rank:
        raise ModelingError(f"ssa_permute_duplicate_axis:{spec.axes}")
    return (InferredTensor(_DEFAULT_OUTPUT_PORT, in_dtype, primary.layout.permute(normalized), is_view=True),)


def _infer_reshape(primary: TensorValue, in_dtype: DTypeCode, spec: ReshapeParams) -> tuple[InferredTensor, ...]:
    if any(type(dim) is not int or dim < 0 for dim in spec.shape) or math.prod(spec.shape) != primary.layout.elements:
        raise ModelingError(f"ssa_reshape_invalid_shape:{primary.layout.shape}->{spec.shape}")
    view = primary.layout.reshape_view(spec.shape)
    return (InferredTensor(_DEFAULT_OUTPUT_PORT, in_dtype, view.value, is_view=True),) if view.found else (
        InferredTensor(_DEFAULT_OUTPUT_PORT, in_dtype, TensorLayout.contiguous(spec.shape), requires_materialization=True),
    )


def _infer_vector(inputs: tuple[TensorValue, ...], spec: VectorSsaParams) -> tuple[InferredTensor, ...]:
    return tuple(InferredTensor(PortName(c.port_name), DTypeCode(c.dtype), TensorLayout.contiguous(c.logical_shape)) for _, c in _build_vector_semantics(inputs, spec).outputs)


def infer_outputs(inputs: tuple[TensorValue, ...], params: SsaPrimitiveParams) -> tuple[InferredTensor, ...]:
    """Pure shape, dtype, scale, and layout transfer rules for the 6 core SSA primitives."""
    if not inputs:
        raise ModelingError("ssa_infer_outputs_requires_input")
    primary = inputs[0]
    in_shape, in_dtype = primary.layout.shape, primary.dtype
    match params:
        case MatmulParams() as spec:
            return _infer_matmul(in_shape, in_dtype, spec)
        case CollectiveParams() as spec:
            return _infer_collective(in_shape, in_dtype, spec)
        case DynamicQuantParams() as spec:
            return _infer_quant(in_shape, spec)
        case NormParams() as spec:
            return _infer_norm(inputs, in_shape, in_dtype, spec)
        case NarrowParams() as spec:
            return _infer_narrow(primary, in_dtype, spec)
        case PermuteParams() as spec:
            return _infer_permute(primary, in_dtype, spec)
        case ReshapeParams() as spec:
            return _infer_reshape(primary, in_dtype, spec)
        case VectorSsaParams() as spec:
            return _infer_vector(inputs, spec)


@dataclass(frozen=True, slots=True)
class _EmittedRecord:
    node: LogicalOpNode
    params: Slot[SsaPrimitiveParams]
    inputs: tuple[tuple[PortName, TensorValue], ...]
    outputs: tuple[TensorValue, ...]
    realizations: tuple[AffinePortRealization, ...]
    recipe: str
    stream: str = ""
    capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT


def _tensor_geometry(port: PortName, value: TensorValue) -> op_domain_contracts.TensorGeometry:
    lay = value.layout
    decl = op_domain_contracts.TensorLayoutDeclaration(Slot.of(lay.shape), lay.strides, Slot.of(lay.storage_shape) if lay.storage_shape else EMPTY_SLOT, offset=lay.offset)
    return op_domain_contracts.TensorGeometry(
        port, Slot.of(value.dtype), Slot.of(lay.shape), Slot.of(decl),
        producer=Slot.of(NodeId(value.producer)) if value.producer else EMPTY_SLOT, producer_port=Slot.of(PortName(str(value.output))),
    )


class LogicalGraphBuilder:
    """First-class SSA LogicalOpNode graph builder with automatic view realization."""

    def __init__(self, *, prefix: str = "", layer_idx: int = 0, role: LogicalRole = "decode", stage: int = 0, requests: tuple[str, ...] = ()) -> None:
        self._prefix, self._layer_idx, self._role, self._stage, self._requests = prefix, layer_idx, role, stage, requests
        self._records: list[_EmittedRecord] = []
        self._node_index: dict[str, int] = {}
        self._view_temporaries: dict[TensorValue, str] = {}
        self._counter = 0

    @property
    def nodes(self) -> tuple[LogicalOpNode, ...]:
        return tuple(record.node for record in self._records)

    def realizations_for(self, op_id: NodeId) -> tuple[AffinePortRealization, ...]:
        if op_id.value not in self._node_index:
            raise ModelingError(f"ssa_node_not_found:{op_id.value}")
        return self._records[self._node_index[op_id.value]].realizations

    def _lookup_temp(self, val: TensorValue, override: str = "") -> str:
        if override:
            return override
        if val in self._view_temporaries:
            return self._view_temporaries[val]
        return ""

    def _next_op_id(self, name: str, default_stem: str, recipe: str = "") -> tuple[NodeId, str]:
        stem = name if name else f"{default_stem}_{self._counter}"
        self._counter += 1
        full = f"{self._prefix}.{stem}" if self._prefix else stem
        if full in self._node_index:
            raise ModelingError(f"duplicate_ssa_op_id:{full}")
        return NodeId(full), (recipe if recipe else stem)

    def _emit_node(
        self, *, op_id: NodeId, recipe: str, semantic_kind: OpFamilyId, quant_role: op_enums.QuantRole,
        named_inputs: tuple[tuple[PortName, TensorValue], ...], inferred: tuple[InferredTensor, ...],
        params: Slot[SsaPrimitiveParams], semantics: Slot[OpAlgebraicSemantics] = EMPTY_SLOT,
        logical_attrs: op_domain_contracts.LogicalOpAttributes = op_domain_contracts.EMPTY_LOGICAL_OP_ATTRIBUTES,
        accepts_strided: bool = False, explicit_realizations: tuple[AffinePortRealization, ...] = (),
        shared_temporaries: Mapping[PortName, str] | None = None,
        stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT,
    ) -> tuple[TensorValue, ...]:
        explicit_ports = {item.port_name for item in explicit_realizations}
        producers_by_out: dict[str, set[str]] = {}
        for _, val in named_inputs:
            if val.producer:
                producers_by_out.setdefault(str(val.output), set()).add(val.producer)
        resolved_inputs, realizations = list[tuple[PortName, TensorValue]](), list(explicit_realizations)
        for port_name, val in named_inputs:
            temp = self._lookup_temp(val, shared_temporaries[port_name] if shared_temporaries is not None and port_name in shared_temporaries else "")
            needs_real = _is_affine_view(val) and not accepts_strided and val.layout.elements > 0 and port_name.value not in explicit_ports
            if needs_real and val.producer and len(producers_by_out[str(val.output)]) > 1:
                stem = op_id.value[len(self._prefix) + 1:] if self._prefix and op_id.value.startswith(f"{self._prefix}.") else op_id.value
                resolved_inputs.append((port_name, self.materialize_view(val, name=f"{stem}.{port_name.value}_view", shared_temporary=temp)))
            else:
                resolved_inputs.append((port_name, val))
                if needs_real:
                    realizations.append(build_affine_realization(val, port_name, accepts_strided=False, shared_temporary=temp))

        data_deps, input_producers, logical_inputs, source_views = [], [], [], []
        for index, (port_name, val) in enumerate(resolved_inputs):
            val_dtype = val.dtype
            logical_inputs.append(TensorSpec(str(val.output) if val.producer else port_name.value, val.layout.shape, val_dtype, _logical_bytes(val.layout.shape, val_dtype)))
            if val.producer:
                if val.producer not in data_deps:
                    data_deps.append(val.producer)
                input_producers.append((index, val.producer, str(val.output)))
            if _is_affine_view(val):
                source_views.append(_tensor_geometry(port_name, val))
        logical_outputs = tuple(TensorSpec(o.port.value, o.shape, o.dtype, o.logical_bytes) for o in inferred)
        attrs = replace(logical_attrs, source_views=(*logical_attrs.source_views, *source_views)) if source_views else logical_attrs
        node = LogicalOpNode(op_id.value, op_enums.parse_kernel_family(semantic_kind.value), self._layer_idx, self._role, tuple(logical_inputs), logical_outputs, tuple(data_deps), (), quant_role, semantics=semantics, input_producers=tuple(input_producers), logical_attrs=attrs)
        outputs = tuple(TensorValue(op_id.value, o.dtype, o.layout, o.port.value, layout_kind="ND" if o.layout.is_contiguous else "strided") for o in inferred)
        self._node_index[op_id.value] = len(self._records)
        self._records.append(_EmittedRecord(node, params, tuple(resolved_inputs), outputs, tuple(realizations), recipe, stream, capture))
        return outputs

    def input(
        self, name: str, shape: Sequence[int], dtype: DTypeCode, *, producer: NodeId | None = None,
        port: PortName = _DEFAULT_OUTPUT_PORT, layout_kind: Literal["strided", "nz", "fractal", "ND", "TND", "PA_NZ"] = "ND",
        binding: Literal["static", "symbolic", "event", "external"] = "external",
    ) -> TensorValue:
        dims = tuple(shape)
        if any(type(d) is not int or d < 0 for d in dims):
            raise ModelingError(f"ssa_input_invalid_shape:{name}:{dims}")
        eff_binding: Literal["static", "symbolic", "event", "external"] = "static" if producer is not None and binding == "external" else binding
        return TensorValue(producer.value if producer is not None else "", dtype, TensorLayout.contiguous(dims), port.value, layout_kind=layout_kind, binding=eff_binding, binding_name=name if eff_binding != "static" else "")

    def matmul(
        self, x: TensorValue, *, weight_shape: tuple[int, int], transpose_b: bool = True,
        output_dtype: Slot[DTypeCode] = EMPTY_SLOT, weight_dtype: Slot[DTypeCode] = EMPTY_SLOT,
        compute_dtype: Slot[DTypeCode] = EMPTY_SLOT, accum_dtype: DTypeCode = DTypeCode.FP32,
        has_bias: bool = False, name: str = "", recipe: str = "", accepts_strided: bool = False, shared_temporary: str = "",
    ) -> TensorValue:
        params = MatmulParams(weight_shape, transpose_b, output_dtype, weight_dtype, compute_dtype, accum_dtype, has_bias)
        inferred = infer_outputs((x,), params)
        op_id, resolved_recipe = self._next_op_id(name, "matmul", recipe)
        in_dtype, w_dtype = x.dtype, weight_dtype.value_or(x.dtype)
        m_dim = math.prod(x.layout.shape[:-1]) if len(x.layout.shape) > 1 else 1
        semantics = op_semantics.LinearSemantics(transpose_b=transpose_b, has_bias=has_bias, accum_dtype=accum_dtype, act_quant=op_semantics.QuantPlaneSpec("unquantized", in_dtype), weight_quant=op_semantics.QuantPlaneSpec("unquantized", w_dtype), output_quant=op_semantics.QuantPlaneSpec("unquantized", inferred[0].dtype))
        attrs = op_domain_contracts.LogicalOpAttributes(matrix_geometry=Slot.of(op_domain_contracts.LogicalMatrixGeometry(m_dim, inferred[0].shape[-1], x.layout.shape[-1])), transpose_b=Slot.of(transpose_b), weight_dtype=Slot.of(w_dtype))
        return self._emit_node(op_id=op_id, recipe=resolved_recipe, semantic_kind=OpFamilyId("gemm"), quant_role="linear", named_inputs=((PortName("x"), x),), inferred=inferred, params=Slot.of(params), semantics=Slot.of(semantics), logical_attrs=attrs, accepts_strided=accepts_strided, shared_temporaries={PortName("x"): shared_temporary} if shared_temporary else None)[0]

    def collective(
        self, x: TensorValue, *, kind: SsaCollectiveKind, axis: MeshAxisName, group_size: int, dim: int = 0,
        ordered_group_ranks: tuple[int, ...] = (), name: str = "", recipe: str = "", accepts_strided: bool = False, shared_temporary: str = "",
    ) -> TensorValue:
        params = CollectiveParams(kind, axis, group_size, dim, ordered_group_ranks)
        inferred = infer_outputs((x,), params)
        op_id, resolved_recipe = self._next_op_id(name, kind, recipe)
        semantics = op_semantics.CollectiveSemantics(collective_kind=kind, comm_domain=axis, ordered_group_ranks=ordered_group_ranks)
        attrs = op_domain_contracts.LogicalOpAttributes(group_axis=Slot.of(AxisName(axis)), world_size=Slot.of(group_size), dim=Slot.of(dim), comm_dtype=Slot.of(inferred[0].dtype))
        return self._emit_node(op_id=op_id, recipe=resolved_recipe, semantic_kind=OpFamilyId(kind), quant_role="collective", named_inputs=((PortName("x"), x),), inferred=inferred, params=Slot.of(params), semantics=Slot.of(semantics), logical_attrs=attrs, accepts_strided=accepts_strided, shared_temporaries={PortName("x"): shared_temporary} if shared_temporary else None)[0]

    def dynamic_quant(self, x: TensorValue, *, dtype: DTypeCode = DTypeCode.INT8, scale_dtype: DTypeCode = DTypeCode.FP32, group: int = 0, pack: int = 1, name: str = "", recipe: str = "", accepts_strided: bool = False, shared_temporary: str = "") -> QuantPair:
        return self._emit_quant(x, DynamicQuantParams(dtype, scale_dtype, group, pack, mx_block=False), name=name, recipe=recipe, accepts_strided=accepts_strided, shared_temporary=shared_temporary)

    def dynamic_mx_quant(self, x: TensorValue, *, dtype: DTypeCode = DTypeCode.FP8_E4M3, scale_dtype: DTypeCode = DTypeCode.FP8_E8M0, group: int = _DEFAULT_MX_GROUP_SIZE, pack: int = _DEFAULT_MX_SCALE_PACK, name: str = "", recipe: str = "", accepts_strided: bool = False, shared_temporary: str = "") -> QuantPair:
        return self._emit_quant(x, DynamicQuantParams(dtype, scale_dtype, group, pack, mx_block=True), name=name, recipe=recipe, accepts_strided=accepts_strided, shared_temporary=shared_temporary)

    def _emit_quant(self, x: TensorValue, params: DynamicQuantParams, *, name: str, recipe: str, accepts_strided: bool, shared_temporary: str) -> QuantPair:
        inferred = infer_outputs((x,), params)
        op_id, resolved_recipe = self._next_op_id(name, "dynamic_mx_quant" if params.mx_block else "dynamic_quant", recipe)
        native = SymbolName("DynamicMxQuant" if params.mx_block else "DynamicQuant")
        payload, scales = self._emit_node(op_id=op_id, recipe=resolved_recipe, semantic_kind=OpFamilyId("quantize"), quant_role="quantize", named_inputs=((PortName("x"), x),), inferred=inferred, params=Slot.of(params), logical_attrs=op_domain_contracts.LogicalOpAttributes(native_kind=Slot.of(native)), accepts_strided=accepts_strided, shared_temporaries={PortName("x"): shared_temporary} if shared_temporary else None)
        return QuantPair(payload=payload, scale=scales)

    def norm(
        self, x: TensorValue, *, kind: SsaNormKind = "rmsnorm", residual: TensorValue | None = None,
        eps: Slot[float] = EMPTY_SLOT, gamma_offset: float = 0.0, has_weight: bool = True,
        has_norm_bias: bool = False, output_dtype: Slot[DTypeCode] = EMPTY_SLOT, name: str = "",
        recipe: str = "", accepts_strided: bool = False, shared_temporary: str = "",
    ) -> NormResult:
        has_res = residual is not None
        params = NormParams(kind, has_res, eps, gamma_offset, has_weight, has_norm_bias, output_dtype)
        inferred = infer_outputs((x, residual) if residual is not None else (x,), params)
        op_id, resolved_recipe = self._next_op_id(name, kind, recipe)
        semantics = op_semantics.NormPointwiseSemantics(kind, eps, gamma_offset, has_weight, has_norm_bias, "pre_add_emit_both" if has_res else "none", "norm_before_gate" if kind == "gated_rmsnorm" else "none", Slot.of(_FP32_VARIANCE_TREE), op_semantics.ActivationScalarSpec("none"), EMPTY_SLOT)
        named_inputs: tuple[tuple[PortName, TensorValue], ...] = ((PortName("x"), x), (_RESIDUAL_PORT, residual)) if residual is not None else ((PortName("x"), x),)
        family = OpFamilyId("add_rmsnorm" if kind in {"add_rmsnorm", "add_rmsnorm_bias"} else "layernorm" if kind == "layernorm" else "rmsnorm")
        outputs = self._emit_node(op_id=op_id, recipe=resolved_recipe, semantic_kind=family, quant_role="norm", named_inputs=named_inputs, inferred=inferred, params=Slot.of(params), semantics=Slot.of(semantics), accepts_strided=accepts_strided, shared_temporaries={PortName("x"): shared_temporary} if shared_temporary else None)
        return NormResult(normed=outputs[0], residual=Slot.of(outputs[1]) if has_res else EMPTY_SLOT)

    def _alias_view(self, source: TensorValue, layout: TensorLayout, *, shared_temporary: str = "") -> TensorValue:
        origin = source.alias_of if source.alias_of else f"{source.producer or source.binding_name}:{source.output}"
        view = replace(source, layout=layout, layout_kind="ND" if layout.is_contiguous else "strided", alias_of=origin)
        if shared_temporary:
            self._view_temporaries[view] = shared_temporary
        return view

    def narrow(self, x: TensorValue, *, axis: int, start: int, length: int, shared_temporary: str = "") -> TensorValue:
        return self._alias_view(x, infer_outputs((x,), NarrowParams(axis, start, length))[0].layout, shared_temporary=shared_temporary)

    def permute(self, x: TensorValue, axes: Sequence[int], *, shared_temporary: str = "") -> TensorValue:
        return self._alias_view(x, infer_outputs((x,), PermuteParams(tuple(axes)))[0].layout, shared_temporary=shared_temporary)

    def materialize_view(self, x: TensorValue, *, name: str = "", recipe: str = "", required_dtype: Slot[DTypeCode] = EMPTY_SLOT, output_shape: tuple[int, ...] | None = None, shared_temporary: str = "") -> TensorValue:
        dst_dtype, out_shape = required_dtype.value_or(x.dtype), x.layout.shape if output_shape is None else output_shape
        op_id, resolved_recipe = self._next_op_id(name, "materialize", recipe)
        in_port, temp = PortName(str(x.output)) if x.producer else _VIEW_PORT, self._lookup_temp(x, shared_temporary)
        explicit = (build_affine_realization(x, in_port, required_dtype=Slot.of(dst_dtype), accepts_strided=False, shared_temporary=temp),) if x.layout.elements > 0 else ()
        return self._emit_node(op_id=op_id, recipe=resolved_recipe, semantic_kind=OpFamilyId("view"), quant_role="view", named_inputs=((in_port, x),), inferred=(InferredTensor(_DEFAULT_OUTPUT_PORT, dst_dtype, TensorLayout.contiguous(out_shape)),), params=EMPTY_SLOT, logical_attrs=op_domain_contracts.LogicalOpAttributes(view=Slot.of(True)), explicit_realizations=explicit)[0]

    def reshape(self, x: TensorValue, shape: Sequence[int], *, name: str = "", recipe: str = "", shared_temporary: str = "") -> TensorValue:
        target_shape = tuple(shape)
        inferred = infer_outputs((x,), ReshapeParams(target_shape))[0]
        if not inferred.requires_materialization:
            return self._alias_view(x, inferred.layout, shared_temporary=shared_temporary)
        return self.materialize_view(x, name=name, recipe=recipe, output_shape=target_shape, shared_temporary=shared_temporary)

    def vector_ssa_multi(
        self, terms: Sequence[VectorTermBinding], inputs: Mapping[PortName, TensorValue] | Sequence[tuple[PortName, TensorValue]],
        output_bindings: Sequence[tuple[PortName, PortName]] = (), *, independent_rows: int = 0, name: str = "",
        recipe: str = "", accepts_strided: bool = False, family: OpFamilyId = _ELEMENTWISE_FAMILY,
        native_call: Slot[op_domain_contracts.NativeCallDeclaration] = EMPTY_SLOT, situ: Slot[op_semantics.ActivationScalarSpec] = EMPTY_SLOT,
        compute_dtype: Slot[DTypeCode] = EMPTY_SLOT, stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT,
        shared_temporaries: Mapping[PortName, str] | None = None,
    ) -> tuple[TensorValue, ...]:
        named_inputs = tuple(inputs.items()) if isinstance(inputs, Mapping) else tuple(inputs)
        params = VectorSsaParams(tuple(terms), tuple(p for p, _ in named_inputs), tuple(output_bindings), independent_rows, situ, native_call, compute_dtype)
        semantics = _build_vector_semantics(tuple(val for _, val in named_inputs), params)
        inferred = tuple(InferredTensor(PortName(c.port_name), DTypeCode(c.dtype), TensorLayout.contiguous(c.logical_shape)) for _, c in semantics.outputs)
        op_id, resolved_recipe = self._next_op_id(name, "vector_ssa", recipe)
        nat_kind = Slot.of(SymbolName(native_call.value.native_kinds[0])) if native_call.present and native_call.value.native_kinds else EMPTY_SLOT
        attrs = op_domain_contracts.LogicalOpAttributes(native_kind=nat_kind) if nat_kind.present else op_domain_contracts.EMPTY_LOGICAL_OP_ATTRIBUTES
        return self._emit_node(op_id=op_id, recipe=resolved_recipe, semantic_kind=family, quant_role="vector", named_inputs=named_inputs, inferred=inferred, params=Slot.of(params), semantics=Slot.of(semantics), logical_attrs=attrs, accepts_strided=accepts_strided, shared_temporaries=shared_temporaries, stream=stream, capture=capture)

    def vector_ssa(
        self, terms: Sequence[VectorTermBinding], inputs: Mapping[PortName, TensorValue] | Sequence[tuple[PortName, TensorValue]],
        *, output_bindings: Sequence[tuple[PortName, PortName]] = (), independent_rows: int = 0, name: str = "",
        recipe: str = "", accepts_strided: bool = False, family: OpFamilyId = _ELEMENTWISE_FAMILY,
        native_call: Slot[op_domain_contracts.NativeCallDeclaration] = EMPTY_SLOT, situ: Slot[op_semantics.ActivationScalarSpec] = EMPTY_SLOT,
        compute_dtype: Slot[DTypeCode] = EMPTY_SLOT, stream: str = "", capture: Slot[op_contracts.PhysicalCaptureDeclaration] = EMPTY_SLOT,
        shared_temporaries: Mapping[PortName, str] | None = None,
    ) -> TensorValue:
        outputs = self.vector_ssa_multi(terms, inputs, output_bindings, independent_rows=independent_rows, name=name, recipe=recipe, accepts_strided=accepts_strided, family=family, native_call=native_call, situ=situ, compute_dtype=compute_dtype, stream=stream, capture=capture, shared_temporaries=shared_temporaries)
        if len(outputs) != 1:
            raise ModelingError(f"ssa_vector_expected_single_output:{len(outputs)}")
        return outputs[0]

    def mark_component_exit(self, value: TensorValue, *, published_port: PortName | None = None) -> None:
        if value.producer not in self._node_index:
            raise ModelingError(f"ssa_exit_producer_not_found:{value.producer}")
        idx = self._node_index[value.producer]
        rec = self._records[idx]
        pub = Slot.of(published_port.value) if published_port is not None else rec.node.published_call_output_port
        self._records[idx] = replace(rec, node=replace(rec.node, is_component_exit=True, published_call_output_port=pub))

    def add_control_dep(self, target: TensorValue, predecessor: TensorValue | NodeId) -> None:
        if target.producer not in self._node_index:
            raise ModelingError(f"ssa_control_target_not_found:{target.producer}")
        pred_id = predecessor.value if isinstance(predecessor, NodeId) else predecessor.producer
        if not pred_id:
            raise ModelingError("ssa_control_predecessor_missing")
        idx = self._node_index[target.producer]
        rec = self._records[idx]
        if pred_id not in rec.node.control_deps:
            self._records[idx] = replace(rec, node=replace(rec.node, control_deps=(*rec.node.control_deps, pred_id)))

    def emit_op_spec_bridge(self, *, stage: int | None = None, requests: tuple[str, ...] | None = None, phase: LogicalRole | None = None) -> tuple[OpSpec, ...]:
        return emit_op_spec_bridge(self, stage=self._stage if stage is None else stage, requests=self._requests if requests is None else requests, phase=self._role if phase is None else phase)


def _bridge_matmul(record: _EmittedRecord, mm: MatmulParams, shape: tuple[int, ...], in_bytes: float) -> tuple[tuple[int, ...], float, float, str, op_contracts.OpQuantContract, op_execution_contracts.OpExecutionContract]:
    in_val, out_dtype = record.inputs[0][1], record.node.logical_outputs[0].dtype
    in_dtype, w_dtype = in_val.dtype, mm.weight_dtype.value_or(in_val.dtype)
    compute_dt = mm.compute_dtype.value_or(in_dtype)
    m_dim, k_dim = math.prod(in_val.layout.shape[:-1]) if len(in_val.layout.shape) > 1 else 1, in_val.layout.shape[-1]
    quant = op_contracts.OpQuantContract(
        input_dtype=Slot.of(in_dtype), weight_dtype=Slot.of(w_dtype), output_dtype=Slot.of(out_dtype),
        compute_dtype=Slot.of(compute_dt), accum_dtype=Slot.of(mm.accum_dtype),
        input_format=Slot.of(op_enums.parse_numeric_format(in_dtype.value)),
        weight_format=Slot.of(op_enums.parse_numeric_format(w_dtype.value)),
        output_format=Slot.of(op_enums.parse_numeric_format(out_dtype.value)),
    )
    execution = op_execution_contracts.OpExecutionContract(
        lowering=op_execution_contracts.OpLoweringContract(program_kind=Slot.of("matmul")),
        matrix=Slot.of(op_extended_contracts.MatrixExecutionDeclaration(b_transposed=Slot.of(mm.transpose_b))),
    )
    return (m_dim, shape[-1], k_dim), float(2 * m_dim * shape[-1] * k_dim), in_bytes + float(_logical_bytes(mm.weight_shape, w_dtype)), compute_dt.value, quant, execution


def _bridge_vector(vec: VectorSsaParams, out_dtype: DTypeCode) -> tuple[float, op_contracts.OpQuantContract, op_execution_contracts.OpExecutionContract]:
    vector_ops = float(sum(term.operations for term in vec.terms))
    quant = op_contracts.OpQuantContract(output_dtype=Slot.of(out_dtype), compute_dtype=vec.compute_dtype) if vec.compute_dtype.present else op_contracts.OpQuantContract()
    if not vec.native_call.present:
        return vector_ops, quant, op_execution_contracts.EMPTY_OP_EXECUTION_CONTRACT
    call = vec.native_call.value
    abi_symbol = Slot.of(SymbolName(call.abi_id.value)) if call.abi_id.present and call.abi_id.value else EMPTY_SLOT
    nat_kind = Slot.of(SymbolName(call.native_kinds[0])) if call.native_kinds else EMPTY_SLOT
    execution = op_execution_contracts.OpExecutionContract(lowering=op_execution_contracts.OpLoweringContract(
        aclnn_symbol=abi_symbol, native_kind=nat_kind, native_kinds=tuple(SymbolName(k) for k in call.native_kinds),
        native_source=call.source, native_implementation=vec.native_call,
    ))
    return vector_ops, quant, execution


def _bridge_single_record(record: _EmittedRecord, *, stage: int, requests: tuple[str, ...], phase: LogicalRole) -> OpSpec:
    node = record.node
    primary_out = node.logical_outputs[0]
    shape = op_shape = primary_out.shape
    input_bindings = tuple(dict.fromkeys(op_contracts.PortBindingRecord(NodeId(v.producer), PortName(str(v.output))) for _, v in record.inputs if v.producer))
    control_edges = tuple(op_contracts.ControlEdgeRecord(NodeId(dep)) for dep in node.control_deps)
    tensor_outputs = tuple(_tensor_geometry(PortName(str(v.output)), v) for v in record.outputs)
    primary_port: Slot[PortName] = EMPTY_SLOT
    in_bytes, out_bytes = float(sum(s.logical_bytes for s in node.logical_inputs)), float(sum(s.logical_bytes for s in node.logical_outputs))
    flops, vector_ops, link_bytes, mte2_bytes, mte3_bytes = 0.0, 0.0, 0.0, in_bytes, out_bytes
    quant, sharding = op_contracts.OpQuantContract(), op_contracts.OpShardingContract()
    execution, dtype_str = op_execution_contracts.EMPTY_OP_EXECUTION_CONTRACT, primary_out.dtype.value
    if record.params.present:
        match record.params.value:
            case MatmulParams() as mm:
                op_shape, flops, mte2_bytes, dtype_str, quant, execution = _bridge_matmul(record, mm, shape, in_bytes)
            case CollectiveParams() as comm:
                mte2_bytes = mte3_bytes = 0.0
                base_b = node.logical_inputs[0].logical_bytes if comm.kind != "reduce_scatter" else primary_out.logical_bytes
                link_bytes = float((2 * (comm.group_size - 1) / comm.group_size if comm.kind == "allreduce" else comm.group_size - 1) * base_b)
                sharding = op_contracts.OpShardingContract(group_axis=Slot.of(AxisName(comm.axis)), comm_axis=Slot.of(AxisName(comm.axis)), collective=Slot.of(comm.kind), comm_group_size=Slot.of(comm.group_size))
            case DynamicQuantParams() as dq:
                in_dtype, scale_spec = record.inputs[0][1].dtype, node.logical_outputs[1]
                dtype_str, vector_ops, tensor_outputs, primary_port = in_dtype.value, float(math.prod(shape) * _DYNAMIC_QUANT_OPS_PER_ELEMENT), (), Slot.of(_PAYLOAD_PORT)
                quant = op_contracts.OpQuantContract(
                    input_format=Slot.of(op_enums.parse_numeric_format(in_dtype.value)), output_format=Slot.of(op_enums.parse_numeric_format(dq.payload_dtype.value)),
                    activation_group_size=Slot.of(shape[-1] if dq.group == 0 else dq.group), activation_scale_shape=Slot.of(scale_spec.shape),
                    activation_scale_format=Slot.of(op_enums.parse_scale_format(dq.scale_dtype.value)), activation_scale_bytes=Slot.of(float(scale_spec.logical_bytes)),
                )
                execution = op_execution_contracts.OpExecutionContract(lowering=op_execution_contracts.OpLoweringContract(native_kind=Slot.of(SymbolName("DynamicMxQuant" if dq.mx_block else "DynamicQuant"))))
            case NormParams() as nm:
                vector_ops = float(math.prod(shape) * (_RESIDUAL_NORM_OPS_PER_ELEMENT if nm.has_residual else _NORM_OPS_PER_ELEMENT))
                norm_label: op_enums.NormKind = "layernorm" if nm.kind == "layernorm" else "gated_rmsnorm" if nm.kind == "gated_rmsnorm" else "rmsnorm"
                execution = op_execution_contracts.OpExecutionContract(pointwise=op_execution_contracts.OpPointwiseContract(
                    norm_type=Slot.of(norm_label), norm_eps=nm.eps, norm_weight_offset=Slot.of(nm.gamma_offset),
                    norm_has_weight=Slot.of(nm.has_weight), norm_has_bias=Slot.of(nm.has_norm_bias), hidden_size=Slot.of(shape[-1]) if shape else EMPTY_SLOT,
                ))
            case VectorSsaParams() as vec:
                vector_ops, quant, execution = _bridge_vector(vec, primary_out.dtype)
    elif node.semantic_kind == "view":
        mte2_bytes = mte3_bytes = 0.0
    ports = op_contracts.OpPortContract(
        input_bindings=Slot.of(input_bindings) if input_bindings else EMPTY_SLOT, control_edges=Slot.of(control_edges) if control_edges else EMPTY_SLOT,
        primary_output=primary_port, tensor_inputs=tuple(_tensor_geometry(p, v) for p, v in record.inputs), tensor_outputs=tensor_outputs,
        input_shape=Slot.of(record.inputs[0][1].layout.shape) if record.inputs else EMPTY_SLOT, output_shape=Slot.of(shape),
        affine_realizations=record.realizations, component_exit=Slot.of(True) if node.is_component_exit else EMPTY_SLOT,
        published_call_output=Slot.of(PortName(node.published_call_output_port.value)) if node.published_call_output_port.present else EMPTY_SLOT,
        materialized=Slot.of(False) if node.semantic_kind == "view" else EMPTY_SLOT,
    )
    return OpSpec(
        node.op_id, node.semantic_kind, phase, stage, node.layer_idx, requests, op_shape, op_shape, op_shape, op_shape,
        flops=flops, hbm_bytes=mte2_bytes + mte3_bytes, mte2_bytes=mte2_bytes, mte3_bytes=mte3_bytes,
        vector_ops=vector_ops, link_bytes=link_bytes, deps=node.data_deps, recipe=record.recipe,
        dtype=dtype_str, layout="ND", returns=tuple(s.name for s in node.logical_outputs[1:]), stream=record.stream,
        precision_abi=EMPTY_SLOT, semantics=node.semantics, capture=record.capture,
        ports=ports, quant=quant, sharding=sharding, execution=execution,
    )


def emit_op_spec_bridge(builder: LogicalGraphBuilder, *, stage: int = 0, requests: tuple[str, ...] = (), phase: LogicalRole | None = None) -> tuple[OpSpec, ...]:
    """Project every SSA node emitted by ``builder`` losslessly to legacy ``OpSpec`` records."""
    effective_phase: LogicalRole = builder._role if phase is None else phase
    return tuple(_bridge_single_record(r, stage=stage, requests=requests, phase=effective_phase) for r in builder._records)


__all__ = (
    "CollectiveParams", "DynamicQuantParams", "InferredTensor", "LogicalGraphBuilder",
    "MatmulParams", "NarrowParams", "NormParams", "NormResult", "PermuteParams", "QuantPair",
    "ReshapeParams", "SsaCollectiveKind", "SsaNormKind", "SsaPrimitiveParams", "VectorSsaParams",
    "bit_affine_index_map", "build_affine_realization", "emit_op_spec_bridge", "infer_outputs",
    "scale_tensor_shape",
)
