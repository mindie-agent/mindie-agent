# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pure SSA shape, dtype, scale, and layout transfer rules.

[Role] Derive output TensorLayout, DTypeCode, scale geometry, and
  AffinePortRealization contracts exclusively from typed TensorValue operands
  and domain-typed ``SsaPrimitiveParams``.
[Invariants] Fail closed on any shape mismatch, storage_shape smaller than
  logical_shape, duplicate output port, or invalid affine bit width.
[Timeouts & Locks] Pure deterministic computation; no I/O or locks.
[Side-Effect Policy] Zero side effects or state mutation.
"""
from __future__ import annotations

import math
from dataclasses import replace

from mindie_agent.sim.ir import op_domain_contracts
from mindie_agent.sim.ir.affine_legalize import BITS_PER_BYTE, AffinePortRealization
from mindie_agent.sim.ir.bindings import BitAffineIndexMap, DTypeCode, ModelingError, PortName
from mindie_agent.sim.ir.cache_abi import dtype_bytes
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.logical_graph import ExplicitPaddingPlan
from mindie_agent.sim.ir.op_semantics import VectorSemantics
from mindie_agent.sim.ir.tensor_geometry import (
    derive_divisible_padding,
    rotary_sincos_four_layer_geometry,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.ssa.params import (
    _COS_PORT,
    _DEFAULT_OUTPUT_PORT,
    _GDN_DEFAULT_GATING_PORTS,
    _K_EMBED_PORT,
    _LSE_PORT,
    _PAYLOAD_PORT,
    _Q_EMBED_PORT,
    _RESIDUAL_PORT,
    _SCALES_PORT,
    _SCORES_PORT,
    _SIN_PORT,
    _SPARSE_INDICES_PORT,
    _SPARSE_VALUES_PORT,
    _VALID_ELEMENT_BIT_WIDTHS,
    _ZERO_POINT_PORT,
    AttentionMetadataParams,
    AttentionParams,
    CacheStoreParams,
    CollectiveParams,
    CrossStreamEventParams,
    DynamicQuantParams,
    FillParams,
    GroupedMatmulParams,
    InferredTensor,
    MatmulParams,
    MoeRoutingParams,
    MoeTransportParams,
    NarrowParams,
    NativeVectorParams,
    NormParams,
    PermuteParams,
    RecurrentParams,
    ReshapeParams,
    RotaryParams,
    SparseIndexerParams,
    SsaPrimitiveParams,
    SsaShardingFactor,
    StateTransactionParams,
    SyncBarrierParams,
    VectorSsaParams,
    _logical_bytes,
)
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue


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


def _validate_nonneg_shape(shape: tuple[int, ...], tag: str) -> tuple[int, ...]:
    if any(type(dim) is not int or dim < 0 for dim in shape):
        raise ModelingError(f"{tag}_invalid_shape:{shape}")
    return shape


def _validate_storage_layout(
    layout: TensorLayout, logical_shape: tuple[int, ...], *, allow_reshape: bool = False, tag: str,
) -> TensorLayout:
    _validate_nonneg_shape(layout.shape, tag)
    if allow_reshape:
        if layout.elements != math.prod(logical_shape):
            raise ModelingError(f"{tag}_output_layout_elements_mismatch:{layout.shape}!={logical_shape}")
    elif layout.shape != logical_shape:
        raise ModelingError(f"{tag}_output_layout_shape_mismatch:{layout.shape}!={logical_shape}")
    storage = layout.storage_shape if layout.storage_shape else layout.shape
    _validate_nonneg_shape(storage, f"{tag}_storage")
    if len(storage) != len(layout.shape) or any(s_dim < l_dim for s_dim, l_dim in zip(storage, layout.shape, strict=True)):
        raise ModelingError(f"{tag}_storage_smaller_than_logical:{storage}<{layout.shape}")
    return replace(layout, storage_shape=storage) if not layout.storage_shape else layout


def _expand_sharded_shape(shape: tuple[int, ...], sharding: Slot[SsaShardingFactor]) -> tuple[int, ...]:
    if not sharding.present:
        return shape
    rank = len(shape)
    spec = sharding.value
    if rank < 1 or not -rank <= spec.axis < rank:
        raise ModelingError(f"ssa_sharding_axis_out_of_bounds:axis={spec.axis}:rank={rank}")
    axis_idx = spec.axis % rank
    return (*shape[:axis_idx], shape[axis_idx] * spec.factor, *shape[axis_idx + 1:])


def _align_shape(shape: tuple[int, ...], alignment: int) -> tuple[int, ...]:
    if alignment <= 1:
        return shape
    return tuple(((dim + alignment - 1) // alignment) * alignment for dim in shape)


def _layout_from_geometry(geom: op_domain_contracts.TensorGeometry, tag: str) -> TensorLayout:
    if not geom.shape.present:
        raise ModelingError(f"{tag}_geometry_missing_shape:{geom.port.value}")
    shape = _validate_nonneg_shape(geom.shape.value, tag)
    if geom.layout.present:
        decl = geom.layout.value
        lay_shape = _validate_nonneg_shape(decl.shape.value_or(shape), tag)
        storage = _validate_nonneg_shape(decl.storage_shape.value_or(lay_shape), f"{tag}_storage")
        if len(storage) != len(lay_shape) or any(s_dim < l_dim for s_dim, l_dim in zip(storage, lay_shape, strict=True)):
            raise ModelingError(f"{tag}_storage_smaller_than_logical:{storage}<{lay_shape}")
        strides = decl.strides if len(decl.strides) == len(lay_shape) else TensorLayout.contiguous(lay_shape).strides
        return TensorLayout(lay_shape, strides, offset=decl.offset, storage_shape=storage)
    return TensorLayout.contiguous(shape)


def _infer_extra_outputs(
    extra_outputs: tuple[op_domain_contracts.TensorGeometry, ...], existing_ports: set[str], tag: str,
) -> tuple[InferredTensor, ...]:
    inferred: list[InferredTensor] = []
    seen = set(existing_ports)
    for geom in extra_outputs:
        if not geom.dtype.present or not geom.shape.present:
            raise ModelingError(f"{tag}_extra_output_incomplete:{geom.port.value}")
        if geom.port.value in seen:
            raise ModelingError(f"{tag}_duplicate_output_port:{geom.port.value}")
        seen.add(geom.port.value)
        inferred.append(InferredTensor(geom.port, geom.dtype.value, _layout_from_geometry(geom, tag)))
    return tuple(inferred)


def _is_padded_contiguous(value: TensorValue) -> bool:
    lay = value.layout
    return (
        not value.alias_of and lay.offset == 0 and lay.is_contiguous
        and bool(lay.storage_shape) and len(lay.storage_shape) == len(lay.shape)
        and lay.storage_shape != lay.shape
        and all(s_dim >= l_dim for s_dim, l_dim in zip(lay.storage_shape, lay.shape, strict=True))
    )


def _infer_matmul(primary: TensorValue, spec: MatmulParams) -> tuple[InferredTensor, ...]:
    in_shape, in_dtype = primary.layout.shape, primary.dtype
    w0, w1 = spec.weight_shape
    if len(in_shape) < 1 or w0 < 0 or w1 < 0 or spec.tile_alignment < 1:
        raise ModelingError("ssa_matmul_invalid_geometry")
    n_dim, k_dim = (w0, w1) if spec.transpose_b else (w1, w0)
    if in_shape[-1] != k_dim:
        raise ModelingError(f"ssa_matmul_k_dimension_mismatch:{in_shape[-1]}!={k_dim}")
    if spec.semantic_n.present and (spec.semantic_n.value < 0 or spec.semantic_n.value > n_dim):
        raise ModelingError(f"ssa_matmul_semantic_n_invalid:{spec.semantic_n.value}>{n_dim}")
    eff_n = spec.semantic_n.value if spec.semantic_n.present else n_dim
    out_shape = (*in_shape[:-1], eff_n)
    storage_prefix = (
        primary.layout.storage_shape[:-1]
        if _is_padded_contiguous(primary) and primary.layout.storage_shape[:-1] != in_shape[:-1]
        else in_shape[:-1]
    )
    storage = (*storage_prefix, n_dim)
    layout = TensorLayout.contiguous(out_shape)
    if storage != out_shape:
        layout = _validate_storage_layout(replace(layout, storage_shape=storage), out_shape, tag="ssa_matmul")
    return (InferredTensor(_DEFAULT_OUTPUT_PORT, spec.output_dtype.value_or(in_dtype), layout),)


def _infer_grouped_matmul(primary: TensorValue, spec: GroupedMatmulParams) -> tuple[InferredTensor, ...]:
    in_shape, in_dtype = primary.layout.shape, primary.dtype
    e_dim, w1, w2 = spec.weight_shape
    if len(in_shape) < 1 or e_dim < 1 or w1 < 0 or w2 < 0 or spec.tile_alignment < 1:
        raise ModelingError("ssa_grouped_matmul_invalid_geometry")
    n_dim, k_dim = (w1, w2) if spec.transpose_b else (w2, w1)
    if in_shape[-1] != k_dim:
        raise ModelingError(f"ssa_grouped_matmul_k_dimension_mismatch:{in_shape[-1]}!={k_dim}")
    if any(type(r) is not int or r < 0 for r in spec.group_rows):
        raise ModelingError("ssa_grouped_matmul_invalid_group_rows")
    if spec.group_rows and len(spec.group_rows) != e_dim:
        raise ModelingError(f"ssa_grouped_matmul_expert_count_mismatch:{len(spec.group_rows)}!={e_dim}")
    m_dim = math.prod(in_shape[:-1]) if len(in_shape) > 1 else 1
    if spec.group_rows and sum(spec.group_rows) != m_dim:
        raise ModelingError(f"ssa_grouped_matmul_group_rows_sum_mismatch:{sum(spec.group_rows)}!={m_dim}")
    out_shape = (*in_shape[:-1], n_dim)
    layout = TensorLayout.contiguous(out_shape)
    if spec.capacity_rows.present:
        cap = spec.capacity_rows.value
        if cap < m_dim:
            raise ModelingError(f"ssa_grouped_matmul_capacity_below_active:{cap}<{m_dim}")
        storage = (cap, n_dim) if len(out_shape) == 2 else (*out_shape[:-2], cap, n_dim)
        layout = _validate_storage_layout(replace(layout, storage_shape=storage), out_shape, tag="ssa_grouped_matmul")
    return (InferredTensor(_DEFAULT_OUTPUT_PORT, spec.output_dtype.value_or(in_dtype), layout),)


def _infer_collective(in_shape: tuple[int, ...], in_dtype: DTypeCode, spec: CollectiveParams) -> tuple[InferredTensor, ...]:
    if spec.group_size < 1:
        raise ModelingError(f"ssa_collective_invalid_group_size:{spec.group_size}")
    derived_plan: Slot[ExplicitPaddingPlan] = EMPTY_SLOT
    if spec.kind == "allreduce":
        out_shape = in_shape
        if spec.padding_plan.present:
            derived_plan = spec.padding_plan
    else:
        rank = len(in_shape)
        if rank < 1 or not -rank <= spec.dim < rank:
            raise ModelingError(f"ssa_collective_invalid_dim:{spec.dim}:rank={rank}")
        axis_idx = spec.dim % rank
        extent = in_shape[axis_idx]
        if spec.kind == "reduce_scatter":
            if spec.padding_plan.present:
                plan = spec.padding_plan.value
                if plan.axis != axis_idx or plan.alignment != spec.group_size or plan.valid_extent != extent:
                    raise ModelingError(
                        f"ssa_reduce_scatter_padding_plan_mismatch:axis={plan.axis}:align={plan.alignment}:valid={plan.valid_extent}:extent={extent}"
                    )
                new_extent = plan.padded_extent // spec.group_size
                derived_plan = Slot.of(plan)
            elif extent % spec.group_size != 0:
                if spec.pad_policy != "explicit_pad":
                    raise ModelingError(f"ssa_reduce_scatter_indivisible:extent={extent}:group={spec.group_size}")
                plan = derive_divisible_padding(extent, spec.group_size, axis=axis_idx)
                new_extent = plan.padded_extent // spec.group_size
                derived_plan = Slot.of(plan)
            else:
                new_extent = extent // spec.group_size
                if spec.pad_policy == "explicit_pad":
                    derived_plan = Slot.of(derive_divisible_padding(extent, spec.group_size, axis=axis_idx))
        elif spec.kind == "allgather":
            new_extent = extent * spec.group_size
            if spec.padding_plan.present:
                plan = spec.padding_plan.value
                if plan.axis != axis_idx or plan.alignment != spec.group_size or plan.padded_extent != new_extent:
                    raise ModelingError(
                        f"ssa_allgather_padding_plan_mismatch:axis={plan.axis}:padded={plan.padded_extent}:out={new_extent}"
                    )
                derived_plan = Slot.of(plan)
            elif spec.valid_extent.present:
                valid = spec.valid_extent.value
                if type(valid) is not int or not 0 <= valid <= new_extent:
                    raise ModelingError(f"ssa_allgather_invalid_valid_extent:{valid}:out={new_extent}")
                derived_plan = Slot.of(ExplicitPaddingPlan(
                    axis=axis_idx, valid_extent=valid, padded_extent=new_extent,
                    pad_after=new_extent - valid, alignment=spec.group_size,
                    local_padded_extent=Slot.of(extent),
                ))
        elif spec.kind == "alltoall":
            new_extent = spec.received_extent.value_or(extent)
            if new_extent < 0:
                raise ModelingError(f"ssa_alltoall_invalid_received_extent:{new_extent}")
        else:
            if not spec.received_extent.present or spec.received_extent.value < 0:
                raise ModelingError("ssa_alltoallv_requires_nonneg_received_extent")
            new_extent = spec.received_extent.value
        out_shape = (*in_shape[:axis_idx], new_extent, *in_shape[axis_idx + 1:])
    layout = TensorLayout.contiguous(out_shape)
    if spec.padded_extent.present:
        rank = len(out_shape)
        if rank < 1 or not -rank <= spec.dim < rank:
            raise ModelingError(f"ssa_collective_invalid_dim:{spec.dim}:rank={rank}")
        axis_idx = spec.dim % rank
        if spec.padded_extent.value < out_shape[axis_idx]:
            raise ModelingError(f"ssa_collective_padded_below_logical:{spec.padded_extent.value}<{out_shape[axis_idx]}")
        storage = (*out_shape[:axis_idx], spec.padded_extent.value, *out_shape[axis_idx + 1:])
        layout = replace(layout, storage_shape=storage)
    if spec.output_layout.present:
        layout = _validate_storage_layout(spec.output_layout.value, out_shape, tag="ssa_collective")
    return (InferredTensor(_DEFAULT_OUTPUT_PORT, in_dtype, layout, padding_plan=derived_plan),)


def infer_quant_outputs(in_shape: tuple[int, ...], spec: DynamicQuantParams) -> tuple[InferredTensor, ...]:
    if len(in_shape) < 1:
        raise ModelingError("ssa_dynamic_quant_requires_at_least_1d_input")
    scale_shape, _ = scale_tensor_shape(in_shape[:-1], in_shape[-1], group=spec.group, pack=spec.pack)
    outputs: list[InferredTensor] = [
        InferredTensor(_PAYLOAD_PORT, spec.payload_dtype, TensorLayout.contiguous(in_shape)),
        InferredTensor(_SCALES_PORT, spec.scale_dtype, TensorLayout.contiguous(scale_shape)),
    ]
    seen = {_PAYLOAD_PORT.value, _SCALES_PORT.value}
    if spec.return_zero_point:
        outputs.append(InferredTensor(_ZERO_POINT_PORT, spec.zero_point_dtype, TensorLayout.contiguous(scale_shape)))
        seen.add(_ZERO_POINT_PORT.value)
    extra = _infer_extra_outputs(spec.extra_outputs, seen, "ssa_dynamic_quant")
    return (*outputs, *extra)


def _infer_norm(inputs: tuple[TensorValue, ...], in_shape: tuple[int, ...], in_dtype: DTypeCode, spec: NormParams) -> tuple[InferredTensor, ...]:
    if spec.kind in {"add_rmsnorm", "add_rmsnorm_bias"} and not spec.has_residual:
        raise ModelingError(f"ssa_norm_residual_required:{spec.kind}")
    if not spec.primary_output.value or (spec.has_residual and spec.primary_output == _RESIDUAL_PORT):
        raise ModelingError(f"ssa_norm_invalid_output_port:{spec.primary_output.value}")
    normed = InferredTensor(spec.primary_output, spec.output_dtype.value_or(in_dtype), TensorLayout.contiguous(in_shape))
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
    outs = _build_vector_semantics(inputs, spec).outputs
    result: list[InferredTensor] = []
    for idx, (_, c) in enumerate(outs):
        layout = TensorLayout.contiguous(c.logical_shape)
        if idx == 0 and spec.output_layout.present:
            layout = _validate_storage_layout(spec.output_layout.value, c.logical_shape, tag="ssa_vector")
        result.append(InferredTensor(PortName(c.port_name), DTypeCode(c.dtype), layout))
    return tuple(result)


def _infer_attention(inputs: tuple[TensorValue, ...], spec: AttentionParams) -> tuple[InferredTensor, ...]:
    query = inputs[0]
    q_shape, q_dtype = query.layout.shape, query.dtype
    if len(q_shape) < 2:
        raise ModelingError(f"ssa_attention_requires_rank_ge_2:{q_shape}")
    attn_geom = (
        spec.attention_contract.value.geometry
        if spec.attention_contract.present
        else spec.attention_spec.value if spec.attention_spec.present else None
    )
    if spec.global_kv_rows.present and spec.global_kv_rows.value < 0:
        raise ModelingError(f"ssa_attention_invalid_global_kv_rows:{spec.global_kv_rows.value}")
    if spec.physical_kv_rows.present and spec.physical_kv_rows.value < 0:
        raise ModelingError(f"ssa_attention_invalid_physical_kv_rows:{spec.physical_kv_rows.value}")
    if (spec.physical_kv_rows.present and len(inputs) >= 2 and inputs[1].layout.shape
            and spec.physical_kv_rows.value < inputs[1].layout.shape[0]):
        raise ModelingError(
            f"ssa_attention_physical_kv_rows_below_logical:{spec.physical_kv_rows.value}<{inputs[1].layout.shape[0]}"
        )
    if spec.kind == "mla_prolog" or (attn_geom is not None and attn_geom.prolog.present):
        if attn_geom is not None and attn_geom.prolog.present:
            prolog = attn_geom.prolog.value
            qkv_width = prolog.q_lora_rank + prolog.kv_lora_rank + prolog.qk_rope_head_dim
            logical_shape: tuple[int, ...] = (q_shape[0], qkv_width)
        else:
            logical_shape = q_shape
    else:
        v_dim = (
            spec.v_head_dim if spec.v_head_dim > 0
            else inputs[2].layout.shape[-1] if len(inputs) >= 3 and inputs[2].layout.shape
            else attn_geom.v_head_dim if attn_geom is not None and attn_geom.v_head_dim > 0
            else spec.semantics.value.v_head_dim if spec.semantics.present and spec.semantics.value.v_head_dim > 0
            else q_shape[-1]
        )
        if v_dim < 0:
            raise ModelingError(f"ssa_attention_invalid_v_head_dim:{v_dim}")
        logical_shape = (*q_shape[:-1], v_dim)
    if spec.output_layout.present:
        out_layout = _validate_storage_layout(spec.output_layout.value, logical_shape, allow_reshape=True, tag="ssa_attention")
    else:
        storage_dims = list(logical_shape)
        if spec.physical_query_rows.present:
            if spec.physical_query_rows.value < logical_shape[0]:
                raise ModelingError(f"ssa_attention_physical_rows_below_logical:{spec.physical_query_rows.value}<{logical_shape[0]}")
            storage_dims[0] = spec.physical_query_rows.value
        if spec.physical_heads.present and len(storage_dims) >= 3:
            if spec.physical_heads.value < logical_shape[-2]:
                raise ModelingError(f"ssa_attention_physical_heads_below_logical:{spec.physical_heads.value}<{logical_shape[-2]}")
            storage_dims[-2] = spec.physical_heads.value
        out_layout = replace(TensorLayout.contiguous(logical_shape), storage_shape=tuple(storage_dims))
    out_dtype = spec.output_dtype.value_or(
        attn_geom.output_dtype if attn_geom is not None else q_dtype,
    )
    primary = InferredTensor(_DEFAULT_OUTPUT_PORT, out_dtype, out_layout)
    outs: list[InferredTensor] = [primary]
    seen = {_DEFAULT_OUTPUT_PORT.value}
    if spec.return_lse:
        outs.append(InferredTensor(_LSE_PORT, spec.lse_dtype, TensorLayout.contiguous(out_layout.shape[:-1])))
        seen.add(_LSE_PORT.value)
    extra = _infer_extra_outputs(spec.extra_outputs, seen, "ssa_attention")
    return (*outs, *extra)


def _infer_sparse_indexer(spec: SparseIndexerParams) -> tuple[InferredTensor, ...]:
    idx = spec.spec
    if idx.query_tokens < 0 or idx.scanned_rows < 0 or idx.index_heads < 1 or idx.index_dim < 1 or idx.topk_items < 0:
        raise ModelingError("ssa_sparse_indexer_invalid_spec")
    head_major = spec.msa_head_major
    if idx.fused_topk:
        if head_major:
            msa_heads = 1 if (spec.output_layout.present and len(spec.output_layout.value.shape) == 3 and spec.output_layout.value.shape[0] == 1) else idx.index_heads
            logical_shape: tuple[int, ...] = (msa_heads, idx.query_tokens, idx.topk_items)
        else:
            logical_shape = (idx.query_tokens, idx.topk_items)
        primary_port = _SPARSE_INDICES_PORT
    else:
        if head_major:
            blk = max(1, idx.block_size)
            score_items = math.ceil(idx.scanned_rows / blk)
            msa_heads = 1 if (spec.output_layout.present and len(spec.output_layout.value.shape) == 3 and spec.output_layout.value.shape[0] == 1) else idx.index_heads
            logical_shape = (msa_heads, idx.query_tokens, score_items)
        else:
            logical_shape = (idx.scanned_rows, idx.index_heads, idx.index_dim)
        primary_port = _SCORES_PORT
    out_layout = (
        _validate_storage_layout(spec.output_layout.value, logical_shape, tag="ssa_sparse_indexer")
        if spec.output_layout.present
        else TensorLayout.contiguous(logical_shape)
    )
    out_dtype = spec.output_dtype.value_or(idx.output_dtype)
    values_port = _SPARSE_VALUES_PORT
    if spec.output_ports.present:
        if not spec.return_values:
            raise ModelingError("ssa_sparse_indexer_output_pair_requires_values")
        primary_port, values_port = spec.output_ports.value
        if primary_port == values_port:
            raise ModelingError(f"ssa_sparse_indexer_duplicate_output_port:{primary_port.value}")
    primary = InferredTensor(primary_port, out_dtype, out_layout)
    if not spec.return_values:
        return (primary,)
    return (primary, InferredTensor(values_port, spec.values_dtype, TensorLayout.contiguous(out_layout.shape)))


def _infer_attention_metadata(spec: AttentionMetadataParams) -> tuple[InferredTensor, ...]:
    outputs = spec.metadata_call.outputs
    if not outputs:
        raise ModelingError("ssa_attention_metadata_requires_declared_outputs")
    inferred: list[InferredTensor] = []
    seen: set[str] = set()
    for geom in outputs:
        if not geom.dtype.present or not geom.shape.present:
            raise ModelingError(f"ssa_attention_metadata_output_incomplete:{geom.port.value}")
        if geom.port.value in seen:
            raise ModelingError(f"ssa_attention_metadata_duplicate_port:{geom.port.value}")
        seen.add(geom.port.value)
        inferred.append(InferredTensor(geom.port, geom.dtype.value, _layout_from_geometry(geom, "ssa_attention_metadata")))
    return tuple(inferred)


def _infer_cache_store(primary: TensorValue, spec: CacheStoreParams) -> tuple[InferredTensor, ...]:
    if spec.compressed_planes:
        if len(primary.layout.shape) < 1:
            raise ModelingError("ssa_cache_store_compressed_requires_rank_ge_1")
        leading = primary.layout.shape[:1]
        outs: list[InferredTensor] = []
        seen: set[str] = set()
        for plane in spec.compressed_planes:
            trailing = _validate_nonneg_shape(plane.trailing_dims, "ssa_cache_store_plane")
            if not trailing:
                raise ModelingError(f"ssa_cache_store_plane_empty_trailing:{plane.port.value}")
            if plane.port.value in seen:
                raise ModelingError(f"ssa_cache_store_duplicate_output_port:{plane.port.value}")
            seen.add(plane.port.value)
            plane_shape = (*leading, *trailing)
            outs.append(InferredTensor(plane.port, plane.dtype, TensorLayout.contiguous(plane_shape)))
            if plane.scale_port.present:
                if not plane.scale_dtype.present:
                    raise ModelingError(f"ssa_cache_store_plane_missing_scale_dtype:{plane.scale_port.value.value}")
                sp = plane.scale_port.value
                if sp.value in seen:
                    raise ModelingError(f"ssa_cache_store_duplicate_output_port:{sp.value}")
                seen.add(sp.value)
                scale_shape, _ = scale_tensor_shape(
                    plane_shape[:-1], plane_shape[-1], group=plane.scale_group_size, pack=plane.scale_pack,
                )
                outs.append(InferredTensor(sp, plane.scale_dtype.value, TensorLayout.contiguous(scale_shape)))
        extra = _infer_extra_outputs(spec.extra_outputs, seen, "ssa_cache_store")
        return (*outs, *extra)
    if not spec.emit_output:
        return _infer_extra_outputs(spec.extra_outputs, set(), "ssa_cache_store")
    out_dtype = spec.output_dtype.value_or(
        spec.cache_format.value.dtype if spec.cache_format.present else primary.dtype,
    )
    layout = TensorLayout.contiguous(primary.layout.shape)
    if _is_padded_contiguous(primary):
        layout = _validate_storage_layout(replace(layout, storage_shape=primary.layout.storage_shape), primary.layout.shape, tag="ssa_cache_store")
    primary_out = InferredTensor(_DEFAULT_OUTPUT_PORT, out_dtype, layout)
    extra = _infer_extra_outputs(spec.extra_outputs, {_DEFAULT_OUTPUT_PORT.value}, "ssa_cache_store")
    return (primary_out, *extra)


def _infer_rotary(inputs: tuple[TensorValue, ...], spec: RotaryParams) -> tuple[InferredTensor, ...]:
    primary = inputs[0]
    in_shape = primary.layout.shape
    if len(in_shape) < 1:
        raise ModelingError("ssa_rotary_requires_rank_ge_1")
    if spec.mode == "sincos_table":
        tokens = in_shape[0]
        rope_dim = spec.rope_dim if spec.rope_dim > 0 else (in_shape[-1] if len(in_shape) >= 2 else 0)
        if rope_dim < 1:
            raise ModelingError(f"ssa_rotary_invalid_rope_dim:{rope_dim}")
        cos_dt = spec.cos_dtype.value_or(spec.output_dtype.value_or(primary.dtype))
        sin_dt = spec.sin_dtype.value_or(spec.output_dtype.value_or(primary.dtype))
        cos_geom = rotary_sincos_four_layer_geometry(tokens=tokens, rope_dim=rope_dim, dtype=cos_dt)
        sin_geom = rotary_sincos_four_layer_geometry(tokens=tokens, rope_dim=rope_dim, dtype=sin_dt)
        outs = [
            InferredTensor(_COS_PORT, cos_dt, TensorLayout.contiguous((tokens, rope_dim)), four_layer_geometry=Slot.of(cos_geom)),
            InferredTensor(_SIN_PORT, sin_dt, TensorLayout.contiguous((tokens, rope_dim)), four_layer_geometry=Slot.of(sin_geom)),
        ]
        extra = _infer_extra_outputs(spec.extra_outputs, {_COS_PORT.value, _SIN_PORT.value}, "ssa_rotary")
        return (*outs, *extra)
    q_dt = spec.output_dtype.value_or(primary.dtype)
    outs = [InferredTensor(_Q_EMBED_PORT, q_dt, TensorLayout.contiguous(in_shape))]
    seen = {_Q_EMBED_PORT.value}
    if len(inputs) >= 2:
        k_val = inputs[1]
        k_dt = spec.output_dtype.value_or(k_val.dtype)
        outs.append(InferredTensor(_K_EMBED_PORT, k_dt, TensorLayout.contiguous(k_val.layout.shape)))
        seen.add(_K_EMBED_PORT.value)
    extra = _infer_extra_outputs(spec.extra_outputs, seen, "ssa_rotary")
    return (*outs, *extra)


def _infer_fill(spec: FillParams) -> tuple[InferredTensor, ...]:
    shape = _validate_nonneg_shape(spec.target_shape, "ssa_fill")
    if spec.inplace:
        return ()
    return (InferredTensor(_DEFAULT_OUTPUT_PORT, spec.dtype, TensorLayout.contiguous(shape)),)


def _infer_moe_transport(primary: TensorValue, spec: MoeTransportParams) -> tuple[InferredTensor, ...]:
    in_shape, in_dtype = primary.layout.shape, primary.dtype
    if spec.world_size < 1 or len(in_shape) < 1:
        raise ModelingError("ssa_moe_transport_invalid_geometry")
    out_rows = spec.output_rows.value_or(in_shape[0])
    if out_rows < 0:
        raise ModelingError(f"ssa_moe_transport_invalid_output_rows:{out_rows}")
    logical_shape = (out_rows, *in_shape[1:])
    layout = TensorLayout.contiguous(logical_shape)
    if spec.capacity_rows.present:
        if spec.capacity_rows.value < out_rows:
            raise ModelingError(f"ssa_moe_transport_capacity_below_logical:{spec.capacity_rows.value}<{out_rows}")
        layout = replace(layout, storage_shape=(spec.capacity_rows.value, *in_shape[1:]))
    if spec.output_layout.present:
        layout = _validate_storage_layout(spec.output_layout.value, logical_shape, tag="ssa_moe_transport")
    out_dtype = spec.output_dtype.value_or(in_dtype)
    primary_out = InferredTensor(_DEFAULT_OUTPUT_PORT, out_dtype, layout)
    extra = _infer_extra_outputs(spec.extra_outputs, {_DEFAULT_OUTPUT_PORT.value}, "ssa_moe_transport")
    return (primary_out, *extra)


def _infer_moe_routing(primary: TensorValue, spec: MoeRoutingParams) -> tuple[InferredTensor, ...]:
    in_shape, in_dtype = primary.layout.shape, primary.dtype
    if len(in_shape) < 1:
        raise ModelingError("ssa_moe_routing_requires_at_least_1d_input")
    if spec.output_width.present:
        if spec.output_width.value < 0:
            raise ModelingError(f"ssa_moe_routing_invalid_output_width:{spec.output_width.value}")
        logical_shape = (*in_shape[:-1], spec.output_width.value)
    elif spec.routing_spec.present and spec.kind in {"moe_gating_topk", "topk"} and len(in_shape) >= 2:
        logical_shape = (*in_shape[:-1], spec.routing_spec.value.top_k)
    else:
        logical_shape = in_shape
    out_dtype = spec.output_dtype.value_or(
        spec.routing_spec.value.output_dtype if spec.routing_spec.present else in_dtype,
    )
    primary_out = InferredTensor(spec.primary_output, out_dtype, TensorLayout.contiguous(logical_shape))
    extra = _infer_extra_outputs(spec.extra_outputs, {spec.primary_output.value}, "ssa_moe_routing")
    return (primary_out, *extra)


def _infer_recurrent(primary: TensorValue, spec: RecurrentParams) -> tuple[InferredTensor, ...]:
    in_shape, in_dtype = primary.layout.shape, primary.dtype
    if len(in_shape) < 1:
        raise ModelingError("ssa_recurrent_requires_at_least_1d_input")
    rec_spec = spec.recurrent_spec.value if spec.recurrent_spec.present else None
    if spec.kind == "gdn_gating":
        logical_shape = in_shape
    elif spec.kind == "recurrent_scan" and rec_spec is not None and rec_spec.gdn.present:
        gdn = rec_spec.gdn.value
        tokens = sum(rec_spec.lengths) if rec_spec.lengths else in_shape[0]
        logical_shape = (tokens, gdn.hv, gdn.dv)
    elif spec.kind == "recurrent_scan" and rec_spec is not None and rec_spec.kda.present:
        kda = rec_spec.kda.value
        tokens = sum(rec_spec.lengths) if rec_spec.lengths else in_shape[0]
        logical_shape = (tokens, kda.heads, kda.dv)
    else:
        logical_shape = in_shape
    out_layout = (
        _validate_storage_layout(spec.output_layout.value, logical_shape, allow_reshape=True, tag="ssa_recurrent")
        if spec.output_layout.present
        else TensorLayout.contiguous(logical_shape)
    )
    out_dtype = spec.output_dtype.value_or(in_dtype)
    ports = spec.output_ports if spec.output_ports else (_GDN_DEFAULT_GATING_PORTS if spec.kind == "gdn_gating" else (_DEFAULT_OUTPUT_PORT,))
    if len({p.value for p in ports}) != len(ports):
        raise ModelingError("ssa_recurrent_duplicate_output_ports")
    primary_outs = tuple(InferredTensor(port, out_dtype, out_layout) for port in ports)
    extra = _infer_extra_outputs(spec.extra_outputs, {p.value for p in ports}, "ssa_recurrent")
    return (*primary_outs, *extra)


def _infer_native_vector(inputs: tuple[TensorValue, ...], spec: NativeVectorParams) -> tuple[InferredTensor, ...]:
    call = spec.native_call.value if spec.native_call.present else None
    if call is not None and call.outputs and call.outputs[0].shape.present:
        first_geom = call.outputs[0]
        base_layout = _layout_from_geometry(first_geom, "ssa_native_vector")
        out_layout = (
            _validate_storage_layout(spec.output_layout.value, base_layout.shape, allow_reshape=True, tag="ssa_native_vector")
            if spec.output_layout.present
            else base_layout
        )
        default_dt = inputs[0].dtype if inputs else DTypeCode.BF16
        out_dtype = spec.output_dtype.value_or(first_geom.dtype.value_or(default_dt))
        primaries: list[InferredTensor] = [InferredTensor(first_geom.port, out_dtype, out_layout)]
        seen = {first_geom.port.value}
        for geom in call.outputs[1:]:
            if not geom.dtype.present or not geom.shape.present:
                raise ModelingError(f"ssa_native_vector_declared_output_incomplete:{geom.port.value}")
            if geom.port.value in seen:
                raise ModelingError(f"ssa_native_vector_duplicate_output_port:{geom.port.value}")
            seen.add(geom.port.value)
            primaries.append(InferredTensor(geom.port, geom.dtype.value, _layout_from_geometry(geom, "ssa_native_vector")))
        extra = _infer_extra_outputs(spec.extra_outputs, seen, "ssa_native_vector")
        return (*primaries, *extra)
    if not inputs:
        raise ModelingError("ssa_native_vector_requires_input_or_declared_native_outputs")
    in_shape, in_dtype = inputs[0].layout.shape, inputs[0].dtype
    if spec.reduce_axes:
        rank = len(in_shape)
        if any(not -rank <= ax < rank for ax in spec.reduce_axes):
            raise ModelingError(f"ssa_native_vector_invalid_reduce_axes:{spec.reduce_axes}:rank={rank}")
        norm_axes = {ax % rank for ax in spec.reduce_axes}
        logical_shape = tuple(dim for idx, dim in enumerate(in_shape) if idx not in norm_axes)
    else:
        logical_shape = in_shape
    out_layout = (
        _validate_storage_layout(spec.output_layout.value, logical_shape, allow_reshape=True, tag="ssa_native_vector")
        if spec.output_layout.present
        else TensorLayout.contiguous(logical_shape)
    )
    out_dtype = spec.output_dtype.value_or(in_dtype)
    primary_out = InferredTensor(_DEFAULT_OUTPUT_PORT, out_dtype, out_layout)
    extra = _infer_extra_outputs(spec.extra_outputs, {_DEFAULT_OUTPUT_PORT.value}, "ssa_native_vector")
    return (primary_out, *extra)


def infer_outputs(inputs: tuple[TensorValue, ...], params: SsaPrimitiveParams) -> tuple[InferredTensor, ...]:
    """Pure shape, dtype, scale, and layout transfer rules for all SSA primitives."""
    match params:
        case VectorSsaParams():
            return _infer_vector(inputs, params)
        case AttentionMetadataParams():
            return _infer_attention_metadata(params)
        case NativeVectorParams():
            return _infer_native_vector(inputs, params)
        case FillParams():
            return _infer_fill(params)
        case SyncBarrierParams() | CrossStreamEventParams() | StateTransactionParams():
            return ()
        case _:
            pass
    if not inputs:
        raise ModelingError("ssa_infer_outputs_requires_input")
    primary = inputs[0]
    in_shape, in_dtype = primary.layout.shape, primary.dtype
    match params:
        case MatmulParams():
            return _infer_matmul(primary, params)
        case GroupedMatmulParams():
            return _infer_grouped_matmul(primary, params)
        case CollectiveParams():
            return _infer_collective(in_shape, in_dtype, params)
        case DynamicQuantParams():
            return infer_quant_outputs(in_shape, params)
        case NormParams():
            return _infer_norm(inputs, in_shape, in_dtype, params)
        case NarrowParams():
            return _infer_narrow(primary, in_dtype, params)
        case PermuteParams():
            return _infer_permute(primary, in_dtype, params)
        case ReshapeParams():
            return _infer_reshape(primary, in_dtype, params)
        case AttentionParams():
            return _infer_attention(inputs, params)
        case SparseIndexerParams():
            return _infer_sparse_indexer(params)
        case CacheStoreParams():
            return _infer_cache_store(primary, params)
        case MoeTransportParams():
            return _infer_moe_transport(primary, params)
        case MoeRoutingParams():
            return _infer_moe_routing(primary, params)
        case RecurrentParams():
            return _infer_recurrent(primary, params)
        case RotaryParams():
            return _infer_rotary(inputs, params)
