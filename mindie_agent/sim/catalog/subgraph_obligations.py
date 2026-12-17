# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Extract owner-qualified demand without reading physical work or scale counts."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from enum import StrEnum
from math import ceil, prod
from types import MappingProxyType
from typing import Literal

from mindie_agent.contracts.abi_registry.hccl_mc2 import (
    DISPATCH_FFN_COMBINE,
    DISPATCH_FFN_COMBINE_BF16,
    DISPATCH_FFN_COMBINE_W4A8,
)
from mindie_agent.contracts.abi_registry.symbols import CANN_ENTRY_PREFIX
from mindie_agent.sim.ir import leaf_specs
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    ModelingError,
    OccurrenceKey,
    PortName,
    domain_id_text,
    parse_dtype_code,
)
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.graph_rewriter import PortRef
from mindie_agent.sim.ir.leaf_specs import (
    MatrixKernelSpec,
    MoeDispatchKernelSpec,
    MoeRoutingKernelSpec,
    RotaryParams,
    SpecializedVectorAbi,
)
from mindie_agent.sim.ir.logical_graph import LogicalModelGraph, LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations, RegionAddressRun
from mindie_agent.sim.ir.op_semantics import (
    NormPointwiseSemantics,
    RotaryPositionalSemantics,
    VectorSemantics,
)
from mindie_agent.sim.ir.physical_plan import (
    PhysicalKernelOp,
    ScaleFormat,
    implicit_weight_scale_demand,
    invocation_tensor_scale_demand,
    is_dequant_swiglu,
    is_shared_dequant_swiglu,
    shared_dequant_swiglu_work,
    vector_semantic_work,
)
from mindie_agent.sim.ir.subgraph_conservation import (
    CUBE_WORK_KINDS,
    MATRIX_WORK_KINDS,
    PrecisionTransition,
    SemanticWorkItem,
    SemanticWorkKind,
    SubgraphDemandEntry,
    SubgraphDemandLedger,
    SubgraphScaleDemand,
    active_group_scale_runs,
    projection_scale_bytes,
    tensor_address_runs,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot

from .checkpoint_reader import bits_per_elem
from .projection_roles import LinearRole

_MATRIX_FAMILIES = frozenset({"gemm", "matmul", "batch_matmul", "matrix", "grouped_gemm", "grouped_moe", "mx_quant_matrix", "logits", "router", "matmul_reduce_scatter", "all_gather_matmul"})
_GROUPED_MATRIX_FAMILIES = frozenset({"grouped_gemm", "grouped_moe"})
_ATTENTION_FAMILIES = frozenset({"attention", "gqa", "qf", "mla", "paged_mla", "flash_mla", "sharedkv", "mqsmla", "dsa_sparse_mla", "compressed_attention", "paired_mla_attention_analytic"})
_INDEXER_FAMILIES = frozenset({"indexer", "sparse_indexer", "lightning_indexer", "pooled_indexer"})
_REDUCTION_FAMILIES = frozenset({"softmax", "attention_merge", "dcp_logsumexp_attention_update"})
_SFU_FAMILIES = frozenset({"sigmoid", "gelu", "gelu_tanh", "exp", "tanh"})
_SORT_FAMILIES = frozenset({"topk", "sampling", "rejection_sampler", "moe_gating_topk", "moe_gating_topk_hash"})
_NORM_FAMILIES = frozenset({"rmsnorm", "add_rmsnorm", SpecializedVectorAbi.UNIT_OFFSET_RMS, "layernorm"})
_FUSED_NORM_QUANT = frozenset({"rmsnorm_quant", "add_rmsnorm_quant"})
_CACHE_WORK_FAMILIES = frozenset({"cache_store", "kv_store", "scatter_pa_kv_cache", "kv_cache_write", "kv_compress", "kv_compress_epilog", "indexer_quant_cache"})
_PRECISION_FAMILIES = frozenset({"cast", "quantize", "dequantize", "rmsnorm_quant", "add_rmsnorm_quant", "swiglu_quant", "dequant_swiglu_quant"})
_PACKED_SCALE_FORMATS = frozenset({"e8m0", "fp8_e8m0", "ue8m0"})
_ARCH22_DISPATCH_FFN_SYMBOLS = frozenset({Slot.of(SymbolName(DISPATCH_FFN_COMBINE)), Slot.of(SymbolName(DISPATCH_FFN_COMBINE_BF16)), Slot.of(SymbolName(DISPATCH_FFN_COMBINE_W4A8))})
_SPLIT_QKV_SYMBOLS = frozenset({"split_qkv_rmsnorm_mrope_kernel", "split_qkv_rmsnorm_rope_kernel", "split_qkv_rmsnorm_rope_simt_kernel"})
_SPLIT_QKV_ROPE_IMPLS = frozenset({"split_qkv_rmsnorm_mrope_fused", "split_qkv_rmsnorm_rope_fused"})
_EMBEDDING_ROLES = frozenset({Slot.of("vocab"), Slot.of("markov")})
_RIGHT_PAD_VIEW: Literal["right_padding_then_shard_view"] = "right_padding_then_shard_view"
_MX_SCALE_GROUP = 32
_MX_SCALE_PACK = 2
_BITS_PER_BYTE = 8
_BYTE_ROUND_UP = _BITS_PER_BYTE - 1
_MATRIX_RANK = 3
_PAIR_RANK = 2


def _node_family(node: LogicalOpNode) -> str:
    return node.semantic_kind


def _node_dtype(node: LogicalOpNode) -> str:
    if node.logical_outputs:
        return node.logical_outputs[0].dtype.value
    if node.quant.output_dtype.present:
        return node.quant.output_dtype.value.value
    return node.quant.output_format.value if node.quant.output_format.present else (node.logical_inputs[0].dtype.value if node.logical_inputs else "")


def _node_shape(node: LogicalOpNode) -> tuple[int, ...]:
    if node.logical_outputs and node.logical_outputs[0].shape:
        return node.logical_outputs[0].shape
    if node.ports.tensor_outputs and node.ports.tensor_outputs[0].shape.present:
        return node.ports.tensor_outputs[0].shape.value
    if node.ports.output_layout.present and node.ports.output_layout.value.shape.present:
        return node.ports.output_layout.value.shape.value
    if node.ports.output_shape.present:
        return node.ports.output_shape.value
    if node.logical_inputs and node.logical_inputs[0].shape:
        return node.logical_inputs[0].shape
    return node.ports.tensor_inputs[0].shape.value if node.ports.tensor_inputs and node.ports.tensor_inputs[0].shape.present else node.ports.input_shape.value_or(())


def _node_input_shape(node: LogicalOpNode) -> tuple[int, ...]:
    pts, src = node.ports.tensor_inputs, node.ports.source_layout
    if pts and pts[0].shape.present:
        return pts[0].shape.value
    if src.present and src.value.shape.present:
        return src.value.shape.value
    return node.ports.input_shape.value if node.ports.input_shape.present else (node.logical_inputs[0].shape if node.logical_inputs else ())


def _node_matrix_shape(node: LogicalOpNode) -> tuple[int, ...]:
    if node.execution.matrix.present and node.execution.matrix.value.matrix_shape.present:
        return node.execution.matrix.value.matrix_shape.value
    if node.logical_attrs.matrix_geometry.present:
        geo = node.logical_attrs.matrix_geometry.value
        return (geo.m, geo.n, geo.k)
    out_shape, in_shape = _node_shape(node), _node_input_shape(node)
    return (out_shape[0], out_shape[1], in_shape[-1]) if len(out_shape) == _PAIR_RANK and len(in_shape) >= _PAIR_RANK else ()


def _node_contraction_source_id(node: LogicalOpNode) -> str:
    fusion = node.execution.fusion
    typed = fusion.fusion_boundary if fusion.fusion_boundary.present else fusion.transform_boundary
    if typed.present and typed.value.replaced_occurrences:
        return tuple(dict.fromkeys(typed.value.replaced_occurrences, False))[-1]
    return tuple(dict.fromkeys(fusion.fusion_semantic_ids, False))[-1] if fusion.fusion_semantic_ids else node.op_id


def _is_split_qkv_rope_node(node: LogicalOpNode) -> bool:
    lowering = node.execution.lowering
    native_impl, boundary = lowering.native_implementation, node.execution.fusion.fusion_boundary
    return (
        (lowering.native_kind.present and lowering.native_kind.value.value in _SPLIT_QKV_SYMBOLS)
        or (native_impl.present and native_impl.value.abi_id.value_or("") in _SPLIT_QKV_SYMBOLS)
        or (boundary.present and boundary.value.implementation.text_or("") in _SPLIT_QKV_ROPE_IMPLS)
        or any(kind.value in _SPLIT_QKV_SYMBOLS for kind in lowering.native_kinds)
    )


def _is_dynamic_quantize_node(node: LogicalOpNode, src_family: str) -> bool:
    return (
        src_family == "quantize" and node.quant.activation_group_size.present
        and "swiglu" not in node.execution.fusion.member_recipes and "situ" not in node.execution.fusion.member_recipes
        and (node.quant.activation_scale_format.present or node.ports.primary_output == Slot.of(PortName("payload")) or any(o.name.rsplit(".", 1)[-1] == "activation_scales" for o in node.logical_outputs))
    )


def _published_tensor(
    node: LogicalOpNode, port: PortName, shape: tuple[int, ...], exit_id: str,
) -> TensorSpec:
    local = port.value.removeprefix(f"{node.op_id}.")
    names = {local, f"{node.op_id}.{local}"}
    matches = tuple(output for output in node.logical_outputs if output.name in names)
    if not local or len(matches) != 1:
        raise ModelingError(f"source_exit_port_not_unique:{exit_id}:{node.op_id}:{port.value}:{len(matches)}")
    output = matches[0]
    size = (prod(shape) * bits_per_elem(output.dtype) + _BYTE_ROUND_UP) // _BITS_PER_BYTE
    if output.shape != shape or output.logical_bytes != size:
        raise ModelingError(f"source_exit_geometry_mismatch:{exit_id}:{node.op_id}:{port.value}:{output.shape}:{shape}")
    return output


def resolve_hidden_exit_publication(
    nodes: Sequence[LogicalOpNode], source: PortRef, *, stage: int, dtype: DTypeCode,
    exit_shape: tuple[int, ...], exit_id: str,
) -> tuple[int, TensorSpec]:
    """Validate a producer-owned residual port against independently derived catalog geometry."""
    matches = [(i, n) for i, n in enumerate(nodes) if n.op_id == source.op_id.value]
    if len(matches) != 1:
        raise ModelingError(f"source_hidden_exit_producer_not_unique:{exit_id}:{source.op_id.value}:{len(matches)}")
    index, node = matches[0]
    if node.role == "draft" or node.stage != stage:
        raise ModelingError(f"source_hidden_exit_owner_mismatch:{exit_id}:{node.op_id}:{node.role}:{node.stage}")
    output = _published_tensor(node, source.port, exit_shape, exit_id)
    if output.dtype != dtype:
        raise ModelingError(f"source_hidden_exit_dtype_mismatch:{exit_id}:{node.op_id}:{output.dtype}:{dtype}")
    return index, output


def select_component_exit_publication(
    nodes: Sequence[LogicalOpNode], exit_port: PortName, exit_shape: tuple[int, ...], *, draft: bool, exit_id: str,
) -> tuple[int, TensorSpec]:
    """Resolve a declared component exit. Geometry validates the port after selection."""
    if exit_port.value == "logits":
        role, publication = ("draft_logits" if draft else "logits"), None
        for index, node in enumerate(nodes):
            if (node.role == "draft") != draft or not node.is_component_exit:
                continue
            attrs = node.logical_attrs
            projection = domain_id_text(attrs.projection_role)
            if not projection and node.semantic_kind in {"logits", "allgather"}:
                projection = domain_id_text(attrs.linear_role)
                if node.semantic_kind == "logits" and projection == (LinearRole.DRAFT_HEAD if draft else LinearRole.LM_HEAD):
                    projection = role
            if projection != role:
                continue
            views = tuple(view for view in attrs.source_views if view.port == exit_port)
            outputs = tuple(o for o in node.logical_outputs if o.name in {exit_port.value, f"{node.op_id}.{exit_port.value}"})
            if len(views) != 1 or len(outputs) != 1 or not _matches_logits_exit_box(views[0], outputs[0], exit_shape):
                raise ModelingError(f"source_logits_exit_box_mismatch:{exit_id}:{node.op_id}")
            if publication is not None:
                raise ModelingError(f"source_logits_exit_duplicate:{exit_id}:{publication[0]}:{node.op_id}")
            publication = index, outputs[0]
        if publication is None:
            raise ModelingError(f"source_logits_exit_missing:{exit_id}:{role}")
        return publication
    declared = [
        (i, n) for i, n in enumerate(nodes)
        if (n.role == "draft") == draft and n.is_component_exit and not n.published_call_output_port.present
    ]
    if len(declared) != 1:
        raise ModelingError(f"source_component_exit_not_unique:{exit_id}:{exit_port.value}:{len(declared)}")
    index, node = declared[0]
    port = PortName(node.logical_outputs[0].name) if len(node.logical_outputs) == 1 else exit_port
    return index, _published_tensor(node, port, exit_shape, exit_id)


def _matches_logits_exit_box(view: TensorGeometry, output: TensorSpec, shape: tuple[int, ...]) -> bool:
    if len(shape) != _PAIR_RANK or view.shape.value_or(()) != shape or output.shape != shape or not view.layout.present:
        return False
    layout = view.layout.value
    storage = layout.storage_shape.value_or(())
    if len(storage) != _PAIR_RANK:
        return False
    rows, vocab = shape
    storage_rows, storage_vocab = storage
    return (
        0 <= rows <= storage_rows and 0 < vocab <= storage_vocab and view.dtype.text_or("") == output.dtype
        and layout.shape.value_or(()) == shape and layout.strides == (storage_vocab, 1) and layout.offset == 0
        and layout.storage_elements.value_or(prod(storage)) == prod(storage)
        and output.logical_bytes == (rows * vocab * bits_per_elem(output.dtype) + _BYTE_ROUND_UP) // _BITS_PER_BYTE
    )


def _operand_box(name: str, shape: tuple[int, ...], views: Sequence[TensorGeometry]) -> tuple[tuple[tuple[int, int], ...], tuple[int, ...]]:
    for view in views:
        if view.port.value != name or not view.layout.present:
            continue
        layout = view.layout.value
        full_shape = layout.storage_shape.value_or(())
        if not full_shape or len(full_shape) != len(shape) or min(full_shape) <= 0:
            continue
        strides = tuple(prod(full_shape[i + 1:]) for i in range(len(shape)))
        if (layout.strides and layout.strides != strides) or not 0 <= layout.offset < prod(full_shape):
            continue
        starts = tuple(layout.offset // stride % extent for stride, extent in zip(strides, full_shape, strict=True))
        bounds = tuple((start, start + extent) for start, extent in zip(starts, shape, strict=True))
        if all(end <= extent for (_, end), extent in zip(bounds, full_shape, strict=True)):
            return bounds, full_shape
    return (), ()


def _attention_work_node(node: LogicalOpNode) -> tuple[int | None, int, int, int]:
    attention, local = node.execution.attention, _node_shape(node)
    call, traffic = attention.attention_contract, attention.attention_traffic_plan
    geometry = call.value.geometry if call.present else None
    pairs = attention.local_pairs if attention.local_pairs.present else traffic.value.local_pairs if traffic.present else attention.attention_score_pairs
    q_port = next((p.shape.value for p in node.ports.tensor_inputs if p.shape.present and p.port.value in {"q", "query"}), ()) or next((t.shape for t in node.logical_inputs if t.shape and t.name.rsplit(".", 1)[-1] in {"q", "query"}), ())
    out_port = node.ports.tensor_outputs[0].shape.value if node.ports.tensor_outputs and node.ports.tensor_outputs[0].shape.present else (node.logical_outputs[0].shape if node.logical_outputs else ())
    heads = attention.heads.value_or(geometry.num_q_heads if geometry is not None else local[2] if len(local) >= 4 else q_port[-2] if len(q_port) >= _MATRIX_RANK else out_port[-2] if len(out_port) >= _MATRIX_RANK else 0)
    qk = attention.head_dim.value_or(geometry.head_dim if geometry is not None else local[3] if len(local) >= 4 else q_port[-1] if q_port else 0)
    pv = attention.v_head_dim.value_or(attention.value_head_dim.value_or(geometry.v_head_dim if geometry is not None else local[4] if len(local) >= 5 else out_port[-1] if out_port else qk))
    if geometry is not None:
        qk, pv = geometry.arithmetic_widths()
    elif attention.kv_lora_rank.present and attention.rotary_dim.present and not attention.unabsorbed_mla_prefill.value_or(False):
        pv, qk = attention.kv_lora_rank.value, attention.kv_lora_rank.value + attention.rotary_dim.value
    pair_count = pairs.value if pairs.present else geometry.visible_pairs() if geometry is not None else None
    rw = node.execution.lowering.resource_work
    has_flops = rw.present and any(f > 0 for _, f in rw.value.aic_flops)
    if pair_count is None and attention.sequences and not has_flops:
        pair_count = sum(leaf_specs.visible_sequence_pairs(seq.query, seq.context, causal=not attention.noncausal.value_or(False), limit=attention.sel_topk.value_or(0) or seq.context) for seq in attention.sequences)
    return pair_count if heads > 0 else None, heads, qk, pv


def _attention_work(source: LogicalOpNode) -> tuple[int | None, int, int, int]:
    return _attention_work_node(source)


def _node_group_rows(node: LogicalOpNode) -> tuple[int, ...]:
    if rows := node.execution.lowering.matrix_group_rows or node.sharding.group_rows:
        return rows
    if (matrix := node.execution.matrix).present:
        decl = matrix.value
        grouped_rows = decl.grouped.value.group_rows if decl.grouped.present else ()
        if rows := grouped_rows or decl.expert_rows.value_or(()) or decl.rows_by_expert.value_or(()):
            return rows
    routing = node.execution.moe.routing_realization
    return routing.value.per_expert_token_counts if routing.present else ()


def _node_matrix_flops(node: LogicalOpNode, family: str) -> float:
    rw = node.execution.lowering.resource_work
    if rw.present and (aic := sum(f for _, f in rw.value.aic_flops)) > 0:
        return aic
    mega = node.execution.moe.megamoe_geometry
    if mega.present:
        shape, lowering = _node_shape(node), node.execution.lowering
        mode_one = lowering.aclnn_symbol in _ARCH22_DISPATCH_FFN_SYMBOLS or mega.value.base.effective_enable_fused_mc2 == Slot.of(1) or mega.value.base.physical_rows.present
        return mega.value.projection_flops(mega.value.base.width.value_or(shape[-1] if shape else 0), ungated=node.execution.pointwise.activation.text_or("") in {"gelu", "gelu_tanh"}, mode_one=mode_one)
    src_family = _node_family(node)
    if family == "dequant_swiglu_quant" or src_family == "dequant_swiglu_quant":
        return 0.0
    if family == "mla_prolog":
        return sum(phase.flops.value_or(0.0) for phase in node.execution.fusion.fusion_phases)
    mshape = _node_matrix_shape(node)
    if len(mshape) == _MATRIX_RANK and (family in _MATRIX_FAMILIES or family.endswith("_projection") or node.execution.lowering.program_kind.text_or("") == "matmul"):
        rows, cols, reduction = mshape
        group_rows = _node_group_rows(node)
        routed_rows = float(sum(group_rows) if group_rows else rows)
        if not group_rows and family in _GROUPED_MATRIX_FAMILIES:
            routed_rows = node.execution.token_work.expected_rows.value_or(routed_rows)
        return 2 * routed_rows * cols * reduction
    return 0.0


def _normalization_work_node(node: LogicalOpNode) -> tuple[int, int, int] | None:
    if _is_split_qkv_rope_node(node):
        attention = node.execution.attention
        head = attention.head_dim.value_or(attention.rotary_dim.value_or(0))
        rotary_width = attention.rotary_dim.value_or(head)
        qk = {p.port.value: p.shape.value for p in node.ports.tensor_outputs if p.shape.present} or {t.name.rsplit(".", 1)[-1]: t.shape for t in node.logical_outputs if t.shape}
        if head <= 0 or not 0 < rotary_width <= head or not qk.get("query") or not qk.get("key"):
            return None
        heads, remaining = divmod(prod(qk["query"][1:]) + prod(qk["key"][1:]), head)
        if remaining:
            return None
        rows, capture = qk["query"][0], node.capture
        if capture.present and capture.value.graph_physical_query_rows.value_or(-1) == rows:
            rows = capture.value.graph_active_query_rows.value_or(rows)
        alu, reduction, sfu, casts = leaf_specs.split_qkv_rotary_work(
            rows, heads, head, rotary_width, rows * prod(qk["gate"][1:]) if "gate" in qk else 0,
            bias=node.execution.pointwise.norm_has_bias.value_or(False), narrow=bits_per_elem(_node_dtype(node)) < bits_per_elem("fp32"),
        )
        return alu + casts, reduction, sfu
    src_family, shape = _node_family(node), _node_shape(node)
    if src_family not in _NORM_FAMILIES | _FUSED_NORM_QUANT or not shape:
        return None
    pw = node.execution.pointwise
    width, elements = pw.reduction_width.value_or(shape[-1]), prod(shape)
    if width <= 0 or elements % width:
        return None
    return leaf_specs.rms_work(
        elements // width, width, weighted=pw.norm_has_weight.value_or(True), bias=pw.norm_has_bias.value_or(False),
        residual=src_family in {"add_rmsnorm", "add_rmsnorm_quant"},
        weight_offset=src_family == SpecializedVectorAbi.UNIT_OFFSET_RMS or bool(pw.norm_weight_offset.value_or(0.0)),
        layernorm=src_family == "layernorm",
    )


def _node_rotary_arithmetic(node: LogicalOpNode, dtype: str) -> tuple[int, int]:
    attention, lowering = node.execution.attention, node.execution.lowering
    native = lowering.native_implementation
    abi = next((s.value.value for s in (lowering.aclnn_symbol, lowering.native_kind) if s.present), "")
    abi = (abi or lowering.abi_id.value_or("") or (native.value.abi_id.value_or("") if native.present else "")).removeprefix(CANN_ENTRY_PREFIX)
    shape = attention.prefill_rotary_shape.value_or(_node_shape(node))
    head_dim = attention.head_dim.value_or(shape[-1])
    width, heads = attention.rotary_dim.value_or(head_dim), attention.heads.value_or(shape[-2] if len(shape) >= _MATRIX_RANK else 1)
    rope = node.semantics.value if node.semantics.present and isinstance(node.semantics.value, RotaryPositionalSemantics) else None
    params = attention.rope_parameters.value_or(RotaryParams(
        width, width, heads, head_dim, partial_inplace=node.execution.fusion.fusion_role.text_or("") == "inplace_partial_rotary_mul",
        interleaved=rope is not None and rope.rope_variant == "interleaved_1d",
        coefficient_sections=rope.section_dims if rope and rope.rope_variant == "mrope_3d" else (),
    ))
    inputs, rows = node.ports.tensor_inputs or (native.value.inputs if native.present else ()), prod(shape[:-1])
    tokens = rows if abi == leaf_specs.ROTARY_PRECOMPUTE_ABI else params.token_rows(rows, shape[-1], abi)
    key = next((prod(p.shape.value) for p in inputs if p.port.value in leaf_specs.ROTARY_KEY_PORTS and p.shape.present), 0)
    coeffs = next((p.dtype.text_or(params.coefficient_dtype) for p in inputs if p.port.value in leaf_specs.ROTARY_COEFFICIENT_PORTS), params.coefficient_dtype)
    output = node.quant.output_dtype.text_or(node.quant.output_format.text_or(dtype))
    return leaf_specs.rotary_geometry_work(
        params, tokens, params.num_heads, leaf_specs.rotary_key_head_count(params, tokens, key, abi),
        bits_per_elem(dtype) / _BITS_PER_BYTE, bits_per_elem(output) / _BITS_PER_BYTE,
        bits_per_elem(coeffs) / _BITS_PER_BYTE, bits_per_elem("fp32") / _BITS_PER_BYTE, abi,
    )


def _node_vector_arithmetic(node: LogicalOpNode, dtype: str) -> tuple[int, int, int, int] | None:
    shape, src_family, call = _node_shape(node), _node_family(node), node.execution.attention.attention_contract
    if call.present and call.value.geometry.prolog.present:
        return (*leaf_specs.prolog_vector_work(call.value.geometry), 0)
    if is_dequant_swiglu(node.execution.matrix):
        return (*shared_dequant_swiglu_work(*shape), 0)
    if (norm := _normalization_work_node(node)) is not None:
        alu, reduction, sfu = norm
        if src_family in _FUSED_NORM_QUANT:
            quant_alu, quant_reduce = leaf_specs.group_quant_work(node.execution.token_work.expected_rows.value_or(float(prod(shape[:-1]))), shape[-1], node.quant.activation_group_size.value_or(0))
            alu, reduction = alu + quant_alu, reduction + quant_reduce
        return alu, reduction, sfu, 0
    kernels = node.execution.kernels.value_or(KernelExecutionDeclarations())
    if (work := leaf_specs.declared_vector_arithmetic(kernels.compression_pool, kernels.candidate_merge, kernels.recurrent, kernels.hyper_connection, kernels.diffusion, kernels.routing)) is not None:
        return work
    act = node.execution.pointwise.activation
    if src_family in {"activation", "gelu"} and act.present and act.value in {"gelu", "gelu_tanh"}:
        alu, sfu = leaf_specs.gelu_work(prod(shape), "gelu" if act.value == "gelu" else "gelu_tanh")
        return alu, 0, sfu, 0
    if src_family == "gdn_gating":
        ins = {p.port.value: p.dtype.text_or(dtype) for p in node.ports.tensor_inputs}
        outs = {p.port.value: p.dtype.text_or(dtype) for p in node.ports.tensor_outputs}
        alu, sfu, casts = leaf_specs.gdn_gate_work(prod(shape), ins.get("alpha") or ins.get("a") or dtype, ins.get("beta") or ins.get("b") or dtype, outs.get("bf16_beta") or outs.get("activation_beta") or dtype)
        return alu + casts, 0, sfu, 0
    if src_family == "elementwise" and node.execution.recurrent.dk.present and len(shape) == _MATRIX_RANK:
        alu, sfu = leaf_specs.kda_gate_work(shape[0], shape[1], shape[2])
        return alu, 0, sfu, 0
    if _is_dynamic_quantize_node(node, src_family):
        return (*leaf_specs.group_quant_work(node.execution.token_work.expected_rows.value_or(float(prod(shape[:-1]))), shape[-1], node.quant.activation_group_size.value), 0, 0)
    if src_family == "pad" and node.ports.target_layout.present and (node.ports.materialization.text_or("") == _RIGHT_PAD_VIEW or node.ports.materialization_reason.text_or("") == _RIGHT_PAD_VIEW):
        input_rows, width = _node_input_shape(node)
        return leaf_specs.sequence_right_pad_work(input_rows, node.ports.target_layout.value.storage_shape.value[0], width), 0, 0, 0
    if node.execution.moe.router_topk_mode.present and len(shape) == _PAIR_RANK:
        rows, selected = shape
        return 0, 0, 0, leaf_specs.router_topk_work(rows, prod(_node_input_shape(node)[1:]), selected, node.execution.moe.router_topk_mode.value)
    if src_family == "embedding" and node.execution.token_work.embedding_role in _EMBEDDING_ROLES:
        return (prod(shape[:-1]) if shape else 0), 0, 0, 0
    if src_family == "sigmoid":
        return 0, 0, (prod(shape) if shape else 0), 0
    if node.execution.pointwise.clipped_swiglu_stage == Slot.of("gate_sigmoid"):
        alpha = node.semantics.value.activation.alpha if node.semantics.present and isinstance(node.semantics.value, NormPointwiseSemantics) else 1.0
        return (prod(shape) * (1 + (alpha != 1.0)) if shape else 0), 0, (prod(shape) if shape else 0), 0
    return None


def _source_vector_arithmetic(source: LogicalOpNode, dtype: str) -> tuple[int, int, int, int] | None:
    return _node_vector_arithmetic(source, dtype)


def _work_entry_node(owner: OccurrenceKey, node: LogicalOpNode, graph_node: LogicalOpNode | None) -> SubgraphDemandEntry | None:
    replica, stage, die, _ = owner
    op_id, src_family, src_dtype = node.op_id, _node_family(node), _node_dtype(node)
    family = graph_node.semantic_kind if graph_node is not None else node.execution.fusion.fusion_role.text_or(src_family)
    phases, rw = node.execution.fusion.fusion_phases, node.execution.lowering.resource_work
    dtype = node.quant.compute_dtype.text_or(node.quant.compute_format.text_or(src_dtype))
    if rw.present and rw.value.aic_flops:
        matrix_terms: tuple[tuple[str, float], ...] = tuple((prec, flops) for prec, flops in rw.value.aic_flops)
    else:
        declared_flops, call = _node_matrix_flops(node, family), node.execution.attention.attention_contract
        matrix_terms = leaf_specs.prolog_projection_work(call.value.geometry, dtype or call.value.geometry.query_dtype) if not declared_flops and call.present and call.value.geometry.prolog.present else ((dtype, declared_flops),)
    work: list[SemanticWorkItem] = []

    def add(kind: SemanticWorkKind, item_dtype: str | DTypeCode, amount: int) -> None:
        if amount:
            work.append(SemanticWorkItem(f"{op_id}:{kind}:{item_dtype}", kind, parse_dtype_code(item_dtype), amount, ("cube",) if kind in CUBE_WORK_KINDS else ("aiv_simd", "aiv_simt"), replica=replica, pp_stage=stage, die=die))

    is_attention = family != "mla_prolog" and (family in _ATTENTION_FAMILIES or src_family in _ATTENTION_FAMILIES)
    is_indexer = family in _INDEXER_FAMILIES or src_family in _INDEXER_FAMILIES
    kernels = node.execution.kernels.value_or(KernelExecutionDeclarations())
    scorer = kernels.sparse_indexer
    pooled = scorer.present and scorer.value.pool_indexer.present
    pairs, heads, qk, pv = _attention_work_node(node) if is_attention else (None, 0, 0, 0)
    if pooled:
        spec = scorer.value
        pool_qk, head_work, sort_work, publication = spec.pool_indexer.value.arithmetic(spec.index_heads, spec.index_dim)
        add("attention_qk", spec.query_dtype, pool_qk)
        add("vector_reduce", spec.query_dtype, head_work)
        add("sort_topk", spec.query_dtype, sort_work)
        add("vector_alu", spec.output_dtype, publication)
    elif is_attention and pairs is not None and qk > 0 and pv > 0 and len(matrix_terms) == 1:
        qk_ops, pv_ops = leaf_specs.attention_matrix_work(pairs, heads, qk, pv)
        add("attention_qk", matrix_terms[0][0], qk_ops)
        add("attention_pv", matrix_terms[0][0], pv_ops)
    else:
        cumulative = 0.0
        for precision, flops in matrix_terms:
            amount = round(cumulative + flops) - round(cumulative)
            cumulative += flops
            if is_attention and qk > 0 and pv > 0:
                qk_ops = round(amount * qk / (qk + pv))
                add("attention_qk", precision, qk_ops)
                add("attention_pv", precision, amount - qk_ops)
            else:
                add("attention_qk" if is_indexer else "matrix_mac", precision, amount)
    raw_vec = rw.value.aiv_ops if rw.present else 0.0
    raw_mte3 = rw.value.mte3_bytes if rw.present else 0.0
    vector, attention = (0.0 if pooled else raw_vec), node.execution.attention
    cache = attention.cache_format
    if src_family in _CACHE_WORK_FAMILIES and attention.cache_visible.value_or(False) and (cache.value.dtype.value == src_dtype and not cache.value.group_size.value_or(0) if cache.present else src_family == "cache_store" and vector == raw_mte3):
        vector = 0.0
    if family == "mla_prolog" and phases:
        vector = max(vector, sum(phase.vector_ops.value_or(0.0) for phase in phases))
    mshape = _node_matrix_shape(node)
    if node.quant.matrix_epilogue.present and len(mshape) == _MATRIX_RANK:
        epilogue = mshape[0] * mshape[1] * node.quant.matrix_epilogue.value.operations_per_output
        add("matrix_epilogue", node.quant.output_format.text_or(src_dtype), round(epilogue))
        vector = max(0.0, vector - epilogue)
    vector_kind: SemanticWorkKind = "vector_reduce" if family in _REDUCTION_FAMILIES or src_family in _REDUCTION_FAMILIES or is_attention else "vector_sfu" if family in _SFU_FAMILIES else "sort_topk" if family in _SORT_FAMILIES or is_indexer else "vector_alu"
    vector_dtype = node.quant.input_dtype.text_or(node.quant.input_format.text_or(src_dtype))
    if is_dequant_swiglu(node.execution.matrix):
        vector_dtype = "fp32"
    shape = _node_shape(node)
    if node.semantics.present and isinstance(node.semantics.value, VectorSemantics) and not kernels.hyper_connection.present and src_family not in _MATRIX_FAMILIES:
        for (kind, term_dtype), amount in vector_semantic_work(node.semantics.value.terms).items():
            add(kind, term_dtype, amount)
    elif src_family == "reduce" and node.execution.pointwise.reduction_width.present:
        add("vector_reduce", vector_dtype, leaf_specs.reduction_sum_work(prod(shape), node.execution.pointwise.reduction_width.value))
    elif (arithmetic := _node_vector_arithmetic(node, vector_dtype)) is not None:
        alu, reduction, special, sort = arithmetic
        add("vector_alu", vector_dtype, alu)
        add("vector_reduce", vector_dtype, reduction)
        add("vector_sfu", vector_dtype, special)
        add("sort_topk", vector_dtype, sort)
    elif shape and (node.execution.attention.prefill_rotary_shape.present or src_family in {"rotary", "rotary_embedding", "inplace_partial_rotary_mul"}):
        alu, sfu = _node_rotary_arithmetic(node, vector_dtype)
        add("vector_alu", vector_dtype, alu)
        add("vector_sfu", vector_dtype, sfu)
    else:
        add(vector_kind, vector_dtype, round(vector))
    if not work:
        return None
    aic, aiv = sum(i.logical_ops for i in work if i.kind in MATRIX_WORK_KINDS), sum(i.logical_ops for i in work if i.kind not in CUBE_WORK_KINDS)
    role = "cache_epilogue" if src_family in _CACHE_WORK_FAMILIES and not aic else "compute"
    return SubgraphDemandEntry(*owner, f"{op_id}:{role}", required_aic_flops=aic, required_aiv_ops=aiv, semantic_work=tuple(work))


class _DispatchKind(StrEnum):
    TRANSPORT = "dispatch"
    INIT_V2 = "moe_init_routing_v2"
    INIT_V3 = "moe_init_routing_v3"


class _OperandSide(StrEnum):
    INPUT = "input"
    OUTPUT = "output"


def _operand_entries(kernel: PhysicalKernelOp, node: LogicalOpNode | None, source: LogicalOpNode | None) -> Iterable[SubgraphDemandEntry]:
    src_type: DTypeCode | None = parse_dtype_code(kernel.input_ports[0].dtype) if kernel.input_ports else None
    spec = kernel.spec
    dispatch: MoeDispatchKernelSpec | MoeRoutingKernelSpec | None
    match spec:
        case MoeDispatchKernelSpec(stage=_DispatchKind.TRANSPORT):
            dispatch = spec
        case MoeRoutingKernelSpec(variant=_DispatchKind.INIT_V2 | _DispatchKind.INIT_V3):
            dispatch = spec
        case _:
            dispatch = None
    group_count = None
    if isinstance(spec, MatrixKernelSpec) and spec.grouped.present:
        grouped = spec.grouped.value
        group_rows = grouped.group_rows or (grouped.routing.value.per_expert_token_counts if grouped.routing.present else ())
        group_count = sum(group_rows) if group_rows else spec.m
    for direction, ports, tensors, views in (
        (_OperandSide.INPUT, kernel.input_ports, node.logical_inputs if node is not None else (), source.ports.tensor_inputs if source is not None else ()),
        (_OperandSide.OUTPUT, kernel.output_ports, node.logical_outputs if node is not None else (), source.ports.tensor_outputs if source is not None else ()),
    ):
        logical = {t.name: t for t in tensors}
        views_by_port: dict[str, list[TensorGeometry]] = {}
        for view in views:
            views_by_port.setdefault(view.port.value, []).append(view)
        for index, port in enumerate(ports):
            box, full_shape = _operand_box(port.port_name, port.logical_shape, views_by_port[port.port_name]) if port.port_name in views_by_port else ((), ())
            scale_port, rows = port, port.logical_shape[0] if port.logical_shape else 0
            dispatch_output = direction is _OperandSide.OUTPUT and dispatch is not None
            if direction is _OperandSide.OUTPUT and dispatch is not None and dispatch.routing.present:
                rows = min(rows, dispatch.routing.value.local_received_tokens)
            # Dispatch reserves enough rows for the largest EP receive. Its
            # scale writes and the corresponding grouped reads address live
            # rows only. The allocation is checked separately on the full port.
            dispatch_scales = (
                dispatch_output and len(port.logical_shape) == 2 and port.scales.bound_port
                and port.scale_plane in {ScaleFormat.PER_TOKEN_FP32, ScaleFormat.E8M0_BLOCK1X32}
                and port.scale_shape[:1] == port.physical_shape[:1]
            )
            grouped_input = (
                direction is _OperandSide.INPUT and group_count is not None
                and len(port.logical_shape) == 2 and port.scale_plane in {ScaleFormat.PER_TOKEN_FP32, ScaleFormat.E8M0_BLOCK1X32}
                and bool(port.scale_shape) and (port.scale_shape[0] == rows
                    or (bool(port.scales.bound_port) and port.scale_shape[:1] == port.physical_shape[:1]))
            )
            if grouped_input and group_count is not None:
                rows = min(rows, group_count)
            if port.logical_shape and port.scale_shape and (
                rows != port.logical_shape[0] or ((grouped_input or dispatch_scales) and rows != port.scale_shape[0])
            ):
                scale_port = replace(port, logical_shape=(rows, *port.logical_shape[1:]), scales=replace(port.scales, shape=(rows, *port.scale_shape[1:])))
            scale = invocation_tensor_scale_demand(spec, scale_port, box=box, full_shape=full_shape)
            if direction is _OperandSide.INPUT and not scale.present:
                scale = implicit_weight_scale_demand(kernel, port, box=box, full_shape=full_shape)
            tensor, port_dtype = logical.get(port.port_name), parse_dtype_code(port.dtype)
            transitions: dict[PrecisionTransition, None] = {}
            if tensor is not None and tensor.dtype != port_dtype:
                transitions[PrecisionTransition(tensor.dtype, port_dtype)] = None
            if direction is _OperandSide.OUTPUT and index == 0 and src_type is not None and src_type != port_dtype:
                transitions[PrecisionTransition(src_type, port_dtype)] = None
            yield SubgraphDemandEntry(
                *kernel.subgraph_source_key, f"{kernel.occurrence_key[-1]}:{direction}:{index}:{port.port_name}",
                required_payload_bytes=tensor.logical_bytes if tensor is not None and tensor.dtype == port_dtype and tensor.shape == port.logical_shape else port.payload_bytes,
                required_scale_bytes=scale.value.required_physical_scale_bytes if scale.present else 0, scale_demands=scale.entries,
                address_runs=tensor_address_runs(bits_per_elem(port.dtype), port.payload_bytes, box, full_shape), precision_transitions=tuple(transitions),
            )


def _node_scale_entries(node: LogicalOpNode, owner: OccurrenceKey) -> Iterable[SubgraphDemandEntry]:
    quant = node.quant
    weight_bytes = logical_weight_bytes = ceil(quant.weight_scale_bytes.value_or(0.0))
    weight_format, weight_domain, group, pack = quant.weight_scale_format.text_or(""), "shard_local_requant", quant.scale_group.value_or(0), 1
    group_rows, mshape = _node_group_rows(node), _node_matrix_shape(node)
    if quant.weight_storage_format.present and len(mshape) == _MATRIX_RANK and mshape[0]:
        fmt = quant.weight_storage_format.value
        if fmt.scale_elem_bits:
            shape: tuple[int, ...] = (sum(r > 0 for r in group_rows), mshape[1], mshape[2]) if group_rows else (mshape[1], mshape[2])
            _, physical, _ = fmt.physical_bytes(shape)
            _, logical_weight_bytes, _ = replace(fmt, scale_pack_multiple=1).physical_bytes(shape)
            weight_bytes = max(weight_bytes, physical)
            weight_format = fmt.scale_dtype.value if isinstance(fmt.scale_dtype, DTypeCode) else fmt.scale_dtype
            weight_domain, group, pack = fmt.scale_domain, fmt.group_shape[-1], fmt.scale_pack_multiple
    elif weight_format not in {"", "none"} and quant.weight_scale_shape.present:
        shape = quant.weight_scale_shape.value
        if group_rows and len(shape) > 1 and shape[0] == len(group_rows):
            shape = (sum(r > 0 for r in group_rows), *shape[1:])
        weight_bytes = logical_weight_bytes = (prod(shape) * bits_per_elem(weight_format) + _BYTE_ROUND_UP) // _BITS_PER_BYTE
        if weight_format in _PACKED_SCALE_FORMATS:
            block = quant.weight_block.value_or(())
            group, pack = block[-1] if block else _MX_SCALE_GROUP, _MX_SCALE_PACK
    elif quant.matrix_epilogue.present and weight_format not in _PACKED_SCALE_FORMATS:
        weight_bytes = logical_weight_bytes = ceil(quant.matrix_epilogue.value.column_scale_bytes)
    elif len(mshape) == _MATRIX_RANK and weight_format not in {"", "none"}:
        rows, cols, reduction = mshape
        scale_dtype = weight_format
        if min(rows, cols, reduction) > 0:
            packed = scale_dtype in _PACKED_SCALE_FORMATS
            wb = quant.weight_block.value_or(())
            block_rows, block_cols = (wb[0], wb[1]) if len(wb) == _PAIR_RANK else (1, _MX_SCALE_GROUP if packed else reduction)
            experts, pack = (sum(c > 0 for c in group_rows) if group_rows else 1), (_MX_SCALE_PACK if packed else 1)
            logical_weight_bytes, weight_bytes = projection_scale_bytes(experts, cols, reduction, block_rows, block_cols, bits_per_elem(scale_dtype), pack)
            weight_format, group, weight_domain = scale_dtype, block_cols, ("global_pre_shard" if packed else "shard_local_requant")
        elif not min(rows, cols, reduction):
            weight_bytes = 0
    if weight_bytes:
        yield SubgraphDemandEntry(*owner, f"{node.op_id}:weight_scale", required_scale_bytes=weight_bytes, scale_demands=(SubgraphScaleDemand("weight", weight_format, weight_domain, logical_weight_bytes, weight_bytes, group, pack, address_runs=active_group_scale_runs(group_rows, weight_bytes)),))
    act_fmt = quant.activation_scale_format.text_or(quant.scale_format.text_or(""))
    act_shape, act_bytes = quant.activation_scale_shape.value_or(()), ceil(quant.activation_scale_bytes.value_or(0.0))
    if act_fmt and act_shape:
        act_bytes = max(act_bytes, (prod(act_shape) * bits_per_elem(act_fmt) + _BYTE_ROUND_UP) // _BITS_PER_BYTE)
    packed_act = act_fmt in _PACKED_SCALE_FORMATS
    if act_bytes:
        yield SubgraphDemandEntry(*owner, f"{node.op_id}:activation_scale", required_scale_bytes=act_bytes, scale_demands=(SubgraphScaleDemand("activation", act_fmt, "shard_local_requant", act_bytes, act_bytes, quant.activation_group_size.value_or(_MX_SCALE_GROUP if packed_act else 0), _MX_SCALE_PACK if packed_act else 1),))


def _node_precision_transitions(node: LogicalOpNode, graph_node: LogicalOpNode) -> tuple[PrecisionTransition, ...]:
    if is_shared_dequant_swiglu(node.execution.matrix):
        return (PrecisionTransition(DTypeCode.INT32, DTypeCode.FP32), PrecisionTransition(DTypeCode.FP32, DTypeCode.INT8))
    transitions: dict[PrecisionTransition, None] = {}
    src_family, src_dtype = _node_family(node), _node_dtype(node)
    if src_family in _PRECISION_FAMILIES:
        q = node.quant
        in_dt = graph_node.logical_inputs[0].dtype.value if graph_node.logical_inputs else src_dtype
        out_dt = graph_node.logical_outputs[0].dtype.value if graph_node.logical_outputs else src_dtype
        src, dst = q.input_dtype.text_or(q.input_format.text_or(in_dt)), q.output_dtype.text_or(q.output_format.text_or(out_dt))
        if src and dst and src != dst:
            transitions[PrecisionTransition(parse_dtype_code(src), parse_dtype_code(dst))] = None
    if node.quant.matrix_epilogue.present:
        accum = node.quant.accum_dtype.text_or("")
        out_dt = node.quant.output_dtype.text_or(node.quant.output_format.text_or(""))
        if accum and out_dt and accum != out_dt:
            transitions[PrecisionTransition(parse_dtype_code(accum), parse_dtype_code(out_dt))] = None
    return tuple(transitions)


def _node_boundary_entries(owner: OccurrenceKey, node: LogicalOpNode, graph_node: LogicalOpNode, *, published: frozenset[str]) -> Iterable[SubgraphDemandEntry]:
    alias = not node.ports.materialized.value_or(False) and (
        node.ports.alias_of.present or _node_family(node) in {"alias", "view", "slice_view", "tensor_view"}
    )
    if not (alias or published or graph_node.is_component_exit):
        return
    for output in graph_node.logical_outputs:
        name = output.name.removeprefix(f"{node.op_id}.")
        exit_needed = output.name in published if published else graph_node.is_component_exit
        runs = source_output_address_runs(node, name, output.shape, output.dtype, output.logical_bytes)
        for role in tuple(r for r, needed in (("alias", alias), ("exit", exit_needed)) if needed):
            yield SubgraphDemandEntry(
                *owner, f"{node.op_id}:{role}:{name}", required_payload_bytes=output.logical_bytes,
                address_runs=runs, payload_dtype=output.dtype, payload_shape=Slot.of(output.shape),
            )


def source_output_address_runs(source: LogicalOpNode, name: str, shape: tuple[int, ...], dtype: str, payload_bytes: int) -> tuple[RegionAddressRun, ...]:
    box, full_shape = _operand_box(name, shape, (*source.ports.tensor_outputs, *source.ports.source_views, *source.logical_attrs.source_views))
    return tensor_address_runs(bits_per_elem(dtype), payload_bytes, box, full_shape)


_RankSource = tuple[int, Sequence[LogicalOpNode]]


def _iter_rank_sources(sources: Sequence[_RankSource]) -> Iterable[tuple[int, LogicalOpNode]]:
    for replica, nodes in sources:
        for node in nodes:
            yield replica, node


def freeze_pre_contraction_demand(
    graph: LogicalModelGraph, sources: Sequence[_RankSource], *, die_by_replica_stage: Mapping[tuple[int, int], int],
    contracted_nodes: Mapping[tuple[int, str], LogicalOpNode] | None = None,
    fused_members: frozenset[tuple[int, str]] = frozenset(), prolog_members: frozenset[tuple[int, str]] = frozenset(),
) -> SubgraphDemandLedger:
    """Commit admitted source roles before lowering, using the compiler's topology owners."""
    logical = {(replica, node.op_id): node for replica, nodes in graph.nodes_by_rank for node in nodes}
    published: dict[tuple[int, str], set[str]] = {}
    for occurrence, name, _, _, _ in graph.published_outputs:
        published.setdefault(occurrence, set()).add(name)
    entries, recovered = list[SubgraphDemandEntry](), contracted_nodes or {}
    source_by_key: dict[tuple[int, str], LogicalOpNode] = {
        (replica, src.op_id): src for replica, ns in sources for src in ns
    }
    source_consumers: dict[tuple[int, str], list[LogicalOpNode]] = {}
    for replica, ns in sources:
        for item_node in ns:
            for dep in item_node.data_deps:
                source_consumers.setdefault((replica, dep), []).append(item_node)
    nodes_by_replica: dict[int, dict[str, LogicalOpNode]] = {}
    for (replica, op_id), src_node in source_by_key.items():
        nodes_by_replica.setdefault(replica, {})[op_id] = recovered.get((replica, op_id)) or src_node
    for (replica, op_id), log_node in logical.items():
        nodes_by_replica.setdefault(replica, {}).setdefault(op_id, log_node)
    for replica, source in _iter_rank_sources(sources):
        source_key = replica, source.op_id
        node, die = recovered.get(source_key) or logical.get(source_key), die_by_replica_stage.get((replica, source.stage))
        if node is None or die is None:
            raise ModelingError(f"subgraph_demand_source_unbound:{source_key}:{source.stage}")
        owner = replica, source.stage, die, source.op_id
        if (work := _work_entry_node(owner, source, node)) is not None:
            entries.append(work)
        consumers = tuple(source_consumers[source_key]) if source_key in source_consumers else ()
        producers_by_id: Mapping[str, LogicalOpNode] = (
            nodes_by_replica[replica] if replica in nodes_by_replica else MappingProxyType({})
        )
        entries.extend(
            _bind_prolog_scale_role(source, node, item, consumers=consumers, producers_by_id=producers_by_id)
            if source_key in prolog_members
            else _bind_fused_scale_role(source, node, item, consumers=consumers, producers_by_id=producers_by_id)
            if source_key in fused_members else item
            for item in _node_scale_entries(source, owner)
        )
        if transitions := _node_precision_transitions(source, node):
            entries.append(SubgraphDemandEntry(*owner, f"{source.op_id}:precision", precision_transitions=transitions))
        entries.extend(_node_boundary_entries(owner, source, node, published=frozenset(published.get(source_key) or ())))
    return SubgraphDemandLedger.from_entries(tuple(entries))


def _explicit_role_texts(source: LogicalOpNode, node: LogicalOpNode) -> tuple[str, ...]:
    """Return explicit structural role tags from ``source`` and ``node`` without inspecting ``op_id``."""
    roles = (
        domain_id_text(source.logical_attrs.linear_role),
        domain_id_text(source.execution.lowering.linear_role),
        domain_id_text(node.logical_attrs.linear_role),
        domain_id_text(node.execution.lowering.linear_role),
        domain_id_text(source.logical_attrs.projection_role),
        domain_id_text(node.logical_attrs.projection_role),
        domain_id_text(source.execution.matrix.value.quant_category) if source.execution.matrix.present else "",
        domain_id_text(node.execution.matrix.value.quant_category) if node.execution.matrix.present else "",
        source.execution.moe.ffn_category.text_or(""),
        node.execution.moe.ffn_category.text_or(""),
    )
    return tuple(role for role in roles if role)


def _bind_fused_scale_role(
    source: LogicalOpNode,
    node: LogicalOpNode,
    entry: SubgraphDemandEntry,
    *,
    consumers: Sequence[LogicalOpNode] = (),
    producers_by_id: Mapping[str, LogicalOpNode] = MappingProxyType({}),
) -> SubgraphDemandEntry:
    operand, = entry.scale_demands
    slot_kind = source.execution.moe.expert_slot_weight_kind.text_or(
        node.execution.moe.expert_slot_weight_kind.text_or("")
    )
    ffn_role = source.execution.moe.ffn_role.text_or(node.execution.moe.ffn_role.text_or(""))
    roles = _explicit_role_texts(source, node)
    member_kind = ""
    if slot_kind == "gate_up" or "moe.expert.up" in roles:
        member_kind = "expert_up"
    elif slot_kind == "down" or "moe.expert.down" in roles:
        member_kind = "expert_down"
    elif "moe.shared.gate_up" in roles or (ffn_role == "gate_up" and any(r in {"shared_expert", "shared"} for r in roles)):
        member_kind = "shared_gate_up"
    elif "moe.shared.down" in roles or (ffn_role == "down" and any(r in {"shared_expert", "shared"} for r in roles)):
        member_kind = "shared_down"
    elif any(r in {"shared_expert", "shared"} for r in roles) and (
        source.semantic_kind in {"gemm", "matmul"} or node.semantic_kind in {"gemm", "matmul"}
    ):
        act_kinds = frozenset({"swiglu", "swigluoai", "geglu", "activation"})
        if any(c.semantic_kind in act_kinds for c in consumers) or any(
            inp.name == "shared_in" for inp in source.logical_inputs
        ):
            member_kind = "shared_gate_up"
        elif any(
            p.semantic_kind in act_kinds
            for d in (*source.data_deps, *node.data_deps)
            if (p := producers_by_id.get(d)) is not None
        ) or any(inp.name == "shared_act_q" for inp in source.logical_inputs):
            member_kind = "shared_down"
    elif "quantize" in (source.semantic_kind, node.semantic_kind):
        member_kind = "quantize"
    elif (
        ffn_role == "route_pack"
        or source.semantic_kind in {"moe_init_routing", "permute"}
        or node.semantic_kind in {"moe_init_routing", "permute"}
    ):
        member_kind = "pack"
    elif (
        source.semantic_kind in {"moe_dispatch", "alltoall", "alltoallv", "allgather"}
        or node.semantic_kind in {"moe_dispatch", "alltoall", "alltoallv", "allgather"}
        or ffn_role in {"expert_dispatch", "expert_scale_dispatch", "expert_quantized_dispatch"}
        or source.sharding.collective.present
        or node.sharding.collective.present
    ):
        member_kind = "dispatch"
    bindings = (
        {"expert_up": "weight1", "expert_down": "weight2", "shared_gate_up": "shared_weight1", "shared_down": "shared_weight2"}
        if operand.role == "weight"
        else {
            "pack": "dispatch_source",
            "quantize": "dispatch_source",
            "dispatch": "dispatch_received",
            "expert_up": "dispatch_received",
            "expert_down": "down_activation",
            "shared_gate_up": "shared_activation",
            "shared_down": "shared_down_activation",
        }
    )
    binding = bindings.get(member_kind)
    return replace(entry, scale_demands=(replace(operand, binding=Slot.of(PortName(binding))),)) if binding else entry


def _bind_prolog_scale_role(
    source: LogicalOpNode,
    node: LogicalOpNode,
    entry: SubgraphDemandEntry,
    *,
    consumers: Sequence[LogicalOpNode] = (),
    producers_by_id: Mapping[str, LogicalOpNode] = MappingProxyType({}),
) -> SubgraphDemandEntry:
    operand, = entry.scale_demands
    roles = _explicit_role_texts(source, node)
    prolog_member = ""
    for candidate, name in (("mla.q_a", "q_a"), ("mla.kv_a", "kv_a"), ("mla.q_b", "q_b")):
        if candidate in roles:
            prolog_member = name
            break
    if not prolog_member:
        norm_kinds = frozenset({"rmsnorm", "rmsnorm_quant", "add_rmsnorm", "add_rmsnorm_quant", "layernorm"})
        if any(c.semantic_kind in norm_kinds for c in consumers):
            prolog_member = "q_a"
        elif any(
            p.semantic_kind in norm_kinds
            or (
                p.semantic_kind in {"quantize", "cast"}
                and any(
                    pp.semantic_kind in norm_kinds
                    for pd in p.data_deps
                    if (pp := producers_by_id.get(pd)) is not None
                )
            )
            for d in (*source.data_deps, *node.data_deps)
            if (p := producers_by_id.get(d)) is not None
        ):
            prolog_member = "q_b"
    binding = (
        {"q_a": "weight_dq", "kv_a": "weight_dkv_kr", "q_b": "weight_uq_qr"}.get(prolog_member)
        if operand.role == "weight"
        else ("token_x" if prolog_member in {"q_a", "kv_a"} else "query_norm_out" if prolog_member == "q_b" else None)
    )
    return replace(entry, scale_demands=(replace(operand, binding=Slot.of(PortName(binding))),)) if binding else entry


def derive_subgraph_demand_ledger(graph: LogicalModelGraph, sources: Sequence[_RankSource], kernels: Iterable[PhysicalKernelOp]) -> SubgraphDemandLedger:
    """Bind independent executable-source work and the physical operand ledger."""
    logical = {(replica, node.op_id): node for replica, nodes in graph.nodes_by_rank for node in nodes}
    executable = {(replica, node.stage, node.op_id): node for replica, node in _iter_rank_sources(sources)}
    bound = {(replica, stage, op_id): kernel for kernel in kernels for replica, stage, _, op_id in (kernel.occurrence_key,)}
    if missing := executable.keys() - bound.keys():
        raise ModelingError(f"subgraph_demand_source_unbound:{min(missing)}")
    entries: list[SubgraphDemandEntry] = []
    for (replica, stage, op_id), kernel in bound.items():
        source_id = kernel.subgraph_source_key[-1]
        source_node = executable.get((replica, stage, op_id))
        if source_node is not None:
            owner = replica, stage, kernel.occurrence_key[2], _node_contraction_source_id(source_node)
            if (work := _work_entry_node(owner, source_node, logical.get((replica, op_id)))) is not None:
                entries.append(work)
        entries.extend(_operand_entries(kernel, logical.get((replica, source_id)), source_node))
    return SubgraphDemandLedger.from_entries(tuple(entries))


def bind_implicit_weight_scale_declaration(kernel: PhysicalKernelOp, source: LogicalOpNode) -> PhysicalKernelOp:
    """Record the matrix ABI's separately packed scale bytes on the invocation."""
    weight = next((port for port in kernel.input_ports if port.port_name == "weight"), None)
    if weight is None:
        return kernel
    box, full_shape = _operand_box(weight.port_name, weight.logical_shape, source.ports.tensor_inputs)
    demand = implicit_weight_scale_demand(kernel, weight, box=box, full_shape=full_shape)
    return replace(kernel, implicit_weight_scale_bytes=demand.value.required_physical_scale_bytes) if demand.present else kernel


_RankKernels = tuple[tuple[int, tuple[PhysicalKernelOp, ...]], ...]


def project_subgraph_demand(
    ledger: Slot[SubgraphDemandLedger], original: _RankKernels, retained: _RankKernels, *,
    lineage_remap: Mapping[OccurrenceKey, OccurrenceKey] | None = None, output_remap: Mapping[tuple[OccurrenceKey, str], str] | None = None,
) -> Slot[SubgraphDemandLedger]:
    """Carry source work and surviving operand obligations through an executable projection."""
    if not ledger.present:
        return EMPTY_SLOT
    remap, outputs = lineage_remap or {}, output_remap or {}
    live = {kernel.occurrence_key: kernel for _, kernels in retained for kernel in kernels}
    target_indices = {(key, direction): {p.port_name: i for i, p in enumerate(ports)} for key in set(remap.values()) if (kernel := live.get(key)) is not None for direction, ports in (("input", kernel.input_ports), ("output", kernel.output_ports))}
    by_role = {((e.replica, e.pp_stage, e.die, e.source_id), e.semantic_role): e for e in ledger.value.entries}
    projected: list[SubgraphDemandEntry] = []
    for _, kernels in original:
        for kernel in kernels:
            occurrence = kernel.occurrence_key
            contracted = occurrence in remap
            target = live.get(remap[occurrence] if contracted else occurrence)
            if target is None:
                continue
            old_id, new_id, source_id = occurrence[-1], target.occurrence_key[-1], target.subgraph_source_key[-1]
            if (work := by_role.get((kernel.subgraph_source_key, f"{old_id}:compute")) or by_role.get((kernel.subgraph_source_key, f"{old_id}:cache_epilogue"))) is not None:
                projected.append(replace(work, source_id=source_id))
            for direction, ports in (("input", kernel.input_ports), ("output", kernel.output_ports)):
                indices = target_indices[target.occurrence_key, direction] if contracted else {}
                for index, port in enumerate(ports):
                    name = port.port_name
                    if contracted:
                        if direction == "input":
                            name = f"{old_id}:{name}"
                        elif (occurrence, name) in outputs:
                            name = outputs[occurrence, name]
                        else:
                            continue
                        if name not in indices:
                            continue
                    if (entry := by_role.get((kernel.subgraph_source_key, f"{old_id}:{direction}:{index}:{port.port_name}"))) is not None:
                        projected.append(replace(entry, source_id=source_id, semantic_role=f"{new_id}:{direction}:{indices[name] if contracted else index}:{name}"))
    return Slot.of(SubgraphDemandLedger.from_entries(tuple(projected)))


def project_frozen_subgraph_demand(
    ledger: Slot[SubgraphDemandLedger], original: _RankKernels, retained: _RankKernels, *,
    lineage_remap: Mapping[OccurrenceKey, OccurrenceKey] | None = None,
    output_remap: Mapping[tuple[OccurrenceKey, str], str] | None = None,
    exclude_owners: frozenset[tuple[int, int, int]] = frozenset(),
) -> Slot[SubgraphDemandLedger]:
    """Project source roles through an explicitly scoped executable boundary."""
    if not ledger.present:
        return EMPTY_SLOT
    previous, prior_kernels = dict(ledger.value.lineage), {k.occurrence_key for _, ks in original for k in ks}
    candidates, ambiguous, live = dict[OccurrenceKey, OccurrenceKey](), set[OccurrenceKey](), {k.occurrence_key for _, ks in retained for k in ks}
    for _, kernels in retained:
        for kernel in kernels:
            replica, stage, die, _ = kernel.occurrence_key
            for source in kernel.source_logical_ids:
                key = replica, stage, die, source
                if key in candidates and candidates[key] != kernel.occurrence_key:
                    ambiguous.add(key)
                candidates[key] = kernel.occurrence_key
    projected, bindings, explicit, port_aliases = list[SubgraphDemandEntry](), dict[OccurrenceKey, OccurrenceKey](), lineage_remap or {}, output_remap or {}
    for entry in ledger.value.entries:
        owner = entry.replica, entry.pp_stage, entry.die
        if owner in exclude_owners:
            continue
        source_key = (*owner, entry.source_id)
        target = previous.get(source_key) or source_key
        if entry.required_payload_bytes or entry.address_runs:
            name = entry.bound_output_port or entry.semantic_role.removeprefix(f"{entry.source_id}:").partition(":")[2]
            if alias := port_aliases.get((target, name)):
                entry = replace(entry, bound_output_port=alias)
        projected.append(entry)
        if source_key in bindings:
            continue
        if target in explicit:
            target = explicit[target]
        elif target not in live and source_key in candidates and source_key not in ambiguous:
            target = candidates[source_key]
        if target != source_key or source_key in prior_kernels:
            bindings[source_key] = target
    return Slot.of(SubgraphDemandLedger.from_entries(tuple(projected), lineage=tuple(sorted(bindings.items()))))


__all__ = (
    "bind_implicit_weight_scale_declaration", "derive_subgraph_demand_ledger", "freeze_pre_contraction_demand",
    "project_frozen_subgraph_demand", "project_subgraph_demand", "resolve_hidden_exit_publication",
    "select_component_exit_publication",
    "source_output_address_runs",
)
