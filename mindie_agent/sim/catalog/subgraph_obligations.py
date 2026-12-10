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
from itertools import chain
from math import ceil, prod

from mindie_agent.contracts.abi_registry.symbols import CANN_ENTRY_PREFIX
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    ModelingError,
    OccurrenceKey,
    PortName,
    domain_id_text,
    parse_dtype_code,
)
from mindie_agent.sim.ir.leaf_specs import (
    ROTARY_COEFFICIENT_PORTS,
    ROTARY_KEY_PORTS,
    ROTARY_PRECOMPUTE_ABI,
    MatrixKernelSpec,
    MoeDispatchKernelSpec,
    RotaryParams,
    RouterTopkMode,
    SpecializedVectorAbi,
    attention_matrix_work,
    declared_vector_arithmetic,
    gdn_gate_work,
    gelu_work,
    group_quant_work,
    kda_gate_work,
    prolog_projection_work,
    prolog_vector_work,
    reduction_sum_work,
    rms_work,
    rotary_geometry_work,
    rotary_key_head_count,
    router_topk_work,
    sequence_right_pad_work,
    split_qkv_rotary_work,
    visible_sequence_pairs,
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
    implicit_weight_scale_demand,
    invocation_tensor_scale_demand,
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
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.step import RankOps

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
_MX_SCALE_GROUP = 32
_MX_SCALE_PACK = 2
_BITS_PER_BYTE = 8
_BYTE_ROUND_UP = _BITS_PER_BYTE - 1


def select_component_exit_publication(
    nodes: list[LogicalOpNode], exit_port: PortName, exit_shape: tuple[int, ...], *,
    draft: bool, exit_id: str,
) -> tuple[int, TensorSpec] | None:
    """Find the component's published output, adding the valid view of a captured residual."""
    if exit_port.value == "logits":
        role = "draft_logits" if draft else "logits"
        publication = None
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
            output_names = {exit_port.value, f"{node.op_id}.{exit_port.value}"}
            outputs = tuple(output for output in node.logical_outputs if output.name in output_names)
            if (len(views) != 1 or len(outputs) != 1
                    or not _matches_logits_exit_box(views[0], outputs[0], exit_shape)):
                raise ModelingError(f"source_logits_exit_box_mismatch:{exit_id}:{node.op_id}")
            if publication is not None:
                raise ModelingError(f"source_logits_exit_duplicate:{exit_id}:{publication[0]}:{node.op_id}")
            publication = index, outputs[0]
        if publication is None:
            raise ModelingError(f"source_logits_exit_missing:{exit_id}:{role}")
        return publication

    matching = ((index, nodes[index]) for index in range(len(nodes) - 1, -1, -1)
                if (nodes[index].role == "draft") == draft)
    last = next(matching, None)
    if last is None:
        return None
    index, node = last
    if exit_port.value == "hidden_states" and len(exit_shape) == 2 and node.logical_outputs:
        abi = node.logical_attrs.abi
        captured_rows = abi.value.graph_physical_query_rows.value_or(0) if abi.present else 0
        captured_shape = (captured_rows, exit_shape[1])
        output = node.logical_outputs[0]
        if captured_rows > exit_shape[0] and output.shape in (captured_shape, (prod(captured_shape),)):
            valid = replace(output, name=f"{output.name}.valid", shape=exit_shape,
                            logical_bytes=output.logical_bytes * exit_shape[0] // captured_rows)
            nodes[index] = replace(node, logical_outputs=(*node.logical_outputs, valid), is_component_exit=True)
            return index, valid
    for index, node in chain((last,), matching):
        for output in node.logical_outputs:
            if output.shape == exit_shape or (len(output.shape) == 1 and prod(output.shape) == prod(exit_shape)):
                return index, output
    return None


def _matches_logits_exit_box(view: TensorGeometry, output: TensorSpec, shape: tuple[int, ...]) -> bool:
    if len(shape) != 2 or view.shape.value_or(()) != shape or output.shape != shape or not view.layout.present:
        return False
    layout = view.layout.value
    storage = layout.storage_shape.value_or(())
    if len(storage) != 2:
        return False
    rows, vocab = shape
    storage_rows, storage_vocab = storage
    return (
        0 <= rows <= storage_rows and 0 < vocab <= storage_vocab
        and view.dtype.text_or("") == output.dtype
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
        strides = tuple(prod(full_shape[index + 1:]) for index in range(len(shape)))
        if layout.strides and layout.strides != strides:
            continue
        if not 0 <= layout.offset < prod(full_shape):
            continue
        starts = tuple(layout.offset // stride % extent for stride, extent in zip(strides, full_shape, strict=True))
        bounds = tuple((start, start + extent) for start, extent in zip(starts, shape, strict=True))
        if all(end <= extent for (_, end), extent in zip(bounds, full_shape, strict=True)):
            return bounds, full_shape
    return (), ()


def _attention_work(source: OpSpec) -> tuple[int | None, int, int, int]:
    attention = source.execution.attention
    local = source.local_shape
    call = attention.attention_contract
    geometry = call.value.geometry if call.present else None
    traffic = attention.attention_traffic_plan
    pairs = attention.local_pairs if attention.local_pairs.present else traffic.value.local_pairs if traffic.present else EMPTY_SLOT
    if not pairs.present:
        pairs = attention.attention_score_pairs
    heads = attention.heads.value_or(geometry.num_q_heads if geometry is not None else local[2] if len(local) >= 4 else 0)
    qk = attention.head_dim.value_or(geometry.head_dim if geometry is not None else local[3] if len(local) >= 4 else 0)
    pv = attention.v_head_dim.value_or(attention.value_head_dim.value_or(
        geometry.v_head_dim if geometry is not None else local[4] if len(local) >= 5 else qk,
    ))
    if geometry is not None:
        qk, pv = geometry.arithmetic_widths()
    elif attention.kv_lora_rank.present and attention.rotary_dim.present and not attention.unabsorbed_mla_prefill.value_or(False):
        pv = attention.kv_lora_rank.value
        qk = pv + attention.rotary_dim.value
    pair_count = pairs.value if pairs.present else geometry.visible_pairs() if geometry is not None else None
    if pair_count is None and attention.sequences and not source.flops and not source.matrix_flops_typed:
        pair_count = sum(visible_sequence_pairs(
            sequence.query, sequence.context, causal=not attention.noncausal.value_or(False),
            limit=attention.sel_topk.value_or(0) or sequence.context,
        ) for sequence in attention.sequences)
    return pair_count if heads > 0 else None, heads, qk, pv


def _source_matrix_flops(source: OpSpec, family: str) -> float:
    if source.flops > 0:
        return source.flops
    mega = source.execution.moe.megamoe_geometry
    if mega.present:
        return mega.value.projection_flops(
            mega.value.base.width.value_or(source.local_shape[-1] if source.local_shape else 0),
            ungated=source.execution.pointwise.activation.text_or("") in {"gelu", "gelu_tanh"},
            mode_one=source.recipe == "mega_moe",
        )
    if family == "dequant_swiglu_quant" or source.family == "dequant_swiglu_quant":
        return 0.0
    if family == "mla_prolog":
        return sum(phase.flops.value_or(0.0) for phase in source.execution.fusion.fusion_phases)
    if len(source.local_shape) == 3 and (
        family in _MATRIX_FAMILIES or family.endswith("_projection")
        or source.execution.lowering.program_kind.text_or("") == "matmul"
    ):
        rows, cols, reduction = source.local_shape
        group_rows = _source_group_rows(source)
        routed_rows = float(sum(group_rows) if group_rows else rows)
        if not group_rows and family in _GROUPED_MATRIX_FAMILIES:
            routed_rows = source.execution.token_work.expected_rows.value_or(routed_rows)
        return 2 * routed_rows * cols * reduction
    return 0.0


def _source_group_rows(source: OpSpec) -> tuple[int, ...]:
    if rows := source.execution.lowering.matrix_group_rows or source.sharding.group_rows:
        return rows
    if (matrix := source.execution.matrix).present:
        declaration = matrix.value
        grouped_rows = declaration.grouped.value.group_rows if declaration.grouped.present else ()
        if rows := grouped_rows or declaration.expert_rows.value_or(()) or declaration.rows_by_expert.value_or(()):
            return rows
    routing = source.execution.moe.routing_realization
    return routing.value.per_expert_token_counts if routing.present else ()


def _normalization_work(source: OpSpec) -> tuple[int, int, int] | None:
    if source.recipe in {"split_qkv_rmsnorm_mrope_fused", "split_qkv_rmsnorm_rope_fused"}:
        attention = source.execution.attention
        head = attention.head_dim.value_or(attention.rotary_dim.value_or(0))
        rotary_width = attention.rotary_dim.value_or(head)
        qk = {port.port.value: port.shape.value for port in source.ports.tensor_outputs if port.shape.present}
        if head <= 0 or not 0 < rotary_width <= head or not qk.get("query") or not qk.get("key"):
            return None
        heads, remaining = divmod(prod(qk["query"][1:]) + prod(qk["key"][1:]), head)
        if remaining:
            return None
        rows, capture = qk["query"][0], source.capture
        if capture.present and capture.value.graph_physical_query_rows.value_or(-1) == rows:
            rows = capture.value.graph_active_query_rows.value_or(rows)
        alu, reduction, sfu, casts = split_qkv_rotary_work(
            rows, heads, head, rotary_width, rows * prod(qk["gate"][1:]) if "gate" in qk else 0,
            bias=source.execution.pointwise.norm_has_bias.value_or(False),
            narrow=bits_per_elem(source.dtype) < bits_per_elem("fp32"),
        )
        return alu + casts, reduction, sfu
    if source.family not in _NORM_FAMILIES | _FUSED_NORM_QUANT or not source.local_shape:
        return None
    pointwise = source.execution.pointwise
    width = pointwise.reduction_width.value_or(source.local_shape[-1])
    elements = prod(source.local_shape)
    if width <= 0 or elements % width:
        return None
    return rms_work(
        elements // width, width, weighted=pointwise.norm_has_weight.value_or(True),
        bias=pointwise.norm_has_bias.value_or(False), residual=source.family in {"add_rmsnorm", "add_rmsnorm_quant"},
        weight_offset=source.family == SpecializedVectorAbi.UNIT_OFFSET_RMS or bool(pointwise.norm_weight_offset.value_or(0.0)),
        layernorm=source.family == "layernorm",
    )


def _source_rotary_arithmetic(source: OpSpec, dtype: str) -> tuple[int, int]:
    attention, lowering = source.execution.attention, source.execution.lowering
    native = lowering.native_implementation
    abi = next((slot.value.value for slot in (lowering.aclnn_symbol, lowering.native_kind) if slot.present), "")
    abi = abi or lowering.abi_id.value_or("") or (native.value.abi_id.value_or("") if native.present else "")
    abi = abi.removeprefix(CANN_ENTRY_PREFIX)
    shape = attention.prefill_rotary_shape.value_or(source.local_shape)
    head_dim = attention.head_dim.value_or(shape[-1])
    width, heads = attention.rotary_dim.value_or(head_dim), attention.heads.value_or(shape[-2] if len(shape) >= 3 else 1)
    rope = source.semantics.value if source.semantics.present and isinstance(source.semantics.value, RotaryPositionalSemantics) else None
    params = attention.rope_parameters.value_or(RotaryParams(
        width, width, heads, head_dim,
        partial_inplace=source.execution.fusion.fusion_role.text_or("") == "inplace_partial_rotary_mul",
        interleaved=rope is not None and rope.rope_variant == "interleaved_1d",
        coefficient_sections=rope.section_dims if rope and rope.rope_variant == "mrope_3d" else (),
    ))
    inputs = source.ports.tensor_inputs or (native.value.inputs if native.present else ())
    rows = prod(shape[:-1])
    tokens = rows if abi == ROTARY_PRECOMPUTE_ABI else params.token_rows(rows, shape[-1], abi)
    key = next((prod(port.shape.value) for port in inputs if port.port.value in ROTARY_KEY_PORTS and port.shape.present), 0)
    coefficients = next((port.dtype.text_or(params.coefficient_dtype) for port in inputs
                         if port.port.value in ROTARY_COEFFICIENT_PORTS), params.coefficient_dtype)
    output = source.quant.output_dtype.text_or(source.quant.output_format.text_or(dtype))
    return rotary_geometry_work(
        params, tokens, params.num_heads, rotary_key_head_count(params, tokens, key, abi),
        bits_per_elem(dtype) / _BITS_PER_BYTE, bits_per_elem(output) / _BITS_PER_BYTE,
        bits_per_elem(coefficients) / _BITS_PER_BYTE, bits_per_elem("fp32") / _BITS_PER_BYTE, abi,
    )


def _source_vector_arithmetic(source: OpSpec, dtype: str) -> tuple[int, int, int, int] | None:
    shape = source.local_shape
    call = source.execution.attention.attention_contract
    if call.present and call.value.geometry.prolog.present:
        return (*prolog_vector_work(call.value.geometry), 0)
    if is_shared_dequant_swiglu(source.execution.matrix):
        return (*shared_dequant_swiglu_work(*shape), 0)
    if (norm := _normalization_work(source)) is not None:
        alu, reduction, sfu = norm
        if source.family in _FUSED_NORM_QUANT:
            active = source.execution.token_work.expected_rows.value_or(float(prod(shape[:-1])))
            quant_alu, quant_reduce = group_quant_work(active, shape[-1], source.quant.activation_group_size.value_or(0))
            alu, reduction = alu + quant_alu, reduction + quant_reduce
        return alu, reduction, sfu, 0
    kernels = source.execution.kernels.value_or(KernelExecutionDeclarations())
    if (work := declared_vector_arithmetic(kernels.compression_pool, kernels.candidate_merge, kernels.recurrent,
                                           kernels.hyper_connection, kernels.diffusion, kernels.routing)) is not None:
        return work
    activation = source.execution.pointwise.activation
    if source.family in {"activation", "gelu"} and activation.present and activation.value in {"gelu", "gelu_tanh"}:
        alu, sfu = gelu_work(prod(shape), activation.value)
        return alu, 0, sfu, 0
    if source.family == "gdn_gating":
        inputs = {port.port.value: port.dtype.text_or(dtype) for port in source.ports.tensor_inputs}
        outputs = {port.port.value: port.dtype.text_or(dtype) for port in source.ports.tensor_outputs}
        alu, sfu, casts = gdn_gate_work(
            prod(shape), inputs.get("alpha") or inputs.get("a") or dtype,
            inputs.get("beta") or inputs.get("b") or dtype,
            outputs.get("bf16_beta") or outputs.get("activation_beta") or dtype,
        )
        return alu + casts, 0, sfu, 0
    if source.recipe == "delta_gates" and source.execution.recurrent.dk.present:
        alu, sfu = kda_gate_work(shape[0], shape[1], shape[2])
        return alu, 0, sfu, 0
    if source.recipe == "dynamic_quantize" and source.quant.activation_group_size.present:
        active_rows = source.execution.token_work.expected_rows.value_or(float(prod(shape[:-1])))
        return (*group_quant_work(active_rows, shape[-1], source.quant.activation_group_size.value), 0, 0)
    if source.recipe == "sequence_parallel_right_pad" and source.ports.target_layout.present:
        input_rows, width = source.ports.input_shape.value
        return sequence_right_pad_work(input_rows, source.ports.target_layout.value.storage_shape.value[0], width), 0, 0, 0
    if source.recipe in {"router_group_score_top2", "router_group_topk", "router_expert_topk"}:
        rows, selected = shape
        mode: RouterTopkMode = ("group_score" if source.recipe == "router_group_score_top2" else
                                "group_topk" if source.recipe == "router_group_topk" else "expert_topk")
        return 0, 0, 0, router_topk_work(rows, prod(source.ports.input_shape.value[1:]), selected, mode)
    if source.recipe in {"embedding", "markov_embedding"}:
        return (prod(shape[:-1]) if shape else 0), 0, 0, 0
    if source.family == "sigmoid":
        return 0, 0, (prod(shape) if shape else 0), 0
    if source.recipe == "clipped_swiglu_sigmoid":
        alpha = (source.semantics.value.activation.alpha
                 if source.semantics.present and isinstance(source.semantics.value, NormPointwiseSemantics) else 1.0)
        return (prod(shape) * (1 + (alpha != 1.0)) if shape else 0), 0, (prod(shape) if shape else 0), 0
    return None


def _work_entry(owner: OccurrenceKey, source: OpSpec, node: LogicalOpNode | None) -> SubgraphDemandEntry | None:
    replica, stage, die, _ = owner
    op_id = source.op_id
    family = node.semantic_kind if node is not None else source.execution.fusion.fusion_role.text_or(source.family)
    phases, matrix = source.execution.fusion.fusion_phases, source.matrix_flops_typed
    dtype = source.quant.compute_dtype.text_or(source.quant.compute_format.text_or(source.dtype))
    if matrix:
        matrix_terms = tuple((item.dtype.value, item.flops) for item in matrix)
    else:
        declared_flops = _source_matrix_flops(source, family)
        call = source.execution.attention.attention_contract
        if not declared_flops and call.present and call.value.geometry.prolog.present:
            matrix_terms = prolog_projection_work(call.value.geometry, dtype or call.value.geometry.query_dtype)
        else:
            matrix_terms = ((dtype, declared_flops),)
    work: list[SemanticWorkItem] = []

    def add(kind: SemanticWorkKind, dtype: str | DTypeCode, amount: int) -> None:
        if amount:
            work.append(SemanticWorkItem(f"{op_id}:{kind}:{dtype}", kind, parse_dtype_code(dtype), amount,
                                         ("cube",) if kind in CUBE_WORK_KINDS else ("aiv_simd", "aiv_simt"),
                                         replica=replica, pp_stage=stage, die=die))

    is_attention = family != "mla_prolog" and (
        family in _ATTENTION_FAMILIES or source.family in _ATTENTION_FAMILIES
    )
    is_indexer = family in _INDEXER_FAMILIES or source.family in _INDEXER_FAMILIES
    kernels = source.execution.kernels.value_or(KernelExecutionDeclarations())
    scorer = kernels.sparse_indexer
    pooled = scorer.present and scorer.value.pool_indexer.present
    pairs, heads, qk, pv = _attention_work(source) if is_attention else (None, 0, 0, 0)
    if pooled:
        spec = scorer.value
        pool_qk, head_work, sort_work, publication = spec.pool_indexer.value.arithmetic(spec.index_heads, spec.index_dim)
        add("attention_qk", spec.query_dtype, pool_qk)
        add("vector_reduce", spec.query_dtype, head_work)
        add("sort_topk", spec.query_dtype, sort_work)
        add("vector_alu", spec.output_dtype, publication)
    elif is_attention and pairs is not None and qk > 0 and pv > 0 and len(matrix_terms) == 1:
        qk_ops, pv_ops = attention_matrix_work(pairs, heads, qk, pv)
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
    vector = 0.0 if pooled else source.vector_ops
    attention = source.execution.attention
    cache = attention.cache_format
    if (source.family in _CACHE_WORK_FAMILIES and attention.cache_visible.value_or(False) and
            (cache.value.dtype.value == source.dtype and not cache.value.group_size.value_or(0)
             if cache.present else source.family == "cache_store" and vector == source.mte3_bytes)):
        vector = 0.0
    if family == "mla_prolog" and phases:
        vector = max(vector, sum(phase.vector_ops.value_or(0.0) for phase in phases))
    if source.quant.matrix_epilogue.present and len(source.local_shape) == 3:
        rows, cols, _ = source.local_shape
        epilogue = rows * cols * source.quant.matrix_epilogue.value.operations_per_output
        add("matrix_epilogue", source.quant.output_format.text_or(source.dtype), round(epilogue))
        vector = max(0.0, vector - epilogue)
    vector_kind: SemanticWorkKind = "vector_alu"
    if family in _REDUCTION_FAMILIES or source.family in _REDUCTION_FAMILIES or is_attention:
        vector_kind = "vector_reduce"
    elif family in _SFU_FAMILIES:
        vector_kind = "vector_sfu"
    elif family in _SORT_FAMILIES or is_indexer:
        vector_kind = "sort_topk"
    vector_dtype = source.quant.input_dtype.text_or(source.quant.input_format.text_or(source.dtype))
    if is_shared_dequant_swiglu(source.execution.matrix):
        vector_dtype = "fp32"
    if (source.semantics.present and isinstance(source.semantics.value, VectorSemantics)
            and not kernels.hyper_connection.present and source.family not in _MATRIX_FAMILIES):
        for (kind, term_dtype), amount in vector_semantic_work(source.semantics.value.terms).items():
            add(kind, term_dtype, amount)
    elif source.family == "reduce" and source.execution.pointwise.reduction_width.present:
        add("vector_reduce", vector_dtype, reduction_sum_work(prod(source.local_shape), source.execution.pointwise.reduction_width.value))
    elif (arithmetic := _source_vector_arithmetic(source, vector_dtype)) is not None:
        alu, reduction, special, sort = arithmetic
        add("vector_alu", vector_dtype, alu)
        add("vector_reduce", vector_dtype, reduction)
        add("vector_sfu", vector_dtype, special)
        add("sort_topk", vector_dtype, sort)
    elif source.local_shape and (source.execution.attention.prefill_rotary_shape.present or
                                 source.family in {"rotary", "rotary_embedding", "inplace_partial_rotary_mul"}):
        alu, sfu = _source_rotary_arithmetic(source, vector_dtype)
        add("vector_alu", vector_dtype, alu)
        add("vector_sfu", vector_dtype, sfu)
    else:
        add(vector_kind, vector_dtype, round(vector))
    if not work:
        return None
    aic = sum(item.logical_ops for item in work if item.kind in MATRIX_WORK_KINDS)
    aiv = sum(item.logical_ops for item in work if item.kind not in CUBE_WORK_KINDS)
    role = "cache_epilogue" if source.family in _CACHE_WORK_FAMILIES and not aic else "compute"
    return SubgraphDemandEntry(*owner, f"{op_id}:{role}", required_aic_flops=aic, required_aiv_ops=aiv,
                               semantic_work=tuple(work))


def _operand_entries(
    kernel: PhysicalKernelOp, node: LogicalOpNode | None, source: OpSpec | None,
) -> Iterable[SubgraphDemandEntry]:
    src_type: DTypeCode | None = parse_dtype_code(kernel.input_ports[0].dtype) if kernel.input_ports else None
    spec = kernel.spec
    active_rows = None
    for direction, ports, tensors, views in (
        ("input", kernel.input_ports, node.logical_inputs if node is not None else (),
         source.ports.tensor_inputs if source is not None else ()),
        ("output", kernel.output_ports, node.logical_outputs if node is not None else (),
         source.ports.tensor_outputs if source is not None else ()),
    ):
        logical = {tensor.name: tensor for tensor in tensors}
        views_by_port: dict[str, list[TensorGeometry]] = {}
        for view in views:
            views_by_port.setdefault(view.port.value, []).append(view)
        for index, port in enumerate(ports):
            if port.port_name in views_by_port:
                box, full_shape = _operand_box(port.port_name, port.logical_shape, views_by_port[port.port_name])
            else:
                box, full_shape = (), ()
            scale_port = port
            rows = port.logical_shape[0] if port.logical_shape else 0
            if (direction == "output" and isinstance(spec, MoeDispatchKernelSpec) and spec.stage == "dispatch"
                    and spec.routing.present):
                rows = min(rows, spec.routing.value.local_received_tokens)
            if (direction == "input" and isinstance(spec, MatrixKernelSpec) and spec.grouped.present
                    and port.scale_plane == "per_token_fp32" and port.scale_shape[:1] == port.logical_shape[:1]):
                if active_rows is None:
                    grouped = spec.grouped.value
                    group_rows = grouped.group_rows
                    if not group_rows and grouped.routing.present:
                        group_rows = grouped.routing.value.per_expert_token_counts
                    active_rows = sum(group_rows) if group_rows else spec.m
                rows = min(rows, active_rows)
            if port.logical_shape and port.scale_shape and rows != port.logical_shape[0]:
                scale_port = replace(
                    port, logical_shape=(rows, *port.logical_shape[1:]),
                    scales=replace(port.scales, shape=(rows, *port.scale_shape[1:])),
                )
            scale = invocation_tensor_scale_demand(spec, scale_port, box=box, full_shape=full_shape)
            if direction == "input" and not scale.present:
                scale = implicit_weight_scale_demand(kernel, port, box=box, full_shape=full_shape)
            tensor = logical.get(port.port_name)
            port_dtype = parse_dtype_code(port.dtype)
            transitions: dict[PrecisionTransition, None] = {}
            if tensor is not None and tensor.dtype != port_dtype:
                transitions[PrecisionTransition(tensor.dtype, port_dtype)] = None
            if direction == "output" and index == 0 and src_type is not None and src_type != port_dtype:
                transitions[PrecisionTransition(src_type, port_dtype)] = None
            yield SubgraphDemandEntry(
                *kernel.subgraph_source_key, f"{kernel.occurrence_key[-1]}:{direction}:{index}:{port.port_name}",
                required_payload_bytes=tensor.logical_bytes if tensor is not None
                and tensor.dtype == port_dtype and tensor.shape == port.logical_shape else port.payload_bytes,
                required_scale_bytes=scale.value.required_physical_scale_bytes if scale.present else 0,
                scale_demands=scale.entries, address_runs=tensor_address_runs(
                    bits_per_elem(port.dtype), port.payload_bytes, box, full_shape,
                ),
                precision_transitions=tuple(transitions),
            )


def _source_scale_entries(source: OpSpec, owner: OccurrenceKey) -> Iterable[SubgraphDemandEntry]:
    quant = source.quant
    weight_bytes = ceil(quant.weight_scale_bytes.value_or(0.0))
    logical_weight_bytes = weight_bytes
    weight_format = quant.weight_scale_format.text_or("")
    weight_domain = "shard_local_requant"
    group, pack = quant.scale_group.value_or(0), 1
    group_rows = _source_group_rows(source)
    if quant.weight_storage_format.present and len(source.local_shape) == 3 and source.local_shape[0]:
        fmt = quant.weight_storage_format.value
        if fmt.scale_elem_bits:
            _, cols, reduction = source.local_shape
            shape: tuple[int, ...] = (cols, reduction)
            if group_rows:
                shape = (sum(rows > 0 for rows in group_rows), *shape)
            _, physical, _ = fmt.physical_bytes(shape)
            _, logical_weight_bytes, _ = replace(fmt, scale_pack_multiple=1).physical_bytes(shape)
            weight_bytes = max(weight_bytes, physical)
            weight_format = fmt.scale_dtype.value if isinstance(fmt.scale_dtype, DTypeCode) else fmt.scale_dtype
            weight_domain = fmt.scale_domain
            group, pack = fmt.group_shape[-1], fmt.scale_pack_multiple
    elif weight_format not in {"", "none"} and quant.weight_scale_shape.present:
        shape = quant.weight_scale_shape.value
        if group_rows and len(shape) > 1 and shape[0] == len(group_rows):
            shape = (sum(rows > 0 for rows in group_rows), *shape[1:])
        bits = prod(shape) * bits_per_elem(weight_format)
        weight_bytes = (bits + _BYTE_ROUND_UP) // _BITS_PER_BYTE
        logical_weight_bytes = weight_bytes
        if weight_format in _PACKED_SCALE_FORMATS:
            block = source.precision_abi.value.weight_block if source.precision_abi.present else ()
            group, pack = block[-1] if block else _MX_SCALE_GROUP, _MX_SCALE_PACK
    elif quant.matrix_epilogue.present and weight_format not in _PACKED_SCALE_FORMATS:
        weight_bytes = ceil(quant.matrix_epilogue.value.column_scale_bytes)
        logical_weight_bytes = weight_bytes
    elif source.precision_abi.present and len(source.local_shape) == 3:
        precision = source.precision_abi.value
        rows, cols, reduction = source.local_shape
        scale_dtype = precision.weight_scale_dtype
        if min(rows, cols, reduction) > 0 and scale_dtype not in {"", "none"}:
            packed = scale_dtype in _PACKED_SCALE_FORMATS
            block_rows, block_cols = precision.weight_block or (1, _MX_SCALE_GROUP if packed else reduction)
            experts = sum(count > 0 for count in group_rows) if group_rows else 1
            pack = _MX_SCALE_PACK if packed else 1
            logical_weight_bytes, weight_bytes = projection_scale_bytes(
                experts, cols, reduction, block_rows, block_cols, bits_per_elem(scale_dtype), pack,
            )
            weight_format, group = scale_dtype, block_cols
            weight_domain = "global_pre_shard" if packed else "shard_local_requant"
        elif not min(rows, cols, reduction):
            weight_bytes = 0
    if weight_bytes:
        yield SubgraphDemandEntry(
            *owner, f"{source.op_id}:weight_scale", required_scale_bytes=weight_bytes,
            scale_demands=(SubgraphScaleDemand(
                "weight", weight_format, weight_domain, logical_weight_bytes, weight_bytes, group, pack,
                address_runs=active_group_scale_runs(group_rows, weight_bytes),
            ),),
        )
    activation_format = quant.activation_scale_format.text_or(quant.scale_format.text_or(""))
    activation_shape = quant.activation_scale_shape.value_or(())
    activation_bytes = ceil(quant.activation_scale_bytes.value_or(0.0))
    if activation_format and activation_shape:
        bits = bits_per_elem(activation_format)
        activation_bytes = max(activation_bytes, (prod(activation_shape) * bits + _BYTE_ROUND_UP) // _BITS_PER_BYTE)
    packed_activation = activation_format in _PACKED_SCALE_FORMATS
    if activation_bytes:
        yield SubgraphDemandEntry(
            *owner, f"{source.op_id}:activation_scale", required_scale_bytes=activation_bytes,
            scale_demands=(SubgraphScaleDemand(
                "activation", activation_format, "shard_local_requant", activation_bytes, activation_bytes,
                quant.activation_group_size.value_or(_MX_SCALE_GROUP if packed_activation else 0),
                _MX_SCALE_PACK if packed_activation else 1,
            ),),
        )


def _source_precision_transitions(source: OpSpec, node: LogicalOpNode) -> tuple[PrecisionTransition, ...]:
    inputs: dict[str, DTypeCode] = {
        view.port.value: view.dtype.value for view in source.ports.tensor_inputs if view.dtype.present
    }
    for tensor in node.logical_inputs:
        inputs.setdefault(tensor.name.rsplit(".", 1)[-1], tensor.dtype)
    transitions: dict[PrecisionTransition, None] = {
        PrecisionTransition(inputs[req.port.value], req.dtype): None
        for req in source.port_precision_reqs
        if req.port.value in inputs and inputs[req.port.value] != req.dtype
    }
    if is_shared_dequant_swiglu(source.execution.matrix):
        return tuple(transitions | {PrecisionTransition(DTypeCode.INT32, DTypeCode.FP32): None, PrecisionTransition(DTypeCode.FP32, DTypeCode.INT8): None})
    if source.family in _PRECISION_FAMILIES:
        quant = source.quant
        input_dtype = node.logical_inputs[0].dtype.value if node.logical_inputs else source.dtype
        output_dtype = node.logical_outputs[0].dtype.value if node.logical_outputs else source.dtype
        src = quant.input_dtype.text_or(quant.input_format.text_or(input_dtype))
        dst = quant.output_dtype.text_or(quant.output_format.text_or(output_dtype))
        if src and dst and src != dst:
            transitions[PrecisionTransition(parse_dtype_code(src), parse_dtype_code(dst))] = None
    if source.quant.matrix_epilogue.present and source.precision_abi.present:
        precision = source.precision_abi.value
        if precision.accum_dtype and precision.output_dtype and precision.accum_dtype != precision.output_dtype:
            transitions[PrecisionTransition(parse_dtype_code(precision.accum_dtype), parse_dtype_code(precision.output_dtype))] = None
    return tuple(transitions)


def _source_boundary_entries(
    owner: OccurrenceKey, source: OpSpec, node: LogicalOpNode, *, published: frozenset[str],
) -> Iterable[SubgraphDemandEntry]:
    alias = not source.ports.materialized.value_or(False) and (
        source.ports.alias_of.present or source.family in {"alias", "view", "slice_view", "tensor_view"}
    )
    if not (alias or published or node.is_component_exit):
        return
    output_names = {output.name for output in node.logical_outputs}
    for output in node.logical_outputs:
        name = output.name.removeprefix(f"{source.op_id}.")
        exit_needed = output.name in published if published else node.is_component_exit
        roles = tuple(role for role, needed in (("alias", alias), ("exit", exit_needed)) if needed)
        runs = source_output_address_runs(source, name, output.shape, output.dtype, output.logical_bytes)
        valid_prefix = output.name.endswith(".valid") and output.name.removesuffix(".valid") in output_names
        for role in roles:
            yield SubgraphDemandEntry(
                *owner, f"{source.op_id}:{role}:{name}", required_payload_bytes=output.logical_bytes,
                address_runs=runs, payload_dtype=output.dtype, payload_shape=Slot.of(output.shape),
                bound_output_port=name.removesuffix(".valid") if valid_prefix else "",
                payload_prefix_view=valid_prefix,
            )


def source_output_address_runs(
    source: OpSpec, name: str, shape: tuple[int, ...], dtype: str, payload_bytes: int,
) -> tuple[RegionAddressRun, ...]:
    views = (*source.ports.tensor_outputs, *source.ports.source_views)
    box, full_shape = _operand_box(name, shape, views)
    return tensor_address_runs(bits_per_elem(dtype), payload_bytes, box, full_shape)


def freeze_pre_contraction_demand(
    graph: LogicalModelGraph, sources: Sequence[RankOps], *,
    die_by_replica_stage: Mapping[tuple[int, int], int],
    contracted_nodes: Mapping[tuple[int, str], LogicalOpNode] | None = None,
    fused_members: frozenset[tuple[int, str]] = frozenset(),
    prolog_members: frozenset[tuple[int, str]] = frozenset(),
) -> SubgraphDemandLedger:
    """Commit admitted source roles before lowering, using the compiler's topology owners."""
    logical = {(replica, node.op_id): node for replica, nodes in graph.nodes_by_rank for node in nodes}
    published: dict[tuple[int, str], set[str]] = {}
    for occurrence, name, _, _, _ in graph.published_outputs:
        published.setdefault(occurrence, set()).add(name)
    entries: list[SubgraphDemandEntry] = []
    recovered = contracted_nodes or {}
    for rank in sources:
        for source in rank.ops:
            source_key = rank.replica, source.op_id
            node = recovered.get(source_key) or logical.get(source_key)
            die = die_by_replica_stage.get((rank.replica, source.stage))
            if node is None or die is None:
                raise ModelingError(f"subgraph_demand_source_unbound:{source_key}:{source.stage}")
            owner = rank.replica, source.stage, die, source.op_id
            if (work := _work_entry(owner, source, node)) is not None:
                entries.append(work)
            entries.extend(
                _bind_prolog_scale_role(source, item) if source_key in prolog_members else
                _bind_fused_scale_role(source, item) if source_key in fused_members else item
                for item in _source_scale_entries(source, owner)
            )
            if transitions := _source_precision_transitions(source, node):
                entries.append(SubgraphDemandEntry(*owner, f"{source.op_id}:precision", precision_transitions=transitions))
            entries.extend(_source_boundary_entries(owner, source, node, published=frozenset(published.get(source_key) or ())))
    return SubgraphDemandLedger.from_entries(tuple(entries))


def _bind_fused_scale_role(source: OpSpec, entry: SubgraphDemandEntry) -> SubgraphDemandEntry:
    operand, = entry.scale_demands
    member = source.op_id.rsplit(".", 1)[-1]
    if operand.role == "weight":
        bindings = {"expert_up": "weight1", "expert_down": "weight2", "gate_up": "shared_weight1", "down": "shared_weight2"}
    else:
        bindings = {"pack": "dispatch_source", "quantize": "dispatch_source", "dispatch": "dispatch_received",
                    "expert_up": "dispatch_received", "expert_down": "down_activation", "gate_up": "shared_activation",
                    "down": "shared_down_activation"}
    binding = bindings.get(member)
    return replace(entry, scale_demands=(replace(operand, binding=Slot.of(PortName(binding))),)) if binding else entry


def _bind_prolog_scale_role(source: OpSpec, entry: SubgraphDemandEntry) -> SubgraphDemandEntry:
    operand, = entry.scale_demands
    member = source.op_id.rsplit(".", 1)[-1]
    if operand.role == "weight":
        bindings = {"q_a": "weight_dq", "kv_a": "weight_dkv_kr", "q_b": "weight_uq_qr"}
        binding = bindings.get(member)
    else:
        binding = "token_x" if member in {"q_a", "kv_a"} else "query_norm_out"
    return replace(entry, scale_demands=(replace(operand, binding=Slot.of(PortName(binding))),)) if binding else entry


def derive_subgraph_demand_ledger(
    graph: LogicalModelGraph, sources: Sequence[RankOps], kernels: Iterable[PhysicalKernelOp],
) -> SubgraphDemandLedger:
    """Bind independent executable-source work and the legacy physical operand ledger."""
    logical = {(replica, node.op_id): node for replica, nodes in graph.nodes_by_rank for node in nodes}
    executable = {(rank.replica, op.stage, op.op_id): op for rank in sources for op in rank.ops}
    bound = {(replica, stage, op_id): kernel for kernel in kernels
             for replica, stage, _, op_id in (kernel.occurrence_key,)}
    if missing := executable.keys() - bound.keys():
        raise ModelingError(f"subgraph_demand_source_unbound:{min(missing)}")
    entries: list[SubgraphDemandEntry] = []
    for (replica, stage, op_id), kernel in bound.items():
        source_id = kernel.subgraph_source_key[-1]
        source = executable.get((replica, stage, op_id))
        node = logical.get((replica, op_id))
        if source is not None:
            owner = replica, stage, kernel.occurrence_key[2], source.contraction_source_ids[-1]
            if (work := _work_entry(owner, source, node)) is not None:
                entries.append(work)
        entries.extend(_operand_entries(kernel, logical.get((replica, source_id)), source))
    return SubgraphDemandLedger.from_entries(tuple(entries))


def bind_implicit_weight_scale_declaration(kernel: PhysicalKernelOp, source: OpSpec) -> PhysicalKernelOp:
    """Record the matrix ABI's separately packed scale bytes on the invocation."""
    weight = next((port for port in kernel.input_ports if port.port_name == "weight"), None)
    if weight is None:
        return kernel
    box, full_shape = _operand_box(weight.port_name, weight.logical_shape, source.ports.tensor_inputs)
    demand = implicit_weight_scale_demand(kernel, weight, box=box, full_shape=full_shape)
    if not demand.present:
        return kernel
    return replace(kernel, implicit_weight_scale_bytes=demand.value.required_physical_scale_bytes)


_RankKernels = tuple[tuple[int, tuple[PhysicalKernelOp, ...]], ...]


def project_subgraph_demand(
    ledger: Slot[SubgraphDemandLedger], original: _RankKernels, retained: _RankKernels, *,
    lineage_remap: Mapping[OccurrenceKey, OccurrenceKey] | None = None,
    output_remap: Mapping[tuple[OccurrenceKey, str], str] | None = None,
) -> Slot[SubgraphDemandLedger]:
    """Carry source work and surviving operand obligations through an executable projection."""
    if not ledger.present:
        return EMPTY_SLOT
    remap = lineage_remap or {}
    outputs = output_remap or {}
    live = {kernel.occurrence_key: kernel for _, kernels in retained for kernel in kernels}
    target_indices = {
        (key, direction): {port.port_name: index for index, port in enumerate(ports)}
        for key in set(remap.values()) if (kernel := live.get(key)) is not None
        for direction, ports in (("input", kernel.input_ports), ("output", kernel.output_ports))
    }
    by_role = {((entry.replica, entry.pp_stage, entry.die, entry.source_id), entry.semantic_role): entry
               for entry in ledger.value.entries}
    projected: list[SubgraphDemandEntry] = []
    for _, kernels in original:
        for kernel in kernels:
            occurrence = kernel.occurrence_key
            contracted = occurrence in remap
            target = live.get(remap[occurrence] if contracted else occurrence)
            if target is None:
                continue
            old_id, new_id = occurrence[-1], target.occurrence_key[-1]
            source_id = target.subgraph_source_key[-1]
            work = by_role.get((kernel.subgraph_source_key, f"{old_id}:compute"))
            if work is None:
                work = by_role.get((kernel.subgraph_source_key, f"{old_id}:cache_epilogue"))
            if work is not None:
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
                    if contracted and name not in indices:
                        continue
                    role = f"{old_id}:{direction}:{index}:{port.port_name}"
                    if (entry := by_role.get((kernel.subgraph_source_key, role))) is not None:
                        projected.append(replace(
                            entry, source_id=source_id,
                            semantic_role=f"{new_id}:{direction}:{indices[name] if contracted else index}:{name}",
                        ))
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
    previous = dict(ledger.value.lineage)
    prior_kernels = {kernel.occurrence_key for _, kernels in original for kernel in kernels}
    candidates: dict[OccurrenceKey, OccurrenceKey] = {}
    ambiguous: set[OccurrenceKey] = set()
    live = {kernel.occurrence_key for _, kernels in retained for kernel in kernels}
    for _, kernels in retained:
        for kernel in kernels:
            replica, stage, die, _ = kernel.occurrence_key
            for source in kernel.source_logical_ids:
                key = replica, stage, die, source
                if key in candidates and candidates[key] != kernel.occurrence_key:
                    ambiguous.add(key)
                candidates[key] = kernel.occurrence_key
    projected = []
    bindings: dict[OccurrenceKey, OccurrenceKey] = {}
    explicit = lineage_remap or {}
    port_aliases = output_remap or {}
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
    "project_frozen_subgraph_demand", "project_subgraph_demand", "select_component_exit_publication",
    "source_output_address_runs",
)
