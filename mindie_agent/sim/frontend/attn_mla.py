# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Canonical clean-sheet L5 MLA / DSA / MQSMLA / TurboQuant attention capsule.

[Role] Emit typed SSA ``LogicalOpNode`` graphs for all orthogonal Multi-Head
  Latent Attention mechanisms:
  * Policy-driven ``MLAPO`` (``aclnnMlaPreprocess`` on A3) and fused
    ``MlaPrologV3WeightNz`` / ``MlaPrologV4WeightNz`` (A3/A5, RC1/Nightly)
    strictly governed by ``ResolvedScenario`` & ``ResolvedStep``;
  * Standard Prefill & Decode MLA (Q-LoRA and direct-Q, BF16 / static W8A8 /
    dynamic W8A8 / FP8 / MXFP8);
  * Dynamic Sparse Attention (DSA) Lightning Indexer with ``topk_indices``,
    ``paired_sfa`` allocator-vs-kernel block geometry, and
    ``sfa_dcp_sharded_indexer``;
  * Multi-Query Sparse MLA (MQSMLA ``latent_mqa`` + ``window_compressed``
    dual sliding-window & compressed banks + optional KV compressor +
    factorized ``wo_a``/``wo_b``);
  * TurboQuant 4-bit multi-plane compressed KV + scale heterogeneous multi-
    output via Wave 0 SSA ``cache_store_multi``;
  * Hybrid KDA-MLA layers (optional ``mla_do_rope=False`` & ``mla_output_gate``).

  Strictly applies ``ir/tensor_geometry.py`` four-layer geometry on every
  rotary and paged-cache port:
  * 4D ``sin/cos`` ``(T, 1, 1, D_rope)`` on ``abi_physical_view`` (and inside
    ``MlaPreprocess`` 4D ABI declarations, fixing legacy 2D/3D mismatches);
  * 4D paged ``kv_cache`` / ``kv_cache_out`` / ``kr_cache_out`` /
    ``index_cache`` / ``ori_kv`` / ``cmp_kv`` / ``kv_scales`` where
    ``allocated_storage`` and 4D ``abi_physical_view`` carry the resident pool
    while ``step_access_footprint`` strictly tracks active ``seq_lens`` (capped
    by ``index_topk`` under DSA).
[Invariants] Strictly L5; zero model-name branching (AG014); never
  self-certifies source obligations — all KV/index/conv write-backs are
  expressed exclusively via SSA ``state_aliases``.
[Timeouts & Locks] Pure in-memory SSA graph emission; no I/O or locks.
[Side-Effect Policy] Appends detached explain nodes to ``ExplainAccumulator``.
"""
from __future__ import annotations

from dataclasses import replace
from math import ceil
from typing import Literal

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.catalog.context_parallel import is_v41_replicated_cache_model
from mindie_agent.sim.hub.lowering import project_logical_nodes
from mindie_agent.sim.ir.affine_legalize import AffinePortRealization
from mindie_agent.sim.ir.bindings import BufferName, CacheDtypeBinding, DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    ContextParallelParams,
    MlaParams,
    MlaPrologParams,
    PagedAttentionParams,
    visible_sequence_pairs,
)
from mindie_agent.sim.ir.logical_graph import (
    LogicalOpNode,
    PortFourLayerGeometry,
    StateAliasSpec,
    StateHandleId,
    TensorSpec,
)
from mindie_agent.sim.ir.op_contracts import (
    AttentionTensorView,
    CacheRepresentation,
    ControlEdgeRecord,
    KvPortGeometry,
    OpPortContract,
    OpQuantContract,
    PhysicalCaptureDeclaration,
    PortBindingRecord,
    SequenceLengthPair,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    AttentionIndexGeometry,
    NativeCallDeclaration,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_enums import FaQuantMode, parse_metadata_schedule, parse_numeric_format
from mindie_agent.sim.ir.op_execution_contracts import (
    NativeAttentionContract,
    OpAttentionContract,
    OpLoweringContract,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    KernelExecutionDeclarations,
    MatrixExecutionDeclaration,
    OperandExecutionDeclaration,
)
from mindie_agent.sim.ir.op_semantics import (
    CastConversionSpec,
    ReductionOrderKind,
    ReductionTreeSpec,
    RotaryPositionalSemantics,
    RoundingMode,
    SaturationMode,
    TensorPortContract,
    VectorSemantics,
    VectorTermBinding,
)
from mindie_agent.sim.ir.tensor_geometry import rotary_sincos_four_layer_geometry
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.common import align_up, dtype_bytes
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue
from mindie_agent.sim.spec.overrides import is_set

from .attn_mla_indexer import (
    CompressorPoolPatch,
    IndexerBuildResult,
    MlaPrologMode,
    MlaQuantProfile,
    ShardedMergeNodePatch,
    build_mla_prolog_port_geometries,
    build_mlapo_native_call_4d,
    emit_dsa_indexer_subgraph,
    emit_mqsmla_dual_bank_cache,
    emit_turboquant_multi_plane_cache,
    is_mqsmla_plan,
    is_sparse_mla_plan,
    make_paged_kv_geom,
    prolog_cache_mode,
    prolog_native_symbol,
    prolog_query_quant_mode,
    resolve_effective_kv_lens,
    resolve_mla_linear_quant_profile,
    resolve_mla_prolog_mode,
    resolve_mla_quant_profile,
    uses_fused_sparse_projections,
    validate_mla_ngp_contracts,
)
from .common import (
    ExplainAccumulator,
    LayerBuildContext,
    build_capture_declaration,
    make_op_family,
    patch_node_in_list,
)

_AttnVariant = Literal["mla_prefill", "mla_decode", "paged_mla", "flash_mla", "mqsmla_v41", "dsa_sparse_mla"]


def _use_explicit_quant_gemm(qprof: MlaQuantProfile) -> bool:
    return qprof.is_static_w8a8 or qprof.is_dynamic_w8a8 or qprof.is_mxfp8


def _quantize_act(
    builder: LogicalGraphBuilder, tensor: TensorValue, qprof: MlaQuantProfile, stem: str,
    *, exact_name: str | None = None,
) -> TensorValue:
    if qprof.is_dynamic_w8a8 or qprof.is_static_w8a8:
        q_name = exact_name or f"{stem}_act_quant"
        return builder.dynamic_quant(tensor, dtype=DTypeCode.INT8, scale_dtype=DTypeCode.FP32, name=q_name).payload
    if qprof.is_mxfp8:
        q_name = exact_name or f"{stem}_mx_quant"
        return builder.dynamic_mx_quant(tensor, dtype=DTypeCode.FP8_E4M3, scale_dtype=DTypeCode.FP8_E8M0, name=q_name).payload
    return tensor


def _linear(
    builder: LogicalGraphBuilder,
    tensor: TensorValue,
    *,
    out_dim: int,
    in_dim: int,
    qprof: MlaQuantProfile,
    name: str,
    cap_decl: Slot[PhysicalCaptureDeclaration],
) -> TensorValue:
    explicit_q = _use_explicit_quant_gemm(qprof)
    return builder.matmul(tensor, weight_shape=(out_dim, in_dim), transpose_b=True, weight_dtype=Slot.of(qprof.weight_dtype) if explicit_q else EMPTY_SLOT, compute_dtype=Slot.of(qprof.weight_dtype) if explicit_q else EMPTY_SLOT, output_dtype=Slot.of(qprof.act_dtype) if explicit_q else EMPTY_SLOT, name=name, capture=cap_decl, )


def _build_prolog_v3_v4_outputs_call(
    *,
    symbol: str,
    tokens: int,
    local_q_heads: int,
    q_lora: int,
    kv_lora: int,
    rope_dim: int,
    qprof: MlaQuantProfile,
    query_norm_dtype: DTypeCode = DTypeCode.BF16,
) -> NativeCallDeclaration:
    """Declare heterogeneous outputs for ``MlaPrologV3WeightNz`` / ``MlaPrologV4WeightNz``."""
    bf16 = DTypeCode.BF16
    dq_dt, dq_shape = ((DTypeCode.FP8_E8M0, (tokens, max(1, ceil(q_lora / 32)))) if qprof.is_mxfp8 else (DTypeCode.FP32, (tokens, 1)) )
    return NativeCallDeclaration(
        outputs=(
            TensorGeometry(PortName("query_out"), Slot.of(bf16), Slot.of((tokens, local_q_heads, kv_lora))),
            TensorGeometry(PortName("query_rope_out"), Slot.of(bf16), Slot.of((tokens, local_q_heads, rope_dim))),
            TensorGeometry(PortName("query_norm_out"), Slot.of(query_norm_dtype), Slot.of((tokens, q_lora))),
            TensorGeometry(PortName("dequant_scale_q_norm_out"), Slot.of(dq_dt), Slot.of(dq_shape)),
        ),
        native_kinds=(symbol,),
    )


def _emit_fused_prolog_branch(
    builder: LogicalGraphBuilder,
    ctx: LayerBuildContext,
    *,
    normed: TensorValue,
    prolog_mode: MlaPrologMode,
    qprof: MlaQuantProfile,
    local_q_heads: int,
    q_lora: int,
    kv_lora: int,
    nope_dim: int,
    rope_dim: int,
    has_indexer: bool,
    attn_phase: Literal["prefill", "decode"],
    cap_decl: Slot[PhysicalCaptureDeclaration],
) -> tuple[
    TensorValue, TensorValue, TensorValue, TensorValue,
    AttentionKernelSpec, StateAliasSpec, tuple[PortFourLayerGeometry, ...], NativeCallDeclaration | None,
]:
    """Emit fused ``MlaPreprocess`` (A3 MLAPO) or ``MlaPrologV3``/``V4`` with 4D ABI ports."""
    rctx, plan = ctx.replica_ctx, ctx.plan
    tokens, hidden = rctx.active_tokens, rctx.model.hidden_size
    kv_latent_width = kv_lora + rope_dim
    prolog_sym = prolog_native_symbol(prolog_mode)

    kv_state_id = StateHandleId(f"{ctx.prefix}.kv_latent")
    builder.declare_state(kv_state_id, "kv_latent", initial_version=0, native_layer_id=Slot.of(ctx.layer_idx))
    kv_alias = builder.advance_state_alias(kv_state_id, alias_kind="paged_slot_scatter", backing_pool_id=Slot.of(BufferName(f"{ctx.prefix}.mla_kv_pool")), )

    if prolog_mode == "mlapo":
        full_call = build_mlapo_native_call_4d(tokens=tokens, hidden=hidden, local_q_heads=local_q_heads, q_lora=q_lora, kv_lora=kv_lora, nope_dim=nope_dim, rope_dim=rope_dim, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size, )
        prolog_outs = builder.native_vector(inputs=((PortName("input"), normed),), family=OpFamilyId("mla_prolog"), native_call=Slot.of(full_call), name="mla_prolog.native", capture=cap_decl, )
        q_absorbed_3d, kv_stored, q_rope_out, _kr_out, q_normed = prolog_outs
        lowering_native_call: NativeCallDeclaration | None = full_call
    else:
        a3_int8_kv = qprof.kv_dtype == DTypeCode.INT8 and rctx.scenario.hardware.arch_family == "A3"
        out_call = _build_prolog_v3_v4_outputs_call(symbol=prolog_sym, tokens=tokens, local_q_heads=local_q_heads, q_lora=q_lora, kv_lora=kv_lora, rope_dim=rope_dim, qprof=qprof, )
        prolog_outs = builder.native_vector(inputs=((PortName("token_x"), normed),), family=OpFamilyId("mla_prolog"), native_call=Slot.of(out_call), name="mla_prolog.native", capture=cap_decl, )
        q_absorbed_3d, q_rope_out, q_normed, _q_norm_scale = prolog_outs
        kv_stored = q_absorbed_3d if a3_int8_kv else q_rope_out
        lowering_native_call = None

    prolog_params = MlaPrologParams(
        hidden_size=hidden, q_lora_rank=q_lora, kv_lora_rank=kv_lora,
        qk_nope_head_dim=nope_dim, qk_rope_head_dim=rope_dim,
        weight_quant_mode=qprof.weight_quant_mode, kv_cache_quant_mode=qprof.kv_cache_quant_mode,
        query_quant_mode=prolog_query_quant_mode(qprof), cache_mode=prolog_cache_mode(prolog_mode, qprof),
        do_rope=bool(plan.mla_do_rope), batch_seq_fused=False,
        emit_query_norm_out=has_indexer or prolog_mode == "mlapo",
    )
    prolog_query_dt = (DTypeCode.INT8 if (prolog_mode != "mlapo" and (qprof.is_static_w8a8 or qprof.is_dynamic_w8a8)) else DTypeCode.FP8_E4M3 if (prolog_mode != "mlapo" and qprof.is_mxfp8) else DTypeCode.BF16 )
    prolog_spec = AttentionKernelSpec(
        variant="mla_prolog", phase=attn_phase, batch_size=len(rctx.q_lens), query_tokens=tokens,
        num_q_heads=local_q_heads, num_kv_heads=1, head_dim=kv_latent_width, v_head_dim=kv_lora,
        sequences=tuple((q, c) for q, c in zip(rctx.q_lens, rctx.seq_lens, strict=True)),
        causal=not plan.noncausal_attention, kv_layout="PA_BSND", kv_dtype=qprof.kv_dtype,
        query_dtype=prolog_query_dt, output_dtype=DTypeCode.BF16, prolog=Slot.of(prolog_params),
    )
    prolog_geoms = build_mla_prolog_port_geometries(
        prefix=ctx.prefix, tokens=tokens, q_lens=rctx.q_lens, local_q_heads=local_q_heads,
        kv_lora=kv_lora, rope_dim=rope_dim, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size,
        max_model_len=rctx.scenario.capacity.max_model_len, act_dtype=qprof.act_dtype,
        kv_dtype=qprof.kv_dtype, prolog_mode=prolog_mode, do_rope=bool(plan.mla_do_rope),
    )
    return q_absorbed_3d, q_rope_out, kv_stored, q_normed, prolog_spec, kv_alias, prolog_geoms, lowering_native_call


def _patch_fused_prolog_node(
    nodes: list[LogicalOpNode],
    *,
    op_id: str,
    prolog_mode: MlaPrologMode,
    prolog_spec: AttentionKernelSpec,
    prolog_alias: StateAliasSpec,
    prolog_geoms: tuple[PortFourLayerGeometry, ...],
    lowering_native_call: NativeCallDeclaration | None,
    qprof: MlaQuantProfile,
    cap_decl: Slot[PhysicalCaptureDeclaration],
) -> None:
    """Attach typed ``NativeAttentionContract``, 4D ``PortFourLayerGeometry``, and SSA ``state_aliases``."""
    sym_name = SymbolName(prolog_native_symbol(prolog_mode))
    for idx in range(len(nodes) - 1, -1, -1):
        node = nodes[idx]
        if node.op_id != op_id:
            continue
        p = prolog_spec.prolog.value
        new_attn = OpAttentionContract(
            attention_contract=Slot.of(NativeAttentionContract(abi=sym_name, geometry=prolog_spec)),
            kv_layout=Slot.of("PA_BBND"), query_rows=Slot.of(prolog_spec.query_tokens),
            heads=Slot.of(prolog_spec.num_q_heads), head_dim=Slot.of(prolog_spec.head_dim),
            v_head_dim=Slot.of(prolog_spec.v_head_dim), kv_lora_rank=Slot.of(p.kv_lora_rank),
            rotary_dim=Slot.of(p.qk_rope_head_dim), cache_kind=Slot.of("mla"), direct_cache_write=Slot.of(True),
        )
        new_low = OpLoweringContract(native_kind=Slot.of(sym_name), native_kinds=(sym_name,), native_call=Slot.of(lowering_native_call) if lowering_native_call is not None else EMPTY_SLOT, )
        new_quant = OpQuantContract(
            input_dtype=Slot.of(DTypeCode.BF16), weight_dtype=Slot.of(qprof.weight_dtype),
            compute_dtype=Slot.of(prolog_spec.query_dtype), query_dtype=Slot.of(prolog_spec.query_dtype),
            kv_cache_dtype=Slot.of(prolog_spec.kv_dtype), output_dtype=Slot.of(prolog_spec.output_dtype),
            norm_parameter_dtype=Slot.of(DTypeCode.BF16),
        )
        nodes[idx] = replace(
            node, quant_role="attention", quant=new_quant,
            logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(sym_name), qk_rope_head_dim=Slot.of(p.qk_rope_head_dim)),
            execution=replace(node.execution, attention=new_attn, lowering=new_low),
            port_geometries=prolog_geoms, state_aliases=(prolog_alias,),
            capture=cap_decl if cap_decl.present else node.capture,
        )
        return


def _patch_node_geoms_and_quant(
    nodes: list[LogicalOpNode],
    op_id: str,
    *,
    extra_port_geometries: tuple[PortFourLayerGeometry, ...] = (),
    fa_quant_mode: Slot[FaQuantMode] = EMPTY_SLOT,
    kv_dtype: Slot[DTypeCode] = EMPTY_SLOT,
    cache_representations: tuple[CacheRepresentation, ...] = (),
    compress_ratio: Slot[int] = EMPTY_SLOT,
    sel_topk: Slot[int] = EMPTY_SLOT,
    context_rows: Slot[int] = EMPTY_SLOT,
    attention_tensor_view: Slot[AttentionTensorView] = EMPTY_SLOT,
    sequences_include_query: Slot[bool] = EMPTY_SLOT,
    selection_index_read_bytes: Slot[float] = EMPTY_SLOT,
    local_pairs: Slot[int] = EMPTY_SLOT,
) -> None:
    """Attach typed port geometries and MLA/MQSMLA/TurboQuant attention attrs onto an emitted node."""
    for idx in range(len(nodes) - 1, -1, -1):
        node = nodes[idx]
        if node.op_id != op_id:
            continue
        attrs = node.logical_attrs
        attn = node.execution.attention
        if fa_quant_mode.present:
            attrs = replace(attrs, fa_quant_mode=fa_quant_mode)
        if kv_dtype.present:
            attrs = replace(attrs, kv_dtype=kv_dtype)
        if selection_index_read_bytes.present:
            attrs = replace(attrs, selection_index_read_bytes=selection_index_read_bytes)
        if cache_representations:
            attn = replace(attn, cache_representations=cache_representations)
        if compress_ratio.present:
            attn = replace(attn, compress_ratio=compress_ratio)
        if sel_topk.present:
            attn = replace(attn, sel_topk=sel_topk)
        if context_rows.present:
            attn = replace(attn, context_rows=context_rows)
        if attention_tensor_view.present:
            attn = replace(attn, attention_tensor_view=attention_tensor_view)
        if sequences_include_query.present:
            attn = replace(attn, sequences_include_query=sequences_include_query)
        if local_pairs.present:
            attn = replace(attn, local_pairs=local_pairs)
        geoms = (*node.port_geometries, *extra_port_geometries) if extra_port_geometries else node.port_geometries
        nodes[idx] = replace(node, logical_attrs=attrs, execution=replace(node.execution, attention=attn), port_geometries=geoms, )
        return


_DEFAULT_CACHE_ABI = CacheDtypeBinding(DTypeCode.BF16, EMPTY_SLOT, EMPTY_SLOT, "", "", False, "ND", "none")


def _hydrate_source_abi(node: LogicalOpNode) -> LogicalOpNode:
    proj = next(project_logical_nodes((node,), "decode", _DEFAULT_CACHE_ABI))
    return replace(node, logical_attrs=replace(node.logical_attrs, abi=proj.logical_attrs.abi))


def _patch_quant_gemm_scales(nodes: list[LogicalOpNode], op_ids: tuple[str, ...], qprof: MlaQuantProfile, *, arch: str = "", prefix: str = "") -> None:
    """Attach explicit scale formats onto INT8/MXFP8 quantized linear nodes and A3 static ``AscendQuantV2``."""
    targets = frozenset(op_ids)
    non_linear_quant_ids = frozenset(
        f"{prefix}.{sfx}" for sfx in ("index_query_quantize", "index_key_quantize", "kv_c8_block_quant")
    ) if prefix else frozenset()
    static_quant_ids: set[str] = set()
    explicit_q = _use_explicit_quant_gemm(qprof)
    for idx, node in enumerate(nodes):
        if node.semantic_kind != "quantize" or not node.logical_outputs:
            continue
        pay = node.logical_outputs[0]
        exp_tw = replace(node.execution.token_work, expected_rows=Slot.of(float(pay.shape[0]))) if pay.shape else node.execution.token_work
        is_linear_act_quant = node.op_id not in non_linear_quant_ids
        if explicit_q and is_linear_act_quant and arch == "A3" and qprof.is_static_w8a8 and not node.source_boundary and pay.dtype == DTypeCode.INT8:
            static_sym = SymbolName("AscendQuantV2")
            in_dt = node.logical_inputs[0].dtype if node.logical_inputs else DTypeCode.BF16
            out_geom = TensorGeometry(PortName("y"), Slot.of(pay.dtype), Slot.of(pay.shape))
            q_up = replace(
                node.quant,
                input_format=Slot.of(parse_numeric_format(in_dt.value)),
                output_format=Slot.of(parse_numeric_format(pay.dtype.value)),
                activation_group_size=EMPTY_SLOT, activation_scale_shape=EMPTY_SLOT,
                activation_scale_format=EMPTY_SLOT, activation_scale_bytes=EMPTY_SLOT,
            )
            nodes[idx] = replace(
                node, source_boundary="kernel", logical_outputs=(pay,),
                logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(static_sym)),
                ports=replace(node.ports, primary_output=Slot.of(PortName(pay.name)), tensor_outputs=(out_geom,)),
                quant=q_up,
                execution=replace(node.execution, token_work=exp_tw, lowering=replace(node.execution.lowering, native_kind=Slot.of(static_sym))),
            )
            static_quant_ids.add(node.op_id)
        else:
            nodes[idx] = replace(node, execution=replace(node.execution, token_work=exp_tw))
    if not explicit_q:
        return
    for idx, node in enumerate(nodes):
        if node.op_id not in targets or node.semantic_kind != "gemm":
            continue
        exp_tw = (
            replace(node.execution.token_work, expected_rows=Slot.of(float(node.logical_outputs[0].shape[0])))
            if (node.logical_outputs and node.logical_outputs[0].shape)
            else node.execution.token_work
        )
        if node.quant.weight_dtype.value_or(DTypeCode.BF16) == DTypeCode.BF16:
            nodes[idx] = replace(node, execution=replace(node.execution, token_work=exp_tw))
            continue
        if static_quant_ids and any(dep in static_quant_ids for dep in node.data_deps):
            q_up = replace(
                node.quant, scale_format=Slot.of(DTypeCode.FP32), weight_scale_format=Slot.of(DTypeCode.FP32),
                activation_group_size=EMPTY_SLOT, activation_scale_shape=EMPTY_SLOT,
                activation_scale_format=EMPTY_SLOT, activation_scale_bytes=EMPTY_SLOT,
            )
            nodes[idx] = replace(node, quant=q_up, execution=replace(node.execution, token_work=exp_tw))
            continue
        q_up = (replace(node.quant, activation_scale_format=Slot.of(DTypeCode.FP8_E8M0), weight_scale_format=Slot.of(DTypeCode.FP8_E8M0), activation_group_size=Slot.of(32), ) if qprof.is_mxfp8 else replace(node.quant, activation_scale_format=Slot.of(DTypeCode.FP32), weight_scale_format=Slot.of(DTypeCode.FP32)) )
        nodes[idx] = replace(node, quant=q_up, execution=replace(node.execution, token_work=exp_tw))


def _patch_transpose_bmm(
    nodes: list[LogicalOpNode],
    op_id: str,
    *,
    tokens: int,
    heads: int,
    in_dim: int,
    out_dim: int,
    act_dtype: DTypeCode,
) -> None:
    """Bind 3D per-head MLA absorption/expansion matmuls onto ``TransposeBatchMatMul``."""
    in_g = TensorGeometry(PortName("input"), Slot.of(act_dtype), Slot.of((tokens, heads, in_dim)))
    w_g = TensorGeometry(PortName("weight"), Slot.of(act_dtype), Slot.of((heads, in_dim, out_dim)))
    out_g = TensorGeometry(PortName("output"), Slot.of(act_dtype), Slot.of((tokens, heads, out_dim)))
    tbmm_nc = NativeCallDeclaration(
        implementation=Slot.of("TransposeBatchMatMul"),
        inputs=(w_g,),
        outputs=(out_g,),
        native_kinds=("TransposeBatchMatMul",),
    )
    mat_decl = MatrixExecutionDeclaration(
        matrix_shape=Slot.of((heads, tokens, out_dim, in_dim)),
        matrix_input_capacity_shape=Slot.of((tokens, heads, in_dim)),
        matrix_output_capacity_shape=Slot.of((tokens, heads, out_dim)),
    )
    for idx in range(len(nodes) - 1, -1, -1):
        node = nodes[idx]
        if node.op_id != op_id:
            continue
        nodes[idx] = replace(
            node,
            ports=replace(node.ports, tensor_inputs=(in_g, w_g), tensor_outputs=(out_g,), native_tensor_views=(in_g, w_g, out_g)),
            execution=replace(
                node.execution,
                matrix=Slot.of(mat_decl),
                lowering=replace(
                    node.execution.lowering,
                    matrix_groups=Slot.of(heads),
                    native_implementation=Slot.of(tbmm_nc),
                ),
            ),
        )
        return


def _patch_factorized_wo_a(
    nodes: list[LogicalOpNode],
    op_id: str,
    *,
    tokens: int,
    eff_groups: int,
    group_width: int,
    lora_rank: int,
    act_dtype: DTypeCode,
    mx: bool,
) -> None:
    """Bind batched factorized ``wo_a`` onto 3D ``TransposeBatchMatMul`` / ``TransposeQuantBatchMatMul``."""
    in_dt = DTypeCode.FP8_E4M3 if mx else act_dtype
    kind_s = "TransposeQuantBatchMatMul" if mx else "TransposeBatchMatMul"
    in_g = TensorGeometry(PortName("input"), Slot.of(in_dt), Slot.of((tokens, eff_groups, group_width)))
    w_g = TensorGeometry(PortName("weight"), Slot.of(in_dt), Slot.of((eff_groups, group_width, lora_rank)))
    out_g = TensorGeometry(PortName("output"), Slot.of(act_dtype), Slot.of((tokens, eff_groups, lora_rank)))
    nc = NativeCallDeclaration(
        implementation=Slot.of(kind_s),
        inputs=(in_g, w_g),
        outputs=(out_g,),
        native_kinds=(kind_s,),
    )
    mat_decl = MatrixExecutionDeclaration(
        matrix_shape=Slot.of((eff_groups, tokens, lora_rank, group_width)),
        matrix_input_capacity_shape=Slot.of((tokens, eff_groups, group_width)),
        matrix_output_capacity_shape=Slot.of((tokens, eff_groups, lora_rank)),
        matrix_capacity_rows=Slot.of(align_up(tokens, 16)),
    )
    for idx in range(len(nodes) - 1, -1, -1):
        node = nodes[idx]
        if node.op_id != op_id:
            continue
        q_c = node.quant
        if mx and group_width >= 64 and group_width % 64 == 0:
            q_c = replace(
                q_c,
                activation_scale_shape=Slot.of((tokens, eff_groups, group_width // 64, 2)),
                weight_scale_shape=Slot.of((eff_groups, group_width // 64, lora_rank, 2)),
            )
        new_l_outs = (
            (replace(node.logical_outputs[0], shape=(tokens, eff_groups, lora_rank)), *node.logical_outputs[1:])
            if node.logical_outputs else node.logical_outputs
        )
        nodes[idx] = replace(
            node,
            logical_outputs=new_l_outs,
            quant=q_c,
            ports=replace(node.ports, tensor_inputs=(in_g, w_g), tensor_outputs=(out_g,), native_tensor_views=(in_g, w_g, out_g)),
            execution=replace(
                node.execution,
                matrix=Slot.of(mat_decl),
                lowering=replace(
                    node.execution.lowering,
                    matrix_groups=Slot.of(eff_groups),
                    native_implementation=Slot.of(nc),
                ),
            ),
        )
        return


def _patch_partial_rotary_node(
    node: LogicalOpNode,
    *,
    tokens: int,
    heads: int,
    head_dim: int,
    rope_dim: int,
    act_dtype: DTypeCode,
) -> LogicalOpNode:
    """Bind a partial rotary op to 4D CANN ``InplacePartialRotaryMul``."""
    pr_sym = SymbolName("InplacePartialRotaryMul")
    nd_lay = Slot.of(TensorLayoutDeclaration(format="ND"))
    view_g = TensorGeometry(PortName("input"), Slot.of(act_dtype), Slot.of((tokens, 1, heads, head_dim)), layout=nd_lay)
    cos_g = TensorGeometry(PortName("cos"), Slot.of(DTypeCode.FP32), Slot.of((tokens, 1, 1, rope_dim)), layout=nd_lay)
    sin_g = TensorGeometry(PortName("sin"), Slot.of(DTypeCode.FP32), Slot.of((tokens, 1, 1, rope_dim)), layout=nd_lay)
    pr_nc = NativeCallDeclaration(
        abi_id=Slot.of(cann_symbols.InplacePartialRotaryMul),
        implementation=Slot.of("inplace_partial_rotary_mul"),
        inputs=(view_g, cos_g, sin_g),
        outputs=(view_g,),
        native_kinds=("InplacePartialRotaryMul",),
    )
    return replace(
        node,
        semantics=Slot.of(RotaryPositionalSemantics("interleaved_1d", rope_dim, (), "cached_cos_sin_index")),
        logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(pr_sym)),
        ports=replace(node.ports, tensor_inputs=(view_g, cos_g, sin_g), tensor_outputs=(view_g,), native_tensor_view=Slot.of(view_g)),
        execution=replace(
            node.execution,
            attention=replace(node.execution.attention, rotary_dim=Slot.of(rope_dim), head_dim=Slot.of(head_dim)),
            lowering=replace(node.execution.lowering, native_kind=Slot.of(pr_sym), kernel=Slot.of(pr_sym), native_call=Slot.of(pr_nc), native_implementation=Slot.of(pr_nc)),
        ),
    )


def _patch_indexer_contracts(
    nodes: list[LogicalOpNode],
    *,
    indexer_op_id: str | None,
    index_quant_op_id: str | None,
    is_quant_indexer: bool,
    use_complete_qli_v2: bool,
    index_key_quant_op_id: str | None,
    index_scale_cast_op_id: str | None,
    index_scale_store_op_id: str | None,
    index_basis_scale_op_id: str | None,
    is_keypool: bool,
    is_dcp_sharded: bool,
    sharded_score_dtype: DTypeCode,
    sharded_merge_patches: tuple[ShardedMergeNodePatch, ...],
    fp32_index_norm_op_id: str | None,
    fp32_index_weights_op_id: str | None = None,
    fp32_index_weights_scale_op_id: str | None = None,
    fp32_index_weights_target_dtype: DTypeCode | None = None,
    fused_kv_norm_op_id: str | None,
    fused_index_norm_op_id: str | None,
    index_q_rotary_op_id: str | None,
    index_k_rotary_op_id: str | None,
    tokens: int,
    index_heads: int,
    index_dim: int,
    index_topk: int,
    rope_dim: int,
    act_dtype: DTypeCode,
    max_model_len: int,
    prefix: str,
    use_partial_rotary: bool = False,
) -> None:
    """[Cohesive-Pipeline] Attach complete/quantized LightningIndexerV2 ABI, 3D LightningIndexer output, _triton_rope_siso/partial rotary, sharded merge, and fused norms."""
    siso_ids = {op for op in (index_q_rotary_op_id, index_k_rotary_op_id) if op is not None}
    merge_by_id = {p.op_id: p for p in sharded_merge_patches}
    siso_geoms: tuple[PortFourLayerGeometry, ...] = ()
    if siso_ids and rope_dim > 0 and not use_partial_rotary:
        sincos_4d = rotary_sincos_four_layer_geometry(
            tokens=tokens, rope_dim=rope_dim, dtype=act_dtype,
            max_positions=Slot.of(max_model_len),
            pool_id=Slot.of(BufferName(f"{prefix}.rope_sincos_pool")),
        )
        siso_geoms = (
            PortFourLayerGeometry(PortName("cos"), "input", sincos_4d),
            PortFourLayerGeometry(PortName("sin"), "input", sincos_4d),
        )
    for idx, node in enumerate(nodes):
        if index_quant_op_id is not None and node.op_id == index_quant_op_id:
            pay_shape = node.logical_outputs[0].shape if node.logical_outputs else ()
            sc_shape = (pay_shape[0], 1) if len(pay_shape) == 2 else (tokens, index_heads, 1)
            new_outs = tuple(
                replace(spec, shape=sc_shape) if spec.name == "activation_scales" else spec
                for spec in node.logical_outputs
            )
            sc_dt = next(
                (spec.dtype for spec in node.logical_outputs if spec.name == "activation_scales"),
                DTypeCode.FP16 if is_quant_indexer else DTypeCode.FP32,
            )
            nodes[idx] = replace(
                node,
                logical_outputs=new_outs,
                quant=replace(
                    node.quant,
                    scale_format=Slot.of(sc_dt),
                    scale_shape=Slot.of(sc_shape),
                    activation_scale_shape=Slot.of(sc_shape),
                ),
            )
        elif index_key_quant_op_id is not None and node.op_id == index_key_quant_op_id:
            sc_shape_k = (tokens, 1)
            new_k_outs = tuple(
                replace(spec, dtype=DTypeCode.FP32, shape=sc_shape_k, logical_bytes=tokens * 4)
                if spec.name == "activation_scales" else spec
                for spec in node.logical_outputs
            )
            nodes[idx] = replace(
                node,
                logical_outputs=new_k_outs,
                quant=replace(
                    node.quant,
                    scale_format=Slot.of(DTypeCode.FP32),
                    scale_dtype=Slot.of(DTypeCode.FP32),
                    scale_shape=Slot.of(sc_shape_k),
                    activation_scale_shape=Slot.of(sc_shape_k),
                ),
            )
        elif index_scale_cast_op_id is not None and node.op_id == index_scale_cast_op_id:
            nodes[idx] = replace(
                node,
                quant=replace(
                    node.quant,
                    input_format=Slot.of(DTypeCode.FP32),
                    output_format=Slot.of(DTypeCode.FP16),
                ),
            )
        elif index_scale_store_op_id is not None and node.op_id == index_scale_store_op_id:
            nodes[idx] = replace(
                node,
                execution=replace(
                    node.execution,
                    attention=replace(
                        node.execution.attention,
                        cache_kind=Slot.of("index_scale_store"),
                        cache_visible=Slot.of(True),
                    ),
                ),
            )
        elif index_basis_scale_op_id is not None and node.op_id == index_basis_scale_op_id:
            mul_sym = SymbolName("Mul")
            nodes[idx] = replace(
                node,
                logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(mul_sym)),
                quant=replace(node.quant, input_format=Slot.of(act_dtype), output_format=Slot.of(act_dtype)),
                execution=replace(
                    node.execution,
                    lowering=replace(node.execution.lowering, native_kind=Slot.of(mul_sym)),
                ),
            )
        elif use_complete_qli_v2 and indexer_op_id is not None and node.op_id == indexer_op_id:
            qli_v2_sym = SymbolName("VllmAscendQuantLightningIndexerV2")
            out_sh = (tokens, 1, index_topk)
            q_g = TensorGeometry(PortName("q"), Slot.of(DTypeCode.INT8), Slot.of((tokens, index_heads, index_dim)))
            k_g = TensorGeometry(PortName("k"), Slot.of(DTypeCode.INT8), Slot.of((tokens, 1, index_dim)))
            w_g = TensorGeometry(PortName("w"), Slot.of(DTypeCode.FP16), Slot.of((tokens, index_heads)))
            qs_g = TensorGeometry(PortName("q_descale"), Slot.of(DTypeCode.FP16), Slot.of((tokens, index_heads, 1)))
            ks_g = TensorGeometry(PortName("k_descale"), Slot.of(DTypeCode.FP16), Slot.of((tokens, 1, 1)))
            idx_g = TensorGeometry(PortName("sparse_indices"), Slot.of(DTypeCode.INT32), Slot.of(out_sh))
            val_g = TensorGeometry(PortName("sparse_values"), Slot.of(DTypeCode.FP32), Slot.of(out_sh))
            v2_nc = NativeCallDeclaration(
                abi_id=Slot.of("VllmAscendQuantLightningIndexerV2"),
                inputs=(q_g, k_g, w_g, qs_g, ks_g),
                outputs=(idx_g, val_g),
                native_kinds=("VllmAscendQuantLightningIndexerV2",),
            )
            v2_outs = (
                TensorSpec("sparse_indices", out_sh, DTypeCode.INT32, tokens * index_topk * 4),
                TensorSpec("sparse_values", out_sh, DTypeCode.FP32, tokens * index_topk * 4),
            )
            nodes[idx] = _hydrate_source_abi(replace(
                node,
                logical_outputs=v2_outs,
                logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(qli_v2_sym)),
                ports=replace(node.ports, primary_output=Slot.of(PortName("sparse_indices")), tensor_inputs=(q_g, k_g, w_g, qs_g, ks_g), tensor_outputs=(idx_g, val_g)),
                execution=replace(
                    node.execution,
                    lowering=replace(
                        node.execution.lowering,
                        native_kind=Slot.of(qli_v2_sym),
                        kernel=Slot.of(qli_v2_sym),
                        native_implementation=Slot.of(v2_nc),
                    ),
                ),
            ))
        elif is_quant_indexer and indexer_op_id is not None and node.op_id == indexer_op_id:
            qli_sym = SymbolName(cann_symbols.QuantLightningIndexerV2)
            up_node = replace(node, logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(qli_sym)), execution=replace(node.execution, lowering=replace(node.execution.lowering, native_kind=Slot.of(qli_sym))), )
            if is_dcp_sharded:
                sc_b = 2 if sharded_score_dtype == DTypeCode.BF16 else 4
                sh_2d = (tokens, index_topk)
                idx_out = TensorGeometry(PortName("output"), Slot.of(DTypeCode.INT32), Slot.of(sh_2d))
                sc_out = TensorGeometry(PortName("candidate_scores"), Slot.of(sharded_score_dtype), Slot.of(sh_2d), storage_bytes=Slot.of(tokens * index_topk * sc_b))
                sh_l_outs = (
                    TensorSpec("output", sh_2d, DTypeCode.INT32, tokens * index_topk * 4),
                    TensorSpec("candidate_scores", sh_2d, sharded_score_dtype, tokens * index_topk * sc_b),
                )
                kv_dt = up_node.quant.kv_cache_dtype.value if up_node.quant.kv_cache_dtype.present else DTypeCode.INT8
                t_ins = up_node.ports.tensor_inputs
                in_binds = up_node.ports.input_bindings
                nat_impl = up_node.execution.lowering.native_implementation
                if kv_dt == DTypeCode.FP8_E4M3:
                    t_ins = (
                        TensorGeometry(PortName("q"), Slot.of(DTypeCode.FP8_E4M3), Slot.of((tokens * index_heads, index_dim))),
                        TensorGeometry(PortName("w"), Slot.of(DTypeCode.FP32), Slot.of((tokens, index_heads))),
                        TensorGeometry(PortName("k"), Slot.of(DTypeCode.FP8_E4M3), Slot.of((tokens, index_dim + 4))),
                    )
                    nat_impl = Slot.of(NativeCallDeclaration(
                        abi_id=Slot.of(cann_symbols.QuantLightningIndexerV2),
                        inputs=t_ins,
                        outputs=(idx_out, sc_out),
                        native_kinds=(cann_symbols.QuantLightningIndexerV2,),
                    ))
                elif kv_dt == DTypeCode.INT8:
                    t_ins = (
                        TensorGeometry(PortName("q"), Slot.of(DTypeCode.INT8), Slot.of((tokens, index_heads, index_dim))),
                        TensorGeometry(PortName("q_descale"), Slot.of(DTypeCode.FP16), Slot.of((tokens, index_heads, 1))),
                        TensorGeometry(PortName("w"), Slot.of(DTypeCode.FP16), Slot.of((tokens, index_heads))),
                        TensorGeometry(PortName("k"), Slot.of(DTypeCode.INT8), Slot.of((tokens, 1, index_dim))),
                        TensorGeometry(PortName("k_descale"), Slot.of(DTypeCode.FP16), Slot.of((tokens, 1, 1))),
                    )
                    q_dep = NodeId(up_node.data_deps[0]) if up_node.data_deps else NodeId(up_node.op_id)
                    w_dep = NodeId(up_node.data_deps[1]) if len(up_node.data_deps) > 1 else q_dep
                    k_dep = NodeId(up_node.data_deps[-1]) if up_node.data_deps else q_dep
                    in_binds = Slot.of((
                        PortBindingRecord(q_dep, PortName("payload")),
                        PortBindingRecord(q_dep, PortName("activation_scales")),
                        PortBindingRecord(w_dep, PortName("output")),
                        PortBindingRecord(k_dep, PortName("output")),
                        PortBindingRecord(k_dep, PortName("index_scales")),
                    ))
                    nat_impl = Slot.of(NativeCallDeclaration(
                        abi_id=Slot.of(cann_symbols.QuantLightningIndexerV2),
                        inputs=t_ins,
                        outputs=(idx_out, sc_out),
                        native_kinds=(cann_symbols.QuantLightningIndexerV2,),
                    ))
                up_node = _hydrate_source_abi(replace(
                    up_node,
                    logical_outputs=sh_l_outs,
                    ports=replace(up_node.ports, primary_output=Slot.of(PortName("output")), tensor_inputs=t_ins, tensor_outputs=(idx_out, sc_out), input_bindings=in_binds),
                    quant=replace(up_node.quant, output_dtype=Slot.of(DTypeCode.INT32)),
                    execution=replace(up_node.execution, lowering=replace(up_node.execution.lowering, native_implementation=nat_impl)),
                ))
            nodes[idx] = up_node
        elif (not is_quant_indexer) and (not is_keypool) and is_dcp_sharded and indexer_op_id is not None and node.op_id == indexer_op_id:
            sc_b = 2 if sharded_score_dtype == DTypeCode.BF16 else 4
            sh_2d = (tokens, index_topk)
            idx_out = TensorGeometry(PortName("output"), Slot.of(DTypeCode.INT32), Slot.of(sh_2d))
            sc_out = TensorGeometry(PortName("candidate_scores"), Slot.of(sharded_score_dtype), Slot.of(sh_2d), storage_bytes=Slot.of(tokens * index_topk * sc_b))
            sh_l_outs = (
                TensorSpec("output", sh_2d, DTypeCode.INT32, tokens * index_topk * 4),
                TensorSpec("candidate_scores", sh_2d, sharded_score_dtype, tokens * index_topk * sc_b),
            )
            nodes[idx] = replace(
                node,
                logical_outputs=sh_l_outs,
                ports=replace(node.ports, primary_output=Slot.of(PortName("output")), tensor_outputs=(idx_out, sc_out)),
                quant=replace(node.quant, output_dtype=Slot.of(DTypeCode.INT32)),
            )
        elif (not is_quant_indexer) and (not is_keypool) and (not is_dcp_sharded) and indexer_op_id is not None and node.op_id == indexer_op_id:
            idx_shape_3d = (tokens, 1, index_topk)
            new_outs_3d = tuple(
                replace(spec, shape=idx_shape_3d) if i == 0 else spec
                for i, spec in enumerate(node.logical_outputs)
            )
            idx_out_g = TensorGeometry(PortName("indices"), Slot.of(DTypeCode.INT32), Slot.of(idx_shape_3d))
            nodes[idx] = replace(
                node,
                logical_outputs=new_outs_3d,
                ports=replace(node.ports, tensor_outputs=(idx_out_g,)),
            )
        elif node.op_id in merge_by_id:
            mp = merge_by_id[node.op_id]
            if mp.kind == "allgather":
                nodes[idx] = replace(
                    node,
                    sharding=replace(
                        node.sharding,
                        comm_group_size=Slot.of(mp.dcp_degree),
                        dcp_degree=Slot.of(mp.dcp_degree),
                        wire_bytes=Slot.of(mp.wire_bytes),
                    ),
                )
            else:
                k_sym = SymbolName(mp.kernel)
                nk_syms = tuple(SymbolName(k) for k in mp.native_kinds)
                ctrl_edges = Slot.of(tuple(ControlEdgeRecord(NodeId(c)) for c in mp.control_deps)) if mp.control_deps else EMPTY_SLOT
                in_binds = Slot.of(tuple(PortBindingRecord(NodeId(p), PortName(pn)) for p, pn in mp.input_port_refs)) if mp.input_port_refs else EMPTY_SLOT
                in_prods = tuple((i, p, pn) for i, (p, pn) in enumerate(mp.input_port_refs)) if mp.input_port_refs else node.input_producers
                l_ins = node.logical_inputs
                if mp.input_port_refs:
                    by_id_out = {n_prev.op_id: {o.name: o for o in n_prev.logical_outputs} for n_prev in nodes[:idx]}
                    synced_ins: list[TensorSpec] = []
                    for i_ref, (p_id, p_name) in enumerate(mp.input_port_refs):
                        prod_outs = by_id_out.get(p_id)
                        prod_spec = prod_outs.get(p_name) if prod_outs is not None else None
                        if prod_spec is not None:
                            synced_ins.append(prod_spec)
                        elif i_ref < len(l_ins):
                            synced_ins.append(replace(l_ins[i_ref], name=p_name))
                    if len(synced_ins) == len(mp.input_port_refs):
                        l_ins = tuple(synced_ins)
                exec_c = replace(
                    node.execution,
                    lowering=replace(node.execution.lowering, kernel=Slot.of(k_sym), native_kind=Slot.of(k_sym), native_kinds=nk_syms),
                    attention=replace(node.execution.attention, sharded_fused_sort=Slot.of(mp.fused_sort)),
                )
                l_outs = node.logical_outputs
                q_c = node.quant
                p_c = replace(node.ports, control_edges=ctrl_edges, input_bindings=in_binds)
                if mp.kind == "prepare":
                    elems = mp.shape[0] * mp.shape[1]
                    l_outs = (
                        TensorSpec("keys", mp.shape, DTypeCode.FP32, elems * 4),
                        TensorSpec("values", mp.shape, DTypeCode.FP32, elems * 4),
                    )
                    p_c = replace(p_c, output_count=Slot.of(2))
                elif mp.kind == "sort":
                    elems = mp.shape[0] * mp.shape[1]
                    l_outs = (
                        TensorSpec("values", mp.shape, DTypeCode.FP32, elems * 4),
                        TensorSpec("indices", mp.shape, DTypeCode.INT64, elems * 8),
                    )
                    p_c = replace(
                        p_c,
                        primary_output=Slot.of(PortName("values")),
                        tensor_outputs=(
                            TensorGeometry(PortName("values"), Slot.of(DTypeCode.FP32), Slot.of(mp.shape)),
                            TensorGeometry(PortName("indices"), Slot.of(DTypeCode.INT64), Slot.of(mp.shape)),
                        ),
                    )
                elif mp.kind == "sort_cast":
                    elems = mp.shape[0] * mp.shape[1]
                    l_outs = (TensorSpec("indices", mp.shape, DTypeCode.INT32, elems * 4),)
                    p_c = replace(
                        p_c,
                        primary_output=Slot.of(PortName("indices")),
                        tensor_outputs=(TensorGeometry(PortName("indices"), Slot.of(DTypeCode.INT32), Slot.of(mp.shape)),),
                    )
                    q_c = OpQuantContract(input_dtype=Slot.of(DTypeCode.INT64), output_dtype=Slot.of(DTypeCode.INT32))
                elif mp.kind == "pack":
                    p_c = replace(p_c, tensor_outputs=(TensorGeometry(PortName("output"), Slot.of(DTypeCode.INT32), Slot.of(mp.shape)),))
                elif mp.kind == "merge" and mp.merge_params is not None:
                    kdecl = replace(
                        node.execution.kernels.value if node.execution.kernels.present else KernelExecutionDeclarations(),
                        candidate_merge=Slot.of(mp.merge_params),
                    )
                    exec_c = replace(exec_c, kernels=Slot.of(kdecl))
                nodes[idx] = replace(
                    node,
                    control_deps=mp.control_deps if mp.control_deps else node.control_deps,
                    logical_inputs=l_ins,
                    input_producers=in_prods,
                    logical_outputs=l_outs,
                    logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(k_sym)),
                    ports=p_c,
                    quant=q_c,
                    execution=exec_c,
                )
        elif node.op_id in siso_ids and rope_dim > 0:
            if use_partial_rotary:
                rot_heads = index_heads if node.op_id == index_q_rotary_op_id else 1
                nodes[idx] = _patch_partial_rotary_node(
                    node, tokens=tokens, heads=rot_heads, head_dim=index_dim, rope_dim=rope_dim, act_dtype=act_dtype,
                )
            else:
                siso_sym = SymbolName("_triton_rope_siso")
                nodes[idx] = replace(
                    node,
                    semantics=Slot.of(RotaryPositionalSemantics("neox_1d", rope_dim, (), "cached_cos_sin_index")),
                    logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(siso_sym)),
                    execution=replace(
                        node.execution,
                        attention=replace(node.execution.attention, rotary_dim=Slot.of(rope_dim)),
                        lowering=replace(node.execution.lowering, kernel=Slot.of(SymbolName("_triton_rope")), native_kind=Slot.of(siso_sym)),
                    ),
                    port_geometries=siso_geoms,
                )
        elif fp32_index_norm_op_id is not None and node.op_id == fp32_index_norm_op_id:
            reals = (
                tuple(replace(r, port_name="output", operand_port="", required_dtype=DTypeCode.FP32) for r in node.ports.affine_realizations)
                if node.ports.affine_realizations
                else (AffinePortRealization("output", required_dtype=DTypeCode.FP32, accepts_strided=False),)
            )
            t_ins = tuple(replace(t, port=PortName("output") if t.port.value == "x" else t.port, dtype=Slot.of(DTypeCode.FP32)) for t in node.ports.tensor_inputs )
            nodes[idx] = replace(
                node,
                ports=replace(node.ports, tensor_inputs=t_ins, affine_realizations=reals),
                quant=replace(node.quant, input_dtype=Slot.of(DTypeCode.FP32), output_dtype=Slot.of(DTypeCode.FP32), input_format=Slot.of(DTypeCode.FP32), output_format=Slot.of(DTypeCode.FP32), norm_parameter_dtype=Slot.of(DTypeCode.FP32), norm_weight_dtype=Slot.of(DTypeCode.FP32), ),
            )
        elif fp32_index_norm_op_id is not None and node.op_id == f"{prefix}.index_norm_output" and node.ports.affine_realizations:
            reals = tuple(
                replace(r, port_name="norm", operand_port="" if r.port_name == "norm" else r.port_name)
                for r in node.ports.affine_realizations
            )
            nodes[idx] = replace(node, ports=replace(node.ports, affine_realizations=reals))
        elif fp32_index_weights_op_id is not None and node.op_id == fp32_index_weights_op_id:
            dep_port = node.input_producers[0][2] if node.input_producers else "output"
            formal_port = "norm" if (node.data_deps and node.data_deps[0].endswith((".norm1", "_norm"))) else dep_port
            w_real = AffinePortRealization(
                formal_port,
                required_dtype=DTypeCode.FP32,
                accepts_strided=False,
                operand_port="" if dep_port == formal_port else dep_port,
            )
            nodes[idx] = replace(
                node,
                ports=replace(node.ports, affine_realizations=(w_real,)),
                quant=replace(node.quant, input_dtype=Slot.of(DTypeCode.FP32), output_dtype=Slot.of(DTypeCode.FP32), input_format=Slot.of(DTypeCode.FP32), output_format=Slot.of(DTypeCode.FP32)),
            )
        elif fp32_index_weights_scale_op_id is not None and node.op_id == fp32_index_weights_scale_op_id:
            tgt_dt = fp32_index_weights_target_dtype or act_dtype
            sc_real = AffinePortRealization("output", required_dtype=tgt_dt, accepts_strided=False)
            t_ins = tuple(replace(t, port=PortName("output") if t.port.value == "x" else t.port, dtype=Slot.of(tgt_dt)) for t in node.ports.tensor_inputs)
            mul_slot = Slot.of(SymbolName("Mul"))
            nodes[idx] = replace(
                node,
                logical_attrs=replace(node.logical_attrs, native_kind=mul_slot),
                ports=replace(node.ports, tensor_inputs=t_ins, affine_realizations=(sc_real,)),
                execution=replace(node.execution, lowering=replace(node.execution.lowering, native_kind=mul_slot)),
            )
        elif node.op_id in {fused_kv_norm_op_id, fused_index_norm_op_id} and node.ports.affine_realizations:
            reals = tuple(replace(r, port_name="output", operand_port="") for r in node.ports.affine_realizations)
            t_ins = tuple(replace(t, port=PortName("output") if t.port.value == "x" else t.port) for t in node.ports.tensor_inputs )
            nodes[idx] = replace(node, ports=replace(node.ports, tensor_inputs=t_ins, affine_realizations=reals))


def _emit_decomposed_projections(
    builder: LogicalGraphBuilder,
    ctx: LayerBuildContext,
    *,
    normed: TensorValue,
    qprof: MlaQuantProfile,
    local_q_heads: int,
    q_lora: int,
    kv_lora: int,
    nope_dim: int,
    rope_dim: int,
    mqsmla: bool,
    fused_sparse_proj: bool,
    cap_decl: Slot[PhysicalCaptureDeclaration],
) -> tuple[TensorValue, TensorValue | None, TensorValue, TensorValue | None, TensorValue | None, TensorValue | None]:
    """Emit decomposed or fused ``qkv_a_proj`` Q/KV projections, RMSNorms, quant, and 4D RoPE."""
    rctx, plan = ctx.replica_ctx, ctx.plan
    tokens, hidden = rctx.active_tokens, rctx.model.hidden_size
    qk_dim = nope_dim + rope_dim
    kv_proj_width = kv_lora if mqsmla else (kv_lora + rope_dim)
    q_normed: TensorValue | None = None
    k_pe_raw: TensorValue | None = None
    kv_a_for_store: TensorValue | None = None

    q_a_qp = resolve_mla_linear_quant_profile(rctx, plan, qprof, "mla.q_a")
    q_b_qp = resolve_mla_linear_quant_profile(rctx, plan, qprof, "mla.q_b")
    q_qp = resolve_mla_linear_quant_profile(rctx, plan, qprof, "mla.q")
    kv_a_qp = resolve_mla_linear_quant_profile(rctx, plan, qprof, "mla.kv_a")

    if fused_sparse_proj and q_lora > 0:
        a3_w4a8 = rctx.scenario.hardware.arch_family == "A3" and q_a_qp.quant_method == "w4a8"
        qkv_qprof = (replace(q_a_qp, weight_dtype=q_a_qp.act_dtype, is_static_w8a8=False, is_dynamic_w8a8=False, is_mxfp8=False, is_fp8_block=False) if a3_w4a8 else q_a_qp )
        qkv_in = normed if a3_w4a8 else _quantize_act(builder, normed, qkv_qprof, "qkv")
        qkv_a = _linear(builder, qkv_in, out_dim=q_lora + kv_proj_width, in_dim=hidden, qprof=qkv_qprof, name="qkv_a_proj", cap_decl=cap_decl)
        q_a_raw = builder.narrow(qkv_a, axis=1, start=0, length=q_lora)
        q_a_view = builder.materialize_view(q_a_raw, name="q_a")
        q_normed = builder.norm(q_a_view, kind="rmsnorm", eps=Slot.of(rctx.model.norm_eps), has_weight=True, name="q_norm").normed
        q_b_in = _quantize_act(builder, q_normed, q_b_qp, "q_b", exact_name="q_b.quantize" if q_b_qp.is_mxfp8 else None)
        q_proj_out = _linear(builder, q_b_in, out_dim=local_q_heads * qk_dim, in_dim=q_lora, qprof=q_b_qp, name="q_b", cap_decl=cap_decl)
        if q_b_qp.is_mxfp8:
            q_normed = q_b_in
        if not plan.mla_do_rope and rope_dim > 0 and qprof.kv_dtype in {DTypeCode.BF16, DTypeCode.FP16}:
            kv_a_raw = builder.narrow(qkv_a, axis=1, start=q_lora, length=kv_lora + rope_dim)
            kv_a_for_store = builder.materialize_view(kv_a_raw, name="kv_a")
        kv_c_raw = builder.narrow(qkv_a, axis=1, start=q_lora, length=kv_lora)
        k_pe_raw = builder.narrow(qkv_a, axis=1, start=q_lora + kv_lora, length=rope_dim)
        kv_c = builder.norm(kv_c_raw, kind="rmsnorm", eps=Slot.of(rctx.model.norm_eps), has_weight=True, name="kv_norm").normed
    elif q_lora > 0 and plan.packed_input_projection and (not mqsmla) and q_a_qp == kv_a_qp:
        qkv_in = _quantize_act(builder, normed, q_a_qp, "qkv")
        qkv_a = _linear(builder, qkv_in, out_dim=q_lora + kv_proj_width, in_dim=hidden, qprof=q_a_qp, name="qkv_a", cap_decl=cap_decl)
        q_a_raw = builder.narrow(qkv_a, axis=1, start=0, length=q_lora)
        q_a_slice = builder.materialize_view(q_a_raw, name="q_a_slice")
        q_normed = builder.norm(q_a_slice, kind="rmsnorm", eps=Slot.of(rctx.model.norm_eps), has_weight=True, name="q_norm").normed
        q_b_in = _quantize_act(builder, q_normed, q_b_qp, "q_b")
        q_proj_out = _linear(builder, q_b_in, out_dim=local_q_heads * qk_dim, in_dim=q_lora, qprof=q_b_qp, name="q_b", cap_decl=cap_decl)
        if not plan.mla_do_rope and rope_dim > 0 and qprof.kv_dtype in {DTypeCode.BF16, DTypeCode.FP16}:
            kv_a_raw = builder.narrow(qkv_a, axis=1, start=q_lora, length=kv_lora + rope_dim)
            kv_a_for_store = builder.materialize_view(kv_a_raw, name="kv_a")
        kv_c_raw = builder.narrow(qkv_a, axis=1, start=q_lora, length=kv_lora)
        k_pe_raw = builder.narrow(qkv_a, axis=1, start=q_lora + kv_lora, length=rope_dim) if rope_dim > 0 else None
        kv_c = builder.norm(kv_c_raw, kind="rmsnorm", eps=Slot.of(rctx.model.norm_eps), has_weight=True, name="kv_norm").normed
    else:
        q_in_qp = q_a_qp if q_lora > 0 else q_qp
        shared_q_name = "q_a.quantize" if (mqsmla and q_lora > 0 and _use_explicit_quant_gemm(q_in_qp)) else None
        proj_in = _quantize_act(builder, normed, q_in_qp, "qkv", exact_name=shared_q_name)
        if q_lora > 0:
            q_a = _linear(builder, proj_in, out_dim=q_lora, in_dim=hidden, qprof=q_a_qp, name="q_a", cap_decl=cap_decl)
            q_normed = builder.norm(q_a, kind="rmsnorm", eps=Slot.of(rctx.model.norm_eps), has_weight=True, name="q_norm").normed
            q_b_in = _quantize_act(builder, q_normed, q_b_qp, "q_b")
            q_proj_out = _linear(builder, q_b_in, out_dim=local_q_heads * qk_dim, in_dim=q_lora, qprof=q_b_qp, name="q_b", cap_decl=cap_decl)
            if (
                mqsmla and q_b_in is not q_normed
                and resolve_mla_linear_quant_profile(rctx, plan, qprof, "indexer.wq") == q_b_qp
            ):
                q_normed = q_b_in
        else:
            q_proj_out = _linear(builder, proj_in, out_dim=local_q_heads * qk_dim, in_dim=hidden, qprof=q_qp, name="q_proj", cap_decl=cap_decl)

        kv_in = proj_in if kv_a_qp == q_in_qp else _quantize_act(builder, normed, kv_a_qp, "kv_a")
        kv_a = _linear(builder, kv_in, out_dim=kv_proj_width, in_dim=hidden, qprof=kv_a_qp, name="kv_a", cap_decl=cap_decl)
        if not plan.mla_do_rope and rope_dim > 0 and qprof.kv_dtype in {DTypeCode.BF16, DTypeCode.FP16}:
            kv_a_for_store = kv_a
        if mqsmla:
            kv_c = builder.norm(kv_a, kind="rmsnorm", eps=Slot.of(rctx.model.norm_eps), has_weight=True, name="kv_norm").normed
            k_pe_raw = None
            if not is_v41_replicated_cache_model(rctx.model):
                q_3d_in = builder.reshape(q_proj_out, (tokens, local_q_heads, kv_lora))
                q_3d_norm = builder.norm(q_3d_in, kind="rmsnorm", eps=Slot.of(rctx.model.norm_eps), has_weight=False, name="q_head_norm").normed
                q_proj_out = builder.reshape(q_3d_norm, (tokens, local_q_heads * kv_lora))
        elif rope_dim == 0:
            kv_c = builder.norm(kv_a, kind="rmsnorm", eps=Slot.of(rctx.model.norm_eps), has_weight=True, name="kv_norm").normed
        else:
            kv_c_raw = builder.narrow(kv_a, axis=1, start=0, length=kv_lora)
            k_pe_raw = builder.narrow(kv_a, axis=1, start=kv_lora, length=rope_dim)
            kv_c = builder.norm(kv_c_raw, kind="rmsnorm", eps=Slot.of(rctx.model.norm_eps), has_weight=True, name="kv_norm").normed

    q_pe_rot: TensorValue | None = None
    k_pe_rot: TensorValue | None = None
    if mqsmla and plan.mla_do_rope and rope_dim > 0:
        kv_c = builder.native_vector(
            ((PortName("qk"), kv_c),), family=OpFamilyId("rotary"),
            output_dtype=Slot.of(kv_c.dtype),
            output_layout=Slot.of(TensorLayout.contiguous((tokens, kv_lora))),
            name="kv_rotary", capture=cap_decl,
        )[0]
        q_proj_out = builder.native_vector(
            ((PortName("qk"), q_proj_out),), family=OpFamilyId("rotary"),
            output_dtype=Slot.of(q_proj_out.dtype),
            output_layout=Slot.of(TensorLayout.contiguous((tokens, local_q_heads * kv_lora))),
            name="q_rotary", capture=cap_decl,
        )[0]
    elif plan.mla_do_rope and rope_dim > 0 and k_pe_raw is not None:
        q_pe_flat = builder.narrow(q_proj_out, axis=1, start=local_q_heads * nope_dim, length=local_q_heads * rope_dim)
        q_pe_3d = builder.reshape(q_pe_flat, (tokens, local_q_heads, rope_dim))
        k_pe_3d = builder.reshape(k_pe_raw, (tokens, 1, rope_dim))
        sincos_4d = rotary_sincos_four_layer_geometry(tokens=tokens, rope_dim=rope_dim, dtype=rctx.act_dtype, max_positions=Slot.of(rctx.scenario.capacity.max_model_len), pool_id=Slot.of(BufferName(f"{ctx.prefix}.rope_sincos_pool")), )
        if rctx.scenario.hardware.arch_family == "A3" and qprof.kv_dtype == DTypeCode.INT8:
            k_pe_4d = builder.materialize_view(builder.reshape(k_pe_raw, (tokens, 1, 1, rope_dim)), name="rotary_pe")
            q_pe_4d = builder.materialize_view(builder.reshape(q_pe_flat, (tokens, local_q_heads, 1, rope_dim)), name="q_rotary_pe")
            k_pe_rot = builder.native_vector(
                ((PortName("input"), k_pe_4d),), family=OpFamilyId("elementwise"),
                output_dtype=Slot.of(k_pe_4d.dtype),
                output_layout=Slot.of(TensorLayout.contiguous((tokens, 1, 1, rope_dim))),
                name="rope", capture=cap_decl,
            )[0]
            q_pe_rot = builder.native_vector(
                ((PortName("input"), q_pe_4d),), family=OpFamilyId("elementwise"),
                output_dtype=Slot.of(q_pe_4d.dtype),
                output_layout=Slot.of(TensorLayout.contiguous((tokens, local_q_heads, 1, rope_dim))),
                name="q_rotary", capture=cap_decl,
            )[0]
        else:
            q_pe_rot, k_pe_rot = builder.rotary(q_pe_3d, k_pe_3d, mode="apply_qk", rope_dim=rope_dim, port_geometries=(PortFourLayerGeometry(PortName("cos"), "input", sincos_4d), PortFourLayerGeometry(PortName("sin"), "input", sincos_4d), ), name="rope", )
    return q_proj_out, q_normed, kv_c, q_pe_rot, k_pe_rot, kv_a_for_store


def _emit_output_epilog(
    builder: LogicalGraphBuilder,
    ctx: LayerBuildContext,
    *,
    normed: TensorValue,
    attn_out_3d: TensorValue,
    qprof: MlaQuantProfile,
    local_q_heads: int,
    kv_lora: int,
    v_dim: int,
    mqsmla: bool,
    cap_decl: Slot[PhysicalCaptureDeclaration],
) -> tuple[TensorValue, bool, bool, tuple[int, int, bool] | None]:
    """Emit optional ``v_expand``, optional ``mla_output_gate``, ``o_proj``/``wo_a+wo_b``, and TP AR."""
    rctx, plan = ctx.replica_ctx, ctx.plan
    tp, tokens, hidden = rctx.scenario.parallel.tp, rctx.active_tokens, rctx.model.hidden_size
    out_width = local_q_heads * v_dim

    out_lay = Slot.of(TensorLayout.contiguous((tokens, out_width)))
    if mqsmla:
        attn_rot_in = attn_out_3d
        if plan.mla_do_rope and (plan.qk_rope_head_dim or 0) > 0:
            attn_rot_in = builder.native_vector(
                ((PortName("qk"), attn_out_3d),), family=OpFamilyId("rotary"),
                output_dtype=Slot.of(attn_out_3d.dtype),
                output_layout=Slot.of(TensorLayout.contiguous((tokens, local_q_heads, v_dim))),
                name="output_inverse_rotary", capture=cap_decl,
            )[0]
        proj_ready = builder.native_vector(
            ((PortName("x"), attn_rot_in),), family=OpFamilyId("view"),
            output_dtype=Slot.of(attn_rot_in.dtype), output_layout=out_lay, name="attn_out_view",
        )[0]
    else:
        v_exp_3d = builder.matmul(attn_out_3d, weight_shape=(kv_lora, v_dim), transpose_b=False, name="v_expand", capture=cap_decl)
        proj_ready = builder.native_vector(
            ((PortName("x"), v_exp_3d),), family=OpFamilyId("view"),
            output_dtype=Slot.of(v_exp_3d.dtype), output_layout=out_lay, name="v_expand_view",
        )[0]

    has_mla_gate = bool(plan.mla_output_gate and not mqsmla)
    if has_mla_gate:
        mla_g_proj = builder.matmul(normed, weight_shape=(out_width, hidden), transpose_b=True, name="mla_g", capture=cap_decl)
        g_shape, g_dt = proj_ready.layout.shape, proj_ready.dtype
        if g_dt == DTypeCode.FP32:
            g_terms: tuple[VectorTermBinding, ...] = (
                VectorTermBinding("gate_sigmoid", "unary", "sigmoid", ("gate",), g_shape, DTypeCode.FP32),
                VectorTermBinding("gated_out", "binary", "mul", ("projected", "gate_sigmoid"), g_shape, DTypeCode.FP32),
            )
        else:
            g_terms = (
                VectorTermBinding(
                    "gate_fp32", "cast", "convert", ("gate",), g_shape, g_dt,
                    conversion=Slot.of(CastConversionSpec(g_dt, DTypeCode.FP32, RoundingMode.RNE, SaturationMode.IEEE_OVERFLOW)),
                ),
                VectorTermBinding("gate_sigmoid", "unary", "sigmoid", ("gate_fp32",), g_shape, DTypeCode.FP32),
                VectorTermBinding(
                    "gate_scale", "cast", "convert", ("gate_sigmoid",), g_shape, DTypeCode.FP32,
                    conversion=Slot.of(CastConversionSpec(DTypeCode.FP32, g_dt, RoundingMode.RNE, SaturationMode.IEEE_OVERFLOW)),
                ),
                VectorTermBinding("gated_out", "binary", "mul", ("projected", "gate_scale"), g_shape, g_dt),
            )
        proj_ready = builder.vector_ssa(
            terms=g_terms,
            inputs=((PortName("projected"), proj_ready), (PortName("gate"), mla_g_proj)),
            output_bindings=((PortName("gated_out"), PortName("out")),),
            family=make_op_family("mul"),
            name="gated_output",
            capture=cap_decl,
        )

    has_factorized_o = plan.o_groups > 0 and plan.o_lora_rank > 0
    o_qp = resolve_mla_linear_quant_profile(rctx, plan, qprof, "mla.o_a" if has_factorized_o else "mla.o")
    wo_a_batched_meta: tuple[int, int, bool] | None = None
    if has_factorized_o:
        o_b_qp = resolve_mla_linear_quant_profile(rctx, plan, qprof, "mla.o_b")
        eff_groups = max(1, plan.o_groups // tp)
        group_width = max(1, out_width // eff_groups)
        o_mid = eff_groups * plan.o_lora_rank
        mx_wo_a = rctx.scenario.hardware.arch_family == "A5" and o_qp.is_mxfp8
        batched_wo_a = mx_wo_a or eff_groups > 1 or tokens > 128
        if batched_wo_a:
            wo_a_batched_meta = (eff_groups, group_width, mx_wo_a)
            wo_a_3d_raw = builder.reshape(proj_ready, (tokens, eff_groups, group_width))
            wo_a_3d_in = _quantize_act(builder, wo_a_3d_raw, o_qp, "o_proj") if mx_wo_a else wo_a_3d_raw
            wo_a_3d = builder.matmul(
                wo_a_3d_in, weight_shape=(group_width, plan.o_lora_rank), transpose_b=False,
                weight_dtype=Slot.of(DTypeCode.FP8_E4M3) if mx_wo_a else EMPTY_SLOT,
                compute_dtype=Slot.of(DTypeCode.FP8_E4M3) if mx_wo_a else EMPTY_SLOT,
                output_dtype=Slot.of(qprof.act_dtype) if mx_wo_a else EMPTY_SLOT,
                name="wo_a", capture=cap_decl,
            )
            wo_a = builder.reshape(wo_a_3d, (tokens, o_mid))
        else:
            o_in = _quantize_act(builder, proj_ready, o_qp, "o_proj")
            wo_a = _linear(builder, o_in, out_dim=o_mid, in_dim=out_width, qprof=o_qp, name="wo_a", cap_decl=cap_decl)
        wo_b_in = _quantize_act(builder, wo_a, o_b_qp, "wo_b")
        o_proj = _linear(builder, wo_b_in, out_dim=hidden, in_dim=o_mid, qprof=o_b_qp, name="wo_b", cap_decl=cap_decl)
    else:
        o_in = _quantize_act(builder, proj_ready, o_qp, "o_proj")
        o_proj = _linear(builder, o_in, out_dim=hidden, in_dim=out_width, qprof=o_qp, name="o_proj", cap_decl=cap_decl)

    attn_final = (builder.collective(o_proj, kind="allreduce", axis="tp", group_size=tp, name="attn_allreduce", capture=cap_decl) if tp > 1 else o_proj )
    return attn_final, has_mla_gate, has_factorized_o, wo_a_batched_meta


def build_mla_attention_layer(
    ctx: LayerBuildContext,
    hidden_in: TensorValue,
    explain: ExplainAccumulator,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """[Cohesive-Pipeline] Build one canonical MLA / DSA / MQSMLA / TurboQuant layer with 4-layer tensor geometry."""
    rctx, plan = ctx.replica_ctx, ctx.plan
    tp, tokens = rctx.scenario.parallel.tp, rctx.active_tokens
    local_q_heads = max(1, (plan.num_heads or rctx.model.num_heads) // tp)
    q_lora = plan.q_lora_rank
    kv_lora = plan.kv_lora_rank or 512
    nope_dim = plan.qk_nope_head_dim or 128
    rope_dim = plan.qk_rope_head_dim if plan.mla_use_nope else (plan.qk_rope_head_dim or 64)
    mqsmla = is_mqsmla_plan(plan)
    v_dim = plan.v_head_dim or (kv_lora if mqsmla else nope_dim)
    kv_latent_width = kv_lora if (mqsmla or (plan.mla_use_nope and rope_dim == 0)) else (kv_lora + rope_dim)
    owns_indexer = bool(plan.indexer or plan.owns_topk or plan.index_query_per_layer)
    has_indexer = is_sparse_mla_plan(plan)
    index_topk = plan.index_topk or 2048

    qprof = resolve_mla_quant_profile(rctx, plan)
    validate_mla_ngp_contracts(ctx, qprof)
    prolog_mode = resolve_mla_prolog_mode(ctx, qprof)
    attn_phase: Literal["prefill", "decode"] = "prefill" if rctx.step.phase == "prefill" else "decode"
    cap_decl = build_capture_declaration(rctx.step, tokens, ctx.layer_idx)

    builder = LogicalGraphBuilder(prefix=ctx.prefix, layer_idx=ctx.layer_idx, role=rctx.role, stage=ctx.stage, requests=rctx.request_ids, replica=rctx.replica, capture_intent=Slot.of(rctx.capture_intent), )
    normed = builder.norm(hidden_in, kind="rmsnorm", eps=Slot.of(rctx.model.norm_eps), has_weight=True, name="norm1").normed
    effective_kv_lens = resolve_effective_kv_lens(rctx, plan, has_indexer=has_indexer, index_topk=index_topk)

    fused_prolog = prolog_mode != "decomposed"
    fused_sparse_proj = (not fused_prolog) and uses_fused_sparse_projections(ctx)
    prolog_spec: AttentionKernelSpec | None = None
    prolog_alias: StateAliasSpec | None = None
    prolog_geoms: tuple[PortFourLayerGeometry, ...] = ()
    prolog_lowering_call: NativeCallDeclaration | None = None
    kv_read_geoms: tuple[PortFourLayerGeometry, ...] = ()
    cache_reps: tuple[CacheRepresentation, ...] = ()
    extra_attn_inputs: list[tuple[PortName, TensorValue]] = []
    attn_ctrl_deps: list[NodeId] = []
    q_normed: TensorValue | None = None
    comp_normed: TensorValue | None = None
    has_conv_state = False
    mqsmla_win_dtype: DTypeCode = qprof.kv_dtype
    mqsmla_cmp_dtype: DTypeCode = qprof.kv_dtype
    mqsmla_pool_patch: CompressorPoolPatch | None = None
    mqsmla_compress_rotary_op_id: str | None = None
    tq_mqsmla_active = bool(mqsmla and qprof.is_turboquant and plan.owns_long_kv and plan.compress_ratio > 0)

    if fused_prolog:
        (
            q_absorbed_3d, q_rope_out, kv_stored, q_normed,
            prolog_spec, prolog_alias, prolog_geoms, prolog_lowering_call,
        ) = _emit_fused_prolog_branch(
            builder, ctx, normed=normed, prolog_mode=prolog_mode, qprof=qprof,
            local_q_heads=local_q_heads, q_lora=q_lora, kv_lora=kv_lora, nope_dim=nope_dim,
            rope_dim=rope_dim, has_indexer=owns_indexer, attn_phase=attn_phase, cap_decl=cap_decl,
        )
        attn_ctrl_deps.append(NodeId(q_rope_out.producer))
        if prolog_mode != "mlapo" and qprof.kv_dtype == DTypeCode.INT8 and rctx.scenario.hardware.arch_family == "A3":
            if len(kv_stored.layout.shape) == 3 and kv_stored.layout.shape[1] != 1:
                kv_narrow = builder.narrow(kv_stored, axis=1, start=0, length=1)
                kv_k_view = builder.materialize_view(kv_narrow, name="kv_k_view")
                kv_v_view = builder.materialize_view(kv_narrow, name="kv_v_view")
            else:
                kv_out_lay = Slot.of(TensorLayout.contiguous((tokens, 1, kv_lora)))
                kv_k_view = builder.native_vector(((PortName("x"), kv_stored),), family=OpFamilyId("view"), output_dtype=Slot.of(kv_stored.dtype), output_layout=kv_out_lay, name="kv_k_view")[0]
                kv_v_view = builder.native_vector(((PortName("x"), kv_stored),), family=OpFamilyId("view"), output_dtype=Slot.of(kv_stored.dtype), output_layout=kv_out_lay, name="kv_v_view")[0]
            extra_attn_inputs.append((PortName("value"), kv_v_view))
            kv_stored = kv_k_view
        kv_read_geoms = (PortFourLayerGeometry(PortName("kv_cache"), "input", make_paged_kv_geom(seq_lens=effective_kv_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size, head_dim=kv_latent_width, dtype=qprof.kv_dtype, pool_id=BufferName(f"{ctx.prefix}.mla_kv_pool"), access_mode="read", ), ), )
    else:
        q_proj_out, q_normed, kv_c, q_pe_rot, k_pe_rot, kv_a_for_store = _emit_decomposed_projections(builder, ctx, normed=normed, qprof=qprof, local_q_heads=local_q_heads, q_lora=q_lora, kv_lora=kv_lora, nope_dim=nope_dim, rope_dim=rope_dim, mqsmla=mqsmla, fused_sparse_proj=fused_sparse_proj, cap_decl=cap_decl, )
        if q_pe_rot is not None:
            attn_ctrl_deps.append(NodeId(q_pe_rot.producer))

        if mqsmla:
            cache_res = emit_mqsmla_dual_bank_cache(builder, ctx, normed=normed, kv_c=kv_c, qprof=qprof, kv_lora=kv_lora, effective_kv_lens=effective_kv_lens, cap_decl=cap_decl, )
            kv_stored, kv_read_geoms, cache_reps = cache_res.primary_kv, cache_res.kv_read_geometries, cache_res.cache_representations
            comp_normed, has_conv_state = cache_res.comp_normed, cache_res.has_conv_state
            mqsmla_win_dtype, mqsmla_pool_patch = cache_res.window_dtype, cache_res.compress_pool_patch
            mqsmla_cmp_dtype = cache_res.compressed_dtype
            mqsmla_compress_rotary_op_id = cache_res.compress_rotary_op_id
            if qprof.is_turboquant and cache_res.secondary_kv is not None:
                kv_stored = cache_res.secondary_kv
                extra_attn_inputs.append((PortName("ori_kv"), cache_res.primary_kv))
                if cache_res.scale_plane is not None:
                    extra_attn_inputs.append((PortName("cmp_kv_scales"), cache_res.scale_plane))
            elif not qprof.is_turboquant:
                if cache_res.secondary_kv is not None:
                    extra_attn_inputs.append((PortName("cmp_kv"), cache_res.secondary_kv))
                if cache_res.scale_plane is not None and cache_res.compressed_dtype in {DTypeCode.INT4, DTypeCode.FP4_E2M1}:
                    extra_attn_inputs.append((PortName("cmp_kv_scales"), cache_res.scale_plane))
        elif qprof.is_turboquant:
            cache_res = emit_turboquant_multi_plane_cache(builder, ctx, kv_c=kv_c, k_pe_rot=k_pe_rot, qprof=qprof, kv_lora=kv_lora, rope_dim=rope_dim, effective_kv_lens=effective_kv_lens, )
            kv_stored, kv_read_geoms, cache_reps = cache_res.primary_kv, cache_res.kv_read_geometries, cache_res.cache_representations
            kv_v_view = builder.materialize_view(kv_stored, name="kv_v_view")
            # Put single-output view first so data_deps order yields (q[bf16], key[int4], value[int4], ...).
            kv_k_primary = kv_v_view
            extra_attn_inputs.append((PortName("value"), kv_stored))
            if cache_res.scale_plane is not None:
                extra_attn_inputs.append((PortName("kv_scales"), cache_res.scale_plane))
            if cache_res.rope_plane is not None:
                extra_attn_inputs.append((PortName("kr_cache"), cache_res.rope_plane))
            kv_stored = kv_k_primary
        else:
            kv_state_id = StateHandleId(f"{ctx.prefix}.kv_latent")
            builder.declare_state(kv_state_id, "kv_latent", initial_version=0, native_layer_id=Slot.of(ctx.layer_idx))
            kv_pool_id = BufferName(f"{ctx.prefix}.mla_kv_pool")
            kv_alias = builder.advance_state_alias(kv_state_id, alias_kind="paged_slot_scatter", backing_pool_id=Slot.of(kv_pool_id))
            kv_write_geom = make_paged_kv_geom(seq_lens=rctx.q_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size, head_dim=kv_latent_width, dtype=qprof.kv_dtype, pool_id=kv_pool_id, access_mode="write", )
            store_extra: tuple[tuple[PortName, TensorValue], ...] = (
                ((PortName("k_pe"), k_pe_rot),) if k_pe_rot is not None
                else ((PortName("kv_a"), kv_a_for_store),) if (kv_a_for_store is not None and not plan.mla_do_rope and rope_dim > 0)
                else ()
            )
            store_in = kv_c
            is_packed_c8_store = (plan.qk_rope_head_dim == 0 or (has_indexer and plan.cache_kind == "dense")) and qprof.kv_dtype == DTypeCode.INT8
            if is_packed_c8_store:
                scale_cols = max(1, ceil(kv_lora / 128))
                rope_tail_b = (rope_dim * 2) if (not plan.mla_use_nope and plan.mla_do_rope and rope_dim > 0) else 0
                packed_row_bytes = kv_lora + rope_tail_b + scale_cols * 4
                bq_call = NativeCallDeclaration(
                    abi_id=Slot.of(cann_symbols.DynamicBlockQuantV2), native_kinds=("DynamicBlockQuant",),
                    inputs=(TensorGeometry(PortName("x"), Slot.of(qprof.act_dtype), Slot.of((tokens, kv_lora)), producer=Slot.of(NodeId(kv_c.producer))),),
                    outputs=(TensorGeometry(PortName("y"), Slot.of(DTypeCode.INT8), Slot.of((tokens, kv_lora))), TensorGeometry(PortName("scale"), Slot.of(DTypeCode.FP32), Slot.of((tokens, scale_cols))), ),
                )
                q_val, q_sc = builder.native_vector(((PortName("x"), kv_c),), family=OpFamilyId("quantize"), output_dtype=Slot.of(DTypeCode.INT8), native_call=Slot.of(bq_call), name="kv_c8_block_quant", capture=cap_decl, )
                tail_port = Slot.of(PortName("scale")) if rope_tail_b == 0 else EMPTY_SLOT
                cat_call = NativeCallDeclaration(
                    abi_id=Slot.of(cann_symbols.Cat), native_kinds=("ConcatD",),
                    inputs=(
                        TensorGeometry(PortName("x"), Slot.of(DTypeCode.INT8), Slot.of((tokens, kv_lora)), producer=Slot.of(NodeId(q_val.producer)), producer_port=Slot.of(PortName("y"))),
                        TensorGeometry(PortName("z"), Slot.of(DTypeCode.INT8), Slot.of((tokens, packed_row_bytes - kv_lora)), producer=Slot.of(NodeId(q_sc.producer)), producer_port=tail_port),
                    ),
                    outputs=(TensorGeometry(PortName("out"), Slot.of(DTypeCode.INT8), Slot.of((tokens, packed_row_bytes))),),
                )
                cat_extra_deps = (NodeId(k_pe_rot.producer),) if (k_pe_rot is not None and rope_tail_b > 0) else ()
                store_in = builder.native_vector(((PortName("x"), q_val),), family=OpFamilyId("tensor_materialization"), output_dtype=Slot.of(DTypeCode.INT8), native_call=Slot.of(cat_call), extra_deps=cat_extra_deps, name="kv_c8_pack_concat", capture=cap_decl, )[0]
                kv_stored = builder.cache_store(
                    store_in, kind="cache_store", cache_kind=Slot.of("mla"), kv_plane_count=Slot.of(1), kv_layout="PA_BBND",
                    row_bytes=Slot.of(packed_row_bytes), output_dtype=Slot.of(DTypeCode.INT8),
                    port_geometries=(PortFourLayerGeometry(PortName("kv_cache"), "inout", kv_write_geom),),
                    state_aliases=(kv_alias,), name="kv_cache_store", capture=cap_decl,
                )
            else:
                kv_stored = builder.cache_store(store_in, kind="cache_store", cache_kind=Slot.of("mla"), kv_plane_count=Slot.of(1), kv_layout="PA_BBND", extra_inputs=store_extra, port_geometries=(PortFourLayerGeometry(PortName("kv_cache"), "inout", kv_write_geom),), state_aliases=(kv_alias,), name="kv_cache_store", capture=cap_decl, )
            if qprof.kv_dtype == DTypeCode.INT8 and rctx.scenario.hardware.arch_family == "A3":
                kv_out_lay = Slot.of(TensorLayout.contiguous((tokens, 1, kv_stored.layout.shape[-1])))
                kv_k_view = builder.native_vector(((PortName("x"), kv_stored),), family=OpFamilyId("view"), output_dtype=Slot.of(kv_stored.dtype), output_layout=kv_out_lay, name="kv_k_view")[0]
                kv_v_view = builder.native_vector(((PortName("x"), kv_stored),), family=OpFamilyId("view"), output_dtype=Slot.of(kv_stored.dtype), output_layout=kv_out_lay, name="kv_v_view")[0]
                extra_attn_inputs.append((PortName("value"), kv_v_view))
                kv_stored = kv_k_view
            kv_read_geoms = (PortFourLayerGeometry(PortName("kv_cache"), "input", make_paged_kv_geom(seq_lens=effective_kv_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size, head_dim=kv_latent_width, dtype=qprof.kv_dtype, pool_id=kv_pool_id, access_mode="read", ), ), )

        if mqsmla:
            q_m_src = builder.narrow(q_proj_out, axis=1, start=0, length=local_q_heads * kv_lora) if q_proj_out.layout.shape[-1] != local_q_heads * kv_lora else q_proj_out
            q_absorbed_3d = builder.native_vector(
                ((PortName("x"), q_m_src),), family=OpFamilyId("view"),
                output_dtype=Slot.of(q_m_src.dtype),
                output_layout=Slot.of(TensorLayout.contiguous((tokens, local_q_heads, kv_lora))),
                name="q_mqsmla_view",
            )[0]
        else:
            if rope_dim > 0 and q_proj_out.layout.shape[-1] == local_q_heads * (nope_dim + rope_dim):
                q_proj_3d = builder.reshape(q_proj_out, (tokens, local_q_heads, nope_dim + rope_dim))
                q_nope_3d = builder.materialize_view(builder.narrow(q_proj_3d, axis=2, start=0, length=nope_dim), name="q_nope")
                if not plan.mla_do_rope:
                    q_rope_mat = builder.materialize_view(builder.narrow(q_proj_3d, axis=2, start=nope_dim, length=rope_dim), name="q_rope")
                    attn_ctrl_deps.append(NodeId(q_rope_mat.producer))
            else:
                q_nope_3d = builder.reshape(q_proj_out, (tokens, local_q_heads, nope_dim))
            q_absorbed_3d = builder.matmul(q_nope_3d, weight_shape=(nope_dim, kv_lora), transpose_b=False, name="q_absorb", capture=cap_decl)

    dcp = rctx.scenario.parallel.dcp
    pcp = max(1, rctx.scenario.parallel.pcp)
    dcp_tp_gather = min(tp, dcp) if (dcp > 1 and not mqsmla and rctx.role != "draft" and not rctx.scenario.parallel.dcp_q_replicate) else 1
    if dcp_tp_gather > 1:
        q_nope_g = TensorGeometry(PortName("q_nope"), Slot.of(q_absorbed_3d.dtype), Slot.of((tokens, local_q_heads, kv_lora)), producer=Slot.of(NodeId(q_absorbed_3d.producer)))
        q_rope_g = TensorGeometry(PortName("q_rope"), Slot.of(q_absorbed_3d.dtype), Slot.of((tokens, local_q_heads, max(1, rope_dim))))
        pack_out_g = TensorGeometry(PortName("out"), Slot.of(q_absorbed_3d.dtype), Slot.of((tokens, local_q_heads, kv_lora)))
        pack_call = NativeCallDeclaration(
            abi_id=Slot.of("_q_gather_prep_head_major_kernel"),
            native_kinds=("_q_gather_prep_head_major_kernel",),
            inputs=(q_nope_g, q_rope_g),
            outputs=(pack_out_g,),
        )
        q_packed = builder.native_vector(
            ((PortName("q_nope"), q_absorbed_3d),), family=OpFamilyId("elementwise"),
            output_dtype=Slot.of(q_absorbed_3d.dtype),
            output_layout=Slot.of(TensorLayout.contiguous((tokens, local_q_heads, kv_lora))),
            native_call=Slot.of(pack_call), name="dcp_query_pack", capture=cap_decl,
        )[0]
        q_gathered = builder.collective(
            q_packed, kind="allgather", axis="dcp", group_size=dcp_tp_gather, dim=1,
            name="dcp_query_allgather", stream="cp_comm_stream" if has_indexer else "", capture=cap_decl,
        )
        attn_ctrl_deps.append(NodeId(q_gathered.producer))
    idx_res = emit_dsa_indexer_subgraph(builder, ctx, normed=normed, q_normed=q_normed, cap_decl=cap_decl, explain=explain, comp_normed=comp_normed, has_conv_state=has_conv_state, )
    pcp_prefill = pcp > 1 and any(v.phase == "prefill" for v in rctx.views)
    pcp_kv_wire_width = 0
    if pcp_prefill and not mqsmla and rctx.role != "draft":
        pcp_kv_wire_width = (
            kv_stored.layout.shape[-1]
            if qprof.kv_dtype == DTypeCode.INT8
            else kv_latent_width
        )
        kv_pcp_ag = builder.collective(
            kv_stored, kind="allgather", axis="pcp", group_size=pcp, dim=0,
            name="pcp_kv_allgather", stream="cp_comm_stream", capture=cap_decl,
        )
        attn_ctrl_deps.append(NodeId(kv_pcp_ag.producer))

    if idx_res.topk_indices is not None:
        extra_attn_inputs.append((PortName("topk_indices"), idx_res.topk_indices))

    seqs = tuple((q, eff_kv) for q, eff_kv in zip(rctx.q_lens, idx_res.effective_kv_lens, strict=True))
    arch = rctx.scenario.hardware.arch_family
    emit_a5_nope_smla = bool(plan.qk_rope_head_dim == 0 and has_indexer and arch == "A5" and qprof.kv_dtype == DTypeCode.BF16)
    if emit_a5_nope_smla:
        batch_sz = max(1, len(seqs))
        meta_call = NativeCallDeclaration(
            abi_id=Slot.of("SparseFlashMlaMetadata"), implementation=Slot.of("cann_sparse_flash_mla_metadata"),
            batch=Slot.of(batch_sz), query_rows=Slot.of(tokens), kv_rows=Slot.of(max((c for _, c in seqs), default=1)),
            inputs=(TensorGeometry(PortName("cu_seqlens_q"), Slot.of(DTypeCode.INT32), Slot.of((batch_sz + 1,))), TensorGeometry(PortName("seqused_ori_kv"), Slot.of(DTypeCode.INT32), Slot.of((batch_sz,))), TensorGeometry(PortName("ori_topk_length"), Slot.of(DTypeCode.INT32), Slot.of((tokens,))), ),
            outputs=(TensorGeometry(PortName("metadata"), Slot.of(DTypeCode.INT32), Slot.of((128,)), storage_bytes=Slot.of(512)),),
        )
        meta_deps = (NodeId(idx_res.topk_indices.producer),) if idx_res.topk_indices is not None else ()
        (meta_val,) = builder.attention_metadata(
            (), metadata_call=meta_call, heads=local_q_heads, head_dim=kv_lora, sel_topk=index_topk,
            sequences=tuple(SequenceLengthPair(q, c) for q, c in seqs),
            schedule=Slot.of(parse_metadata_schedule("in_forward")),
            batch_query_grid=True, extra_deps=meta_deps, name="attn.ai_cpu_meta_SparseFlashMlaMetadata",
        )
        extra_attn_inputs.append((PortName("metadata"), meta_val))
    page_counts = tuple(ceil(eff_kv / rctx.block_size) for _, eff_kv in seqs)
    a3_weighted_pool = mqsmla and arch == "A3" and plan.compressor_kind == "weighted_pool" and not tq_mqsmla_active
    eff_attn_kv_dtype = qprof.act_dtype if (mqsmla and qprof.is_turboquant and not tq_mqsmla_active) else qprof.kv_dtype
    attn_variant: _AttnVariant = "mqsmla_v41" if (mqsmla and plan.compress_ratio > 0 and not a3_weighted_pool) else "paged_mla"
    ori_bank = plan.window if (mqsmla and not a3_weighted_pool) else 0
    cmp_bank = (max((max(0, eff - min(seq, plan.window)) for eff, seq in zip(idx_res.effective_kv_lens, rctx.seq_lens, strict=True)), default=0) if (mqsmla and plan.compress_ratio > 0 and not a3_weighted_pool) else 0 )
    eff_attn_fa_mode: Literal["none", "int8_c8", "mxfp8_qfa", "fp8", "turboquant_v4", "turboquant_sfa"] = (
        "none" if (mqsmla and qprof.is_turboquant and not tq_mqsmla_active) else qprof.fa_quant_mode
    )
    eff_attn_kv_layout: Literal["PA_BBND", "TURBOQUANT_SFA", "TURBOQUANT_V4"] = "PA_BBND" if (mqsmla and qprof.is_turboquant and not tq_mqsmla_active) else qprof.kv_layout
    attn_head_dim = (
        kv_lora
        if (eff_attn_fa_mode == "turboquant_sfa" or (eff_attn_fa_mode == "int8_c8" and (plan.mla_use_nope or not has_indexer)))
        else kv_latent_width
    )
    attn_spec = AttentionKernelSpec(
        variant=attn_variant, phase=attn_phase, batch_size=len(seqs), query_tokens=tokens,
        num_q_heads=local_q_heads, num_kv_heads=1, head_dim=attn_head_dim, v_head_dim=kv_lora,
        sequences=seqs, causal=not plan.noncausal_attention, window_size=0 if (mqsmla and plan.compress_ratio > 0) else ori_bank, kv_layout=eff_attn_kv_layout,
        kv_dtype=eff_attn_kv_dtype, query_dtype=qprof.act_dtype, output_dtype=qprof.act_dtype,
        fa_quant_mode=eff_attn_fa_mode,
        mla=Slot.of(MlaParams(kv_lora_rank=kv_lora, q_lora_rank=q_lora, qk_nope_head_dim=nope_dim, qk_rope_head_dim=rope_dim if plan.mla_do_rope else 0, v_head_dim=v_dim, absorbed=True, )),
        paged=Slot.of(PagedAttentionParams(
            page_size=rctx.block_size, page_counts=page_counts, block_table_cols=max(page_counts, default=1),
            selected_tokens=Slot.of(index_topk) if has_indexer else EMPTY_SLOT,
            is_mqsmla_packed=mqsmla and plan.compress_ratio > 0 and not a3_weighted_pool, ori_bank_tokens=ori_bank,
            cmp_bank_tokens=cmp_bank, cmp_ratio=max(1, plan.compress_ratio) if mqsmla else 1,
        )),
    )
    attn_out_3d = builder.attention(q_absorbed_3d, kv_stored, kind="mla", v_head_dim=kv_lora, kv_layout=eff_attn_kv_layout, attention_spec=Slot.of(attn_spec), extra_inputs=tuple(extra_attn_inputs), port_geometries=kv_read_geoms, control_deps=tuple(attn_ctrl_deps), name="attn", accepts_strided=True, capture=cap_decl, )
    attn_final, has_mla_gate, has_factorized_o, wo_a_batched_meta = _emit_output_epilog(builder, ctx, normed=normed, attn_out_3d=attn_out_3d, qprof=qprof, local_q_heads=local_q_heads, kv_lora=kv_lora, v_dim=v_dim, mqsmla=mqsmla, cap_decl=cap_decl, )

    nodes = list(builder.emit_logical_nodes(stage=ctx.stage, requests=rctx.request_ids, layer_idx=ctx.layer_idx))
    if pcp_kv_wire_width > 0:
        for p_idx, p_node in enumerate(nodes):
            if p_node.op_id == f"{ctx.prefix}.pcp_kv_allgather":
                in_sh = (tokens, pcp_kv_wire_width)
                out_sh = (tokens * pcp, pcp_kv_wire_width)
                p_dt = p_node.logical_outputs[0].dtype if p_node.logical_outputs else qprof.act_dtype
                in_lay = Slot.of(TensorLayoutDeclaration(shape=Slot.of(in_sh), storage_shape=Slot.of(in_sh)))
                out_lay = Slot.of(TensorLayoutDeclaration(shape=Slot.of(out_sh), storage_shape=Slot.of(out_sh)))
                t_ins = (
                    (replace(p_node.ports.tensor_inputs[0], shape=Slot.of(in_sh), layout=in_lay), *p_node.ports.tensor_inputs[1:])
                    if p_node.ports.tensor_inputs
                    else (TensorGeometry(PortName("x"), Slot.of(p_dt), Slot.of(in_sh), layout=in_lay),)
                )
                t_outs = (
                    (replace(p_node.ports.tensor_outputs[0], shape=Slot.of(out_sh), layout=out_lay), *p_node.ports.tensor_outputs[1:])
                    if p_node.ports.tensor_outputs
                    else (TensorGeometry(PortName("y"), Slot.of(p_dt), Slot.of(out_sh), layout=out_lay),)
                )
                l_outs = (
                    (replace(p_node.logical_outputs[0], shape=out_sh, logical_bytes=out_sh[0] * out_sh[1] * int(dtype_bytes(p_dt.value))), *p_node.logical_outputs[1:])
                    if p_node.logical_outputs else p_node.logical_outputs
                )
                nodes[p_idx] = replace(
                    p_node,
                    logical_outputs=l_outs,
                    ports=replace(p_node.ports, source_layout=in_lay, output_layout=out_lay, tensor_inputs=t_ins, tensor_outputs=t_outs),
                )
                break
    if fused_prolog and prolog_spec is not None and prolog_alias is not None:
        _patch_fused_prolog_node(nodes, op_id=f"{ctx.prefix}.mla_prolog.native", prolog_mode=prolog_mode, prolog_spec=prolog_spec, prolog_alias=prolog_alias, prolog_geoms=prolog_geoms, lowering_native_call=prolog_lowering_call, qprof=qprof, cap_decl=cap_decl, )
    else:
        if not fused_sparse_proj:
            patch_node_in_list(nodes, f"{ctx.prefix}.kv_a", linear_role=Slot.of(OpFamilyId("mla.kv_a")), capture=cap_decl)
        if not mqsmla:
            patch_node_in_list(nodes, f"{ctx.prefix}.q_absorb", linear_role=Slot.of(OpFamilyId("mla.q_absorb")), capture=cap_decl)
            _patch_transpose_bmm(nodes, f"{ctx.prefix}.q_absorb", tokens=tokens, heads=local_q_heads, in_dim=nope_dim, out_dim=kv_lora, act_dtype=qprof.act_dtype)
    if not mqsmla:
        patch_node_in_list(nodes, f"{ctx.prefix}.v_expand", linear_role=Slot.of(OpFamilyId("mla.v_expand")), capture=cap_decl)
        _patch_transpose_bmm(nodes, f"{ctx.prefix}.v_expand", tokens=tokens, heads=local_q_heads, in_dim=kv_lora, out_dim=v_dim, act_dtype=qprof.act_dtype)
    if has_mla_gate:
        patch_node_in_list(nodes, f"{ctx.prefix}.mla_g", linear_role=Slot.of(OpFamilyId("mla.g")), capture=cap_decl)
        _patch_flash_attention_gate_node(nodes, f"{ctx.prefix}.gated_output", tokens=tokens, width=local_q_heads * v_dim, act_dtype=qprof.act_dtype)
    if has_factorized_o:
        patch_node_in_list(nodes, f"{ctx.prefix}.wo_a", linear_role=Slot.of(OpFamilyId("mla.o_a")), capture=cap_decl)
        if wo_a_batched_meta is not None:
            eff_groups, group_width, mx_wo_a = wo_a_batched_meta
            _patch_factorized_wo_a(
                nodes, f"{ctx.prefix}.wo_a", tokens=tokens, eff_groups=eff_groups,
                group_width=group_width, lora_rank=plan.o_lora_rank, act_dtype=qprof.act_dtype, mx=mx_wo_a,
            )
        patch_node_in_list(nodes, f"{ctx.prefix}.wo_b", linear_role=Slot.of(OpFamilyId("mla.o_b")), capture=cap_decl)
    else:
        patch_node_in_list(nodes, f"{ctx.prefix}.o_proj", linear_role=Slot.of(OpFamilyId("mla.o")), capture=cap_decl)

    _patch_quant_gemm_scales(nodes, (f"{ctx.prefix}.qkv_a_proj", f"{ctx.prefix}.qkv_a", f"{ctx.prefix}.q_a", f"{ctx.prefix}.q_b", f"{ctx.prefix}.q_proj", f"{ctx.prefix}.kv_a", f"{ctx.prefix}.wo_a", f"{ctx.prefix}.wo_b", f"{ctx.prefix}.o_proj", f"{ctx.prefix}.index_q", ), qprof, arch=arch, prefix=ctx.prefix, )
    _patch_indexer_contracts(
        nodes, indexer_op_id=idx_res.indexer_op_id, index_quant_op_id=idx_res.index_quant_op_id,
        is_quant_indexer=idx_res.is_quant_indexer, use_complete_qli_v2=idx_res.use_complete_qli_v2,
        index_key_quant_op_id=idx_res.index_key_quant_op_id,
        index_scale_cast_op_id=idx_res.index_scale_cast_op_id,
        index_scale_store_op_id=idx_res.index_scale_store_op_id,
        index_basis_scale_op_id=idx_res.index_basis_scale_op_id,
        is_keypool=idx_res.is_keypool,
        is_dcp_sharded=idx_res.is_dcp_sharded,
        sharded_score_dtype=idx_res.sharded_score_dtype,
        sharded_merge_patches=idx_res.sharded_merge_patches,
        fp32_index_norm_op_id=idx_res.fp32_index_norm_op_id,
        fp32_index_weights_op_id=idx_res.fp32_index_weights_op_id,
        fp32_index_weights_scale_op_id=idx_res.fp32_index_weights_scale_op_id,
        fp32_index_weights_target_dtype=idx_res.fp32_index_weights_target_dtype,
        fused_kv_norm_op_id=f"{ctx.prefix}.kv_norm" if not fused_prolog else None,
        fused_index_norm_op_id=f"{ctx.prefix}.index_norm" if uses_fused_sparse_projections(ctx) else None,
        index_q_rotary_op_id=idx_res.index_q_rotary_op_id,
        index_k_rotary_op_id=idx_res.index_k_rotary_op_id,
        tokens=tokens, index_heads=plan.index_heads or 64, index_dim=plan.index_dim or 128,
        index_topk=index_topk, rope_dim=rope_dim,
        act_dtype=qprof.act_dtype, max_model_len=rctx.scenario.capacity.max_model_len, prefix=ctx.prefix,
        use_partial_rotary=bool(mqsmla and plan.mla_do_rope and rope_dim > 0),
    )
    patch_node_in_list(
        nodes, f"{ctx.prefix}.attn",
        attention_sequences=tuple(SequenceLengthPair(q, c) for q, c in seqs),
        kv_heads=Slot.of(1), page_size=Slot.of(rctx.block_size), kv_lora_rank=Slot.of(kv_lora),
        rotary_dim=Slot.of(rope_dim if plan.mla_do_rope else 0),
        program_kind=Slot.of("indexed_attention") if has_indexer else EMPTY_SLOT,
        capture=cap_decl,
    )
    c8_fia_view: Slot[AttentionTensorView] = (
        Slot.of(AttentionTensorView(
            query=Slot.of(TensorGeometry(PortName("q"), Slot.of(qprof.act_dtype), Slot.of((tokens, local_q_heads, kv_lora)))),
            key=Slot.of(TensorGeometry(PortName("k"), Slot.of(DTypeCode.INT8), Slot.of((tokens, 1, kv_lora)))),
            value=Slot.of(TensorGeometry(PortName("v"), Slot.of(DTypeCode.INT8), Slot.of((tokens, 1, kv_lora)))),
            output=Slot.of(TensorGeometry(PortName("out"), Slot.of(qprof.act_dtype), Slot.of((tokens, local_q_heads, kv_lora)))),
        ))
        if (not has_indexer) and qprof.kv_dtype == DTypeCode.INT8
        else Slot.of(AttentionTensorView(
            query=Slot.of(TensorGeometry(PortName("q"), Slot.of(qprof.act_dtype), Slot.of((tokens, local_q_heads, kv_lora)))),
            key=Slot.of(TensorGeometry(PortName("k"), Slot.of(DTypeCode.INT4), Slot.of((1, kv_lora)))),
            output=Slot.of(TensorGeometry(PortName("out"), Slot.of(qprof.act_dtype), Slot.of((tokens, local_q_heads, kv_lora)))),
        ))
        if tq_mqsmla_active
        else EMPTY_SLOT
    )
    dcp = rctx.scenario.parallel.dcp
    dcp_local_pairs: Slot[int] = EMPTY_SLOT
    if dcp > 1 and (not mqsmla) and has_indexer and not (plan.mla_use_nope and qprof.kv_dtype == DTypeCode.INT8):
        dcp_seqs = tuple((q, q + ceil(c / dcp) if q > 0 else 0) for q, c in seqs)
        dcp_local_pairs = Slot.of(sum(
            visible_sequence_pairs(q, c, causal=not plan.noncausal_attention, limit=index_topk)
            for q, c in dcp_seqs
        ))
    _patch_node_geoms_and_quant(
        nodes, f"{ctx.prefix}.attn",
        extra_port_geometries=idx_res.indexer_read_geometries if (idx_res.indexer_op_id is None and idx_res.indexer_read_geometries) else (),
        fa_quant_mode=Slot.of(eff_attn_fa_mode) if eff_attn_fa_mode != "none" else EMPTY_SLOT,
        kv_dtype=Slot.of(eff_attn_kv_dtype),
        cache_representations=cache_reps,
        compress_ratio=Slot.of(plan.compress_ratio) if (mqsmla and plan.compress_ratio > 0) else EMPTY_SLOT,
        sel_topk=Slot.of(index_topk) if has_indexer else EMPTY_SLOT,
        context_rows=Slot.of(sum(idx_res.effective_kv_lens)),
        attention_tensor_view=c8_fia_view,
        sequences_include_query=Slot.of(False) if has_indexer else EMPTY_SLOT,
        selection_index_read_bytes=Slot.of(idx_res.shared_topk_read_bytes) if idx_res.shared_topk_read_bytes > 0 else EMPTY_SLOT,
        local_pairs=dcp_local_pairs,
    )
    if idx_res.indexer_op_id is not None and idx_res.indexer_read_geometries:
        _patch_node_geoms_and_quant(nodes, idx_res.indexer_op_id, extra_port_geometries=idx_res.indexer_read_geometries)
    _patch_nope_and_keypool_nodes(
        nodes, ctx=ctx, idx_res=idx_res, qprof=qprof, tokens=tokens, local_q_heads=local_q_heads,
        kv_lora=kv_lora, v_dim=v_dim, rope_dim=rope_dim, index_topk=index_topk, seqs=seqs, has_indexer=has_indexer,
        mqsmla=mqsmla, emit_a5_nope_smla=emit_a5_nope_smla, fused_prolog=fused_prolog,
        mqsmla_win_dtype=mqsmla_win_dtype, mqsmla_cmp_dtype=mqsmla_cmp_dtype,
        mqsmla_pool_patch=mqsmla_pool_patch, mqsmla_compress_rotary_op_id=mqsmla_compress_rotary_op_id,
        attn_spec=attn_spec, tq_mqsmla_active=tq_mqsmla_active, eff_attn_kv_dtype=eff_attn_kv_dtype,
    )
    if mqsmla:
        _apply_window_mla_kv_stream(
            nodes, ctx=ctx, is_v41=is_v41_replicated_cache_model(rctx.model),
        )
    if idx_res.uses_dsa_indexer_aux:
        _apply_dsa_indexer_aux_ordering(nodes, ctx.prefix)

    attn_op_id = f"{ctx.prefix}.attn"
    explain.add_node(
        f"op:{attn_op_id}", "logical_op", f"L{ctx.layer_idx} MLA paged attention",
        (("prolog_mode", prolog_mode), ("pool_blocks", str(rctx.kv_pool_num_blocks)), ("active_kv_tokens", str(sum(idx_res.effective_kv_lens))), ("has_dsa_indexer", str(has_indexer)), ("is_mqsmla", str(mqsmla)), ("is_turboquant", str(qprof.is_turboquant)), ("fa_quant_mode", qprof.fa_quant_mode), ),
    )
    explain.link("policy:block_geometry", f"op:{attn_op_id}", "binds_paged_kv_geometry")
    explain.link("policy:parallel", f"op:{attn_op_id}", "shards_heads")
    if fused_prolog:
        prolog_op_id = f"{ctx.prefix}.mla_prolog.native"
        explain.add_node(f"op:{prolog_op_id}", "logical_op", f"L{ctx.layer_idx} fused {prolog_mode}", (("prolog_mode", prolog_mode), ("arch", rctx.scenario.hardware.arch_family)), )
        explain.link("policy:block_geometry", f"op:{prolog_op_id}", "binds_4d_prolog_abi")
    return tuple(nodes), attn_final


def _patch_flash_attention_gate_node(nodes: list[LogicalOpNode], op_id: str, *, tokens: int, width: int, act_dtype: DTypeCode) -> None:
    """Bind ``_flash_attention_gate_kernel`` with full ports and SFU-preserving ``VectorSemantics``."""
    gate_sym = SymbolName("_flash_attention_gate_kernel")
    shape = (tokens, width)
    nb = tokens * width * int(dtype_bytes(act_dtype.value))
    for idx, node in enumerate(nodes):
        if node.op_id != op_id:
            continue
        proj_id = node.data_deps[0] if len(node.data_deps) >= 1 else ""
        gate_id = node.data_deps[1] if len(node.data_deps) >= 2 else ""
        t_in = (
            TensorGeometry(PortName("projected"), Slot.of(act_dtype), Slot.of(shape), producer=Slot.of(NodeId(proj_id)) if proj_id else EMPTY_SLOT),
            TensorGeometry(PortName("gate"), Slot.of(act_dtype), Slot.of(shape), producer=Slot.of(NodeId(gate_id)) if gate_id else EMPTY_SLOT),
        )
        t_out = (TensorGeometry(PortName("out"), Slot.of(act_dtype), Slot.of(shape)),)
        decl = NativeCallDeclaration(abi_id=Slot.of("_flash_attention_gate_kernel"), native_kinds=("_flash_attention_gate_kernel",), inputs=t_in, outputs=t_out)
        proj_port = TensorPortContract("projected", "ND", act_dtype, shape, shape, nb, nb, producer_op_id=proj_id, producer_port_name="output")
        gate_port = TensorPortContract("gate", "ND", act_dtype, shape, shape, nb, nb, producer_op_id=gate_id, producer_port_name="output")
        out_port = TensorPortContract("out", "ND", act_dtype, shape, shape, nb, nb)
        sem = node.semantics.value if node.semantics.present and isinstance(node.semantics.value, VectorSemantics) else None
        new_sem = Slot.of(VectorSemantics(((PortName("projected"), proj_port), (PortName("gate"), gate_port)), sem.terms, ((PortName("gated_out"), out_port),), independent_rows=0)) if sem is not None else node.semantics
        nodes[idx] = replace(
            node,
            ports=replace(node.ports, tensor_inputs=t_in, tensor_outputs=t_out),
            semantics=new_sem,
            logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(gate_sym)),
            execution=replace(node.execution, lowering=replace(node.execution.lowering, native_kind=Slot.of(gate_sym), native_implementation=Slot.of(decl))),
        )
        break


def _patch_compressor_pool_node(node: LogicalOpNode, patch: CompressorPoolPatch, act_dtype: DTypeCode) -> LogicalOpNode:
    """Attach typed ``_pool_kernel`` or fused ``aclnnCompressor`` ABI onto a compression pool node."""
    aliases = (patch.conv_alias,) if (patch.conv_alias is not None and not patch.ring_op_id) else node.state_aliases
    kdecl = replace(
        node.execution.kernels.value if node.execution.kernels.present else KernelExecutionDeclarations(),
        compression_pool=Slot.of(patch.pool_params),
    )
    attn_c = replace(node.execution.attention, compress_ratio=Slot.of(patch.compress_ratio))
    if patch.is_gated_ring:
        pool_sym = SymbolName("_pool_kernel")
        attn_c = replace(attn_c, valid_store_rows=Slot.of(patch.pool_params.completed_rows))
        tw_c = replace(node.execution.token_work, token_aligned_rows=Slot.of(patch.tokens))
        low = replace(
            node.execution.lowering,
            semantic_family=Slot.of(OpFamilyId("elementwise")),
            kernel=Slot.of(pool_sym),
            native_kind=EMPTY_SLOT,
            native_kinds=(SymbolName("ZerosLike"), pool_sym),
            native_implementation=EMPTY_SLOT,
        )
        return _hydrate_source_abi(replace(
            node, state_aliases=aliases,
            logical_attrs=replace(node.logical_attrs, native_kind=EMPTY_SLOT),
            quant=replace(node.quant, input_format=Slot.of(act_dtype), output_format=Slot.of(act_dtype), state_dtype=Slot.of(DTypeCode.FP32)),
            execution=replace(node.execution, attention=attn_c, kernels=Slot.of(kdecl), token_work=tw_c, lowering=low),
        ))
    comp_sym = SymbolName(cann_symbols.Compressor)
    low = replace(
        node.execution.lowering,
        semantic_family=Slot.of(OpFamilyId("elementwise")),
        native_kind=Slot.of(comp_sym),
    )
    return replace(
        node, state_aliases=aliases,
        logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(comp_sym)),
        quant=replace(node.quant, input_format=Slot.of(act_dtype), output_format=Slot.of(act_dtype), state_dtype=Slot.of(DTypeCode.FP32)),
        execution=replace(node.execution, attention=attn_c, kernels=Slot.of(kdecl), lowering=low),
    )


def _patch_compressor_ring_node(node: LogicalOpNode, patch: CompressorPoolPatch) -> LogicalOpNode:
    """Attach typed ``_cache_update_kernel`` ABI and ``conv`` state alias onto gated-ring update."""
    ring_sym = SymbolName("_cache_update_kernel")
    aliases = (patch.conv_alias,) if patch.conv_alias is not None else node.state_aliases
    low = replace(
        node.execution.lowering,
        semantic_family=Slot.of(OpFamilyId("cache_store")),
        native_kind=Slot.of(ring_sym),
        kernel=Slot.of(ring_sym),
        native_implementation=EMPTY_SLOT,
    )
    return _hydrate_source_abi(replace(
        node, state_aliases=aliases,
        logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(ring_sym)),
        quant=replace(node.quant, input_format=Slot.of(DTypeCode.FP32), output_format=Slot.of(DTypeCode.FP32), state_dtype=Slot.of(DTypeCode.FP32)),
        execution=replace(node.execution, lowering=low),
    ))


_DSA_KV_STREAM = "dsa_kv_stream"
_DSA_BASE_KV_SUFFIXES = frozenset({"kv_a", "kv_norm", "kv_rotary"})
_DSA_INDEX_WEIGHT_SUFFIXES = frozenset({"index_weights", "index_weights_fp32", "index_weights_scale"})
_DSA_V4_COMPRESS_SUFFIXES = frozenset({
    "compress_input_cast", "compress_values", "compress_gates", "compress_pool",
    "compress_norm", "compress_rotary", "compressed_cache_store",
})


def _attach_control_edge(node: LogicalOpNode, pred_id: str) -> LogicalOpNode:
    if pred_id == node.op_id or pred_id in node.data_deps or pred_id in node.control_deps:
        return node
    existing = node.ports.control_edges.value_or(())
    if not any(edge.predecessor.value == pred_id for edge in existing):
        existing = (*existing, ControlEdgeRecord(NodeId(pred_id)))
    return replace(
        node,
        control_deps=(*node.control_deps, pred_id),
        ports=replace(node.ports, control_edges=Slot.of(existing)),
    )


def _apply_window_mla_kv_stream(nodes: list[LogicalOpNode], *, ctx: LayerBuildContext, is_v41: bool) -> None:
    """Assign MQSMLA KV/indexer-weight/V4-compress branch to ``dsa_kv_stream`` with join edges."""
    rctx, plan = ctx.replica_ctx, ctx.plan
    pcp = max(1, rctx.scenario.parallel.pcp)
    if (
        not is_mqsmla_plan(plan) or rctx.role == "draft" or plan.scope == "draft"
        or (not is_v41 and pcp > 1)
    ):
        return
    dsa_overlap = rctx.bundle.case.runtime.execution_overrides.multistream_dsv4_dsa_overlap
    if dsa_overlap.present and not dsa_overlap.value:
        return
    prefix = ctx.prefix
    has_pcp_gather = any(n.op_id == f"{prefix}.pcp_kv_gather" for n in nodes)
    suffixes = set(_DSA_BASE_KV_SUFFIXES) | (set() if has_pcp_gather else {"kv_cache_store"})
    if plan.indexer or plan.owns_index_k or plan.index_query_per_layer:
        suffixes |= _DSA_INDEX_WEIGHT_SUFFIXES
    if not is_v41 and plan.compressor_kind != "gated_ring":
        suffixes |= _DSA_V4_COMPRESS_SUFFIXES
    target_ids = {f"{prefix}.{s}" for s in suffixes}
    for i, node in enumerate(nodes):
        if node.op_id in target_ids and not node.stream:
            nodes[i] = replace(node, stream=_DSA_KV_STREAM)

    tail_ids: list[str] = []
    for cand in (f"{prefix}.kv_cache_store", f"{prefix}.compressed_cache_store"):
        if any(n.op_id == cand and n.stream == _DSA_KV_STREAM for n in nodes):
            tail_ids.append(cand)
    weight_tails = [
        n.op_id for n in nodes
        if n.stream == _DSA_KV_STREAM and n.op_id in {f"{prefix}.{s}" for s in _DSA_INDEX_WEIGHT_SUFFIXES}
    ]
    if weight_tails:
        tail_ids.append(weight_tails[-1])
    if not tail_ids:
        return
    join_idx = next(
        (
            i for cand in (f"{prefix}.output_inverse_rotary", f"{prefix}.wo_a", f"{prefix}.o_proj")
            for i, n in enumerate(nodes)
            if n.op_id == cand and n.stream != _DSA_KV_STREAM
        ),
        None,
    )
    if join_idx is not None:
        anchor = nodes[join_idx]
        for tid in tail_ids:
            anchor = _attach_control_edge(anchor, tid)
        nodes[join_idx] = anchor


def _apply_dsa_indexer_aux_ordering(nodes: list[LogicalOpNode], prefix: str) -> None:
    """Keep ``dsa_indexer_aux`` Q/Hadamard ops ordered before ``index_key_hadamard`` with clean join edges."""
    aux_stream = "dsa_indexer_aux"
    key_had_id = f"{prefix}.index_key_hadamard"
    q_aux_ids = {f"{prefix}.index_q", f"{prefix}.index_query_hadamard"}
    key_idx = next((i for i, n in enumerate(nodes) if n.op_id == key_had_id and n.stream == aux_stream), None)
    if key_idx is not None:
        moved_ids = {n.op_id for n in nodes[key_idx + 1:] if n.op_id in q_aux_ids and n.stream == aux_stream}
        if moved_ids:
            moved = [n for n in nodes if n.op_id in moved_ids]
            kept = [n for n in nodes if n.op_id not in moved_ids]
            insert_at = next(i for i, n in enumerate(kept) if n.op_id == key_had_id)
            kept[insert_at] = _attach_control_edge(kept[insert_at], moved[-1].op_id)
            nodes[:] = [*kept[:insert_at], *moved, *kept[insert_at:]]
    store_id, q_quant_id = f"{prefix}.index_cache_store", f"{prefix}.index_query_quantize"
    store_idx = next((i for i, n in enumerate(nodes) if n.op_id == store_id), None)
    q_quant_idx = next((i for i, n in enumerate(nodes) if n.op_id == q_quant_id), None)
    if (
        store_idx is not None and q_quant_idx is not None and q_quant_idx > store_idx
        and store_id not in nodes[q_quant_idx].data_deps
    ):
        nodes.insert(store_idx, nodes.pop(q_quant_idx))
    consumed_ids = {dep for n in nodes for dep in n.data_deps}
    aux_tail_candidates = frozenset({f"{prefix}.index_q", f"{prefix}.index_query_hadamard", f"{prefix}.index_key_hadamard"})
    aux_tails = [
        n.op_id for n in nodes
        if n.stream == aux_stream
        and n.op_id in aux_tail_candidates
        and n.op_id not in consumed_ids
    ]
    idx_pos = next((i for i, n in enumerate(nodes) if n.op_id == f"{prefix}.indexer"), None)
    if aux_tails and idx_pos is not None:
        anchor = nodes[idx_pos]
        for tail_id in aux_tails:
            anchor = _attach_control_edge(anchor, tail_id)
        nodes[idx_pos] = anchor


def _patch_nope_and_keypool_nodes(
    nodes: list[LogicalOpNode], *, ctx: LayerBuildContext, idx_res: IndexerBuildResult, qprof: MlaQuantProfile,
    tokens: int, local_q_heads: int, kv_lora: int, v_dim: int, rope_dim: int, index_topk: int,
    seqs: tuple[tuple[int, int], ...], has_indexer: bool, mqsmla: bool, emit_a5_nope_smla: bool,
    fused_prolog: bool, mqsmla_win_dtype: DTypeCode, mqsmla_cmp_dtype: DTypeCode,
    mqsmla_pool_patch: CompressorPoolPatch | None, mqsmla_compress_rotary_op_id: str | None,
    attn_spec: AttentionKernelSpec, tq_mqsmla_active: bool = False, eff_attn_kv_dtype: DTypeCode = DTypeCode.BF16,
) -> None:
    """[Cohesive-Pipeline] Attach native KeyPool/PoolKeyIndexer, MQSMLA scatter/compressor, InterleaveRope, and SFA ABI contracts."""
    rctx, plan, arch = ctx.replica_ctx, ctx.plan, ctx.replica_ctx.scenario.hardware.arch_family
    pool_patches: dict[str, CompressorPoolPatch] = {}
    ring_patches: dict[str, CompressorPoolPatch] = {}
    for p_patch in (mqsmla_pool_patch, idx_res.index_pool_patch):
        if p_patch is not None:
            pool_patches[p_patch.op_id] = p_patch
            if p_patch.ring_op_id:
                ring_patches[p_patch.ring_op_id] = p_patch
    for idx, node in enumerate(nodes):
        if node.op_id in pool_patches:
            nodes[idx] = _patch_compressor_pool_node(node, pool_patches[node.op_id], qprof.act_dtype)
        elif node.op_id in ring_patches:
            nodes[idx] = _patch_compressor_ring_node(node, ring_patches[node.op_id])
        elif mqsmla and node.op_id == f"{ctx.prefix}.kv_cache_store":
            is_a5 = arch == "A5"
            if is_a5 and mqsmla_win_dtype in {DTypeCode.FP8_E4M3, DTypeCode.INT4, DTypeCode.FP4_E2M1}:
                cache_dt = DTypeCode.UINT8 if mqsmla_win_dtype in {DTypeCode.INT4, DTypeCode.FP4_E2M1} else mqsmla_win_dtype
                win_grp = 32 if mqsmla_win_dtype == DTypeCode.FP8_E4M3 else 16
                row_b = float(544 if mqsmla_win_dtype == DTypeCode.FP8_E4M3 else 320)
                sym = SymbolName("KvCompressEpilogV2")
                out_g = TensorGeometry(PortName("output"), Slot.of(cache_dt), Slot.of((tokens, kv_lora)))
                nodes[idx] = _hydrate_source_abi(replace(
                    node,
                    semantic_kind="kv_compress_epilog",
                    logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(sym)),
                    ports=replace(node.ports, tensor_outputs=(out_g,)),
                    quant=replace(
                        node.quant,
                        kv_cache_dtype=Slot.of(mqsmla_win_dtype),
                        group_size=Slot.of(win_grp),
                        scale_dtype=Slot.of(DTypeCode.BF16),
                        output_dtype=Slot.of(cache_dt),
                        output_format=Slot.of(parse_numeric_format(cache_dt.value)),
                    ),
                    execution=replace(
                        node.execution,
                        lowering=replace(node.execution.lowering, native_kind=Slot.of(sym), native_implementation=EMPTY_SLOT),
                        attention=replace(node.execution.attention, cache_epilog=Slot.of(sym), direct_cache_write=Slot.of(True)),
                        memory=replace(node.execution.memory, cache_row_bytes=Slot.of(row_b), single_read_single_write=Slot.of(True)),
                    ),
                ))
            else:
                use_a5_bf16 = is_a5 and mqsmla_win_dtype not in {DTypeCode.INT8}
                abi_s = cann_symbols.ScatterNdUpdate if use_a5_bf16 else "_C_ascend.npu_scatter_nd_update_sk"
                kern_s = "ScatterNdUpdate" if use_a5_bf16 else "ScatterNdUpdateSk"
                var_dt = DTypeCode.INT8 if mqsmla_win_dtype == DTypeCode.INT8 else qprof.act_dtype
                idx_dt = DTypeCode.INT64 if use_a5_bf16 else DTypeCode.INT32
                cache_g = TensorGeometry(PortName("var"), Slot.of(var_dt), Slot.of((tokens, kv_lora)))
                idx_g = TensorGeometry(PortName("indices"), Slot.of(idx_dt), Slot.of((tokens, 2)))
                upd_g = replace(cache_g, port=PortName("updates"), producer=Slot.of(NodeId(node.data_deps[0])))
                nc = NativeCallDeclaration(abi_id=Slot.of(abi_s), native_kinds=(kern_s,), inputs=(cache_g, idx_g, upd_g), outputs=(cache_g,))
                sym = SymbolName(kern_s)
                nodes[idx] = replace(
                    node, logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(sym)),
                    ports=replace(node.ports, tensor_inputs=(cache_g, idx_g, upd_g), tensor_outputs=(cache_g,)),
                    execution=replace(node.execution, lowering=replace(node.execution.lowering, native_kind=Slot.of(sym), kernel=Slot.of(sym), native_implementation=Slot.of(nc))),
                )
        elif mqsmla and node.op_id == f"{ctx.prefix}.compressed_cache_store":
            is_a5 = arch == "A5"
            cmp_rows = max(1, sum(max(1, q // max(1, plan.compress_ratio)) for q in rctx.q_lens))
            if is_a5 and mqsmla_cmp_dtype in {DTypeCode.FP8_E4M3, DTypeCode.INT4, DTypeCode.FP4_E2M1}:
                cache_dt = DTypeCode.UINT8 if mqsmla_cmp_dtype in {DTypeCode.INT4, DTypeCode.FP4_E2M1} else mqsmla_cmp_dtype
                cmp_grp = 32 if mqsmla_cmp_dtype == DTypeCode.FP8_E4M3 else 16
                row_b = float(544 if mqsmla_cmp_dtype == DTypeCode.FP8_E4M3 else 320)
                sym = SymbolName("KvCompressEpilogV2")
                out_g = TensorGeometry(PortName("output"), Slot.of(cache_dt), Slot.of((cmp_rows, kv_lora)))
                nodes[idx] = _hydrate_source_abi(replace(
                    node,
                    semantic_kind="kv_compress_epilog",
                    logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(sym)),
                    ports=replace(node.ports, tensor_outputs=(out_g,)),
                    quant=replace(
                        node.quant,
                        kv_cache_dtype=Slot.of(mqsmla_cmp_dtype),
                        group_size=Slot.of(cmp_grp),
                        scale_dtype=Slot.of(DTypeCode.BF16),
                        output_dtype=Slot.of(cache_dt),
                        output_format=Slot.of(parse_numeric_format(cache_dt.value)),
                    ),
                    execution=replace(
                        node.execution,
                        lowering=replace(node.execution.lowering, native_kind=Slot.of(sym), native_implementation=EMPTY_SLOT),
                        attention=replace(node.execution.attention, cache_epilog=Slot.of(sym), direct_cache_write=Slot.of(True)),
                        memory=replace(node.execution.memory, cache_row_bytes=Slot.of(row_b), single_read_single_write=Slot.of(True)),
                    ),
                ))
            elif (not is_a5) or mqsmla_cmp_dtype in {DTypeCode.BF16, DTypeCode.FP16}:
                abi_s = cann_symbols.ScatterNdUpdate if is_a5 else "_C_ascend.npu_scatter_nd_update_sk"
                kern_s = "ScatterNdUpdate" if is_a5 else "ScatterNdUpdateSk"
                idx_dt = DTypeCode.INT64 if is_a5 else DTypeCode.INT32
                var_dt = DTypeCode.INT8 if mqsmla_cmp_dtype == DTypeCode.INT8 else qprof.act_dtype
                cache_g = TensorGeometry(PortName("var"), Slot.of(var_dt), Slot.of((cmp_rows, kv_lora)))
                idx_g = TensorGeometry(PortName("indices"), Slot.of(idx_dt), Slot.of((cmp_rows, 2)))
                upd_g = replace(cache_g, port=PortName("updates"), producer=Slot.of(NodeId(node.data_deps[0])))
                nc = NativeCallDeclaration(abi_id=Slot.of(abi_s), native_kinds=(kern_s,), inputs=(cache_g, idx_g, upd_g), outputs=(cache_g,))
                sym = SymbolName(kern_s)
                nodes[idx] = replace(
                    node, logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(sym)),
                    ports=replace(node.ports, tensor_inputs=(cache_g, idx_g, upd_g), tensor_outputs=(cache_g,)),
                    execution=replace(node.execution, lowering=replace(node.execution.lowering, native_kind=Slot.of(sym), kernel=Slot.of(sym), native_implementation=Slot.of(nc))),
                )
        elif (not fused_prolog) and mqsmla and plan.mla_do_rope and rope_dim > 0 and node.op_id in {
            f"{ctx.prefix}.kv_rotary", f"{ctx.prefix}.q_rotary", f"{ctx.prefix}.output_inverse_rotary",
            *(({mqsmla_compress_rotary_op_id},) if mqsmla_compress_rotary_op_id is not None else (set(),))[0],
        }:
            rot_heads = local_q_heads if node.op_id in {f"{ctx.prefix}.q_rotary", f"{ctx.prefix}.output_inverse_rotary"} else 1
            rot_hdim = v_dim if node.op_id == f"{ctx.prefix}.output_inverse_rotary" else kv_lora
            nodes[idx] = _patch_partial_rotary_node(
                node, tokens=tokens, heads=rot_heads, head_dim=rot_hdim, rope_dim=rope_dim, act_dtype=qprof.act_dtype,
            )
        elif idx_res.uses_triton_int8_iqc and node.op_id == idx_res.index_store_op_id:
            sym = SymbolName("_indexer_quant_cache_int8_kernel")
            kdim = plan.index_dim or 128
            row_sh, slot_sh, scale_sh = (tokens, kdim), (tokens,), (tokens, 1)
            iqc_src_id = node.data_deps[0] if node.data_deps else ""
            src_slot = Slot.of(NodeId(iqc_src_id)) if iqc_src_id else EMPTY_SLOT
            in_g = TensorGeometry(PortName("x"), Slot.of(DTypeCode.BF16), Slot.of(row_sh), producer=src_slot)
            slot_g = TensorGeometry(PortName("slots"), Slot.of(DTypeCode.INT32), Slot.of(slot_sh))
            k_out = TensorGeometry(PortName("key_cache"), Slot.of(DTypeCode.INT8), Slot.of(row_sh))
            sc_out = TensorGeometry(PortName("scale_cache"), Slot.of(DTypeCode.FP16), Slot.of(scale_sh))
            nc = NativeCallDeclaration(abi_id=Slot.of("_indexer_quant_cache_int8_kernel"), native_kinds=("_indexer_quant_cache_int8_kernel",), inputs=(in_g, slot_g, k_out, sc_out), outputs=(k_out, sc_out))
            x_p = TensorPortContract("x", "ND", DTypeCode.BF16, row_sh, row_sh, tokens * kdim * 2, tokens * kdim * 2, producer_op_id=iqc_src_id, producer_port_name="output")
            sl_p = TensorPortContract("slots", "ND", DTypeCode.INT32, slot_sh, slot_sh, tokens * 4, tokens * 4)
            k_p = TensorPortContract("key_cache", "ND", DTypeCode.INT8, row_sh, row_sh, tokens * kdim, tokens * kdim)
            sc_p = TensorPortContract("scale_cache", "ND", DTypeCode.FP16, scale_sh, scale_sh, tokens * 2, tokens * 2)
            max_red = ReductionTreeSpec((-1,), ReductionOrderKind.PAIRWISE_TREE, 1, DTypeCode.FP32, RoundingMode.RNE, SaturationMode.IEEE_OVERFLOW)
            iqc_sem = VectorSemantics(
                ((PortName("x"), x_p), (PortName("slots"), sl_p)),
                (
                    VectorTermBinding("x_fp32", "cast", "convert", ("x",), row_sh, DTypeCode.BF16, conversion=Slot.of(CastConversionSpec(DTypeCode.BF16, DTypeCode.FP32, RoundingMode.RNE, SaturationMode.IEEE_OVERFLOW))),
                    VectorTermBinding("abs_x", "unary", "abs", ("x_fp32",), row_sh, DTypeCode.FP32),
                    VectorTermBinding("abs_max", "reduce", "max", ("abs_x",), row_sh, DTypeCode.FP32, reduction=Slot.of(max_red)),
                    VectorTermBinding("scale_fp32", "binary", "div", ("abs_max", 127.0), slot_sh, DTypeCode.FP32),
                    VectorTermBinding("scale_bcast", "broadcast", "expand", ("scale_fp32",), row_sh, DTypeCode.FP32),
                    VectorTermBinding("normalized", "binary", "div", ("x_fp32", "scale_bcast"), row_sh, DTypeCode.FP32),
                    VectorTermBinding("quantized", "cast", "convert", ("normalized",), row_sh, DTypeCode.FP32, conversion=Slot.of(CastConversionSpec(DTypeCode.FP32, DTypeCode.INT8, RoundingMode.RNE, SaturationMode.SATFINITE))),
                    VectorTermBinding("scale_fp16", "cast", "convert", ("scale_fp32",), scale_sh, DTypeCode.FP32, conversion=Slot.of(CastConversionSpec(DTypeCode.FP32, DTypeCode.FP16, RoundingMode.RNE, SaturationMode.IEEE_OVERFLOW))),
                    VectorTermBinding("key_out", "indexed_move", "scatter", ("quantized", "slots"), row_sh, DTypeCode.INT8),
                    VectorTermBinding("scale_out", "indexed_move", "scatter", ("scale_fp16", "slots"), scale_sh, DTypeCode.FP16),
                ),
                ((PortName("key_out"), k_p), (PortName("scale_out"), sc_p)),
                independent_rows=tokens,
            )
            new_l_outs = (
                TensorSpec("key_cache", row_sh, DTypeCode.INT8, tokens * kdim),
                TensorSpec("scale_cache", scale_sh, DTypeCode.FP16, tokens * 2),
            )
            nodes[idx] = _hydrate_source_abi(replace(
                node,
                semantic_kind="indexer_quant_cache",
                logical_outputs=new_l_outs,
                semantics=Slot.of(iqc_sem),
                logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(sym)),
                ports=replace(node.ports, primary_output=Slot.of(PortName("key_cache")), tensor_inputs=(in_g, slot_g, k_out, sc_out), tensor_outputs=(k_out, sc_out)),
                quant=replace(node.quant, payload_dtype=Slot.of(DTypeCode.INT8), scale_format=Slot.of(DTypeCode.FP16), scale_dtype=Slot.of(DTypeCode.FP16), input_dtype=Slot.of(DTypeCode.FP32), input_format=Slot.of(DTypeCode.BF16), slot_dtype=Slot.of(DTypeCode.INT32)),
                execution=replace(
                    node.execution,
                    lowering=replace(node.execution.lowering, native_kind=Slot.of(sym), kernel=Slot.of(sym), native_implementation=Slot.of(nc)),
                    attention=replace(node.execution.attention, cache_epilog=Slot.of(sym), valid_store_rows=Slot.of(tokens)),
                ),
            ))
        elif idx_res.uses_a5_iqc and node.op_id == idx_res.index_store_op_id:
            sym = SymbolName(cann_symbols.IndexerQuantCache)
            kdim = plan.index_dim or 128
            a5_l_outs = (
                TensorSpec("cache", (tokens, kdim), DTypeCode.FP8_E4M3, tokens * kdim),
            )
            kv_p = (KvPortGeometry(PortName("key"), 1, kdim, DTypeCode.FP8_E4M3, Slot.of(kdim + 4)),)
            nodes[idx] = _hydrate_source_abi(replace(
                node,
                semantic_kind="indexer_quant_cache",
                logical_outputs=a5_l_outs,
                logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(sym)),
                ports=replace(node.ports, primary_output=Slot.of(PortName("cache")), kv_ports=kv_p),
                quant=replace(
                    node.quant,
                    payload_dtype=Slot.of(DTypeCode.FP8_E4M3),
                    output_format=Slot.of(DTypeCode.FP8_E4M3),
                    scale_format=Slot.of(DTypeCode.FP32),
                    scale_dtype=Slot.of(DTypeCode.FP32),
                    scale_count=Slot.of(1),
                    input_format=Slot.of(DTypeCode.BF16),
                    slot_dtype=Slot.of(DTypeCode.INT32),
                ),
                execution=replace(
                    node.execution,
                    lowering=replace(node.execution.lowering, native_kind=Slot.of(sym), kernel=Slot.of(SymbolName("IndexerQuantCache"))),
                    memory=replace(node.execution.memory, slot_table_bytes=Slot.of(0.0), single_read_single_write=Slot.of(True)),
                    attention=replace(node.execution.attention, cache_epilog=Slot.of(SymbolName("IndexerQuantCache")), kv_plane_count=Slot.of(1)),
                ),
            ))
        elif (idx_res.uses_triton_int8_iqc or idx_res.uses_a5_iqc) and idx_res.index_store_op_id is not None and node.op_id == idx_res.indexer_op_id:
            st_id = idx_res.index_store_op_id
            key_port = "key_cache" if idx_res.uses_triton_int8_iqc else "cache"
            existing_b = [
                replace(b, port=PortName(key_port)) if b.producer.value == st_id else b
                for b in node.ports.input_bindings.value_or(())
            ]
            if not any(b.producer.value == st_id for b in existing_b):
                existing_b.append(PortBindingRecord(NodeId(st_id), PortName(key_port)))
            new_in_prods = tuple(
                (i, pid, key_port if pid == st_id else pname)
                for i, pid, pname in node.input_producers
            )
            new_t_ins = tuple(
                replace(ti, producer_port=Slot.of(PortName(key_port)))
                if (ti.producer.present and ti.producer.value.value == st_id)
                else ti
                for ti in node.ports.tensor_inputs
            )
            new_l_ins = tuple(
                replace(li, name=key_port)
                if any(ip_idx == i and pid == st_id for ip_idx, pid, _ in node.input_producers)
                else li
                for i, li in enumerate(node.logical_inputs)
            )
            nodes[idx] = replace(
                node,
                logical_inputs=new_l_ins,
                input_producers=new_in_prods,
                ports=replace(node.ports, tensor_inputs=new_t_ins, input_bindings=Slot.of(tuple(existing_b))),
            )
        elif (not fused_prolog) and arch == "A3" and qprof.kv_dtype == DTypeCode.INT8 and plan.mla_do_rope and rope_dim > 0 and node.op_id in {f"{ctx.prefix}.rotary_pe", f"{ctx.prefix}.q_rotary_pe"}:
            rope_heads = local_q_heads if node.op_id == f"{ctx.prefix}.q_rotary_pe" else 1
            shape_4d = (tokens, rope_heads, 1, rope_dim)
            lay_4d = TensorLayout.contiguous(shape_4d)
            dep_id = node.data_deps[0] if node.data_deps else ""
            v_g = TensorGeometry(
                PortName("output"), dtype=Slot.of(qprof.act_dtype), shape=Slot.of(shape_4d),
                producer=Slot.of(NodeId(dep_id)) if dep_id else EMPTY_SLOT,
                producer_port=Slot.of(PortName("output")) if dep_id else EMPTY_SLOT,
                layout=Slot.of(TensorLayoutDeclaration(shape=Slot.of(shape_4d), strides=lay_4d.strides, offset=lay_4d.offset, storage_shape=Slot.of(lay_4d.storage_shape))),
            )
            nodes[idx] = replace(
                node,
                ports=OpPortContract(
                    tensor_outputs=(v_g,),
                    alias_of=Slot.of(NodeId(dep_id)) if dep_id else EMPTY_SLOT,
                    materialized=Slot.of(False),
                    materialization=Slot.of("view"),
                ),
            )
        elif (not fused_prolog) and arch == "A3" and qprof.kv_dtype == DTypeCode.INT8 and plan.mla_do_rope and rope_dim > 0 and node.op_id in {f"{ctx.prefix}.rope", f"{ctx.prefix}.q_rotary"}:
            rope_heads = local_q_heads if node.op_id == f"{ctx.prefix}.q_rotary" else 1
            shape_4d = (tokens, rope_heads, 1, rope_dim)
            x_g = TensorGeometry(PortName("input"), Slot.of(qprof.act_dtype), Slot.of(shape_4d))
            cs_g = TensorGeometry(PortName("cos"), Slot.of(qprof.act_dtype), Slot.of((tokens, 1, 1, rope_dim)))
            sn_g = TensorGeometry(PortName("sin"), Slot.of(qprof.act_dtype), Slot.of((tokens, 1, 1, rope_dim)))
            nodes[idx] = replace(
                node,
                semantic_kind="elementwise",
                logical_attrs=replace(node.logical_attrs, native_kind=EMPTY_SLOT),
                ports=replace(node.ports, tensor_inputs=(x_g, cs_g, sn_g), native_tensor_view=Slot.of(x_g)),
                quant=replace(node.quant, kv_cache_dtype=Slot.of(DTypeCode.INT8)),
                execution=replace(
                    node.execution,
                    attention=replace(node.execution.attention, rotary_dim=Slot.of(rope_dim), prefill_rotary_shape=Slot.of((tokens, rope_heads, rope_dim))),
                    lowering=replace(node.execution.lowering, native_kind=EMPTY_SLOT, semantic_family=Slot.of(OpFamilyId("elementwise"))),
                ),
            )
        elif idx_res.is_keypool and idx_res.keypool_state_gather_op_id is not None and node.op_id == idx_res.keypool_state_gather_op_id:
            st_sh = idx_res.keypool_state_shape.value if idx_res.keypool_state_shape.present else ()
            g_sh = node.logical_outputs[0].shape if node.logical_outputs else (max(1, len(rctx.views)), plan.index_kpool, 2 * (plan.index_dim or 128))
            g_in = (
                TensorGeometry(PortName("self"), Slot.of(DTypeCode.FP32), Slot.of(st_sh)),
                TensorGeometry(PortName("index"), Slot.of(DTypeCode.INT64), Slot.of(g_sh)),
            )
            g_out = (TensorGeometry(PortName("out"), Slot.of(DTypeCode.FP32), Slot.of(g_sh)),)
            kdecl = replace(
                node.execution.kernels.value if node.execution.kernels.present else KernelExecutionDeclarations(),
                state_shape=Slot.of(st_sh),
            )
            g_sem_slot = Slot.of(idx_res.keypool_state_gather_semantics) if idx_res.keypool_state_gather_semantics is not None else node.semantics
            nodes[idx] = replace(
                node,
                semantic_kind="tensor_select",
                semantics=g_sem_slot,
                ports=replace(node.ports, tensor_inputs=g_in, tensor_outputs=g_out),
                execution=replace(
                    node.execution,
                    kernels=Slot.of(kdecl),
                    lowering=replace(node.execution.lowering, native_call=EMPTY_SLOT, native_implementation=EMPTY_SLOT),
                ),
            )
        elif idx_res.is_keypool and node.op_id == f"{ctx.prefix}.cann_key_pool":
            kp_sym = SymbolName("KeyPool")
            kp_nc = node.execution.lowering.native_implementation if node.execution.lowering.native_implementation.present else node.execution.lowering.native_call
            nodes[idx] = replace(
                node,
                state_aliases=(idx_res.keypool_conv_alias,) if idx_res.keypool_conv_alias is not None else node.state_aliases,
                logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(kp_sym)),
                execution=replace(
                    node.execution,
                    lowering=replace(
                        node.execution.lowering,
                        native_kind=Slot.of(kp_sym),
                        kernel=Slot.of(kp_sym),
                        native_call=kp_nc,
                        native_implementation=EMPTY_SLOT,
                    ),
                ),
            )
        elif idx_res.is_keypool and node.op_id == idx_res.keypool_cache_write_op_id:
            sym = SymbolName("_write_keypool_caches_kernel")
            sc_dt = idx_res.keypool_score_dtype or DTypeCode.BF16
            cap_rows = max(1, min(tokens, tokens // max(1, plan.index_kpool) + max(1, len(rctx.views))))
            kdim = plan.index_dim or 128
            kp_in = (TensorGeometry(PortName("keys"), Slot.of(DTypeCode.BF16), Slot.of((cap_rows, kdim)), producer=Slot.of(NodeId(node.data_deps[0]))), TensorGeometry(PortName("slots"), Slot.of(DTypeCode.INT32), Slot.of((cap_rows,))), )
            pooled_g = TensorGeometry(PortName("pooled_cache"), Slot.of(sc_dt), Slot.of((cap_rows, kdim)))
            key_g = TensorGeometry(PortName("key_cache"), Slot.of(DTypeCode.BF16), Slot.of((max(1, len(rctx.views)) * plan.index_kpool, kdim)))
            nc = NativeCallDeclaration(abi_id=Slot.of("_write_keypool_caches_kernel"), native_kinds=("_write_keypool_caches_kernel",), inputs=kp_in, outputs=(key_g,))
            nodes[idx] = replace(node, logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(sym)), ports=replace(node.ports, tensor_inputs=kp_in, tensor_outputs=(pooled_g, key_g)), execution=replace(node.execution, lowering=replace(node.execution.lowering, native_kind=Slot.of(sym), native_implementation=Slot.of(nc))), )
        elif idx_res.is_keypool and node.op_id == f"{ctx.prefix}.cann_keypool_nonempty_inputs":
            sym = SymbolName("_prepare_nonempty_keypool_inputs_kernel")
            reqs = max(1, len(rctx.views)) + 1
            kdecl = node.execution.kernels.value if node.execution.kernels.present else KernelExecutionDeclarations()
            kdecl = replace(kdecl, native_requests=Slot.of(reqs), active_sequences=Slot.of(reqs - 1))
            prep_nc = NativeCallDeclaration(
                abi_id=Slot.of("_prepare_nonempty_keypool_inputs_kernel"),
                native_kinds=("_prepare_nonempty_keypool_inputs_kernel",),
                inputs=(TensorGeometry(PortName("raw_lengths"), Slot.of(DTypeCode.INT32), Slot.of((reqs,))), TensorGeometry(PortName("raw_positions"), Slot.of(DTypeCode.INT32), Slot.of((reqs,))), ),
                outputs=(TensorGeometry(PortName("nonempty_indices"), Slot.of(DTypeCode.INT32), Slot.of((reqs,))),),
            )
            prep_sem_slot = Slot.of(idx_res.keypool_prep_semantics) if idx_res.keypool_prep_semantics is not None else node.semantics
            nodes[idx] = replace(node, logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(sym)), semantics=prep_sem_slot, execution=replace(node.execution, lowering=replace(node.execution.lowering, native_kind=Slot.of(sym), kernel=Slot.of(sym), native_call=Slot.of(prep_nc), native_implementation=EMPTY_SLOT), kernels=Slot.of(kdecl), ), )
        elif idx_res.is_keypool and node.op_id == idx_res.indexer_op_id:
            sym = SymbolName("PoolKeyIndexer")
            sc_dt = idx_res.keypool_score_dtype or DTypeCode.BF16
            kheads, kdim = plan.index_heads or 64, plan.index_dim or 128
            native_rows = tokens + 1
            index_cols = index_topk + max(1, plan.index_kpool) - 1
            kdecl = node.execution.kernels.value if node.execution.kernels.present else KernelExecutionDeclarations()
            kdecl = replace(kdecl, score_dtype=Slot.of(sc_dt), active_sequences=Slot.of(len(seqs)))
            q_g = TensorGeometry(PortName("query"), Slot.of(sc_dt), Slot.of((native_rows, kheads, kdim)), producer=Slot.of(NodeId(node.data_deps[0])))
            k_g = TensorGeometry(PortName("key"), Slot.of(sc_dt), Slot.of((native_rows, kdim)), producer=Slot.of(NodeId(node.data_deps[1])))
            w_g = TensorGeometry(PortName("weights"), Slot.of(DTypeCode.FP16 if sc_dt == DTypeCode.INT8 else DTypeCode.BF16), Slot.of((native_rows, kheads)))
            idx_in: tuple[TensorGeometry, ...]
            if sc_dt in {DTypeCode.INT8, DTypeCode.FP8_E4M3}:
                desc_dt = DTypeCode.FP16 if sc_dt == DTypeCode.INT8 else DTypeCode.FP32
                idx_in = (q_g, k_g, w_g, TensorGeometry(PortName("q_descale"), Slot.of(desc_dt), Slot.of((native_rows, kheads))), TensorGeometry(PortName("k_descale"), Slot.of(desc_dt), Slot.of((native_rows,))))
                kp_out = (TensorGeometry(PortName("sparse_indices"), Slot.of(DTypeCode.INT32), Slot.of((native_rows, index_cols))),)
                nc = NativeCallDeclaration(abi_id=Slot.of(cann_symbols.PoolKeyIndexer), native_kinds=("PoolKeyIndexer",), inputs=idx_in, outputs=kp_out)
                low = replace(node.execution.lowering, native_kind=Slot.of(sym), kernel=Slot.of(sym), native_call=Slot.of(nc), native_implementation=Slot.of(nc))
            else:
                idx_in = (q_g, k_g, w_g)
                kp_out = (TensorGeometry(PortName("output"), Slot.of(DTypeCode.INT32), Slot.of((native_rows, index_cols))),)
                nc = NativeCallDeclaration(abi_id=Slot.of("PoolKeyIndexer"), native_kinds=("PoolKeyIndexer",), inputs=idx_in, outputs=kp_out)
                low = replace(node.execution.lowering, native_kind=Slot.of(sym), kernel=Slot.of(sym), native_call=Slot.of(nc))
            kp_l_outs = (TensorSpec(node.logical_outputs[0].name, (native_rows, index_cols), DTypeCode.INT32, native_rows * index_cols * 4),)
            nodes[idx] = replace(node, logical_outputs=kp_l_outs, logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(sym)), ports=replace(node.ports, tensor_inputs=idx_in, tensor_outputs=kp_out), execution=replace(node.execution, lowering=low, kernels=Slot.of(kdecl)), )
        elif idx_res.is_keypool and idx_res.keypool_pack_op_id is not None and node.op_id == idx_res.keypool_pack_op_id:
            pack_sym = SymbolName("cann_keypool_pack")
            native_rows = tokens + 1
            index_cols = index_topk + max(1, plan.index_kpool) - 1
            idx_dep = node.data_deps[0] if node.data_deps else ""
            pack_in = (
                TensorGeometry(PortName("pool_indices"), Slot.of(DTypeCode.INT32), Slot.of((native_rows, index_cols)), producer=Slot.of(NodeId(idx_dep)) if idx_dep else EMPTY_SLOT),
                TensorGeometry(PortName("seq_lens"), Slot.of(DTypeCode.INT32), Slot.of((tokens,))),
            )
            pack_out = (TensorGeometry(PortName("token_indices"), Slot.of(DTypeCode.INT32), Slot.of((tokens, index_cols))),)
            pack_nc = NativeCallDeclaration(
                abi_id=Slot.of("_pack_indices_kernel"),
                caller=Slot.of("_pack_indices_kernel"),
                inputs=pack_in,
                outputs=pack_out,
                native_kinds=("_pack_indices_kernel",),
            )
            kdecl = replace(
                node.execution.kernels.value if node.execution.kernels.present else KernelExecutionDeclarations(),
                native_requests=Slot.of(len(seqs) + 1),
                active_sequences=Slot.of(len(seqs)),
            )
            pack_sem_slot = Slot.of(idx_res.keypool_pack_semantics) if idx_res.keypool_pack_semantics is not None else node.semantics
            nodes[idx] = replace(
                node,
                semantics=pack_sem_slot,
                logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(pack_sym)),
                ports=replace(node.ports, tensor_inputs=pack_in, tensor_outputs=pack_out),
                execution=replace(
                    node.execution,
                    lowering=replace(
                        node.execution.lowering,
                        native_kind=Slot.of(pack_sym),
                        kernel=Slot.of(pack_sym),
                        native_call=Slot.of(pack_nc),
                        native_implementation=EMPTY_SLOT,
                    ),
                    kernels=Slot.of(kdecl),
                    operands=Slot.of(OperandExecutionDeclaration(selection_capacity=Slot.of(index_cols))),
                ),
            )
        elif (plan.qk_rope_head_dim == 0 or (has_indexer and plan.cache_kind == "dense")) and qprof.kv_dtype == DTypeCode.INT8 and node.op_id == f"{ctx.prefix}.kv_c8_block_quant":
            sym = SymbolName("DynamicBlockQuant")
            bq_in = (TensorGeometry(PortName("x"), Slot.of(qprof.act_dtype), Slot.of((tokens, kv_lora)), producer=Slot.of(NodeId(node.data_deps[0]))),)
            bq_out = (TensorGeometry(PortName("y"), Slot.of(DTypeCode.INT8), Slot.of((tokens, kv_lora))), TensorGeometry(PortName("scale"), Slot.of(DTypeCode.FP32), Slot.of((tokens, max(1, ceil(kv_lora / 128))))), )
            bq_nc = NativeCallDeclaration(abi_id=Slot.of(cann_symbols.DynamicBlockQuantV2), native_kinds=("DynamicBlockQuant",), inputs=bq_in, outputs=bq_out)
            nodes[idx] = replace(
                node,
                ports=replace(node.ports, tensor_inputs=bq_in, tensor_outputs=bq_out),
                quant=replace(node.quant, input_dtype=Slot.of(qprof.act_dtype), output_dtype=Slot.of(DTypeCode.INT8), group_size=Slot.of(128), activation_group_size=Slot.of(128), scale_dtype=Slot.of(DTypeCode.FP32)),
                logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(sym)),
                execution=replace(node.execution, lowering=replace(node.execution.lowering, native_kind=Slot.of(sym), native_implementation=Slot.of(bq_nc), semantic_family=Slot.of(OpFamilyId("quantize")))),
            )
        elif (plan.qk_rope_head_dim == 0 or (has_indexer and plan.cache_kind == "dense")) and qprof.kv_dtype == DTypeCode.INT8 and node.op_id == f"{ctx.prefix}.kv_c8_pack_concat":
            sym = SymbolName("ConcatD")
            scale_cols = max(1, ceil(kv_lora / 128))
            rope_tail_b = (rope_dim * 2) if (not plan.mla_use_nope and plan.mla_do_rope and rope_dim > 0) else 0
            packed_w = kv_lora + rope_tail_b + scale_cols * 4
            src_id = NodeId(node.data_deps[0])
            tail_port = Slot.of(PortName("scale")) if rope_tail_b == 0 else EMPTY_SLOT
            cat_in = (TensorGeometry(PortName("x"), Slot.of(DTypeCode.INT8), Slot.of((tokens, kv_lora)), producer=Slot.of(src_id), producer_port=Slot.of(PortName("y"))), TensorGeometry(PortName("z"), Slot.of(DTypeCode.INT8), Slot.of((tokens, packed_w - kv_lora)), producer=Slot.of(src_id), producer_port=tail_port), )
            cat_out = (TensorGeometry(PortName("out"), Slot.of(DTypeCode.INT8), Slot.of((tokens, packed_w))),)
            cat_nc = NativeCallDeclaration(abi_id=Slot.of(cann_symbols.Cat), native_kinds=("ConcatD",), inputs=cat_in, outputs=cat_out)
            nodes[idx] = replace(
                node, logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(sym)),
                ports=replace(node.ports, tensor_inputs=cat_in, tensor_outputs=cat_out),
                execution=replace(node.execution, lowering=replace(node.execution.lowering, native_kind=Slot.of(sym), native_implementation=Slot.of(cat_nc), semantic_family=Slot.of(OpFamilyId("tensor_materialization")))),
            )
        elif (
            plan.qk_rope_head_dim == 0
            or (
                has_indexer and plan.cache_kind == "dense"
                and (
                    qprof.kv_dtype == DTypeCode.INT8
                    or (arch == "A3" and plan.mla_do_rope and qprof.kv_dtype in {DTypeCode.BF16, DTypeCode.FP16})
                )
            )
        ) and node.op_id == f"{ctx.prefix}.kv_cache_store":
            is_c8 = qprof.kv_dtype == DTypeCode.INT8
            use_sk = is_c8 or (arch == "A3" and has_indexer and plan.cache_kind == "dense" and plan.qk_rope_head_dim > 0)
            abi_s = "_C_ascend.npu_scatter_nd_update_sk" if use_sk else cann_symbols.ScatterNdUpdate
            kern_s = "ScatterNdUpdateSk" if use_sk else "ScatterNdUpdate"
            rope_tail_b = (rope_dim * 2) if (is_c8 and not plan.mla_use_nope and plan.mla_do_rope and rope_dim > 0) else 0
            dense_row_w = kv_lora + (rope_dim if (plan.mla_do_rope and rope_dim > 0) else 0)
            row_w = (kv_lora + rope_tail_b + max(1, ceil(kv_lora / 128)) * 4) if is_c8 else dense_row_w
            dt = DTypeCode.INT8 if is_c8 else qprof.act_dtype
            idx_dt = DTypeCode.INT64 if is_c8 else DTypeCode.INT32
            cache_g = TensorGeometry(PortName("var"), Slot.of(dt), Slot.of((tokens, row_w)))
            idx_g = TensorGeometry(PortName("indices"), Slot.of(idx_dt), Slot.of((tokens, 1 if is_c8 else 2)))
            upd_g = replace(cache_g, port=PortName("updates"), producer=Slot.of(NodeId(node.data_deps[0])))
            nc = NativeCallDeclaration(abi_id=Slot.of(abi_s), native_kinds=(kern_s,), inputs=(cache_g, idx_g, upd_g), outputs=(cache_g,))
            sym = SymbolName(kern_s)
            nodes[idx] = replace(
                node, logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(sym)),
                ports=replace(node.ports, tensor_inputs=(cache_g, idx_g, upd_g), tensor_outputs=(cache_g,)),
                execution=replace(node.execution, lowering=replace(node.execution.lowering, native_kind=Slot.of(sym), kernel=Slot.of(sym), native_implementation=Slot.of(nc))),
            )
        elif (not mqsmla) and (not plan.mla_do_rope) and rope_dim > 0 and qprof.kv_dtype in {DTypeCode.BF16, DTypeCode.FP16} and node.op_id == f"{ctx.prefix}.kv_cache_store":
            nodes[idx] = replace(
                node,
                ports=replace(
                    node.ports,
                    tensor_inputs=(
                        *node.ports.tensor_inputs,
                        TensorGeometry(PortName("key"), shape=Slot.of((tokens, kv_lora))),
                        TensorGeometry(PortName("value"), shape=Slot.of((tokens, rope_dim))),
                    ),
                ),
            )
        elif node.op_id == f"{ctx.prefix}.dcp_query_pack":
            pack_sym = SymbolName("_q_gather_prep_head_major_kernel")
            nodes[idx] = _hydrate_source_abi(replace(
                node,
                logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(pack_sym)),
                execution=replace(node.execution, lowering=replace(node.execution.lowering, native_kind=Slot.of(pack_sym), kernel=Slot.of(pack_sym))),
            ))
        elif mqsmla and node.op_id == f"{ctx.prefix}.attn" and (not tq_mqsmla_active) and (
            (arch == "A5" and (mqsmla_win_dtype == DTypeCode.FP8_E4M3 or (rctx.step.phase != "prefill" and eff_attn_kv_dtype in {DTypeCode.BF16, DTypeCode.FP16})))
            or (arch == "A3" and is_v41_replicated_cache_model(rctx.model) and rctx.step.phase != "prefill" and eff_attn_kv_dtype in {DTypeCode.BF16, DTypeCode.FP16})
        ):
            has_gated_ring = any(lp.compressor_kind == "gated_ring" for lp in rctx.model.layer_plans)
            raw_provs = rctx.scenario.spec.env.installed_providers
            has_tilelang = is_set(raw_provs) and "tilelang" in raw_provs
            is_a5_mqsmla = arch == "A5" and has_gated_ring and mqsmla_win_dtype == DTypeCode.FP8_E4M3 and mqsmla_cmp_dtype == DTypeCode.FP4_E2M1
            if is_a5_mqsmla and has_tilelang:
                sym = SymbolName("tilelang_dsl.mixed_quant_sparse_flash_mla")
            elif is_a5_mqsmla and local_q_heads >= 64 and local_q_heads % 16 == 0:
                sym = SymbolName(cann_symbols.MixedQuantSparseFlashMla)
            else:
                sym = SymbolName(cann_symbols.SparseFlashMla)
            mqsmla_contract = Slot.of(NativeAttentionContract(abi=sym, geometry=attn_spec))
            nodes[idx] = replace(
                node,
                logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(sym)),
                execution=replace(
                    node.execution,
                    lowering=replace(node.execution.lowering, native_kind=Slot.of(sym)),
                    attention=replace(node.execution.attention, attention_contract=mqsmla_contract),
                ),
            )
        elif mqsmla and (not tq_mqsmla_active) and node.op_id == f"{ctx.prefix}.attn":
            fia_var: Literal["mla_prefill", "mla_decode"] = "mla_prefill" if rctx.step.phase == "prefill" else "mla_decode"
            pcp_d, dcp_d = rctx.scenario.parallel.pcp, rctx.scenario.parallel.dcp
            fia_seqs = tuple((q, max(q, c)) for q, c in seqs)
            fia_cp: Slot[ContextParallelParams] = EMPTY_SLOT
            if pcp_d > 1 or dcp_d > 1:
                cp_m: Literal["hybrid_pcp_dcp", "pcp_ring", "dcp_gather"] = "hybrid_pcp_dcp" if pcp_d > 1 and dcp_d > 1 else ("pcp_ring" if pcp_d > 1 else "dcp_gather")
                fia_cp = Slot.of(ContextParallelParams(pcp_d, dcp_d, cp_mode=cp_m, pcp_rank_q_lens=tuple(qn for qn, _ in fia_seqs) if pcp_d > 1 else (), pcp_rank_kv_lens=tuple(cn for _, cn in fia_seqs) if pcp_d > 1 else (), dcp_local_kv_heads=1 if dcp_d > 1 else 0))
            fia_mla = (
                Slot.of(replace(attn_spec.mla.value, qk_nope_head_dim=kv_lora, qk_rope_head_dim=0))
                if (attn_spec.mla.present and plan.mla_variant == "latent_mqa" and attn_spec.head_dim == kv_lora == attn_spec.v_head_dim)
                else attn_spec.mla
            )
            fia_spec = replace(attn_spec, variant=fia_var, sequences=fia_seqs, kv_layout="PACKED_LATENT", paged=EMPTY_SLOT, cp=fia_cp, mla=fia_mla)
            fia_contract = Slot.of(NativeAttentionContract(abi=SymbolName(cann_symbols.FusedInferAttentionScore), geometry=fia_spec))
            nodes[idx] = replace(
                node,
                execution=replace(
                    node.execution,
                    attention=replace(
                        node.execution.attention,
                        kv_lens=tuple(c for _, c in seqs),
                        attention_contract=fia_contract,
                    ),
                ),
            )
        elif (not mqsmla) and has_indexer and node.op_id == f"{ctx.prefix}.attn":
            idx_geom = AttentionIndexGeometry(query_rows=Slot.of(tokens), logical_heads=Slot.of(local_q_heads), physical_heads=Slot.of(local_q_heads), head_dim=Slot.of(kv_lora), context_partitions=Slot.of(max(1, rctx.scenario.parallel.dcp)), top_k=Slot.of(index_topk), kv_lengths=tuple(c for _, c in seqs), )
            if emit_a5_nope_smla:
                sym = SymbolName(cann_symbols.SparseFlashMla)
                meta_id = f"{ctx.prefix}.attn.ai_cpu_meta_SparseFlashMlaMetadata"
                binds = (*node.ports.input_bindings.value_or(()), PortBindingRecord(NodeId(meta_id), PortName("metadata")))
                nodes[idx] = replace(
                    node, logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(sym)),
                    ports=replace(node.ports, input_bindings=Slot.of(binds)),
                    execution=replace(node.execution, lowering=replace(node.execution.lowering, native_kind=Slot.of(sym)), attention=replace(node.execution.attention, indexed_attention_geometry=Slot.of(idx_geom))),
                )
            elif plan.mla_use_nope and qprof.kv_dtype == DTypeCode.INT8:
                sym = SymbolName(cann_symbols.KvQuantSparseFlashAttentionVllm)
                sfa_contract = Slot.of(NativeAttentionContract(
                    abi=SymbolName("KvQuantSparseFlashAttentionVllm"),
                    geometry=AttentionKernelSpec(
                        variant="mla_decode", phase="prefill" if rctx.step.phase == "prefill" else "decode",
                        batch_size=max(1, len(seqs)), query_tokens=tokens, num_q_heads=local_q_heads, num_kv_heads=1,
                        head_dim=kv_lora, v_head_dim=kv_lora, sequences=seqs, causal=not plan.noncausal_attention,
                        return_lse=True, kv_layout="PA_BBND", kv_dtype=DTypeCode.INT8,
                        query_dtype=qprof.act_dtype, output_dtype=qprof.act_dtype, fa_quant_mode="int8_c8",
                        mla=Slot.of(MlaParams(kv_lora, q_lora_rank=plan.q_lora_rank, qk_nope_head_dim=plan.qk_nope_head_dim or 128, qk_rope_head_dim=0, v_head_dim=kv_lora, head_padding_to=local_q_heads)),
                        paged=Slot.of(PagedAttentionParams(page_size=rctx.block_size, selected_tokens=Slot.of(index_topk))),
                    ),
                ))
                nodes[idx] = _hydrate_source_abi(replace(
                    node, logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(sym)),
                    execution=replace(node.execution, lowering=replace(node.execution.lowering, native_kind=Slot.of(sym), kernel=Slot.of(SymbolName("npu_kv_quant_sparse_flash_attention_vllm"))), attention=replace(node.execution.attention, attention_contract=sfa_contract, paired_sfa=Slot.of(idx_geom), indexed_attention_geometry=Slot.of(idx_geom), sequences_include_query=Slot.of(False)), ),
                ))
            elif (not plan.mla_use_nope) and qprof.kv_dtype == DTypeCode.INT8 and plan.mla_do_rope and rope_dim > 0:
                nodes[idx] = replace(
                    node,
                    execution=replace(
                        node.execution,
                        attention=replace(node.execution.attention, indexed_attention_geometry=Slot.of(idx_geom)),
                    ),
                )
            elif arch == "A5" and plan.qk_rope_head_dim > 0 and qprof.kv_dtype in {DTypeCode.FP8_E4M3, DTypeCode.FP8_E5M2}:
                sym = SymbolName(cann_symbols.KvQuantSparseFlashAttentionVllm)
                fp8_sfa_contract = Slot.of(NativeAttentionContract(
                    abi=SymbolName("KvQuantSparseFlashAttentionVllm"),
                    geometry=AttentionKernelSpec(
                        variant="mla_decode" if rctx.step.phase != "prefill" else "paged_mla",
                        phase="prefill" if rctx.step.phase == "prefill" else "decode",
                        batch_size=max(1, len(seqs)), query_tokens=tokens, num_q_heads=local_q_heads, num_kv_heads=1,
                        head_dim=kv_lora + rope_dim, v_head_dim=kv_lora, sequences=seqs,
                        causal=not plan.noncausal_attention, return_lse=True, kv_layout="PA_BBND",
                        kv_dtype=qprof.kv_dtype, query_dtype=qprof.act_dtype, output_dtype=qprof.act_dtype,
                        fa_quant_mode="fp8",
                        mla=Slot.of(MlaParams(kv_lora, q_lora_rank=plan.q_lora_rank, qk_nope_head_dim=plan.qk_nope_head_dim or 128, qk_rope_head_dim=rope_dim, v_head_dim=kv_lora, head_padding_to=local_q_heads)),
                        paged=Slot.of(PagedAttentionParams(page_size=rctx.block_size, selected_tokens=Slot.of(index_topk))),
                    ),
                ))
                nodes[idx] = _hydrate_source_abi(replace(
                    node, logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(sym)),
                    execution=replace(
                        node.execution,
                        lowering=replace(node.execution.lowering, native_kind=Slot.of(sym), kernel=Slot.of(SymbolName("npu_kv_quant_sparse_flash_attention_vllm"))),
                        attention=replace(node.execution.attention, attention_contract=fp8_sfa_contract, indexed_attention_geometry=Slot.of(idx_geom)),
                    ),
                ))
            elif qprof.kv_dtype in {DTypeCode.BF16, DTypeCode.FP16} and arch in {"A3", "A5"}:
                sym = SymbolName(cann_symbols.SparseFlashAttentionVllm)
                kdecl = replace(node.execution.kernels.value if node.execution.kernels.present else KernelExecutionDeclarations(), paired_float_sfa=Slot.of(True))
                nodes[idx] = replace(node, logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(sym)), execution=replace(node.execution, lowering=replace(node.execution.lowering, native_kind=Slot.of(sym)), attention=replace(node.execution.attention, paired_sfa=Slot.of(idx_geom), indexed_attention_geometry=Slot.of(idx_geom)), kernels=Slot.of(kdecl)), )


__all__ = ("build_mla_attention_layer", "is_mqsmla_plan", "resolve_effective_kv_lens", "resolve_mla_prolog_mode", "resolve_mla_quant_profile", )
