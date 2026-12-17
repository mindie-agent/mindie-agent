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

from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import ceil
from typing import Literal

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.catalog.context_parallel import is_v41_replicated_cache_model
from mindie_agent.sim.catalog.implementation_evidence import ASCEND_CALLER_REPOSITORY
from mindie_agent.sim.ir.bindings import BufferName, DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.comm_group_algebra import RankLatticeSpec
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    ContextParallelParams,
    MlaParams,
    MlaPrologParams,
    PagedAttentionParams,
    SharedKvParams,
    visible_sequence_pairs,
)
from mindie_agent.sim.ir.logical_graph import (
    LogicalOpNode,
    PortFourLayerGeometry,
    StateHandleId,
    TensorSpec,
)
from mindie_agent.sim.ir.op_contracts import (
    AttentionTensorView,
    CacheRepresentation,
    OpPortContract,
    OpQuantContract,
    PhysicalCaptureDeclaration,
    SequenceLengthPair,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    AttentionIndexGeometry,
    DeclarationSource,
    NativeCallDeclaration,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_enums import parse_metadata_schedule, parse_numeric_format
from mindie_agent.sim.ir.op_execution_contracts import (
    NativeAttentionContract,
    OpAttentionContract,
    OpLoweringContract,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    KernelExecutionDeclarations,
    MatrixExecutionDeclaration,
)
from mindie_agent.sim.ir.op_semantics import (
    CastConversionSpec,
    RoundingMode,
    SaturationMode,
    VectorSemantics,
    VectorTermBinding,
)
from mindie_agent.sim.ir.tensor_geometry import rotary_sincos_four_layer_geometry
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder, SsaOpSpec
from mindie_agent.sim.schema.common import ModelingError, align_up, dtype_bytes
from mindie_agent.sim.schema.model_types import LayerCacheKind, LayerPlan
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue
from mindie_agent.sim.spec.overrides import is_set

from .attn_mla_indexer import (
    IndexerBuildResult,
    MlaFaQuantMode,
    MlaKvLayout,
    MlaPassEmitter,
    MlaPrologMode,
    MlaQuantProfile,
    attach_control_edges,
    build_mla_prolog_port_geometries,
    build_mlapo_native_call_4d,
    emit_dsa_indexer_subgraph,
    emit_mqsmla_dual_bank_cache,
    emit_shared_cache_imports,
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
    specialize_partial_rotary_node,
    specialize_quant_act_node,
    specialize_quant_gemm_node,
    use_explicit_quant_gemm,
    uses_fused_sparse_projections,
    validate_mla_ngp_contracts,
)
from .common import (
    ExplainAccumulator,
    LayerBuildContext,
    build_capture_declaration,
    make_op_family,
    stage_for_layer,
)
from .modes import (
    AttentionProvider,
    AttentionQuant,
    AttentionVariant,
    CompressorKind,
    ExecutionRole,
    Scope,
    StepKind,
)
from .norm_residual import emit_scalar_norm, make_norm_context
from .quantization import QuantPreset
from .spmd import emit_auxiliary_capture
from .spmd_cp import (
    ContextParallelPlan,
    dcp_query_gather_contract,
    emit_dcp_output_exchange_and_lse_merge,
    plan_context_parallel,
    prepare_pcp_output_weight,
)

_AttnVariant = Literal["mla_prefill", "mla_decode", "paged_mla", "flash_mla", "mqsmla_v41", "dsa_sparse_mla", "sharedkv"]
_MlaCheckpointRole = Literal["fused_qkv_a_proj", "q_proj", "q_a_proj", "kv_a_proj_with_mqa", "q_b_proj", "o_proj"]
_SPLIT_QKV_ROLES: tuple[_MlaCheckpointRole, ...] = ("q_a_proj", "kv_a_proj_with_mqa")
_DSA_KV_STREAM = "dsa_kv_stream"
_SHAREDKV_META_WORDS = 1024
_SHAREDKV_TOPK = 512
_SHAREDKV_SCFA_RATIO = 4
_SHAREDKV_CFA_RATIO = 128
_SHAREDKV_WINDOW = 128
_SHAREDKV_HEADS = 64
_SHAREDKV_WIDTH = 512
_SHAREDKV_META_SOURCE = DeclarationSource(
    name="sharedkv_metadata",
    repository=ASCEND_CALLER_REPOSITORY.reference,
    revision="a28bbccfd85bd09d749ba6ce3a644a9f6b14a022",
    path="csrc/torch_binding.cpp",
    line=Slot.of(1499),
    sha256="5d95d363eaa27c6dde5002cd53965045f26a76bd3123ecfaa425978280d260e0",
)
_SHAREDKV_ATTN_SOURCE = DeclarationSource(
    name="sharedkv_scfa",
    repository=ASCEND_CALLER_REPOSITORY.reference,
    revision="a28bbccfd85bd09d749ba6ce3a644a9f6b14a022",
    path="csrc/torch_binding.cpp",
    line=Slot.of(1437),
    sha256="5d95d363eaa27c6dde5002cd53965045f26a76bd3123ecfaa425978280d260e0",
)


def _sharedkv_layer_key(plan: LayerPlan, tp: int) -> tuple[int, int, int, int, int]:
    """Return the stage metadata equivalence signature for a SharedKV layer."""
    heads = max(1, (plan.num_heads or 0) // max(1, tp))
    head_dim = plan.kv_lora_rank or 512
    ratio = plan.compress_ratio if (plan.owns_long_kv and plan.compress_ratio > 0) else 1
    topk = plan.index_topk if (ratio == _SHAREDKV_SCFA_RATIO and is_sparse_mla_plan(plan)) else 0
    return (heads, head_dim, plan.window, ratio, topk)


def _is_sharedkv_qualified(
    ctx: LayerBuildContext,
    *,
    qprof: MlaQuantProfile,
    eff_attn_kv_dtype: DTypeCode,
    local_q_heads: int,
    kv_lora: int,
    v_dim: int,
    mqsmla: bool,
    tq_mqsmla_active: bool,
    has_indexer: bool,
    index_topk: int,
    cmp_kv_val: TensorValue | None,
    topk_indices: TensorValue | None,
) -> bool:
    """Return True when the layer satisfies native PA_ND SharedKV decode contracts."""
    rctx, plan = ctx.replica_ctx, ctx.plan
    mla_policy = rctx.scenario.stack_policy_bundle.mla
    if not (mla_policy.prefers_mqsmla_weighted_pool_fallback and mla_policy.supports_sfa_dcp_sharded_indexer):
        return False
    if is_v41_replicated_cache_model(rctx.model):
        return False
    if not mqsmla or tq_mqsmla_active or rctx.step.phase != StepKind.DECODE.value:
        return False
    if rctx.scenario.parallel.pcp != 1 or rctx.scenario.parallel.dcp != 1:
        return False
    if qprof.act_dtype != DTypeCode.BF16 or eff_attn_kv_dtype != DTypeCode.BF16:
        return False
    if local_q_heads != _SHAREDKV_HEADS or kv_lora != _SHAREDKV_WIDTH or v_dim != _SHAREDKV_WIDTH:
        return False
    if rctx.block_size != _SHAREDKV_WINDOW or plan.window != _SHAREDKV_WINDOW:
        return False
    if not rctx.views or any(v.q_len != 1 for v in rctx.views) or rctx.active_tokens != len(rctx.views):
        return False
    ratio = plan.compress_ratio if (plan.owns_long_kv and plan.compress_ratio > 0) else 1
    if ratio == 1:
        return not has_indexer
    if cmp_kv_val is None:
        return False
    if ratio == _SHAREDKV_SCFA_RATIO:
        return has_indexer and index_topk == _SHAREDKV_TOPK and topk_indices is not None
    return ratio == _SHAREDKV_CFA_RATIO and not has_indexer


def _emit_sharedkv_metadata(
    em: MlaPassEmitter, ctx: LayerBuildContext, *, ratio: int, full_seqs: tuple[tuple[int, int], ...],
) -> TensorValue:
    """Publish the stage's one SharedKV metadata stream per attention geometry."""
    rctx, plan = ctx.replica_ctx, ctx.plan
    cap_decl, tp, batch = em.capture, rctx.scenario.parallel.tp, len(full_seqs)
    partition = rctx.scenario.parallel.pp_layer_partition
    cur_key = _sharedkv_layer_key(plan, tp)
    has_earlier = any(
        stage_for_layer(idx, partition) == ctx.stage
        and is_mqsmla_plan(rctx.model.layer_plans[idx])
        and _sharedkv_layer_key(rctx.model.layer_plans[idx], tp) == cur_key
        for idx in range(ctx.layer_idx)
        if idx < len(rctx.model.layer_plans)
    )
    meta_name = f"sharedkv_metadata_{ratio}"
    meta_op_id = f"s{ctx.stage}.pre_forward.{meta_name}"
    if not has_earlier:
        meta_prefix = f"s{ctx.stage}.pre_forward"
        meta_builder = LogicalGraphBuilder(
            prefix=meta_prefix, layer_idx=-1, role=rctx.role, stage=ctx.stage,
            requests=rctx.request_ids, replica=rctx.replica, capture_intent=Slot.of(rctx.capture_intent),
        )
        meta_in = (
            TensorGeometry(PortName("cu_seqlens_q"), Slot.of(DTypeCode.INT32), Slot.of((batch + 1,))),
            TensorGeometry(PortName("seqused_kv"), Slot.of(DTypeCode.INT32), Slot.of((batch,))),
        )
        meta_out = (
            TensorGeometry(
                PortName("metadata"), Slot.of(DTypeCode.INT32), Slot.of((_SHAREDKV_META_WORDS,)),
                storage_bytes=Slot.of(_SHAREDKV_META_WORDS * 4),
            ),
        )
        meta_call = NativeCallDeclaration(
            abi_id=Slot.of(cann_symbols.SparseAttnSharedkvMetadata),
            implementation=Slot.of("sharedkv_metadata"),
            batch=Slot.of(batch), query_rows=Slot.of(batch),
            kv_rows=Slot.of(max((kv for _, kv in full_seqs), default=1)),
            source=Slot.of(_SHAREDKV_META_SOURCE),
            inputs=meta_in, outputs=meta_out,
            native_kinds=(cann_symbols.SparseAttnSharedkvMetadata,),
        )
        meta_builder.attention_metadata(
            (), metadata_call=meta_call, heads=_SHAREDKV_HEADS, head_dim=_SHAREDKV_WIDTH,
            sel_topk=_SHAREDKV_TOPK if ratio == _SHAREDKV_SCFA_RATIO else 0,
            sequences=tuple(SequenceLengthPair(q, c) for q, c in full_seqs),
            schedule=Slot.of(parse_metadata_schedule("pre_forward")),
            batch_query_grid=True, name=meta_name, capture=cap_decl,
        )
        meta_sym = SymbolName(cann_symbols.SparseAttnSharedkvMetadata)

        def configure_metadata(raw_meta: SsaOpSpec) -> SsaOpSpec:
            return replace(
                raw_meta,
                logical_outputs=(TensorSpec("metadata", (_SHAREDKV_META_WORDS,), DTypeCode.INT32, _SHAREDKV_META_WORDS * 4),),
                logical_attrs=replace(raw_meta.logical_attrs, native_kind=Slot.of(meta_sym), sequence_count=Slot.of(batch)),
                ports=replace(raw_meta.ports, primary_output=Slot.of(PortName("metadata")), tensor_inputs=meta_in, tensor_outputs=meta_out),
                execution=replace(
                    raw_meta.execution,
                    lowering=replace(
                        raw_meta.execution.lowering,
                        native_kind=Slot.of(meta_sym),
                        kernel=Slot.of(SymbolName("sharedkv_metadata")),
                        implementation=Slot.of("sharedkv_metadata"),
                        native_implementation=Slot.of(meta_call),
                        source=Slot.of(_SHAREDKV_META_SOURCE),
                    ),
                ),
            )

        spec_meta, = meta_builder.emit_logical_nodes(
            stage=ctx.stage, requests=rctx.request_ids, layer_idx=-1, configure=configure_metadata,
        )
        em.append_external(spec_meta)

    return TensorValue(
        producer=meta_op_id, dtype=DTypeCode.INT32,
        layout=TensorLayout.contiguous((_SHAREDKV_META_WORDS,)), output="metadata", layout_kind="ND",
    )


def _sharedkv_spec(full_seqs: tuple[tuple[int, int], ...], ratio: int) -> AttentionKernelSpec:
    """Bind the resident prefix and selected suffix in the SharedKV call."""
    batch = len(full_seqs)
    suffix_tokens = (
        0 if ratio == 1
        else _SHAREDKV_TOPK if ratio == _SHAREDKV_SCFA_RATIO
        else max((kv // ratio for _, kv in full_seqs), default=0)
    )
    shared_params = SharedKvParams(
        prefix_tokens=_SHAREDKV_WINDOW,
        suffix_tokens=suffix_tokens,
        shared_batch_size=batch,
        prefix_reuse_applied=False,
        scratch_policy="resident",
        cmp_ratio=ratio,
    )
    return AttentionKernelSpec(
        variant="sharedkv", phase="decode", batch_size=batch, query_tokens=batch,
        num_q_heads=_SHAREDKV_HEADS, num_kv_heads=1, head_dim=_SHAREDKV_WIDTH, v_head_dim=_SHAREDKV_WIDTH,
        sequences=full_seqs, causal=True, window_size=_SHAREDKV_WINDOW, return_lse=False,
        kv_layout="ND", kv_dtype=DTypeCode.BF16, query_dtype=DTypeCode.BF16, output_dtype=DTypeCode.BF16,
        fa_quant_mode="none", sharedkv=Slot.of(shared_params),
    )


def _emit_sharedkv_attention(
    em: MlaPassEmitter,
    ctx: LayerBuildContext,
    *,
    q_absorbed_3d: TensorValue,
    ori_kv_val: TensorValue,
    cmp_kv_val: TensorValue | None,
    topk_indices: TensorValue | None,
    kv_read_geoms: tuple[PortFourLayerGeometry, ...],
    cache_reps: tuple[CacheRepresentation, ...],
    attn_ctrl_deps: tuple[NodeId, ...],
) -> TensorValue:
    """Emit stage-deduplicated SharedKV metadata (when first) and PA_ND SharedKV attention."""
    builder, cap_decl = em.builder, em.capture
    rctx, plan = ctx.replica_ctx, ctx.plan
    full_seqs = tuple((v.q_len, v.kv_len) for v in rctx.views)
    batch = len(full_seqs)
    ratio = plan.compress_ratio if (plan.owns_long_kv and plan.compress_ratio > 0) else 1
    meta_val = _emit_sharedkv_metadata(em, ctx, ratio=ratio, full_seqs=full_seqs)
    ori_pages = [ceil(kv / _SHAREDKV_WINDOW) for _, kv in full_seqs]
    attn_in_geoms: list[TensorGeometry] = [
        TensorGeometry(
            PortName("q"), Slot.of(DTypeCode.BF16), Slot.of((batch, _SHAREDKV_HEADS, _SHAREDKV_WIDTH)),
            producer=Slot.of(NodeId(q_absorbed_3d.producer)),
        ),
        TensorGeometry(
            PortName("ori_kv"), Slot.of(DTypeCode.BF16), Slot.of((sum(ori_pages), _SHAREDKV_WINDOW, 1, _SHAREDKV_WIDTH)),
            producer=Slot.of(NodeId(ori_kv_val.producer)),
        ),
    ]
    block_tables: list[TensorGeometry] = [
        TensorGeometry(PortName("ori_block_table"), Slot.of(DTypeCode.INT32), Slot.of((batch, max(ori_pages)))),
    ]
    ssa_extra_inputs: list[tuple[PortName, TensorValue]] = [
        (PortName("ori_kv"), ori_kv_val),
    ]
    if ratio > 1 and cmp_kv_val is not None:
        cmp_pages = [ceil((kv // ratio) / _SHAREDKV_WINDOW) for _, kv in full_seqs]
        attn_in_geoms.append(
            TensorGeometry(
                PortName("cmp_kv"), Slot.of(DTypeCode.BF16), Slot.of((sum(cmp_pages), _SHAREDKV_WINDOW, 1, _SHAREDKV_WIDTH)),
                producer=Slot.of(NodeId(cmp_kv_val.producer)),
            ),
        )
        block_tables.append(
            TensorGeometry(PortName("cmp_block_table"), Slot.of(DTypeCode.INT32), Slot.of((batch, max(cmp_pages)))),
        )
        ssa_extra_inputs.append((PortName("cmp_kv"), cmp_kv_val))
    if ratio == _SHAREDKV_SCFA_RATIO and topk_indices is not None:
        attn_in_geoms.append(
            TensorGeometry(
                PortName("cmp_sparse_indices"), Slot.of(DTypeCode.INT32), Slot.of((batch, 1, _SHAREDKV_TOPK)),
                producer=Slot.of(NodeId(topk_indices.producer)),
            )
        )
        ssa_extra_inputs.append((PortName("cmp_sparse_indices"), topk_indices))
    attn_in_geoms.extend((
        *block_tables,
        TensorGeometry(PortName("cu_seqlens_q"), Slot.of(DTypeCode.INT32), Slot.of((batch + 1,))),
        TensorGeometry(PortName("seqused_kv"), Slot.of(DTypeCode.INT32), Slot.of((batch,))),
        TensorGeometry(PortName("sinks"), Slot.of(DTypeCode.FP32), Slot.of((_SHAREDKV_HEADS,))),
        TensorGeometry(
            PortName("metadata"), Slot.of(DTypeCode.INT32), Slot.of((_SHAREDKV_META_WORDS,)),
            producer=Slot.of(NodeId(meta_val.producer)), producer_port=Slot.of(PortName("metadata")),
        ),
    ))
    ssa_extra_inputs.append((PortName("metadata"), meta_val))

    attn_out_geoms = (
        TensorGeometry(PortName("out"), Slot.of(DTypeCode.BF16), Slot.of((batch, _SHAREDKV_HEADS, _SHAREDKV_WIDTH))),
        TensorGeometry(PortName("softmax_lse"), Slot.of(DTypeCode.FP32), Slot.of((0,)), storage_bytes=Slot.of(0)),
    )
    attn_spec = _sharedkv_spec(full_seqs, ratio)
    attn_call = NativeCallDeclaration(
        abi_id=Slot.of(cann_symbols.SparseAttnSharedkv),
        implementation=Slot.of("sharedkv_scfa"),
        batch=Slot.of(batch), query_rows=Slot.of(batch),
        kv_rows=Slot.of(max((kv for _, kv in full_seqs), default=1)),
        source=Slot.of(_SHAREDKV_ATTN_SOURCE),
        inputs=tuple(attn_in_geoms), outputs=attn_out_geoms,
        native_kinds=(cann_symbols.SparseAttnSharedkv,),
    )
    attn_out_raw, _ = builder.attention(
        q_absorbed_3d, kind="mla", v_head_dim=_SHAREDKV_WIDTH, output_dtype=Slot.of(DTypeCode.BF16),
        return_lse=True, kv_layout="ND", attention_spec=Slot.of(attn_spec),
        extra_inputs=tuple(ssa_extra_inputs), port_geometries=kv_read_geoms,
        control_deps=attn_ctrl_deps, name="attn", accepts_strided=True, capture=cap_decl,
    )
    sharedkv_sym = SymbolName(cann_symbols.SparseAttnSharedkv)

    def _spec_sharedkv_attn(node: SsaOpSpec) -> SsaOpSpec:
        specialized = replace(
            node,
            logical_outputs=(
                TensorSpec("out", (batch, _SHAREDKV_HEADS, _SHAREDKV_WIDTH), DTypeCode.BF16, batch * _SHAREDKV_HEADS * _SHAREDKV_WIDTH * 2),
                TensorSpec("softmax_lse", (0,), DTypeCode.FP32, 0),
            ),
            logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(sharedkv_sym), kv_dtype=Slot.of(DTypeCode.BF16)),
            ports=replace(
                node.ports,
                primary_output=Slot.of(PortName("out")),
                tensor_inputs=tuple(attn_in_geoms),
                tensor_outputs=attn_out_geoms,
            ),
            capture=cap_decl if cap_decl.present else node.capture,
            execution=replace(
                node.execution,
                lowering=replace(
                    node.execution.lowering,
                    native_kind=Slot.of(sharedkv_sym),
                    kernel=Slot.of(SymbolName("sharedkv_scfa")),
                    implementation=Slot.of("sharedkv_scfa"),
                    native_implementation=Slot.of(attn_call),
                    source=Slot.of(_SHAREDKV_ATTN_SOURCE),
                ),
                attention=replace(
                    node.execution.attention,
                    sequences=tuple(SequenceLengthPair(q, c) for q, c in full_seqs),
                    kv_lens=tuple(c for _, c in full_seqs),
                    kv_heads=Slot.of(1),
                    page_size=Slot.of(_SHAREDKV_WINDOW),
                    kv_lora_rank=Slot.of(_SHAREDKV_WIDTH),
                    rotary_dim=Slot.of(0),
                    cache_representations=cache_reps if cache_reps else node.execution.attention.cache_representations,
                    compress_ratio=Slot.of(ratio) if ratio > 1 else node.execution.attention.compress_ratio,
                    sel_topk=Slot.of(_SHAREDKV_TOPK) if ratio == _SHAREDKV_SCFA_RATIO else node.execution.attention.sel_topk,
                    attention_contract=Slot.of(NativeAttentionContract(abi=sharedkv_sym, geometry=attn_spec)),
                ),
            ),
        )
        return specialized

    em.flush(customize=_spec_sharedkv_attn)
    return replace(attn_out_raw, output="out")


def _use_static_activation(
    ctx: LayerBuildContext, profile: MlaQuantProfile, roles: tuple[_MlaCheckpointRole, ...],
) -> bool:
    """A shared input can use checkpoint scales only when all projections declare them."""
    replica, plan = ctx.replica_ctx, ctx.plan
    if not replica.scenario.stack_policy_bundle.sp_norm.supports_static_act_quant_a3_pass:
        return False
    if profile.is_static_w8a8:
        return True
    if not roles or replica.role == ExecutionRole.DRAFT.value or plan.scope == Scope.DRAFT.value:
        return False
    layer = plan.native_layer_id if plan.native_layer_id >= 0 else plan.index
    ports = replica.static_quant_ports
    return all(
        any((scope, f"{prefix}.{role}") in ports for scope in (layer, -1) for prefix in ("self_attn", "mla"))
        for role in roles
    )


def _quantize_act(
    em: MlaPassEmitter,
    tensor: TensorValue,
    qprof: MlaQuantProfile,
    stem: str,
    *,
    checkpoint_roles: tuple[_MlaCheckpointRole, ...] = (),
    exact_name: str | None = None,
) -> TensorValue:
    builder = em.builder
    if qprof.is_dynamic_w8a8 or qprof.is_static_w8a8:
        q_name = exact_name or f"{stem}_act_quant"
        if _use_static_activation(em.ctx, qprof, checkpoint_roles):
            payload = TensorGeometry(PortName("payload"), Slot.of(DTypeCode.INT8), Slot.of(tensor.layout.shape))
            (out,) = builder.native_vector(
                ((PortName("x"), tensor),), family=OpFamilyId("quantize"),
                native_call=Slot.of(NativeCallDeclaration(native_kinds=("AscendQuantV2",), outputs=(payload,))),
                name=q_name, capture=em.capture,
            )
            quant = OpQuantContract(
                input_format=Slot.of(parse_numeric_format(tensor.dtype.value)), output_format=Slot.of(DTypeCode.INT8),
                activation_quant_mode=Slot.of("static_per_tensor"),
            )
            em.flush(customize=lambda node: replace(
                specialize_quant_act_node(node), source_boundary="kernel", quant_role="quantize", quant=quant,
                ports=replace(node.ports, primary_output=Slot.of(payload.port)),
            ))
            return replace(out, quant="static_per_tensor")
        out = builder.dynamic_quant(tensor, dtype=DTypeCode.INT8, scale_dtype=DTypeCode.FP32, name=q_name).payload
    elif qprof.is_mxfp8 or qprof.uses_mxfp4_weights:
        q_name = exact_name or f"{stem}_mx_quant"
        out = builder.dynamic_mx_quant(tensor, dtype=qprof.mx_activation_dtype, scale_dtype=DTypeCode.FP8_E8M0, name=q_name).payload
    else:
        return tensor
    em.flush(customize=specialize_quant_act_node)
    return out


def _linear(
    em: MlaPassEmitter,
    tensor: TensorValue,
    *,
    out_dim: int,
    in_dim: int,
    qprof: MlaQuantProfile,
    name: str,
    weight: Slot[TensorValue] = EMPTY_SLOT,
    linear_role: Slot[OpFamilyId] = EMPTY_SLOT,
    stream: str = "",
    control_deps: Sequence[str] = (),
    specialize_extra: tuple[tuple[int, int, int, int, DTypeCode, bool] | None, ...] = (),
) -> TensorValue:
    del specialize_extra
    builder, cap_decl = em.builder, em.capture
    explicit_q = use_explicit_quant_gemm(qprof)
    out = builder.matmul(
        tensor,
        # W4A4's post-load transpose is a view of packed ND [N,K/2].
        # The logical extent remains [N,K] with one B transpose.
        weight_shape=(out_dim, in_dim),
        weight=weight,
        transpose_b=True,
        weight_dtype=Slot.of(qprof.weight_dtype) if explicit_q else EMPTY_SLOT,
        compute_dtype=Slot.of(tensor.dtype) if explicit_q else EMPTY_SLOT,
        output_dtype=Slot.of(qprof.act_dtype) if explicit_q else EMPTY_SLOT,
        name=name,
        stream=stream,
        control_deps=tuple(NodeId(c) for c in control_deps),
        capture=cap_decl,
    )
    target_id = f"{em.ctx.prefix}.{name}"

    def _finish_gemm(node: SsaOpSpec) -> SsaOpSpec:
        if node.op_id != target_id:
            return node
        updated = specialize_quant_gemm_node(node, qprof, activation=tensor, linear_role=linear_role)
        if control_deps:
            updated = attach_control_edges(updated, control_deps)
        if cap_decl.present:
            updated = replace(updated, capture=cap_decl)
        return updated

    em.flush(customize=_finish_gemm)
    return out


def _specialize_transpose_bmm(
    node: SsaOpSpec,
    *,
    tokens: int,
    heads: int,
    in_dim: int,
    out_dim: int,
    act_dtype: DTypeCode,
    linear_role: Slot[OpFamilyId],
    capture: Slot[PhysicalCaptureDeclaration],
) -> SsaOpSpec:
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
    return replace(
        node,
        logical_attrs=replace(node.logical_attrs, linear_role=linear_role),
        ports=replace(node.ports, tensor_inputs=(in_g, w_g), tensor_outputs=(out_g,), native_tensor_views=(in_g, w_g, out_g)),
        execution=replace(
            node.execution,
            matrix=Slot.of(mat_decl),
            lowering=replace(
                node.execution.lowering,
                linear_role=linear_role,
                matrix_groups=Slot.of(heads),
                native_implementation=Slot.of(tbmm_nc),
            ),
        ),
        capture=capture if capture.present else node.capture,
    )


def _specialize_factorized_wo_a(
    node: SsaOpSpec,
    *,
    tokens: int,
    eff_groups: int,
    group_width: int,
    lora_rank: int,
    act_dtype: DTypeCode,
    mx: bool,
) -> SsaOpSpec:
    in_dt = DTypeCode.FP8_E4M3 if mx else act_dtype
    kind_s = "TransposeQuantBatchMatMul" if mx else "TransposeBatchMatMul"
    in_g = TensorGeometry(PortName("input"), Slot.of(in_dt), Slot.of((tokens, eff_groups, group_width)))
    w_g = TensorGeometry(PortName("weight"), Slot.of(in_dt), Slot.of((eff_groups, group_width, lora_rank)))
    out_g = TensorGeometry(PortName("output"), Slot.of(act_dtype), Slot.of((tokens, eff_groups, lora_rank)))
    nc = NativeCallDeclaration(implementation=Slot.of(kind_s), inputs=(in_g, w_g), outputs=(out_g,), native_kinds=(kind_s,))
    mat_decl = MatrixExecutionDeclaration(
        matrix_shape=Slot.of((eff_groups, tokens, lora_rank, group_width)),
        matrix_input_capacity_shape=Slot.of((tokens, eff_groups, group_width)),
        matrix_output_capacity_shape=Slot.of((tokens, eff_groups, lora_rank)),
        matrix_capacity_rows=Slot.of(align_up(tokens, 16)),
    )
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
    return replace(
        node,
        logical_outputs=new_l_outs,
        quant=q_c,
        ports=replace(node.ports, tensor_inputs=(in_g, w_g), tensor_outputs=(out_g,), native_tensor_views=(in_g, w_g, out_g)),
        execution=replace(
            node.execution,
            matrix=Slot.of(mat_decl),
            lowering=replace(node.execution.lowering, matrix_groups=Slot.of(eff_groups), native_implementation=Slot.of(nc)),
        ),
    )


def _specialize_flash_attention_gate(node: SsaOpSpec, *, tokens: int, width: int, act_dtype: DTypeCode) -> SsaOpSpec:
    gate_sym = SymbolName("_flash_attention_gate_kernel")
    shape = (tokens, width)
    nb = tokens * width * int(dtype_bytes(act_dtype.value))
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
    new_sem = (
        Slot.of(VectorSemantics(((PortName("projected"), proj_port), (PortName("gate"), gate_port)), sem.terms, ((PortName("gated_out"), out_port),), independent_rows=0))
        if sem is not None else node.semantics
    )
    return replace(
        node,
        ports=replace(node.ports, tensor_inputs=t_in, tensor_outputs=t_out),
        semantics=new_sem,
        logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(gate_sym)),
        execution=replace(node.execution, lowering=replace(node.execution.lowering, native_kind=Slot.of(gate_sym), native_implementation=Slot.of(decl))),
    )


def _prolog_token_inputs(
    em: MlaPassEmitter, normed: TensorValue, qprof: MlaQuantProfile,
) -> tuple[tuple[PortName, TensorValue], ...]:
    """Match the caller's token_x and dequant_scale_x for V3/V4, including static W8 weights."""
    builder = em.builder
    if qprof.is_mxfp8:
        pair = builder.dynamic_mx_quant(normed, name="mla_prolog.token_quant")
    elif qprof.is_dynamic_w8a8 or qprof.is_static_w8a8:
        pair = builder.dynamic_quant(normed, name="mla_prolog.token_quant")
    else:
        return ((PortName("token_x"), normed),)
    em.flush(customize=lambda node: replace(specialize_quant_act_node(node), capture=em.capture))
    rows, hidden = normed.layout.shape
    scale = builder.reshape(pair.scale, (rows, ceil(hidden / 32) if qprof.is_mxfp8 else 1))
    return ((PortName("token_x"), pair.payload), (PortName("dequant_scale_x"), scale))


def _build_prolog_v3_v4_outputs_call(
    *,
    symbol: str,
    tokens: int,
    local_q_heads: int,
    q_lora: int,
    kv_lora: int,
    rope_dim: int,
    query_norm_dtype: DTypeCode,
    emit_query_norm: bool,
) -> NativeCallDeclaration:
    """Publish only the query buffers that leave the fused operator."""
    bf16 = DTypeCode.BF16
    outputs = (
        TensorGeometry(PortName("query_out"), Slot.of(bf16), Slot.of((tokens, local_q_heads, kv_lora))),
        TensorGeometry(PortName("query_rope_out"), Slot.of(bf16), Slot.of((tokens, local_q_heads, rope_dim))),
    )
    if not emit_query_norm:
        return NativeCallDeclaration(outputs=outputs, native_kinds=(symbol,))
    norm = TensorGeometry(PortName("query_norm_out"), Slot.of(query_norm_dtype), Slot.of((tokens, q_lora)))
    if query_norm_dtype == bf16:
        return NativeCallDeclaration(outputs=(*outputs, norm), native_kinds=(symbol,))
    if query_norm_dtype == DTypeCode.INT8:
        dq_dt, cols = DTypeCode.FP32, 1
    elif query_norm_dtype == DTypeCode.FP8_E4M3:
        dq_dt, cols = DTypeCode.FP8_E8M0, ceil(q_lora / 32)
    else:
        raise ModelingError(f"mla_prolog_query_norm_dtype:{query_norm_dtype.value}")
    # The ABI projects the SSA scale to dequant_scale_q_norm_out.
    scale = TensorGeometry(PortName("activation_scales"), Slot.of(dq_dt), Slot.of((tokens, cols)))
    return NativeCallDeclaration(outputs=(*outputs, norm, scale), native_kinds=(symbol,))


def _emit_fused_prolog_branch(
    em: MlaPassEmitter,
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
    split_int8_kv_view: bool,
) -> tuple[TensorValue, TensorValue, TensorValue, TensorValue | None]:
    """Emit fused ``MlaPreprocess`` (A3 MLAPO) or ``MlaPrologV3``/``V4`` with 4D ABI ports."""
    builder, cap_decl = em.builder, em.capture
    rctx, plan = ctx.replica_ctx, ctx.plan
    tokens, hidden = rctx.active_tokens, rctx.model.hidden_size
    kv_latent_width = kv_lora + rope_dim
    prolog_sym = prolog_native_symbol(prolog_mode)

    kv_state_id = StateHandleId(f"{ctx.prefix}.kv_latent")
    builder.declare_state(kv_state_id, "kv_latent", initial_version=0, native_layer_id=Slot.of(ctx.layer_idx))
    kv_alias = builder.advance_state_alias(kv_state_id, alias_kind="paged_slot_scatter", backing_pool_id=Slot.of(BufferName(f"{ctx.prefix}.mla_kv_pool")))

    q_normed: TensorValue | None
    if prolog_mode == MlaPrologMode.MLAPO:
        full_call = build_mlapo_native_call_4d(
            tokens=tokens, hidden=hidden, local_q_heads=local_q_heads, q_lora=q_lora, kv_lora=kv_lora,
            nope_dim=nope_dim, rope_dim=rope_dim, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size,
        )
        prolog_outs = builder.native_vector(
            inputs=((PortName("input"), normed),), family=OpFamilyId("mla_prolog"),
            native_call=Slot.of(full_call), name="mla_prolog.native", capture=cap_decl,
        )
        prolog_query_dt = normed.dtype
        q_absorbed_3d, kv_stored, q_rope_out, _kr_out, q_normed = prolog_outs
        lowering_native_call: NativeCallDeclaration | None = full_call
    else:
        a3_int8_kv = qprof.kv_dtype == DTypeCode.INT8 and split_int8_kv_view
        token_inputs = _prolog_token_inputs(em, normed, qprof)
        prolog_query_dt = token_inputs[0][1].dtype
        out_call = _build_prolog_v3_v4_outputs_call(
            symbol=prolog_sym, tokens=tokens, local_q_heads=local_q_heads,
            q_lora=q_lora, kv_lora=kv_lora, rope_dim=rope_dim, query_norm_dtype=prolog_query_dt,
            emit_query_norm=has_indexer,
        )
        prolog_outs = builder.native_vector(
            inputs=token_inputs, family=OpFamilyId("mla_prolog"),
            native_call=Slot.of(out_call), name="mla_prolog.native", capture=cap_decl,
        )
        q_absorbed_3d, q_rope_out = prolog_outs[:2]
        q_normed = prolog_outs[2] if has_indexer else None
        kv_stored = q_absorbed_3d if a3_int8_kv else q_rope_out
        lowering_native_call = None

    if not isinstance(qprof.weight_quant_mode, int):
        raise ModelingError(f"mla_prolog_unsupported_weight:{qprof.weight_dtype.value}")
    prolog_params = MlaPrologParams(
        hidden_size=hidden, q_lora_rank=q_lora, kv_lora_rank=kv_lora,
        qk_nope_head_dim=nope_dim, qk_rope_head_dim=rope_dim,
        weight_quant_mode=qprof.weight_quant_mode, kv_cache_quant_mode=qprof.kv_cache_quant_mode,
        query_quant_mode=prolog_query_quant_mode(qprof), cache_mode=prolog_cache_mode(prolog_mode, qprof),
        do_rope=bool(plan.mla_do_rope), batch_seq_fused=False,
        emit_query_norm_out=has_indexer or prolog_mode == MlaPrologMode.MLAPO,
    )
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
    sym_name = SymbolName(prolog_sym)
    p = prolog_spec.prolog.value
    new_attn = OpAttentionContract(
        attention_contract=Slot.of(NativeAttentionContract(abi=sym_name, geometry=prolog_spec)),
        kv_layout=Slot.of("PA_BBND"), query_rows=Slot.of(prolog_spec.query_tokens),
        heads=Slot.of(prolog_spec.num_q_heads), head_dim=Slot.of(prolog_spec.head_dim),
        v_head_dim=Slot.of(prolog_spec.v_head_dim), kv_lora_rank=Slot.of(p.kv_lora_rank),
        rotary_dim=Slot.of(p.qk_rope_head_dim), cache_kind=Slot.of("mla"), direct_cache_write=Slot.of(True),
    )
    new_low = OpLoweringContract(
        native_kind=Slot.of(sym_name), native_kinds=(sym_name,),
        native_call=Slot.of(lowering_native_call) if lowering_native_call is not None else EMPTY_SLOT,
    )
    new_quant = OpQuantContract(
        # The prolog's vector stages (norm and RoPE) consume dequantized
        # activations. The SSA token_x and Cube projection use the wire dtype.
        input_dtype=Slot.of(qprof.act_dtype), source_dtype=Slot.of(prolog_query_dt), weight_dtype=Slot.of(qprof.weight_dtype),
        compute_dtype=Slot.of(prolog_spec.query_dtype), query_dtype=Slot.of(prolog_spec.query_dtype),
        kv_cache_dtype=Slot.of(prolog_spec.kv_dtype), output_dtype=Slot.of(prolog_spec.output_dtype),
        norm_parameter_dtype=Slot.of(DTypeCode.BF16),
    )
    em.flush(customize=lambda node: replace(
        node, quant_role="attention", quant=new_quant,
        logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(sym_name), qk_rope_head_dim=Slot.of(p.qk_rope_head_dim)),
        execution=replace(node.execution, attention=new_attn, lowering=new_low),
        port_geometries=prolog_geoms, state_aliases=(kv_alias,),
        capture=cap_decl if cap_decl.present else node.capture,
    ))
    return q_absorbed_3d, q_rope_out, kv_stored, q_normed


def _emit_projection_rope(
    em: MlaPassEmitter, ctx: LayerBuildContext, *, q_proj_out: TensorValue, kv_c: TensorValue,
    k_pe_raw: TensorValue | None, qprof: MlaQuantProfile, kv_lora: int, kv_stream: str,
    local_q_heads: int, nope_dim: int, rope_dim: int, mqsmla: bool,
) -> tuple[TensorValue, TensorValue, TensorValue | None, TensorValue | None]:
    """Apply either partial rotary or the split query and key rotary paths."""
    builder, cap_decl = em.builder, em.capture
    rctx, plan = ctx.replica_ctx, ctx.plan
    is_a3 = rctx.scenario.stack_policy_bundle.mla.int8_kv_requires_kv_view_split
    tokens = rctx.active_tokens
    q_pe_rot: TensorValue | None = None
    k_pe_rot: TensorValue | None = None
    if mqsmla and plan.mla_do_rope and rope_dim > 0:
        kv_c = builder.native_vector(
            ((PortName("qk"), kv_c),), family=OpFamilyId("rotary"),
            output_dtype=Slot.of(kv_c.dtype), output_layout=Slot.of(TensorLayout.contiguous((tokens, kv_lora))),
            name="kv_rotary", stream=kv_stream, capture=cap_decl,
        )[0]
        em.flush(customize=lambda node: specialize_partial_rotary_node(node, tokens=tokens, heads=1, head_dim=kv_lora, rope_dim=rope_dim, act_dtype=qprof.act_dtype))
        q_proj_out = builder.native_vector(
            ((PortName("qk"), q_proj_out),), family=OpFamilyId("rotary"),
            output_dtype=Slot.of(q_proj_out.dtype), output_layout=Slot.of(TensorLayout.contiguous((tokens, local_q_heads * kv_lora))),
            name="q_rotary", capture=cap_decl,
        )[0]
        em.flush(customize=lambda node: specialize_partial_rotary_node(node, tokens=tokens, heads=local_q_heads, head_dim=kv_lora, rope_dim=rope_dim, act_dtype=qprof.act_dtype))
    elif plan.mla_do_rope and rope_dim > 0 and k_pe_raw is not None:
        q_pe_flat = builder.narrow(q_proj_out, axis=1, start=local_q_heads * nope_dim, length=local_q_heads * rope_dim)
        if is_a3 and qprof.kv_dtype == DTypeCode.INT8:
            k_pe_4d = builder.materialize_view(builder.reshape(k_pe_raw, (tokens, 1, 1, rope_dim)), name="rotary_pe")
            q_pe_4d = builder.materialize_view(builder.reshape(q_pe_flat, (tokens, local_q_heads, 1, rope_dim)), name="q_rotary_pe")

            def _spec_4d_pe_view(node: SsaOpSpec) -> SsaOpSpec:
                if node.op_id not in {f"{ctx.prefix}.rotary_pe", f"{ctx.prefix}.q_rotary_pe"}:
                    return node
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
                return replace(
                    node,
                    ports=OpPortContract(tensor_outputs=(v_g,), alias_of=Slot.of(NodeId(dep_id)) if dep_id else EMPTY_SLOT, materialized=Slot.of(False), materialization=Slot.of("view")),
                )

            em.flush(customize=_spec_4d_pe_view)
            k_pe_rot = builder.native_vector(
                ((PortName("input"), k_pe_4d),), family=OpFamilyId("elementwise"),
                output_dtype=Slot.of(k_pe_4d.dtype), output_layout=Slot.of(TensorLayout.contiguous((tokens, 1, 1, rope_dim))),
                name="rope", capture=cap_decl,
            )[0]
            q_pe_rot = builder.native_vector(
                ((PortName("input"), q_pe_4d),), family=OpFamilyId("elementwise"),
                output_dtype=Slot.of(q_pe_4d.dtype), output_layout=Slot.of(TensorLayout.contiguous((tokens, local_q_heads, 1, rope_dim))),
                name="q_rotary", capture=cap_decl,
            )[0]

            def _spec_c8_rope(node: SsaOpSpec) -> SsaOpSpec:
                if node.op_id not in {f"{ctx.prefix}.rope", f"{ctx.prefix}.q_rotary"}:
                    return node
                rope_heads = local_q_heads if node.op_id == f"{ctx.prefix}.q_rotary" else 1
                shape_4d = (tokens, rope_heads, 1, rope_dim)
                x_g = TensorGeometry(PortName("input"), Slot.of(qprof.act_dtype), Slot.of(shape_4d))
                cs_g = TensorGeometry(PortName("cos"), Slot.of(qprof.act_dtype), Slot.of((tokens, 1, 1, rope_dim)))
                sn_g = TensorGeometry(PortName("sin"), Slot.of(qprof.act_dtype), Slot.of((tokens, 1, 1, rope_dim)))
                return replace(
                    node, semantic_kind="elementwise",
                    logical_attrs=replace(node.logical_attrs, native_kind=EMPTY_SLOT),
                    ports=replace(node.ports, tensor_inputs=(x_g, cs_g, sn_g), native_tensor_view=Slot.of(x_g)),
                    quant=replace(node.quant, kv_cache_dtype=Slot.of(DTypeCode.INT8)),
                    execution=replace(
                        node.execution,
                        attention=replace(node.execution.attention, rotary_dim=Slot.of(rope_dim), prefill_rotary_shape=Slot.of((tokens, rope_heads, rope_dim))),
                        lowering=replace(node.execution.lowering, native_kind=EMPTY_SLOT, semantic_family=Slot.of(OpFamilyId("elementwise"))),
                    ),
                )

            em.flush(customize=_spec_c8_rope)
        else:
            q_pe_3d = builder.reshape(q_pe_flat, (tokens, local_q_heads, rope_dim))
            k_pe_3d = builder.reshape(k_pe_raw, (tokens, 1, rope_dim))
            sincos_4d = rotary_sincos_four_layer_geometry(
                tokens=tokens, rope_dim=rope_dim, dtype=rctx.act_dtype,
                max_positions=Slot.of(rctx.scenario.capacity.max_model_len),
                pool_id=Slot.of(BufferName(f"{ctx.prefix}.rope_sincos_pool")),
            )
            q_pe_rot, k_pe_rot = builder.rotary(
                q_pe_3d, k_pe_3d, mode="apply_qk", rope_dim=rope_dim,
                port_geometries=(PortFourLayerGeometry(PortName("cos"), "input", sincos_4d), PortFourLayerGeometry(PortName("sin"), "input", sincos_4d)),
                name="rope",
            )
            em.flush()
    return q_proj_out, kv_c, q_pe_rot, k_pe_rot


def _emit_decomposed_projections(
    em: MlaPassEmitter,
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
    kv_stream: str,
) -> tuple[TensorValue, TensorValue | None, TensorValue, TensorValue | None, TensorValue | None, TensorValue | None]:
    """Project latent and rotary Q/KV inputs and normalize each active branch."""
    builder = em.builder
    rctx, plan = ctx.replica_ctx, ctx.plan
    policy_bundle = rctx.scenario.stack_policy_bundle
    is_a3 = policy_bundle.mla.int8_kv_requires_kv_view_split
    tokens, hidden = rctx.active_tokens, rctx.model.hidden_size
    qk_dim = nope_dim + rope_dim
    kv_proj_width = kv_lora if mqsmla else (kv_lora + rope_dim)
    q_normed: TensorValue | None = None
    k_pe_raw: TensorValue | None = None
    kv_a_for_store: TensorValue | None = None

    q_a_qp = resolve_mla_linear_quant_profile(rctx, plan, qprof, "mla.q_a")
    q_b_qp = resolve_mla_linear_quant_profile(rctx, plan, qprof, "mla.q_b")
    q_qp = resolve_mla_linear_quant_profile(rctx, plan, qprof, "mla.q_proj")
    kv_a_qp = resolve_mla_linear_quant_profile(rctx, plan, qprof, "mla.kv_a")

    def _spec_fused_norm_ports(node: SsaOpSpec) -> SsaOpSpec:
        updated = replace(node, stream=kv_stream) if kv_stream else node
        if not updated.ports.affine_realizations:
            return updated
        reals = tuple(replace(r, port_name="output", operand_port="") for r in updated.ports.affine_realizations)
        t_ins = tuple(replace(t, port=PortName("output") if t.port.value == "x" else t.port) for t in updated.ports.tensor_inputs)
        return replace(updated, ports=replace(updated.ports, tensor_inputs=t_ins, affine_realizations=reals))

    # A packed GEMM uses the single scale of the resolved packed module.
    if fused_sparse_proj and q_lora > 0 and q_a_qp == kv_a_qp:
        a3_w4a8 = is_a3 and q_a_qp.quant_method == QuantPreset.W4A8
        qkv_qprof = (
            replace(q_a_qp, weight_dtype=q_a_qp.act_dtype, is_static_w8a8=False, is_dynamic_w8a8=False, is_mxfp8=False, is_fp8_block=False)
            if a3_w4a8 else q_a_qp
        )
        qkv_in = normed if a3_w4a8 else _quantize_act(em, normed, qkv_qprof, "qkv", checkpoint_roles=("fused_qkv_a_proj",))
        qkv_a = _linear(em, qkv_in, out_dim=q_lora + kv_proj_width, in_dim=hidden, qprof=qkv_qprof, name="qkv_a_proj", linear_role=Slot.of(OpFamilyId("mla.q_a")))
        q_a_raw = builder.narrow(qkv_a, axis=1, start=0, length=q_lora)
        q_a_view = builder.materialize_view(q_a_raw, name="q_a")
        q_normed = builder.norm(q_a_view, kind="rmsnorm", eps=Slot.of(rctx.model.norm_eps), has_weight=True, name="q_norm").normed
        em.flush()
        q_b_in = _quantize_act(
            em, q_normed, q_b_qp, "q_b", checkpoint_roles=("q_b_proj",),
            exact_name="q_b.quantize" if q_b_qp.is_mxfp8 else None,
        )
        q_proj_out = _linear(em, q_b_in, out_dim=local_q_heads * qk_dim, in_dim=q_lora, qprof=q_b_qp, name="q_b", linear_role=Slot.of(OpFamilyId("mla.q_b")))
        if q_b_qp.is_mxfp8:
            q_normed = q_b_in
        if not plan.mla_do_rope and rope_dim > 0 and qprof.kv_dtype in {DTypeCode.BF16, DTypeCode.FP16}:
            kv_a_raw = builder.narrow(qkv_a, axis=1, start=q_lora, length=kv_lora + rope_dim)
            kv_a_for_store = builder.materialize_view(kv_a_raw, name="kv_a")
        kv_c_raw = builder.narrow(qkv_a, axis=1, start=q_lora, length=kv_lora)
        k_pe_raw = builder.narrow(qkv_a, axis=1, start=q_lora + kv_lora, length=rope_dim)
        em.flush()
        kv_c = builder.norm(kv_c_raw, kind="rmsnorm", eps=Slot.of(rctx.model.norm_eps), has_weight=True, name="kv_norm").normed
        em.flush(customize=_spec_fused_norm_ports)
    elif q_lora > 0 and plan.packed_input_projection and (not mqsmla) and q_a_qp == kv_a_qp:
        qkv_in = _quantize_act(em, normed, q_a_qp, "qkv", checkpoint_roles=("fused_qkv_a_proj",))
        qkv_a = _linear(em, qkv_in, out_dim=q_lora + kv_proj_width, in_dim=hidden, qprof=q_a_qp, name="qkv_a", linear_role=Slot.of(OpFamilyId("mla.qkv_a")))
        q_a_raw = builder.narrow(qkv_a, axis=1, start=0, length=q_lora)
        q_a_slice = builder.materialize_view(q_a_raw, name="q_a_slice")
        q_normed = builder.norm(q_a_slice, kind="rmsnorm", eps=Slot.of(rctx.model.norm_eps), has_weight=True, name="q_norm").normed
        em.flush()
        q_b_in = _quantize_act(em, q_normed, q_b_qp, "q_b", checkpoint_roles=("q_b_proj",))
        q_proj_out = _linear(em, q_b_in, out_dim=local_q_heads * qk_dim, in_dim=q_lora, qprof=q_b_qp, name="q_b", linear_role=Slot.of(OpFamilyId("mla.q_b")))
        if not plan.mla_do_rope and rope_dim > 0 and qprof.kv_dtype in {DTypeCode.BF16, DTypeCode.FP16}:
            kv_a_raw = builder.narrow(qkv_a, axis=1, start=q_lora, length=kv_lora + rope_dim)
            kv_a_for_store = builder.materialize_view(kv_a_raw, name="kv_a")
        kv_c_raw = builder.narrow(qkv_a, axis=1, start=q_lora, length=kv_lora)
        k_pe_raw = builder.narrow(qkv_a, axis=1, start=q_lora + kv_lora, length=rope_dim) if rope_dim > 0 else None
        em.flush()
        kv_c = builder.norm(kv_c_raw, kind="rmsnorm", eps=Slot.of(rctx.model.norm_eps), has_weight=True, name="kv_norm").normed
        em.flush(customize=_spec_fused_norm_ports)
    else:
        q_in_qp = q_a_qp if q_lora > 0 else q_qp
        shared_q_name = "q_a.quantize" if (mqsmla and q_lora > 0 and use_explicit_quant_gemm(q_in_qp)) else None
        share_kv_input = kv_a_qp == q_in_qp
        q_roles: tuple[_MlaCheckpointRole, ...] = ()
        if q_lora > 0:
            q_roles = _SPLIT_QKV_ROLES if share_kv_input else ("q_a_proj",)
        proj_in = _quantize_act(em, normed, q_in_qp, "qkv", checkpoint_roles=q_roles, exact_name=shared_q_name)
        if q_lora > 0:
            q_a = _linear(em, proj_in, out_dim=q_lora, in_dim=hidden, qprof=q_a_qp, name="q_a", linear_role=Slot.of(OpFamilyId("mla.q_a")))
            q_normed = builder.norm(q_a, kind="rmsnorm", eps=Slot.of(rctx.model.norm_eps), has_weight=True, name="q_norm").normed
            em.flush()
            q_b_in = _quantize_act(em, q_normed, q_b_qp, "q_b", checkpoint_roles=("q_b_proj",))
            q_proj_out = _linear(em, q_b_in, out_dim=local_q_heads * qk_dim, in_dim=q_lora, qprof=q_b_qp, name="q_b", linear_role=Slot.of(OpFamilyId("mla.q_b")))
            if mqsmla and q_b_in is not q_normed and resolve_mla_linear_quant_profile(rctx, plan, qprof, "indexer.wq") == q_b_qp:
                q_normed = q_b_in
        else:
            q_proj_out = _linear(em, proj_in, out_dim=local_q_heads * qk_dim, in_dim=hidden, qprof=q_qp, name="q_proj", linear_role=Slot.of(OpFamilyId("mla.q_proj")))

        kv_in = proj_in if share_kv_input else _quantize_act(em, normed, kv_a_qp, "kv_a", checkpoint_roles=("kv_a_proj_with_mqa",))
        kv_a = _linear(
            em, kv_in, out_dim=kv_proj_width, in_dim=hidden, qprof=kv_a_qp,
            name="kv_a", linear_role=Slot.of(OpFamilyId("mla.kv_a")), stream=kv_stream,
        )
        if not plan.mla_do_rope and rope_dim > 0 and qprof.kv_dtype in {DTypeCode.BF16, DTypeCode.FP16}:
            kv_a_for_store = kv_a
        if mqsmla:
            kv_c = builder.norm(kv_a, kind="rmsnorm", eps=Slot.of(rctx.model.norm_eps), has_weight=True, name="kv_norm").normed
            em.flush(customize=_spec_fused_norm_ports)
            k_pe_raw = None
            if not is_v41_replicated_cache_model(rctx.model):
                q_3d_in = builder.reshape(q_proj_out, (tokens, local_q_heads, kv_lora))
                q_3d_norm = builder.norm(q_3d_in, kind="rmsnorm", eps=Slot.of(rctx.model.norm_eps), has_weight=False, name="q_head_norm").normed
                q_proj_out = builder.reshape(q_3d_norm, (tokens, local_q_heads * kv_lora))
                em.flush()
        elif rope_dim == 0:
            kv_c = builder.norm(kv_a, kind="rmsnorm", eps=Slot.of(rctx.model.norm_eps), has_weight=True, name="kv_norm").normed
            em.flush(customize=_spec_fused_norm_ports)
        else:
            kv_c_raw = builder.narrow(kv_a, axis=1, start=0, length=kv_lora)
            k_pe_raw = builder.narrow(kv_a, axis=1, start=kv_lora, length=rope_dim)
            em.flush()
            kv_c = builder.norm(kv_c_raw, kind="rmsnorm", eps=Slot.of(rctx.model.norm_eps), has_weight=True, name="kv_norm").normed
            em.flush(customize=_spec_fused_norm_ports)

    q_proj_out, kv_c, q_pe_rot, k_pe_rot = _emit_projection_rope(
        em, ctx, q_proj_out=q_proj_out, kv_c=kv_c, k_pe_raw=k_pe_raw, qprof=qprof,
        kv_lora=kv_lora, kv_stream=kv_stream, local_q_heads=local_q_heads,
        nope_dim=nope_dim, rope_dim=rope_dim, mqsmla=mqsmla,
    )
    return q_proj_out, q_normed, kv_c, q_pe_rot, k_pe_rot, kv_a_for_store


def _inverse_rotary_coefficients(
    em: MlaPassEmitter, tokens: int, rope_dim: int,
) -> tuple[tuple[PortName, TensorValue], ...]:
    """A5 lacks negate_sin on the in-place caller. Slice the active FP32 table first."""
    b = em.builder
    shape = (tokens, 1, 1, rope_dim)
    cos = b.input("cos", shape, DTypeCode.FP32)
    sin = b.input("sin", shape, DTypeCode.FP32)
    call = NativeCallDeclaration(
        abi_id=Slot.of(cann_symbols.Neg), native_kinds=("Neg",),
        inputs=(TensorGeometry(PortName("self"), Slot.of(DTypeCode.FP32), Slot.of(shape)),),
        outputs=(TensorGeometry(PortName("out"), Slot.of(DTypeCode.FP32), Slot.of(shape)),),
    )
    negative = b.vector_ssa(
        inputs=((PortName("self"), sin),),
        terms=(VectorTermBinding("negative", "unary", "neg", ("self",), shape, DTypeCode.FP32),),
        output_bindings=((PortName("negative"), PortName("out")),),
        native_call=Slot.of(call), name="output_inverse_rotary_neg_sin", capture=em.capture,
    )
    em.flush(customize=lambda node: replace(
        node, execution=replace(node.execution, lowering=replace(
            node.execution.lowering, native_kind=Slot.of(SymbolName("Neg")),
            aclnn_symbol=Slot.of(SymbolName(cann_symbols.Neg)), native_implementation=Slot.of(call),
        )),
    ))
    return ((PortName("cos"), cos), (PortName("sin"), negative))


def _emit_mla_output_gate(
    em: MlaPassEmitter, normed: TensorValue, proj_ready: TensorValue, qprof: MlaQuantProfile,
) -> TensorValue:
    """Gate the expanded attention values before their output projection."""
    builder, cap_decl = em.builder, em.capture
    hidden = em.ctx.replica_ctx.model.hidden_size
    tokens, out_width = proj_ready.layout.shape
    mla_g_proj = builder.matmul(normed, weight_shape=(out_width, hidden), transpose_b=True, name="mla_g", capture=cap_decl)
    g_role = Slot.of(OpFamilyId("mla.g"))
    em.flush(customize=lambda node: replace(
        node,
        logical_attrs=replace(node.logical_attrs, linear_role=g_role),
        execution=replace(node.execution, lowering=replace(node.execution.lowering, linear_role=g_role)),
        capture=cap_decl if cap_decl.present else node.capture,
    ))
    g_shape, g_dt = proj_ready.layout.shape, proj_ready.dtype
    if g_dt == DTypeCode.FP32:
        g_terms: tuple[VectorTermBinding, ...] = (
            VectorTermBinding("gate_sigmoid", "unary", "sigmoid", ("gate",), g_shape, DTypeCode.FP32),
            VectorTermBinding("gated_out", "binary", "mul", ("projected", "gate_sigmoid"), g_shape, DTypeCode.FP32),
        )
    else:
        g_terms = (
            VectorTermBinding("gate_fp32", "cast", "convert", ("gate",), g_shape, g_dt, conversion=Slot.of(CastConversionSpec(g_dt, DTypeCode.FP32, RoundingMode.RNE, SaturationMode.IEEE_OVERFLOW))),
            VectorTermBinding("gate_sigmoid", "unary", "sigmoid", ("gate_fp32",), g_shape, DTypeCode.FP32),
            VectorTermBinding("gate_scale", "cast", "convert", ("gate_sigmoid",), g_shape, DTypeCode.FP32, conversion=Slot.of(CastConversionSpec(DTypeCode.FP32, g_dt, RoundingMode.RNE, SaturationMode.IEEE_OVERFLOW))),
            VectorTermBinding("gated_out", "binary", "mul", ("projected", "gate_scale"), g_shape, g_dt),
        )
    proj_ready = builder.vector_ssa(
        terms=g_terms, inputs=((PortName("projected"), proj_ready), (PortName("gate"), mla_g_proj)),
        output_bindings=((PortName("gated_out"), PortName("out")),), family=make_op_family("mul"),
        name="gated_output", capture=cap_decl,
    )
    em.flush(customize=lambda node: _specialize_flash_attention_gate(node, tokens=tokens, width=out_width, act_dtype=qprof.act_dtype))
    return proj_ready


def _emit_output_epilog(
    em: MlaPassEmitter,
    ctx: LayerBuildContext,
    *,
    normed: TensorValue,
    attn_out_3d: TensorValue,
    qprof: MlaQuantProfile,
    local_q_heads: int,
    kv_lora: int,
    v_dim: int,
    mqsmla: bool,
    dsa_kv_tails: tuple[str, ...],
    output_quant: MlaQuantProfile, output_weight: Slot[TensorValue],
) -> TensorValue:
    """Emit value expansion, gating, output projections and the selected reduction."""
    builder, cap_decl = em.builder, em.capture
    rctx, plan = ctx.replica_ctx, ctx.plan
    policy_bundle = rctx.scenario.stack_policy_bundle
    is_a5 = policy_bundle.quant_cache.supports_fp8_kv_and_compute
    tp, tokens, hidden = rctx.scenario.parallel.tp, rctx.active_tokens, rctx.model.hidden_size
    out_width = local_q_heads * v_dim
    out_lay = Slot.of(TensorLayout.contiguous((tokens, out_width)))
    pending_join = dsa_kv_tails

    if mqsmla:
        attn_rot_in = attn_out_3d
        if plan.mla_do_rope and (plan.qk_rope_head_dim or 0) > 0:
            rope_dim = plan.qk_rope_head_dim or 64
            explicit_sin = is_a5 and is_v41_replicated_cache_model(rctx.model)
            coefficients = _inverse_rotary_coefficients(em, tokens, rope_dim) if explicit_sin else ()
            attn_rot_in = builder.native_vector(
                ((PortName("qk"), attn_out_3d), *coefficients), family=OpFamilyId("rotary"),
                output_dtype=Slot.of(attn_out_3d.dtype), output_layout=Slot.of(TensorLayout.contiguous((tokens, local_q_heads, v_dim))),
                name="output_inverse_rotary", capture=cap_decl,
            )[0]

            def _spec_inv_rope(node: SsaOpSpec) -> SsaOpSpec:
                updated = specialize_partial_rotary_node(node, tokens=tokens, heads=local_q_heads, head_dim=v_dim, rope_dim=rope_dim, act_dtype=qprof.act_dtype)
                call = updated.execution.lowering.native_call.value
                if explicit_sin:
                    view, cos, sin = call.inputs
                    neg = coefficients[1][1]
                    sin = replace(sin, producer=Slot.of(NodeId(neg.producer)), producer_port=Slot.of(PortName(str(neg.output))))
                    call = replace(call, inputs=(view, cos, sin))
                updated = replace(
                    updated, ports=replace(updated.ports, tensor_inputs=call.inputs),
                    execution=replace(
                        updated.execution, attention=replace(updated.execution.attention, inverse=Slot.of(True)),
                        lowering=replace(updated.execution.lowering, native_call=Slot.of(call), native_implementation=Slot.of(call)),
                    ),
                )
                return attach_control_edges(updated, pending_join) if pending_join else updated

            em.flush(customize=_spec_inv_rope)
            pending_join = ()
        proj_ready = builder.native_vector(((PortName("x"), attn_rot_in),), family=OpFamilyId("view"), output_dtype=Slot.of(attn_rot_in.dtype), output_layout=out_lay, name="attn_out_view")[0]
        em.flush(customize=(lambda node: attach_control_edges(node, pending_join)) if pending_join else None)
    else:
        v_exp_3d = builder.matmul(attn_out_3d, weight_shape=(kv_lora, v_dim), transpose_b=False, name="v_expand", capture=cap_decl)
        em.flush(customize=lambda node: _specialize_transpose_bmm(
            node, tokens=tokens, heads=local_q_heads, in_dim=kv_lora, out_dim=v_dim, act_dtype=qprof.act_dtype,
            linear_role=Slot.of(OpFamilyId("mla.v_expand")), capture=cap_decl,
        ) if node.op_id == f"{ctx.prefix}.v_expand" else node)
        proj_ready = builder.native_vector(((PortName("x"), v_exp_3d),), family=OpFamilyId("view"), output_dtype=Slot.of(v_exp_3d.dtype), output_layout=out_lay, name="v_expand_view")[0]
        em.flush()

    if plan.mla_output_gate and not mqsmla:
        proj_ready = _emit_mla_output_gate(em, normed, proj_ready, qprof)

    has_factorized_o = plan.o_groups > 0 and plan.o_lora_rank > 0
    if has_factorized_o:
        o_qp = resolve_mla_linear_quant_profile(rctx, plan, qprof, "mla.o_a")
        o_b_qp = output_quant
        eff_groups = max(1, plan.o_groups // tp)
        group_width = max(1, out_width // eff_groups)
        o_mid = eff_groups * plan.o_lora_rank
        mx_wo_a = is_a5 and o_qp.is_mxfp8
        batched_wo_a = mx_wo_a or eff_groups > 1 or tokens > 128
        if batched_wo_a:
            wo_a_3d_raw = builder.reshape(proj_ready, (tokens, eff_groups, group_width))
            em.flush()
            wo_a_3d_in = _quantize_act(em, wo_a_3d_raw, o_qp, "o_proj") if mx_wo_a else wo_a_3d_raw
            wo_a_3d = builder.matmul(
                wo_a_3d_in, weight_shape=(group_width, plan.o_lora_rank), transpose_b=False,
                weight_dtype=Slot.of(DTypeCode.FP8_E4M3) if mx_wo_a else EMPTY_SLOT,
                compute_dtype=Slot.of(DTypeCode.FP8_E4M3) if mx_wo_a else EMPTY_SLOT,
                output_dtype=Slot.of(qprof.act_dtype) if mx_wo_a else EMPTY_SLOT,
                control_deps=tuple(NodeId(t) for t in pending_join),
                name="wo_a", capture=cap_decl,
            )
            oa_role = Slot.of(OpFamilyId("mla.o_a"))

            def _spec_batched_wo_a(node: SsaOpSpec) -> SsaOpSpec:
                if node.op_id != f"{ctx.prefix}.wo_a":
                    return node
                updated = specialize_quant_gemm_node(node, qprof, activation=wo_a_3d_in, linear_role=oa_role)
                if cap_decl.present:
                    updated = replace(updated, capture=cap_decl)
                updated = _specialize_factorized_wo_a(updated, tokens=tokens, eff_groups=eff_groups, group_width=group_width, lora_rank=plan.o_lora_rank, act_dtype=qprof.act_dtype, mx=mx_wo_a)
                return attach_control_edges(updated, pending_join) if pending_join else updated

            em.flush(customize=_spec_batched_wo_a)
            pending_join = ()
            wo_a = builder.reshape(wo_a_3d, (tokens, o_mid))
            em.flush()
        else:
            o_in = _quantize_act(em, proj_ready, o_qp, "o_proj")
            wo_a = _linear(em, o_in, out_dim=o_mid, in_dim=out_width, qprof=o_qp, name="wo_a", linear_role=Slot.of(OpFamilyId("mla.o_a")), control_deps=pending_join)
            pending_join = ()
        wo_b_in = _quantize_act(em, wo_a, o_b_qp, "wo_b")
        o_proj = _linear(em, wo_b_in, out_dim=hidden, in_dim=o_mid, qprof=o_b_qp, name="wo_b", weight=output_weight, linear_role=Slot.of(OpFamilyId("mla.o_b")))
    else:
        o_qp = output_quant
        o_in = _quantize_act(em, proj_ready, o_qp, "o_proj", checkpoint_roles=("o_proj",))
        o_proj = _linear(em, o_in, out_dim=hidden, in_dim=out_width, qprof=o_qp, name="o_proj", weight=output_weight, linear_role=Slot.of(OpFamilyId("mla.o")), control_deps=pending_join)

    if ctx.attention_post.present:
        post_nodes, attn_final = ctx.attention_post.value(o_proj)
        for node in post_nodes:
            em.append_external(node)
        return attn_final
    if tp == 1:
        return o_proj
    attn_final = builder.collective(o_proj, kind="allreduce", axis="tp", group_size=tp, name="attn_allreduce", capture=cap_decl)
    em.flush()
    return attn_final


def _mla_builder(ctx: LayerBuildContext) -> LogicalGraphBuilder:
    rctx = ctx.replica_ctx
    return LogicalGraphBuilder(
        prefix=ctx.prefix, layer_idx=ctx.layer_idx, role=rctx.role, stage=ctx.stage,
        requests=rctx.request_ids, replica=rctx.replica, capture_intent=Slot.of(rctx.capture_intent),
    )


def emit_attention_input_norm(
    ctx: LayerBuildContext, hidden: TensorValue, explain: ExplainAccumulator,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Normalize a local MLA input shard before the attention AllGather."""
    if ctx.attention_input_normalized or ctx.plan.hyper_connections or ctx.plan.residual_block_size > 0:
        return (), hidden
    builder = _mla_builder(ctx)
    normed = emit_scalar_norm(make_norm_context(builder, ctx, explain), hidden, stem="norm1", prefix=ctx.prefix, residual=None, role="attention")
    return builder.emit_logical_nodes(), normed


@dataclass(frozen=True, slots=True)
class _MlaGeometry:
    """Resolved head partitions, resident cache dimensions and stack choices."""

    tokens: int
    local_q_heads: int
    projected_heads: int
    q_lora: int
    kv_lora: int
    nope_dim: int
    rope_dim: int
    v_dim: int
    kv_latent_width: int
    index_topk: int
    pcp: int
    cp: Slot[ContextParallelPlan]
    mqsmla: bool
    owns_indexer: bool
    has_indexer: bool
    is_v41: bool
    is_a3: bool
    is_a5: bool
    qprof: MlaQuantProfile
    prolog_mode: MlaPrologMode
    attn_phase: Literal["prefill", "decode"]
    kv_stream: str
    compress_stream: str
    effective_kv_lens: tuple[int, ...]
    tq_mqsmla_active: bool

    @property
    def fused_prolog(self) -> bool:
        return self.prolog_mode != MlaPrologMode.DECOMPOSED

    @property
    def merge_partials(self) -> bool:
        return self.cp.present and self.cp.value.dcp_active

    @property
    def uses_uncompressed_window(self) -> bool:
        return self.mqsmla and self.qprof.is_turboquant and not self.tq_mqsmla_active

    @property
    def attention_layout(self) -> MlaKvLayout:
        return "PA_BBND" if self.uses_uncompressed_window else self.qprof.kv_layout

    @property
    def attention_dtype(self) -> DTypeCode:
        if self.uses_uncompressed_window:
            return self.qprof.act_dtype
        return self.qprof.kv_dtype


def _resolve_mla_geometry(ctx: LayerBuildContext) -> _MlaGeometry:
    """Resolve the query head shard and cache policy once for the layer."""
    rctx, plan = ctx.replica_ctx, ctx.plan
    policy_bundle = rctx.scenario.stack_policy_bundle
    mla_policy, qc_policy = policy_bundle.mla, policy_bundle.quant_cache
    is_a3 = mla_policy.int8_kv_requires_kv_view_split
    is_a5 = qc_policy.supports_fp8_kv_and_compute
    is_v41 = is_v41_replicated_cache_model(rctx.model)

    tp, tokens = rctx.scenario.parallel.tp, rctx.active_tokens
    pcp = max(1, rctx.scenario.parallel.pcp)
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
    par = rctx.scenario.parallel
    cp = (
        plan_context_parallel(rctx.step, RankLatticeSpec(par.tp, par.dp, par.pp, par.pcp, par.dcp, par.ep, par.etp))
        if par.dcp > 1 and not mqsmla and rctx.role != ExecutionRole.DRAFT.value else None
    )
    # Replicated Q projects every head in the DCP group locally. V-up and
    # the output projection still consume only this TP rank's head shard.
    projected_heads = local_q_heads * (
        cp.dcp_tp_gather if cp is not None and cp.dcp_active and cp.dcp_q_replicate else 1
    )

    qprof = resolve_mla_quant_profile(rctx, plan)
    validate_mla_ngp_contracts(ctx, qprof)
    prolog_mode = resolve_mla_prolog_mode(ctx, qprof)
    attn_phase: Literal["prefill", "decode"] = "prefill" if rctx.step.phase == StepKind.PREFILL.value else "decode"
    dsa_overlap = rctx.runtime.execution_overrides.multistream_dsv4_dsa_overlap
    use_dsa_kv_stream = bool(
        mqsmla and rctx.role != ExecutionRole.DRAFT.value and plan.scope != Scope.DRAFT.value
        and (is_v41 or pcp <= 1) and (not dsa_overlap.present or dsa_overlap.value)
    )
    kv_stream = _DSA_KV_STREAM if use_dsa_kv_stream else ""
    compress_stream = _DSA_KV_STREAM if (use_dsa_kv_stream and not is_v41 and plan.compressor_kind != CompressorKind.GATED_RING) else ""
    effective_kv_lens = resolve_effective_kv_lens(rctx, plan, has_indexer=has_indexer, index_topk=index_topk)
    tq_mqsmla_active = bool(mqsmla and qprof.is_turboquant and plan.owns_long_kv and plan.compress_ratio > 0)
    return _MlaGeometry(
        tokens=tokens, local_q_heads=local_q_heads, projected_heads=projected_heads, q_lora=q_lora,
        kv_lora=kv_lora, nope_dim=nope_dim, rope_dim=rope_dim, v_dim=v_dim, kv_latent_width=kv_latent_width,
        index_topk=index_topk, pcp=pcp, cp=Slot.of(cp) if cp is not None else EMPTY_SLOT,
        mqsmla=mqsmla, owns_indexer=owns_indexer, has_indexer=has_indexer, is_v41=is_v41, is_a3=is_a3, is_a5=is_a5,
        qprof=qprof, prolog_mode=prolog_mode, attn_phase=attn_phase, kv_stream=kv_stream, compress_stream=compress_stream,
        effective_kv_lens=effective_kv_lens, tq_mqsmla_active=tq_mqsmla_active,
    )


@dataclass(frozen=True, slots=True)
class _MlaCacheInputs:
    """Tensor planes, cache geometry and synchronization handed from the store to attention."""

    kv_stored: TensorValue
    kv_read_geoms: tuple[PortFourLayerGeometry, ...]
    extra: tuple[tuple[PortName, TensorValue], ...]
    cache_reps: tuple[CacheRepresentation, ...] = ()
    cmp_kv_val: TensorValue | None = None
    comp_normed: TensorValue | None = None
    has_conv_state: bool = False
    window_dtype: DTypeCode = DTypeCode.BF16
    compressed_dtype: DTypeCode = DTypeCode.BF16
    dsa_kv_tails: tuple[str, ...] = ()
    kv_pcp_src: Slot[TensorValue] = EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class _MlaProjections:
    """Query views and their matching cache store."""

    query: TensorValue
    query_rope: TensorValue | None
    q_normed: TensorValue | None
    cache: _MlaCacheInputs


def _latent_cache_read(ctx: LayerBuildContext, geo: _MlaGeometry) -> tuple[PortFourLayerGeometry, ...]:
    rctx = ctx.replica_ctx
    read = make_paged_kv_geom(
        seq_lens=geo.effective_kv_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size,
        head_dim=geo.kv_latent_width, dtype=geo.qprof.kv_dtype, pool_id=BufferName(f"{ctx.prefix}.mla_kv_pool"),
        access_mode="read",
    )
    return (PortFourLayerGeometry(PortName("kv_cache"), "input", read),)


def _fused_mla_projections(em: MlaPassEmitter, geo: _MlaGeometry, normed: TensorValue) -> _MlaProjections:
    """Preserve the A3 INT8 K/V split for the fused prolog output."""
    builder, ctx, qprof = em.builder, em.ctx, geo.qprof
    extra_attn_inputs: list[tuple[PortName, TensorValue]] = []
    q_absorbed_3d, query_rope, kv_stored, q_normed = _emit_fused_prolog_branch(
        em, ctx, normed=normed, prolog_mode=geo.prolog_mode, qprof=qprof,
        local_q_heads=geo.projected_heads, q_lora=geo.q_lora, kv_lora=geo.kv_lora, nope_dim=geo.nope_dim,
        rope_dim=geo.rope_dim, has_indexer=geo.owns_indexer, attn_phase=geo.attn_phase, split_int8_kv_view=geo.is_a3,
    )
    if geo.prolog_mode != MlaPrologMode.MLAPO and qprof.kv_dtype == DTypeCode.INT8 and geo.is_a3:
        if len(kv_stored.layout.shape) == 3 and kv_stored.layout.shape[1] != 1:
            kv_narrow = builder.narrow(kv_stored, axis=1, start=0, length=1)
            kv_k_view = builder.materialize_view(kv_narrow, name="kv_k_view")
            kv_v_view = builder.materialize_view(kv_narrow, name="kv_v_view")
        else:
            kv_out_lay = Slot.of(TensorLayout.contiguous((geo.tokens, 1, geo.kv_lora)))
            kv_k_view = builder.native_vector(((PortName("x"), kv_stored),), family=OpFamilyId("view"), output_dtype=Slot.of(kv_stored.dtype), output_layout=kv_out_lay, name="kv_k_view")[0]
            kv_v_view = builder.native_vector(((PortName("x"), kv_stored),), family=OpFamilyId("view"), output_dtype=Slot.of(kv_stored.dtype), output_layout=kv_out_lay, name="kv_v_view")[0]
        em.flush()
        extra_attn_inputs.append((PortName("value"), kv_v_view))
        kv_stored = kv_k_view
    cache = _MlaCacheInputs(kv_stored, _latent_cache_read(ctx, geo), tuple(extra_attn_inputs))
    return _MlaProjections(q_absorbed_3d, query_rope, q_normed, cache)


def _pack_c8_latent(
    em: MlaPassEmitter, geo: _MlaGeometry, kv_c: TensorValue, k_pe_rot: TensorValue | None,
) -> tuple[TensorValue, int]:
    """Pack latent bytes, optional rotary tail and one FP32 scale per 128 columns."""
    builder, cap_decl = em.builder, em.capture
    plan, qprof = em.ctx.plan, geo.qprof
    scale_cols = max(1, ceil(geo.kv_lora / 128))
    rope_tail_b = (geo.rope_dim * 2) if (not plan.mla_use_nope and plan.mla_do_rope and geo.rope_dim > 0) else 0
    packed_row_bytes = geo.kv_lora + rope_tail_b + scale_cols * 4
    bq_call = NativeCallDeclaration(
        abi_id=Slot.of(cann_symbols.DynamicBlockQuantV2), native_kinds=("DynamicBlockQuant",),
        inputs=(TensorGeometry(PortName("x"), Slot.of(qprof.act_dtype), Slot.of((geo.tokens, geo.kv_lora)), producer=Slot.of(NodeId(kv_c.producer))),),
        outputs=(TensorGeometry(PortName("y"), Slot.of(DTypeCode.INT8), Slot.of((geo.tokens, geo.kv_lora))), TensorGeometry(PortName("scale"), Slot.of(DTypeCode.FP32), Slot.of((geo.tokens, scale_cols)))),
    )
    q_val, q_sc = builder.native_vector(((PortName("x"), kv_c),), family=OpFamilyId("quantize"), output_dtype=Slot.of(DTypeCode.INT8), native_call=Slot.of(bq_call), name="kv_c8_block_quant", capture=cap_decl)

    def _spec_c8_block_quant(node: SsaOpSpec) -> SsaOpSpec:
        q_node = specialize_quant_act_node(node)
        sym = SymbolName("DynamicBlockQuant")
        bq_in = (TensorGeometry(PortName("x"), Slot.of(qprof.act_dtype), Slot.of((geo.tokens, geo.kv_lora)), producer=Slot.of(NodeId(q_node.data_deps[0]))),)
        bq_out = (TensorGeometry(PortName("y"), Slot.of(DTypeCode.INT8), Slot.of((geo.tokens, geo.kv_lora))), TensorGeometry(PortName("scale"), Slot.of(DTypeCode.FP32), Slot.of((geo.tokens, scale_cols))))
        bq_nc = NativeCallDeclaration(abi_id=Slot.of(cann_symbols.DynamicBlockQuantV2), native_kinds=("DynamicBlockQuant",), inputs=bq_in, outputs=bq_out)
        return replace(
            q_node,
            ports=replace(q_node.ports, tensor_inputs=bq_in, tensor_outputs=bq_out),
            quant=replace(q_node.quant, input_dtype=Slot.of(qprof.act_dtype), output_dtype=Slot.of(DTypeCode.INT8), group_size=Slot.of(128), activation_group_size=Slot.of(128), scale_dtype=Slot.of(DTypeCode.FP32)),
            logical_attrs=replace(q_node.logical_attrs, native_kind=Slot.of(sym)),
            execution=replace(q_node.execution, lowering=replace(q_node.execution.lowering, native_kind=Slot.of(sym), native_implementation=Slot.of(bq_nc), semantic_family=Slot.of(OpFamilyId("quantize")))),
        )

    em.flush(customize=_spec_c8_block_quant)
    tail_port = Slot.of(PortName("scale")) if rope_tail_b == 0 else EMPTY_SLOT
    cat_call = NativeCallDeclaration(
        abi_id=Slot.of(cann_symbols.Cat), native_kinds=("ConcatD",),
        inputs=(
            TensorGeometry(PortName("x"), Slot.of(DTypeCode.INT8), Slot.of((geo.tokens, geo.kv_lora)), producer=Slot.of(NodeId(q_val.producer)), producer_port=Slot.of(PortName("y"))),
            TensorGeometry(PortName("z"), Slot.of(DTypeCode.INT8), Slot.of((geo.tokens, packed_row_bytes - geo.kv_lora)), producer=Slot.of(NodeId(q_sc.producer)), producer_port=tail_port),
        ),
        outputs=(TensorGeometry(PortName("out"), Slot.of(DTypeCode.INT8), Slot.of((geo.tokens, packed_row_bytes))),),
    )
    cat_extra_deps = (NodeId(k_pe_rot.producer),) if (k_pe_rot is not None and rope_tail_b > 0) else ()
    store_in = builder.native_vector(((PortName("x"), q_val),), family=OpFamilyId("tensor_materialization"), output_dtype=Slot.of(DTypeCode.INT8), native_call=Slot.of(cat_call), extra_deps=cat_extra_deps, name="kv_c8_pack_concat", capture=cap_decl)[0]

    def _spec_c8_concat(node: SsaOpSpec) -> SsaOpSpec:
        sym = SymbolName("ConcatD")
        src_id = NodeId(node.data_deps[0])
        cat_in = (
            TensorGeometry(PortName("x"), Slot.of(DTypeCode.INT8), Slot.of((geo.tokens, geo.kv_lora)), producer=Slot.of(src_id), producer_port=Slot.of(PortName("y"))),
            TensorGeometry(PortName("z"), Slot.of(DTypeCode.INT8), Slot.of((geo.tokens, packed_row_bytes - geo.kv_lora)), producer=Slot.of(src_id), producer_port=tail_port),
        )
        cat_out = (TensorGeometry(PortName("out"), Slot.of(DTypeCode.INT8), Slot.of((geo.tokens, packed_row_bytes))),)
        cat_nc = NativeCallDeclaration(abi_id=Slot.of(cann_symbols.Cat), native_kinds=("ConcatD",), inputs=cat_in, outputs=cat_out)
        return replace(
            node, logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(sym)),
            ports=replace(node.ports, tensor_inputs=cat_in, tensor_outputs=cat_out),
            execution=replace(node.execution, lowering=replace(node.execution.lowering, native_kind=Slot.of(sym), native_implementation=Slot.of(cat_nc), semantic_family=Slot.of(OpFamilyId("tensor_materialization")))),
        )

    em.flush(customize=_spec_c8_concat)
    return store_in, packed_row_bytes


def _dense_mla_cache(
    em: MlaPassEmitter, geo: _MlaGeometry, kv_c: TensorValue,
    k_pe_rot: TensorValue | None, kv_a_for_store: TensorValue | None,
) -> _MlaCacheInputs:
    """Publish the latent state, including native scatter views and the optional PCP packet."""
    builder, cap_decl, ctx = em.builder, em.capture, em.ctx
    rctx, plan, qprof = ctx.replica_ctx, ctx.plan, geo.qprof
    extra_attn_inputs: list[tuple[PortName, TensorValue]] = []
    kv_pcp_src: Slot[TensorValue] = EMPTY_SLOT
    kv_state_id = StateHandleId(f"{ctx.prefix}.kv_latent")
    builder.declare_state(kv_state_id, "kv_latent", initial_version=0, native_layer_id=Slot.of(ctx.layer_idx))
    kv_pool_id = BufferName(f"{ctx.prefix}.mla_kv_pool")
    kv_alias = builder.advance_state_alias(kv_state_id, alias_kind="paged_slot_scatter", backing_pool_id=Slot.of(kv_pool_id))
    kv_write_geom = make_paged_kv_geom(seq_lens=rctx.q_lens, num_blocks=rctx.kv_pool_num_blocks, block_size=rctx.block_size, head_dim=geo.kv_latent_width, dtype=qprof.kv_dtype, pool_id=kv_pool_id, access_mode="write")
    store_extra: tuple[tuple[PortName, TensorValue], ...] = (
        ((PortName("k_pe"), k_pe_rot),) if k_pe_rot is not None
        else ((PortName("kv_a"), kv_a_for_store),) if (kv_a_for_store is not None and not plan.mla_do_rope and geo.rope_dim > 0)
        else ()
    )
    store_in = kv_c
    is_packed_c8_store = (plan.qk_rope_head_dim == 0 or (geo.has_indexer and plan.cache_kind == LayerCacheKind.DENSE)) and qprof.kv_dtype == DTypeCode.INT8
    if is_packed_c8_store:
        store_in, packed_row_bytes = _pack_c8_latent(em, geo, kv_c, k_pe_rot)
        kv_stored = builder.cache_store(
            store_in, kind="cache_store", cache_kind=Slot.of("mla"), kv_plane_count=Slot.of(1), kv_layout="PA_BBND",
            row_bytes=Slot.of(packed_row_bytes), output_dtype=Slot.of(DTypeCode.INT8),
            port_geometries=(PortFourLayerGeometry(PortName("kv_cache"), "inout", kv_write_geom),),
            state_aliases=(kv_alias,), name="kv_cache_store", capture=cap_decl,
        )
    else:
        kv_stored = builder.cache_store(
            store_in, kind="cache_store", cache_kind=Slot.of("mla"), kv_plane_count=Slot.of(1), kv_layout="PA_BBND",
            extra_inputs=store_extra, port_geometries=(PortFourLayerGeometry(PortName("kv_cache"), "inout", kv_write_geom),),
            state_aliases=(kv_alias,), name="kv_cache_store", capture=cap_decl,
        )

    scatter_store_applies = bool(
        plan.qk_rope_head_dim == 0
        or (geo.has_indexer and plan.cache_kind == LayerCacheKind.DENSE and (qprof.kv_dtype == DTypeCode.INT8 or (geo.is_a3 and plan.mla_do_rope and qprof.kv_dtype in {DTypeCode.BF16, DTypeCode.FP16})))
    )

    def _spec_dense_kv_store(node: SsaOpSpec) -> SsaOpSpec:
        if scatter_store_applies:
            is_c8 = qprof.kv_dtype == DTypeCode.INT8
            use_sk = is_c8 or (geo.is_a3 and geo.has_indexer and plan.cache_kind == LayerCacheKind.DENSE and plan.qk_rope_head_dim > 0)
            abi_s = "_C_ascend.npu_scatter_nd_update_sk" if use_sk else cann_symbols.ScatterNdUpdate
            kern_s = "ScatterNdUpdateSk" if use_sk else "ScatterNdUpdate"
            rope_tail_b = (geo.rope_dim * 2) if (is_c8 and not plan.mla_use_nope and plan.mla_do_rope and geo.rope_dim > 0) else 0
            dense_row_w = geo.kv_lora + (geo.rope_dim if (plan.mla_do_rope and geo.rope_dim > 0) else 0)
            row_w = (geo.kv_lora + rope_tail_b + max(1, ceil(geo.kv_lora / 128)) * 4) if is_c8 else dense_row_w
            dt = DTypeCode.INT8 if is_c8 else qprof.act_dtype
            idx_dt = DTypeCode.INT64 if is_c8 else DTypeCode.INT32
            cache_g = TensorGeometry(PortName("var"), Slot.of(dt), Slot.of((geo.tokens, row_w)))
            idx_g = TensorGeometry(PortName("indices"), Slot.of(idx_dt), Slot.of((geo.tokens, 1 if is_c8 else 2)))
            upd_g = replace(cache_g, port=PortName("updates"), producer=Slot.of(NodeId(node.data_deps[0])))
            nc = NativeCallDeclaration(abi_id=Slot.of(abi_s), native_kinds=(kern_s,), inputs=(cache_g, idx_g, upd_g), outputs=(cache_g,))
            sym = SymbolName(kern_s)
            return replace(
                node, logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(sym)),
                ports=replace(node.ports, tensor_inputs=(cache_g, idx_g, upd_g), tensor_outputs=(cache_g,)),
                execution=replace(node.execution, lowering=replace(node.execution.lowering, native_kind=Slot.of(sym), kernel=Slot.of(sym), native_implementation=Slot.of(nc))),
            )
        if (not geo.mqsmla) and (not plan.mla_do_rope) and geo.rope_dim > 0 and qprof.kv_dtype in {DTypeCode.BF16, DTypeCode.FP16}:
            return replace(
                node,
                ports=replace(node.ports, tensor_inputs=(*node.ports.tensor_inputs, TensorGeometry(PortName("key"), shape=Slot.of((geo.tokens, geo.kv_lora))), TensorGeometry(PortName("value"), shape=Slot.of((geo.tokens, geo.rope_dim))))),
            )
        return node

    em.flush(customize=_spec_dense_kv_store)
    if qprof.kv_dtype == DTypeCode.INT8 and geo.is_a3:
        kv_out_lay = Slot.of(TensorLayout.contiguous((geo.tokens, 1, kv_stored.layout.shape[-1])))
        kv_k_view = builder.native_vector(((PortName("x"), kv_stored),), family=OpFamilyId("view"), output_dtype=Slot.of(kv_stored.dtype), output_layout=kv_out_lay, name="kv_k_view")[0]
        kv_v_view = builder.native_vector(((PortName("x"), kv_stored),), family=OpFamilyId("view"), output_dtype=Slot.of(kv_stored.dtype), output_layout=kv_out_lay, name="kv_v_view")[0]
        em.flush()
        extra_attn_inputs.append((PortName("value"), kv_v_view))
        kv_stored = kv_k_view
    if (
        geo.pcp > 1 and any(v.phase == StepKind.PREFILL.value for v in rctx.views)
        and not scatter_store_applies and not is_packed_c8_store
        and k_pe_rot is not None and geo.rope_dim > 0
        and kv_c.layout.shape[-1] + k_pe_rot.layout.shape[-1] == geo.kv_latent_width
    ):
        pcp_cat_in = (
            TensorGeometry(PortName("x"), Slot.of(qprof.act_dtype), Slot.of((geo.tokens, geo.kv_lora)), producer=Slot.of(NodeId(kv_c.producer))),
            TensorGeometry(PortName("z"), Slot.of(qprof.act_dtype), Slot.of((geo.tokens, geo.rope_dim)), producer=Slot.of(NodeId(k_pe_rot.producer))),
        )
        pcp_cat_out = (TensorGeometry(PortName("out"), Slot.of(qprof.act_dtype), Slot.of((geo.tokens, geo.kv_latent_width))),)
        pcp_cat_nc = NativeCallDeclaration(abi_id=Slot.of(cann_symbols.Cat), native_kinds=("ConcatD",), inputs=pcp_cat_in, outputs=pcp_cat_out)
        kv_pcp_src = Slot.of(builder.native_vector(
            ((PortName("x"), kv_c), (PortName("z"), k_pe_rot)), family=OpFamilyId("tensor_materialization"),
            output_dtype=Slot.of(qprof.act_dtype), native_call=Slot.of(pcp_cat_nc),
            extra_deps=(NodeId(kv_stored.producer),), name="pcp_kv_pack", capture=cap_decl,
        )[0])
        em.flush(customize=lambda node: replace(
            node, logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(SymbolName("ConcatD"))),
            ports=replace(node.ports, tensor_inputs=pcp_cat_in, tensor_outputs=pcp_cat_out),
            execution=replace(node.execution, lowering=replace(node.execution.lowering, native_kind=Slot.of(SymbolName("ConcatD")), native_implementation=Slot.of(pcp_cat_nc), semantic_family=Slot.of(OpFamilyId("tensor_materialization")))),
        ))
    return _MlaCacheInputs(kv_stored, _latent_cache_read(ctx, geo), tuple(extra_attn_inputs), kv_pcp_src=kv_pcp_src)


def _decomposed_mla_projections(em: MlaPassEmitter, geo: _MlaGeometry, normed: TensorValue) -> _MlaProjections:
    """Project Q and KV, commit the appropriate cache planes, then form the absorbed query."""
    builder, cap_decl, ctx = em.builder, em.capture, em.ctx
    plan, qprof = ctx.plan, geo.qprof
    fused_sparse_proj = uses_fused_sparse_projections(ctx)
    extra_attn_inputs: list[tuple[PortName, TensorValue]] = []
    q_proj_out, q_normed, kv_c, q_pe_rot, k_pe_rot, kv_a_for_store = _emit_decomposed_projections(
        em, ctx, normed=normed, qprof=qprof, local_q_heads=geo.projected_heads,
        q_lora=geo.q_lora, kv_lora=geo.kv_lora, nope_dim=geo.nope_dim, rope_dim=geo.rope_dim,
        mqsmla=geo.mqsmla, fused_sparse_proj=fused_sparse_proj, kv_stream=geo.kv_stream,
    )
    query_rope = q_pe_rot

    if geo.mqsmla:
        cache_res = emit_mqsmla_dual_bank_cache(
            em, ctx, normed=normed, kv_c=kv_c, qprof=qprof, kv_lora=geo.kv_lora, rope_dim=geo.rope_dim,
            effective_kv_lens=geo.effective_kv_lens, kv_stream=geo.kv_stream, compress_stream=geo.compress_stream,
        )
        kv_stored = cache_res.primary_kv
        cmp_kv_val: TensorValue | None = None
        if qprof.is_turboquant and cache_res.secondary_kv is not None:
            kv_stored = cache_res.secondary_kv
            extra_attn_inputs.append((PortName("ori_kv"), cache_res.primary_kv))
            if cache_res.scale_plane is not None:
                extra_attn_inputs.append((PortName("cmp_kv_scales"), cache_res.scale_plane))
        elif not qprof.is_turboquant:
            cmp_kv_val = cache_res.secondary_kv
            if cache_res.secondary_kv is not None:
                extra_attn_inputs.append((PortName("cmp_kv"), cache_res.secondary_kv))
            if cache_res.scale_plane is not None and cache_res.compressed_dtype in {DTypeCode.INT4, DTypeCode.FP4_E2M1}:
                extra_attn_inputs.append((PortName("cmp_kv_scales"), cache_res.scale_plane))
        cache = _MlaCacheInputs(
            kv_stored, cache_res.kv_read_geometries, tuple(extra_attn_inputs), cache_res.cache_representations,
            cmp_kv_val=cmp_kv_val, comp_normed=cache_res.comp_normed, has_conv_state=cache_res.has_conv_state,
            window_dtype=cache_res.window_dtype, compressed_dtype=cache_res.compressed_dtype, dsa_kv_tails=cache_res.dsa_tail_ids,
        )
    elif qprof.is_turboquant:
        cache_res = emit_turboquant_multi_plane_cache(
            em, ctx, kv_c=kv_c, k_pe_rot=k_pe_rot, qprof=qprof, kv_lora=geo.kv_lora, rope_dim=geo.rope_dim, effective_kv_lens=geo.effective_kv_lens,
        )
        kv_stored, kv_read_geoms, cache_reps = cache_res.primary_kv, cache_res.kv_read_geometries, cache_res.cache_representations
        kv_v_view = builder.materialize_view(kv_stored, name="kv_v_view")
        em.flush()
        extra_attn_inputs.append((PortName("value"), kv_stored))
        if cache_res.scale_plane is not None:
            extra_attn_inputs.append((PortName("kv_scales"), cache_res.scale_plane))
        if cache_res.rope_plane is not None:
            extra_attn_inputs.append((PortName("kr_cache"), cache_res.rope_plane))
        cache = _MlaCacheInputs(kv_v_view, kv_read_geoms, tuple(extra_attn_inputs), cache_reps)
    else:
        cache = _dense_mla_cache(em, geo, kv_c, k_pe_rot, kv_a_for_store)

    if geo.mqsmla:
        q_m_src = builder.narrow(q_proj_out, axis=1, start=0, length=geo.local_q_heads * geo.kv_lora) if q_proj_out.layout.shape[-1] != geo.local_q_heads * geo.kv_lora else q_proj_out
        q_absorbed_3d = builder.native_vector(
            ((PortName("x"), q_m_src),), family=OpFamilyId("view"), output_dtype=Slot.of(q_m_src.dtype),
            output_layout=Slot.of(TensorLayout.contiguous((geo.tokens, geo.local_q_heads, geo.kv_lora))), name="q_mqsmla_view",
        )[0]
        em.flush()
    else:
        if geo.rope_dim > 0 and q_proj_out.layout.shape[-1] == geo.projected_heads * (geo.nope_dim + geo.rope_dim):
            q_proj_3d = builder.reshape(q_proj_out, (geo.tokens, geo.projected_heads, geo.nope_dim + geo.rope_dim))
            q_nope_3d = builder.materialize_view(builder.narrow(q_proj_3d, axis=2, start=0, length=geo.nope_dim), name="q_nope")
            if not plan.mla_do_rope:
                q_rope_mat = builder.materialize_view(builder.narrow(q_proj_3d, axis=2, start=geo.nope_dim, length=geo.rope_dim), name="q_rope")
                query_rope = q_rope_mat
        else:
            q_nope_3d = builder.reshape(q_proj_out, (geo.tokens, geo.projected_heads, geo.nope_dim))
        em.flush()
        q_absorbed_3d = builder.matmul(q_nope_3d, weight_shape=(geo.nope_dim, geo.kv_lora), transpose_b=False, name="q_absorb", capture=cap_decl)
        em.flush(customize=lambda node: _specialize_transpose_bmm(
            node, tokens=geo.tokens, heads=geo.projected_heads, in_dim=geo.nope_dim, out_dim=geo.kv_lora, act_dtype=qprof.act_dtype,
            linear_role=Slot.of(OpFamilyId("mla.q_absorb")), capture=cap_decl,
        ))
    return _MlaProjections(q_absorbed_3d, query_rope, q_normed, cache)


@dataclass(frozen=True, slots=True)
class _MlaAttentionInputs:
    """Logical attention inputs after DCP query exchange, selection and PCP cache exchange."""

    query: TensorValue
    cache: _MlaCacheInputs
    index: IndexerBuildResult
    extra: tuple[tuple[PortName, TensorValue], ...]
    controls: tuple[NodeId, ...]
    incoming: tuple[str, ...]
    dsa_kv_tails: tuple[str, ...]


def _exchange_mla_inputs(
    em: MlaPassEmitter, geo: _MlaGeometry, projections: _MlaProjections, normed: TensorValue,
    incoming: tuple[str, ...], explain: ExplainAccumulator,
) -> _MlaAttentionInputs:
    """Gather DCP query heads, select indices, and publish any PCP cache exchange."""
    ctx, builder, cap_decl = em.ctx, em.builder, em.capture
    rctx, qprof, cache = ctx.replica_ctx, geo.qprof, projections.cache
    q_absorbed_3d, query_rope = projections.query, projections.query_rope
    extra_attn_inputs = list(cache.extra)
    attn_ctrl_deps: list[NodeId] = []
    dsa_kv_tails = list(cache.dsa_kv_tails)
    if geo.cp.present and geo.cp.value.runs_query_allgather and geo.cp.value.dcp_tp_gather > 1:
        # The head-major packet carries both the latent and rotary subspaces.
        # The gather is a real input to attention, never a control-only side call.
        q_inputs = [(PortName("q_nope"), q_absorbed_3d)]
        packed_width = geo.kv_lora
        if query_rope is not None:
            q_inputs.append((PortName("q_rope"), query_rope))
            packed_width += geo.rope_dim
        pack_shape = (geo.local_q_heads, geo.tokens, packed_width)
        pack_symbol = "_q_gather_prep_head_major_kernel"
        pack_call = NativeCallDeclaration(
            abi_id=Slot.of(pack_symbol), native_kinds=(pack_symbol,),
            inputs=tuple(TensorGeometry(name, Slot.of(t.dtype), Slot.of(t.layout.shape),
                                        producer=Slot.of(NodeId(t.producer))) for name, t in q_inputs),
            outputs=(TensorGeometry(PortName("out"), Slot.of(q_absorbed_3d.dtype), Slot.of(pack_shape)),),
        )
        q_packed, = builder.native_vector(
            tuple(q_inputs), family=OpFamilyId("elementwise"), output_dtype=Slot.of(q_absorbed_3d.dtype),
            output_layout=Slot.of(TensorLayout.contiguous(pack_shape)), native_call=Slot.of(pack_call),
            name="dcp_query_pack", capture=cap_decl,
        )
        pack_sym = SymbolName(pack_symbol)
        em.flush(customize=lambda node: replace(
            node, logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(pack_sym)),
            execution=replace(node.execution, lowering=replace(node.execution.lowering, native_kind=Slot.of(pack_sym), kernel=Slot.of(pack_sym))),
        ))
        q_gathered = builder.collective(
            q_packed, kind="allgather", axis="dcp", group_size=geo.cp.value.dcp_tp_gather, dim=0,
            name="dcp_query_allgather", stream="cp_comm_stream" if geo.has_indexer else "", capture=cap_decl,
        )
        builder.configure_node(q_gathered, dcp_query_gather_contract(geo.cp.value))
        em.flush()
        q_full = builder.permute(q_gathered, (1, 0, 2))
        # _finish_dcp_packed_gather restores TND once, before splitting the
        # latent and rotary views. The default strided path costs no copy.
        if geo.has_indexer and rctx.scenario.parallel.sfa_dcp_force_tmajor_restore and not q_full.layout.is_contiguous:
            q_full = builder.materialize_view(q_full, name="dcp_query_restore")
            em.flush()
        q_absorbed_3d = builder.narrow(q_full, axis=2, start=0, length=geo.kv_lora)
        if packed_width > geo.kv_lora:
            extra_attn_inputs.append((PortName("q_rope"), builder.narrow(q_full, axis=2, start=geo.kv_lora, length=geo.rope_dim)))
    elif query_rope is not None:
        attn_ctrl_deps.append(NodeId(query_rope.producer))

    idx_res = emit_dsa_indexer_subgraph(
        em, ctx, normed=normed, q_normed=projections.q_normed, qprof=qprof, rope_dim=geo.rope_dim,
        explain=explain, comp_normed=cache.comp_normed, has_conv_state=cache.has_conv_state, weight_stream=geo.kv_stream,
    )
    if idx_res.dsa_weight_tail_id is not None:
        dsa_kv_tails.append(idx_res.dsa_weight_tail_id)

    pcp_prefill = geo.pcp > 1 and any(v.phase == StepKind.PREFILL.value for v in rctx.views)
    if pcp_prefill and not geo.mqsmla and rctx.role != ExecutionRole.DRAFT.value:
        kv_pcp_ag_in = cache.kv_pcp_src.value_or(cache.kv_stored)
        pcp_kv_wire_width = kv_pcp_ag_in.layout.shape[-1] if qprof.kv_dtype == DTypeCode.INT8 else geo.kv_latent_width
        kv_pcp_ag = builder.collective(
            kv_pcp_ag_in, kind="allgather", axis="pcp", group_size=geo.pcp, dim=0,
            name="pcp_kv_allgather", stream="cp_comm_stream", capture=cap_decl,
        )

        def _spec_pcp_allgather(node: SsaOpSpec) -> SsaOpSpec:
            in_sh, out_sh = (geo.tokens, pcp_kv_wire_width), (geo.tokens * geo.pcp, pcp_kv_wire_width)
            p_dt = node.logical_outputs[0].dtype if node.logical_outputs else qprof.act_dtype
            in_lay = Slot.of(TensorLayoutDeclaration(shape=Slot.of(in_sh), storage_shape=Slot.of(in_sh)))
            out_lay = Slot.of(TensorLayoutDeclaration(shape=Slot.of(out_sh), storage_shape=Slot.of(out_sh)))
            t_ins = (replace(node.ports.tensor_inputs[0], shape=Slot.of(in_sh), layout=in_lay), *node.ports.tensor_inputs[1:]) if node.ports.tensor_inputs else (TensorGeometry(PortName("x"), Slot.of(p_dt), Slot.of(in_sh), layout=in_lay),)
            t_outs = (replace(node.ports.tensor_outputs[0], shape=Slot.of(out_sh), layout=out_lay), *node.ports.tensor_outputs[1:]) if node.ports.tensor_outputs else (TensorGeometry(PortName("y"), Slot.of(p_dt), Slot.of(out_sh), layout=out_lay),)
            l_ins = (replace(node.logical_inputs[0], shape=in_sh, logical_bytes=in_sh[0] * in_sh[1] * int(dtype_bytes(p_dt.value))), *node.logical_inputs[1:]) if node.logical_inputs else node.logical_inputs
            l_outs = (replace(node.logical_outputs[0], shape=out_sh, logical_bytes=out_sh[0] * out_sh[1] * int(dtype_bytes(p_dt.value))), *node.logical_outputs[1:]) if node.logical_outputs else node.logical_outputs
            return replace(node, logical_inputs=l_ins, logical_outputs=l_outs, ports=replace(node.ports, source_layout=in_lay, output_layout=out_lay, tensor_inputs=t_ins, tensor_outputs=t_outs))

        em.flush(customize=_spec_pcp_allgather)
        attn_ctrl_deps.append(NodeId(kv_pcp_ag.producer))
    return _MlaAttentionInputs(
        q_absorbed_3d, cache, idx_res, tuple(extra_attn_inputs), tuple(attn_ctrl_deps), incoming, tuple(dsa_kv_tails),
    )


def _mla_attention_spec(
    ctx: LayerBuildContext, geo: _MlaGeometry, inputs: _MlaAttentionInputs,
) -> AttentionKernelSpec:
    """Size the attention banks from the selected rows rather than the resident cache."""
    rctx, plan, qprof = ctx.replica_ctx, ctx.plan, geo.qprof
    mla_policy = rctx.scenario.stack_policy_bundle.mla
    attn_heads, idx_res = inputs.query.layout.shape[1], inputs.index
    seqs = tuple((q, eff_kv) for q, eff_kv in zip(rctx.q_lens, idx_res.effective_kv_lens, strict=True))
    a3_weighted_pool = geo.mqsmla and mla_policy.prefers_mqsmla_weighted_pool_fallback and plan.compressor_kind == CompressorKind.WEIGHTED_POOL and not geo.tq_mqsmla_active
    ori_bank = plan.window if (geo.mqsmla and not a3_weighted_pool) else 0
    page_counts = tuple(ceil(eff_kv / rctx.block_size) for _, eff_kv in seqs)
    attn_variant: _AttnVariant = "mqsmla_v41" if (geo.mqsmla and plan.compress_ratio > 0 and not a3_weighted_pool) else "paged_mla"
    cmp_bank = max((max(0, eff - min(seq, plan.window)) for eff, seq in zip(idx_res.effective_kv_lens, rctx.seq_lens, strict=True)), default=0) if (geo.mqsmla and plan.compress_ratio > 0 and not a3_weighted_pool) else 0
    eff_attn_fa_mode: MlaFaQuantMode = "none" if geo.uses_uncompressed_window else qprof.fa_quant_mode
    attn_head_dim = geo.kv_lora if (eff_attn_fa_mode == AttentionQuant.TURBOQUANT_SFA.value or (eff_attn_fa_mode == AttentionQuant.INT8_C8.value and (plan.mla_use_nope or not geo.has_indexer))) else geo.kv_latent_width
    packed_latent_mqa = plan.uses_latent_mqa and attn_head_dim == geo.kv_lora == geo.v_dim
    eff_qk_nope_dim = geo.kv_lora if packed_latent_mqa else geo.nope_dim
    eff_qk_rope_dim = 0 if packed_latent_mqa else (geo.rope_dim if plan.mla_do_rope else 0)
    return AttentionKernelSpec(
        variant=attn_variant, phase=geo.attn_phase, batch_size=len(seqs), query_tokens=geo.tokens,
        num_q_heads=attn_heads, num_kv_heads=1, return_lse=geo.merge_partials, head_dim=attn_head_dim, v_head_dim=geo.kv_lora,
        sequences=seqs, causal=not plan.noncausal_attention, window_size=0 if (geo.mqsmla and plan.compress_ratio > 0) else ori_bank,
        kv_layout=geo.attention_layout, kv_dtype=geo.attention_dtype, query_dtype=qprof.act_dtype,
        output_dtype=qprof.act_dtype, fa_quant_mode=eff_attn_fa_mode,
        mla=Slot.of(MlaParams(kv_lora_rank=geo.kv_lora, q_lora_rank=geo.q_lora, qk_nope_head_dim=eff_qk_nope_dim, qk_rope_head_dim=eff_qk_rope_dim, v_head_dim=geo.v_dim, absorbed=True)),
        paged=Slot.of(PagedAttentionParams(
            page_size=rctx.block_size, page_counts=page_counts, block_table_cols=max(page_counts, default=1),
            selected_tokens=Slot.of(geo.index_topk) if geo.has_indexer else EMPTY_SLOT,
            is_mqsmla_packed=geo.mqsmla and plan.compress_ratio > 0 and not a3_weighted_pool,
            ori_bank_tokens=ori_bank, cmp_bank_tokens=cmp_bank, cmp_ratio=max(1, plan.compress_ratio) if geo.mqsmla else 1,
            precompression_lengths=rctx.seq_lens if attn_variant == AttentionVariant.MQSMLA_V41.value else (),
        )),
    )


def _mla_tensor_view(geo: _MlaGeometry, attn_heads: int) -> Slot[AttentionTensorView]:
    """Declare the C8 FIA or mixed-quantized view of latent attention."""
    qprof = geo.qprof
    return (
        Slot.of(AttentionTensorView(
            query=Slot.of(TensorGeometry(PortName("q"), Slot.of(qprof.act_dtype), Slot.of((geo.tokens, attn_heads, geo.kv_lora)))),
            key=Slot.of(TensorGeometry(PortName("k"), Slot.of(DTypeCode.INT8), Slot.of((geo.tokens, 1, geo.kv_lora)))),
            value=Slot.of(TensorGeometry(PortName("v"), Slot.of(DTypeCode.INT8), Slot.of((geo.tokens, 1, geo.kv_lora)))),
            output=Slot.of(TensorGeometry(PortName("out"), Slot.of(qprof.act_dtype), Slot.of((geo.tokens, attn_heads, geo.kv_lora)))),
        ))
        if (not geo.has_indexer) and qprof.kv_dtype == DTypeCode.INT8
        else Slot.of(AttentionTensorView(
            query=Slot.of(TensorGeometry(PortName("q"), Slot.of(qprof.act_dtype), Slot.of((geo.tokens, attn_heads, geo.kv_lora)))),
            key=Slot.of(TensorGeometry(PortName("k"), Slot.of(DTypeCode.INT4), Slot.of((1, geo.kv_lora)))),
            output=Slot.of(TensorGeometry(PortName("out"), Slot.of(qprof.act_dtype), Slot.of((geo.tokens, attn_heads, geo.kv_lora)))),
        ))
        if geo.tq_mqsmla_active else EMPTY_SLOT
    )


def _local_sparse_pairs(
    ctx: LayerBuildContext, geo: _MlaGeometry, seqs: tuple[tuple[int, int], ...],
) -> Slot[int]:
    rctx, plan, qprof = ctx.replica_ctx, ctx.plan, geo.qprof
    dcp = rctx.scenario.parallel.dcp
    dcp_local_pairs: Slot[int] = EMPTY_SLOT
    if dcp > 1 and (not geo.mqsmla) and geo.has_indexer and not (plan.mla_use_nope and qprof.kv_dtype == DTypeCode.INT8):
        dcp_seqs = tuple((q, q + ceil(c / dcp) if q > 0 else 0) for q, c in seqs)
        dcp_local_pairs = Slot.of(sum(visible_sequence_pairs(q, c, causal=not plan.noncausal_attention, limit=geo.index_topk) for q, c in dcp_seqs))
    return dcp_local_pairs


def _bind_mla_attention(
    node: SsaOpSpec, em: MlaPassEmitter, geo: _MlaGeometry, inputs: _MlaAttentionInputs,
    attn_spec: AttentionKernelSpec, *, emit_a5_nope_smla: bool,
) -> SsaOpSpec:
    """Bind native attention and index contracts to the call being emitted."""
    ctx, cap_decl = em.ctx, em.capture
    rctx, plan, qprof = ctx.replica_ctx, ctx.plan, geo.qprof
    mla_policy = rctx.scenario.stack_policy_bundle.mla
    seqs, attn_heads = attn_spec.sequences, attn_spec.num_q_heads
    eff_attn_fa_mode, eff_qk_rope_dim = attn_spec.fa_quant_mode, attn_spec.mla.value.qk_rope_head_dim
    c8_fia_view = _mla_tensor_view(geo, attn_heads)
    dcp_local_pairs = _local_sparse_pairs(ctx, geo, seqs)
    idx_res, incoming, cache_reps = inputs.index, inputs.incoming, inputs.cache.cache_reps
    if incoming:
        node = attach_control_edges(node, incoming)
    attrs = replace(
        node.logical_attrs,
        kv_dtype=Slot.of(geo.attention_dtype),
        # Packed latent queries have no separate rotary operand. The
        # mixed-quant kernel still needs the rotated subspace width.
        qk_rope_head_dim=Slot.of(geo.rope_dim) if geo.tq_mqsmla_active else node.logical_attrs.qk_rope_head_dim,
        program_kind=Slot.of("indexed_attention") if geo.has_indexer else node.logical_attrs.program_kind,
        fa_quant_mode=Slot.of(eff_attn_fa_mode) if eff_attn_fa_mode != AttentionQuant.NONE.value else node.logical_attrs.fa_quant_mode,
        selection_index_read_bytes=Slot.of(idx_res.shared_topk_read_bytes) if idx_res.shared_topk_read_bytes > 0 else node.logical_attrs.selection_index_read_bytes,
    )
    ex_low = node.execution.lowering
    ex_attn = replace(
        node.execution.attention,
        sequences=tuple(SequenceLengthPair(q, c) for q, c in seqs),
        kv_heads=Slot.of(1),
        page_size=Slot.of(rctx.block_size),
        kv_lora_rank=Slot.of(geo.kv_lora),
        rotary_dim=Slot.of(eff_qk_rope_dim),
        cache_representations=cache_reps if cache_reps else node.execution.attention.cache_representations,
        compress_ratio=Slot.of(plan.compress_ratio) if (geo.mqsmla and plan.compress_ratio > 0) else node.execution.attention.compress_ratio,
        sel_topk=Slot.of(geo.index_topk) if geo.has_indexer else node.execution.attention.sel_topk,
        context_rows=Slot.of(sum(idx_res.effective_kv_lens)),
        attention_tensor_view=c8_fia_view if c8_fia_view.present else node.execution.attention.attention_tensor_view,
        sequences_include_query=Slot.of(False) if geo.has_indexer else node.execution.attention.sequences_include_query,
        local_pairs=dcp_local_pairs if dcp_local_pairs.present else node.execution.attention.local_pairs,
    )
    geoms = (*node.port_geometries, *idx_res.shared_read_geometries) if idx_res.shared_read_geometries else node.port_geometries
    ports = node.ports
    kdecl_slot = node.execution.kernels

    if geo.mqsmla and (not geo.tq_mqsmla_active) and (
        (geo.is_a5 and (inputs.cache.window_dtype == DTypeCode.FP8_E4M3 or (rctx.step.phase != StepKind.PREFILL.value and geo.attention_dtype in {DTypeCode.BF16, DTypeCode.FP16})))
        or (mla_policy.prefers_mqsmla_weighted_pool_fallback and geo.is_v41 and rctx.step.phase != StepKind.PREFILL.value and geo.attention_dtype in {DTypeCode.BF16, DTypeCode.FP16})
    ):
        has_gated_ring = any(lp.compressor_kind == CompressorKind.GATED_RING for lp in rctx.model.layer_plans)
        raw_provs = rctx.scenario.spec.env.installed_providers
        has_tilelang = is_set(raw_provs) and AttentionProvider.TILELANG in raw_provs
        is_a5_mqsmla = geo.is_a5 and has_gated_ring and inputs.cache.window_dtype == DTypeCode.FP8_E4M3 and inputs.cache.compressed_dtype == DTypeCode.FP4_E2M1
        if is_a5_mqsmla and has_tilelang:
            sym = SymbolName("tilelang_dsl.mixed_quant_sparse_flash_mla")
        elif is_a5_mqsmla and attn_heads >= 64 and attn_heads % 16 == 0:
            sym = SymbolName(cann_symbols.MixedQuantSparseFlashMla)
        else:
            sym = SymbolName(cann_symbols.SparseFlashMla)
        attrs = replace(attrs, native_kind=Slot.of(sym))
        # The schema stays stable across adapter-specific device kernels.
        kernel = ex_low.kernel
        if sym.value == cann_symbols.SparseFlashMla:
            kernel = Slot.of(SymbolName(rctx.scenario.stack_profile.sparse_flash_mla_kernel))
        ex_low = replace(ex_low, native_kind=Slot.of(sym), kernel=kernel)
        ex_attn = replace(ex_attn, attention_contract=Slot.of(NativeAttentionContract(abi=sym, geometry=attn_spec)))
    elif geo.mqsmla and (not geo.tq_mqsmla_active):
        fia_var: Literal["mla_prefill", "mla_decode"] = "mla_prefill" if rctx.step.phase == StepKind.PREFILL.value else "mla_decode"
        pcp_d, dcp_d = rctx.scenario.parallel.pcp, rctx.scenario.parallel.dcp
        fia_seqs = tuple((q, max(q, c)) for q, c in seqs)
        fia_cp: Slot[ContextParallelParams] = EMPTY_SLOT
        if pcp_d > 1 or dcp_d > 1:
            cp_m: Literal["hybrid_pcp_dcp", "pcp_ring", "dcp_gather"] = "hybrid_pcp_dcp" if pcp_d > 1 and dcp_d > 1 else ("pcp_ring" if pcp_d > 1 else "dcp_gather")
            fia_cp = Slot.of(ContextParallelParams(pcp_d, dcp_d, cp_mode=cp_m, pcp_rank_q_lens=tuple(qn for qn, _ in fia_seqs) if pcp_d > 1 else (), pcp_rank_kv_lens=tuple(cn for _, cn in fia_seqs) if pcp_d > 1 else (), dcp_local_kv_heads=1 if dcp_d > 1 else 0))
        fia_spec = replace(attn_spec, variant=fia_var, sequences=fia_seqs, kv_layout="PACKED_LATENT", paged=EMPTY_SLOT, cp=fia_cp)
        ex_attn = replace(ex_attn, kv_lens=tuple(c for _, c in seqs), attention_contract=Slot.of(NativeAttentionContract(abi=SymbolName(cann_symbols.FusedInferAttentionScore), geometry=fia_spec)))
    elif (not geo.mqsmla) and geo.has_indexer:
        idx_geom = AttentionIndexGeometry(
            query_rows=Slot.of(geo.tokens), logical_heads=Slot.of(attn_heads), physical_heads=Slot.of(attn_heads),
            head_dim=Slot.of(geo.kv_lora), context_partitions=Slot.of(max(1, rctx.scenario.parallel.dcp)),
            top_k=Slot.of(geo.index_topk), kv_lengths=tuple(c for _, c in seqs),
        )
        if emit_a5_nope_smla:
            sym = SymbolName(cann_symbols.SparseFlashMla)
            attrs = replace(attrs, native_kind=Slot.of(sym))
            ex_low = replace(ex_low, native_kind=Slot.of(sym))
            ex_attn = replace(ex_attn, indexed_attention_geometry=Slot.of(idx_geom))
        elif plan.mla_use_nope and qprof.kv_dtype == DTypeCode.INT8:
            sym = SymbolName(cann_symbols.KvQuantSparseFlashAttentionVllm)
            sfa_contract = Slot.of(NativeAttentionContract(
                abi=SymbolName("KvQuantSparseFlashAttentionVllm"),
                geometry=AttentionKernelSpec(
                    variant="mla_decode", phase="prefill" if rctx.step.phase == StepKind.PREFILL.value else "decode",
                    batch_size=max(1, len(seqs)), query_tokens=geo.tokens, num_q_heads=attn_heads, num_kv_heads=1,
                    head_dim=geo.kv_lora, v_head_dim=geo.kv_lora, sequences=seqs, causal=not plan.noncausal_attention,
                    return_lse=True, kv_layout="PA_BBND", kv_dtype=DTypeCode.INT8,
                    query_dtype=qprof.act_dtype, output_dtype=qprof.act_dtype, fa_quant_mode="int8_c8",
                    mla=Slot.of(MlaParams(geo.kv_lora, q_lora_rank=plan.q_lora_rank, qk_nope_head_dim=plan.qk_nope_head_dim or 128, qk_rope_head_dim=0, v_head_dim=geo.kv_lora, head_padding_to=attn_heads)),
                    paged=Slot.of(PagedAttentionParams(page_size=rctx.block_size, selected_tokens=Slot.of(geo.index_topk))),
                ),
            ))
            attrs = replace(attrs, native_kind=Slot.of(sym))
            ex_low = replace(ex_low, native_kind=Slot.of(sym), kernel=Slot.of(SymbolName("npu_kv_quant_sparse_flash_attention_vllm")))
            ex_attn = replace(ex_attn, attention_contract=sfa_contract, paired_sfa=Slot.of(idx_geom), indexed_attention_geometry=Slot.of(idx_geom), sequences_include_query=Slot.of(False))
        elif (not plan.mla_use_nope) and qprof.kv_dtype == DTypeCode.INT8 and plan.mla_do_rope and geo.rope_dim > 0:
            ex_attn = replace(ex_attn, indexed_attention_geometry=Slot.of(idx_geom))
        elif geo.is_a5 and plan.qk_rope_head_dim > 0 and qprof.kv_dtype in {DTypeCode.FP8_E4M3, DTypeCode.FP8_E5M2}:
            sym = SymbolName(cann_symbols.KvQuantSparseFlashAttentionVllm)
            fp8_sfa_contract = Slot.of(NativeAttentionContract(
                abi=SymbolName("KvQuantSparseFlashAttentionVllm"),
                geometry=AttentionKernelSpec(
                    variant="mla_decode" if rctx.step.phase != StepKind.PREFILL.value else "paged_mla",
                    phase="prefill" if rctx.step.phase == StepKind.PREFILL.value else "decode",
                    batch_size=max(1, len(seqs)), query_tokens=geo.tokens, num_q_heads=attn_heads, num_kv_heads=1,
                    head_dim=geo.kv_lora + geo.rope_dim, v_head_dim=geo.kv_lora, sequences=seqs,
                    causal=not plan.noncausal_attention, return_lse=True, kv_layout="PA_BBND",
                    kv_dtype=qprof.kv_dtype, query_dtype=qprof.act_dtype, output_dtype=qprof.act_dtype, fa_quant_mode="fp8",
                    mla=Slot.of(MlaParams(geo.kv_lora, q_lora_rank=plan.q_lora_rank, qk_nope_head_dim=plan.qk_nope_head_dim or 128, qk_rope_head_dim=geo.rope_dim, v_head_dim=geo.kv_lora, head_padding_to=attn_heads)),
                    paged=Slot.of(PagedAttentionParams(page_size=rctx.block_size, selected_tokens=Slot.of(geo.index_topk))),
                ),
            ))
            attrs = replace(attrs, native_kind=Slot.of(sym))
            ex_low = replace(ex_low, native_kind=Slot.of(sym), kernel=Slot.of(SymbolName("npu_kv_quant_sparse_flash_attention_vllm")))
            ex_attn = replace(ex_attn, attention_contract=fp8_sfa_contract, indexed_attention_geometry=Slot.of(idx_geom))
        elif qprof.kv_dtype in {DTypeCode.BF16, DTypeCode.FP16} and (geo.is_a3 or geo.is_a5):
            sym = SymbolName(cann_symbols.SparseFlashAttentionVllm)
            kdecl = replace(kdecl_slot.value if kdecl_slot.present else KernelExecutionDeclarations(), paired_float_sfa=Slot.of(True))
            attrs = replace(attrs, native_kind=Slot.of(sym))
            ex_low = replace(ex_low, native_kind=Slot.of(sym))
            ex_attn = replace(ex_attn, paired_sfa=Slot.of(idx_geom), indexed_attention_geometry=Slot.of(idx_geom))
            kdecl_slot = Slot.of(kdecl)

    specialized = replace(
        node, logical_attrs=attrs, ports=ports, port_geometries=geoms,
        capture=cap_decl if cap_decl.present else node.capture,
        execution=replace(node.execution, lowering=ex_low, attention=ex_attn, kernels=kdecl_slot),
    )
    return specialized


def _emit_mla_attention(
    em: MlaPassEmitter, geo: _MlaGeometry, inputs: _MlaAttentionInputs, explain: ExplainAccumulator,
) -> TensorValue:
    """Emit a single attention consumer, merging DCP partials when required."""
    ctx, builder, cap_decl = em.ctx, em.builder, em.capture
    rctx, plan, qprof = ctx.replica_ctx, ctx.plan, geo.qprof
    mla_policy = rctx.scenario.stack_policy_bundle.mla
    idx_res, cache, q_absorbed_3d = inputs.index, inputs.cache, inputs.query
    kv_stored, cmp_kv_val, kv_read_geoms = cache.kv_stored, cache.cmp_kv_val, cache.kv_read_geoms
    if _is_sharedkv_qualified(
        ctx, qprof=qprof, eff_attn_kv_dtype=geo.attention_dtype, local_q_heads=geo.local_q_heads,
        kv_lora=geo.kv_lora, v_dim=geo.v_dim, mqsmla=geo.mqsmla, tq_mqsmla_active=geo.tq_mqsmla_active,
        has_indexer=geo.has_indexer, index_topk=geo.index_topk, cmp_kv_val=cmp_kv_val, topk_indices=idx_res.topk_indices,
    ):
        return _emit_sharedkv_attention(
            em, ctx, q_absorbed_3d=q_absorbed_3d, ori_kv_val=kv_stored, cmp_kv_val=cmp_kv_val,
            topk_indices=idx_res.topk_indices, kv_read_geoms=kv_read_geoms, cache_reps=cache.cache_reps,
            attn_ctrl_deps=inputs.controls,
        )

    attn_spec = _mla_attention_spec(ctx, geo, inputs)
    seqs = attn_spec.sequences
    extra_attn_inputs = list(inputs.extra)
    if idx_res.topk_indices is not None:
        extra_attn_inputs.append((PortName("topk_indices"), idx_res.topk_indices))
        if geo.is_a5 and idx_res.topk_lengths.present:
            extra_attn_inputs.append((PortName("topk_lengths"), idx_res.topk_lengths.value))

    emit_a5_nope_smla = bool(plan.qk_rope_head_dim == 0 and geo.has_indexer and mla_policy.supports_nope_smla_metadata and qprof.kv_dtype == DTypeCode.BF16)
    if emit_a5_nope_smla:
        batch_sz = max(1, len(seqs))
        meta_call = NativeCallDeclaration(
            abi_id=Slot.of("SparseFlashMlaMetadata"), implementation=Slot.of("cann_sparse_flash_mla_metadata"),
            batch=Slot.of(batch_sz), query_rows=Slot.of(geo.tokens), kv_rows=Slot.of(max((c for _, c in seqs), default=1)),
            inputs=(TensorGeometry(PortName("cu_seqlens_q"), Slot.of(DTypeCode.INT32), Slot.of((batch_sz + 1,))), TensorGeometry(PortName("seqused_ori_kv"), Slot.of(DTypeCode.INT32), Slot.of((batch_sz,))), TensorGeometry(PortName("ori_topk_length"), Slot.of(DTypeCode.INT32), Slot.of((geo.tokens,)))),
            outputs=(TensorGeometry(PortName("metadata"), Slot.of(DTypeCode.INT32), Slot.of((128,)), storage_bytes=Slot.of(512)),),
        )
        meta_deps = (NodeId(idx_res.topk_indices.producer),) if idx_res.topk_indices is not None else ()
        (meta_val,) = builder.attention_metadata(
            (), metadata_call=meta_call, heads=geo.local_q_heads, head_dim=geo.kv_lora, sel_topk=geo.index_topk,
            sequences=tuple(SequenceLengthPair(q, c) for q, c in seqs),
            schedule=Slot.of(parse_metadata_schedule("in_forward")),
            batch_query_grid=True, extra_deps=meta_deps, name="attn.ai_cpu_meta_SparseFlashMlaMetadata",
        )
        em.flush()
        extra_attn_inputs.append((PortName("metadata"), meta_val))

    attention_values: TensorValue | tuple[TensorValue, TensorValue] | tuple[TensorValue, TensorValue, TensorValue]
    if geo.merge_partials and geo.has_indexer and not qprof.is_turboquant:
        attention_values = builder.sparse_attention_partials(
            q_absorbed_3d, kv_stored, spec=attn_spec, extra_inputs=tuple(extra_attn_inputs),
            port_geometries=kv_read_geoms, control_deps=inputs.controls, name="attn", capture=cap_decl,
        )
    else:
        attention_values = builder.attention(
            q_absorbed_3d, kv_stored, kind="mla", return_lse=geo.merge_partials,
            v_head_dim=geo.kv_lora, kv_layout=geo.attention_layout,
            attention_spec=Slot.of(attn_spec), extra_inputs=tuple(extra_attn_inputs), port_geometries=kv_read_geoms,
            control_deps=inputs.controls, name="attn", accepts_strided=True, capture=cap_decl,
        )

    em.flush(customize=lambda node: _bind_mla_attention(
        node, em, geo, inputs, attn_spec, emit_a5_nope_smla=emit_a5_nope_smla,
    ))
    if isinstance(attention_values, tuple):
        assert geo.cp.present
        exchange_nodes, attn_out_3d = emit_dcp_output_exchange_and_lse_merge(
            attention_values[0], lse=attention_values[1],
            softmax_sum=Slot.of(attention_values[2]) if len(attention_values) == 3 else EMPTY_SLOT,
            cp_plan=geo.cp.value, local_heads=geo.local_q_heads,
            layer_idx=ctx.layer_idx, prefix=ctx.prefix, stage=ctx.stage, role=rctx.role,
            requests=rctx.request_ids, replica=rctx.replica, capture_intent=rctx.capture_intent,
            capture=cap_decl, explain=explain,
        )
        for exchanged in exchange_nodes:
            em.append_external(exchanged)
    else:
        attn_out_3d = attention_values
    return attn_out_3d


def build_mla_attention_layer(
    ctx: LayerBuildContext,
    hidden_in: TensorValue,
    explain: ExplainAccumulator,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Build one canonical MLA, DSA, MQSMLA or TurboQuant layer."""
    geo = _resolve_mla_geometry(ctx)
    rctx, plan, qprof = ctx.replica_ctx, ctx.plan, geo.qprof
    tp = rctx.scenario.parallel.tp
    cap_decl = build_capture_declaration(rctx.step, geo.tokens, ctx.layer_idx)
    builder = _mla_builder(ctx)
    em = MlaPassEmitter(builder, ctx, cap_decl)
    incoming = emit_shared_cache_imports(em) if geo.is_v41 and rctx.role != ExecutionRole.DRAFT.value else ()
    factorized = plan.o_groups > 0 and plan.o_lora_rank > 0
    output_quant = resolve_mla_linear_quant_profile(rctx, plan, qprof, "mla.o_b" if factorized else "mla.o")
    o_width = max(1, plan.o_groups // tp) * plan.o_lora_rank if factorized else geo.local_q_heads * geo.v_dim
    o_shape = (rctx.model.hidden_size, o_width)
    weight_nodes, gathered = prepare_pcp_output_weight(
        ctx, hidden_in, weight_shape=o_shape,
        weight_dtype=output_quant.weight_dtype if use_explicit_quant_gemm(output_quant) else rctx.act_dtype,
        capture=cap_decl, explain=explain,
    )
    for weight_node in weight_nodes:
        em.append_external(weight_node)
    output_weight = Slot.of(builder.reshape(gathered.value, o_shape)) if gathered.present else EMPTY_SLOT
    normed = hidden_in
    if not ctx.attention_input_normalized:
        normed = emit_scalar_norm(make_norm_context(builder, ctx, explain), hidden_in, stem="norm1", prefix=ctx.prefix, residual=None, role="attention")
        em.flush()

    projections = (
        _fused_mla_projections(em, geo, normed)
        if geo.fused_prolog else _decomposed_mla_projections(em, geo, normed)
    )
    inputs = _exchange_mla_inputs(em, geo, projections, normed, incoming, explain)
    attn_out_3d = _emit_mla_attention(em, geo, inputs, explain)
    attn_final = _emit_output_epilog(
        em, ctx, normed=normed, attn_out_3d=attn_out_3d, qprof=qprof,
        local_q_heads=geo.local_q_heads, kv_lora=geo.kv_lora, v_dim=geo.v_dim, mqsmla=geo.mqsmla,
        dsa_kv_tails=inputs.dsa_kv_tails, output_quant=output_quant, output_weight=output_weight,
    )

    attn_op_id = f"{ctx.prefix}.attn"
    explain.add_node(
        f"op:{attn_op_id}", "logical_op", f"L{ctx.layer_idx} MLA paged attention",
        (("prolog_mode", geo.prolog_mode), ("pool_blocks", str(rctx.kv_pool_num_blocks)), ("active_kv_tokens", str(sum(inputs.index.effective_kv_lens))), ("has_dsa_indexer", str(geo.has_indexer)), ("is_mqsmla", str(geo.mqsmla)), ("is_turboquant", str(qprof.is_turboquant)), ("fa_quant_mode", qprof.fa_quant_mode)),
    )
    explain.link("policy:block_geometry", f"op:{attn_op_id}", "binds_paged_kv_geometry")
    explain.link("policy:parallel", f"op:{attn_op_id}", "shards_heads")
    if geo.fused_prolog:
        prolog_op_id = f"{ctx.prefix}.mla_prolog.native"
        explain.add_node(f"op:{prolog_op_id}", "logical_op", f"L{ctx.layer_idx} fused {geo.prolog_mode}", (("prolog_mode", geo.prolog_mode), ("kv_dtype", qprof.kv_dtype.value)))
        explain.link("policy:block_geometry", f"op:{prolog_op_id}", "binds_4d_prolog_abi")
    aux = emit_auxiliary_capture(ctx, hidden_in, explain)
    return (*aux, *em.nodes), attn_final


__all__ = (
    "build_mla_attention_layer", "emit_attention_input_norm", "is_mqsmla_plan",
    "resolve_effective_kv_lens", "resolve_mla_prolog_mode", "resolve_mla_quant_profile",
)
