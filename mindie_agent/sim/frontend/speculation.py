# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Speculative acceptance, draft decoder blocks and proposal heads.

[Role] Lower serial and block drafts from a verified speculation plan. Export
  the planning and transaction entry points used by the target decoder.
[Invariants] Draft caches advance once per writer. Sequence shards stay local
  through residual and FFN computation and join before sampling.
[Timeouts & Locks] In-memory construction only.
[Side-Effect Policy] Append to the caller's SSA builder and explain accumulator.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil
from typing import Literal

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.catalog.draft import (
    draft_quant,
)
from mindie_agent.sim.catalog.weight_terms import vocab_parallel_rows
from mindie_agent.sim.ir.bindings import BufferName, DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import AxisName, OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_linkage import RoutingRealizationContract
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    MlaParams,
    MoeDispatchKernelSpec,
    MoeRoutingKernelSpec,
    PagedAttentionParams,
    SparseIndexerKernelSpec,
    vector_cast,
)
from mindie_agent.sim.ir.logical_graph import (
    LogicalOpNode,
    PortFourLayerGeometry,
    StateHandleId,
    TensorSpec,
)
from mindie_agent.sim.ir.op_contracts import (
    AttentionTensorView,
    KvPortGeometry,
    OpPortContract,
    OpShardingContract,
    PhysicalCaptureDeclaration,
    SequenceLengthPair,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    AttentionIndexGeometry,
    DeclarationSource,
    LogicalOpAttributes,
    NativeCallDeclaration,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_enums import FaQuantMode, StateObligationPlane
from mindie_agent.sim.ir.op_execution_contracts import (
    NativeAttentionContract,
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
    OpMemoryContract,
    OpPointwiseContract,
    OpSpeculationContract,
    OpTokenWorkContract,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    KernelExecutionDeclarations,
    LogicalAbiDeclaration,
    MatrixExecutionDeclaration,
)
from mindie_agent.sim.ir.op_semantics import (
    ReductionOrderKind,
    ReductionTreeSpec,
    RoundingMode,
    SaturationMode,
    SpeculationSamplingSemantics,
    VectorTermBinding,
)
from mindie_agent.sim.ir.tensor_geometry import (
    paged_kv_four_layer_geometry,
    rotary_sincos_four_layer_geometry,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.sharding.local_tp import resolve_vocab_parallel_plan
from mindie_agent.sim.prediction.ssa_builder import (
    LogicalGraphBuilder,
    SsaNodeContractSpec,
    SsaOpSpec,
)
from mindie_agent.sim.resolve.contracts import DraftMc2Context
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model_types import (
    ContextProjectionMode,
    DraftExecutionMode,
    DraftInputMode,
    DraftKind,
    DraftSpec,
    LayerPlan,
    MlaVariant,
    RouterMode,
)
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue
from mindie_agent.sim.schema.workload import (
    IterationPlan,
    RequestView,
)
from mindie_agent.sim.spec.overrides import is_set

from .attn_gqa import (
    _attn_quant_from_qspec,
    _attn_quant_from_token,
    _AttnLinearQuant,
    _build_attn_quant_contract,
)
from .attn_mla import build_mla_attention_layer
from .attn_mla_indexer import emit_mtp_keypool
from .common import (
    ExplainAccumulator,
    LayerBuildContext,
    ReplicaBuildContext,
    make_op_family,
    replica_padded_tokens,
    resolve_dtype_code,
    tensor_bytes,
)
from .ffn_moe import FfnBoundary, build_ffn_layer, emit_unfused_gating, requires_unfused_gating
from .ffn_moe_comm import SinglePassFfnEmitter, resolve_router_dtypes
from .ffn_quant import _plan_from_qspec
from .modes import (
    AttentionQuant,
    AttentionVariant,
    CommKind,
    CommStage,
    OpKind,
    SpeculationMode,
    StepKind,
)
from .norm_residual import _slice_realization, emit_scalar_norm, make_norm_context
from .quantization import (
    ActivationQuant,
    Projection,
    ProjectionRole,
    QuantSource,
    match_curated_quant_spec,
)
from .speculation_cache import (
    MX_GROUP_SIZE,
    MX_SCALE_PACK,
    DraftMlaWriter,
    DraftPassEmitter,
    advance_mla_cache,
    draft_buffer_view,
    draft_mla_pool_blocks,
    draft_mla_writer,
    draft_mx_key_scale_scatter,
    draft_mx_kv_inputs,
    emit_context_bank,
    emit_draft_mla_kv_store,
    emit_draft_mla_prolog_native,
    resolve_draft_gqa_kv_quant,
    shared_mx_block,
    store_fused_gqa_rows,
)
from .speculation_verify import (
    KdaStateGeometry,
    SpeculationArchetype,
    SpeculativeExecutionPlan,
    align_verify_capture_bucket,
    build_draft_capture_declaration,
    build_synthetic_eagle3_gqa_draft,
    cap_draft_context_len,
    emit_conv_with_verify_transaction,
    emit_kda_commits,
    emit_kv_cache_with_verify_transaction,
    emit_recurrent_with_verify_transaction,
    kda_record_bytes,
    kda_state_geometry,
    resolve_acceptance_length,
    resolve_effective_draft_spec,
    resolve_speculation_plan,
    should_emit_kv_verify_transaction,
    should_emit_verify_rollback,
    verify_block_table_bytes,
)
from .spmd import (
    SpmdPlan,
    emit_draft_proposal_return,
    emit_draft_tp_collective,
    emit_moe_tp_shard,
    pack_hidden_states,
    plan_spmd_sharding,
)
from .step_boundary import _runtime_with_scoped_vocab_tp, emit_vocab_embedding

_FUSED_EH_NORM_KERNEL = "_fused_eh_norm_kernel"
_FUSED_EH_NORM_SOURCE = DeclarationSource("vllm_ascend/ops/triton/linearnorm/fused_eh_norm.py:fused_eh_norm")


def _rms_ssa_terms(prefix: str, src: str, gamma: str, shape: tuple[int, ...], eps: float) -> tuple[VectorTermBinding, ...]:
    fp32, width, rows = DTypeCode.FP32, shape[-1], shape[:-1]
    tree = ReductionTreeSpec((-1,), ReductionOrderKind.FIXED_TILE_TREE, width, fp32, RoundingMode.RNE, SaturationMode.IEEE_OVERFLOW)
    sq, sm, mn, ad, inv, bcast, sc = (f"{prefix}_{s}" for s in ("sq", "sum", "mean", "eps", "inv", "bcast", "sc"))
    return (
        VectorTermBinding(sq, "binary", "mul", (src, src), shape, fp32),
        VectorTermBinding(sm, "reduce", "sum", (sq,), shape, fp32, reduction=Slot.of(tree)),
        VectorTermBinding(mn, "binary", "mul", (sm, 1.0 / max(1, width)), rows, fp32),
        VectorTermBinding(ad, "binary", "add", (mn, eps), rows, fp32),
        VectorTermBinding(inv, "unary", "rsqrt", (ad,), rows, fp32),
        VectorTermBinding(bcast, "broadcast", "expand", (inv,), shape, fp32),
        VectorTermBinding(sc, "binary", "mul", (src, bcast), shape, fp32),
        VectorTermBinding(prefix, "binary", "mul", (sc, gamma), shape, fp32),
    )


def _draft_checkpoint_context(ctx: ReplicaBuildContext, draft: DraftSpec) -> ReplicaBuildContext:
    """Resolve the draft's own checkpoint overrides once for all proposal steps."""
    if draft.kind != DraftKind.MTP or draft.independent_context:
        return ctx
    model, opt = ctx.model, ctx.scenario.spec.opt
    pinned = model.quant.present and any(key == QuantSource.CHECKPOINT for key, _ in model.quant.value.source)
    if is_set(opt.quant_spec):
        model = replace(model, quant=Slot.of(opt.quant_spec))
    elif is_set(opt.quant) and not pinned:
        curated = match_curated_quant_spec(
            model.name, ctx.scenario.quant.quant_method, Projection.FFN,
            hw_family=ctx.scenario.stack_policy_bundle.moe.hardware_tier_id,
        )
        if curated.present:
            model = replace(model, quant=curated)
    if not model.quant.present:
        return ctx
    return replace(ctx, model=replace(model, quant=Slot.of(draft_quant(model, draft))))


def _draft_projection_quant(
    ctx: ReplicaBuildContext, draft: DraftSpec, layer: LayerPlan, category: ProjectionRole, dtype: DTypeCode,
) -> _AttnLinearQuant:
    """Use the draft checkpoint and the projection's own exclusion, including FLOAT."""
    policy = ctx.scenario.stack_policy_bundle.quant_cache
    if draft.kind != DraftKind.MTP or draft.independent_context or not ctx.model.quant.present:
        return _attn_quant_from_token(dtype.value, act_dtype=dtype, qc=policy)
    return _attn_quant_from_qspec(
        ctx.model.quant.value, layer, category=category, act_dtype=dtype, qc=policy,
    )


def _uses_quantized_draft_moe(
    ctx: ReplicaBuildContext, draft: DraftSpec, layer: LayerPlan,
) -> bool:
    if (draft.kind != DraftKind.MTP and not shared_mx_block(ctx, draft, layer)) or draft.independent_context or not ctx.model.quant.present:
        return False
    if not layer.uses_moe:
        return False
    routed = _plan_from_qspec(
        ctx.model.quant.value, layer, ProjectionRole.ROUTED_EXPERT.value,
        act_dtype=ctx.act_dtype, moe_policy=ctx.scenario.stack_policy_bundle.moe,
    )
    return routed.act_quant_kind != ActivationQuant.NONE.value


def _draft_linear(
    em: DraftPassEmitter,
    x: TensorValue,
    *,
    out_dim: int,
    in_dim: int,
    qmode: _AttnLinearQuant,
    act_dtype: DTypeCode,
    name: str,
    cap_decl: Slot[PhysicalCaptureDeclaration],
) -> TensorValue:
    b = em.builder
    if qmode.act_quant_kind == ActivationQuant.NONE.value:
        out = b.matmul(x, weight_shape=(out_dim, in_dim), transpose_b=True, name=name, capture=cap_decl)
        em.flush()
        return out
    pair = (
        b.dynamic_mx_quant(
            x, dtype=qmode.quant_act_dtype, scale_dtype=qmode.act_scale_dtype.value,
            name=f"{name}_mx_quant", group=MX_GROUP_SIZE, pack=MX_SCALE_PACK,
        )
        if qmode.act_quant_kind == ActivationQuant.DYNAMIC_MX_QUANT.value else
        b.dynamic_quant(
            x, dtype=qmode.quant_act_dtype, scale_dtype=qmode.act_scale_dtype.value, name=f"{name}_act_quant",
        )
    )
    em.flush(customize=lambda n: replace(n, capture=cap_decl))
    out = b.matmul(
        pair.payload, weight_shape=(out_dim, in_dim), transpose_b=True,
        weight_dtype=Slot.of(qmode.weight_dtype), compute_dtype=Slot.of(qmode.quant_act_dtype),
        output_dtype=Slot.of(act_dtype), name=name, capture=cap_decl,
    )
    quant = _build_attn_quant_contract(qmode, act_dtype, x.layout.shape[0], out_dim)
    if qmode.act_quant_kind == ActivationQuant.DYNAMIC_MX_QUANT.value:
        quant = replace(quant, activation_group_size=Slot.of(MX_GROUP_SIZE))
    em.flush(customize=lambda n: replace(
        n, quant=quant, logical_attrs=replace(n.logical_attrs, weight_dtype=Slot.of(qmode.weight_dtype)),
    ))
    return out


def _emit_draft_swiglu(
    em: DraftPassEmitter, gate_up: TensorValue, local_inter: int, *,
    name: str, capture: Slot[PhysicalCaptureDeclaration],
) -> TensorValue:
    native = NativeCallDeclaration(native_kinds=("aclnnSwiGlu",), outputs=(TensorGeometry(PortName("out"), Slot.of(gate_up.dtype), Slot.of((gate_up.layout.shape[0], local_inter))),))
    out = em.builder.native_vector(((PortName("x"), gate_up),), family=make_op_family("swiglu"), native_call=Slot.of(native), name=name, capture=capture)[0]
    em.flush()
    return out


def _finalize_fused_eh_norm_node(node: SsaOpSpec, out_shape: tuple[int, int]) -> SsaOpSpec:
    sym = SymbolName(_FUSED_EH_NORM_KERNEL)
    out_layout = TensorLayoutDeclaration(shape=Slot.of(out_shape), storage_shape=Slot.of(out_shape))
    ports = replace(node.ports, output_layout=Slot.of(out_layout))
    native_call = NativeCallDeclaration(
        abi_id=Slot.of(_FUSED_EH_NORM_KERNEL), source=Slot.of(_FUSED_EH_NORM_SOURCE),
        inputs=ports.tensor_inputs, outputs=ports.tensor_outputs, native_kinds=(_FUSED_EH_NORM_KERNEL,),
    )
    return replace(
        node,
        ports=ports,
        execution=replace(
            node.execution,
            lowering=OpLoweringContract(
                native_kind=Slot.of(sym), implementation=Slot.of(_FUSED_EH_NORM_KERNEL),
                native_kinds=(sym,), native_source=Slot.of(_FUSED_EH_NORM_SOURCE),
                native_call=Slot.of(native_call), native_implementation=Slot.of(native_call),
            ),
            pointwise=OpPointwiseContract(norm_type=Slot.of("rmsnorm"), reduction_width=Slot.of(out_shape[1] // 2)),
        ),
    )


def _emit_fused_eh_norm_node(
    em: DraftPassEmitter, emb_val: TensorValue, hid_val: TensorValue, *,
    rows: int, hidden: int, dtype: DTypeCode, eps: float, cap_decl: Slot[PhysicalCaptureDeclaration],
) -> TensorValue:
    b = em.builder
    row_shape, out_shape, w_shape, pos_shape = (rows, hidden), (rows, 2 * hidden), (hidden,), (rows,)
    pos_in, ew_in, hw_in = b.input("pos_ptr", pos_shape, DTypeCode.INT32), b.input("enorm_w_ptr", w_shape, dtype), b.input("hnorm_w_ptr", w_shape, dtype)
    terms = (
        vector_cast("embeds32", "embeds_ptr", row_shape, dtype, DTypeCode.FP32),
        vector_cast("prev32", "prev_ptr", row_shape, dtype, DTypeCode.FP32),
        vector_cast("enorm_w32", "enorm_w_ptr", w_shape, dtype, DTypeCode.FP32),
        vector_cast("hnorm_w32", "hnorm_w_ptr", w_shape, dtype, DTypeCode.FP32),
        VectorTermBinding("pos_zero", "compare", "eq", ("pos_ptr", 0), pos_shape, DTypeCode.INT32, result_dtype=Slot.of(DTypeCode.BOOL)),
        VectorTermBinding("pos_mask", "broadcast", "expand", ("pos_zero",), row_shape, DTypeCode.BOOL),
        VectorTermBinding("embeds_masked", "select", "where", ("pos_mask", 0.0, "embeds32"), row_shape, DTypeCode.FP32),
        *_rms_ssa_terms("enorm", "embeds_masked", "enorm_w32", row_shape, eps),
        *_rms_ssa_terms("hnorm", "prev32", "hnorm_w32", row_shape, eps),
        vector_cast("enorm_out", "enorm", row_shape, DTypeCode.FP32, dtype),
        vector_cast("hnorm_out", "hnorm", row_shape, DTypeCode.FP32, dtype),
        VectorTermBinding("out_ptr", "indexed_move", "pad", ("enorm_out", "hnorm_out"), row_shape, dtype, result_shape=Slot.of(out_shape)),
    )
    val = b.vector_ssa(
        terms, ((PortName("pos_ptr"), pos_in), (PortName("embeds_ptr"), emb_val), (PortName("prev_ptr"), hid_val), (PortName("enorm_w_ptr"), ew_in), (PortName("hnorm_w_ptr"), hw_in)),
        output_bindings=((PortName("out_ptr"), PortName("out_ptr")),), independent_rows=rows, family=make_op_family("rmsnorm"), name="eh_norm", capture=cap_decl,
    )
    em.flush(customize=lambda n: _finalize_fused_eh_norm_node(n, out_shape))
    return val


def _emit_draft_embedding(
    builder: LogicalGraphBuilder, *, name: str, ready: tuple[NodeId, ...], tokens: int,
    width: int, vocab: int, dtype: DTypeCode, capture: Slot[PhysicalCaptureDeclaration],
) -> TensorValue:
    """Gather one feature row per token ID, including the parallel block head."""
    ids = builder.input(f"{name}_ids", (tokens,), DTypeCode.INT64)
    out = TensorGeometry(PortName("out"), Slot.of(dtype), Slot.of((tokens, width)))
    value, = builder.native_vector(
        ((PortName("input_ids"), ids),), family=make_op_family("embedding"),
        native_call=Slot.of(NativeCallDeclaration(outputs=(out,))),
        extra_deps=ready, name=name, capture=capture,
    )
    builder.configure_node(value, SsaNodeContractSpec(
        logical_attrs=Slot.of(LogicalOpAttributes(
            linear_role=Slot.of(OpFamilyId("embedding")), num_tokens=Slot.of(tokens),
            vocab_size=Slot.of(vocab), hidden_size=Slot.of(width),
        )),
        token_work=Slot.of(OpTokenWorkContract(
            embedding_role=Slot.of("vocab"), vocab_size=Slot.of(vocab), expected_rows=Slot.of(float(tokens)),
        )),
    ))
    return value


def _emit_draft_feature_head(
    ctx: ReplicaBuildContext, draft: DraftSpec, plan: SpeculativeExecutionPlan, *,
    call_id: str, step_idx: int, draft_tokens: int, draft_dtype: DTypeCode, prev_dep: NodeId,
    prev_hidden: TensorValue | None, cap_decl: Slot[PhysicalCaptureDeclaration], explain: ExplainAccumulator,
    versions: list[int],
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Emit MTP hidden/embed head, EAGLE/EAGLE3 ``fc`` fusion, or DFlash/DSpark context-KV prefix."""
    d_hidden, target_hidden, tp = draft.hidden_size or ctx.model.hidden_size, draft.target_hidden_size or ctx.model.hidden_size, ctx.scenario.parallel.tp
    eps = Slot.of(ctx.model.norm_eps)
    b = LogicalGraphBuilder(prefix=call_id, layer_idx=-1, role="draft", stage=ctx.stage, requests=ctx.request_ids, replica=ctx.replica, capture_intent=Slot.of(plan.draft_capture_intent))
    em = DraftPassEmitter(b, stage=ctx.stage, requests=ctx.request_ids, layer_idx=-1)

    if plan.uses_eagle:
        if step_idx == 0:
            fc_in = draft.input_width or ((3 if draft.kind == DraftKind.EAGLE3 else 2) * target_hidden)
            rep_fc = bool(draft.feature_projection_replicated) or tp == 1
            fc_cols = d_hidden if rep_fc else max(1, ceil(d_hidden / tp))
            fc_out = b.matmul(b.input(f"{call_id}_target_features", (draft_tokens, fc_in), draft_dtype), weight_shape=(fc_cols, fc_in), transpose_b=True, control_deps=(prev_dep,), name="fc", capture=cap_decl)
            em.flush(stamp_rows=False)
            if tp > 1 and not rep_fc:
                fused = b.collective(fc_out, kind="allgather", axis="tp", group_size=tp, dim=1, name="fc_gather", capture=cap_decl)
                em.flush(stamp_rows=False)
            else:
                fused = fc_out
            explain.add_node(f"op:{call_id}.fc", "logical_op", "EAGLE feature fusion", (("input_width", str(fc_in)), ("draft_hidden", str(d_hidden))))
            explain.link("policy:speculation", f"op:{call_id}.fc", "emits_eagle_feature_fusion")
            return em.nodes(stamp_rows=False), fused
        assert prev_hidden is not None
        prev_t = b.input("prev_hidden", prev_hidden.layout.shape, draft_dtype, producer=NodeId(prev_hidden.producer), port=PortName(str(prev_hidden.output)))
        if prev_t.layout.shape[0] > draft_tokens:
            step_in = b.narrow(prev_t, axis=0, start=0, length=draft_tokens)
        elif prev_t.layout.shape[0] == draft_tokens:
            step_in = prev_t
        else:
            step_in = b.input(f"{call_id}_prev_expanded", (draft_tokens, prev_t.layout.shape[-1]), draft_dtype)
        normed = b.norm(step_in, kind="rmsnorm", capture=cap_decl, eps=eps, has_weight=True, name="step_norm").normed
        b.add_control_dep(normed, prev_dep)
        return em.nodes(), normed

    if plan.uses_parallel_block:
        ctx_ready = emit_context_bank(
            em, ctx, draft, plan, call_id=call_id, draft_dtype=draft_dtype, prev_dep=prev_dep,
            lengths=tuple(v.q_len if v.phase == StepKind.PREFILL.value else v.verify_query_len for v in ctx.views), versions=versions,
        )
        if draft.uses_block_vocab_embedding:
            head_nodes = list(em.nodes(stamp_rows=False))
            draft_emb_ctx = replace(
                ctx,
                role="draft",
                model=replace(ctx.model, hidden_size=d_hidden, vocab_size=draft.vocab_size or ctx.model.vocab_size),
                act_dtype=draft_dtype,
                active_tokens=draft_tokens,
                # TP embedding and its all-reduce must agree on captured rows.
                padded_tokens=(
                    cap_decl.value.graph_physical_query_rows.value_or(draft_tokens)
                    if tp > 1 and cap_decl.present and draft.sample_from_anchor.value_or(False)
                    else draft_tokens
                ),
                capture_intent=plan.draft_capture_intent,
                capture_decl=cap_decl,
            )
            emb_nodes, q_emb = emit_vocab_embedding(
                draft_emb_ctx, explain, control_deps=ctx_ready, prefix=call_id,
            )
            head_nodes.extend(emb_nodes)
            return tuple(head_nodes), q_emb
        q_emb = _emit_draft_embedding(
            b, name="query_embedding", ready=ctx_ready, tokens=draft_tokens, width=d_hidden,
            vocab=draft.vocab_size or ctx.model.vocab_size, dtype=draft_dtype, capture=cap_decl,
        )
        explain.add_node(
            f"op:{call_id}.query_embedding", "logical_op", "DFlash/DSpark parallel block head",
            (("context_projection_mode", draft.context_projection_mode or ContextProjectionMode.NONE.value),
             ("block_tokens", str(draft_tokens)), ("draft_enforce_eager", str(plan.draft_enforce_eager))),
        )
        explain.link("policy:speculation", f"op:{call_id}.query_embedding", "emits_dflash_block_head")
        return em.nodes(stamp_rows=False), q_emb

    row_shape = (draft_tokens, d_hidden)
    emb_val = _emit_draft_embedding(
        b, name="embed", ready=(prev_dep,), tokens=draft_tokens, width=d_hidden,
        vocab=draft.vocab_size or ctx.model.vocab_size, dtype=draft_dtype, capture=cap_decl,
    )
    em.flush()
    if prev_hidden is not None and prev_hidden.producer:
        prev_t = b.input("prev_hidden", prev_hidden.layout.shape, draft_dtype, producer=NodeId(prev_hidden.producer), port=PortName(str(prev_hidden.output)))
        if prev_t.layout.shape[0] > draft_tokens:
            hid_val = b.narrow(prev_t, axis=0, start=0, length=draft_tokens)
        elif prev_t.layout.shape[0] == draft_tokens:
            hid_val = prev_t
        else:
            hid_val = b.input("prev_ptr", row_shape, draft_dtype)
    else:
        hid_val = b.input("prev_ptr", row_shape, draft_dtype)

    if draft.input_mode == DraftInputMode.DUAL_NORMALIZED:
        e_p = b.matmul(b.norm(emb_val, kind="rmsnorm", capture=cap_decl, eps=eps, has_weight=True, name="enorm").normed, weight_shape=(d_hidden, d_hidden), transpose_b=True, name="embed_proj", capture=cap_decl)
        h_in = b.norm(hid_val, kind="rmsnorm", capture=cap_decl, eps=eps, has_weight=True, name="hnorm").normed if hid_val.producer else hid_val
        h_p = b.matmul(h_in, weight_shape=(d_hidden, d_hidden), transpose_b=True, control_deps=(prev_dep,), name="hidden_proj", capture=cap_decl)
        fused = b.vector_ssa((VectorTermBinding("sum_out", "binary", "add", ("e", "h"), e_p.layout.shape, draft_dtype),), ((PortName("e"), e_p), (PortName("h"), h_p)), family=make_op_family("add"), name="eh_proj", capture=cap_decl)
    elif draft.input_mode == DraftInputMode.NORMALIZED_CONCAT:
        eh_norm = _emit_fused_eh_norm_node(em, emb_val, hid_val, rows=draft_tokens, hidden=d_hidden, dtype=draft_dtype, eps=ctx.model.norm_eps, cap_decl=cap_decl)
        fused = b.matmul(eh_norm, weight_shape=(d_hidden, 2 * d_hidden), transpose_b=True, name="eh_proj", capture=cap_decl)
    else:
        eh_in = b.input(f"{call_id}_eh_concat", (draft_tokens, 2 * d_hidden), draft_dtype)
        rep_fc = bool(draft.feature_projection_replicated) or tp == 1
        fc_cols = d_hidden if rep_fc else max(1, ceil(d_hidden / tp))
        eh_deps = (NodeId(emb_val.producer),) + ((NodeId(hid_val.producer),) if hid_val.producer else ())
        eh_out = b.matmul(eh_in, weight_shape=(fc_cols, 2 * d_hidden), transpose_b=True, control_deps=eh_deps, name="eh_proj", capture=cap_decl)
        fused = b.collective(eh_out, kind="allgather", axis="tp", group_size=tp, dim=1, name="eh_proj_gather", capture=cap_decl) if tp > 1 and not rep_fc else eh_out
    explain.add_node(f"op:{call_id}.eh_proj", "logical_op", f"MTP step {step_idx} feature head", (("input_mode", draft.input_mode), ("draft_tokens", str(draft_tokens))))
    explain.link("policy:speculation", f"op:{call_id}.eh_proj", "emits_mtp_feature_head")
    return em.nodes(), fused


def _emit_draft_rope(
    em: DraftPassEmitter, ctx: ReplicaBuildContext, plan: SpeculativeExecutionPlan,
    q_3d: TensorValue, k_3d: TensorValue, *, d_layer_idx: int, draft_tokens: int, rope_dim: int, draft_dtype: DTypeCode,
) -> tuple[TensorValue, TensorValue]:
    sincos_4d = rotary_sincos_four_layer_geometry(
        tokens=draft_tokens, rope_dim=rope_dim, dtype=draft_dtype,
        max_positions=Slot.of(plan.draft_max_model_len or ctx.scenario.capacity.max_model_len),
        pool_id=Slot.of(BufferName(f"draft.l{d_layer_idx}.rope_sincos_pool")),
    )
    q_rot, k_rot = em.builder.rotary(
        q_3d, k_3d, mode="apply_qk", rope_dim=rope_dim, name="rope",
        port_geometries=(PortFourLayerGeometry(PortName("cos"), "input", sincos_4d), PortFourLayerGeometry(PortName("sin"), "input", sincos_4d)),
    )[:2]
    em.flush()
    return q_rot, k_rot


def _finalize_draft_tbmm(node: SsaOpSpec, *, tokens: int, heads: int, in_dim: int, out_dim: int, dt: DTypeCode) -> SsaOpSpec:
    if node.semantic_kind != OpKind.GEMM.value:
        return node
    in_g = TensorGeometry(PortName("input"), Slot.of(dt), Slot.of((tokens, heads, in_dim)))
    w_g = TensorGeometry(PortName("weight"), Slot.of(dt), Slot.of((heads, in_dim, out_dim)))
    out_g = TensorGeometry(PortName("output"), Slot.of(dt), Slot.of((tokens, heads, out_dim)))
    tbmm_nc = NativeCallDeclaration(implementation=Slot.of("TransposeBatchMatMul"), inputs=(w_g,), outputs=(out_g,), native_kinds=("TransposeBatchMatMul",))
    mat_decl = MatrixExecutionDeclaration(
        matrix_shape=Slot.of((heads, tokens, out_dim, in_dim)),
        matrix_input_capacity_shape=Slot.of((tokens, heads, in_dim)),
        matrix_output_capacity_shape=Slot.of((tokens, heads, out_dim)),
    )
    return replace(
        node,
        ports=replace(node.ports, tensor_inputs=(in_g, w_g), tensor_outputs=(out_g,), native_tensor_views=(in_g, w_g, out_g)),
        execution=replace(node.execution, matrix=Slot.of(mat_decl), lowering=replace(node.execution.lowering, matrix_groups=Slot.of(heads), native_implementation=Slot.of(tbmm_nc))),
    )


def _draft_latent_view(
    tokens: int, heads: int, kv_rows: int, width: int, dtype: DTypeCode, kv_dtype: DTypeCode,
) -> AttentionTensorView:
    """FIA consumes latent Q, K, V. The two RoPE components are separate operands."""
    q_shape = Slot.of((tokens, heads, width))
    kv_shape = Slot.of((kv_rows, 1, width))
    return AttentionTensorView(
        query=Slot.of(TensorGeometry(PortName("q"), Slot.of(dtype), q_shape)),
        key=Slot.of(TensorGeometry(PortName("k"), Slot.of(kv_dtype), kv_shape)),
        value=Slot.of(TensorGeometry(PortName("v"), Slot.of(kv_dtype), kv_shape)),
        output=Slot.of(TensorGeometry(PortName("out"), Slot.of(dtype), q_shape)),
    )


def _emit_draft_flash_mla(
    em: DraftPassEmitter, spec: AttentionKernelSpec, q: TensorValue, q_rope: TensorValue,
    key: TensorValue, kr: TensorValue, reads: tuple[PortFourLayerGeometry, ...],
    capture: Slot[PhysicalCaptureDeclaration],
) -> TensorValue:
    """Bind the TND query, fused BBND cache and INT32 addresses of FlashMLA."""
    geom = spec.paged.value
    heads, rows = spec.num_q_heads, spec.query_tokens
    q_full = draft_buffer_view(
        em, "q", (rows, heads, spec.head_dim), spec.query_dtype,
        ((PortName("q_nope"), q), (PortName("q_rope"), q_rope)),
    )
    if key.producer != kr.producer:
        raise ModelingError("flash_mla_split_cache_writers")
    backing = reads[0].geometry.allocated_storage
    k_full = draft_buffer_view(
        em, "k_cache", backing.pool_dims, spec.kv_dtype,
        writes=(NodeId(key.producer),), pool=Slot.of(NodeId(backing.pool_id.value.value)),
    )
    table = draft_buffer_view(em, "block_table", (spec.batch_size, geom.block_table_cols), DTypeCode.INT32)
    lens = draft_buffer_view(em, "cache_seqlens", (spec.batch_size,), DTypeCode.INT32)
    out = TensorGeometry(PortName("attn_out"), Slot.of(spec.output_dtype), Slot.of((heads, rows, spec.v_head_dim)))
    result, = em.builder.native_vector(
        ((PortName("q"), q_full), (PortName("k_cache"), k_full),
         (PortName("block_table"), table), (PortName("cache_seqlens"), lens)),
        family=OpFamilyId("paged_mla"), name="attn", capture=capture,
        native_call=Slot.of(NativeCallDeclaration(outputs=(out,), native_kinds=("FlashMla",))),
    )
    symbol = SymbolName(cann_symbols.FlashMla)
    attn = OpAttentionContract(
        attention_contract=Slot.of(NativeAttentionContract(abi=symbol, geometry=spec)),
        kv_layout=Slot.of("PA_BBND"), query_rows=Slot.of(rows), context_rows=Slot.of(sum(c for _, c in spec.sequences)),
        heads=Slot.of(heads), head_dim=Slot.of(spec.head_dim), kv_heads=Slot.of(1),
        v_head_dim=Slot.of(spec.v_head_dim), kv_lora_rank=Slot.of(spec.mla.value.kv_lora_rank),
        rotary_dim=Slot.of(spec.mla.value.qk_rope_head_dim), page_size=Slot.of(geom.page_size),
        sequences=tuple(SequenceLengthPair(qn, c) for qn, c in spec.sequences),
    )
    em.flush(customize=lambda node: replace(
        node, port_geometries=reads, quant_role="attention",
        logical_attrs=replace(node.logical_attrs, local_q_heads=Slot.of(heads), head_dim=Slot.of(spec.head_dim),
                              num_tokens=Slot.of(rows), kv_dtype=Slot.of(spec.kv_dtype), native_kind=Slot.of(symbol)),
        quant=replace(node.quant, query_dtype=Slot.of(spec.query_dtype), kv_cache_dtype=Slot.of(spec.kv_dtype),
                      output_dtype=Slot.of(spec.output_dtype)),
        execution=replace(node.execution, attention=attn, lowering=OpLoweringContract(native_kind=Slot.of(symbol))),
    ))
    return em.builder.permute(result, (1, 0, 2))


def _finalize_draft_mla_attn_node(
    node: SsaOpSpec, *,
    sequences: tuple[SequenceLengthPair, ...],
    kv_heads: int,
    page_size: int,
    kv_lora: int,
    rotary_dim: int,
    has_indexer: bool,
    capture: Slot[PhysicalCaptureDeclaration],
    local_q: int,
    tokens: int,
    idx_topk: int,
    nope_dim: int,
    is_win_cmp: bool,
    is_nope: bool,
    kv_dtype: DTypeCode,
    draft_dtype: DTypeCode,
    fa_quant_mode: FaQuantMode,
    dcp: int,
    supports_fp8_kv_compute: bool,
    supports_dflash_dspark: bool,
    writer_heads: Slot[int],
) -> SsaOpSpec:
    if node.semantic_kind not in {OpKind.ATTENTION, OpKind.MLA}:
        return node
    attrs = replace(
        node.logical_attrs,
        program_kind=Slot.of("indexed_attention") if has_indexer else node.logical_attrs.program_kind,
    )
    attn = replace(
        node.execution.attention,
        sequences=sequences,
        kv_heads=Slot.of(kv_heads),
        page_size=Slot.of(page_size),
        kv_lora_rank=Slot.of(kv_lora),
        rotary_dim=Slot.of(rotary_dim),
    )
    cur = replace(
        node,
        logical_attrs=attrs,
        execution=replace(node.execution, attention=attn),
        capture=capture if capture.present else node.capture,
    )
    if writer_heads.present:
        view = _draft_latent_view(tokens, writer_heads.value, sum(s.context for s in sequences), kv_lora, draft_dtype, kv_dtype)
        return replace(cur, execution=replace(cur.execution, attention=replace(attn, attention_tensor_view=Slot.of(view))))
    if kv_dtype == DTypeCode.INT8:
        attrs = replace(
            cur.logical_attrs,
            kv_dtype=Slot.of(DTypeCode.INT8),
            fa_quant_mode=Slot.of(fa_quant_mode) if fa_quant_mode != AttentionQuant.NONE.value else cur.logical_attrs.fa_quant_mode,
        )
        if has_indexer:
            idx_geom = AttentionIndexGeometry(
                query_rows=Slot.of(tokens), logical_heads=Slot.of(local_q), physical_heads=Slot.of(local_q),
                head_dim=Slot.of(kv_lora), context_partitions=Slot.of(max(1, dcp)), top_k=Slot.of(idx_topk),
                kv_lengths=tuple(pair.context for pair in sequences),
            )
            ctx_rows = Slot.of(sum(pair.context for pair in sequences))
            if is_nope:
                sym = SymbolName(cann_symbols.KvQuantSparseFlashAttentionVllm)
                sfa_seqs = tuple((pair.query, pair.context) for pair in sequences)
                sfa_contract = Slot.of(NativeAttentionContract(
                    abi=SymbolName("KvQuantSparseFlashAttentionVllm"),
                    geometry=AttentionKernelSpec(
                        variant="mla_decode", phase="draft", batch_size=max(1, len(sfa_seqs)), query_tokens=tokens,
                        num_q_heads=local_q, num_kv_heads=1, head_dim=kv_lora, v_head_dim=kv_lora, sequences=sfa_seqs,
                        causal=True, return_lse=True, kv_layout="PA_BBND", kv_dtype=DTypeCode.INT8,
                        query_dtype=draft_dtype, output_dtype=draft_dtype, fa_quant_mode="int8_c8",
                        mla=Slot.of(MlaParams(kv_lora, 0, nope_dim, 0, kv_lora, head_padding_to=local_q)),
                        paged=Slot.of(PagedAttentionParams(selected_tokens=Slot.of(idx_topk))),
                    ),
                ))
                return replace(
                    cur,
                    logical_attrs=replace(attrs, native_kind=Slot.of(sym)),
                    execution=replace(
                        cur.execution,
                        lowering=replace(cur.execution.lowering, native_kind=Slot.of(sym), kernel=Slot.of(SymbolName("npu_kv_quant_sparse_flash_attention_vllm"))),
                        attention=replace(cur.execution.attention, attention_contract=sfa_contract, sel_topk=Slot.of(idx_topk), context_rows=ctx_rows, paired_sfa=Slot.of(idx_geom), indexed_attention_geometry=Slot.of(idx_geom), sequences_include_query=Slot.of(False)),
                    ),
                )
            return replace(
                cur,
                logical_attrs=attrs,
                execution=replace(
                    cur.execution,
                    attention=replace(cur.execution.attention, sel_topk=Slot.of(idx_topk), context_rows=ctx_rows, indexed_attention_geometry=Slot.of(idx_geom)),
                ),
            )
        atv = _draft_latent_view(tokens, local_q, tokens, kv_lora, draft_dtype, kv_dtype)
        return replace(
            cur,
            logical_attrs=attrs,
            execution=replace(cur.execution, attention=replace(cur.execution.attention, attention_tensor_view=Slot.of(atv))),
        )

    if has_indexer and (not is_win_cmp) and supports_fp8_kv_compute and (not is_nope) and kv_dtype in {DTypeCode.FP8_E4M3, DTypeCode.FP8_E5M2}:
        idx_geom = AttentionIndexGeometry(
            query_rows=Slot.of(tokens), logical_heads=Slot.of(local_q), physical_heads=Slot.of(local_q),
            head_dim=Slot.of(kv_lora), context_partitions=Slot.of(max(1, dcp)), top_k=Slot.of(idx_topk),
            kv_lengths=tuple(pair.context for pair in sequences),
        )
        sym = SymbolName(cann_symbols.KvQuantSparseFlashAttentionVllm)
        sfa_seqs = tuple((pair.query, pair.context) for pair in sequences)
        fp8_contract = Slot.of(NativeAttentionContract(
            abi=SymbolName("KvQuantSparseFlashAttentionVllm"),
            geometry=AttentionKernelSpec(
                variant="mla_decode", phase="draft", batch_size=max(1, len(sfa_seqs)), query_tokens=tokens,
                num_q_heads=local_q, num_kv_heads=1, head_dim=kv_lora + rotary_dim, v_head_dim=kv_lora,
                sequences=sfa_seqs, causal=True, return_lse=True, kv_layout="PA_BBND",
                kv_dtype=kv_dtype, query_dtype=draft_dtype, output_dtype=draft_dtype,
                fa_quant_mode="fp8",
                mla=Slot.of(MlaParams(kv_lora, 0, nope_dim, rotary_dim, kv_lora, head_padding_to=local_q)),
                paged=Slot.of(PagedAttentionParams(selected_tokens=Slot.of(idx_topk))),
            ),
        ))
        return replace(
            cur,
            logical_attrs=replace(cur.logical_attrs, native_kind=Slot.of(sym)),
            execution=replace(
                cur.execution,
                lowering=replace(cur.execution.lowering, native_kind=Slot.of(sym), kernel=Slot.of(SymbolName("npu_kv_quant_sparse_flash_attention_vllm"))),
                attention=replace(cur.execution.attention, attention_contract=fp8_contract, sel_topk=Slot.of(idx_topk), context_rows=Slot.of(sum(pair.context for pair in sequences)), indexed_attention_geometry=Slot.of(idx_geom)),
            ),
        )

    if has_indexer and (not is_win_cmp) and kv_dtype in {DTypeCode.BF16, DTypeCode.FP16} and supports_dflash_dspark:
        idx_geom = AttentionIndexGeometry(
            query_rows=Slot.of(tokens), logical_heads=Slot.of(local_q), physical_heads=Slot.of(local_q),
            head_dim=Slot.of(kv_lora), context_partitions=Slot.of(max(1, dcp)), top_k=Slot.of(idx_topk),
            kv_lengths=tuple(pair.context for pair in sequences),
        )
        sym = SymbolName(cann_symbols.SparseFlashAttentionVllm)
        kdecl = replace(cur.execution.kernels.value if cur.execution.kernels.present else KernelExecutionDeclarations(), paired_float_sfa=Slot.of(True))
        return replace(
            cur,
            logical_attrs=replace(cur.logical_attrs, native_kind=Slot.of(sym)),
            execution=replace(
                cur.execution,
                lowering=replace(cur.execution.lowering, native_kind=Slot.of(sym)),
                attention=replace(cur.execution.attention, sel_topk=Slot.of(idx_topk), context_rows=Slot.of(sum(pair.context for pair in sequences)), paired_sfa=Slot.of(idx_geom), indexed_attention_geometry=Slot.of(idx_geom)),
                kernels=Slot.of(kdecl),
            ),
        )
    return cur


def _unpack_draft_query(
    em: DraftPassEmitter, x: TensorValue, writer: DraftMlaWriter, *,
    name: str, capture: Slot[PhysicalCaptureDeclaration],
) -> TensorValue:
    """Unpack projected heads, then apply the independent FIA padding rule."""
    if writer.heads == writer.projection_heads:
        return x
    b = em.builder
    active = b.materialize_view(b.narrow(x, axis=1, start=0, length=writer.heads), name=f"{name}_slice")
    em.flush()
    if writer.flash:
        return active
    padded, = b.native_vector(
        ((PortName("x"), active),), family=make_op_family("pad"),
        native_call=Slot.of(NativeCallDeclaration(
            abi_id=Slot.of(cann_symbols.ConstantPadNd), native_kinds=("MemSet", "PadV3"),
            outputs=(TensorGeometry(PortName("y"), Slot.of(x.dtype), Slot.of(x.layout.shape)),),
        )), name=f"{name}_pad", capture=capture,
    )
    em.flush()
    return padded


def _emit_draft_mla_projections(
    em: DraftPassEmitter, normed: TensorValue, *, eps: Slot[float], cap_decl: Slot[PhysicalCaptureDeclaration],
    ctx: ReplicaBuildContext, layer: LayerPlan, draft: DraftSpec, draft_dtype: DTypeCode, d_hidden: int, q_lora: int, kv_lora: int,
    rope_dim: int, local_q: int, qk_dim: int, kv_w: int, nope_dim: int,
    has_idx: bool, is_win_cmp: bool,
) -> tuple[TensorValue, TensorValue, TensorValue, TensorValue | None]:
    """Emit draft MLA Q/KV projections and norms returning (q_normed, q_proj, kv_c, k_pe_src)."""
    b = em.builder
    # A packed checkpoint can exclude the two standalone linears while
    # supplying one quantized QKV-A tensor and its own scale.
    packed = _draft_projection_quant(ctx, draft, layer, ProjectionRole.MLA_QKV_A, draft_dtype)
    q_b_mode = _draft_projection_quant(ctx, draft, layer, ProjectionRole.MLA_Q_B, draft_dtype)
    if q_lora > 0 and has_idx and not is_win_cmp and packed.act_quant_kind != ActivationQuant.NONE.value:
        qkv_a = _draft_linear(em, normed, out_dim=q_lora + kv_w, in_dim=d_hidden, qmode=packed, act_dtype=draft_dtype, name="qkv_a_proj", cap_decl=cap_decl)
        q_normed = b.norm(b.narrow(qkv_a, axis=1, start=0, length=q_lora), kind="rmsnorm", capture=cap_decl, eps=eps, has_weight=True, name="q_norm").normed
        em.flush()
        q_proj = _draft_linear(em, q_normed, out_dim=local_q * qk_dim, in_dim=q_lora, qmode=q_b_mode, act_dtype=draft_dtype, name="q_b", cap_decl=cap_decl)
        kv_c = b.norm(b.narrow(qkv_a, axis=1, start=q_lora, length=kv_lora), kind="rmsnorm", capture=cap_decl, eps=eps, has_weight=True, name="kv_norm").normed
        em.flush()
        k_pe_src = b.narrow(qkv_a, axis=1, start=q_lora + kv_lora, length=rope_dim) if rope_dim > 0 else None
        return q_normed, q_proj, kv_c, k_pe_src

    if q_lora > 0:
        q_a_mode = _draft_projection_quant(ctx, draft, layer, ProjectionRole.MLA_Q_A, draft_dtype)
        q_a = _draft_linear(em, normed, out_dim=q_lora, in_dim=d_hidden, qmode=q_a_mode, act_dtype=draft_dtype, name="q_a", cap_decl=cap_decl)
        q_normed = b.norm(q_a, kind="rmsnorm", capture=cap_decl, eps=eps, has_weight=True, name="q_norm").normed
        em.flush()
        q_proj = _draft_linear(em, q_normed, out_dim=local_q * qk_dim, in_dim=q_lora, qmode=q_b_mode, act_dtype=draft_dtype, name="q_b", cap_decl=cap_decl)
    else:
        q_normed = normed
        q_proj = _draft_linear(em, normed, out_dim=local_q * qk_dim, in_dim=d_hidden, qmode=_draft_projection_quant(ctx, draft, layer, ProjectionRole.MLA_Q, draft_dtype), act_dtype=draft_dtype, name="q_proj", cap_decl=cap_decl)
    kv_mode = _draft_projection_quant(ctx, draft, layer, ProjectionRole.MLA_KV_A, draft_dtype)
    kv_a = _draft_linear(em, normed, out_dim=kv_w, in_dim=d_hidden, qmode=kv_mode, act_dtype=draft_dtype, name="kv_a", cap_decl=cap_decl)
    if is_win_cmp:
        kv_c = b.norm(kv_a, kind="rmsnorm", capture=cap_decl, eps=eps, has_weight=True, name="kv_norm").normed
        em.flush()
        k_pe_src = b.narrow(kv_c, axis=1, start=nope_dim, length=rope_dim) if rope_dim > 0 else None
    else:
        kv_c = b.norm(b.narrow(kv_a, axis=1, start=0, length=kv_lora) if rope_dim > 0 else kv_a, kind="rmsnorm", capture=cap_decl, eps=eps, has_weight=True, name="kv_norm").normed
        em.flush()
        k_pe_src = b.narrow(kv_a, axis=1, start=kv_lora, length=rope_dim) if rope_dim > 0 else None
    return q_normed, q_proj, kv_c, k_pe_src


def _emit_draft_mla_indexer(
    em: DraftPassEmitter, ctx: ReplicaBuildContext, d_plan: LayerPlan, normed: TensorValue, q_normed: TensorValue,
    *, eps: Slot[float], cap_decl: Slot[PhysicalCaptureDeclaration], d_layer_idx: int, state_ver: int,
    q_lens: tuple[int, ...], seq_lens: tuple[int, ...], draft_tokens: int, d_hidden: int, q_lora: int,
    draft_dtype: DTypeCode, idx_heads: int, idx_dim: int, idx_topk: int, has_kpool: bool,
) -> TensorValue:
    """Emit draft DSA sparse indexer cache store and fused top-k selection."""
    b = em.builder
    idx_q_2d = b.matmul(q_normed, weight_shape=(idx_heads * idx_dim, q_lora if q_lora > 0 else d_hidden), transpose_b=True, name="index_q", capture=cap_decl)
    idx_q = b.native_vector(((PortName("x"), idx_q_2d),), family=OpFamilyId("view"), output_dtype=Slot.of(idx_q_2d.dtype), output_layout=Slot.of(TensorLayout.contiguous((draft_tokens, idx_heads, idx_dim))), name="index_q_view")[0]
    idx_k = b.norm(b.matmul(normed, weight_shape=(idx_dim, d_hidden), transpose_b=True, name="index_k", capture=cap_decl), kind="layernorm", capture=cap_decl, eps=eps, has_weight=True, has_norm_bias=True, name="index_k_norm").normed
    idx_w = b.matmul(normed, weight_shape=(idx_heads, d_hidden), transpose_b=True, name="index_weights", capture=cap_decl)
    em.flush()
    dsa_sid, idx_pool = StateHandleId(f"draft.s{ctx.stage}.l{d_layer_idx}.dsa_index"), BufferName(f"draft.l{d_layer_idx}.dsa_index_pool")
    b.declare_state(dsa_sid, "dsa_index", initial_version=state_ver, native_layer_id=Slot.of(d_layer_idx))
    idx_aliases = [b.advance_state_alias(dsa_sid, alias_kind="paged_slot_scatter", backing_pool_id=Slot.of(idx_pool))]
    if has_kpool:
        conv_sid = StateHandleId(f"draft.s{ctx.stage}.l{d_layer_idx}.conv")
        b.declare_state(conv_sid, "conv", initial_version=state_ver, native_layer_id=Slot.of(d_layer_idx))
        idx_aliases.append(b.advance_state_alias(conv_sid, alias_kind="recurrent_slot_update", backing_pool_id=Slot.of(BufferName(f"draft.l{d_layer_idx}.kpool_tail"))))
    idx_geom = paged_kv_four_layer_geometry(seq_lens=q_lens, num_blocks=ctx.kv_pool_num_blocks, block_size=ctx.kernel_block_size, kv_heads=1, head_dim=idx_dim, dtype=ctx.index_dtype, access_mode="write", pool_id=Slot.of(idx_pool))
    idx_stored = b.cache_store(idx_k, kind="cache_store", cache_kind=Slot.of("index_store"), kv_plane_count=Slot.of(1), kv_layout="PA_BBND", port_geometries=(PortFourLayerGeometry(PortName("index_cache"), "inout", idx_geom),), state_aliases=tuple(idx_aliases), name="index_cache_store", capture=cap_decl)
    idx_planes = tuple(alias.output_state.plane for alias in idx_aliases)
    b.configure_node(idx_stored, SsaNodeContractSpec(logical_attrs=Slot.of(LogicalOpAttributes(state_obligation_planes=idx_planes))))
    em.flush()
    idx_spans = tuple((q, c) for q, c in zip(q_lens, seq_lens, strict=True))
    idx_spec = SparseIndexerKernelSpec(variant="lightning_indexer_fused_topk", batch_size=len(idx_spans), query_tokens=draft_tokens, scanned_rows=max(seq_lens, default=0), index_heads=idx_heads, index_dim=idx_dim, page_size=ctx.kernel_block_size, manager_block_size=ctx.block_size, topk_items=idx_topk, fused_topk=True, causal=not d_plan.noncausal_attention, request_spans=idx_spans, query_dtype=draft_dtype, cache_dtype=ctx.index_dtype, head_weight_dtype=draft_dtype, output_dtype=DTypeCode.INT32)
    indexer_out = b.sparse_indexer(idx_q, idx_stored, kind="indexer", spec=idx_spec, extra_inputs=((PortName("weights"), idx_w),), name="indexer", accepts_strided=True, capture=cap_decl)
    idx_shape_3d = (draft_tokens, 1, idx_topk)
    idx_out_g = TensorGeometry(PortName("indices"), Slot.of(DTypeCode.INT32), Slot.of(idx_shape_3d))
    em.flush(customize=lambda n: replace(
        n,
        logical_outputs=tuple(replace(spec, shape=idx_shape_3d) if i == 0 else spec for i, spec in enumerate(n.logical_outputs)),
        ports=replace(n.ports, tensor_outputs=(idx_out_g,)),
    ))
    return indexer_out


def _draft_mla_reads(
    ctx: ReplicaBuildContext, spec: AttentionKernelSpec, port: PortName, kv_pool: BufferName,
    *, layer: int, width: int, prolog: bool,
) -> tuple[PortFourLayerGeometry, ...]:
    """Preserve component-major views for FIA and one token-interleaved page for FlashMLA."""
    mla = spec.mla.value
    planes = (
        ((PortName("kv_cache"), kv_pool, mla.kv_lora_rank),
         (PortName("kr_cache"), BufferName(f"draft.l{layer}.mla_kr_pool"), mla.qk_rope_head_dim))
        if prolog and spec.variant != AttentionVariant.FLASH_MLA.value else ((port, kv_pool, width),)
    )
    blocks = draft_mla_pool_blocks(ctx) if prolog else ctx.kv_pool_num_blocks
    lengths = tuple(c for _, c in spec.sequences)
    return tuple(PortFourLayerGeometry(name, "input", paged_kv_four_layer_geometry(
        seq_lens=lengths, num_blocks=blocks, block_size=spec.paged.value.page_size,
        kv_heads=1, head_dim=channels, dtype=spec.kv_dtype, access_mode="read", pool_id=Slot.of(pool),
    )) for name, pool, channels in planes)


@dataclass(frozen=True, slots=True)
class _DraftDecoder:
    """A serial MTP decoder owns one layer, a parallel block shares one SP boundary."""

    layer: LayerBuildContext
    parallel: SpmdPlan
    call_id: str
    block: bool

    @property
    def sharded(self) -> bool:
        return self.parallel.uses_flashcomm1_sp

    def shard(self, emitter: DraftPassEmitter, hidden: TensorValue) -> TensorValue:
        if not self.sharded or (self.block and self.layer.layer_idx > 0):
            return hidden
        entry = replace(self.layer, prefix=self.call_id, layer_idx=-1) if self.block else self.layer
        nodes, x = emit_moe_tp_shard(
            entry, hidden, name="sp_shard" if self.block else "sp_input_shard",
            local_rows=ceil(hidden.layout.shape[0] / self.parallel.tp),
            plan=self.parallel, split_before_pad=False,
        )
        emitter.extend(nodes)
        return x

    def communicate(
        self, emitter: DraftPassEmitter, value: TensorValue, kind: Literal["allgather", "reduce_scatter"],
        prefix: str, name: str, capture: Slot[PhysicalCaptureDeclaration], *, publish_hidden: bool = False,
    ) -> TensorValue:
        nodes, result = emit_draft_tp_collective(
            self.layer, value, self.parallel, prefix=prefix, name=name, kind=kind, capture=capture,
            finalize_output=Slot.of(_publish_draft_ready) if publish_hidden else EMPTY_SLOT,
        )
        emitter.extend(nodes)
        return result


def _draft_decoder(
    ctx: ReplicaBuildContext, draft: DraftSpec, layer: LayerPlan, *, call_id: str, prefix: str,
    layer_idx: int, capture: Slot[PhysicalCaptureDeclaration], block_sp: Slot[SpmdPlan], last: bool,
) -> Slot[_DraftDecoder]:
    local = replace(ctx, padded_tokens=replica_padded_tokens(ctx.step, ctx.active_tokens), capture_decl=capture)
    if block_sp.present:
        return Slot.of(_DraftDecoder(
            LayerBuildContext(local, layer_idx, layer, ctx.stage, prefix), block_sp.value, call_id, block=True,
        ))
    shared_head = draft.kind == DraftKind.MTP and draft.input_mode == DraftInputMode.NORMALIZED_CONCAT
    if not (shared_head and layer.uses_mla and layer.uses_moe) and not _uses_quantized_draft_moe(ctx, draft, layer):
        return EMPTY_SLOT
    if draft.hidden_size and draft.hidden_size != ctx.model.hidden_size:
        raise ModelingError(f"mtp_shared_decoder_width_mismatch:{draft.hidden_size}:{ctx.model.hidden_size}")
    lctx = LayerBuildContext(local, layer_idx, layer, ctx.stage, prefix, attention_input_normalized=shared_head and last)
    return Slot.of(_DraftDecoder(lctx, plan_spmd_sharding(ctx.step), call_id, block=False))


def _emit_mtp_moe(
    em: DraftPassEmitter, decoder: _DraftDecoder, attention: TensorValue, hidden: TensorValue,
    capture: Slot[PhysicalCaptureDeclaration], explain: ExplainAccumulator, *, publish_hidden: bool,
) -> TensorValue:
    """Keep the residual local through MoE and gather both halves before the shared head norm."""
    layer = decoder.layer
    ctx = layer.replica_ctx
    # Keep the residual gather and norm in this layer's state transaction.
    # Only the proposal head starts the layer-independent sampling boundary.
    head = replace(layer, prefix=decoder.call_id)
    fused = layer.attention_input_normalized
    local_layer = layer
    if decoder.sharded:
        rows = attention.layout.shape[0]
        local_layer = replace(layer, replica_ctx=replace(ctx, active_tokens=rows, padded_tokens=rows))
    if not fused:
        nodes, result = build_ffn_layer(local_layer, attention, hidden, explain)
        em.extend(nodes)
        if decoder.sharded:
            return decoder.communicate(em, result, "allgather", decoder.call_id, "sp_output_gather", capture, publish_hidden=publish_hidden)
        if publish_hidden:
            ready = _draft_emitter(head)
            result = ready.builder.materialize_view(result, name="ready")
            ready.flush(customize=_publish_draft_ready)
            em.extend(ready.nodes())
        return result

    norm = make_norm_context(em.builder, local_layer, explain)
    normed = emit_scalar_norm(norm, attention, stem="norm2", prefix=layer.prefix, residual=hidden, role="ffn")
    em.flush()
    residual = norm.last_residual.value
    # The shared head consumes the unsummed expert and residual pair.
    nodes, experts = build_ffn_layer(local_layer, normed, residual, explain, boundary=FfnBoundary(mode="attn_res"))
    em.extend(nodes)
    tail = _draft_emitter(head)
    b = tail.builder
    if decoder.sharded:
        packed = pack_hidden_states(b, (experts, residual), capture, name="sp_residual_concat")
        tail.flush()
        gathered = decoder.communicate(tail, packed, "allgather", decoder.call_id, "sp_output_gather", capture)
        width = ctx.model.hidden_size
        experts = b.narrow(gathered, axis=1, start=0, length=width)
        residual = b.narrow(gathered, axis=1, start=width, length=width)
    result = emit_scalar_norm(
        make_norm_context(b, head, explain), experts, stem="final_norm", prefix=decoder.call_id,
        residual=residual, role="final",
    )
    if decoder.sharded:
        slices = (
            *_slice_realization(experts, port_name="x", suffix="hidden", prefix=decoder.call_id),
            *_slice_realization(residual, port_name="residual", suffix="residual", prefix=decoder.call_id),
        )
        b.configure_node(result, SsaNodeContractSpec(ports=Slot.of(OpPortContract(affine_realizations=slices))))
    tail.flush(customize=_publish_draft_ready if publish_hidden else None)
    em.extend(tail.nodes())
    return result


def _draft_latent_query(
    em: DraftPassEmitter, projected: TensorValue, nope: TensorValue, *, compressed: bool,
    tokens: int, heads: int, width: int, latent: int, capture: Slot[PhysicalCaptureDeclaration],
) -> TensorValue:
    """Compressed MLA already has latent Q. Standard MLA absorbs the key projection into Q."""
    builder = em.builder
    if compressed:
        flat = projected if projected.layout.shape[-1] == heads * latent else builder.narrow(
            projected, axis=1, start=0, length=heads * latent,
        )
        query = builder.reshape(flat, (tokens, heads, latent), name="q_mqsmla_view")
        em.flush()
        return query
    dense = nope if nope.layout.is_contiguous else builder.materialize_view(nope, name="q_nope_view")
    em.flush()
    query = builder.reshape(dense, (tokens, heads, width))
    absorbed = builder.matmul(query, weight_shape=(width, latent), transpose_b=False, name="q_absorb", capture=capture)
    em.flush(customize=lambda n: _finalize_draft_tbmm(
        n, tokens=tokens, heads=heads, in_dim=width, out_dim=latent, dt=nope.dtype,
    ))
    return absorbed


def _draft_attention_input(
    em: DraftPassEmitter, hidden: TensorValue, eps: Slot[float], capture: Slot[PhysicalCaptureDeclaration],
    decoder: Slot[_DraftDecoder],
) -> TensorValue:
    """Normalize on the residual shard and gather only the attention input."""
    normed = em.builder.norm(hidden, kind="rmsnorm", capture=capture, eps=eps, has_weight=True, name="norm1").normed
    em.flush()
    if decoder.present and decoder.value.sharded:
        return decoder.value.communicate(
            em, normed, "allgather", decoder.value.layer.prefix, "attention.sp_gather", capture,
        )
    return normed


def _draft_attention_output(
    em: DraftPassEmitter, projected: TensorValue, tp: int, capture: Slot[PhysicalCaptureDeclaration],
    decoder: Slot[_DraftDecoder],
) -> TensorValue:
    """Return the TP projection to the residual's row domain."""
    if decoder.present and decoder.value.sharded:
        return decoder.value.communicate(
            em, projected, "reduce_scatter", decoder.value.layer.prefix, "output_reduce.reduce_scatter", capture,
        )
    if tp == 1:
        return projected
    out = em.builder.collective(projected, kind="allreduce", axis="tp", group_size=tp, name="attn_allreduce", capture=capture)
    em.flush()
    return out


def _draft_mla_kernel_spec(
    d_plan: LayerPlan, mla: MlaParams, q_lens: tuple[int, ...], seq_lens: tuple[int, ...], *,
    page_size: int, physical_q: int, attn_head_dim: int, idx_topk: int, kv_dt: DTypeCode,
    draft_dtype: DTypeCode, fa_mode: Literal["none", "int8_c8", "fp8"], flash: bool, use_dspark_prolog: bool,
) -> AttentionKernelSpec:
    """Derive the visible KV span and physical page counts per request."""
    has_idx = d_plan.indexer
    eff_kv = tuple(min(c, idx_topk) if (has_idx and idx_topk > 0) else c for c in seq_lens)
    if d_plan.window > 0:
        eff_kv = tuple(min(c, d_plan.window) for c in eff_kv)
    seqs = tuple((q, c) for q, c in zip(q_lens, eff_kv, strict=True))
    pages = tuple(ceil(c / page_size) for _, c in seqs)
    return AttentionKernelSpec(
        variant="flash_mla" if flash else ("mla_decode" if use_dspark_prolog else "paged_mla"),
        phase="draft", batch_size=len(seqs), query_tokens=sum(q_lens), num_q_heads=physical_q,
        num_kv_heads=1, head_dim=attn_head_dim, v_head_dim=mla.kv_lora_rank, sequences=seqs,
        causal=not d_plan.noncausal_attention, window_size=d_plan.window, kv_layout="PA_BBND",
        kv_dtype=kv_dt, query_dtype=draft_dtype, output_dtype=draft_dtype, fa_quant_mode=fa_mode,
        mla=Slot.of(mla),
        paged=Slot.of(PagedAttentionParams(
            page_size=page_size, block_table_cols=max(pages, default=1), page_counts=pages,
            selected_tokens=Slot.of(idx_topk) if has_idx else EMPTY_SLOT,
        )),
    )


def _emit_draft_mla_block(
    em: DraftPassEmitter, ctx: ReplicaBuildContext, d_plan: LayerPlan, draft: DraftSpec, plan: SpeculativeExecutionPlan,
    hidden_in: TensorValue, *, d_layer_idx: int, state_ver: int, q_lens: tuple[int, ...], seq_lens: tuple[int, ...],
    draft_tokens: int, d_hidden: int, draft_dtype: DTypeCode, cap_decl: Slot[PhysicalCaptureDeclaration],
    decoder: Slot[_DraftDecoder], selections: dict[int, TensorValue],
    explain: ExplainAccumulator,
) -> TensorValue:
    b = em.builder
    policy_bundle = ctx.scenario.stack_policy_bundle
    spec_policy, qc_policy = policy_bundle.speculation, policy_bundle.quant_cache
    tp, eps = ctx.scenario.parallel.tp, Slot.of(ctx.model.norm_eps)
    kv_dt = (
        resolve_dtype_code(draft_quant(ctx.model, draft).kv_dtype, ctx.act_dtype)
        if draft.independent_context and draft.uses_mla_context_prolog
        else resolve_dtype_code(draft.kv_dtype, ctx.kv_dtype)
    )
    local_q, q_lora, kv_lora = max(1, (d_plan.num_heads or ctx.model.num_heads) // tp), d_plan.q_lora_rank, d_plan.kv_lora_rank or 512
    is_win_cmp = d_plan.uses_window_compressed_cache or d_plan.uses_latent_mqa
    is_nope = bool(d_plan.mla_use_nope) or (d_plan.qk_rope_head_dim == 0 and d_plan.mla_variant == MlaVariant.LATENT_MLA)
    nope_dim, rope_dim = d_plan.qk_nope_head_dim or 128, 0 if is_nope else (d_plan.qk_rope_head_dim or 64)
    v_dim, qk_dim = d_plan.v_head_dim or (kv_lora if is_win_cmp else nope_dim), nope_dim + rope_dim
    kv_w = kv_lora if is_win_cmp else (kv_lora + rope_dim)
    has_idx, idx_heads, idx_dim, idx_topk = bool(d_plan.indexer), d_plan.index_heads or 64, d_plan.index_dim or 128, d_plan.index_topk or 2048
    has_kpool = has_idx and d_plan.index_kpool > 1 and bool(d_plan.index_kpool_compress)
    fa_mode: Literal["none", "int8_c8", "fp8"] = "int8_c8" if kv_dt == DTypeCode.INT8 else ("fp8" if kv_dt == DTypeCode.FP8_E4M3 else "none")

    normed = _draft_attention_input(em, hidden_in, eps, cap_decl, decoder)
    use_dspark_prolog = draft.uses_mla_context_prolog
    physical_q = local_q
    flash = False
    kv_alias = advance_mla_cache(b, ctx.stage, d_layer_idx, state_ver, window=is_win_cmp)
    kv_pool = kv_alias.backing_pool_id.value
    store_port = PortName("ori_kv") if is_win_cmp else PortName("kv_cache")
    extra_attn_in: list[tuple[PortName, TensorValue]] = []
    attn_ctrl: tuple[NodeId, ...] = ()

    if use_dspark_prolog:
        writer = draft_mla_writer(ctx, d_plan, draft, draft_dtype)
        q_raw, qr_raw, kv_stored, kr = emit_draft_mla_prolog_native(
            em, ctx, normed, writer, cap_decl=cap_decl, d_layer_idx=d_layer_idx, q_lens=q_lens, kv_alias=kv_alias,
        )
        q_abs_3d = _unpack_draft_query(em, q_raw, writer, name="q_nope", capture=cap_decl)
        q_rope = _unpack_draft_query(em, qr_raw, writer, name="q_rope", capture=cap_decl)
        extra_attn_in.extend(((PortName("query_rope"), q_rope), (PortName("key_rope"), kr)))
        physical_q = q_abs_3d.layout.shape[1]
        flash = writer.flash
    else:
        q_normed, q_proj, kv_c, k_pe_src = _emit_draft_mla_projections(
            em, normed, eps=eps, cap_decl=cap_decl,
            ctx=ctx, layer=d_plan, draft=draft, draft_dtype=draft_dtype,
            d_hidden=d_hidden, q_lora=q_lora, kv_lora=kv_lora, rope_dim=rope_dim,
            local_q=local_q, qk_dim=qk_dim, kv_w=kv_w, nope_dim=nope_dim,
            has_idx=has_idx, is_win_cmp=is_win_cmp,
        )
        q_nope_flat = b.narrow(q_proj, axis=1, start=0, length=local_q * nope_dim) if rope_dim > 0 else q_proj
        kv_extra: tuple[tuple[PortName, TensorValue], ...] = ()
        if rope_dim > 0 and k_pe_src is not None:
            q_pe_rot, k_pe_rot = _emit_draft_rope(
                em, ctx, plan,
                b.reshape(b.narrow(q_proj, axis=1, start=local_q * nope_dim, length=local_q * rope_dim), (draft_tokens, local_q, rope_dim)),
                b.reshape(k_pe_src, (draft_tokens, 1, rope_dim)),
                d_layer_idx=d_layer_idx, draft_tokens=draft_tokens, rope_dim=rope_dim, draft_dtype=draft_dtype,
            )
            kv_extra, attn_ctrl = (() if is_win_cmp else ((PortName("k_pe"), k_pe_rot),)), (NodeId(q_pe_rot.producer),)

        kv_stored, value_view = emit_draft_mla_kv_store(
            em, ctx, kv_c, kv_extra, kv_alias=kv_alias, cap_decl=cap_decl, q_lens=q_lens, draft_tokens=draft_tokens,
            kv_lora=kv_lora, kv_w=kv_w, draft_dtype=draft_dtype, kv_dt=kv_dt,
            is_win_cmp=is_win_cmp, is_nope=is_nope,
            supports_a5_dyn=spec_policy.draft_supports_a5_dynamic_scales,
        )
        if value_view is not None:
            extra_attn_in.append((PortName("value"), value_view))
        if has_kpool and decoder.present:
            reuse = d_plan.index_share_for_mtp_iteration and d_layer_idx in selections
            pool_nodes, selected, ready = emit_mtp_keypool(
                decoder.value.layer, normed, q_normed, version=state_ver,
                previous=Slot.of(selections[d_layer_idx]) if reuse else EMPTY_SLOT, capture=cap_decl, explain=explain,
            )
            em.extend(pool_nodes)
            selections[d_layer_idx] = selected
            extra_attn_in.append((PortName("topk_indices"), selected))
            if ready.value != selected.producer:
                attn_ctrl = (*attn_ctrl, ready)
        elif has_idx:
            extra_attn_in.append((
                PortName("topk_indices"),
                _emit_draft_mla_indexer(
                    em, ctx, d_plan, normed, q_normed, eps=eps, cap_decl=cap_decl,
                    d_layer_idx=d_layer_idx, state_ver=state_ver, q_lens=q_lens, seq_lens=seq_lens,
                    draft_tokens=draft_tokens, d_hidden=d_hidden, q_lora=q_lora, draft_dtype=draft_dtype,
                    idx_heads=idx_heads, idx_dim=idx_dim, idx_topk=idx_topk, has_kpool=has_kpool,
                ),
            ))
        q_abs_3d = _draft_latent_query(
            em, q_proj, q_nope_flat, compressed=is_win_cmp, tokens=draft_tokens,
            heads=local_q, width=nope_dim, latent=kv_lora, capture=cap_decl,
        )

    page_size = ctx.kernel_block_size if use_dspark_prolog else ctx.block_size
    attn_spec = _draft_mla_kernel_spec(
        d_plan, MlaParams(kv_lora, q_lora, nope_dim, rope_dim, v_dim, absorbed=True), q_lens, seq_lens,
        page_size=page_size, physical_q=physical_q, idx_topk=idx_topk, kv_dt=kv_dt,
        attn_head_dim=kv_lora if is_nope or kv_dt == DTypeCode.INT8 else kv_w,
        draft_dtype=draft_dtype, fa_mode=fa_mode, flash=flash, use_dspark_prolog=use_dspark_prolog,
    )
    attn_name = ("latent_attention_batch" if len(q_lens) > 1 else "latent_attention0") if has_kpool else "attn"
    reads = _draft_mla_reads(ctx, attn_spec, store_port, kv_pool, layer=d_layer_idx, width=kv_w, prolog=use_dspark_prolog)
    if flash:
        (_, qr), (_, kr_plane) = extra_attn_in
        attn_3d = _emit_draft_flash_mla(em, attn_spec, q_abs_3d, qr, kv_stored, kr_plane, reads, cap_decl)
    else:
        native = Slot.of(NativeAttentionContract(
            abi=SymbolName(cann_symbols.FusedInferAttentionScore), geometry=attn_spec,
        )) if use_dspark_prolog else EMPTY_SLOT
        # NoPE SFA presents the same latent buffer as both key and value.
        # The pair has two formal operands and one resident cache allocation.
        paired_value = kv_stored if has_kpool and is_nope and kv_dt in {DTypeCode.BF16, DTypeCode.FP16} else None
        attn_3d = b.attention(
            q_abs_3d, kv_stored, paired_value, kind="mla", v_head_dim=kv_lora,
            kv_layout="PA_BBND", attention_spec=Slot.of(attn_spec), attention_contract=native,
            extra_inputs=tuple(extra_attn_in), port_geometries=reads, control_deps=attn_ctrl, name=attn_name,
            accepts_strided=True, capture=cap_decl,
        )
        seq_pairs = tuple(SequenceLengthPair(q, c) for q, c in attn_spec.sequences)
        em.flush(customize=lambda n: _finalize_draft_mla_attn_node(
            n,
            sequences=seq_pairs, kv_heads=1, page_size=page_size, kv_lora=kv_lora,
            rotary_dim=rope_dim, has_indexer=has_idx, capture=cap_decl,
            local_q=local_q, tokens=draft_tokens, idx_topk=idx_topk, nope_dim=nope_dim,
            is_win_cmp=is_win_cmp, is_nope=is_nope, kv_dtype=kv_dt, draft_dtype=draft_dtype,
            fa_quant_mode=fa_mode, dcp=ctx.scenario.parallel.dcp,
            supports_fp8_kv_compute=qc_policy.supports_fp8_kv_and_compute,
            supports_dflash_dspark=spec_policy.supports_dflash_dspark,
            writer_heads=Slot.of(physical_q) if use_dspark_prolog else EMPTY_SLOT,
        ))

    return _emit_draft_mla_output(
        em, attn_3d, decoder=decoder, local_q=local_q, physical_q=physical_q, tp=tp,
        is_win_cmp=is_win_cmp, kv_lora=kv_lora, v_dim=v_dim, d_hidden=d_hidden,
        draft_tokens=draft_tokens, draft_dtype=draft_dtype, cap_decl=cap_decl,
        draft_qmode=_draft_projection_quant(ctx, draft, d_plan, ProjectionRole.MLA_O, draft_dtype),
    )


def _emit_draft_mla_output(
    em: DraftPassEmitter, attn_3d: TensorValue, *, decoder: Slot[_DraftDecoder], local_q: int,
    physical_q: int, tp: int, is_win_cmp: bool, kv_lora: int, v_dim: int, d_hidden: int,
    draft_tokens: int, draft_dtype: DTypeCode, draft_qmode: _AttnLinearQuant, cap_decl: Slot[PhysicalCaptureDeclaration],
) -> TensorValue:
    """Remove head padding before V expansion and reduce only the projected hidden rows."""
    b = em.builder
    if physical_q > local_q:
        attn_3d = b.narrow(attn_3d, axis=1, start=0, length=local_q)
    out_lay = Slot.of(TensorLayout.contiguous((draft_tokens, local_q * v_dim)))
    if is_win_cmp:
        v_exp = b.native_vector(((PortName("x"), attn_3d),), family=OpFamilyId("view"), output_dtype=Slot.of(attn_3d.dtype), output_layout=out_lay, name="attn_out_view")[0]
        em.flush()
    else:
        v_exp_3d = b.matmul(attn_3d, weight_shape=(kv_lora, v_dim), transpose_b=False, name="v_expand", capture=cap_decl)
        em.flush(customize=lambda n: _finalize_draft_tbmm(n, tokens=draft_tokens, heads=local_q, in_dim=kv_lora, out_dim=v_dim, dt=draft_dtype))
        v_exp = b.native_vector(((PortName("x"), v_exp_3d),), family=OpFamilyId("view"), output_dtype=Slot.of(v_exp_3d.dtype), output_layout=out_lay, name="v_expand_view")[0]
        em.flush()
    o_proj = _draft_linear(em, v_exp, out_dim=d_hidden, in_dim=local_q * v_dim, qmode=draft_qmode, act_dtype=draft_dtype, name="o_proj", cap_decl=cap_decl)
    return _draft_attention_output(em, o_proj, tp, cap_decl, decoder)


def _emit_draft_gqa_block(
    em: DraftPassEmitter, ctx: ReplicaBuildContext, d_plan: LayerPlan, draft: DraftSpec, plan: SpeculativeExecutionPlan,
    hidden_in: TensorValue, *, d_layer_idx: int, state_ver: int, q_lens: tuple[int, ...], seq_lens: tuple[int, ...],
    draft_tokens: int, d_hidden: int, draft_dtype: DTypeCode, cap_decl: Slot[PhysicalCaptureDeclaration],
    prefix: str, explain: ExplainAccumulator, decoder: Slot[_DraftDecoder],
) -> TensorValue:
    b = em.builder
    tp = ctx.scenario.parallel.tp
    num_heads = d_plan.num_heads or draft.num_heads or ctx.model.num_heads
    num_kv = d_plan.num_kv_heads or draft.num_kv_heads or num_heads
    head_dim = d_plan.head_dim or draft.head_dim or ctx.model.head_dim
    local_q, local_kv = max(1, num_heads // tp), (max(1, num_kv // tp) if num_kv >= tp else 1)
    q_cols, kv_cols, rope_dim = local_q * head_dim, local_kv * head_dim, d_plan.qk_rope_head_dim or head_dim

    normed = _draft_attention_input(em, hidden_in, Slot.of(ctx.model.norm_eps), cap_decl, decoder)
    qkv = _draft_linear(
        em, normed, out_dim=q_cols + 2 * kv_cols, in_dim=d_hidden,
        qmode=_draft_projection_quant(ctx, draft, d_plan, ProjectionRole.ATTN_QKV, draft_dtype),
        act_dtype=draft_dtype, name="qkv", cap_decl=cap_decl,
    )
    v_3d = b.reshape(b.narrow(qkv, axis=1, start=q_cols + kv_cols, length=kv_cols), (draft_tokens, local_kv, head_dim))
    q = b.reshape(b.narrow(qkv, axis=1, start=0, length=q_cols), (draft_tokens, local_q, head_dim))
    k = b.reshape(b.narrow(qkv, axis=1, start=q_cols, length=kv_cols), (draft_tokens, local_kv, head_dim))
    if d_plan.qk_norm:
        q, k = (
            b.norm(x, kind="rmsnorm", eps=Slot.of(ctx.model.norm_eps), has_weight=True,
                   name=name, capture=cap_decl).normed for x, name in ((q, "q_norm"), (k, "k_norm"))
        )
        em.flush()
    q_rot, k_rot = _emit_draft_rope(
        em, ctx, plan, q, k, d_layer_idx=d_layer_idx, draft_tokens=draft_tokens,
        rope_dim=rope_dim, draft_dtype=draft_dtype,
    )

    fa_mode, kv_dt = resolve_draft_gqa_kv_quant(ctx, d_plan, draft)
    is_mxfp8_qfa = fa_mode == AttentionQuant.MXFP8_QFA.value
    kv_layout: Literal["PA_BBND", "PA_NZ"] = "PA_NZ" if is_mxfp8_qfa else "PA_BBND"
    attn_page_size = max(512, ((ctx.kernel_block_size + 511) // 512) * 512) if is_mxfp8_qfa else ctx.block_size
    key_scale: Slot[TensorValue] = EMPTY_SLOT
    if is_mxfp8_qfa:
        k_rot, v_3d, scale = draft_mx_kv_inputs(em, k_rot, v_3d, cap_decl)
        key_scale = Slot.of(scale)
    k_pool, v_pool = BufferName(f"draft.l{d_layer_idx}.kv_k"), BufferName(f"draft.l{d_layer_idx}.kv_v")
    fused_bank = draft.uses_fused_context_kv
    if fused_bank:
        kv_stored, v_3d = store_fused_gqa_rows(
            em, ctx, d_layer_idx, state_ver, q_lens, k_rot, v_3d, name="kv_cache_store", capture=cap_decl,
        )
        k_rot = kv_stored
    else:
        kv_k_id, kv_v_id = StateHandleId(f"draft.s{ctx.stage}.l{d_layer_idx}.kv_k"), StateHandleId(f"draft.s{ctx.stage}.l{d_layer_idx}.kv_v")
        b.declare_state(kv_k_id, "kv_k", initial_version=state_ver, native_layer_id=Slot.of(d_layer_idx))
        b.declare_state(kv_v_id, "kv_v", initial_version=state_ver, native_layer_id=Slot.of(d_layer_idx))
        kv_aliases = (
            b.advance_state_alias(kv_k_id, alias_kind="paged_slot_scatter", backing_pool_id=Slot.of(k_pool)),
            b.advance_state_alias(kv_v_id, alias_kind="paged_slot_scatter", backing_pool_id=Slot.of(v_pool)),
        )
        writes = tuple(
            PortFourLayerGeometry(PortName(port), "inout", paged_kv_four_layer_geometry(
                seq_lens=q_lens, num_blocks=ctx.kv_pool_num_blocks, block_size=ctx.block_size, kv_heads=local_kv,
                head_dim=head_dim, dtype=kv_dt, access_mode="write", pool_id=Slot.of(pool),
            )) for port, pool in (("kv_cache_k", k_pool), ("kv_cache_v", v_pool))
        )
        kv_stored = b.cache_store(
            k_rot, kind="cache_store", cache_kind=Slot.of("gqa"), kv_plane_count=Slot.of(2),
            kv_layout="ND" if is_mxfp8_qfa else "PA_BBND", extra_inputs=((PortName("value"), v_3d),),
            port_geometries=writes,
            state_aliases=kv_aliases, name="kv_cache_store", capture=cap_decl,
        )
        planes: tuple[StateObligationPlane, ...] = ("kv_k", "kv_v")
        if d_plan.indexer and d_plan.owns_index_k:
            planes += ("dsa_index",)
            if d_plan.index_kpool > 1 and d_plan.index_kpool_compress:
                planes += ("conv",)
        b.configure_node(
            kv_stored,
            SsaNodeContractSpec(
                logical_attrs=Slot.of(LogicalOpAttributes(state_obligation_planes=planes)),
                ports=Slot.of(OpPortContract(kv_ports=(
                    KvPortGeometry(PortName("key"), local_kv, head_dim, kv_dt),
                    KvPortGeometry(PortName("value"), local_kv, head_dim, kv_dt),
                ))) if is_mxfp8_qfa else EMPTY_SLOT,
                memory=Slot.of(OpMemoryContract(cache_source_residency=Slot.of("unresolved"))) if is_mxfp8_qfa else EMPTY_SLOT,
            ),
        )
        em.flush()

    q_attn_in = q_rot
    attn_extra: list[tuple[PortName, TensorValue]] = [] if fused_bank else [(PortName("kv_cache"), kv_stored)]
    if key_scale.present:
        scattered = draft_mx_key_scale_scatter(em, key_scale.value, page_size=attn_page_size, capture=cap_decl)
        attn_extra.append((PortName("k_scale"), scattered))
        q_pair = b.dynamic_mx_quant(
            q_rot, dtype=DTypeCode.FP8_E4M3, scale_dtype=DTypeCode.FP8_E8M0,
            group=MX_GROUP_SIZE, pack=MX_SCALE_PACK, name="q_qfa_quant", accepts_strided=True,
        )
        em.flush()
        explain.add_node(f"op:{prefix}.q_qfa_quant", "logical_op", f"L{d_layer_idx} activation quant (dynamic_mxfp8, q_qfa)", (("quant_kind", "dynamic_mxfp8"), ("payload_dtype", DTypeCode.FP8_E4M3.value)))
        explain.link("policy:model_structure", f"op:{prefix}.q_qfa_quant", "emits_activation_quant")
        q_attn_in = q_pair.payload
        attn_extra.append((PortName("q_scale"), q_pair.scale))

    eff_seq = tuple(min(c, d_plan.window) if d_plan.window > 0 else c for c in seq_lens)
    seqs = tuple((q, c) for q, c in zip(q_lens, eff_seq, strict=True))
    pages = tuple(ceil(c / attn_page_size) for _, c in seqs)
    attn_variant: Literal["gqa_decode", "gqa_mxfp8_qfa"] = "gqa_mxfp8_qfa" if is_mxfp8_qfa else "gqa_decode"
    attn_spec = AttentionKernelSpec(variant=attn_variant, phase="draft", batch_size=len(seqs), query_tokens=draft_tokens, num_q_heads=local_q, num_kv_heads=local_kv, head_dim=head_dim, v_head_dim=head_dim, sequences=seqs, causal=not d_plan.noncausal_attention, window_size=d_plan.window, kv_layout=kv_layout, kv_dtype=kv_dt, query_dtype=q_attn_in.dtype, output_dtype=draft_dtype, fa_quant_mode=fa_mode, paged=Slot.of(PagedAttentionParams(page_size=attn_page_size, block_table_cols=max(pages, default=1), page_counts=pages)))
    qfa_contract = Slot.of(NativeAttentionContract(abi=SymbolName(cann_symbols.QuantFlashAttn), geometry=attn_spec)) if is_mxfp8_qfa else EMPTY_SLOT
    reads = tuple(
        PortFourLayerGeometry(PortName(port), "input", paged_kv_four_layer_geometry(
            seq_lens=eff_seq, num_blocks=ctx.kv_pool_num_blocks, block_size=ctx.block_size, kv_heads=local_kv,
            head_dim=head_dim, dtype=kv_dt, access_mode="read", pool_id=Slot.of(pool),
        )) for port, pool in (("kv_cache_k", k_pool), ("kv_cache_v", v_pool))
    )
    attn_3d = b.attention(q_attn_in, k_rot, v_3d, kind="attention", v_head_dim=head_dim, output_dtype=Slot.of(draft_dtype), kv_layout=kv_layout, attention_spec=Slot.of(attn_spec), attention_contract=qfa_contract, extra_inputs=tuple(attn_extra), port_geometries=reads, name="attn", capture=cap_decl)
    seq_pairs = tuple(SequenceLengthPair(q, c) for q, c in seqs)

    def _finalize_gqa_attn(node: SsaOpSpec) -> SsaOpSpec:
        if node.semantic_kind not in {OpKind.ATTENTION, OpKind.GQA}:
            return node
        attn_c = replace(
            node.execution.attention,
            sequences=seq_pairs,
            kv_heads=Slot.of(local_kv),
            page_size=Slot.of(attn_page_size),
            kv_lora_rank=Slot.of(0),
            rotary_dim=Slot.of(rope_dim),
        )
        cur = replace(node, execution=replace(node.execution, attention=attn_c), capture=cap_decl if cap_decl.present else node.capture)
        if is_mxfp8_qfa:
            cur = replace(
                cur,
                semantic_kind="gqa",
                logical_attrs=replace(cur.logical_attrs, fa_quant_mode=Slot.of("mxfp8_qfa")),
                quant=replace(cur.quant, query_dtype=Slot.of(DTypeCode.FP8_E4M3), kv_cache_dtype=Slot.of(kv_dt), compute_dtype=Slot.of(DTypeCode.FP8_E4M3)),
            )
        return cur

    em.flush(customize=_finalize_gqa_attn)
    o_proj = _draft_linear(
        em, b.reshape(attn_3d, (draft_tokens, q_cols)), out_dim=d_hidden, in_dim=q_cols,
        qmode=_draft_projection_quant(ctx, draft, d_plan, ProjectionRole.ATTN_O, draft_dtype),
        act_dtype=draft_dtype, name="o_proj", cap_decl=cap_decl,
    )
    return _draft_attention_output(em, o_proj, tp, cap_decl, decoder)


def _draft_uses_mc2_protocol(
    ctx: ReplicaBuildContext, d_plan: LayerPlan, draft: DraftSpec, *,
    draft_tokens: int, ep: int, eff_mc2: int,
) -> bool:
    """Mirror main-body EP transport selection via ``MoeMechanismPolicy.select_draft_mc2_eligible``."""
    if ep <= 1:
        return False
    if eff_mc2 >= 1:
        return True
    moe_policy = ctx.scenario.stack_policy_bundle.moe
    mc = ctx.scenario.moe_comm
    rt = ctx.runtime
    sh = rt.sharding_overrides
    raw_opt_comm = ctx.scenario.spec.opt.moe_comm_mode
    explicit_comm = raw_opt_comm if is_set(raw_opt_comm) else CommKind.AUTO.value
    return moe_policy.select_draft_mc2_eligible(
        moe_policy,
        DraftMc2Context(
            is_raw_eager=not moe_policy.supports_optional_fusions,
            explicit_comm_mode=explicit_comm,
            mc_comm_mode=mc.moe_comm_mode,
            runtime_moe_recipe=rt.moe_recipe,
            sharding_comm_mode=sh.moe_comm_mode,
            dynamic_comm_disabled=sh.moe_dynamic_comm_enabled.present and not sh.moe_dynamic_comm_enabled.value,
            dp=ctx.scenario.parallel.dp,
            ep=ep,
            tp=ctx.scenario.parallel.tp,
            num_experts=d_plan.num_experts or draft.num_experts or ctx.model.num_experts,
            draft_tokens=draft_tokens,
        ),
    )


def _publish_draft_ready(spec: SsaOpSpec) -> SsaOpSpec:
    """The last draft prefill result is the actual call output, not a token proposal."""
    return replace(
        spec, published_call_output_port=Slot.of("draft_ready"), is_component_exit=True,
        ports=replace(spec.ports, published_call_output=Slot.of(PortName("draft_ready")), component_exit=Slot.of(True)),
        speculative_role=Slot.of("draft_step"),
    )


def _publish_context_ready(spec: SsaOpSpec) -> SsaOpSpec:
    """A context-only draft has a completion token with no data transfer."""
    return _publish_draft_ready(replace(
        spec, logical_outputs=(TensorSpec("draft_ready", (0,), DTypeCode.BOOL, 0),),
        execution=replace(spec.execution, lowering=replace(spec.execution.lowering, launch_count=Slot.of(0))),
    ))


def _emit_draft_router(
    em: DraftPassEmitter, ctx: ReplicaBuildContext, d_plan: LayerPlan, normed: TensorValue, *,
    d_layer_idx: int, prefix: str, d_hidden: int, draft_dtype: DTypeCode,
    num_exp: int, top_k: int, cap_decl: Slot[PhysicalCaptureDeclaration],
) -> tuple[TensorValue, TensorValue]:
    b = em.builder
    draft_tokens = normed.layout.shape[0]
    unfused = requires_unfused_gating(ctx)
    router_dtype = resolve_router_dtypes(d_plan, ctx.model, draft_dtype)[1] if unfused else draft_dtype
    router_logits = b.matmul(
        normed, weight_shape=(num_exp, d_hidden), transpose_b=True, router=num_exp > 1,
        output_dtype=Slot.of(router_dtype), name="router", capture=cap_decl,
    )
    b.configure_node(
        router_logits,
        SsaNodeContractSpec(token_work=Slot.of(OpTokenWorkContract(expected_rows=Slot.of(float(draft_tokens))))),
    )
    if unfused:
        # Draft routing honors the same explicit kernel choice as target layers.
        em.flush()
        local = replace(ctx, role="draft", active_tokens=draft_tokens, capture_decl=cap_decl)
        emitter = SinglePassFfnEmitter(LayerBuildContext(local, d_layer_idx, d_plan, ctx.stage, prefix))
        rt_weights, rt_ids = emit_unfused_gating(
            emitter, router_logits, plan=d_plan, gating_tokens=draft_tokens,
            num_experts=num_exp, top_k=top_k, r_out_dt=router_dtype,
            is_hash_table=d_plan.router_kind == RouterMode.HASH, cap_decl=cap_decl,
        )
        em.extend(tuple(emitter.nodes))
    else:
        rt_spec = MoeRoutingKernelSpec(variant="moe_gating_topk", tokens=draft_tokens, hidden_size=d_hidden, num_experts=num_exp, top_k=top_k, group_count=d_plan.router_groups or 1, group_topk=d_plan.router_group_topk or 1, norm_type="noaux_tc" if d_plan.router_noaux_tc else ("sigmoid" if d_plan.router_kind == RouterMode.SIGMOID else "softmax"), has_correction_bias=d_plan.router_noaux_tc, dtype=draft_dtype, output_dtype=draft_dtype, renormalize=d_plan.router_norm_topk, routed_scaling_factor=d_plan.routed_scaling_factor)
        rt_weights, rt_ids = b.moe_routing(router_logits, kind="moe_gating_topk", routing_spec=Slot.of(rt_spec), name="moe_gating_topk", capture=cap_decl, extra_outputs=(TensorGeometry(PortName("expert_idx"), Slot.of(DTypeCode.INT32), Slot.of((draft_tokens, top_k))),))[:2]
        em.flush()
    return rt_weights, rt_ids


def _emit_draft_ffn_block(
    em: DraftPassEmitter, ctx: ReplicaBuildContext, d_plan: LayerPlan, draft: DraftSpec,
    attn_out: TensorValue, residual_in: TensorValue, *, d_layer_idx: int, sharded: bool, prefix: str,
    d_hidden: int, draft_dtype: DTypeCode, cap_decl: Slot[PhysicalCaptureDeclaration],
    publish_hidden: bool = False,
) -> TensorValue:
    b = em.builder
    par = ctx.scenario.parallel
    tp = par.tp
    draft_tokens = attn_out.layout.shape[0]
    norm2 = b.norm(attn_out, kind="add_rmsnorm", capture=cap_decl, residual=residual_in, eps=Slot.of(ctx.model.norm_eps), has_weight=True, name="norm2")
    normed = norm2.normed
    em.flush()
    if not d_plan.uses_moe:
        # Sequence shards have different rows. Dense weights must be whole on each such rank.
        ffn_tp = 1 if sharded else tp
        local_inter = max(1, (d_plan.intermediate_size or draft.intermediate_size or ctx.model.intermediate_size) // ffn_tp)
        gate_up = _draft_linear(
            em, normed, out_dim=2 * local_inter, in_dim=d_hidden,
            qmode=_draft_projection_quant(ctx, draft, d_plan, ProjectionRole.DENSE_MLP_GATE_UP, draft_dtype),
            act_dtype=draft_dtype, name="gate_up", cap_decl=cap_decl,
        )
        act = _emit_draft_swiglu(em, gate_up, local_inter, name="swiglu", capture=cap_decl)
        down = _draft_linear(
            em, act, out_dim=d_hidden, in_dim=local_inter,
            qmode=_draft_projection_quant(ctx, draft, d_plan, ProjectionRole.DENSE_MLP_DOWN, draft_dtype),
            act_dtype=draft_dtype, name="down", cap_decl=cap_decl,
        )
        if ffn_tp > 1:
            ffn_out = b.collective(down, kind="allreduce", axis="tp", group_size=ffn_tp, name="ffn_allreduce", capture=cap_decl)
            em.flush()
        else:
            ffn_out = down
        res = b.vector_ssa((VectorTermBinding("sum_out", "binary", "add", ("x", "res"), ffn_out.layout.shape, draft_dtype),), ((PortName("x"), ffn_out), (PortName("res"), norm2.residual.value)), family=make_op_family("add"), name="ffn_residual_add", capture=cap_decl)
        em.flush(customize=_publish_draft_ready if publish_hidden else None)
        return res

    ep, eff_mc2 = par.ep, ctx.scenario.moe_comm.effective_fused_mc2
    num_exp, top_k = d_plan.num_experts or draft.num_experts or ctx.model.num_experts, d_plan.top_k or draft.top_k or ctx.model.top_k or 1
    exp_inter = d_plan.moe_intermediate_size or draft.expert_intermediate_size or d_plan.intermediate_size or 512
    local_exp, local_inter, routed_rows = max(1, num_exp // ep), max(1, exp_inter // par.etp), max(1, draft_tokens * top_k)
    base_r, rem_r = divmod(routed_rows, local_exp)
    group_rows = tuple(base_r + (1 if i < rem_r else 0) for i in range(local_exp))

    rt_weights, rt_ids = _emit_draft_router(
        em, ctx, d_plan, normed, d_layer_idx=d_layer_idx, prefix=prefix, d_hidden=d_hidden,
        draft_dtype=draft_dtype, num_exp=num_exp, top_k=top_k, cap_decl=cap_decl,
    )
    ep_routing: Slot[RoutingRealizationContract] = Slot.of(RoutingRealizationContract(contract_id=f"{ctx.stage}:{d_layer_idx}:draft:balanced_ep:{ep}", routing_policy="balanced", ep_world_size=ep, num_logical_experts=num_exp, num_physical_experts=num_exp, redundant_slots=0, top_k=top_k, global_routed_tokens=routed_rows * ep, local_input_tokens=draft_tokens, local_received_tokens=routed_rows, per_expert_token_counts=group_rows, active_experts_per_rank=sum(1 for c in group_rows if c > 0), mean_rank_received_tokens=float(routed_rows), max_rank_received_tokens=routed_rows, straggler_skew_ratio=1.0, straggler_rank_token_counts=group_rows, is_draft_layer=True, verify_width=ctx.step.verify_width, valid_tokens=draft_tokens * ep, uniform_source_assignments=(routed_rows,) * ep)) if ep > 1 else EMPTY_SLOT
    moe_policy = ctx.scenario.stack_policy_bundle.moe
    emit_a5_dyn = moe_policy.draft_mc2_emits_a5_dynamic_scales
    use_v3_mc2 = moe_policy.mc2_staged_uses_v3
    local_inv: TensorValue | None = None
    mc2_frame: TensorValue | None = None

    use_mc2 = _draft_uses_mc2_protocol(ctx, d_plan, draft, draft_tokens=draft_tokens, ep=ep, eff_mc2=eff_mc2)

    def _finalize_mc2(node: SsaOpSpec, *, stage_lbl: Literal["dispatch", "combine"]) -> SsaOpSpec:
        sym = ("MoeDistributeDispatchV3" if use_v3_mc2 else "MoeDistributeDispatchV2") if stage_lbl == CommStage.DISPATCH.value else ("MoeDistributeCombineV3" if use_v3_mc2 else "MoeDistributeCombineV2")
        nk, abi = Slot.of(SymbolName(sym)), node.logical_attrs.abi.value_or(LogicalAbiDeclaration())
        return replace(
            node,
            logical_attrs=replace(node.logical_attrs, abi=Slot.of(replace(abi, comm_stage=Slot.of(stage_lbl))), native_kind=nk, ep=Slot.of(ep), top_k=Slot.of(top_k), num_experts=Slot.of(num_exp)),
            execution=replace(node.execution, lowering=replace(node.execution.lowering, native_kind=nk), moe=replace(node.execution.moe, num_experts=Slot.of(num_exp), top_k=Slot.of(top_k), routing_realization=ep_routing)),
        )

    def _finalize_alltoall(node: SsaOpSpec, *, stage_lbl: Literal["dispatch", "combine"]) -> SsaOpSpec:
        abi = node.logical_attrs.abi.value_or(LogicalAbiDeclaration())
        return replace(
            node,
            logical_attrs=replace(node.logical_attrs, abi=Slot.of(replace(abi, moe_transport_kind=Slot.of("alltoall"), comm_stage=Slot.of(stage_lbl))), ep=Slot.of(ep), top_k=Slot.of(top_k), num_experts=Slot.of(num_exp)),
            execution=replace(node.execution, moe=replace(node.execution.moe, num_experts=Slot.of(num_exp), top_k=Slot.of(top_k), moe_transport_kind=Slot.of("alltoall"), routing_realization=ep_routing)),
        )

    if use_mc2:
        mc2_cap = max(draft_tokens * ep * min(local_exp, top_k), routed_rows)
        extra_mc2 = (
            (TensorGeometry(PortName("dynamic_scales"), Slot.of(DTypeCode.FP32), Slot.of((mc2_cap,))), TensorGeometry(PortName("assist_info_for_combine"), Slot.of(DTypeCode.INT32), Slot.of((max(routed_rows, mc2_cap * 128),))), TensorGeometry(PortName("expert_token_nums"), Slot.of(DTypeCode.INT64), Slot.of((local_exp,))), TensorGeometry(PortName("ep_recv_counts"), Slot.of(DTypeCode.INT32), Slot.of((ep,))), TensorGeometry(PortName("tp_recv_counts"), Slot.of(DTypeCode.INT32), Slot.of((1,))), TensorGeometry(PortName("expand_scales"), Slot.of(DTypeCode.FP32), Slot.of((mc2_cap,))))
            if emit_a5_dyn
            else ()
        )
        disp_spec = MoeDispatchKernelSpec(variant="mc2_dispatch", stage="dispatch", routing=ep_routing, tokens=draft_tokens, hidden_size=d_hidden, intermediate_size=local_inter, dtype=draft_dtype, dispatch_dtype=draft_dtype, combine_dtype=draft_dtype, comm_quant_mode=0)
        expert_in = b.moe_transport(normed, kind="mc2_protocol", axis="ep", world_size=ep, stage="dispatch", output_rows=Slot.of(routed_rows), family=Slot.of(make_op_family("mc2_protocol")), dispatch_spec=Slot.of(disp_spec), extra_inputs=((PortName("expert_ids"), rt_ids),), extra_outputs=extra_mc2, name="moe_dispatch", capture=cap_decl)[0]
        em.flush(customize=lambda n: _finalize_mc2(n, stage_lbl="dispatch"))
        mc2_frame = expert_in
    elif ep > 1:
        disp_spec = MoeDispatchKernelSpec(variant="moe_alltoall", stage="dispatch", routing=ep_routing, tokens=draft_tokens, hidden_size=d_hidden, intermediate_size=local_inter, dtype=draft_dtype, dispatch_dtype=draft_dtype, combine_dtype=draft_dtype)
        expert_in = b.moe_transport(normed, kind="alltoall", axis="ep", world_size=ep, stage="dispatch", output_rows=Slot.of(routed_rows), family=Slot.of(make_op_family("alltoall")), dispatch_spec=Slot.of(disp_spec), extra_inputs=((PortName("routing"), rt_ids),), name="moe_dispatch", capture=cap_decl)[0]
        em.flush(customize=lambda n: _finalize_alltoall(n, stage_lbl="dispatch"))
    else:
        pack_spec = Slot.of(MoeRoutingKernelSpec(variant="moe_init_routing_v3", tokens=draft_tokens, hidden_size=d_hidden, num_experts=num_exp, top_k=top_k, expert_range_start=0, expert_range_end=num_exp, expert_tokens_num_type="count", dtype=draft_dtype, output_dtype=draft_dtype))
        pack_call = NativeCallDeclaration(native_kinds=("aclnnMoeInitRoutingV3",), outputs=(TensorGeometry(PortName("output"), Slot.of(draft_dtype), Slot.of((routed_rows, d_hidden))), TensorGeometry(PortName("inverse_indices"), Slot.of(DTypeCode.INT32), Slot.of((routed_rows,))), TensorGeometry(PortName("expert_tokens_count"), Slot.of(DTypeCode.INT64), Slot.of((local_exp,)))))
        expert_in, local_inv = b.native_vector(((PortName("x"), normed), (PortName("expert_idx"), rt_ids)), family=make_op_family("routing"), native_call=Slot.of(pack_call), name="moe_dispatch", capture=cap_decl)[:2]
        em.flush(customize=lambda n: replace(
            n, quant=replace(n.quant, packed_layout=Slot.of("expert_grouped")),
            ports=replace(n.ports, topk_ids_producer=Slot.of(NodeId(rt_ids.producer))),
            execution=replace(n.execution, kernels=Slot.of(KernelExecutionDeclarations(routing=pack_spec))),
        ))

    exp_up = b.grouped_matmul(expert_in, weight_shape=(local_exp, 2 * local_inter, d_hidden), group_rows=group_rows, transpose_b=True, name="expert_up", capture=cap_decl)
    em.flush()
    exp_act = _emit_draft_swiglu(em, exp_up, local_inter, name="expert_swiglu", capture=cap_decl)
    exp_down = b.grouped_matmul(exp_act, weight_shape=(local_exp, d_hidden, local_inter), group_rows=group_rows, transpose_b=True, name="expert_down", capture=cap_decl)
    em.flush()
    if use_mc2:
        comb_spec = MoeDispatchKernelSpec(variant="mc2_combine", stage="combine", routing=ep_routing, tokens=draft_tokens, hidden_size=d_hidden, intermediate_size=local_inter, dtype=draft_dtype, dispatch_dtype=draft_dtype, combine_dtype=draft_dtype, comm_quant_mode=0)
        frame = ((PortName("dispatch_frame"), mc2_frame),) if mc2_frame is not None else ()
        routed_out = b.moe_transport(exp_down, kind="mc2_protocol", axis="ep", world_size=ep, stage="combine", output_rows=Slot.of(draft_tokens), family=Slot.of(make_op_family("mc2_protocol")), dispatch_spec=Slot.of(comb_spec), extra_inputs=(*frame, (PortName("weights"), rt_weights)), name="moe_combine", capture=cap_decl)[0]
        em.flush(customize=lambda n: _finalize_mc2(n, stage_lbl="combine"))
    elif ep > 1:
        comb_spec = MoeDispatchKernelSpec(variant="moe_alltoall", stage="combine", routing=ep_routing, tokens=draft_tokens, hidden_size=d_hidden, intermediate_size=local_inter, dtype=draft_dtype)
        routed_out = b.moe_transport(exp_down, kind="alltoall", axis="ep", world_size=ep, stage="combine", output_rows=Slot.of(draft_tokens), family=Slot.of(make_op_family("alltoall")), dispatch_spec=Slot.of(comb_spec), extra_inputs=((PortName("weights"), rt_weights),), name="moe_combine", capture=cap_decl)[0]
        em.flush(customize=lambda n: _finalize_alltoall(n, stage_lbl="combine"))
    else:
        assert local_inv is not None
        unpack_spec = Slot.of(MoeRoutingKernelSpec(variant="moe_unpermute_finalize", tokens=draft_tokens, hidden_size=d_hidden, num_experts=num_exp, top_k=top_k, dtype=draft_dtype, output_dtype=draft_dtype))
        unpack_call = NativeCallDeclaration(native_kinds=("aclnnMoeTokenUnpermute",), outputs=(TensorGeometry(PortName("y"), Slot.of(draft_dtype), Slot.of((draft_tokens, d_hidden))),))
        routed_out = b.native_vector(((PortName("x"), exp_down), (PortName("inverse_indices"), local_inv), (PortName("weights"), rt_weights)), family=make_op_family("routing"), native_call=Slot.of(unpack_call), name="moe_combine", capture=cap_decl)[0]
        em.flush(customize=lambda n: replace(
            n,
            execution=replace(n.execution, fusion=replace(n.execution.fusion, semantic_effects=("moe_weighted_unpermute",)), kernels=Slot.of(KernelExecutionDeclarations(routing=unpack_spec))),
        ))

    res = b.vector_ssa((VectorTermBinding("sum_out", "binary", "add", ("x", "res"), routed_out.layout.shape, draft_dtype),), ((PortName("x"), routed_out), (PortName("res"), norm2.residual.value)), family=make_op_family("add"), name="ffn_residual_add", capture=cap_decl)
    em.flush(customize=_publish_draft_ready if publish_hidden else None)
    return res


def _finalize_draft_proposals_node(
    node: SsaOpSpec, *, call_id: str, prop_shape: tuple[int, int], out_dtype: DTypeCode,
    draft_vocab: int, expands_vocab: bool, publish_proposals: bool,
) -> SsaOpSpec:
    prop_out = TensorSpec("proposals", prop_shape, out_dtype, tensor_bytes(prop_shape, out_dtype))
    exec_contract = replace(node.execution, speculation=OpSpeculationContract(draft_vocab_size=Slot.of(draft_vocab))) if expands_vocab else node.execution
    out_layout = TensorLayoutDeclaration(shape=Slot.of(prop_shape), storage_shape=Slot.of(prop_shape))
    ports = replace(
        node.ports,
        primary_output=Slot.of(PortName("proposals")),
        published_call_output=Slot.of(PortName("proposals")) if publish_proposals else EMPTY_SLOT,
        component_exit=Slot.of(True),
        output_layout=Slot.of(out_layout),
        tensor_outputs=tuple(
            replace(p, port=PortName("proposals"), dtype=Slot.of(out_dtype), shape=Slot.of(prop_shape), layout=Slot.of(out_layout), producer=Slot.of(NodeId(f"{call_id}.proposals")))
            if i == 0 else p
            for i, p in enumerate(node.ports.tensor_outputs)
        ),
    )
    return replace(
        node,
        logical_outputs=(prop_out,),
        execution=exec_contract,
        ports=ports,
        is_component_exit=True,
        published_call_output_port=Slot.of("proposals") if publish_proposals else EMPTY_SLOT,
        speculative_role=Slot.of("draft_step"),
    )


def _pad_draft_vocab_rows(
    em: DraftPassEmitter, ctx: ReplicaBuildContext, plan: SpeculativeExecutionPlan,
    value: TensorValue, cap: Slot[PhysicalCaptureDeclaration],
) -> tuple[TensorValue, bool]:
    """Agree on a local-TP row extent before the first collective.

    worker/v2/spec_decode/lmhead_tp_utils.py pads MTP to the DP request
    bound without DCP. DCP and the other methods reserve the maximum
    number of logits. Only the unpadded rows are passed to the sampler.
    """
    rows, width = value.layout.shape
    limit = ctx.scenario.capacity.max_num_seqs
    peers = tuple(sum(not v.padding for v in views) for views in ctx.request_views.values())
    if plan.archetype is SpeculationArchetype.MTP and ctx.scenario.parallel.dcp == 1:
        # The resolved per-replica views supply the shared DP request
        # bound. The upstream no-sync case uses the configured capacity.
        aligned = min(limit, max(1, max(peers))) if peers else limit
    else:
        aligned = limit * (plan.proposal_tokens + 1)
    if aligned < rows:
        raise ModelingError(f"draft_lmhead_tp_capacity_exceeded:{rows}:{aligned}")
    if aligned == rows:
        if not any(n != aligned for n in peers):
            return value, False
        # All lanes expose the same producer ports. An already aligned
        # lane is an alias and does not dispatch a device pad.
        alias = em.builder.materialize_view(value, name="lm_head_pad")
        em.flush()
        return alias, True
    shape = (aligned, width)
    call = NativeCallDeclaration(
        abi_id=Slot.of(cann_symbols.ConstantPadNd),
        native_kinds=("ConstantPadNd",),
        outputs=(TensorGeometry(PortName("output"), Slot.of(value.dtype), Slot.of(shape)),),
    )
    (padded,) = em.builder.native_vector(
        ((PortName(str(value.output)), value),), family=make_op_family("pad"),
        native_call=Slot.of(call), name="lm_head_pad", capture=cap,
    )
    em.flush()
    return padded, True


def _draft_vocab_exchange(
    b: LogicalGraphBuilder, value: TensorValue, *, rows: int, group_size: int, stride: int,
    kind: Literal["allgather", "alltoall"], name: str, capture: Slot[PhysicalCaptureDeclaration],
) -> TensorValue:
    """Gather request rows or return vocabulary columns to their owning DP lane."""
    width, dtype = value.layout.shape[-1], value.dtype
    shape = (rows * group_size, width) if kind == CommKind.ALLGATHER.value else (rows, width * group_size)
    result = b.collective(
        value, kind=kind, axis="local_tp", group_size=group_size, dim=0,
        received_extent=Slot.of(rows) if kind == CommKind.ALLTOALL.value else EMPTY_SLOT, name=name, capture=capture,
    )
    layout = TensorLayoutDeclaration(shape=Slot.of(shape), storage_shape=Slot.of(shape))
    b.configure_node(result, SsaNodeContractSpec(
        outputs_override=(TensorSpec("output", shape, dtype, tensor_bytes(shape, dtype)),),
        ports_override=Slot.of(OpPortContract(
            output_layout=Slot.of(layout),
            tensor_inputs=(TensorGeometry(PortName("x"), Slot.of(dtype), Slot.of(value.layout.shape)),),
            tensor_outputs=(TensorGeometry(PortName("output"), Slot.of(dtype), Slot.of(shape), layout=Slot.of(layout)),),
        )),
        sharding_override=Slot.of(OpShardingContract(
            group_axis=Slot.of(AxisName("local_tp")), comm_axis=Slot.of(AxisName("tp")),
            collective=Slot.of(kind), comm_group_size=Slot.of(group_size), steps=Slot.of(group_size - 1),
            wire_bytes=Slot.of(float((group_size - 1) * tensor_bytes((rows, width), dtype))),
            local_tp_width=Slot.of(group_size), local_tp_stride=Slot.of(stride),
            local_tp_applied=Slot.of(True) if kind == CommKind.ALLTOALL.value else EMPTY_SLOT,
        )),
    ))
    return replace(result, output="output", layout=TensorLayout.contiguous(shape))


def _draft_argmax(
    b: LogicalGraphBuilder, scores: TensorValue, name: str, cap_decl: Slot[PhysicalCaptureDeclaration],
    prop_shape: tuple[int, int], out_dtype: DTypeCode,
) -> TensorValue:
    """Reduce each vocabulary row to the winning token ID."""
    prop_rows, out_vocab = prop_shape
    tree = ReductionTreeSpec(
        (-1,), ReductionOrderKind.FIXED_TILE_TREE, out_vocab, out_dtype,
        RoundingMode.RNE, SaturationMode.IEEE_OVERFLOW,
    )
    selected = b.vector_ssa(
        (VectorTermBinding("argmax", "reduce", "max", ("self",), prop_shape, out_dtype,
                           result_dtype=Slot.of(DTypeCode.INT64), reduction=Slot.of(tree)),),
        ((PortName("self"), scores),), independent_rows=prop_rows,
        output_bindings=((PortName("argmax"), PortName("out")),),
        native_call=Slot.of(NativeCallDeclaration(
            abi_id=Slot.of(cann_symbols.ArgMax), native_kinds=("ArgMax",),
            inputs=(TensorGeometry(PortName("self"), Slot.of(out_dtype), Slot.of(prop_shape)),),
            outputs=(TensorGeometry(PortName("out"), Slot.of(DTypeCode.INT64), Slot.of((prop_rows,))),),
        )),
        name=name, capture=cap_decl,
    )
    return selected


def _mask_invalid_markov_scores(
    b: LogicalGraphBuilder, scores: TensorValue, m_idx: int, cap_decl: Slot[PhysicalCaptureDeclaration],
    prop_shape: tuple[int, int], out_dtype: DTypeCode,
) -> TensorValue:
    """Guard greedy sampling against NaNs before the next Markov lookup."""
    mask = b.vector_ssa(
        (VectorTermBinding("invalid", "compare", "ne", ("x1", "x2"), prop_shape, out_dtype,
                           result_dtype=Slot.of(DTypeCode.BOOL)),),
        ((PortName("x1"), scores), (PortName("x2"), scores)),
        output_bindings=((PortName("invalid"), PortName("out")),),
        native_call=Slot.of(NativeCallDeclaration(
            abi_id=Slot.of(cann_symbols.NeTensor), native_kinds=("NotEqual",),
            inputs=tuple(TensorGeometry(PortName(key), Slot.of(out_dtype), Slot.of(prop_shape))
                         for key in ("x1", "x2")),
            outputs=(TensorGeometry(PortName("out"), Slot.of(DTypeCode.BOOL), Slot.of(prop_shape)),),
        )),
        name=f"markov_nan_{m_idx}", capture=cap_decl,
    )
    # Canonical SSA excludes non-finite literals. Use the lowest
    # finite value of the score dtype for the mask cost model.
    floor = float.fromhex({
        DTypeCode.BF16: "-0x1.fep127", DTypeCode.FP16: "-0x1.ffcp15", DTypeCode.FP32: "-0x1.fffffep127",
    }[out_dtype])
    clean = b.vector_ssa(
        (VectorTermBinding("clean", "select", "where", ("mask", floor, "self"), prop_shape, out_dtype),),
        ((PortName("self"), scores), (PortName("mask"), mask)),
        native_call=Slot.of(NativeCallDeclaration(
            abi_id=Slot.of(cann_symbols.InplaceMaskedFillScalar), native_kinds=("MaskedFill",),
            inputs=(TensorGeometry(PortName("self"), Slot.of(out_dtype), Slot.of(prop_shape)),
                    TensorGeometry(PortName("mask"), Slot.of(DTypeCode.BOOL), Slot.of(prop_shape))),
            outputs=(TensorGeometry(PortName("output"), Slot.of(out_dtype), Slot.of(prop_shape)),),
        )),
        name=f"markov_mask_{m_idx}", capture=cap_decl,
    )
    return clean


def _emit_draft_proposals_head(
    ctx: ReplicaBuildContext, draft: DraftSpec, plan: SpeculativeExecutionPlan, *,
    call_id: str, step_count: int, draft_tokens: int, prop_rows: int, d_hidden: int,
    draft_dtype: DTypeCode, prev_val: TensorValue, cap_decl: Slot[PhysicalCaptureDeclaration],
    publish_proposals: bool, explain: ExplainAccumulator, publish_ready: bool = False, already_normalized: bool = False,
) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
    """Emit draft final norm, LM head, optional EAGLE3 ``d2t`` expansion or DSpark Markov head."""
    draft_vocab = draft.vocab_size or ctx.model.vocab_size
    expands_vocab = draft.kind in {DraftKind.EAGLE, DraftKind.EAGLE3} and draft_vocab < ctx.model.vocab_size
    has_markov = plan.uses_parallel_block and draft.markov_rank > 0 and draft.kind != DraftKind.DFLASH
    out_dtype, out_vocab = (DTypeCode.FP32, ctx.model.vocab_size) if expands_vocab else (draft_dtype, draft_vocab)
    prop_shape = (prop_rows, out_vocab)

    b = LogicalGraphBuilder(prefix=call_id, layer_idx=-1, role="draft", stage=ctx.stage, requests=ctx.request_ids, replica=ctx.replica, capture_intent=Slot.of(plan.draft_capture_intent))
    em = DraftPassEmitter(b, stage=ctx.stage, requests=ctx.request_ids, layer_idx=-1)
    h_in = b.input("hidden", prev_val.layout.shape, draft_dtype, producer=NodeId(prev_val.producer) if prev_val.producer else None, port=PortName(str(prev_val.output)))
    # A uniform anchor-sampled DSpark block computes all K base logits
    # together. The serial Markov updates still have one row per request.
    block_logits = (
        has_markov and draft.uses_shared_compressed_context_kv and draft.sample_from_anchor.value_or(False)
        and not publish_ready and plan.proposal_tokens > 1 and prop_rows > 0
        and draft_tokens == prop_rows * plan.proposal_tokens
        and all((v.draft_proposal_tokens or plan.proposal_tokens) == plan.proposal_tokens for v in ctx.views)
    )
    head_rows = draft_tokens if block_logits else prop_rows
    norm_capture = build_draft_capture_declaration(
        ctx.step, h_in.layout.shape[0], -1, draft_enforce_eager=plan.draft_enforce_eager,
    )
    normed = h_in if already_normalized else b.norm(
        h_in, kind="rmsnorm", capture=norm_capture, eps=Slot.of(ctx.model.norm_eps),
        has_weight=True, name="final_norm",
    ).normed
    head_capture = norm_capture if block_logits else cap_decl
    head_in = (
        b.materialize_view(b.narrow(normed, axis=0, start=0, length=head_rows), name="select_hidden")
        if normed.layout.shape[0] > head_rows
        else normed
    )
    em.flush()
    lm = resolve_vocab_parallel_plan(
        _runtime_with_scoped_vocab_tp(ctx), scope="lmhead", module_prefix="lm_head",
        model=ctx.model, machine=ctx.machine, model_scope="draft",
        disable_tp=not plan.uses_autoregressive_head,
    )
    fg, tp, shards = lm.fg_factor, lm.output_gather_tp_size, lm.shard_world_size
    cols = vocab_parallel_rows(draft_vocab, shards) if shards > 1 else draft_vocab
    aligned_rows, padded = head_rows, False
    if fg > 1:
        head_in, padded = _pad_draft_vocab_rows(em, ctx, plan, head_in, head_capture)
        aligned_rows = head_in.layout.shape[0]
        head_in = _draft_vocab_exchange(
            b, head_in, rows=aligned_rows, group_size=fg, stride=lm.stride,
            kind="allgather", name="hidden_gather", capture=head_capture,
        )
        em.flush()
    final_logits = "draft_logits" if expands_vocab or has_markov else "proposals"
    aligned = padded or cols * shards != draft_vocab
    result_name = "aligned_logits" if aligned else final_logits
    logits = b.matmul(
        head_in, weight_shape=(cols, d_hidden), transpose_b=True,
        name="lm_head" if shards > 1 or expands_vocab or has_markov else "proposals", capture=head_capture,
    )
    if fg > 1:
        em.flush()
        logits = _draft_vocab_exchange(
            b, logits, rows=aligned_rows, group_size=fg, stride=lm.stride, kind="alltoall",
            name="vocab_exchange" if tp > 1 else result_name, capture=head_capture,
        )
    if tp > 1:
        em.flush()
        logits = b.collective(
            logits, kind="allgather", axis="tp", group_size=tp, dim=1, name=result_name, capture=head_capture,
        )

    if aligned:
        em.flush()
        if aligned_rows != head_rows:
            logits = b.narrow(logits, axis=0, start=0, length=head_rows)
        if cols * shards != draft_vocab:
            logits = b.narrow(logits, axis=1, start=0, length=draft_vocab)
        logits = b.materialize_view(logits, name=final_logits)

    def _prop_customizer(node: SsaOpSpec) -> SsaOpSpec:
        proposal = _finalize_draft_proposals_node(
            node, call_id=call_id, prop_shape=prop_shape, out_dtype=out_dtype,
            draft_vocab=draft_vocab, expands_vocab=expands_vocab, publish_proposals=publish_proposals,
        )
        return _publish_draft_ready(proposal) if publish_ready else proposal

    em.flush(customize=_prop_customizer if not (expands_vocab or has_markov) else None)

    if expands_vocab:
        b.native_vector(((PortName("draft_logits"), logits),), family=make_op_family("state_scatter"), output_dtype=Slot.of(DTypeCode.FP32), name="proposals", capture=cap_decl)
        em.flush(customize=_prop_customizer)
    elif has_markov:
        cur_logits = logits
        markov_steps = max(1, plan.proposal_tokens)
        for m_idx in range(markov_steps):
            base_logits = cur_logits
            if block_logits:
                packed = b.reshape(logits, (prop_rows, markov_steps, draft_vocab))
                position = b.narrow(packed, axis=1, start=m_idx, length=1)
                base_logits = b.materialize_view(
                    b.reshape(position, prop_shape), name=f"markov_base_{m_idx}",
                )
            mk_emb = b.native_vector(((PortName("x"), b.input(f"markov_tok_{m_idx}", (prop_rows, draft.markov_rank), draft_dtype)),), family=make_op_family("embedding"), extra_deps=(NodeId(cur_logits.producer),), name=f"markov_lookup_{m_idx}", capture=cap_decl)[0]
            mk_delta = b.matmul(mk_emb, weight_shape=(draft_vocab, draft.markov_rank), transpose_b=True, name=f"markov_gemm_{m_idx}", capture=cap_decl)
            em.flush()
            is_last = m_idx + 1 == markov_steps
            cur_logits = b.vector_ssa(
                (VectorTermBinding("sum_out", "binary", "add", ("base", "delta"), (prop_rows, draft_vocab), draft_dtype),),
                ((PortName("base"), base_logits), (PortName("delta"), mk_delta)),
                family=make_op_family("add"), name="proposals" if is_last else f"markov_bias_{m_idx}", capture=cap_decl,
            )
            em.flush(customize=_prop_customizer if is_last else None)
            if block_logits:
                # K parallel base logits feed a serial chain of K greedy choices.
                # Published logits retain the block ABI. Each next lookup waits
                # for the chosen token, including the NaN guard on the score row.
                scores = cur_logits
                if is_last:
                    scores = b.input(
                        "scores", prop_shape, out_dtype, producer=NodeId(f"{call_id}.proposals"),
                        port=PortName("proposals"),
                    )
                clean = _mask_invalid_markov_scores(b, scores, m_idx, cap_decl, prop_shape, out_dtype)
                cur_logits = _draft_argmax(b, clean, f"markov_argmax_{m_idx}", cap_decl, prop_shape, out_dtype)
                if is_last:
                    b.mark_component_exit(cur_logits)
                em.flush()


    if plan.uses_autoregressive_head:
        scores = b.input(
            "scores", prop_shape, out_dtype, producer=NodeId(f"{call_id}.proposals"), port=PortName("proposals"),
        )
        selected = _draft_argmax(b, scores, "sample", cap_decl, prop_shape, out_dtype)
        b.mark_component_exit(selected)
        em.flush()
    explain.add_node(f"op:{call_id}.proposals", "logical_op", f"{plan.archetype.upper()} draft proposals head", (("draft_steps", str(step_count)), ("draft_tokens", str(draft_tokens)), ("proposal_rows", str(prop_rows)), ("expands_vocab", str(expands_vocab)), ("draft_enforce_eager", str(plan.draft_enforce_eager))))
    explain.link("policy:speculation", f"op:{call_id}.proposals", "emits_draft_proposals")
    return em.nodes(), normed


def emit_speculative_accept_and_draft(
    ctx: ReplicaBuildContext, logits_val: TensorValue, explain: ExplainAccumulator,
) -> tuple[LogicalOpNode, ...]:
    """Emit speculative acceptance node and full MTP/EAGLE/DFlash draft subgraphs."""
    sp = ctx.scenario.speculation
    if sp.method == SpeculationMode.NONE.value or sp.proposal_tokens <= 0 or not any(
        v.draft_proposal_tokens > 0 and v.samples and not v.padding for v in ctx.views
    ):
        return ()

    draft = resolve_effective_draft_spec(ctx)
    plan = resolve_speculation_plan(ctx, draft=draft)
    # Only sampled requests participate. A greedy mismatch produces the
    # replacement token immediately. Only complete prefixes read a bonus
    # row in the native resampler, including zero-draft rows in mixed steps.
    prefixes = tuple(
        (view.draft_proposal_tokens, min(accepted, view.draft_proposal_tokens))
        for view, accepted in zip(ctx.views, plan.accepted_per_seq, strict=True)
        if view.samples and not view.padding
    )
    comparisons = sum(min(proposed, accepted + 1) for proposed, accepted in prefixes)
    bonus_rows = sum(proposed == accepted for proposed, accepted in prefixes)
    accept_shape = (ctx.logit_rows, 1)
    accept_cap = (
        Slot.of(replace(
            ctx.capture_decl.value,
            graph_active_query_rows=Slot.of(ctx.logit_rows),
            graph_physical_query_rows=Slot.of(max(ctx.logit_rows, ctx.capture_decl.value.graph_physical_query_rows.value_or(ctx.logit_rows))),
        ))
        if ctx.capture_decl.present else EMPTY_SLOT
    )
    table_bytes = Slot.of(float(verify_block_table_bytes(ctx)))
    accept_node = LogicalOpNode(
        op_id="accept", semantic_kind="acceptance", layer_idx=-1, role=ctx.role,
        logical_inputs=(TensorSpec(str(logits_val.output), logits_val.layout.shape, logits_val.dtype, tensor_bytes(logits_val.layout.shape, logits_val.dtype)),),
        logical_outputs=(TensorSpec("acceptance", accept_shape, DTypeCode.FP32, tensor_bytes(accept_shape, DTypeCode.FP32)),),
        data_deps=(logits_val.producer,) if logits_val.producer else (), control_deps=(),
        quant_role="sampling", stage=ctx.stage, requests=ctx.request_ids,
        semantics=Slot.of(SpeculationSamplingSemantics("rejection_resample", False, "target_greedy", sp.proposal_tokens)),
        input_producers=((0, logits_val.producer, str(logits_val.output)),) if logits_val.producer else (),
        published_call_output_port=Slot.of("acceptance"), speculative_role=Slot.of("rejection_sample"),
        # Carry slot-buffer capacity, valid rows, and per-request bonus
        # count separately. Neither a capture bucket nor the aggregate
        # accepted length fixes the amount of work in the verifier.
        logical_attrs=LogicalOpAttributes(
            vocab_size=Slot.of(ctx.model.vocab_size), num_tokens=Slot.of(comparisons),
            k=Slot.of(sp.proposal_tokens), count=Slot.of(bonus_rows),
            elements=Slot.of(ctx.scenario.capacity.max_num_batched_tokens), selection_index_read_bytes=table_bytes,
        ),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(semantic_family=Slot.of(OpFamilyId("acceptance"))),
            attention=OpAttentionContract(
                valid_store_rows=Slot.of(ctx.active_tokens),
                selection_index_read_bytes=table_bytes,
            ),
            kernels=Slot.of(KernelExecutionDeclarations(native_requests=Slot.of(len(ctx.views)))),
            token_work=OpTokenWorkContract(
                vocab_size=Slot.of(ctx.model.vocab_size), expected_rows=Slot.of(float(ctx.logit_rows)),
                # The internal sampled-id slab is rectangular even for a ragged
                # batch. The published acceptance record stays flat per logit.
                tokens=Slot.of(comparisons), token_aligned_rows=Slot.of(len(prefixes) * (sp.proposal_tokens + 1)),
            ),
            speculation=OpSpeculationContract(consumes_rng=Slot.of(False)),
        ),
        capture=accept_cap, capture_intent=Slot.of(ctx.capture_intent),
    )
    nodes: list[LogicalOpNode] = [accept_node]
    nodes.extend(emit_kda_commits(ctx, plan, explain))
    explain.add_node("op:accept", "logical_op", f"{plan.archetype.upper()} rejection acceptance", (("method", sp.method), ("proposal_tokens", str(sp.proposal_tokens)), ("expected_acceptance_length", f"{plan.expected_acceptance_length:.2f}"), ("accepted_total", str(plan.accepted_total)), ("verify_capture_bucket", str(plan.verify_capture_bucket))))
    explain.link("policy:speculation", "op:accept", "emits_speculative_verify")

    if draft is None or not draft.layer_plans:
        return tuple(nodes)

    nodes.extend(_emit_draft_steps(ctx, draft, plan, explain, previous=NodeId(accept_node.op_id)))
    return tuple(nodes)


def _prefill_width(view: RequestView, proposal_tokens: int, limit: Slot[int]) -> int:
    if not view.samples or limit == Slot.of(1):
        return 0
    if view.next_draft_proposal_tokens.present:
        return view.next_draft_proposal_tokens.value
    if not limit.present or limit.value == 0:
        return proposal_tokens
    # Reserve the prompt sample and one target verifier token.
    return min(proposal_tokens, max(0, limit.value - 2))


def emit_prefill_draft(
    ctx: ReplicaBuildContext, hidden: TensorValue, explain: ExplainAccumulator, *, iteration: Slot[IterationPlan],
) -> tuple[LogicalOpNode, ...]:
    """Prepare the draft state even for a prompt chunk which does not sample."""
    sp = ctx.scenario.speculation
    if not ctx.model.auxiliary.present or sp.method in {SpeculationMode.NONE, SpeculationMode.NGRAM} or sp.proposal_tokens <= 0:
        return ()
    views = tuple(v for v in ctx.views if v.phase == StepKind.PREFILL.value and v.draft_prepare and not v.padding and v.q_len > 0)
    if not views:
        return ()
    draft = resolve_effective_draft_spec(ctx)
    if draft is None or not draft.layer_plans:
        return ()
    local = replace(ctx, views=views, request_ids=tuple(v.request_id for v in views))
    plan = resolve_speculation_plan(local, draft=draft)
    if draft.kind == DraftKind.DFLASH:
        builder = LogicalGraphBuilder(
            prefix="draft_prefill", layer_idx=-1, role="draft", stage=local.stage, requests=local.request_ids,
            replica=local.replica, capture_intent=Slot.of(plan.draft_capture_intent),
        )
        em = DraftPassEmitter(builder, stage=local.stage, requests=local.request_ids, layer_idx=-1)
        ready = emit_context_bank(
            em, local, draft, plan, call_id="draft_prefill", prev_dep=NodeId(hidden.producer),
            draft_dtype=resolve_dtype_code(draft.activation_dtype, ctx.act_dtype), lengths=tuple(v.q_len for v in views),
            versions=[ctx.step.state_version] * len(draft.layer_plans),
        )
        builder.sync_barrier(barrier_role="draft_ready", control_deps=ready, name="ready")
        em.flush(customize=_publish_context_ready, stamp_rows=False)
        return em.nodes()
    if iteration.present:
        limits = dict(iteration.value.output_tokens)
        widths = tuple(
            _prefill_width(v, sp.proposal_tokens, Slot.of(limits[v.request_id]) if v.request_id in limits else EMPTY_SLOT)
            for v in views
        )
    else:
        widths = (0,) * len(views)
    return _emit_draft_steps(local, draft, plan, explain, previous=NodeId(hidden.producer), prefill_widths=widths)


def _draft_call_context(
    ctx: ReplicaBuildContext, plan: SpeculativeExecutionPlan, *, q_lens: tuple[int, ...],
    seq_lens: tuple[int, ...], dtype: DTypeCode, preparing: bool, step: int, multi_module: bool,
) -> ReplicaBuildContext:
    """Bind one call's valid rows, including all DP lanes used by expert routing."""
    tokens = sum(q_lens)
    positions = tuple(total - q for q, total in zip(q_lens, seq_lens, strict=True))
    local = tuple(
        replace(view, q_len=q, context=c)
        for view, q, c in zip(ctx.views, q_lens, positions, strict=True)
    )

    def peer_rows(view: RequestView) -> int:
        if view.padding:
            return 0
        if preparing:
            if view.phase != StepKind.PREFILL.value or not view.draft_prepare:
                return 0
            if step == 0:
                return view.q_len
            return int(view.samples and view.next_draft_proposal_tokens.value_or(plan.proposal_tokens) > 0)
        if plan.uses_parallel_block and ctx.model.auxiliary.present and ctx.model.auxiliary.value.dspark.present:
            draft = ctx.model.auxiliary.value.dspark.value
            if draft.sample_from_anchor.value_or(False) and draft.kind == DraftKind.DSPARK:
                return view.draft_proposal_tokens or plan.proposal_tokens
        return view.verify_query_len if step == 0 or multi_module else 1

    peers = {
        rep: local if rep == ctx.replica else tuple(
            replace(view, q_len=q) for view in views if (q := peer_rows(view)) > 0
        )
        for rep, views in ctx.request_views.items()
    }
    return replace(
        ctx, role="draft", act_dtype=dtype, active_tokens=tokens, padded_tokens=tokens, logit_rows=len(local),
        capture_intent=plan.draft_capture_intent, views=local, request_views=peers,
        q_lens=q_lens, seq_lens=seq_lens, context_lens=positions,
        sequence_pairs=tuple(SequenceLengthPair(q, total) for q, total in zip(q_lens, seq_lens, strict=True)),
    )


def _draft_emitter(layer: LayerBuildContext) -> DraftPassEmitter:
    rctx = layer.replica_ctx
    b = LogicalGraphBuilder(
        prefix=layer.prefix, layer_idx=layer.layer_idx, role="draft", stage=layer.stage,
        requests=rctx.request_ids, replica=rctx.replica, capture_intent=Slot.of(rctx.capture_intent),
    )
    return DraftPassEmitter(b, stage=layer.stage, requests=rctx.request_ids, layer_idx=layer.layer_idx)


def _emit_draft_steps(
    ctx: ReplicaBuildContext, draft: DraftSpec, plan: SpeculativeExecutionPlan, explain: ExplainAccumulator,
    *, previous: NodeId, prefill_widths: tuple[int, ...] = (),
) -> tuple[LogicalOpNode, ...]:
    """Emit serial or parallel draft calls with a separate version clock for every layer."""
    sp = ctx.scenario.speculation
    nodes: list[LogicalOpNode] = []
    ctx = _draft_checkpoint_context(ctx, draft)
    preparing = bool(prefill_widths)
    original = ctx
    bootstrap = tuple(v for v, width in zip(ctx.views, prefill_widths, strict=True) if width) if preparing else ()
    draft_dtype, d_hidden, plans = resolve_dtype_code(draft.activation_dtype, ctx.act_dtype), draft.hidden_size or ctx.model.hidden_size, tuple(draft.layer_plans)
    is_parallel = plan.uses_parallel_block
    block_sp: Slot[SpmdPlan] = EMPTY_SLOT
    if is_parallel and draft.supports_block_sequence_parallel:
        layout = plan_spmd_sharding(ctx.step)
        if layout.uses_flashcomm1_sp:
            block_sp = Slot.of(layout)
    steps = 1 if is_parallel else max((v.draft_proposal_tokens for v in ctx.views), default=sp.proposal_tokens)
    if preparing:
        steps = max(1, max(prefill_widths))
    multi_mod = draft.kind == DraftKind.MTP and len(plans) > 1 and draft.execution_mode != DraftExecutionMode.CYCLIC_NEXTN and (draft.execution_mode == DraftExecutionMode.MULTI_MODULE_MTP or steps > 1)
    modular = len(plans) > 1 and (draft.execution_mode == DraftExecutionMode.CYCLIC_NEXTN or multi_mod)
    publish_proposals, prev_dep = ctx.model.auxiliary.present and not preparing, previous
    prev_hidden: TensorValue | None = None
    layer_vers = [ctx.step.state_version] * len(plans)
    selections: dict[int, TensorValue] = {}

    for step_idx in range(steps):
        call_id = f"draft{step_idx}"
        if preparing and step_idx == 0:
            call_id = "draft_prefill"
            q_lens = tuple(v.q_len for v in ctx.views)
            raw_ctxs = tuple(v.context for v in ctx.views)
        elif preparing:
            call_id = f"draft_prefill_step{step_idx}"
            ctx = replace(ctx, views=bootstrap, request_ids=tuple(v.request_id for v in bootstrap))
            q_lens = (1,) * len(bootstrap)
            raw_ctxs = tuple(v.context + v.q_len + step_idx - 1 for v in bootstrap)
        elif is_parallel:
            # Preserve legacy layouts when the checkpoint omits the flag.
            # DSpark can sample position zero even with a shared context KV bank.
            sample_anchor = draft.sample_from_anchor.value_or(not draft.uses_block_vocab_embedding)
            extra_anchor = 1 if draft.kind == DraftKind.DFLASH or not sample_anchor else 0
            q_lens, raw_ctxs = tuple((v.draft_proposal_tokens or sp.proposal_tokens) + extra_anchor for v in ctx.views), tuple(v.context for v in ctx.views)
        else:
            q_lens = tuple(v.verify_query_len if (step_idx == 0 or multi_mod) else 1 for v in ctx.views)
            raw_ctxs = tuple(v.context if (step_idx == 0 or multi_mod) else v.context + (v.draft_advanced_tokens or v.verify_query_len) + step_idx - 1 for v in ctx.views)
        seq_lens = tuple(cap_draft_context_len(c, q, plan.draft_max_model_len) + q for c, q in zip(raw_ctxs, q_lens, strict=True))
        draft_tokens = sum(q_lens)
        step_cap = build_draft_capture_declaration(ctx.step, draft_tokens, -1, draft_enforce_eager=plan.draft_enforce_eager)

        head_nodes, cur_hidden = _emit_draft_feature_head(ctx, draft, plan, call_id=call_id, step_idx=step_idx, draft_tokens=draft_tokens, draft_dtype=draft_dtype, prev_dep=prev_dep, prev_hidden=prev_hidden, cap_decl=step_cap, explain=explain, versions=layer_vers)
        nodes.extend(head_nodes)
        active_layers = ((step_idx % len(plans), plans[step_idx % len(plans)]),) if modular else tuple(enumerate(plans))

        call_ctx = _draft_call_context(
            ctx, plan, q_lens=q_lens, seq_lens=seq_lens, dtype=draft_dtype,
            preparing=preparing, step=step_idx, multi_module=multi_mod,
        )
        normalized = False
        for d_layer_idx, d_plan in active_layers:
            prefix = f"{call_id}.s{ctx.stage}.l{d_layer_idx}"
            layer_cap = build_draft_capture_declaration(ctx.step, draft_tokens, d_layer_idx, draft_enforce_eager=plan.draft_enforce_eager)
            b = LogicalGraphBuilder(prefix=prefix, layer_idx=d_layer_idx, role="draft", stage=ctx.stage, requests=ctx.request_ids, replica=ctx.replica, capture_intent=Slot.of(plan.draft_capture_intent))
            em = DraftPassEmitter(b, stage=ctx.stage, requests=ctx.request_ids, layer_idx=d_layer_idx)
            l_in = b.input("hidden", cur_hidden.layout.shape, draft_dtype, producer=NodeId(cur_hidden.producer) if cur_hidden.producer else None, port=PortName(str(cur_hidden.output)))
            decoder = _draft_decoder(
                call_ctx, draft, d_plan, call_id=call_id, prefix=prefix, layer_idx=d_layer_idx,
                capture=layer_cap, block_sp=block_sp, last=d_layer_idx == active_layers[-1][0],
            )
            normalized = decoder.present and decoder.value.layer.attention_input_normalized
            if decoder.present:
                l_in = decoder.value.shard(em, l_in)
            ver = layer_vers[d_layer_idx]
            if (shared_mx_block(call_ctx, draft, d_plan) and not block_sp.present and not preparing
                    and not d_plan.indexer and not d_plan.compress_ratio and not plan.draft_enforce_eager):
                # The block shares the compressed window populated by the context writer.
                # Keep the physical projection/cache/RoPE contracts of the latent-MQA layer.
                attn_ctx = LayerBuildContext(
                    replace(call_ctx, capture_decl=layer_cap), d_layer_idx, d_plan, ctx.stage, prefix,
                    draft_window_version=Slot.of(ver),
                )
                attn_nodes, attn_out = build_mla_attention_layer(attn_ctx, l_in, explain)
                em.extend(attn_nodes)
            elif d_plan.uses_mla:
                attn_out = _emit_draft_mla_block(
                    em, ctx, d_plan, draft, plan, l_in, d_layer_idx=d_layer_idx, state_ver=ver,
                    q_lens=q_lens, seq_lens=seq_lens, draft_tokens=draft_tokens, d_hidden=d_hidden,
                    draft_dtype=draft_dtype, cap_decl=layer_cap, decoder=decoder,
                    selections=selections, explain=explain,
                )
            else:
                attn_out = _emit_draft_gqa_block(
                    em, ctx, d_plan, draft, plan, l_in, d_layer_idx=d_layer_idx, state_ver=ver,
                    q_lens=q_lens, seq_lens=seq_lens, draft_tokens=draft_tokens, d_hidden=d_hidden,
                    draft_dtype=draft_dtype, cap_decl=layer_cap, prefix=prefix, explain=explain, decoder=decoder,
                )
            layer_vers[d_layer_idx] = ver + 1

            publish_hidden = preparing and not bootstrap and d_layer_idx == active_layers[-1][0]
            if decoder.present and not decoder.value.block:
                cur_hidden = _emit_mtp_moe(
                    em, decoder.value, attn_out, l_in, layer_cap, explain, publish_hidden=publish_hidden,
                )
            else:
                cur_hidden = _emit_draft_ffn_block(
                    em, ctx, d_plan, draft, attn_out, l_in, d_layer_idx=d_layer_idx,
                    sharded=block_sp.present, d_hidden=d_hidden, draft_dtype=draft_dtype, prefix=prefix,
                    cap_decl=layer_cap, publish_hidden=publish_hidden and not block_sp.present,
                )
                if decoder.present and d_layer_idx == active_layers[-1][0]:
                    cur_hidden = decoder.value.communicate(
                        em, cur_hidden, "allgather", call_id, "sp_output_gather", step_cap, publish_hidden=publish_hidden,
                    )
            nodes.extend(em.nodes())
            prev_dep = NodeId(cur_hidden.producer)

        prev_hidden = cur_hidden
        if (not preparing or bootstrap) and (plan.uses_autoregressive_head or step_idx + 1 == steps):
            prop_rows = len(bootstrap) if preparing else (
                sum(v.draft_proposal_tokens or sp.proposal_tokens for v in ctx.views)
                if draft.kind == DraftKind.DFLASH else len(ctx.views)
            )
            prop_cap = build_draft_capture_declaration(ctx.step, prop_rows, -1, draft_enforce_eager=plan.draft_enforce_eager)
            heads, normed = _emit_draft_proposals_head(
                ctx, draft, plan, call_id=call_id, step_count=steps, draft_tokens=draft_tokens,
                prop_rows=prop_rows, d_hidden=d_hidden, draft_dtype=draft_dtype, prev_val=cur_hidden,
                cap_decl=prop_cap, publish_proposals=publish_proposals and step_idx + 1 == steps,
                explain=explain, publish_ready=preparing and step_idx + 1 == steps,
                already_normalized=normalized,
            )
            nodes.extend(heads)
            # models/glm5next/mtp.py:137–142 returns the same post-norm
            # value for logits and for the next normalized-concat step.
            if draft.input_mode == DraftInputMode.NORMALIZED_CONCAT:
                prev_hidden = normed
            prev_dep = NodeId(heads[-1].op_id)
            if step_idx + 1 == steps:
                widths = prefill_widths or tuple(
                    v.next_draft_proposal_tokens.value_or(v.draft_proposal_tokens) for v in original.views
                )
                nodes.extend(emit_draft_proposal_return(
                    original, widths=widths, head=prev_dep, explain=explain, preparing=preparing,
                ))

    return tuple(nodes)


__all__ = [
    "KdaStateGeometry", "kda_record_bytes", "kda_state_geometry", "emit_prefill_draft",
    "SpeculationArchetype", "SpeculativeExecutionPlan", "align_verify_capture_bucket",
    "build_draft_capture_declaration", "build_synthetic_eagle3_gqa_draft", "cap_draft_context_len",
    "emit_conv_with_verify_transaction", "emit_kv_cache_with_verify_transaction",
    "emit_recurrent_with_verify_transaction", "emit_speculative_accept_and_draft",
    "resolve_acceptance_length", "resolve_effective_draft_spec", "resolve_speculation_plan",
    "should_emit_kv_verify_transaction", "should_emit_verify_rollback",
]
