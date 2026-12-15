# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Speculative decoding capsule: MTP, EAGLE/EAGLE3, DFlash/DSpark, and verify rollback.

[Role] Emit typed SSA ``LogicalOpNode`` graphs for speculative target verify,
  transactional state lifecycle (``StateTransactionOp`` ``begin``/``commit``/
  ``rollback`` + ``StateVersionRef`` for KV cache, GDN/KDA SSM, and Conv states
  plus executable ``recover_ssm``), rejection ``acceptance``, and full draft
  subgraphs for MTP (MLA/GQA + Dense/MoE), EAGLE/EAGLE3 (``fc`` fusion + GQA
  decoder + LM head + ``d2t`` + guarded synthetic GQA draft), and DFlash/DSpark
  (context-KV + parallel non-causal block head + Markov + ``draft_enforce_eager``).
[Invariants] Strictly L5; zero model-name branching (AG014); never self-certifies
  source obligations; all state/transaction invariants are independently verified
  by ``ir/conservation.py``; zero ``OpSpec`` or manual ``Slice``/``ViewCopy``
  emission (AG023..AG027).
[Timeouts & Locks] Pure in-memory SSA emission; no I/O or locks.
[Side-Effect Policy] Appends detached explain nodes to ``ExplainAccumulator``.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import ceil
from typing import Literal

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.catalog.companion_drafts import COMPANION_DRAFTS, CompanionDraft
from mindie_agent.sim.catalog.draft import (
    BLOCK_DRAFT_METHODS,
    FLOAT_WEIGHT_FORMATS,
    draft_quant,
    optional_draft_spec,
)
from mindie_agent.sim.catalog.draft_spec import draft_compatible_with_spec_method
from mindie_agent.sim.catalog.paired_sfa import validate_dspark_cache
from mindie_agent.sim.catalog.quant import apply_layer_quant_override
from mindie_agent.sim.hub.lowering import project_logical_nodes
from mindie_agent.sim.ir.bindings import BufferName, CacheDtypeBinding, DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_linkage import RoutingRealizationContract
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    CausalConvParams,
    GdnParams,
    KdaParams,
    MlaParams,
    MlaPrologParams,
    MoeDispatchKernelSpec,
    MoeRoutingKernelSpec,
    PagedAttentionParams,
    RecoverSsmParams,
    RecurrentKernelSpec,
    SparseIndexerKernelSpec,
    vector_cast,
)
from mindie_agent.sim.ir.logical_graph import (
    CaptureIntentSpec,
    LogicalOpNode,
    PortFourLayerGeometry,
    StateAliasSpec,
    StateHandleId,
    TensorSpec,
    TransactionId,
)
from mindie_agent.sim.ir.op_contracts import (
    AttentionTensorView,
    KvPortGeometry,
    OpQuantContract,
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
from mindie_agent.sim.ir.op_enums import CacheKind, FaQuantMode, StateObligationPlane
from mindie_agent.sim.ir.op_execution_contracts import (
    NativeAttentionContract,
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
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
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.resolve.step import ResolvedStep
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import DraftSpec, LayerPlan, LayerSequence
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue
from mindie_agent.sim.schema.workload import SYNTHETIC_EAGLE3_GQA_PROVENANCE
from mindie_agent.sim.spec.overrides import is_set, resolve_or
from mindie_agent.sim.spec.types import SpeculationMethod

from .attn_mla_indexer import build_mla_prolog_port_geometries
from .common import (
    ExplainAccumulator,
    LayerBuildContext,
    ReplicaBuildContext,
    build_capture_declaration,
    make_op_family,
    mark_structural_control_nodes_zero_kernel,
    patch_node_in_list,
    resolve_dtype_code,
    tensor_bytes,
)
from .norm_residual import (
    NormResidualContext,
    QuantActivationPolicy,
    apply_norm_patches,
    emit_quant_activation,
    make_norm_context,
)

SpeculationArchetype = Literal["none", "mtp", "eagle", "dflash", "ngram", "draft_model"]
_DraftQuantMode = Literal["none", "int8_dynamic", "mxfp8"]
_INT8_DRAFT_QMS: frozenset[str] = frozenset({
    "w4a8_dynamic", "w4a8", "w4a8c8", "w4a8_c8",
    "w8a8_dynamic", "w8a8_dyn", "w8a8_pertoken", "w8a8", "w8a8_static", "w8a8_int8", "w8a8c8", "w8a8_c8",
})
_MXFP8_DRAFT_QMS: frozenset[str] = frozenset({"mxfp8", "mxfp8_w8a8", "mxfp8_dynamic", "w8a8_mxfp8", "w8a8_mxfp"})
_EAGLE_METHODS: frozenset[str] = frozenset({"eagle", "eagle3"})
_DFLASH_KINDS: frozenset[str] = frozenset({"dflash", "dspark", "mtp_dspark"})
_MXFP8_QFA_TOKENS: frozenset[str] = frozenset({"mxfp8", "mx_fp8", "mxfp8_e4m3", "qfa", "mxfp8_qfa"})
_MXFP8_KV_TAG = "mxfp8_e4m3"
_DEFAULT_CACHE_ABI = CacheDtypeBinding(DTypeCode.BF16, EMPTY_SLOT, EMPTY_SLOT, "", "", False, "ND", "none")


def _hydrate_source_abi(node: LogicalOpNode) -> LogicalOpNode:
    proj = next(project_logical_nodes((node,), "decode", _DEFAULT_CACHE_ABI))
    return replace(node, logical_attrs=replace(node.logical_attrs, abi=proj.logical_attrs.abi))
_EAGER_CAPTURE_INTENT = CaptureIntentSpec(capture_mode="eager")
_FUSED_EH_NORM_KERNEL = "_fused_eh_norm_kernel"
_FUSED_EH_NORM_SOURCE = DeclarationSource("vllm_ascend/spec_decode/mtp_proposer.py:fused_eh_norm")
_STRUCTURAL_COMPANION_PROFILES: tuple[tuple[str, str, CompanionDraft], ...] = (
    (
        "eagle3",
        "redhatai/qwen3-8b-speculator.eagle3",
        CompanionDraft("eagle3", 1, 4096, 12288, 32, 8, 128, 32000, 40960),
    ),
    (
        "eagle3",
        "thoughtworks/minimax-m2.5-eagle3",
        CompanionDraft("eagle3", 1, 3072, 8192, 24, 8, 128, 32000, 196608, target_layers=(1, 30, 58)),
    ),
    (
        "dflash",
        "z-lab/qwen3.5-27b-dflash",
        CompanionDraft(
            "dflash", 6, 5120, 17408, 32, 8, 128, 248320, 262144,
            (1, 10, 18, 27, 35, 44, 52, 61), 4096, 16, False, full_attention_layers=(5,),
        ),
    ),
)
_EXTRA_COMPANION_DRAFTS: dict[str, CompanionDraft] = {repo: draft for _, repo, draft in _STRUCTURAL_COMPANION_PROFILES}


@dataclass(frozen=True, slots=True)
class SpeculativeExecutionPlan:
    """Resolved per-replica speculative policy, acceptance, context cap, and capture alignment."""

    method: SpeculationMethod
    archetype: SpeculationArchetype
    proposal_tokens: int
    verify_width: int
    expected_acceptance_length: float
    accepted_per_seq: tuple[int, ...]
    accepted_total: int
    proposed_total: int
    full_acceptance: bool
    draft_max_model_len: int
    draft_enforce_eager: bool
    allow_synthetic_gqa_draft: bool
    recover_ssm: bool
    verify_capture_bucket: int
    draft_capture_intent: CaptureIntentSpec


@dataclass(frozen=True, slots=True)
class _DraftAttnPatch:
    sequences: tuple[SequenceLengthPair, ...]
    kv_heads: int
    rotary_dim: int
    kv_lora_rank: Slot[int] = EMPTY_SLOT
    has_indexer: bool = False
    has_kpool_conv: bool = False
    attn_name: str = "attn"
    kv_plane: StateObligationPlane = "kv_latent"
    kv_dtype: DTypeCode = DTypeCode.BF16
    fa_quant_mode: FaQuantMode = "none"
    is_nope: bool = False
    is_window_compressed: bool = False
    local_q: int = 1
    draft_tokens: int = 1
    idx_topk: int = 2048
    draft_dtype: DTypeCode = DTypeCode.BF16
    nope_dim: int = 128
    v_dim: int = 128
    page_size: int = 0
    gqa_head_dim: int = 0
    norm_ctx: NormResidualContext | None = None
    draft_qmode: _DraftQuantMode = "none"
    prolog_spec: AttentionKernelSpec | None = None
    prolog_alias: StateAliasSpec | None = None
    prolog_geoms: tuple[PortFourLayerGeometry, ...] = ()


@dataclass(frozen=True, slots=True)
class _DraftMoePatch:
    is_moe: bool = False
    ep: int = 1
    effective_mc2: int = 0
    num_experts: int = 0
    top_k: int = 1
    is_a5: bool = False
    ep_routing: Slot[RoutingRealizationContract] = EMPTY_SLOT
    routing_ids_prod: str = ""
    local_pack_spec: Slot[MoeRoutingKernelSpec] = EMPTY_SLOT
    local_unpack_spec: Slot[MoeRoutingKernelSpec] = EMPTY_SLOT
    draft_qmode: _DraftQuantMode = "none"
    use_mc2: bool = False


def align_verify_capture_bucket(
    active_tokens: int, verify_width: int, capture_buckets: tuple[int, ...], *, enforce_eager: bool = False,
) -> int:
    """Return the smallest verify-width-aligned capture bucket covering ``active_tokens``."""
    if enforce_eager or not capture_buckets or active_tokens <= 0:
        return 0
    stride, ordered = max(1, verify_width), sorted(capture_buckets)
    for bucket in ordered:
        if bucket >= active_tokens and bucket % stride == 0:
            return bucket
    for bucket in ordered:
        lifted = ceil(bucket / stride) * stride
        if lifted >= active_tokens:
            return lifted
    return 0


def cap_draft_context_len(context_len: int, query_len: int, draft_max_model_len: int) -> int:
    """Clamp draft attention history so ``context + query <= draft_max_model_len`` when set."""
    if draft_max_model_len <= 0:
        return max(0, context_len)
    return min(max(0, context_len), max(0, draft_max_model_len - max(0, query_len)))


def resolve_acceptance_length(ctx: ReplicaBuildContext) -> float:
    """Resolve effective acceptance length prioritizing ``observed_acceptance_length``."""
    raw_spec, solved = ctx.scenario.spec.speculation, ctx.scenario.speculation
    if is_set(raw_spec.observed_acceptance_length):
        length = float(raw_spec.observed_acceptance_length)
    elif is_set(raw_spec.acceptance_length):
        length = float(raw_spec.acceptance_length)
    else:
        length = float(solved.expected_acceptance_length)
    return min(max(1.0, length), float(1 + max(0, solved.proposal_tokens)))


def build_synthetic_eagle3_gqa_draft(
    model: ModelSpec, *, tp: int = 1, max_position_embeddings: int = 0,
) -> DraftSpec:
    """Synthesize a strictly typed EAGLE3 GQA ``DraftSpec`` from target structural geometry."""
    num_heads = max(tp, model.num_heads)
    num_kv = max(1, model.num_kv_heads if model.num_kv_heads > 0 else num_heads)
    head_dim = model.head_dim if model.head_dim > 0 else max(1, model.hidden_size // max(1, num_heads))
    inter = model.intermediate_size if model.intermediate_size > 0 else model.hidden_size * 4
    plan = LayerPlan(index=0, native_layer_id=0, scope="draft", attention="gqa", architecture="gqa", ffn="dense", num_heads=num_heads, num_kv_heads=num_kv, head_dim=head_dim, intermediate_size=inter, kv_cache_elements=2 * num_kv * head_dim, kv_owner_layer_id=0)
    activation_dtype = model.activation_dtype.strip()
    kv_dtype = model.kv_dtype.strip()
    if not activation_dtype or not kv_dtype:
        raise ModelingError("synthetic_eagle3_draft_requires_declared_model_dtypes")
    draft = DraftSpec(
        kind="eagle3", layers=1, hidden_size=model.hidden_size, intermediate_size=inter, num_heads=num_heads, num_kv_heads=num_kv, head_dim=head_dim,
        q_width=num_heads * head_dim, kv_width=num_kv * head_dim, attention_kind="gqa", input_mode="concat", target_layer_ids=(0, max(0, model.layers // 2), max(0, model.layers - 1)),
        vocab_size=model.vocab_size, activation_dtype=activation_dtype, kv_dtype=kv_dtype, layer_plans=LayerSequence.from_layers((plan,)),
        execution_mode="eagle3_serial", independent_context=True, context_projection_mode="none", target_shared_embedding=True, output_head_owned=True, output_head_count=1,
        max_position_embeddings=max_position_embeddings, is_synthetic=True, draft_provenance=SYNTHETIC_EAGLE3_GQA_PROVENANCE, target_hidden_size=model.hidden_size,
    )
    draft.validate()
    return draft


def _is_block_draft(draft: DraftSpec) -> bool:
    return bool(draft.kind in _DFLASH_KINDS or draft.noncausal_query_block or draft.execution_mode == "block_dspark")


def resolve_effective_draft_spec(ctx: ReplicaBuildContext) -> DraftSpec | None:
    """Resolve active ``DraftSpec`` from model auxiliary slots, companions, or guarded synthesis."""
    sp = ctx.scenario.speculation
    method = sp.method
    if method in {"none", "ngram"} or sp.proposal_tokens <= 0:
        return None
    allow_synth = resolve_or(ctx.scenario.spec.speculation.allow_synthetic_gqa_draft, False)
    if allow_synth and ctx.scenario.admission_tier == "certified_shipping":
        raise ModelingError("synthetic_gqa_draft_forbidden_in_certified_shipping")
    if method == "mtp" and sp.proposal_tokens > 3 and ctx.model.auxiliary.present and ctx.model.auxiliary.value.dspark.present:
        raise ModelingError(f"speculative_tokens_exceed_companion_limit:mtp:k={sp.proposal_tokens}>max=3")
    eff_model = replace(ctx.model, kv_dtype=ctx.kv_dtype.value) if ctx.model.kv_dtype != ctx.kv_dtype.value else ctx.model
    draft_key = sp.draft_model.strip().lower()
    all_companions = {**COMPANION_DRAFTS, **_EXTRA_COMPANION_DRAFTS}
    if draft_key and draft_key in all_companions:
        bound = all_companions[draft_key].bind(ctx.model, draft_key)
        if draft_compatible_with_spec_method(bound, method):
            bound.validate()
            validate_dspark_cache(eff_model, ctx.scenario.parallel.dcp, bound)
            return bound
    if ctx.model.auxiliary.present:
        aux = ctx.model.auxiliary.value
        if method == "mtp" and (not aux.mtp.present) and aux.dspark.present and _is_block_draft(aux.dspark.value):
            raise ModelingError(f"speculative_contract_method_archetype_mismatch:{method}!={aux.dspark.value.kind}")
        candidates = (aux.dspark, aux.mtp) if method in BLOCK_DRAFT_METHODS else (aux.mtp, aux.dspark)
        for slot in candidates:
            if slot.present and draft_compatible_with_spec_method(slot.value, method):
                slot.value.validate()
                validate_dspark_cache(eff_model, ctx.scenario.parallel.dcp, slot.value)
                return slot.value
        if method == "mtp" and aux.mtp.present:
            return optional_draft_spec(ctx.model, "mtp")
        for slot in candidates:
            if slot.present and not allow_synth:
                raise ModelingError(f"speculative_contract_method_archetype_mismatch:{method}!={slot.value.kind}")
    target_kind = "eagle3" if method in _EAGLE_METHODS else ("dflash" if method == "dflash2" else method)
    if (not allow_synth) and target_kind in {"eagle3", "dflash", "dspark"}:
        norm_name = ctx.model.name.strip().lower().replace("_", "-")
        matches = [
            repo for repo, comp in all_companions.items()
            if comp.kind == target_kind and comp.hidden_size == ctx.model.hidden_size
        ]
        if matches:
            matches.sort(key=lambda repo: (0 if norm_name in repo.replace("_", "-") else 1, repo))
            bound = all_companions[matches[0]].bind(ctx.model, sp.draft_model or matches[0])
            if draft_compatible_with_spec_method(bound, method):
                bound.validate()
                validate_dspark_cache(eff_model, ctx.scenario.parallel.dcp, bound)
                return bound
    if allow_synth and method in _EAGLE_METHODS:
        max_pos = resolve_or(ctx.scenario.spec.speculation.draft_max_model_len, 0)
        return build_synthetic_eagle3_gqa_draft(ctx.model, tp=ctx.scenario.parallel.tp, max_position_embeddings=max_pos)
    return None


def _archetype_for(method: SpeculationMethod, draft: DraftSpec | None) -> SpeculationArchetype:
    if method in {"none", "ngram", "draft_model"}:
        return method
    if method in BLOCK_DRAFT_METHODS or (draft is not None and _is_block_draft(draft)):
        return "dflash"
    if method in _EAGLE_METHODS or (draft is not None and draft.kind in _EAGLE_METHODS):
        return "eagle"
    return "mtp"


def resolve_speculation_plan(
    ctx: ReplicaBuildContext, *, draft: DraftSpec | None = None,
) -> SpeculativeExecutionPlan:
    """Resolve full speculative policy: acceptance, context cap, capture alignment, and rollback."""
    sp, raw_sp = ctx.scenario.speculation, ctx.scenario.spec.speculation
    expected_acc = resolve_acceptance_length(ctx)
    fallback_acc = max(0, min(sp.proposal_tokens, round(expected_acc - 1.0)))
    accepted_per_seq = tuple(
        min(v.draft_proposal_tokens or sp.proposal_tokens, v.draft_accepted_tokens if v.draft_acceptance_resolved else fallback_acc)
        for v in ctx.views
    )
    accepted_total = sum(accepted_per_seq)
    proposed_total = sum(v.draft_proposal_tokens or sp.proposal_tokens for v in ctx.views)
    caps = [c for c in (resolve_or(raw_sp.draft_max_model_len, 0), draft.max_position_embeddings if draft else 0) if c > 0]
    verify_width = max(1, ctx.step.verify_width)
    verify_bucket = align_verify_capture_bucket(ctx.active_tokens, verify_width, ctx.scenario.capture.decode_capture_buckets, enforce_eager=ctx.step.capture_mode in {"none", "eager"})
    return SpeculativeExecutionPlan(
        method=sp.method, archetype=_archetype_for(sp.method, draft), proposal_tokens=sp.proposal_tokens, verify_width=verify_width,
        expected_acceptance_length=expected_acc, accepted_per_seq=accepted_per_seq, accepted_total=accepted_total, proposed_total=proposed_total,
        full_acceptance=proposed_total > 0 and accepted_total >= proposed_total, draft_max_model_len=min(caps) if caps else 0,
        draft_enforce_eager=sp.draft_enforce_eager, allow_synthetic_gqa_draft=resolve_or(raw_sp.allow_synthetic_gqa_draft, False),
        recover_ssm=sp.recover_ssm, verify_capture_bucket=verify_bucket, draft_capture_intent=_EAGER_CAPTURE_INTENT if sp.draft_enforce_eager else ctx.capture_intent,
    )


def build_draft_capture_declaration(
    step: ResolvedStep, active_tokens: int, layer_idx: int, *, draft_enforce_eager: bool,
) -> Slot[PhysicalCaptureDeclaration]:
    """Build draft ``PhysicalCaptureDeclaration``, honoring independent ``draft_enforce_eager``."""
    return EMPTY_SLOT if draft_enforce_eager else build_capture_declaration(step, active_tokens, layer_idx)


def should_emit_verify_rollback(ctx: LayerBuildContext) -> bool:
    """Return True when speculative verify triggers SSM transaction rollback on this layer."""
    spec = ctx.replica_ctx.scenario.speculation
    return spec.recover_ssm and spec.proposal_tokens > 0 and ctx.replica_ctx.step.phase == "verify"


def should_emit_kv_verify_transaction(ctx: LayerBuildContext) -> bool:
    """Return True when speculative verify wraps KV cache updates in a state transaction."""
    spec = ctx.replica_ctx.scenario.speculation
    return spec.method != "none" and spec.proposal_tokens > 0 and ctx.replica_ctx.step.phase == "verify"


def _close_state_tx(
    builder: LogicalGraphBuilder, tx_id: TransactionId, state_id: StateHandleId, *,
    do_commit: bool, accepted_total: int, control_deps: tuple[NodeId, ...], stem: str,
) -> NodeId:
    fn = builder.commit_state_transaction if do_commit else builder.rollback_state_transaction
    return fn(tx_id, state_id, accepted_tokens=Slot.of(accepted_total), control_deps=control_deps, name=f"{stem}_{'commit' if do_commit else 'rollback'}")


def emit_recurrent_with_verify_transaction(
    builder: LogicalGraphBuilder, ctx: LayerBuildContext, x_in: TensorValue, *,
    ssm_state_id: StateHandleId, ssm_pool_id: BufferName, gdn_params: GdnParams,
    state_dtype: DTypeCode, extra_inputs: tuple[tuple[PortName, TensorValue], ...],
    explain: ExplainAccumulator, kda_params: KdaParams | None = None, commit_on_full_accept: bool = False,
) -> TensorValue:
    """Emit transactional GDN/KDA recurrent scan + commit/rollback + executable ``recover_ssm``."""
    rctx, plan = ctx.replica_ctx, resolve_speculation_plan(ctx.replica_ctx)
    cap_decl = build_capture_declaration(rctx.step, rctx.active_tokens, ctx.layer_idx)
    is_kda = kda_params is not None
    tx_tag = "kda" if is_kda else "ssm"
    tx_id = TransactionId(f"{ctx.prefix}.mtp_verify_{tx_tag}_tx")
    begin_id = builder.begin_state_transaction(tx_id, ssm_state_id, control_deps=(NodeId(x_in.producer),) if x_in.producer else (), name=f"{tx_tag}_tx_begin")
    ssm_alias = builder.advance_state_alias(ssm_state_id, alias_kind="recurrent_slot_update", backing_pool_id=Slot.of(ssm_pool_id), transaction_id=Slot.of(tx_id))
    if kda_params is not None:
        rec_spec = RecurrentKernelSpec(variant="kda_recurrent_decode", lengths=rctx.q_lens, dtype=rctx.act_dtype, state_dtype=state_dtype, kda=Slot.of(kda_params))
        rec_out = builder.recurrent(x_in, kind="recurrent_scan", recurrent_spec=Slot.of(rec_spec), family=Slot.of(make_op_family("kda")), extra_inputs=extra_inputs, state_aliases=(ssm_alias,), control_deps=(begin_id,), accepts_strided=True, name="kda", capture=cap_decl)[0]
        state_elems, dims, recover_native = kda_params.heads * kda_params.dk * kda_params.dv, (kda_params.heads, kda_params.dk, kda_params.dv), "_kda_recoverssm_verify_kernel"
    else:
        rec_spec = RecurrentKernelSpec(variant="gdn_decode", lengths=rctx.q_lens, dtype=rctx.act_dtype, state_dtype=state_dtype, gdn=Slot.of(gdn_params))
        rec_out = builder.recurrent(x_in, kind="linear_attention", recurrent_spec=Slot.of(rec_spec), family=Slot.of(make_op_family("gdn")), extra_inputs=extra_inputs, state_aliases=(ssm_alias,), control_deps=(begin_id,), accepts_strided=True, name="gdn", capture=cap_decl)[0]
        state_elems, dims, recover_native = gdn_params.hv * gdn_params.dk * gdn_params.dv, (gdn_params.hv, gdn_params.dk, gdn_params.dv), "_gdn_recoverssm_verify_kernel"

    do_commit = commit_on_full_accept and plan.full_acceptance
    close_id = _close_state_tx(builder, tx_id, ssm_state_id, do_commit=do_commit, accepted_total=plan.accepted_total, control_deps=(NodeId(rec_out.producer),), stem=f"{tx_tag}_tx")
    bytes_per_seq = state_elems * (4 if state_dtype is DTypeCode.FP32 else 2)
    rec_var: Literal["recover_ssm_commit", "recover_ssm_verify"] = "recover_ssm_commit" if do_commit else "recover_ssm_verify"
    recover_spec = RecurrentKernelSpec(variant=rec_var, lengths=rctx.q_lens, dtype=rctx.act_dtype, state_dtype=state_dtype, gdn=EMPTY_SLOT if is_kda else Slot.of(gdn_params), kda=Slot.of(kda_params) if kda_params is not None else EMPTY_SLOT, recover_ssm=Slot.of(RecoverSsmParams(max_num_seqs=max(1, len(rctx.views)), mamba_block_size=0, record_bytes_per_token=max(1, bytes_per_seq // max(1, rctx.step.verify_width)), record_dtype=rctx.act_dtype, kg_dtype=state_dtype, accepted_lengths=Slot.of(plan.accepted_per_seq))))
    recovered = builder.recurrent(rec_out, kind="recover_ssm", recurrent_spec=Slot.of(recover_spec), output_ports=(PortName("out"),), family=Slot.of(make_op_family("recover_ssm")), extra_outputs=(TensorGeometry(PortName("replay"), Slot.of(DTypeCode.FP32), Slot.of((max(1, len(rctx.views)), *dims))),), native_call=Slot.of(NativeCallDeclaration(native_kinds=(recover_native,))), control_deps=(close_id,), name="recover_ssm", capture=cap_decl)[0]
    tx_action = "commit" if do_commit else "rollback"
    explain.add_node(f"op:{ctx.prefix}.recover_ssm", "logical_op", f"L{ctx.layer_idx} speculative verify {tx_tag.upper()} {tx_action}", (("transaction_id", tx_id.value), ("tx_action", tx_action), ("accepted_tokens", str(plan.accepted_total))))
    explain.link("policy:speculation", f"op:{ctx.prefix}.recover_ssm", "requires_ssm_rollback")
    return recovered


def emit_conv_with_verify_transaction(
    builder: LogicalGraphBuilder, ctx: LayerBuildContext, x_in: TensorValue, *,
    conv_state_id: StateHandleId, conv_pool_id: BufferName, conv_params: CausalConvParams,
    state_dtype: DTypeCode, explain: ExplainAccumulator, commit_on_full_accept: bool = False,
) -> tuple[TensorValue, NodeId]:
    """Emit transactional causal-conv1d update with ``begin`` and ``commit``/``rollback``."""
    rctx, plan = ctx.replica_ctx, resolve_speculation_plan(ctx.replica_ctx)
    cap_decl = build_capture_declaration(rctx.step, rctx.active_tokens, ctx.layer_idx)
    tx_id = TransactionId(f"{ctx.prefix}.verify_conv_tx")
    begin_id = builder.begin_state_transaction(tx_id, conv_state_id, control_deps=(NodeId(x_in.producer),) if x_in.producer else (), name="conv_tx_begin")
    conv_alias = builder.advance_state_alias(conv_state_id, alias_kind="recurrent_slot_update", backing_pool_id=Slot.of(conv_pool_id), transaction_id=Slot.of(tx_id))
    conv_spec = RecurrentKernelSpec(variant="causal_conv_update", lengths=rctx.q_lens, dtype=rctx.act_dtype, state_dtype=state_dtype, causal_conv=Slot.of(conv_params))
    conv_out = builder.recurrent(x_in, kind="short_convolution", recurrent_spec=Slot.of(conv_spec), family=Slot.of(make_op_family("short_convolution")), state_aliases=(conv_alias,), control_deps=(begin_id,), name="short_convolution", capture=cap_decl)[0]
    do_commit = commit_on_full_accept and plan.full_acceptance
    close_id = _close_state_tx(builder, tx_id, conv_state_id, do_commit=do_commit, accepted_total=plan.accepted_total, control_deps=(NodeId(conv_out.producer),), stem="conv_tx")
    tx_action = "commit" if do_commit else "rollback"
    explain.add_node(f"op:{ctx.prefix}.short_convolution", "logical_op", f"L{ctx.layer_idx} verify Conv state {tx_action}", (("transaction_id", tx_id.value), ("tx_action", tx_action), ("accepted_tokens", str(plan.accepted_total))))
    explain.link("policy:speculation", f"op:{ctx.prefix}.short_convolution", "requires_conv_rollback")
    return conv_out, close_id


def emit_kv_cache_with_verify_transaction(
    builder: LogicalGraphBuilder, ctx: LayerBuildContext, primary_in: TensorValue, *,
    state_ids: tuple[StateHandleId, ...], pool_ids: tuple[BufferName, ...], cache_kind: CacheKind,
    kv_plane_count: int, kv_layout: Literal["ND", "PA_BBND", "PA_NZ"],
    port_geometries: Sequence[PortFourLayerGeometry], explain: ExplainAccumulator,
    extra_inputs: Sequence[tuple[PortName, TensorValue]] = (), control_deps: Sequence[NodeId] = (),
    name: str = "kv_cache_store", commit_on_full_accept: bool = False,
    capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT,
) -> tuple[TensorValue, tuple[NodeId, ...]]:
    """Emit transactional KV/index ``cache_store`` with ``begin`` -> alias -> ``commit``/``rollback``."""
    plan = resolve_speculation_plan(ctx.replica_ctx)
    do_commit = commit_on_full_accept and plan.full_acceptance
    in_deps = tuple(control_deps) or ((NodeId(primary_in.producer),) if primary_in.producer else ())
    begins, aliases, tx_pairs = [], [], []
    for idx, (sid, pool_id) in enumerate(zip(state_ids, pool_ids, strict=True)):
        tx_id = TransactionId(f"{ctx.prefix}.{name}_tx_{idx}")
        begins.append(builder.begin_state_transaction(tx_id, sid, control_deps=in_deps, name=f"{name}_tx_begin_{idx}"))
        aliases.append(builder.advance_state_alias(sid, alias_kind="paged_slot_scatter", backing_pool_id=Slot.of(pool_id), transaction_id=Slot.of(tx_id)))
        tx_pairs.append((tx_id, sid, idx))
    kv_stored = builder.cache_store(primary_in, kind="cache_store", cache_kind=Slot.of(cache_kind), kv_plane_count=Slot.of(kv_plane_count), kv_layout=kv_layout, extra_inputs=extra_inputs, port_geometries=port_geometries, state_aliases=tuple(aliases), control_deps=tuple(begins), name=name, capture=capture)
    store_dep = (NodeId(kv_stored.producer),)
    close_ids = tuple(_close_state_tx(builder, tx_id, sid, do_commit=do_commit, accepted_total=plan.accepted_total, control_deps=store_dep, stem=f"{name}_tx_{idx}") for tx_id, sid, idx in tx_pairs)
    tx_action = "commit" if do_commit else "rollback"
    explain.add_node(f"op:{ctx.prefix}.{name}", "logical_op", f"L{ctx.layer_idx} verify KV {tx_action}", (("cache_kind", cache_kind), ("tx_action", tx_action), ("accepted_tokens", str(plan.accepted_total))))
    explain.link("policy:speculation", f"op:{ctx.prefix}.{name}", "requires_kv_transaction")
    return kv_stored, close_ids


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


def _resolve_draft_quant_mode(ctx: ReplicaBuildContext, draft: DraftSpec) -> _DraftQuantMode:
    """Resolve draft MTP linear/MoE quantization honoring checkpoint float exclusions."""
    if draft.kind != "mtp" or draft.independent_context:
        return "none"
    if ctx.model.quant.present:
        dq = draft_quant(ctx.model, draft)
        if dq.weight_format.strip().lower() in FLOAT_WEIGHT_FORMATS:
            return "none"
    qm = ctx.scenario.quant.quant_method.strip().lower()
    attn_qm = qm.split("+", 1)[0].strip() if "+" in qm else qm
    if attn_qm in _INT8_DRAFT_QMS:
        return "int8_dynamic"
    if attn_qm in _MXFP8_DRAFT_QMS:
        return "mxfp8"
    return "none"


def _draft_linear(
    b: LogicalGraphBuilder,
    x: TensorValue,
    *,
    out_dim: int,
    in_dim: int,
    qmode: _DraftQuantMode,
    act_dtype: DTypeCode,
    name: str,
    cap_decl: Slot[PhysicalCaptureDeclaration],
) -> TensorValue:
    if qmode == "int8_dynamic":
        qx = b.dynamic_quant(x, dtype=DTypeCode.INT8, scale_dtype=DTypeCode.FP32, name=f"{name}_act_quant").payload
        return b.matmul(
            qx, weight_shape=(out_dim, in_dim), transpose_b=True,
            weight_dtype=Slot.of(DTypeCode.INT8), compute_dtype=Slot.of(DTypeCode.INT8),
            output_dtype=Slot.of(act_dtype), name=name, capture=cap_decl,
        )
    if qmode == "mxfp8":
        qx = b.dynamic_mx_quant(x, dtype=DTypeCode.FP8_E4M3, scale_dtype=DTypeCode.FP8_E8M0, name=f"{name}_mx_quant").payload
        return b.matmul(
            qx, weight_shape=(out_dim, in_dim), transpose_b=True,
            weight_dtype=Slot.of(DTypeCode.FP8_E4M3), compute_dtype=Slot.of(DTypeCode.FP8_E4M3),
            output_dtype=Slot.of(act_dtype), name=name, capture=cap_decl,
        )
    return b.matmul(x, weight_shape=(out_dim, in_dim), transpose_b=True, name=name, capture=cap_decl)


def _emit_draft_swiglu(
    builder: LogicalGraphBuilder, gate_up: TensorValue, local_inter: int, *,
    name: str, capture: Slot[PhysicalCaptureDeclaration],
) -> TensorValue:
    native = NativeCallDeclaration(native_kinds=("aclnnSwiGlu",), outputs=(TensorGeometry(PortName("out"), Slot.of(gate_up.dtype), Slot.of((gate_up.layout.shape[0], local_inter))),))
    return builder.native_vector(((PortName("x"), gate_up),), family=make_op_family("swiglu"), native_call=Slot.of(native), name=name, capture=capture)[0]


def _emit_fused_eh_norm_node(
    b: LogicalGraphBuilder, emb_val: TensorValue, hid_val: TensorValue, *,
    rows: int, hidden: int, dtype: DTypeCode, eps: float, cap_decl: Slot[PhysicalCaptureDeclaration],
) -> TensorValue:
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
    return b.vector_ssa(
        terms, ((PortName("pos_ptr"), pos_in), (PortName("embeds_ptr"), emb_val), (PortName("prev_ptr"), hid_val), (PortName("enorm_w_ptr"), ew_in), (PortName("hnorm_w_ptr"), hw_in)),
        output_bindings=((PortName("out_ptr"), PortName("out_ptr")),), independent_rows=rows, family=make_op_family("rmsnorm"), name="eh_norm", capture=cap_decl,
    )


def _patch_fused_eh_norm(nodes: list[LogicalOpNode], op_id: str, out_shape: tuple[int, int]) -> None:
    sym = SymbolName(_FUSED_EH_NORM_KERNEL)
    for idx, node in enumerate(nodes):
        if node.op_id != op_id:
            continue
        out_layout = TensorLayoutDeclaration(shape=Slot.of(out_shape), storage_shape=Slot.of(out_shape))
        ports = replace(node.ports, output_layout=Slot.of(out_layout))
        native_call = NativeCallDeclaration(abi_id=Slot.of(_FUSED_EH_NORM_KERNEL), source=Slot.of(_FUSED_EH_NORM_SOURCE), inputs=ports.tensor_inputs, outputs=ports.tensor_outputs, native_kinds=(_FUSED_EH_NORM_KERNEL,))
        nodes[idx] = replace(node, ports=ports, execution=replace(node.execution, lowering=OpLoweringContract(native_kind=Slot.of(sym), implementation=Slot.of(_FUSED_EH_NORM_KERNEL), native_kinds=(sym,), native_source=Slot.of(_FUSED_EH_NORM_SOURCE), native_call=Slot.of(native_call), native_implementation=Slot.of(native_call)), pointwise=OpPointwiseContract(norm_type=Slot.of("rmsnorm"), reduction_width=Slot.of(out_shape[1] // 2))))
        break


def _stamp_draft_expected_rows(nodes: list[LogicalOpNode]) -> None:
    """Stamp explicit ``expected_rows`` on draft compute/quant ops so capture geometry preserves row shapes."""
    for idx, node in enumerate(nodes):
        if node.execution.token_work.expected_rows.present:
            continue
        if not node.logical_outputs or not node.logical_outputs[0].shape:
            continue
        if node.semantic_kind in {"gemm", "grouped_gemm", "quantize", "norm", "add_rmsnorm", "elementwise", "mla_prolog"}:
            rows = float(node.logical_outputs[0].shape[0])
            nodes[idx] = replace(
                node,
                execution=replace(node.execution, token_work=replace(node.execution.token_work, expected_rows=Slot.of(rows))),
            )


def _emit_draft_feature_head(
    ctx: ReplicaBuildContext, draft: DraftSpec, plan: SpeculativeExecutionPlan, *,
    call_id: str, step_idx: int, draft_tokens: int, draft_dtype: DTypeCode, prev_dep: NodeId,
    prev_hidden: TensorValue | None, cap_decl: Slot[PhysicalCaptureDeclaration], explain: ExplainAccumulator,
) -> tuple[list[LogicalOpNode], TensorValue]:
    """Emit MTP hidden/embed head, EAGLE/EAGLE3 ``fc`` fusion, or DFlash/DSpark context-KV prefix."""
    d_hidden, target_hidden, tp = draft.hidden_size or ctx.model.hidden_size, draft.target_hidden_size or ctx.model.hidden_size, ctx.scenario.parallel.tp
    eps = Slot.of(ctx.model.norm_eps)
    b = LogicalGraphBuilder(prefix=call_id, layer_idx=-1, role="draft", stage=ctx.stage, requests=ctx.request_ids, replica=ctx.replica, capture_intent=Slot.of(plan.draft_capture_intent))

    if plan.archetype == "eagle":
        if step_idx == 0:
            fc_in = draft.input_width or ((3 if draft.kind == "eagle3" else 2) * target_hidden)
            rep_fc = bool(draft.feature_projection_replicated) or tp == 1
            fc_cols = d_hidden if rep_fc else max(1, ceil(d_hidden / tp))
            fc_out = b.matmul(b.input(f"{call_id}_target_features", (draft_tokens, fc_in), draft_dtype), weight_shape=(fc_cols, fc_in), transpose_b=True, control_deps=(prev_dep,), name="fc", capture=cap_decl)
            fused = b.collective(fc_out, kind="allgather", axis="tp", group_size=tp, dim=1, name="fc_gather", capture=cap_decl) if tp > 1 and not rep_fc else fc_out
            explain.add_node(f"op:{call_id}.fc", "logical_op", "EAGLE feature fusion", (("input_width", str(fc_in)), ("draft_hidden", str(d_hidden))))
            explain.link("policy:speculation", f"op:{call_id}.fc", "emits_eagle_feature_fusion")
            return list(b.emit_logical_nodes(stage=ctx.stage, requests=ctx.request_ids, layer_idx=-1, phase="draft")), fused
        assert prev_hidden is not None
        prev_t = b.input("prev_hidden", prev_hidden.layout.shape, draft_dtype, producer=NodeId(prev_hidden.producer), port=PortName(str(prev_hidden.output)))
        if prev_t.layout.shape[0] > draft_tokens:
            step_in = b.narrow(prev_t, axis=0, start=0, length=draft_tokens)
        elif prev_t.layout.shape[0] == draft_tokens:
            step_in = prev_t
        else:
            step_in = b.input(f"{call_id}_prev_expanded", (draft_tokens, prev_t.layout.shape[-1]), draft_dtype)
        normed = b.norm(step_in, kind="rmsnorm", eps=eps, has_weight=True, name="step_norm").normed
        head_nodes = list(b.emit_logical_nodes(stage=ctx.stage, requests=ctx.request_ids, layer_idx=-1, phase="draft"))
        _stamp_draft_expected_rows(head_nodes)
        return head_nodes, normed

    if plan.archetype == "dflash":
        feat_rows, in_width = sum(v.verify_query_len for v in ctx.views), draft.input_width or (max(1, len(draft.target_layer_ids)) * target_hidden)
        feat_cap = build_draft_capture_declaration(ctx.step, feat_rows, -1, draft_enforce_eager=plan.draft_enforce_eager)
        main_norm = b.norm(b.matmul(b.input(f"{call_id}_target_features", (feat_rows, in_width), draft_dtype), weight_shape=(d_hidden, in_width), transpose_b=True, control_deps=(prev_dep,), name="context_features", capture=feat_cap), kind="rmsnorm", eps=eps, has_weight=True, name="main_norm").normed
        ctx_ready, ctx_mode = NodeId(main_norm.producer), (draft.context_projection_mode or "none").strip()
        if ctx_mode == "shared_compressed_kv":
            ctx_ready = NodeId(b.matmul(main_norm, weight_shape=(max(1, draft.layers) * (draft.kv_lora_rank or draft.kv_width or d_hidden), d_hidden), transpose_b=True, name="context_wkv_proj", capture=feat_cap).producer)
        elif ctx_mode == "fused_kv_bank":
            kv_heads, head_dim = draft.num_kv_heads or draft.num_heads or ctx.model.num_kv_heads, draft.head_dim or ctx.model.head_dim
            local_kv = max(1, kv_heads // tp) if kv_heads >= tp else 1
            ctx_ready = NodeId(b.matmul(main_norm, weight_shape=(2 * max(1, draft.layers) * local_kv * head_dim, d_hidden), transpose_b=True, name="context_kv_bank", capture=feat_cap).producer)
        q_emb = b.native_vector(((PortName("x"), b.input(f"{call_id}_query_ids", (draft_tokens, d_hidden), draft_dtype)),), family=make_op_family("embedding"), extra_deps=(ctx_ready,), name="query_embedding", capture=cap_decl)[0]
        explain.add_node(f"op:{call_id}.query_embedding", "logical_op", "DFlash/DSpark parallel block head", (("context_projection_mode", ctx_mode), ("block_tokens", str(draft_tokens)), ("draft_enforce_eager", str(plan.draft_enforce_eager))))
        explain.link("policy:speculation", f"op:{call_id}.query_embedding", "emits_dflash_block_head")
        return list(b.emit_logical_nodes(stage=ctx.stage, requests=ctx.request_ids, layer_idx=-1, phase="draft")), q_emb

    row_shape = (draft_tokens, d_hidden)
    emb_val = b.native_vector(((PortName("x"), b.input(f"{call_id}_embed_ids", row_shape, draft_dtype)),), family=make_op_family("embedding"), extra_deps=(prev_dep,), name="embed", capture=cap_decl)[0]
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

    patched_eh = False
    if draft.input_mode == "dual_normalized":
        e_p = b.matmul(b.norm(emb_val, kind="rmsnorm", eps=eps, has_weight=True, name="enorm").normed, weight_shape=(d_hidden, d_hidden), transpose_b=True, name="embed_proj", capture=cap_decl)
        h_in = b.norm(hid_val, kind="rmsnorm", eps=eps, has_weight=True, name="hnorm").normed if hid_val.producer else hid_val
        h_p = b.matmul(h_in, weight_shape=(d_hidden, d_hidden), transpose_b=True, control_deps=(prev_dep,), name="hidden_proj", capture=cap_decl)
        fused = b.vector_ssa((VectorTermBinding("sum_out", "binary", "add", ("e", "h"), e_p.layout.shape, draft_dtype),), ((PortName("e"), e_p), (PortName("h"), h_p)), family=make_op_family("add"), name="eh_proj", capture=cap_decl)
    elif draft.input_mode == "normalized_concat":
        eh_norm = _emit_fused_eh_norm_node(b, emb_val, hid_val, rows=draft_tokens, hidden=d_hidden, dtype=draft_dtype, eps=ctx.model.norm_eps, cap_decl=cap_decl)
        fused = b.matmul(eh_norm, weight_shape=(d_hidden, 2 * d_hidden), transpose_b=True, name="eh_proj", capture=cap_decl)
        patched_eh = True
    else:
        eh_in = b.input(f"{call_id}_eh_concat", (draft_tokens, 2 * d_hidden), draft_dtype)
        rep_fc = bool(draft.feature_projection_replicated) or tp == 1
        fc_cols = d_hidden if rep_fc else max(1, ceil(d_hidden / tp))
        eh_deps = (NodeId(emb_val.producer),) + ((NodeId(hid_val.producer),) if hid_val.producer else ())
        eh_out = b.matmul(eh_in, weight_shape=(fc_cols, 2 * d_hidden), transpose_b=True, control_deps=eh_deps, name="eh_proj", capture=cap_decl)
        fused = b.collective(eh_out, kind="allgather", axis="tp", group_size=tp, dim=1, name="eh_proj_gather", capture=cap_decl) if tp > 1 and not rep_fc else eh_out
    head_nodes = list(b.emit_logical_nodes(stage=ctx.stage, requests=ctx.request_ids, layer_idx=-1, phase="draft"))
    if patched_eh:
        _patch_fused_eh_norm(head_nodes, f"{call_id}.eh_norm", (draft_tokens, 2 * d_hidden))
    _stamp_draft_expected_rows(head_nodes)
    explain.add_node(f"op:{call_id}.eh_proj", "logical_op", f"MTP step {step_idx} feature head", (("input_mode", draft.input_mode), ("draft_tokens", str(draft_tokens))))
    explain.link("policy:speculation", f"op:{call_id}.eh_proj", "emits_mtp_feature_head")
    return head_nodes, fused


def _emit_draft_rope(
    b: LogicalGraphBuilder, ctx: ReplicaBuildContext, plan: SpeculativeExecutionPlan,
    q_3d: TensorValue, k_3d: TensorValue, *, d_layer_idx: int, draft_tokens: int, rope_dim: int, draft_dtype: DTypeCode,
) -> tuple[TensorValue, TensorValue]:
    sincos_4d = rotary_sincos_four_layer_geometry(tokens=draft_tokens, rope_dim=rope_dim, dtype=draft_dtype, max_positions=Slot.of(plan.draft_max_model_len or ctx.scenario.capacity.max_model_len), pool_id=Slot.of(BufferName(f"draft.l{d_layer_idx}.rope_sincos_pool")))
    q_rot, k_rot = b.rotary(q_3d, k_3d, mode="apply_qk", rope_dim=rope_dim, name="rope", port_geometries=(PortFourLayerGeometry(PortName("cos"), "input", sincos_4d), PortFourLayerGeometry(PortName("sin"), "input", sincos_4d)))[:2]
    return q_rot, k_rot


def _emit_draft_mla_block(
    b: LogicalGraphBuilder, ctx: ReplicaBuildContext, d_plan: LayerPlan, draft: DraftSpec, plan: SpeculativeExecutionPlan,
    hidden_in: TensorValue, *, d_layer_idx: int, state_ver: int, q_lens: tuple[int, ...], seq_lens: tuple[int, ...],
    draft_tokens: int, d_hidden: int, draft_dtype: DTypeCode, cap_decl: Slot[PhysicalCaptureDeclaration],
    draft_qmode: _DraftQuantMode = "none",
) -> tuple[TensorValue, _DraftAttnPatch]:
    tp, eps = ctx.scenario.parallel.tp, Slot.of(ctx.model.norm_eps)
    kv_dt = resolve_dtype_code(draft.kv_dtype, ctx.kv_dtype)
    local_q, q_lora, kv_lora = max(1, (d_plan.num_heads or ctx.model.num_heads) // tp), d_plan.q_lora_rank, d_plan.kv_lora_rank or 512
    is_win_cmp = d_plan.cache_kind == "window_compressed" or d_plan.mla_variant == "latent_mqa"
    is_nope = bool(d_plan.mla_use_nope) or (d_plan.qk_rope_head_dim == 0 and d_plan.mla_variant == "latent_mla")
    nope_dim, rope_dim = d_plan.qk_nope_head_dim or 128, 0 if is_nope else (d_plan.qk_rope_head_dim or 64)
    v_dim, qk_dim = d_plan.v_head_dim or (kv_lora if is_win_cmp else nope_dim), nope_dim + rope_dim
    kv_w = kv_lora if is_win_cmp else (kv_lora + rope_dim)
    has_idx, idx_heads, idx_dim, idx_topk = bool(d_plan.indexer), d_plan.index_heads or 64, d_plan.index_dim or 128, d_plan.index_topk or 2048
    has_kpool = has_idx and d_plan.index_kpool > 1 and bool(d_plan.index_kpool_compress)
    fa_mode: Literal["none", "int8_c8", "fp8"] = "int8_c8" if kv_dt == DTypeCode.INT8 else ("fp8" if kv_dt == DTypeCode.FP8_E4M3 else "none")
    kv_plane: StateObligationPlane = "local_window_kv" if is_win_cmp else "kv_latent"

    normed = b.norm(hidden_in, kind="rmsnorm", eps=eps, has_weight=True, name="norm1").normed
    use_dspark_prolog = (
        (draft.context_projection_mode or "").strip() == "mla_prolog"
        and ctx.scenario.hardware.arch_family == "A5"
        and (not is_win_cmp) and (not is_nope) and (not has_idx)
        and kv_dt == DTypeCode.BF16 and draft_dtype == DTypeCode.BF16
        and q_lora in {1536, 2048} and kv_lora == 512 and rope_dim == 64
        and nope_dim in {128, 192}
        and d_hidden in {1024, 2048, 3072, 4096, 5120, 6144, 7168, 7680, 8192}
    )
    kv_sid = StateHandleId(f"draft.s{ctx.stage}.l{d_layer_idx}.{kv_plane}")
    kv_pool = BufferName(f"draft.l{d_layer_idx}.{'mqsmla_window_pool' if is_win_cmp else 'mla_kv_pool'}")
    b.declare_state(kv_sid, kv_plane, initial_version=state_ver, native_layer_id=Slot.of(d_layer_idx))
    kv_alias = b.advance_state_alias(kv_sid, alias_kind="paged_slot_scatter", backing_pool_id=Slot.of(kv_pool))
    store_port = PortName("ori_kv") if is_win_cmp else PortName("kv_cache")
    extra_attn_in: list[tuple[PortName, TensorValue]] = []
    attn_ctrl: tuple[NodeId, ...] = ()
    prolog_spec: AttentionKernelSpec | None = None
    prolog_alias: StateAliasSpec | None = None
    prolog_geoms: tuple[PortFourLayerGeometry, ...] = ()

    if use_dspark_prolog:
        prolog_sym = cann_symbols.MlaPrologV3WeightNz
        out_call = NativeCallDeclaration(
            outputs=(
                TensorGeometry(PortName("query_out"), Slot.of(DTypeCode.BF16), Slot.of((draft_tokens, local_q, kv_lora))),
                TensorGeometry(PortName("query_rope_out"), Slot.of(DTypeCode.BF16), Slot.of((draft_tokens, local_q, rope_dim))),
                TensorGeometry(PortName("query_norm_out"), Slot.of(DTypeCode.BF16), Slot.of((draft_tokens, q_lora))),
                TensorGeometry(PortName("dequant_scale_q_norm_out"), Slot.of(DTypeCode.FP32), Slot.of((draft_tokens, 1))),
            ),
            native_kinds=(prolog_sym,),
        )
        prolog_outs = b.native_vector(
            inputs=((PortName("token_x"), normed),),
            family=OpFamilyId("mla_prolog"),
            native_call=Slot.of(out_call),
            name="mla_prolog.native",
            capture=cap_decl,
        )
        q_abs_3d, q_rope_out, _q_normed_p, _q_sc_p = prolog_outs
        kv_stored = q_rope_out
        attn_ctrl = (NodeId(q_rope_out.producer),)
        prolog_geoms = build_mla_prolog_port_geometries(
            prefix=f"draft.s{ctx.stage}.l{d_layer_idx}",
            tokens=draft_tokens, q_lens=q_lens, local_q_heads=local_q,
            kv_lora=kv_lora, rope_dim=rope_dim,
            num_blocks=ctx.kv_pool_num_blocks, block_size=ctx.block_size,
            max_model_len=ctx.scenario.capacity.max_model_len,
            act_dtype=DTypeCode.BF16, kv_dtype=kv_dt,
            prolog_mode="prolog_v3", do_rope=True,
        )
        prolog_spec = AttentionKernelSpec(
            variant="mla_prolog", phase="decode", batch_size=max(1, len(q_lens)), query_tokens=draft_tokens,
            num_q_heads=local_q, num_kv_heads=1, head_dim=kv_w, v_head_dim=kv_lora,
            sequences=tuple((q, q) for q in q_lens), causal=False, kv_layout="PA_BSND",
            kv_dtype=kv_dt, query_dtype=DTypeCode.BF16, output_dtype=DTypeCode.BF16, fa_quant_mode="none",
            mla=Slot.of(MlaParams(kv_lora, q_lora, nope_dim, rope_dim, v_dim, absorbed=True)),
            prolog=Slot.of(MlaPrologParams(
                hidden_size=d_hidden, q_lora_rank=q_lora, kv_lora_rank=kv_lora,
                qk_nope_head_dim=nope_dim, qk_rope_head_dim=rope_dim,
                weight_quant_mode=0, kv_cache_quant_mode=0, query_quant_mode=0,
                cache_mode="paged", do_rope=True, batch_seq_fused=False,
                emit_query_norm_out=False,
            )),
            paged=Slot.of(PagedAttentionParams(page_size=ctx.block_size)),
        )
        prolog_alias = kv_alias
    else:
        if draft_qmode != "none" and q_lora > 0 and has_idx and not is_win_cmp:
            qkv_a = _draft_linear(b, normed, out_dim=q_lora + kv_w, in_dim=d_hidden, qmode=draft_qmode, act_dtype=draft_dtype, name="qkv_a_proj", cap_decl=cap_decl)
            q_normed = b.norm(b.narrow(qkv_a, axis=1, start=0, length=q_lora), kind="rmsnorm", eps=eps, has_weight=True, name="q_norm").normed
            q_proj = _draft_linear(b, q_normed, out_dim=local_q * qk_dim, in_dim=q_lora, qmode=draft_qmode, act_dtype=draft_dtype, name="q_b", cap_decl=cap_decl)
            kv_c = b.norm(b.narrow(qkv_a, axis=1, start=q_lora, length=kv_lora), kind="rmsnorm", eps=eps, has_weight=True, name="kv_norm").normed
            k_pe_src = b.narrow(qkv_a, axis=1, start=q_lora + kv_lora, length=rope_dim) if rope_dim > 0 else None
        else:
            if q_lora > 0:
                q_normed = b.norm(_draft_linear(b, normed, out_dim=q_lora, in_dim=d_hidden, qmode=draft_qmode, act_dtype=draft_dtype, name="q_a", cap_decl=cap_decl), kind="rmsnorm", eps=eps, has_weight=True, name="q_norm").normed
                q_proj = _draft_linear(b, q_normed, out_dim=local_q * qk_dim, in_dim=q_lora, qmode=draft_qmode, act_dtype=draft_dtype, name="q_b", cap_decl=cap_decl)
            else:
                q_normed, q_proj = normed, _draft_linear(b, normed, out_dim=local_q * qk_dim, in_dim=d_hidden, qmode=draft_qmode, act_dtype=draft_dtype, name="q_proj", cap_decl=cap_decl)
            kv_a = _draft_linear(b, normed, out_dim=kv_w, in_dim=d_hidden, qmode=draft_qmode, act_dtype=draft_dtype, name="kv_a", cap_decl=cap_decl)
            if is_win_cmp:
                kv_c = b.norm(kv_a, kind="rmsnorm", eps=eps, has_weight=True, name="kv_norm").normed
                k_pe_src = b.narrow(kv_c, axis=1, start=nope_dim, length=rope_dim) if rope_dim > 0 else None
            else:
                kv_c = b.norm(b.narrow(kv_a, axis=1, start=0, length=kv_lora) if rope_dim > 0 else kv_a, kind="rmsnorm", eps=eps, has_weight=True, name="kv_norm").normed
                k_pe_src = b.narrow(kv_a, axis=1, start=kv_lora, length=rope_dim) if rope_dim > 0 else None
        q_nope_flat = b.narrow(q_proj, axis=1, start=0, length=local_q * nope_dim) if rope_dim > 0 else q_proj
        kv_extra: tuple[tuple[PortName, TensorValue], ...] = ()
        if rope_dim > 0 and k_pe_src is not None:
            q_pe_rot, k_pe_rot = _emit_draft_rope(b, ctx, plan, b.reshape(b.narrow(q_proj, axis=1, start=local_q * nope_dim, length=local_q * rope_dim), (draft_tokens, local_q, rope_dim)), b.reshape(k_pe_src, (draft_tokens, 1, rope_dim)), d_layer_idx=d_layer_idx, draft_tokens=draft_tokens, rope_dim=rope_dim, draft_dtype=draft_dtype)
            kv_extra, attn_ctrl = (() if is_win_cmp else ((PortName("k_pe"), k_pe_rot),)), (NodeId(q_pe_rot.producer),)

        kv_w_geom = paged_kv_four_layer_geometry(seq_lens=q_lens, num_blocks=ctx.kv_pool_num_blocks, block_size=ctx.block_size, kv_heads=1, head_dim=kv_w, dtype=kv_dt, access_mode="write", pool_id=Slot.of(kv_pool))
        store_cache_kind: CacheKind = "swa" if is_win_cmp else "mla"
        store_in = kv_c
        if is_nope and kv_dt == DTypeCode.INT8 and not is_win_cmp:
            scale_cols = max(1, ceil(kv_lora / 128))
            packed_row_bytes = kv_lora + scale_cols * 4
            bq_call = NativeCallDeclaration(
                abi_id=Slot.of(cann_symbols.DynamicBlockQuantV2), native_kinds=("DynamicBlockQuant",),
                inputs=(TensorGeometry(PortName("x"), Slot.of(draft_dtype), Slot.of((draft_tokens, kv_lora)), producer=Slot.of(NodeId(kv_c.producer))),),
                outputs=(TensorGeometry(PortName("y"), Slot.of(DTypeCode.INT8), Slot.of((draft_tokens, kv_lora))), TensorGeometry(PortName("scale"), Slot.of(DTypeCode.FP32), Slot.of((draft_tokens, scale_cols)))),
            )
            q_val, q_sc = b.native_vector(((PortName("x"), kv_c),), family=OpFamilyId("quantize"), output_dtype=Slot.of(DTypeCode.INT8), native_call=Slot.of(bq_call), name="kv_c8_block_quant", capture=cap_decl)
            cat_call = NativeCallDeclaration(
                abi_id=Slot.of(cann_symbols.Cat), native_kinds=("ConcatD",),
                inputs=(
                    TensorGeometry(PortName("x"), Slot.of(DTypeCode.INT8), Slot.of((draft_tokens, kv_lora)), producer=Slot.of(NodeId(q_val.producer)), producer_port=Slot.of(PortName("y"))),
                    TensorGeometry(PortName("z"), Slot.of(DTypeCode.INT8), Slot.of((draft_tokens, packed_row_bytes - kv_lora)), producer=Slot.of(NodeId(q_sc.producer)), producer_port=Slot.of(PortName("scale"))),
                ),
                outputs=(TensorGeometry(PortName("out"), Slot.of(DTypeCode.INT8), Slot.of((draft_tokens, packed_row_bytes))),),
            )
            store_in = b.native_vector(((PortName("x"), q_val),), family=OpFamilyId("tensor_materialization"), output_dtype=Slot.of(DTypeCode.INT8), native_call=Slot.of(cat_call), name="kv_c8_pack_concat", capture=cap_decl)[0]
            kv_stored = b.cache_store(store_in, kind="cache_store", cache_kind=Slot.of(store_cache_kind), kv_plane_count=Slot.of(1), kv_layout="PA_BBND", row_bytes=Slot.of(packed_row_bytes), output_dtype=Slot.of(DTypeCode.INT8), port_geometries=(PortFourLayerGeometry(store_port, "inout", kv_w_geom),), state_aliases=(kv_alias,), name="kv_cache_store", capture=cap_decl)
        else:
            kv_stored = b.cache_store(store_in, kind="cache_store", cache_kind=Slot.of(store_cache_kind), kv_plane_count=Slot.of(1), kv_layout="PA_BBND", extra_inputs=kv_extra, port_geometries=(PortFourLayerGeometry(store_port, "inout", kv_w_geom),), state_aliases=(kv_alias,), name="kv_cache_store", capture=cap_decl)

        if kv_dt == DTypeCode.INT8 and not is_win_cmp and not is_nope:
            kv_out_lay = Slot.of(TensorLayout.contiguous((draft_tokens, 1, kv_lora)))
            kv_k_view = b.native_vector(((PortName("x"), kv_stored),), family=OpFamilyId("view"), output_dtype=Slot.of(kv_stored.dtype), output_layout=kv_out_lay, name="kv_k_view")[0]
            kv_v_view = b.native_vector(((PortName("x"), kv_stored),), family=OpFamilyId("view"), output_dtype=Slot.of(kv_stored.dtype), output_layout=kv_out_lay, name="kv_v_view")[0]
            extra_attn_in.append((PortName("value"), kv_v_view))
            kv_stored = kv_k_view

        indexer_out: TensorValue | None = None
        if has_idx:
            idx_q_2d = b.matmul(q_normed, weight_shape=(idx_heads * idx_dim, q_lora if q_lora > 0 else d_hidden), transpose_b=True, name="index_q", capture=cap_decl)
            idx_q = b.native_vector(((PortName("x"), idx_q_2d),), family=OpFamilyId("view"), output_dtype=Slot.of(idx_q_2d.dtype), output_layout=Slot.of(TensorLayout.contiguous((draft_tokens, idx_heads, idx_dim))), name="index_q_view")[0]
            idx_k = b.norm(b.matmul(normed, weight_shape=(idx_dim, d_hidden), transpose_b=True, name="index_k", capture=cap_decl), kind="layernorm", eps=eps, has_weight=True, has_norm_bias=True, name="index_k_norm").normed
            idx_w = b.matmul(normed, weight_shape=(idx_heads, d_hidden), transpose_b=True, name="index_weights", capture=cap_decl)
            dsa_sid, idx_pool = StateHandleId(f"draft.s{ctx.stage}.l{d_layer_idx}.dsa_index"), BufferName(f"draft.l{d_layer_idx}.dsa_index_pool")
            b.declare_state(dsa_sid, "dsa_index", initial_version=state_ver, native_layer_id=Slot.of(d_layer_idx))
            idx_aliases = [b.advance_state_alias(dsa_sid, alias_kind="paged_slot_scatter", backing_pool_id=Slot.of(idx_pool))]
            if has_kpool:
                conv_sid = StateHandleId(f"draft.s{ctx.stage}.l{d_layer_idx}.conv")
                b.declare_state(conv_sid, "conv", initial_version=state_ver, native_layer_id=Slot.of(d_layer_idx))
                idx_aliases.append(b.advance_state_alias(conv_sid, alias_kind="recurrent_slot_update", backing_pool_id=Slot.of(BufferName(f"draft.l{d_layer_idx}.kpool_tail"))))
            idx_geom = paged_kv_four_layer_geometry(seq_lens=q_lens, num_blocks=ctx.kv_pool_num_blocks, block_size=ctx.kernel_block_size, kv_heads=1, head_dim=idx_dim, dtype=ctx.index_dtype, access_mode="write", pool_id=Slot.of(idx_pool))
            idx_stored = b.cache_store(idx_k, kind="cache_store", cache_kind=Slot.of("index_store"), kv_plane_count=Slot.of(1), kv_layout="PA_BBND", port_geometries=(PortFourLayerGeometry(PortName("index_cache"), "inout", idx_geom),), state_aliases=tuple(idx_aliases), name="index_cache_store", capture=cap_decl)
            idx_spans = tuple((q, c) for q, c in zip(q_lens, seq_lens, strict=True))
            idx_spec = SparseIndexerKernelSpec(variant="lightning_indexer_fused_topk", batch_size=len(idx_spans), query_tokens=draft_tokens, scanned_rows=max(seq_lens, default=0), index_heads=idx_heads, index_dim=idx_dim, page_size=ctx.kernel_block_size, manager_block_size=ctx.block_size, topk_items=idx_topk, fused_topk=True, causal=not d_plan.noncausal_attention, request_spans=idx_spans, query_dtype=draft_dtype, cache_dtype=ctx.index_dtype, head_weight_dtype=draft_dtype, output_dtype=DTypeCode.INT32)
            indexer_out = b.sparse_indexer(idx_q, idx_stored, kind="indexer", spec=idx_spec, extra_inputs=((PortName("weights"), idx_w),), name="indexer", accepts_strided=True, capture=cap_decl)
            extra_attn_in.append((PortName("topk_indices"), indexer_out))

        if is_win_cmp:
            q_m_src = b.narrow(q_proj, axis=1, start=0, length=local_q * kv_lora) if q_proj.layout.shape[-1] != local_q * kv_lora else q_proj
            q_abs_3d = b.reshape(q_m_src, (draft_tokens, local_q, kv_lora), name="q_mqsmla_view")
        else:
            q_nope_src = b.materialize_view(q_nope_flat, name="q_nope_view") if not q_nope_flat.layout.is_contiguous else q_nope_flat
            q_nope_3d = b.reshape(q_nope_src, (draft_tokens, local_q, nope_dim))
            q_abs_3d = b.matmul(q_nope_3d, weight_shape=(nope_dim, kv_lora), transpose_b=False, name="q_absorb", capture=cap_decl)
    eff_kv = tuple(min(c, idx_topk) if (has_idx and idx_topk > 0) else c for c in seq_lens)
    if d_plan.window > 0:
        eff_kv = tuple(min(c, d_plan.window) for c in eff_kv)
    seqs = tuple((q, c) for q, c in zip(q_lens, eff_kv, strict=True))
    pages = tuple(ceil(c / ctx.block_size) for _, c in seqs)
    attn_name = ("latent_attention_batch" if len(seqs) > 1 else "latent_attention0") if has_kpool else "attn"
    attn_head_dim = kv_lora if (is_nope or kv_dt == DTypeCode.INT8) else kv_w
    attn_spec = AttentionKernelSpec(variant="paged_mla", phase="draft", batch_size=len(seqs), query_tokens=draft_tokens, num_q_heads=local_q, num_kv_heads=1, head_dim=attn_head_dim, v_head_dim=kv_lora, sequences=seqs, causal=not d_plan.noncausal_attention, window_size=d_plan.window, kv_layout="PA_BBND", kv_dtype=kv_dt, query_dtype=draft_dtype, output_dtype=draft_dtype, fa_quant_mode=fa_mode, mla=Slot.of(MlaParams(kv_lora, q_lora, nope_dim, rope_dim, v_dim, absorbed=True)), paged=Slot.of(PagedAttentionParams(page_size=ctx.block_size, block_table_cols=max(pages, default=1), page_counts=pages, selected_tokens=Slot.of(idx_topk) if has_idx else EMPTY_SLOT)))
    kv_r_geom = paged_kv_four_layer_geometry(seq_lens=eff_kv, num_blocks=ctx.kv_pool_num_blocks, block_size=ctx.block_size, kv_heads=1, head_dim=kv_w, dtype=kv_dt, access_mode="read", pool_id=Slot.of(kv_pool))
    attn_3d = b.attention(q_abs_3d, kv_stored, kind="mla", v_head_dim=kv_lora, kv_layout="PA_BBND", attention_spec=Slot.of(attn_spec), extra_inputs=tuple(extra_attn_in), port_geometries=(PortFourLayerGeometry(store_port, "input", kv_r_geom),), control_deps=attn_ctrl, name=attn_name, accepts_strided=True, capture=cap_decl)
    out_lay = Slot.of(TensorLayout.contiguous((draft_tokens, local_q * v_dim)))
    if is_win_cmp:
        v_exp = b.native_vector(((PortName("x"), attn_3d),), family=OpFamilyId("view"), output_dtype=Slot.of(attn_3d.dtype), output_layout=out_lay, name="attn_out_view")[0]
    else:
        v_exp_3d = b.matmul(attn_3d, weight_shape=(kv_lora, v_dim), transpose_b=False, name="v_expand", capture=cap_decl)
        v_exp = b.native_vector(((PortName("x"), v_exp_3d),), family=OpFamilyId("view"), output_dtype=Slot.of(v_exp_3d.dtype), output_layout=out_lay, name="v_expand_view")[0]
    o_proj = _draft_linear(b, v_exp, out_dim=d_hidden, in_dim=local_q * v_dim, qmode=draft_qmode, act_dtype=draft_dtype, name="o_proj", cap_decl=cap_decl)
    out = b.collective(o_proj, kind="allreduce", axis="tp", group_size=tp, name="attn_allreduce", capture=cap_decl) if tp > 1 else o_proj
    return out, _DraftAttnPatch(
        tuple(SequenceLengthPair(q, c) for q, c in seqs), 1, rope_dim, Slot.of(kv_lora), has_idx, has_kpool, attn_name,
        kv_plane=kv_plane, kv_dtype=kv_dt, fa_quant_mode=fa_mode, is_nope=is_nope, is_window_compressed=is_win_cmp,
        local_q=local_q, draft_tokens=draft_tokens, idx_topk=idx_topk, draft_dtype=draft_dtype, nope_dim=nope_dim, v_dim=v_dim,
        draft_qmode=draft_qmode,
        prolog_spec=prolog_spec, prolog_alias=prolog_alias, prolog_geoms=prolog_geoms,
    )


def _resolve_draft_gqa_kv_quant(ctx: ReplicaBuildContext, d_plan: LayerPlan, draft: DraftSpec) -> tuple[Literal["none", "mxfp8_qfa"], DTypeCode]:
    scen_kv = ctx.scenario.quant.kv_cache_dtype.strip().lower()
    if scen_kv in _MXFP8_QFA_TOKENS:
        return "mxfp8_qfa", DTypeCode.FP8_E4M3
    if not is_set(ctx.scenario.spec.opt.kv_cache_dtype) or scen_kv in {"", "none", "auto"}:
        for qslot in (ctx.model.quant, ctx.scenario.model_spec.quant):
            if not qslot.present:
                continue
            qspec = qslot.value
            kv_tag = next((v for k, v in reversed(qspec.source) if k == "kv_cache_tag"), "")
            layer_kv = apply_layer_quant_override(qspec, d_plan).kv_dtype.strip().lower()
            if kv_tag == _MXFP8_KV_TAG or layer_kv in _MXFP8_QFA_TOKENS:
                return "mxfp8_qfa", DTypeCode.FP8_E4M3
    return "none", resolve_dtype_code(draft.kv_dtype, ctx.kv_dtype)


def _emit_draft_gqa_block(
    b: LogicalGraphBuilder, ctx: ReplicaBuildContext, d_plan: LayerPlan, draft: DraftSpec, plan: SpeculativeExecutionPlan,
    hidden_in: TensorValue, *, d_layer_idx: int, state_ver: int, q_lens: tuple[int, ...], seq_lens: tuple[int, ...],
    draft_tokens: int, d_hidden: int, draft_dtype: DTypeCode, cap_decl: Slot[PhysicalCaptureDeclaration],
    prefix: str, explain: ExplainAccumulator,
) -> tuple[TensorValue, _DraftAttnPatch]:
    tp = ctx.scenario.parallel.tp
    num_heads = d_plan.num_heads or draft.num_heads or ctx.model.num_heads
    num_kv = d_plan.num_kv_heads or draft.num_kv_heads or num_heads
    head_dim = d_plan.head_dim or draft.head_dim or ctx.model.head_dim
    local_q, local_kv = max(1, num_heads // tp), (max(1, num_kv // tp) if num_kv >= tp else 1)
    q_cols, kv_cols, rope_dim = local_q * head_dim, local_kv * head_dim, d_plan.qk_rope_head_dim or head_dim

    normed = b.norm(hidden_in, kind="rmsnorm", eps=Slot.of(ctx.model.norm_eps), has_weight=True, name="norm1").normed
    qkv = b.matmul(normed, weight_shape=(q_cols + 2 * kv_cols, d_hidden), transpose_b=True, name="qkv", capture=cap_decl)
    v_3d = b.reshape(b.narrow(qkv, axis=1, start=q_cols + kv_cols, length=kv_cols), (draft_tokens, local_kv, head_dim))
    q_rot, k_rot = _emit_draft_rope(b, ctx, plan, b.reshape(b.narrow(qkv, axis=1, start=0, length=q_cols), (draft_tokens, local_q, head_dim)), b.reshape(b.narrow(qkv, axis=1, start=q_cols, length=kv_cols), (draft_tokens, local_kv, head_dim)), d_layer_idx=d_layer_idx, draft_tokens=draft_tokens, rope_dim=rope_dim, draft_dtype=draft_dtype)

    fa_mode, kv_dt = _resolve_draft_gqa_kv_quant(ctx, d_plan, draft)
    is_mxfp8_qfa = fa_mode == "mxfp8_qfa"
    kv_layout: Literal["PA_BBND", "PA_NZ"] = "PA_NZ" if is_mxfp8_qfa else "PA_BBND"
    kv_k_id, kv_v_id = StateHandleId(f"draft.s{ctx.stage}.l{d_layer_idx}.kv_k"), StateHandleId(f"draft.s{ctx.stage}.l{d_layer_idx}.kv_v")
    k_pool, v_pool = BufferName(f"draft.l{d_layer_idx}.kv_k"), BufferName(f"draft.l{d_layer_idx}.kv_v")
    b.declare_state(kv_k_id, "kv_k", initial_version=state_ver, native_layer_id=Slot.of(d_layer_idx))
    b.declare_state(kv_v_id, "kv_v", initial_version=state_ver, native_layer_id=Slot.of(d_layer_idx))
    kv_aliases = (b.advance_state_alias(kv_k_id, alias_kind="paged_slot_scatter", backing_pool_id=Slot.of(k_pool)), b.advance_state_alias(kv_v_id, alias_kind="paged_slot_scatter", backing_pool_id=Slot.of(v_pool)))
    kv_w_geom = paged_kv_four_layer_geometry(seq_lens=q_lens, num_blocks=ctx.kv_pool_num_blocks, block_size=ctx.block_size, kv_heads=local_kv, head_dim=head_dim, dtype=kv_dt, access_mode="write", pool_id=Slot.of(k_pool))
    kv_stored = b.cache_store(k_rot, kind="cache_store", cache_kind=Slot.of("gqa"), kv_plane_count=Slot.of(2), kv_layout="ND" if is_mxfp8_qfa else "PA_BBND", extra_inputs=((PortName("value"), v_3d),), port_geometries=(PortFourLayerGeometry(PortName("kv_cache_k"), "inout", kv_w_geom), PortFourLayerGeometry(PortName("kv_cache_v"), "inout", kv_w_geom)), state_aliases=kv_aliases, name="kv_cache_store", capture=cap_decl)

    q_attn_in = q_rot
    attn_extra: list[tuple[PortName, TensorValue]] = [(PortName("kv_cache"), kv_stored)]
    norm_ctx: NormResidualContext | None = None
    if is_mxfp8_qfa:
        norm_ctx = make_norm_context(b, LayerBuildContext(replica_ctx=ctx, layer_idx=d_layer_idx, stage=ctx.stage, plan=d_plan, prefix=prefix), explain)
        q_pair = emit_quant_activation(norm_ctx, q_rot, layer_idx=d_layer_idx, role="q_qfa", prefix=prefix, policy=QuantActivationPolicy.dynamic_mxfp8())
        q_attn_in = q_pair.payload
        attn_extra.append((PortName("q_scale"), q_pair.scale))

    eff_seq = tuple(min(c, d_plan.window) if d_plan.window > 0 else c for c in seq_lens)
    seqs = tuple((q, c) for q, c in zip(q_lens, eff_seq, strict=True))
    attn_page_size = max(512, ((ctx.kernel_block_size + 511) // 512) * 512) if is_mxfp8_qfa else ctx.block_size
    pages = tuple(ceil(c / attn_page_size) for _, c in seqs)
    attn_variant: Literal["gqa_decode", "gqa_mxfp8_qfa"] = "gqa_mxfp8_qfa" if is_mxfp8_qfa else "gqa_decode"
    attn_spec = AttentionKernelSpec(variant=attn_variant, phase="draft", batch_size=len(seqs), query_tokens=draft_tokens, num_q_heads=local_q, num_kv_heads=local_kv, head_dim=head_dim, v_head_dim=head_dim, sequences=seqs, causal=not d_plan.noncausal_attention, window_size=d_plan.window, kv_layout=kv_layout, kv_dtype=kv_dt, query_dtype=q_attn_in.dtype, output_dtype=draft_dtype, fa_quant_mode=fa_mode, paged=Slot.of(PagedAttentionParams(page_size=attn_page_size, block_table_cols=max(pages, default=1), page_counts=pages)))
    qfa_contract = Slot.of(NativeAttentionContract(abi=SymbolName(cann_symbols.QuantFlashAttn), geometry=attn_spec)) if is_mxfp8_qfa else EMPTY_SLOT
    kv_r_geom = paged_kv_four_layer_geometry(seq_lens=eff_seq, num_blocks=ctx.kv_pool_num_blocks, block_size=ctx.block_size, kv_heads=local_kv, head_dim=head_dim, dtype=kv_dt, access_mode="read", pool_id=Slot.of(k_pool))
    attn_3d = b.attention(q_attn_in, k_rot, v_3d, kind="attention", v_head_dim=head_dim, output_dtype=Slot.of(draft_dtype), kv_layout=kv_layout, attention_spec=Slot.of(attn_spec), attention_contract=qfa_contract, extra_inputs=tuple(attn_extra), port_geometries=(PortFourLayerGeometry(PortName("kv_cache_k"), "input", kv_r_geom), PortFourLayerGeometry(PortName("kv_cache_v"), "input", kv_r_geom)), name="attn", capture=cap_decl)
    o_proj = b.matmul(b.reshape(attn_3d, (draft_tokens, q_cols)), weight_shape=(d_hidden, q_cols), transpose_b=True, name="o_proj", capture=cap_decl)
    out = b.collective(o_proj, kind="allreduce", axis="tp", group_size=tp, name="attn_allreduce", capture=cap_decl) if tp > 1 else o_proj
    return out, _DraftAttnPatch(tuple(SequenceLengthPair(q, c) for q, c in seqs), local_kv, rope_dim, kv_lora_rank=Slot.of(0), kv_dtype=kv_dt, fa_quant_mode=fa_mode, page_size=attn_page_size, gqa_head_dim=head_dim, norm_ctx=norm_ctx)


def _draft_uses_mc2_protocol(
    ctx: ReplicaBuildContext, d_plan: LayerPlan, draft: DraftSpec, *,
    draft_tokens: int, ep: int, eff_mc2: int,
) -> bool:
    """Mirror main-body EP transport selection: A3/A5 decode uses MC2 protocol even when mc2=0."""
    if ep <= 1:
        return False
    if eff_mc2 >= 1:
        return True
    mc = ctx.scenario.moe_comm
    rt = ctx.bundle.case.runtime
    sc, sh = rt.stack_context, rt.sharding_overrides
    raw_opt_comm = ctx.scenario.spec.opt.moe_comm_mode
    explicit_comm = raw_opt_comm if is_set(raw_opt_comm) else "auto"
    is_raw_eager = (
        ctx.scenario.spec.env.stack == "raw-eager"
        or sc.raw_eager
        or sc.stack_id in {"", "raw-eager"}
    )
    if (
        is_raw_eager
        or explicit_comm in {"alltoall", "alltoallv", "ep_alltoall", "allgather"}
        or mc.moe_comm_mode in {"alltoallv", "ep_alltoall", "allgather"}
        or rt.moe_recipe == "allgather"
        or sh.moe_comm_mode == "allgather"
        or (sh.moe_dynamic_comm_enabled.present and not sh.moe_dynamic_comm_enabled.value)
    ):
        return False
    if explicit_comm == "mc2" or mc.moe_comm_mode == "mc2":
        return True
    arch = ctx.scenario.hardware.arch_family
    mc2_cap = 512 * ctx.scenario.parallel.tp
    if arch in {"A3", "A5"}:
        return draft_tokens <= mc2_cap
    if arch == "A2":
        num_exp = d_plan.num_experts or draft.num_experts or ctx.model.num_experts
        local_exp = max(1, num_exp // ep)
        return ctx.scenario.parallel.dp == 1 and local_exp <= 8 and ep >= 8 and draft_tokens <= mc2_cap
    return False


def _emit_draft_ffn_block(
    b: LogicalGraphBuilder, ctx: ReplicaBuildContext, d_plan: LayerPlan, draft: DraftSpec,
    attn_out: TensorValue, residual_in: TensorValue, *, d_layer_idx: int, draft_tokens: int,
    d_hidden: int, draft_dtype: DTypeCode, cap_decl: Slot[PhysicalCaptureDeclaration],
    draft_qmode: _DraftQuantMode = "none",
) -> tuple[TensorValue, _DraftMoePatch]:
    par = ctx.scenario.parallel
    tp = par.tp
    norm2 = b.norm(attn_out, kind="add_rmsnorm", residual=residual_in, eps=Slot.of(ctx.model.norm_eps), has_weight=True, name="norm2")
    normed = norm2.normed
    if d_plan.num_experts <= 0 and d_plan.ffn != "moe":
        local_inter = max(1, (d_plan.intermediate_size or draft.intermediate_size or ctx.model.intermediate_size) // tp)
        act = _emit_draft_swiglu(b, b.matmul(normed, weight_shape=(2 * local_inter, d_hidden), transpose_b=True, name="gate_up", capture=cap_decl), local_inter, name="swiglu", capture=cap_decl)
        down = b.matmul(act, weight_shape=(d_hidden, local_inter), transpose_b=True, name="down", capture=cap_decl)
        ffn_out = b.collective(down, kind="allreduce", axis="tp", group_size=tp, name="ffn_allreduce", capture=cap_decl) if tp > 1 else down
        res = b.vector_ssa((VectorTermBinding("sum_out", "binary", "add", ("x", "res"), ffn_out.layout.shape, draft_dtype),), ((PortName("x"), ffn_out), (PortName("res"), norm2.residual.value)), family=make_op_family("add"), name="ffn_residual_add", capture=cap_decl)
        return res, _DraftMoePatch()

    ep, eff_mc2 = par.ep, ctx.scenario.moe_comm.effective_fused_mc2
    num_exp, top_k = d_plan.num_experts or draft.num_experts or ctx.model.num_experts, d_plan.top_k or draft.top_k or ctx.model.top_k or 1
    exp_inter = d_plan.moe_intermediate_size or draft.expert_intermediate_size or d_plan.intermediate_size or 512
    local_exp, local_inter, routed_rows = max(1, num_exp // ep), max(1, exp_inter // par.etp), max(1, draft_tokens * top_k)
    base_r, rem_r = divmod(routed_rows, local_exp)
    group_rows = tuple(base_r + (1 if i < rem_r else 0) for i in range(local_exp))

    router_logits = b.matmul(normed, weight_shape=(num_exp, d_hidden), transpose_b=True, name="router", capture=cap_decl)
    rt_spec = MoeRoutingKernelSpec(variant="moe_gating_topk", tokens=draft_tokens, hidden_size=d_hidden, num_experts=num_exp, top_k=top_k, group_count=d_plan.router_groups or 1, group_topk=d_plan.router_group_topk or 1, norm_type="noaux_tc" if d_plan.router_noaux_tc else ("sigmoid" if d_plan.router_mode == "sigmoid" else "softmax"), has_correction_bias=d_plan.router_noaux_tc, dtype=draft_dtype, output_dtype=draft_dtype, renormalize=d_plan.router_norm_topk, routed_scaling_factor=d_plan.routed_scaling_factor)
    rt_weights, rt_ids = b.moe_routing(router_logits, kind="moe_gating_topk", routing_spec=Slot.of(rt_spec), name="moe_gating_topk", capture=cap_decl, extra_outputs=(TensorGeometry(PortName("expert_idx"), Slot.of(DTypeCode.INT32), Slot.of((draft_tokens, top_k))),))[:2]
    ep_routing: Slot[RoutingRealizationContract] = Slot.of(RoutingRealizationContract(contract_id=f"{ctx.stage}:{d_layer_idx}:draft:balanced_ep:{ep}", routing_policy="balanced", ep_world_size=ep, num_logical_experts=num_exp, num_physical_experts=num_exp, redundant_slots=0, top_k=top_k, global_routed_tokens=routed_rows * ep, local_input_tokens=draft_tokens, local_received_tokens=routed_rows, per_expert_token_counts=group_rows, active_experts_per_rank=sum(1 for c in group_rows if c > 0), mean_rank_received_tokens=float(routed_rows), max_rank_received_tokens=routed_rows, straggler_skew_ratio=1.0, straggler_rank_token_counts=group_rows, is_draft_layer=True, verify_width=ctx.step.verify_width, valid_tokens=draft_tokens * ep, uniform_source_assignments=(routed_rows,) * ep)) if ep > 1 else EMPTY_SLOT
    is_a5 = ctx.scenario.hardware.arch_family == "A5"
    pack_spec: Slot[MoeRoutingKernelSpec] = EMPTY_SLOT
    unpack_spec: Slot[MoeRoutingKernelSpec] = EMPTY_SLOT
    local_inv: TensorValue | None = None
    mc2_frame: TensorValue | None = None

    moe_int8 = draft_qmode == "int8_dynamic"
    use_mc2 = _draft_uses_mc2_protocol(ctx, d_plan, draft, draft_tokens=draft_tokens, ep=ep, eff_mc2=eff_mc2)
    if use_mc2:
        mc2_cap = max(draft_tokens * ep * min(local_exp, top_k), routed_rows)
        scale_extra = (TensorGeometry(PortName("activation_scales"), Slot.of(DTypeCode.FP32), Slot.of((routed_rows,))),) if moe_int8 else ()
        extra_mc2 = scale_extra + (
            (TensorGeometry(PortName("dynamic_scales"), Slot.of(DTypeCode.FP32), Slot.of((mc2_cap,))), TensorGeometry(PortName("assist_info_for_combine"), Slot.of(DTypeCode.INT32), Slot.of((max(routed_rows, mc2_cap * 128),))), TensorGeometry(PortName("expert_token_nums"), Slot.of(DTypeCode.INT64), Slot.of((local_exp,))), TensorGeometry(PortName("ep_recv_counts"), Slot.of(DTypeCode.INT32), Slot.of((ep,))), TensorGeometry(PortName("tp_recv_counts"), Slot.of(DTypeCode.INT32), Slot.of((1,))), TensorGeometry(PortName("expand_scales"), Slot.of(DTypeCode.FP32), Slot.of((mc2_cap,))))
            if is_a5
            else ()
        )
        disp_dt = DTypeCode.INT8 if moe_int8 else draft_dtype
        disp_spec = MoeDispatchKernelSpec(variant="mc2_dispatch", stage="dispatch", routing=ep_routing, tokens=draft_tokens, hidden_size=d_hidden, intermediate_size=local_inter, dtype=draft_dtype, dispatch_dtype=disp_dt, combine_dtype=draft_dtype, comm_quant_mode=2 if moe_int8 else 0)
        expert_in = b.moe_transport(normed, kind="mc2_protocol", axis="ep", world_size=ep, stage="dispatch", output_rows=Slot.of(routed_rows), output_dtype=Slot.of(disp_dt) if moe_int8 else EMPTY_SLOT, family=Slot.of(make_op_family("mc2_protocol")), dispatch_spec=Slot.of(disp_spec), extra_inputs=((PortName("expert_ids"), rt_ids),), extra_outputs=extra_mc2, name="moe_dispatch", capture=cap_decl)[0]
        mc2_frame = expert_in
    elif ep > 1:
        disp_spec = MoeDispatchKernelSpec(variant="moe_alltoall", stage="dispatch", routing=ep_routing, tokens=draft_tokens, hidden_size=d_hidden, intermediate_size=local_inter, dtype=draft_dtype, dispatch_dtype=draft_dtype, combine_dtype=draft_dtype)
        expert_in = b.moe_transport(normed, kind="alltoall", axis="ep", world_size=ep, stage="dispatch", output_rows=Slot.of(routed_rows), family=Slot.of(make_op_family("alltoall")), dispatch_spec=Slot.of(disp_spec), extra_inputs=((PortName("routing"), rt_ids),), name="moe_dispatch", capture=cap_decl)[0]
    else:
        pack_spec = Slot.of(MoeRoutingKernelSpec(variant="moe_init_routing_v3", tokens=draft_tokens, hidden_size=d_hidden, num_experts=num_exp, top_k=top_k, expert_range_start=0, expert_range_end=num_exp, expert_tokens_num_type="count", dtype=draft_dtype, output_dtype=draft_dtype))
        pack_call = NativeCallDeclaration(native_kinds=("aclnnMoeInitRoutingV3",), outputs=(TensorGeometry(PortName("output"), Slot.of(draft_dtype), Slot.of((routed_rows, d_hidden))), TensorGeometry(PortName("inverse_indices"), Slot.of(DTypeCode.INT32), Slot.of((routed_rows,))), TensorGeometry(PortName("expert_tokens_count"), Slot.of(DTypeCode.INT64), Slot.of((local_exp,)))))
        expert_in, local_inv = b.native_vector(((PortName("x"), normed), (PortName("expert_idx"), rt_ids)), family=make_op_family("routing"), native_call=Slot.of(pack_call), name="moe_dispatch", capture=cap_decl)[:2]

    if moe_int8:
        up_in = expert_in if use_mc2 else b.dynamic_quant(expert_in, dtype=DTypeCode.INT8, scale_dtype=DTypeCode.FP32, name="expert_up_quant").payload
        exp_up = b.grouped_matmul(up_in, weight_shape=(local_exp, 2 * local_inter, d_hidden), group_rows=group_rows, transpose_b=True, weight_dtype=Slot.of(DTypeCode.INT8), compute_dtype=Slot.of(DTypeCode.INT8), output_dtype=Slot.of(draft_dtype), name="expert_up", capture=cap_decl)
        exp_act = _emit_draft_swiglu(b, exp_up, local_inter, name="expert_swiglu", capture=cap_decl)
        down_in = b.dynamic_quant(exp_act, dtype=DTypeCode.INT8, scale_dtype=DTypeCode.FP32, name="expert_down_quant").payload
        exp_down = b.grouped_matmul(down_in, weight_shape=(local_exp, d_hidden, local_inter), group_rows=group_rows, transpose_b=True, weight_dtype=Slot.of(DTypeCode.INT8), compute_dtype=Slot.of(DTypeCode.INT8), output_dtype=Slot.of(draft_dtype), name="expert_down", capture=cap_decl)
    else:
        exp_up = b.grouped_matmul(expert_in, weight_shape=(local_exp, 2 * local_inter, d_hidden), group_rows=group_rows, transpose_b=True, name="expert_up", capture=cap_decl)
        exp_down = b.grouped_matmul(_emit_draft_swiglu(b, exp_up, local_inter, name="expert_swiglu", capture=cap_decl), weight_shape=(local_exp, d_hidden, local_inter), group_rows=group_rows, transpose_b=True, name="expert_down", capture=cap_decl)
    if use_mc2:
        comb_spec = MoeDispatchKernelSpec(variant="mc2_combine", stage="combine", routing=ep_routing, tokens=draft_tokens, hidden_size=d_hidden, intermediate_size=local_inter, dtype=draft_dtype, dispatch_dtype=draft_dtype, combine_dtype=draft_dtype, comm_quant_mode=0)
        routed_out = b.moe_transport(exp_down, kind="mc2_protocol", axis="ep", world_size=ep, stage="combine", output_rows=Slot.of(draft_tokens), family=Slot.of(make_op_family("mc2_protocol")), dispatch_spec=Slot.of(comb_spec), extra_inputs=((PortName("dispatch_frame"), mc2_frame),) if mc2_frame is not None else (), name="moe_combine", capture=cap_decl)[0]
    elif ep > 1:
        comb_spec = MoeDispatchKernelSpec(variant="moe_alltoall", stage="combine", routing=ep_routing, tokens=draft_tokens, hidden_size=d_hidden, intermediate_size=local_inter, dtype=draft_dtype)
        routed_out = b.moe_transport(exp_down, kind="alltoall", axis="ep", world_size=ep, stage="combine", output_rows=Slot.of(draft_tokens), family=Slot.of(make_op_family("alltoall")), dispatch_spec=Slot.of(comb_spec), name="moe_combine", capture=cap_decl)[0]
    else:
        assert local_inv is not None
        unpack_spec = Slot.of(MoeRoutingKernelSpec(variant="moe_unpermute_finalize", tokens=draft_tokens, hidden_size=d_hidden, num_experts=num_exp, top_k=top_k, dtype=draft_dtype, output_dtype=draft_dtype))
        unpack_call = NativeCallDeclaration(native_kinds=("aclnnMoeTokenUnpermute",), outputs=(TensorGeometry(PortName("y"), Slot.of(draft_dtype), Slot.of((draft_tokens, d_hidden))),))
        routed_out = b.native_vector(((PortName("x"), exp_down), (PortName("inverse_indices"), local_inv), (PortName("weights"), rt_weights)), family=make_op_family("routing"), native_call=Slot.of(unpack_call), name="moe_combine", capture=cap_decl)[0]

    res = b.vector_ssa((VectorTermBinding("sum_out", "binary", "add", ("x", "res"), routed_out.layout.shape, draft_dtype),), ((PortName("x"), routed_out), (PortName("res"), norm2.residual.value)), family=make_op_family("add"), name="ffn_residual_add", capture=cap_decl)
    return res, _DraftMoePatch(True, ep, eff_mc2, num_exp, top_k, is_a5, ep_routing, rt_ids.producer, pack_spec, unpack_spec, draft_qmode=draft_qmode, use_mc2=use_mc2)


def _patch_draft_tbmm(node: LogicalOpNode, *, tokens: int, heads: int, in_dim: int, out_dim: int, dt: DTypeCode) -> LogicalOpNode:
    in_g = TensorGeometry(PortName("input"), Slot.of(dt), Slot.of((tokens, heads, in_dim)))
    w_g = TensorGeometry(PortName("weight"), Slot.of(dt), Slot.of((heads, in_dim, out_dim)))
    out_g = TensorGeometry(PortName("output"), Slot.of(dt), Slot.of((tokens, heads, out_dim)))
    tbmm_nc = NativeCallDeclaration(implementation=Slot.of("TransposeBatchMatMul"), inputs=(w_g,), outputs=(out_g,), native_kinds=("TransposeBatchMatMul",))
    mat_decl = MatrixExecutionDeclaration(matrix_shape=Slot.of((heads, tokens, out_dim, in_dim)), matrix_input_capacity_shape=Slot.of((tokens, heads, in_dim)), matrix_output_capacity_shape=Slot.of((tokens, heads, out_dim)))
    return replace(
        node,
        ports=replace(node.ports, tensor_inputs=(in_g, w_g), tensor_outputs=(out_g,), native_tensor_views=(in_g, w_g, out_g)),
        execution=replace(node.execution, matrix=Slot.of(mat_decl), lowering=replace(node.execution.lowering, matrix_groups=Slot.of(heads), native_implementation=Slot.of(tbmm_nc))),
    )


def _patch_draft_mla_nodes(
    emitted: list[LogicalOpNode], prefix: str, attn_patch: _DraftAttnPatch, *, arch: str, dcp: int,
) -> None:
    """Attach native C8KV / NoPE / SFA / TBMM / 3D-indexer / window-compressed ABI onto draft MLA nodes."""
    if not attn_patch.kv_lora_rank.present:
        return
    kv_lora = attn_patch.kv_lora_rank.value
    tokens, local_q = attn_patch.draft_tokens, attn_patch.local_q
    store_id, attn_id = f"{prefix}.kv_cache_store", f"{prefix}.{attn_patch.attn_name}"
    prolog_id = f"{prefix}.mla_prolog.native"
    q_abs_id, v_exp_id, idx_id = f"{prefix}.q_absorb", f"{prefix}.v_expand", f"{prefix}.indexer"
    bq_id, cat_id = f"{prefix}.kv_c8_block_quant", f"{prefix}.kv_c8_pack_concat"
    quant_stems = ("qkv_a_proj", "q_a", "q_b", "q_proj", "kv_a", "o_proj")
    quant_gemm_ids = {f"{prefix}.{stem}" for stem in quant_stems}
    quant_act_ids = {f"{prefix}.{stem}_{sfx}" for stem in quant_stems for sfx in ("act_quant", "mx_quant")}
    for idx, node in enumerate(emitted):
        if attn_patch.prolog_spec is not None and attn_patch.prolog_alias is not None and node.op_id == prolog_id:
            sym = SymbolName(cann_symbols.MlaPrologV3WeightNz)
            ps = attn_patch.prolog_spec
            p = ps.prolog.value
            new_attn = OpAttentionContract(
                attention_contract=Slot.of(NativeAttentionContract(abi=sym, geometry=ps)),
                kv_layout=Slot.of("PA_BBND"), query_rows=Slot.of(ps.query_tokens),
                heads=Slot.of(ps.num_q_heads), head_dim=Slot.of(ps.head_dim),
                v_head_dim=Slot.of(ps.v_head_dim), kv_lora_rank=Slot.of(p.kv_lora_rank),
                rotary_dim=Slot.of(p.qk_rope_head_dim), cache_kind=Slot.of("mla"), direct_cache_write=Slot.of(True),
            )
            new_low = OpLoweringContract(native_kind=Slot.of(sym), native_kinds=(sym,))
            new_quant = OpQuantContract(
                input_dtype=Slot.of(DTypeCode.BF16), weight_dtype=Slot.of(DTypeCode.BF16),
                compute_dtype=Slot.of(DTypeCode.BF16), query_dtype=Slot.of(DTypeCode.BF16),
                kv_cache_dtype=Slot.of(attn_patch.kv_dtype), output_dtype=Slot.of(DTypeCode.BF16),
                norm_parameter_dtype=Slot.of(DTypeCode.BF16),
            )
            emitted[idx] = replace(
                node,
                quant_role="attention",
                quant=new_quant,
                state_aliases=(attn_patch.prolog_alias,),
                port_geometries=attn_patch.prolog_geoms,
                logical_attrs=replace(
                    node.logical_attrs,
                    native_kind=Slot.of(sym),
                    qk_rope_head_dim=Slot.of(p.qk_rope_head_dim),
                ),
                execution=replace(node.execution, attention=new_attn, lowering=new_low),
            )
            continue
        if attn_patch.draft_qmode != "none" and node.semantic_kind == "quantize" and node.op_id in quant_act_ids and node.logical_outputs and node.logical_outputs[0].shape:
            emitted[idx] = replace(node, execution=replace(node.execution, token_work=replace(node.execution.token_work, expected_rows=Slot.of(float(node.logical_outputs[0].shape[0])))))
        elif attn_patch.draft_qmode != "none" and node.op_id in quant_gemm_ids and node.semantic_kind == "gemm":
            q_up = (
                replace(node.quant, activation_scale_format=Slot.of(DTypeCode.FP8_E8M0), weight_scale_format=Slot.of(DTypeCode.FP8_E8M0), activation_group_size=Slot.of(32))
                if attn_patch.draft_qmode == "mxfp8"
                else replace(node.quant, activation_scale_format=Slot.of(DTypeCode.FP32), weight_scale_format=Slot.of(DTypeCode.FP32))
            )
            emitted[idx] = replace(node, quant=q_up)
        elif node.op_id == q_abs_id and not attn_patch.is_window_compressed:
            emitted[idx] = _patch_draft_tbmm(node, tokens=tokens, heads=local_q, in_dim=attn_patch.nope_dim, out_dim=kv_lora, dt=attn_patch.draft_dtype)
        elif node.op_id == v_exp_id and not attn_patch.is_window_compressed:
            emitted[idx] = _patch_draft_tbmm(node, tokens=tokens, heads=local_q, in_dim=kv_lora, out_dim=attn_patch.v_dim, dt=attn_patch.draft_dtype)
        elif node.op_id == idx_id and attn_patch.has_indexer:
            idx_shape_3d = (tokens, 1, attn_patch.idx_topk)
            new_outs_3d = tuple(replace(spec, shape=idx_shape_3d) if i == 0 else spec for i, spec in enumerate(node.logical_outputs))
            idx_out_g = TensorGeometry(PortName("indices"), Slot.of(DTypeCode.INT32), Slot.of(idx_shape_3d))
            emitted[idx] = replace(node, logical_outputs=new_outs_3d, ports=replace(node.ports, tensor_outputs=(idx_out_g,)))
        elif node.op_id == bq_id:
            sym = SymbolName("DynamicBlockQuant")
            bq_in = (TensorGeometry(PortName("x"), Slot.of(attn_patch.draft_dtype), Slot.of((tokens, kv_lora)), producer=Slot.of(NodeId(node.data_deps[0]))),)
            bq_out = (TensorGeometry(PortName("y"), Slot.of(DTypeCode.INT8), Slot.of((tokens, kv_lora))), TensorGeometry(PortName("scale"), Slot.of(DTypeCode.FP32), Slot.of((tokens, max(1, ceil(kv_lora / 128))))))
            bq_nc = NativeCallDeclaration(abi_id=Slot.of(cann_symbols.DynamicBlockQuantV2), native_kinds=("DynamicBlockQuant",), inputs=bq_in, outputs=bq_out)
            emitted[idx] = replace(node, ports=replace(node.ports, tensor_inputs=bq_in, tensor_outputs=bq_out), quant=replace(node.quant, input_dtype=Slot.of(attn_patch.draft_dtype), output_dtype=Slot.of(DTypeCode.INT8), group_size=Slot.of(128), activation_group_size=Slot.of(128), scale_dtype=Slot.of(DTypeCode.FP32)), logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(sym)), execution=replace(node.execution, lowering=replace(node.execution.lowering, native_kind=Slot.of(sym), native_implementation=Slot.of(bq_nc), semantic_family=Slot.of(OpFamilyId("quantize")))))
        elif node.op_id == cat_id:
            sym = SymbolName("ConcatD")
            packed_w = kv_lora + max(1, ceil(kv_lora / 128)) * 4
            src_id = NodeId(node.data_deps[0])
            cat_in = (TensorGeometry(PortName("x"), Slot.of(DTypeCode.INT8), Slot.of((tokens, kv_lora)), producer=Slot.of(src_id), producer_port=Slot.of(PortName("y"))), TensorGeometry(PortName("z"), Slot.of(DTypeCode.INT8), Slot.of((tokens, packed_w - kv_lora)), producer=Slot.of(src_id), producer_port=Slot.of(PortName("scale"))))
            cat_out = (TensorGeometry(PortName("out"), Slot.of(DTypeCode.INT8), Slot.of((tokens, packed_w))),)
            cat_nc = NativeCallDeclaration(abi_id=Slot.of(cann_symbols.Cat), native_kinds=("ConcatD",), inputs=cat_in, outputs=cat_out)
            emitted[idx] = replace(node, logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(sym)), ports=replace(node.ports, tensor_inputs=cat_in, tensor_outputs=cat_out), execution=replace(node.execution, lowering=replace(node.execution.lowering, native_kind=Slot.of(sym), native_implementation=Slot.of(cat_nc), semantic_family=Slot.of(OpFamilyId("tensor_materialization")))))
        elif node.op_id == store_id and (attn_patch.is_window_compressed or attn_patch.is_nope):
            is_c8 = attn_patch.kv_dtype == DTypeCode.INT8 and not attn_patch.is_window_compressed
            use_a5_bf16 = arch == "A5" and not is_c8
            abi_s = cann_symbols.ScatterNdUpdate if use_a5_bf16 else "_C_ascend.npu_scatter_nd_update_sk"
            kern_s = "ScatterNdUpdate" if use_a5_bf16 else "ScatterNdUpdateSk"
            row_w = (kv_lora + max(1, ceil(kv_lora / 128)) * 4) if is_c8 else kv_lora
            dt = DTypeCode.INT8 if is_c8 else attn_patch.draft_dtype
            idx_dt = DTypeCode.INT64 if (use_a5_bf16 or is_c8) else DTypeCode.INT32
            coord_cols = 2 if attn_patch.is_window_compressed else 1
            cache_g = TensorGeometry(PortName("var"), Slot.of(dt), Slot.of((tokens, row_w)))
            idx_g = TensorGeometry(PortName("indices"), Slot.of(idx_dt), Slot.of((tokens, coord_cols)))
            upd_g = replace(cache_g, port=PortName("updates"), producer=Slot.of(NodeId(node.data_deps[0])))
            nc = NativeCallDeclaration(abi_id=Slot.of(abi_s), native_kinds=(kern_s,), inputs=(cache_g, idx_g, upd_g), outputs=(cache_g,))
            sym = SymbolName(kern_s)
            emitted[idx] = replace(
                node, logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(sym)),
                ports=replace(node.ports, tensor_inputs=(cache_g, idx_g, upd_g), tensor_outputs=(cache_g,)),
                execution=replace(node.execution, lowering=replace(node.execution.lowering, native_kind=Slot.of(sym), kernel=Slot.of(sym), native_implementation=Slot.of(nc))),
            )
        elif node.op_id == attn_id and attn_patch.kv_dtype == DTypeCode.INT8:
            attrs = replace(
                node.logical_attrs,
                kv_dtype=Slot.of(DTypeCode.INT8),
                fa_quant_mode=Slot.of(attn_patch.fa_quant_mode) if attn_patch.fa_quant_mode != "none" else node.logical_attrs.fa_quant_mode,
            )
            if attn_patch.has_indexer:
                idx_geom = AttentionIndexGeometry(
                    query_rows=Slot.of(tokens), logical_heads=Slot.of(local_q), physical_heads=Slot.of(local_q),
                    head_dim=Slot.of(kv_lora), context_partitions=Slot.of(max(1, dcp)), top_k=Slot.of(attn_patch.idx_topk),
                    kv_lengths=tuple(pair.context for pair in attn_patch.sequences),
                )
                ctx_rows = Slot.of(sum(pair.context for pair in attn_patch.sequences))
                if attn_patch.is_nope:
                    sym = SymbolName(cann_symbols.KvQuantSparseFlashAttentionVllm)
                    sfa_seqs = tuple((pair.query, pair.context) for pair in attn_patch.sequences)
                    sfa_contract = Slot.of(NativeAttentionContract(
                        abi=SymbolName("KvQuantSparseFlashAttentionVllm"),
                        geometry=AttentionKernelSpec(
                            variant="mla_decode", phase="draft", batch_size=max(1, len(sfa_seqs)), query_tokens=tokens,
                            num_q_heads=local_q, num_kv_heads=1, head_dim=kv_lora, v_head_dim=kv_lora, sequences=sfa_seqs,
                            causal=True, return_lse=True, kv_layout="PA_BBND", kv_dtype=DTypeCode.INT8,
                            query_dtype=attn_patch.draft_dtype, output_dtype=attn_patch.draft_dtype, fa_quant_mode="int8_c8",
                            mla=Slot.of(MlaParams(kv_lora, 0, attn_patch.nope_dim, 0, kv_lora, head_padding_to=local_q)),
                            paged=Slot.of(PagedAttentionParams(selected_tokens=Slot.of(attn_patch.idx_topk))),
                        ),
                    ))
                    emitted[idx] = _hydrate_source_abi(replace(
                        node, logical_attrs=replace(attrs, native_kind=Slot.of(sym)),
                        execution=replace(
                            node.execution,
                            lowering=replace(node.execution.lowering, native_kind=Slot.of(sym), kernel=Slot.of(SymbolName("npu_kv_quant_sparse_flash_attention_vllm"))),
                            attention=replace(node.execution.attention, attention_contract=sfa_contract, sel_topk=Slot.of(attn_patch.idx_topk), context_rows=ctx_rows, paired_sfa=Slot.of(idx_geom), indexed_attention_geometry=Slot.of(idx_geom), sequences_include_query=Slot.of(False)),
                        ),
                    ))
                else:
                    emitted[idx] = replace(
                        node, logical_attrs=attrs,
                        execution=replace(
                            node.execution,
                            attention=replace(node.execution.attention, sel_topk=Slot.of(attn_patch.idx_topk), context_rows=ctx_rows, indexed_attention_geometry=Slot.of(idx_geom)),
                        ),
                    )
            else:
                atv = AttentionTensorView(
                    query=Slot.of(TensorGeometry(PortName("q"), Slot.of(attn_patch.draft_dtype), Slot.of((tokens, local_q, kv_lora)))),
                    key=Slot.of(TensorGeometry(PortName("k"), Slot.of(DTypeCode.INT8), Slot.of((tokens, 1, kv_lora)))),
                    value=Slot.of(TensorGeometry(PortName("v"), Slot.of(DTypeCode.INT8), Slot.of((tokens, 1, kv_lora)))),
                    output=Slot.of(TensorGeometry(PortName("out"), Slot.of(attn_patch.draft_dtype), Slot.of((tokens, local_q, kv_lora)))),
                )
                emitted[idx] = replace(
                    node, logical_attrs=attrs,
                    execution=replace(node.execution, attention=replace(node.execution.attention, attention_tensor_view=Slot.of(atv))),
                )
        elif node.op_id == attn_id and attn_patch.has_indexer and (not attn_patch.is_window_compressed) and arch == "A5" and (not attn_patch.is_nope) and attn_patch.kv_dtype in {DTypeCode.FP8_E4M3, DTypeCode.FP8_E5M2}:
            idx_geom = AttentionIndexGeometry(
                query_rows=Slot.of(tokens), logical_heads=Slot.of(local_q), physical_heads=Slot.of(local_q),
                head_dim=Slot.of(kv_lora), context_partitions=Slot.of(max(1, dcp)), top_k=Slot.of(attn_patch.idx_topk),
                kv_lengths=tuple(pair.context for pair in attn_patch.sequences),
            )
            sym = SymbolName(cann_symbols.KvQuantSparseFlashAttentionVllm)
            sfa_seqs = tuple((pair.query, pair.context) for pair in attn_patch.sequences)
            fp8_contract = Slot.of(NativeAttentionContract(
                abi=SymbolName("KvQuantSparseFlashAttentionVllm"),
                geometry=AttentionKernelSpec(
                    variant="mla_decode", phase="draft", batch_size=max(1, len(sfa_seqs)), query_tokens=tokens,
                    num_q_heads=local_q, num_kv_heads=1, head_dim=kv_lora + attn_patch.rotary_dim, v_head_dim=kv_lora,
                    sequences=sfa_seqs, causal=True, return_lse=True, kv_layout="PA_BBND",
                    kv_dtype=attn_patch.kv_dtype, query_dtype=attn_patch.draft_dtype, output_dtype=attn_patch.draft_dtype,
                    fa_quant_mode="fp8",
                    mla=Slot.of(MlaParams(kv_lora, 0, attn_patch.nope_dim, attn_patch.rotary_dim, kv_lora, head_padding_to=local_q)),
                    paged=Slot.of(PagedAttentionParams(selected_tokens=Slot.of(attn_patch.idx_topk))),
                ),
            ))
            emitted[idx] = _hydrate_source_abi(replace(
                node, logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(sym)),
                execution=replace(
                    node.execution,
                    lowering=replace(node.execution.lowering, native_kind=Slot.of(sym), kernel=Slot.of(SymbolName("npu_kv_quant_sparse_flash_attention_vllm"))),
                    attention=replace(node.execution.attention, attention_contract=fp8_contract, sel_topk=Slot.of(attn_patch.idx_topk), context_rows=Slot.of(sum(pair.context for pair in attn_patch.sequences)), indexed_attention_geometry=Slot.of(idx_geom)),
                ),
            ))
        elif node.op_id == attn_id and attn_patch.has_indexer and (not attn_patch.is_window_compressed) and attn_patch.kv_dtype in {DTypeCode.BF16, DTypeCode.FP16} and arch in {"A3", "A5"}:
            idx_geom = AttentionIndexGeometry(
                query_rows=Slot.of(tokens), logical_heads=Slot.of(local_q), physical_heads=Slot.of(local_q),
                head_dim=Slot.of(kv_lora), context_partitions=Slot.of(max(1, dcp)), top_k=Slot.of(attn_patch.idx_topk),
                kv_lengths=tuple(pair.context for pair in attn_patch.sequences),
            )
            sym = SymbolName(cann_symbols.SparseFlashAttentionVllm)
            kdecl = replace(node.execution.kernels.value if node.execution.kernels.present else KernelExecutionDeclarations(), paired_float_sfa=Slot.of(True))
            emitted[idx] = replace(
                node, logical_attrs=replace(node.logical_attrs, native_kind=Slot.of(sym)),
                execution=replace(
                    node.execution,
                    lowering=replace(node.execution.lowering, native_kind=Slot.of(sym)),
                    attention=replace(node.execution.attention, sel_topk=Slot.of(attn_patch.idx_topk), context_rows=Slot.of(sum(pair.context for pair in attn_patch.sequences)), paired_sfa=Slot.of(idx_geom), indexed_attention_geometry=Slot.of(idx_geom)),
                    kernels=Slot.of(kdecl),
                ),
            )


def _patch_draft_moe_nodes(emitted: list[LogicalOpNode], prefix: str, meta: _DraftMoePatch) -> None:
    if not meta.is_moe:
        return
    disp_id, comb_id = f"{prefix}.moe_dispatch", f"{prefix}.moe_combine"
    exp_ids = {f"{prefix}.expert_up", f"{prefix}.expert_down"}
    exp_quant_ids = {f"{prefix}.expert_up_quant", f"{prefix}.expert_down_quant"}
    for idx, node in enumerate(emitted):
        if meta.draft_qmode == "int8_dynamic" and node.semantic_kind == "quantize" and node.op_id in exp_quant_ids and node.logical_outputs and node.logical_outputs[0].shape:
            emitted[idx] = replace(node, execution=replace(node.execution, token_work=replace(node.execution.token_work, expected_rows=Slot.of(float(node.logical_outputs[0].shape[0])))))
            continue
        if meta.draft_qmode == "int8_dynamic" and node.op_id in exp_ids and node.semantic_kind == "grouped_gemm":
            emitted[idx] = replace(
                node,
                quant=replace(node.quant, activation_scale_format=Slot.of(DTypeCode.FP32), weight_scale_format=Slot.of(DTypeCode.FP32)),
            )
            continue
        if node.op_id not in {disp_id, comb_id}:
            continue
        stage_lbl: Literal["dispatch", "combine"] = "dispatch" if node.op_id == disp_id else "combine"
        if meta.use_mc2:
            sym = ("MoeDistributeDispatchV3" if meta.is_a5 else "MoeDistributeDispatchV2") if stage_lbl == "dispatch" else ("MoeDistributeCombineV3" if meta.is_a5 else "MoeDistributeCombineV2")
            nk, abi = Slot.of(SymbolName(sym)), node.logical_attrs.abi.value_or(LogicalAbiDeclaration())
            disp_int8 = stage_lbl == "dispatch" and meta.draft_qmode == "int8_dynamic"
            cq_slot = Slot.of(2) if disp_int8 else node.logical_attrs.comm_quant_mode
            disp_q = replace(node.quant, output_dtype=Slot.of(DTypeCode.INT8), output_format=Slot.of(DTypeCode.INT8), activation_scale_format=Slot.of(DTypeCode.FP32)) if disp_int8 else node.quant
            emitted[idx] = replace(node, quant=disp_q, logical_attrs=replace(node.logical_attrs, abi=Slot.of(replace(abi, comm_stage=Slot.of(stage_lbl))), native_kind=nk, ep=Slot.of(meta.ep), top_k=Slot.of(meta.top_k), num_experts=Slot.of(meta.num_experts), comm_quant_mode=cq_slot), execution=replace(node.execution, lowering=replace(node.execution.lowering, native_kind=nk), moe=replace(node.execution.moe, num_experts=Slot.of(meta.num_experts), top_k=Slot.of(meta.top_k), routing_realization=meta.ep_routing)))
        elif meta.ep > 1:
            abi = node.logical_attrs.abi.value_or(LogicalAbiDeclaration())
            emitted[idx] = replace(node, logical_attrs=replace(node.logical_attrs, abi=Slot.of(replace(abi, moe_transport_kind=Slot.of("alltoall"), comm_stage=Slot.of(stage_lbl))), ep=Slot.of(meta.ep), top_k=Slot.of(meta.top_k), num_experts=Slot.of(meta.num_experts)), execution=replace(node.execution, moe=replace(node.execution.moe, num_experts=Slot.of(meta.num_experts), top_k=Slot.of(meta.top_k), moe_transport_kind=Slot.of("alltoall"), routing_realization=meta.ep_routing)))
        elif stage_lbl == "dispatch" and meta.local_pack_spec.present:
            emitted[idx] = replace(node, quant=replace(node.quant, packed_layout=Slot.of("expert_grouped")), ports=replace(node.ports, topk_ids_producer=Slot.of(NodeId(meta.routing_ids_prod))), execution=replace(node.execution, kernels=Slot.of(KernelExecutionDeclarations(routing=meta.local_pack_spec))))
        elif stage_lbl == "combine" and meta.local_unpack_spec.present:
            emitted[idx] = replace(node, execution=replace(node.execution, fusion=replace(node.execution.fusion, semantic_effects=("moe_weighted_unpermute",)), kernels=Slot.of(KernelExecutionDeclarations(routing=meta.local_unpack_spec))))


def _emit_draft_proposals_head(
    ctx: ReplicaBuildContext, draft: DraftSpec, plan: SpeculativeExecutionPlan, *,
    call_id: str, step_count: int, draft_tokens: int, prop_rows: int, d_hidden: int,
    draft_dtype: DTypeCode, prev_val: TensorValue, cap_decl: Slot[PhysicalCaptureDeclaration],
    publish_proposals: bool, explain: ExplainAccumulator,
) -> list[LogicalOpNode]:
    """Emit draft final norm, LM head, optional EAGLE3 ``d2t`` expansion or DSpark Markov head."""
    draft_vocab = draft.vocab_size or ctx.model.vocab_size
    expands_vocab = draft.kind in _EAGLE_METHODS and draft_vocab < ctx.model.vocab_size
    out_dtype, out_vocab = (DTypeCode.FP32, ctx.model.vocab_size) if expands_vocab else (draft_dtype, draft_vocab)
    b = LogicalGraphBuilder(prefix=call_id, layer_idx=-1, role="draft", stage=ctx.stage, requests=ctx.request_ids, replica=ctx.replica, capture_intent=Slot.of(plan.draft_capture_intent))
    h_in = b.input("hidden", prev_val.layout.shape, draft_dtype, producer=NodeId(prev_val.producer) if prev_val.producer else None, port=PortName(str(prev_val.output)))
    normed = b.norm(h_in, kind="rmsnorm", eps=Slot.of(ctx.model.norm_eps), has_weight=True, name="final_norm").normed
    head_in = (
        b.materialize_view(b.narrow(normed, axis=0, start=0, length=prop_rows), name="select_hidden")
        if normed.layout.shape[0] > prop_rows
        else normed
    )
    logits = b.matmul(head_in, weight_shape=(draft_vocab, d_hidden), transpose_b=True, name="lm_head", capture=cap_decl)

    if expands_vocab:
        b.native_vector(((PortName("draft_logits"), logits),), family=make_op_family("state_scatter"), output_dtype=Slot.of(DTypeCode.FP32), name="d2t_scatter", capture=cap_decl)
    elif plan.archetype == "dflash" and draft.markov_rank > 0 and draft.kind != "dflash":
        cur_logits = logits
        for m_idx in range(max(1, plan.proposal_tokens)):
            mk_emb = b.native_vector(((PortName("x"), b.input(f"markov_tok_{m_idx}", (prop_rows, draft.markov_rank), draft_dtype)),), family=make_op_family("embedding"), extra_deps=(NodeId(cur_logits.producer),), name=f"markov_lookup_{m_idx}", capture=cap_decl)[0]
            mk_delta = b.matmul(mk_emb, weight_shape=(draft_vocab, draft.markov_rank), transpose_b=True, name=f"markov_gemm_{m_idx}", capture=cap_decl)
            cur_logits = b.vector_ssa((VectorTermBinding("sum_out", "binary", "add", ("base", "delta"), (prop_rows, draft_vocab), draft_dtype),), ((PortName("base"), cur_logits), (PortName("delta"), mk_delta)), family=make_op_family("add"), name=f"markov_bias_{m_idx}", capture=cap_decl)

    head_nodes = list(b.emit_logical_nodes(stage=ctx.stage, requests=ctx.request_ids, layer_idx=-1, phase="draft"))
    _stamp_draft_expected_rows(head_nodes)
    prop_shape = (prop_rows, out_vocab)
    prop_out = TensorSpec("proposals", prop_shape, out_dtype, tensor_bytes(prop_shape, out_dtype))
    raw_prop = head_nodes[-1]
    exec_contract = replace(raw_prop.execution, speculation=OpSpeculationContract(draft_vocab_size=Slot.of(draft_vocab))) if expands_vocab else raw_prop.execution
    out_layout = TensorLayoutDeclaration(shape=Slot.of(prop_shape), storage_shape=Slot.of(prop_shape))
    head_nodes[-1] = replace(
        raw_prop, op_id=f"{call_id}.proposals", logical_outputs=(prop_out,), execution=exec_contract,
        ports=replace(raw_prop.ports, primary_output=Slot.of(PortName("proposals")), published_call_output=Slot.of(PortName("proposals")) if publish_proposals else EMPTY_SLOT, component_exit=Slot.of(True), output_layout=Slot.of(out_layout), tensor_outputs=tuple(replace(p, port=PortName("proposals"), dtype=Slot.of(out_dtype), shape=Slot.of(prop_shape), layout=Slot.of(out_layout), producer=Slot.of(NodeId(f"{call_id}.proposals"))) if i == 0 else p for i, p in enumerate(raw_prop.ports.tensor_outputs))),
        is_component_exit=True, published_call_output_port=Slot.of("proposals") if publish_proposals else EMPTY_SLOT, speculative_role=Slot.of("draft_step"),
    )
    explain.add_node(f"op:{call_id}.proposals", "logical_op", f"{plan.archetype.upper()} draft proposals head", (("draft_steps", str(step_count)), ("draft_tokens", str(draft_tokens)), ("proposal_rows", str(prop_rows)), ("expands_vocab", str(expands_vocab)), ("draft_enforce_eager", str(plan.draft_enforce_eager))))
    explain.link("policy:speculation", f"op:{call_id}.proposals", "emits_draft_proposals")
    return head_nodes


def emit_speculative_accept_and_draft(
    ctx: ReplicaBuildContext, logits_val: TensorValue, explain: ExplainAccumulator,
) -> tuple[LogicalOpNode, ...]:
    """Emit speculative acceptance node and full MTP/EAGLE/DFlash draft subgraphs."""
    sp = ctx.scenario.speculation
    if sp.method == "none" or sp.proposal_tokens <= 0 or not any(v.draft_proposal_tokens > 0 for v in ctx.views):
        return ()

    draft = resolve_effective_draft_spec(ctx)
    plan = resolve_speculation_plan(ctx, draft=draft)
    accept_shape = (ctx.logit_rows, 1)
    accept_cap = (
        Slot.of(replace(
            ctx.capture_decl.value,
            graph_active_query_rows=Slot.of(ctx.logit_rows),
            graph_physical_query_rows=Slot.of(max(ctx.logit_rows, ctx.capture_decl.value.graph_physical_query_rows.value_or(ctx.logit_rows))),
        ))
        if ctx.capture_decl.present else EMPTY_SLOT
    )
    accept_node = LogicalOpNode(
        op_id="accept", semantic_kind="acceptance", layer_idx=-1, role=ctx.role,
        logical_inputs=(TensorSpec(str(logits_val.output), logits_val.layout.shape, logits_val.dtype, tensor_bytes(logits_val.layout.shape, logits_val.dtype)),),
        logical_outputs=(TensorSpec("acceptance", accept_shape, DTypeCode.FP32, tensor_bytes(accept_shape, DTypeCode.FP32)),),
        data_deps=(logits_val.producer,) if logits_val.producer else (), control_deps=(),
        quant_role="sampling", stage=ctx.stage, requests=ctx.request_ids,
        semantics=Slot.of(SpeculationSamplingSemantics("rejection_resample", False, "target_greedy", sp.proposal_tokens)),
        input_producers=((0, logits_val.producer, str(logits_val.output)),) if logits_val.producer else (),
        published_call_output_port=Slot.of("acceptance"), speculative_role=Slot.of("rejection_sample"),
        logical_attrs=LogicalOpAttributes(vocab_size=Slot.of(ctx.model.vocab_size), num_tokens=Slot.of(ctx.logit_rows), k=Slot.of(sp.proposal_tokens)),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(semantic_family=Slot.of(OpFamilyId("acceptance"))),
            token_work=OpTokenWorkContract(vocab_size=Slot.of(ctx.model.vocab_size), expected_rows=Slot.of(float(ctx.logit_rows))),
            speculation=OpSpeculationContract(consumes_rng=Slot.of(False)),
        ),
        capture=accept_cap, capture_intent=Slot.of(ctx.capture_intent),
    )
    nodes: list[LogicalOpNode] = [accept_node]
    explain.add_node("op:accept", "logical_op", f"{plan.archetype.upper()} rejection acceptance", (("method", sp.method), ("proposal_tokens", str(sp.proposal_tokens)), ("expected_acceptance_length", f"{plan.expected_acceptance_length:.2f}"), ("accepted_total", str(plan.accepted_total)), ("verify_capture_bucket", str(plan.verify_capture_bucket))))
    explain.link("policy:speculation", "op:accept", "emits_speculative_verify")

    if draft is None or not draft.layer_plans:
        return tuple(nodes)

    draft_dtype, d_hidden, plans = resolve_dtype_code(draft.activation_dtype, ctx.act_dtype), draft.hidden_size or ctx.model.hidden_size, tuple(draft.layer_plans)
    draft_qmode = _resolve_draft_quant_mode(ctx, draft)
    is_parallel = plan.archetype == "dflash"
    steps = 1 if is_parallel else max((v.draft_proposal_tokens for v in ctx.views), default=sp.proposal_tokens)
    multi_mod = draft.kind == "mtp" and len(plans) > 1 and draft.execution_mode != "cyclic_nextn" and (draft.execution_mode == "multi_module_mtp" or steps > 1)
    modular = len(plans) > 1 and (draft.execution_mode == "cyclic_nextn" or multi_mod)
    publish_proposals, prev_dep = ctx.model.auxiliary.present, NodeId("accept")
    prev_hidden: TensorValue | None = None
    layer_vers: dict[int, int] = {}

    for step_idx in range(steps):
        call_id = f"draft{step_idx}"
        if is_parallel:
            extra_anchor = 1 if (draft.kind == "dflash" or not draft.sample_from_anchor.value_or(True)) else 0
            q_lens, raw_ctxs = tuple((v.draft_proposal_tokens or sp.proposal_tokens) + extra_anchor for v in ctx.views), tuple(v.context for v in ctx.views)
        else:
            q_lens = tuple(v.verify_query_len if (step_idx == 0 or multi_mod) else 1 for v in ctx.views)
            raw_ctxs = tuple(v.context if (step_idx == 0 or multi_mod) else v.context + (v.draft_advanced_tokens or v.verify_query_len) + step_idx - 1 for v in ctx.views)
        seq_lens = tuple(cap_draft_context_len(c, q, plan.draft_max_model_len) + q for c, q in zip(raw_ctxs, q_lens, strict=True))
        draft_tokens = sum(q_lens)
        step_cap = build_draft_capture_declaration(ctx.step, draft_tokens, -1, draft_enforce_eager=plan.draft_enforce_eager)

        head_nodes, cur_hidden = _emit_draft_feature_head(ctx, draft, plan, call_id=call_id, step_idx=step_idx, draft_tokens=draft_tokens, draft_dtype=draft_dtype, prev_dep=prev_dep, prev_hidden=prev_hidden, cap_decl=step_cap, explain=explain)
        nodes.extend(head_nodes)
        active_layers = ((step_idx % len(plans), plans[step_idx % len(plans)]),) if modular else tuple(enumerate(plans))

        for d_layer_idx, d_plan in active_layers:
            prefix = f"{call_id}.s{ctx.stage}.l{d_layer_idx}"
            layer_cap = build_draft_capture_declaration(ctx.step, draft_tokens, d_layer_idx, draft_enforce_eager=plan.draft_enforce_eager)
            b = LogicalGraphBuilder(prefix=prefix, layer_idx=d_layer_idx, role="draft", stage=ctx.stage, requests=ctx.request_ids, replica=ctx.replica, capture_intent=Slot.of(plan.draft_capture_intent))
            l_in = b.input("hidden", cur_hidden.layout.shape, draft_dtype, producer=NodeId(cur_hidden.producer) if cur_hidden.producer else None, port=PortName(str(cur_hidden.output)))
            raw_ver = layer_vers.get(d_layer_idx)
            ver = raw_ver if raw_ver is not None else 0
            if d_plan.attention == "mla":
                attn_out, attn_patch = _emit_draft_mla_block(b, ctx, d_plan, draft, plan, l_in, d_layer_idx=d_layer_idx, state_ver=ver, q_lens=q_lens, seq_lens=seq_lens, draft_tokens=draft_tokens, d_hidden=d_hidden, draft_dtype=draft_dtype, cap_decl=layer_cap, draft_qmode=draft_qmode)
                kv_planes: tuple[StateObligationPlane, ...] = (attn_patch.kv_plane,)
            else:
                attn_out, attn_patch = _emit_draft_gqa_block(b, ctx, d_plan, draft, plan, l_in, d_layer_idx=d_layer_idx, state_ver=ver, q_lens=q_lens, seq_lens=seq_lens, draft_tokens=draft_tokens, d_hidden=d_hidden, draft_dtype=draft_dtype, cap_decl=layer_cap, prefix=prefix, explain=explain)
                kv_planes = ("kv_k", "kv_v")
            layer_vers[d_layer_idx] = ver + 1

            cur_hidden, moe_patch = _emit_draft_ffn_block(b, ctx, d_plan, draft, attn_out, l_in, d_layer_idx=d_layer_idx, draft_tokens=draft_tokens, d_hidden=d_hidden, draft_dtype=draft_dtype, cap_decl=layer_cap, draft_qmode=draft_qmode)
            emitted = list(b.emit_logical_nodes(stage=ctx.stage, requests=ctx.request_ids, layer_idx=d_layer_idx, phase="draft"))
            if attn_patch.norm_ctx is not None:
                apply_norm_patches(emitted, attn_patch.norm_ctx)
            mark_structural_control_nodes_zero_kernel(emitted)
            patch_node_in_list(emitted, f"{prefix}.kv_cache_store", state_obligation_planes=kv_planes, capture=layer_cap)
            if attn_patch.has_indexer:
                idx_planes: tuple[StateObligationPlane, ...] = ("dsa_index", "conv") if attn_patch.has_kpool_conv else ("dsa_index",)
                patch_node_in_list(emitted, f"{prefix}.index_cache_store", state_obligation_planes=idx_planes, capture=layer_cap)
            eff_page_size = attn_patch.page_size or ctx.block_size
            patch_node_in_list(emitted, f"{prefix}.{attn_patch.attn_name}", attention_sequences=attn_patch.sequences, kv_heads=Slot.of(attn_patch.kv_heads), page_size=Slot.of(eff_page_size), kv_lora_rank=attn_patch.kv_lora_rank, rotary_dim=Slot.of(attn_patch.rotary_dim), program_kind=Slot.of("indexed_attention") if attn_patch.has_indexer else EMPTY_SLOT, capture=layer_cap)
            if attn_patch.fa_quant_mode == "mxfp8_qfa" and d_plan.attention != "mla":
                kv_ports = (
                    KvPortGeometry(PortName("key"), attn_patch.kv_heads, attn_patch.gqa_head_dim, attn_patch.kv_dtype),
                    KvPortGeometry(PortName("value"), attn_patch.kv_heads, attn_patch.gqa_head_dim, attn_patch.kv_dtype),
                )
                for idx, node in enumerate(emitted):
                    if node.op_id == f"{prefix}.kv_cache_store":
                        emitted[idx] = replace(node, ports=replace(node.ports, kv_ports=kv_ports), execution=replace(node.execution, memory=replace(node.execution.memory, cache_source_residency=Slot.of("unresolved"))))
                    elif node.op_id == f"{prefix}.{attn_patch.attn_name}":
                        emitted[idx] = replace(
                            node, semantic_kind="gqa",
                            logical_attrs=replace(node.logical_attrs, fa_quant_mode=Slot.of("mxfp8_qfa")),
                            quant=replace(node.quant, query_dtype=Slot.of(DTypeCode.FP8_E4M3), kv_cache_dtype=Slot.of(attn_patch.kv_dtype), compute_dtype=Slot.of(DTypeCode.FP8_E4M3)),
                        )
            _patch_draft_mla_nodes(emitted, prefix, attn_patch, arch=ctx.scenario.hardware.arch_family, dcp=ctx.scenario.parallel.dcp)
            _patch_draft_moe_nodes(emitted, prefix, moe_patch)
            _stamp_draft_expected_rows(emitted)
            nodes.extend(emitted)
            prev_dep = NodeId(cur_hidden.producer)

        prev_hidden = cur_hidden
        if step_idx + 1 == steps:
            prop_rows = sum(v.draft_proposal_tokens or sp.proposal_tokens for v in ctx.views) if draft.kind == "dflash" else len(ctx.views)
            prop_cap = build_draft_capture_declaration(ctx.step, prop_rows, -1, draft_enforce_eager=plan.draft_enforce_eager)
            nodes.extend(_emit_draft_proposals_head(ctx, draft, plan, call_id=call_id, step_count=steps, draft_tokens=draft_tokens, prop_rows=prop_rows, d_hidden=d_hidden, draft_dtype=draft_dtype, prev_val=cur_hidden, cap_decl=prop_cap, publish_proposals=publish_proposals, explain=explain))

    return tuple(nodes)


__all__ = [
    "SpeculationArchetype", "SpeculativeExecutionPlan", "align_verify_capture_bucket",
    "build_draft_capture_declaration", "build_synthetic_eagle3_gqa_draft", "cap_draft_context_len",
    "emit_conv_with_verify_transaction", "emit_kv_cache_with_verify_transaction",
    "emit_recurrent_with_verify_transaction", "emit_speculative_accept_and_draft",
    "resolve_acceptance_length", "resolve_effective_draft_spec", "resolve_speculation_plan",
    "should_emit_kv_verify_transaction", "should_emit_verify_rollback",
]
