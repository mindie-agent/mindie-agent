# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Speculation policy, capture bounds and verification transactions.

[Role] Resolve typed draft and acceptance plans. Emit target KV, convolution
  and recurrent state transactions, including accepted-prefix KDA replay.
[Invariants] Keep each request's accepted length independent. State transitions
  are checked by the conservation pass.
[Timeouts & Locks] Pure in-memory resolution and SSA construction.
[Side-Effect Policy] Append to caller-owned builders and explain accumulators.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from math import ceil, floor
from typing import Literal

from mindie_agent.sim.catalog.companion_drafts import COMPANION_DRAFTS, CompanionDraft
from mindie_agent.sim.catalog.draft import (
    BLOCK_DRAFT_METHODS,
    optional_draft_spec,
)
from mindie_agent.sim.catalog.draft_spec import draft_compatible_with_spec_method
from mindie_agent.sim.catalog.paired_sfa import validate_dspark_cache
from mindie_agent.sim.ir.bindings import BufferName, DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.leaf_specs import (
    CausalConvParams,
    GdnParams,
    KdaParams,
    RecoverSsmParams,
    RecurrentKernelSpec,
)
from mindie_agent.sim.ir.logical_graph import (
    CaptureIntentSpec,
    LogicalOpNode,
    PortFourLayerGeometry,
    StateAliasSpec,
    StateHandleId,
    TransactionId,
)
from mindie_agent.sim.ir.op_contracts import (
    PhysicalCaptureDeclaration,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    NativeCallDeclaration,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_enums import CacheKind
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
    OpRecurrentContract,
)
from mindie_agent.sim.ir.op_semantics import (
    VectorTermBinding,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.ssa_builder import (
    LogicalGraphBuilder,
    SsaOpSpec,
)
from mindie_agent.sim.resolve.step import ResolvedStep
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import (
    ContextProjectionMode,
    DraftExecutionMode,
    DraftInputMode,
    DraftKind,
    DraftSpec,
    LayerAttention,
    LayerPlan,
    LayerSequence,
)
from mindie_agent.sim.schema.tensors import TensorValue
from mindie_agent.sim.schema.workload import (
    SYNTHETIC_EAGLE3_GQA_PROVENANCE,
    commit_tokens_for_view,
)
from mindie_agent.sim.spec.overrides import is_set, resolve_or
from mindie_agent.sim.spec.types import SpeculationMethod

from .common import (
    ExplainAccumulator,
    LayerBuildContext,
    ReplicaBuildContext,
    build_capture_declaration,
    make_op_family,
    resolve_dtype_code,
    stage_for_layer,
    tensor_bytes,
)
from .modes import AdmissionTier, CaptureMode, OpKind, SpeculationMode, StepKind


class SpeculationArchetype(StrEnum):
    NONE = "none"
    MTP = "mtp"
    EAGLE = "eagle"
    DFLASH = "dflash"
    NGRAM = "ngram"
    DRAFT_MODEL = "draft_model"


_EAGLE_METHODS = frozenset({SpeculationMode.EAGLE, SpeculationMode.EAGLE3})
_EAGER_CAPTURE_INTENT = CaptureIntentSpec(capture_mode="eager")
_EXTRA_COMPANION_DRAFTS: dict[str, CompanionDraft] = {
    "redhatai/qwen3-8b-speculator.eagle3": CompanionDraft(
        DraftKind.EAGLE3.value, 1, 4096, 12288, 32, 8, 128, 32000, 40960,
    ),
    "thoughtworks/minimax-m2.5-eagle3": CompanionDraft(
        DraftKind.EAGLE3.value, 1, 3072, 8192, 24, 8, 128, 32000, 196608, target_layers=(1, 30, 58),
    ),
    "z-lab/qwen3.5-27b-dflash": CompanionDraft(
        DraftKind.DFLASH.value, 6, 5120, 17408, 32, 8, 128, 248320, 262144,
        (1, 10, 18, 27, 35, 44, 52, 61), 4096, 16, False, full_attention_layers=(5,),
    ),
}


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

    @property
    def uses_parallel_block(self) -> bool:
        return self.archetype == SpeculationArchetype.DFLASH

    @property
    def uses_autoregressive_head(self) -> bool:
        return self.archetype in {SpeculationArchetype.MTP, SpeculationArchetype.EAGLE}

    @property
    def uses_eagle(self) -> bool:
        return self.archetype == SpeculationArchetype.EAGLE


# worker/v2/block_table.py, compute_slot_mappings. This is the token
# iteration tile, independent of the number of tokens in one cache block.
_SLOT_MAPPING_TILE_TOKENS = 1024


def verify_block_table_bytes(ctx: ReplicaBuildContext) -> int:
    """Count masked int32 table loads for the declared paged slot group.

    The kernel stages a power-of-two window per query tile starting at
    the minimum block index. Only the public manager-block stride clips
    the window. Padding-only requests do not own a row.
    """
    block = ctx.block_size
    limit = ctx.scenario.capacity.max_model_len
    if block < 1 or limit < 1:
        raise ModelingError(f"verify_invalid_block_table_geometry:{block}:{limit}")
    stride = ceil(limit / block)
    minimum = ceil(_SLOT_MAPPING_TILE_TOKENS / block) + 1
    window = 1 << (minimum - 1).bit_length()
    entries = 0
    for context, rows in zip(ctx.context_lens, ctx.q_lens, strict=True):
        for start in range(0, rows, _SLOT_MAPPING_TILE_TOKENS):
            base = (context + start) // block
            entries += min(window, max(0, stride - base))
    return tensor_bytes((entries,), DTypeCode.INT32)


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
    plan = LayerPlan(
        index=0, native_layer_id=0, scope="draft", attention="gqa", architecture="gqa", ffn="dense",
        num_heads=num_heads, num_kv_heads=num_kv, head_dim=head_dim, intermediate_size=inter,
        kv_cache_elements=2 * num_kv * head_dim, kv_owner_layer_id=0,
    )
    activation_dtype = model.activation_dtype.strip()
    kv_dtype = model.kv_dtype.strip()
    if not activation_dtype or not kv_dtype:
        raise ModelingError("synthetic_eagle3_draft_requires_declared_model_dtypes")
    draft = DraftSpec(
        kind=DraftKind.EAGLE3, layers=1, hidden_size=model.hidden_size, intermediate_size=inter,
        num_heads=num_heads, num_kv_heads=num_kv, head_dim=head_dim,
        q_width=num_heads * head_dim, kv_width=num_kv * head_dim, attention_kind=LayerAttention.GQA, input_mode=DraftInputMode.CONCAT,
        target_layer_ids=(0, max(0, model.layers // 2), max(0, model.layers - 1)),
        vocab_size=model.vocab_size, activation_dtype=activation_dtype, kv_dtype=kv_dtype,
        layer_plans=LayerSequence.from_layers((plan,)), execution_mode=DraftExecutionMode.EAGLE3_SERIAL,
        independent_context=True, context_projection_mode=ContextProjectionMode.NONE, target_shared_embedding=True,
        output_head_owned=True, output_head_count=1, max_position_embeddings=max_position_embeddings,
        is_synthetic=True, draft_provenance=SYNTHETIC_EAGLE3_GQA_PROVENANCE, target_hidden_size=model.hidden_size,
    )
    draft.validate()
    return draft


def resolve_effective_draft_spec(ctx: ReplicaBuildContext) -> DraftSpec | None:
    """Resolve active ``DraftSpec`` from model auxiliary slots, companions, or guarded synthesis."""
    sp = ctx.scenario.speculation
    method = SpeculationMode(sp.method)
    if method in {SpeculationMode.NONE, SpeculationMode.NGRAM} or sp.proposal_tokens <= 0:
        return None
    allow_synth = resolve_or(ctx.scenario.spec.speculation.allow_synthetic_gqa_draft, False)
    if allow_synth and ctx.scenario.admission_tier == AdmissionTier.CERTIFIED_SHIPPING.value:
        raise ModelingError("synthetic_gqa_draft_forbidden_in_certified_shipping")
    if method == SpeculationMode.MTP and sp.proposal_tokens > 3 and ctx.model.auxiliary.present and ctx.model.auxiliary.value.dspark.present:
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
        if method == SpeculationMode.MTP and (not aux.mtp.present) and aux.dspark.present and aux.dspark.value.uses_parallel_block:
            raise ModelingError(f"speculative_contract_method_archetype_mismatch:{method}!={aux.dspark.value.kind}")
        candidates = (aux.dspark, aux.mtp) if method in BLOCK_DRAFT_METHODS else (aux.mtp, aux.dspark)
        for slot in candidates:
            if slot.present and draft_compatible_with_spec_method(slot.value, method):
                slot.value.validate()
                validate_dspark_cache(eff_model, ctx.scenario.parallel.dcp, slot.value)
                return slot.value
        if method == SpeculationMode.MTP and aux.mtp.present:
            return optional_draft_spec(ctx.model, DraftKind.MTP.value)
        for slot in candidates:
            if slot.present and not allow_synth:
                raise ModelingError(f"speculative_contract_method_archetype_mismatch:{method}!={slot.value.kind}")
    target_kind = (
        DraftKind.EAGLE3.value if method in _EAGLE_METHODS
        else DraftKind.DFLASH.value if method == SpeculationMode.DFLASH2 else method.value
    )
    if (not allow_synth) and target_kind in {DraftKind.EAGLE3, DraftKind.DFLASH, DraftKind.DSPARK}:
        norm_name = ctx.model.name.strip().lower().replace("_", "-")
        matches = [
            repo for repo, comp in all_companions.items()
            if comp.kind == target_kind and comp.hidden_size == ctx.model.hidden_size
        ]
        if matches:
            def companion_priority(repo: str) -> tuple[bool, str]:
                return norm_name not in repo.replace("_", "-"), repo

            matches.sort(key=companion_priority)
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
    if method in {SpeculationMode.NONE, SpeculationMode.NGRAM, SpeculationMode.DRAFT_MODEL}:
        return SpeculationArchetype(method)
    if method in BLOCK_DRAFT_METHODS or (draft is not None and draft.uses_parallel_block):
        return SpeculationArchetype.DFLASH
    if method in _EAGLE_METHODS or (draft is not None and draft.kind in {DraftKind.EAGLE, DraftKind.EAGLE3}):
        return SpeculationArchetype.EAGLE
    return SpeculationArchetype.MTP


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
    verify_bucket = align_verify_capture_bucket(
        ctx.active_tokens, verify_width, ctx.scenario.capture.decode_capture_buckets,
        enforce_eager=ctx.step.capture_mode in {CaptureMode.NONE, CaptureMode.EAGER},
    )
    return SpeculativeExecutionPlan(
        method=sp.method, archetype=_archetype_for(sp.method, draft), proposal_tokens=sp.proposal_tokens, verify_width=verify_width,
        expected_acceptance_length=expected_acc, accepted_per_seq=accepted_per_seq, accepted_total=accepted_total, proposed_total=proposed_total,
        full_acceptance=proposed_total > 0 and accepted_total >= proposed_total, draft_max_model_len=min(caps) if caps else 0,
        draft_enforce_eager=sp.draft_enforce_eager, allow_synthetic_gqa_draft=resolve_or(raw_sp.allow_synthetic_gqa_draft, False),
        recover_ssm=sp.recover_ssm, verify_capture_bucket=verify_bucket,
        draft_capture_intent=_EAGER_CAPTURE_INTENT if sp.draft_enforce_eager else ctx.capture_intent,
    )


def build_draft_capture_declaration(
    step: ResolvedStep, active_tokens: int, layer_idx: int, *, draft_enforce_eager: bool,
) -> Slot[PhysicalCaptureDeclaration]:
    """Build draft ``PhysicalCaptureDeclaration``, honoring independent ``draft_enforce_eager``."""
    return EMPTY_SLOT if draft_enforce_eager else build_capture_declaration(step, active_tokens, layer_idx)


@dataclass(frozen=True, slots=True)
class KdaStateGeometry:
    """One checkpoint layout shared by verification and accepted-prefix replay."""

    key_heads: int
    heads: int
    dk: int
    dv: int
    history: int
    conv_dtype: DTypeCode
    state_dtype: DTypeCode

    @property
    def channels(self) -> int:
        return 2 * self.key_heads * self.dk + self.heads * self.dv


def kda_state_geometry(ctx: ReplicaBuildContext, layer: LayerPlan) -> KdaStateGeometry:
    shards = ctx.scenario.parallel.tp * ctx.scenario.parallel.pcp
    key_heads = layer.linear_key_heads or layer.linear_heads or 32
    heads = layer.linear_value_heads or layer.linear_heads or key_heads
    dk = layer.linear_key_head_dim or layer.linear_head_dim or 128
    return KdaStateGeometry(
        max(1, key_heads // shards), max(1, heads // shards), dk, layer.linear_head_dim or dk,
        max(1, (layer.conv_kernel or 4) - 1), resolve_dtype_code(layer.conv_state_dtype, ctx.act_dtype),
        resolve_dtype_code(layer.recurrent_state_dtype, DTypeCode.FP32),
    )


def _kda_verify_active(ctx: ReplicaBuildContext) -> bool:
    return any(v.phase == StepKind.DECODE.value and not v.padding and v.verify_query_len > 1 for v in ctx.views)


def _kda_commit_lengths(
    ctx: ReplicaBuildContext, plan: SpeculativeExecutionPlan,
) -> tuple[tuple[int, ...], tuple[str, ...]]:
    """Explicit integer advancements win. Estimate unobserved rows only for the structural plan."""
    lengths: list[int] = []
    projected: list[str] = []
    for view, width in zip(ctx.views, ctx.q_lens, strict=True):
        if view.padding or view.phase != StepKind.DECODE.value or width < 2:
            lengths.append(0)
            continue
        if view.draft_acceptance_resolved or view.draft_advanced_tokens:
            advance = commit_tokens_for_view(view)
        else:
            # Spread the fractional expectation across requests. Never mutate
            # RequestView or present this projection as a sampled acceptance.
            i = len(projected)
            mean = min(float(width), plan.expected_acceptance_length)
            advance = floor((i + 1) * mean) - floor(i * mean)
            projected.append(str(view.request_id))
        if advance > width:
            raise ModelingError(f"kda_commit_exceeds_verify_width:{view.request_id}:{advance}:{width}")
        lengths.append(advance)
    return tuple(lengths), tuple(projected)


def _kda_call(
    symbol: str, outputs: tuple[tuple[str, tuple[int, ...], DTypeCode], ...],
) -> Slot[NativeCallDeclaration]:
    return Slot.of(NativeCallDeclaration(
        abi_id=Slot.of(symbol), native_kinds=(symbol,),
        outputs=tuple(TensorGeometry(PortName(p), Slot.of(dt), Slot.of(shape)) for p, shape, dt in outputs),
    ))


def _kda_publish(
    ctx: ReplicaBuildContext, builder: LogicalGraphBuilder, layer: int, commit: NodeId,
) -> LogicalOpNode:
    """The shared launches write each layer once. The SSA aliases publish no extra copy."""
    prefix = f"s{ctx.stage}.l{layer}"
    aliases: list[StateAliasSpec] = []
    planes: tuple[Literal["conv", "ssm"], ...] = ("conv", "ssm")
    for plane in planes:
        handle = StateHandleId(f"{prefix}.{plane}")
        builder.declare_state(handle, plane, initial_version=0, native_layer_id=Slot.of(layer))
        aliases.append(builder.advance_state_alias(
            handle, alias_kind="recurrent_slot_update", backing_pool_id=Slot.of(BufferName(f"{prefix}.{plane}_state_pool")),
        ))
    return LogicalOpNode(
        op_id=f"{prefix}.kda_state_publish", semantic_kind="state_publish", layer_idx=layer, role=ctx.role,
        logical_inputs=(), logical_outputs=(), data_deps=(), control_deps=(commit.value,), quant_role="state_publish",
        stage=ctx.stage, requests=ctx.request_ids, state_aliases=tuple(aliases), native_layer_id=Slot.of(layer),
        is_component_exit=True, capture_intent=Slot.of(_EAGER_CAPTURE_INTENT),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(launch_count=Slot.of(0)),
            recurrent=OpRecurrentContract(state_contract=Slot.of("state_publish"), recurrent_attention_kind=Slot.of("kda")),
        ),
    )


def _kda_commit_group(
    ctx: ReplicaBuildContext, geometry: KdaStateGeometry, layers: tuple[int, ...],
    lengths: tuple[int, ...], suffix: str,
) -> tuple[LogicalOpNode, ...]:
    """prepare_commit_plan -> compact_conv_state -> commit_kda_state, once per compatible stage."""
    builder = LogicalGraphBuilder(
        prefix=f"s{ctx.stage}", layer_idx=-1, role=ctx.role, stage=ctx.stage, requests=ctx.request_ids,
        replica=ctx.replica, capture_intent=Slot.of(_EAGER_CAPTURE_INTENT),
    )
    count, batch = len(layers), len(lengths)
    active = sum(n > 0 for n in lengths)
    rec = OpRecurrentContract(
        recurrent_attention_kind=Slot.of("kda"), num_layers=Slot.of(count), state_rows=Slot.of(active),
    )
    i32 = DTypeCode.INT32
    def pool_view(name: str, shape: tuple[int, ...], dtype: DTypeCode) -> TensorValue:
        value, = builder.native_vector(
            (), family=make_op_family("view"), name=f"kda_{name}_view{suffix}",
            native_call=Slot.of(NativeCallDeclaration(outputs=(
                TensorGeometry(PortName(name), Slot.of(dtype), Slot.of(shape)),
            ))),
        )
        return value

    indices = pool_view("state_indices", (batch,), i32)
    plan_inputs = (
        (PortName("num_accepted"), pool_view("num_accepted", (batch,), i32)),
        (PortName("request_indices"), pool_view("request_indices", (batch,), i32)),
        (PortName("state_indices"), indices),
        (PortName("query_start_loc"), pool_view("query_start_loc", (batch + 1,), i32)),
    )
    commit_lens, final_indices = builder.native_vector(
        plan_inputs, name=f"kda_prepare_commit_plan{suffix}",
        native_call=_kda_call("_prepare_commit_plan_kernel", (
            ("commit_lens", (batch,), i32), ("final_state_indices", (batch,), i32),
        )),
    )
    selection = ((PortName("state_indices"), indices), (PortName("commit_lens"), commit_lens),
                 (PortName("final_state_indices"), final_indices))
    conv = (active, count, geometry.channels, geometry.history)
    # The Triton grid shards the channel axis for every layer and live request.
    histories = (active * count * geometry.channels, geometry.history)
    conv_inputs = ((PortName("conv_state"), pool_view("conv_state", histories, geometry.conv_dtype)), *selection)
    compact = builder.vector_ssa(
        (VectorTermBinding("conv_state_out", "indexed_move", "gather", ("conv_state", "commit_lens"),
                           histories, geometry.conv_dtype),), conv_inputs, independent_rows=histories[0],
        name=f"kda_compact_conv_state{suffix}", output_bindings=((PortName("conv_state_out"), PortName("conv_state_out")),),
    )
    heads, dk, dv = geometry.heads, geometry.dk, geometry.dv
    state_shape = (active, count, heads, dv, dk)
    state = pool_view("state", state_shape, geometry.state_dtype)
    record_rows = (sum(lengths), count, heads)
    # The ABI matrix only inventories two-byte lanes for this cache. The
    # caller supplies a byte-preserving pair per FP32 correction. The device
    # view below is authoritative and must stay source-only evidence.
    correction = pool_view("correction_cache", (*record_rows, dv, 2), DTypeCode.BF16)
    keys = pool_view("kg_cache", (*record_rows, 2, dk), ctx.act_dtype)
    inputs: tuple[tuple[PortName, TensorValue], ...] = ((PortName("state"), state), (PortName("correction_cache"), correction), (PortName("kg_cache"), keys), *selection)
    commit_spec = RecurrentKernelSpec(
        variant="recover_ssm_commit", lengths=ctx.q_lens, dtype=ctx.act_dtype, state_dtype=geometry.state_dtype,
        kda=Slot.of(KdaParams(heads, geometry.key_heads, dk, dv, state_v_first=True)),
        recover_ssm=Slot.of(RecoverSsmParams(
            max_num_seqs=max(ctx.scenario.capacity.max_num_seqs, batch), accepted_lengths=Slot.of(lengths),
            record_bytes_per_token=kda_record_bytes(heads, dk, dv, ctx.act_dtype, save_raw_key=False),
            record_dtype=DTypeCode.FP32, kg_dtype=ctx.act_dtype, num_layers=count, single_checkpoint=True,
        )),
    )
    committed, = builder.recurrent(
        state, kind="recover_ssm_commit", family=Slot.of(make_op_family("recover_ssm")), name=f"recover_ssm_commit{suffix}",
        recurrent_spec=Slot.of(commit_spec), output_layout=Slot.of(state.layout), output_dtype=Slot.of(state.dtype),
        output_ports=(PortName("state_out"),), extra_inputs=inputs[1:], control_deps=(NodeId(compact.producer),),
        native_call=_kda_call("_commit_kda_state_kernel", (("state_out", state_shape, state.dtype),)),
    )

    def configure(node: SsaOpSpec) -> SsaOpSpec:
        if node.semantic_kind == OpKind.VIEW.value:
            output = PortName(node.logical_outputs[0].name)
            return replace(
                node, ports=replace(node.ports, primary_output=Slot.of(output), tensor_outputs=(),
                                    materialization=Slot.of("view"), materialized=Slot.of(True), source_input=Slot.of(output)),
                quant=replace(node.quant, quantization_scope=Slot.of("none" if node.logical_outputs[0].dtype == i32 else "dense")),
                execution=replace(node.execution, lowering=replace(node.execution.lowering, launch_count=Slot.of(0))),
            )
        if node.op_id == commit_lens.producer:
            node = replace(node, control_deps=("accept",))
            contract = replace(rec, state_contract=Slot.of("commit_plan"))
        elif node.op_id == compact.producer:
            node = replace(node, execution=replace(node.execution, lowering=replace(
                node.execution.lowering, native_kind=Slot.of(SymbolName("_compact_conv_state_kernel")),
            )))
            contract = replace(
                rec, state_contract=Slot.of("conv_compact"), history_shape=Slot.of(conv),
                state_write_bytes=Slot.of(float(tensor_bytes(conv, geometry.conv_dtype))),
            )
        elif node.op_id == committed.producer:
            contract = replace(
                rec, state_contract=Slot.of("commit"), dk=Slot.of(dk), dv=Slot.of(dv), recover_ssm=Slot.of(True),
                state_write_bytes=Slot.of(float(tensor_bytes(state_shape, geometry.state_dtype))),
            )
            caller = ctx.scenario.stack_profile.kda_commit_source
            view = TensorGeometry(
                PortName("correction_cache"), Slot.of(DTypeCode.FP32), Slot.of((*record_rows, dv)),
                producer=Slot.of(NodeId(correction.producer)), producer_port=Slot.of(PortName("correction_cache")),
            )
            node = replace(
                node, quant=replace(node.quant, state_dtype=Slot.of(geometry.state_dtype)),
                logical_attrs=replace(node.logical_attrs, source=Slot.of(caller), source_views=(view,)),
            )
        else:
            raise ModelingError(f"unexpected_kda_commit_primitive:{node.op_id}")
        return replace(node, execution=replace(node.execution, recurrent=contract))

    launches = builder.emit_logical_nodes(stage=ctx.stage, requests=ctx.request_ids, layer_idx=-1, configure=configure)
    return (*launches, *(_kda_publish(ctx, builder, layer, NodeId(committed.producer)) for layer in layers))


def emit_kda_commits(
    ctx: ReplicaBuildContext, plan: SpeculativeExecutionPlan, explain: ExplainAccumulator,
) -> tuple[LogicalOpNode, ...]:
    if not plan.recover_ssm or not _kda_verify_active(ctx):
        return ()
    groups: dict[int, dict[KdaStateGeometry, list[int]]] = {}
    for i, layer in enumerate(ctx.model.layer_plans):
        if layer.attention == LayerAttention.KDA:
            stage = stage_for_layer(i, ctx.scenario.parallel.pp_layer_partition)
            groups.setdefault(stage, {}).setdefault(kda_state_geometry(ctx, layer), []).append(i)
    if not groups:
        return ()
    lengths, projected = _kda_commit_lengths(ctx, plan)
    if not any(lengths):
        return ()
    nodes: list[LogicalOpNode] = []
    for stage, by_shape in groups.items():
        for j, (geometry, layers) in enumerate(by_shape.items()):
            suffix = f".group{j}" if len(by_shape) > 1 else ""
            nodes.extend(_kda_commit_group(replace(ctx, stage=stage), geometry, tuple(layers), lengths, suffix))
            op_id = f"op:s{stage}.recover_ssm_commit{suffix}"
            explain.add_node(op_id, "logical_op", "KDA accepted-prefix replay", (
                ("layers", str(tuple(layers))), ("committed_lengths", str(lengths)),
                ("projected_request_ids", str(projected)),
            ))
            explain.link("op:accept", op_id, "commits_accepted_prefix")
    return tuple(nodes)


def kda_record_bytes(heads: int, dk: int, dv: int, dtype: DTypeCode, *, save_raw_key: bool) -> int:
    """Size of the FP32 correction and the two key-width replay operands per token."""
    correction = tensor_bytes((heads, dv), DTypeCode.FP32)
    key = tensor_bytes((heads, dk), dtype)
    if save_raw_key:
        # A5 allocates BF16 decay and normalized-key buffers in addition to raw K.
        return correction + key + tensor_bytes((2, heads, dk), DTypeCode.BF16)
    return correction + 2 * key


def should_emit_verify_rollback(ctx: LayerBuildContext) -> bool:
    """Return True when speculative verify triggers SSM transaction rollback on this layer."""
    spec = ctx.replica_ctx.scenario.speculation
    active = spec.recover_ssm and spec.proposal_tokens > 0
    if ctx.plan.attention == LayerAttention.KDA:
        return active and _kda_verify_active(ctx.replica_ctx)
    return active and ctx.replica_ctx.step.phase == StepKind.VERIFY.value


def should_emit_kv_verify_transaction(ctx: LayerBuildContext) -> bool:
    """Return True when speculative verify wraps KV cache updates in a state transaction."""
    spec = ctx.replica_ctx.scenario.speculation
    return spec.method != SpeculationMode.NONE.value and spec.proposal_tokens > 0 and ctx.replica_ctx.step.phase == StepKind.VERIFY.value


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
    extra_control_deps: tuple[NodeId, ...] = (),
) -> TensorValue:
    """Emit transactional GDN/KDA recurrent scan + commit/rollback + executable ``recover_ssm``."""
    rctx, plan = ctx.replica_ctx, resolve_speculation_plan(ctx.replica_ctx)
    cap_decl = build_capture_declaration(rctx.step, rctx.active_tokens, ctx.layer_idx)
    is_kda = kda_params is not None
    tx_tag = "kda" if is_kda else "ssm"
    tx_id = TransactionId(f"{ctx.prefix}.mtp_verify_{tx_tag}_tx")
    input_deps = (NodeId(x_in.producer),) if x_in.producer else ()
    begin_deps = tuple(dict.fromkeys(input_deps + extra_control_deps, True))
    begin_id = builder.begin_state_transaction(tx_id, ssm_state_id, control_deps=begin_deps, name=f"{tx_tag}_tx_begin")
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
    recover_spec = RecurrentKernelSpec(
        variant=rec_var, lengths=rctx.q_lens, dtype=rctx.act_dtype, state_dtype=state_dtype,
        gdn=EMPTY_SLOT if is_kda else Slot.of(gdn_params),
        kda=Slot.of(kda_params) if kda_params is not None else EMPTY_SLOT,
        recover_ssm=Slot.of(RecoverSsmParams(
            max_num_seqs=max(1, len(rctx.views)), mamba_block_size=0,
            record_bytes_per_token=max(1, bytes_per_seq // max(1, rctx.step.verify_width)),
            record_dtype=rctx.act_dtype, kg_dtype=state_dtype, accepted_lengths=Slot.of(plan.accepted_per_seq),
        )),
    )
    recovered = builder.recurrent(
        rec_out, kind="recover_ssm", recurrent_spec=Slot.of(recover_spec),
        output_ports=(PortName("out"),), family=Slot.of(make_op_family("recover_ssm")),
        extra_outputs=(TensorGeometry(PortName("replay"), Slot.of(DTypeCode.FP32), Slot.of((max(1, len(rctx.views)), *dims))),),
        native_call=Slot.of(NativeCallDeclaration(native_kinds=(recover_native,))),
        control_deps=(close_id,), name="recover_ssm", capture=cap_decl,
    )[0]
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
    kv_stored = builder.cache_store(
        primary_in, kind="cache_store", cache_kind=Slot.of(cache_kind), kv_plane_count=Slot.of(kv_plane_count),
        kv_layout=kv_layout, extra_inputs=extra_inputs, port_geometries=port_geometries,
        state_aliases=tuple(aliases), control_deps=tuple(begins), name=name, capture=capture,
    )
    store_dep = (NodeId(kv_stored.producer),)
    close_ids = tuple(_close_state_tx(builder, tx_id, sid, do_commit=do_commit, accepted_total=plan.accepted_total, control_deps=store_dep, stem=f"{name}_tx_{idx}") for tx_id, sid, idx in tx_pairs)
    tx_action = "commit" if do_commit else "rollback"
    explain.add_node(f"op:{ctx.prefix}.{name}", "logical_op", f"L{ctx.layer_idx} verify KV {tx_action}", (("cache_kind", cache_kind), ("tx_action", tx_action), ("accepted_tokens", str(plan.accepted_total))))
    explain.link("policy:speculation", f"op:{ctx.prefix}.{name}", "requires_kv_transaction")
    return kv_stored, close_ids
