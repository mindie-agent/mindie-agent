# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pure draft LayerPlan inheritance geometry.

[Role]
  One pure owner for draft sparse/SWA/compressed/indexer inheritance so draft
  execution and capacity instantiate the same plans instead of maintaining a
  second geometry.

[Invariants]
  * Explicit per-layer compression/SWA choices win; otherwise the declared
    target reference layer supplies ownership, window, indexer and mHC fields.
  * Shared index-key ownership and per-layer query behaviour are preserved.
  * No model-name, measurement or hardware branch participates.

[Timeouts & Locks]
  Bounded by the draft layer count; no I/O or locks.

[Side-Effect Policy]
  Pure immutable LayerPlan construction.
"""
from __future__ import annotations

from dataclasses import replace

from mindie_agent.sim.catalog.draft_spec import optional_draft_spec
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.model_types import DraftSpec, LayerSequence

FIRST = 0
LAST = -1
ZERO = 0
ONE = 1


def _reference_attention_plan(model: ModelSpec, draft: DraftSpec, index: int) -> Slot[LayerPlan]:
    from .cache_traits import independent_draft
    if independent_draft(draft):
        return EMPTY_SLOT
    if model.auxiliary.present and model.auxiliary.value.standalone_draft:
        return EMPTY_SLOT
    matching = [p for p in model.layer_plans if p.attention == draft.attention_kind]
    if not matching:
        return EMPTY_SLOT
    ref = None
    if index < len(draft.target_layer_ids):
        target_id = int(draft.target_layer_ids[index])
        if ZERO <= target_id < len(model.layer_plans):
            candidate = model.layer_plans[target_id]
            if candidate.attention == draft.attention_kind:
                ref = candidate
    if ref is None:
        owners = [
            p for p in matching
            if (not p.indexer and p.topk_owner_layer_id < ZERO and p.kv_owner_layer_id in (LAST, p.index))
            or (p.owns_index_k and p.owns_topk)
        ]
        ref = owners[LAST] if owners else matching[LAST]
    if not ref.indexer and ZERO <= ref.topk_owner_layer_id < len(model.layer_plans):
        donor = model.layer_plans[ref.topk_owner_layer_id]
        if donor.attention == draft.attention_kind and donor.indexer:
            ref = replace(
                ref, indexer=True, indexer_type=donor.indexer_type,
                owns_index_k=True, owns_topk=True,
                index_query_per_layer=donor.index_query_per_layer,
                index_heads=donor.index_heads, index_dim=donor.index_dim,
                index_topk=donor.index_topk, index_kpool=donor.index_kpool,
                index_kpool_compress=donor.index_kpool_compress,
                index_kpool_always_select_tail=donor.index_kpool_always_select_tail,
                index_input=donor.index_input,
            )
    if not ref.owns_long_kv and ZERO <= ref.kv_owner_layer_id < len(model.layer_plans):
        kv_donor = model.layer_plans[ref.kv_owner_layer_id]
        if kv_donor.attention == draft.attention_kind and (
            kv_donor.owns_long_kv or kv_donor.compress_ratio > ZERO
        ):
            ref = replace(
                ref,
                owns_long_kv=True,
                compress_ratio=ref.compress_ratio if ref.compress_ratio > ZERO else kv_donor.compress_ratio,
                compressor_kind=kv_donor.compressor_kind if ref.compressor_kind == "none" else ref.compressor_kind,
                compressor_width=kv_donor.compressor_width if ref.compressor_kind == "none" else ref.compressor_width,
                compressor_state_rows=(
                    kv_donor.compressor_state_rows
                    if ref.compressor_kind == "none" else ref.compressor_state_rows
                ),
            )
    return Slot.of(ref)


def _draft_layer_plan(
    model: ModelSpec, draft: DraftSpec, index: int, router: Slot[LayerPlan],
) -> LayerPlan:
    ref_slot = _reference_attention_plan(model, draft, index)
    ref = ref_slot.value if ref_slot.present else None
    explicit_ratio = (
        int(draft.draft_compress_ratios[index])
        if index < len(draft.draft_compress_ratios) else None
    )
    if explicit_ratio is not None and explicit_ratio > ZERO and (
        ref is None or ref.compress_ratio != explicit_ratio
    ):
        same_ratio = [
            p for p in model.layer_plans
            if p.attention == draft.attention_kind and p.compress_ratio == explicit_ratio and p.owns_long_kv
        ]
        if same_ratio:
            ref = same_ratio[LAST]
        elif ref is not None:
            ref = replace(ref, cache_kind="window_compressed", compress_ratio=explicit_ratio, owns_long_kv=True)

    opt_out_mhc = str(draft.mhc_final_collapse or "") == "none" and not int(draft.mhc_mult or ZERO)
    mhc = ZERO if opt_out_mhc else int(draft.mhc_mult or (ref.hc_mult if ref and ref.hyper_connections else ZERO))
    mhc_lr = ZERO if opt_out_mhc else int(draft.mhc_lowrank or (ref.hc_lowrank if ref and ref.hyper_connections else ZERO))
    mhc_iters = ZERO if opt_out_mhc else int(draft.mhc_sinkhorn_iters or (ref.hc_sinkhorn_iters if ref and ref.hyper_connections else ZERO))
    hc_collapse = str(
        draft.mhc_final_collapse
        or (ref.hc_final_collapse if ref and ref.hyper_connections else "learned")
    )
    kv_elems = int(
        draft.kv_cache_elements
        or (ref.kv_cache_elements if ref else 0)
        or (2 * int(draft.num_kv_heads) * int(draft.head_dim)
            if draft.attention_kind == "gqa" and int(draft.num_kv_heads) > 0
            else 0)
    )
    independent_draft = draft.kind == "dspark" or bool(draft.independent_context)
    qk_norm = bool(draft.qk_norm) if independent_draft else bool(draft.qk_norm or (ref.qk_norm if ref else False))
    q_gate = (
        bool(draft.q_output_gate) if independent_draft
        else bool(draft.q_output_gate or (ref.q_output_gate if ref else False))
    )
    mla_gate = False if independent_draft else (bool(ref.mla_output_gate) if ref else False)
    # A draft block executes the target's MLA subgraph.  Its fused QKV-A
    # projection and NoPE declaration are properties of that subgraph, not of
    # the draft's own short declaration.
    packed_input = (
        bool(ref.packed_input_projection) if ref
        else bool(draft.attention_kind == "mla" and int(draft.q_lora_rank or ZERO) > ZERO)
    )
    mla_use_nope = False if independent_draft else (bool(ref.mla_use_nope) if ref else False)
    rope_dim = draft.qk_rope_head_dim
    nope_dim = draft.qk_nope_head_dim
    if ref is not None and rope_dim <= ZERO and ref.qk_rope_head_dim > ZERO:
        rope_dim, nope_dim = ref.qk_rope_head_dim, ref.qk_nope_head_dim
    # A body layer may declare selection sharing, and the draft can request it.
    index_share = draft.index_share_for_mtp_iteration or bool(ref and ref.index_share_for_mtp_iteration)
    base = LayerPlan(
        index=index, attention=draft.attention_kind, ffn="moe" if draft.num_experts else "dense",
        moe_intermediate_size=draft.expert_intermediate_size, scope="draft",
        noncausal_attention=draft.noncausal_query_block, mla_variant=draft.mla_variant,
        mla_use_nope=mla_use_nope, packed_input_projection=packed_input,
        index_share_for_mtp_iteration=index_share, kv_cache_elements=kv_elems,
        qk_norm=qk_norm, q_output_gate=q_gate, hyper_connections=bool(mhc),
        hc_mult=mhc, hc_lowrank=mhc_lr, hc_sinkhorn_iters=mhc_iters, hc_final_collapse=hc_collapse,
        num_heads=draft.num_heads, num_kv_heads=draft.num_kv_heads, head_dim=draft.head_dim,
        q_lora_rank=draft.q_lora_rank, kv_lora_rank=draft.kv_lora_rank,
        qk_nope_head_dim=nope_dim, qk_rope_head_dim=rope_dim, v_head_dim=draft.v_head_dim,
        o_lora_rank=draft.o_lora_rank, o_groups=draft.o_groups, num_experts=draft.num_experts,
        top_k=draft.top_k, num_shared_experts=draft.num_shared_experts,
        intermediate_size=draft.intermediate_size,
    )
    if router.present:
        base = _with_target_router(base, draft, router.value)

    swa_only = (
        explicit_ratio == ZERO
        or (
            explicit_ratio is None
            and ref is not None
            and not ref.owns_long_kv
            and ref.compress_ratio == ZERO
            and ref.kv_owner_layer_id < ZERO
            and ref.window > ZERO
        )
    )
    if swa_only:
        window = int(draft.sliding_window or (ref.window if ref else ZERO))
        cache_kind = ref.cache_kind if (ref and ref.cache_kind in {"dense", "window_compressed"}) else "window_compressed"
        return replace(
            base, architecture="swa", mla_output_gate=mla_gate,
            cache_kind=cache_kind, window=window, kv_owner_layer_id=LAST, owns_long_kv=False,
            compress_ratio=ZERO, compressor_kind="none", compressor_width=ONE, compressor_state_rows=ZERO,
            indexer=False, indexer_type="none", owns_index_k=False, index_k_owner_layer_id=LAST,
            owns_topk=False, topk_owner_layer_id=LAST, index_query_per_layer=False,
        )

    if ref is None:
        standalone_win = draft.sliding_window
        standalone_comp = explicit_ratio if explicit_ratio is not None else ZERO
        standalone_arch = (
            "swa" if standalone_win > ZERO and standalone_comp == ZERO else "full"
        )
        standalone_ck = "window_compressed" if standalone_comp > ZERO else "dense"
        return replace(
            base, architecture=standalone_arch,
            cache_kind=standalone_ck, window=standalone_win,
            compress_ratio=standalone_comp,
            kv_owner_layer_id=index, owns_long_kv=True,
        )

    has_indexer = bool((ref.indexer or ref.owns_topk) and ref.index_topk > ZERO)
    share_index_k = bool(has_indexer and index_share and draft.attention_kind == "mla")
    indexer_type = (
        "shared" if share_index_k
        else (ref.indexer_type if ref.indexer_type in {"full", "c4"} else "full")
    ) if has_indexer else "none"
    owns_long = True if ref.cache_kind == "dense" else bool(
        ref.owns_long_kv or ref.compress_ratio > ZERO or ref.kv_owner_layer_id >= ZERO
    )
    window = int(draft.sliding_window or ref.window)
    return replace(
        base, architecture=ref.architecture, mla_output_gate=mla_gate,
        cache_kind=ref.cache_kind, window=window,
        kv_owner_layer_id=index if owns_long else LAST, owns_long_kv=owns_long,
        compress_ratio=ref.compress_ratio, compressor_kind=ref.compressor_kind,
        compressor_width=ref.compressor_width, compressor_state_rows=ref.compressor_state_rows,
        indexer=has_indexer, indexer_type=indexer_type,
        # ``index_share_for_mtp_iteration`` reuses one TopK selection across
        # autoregressive proposal steps.  Every step still updates its own
        # KPool cache row, so the producer stays owned by each draft plan; the
        # selection reuse is a per-step execution decision in ``speculation``.
        owns_index_k=bool(has_indexer),
        index_k_owner_layer_id=(index if has_indexer else LAST),
        owns_topk=has_indexer, topk_owner_layer_id=(index if has_indexer else LAST),
        index_query_per_layer=bool(ref.index_query_per_layer) if has_indexer else False,
        index_heads=ref.index_heads if has_indexer else ZERO,
        index_dim=ref.index_dim if has_indexer else ZERO,
        index_topk=ref.index_topk if has_indexer else ZERO,
        index_kpool=ref.index_kpool if has_indexer else ONE,
        index_kpool_compress=bool(ref.index_kpool_compress) if has_indexer else False,
        index_kpool_always_select_tail=bool(ref.index_kpool_always_select_tail) if has_indexer else False,
        index_input=ref.index_input,
        candidate_filter=bool(ref.candidate_filter) if has_indexer else False,
        candidate_block_size=ref.candidate_block_size if has_indexer else ZERO,
        candidate_topk_blocks=ref.candidate_topk_blocks if has_indexer else ZERO,
        candidate_source_layer_id=LAST,
    )


def _with_target_router(plan: LayerPlan, draft: DraftSpec, donor: LayerPlan) -> LayerPlan:
    """Apply the target MoE router and FFN activation declarations to the draft."""
    return replace(
        plan, router_mode=donor.router_mode, router_dtype=donor.router_dtype,
        router_output_dtype=donor.router_output_dtype, router_norm_topk=donor.router_norm_topk,
        router_groups=donor.router_groups, router_group_topk=donor.router_group_topk,
        router_noaux_tc=donor.router_noaux_tc,
        router_precast_weight_copy=donor.router_precast_weight_copy,
        routed_scaling_factor=donor.routed_scaling_factor,
        ffn_activation=donor.ffn_activation, swiglu_limit=donor.swiglu_limit,
        swiglu_shared_limit=donor.swiglu_shared_limit, swiglu_alpha=donor.swiglu_alpha,
        swiglu_beta=donor.swiglu_beta, router_input_size=draft.hidden_size or donor.router_input_size,
    )


def native_draft_layer_plans(model: ModelSpec, draft: DraftSpec) -> LayerSequence:
    """Resolve declared auxiliary blocks once, at model load."""
    router: Slot[LayerPlan] = EMPTY_SLOT
    if draft.num_experts > ZERO:
        router = next((Slot.of(plan) for plan in model.layer_plans if plan.ffn == "moe"), EMPTY_SLOT)
    return LayerSequence.from_layers(
        _draft_layer_plan(model, draft, index, router) for index in range(draft.layers)
    )


def draft_layer_plans(model: ModelSpec, kind: str = "mtp") -> tuple[LayerPlan, ...]:
    """Declared native auxiliary plans; no implicit donor synthesis."""
    from mindie_agent.sim.schema.common import ModelingError
    draft = optional_draft_spec(model, kind)
    plans = tuple(draft.layer_plans)
    if not plans or len(plans) != int(draft.layers):
        raise ModelingError("draft_explicit_layer_plans_required")
    return plans
