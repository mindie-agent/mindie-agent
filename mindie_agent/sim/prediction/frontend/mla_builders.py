# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Resolve logical paged-MLA caller declarations."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING

import mindie_agent.sim.prediction.frontend.mla_head_builders as mla_head_padding
from mindie_agent.sim.catalog.attention_common import AttentionResult
from mindie_agent.sim.catalog.context_parallel import (
    is_v41_replicated_cache_model,
    layer_dcp_degree,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.context_parallel_ops import (
    emit_dcp_query_gather,
    emit_sfa_index_remap,
)
from mindie_agent.sim.prediction.frontend.mla_attention_batches import _append_mla_attention
from mindie_agent.sim.prediction.frontend.mla_attention_contracts import (
    DEFAULT_INTERLEAVE,
    DEFAULT_QUERY_TILE,
)
from mindie_agent.sim.prediction.frontend.mla_cache_builders import (
    _apply_mla_dcp_prefill_kv_gather,
    _apply_mla_sparse_offload_and_selected,
    _produce_long_cache,
    _resolve_mla_index_inputs,
)
from mindie_agent.sim.prediction.frontend.mla_epilog_builders import (
    _resolve_arch,
    native_fusion_active,
)
from mindie_agent.sim.prediction.frontend.mla_indexer_builders import lower_index_path
from mindie_agent.sim.prediction.frontend.mla_indexer_selection import _without_floating_index_scale
from mindie_agent.sim.prediction.frontend.mla_preprocess_builders import (
    _compressor_native_fusion_active,
    _select_mla_lowerings,
)
from mindie_agent.sim.prediction.frontend.mla_projection_builders import (
    _emit_unabsorbed_kv_b,
    _enforce_pre_rope_latent_order,
    _project_mla_inputs,
    _project_mla_output,
    _unabsorbed_kv_b_input,
)
from mindie_agent.sim.prediction.frontend.mla_request_builders import _append_mla_request
from mindie_agent.sim.prediction.frontend.mla_tensor_declarations import _MlaBuilder
from mindie_agent.sim.prediction.frontend.mla_view_preparation import (
    _is_unabsorbed_dense_prefill_view,
    _prepare_mla_views,
    _resolve_mla_dcp_flags,
    _resolve_mla_geometry,
)
from mindie_agent.sim.prediction.memory_traffic import require_machine_memory_hierarchy
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla_dispatch import FIA_ABI, FLASH_ABI

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping, Sequence
    from typing import NotRequired, TypedDict

    from mindie_agent.sim.ir.total_values import JsonObject, JsonValue
    from mindie_agent.sim.prediction.frontend.mla_preprocess_policy import MlaPrologAbiRegistry
    from mindie_agent.sim.prediction.frontend.software_bindings import Selection
    from mindie_agent.sim.prediction.operators.attention.leaf import AttentionPolicy
    from mindie_agent.sim.schema.case import Case, Software
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
    from mindie_agent.sim.schema.operators import OpSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.physical_mechanisms import MemoryHierarchySpec
    from mindie_agent.sim.schema.workload import RequestView

    _CohortViews = Sequence[Sequence[RequestView]]

    class _MlaDefaultKernels(TypedDict):
        recipes: Collection[str]
        lowerings: dict[str, JsonValue]
        families: NotRequired[Collection[str]]


# Dense paged-MLA source domains. A5 binds FlashMla (aclnnFlashMla) for
# supported head counts; A2/A3 use the FIA page-tile kernel.
MAX_PAGED_MLA_HEADS = 64
FLASH_MLA_SUPPORTED_Q_HEADS = frozenset({8, 12, 64, 96})
PAGED_MLA_A5_PAGE_TILE = 128
ARCH22_PAGED_MLA_PAGE_TILE = 512
# The arch22 split-core tile rounds local heads to these power-of-two ceilings.
ARCH22_PAGED_MLA_HEAD_CEILINGS = frozenset({8, 16})
# Declared absorbed-MLA cache head geometry (latent, rope) of both families.
PAGED_MLA_HEAD_GEOMETRY = (512, 64)
PAGED_MLA_ARCH_FAMILIES = frozenset({"A2", "A3", "A5"})


# Source allocation maxima per owner for the reviewed no-mask/no-LSE kernels.
_PAGED_MLA_L1_BYTES = 516_096
_PAGED_MLA_L0_OPERAND_BYTES = 65_536
_ARCH22_PAGED_MLA_L0C_BYTES = 131_072
_ARCH22_PAGED_MLA_UB_BYTES = 174_080
_ARCH35_PAGED_MLA_L0C_BYTES = 262_144
_ARCH35_PAGED_MLA_UB_BYTES = 241_920
_ARCH22_PAGED_MLA_BUFFERS = {
    "l1": _PAGED_MLA_L1_BYTES,
    "l0a": _PAGED_MLA_L0_OPERAND_BYTES,
    "l0b": _PAGED_MLA_L0_OPERAND_BYTES,
    "l0c": _ARCH22_PAGED_MLA_L0C_BYTES,
    "ub": _ARCH22_PAGED_MLA_UB_BYTES,
}
_ARCH35_PAGED_MLA_BUFFERS = {
    **_ARCH22_PAGED_MLA_BUFFERS,
    "l0c": _ARCH35_PAGED_MLA_L0C_BYTES,
    "ub": _ARCH35_PAGED_MLA_UB_BYTES,
}
_PAIRED_PAGED_MLA_PIPES = (
    ("mte1", 1), ("mte2_aic", 1), ("fixpipe", 1),
    ("vector", 2), ("mte2_aiv", 2), ("mte3", 2),
)
INDEXED_ROPE_DIM = 64
INDEXED_VECTOR_BUFFER_BYTES = 189_952


def dense_mla_default(
    case: Case, phase: str, tokens: int, dense_mla: Iterable[LayerPlan], *,
    kernels: _MlaDefaultKernels, pipes: bool, parallel: ParallelSpec,
) -> dict[str, str]:
    recipes, lowerings = kernels["recipes"], kernels["lowerings"]
    explicit = ("attention" in kernels.get("families", {}) or "mla_attention" in recipes
                or any(k in lowerings for k in ("paged_mla_attention", "mla_decode")))
    arch_family = case.machine.arch_family
    is_a5 = arch_family == "A5"
    valid_heads: Callable[[int], bool] = ((lambda h: 1 <= h <= MAX_PAGED_MLA_HEADS)
                   if is_a5 else (lambda h: h > 0 and (1 << (h - 1).bit_length())
                                  in ARCH22_PAGED_MLA_HEAD_CEILINGS))
    page_tile = PAGED_MLA_A5_PAGE_TILE if is_a5 else ARCH22_PAGED_MLA_PAGE_TILE
    req_buffers = _ARCH35_PAGED_MLA_BUFFERS if is_a5 else _ARCH22_PAGED_MLA_BUFFERS
    paired_pipes = all(
        all(next((size for name, size in reversed(die.buffers) if name == pool), 0) >= needed
            for pool, needed in req_buffers.items())
        and all(die.units(role) == die.compute_units * ratio for role, ratio in _PAIRED_PAGED_MLA_PIPES)
        for die in case.machine.dies
    )
    reason = ("explicit_implementation_preserved" if explicit else
              "partitioned_attention_domain" if phase != "decode" and parallel.pcp != 1 else
              "decode_profile_only" if phase != "decode" else
              "independent_copy_pipes_not_declared" if not (pipes and paired_pipes) else
              "partitioned_attention_domain" if parallel.cp != 1 else
              "paged_mla_source_geometry_outside_reviewed_domain" if (
                  arch_family not in PAGED_MLA_ARCH_FAMILIES
                  or tokens != 1 or case.model.activation_dtype != "bf16"
                  or case.model.quant.value.kv_dtype != "bf16"
                  or case.runtime.kv_block_size < 1 or page_tile % case.runtime.kv_block_size != 0
                  or any(p.window or p.noncausal_attention
                         or (p.kv_lora_rank, p.qk_rope_head_dim) != PAGED_MLA_HEAD_GEOMETRY
                         or not valid_heads(p.num_heads // max(parallel.tp, 1))
                         for p in dense_mla)) else "")
    if not reason:
        domain: JsonObject = {"phases": ["decode"], "max_query_tokens": {"min": 1, "max": 1}, "sequences": {"min": 1}}
        if is_a5:
            binding: JsonObject = {"implementation": "ascend_paged_mla_decode_arch35",
                       "options": {"dispatch": "source_split_core_v2"}}
        else:
            domain["min_context_tokens"] = {"min": ARCH22_PAGED_MLA_PAGE_TILE}
            binding = {"implementation": "ascend_paged_mla_decode_arch22",
                       "options": {"dispatch": "source_split_core_v2"}}
        lowerings["paged_mla_attention"] = {
            "cases": [{"domain": domain, "binding": binding}],
            "otherwise": "analytical",
        }
    a5_flash_eligible = bool(
        is_a5 and parallel.pcp == 1
        and case.model.activation_dtype in {"bf16", "fp16"}
        and case.model.quant.value.kv_dtype in {"bf16", "fp16"}
        and all(
            not p.window and not p.noncausal_attention
            and (p.kv_lora_rank, p.qk_rope_head_dim) == PAGED_MLA_HEAD_GEOMETRY
            and (p.num_heads // max(parallel.tp, 1)) in FLASH_MLA_SUPPORTED_Q_HEADS
            and ((p.num_heads // max(parallel.tp, 1)) * max(parallel.cp, 1)) in FLASH_MLA_SUPPORTED_Q_HEADS
            for p in dense_mla
        )
    )
    return {"family": "paged_mla_decode",
            "selection": "preserved" if reason else "default_installed",
            "reason": reason or "supported_tensor_and_resource_geometry",
            **({"abi": FLASH_ABI, "native_kind": "FlashMla"}
               if (is_a5 and (not reason or a5_flash_eligible))
               else ({"abi": FIA_ABI, "native_kind": "FusedInferAttentionScore"}
                     if not reason else {}))}


























def _memory_hierarchy(
    machine: Hardware | None, *, hierarchy: MemoryHierarchySpec | None = None,
) -> MemoryHierarchySpec:
    """Declared device hierarchy for traffic planning; fails closed when absent."""
    return require_machine_memory_hierarchy(machine, hierarchy=hierarchy)


def _mla_idle_dcp_owner(
    *, prefix: str, plan: LayerPlan, stage: int, deps: str, model: ModelSpec,
    parallel: ParallelSpec, quant: QuantSpec, mode: str, runtime: Software | None,
    policy: AttentionPolicy | None, machine: Hardware | None, cp_interleave_size: int,
    cohort_dec_views: tuple[RequestView, ...], peer_dec_rows: tuple[int, ...],
    local_dp_pos: int, pcp_factor: int, tp_gather: int, dp_width: int,
    physical_rank: int | None = None, explicit_physical_rank: bool = False,
    hierarchy: MemoryHierarchySpec | None = None,
) -> AttentionResult:
    """Idle KV-owner peer in a cross-DP DCP cohort: gather Q, run attention, return partial O/LSE."""
    b = _MlaBuilder(prefix, plan, stage, cohort_dec_views, model, mode)
    hierarchy = _memory_hierarchy(machine, hierarchy=hierarchy)
    b.effective_l2_bytes = hierarchy.effective_l2_bytes
    heads = plan.num_heads // parallel.tp
    width = plan.qk_nope_head_dim + plan.qk_rope_head_dim
    latent = plan.mla_variant != "latent_mqa"
    latent_dim = plan.kv_lora_rank if latent else plan.head_dim
    qk_dim = latent_dim + plan.qk_rope_head_dim if latent else width
    gather_w = (plan.kv_lora_rank + plan.qk_rope_head_dim) if latent else width
    query_tile = policy.query_tile if policy else DEFAULT_QUERY_TILE
    is_sparse = bool(plan.indexer or plan.owns_topk
                     or plan.topk_owner_layer_id >= 0
                     or plan.index_k_owner_layer_id >= 0)
    ops: list[OpSpec] = b.ops
    requests = b.placement["requests"]
    q_dcp, dcp_heads, _ = emit_dcp_query_gather(
        ops, prefix=prefix, stage=stage, layer=plan.index,
        requests=requests, mode=mode, deps=(deps,),
        rows=0, local_heads=heads, head_width=gather_w,
        act_dtype=model.activation_dtype, tp_gather=tp_gather,
        dp_width=dp_width, pack_inputs=False, q_replicate=False,
        peer_rows=peer_dec_rows, local_dp_pos=local_dp_pos,
        pcp_factor=pcp_factor,
    )
    outputs: list[str] = []
    request_op = partial(
        _append_mla_request, b=b, runtime=runtime, parallel=parallel, quant=quant,
        local_heads=heads, dcp_heads=dcp_heads, dp_width=dp_width,
        qk_dim=qk_dim, latent_dim=latent_dim, latent=latent,
        query_tile=query_tile, hierarchy=hierarchy, topk=None,
        q_local=q_dcp, rotary_local=q_dcp, q_dcp=q_dcp, rotary_dcp=q_dcp,
        store=None, long_store=None, metadata_ready=None,
        machine=machine, head_contract=None, offload_info=None)
    _append_mla_attention(
        b, outputs, (), runtime, None, parallel, False, model, plan, quant,
        query_tile, cp_interleave_size, None, heads, dcp_heads, latent_dim, qk_dim,
        False, request_op, None, False, False,
        is_sparse, pcp_factor, tp_gather, dp_width, policy, heads, 0,
        hierarchy, stage, mode, q_dcp, None,
        cohort_decode_views=cohort_dec_views,
        peer_decode_rows=peer_dec_rows,
        local_dp_pos=local_dp_pos,
        idle_dcp_owner=True,
        physical_rank=physical_rank,
        explicit_dp_cohort=True,
        explicit_physical_rank=explicit_physical_rank)
    result_ops: list[OpSpec] = b.ops
    return AttentionResult(ops=result_ops, last=outputs[-1])


def _finalize_mla_index_and_head_inputs(
    b: _MlaBuilder, *, prefix: str, stage: int, mode: str, plan: LayerPlan, q: int,
    valid: int, cp: int, decode_dcp: bool, sharded_indexer: bool, cp_interleave_size: int,
    compressed_latent: str | None, topk: str | None, logical_heads: int, padded_heads: int,
    q_local: str, rotary_local: str, q_dcp: str, rotary_dcp: str,
    head_contract: mla_head_padding.HeadPadding | None,
) -> tuple[str | None, str, str, str, str]:
    _enforce_pre_rope_latent_order(b, compressed_latent)
    attn_topk = topk
    if decode_dcp and topk and not sharded_indexer and plan.index_topk > 0:
        ops: list[OpSpec] = b.ops
        requests = b.placement["requests"]
        attn_topk = emit_sfa_index_remap(
            ops, prefix=prefix, stage=stage, layer=plan.index,
            requests=requests, mode=mode, topk_dep=topk,
            rows=max(1, valid), topk=plan.index_topk,
            layer_dcp=cp, interleave=cp_interleave_size)
    if head_contract is not None and logical_heads != padded_heads:
        padded_inputs = mla_head_padding.query_inputs(
            b, declaration=head_contract,
            tokens=q, query=q_local,
            rotary=rotary_local, plan=plan)
        q_local, rotary_local = padded_inputs
        if not decode_dcp:
            q_dcp, rotary_dcp = q_local, rotary_local
    return attn_topk, q_local, rotary_local, q_dcp, rotary_dcp


def mla(
    *, prefix: str, plan: LayerPlan, views: tuple[RequestView, ...], stage: int, deps: str,
    model: ModelSpec, parallel: ParallelSpec, quant: QuantSpec, mode: str, padded_tokens: int,
    cache_ids: Mapping[int, str], topk_ids: Mapping[int, str],
    index_cache_ids: Mapping[int, str], candidate_ids: Mapping[int, str],
    stage_of: Callable[[int], int], cp_interleave_size: int = DEFAULT_INTERLEAVE,
    runtime: Software | None = None, policy: AttentionPolicy | None = None,
    machine: Hardware | None = None, hierarchy: MemoryHierarchySpec | None = None,
    reuse_index_selection: bool = False, shared_topk: Mapping[int, str] | None = None,
    dcp_cohort_views_by_member: _CohortViews | None = None, dcp_local_pos: int = 0,
    physical_rank: int | None = None, explicit_physical_rank: bool = False,
    abi_registry: MlaPrologAbiRegistry | None = None,
    shipping_available: Callable[[str, str], bool] | None = None,
) -> AttentionResult:
    """[Cohesive-Pipeline] Lower one MLA layer across prolog, KV/indexer cache, attention, and output projection."""
    prepared_views: tuple[
        tuple[RequestView, ...], int, int, int, tuple[RequestView, ...], tuple[int, ...], int,
    ] = _prepare_mla_views(
        plan, model, runtime, mode, parallel, views,
        dcp_cohort_views_by_member, dcp_local_pos)
    views, pcp_factor, tp_gather, dp_width, cohort_dec_views, peer_dec_rows, local_dp_pos = prepared_views
    if (padded_tokens == 0 and not views and layer_dcp_degree(plan, parallel) > 1
            and dp_width > 1 and cohort_dec_views):
        return _mla_idle_dcp_owner(
            prefix=prefix, plan=plan, stage=stage, deps=deps, model=model,
            parallel=parallel, quant=quant, mode=mode, runtime=runtime,
            policy=policy, machine=machine, cp_interleave_size=cp_interleave_size,
            cohort_dec_views=cohort_dec_views, peer_dec_rows=peer_dec_rows,
            local_dp_pos=local_dp_pos, pcp_factor=pcp_factor,
            tp_gather=tp_gather, dp_width=dp_width,
            physical_rank=physical_rank,
            explicit_physical_rank=explicit_physical_rank, hierarchy=hierarchy)
    quant = _without_floating_index_scale(quant)
    if model.quant.present:
        model_quant = _without_floating_index_scale(model.quant.value)
        if model_quant is not model.quant.value:
            model = replace(model, quant=Slot.of(model_quant))
    b = _MlaBuilder(prefix, plan, stage, views, model, mode)
    hierarchy = _memory_hierarchy(machine, hierarchy=hierarchy)
    b.effective_l2_bytes = hierarchy.effective_l2_bytes
    dcp_flags: tuple[int, bool, bool, bool, bool, int, bool, bool, bool, int, int] = _resolve_mla_dcp_flags(
        plan=plan, model=model, parallel=parallel, views=views, runtime=runtime,
        cp_interleave_size=cp_interleave_size, pcp_factor=pcp_factor,
        dp_width=dp_width, cohort_dec_views=cohort_dec_views,
        dcp_cohort_views_by_member=dcp_cohort_views_by_member)
    (layer_dcp, is_sparse, sharded_indexer, has_prefill,
     sfa_replicated_prefill_path, cp, decode_dcp, paired_sfa_mode,
     q_replicate, own_block, index_rope) = dcp_flags
    eff_dcp_only = max(1, tp_gather * dp_width)
    lowerings: tuple[Selection | None, Selection | None, Selection | None, Selection | None, Selection | None] = _select_mla_lowerings(
        runtime, plan, parallel, model, quant, views, padded_tokens, machine,
        eff_dcp=eff_dcp_only, is_sparse=is_sparse,
        cp_interleave_size=cp_interleave_size, sharded_indexer=sharded_indexer,
        abi_registry=abi_registry)
    prolog, partial_rotary, paged, selected, mixed_quant = lowerings
    q, h = padded_tokens, model.hidden_size
    geometry = _resolve_mla_geometry(
        plan=plan, model=model, parallel=parallel, views=views, runtime=runtime,
        policy=policy, machine=machine, is_sparse=is_sparse, layer_dcp=layer_dcp,
        pcp_factor=pcp_factor, tp_gather=tp_gather, dp_width=dp_width,
        local_dp_pos=local_dp_pos, physical_rank=physical_rank,
        dcp_cohort_views_by_member=dcp_cohort_views_by_member,
        explicit_physical_rank=explicit_physical_rank,
        selected=selected, prolog=prolog)
    (heads, logical_heads, head_contract, dsa_prefill, width, latent,
     query_tile, kv_width, has_unabsorbed_prefill, all_unabsorbed_prefill,
     store_dcp_ranks, latent_dim, qk_dim) = geometry
    do_rope = bool(plan.mla_do_rope)
    native_fusion = _compressor_native_fusion_active(
        runtime, machine, shipping_available=shipping_available)
    native_cache_epilogs = native_fusion_active(runtime, machine)
    is_v41 = is_v41_replicated_cache_model(model)
    (q_local, q_unabsorbed, rotary_local, q_dcp, rotary_dcp, q_norm, valid, pcp_prefill,
     store, dcp_heads, cache_hidden, cache_views, cache_q, v4_hidden_gathered,
     kpool_gathered, kv_norm_id, kv_b_heads) = _project_mla_inputs(
        b, q, h, heads, width, kv_width, deps, prolog, do_rope, partial_rotary, views,
        parallel, own_block, native_cache_epilogs, latent, quant,
        decode_dcp=decode_dcp, pcp_factor=pcp_factor, tp_gather=tp_gather,
        dp_width=dp_width, q_replicate=q_replicate, is_sparse=is_sparse,
        peer_rows=(peer_dec_rows if (dp_width > 1 and decode_dcp) else None),
        local_dp_pos=local_dp_pos, runtime=runtime, is_v41=is_v41, machine=machine,
        layer_dcp=layer_dcp, store_rank_candidates=store_dcp_ranks,
        has_unabsorbed_prefill=has_unabsorbed_prefill,
        all_unabsorbed_prefill=all_unabsorbed_prefill)
    long_cache: tuple[str | None, str | None] = _produce_long_cache(
        b, store, stage_of, cache_views, cache_hidden,
        sum((v.q_len for v in cache_views), 0), cache_q,
        native_fusion, parallel, own_block,
        native_cache_epilogs, pcp_prefill and not v4_hidden_gathered, cache_ids, cp,
        runtime=runtime, is_v41=is_v41, layer_dcp=layer_dcp,
        store_rank_candidates=store_dcp_ranks, arch=_resolve_arch(runtime, machine),
        shipping_available=shipping_available)
    long_store, compressed_latent = long_cache
    gathered_cache: tuple[str | None, str | None] = _apply_mla_dcp_prefill_kv_gather(
        b, prefix=prefix, stage=stage, plan=plan, model=model, views=views, mode=mode,
        store=store, long_store=long_store,
        sfa_replicated_prefill_path=sfa_replicated_prefill_path,
        is_sparse=is_sparse, layer_dcp=layer_dcp, has_prefill=has_prefill,
        cp_interleave_size=cp_interleave_size,
        dcp_cohort_views_by_member=dcp_cohort_views_by_member)
    store, long_store = gathered_cache
    unabs_views = (
        tuple(v for v in views if _is_unabsorbed_dense_prefill_view(v) and int(v.q_len) > 0)
        if has_unabsorbed_prefill else ()
    )
    unabs_kv_b_rows = sum(int(v.kv_len) for v in unabs_views)
    kv_b_dep = None
    if unabs_kv_b_rows:
        kv_b_input = _unabsorbed_kv_b_input(
            b, kv_norm_id, store, rows=unabs_kv_b_rows, norm_rows=cache_q,
            cache_read=pcp_prefill or any(view.context > 0 for view in unabs_views),
        )
        kv_b_dep = _emit_unabsorbed_kv_b(
            b, kv_deps=(kv_b_input,), rows=unabs_kv_b_rows,
            heads=kv_b_heads, plan=plan, model=model,
        )
    index_inputs: tuple[Selection | None, bool, str | None, tuple[RequestView, ...] | None, int | None] = _resolve_mla_index_inputs(
        runtime=runtime, plan=plan, is_v41=is_v41, pcp_prefill=pcp_prefill,
        kpool_gathered=kpool_gathered, v4_hidden_gathered=v4_hidden_gathered,
        cache_hidden=cache_hidden, cache_views=cache_views, cache_q=cache_q,
        views=views, parallel=parallel, q=q)
    pool_binding, v41_comp_gathered, idx_hidden, idx_views, idx_q = index_inputs
    index_outputs: tuple[str | None, str | None, str | None, str | None] = lower_index_path(
        b, plan=plan, model=model, quant=quant, parallel=parallel, views=views,
        deps=deps, runtime=runtime, padded_tokens=q, valid=valid, cp=cp,
        own_block=own_block, long_store=long_store,
        compressed_latent=compressed_latent, cache_ids=cache_ids,
        index_cache_ids=index_cache_ids, candidate_ids=candidate_ids,
        topk_ids=topk_ids, q_norm=q_norm, stage=stage, stage_of=stage_of,
        index_rope=index_rope, pool_binding=pool_binding,
        pcp_prefill=pcp_prefill, dsa_prefill=dsa_prefill, hierarchy=hierarchy,
        reuse_selection=reuse_index_selection, shared_topk=shared_topk,
        fused_compressor=native_fusion,
        cache_hidden_dep=idx_hidden,
        cache_views=idx_views,
        cache_padded_tokens=idx_q,
        skip_pcp_index_gather=(v4_hidden_gathered or kpool_gathered is not None
                               or v41_comp_gathered),
        machine=machine, store_rank_candidates=store_dcp_ranks,
        physical_rank=physical_rank, shipping_available=shipping_available)
    index_store, topk, candidate, pool_weights = index_outputs
    attn_topk, q_local, rotary_local, q_dcp, rotary_dcp = _finalize_mla_index_and_head_inputs(
        b, prefix=prefix, stage=stage, mode=mode, plan=plan, q=q, valid=valid,
        cp=cp, decode_dcp=decode_dcp, sharded_indexer=sharded_indexer,
        cp_interleave_size=cp_interleave_size, compressed_latent=compressed_latent,
        topk=topk, logical_heads=logical_heads, padded_heads=heads if head_contract else logical_heads,
        q_local=q_local,
        rotary_local=rotary_local, q_dcp=q_dcp, rotary_dcp=rotary_dcp, head_contract=head_contract)
    selected_outputs: tuple[
        str | None, str | None, str | None, JsonObject | None, str | None, list[str],
    ] = (
        _apply_mla_sparse_offload_and_selected(
            b, prefix=prefix, stage=stage, mode=mode, plan=plan, model=model,
            runtime=runtime, parallel=parallel, quant=quant, views=views,
            deps=deps, store=store, long_store=long_store, attn_topk=attn_topk,
            q=q, stage_of=stage_of, heads=heads, dcp_heads=dcp_heads,
            logical_heads=logical_heads, latent_dim=latent_dim,
            decode_dcp=decode_dcp, paired_sfa_mode=paired_sfa_mode,
            pcp_factor=pcp_factor, tp_gather=tp_gather, dp_width=dp_width,
            cohort_dec_views=cohort_dec_views, peer_dec_rows=peer_dec_rows,
            local_dp_pos=local_dp_pos, q_local=q_local, rotary_local=rotary_local,
            q_dcp=q_dcp, rotary_dcp=rotary_dcp, head_contract=head_contract,
            selected=selected, paged=paged, mixed_quant=mixed_quant, machine=machine,
            physical_rank=physical_rank)
    )
    store, long_store, attn_topk, offload_info, metadata_ready, outputs = selected_outputs
    eff_paired_sfa_mode = False if (offload_info and offload_info.get("fused_sfa_recipe")) else paired_sfa_mode
    request_op = partial(
        _append_mla_request, b=b, runtime=runtime, parallel=parallel, quant=quant,
        local_heads=heads, dcp_heads=dcp_heads, dp_width=dp_width,
        qk_dim=qk_dim, latent_dim=latent_dim, unabsorbed_qk_dim=width,
        unabsorbed_v_dim=plan.v_head_dim, latent=latent, query_tile=query_tile,
        hierarchy=hierarchy, topk=attn_topk, q_local=q_local, q_unabsorbed=q_unabsorbed,
        rotary_local=rotary_local, q_dcp=q_dcp, rotary_dcp=rotary_dcp,
        store=store, long_store=long_store, metadata_ready=metadata_ready,
        machine=machine, head_contract=head_contract, offload_info=offload_info,
        kv_b_dep=kv_b_dep, interleave=cp_interleave_size)
    unabsorbed_outputs = _append_mla_attention(
        b, outputs, views, runtime, selected, parallel, dsa_prefill, model, plan, quant,
        query_tile, cp_interleave_size, attn_topk, heads, dcp_heads, latent_dim, qk_dim,
        reuse_index_selection, request_op, mixed_quant, pcp_prefill, eff_paired_sfa_mode,
        is_sparse, pcp_factor, tp_gather, dp_width, policy, logical_heads, q,
        hierarchy, stage, mode, q_local, store,
        cohort_decode_views=(cohort_dec_views if dp_width > 1 else None),
        peer_decode_rows=(peer_dec_rows if dp_width > 1 else None),
        local_dp_pos=local_dp_pos, sharded_indexer=sharded_indexer,
        physical_rank=physical_rank,
        explicit_dp_cohort=(dcp_cohort_views_by_member is not None),
        explicit_physical_rank=bool(explicit_physical_rank),
        sfa_replicated_prefill_path=sfa_replicated_prefill_path,
        has_unabsorbed_prefill=has_unabsorbed_prefill,
        unabsorbed_qk_dim=width, unabsorbed_v_dim=plan.v_head_dim)
    last = _project_mla_output(
        b, logical_heads, latent, outputs, q, plan, head_contract, deps, h, partial_rotary,
        parallel, model, dsa_prefill, views=views, runtime=runtime,
        has_unabsorbed_prefill=has_unabsorbed_prefill,
        unabsorbed_outputs=tuple(unabsorbed_outputs))
    cache_store = long_store or store
    ops: list[OpSpec] = b.ops
    return AttentionResult(
        ops=ops, last=last,
        cache_store_id=Slot.of(cache_store) if cache_store is not None else EMPTY_SLOT,
        index_store_id=Slot.of(index_store) if index_store is not None else EMPTY_SLOT,
        topk_id=Slot.of(topk) if topk is not None else EMPTY_SLOT,
        candidate_id=Slot.of(candidate) if candidate is not None else EMPTY_SLOT,
    )
