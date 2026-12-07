# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Resolve MLA view, context-parallel, and head geometry."""
from __future__ import annotations

from typing import TYPE_CHECKING

import mindie_agent.sim.prediction.frontend.mla_head_builders as mla_head_padding
from mindie_agent.sim.catalog.context_parallel import (
    dcp_indexer_sharded,
    dcp_q_replicate_enabled,
    layer_dcp_degree,
    layer_dcp_factors,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.context_parallel_geometry import (
    active_layer_dcp,
    resolve_cp_rank_candidates,
    resolve_dcp_cohort_decode,
)
from mindie_agent.sim.prediction.frontend.mla_attention_contracts import (
    DEFAULT_INTERLEAVE,
    DEFAULT_QUERY_TILE,
)
from mindie_agent.sim.prediction.frontend.software_bindings import select
from mindie_agent.sim.schema.json_codec import declared_field

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindie_agent.sim.prediction.frontend.software_bindings import Selection
    from mindie_agent.sim.prediction.operators.attention.leaf import AttentionPolicy
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import RequestView




def _is_unabsorbed_dense_prefill_view(view: RequestView) -> bool:
    return view.phase == "prefill"


def _unabsorbed_mla_eligible(
    plan: LayerPlan, *, is_sparse: bool, dsa_prefill: bool = False,
    selected: Selection | None = None, head_contract: mla_head_padding.HeadPadding | None = None,
    prolog: Selection | None = None,
) -> bool:
    return bool(
        prolog is None
        and plan.mla_variant != "latent_mqa"
        and plan.cache_kind == "dense"
        and not is_sparse
        and not plan.index_topk
        and not dsa_prefill
        and selected is None
        and head_contract is None
    )


def _is_unabsorbed_mla_prefill(
    plan: LayerPlan, views: Sequence[RequestView], *, is_sparse: bool, dsa_prefill: bool = False,
    selected: Selection | None = None, head_contract: mla_head_padding.HeadPadding | None = None,
    prolog: Selection | None = None,
) -> bool:
    """True when every local view is a dense non-sparse latent_mla prefill."""
    return bool(
        _unabsorbed_mla_eligible(
            plan, is_sparse=is_sparse, dsa_prefill=dsa_prefill,
            selected=selected, head_contract=head_contract, prolog=prolog,
        )
        and bool(views)
        and all(_is_unabsorbed_dense_prefill_view(view) for view in views)
    )


def _has_unabsorbed_mla_prefill(
    plan: LayerPlan, views: Sequence[RequestView], *, is_sparse: bool, dsa_prefill: bool = False,
    selected: Selection | None = None, head_contract: mla_head_padding.HeadPadding | None = None,
    prolog: Selection | None = None,
) -> bool:
    """True when at least one local view runs unabsorbed dense MLA prefill."""
    return bool(
        _unabsorbed_mla_eligible(
            plan, is_sparse=is_sparse, dsa_prefill=dsa_prefill,
            selected=selected, head_contract=head_contract, prolog=prolog,
        )
        and any(_is_unabsorbed_dense_prefill_view(view) and int(view.q_len) > 0 for view in views)
    )


def _resolve_mla_dcp_flags(
    *, plan: LayerPlan, model: ModelSpec, parallel: ParallelSpec, views: Sequence[RequestView],
    runtime: Software | None, cp_interleave_size: int, pcp_factor: int, dp_width: int,
    cohort_dec_views: Sequence[RequestView],
    dcp_cohort_views_by_member: Sequence[Sequence[RequestView]] | None = None,
) -> tuple[int, bool, bool, bool, bool, int, bool, bool, bool, int, int]:
    from mindie_agent.sim.catalog.paired_sfa import execution
    layer_dcp = layer_dcp_degree(plan, parallel)
    is_sparse = bool(plan.indexer or plan.owns_topk
                     or plan.topk_owner_layer_id >= 0
                     or plan.index_k_owner_layer_id >= 0)
    sharded_indexer = dcp_indexer_sharded(model, Slot.of(runtime) if runtime is not None else EMPTY_SLOT) and layer_dcp > 1
    entries = runtime.metadata if runtime is not None else ()
    has_local_prefill = any(view.phase == "prefill" for view in views)
    # Inspect the UNFILTERED cohort views (resolve_dcp_cohort_decode strips prefill views).
    has_cohort_prefill = any(
        view.phase == "prefill"
        for member_views in (dcp_cohort_views_by_member or ())
        for view in (member_views or ())
    ) or any(view.phase == "prefill" for view in (cohort_dec_views or ()))
    # Upstream sfa_cp.py:629: cohort-wide prefill presence forces decode-only peers
    # onto the same replicated-indexer KV-gather collective path.
    has_prefill = bool(
        has_local_prefill
        or has_cohort_prefill
        or declared_field(entries, "pcp_has_global_prefill").value_or(False)
        or declared_field(entries, "dcp_has_global_prefill").value_or(False)
    )
    sfa_replicated_prefill_path = bool(
        layer_dcp > 1 and is_sparse and not sharded_indexer and has_prefill
    )
    cp = (1 if sfa_replicated_prefill_path else
          max((active_layer_dcp(plan, parallel, view.phase, sharded_indexer=sharded_indexer)
               for view in views), default=1))
    if not sfa_replicated_prefill_path and dp_width > 1 and cohort_dec_views:
        cp = max(cp, layer_dcp)
    decode_dcp = (not sfa_replicated_prefill_path and cp > 1
                  and (any(view.phase != "prefill" for view in views)
                       or sharded_indexer
                       or (dp_width > 1 and bool(cohort_dec_views))))
    execution_flags = execution(model)
    paired = declared_field(model.metadata, "cache_allocator").value_or("") == "paired_sfa"
    paired_sfa_mode = paired and not any(view.phase != "decode" for view in views)
    q_replicate = dcp_q_replicate_enabled(
        Slot.of(runtime) if runtime is not None else EMPTY_SLOT, pcp_factor=pcp_factor, dp_width=dp_width, sparse=is_sparse)
    own_block = (int((runtime.kv_block_size if runtime is not None else DEFAULT_INTERLEAVE) or DEFAULT_INTERLEAVE)
                 if paired else int(cp_interleave_size))
    index_rope = 0
    if plan.mla_do_rope:
        rope_dim = execution_flags.get("index_rope_dim", plan.qk_rope_head_dim)
        if not isinstance(rope_dim, (int, float, str)):
            raise TypeError(
                "int() argument must be a string, a bytes-like object or a real number, "
                f"not '{type(rope_dim).__name__}'"
            )
        index_rope = int(rope_dim)
    return (layer_dcp, is_sparse, sharded_indexer, has_prefill,
            sfa_replicated_prefill_path, cp, decode_dcp, paired_sfa_mode,
            q_replicate, own_block, index_rope)


def _prepare_mla_views(
    plan: LayerPlan, model: ModelSpec, runtime: Software | None, mode: str, parallel: ParallelSpec,
    views: Sequence[RequestView], dcp_cohort_views_by_member: Sequence[Sequence[RequestView]] | None,
    dcp_local_pos: int,
) -> tuple[tuple[RequestView, ...], int, int, int, tuple[RequestView, ...], tuple[int, ...], int]:
    from mindie_agent.sim.prediction.frontend.draft_attention_geometry import (
        _cap_draft_views,
        _draft_kv_cap,
    )
    draft_cap = _draft_kv_cap(plan, model, runtime, mode)
    if draft_cap > 0:
        views = _cap_draft_views(tuple(views), draft_cap)
    pcp_factor, tp_gather, raw_dp_width = layer_dcp_factors(plan, parallel)
    dp_width = raw_dp_width if int((parallel.dp if parallel is not None else 1) or 1) >= raw_dp_width else 1
    cohort_dec_views, peer_dec_rows, local_dp_pos = resolve_dcp_cohort_decode(
        views, dp_width=dp_width,
        cohort_views_by_member=dcp_cohort_views_by_member,
        local_dp_pos=dcp_local_pos)
    if draft_cap > 0 and cohort_dec_views:
        cohort_dec_views = _cap_draft_views(cohort_dec_views, draft_cap)
    return tuple(views), pcp_factor, tp_gather, dp_width, cohort_dec_views, peer_dec_rows, local_dp_pos


def _resolve_mla_geometry(
    *, plan: LayerPlan, model: ModelSpec, parallel: ParallelSpec, views: Sequence[RequestView],
    runtime: Software | None, policy: AttentionPolicy | None, machine: Hardware | None,
    is_sparse: bool, layer_dcp: int, pcp_factor: int, tp_gather: int, dp_width: int, local_dp_pos: int,
    physical_rank: int | None, dcp_cohort_views_by_member: Sequence[Sequence[RequestView]] | None,
    explicit_physical_rank: bool, selected: Selection | None, prolog: Selection | None,
) -> tuple[
    int, int, mla_head_padding.HeadPadding | None, bool, int, bool, int, int, bool, bool,
    tuple[int, ...], int, int,
]:
    heads = plan.num_heads // parallel.tp
    head_contract = (mla_head_padding.contract(model, plan, views)
                     if runtime and select(runtime.kernels.get("lowerings", {}), "mla_head_padding")
                     else None)
    logical_heads = heads
    heads = head_contract.physical_heads if head_contract else heads
    dsa_prefill = (parallel.cp_plan == "dsa_cp" and parallel.tp > 1
                   and any(view.phase == "prefill" for view in views))
    width = plan.qk_nope_head_dim + plan.qk_rope_head_dim
    latent = plan.mla_variant != "latent_mqa"
    query_tile = policy.query_tile if policy else DEFAULT_QUERY_TILE
    kv_width = plan.kv_lora_rank + (plan.qk_rope_head_dim if latent else 0)
    has_unabsorbed_prefill = _has_unabsorbed_mla_prefill(
        plan, views, is_sparse=is_sparse, dsa_prefill=dsa_prefill,
        selected=selected, head_contract=head_contract, prolog=prolog,
    )
    all_unabsorbed_prefill = _is_unabsorbed_mla_prefill(
        plan, views, is_sparse=is_sparse, dsa_prefill=dsa_prefill,
        selected=selected, head_contract=head_contract, prolog=prolog,
    )
    store_dcp_ranks = (
        resolve_cp_rank_candidates(
            parallel, eff_cp=layer_dcp, pcp_factor=pcp_factor, tp_gather=tp_gather,
            dp_width=dp_width, local_dp_pos=local_dp_pos, physical_rank=physical_rank,
            explicit_dp_cohort=(dcp_cohort_views_by_member is not None),
            explicit_physical_rank=bool(explicit_physical_rank),
        )
        if layer_dcp > 1 else (0,)
    )
    latent_dim = plan.kv_lora_rank if latent else plan.head_dim
    qk_dim = (latent_dim + plan.qk_rope_head_dim) if latent else width
    return (
        heads, logical_heads, head_contract, dsa_prefill, width, latent,
        query_tile, kv_width, has_unabsorbed_prefill, all_unabsorbed_prefill,
        store_dcp_ranks, latent_dim, qk_dim,
    )
