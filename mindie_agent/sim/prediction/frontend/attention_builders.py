# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Resolve logical attention caller policies and assemble native SSA attention graphs."""
from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Protocol, TypedDict, Unpack

from mindie_agent.sim.catalog.attention_common import min_positive
from mindie_agent.sim.catalog.cache import local_kv_heads
from mindie_agent.sim.catalog.cache_format import CacheFormat
from mindie_agent.sim.catalog.context_parallel import layer_dcp_degree, layer_dcp_factors
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.context_parallel_geometry import resolve_dcp_cohort_decode
from mindie_agent.sim.prediction.frontend.draft_attention_geometry import (
    _cap_draft_views,
    _draft_kv_cap,
)
from mindie_agent.sim.prediction.frontend.gqa_attention_batches import _append_gqa_attention_logical
from mindie_agent.sim.prediction.frontend.gqa_cache_builders import (
    _emit_idle_dcp_cache_store_logical,
    _publish_gqa_cache_logical,
)
from mindie_agent.sim.prediction.frontend.gqa_indexer_builders import lower_gqa_indexer_logical
from mindie_agent.sim.prediction.frontend.gqa_projections import (
    _gqa_output_logical,
    _gqa_projections_logical,
    _lower_gqa_dcp_query_logical,
)
from mindie_agent.sim.prediction.frontend.gqa_request_geometry import (
    DEFAULT_CP_INTERLEAVE,
    _gqa_request_node_logical,
    _selected_supports_sparse_selection,
)
from mindie_agent.sim.prediction.frontend.gqa_sparse_attention import (
    _emit_gbsa_metadata_if_needed_logical,
)
from mindie_agent.sim.prediction.frontend.gqa_tensor_declarations import (
    _gqa_formats,
    _memory_hierarchy,
)
from mindie_agent.sim.prediction.frontend.indexer_call_geometry import is_qsa_pooled_indexer
from mindie_agent.sim.prediction.frontend.mla_builders import mla_logical
from mindie_agent.sim.prediction.frontend.mla_head_builders import (
    LogicalAttentionResult as LogicalAttentionResult,
)
from mindie_agent.sim.prediction.frontend.partial_attention_builders import (
    _barrier_node_logical,
    projection_only_logical,
    unmodeled_logical,
)
from mindie_agent.sim.prediction.frontend.recurrent_linear_builders import linear_logical
from mindie_agent.sim.prediction.fusion_regions import lookup_or
from mindie_agent.sim.prediction.implementation_selection import is_caller_pinned_binding
from mindie_agent.sim.prediction.operators.attention.leaf import AttentionPolicy
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.workload import PrefixIdentity

from .fia_host_policy import supports_gbsa_metadata_reuse as supports_gbsa_metadata_reuse

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from mindie_agent.sim.prediction.frontend.body import (
        _AttentionOptions,
        _CacheIds,
        _LayerIds,
    )
    from mindie_agent.sim.prediction.frontend.mla_preprocess_policy import MlaPrologAbiRegistry
    from mindie_agent.sim.prediction.frontend.software_bindings import Selection
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.json_wire import JsonValue
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.physical_mechanisms import MemoryHierarchySpec
    from mindie_agent.sim.schema.tensors import TensorLayout
    from mindie_agent.sim.schema.workload import RequestView

    _Views = Sequence[RequestView]
    _GbsaCache = dict[tuple[int, int, int, int, int, int, int, str], str]
    _PreparedInputs = tuple[
        bool, int, _Views, QuantSpec, Selection | None, CacheFormat, CacheFormat, bool
    ]
    _Projection = tuple[
        LogicalOpNode, LogicalOpNode, str | None, dict[str, TensorLayout],
        list[LogicalOpNode], LogicalOpNode | None,
    ]
    _IdleProjection = tuple[None, None, None, None, None, None]
    _Indexer = tuple[int, int, int, str | None, str | None, str | None]
    _DcpState = tuple[int, int, int, int, tuple[RequestView, ...], tuple[int, ...], int, bool]

    class _ValidateGqa(Protocol):
        def __call__(
            self, *, views: _Views, plan: LayerPlan, parallel: ParallelSpec,
            policy: AttentionPolicy, quant: QuantSpec | None, model: ModelSpec, **options: JsonValue,
        ) -> None: ...

    class _LowerDcpQueryLogical(Protocol):
        def __call__(
            self, nodes: list[LogicalOpNode], /, *, query_producer: str, views: _Views, parallel: ParallelSpec,
            prefix: str, stage: int, plan: LayerPlan, requests: tuple[str, ...], mode: str,
            model: ModelSpec, heads: int, width: int, padded_tokens: int, layer_dcp: int,
            cacheless: bool, pcp_factor: int, tp_gather: int, dp_width: int,
            cohort_dec_views: tuple[RequestView, ...], peer_dec_rows: tuple[int, ...],
            local_dp_pos: int, idle_dcp_owner: bool,
        ) -> tuple[str, int]: ...


    class _LogicalAttentionBuilder(Protocol):
        def __call__(
            self, *, prefix: str, plan: LayerPlan, views: _Views, stage: int, deps: str,
            model: ModelSpec, parallel: ParallelSpec, quant: QuantSpec | None, mode: str,
            padded_tokens: int, cache_ids: _CacheIds, topk_ids: _LayerIds,
            index_cache_ids: _LayerIds, candidate_ids: _LayerIds, stage_of: Callable[[int], int],
            cp_interleave_size: int, runtime: Software | None, policy: AttentionPolicy,
            machine: Hardware | None, **options: Unpack[_AttentionOptions],
        ) -> LogicalAttentionResult: ...


_DEFAULT_ATTENTION_POLICY = AttentionPolicy()


def _resolve_gqa_recipe(cacheless: bool, mode: str, configured_recipes: JsonValue) -> str:
    """Resolve configured attention binding key for caller-pin detection."""
    if cacheless or mode in {"prefill", "draft_prefill"}:
        recipe = "flash_attention_prefill"
    elif mode in {"decode", "draft"}:
        recipe = "flash_attention_decode"
    else:
        return "flash_attention"
    if not isinstance(configured_recipes, (dict, list, str)):
        raise TypeError(f"argument of type '{type(configured_recipes).__name__}' is not iterable")
    return recipe if recipe in configured_recipes else "flash_attention"


def _prepare_gqa_inputs(
    plan: LayerPlan, views: _Views, model: ModelSpec, parallel: ParallelSpec,
    quant: QuantSpec | None, mode: str, policy: AttentionPolicy, runtime: Software | None,
) -> _PreparedInputs:
    """Normalize cacheless/draft-capped views, validate selected lowering, resolve formats."""
    from mindie_agent.sim.prediction.frontend.software_bindings import select

    if quant is None:
        raise ModelingError("gqa_quantization_required")
    cacheless = plan.cache_kind == "none"
    if cacheless:
        views = tuple(replace(v, context=0, prefix_tokens=0,
                              prefix_identity=PrefixIdentity()) for v in views)
        quant = replace(quant, kv_dtype=model.activation_dtype)
    draft_cap = _draft_kv_cap(plan, model, runtime, mode)
    if draft_cap > 0 and not cacheless:
        views = _cap_draft_views(tuple(views), draft_cap)
    selected = select(runtime.kernels.get("lowerings", {}), "gqa_attention") if runtime else None
    if selected:
        if int((plan.index_topk if plan is not None else 0) or 0) > 0 and not _selected_supports_sparse_selection(selected):
            raise ModelingError(
                f"gqa_attention_lowering_ignores_sparse_selection:{selected.name}"
            )
        if selected.has_frontend:
            validate: _ValidateGqa = selected.module.validate
            validate(views=views, plan=plan, parallel=parallel, policy=policy,
                     quant=quant, model=model, **selected.options)
    owner_id = int(plan.kv_owner_layer_id)
    layer_plans = (model.layer_plans if model is not None else ()) or ()
    fmt_plan = layer_plans[owner_id] if (0 <= owner_id < len(layer_plans)) else plan
    key_fmt, value_fmt, _cache_regions, shared_format = _gqa_formats(model, plan=fmt_plan, phase=mode)
    if cacheless:
        key_fmt = value_fmt = CacheFormat(model.activation_dtype)
        shared_format = True
    return cacheless, draft_cap, views, quant, selected, key_fmt, value_fmt, shared_format


def _missing_stage_lookup(layer: int) -> int:
    raise ModelingError(f"shared_kv_stage_lookup_missing:{layer}")


def _lower_gqa_frontend_logical(
    *, prefix: str, plan: LayerPlan, views: _Views, stage: int, deps: str,
    model: ModelSpec, parallel: ParallelSpec, quant: QuantSpec, mode: str,
    padded_tokens: int, cacheless: bool, draft_cap: int, heads: int, kv_heads: int,
    width: int, v_width: int, shared: bool, gate_separate: bool, projection_planes: int,
    cache_planes: int, projected_kv_heads: int, cp_interleave_size: int,
    cache_ids: Mapping[int | tuple[str, int], str] | _CacheIds | None, stage_of: Callable[[int], int] | None,
    topk_ids: Mapping[int, str] | None, index_cache_ids: Mapping[int, str] | None, runtime: Software | None,
    machine: Hardware | None, key_fmt: CacheFormat, value_fmt: CacheFormat, shared_format: bool,
    dcp_cohort_views_by_member: Sequence[_Views] | None, dcp_local_pos: int,
    physical_rank: int | None, explicit_physical_rank: bool,
) -> tuple[list[LogicalOpNode], tuple[str, ...], tuple[str, ...], str, _Projection | _IdleProjection, _Indexer, _DcpState]:
    """Resolve DCP cohort state and emit idle cache store or QKV/cache/indexer as ``LogicalOpNode``."""
    pcp_factor, tp_gather, raw_dp_width = layer_dcp_factors(plan, parallel)
    dp_width = raw_dp_width if int((parallel.dp if parallel is not None else 1) or 1) >= raw_dp_width else 1
    layer_dcp = layer_dcp_degree(plan, parallel)
    cohort_dec_views, peer_dec_rows, local_dp_pos = resolve_dcp_cohort_decode(
        views, dp_width=dp_width,
        cohort_views_by_member=dcp_cohort_views_by_member,
        local_dp_pos=dcp_local_pos)
    if draft_cap > 0 and not cacheless and cohort_dec_views:
        cap_views: Callable[[tuple[RequestView, ...], int], tuple[RequestView, ...]] = _cap_draft_views
        cohort_dec_views = cap_views(cohort_dec_views, draft_cap)
    idle_dcp_owner = (
        padded_tokens == 0 and not views and layer_dcp > 1
        and dp_width > 1 and bool(cohort_dec_views)
    )
    requests = tuple(view.request_id for view in (cohort_dec_views if idle_dcp_owner else views))
    indexer: _Indexer
    proj: _Projection | _IdleProjection
    if idle_dcp_owner:
        nodes: list[LogicalOpNode] = []
        store_ids = _emit_idle_dcp_cache_store_logical(
            nodes, deps=(deps,), cohort_dec_views=cohort_dec_views, parallel=parallel,
            prefix=prefix, stage=stage, plan=plan, requests=requests, mode=mode,
            cache_planes=cache_planes, kv_heads=kv_heads, width=width, v_width=v_width,
            quant=quant, cp_interleave_size=cp_interleave_size, cacheless=cacheless,
            shared=shared, shared_format=shared_format, model=model,
            key_fmt=key_fmt, value_fmt=value_fmt, pcp_factor=pcp_factor,
            tp_gather=tp_gather, dp_width=dp_width, local_dp_pos=local_dp_pos,
            physical_rank=physical_rank,
            explicit_dp_cohort=(dcp_cohort_views_by_member is not None),
            explicit_physical_rank=bool(explicit_physical_rank),
        )
        proj = (None, None, None, None, None, None)
        indexer = (
            0, 0,
            int((runtime.kv_block_size if runtime is not None else DEFAULT_CP_INTERLEAVE) or DEFAULT_CP_INTERLEAVE),
            None, None, None,
        )
        query_producer = deps
    else:
        (nodes, qkv, rope, separate_gate, split_views, split_copies,
         normalized) = _gqa_projections_logical(
            prefix, plan, stage, deps, model, quant, mode, padded_tokens, requests,
            heads, projected_kv_heads, projection_planes, width, shared, gate_separate, runtime=runtime)
        layer_cache_ids = {layer: value for layer, value in (cache_ids or {}).items()
                           if isinstance(layer, int)}
        valid, pcp_prefill, store_ids = _publish_gqa_cache_logical(
            nodes, rope, split_copies, shared, views, parallel, prefix, stage, plan, requests, mode,
            cache_planes, kv_heads, width, quant, cp_interleave_size, cacheless, layer_cache_ids,
            stage_of or _missing_stage_lookup, shared_format, model, key_fmt, value_fmt,
            pcp_factor=pcp_factor, tp_gather=tp_gather, dp_width=dp_width,
            local_dp_pos=local_dp_pos, physical_rank=physical_rank,
            explicit_dp_cohort=(dcp_cohort_views_by_member is not None),
            explicit_physical_rank=bool(explicit_physical_rank),
            cohort_dec_views=(cohort_dec_views if dp_width > 1 else None))
        res = lower_gqa_indexer_logical(
            prefix=prefix, plan=plan, views=views, stage=stage, deps=deps, model=model,
            parallel=parallel, quant=quant, mode=mode, padded_tokens=padded_tokens,
            valid=valid, pcp_prefill=pcp_prefill, runtime=runtime, topk_ids=topk_ids,
            index_cache_ids=index_cache_ids, machine=machine, physical_rank=physical_rank,
            declare_structure_group=True,
        )
        if res.prep_nodes or res.store_nodes or res.pcp_nodes or res.tail_nodes:
            link_b = max(0.0, float(res.global_idx_rows * res.row_bytes * (parallel.pcp - 1) / parallel.pcp))
            pcp_nodes = tuple(
                replace(n, sharding=replace(n.sharding, wire_bytes=Slot.of(link_b)))
                for n in res.pcp_nodes
            )
            nodes.extend((*res.prep_nodes, *res.store_nodes, *pcp_nodes, *res.tail_nodes))
        indexer = (res.eff_topk, res.sel_topk, res.block_size, res.index_store_id, res.topk_id, res.candidate_id)
        proj = (qkv, rope, separate_gate, split_views, split_copies, normalized)
        query_producer = rope.op_id
    dcp_state = (
        pcp_factor, tp_gather, dp_width, layer_dcp,
        cohort_dec_views, peer_dec_rows, local_dp_pos, idle_dcp_owner,
    )
    return nodes, requests, store_ids, query_producer, proj, indexer, dcp_state


def gqa_logical(
    *, prefix: str, plan: LayerPlan, views: _Views, stage: int, deps: str,
    model: ModelSpec, parallel: ParallelSpec, quant: QuantSpec | None, mode: str,
    padded_tokens: int, policy: AttentionPolicy = _DEFAULT_ATTENTION_POLICY,
    cp_interleave_size: int = DEFAULT_CP_INTERLEAVE, runtime: Software | None = None,
    cache_ids: Mapping[int | tuple[str, int], str] | _CacheIds | None = None,
    stage_of: Callable[[int], int] | None = None,
    topk_ids: Mapping[int, str] | None = None, index_cache_ids: Mapping[int, str] | None = None,
    candidate_ids: Mapping[int, str] | None = None, machine: Hardware | None = None,
    hierarchy: MemoryHierarchySpec | None = None, dcp_cohort_views_by_member: Sequence[_Views] | None = None,
    dcp_local_pos: int = 0, physical_rank: int | None = None, explicit_physical_rank: bool = False,
    gbsa_metadata_cache: _GbsaCache | None = None,
    reuse_index_selection: bool = False, shared_topk: _LayerIds | None = None,
    **_: JsonValue | _LayerIds,
) -> LogicalAttentionResult:
    """Lower one GQA/SWA/sparse attention layer natively to pure SSA ``LogicalOpNode``."""
    del candidate_ids, reuse_index_selection, shared_topk
    (cacheless, draft_cap, views, quant, selected,
     key_fmt, value_fmt, shared_format) = _prepare_gqa_inputs(
        plan, views, model, parallel, quant, mode, policy, runtime,
    )
    heads = plan.num_heads // parallel.tp
    kv_heads = local_kv_heads(plan.num_kv_heads, parallel.tp)
    width = plan.head_dim
    v_width = int((plan.v_head_dim if plan is not None else 0) or width)
    shared = not cacheless and 0 <= plan.kv_owner_layer_id < plan.index
    projection_planes = 2
    cache_planes = 2
    projected_kv_heads = 0 if shared else kv_heads
    configured_recipes = lookup_or(runtime.kernels, "recipes", {}) if runtime else {}
    has_explicit_prefill_recipe = (
        isinstance(configured_recipes, (dict, list, str))
        and "flash_attention_prefill" in configured_recipes
    )
    resolved_recipe_key = _resolve_gqa_recipe(cacheless, mode, configured_recipes)
    hierarchy = _memory_hierarchy(machine, hierarchy=hierarchy)
    gate_separate = plan.q_gate_separate
    (nodes, requests, store_ids, query_producer, proj, indexer, dcp_state) = _lower_gqa_frontend_logical(
        prefix=prefix, plan=plan, views=views, stage=stage, deps=deps, model=model,
        parallel=parallel, quant=quant, mode=mode, padded_tokens=padded_tokens,
        cacheless=cacheless, draft_cap=draft_cap, heads=heads, kv_heads=kv_heads,
        width=width, v_width=v_width, shared=shared, gate_separate=gate_separate,
        projection_planes=projection_planes, cache_planes=cache_planes,
        projected_kv_heads=projected_kv_heads, cp_interleave_size=cp_interleave_size,
        cache_ids=cache_ids, stage_of=stage_of, topk_ids=topk_ids,
        index_cache_ids=index_cache_ids, runtime=runtime, machine=machine,
        key_fmt=key_fmt, value_fmt=value_fmt, shared_format=shared_format,
        dcp_cohort_views_by_member=dcp_cohort_views_by_member,
        dcp_local_pos=dcp_local_pos, physical_rank=physical_rank,
        explicit_physical_rank=explicit_physical_rank,
    )
    qkv, rope, separate_gate, split_views, split_copies, normalized = proj
    eff_topk, sel_topk, block_size, index_store_id, topk_id, candidate_id = indexer
    (pcp_factor, tp_gather, dp_width, layer_dcp,
     cohort_dec_views, peer_dec_rows, local_dp_pos, idle_dcp_owner) = dcp_state
    eff_window = min_positive(plan.window, eff_topk)
    dense_win = int(plan.window or 0)
    lower_dcp_query: _LowerDcpQueryLogical = _lower_gqa_dcp_query_logical
    dcp_query_producer, dcp_heads = lower_dcp_query(
        nodes, query_producer=query_producer, views=views, parallel=parallel,
        prefix=prefix, stage=stage, plan=plan, requests=requests, mode=mode,
        model=model, heads=heads, width=width, padded_tokens=padded_tokens,
        layer_dcp=layer_dcp, cacheless=cacheless, pcp_factor=pcp_factor,
        tp_gather=tp_gather, dp_width=dp_width, cohort_dec_views=cohort_dec_views,
        peer_dec_rows=peer_dec_rows, local_dp_pos=local_dp_pos,
        idle_dcp_owner=idle_dcp_owner)
    gbsa_meta_id = _emit_gbsa_metadata_if_needed_logical(
        nodes, prefix=prefix, stage=stage, plan=plan, requests=requests, mode=mode,
        views=views, topk_id=topk_id, eff_topk=eff_topk, sel_topk=sel_topk,
        selected=selected, local_heads=heads, kv_heads=kv_heads, head_dim=width,
        padded_tokens=padded_tokens, quant=quant,
        runtime=runtime, machine=machine, gbsa_metadata_cache=gbsa_metadata_cache,
    )
    sparse_deps = tuple(dict.fromkeys((dep for dep in (topk_id, gbsa_meta_id) if dep), False))
    fia_sparse_deps: tuple[str, ...] = (topk_id,) if topk_id else ()
    local_attn_deps: tuple[str, ...] = (*store_ids, *sparse_deps, query_producer)
    dcp_attn_deps: tuple[str, ...] = (*store_ids, *sparse_deps, dcp_query_producer)
    local_fia_attn_deps: tuple[str, ...] = (*store_ids, *fia_sparse_deps, query_producer)
    dcp_fia_attn_deps: tuple[str, ...] = (*store_ids, *fia_sparse_deps, dcp_query_producer)
    streams = kv_heads if policy.reuse_kv_across_query_heads else heads
    kv_row_bytes = (
        key_fmt.row_bytes(streams * (width + v_width))
        if shared_format
        else key_fmt.row_bytes(streams * width) + value_fmt.row_bytes(streams * v_width)
    )
    user_pinned_attn = (
        is_caller_pinned_binding(runtime, "families", "attention")
        or is_caller_pinned_binding(runtime, "recipes", resolved_recipe_key)
        or is_caller_pinned_binding(runtime, "recipes", "flash_attention")
    )
    qsa_dispatch = bool(is_qsa_pooled_indexer(plan) and eff_topk > 0 and topk_id and not selected)
    request_node = partial(
        _gqa_request_node_logical, kv_heads=kv_heads, local_heads=heads, dcp_heads=dcp_heads,
        dp_width=dp_width, width=width,
        kv_row_bytes=kv_row_bytes, plan=plan, mode=mode, hierarchy=hierarchy,
        policy=policy, model=model, sel_topk=sel_topk, topk_id=topk_id,
        eff_topk=eff_topk, prefix=prefix, stage=stage,
        local_attn_deps=local_attn_deps, dcp_attn_deps=dcp_attn_deps,
        local_fia_attn_deps=local_fia_attn_deps, dcp_fia_attn_deps=dcp_fia_attn_deps,
        streams=streams, quant=quant, parallel=parallel, eff_window=eff_window,
        dense_win=dense_win, runtime=runtime, cacheless=cacheless,
        selected=selected, query_producer=query_producer,
        dcp_query_producer=dcp_query_producer,
        key_fmt=key_fmt, value_fmt=value_fmt, shared_format=shared_format,
        cp_interleave_size=cp_interleave_size, block_size=block_size)
    prefix_rebound_ids: set[str] = set()
    attention = _append_gqa_attention_logical(
        nodes, views, parallel, prefix, eff_topk, eff_window, plan, policy, dense_win,
        cp_interleave_size, block_size, kv_heads, heads, dcp_heads, width, kv_row_bytes,
        mode, hierarchy, model, stage, streams, quant, runtime, cacheless, selected,
        user_pinned_attn, request_node, pcp_factor=pcp_factor, tp_gather=tp_gather,
        dp_width=dp_width, local_attn_deps=local_attn_deps,
        has_explicit_prefill_recipe=has_explicit_prefill_recipe,
        prefix_rebound_ids=prefix_rebound_ids,
        cohort_decode_views=(cohort_dec_views if dp_width > 1 else None),
        peer_decode_rows=(peer_dec_rows if dp_width > 1 else None),
        local_dp_pos=local_dp_pos, physical_rank=physical_rank,
        explicit_dp_cohort=(dcp_cohort_views_by_member is not None),
        explicit_physical_rank=bool(explicit_physical_rank),
        qsa_dispatch=qsa_dispatch, sel_topk=sel_topk, topk_id=topk_id,
        store_ids=store_ids, query_producer=query_producer,
        dcp_query_producer=dcp_query_producer,
        key_fmt=key_fmt, value_fmt=value_fmt, shared_format=shared_format,
        machine=machine)
    published_cache_id: Slot[str] = EMPTY_SLOT
    if not cacheless and store_ids:
        if len(store_ids) == 1:
            published_cache_id = Slot.of(store_ids[0])
        else:
            kv_ready = _barrier_node_logical(
                op_id=prefix + ".kv_cache_ready", deps=tuple(store_ids),
                stage=stage, layer=plan.index, requests=requests, phase=mode,
            )
            nodes.append(kv_ready)
            published_cache_id = Slot.of(kv_ready.op_id)
    if idle_dcp_owner:
        return LogicalAttentionResult(
            nodes=tuple(nodes), last=attention[-1], cache_store_id=published_cache_id,
            prefix_rebound_ids=frozenset(prefix_rebound_ids),
        )
    assert qkv is not None and rope is not None and split_views is not None and split_copies is not None
    last = _gqa_output_logical(
        nodes, attention, prefix, separate_gate, stage, plan, requests, padded_tokens, heads,
        width, model, mode, split_copies, qkv, quant, parallel, shared, normalized, rope,
        split_views, gate_separate, views=views, runtime=runtime, deps=deps, qsa_dispatch=qsa_dispatch,
        arch_family=machine.arch_family if machine is not None else "")
    return LogicalAttentionResult(
        nodes=tuple(nodes), last=last, cache_store_id=published_cache_id,
        index_store_id=Slot.of(index_store_id) if index_store_id is not None else EMPTY_SLOT,
        topk_id=Slot.of(topk_id) if topk_id is not None else EMPTY_SLOT,
        candidate_id=Slot.of(candidate_id) if candidate_id is not None else EMPTY_SLOT,
        prefix_rebound_ids=frozenset(prefix_rebound_ids),
    )


class _MlaOptions(TypedDict, total=False):
    cp_interleave_size: int
    runtime: Software | None
    policy: AttentionPolicy | None
    machine: Hardware | None
    hierarchy: MemoryHierarchySpec | None
    reuse_index_selection: bool
    shared_topk: _LayerIds | None
    dcp_cohort_views_by_member: Sequence[_Views] | None
    dcp_local_pos: int
    physical_rank: int | None
    explicit_physical_rank: bool


def build_mla_logical(
    *, prefix: str, plan: LayerPlan, views: _Views, stage: int, deps: str,
    model: ModelSpec, parallel: ParallelSpec, quant: QuantSpec | None, mode: str,
    padded_tokens: int, cache_ids: _CacheIds, topk_ids: _LayerIds,
    index_cache_ids: _LayerIds, candidate_ids: _LayerIds, stage_of: Callable[[int], int],
    abi_registry: MlaPrologAbiRegistry | None = None,
    shipping_available: Callable[[str, str], bool] | None = None,
    gbsa_metadata_cache: _GbsaCache | None = None,
    **kwargs: Unpack[_MlaOptions],
) -> LogicalAttentionResult:
    """Lower one MLA attention layer natively to pure SSA ``LogicalAttentionResult``."""
    del gbsa_metadata_cache
    if quant is None:
        raise ModelingError("mla_quantization_required")
    layer_cache_ids = {layer: value for layer, value in cache_ids.items() if isinstance(layer, int)}
    return mla_logical(
        prefix=prefix, plan=plan, views=tuple(views), stage=stage, deps=deps, model=model,
        parallel=parallel, quant=quant, mode=mode, padded_tokens=padded_tokens,
        cache_ids=layer_cache_ids, topk_ids=topk_ids, index_cache_ids=index_cache_ids,
        candidate_ids=candidate_ids, stage_of=stage_of, abi_registry=abi_registry,
        shipping_available=shipping_available, **kwargs,
    )


if TYPE_CHECKING:
    class _ProjectionOptions(_AttentionOptions, total=False):
        cp_interleave_size: int
        runtime: Software | None
        policy: AttentionPolicy
        machine: Hardware | None
        topk_ids: _LayerIds
        index_cache_ids: _LayerIds
        candidate_ids: _LayerIds

    class _UnmodeledOptions(_ProjectionOptions):
        model: ModelSpec
        parallel: ParallelSpec
        quant: QuantSpec | None
        padded_tokens: int
        cache_ids: _CacheIds
        stage_of: Callable[[int], int]


def _unmodeled_logical(
    *, prefix: str, deps: str, stage: int, plan: LayerPlan, views: _Views, mode: str,
    **options: Unpack[_UnmodeledOptions],
) -> LogicalAttentionResult:
    del options
    nodes, last = unmodeled_logical(prefix=prefix, deps=deps, stage=stage, plan=plan, views=views, mode=mode)
    return LogicalAttentionResult(nodes=nodes, last=last)


def _projection_only_logical(
    *, prefix: str, deps: str, stage: int, plan: LayerPlan, views: _Views, mode: str,
    model: ModelSpec, parallel: ParallelSpec, quant: QuantSpec | None, padded_tokens: int,
    cache_ids: _CacheIds, stage_of: Callable[[int], int],
    **options: Unpack[_ProjectionOptions],
) -> LogicalAttentionResult:
    del options
    if quant is None:
        raise ModelingError("attention_projection_quantization_required")
    nodes, last, cache = projection_only_logical(
        prefix=prefix, deps=deps, stage=stage, plan=plan, views=views, mode=mode, model=model,
        parallel=parallel, quant=quant, padded_tokens=padded_tokens, cache_ids=cache_ids,
        stage_of=stage_of,
    )
    return LogicalAttentionResult(nodes=nodes, last=last, cache_store_id=cache)


def _linear_logical(
    *, prefix: str, plan: LayerPlan, views: _Views, stage: int, deps: str,
    model: ModelSpec, parallel: ParallelSpec, quant: QuantSpec | None, mode: str,
    padded_tokens: int, cache_ids: _CacheIds, topk_ids: _LayerIds,
    index_cache_ids: _LayerIds, candidate_ids: _LayerIds, stage_of: Callable[[int], int],
    cp_interleave_size: int, runtime: Software | None, policy: AttentionPolicy,
    machine: Hardware | None, **options: Unpack[_AttentionOptions],
) -> LogicalAttentionResult:
    del quant, cache_ids, topk_ids, index_cache_ids, candidate_ids, stage_of, cp_interleave_size
    physical_rank = options.get("physical_rank")
    explicit_physical_rank = bool(options.get("explicit_physical_rank"))
    result = linear_logical(
        prefix=prefix, plan=plan, views=views, stage=stage, deps=deps, model=model,
        parallel=parallel, mode=mode, padded_tokens=padded_tokens, policy=policy,
        runtime=runtime, machine=machine,
        physical_rank=physical_rank,
        explicit_physical_rank=explicit_physical_rank,
    )
    return LogicalAttentionResult(
        nodes=result.nodes, last=result.last, cache_store_id=result.cache_store_id,
        index_store_id=result.index_store_id, topk_id=result.topk_id,
        candidate_id=result.candidate_id,
    )


ATTENTION_LOGICAL_BUILDERS: dict[str, _LogicalAttentionBuilder] = {
    "gqa": gqa_logical,
    "mla": build_mla_logical,
    "gdn": _linear_logical,
    "kda": _linear_logical,
    "mamba": _linear_logical,
    "gla": _linear_logical,
    "deltanet": _linear_logical,
    "lightning": _linear_logical,
    "retnet": _linear_logical,
    "projection_only": _projection_only_logical,
    "unmodeled": _unmodeled_logical,
}
