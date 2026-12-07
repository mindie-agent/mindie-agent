# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Group MLA attention requests and connect context-parallel outputs."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol

from mindie_agent.sim.catalog.context_parallel import layer_dcp_degree
from mindie_agent.sim.prediction.frontend.attention_prefix_reads import (
    annotate_sparse_prefix_unknown,
    apply_attention_prefix_reads,
    apply_sparse_prefix_reads,
)
from mindie_agent.sim.prediction.frontend.context_parallel_attention import (
    paired_sfa_attention_batch,
)
from mindie_agent.sim.prediction.frontend.context_parallel_geometry import (
    resolve_cp_rank_candidates,
    should_split_mtp_dcp,
)
from mindie_agent.sim.prediction.frontend.context_parallel_ops import (
    emit_dcp_output_exchange_combine,
    emit_mtp_current_attention,
)
from mindie_agent.sim.prediction.frontend.mla_attention_contracts import DEFAULT_BLOCK_SIZE
from mindie_agent.sim.prediction.frontend.mla_cp_geometry import window_cache_read_by_rank
from mindie_agent.sim.prediction.frontend.mla_epilog_builders import SharedSelectionRef
from mindie_agent.sim.prediction.frontend.mla_request_builders import (
    _attach_mla_dcp_metadata,
    _group_mla_attention_views,
    _history_only_metrics,
)
from mindie_agent.sim.prediction.frontend.mla_tensor_declarations import _MlaPlacementContext
from mindie_agent.sim.prediction.frontend.mla_view_geometry import (
    attention_view_record,
    pool_sparse_view_records,
    worst_dsa_cp_rank,
)

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.frontend.mla_tensor_declarations import _MlaBuilder as Builder
    from mindie_agent.sim.prediction.frontend.mla_view_geometry import _AttentionViewRecord
    from mindie_agent.sim.prediction.frontend.software_bindings import Selection
    from mindie_agent.sim.prediction.operators.attention.leaf import AttentionPolicy
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
    from mindie_agent.sim.schema.operators import OpSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.physical_mechanisms import MemoryHierarchySpec
    from mindie_agent.sim.schema.workload import RequestView

    class _MixedQuantLowering(Protocol):
        def __call__(
            self, ops: list[OpSpec], outputs: list[str], *, selection: Selection,
            views: Sequence[RequestView], plan: LayerPlan, topk_present: bool,
            prefix: str, parallel: ParallelSpec, runtime: Software | None,
        ) -> list[str]: ...

    class _ReplaceCurrentDeps(Protocol):
        def __call__(self, op: OpSpec, /, *, deps: tuple[str | None, ...]) -> OpSpec: ...

    class _IndexedViewRecord(_AttentionViewRecord):
        orig_idx: int

    class _RequestOp(Protocol):
        def __call__(
            self, rec: _IndexedViewRecord, grp_views: tuple[RequestView, ...],
            grp_dsa: bool, eff_cp: int, worst_pairs_r: int, worst_sweeps_r: int,
            kv_row_b: int, /, *, view_unabsorbed: bool, emit_dcp_lse: bool,
        ) -> tuple[str, float, float]: ...


def _builder_requests(builder: Builder) -> tuple[str, ...]:
    return builder.common["requests"]


def _batch_mla_attention(
    b: Builder, grp_outputs: list[str], grp_views: tuple[RequestView, ...],
    grp_prefix: str, plan: LayerPlan, parallel: ParallelSpec, runtime: Software | None,
    mixed_quant: Selection | None, topk: str | None, selected: Selection | None,
    pcp_prefill: bool, eff_cp: int, paired_sfa_mode: bool, pcp_factor: int,
    tp_gather: int, dp_width: int, policy: AttentionPolicy | None,
    heads: int, logical_heads: int, q: int, kv_row_b: int, kv_hbm_total: float,
    kv_mte2_total: float, hierarchy: MemoryHierarchySpec,
    sweeps_by_view: list[int], shared_by_view: list[int],
    view_records: Sequence[_AttentionViewRecord], kv_components: dict[str, tuple[float, float]],
    *, peer_rows: Sequence[int] | None = None, local_dp_pos: int = 0,
    cp_interleave_size: int | None = None,
) -> list[str]:
    ops: list[OpSpec] = b.ops
    if mixed_quant:
        lower_attention: _MixedQuantLowering = mixed_quant.module.lower_attention
        grp_outputs = lower_attention(
            ops, grp_outputs, selection=mixed_quant, views=grp_views, plan=plan,
            topk_present=bool(topk), prefix=grp_prefix, parallel=parallel,
            runtime=runtime)
    elif not selected:
        from mindie_agent.sim.prediction.frontend.indexed_mla_builders import batch_analytic_ops
        from mindie_agent.sim.prediction.frontend.mla_batch_builders import (
            batch_general_mla_ops,
            batch_ops,
        )
        if plan.cache_kind == "dense" and not pcp_prefill:
            grp_outputs = batch_ops(
                ops, grp_outputs, runtime=runtime, views=grp_views,
                prefix=grp_prefix)
            if eff_cp == 1:
                grp_outputs = batch_analytic_ops(
                    ops, grp_outputs, runtime=runtime, views=grp_views,
                    prefix=grp_prefix)
        if not paired_sfa_mode:
            grp_outputs = batch_general_mla_ops(
                ops, grp_outputs, views=grp_views, prefix=grp_prefix,
                runtime=runtime, policy=policy)
        from mindie_agent.sim.prediction.implementation_selection import is_caller_pinned_binding
        pinned_attn = (
            is_caller_pinned_binding(runtime, "families", "attention")
            or any(
                is_caller_pinned_binding(runtime, "recipes", item)
                for item in ("latent_attention0", "latent_attention_batch")
            )
        )
        if paired_sfa_mode:
            grp_outputs = paired_sfa_attention_batch(
                _MlaPlacementContext(b), grp_outputs, grp_views, plan=plan, heads=heads,
                local_heads=logical_heads, cp=eff_cp, rows=q, runtime=runtime,
                pcp_factor=pcp_factor, tp_gather=tp_gather, dp_width=dp_width,
                peer_rows=peer_rows, local_dp_pos=local_dp_pos,
                interleave=cp_interleave_size)
        prefix: str = b.prefix
        out_set = ({prefix + ".latent_attention_batch"} if paired_sfa_mode
                   else set(grp_outputs))
        for idx_op, op_item in enumerate(ops):
            if op_item.op_id not in out_set or op_item.source_boundary:
                continue
            if topk:
                ops[idx_op] = (
                    apply_sparse_prefix_reads(
                        op_item, views=grp_views, row_bytes=float(kv_row_b),
                        runtime=runtime, hierarchy=hierarchy,
                        kv_hbm_bytes=kv_hbm_total,
                        kv_mte2_bytes=kv_mte2_total)
                    if len(grp_outputs) == 1 and eff_cp == 1
                    and plan.cache_kind == "dense"
                    else annotate_sparse_prefix_unknown(op_item, runtime))
            elif len(grp_outputs) == 1:
                read_mode = str((runtime.prefix_read_mode if runtime is not None else "auto") or "auto")
                reuse_kind = (
                    ("native_per_sequence" if read_mode == "batch_shared" else "paged_l2")
                    if pinned_attn
                    else (
                        "batch_tile"
                        if runtime is not None and runtime.prefix_cache_mode == "shared"
                        else "tile"
                    )
                )
                ops[idx_op] = apply_attention_prefix_reads(
                    op_item, views=grp_views, sweeps_by_view=sweeps_by_view,
                    shared_sweeps_by_view=shared_by_view, row_bytes=float(kv_row_b),
                    layer_index=plan.index, runtime=runtime,
                    kernel_reuse=reuse_kind,
                    allow_recipe_rebind=not pinned_attn,
                    kv_hbm_bytes=kv_hbm_total,
                    kv_mte2_bytes=kv_mte2_total,
                    geometry=hierarchy)
            else:
                record = view_records[grp_outputs.index(op_item.op_id)] \
                    if op_item.op_id in grp_outputs else None
                if record is not None:
                    component = kv_components.get(op_item.op_id,
                                                  (0.0, 0.0))
                    ops[idx_op] = apply_attention_prefix_reads(
                        op_item, views=(record["view"],),
                        sweeps_by_view=(sweeps_by_view[grp_outputs.index(op_item.op_id)],),
                        shared_sweeps_by_view=(shared_by_view[grp_outputs.index(op_item.op_id)],),
                        row_bytes=float(kv_row_b), layer_index=plan.index,
                        runtime=runtime, kernel_reuse="native_per_sequence",
                        allow_recipe_rebind=False,
                        kv_hbm_bytes=component[0],
                        kv_mte2_bytes=component[1])
    return grp_outputs


def _append_mla_attention(
    b: Builder, outputs: list[str], views: Sequence[RequestView], runtime: Software | None,
    selected: Selection | None, parallel: ParallelSpec, dsa_prefill: bool,
    model: ModelSpec, plan: LayerPlan, quant: QuantSpec, query_tile: int,
    cp_interleave_size: int, topk: str | None, local_heads: int, dcp_heads: int,
    latent_dim: int, qk_dim: int, reuse_index_selection: bool, request_op: _RequestOp,
    mixed_quant: Selection | None, pcp_prefill: bool, paired_sfa_mode: bool,
    is_sparse: bool, pcp_factor: int, tp_gather: int, dp_width: int,
    policy: AttentionPolicy | None, logical_heads: int, q: int, hierarchy: MemoryHierarchySpec,
    stage: int, mode: str, q_local: str, store: str | None,
    *, cohort_decode_views: Sequence[RequestView] | None = None,
    peer_decode_rows: Sequence[int] | None = None, local_dp_pos: int = 0,
    idle_dcp_owner: bool = False, sharded_indexer: bool = False, physical_rank: int | None = None,
    explicit_dp_cohort: bool = False, explicit_physical_rank: bool = False,
    sfa_replicated_prefill_path: bool = False, has_unabsorbed_prefill: bool = False,
    unabsorbed_qk_dim: int | None = None, unabsorbed_v_dim: int | None = None,
) -> set[str]:
    """[Cohesive-Pipeline] Append per-phase MLA attention ops, DCP/PCP gathers, and unabsorbed outputs."""
    block_size = max(1, int((runtime.kv_block_size if runtime is not None else DEFAULT_BLOCK_SIZE)
                              or DEFAULT_BLOCK_SIZE))
    layer_dcp = layer_dcp_degree(plan, parallel)
    has_dp_decode = (not sfa_replicated_prefill_path and dp_width > 1
                     and layer_dcp > 1 and bool(cohort_decode_views))
    eff_unabs_qk = unabsorbed_qk_dim if unabsorbed_qk_dim is not None else qk_dim
    eff_unabs_v = unabsorbed_v_dim if unabsorbed_v_dim is not None else latent_dim
    decode_views = cohort_decode_views if cohort_decode_views is not None else ()
    phase_groups: list[tuple[int, int, bool, bool, list[tuple[int, RequestView]]]] = _group_mla_attention_views(
        views=views, selected=selected, model=model, plan=plan, parallel=parallel,
        local_heads=local_heads, dcp_heads=dcp_heads,
        unabsorbed_qk_dim=eff_unabs_qk, unabsorbed_v_dim=eff_unabs_v,
        layer_dcp=layer_dcp, has_dp_decode=has_dp_decode,
        cohort_decode_views=decode_views,
        sfa_replicated_prefill_path=sfa_replicated_prefill_path,
        sharded_indexer=sharded_indexer,
        has_unabsorbed_prefill=has_unabsorbed_prefill,
    )
    multi_group = len(phase_groups) > 1
    unabsorbed_outputs: set[str] = set()
    prefix: str = b.prefix
    ops: list[OpSpec] = b.ops
    for grp_idx, (eff_cp, kv_row_b, grp_unabsorbed, grp_is_dp_cohort, indexed_views) in enumerate(phase_groups):
        grp_views = tuple(view for _, view in indexed_views)
        grp_prefix = f"{prefix}.phase{grp_idx}" if multi_group else prefix
        grp_dsa = dsa_prefill and any(view.phase == "prefill" for view in grp_views)
        dsa_rank = (
            int(physical_rank) % max(1, int(parallel.tp))
            if (grp_dsa and explicit_physical_rank and physical_rank is not None)
            else (worst_dsa_cp_rank(grp_views, parallel.tp) if grp_dsa else None)
        )
        dsa_batch_tokens = (
            sum(int(view.q_len) for _, view in indexed_views if view.phase == "prefill")
            if grp_dsa else None
        )
        dsa_token_offset = 0
        mtp_split = should_split_mtp_dcp(plan, grp_views, layer_dcp=eff_cp, sparse=is_sparse)
        grp_heads = dcp_heads if eff_cp > 1 else local_heads
        grp_v_dim = eff_unabs_v if grp_unabsorbed else latent_dim
        grp_qk_dim = eff_unabs_qk if grp_unabsorbed else qk_dim
        rank_pairs = [0.0] * eff_cp
        rank_sweeps = [0] * eff_cp
        rank_rows = [0] * eff_cp
        view_records: list[_AttentionViewRecord] = []
        indexed_records: list[_IndexedViewRecord] = []
        sparse_phase = bool(topk) or (idle_dcp_owner and is_sparse)
        for orig_idx, view in indexed_views:
            rec = attention_view_record(
                view, plan=plan, model=model, quant=quant, query_tile=query_tile,
                eff_cp=eff_cp, block=block_size, interleave=cp_interleave_size,
                tp=parallel.tp, dsa=grp_dsa,
                topk_present=sparse_phase,
                heads=grp_heads, latent_dim=grp_v_dim,
                shared_selection=(topk if (reuse_index_selection
                                           and isinstance(topk, SharedSelectionRef))
                                  else None),
                runtime=runtime, dsa_rank=dsa_rank,
                dsa_batch_tokens=dsa_batch_tokens,
                dsa_token_offset=dsa_token_offset)
            if grp_dsa and view.phase == "prefill":
                dsa_token_offset += max(0, int(view.q_len))
            if mtp_split:
                hist: tuple[list[float], list[int], list[int], list[int]] | None = _history_only_metrics(
                    view, rec["parts"], eff_cp, cp_interleave_size,
                    int(plan.window or 0), query_tile, block_size,
                )
                if hist is not None:
                    h_pairs, h_sweeps, h_shared, h_rows = hist
                    rec = {
                        **rec,
                        "v_pairs": h_pairs,
                        "pairs": float(sum(h_pairs)),
                        "v_sweeps": h_sweeps,
                        "sweeps": int(sum(h_sweeps)),
                        "v_shared": h_shared,
                        "v_rows": h_rows,
                    }
            indexed_record: _IndexedViewRecord = {"orig_idx": orig_idx, **rec}
            indexed_records.append(indexed_record)
            view_records.append(indexed_record)
        if eff_cp > 1 and sparse_phase:
            pool_sparse_view_records(
                view_records, eff_cp, cp_interleave_size, runtime=runtime)
        rank_region_bytes = [0.0] * eff_cp
        for rec in view_records:
            for rank in range(eff_cp):
                rank_pairs[rank] += rec["v_pairs"][rank]
                rank_sweeps[rank] += rec["v_sweeps"][rank]
                rank_rows[rank] += rec["v_rows"][rank]
            if plan.cache_kind == "window_compressed":
                by_r = window_cache_read_by_rank(
                    plan, rec["view"], rec["parts"], rec["v_sweeps"], rec["v_rows"],
                    eff_cp, query_tile, plan.cache_row_elements, model, cp_interleave_size,
                )
                if by_r is not None:
                    for rank, (w_sw, c_sw, w_u, c_u, w_rb, c_rb) in enumerate(by_r):
                        rank_region_bytes[rank] += (
                            float(w_sw) * float(w_rb) + float(c_sw) * float(c_rb)
                            + float(w_u) * float(w_rb) + float(c_u) * float(c_rb)
                        )

        def pairs_key(
            rank: int, pairs: list[float] = rank_pairs, sweeps: list[int] = rank_sweeps,
        ) -> tuple[float, int]:
            return pairs[rank], sweeps[rank]

        def sweeps_key(
            rank: int, region_bytes: list[float] = rank_region_bytes,
            sweeps: list[int] = rank_sweeps, pairs: list[float] = rank_pairs,
        ) -> tuple[float, int, float]:
            return region_bytes[rank], sweeps[rank], pairs[rank]

        worst_pairs_r = max(range(eff_cp), key=pairs_key)
        worst_sweeps_r = max(range(eff_cp), key=sweeps_key)
        cand_ranks = resolve_cp_rank_candidates(
            parallel, eff_cp=eff_cp, pcp_factor=pcp_factor, tp_gather=tp_gather,
            dp_width=dp_width, local_dp_pos=local_dp_pos, physical_rank=physical_rank,
            explicit_dp_cohort=explicit_dp_cohort,
            explicit_physical_rank=explicit_physical_rank)
        sel_pairs_r = max(cand_ranks, key=pairs_key)
        sel_sweeps_r = max(cand_ranks, key=sweeps_key)
        grp_outputs: list[str] = []
        sweeps_by_view: list[int] = []
        shared_by_view: list[int] = []
        kv_hbm_total = 0.0
        kv_mte2_total = 0.0
        kv_components: dict[str, tuple[float, float]] = {}
        emit_dcp_lse = bool(eff_cp > 1 and not paired_sfa_mode)
        for request_record in indexed_records:
            local_sweeps = request_record["v_sweeps"][sel_sweeps_r]
            sweeps_by_view.append(local_sweeps)
            shared_by_view.append(min(local_sweeps, request_record["v_shared"][sel_sweeps_r]))
            last, kv_hbm_component, kv_mte2_component = request_op(
                request_record, grp_views, grp_dsa, eff_cp, sel_pairs_r, sel_sweeps_r, kv_row_b,
                view_unabsorbed=grp_unabsorbed, emit_dcp_lse=emit_dcp_lse)
            kv_hbm_total += kv_hbm_component
            kv_mte2_total += kv_mte2_component
            kv_components[last] = kv_hbm_component, kv_mte2_component
            grp_outputs.append(last)
        grp_outputs = _batch_mla_attention(
            b, grp_outputs, grp_views, grp_prefix, plan, parallel, runtime, mixed_quant, topk,
            selected, pcp_prefill, eff_cp, paired_sfa_mode, pcp_factor, tp_gather, dp_width,
            policy, grp_heads, logical_heads, q,
            kv_row_b, kv_hbm_total, kv_mte2_total, hierarchy, sweeps_by_view, shared_by_view,
            view_records, kv_components,
            peer_rows=(peer_decode_rows if (dp_width > 1 and eff_cp > 1) else None),
            local_dp_pos=local_dp_pos, cp_interleave_size=cp_interleave_size)
        if mode == "mixed":
            phases = {view.request_id: view.phase for view in grp_views}
            output_ids = set(grp_outputs)
            for index, op in enumerate(ops):
                if op.op_id in output_ids and op.phase == mode:
                    local_phases = {phases[request] for request in op.requests if request in phases}
                    if len(local_phases) == 1:
                        ops[index] = replace(op, phase=local_phases.pop())
        if eff_cp > 1 and grp_outputs:
            _attach_mla_dcp_metadata(
                b, grp_outputs, paired_sfa_mode, rank_pairs, rank_sweeps,
                worst_pairs_r, worst_sweeps_r, mtp_split, sparse_phase)
        if eff_cp > 1 and grp_outputs and not paired_sfa_mode:
            current_dep = None
            if mtp_split:
                cur_views = (
                    tuple(v for v in views if v.phase in {"decode", "draft"})
                    if grp_is_dp_cohort else grp_views
                )
                if should_split_mtp_dcp(plan, cur_views, layer_dcp=eff_cp, sparse=is_sparse):
                    requests = _builder_requests(b)
                    base_deps = (*grp_outputs, q_local)
                    deps = base_deps if store is None else (*base_deps, store)
                    current_dep = emit_mtp_current_attention(
                        ops, prefix=grp_prefix, stage=stage, layer=plan.index,
                        requests=requests, mode=mode,
                        deps=tuple({dep: None for dep in deps}),
                        views=cur_views, local_heads=logical_heads, qk_dim=grp_qk_dim,
                        v_dim=grp_v_dim, kv_row_bytes=kv_row_b,
                        act_dtype=model.activation_dtype)
                    if store is None:
                        # The idle owner has no store and historically emits an empty dependency slot.
                        replace_deps: _ReplaceCurrentDeps = replace
                        current = ops[-1]
                        ops[-1] = replace_deps(current, deps=(*current.deps, None))
            grp_rows = max(1, sum(int(v.q_len) for v in grp_views) or max(0, q))
            requests = _builder_requests(b)
            merged_last = emit_dcp_output_exchange_combine(
                ops, prefix=grp_prefix, stage=stage, layer=plan.index,
                requests=requests, mode=mode,
                deps=tuple(grp_outputs), rows=grp_rows, local_heads=logical_heads,
                v_dim=grp_v_dim, act_dtype=model.activation_dtype,
                pcp_factor=pcp_factor, tp_gather=tp_gather, dp_width=dp_width,
                local_current_dep=current_dep,
                peer_rows=(peer_decode_rows if dp_width > 1 else None),
                local_dp_pos=local_dp_pos,
                meta_extra=(("cp_interleave", int(cp_interleave_size)),))
            grp_outputs = [merged_last]
        if grp_unabsorbed:
            unabsorbed_outputs.update(grp_outputs)
        outputs.extend(grp_outputs)
    return unabsorbed_outputs
