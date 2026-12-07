# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compute GQA compressed index rows and scan work."""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

from mindie_agent.sim.catalog.attention_common import (
    _floor_sum,
    _long_selected_pairs,
    local_kv_heads,
)
from mindie_agent.sim.catalog.cache import completed_rows, index_row_bytes, index_selection_cost
from mindie_agent.sim.catalog.context_parallel import cp_interleave, owned_positions
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.indexer_call_geometry import (
    is_qsa_pooled_indexer,
    is_region_csa_indexer,
)
from mindie_agent.sim.prediction.frontend.mla_indexer_geometry import (
    index_key_window as _index_key_window,
)
from mindie_agent.sim.prediction.frontend.mla_indexer_geometry import (
    visible_parts as _visible_parts,
)
from mindie_agent.sim.prediction.frontend.sparse_builders import is_block_msa_indexer
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Protocol

    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import RequestView

    class _IndexKeyWindow(Protocol):
        def __call__(
            self, parts: Sequence[tuple[int, int]], /, *, noncausal: bool,
            kv_len: int, cp: int, interleave: int, compression: int,
        ) -> tuple[int, int]: ...


index_key_window: _IndexKeyWindow = _index_key_window
visible_parts: Callable[[RequestView], tuple[tuple[int, int], ...]] = _visible_parts


def owned_compressed_group_count(
    j_lo: int,
    j_hi: int,
    *,
    ratio: int,
    dcp: int,
    interleave: int,
    rank: int,
) -> int:
    """Exact O(1) count of store-on-completion groups j in [j_lo, j_hi) owned by DCP rank.

    Compressed group j closes at raw token t_j = (j + 1) * ratio - 1 and belongs to
    rank floor(t_j / interleave) % dcp. Handles both interleave % ratio == 0 and
    non-divisible interleave % ratio != 0 identically without flooring interleave // ratio.
    """
    if j_hi <= j_lo or dcp <= 1:
        return max(0, j_hi - j_lo)
    r = max(1, int(ratio))
    d = max(1, int(dcp))
    stride = max(1, int(interleave))
    rk = int(rank) % d
    if stride % r == 0:
        return int(owned_positions(j_lo, j_hi - 1, d, stride // r, rk))
    period_raw = math.lcm(r, d * stride)
    period_groups = period_raw // r
    cycles_per_period = period_raw // (d * stride)

    def _prefix_count(end_j: int) -> int:
        if end_j <= 0:
            return 0
        full_periods, rem_groups = divmod(end_j, period_groups)
        per_period = 0
        rem_count = 0
        for cyc in range(cycles_per_period):
            lo_raw = (cyc * d + rk) * stride
            hi_raw = lo_raw + stride
            g_lo = lo_raw // r
            g_hi = hi_raw // r
            if g_hi > g_lo:
                per_period += g_hi - g_lo
                if rem_groups > g_lo:
                    rem_count += min(rem_groups, g_hi) - g_lo
        return full_periods * per_period + rem_count

    return _prefix_count(j_hi) - _prefix_count(j_lo)


def _sum_owned_compressed_prefix(
    n_groups: int,
    *,
    ratio: int,
    dcp: int,
    interleave: int,
    rank: int,
) -> int:
    """Exact O(period) sum_{g=0}^{n_groups - 1} owned_compressed_group_count(0, g)."""
    if n_groups <= 1:
        return 0
    r = max(1, int(ratio))
    d = max(1, int(dcp))
    stride = max(1, int(interleave))
    period_raw = math.lcm(r, d * stride)
    period = max(1, period_raw // r)
    per_period_owned = owned_compressed_group_count(
        0, period, ratio=r, dcp=d, interleave=stride, rank=rank,
    )
    prefix_table = [0]
    for g in range(1, period):
        prefix_table.append(
            owned_compressed_group_count(0, g, ratio=r, dcp=d, interleave=stride, rank=rank)
        )
    full_periods, rem = divmod(n_groups, period)
    sum_table = sum(prefix_table)
    full_sum = (
        period * per_period_owned * full_periods * (full_periods - 1) // 2
        + full_periods * sum_table
    )
    rem_sum = rem * full_periods * per_period_owned + sum(prefix_table[:rem])
    return full_sum + rem_sum


def causal_owned_compressed_pairs(
    views: Sequence[RequestView],
    *,
    ratio: int,
    dcp: int,
    interleave: int,
    rank: int,
    noncausal: bool = False,
    cand_cap: int = 0,
) -> int:
    """Exact causally visible (query, rank-owned compressed group) pairs respecting query_ranges."""
    r = max(1, int(ratio))
    cap_groups = (int(cand_cap) // r) if cand_cap > 0 else 0
    total = 0
    for v in views:
        ranges = v.query_ranges or ((0, v.q_len),)
        if noncausal:
            q_cnt = sum(e_p - s_p for s_p, e_p in ranges if e_p > s_p)
            vis = owned_compressed_group_count(
                0, completed_rows(v.kv_len, r),
                ratio=r, dcp=dcp, interleave=interleave, rank=rank,
            )
            if cap_groups > 0:
                vis = min(vis, cap_groups)
            total += q_cnt * vis
            continue
        for s_p, e_p in ranges:
            if e_p <= s_p:
                continue
            lo_t = int(v.context) + int(s_p) + 1
            hi_t = int(v.context) + int(e_p)
            g_lo = lo_t // r
            g_hi = hi_t // r
            if g_lo == g_hi:
                vis = owned_compressed_group_count(
                    0, g_lo, ratio=r, dcp=dcp, interleave=interleave, rank=rank,
                )
                if cap_groups > 0:
                    vis = min(vis, cap_groups)
                total += (hi_t - lo_t + 1) * vis
                continue
            first_cnt = (g_lo + 1) * r - lo_t
            last_cnt = hi_t - g_hi * r + 1
            vis_first = owned_compressed_group_count(
                0, g_lo, ratio=r, dcp=dcp, interleave=interleave, rank=rank,
            )
            vis_last = owned_compressed_group_count(
                0, g_hi, ratio=r, dcp=dcp, interleave=interleave, rank=rank,
            )
            if cap_groups > 0:
                vis_first = min(vis_first, cap_groups)
                vis_last = min(vis_last, cap_groups)
            total += first_cnt * vis_first + last_cnt * vis_last
            if g_hi > g_lo + 1:
                if cap_groups > 0 and vis_last >= cap_groups:
                    for g in range(g_lo + 1, g_hi):
                        vis_g = owned_compressed_group_count(
                            0, g, ratio=r, dcp=dcp, interleave=interleave, rank=rank,
                        )
                        total += r * min(vis_g, cap_groups)
                else:
                    mid = (
                        _sum_owned_compressed_prefix(
                            g_hi, ratio=r, dcp=dcp, interleave=interleave, rank=rank,
                        )
                        - _sum_owned_compressed_prefix(
                            g_lo + 1, ratio=r, dcp=dcp, interleave=interleave, rank=rank,
                        )
                    )
                    total += r * mid
    return total


def _qsa_pack_read_groups(views: Sequence[RequestView], *, idx_ratio: int, sel_topk: int) -> int:
    """Exact group IDs loaded by _pack_qsa_group_indices_kernel across live query rows."""
    ratio = max(1, int(idx_ratio))
    total = 0
    for v in views:
        if v.padding or int(v.q_len) <= 0:
            continue
        seq_cap = min(sel_topk, int(v.kv_len) // ratio)
        if seq_cap <= 0:
            continue
        for s_p, e_p in (v.query_ranges or ((0, int(v.q_len)),)):
            if e_p <= s_p:
                continue
            lo_pos = int(v.context) + int(s_p)
            hi_pos = int(v.context) + int(e_p)
            sat_pos = seq_cap * ratio - 1
            ramp_hi = min(hi_pos, max(lo_pos, sat_pos))
            if ramp_hi > lo_pos:
                total += _floor_sum(ramp_hi - lo_pos, ratio, 1, lo_pos + 1)
            if hi_pos > ramp_hi:
                total += (hi_pos - ramp_hi) * seq_cap
    return total


def _region_csa_reload_rows(views: Sequence[RequestView], *, idx_ratio: int, sel_topk: int) -> tuple[int, int]:
    """Return (max_regions_per_token, sum_reload_rows_above_topk) for Step-5 region CSA."""
    ratio = max(1, int(idx_ratio))
    max_regions = 0
    reload_rows = 0
    threshold_pos = (sel_topk + 1) * ratio
    for v in views:
        if v.padding or int(v.q_len) <= 0:
            continue
        for s_p, e_p in (v.query_ranges or ((0, int(v.q_len)),)):
            if e_p <= s_p:
                continue
            lo_pos = int(v.context) + int(s_p)
            hi_pos = int(v.context) + int(e_p)
            max_regions = max(max_regions, (hi_pos - 1) // ratio)
            sel_lo = max(lo_pos, threshold_pos)
            if hi_pos > sel_lo:
                reload_rows += _floor_sum(hi_pos - sel_lo, ratio, 1, sel_lo)
    return max_regions, reload_rows


def _index_view_work(
    model: ModelSpec, plan: LayerPlan, views: Sequence[RequestView], idx_ratio: int, valid: int, block_size: int, *,
    local_idx_kv_heads: int = 1, parallel: ParallelSpec | None = None, eff_dcp: int = 1, tp: int = 1,
    runtime: Software | None = None, region_dtype: str | None = None, region_scale_dtype: str | None = None,
) -> tuple[float, int, int, int, list[int], list[int], int, list[int]]:
    cost = index_selection_cost(
        model, plan, Slot.of(max((v.kv_len for v in views), default=0))
    )
    idx_dim = max(1, int(plan.index_dim or DEFAULT_INDEX_DIM))
    if _is_region_csa_indexer(plan):
        if region_dtype is None or region_scale_dtype is None:
            raise ModelingError("region_csa_precision_required")
        scale_dt = region_scale_dtype.strip().lower()
        scale_b = float(dtype_bytes(scale_dt)) if scale_dt not in {"", "none"} else 0.0
        row_bytes_per_head = float(idx_dim) * float(dtype_bytes(region_dtype)) + scale_b
    else:
        row_bytes_per_head = cost.index_row_bytes or index_row_bytes(model, plan.index_dim)
    row_bytes = row_bytes_per_head * max(1, int(local_idx_kv_heads))
    raw_idx_heads = max(1, int(plan.index_heads or 1))
    idx_heads = (
        local_kv_heads(raw_idx_heads, max(1, int(tp)))
        if _is_block_msa_indexer(plan)
        else raw_idx_heads
    )
    cand_cap = (
        plan.candidate_topk_blocks * plan.candidate_block_size
        if plan.candidate_filter
        else 0
    )
    new_rows_by_view = [
        sum(
            completed_rows(v.context + e_p, idx_ratio)
            - completed_rows(v.context + s_p, idx_ratio)
            for s_p, e_p in (v.query_ranges or ((0, v.q_len),))
            if e_p > s_p
        )
        if idx_ratio > 1
        else int(v.q_len)
        for v in views
    ]
    cp_stride = cp_interleave(Slot.of(runtime) if runtime is not None else EMPTY_SLOT) if runtime is not None else block_size
    if eff_dcp > 1 and parallel is not None and any(new_rows_by_view):
        new_idx_rows = max(
            sum(
                sum(
                    owned_compressed_group_count(
                        completed_rows(v.context + s_p, idx_ratio),
                        completed_rows(v.context + e_p, idx_ratio),
                        ratio=idx_ratio, dcp=eff_dcp, interleave=cp_stride, rank=rk,
                    )
                    for s_p, e_p in (v.query_ranges or ((0, v.q_len),))
                    if e_p > s_p
                )
                for v in views
            )
            for rk in range(eff_dcp)
        )
    else:
        new_idx_rows = sum(new_rows_by_view) if idx_ratio > 1 else valid
    rows_by_view: list[int] = []
    shared_idx_by_view: list[int] = []
    pairs_by_view: list[int] = []
    is_region = _is_region_csa_indexer(plan)
    for v in views:
        v_ranges = v.query_ranges or ((0, v.q_len),)
        if is_region:
            v_scored = int(
                sum(
                    _floor_sum(e_p - s_p, idx_ratio, 1, int(v.context) + s_p)
                    for s_p, e_p in v_ranges
                    if e_p > s_p
                )
            )
        else:
            v_scored = int(
                sum(
                    _long_selected_pairs(
                        e_p - s_p,
                        v.context + s_p,
                        idx_ratio,
                        cand_cap,
                        noncausal=bool(plan.noncausal_attention),
                        kv_len=Slot.of(v.kv_len),
                    )
                    for s_p, e_p in v_ranges
                    if e_p > s_p
                )
            )
        raw_pref = max(
            0, min(int(v.prefix_tokens or 0), int(v.context))
        )
        p_raw = (raw_pref // block_size) * block_size
        pref_groups = completed_rows(p_raw, idx_ratio)
        if eff_dcp > 1 and cp_stride % idx_ratio != 0:
            total_groups = completed_rows(v.kv_len, idx_ratio)
            physical_rows = max(
                owned_compressed_group_count(
                    0, total_groups, ratio=idx_ratio, dcp=eff_dcp, interleave=cp_stride, rank=rk,
                )
                for rk in range(eff_dcp)
            )
            owned_shared = max(
                owned_compressed_group_count(
                    0, pref_groups, ratio=idx_ratio, dcp=eff_dcp, interleave=cp_stride, rank=rk,
                )
                for rk in range(eff_dcp)
            )
        else:
            physical_rows, _ = index_key_window(
                visible_parts(v),
                noncausal=bool(plan.noncausal_attention),
                kv_len=v.kv_len,
                cp=eff_dcp,
                interleave=cp_stride,
                compression=idx_ratio,
            )
            owned_shared = (
                max(
                    owned_compressed_group_count(
                        0, pref_groups, ratio=idx_ratio, dcp=eff_dcp, interleave=cp_stride, rank=rk,
                    )
                    for rk in range(eff_dcp)
                )
                if eff_dcp > 1 else pref_groups
            )
        pairs_by_view.append(v_scored)
        rows_by_view.append(physical_rows)
        shared_idx_by_view.append(min(physical_rows, owned_shared))
    if eff_dcp > 1 and parallel is not None:
        scored_rows = max(
            causal_owned_compressed_pairs(
                views, ratio=idx_ratio, dcp=eff_dcp, interleave=cp_stride,
                rank=rk, noncausal=bool(plan.noncausal_attention), cand_cap=cand_cap,
            )
            for rk in range(eff_dcp)
        )
    else:
        scored_rows = sum(pairs_by_view)
    return (
        row_bytes, idx_heads, idx_dim, new_idx_rows, rows_by_view,
        shared_idx_by_view, scored_rows, pairs_by_view,
    )


DEFAULT_INDEX_DIM: int = 64


_is_block_msa_indexer = is_block_msa_indexer


_is_region_csa_indexer = is_region_csa_indexer


_is_qsa_pooled_indexer = is_qsa_pooled_indexer
