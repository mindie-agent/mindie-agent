# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compute per-request latent attention and cache geometry."""
from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, NotRequired, TypedDict

from mindie_agent.sim.catalog.attention_common import _causal_pairs, min_positive
from mindie_agent.sim.catalog.cache import completed_rows
from mindie_agent.sim.catalog.context_parallel import (
    SparseDcpSequence,
    dsa_cp_token_ranges,
    owned_positions,
    round_sparse_dcp_counts,
    round_sparse_dcp_matrix,
    sparse_dcp_capacities,
    sparse_dcp_sequence_for_total,
    split_causal_pairs,
    split_pcp_pairs,
    split_sparse_dcp_batch,
    split_sparse_dcp_batch_per_sequence,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.mla_indexer_geometry import (
    _compressed_causal_pairs_by_rank,
    _owned_completed_rows_for_rank,
    selected_pairs,
    visible_parts,
)
from mindie_agent.sim.schema.common import ModelingError

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.frontend.mla_epilog_builders import SharedSelectionRef
    from mindie_agent.sim.prediction.frontend.sparse_attention_geometry import (
        SparseAttentionTraffic,
    )
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
    from mindie_agent.sim.schema.workload import RequestView

FOLDED_INDEX_GROUP_ROWS = 8


FOLDED_INDEX_RECORD_BYTES = 544


DEFAULT_BLOCK_SIZE = 128


FP32_BYTES = 4


BF16_BYTES = 2


INT32_BYTES = 4


MIN_LOG_TOPK = 2


EMPTY_INDEX_ROWS = 0


MIN_INDEX_FACTOR = 1


BF16_INDEXER_NATIVE_KIND = "npu_lightning_indexer"


class _SparseDcpSpec(TypedDict):
    pairs_seq: SparseDcpSequence
    sweeps_seq: SparseDcpSequence
    pairs_total: float
    sweeps_total: int
    win_pairs: tuple[float, ...]
    win_sweeps: tuple[int, ...]
    completion_rebalance: bool
    comp_rows_wc: tuple[int, ...]
    eff_q: int
    n_tiles: int


_QueryParts = tuple[tuple[int, int], ...]
_SelectionValue = int | str | tuple[str, ...] | dict[str, int | str | _QueryParts]
_SelectionMetadata = tuple[tuple[str, _SelectionValue], ...]


class _AttentionViewRecord(TypedDict):
    view: RequestView
    parts: _QueryParts
    query: int
    eff_q: int
    pairs: float
    sweeps: int
    v_pairs: list[float]
    v_sweeps: list[int]
    v_shared: list[int]
    v_rows: list[int]
    selection_reads: int
    selection_metadata: _SelectionMetadata
    sparse_dcp_spec: NotRequired[_SparseDcpSpec]


def stack_compressor_kind(model: ModelSpec, plan: LayerPlan) -> str:
    """Compressor variant of the window-compressed cache stack this layer uses.

    V4.1's leading sliding-window-only layers declare no compressor of their
    own, yet they belong to the same cache/attention family as the compressing
    layers, so the stack variant is resolved once per model.
    """
    if plan.compress_ratio and plan.compressor_kind:
        return plan.compressor_kind
    kinds = {other.compressor_kind for other in model.layer_plans
             if other.attention == "mla" and other.cache_kind == "window_compressed"
             and other.compress_ratio and other.compressor_kind}
    return next(iter(kinds)) if len(kinds) == 1 else ""


def owned_completed_rows(view: RequestView, ratio: int) -> int:
    """Compression groups completed inside the rank's owned query intervals."""
    context = max(0, int(view.context or 0))
    ranges = tuple(view.query_ranges or ())
    if not ranges:
        return (completed_rows(context + int(view.q_len), ratio)
                - completed_rows(context, ratio))
    return sum(
        completed_rows(context + end, ratio) - completed_rows(context + start, ratio)
        for start, end in ranges if int(end) > int(start))


def view_causal_pairs(view: RequestView, query: int, context: int, window: int) -> float:
    ranges = view.query_ranges if view.phase == "prefill" else ()
    if not ranges:
        return _causal_pairs(query, context, window)
    counted = sum(
        _causal_pairs(end - start, context + start, window)
        for start, end in ranges if end > start
    )
    catalog = sum(
        split_pcp_pairs(end - start, context + start, 1,
                        window=max(0, int(window))).total
        for start, end in ranges if end > start
    )
    if counted != catalog:
        raise ModelingError(f"pcp_query_range_pairs_diverged:{counted}!={catalog}")
    return counted


def _view_noncausal_window_q(view: RequestView, eff_q: int) -> int:
    """Global block query count governing a noncausal SWA window under PCP splitting."""
    return max(int(eff_q), int(view.global_q_len or 0))


def window_tile_rows(
    plan: LayerPlan, context: int, query: int, start: int, query_tile: int, kv_len: int,
    *, global_q: int | None = None,
) -> int:
    """Distinct KV rows one tile reads from the first query's window.

    For causal attention, a tile can contain several queries whose sliding
    windows overlap, so the span runs from the first query's window start
    through the last query's end. For noncausal sliding-window attention
    (upstream ``dsa_v41.py:1523,1684``: ``min(seq_lens, query_lens + window)``),
    every query attends to the trailing context window plus the whole current
    query/draft block (preserving global block width under PCP query splits).
    """
    hi = int(kv_len) if plan.noncausal_attention else context + min(
        query, start + query_tile)
    if plan.window <= 0:
        return hi
    if plan.noncausal_attention:
        span_q = query if global_q is None else max(int(query), int(global_q))
        return min(hi, plan.window + span_q)
    low = max(0, context + start + 1 - plan.window)
    return max(0, hi - low)


def kv_sweeps(
    parts: Sequence[tuple[int, int]], plan: LayerPlan, view: RequestView, query_tile: int,
    *, dense: bool, topk: bool,
) -> int:
    """Tile sweeps. Each span's horizon is ``context_before_span + tile_end``."""
    sweeps = 0
    long_cap = plan.index_topk if topk else view.kv_len
    dense_cap = min_positive(plan.window, plan.index_topk if topk else 0)
    view_global_q = int(view.global_q_len or 0) or None
    for query, context in parts:
        for start in range(0, query, query_tile):
            horizon = (view.kv_len if plan.noncausal_attention
                       else context + min(query, start + query_tile))
            if dense:
                if dense_cap <= 0:
                    sweeps += horizon
                elif plan.window > 0 and dense_cap == plan.window:
                    sweeps += window_tile_rows(
                        plan, context, query, start, query_tile, view.kv_len,
                        global_q=view_global_q)
                else:
                    sweeps += min(horizon, dense_cap)
            else:
                window_rows = (window_tile_rows(
                    plan, context, query, start, query_tile, view.kv_len,
                    global_q=view_global_q)
                    if plan.window else 0)
                sweeps += window_rows + min(
                    completed_rows(horizon, plan.compress_ratio), long_cap)
    return sweeps


def sparse_over_parts(
    parts: Sequence[tuple[int, int]], plan: LayerPlan, query_tile: int, *, dense: bool,
    kv_len: int | None = None, topk: int | None = None,
) -> SparseAttentionTraffic:
    from mindie_agent.sim.prediction.frontend.sparse_attention_geometry import (
        SparseAttentionTraffic,
        sparse_attention_traffic,
    )
    cap = plan.index_topk if topk is None else int(topk)
    gather = 0
    window = 0
    reads = 0
    for query, context in parts:
        traffic: SparseAttentionTraffic = sparse_attention_traffic(
            query, context, cap,
            compression_ratio=1 if dense else plan.compress_ratio,
            window=0 if dense else plan.window,
            query_tile=query_tile, index_pool_size=plan.index_kpool,
            index_pool_tail=plan.index_kpool_always_select_tail,
            noncausal=bool(plan.noncausal_attention), kv_len=kv_len)
        gather += traffic.gather_rows
        window += traffic.window_sweep_rows
        reads += traffic.index_read_bytes
    return SparseAttentionTraffic(gather, window, reads)


def _dense_window_tile_spans(
    parts: Sequence[tuple[int, int]], view: RequestView, plan: LayerPlan, query_tile: int,
) -> Iterator[tuple[int, int]]:
    """Yield ``(lo, hi)`` visible KV intervals for each dense query tile."""
    view_global_q = int(view.global_q_len or 0)
    for q_part, c_part in parts:
        span_q = max(q_part, view_global_q)
        for start in range(0, q_part, query_tile):
            hi = (view.kv_len if plan.noncausal_attention
                  else c_part + min(q_part, start + query_tile))
            lo = (
                (max(0, hi - (plan.window + span_q)) if plan.noncausal_attention
                 else max(0, c_part + start + 1 - plan.window))
                if plan.window > 0 else 0
            )
            yield lo, hi


def _merge_intervals(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Exact disjoint sorted union of half-open ``[lo, hi)`` intervals."""
    ordered = sorted((int(lo), int(hi)) for lo, hi in spans if int(hi) > int(lo))
    if not ordered:
        return []
    merged = [ordered[0]]
    for lo, hi in ordered[1:]:
        prev_lo, prev_hi = merged[-1]
        if lo <= prev_hi:
            merged[-1] = (prev_lo, max(prev_hi, hi))
        else:
            merged.append((lo, hi))
    return merged


def _visible_parts(view: RequestView) -> _QueryParts:
    parts: _QueryParts = visible_parts(view)
    return parts


def _causal_horizon(
    parts: Sequence[tuple[int, int]], view: RequestView, plan: LayerPlan,
) -> int:
    """Maximum KV position visible across this rank's owned query parts."""
    if not parts:
        return 0
    if plan.noncausal_attention:
        return int(view.kv_len)
    return max(
        (int(c_part) + int(q_part) for q_part, c_part in parts),
        default=0,
    )


def _window_unique_rows(
    win_spans: list[tuple[int, int]], view: RequestView, plan: LayerPlan, eff_cp: int, interleave: int,
) -> list[int]:
    """Unique rank-owned KV rows bounded by exact union of sliding-window spans."""
    if plan.window > 0 and win_spans:
        merged = _merge_intervals(win_spans)
        if eff_cp > 1:
            return [
                sum(owned_positions(lo, hi - 1, eff_cp, interleave, rank)
                    for lo, hi in merged)
                for rank in range(eff_cp)
            ]
        return [sum(hi - lo for lo, hi in merged)]
    parts = _visible_parts(view)
    horizon = min(int(view.kv_len), _causal_horizon(parts, view, plan))
    if horizon <= 0:
        return [0] * eff_cp
    if eff_cp > 1:
        return [owned_positions(0, horizon - 1, eff_cp, interleave, rank)
                for rank in range(eff_cp)]
    return [horizon]


def _noncausal_window_rank_pairs(
    eff_q: int, kv_len: int, window: int, eff_cp: int, interleave: int,
    *, window_q: int | None = None,
) -> list[float]:
    """Exact rank-owned noncausal SWA pairs conserving ``eff_q * min(kv_len, window + window_q)``."""
    if eff_q <= 0 or kv_len <= 0:
        return [0.0] * eff_cp
    span_q = int(eff_q) if window_q is None else max(int(eff_q), int(window_q))
    lo = max(0, kv_len - (window + span_q)) if window > 0 else 0
    hi = kv_len - 1
    if hi < lo:
        return [0.0] * eff_cp
    return [
        float(eff_q * owned_positions(lo, hi, eff_cp, interleave, rank))
        for rank in range(eff_cp)
    ]


def _sparse_window_partition(
    parts: Sequence[tuple[int, int]], view: RequestView, plan: LayerPlan, query_tile: int,
    eff_cp: int, interleave: int,
) -> tuple[list[float], list[int]]:
    """Exact per-rank dense-window pairs and sweeps for window_compressed sparse layers."""
    if plan.cache_kind == "dense" or plan.window <= 0:
        return [0.0] * eff_cp, [0] * eff_cp
    if plan.noncausal_attention:
        eff_q_parts = sum(q_part for q_part, _ in parts)
        win_pairs = _noncausal_window_rank_pairs(
            eff_q_parts, view.kv_len, plan.window, eff_cp, interleave,
            window_q=_view_noncausal_window_q(view, eff_q_parts),
        )
    else:
        win_pairs = [
            sum(split_causal_pairs(
                q_part, c_part, eff_cp, interleave,
                window=plan.window, noncausal=False).per_rank[rank]
                for q_part, c_part in parts)
            for rank in range(eff_cp)
        ]
    win_sweeps = [0] * eff_cp
    for lo, hi in _dense_window_tile_spans(parts, view, plan, query_tile):
        if hi > lo:
            for rank in range(eff_cp):
                win_sweeps[rank] += owned_positions(lo, hi - 1, eff_cp, interleave, rank)
    return win_pairs, win_sweeps


def _rebalance_completion_sparse_split(
    comp_rows: Sequence[int], total_pairs: float, total_sweeps: int, eff_q: int, n_tiles: int,
) -> tuple[list[float], list[int]]:
    """Enforce exact store-on-completion compressed row ownership for sparse pairs/sweeps."""
    total_rows = sum(comp_rows)
    if total_rows <= 0:
        zeros = [0.0] * len(comp_rows)
        return zeros, [0] * len(comp_rows)
    pair_caps = [float(eff_q * rows) for rows in comp_rows]
    sweep_caps = [int(n_tiles * rows) for rows in comp_rows]
    raw_pairs = [
        min(pair_caps[r], float(total_pairs) * (float(comp_rows[r]) / float(total_rows)))
        for r in range(len(comp_rows))
    ]
    raw_sweeps = [
        min(float(sweep_caps[r]), float(total_sweeps) * (float(comp_rows[r]) / float(total_rows)))
        for r in range(len(comp_rows))
    ]
    int_sweeps = round_sparse_dcp_counts(raw_sweeps, int(total_sweeps), Slot.of(sweep_caps))
    return raw_pairs, int_sweeps


def _completed_rows_by_rank(horizon: int, ratio: int, cp: int, interleave: int) -> list[int]:
    rows = []
    for rank in range(cp):
        owned: int = _owned_completed_rows_for_rank(horizon, ratio, cp, interleave, rank)
        rows.append(owned)
    return rows


def _partition_sparse_view(
    view: RequestView, plan: LayerPlan, parts: _QueryParts, eff_q: int, pairs: float, sweeps: int,
    eff_cp: int, query_tile: int, interleave: int, runtime: Software | None,
) -> tuple[list[float], list[int], list[int], list[int], _SparseDcpSpec]:
    """Per-rank sparse Top-K DCP partition for one view plus pooling descriptor."""
    raw_ratio = int(plan.compress_ratio)
    ratio = 1 if plan.cache_kind == "dense" else max(1, raw_ratio)
    max_horizon = _causal_horizon(parts, view, plan)
    always_tail = (
        int(max_horizon) % int(plan.index_kpool)
        if int(plan.index_kpool) > 1 and bool(plan.index_kpool_always_select_tail)
        else 0
    )
    win_pairs, win_sweeps = _sparse_window_partition(
        parts, view, plan, query_tile, eff_cp, interleave)
    sparse_pairs_total = max(0.0, float(pairs) - sum(win_pairs))
    sparse_sweeps_total = max(0, int(sweeps) - sum(win_sweeps))
    pairs_seq = sparse_dcp_sequence_for_total(
        max_horizon, sparse_pairs_total, eff_q,
        compress_ratio=ratio, always_select_tail=always_tail)
    sweeps_seq = sparse_dcp_sequence_for_total(
        max_horizon, sparse_sweeps_total, eff_q,
        compress_ratio=ratio, always_select_tail=always_tail)
    p_split = split_sparse_dcp_batch((pairs_seq,), eff_cp, interleave, runtime=Slot.of(runtime) if runtime is not None else EMPTY_SLOT, unit="pairs")
    s_split = split_sparse_dcp_batch((sweeps_seq,), eff_cp, interleave, runtime=Slot.of(runtime) if runtime is not None else EMPTY_SLOT, unit="sweeps")
    s_caps = sparse_dcp_capacities(sweeps_seq, eff_cp, interleave)
    s_ints = round_sparse_dcp_counts(s_split.per_rank, sparse_sweeps_total, Slot.of(s_caps))
    completion_rebalance = False
    comp_rows_wc = [0] * eff_cp
    n_tiles = sum(
        max(1, math.ceil(int(q_part) / max(1, int(query_tile))))
        for q_part, _ in parts if int(q_part) > 0
    )
    if plan.cache_kind == "window_compressed":
        win_spans_wc = [
            (lo, hi) for lo, hi in _dense_window_tile_spans(parts, view, plan, query_tile)
            if hi > lo
        ] if plan.window else []
        win_rows_wc = (
            _window_unique_rows(win_spans_wc, view, plan, eff_cp, interleave)
            if win_spans_wc else [0] * eff_cp
        )
        if raw_ratio > 0:
            comp_rows_wc = _completed_rows_by_rank(max_horizon, raw_ratio, eff_cp, interleave)
        v_rows = [win_rows_wc[r] + comp_rows_wc[r] for r in range(eff_cp)]
        if raw_ratio > 1 and eff_cp > 1 and (interleave % raw_ratio != 0 or any(c == 0 for c in comp_rows_wc)):
            completion_rebalance = True
            p_per_rank, s_ints = _rebalance_completion_sparse_split(
                comp_rows_wc, sparse_pairs_total, sparse_sweeps_total, eff_q, n_tiles,
            )
            v_pairs = [win_pairs[r] + p_per_rank[r] for r in range(eff_cp)]
        else:
            v_pairs = [win_pairs[r] + p_split.per_rank[r] for r in range(eff_cp)]
    else:
        v_rows = (
            [owned_positions(0, max_horizon - 1, eff_cp, interleave, rank) for rank in range(eff_cp)]
            if max_horizon > 0 else [0] * eff_cp
        )
        v_pairs = [win_pairs[r] + p_split.per_rank[r] for r in range(eff_cp)]
    v_sweeps = [win_sweeps[r] + s_ints[r] for r in range(eff_cp)]
    v_shared = [0] * eff_cp
    spec: _SparseDcpSpec = {
        "pairs_seq": pairs_seq,
        "sweeps_seq": sweeps_seq,
        "pairs_total": sparse_pairs_total,
        "sweeps_total": sparse_sweeps_total,
        "win_pairs": tuple(win_pairs),
        "win_sweeps": tuple(win_sweeps),
        "completion_rebalance": completion_rebalance,
        "comp_rows_wc": tuple(comp_rows_wc),
        "eff_q": int(eff_q),
        "n_tiles": int(n_tiles),
    }
    return v_pairs, v_sweeps, v_shared, v_rows, spec


def pool_sparse_view_records(
    view_records: list[_AttentionViewRecord], eff_cp: int, interleave: int,
    runtime: Software | None = None,
) -> None:
    """Apply batch-level variance pooling across sparse DCP view records in place."""
    if eff_cp <= 1 or not view_records:
        return
    sparse_indices = [
        idx for idx, rec in enumerate(view_records) if rec.get("sparse_dcp_spec") is not None
    ]
    if not sparse_indices:
        return
    specs = [view_records[idx]["sparse_dcp_spec"] for idx in sparse_indices]
    pairs_seqs: list[SparseDcpSequence] = [spec["pairs_seq"] for spec in specs]
    sweeps_seqs: list[SparseDcpSequence] = [spec["sweeps_seq"] for spec in specs]
    _, pairs_per_seq = split_sparse_dcp_batch_per_sequence(
        pairs_seqs, eff_cp, interleave, runtime=Slot.of(runtime) if runtime is not None else EMPTY_SLOT, unit="pairs")
    _, sweeps_per_seq = split_sparse_dcp_batch_per_sequence(
        sweeps_seqs, eff_cp, interleave, runtime=Slot.of(runtime) if runtime is not None else EMPTY_SLOT, unit="sweeps")
    seq_totals = [int(spec["sweeps_total"]) for spec in specs]
    seq_caps = [sparse_dcp_capacities(seq, eff_cp, interleave) for seq in sweeps_seqs]
    sweeps_matrix = round_sparse_dcp_matrix(sweeps_per_seq, seq_totals, seq_caps)
    for pos, rec_idx in enumerate(sparse_indices):
        spec = specs[pos]
        win_p = spec["win_pairs"]
        win_s = spec["win_sweeps"]
        if spec.get("completion_rebalance"):
            re_p, re_s = _rebalance_completion_sparse_split(
                spec["comp_rows_wc"], spec["pairs_total"], spec["sweeps_total"],
                spec["eff_q"], spec["n_tiles"],
            )
            view_records[rec_idx]["v_pairs"] = [win_p[r] + re_p[r] for r in range(eff_cp)]
            view_records[rec_idx]["v_sweeps"] = [win_s[r] + re_s[r] for r in range(eff_cp)]
        else:
            view_records[rec_idx]["v_pairs"] = [win_p[r] + pairs_per_seq[pos][r] for r in range(eff_cp)]
            view_records[rec_idx]["v_sweeps"] = [win_s[r] + sweeps_matrix[pos][r] for r in range(eff_cp)]


def _partition_unindexed_window_compressed_view(
    view: RequestView, plan: LayerPlan, parts: _QueryParts, eff_q: int, pairs: float,
    eff_cp: int, query_tile: int, interleave: int,
) -> tuple[list[float], list[int], list[int], list[int]]:
    """Exact rank-owned window + store-on-completion compressed rows for unindexed CP>1."""
    win_pairs, win_sweeps = _sparse_window_partition(
        parts, view, plan, query_tile, eff_cp, interleave)
    raw_ratio = int(plan.compress_ratio)
    win_spans_wc = [
        (lo, hi) for lo, hi in _dense_window_tile_spans(parts, view, plan, query_tile)
        if hi > lo
    ] if plan.window else []
    win_rows_wc = (
        _window_unique_rows(win_spans_wc, view, plan, eff_cp, interleave)
        if win_spans_wc else [0] * eff_cp
    )
    comp_sweeps = [0] * eff_cp
    if raw_ratio > 0:
        for q_part, c_part in parts:
            for start in range(0, q_part, query_tile):
                horizon = (view.kv_len if plan.noncausal_attention
                           else c_part + min(q_part, start + query_tile))
                for rank in range(eff_cp):
                    owned: int = _owned_completed_rows_for_rank(
                        horizon, raw_ratio, eff_cp, interleave, rank,
                    )
                    comp_sweeps[rank] += owned
        max_horizon = _causal_horizon(parts, view, plan)
        comp_rows = _completed_rows_by_rank(max_horizon, raw_ratio, eff_cp, interleave)
    else:
        comp_rows = [0] * eff_cp
    comp_pairs: list[float]
    if plan.noncausal_attention:
        comp_pairs = [float(eff_q * comp_rows[r]) for r in range(eff_cp)]
    elif raw_ratio > 0:
        comp_pairs = _compressed_causal_pairs_by_rank(parts, raw_ratio, eff_cp, interleave)
    else:
        comp_pairs = [0.0] * eff_cp
    v_pairs = [win_pairs[r] + comp_pairs[r] for r in range(eff_cp)]
    v_sweeps = [win_sweeps[r] + comp_sweeps[r] for r in range(eff_cp)]
    v_rows = [win_rows_wc[r] + comp_rows[r] for r in range(eff_cp)]
    return v_pairs, v_sweeps, [0] * eff_cp, v_rows


def _single_rank_view_rows(
    view: RequestView, plan: LayerPlan, parts: _QueryParts, dense_unindexed: bool,
    win_spans_single: list[tuple[int, int]], eff_cp: int, query_tile: int, interleave: int,
) -> list[int]:
    """Unique row counts for the single-CP or fallback branch."""
    if not parts:
        return [0] * eff_cp
    if dense_unindexed:
        return _window_unique_rows(win_spans_single, view, plan, eff_cp, interleave)
    if plan.cache_kind == "window_compressed":
        win_spans_wc1 = [
            (lo, hi) for lo, hi in _dense_window_tile_spans(parts, view, plan, query_tile)
            if hi > lo
        ] if plan.window else []
        win_u1 = (
            _window_unique_rows(win_spans_wc1, view, plan, eff_cp, interleave)
            if win_spans_wc1 else [0] * eff_cp
        )
        max_horizon = _causal_horizon(parts, view, plan)
        comp_u1 = completed_rows(max_horizon, plan.compress_ratio)
        return [win_u1[r] + comp_u1 for r in range(eff_cp)]
    return [math.ceil(view.kv_len / eff_cp)] * eff_cp


def attention_view_record(
    view: RequestView, *, plan: LayerPlan, model: ModelSpec, quant: QuantSpec, query_tile: int,
    eff_cp: int, block: int, interleave: int, tp: int, dsa: bool, topk_present: bool,
    heads: int, latent_dim: int, shared_selection: SharedSelectionRef | None = None,
    runtime: Software | None = None, dsa_rank: int | None = None,
    dsa_batch_tokens: int | None = None, dsa_token_offset: int = 0,
) -> _AttentionViewRecord:
    """Per-view logical pairs, owned sweeps and batch row vectors.

    [Cohesive-Pipeline] Single-pass per-view MLA/DSA context-parallel sweep geometry assembly.
    """
    context, query = view.context, view.q_len
    parts = (
        dsa_cp_prefill_parts(
            view, tp, rank=dsa_rank,
            batch_tokens=dsa_batch_tokens, token_offset=dsa_token_offset,
        )
        if dsa else _visible_parts(view)
    )
    eff_q = (sum(q_part for q_part, _ in parts)
             if dsa and view.phase == "prefill" else query)
    selected_rows: float | None = None
    if shared_selection is not None:
        selected_rows = shared_selection.rows_for(view.request_id)
    window_q = _view_noncausal_window_q(view, eff_q)
    dense_cap = min_positive(plan.window, plan.index_topk if topk_present else 0)
    pairs: float
    if plan.cache_kind == "dense":
        if topk_present:
            pairs = selected_pairs(
                parts, 1, dense_cap,
                noncausal=bool(plan.noncausal_attention), kv_len=view.kv_len)
        elif plan.noncausal_attention:
            vis_kv = (min(view.kv_len, plan.window + window_q)
                      if plan.window > 0 else view.kv_len)
            pairs = float(eff_q * vis_kv)
        elif dsa and view.phase == "prefill":
            pairs = sum(_causal_pairs(q_part, c_part, plan.window)
                        for q_part, c_part in parts)
        else:
            pairs = view_causal_pairs(view, query, context, plan.window)
        sweeps = kv_sweeps(parts, plan, view, query_tile, dense=True,
                           topk=bool(topk_present))
    else:
        if plan.noncausal_attention:
            long_cap = plan.index_topk if topk_present else view.kv_len
            pairs = float(eff_q * (
                (min(view.kv_len, plan.window + window_q) if plan.window else 0)
                + min(completed_rows(view.kv_len, plan.compress_ratio), long_cap)
            ))
        else:
            win_p = (
                sum(_causal_pairs(q_part, c_part, plan.window)
                    for q_part, c_part in parts)
                if dsa and view.phase == "prefill"
                else view_causal_pairs(view, query, context, plan.window)
            ) if plan.window else 0.0
            comp_pairs: float = selected_pairs(
                parts, plan.compress_ratio, plan.index_topk if topk_present else 0,
                noncausal=bool(plan.noncausal_attention), kv_len=view.kv_len)
            pairs = win_p + comp_pairs
        sweeps = kv_sweeps(parts, plan, view, query_tile, dense=False,
                           topk=bool(topk_present))
    selection_reads = 0
    selection_metadata: _SelectionMetadata = ()
    if topk_present:
        traffic = sparse_over_parts(
            parts, plan, query_tile, dense=plan.cache_kind == "dense",
            kv_len=view.kv_len,
            topk=dense_cap if plan.cache_kind == "dense" else plan.index_topk)
        if selected_rows is not None:
            # A shared MTP selection belongs to its producer: every later
            # proposal step reads the same INT32 rows and attends the same
            # selected tokens, regardless of its wider verification batch.
            gathered = traffic.gather_rows
            fixed = max(0, int(selected_rows))
            traffic = replace(
                traffic, gather_rows=fixed,
                index_read_bytes=int(fixed * INT32_BYTES))
            if plan.index_kpool <= 1:
                pairs = float(pairs) + float(fixed - gathered)
        if plan.index_kpool > 1:
            total_pool_rows: int = traffic.total_cache_rows
            pairs = float(total_pool_rows)
        sweeps = traffic.total_cache_rows
        selection_reads = traffic.index_read_bytes
        fields: dict[str, _SelectionValue] = traffic.metadata()
        selection_metadata = tuple(fields.items()) + (
            ("program_kind", "indexed_attention"),
            ("indexed_attention_geometry", {
                "query": eff_q, "context": context, "topk": plan.index_topk,
                **({"sequences": parts} if parts != ((eff_q, context),) else {}),
                "compression_ratio": (1 if plan.cache_kind == "dense"
                                      else plan.compress_ratio),
                "window": 0 if plan.cache_kind == "dense" else plan.window,
                "heads": heads, "latent": latent_dim,
                "rope": plan.qk_rope_head_dim, "cp": eff_cp,
                "query_dtype": model.activation_dtype,
                "cache_dtype": quant.kv_dtype,
                **({"index_pool_size": plan.index_kpool,
                    "index_pool_tail": plan.index_kpool_always_select_tail}
                   if plan.index_kpool > 1 else {}),
            }),
        )
    shared = 0
    raw_pref = max(0, min(
        int(view.prefix_tokens or 0), int(context)))
    aligned_pref = (raw_pref // block) * block
    sparse_dcp_spec = None
    dense_unindexed = plan.cache_kind == "dense" and not topk_present
    if eff_cp > 1 and dense_unindexed:
        if plan.noncausal_attention:
            v_pairs = _noncausal_window_rank_pairs(
                eff_q, view.kv_len, plan.window, eff_cp, interleave,
                window_q=window_q,
            )
        else:
            v_pairs = [
                sum(split_causal_pairs(
                    q_part, c_part, eff_cp, interleave,
                    window=plan.window, noncausal=False).per_rank[rank]
                    for q_part, c_part in parts)
                for rank in range(eff_cp)
            ]
        v_sweeps = [0] * eff_cp
        v_shared = [0] * eff_cp
        win_spans: list[tuple[int, int]] = []
        for lo, hi in _dense_window_tile_spans(parts, view, plan, query_tile):
            if hi > lo:
                win_spans.append((lo, hi))
            sh_hi = min(hi, aligned_pref)
            for rank in range(eff_cp):
                v_sweeps[rank] += owned_positions(lo, hi - 1, eff_cp, interleave, rank)
                if sh_hi > lo:
                    v_shared[rank] += owned_positions(lo, sh_hi - 1, eff_cp, interleave, rank)
        v_rows = _window_unique_rows(win_spans, view, plan, eff_cp, interleave)
    elif eff_cp > 1 and topk_present:
        v_pairs, v_sweeps, v_shared, v_rows, sparse_dcp_spec = _partition_sparse_view(
            view, plan, parts, eff_q, pairs, sweeps, eff_cp, query_tile, interleave, runtime)
    elif eff_cp > 1 and plan.cache_kind == "window_compressed":
        v_pairs, v_sweeps, v_shared, v_rows = _partition_unindexed_window_compressed_view(
            view, plan, parts, eff_q, pairs, eff_cp, query_tile, interleave)
    else:
        v_pairs = [float(pairs) / eff_cp] * eff_cp
        v_sweeps = [math.ceil(sweeps / eff_cp)] * eff_cp
        shared_base = 0
        win_spans_single: list[tuple[int, int]] = []
        if dense_unindexed:
            for lo, hi in _dense_window_tile_spans(parts, view, plan, query_tile):
                if hi > lo:
                    win_spans_single.append((lo, hi))
                sh_hi = min(hi, aligned_pref)
                if sh_hi > lo:
                    shared_base += sh_hi - lo
        shared = math.ceil(shared_base / eff_cp) if eff_cp else shared_base
        v_shared = [shared] * eff_cp
        v_rows = _single_rank_view_rows(
            view, plan, parts, dense_unindexed, win_spans_single, eff_cp, query_tile, interleave)
    record: _AttentionViewRecord = {
        "view": view, "parts": parts, "query": query, "eff_q": eff_q,
        "pairs": float(pairs), "sweeps": sweeps, "v_pairs": v_pairs,
        "v_sweeps": v_sweeps, "v_shared": v_shared, "v_rows": v_rows,
        "selection_reads": selection_reads,
        "selection_metadata": selection_metadata,
    }
    if sparse_dcp_spec is not None:
        record["sparse_dcp_spec"] = sparse_dcp_spec
    return record


def _dsa_cp_batch_span(
    q_len: int, context: int, total_q: int, token_offset: int, tp: int, rank: int,
) -> tuple[tuple[int, int], ...]:
    """Intersect rank's batch-flattened DSA-CP query interval with one request's token slice."""
    g_lo, g_hi, _, _ = dsa_cp_token_ranges(total_q, tp, int(rank) % int(tp))
    live_hi = min(int(g_hi), total_q)
    lo = max(0, int(g_lo) - token_offset)
    hi = min(q_len, live_hi - token_offset)
    if hi <= lo:
        return ()
    return ((hi - lo, context + lo),)


def worst_dsa_cp_rank(views: Sequence[RequestView], tp: int) -> int:
    """Heaviest TP rank across the flattened DSA-CP prefill batch."""
    if tp <= 1:
        return 0
    prefill = [v for v in views if v.phase == "prefill" and int(v.q_len) > 0]
    total_q = sum(int(v.q_len) for v in prefill)
    if total_q <= 0:
        return 0
    best_rank = 0
    best_cost = -1
    for cand in range(tp):
        offset = 0
        cost = 0
        for view in prefill:
            q_len = int(view.q_len)
            for span_q, span_c in _dsa_cp_batch_span(q_len, int(view.context), total_q, offset, tp, cand):
                cost += span_q * span_c + span_q * (span_q + 1) // 2
            offset += q_len
        if cost > best_cost:
            best_cost, best_rank = cost, cand
    return best_rank


def dsa_cp_prefill_parts(
    view: RequestView, tp: int, *, rank: int | None = None, batch_tokens: int | None = None, token_offset: int = 0,
) -> _QueryParts:
    """Rank-exact (or worst-rank) prefill query span under DSA-CP query-token SP."""
    if view.phase != "prefill" or tp <= 1 or view.q_len <= 0:
        return _visible_parts(view)
    q_len = int(view.q_len)
    total_q = q_len if batch_tokens is None else max(q_len, int(batch_tokens))
    offset = max(0, int(token_offset))
    if rank is not None:
        return _dsa_cp_batch_span(q_len, int(view.context), total_q, offset, tp, rank)
    best_parts: tuple[tuple[int, int], ...] = ()
    best_cost = -1
    for cand in range(tp):
        parts = _dsa_cp_batch_span(q_len, int(view.context), total_q, offset, tp, cand)
        if not parts:
            continue
        span_q, span_c = parts[0]
        cost = span_q * span_c + span_q * (span_q + 1) // 2
        if cost > best_cost:
            best_cost, best_parts = cost, parts
    return best_parts
