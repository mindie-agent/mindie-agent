# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Describe GQA cache reads by plane and context-parallel owner."""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mindie_agent.sim.catalog.context_parallel import owned_positions
from mindie_agent.sim.ir.op_domain_contracts import MemoryAccessDeclaration
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.schema.runtime_features import canonical_prefix_cache_key

if TYPE_CHECKING:
    from mindie_agent.sim.catalog.cache_format import CacheFormat
    from mindie_agent.sim.schema.workload import RequestView


def _merge_half_open(intervals: list[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    valid = sorted((lo, hi) for lo, hi in intervals if hi > lo)
    if not valid:
        return ()
    merged: list[tuple[int, int]] = [valid[0]]
    for lo, hi in valid[1:]:
        prev_lo, prev_hi = merged[-1]
        if lo <= prev_hi:
            merged[-1] = (prev_lo, max(prev_hi, hi))
        else:
            merged.append((lo, hi))
    return tuple(merged)


def _cp_owned_span_for_interval(
    lo: int, hi: int, cp: int, interleave: int, rank: int,
) -> tuple[tuple[tuple[int, ...], ...], str, int]:
    """Build exact O(1) half_open or strided CP span for rank's rows in [lo, hi)."""
    if hi <= lo:
        return (), "half_open", 0
    if cp <= 1:
        return ((lo, hi),), "half_open", hi - lo
    chunk = max(1, int(interleave))
    stride = cp * chunk
    c0 = lo // stride
    c1 = (hi - 1) // stride
    quads: list[tuple[int, int, int, int]] = []
    # Check cycle c0 directly; interior cycles c0+1..c1-1 are always full width.
    first_lo = max(lo, c0 * stride + rank * chunk)
    first_hi = min(hi, c0 * stride + (rank + 1) * chunk)
    if first_hi > first_lo:
        quads.append((first_lo, first_hi - first_lo, stride, 1))
    full_start = c0 + 1
    full_end = c1 - 1
    if full_end >= full_start:
        full_count = full_end - full_start + 1
        quads.append((full_start * stride + rank * chunk, chunk, stride, full_count))
    if c1 > c0:
        last_lo = max(lo, c1 * stride + rank * chunk)
        last_hi = min(hi, c1 * stride + (rank + 1) * chunk)
        if last_hi > last_lo:
            quads.append((last_lo, last_hi - last_lo, stride, 1))
    if not quads:
        return (), "half_open", 0
    # Coalesce adjacent full-width chunks when head or tail happens to be full width.
    coalesced: list[tuple[int, int, int, int]] = []
    for start, width, step, count in quads:
        if (coalesced and width == chunk and coalesced[-1][1] == chunk
                and coalesced[-1][2] == stride
                and coalesced[-1][0] + coalesced[-1][3] * stride == start):
            p_start, p_w, p_s, p_c = coalesced[-1]
            coalesced[-1] = (p_start, p_w, p_s, p_c + count)
        else:
            coalesced.append((start, width, step, count))
    total_rows = sum(width * count for _, width, _, count in coalesced)
    if all(count == 1 for _, _, _, count in coalesced):
        return tuple((start, start + width) for start, width, _, _ in coalesced), "half_open", total_rows
    normalized = tuple(
        (start, width, width if count == 1 else step, count)
        for start, width, step, count in coalesced
    )
    return normalized, "start_width_stride_count", total_rows


def _span_for_intervals(
    intervals: tuple[tuple[int, int], ...], cp: int, interleave: int, rank: int,
) -> tuple[tuple[tuple[int, ...], ...], str, int]:
    """Project merged historical intervals onto physical rank-local rows and span."""
    if not intervals:
        return (), "half_open", 0
    if cp <= 1:
        return intervals, "half_open", sum(hi - lo for lo, hi in intervals)
    parts: list[tuple[str, tuple[tuple[int, ...], ...]]] = []
    strided = False
    total_rows = 0
    for lo, hi in intervals:
        seg, fmt, rows = _cp_owned_span_for_interval(lo, hi, cp, interleave, rank)
        if rows <= 0:
            continue
        total_rows += rows
        if fmt == "start_width_stride_count":
            strided = True
        parts.append((fmt, seg))
    if total_rows <= 0:
        return (), "half_open", 0
    if not strided:
        flat_pairs = tuple(item for _, seg in parts for item in seg)
        return flat_pairs, "half_open", total_rows
    flat_quads: list[tuple[int, ...]] = []
    for fmt, seg in parts:
        if fmt == "start_width_stride_count":
            flat_quads.extend(seg)
        else:
            for s_lo, s_hi in seg:
                w = s_hi - s_lo
                flat_quads.append((s_lo, w, w, 1))
    return tuple(flat_quads), "start_width_stride_count", total_rows


def _historical_interval(
    view: RequestView, *, window: int, noncausal: bool, use_global_q: bool = False,
) -> tuple[int, int]:
    """Historical KV read span strictly inside [0, context); excludes current writes."""
    context = int(view.context or 0)
    if context <= 0:
        return 0, 0
    if window <= 0:
        return 0, context
    if noncausal:
        return max(0, context - window), context
    if use_global_q:
        min_start = 0
    else:
        ranges = view.query_ranges or ((0, int(view.q_len or 0)),)
        min_start = min((begin for begin, end in ranges if end > begin), default=0)
    lo = max(0, context + min_start + 1 - window)
    return (lo, context) if context > lo else (0, 0)


def _row_stride_int(row_bytes: float) -> int:
    return int(round(row_bytes)) if abs(row_bytes - round(row_bytes)) < 1e-6 else 0


def _local_byte_span_for_intervals(
    intervals: tuple[tuple[int, int], ...],
    cp: int,
    interleave: int,
    cp_shard: int,
    row_stride: int,
) -> tuple[tuple[tuple[int, int], ...], str]:
    """Translate logical intervals into rank-local contiguous storage byte spans."""
    if row_stride <= 0 or not intervals:
        return (), "half_open"
    if cp <= 1:
        return tuple((lo * row_stride, hi * row_stride) for lo, hi in intervals), "half_open"
    chunk = max(1, int(interleave))
    local_slots: list[tuple[int, int]] = []
    for lo, hi in intervals:
        if hi <= lo:
            continue
        seg_rows = owned_positions(lo, hi - 1, cp, chunk, cp_shard)
        if seg_rows <= 0:
            continue
        local_lo = owned_positions(0, lo - 1, cp, chunk, cp_shard) if lo > 0 else 0
        local_slots.append((local_lo, local_lo + seg_rows))
    merged_slots = _merge_half_open(local_slots)
    return tuple((lo * row_stride, hi * row_stride) for lo, hi in merged_slots), "half_open"


@dataclass(frozen=True, slots=True)
class GqaCacheAccess:
    """Physical read spans owned by one request and cache plane."""

    occurrence: str
    request: str
    stage: int
    layer: int
    storage: str
    spans: tuple[tuple[int, ...], ...]
    span_format: str
    rows: int
    row_stride: int
    byte_spans: tuple[tuple[int, ...], ...]
    byte_span_format: str
    rank: int | None
    scope: str
    physical_key: str
    access: MemoryAccessDeclaration


def _build_plane_access(
    *, op_id: str, request: str, stage: int, layer: int, storage: str,
    span: tuple[tuple[int, ...], ...], span_format: str, rows: int,
    row_bytes: float, cp: int, rank: int | None, scope: str,
    byte_span: tuple[tuple[int, ...], ...] = (),
    byte_span_format: str = "half_open",
    physical_key: str = "",
) -> GqaCacheAccess:
    return GqaCacheAccess(
        op_id, request, stage, layer, storage, span, span_format, rows,
        _row_stride_int(row_bytes), byte_span, byte_span_format, rank if cp > 1 else None,
        scope, physical_key, MemoryAccessDeclaration(storage, "read", rows * row_bytes, residency=Slot.of("cache")),
    )


def _emit_interval_accesses(
    records: list[GqaCacheAccess],
    *,
    intervals: tuple[tuple[int, int], ...],
    planes: tuple[tuple[str, float], ...],
    op_id: str,
    request: str,
    stage: int,
    layer: int,
    cp: int,
    cp_interleave: int,
    cp_shard: int,
    record_rank: int | None,
    scope: str,
    physical_key: str = "",
) -> None:
    span, fmt, rows = _span_for_intervals(intervals, cp, cp_interleave, cp_shard)
    if rows <= 0:
        return
    for storage, row_bytes in planes:
        byte_span, byte_fmt = _local_byte_span_for_intervals(
            intervals, cp, cp_interleave, cp_shard, _row_stride_int(row_bytes),
        )
        records.append(_build_plane_access(
            op_id=op_id, request=request, stage=stage, layer=layer, storage=storage,
            span=span, span_format=fmt, rows=rows, row_bytes=row_bytes,
            cp=cp, rank=record_rank, scope=scope,
            byte_span=byte_span, byte_span_format=byte_fmt,
            physical_key=physical_key,
        ))


def _sparse_selected_rows(
    view: RequestView,
    *,
    view_idx: int,
    owned_hist: int,
    selected_topk: int,
    selected_rows_by_view: tuple[int, ...] | None,
    use_global_q: bool,
) -> int:
    if owned_hist <= 0 or selected_topk <= 0:
        return 0
    if selected_rows_by_view is not None and view_idx < len(selected_rows_by_view):
        return min(owned_hist, max(0, int(selected_rows_by_view[view_idx])))
    if use_global_q:
        sel_q = int(view.global_q_len or view.q_len or 0)
    else:
        ranges = view.query_ranges or ((0, int(view.q_len or 0)),)
        sel_q = sum(end - begin for begin, end in ranges if end > begin)
    return min(owned_hist, max(1, sel_q) * int(selected_topk))


def gqa_kv_memory_accesses(
    views: Sequence[RequestView],
    *,
    op_id: str,
    stage: int,
    layer: int,
    kv_heads: int,
    width: int,
    v_width: int,
    key_fmt: CacheFormat,
    value_fmt: CacheFormat,
    shared_format: bool,
    mode: str,
    window: int = 0,
    cp: int = 1,
    cp_interleave: int = 1,
    cp_rank: int | None = None,
    physical_rank: int | None = None,
    block_size: int = 1,
    prefix_cache_mode: str = "private",
    cacheless: bool = False,
    noncausal: bool = False,
    allow_shared_prefix: bool = True,
    use_global_q: bool = False,
    selected_topk: int = 0,
    selected_rows_by_view: tuple[int, ...] | None = None,
) -> tuple[GqaCacheAccess, ...]:
    """Emit physical per-request historical GQA KV read spans for offload binding.

    Covers packed/quantized & asymmetric K/V, sliding windows, CP rank ownership,
    sparse Top-K selection bounds and shared-prefix deduplication while excluding
    padding views and current-token ``cache_store`` writes ``[context, context + q)``.
    """
    if cacheless:
        return ()
    if not views or kv_heads <= 0 or width <= 0 or v_width <= 0:
        return ()
    planes: tuple[tuple[str, float], ...]
    if shared_format:
        planes = (("gqa_kv", float(key_fmt.row_bytes(kv_heads * (width + v_width)))),)
    else:
        planes = (
            ("gqa_kv_key", float(key_fmt.row_bytes(kv_heads * width))),
            ("gqa_kv_value", float(value_fmt.row_bytes(kv_heads * v_width))),
        )
    planes = tuple((name, rb) for name, rb in planes if rb > 0.0)
    if not planes:
        return ()
    scope = "draft" if mode in {"draft", "draft_prefill"} else "target"
    cp_shard = int(cp_rank or 0) if cp > 1 else 0
    record_rank = (
        int(physical_rank) if physical_rank is not None else cp_shard
    ) if cp > 1 else None
    eff_block = max(1, int(block_size or 1))
    is_sparse = int(selected_topk or 0) > 0
    use_shared_prefix = (
        not is_sparse
        and allow_shared_prefix
        and str(prefix_cache_mode or "private").strip().lower() == "shared"
    )
    active_entries: list[tuple[int, RequestView, int, int, str, int]] = []
    for view_idx, view in enumerate(views):
        if view.padding:
            continue
        hist_lo, hist_hi = _historical_interval(
            view, window=window, noncausal=noncausal, use_global_q=use_global_q,
        )
        if hist_hi <= hist_lo:
            continue
        context = int(view.context or 0)
        raw_prefix = max(0, min(int(view.prefix_tokens or 0), context))
        aligned = (raw_prefix // eff_block) * eff_block if use_shared_prefix else 0
        pkey = (
            canonical_prefix_cache_key("shared", view.prefix_cache_key)
            if (use_shared_prefix and aligned > hist_lo)
            else ""
        )
        active_entries.append((view_idx, view, hist_lo, hist_hi, pkey, aligned))
    if not active_entries:
        return ()
    shared_counts = Counter(pkey for _, _, _, _, pkey, _ in active_entries if pkey)
    shared_groups: dict[str, tuple[str, list[tuple[int, int]]]] = {}
    records: list[GqaCacheAccess] = []
    for view_idx, view, hist_lo, hist_hi, pkey, aligned in active_entries:
        req = str(view.request_id)
        if is_sparse:
            _, _, owned_hist = _span_for_intervals(((hist_lo, hist_hi),), cp, cp_interleave, cp_shard)
            rows = _sparse_selected_rows(
                view, view_idx=view_idx, owned_hist=owned_hist,
                selected_topk=int(selected_topk),
                selected_rows_by_view=selected_rows_by_view,
                use_global_q=use_global_q,
            )
            if rows > 0:
                for storage, row_bytes in planes:
                    records.append(_build_plane_access(
                        op_id=op_id, request=req, stage=stage, layer=layer, storage=storage,
                        span=(), span_format="half_open", rows=rows, row_bytes=row_bytes,
                        cp=cp, rank=record_rank, scope=scope,
                    ))
            continue
        if pkey and shared_counts[pkey] > 1:
            sh_hi = min(hist_hi, aligned)
            if sh_hi > hist_lo:
                if pkey not in shared_groups:
                    shared_groups[pkey] = (req, [])
                shared_groups[pkey][1].append((hist_lo, sh_hi))
            priv_lo = max(hist_lo, aligned)
            priv_intervals = ((priv_lo, hist_hi),) if hist_hi > priv_lo else ()
        else:
            priv_intervals = ((hist_lo, hist_hi),)
        if priv_intervals:
            _emit_interval_accesses(
                records, intervals=priv_intervals, planes=planes, op_id=op_id,
                request=req, stage=stage, layer=layer, cp=cp,
                cp_interleave=cp_interleave, cp_shard=cp_shard,
                record_rank=record_rank, scope=scope,
            )
    for pkey, (owner_req, raw_intervals) in shared_groups.items():
        merged = _merge_half_open(raw_intervals)
        _emit_interval_accesses(
            records, intervals=merged, planes=planes, op_id=op_id,
            request=owner_req, stage=stage, layer=layer, cp=cp,
            cp_interleave=cp_interleave, cp_shard=cp_shard,
            record_rank=record_rank, scope=scope, physical_key=f"prefix:{pkey}",
        )
    return tuple(records)
