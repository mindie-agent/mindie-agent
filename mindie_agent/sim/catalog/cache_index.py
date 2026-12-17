# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compressed index-K ownership, capacity and selection read costs.

[Role]
  Compute whole-block CP interleave ownership, worst-rank capacity/store row
  bounds, physical index-K row sizing and TopK selection read/write costs.

[Invariants]
  * A DSA-CP index-K cache is owned in whole interleave blocks: rank ``r``
    holds every block ``b`` with ``b % cp == r``, so per-rank row ownership
    sums strictly to ``rows`` (conservation) and capacity is
    ``ceil(ceil(rows / block) / cp) * block``.
  * Explicit ``cache_representations['index_k']`` formats route through the
    shared ``CacheFormat``; absent representations retain plain element+scale
    arithmetic.

[Timeouts & Locks]
  Pure bounded integer/float arithmetic; no I/O or locks.

[Side-Effect Policy]
  Returns immutable integers, tuples and ``IndexReadCost`` records.
"""
from __future__ import annotations

from dataclasses import dataclass

from mindie_agent.sim.catalog.cache_format import (
    CacheFormat,
    _layer_quant,
    _lookup_region_decl,
    _parse_format_dict,
    index_storage_format,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.model_types import QuantSpec

#: V4/V4.1 lightning-indexer CP interleave.  The kernel interleaves the
#: compressed index-K cache in 128-token groups where one group is a whole
#: ownership block for one CP rank.
INDEX_INTERLEAVE_TOKENS = 128
DEFAULT_CANDIDATE_BLOCKS = 2048
DEFAULT_CANDIDATE_BLOCK_SIZE = 8
GQA_POOL_TAIL_ELEM_BYTES = 2
MLA_POOL_TAIL_ELEM_BYTES = 4


def completed_rows(sequence_tokens: int, ratio: int) -> int:
    if ratio <= 0:
        return 0
    return max(0, int(sequence_tokens) // int(ratio))


def new_completed_rows(context: int, query: int, ratio: int) -> int:
    if ratio <= 0:
        return 0
    return completed_rows(context + query, ratio) - completed_rows(context, ratio)


def window_rows(sequence_tokens: int, window: int) -> int:
    if window <= 0:
        return 0
    return max(0, min(int(sequence_tokens), int(window)))


def candidate_valid_rows(
    source_rows: int, *, blocks: int = DEFAULT_CANDIDATE_BLOCKS,
    block_size: int = DEFAULT_CANDIDATE_BLOCK_SIZE, first_block: int = 0,
) -> int:
    """Rows represented by selected candidate blocks (partial final block kept)."""
    source_rows = max(0, int(source_rows))
    blocks = max(0, int(blocks))
    block_size = max(1, int(block_size))
    first = max(0, int(first_block))
    start = first * block_size
    end = min(source_rows, (first + blocks) * block_size)
    return max(0, end - start)


def index_k_block_rows(compress_ratio: int) -> int:
    """Compressed index-K rows in one CP interleave (ownership) block."""
    ratio = int(compress_ratio)
    if ratio <= 0:
        raise ModelingError("catalog_index_k_ratio_invalid")
    return max(1, int(INDEX_INTERLEAVE_TOKENS) // ratio)


def index_k_ownership_rows(
    rows: int, cp: int, compress_ratio: int,
) -> tuple[int, ...]:
    """Per-rank owned index-K rows under whole-block interleave."""
    total = max(0, int(rows))
    cp = max(1, int(cp))
    block = index_k_block_rows(compress_ratio)
    if cp == 1:
        return (total,)
    blocks = (-(-total // block)) if total else 0
    owned = [0] * cp
    for index in range(blocks):
        first = index * block
        size = min(block, total - first)
        if size > 0:
            owned[index % cp] += int(size)
    return tuple(owned)


def index_k_owned_block_rows(
    rows: int, cp: int, compress_ratio: int,
) -> tuple[int, ...]:
    """Per-rank index-K rows *allocated* under whole-block ownership."""
    total = max(0, int(rows))
    cp = max(1, int(cp))
    block = index_k_block_rows(compress_ratio)
    if cp == 1:
        return (total,)
    blocks = (-(-total // block)) if total else 0
    owned = [0] * cp
    for index in range(blocks):
        owned[index % cp] += block
    return tuple(owned)


def index_k_capacity_rows(rows: int, cp: int, compress_ratio: int) -> int:
    """Per-rank index-K capacity = max over ranks of allocated block rows."""
    total = max(0, int(rows))
    cp = max(1, int(cp))
    if cp == 1:
        return total
    block = index_k_block_rows(compress_ratio)
    blocks = (-(-total // block)) if total else 0
    return int(-(-blocks // cp) * block)


def index_k_store_rows(
    new_rows: int, cp: int, compress_ratio: int,
) -> int:
    """Per-rank index-K *valid rows* a single iteration may have to store."""
    owned = index_k_ownership_rows(new_rows, cp, compress_ratio)
    return int(max(owned) if owned else 0)


def _index_dtype(quant: Slot[QuantSpec]) -> str:
    dtype = quant.value.index_dtype.strip().lower() if quant.present else ""
    if not dtype:
        raise ModelingError("catalog_index_k_dtype_required")
    return dtype


def index_element_bytes(model: ModelSpec) -> float:
    fmt = index_storage_format(_index_dtype(model.quant), model.quant.value.index_scale_dtype, 1)
    return dtype_bytes(fmt.dtype) / fmt.packed_elements


def index_scale_bytes(model: ModelSpec) -> float:
    if not model.quant.present:
        return 0.0
    fmt = index_storage_format(_index_dtype(model.quant), model.quant.value.index_scale_dtype, 1)
    return dtype_bytes(fmt.scale_dtype) if fmt.group_size else 0.0


def _resolve_layer_plan(model: ModelSpec, layer_id: int, *, scope: str) -> LayerPlan:
    """Resolve declared layer edges in the scoped LayerPlan.index namespace."""
    matches = tuple(
        plan for plan in model.layer_plans if plan.scope == scope and plan.index == layer_id
    )
    if len(matches) != 1:
        status = "missing" if not matches else "ambiguous"
        raise ModelingError(f"catalog_index_layer_reference_{status}:{scope}:{layer_id}")
    return matches[0]


def _resolve_index_k_owner_plan(model: ModelSpec, plan: LayerPlan) -> LayerPlan:
    """An undeclared edge or an exact self-edge terminates index-K ownership."""
    current = plan
    seen: set[int] = set()
    while True:
        if current.index in seen:
            raise ModelingError(f"catalog_index_k_owner_cycle:{current.scope}:{current.index}")
        seen.add(current.index)
        owner_id = current.index_k_owner_layer_id
        if owner_id < 0 or owner_id == current.index:
            return current
        current = _resolve_layer_plan(model, owner_id, scope=current.scope)


def index_cache_format(
    model: ModelSpec,
    index_dim: int,
    *,
    plan: Slot[LayerPlan] = EMPTY_SLOT,
    phase: str = "",
) -> CacheFormat:
    """Use the producer's declared packing for consumers of shared index K."""
    owner_plan = Slot.of(_resolve_index_k_owner_plan(model, plan.value)) if plan.present else EMPTY_SLOT
    declaration = _lookup_region_decl(model, "index_k", plan=owner_plan, phase=phase)
    if declaration.present:
        return _parse_format_dict(declaration.value, "index_k")
    quant = _layer_quant(model, owner_plan)[0] if owner_plan.present else model.quant
    idx_dtype = _index_dtype(quant)
    idx_scale = quant.value.index_scale_dtype.strip().lower() if quant.present else "none"
    return index_storage_format(idx_dtype, idx_scale, int(index_dim))


def index_row_parts(
    model: ModelSpec,
    index_dim: int,
    *,
    plan: Slot[LayerPlan] = EMPTY_SLOT,
    phase: str = "",
) -> tuple[int, int, int]:
    """Exact ``(payload_bytes, scale_bytes, padding_bytes)`` per index-K row."""
    return index_cache_format(model, index_dim, plan=plan, phase=phase).row_parts(int(index_dim))


def index_row_bytes(
    model: ModelSpec,
    index_dim: int,
    *,
    plan: Slot[LayerPlan] = EMPTY_SLOT,
    phase: str = "",
) -> float:
    """Physical index row bytes from an explicit per-layer or global representation."""
    payload, scale, padding = index_row_parts(model, index_dim, plan=plan, phase=phase)
    return float(payload + scale + padding)


@dataclass(frozen=True, slots=True)
class IndexReadCost:
    scored_rows: int
    selected_rows: int
    candidate_rows: int
    index_row_bytes: float
    index_read_bytes: float
    cache_write_rows: int
    cache_write_bytes: float
    tail_write_rows: int = 0
    tail_write_bytes: float = 0.0


def index_selection_cost(
    model: ModelSpec,
    plan: LayerPlan,
    sequence_tokens: Slot[int] = EMPTY_SLOT,
    *,
    context_tokens: Slot[int] = EMPTY_SLOT,
    query_tokens: Slot[int] = EMPTY_SLOT,
    phase: str = "",
) -> IndexReadCost:
    """Compute index scoring reads and incremental compressed append/tail writes.

    When ``context_tokens`` or ``query_tokens`` is given, compressed index-K
    appends charge ``floor((context + q) / r) - floor(context / r)`` completed
    rows plus uncompressed pooling/compression tail updates separately instead
    of billing the full prefix history as writes.
    """
    if not (plan.indexer or plan.owns_topk or plan.index_query_per_layer):
        return IndexReadCost(0, 0, 0, 0.0, 0.0, 0, 0.0, 0, 0.0)
    producer = _resolve_index_k_owner_plan(model, plan)
    ratio = max(1, int(producer.compress_ratio or 1), int(producer.index_kpool or 1))
    if context_tokens.present or query_tokens.present:
        q = max(0, query_tokens.value_or(0))
        if context_tokens.present:
            ctx = max(0, context_tokens.value)
            seq = max(0, sequence_tokens.value_or(ctx + q))
        else:
            seq = max(0, sequence_tokens.value_or(0))
            ctx = max(0, seq - q)
    else:
        seq = max(0, sequence_tokens.value_or(0))
        ctx = 0
        q = seq
    rows = completed_rows(seq, ratio)
    candidates = 0
    if plan.candidate_filter:
        source = _resolve_layer_plan(
            model, plan.candidate_source_layer_id,
            scope=plan.scope,
        )
        if not source.owns_candidate_blocks or source.compress_ratio <= 0:
            raise ModelingError(f"catalog_index_candidate_source_incompatible:{source.scope}:{source.index}")
        candidates = candidate_valid_rows(
            completed_rows(seq, max(1, source.compress_ratio)),
            blocks=plan.candidate_topk_blocks, block_size=plan.candidate_block_size)
    scored = min(rows, candidates) if plan.candidate_filter else rows
    eff_kpool = max(1, int(producer.index_kpool or 1), int(plan.index_kpool or 1))
    eff_topk = int(plan.index_topk or producer.index_topk or 0)
    limit = eff_topk // eff_kpool
    selected = min(scored, limit) if eff_topk else scored
    eff_index_dim = int(producer.index_dim or plan.index_dim or 0)
    width = index_row_bytes(model, eff_index_dim, plan=Slot.of(producer), phase=phase)
    writes = new_completed_rows(ctx, q, ratio) if plan.owns_index_k else 0
    tail_rows = 0
    tail_bytes = 0.0
    if plan.owns_index_k and ratio > 1 and q > 0:
        if int(plan.index_kpool or 0) > 1:
            tail_rows = q
            tail_row_bytes = (
                float(plan.index_dim * GQA_POOL_TAIL_ELEM_BYTES)
                if plan.attention == "gqa"
                else float(2 * plan.index_dim * MLA_POOL_TAIL_ELEM_BYTES)
            )
            tail_bytes = float(tail_rows) * tail_row_bytes
        else:
            tail_rows = min(q, (ctx + q) % ratio)
            tail_bytes = float(tail_rows) * width
    return IndexReadCost(
        scored, selected, candidates, width, scored * width,
        writes, writes * width, tail_rows, tail_bytes,
    )


__all__ = [
    "INDEX_INTERLEAVE_TOKENS",
    "IndexReadCost",
    "candidate_valid_rows",
    "completed_rows",
    "index_element_bytes",
    "index_cache_format",
    "index_k_block_rows",
    "index_k_capacity_rows",
    "index_k_owned_block_rows",
    "index_k_ownership_rows",
    "index_k_store_rows",
    "index_row_bytes",
    "index_row_parts",
    "index_scale_bytes",
    "index_selection_cost",
    "new_completed_rows",
    "window_rows",
]
