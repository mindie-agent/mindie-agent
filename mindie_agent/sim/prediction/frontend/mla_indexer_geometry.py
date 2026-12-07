# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Resolve MLA index cache formats and per-request selection dimensions."""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, TypeGuard, overload

from mindie_agent.sim.catalog.attention_common import (
    _causal_pairs,
    _long_selected_pairs,
    active_dcp_degree,
)
from mindie_agent.sim.catalog.cache import completed_rows
from mindie_agent.sim.catalog.cache_format import CacheFormat, cache_format
from mindie_agent.sim.catalog.context_parallel import owned_positions, split_causal_pairs
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.json_wire import JsonTree
from mindie_agent.sim.schema.model_types import QuantSpec

if TYPE_CHECKING:
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import RequestView

_DEFAULT_INDEX_DTYPE = QuantSpec("bf16").index_dtype


@overload
def _index_k_owner_plan(model: ModelSpec | None, plan: LayerPlan) -> LayerPlan: ...


@overload
def _index_k_owner_plan(model: ModelSpec | None, plan: None) -> None: ...


def _index_k_owner_plan(model: ModelSpec | None, plan: LayerPlan | None) -> LayerPlan | None:
    """Resolve the owning layer plan for ``index_k`` when a layer shares another layer's cache."""
    if plan is None:
        return None
    owner_id = int(plan.index_k_owner_layer_id)
    layer_plans = (model.layer_plans if model is not None else ()) or ()
    if 0 <= owner_id < len(layer_plans):
        return layer_plans[owner_id]
    return plan


def _resolve_index_phase(phase: str | None, views: Sequence[RequestView] = ()) -> str | None:
    """Resolve ``mixed`` batch phase to the active request phase when uniform."""
    if phase == "mixed" and views:
        phases = {v.phase for v in views if v.phase}
        if len(phases) == 1:
            return next(iter(phases))
        if "decode" in phases:
            return "decode"
    return phase


def index_operands_quantized(
    quant: QuantSpec | None, model: ModelSpec | None = None, *, plan: LayerPlan | None = None,
    phase: str | None = None,
) -> bool:
    """True ONLY when index_q / index_k operands are actually quantized.

    An unquantized BF16/FP16 index_k / index_q pair must dispatch to
    ``npu_lightning_indexer`` (not ``aclnnQuantLightningIndexerV2``), even
    when the surrounding model weights or main KV cache are quantized.
    """
    owner_plan = _index_k_owner_plan(model, plan)
    if model is not None and _has_declared_index_k(model, plan=owner_plan, phase=phase):
        fmt = str(index_cache_format(model, plan=owner_plan, phase=phase).dtype or "").strip().lower()
        if fmt:
            return fmt not in UNQUANTIZED_INDEX_DTYPES
    index_dtype = str((quant.index_dtype if quant is not None else "") or "").strip().lower()
    return bool(index_dtype) and index_dtype not in UNQUANTIZED_INDEX_DTYPES


def _is_cache_region_map(
    value: JsonTree,
) -> TypeGuard[Mapping[str | int, JsonTree]]:
    # Layer indices may appear as legacy integer keys before wire projection.
    return isinstance(value, Mapping)


def _has_declared_index_k(
    model: ModelSpec | None, *, plan: LayerPlan | None = None, phase: str | None = None,
) -> bool:
    if model is None:
        return False
    per_layer: JsonTree = None
    global_regions: JsonTree = None
    for key, value in model.metadata:
        if key == "layer_cache_representations":
            per_layer = value
        elif key == "cache_representations":
            global_regions = value
    owner_plan = _index_k_owner_plan(model, plan)
    keys = (f"index_k:{phase}", "index_k") if phase else ("index_k",)
    if owner_plan is not None and _is_cache_region_map(per_layer):
        layer_map = per_layer.get(str(owner_plan.index))
        if layer_map is None:
            layer_map = per_layer.get(owner_plan.index)
        if isinstance(layer_map, Mapping) and any(layer_map.get(k) is not None for k in keys):
            return True
    return isinstance(global_regions, Mapping) and any(global_regions.get(k) is not None for k in keys)


def index_cache_format(
    model: ModelSpec, *, plan: LayerPlan | None = None, phase: str | None = None,
) -> CacheFormat:
    """Declared index-cache representation, or the declared index precision.

    The index key region has its own representation. When the model does not
    declare one, the fallback is the declared *indexer* dtype, never the
    attention KV dtype: those are separate cache regions of the same case.
    """
    owner_plan = _index_k_owner_plan(model, plan)
    if _has_declared_index_k(model, plan=owner_plan, phase=phase):
        owner = Slot.of(owner_plan) if owner_plan is not None else EMPTY_SLOT
        return cache_format(model, "index_k", plan=owner, phase=phase or "")
    declared = model.quant.value.index_dtype if model.quant.present else _DEFAULT_INDEX_DTYPE
    if not declared:
        declared = _DEFAULT_INDEX_DTYPE
    return CacheFormat(declared)


def index_cache_is_packed(
    model: ModelSpec, *, plan: LayerPlan | None = None, phase: str | None = None,
) -> bool:
    """True when one index-cache storage byte holds more than one element."""
    return index_cache_format(model, plan=plan, phase=phase).packed_elements > 1


def index_arithmetic_dtype(
    model: ModelSpec, quant: QuantSpec, *, plan: LayerPlan | None = None, phase: str | None = None,
) -> str:
    """Logical indexer arithmetic dtype, distinct from packed row storage."""
    if index_cache_is_packed(model, plan=plan, phase=phase):
        return PACKED_INDEX_ARITHMETIC_DTYPE
    owner_plan = _index_k_owner_plan(model, plan)
    if model is not None and _has_declared_index_k(model, plan=owner_plan, phase=phase):
        declared = str(index_cache_format(model, plan=owner_plan, phase=phase).dtype or "").strip().lower()
        if declared:
            return declared
    return quant.index_dtype


def index_cache_dtype(
    model: ModelSpec, *, plan: LayerPlan | None = None, phase: str | None = None,
) -> str:
    """Resolved index-cache storage dtype of the declared index region."""
    return index_cache_format(model, plan=plan, phase=phase).dtype


def selected_pairs(
    parts: Iterable[tuple[int, int]], ratio: int, topk: int, *, noncausal: bool = False,
    kv_len: int | None = None,
) -> float:
    return sum(
        _long_selected_pairs(query, context, ratio, topk,
                             noncausal=noncausal, kv_len=Slot.of(kv_len) if kv_len is not None else EMPTY_SLOT)
        for query, context in parts
    )


def _owned_completed_rows_for_rank(
    tokens: int, compression: int, cp: int, interleave: int, rank: int,
) -> int:
    """Exact store-on-completion ownership for compressed rows (handles ``I % R != 0``)."""
    ratio = max(INDEX_IDENTITY_COMPRESSION, int(compression))
    degree = max(INDEX_IDENTITY_COMPRESSION, int(cp))
    stride = max(INDEX_IDENTITY_COMPRESSION, int(interleave))
    rows = completed_rows(tokens, ratio)
    if rows <= 0:
        return INDEX_NO_ROWS
    if degree <= 1:
        return rows
    if ratio == 1:
        return owned_positions(INDEX_NO_ROWS, rows - 1, degree, stride, rank)
    if stride % ratio == 0:
        block = stride // ratio
        return owned_positions(INDEX_NO_ROWS, rows - 1, degree, block, rank)
    # General store-on-completion owner(j) = (((j + 1) * R - 1) // I) % D.
    # Use periodic cycle LCM(I * D, R) // R to remain O(1) for huge contexts.
    cycle_raw = math.lcm(stride * degree, ratio)
    cycle_rows = cycle_raw // ratio
    full_cycles, rem_rows = divmod(rows, cycle_rows)
    rem_owned = sum(
        1 for j in range(rem_rows)
        if (((j + 1) * ratio - 1) // stride) % degree == rank
    )
    if full_cycles == 0:
        return rem_owned
    cycle_owned = sum(
        1 for j in range(cycle_rows)
        if (((j + 1) * ratio - 1) // stride) % degree == rank
    )
    return full_cycles * cycle_owned + rem_owned


def _compressed_causal_pairs_prefix(
    tokens: int, compression: int, cp: int, interleave: int, rank: int,
) -> int:
    """Exact ``sum_{t=1..tokens} _owned_completed_rows_for_rank(t, R, D, I, rank)`` in O(period)."""
    n_tok = int(tokens)
    if n_tok <= 0:
        return 0
    ratio = max(INDEX_IDENTITY_COMPRESSION, int(compression))
    degree = max(INDEX_IDENTITY_COMPRESSION, int(cp))
    stride = max(INDEX_IDENTITY_COMPRESSION, int(interleave))
    m, rem = divmod(n_tok, ratio)
    if m <= 0:
        return 0
    if degree <= 1:
        return ratio * (m * (m - 1) // 2) + (rem + 1) * m
    tail_owned = _owned_completed_rows_for_rank(n_tok, ratio, degree, stride, rank)
    if m <= 1:
        return (rem + 1) * tail_owned
    limit = m - 1
    period = math.lcm(stride * degree, ratio) // ratio
    full_periods, rem_rows = divmod(limit, period)
    s0 = s1 = rem_sum = 0
    for u in range(period):
        if (((u + 1) * ratio - 1) // stride) % degree == rank:
            s0 += 1
            s1 += u
            if u < rem_rows:
                rem_sum += rem_rows - u
    inner = (
        full_periods * limit * s0
        - period * (full_periods * (full_periods - 1) // 2) * s0
        - full_periods * s1
        + rem_sum
    )
    return ratio * inner + (rem + 1) * tail_owned


def _compressed_causal_pairs_by_rank(
    parts: Iterable[tuple[int, int]], compression: int, eff_cp: int, interleave: int,
) -> list[float]:
    """Exact causal compressed KV pairs per rank conserving store-on-completion ownership."""
    degree = max(INDEX_IDENTITY_COMPRESSION, int(eff_cp))
    totals = [0.0] * degree
    for q_part, c_part in parts:
        q_i, c_i = int(q_part), int(c_part)
        if q_i <= 0:
            continue
        for rank in range(degree):
            totals[rank] += float(
                _compressed_causal_pairs_prefix(c_i + q_i, compression, degree, interleave, rank)
                - _compressed_causal_pairs_prefix(c_i, compression, degree, interleave, rank)
            )
    return totals


def _index_owner_rows(
    tokens: int, compression: int, cp: int, interleave: int, *,
    rank_candidates: Iterable[int] | None = None,
) -> int:
    degree = max(INDEX_IDENTITY_COMPRESSION, int(cp))
    if rank_candidates is not None:
        ranks = tuple(int(r) for r in rank_candidates if 0 <= int(r) < degree)
        if not ranks:
            return INDEX_NO_ROWS
        return max(
            _owned_completed_rows_for_rank(tokens, compression, degree, interleave, rank)
            for rank in ranks
        )
    return max(
        _owned_completed_rows_for_rank(tokens, compression, degree, interleave, rank)
        for rank in range(degree)
    )


INDEX_QUERY_TILE = 128


INDEX_IDENTITY_COMPRESSION = 1


def index_key_window(
    parts: Iterable[tuple[int, int]], *, query_tile: int = INDEX_QUERY_TILE,
    noncausal: bool = False, kv_len: int | None = None, cp: int = INDEX_IDENTITY_COMPRESSION,
    interleave: int = INDEX_QUERY_TILE, compression: int = INDEX_IDENTITY_COMPRESSION,
    rank_candidates: Iterable[int] | None = None,
) -> tuple[int, int]:
    """Union rows and per-query-tile refills in compressed, rank-owned rows."""
    tile = max(INDEX_IDENTITY_COMPRESSION, int(query_tile))
    union_rows = refill_rows = INDEX_NO_ROWS
    for query, context in parts:
        query = int(query)
        for start in range(INDEX_NO_ROWS, query, tile):
            end = min(query, start + tile)
            horizon = int(context) + (query if noncausal else end)
            if kv_len is not None:
                horizon = int(kv_len) if noncausal else min(horizon, int(kv_len))
            owner_rows = _index_owner_rows(
                horizon, compression, int(cp), interleave, rank_candidates=rank_candidates)
            union_rows = max(union_rows, owner_rows)
            refill_rows += owner_rows
    return union_rows, refill_rows


def unique_index_key_rows(
    views: Iterable[RequestView], *, query_tile: int = INDEX_QUERY_TILE, noncausal: bool = False,
    cp: int = INDEX_IDENTITY_COMPRESSION, interleave: int = INDEX_QUERY_TILE,
    compression: int = INDEX_IDENTITY_COMPRESSION, share_prefix: bool = True,
    prefix_block_size: int | None = None, rank_candidates: Iterable[int] | None = None,
) -> tuple[int, int]:
    """Deduplicate HBM prefixes only; private suffixes and tile refills add.

    Aligns raw prefix once using ``prefix_block_size`` (falling back to
    ``interleave``) before mapping to store-on-completion compressed rows.
    """
    align_block = max(
        INDEX_IDENTITY_COMPRESSION,
        int(prefix_block_size) if prefix_block_size is not None else int(interleave),
    )
    groups: dict[str, int] = {}
    private_rows = refills = INDEX_NO_ROWS
    for view in views:
        union_rows, view_refills = index_key_window(
            visible_parts(view), query_tile=query_tile, noncausal=noncausal,
            kv_len=view.kv_len, cp=cp, interleave=interleave,
            compression=compression, rank_candidates=rank_candidates)
        refills += view_refills
        prefix = min(int(view.prefix_tokens
                         or INDEX_NO_ROWS),
                     int(view.context)) if share_prefix else INDEX_NO_ROWS
        prefix = (max(INDEX_NO_ROWS, prefix) // align_block) * align_block
        shared = min(union_rows,
                     _index_owner_rows(
                         prefix, compression, cp, interleave, rank_candidates=rank_candidates))
        key = str(view.prefix_cache_key)
        groups[key] = max(groups.get(key, INDEX_NO_ROWS), shared)
        private_rows += union_rows - shared
    return private_rows + sum(groups.values()), refills


def _add_sharded_view_rows(
    per_rank: list[int], view: RequestView, degree: int, block: int, ratio: int, *, noncausal: bool,
) -> None:
    parts = visible_parts(view)
    q_total = sum(max(0, int(q_part)) for q_part, _ in parts)
    if q_total <= 0:
        return
    if noncausal:
        kv_len = max(0, int(view.kv_len))
        if kv_len <= 0:
            return
        if degree <= 1:
            rows = q_total * (kv_len if ratio == 1 else completed_rows(kv_len, ratio))
            for rank in range(len(per_rank)):
                per_rank[rank] += rows
            return
        for rank in range(degree):
            owned = (
                owned_positions(0, kv_len - 1, degree, block, rank)
                if ratio == 1
                else _owned_completed_rows_for_rank(kv_len, ratio, degree, block, rank)
            )
            per_rank[rank] += q_total * owned
        return
    for q_part, c_part in parts:
        q_i, c_i = max(0, int(q_part)), max(0, int(c_part))
        if q_i <= 0:
            continue
        if ratio == 1:
            if degree <= 1:
                rows = int(_causal_pairs(q_i, c_i, 0))
                for rank in range(len(per_rank)):
                    per_rank[rank] += rows
            else:
                split = split_causal_pairs(q_i, c_i, degree, block)
                for rank in range(degree):
                    per_rank[rank] += int(split.per_rank[rank])
            continue
        if degree <= 1:
            rows = int(
                _compressed_causal_pairs_prefix(c_i + q_i, ratio, 1, block, 0)
                - _compressed_causal_pairs_prefix(c_i, ratio, 1, block, 0)
            )
            for rank in range(len(per_rank)):
                per_rank[rank] += rows
        else:
            totals = _compressed_causal_pairs_by_rank(((q_i, c_i),), ratio, degree, block)
            for rank in range(degree):
                per_rank[rank] += int(totals[rank])


def sharded_index_visible_rows(
    views: Sequence[RequestView], parallel: ParallelSpec, block: int, ratio: int, *,
    sharded_dcp: int | None = None, rank_candidates: Iterable[int] | None = None,
    noncausal: bool = False,
) -> int | float:
    """Rank-exact (or worst-rank) visible index rows under a sharded indexer."""
    if sharded_dcp is not None:
        degrees = [max(1, int(sharded_dcp)) for _ in views]
    else:
        degrees = [active_dcp_degree(parallel, view.phase) for view in views]
    max_degree = max(degrees, default=1)
    block = max(1, int(block))
    ratio = max(1, int(ratio))
    per_rank = [0] * max_degree
    for view, degree in zip(views, degrees, strict=True):
        _add_sharded_view_rows(
            per_rank, view, degree, block, ratio, noncausal=bool(noncausal),
        )
    if rank_candidates is not None:
        return max(
            (per_rank[int(r)] for r in rank_candidates if 0 <= int(r) < max_degree),
            default=0.0,
        )
    return max(per_rank, default=0.0)


INDEX_NO_ROWS = 0


PACKED_INDEX_ARITHMETIC_DTYPE = "bf16"


UNQUANTIZED_INDEX_DTYPES = frozenset({"bf16", "fp16", "fp32"})


def visible_parts(view: RequestView) -> tuple[tuple[int, int], ...]:
    """(query, context) spans whose global starts set the visible KV rows."""
    ranges = view.query_ranges or ()
    if not ranges:
        return ((view.q_len, view.context),)
    return tuple((hi - lo, view.context + lo) for lo, hi in ranges if hi > lo)
