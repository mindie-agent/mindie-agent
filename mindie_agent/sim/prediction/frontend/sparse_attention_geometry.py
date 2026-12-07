# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compute sparse attention selection and window geometry."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot

if TYPE_CHECKING:
    _SelectionMetadataValue = int | str | tuple[str, ...] | dict[str, int | str | tuple[tuple[int, int], ...]]

DEFAULT_QUERY_TILE = 128


DEFAULT_INDEX_BYTES = 4


@dataclass(frozen=True)
class SparseAttentionTraffic:
    gather_rows: int
    window_sweep_rows: int
    index_read_bytes: int

    @property
    def total_cache_rows(self) -> int:
        return self.gather_rows + self.window_sweep_rows

    def metadata(self) -> dict[str, _SelectionMetadataValue]:
        return {
            "indexed_gather_rows": self.gather_rows,
            "dense_window_sweep_rows": self.window_sweep_rows,
            "selection_index_read_bytes": self.index_read_bytes,
            "index_read_scope": "valid_selected_slots; sentinel_scans_not_modeled",
            "query_reuse": "independent_selection_per_query",
            "head_reuse": "shared_latent_kv_within_query",
            "traffic_scope": "logical_cache_read_demand; no_cache_hit_model",
            "unmodeled_source_mechanisms": (
                "gm_scratch_materialization_and_rereads",
                "physical_copy_ownership_and_transactions",
                "scalar_index_and_page_lookup_dependencies",
                "physical_matrix_padding_and_source_pipeline",
            ),
        }


def _completed_prefix(tokens: int, ratio: int) -> int:
    """Sum floor(position / ratio) for positions 1 through tokens."""
    groups, tail = divmod(tokens, ratio)
    return ratio * groups * (groups - 1) // 2 + groups * (tail + 1)


def _window_sweeps(
    query: int, context: int, window: int, query_tile: int, *,
    noncausal: bool = False, kv_len: int | None = None,
) -> int:
    if window == 0 or query == 0:
        return 0
    if noncausal:
        horizon = max(0, int(kv_len) if kv_len is not None else int(context) + int(query))
        return ((query + query_tile - 1) // query_tile) * min(horizon, window)
    full, tail = divmod(query, query_tile)
    saturated = window + query_tile - 1
    diff = window - context - 1
    unsaturated = min(full, (diff + query_tile - 1) // query_tile) if diff > 0 else 0
    rows = (unsaturated * context
            + query_tile * unsaturated * (unsaturated + 1) // 2
            + (full - unsaturated) * saturated)
    return rows + (min(context + query, window + tail - 1) if tail else 0)


def sparse_attention_traffic(
    query: int, context: int, topk: int, *, compression_ratio: int = 1,
    window: int = 0, query_tile: int = DEFAULT_QUERY_TILE,
    index_bytes: int = DEFAULT_INDEX_BYTES,
    index_pool_size: int = 1, index_pool_tail: bool = False,
    noncausal: bool = False, kv_len: int | None = None,
) -> SparseAttentionTraffic:
    """Count causal/noncausal valid selections and a separate dense-window read path."""
    values = (query, context, topk, compression_ratio, window, query_tile, index_bytes)
    if (any(not isinstance(value, int) or isinstance(value, bool) for value in values)
            or query < 0 or context < 0 or window < 0
            or min(topk, compression_ratio, query_tile, index_bytes) <= 0):
        raise ValueError("sparse_attention_requires_integer_causal_geometry")
    if index_pool_size > 1:
        from mindie_agent.sim.catalog.index_pool import pool_selection
        if compression_ratio != 1 or window:
            raise ValueError("index_pool_requires_uncompressed_token_kv_without_dense_window")
        rows = pool_selection(query, context, topk, index_pool_size,
                              always_select_tail=index_pool_tail,
                              noncausal=noncausal,
                              kv_len=Slot.of(kv_len) if kv_len is not None else EMPTY_SLOT).selected_tokens
    elif noncausal:
        horizon = max(0, int(kv_len) if kv_len is not None else int(context) + int(query))
        rows = query * min(horizon // compression_ratio, topk)
    else:
        unsaturated = min(query, max(0, topk * compression_ratio - 1 - context))
        rows = (_completed_prefix(context + unsaturated, compression_ratio)
                - _completed_prefix(context, compression_ratio)
                + (query - unsaturated) * topk)
    return SparseAttentionTraffic(
        gather_rows=rows,
        window_sweep_rows=_window_sweeps(query, context, window, query_tile,
                                         noncausal=noncausal, kv_len=kv_len),
        index_read_bytes=rows * index_bytes,
    )
