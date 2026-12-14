# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compute MLA context-parallel views and cache ownership."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Literal, NotRequired, TypedDict

from mindie_agent.sim.catalog.attention_common import store_dcp_degree
from mindie_agent.sim.catalog.cache import completed_rows, packed_region_row_bytes
from mindie_agent.sim.catalog.cache_format import cache_format
from mindie_agent.sim.catalog.context_parallel import (
    is_v41_replicated_cache_model,
    owned_positions,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.mla_indexer_geometry import (
    _owned_completed_rows_for_rank,
)
from mindie_agent.sim.prediction.frontend.mla_view_geometry import (
    _dense_window_tile_spans,
    _window_unique_rows,
    stack_compressor_kind,
)
from mindie_agent.sim.schema.model_types import cache_region_spec_to_legacy_dict

if TYPE_CHECKING:
    from mindie_agent.sim.ir.total_values import JsonObject, JsonValue
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import RequestView

class _AttentionViewWire(TypedDict):
    """Geometry accepted by the shared MLA request builder."""
    kind: Literal["indexed_latent", "dense_paged_latent", "mixed_quant_shared_kv", "shared_kv"]
    query_dtype: str
    cache_dtype: str
    output_dtype: str
    query_shape: tuple[int, int, int]
    output_shape: tuple[int, int, int]
    cache_head_shape: tuple[int, int]
    query_rope_shape: NotRequired[tuple[int, int, int]]
    rope_cache_head_shape: NotRequired[tuple[int, int]]
    page_size: NotRequired[int]
    source_scope: NotRequired[str]
    cache_representations: NotRequired[JsonValue]
    original_cache_row_bytes: NotRequired[float]
    compressed_cache_row_bytes: NotRequired[float]
    compressed_cache: NotRequired[bool]
    compressor_kind: NotRequired[str]
    arch_family: NotRequired[str]


def window_cache_read_by_rank(
    plan: LayerPlan, view: RequestView, parts: Sequence[tuple[int, int]],
    v_sweeps: Sequence[float], v_rows: Sequence[float], eff_cp: int, query_tile: int,
    elements: int, model: ModelSpec, interleave: int,
) -> list[tuple[int, int, int, int, float, float]] | None:
    """Per-rank ``(win_sweeps, comp_sweeps, win_unique, comp_unique, win_row_b, comp_row_b)``."""
    if plan.cache_kind != "window_compressed":
        return None
    degree = max(1, int(eff_cp))
    stride = max(1, int(interleave))
    phase = view.phase
    win_row_b = float(packed_region_row_bytes(model, "window", elements, plan=Slot.of(plan) if plan is not None else EMPTY_SLOT, phase=phase))
    comp_row_b = float(packed_region_row_bytes(model, "compressed_kv", elements, plan=Slot.of(plan) if plan is not None else EMPTY_SLOT, phase=phase))
    win_sweeps_by_rank = [0] * degree
    win_spans: list[tuple[int, int]] = []
    if plan.window:
        for lo, hi in _dense_window_tile_spans(parts, view, plan, query_tile):
            if hi > lo:
                win_spans.append((lo, hi))
                for rank in range(degree):
                    win_sweeps_by_rank[rank] += owned_positions(
                        lo, hi - 1, degree, stride, rank,
                    )
    win_unique_by_rank = (
        _window_unique_rows(win_spans, view, plan, degree, stride)
        if win_spans else [0] * degree
    )
    out: list[tuple[int, int, int, int, float, float]] = []
    for rank in range(degree):
        w_sw = int(win_sweeps_by_rank[rank])
        tot_sw = int(v_sweeps[rank]) if rank < len(v_sweeps) else w_sw
        c_sw = max(0, tot_sw - w_sw)
        w_uniq = int(win_unique_by_rank[rank])
        tot_uniq = int(v_rows[rank]) if rank < len(v_rows) else w_uniq
        c_uniq = max(0, tot_uniq - w_uniq)
        out.append((w_sw, c_sw, w_uniq, c_uniq, win_row_b, comp_row_b))
    return out


def attention_tensor_view(
    plan: LayerPlan, view: RequestView, heads: int, model: ModelSpec, quant: QuantSpec,
    parallel: ParallelSpec, *, eff_cp: int | None = None, machine: Hardware | None = None,
) -> tuple[tuple[Literal["attention_tensor_view"], _AttentionViewWire], ...]:
    """Declare active latent tensors separately from paged cache allocation."""
    resolved_cp = int(parallel.cp) if eff_cp is None else int(eff_cp)
    dense_paged = (
        plan.mla_variant == "latent_mla" and plan.cache_kind == "dense"
        and not plan.index_topk
        and model.activation_dtype == "bf16" and quant.kv_dtype == "bf16"
    )
    # V4.1 decode reads replicated cache regions, including on PCP lanes.
    if (parallel.pcp != 1 and not (
            view.phase in {"decode", "draft"}
            and plan.mla_variant == "latent_mqa"
            and plan.cache_kind == "window_compressed"
            and is_v41_replicated_cache_model(model))):
        return ()
    if resolved_cp != 1 and not dense_paged:
        return ()
    query_dtype = model.activation_dtype
    cache_dtype = quant.kv_dtype
    if plan.mla_variant == "latent_mla" and plan.index_topk > 0:
        query = (view.q_len, heads, plan.kv_lora_rank)
        return (("attention_tensor_view", {
            "query_dtype": query_dtype, "cache_dtype": cache_dtype, "output_dtype": query_dtype,
            "kind": "indexed_latent",
            "query_shape": query, "output_shape": query,
            "query_rope_shape": (view.q_len, heads, plan.qk_rope_head_dim),
            "cache_head_shape": (1, plan.kv_lora_rank),
            "rope_cache_head_shape": (1, plan.qk_rope_head_dim),
        }),)
    if (plan.mla_variant == "latent_mla" and plan.cache_kind == "dense"
            and model.activation_dtype == "bf16" and quant.kv_dtype == "bf16"):
        query = (view.q_len, heads, plan.kv_lora_rank + plan.qk_rope_head_dim)
        return (("attention_tensor_view", {
            "query_dtype": query_dtype, "cache_dtype": cache_dtype, "output_dtype": query_dtype,
            "kind": "dense_paged_latent",
            "query_shape": query,
            "cache_head_shape": (1, plan.kv_lora_rank + plan.qk_rope_head_dim),
            "output_shape": (heads, view.q_len, plan.kv_lora_rank),
            "page_size": 0,
            "source_scope": "generic_dense_latent_online_attention",
        }),)
    if (plan.mla_variant == "latent_mqa" and plan.cache_kind == "window_compressed"
            and plan.head_dim == plan.qk_nope_head_dim + plan.qk_rope_head_dim):
        query = (view.q_len, heads, plan.head_dim)
        regions: JsonObject = {
            spec.region_key: cache_region_spec_to_legacy_dict(spec)
            for spec in model.cache_policy.cache_representations
        }
        # The compressor variant and the hardware generation, not a model name,
        # select the native sparse-MLA operator family.
        compressor_kind = stack_compressor_kind(model, plan)
        arch_family = machine.arch_family if machine is not None else ""
        if regions:
            return (("attention_tensor_view", {
                "kind": "mixed_quant_shared_kv", "query_shape": query, "output_shape": query,
                "query_dtype": model.activation_dtype, "output_dtype": model.activation_dtype,
                "cache_representations": regions,
                "original_cache_row_bytes": packed_region_row_bytes(
                    model, "window", plan.head_dim),
                "compressed_cache_row_bytes": packed_region_row_bytes(
                    model, "compressed_kv", plan.head_dim),
                "cache_head_shape": (1, plan.head_dim),
                "cache_dtype": cache_format(model, "window").dtype,
                "compressed_cache": plan.compress_ratio > 0,
                "compressor_kind": compressor_kind, "arch_family": arch_family,
            }),)
        return (("attention_tensor_view", {
            "query_dtype": query_dtype, "cache_dtype": cache_dtype, "output_dtype": query_dtype,
            "kind": "shared_kv",
            "query_shape": query, "output_shape": query,
            "cache_head_shape": (1, plan.head_dim),
            "compressed_cache": plan.compress_ratio > 0,
            "compressor_kind": compressor_kind, "arch_family": arch_family,
        }),)
    return ()


def owned_store_rows(
    rows_by_view: Iterable[int], views: Sequence[RequestView], parallel: ParallelSpec, block: int,
    *, contexts: Iterable[int] | None = None, rank_candidates: Iterable[int] | None = None,
    storage_degrees: Iterable[int] | None = None, ratio: int = 1,
) -> int:
    """Rows written by DCP-owned stores (rank-exact when ``rank_candidates`` is given)."""
    degrees = (
        [max(1, int(degree)) for degree in storage_degrees]
        if storage_degrees is not None
        else [store_dcp_degree(parallel, view.phase) for view in views]
    )
    starts = [int(view.context) for view in views] if contexts is None else list(contexts)
    max_degree = max(degrees, default=1)
    block = max(1, int(block))
    comp_ratio = max(1, int(ratio or 1))
    ranks = (
        tuple(int(rank) for rank in rank_candidates)
        if rank_candidates is not None else tuple(range(max_degree))
    )
    if not ranks:
        return 0
    best = 0
    for rank in ranks:
        total = 0
        for view, start, rows, degree in zip(views, starts, rows_by_view, degrees, strict=True):
            rows = max(0, int(rows))
            if not rows:
                continue
            ranges = view.query_ranges if contexts is None else ()
            if comp_ratio > 1:
                if degree <= 1:
                    if ranges:
                        total += sum(
                            completed_rows(int(start) + int(hi), comp_ratio)
                            - completed_rows(int(start) + int(lo), comp_ratio)
                            for lo, hi in ranges if int(hi) > int(lo)
                        )
                    else:
                        total += (
                            completed_rows(int(start) + rows, comp_ratio)
                            - completed_rows(int(start), comp_ratio)
                        )
                elif 0 <= rank < degree:
                    if ranges:
                        total += sum(
                            _owned_completed_rows_for_rank(int(start) + int(hi), comp_ratio, degree, block, rank)
                            - _owned_completed_rows_for_rank(int(start) + int(lo), comp_ratio, degree, block, rank)
                            for lo, hi in ranges if int(hi) > int(lo)
                        )
                    else:
                        total += (
                            _owned_completed_rows_for_rank(int(start) + rows, comp_ratio, degree, block, rank)
                            - _owned_completed_rows_for_rank(int(start), comp_ratio, degree, block, rank)
                        )
            elif degree <= 1:
                total += rows
            elif 0 <= rank < degree:
                if ranges:
                    total += sum(
                        owned_positions(
                            int(start) + int(lo), int(start) + int(hi) - 1,
                            degree, block, rank,
                        )
                        for lo, hi in ranges if int(hi) > int(lo)
                    )
                else:
                    total += owned_positions(
                        int(start), int(start) + rows - 1, degree, block, rank)
        best = max(best, total)
    return best
