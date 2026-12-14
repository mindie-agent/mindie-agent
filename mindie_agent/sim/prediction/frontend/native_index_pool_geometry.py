# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compute native index pool ownership, backing intervals, and traffic."""
from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, TypeVar

from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import AttentionTrafficPlan
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend.index_pool_builders import (
    ROW_SHARD_ALIAS,
    ROW_SHARD_OPTION,
    _selection_for,
    native_shard_sizes,
)
from mindie_agent.sim.prediction.frontend.native_indexer_work import (
    indexer_waves,
    pool_key_compulsory_union_bytes,
    resolve_pool_key_tiling,
)
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.hardware import Device
from mindie_agent.sim.schema.parallel import GlobalRank

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mindie_agent.sim.catalog.index_pool import PoolSelection
    from mindie_agent.sim.prediction.frontend.native_indexer_work import _PoolIndexerLedger
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec, RankCoord
    from mindie_agent.sim.schema.physical_mechanisms import MemoryHierarchySpec
    from mindie_agent.sim.schema.workload import RequestView

_Option = TypeVar("_Option")


def _candidate_pools(views: tuple[RequestView, ...], plan: LayerPlan) -> int:
    """Pool rows the selection can scan: the populated request cache extent."""
    pool = max(1, int(plan.index_kpool))
    return max((max(1, (int(view.kv_len) if plan.noncausal_attention
                        else int(view.context) + int(view.q_len)) // pool)
                for view in views), default=1)


def _explicit_width(options: Mapping[str, _Option] | None, runtime: Software | None) -> int | None:
    del runtime
    width: _Option | None = None if options is None else options.get(ROW_SHARD_OPTION)
    if width is None and options is not None:
        width = options.get(ROW_SHARD_ALIAS)
    if width is None:
        return None
    if not isinstance(width, int) or isinstance(width, bool) or width < 1:
        raise ModelingError("index_pool_row_shard_tp_invalid")
    return width


def _row_shard(
    views: tuple[RequestView, ...], plan: LayerPlan, *,
    options: Mapping[str, _Option] | None, runtime: Software | None,
) -> tuple[int, ...]:
    valid = tuple(v for v in views if not v.padding)
    rows = sum(v.q_len for v in valid)
    width = _explicit_width(options, runtime)
    if width is not None:
        q, r = divmod(rows, width)
        return tuple(q + (i < r) for i in range(width))
    parallel = (runtime.parallel if runtime is not None else None)
    if ((parallel.pcp if parallel is not None else 1) != 1 or (parallel.dcp if parallel is not None else 1) != 1
            or (runtime is not None and runtime.graph_mode not in {"none", "off", "disabled", "eager"}
                and (runtime.graph_capture_mode == "full" or
                     _captured(views, runtime)))):
        return (rows,)
    sizes: tuple[int, ...] = native_shard_sizes(valid, plan.index_kpool, (parallel.tp if parallel is not None else 1))
    return sizes


def _captured(views: tuple[RequestView, ...], runtime: Software) -> bool:
    from mindie_agent.sim.prediction.graph import GraphPolicy
    return GraphPolicy().select(views, runtime)[1] != "none"


def _view_owned_offsets(view: RequestView) -> tuple[tuple[int, int], ...]:
    ranges = tuple((int(start), int(end))
                   for start, end in (view.query_ranges or ())
                   if int(end) > int(start))
    return ranges or ((0, max(0, int(view.q_len))),)


def _wave_pool_geometry(
    views: tuple[RequestView, ...], plan: LayerPlan, local_tokens: int, pool_row_bytes: int,
    wave_rows: int, runtime: Software | None = None,
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[int, ...]]:
    """Per-wave distinct pool-cache bytes and exact scanned pools per wave."""
    from mindie_agent.sim.schema.runtime_features import canonical_prefix_cache_key

    pool = max(1, int(plan.index_kpool))
    waves: int = indexer_waves(local_tokens, wave_rows)
    shared = (runtime is not None
              and (runtime.prefix_cache_mode if runtime is not None else "private") == "shared"
              and (runtime.prefix_read_mode if runtime is not None else "auto") != "per_sequence")
    wave_reqs: list[dict[int, int]] = [{} for _ in range(waves)]
    wave_scanned: list[int] = [0 for _ in range(waves)]
    row_cursor = 0
    for req_idx, view in enumerate(views):
        if view.padding or int(view.q_len) <= 0:
            continue
        for start, end in _view_owned_offsets(view):
            for offset in range(start, end):
                visible = (int(view.kv_len) if plan.noncausal_attention
                           else int(view.context) + offset + 1)
                req_pools = max(0, visible // pool)
                wave = min(waves - 1, row_cursor // wave_rows)
                wave_scanned[wave] += req_pools
                prev = wave_reqs[wave].get(req_idx, 0)
                if req_pools > prev:
                    wave_reqs[wave][req_idx] = req_pools
                row_cursor += 1
    mte2_by_wave = []
    phys_by_wave = []
    for req_map in wave_reqs:
        mte2_pools = sum(req_map.values())
        mte2_by_wave.append(float(mte2_pools * pool_row_bytes))
        if not shared:
            phys_by_wave.append(float(mte2_pools * pool_row_bytes))
            continue
        shared_groups: dict[str, int] = {}
        private_pools = 0
        for req_idx, req_pools in req_map.items():
            view = views[req_idx]
            prefix = min(max(0, int(view.prefix_tokens or 0)),
                         max(0, int(view.context)))
            shared_pools = min(req_pools, prefix // pool)
            if shared_pools:
                key = canonical_prefix_cache_key(
                    "shared", view.prefix_cache_key)
                shared_groups[key] = max(shared_groups.get(key, 0), shared_pools)
            private_pools += req_pools - shared_pools
        phys_by_wave.append(float((sum(shared_groups.values()) + private_pools)
                                  * pool_row_bytes))
    return tuple(mte2_by_wave), tuple(phys_by_wave), tuple(wave_scanned)


def _apply_pool_prefix_reads_logical(
    node: LogicalOpNode, *, views: tuple[RequestView, ...], plan: LayerPlan, pool_row_bytes: int,
    runtime: Software | None, hierarchy: MemoryHierarchySpec, kv_hbm_bytes: float, kv_mte2_bytes: float,
) -> tuple[LogicalOpNode, float | None]:
    """Apply L2 residency to distinct complete pool rows on a pure SSA ``LogicalOpNode``."""
    from mindie_agent.sim.prediction.lowering import is_raw_eager
    from mindie_agent.sim.schema.runtime_features import canonical_prefix_cache_key

    if ((runtime.prefix_cache_mode if runtime is not None else "private") != "shared"
            or (runtime.prefix_read_mode if runtime is not None else "auto") == "per_sequence"
            or is_raw_eager(runtime)):
        if runtime is not None and runtime.prefix_cache_mode == "shared":
            return replace(
                node, provenance=node.provenance.with_entry("prefix_read_reason", "sparse_selected_rows_unknown"),
            ), None
        return node, None
    pool = max(1, int(plan.index_kpool))
    shared_groups: dict[str, int] = {}
    private_pools = 0
    for view in views:
        if view.padding or int(view.q_len) <= 0:
            continue
        last_offset = max((end for _, end in _view_owned_offsets(view)), default=int(view.q_len))
        extent = int(view.kv_len) if plan.noncausal_attention else int(view.context) + last_offset
        complete_pools = max(0, extent // pool)
        prefix = min(max(0, int(view.prefix_tokens or 0)), max(0, int(view.context)))
        shared_pools = min(complete_pools, prefix // pool)
        if shared_pools:
            key = canonical_prefix_cache_key("shared", view.prefix_cache_key)
            shared_groups[key] = max(shared_groups.get(key, 0), shared_pools)
        private_pools += complete_pools - shared_pools
    working_set = min(float(kv_mte2_bytes),
                      float(sum(shared_groups.values()) + private_pools) * float(pool_row_bytes))
    retained = min(working_set, float(hierarchy.effective_l2_bytes))
    spill = max(0.0, 1.0 - retained / working_set) if working_set else 0.0
    external = min(float(kv_hbm_bytes),
                   working_set + max(0.0, float(kv_mte2_bytes) - working_set) * spill)
    attention = node.execution.attention
    traffic = attention.attention_traffic_plan.value_or(AttentionTrafficPlan())
    updated = replace(
        node,
        execution=replace(
            node.execution,
            attention=replace(
                attention,
                cert_kv_hbm_read_bytes=Slot.of(external),
                attention_traffic_plan=Slot.of(replace(traffic, cache_read_bytes=Slot.of(kv_mte2_bytes))),
            ),
        ),
        provenance=node.provenance.with_entry(
            "prefix_read_reason", "shared_sparse_candidate_working_set_with_l2_spill",
        ),
    )
    return updated, external


def _machine_aic_and_arch(machine: Hardware | None, runtime: Software | None) -> tuple[int, str]:
    """Resolve physical AIC count and arch family from ``machine`` / ``runtime``."""
    aics = 0
    arch_fam = "A5"
    if machine is not None:
        m_fam = str(machine.arch_family or "").strip().upper()
        if m_fam:
            arch_fam = m_fam
        dies = tuple(machine.dies or ())
        if dies:
            aics = max(1, int(dies[0].compute_units or 0))
            if not m_fam:
                ca = dies[0].compute_arch
                preset = ca.preset if ca is not None else ""
                if preset == "npu_arch_2201":
                    arch_fam = "A3"
                elif preset == "npu_arch_3510":
                    arch_fam = "A5"
        if aics <= 0:
            aics = machine.compute_units if isinstance(machine, Device) else 0
    if runtime is not None and machine is None:
        r_fam = runtime.stack_context.target_arch
        if r_fam:
            arch_fam = r_fam
    if aics <= 0:
        aics = DEFAULT_ARCH22_AIC_COUNT if arch_fam in {"A2", "A3"} else DEFAULT_ARCH35_AIC_COUNT
    return aics, arch_fam


def _collect_pool_intervals(
    views: tuple[RequestView, ...], plan: LayerPlan, pool_row_bytes: int, runtime: Software | None = None,
) -> tuple[tuple[str, int, int], ...]:
    """Build physical pool-cache byte intervals across requests for compulsory union."""
    from mindie_agent.sim.schema.runtime_features import canonical_prefix_cache_key

    pool = max(1, int(plan.index_kpool))
    shared = (
        runtime is not None
        and (runtime.prefix_cache_mode if runtime is not None else "private") == "shared"
        and (runtime.prefix_read_mode if runtime is not None else "auto") != "per_sequence"
    )
    intervals: list[tuple[str, int, int]] = []
    for view in views:
        if view.padding or int(view.q_len) <= 0:
            continue
        last_offset = max((end for _, end in _view_owned_offsets(view)), default=int(view.q_len))
        extent = int(view.kv_len) if plan.noncausal_attention else int(view.context) + last_offset
        req_pools = max(0, extent // pool)
        if req_pools <= 0:
            continue
        if shared:
            prefix = min(max(0, int(view.prefix_tokens or 0)), max(0, int(view.context)))
            shared_pools = min(req_pools, prefix // pool)
            if shared_pools > 0:
                skey = f"shared:{canonical_prefix_cache_key('shared', view.prefix_cache_key)}"
                intervals.append((skey, 0, int(shared_pools * pool_row_bytes)))
            if req_pools > shared_pools:
                intervals.append((
                    f"req:{view.request_id}",
                    int(shared_pools * pool_row_bytes),
                    int(req_pools * pool_row_bytes),
                ))
        else:
            intervals.append((f"req:{view.request_id}", 0, int(req_pools * pool_row_bytes)))
    return tuple(intervals)


def _pool_ledger(
    views: tuple[RequestView, ...], plan: LayerPlan, quant: QuantSpec,
    local_tokens: int, output_width: int, pool_row_bytes: int, *,
    runtime: Software | None = None, hierarchy: MemoryHierarchySpec | None = None,
    machine: Hardware | None = None, return_value: bool = False,
) -> tuple[tuple[PoolSelection, ...], _PoolIndexerLedger]:
    selections: list[PoolSelection] = []
    for view in views:
        selection: PoolSelection = _selection_for(view, plan)
        selections.append(selection)
    geometry = tuple(selections)
    heads, width, pool = plan.index_heads, plan.index_dim, plan.index_kpool
    request_s1_s2: list[tuple[int, int]] = []
    for view in views:
        if view.padding or int(view.q_len) <= 0:
            continue
        last_offset = max((end for _, end in _view_owned_offsets(view)), default=int(view.q_len))
        extent = int(view.kv_len) if plan.noncausal_attention else int(view.context) + last_offset
        request_s1_s2.append((int(view.q_len), max(0, extent // max(1, pool))))
    aic_count, arch_fam = _machine_aic_and_arch(machine, runtime)
    tiling = resolve_pool_key_tiling(
        query_rows=int(local_tokens),
        request_s1_s2=tuple(request_s1_s2),
        topk=int(plan.index_topk),
        pool_size=int(pool),
        aic_count=aic_count,
        arch_family=arch_fam,
    )
    resolved_wave_rows = int(tiling["wave_rows"])
    waves = int(tiling["waves"])
    score_dtype = (
        FP8_INDEX_DTYPE if quant.index_dtype in FP8_INDEX_DTYPES else str(quant.index_dtype)
    )
    mte2_by_wave, _phys_by_wave, scanned_by_wave = _wave_pool_geometry(
        views, plan, local_tokens, pool_row_bytes, resolved_wave_rows, runtime=runtime)
    pool_intervals = _collect_pool_intervals(views, plan, pool_row_bytes, runtime=runtime)
    compulsory_pool_hbm, _ = pool_key_compulsory_union_bytes(pool_intervals)
    mean_wave_cache = sum(mte2_by_wave) / float(max(1, waves))
    wave_score_pairs = tuple(float(scanned * heads) for scanned in scanned_by_wave)
    max_visible_pools = max((s2 for _, s2 in request_s1_s2), default=0)
    idx_cols = int(plan.index_topk) + max(1, int(pool)) - 1
    val_cols = (int(plan.index_topk) // max(1, int(pool))) if return_value else 0
    output_bytes = float(local_tokens) * float(idx_cols * INT32_BYTES + val_cols * FP32_BYTES)
    sort_selected = (not bool(tiling["all_tail"])) and (max_visible_pools > int(tiling["sparse_count"]))
    ledger: _PoolIndexerLedger = {
        "query_rows": int(local_tokens),
        "score_dtype": score_dtype,
        "wave_rows": resolved_wave_rows,
        "waves": waves,
        "heads": heads,
        "width": width,
        "sparse_count": int(tiling["sparse_count"]),
        "sort_selected": sort_selected,
        "compulsory_pool_hbm_bytes": float(compulsory_pool_hbm),
        "output_width": int(output_width),
        "index_output_width": idx_cols,
        "pool_row_bytes": int(pool_row_bytes),
        "score_pairs": float(sum(g.scanned_pools for g in geometry) * heads),
        "wave_score_pairs": wave_score_pairs,
        "scanned_pools_by_wave": scanned_by_wave,
        "wave_cache_bytes": float(mean_wave_cache),
        "wave_cache_bytes_by_wave": mte2_by_wave,
        # BF16 has no descales; FP8 pool scales are already inside pool_row_bytes
        # and per-query descales are billed per active query row on AIV in _pool_wave_work.
        "wave_descale_bytes": 0.0,
        "weight_bytes": float(heads * width * int(dtype_bytes(score_dtype)) + heads * FP32_BYTES),
        "output_bytes": output_bytes,
    }
    return geometry, ledger


def _shard_rank_from_coord(coord: RankCoord, parallel: ParallelSpec | None, divisor: int) -> int:
    """Project a typed ``RankCoord`` onto the active row-shard lane in ``[0, divisor)``."""
    tp = max(1, int((parallel.tp if parallel is not None else 1) or 1))
    if tp >= divisor:
        return coord.tp_lane % divisor
    dp = max(1, int((parallel.dp if parallel is not None else 1) or 1))
    if dp * tp >= divisor:
        return ((coord.replica % dp) * tp + coord.tp_lane) % divisor
    return (coord.replica * tp + coord.tp_lane) % divisor


def resolve_row_shard_rank(
    options: Mapping[str, _Option], divisor: int, *, physical_rank: int | None = None,
    parallel: ParallelSpec | None = None, machine: Hardware | None = None,
) -> int:
    """Resolve local-TP row-shard rank from explicit override or ``RankCoord`` placement."""
    if "row_shard_rank" in options:
        rank = options["row_shard_rank"]
        if not isinstance(rank, int) or type(rank) is not int or not 0 <= rank < divisor:
            raise ModelingError("index_pool_row_shard_rank_out_of_range")
        return rank
    if divisor <= 1 or physical_rank is None:
        return 0
    if type(physical_rank) is not int or physical_rank < 0:
        raise ModelingError("index_pool_row_shard_rank_out_of_range")
    if machine is not None and parallel is not None and len(machine.dies) >= parallel.world_size:
        placement = machine.validate_placement(parallel)
        global_rank = GlobalRank(physical_rank)
        if global_rank in placement.active_ranks:
            coord = placement.coord_for_physical_rank(global_rank)
            return _shard_rank_from_coord(coord, parallel, divisor)
    tp = max(1, int((parallel.tp if parallel is not None else 1) or 1)) if parallel is not None else 0
    if tp >= divisor:
        return (physical_rank % tp) % divisor
    return physical_rank % divisor


FP8_INDEX_DTYPE = "fp8_e4m3"


FP8_INDEX_DTYPES = frozenset({"fp8", FP8_INDEX_DTYPE})


FP32_BYTES = int(dtype_bytes("fp32"))


INT32_BYTES = int(dtype_bytes("int32"))


DEFAULT_ARCH22_AIC_COUNT = 20


DEFAULT_ARCH35_AIC_COUNT = 32
