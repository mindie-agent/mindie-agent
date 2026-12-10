# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Executable Tier K2 CATLASS schedules.

[Role] Lower tiled matrix, split-K, epilogue and SIMT specializations.
[Invariants] K slices partition the product. GM, on-chip and engine work
  retain distinct boundaries and actual tile tails.
[Timeouts & Locks] Finite declared tile/ring schedules. No I/O or locks.
[Side-Effect Policy] Uses the shared CPU runtime and optional admission view.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

from mindie_agent.sim.ir.bindings import canonical_sha256, parse_dtype_code
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.program.stages import Stage
from mindie_agent.sim.prediction.runtime.l2_residency import AdmissionMemoryView
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import DatapathCapabilitySpec

from ._catlass_periodic import lower_catlass_periodic, supports_exact_periodic_catlass
from ._catlass_streaming import (
    STREAMING_PANEL_MICRO_THRESHOLD,
    _MatrixLowerer,
    _partial,
    _ProductTile,
    _reduce_partials,
    _TilePart,
    lower_catlass_streaming,
)
from .catlass_catalog import (
    _SUBBLOCK_SPLIT,
    GATHER_SCATTER_POLICIES,
    STREAMK_PARTIAL_SLOTS_PER_CORE,
    CatlassProblem,
    _cube_dtype,
    _is_simt_matrix,
    _workspace_bytes,
    dtype_name,
    finalize_routing_column_slices,
    grouped_start_cores,
    packed_bytes,
    streamk_partition,
)
from .catlass_catalog import (
    solve_catlass_tile as solve_catlass_tile,
)
from .contracts import (
    CatlassKernelSpec,
    SemanticWorkItem,
    SemanticWorkKind,
    TemplateLoweringResult,
    ceil_div,
    eligible_matrix_engines,
)
from .fuse_region import Lowering, _RecipeContextLike

_PURE_LOWER_CACHE_SIZE = 128


def _normal_waves_by_owner(
    lowerer: _MatrixLowerer, start: int, stop: int, after: tuple[str, ...],
) -> dict[int, str]:
    owner_done: dict[int, str] = {}
    if lowerer.spec.dispatch_policy == "MmadPingpongMutex":
        for i in range(start, stop):
            tile = lowerer.tile(i)
            owner_done[tile.owner] = lowerer.ordinary(tile, after)
        return owner_done
    for i in range(start, stop):
        tile = lowerer.tile(i)
        deps = (owner_done[tile.owner],) if tile.owner in owner_done else after
        owner_done[tile.owner] = lowerer.ordinary(tile, deps)
    return owner_done


def _normal_waves(
    lowerer: _MatrixLowerer, start: int, stop: int, after: tuple[str, ...],
) -> tuple[str, ...]:
    owner_done = _normal_waves_by_owner(lowerer, start, stop, after)
    return tuple(owner_done.values()) or after


def _split_schedule(lowerer: _MatrixLowerer, launch: str, blocks: int) -> None:
    spec, plan = lowerer.spec, lowerer.plan
    parts: defaultdict[int, list[_TilePart]] = defaultdict(list)
    if spec.scheduler == "streamk":
        partition = streamk_partition(blocks, lowerer.gk, spec.aic_budget)
        if not partition.b_sk:
            _normal_waves(lowerer, 0, blocks, (launch,))
            return
        final = max(0, partition.b_norm - spec.aic_budget)
        pre_by_owner = _normal_waves_by_owner(lowerer, 0, final, (launch,))
        stride = packed_bytes(lowerer.tn, spec.dtype_acc)
        tile_bytes = lowerer.tm * stride
        for core, (start, end) in enumerate(partition.intervals):
            after = (pre_by_owner[core],) if core in pre_by_owner else (launch,)
            for part in range(partition.partial_counts[core]):
                block, panel = divmod(start, lowerer.gk)
                stop = min(end, (block + 1) * lowerer.gk)
                tile = replace(lowerer.tile(partition.b_norm + block), owner=core)
                offset = (core * STREAMK_PARTIAL_SLOTS_PER_CORE + part) * tile_bytes
                _partial(lowerer, parts, block, tile, range(panel, panel + stop - start), after, offset, stride)
                after = (parts[block][-1][1],)
                start = stop
        counters = {"streamk_partial_count": partition.partial_count}
        signal = plan.add(Stage(
            "cross_core_set_flag", after=tuple(row[1] for group in parts.values() for row in group),
            metadata=counters,
        ))
        _normal_waves(lowerer, final, partition.b_norm, (signal,))
    else:
        base, rem = divmod(lowerer.gk, spec.splitk_factor)
        owner_done: dict[int, str] = {}
        stride = packed_bytes(lowerer.p.n, spec.dtype_acc)
        matrix_bytes = lowerer.p.m * stride
        for split in range(spec.splitk_factor):
            start = split * base + min(split, rem)
            stop = start + base + (split < rem)
            for block in range(blocks):
                owner = (split * blocks + block) % spec.aic_budget
                tile = replace(lowerer.tile(block), owner=owner)
                offset = split * matrix_bytes + tile.row * stride + packed_bytes(tile.col, spec.dtype_acc)
                _partial(lowerer, parts, block, tile, range(start, stop),
                         (owner_done.get(owner, launch),), offset, stride)
                owner_done[owner] = parts[block][-1][1]
        signal = plan.add(Stage("cross_core_set_flag", after=tuple(owner_done.values())))
    _reduce_partials(lowerer, parts, signal)


def _estimated_panel_micros(spec: CatlassKernelSpec, p: CatlassProblem) -> int:
    """Estimate total unrolled K-panel micro steps for streaming threshold selection."""
    tm, tn, tk = spec.l1_tile_shape
    l0k = spec.l0_tile_shape[-1]
    n_cols = p.n // 2 if spec.epilogue_kind == "grouped_swiglu_mx_quant" else p.n
    if p.groups:
        blocks = sum(ceil_div(rows, tm) for rows in p.groups) * ceil_div(n_cols, tn)
    else:
        blocks = ceil_div(p.m, tm) * ceil_div(n_cols, tn)
    return blocks * ceil_div(p.k, tk) * ceil_div(tk, l0k)


_PURE_LOWER_CACHE: dict[tuple[CatlassKernelSpec, CatlassProblem, str, int, str], TemplateLoweringResult] = {}


def lower_catlass_spec(
    spec: CatlassKernelSpec, problem: CatlassProblem, datapath: DatapathCapabilitySpec, *,
    context: Slot[_RecipeContextLike] = EMPTY_SLOT, memory_view: Slot[AdmissionMemoryView] = EMPTY_SLOT,
    die: int = 0, live_admission: bool = False, region_id: str = "",
) -> TemplateLoweringResult:
    """Lower a concrete specialization and return its executable audit record."""
    if not context.present and not memory_view.present and not live_admission:
        key = (spec, problem, canonical_sha256(datapath), die, region_id)
        if key in _PURE_LOWER_CACHE:
            return _PURE_LOWER_CACHE[key]
        result = _lower_catlass_impl(
            spec, problem, datapath, context=context, memory_view=memory_view, die=die,
            live_admission=False, region_id=region_id,
        )
        if len(_PURE_LOWER_CACHE) >= _PURE_LOWER_CACHE_SIZE:
            _PURE_LOWER_CACHE.pop(next(iter(_PURE_LOWER_CACHE)))
        _PURE_LOWER_CACHE[key] = result
        return result
    return _lower_catlass_impl(
        spec, problem, datapath, context=context, memory_view=memory_view, die=die,
        live_admission=live_admission, region_id=region_id,
    )


def _lower_finalize_routing_groups(lowerer: _MatrixLowerer, launch: str) -> None:
    p, spec = lowerer.p, lowerer.spec
    col_slices = finalize_routing_column_slices(p.n, lowerer.tn, spec.aic_budget)
    row_start = 0
    owner_done: dict[int, str] = {}
    for index, rows in enumerate(p.groups):
        if not rows:
            continue
        for core, col_start, col_w in col_slices:
            for m_idx in range(ceil_div(rows, lowerer.tm)):
                row = m_idx * lowerer.tm
                tile = _ProductTile(
                    index, row_start + row, row, col_start,
                    min(lowerer.tm, rows - row), col_w, core, rows,
                )
                owner_done[core] = lowerer.ordinary(tile, (owner_done.get(core, launch),))
        row_start += rows


def _lower_catlass_impl(
    spec: CatlassKernelSpec, p: CatlassProblem, datapath: DatapathCapabilitySpec, *,
    context: Slot[_RecipeContextLike], memory_view: Slot[AdmissionMemoryView], die: int,
    live_admission: bool, region_id: str,
) -> TemplateLoweringResult:
    solution = solve_catlass_tile(spec, p, datapath, memory_view=memory_view, die=die)
    expected = _workspace_bytes(spec.template_id, p, spec.l1_tile_shape, spec.aic_budget,
                                spec.splitk_factor, spec.dispatch_policy, spec.epilogue_kind)
    if spec.workspace_bytes != expected:
        raise ModelingError(f"catlass_workspace_mismatch:{spec.workspace_bytes}:{expected}")
    if _estimated_panel_micros(spec, p) >= STREAMING_PANEL_MICRO_THRESHOLD and spec.epilogue_kind != "finalize_routing":
        if supports_exact_periodic_catlass(spec, p, live_admission=live_admission):
            return lower_catlass_periodic(
                spec, p, datapath, solution,
                context=context, memory_view=memory_view, die=die,
                live_admission=live_admission, region_id=region_id,
            )
        return lower_catlass_streaming(
            spec, p, datapath, solution,
            context=context, memory_view=memory_view, die=die,
            live_admission=live_admission, region_id=region_id,
        )
    plan = Lowering(
        datapath, context=context, memory_view=memory_view,
        die=die, live_admission=live_admission,
    )
    lowerer = _MatrixLowerer(plan, spec, p)
    launch = plan.launch()
    if spec.dispatch_policy in GATHER_SCATTER_POLICIES or spec.epilogue_kind == "finalize_routing":
        prefix = "finalize" if spec.epilogue_kind == "finalize_routing" else "simt"
        launch = lowerer.zero_destination(launch, prefix=prefix)
    blocks = ceil_div(p.m, lowerer.tm) * ceil_div(p.n, lowerer.tn)
    if spec.scheduler == "grouped_slice_m":
        if spec.epilogue_kind == "finalize_routing":
            _lower_finalize_routing_groups(lowerer, launch)
        else:
            n_cols = p.n // _SUBBLOCK_SPLIT if spec.epilogue_kind == "grouped_swiglu_mx_quant" else p.n
            row_start = 0
            owner_done: dict[int, str] = {}
            schedules = iter(grouped_start_cores(p.groups, n_cols, lowerer.tm, lowerer.tn, spec.aic_budget))
            for rows in p.groups:
                if not rows:
                    continue
                index, start, loops = next(schedules)
                for task in range(loops):
                    tile = lowerer.tile(
                        task, group=index, group_start=row_start, rows=Slot.of(rows),
                        start_core=start, n_cols=Slot.of(n_cols),
                    )
                    owner_done[tile.owner] = lowerer.ordinary(tile, (owner_done.get(tile.owner, launch),))
                row_start += rows
    elif spec.dispatch_policy == "MatmulGatherScatterSimt":
        lowerer.simt_gather_scatter((launch,))
    elif spec.scheduler in {"streamk", "multi_core_splitk"}:
        _split_schedule(lowerer, launch, blocks)
    else:
        _normal_waves(lowerer, 0, blocks, (launch,))
    for rings in lowerer.owner_rings.values():
        for ring in rings:
            plan.add_ring(ring, after=(launch,))
    rid = region_id or spec.template_id
    semantic = [SemanticWorkItem(
        rid + ":matrix", "matrix_mac", parse_dtype_code(_cube_dtype(spec)), 2 * p.m * p.n * p.k,
        eligible_matrix_engines(p, datapath), (spec.scheduler,),
    )]
    kinds: dict[str, SemanticWorkKind] = {
        "vec_alu": "vector_alu", "vec_sfu": "vector_sfu",
        "vec_reduce": "vector_reduce", "aiv_simt": "vector_alu",
    }
    semantic.extend(
        SemanticWorkItem(rid + ":" + pipe, kinds[pipe], parse_dtype_code(dtype_name(spec.dtype_acc)), int(ops),
                         ("aiv_simt",) if pipe == "aiv_simt" else ("aiv_simd",), (spec.scheduler,))
        for pipe, ops in plan.vector.items() if ops
        and not (pipe == "aiv_simt" and _is_simt_matrix(spec))
        and not (pipe == "vec_reduce" and spec.scheduler in {"streamk", "multi_core_splitk"})
    )
    return plan.result("K2", rid, (rid,), spec, semantic, solution)
