# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Bounded-ring streaming CATLASS lowering and execution.

[Role] Lower and execute large CATLASS schedules (many tiles or deep K loops)
  using exact panel stages emitted through a bounded wave/ring window while
  immediately retiring completed stages, patterns, and dependency records.
[Invariants] Emits the exact same panel stages, ring credits, owner-specific
  SRAM grants, L2 residency updates, and FusedRegionSummary totals as eager
  unrolling while keeping peak RSS O(active wave * ring window).
[Timeouts & Locks] Finite caller-declared tile/ring schedules; no I/O or locks.
[Side-Effect Policy] Lowering mutates only private admission snapshots;
  execution mutates only the supplied Engine and optional live admission view.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from mindie_agent.sim.ir.bindings import parse_dtype_code
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.program.stages import (
    Stage,
    _declares_no_work,
    scope_allocations,
)
from mindie_agent.sim.prediction.runtime.engine import Engine
from mindie_agent.sim.prediction.runtime.engine_types import Allocation, Event
from mindie_agent.sim.prediction.runtime.l2_residency import AdmissionMemoryView
from mindie_agent.sim.prediction.runtime.memory_physics import (
    AddressRun,
    BurstTurnRule,
    HbmBusSpec,
    MemoryAccessPattern,
    ReuseKey,
)
from mindie_agent.sim.prediction.runtime.ring_buffer import RingBuffer, lower_generation
from mindie_agent.sim.prediction.runtime.stage import ProgramRuntime
from mindie_agent.sim.prediction.runtime.tile_solver import TileSolution
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import DatapathCapabilitySpec
from mindie_agent.sim.schema.device_input import MemoryAccessSpec, StarsSpec

from .catlass_catalog import (
    _SUBBLOCK_SPLIT,
    A8W4_PROLOGUE_B,
    GATHER_SCATTER_AIV_MAX_K,
    GATHER_SCATTER_FULL_LOAD_A,
    GATHER_SCATTER_POLICIES,
    MX_SCALE_GROUP,
    SIMT_WARP_SIZE,
    STREAMK_PARTIAL_SLOTS_PER_CORE,
    CatlassProblem,
    _compute_b,
    _cube_dtype,
    _is_simt_matrix,
    _issued_ops,
    _paired_aiv,
    _scale,
    dtype_name,
    grouped_start_cores,
    packed_bytes,
    should_elide_l1_reload,
    streamk_partition,
    swizzle_block_coord,
    validate_operand_precisions,
)
from .contracts import (
    CatlassKernelSpec,
    FusedRegionDelivery,
    FusedRegionSummary,
    SemanticWorkItem,
    SemanticWorkKind,
    TemplateLoweringResult,
    _union_obligations,
    ceil_div,
    eligible_matrix_engines,
    evg_order,
)
from .fuse_region import Lowering, _RecipeContextLike
from .fuse_region_live import _LiveAccess, _LiveAllocation, _LiveObligations, _LiveTracking
from .tile_geometry import ring_credit

#: Panel-micro threshold above which CATLASS switches to bounded-ring streaming.
STREAMING_PANEL_MICRO_THRESHOLD = 2048
#: Maximum panels emitted per streaming wave window across active cores.
_WAVE_PANEL_BUDGET = 256
#: Extra safety margin above max ring depth for zero-bubble K-chunk triggers.
_RING_TRIGGER_MARGIN = 1
_ANY_SINK_TRIGGER = ("__any_sink__",)


A8W4_PROLOGUE_SUBBLOCK_ALIGNMENT = 32
_MX_SCALE_C0_ELEMS = 2
_SFU_NODES = {"exp": 1, "sqrt": 1, "rsqrt_fast": 1, "silu": 1}
_ALU_NODES = {"relu": 1, "leaky_relu": 2, "silu": 2, "cast": 1, "mul": 1, "muls": 1, "add": 1}


def _mx_scale_group_span(k0: int, k_len: int) -> tuple[int, int]:
    """Return ``(first_group, group_count)`` touched by ``[k0, k0 + k_len)``."""
    if k_len <= 0:
        return 0, 0
    g_lo = k0 // MX_SCALE_GROUP
    g_hi = (k0 + k_len - 1) // MX_SCALE_GROUP
    return g_lo, g_hi - g_lo + 1


def _mx_scale_runs(
    outer_start: int, outer_count: int, outer_total: int,
    g_lo: int, g_count: int, k_scales_total: int, *, k_contiguous: bool,
) -> tuple[AddressRun, ...]:
    """Build exact ``MakeMxScaleLayout`` (``ELE_NUM_PER_C0 = 2``) GM scale runs."""
    if k_contiguous:
        stride = ceil_div(k_scales_total, _MX_SCALE_C0_ELEMS) * _MX_SCALE_C0_ELEMS
        return (AddressRun(outer_start * stride + g_lo, outer_count, g_count, stride),)
    pair_stride = outer_total * _MX_SCALE_C0_ELEMS
    g_hi = g_lo + g_count
    runs: list[AddressRun] = []
    if g_lo % _MX_SCALE_C0_ELEMS:
        runs.append(AddressRun(
            (g_lo // _MX_SCALE_C0_ELEMS) * pair_stride + outer_start * _MX_SCALE_C0_ELEMS + 1,
            outer_count, 1, _MX_SCALE_C0_ELEMS,
        ))
    p_lo = ceil_div(g_lo, _MX_SCALE_C0_ELEMS)
    p_hi = g_hi // _MX_SCALE_C0_ELEMS
    if p_hi > p_lo:
        runs.append(AddressRun(
            p_lo * pair_stride + outer_start * _MX_SCALE_C0_ELEMS,
            p_hi - p_lo, outer_count * _MX_SCALE_C0_ELEMS, pair_stride,
        ))
    if g_hi % _MX_SCALE_C0_ELEMS and (g_hi - 1) >= g_lo and (g_hi - 1) >= p_lo * _MX_SCALE_C0_ELEMS:
        runs.append(AddressRun(
            (g_hi // _MX_SCALE_C0_ELEMS) * pair_stride + outer_start * _MX_SCALE_C0_ELEMS,
            outer_count, 1, _MX_SCALE_C0_ELEMS,
        ))
    return tuple(runs)


@dataclass(frozen=True, slots=True)
class _ProductTile:
    group: int
    row: int
    group_row: int
    col: int
    m: int
    n: int
    owner: int
    group_rows: int


class _MatrixLowerer:
    def __init__(self, plan: Lowering, spec: CatlassKernelSpec, problem: CatlassProblem) -> None:
        self.plan = plan
        self.spec = spec
        self.p = problem
        self.tm, self.tn, self.tk = spec.l1_tile_shape
        self.micro_k = spec.l0_tile_shape[-1]
        self.gk = ceil_div(problem.k, self.tk)
        self.resident: dict[tuple[int, str, int], tuple[str, int, int, int, int]] = {}
        self.l1_generations: defaultdict[tuple[int, str], int] = defaultdict(int)
        self.owner_rings: dict[int, tuple[RingBuffer, ...]] = {}
        self.owner_generation: defaultdict[int, int] = defaultdict(int)
        self.owner_micro: defaultdict[int, int] = defaultdict(int)
        self.mma_tail: dict[int, str] = {}
        self.fixpipe_tail: dict[int, str] = {}
        self._tile_index = 0

    def tile(
        self, index: int, *, group: int = 0, group_start: int = 0,
        rows: Slot[int] = EMPTY_SLOT, start_core: int = 0, n_cols: Slot[int] = EMPTY_SLOT,
    ) -> _ProductTile:
        m = rows.value_or(self.p.m)
        n = n_cols.value_or(self.p.n)
        mi, ni = swizzle_block_coord(
            index, ceil_div(m, self.tm), ceil_div(n, self.tn),
            self.spec.swizzle_direction, self.spec.swizzle_offset,
        )
        row, col = mi * self.tm, ni * self.tn
        owner_budget = self.spec.aiv_budget if _is_simt_matrix(self.spec) else self.spec.aic_budget
        return _ProductTile(group, group_start + row, row, col,
                            min(self.tm, m - row), min(self.tn, n - col),
                            (index + start_core) % owner_budget, m)

    def _rect(
        self, tensor: str, dtype: str, row: int, col: int, rows: int, cols: int, full_row: int, *,
        name: str, owner: int, pipe: Literal["mte2_aic", "mte2_aiv"], after: tuple[str, ...], bypass: bool = False,
        allocation: Slot[str] = EMPTY_SLOT,
    ) -> str:
        layout = self.spec.layout_a if tensor == self.p.a_id else self.spec.layout_b
        if layout == "ColumnMajor":
            row, col, rows, cols = col, row, cols, rows
            full_row = self.p.m if tensor == self.p.a_id else self.p.k
        elif layout != "RowMajor":
            raise ModelingError(f"catlass_address_layout_unsupported:{layout}")
        # Each packed row starts at its own independently aligned bit offset.
        stride = packed_bytes(full_row, dtype)
        width = packed_bytes(col + cols, dtype) - packed_bytes(col, dtype)
        if width != packed_bytes(cols, dtype):
            raise ModelingError("catlass_packed_tile_unaligned")
        base = self.p.b_base_byte if tensor == self.p.b_id else 0
        run = AddressRun(base + row * stride + packed_bytes(col, dtype), rows, width, stride, layout)
        version = Slot.of(self.p.b_version) if tensor == self.p.b_id else EMPTY_SLOT
        return self.plan.access(
            name, allocation.value_or(tensor), width * rows, runs=Slot.of((run,)), owner=owner, pipe=pipe,
            after=after, bypass=bypass, version=version,
        )

    def _fill(
        self, name: str, tile: _ProductTile, k_start: int, k_len: int, operand: str,
        after: tuple[str, ...], ring: RingBuffer, generation: int,
    ) -> tuple[str, ...]:
        p, s, core = self.p, self.spec, tile.owner
        validate_operand_precisions(s, p)
        a = operand == "a"
        tensor, dtype, row, col, rows, cols, width = (
            (p.a_id, p.dtype_a, tile.row, k_start, tile.m, k_len, p.k) if a else
            (p.b_id, p.dtype_b, k_start, tile.col, k_len, tile.n, p.n)
        )
        allocation = tensor if a or not p.groups else f"{tensor}:expert:{tile.group}"
        cache_bypass = not a and (s.l2_cache_hint_b == "disable" or (
            s.scheduler == "grouped_slice_m" and ceil_div(tile.group_rows, self.tm) == 1
        ))
        location = (allocation, row, col, rows, cols)
        lane = (core, operand)
        slot = self.l1_generations[lane] % ring.depth
        self.l1_generations[lane] += 1
        previous = self.resident.get((*lane, slot))
        credit = ring_credit(ring, generation)
        deps = (*after, credit)
        elide = False
        if previous is not None:
            previous_allocation, prev_row, prev_col, prev_rows, prev_cols = previous
            elide = should_elide_l1_reload(
                previous_allocation, (prev_row, prev_col, prev_rows, prev_cols),
                allocation, (row, col, rows, cols), s.enable_l1_resident,
            )
        if elide:
            return deps
        self.resident[*lane, slot] = location
        if a and s.dispatch_policy == GATHER_SCATTER_FULL_LOAD_A:
            vector = self._aiv(tile, direct=True)
            indices = self._index_read(f"{name}:gather", tile, deps, vector)
            aiv_gather = p.k <= GATHER_SCATTER_AIV_MAX_K
            stride = packed_bytes(k_len, dtype)
            read = self.plan.access(
                f"{name}:gm_a", tensor, tile.m * stride, after=(indices,),
                owner=vector if aiv_gather else core, pipe="mte2_aiv" if aiv_gather else "mte2_aic",
                runs=Slot.of(tuple(AddressRun(i * stride, 1, stride, stride) for i in self._physical_rows(tile))),
            )
            if aiv_gather:
                read = self.plan.work(f"{name}:gather_to_l1", "mte3", tile.m * stride, after=(read,), owner=vector)
            return (read,)
        if not a and s.prologue_b.value_or("") == A8W4_PROLOGUE_B:
            deps = self._expand_b(name, tile, row, rows, allocation, deps, cache_bypass)
        else:
            deps = (self._rect(
                tensor, dtype, row, col, rows, cols, width,
                name=f"{name}:gm_{operand}", allocation=Slot.of(allocation), owner=core, pipe="mte2_aic",
                after=deps, bypass=cache_bypass,
            ),)
        if s.mx_scale_group and (k_start // self.tk) % s.l1_scale_factor_k == 0:
            k_scale_len = min(self.tk * s.l1_scale_factor_k, p.k - k_start)
            g_lo, sc = _mx_scale_group_span(k_start, k_scale_len)
            k_scales_total = ceil_div(p.k, MX_SCALE_GROUP)
            outer_start, outer_count, outer_total = (row, rows, p.m) if a else (col, cols, p.n)
            k_contiguous = (s.layout_a == "RowMajor") if a else (s.layout_b == "ColumnMajor")
            runs = _mx_scale_runs(
                outer_start, outer_count, outer_total, g_lo, sc, k_scales_total,
                k_contiguous=k_contiguous,
            )
            deps = (self.plan.access(
                f"{name}:scale_{operand}", f"{allocation}:scale", outer_count * sc, owner=core,
                pipe="mte2_aic", after=deps, bypass=cache_bypass, runs=Slot.of(runs),
            ),)
        return deps

    def _expand_b(
        self, name: str, tile: _ProductTile, row: int, rows: int, allocation: str,
        after: tuple[str, ...], bypass: bool,
    ) -> tuple[str, ...]:
        plan, spec = self.plan, self.spec
        granule = A8W4_PROLOGUE_SUBBLOCK_ALIGNMENT
        first = min(rows, ceil_div(rows // 2, granule) * granule) if row + rows == self.p.k else rows // 2
        pairs = dict(plan.datapath.aic_aiv_pairs)
        lanes = tuple(v for v in pairs.get(tile.owner, ()) if v < spec.aiv_budget)
        outputs = []
        for lane, offset, count in zip(lanes, (0, first), (first, rows - first), strict=True):
            if count <= 0:
                continue
            tag = f"{name}:b:{lane}"
            source = self._rect(
                self.p.b_id, spec.dtype_b, row + offset, tile.col, count, tile.n, self.p.n,
                name=tag + ":gm", allocation=Slot.of(allocation), owner=lane, pipe="mte2_aiv", after=after, bypass=bypass,
            )
            convert = plan.work(tag + ":decompress_b", "vec_alu", count * tile.n,
                                owner=lane, after=(source,), metadata={"prologue": spec.prologue_b.value})
            outputs.append(plan.work(tag + ":ub_to_l1", "mte3", packed_bytes(count * tile.n, _compute_b(spec)),
                                     owner=lane, after=(convert,)))
        return tuple(outputs)

    def product(
        self, tile: _ProductTile, panels: Sequence[int], after: tuple[str, ...],
    ) -> tuple[str, str]:
        p, s, plan = self.p, self.spec, self.plan
        name = f"tile:{self._tile_index}"
        self._tile_index += 1
        core = tile.owner
        l1m, l1n, l1k = s.l1_tile_shape
        l0m, l0n, l0k = s.l0_tile_shape
        mutex = s.dispatch_policy == "MmadPingpongMutex"
        rings = self.owner_rings.get(core) if mutex else None
        if rings is None:
            prefix = f"owner:{core}" if mutex else name
            rings = tuple(
                RingBuffer(
                    die=plan.die, owner=core, pool=pool, allocation=f"{prefix}:{tag}", depth=depth,
                    slot_bytes=packed_bytes(elements, dtype)
                    + (_scale(s, elements, l1=pool == "l1") if pool != "l0c" else 0)
                    if plan.context is not None else 0,
                )
                for (tag, pool, elements, dtype), depth in zip((
                    ("l1a", "l1", l1m * l1k, s.dtype_a), ("l1b", "l1", l1n * l1k, _compute_b(s)),
                    ("l0a", "l0a", l0m * l0k, s.dtype_a), ("l0b", "l0b", l0n * l0k, _compute_b(s)),
                    ("l0c", "l0c", l0m * l0n, s.dtype_acc),
                ), s.stages, strict=True)
            )
            if mutex:
                self.owner_rings[core] = rings
        l1a, l1b, l0a, l0b, accum = rings
        generation = self.owner_generation[core] if mutex else 0
        panel_start = self.l1_generations[core, "a"] if mutex else 0
        micro_start = self.owner_micro[core] if mutex else 0
        acc_credit = ring_credit(accum, generation)
        previous = (*after, acc_credit)
        if mutex:
            self.owner_generation[core] += 1
            if core in self.mma_tail:
                previous += (self.mma_tail[core],)
        if s.has_bias and (not panels or panels[0] == 0):
            bias_dtype = "bf16" if s.epilogue_kind == "finalize_routing" else s.dtype_acc
            bias_off = (tile.group * p.n if p.groups else 0) + tile.col
            previous = (plan.access(
                f"{name}:bias", p.c_id + ":bias", packed_bytes(tile.n, bias_dtype),
                owner=core, pipe="mte2_aic", offset=packed_bytes(bias_off, bias_dtype), after=previous,
            ),)
        g = 0
        for outer, panel in enumerate(panels, panel_start):
            k_start = panel * self.tk
            k_len = min(self.tk, p.k - k_start)
            last_load = f"{name}:micro:{g + ceil_div(k_len, self.micro_k) - 1}:loaded"
            r1 = []
            for operand, ring in (("a", l1a), ("b", l1b)):
                deps = self._fill(f"{name}:k{panel}", tile, k_start, k_len, operand, after, ring, outer)
                r1.append(lower_generation(
                    ring, outer, "mte2", ("mte1",), producer_extra_after=deps,
                    consumer_extra_after={"mte1": (last_load,)},
                ).publish)
            for start in range(0, k_len, self.micro_k):
                micro = min(k_len - start, self.micro_k)
                mma = f"{name}:micro:{g}:mma"
                slot_generation = micro_start + g
                r0 = []
                for rows, dtype, ring, prior in (
                    (tile.m, s.dtype_a, l0a, r1[0]), (tile.n, _compute_b(s), l0b, r1[1]),
                ):
                    moved = packed_bytes(rows * micro, dtype) + (
                        rows * _mx_scale_group_span(k_start + start, micro)[1] if s.mx_scale_group else 0
                    )
                    load = plan.work(f"{ring.allocation}:g{slot_generation}:load", "mte1", moved, owner=core,
                                     after=(prior, ring_credit(ring, slot_generation)))
                    r0.append(lower_generation(
                        ring, slot_generation, "mte1", ("mma",), producer_extra_after=(load,),
                        consumer_extra_after={"mma": (mma,)},
                    ).publish)
                loaded = plan.add(Stage(f"{name}:micro:{g}:loaded", after=tuple(r0)))
                issued = _issued_ops(tile.m, tile.n, micro, s, plan.datapath)
                previous = (plan.work(mma, "cube", issued, after=(*previous, loaded), owner=core,
                                      dtype=_cube_dtype(s), metadata={"logical_flops": 2 * tile.m * tile.n * micro}),)
                g += 1
        event = lower_generation(
            accum, generation, "mma", ("fixpipe",), producer_extra_after=previous,
            consumer_extra_after={"fixpipe": (f"{name}:accumulator_consumed",)},
        )
        if mutex:
            self.owner_micro[core] += g
            self.mma_tail[core] = previous[0]
        else:
            for ring in rings:
                plan.add_ring(ring, after=after)
        return name, event.publish

    def _consume(self, name: str, dependency: str) -> str:
        return self.plan.add(Stage(f"{name}:accumulator_consumed", after=(dependency,)))

    def _write_output(
        self, name: str, tile: _ProductTile, after: tuple[str, ...], *, pipe: Literal["fixpipe", "mte3"] = "fixpipe",
        owner: Slot[int] = EMPTY_SLOT, width: Slot[int] = EMPTY_SLOT,
        physical_rows: Slot[Sequence[int]] = EMPTY_SLOT,
    ) -> str:
        dtype = self.spec.dtype_c
        full_n = width.value_or(self.p.n)
        if self.spec.layout_c == "RowMajor":
            stride = packed_bytes(full_n, dtype)
            row_bytes = packed_bytes(tile.n, dtype)
            col = packed_bytes(tile.col, dtype)
            runs = ((AddressRun(tile.row * stride + col, tile.m, row_bytes, stride),) if not physical_rows.present
                    else tuple(AddressRun(row * stride + col, 1, row_bytes, stride) for row in physical_rows.value))
            amount = row_bytes * tile.m
        elif self.spec.layout_c == "ColumnMajor":
            stride = packed_bytes(self.p.m, dtype)
            col_bytes = packed_bytes(tile.m, dtype)
            runs = (AddressRun(tile.col * stride + packed_bytes(tile.row, dtype), tile.n, col_bytes, stride),)
            amount = col_bytes * tile.n
        else:
            raise ModelingError(f"catlass_address_layout_unsupported:{self.spec.layout_c}")
        return self.plan.access(name, self.p.c_id, amount, runs=Slot.of(runs), direction="write",
                                pipe=pipe, owner=owner.value_or(tile.owner), after=after)

    def _aiv(self, tile: _ProductTile, direct: bool = False) -> int:
        return _paired_aiv(self.spec, self.plan.datapath, tile.owner) if direct else tile.owner % self.spec.aiv_budget

    def finish(self, tile: _ProductTile, name: str, ready: str) -> str:
        s, p, plan = self.spec, self.p, self.plan
        epilogue = s.epilogue_kind
        if s.dispatch_policy == GATHER_SCATTER_FULL_LOAD_A:
            aiv = self._aiv(tile, direct=True)
            local = plan.work(name + ":fixpipe_ub", "fixpipe", packed_bytes(tile.m * tile.n, s.dtype_acc),
                              after=(ready,), owner=tile.owner)
            self._consume(name, local)
            return self._write_output(name + ":scatter", tile, (local,), pipe="mte3", owner=Slot.of(aiv),
                                      physical_rows=Slot.of(self._physical_rows(tile)))
        if epilogue == "none":
            tail = self.fixpipe_tail.get(tile.owner) if s.dispatch_policy == "MmadPingpongMutex" else None
            after: tuple[str, ...] = (ready,) if tail is None else (ready, tail)
            out = self._write_output(name + ":fixpipe", tile, after)
            if s.dispatch_policy == "MmadPingpongMutex":
                self.fixpipe_tail[tile.owner] = out
            self._consume(name, out)
            return out
        if epilogue == "finalize_routing":
            return self._finish_finalize_routing(tile, name, ready)
        aiv = self._aiv(tile, epilogue == "evg_ub")
        size = packed_bytes(tile.m * tile.n, s.dtype_acc)
        if epilogue == "evg_ub":
            transfer = plan.work(name + ":fixpipe_ub", "fixpipe", size, owner=tile.owner, after=(ready,),
                                 metadata={"saved_logical_bytes": 2 * size})
            self._consume(name, transfer)
        else:
            tensor = p.c_id + ":evg"
            stride = packed_bytes(p.n, s.dtype_acc)
            run = AddressRun(tile.row * stride + packed_bytes(tile.col, s.dtype_acc), tile.m,
                             packed_bytes(tile.n, s.dtype_acc), stride)
            write = plan.access(name + ":fixpipe_gm", tensor, size, direction="write", pipe="fixpipe",
                                owner=tile.owner, after=(ready,), private=True, runs=Slot.of((run,)), working_set=Slot.of(s.workspace_bytes))
            self._consume(name, write)
            transfer = plan.access(name + ":evg_reload", tensor, size, after=(write,), owner=aiv,
                                   private=True, runs=Slot.of((run,)), working_set=Slot.of(s.workspace_bytes))
        events: dict[str, str] = {}
        for node in evg_order(s.evg_tree):
            node_name = f"{name}:evg:{node.node_id}"
            after = tuple(events[parent] for parent in node.inputs) or (transfer,)
            elements = tile.m * tile.n
            if node.kind in {"aux_load", "row_broadcast", "col_broadcast"}:
                elems = tile.n if node.kind == "row_broadcast" else tile.m if node.kind == "col_broadcast" else elements
                self_input = node.kind == "aux_load"
                full = packed_bytes(p.n, node.dtype)
                offset = packed_bytes(tile.col if node.kind == "row_broadcast" else tile.row, node.dtype)
                broadcast_runs = Slot.of((AddressRun(
                    tile.row * full + packed_bytes(tile.col, node.dtype), tile.m,
                    packed_bytes(tile.n, node.dtype), full,
                ),)) if self_input else EMPTY_SLOT
                dep = plan.access(node_name, node.aux_tensor_id.value, packed_bytes(elems, node.dtype),
                                  after=after, owner=aiv, offset=offset, runs=broadcast_runs)
            elif node.kind == "aux_store":
                offset = packed_bytes(tile.row * p.n + tile.col, node.dtype)
                stride = packed_bytes(p.n, node.dtype)
                runs = (AddressRun(offset, tile.m, packed_bytes(tile.n, node.dtype), stride),)
                dep = plan.access(node_name, node.aux_tensor_id.value, packed_bytes(elements, node.dtype),
                                  after=after, owner=aiv, direction="write", pipe="mte3", runs=Slot.of(runs))
            elif node.kind == "acc_load":
                dep = transfer
            else:
                dep = plan.work(node_name + ":alu", "vec_alu", elements * _ALU_NODES.get(node.kind, 0),
                                owner=aiv, after=after)
                if node.kind in _SFU_NODES:
                    dep = plan.work(node_name + ":sfu", "vec_sfu", elements * _SFU_NODES[node.kind],
                                    owner=aiv, after=(dep,))
            events[node.node_id] = dep
        terminals = tuple(events.values())
        if not any(node.kind == "aux_store" and node.aux_tensor_id.value_or("") == p.c_id for node in s.evg_tree):
            return self._write_output(name + ":output", tile, terminals, pipe="mte3", owner=Slot.of(aiv))
        return plan.add(Stage(name + ":evg_complete", after=terminals))

    def grouped_fused(self, tile: _ProductTile, after: tuple[str, ...]) -> str:
        plan, spec = self.plan, self.spec
        aiv = self._aiv(tile, direct=True)
        gate, ready = self.product(tile, range(self.gk), after)
        size = packed_bytes(tile.m * tile.n, spec.dtype_acc)
        gate_ub = plan.work(gate + ":fixpipe_ub", "fixpipe", size, owner=tile.owner, after=(ready,))
        self._consume(gate, gate_ub)
        up, ready = self.product(replace(tile, col=tile.col + self.p.n // 2), range(self.gk), (gate_ub,))
        up_ub = plan.work(up + ":fixpipe_ub", "fixpipe", size, owner=tile.owner, after=(ready,))
        self._consume(up, up_ub)
        elems = tile.m * tile.n
        silu = plan.work(gate + ":silu", "vec_sfu", elems, owner=aiv, after=(gate_ub, up_ub))
        quant = plan.work(gate + ":swiglu_mx_quant", "vec_alu", 2 * elems, owner=aiv, after=(silu,),
                          metadata={"saved_logical_bytes": 2 * (size + size)})
        store = self._write_output(gate + ":output", tile, (quant,), pipe="mte3", owner=Slot.of(aiv), width=Slot.of(self.p.n // 2))
        stride = ceil_div(self.p.n // 2, MX_SCALE_GROUP)
        width = ceil_div(tile.n, MX_SCALE_GROUP)
        return plan.access(gate + ":scale", self.p.c_id + ":scale", tile.m * width, owner=aiv, after=(store,),
                           pipe="mte3", direction="write",
                           runs=Slot.of((AddressRun(tile.row * stride + tile.col // MX_SCALE_GROUP, tile.m, width, stride),)))

    def ordinary(self, tile: _ProductTile, after: tuple[str, ...]) -> str:
        if self.spec.epilogue_kind == "grouped_swiglu_mx_quant":
            return self.grouped_fused(tile, after)
        if _is_simt_matrix(self.spec):
            return self.simt_product(tile, after)
        return self.finish(tile, *self.product(tile, range(self.gk), after))

    def simt_product(self, tile: _ProductTile, after: tuple[str, ...]) -> str:
        plan, p, s = self.plan, self.p, self.spec
        name = f"simt:{self._tile_index}"
        self._tile_index += 1
        owner = tile.owner % s.aiv_budget
        indexed = s.dispatch_policy == "MatmulGatherScatterSimt"
        physical_rows: Slot[Sequence[int]] = EMPTY_SLOT
        if indexed:
            index = self._index_read(name, tile, after, owner)
            physical_rows = Slot.of(self._physical_rows(tile))
            stride = packed_bytes(p.k, s.dtype_a)
            a = plan.access(name + ":gather", p.a_id, tile.m * stride, owner=owner, after=(index,),
                            runs=Slot.of(tuple(AddressRun(row * stride, 1, stride, stride) for row in physical_rows.value)))
        else:
            a = self._rect(p.a_id, s.dtype_a, tile.row, 0, tile.m, p.k, p.k, name=name + ":gather",
                           pipe="mte2_aiv", owner=owner, after=after)
        b = self._rect(p.b_id, s.dtype_b, 0, tile.col, p.k, tile.n, p.n, name=name + ":weights",
                       pipe="mte2_aiv", owner=owner, after=after)
        x, y, z = s.simt_thread_block_dim.value
        simt = plan.work(name + ":simt_mac", "aiv_simt", 2 * tile.m * tile.n * p.k,
                         owner=owner, after=(a, b),
                         metadata={"thread_block_x": x, "thread_block_y": y, "thread_block_z": z})
        return self._write_output(name + ":scatter", tile, (simt,), pipe="mte3", owner=Slot.of(owner),
                                  physical_rows=physical_rows)

    def _simt_b_runs(self, col_lo: int, col_hi: int, repeats: int = 1) -> tuple[list[AddressRun], int]:
        """Build B-operand warp address runs for contiguous column tiles ``[col_lo, col_hi)``."""
        p, s = self.p, self.spec
        runs: list[AddressRun] = []
        total_bytes = 0
        if s.layout_b == "RowMajor":
            stride_b = packed_bytes(p.n, s.dtype_b)
            align = max(1, int(self.plan.sector))
            warp_w = packed_bytes(SIMT_WARP_SIZE, s.dtype_b)
            tail_cols = (p.n % SIMT_WARP_SIZE) or SIMT_WARP_SIZE
            tail_w = packed_bytes(tail_cols, s.dtype_b)
            full_row = (
                col_lo == 0 and col_hi * SIMT_WARP_SIZE >= p.n
                and not self.plan.burst_rules
                and (warp_w % align == 0) and (tail_w % align == 0)
            )
            if full_row:
                mat_bytes = p.k * stride_b
                runs.append(AddressRun(
                    p.b_base_byte, repeats, mat_bytes, mat_bytes if repeats == 1 else 0, "RowMajor",
                ))
                total_bytes += repeats * mat_bytes
            else:
                for col_tile in range(col_lo, col_hi):
                    col_start = col_tile * SIMT_WARP_SIZE
                    cols = min(SIMT_WARP_SIZE, p.n - col_start)
                    w_b = packed_bytes(cols, s.dtype_b)
                    run = AddressRun(p.b_base_byte + packed_bytes(col_start, s.dtype_b), p.k, w_b, stride_b, "RowMajor")
                    for _ in range(repeats):
                        runs.append(run)
                    total_bytes += repeats * p.k * w_b
        elif s.layout_b == "ColumnMajor":
            stride_b = packed_bytes(p.k, s.dtype_b)
            col_start = col_lo * SIMT_WARP_SIZE
            cols = min(col_hi * SIMT_WARP_SIZE, p.n) - col_start
            run = AddressRun(p.b_base_byte + col_start * stride_b, cols, stride_b, stride_b, "ColumnMajor")
            for _ in range(repeats):
                runs.append(run)
            total_bytes += repeats * cols * stride_b
        else:
            raise ModelingError(f"catlass_address_layout_unsupported:{s.layout_b}")
        return runs, total_bytes

    def simt_gather_scatter(self, after: tuple[str, ...]) -> tuple[str, ...]:
        """Lower ``MatmulGatherScatterSimt`` across full ``aiv_budget`` warp partitions."""
        plan, p, s = self.plan, self.p, self.spec
        column_tiles = ceil_div(p.n, SIMT_WARP_SIZE)
        total_warps = p.m * column_tiles
        active_workers = min(s.aiv_budget, total_warps)
        index_bytes = packed_bytes(1, "int32")
        stride_a = packed_bytes(p.k, s.dtype_a)
        stride_c = packed_bytes(p.n, s.dtype_c)
        x, y, z = s.simt_thread_block_dim.value
        done = []
        for worker in range(active_workers):
            warp_begin = total_warps * worker // active_workers
            warp_end = total_warps * (worker + 1) // active_workers
            name = f"simt:{worker}"
            row_lo = warp_begin // column_tiles
            row_hi = (warp_end - 1) // column_tiles + 1
            idx_stage = plan.access(
                name + ":indices", p.indices_id, (row_hi - row_lo) * index_bytes,
                owner=worker, after=after, offset=row_lo * index_bytes,
                obligation=p.indices.present or p.physical_m.present,
            )
            a_runs: list[AddressRun] = []
            b_runs: list[AddressRun] = []
            c_runs: list[AddressRun] = []
            a_bytes = 0
            b_bytes = 0
            c_bytes = 0
            worker_ops = 0
            full_rows = 0
            for logical_row in range(row_lo, row_hi):
                col_lo = warp_begin % column_tiles if logical_row == row_lo else 0
                col_hi = ((warp_end - 1) % column_tiles + 1) if logical_row == row_hi - 1 else column_tiles
                row_warps = col_hi - col_lo
                phys_row = logical_row if not p.indices.present else p.indices.value[logical_row]
                a_runs.append(AddressRun(
                    phys_row * stride_a, row_warps, stride_a, stride_a if row_warps == 1 else 0,
                ))
                a_bytes += row_warps * stride_a
                c_start = col_lo * SIMT_WARP_SIZE
                c_cols = min(col_hi * SIMT_WARP_SIZE, p.n) - c_start
                c_width = packed_bytes(c_cols, s.dtype_c)
                c_runs.append(AddressRun(
                    phys_row * stride_c + packed_bytes(c_start, s.dtype_c), 1, c_width, stride_c,
                ))
                c_bytes += c_width
                worker_ops += 2 * c_cols * p.k
                if col_lo == 0 and col_hi == column_tiles:
                    full_rows += 1
                else:
                    part_runs, part_b = self._simt_b_runs(col_lo, col_hi)
                    b_runs.extend(part_runs)
                    b_bytes += part_b
            if full_rows > 0:
                full_runs, full_b = self._simt_b_runs(0, column_tiles, repeats=full_rows)
                b_runs.extend(full_runs)
                b_bytes += full_b
            a_stage = plan.access(
                name + ":gather", p.a_id, a_bytes, owner=worker, pipe="mte2_aiv",
                after=(idx_stage,), runs=Slot.of(tuple(a_runs)),
            )
            b_stage = plan.access(
                name + ":weights", p.b_id, b_bytes, owner=worker, pipe="mte2_aiv",
                after=after, runs=Slot.of(tuple(b_runs)), version=Slot.of(p.b_version),
            )
            mac_stage = plan.work(
                name + ":simt_mac", "aiv_simt", worker_ops, owner=worker, after=(a_stage, b_stage),
                metadata={"thread_block_x": x, "thread_block_y": y, "thread_block_z": z},
            )
            done.append(plan.access(
                name + ":scatter", p.c_id, c_bytes, runs=Slot.of(tuple(c_runs)),
                direction="write", pipe="mte3", owner=worker, after=(mac_stage,),
            ))
        return tuple(done)

    def _physical_rows(self, tile: _ProductTile) -> Sequence[int]:
        indices = self.p.indices
        return range(tile.row, tile.row + tile.m) if not indices.present else indices.value[tile.row:tile.row + tile.m]

    def _index_read(self, name: str, tile: _ProductTile, after: tuple[str, ...], owner: int) -> str:
        p = self.p
        index_bytes = packed_bytes(1, "int32")
        return self.plan.access(name + ":indices", p.indices_id, tile.m * index_bytes, owner=owner,
                                after=after, offset=tile.row * index_bytes,
                                obligation=p.indices.present or p.physical_m.present)

    def _finish_finalize_routing(self, tile: _ProductTile, name: str, ready: str) -> str:
        s, p, plan = self.spec, self.p, self.plan
        amount = packed_bytes(tile.m * tile.n, s.dtype_c)
        ws_base = tile.owner * packed_bytes(self.tm * self.tn, s.dtype_c)
        tensor = p.c_id + ":routing"
        write = plan.access(
            name + ":routing_write", tensor, amount, private=True, direction="write",
            pipe="fixpipe", owner=tile.owner, after=(ready,), working_set=Slot.of(s.workspace_bytes),
            offset=ws_base,
        )
        self._consume(name, write)
        pairs = dict(plan.datapath.aic_aiv_pairs)
        lanes = tuple(v for v in pairs.get(tile.owner, ()) if v < s.aiv_budget)
        half_n = ceil_div(tile.n, _SUBBLOCK_SPLIT)
        row_stride = packed_bytes(tile.n, s.dtype_c)
        done = []
        for lane, n_off, cur_n in zip(lanes, (0, half_n), (half_n, tile.n - half_n), strict=True):
            if cur_n <= 0:
                continue
            tag = f"{name}:aiv{lane}"
            cur_bytes = packed_bytes(cur_n, s.dtype_c)
            ws_run = AddressRun(ws_base + packed_bytes(n_off, s.dtype_c), tile.m, cur_bytes, row_stride)
            read = plan.access(
                tag + ":routing_read", tensor, tile.m * cur_bytes, private=True, owner=lane,
                pipe="mte2_aiv", after=(write,), working_set=Slot.of(s.workspace_bytes), runs=Slot.of((ws_run,)),
            )
            logit = plan.access(
                tag + ":logit", p.c_id + ":logit", packed_bytes(tile.m, s.dtype_c), owner=lane,
                pipe="mte2_aiv", after=(write,), offset=packed_bytes(tile.row, s.dtype_c),
            )
            idx = plan.access(
                tag + ":routing_indices", p.indices_id, packed_bytes(tile.m, "int64"), owner=lane,
                pipe="mte2_aiv", after=(write,), offset=packed_bytes(tile.row, "int64"),
            )
            mul = plan.work(
                tag + ":logit_mul", "vec_alu", tile.m * cur_n, owner=lane, after=(read, logit, idx),
                metadata={"finalize_routing_op": "logit_scale_atomic_add"},
            )
            sub_tile = replace(tile, col=tile.col + n_off, n=cur_n)
            done.append(self._write_output(
                tag + ":atomic_add", sub_tile, (mul,), pipe="mte3", owner=Slot.of(lane),
                physical_rows=Slot.of(self._physical_rows(tile)),
            ))
        declaration = {"atomic_add": True}
        return plan.add(Stage(name + ":finalize_routing", after=tuple(done), metadata=declaration))

    def zero_destination(self, launch: str, *, prefix: str = "simt") -> str:
        p, s, plan = self.p, self.spec, self.plan
        sector = plan.sector
        total = packed_bytes(p.output_rows * p.n, s.dtype_c)
        sectors = ceil_div(total, sector)
        writes = []
        for lane in range(s.aiv_budget):
            start = sectors * lane // s.aiv_budget * sector
            end = min(total, sectors * (lane + 1) // s.aiv_budget * sector)
            if start < end:
                writes.append(plan.access(
                    f"{prefix}:zero_output:{lane}", p.c_id, end - start, direction="write",
                    pipe="mte3", owner=lane, offset=start, after=(launch,),
                ))
        return plan.add(Stage(f"{prefix}:zero_output:barrier", after=tuple(writes)))


_TilePart = tuple[_ProductTile, str, int, AddressRun]


def _reduce_partials(lowerer: _MatrixLowerer, part_tiles: Mapping[int, list[_TilePart]], signal: str) -> None:
    plan, spec = lowerer.plan, lowerer.spec
    for block, items in part_tiles.items():
        tile = items[0][0]
        owner = block % spec.aiv_budget
        scratch = lowerer.p.c_id + ":splitk"
        loads = []
        for index, (_, _, size, run) in enumerate(items):
            loads.append(plan.access(
                f"reduce:{block}:partial:{index}", scratch, size, owner=owner,
                runs=Slot.of((run,)), after=(signal,), private=True,
            ))
        add = plan.work(f"reduce:{block}:add", "vec_reduce", (len(loads) - 1) * tile.m * tile.n,
                        owner=owner, after=tuple(loads))
        lowerer._write_output(f"reduce:{block}:output", tile, (add,), pipe="mte3", owner=Slot.of(owner))


def _partial(
    lowerer: _MatrixLowerer, parts: Mapping[int, list[_TilePart]], block: int,
    tile: _ProductTile, panels: Sequence[int], after: tuple[str, ...], offset: int, row_stride: int,
) -> None:
    plan, spec = lowerer.plan, lowerer.spec
    name, ready = lowerer.product(tile, panels, after)
    row_bytes = packed_bytes(tile.n, spec.dtype_acc)
    run = AddressRun(offset, tile.m, row_bytes, row_stride)
    if offset + (tile.m - 1) * row_stride + row_bytes > spec.workspace_bytes:
        raise ModelingError("catlass_partial_exceeds_workspace")
    size = tile.m * row_bytes
    partial = plan.access(
        name + ":partial", lowerer.p.c_id + ":splitk", size, runs=Slot.of((run,)), owner=tile.owner,
        after=(ready,), direction="write", private=True, pipe="fixpipe",
    )
    lowerer._consume(name, partial)
    parts[block].append((tile, partial, size, run))


class _StreamingReuseLifetimes:
    """Retain template ReuseKeys across streaming windows and release at last use."""

    def __init__(
        self,
        state: AdmissionMemoryView,
        pending: Slot[Counter[ReuseKey]] = EMPTY_SLOT,
    ) -> None:
        self.state = state
        self.pending = pending
        self.seen_counts: Counter[ReuseKey] = Counter()
        self.keys: dict[ReuseKey, tuple[ReuseKey, bool]] = {}

    def resolve(self, pattern: MemoryAccessPattern) -> MemoryAccessPattern:
        if not pattern.reuse_key.present:
            return pattern
        key = pattern.reuse_key.value
        self.seen_counts[key] += 1
        if key not in self.keys:
            resolved = self.state.resolve_reuse_key(key)
            self.keys[key] = (resolved, self.state.retain_template_key(resolved))
        return replace(pattern, reuse_key=Slot.of(self.keys[key][0]))

    def complete(self, key: ReuseKey) -> None:
        if not self.pending.present:
            return
        self.pending.value[key] -= 1
        if self.pending.value[key] <= 0:
            self.release(key)

    def release(self, key: ReuseKey) -> None:
        entry = self.keys.pop(key, None)
        if entry is not None:
            resolved, owned = entry
            if owned:
                self.state.release_template_key(resolved)

    def close(self) -> None:
        for resolved, owned in self.keys.values():
            if owned:
                self.state.release_template_key(resolved)
        self.keys.clear()


#: Obligation compaction batch ceiling before calling _union_obligations.
_OBLIGATION_COMPACT_THRESHOLD = 4096


def _ordered_window_stages(stages: Sequence[Stage]) -> tuple[Stage, ...]:
    """Topologically order one window's stages treating prior-window deps as satisfied."""
    n = len(stages)
    idx_by_name = {stage.name: i for i, stage in enumerate(stages)}
    if len(idx_by_name) != n:
        raise ModelingError("template_stage_name_duplicate")
    in_order = True
    for i, stage in enumerate(stages):
        for dep in stage.after:
            dep_idx = idx_by_name.get(dep)
            if dep_idx is not None and dep_idx >= i:
                in_order = False
                break
        if not in_order:
            break
    if in_order:
        return tuple(stages)
    indeg = [0] * n
    children: list[list[int]] = [[] for _ in range(n)]
    for i, stage in enumerate(stages):
        if not stage.after:
            continue
        if len(stage.after) > 1:
            seen_deps: set[int] = set()
        for dep in stage.after:
            dep_idx = idx_by_name.get(dep)
            if dep_idx is None:
                continue
            if len(stage.after) > 1:
                if dep_idx in seen_deps:
                    continue
                seen_deps.add(dep_idx)
            children[dep_idx].append(i)
            indeg[i] += 1
    ready = deque(i for i, deg in enumerate(indeg) if deg == 0)
    ordered: list[Stage] = []
    while ready:
        cur = ready.popleft()
        ordered.append(stages[cur])
        for nxt in children[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
    if len(ordered) != n:
        raise ModelingError("template_stage_dependency_cycle")
    return tuple(ordered)


class _StreamingLowering(Lowering):
    """Windowed Lowering that binds, accounts, and retires stages wave-by-wave."""

    def __init__(
        self, datapath: DatapathCapabilitySpec, *, context: Slot[_RecipeContextLike] = EMPTY_SLOT,
        memory_view: Slot[AdmissionMemoryView] = EMPTY_SLOT, die: int = 0,
        live_admission: bool = False,
    ) -> None:
        super().__init__(
            datapath, context=context, memory_view=memory_view,
            die=die, live_admission=live_admission,
        )
        self._entry_state = deepcopy(self.state)
        self._streaming_lifetimes = _StreamingReuseLifetimes(self.state)
        self.total_stages = 0
        self.resource_work: defaultdict[str, float] = defaultdict(int)

    def _access_state(self) -> AdmissionMemoryView:
        return self._entry_state

    def add_ring_window(self, ring: RingBuffer, *, after: Sequence[str]=(), release_slots: bool = False) -> None:
        """Drain pending stages from ``ring`` while retaining only active ring slots."""
        for stage in ring.drain_stages(release_slots=release_slots):
            if stage.acquire or stage.free:
                acquire, free = stage.acquire, stage.free
                if self.context is not None:
                    acquire = tuple(self.context.allocate(a.name, a.pool, a.size, a.units) for a in acquire)
                    free = tuple(self.context.allocate(a.name, a.pool, a.size, a.units) for a in free)
                stage = replace(stage, acquire=acquire, free=free, after=stage.after or tuple(after))
            self.add(stage)

    def flush_window(
        self, *, emit: bool = False, retire_keys: frozenset[ReuseKey] = frozenset(),
    ) -> tuple[Stage, ...]:
        """Bind current window accesses, compact obligations, and release retired stages."""
        if not self.stages:
            for key in retire_keys:
                self._streaming_lifetimes.release(key)
            return ()
        stages = _ordered_window_stages(self.stages)
        if self.accesses:
            retire_rem = Counter(
                p.reuse_key.value for p in self.accesses.values()
                if p.reuse_key.present and p.reuse_key.value in retire_keys
            )
            self.stages = []
            for stage in stages:
                pattern = self.accesses.pop(stage.name, None)
                if pattern is not None:
                    self.add(self._bind_access(stage, pattern, self._streaming_lifetimes))
                    access_key = pattern.reuse_key.value if pattern.reuse_key.present else None
                    if access_key is not None and access_key in retire_rem:
                        retire_rem[access_key] -= 1
                        if retire_rem[access_key] <= 0:
                            self._streaming_lifetimes.release(access_key)
                else:
                    self.add(stage)
            for key in retire_keys:
                if key not in retire_rem:
                    self._streaming_lifetimes.release(key)
            stages = tuple(self.stages)
        else:
            for key in retire_keys:
                self._streaming_lifetimes.release(key)
        self.total_stages += len(stages)
        for st in stages:
            for role, amount in st.work.items():
                if role != "cube" and amount:
                    self.resource_work[role] += amount
        if len(self.reads) > _OBLIGATION_COMPACT_THRESHOLD:
            self.reads = list(_union_obligations(self.reads))
        if len(self.writes) > _OBLIGATION_COMPACT_THRESHOLD:
            self.writes = list(_union_obligations(self.writes))
        self.stages.clear()
        self.accesses.clear()
        self.obligations.clear()
        return stages if emit else ()

    def close_lifetimes(self) -> None:
        self._streaming_lifetimes.close()


def _ring_boundary_names(rings: Sequence[RingBuffer]) -> list[str]:
    """Return all live distance-d last_use and initial credit names still needed."""
    names: list[str] = []
    for ring in rings:
        names.extend(ring._initial_credits.values())
        for ev in ring._generations.values():
            names.append(ev.last_use)
    return names


def _emit_chunked_ordinary_wave(
    lowerer: _MatrixLowerer, plan: _StreamingLowering, tiles: Sequence[_ProductTile], tile_afters: Sequence[tuple[str, ...]],
    *, emit: bool,
) -> Iterator[tuple[tuple[Stage, ...], frozenset[str], tuple[str, ...], tuple[tuple[int, str], ...]]]:
    """Stream one wave of ordinary tiles in bounded K-panel chunks when K is deep."""

    s, p = lowerer.spec, lowerer.p
    l1m, l1n, l1k = s.l1_tile_shape
    l0m, l0n, l0k = s.l0_tile_shape
    max_depth = max(s.stages)
    chunk_k = max(max_depth + 2, _WAVE_PANEL_BUDGET // max(1, len(tiles)))
    tile_states: list[tuple[_ProductTile, str, tuple[RingBuffer, ...], tuple[str, ...], int, tuple[str, ...]]] = []
    all_initial: set[str] = set()
    for tile, t_after in zip(tiles, tile_afters, strict=True):
        all_initial.update(t_after)
        name = f"tile:{lowerer._tile_index}"
        lowerer._tile_index += 1
        core = tile.owner
        rings = tuple(
            RingBuffer(
                die=plan.die, owner=core, pool=pool, allocation=f"{name}:{tag}", depth=depth,
                slot_bytes=packed_bytes(elements, dtype)
                + (_scale(s, elements, l1=pool == "l1") if pool != "l0c" else 0)
                if plan.context is not None else 0,
            )
            for (tag, pool, elements, dtype), depth in zip((
                ("l1a", "l1", l1m * l1k, s.dtype_a), ("l1b", "l1", l1n * l1k, _compute_b(s)),
                ("l0a", "l0a", l0m * l0k, s.dtype_a), ("l0b", "l0b", l0n * l0k, _compute_b(s)),
                ("l0c", "l0c", l0m * l0n, s.dtype_acc),
            ), s.stages, strict=True)
        )
        acc_credit = ring_credit(rings[4], 0)
        previous: tuple[str, ...] = (*t_after, acc_credit)
        if s.has_bias:
            previous = (plan.access(
                f"{name}:bias", p.c_id + ":bias", packed_bytes(tile.n, s.dtype_acc),
                owner=core, pipe="mte2_aic", offset=packed_bytes(tile.col, s.dtype_acc), after=previous,
            ),)
        tile_states.append((tile, name, rings, previous, 0, t_after))

    for k_start_panel in range(0, lowerer.gk, chunk_k):
        k_end_panel = min(lowerer.gk, k_start_panel + chunk_k)
        is_final_k = k_end_panel >= lowerer.gk
        triggers: list[str] = []
        keep: set[str] = set(all_initial)
        for state_idx, (tile, name, rings, previous, g, t_after) in enumerate(tile_states):
            l1a, l1b, l0a, l0b, accum = rings
            core = tile.owner
            panel_mmas: list[str] = []
            for panel in range(k_start_panel, k_end_panel):
                k_start = panel * lowerer.tk
                k_len = min(lowerer.tk, p.k - k_start)
                last_load = f"{name}:micro:{g + ceil_div(k_len, lowerer.micro_k) - 1}:loaded"
                r1 = []
                for operand, ring in (("a", l1a), ("b", l1b)):
                    deps = lowerer._fill(f"{name}:k{panel}", tile, k_start, k_len, operand, t_after, ring, panel)
                    r1.append(lower_generation(
                        ring, panel, "mte2", ("mte1",), producer_extra_after=deps,
                        consumer_extra_after={"mte1": (last_load,)},
                    ).publish)
                for start in range(0, k_len, lowerer.micro_k):
                    micro = min(k_len - start, lowerer.micro_k)
                    mma = f"{name}:micro:{g}:mma"
                    r0 = []
                    for rows, dtype, ring, prior in (
                        (tile.m, s.dtype_a, l0a, r1[0]), (tile.n, _compute_b(s), l0b, r1[1]),
                    ):
                        moved = packed_bytes(rows * micro, dtype) + (
                            rows * _mx_scale_group_span(k_start + start, micro)[1] if s.mx_scale_group else 0
                        )
                        load = plan.work(f"{ring.allocation}:g{g}:load", "mte1", moved, owner=core,
                                         after=(prior, ring_credit(ring, g)))
                        r0.append(lower_generation(
                            ring, g, "mte1", ("mma",), producer_extra_after=(load,),
                            consumer_extra_after={"mma": (mma,)},
                        ).publish)
                    loaded = plan.add(Stage(f"{name}:micro:{g}:loaded", after=tuple(r0)))
                    issued = _issued_ops(tile.m, tile.n, micro, s, plan.datapath)
                    previous = (plan.work(
                        mma, "cube", issued, after=(*previous, loaded), owner=core,
                        dtype=_cube_dtype(s), metadata={"logical_flops": 2 * tile.m * tile.n * micro},
                    ),)
                    g += 1
                panel_mmas.append(previous[0])
            tile_states[state_idx] = (tile, name, rings, previous, g, t_after)
            if not is_final_k:
                for ring in rings:
                    plan.add_ring_window(ring, after=t_after, release_slots=False)
                keep.update(_ring_boundary_names(rings))
                keep.update(previous)
                trig_idx = max(0, len(panel_mmas) - 1 - max_depth - _RING_TRIGGER_MARGIN)
                triggers.append(panel_mmas[trig_idx])
        if not is_final_k:
            yield plan.flush_window(emit=emit), frozenset(keep), tuple(triggers), ()

    owner_terms: list[tuple[int, str]] = []
    for tile, name, rings, previous, _, t_after in tile_states:
        accum = rings[4]
        event = lower_generation(
            accum, 0, "mma", ("fixpipe",), producer_extra_after=previous,
            consumer_extra_after={"fixpipe": (f"{name}:accumulator_consumed",)},
        )
        owner_terms.append((tile.owner, lowerer.finish(tile, name, event.publish)))
        for ring in rings:
            plan.add_ring_window(ring, after=t_after, release_slots=True)
    term_names = frozenset(term for _, term in owner_terms)
    yield plan.flush_window(emit=emit), term_names, _ANY_SINK_TRIGGER, tuple(owner_terms)


def _expert_reuse_keys(die: int, spec: CatlassKernelSpec, problem: CatlassProblem, group_index: int) -> tuple[ReuseKey, ...]:
    b_alloc = f"{problem.b_id}:expert:{group_index}"
    keys = [ReuseKey(die, b_alloc, problem.b_version, reuse_stream=f"{b_alloc}:{problem.b_version}")]
    if spec.mx_scale_group:
        s_alloc = f"{b_alloc}:scale"
        keys.append(ReuseKey(die, s_alloc, 0, reuse_stream=f"{s_alloc}:0"))
    return tuple(keys)


def _iter_grouped_slice_windows(
    lowerer: _MatrixLowerer, plan: _StreamingLowering, launch: str, spec: CatlassKernelSpec, problem: CatlassProblem, cores: int, *, emit: bool,
) -> Iterator[tuple[tuple[Stage, ...], frozenset[str], tuple[str, ...]]]:
    n_cols = problem.n // 2 if spec.epilogue_kind == "grouped_swiglu_mx_quant" else problem.n
    row_start = 0
    owner_done: dict[int, str] = {}
    schedules = iter(grouped_start_cores(problem.groups, n_cols, lowerer.tm, lowerer.tn, cores))
    pending_count = 0
    retire_keys: set[ReuseKey] = set()
    for rows in problem.groups:
        if not rows:
            continue
        index, start_c, loops = next(schedules)
        for task_idx in range(loops):
            tile = lowerer.tile(
                task_idx, group=index, group_start=row_start,
                rows=Slot.of(rows), start_core=start_c, n_cols=Slot.of(n_cols),
            )
            owner_done[tile.owner] = lowerer.ordinary(tile, (owner_done.get(tile.owner, launch),))
            pending_count += 1
            if task_idx == loops - 1:
                retire_keys.update(_expert_reuse_keys(plan.die, spec, problem, index))
            if pending_count >= cores:
                keep = frozenset({launch, *owner_done.values()})
                yield plan.flush_window(emit=emit, retire_keys=frozenset(retire_keys)), keep, _ANY_SINK_TRIGGER
                retire_keys.clear()
                pending_count = 0
        row_start += rows
    if plan.stages or retire_keys:
        yield plan.flush_window(emit=emit, retire_keys=frozenset(retire_keys)), frozenset(), ()


def _iter_catlass_windows(
    lowerer: _MatrixLowerer, plan: _StreamingLowering, *, emit: bool,
) -> Iterator[tuple[tuple[Stage, ...], frozenset[str], tuple[str, ...]]]:
    """Yield ``(stages, keep_names, trigger_names)`` windows for any CATLASS schedule."""

    s, p = lowerer.spec, lowerer.p
    launch = plan.launch()
    if s.dispatch_policy in GATHER_SCATTER_POLICIES:
        launch = lowerer.zero_destination(launch)
    yield plan.flush_window(emit=emit), frozenset({launch}), ()

    if s.dispatch_policy == "MatmulGatherScatterSimt":
        lowerer.simt_gather_scatter((launch,))
        yield plan.flush_window(emit=emit), frozenset(), ()
        return

    blocks = ceil_div(p.m, lowerer.tm) * ceil_div(p.n, lowerer.tn)
    cores = s.aiv_budget if _is_simt_matrix(s) else s.aic_budget
    can_chunk_k = (
        s.dispatch_policy != "MmadPingpongMutex"
        and s.epilogue_kind != "grouped_swiglu_mx_quant"
        and not _is_simt_matrix(s)
    )

    wave_owner_done: dict[int, str] = {}

    def _run_normal_range(
        start: int, stop: int, after: tuple[str, ...], *, extra_keep: Sequence[str] = (),
    ) -> Iterator[tuple[tuple[Stage, ...], frozenset[str], tuple[str, ...]]]:
        nonlocal wave_owner_done
        if s.dispatch_policy == "MmadPingpongMutex":
            for first in range(start, stop, cores):
                batch_end = min(first + cores, stop)
                is_last = batch_end >= stop
                for i in range(first, batch_end):
                    lowerer.ordinary(lowerer.tile(i), after)
                for rings in lowerer.owner_rings.values():
                    for ring in rings:
                        plan.add_ring_window(ring, after=after, release_slots=is_last)
                keep = set(after) | set(extra_keep)
                keep.update(lowerer.mma_tail.values())
                keep.update(lowerer.fixpipe_tail.values())
                for rings in lowerer.owner_rings.values():
                    keep.update(_ring_boundary_names(rings))
                yield plan.flush_window(emit=emit), frozenset(keep), ()
            wave_owner_done = dict(lowerer.fixpipe_tail)
            return
        owner_done: dict[int, str] = {}
        for first in range(start, stop, cores):
            tiles = tuple(lowerer.tile(i) for i in range(first, min(first + cores, stop)))
            tile_afters = tuple(
                (owner_done[tile.owner],) if tile.owner in owner_done else after for tile in tiles
            )
            if can_chunk_k and len(tiles) * lowerer.gk > _WAVE_PANEL_BUDGET:
                for w_stages, w_keep, w_trig, w_terms in _emit_chunked_ordinary_wave(
                    lowerer, plan, tiles, tile_afters, emit=emit,
                ):
                    if w_terms:
                        for owner_id, term_name in w_terms:
                            owner_done[owner_id] = term_name
                    merged_keep = w_keep | frozenset((*after, *owner_done.values(), *extra_keep))
                    yield w_stages, merged_keep, w_trig
            else:
                for tile, t_after in zip(tiles, tile_afters, strict=True):
                    owner_done[tile.owner] = lowerer.ordinary(tile, t_after)
                yield plan.flush_window(emit=emit), frozenset((*after, *owner_done.values(), *extra_keep)), _ANY_SINK_TRIGGER
        wave_owner_done = owner_done

    if s.scheduler == "grouped_slice_m":
        yield from _iter_grouped_slice_windows(lowerer, plan, launch, s, p, cores, emit=emit)
        return

    if s.scheduler in {"streamk", "multi_core_splitk"}:
        parts: dict[int, list[_TilePart]] = defaultdict(list)
        if s.scheduler == "streamk":
            partition = streamk_partition(blocks, lowerer.gk, cores)
            if not partition.b_sk:
                yield from _run_normal_range(0, blocks, (launch,))
                return
            final = max(0, partition.b_norm - cores)
            yield from _run_normal_range(0, final, (launch,))
            pre_by_owner = dict(wave_owner_done)
            stride = packed_bytes(lowerer.tn, s.dtype_acc)
            tile_bytes = lowerer.tm * stride
            part_names: list[str] = []
            for core, (st_idx, en_idx) in enumerate(partition.intervals):
                c_after = (pre_by_owner[core],) if core in pre_by_owner else (launch,)
                for part in range(partition.partial_counts[core]):
                    block, panel = divmod(st_idx, lowerer.gk)
                    stop_idx = min(en_idx, (block + 1) * lowerer.gk)
                    tile = replace(lowerer.tile(partition.b_norm + block), owner=core)
                    offset = (core * STREAMK_PARTIAL_SLOTS_PER_CORE + part) * tile_bytes
                    _partial(lowerer, parts, block, tile, range(panel, panel + stop_idx - st_idx), c_after, offset, stride)
                    c_after = (parts[block][-1][1],)
                    part_names.append(c_after[0])
                    st_idx = stop_idx
            keep = frozenset({launch, *pre_by_owner.values(), *part_names})
            yield plan.flush_window(emit=emit), keep, ()
            declaration = {"streamk_partial_count": partition.partial_count}
            signal = plan.add(Stage(
                "cross_core_set_flag", after=tuple(part_names),
                metadata=declaration,
            ))
            yield plan.flush_window(emit=emit), frozenset({signal}), ()
            # Submit AIV partial reductions at t = signal with trigger=(signal,) so pump()
            # immediately launches the AIC tail wave at the exact same t = signal in parallel.
            block_keys = list(parts)
            aiv_step = max(1, s.aiv_budget)
            for first in range(0, len(block_keys), aiv_step):
                batch = {b: parts[b] for b in block_keys[first:first + aiv_step]}
                _reduce_partials(lowerer, batch, signal)
                yield plan.flush_window(emit=emit), frozenset({signal}), (signal,)
            yield from _run_normal_range(final, partition.b_norm, (signal,))
            return
        base, rem = divmod(lowerer.gk, s.splitk_factor)
        owner_done: dict[int, str] = {}
        stride = packed_bytes(p.n, s.dtype_acc)
        matrix_bytes = p.m * stride
        total_tasks = s.splitk_factor * blocks
        for first in range(0, total_tasks, cores):
            for task_id in range(first, min(first + cores, total_tasks)):
                split, block = divmod(task_id, blocks)
                st_k = split * base + min(split, rem)
                en_k = st_k + base + (split < rem)
                owner = task_id % cores
                tile = replace(lowerer.tile(block), owner=owner)
                offset = split * matrix_bytes + tile.row * stride + packed_bytes(tile.col, s.dtype_acc)
                _partial(lowerer, parts, block, tile, range(st_k, en_k),
                         (owner_done.get(owner, launch),), offset, stride)
                owner_done[owner] = parts[block][-1][1]
            keep = frozenset({launch, *owner_done.values()})
            yield plan.flush_window(emit=emit), keep, _ANY_SINK_TRIGGER
        signal = plan.add(Stage("cross_core_set_flag", after=tuple(owner_done.values())))
        yield plan.flush_window(emit=emit), frozenset({signal}), ()
        block_keys = list(parts)
        for first in range(0, len(block_keys), max(1, s.aiv_budget)):
            batch = {b: parts[b] for b in block_keys[first:first + max(1, s.aiv_budget)]}
            _reduce_partials(lowerer, batch, signal)
            yield plan.flush_window(emit=emit), frozenset({signal}), ()
        return

    yield from _run_normal_range(0, blocks, (launch,))


_DatapathSignature = tuple[
    str, int, int, tuple[tuple[str, int], ...], int, tuple[tuple[int, tuple[int, ...]], ...],
    Slot[MemoryAccessSpec], Slot[float], Slot[float], float, Slot[StarsSpec],
]


def _streaming_datapath_sig(datapath: DatapathCapabilitySpec) -> _DatapathSignature:
    """Immutable hardware/buffer/bus signature governing tile feasibility and lowering."""
    return (
        datapath.arch_id, datapath.aic_count, datapath.aiv_count,
        tuple(sorted(dict(datapath.buffers).items())), datapath.simt_ub_carveout_bytes,
        tuple(sorted(dict(datapath.aic_aiv_pairs).items())), datapath.memory_access,
        datapath.hbm_read_bytes_per_s, datapath.hbm_write_bytes_per_s, datapath.hbm_rw_alpha,
        datapath.stars_spec,
    )


@dataclass(frozen=True)
class _StreamingCatlassProgram:
    """Bounded-ring streaming Program emitting exact CATLASS panel stages wave-by-wave."""

    spec: CatlassKernelSpec
    problem: CatlassProblem
    datapath: DatapathCapabilitySpec
    context: Slot[_RecipeContextLike]
    initial_state: Slot[AdmissionMemoryView]
    die: int
    hbm_bus: Slot[HbmBusSpec]
    live_state: Slot[AdmissionMemoryView]
    summary: FusedRegionSummary
    resource_work: tuple[tuple[str, float], ...] = ()
    burst_rules: tuple[BurstTurnRule, ...] = ()
    reuse_counts: tuple[tuple[ReuseKey, int], ...] = ()

    def with_context(self, datapath: DatapathCapabilitySpec, context: _RecipeContextLike) -> _StreamingCatlassProgram:
        """Rebind runtime ``datapath`` and ``context``; re-solve & re-lower on any HW/access/burst change."""
        live_adm = self.live_state.present
        probe = Lowering(
            datapath, context=Slot.of(context),
            memory_view=self.live_state,
            die=self.die, live_admission=live_adm,
        )
        if (
            _streaming_datapath_sig(datapath) != _streaming_datapath_sig(self.datapath)
            or probe.burst_rules != self.burst_rules
        ):
            from .catlass_catalog import solve_catlass_tile

            warm_view = (
                self.live_state if live_adm
                else deepcopy(self.initial_state)
            )
            sol = solve_catlass_tile(
                self.spec, self.problem, datapath,
                memory_view=warm_view, die=self.die,
            )
            rebuilt = lower_catlass_streaming(
                self.spec, self.problem, datapath, sol,
                context=Slot.of(context),
                memory_view=warm_view, die=self.die,
                live_admission=live_adm, region_id=self.summary.region_id,
            ).program
            if not isinstance(rebuilt, _StreamingCatlassProgram):
                raise ModelingError("catlass_streaming_rebind_program_mismatch")
            return rebuilt
        return replace(
            self,
            datapath=datapath,
            context=Slot.of(context),
            hbm_bus=Slot.of(probe.hbm_bus) if probe.hbm_bus is not None else EMPTY_SLOT,
        )

    def start(self, engine: ProgramRuntime, name: str, ready: Event, *, owner: str = "") -> Event:
        """[Cohesive-Pipeline] Launch streaming Catlass tile waves with bounded residency tracking."""

        if TYPE_CHECKING:
            assert isinstance(engine, Engine)
        bus = self.hbm_bus.value if self.hbm_bus.present else None
        if bus is not None:
            present = (bus.row_r in engine.resources, bus.row_w in engine.resources)
            if not any(present):
                engine.add_hbm_bus(bus)
            elif all(present):
                engine.bind_hbm_bus(bus)
            else:
                raise ModelingError("template_directional_hbm_rows_incomplete")

        live_admission = self.live_state.present
        view = self.live_state if live_admission else self.initial_state
        plan = _StreamingLowering(
            self.datapath, context=self.context,
            memory_view=view,
            die=self.die, live_admission=live_admission,
        )
        lowerer = _MatrixLowerer(plan, self.spec, self.problem)
        windows = _iter_catlass_windows(lowerer, plan, emit=True)
        complete = engine.future(f"{name}:complete")
        live_events: dict[str, Event] = {}
        pending_sinks: list[Event] = []
        delivered: Counter[str] = Counter()
        obligations: _LiveObligations = {"read": [], "write": []}
        live_lifetimes = (
            _StreamingReuseLifetimes(
                self.live_state.value,
                pending=Slot.of(Counter(dict(self.reuse_counts))) if self.reuse_counts else EMPTY_SLOT,
            )
            if self.live_state.present else None
        )
        window_idx = 0

        def scoped(items: tuple[Allocation, ...]) -> tuple[Allocation, ...]:
            return scope_allocations(name, items)

        def finalize_complete(*_events: Event) -> None:
            pending_sinks.clear()
            live_events.clear()
            plan.close_lifetimes()
            if live_lifetimes is not None:
                live_lifetimes.close()
                self.summary._record_delivery(
                    delivered,
                    _union_obligations(obligations["read"]),
                    _union_obligations(obligations["write"]),
                )
            engine.resolve(complete)

        def finish_stream(*_events: Event) -> None:
            still_running = tuple(dict.fromkeys((ev for ev in pending_sinks if not ev.done), False))
            if still_running:
                pending_sinks.clear()
                engine.submit(
                    f"{name}:drain", after=still_running, owner=owner,
                    on_complete=finalize_complete, native_hook=True,
                )
                return
            finalize_complete()

        def pump(*_events: Event) -> None:
            nonlocal window_idx
            try:
                stages, keep_names, trigger_names = next(windows)
            except StopIteration:
                finish_stream()
                return
            while not stages:
                try:
                    stages, keep_names, trigger_names = next(windows)
                except StopIteration:
                    finish_stream()
                    return
            w_idx = window_idx
            window_idx += 1
            local_events: dict[str, Event] = {}
            consumed: set[str] = set()
            for stage in stages:
                if stage.after:
                    consumed.update(stage.after)
                preds = tuple(
                    local_events[k] if k in local_events else live_events[k]
                    for k in stage.after
                ) or (ready,)
                if live_admission:
                    if stage.program.present and isinstance(stage.program.value, _LiveAccess):
                        if live_lifetimes is None:
                            raise ModelingError("catlass_live_reuse_tracking_required")
                        tracking = _LiveTracking(delivered, live_lifetimes, obligations)
                        stage = replace(stage, program=Slot.of(replace(stage.program.value, tracking=Slot.of(tracking))))
                    elif (engine._accel.present and (stage.acquire or stage.free)
                            and not (stage.program.present or stage.work or stage.latency or stage.fragment.present or stage.deliveries)):
                        scoped_st = replace(
                            stage, acquire=scoped(stage.acquire), free=scoped(stage.free),
                        )
                        stage = Stage(
                            stage.name, after=stage.after,
                            program=Slot.of(_LiveAllocation(f"{name}:{stage.name}", scoped_st)),
                        )
                if not stage.program.present and _declares_no_work(stage) and len(preds) == 1:
                    local_events[stage.name] = preds[0]
                    continue
                local_events[stage.name] = stage.submit(
                    engine, f"{name}:{stage.name}", preds, scoped, owner,
                )
            sinks = tuple(dict.fromkeys((
                local_events[st.name] for st in stages if st.name not in consumed), False)) or (ready,)
            if pending_sinks:
                pending_sinks[:] = [ev for ev in pending_sinks if not ev.done]
            any_wait = trigger_names == _ANY_SINK_TRIGGER
            if any_wait:
                wait_on = sinks
                pending_sinks.extend(ev for ev in sinks if not ev.done)
            elif trigger_names:
                wait_on = tuple(dict.fromkeys((
                    local_events[k] if k in local_events else live_events[k]
                    for k in trigger_names), False))
                pending_sinks.extend(ev for ev in sinks if not ev.done)
            else:
                wait_on = sinks
            next_live = {}
            for k in keep_names:
                if k in local_events:
                    next_live[k] = local_events[k]
                elif k in live_events:
                    next_live[k] = live_events[k]
            live_events.clear()
            live_events.update(next_live)
            local_events.clear()
            if (any_wait or trigger_names) and len(wait_on) > 1:
                fired = False

                def _wake_once(*_events: Event) -> None:
                    nonlocal fired
                    if not fired:
                        fired = True
                        pump()

                for s_idx, ev in enumerate(wait_on):
                    engine.submit(
                        f"{name}:win{w_idx}:next{s_idx}", after=(ev,), owner=owner,
                        on_complete=_wake_once, native_hook=True,
                    )
            else:
                engine.submit(
                    f"{name}:win{w_idx}:next", after=wait_on, owner=owner,
                    on_complete=pump, native_hook=True,
                )

        pump()
        return complete


def lower_catlass_streaming(
    spec: CatlassKernelSpec, p: CatlassProblem, datapath: DatapathCapabilitySpec, solution: TileSolution, *,
    context: Slot[_RecipeContextLike] = EMPTY_SLOT, memory_view: Slot[AdmissionMemoryView] = EMPTY_SLOT,
    die: int = 0, live_admission: bool = False, region_id: str = "",
) -> TemplateLoweringResult:
    """Lower a large CATLASS schedule using bounded-ring wave/panel streaming (literal causal oracle)."""

    initial_state = deepcopy(memory_view) if not live_admission else EMPTY_SLOT
    plan = _StreamingLowering(
        datapath, context=context, memory_view=memory_view,
        die=die, live_admission=live_admission,
    )
    lowerer = _MatrixLowerer(plan, spec, p)
    for _ in _iter_catlass_windows(lowerer, plan, emit=False):
        pass
    plan.close_lifetimes()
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
        SemanticWorkItem(
            rid + ":" + pipe, kinds[pipe], parse_dtype_code(dtype_name(spec.dtype_acc)), int(ops),
            ("aiv_simt",) if pipe == "aiv_simt" else ("aiv_simd",), (spec.scheduler,),
        )
        for pipe, ops in plan.vector.items() if ops
        and not (pipe == "aiv_simt" and _is_simt_matrix(spec))
        and not (pipe == "vec_reduce" and spec.scheduler in {"streamk", "multi_core_splitk"})
    )
    summary = FusedRegionSummary(
        tier="K2",
        region_id=rid,
        op_ids=(rid,),
        semantic_work=tuple(replace(item, die=die) for item in semantic),
        issued_cube_flops_by_dtype=tuple(sorted(plan.cube.items())),
        vector_ops_by_pipe=tuple(sorted(plan.vector.items())),
        comm_wire_bytes_by_link=(),
        stars_launch_count=plan.launches,
        aicpu_metadata_ms=plan.metadata_ms,
        sram_peaks_bytes=tuple((peak.pool, peak.peak_bytes) for peak in solution.pool_peaks),
        spec=Slot.of(spec),
        delivery=FusedRegionDelivery(
            read_obligations=_union_obligations(plan.reads),
            write_obligations=_union_obligations(plan.writes),
            logical_transfer_bytes=plan.logical,
            issued_copy_bytes=plan.copied,
            dram_sector_bytes=plan.sectors,
            turnaround_service_bytes=plan.service,
            realized_l2_hit_bytes=plan.hits,
            realized_hbm_delivered_bytes=EMPTY_SLOT if live_admission else Slot.of(float(plan.sectors)),
            realized_l2_miss_bytes=plan.misses,
            dram_bus_service_bytes=EMPTY_SLOT if live_admission else Slot.of(float(plan.service)),
        ),
    )
    program = _StreamingCatlassProgram(
        spec=spec, problem=p, datapath=datapath, context=context,
        initial_state=initial_state, die=die, hbm_bus=Slot.of(plan.hbm_bus) if plan.hbm_bus is not None else EMPTY_SLOT,
        live_state=Slot.of(plan.live_state) if plan.live_state is not None else EMPTY_SLOT, summary=summary,
        resource_work=tuple(sorted(plan.resource_work.items())),
        burst_rules=plan.burst_rules,
        reuse_counts=tuple(plan._streaming_lifetimes.seen_counts.items()),
    )
    return TemplateLoweringResult(program, summary, plan.total_stages)
