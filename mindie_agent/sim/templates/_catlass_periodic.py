# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exact pair-step periodic CATLASS lowering and cohort-widened execution.

[Role] Lower large double-buffered ``dataparallel`` CATLASS schedules into
  exact pair-step ``PipelineTemplate`` wave descriptors while preserving exact
  per-panel L2 residency, HBM bus accounting, and ring-buffer credit edges.
[Invariants] Every ring credit, L1/L0/L0C allocation lifetime, L2 hit/miss
  byte count, dirty writeback, HBM service term, and stage count matches
  unrolled CATLASS lowering identically; ``PipelineTemplateProgram`` engages
  the Lean-4 proven ``CycleDetector`` without fluid approximation.
[Timeouts & Locks] Finite O(waves * panels) lowering with O(unique phases)
  context rebinding; no I/O, threads, or locks.
[Side-Effect Policy] Lowering mutates only private admission snapshots;
  execution mutates only the caller's Engine.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from fractions import Fraction
from math import floor, gcd
from typing import TYPE_CHECKING, Literal, Protocol

from mindie_agent.sim.ir.bindings import parse_dtype_code
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.program.pipeline import (
    PipelinePhase,
    PipelineTemplate,
    PipelineTemplateProgram,
)
from mindie_agent.sim.prediction.program.stages import (
    KernelProgram,
    ParallelProgram,
    Stage,
    scope_allocations,
)
from mindie_agent.sim.prediction.runtime.accel_terms import PackedWavePlan
from mindie_agent.sim.prediction.runtime.engine import Engine
from mindie_agent.sim.prediction.runtime.engine_types import (
    Allocation,
    Event,
    TaskSubmissionFields,
    _Task,
)
from mindie_agent.sim.prediction.runtime.l2_residency import (
    AdmissionMemoryView,
    _access_plan,
    _ResidentL2Entry,
    admit_memory_ledger,
)
from mindie_agent.sim.prediction.runtime.memory_physics import (
    DEFAULT_SECTOR_BYTES,
    AddressRun,
    AddressRunPlan,
    BoundAccess,
    BurstTurnRule,
    ByteLedger,
    HbmBusSpec,
    MemoryAccessPattern,
    ReuseKey,
    SectorCoverage,
    VisibilityContract,
)
from mindie_agent.sim.prediction.runtime.stage import ProgramRuntime
from mindie_agent.sim.prediction.runtime.state import _PeriodicRun
from mindie_agent.sim.prediction.runtime.tile_solver import TileSolution
from mindie_agent.sim.prediction.runtime.wave_pack import (
    _build_packed_wave_plan_struct,
    _pack_wave_stage_tuple,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import DatapathCapabilitySpec
from mindie_agent.sim.schema.device_input import MemoryAccessSpec
from mindie_agent.sim.schema.operators import Work

from ._catlass_streaming import (
    _MatrixLowerer,
    _mx_scale_group_span,
    _mx_scale_runs,
    _ProductTile,
    _StreamingReuseLifetimes,
    lower_catlass_streaming,
)
from ._catlass_streaming import _streaming_datapath_sig as _periodic_datapath_sig
from .catlass_catalog import (
    GATHER_SCATTER_POLICIES,
    MX_SCALE_GROUP,
    STREAMK_PARTIAL_SLOTS_PER_CORE,
    CatlassProblem,
    StreamKPartition,
    packed_bytes,
    streamk_partition,
)
from .contracts import (
    CatlassKernelSpec,
    FusedRegionDelivery,
    FusedRegionSummary,
    SemanticWorkItem,
    TemplateLoweringResult,
    TensorRangeObligation,
    _logical_obligation,
    _split_entry_residency,
    _union_obligations,
    ceil_div,
    eligible_matrix_engines,
)
from .fuse_region import (
    Lowering,
    _RecipeContextLike,
    _scaled_copy_rates,
    bind_template_access_ledger,
)
from .fuse_region_live import _LiveAllocation, _rational_service, _ReuseLifetimes

_PAIR_DEPTH = 2
_L0C_DEPTH = 1
_DOUBLE_BUFFERED_STAGES = (_PAIR_DEPTH, _PAIR_DEPTH, _PAIR_DEPTH, _PAIR_DEPTH, _L0C_DEPTH)
_MUTEX_DOUBLE_BUFFERED_STAGES = (_PAIR_DEPTH, _PAIR_DEPTH, _PAIR_DEPTH, _PAIR_DEPTH, _PAIR_DEPTH)
_MIN_PERIODIC_PANELS = 4
_SUPPORTED_MICRO_COUNTS = frozenset({1, _PAIR_DEPTH})
_CANDIDATE_PAIR_PERIODS = (1, 2, 4)
_CANDIDATE_PAIR_PERIODS_MC1 = (1, 2, 4, 8)
_MIN_MULTI_PAIR_REPEATS = 3
_RING_GEN_STAGES = 4
_MICRO_WORK_STAGES = 4
_TILE_FINISH_STAGES = 2
_LAUNCH_STAGES = 1
_FLAG_STAGE_COUNT = 1
_REDUCE_OVERHEAD_STAGES = 2
_OPERAND_PAIR_COUNT = 2
_INITIAL_OWNER_COHORT = 0
_MS_PER_SECOND = 1000.0
_VIS_READ = VisibilityContract(scope="device", live_out=False, private_workspace=False)
_VIS_WRITE = VisibilityContract(scope="device", live_out=True, private_workspace=False)
_VIS_PRIVATE = VisibilityContract(scope="die", live_out=False, private_workspace=True)
_COMPACT_OBLIGATION_THRESHOLD = 4096
_DEFAULT_ALIGN_BYTES = 32
_MIN_LIVE_FOLD_PAIRS = 4
_ON_DEMAND_WAVE_THRESHOLD = 4
_MAX_BULK_BAND_BREAKPOINTS = 8
_NATIVE_PLAN_CACHE_MAX = 64
_EVICTED_SPAN_KEY_PARTS = 3
_PERIODIC_SCHEDULERS = frozenset({"dataparallel", "streamk", "multi_core_splitk"})


def _supports_live_fold(spec: CatlassKernelSpec, p: CatlassProblem) -> bool:
    return (
        spec.scheduler == "dataparallel"
        and spec.dispatch_policy != "MmadPingpongMutex"
        and not spec.mx_scale_group
        and spec.l2_cache_hint_b != "disable"
        and not spec.has_bias
        and p.k // spec.l1_tile_shape[-1] // _PAIR_DEPTH >= _MIN_LIVE_FOLD_PAIRS
    )


def supports_exact_periodic_catlass(
    spec: CatlassKernelSpec, p: CatlassProblem, *, live_admission: bool = False,
) -> bool:
    """Return True when ``(spec, p)`` admits an exact pair-step ``PipelineTemplate``."""
    if spec.scheduler not in _PERIODIC_SCHEDULERS or p.groups:
        return False
    if spec.dispatch_policy in GATHER_SCATTER_POLICIES:
        return False
    if (spec.epilogue_kind != "none" or spec.prologue_a.value_or("") not in {"", "none"}
            or spec.prologue_b.value_or("") not in {"", "none"} or spec.has_bias or spec.enable_l1_resident):
        return False
    is_mutex = spec.dispatch_policy == "MmadPingpongMutex"
    if is_mutex and spec.scheduler != "dataparallel":
        return False
    valid_stages = (
        (_DOUBLE_BUFFERED_STAGES, _MUTEX_DOUBLE_BUFFERED_STAGES)
        if is_mutex else (_DOUBLE_BUFFERED_STAGES,)
    )
    if tuple(spec.stages) not in valid_stages:
        return False
    if spec.layout_a != "RowMajor" or spec.layout_b != "RowMajor" or spec.layout_c not in {"RowMajor", "ColumnMajor"}:
        return False
    from .catlass_catalog import _is_simt_matrix

    if _is_simt_matrix(spec):
        return False
    tk, micro_k = spec.l1_tile_shape[-1], spec.l0_tile_shape[-1]
    if tk <= 0 or micro_k <= 0:
        return False
    gk = ceil_div(p.k, tk)
    if spec.scheduler == "multi_core_splitk" and (spec.splitk_factor < 1 or gk < spec.splitk_factor):
        return False
    return (
        gk >= _MIN_PERIODIC_PANELS
        and ceil_div(tk, micro_k) in _SUPPORTED_MICRO_COUNTS
        and (not live_admission or _supports_live_fold(spec, p))
    )


@dataclass(frozen=True, slots=True)
class _AccessRecord:
    """Exact bound access summary for one operand/scale/output transfer."""
    pattern: MemoryAccessPattern
    ledger: ByteLedger
    writeback_bytes: int = 0


@dataclass(frozen=True, slots=True)
class _PanelDescriptor:
    """Immutable descriptor of one K-panel's bound transfers and compute geometry."""
    tile_m: int
    tile_n: int
    k_len: int
    gm_a: _AccessRecord
    scale_a: Slot[_AccessRecord]
    gm_b: _AccessRecord
    scale_b: Slot[_AccessRecord]
    k_start_mod: int = 0


@dataclass(frozen=True, slots=True)
class _StepPhaseDescriptor:
    """Run-length encoded sequence of identical pair-step or trailing single-panel steps."""
    panels: tuple[_PanelDescriptor, ...]
    count: int


@dataclass(frozen=True, slots=True)
class _CohortWaveSpec:
    """One symmetric core cohort inside a CATLASS output wave."""
    cores: tuple[int, ...]
    phases: tuple[_StepPhaseDescriptor, ...]
    drain: _AccessRecord


@dataclass(frozen=True, slots=True)
class _StreamkPartialCohortSpec:
    """Symmetric core cohort sharing identical sequential StreamK partial K-slices."""
    cores: tuple[int, ...]
    parts: tuple[tuple[tuple[_StepPhaseDescriptor, ...], _AccessRecord], ...]


@dataclass(frozen=True, slots=True)
class _SplitkReduceSpec:
    """One AIV block reduction fusing partial accumulators into final C."""
    block: int
    owner: int
    partial_reads: tuple[_AccessRecord, ...]
    reduce_ops: int
    output: _AccessRecord


_LedgerKey = tuple[str, str, str, int, int, int, int, int, float, int]
_PanelKey = tuple[int, int, int, _LedgerKey, Slot[_LedgerKey], _LedgerKey, Slot[_LedgerKey]]
_PanelPhaseKeys = tuple[tuple[tuple[tuple[_PanelKey, ...], ...], int], ...]
_PhaseKeys = tuple[tuple[tuple[_PanelKey, ...], int], ...]
_WaveKey = tuple[_PhaseKeys, _LedgerKey]
_CoreWave = tuple[tuple[_StepPhaseDescriptor, ...], _AccessRecord, _WaveKey]
_CoreWaveTable = dict[int, _CoreWave]
_Allocations = tuple[Allocation, ...]
_CohortProgram = tuple[tuple[int, ...], PipelineTemplateProgram, Slot[KernelProgram], _Allocations]
_NO_DEPENDENCIES: tuple[str, ...] = tuple()


def _ledger_key(rec: _AccessRecord) -> _LedgerKey:
    lg = rec.ledger
    return (
        rec.pattern.pipe, rec.pattern.direction, rec.pattern.cache_policy,
        lg.logical_tensor_bytes, lg.aligned_transfer_bytes, lg.l2_hit_bytes,
        lg.dram_miss_copy_bytes, lg.dram_sector_bytes, lg.dram_bus_transaction_bytes, rec.writeback_bytes,
    )


def _panel_key(panel: _PanelDescriptor) -> _PanelKey:
    scale_a = Slot.of(_ledger_key(panel.scale_a.value)) if panel.scale_a.present else EMPTY_SLOT
    scale_b = Slot.of(_ledger_key(panel.scale_b.value)) if panel.scale_b.present else EMPTY_SLOT
    return (
        panel.tile_m, panel.tile_n, panel.k_len,
        _ledger_key(panel.gm_a), scale_a, _ledger_key(panel.gm_b), scale_b,
    )


def _writeback_stage(
    name: str, amount: int, hbm_bus: Slot[HbmBusSpec],
    *, after: tuple[str, ...] = _NO_DEPENDENCIES, previous: tuple[str, ...] = _NO_DEPENDENCIES,
) -> Stage:
    deliveries: tuple[tuple[str, int], ...]
    if hbm_bus.present:
        bus = hbm_bus.value
        work = {t.row_id: t.ms_per_progress for t in bus.terms_for("write", amount) if t.ms_per_progress}
        deliveries = ((bus.ctr_w, amount),)
    else:
        work, deliveries = {"hbm": amount}, ()
    return Stage(name, work, after=after, previous=previous, coupled=len(work) > 1, deliveries=deliveries)


def _append_access_stages(
    stages: list[Stage], rec: _AccessRecord, owner: int, context_slot: Slot[_RecipeContextLike], hbm_bus: Slot[HbmBusSpec],
    name: str, *, after: tuple[str, ...] = _NO_DEPENDENCIES, previous: tuple[str, ...] = _NO_DEPENDENCIES,
    acquire: _Allocations = (), free: _Allocations = (),
) -> None:
    if rec.writeback_bytes > 0:
        wb_name = f"{name}_wb"
        stages.append(_writeback_stage(wb_name, rec.writeback_bytes, hbm_bus, after=after, previous=previous))
        after, previous = (wb_name,), ()
    stages.append(bind_template_access_ledger(
        rec.pattern, rec.ledger, owner, context_slot, hbm_bus, name,
        after=after, previous=previous, acquire=acquire, free=free,
    ))


_OWNED_PERIODIC_ROLES = ("cube", "mte1", "mte2", "mte2_aic", "fixpipe")
_OWNED_AIV_ROLES = ("mte2", "mte2_aiv", "mte3", "vec_reduce", "vector")


def _split_colliding_cores(
    cores: tuple[int, ...], context_slot: Slot[_RecipeContextLike], axis_count: int, roles: tuple[str, ...] = _OWNED_PERIODIC_ROLES,
) -> tuple[tuple[int, ...], ...]:
    """Split a cohort whenever multiple cores map onto a shared physical resource unit."""
    context = context_slot.value if context_slot.present else None
    if context is None or len(cores) <= 1:
        return (cores,)
    per_core = [context.owned(c, axis_count, roles) for c in cores]
    for r in {name for mapping in per_core for name in mapping}:
        seen: set[int] = set()
        for mapping in per_core:
            units = mapping.get(r, ())
            if seen.intersection(units):
                return tuple((c,) for c in cores)
            seen.update(units)
    return (cores,)


def _widen_stage(
    stage: Stage, cores: tuple[int, ...], context: Slot[_RecipeContextLike] = EMPTY_SLOT, axis_count: int = 0,
    roles: tuple[str, ...] = _OWNED_PERIODIC_ROLES,
) -> Stage:
    """Widen a single-core ``Stage`` symmetrically across ``cores``."""
    k = len(cores)
    if k <= 1:
        return stage
    acquire = tuple(replace(a, units=cores) for a in stage.acquire)
    free = tuple(replace(a, units=cores) for a in stage.free)
    if context.present and axis_count and stage.placement:
        per_core = [context.value.owned(c, axis_count, roles) for c in cores]
        placement = {}
        cohort_members = {}
        for r, single_units in stage.placement.items():
            members = tuple(mapping.get(r, single_units) for mapping in per_core)
            placement[r] = tuple(dict.fromkeys((u for group in members for u in group), False))
            cohort_members[r] = members
    else:
        placement = {r: cores for r in stage.placement}
        cohort_members = {r: tuple((c,) for c in cores) for r in stage.placement}
    return replace(
        stage,
        work={r: v * k for r, v in stage.work.items()},
        caps={r: v * k for r, v in stage.caps.items()},
        deliveries=tuple((r, v * k) for r, v in stage.deliveries),
        placement=placement,
        acquire=acquire,
        free=free,
        cohort_size=k,
        cohort_widened=tuple(placement),
        cohort_members=cohort_members,
    )


def _alloc_or_empty(context_slot: Slot[_RecipeContextLike], name: str, pool: str, size: int, owner: int) -> _Allocations:
    context = context_slot.value if context_slot.present else None
    if context is None or size <= 0 or pool not in context.pool_names:
        return ()
    return (context.allocate(name, pool, size, (owner,)),)


def _panel_tag(s_idx: int, total_panels: int) -> str:
    """Stable suffix so the final 2 panels always expose ``p0`` and ``p1`` across phases."""
    if total_panels == 1:
        return "p0"
    if s_idx >= total_panels - _PAIR_DEPTH:
        return f"p{s_idx - (total_panels - _PAIR_DEPTH)}"
    return f"s{s_idx}"


def _append_panel_micro_stages(
    stages: list[Stage], panel: _PanelDescriptor, s_idx: int, total_panels: int, full_mc: int,
    a_ready: str, b_ready: str, l1_allocs: _Allocations,
    spec: CatlassKernelSpec, datapath: DatapathCapabilitySpec, context_slot: Slot[_RecipeContextLike], owner: int, l0_sizes: tuple[int, int],
) -> None:
    context = context_slot.value if context_slot.present else None
    from .catlass_catalog import _compute_b, _cube_dtype, _issued_ops

    l0a_sz, l0b_sz = l0_sizes
    micro_k = spec.l0_tile_shape[-1]
    full_last = full_mc - 1
    cube_dt = _cube_dtype(spec)
    aic_count = datapath.aic_count
    cur = _panel_tag(s_idx, total_panels)
    prev1 = _panel_tag(s_idx - 1, total_panels) if s_idx >= 1 else ""
    prev2 = _panel_tag(s_idx - _PAIR_DEPTH, total_panels) if s_idx >= _PAIR_DEPTH else ""
    micros = list(range(0, panel.k_len, micro_k))
    last_u = len(micros) - 1
    for u, start in enumerate(micros):
        micro = min(panel.k_len - start, micro_k)
        l0a_alloc = _alloc_or_empty(context_slot, f"l0a_{u}_{cur}", "l0a", l0a_sz, owner)
        l0b_alloc = _alloc_or_empty(context_slot, f"l0b_{u}_{cur}", "l0b", l0b_sz, owner)
        if full_mc == _PAIR_DEPTH:
            l0_after_a = (a_ready, f"mma_{u}_{prev1}") if s_idx >= 1 else (a_ready,)
            l0_after_b = (b_ready, f"mma_{u}_{prev1}") if s_idx >= 1 else (b_ready,)
            l0_prev = (f"mma_{u}_p1",) if s_idx == 0 else ()
        elif s_idx < _PAIR_DEPTH:
            l0_after_a, l0_after_b, l0_prev = (a_ready,), (b_ready,), (f"mma_0_p{s_idx}",)
        else:
            l0_after_a, l0_after_b, l0_prev = (a_ready, f"mma_0_{prev2}"), (b_ready, f"mma_0_{prev2}"), ()
        sc_groups = _mx_scale_group_span(panel.k_start_mod + start, micro)[1] if spec.mx_scale_group else 0
        ma = packed_bytes(panel.tile_m * micro, spec.dtype_a) + panel.tile_m * sc_groups
        mb = packed_bytes(panel.tile_n * micro, _compute_b(spec)) + panel.tile_n * sc_groups
        if context is not None:
            wa, wb = context.bind(Work(resources={"mte1": ma})), context.bind(Work(resources={"mte1": mb}))
            mte1_pl = {k: v for k, v in context.owned(owner, aic_count, ("mte1",)).items() if k in wa or k in wb}
        else:
            wa, wb, mte1_pl = {"mte1": ma}, {"mte1": mb}, {"mte1": (owner,)}
        stages.append(Stage(f"l0a_{u}_{cur}", wa, after=l0_after_a, previous=l0_prev,
                            placement=mte1_pl, acquire=l0a_alloc))
        stages.append(Stage(f"l0b_{u}_{cur}", wb, after=l0_after_b, previous=l0_prev,
                            placement=mte1_pl, acquire=l0b_alloc))
        l1_free = l1_allocs if u == last_u else ()
        stages.append(Stage(f"loaded_{u}_{cur}", after=(f"l0a_{u}_{cur}", f"l0b_{u}_{cur}"), free=l1_free))
        issued = _issued_ops(panel.tile_m, panel.tile_n, micro, spec, datapath)
        if context is not None:
            wc = context.bind(Work(matrix={cube_dt: issued}))
            cube_pl = {k: v for k, v in context.owned(owner, aic_count, ("cube",)).items() if k in wc}
        else:
            wc, cube_pl = {"cube": issued}, {"cube": (owner,)}
        mma_after: tuple[str, ...]
        mma_prev: tuple[str, ...]
        if u == 0 and s_idx == 0:
            mma_after, mma_prev = (f"loaded_0_{cur}",), (f"mma_{full_last}_p1",)
        elif u == 0:
            mma_after, mma_prev = (f"mma_{full_last}_{prev1}", f"loaded_0_{cur}"), ()
        else:
            mma_after, mma_prev = (f"mma_{u - 1}_{cur}", f"loaded_{u}_{cur}"), ()
        declaration = {"logical_flops": _OPERAND_PAIR_COUNT * panel.tile_m * panel.tile_n * micro}
        stages.append(Stage(
            f"mma_{u}_{cur}", wc, after=mma_after, previous=mma_prev, placement=cube_pl,
            free=l0a_alloc + l0b_alloc,
            metadata=declaration,
        ))


def _build_step_stages(
    panels: tuple[_PanelDescriptor, ...], spec: CatlassKernelSpec, datapath: DatapathCapabilitySpec, context_slot: Slot[_RecipeContextLike], hbm_bus: Slot[HbmBusSpec],
    owner: int, slot_sizes: tuple[int, int, int, int],
) -> tuple[Stage, ...]:
    """Build exact multi-panel (even period) or trailing single-panel stages for ``PipelinePhase``."""
    l1a_sz, l1b_sz, l0a_sz, l0b_sz = slot_sizes
    full_mc = ceil_div(spec.l1_tile_shape[-1], spec.l0_tile_shape[-1])
    full_last = full_mc - 1
    total_panels = len(panels)
    stages: list[Stage] = []
    for s_idx, panel in enumerate(panels):
        cur = _panel_tag(s_idx, total_panels)
        l1a_alloc = _alloc_or_empty(context_slot, f"l1a_{cur}", "l1", l1a_sz, owner)
        l1b_alloc = _alloc_or_empty(context_slot, f"l1b_{cur}", "l1", l1b_sz, owner)
        gm_after: tuple[str, ...]
        gm_prev: tuple[str, ...]
        if s_idx < _PAIR_DEPTH:
            gm_after, gm_prev = (), (f"loaded_{full_last}_p{s_idx}",)
        else:
            prev2 = _panel_tag(s_idx - _PAIR_DEPTH, total_panels)
            gm_after, gm_prev = (f"loaded_{full_last}_{prev2}",), ()
        _append_access_stages(
            stages, panel.gm_a, owner, context_slot, hbm_bus, f"gm_a_{cur}",
            after=gm_after, previous=gm_prev, acquire=l1a_alloc,
        )
        a_ready = f"gm_a_{cur}"
        if panel.scale_a.present:
            a_ready = f"scale_a_{cur}"
            _append_access_stages(
                stages, panel.scale_a.value, owner, context_slot, hbm_bus, a_ready, after=(f"gm_a_{cur}",),
            )
        _append_access_stages(
            stages, panel.gm_b, owner, context_slot, hbm_bus, f"gm_b_{cur}",
            after=gm_after, previous=gm_prev, acquire=l1b_alloc,
        )
        b_ready = f"gm_b_{cur}"
        if panel.scale_b.present:
            b_ready = f"scale_b_{cur}"
            _append_access_stages(
                stages, panel.scale_b.value, owner, context_slot, hbm_bus, b_ready, after=(f"gm_b_{cur}",),
            )
        _append_panel_micro_stages(
            stages, panel, s_idx, total_panels, full_mc, a_ready, b_ready, l1a_alloc + l1b_alloc,
            spec, datapath, context_slot, owner, (l0a_sz, l0b_sz),
        )
    return tuple(stages)


def _build_cohort_programs(
    wave_cohorts: tuple[_CohortWaveSpec, ...], w_idx: int, tag_prefix: str, is_mutex: bool,
    spec: CatlassKernelSpec, datapath: DatapathCapabilitySpec, context_slot: Slot[_RecipeContextLike], hbm_bus: Slot[HbmBusSpec],
    l1_l0_sizes: tuple[int, int, int, int], l0c_sz: int,
) -> list[_CohortProgram]:
    """Compile one wave's symmetric cohorts into ``PipelineTemplateProgram`` instances."""
    aic_count = datapath.aic_count
    progs: list[_CohortProgram] = []
    for cohort_idx, cohort in enumerate(wave_cohorts):
        for sub_idx, sub_cores in enumerate(_split_colliding_cores(cohort.cores, context_slot, aic_count)):
            c0 = sub_cores[0]
            l0c_name = f"l0c_{tag_prefix}{w_idx}_c{cohort_idx}_{sub_idx}" if is_mutex else "l0c"
            l0c_alloc = _alloc_or_empty(context_slot, l0c_name, "l0c", l0c_sz, c0)
            widened_l0c = (
                tuple(replace(a, units=sub_cores) for a in l0c_alloc)
                if len(sub_cores) > 1 else l0c_alloc
            )
            setup = ((_widen_stage(
                Stage("l0c_acq", acquire=l0c_alloc, keep_empty=bool(l0c_alloc)),
                sub_cores, context_slot, aic_count,
            ),) if (l0c_alloc and not is_mutex) else ())
            phases = tuple(
                PipelinePhase(
                    f"p{p_idx}",
                    tuple(
                        _widen_stage(st, sub_cores, context_slot, aic_count)
                        for st in _build_step_stages(
                            ph.panels, spec, datapath, context_slot, hbm_bus, c0, l1_l0_sizes,
                        )
                    ),
                    ph.count,
                )
                for p_idx, ph in enumerate(cohort.phases)
            )
            drain_stages: list[Stage] = []
            _append_access_stages(
                drain_stages, cohort.drain, c0, context_slot, hbm_bus,
                "fixpipe", free=() if is_mutex else l0c_alloc,
            )
            drain = tuple(_widen_stage(st, sub_cores, context_slot, aic_count) for st in drain_stages)
            if is_mutex:
                kloop_prog = PipelineTemplateProgram(
                    PipelineTemplate(owner=c0, slots=_PAIR_DEPTH, phases=phases, setup=(), drain=()),
                )
                progs.append((sub_cores, kloop_prog, Slot.of(KernelProgram(drain)), widened_l0c))
            else:
                progs.append((sub_cores, PipelineTemplateProgram(
                    PipelineTemplate(owner=c0, slots=_PAIR_DEPTH, phases=phases, setup=setup, drain=drain),
                ), EMPTY_SLOT, ()))
    return progs


def _emit_periodic_waves(
    stages: list[Stage], waves: tuple[tuple[_CohortWaveSpec, ...], ...],
    owner_prev: dict[int, str], owner_fix_history: dict[int, list[str]],
    default_after: str, tag_prefix: str, is_mutex: bool, l0c_depth: int,
    spec: CatlassKernelSpec, datapath: DatapathCapabilitySpec, context_slot: Slot[_RecipeContextLike], hbm_bus: Slot[HbmBusSpec],
    l1_l0_sizes: tuple[int, int, int, int], l0c_sz: int,
) -> None:
    """Append outer ``Stage`` descriptors for a sequence of periodic cohort waves."""
    for w_idx, wave_cohorts in enumerate(waves):
        progs = _build_cohort_programs(
            wave_cohorts, w_idx, tag_prefix, is_mutex,
            spec, datapath, context_slot, hbm_bus, l1_l0_sizes, l0c_sz,
        )
        if is_mutex:
            for c_idx, (cores, kloop_prog, fix_prog, slot_alloc) in enumerate(progs):
                tag = f"{tag_prefix}wave_{w_idx}" if len(progs) == 1 else f"{tag_prefix}wave_{w_idx}_c{c_idx}"
                k_deps: list[str] = []
                f_deps: list[str] = [f"{tag}_mma"]
                for c in cores:
                    k_deps.append(owner_prev.get(c, default_after))
                    hist = owner_fix_history.get(c)
                    if hist:
                        f_deps.append(hist[-1])
                        if len(hist) >= l0c_depth:
                            k_deps.append(hist[-l0c_depth])
                stages.append(Stage(
                    f"{tag}_mma", after=tuple(dict.fromkeys(k_deps, False)),
                    acquire=slot_alloc, program=Slot.of(kloop_prog),
                ))
                stages.append(Stage(
                    f"{tag}_fix", after=tuple(dict.fromkeys(f_deps, False)),
                    free=slot_alloc, program=Slot.of(fix_prog.value),
                ))
                for c in cores:
                    owner_prev[c] = f"{tag}_mma"
                    owner_fix_history.setdefault(c, []).append(f"{tag}_fix")
        elif len(progs) == 1:
            cores, prog, _, _ = progs[0]
            w_name = f"{tag_prefix}wave_{w_idx}"
            w_after = tuple(dict.fromkeys((owner_prev.get(c, default_after) for c in cores), False))
            stages.append(Stage(w_name, after=w_after, program=Slot.of(ParallelProgram((prog,)))))
            for c in cores:
                owner_prev[c] = w_name
        else:
            for c_idx, (cores, prog, _, _) in enumerate(progs):
                c_name = f"{tag_prefix}wave_{w_idx}_c{c_idx}"
                c_after = tuple(dict.fromkeys((owner_prev.get(c, default_after) for c in cores), False))
                stages.append(Stage(c_name, after=c_after, program=Slot.of(prog)))
                for c in cores:
                    owner_prev[c] = c_name


def _emit_splitk_reduce_stages(
    stages: list[Stage], reduce_tasks: tuple[_SplitkReduceSpec, ...], signal_name: str,
    datapath: DatapathCapabilitySpec, context_slot: Slot[_RecipeContextLike], hbm_bus: Slot[HbmBusSpec],
) -> None:
    """Append independent per-block AIV partial-load, ``vec_reduce``, and final C write stages."""
    context = context_slot.value if context_slot.present else None
    aiv_count = datapath.aiv_count
    vec_role = "vec_reduce"
    if context is not None and context.service_rate(vec_role) is None and vec_role not in context.resource_names:
        vec_role = "vector"
    for task in reduce_tasks:
        owner = task.owner
        load_names: list[str] = []
        for idx, rec in enumerate(task.partial_reads):
            lname = f"reduce:{task.block}:partial:{idx}"
            _append_access_stages(stages, rec, owner, context_slot, hbm_bus, lname, after=(signal_name,))
            load_names.append(lname)
        add_name = f"reduce:{task.block}:add"
        if task.reduce_ops > 0:
            if context is not None:
                w_vec = context.bind(Work(resources={vec_role: task.reduce_ops}))
                vec_pl = context.owned(owner, aiv_count, (vec_role,)) if w_vec else {}
                vec_pl = {k: v for k, v in vec_pl.items() if k in w_vec}
            else:
                w_vec, vec_pl = {"vec_reduce": task.reduce_ops}, {"vec_reduce": (owner,)}
            stages.append(Stage(add_name, w_vec, after=tuple(load_names), placement=vec_pl))
        else:
            stages.append(Stage(add_name, after=tuple(load_names)))
        _append_access_stages(
            stages, task.output, owner, context_slot, hbm_bus,
            f"reduce:{task.block}:output", after=(add_name,),
        )


def _bind_hbm_bus_on_engine(engine: Engine, bus: Slot[HbmBusSpec]) -> None:
    if not bus.present:
        return
    spec = bus.value
    present = (spec.row_r in engine.resources, spec.row_w in engine.resources)
    if not any(present):
        engine.add_hbm_bus(spec)
    elif all(present):
        engine.bind_hbm_bus(spec)
    else:
        raise ModelingError("template_directional_hbm_rows_incomplete")


def _wave_core_table(wave_cohorts: tuple[_CohortWaveSpec, ...]) -> tuple[_CoreWaveTable, tuple[tuple[int, _WaveKey], ...]]:
    """Map each core in one wave to ``(phases, drain, work_sig)`` plus a hashable wave signature."""
    by_core: _CoreWaveTable = {}
    for cohort in wave_cohorts:
        sig = (
            tuple((tuple(_panel_key(pan) for pan in ph.panels), ph.count) for ph in cohort.phases),
            _ledger_key(cohort.drain),
        )
        for core in cohort.cores:
            by_core[core] = (cohort.phases, cohort.drain, sig)
    wave_sig = tuple((c, by_core[c][2]) for c in sorted(by_core))
    return by_core, wave_sig


def _regroup_wave_by_ready(
    by_core: _CoreWaveTable,
    owner_ev: dict[int, Event],
    default_ev: Event,
) -> tuple[_CohortWaveSpec, ...]:
    """Re-unify identical-work cores whose predecessors finished at bitwise-identical timestamps."""
    grouped: dict[tuple[tuple[str, str | int], _WaveKey], tuple[list[int], tuple[_StepPhaseDescriptor, ...], _AccessRecord]] = {}
    for core, (phases, drain, wsig) in by_core.items():
        ev = owner_ev.get(core, default_ev)
        rkey = ("done", ev.time.hex()) if (ev.done and ev.time is not None) else ("pending", ev.sequence)
        gkey = (rkey, wsig)
        owners, _, _ = grouped.setdefault(gkey, ([], phases, drain))
        owners.append(core)
    return tuple(_CohortWaveSpec(tuple(owners), phases, drain) for owners, phases, drain in grouped.values())


def _build_core_resource_table(
    n_cores: int,
    active_cores: tuple[int, ...],
    res_names: tuple[str, ...],
    placed_res: set[int],
    prog: _PeriodicCatlassProgram,
    engine: Engine,
    max_units: int,
    arrays: dict[str, list[int | float]],
) -> Slot[tuple[list[int], list[int]]]:
    """Build CSR ``(core_res_off, core_res_units)`` and verify coupled placement proportions."""
    aic_count = prog.datapath.aic_count
    ctx = prog.context.value if prog.context.present else None
    resources = engine.resources
    active_set = set(active_cores)
    core_res_off: list[int] = []
    core_res_units: list[int] = []
    per_core_len: dict[tuple[int, int], int] = {}
    for core in range(n_cores):
        owned_c = ctx.owned(core, aic_count, _OWNED_PERIODIC_ROLES) if ctx is not None else None
        for r_idx, rname in enumerate(res_names):
            core_res_off.append(len(core_res_units))
            if r_idx not in placed_res:
                continue
            units = tuple(owned_c.get(rname, ())) if owned_c is not None else (core,)
            if core in active_set:
                limit = int(resources[rname].units)
                if not units or len(units) > max_units:
                    return EMPTY_SLOT
                if any(type(u) is not int or u < 0 or u >= limit for u in units):
                    return EMPTY_SLOT
            per_core_len[(core, r_idx)] = len(units)
            core_res_units.extend(units)
    core_res_off.append(len(core_res_units))
    for sid, is_coupled in enumerate(arrays["st_coupled"]):
        l_len = int(arrays["st_link_len"][sid])
        if not is_coupled or l_len <= 1:
            continue
        l_off = int(arrays["st_link_off"][sid])
        for core in active_cores:
            first_u = first_tot = 0
            for k in range(l_len):
                r_idx = int(arrays["lnk_res"][l_off + k])
                tot_u = int(resources[res_names[r_idx]].units)
                if tot_u <= 1:
                    continue
                u_len = per_core_len[(core, r_idx)] if arrays["lnk_placed"][l_off + k] else tot_u
                if first_tot == 0:
                    first_u, first_tot = u_len, tot_u
                elif u_len * first_tot != first_u * tot_u:
                    return EMPTY_SLOT
    return Slot.of((core_res_off, core_res_units))



def _float_map_sig(mapping: Mapping[str, float]) -> tuple[tuple[str, str], ...]:
    """Build an exact IEEE-754 hex-keyed signature for a numeric rate/peak mapping."""
    return tuple(sorted(
        (key, float(value).hex()) for key, value in mapping.items()
    ))


def _pack_native_wave_plan(prog: _PeriodicCatlassProgram, engine: Engine) -> Slot[PackedWavePlan]:
    """Compile and cache an immutable C11 ``PackedWavePlan`` in the program's private cache."""
    from mindie_agent.sim.prediction.runtime.accel_terms import WAVE_MAX_RESOURCES, WAVE_MAX_UNITS

    waves = prog.waves
    n_waves = len(waves)
    res_names = tuple(engine.resources)
    nres = len(res_names)
    if n_waves == 0 or nres < 1 or nres > WAVE_MAX_RESOURCES:
        return EMPTY_SLOT
    all_cores = tuple(sorted({c for w in waves for coh in w for c in coh.cores}))
    if not all_cores:
        return EMPTY_SLOT
    n_cores = all_cores[-1] + 1
    if n_cores < 1 or n_cores > WAVE_MAX_UNITS:
        return EMPTY_SLOT
    hbm_aliases = engine._hbm_bus_aliases
    hbm_alias_sig = tuple(sorted((str(k), v) for k, v in hbm_aliases.items()))
    res_units = tuple(int(engine.resources[r].units) for r in res_names)
    res_policies = tuple(str(engine.resources[r].policy) for r in res_names)
    ctx = prog.context.value if prog.context.present else None
    if ctx is not None:
        aic_count = prog.datapath.aic_count
        pool_sig = tuple(sorted(ctx.pool_names.items()))
        placement_sig = tuple(
            (
                c,
                tuple(sorted(
                    (k, tuple(v))
                    for k, v in ctx.owned(c, aic_count, _OWNED_PERIODIC_ROLES).items()
                )),
            )
            for c in all_cores
        )
        ctx_sig: tuple[Hashable, ...] = (
            _float_map_sig(ctx.rates),
            _float_map_sig(ctx.compute_peaks),
            tuple(sorted(ctx.resource_names.items())),
            tuple(sorted(ctx.resource_units.items())),
            pool_sig,
            placement_sig,
        )
    else:
        ctx_sig = ()
    cache_key = (
        res_names,
        res_units,
        res_policies,
        hbm_alias_sig,
        prog.hbm_bus,
        ctx_sig,
    )
    cached_plan = prog._native_plan_cache.get(cache_key)
    if (
        cached_plan is not None
        and cached_plan.res_names == res_names
        and cached_plan.res_units == res_units
        and cached_plan.res_policies == res_policies
        and cached_plan.hbm_bus_aliases == hbm_alias_sig
    ):
        return Slot.of(cached_plan)
    rep_core = all_cores[0]
    res_index = {r: i for i, r in enumerate(res_names)}
    rep_owned = (
        Slot.of(ctx.owned(rep_core, prog.datapath.aic_count, _OWNED_PERIODIC_ROLES))
        if ctx is not None else EMPTY_SLOT
    )
    wave_wsig = [-1] * (n_waves * n_cores)
    wsig_map: dict[_WaveKey, int] = {}
    wsig_specs: list[tuple[tuple[_StepPhaseDescriptor, ...], _AccessRecord]] = []
    for w_idx, w_cohorts in enumerate(waves):
        row_base = w_idx * n_cores
        for coh in w_cohorts:
            wkey = (
                tuple((tuple(_panel_key(pan) for pan in ph.panels), ph.count) for ph in coh.phases),
                _ledger_key(coh.drain),
            )
            ws_id = wsig_map.get(wkey)
            if ws_id is None:
                ws_id = len(wsig_specs)
                wsig_map[wkey] = ws_id
                wsig_specs.append((coh.phases, coh.drain))
            for core in coh.cores:
                if wave_wsig[row_base + core] != -1:
                    return EMPTY_SLOT
                wave_wsig[row_base + core] = ws_id
    arrays: dict[str, list[int | float]] = {
        k: [] for k in (
            "wsig_prun_off", "wsig_prun_len", "wsig_drain_phase",
            "prun_phase", "prun_count", "phase_stage_off", "phase_stage_len",
            "phase_stages", "st_name_id", "st_coupled", "st_latency",
            "st_link_off", "st_link_len", "st_after_off", "st_after_len",
            "st_prev_off", "st_prev_len", "st_deliv_off", "st_deliv_len",
            "lnk_res", "lnk_work", "lnk_cap", "lnk_placed",
            "after_local", "prev_name_id", "deliv_ctr", "deliv_amt",
        )
    }
    placed_res: set[int] = set()
    name_ids: dict[str, int] = {}
    ctr_ids: dict[str, int] = {}
    phase_map: dict[tuple[_PanelKey, ...], int] = {}
    drain_map: dict[_LedgerKey, int] = {}
    l1a, l1b, l0a, l0b, _ = prog.slot_sizes
    l1_l0_sizes = (l1a, l1b, l0a, l0b)
    for phases, drain in wsig_specs:
        arrays["wsig_prun_off"].append(len(arrays["prun_phase"]))
        arrays["wsig_prun_len"].append(len(phases))
        for ph in phases:
            pkey = tuple(_panel_key(pan) for pan in ph.panels)
            ph_id = phase_map.get(pkey)
            if ph_id is None:
                stages = _build_step_stages(
                    ph.panels, prog.spec, prog.datapath, prog.context, prog.hbm_bus, rep_core, l1_l0_sizes,
                )
                span = _pack_wave_stage_tuple(
                    stages, rep_owned, rep_core, res_index, hbm_aliases, engine.resources,
                    WAVE_MAX_UNITS, placed_res, name_ids, ctr_ids, arrays,
                )
                if not span.present:
                    return EMPTY_SLOT
                ph_id = len(arrays["phase_stage_off"])
                phase_map[pkey] = ph_id
                arrays["phase_stage_off"].append(span.value[0])
                arrays["phase_stage_len"].append(span.value[1])
            arrays["prun_phase"].append(ph_id)
            arrays["prun_count"].append(int(ph.count))
        dkey = _ledger_key(drain)
        dph_id = drain_map.get(dkey)
        if dph_id is None:
            drain_stages: list[Stage] = []
            _append_access_stages(drain_stages, drain, rep_core, prog.context, prog.hbm_bus, "fixpipe")
            span = _pack_wave_stage_tuple(
                tuple(drain_stages), rep_owned, rep_core, res_index, hbm_aliases, engine.resources,
                WAVE_MAX_UNITS, placed_res, name_ids, ctr_ids, arrays,
            )
            if not span.present:
                return EMPTY_SLOT
            dph_id = len(arrays["phase_stage_off"])
            drain_map[dkey] = dph_id
            arrays["phase_stage_off"].append(span.value[0])
            arrays["phase_stage_len"].append(span.value[1])
        arrays["wsig_drain_phase"].append(dph_id)
    if not name_ids:
        return EMPTY_SLOT
    core_tbl = _build_core_resource_table(
        n_cores, all_cores, res_names, placed_res, prog, engine, WAVE_MAX_UNITS, arrays,
    )
    if not core_tbl.present:
        return EMPTY_SLOT
    core_res_off, core_res_units = core_tbl.value
    packed = _build_packed_wave_plan_struct(
        n_cores, n_waves, len(wsig_specs), len(name_ids),
        res_names, tuple(ctr_ids), all_cores,
        wave_wsig, core_res_off, core_res_units, arrays,
        res_units=res_units,
        res_policies=res_policies,
        hbm_bus_aliases=hbm_alias_sig,
    )
    if len(prog._native_plan_cache) < _NATIVE_PLAN_CACHE_MAX:
        prog._native_plan_cache[cache_key] = packed
    return Slot.of(packed)


def _ring_pool_demands(prog: _PeriodicCatlassProgram) -> tuple[tuple[str, int], ...]:
    """Return active ring-buffer ``(engine_pool_name, peak_bytes_per_core)`` demands."""
    if not prog.context.present:
        return ()
    pool_names = prog.context.value.pool_names
    l1a_sz, l1b_sz, l0a_sz, l0b_sz, l0c_sz = prog.slot_sizes
    candidates = (
        ("l1", _PAIR_DEPTH * (l1a_sz + l1b_sz)),
        ("l0a", _PAIR_DEPTH * l0a_sz),
        ("l0b", _PAIR_DEPTH * l0b_sz),
        ("l0c", l0c_sz),
    )
    out: list[tuple[str, int]] = []
    for role, sz in candidates:
        if sz > 0 and role in pool_names:
            pname = pool_names[role]
            out.append((pname, sz))
    return tuple(out)


def _sole_passive_latency_task(engine: Engine) -> tuple[Slot[_Task], float]:
    """Return ``(task, end_t)`` when the sole active task is a non-waking latency floor."""
    active = engine._active
    if not active:
        return EMPTY_SLOT, math.inf
    if len(active) != 1:
        return EMPTY_SLOT, -1.0
    key = next(iter(active))
    task = engine._tasks.get(key)
    if task is None:
        return EMPTY_SLOT, -1.0
    if (
        task.remaining
        or task.demand
        or task.latency <= 0.0
        or task.latency_from_first_service
        or task.event.started is None
        or task.callback.present
        or task.start_observer.present
        or task.acquire
        or task.free
        or task.deliveries
        or task.hbm_accounting
        or task.event._callbacks
        or (task.metadata and "occurrence" in task.metadata)
    ):
        return EMPTY_SLOT, -1.0
    end_t = float(task.event.started) + float(task.latency)
    if not math.isfinite(end_t):
        return EMPTY_SLOT, -1.0
    until = engine._active_until
    if any(ev is task.event for ev in until):
        return EMPTY_SLOT, -1.0
    tasks = engine._tasks
    for wseq in task.event._waiters:
        waiter = tasks.get(wseq)
        if waiter is None or waiter.waiting < _PAIR_DEPTH:
            return EMPTY_SLOT, -1.0
    return Slot.of(task), end_t


def _try_run_native_static_waves(
    prog: _PeriodicCatlassProgram, engine: Engine, name: str, complete: Event,
) -> bool:
    """Execute solo static periodic CATLASS waves in C11 with bit-exact state updates."""
    accel = engine._accel.value if engine._accel.present else None
    if accel is None or accel.mode == "python":
        return False
    ledger = engine.state_ledger.value if engine.state_ledger.present else None
    if (
        engine._trace_maxlen < 0
        or engine._wave_recorder.present
        or (ledger is not None and (ledger._event_commits or ledger._causal_stack))
        or engine._alloc_trace_maxlen < 0
        or engine._live_read_step_rec.present
        or not math.isinf(engine._active_horizon)
    ):
        return False
    if engine._trace_maxlen > 0 and accel._trace_blocks_epoch(engine):
        return False
    passive_slot, break_t = _sole_passive_latency_task(engine)
    passive_lat = passive_slot.value if passive_slot.present else None
    if break_t < 0.0:
        return False
    passive_key = passive_lat.event.sequence if passive_lat is not None else -1
    if (
        engine._ready_heap
        or engine._completable
        or engine._releases
        or engine._periodic_runs
        or engine._native_slots
        or any(
            k != passive_key and (t.event.started is not None or t.waiting == 0)
            for k, t in engine._tasks.items()
        )
    ):
        return False
    packed = packed_plan.value if (packed_plan := _pack_native_wave_plan(prog, engine)).present else None
    if packed is None:
        return False
    ring_demands = _ring_pool_demands(prog)
    unit_alloc = engine._sync_unit_allocated() if ring_demands else {}
    mem_pools = engine.memory_pools
    for pool, peak_need in ring_demands:
        if pool not in engine.pools or pool in mem_pools:
            return False
        cap = engine.pools[pool]
        for core in packed.active_cores:
            if unit_alloc.get((pool, core), 0) + peak_need > cap:
                return False
    from mindie_agent.sim.prediction.runtime.accel_waves import run_native_periodic_waves

    result = run_native_periodic_waves(engine, packed, break_t=break_t)
    if not result.present:
        return False
    (
        end_now, first_svc, last_svc, steps, completed, end_seq, svc_seen,
        out_busy, out_serv, out_deliv,
    ) = result.value
    engine.now = end_now
    for i, rname in enumerate(packed.res_names):
        engine.busy_ms[rname] = out_busy[i]
        engine.serviced[rname] = out_serv[i]
    for i, ctr_name in enumerate(packed.counter_names):
        engine.delivered[ctr_name] = out_deliv[i]
    engine.advance_steps += steps
    engine.completed_count += completed
    engine._sequence = end_seq
    if ring_demands:
        peak_unit = engine.peak_unit_allocated
        peak_pool = engine.peak_allocated
        for pool, peak_need in ring_demands:
            p_max = peak_pool[pool]
            for core in packed.active_cores:
                pair = (pool, core)
                val = unit_alloc.get(pair, 0) + peak_need
                prev_pu = peak_unit.get(pair)
                if prev_pu is None or val > prev_pu:
                    peak_unit[pair] = val
                if val > p_max:
                    p_max = val
            peak_pool[pool] = p_max
    accel.native_steps += steps
    accel.native_calls += 1
    accel.native_epochs_executed += 1
    accel.made_progress = True
    if accel.enabled:
        accel.seeded = False
    if engine._trace_maxlen > 0:
        engine.trace_dropped += completed
        if svc_seen and last_svc > first_svc:
            parts = name.split(":")
            ev_key = ":".join(parts[:_EVICTED_SPAN_KEY_PARTS]) if len(parts) >= _EVICTED_SPAN_KEY_PARTS else name
            spans = engine._evicted_service_spans.setdefault(ev_key, [])
            if spans and first_svc <= spans[-1][1]:
                spans[-1] = (min(spans[-1][0], first_svc), max(spans[-1][1], last_svc))
            else:
                spans.append((first_svc, last_svc))
    if passive_lat is not None and break_t <= end_now:
        engine._complete(passive_lat, moment=Slot.of(break_t))
    engine.resolve(complete)
    return True


def _start_static_periodic_ondemand(
    prog: _PeriodicCatlassProgram, engine: Engine, name: str, ready: Event, *, owner: str = "",
) -> Event:
    """Launch static dataparallel waves on demand with bitwise-exact runtime cohort re-unification."""
    stars = prog.datapath.stars_spec.value if prog.datapath.stars_spec.present else None
    launch_lat = (
        (stars.issue_interval_us + stars.first_issue_us) / _MS_PER_SECOND
        if stars is not None else 0.0
    )
    complete = engine.future(f"{name}:complete")
    l1a, l1b, l0a, l0b, l0c_sz = prog.slot_sizes
    l1_l0_sizes = (l1a, l1b, l0a, l0b)
    waves = prog.waves
    n_waves = len(waves)
    wave_tables: list[_CoreWaveTable] = []
    owner_ev: dict[int, Event] = {}
    pending_sinks: list[Event] = []
    wave_cursor = [0]

    def _finish(*_events: Event) -> None:
        still = tuple(dict.fromkeys((ev for ev in pending_sinks if not ev.done), False))
        if still:
            pending_sinks.clear()
            def resolve(_event: Event) -> None:
                engine.resolve(complete)

            engine.submit(
                f"{name}:drain", after=still, owner=owner,
                on_complete=resolve, native_hook=True,
            )
            return
        engine.resolve(complete)

    def _pump(*_events: Event) -> None:
        nonlocal wave_tables
        if not wave_tables:
            wave_tables = [_wave_core_table(w)[0] for w in waves]
        if pending_sinks:
            pending_sinks[:] = [ev for ev in pending_sinks if not ev.done]
        w_idx = wave_cursor[0]
        if w_idx >= n_waves:
            _finish()
            return
        wave_cursor[0] = w_idx + 1
        regrouped = _regroup_wave_by_ready(wave_tables[w_idx], owner_ev, launch_ev)
        progs = _build_cohort_programs(
            regrouped, w_idx, "", False,
            prog.spec, prog.datapath, prog.context, prog.hbm_bus, l1_l0_sizes, l0c_sz,
        )
        prev_run_ids = set(engine._periodic_runs) if len(progs) > 1 else None
        wave_evs: list[Event] = []
        for c_idx, (cores, cohort_prog, _, _) in enumerate(progs):
            deps = tuple(dict.fromkeys((owner_ev.get(c, launch_ev) for c in cores), False))
            pending_deps = tuple(ev for ev in deps if not ev.done)
            if not pending_deps:
                c_ready = deps[0]
            elif len(pending_deps) == 1:
                c_ready = pending_deps[0]
            else:
                c_ready = engine.submit(
                    f"{name}:w{w_idx}_c{c_idx}:join", after=pending_deps, owner=owner,
                )
            tag = f"{name}:wave_{w_idx}" if len(progs) == 1 else f"{name}:wave_{w_idx}_c{c_idx}"
            c_done = cohort_prog.start(engine, tag, c_ready, owner=owner)
            wave_evs.append(c_done)
            for c in cores:
                owner_ev[c] = c_done
        if prev_run_ids is not None:
            for rid, run in engine._periodic_runs.items():
                if rid not in prev_run_ids:
                    run["indexed"] = True
        pending_sinks.extend(ev for ev in wave_evs if not ev.done)
        if wave_cursor[0] >= n_waves:
            _finish()
            return
        if len(wave_evs) == 1:
            engine.submit(
                f"{name}:w{w_idx}:next", after=(wave_evs[0],), owner=owner,
                on_complete=_pump, native_hook=True,
            )
            return
        fired = False
        next_seqs: list[int] = []

        def _wake_once(*_events: Event) -> None:
            nonlocal fired
            if fired:
                return
            if all(ev.done for ev in wave_evs) and any(k in engine._tasks for k in next_seqs):
                return
            fired = True
            _pump()

        for s_idx, ev in enumerate(wave_evs):
            nev = engine.submit(
                f"{name}:w{w_idx}:next{s_idx}", after=(ev,), owner=owner,
                on_complete=_wake_once, native_hook=True,
            )
            next_seqs.append(nev.sequence)

    def _on_launch(*_events: Event) -> None:
        accel = engine._accel.value if engine._accel.present else None
        if accel is not None and accel.applying:
            engine.submit(
                f"{name}:dispatch", after=(), owner=owner,
                on_complete=_on_launch,
            )
            return
        if (
            accel is not None
            and accel.mode != "python"
            and engine._active_horizon <= engine.now
        ):
            engine._deferred_wave_hooks.append(_on_launch)
            return
        if _try_run_native_static_waves(prog, engine, name, complete):
            return
        _pump()

    launch_ev = engine.submit(
        f"{name}:launch", latency=launch_lat, after=(ready,), owner=owner,
        metadata=TaskSubmissionFields({"stars_launch": True}), on_complete=_on_launch, native_hook=True,
    )
    return complete


class _AccessDelivery(Protocol):
    def __call__(self, ledger: ByteLedger, resident: SectorCoverage, dirty: int, /) -> None: ...


class _FlushService(Protocol):
    def __call__(self) -> None: ...


class _DeliveryTotals:
    """Accumulate exact byte counts and service across live retirements."""

    def add(self, updates: Mapping[str, int | float | Fraction]) -> None:
        for name, amount in updates.items():
            self.values_by_name[name] += amount

    def __init__(self) -> None:
        self.values_by_name: defaultdict[str, int | float | Fraction] = defaultdict(int)


_FoldObservation = tuple[MemoryAccessPattern, Slot[ReuseKey], int, int, int]
_InFlight = dict[int, list[tuple[list[MemoryAccessPattern], int]]]


def _record_live_access_delivery(
    delivered: _DeliveryTotals, obligations: dict[str, list[TensorRangeObligation]], pattern: MemoryAccessPattern,
    rules: tuple[BurstTurnRule, ...], state: AdmissionMemoryView, ledger: ByteLedger, resident: SectorCoverage,
) -> None:
    turnaround: Fraction | int
    if ledger.dram_sector_bytes:
        has_knee = bool(state._knee_curves_by_die.get(pattern.die))
        if ledger.dram_bus_transaction_bytes == ledger.dram_sector_bytes:
            turnaround = Fraction(ledger.dram_sector_bytes)
        elif rules and not has_knee:
            cov = resident if ledger.l2_hit_bytes else SectorCoverage()
            turnaround = _rational_service(pattern.runs, cov, rules)
        else:
            turnaround = Fraction(ledger.dram_bus_transaction_bytes)
    else:
        turnaround = 0
    delivered.add({
        "logical_transfer_bytes": ledger.logical_tensor_bytes,
        "issued_copy_bytes": ledger.aligned_transfer_bytes,
        "dram_sector_bytes": ledger.dram_sector_bytes,
        "turnaround_service_bytes": turnaround,
        "realized_l2_hit_bytes": ledger.l2_hit_bytes,
        "realized_l2_miss_bytes": ledger.dram_miss_copy_bytes,
        "realized_hbm_delivered_bytes": ledger.dram_sector_bytes,
        "dram_bus_service_bytes": ledger.dram_bus_transaction_bytes,
    })
    if not pattern.visibility.private_workspace:
        entry = _logical_obligation(pattern)
        if entry.found:
            obligations[pattern.direction].extend(_split_entry_residency(entry.value, resident))


def _append_folded_warm_obligations(
    obligations: dict[str, list[TensorRangeObligation]], obs_records: Sequence[_FoldObservation],
    admitted: int,
) -> None:
    """Append unioned translated ``l2_warm`` read obligations for ``admitted`` folded periods."""
    grouped: dict[tuple[int, str, int, int, int, int, int, str, int], dict[int, MemoryAccessPattern]] = defaultdict(dict)
    for pat, _, disp, _, _ in obs_records:
        if pat.visibility.private_workspace or not pat.runs.runs:
            continue
        run = pat.runs.runs[0]
        col_group = run.base_byte % run.stride_bytes if (disp > 0 and run.stride_bytes > 0 and disp % run.stride_bytes == 0) else 0
        gkey = (pat.die, pat.tensor_id, pat.version, run.rows, run.row_bytes, run.stride_bytes, disp, run.layout, col_group)
        grouped[gkey].setdefault(run.base_byte, pat)
    out: list[TensorRangeObligation] = []
    for (_, _, _, rows, rb, stride, disp, layout, _), by_base in grouped.items():
        # Coalesce adjacent pair panels when possible; otherwise emit per-shifted run.
        items = [(by_base[b], b) for b in sorted(by_base)]
        first_pat = items[0][0]
        if disp > 0 and len(items) == _PAIR_DEPTH and items[1][1] - items[0][1] == rb and disp == _PAIR_DEPTH * rb:
            base0 = items[0][1] + disp
            coal_run = AddressRun(base0, rows, admitted * disp, stride, layout)
            coal_pat = replace(
                first_pat,
                logical_bytes=rows * admitted * disp,
                runs=replace(first_pat.runs, runs=(coal_run,)),
            )
            if (ob := _logical_obligation(coal_pat)).found:
                out.append(replace(ob.value, initial_residency="l2_warm"))
            continue
        if disp > 0 and len(items) == _PAIR_DEPTH and disp % stride == 0 and items[1][1] - items[0][1] == rows * stride and (disp // stride) == _PAIR_DEPTH * rows:
            base0 = items[0][1] + disp
            coal_run = AddressRun(base0, admitted * _PAIR_DEPTH * rows, rb, stride, layout)
            coal_pat = replace(
                first_pat,
                logical_bytes=admitted * _PAIR_DEPTH * rows * rb,
                runs=replace(first_pat.runs, runs=(coal_run,)),
            )
            if (ob := _logical_obligation(coal_pat)).found:
                out.append(replace(ob.value, initial_residency="l2_warm"))
            continue
        for pat, base_obs in items:
            if disp == 0:
                if (ob := _logical_obligation(pat)).found:
                    out.append(replace(ob.value, initial_residency="l2_warm"))
                continue
            for j in range(1, admitted + 1):
                shifted = replace(
                    pat,
                    runs=replace(pat.runs, runs=(replace(pat.runs.runs[0], base_byte=base_obs + j * disp),)),
                )
                if (ob := _logical_obligation(shifted)).found:
                    out.append(replace(ob.value, initial_residency="l2_warm"))
    if out:
        obligations["read"].extend(out)
        if len(obligations["read"]) > _COMPACT_OBLIGATION_THRESHOLD:
            obligations["read"] = list(_union_obligations(obligations["read"]))


def _start_live_periodic_catlass(
    prog: _PeriodicCatlassProgram, engine: Engine, name: str, ready: Event, *, owner: str = "",
) -> Event:
    """[Cohesive-Pipeline] Execute live-admitted CATLASS with Rev-1 flat-plateau warm-read folding."""
    from .catlass_catalog import _compute_b, _cube_dtype, _issued_ops

    _bind_hbm_bus_on_engine(engine, prog.hbm_bus)
    spec, p, dp, ctx, state, die = (
        prog.spec, prog.problem, prog.datapath, prog.context.value, prog.live_state.value, prog.die,
    )
    tk, micro_k = spec.l1_tile_shape[-1], spec.l0_tile_shape[-1]
    full, tail = divmod(p.k, tk)
    num_pairs = full // _PAIR_DEPTH
    complete = engine.future(f"{name}:complete")
    engine._live_skip_safe_targets.add(complete.sequence)
    die_mem_access = state.memory_access_for(die)
    sector = dp.memory_access.value.sector_bytes if dp.memory_access.present else DEFAULT_SECTOR_BYTES
    memo = Slot.of(_build_pattern_memo(
        spec, p, die, sector, die_mem_access,
    ))
    plan_probe = Lowering(dp, context=prog.context, memory_view=prog.live_state, die=die, live_admission=True)
    low = _MatrixLowerer(plan_probe, spec, p)
    blocks = ceil_div(p.m, low.tm) * ceil_div(p.n, low.tn)
    cores = spec.aic_budget
    full_mc = ceil_div(tk, micro_k)
    cube_dt = _cube_dtype(spec)
    aic_count = dp.aic_count
    l1a_sz, l1b_sz, l0a_sz, l0b_sz, l0c_sz = prog.slot_sizes
    a_elem = memo.value.a_elem.value if memo.value.a_elem.present else None
    disp_a = _PAIR_DEPTH * tk * a_elem if a_elem is not None else 0
    disp_b = _PAIR_DEPTH * tk * memo.value.b_stride
    delivered = _DeliveryTotals()
    obligations: dict[str, list[TensorRangeObligation]] = {"read": [], "write": []}
    lifetimes = _StreamingReuseLifetimes(
        state, pending=Slot.of(Counter(dict(prog.reuse_counts))) if prog.reuse_counts else EMPTY_SLOT,
    )
    stars = dp.stars_spec.value if dp.stars_spec.present else None
    launch_lat = (
        (stars.issue_interval_us + stars.first_issue_us) / _MS_PER_SECOND
        if stars is not None else 0.0
    )
    launch_fields = {"stars_launch": True}
    launch_ev = engine.submit(
        f"{name}:launch", latency=launch_lat, after=(ready,), owner=owner,
        metadata=TaskSubmissionFields(launch_fields),
    )
    owner_done: dict[int, Event] = {}
    pending_sinks: list[Event] = []
    wave_starts = list(range(0, blocks, cores))
    wave_cursor = [0]
    run_id = complete.sequence

    def scoped(items: _Allocations) -> _Allocations:
        return scope_allocations(name, items)

    def _submit_alloc(tag: str, acq: _Allocations, fre: _Allocations, after_evs: tuple[Event, ...]) -> Event:
        if not acq and not fre:
            return after_evs[0] if len(after_evs) == 1 else engine.submit(tag, after=after_evs, owner=owner)
        st = Stage(tag, acquire=scoped(acq), free=scoped(fre))
        if engine._accel.present:
            return _LiveAllocation(tag, st).start(engine, tag, after_evs[0] if len(after_evs) == 1 else engine.submit(f"{tag}:join", after=after_evs, owner=owner), owner=owner)
        return st.submit(engine, tag, after_evs, lambda x: x, owner)

    def _bound_proto(pat: MemoryAccessPattern, core: int) -> BoundAccess:
        del core
        copy_hit, copy_miss = _scaled_copy_rates(ctx, pat.pipe, 1.0)
        return ctx.bind_access(
            pat, None, hbm_bus=prog.hbm_bus.value if prog.hbm_bus.present else None, burst_rules=prog.burst_rules,
            copy_hit_bytes_per_ms=copy_hit.value if copy_hit.present else None, copy_miss_bytes_per_ms=copy_miss.value if copy_miss.present else None, commit=False,
        )

    def _record_wb(dirty_payload: int, actual_service: float) -> None:
        delivered.add({
            "dram_sector_bytes": dirty_payload,
            "turnaround_service_bytes": Fraction(actual_service),
            "realized_hbm_delivered_bytes": dirty_payload,
            "dram_bus_service_bytes": actual_service,
        })

    def _remove_run() -> None:
        engine._periodic_runs.pop(run_id, None)
        for seq, task_run in tuple(engine._periodic_tasks.items()):
            if task_run[0] == run_id:
                engine._periodic_tasks.pop(seq, None)

    def _finalize(*_events: Event) -> None:
        pending_sinks.clear()
        _remove_run()
        if not any(r.get("live_read_fold") for r in engine._periodic_runs.values()):
            engine._live_read_step_rec = EMPTY_SLOT
        lifetimes.close()
        engine._live_skip_safe_targets.discard(complete.sequence)
        prog.summary = prog.summary._record_delivery(
            delivered.values_by_name,
            _union_obligations(obligations["read"]),
            _union_obligations(obligations["write"]),
        )
        engine.resolve(complete)

    def _finish(*_events: Event) -> None:
        still = tuple(dict.fromkeys((ev for ev in pending_sinks if not ev.done), False))
        if still:
            pending_sinks.clear()
            engine.submit(
                f"{name}:drain", after=still, owner=owner,
                on_complete=_finalize, native_hook=True,
            )
            return
        _finalize()

    def _submit_panel_for_tile(
        tile: _ProductTile, t_idx: int, panel_idx: int, tag_base: str, t_after: tuple[Event, ...],
        prev_loaded: list[Slot[Event]], prev_l0_mma: list[Slot[Event]], prev_mma_box: list[Slot[Event]],
        run_slot: Slot[_PeriodicRun], in_flight_slot: Slot[_InFlight], pair_id: int,
    ) -> Event:
        run = run_slot.value if run_slot.present else None
        in_flight = in_flight_slot.value if in_flight_slot.present else None
        ks = panel_idx * tk
        kl = min(tk, p.k - ks)
        l1_slot = panel_idx % _PAIR_DEPTH
        gm_deps = t_after if not prev_loaded[l1_slot].present else (prev_loaded[l1_slot].value,)
        pat_a = _make_rect_pattern(spec, p, die, sector, p.a_id, spec.dtype_a, tile.row, ks, tile.m, kl, p.k, tile.owner, memo_slot=memo)
        pat_b = _make_rect_pattern(spec, p, die, sector, p.b_id, spec.dtype_b, ks, tile.col, kl, tile.n, p.n, tile.owner, memo_slot=memo)
        gm_evs = []
        for op_tag, pat, disp in (("gm_a", pat_a, disp_a), ("gm_b", pat_b, disp_b)):
            bound = _bound_proto(pat, tile.owner)
            pat_box = [pat]
            box_entry = (pat_box, disp)
            if in_flight is not None:
                in_flight.setdefault(pair_id, []).append(box_entry)

            def _mk_callbacks(pbox: list[MemoryAccessPattern] = pat_box, dp_disp: int = disp, b_entry: tuple[list[MemoryAccessPattern], int]=box_entry, pid: int=pair_id) -> tuple[Callable[[], MemoryAccessPattern], _AccessDelivery]:
                def _resolve() -> MemoryAccessPattern:
                    return lifetimes.resolve(pbox[0])

                def _on_deliv(ledger: ByteLedger, resident: SectorCoverage, dirty: int) -> None:
                    cur_pat = pbox[0]
                    _record_live_access_delivery(delivered, obligations, cur_pat, prog.burst_rules, state, ledger, resident)
                    if in_flight is not None:
                        lst = in_flight.get(pid)
                        if lst and b_entry in lst:
                            lst.remove(b_entry)
                    if run is not None:
                        if ledger.dram_miss_copy_bytes > 0 or ledger.dram_sector_bytes > 0 or dirty > 0 or dp_disp == 0:
                            run["plateau_eligible"] = False
                        elif run["plateau_eligible"]:
                            res_pat = lifetimes.resolve(cur_pat)
                            run["period_completions"].append((res_pat, dp_disp))
                            run["obs_records"].append((
                                res_pat, cur_pat.reuse_key, dp_disp,
                                ledger.logical_tensor_bytes, ledger.aligned_transfer_bytes,
                            ))
                    if cur_pat.reuse_key.present:
                        lifetimes.complete(cur_pat.reuse_key.value)

                return _resolve, _on_deliv

            res_fn, deliv_fn = _mk_callbacks()
            ev = engine.submit_bound_access(
                f"{tag_base}:{op_tag}", bound, after=gm_deps, owner=owner,
                memory_state=state, pattern=res_fn, on_delivery=deliv_fn,
                on_writeback_service=_record_wb,
            )
            gm_evs.append(ev)
        a_ev, b_ev = gm_evs
        loaded_last = None
        for u in range(full_mc):
            start_u = u * micro_k
            if start_u >= kl:
                break
            micro = min(kl - start_u, micro_k)
            l0_slot = (panel_idx * full_mc + u) % _PAIR_DEPTH
            prior_mma = prev_l0_mma[l0_slot]
            l0_cred = prior_mma.value if prior_mma.present else None
            l0a_deps = (a_ev,) if l0_cred is None else (a_ev, l0_cred)
            l0b_deps = (b_ev,) if l0_cred is None else (b_ev, l0_cred)
            ma = packed_bytes(tile.m * micro, spec.dtype_a)
            mb = packed_bytes(tile.n * micro, _compute_b(spec))
            wa = ctx.bind(Work(resources={"mte1": ma}))
            wb = ctx.bind(Work(resources={"mte1": mb}))
            mte1_pl = {k: v for k, v in ctx.owned(tile.owner, aic_count, ("mte1",)).items() if k in wa or k in wb}
            l0a_ev = engine.submit(f"{tag_base}:l0a_{u}", wa, after=l0a_deps, owner=owner, placement=mte1_pl)
            l0b_ev = engine.submit(f"{tag_base}:l0b_{u}", wb, after=l0b_deps, owner=owner, placement=mte1_pl)
            loaded_ev = engine.submit(f"{tag_base}:loaded_{u}", after=(l0a_ev, l0b_ev), owner=owner)
            loaded_last = loaded_ev
            wc = ctx.bind(Work(matrix={cube_dt: _issued_ops(tile.m, tile.n, micro, spec, dp)}))
            cube_pl = {k: v for k, v in ctx.owned(tile.owner, aic_count, ("cube",)).items() if k in wc}
            mma_deps = (loaded_ev,) if not prev_mma_box[0].present else (prev_mma_box[0].value, loaded_ev)
            declaration = {"logical_flops": _OPERAND_PAIR_COUNT * tile.m * tile.n * micro}
            mma_ev = engine.submit(
                f"{tag_base}:mma_{u}", wc, after=mma_deps, owner=owner, placement=cube_pl,
                metadata=TaskSubmissionFields(declaration),
            )
            prev_l0_mma[l0_slot] = Slot.of(mma_ev)
            prev_mma_box[0] = Slot.of(mma_ev)
        prev_loaded[l1_slot] = Slot.of(loaded_last) if loaded_last is not None else EMPTY_SLOT
        return prev_mma_box[0].value

    def _run_wave(*_events: Event) -> None:
        """[Cohesive-Pipeline] Execute one live-admitted CATLASS wave with bounded pair window."""
        w_idx = wave_cursor[0]
        if w_idx >= len(wave_starts):
            _finish()
            return
        wave_cursor[0] = w_idx + 1
        first = wave_starts[w_idx]
        tiles = tuple(low.tile(i) for i in range(first, min(first + cores, blocks)))
        tile_afters: list[tuple[Event, ...]] = []
        tile_ring_allocs: list[_Allocations] = []
        for t_idx, tile in enumerate(tiles):
            base_after = (owner_done.get(tile.owner, launch_ev),)
            allocs = (
                *_alloc_or_empty(prog.context, f"w{w_idx}_t{t_idx}_l1a0", "l1", l1a_sz, tile.owner),
                *_alloc_or_empty(prog.context, f"w{w_idx}_t{t_idx}_l1a1", "l1", l1a_sz, tile.owner),
                *_alloc_or_empty(prog.context, f"w{w_idx}_t{t_idx}_l1b0", "l1", l1b_sz, tile.owner),
                *_alloc_or_empty(prog.context, f"w{w_idx}_t{t_idx}_l1b1", "l1", l1b_sz, tile.owner),
                *_alloc_or_empty(prog.context, f"w{w_idx}_t{t_idx}_l0a0", "l0a", l0a_sz, tile.owner),
                *_alloc_or_empty(prog.context, f"w{w_idx}_t{t_idx}_l0a1", "l0a", l0a_sz, tile.owner),
                *_alloc_or_empty(prog.context, f"w{w_idx}_t{t_idx}_l0b0", "l0b", l0b_sz, tile.owner),
                *_alloc_or_empty(prog.context, f"w{w_idx}_t{t_idx}_l0b1", "l0b", l0b_sz, tile.owner),
                *_alloc_or_empty(prog.context, f"w{w_idx}_t{t_idx}_l0c0", "l0c", l0c_sz, tile.owner),
            )
            tile_ring_allocs.append(allocs)
            if allocs:
                acq_ev = _submit_alloc(f"{name}:w{w_idx}:t{t_idx}:ring_acq", allocs, (), base_after)
                tile_afters.append((acq_ev,))
            else:
                tile_afters.append(base_after)

        prev_loaded: list[list[Slot[Event]]] = [[EMPTY_SLOT, EMPTY_SLOT] for _ in tiles]
        prev_l0_mma: list[list[Slot[Event]]] = [[EMPTY_SLOT, EMPTY_SLOT] for _ in tiles]
        prev_mma: list[list[Slot[Event]]] = [[EMPTY_SLOT] for _ in tiles]
        in_flight_boxes: _InFlight = {}
        name_prefix = f"{name}:w{w_idx}:"
        fold_end = num_pairs - 1
        pair_cursor = [0]
        wave_finished_tail = [False]

        def _on_skip_commit(admitted: int) -> None:
            pair_cursor[0] += admitted
            for items in list(in_flight_boxes.values()):
                for pbox, dp_disp in items:
                    cur = pbox[0]
                    r0 = cur.runs.runs[0]
                    pbox[0] = replace(
                        cur,
                        runs=replace(cur.runs, runs=(replace(r0, base_byte=r0.base_byte + admitted * dp_disp),)),
                    )
            obs_recs = tuple(run["obs_records"])
            run["obs_records"].clear()
            for _, decl_key, _, log_b, al_b in obs_recs:
                delivered.values_by_name["logical_transfer_bytes"] += admitted * log_b
                delivered.values_by_name["issued_copy_bytes"] += admitted * al_b
                delivered.values_by_name["realized_l2_hit_bytes"] += admitted * al_b
                if decl_key.present and lifetimes.pending.present:
                    lifetimes.pending.value[decl_key.value] -= admitted
            _append_folded_warm_obligations(obligations, obs_recs, admitted)

        run: _PeriodicRun = {
            "live_read_fold": True,
            "name_prefix": name_prefix,
            "view": state,
            "die": die,
            "phase_ordinal": 0,
            "phase_end": fold_end,
            "next": 0,
            "finished": 0,
            "live_tiles": set(),
            "retire_tiles": {},
            "slots": (),
            "plateau_eligible": True,
            "period_completions": [],
            "obs_records": [],
            "on_live_skip_commit": _on_skip_commit,
        }
        engine._periodic_runs[run_id] = run

        def _cleanup_run() -> None:
            _remove_run()
            if not any(r.get("live_read_fold") for r in engine._periodic_runs.values()):
                engine._live_read_step_rec = EMPTY_SLOT

        def _finish_wave_tail() -> None:
            if wave_finished_tail[0]:
                return
            wave_finished_tail[0] = True
            run["plateau_eligible"] = False
            engine._live_read_step_rec = EMPTY_SLOT
            tail_start = _PAIR_DEPTH * (num_pairs - 1)
            tail_panels = range(tail_start, full + bool(tail))
            fix_evs: list[Event] = []
            for t_idx, tile in enumerate(tiles):
                for p_idx in tail_panels:
                    _submit_panel_for_tile(
                        tile, t_idx, p_idx, f"{name}:w{w_idx}:tail_t{t_idx}_k{p_idx}",
                        tile_afters[t_idx], prev_loaded[t_idx], prev_l0_mma[t_idx],
                        prev_mma[t_idx], EMPTY_SLOT, EMPTY_SLOT, -1,
                    )
                out_pat = _make_output_pattern(spec, p, tile, die, sector, memo_slot=memo)
                out_bound = _bound_proto(out_pat, tile.owner)

                def _mk_out(op: MemoryAccessPattern = out_pat) -> tuple[Callable[[], MemoryAccessPattern], _AccessDelivery]:
                    def _res() -> MemoryAccessPattern:
                        return lifetimes.resolve(op)

                    def _deliv(ledger: ByteLedger, resident: SectorCoverage, dirty: int) -> None:
                        del dirty
                        _record_live_access_delivery(delivered, obligations, op, prog.burst_rules, state, ledger, resident)
                        if op.reuse_key.present:
                            lifetimes.complete(op.reuse_key.value)

                    return _res, _deliv

                out_res, out_deliv = _mk_out()
                fix_ev = engine.submit_bound_access(
                    f"{name}:w{w_idx}:t{t_idx}:fixpipe", out_bound,
                    after=(prev_mma[t_idx][0].value,), owner=owner,
                    memory_state=state, pattern=out_res, on_delivery=out_deliv,
                    on_writeback_service=_record_wb,
                )
                if tile_ring_allocs[t_idx]:
                    fix_ev = _submit_alloc(
                        f"{name}:w{w_idx}:t{t_idx}:ring_free", (), tile_ring_allocs[t_idx], (fix_ev,),
                    )
                owner_done[tile.owner] = fix_ev
                fix_evs.append(fix_ev)
            if pending_sinks:
                pending_sinks[:] = [ev for ev in pending_sinks if not ev.done]
            pending_sinks.extend(ev for ev in fix_evs if not ev.done)
            if wave_cursor[0] >= len(wave_starts):
                _finish()
                return
            fired = False

            def _wake_next_wave(*_events: Event) -> None:
                nonlocal fired
                if not fired:
                    fired = True
                    _cleanup_run()
                    _run_wave()

            for s_idx, ev in enumerate(fix_evs):
                engine.submit(
                    f"{name}:w{w_idx}:next_wave_{s_idx}", after=(ev,), owner=owner,
                    on_complete=_wake_next_wave, native_hook=True,
                )

        def _submit_next_pair() -> None:
            p_id = pair_cursor[0]
            if p_id >= fold_end:
                return
            pair_cursor[0] = p_id + 1
            run["next"] = pair_cursor[0]
            run["live_tiles"].add(p_id)
            run["slots"] = tuple(sorted(t - run["finished"] for t in run["live_tiles"]))
            mma_ends = []
            for t_idx, tile in enumerate(tiles):
                for p_off in range(_PAIR_DEPTH):
                    m_ev = _submit_panel_for_tile(
                        tile, t_idx, _PAIR_DEPTH * p_id + p_off,
                        f"{name_prefix}p{p_id}:t{t_idx}:k{p_off}",
                        tile_afters[t_idx], prev_loaded[t_idx], prev_l0_mma[t_idx],
                        prev_mma[t_idx], Slot.of(run), Slot.of(in_flight_boxes), p_id,
                    )
                mma_ends.append(m_ev)

            def retire_pair(_event: Event, pair_id: int = p_id) -> None:
                _on_pair_retire(pair_id)

            retire_ev = engine.submit(
                f"{name_prefix}p{p_id}:retire", after=tuple(mma_ends), owner=owner,
                on_complete=retire_pair, native_hook=True,
            )
            run["retire_tiles"][retire_ev.sequence] = p_id

        def _on_pair_retire(orig_pid: int) -> None:
            in_flight_boxes.pop(orig_pid, None)
            run["finished"] += 1
            fin = run["finished"]
            run["live_tiles"].discard(fin - 1)
            run["slots"] = tuple(sorted(t - fin for t in run["live_tiles"]))
            if run["finished"] == 1:
                run["period_completions"].clear()
                run["obs_records"].clear()
            if pair_cursor[0] < fold_end:
                _submit_next_pair()
            elif not wave_finished_tail[0]:
                _finish_wave_tail()

        for _ in range(min(_PAIR_DEPTH, fold_end)):
            _submit_next_pair()

    _run_wave()
    return complete


@dataclass(slots=True)
class _PeriodicCatlassFields:
    """Exact pair-step periodic CATLASS program backed by ``PipelineTemplateProgram``."""

    spec: CatlassKernelSpec
    problem: CatlassProblem
    datapath: DatapathCapabilitySpec
    context: Slot[_RecipeContextLike]
    die: int
    hbm_bus: Slot[HbmBusSpec]
    waves: tuple[tuple[_CohortWaveSpec, ...], ...]
    slot_sizes: tuple[int, int, int, int, int]
    burst_rules: tuple[BurstTurnRule, ...]
    summary: FusedRegionSummary
    resource_work: tuple[tuple[str, float], ...] = ()
    initial_state: Slot[AdmissionMemoryView] = EMPTY_SLOT
    streamk_partials: tuple[_StreamkPartialCohortSpec, ...] = ()
    streamk_partial_count: Slot[int] = EMPTY_SLOT
    reduce_tasks: tuple[_SplitkReduceSpec, ...] = ()
    tail_waves: tuple[tuple[_CohortWaveSpec, ...], ...] = ()
    has_cross_core_flag: bool = False
    init_order_invariant: bool = False
    knee_curve: tuple[tuple[float, float], ...] = ()
    granule_bytes: int = 0
    mem_access_die: Slot[MemoryAccessSpec] = EMPTY_SLOT
    live_state: Slot[AdmissionMemoryView] = EMPTY_SLOT
    reuse_counts: tuple[tuple[ReuseKey, int], ...] = ()
    tile_solution: Slot[TileSolution] = EMPTY_SLOT


class _PeriodicCatlassProgram(_PeriodicCatlassFields):
    """Executable periodic CATLASS plan with session-local rebinding and packing."""

    __slots__ = ("_rebound_cache", "_native_plan_cache")
    __eq__ = object.__eq__
    __hash__ = object.__hash__

    def __init__(
        self,
        spec: CatlassKernelSpec,
        problem: CatlassProblem,
        datapath: DatapathCapabilitySpec,
        context: Slot[_RecipeContextLike],
        die: int,
        hbm_bus: Slot[HbmBusSpec],
        waves: tuple[tuple[_CohortWaveSpec, ...], ...],
        slot_sizes: tuple[int, int, int, int, int],
        burst_rules: tuple[BurstTurnRule, ...],
        summary: FusedRegionSummary,
        resource_work: tuple[tuple[str, float], ...] = (),
        initial_state: Slot[AdmissionMemoryView] = EMPTY_SLOT,
        streamk_partials: tuple[_StreamkPartialCohortSpec, ...] = (),
        streamk_partial_count: Slot[int] = EMPTY_SLOT,
        reduce_tasks: tuple[_SplitkReduceSpec, ...] = (),
        tail_waves: tuple[tuple[_CohortWaveSpec, ...], ...] = (),
        has_cross_core_flag: bool = False,
        init_order_invariant: bool = False,
        knee_curve: tuple[tuple[float, float], ...] = (),
        granule_bytes: int = 0,
        mem_access_die: Slot[MemoryAccessSpec] = EMPTY_SLOT,
        live_state: Slot[AdmissionMemoryView] = EMPTY_SLOT,
        reuse_counts: tuple[tuple[ReuseKey, int], ...] = (),
        tile_solution: Slot[TileSolution] = EMPTY_SLOT,
    ) -> None:
        super().__init__(
            spec, problem, datapath, context, die, hbm_bus, waves, slot_sizes, burst_rules, summary,
            resource_work, initial_state, streamk_partials, streamk_partial_count, reduce_tasks,
            tail_waves, has_cross_core_flag, init_order_invariant, knee_curve, granule_bytes,
            mem_access_die, live_state, reuse_counts, tile_solution,
        )
        self._rebound_cache: dict[tuple[Hashable, ...], _PeriodicCatlassProgram] = {}
        self._native_plan_cache: dict[tuple[Hashable, ...], PackedWavePlan] = {}

    def with_context(self, datapath: DatapathCapabilitySpec, context: _RecipeContextLike) -> _PeriodicCatlassProgram:
        """Rebind wave/phase descriptors in O(1) on compatible HW; re-solve on any HW change."""
        live_adm = self.live_state.present
        probe = Lowering(
            datapath, context=Slot.of(context),
            memory_view=self.live_state,
            die=self.die, live_admission=live_adm,
        )
        has_l2_rate = "l2" in context.rates
        self_has_l2_rate = not self.context.present or "l2" in self.context.value.rates
        probe_knee = probe.state._knee_curves_by_die.get(self.die, ())
        probe_granule = probe.state._granule_by_die.get(self.die, probe.state.granule_bytes)
        probe_mem_access = probe.state.memory_access_for(self.die)
        hw_sig = _periodic_datapath_sig(datapath)
        same_hw = hw_sig == _periodic_datapath_sig(self.datapath)
        if (
            same_hw
            and (self.context.present or self.init_order_invariant or live_adm)
            and probe_mem_access == self.mem_access_die
            and probe_knee == self.knee_curve
            and probe_granule == self.granule_bytes
            and probe.burst_rules == self.burst_rules
            and has_l2_rate == self_has_l2_rate
        ):
            return replace(
                self, datapath=datapath, context=Slot.of(context), hbm_bus=Slot.of(probe.hbm_bus) if probe.hbm_bus is not None else EMPTY_SLOT,
            )
        cache_key = (
            hw_sig, probe_mem_access, probe_knee,
            probe_granule, probe.burst_rules, has_l2_rate,
        )
        if not live_adm:
            cached = self._rebound_cache.get(cache_key)
            if cached is not None:
                return replace(
                    cached, datapath=datapath, context=Slot.of(context), hbm_bus=Slot.of(probe.hbm_bus) if probe.hbm_bus is not None else EMPTY_SLOT,
                )
        from .catlass_catalog import solve_catlass_tile

        warm_view = (
            self.live_state if live_adm
            else deepcopy(self.initial_state)
        )
        sol = solve_catlass_tile(
            self.spec, self.problem, datapath,
            memory_view=warm_view, die=self.die,
        )
        rebuilt = lower_catlass_periodic(
            self.spec, self.problem, datapath, sol,
            context=Slot.of(context),
            memory_view=warm_view, die=self.die,
            live_admission=live_adm, region_id=self.summary.region_id,
        ).program
        if not isinstance(rebuilt, _PeriodicCatlassProgram):
            raise ModelingError("catlass_periodic_rebind_program_mismatch")
        if not live_adm:
            self._rebound_cache[cache_key] = replace(rebuilt)
        return rebuilt

    def start(self, engine: ProgramRuntime, name: str, ready: Event, *, owner: str = "") -> Event:
        if TYPE_CHECKING:
            assert isinstance(engine, Engine)
        if self.live_state.present:
            return _start_live_periodic_catlass(self, engine, name, ready, owner=owner)
        _bind_hbm_bus_on_engine(engine, self.hbm_bus)
        is_mutex = self.spec.dispatch_policy == "MmadPingpongMutex"
        if (len(self.waves) > _ON_DEMAND_WAVE_THRESHOLD
                and not is_mutex
                and not self.has_cross_core_flag
                and not self.streamk_partials
                and not self.reduce_tasks
                and not self.tail_waves):
            return _start_static_periodic_ondemand(self, engine, name, ready, owner=owner)
        stars = self.datapath.stars_spec.value if self.datapath.stars_spec.present else None
        launch_lat = ((stars.issue_interval_us + stars.first_issue_us) / _MS_PER_SECOND
                      if stars is not None else 0.0)
        stages: list[Stage] = [Stage("launch", latency=launch_lat, metadata={"stars_launch": True})]
        l0c_depth = self.spec.stages[-1]
        owner_prev: dict[int, str] = {}
        owner_fix_history: dict[int, list[str]] = {}
        l1a, l1b, l0a, l0b, l0c_sz = self.slot_sizes
        l1_l0_sizes = (l1a, l1b, l0a, l0b)
        _emit_periodic_waves(
            stages, self.waves, owner_prev, owner_fix_history, "launch", "",
            is_mutex, l0c_depth, self.spec, self.datapath, self.context, self.hbm_bus, l1_l0_sizes, l0c_sz,
        )
        part_names: list[str] = []
        aic_count = self.datapath.aic_count
        for sk_idx, sk_cohort in enumerate(self.streamk_partials):
            for sub_idx, sub_cores in enumerate(_split_colliding_cores(sk_cohort.cores, self.context, aic_count)):
                c0 = sub_cores[0]
                deps = tuple(dict.fromkeys((owner_prev.get(c, "launch") for c in sub_cores), False))
                for p_idx, (part_phases, part_drain) in enumerate(sk_cohort.parts):
                    l0c_alloc = _alloc_or_empty(self.context, "l0c", "l0c", l0c_sz, c0)
                    setup = ((_widen_stage(
                        Stage("l0c_acq", acquire=l0c_alloc, keep_empty=bool(l0c_alloc)),
                        sub_cores, self.context, aic_count,
                    ),) if l0c_alloc else ())
                    phases = tuple(
                        PipelinePhase(
                            f"p{ph_idx}",
                            tuple(
                                _widen_stage(st, sub_cores, self.context, aic_count)
                                for st in _build_step_stages(
                                    ph.panels, self.spec, self.datapath, self.context,
                                    self.hbm_bus, c0, l1_l0_sizes,
                                )
                            ),
                            ph.count,
                        )
                        for ph_idx, ph in enumerate(part_phases)
                    )
                    drain_stages: list[Stage] = []
                    _append_access_stages(
                        drain_stages, part_drain, c0, self.context, self.hbm_bus, "partial", free=l0c_alloc,
                    )
                    drain = tuple(_widen_stage(st, sub_cores, self.context, aic_count) for st in drain_stages)
                    prog = PipelineTemplateProgram(
                        PipelineTemplate(owner=c0, slots=_PAIR_DEPTH, phases=phases, setup=setup, drain=drain),
                    )
                    s_name = f"sk_g{sk_idx}_s{sub_idx}_p{p_idx}"
                    stages.append(Stage(s_name, after=deps, program=Slot.of(prog)))
                    deps = (s_name,)
                part_names.extend(deps)
        if self.has_cross_core_flag:
            flag_after = (
                tuple(part_names) if self.streamk_partials
                else tuple(dict.fromkeys(owner_prev.values(), False)) or ("launch",)
            )
            flag_meta = (
                {"streamk_partial_count": self.streamk_partial_count.value}
                if self.streamk_partial_count.present else {}
            )
            stages.append(Stage("cross_core_set_flag", after=flag_after, metadata=flag_meta))
        if self.reduce_tasks:
            _emit_splitk_reduce_stages(
                stages, self.reduce_tasks, "cross_core_set_flag", self.datapath, self.context, self.hbm_bus,
            )
        if self.tail_waves:
            _emit_periodic_waves(
                stages, self.tail_waves, {}, {}, "cross_core_set_flag", "tail_",
                False, l0c_depth, self.spec, self.datapath, self.context, self.hbm_bus, l1_l0_sizes, l0c_sz,
            )
        return KernelProgram(tuple(stages)).start(engine, name, ready, owner=owner)


@dataclass(frozen=True, slots=True)
class _PatternMemo:
    """Precomputed immutable tensor geometry, reuse keys, and die memory-access defaults."""

    sector: int
    l2_line: Slot[int]
    l2_sector: Slot[int]
    burst_granule: int
    scatter_open: int
    a_stride: int
    b_stride: int
    a_elem: Slot[int]
    b_elem: Slot[int]
    key_a: ReuseKey
    key_b: Slot[ReuseKey]
    key_sa: Slot[ReuseKey]
    key_sb: Slot[ReuseKey]
    key_c: ReuseKey


def _build_pattern_memo(
    spec: CatlassKernelSpec, p: CatlassProblem, die: int, sector: int, mem_access: Slot[MemoryAccessSpec],
) -> _PatternMemo:
    a_one = packed_bytes(1, spec.dtype_a)
    a_elem = a_one if packed_bytes(_OPERAND_PAIR_COUNT, spec.dtype_a) == _OPERAND_PAIR_COUNT * a_one else None
    b_one = packed_bytes(1, spec.dtype_b)
    b_elem = b_one if packed_bytes(_OPERAND_PAIR_COUNT, spec.dtype_b) == _OPERAND_PAIR_COUNT * b_one else None
    bypass_b = spec.l2_cache_hint_b == "disable"
    key_a = ReuseKey(die, p.a_id, 0, reuse_stream=f"{p.a_id}:0")
    key_b = None if bypass_b else ReuseKey(die, p.b_id, p.b_version, reuse_stream=f"{p.b_id}:{p.b_version}")
    key_sa = ReuseKey(die, p.a_id + ":scale", 0, reuse_stream=f"{p.a_id}:scale:0") if spec.mx_scale_group else None
    key_sb = (
        None if (bypass_b or not spec.mx_scale_group)
        else ReuseKey(die, p.b_id + ":scale", 0, reuse_stream=f"{p.b_id}:scale:0")
    )
    return _PatternMemo(
        sector=sector,
        l2_line=Slot.of(mem_access.value.l2_line_bytes) if mem_access.present else EMPTY_SLOT,
        l2_sector=Slot.of(mem_access.value.l2_sector_bytes) if mem_access.present else EMPTY_SLOT,
        burst_granule=mem_access.value.hbm_burst_granule_bytes if mem_access.present else 0,
        scatter_open=mem_access.value.hbm_scatter_row_open_bytes if mem_access.present else 0,
        a_stride=packed_bytes(p.k, spec.dtype_a),
        b_stride=packed_bytes(p.n, spec.dtype_b),
        a_elem=Slot.of(a_elem) if a_elem is not None else EMPTY_SLOT,
        b_elem=Slot.of(b_elem) if b_elem is not None else EMPTY_SLOT,
        key_a=key_a,
        key_b=Slot.of(key_b) if key_b is not None else EMPTY_SLOT,
        key_sa=Slot.of(key_sa) if key_sa is not None else EMPTY_SLOT,
        key_sb=Slot.of(key_sb) if key_sb is not None else EMPTY_SLOT,
        key_c=ReuseKey(die, p.c_id, 1, reuse_stream=f"{p.c_id}:1"),
    )


def _make_rect_pattern(
    spec: CatlassKernelSpec, p: CatlassProblem, die: int, sector: int, tensor: str, dtype: str,
    row: int, col: int, rows: int, cols: int, width: int, owner: int,
    *, bypass: bool = False, memo_slot: Slot[_PatternMemo] = EMPTY_SLOT,
) -> MemoryAccessPattern:
    is_b = tensor == p.b_id
    if memo_slot.present:
        memo = memo_slot.value
        stride = memo.b_stride if is_b else memo.a_stride
        eb = (memo.b_elem.value if memo.b_elem.present else None) if is_b else (memo.a_elem.value if memo.a_elem.present else None)
        if eb is not None:
            col_off, rb = col * eb, cols * eb
        else:
            col_off = packed_bytes(col, dtype)
            rb = packed_bytes(col + cols, dtype) - col_off
            if rb != packed_bytes(cols, dtype):
                raise ModelingError("catlass_packed_tile_unaligned")
        key = None if bypass else ((memo.key_b.value if memo.key_b.present else None) if is_b else memo.key_a)
        run_plan = AddressRunPlan(
            (AddressRun((p.b_base_byte if is_b else 0) + row * stride + col_off, rows, rb, stride, "RowMajor"),),
            sector_bytes=Slot.of(memo.sector), l2_line_bytes=memo.l2_line, l2_sector_bytes=memo.l2_sector,
            hbm_burst_granule_bytes=memo.burst_granule, hbm_scatter_row_open_bytes=memo.scatter_open,
        )
        return MemoryAccessPattern(
            tensor, p.b_version if is_b else 0, die, owner, "read", "mte2_aic", rb * rows,
            run_plan, (Slot.of(key) if key is not None else EMPTY_SLOT), EMPTY_SLOT, _VIS_READ,
        )
    stride = packed_bytes(width, dtype)
    col_off = packed_bytes(col, dtype)
    rb = packed_bytes(col + cols, dtype) - col_off
    if rb != packed_bytes(cols, dtype):
        raise ModelingError("catlass_packed_tile_unaligned")
    base = p.b_base_byte if is_b else 0
    version = p.b_version if is_b else 0
    run = AddressRun(base + row * stride + col_off, rows, rb, stride, "RowMajor")
    key = None if bypass else ReuseKey(die, tensor, version, reuse_stream=f"{tensor}:{version}")
    return MemoryAccessPattern(
        tensor, version, die, owner, "read", "mte2_aic", rb * rows,
        AddressRunPlan((run,), sector_bytes=Slot.of(sector)), (Slot.of(key) if key is not None else EMPTY_SLOT), EMPTY_SLOT, _VIS_READ,
    )


def _make_scale_pattern(
    spec: CatlassKernelSpec, p: CatlassProblem, die: int, sector: int, tensor: str, row: int, col: int, rows: int, cols: int,
    width: int, owner: int, *, is_a: bool, bypass: bool = False, memo_slot: Slot[_PatternMemo] = EMPTY_SLOT,
) -> MemoryAccessPattern:

    del width
    k_scales_total = ceil_div(p.k, MX_SCALE_GROUP)
    g_lo, sc = _mx_scale_group_span(col, cols) if is_a else _mx_scale_group_span(row, rows)
    outer_start, outer_count, outer_total = (row, rows, p.m) if is_a else (col, cols, p.n)
    k_contiguous = (spec.layout_a == "RowMajor") if is_a else (spec.layout_b == "ColumnMajor")
    runs = _mx_scale_runs(
        outer_start, outer_count, outer_total, g_lo, sc, k_scales_total,
        k_contiguous=k_contiguous,
    )
    tid = tensor + ":scale"
    if memo_slot.present:
        memo = memo_slot.value
        key = None if bypass else ((memo.key_sa.value if memo.key_sa.present else None) if is_a else (memo.key_sb.value if memo.key_sb.present else None))
        run_plan = AddressRunPlan(
            runs,
            sector_bytes=Slot.of(memo.sector), l2_line_bytes=memo.l2_line, l2_sector_bytes=memo.l2_sector,
            hbm_burst_granule_bytes=memo.burst_granule, hbm_scatter_row_open_bytes=memo.scatter_open,
        )
        return MemoryAccessPattern(
            tid, 0, die, owner, "read", "mte2_aic", outer_count * sc, run_plan, (Slot.of(key) if key is not None else EMPTY_SLOT), EMPTY_SLOT, _VIS_READ,
        )
    key = None if bypass else ReuseKey(die, tid, 0, reuse_stream=f"{tid}:0")
    return MemoryAccessPattern(
        tid, 0, die, owner, "read", "mte2_aic", outer_count * sc,
        AddressRunPlan(runs, sector_bytes=Slot.of(sector)), (Slot.of(key) if key is not None else EMPTY_SLOT), EMPTY_SLOT, _VIS_READ,
    )


def _make_output_pattern(
    spec: CatlassKernelSpec, p: CatlassProblem, tile: _TileCoordinates, die: int, sector: int, *, memo_slot: Slot[_PatternMemo] = EMPTY_SLOT,
    pipe: Literal["fixpipe", "mte3"] = "fixpipe", owner: Slot[int] = EMPTY_SLOT,
) -> MemoryAccessPattern:
    dtype = spec.dtype_c
    eff_owner = owner.value_or(tile.owner)
    if spec.layout_c == "RowMajor":
        stride = packed_bytes(p.n, dtype)
        rb = packed_bytes(tile.n, dtype)
        run = AddressRun(tile.row * stride + packed_bytes(tile.col, dtype), tile.m, rb, stride)
        amt = rb * tile.m
    else:
        stride = packed_bytes(p.m, dtype)
        cb = packed_bytes(tile.m, dtype)
        run = AddressRun(tile.col * stride + packed_bytes(tile.row, dtype), tile.n, cb, stride)
        amt = cb * tile.n
    if memo_slot.present:
        memo = memo_slot.value
        run_plan = AddressRunPlan(
            (run,), sector_bytes=Slot.of(memo.sector), l2_line_bytes=memo.l2_line, l2_sector_bytes=memo.l2_sector,
            hbm_burst_granule_bytes=memo.burst_granule, hbm_scatter_row_open_bytes=memo.scatter_open,
        )
        return MemoryAccessPattern(p.c_id, 1, die, eff_owner, "write", pipe, amt, run_plan, Slot.of(memo.key_c), EMPTY_SLOT, _VIS_WRITE)
    key = ReuseKey(die, p.c_id, 1, reuse_stream=f"{p.c_id}:1")
    return MemoryAccessPattern(
        p.c_id, 1, die, eff_owner, "write", pipe, amt,
        AddressRunPlan((run,), sector_bytes=Slot.of(sector)), Slot.of(key), EMPTY_SLOT, _VIS_WRITE,
    )


def _make_partial_pattern(
    spec: CatlassKernelSpec, p: CatlassProblem, tile: _TileCoordinates, run: AddressRun, size: int, die: int, sector: int,
    *, direction: Literal["read", "write"], pipe: Literal["fixpipe", "mte2_aiv"], owner: int, memo_slot: Slot[_PatternMemo] = EMPTY_SLOT,
) -> MemoryAccessPattern:
    scratch = p.c_id + ":splitk"
    key = ReuseKey(die, scratch, 0, reuse_stream=f"{scratch}:0")
    if memo_slot.present:
        memo = memo_slot.value
        run_plan = AddressRunPlan(
            (run,), sector_bytes=Slot.of(memo.sector), l2_line_bytes=memo.l2_line, l2_sector_bytes=memo.l2_sector,
            hbm_burst_granule_bytes=memo.burst_granule, hbm_scatter_row_open_bytes=memo.scatter_open,
        )
    else:
        run_plan = AddressRunPlan((run,), sector_bytes=Slot.of(sector))
    return MemoryAccessPattern(scratch, 0, die, owner, direction, pipe, size, run_plan, Slot.of(key), EMPTY_SLOT, _VIS_PRIVATE)


def _scale_panel_count(spec: CatlassKernelSpec, k_start: int, k_stop: int) -> int:
    """Count K panels in ``range(k_start, k_stop)`` that fetch MX scales from GM."""
    if not spec.mx_scale_group or k_stop <= k_start:
        return 0
    factor = spec.l1_scale_factor_k
    return ceil_div(k_stop, factor) - ceil_div(k_start, factor)


def _exact_tile_stage_count(
    spec: CatlassKernelSpec, gk: int, total_micros: int, has_ctx: bool, *, scale_panels: Slot[int] = EMPTY_SLOT,
) -> int:
    """Exact unrolled stage count for one double-buffered dataparallel ordinary tile."""
    sc_panels = scale_panels.value if scale_panels.present else _scale_panel_count(spec, 0, gk)
    fill_stages = _OPERAND_PAIR_COUNT * (gk + sc_panels)
    ring_gens = (gk, gk, total_micros, total_micros, _L0C_DEPTH)
    ring_stages = 0
    for depth, gens in zip(spec.stages, ring_gens, strict=True):
        slots_used = min(depth, gens)
        ring_stages += slots_used + _RING_GEN_STAGES * gens + (slots_used if has_ctx else 0)
    return fill_stages + _MICRO_WORK_STAGES * total_micros + _TILE_FINISH_STAGES + ring_stages


def _exact_mutex_stage_count(
    spec: CatlassKernelSpec, core_tile_counts: Counter[int], gk: int, total_micros: int, has_ctx: bool,
) -> int:
    """Exact unrolled stage count for persistent-ring ``MmadPingpongMutex`` across all tiles."""
    fill_stages = _OPERAND_PAIR_COUNT * (gk + _scale_panel_count(spec, 0, gk))
    per_tile_gens = _OPERAND_PAIR_COUNT * gk + _OPERAND_PAIR_COUNT * total_micros + _L0C_DEPTH
    per_tile = (
        fill_stages
        + _MICRO_WORK_STAGES * total_micros
        + _TILE_FINISH_STAGES
        + _RING_GEN_STAGES * per_tile_gens
    )
    total = sum(core_tile_counts.values()) * per_tile
    slot_mult = _OPERAND_PAIR_COUNT if has_ctx else 1
    for tile_count in core_tile_counts.values():
        ring_gens = (tile_count * gk, tile_count * gk, tile_count * total_micros, tile_count * total_micros, tile_count)
        for depth, gens in zip(spec.stages, ring_gens, strict=True):
            total += min(depth, gens) * slot_mult
    return total


class _PanelPhases:
    """Encode pair periods with bounded lookahead, retaining only emitted phases."""

    def __init__(self, periods: tuple[int, ...]):
        self.periods = periods
        self.window = _MIN_MULTI_PAIR_REPEATS * max(periods)
        self.pending: list[tuple[tuple[_PanelDescriptor, ...], tuple[_PanelKey, ...]]] = []
        self.phases: list[_StepPhaseDescriptor] = []
        self.keys: list[tuple[tuple[tuple[_PanelKey, ...], ...], int]] = []
        self.repeat = False
        self.tail: Slot[_PanelDescriptor] = EMPTY_SLOT

    def append(self, panel: _PanelDescriptor) -> None:
        if not self.tail.present:
            self.tail = Slot.of(panel)
            return
        pair = (self.tail.value, panel)
        self.tail = EMPTY_SLOT
        key = tuple(map(_panel_key, pair))
        self.pending.append((pair, key))
        if self.repeat:
            keys, count = self.keys[-1]
            if key == keys[len(self.pending) - 1]:
                if len(self.pending) == len(keys):
                    self.phases[-1] = replace(self.phases[-1], count=count + 1)
                    self.keys[-1] = (keys, count + 1)
                    self.pending.clear()
                return
            self.repeat = False
        if len(self.pending) == self.window:
            self._emit(allow_repeat=True)

    def append_repeated(self, panel: _PanelDescriptor, count: int) -> None:
        """Append ``count`` copies of ``panel`` with exact pair-phase equivalence in O(1)."""
        if count <= 0:
            return
        if self.tail.present:
            self.append(panel)
            count -= 1
        n_pairs, odd = divmod(count, _PAIR_DEPTH)
        if n_pairs > 0:
            pair = (panel, panel)
            pkey = _panel_key(panel)
            key = (pkey, pkey)
            if not self.pending and self.repeat and self.keys[-1][0] == (key,):
                old_keys, old_cnt = self.keys[-1]
                self.phases[-1] = replace(self.phases[-1], count=old_cnt + n_pairs)
                self.keys[-1] = (old_keys, old_cnt + n_pairs)
            elif n_pairs + len(self.pending) >= self.window and all(k == key for _, k in self.pending):
                total_p = n_pairs + len(self.pending)
                self.pending.clear()
                if self.repeat and self.keys[-1][0] == (key,):
                    old_keys, old_cnt = self.keys[-1]
                    self.phases[-1] = replace(self.phases[-1], count=old_cnt + total_p)
                    self.keys[-1] = (old_keys, old_cnt + total_p)
                else:
                    self.phases.append(_StepPhaseDescriptor(pair, total_p))
                    self.keys.append(((key,), total_p))
                    self.repeat = True
            elif n_pairs >= self.window:
                while self.pending and not all(k == key for _, k in self.pending):
                    self._emit(allow_repeat=False)
                total_p = n_pairs + len(self.pending)
                self.pending.clear()
                self.phases.append(_StepPhaseDescriptor(pair, total_p))
                self.keys.append(((key,), total_p))
                self.repeat = True
            else:
                for _ in range(n_pairs):
                    self.append(panel)
                    self.append(panel)
        if odd:
            self.append(panel)

    def _emit(self, *, allow_repeat: bool=False) -> None:
        sigs = [key for _, key in self.pending]
        best_period, best_count, covered = 1, 1, 1
        for period in self.periods:
            if period > len(sigs):
                break
            key, count = sigs[:period], 1
            for start in range(period, len(sigs) - period + 1, period):
                if sigs[start:start + period] != key:
                    break
                count += 1
            if count >= (1 if period == 1 else _MIN_MULTI_PAIR_REPEATS) and period * count > covered:
                best_period, best_count, covered = period, count, period * count
        panels = tuple(panel for pair, _ in self.pending[:best_period] for panel in pair)
        self.phases.append(_StepPhaseDescriptor(panels, best_count))
        self.keys.append((tuple(sigs[:best_period]), best_count))
        # The candidate periods divide one another and the lookahead window.
        # A period covering the window is the first to reach a future mismatch.
        self.repeat = allow_repeat and covered == self.window
        del self.pending[:covered]

    def finish(self) -> tuple[tuple[_StepPhaseDescriptor, ...], _PanelPhaseKeys]:
        while self.pending:
            self._emit()
        if self.tail.present:
            self.phases.append(_StepPhaseDescriptor((self.tail.value,), 1))
            self.keys.append((((_panel_key(self.tail.value),),), 1))
        return tuple(self.phases), tuple(self.keys)


def _whole_tensor_obligations(spec: CatlassKernelSpec, p: CatlassProblem, die: int, sector: int) -> tuple[list[TensorRangeObligation], list[TensorRangeObligation]]:
    """Exact full-tensor logical obligations when entry L2 state is empty."""
    reads: list[TensorRangeObligation] = []
    a_stride, b_stride = packed_bytes(p.k, spec.dtype_a), packed_bytes(p.n, spec.dtype_b)
    def _pat(tid: str, ver: int, dir_: Literal["read", "write"], pipe: Literal["mte2_aic", "fixpipe"], base: int, rows: int, stride: int, vis: VisibilityContract) -> MemoryAccessPattern:
        return MemoryAccessPattern(
            tid, ver, die, 0, dir_, pipe, rows * stride,
            AddressRunPlan((AddressRun(base, rows, stride, stride, "RowMajor"),), sector_bytes=Slot.of(sector)),
            EMPTY_SLOT, EMPTY_SLOT, vis,
        )
    for pat in (
        _pat(p.a_id, 0, "read", "mte2_aic", 0, p.m, a_stride, _VIS_READ),
        _pat(p.b_id, p.b_version, "read", "mte2_aic", p.b_base_byte, p.k, b_stride, _VIS_READ),
    ):
        if (ob := _logical_obligation(pat)).found:
            reads.append(ob.value)
    if spec.mx_scale_group:

        sa_w = ceil_div(p.k, MX_SCALE_GROUP)
        for tid, rows, k_contig in (
            (p.a_id + ":scale", p.m, spec.layout_a == "RowMajor"),
            (p.b_id + ":scale", p.n, spec.layout_b == "ColumnMajor"),
        ):
            s_runs = _mx_scale_runs(0, rows, rows, 0, sa_w, sa_w, k_contiguous=k_contig)
            s_pat = MemoryAccessPattern(
                tid, 0, die, 0, "read", "mte2_aic", rows * sa_w,
                AddressRunPlan(s_runs, sector_bytes=Slot.of(sector)), EMPTY_SLOT, EMPTY_SLOT, _VIS_READ,
            )
            if (ob := _logical_obligation(s_pat)).found:
                reads.append(ob.value)
    c_stride, c_rows = (
        (packed_bytes(p.n, spec.dtype_c), p.m) if spec.layout_c == "RowMajor"
        else (packed_bytes(p.m, spec.dtype_c), p.n)
    )
    output = _logical_obligation(_pat(p.c_id, 1, "write", "fixpipe", 0, c_rows, c_stride, _VIS_WRITE))
    return reads, list(output.matches)


def _resolve_lifetime_pattern(lifetimes: _ReuseLifetimes, pat: MemoryAccessPattern) -> MemoryAccessPattern:
    if not pat.reuse_key.present:
        return pat
    key = pat.reuse_key.value
    entry = lifetimes.keys.get(key)
    if entry is None:
        resolved = lifetimes.state.resolve_reuse_key(key)
        entry = (resolved, lifetimes.state.retain_template_key(resolved))
        lifetimes.keys[key] = entry
    return pat if entry[0] == key else replace(pat, reuse_key=Slot.of(entry[0]))


def _admit_periodic_access(
    pat: MemoryAccessPattern, plan: Lowering, entry_state: AdmissionMemoryView,
    lifetimes: _ReuseLifetimes, resource_work: defaultdict[str, float],
    context_slot: Slot[_RecipeContextLike], die: int, *, track_obligations: bool = True,
) -> _AccessRecord:
    context = context_slot.value if context_slot.present else None
    die_mem_access = plan.state.memory_access_for(die)
    resolved_runs = _access_plan(pat.runs, die_mem_access)
    if resolved_runs is not pat.runs:
        pat = replace(pat, runs=resolved_runs)
    if track_obligations and not pat.visibility.private_workspace and (entry := _logical_obligation(pat)).found:
        if pat.direction == "read":
            ent_pat = (replace(pat, reuse_key=Slot.of(entry_state.resolve_reuse_key(pat.reuse_key.value)))
                       if pat.reuse_key.present else pat)
            res_entry = entry_state.resident_coverage_for(ent_pat, Slot.of(pat.runs.aligned_copy_bytes()))
            plan.reads.extend(_split_entry_residency(entry.value, res_entry))
            if len(plan.reads) > _COMPACT_OBLIGATION_THRESHOLD:
                plan.reads = list(_union_obligations(plan.reads))
        else:
            plan.writes.append(entry.value)
            if len(plan.writes) > _COMPACT_OBLIGATION_THRESHOLD:
                plan.writes = list(_union_obligations(plan.writes))
    declared_key = pat.reuse_key
    pat = _resolve_lifetime_pattern(lifetimes, pat)
    lg, pat, res_prior = admit_memory_ledger(
        pat, Slot.of(plan.state), bus_memory_access=die_mem_access,
        burst_rules=plan.burst_rules, commit=True,
    )
    plan._account(lg, pat.runs, res_prior if (lg.l2_hit_bytes and lg.dram_sector_bytes) else SectorCoverage())
    if declared_key.present:
        lifetimes.complete(declared_key.value)
    evictions = plan.state.drain_writebacks(die)
    wb_bytes = sum(item.bytes for item in evictions) if evictions else 0
    if wb_bytes:
        plan.sectors += wb_bytes
        plan.service += wb_bytes
        resource_work["hbm"] += wb_bytes
    if lg.aligned_transfer_bytes:
        resource_work[pat.pipe] += lg.aligned_transfer_bytes
    if lg.l2_hit_bytes and (context is None or "l2" in context.rates):
        resource_work["l2"] += lg.l2_hit_bytes
    if lg.dram_bus_transaction_bytes > 0.0:
        resource_work["hbm"] += lg.dram_bus_transaction_bytes
    return _AccessRecord(pat, lg, wb_bytes)


def _count_wave_compute(tiles: Sequence[_TileCoordinates], spec: CatlassKernelSpec, p: CatlassProblem, datapath: DatapathCapabilitySpec, low: _MatrixLowerer, plan: Lowering, resource_work: defaultdict[str, float], cube_dt: str) -> int:
    from .catlass_catalog import _compute_b, _issued_ops

    full, tail = divmod(p.k, low.tk)
    panel_groups: list[tuple[int, int, int]] = []
    if spec.mx_scale_group:
        period = MX_SCALE_GROUP // gcd(low.tk, MX_SCALE_GROUP)
        cycles, rem_panels = divmod(full, period)
        for idx in range(min(full, period)):
            count = cycles + (1 if idx < rem_panels else 0)
            panel_groups.append((low.tk, (idx * low.tk) % MX_SCALE_GROUP, count))
        if tail > 0:
            panel_groups.append((tail, (full * low.tk) % MX_SCALE_GROUP, 1))
    else:
        if full > 0:
            panel_groups.append((low.tk, 0, full))
        if tail > 0:
            panel_groups.append((tail, 0, 1))
    for (m, n), owners in Counter((tile.m, tile.n) for tile in tiles).items():
        for k, k_mod, repetitions in panel_groups:
            repeats = owners * repetitions
            if not repeats:
                continue
            for start in range(0, k, low.micro_k):
                micro = min(k - start, low.micro_k)
                sc_groups = _mx_scale_group_span(k_mod + start, micro)[1] if spec.mx_scale_group else 0
                a = packed_bytes(m * micro, spec.dtype_a) + m * sc_groups
                b = packed_bytes(n * micro, _compute_b(spec)) + n * sc_groups
                resource_work["mte1"] += (a + b) * repeats
                plan.cube[cube_dt] += _issued_ops(m, n, micro, spec, datapath) * repeats
    return sum(ceil_div(k, low.micro_k) * repetitions for k, _, repetitions in panel_groups)


def _panel_patterns(spec: CatlassKernelSpec, p: CatlassProblem, tile: _TileCoordinates, ks: int, kl: int, die: int, sector: int, memo: Slot[_PatternMemo] = EMPTY_SLOT) -> tuple[MemoryAccessPattern, Slot[MemoryAccessPattern], MemoryAccessPattern, Slot[MemoryAccessPattern]]:
    bypass_b = spec.l2_cache_hint_b == "disable"
    tk = spec.l1_tile_shape[-1]
    load_scales = bool(spec.mx_scale_group and (ks // tk) % spec.l1_scale_factor_k == 0)
    scale_kl = min(tk * spec.l1_scale_factor_k, p.k - ks) if load_scales else 0
    gm_a = _make_rect_pattern(
        spec, p, die, sector, p.a_id, spec.dtype_a, tile.row, ks, tile.m, kl, p.k, tile.owner, memo_slot=memo,
    )
    sc_a = (Slot.of(_make_scale_pattern(
        spec, p, die, sector, p.a_id, tile.row, ks, tile.m, scale_kl, p.k, tile.owner, is_a=True, memo_slot=memo,
    )) if load_scales else EMPTY_SLOT)
    gm_b = _make_rect_pattern(
        spec, p, die, sector, p.b_id, spec.dtype_b, ks, tile.col, kl, tile.n, p.n, tile.owner,
        bypass=bypass_b, memo_slot=memo,
    )
    sc_b = (Slot.of(_make_scale_pattern(
        spec, p, die, sector, p.b_id, ks, tile.col, scale_kl, tile.n, p.n, tile.owner, is_a=False,
        bypass=bypass_b, memo_slot=memo,
    )) if load_scales else EMPTY_SLOT)
    return gm_a, sc_a, gm_b, sc_b


_AdmitAccess = Callable[[MemoryAccessPattern], _AccessRecord]
class _InitCheck(Protocol):
    def __call__(self, a_recs: list[_AccessRecord], b_recs: list[_AccessRecord], /) -> None: ...


_FastAdmit = Callable[[bool, "_TileCoordinates", int, int], _AccessRecord]


def _admit_optional(admit: _AdmitAccess, pat: Slot[MemoryAccessPattern]) -> Slot[_AccessRecord]:
    return Slot.of(admit(pat.value)) if pat.present else EMPTY_SLOT


def _check_init_order_safe(
    init_safe: list[bool], first_tile_seen: list[bool],
    state: AdmissionMemoryView, die: int, key_a: ReuseKey, key_b_slot: Slot[ReuseKey],
    a_recs: list[_AccessRecord], b_recs: list[_AccessRecord],
) -> None:
    """Conservatively verify that ``(A0, B0, A1, B1)`` and ``(A0, A1, B0, B1)`` are L2-equivalent."""
    if not init_safe[0] or not key_b_slot.present:
        return
    key_b = key_b_slot.value
    if any(r.writeback_bytes for r in a_recs) or any(r.writeback_bytes for r in b_recs):
        init_safe[0] = False
        return
    entry_a = state._resident.get(key_a)
    if entry_a is None or entry_a.evicted:
        init_safe[0] = False
        return
    eff = state.effective_l2_bytes(die)
    smooth = bool(state._knee_curves_by_die.get(die))
    if not first_tile_seen[0]:
        first_tile_seen[0] = True
        entry_b = state._resident.get(key_b)
        if (
            entry_b is None or entry_b.evicted
            or state._hit_fraction(entry_a.working_set_bytes, eff, die=die) != 1.0
        ):
            init_safe[0] = False
        return
    if not smooth:
        entry_b = state._resident.get(key_b)
        if entry_a.working_set_bytes > eff or (entry_b is not None and not entry_b.evicted and entry_b.working_set_bytes > eff):
            init_safe[0] = False
        return
    if any(r.ledger.dram_miss_copy_bytes > 0 for r in a_recs):
        init_safe[0] = False


def _coalesce_col_spans(spans: list[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    if not spans:
        return ()
    spans.sort()
    out: list[tuple[int, int]] = [spans[0]]
    for lo, hi in spans[1:]:
        if lo <= out[-1][1]:
            if hi > out[-1][1]:
                out[-1] = (out[-1][0], hi)
        else:
            out.append((lo, hi))
    return tuple(out)


def _aligned_col_bytes(spans: tuple[tuple[int, int], ...], line_bytes: int) -> int:
    """Exact byte span of sorted disjoint intervals rounded outward to ``line_bytes``."""
    total = 0
    cur_lo = cur_hi = -1
    step = line_bytes - 1
    for lo, hi in spans:
        al = (lo // line_bytes) * line_bytes
        ah = ((hi + step) // line_bytes) * line_bytes
        if al <= cur_hi:
            if ah > cur_hi:
                cur_hi = ah
        else:
            if cur_hi > cur_lo:
                total += cur_hi - cur_lo
            cur_lo, cur_hi = al, ah
    return total + (cur_hi - cur_lo if cur_hi > cur_lo else 0)


def _accum_read_ledger(
    plan: Lowering, service_int: list[int], resource_work: defaultdict[str, float],
    track_l2: bool, lg: ByteLedger, count: int,
) -> None:
    """Accumulate ``count`` identical read ``ByteLedger`` records into ``plan`` and ``resource_work``."""
    plan.logical += lg.logical_tensor_bytes * count
    plan.copied += lg.aligned_transfer_bytes * count
    plan.hits += lg.l2_hit_bytes * count
    plan.misses += lg.dram_miss_copy_bytes * count
    plan.sectors += lg.dram_sector_bytes * count
    if lg.dram_sector_bytes:
        if lg.dram_bus_transaction_bytes == lg.dram_sector_bytes:
            service_int[0] += lg.dram_sector_bytes * count
        else:
            plan.service += Fraction(lg.dram_bus_transaction_bytes) * count
    if lg.aligned_transfer_bytes:
        resource_work["mte2_aic"] += lg.aligned_transfer_bytes * count
    if lg.l2_hit_bytes and track_l2:
        resource_work["l2"] += lg.l2_hit_bytes * count
    if lg.dram_bus_transaction_bytes > 0.0:
        resource_work["hbm"] += lg.dram_bus_transaction_bytes * count


class _CachedEncodedPhases:
    """Pre-encoded immutable ``(steps, signatures)`` holder matching ``_PanelPhases.finish()``."""

    __slots__ = ("_result",)

    def __init__(self, result: tuple[tuple[_StepPhaseDescriptor, ...], _PanelPhaseKeys]) -> None:
        self._result = result

    def finish(self) -> tuple[tuple[_StepPhaseDescriptor, ...], _PanelPhaseKeys]:
        return self._result


def _bulk_collect_breakpoints(
    entry_a_slot: Slot[_ResidentL2Entry], entry_b_slot: Slot[_ResidentL2Entry], full: int, rb_a: int, tk: int,
    a_row_bands: tuple[tuple[int, int], ...], uniq_b: list[tuple[int, int]],
    a_stride: int, b_stride: int, sec: int,
) -> Slot[list[int]]:
    """Extract sorted positive K-panel breakpoints across resident A and B band entries."""
    entry_a, entry_b = (entry_a_slot.value if entry_a_slot.present else None), entry_b_slot.value if entry_b_slot.present else None
    bp_set = {0, full}
    if entry_a is not None:
        if (entry_a.dirty or not entry_a.resident_bands.present
                or not entry_a.read_admitted or entry_a.read_admitted_coverage.present
                or entry_a.resident_bands.value.stride != a_stride or entry_a.resident_bands.value.sector_bytes != sec
                or entry_a.resident_scale_intervals
                or len(entry_a.resident_bands.value.bands) > _MAX_BULK_BAND_BREAKPOINTS):
            return EMPTY_SLOT
        for _, _, a_cols in entry_a.resident_bands.value.bands:
            for c_lo, c_hi in a_cols:
                if c_lo % rb_a != 0 or c_hi % rb_a != 0:
                    return EMPTY_SLOT
                bp_set.add(max(0, min(full, c_lo // rb_a)))
                bp_set.add(max(0, min(full, c_hi // rb_a)))
    if entry_b is not None:
        if (entry_b.dirty or not entry_b.resident_bands.present
                or not entry_b.read_admitted or entry_b.read_admitted_coverage.present
                or entry_b.resident_bands.value.stride != b_stride or entry_b.resident_bands.value.sector_bytes != sec
                or entry_b.resident_scale_intervals
                or len(entry_b.resident_bands.value.bands) > _MAX_BULK_BAND_BREAKPOINTS):
            return EMPTY_SLOT
        for br_lo, br_hi, _ in entry_b.resident_bands.value.bands:
            if br_lo % tk != 0 or br_hi % tk != 0:
                return EMPTY_SLOT
            bp_set.add(max(0, min(full, br_lo // tk)))
            bp_set.add(max(0, min(full, br_hi // tk)))
    sorted_bps = sorted(bp_set)
    eb_a = entry_a.resident_bands.value if entry_a is not None and entry_a.resident_bands.present else None
    eb_b = entry_b.resident_bands.value if entry_b is not None and entry_b.resident_bands.present else None
    coal_b = _coalesce_col_spans(list(uniq_b)) if eb_b is not None else ()
    single_b = coal_b[0] if len(coal_b) == 1 else None
    for bi in range(len(sorted_bps) - 1):
        k0, k1 = sorted_bps[bi], sorted_bps[bi + 1]
        if k1 <= k0:
            continue
        if eb_a is not None:
            col_span = (k1 - k0) * rb_a
            for r0, m_rows in a_row_bands:
                ov = eb_a.overlap_rect(r0, r0 + m_rows, k0 * rb_a, k1 * rb_a)
                if ov != 0 and ov != m_rows * col_span:
                    return EMPTY_SLOT
        if eb_b is not None:
            rows_chunk = (k1 - k0) * tk
            if single_b is not None:
                ov_all = eb_b.overlap_rect(k0 * tk, k1 * tk, single_b[0], single_b[1])
                if ov_all == 0 or ov_all == rows_chunk * (single_b[1] - single_b[0]):
                    continue
            for c_lo, c_hi in uniq_b:
                ov = eb_b.overlap_rect(k0 * tk, k1 * tk, c_lo, c_hi)
                if ov != 0 and ov != rows_chunk * (c_hi - c_lo):
                    return EMPTY_SLOT
    return Slot.of([bp for bp in sorted_bps if bp > 0])


_PanelLedgerGroup = tuple[
    _AccessRecord, _AccessRecord, _AccessRecord, _AccessRecord, tuple[_PanelDescriptor, ...],
]
_BulkEncodingKey = tuple[tuple[int, int, int], tuple[int, ...], tuple[tuple[int, int | _PanelDescriptor], ...]]
_BulkPreflight = tuple[
    int, int, int, int, bool, int, int,
    tuple[tuple[int, int], ...], list[tuple[int, int]], list[tuple[int, int]], list[int],
]


@dataclass(slots=True)
class _BulkWaveContext:
    state: AdmissionMemoryView
    die: int
    plan: Lowering
    resource_work: defaultdict[str, float]
    lifetimes: _ReuseLifetimes
    service_int: list[int]
    track_l2: bool
    rkey_a: ReuseKey
    rkey_b: Slot[ReuseKey]
    decl_a: ReuseKey
    decl_b: Slot[ReuseKey]
    tpl_a: MemoryAccessPattern
    tpl_b: MemoryAccessPattern
    a_stride: int
    b_stride: int
    a_elem: int
    b_elem: int
    b_base: int
    b_ver: int
    sec: int
    line: Slot[int]
    burst: int
    desc_cache: dict[tuple[int, int, int], _PanelLedgerGroup] = field(default_factory=dict)
    enc_cache: dict[_BulkEncodingKey, _CachedEncodedPhases] = field(default_factory=dict)


def _bulk_strict_preflight(tiles: tuple[_TileCoordinates, ...], p: CatlassProblem, low: _MatrixLowerer, bulk_ctx: _BulkWaveContext) -> Slot[_BulkPreflight]:
    """Validate aligned strict/smooth-plateau bulk-wave preconditions and extract breakpoints."""
    state, die = bulk_ctx.state, bulk_ctx.die
    if state._pending_writebacks.get(die):
        return EMPTY_SLOT
    full, tail = divmod(p.k, low.tk)
    if full < _PAIR_DEPTH:
        return EMPTY_SLOT
    sec, line = bulk_ctx.sec, bulk_ctx.line.value if bulk_ctx.line.present else None
    a_stride, b_stride = bulk_ctx.a_stride, bulk_ctx.b_stride
    a_elem, b_elem = bulk_ctx.a_elem, bulk_ctx.b_elem
    if a_stride % sec != 0 or b_stride % sec != 0:
        return EMPTY_SLOT
    if line is not None and (a_stride % line != 0 or b_stride % line != 0):
        return EMPTY_SLOT
    rb_a = low.tk * a_elem
    full_k_bytes = full * rb_a
    if full_k_bytes % sec != 0 or rb_a % sec != 0:
        return EMPTY_SLOT
    rkey_a, rkey_b = bulk_ctx.rkey_a, bulk_ctx.rkey_b.value if bulk_ctx.rkey_b.present else None
    avail = state.available_l2_bytes(die)
    curve = state._knee_curves_by_die.get(die)
    smooth = bool(curve)
    if curve:
        x0, y0 = curve[0]
        if y0 != 1.0 or x0 <= 0.0:
            return EMPTY_SLOT
        eff = state.effective_l2_bytes(die)
        if eff <= 0:
            return EMPTY_SLOT
        flat_cap = int(floor(x0 * eff))
        while flat_cap > 0 and state._hit_fraction(flat_cap, eff, die=die) != 1.0:
            flat_cap -= 1
        if flat_cap <= 0:
            return EMPTY_SLOT
    else:
        active = state._active_keys[die]
        both_active = rkey_a in active and (rkey_b is None or rkey_b in active)
        if both_active:
            eff = state.effective_l2_bytes(die)
        else:
            if state._resident:
                return EMPTY_SLOT
            need_keys = {k for k in (rkey_a, rkey_b) if k is not None}
            n_act = max(1, len(active | need_keys))
            granule = state._granule_by_die[die]
            eff = granule * (avail // (granule * n_act))
        if eff <= 0:
            return EMPTY_SLOT
        flat_cap = eff
    if rkey_b is not None and rkey_a.reuse_stream == rkey_b.reuse_stream:
        return EMPTY_SLOT
    entry_a = state._resident.get(rkey_a)
    if entry_a is not None and entry_a.evicted:
        entry_a = None
    entry_b = None if rkey_b is None else state._resident.get(rkey_b)
    if entry_b is not None and entry_b.evicted:
        entry_b = None
    cap_lim = min(flat_cap, avail) if smooth else eff
    if entry_a is not None and entry_a.working_set_bytes > cap_lim:
        return EMPTY_SLOT
    if not smooth and entry_a is None and state._resident:
        return EMPTY_SLOT
    if smooth and entry_b is not None and entry_b.working_set_bytes > cap_lim:
        return EMPTY_SLOT
    other_ws = 0
    for k, ent in state._resident.items():
        if ent.evicted or k.die != die or k in (rkey_a, rkey_b):
            continue
        if not smooth and (k.reuse_stream == rkey_a.reuse_stream
                           or (rkey_b is not None and k.reuse_stream == rkey_b.reuse_stream)):
            return EMPTY_SLOT
        if smooth and (ent.dirty or ent.cache_policy != "normal" or ent.working_set_bytes > avail):
            return EMPTY_SLOT
        other_ws += ent.working_set_bytes
    a_row_bands = tuple(dict.fromkeys(((tile.row, tile.m) for tile in tiles), False))
    if not smooth:
        eb_a = entry_a.resident_bands.value if entry_a is not None and entry_a.resident_bands.present else None
        a_full_line_w = _aligned_col_bytes(((0, full_k_bytes),), line) if line else full_k_bytes
        cold_a_extra_ws = 0
        for r0, m_rows in a_row_bands:
            ov = 0 if eb_a is None else eb_a.overlap_rect(r0, r0 + m_rows, 0, full_k_bytes)
            if ov == 0:
                cold_a_extra_ws += m_rows * a_full_line_w
            elif ov != m_rows * full_k_bytes:
                return EMPTY_SLOT
        final_a_ws = (entry_a.working_set_bytes if entry_a is not None else 0) + cold_a_extra_ws
        if final_a_ws > eff or other_ws + final_a_ws + eff > avail:
            return EMPTY_SLOT
    b_base = bulk_ctx.b_base
    b_spans: list[tuple[int, int]] = []
    for tile in tiles:
        off = (b_base + tile.col * b_elem) % b_stride
        rb_b = tile.n * b_elem
        c_lo = (off // sec) * sec
        c_hi = ((off + rb_b + sec - 1) // sec) * sec
        if c_hi > b_stride or c_hi <= c_lo:
            return EMPTY_SLOT
        b_spans.append((c_lo, c_hi))
    uniq_b = sorted(set(b_spans))
    for idx in range(1, len(uniq_b)):
        if uniq_b[idx][0] < uniq_b[idx - 1][1]:
            return EMPTY_SLOT
    bps = _bulk_collect_breakpoints(
        Slot.of(entry_a) if entry_a is not None else EMPTY_SLOT,
        Slot.of(entry_b) if entry_b is not None else EMPTY_SLOT, full, rb_a, low.tk, a_row_bands, uniq_b, a_stride, b_stride, sec,
    )
    if not bps.present:
        return EMPTY_SLOT
    return Slot.of((full, tail, eff, avail, smooth, flat_cap, rb_a, a_row_bands, b_spans, uniq_b, bps.value))


def _bulk_ensure_band_entry(
    state: AdmissionMemoryView, rkey: ReuseKey, version: int, r_lo: int, r_hi: int, cols: tuple[tuple[int, int], ...],
    stride: int, sec: int, line_bytes: Slot[int], row_sec: int, row_line: int,
    *, replace_existing: bool = False,
) -> None:
    """Delegate clean strided-band L2 entry create/replace/merge to ``AdmissionMemoryView``."""
    state.bulk_update_strided_band_entry(
        rkey, version, r_lo, r_hi, cols,
        stride=stride, sec=sec, allocation_line=line_bytes, row_sec=row_sec, row_line=row_line,
        replace_existing=replace_existing,
    )


def _line_indices(c_lo: int, c_hi: int, line: int) -> range:
    return range(c_lo // line, (c_hi + line - 1) // line)


def _try_bulk_smooth_panel(
    state: AdmissionMemoryView, die: int, rkey_a: ReuseKey, rkey_b: ReuseKey, b_ver: int,
    r0: int, m_rows: int, k_pos: int, tk: int, rb_a: int,
    b_spans: list[tuple[int, int]], a_stride: int, b_stride: int,
    sec: int, line_bytes: Slot[int], avail: int, smooth_cap: int,
    single_all_b: Slot[tuple[int, int]] = EMPTY_SLOT,
) -> Slot[list[tuple[bool, bool]]]:
    """[Cohesive-Pipeline] Exact O(C) pure-integer single-panel simulator for smooth-knee plateau eviction panels."""
    line = line_bytes.value if line_bytes.present else None
    a_c0, a_c1 = k_pos * rb_a, (k_pos + 1) * rb_a
    b_r0, b_r1 = k_pos * tk, (k_pos + 1) * tk
    a_panel_line_w = _aligned_col_bytes(((a_c0, a_c1),), line) if line else rb_a
    a_fresh_ws = m_rows * a_panel_line_w
    if a_fresh_ws > smooth_cap:
        return EMPTY_SLOT
    cur_a = state._resident.get(rkey_a)
    if cur_a is not None and cur_a.evicted:
        cur_a = None
    cur_b = state._resident.get(rkey_b)
    if cur_b is not None and cur_b.evicted:
        cur_b = None
    lru_keys: list[ReuseKey | Literal["A", "B"]] = []
    ws_map: dict[ReuseKey | Literal["A", "B"], int] = {}
    other_entries: dict[ReuseKey, _ResidentL2Entry] = {}
    for k, ent in state._resident.items():
        if ent.evicted or k.die != die:
            continue
        if ent.dirty or ent.cache_policy != "normal" or ent.working_set_bytes > avail:
            return EMPTY_SLOT
        if k == rkey_a:
            if ent.working_set_bytes > smooth_cap or not ent.resident_bands.present or ent.resident_scale_intervals:
                return EMPTY_SLOT
            lru_keys.append("A")
            ws_map["A"] = ent.working_set_bytes
        elif k == rkey_b:
            if ent.working_set_bytes > smooth_cap or not ent.resident_bands.present or ent.resident_scale_intervals:
                return EMPTY_SLOT
            lru_keys.append("B")
            ws_map["B"] = ent.working_set_bytes
        else:
            lru_keys.append(k)
            ws_map[k] = ent.working_set_bytes
            other_entries[k] = ent
    a_present = cur_a is not None
    a_has_panel = False
    a_merge_ws = a_fresh_ws
    if cur_a is not None:
        eb_a = cur_a.resident_bands.value
        if not cur_a.read_admitted or cur_a.read_admitted_coverage.present:
            return EMPTY_SLOT
        ov_a = eb_a.overlap_rect(r0, r0 + m_rows, a_c0, a_c1)
        if ov_a == m_rows * rb_a:
            a_has_panel = True
        elif ov_a == 0:
            a_merge_ws = (
                eb_a.plan_merge_slice(r0, r0 + m_rows, a_c0, a_c1, line)[-1]
                if line is not None else cur_a.working_set_bytes + m_rows * rb_a
            )
            a_merge_ws = max(cur_a.working_set_bytes, a_fresh_ws, a_merge_ws)
        else:
            return EMPTY_SLOT
    b_present = cur_b is not None
    b_exist_lines: set[int] = set()
    b_covered_spans: set[tuple[int, int]] = set()
    if cur_b is not None:
        eb_b = cur_b.resident_bands.value
        if not cur_b.read_admitted or cur_b.read_admitted_coverage.present:
            return EMPTY_SLOT
        overlapping = [b for b in eb_b.bands if b[1] > b_r0 and b[0] < b_r1]
        if len(overlapping) > 1:
            return EMPTY_SLOT
        if len(overlapping) == 1:
            br_lo, br_hi, b_cols = overlapping[0]
            if br_lo > b_r0 or br_hi < b_r1:
                return EMPTY_SLOT
            if line is not None:
                for ec_lo, ec_hi in b_cols:
                    b_exist_lines.update(_line_indices(ec_lo, ec_hi, line))
        all_b_cold = (
            single_all_b.present
            and eb_b.overlap_rect(b_r0, b_r1, single_all_b.value[0], single_all_b.value[1]) == 0
        )
        if not all_b_cold:
            for span_b in set(b_spans):
                ov_b = eb_b.overlap_rect(b_r0, b_r1, span_b[0], span_b[1])
                if ov_b == tk * (span_b[1] - span_b[0]):
                    b_covered_spans.add(span_b)
                elif ov_b != 0:
                    return EMPTY_SLOT
    a_evicted_orig = False
    a_merged_orig = False
    b_evicted_orig = False
    b_cur_lines = set(b_exist_lines)
    b_added_spans: list[tuple[int, int]] = []
    evicted_others: list[ReuseKey] = []
    total_ws = sum(ws_map.values())
    tk_line = tk * line if line is not None else 0
    outcomes: list[tuple[bool, bool]] = []

    def _touch(tag: ReuseKey | Literal["A", "B"], ws: int) -> None:
        nonlocal total_ws
        prev_ws = ws_map.get(tag)
        if prev_ws is not None:
            total_ws -= prev_ws
            if lru_keys[-1] != tag:
                lru_keys.remove(tag)
                lru_keys.append(tag)
        else:
            lru_keys.append(tag)
        ws_map[tag] = ws
        total_ws += ws

    def _evict(protect: Literal["A", "B"]) -> None:
        nonlocal total_ws, a_present, a_has_panel, a_evicted_orig, b_present, b_evicted_orig
        i = 0
        while total_ws > avail and i < len(lru_keys):
            tag = lru_keys[i]
            if tag == protect:
                i += 1
                continue
            del lru_keys[i]
            total_ws -= ws_map.pop(tag)
            if tag == "A":
                a_present = False
                a_has_panel = False
                if cur_a is not None:
                    a_evicted_orig = True
            elif tag == "B":
                b_present = False
                if cur_b is not None:
                    b_evicted_orig = True
                b_cur_lines.clear()
                b_covered_spans.clear()
                b_added_spans.clear()
            elif isinstance(tag, ReuseKey):
                evicted_others.append(tag)

    for span_b in b_spans:
        if a_present and a_has_panel:
            a_hit = True
            if lru_keys[-1] != "A":
                lru_keys.remove("A")
                lru_keys.append("A")
        else:
            a_hit = False
            if a_present:
                if a_merge_ws > smooth_cap:
                    return EMPTY_SLOT
                a_merged_orig = True
                a_has_panel = True
                _touch("A", a_merge_ws)
            else:
                a_present = True
                a_has_panel = True
                _touch("A", a_fresh_ws)
            if total_ws > avail:
                _evict("A")
        if b_present and span_b in b_covered_spans:
            b_hit = True
            if lru_keys[-1] != "B":
                lru_keys.remove("B")
                lru_keys.append("B")
        else:
            b_hit = False
            c_lo, c_hi = span_b
            if line is not None:
                l0 = c_lo // line
                l1 = (c_hi - 1) // line
                single_ln = l0 == l1
                tile_ws = tk_line if single_ln else tk_line * (l1 - l0 + 1)
            else:
                l0 = l1 = 0
                single_ln = False
                tile_ws = tk * (c_hi - c_lo)
            if tile_ws > smooth_cap:
                return EMPTY_SLOT
            if b_present:
                b_ws_cur = ws_map["B"]
                if line is not None:
                    if single_ln:
                        delta_ws = tk_line if l0 not in b_cur_lines else 0
                    else:
                        delta_ws = tk_line * sum(1 for ln in range(l0, l1 + 1) if ln not in b_cur_lines)
                else:
                    delta_ws = tile_ws
                new_b_ws = b_ws_cur + delta_ws
                if tile_ws > new_b_ws:
                    new_b_ws = tile_ws
                if new_b_ws > smooth_cap:
                    return EMPTY_SLOT
                if line is not None:
                    if single_ln:
                        b_cur_lines.add(l0)
                    else:
                        b_cur_lines.update(range(l0, l1 + 1))
                b_covered_spans.add(span_b)
                b_added_spans.append(span_b)
                _touch("B", new_b_ws)
            else:
                b_present = True
                if line is not None:
                    b_cur_lines = {l0} if single_ln else set(range(l0, l1 + 1))
                else:
                    b_cur_lines = set()
                b_covered_spans = {span_b}
                b_added_spans = [span_b]
                _touch("B", tile_ws)
            if total_ws > avail:
                _evict("B")
        outcomes.append((a_hit, b_hit))

    for ok in evicted_others:
        state._settle_eviction(other_entries[ok])
    if not a_present:
        if cur_a is not None:
            state._settle_eviction(cur_a)
    elif a_evicted_orig or cur_a is None:
        _bulk_ensure_band_entry(
            state, rkey_a, 0, r0, r0 + m_rows, ((a_c0, a_c1),),
            a_stride, sec, line_bytes, rb_a, a_panel_line_w, replace_existing=True,
        )
    elif a_merged_orig:
        _bulk_ensure_band_entry(
            state, rkey_a, 0, r0, r0 + m_rows, ((a_c0, a_c1),),
            a_stride, sec, line_bytes, rb_a, a_panel_line_w, replace_existing=False,
        )
    if not b_present:
        if cur_b is not None:
            state._settle_eviction(cur_b)
    elif b_evicted_orig or cur_b is None:
        coal_b = _coalesce_col_spans(sorted(b_added_spans))
        row_sec_b = sum(hi - lo for lo, hi in coal_b)
        row_line_b = _aligned_col_bytes(coal_b, line) if line else row_sec_b
        _bulk_ensure_band_entry(
            state, rkey_b, b_ver, b_r0, b_r1, coal_b,
            b_stride, sec, line_bytes, row_sec_b, row_line_b, replace_existing=True,
        )
    elif b_added_spans:
        coal_b = _coalesce_col_spans(sorted(b_added_spans))
        row_sec_b = sum(hi - lo for lo, hi in coal_b)
        row_line_b = _aligned_col_bytes(coal_b, line) if line else row_sec_b
        _bulk_ensure_band_entry(
            state, rkey_b, b_ver, b_r0, b_r1, coal_b,
            b_stride, sec, line_bytes, row_sec_b, row_line_b, replace_existing=False,
        )
    for tag in lru_keys:
        rk = rkey_a if tag == "A" else (rkey_b if tag == "B" else tag)
        final_entry = state._resident.get(rk)
        if final_entry is not None and not final_entry.evicted:
            state._touch_resident(final_entry)
    return Slot.of(outcomes)


def _try_lower_wave_bulk_strict(
    tiles: tuple[_TileCoordinates, ...], p: CatlassProblem, low: _MatrixLowerer, bulk_ctx: _BulkWaveContext, has_ctx: bool,
    periods: tuple[int, ...], fast_admit_rect: _FastAdmit, init_check_slot: Slot[_InitCheck],
) -> Slot[list[_PanelPhases | _CachedEncodedPhases]]:
    """[Cohesive-Pipeline] Exact O(C * breakpoints) bulk wave admission for aligned strict/smooth waves."""
    init_check = init_check_slot.value if init_check_slot.present else None
    pre = _bulk_strict_preflight(tiles, p, low, bulk_ctx)
    if not pre.present:
        return EMPTY_SLOT
    full, tail, eff, avail, smooth, flat_cap, rb_a, a_row_bands, b_spans, uniq_b, breakpoints = pre.value
    bps = Slot.of(breakpoints)
    state, die = bulk_ctx.state, bulk_ctx.die
    plan, resource_work = bulk_ctx.plan, bulk_ctx.resource_work
    lifetimes, service_int, track_l2 = bulk_ctx.lifetimes, bulk_ctx.service_int, bulk_ctx.track_l2
    rkey_a, rkey_b = bulk_ctx.rkey_a, bulk_ctx.rkey_b.value if bulk_ctx.rkey_b.present else None
    decl_a, decl_b = bulk_ctx.decl_a, bulk_ctx.decl_b.value if bulk_ctx.decl_b.present else None
    tpl_a, tpl_b = bulk_ctx.tpl_a, bulk_ctx.tpl_b
    a_stride, b_stride = bulk_ctx.a_stride, bulk_ctx.b_stride
    b_elem = bulk_ctx.b_elem
    sec, line, burst = bulk_ctx.sec, bulk_ctx.line.value if bulk_ctx.line.present else None, bulk_ctx.burst
    b_ver = bulk_ctx.b_ver

    state._activate_key(rkey_a)
    if rkey_b is not None:
        state._activate_key(rkey_b)

    from mindie_agent.sim.prediction.runtime.l2_residency import _rect_dram_service_bytes

    desc_cache = bulk_ctx.desc_cache
    enc_cache = bulk_ctx.enc_cache
    tile_entries: list[_PanelLedgerGroup] = []
    tile_shapes: list[tuple[int, int, int]] = []
    for t_idx, tile in enumerate(tiles):
        c_lo_b, c_hi_b = b_spans[t_idx]
        skey = (tile.m, tile.n, c_hi_b - c_lo_b)
        tile_shapes.append(skey)
        entry = desc_cache.get(skey)
        if entry is None:
            log_a = tile.m * rb_a
            al_a = _DEFAULT_ALIGN_BYTES * (
                ceil_div(log_a, _DEFAULT_ALIGN_BYTES) if a_stride == rb_a
                else tile.m * ceil_div(rb_a, _DEFAULT_ALIGN_BYTES)
            )
            sec_a = tile.m * rb_a
            svc_a = _rect_dram_service_bytes(sec_a, tile.m, rb_a, a_stride, burst, plan.burst_rules)
            rec_a_hit = _AccessRecord(tpl_a, state._cached_rect_ledger(log_a, al_a, 0.0, al_a, 0, 0), 0)
            rec_a_miss = _AccessRecord(tpl_a, state._cached_rect_ledger(log_a, al_a, svc_a, 0, al_a, sec_a), 0)
            rb_b = tile.n * b_elem
            log_b = low.tk * rb_b
            al_b = _DEFAULT_ALIGN_BYTES * (
                ceil_div(log_b, _DEFAULT_ALIGN_BYTES) if b_stride == rb_b
                else low.tk * ceil_div(rb_b, _DEFAULT_ALIGN_BYTES)
            )
            sec_b = low.tk * (c_hi_b - c_lo_b)
            svc_b = _rect_dram_service_bytes(sec_b, low.tk, rb_b, b_stride, burst, plan.burst_rules)
            rec_b_hit = _AccessRecord(tpl_b, state._cached_rect_ledger(log_b, al_b, 0.0, al_b, 0, 0), 0)
            rec_b_miss = _AccessRecord(tpl_b, state._cached_rect_ledger(log_b, al_b, svc_b, 0, al_b, sec_b), 0)
            d_tbl: tuple[_PanelDescriptor, ...] = (
                _PanelDescriptor(tile.m, tile.n, low.tk, rec_a_miss, EMPTY_SLOT, rec_b_miss, EMPTY_SLOT),
                _PanelDescriptor(tile.m, tile.n, low.tk, rec_a_miss, EMPTY_SLOT, rec_b_hit, EMPTY_SLOT),
                _PanelDescriptor(tile.m, tile.n, low.tk, rec_a_hit, EMPTY_SLOT, rec_b_miss, EMPTY_SLOT),
                _PanelDescriptor(tile.m, tile.n, low.tk, rec_a_hit, EMPTY_SLOT, rec_b_hit, EMPTY_SLOT),
            )
            entry = (rec_a_hit, rec_a_miss, rec_b_hit, rec_b_miss, d_tbl)
            desc_cache[skey] = entry
        tile_entries.append(entry)

    n_tiles = len(tiles)
    tile_runs: list[list[tuple[int, int | _PanelDescriptor]]] = [[] for _ in range(n_tiles)]
    ledger_counts: dict[tuple[int, int, int], list[int]] = {}
    init_a_recs: list[list[_AccessRecord]] = [[] for _ in range(n_tiles)]
    init_b_recs: list[list[_AccessRecord]] = [[] for _ in range(n_tiles)]
    init_checked = False
    full_mc = ceil_div(low.tk, low.micro_k)
    step_width = _PAIR_DEPTH if full_mc == 1 else 1
    cap_lim = min(flat_cap, avail) if smooth else eff
    bulk_panels_accounted = 0
    has_literal_panels = False
    coal_all_b = _coalesce_col_spans(list(uniq_b))
    single_all_b = Slot.of(coal_all_b[0]) if len(coal_all_b) == 1 else EMPTY_SLOT
    all_b_unique = len(uniq_b) == n_tiles
    k_pos = 0

    def _push_code(t_idx: int, code: int, cnt: int) -> None:
        runs = tile_runs[t_idx]
        if runs and runs[-1][0] == code and isinstance(previous := runs[-1][1], int):
            runs[-1] = (code, previous + cnt)
        else:
            runs.append((code, cnt))

    def _add_counts(t_idx: int, a_h: bool, b_h: bool, cnt: int) -> None:
        skey = tile_shapes[t_idx]
        arr = ledger_counts.get(skey)
        if arr is None:
            arr = [0, 0, 0, 0]
            ledger_counts[skey] = arr
        arr[0 if a_h else 1] += cnt
        arr[2 if b_h else 3] += cnt

    def _emit_literal_range(p_start: int, p_stop: int) -> None:
        nonlocal has_literal_panels
        has_literal_panels = True
        if p_start == 0 and has_ctx:
            for t_idx, tile in enumerate(tiles):
                a_list = [fast_admit_rect(False, tile, p_i * low.tk, low.tk) for p_i in range(p_start, p_stop)]
                b_list = [fast_admit_rect(True, tile, p_i * low.tk, low.tk) for p_i in range(p_start, p_stop)]
                for rec_a, rec_b in zip(a_list, b_list, strict=True):
                    tile_runs[t_idx].append((-1, _PanelDescriptor(tile.m, tile.n, low.tk, rec_a, EMPTY_SLOT, rec_b, EMPTY_SLOT)))
                if init_check is not None:
                    init_a_recs[t_idx].extend(a_list[:max(0, _PAIR_DEPTH - len(init_a_recs[t_idx]))])
                    init_b_recs[t_idx].extend(b_list[:max(0, _PAIR_DEPTH - len(init_b_recs[t_idx]))])
            return
        for t_idx, tile in enumerate(tiles):
            for p_i in range(p_start, p_stop):
                rec_a = fast_admit_rect(False, tile, p_i * low.tk, low.tk)
                rec_b = fast_admit_rect(True, tile, p_i * low.tk, low.tk)
                tile_runs[t_idx].append((-1, _PanelDescriptor(tile.m, tile.n, low.tk, rec_a, EMPTY_SLOT, rec_b, EMPTY_SLOT)))
                if init_check is not None and len(init_b_recs[t_idx]) < _PAIR_DEPTH:
                    init_a_recs[t_idx].append(rec_a)
                    init_b_recs[t_idx].append(rec_b)

    while k_pos < full:
        if not bps.present:
            _emit_literal_range(k_pos, full)
            k_pos = full
            break
        k_next = next((bp for bp in bps.value if bp > k_pos), full)
        cur_a = state._resident.get(rkey_a)
        if cur_a is not None and cur_a.evicted:
            cur_a = None
        cur_b = None if rkey_b is None else state._resident.get(rkey_b)
        if cur_b is not None and cur_b.evicted:
            cur_b = None
        eb_a = cur_a.resident_bands.value if cur_a is not None and cur_a.resident_bands.present else None
        eb_b = cur_b.resident_bands.value if cur_b is not None and cur_b.resident_bands.present else None
        rem_chunk = k_next - k_pos
        col_chunk_a = rem_chunk * rb_a
        a_cold_bands: list[tuple[int, int]] = []
        a_warm_bands: set[tuple[int, int]] = set()
        for r0, m_rows in a_row_bands:
            if eb_a is not None and eb_a.overlap_rect(r0, r0 + m_rows, k_pos * rb_a, k_next * rb_a) == m_rows * col_chunk_a:
                a_warm_bands.add((r0, m_rows))
            else:
                a_cold_bands.append((r0, m_rows))
        a_seen_cold: set[tuple[int, int]] = set()
        tile_a_hit: list[bool] = []
        for tile in tiles:
            rk = (tile.row, tile.m)
            if rk in a_warm_bands or rk in a_seen_cold:
                tile_a_hit.append(True)
            else:
                tile_a_hit.append(False)
                a_seen_cold.add(rk)
        rows_chunk = rem_chunk * low.tk
        if rkey_b is None:
            tile_b_hit = [False] * n_tiles
            chunk_cold_b: set[tuple[int, int]] = set()
            coal_new: tuple[tuple[int, int], ...] = ()
        elif eb_b is None and all_b_unique:
            tile_b_hit = [False] * n_tiles
            chunk_cold_b = set(uniq_b)
            coal_new = coal_all_b
        elif single_all_b.present and eb_b is not None and all_b_unique:
            ov_all = eb_b.overlap_rect(k_pos * low.tk, k_next * low.tk, single_all_b.value[0], single_all_b.value[1])
            if ov_all == 0:
                tile_b_hit = [False] * n_tiles
                chunk_cold_b = set(uniq_b)
                coal_new = coal_all_b
            elif ov_all == rows_chunk * (single_all_b.value[1] - single_all_b.value[0]):
                tile_b_hit = [True] * n_tiles
                chunk_cold_b = set()
                coal_new = ()
            else:
                chunk_cold_b = set()
                tile_b_hit = []
                for span_b in b_spans:
                    already_res = eb_b.overlap_rect(k_pos * low.tk, k_next * low.tk, span_b[0], span_b[1]) == rows_chunk * (span_b[1] - span_b[0])
                    if already_res or span_b in chunk_cold_b:
                        tile_b_hit.append(True)
                    else:
                        tile_b_hit.append(False)
                        chunk_cold_b.add(span_b)
                coal_new = _coalesce_col_spans(sorted(chunk_cold_b)) if chunk_cold_b else ()
        else:
            chunk_cold_b = set()
            tile_b_hit = []
            for span_b in b_spans:
                already_res = (
                    eb_b is not None
                    and eb_b.overlap_rect(k_pos * low.tk, k_next * low.tk, span_b[0], span_b[1])
                    == rows_chunk * (span_b[1] - span_b[0])
                )
                if already_res or span_b in chunk_cold_b:
                    tile_b_hit.append(True)
                else:
                    tile_b_hit.append(False)
                    chunk_cold_b.add(span_b)
            coal_new = _coalesce_col_spans(sorted(chunk_cold_b)) if chunk_cold_b else ()
        row_line_new = (
            (_aligned_col_bytes(coal_new, line) if line else sum(hi - lo for lo, hi in coal_new))
            if coal_new else 0
        )
        row_sec_new = sum(hi - lo for lo, hi in coal_new) if coal_new else 0
        cur_a_ws = 0 if cur_a is None else cur_a.working_set_bytes
        cur_b_ws = 0 if cur_b is None else cur_b.working_set_bytes
        other_ws = sum(
            ent.working_set_bytes for k, ent in state._resident.items()
            if not ent.evicted and k.die == die and k != rkey_a and k != rkey_b
        )
        a_cold_rows = sum(m_rows for _, m_rows in a_cold_bands)
        b_panel_ws = low.tk * row_line_new if (rkey_b is not None and coal_new) else 0

        def _a_add_ws(n_p: int, *, a_cold_rows: int=a_cold_rows, k_pos: int=k_pos) -> int:
            if a_cold_rows == 0 or n_p <= 0:
                return 0
            span_w = _aligned_col_bytes(((k_pos * rb_a, (k_pos + n_p) * rb_a),), line) if line else n_p * rb_a
            return a_cold_rows * span_w

        if cur_a_ws > cap_lim or cur_b_ws > cap_lim or other_ws + cur_a_ws + cur_b_ws > avail:
            run_p = 0
        elif a_cold_rows == 0 and b_panel_ws == 0:
            run_p = rem_chunk
        else:
            b_room = (cap_lim - cur_b_ws) // b_panel_ws if b_panel_ws > 0 else rem_chunk
            tot_budget = avail - other_ws - cur_a_ws - cur_b_ws
            if a_cold_rows == 0:
                run_p = min(rem_chunk, b_room, tot_budget // b_panel_ws if b_panel_ws > 0 else rem_chunk)
            else:
                a_min_per_p = a_cold_rows * rb_a
                denom = a_min_per_p + b_panel_ws
                run_p = min(rem_chunk, b_room, tot_budget // denom if denom > 0 else rem_chunk)
                while run_p > 0:
                    da = _a_add_ws(run_p)
                    db = run_p * b_panel_ws
                    if cur_a_ws + da <= cap_lim and cur_b_ws + db <= cap_lim and da + db <= tot_budget:
                        break
                    run_p -= 1
            if k_pos == 0 and run_p < _PAIR_DEPTH:
                run_p = 0
            elif k_pos >= _PAIR_DEPTH and 0 < run_p < rem_chunk:
                run_p = (run_p // step_width) * step_width

        if run_p > 0:
            a_run_sec = run_p * rb_a
            a_run_c0, a_run_c1 = k_pos * rb_a, (k_pos + run_p) * rb_a
            a_run_line = _aligned_col_bytes(((a_run_c0, a_run_c1),), line) if line else a_run_sec
            if a_cold_bands:
                for r0, m_rows in a_cold_bands:
                    _bulk_ensure_band_entry(
                        state, rkey_a, 0, r0, r0 + m_rows, ((a_run_c0, a_run_c1),),
                        a_stride, sec, bulk_ctx.line, a_run_sec, a_run_line,
                    )
            elif cur_a is not None:
                state._touch_resident(cur_a)
            if rkey_b is not None:
                if coal_new:
                    _bulk_ensure_band_entry(
                        state, rkey_b, b_ver, k_pos * low.tk, (k_pos + run_p) * low.tk,
                        coal_new, b_stride, sec, bulk_ctx.line, row_sec_new, row_line_new,
                    )
                elif cur_b is not None:
                    state._touch_resident(cur_b)
            for t_idx in range(n_tiles):
                a_h, b_h = tile_a_hit[t_idx], tile_b_hit[t_idx]
                _add_counts(t_idx, a_h, b_h, run_p)
                _push_code(t_idx, (2 if a_h else 0) + (1 if b_h else 0), run_p)
                if init_check is not None and len(init_b_recs[t_idx]) < _PAIR_DEPTH:
                    need = min(run_p, _PAIR_DEPTH - len(init_b_recs[t_idx]))
                    rec_ah, rec_am, rec_bh, rec_bm, _ = tile_entries[t_idx]
                    init_a_recs[t_idx].extend([rec_ah if a_h else rec_am] * need)
                    init_b_recs[t_idx].extend([rec_bh if b_h else rec_bm] * need)
            bulk_panels_accounted += run_p
            k_pos += run_p
            if init_check is not None and not init_checked and k_pos >= _PAIR_DEPTH:
                init_checked = True
                for t_idx in range(n_tiles):
                    init_check(init_a_recs[t_idx], init_b_recs[t_idx])
            continue

        b_end = min(full, k_pos + (_PAIR_DEPTH if k_pos == 0 else step_width))
        all_disjoint_cold = (
            not smooth and rkey_b is not None and not any(tile_b_hit)
            and len(chunk_cold_b) == n_tiles and b_end - k_pos == 1
            and cur_b is not None and low.tk * row_line_new <= eff
        )
        if all_disjoint_cold:
            a_p_c0, a_p_c1 = k_pos * rb_a, b_end * rb_a
            a_p_line = _aligned_col_bytes(((a_p_c0, a_p_c1),), line) if line else rb_a
            if a_cold_bands:
                for r0, m_rows in a_cold_bands:
                    _bulk_ensure_band_entry(
                        state, rkey_a, 0, r0, r0 + m_rows, ((a_p_c0, a_p_c1),),
                        a_stride, sec, bulk_ctx.line, rb_a, a_p_line,
                    )
            elif cur_a is not None:
                state._touch_resident(cur_a)
            exist_lines: set[int] = set()
            if line is not None and eb_b is not None:
                for br_lo, br_hi, b_cols in eb_b.bands:
                    if br_lo <= k_pos * low.tk and b_end * low.tk <= br_hi:
                        for ec_lo, ec_hi in b_cols:
                            exist_lines.update(_line_indices(ec_lo, ec_hi, line))
                        break
            if cur_b is None or rkey_b is None:
                raise ModelingError("catlass_bulk_residency_entry_required")
            cur_ws = cur_b.working_set_bytes
            cur_lines = set(exist_lines)
            split_idx = 0
            did_reset = False
            for t_idx, span_b in enumerate(b_spans):
                if line is not None:
                    t_lines = _line_indices(span_b[0], span_b[1], line)
                    delta_ws = low.tk * sum(1 for ln in t_lines if ln not in cur_lines) * line
                else:
                    t_lines = range(0)
                    delta_ws = low.tk * (span_b[1] - span_b[0])
                if cur_ws + delta_ws <= eff:
                    cur_ws += delta_ws
                    if line is not None:
                        cur_lines.update(t_lines)
                else:
                    split_idx = t_idx
                    did_reset = True
                    break
            post_cols = _coalesce_col_spans(sorted(b_spans[split_idx:])) if did_reset else coal_new
            post_sec = sum(hi - lo for lo, hi in post_cols)
            post_line = _aligned_col_bytes(post_cols, line) if line else post_sec
            _bulk_ensure_band_entry(
                state, rkey_b, b_ver, k_pos * low.tk, b_end * low.tk,
                post_cols, b_stride, sec, bulk_ctx.line, post_sec, post_line, replace_existing=did_reset,
            )
            for t_idx in range(n_tiles):
                a_h = tile_a_hit[t_idx]
                _add_counts(t_idx, a_h, False, 1)
                _push_code(t_idx, 2 if a_h else 0, 1)
                if init_check is not None and len(init_b_recs[t_idx]) < _PAIR_DEPTH:
                    rec_ah, rec_am, _, rec_bm, _ = tile_entries[t_idx]
                    init_a_recs[t_idx].append(rec_ah if a_h else rec_am)
                    init_b_recs[t_idx].append(rec_bm)
            bulk_panels_accounted += 1
        elif (smooth and b_end - k_pos == 1 and (k_pos >= _PAIR_DEPTH or not has_ctx)
              and rkey_b is not None and len(a_row_bands) == 1):
            r0, m_rows = a_row_bands[0]
            outcomes = _try_bulk_smooth_panel(
                state, die, rkey_a, rkey_b, b_ver, r0, m_rows, k_pos, low.tk, rb_a,
                b_spans, a_stride, b_stride, sec, bulk_ctx.line, avail, cap_lim,
                single_all_b=single_all_b,
            )
            if outcomes.present:
                for t_idx, (a_h, b_h) in enumerate(outcomes.value):
                    _add_counts(t_idx, a_h, b_h, 1)
                    _push_code(t_idx, (2 if a_h else 0) + (1 if b_h else 0), 1)
                    if init_check is not None and len(init_b_recs[t_idx]) < _PAIR_DEPTH:
                        rec_ah, rec_am, rec_bh, rec_bm, _ = tile_entries[t_idx]
                        init_a_recs[t_idx].append(rec_ah if a_h else rec_am)
                        init_b_recs[t_idx].append(rec_bh if b_h else rec_bm)
                bulk_panels_accounted += 1
            else:
                _emit_literal_range(k_pos, b_end)
        else:
            _emit_literal_range(k_pos, b_end)

        k_pos = b_end
        if init_check is not None and not init_checked and k_pos >= _PAIR_DEPTH:
            init_checked = True
            for t_idx in range(n_tiles):
                init_check(init_a_recs[t_idx], init_b_recs[t_idx])
        cur_a_after = state._resident.get(rkey_a)
        if cur_a_after is not None and cur_a_after.evicted:
            cur_a_after = None
        cur_b_after = None if rkey_b is None else state._resident.get(rkey_b)
        if cur_b_after is not None and cur_b_after.evicted:
            cur_b_after = None
        bps = _bulk_collect_breakpoints(
            Slot.of(cur_a_after) if cur_a_after is not None else EMPTY_SLOT,
        Slot.of(cur_b_after) if cur_b_after is not None else EMPTY_SLOT, full, rb_a, low.tk, a_row_bands, uniq_b, a_stride, b_stride, sec,
        )

    for skey, (c_ah, c_am, c_bh, c_bm) in ledger_counts.items():
        rec_ah, rec_am, rec_bh, rec_bm, _ = desc_cache[skey]
        if c_ah:
            _accum_read_ledger(plan, service_int, resource_work, track_l2, rec_ah.ledger, c_ah)
        if c_am:
            _accum_read_ledger(plan, service_int, resource_work, track_l2, rec_am.ledger, c_am)
        if c_bh:
            _accum_read_ledger(plan, service_int, resource_work, track_l2, rec_bh.ledger, c_bh)
        if c_bm:
            _accum_read_ledger(plan, service_int, resource_work, track_l2, rec_bm.ledger, c_bm)

    state._last_prior_coverage = SectorCoverage()
    if init_check is not None and not init_checked:
        for t_idx in range(n_tiles):
            init_check(init_a_recs[t_idx], init_b_recs[t_idx])
    if bulk_panels_accounted > 0:
        for key_d in (decl_a, decl_b):
            if key_d is not None:
                lifetimes.pending[key_d] -= n_tiles * bulk_panels_accounted
                if lifetimes.pending[key_d] <= 0:
                    resolved, owned = lifetimes.keys.pop(key_d, (None, False))
                    if owned and resolved is not None:
                        lifetimes.state.release_template_key(resolved)
    if tail > 0:
        has_literal_panels = True
        ks_tail = full * low.tk
        for t_idx, tile in enumerate(tiles):
            rec_a = fast_admit_rect(False, tile, ks_tail, tail)
            rec_b = fast_admit_rect(True, tile, ks_tail, tail)
            tile_runs[t_idx].append((-1, _PanelDescriptor(tile.m, tile.n, tail, rec_a, EMPTY_SLOT, rec_b, EMPTY_SLOT)))

    encoders: list[_PanelPhases | _CachedEncodedPhases] = []
    for t_idx in range(n_tiles):
        runs = tile_runs[t_idx]
        skey = tile_shapes[t_idx]
        d_tbl = tile_entries[t_idx][4]
        if not has_literal_panels:
            ekey = (skey, periods, tuple(runs))
            cached = enc_cache.get(ekey)
            if cached is None:
                ep = _PanelPhases(periods)
                for code, cnt in runs:
                    if isinstance(cnt, int):
                        ep.append_repeated(d_tbl[code], cnt)
                cached = _CachedEncodedPhases(ep.finish())
                enc_cache[ekey] = cached
            encoders.append(cached)
        else:
            ep = _PanelPhases(periods)
            for code, payload in runs:
                if isinstance(payload, int):
                    ep.append_repeated(d_tbl[code], payload)
                else:
                    ep.append(payload)
            encoders.append(ep)
    return Slot.of(encoders)


def _lower_periodic_wave_fast(
    tiles: tuple[_TileCoordinates, ...], p: CatlassProblem, low: _MatrixLowerer, fast_admit_rect: _FastAdmit, has_ctx: bool, periods: tuple[int, ...],
    *, init_check_slot: Slot[_InitCheck] = EMPTY_SLOT, bulk_ctx: Slot[_BulkWaveContext] = EMPTY_SLOT,
) -> Sequence[_PanelPhases | _CachedEncodedPhases]:
    """Bind a zero-scale byte-aligned wave without per-panel pattern object allocation."""
    init_check = init_check_slot.value if init_check_slot.present else None
    if bulk_ctx.present:
        bulk_res = _try_lower_wave_bulk_strict(
            tiles, p, low, bulk_ctx.value, has_ctx, periods, fast_admit_rect, init_check_slot,
        )
        if bulk_res.present:
            return bulk_res.value
    full_mc = ceil_div(low.tk, low.micro_k)
    step_width = _PAIR_DEPTH if full_mc == 1 else 1
    encoders = [_PanelPhases(periods) for _ in tiles]
    init_count = min(_PAIR_DEPTH, low.gk)
    init_k = tuple((idx * low.tk, min(low.tk, p.k - idx * low.tk)) for idx in range(init_count))
    init_gm: list[list[list[Slot[_AccessRecord]]]] = [
        [[EMPTY_SLOT, EMPTY_SLOT] for _ in range(init_count)] for _ in tiles
    ]
    for t_idx, tile in enumerate(tiles):
        if has_ctx:
            for p_idx, (ks, kl) in enumerate(init_k):
                init_gm[t_idx][p_idx][0] = Slot.of(fast_admit_rect(False, tile, ks, kl))
            for p_idx, (ks, kl) in enumerate(init_k):
                init_gm[t_idx][p_idx][1] = Slot.of(fast_admit_rect(True, tile, ks, kl))
        else:
            for p_idx, (ks, kl) in enumerate(init_k):
                init_gm[t_idx][p_idx][0] = Slot.of(fast_admit_rect(False, tile, ks, kl))
                init_gm[t_idx][p_idx][1] = Slot.of(fast_admit_rect(True, tile, ks, kl))
        if init_check is not None:
            init_check(
                [init_gm[t_idx][p_idx][0].value for p_idx in range(init_count)],
                [init_gm[t_idx][p_idx][1].value for p_idx in range(init_count)],
            )
    for t_idx, (tile, encoder) in enumerate(zip(tiles, encoders, strict=True)):
        for p_idx, (_, kl) in enumerate(init_k):
            rec_a, rec_b = (record.value for record in init_gm[t_idx][p_idx])
            encoder.append(_PanelDescriptor(tile.m, tile.n, kl, rec_a, EMPTY_SLOT, rec_b, EMPTY_SLOT))

    for batch_start in range(init_count, low.gk, step_width):
        batch_end = min(batch_start + step_width, low.gk)
        batch_k = tuple((idx * low.tk, min(low.tk, p.k - idx * low.tk)) for idx in range(batch_start, batch_end))
        for tile, encoder in zip(tiles, encoders, strict=True):
            for ks, kl in batch_k:
                rec_a = fast_admit_rect(False, tile, ks, kl)
                rec_b = fast_admit_rect(True, tile, ks, kl)
                encoder.append(_PanelDescriptor(tile.m, tile.n, kl, rec_a, EMPTY_SLOT, rec_b, EMPTY_SLOT))
    return encoders


class _TileCoordinates(Protocol):
    @property
    def row(self) -> int: ...

    @property
    def col(self) -> int: ...

    @property
    def m(self) -> int: ...

    @property
    def n(self) -> int: ...

    @property
    def owner(self) -> int: ...


@dataclass(frozen=True, slots=True)
class _OutputAdmission:
    one: Callable[[_TileCoordinates], _AccessRecord]
    batch: Callable[[tuple[_TileCoordinates, ...]], Slot[list[_AccessRecord]]]


def _lower_periodic_wave(
    tiles: tuple[_TileCoordinates, ...], spec: CatlassKernelSpec, p: CatlassProblem, datapath: DatapathCapabilitySpec, low: _MatrixLowerer, plan: Lowering,
    admit: _AdmitAccess, resource_work: defaultdict[str, float], cube_dt: str, die: int, has_ctx: bool,
    owner_cohort_id: dict[int, int], next_cohort_id: int, memo: Slot[_PatternMemo] = EMPTY_SLOT,
    fast_admit_slot: Slot[_FastAdmit] = EMPTY_SLOT, init_check_slot: Slot[_InitCheck] = EMPTY_SLOT,
    bulk_ctx: Slot[_BulkWaveContext] = EMPTY_SLOT,
    fast_admit_output: Slot[_OutputAdmission] = EMPTY_SLOT,
) -> tuple[tuple[_CohortWaveSpec, ...], int, int, int]:
    """Bind each wave's panels in exact literal Kahn topological dependency order before grouping."""
    full_mc = ceil_div(low.tk, low.micro_k)
    periods = _CANDIDATE_PAIR_PERIODS_MC1 if full_mc == 1 else _CANDIDATE_PAIR_PERIODS
    step_width = _PAIR_DEPTH if full_mc == 1 else 1
    total_micros = _count_wave_compute(tiles, spec, p, datapath, low, plan, resource_work, cube_dt)
    has_scales = bool(spec.mx_scale_group)
    if fast_admit_slot.present and not has_scales:
        encoders = _lower_periodic_wave_fast(
            tiles, p, low, fast_admit_slot.value, has_ctx, periods,
            init_check_slot=init_check_slot, bulk_ctx=bulk_ctx,
        )
    else:
        literal_encoders = [_PanelPhases(periods) for _ in tiles]
        init_count = min(_PAIR_DEPTH, low.gk)
        init_pats = [
            [
                (ks, min(low.tk, p.k - ks), _panel_patterns(spec, p, tile, ks, min(low.tk, p.k - ks), die, plan.sector, memo))
                for panel_idx in range(init_count)
                for ks in (panel_idx * low.tk,)
            ]
            for tile in tiles
        ]
        init_gm: list[list[list[Slot[_AccessRecord]]]] = [
            [[EMPTY_SLOT, EMPTY_SLOT, EMPTY_SLOT, EMPTY_SLOT] for _ in range(init_count)] for _ in tiles
        ]
        for t_idx, rows in enumerate(init_pats):
            if has_ctx:
                for p_idx in range(init_count):
                    init_gm[t_idx][p_idx][0] = Slot.of(admit(rows[p_idx][2][0]))
                for p_idx in range(init_count):
                    init_gm[t_idx][p_idx][2] = Slot.of(admit(rows[p_idx][2][2]))
            else:
                for p_idx in range(init_count):
                    init_gm[t_idx][p_idx][0] = Slot.of(admit(rows[p_idx][2][0]))
                    init_gm[t_idx][p_idx][2] = Slot.of(admit(rows[p_idx][2][2]))
        if has_scales:
            for t_idx, rows in enumerate(init_pats):
                if has_ctx:
                    for p_idx in range(init_count):
                        init_gm[t_idx][p_idx][1] = _admit_optional(admit, rows[p_idx][2][1])
                    for p_idx in range(init_count):
                        init_gm[t_idx][p_idx][3] = _admit_optional(admit, rows[p_idx][2][3])
                else:
                    for p_idx in range(init_count):
                        init_gm[t_idx][p_idx][1] = _admit_optional(admit, rows[p_idx][2][1])
                        init_gm[t_idx][p_idx][3] = _admit_optional(admit, rows[p_idx][2][3])
        for t_idx, (tile, encoder) in enumerate(zip(tiles, literal_encoders, strict=True)):
            for p_idx in range(init_count):
                ks, kl, _ = init_pats[t_idx][p_idx]
                encoder.append(_PanelDescriptor(
                    tile.m, tile.n, kl, init_gm[t_idx][p_idx][0].value, init_gm[t_idx][p_idx][1], init_gm[t_idx][p_idx][2].value, init_gm[t_idx][p_idx][3],
                    k_start_mod=(ks % MX_SCALE_GROUP if has_scales else 0),
                ))

        for batch_start in range(init_count, low.gk, step_width):
            batch_indices = tuple(range(batch_start, min(batch_start + step_width, low.gk)))
            batch_pats = [
                [
                    (ks, min(low.tk, p.k - ks), _panel_patterns(spec, p, tile, ks, min(low.tk, p.k - ks), die, plan.sector, memo))
                    for p_idx in batch_indices
                    for ks in (p_idx * low.tk,)
                ]
                for tile in tiles
            ]
            batch_recs: list[list[list[Slot[_AccessRecord]]]] = [
                [[EMPTY_SLOT, EMPTY_SLOT, EMPTY_SLOT, EMPTY_SLOT] for _ in batch_indices] for _ in tiles
            ]
            for t_idx, rows in enumerate(batch_pats):
                for b_pos, (_, _, pats) in enumerate(rows):
                    batch_recs[t_idx][b_pos][0] = Slot.of(admit(pats[0]))
                    batch_recs[t_idx][b_pos][2] = Slot.of(admit(pats[2]))
            if has_scales:
                for t_idx, rows in enumerate(batch_pats):
                    for b_pos, (_, _, pats) in enumerate(rows):
                        batch_recs[t_idx][b_pos][1] = _admit_optional(admit, pats[1])
                        batch_recs[t_idx][b_pos][3] = _admit_optional(admit, pats[3])
            for t_idx, (tile, encoder) in enumerate(zip(tiles, literal_encoders, strict=True)):
                for b_pos, (ks, kl, _) in enumerate(batch_pats[t_idx]):
                    encoder.append(_PanelDescriptor(
                        tile.m, tile.n, kl, batch_recs[t_idx][b_pos][0].value, batch_recs[t_idx][b_pos][1], batch_recs[t_idx][b_pos][2].value, batch_recs[t_idx][b_pos][3],
                        k_start_mod=(ks % MX_SCALE_GROUP if has_scales else 0),
                    ))

        encoders = literal_encoders

    drains = fast_admit_output.value.batch(tiles) if fast_admit_output.present else EMPTY_SLOT
    cohorts: dict[tuple[int, _PanelPhaseKeys, _LedgerKey], tuple[list[int], tuple[_StepPhaseDescriptor, ...], _AccessRecord]] = {}
    uniform_drain_key = (
        _ledger_key(drains.value[0])
        if (drains.present and len(drains.value) > 1 and drains.value[0] is drains.value[-1])
        else None
    )
    for t_idx, (tile, wave_encoder) in enumerate(zip(tiles, encoders, strict=True)):
        drain = (
            drains.value[t_idx] if drains.present
            else (
                fast_admit_output.value.one(tile)
                if fast_admit_output.present
                else admit(_make_output_pattern(spec, p, tile, die, plan.sector, memo_slot=memo))
            )
        )
        steps, signatures = wave_encoder.finish()
        d_key = uniform_drain_key if uniform_drain_key is not None else _ledger_key(drain)
        key = (owner_cohort_id.get(tile.owner, _INITIAL_OWNER_COHORT), signatures, d_key)
        owners, _, _ = cohorts.setdefault(key, ([], steps, drain))
        owners.append(tile.owner)
    wave_specs = tuple(_CohortWaveSpec(tuple(owners), steps, drain) for owners, steps, drain in cohorts.values())
    for cohort in wave_specs:
        for owner in cohort.cores:
            owner_cohort_id[owner] = next_cohort_id
        next_cohort_id += 1
    return (
        wave_specs,
        len(tiles) * _exact_tile_stage_count(spec, low.gk, total_micros, has_ctx),
        next_cohort_id,
        total_micros,
    )


def _make_fast_rect_admitter(
    spec: CatlassKernelSpec, p: CatlassProblem, plan: Lowering, memo: _PatternMemo, lifetimes: _ReuseLifetimes,
    resource_work: defaultdict[str, float], context_slot: Slot[_RecipeContextLike], die: int, admit: _AdmitAccess,
) -> tuple[_FastAdmit, _FlushService, Slot[_BulkWaveContext], Slot[_OutputAdmission]]:
    """[Cohesive-Pipeline] Build zero-allocation read/write admitters for cold-entry byte-aligned tiles."""
    context = context_slot.value if context_slot.present else None
    state = plan.state
    memo_slot = Slot.of(memo)
    bypass_b = spec.l2_cache_hint_b == "disable"
    tpl_a = _make_rect_pattern(spec, p, die, plan.sector, p.a_id, spec.dtype_a, 0, 0, 1, 1, p.k, 0, memo_slot=memo_slot)
    tpl_b = _make_rect_pattern(
        spec, p, die, plan.sector, p.b_id, spec.dtype_b, 0, 0, 1, 1, p.n, 0, bypass=bypass_b, memo_slot=memo_slot,
    )
    tpl_a = _resolve_lifetime_pattern(lifetimes, tpl_a)
    tpl_b = _resolve_lifetime_pattern(lifetimes, tpl_b)
    rkey_a = tpl_a.reuse_key.value if tpl_a.reuse_key.present else None
    rkey_b = tpl_b.reuse_key.value if tpl_b.reuse_key.present else None
    if rkey_a is None:
        raise ModelingError("catlass_panel_a_requires_reuse_key")
    decl_a, decl_b = memo.key_a, memo.key_b.value if memo.key_b.present else None
    a_stride, b_stride = memo.a_stride, memo.b_stride
    a_elem, b_elem = memo.a_elem.value, memo.b_elem.value
    b_base, b_ver = p.b_base_byte, p.b_version
    sec, l2_line, l2_sec, burst = memo.sector, memo.l2_line.value if memo.l2_line.present else None, memo.l2_sector.value if memo.l2_sector.present else None, memo.burst_granule
    track_l2_work = context is None or "l2" in context.rates
    service_int = [0]
    c_one = packed_bytes(1, spec.dtype_c)
    c_elem = c_one if packed_bytes(_OPERAND_PAIR_COUNT, spec.dtype_c) == _OPERAND_PAIR_COUNT * c_one else None
    c_stride = packed_bytes(p.n, spec.dtype_c)
    c_fast_ok = (
        spec.layout_c == "RowMajor" and c_elem is not None
        and p.c_id != p.a_id and p.c_id != p.b_id
        and not state._pending_writebacks.get(die)
        and c_stride % sec == 0
    )
    decl_c = memo.key_c
    tpl_c = None
    rkey_c = None
    last_c_tile: list[Slot[_TileCoordinates]] = [EMPTY_SLOT]
    line = l2_line or l2_sec
    if line == sec:
        line = None
    if c_fast_ok:
        from types import SimpleNamespace

        tpl_c_raw = _make_output_pattern(spec, p, SimpleNamespace(row=0, col=0, m=1, n=1, owner=0), die, plan.sector, memo_slot=memo_slot)
        tpl_c = _resolve_lifetime_pattern(lifetimes, tpl_c_raw)
        rkey_c = tpl_c.reuse_key.value if tpl_c.reuse_key.present else None

    def flush_service() -> None:
        if service_int[0]:
            plan.service += service_int[0]
            service_int[0] = 0
        if last_c_tile[0].present and rkey_c is not None:
            ent_c = state._resident.get(rkey_c)
            if ent_c is not None and not ent_c.evicted and ent_c.resident_coverage.empty:
                pat_last = _make_output_pattern(spec, p, last_c_tile[0].value, die, plan.sector, memo_slot=memo_slot)
                cov_last, _ = state._geometry(pat_last, pat_last.runs.aligned_copy_bytes())
                ent_c.resident_coverage = cov_last
            last_c_tile[0] = EMPTY_SLOT

    def fast_admit_output(tile: _TileCoordinates) -> _AccessRecord:
        if c_elem is None or not c_fast_ok or rkey_c is None or tpl_c is None:
            return admit(_make_output_pattern(spec, p, tile, die, plan.sector, memo_slot=memo_slot))
        res = state.admit_rect_write_ledger(
            die, rkey_c, 1, tile.row * c_stride + tile.col * c_elem,
            tile.m, tile.n * c_elem, c_stride,
            alignment_bytes=_DEFAULT_ALIGN_BYTES, sector_bytes=sec,
            l2_line_bytes=Slot.of(l2_line) if l2_line is not None else EMPTY_SLOT, l2_sector_bytes=Slot.of(l2_sec) if l2_sec is not None else EMPTY_SLOT,
            burst_granule=burst, burst_rules=plan.burst_rules,
        )
        if not res.present:
            last_c_tile[0] = EMPTY_SLOT
            return admit(_make_output_pattern(spec, p, tile, die, plan.sector, memo_slot=memo_slot))
        lg, retained = res.value
        last_c_tile[0] = Slot.of(tile) if retained else EMPTY_SLOT
        plan.logical += lg.logical_tensor_bytes
        plan.copied += lg.aligned_transfer_bytes
        plan.misses += lg.dram_miss_copy_bytes
        plan.sectors += lg.dram_sector_bytes
        if lg.dram_sector_bytes:
            if lg.dram_bus_transaction_bytes == lg.dram_sector_bytes:
                service_int[0] += lg.dram_sector_bytes
            else:
                plan.service += Fraction(lg.dram_bus_transaction_bytes)
        lifetimes.complete(decl_c)
        evictions = state.drain_writebacks(die)
        wb_bytes = sum(item.bytes for item in evictions) if evictions else 0
        if wb_bytes:
            plan.sectors += wb_bytes
            service_int[0] += wb_bytes
            resource_work["hbm"] += wb_bytes
        if lg.aligned_transfer_bytes:
            resource_work["fixpipe"] += lg.aligned_transfer_bytes
        if lg.dram_bus_transaction_bytes > 0.0:
            resource_work["hbm"] += lg.dram_bus_transaction_bytes
        return _AccessRecord(tpl_c, lg, wb_bytes)

    def _fast_admit_outputs_batch(tiles: tuple[_TileCoordinates, ...]) -> Slot[list[_AccessRecord]]:
        n_t = len(tiles)
        if c_elem is None or not c_fast_ok or rkey_c is None or tpl_c is None or n_t <= 1:
            return EMPTY_SLOT
        m0, n0 = tiles[0].m, tiles[0].n
        rb = n0 * c_elem
        if m0 <= 1 or c_stride == rb or c_stride < ((rb + sec - 1) // sec + 1) * sec:
            return EMPTY_SLOT
        if line is not None and c_stride % line != 0:
            return EMPTY_SLOT
        ref_line = None
        for tile in tiles:
            if tile.m != m0 or tile.n != n0:
                return EMPTY_SLOT
            col_off = (tile.col * c_elem) % c_stride
            if col_off % sec != 0 or col_off + rb > c_stride:
                return EMPTY_SLOT
            if line is not None:
                rl = (((col_off + rb + line - 1) // line) - (col_off // line)) * line
                if ref_line is None:
                    ref_line = rl
                elif rl != ref_line:
                    return EMPTY_SLOT
        last_tile = tiles[-1]
        res = state.admit_rect_write_ledger(
            die, rkey_c, 1, last_tile.row * c_stride + last_tile.col * c_elem,
            m0, rb, c_stride,
            alignment_bytes=_DEFAULT_ALIGN_BYTES, sector_bytes=sec,
            l2_line_bytes=Slot.of(l2_line) if l2_line is not None else EMPTY_SLOT, l2_sector_bytes=Slot.of(l2_sec) if l2_sec is not None else EMPTY_SLOT,
            burst_granule=burst, burst_rules=plan.burst_rules,
        )
        if not res.present:
            return EMPTY_SLOT
        lg, retained = res.value
        last_c_tile[0] = Slot.of(last_tile) if retained else EMPTY_SLOT
        plan.logical += lg.logical_tensor_bytes * n_t
        plan.copied += lg.aligned_transfer_bytes * n_t
        plan.misses += lg.dram_miss_copy_bytes * n_t
        plan.sectors += lg.dram_sector_bytes * n_t
        if lg.dram_sector_bytes:
            if lg.dram_bus_transaction_bytes == lg.dram_sector_bytes:
                service_int[0] += lg.dram_sector_bytes * n_t
            else:
                plan.service += Fraction(lg.dram_bus_transaction_bytes) * n_t
        if decl_c is not None:
            lifetimes.pending[decl_c] -= n_t
            if lifetimes.pending[decl_c] <= 0:
                resolved, owned = lifetimes.keys.pop(decl_c, (None, False))
                if owned and resolved is not None:
                    lifetimes.state.release_template_key(resolved)
        evictions = state.drain_writebacks(die)
        wb_bytes = sum(item.bytes for item in evictions) if evictions else 0
        if wb_bytes:
            plan.sectors += wb_bytes
            service_int[0] += wb_bytes
            resource_work["hbm"] += wb_bytes
        if lg.aligned_transfer_bytes:
            resource_work["fixpipe"] += lg.aligned_transfer_bytes * n_t
        if lg.dram_bus_transaction_bytes > 0.0:
            resource_work["hbm"] += lg.dram_bus_transaction_bytes * n_t
        rec0 = _AccessRecord(tpl_c, lg, wb_bytes)
        if wb_bytes:
            rec_rest = _AccessRecord(tpl_c, lg, 0)
            return Slot.of([rec0] + [rec_rest] * (n_t - 1))
        return Slot.of([rec0] * n_t)


    def fast_admit_rect(is_b: bool, tile: _TileCoordinates, ks: int, kl: int) -> _AccessRecord:
        if is_b:
            base = b_base + ks * b_stride + tile.col * b_elem
            rows, rb, stride = kl, tile.n * b_elem, b_stride
            key, ver, decl_key, tpl = rkey_b, b_ver, decl_b, tpl_b
        else:
            base = tile.row * a_stride + ks * a_elem
            rows, rb, stride = tile.m, kl * a_elem, a_stride
            key, ver, decl_key, tpl = rkey_a, 0, decl_a, tpl_a
        admitted = state.admit_rect_read_ledger(
            die, Slot.of(key) if key is not None else EMPTY_SLOT, ver, base, rows, rb, stride,
            alignment_bytes=_DEFAULT_ALIGN_BYTES, sector_bytes=sec,
            l2_line_bytes=Slot.of(l2_line) if l2_line is not None else EMPTY_SLOT, l2_sector_bytes=Slot.of(l2_sec) if l2_sec is not None else EMPTY_SLOT,
            burst_granule=burst, burst_rules=plan.burst_rules,
        )
        if not admitted.present:
            pat = _make_rect_pattern(
                spec, p, die, plan.sector,
                p.b_id if is_b else p.a_id,
                spec.dtype_b if is_b else spec.dtype_a,
                ks if is_b else tile.row,
                tile.col if is_b else ks,
                kl if is_b else tile.m,
                tile.n if is_b else kl,
                p.n if is_b else p.k,
                tile.owner,
                bypass=bypass_b if is_b else False,
                memo_slot=memo_slot,
            )
            return admit(pat)
        lg = admitted.value
        plan.logical += lg.logical_tensor_bytes
        plan.copied += lg.aligned_transfer_bytes
        plan.hits += lg.l2_hit_bytes
        plan.misses += lg.dram_miss_copy_bytes
        plan.sectors += lg.dram_sector_bytes
        if lg.dram_sector_bytes:
            if lg.dram_bus_transaction_bytes == lg.dram_sector_bytes:
                service_int[0] += lg.dram_sector_bytes
            else:
                plan.service += Fraction(lg.dram_bus_transaction_bytes)
        if decl_key is not None:
            lifetimes.complete(decl_key)
        evictions = state.drain_writebacks(die)
        wb_bytes = sum(item.bytes for item in evictions) if evictions else 0
        if wb_bytes:
            plan.sectors += wb_bytes
            service_int[0] += wb_bytes
            resource_work["hbm"] += wb_bytes
        if lg.aligned_transfer_bytes:
            resource_work["mte2_aic"] += lg.aligned_transfer_bytes
        if lg.l2_hit_bytes and track_l2_work:
            resource_work["l2"] += lg.l2_hit_bytes
        if lg.dram_bus_transaction_bytes > 0.0:
            resource_work["hbm"] += lg.dram_bus_transaction_bytes
        return _AccessRecord(tpl, lg, wb_bytes)

    bulk_ctx = (
        Slot.of(_BulkWaveContext(
            state, die, plan, resource_work, lifetimes, service_int, track_l2_work,
            rkey_a, Slot.of(rkey_b) if rkey_b is not None else EMPTY_SLOT,
            decl_a, Slot.of(decl_b) if decl_b is not None else EMPTY_SLOT, tpl_a, tpl_b,
            a_stride, b_stride, a_elem, b_elem, b_base, b_ver, sec,
            Slot.of(line) if line is not None else EMPTY_SLOT, burst,
        )) if p.a_id != p.b_id else EMPTY_SLOT
    )
    output = Slot.of(_OutputAdmission(fast_admit_output, _fast_admit_outputs_batch)) if c_fast_ok else EMPTY_SLOT
    return fast_admit_rect, flush_service, bulk_ctx, output


def _count_slice_compute(tile: _TileCoordinates, k_start: int, k_stop: int, spec: CatlassKernelSpec, p: CatlassProblem, datapath: DatapathCapabilitySpec, low: _MatrixLowerer, plan: Lowering, resource_work: defaultdict[str, float], cube_dt: str) -> int:
    """Accumulate exact MTE1 + Cube work for one K-panel slice ``range(k_start, k_stop)``."""
    from .catlass_catalog import _compute_b, _issued_ops

    total_micros = 0
    if not spec.mx_scale_group:
        has_tail = k_stop == low.gk and (p.k % low.tk != 0)
        full_count = (k_stop - k_start) - int(has_tail)
        groups: list[tuple[int, int, int]] = []
        if full_count > 0:
            groups.append((low.tk, 0, full_count))
        if has_tail:
            groups.append((p.k - (low.gk - 1) * low.tk, 0, 1))
        for k_len, _, reps in groups:
            for start in range(0, k_len, low.micro_k):
                micro = min(k_len - start, low.micro_k)
                a = packed_bytes(tile.m * micro, spec.dtype_a)
                b = packed_bytes(tile.n * micro, _compute_b(spec))
                resource_work["mte1"] += (a + b) * reps
                plan.cube[cube_dt] += _issued_ops(tile.m, tile.n, micro, spec, datapath) * reps
            total_micros += ceil_div(k_len, low.micro_k) * reps
        return total_micros
    for p_idx in range(k_start, k_stop):
        ks = p_idx * low.tk
        k_len = min(low.tk, p.k - ks)
        k_mod = ks % MX_SCALE_GROUP
        for start in range(0, k_len, low.micro_k):
            micro = min(k_len - start, low.micro_k)
            sc_groups = _mx_scale_group_span(k_mod + start, micro)[1]
            a = packed_bytes(tile.m * micro, spec.dtype_a) + tile.m * sc_groups
            b = packed_bytes(tile.n * micro, _compute_b(spec)) + tile.n * sc_groups
            resource_work["mte1"] += a + b
            plan.cube[cube_dt] += _issued_ops(tile.m, tile.n, micro, spec, datapath)
        total_micros += ceil_div(k_len, low.micro_k)
    return total_micros


def _admit_single_panel(
    tile: _TileCoordinates, p_idx: int, spec: CatlassKernelSpec, p: CatlassProblem, low: _MatrixLowerer, die: int, sector: int, memo: Slot[_PatternMemo], admit: _AdmitAccess, fast_admit_slot: Slot[_FastAdmit],
) -> _PanelDescriptor:
    ks = p_idx * low.tk
    kl = min(low.tk, p.k - ks)
    if fast_admit_slot.present and not spec.mx_scale_group:
        rec_a = fast_admit_slot.value(False, tile, ks, kl)
        rec_b = fast_admit_slot.value(True, tile, ks, kl)
        return _PanelDescriptor(tile.m, tile.n, kl, rec_a, EMPTY_SLOT, rec_b, EMPTY_SLOT)
    pats = _panel_patterns(spec, p, tile, ks, kl, die, sector, memo)
    rec_a = admit(pats[0])
    rec_b = admit(pats[2])
    rec_sa = _admit_optional(admit, pats[1])
    rec_sb = _admit_optional(admit, pats[3])
    return _PanelDescriptor(
        tile.m, tile.n, kl, rec_a, rec_sa, rec_b, rec_sb,
        k_start_mod=(ks % MX_SCALE_GROUP if spec.mx_scale_group else 0),
    )


def _admit_init_panels_for_task(
    tile: _TileCoordinates, k_start: int, init_n: int, spec: CatlassKernelSpec, p: CatlassProblem, low: _MatrixLowerer, die: int, sector: int,
    memo: Slot[_PatternMemo], admit: _AdmitAccess, fast_admit_slot: Slot[_FastAdmit], has_ctx: bool, *, init_check_slot: Slot[_InitCheck] = EMPTY_SLOT,
) -> list[_PanelDescriptor]:
    init_check = init_check_slot.value if init_check_slot.present else None
    has_scales = bool(spec.mx_scale_group)
    if fast_admit_slot.present and not has_scales:
        ks_list = tuple((idx * low.tk, min(low.tk, p.k - idx * low.tk)) for idx in range(k_start, k_start + init_n))
        recs: list[list[Slot[_AccessRecord]]] = [[EMPTY_SLOT, EMPTY_SLOT] for _ in range(init_n)]
        if has_ctx:
            for i, (ks, kl) in enumerate(ks_list):
                recs[i][0] = Slot.of(fast_admit_slot.value(False, tile, ks, kl))
            for i, (ks, kl) in enumerate(ks_list):
                recs[i][1] = Slot.of(fast_admit_slot.value(True, tile, ks, kl))
        else:
            for i, (ks, kl) in enumerate(ks_list):
                recs[i][0] = Slot.of(fast_admit_slot.value(False, tile, ks, kl))
                recs[i][1] = Slot.of(fast_admit_slot.value(True, tile, ks, kl))
        if init_check is not None:
            init_check([recs[i][0].value for i in range(init_n)], [recs[i][1].value for i in range(init_n)])
        return [_PanelDescriptor(tile.m, tile.n, ks_list[i][1], recs[i][0].value, EMPTY_SLOT, recs[i][1].value, EMPTY_SLOT) for i in range(init_n)]
    pats_list = [
        (ks, min(low.tk, p.k - ks), _panel_patterns(spec, p, tile, ks, min(low.tk, p.k - ks), die, sector, memo))
        for p_idx in range(k_start, k_start + init_n)
        for ks in (p_idx * low.tk,)
    ]
    gm: list[list[Slot[_AccessRecord]]] = [[EMPTY_SLOT, EMPTY_SLOT, EMPTY_SLOT, EMPTY_SLOT] for _ in range(init_n)]
    if has_ctx:
        for i in range(init_n):
            gm[i][0] = Slot.of(admit(pats_list[i][2][0]))
        for i in range(init_n):
            gm[i][2] = Slot.of(admit(pats_list[i][2][2]))
    else:
        for i in range(init_n):
            gm[i][0] = Slot.of(admit(pats_list[i][2][0]))
            gm[i][2] = Slot.of(admit(pats_list[i][2][2]))
    if has_scales:
        if has_ctx:
            for i in range(init_n):
                gm[i][1] = _admit_optional(admit, pats_list[i][2][1])
            for i in range(init_n):
                gm[i][3] = _admit_optional(admit, pats_list[i][2][3])
        else:
            for i in range(init_n):
                gm[i][1] = _admit_optional(admit, pats_list[i][2][1])
                gm[i][3] = _admit_optional(admit, pats_list[i][2][3])
    return [
        _PanelDescriptor(
            tile.m, tile.n, pats_list[i][1], gm[i][0].value, gm[i][1], gm[i][2].value, gm[i][3],
            k_start_mod=(pats_list[i][0] % MX_SCALE_GROUP if has_scales else 0),
        )
        for i in range(init_n)
    ]


_PanelAdmissionPayload = tuple[_ProductTile, int, int] | tuple[_ProductTile, int] | MemoryAccessPattern


def _panel_admission_order(event: tuple[int, int, *tuple[str | int | _PanelAdmissionPayload, ...]]) -> tuple[int, int]:
    return event[0], event[1]


def _lower_splitk_waves(
    blocks: int, cores: int, spec: CatlassKernelSpec, p: CatlassProblem, datapath: DatapathCapabilitySpec, low: _MatrixLowerer, plan: Lowering, admit: _AdmitAccess,
    resource_work: defaultdict[str, float], cube_dt: str, die: int, has_ctx: bool,
    owner_cohort_id: dict[int, int], next_cohort_id: int, memo: Slot[_PatternMemo],
    fast_admit_slot: Slot[_FastAdmit], init_check_slot: Slot[_InitCheck] = EMPTY_SLOT,
) -> tuple[list[tuple[_CohortWaveSpec, ...]], dict[int, list[tuple[_ProductTile, int, AddressRun]]], int, int]:
    """Lower all ``multi_core_splitk`` partial waves in exact global Kahn topological order."""
    full_mc = ceil_div(low.tk, low.micro_k)
    periods = _CANDIDATE_PAIR_PERIODS_MC1 if full_mc == 1 else _CANDIDATE_PAIR_PERIODS
    base, rem = divmod(low.gk, spec.splitk_factor)
    stride = packed_bytes(p.n, spec.dtype_acc)
    matrix_bytes = p.m * stride
    total_tasks = spec.splitk_factor * blocks
    parts: dict[int, list[tuple[_ProductTile, int, AddressRun]]] = defaultdict(list)
    owner_depth: dict[int, int] = {}
    events: list[tuple[int, int, str, int, _PanelAdmissionPayload]] = []
    encoders: list[_PanelPhases] = []
    task_tiles: list[_ProductTile] = []
    stage_count = 0
    order_seq = 0
    for task_id in range(total_tasks):
        split, block = divmod(task_id, blocks)
        st_k = split * base + min(split, rem)
        en_k = st_k + base + (split < rem)
        n_panels = en_k - st_k
        owner = task_id % cores
        tile = replace(low.tile(block), owner=owner)
        offset = split * matrix_bytes + tile.row * stride + packed_bytes(tile.col, spec.dtype_acc)
        row_bytes = packed_bytes(tile.n, spec.dtype_acc)
        if offset + (tile.m - 1) * stride + row_bytes > spec.workspace_bytes:
            raise ModelingError("catlass_partial_exceeds_workspace")
        run = AddressRun(offset, tile.m, row_bytes, stride)
        size = tile.m * row_bytes
        drain_pat = _make_partial_pattern(
            spec, p, tile, run, size, die, plan.sector,
            direction="write", pipe="fixpipe", owner=owner, memo_slot=memo,
        )
        micros = _count_slice_compute(tile, st_k, en_k, spec, p, datapath, low, plan, resource_work, cube_dt)
        stage_count += _exact_tile_stage_count(
            spec, n_panels, micros, has_ctx, scale_panels=Slot.of(_scale_panel_count(spec, st_k, en_k)),
        )
        encoders.append(_PanelPhases(periods))
        task_tiles.append(tile)
        d_init, p_depths, d_partial = _partial_kahn_depths(n_panels, full_mc, owner_depth.get(owner, 0), has_ctx)
        init_n = min(_PAIR_DEPTH, n_panels)
        events.append((d_init, order_seq, "init", task_id, (tile, st_k, init_n)))
        order_seq += 1
        for off_idx, p_depth in enumerate(p_depths):
            events.append((p_depth, order_seq, "panel", task_id, (tile, st_k + _PAIR_DEPTH + off_idx)))
            order_seq += 1
        events.append((d_partial, order_seq, "drain", task_id, drain_pat))
        order_seq += 1
        owner_depth[owner] = d_partial + 1
        parts[block].append((tile, size, run))

    events.sort(key=_panel_admission_order)
    drains: list[Slot[_AccessRecord]] = [EMPTY_SLOT] * total_tasks
    for _, _, _, task_id, payload in events:
        enc = encoders[task_id]
        if isinstance(payload, tuple) and len(payload) == 3:
            tile, k_start, init_n = payload
            for desc in _admit_init_panels_for_task(
                tile, k_start, init_n, spec, p, low, die, plan.sector, memo, admit,
                fast_admit_slot, has_ctx, init_check_slot=init_check_slot,
            ):
                enc.append(desc)
        elif isinstance(payload, tuple):
            tile, p_idx = payload
            enc.append(_admit_single_panel(
                tile, p_idx, spec, p, low, die, plan.sector, memo, admit, fast_admit_slot,
            ))
        else:
            drains[task_id] = Slot.of(admit(payload))

    waves: list[tuple[_CohortWaveSpec, ...]] = []
    for first in range(0, total_tasks, cores):
        cohorts: dict[tuple[int, _PanelPhaseKeys, _LedgerKey], tuple[list[int], tuple[_StepPhaseDescriptor, ...], _AccessRecord]] = {}
        for task_id in range(first, min(first + cores, total_tasks)):
            tile = task_tiles[task_id]
            drain = drains[task_id].value
            steps, signatures = encoders[task_id].finish()
            key = (owner_cohort_id.get(tile.owner, _INITIAL_OWNER_COHORT), signatures, _ledger_key(drain))
            owners, _, _ = cohorts.setdefault(key, ([], steps, drain))
            owners.append(tile.owner)
        wave_specs = tuple(_CohortWaveSpec(tuple(owners), steps, drain) for owners, steps, drain in cohorts.values())
        for cohort in wave_specs:
            for owner in cohort.cores:
                owner_cohort_id[owner] = next_cohort_id
            next_cohort_id += 1
        waves.append(wave_specs)
    return waves, parts, stage_count, next_cohort_id


def _partial_kahn_depths(n_panels: int, full_mc: int, base_depth: int, has_ctx: bool) -> tuple[int, list[int], int]:
    """Exact Kahn topological depths for ``(init_depth, panel_depths[2:], partial_drain_depth)``."""
    d_init = base_depth + (_PAIR_DEPTH if has_ctx else 1)
    d_loaded_panel: list[int] = []
    d_mma_hist: list[int] = []
    panel_depths: list[int] = []
    for p_off in range(n_panels):
        d_gm = d_init if p_off < _PAIR_DEPTH else (d_loaded_panel[p_off - _PAIR_DEPTH] + _PAIR_DEPTH)
        if p_off >= _PAIR_DEPTH:
            panel_depths.append(d_gm)
        d_loaded = d_gm
        for u in range(full_mc):
            m_idx = p_off * full_mc + u
            d_l0_credit = (d_mma_hist[m_idx - _PAIR_DEPTH] + _PAIR_DEPTH) if m_idx >= _PAIR_DEPTH else d_init
            d_l0 = (d_gm if d_gm >= d_l0_credit else d_l0_credit) + 1
            d_loaded = d_l0 + 1
            d_mma = ((d_loaded if d_loaded >= d_mma_hist[-1] else d_mma_hist[-1]) + 1) if d_mma_hist else (d_loaded + 1)
            d_mma_hist.append(d_mma)
        d_loaded_panel.append(d_loaded)
    d_partial = d_mma_hist[-1] + _PAIR_DEPTH
    return d_init, panel_depths, d_partial


def _lower_streamk_partials(
    partition: StreamKPartition, spec: CatlassKernelSpec, p: CatlassProblem, datapath: DatapathCapabilitySpec, low: _MatrixLowerer, plan: Lowering, admit: _AdmitAccess, resource_work: defaultdict[str, float],
    cube_dt: str, die: int, has_ctx: bool, owner_cohort_id: dict[int, int],
    memo: Slot[_PatternMemo], fast_admit_slot: Slot[_FastAdmit], init_check_slot: Slot[_InitCheck] = EMPTY_SLOT,
) -> tuple[tuple[_StreamkPartialCohortSpec, ...], dict[int, list[tuple[_ProductTile, int, AddressRun]]], int]:
    """Lower all StreamK partial slices per core in exact Kahn depth order, grouped into cohorts."""
    full_mc = ceil_div(low.tk, low.micro_k)
    periods = _CANDIDATE_PAIR_PERIODS_MC1 if full_mc == 1 else _CANDIDATE_PAIR_PERIODS
    stride = packed_bytes(low.tn, spec.dtype_acc)
    tile_bytes = low.tm * stride
    parts: dict[int, list[tuple[_ProductTile, int, AddressRun]]] = defaultdict(list)
    events: list[tuple[int, int, str, int, int, _PanelAdmissionPayload]] = []
    core_encs: dict[int, list[_PanelPhases]] = {}
    core_specs: dict[int, list[tuple[tuple[_StepPhaseDescriptor, ...], _PanelPhaseKeys, _AccessRecord]]] = {}
    stage_count = 0
    order_seq = 0
    for core, (st_idx, en_idx) in enumerate(partition.intervals):
        n_parts = partition.partial_counts[core]
        if not n_parts:
            continue
        core_encs[core] = []
        core_specs[core] = []
        base_depth = 0
        for part in range(n_parts):
            block, panel = divmod(st_idx, low.gk)
            stop_idx = min(en_idx, (block + 1) * low.gk)
            k_stop = panel + stop_idx - st_idx
            n_panels = k_stop - panel
            tile = replace(low.tile(partition.b_norm + block), owner=core)
            offset = (core * STREAMK_PARTIAL_SLOTS_PER_CORE + part) * tile_bytes
            row_bytes = packed_bytes(tile.n, spec.dtype_acc)
            if offset + (tile.m - 1) * stride + row_bytes > spec.workspace_bytes:
                raise ModelingError("catlass_partial_exceeds_workspace")
            run = AddressRun(offset, tile.m, row_bytes, stride)
            size = tile.m * row_bytes
            drain_pat = _make_partial_pattern(
                spec, p, tile, run, size, die, plan.sector,
                direction="write", pipe="fixpipe", owner=core, memo_slot=memo,
            )
            micros = _count_slice_compute(tile, panel, k_stop, spec, p, datapath, low, plan, resource_work, cube_dt)
            stage_count += _exact_tile_stage_count(
                spec, n_panels, micros, has_ctx, scale_panels=Slot.of(_scale_panel_count(spec, panel, k_stop)),
            )
            core_encs[core].append(_PanelPhases(periods))
            d_init, p_depths, d_partial = _partial_kahn_depths(n_panels, full_mc, base_depth, has_ctx)
            init_n = min(_PAIR_DEPTH, n_panels)
            events.append((d_init, order_seq, "init", core, part, (tile, panel, init_n)))
            order_seq += 1
            for off_idx, p_depth in enumerate(p_depths):
                events.append((p_depth, order_seq, "panel", core, part, (tile, panel + _PAIR_DEPTH + off_idx)))
                order_seq += 1
            events.append((d_partial, order_seq, "drain", core, part, drain_pat))
            order_seq += 1
            base_depth = d_partial + 1
            parts[block].append((tile, size, run))
            st_idx = stop_idx

    events.sort(key=_panel_admission_order)
    for _, _, _, core, part, payload in events:
        enc = core_encs[core][part]
        if isinstance(payload, tuple) and len(payload) == 3:
            tile, k_start, init_n = payload
            for desc in _admit_init_panels_for_task(
                tile, k_start, init_n, spec, p, low, die, plan.sector, memo, admit,
                fast_admit_slot, has_ctx, init_check_slot=init_check_slot,
            ):
                enc.append(desc)
        elif isinstance(payload, tuple):
            tile, p_idx = payload
            enc.append(_admit_single_panel(
                tile, p_idx, spec, p, low, die, plan.sector, memo, admit, fast_admit_slot,
            ))
        else:
            drain = admit(payload)
            phases, sigs = enc.finish()
            core_specs[core].append((phases, sigs, drain))
    cohorts: dict[Hashable, tuple[list[int], tuple[tuple[tuple[_StepPhaseDescriptor, ...], _AccessRecord], ...]]] = {}
    for core, items in core_specs.items():
        if not items:
            continue
        key = (owner_cohort_id.get(core, _INITIAL_OWNER_COHORT), tuple((sigs, _ledger_key(dr)) for _, sigs, dr in items))
        rep_parts = tuple((ph, dr) for ph, _, dr in items)
        owners, _ = cohorts.setdefault(key, ([], rep_parts))
        owners.append(core)
    compiled = tuple(_StreamkPartialCohortSpec(tuple(owners), rep_parts) for owners, rep_parts in cohorts.values())
    return compiled, parts, stage_count


def _lower_reduce_tasks(
    parts: dict[int, list[tuple[_ProductTile, int, AddressRun]]], spec: CatlassKernelSpec, p: CatlassProblem, plan: Lowering,
    admit: _AdmitAccess, resource_work: defaultdict[str, float], die: int, memo: Slot[_PatternMemo],
) -> tuple[tuple[_SplitkReduceSpec, ...], int]:
    """Lower AIV partial reduction batches in exact Kahn window order."""
    block_keys = list(parts)
    aiv_step = max(1, spec.aiv_budget)
    tasks: list[_SplitkReduceSpec] = []
    stage_count = 0
    for first in range(0, len(block_keys), aiv_step):
        batch = block_keys[first:first + aiv_step]
        batch_loads: list[tuple[int, int, _ProductTile, tuple[_AccessRecord, ...], int]] = []
        for block in batch:
            items = parts[block]
            tile = items[0][0]
            owner = block % spec.aiv_budget
            reads = tuple(
                admit(_make_partial_pattern(
                    spec, p, tile, run, size, die, plan.sector,
                    direction="read", pipe="mte2_aiv", owner=owner, memo_slot=memo,
                ))
                for _, size, run in items
            )
            reduce_ops = (len(items) - 1) * tile.m * tile.n
            if reduce_ops > 0:
                plan.vector["vec_reduce"] += reduce_ops
                resource_work["vec_reduce"] += reduce_ops
            batch_loads.append((block, owner, tile, reads, reduce_ops))
            stage_count += len(items) + _REDUCE_OVERHEAD_STAGES
        for block, owner, tile, reads, reduce_ops in batch_loads:
            out_rec = admit(_make_output_pattern(
                spec, p, tile, die, plan.sector, memo_slot=memo, pipe="mte3", owner=Slot.of(owner),
            ))
            tasks.append(_SplitkReduceSpec(block, owner, reads, reduce_ops, out_rec))
    return tuple(tasks), stage_count


def lower_catlass_periodic(
    spec: CatlassKernelSpec, p: CatlassProblem, datapath: DatapathCapabilitySpec, solution: TileSolution, *,
    context: Slot[_RecipeContextLike] = EMPTY_SLOT, memory_view: Slot[AdmissionMemoryView] = EMPTY_SLOT,
    die: int = 0, live_admission: bool = False, region_id: str = "",
) -> TemplateLoweringResult:
    """Lower an eligible double-buffered CATLASS matmul into exact periodic waves.

    [Cohesive-Pipeline] Single-pass exact CATLASS periodic wave, StreamK, and Split-K lowering over shared L2 residency state.
    """
    from .catlass_catalog import _compute_b, _cube_dtype, _scale

    if live_admission and not _supports_live_fold(spec, p):
        return lower_catlass_streaming(
            spec, p, datapath, solution,
            context=context, memory_view=memory_view, die=die,
            live_admission=True, region_id=region_id,
        )

    saved_initial = deepcopy(memory_view) if not live_admission else EMPTY_SLOT
    resolved_context = context.value if context.present else None
    plan = Lowering(
        datapath, context=context, memory_view=memory_view,
        die=die, live_admission=live_admission,
    )
    entry_state = deepcopy(plan.state)
    low = _MatrixLowerer(plan, spec, p)
    die_mem_access = plan.state.memory_access_for(die)
    memo = Slot.of(_build_pattern_memo(
        spec, p, die, plan.sector, die_mem_access,
    ))
    resource_work: defaultdict[str, float] = defaultdict(int)
    cube_dt = _cube_dtype(spec)
    blocks, cores = ceil_div(p.m, low.tm) * ceil_div(p.n, low.tn), spec.aic_budget
    lifetimes = _ReuseLifetimes(plan.state, ())
    first_tile = low.tile(0)
    scale_panel_total = _scale_panel_count(spec, 0, low.gk)
    gm_a, scales_a, gm_b, scales_b = _panel_patterns(spec, p, first_tile, 0, low.tk, die, plan.sector, memo)
    for pattern in (gm_a, gm_b):
        if pattern.reuse_key.present:
            lifetimes.pending[pattern.reuse_key.value] += blocks * low.gk
    for pattern in (*scales_a.entries, *scales_b.entries):
        if pattern.reuse_key.present:
            lifetimes.pending[pattern.reuse_key.value] += blocks * scale_panel_total
    output_key = _make_output_pattern(spec, p, first_tile, die, plan.sector, memo_slot=memo).reuse_key
    if not output_key.present:
        raise ModelingError("catlass_output_reuse_key_required")
    lifetimes.pending[output_key.value] += blocks
    partition = streamk_partition(blocks, low.gk, cores) if spec.scheduler == "streamk" else None
    if partition is not None and partition.b_sk:
        scratch_key = ReuseKey(die, p.c_id + ":splitk", 0, reuse_stream=f"{p.c_id}:splitk:0")
        lifetimes.pending[scratch_key] += _OPERAND_PAIR_COUNT * partition.partial_count
    elif spec.scheduler == "multi_core_splitk":
        scratch_key = ReuseKey(die, p.c_id + ":splitk", 0, reuse_stream=f"{p.c_id}:splitk:0")
        lifetimes.pending[scratch_key] += _OPERAND_PAIR_COUNT * spec.splitk_factor * blocks
    reuse_counts = tuple(lifetimes.pending.items())
    entry_empty = not entry_state._resident
    if entry_empty:
        whole_reads, whole_writes = _whole_tensor_obligations(spec, p, die, plan.sector)
        plan.reads.extend(whole_reads)
        plan.writes.extend(whole_writes)

    def admit(pat: MemoryAccessPattern) -> _AccessRecord:
        return _admit_periodic_access(
            pat, plan, entry_state, lifetimes, resource_work, context, die,
            track_obligations=not entry_empty,
        )

    use_fast = (
        entry_empty and not spec.mx_scale_group and not plan.burst_rules
        and memo.value.a_elem.present and memo.value.b_elem.present
    )
    fast_admit_rect, flush_service, bulk_ctx, fast_admit_output = (
        _make_fast_rect_admitter(spec, p, plan, memo.value, lifetimes, resource_work, context, die, admit)
        if use_fast else (None, None, EMPTY_SLOT, EMPTY_SLOT)
    )
    init_safe = [use_fast and p.a_id != p.b_id]
    first_tile_seen = [False]
    rkey_a = plan.state.resolve_reuse_key(memo.value.key_a)
    rkey_b = Slot.of(plan.state.resolve_reuse_key(memo.value.key_b.value)) if memo.value.key_b.present else EMPTY_SLOT

    def init_check(a_recs: list[_AccessRecord], b_recs: list[_AccessRecord]) -> None:
        _check_init_order_safe(init_safe, first_tile_seen, plan.state, die, rkey_a, rkey_b, a_recs, b_recs)

    compiled_waves: list[tuple[_CohortWaveSpec, ...]] = []
    tail_waves: list[tuple[_CohortWaveSpec, ...]] = []
    streamk_partials: tuple[_StreamkPartialCohortSpec, ...] = ()
    streamk_partial_count: Slot[int] = EMPTY_SLOT
    reduce_tasks: tuple[_SplitkReduceSpec, ...] = ()
    has_cross_core_flag = False
    total_stages, plan.launches = _LAUNCH_STAGES, 1
    owner_cohort_id: dict[int, int] = {}
    core_tile_counts: Counter[int] = Counter()
    next_cohort_id = 1
    wave_micros = 0
    is_mutex = spec.dispatch_policy == "MmadPingpongMutex"
    has_ctx = resolved_context is not None

    class _WaveTile:
        __slots__ = ("row", "col", "m", "n", "owner")

        def __init__(self, row: int, col: int, m: int, n: int, owner: int) -> None:
            self.row = row
            self.col = col
            self.m = m
            self.n = n
            self.owner = owner

    gm_blocks = ceil_div(p.m, low.tm)
    gn_blocks = ceil_div(p.n, low.tn)
    sw_dir = spec.swizzle_direction
    sw_off = spec.swizzle_offset
    use_inline_tiles = (
        sw_dir in {"Zn", "Nz"} and sw_off >= 1 and not is_mutex
        and spec.scheduler == "dataparallel"
    )
    major_dim, minor_dim = (gm_blocks, gn_blocks) if sw_dir == "Zn" else (gn_blocks, gm_blocks)
    band_span = sw_off * minor_dim
    total_grid = gm_blocks * gn_blocks

    def _lower_normal_range(start: int, stop: int, dest: list[tuple[_CohortWaveSpec, ...]]) -> None:
        nonlocal total_stages, next_cohort_id, wave_micros
        tm_v, tn_v, pm_v, pn_v = low.tm, low.tn, p.m, p.n
        is_zn = sw_dir == "Zn"
        for first in range(start, stop, cores):
            end_i = min(first + cores, stop)
            if use_inline_tiles:
                t_list = []
                for idx in range(first, end_i):
                    band, inner = divmod(idx % total_grid, band_span)
                    width = sw_off if (major_dim - band * sw_off) >= sw_off else (major_dim - band * sw_off)
                    orth, strip = divmod(inner, width)
                    if band & 1:
                        orth = minor_dim - 1 - orth
                    along = band * sw_off + strip
                    mi, ni = (along, orth) if is_zn else (orth, along)
                    row, col = mi * tm_v, ni * tn_v
                    t_list.append(_WaveTile(
                        row, col,
                        tm_v if (pm_v - row) >= tm_v else (pm_v - row),
                        tn_v if (pn_v - col) >= tn_v else (pn_v - col),
                        idx % cores,
                    ))
                tiles: tuple[_TileCoordinates, ...] = tuple(t_list)
            else:
                tiles = tuple(low.tile(i) for i in range(first, end_i))
            if is_mutex:
                for tile in tiles:
                    core_tile_counts[tile.owner] += 1
            wave_specs, wave_stages, next_cohort_id, wave_micros = _lower_periodic_wave(
                tiles, spec, p, datapath, low, plan, admit,
                resource_work, cube_dt, die, has_ctx,
                owner_cohort_id, next_cohort_id, memo,
                fast_admit_slot=Slot.of(fast_admit_rect) if fast_admit_rect is not None else EMPTY_SLOT,
                init_check_slot=Slot.of(init_check) if use_fast else EMPTY_SLOT,
                bulk_ctx=bulk_ctx, fast_admit_output=fast_admit_output,
            )
            dest.append(wave_specs)
            if not is_mutex:
                total_stages += wave_stages

    if partition is not None and partition.b_sk:
        final = max(0, partition.b_norm - cores)
        _lower_normal_range(0, final, compiled_waves)
        streamk_partials, parts, part_stages = _lower_streamk_partials(
            partition, spec, p, datapath, low, plan, admit, resource_work,
            cube_dt, die, has_ctx, owner_cohort_id, memo, Slot.of(fast_admit_rect) if fast_admit_rect is not None else EMPTY_SLOT,
            init_check_slot=Slot.of(init_check) if use_fast else EMPTY_SLOT,
        )
        streamk_partial_count = Slot.of(partition.partial_count)
        has_cross_core_flag = True
        total_stages += part_stages + _FLAG_STAGE_COUNT
        reduce_tasks, red_stages = _lower_reduce_tasks(parts, spec, p, plan, admit, resource_work, die, memo)
        total_stages += red_stages
        owner_cohort_id.clear()
        _lower_normal_range(final, partition.b_norm, tail_waves)
    elif spec.scheduler == "multi_core_splitk":
        sk_waves, parts_sk, sk_stages, next_cohort_id = _lower_splitk_waves(
            blocks, cores, spec, p, datapath, low, plan, admit, resource_work,
            cube_dt, die, has_ctx, owner_cohort_id, next_cohort_id, memo,
            Slot.of(fast_admit_rect) if fast_admit_rect is not None else EMPTY_SLOT, init_check_slot=Slot.of(init_check) if use_fast else EMPTY_SLOT,
        )
        compiled_waves.extend(sk_waves)
        has_cross_core_flag = True
        total_stages += sk_stages + _FLAG_STAGE_COUNT
        reduce_tasks, red_stages = _lower_reduce_tasks(parts_sk, spec, p, plan, admit, resource_work, die, memo)
        total_stages += red_stages
    else:
        _lower_normal_range(0, blocks, compiled_waves)
        if is_mutex:
            total_stages += _exact_mutex_stage_count(spec, core_tile_counts, low.gk, wave_micros, has_ctx)

    if flush_service is not None:
        flush_service()
    l1m, l1n, l1k = spec.l1_tile_shape
    l0m, l0n, l0k = spec.l0_tile_shape
    slot_sizes = (
        packed_bytes(l1m * l1k, spec.dtype_a) + _scale(spec, l1m * l1k, l1=True),
        packed_bytes(l1n * l1k, _compute_b(spec)) + _scale(spec, l1n * l1k, l1=True),
        packed_bytes(l0m * l0k, spec.dtype_a) + _scale(spec, l0m * l0k),
        packed_bytes(l0n * l0k, _compute_b(spec)) + _scale(spec, l0n * l0k),
        packed_bytes(l0m * l0n, spec.dtype_acc),
    )
    rid = region_id or spec.template_id
    semantic = (SemanticWorkItem(
        rid + ":matrix", "matrix_mac", parse_dtype_code(cube_dt), _OPERAND_PAIR_COUNT * p.m * p.n * p.k,
        eligible_matrix_engines(p, datapath), (spec.scheduler,), die=die,
    ),)
    summary = FusedRegionSummary(
        tier="K2",
        region_id=rid,
        op_ids=(rid,),
        semantic_work=semantic,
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
    program = _PeriodicCatlassProgram(
        spec, p, datapath, context, die, Slot.of(plan.hbm_bus) if plan.hbm_bus is not None else EMPTY_SLOT, tuple(compiled_waves), slot_sizes,
        plan.burst_rules, summary, tuple(sorted(resource_work.items())), saved_initial,
        streamk_partials=streamk_partials,
        streamk_partial_count=streamk_partial_count,
        reduce_tasks=reduce_tasks,
        tail_waves=tuple(tail_waves),
        has_cross_core_flag=has_cross_core_flag,
        init_order_invariant=init_safe[0],
        knee_curve=plan.state._knee_curves_by_die.get(die, ()),
        granule_bytes=plan.state._granule_by_die.get(die, plan.state.granule_bytes),
        mem_access_die=die_mem_access,
        live_state=Slot.of(plan.live_state) if plan.live_state is not None else EMPTY_SLOT,
        reuse_counts=reuse_counts,
        tile_solution=Slot.of(solution),
    )
    return TemplateLoweringResult(program, summary, total_stages)
