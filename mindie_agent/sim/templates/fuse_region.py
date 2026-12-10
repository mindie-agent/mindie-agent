# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compile physically admitted tile-pipeline regions onto the simulator engine.

[Role] Check region legality, resolve routes, solve liveness and emit work.
[Invariants] Physical pool owners, directional placement, and byte ledgers agree.
[Timeouts & Locks] Finite caller-declared schedules. No locks or remote calls.
[Side-Effect Policy] Lowering uses a private admission snapshot. Execution may
  update an explicitly supplied live admission view.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from fractions import Fraction
from itertools import combinations, pairwise
from math import ceil, fsum, isfinite, isnan, nan
from types import MappingProxyType, SimpleNamespace
from typing import TYPE_CHECKING, Literal, Never, Protocol, Self, TypedDict, TypeVar

from mindie_agent.sim.ir.bindings import (
    DispatchEnvelopeSpec,
    TileLangCalibrationBinding,
)
from mindie_agent.sim.ir.domain_types import dtype_flop_entries
from mindie_agent.sim.ir.leaf_program import (
    DirectionalHbmAccess,
    LeafExecutionProgram,
    LeafStageSpec,
    TileWaveSpec,
    WavePhaseSpec,
)
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry
from mindie_agent.sim.ir.total_values import (
    EMPTY_SLOT,
    JsonObject,
    LookupResult,
    Slot,
)
from mindie_agent.sim.prediction.program.pipeline import PipelineProgram
from mindie_agent.sim.prediction.program.pipeline import SerialRegionProgram as SerialRegionProgram
from mindie_agent.sim.prediction.program.stages import KernelProgram, Stage
from mindie_agent.sim.prediction.runtime.engine import Engine
from mindie_agent.sim.prediction.runtime.engine_types import Allocation, Event, Resource
from mindie_agent.sim.prediction.runtime.l2_residency import (
    AdmissionMemoryView,
    _access_plan,
    _ResidentL2Entry,
    bind_memory_access,
    cache_policy_for_arch,
)
from mindie_agent.sim.prediction.runtime.memory_physics import (
    BINARY64_EXACT_INT_LIMIT,
    DEFAULT_SECTOR_BYTES,
    AddressRun,
    AddressRunPlan,
    BoundAccess,
    BurstTurnRule,
    ByteLedger,
    ConstraintTerm,
    CounterTerm,
    HbmBusSpec,
    MemoryAccessPattern,
    ReuseKey,
    SectorCoverage,
    VisibilityContract,
    _merge_byte_intervals,
)
from mindie_agent.sim.prediction.runtime.ring_buffer import RingBuffer, lower_generation
from mindie_agent.sim.prediction.runtime.stage import ProgramRuntime, StageAnnotations, _StageValue
from mindie_agent.sim.prediction.runtime.tile_solver import (
    AlgorithmKind,
    LiveBufferSpec,
    TileCandidate,
    TileInfeasibleError,
    TilePipelineSpec,
    TileShape,
    TileSolution,
    solve,
)
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError, _positive_float
from mindie_agent.sim.schema.datapath import (
    DatapathCapabilitySpec,
    KernelBufferUse,
    RoutePlan,
    datapath_for_die,
    ub_peer_edges_for_rank,
)
from mindie_agent.sim.schema.device_input import MemoryAccessSpec, TransferChannels
from mindie_agent.sim.schema.hardware import NATIVE_WORK_UNITS, Device, Hardware, PhysicalRankMap
from mindie_agent.sim.schema.hardware_links import GBPS_TO_BYTES_PER_MS, Link, RailId
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.operators import OpSpec, Work
from mindie_agent.sim.schema.parallel import expert_tp_groups, local_tp_groups

from .contracts import (
    FP32_BYTES,
    TILELANG_BACKENDS,
    BindingState,
    CatlassKernelSpec,
    DslKernelSpec,
    EdgeRouteBinding,
    FormulaKernelEvaluation,
    FormulaKernelSpec,
    FusedRegionDelivery,
    FusedRegionSummary,
    FuseRegionBackend,
    FuseRegionSpec,
    MegaKernelFeasibilityProof,
    PipeStageSpec,
    SemanticWorkItem,
    TemplateLoweringResult,
    TensorRangeObligation,
    TileLangApiTier,
    TileLangCubeEpilogue,
    TileLangDispatchMode,
    TileLangDmaPattern,
    TileLangLoweringProfile,
    _derive_pipe_stages_from_equations,
    _derive_pipe_stages_from_ops,
    _external_reads,
    _infer_op_symbolic_kind,
    _logical_obligation,
    _obligation_runs,
    _op_port_edge_bytes,
    _ProducedRuns,
    _record_produced,
    _region_order,
    _resolve_op_input_dtype,
    _resolve_op_output_dtype,
    _run_end,
    _split_entry_residency,
    _topological,
    _union_obligations,
    ceil_div,
    formula_elem_bytes,
)
from .fuse_region_live import (
    _AccessLifetime,
    _BoundTemplateProgram,
    _LiveAccess,
    _rational_service,
    _ReuseLifetimes,
)
from .tile_geometry import (
    ring_credit as ring_credit,
)
from .tile_geometry import (
    solve_template_tile as solve_template_tile,
)
from .tile_geometry import (
    validate_live_buffer_owners as validate_live_buffer_owners,
)

_VECTOR_PIPES = frozenset({"vector", "vec_alu", "vec_sfu", "vec_reduce", "aiv_simt", "sort_topk"})
_AIC_RESOURCES = frozenset({"cube", "fixpipe", "mte2_aic", "mte1"})
_AIV_RESOURCES = _VECTOR_PIPES | {"mte2_aiv", "mte3"}
_VALID_FUSE_BACKENDS = frozenset({"catlass_evg", "dsl_mix", "dsl_vec", "tla_simt", *TILELANG_BACKENDS})
_TILELANG_EXP_MODES = frozenset({"ub_exp", "sfu_exp", "reg_exp", "exp"})
_SEMANTIC_VECTOR_KINDS = frozenset({"vector_alu", "vector_sfu", "vector_reduce"})
_DEFAULT_TILELANG_DMA_STAGES = 2
_OPS_PER_MS_PER_GOP = 1_000_000.0
_COMPACT_MIN_TILES = 2
_RING_STAGES_PER_GENERATION = 4
_DEFAULT_TILE_SHAPE = TileShape(1, 1, 1)


_NO_DEPENDENCIES: tuple[str, ...] = tuple()
_EMPTY_MAPPING: Mapping[str, Never] = MappingProxyType({})
_RouteTiles = Mapping[str, int | tuple[int, ...]]
_AliasViews = Mapping[str, tuple[str, int, int]]
_RouteEntry = tuple[int, EdgeRouteBinding, int, tuple[int, int], Slot[RoutePlan]]
_CopyPipe = Literal["mte2_aic", "mte2_aiv", "mte3", "fixpipe"]
_AccessDirection = Literal["read", "write"]
_OwnerAxis = Literal["aic", "aiv"]
_CompactRowAccess = tuple[int, TensorRangeObligation, _CopyPipe, int, tuple[AddressRun, ...]]
_CompactRegionPlan = tuple[tuple[_RouteEntry, ...], dict[str, list[_CompactRowAccess]], dict[str, list[_CompactRowAccess]]]


class TileLangCalibrationSource(Protocol):
    """Calibration access supplied by the calling layer."""

    def is_nominal_sku(self, sku: str) -> bool: ...
    def load(self, arch: str) -> TileLangCalibrationBinding: ...
    def lookup(self, arch: str) -> LookupResult[TileLangCalibrationBinding]: ...


class FormulaRateOverlay(Protocol):
    """Calibrated rates consumed by the formula engine."""

    @property
    def rates(self) -> tuple[tuple[str, float], ...]: ...
    @property
    def compute_peaks(self) -> tuple[tuple[str, float], ...]: ...
    @property
    def hbm_read_bytes_per_s(self) -> Slot[float]: ...
    @property
    def hbm_write_bytes_per_s(self) -> Slot[float]: ...
    @property
    def hbm_rw_alpha(self) -> Slot[float]: ...
    @property
    def hbm_rw11_bytes_per_s(self) -> Slot[float]: ...
    @property
    def hbm_rw21_bytes_per_s(self) -> Slot[float]: ...


class FormulaCalibration(Protocol):
    """Dispatch and rates from a primitive table bound by the calling layer."""

    @property
    def sku(self) -> str: ...
    def dispatch(self, datapath: DatapathCapabilitySpec) -> Slot[DispatchEnvelopeSpec]: ...
    def rates(self, datapath: DatapathCapabilitySpec, *, sku: str) -> FormulaRateOverlay: ...


@dataclass(frozen=True, slots=True)
class _NominalTileLangProfile(TileLangLoweringProfile):
    calibrated: Literal[False] = False


def resolve_tilelang_profile(
    datapath: DatapathCapabilitySpec,
    *,
    calibration_source: TileLangCalibrationSource,
    backend: str = "TileLang",
    uses_simt: bool = False,
    stages: int = _DEFAULT_TILELANG_DMA_STAGES,
    dma_pattern: TileLangDmaPattern = "rw11",
    dispatch_mode: TileLangDispatchMode = "aclgraph",
    vector_mode: str = "",
    cube_epilogue: TileLangCubeEpilogue = "fixpipe",
    blockscaled: bool = False,
    hf32: bool = False,
    calibration: Slot[TileLangCalibrationBinding] = EMPTY_SLOT,
    sku: str = "",
) -> tuple[TileLangLoweringProfile, Slot[TileLangCalibrationBinding]]:
    """Resolve TileLang lowering from measured data or the declared SKU geometry."""
    if backend not in TILELANG_BACKENDS:
        raise ModelingError(f"tilelang_backend_invalid:{backend}")
    if backend == "tilelang_simd" and uses_simt:
        raise ModelingError("tilelang_simd_incompatible_with_uses_simt")
    eff_simt = True if backend == "tilelang_simt" else (False if backend == "tilelang_simd" else bool(uses_simt))
    api_tier: TileLangApiTier = "tilelang_simt" if eff_simt else "tilelang_simd"
    if dispatch_mode not in ("aclgraph", "eager_prealloc", "eager_callee_alloc"):
        raise ModelingError(f"tilelang_dispatch_mode_invalid:{dispatch_mode}")
    if dma_pattern not in ("rw11", "rw21"):
        raise ModelingError(f"tilelang_dma_pattern_invalid:{dma_pattern}")
    if cube_epilogue not in ("fixpipe", "dual_copy", "atomic_add"):
        raise ModelingError(f"tilelang_cube_epilogue_invalid:{cube_epilogue}")
    dp_ub = dict(datapath.buffers)["ub"] if any(pool == "ub" for pool, _ in datapath.buffers) else 0
    eff_vec_mode = vector_mode or ("ub_fma" if eff_simt else "ub_stream")
    if sku and calibration_source.is_nominal_sku(sku):
        if type(stages) is not int or stages < 1:
            raise ModelingError(f"tilelang_dma_stages_invalid:{stages}")
        stars = datapath.stars_spec.value if datapath.stars_spec.present else None
        carveout = datapath.simt_ub_carveout_bytes if eff_simt else 0
        return _NominalTileLangProfile(
            api_tier=api_tier, uses_simt=eff_simt, ub_ceiling_bytes=max(0, dp_ub - carveout),
            simd_ub_ceiling_bytes=dp_ub, pipelined_stages=stages,
            dma_pattern=dma_pattern, dma_attainment=1.0, dispatch_mode=dispatch_mode,
            dispatch_us=stars.issue_interval_us if stars is not None else 0.0,
            vector_mode=eff_vec_mode, vector_gops_per_aiv=0.0, cube_epilogue=cube_epilogue,
            blockscaled=bool(blockscaled), hf32=bool(hf32), calibration_sha256="",
        ), EMPTY_SLOT
    cal = calibration.value if calibration.present else calibration_source.load(str(datapath.arch_id))
    simd_ceiling = min(dp_ub, cal.simd_usable_ub_bytes) if dp_ub > 0 else 0
    if eff_simt:
        dp_simt_ub = max(0, simd_ceiling - int(datapath.simt_ub_carveout_bytes))
        ub_ceiling = min(dp_simt_ub, cal.simt_usable_ub_bytes)
    else:
        ub_ceiling = simd_ceiling
    profile = TileLangLoweringProfile(
        api_tier=api_tier,
        uses_simt=eff_simt,
        ub_ceiling_bytes=ub_ceiling,
        simd_ub_ceiling_bytes=simd_ceiling,
        pipelined_stages=int(stages),
        dma_pattern=dma_pattern,
        dma_attainment=cal.dma_attainment(int(stages), uses_simt=eff_simt, rw_pattern=dma_pattern),
        dispatch_mode=dispatch_mode,
        dispatch_us=cal.dispatch_floor_us(
            aclgraph_captured=(dispatch_mode == "aclgraph"),
            callee_alloc=(dispatch_mode == "eager_callee_alloc"),
        ),
        vector_mode=eff_vec_mode,
        vector_gops_per_aiv=cal.vector_gops_per_aiv(uses_simt=eff_simt, op_kind=eff_vec_mode),
        cube_epilogue=cube_epilogue,
        blockscaled=bool(blockscaled),
        hf32=bool(hf32),
        calibration_sha256=cal.envelope_sha256,
    )
    return profile, Slot.of(cal)


def ordered_stages(stages: Sequence[Stage]) -> tuple[Stage, ...]:
    by_name = {stage.name: stage for stage in stages}
    if len(by_name) != len(stages):
        raise ModelingError("template_stage_name_duplicate")
    if any(dep not in by_name for stage in stages for dep in stage.after):
        raise ModelingError("template_stage_dependency_unknown")
    order = _topological({stage.name: stage.after for stage in stages}, "template_stage_dependency_cycle")
    return tuple(by_name[name] for name in order)


class _RecipeContextLike(Protocol):
    """Physical resource bindings consumed by the template lowerers."""

    @property
    def template_op(self) -> OpSpec | None: ...
    @property
    def template_datapath(self) -> DatapathCapabilitySpec | None: ...

    @property
    def resource_names(self) -> Mapping[str, str]: ...
    @property
    def rates(self) -> Mapping[str, float]: ...
    @property
    def pool_names(self) -> Mapping[str, str]: ...
    @property
    def resource_units(self) -> Mapping[str, int]: ...
    @property
    def compute_peaks(self) -> Mapping[str, float]: ...
    @property
    def work_units(self) -> Mapping[str, str]: ...
    @property
    def primitive_sku(self) -> str: ...

    def working_set_sweep(self) -> Mapping[int | str, float]: ...

    def allocate(self, name: str, pool: str, size: float, units: Iterable[int]) -> Allocation: ...
    def owned(self, owner: int, owners: int, roles: Iterable[str]) -> dict[str, tuple[int, ...]]: ...
    def bind(self, work: Work) -> dict[str, float]: ...
    def physical_role(self, role: str) -> str: ...
    def service_rate(self, role: str) -> float | None: ...
    def _units_for(self, role: str, physical: str, default: int) -> int: ...
    def copy_rates(self, pipe: str, count: int, nominal: float) -> tuple[float, float]: ...
    def bind_access(
        self, pattern: MemoryAccessPattern, state: AdmissionMemoryView | None = None, *,
        hbm_bus: HbmBusSpec | None = None, burst_rules: Sequence[BurstTurnRule] | None = None,
        copy_hit_bytes_per_ms: float | None = None, copy_miss_bytes_per_ms: float | None = None,
        commit: bool = False,
    ) -> BoundAccess: ...


def bind_template_access_ledger(
    pattern: MemoryAccessPattern, ledger: ByteLedger, owner: int, context_slot: Slot[_RecipeContextLike], hbm_bus: Slot[HbmBusSpec],
    name: str, *, after: tuple[str, ...] = _NO_DEPENDENCIES, previous: tuple[str, ...] = _NO_DEPENDENCIES,
    acquire: tuple[Allocation, ...] = (), free: tuple[Allocation, ...] = (),
) -> Stage:
    """Bind a frozen byte ledger to the supplied resource rates."""
    context = context_slot.value if context_slot.present else None
    aligned = ledger.aligned_transfer_bytes
    if aligned == 0:
        return Stage(name, after=after, previous=previous, acquire=acquire, free=free)
    hit, miss = ledger.l2_hit_bytes, ledger.dram_miss_copy_bytes
    sectors, service = ledger.dram_sector_bytes, ledger.dram_bus_transaction_bytes
    if context is not None:
        pipe_role: str = pattern.pipe
        if pipe_role not in context.resource_names and pipe_role.startswith("mte2"):
            pipe_role = "mte2"
        if pipe_role not in context.resource_names:
            raise ModelingError(f"bind_access_pipe_missing:{pattern.pipe}")
        pipe_row = context.resource_names[pipe_role]
        pipe_units = context._units_for(pattern.pipe, pipe_row, context._units_for(pipe_role, pipe_row, 1))
        nom_pipe = float(context.rates[pipe_row]) / float(pipe_units)
        hit_rate, miss_rate = context.copy_rates(pattern.pipe, pipe_units, nom_pipe)
        datapath = context.template_datapath
        if datapath is not None and datapath.arch_id != "generic":
            cache_policy_for_arch(datapath.arch_id, pattern.cache_policy)
        l2_row = context.resource_names.get("l2", "l2")
        l2_rate = float(context.rates[l2_row]) if l2_row in context.rates else hit_rate
        if not hbm_bus.present:
            raise ModelingError("bind_access_hbm_rate_missing")
        bus = hbm_bus.value
    else:
        pipe_row, l2_row = pattern.pipe, "l2"
        nom_pipe = hit_rate = miss_rate = l2_rate = 1.0
        bus = HbmBusSpec(pattern.die, 1.0, 1.0, 0.0, row_r="hbm", row_w="hbm")

    constraints: list[ConstraintTerm] = []
    row_rates: dict[str, float] = {}
    pipe_ms = float(hit) / hit_rate + float(miss) / miss_rate
    if pipe_ms > 0.0:
        constraints.append(ConstraintTerm(pipe_row, pipe_ms))
        row_rates[pipe_row] = nom_pipe
    if hit > 0 and (context is None or l2_row in context.rates):
        constraints.append(ConstraintTerm(l2_row, float(hit) / l2_rate))
        row_rates[l2_row] = l2_rate
    deliveries: list[CounterTerm] = [CounterTerm(pipe_row, float(aligned))]
    if hit > 0:
        deliveries.append(CounterTerm(l2_row, float(hit)))
    if service > 0.0:
        term_r, term_w = bus.terms_for(pattern.direction, service)
        if term_r.ms_per_progress > 0.0:
            constraints.append(term_r)
        if term_w.ms_per_progress > 0.0:
            constraints.append(term_w)
        ctr_id = bus.ctr_r if pattern.direction == "read" else bus.ctr_w
        if sectors:
            deliveries.append(CounterTerm(ctr_id, float(sectors)))
    bound = BoundAccess(
        ledger=ledger, constraints=tuple(constraints), deliveries=tuple(deliveries),
        after=after, owner=owner, pipe_row_id=pipe_row, l2_row_id=l2_row, row_rates=row_rates,
    )
    stage = bound.to_stage(name, after=after)
    if previous or acquire or free:
        stage = replace(stage, previous=previous, acquire=acquire, free=free)
    return stage


def _scaled_copy_rates(context: _RecipeContextLike, pipe: str, attainment: float) -> tuple[Slot[float], Slot[float]]:
    if attainment >= 1.0:
        return EMPTY_SLOT, EMPTY_SLOT
    pipe_role = pipe
    if pipe_role not in context.resource_names and pipe_role.startswith("mte2"):
        pipe_role = "mte2"
    if pipe_role not in context.resource_names:
        return EMPTY_SLOT, EMPTY_SLOT
    pipe_row = context.resource_names[pipe_role]
    pipe_units = context._units_for(pipe, pipe_row, context._units_for(pipe_role, pipe_row, 1))
    pipe_rate = float(context.rates[pipe_row]) / float(pipe_units)
    hit_rate, miss_rate = context.copy_rates(pipe, pipe_units, pipe_rate)
    return Slot.of(hit_rate * attainment), Slot.of(miss_rate * attainment)


class Lowering:
    """Shared stage and byte ledger construction for the catalog lowerers."""

    def __init__(
        self, datapath: DatapathCapabilitySpec, *, context: Slot[_RecipeContextLike] = EMPTY_SLOT,
        memory_view: Slot[AdmissionMemoryView] = EMPTY_SLOT, die: int = 0,
        live_admission: bool = False,
        tilelang_profile: Slot[TileLangLoweringProfile] = EMPTY_SLOT,
        tilelang_calibration: Slot[TileLangCalibrationBinding] = EMPTY_SLOT,
    ) -> None:
        self.datapath = datapath
        self.context = context.value if context.present else None
        self.die = die
        self.tilelang_profile = tilelang_profile.value if tilelang_profile.present else None
        self.tilelang_calibration = tilelang_calibration.value if tilelang_calibration.present else None
        dma_eta = tilelang_profile.value.dma_attainment if tilelang_profile.present else 1.0
        memory = datapath.memory_access.value if datapath.memory_access.present else None
        self.state = deepcopy(memory_view.value) if memory_view.present else AdmissionMemoryView(
            {die: next((amount for pool, amount in datapath.buffers if pool == "l2"), 0)}, memory_access=Slot.of(memory) if memory is not None else EMPTY_SLOT,
            ws_sweep=context.value.working_set_sweep() if context.present else {},
        )
        bus_memory = self.state.memory_access
        self.hbm_bus = None
        if context.present and "hbm" in context.value.resource_names:
            hbm = context.value.resource_names["hbm"]
            rate = context.value.rates[hbm]
            self.hbm_bus = HbmBusSpec(
                die, min(rate, datapath.hbm_read_bytes_per_s.value_or(rate * 1000) / 1000) * dma_eta,
                min(rate, datapath.hbm_write_bytes_per_s.value_or(rate * 1000) / 1000) * dma_eta, datapath.hbm_rw_alpha,
                row_r=hbm + ":r", row_w=hbm + ":w",
                ctr_r=hbm + ":ctr_r", ctr_w=hbm + ":ctr_w",
                memory_access=bus_memory,
            )
        if live_admission and (self.hbm_bus is None or not memory_view.present):
            raise ModelingError("template_live_admission_requires_context_and_view")
        self.live_state = memory_view.value if live_admission else None
        self.state.drain_writebacks(die)
        self.stages: list[Stage] = []
        self.accesses: dict[str, MemoryAccessPattern] = {}
        self.obligations: dict[str, TensorRangeObligation] = {}
        self.cube: Counter[str] = Counter()
        self.vector: defaultdict[str, float] = defaultdict(int)
        self.reads: list[TensorRangeObligation] = []
        self.writes: list[TensorRangeObligation] = []
        self.logical = self.copied = self.sectors = self.hits = self.misses = 0
        self.service = Fraction()
        self.metadata_ms = Fraction()
        self.launches = 0
        self.l2_reservation: Slot[tuple[int, int, int]] = EMPTY_SLOT
        self.sector = memory.sector_bytes if memory is not None else DEFAULT_SECTOR_BYTES
        self.burst_rules = tuple(
            BurstTurnRule(0, EMPTY_SLOT, rule.min_stride_bytes, rule.max_stride_bytes,
                          rule.penalty_bytes, rule.evidence_id)
            for rule in memory.burst_turn_penalty
        ) if memory is not None else ()

    def add(self, stage: Stage) -> str:
        self.stages.append(stage)
        return stage.name

    def launch(self, name: str = "launch", *, after: Sequence[str] = ()) -> str:
        nominal = isinstance(self.tilelang_profile, _NominalTileLangProfile)
        if self.tilelang_profile is not None and not nominal:
            latency = self.tilelang_profile.dispatch_us / 1000.0
            meta = {
                "stars_launch": True,
                "tilelang_api_tier": self.tilelang_profile.api_tier,
                "tilelang_dispatch_mode": self.tilelang_profile.dispatch_mode,
                "tilelang_dispatch_us": self.tilelang_profile.dispatch_us,
            }
            self.launches += 1
            return self.add(Stage(name, after=tuple(after), latency=latency, metadata=meta))
        stars = self.datapath.stars_spec.value if self.datapath.stars_spec.present else None
        latency = 0
        if stars is not None:
            latency = (stars.issue_interval_us + (0 if self.launches else stars.first_issue_us)) / 1000
        self.launches += 1
        fields = {"stars_launch": True, "calibrated": False} if nominal else {"stars_launch": True}
        return self.add(Stage(name, after=tuple(after), latency=latency, metadata=fields))

    def metadata(self, ms: float, *, after: Sequence[str] = ()) -> str:
        self.metadata_ms = Fraction(str(ms))
        if self.metadata_ms < 0:
            raise ModelingError("template_metadata_latency_negative")
        declaration = {"aicpu_metadata": True}
        return self.add(Stage("aicpu_metadata", after=tuple(after), latency=float(self.metadata_ms),
                              metadata=declaration))

    def binding_role(self, role: str) -> str:
        if (self.context is not None and role in _VECTOR_PIPES - {"vector"}
                and self.context.service_rate(role) is None and role not in self.context.resource_names):
            return "vector"
        return role

    def work(
        self, name: str, role: str, amount: float, *, after: Sequence[str] = (), owner: int = 0, dtype: str = "",
        metadata: Mapping[str, _StageValue] = _EMPTY_MAPPING,
    ) -> str:
        if amount < 0:
            raise ModelingError(f"template_stage_negative_work:{name}")
        if role == "cube":
            if int(amount) != amount:
                raise ModelingError(f"template_cube_work_requires_integer_flops:{name}")
            self.cube[dtype] += int(amount)
            physical = Work(matrix={dtype: amount})
        else:
            if role in _VECTOR_PIPES:
                self.vector[role] += amount
            physical = Work(resources={role: amount})
        if self.context is not None:
            role_for_binding = self.binding_role(role)
            if role_for_binding != role:
                physical = Work(resources={role_for_binding: amount})
            work = self.context.bind(physical)
            axis_count = self.datapath.aic_count if role in _AIC_RESOURCES else self.datapath.aiv_count
            placement = self.context.owned(owner, axis_count, (role_for_binding,)) if work else {}
            placement = {key: ids for key, ids in placement.items() if key in work}
        else:
            work = {role: amount} if amount else {}
            placement = {role: (owner,)} if work else {}
        return self.add(Stage(name, work, after=tuple(after), placement=placement, metadata=metadata))

    def add_ring(self, ring: RingBuffer, *, after: Sequence[str] = ()) -> None:
        """Attach slot grants to the issuing tile and map their physical pool."""
        for stage in ring.to_stages():
            if stage.acquire or stage.free:
                acquire, free = stage.acquire, stage.free
                if self.context is not None:
                    acquire = tuple(self.context.allocate(a.name, a.pool, a.size, a.units) for a in acquire)
                    free = tuple(self.context.allocate(a.name, a.pool, a.size, a.units) for a in free)
                stage = replace(stage, acquire=acquire, free=free, after=stage.after or tuple(after))
            self.add(stage)

    def _account(self, ledger: ByteLedger, address_plan: AddressRunPlan, resident: SectorCoverage) -> None:
        self.logical += ledger.logical_tensor_bytes
        self.copied += ledger.aligned_transfer_bytes
        self.sectors += ledger.dram_sector_bytes
        self.hits += ledger.l2_hit_bytes
        self.misses += ledger.dram_miss_copy_bytes
        if ledger.dram_sector_bytes:
            has_knee = bool(self.state._knee_curves_by_die.get(self.die))
            if ledger.dram_bus_transaction_bytes == ledger.dram_sector_bytes:
                self.service += ledger.dram_sector_bytes
            elif self.burst_rules and not has_knee:
                resident = resident if ledger.l2_hit_bytes else SectorCoverage()
                self.service += _rational_service(address_plan, resident, self.burst_rules)
            else:
                self.service += Fraction(ledger.dram_bus_transaction_bytes)

    def _writebacks(self, name: str, after: tuple[str, ...]) -> tuple[str, ...]:
        evictions = self.state.drain_writebacks(self.die)
        if not evictions:
            return after
        amount = sum(item.bytes for item in evictions)
        self.sectors += amount
        self.service += amount
        if self.live_state is not None:
            return after
        if self.hbm_bus is not None:
            work = {term.row_id: term.ms_per_progress for term in self.hbm_bus.terms_for("write", amount)
                    if term.ms_per_progress}
        else:
            work = {"hbm": amount}
        deliveries = ((self.hbm_bus.ctr_w, amount),) if self.hbm_bus is not None else ()
        return (self.add(Stage(f"{name}:dirty_writeback", work, after=after, coupled=len(work) > 1,
                               deliveries=deliveries)),)

    def _access_state(self) -> AdmissionMemoryView:
        return self.state

    def access(
        self, name: str, tensor: str, amount: int, *, direction: _AccessDirection = "read", pipe: _CopyPipe = "mte2_aiv",
        after: Sequence[str] = (), owner: int = 0, offset: int = 0, runs: Slot[Sequence[AddressRun]] = EMPTY_SLOT,
        version: Slot[int] = EMPTY_SLOT, private: bool = False,
        bypass: bool = False, working_set: Slot[int] = EMPTY_SLOT, obligation: bool = True,
    ) -> str:
        if not amount:
            return self.add(Stage(name, after=tuple(after)))
        tensor_version = version.value_or(0 if private or direction == "read" else 1)
        key = None if bypass else ReuseKey(self.die, tensor, tensor_version, reuse_stream=f"{tensor}:{tensor_version}")
        visibility = VisibilityContract(
            scope="die" if private else "device",
            live_out=direction == "write" and not private, private_workspace=private,
        )
        address_runs = tuple(runs.value) if runs.present else (AddressRun(offset, 1, amount, amount),)
        state = self._access_state()
        plan = _access_plan(AddressRunPlan(address_runs, sector_bytes=Slot.of(self.sector)), state.memory_access)
        pattern = MemoryAccessPattern(
            tensor, tensor_version, self.die, owner, direction, pipe, amount, plan, Slot.of(key) if key is not None else EMPTY_SLOT,
            Slot.of(working_set.value) if working_set.present else EMPTY_SLOT, visibility,
        )
        self.accesses[name] = pattern
        if not private and obligation and (entry := _logical_obligation(pattern)).found:
            self.obligations[name] = entry.value
            if direction == "read":
                if key is not None:
                    pattern = replace(pattern, reuse_key=Slot.of(state.resolve_reuse_key(key)))
                resident = state.resident_coverage_for(pattern, Slot.of(plan.aligned_copy_bytes()))
                self.reads.extend(_split_entry_residency(entry.value, resident))
            else:
                self.writes.append(entry.value)
        return self.add(Stage(name, after=tuple(after)))

    def _bind_access(self, placeholder: Stage, declared: MemoryAccessPattern, lifetimes: _AccessLifetime) -> Stage:
        name, after = placeholder.name, placeholder.after
        pattern = lifetimes.resolve(declared)
        plan = pattern.runs
        dma_eta = self.tilelang_profile.dma_attainment if self.tilelang_profile is not None else 1.0
        if self.context is not None:
            copy_hit, copy_miss = _scaled_copy_rates(self.context, pattern.pipe, dma_eta)
            bound = self.context.bind_access(
                pattern, self.state, hbm_bus=self.hbm_bus, burst_rules=self.burst_rules,
                copy_hit_bytes_per_ms=copy_hit.value if copy_hit.present else None, copy_miss_bytes_per_ms=copy_miss.value if copy_miss.present else None, commit=True,
            )
            stage = bound.to_stage(name, after=after)
            if bound.l2_row_id not in self.context.rates and bound.l2_row_id in stage.work:
                stage = replace(stage, work={role: value for role, value in stage.work.items() if role != bound.l2_row_id})
            if self.live_state is not None:
                obligation = Slot.of(self.obligations[name]) if name in self.obligations else EMPTY_SLOT
                stage = Stage(name, after=after, program=Slot.of(_LiveAccess(
                    bound, self.live_state, declared, obligation, self.burst_rules,
                )))
        else:
            # Unit-rate normalization recovers native byte work independently
            # of hardware service rates. An Engine supplies real rates later.
            bus = HbmBusSpec(self.die, dma_eta, dma_eta, 0, row_r="hbm", row_w="hbm",
                             memory_access=self.state.memory_access)
            bound = bind_memory_access(
                pattern, Slot.of(self.state), hbm_bus=bus, copy_hit_bytes_per_ms=dma_eta,
                copy_miss_bytes_per_ms=dma_eta, l2_bytes_per_ms=1, pipe_row_id=pattern.pipe,
                l2_row_id="l2", burst_rules=self.burst_rules, commit=True,
            )
            stage = bound.to_stage(name, after=after)
        if self.tilelang_profile is not None:
            fields = _stage_fields(stage)
            fields.update(
                tilelang_api_tier=self.tilelang_profile.api_tier,
                tilelang_dma_attainment=dma_eta,
                tilelang_stages=self.tilelang_profile.pipelined_stages,
            )
            stage = replace(stage, metadata=StageAnnotations.snapshot(stage.name, fields))
        resident = (
            self.state._last_prior_coverage
            if (bound.ledger.l2_hit_bytes and bound.ledger.dram_sector_bytes)
            else SectorCoverage()
        )
        self._account(bound.ledger, plan, resident)
        if declared.reuse_key.present:
            lifetimes.complete(declared.reuse_key.value)
        return replace(stage, after=self._writebacks(name, stage.after))

    def result(
        self, tier: Literal["K1", "K2", "K3"], region_id: str, op_ids: Sequence[str],
        spec: CatlassKernelSpec | DslKernelSpec | FuseRegionSpec, semantic: Sequence[SemanticWorkItem],
        solution: TileSolution, *, launches: int = 1, comm: Sequence[tuple[str, int]] = (),
    ) -> TemplateLoweringResult:
        stages = ordered_stages(self.stages)
        if self.accesses:
            lifetimes = _ReuseLifetimes(self.state, self.accesses.values())
            self.stages = []
            for stage in stages:
                pattern = self.accesses.pop(stage.name, None)
                self.add(self._bind_access(stage, pattern, lifetimes) if pattern is not None else stage)
            stages = ordered_stages(self.stages)
        summary = FusedRegionSummary(
            tier=tier,
            region_id=region_id,
            op_ids=tuple(op_ids),
            semantic_work=tuple(replace(item, die=self.die) for item in semantic),
            issued_cube_flops_by_dtype=tuple(sorted(self.cube.items())),
            vector_ops_by_pipe=tuple(sorted(self.vector.items())),
            comm_wire_bytes_by_link=tuple(comm),
            stars_launch_count=launches,
            aicpu_metadata_ms=self.metadata_ms,
            sram_peaks_bytes=tuple((peak.pool, peak.peak_bytes) for peak in solution.pool_peaks),
            spec=Slot.of(spec),
            feasibility=spec.feasibility if isinstance(spec, FuseRegionSpec) else EMPTY_SLOT,
            delivery=FusedRegionDelivery(
                read_obligations=_union_obligations(self.reads),
                write_obligations=_union_obligations(self.writes),
                logical_transfer_bytes=self.logical,
                issued_copy_bytes=self.copied,
                dram_sector_bytes=self.sectors,
                turnaround_service_bytes=self.service,
                realized_l2_hit_bytes=self.hits,
                realized_hbm_delivered_bytes=EMPTY_SLOT if self.live_state is not None else Slot.of(float(self.sectors)),
                realized_l2_miss_bytes=self.misses,
                dram_bus_service_bytes=EMPTY_SLOT if self.live_state is not None else Slot.of(float(self.service)),
            ),
        )
        program = (
            _BoundTemplateProgram(
                stages, hbm_bus=self.hbm_bus,
                live_state=Slot.of(self.live_state) if self.live_state is not None else EMPTY_SLOT,
                l2_reservation=self.l2_reservation,
                summary=summary,
            )
            if self.hbm_bus is not None else KernelProgram(stages)
        )
        return TemplateLoweringResult(program, summary, len(stages))


def _route_edge(
    datapath: DatapathCapabilitySpec, edge: EdgeRouteBinding, owners: tuple[int, int],
    tile: int | tuple[int, ...], explicit_bytes: int, *, ub_limit: Slot[int] = EMPTY_SLOT,
) -> Slot[RoutePlan]:
    source, dest = owners
    counts = {"aic": datapath.aic_count, "aiv": datapath.aiv_count}
    if not (0 <= source < counts[edge.src_owner_axis] and 0 <= dest < counts[edge.dst_owner_axis]):
        raise ModelingError(f"fuse_region_owner_out_of_range:{edge.view_id}")
    if edge.route_kind == "gm_spill":
        source_pool = "l0c" if edge.src_owner_axis == "aic" else "ub"
        dest_pool = "l1" if edge.dst_owner_axis == "aic" else "ub"
        datapath.route(source_pool, "gm", edge.representation, Slot.of(source))
        datapath.route("gm", dest_pool, edge.representation, Slot.of(dest))
        return EMPTY_SLOT
    src, dst = edge.route_kind.split("->")
    axes = {"l0c": "aic", "l1": "aic", "ub": "aiv"}
    if (edge.src_owner_axis, edge.dst_owner_axis) != (axes[src], axes[dst]):
        raise ModelingError(f"fuse_region_route_owner_axis_mismatch:{edge.view_id}")
    if src == "l0c" and dst == "l1" and source != dest:
        raise ModelingError(f"fuse_region_private_l1_unreachable:{edge.view_id}")
    if src == dst == "ub" and source == dest:
        # A same-owner UB view is an alias, not a physical inter-owner transfer.
        eff_ub_limit = min(datapath.usable_bytes("ub"), ub_limit.value) if ub_limit.present else datapath.usable_bytes("ub")
        if explicit_bytes > eff_ub_limit:
            raise ModelingError(f"fuse_region_ub_alias_too_large:{edge.view_id}")
        return EMPTY_SLOT
    if src == dst == "ub" and (source, dest) not in datapath.ub_peer_edges:
        raise ModelingError(f"fuse_region_ub_peer_unreachable:{edge.view_id}")
    if edge.src_owner_axis != edge.dst_owner_axis:
        aic, aiv = (source, dest) if edge.src_owner_axis == "aic" else (dest, source)
        if not any(source == aic and aiv in destinations for source, destinations in datapath.aic_aiv_pairs):
            raise ModelingError(f"fuse_region_owner_pair_unreachable:{edge.view_id}")
    return Slot.of(datapath.route(src, dst, edge.representation, Slot.of(owners), Slot.of(tile)))


def _validate_coupling(stage: Stage, units: Mapping[str, int]) -> None:
    if not stage.coupled:
        return
    active = [(len(stage.placement.get(role, range(units[role]))), units[role])
              for role, demand in stage.work.items() if demand and role in units]
    if active:
        count, total = active[0]
        if any(owners * total != count * size for owners, size in active):
            raise ModelingError(f"fuse_region_coupled_placement_not_proportional:{stage.name}")


def _barrier_storage(routed: Sequence[_RouteEntry], op_stages: Mapping[str, Stage], context_slot: Slot[_RecipeContextLike]) -> tuple[dict[str, dict[str, Allocation]], set[tuple[str, str]]]:
    """Find source allocations that a full-barrier consumer would otherwise hold."""
    context = context_slot.value if context_slot.present else None
    releases: dict[str, dict[str, Allocation]] = {}
    moved: set[tuple[str, str]] = set()
    l0c = context.pool_names.get("l0c", "l0c") if context else "l0c"
    for _, edge, _, _, _ in routed:
        if edge.iter_kind != "full_barrier" or edge.src_owner_axis != "aic":
            continue
        acquired = {a.name for a in op_stages[edge.src_op].acquire if a.pool in {"l0c", l0c}}
        for allocation in op_stages[edge.dst_op].free:
            if allocation.name in acquired:
                releases.setdefault(edge.src_op, {})[allocation.name] = allocation
                moved.add((edge.dst_op, allocation.name))
    return releases, moved


def _route_publication(scope: str, i: int, edge: EdgeRouteBinding) -> str:
    return f"{scope}:edge:{i}" + (":write" if edge.route_kind == "gm_spill" else "")


def _aligned_buffer_bytes(buf: LiveBufferSpec) -> int:
    align = max(1, int(buf.alignment_bytes))
    return ceil_div(buf.bytes_per_owner, align) * align * buf.slots


def _routed_owner_buffers(
    backing_views: Mapping[tuple[str, int, str, _OwnerAxis, int], list[tuple[int, int, int]]],
    dest_by_owner: Mapping[tuple[str, _OwnerAxis, int], list[LiveBufferSpec]],
) -> tuple[LiveBufferSpec, ...]:
    """Union alias byte intervals per backing and pick the aligned worst-case owner per (pool, axis)."""
    by_pool_axis_owner: dict[tuple[str, _OwnerAxis, int], list[LiveBufferSpec]] = defaultdict(list)
    for (alloc_id, version, pool, axis, owner), entries in backing_views.items():
        max_slots = max(slots for _, _, slots in entries)
        layer_extents: list[int] = []
        for slot_idx in range(max_slots):
            intervals = [(lo, hi) for lo, hi, slots in entries if slots > slot_idx]
            merged = _merge_byte_intervals(intervals)
            layer_extents.append(sum(hi - lo for lo, hi in merged))
        if len(set(layer_extents)) == 1:
            by_pool_axis_owner[(pool, axis, owner)].append(LiveBufferSpec(
                f"producer:{alloc_id}:{version}", pool, layer_extents[0], 0, 1,
                owner_kind=axis, slots=max_slots,
            ))
        else:
            for slot_idx, extent in enumerate(layer_extents):
                by_pool_axis_owner[(pool, axis, owner)].append(LiveBufferSpec(
                    f"producer:{alloc_id}:{version}:s{slot_idx}", pool, extent, 0, 1,
                    owner_kind=axis, slots=1,
                ))
    for key, specs in dest_by_owner.items():
        by_pool_axis_owner[key].extend(specs)
    # Select the worst-case physical owner per (pool, axis) using aligned allocation footprints.
    by_pool_axis: dict[tuple[str, str], list[list[LiveBufferSpec]]] = defaultdict(list)
    for (pool, axis, _owner), specs in by_pool_axis_owner.items():
        by_pool_axis[(pool, axis)].append(specs)
    out: list[LiveBufferSpec] = []

    def allocation_bytes(buffers: list[LiveBufferSpec]) -> int:
        return sum(_aligned_buffer_bytes(buffer) for buffer in buffers)

    for owner_lists in by_pool_axis.values():
        worst = max(owner_lists, key=allocation_bytes)
        out.extend(worst)
    return tuple(out)


def _route_region_edges(
    datapath: DatapathCapabilitySpec, edges: Sequence[EdgeRouteBinding], edge_bytes: Mapping[str, int],
    edge_owners: Mapping[str, tuple[int, int]], route_tiles: _RouteTiles,
    buffers: tuple[LiveBufferSpec, ...], tile_count: int,
    *, ub_limit: Slot[int] = EMPTY_SLOT, alias_views: _AliasViews = _EMPTY_MAPPING,
) -> tuple[list[_RouteEntry], tuple[LiveBufferSpec, ...]]:
    routed = []
    backing_views: dict[tuple[str, int, str, _OwnerAxis, int], list[tuple[int, int, int]]] = defaultdict(list)
    dest_by_owner: dict[tuple[str, _OwnerAxis, int], list[LiveBufferSpec]] = defaultdict(list)
    views_map = alias_views or {}
    for idx, edge in enumerate(edges):
        if edge.view_id not in edge_bytes:
            raise ModelingError(f"fuse_region_edge_bytes_required:{edge.view_id}")
        size = edge_bytes[edge.view_id]
        if type(size) is not int or size <= 0:
            raise ModelingError(f"fuse_region_edge_bytes_required:{edge.view_id}")
        dest_pool = edge.route_kind.split("->")[-1]
        owners = (edge_owners or {}).get(edge.view_id, (0, 0))
        route = _route_edge(
            datapath, edge, owners, (route_tiles or {}).get(edge.view_id, size), size, ub_limit=ub_limit,
        )
        routed.append((idx, edge, size, owners, route))
        if route.present or edge.route_kind == "ub->ub":
            src_pool = edge.route_kind.split("->")[0]
            view = views_map.get(edge.view_id)
            if view is not None:
                alloc_id, lo, hi = view
                span = (int(lo), max(int(hi), int(lo) + size))
            else:
                alloc_id = f"{edge.src_op}:{edge.view_id}"
                span = (0, size)
            if route.present:
                needed_slots = 1
                dest_by_owner[(dest_pool, edge.dst_owner_axis, owners[1])].append(LiveBufferSpec(
                    f"edge:{idx}", dest_pool, size, 0, 1, owner_kind=edge.dst_owner_axis,
                    slots=tile_count if edge.iter_kind == "full_barrier" else edge.ring_depth,
                ))
            else:
                needed_slots = (
                    tile_count if edge.iter_kind == "full_barrier"
                    else max(1, min(tile_count, int(edge.ring_depth)))
                )
            key = (alloc_id, edge.producer_version, src_pool, edge.src_owner_axis, owners[0])
            backing_views[key].append((span[0], span[1], needed_slots))
    buffers += _routed_owner_buffers(backing_views, dest_by_owner)
    return routed, buffers


def _make_pass_rings(routed: Sequence[_RouteEntry], declarations: Mapping[str, Stage], *, pass_idx: int, die: int, context_slot: Slot[_RecipeContextLike]) -> dict[int, RingBuffer]:
    context = context_slot.value if context_slot.present else None
    prefix = "" if pass_idx == 0 else f"p{pass_idx}:"
    return {
        i: RingBuffer(
            die=die, owner=owners[-1], pool=edge.route_kind.split("->")[-1],
            allocation=f"{prefix}edge:{i}", depth=edge.ring_depth,
            slot_bytes=size if route.present and context is not None else 0,
        )
        for i, edge, size, owners, route in routed
        if edge.iter_kind != "full_barrier" and edge.src_op in declarations and edge.dst_op in declarations
    }


def _lower_region_passes(
    plan: Lowering, order: Sequence[str], parents: Mapping[str, set[str]], routed: Sequence[_RouteEntry], units: Mapping[str, int], op_stages: Mapping[str, Stage], second: Mapping[str, Stage], reads: Mapping[str, Sequence[TensorRangeObligation]], writes: Mapping[str, Sequence[TensorRangeObligation]],
    semantic_work: Sequence[SemanticWorkItem], initial: tuple[str, ...], *, region_id: str, tile_count: int, context_slot: Slot[_RecipeContextLike], die: int, launch: str,
) -> None:
    context = context_slot.value if context_slot.present else None
    passes = (op_stages, second) if second else (op_stages,)
    last_pass_for_op = {
        op: max(idx for idx, decls in enumerate(passes) if op in decls)
        for op in order
    }
    for pass_idx, declarations in enumerate(passes):
        pass_routed = tuple(
            item for item in routed
            if item[1].src_op in declarations and item[1].dst_op in declarations
        )
        res_names = context.resource_names if context else {}
        phys_vec = _VECTOR_PIPES | {res_names.get(p, p) for p in _VECTOR_PIPES}
        all_op_ids = frozenset(declarations)
        single_vec_op = sum(
            1 for st in declarations.values()
            if any(amt and role in phys_vec for role, amt in st.work.items())
        ) == 1
        releases, moved = _barrier_storage(pass_routed, declarations, context_slot)
        rings = _make_pass_rings(pass_routed, declarations, pass_idx=pass_idx, die=die, context_slot=context_slot)
        completions = []
        for tile in range(tile_count):
            scope = f"p{pass_idx}:t{tile}"

            def scoped(allocations: Iterable[Allocation], scope: str = scope) -> tuple[Allocation, ...]:
                pools = context.pool_names if context else {}
                return tuple(replace(a, name=f"{scope}:{a.name}", pool=pools.get(a.pool, a.pool))
                             for a in allocations)

            for source, allocations in releases.items():
                publications = tuple(_route_publication(scope, i, edge) for i, edge, _, _, _ in pass_routed
                                     if edge.src_op == source and edge.iter_kind != "chunk_carried")
                plan.add(Stage(f"{scope}:{source}:released", after=publications, free=scoped(allocations.values())))
            final_names = {op: f"{scope}:{op}:done" for op in declarations}
            for op in order:
                if op not in declarations:
                    continue
                stage = declarations[op]
                _validate_coupling(stage, units)
                after = [*initial, *(final_names[p] for p in sorted(parents[op] | set(stage.after)) if p in declarations)]
                for i, edge, size, owners, route in pass_routed:
                    if edge.dst_op != op:
                        continue
                    src_tile = tile - 1 if edge.iter_kind == "chunk_carried" else tile
                    if src_tile < 0:
                        continue
                    src = f"p{pass_idx}:t{src_tile}:{edge.src_op}:done"
                    generation = src_tile
                    credit: tuple[str, ...] = (ring_credit(rings[i], generation),) if i in rings else ()
                    name = f"{scope}:edge:{i}"
                    dependencies_for_route = (src, *credit)
                    if edge.route_kind == "gm_spill":
                        tensor = f"{region_id}:edge:{i}"
                        pipe: _CopyPipe = "fixpipe" if edge.src_owner_axis == "aic" else "mte3"
                        dep = plan.access(
                            name + ":write", tensor, size, direction="write", pipe=pipe,
                            after=dependencies_for_route, private=True, owner=owners[0],
                            offset=src_tile * size, version=Slot.of(pass_idx),
                        )
                    elif route.present:
                        owner = owners[0] if route.value.path.executor == edge.src_owner_axis else owners[1]
                        dep = plan.work(name, route.value.path.unit, size, after=dependencies_for_route, owner=owner)
                    else:
                        dep = plan.add(Stage(name, after=dependencies_for_route))
                    if edge.iter_kind == "full_barrier":
                        barrier_deps = tuple(
                            f"p{pass_idx}:t{t}:{edge.src_op}:released" if edge.src_op in releases
                            else _route_publication(f"p{pass_idx}:t{t}", i, edge) for t in range(tile_count)
                        )
                        dep = plan.add(Stage(name + ":barrier", after=barrier_deps))
                    if edge.route_kind == "gm_spill":
                        dep = plan.access(
                            name + ":read", tensor, size, pipe="mte2_aic" if edge.dst_owner_axis == "aic" else "mte2_aiv",
                            after=(dep,), private=True, owner=owners[1],
                            offset=src_tile * size, version=Slot.of(pass_idx),
                        )
                    if i in rings:
                        event = lower_generation(
                            rings[i], generation, "route", ("op",), producer_extra_after=(dep,),
                            consumer_extra_after={"op": (final_names[op],)},
                        )
                        dep = event.publish
                    after.append(dep)
                if pass_idx > 0:
                    for i, edge, size, owners, _ in routed:
                        if edge.dst_op != op or edge.src_op in declarations or edge.route_kind != "gm_spill":
                            continue
                        src_tile = tile - 1 if edge.iter_kind == "chunk_carried" else tile
                        if src_tile < 0:
                            continue
                        after.append(plan.access(
                            f"{scope}:edge:{i}:read", f"{region_id}:edge:{i}", size,
                            pipe="mte2_aic" if edge.dst_owner_axis == "aic" else "mte2_aiv", after=tuple(initial),
                            private=True, owner=owners[1], offset=src_tile * size, version=Slot.of(0),
                        ))
                raw_stage = stage
                for index, obligation in enumerate(reads.get(op, ())):
                    if obligation.initial_residency == "onchip_resident":
                        continue
                    after.extend(_obligation_access(
                        plan, scope, op, index, obligation, tile, tile_count, "read", tuple(after), stage=Slot.of(raw_stage),
                    ))
                stage = _bind_declared_work(
                    plan, stage, semantic_work, op_id=op,
                    all_op_ids=all_op_ids, single_vector_op=single_vec_op,
                )
                freed = tuple(a for a in stage.free if (op, a.name) not in moved)
                run = plan.add(replace(stage, name=f"{scope}:{op}", after=tuple(dict.fromkeys(after, False)),
                                       acquire=scoped(stage.acquire), free=scoped(freed)))
                done = [run]
                if pass_idx == last_pass_for_op[op]:
                    for index, obligation in enumerate(writes.get(op, ())):
                        done.extend(_obligation_access(
                            plan, scope, op, index, obligation, tile, tile_count, "write", (run,), stage=Slot.of(raw_stage),
                        ))
                completions.append(plan.add(Stage(final_names[op], after=tuple(done))))
        ring_after = (launch,) if pass_idx == 0 else initial
        for ring in rings.values():
            plan.add_ring(ring, after=ring_after)
        if len(passes) > 1 and pass_idx == 0:
            initial = (plan.add(Stage("first_pass_complete", after=tuple(completions))),)


@dataclass(frozen=True)
class _CompactVectorRowProgram:
    """Parameterized row-aligned wave program expanding to exact literal DAG stages."""

    prefix_stages: tuple[Stage, ...]
    initial_after: tuple[str, ...]
    order: tuple[str, ...]
    op_deps: Mapping[str, tuple[str, ...]]
    in_edges_by_op: Mapping[str, tuple[tuple[int, str], ...]]
    ring_specs: tuple[tuple[int, int, int], ...]
    rep_compute_stages: Mapping[str, Stage]
    rep_reads_by_op: Mapping[str, tuple[tuple[int, Stage], ...]]
    rep_writes_by_op: Mapping[str, tuple[tuple[int, Stage], ...]]
    tile_count: int
    aiv_count: int
    full_waves: int
    tail_rows: int
    die: int
    hbm_bus: Slot[HbmBusSpec]
    summary: FusedRegionSummary
    resource_work: tuple[tuple[str, float], ...] = ()

    def expand_stages(self) -> tuple[Stage, ...]:
        """Expand full waves and explicit tail into the exact literal topological Stage DAG."""
        stages: list[Stage] = list(self.prefix_stages)
        rings = {
            edge_idx: RingBuffer(
                die=self.die, owner=owner, pool="ub",
                allocation=f"edge:{edge_idx}", depth=depth, slot_bytes=0,
            )
            for edge_idx, owner, depth in self.ring_specs
        }

        def _emit_tile(tile: int) -> None:
            scope = f"p0:t{tile}"
            final_names = {op: f"{scope}:{op}:done" for op in self.order}
            for op in self.order:
                after = [*self.initial_after, *(final_names[p] for p in self.op_deps[op])]
                for edge_idx, src_op in self.in_edges_by_op[op]:
                    src = f"{scope}:{src_op}:done"
                    credit = ring_credit(rings[edge_idx], tile)
                    edge_name = f"{scope}:edge:{edge_idx}"
                    stages.append(Stage(edge_name, after=(src, credit)))
                    event = lower_generation(
                        rings[edge_idx], tile, "route", ("op",),
                        producer_extra_after=(edge_name,),
                        consumer_extra_after={"op": (final_names[op],)},
                    )
                    after.append(event.publish)
                for read_idx, rep_read in self.rep_reads_by_op[op]:
                    read_name = f"{scope}:{op}:read:{read_idx}"
                    stages.append(replace(rep_read, name=read_name, after=tuple(dict.fromkeys(after, False))))
                    after.append(read_name)
                run_name = f"{scope}:{op}"
                stages.append(replace(
                    self.rep_compute_stages[op], name=run_name, after=tuple(dict.fromkeys(after, False)),
                ))
                done = [run_name]
                for write_idx, rep_write in self.rep_writes_by_op[op]:
                    write_name = f"{scope}:{op}:write:{write_idx}"
                    stages.append(replace(rep_write, name=write_name, after=(run_name,)))
                    done.append(write_name)
                stages.append(Stage(final_names[op], after=tuple(done)))

        for wave in range(self.full_waves):
            base = wave * self.aiv_count
            for lane in range(self.aiv_count):
                _emit_tile(base + lane)
        tail_base = self.full_waves * self.aiv_count
        for lane in range(self.tail_rows):
            _emit_tile(tail_base + lane)
        for edge_idx, _, _ in self.ring_specs:
            stages.extend(rings[edge_idx].to_stages())
        return ordered_stages(stages)

    @property
    def stages(self) -> tuple[Stage, ...]:
        return self.expand_stages()

    def start(self, engine: ProgramRuntime, name: str, ready: Event, *, owner: str = "") -> Event:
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
        return KernelProgram(self.expand_stages()).start(engine, name, ready, owner=owner)


def _exact_repeated_float_sum(per_op_terms: Sequence[float], count: int) -> float:
    """Sum ``per_op_terms`` repeated ``count`` times preserving IEEE-754 bit identity."""
    if not per_op_terms or count <= 0:
        return 0.0
    if all(val == int(val) for val in per_op_terms):
        tile_sum = sum(int(val) for val in per_op_terms)
        if abs(tile_sum) * count <= BINARY64_EXACT_INT_LIMIT:
            return float(tile_sum * count)
    acc = 0.0
    for _ in range(count):
        for val in per_op_terms:
            acc += val
    return acc


def _effective_sector_bytes(plan: Lowering) -> int:
    access_spec = plan.state.memory_access_for(plan.die)
    probe = _access_plan(AddressRunPlan((), sector_bytes=Slot.of(plan.sector)), access_spec)
    if plan.hbm_bus is not None:
        probe = _access_plan(probe, plan.hbm_bus.memory_access)
    return probe._resolved_sector_bytes()


def _validate_compact_obligation(
    plan: Lowering,
    entry: TensorRangeObligation,
    direction: _AccessDirection,
    tile_count: int,
    eff_sec: int,
    seen_keys: set[tuple[str, int]],
    resident_on_die: Sequence[_ResidentL2Entry],
    raw_stage: Stage,
) -> Slot[tuple[_CopyPipe, int, tuple[AddressRun, ...]]]:
    if entry.die != plan.die:
        raise ModelingError(f"fuse_region_cross_die_access_requires_collective:{entry.allocation_id}")
    if direction == "write" and entry.required_final_visibility in {"owner", "die"}:
        return EMPTY_SLOT
    pipe, owners = _obligation_pipe_and_owners(plan, Slot.of(raw_stage), direction)
    if len(owners) != 1:
        return EMPTY_SLOT
    tkey = (entry.allocation_id, entry.tensor_version)
    if tkey in seen_keys:
        return EMPTY_SLOT
    seen_keys.add(tkey)
    key = ReuseKey(plan.die, entry.allocation_id, entry.tensor_version, reuse_stream=f"{entry.allocation_id}:{entry.tensor_version}")
    resolved_key = plan.state.resolve_reuse_key(key)
    if any(
        res.key == resolved_key or (res.key.backing_allocation == entry.allocation_id and res.version == entry.tensor_version)
        for res in resident_on_die
    ):
        return EMPTY_SLOT
    raw_runs = tuple(_obligation_runs(entry))
    if not raw_runs:
        return EMPTY_SLOT
    full_intervals: list[tuple[int, int]] = []
    for run in raw_runs:
        if run.stride_bytes > run.row_bytes or run.layout != "contiguous" or run.proven_alias_group.present:
            return EMPTY_SLOT
        end = _run_end(run)
        length = end - run.base_byte
        if length <= 0 or length % tile_count != 0:
            return EMPTY_SLOT
        per_tile = length // tile_count
        if run.base_byte % eff_sec != 0 or per_tile % eff_sec != 0:
            return EMPTY_SLOT
        full_intervals.append((run.base_byte, end))
    if len(full_intervals) > 1:
        full_intervals.sort()
        if any(prev_hi > next_lo for (_, prev_hi), (next_lo, _) in zip(full_intervals[:-1], full_intervals[1:], strict=True)):
            return EMPTY_SLOT
    tile0_runs = tuple(seg for run in raw_runs for seg in _tile_address_run(run, 0, tile_count))
    if not tile0_runs or sum(r.rows * r.row_bytes for r in tile0_runs) <= 0:
        return EMPTY_SLOT
    return Slot.of((pipe, owners[0], tile0_runs))


def _collect_compact_region_plan(
    plan: Lowering,
    order: tuple[str, ...],
    routed: Sequence[_RouteEntry],
    units: Mapping[str, int],
    op_stages: Mapping[str, Stage],
    second: Mapping[str, Stage],
    reads: Mapping[str, Sequence[TensorRangeObligation]],
    writes: Mapping[str, Sequence[TensorRangeObligation]],
    *,
    tile_count: int,
    has_cube_stage: bool,
    die: int,
) -> Slot[_CompactRegionPlan]:
    """Validate exact row-translation equivalence and extract tile-0 access plans."""
    if second or plan.live_state is not None or tile_count < _COMPACT_MIN_TILES or has_cube_stage:
        return EMPTY_SLOT
    if any(
        st.acquire or st.free or any(amt and role in _AIC_RESOURCES for role, amt in st.work.items())
        for st in op_stages.values()
    ):
        return EMPTY_SLOT
    pass_routed = tuple(
        item for item in routed
        if item[1].src_op in op_stages and item[1].dst_op in op_stages
    )
    if any(
        edge.route_kind != "ub->ub" or owners[0] != owners[1] or route.present or edge.iter_kind != "tile_pipelined"
        for _, edge, _, owners, route in pass_routed
    ):
        return EMPTY_SLOT
    resident_on_die = tuple(
        entry for entry in plan.state._resident.values()
        if entry.key.die == die and not entry.evicted
    )
    if any(entry.dirty for entry in resident_on_die):
        return EMPTY_SLOT

    eff_sec = _effective_sector_bytes(plan)
    seen_keys: set[tuple[str, int]] = set()
    read_specs: dict[str, list[_CompactRowAccess]] = defaultdict(list)
    write_specs: dict[str, list[_CompactRowAccess]] = defaultdict(list)
    for op in order:
        raw_stage = op_stages[op]
        _validate_coupling(raw_stage, units)
        for idx, entry in enumerate(reads.get(op, ())):
            if entry.initial_residency == "onchip_resident":
                continue
            validated = _validate_compact_obligation(
                plan, entry, "read", tile_count, eff_sec, seen_keys, resident_on_die, raw_stage,
            )
            if not validated.present:
                return EMPTY_SLOT
            pipe, owner, tile0_runs = validated.value
            read_specs[op].append((idx, entry, pipe, owner, tile0_runs))
        for idx, entry in enumerate(writes.get(op, ())):
            validated = _validate_compact_obligation(
                plan, entry, "write", tile_count, eff_sec, seen_keys, resident_on_die, raw_stage,
            )
            if not validated.present:
                return EMPTY_SLOT
            pipe, owner, tile0_runs = validated.value
            write_specs[op].append((idx, entry, pipe, owner, tile0_runs))
    return Slot.of((pass_routed, read_specs, write_specs))


def _compute_compact_resource_work(
    prefix_stages: Sequence[Stage],
    order: Sequence[str],
    rep_reads_by_op: Mapping[str, Sequence[tuple[int, Stage]]],
    rep_compute_stages: Mapping[str, Stage],
    rep_writes_by_op: Mapping[str, Sequence[tuple[int, Stage]]],
    tile_count: int,
) -> tuple[tuple[str, float], ...]:
    prefix_work: defaultdict[str, float] = defaultdict(int)
    for st in prefix_stages:
        for role, amt in st.work.items():
            if amt:
                prefix_work[role] += float(amt)
    per_tile_terms: dict[str, list[float]] = defaultdict(list)
    for op in order:
        for _, st in rep_reads_by_op[op]:
            for role, amt in st.work.items():
                if amt:
                    per_tile_terms[role].append(float(amt))
        for role, amt in rep_compute_stages[op].work.items():
            if amt:
                per_tile_terms[role].append(float(amt))
        for _, st in rep_writes_by_op[op]:
            for role, amt in st.work.items():
                if amt:
                    per_tile_terms[role].append(float(amt))
    return tuple(
        (role, total)
        for role in sorted(prefix_work.keys() | per_tile_terms.keys())
        if (total := float(prefix_work.get(role, 0.0)) + _exact_repeated_float_sum(per_tile_terms.get(role, ()), tile_count))
    )


def _try_compact_vector_row_lowering(
    plan: Lowering,
    order: tuple[str, ...],
    parents: Mapping[str, set[str]],
    routed: Sequence[_RouteEntry],
    units: Mapping[str, int],
    op_stages: Mapping[str, Stage],
    second: Mapping[str, Stage],
    reads: Mapping[str, Sequence[TensorRangeObligation]],
    writes: Mapping[str, Sequence[TensorRangeObligation]],
    semantic_work: Sequence[SemanticWorkItem],
    initial: tuple[str, ...],
    *,
    region_id: str,
    tile_count: int,
    has_cube_stage: bool,
    context_slot: Slot[_RecipeContextLike],
    die: int,
    spec: FuseRegionSpec,
    solution: TileSolution,
) -> Slot[TemplateLoweringResult]:
    """[Cohesive-Pipeline] Compile exact row-aligned wave repetition under translation equivalence."""
    context = context_slot.value if context_slot.present else None
    collected = _collect_compact_region_plan(
        plan, order, routed, units, op_stages, second, reads, writes,
        tile_count=tile_count, has_cube_stage=has_cube_stage, die=die,
    )
    if not collected.present:
        return EMPTY_SLOT
    pass_routed, read_specs, write_specs = collected.value

    prefix_stages = tuple(plan.stages)
    base_logical, base_copied = plan.logical, plan.copied
    base_sectors, base_hits, base_misses = plan.sectors, plan.hits, plan.misses
    base_service = plan.service

    res_names = context.resource_names if context else {}
    phys_vec = _VECTOR_PIPES | {res_names.get(p, p) for p in _VECTOR_PIPES}
    all_op_ids = frozenset(op_stages)
    single_vec_op = sum(
        1 for st in op_stages.values()
        if any(amt and role in phys_vec for role, amt in st.work.items())
    ) == 1

    rep_compute_stages: dict[str, Stage] = {}
    rep_access_order: list[tuple[str, str, int, str]] = []
    per_pipe_tile_terms: dict[str, list[float]] = defaultdict(list)
    for op in order:
        for idx, entry, pipe, owner, tile0_runs in read_specs[op]:
            acc_name = f"rep:{op}:read:{idx}"
            plan.access(
                acc_name, entry.allocation_id, sum(r.rows * r.row_bytes for r in tile0_runs),
                direction="read", pipe=pipe, owner=owner, runs=Slot.of(tile0_runs),
                version=Slot.of(entry.tensor_version), private=False, obligation=False,
            )
            rep_access_order.append((op, "read", idx, acc_name))
        before_vec = dict(plan.vector)
        rep_compute_stages[op] = _bind_declared_work(
            plan, op_stages[op], semantic_work, op_id=op,
            all_op_ids=all_op_ids, single_vector_op=single_vec_op,
        )
        for pipe_name, val in plan.vector.items():
            delta = float(val) - float(before_vec.get(pipe_name, 0.0))
            if delta:
                per_pipe_tile_terms[pipe_name].append(delta)
        for idx, entry, pipe, owner, tile0_runs in write_specs[op]:
            acc_name = f"rep:{op}:write:{idx}"
            plan.access(
                acc_name, entry.allocation_id, sum(r.rows * r.row_bytes for r in tile0_runs),
                direction="write", pipe=pipe, owner=owner, runs=Slot.of(tile0_runs),
                version=Slot.of(entry.tensor_version), private=False, obligation=False,
            )
            rep_access_order.append((op, "write", idx, acc_name))

    rep_reads_by_op: dict[str, list[tuple[int, Stage]]] = {op: [] for op in order}
    rep_writes_by_op: dict[str, list[tuple[int, Stage]]] = {op: [] for op in order}
    if plan.accesses:
        lifetimes = _ReuseLifetimes(plan.state, plan.accesses.values())
        for op, direction, idx, acc_name in rep_access_order:
            pattern = plan.accesses.pop(acc_name)
            bound_stage = plan._bind_access(Stage(acc_name), pattern, lifetimes)
            if direction == "read":
                rep_reads_by_op[op].append((idx, bound_stage))
            else:
                rep_writes_by_op[op].append((idx, bound_stage))
        lifetimes.close()

    for pipe_name, terms in per_pipe_tile_terms.items():
        plan.vector[pipe_name] = _exact_repeated_float_sum(terms, tile_count)
    for dt in list(plan.cube):
        plan.cube[dt] *= tile_count

    plan.logical = base_logical + (plan.logical - base_logical) * tile_count
    plan.copied = base_copied + (plan.copied - base_copied) * tile_count
    plan.sectors = base_sectors + (plan.sectors - base_sectors) * tile_count
    plan.hits = base_hits + (plan.hits - base_hits) * tile_count
    plan.misses = base_misses + (plan.misses - base_misses) * tile_count
    plan.service = base_service + (plan.service - base_service) * tile_count

    in_edges_by_op: dict[str, list[tuple[int, str]]] = {op: [] for op in order}
    for edge_idx, edge, _, _, _ in pass_routed:
        in_edges_by_op[edge.dst_op].append((edge_idx, edge.src_op))
    op_deps = {
        op: tuple(p for p in sorted(parents[op] | set(op_stages[op].after)) if p in op_stages)
        for op in order
    }
    ring_specs = tuple((edge_idx, owners[-1], edge.ring_depth) for edge_idx, edge, _, owners, _ in pass_routed)
    per_tile_region_stages = sum(
        len(in_edges_by_op[op]) + len(rep_reads_by_op[op]) + 1 + len(rep_writes_by_op[op]) + 1
        for op in order
    )
    stages_count = (
        len(prefix_stages)
        + sum(min(tile_count, depth) for _, _, depth in ring_specs)
        + tile_count * (per_tile_region_stages + _RING_STAGES_PER_GENERATION * len(ring_specs))
    )
    resource_work = _compute_compact_resource_work(
        prefix_stages, order, rep_reads_by_op, rep_compute_stages, rep_writes_by_op, tile_count,
    )
    aiv_count = max(1, int(plan.datapath.aiv_count))
    full_waves, tail_rows = divmod(tile_count, aiv_count)
    summary = FusedRegionSummary(
        tier="K3",
        region_id=region_id,
        op_ids=tuple(order),
        semantic_work=tuple(replace(item, die=die) for item in semantic_work),
        issued_cube_flops_by_dtype=tuple(sorted(plan.cube.items())),
        vector_ops_by_pipe=tuple(sorted(plan.vector.items())),
        comm_wire_bytes_by_link=(),
        stars_launch_count=plan.launches,
        aicpu_metadata_ms=plan.metadata_ms,
        sram_peaks_bytes=tuple((peak.pool, peak.peak_bytes) for peak in solution.pool_peaks),
        spec=Slot.of(spec),
        feasibility=spec.feasibility,
        delivery=FusedRegionDelivery(
            read_obligations=_union_obligations(plan.reads),
            write_obligations=_union_obligations(plan.writes),
            logical_transfer_bytes=plan.logical,
            issued_copy_bytes=plan.copied,
            dram_sector_bytes=plan.sectors,
            turnaround_service_bytes=plan.service,
            realized_l2_hit_bytes=plan.hits,
            realized_hbm_delivered_bytes=Slot.of(float(plan.sectors)),
            realized_l2_miss_bytes=plan.misses,
            dram_bus_service_bytes=Slot.of(float(plan.service)),
        ),
    )
    program = _CompactVectorRowProgram(
        prefix_stages=prefix_stages,
        initial_after=tuple(initial),
        order=tuple(order),
        op_deps=op_deps,
        in_edges_by_op={op: tuple(rows) for op, rows in in_edges_by_op.items()},
        ring_specs=ring_specs,
        rep_compute_stages=rep_compute_stages,
        rep_reads_by_op={op: tuple(rows) for op, rows in rep_reads_by_op.items()},
        rep_writes_by_op={op: tuple(rows) for op, rows in rep_writes_by_op.items()},
        tile_count=tile_count,
        aiv_count=aiv_count,
        full_waves=full_waves,
        tail_rows=tail_rows,
        die=die,
        hbm_bus=Slot.of(plan.hbm_bus) if plan.hbm_bus is not None else EMPTY_SLOT,
        summary=summary,
        resource_work=resource_work,
    )
    return Slot.of(TemplateLoweringResult(program, summary, stages_count))


def compile_fuse_region(
    region_id: str, op_ids: Sequence[str], datapath: DatapathCapabilitySpec, *,
    dependencies: Mapping[str, Sequence[str]], op_stages: Mapping[str, Stage],
    edge_routes: Sequence[EdgeRouteBinding], edge_bytes: Mapping[str, int],
    live_buffers: Sequence[LiveBufferSpec] = (), tile_shape: TileShape = _DEFAULT_TILE_SHAPE,
    tile_count: int = 1, reduction_class: AlgorithmKind = "resident_1pass", backend: str = "dsl_mix",
    live_in_obligations: Sequence[TensorRangeObligation] = (),
    live_out_obligations: Sequence[TensorRangeObligation] = (),
    reads_by_op: Slot[Mapping[str, Sequence[TensorRangeObligation]]] = EMPTY_SLOT,
    writes_by_op: Slot[Mapping[str, Sequence[TensorRangeObligation]]] = EMPTY_SLOT,
    semantic_work: Sequence[SemanticWorkItem] = (), collective_ops: Sequence[str] = (),
    waits: Sequence[tuple[str, str]] = (),
    numerical_contracts: Mapping[str, tuple[str, str]] = _EMPTY_MAPPING,
    alias_views: _AliasViews = _EMPTY_MAPPING,
    edge_owners: Mapping[str, tuple[int, int]] = _EMPTY_MAPPING,
    route_tiles: _RouteTiles = _EMPTY_MAPPING,
    resource_units: Mapping[str, int] = _EMPTY_MAPPING,
    second_pass_stages: Mapping[str, Stage] = _EMPTY_MAPPING,
    l2_reservation_bytes: int = 0, uses_simt: bool = False,
    context: Slot[_RecipeContextLike] = EMPTY_SLOT, memory_view: Slot[AdmissionMemoryView] = EMPTY_SLOT,
    die: int = 0, live_admission: bool = False,
    tilelang_stages: Slot[int] = EMPTY_SLOT,
    tilelang_dma_pattern: TileLangDmaPattern = "rw11",
    tilelang_dispatch_mode: TileLangDispatchMode = "aclgraph",
    tilelang_vector_mode: str = "",
    tilelang_cube_epilogue: TileLangCubeEpilogue = "fixpipe",
    tilelang_blockscaled: bool = False,
    tilelang_hf32: bool = False,
    tilelang_calibration: Slot[TileLangCalibrationBinding] = EMPTY_SLOT,
    calibration_source: Slot[TileLangCalibrationSource] = EMPTY_SLOT,
    sku: str = "",
) -> tuple[FuseRegionSpec, TemplateLoweringResult]:
    """[Cohesive-Pipeline] Compile per-tile fused-region stages with explicit memory and alias contracts.

    Validates dependency order, optional two-pass reduction stages, SRAM/L2 residency,
    and TileLang/DSL execution bindings into one immutable FuseRegionSpec and program.
    """
    if context.present:
        sku = sku or context.value.primitive_sku
    edges, buffers = tuple(edge_routes), tuple(live_buffers)
    if not region_id or type(tile_count) is not int or tile_count < 1 or backend not in _VALID_FUSE_BACKENDS:
        raise ModelingError("fuse_region_geometry_invalid")
    order, parents = _region_order(
        op_ids, dependencies, collective_ops, edges, waits,
        numerical_contracts or {}, alias_views or {},
    )
    if set(order) != op_stages.keys() or any(s.previous or s.program.present for s in op_stages.values()):
        raise ModelingError("fuse_region_per_tile_stage_required")
    second = dict(second_pass_stages or {})
    if bool(second) != (reduction_class == "row_split_2pass") or not second.keys() <= op_stages.keys():
        raise ModelingError("fuse_region_two_pass_work_required")
    if any(s.previous or s.program.present for s in second.values()):
        raise ModelingError("fuse_region_per_tile_stage_required")
    for op_id, stage in (*op_stages.items(), *second.items()):
        if stage.after and not set(stage.after) <= set(order):
            raise ModelingError("fuse_region_stage_dependency_unknown")
        st_meta = _stage_fields(stage)
        orig_ro = str(st_meta.get("reduction_order") or "").strip()
        if orig_ro and not bool(st_meta.get("relaxed_numerics")):
            fused_ro = str(st_meta.get("fused_reduction_order") or "").strip()
            if (fused_ro and fused_ro != orig_ro) or (
                reduction_class == "row_split_2pass" and op_id in second and orig_ro == "left_to_right"
            ):
                raise ModelingError("fuse_region_numerical_equivalence_failed")

    tl_profile: Slot[TileLangLoweringProfile] = EMPTY_SLOT
    tl_cal: Slot[TileLangCalibrationBinding] = EMPTY_SLOT
    resolved_backend: FuseRegionBackend
    if backend in TILELANG_BACKENDS:
        if not calibration_source.present:
            raise ModelingError("fuse_region_tilelang_calibration_source_required")
        eff_stages = (
            tilelang_stages.value if tilelang_stages.present
            else max((e.ring_depth for e in edges), default=_DEFAULT_TILELANG_DMA_STAGES)
        )
        profile, tl_cal = resolve_tilelang_profile(
            datapath,
            calibration_source=calibration_source.value,
            backend=backend,
            uses_simt=uses_simt,
            stages=eff_stages,
            dma_pattern=tilelang_dma_pattern,
            dispatch_mode=tilelang_dispatch_mode,
            vector_mode=tilelang_vector_mode,
            cube_epilogue=tilelang_cube_epilogue,
            blockscaled=tilelang_blockscaled,
            hf32=tilelang_hf32,
            calibration=tilelang_calibration,
            sku=sku,
        )
        tl_profile = Slot.of(profile)
        resolved_backend = profile.api_tier
        uses_simt = profile.uses_simt
    elif backend == "tla_simt":
        resolved_backend = "tla_simt"
        uses_simt = True
    elif backend == "catlass_evg":
        resolved_backend = "catlass_evg"
    elif backend == "dsl_vec":
        resolved_backend = "dsl_vec"
    elif backend == "dsl_mix":
        resolved_backend = "dsl_mix"
    else:
        raise ModelingError("fuse_region_geometry_invalid")

    routed, buffers = _route_region_edges(
        datapath, edges, edge_bytes, edge_owners, route_tiles, buffers, tile_count,
        ub_limit=Slot.of(tl_profile.value.ub_ceiling_bytes) if tl_profile.present else EMPTY_SLOT,
        alias_views=alias_views,
    )
    has_cube_stage = any(
        role in {"cube", "matrix"}
        for stage in (*op_stages.values(), *second.values())
        for role, amount in stage.work.items() if amount
    )
    owner_axis: _OwnerAxis = (
        "aic" if (tl_profile.present and has_cube_stage)
        else ("aiv" if resolved_backend in {"dsl_vec", "tla_simt", "tilelang_simt", "tilelang_simd"} else "aic")
    )
    owner_count = datapath.aiv_count if owner_axis == "aiv" else datapath.aic_count
    solution = solve_template_tile(datapath, region_id, TileCandidate(
        reduction_class, tile_shape, max((e.ring_depth for e in edges), default=1),
        (datapath.aic_count, datapath.aiv_count), tile_count, ceil_div(tile_count, max(1, owner_count)),
        buffers, uses_simt=uses_simt, owner_axis=owner_axis, fused=True,
    ),
        state=memory_view, die=die,
        reserved=l2_reservation_bytes,
        tilelang_profile=tl_profile,
    )
    reads = dict(reads_by_op.value) if reads_by_op.present else {order[0]: live_in_obligations}
    writes = dict(writes_by_op.value) if writes_by_op.present else {order[-1]: live_out_obligations}
    if not (reads.keys() | writes.keys()) <= set(order):
        raise ModelingError("fuse_region_memory_op_outside")
    produced: _ProducedRuns = {}
    external = list(live_in_obligations)
    for op in order:
        external.extend(_external_reads(reads.get(op, ()), produced))
        _record_produced(produced, writes.get(op, ()))
    read_ranges = _union_obligations(external)
    write_ranges = _union_obligations((*live_out_obligations, *(entry for rows in writes.values() for entry in rows)))
    pool_peaks = tuple((peak.pool, peak.peak_bytes, peak.capacity_bytes) for peak in solution.pool_peaks)

    def utilization(peak: tuple[str, int, int]) -> Fraction:
        return Fraction(peak[1], peak[2]) if peak[2] else Fraction(0)

    limiting = sorted(pool_peaks, key=utilization)
    pools = {pool: (peak, budget) for pool, peak, budget in limiting}
    l1, ub = (pools.get(pool, (0, datapath.usable_bytes(pool))) for pool in ("l1", "ub"))
    proof = MegaKernelFeasibilityProof(
        True, *l1, *ub, bool(edges) and all(edge.ring_depth >= 2 for edge in edges),
        False, "placed_tile", (), False, (), 0,
        ("whole_region_parallelism_unverified", "ragged_domain_unverified"), pool_peaks,
    )
    spec = FuseRegionSpec(
        region_id, order, read_ranges, write_ranges, edges, reduction_class, solution,
        resolved_backend, tilelang_profile=tl_profile, feasibility=Slot.of(proof),
    )
    plan = Lowering(
        datapath, context=context, memory_view=memory_view, die=die, live_admission=live_admission,
        tilelang_profile=tl_profile, tilelang_calibration=tl_cal,
    )
    if l2_reservation_bytes:
        plan.state.grant_reservation(die, region_id, l2_reservation_bytes)
        plan.l2_reservation = Slot.of((die, l2_reservation_bytes, datapath.usable_bytes("l2")))
    launch = plan.launch()
    initial = plan._writebacks("reservation", (launch,))
    units = {**dict.fromkeys(_AIC_RESOURCES, datapath.aic_count),
             **dict.fromkeys(_AIV_RESOURCES, datapath.aiv_count), **(resource_units or {})}
    if context.present:
        units.update({context.value.resource_names.get(key, key): value for key, value in context.value.resource_units.items()})
    plan.reads.extend(read_ranges)
    plan.writes.extend(write_ranges)
    compact = _try_compact_vector_row_lowering(
        plan, order, parents, routed, units, op_stages, second, reads, writes,
        semantic_work, initial, region_id=region_id, tile_count=tile_count,
        has_cube_stage=has_cube_stage, context_slot=context,
        die=die, spec=spec, solution=solution,
    )
    if compact.present:
        return spec, compact.value
    _lower_region_passes(
        plan, order, parents, routed, units, op_stages, second, reads, writes,
        semantic_work, initial, region_id=region_id, tile_count=tile_count,
        context_slot=context, die=die, launch=launch,
    )
    return spec, plan.result("K3", region_id, order, spec, semantic_work, solution)


def _stage_fields(stage: Stage) -> dict[str, _StageValue]:
    return dict(stage.metadata.values_by_key)


def _apply_tilelang_cube_attainment(
    plan: Lowering, stage: Stage, dtype: str, bound: float, stage_meta: dict[str, _StageValue],
) -> float:
    profile, cal = plan.tilelang_profile, plan.tilelang_calibration
    if profile is None or cal is None:
        return bound
    epilogue = str(_stage_fields(stage).get("tilelang_cube_epilogue", profile.cube_epilogue))
    is_blockscaled = bool(
        _stage_fields(stage).get("tilelang_blockscaled", profile.blockscaled or dtype.lower() == "mxfp8")
    )
    is_hf32 = bool(_stage_fields(stage).get("tilelang_hf32", profile.hf32))
    eta = cal.cube_attainment(dtype, epilogue=epilogue, blockscaled=is_blockscaled, hf32=is_hf32)
    stage_meta["tilelang_api_tier"] = profile.api_tier
    stage_meta["tilelang_cube_attainment"] = eta
    stage_meta["tilelang_blockscaled"] = is_blockscaled
    return bound / eta


def _semantic_item_vector_mode(
    profile: TileLangLoweringProfile,
    item: SemanticWorkItem,
) -> str:
    if item.kind == "vector_reduce":
        if profile.uses_simt or "aiv_simd" not in item.admitted_engines:
            return "reduce"
        return profile.vector_mode
    if item.kind == "vector_sfu":
        if profile.vector_mode in _TILELANG_EXP_MODES:
            return profile.vector_mode
        return "ub_exp" if profile.uses_simt else "sfu_exp"
    return profile.vector_mode


def _resolve_semantic_vector_rate(
    profile: TileLangLoweringProfile,
    cal: TileLangCalibrationBinding,
    semantic: Sequence[SemanticWorkItem],
    stage: Stage,
    *,
    op_id: str = "",
    all_op_ids: frozenset[str] = frozenset(),
    single_vector_op: bool = False,
) -> tuple[str, float]:
    stage_keys = {key for key in (op_id, stage.name) if key}
    stage_items = tuple(item for item in semantic if item.work_id in stage_keys)
    if stage_items:
        cand = tuple(item for item in stage_items if item.kind in _SEMANTIC_VECTOR_KINDS)
    else:
        other_op_ids = all_op_ids - stage_keys
        unscoped = tuple(
            item for item in semantic
            if item.kind in _SEMANTIC_VECTOR_KINDS and item.work_id not in other_op_ids
        )
        if unscoped and (single_vector_op or len({item.kind for item in unscoped}) == 1):
            cand = unscoped
        else:
            cand = ()
    if not cand:
        mode = profile.vector_mode
        return mode, cal.vector_gops_per_aiv(uses_simt=profile.uses_simt, op_kind=mode)
    evaluated = tuple(
        (
            item,
            mode := _semantic_item_vector_mode(profile, item),
            cal.vector_gops_per_aiv(uses_simt=profile.uses_simt, op_kind=mode),
        )
        for item in cand
    )
    unique_modes = {mode for _, mode, _ in evaluated}
    if len(unique_modes) == 1:
        _, mode, rate = evaluated[0]
        return mode, rate
    weighted = tuple((float(item.logical_ops), rate) for item, _, rate in evaluated if item.logical_ops > 0)
    if weighted:
        total_ops = sum(ops for ops, _ in weighted)
        total_time = sum(ops / rate for ops, rate in weighted)
        eff_gops = total_ops / total_time
    else:
        eff_gops = min(rate for _, _, rate in evaluated)
    return "mixed:" + "+".join(sorted(unique_modes)), eff_gops


def _apply_tilelang_vector_rate(
    plan: Lowering, stage: Stage, pipe: str, role_for_binding: str, row: str,
    amount: float, bound: float, stage_meta: dict[str, _StageValue],
    semantic: Sequence[SemanticWorkItem] = (),
    *,
    op_id: str = "",
    all_op_ids: frozenset[str] = frozenset(),
    single_vector_op: bool = False,
) -> float:
    profile, cal = plan.tilelang_profile, plan.tilelang_calibration
    if profile is None or cal is None:
        return bound
    vec_mode = _stage_fields(stage).get("tilelang_vector_mode")
    tl_gops = None
    if vec_mode is None:
        if pipe == "vec_sfu":
            vec_mode = (
                profile.vector_mode
                if profile.vector_mode in _TILELANG_EXP_MODES
                else ("ub_exp" if profile.uses_simt else "sfu_exp")
            )
        elif pipe == "vec_reduce":
            vec_mode = "reduce"
        elif pipe in {"vector", "aiv_simt"}:
            vec_mode, tl_gops = _resolve_semantic_vector_rate(
                profile, cal, semantic, stage,
                op_id=op_id, all_op_ids=all_op_ids, single_vector_op=single_vector_op,
            )
        else:
            vec_mode = profile.vector_mode
    if tl_gops is None:
        tl_gops = cal.vector_gops_per_aiv(uses_simt=profile.uses_simt, op_kind=str(vec_mode))
    stage_meta["tilelang_api_tier"] = profile.api_tier
    stage_meta["tilelang_vector_mode"] = str(vec_mode)
    stage_meta["tilelang_vector_gops_per_aiv"] = tl_gops
    context = plan.context
    if context is not None and row in context.rates and float(context.rates[row]) > 0.0:
        row_units = max(1, int(context._units_for(role_for_binding, row, plan.datapath.aiv_count)))
        row_rate_per_aiv = float(context.rates[row]) / float(row_units)
        tl_ops_per_ms_per_aiv = tl_gops * _OPS_PER_MS_PER_GOP
        return float(amount) * (row_rate_per_aiv / tl_ops_per_ms_per_aiv)
    return bound


def _bind_declared_work(
    plan: Lowering, stage: Stage, semantic: Sequence[SemanticWorkItem], *,
    op_id: str = "",
    all_op_ids: frozenset[str] = frozenset(),
    single_vector_op: bool = False,
) -> Stage:
    context = plan.context
    resource_names = context.resource_names if context else {}
    cube_row = resource_names.get("cube", "cube")
    work: defaultdict[str, float] = defaultdict(int)
    placement: dict[str, tuple[int, ...]] = {}
    caps: dict[str, float] = {}
    units: dict[str, str] = {}
    stage_meta = _stage_fields(stage)
    physical_pipes: dict[str, str] = {}
    for pipe_name in sorted(_VECTOR_PIPES):
        phys = resource_names.get(pipe_name, pipe_name)
        if phys in physical_pipes and physical_pipes[phys] != pipe_name:
            physical_pipes[phys] = "vector"
        else:
            physical_pipes[phys] = pipe_name
    for role, amount in stage.work.items():
        if not amount:
            continue
        row, unit = role, stage.work_units.get(role)
        if role in {"cube", "matrix", cube_row}:
            raw = stage_meta.get("issued_cube_flops")
            if raw is None:
                if unit == "peak_ms" or (context and role == cube_row and role not in {"cube", "matrix"}):
                    raise ModelingError("fuse_region_bound_cube_stage_requires_issued_flops")
                raw = amount
            if not isinstance(raw, (int, float)) or int(raw) != raw or raw <= 0:
                raise ModelingError("fuse_region_cube_work_requires_integer_flops")
            dtypes = {item.dtype for item in semantic if "cube" in item.admitted_engines}
            op = context.template_op if context is not None else None
            fallback = next(iter(dtypes)) if len(dtypes) == 1 else (op.dtype if op is not None else "")
            dtype = stage_meta.get("cube_dtype", fallback)
            if not isinstance(dtype, str) or not dtype:
                raise ModelingError("fuse_region_cube_dtype_invalid")
            plan.cube[dtype] += int(raw)
            if context:
                row, bound = next(iter(context.bind(Work(matrix={dtype: raw})).items()))
            else:
                bound = 1000 * raw / plan.datapath.cube_peak(dtype)
            bound = _apply_tilelang_cube_attainment(plan, stage, dtype, bound, stage_meta)
            unit = "peak_ms"
        else:
            pipe = role if role in _VECTOR_PIPES else physical_pipes.get(role)
            if pipe is not None:
                issued = stage_meta.get(f"issued_{pipe}_ops", amount)
                plan.vector[pipe] += float(issued) if isinstance(issued, (int, float, str)) and issued else 0.0
            bound = amount
            role_for_binding = role
            if context and (role not in context.rates or context.service_rate(role) is not None):
                role_for_binding = plan.binding_role(role)
                bound_work = context.bind(Work(resources={role_for_binding: amount}))
                if not bound_work:
                    continue
                row, bound = next(iter(bound_work.items()))
                unit = context.work_units.get(context.physical_role(role_for_binding), unit)
            if pipe is not None:
                bound = _apply_tilelang_vector_rate(
                    plan, stage, pipe, role_for_binding, row, amount, bound, stage_meta,
                    semantic, op_id=op_id, all_op_ids=all_op_ids, single_vector_op=single_vector_op,
                )
            if unit is None:
                unit = "ops" if pipe is not None else NATIVE_WORK_UNITS.get(role)
        work[row] += bound
        if role in stage.placement:
            owners = stage.placement[role]
            if row in placement and placement[row] != owners:
                raise ModelingError(f"fuse_region_conflicting_placement:{stage.name}:{row}")
            placement[row] = owners
        if role in stage.caps:
            caps[row] = stage.caps[role] * bound / amount
        if unit is not None:
            units[row] = unit
    if stage_meta != stage.metadata:
        return replace(stage, work=work, placement=placement, caps=caps, work_units=units, metadata=StageAnnotations.snapshot(stage.name, stage_meta))
    return replace(stage, work=work, placement=placement, caps=caps, work_units=units)


_AIC_PLACEMENT_PREF = ("cube", "matrix", "mte1", "mte2_aic", "fixpipe")
_AIV_PLACEMENT_PREF = ("vector", "vec_alu", "vec_sfu", "vec_reduce", "aiv_simt", "sort_topk", "mte2_aiv", "mte3")


def _obligation_pipe_and_owners(
    plan: Lowering, stage_slot: Slot[Stage], direction: _AccessDirection,
) -> tuple[_CopyPipe, tuple[int, ...]]:
    """Resolve boundary DMA pipe and core owner set from the consuming/producing stage."""
    if not stage_slot.present:
        return ("mte2_aiv" if direction == "read" else "mte3"), (0,)
    stage = stage_slot.value
    res_names = plan.context.resource_names if plan.context is not None else {}
    aic_roles = _AIC_RESOURCES | {"matrix"} | {res_names.get(r, r) for r in _AIC_RESOURCES}
    aiv_roles = _AIV_RESOURCES | {res_names.get(r, r) for r in _AIV_RESOURCES}
    has_aic_work = any(amt and role in aic_roles for role, amt in stage.work.items())
    has_aiv_work = any(amt and role in aiv_roles for role, amt in stage.work.items())
    if has_aic_work and not has_aiv_work:
        is_aic = True
    elif has_aic_work and has_aiv_work:
        is_aic = direction == "read"
    elif has_aiv_work:
        is_aic = False
    else:
        has_aic_pl = any(role in aic_roles and ids for role, ids in stage.placement.items())
        has_aiv_pl = any(role in aiv_roles and ids for role, ids in stage.placement.items())
        if has_aic_pl and not has_aiv_pl:
            is_aic = True
        elif has_aic_pl and has_aiv_pl:
            is_aic = direction == "read"
        else:
            is_aic = False
    pipe: _CopyPipe = ("mte2_aic" if direction == "read" else "fixpipe") if is_aic else (
        "mte2_aiv" if direction == "read" else "mte3"
    )
    pref = (pipe, *_AIC_PLACEMENT_PREF) if is_aic else (pipe, *_AIV_PLACEMENT_PREF)
    resolved: tuple[int, ...] = (0,)
    for role in pref:
        owners = stage.placement.get(role) or stage.placement.get(res_names.get(role, role))
        if owners:
            resolved = tuple(dict.fromkeys((int(owner) for owner in owners), False))
            break
    return pipe, resolved


def _obligation_access(
    plan: Lowering, scope: str, op: str, index: int, entry: TensorRangeObligation,
    tile: int, tiles: int, direction: _AccessDirection, after: Sequence[str],
    *, stage: Slot[Stage] = EMPTY_SLOT,
) -> tuple[str, ...]:
    if entry.die != plan.die:
        raise ModelingError(f"fuse_region_cross_die_access_requires_collective:{entry.allocation_id}")
    runs = tuple(segment for run in _obligation_runs(entry) for segment in _tile_address_run(run, tile, tiles))
    pipe, owners = _obligation_pipe_and_owners(plan, stage, direction)
    is_private = entry.required_final_visibility in {"owner", "die"} and direction == "write"
    if len(owners) == 1:
        return (plan.access(
            f"{scope}:{op}:{direction}:{index}", entry.allocation_id, sum(run.rows * run.row_bytes for run in runs),
            direction=direction, pipe=pipe, owner=owners[0],
            after=after, runs=Slot.of(runs), version=Slot.of(entry.tensor_version),
            private=is_private, obligation=False,
        ),)
    emitted: list[str] = []
    for idx, owner in enumerate(owners):
        owner_runs = tuple(seg for run in runs for seg in _tile_address_run(run, idx, len(owners)))
        if not owner_runs:
            continue
        emitted.append(plan.access(
            f"{scope}:{op}:{direction}:{index}:owner{owner}", entry.allocation_id,
            sum(run.rows * run.row_bytes for run in owner_runs),
            direction=direction, pipe=pipe, owner=owner,
            after=after, runs=Slot.of(owner_runs), version=Slot.of(entry.tensor_version),
            private=is_private, obligation=False,
        ))
    if not emitted:
        return (plan.access(
            f"{scope}:{op}:{direction}:{index}", entry.allocation_id, 0,
            direction=direction, pipe=pipe, owner=owners[0],
            after=after, runs=Slot.of(()), version=Slot.of(entry.tensor_version),
            private=is_private, obligation=False,
        ),)
    return tuple(emitted)


def _tile_address_run(run: AddressRun, tile: int, tiles: int) -> Iterator[AddressRun]:
    """Partition unpadded row payload into tiles, retaining all interior rows."""
    width, stride = run.row_bytes, run.stride_bytes
    if stride <= width:
        width = stride = _run_end(run) - run.base_byte
        rows = 1
    else:
        rows = run.rows
    start = rows * width * tile // tiles
    stop = rows * width * (tile + 1) // tiles
    if stop <= start:
        return
    first, skip = divmod(start, width)
    if skip:
        size = min(width - skip, stop - start)
        yield AddressRun(run.base_byte + first * stride + skip, 1, size, size)
        first += 1
        if start + size == stop:
            return
    last, tail = divmod(stop, width)
    if last > first:
        yield AddressRun(run.base_byte + first * stride, last - first, width, stride)
    if tail:
        yield AddressRun(run.base_byte + last * stride, 1, tail, tail)


# ---------------------------------------------------------------------------
# White-Box Formula Pipeline Lowering, Dual-Tier SRAM Admission & Evaluation
# ---------------------------------------------------------------------------

_MS_PER_SECOND = 1000.0
_US_PER_MS = 1000.0
_US_PER_SECOND = 1_000_000.0
_HALF_SPLIT_RATIO = 0.5
_HBM_RW_ASYMMETRY_RATIO = 1.5
_UB_DOUBLE_BUFFER_SLOTS = 2
_FORMULA_TILE_CAP = 64
_CUBE_TILE_MN_ELEMS = 128
_CUBE_TILE_K_ELEMS = 64
_FORMULA_MIN_ROW_WORK_BYTES = 2
_PEAK_DTYPE_ALIASES: Mapping[str, str] = MappingProxyType({
    "bfloat16": "bf16",
    "float16": "fp16",
    "float32": "fp32",
    "fp8_e4m3fn": "fp8",
    "fp8_e4m3": "fp8",
    "fp8_e5m2": "fp8",
    "fp4_e2m1": "fp4",
})


_IO_HBM_CATEGORY = "hbm"
_MIN_PHASE_TILE_BYTES = 4096


@dataclass(frozen=True, slots=True)
class _Phase:
    name: str
    weights: Mapping[str, float]
    after: tuple[str, ...] = _NO_DEPENDENCIES


class _PhaseContext(Protocol):
    @property
    def template_op(self) -> OpSpec | None: ...

    def with_service_modes(self, modes: Mapping[str, tuple[str, float]]) -> Self: ...
    @property
    def work(self) -> Mapping[str, float]: ...
    @property
    def resource_names(self) -> Mapping[str, str]: ...
    @property
    def rates(self) -> Mapping[str, float]: ...
    @property
    def resource_units(self) -> Mapping[str, int]: ...
    @property
    def service_modes(self) -> Mapping[str, tuple[str, float]]: ...
    @property
    def service_caps(self) -> Mapping[str, float]: ...
    @property
    def core_count(self) -> int: ...
    @property
    def effective_aiv_cores(self) -> int: ...
    @property
    def minimum_ms(self) -> float: ...
    @property
    def setup_ms(self) -> float: ...

    def service_rate(self, role: str) -> float | None: ...
    def stage_caps_for(
        self, demand: Mapping[str, float], *, share: Mapping[str, float] | None = None,
    ) -> dict[str, float]: ...


_PhaseContextT = TypeVar("_PhaseContextT", bound=_PhaseContext)


@dataclass(frozen=True, slots=True)
class _FormulaPhaseContext:
    """Phase inputs from the nominal formula engine, which has no per-stage service caps."""

    op: OpSpec
    work: Mapping[str, float]
    resource_names: Mapping[str, str]
    rates: Mapping[str, float]
    resource_units: Mapping[str, int]
    service_modes: Mapping[str, tuple[str, float]]
    core_count: int
    effective_aiv_cores: int
    minimum_ms: float
    setup_ms: float
    service_caps: Mapping[str, float] = field(default_factory=lambda: _EMPTY_MAPPING, init=False)

    @property
    def template_op(self) -> OpSpec:
        return self.op

    def with_service_modes(self, modes: Mapping[str, tuple[str, float]]) -> Self:
        return replace(self, service_modes=modes)

    def service_rate(self, role: str) -> float | None:
        rate = self.service_modes.get(role, (role, nan))[1]
        return None if isnan(rate) else float(rate)

    def stage_caps_for(
        self, demand: Mapping[str, float], *, share: Mapping[str, float] | None = None,
    ) -> dict[str, float]:
        return {}


_CATEGORY_BY_ROLE = MappingProxyType({
    "hbm": "hbm",
    "cube": "cube",
    "vector": "vector",
    "mte2": "mte2",
    "mte2_aic": "mte2",
    "mte2_aiv": "mte2",
    "mte3": "mte3",
    "link": "link",
    "mte1": "mte1",
    "mte1_l0a": "mte1",
    "mte1_l0b": "mte1",
    "fixpipe": "fixpipe",
})


_TOPOLOGY_LINK_TOKENS = frozenset({"link", "port", "switch", "ub_inj"})


def _category(role: str) -> str | None:
    """One canonical phase category per physical resource, or ``None``."""
    if role in _CATEGORY_BY_ROLE:
        return _CATEGORY_BY_ROLE[role]
    for prefix, category in (("memory@", "hbm"), ("matrix@", "cube"),
                             ("mte2", "mte2"), ("mte3", "mte3"),
                             ("vector", "vector"), ("link", "link"),
                             ("mte1", "mte1"), ("fixpipe", "fixpipe")):
        if role.startswith(prefix):
            return category
    # Topology-owned link resources carry a namespace and endpoint identity
    # (``<scope>:link:...``, ``port:...``, ``switch:...``, ``ub_inj:...``);
    # their category is the topology link token, not the caller's namespace.
    tokens = role.split(":")
    if any(tok in _TOPOLOGY_LINK_TOKENS for tok in tokens):
        return "link"
    return None


def _unmodeled(context: _PhaseContext, reason: str, name: str) -> Never:
    op = context.template_op
    family = op.family if op is not None else ""
    recipe = op.recipe if op is not None else ""
    raise ModelingError(
        f"unmodeled_operator_mechanism:{family}:{recipe}:{reason}:{name}")


def _resource_categories(context: _PhaseContext) -> dict[str, str]:
    """Map every nonzero declared resource to exactly one phase category."""
    by_name: dict[str, str] = {}
    for role, name in dict(context.resource_names).items():
        category = _category(str(role))
        previous = by_name.get(str(name))
        if category is None:
            continue
        if previous is not None and previous != category:
            _unmodeled(context, "resource_category_conflict", str(name))
        by_name[str(name)] = category
    result: dict[str, str] = {}
    for name, value in dict(context.work).items():
        if float(value) <= 0.0:
            continue
        key = str(name)
        if key.startswith("host") or key.startswith("scheduler@"):
            # Host submission latency is not a device pipe and is owned by the
            # Engine's submission boundary, not by a device phase.
            continue
        category = by_name.get(key) or _category(key)
        if category is None:
            _unmodeled(context, "uncategorized_resource", key)
        result[key] = category
    return result


def _phase_amounts(context: _PhaseContext, phases: Sequence[_Phase]) -> list[dict[str, float]]:
    """Allocate each physical resource independently across declared phases.

    ``W[s, r] = W[r] * alpha[s, c(r)] / sum_j alpha[j, c(r)]``.  The per-name
    loop is deliberately outside the phase loop: two directed links or two
    split read pipes keep their own work, so congestion and conservation are
    per physical resource rather than an equal share of a category total.
    """
    categories = _resource_categories(context)
    result: list[dict[str, float]] = [{} for _phase in phases]
    for name, category in categories.items():
        total = float(context.work[name])
        if total <= 0.0:
            continue
        weights = [max(0.0, float(phase.weights.get(category, 0.0)))
                   for phase in phases]
        denominator = fsum(weights)
        if denominator <= 0.0:
            _unmodeled(context, "resource_without_consuming_phase", name)
        positive = [index for index, weight in enumerate(weights)
                    if weight > 0.0]
        last = positive[-1]
        allocated = 0.0
        for index, weight in enumerate(weights):
            if index == last:
                amount = total - allocated
            elif weight <= 0.0:
                amount = 0.0
            else:
                amount = total * weight / denominator
            allocated += amount
            if amount > 0.0:
                result[index][name] = result[index].get(name, 0.0) + amount
    return result


def _phase_caps(
    context: _PhaseContext,
    amounts: Sequence[Mapping[str, float]],
    *,
    pipelined: bool = False,
    tile_index: int | None = None,
    tile_count: int = 1,
) -> list[dict[str, float]]:
    """Bind sustainable Stage.caps without inflating declared physical Work."""
    service_caps = context.service_caps
    if not service_caps:
        return [{} for _ in amounts]
    totals: dict[str, float] = {}
    phase_indices: dict[str, list[int]] = {}
    for idx, amount in enumerate(amounts):
        for name, value in amount.items():
            if value > 0.0 and name in service_caps:
                totals[name] = totals.get(name, 0.0) + float(value)
                phase_indices.setdefault(name, []).append(idx)
    result: list[dict[str, float]] = []
    for idx, amount in enumerate(amounts):
        share: dict[str, float] | None = None
        if pipelined:
            share = {}
            for name, value in amount.items():
                if value <= 0.0 or name not in service_caps:
                    continue
                idxs = phase_indices[name]
                if len(idxs) <= 1 or totals.get(name, 0.0) <= 0.0:
                    continue
                # PipelineProgram serializes same-name stages across tiles.
                # Tile 0's earliest phase and tile (count-1)'s latest phase run
                # solo on this resource, while interior tiles overlap at exact C.
                if tile_index == 0 and idx == idxs[0]:
                    continue
                if tile_index is not None and tile_index == tile_count - 1 and idx == idxs[-1]:
                    continue
                share[name] = float(value) / totals[name]
        result.append(context.stage_caps_for(amount, share=share))
    return result


def _phased_program(context: _PhaseContext, phases: Sequence[_Phase], *,
                   minimum_ms: float | None = None) -> KernelProgram:
    """Lower named phases with explicit dependencies and conserved work."""
    if not phases:
        return KernelProgram((Stage("empty", keep_empty=True),),
                             minimum_ms=(context.minimum_ms
                                         if minimum_ms is None else minimum_ms))
    amounts = _phase_amounts(context, phases)
    phase_caps = _phase_caps(context, amounts, pipelined=False)
    stages = []
    for phase, amount, caps in zip(phases, amounts, phase_caps, strict=True):
        work = {name: value for name, value in amount.items()
                if value > 0.0}
        stages.append(Stage(phase.name, work, after=phase.after,
                            caps=caps, keep_empty=True))
    return KernelProgram(tuple(stages),
                         minimum_ms=(context.minimum_ms
                                     if minimum_ms is None else minimum_ms))


def _tile_count(context: _PhaseContext, *, cap: int) -> int:
    op = context.template_op
    effective_aiv = int(context.effective_aiv_cores or 0)
    units = effective_aiv or int(context.resource_units.get(
        "vector", max(1, context.core_count)))
    bytes_to_cover = max(op.mte2_bytes, op.hbm_bytes) if op is not None else 0.0
    needed = max(1, int(ceil(bytes_to_cover / _MIN_PHASE_TILE_BYTES)))
    return max(1, min(cap, units, needed))


def _tiled_phased_program(context: _PhaseContext, phases: Sequence[_Phase], *,
                         slots: int, cap: int) -> KernelProgram:
    """Run the same phase DAG as a bounded finite tile pipeline."""
    count = _tile_count(context, cap=cap)
    if count <= 1:
        setup_ms = float(context.setup_ms or 0.0)
        body = _phased_program(context, phases, minimum_ms=0.0 if setup_ms > 0.0 else None)
        if setup_ms > 0.0:
            return KernelProgram(
                (Stage("setup", latency=setup_ms),
                 Stage("tiles", after=("setup",), program=Slot.of(body))),
                minimum_ms=context.minimum_ms,
            )
        return body
    amounts = _phase_amounts(context, phases)
    eff_slots = max(1, int(slots))
    pipelined = eff_slots > 1
    head_caps = _phase_caps(context, amounts, pipelined=pipelined, tile_index=0, tile_count=count)
    mid_caps = _phase_caps(context, amounts, pipelined=pipelined, tile_index=1, tile_count=count)
    tail_caps = _phase_caps(context, amounts, pipelined=pipelined, tile_index=count - 1, tile_count=count)

    def tile(index: int) -> list[Stage]:
        tile_caps = head_caps if index == 0 else (tail_caps if index == count - 1 else mid_caps)
        stages = []
        for phase, amount, caps in zip(phases, amounts, tile_caps, strict=True):
            start = float(index) / count
            end = float(index + 1) / count
            work = {name: value * (end - start)
                    for name, value in amount.items()
                    if value > 0.0}
            stages.append(Stage(phase.name, work, after=phase.after,
                                caps=caps, keep_empty=True))
        return stages

    pipeline = PipelineProgram(count, eff_slots, tile,
                               minimum_ms=context.minimum_ms)
    return KernelProgram((Stage("setup", latency=context.setup_ms),
                          Stage("tiles", after=("setup",), program=Slot.of(pipeline))),
                         minimum_ms=context.minimum_ms)


def _io_weight(context: _PhaseContext, category: str) -> float:
    """Fraction of HBM traffic that is a payload read or write."""
    op = context.template_op
    total = op.hbm_bytes if op is not None else 0.0
    if op is None or total <= 0.0:
        return 1.0
    write = op.mte3_bytes
    if category == _IO_HBM_CATEGORY:
        return 1.0
    if category == "hbm_write":
        return min(1.0, max(0.0, write / total))
    return min(1.0, max(0.0, (total - write) / total))


@dataclass(frozen=True, slots=True)
class FusedPipelineRecipe:
    """White-box L0-pipe recipe executing composed kernels directly on ``Engine``."""

    slots: int = _UB_DOUBLE_BUFFER_SLOTS
    tile_cap: int = _FORMULA_TILE_CAP
    row_reduction: bool = False
    tile_count: int = 0
    abi_signature_id: str = ""
    binding_state: BindingState = "unbound_formula_projection"
    traffic_rewrite_capable: bool = True
    pipe_stages: tuple[PipeStageSpec, ...] = ()

    def bind_context(self, context: _PhaseContextT) -> _PhaseContextT:
        """Bind calibrated L0 HBM R:W asymmetry rates when supplied by ``PrimitiveTable``."""
        op = context.template_op
        if op is None:
            return context
        hbm_bytes = float(op.hbm_bytes or 0.0)
        write_bytes = float(op.mte3_bytes or 0.0)
        if hbm_bytes <= 0.0 or "hbm" not in context.resource_names:
            return context
        hbm_read = max(0.0, hbm_bytes - write_bytes)
        hbm_write = min(hbm_bytes, write_bytes)
        if hbm_read <= 0.0 or hbm_write > _HBM_RW_ASYMMETRY_RATIO * hbm_read:
            dram_rate = context.service_rate("hbm_write_dram") or context.service_rate("mte2_aiv_dram")
        elif hbm_write <= 0.0:
            dram_rate = context.service_rate("mte2_aiv_dram")
        elif hbm_read > _HBM_RW_ASYMMETRY_RATIO * hbm_write:
            dram_rate = context.service_rate("hbm_rw21_dram") or context.service_rate("mte2_aiv_dram")
        else:
            dram_rate = (
                context.service_rate("hbm_rw11_dram")
                or context.service_rate("hbm_rw21_dram")
                or context.service_rate("mte2_aiv_dram")
            )
        if dram_rate is None or dram_rate <= 0.0:
            return context
        hbm_peak = float(context.rates[context.resource_names["hbm"]]) * _MS_PER_SECOND
        updated_modes = dict(context.service_modes)
        updated_modes["hbm"] = ("hbm", min(dram_rate, hbm_peak))
        return context.with_service_modes(updated_modes)

    def _lower_dag_pipe_stages(
        self, categories: set[str], has_load: bool, *, split_load: bool = False,
    ) -> tuple[list[_Phase], tuple[str, ...], bool]:
        """Emit compute/communication ``_Phase`` DAG preserving true operand-DAG order."""
        active_kinds: set[str] = set()
        if categories & {"cube", "mte1"}:
            active_kinds.add("cube")
        if "vector" in categories:
            active_kinds.add("vector")
        if "link" in categories:
            active_kinds.add("link")
        default_loads = ("mte2_aic_load", "mte2_aiv_load") if split_load else (("mte2_load",) if has_load else ())
        if not active_kinds:
            return [], default_loads, False

        raw_stages: list[PipeStageSpec] = list(self.pipe_stages)
        if not raw_stages:
            prev_name: tuple[str, ...] = _NO_DEPENDENCIES
            if "cube" in active_kinds:
                raw_stages.append(PipeStageSpec("cube_mma", "cube", 1.0, prev_name))
                prev_name = ("cube_mma",)
            if "vector" in active_kinds:
                raw_stages.append(PipeStageSpec("aiv_fp32", "vector", 1.0, prev_name, self.row_reduction))
                prev_name = ("aiv_fp32",)
            if "link" in active_kinds:
                raw_stages.append(PipeStageSpec("link_pipe", "link", 1.0, prev_name))

        active_names = {st.name for st in raw_stages if st.pipe_kind in active_kinds}
        eff_preds: dict[str, tuple[str, ...]] = {}
        for st in raw_stages:
            candidates: list[str] = []
            for p_name in st.after:
                if p_name in active_names:
                    candidates.append(p_name)
                elif p_name in eff_preds:
                    candidates.extend(eff_preds[p_name])
            eff_preds[st.name] = tuple(dict.fromkeys(candidates, False))

        active_stages = [st for st in raw_stages if st.name in active_names]
        covered_kinds = {st.pipe_kind for st in active_stages}
        tail_names = tuple(
            st.name for st in active_stages
            if not any(st.name in eff_preds[other.name] for other in active_stages)
        )
        default_stages: tuple[tuple[Literal["cube", "vector", "link"], str], ...] = (
            ("cube", "cube_mma"), ("vector", "aiv_fp32"), ("link", "link_pipe"),
        )
        for kind, default_name in default_stages:
            if kind in active_kinds and kind not in covered_kinds:
                st_extra = PipeStageSpec(
                    default_name, kind, 1.0, tail_names,
                    row_reduction=(self.row_reduction if kind == "vector" else False),
                )
                active_stages.append(st_extra)
                eff_preds[st_extra.name] = tail_names
                tail_names = (st_extra.name,)

        share_totals: dict[str, float] = defaultdict(float)
        kind_by_name = {st.name: st.pipe_kind for st in active_stages}
        for st in active_stages:
            share_totals[st.pipe_kind] += max(0.0, float(st.share))

        handoff_targets = [
            st for st in active_stages
            if "fixpipe" in categories and st.pipe_kind == "vector"
            and any(kind_by_name.get(p) == "cube" for p in eff_preds.get(st.name, ()))
        ]
        handoff_names = {st.name for st in handoff_targets}
        fixpipe_used_in_handoff = bool(handoff_targets)
        raw_fp_total = sum(max(0.0, float(st.fixpipe_share)) for st in handoff_targets)
        handoff_weights = {
            st.name: (
                (max(0.0, float(st.fixpipe_share)) / raw_fp_total)
                if raw_fp_total > 0.0 else (1.0 / float(len(handoff_targets)))
            )
            for st in handoff_targets
        }

        phases: list[_Phase] = []
        term_name: dict[str, str] = {}
        used_as_pred: set[str] = set()
        for st in active_stages:
            total = share_totals[st.pipe_kind]
            norm_share = (max(0.0, float(st.share)) / total) if total > 0.0 else (1.0 / len(active_stages))
            raw_preds = eff_preds.get(st.name, ())
            preds = tuple(dict.fromkeys((term_name[p] for p in raw_preds if p in term_name), False))
            used_as_pred.update(p for p in raw_preds if p in term_name)
            if not preds and has_load:
                if split_load:
                    preds = (
                        ("mte2_aic_load",) if st.pipe_kind == "cube"
                        else (("mte2_aiv_load",) if st.pipe_kind == "vector" else ("mte2_aic_load", "mte2_aiv_load"))
                    )
                else:
                    preds = ("mte2_load",)
            if st.pipe_kind == "cube":
                if split_load and has_load and not any(kind_by_name.get(p) == "cube" for p in raw_preds):
                    preds = tuple(dict.fromkeys((*preds, "mte2_aic_load"), False))
                cube_w: dict[str, float] = {role: norm_share for role in ("cube", "mte1") if role in categories}
                phases.append(_Phase(st.name, cube_w, after=preds))
                term_name[st.name] = st.name
            elif st.pipe_kind == "vector":
                if st.name in handoff_names:
                    cube_preds = tuple(dict.fromkeys((
                        term_name[p] for p in raw_preds if p in term_name and kind_by_name.get(p) == "cube"), False))
                    other_preds = tuple(p for p in preds if p not in cube_preds)
                    fp_name = "fixpipe_handoff" if len(handoff_names) == 1 else f"{st.name}_fixpipe"
                    phases.append(_Phase(fp_name, {"fixpipe": handoff_weights[st.name]}, after=cube_preds))
                    preds = tuple(dict.fromkeys((*other_preds, fp_name), False))
                if split_load and has_load and not any(kind_by_name.get(p) == "vector" for p in raw_preds):
                    preds = tuple(dict.fromkeys((*preds, "mte2_aiv_load"), False))
                if st.row_reduction:
                    r_name = "aiv_reduce" if st.name == "aiv_fp32" else f"{st.name}_reduce"
                    e_name = "aiv_epilogue" if st.name == "aiv_fp32" else f"{st.name}_epilogue"
                    phases.append(_Phase(r_name, {"vector": norm_share * _HALF_SPLIT_RATIO}, after=preds))
                    phases.append(_Phase(e_name, {"vector": norm_share * _HALF_SPLIT_RATIO}, after=(r_name,)))
                    term_name[st.name] = e_name
                else:
                    phases.append(_Phase(st.name, {"vector": norm_share}, after=preds))
                    term_name[st.name] = st.name
            elif st.pipe_kind == "link":
                phases.append(_Phase(st.name, {"link": norm_share}, after=preds))
                term_name[st.name] = st.name
        sinks = tuple(dict.fromkeys((term_name[st.name] for st in active_stages if st.name not in used_as_pred), False))
        return phases, sinks or default_loads, fixpipe_used_in_handoff

    def _lower_split_mte2(
        self, context: _PhaseContext, base_phases: Sequence[_Phase],
        aic_name: str, aiv_name: str, cap: int,
    ) -> KernelProgram | PipelineProgram:
        """Emit independent ``mte2_aic_load`` and ``mte2_aiv_load`` phases without cross-gating."""
        base_amounts = _phase_amounts(context, base_phases)
        load_amt = base_amounts[0]
        w_aic = float(load_amt.get(aic_name, 0.0))
        w_aiv = float(load_amt.get(aiv_name, 0.0))
        aic_work: dict[str, float] = {aic_name: w_aic}
        aiv_work: dict[str, float] = {aiv_name: w_aiv}
        w_sum = w_aic + w_aiv
        for rname, val in load_amt.items():
            if rname in {aic_name, aiv_name} or val <= 0.0:
                continue
            part_aic = val * (w_aic / w_sum) if w_sum > 0.0 else 0.0
            part_aiv = val - part_aic
            if part_aic > 0.0:
                aic_work[rname] = part_aic
            if part_aiv > 0.0:
                aiv_work[rname] = part_aiv
        final_phases = (_Phase("mte2_aic_load", {}), _Phase("mte2_aiv_load", {}), *base_phases[1:])
        final_amounts = [aic_work, aiv_work, *base_amounts[1:]]
        count = _tile_count(context, cap=cap)
        setup_ms = context.setup_ms
        minimum_ms = context.minimum_ms
        if count <= 1:
            caps = _phase_caps(context, final_amounts, pipelined=False)
            stages = tuple(
                Stage(ph.name, {k: v for k, v in amt.items() if v > 0.0},
                      after=ph.after, caps=cp, keep_empty=True)
                for ph, amt, cp in zip(final_phases, final_amounts, caps, strict=True)
            )
            body = KernelProgram(stages, minimum_ms=0.0 if setup_ms else minimum_ms)
            if not setup_ms:
                return body
            return KernelProgram(
                (Stage("setup", latency=setup_ms),
                 Stage("tiles", after=("setup",), program=Slot.of(body))),
                minimum_ms=minimum_ms,
            )
        eff_slots = max(1, int(self.slots))
        pipelined = eff_slots > 1
        head_caps = _phase_caps(context, final_amounts, pipelined=pipelined, tile_index=0, tile_count=count)
        mid_caps = _phase_caps(context, final_amounts, pipelined=pipelined, tile_index=1, tile_count=count)
        tail_caps = _phase_caps(context, final_amounts, pipelined=pipelined, tile_index=count - 1, tile_count=count)

        def tile(index: int) -> list[Stage]:
            tile_caps = head_caps if index == 0 else (tail_caps if index == count - 1 else mid_caps)
            frac = float(index + 1) / count - float(index) / count
            return [
                Stage(ph.name, {k: v * frac for k, v in amt.items() if v > 0.0},
                      after=ph.after, caps=cp, keep_empty=True)
                for ph, amt, cp in zip(final_phases, final_amounts, tile_caps, strict=True)
            ]

        return PipelineProgram(count, eff_slots, tile, minimum_ms=minimum_ms, setup_ms=setup_ms)

    def lower(self, context: _PhaseContext) -> KernelProgram | PipelineProgram:
        """Lower declared physical work into a finite multi-pipe tile pipeline."""
        categories = set(_resource_categories(context).values())
        if not categories:
            return KernelProgram((Stage("empty", keep_empty=True),), minimum_ms=context.minimum_ms)
        read_share = _io_weight(context, "hbm_read")
        write_share = _io_weight(context, "hbm_write")
        if read_share + write_share <= 0.0:
            read_share = write_share = _HALF_SPLIT_RATIO
        aic_mte2 = context.resource_names.get("mte2_aic", "")
        aiv_mte2 = context.resource_names.get("mte2_aiv", "")
        split_load = bool(
            aic_mte2 and aiv_mte2 and aic_mte2 != aiv_mte2
            and float(context.work.get(aic_mte2, 0.0)) > 0.0
            and float(context.work.get(aiv_mte2, 0.0)) > 0.0
        )
        phases: list[_Phase] = []
        has_load = bool(categories & {"hbm", "mte2"}) and (read_share > 0.0 or "mte2" in categories)
        pipe_phases, store_preds, fixpipe_in_handoff = self._lower_dag_pipe_stages(
            categories, has_load, split_load=split_load,
        )
        store_has_fixpipe = "fixpipe" in categories and not fixpipe_in_handoff
        has_store = bool(categories & {"hbm", "mte3"}) and (
            write_share > 0.0 or "mte3" in categories
        ) or store_has_fixpipe
        if has_load:
            load_w: dict[str, float] = {}
            if "hbm" in categories and read_share > 0.0:
                load_w[_IO_HBM_CATEGORY] = read_share if has_store else 1.0
            if "mte2" in categories:
                load_w["mte2"] = 1.0
            phases.append(_Phase("mte2_load", load_w))
        phases.extend(pipe_phases)
        if has_store:
            store_w: dict[str, float] = {}
            if "hbm" in categories:
                hbm_w = write_share if has_load else 1.0
                if hbm_w > 0.0:
                    store_w[_IO_HBM_CATEGORY] = hbm_w
            if "mte3" in categories:
                store_w["mte3"] = 1.0
            if store_has_fixpipe:
                store_w["fixpipe"] = 1.0
            if store_w:
                phases.append(_Phase("mte3_store", store_w, after=store_preds))
        if not phases:
            return _phased_program(context, ())
        cap = self.tile_count if self.tile_count > 0 else self.tile_cap
        if split_load and has_load:
            return self._lower_split_mte2(context, phases, aic_mte2, aiv_mte2, cap)
        return _tiled_phased_program(context, tuple(phases), slots=max(1, int(self.slots)), cap=cap)


def _die_launch_us(die: Device, envelope: Slot[DispatchEnvelopeSpec]) -> tuple[float, float, float]:
    """Read L0 kernel completion minimums from PrimitiveTable or Device declaration."""
    inv = dict(die.kernel_invocations)

    def _inv_us(key: str) -> float:
        entry = inv.get(key)
        if entry is not None and entry.minimum_ms > 0.0:
            return entry.minimum_ms * _US_PER_MS
        return max(0.0, die.launch_us)

    launch_vec = _inv_us("vector")
    launch_cube = _inv_us("cube")
    launch_norm = _inv_us("norm") or launch_vec
    if envelope.present:
        env = envelope.value
        aiv_us = float(env.aiv_full_die_floor_ms) * _US_PER_MS
        if aiv_us > 0.0:
            launch_vec = max(launch_vec, aiv_us) if launch_vec > 0.0 else aiv_us
            launch_norm = max(launch_norm, aiv_us)
        if launch_cube <= 0.0:
            launch_cube = float(env.mix_aic_floor_ms(0.0)) * _US_PER_MS
    return launch_vec, launch_cube, launch_norm


def _formula_fabric_groups(
    machine: Hardware, placement: PhysicalRankMap, op: OpSpec, replica: int,
) -> tuple[tuple[int, ...], ...]:
    sharding = op.sharding
    stage = sharding.source_stage.value_or(op.stage)
    local = placement.stage_ranks(replica, stage)
    parallel = placement.parallel
    axis = (sharding.group_axis.entries or sharding.comm_axis.entries)
    axis_name = axis[0].value if axis else ""
    if op.family == "pp_p2p" or axis_name == "pp":
        destination = sharding.destination_stage.value_or(stage + 1)
        dest = placement.stage_ranks(replica, destination)
        return tuple(zip(local, dest, strict=True))

    first_replica = replica - replica % parallel.dp
    explicit = sharding.group_ranks
    if explicit:
        domain = {rank for r in range(first_replica, first_replica + parallel.dp)
                  for rank in placement.stage_ranks(r, stage)}
        if (
            any(type(rank) is not int or rank not in domain for rank in explicit)
            or len(set(explicit)) != len(explicit) or set(local).isdisjoint(explicit)
        ):
            raise ModelingError(f"formula_kernel_link_route_required:{op.op_id}")
        return (explicit,)
    if axis_name in {"tp", "tp_sp"}:
        return tuple(local[i:i + parallel.tp] for i in range(0, len(local), parallel.tp))
    if axis_name == "pcp":
        return tuple(local[i::parallel.tp] for i in range(parallel.tp))
    if axis_name == "ep":
        return tuple(dict.fromkeys((placement.ep_group_ranks(replica, stage, lane=i)
                                   for i in range(len(local))), False))
    if axis_name == "dp":
        replica_ranks = tuple(
            placement.stage_ranks(r, stage) for r in range(first_replica, first_replica + parallel.dp)
        )
        width = len(replica_ranks[0]) if replica_ranks else 0
        if any(len(ranks) != width for ranks in replica_ranks):
            raise ModelingError("formula_kernel_dp_stage_width_mismatch")
        return tuple(tuple(ranks[lane] for ranks in replica_ranks) for lane in range(width))
    if axis_name == "etp":
        return expert_tp_groups(SimpleNamespace(parallel=parallel, ranks=placement.stage_ranks),
                                replica=replica, stage=stage)
    if axis_name == "local_tp":
        width = sharding.local_tp_width.value_or(0)
        if width <= 0:
            raise ModelingError(f"formula_kernel_link_route_required:{op.op_id}")
        groups = local_tp_groups(
            machine, parallel, stage=stage, width=width,
            stride=sharding.local_tp_stride.value_or(1),
        )
        return tuple(group for group in groups if not set(local).isdisjoint(group))
    if axis_name in {"cp", "dcp", "dcp_tp", "dcp_pcp", "dcp_dp", "dcp_a2a"}:
        tp_width = sharding.tp.value_or(parallel.dcp_tp_gather)
        pcp_width = sharding.pcp.value_or(parallel.dcp_pcp_factor)
        dp_width = sharding.dp.value_or(parallel.dcp_dp_width)
        if axis_name == "cp" and sharding.pcp.present and sharding.dp.present:
            tp_width = sharding.tp.value_or(1)
        if axis_name in {"cp", "dcp"} and parallel.pcp > 1 and parallel.dcp <= 1:
            return tuple(local[i::parallel.tp] for i in range(parallel.tp))
        if axis_name in {"dcp_pcp", "dcp_dp"}:
            tp_width = 1
        if axis_name in {"dcp_tp", "dcp_dp", "dcp_a2a"}:
            pcp_width = 1
        if axis_name in {"dcp_tp", "dcp_pcp"}:
            dp_width = 1
        if any(width <= 0 or size % width for width, size in (
            (tp_width, parallel.tp), (pcp_width, parallel.pcp), (dp_width, parallel.dp),
        )):
            raise ModelingError(f"formula_kernel_link_route_required:{op.op_id}")
        first = replica - replica % dp_width
        rows = tuple(placement.stage_ranks(r, stage) for r in range(first, first + dp_width))
        return tuple(
            tuple(rank for row in rows for lane in range(pcp, pcp + pcp_width)
                  for rank in row[lane * parallel.tp + tp:lane * parallel.tp + tp + tp_width])
            for pcp in range(0, parallel.pcp, pcp_width)
            for tp in range(0, parallel.tp, tp_width)
        )
    raise ModelingError(f"formula_kernel_link_route_required:{op.op_id}")


@dataclass(frozen=True, slots=True)
class _FormulaFabricLink:
    link: Link
    members: tuple[int, ...]
    capacity_bytes_per_ms: float
    crosses_nodes: bool


_FormulaLinkCandidate = tuple[tuple[int, int, float, str], str, Link, tuple[int, ...], JsonObject]


def _formula_rank_links(
    machine: Hardware, rail: Slot[RailId], devices: Mapping[int, Device],
) -> dict[int, list[_FormulaFabricLink]]:
    """Index eligible peer links without materializing each shared link as a clique."""
    channels = {name: dict(entries) for name, entries in machine.transfer_channels}
    scopes = {
        "d2d_intra_package": "package", "d2d_intra_node": "node",
        "d2d_intra_4p": "node", "d2d_intra_8p": "node",
        "d2d_inter_node": "cross_node", "d2d_inter_pod": "cross_node",
        "rd2h": "cross_node", "rh2d": "cross_node",
        "d2h": "host", "h2d": "host",
    }
    priority = {"package": 0, "node": 1, "cross_node": 2, "any": 3}
    eligible: list[_FormulaLinkCandidate] = []
    for link in machine.links:
        channel = channels.get(link.channel, {})
        link_rail = channel["rail_id"] if link.rail_id == 0 and "rail_id" in channel else link.rail_id
        if rail.present and link_rail != rail.value:
            continue
        members = tuple(rank for rank in link.members if rank in devices)
        if len(members) < 2:
            continue
        scope = link.scope.value if link.scope.present else channel.get("scope") or scopes.get(link.channel)
        if scope in {"host", "device_local"}:
            continue
        if scope is None and link.channel == "fabric" and len({devices[r].node for r in members}) == 1:
            scope = "node"
        if not isinstance(scope, str) or scope not in priority:
            raise ModelingError(f"link_scope_undeclared:{link.name}:{link.channel}")
        eligible.append(((priority[scope], len(link.members), -link.capacity_bytes_per_ms, link.name),
                         scope, link, members, channel))

    def link_priority(candidate: _FormulaLinkCandidate) -> tuple[int, int, float, str]:
        return candidate[0]

    by_rank: dict[int, list[_FormulaFabricLink]] = defaultdict(list)
    for _, scope, link, members, channel in sorted(eligible, key=link_priority):
        rate = link.capacity_bytes_per_ms
        if (cap := channel.get("single_peer_flow_cap_bytes_per_ms")) is not None:
            rate = min(rate, _positive_float(cap, f"link_flow_cap_invalid:{link.name}"))
        elif (cap := channel.get("single_peer_flow_cap_gbps")) is not None:
            rate = min(rate, _positive_float(cap, f"link_flow_cap_invalid:{link.name}") * GBPS_TO_BYTES_PER_MS)
        if link.switch_capacity_bytes_per_ms.present:
            rate = min(rate, link.switch_capacity_bytes_per_ms.value)
        groups: dict[tuple[int, ...], list[int]] = defaultdict(list)
        for rank in members:
            die = devices[rank]
            key = (die.node, die.package) if scope == "package" else (die.node,) if scope == "node" else ()
            groups[key].append(rank)
        for group in groups.values():
            if len(group) > 1:
                edge = _FormulaFabricLink(link, tuple(group), rate, scope == "cross_node")
                for rank in group:
                    by_rank[rank].append(edge)
    return by_rank


def _formula_link_paths(
    links: Mapping[int, Sequence[_FormulaFabricLink]], devices: Mapping[int, Device],
    source: int, targets: set[int],
) -> dict[int, tuple[float, float]]:
    """Measure the bottleneck rate and propagation on shortest declared paths."""
    paths = {source: (float("inf"), 0.0)}
    queue = deque([source])
    while queue and not targets.issubset(paths):
        rank = queue.popleft()
        path_rate, path_latency = paths[rank]
        for edge in links.get(rank, ()):
            endpoint_rates = dict(edge.link.endpoint_rates)
            rate = min(path_rate, edge.capacity_bytes_per_ms, endpoint_rates.get(rank, path_rate))
            latency = path_latency + edge.link.propagation_us
            for peer in edge.members:
                if peer not in paths and (not edge.crosses_nodes or devices[rank].node != devices[peer].node):
                    paths[peer] = (min(rate, endpoint_rates.get(peer, rate)), latency)
                    queue.append(peer)
    return paths


def _resolve_die_fabric_rate(case: Case, ops: Sequence[OpSpec], *, replica: int) -> tuple[float, float]:
    """Bind aggregate formula link work to the slowest participating peer service."""
    placement = case.machine.validate_placement(case.runtime.parallel)
    devices = {die.rank: die for die in case.machine.dies}
    links_by_rail: dict[Slot[RailId], dict[int, list[_FormulaFabricLink]]] = {}
    links_by_name = {link.name: link for link in case.machine.links}
    slowest = None
    for op in ops:
        if op.link_bytes <= 0:
            continue
        groups = _formula_fabric_groups(case.machine, placement, op, replica)
        targets: dict[int, set[int]] = defaultdict(set)
        for group in groups:
            for source, dest in combinations(group, 2):
                if source != dest:
                    targets[source].add(dest)
        if not targets:
            raise ModelingError(f"formula_kernel_link_route_required:{op.op_id}")

        rail: Slot[RailId] = EMPTY_SLOT
        transport = op.execution.transport
        if transport.present and transport.value.collective.present:
            route = transport.value.collective.value.topology_route
            if route.present:
                link = links_by_name.get(route.value)
                if link is None:
                    raise ModelingError(f"formula_kernel_link_route_unknown:{route.value}")
                channels = dict(case.machine.transfer_channels)
                channel_rail = declared_field(channels.get(link.channel, ()), "rail_id")
                selected = channel_rail.value_or(link.rail_id) if link.rail_id == 0 else link.rail_id
                rail = Slot.of(selected if isinstance(selected, (int, str)) else link.rail_id)
        if rail not in links_by_rail:
            links_by_rail[rail] = _formula_rank_links(case.machine, rail, devices)
        for source, destinations in targets.items():
            paths = _formula_link_paths(links_by_rail[rail], devices, source, destinations)
            for dest in destinations:
                if dest not in paths:
                    raise ModelingError(f"formula_kernel_link_rate_missing:{op.op_id}")
                rate, latency = paths[dest]
                if not isfinite(rate) or rate <= 0:
                    raise ModelingError(f"formula_kernel_link_rate_missing:{op.op_id}")
                rate *= _MS_PER_SECOND
                service = (latency + op.link_bytes / rate * _US_PER_SECOND, rate, latency)
                if slowest is None or service > slowest:
                    slowest = service
    if slowest is None:
        raise ModelingError("formula_kernel_link_route_required")
    _, rate, latency = slowest
    return rate, latency


class _DatapathRateUpdates(TypedDict, total=False):
    hbm_read_bytes_per_s: Slot[float]
    hbm_write_bytes_per_s: Slot[float]
    hbm_rw_alpha: float


def _extract_hardware_supply(
    hardware: Case | Hardware | Device | DatapathCapabilitySpec,
    formula_calibration: Slot[FormulaCalibration] = EMPTY_SLOT,
    *,
    calibration_source: TileLangCalibrationSource,
    stage: int = 0,
    replica: int = 0,
) -> tuple[
    DatapathCapabilitySpec, dict[str, float], dict[str, float], dict[str, tuple[str, float]], float, float, str,
]:
    """Resolve the executing die’s datapath, rates, peaks, modes and launch service."""
    links: tuple[Link, ...] = ()
    channels: TransferChannels = ()
    die = None
    if isinstance(hardware, Case):
        mac = hardware.machine
        placement = mac.validate_placement(hardware.runtime.parallel)
        ranks = placement.stage_ranks(replica, stage)
        if not ranks:
            raise ModelingError(f"formula_kernel_placement_required:{replica}:{stage}")
        die = placement.die_for_rank(ranks[0])
        links = tuple(mac.links)
        channels = tuple(mac.transfer_channels)
    elif isinstance(hardware, Hardware):
        if len(hardware.dies) != 1:
            raise ModelingError("formula_kernel_placement_required")
        die = hardware.dies[0]
        links = tuple(hardware.links)
        channels = tuple(hardware.transfer_channels)
    elif isinstance(hardware, Device):
        die = hardware
    elif isinstance(hardware, DatapathCapabilitySpec):
        datapath = hardware
    else:
        raise ModelingError(f"formula_kernel_unsupported_hardware:{type(hardware).__name__}")

    machine_sku = hardware.machine.sku if isinstance(hardware, Case) else (
        hardware.sku if isinstance(hardware, Hardware) else ""
    )
    table_sku = formula_calibration.value.sku if formula_calibration.present else ""
    sku = (die.sku or machine_sku if die is not None else "") or table_sku
    if sku and calibration_source.is_nominal_sku(sku):
        formula_calibration = EMPTY_SLOT

    if die is not None:
        ub_edges = ub_peer_edges_for_rank(die.rank, links, channels)
        datapath = datapath_for_die(die, ub_peer_edges=ub_edges)
        rates = dict(die.rates)
        peaks = dict(die.compute_peaks)
        service_modes = dict(die.service_modes)
        envelope = formula_calibration.value.dispatch(datapath) if formula_calibration.present else EMPTY_SLOT
        launch_vec, launch_cube, _ = _die_launch_us(die, envelope)
    else:
        rates = {}
        hbm_rate = max(datapath.hbm_read_bytes_per_s.value_or(0.0), datapath.hbm_write_bytes_per_s.value_or(0.0))
        if hbm_rate > 0.0:
            rates["hbm"] = hbm_rate
        peaks = dict(datapath.compute_peaks)
        service_modes = {}
        stars = datapath.stars_spec.value if datapath.stars_spec.present else None
        base_launch = float(stars.issue_interval_us) if stars is not None else 0.0
        launch_vec = launch_cube = base_launch

    orig_hbm_cap = float(rates.get("hbm") or 0.0)
    if formula_calibration.present:
        overlay = formula_calibration.value.rates(datapath, sku=sku)
        for role, val in overlay.rates:
            if val > 0.0:
                rates[role] = min(val, rates[role]) if rates.get(role, 0.0) > 0.0 else val
        for dt, pk in overlay.compute_peaks:
            if pk > 0.0:
                peaks[dt] = pk
        dp_updates: _DatapathRateUpdates = {}
        if overlay.hbm_read_bytes_per_s.present:
            hbm_r_ov = overlay.hbm_read_bytes_per_s.value
            dp_updates["hbm_read_bytes_per_s"] = Slot.of(min(hbm_r_ov, orig_hbm_cap) if orig_hbm_cap > 0.0 else hbm_r_ov)
            service_modes["mte2_aiv_dram"] = ("mte2_aiv" if "mte2_aiv" in rates else "mte2", hbm_r_ov)
        if overlay.hbm_write_bytes_per_s.present:
            hbm_w_ov = overlay.hbm_write_bytes_per_s.value
            dp_updates["hbm_write_bytes_per_s"] = Slot.of(min(hbm_w_ov, orig_hbm_cap) if orig_hbm_cap > 0.0 else hbm_w_ov)
            service_modes["hbm_write_dram"] = ("hbm", hbm_w_ov)
        if overlay.hbm_rw_alpha.present:
            dp_updates["hbm_rw_alpha"] = overlay.hbm_rw_alpha.value
        if dp_updates:
            datapath = replace(datapath, **dp_updates)
        if overlay.hbm_rw11_bytes_per_s.present:
            service_modes["hbm_rw11_dram"] = ("hbm", overlay.hbm_rw11_bytes_per_s.value)
        if overlay.hbm_rw21_bytes_per_s.present:
            service_modes["hbm_rw21_dram"] = ("hbm", overlay.hbm_rw21_bytes_per_s.value)
    if orig_hbm_cap > 0.0:
        cap_updates: _DatapathRateUpdates = {}
        if datapath.hbm_read_bytes_per_s.value_or(0.0) > orig_hbm_cap:
            cap_updates["hbm_read_bytes_per_s"] = Slot.of(orig_hbm_cap)
        if datapath.hbm_write_bytes_per_s.value_or(0.0) > orig_hbm_cap:
            cap_updates["hbm_write_bytes_per_s"] = Slot.of(orig_hbm_cap)
        if cap_updates:
            datapath = replace(datapath, **cap_updates)

    return datapath, rates, peaks, service_modes, launch_vec, launch_cube, sku


_MATMUL_SHAPE_RANK = 3


def _typed_port_row_bytes(
    entries: Sequence[TensorGeometry], default_elem_bytes: float,
) -> dict[tuple[str, str, int], int]:
    """Compute row storage per producer, port, and data version."""
    out: dict[tuple[str, str, int], int] = {}
    for item in entries:
        shape = item.shape.value_or(())
        if not shape or shape[-1] <= 0:
            continue
        producer = item.producer.value.value if item.producer.present else ""
        port = item.producer_port.value_or(item.port).value
        version = item.data_version.value_or(0)
        size = formula_elem_bytes(item.dtype.value.value) if item.dtype.present else default_elem_bytes
        out[(producer, port, version if isinstance(version, int) else 0)] = int(shape[-1] * size)
    return out


def _formula_row_sram_bytes(spec: FormulaKernelSpec) -> tuple[bool, bool, int, int, int, int]:
    """Compute ``(has_cube, has_aiv, tile_n, row_fp32_bytes, l1_tile, l0_tile)`` with port-keyed UB liveness."""
    from .contracts import _extract_op_operand_ports

    has_cube = any(fl > 0.0 for _, fl in spec.matrix_flops)
    infos = tuple(_infer_op_symbolic_kind(op) for op in spec.atomic_ops)
    has_row_red = bool(spec.row_reduction) or any(info[2] for info in infos)
    has_aiv = (
        any(not info[1] for info in infos)
        or spec.vector_ops_fp32 > 0.0
        or has_row_red
        or not has_cube
    )
    all_shapes = [t.shape for t in (*spec.inputs, *spec.outputs) if t.shape]
    in_b = max((formula_elem_bytes(t.dtype) for t in spec.inputs), default=0.0)
    out_b = max((formula_elem_bytes(t.dtype) for t in spec.outputs), default=0.0)
    internal_red_widths: list[int] = []
    internal_aiv_widths: list[int] = []
    op_work_bytes: list[int] = []
    op_out_row_bytes: list[int] = []
    op_is_mat: list[bool] = []
    idx_by_id = {op.op_id: idx for idx, op in enumerate(spec.atomic_ops)}
    int_last_use: dict[tuple[int, str, int], int] = {}
    int_port_bytes: dict[tuple[int, str, int], int] = {}
    int_out_ports: dict[tuple[int, str], int] = {}
    ext_first_use: dict[tuple[str, str, int], int] = {}
    ext_last_use: dict[tuple[str, str, int], int] = {}
    ext_row_bytes: dict[tuple[str, str, int], int] = {}
    for idx, (op, (kind, is_mat, is_red, _act, _params)) in enumerate(zip(spec.atomic_ops, infos, strict=True)):
        in_dt = _resolve_op_input_dtype(op)
        out_dt = _resolve_op_output_dtype(op)
        op_in_raw = formula_elem_bytes(in_dt)
        op_out_raw = formula_elem_bytes(out_dt)
        in_b = max(in_b, op_in_raw)
        out_b = max(out_b, op_out_raw)
        is_3d_mat = is_mat and len(op.local_shape) == _MATMUL_SHAPE_RANK
        op_in_n = int(op.local_shape[2]) if is_3d_mat else (int(op.local_shape[-1]) if op.local_shape else 0)
        op_out_n = int(op.local_shape[1]) if is_3d_mat else (int(op.local_shape[-1]) if op.local_shape else 0)
        explicit_in = _typed_port_row_bytes(op.ports.tensor_inputs, op_in_raw)
        for (_, p_name, _), p_bytes in _typed_port_row_bytes(op.ports.tensor_outputs, op_out_raw).items():
            int_out_ports[(idx, p_name)] = p_bytes
        for prod_id, port_name, ver in _extract_op_operand_ports(op):
            port_key = (prod_id, port_name, ver)
            cons_bytes = explicit_in.get(port_key, int(op_in_n * op_in_raw) if op_in_n > 0 else 0)
            if prod_id in idx_by_id:
                p_idx = idx_by_id[prod_id]
                int_key = (p_idx, port_name, ver)
                int_last_use[int_key] = max(int_last_use.get(int_key, p_idx), idx)
                if cons_bytes > 0:
                    int_port_bytes[int_key] = max(int_port_bytes.get(int_key, 0), cons_bytes)
            else:
                ext_first_use.setdefault(port_key, idx)
                ext_last_use[port_key] = max(ext_last_use.get(port_key, idx), idx)
                if cons_bytes > 0:
                    ext_row_bytes[port_key] = max(ext_row_bytes.get(port_key, 0), cons_bytes)
        op_is_mat.append(is_mat)
        if is_mat or op_out_n <= 0:
            op_work_bytes.append(0)
            op_out_row_bytes.append(int(op_out_n * op_out_raw) if op_out_n > 0 else 0)
            continue
        op_in_b = max(op_in_raw, float(FP32_BYTES))
        op_out_b = max(op_out_raw, float(FP32_BYTES))
        op_out_row_bytes.append(int(op_out_n * op_out_raw))
        if is_red:
            internal_red_widths.append(op_out_n)
            native_kind = op.execution.lowering.native_kind
            add_norm = kind in {"add_rmsnorm", "add_rmsnorm_quant"}
            half_precision = op.dtype in {"bf16", "fp16"} if native_kind.present else op_in_raw < float(FP32_BYTES)
            fp32_working_tiles = 2 if add_norm and half_precision else 1
            op_work_bytes.append(int(op_out_n * (op_in_b + op_out_b + float(fp32_working_tiles) * float(FP32_BYTES))))
        else:
            internal_aiv_widths.append(op_out_n)
            op_work_bytes.append(int(op_out_n * (op_in_b + op_out_b)) if has_row_red else 0)

    ports_per_prod: dict[int, int] = defaultdict(int)
    for p_idx, _, _ in int_last_use:
        ports_per_prod[p_idx] += 1
    internal_peak_bytes = 0
    for j, work_j in enumerate(op_work_bytes):
        if op_is_mat[j] or work_j <= 0:
            continue
        carried = 0
        for (p_idx, port_name, ver), l_idx in int_last_use.items():
            if not (p_idx < j < l_idx):
                continue
            explicit_out = int_out_ports.get((p_idx, port_name), 0)
            if explicit_out > 0:
                carried += explicit_out
            elif ports_per_prod[p_idx] > 1:
                carried += int_port_bytes.get((p_idx, port_name, ver), 0) or op_out_row_bytes[p_idx]
            else:
                carried += op_out_row_bytes[p_idx] or int_port_bytes.get((p_idx, port_name, ver), 0)
        carried_ext = sum(
            ext_row_bytes.get(pkey, 0) for pkey, f_idx in ext_first_use.items()
            if f_idx < j < ext_last_use.get(pkey, -1)
        )
        internal_peak_bytes = max(internal_peak_bytes, work_j + carried + carried_ext)

    width_pool = [int(sh[-1]) for sh in all_shapes] + internal_aiv_widths + internal_red_widths
    inner_dim = max(width_pool, default=_CUBE_TILE_MN_ELEMS)
    if internal_red_widths:
        tile_n = max(internal_red_widths)
    elif has_row_red:
        tile_n = inner_dim
    else:
        tile_n = min(inner_dim, _CUBE_TILE_MN_ELEMS)
    if has_aiv:
        base_row_bytes = int(tile_n * (max(in_b, float(FP32_BYTES)) + max(out_b, float(FP32_BYTES))))
        if has_row_red:
            base_row_bytes += int(tile_n * FP32_BYTES)
        row_fp32_bytes = max(base_row_bytes, internal_peak_bytes)
    else:
        row_fp32_bytes = 0
    if has_cube:
        a_bytes = in_b if in_b > 0.0 else formula_elem_bytes(spec.matrix_flops[0][0])
        b_bytes = out_b if out_b > 0.0 else a_bytes
        l1_tile = int(_CUBE_TILE_MN_ELEMS * _CUBE_TILE_K_ELEMS * (a_bytes + b_bytes) * _UB_DOUBLE_BUFFER_SLOTS)
        l0_tile = int(_CUBE_TILE_MN_ELEMS * _CUBE_TILE_MN_ELEMS * FP32_BYTES)
    else:
        l1_tile = 0
        l0_tile = 0
    return has_cube, has_aiv, tile_n, row_fp32_bytes, l1_tile, l0_tile


def solve_formula_sram(
    spec: FormulaKernelSpec,
    datapath: DatapathCapabilitySpec,
    *,
    calibration_source: TileLangCalibrationSource,
    cube_budget: Slot[int] = EMPTY_SLOT,
    vec_budget: Slot[int] = EMPTY_SLOT,
    sku: str = "",
) -> tuple[Slot[TilePipelineSpec], str, str, int, int, int, int, int, int, int, bool]:
    """Solve Ascend ``FP32`` UB/L1/L0 tiling for ``FormulaKernelSpec`` strictly from ``datapath``."""
    bufs = dict(datapath.buffers)
    carveout = max(0, int(datapath.simt_ub_carveout_bytes or 0))
    ub_raw = int(bufs.get("ub", 0) or 0)
    ub_budget = max(0, ub_raw - carveout)
    is_fused = len(spec.atomic_ops) > 1 or spec.family == "rewrite_fused"
    l1_budget = int(datapath.usable_bytes("l1", kernel=KernelBufferUse(fused=is_fused)) or bufs.get("l1", 0) or 0)
    l0_budget = int(bufs.get("l0c", 0) or 0)
    has_cube, has_aiv, tile_n, row_fp32_bytes, l1_tile, l0_tile = _formula_row_sram_bytes(spec)

    if spec.uses_simt:
        if has_aiv and carveout <= 0:
            return (
                EMPTY_SLOT, "simt_unsupported", f"(M=1, N={tile_n}, K={_CUBE_TILE_K_ELEMS if has_cube else 1})",
                row_fp32_bytes, 0, l1_tile, l1_budget, l0_tile, l0_budget, 1, False,
            )
        calibrated = not sku or not calibration_source.is_nominal_sku(sku)
        cal = calibration_source.lookup(str(datapath.arch_id)) if calibrated else LookupResult.miss()
        if cal.found:
            simt_prof, _ = resolve_tilelang_profile(
                datapath, calibration_source=calibration_source, uses_simt=True, calibration=Slot.of(cal.value),
            )
            max_ub_budget = simt_prof.ub_ceiling_bytes
        else:
            max_ub_budget = ub_budget
        cand_modes: tuple[tuple[int, bool], ...] = ((_UB_DOUBLE_BUFFER_SLOTS, True), (1, True))
        eff_bufs = {**bufs, "ub": max_ub_budget + carveout}
        eff_dp = replace(datapath, buffers=tuple(eff_bufs.items()))
    else:
        cand_modes = ((_UB_DOUBLE_BUFFER_SLOTS, False), (1, False))
        max_ub_budget = ub_raw
        eff_bufs = bufs
        eff_dp = datapath
    candidates: list[TileCandidate] = []
    owner_part = (cube_budget.value_or(0) or datapath.aic_count, vec_budget.value_or(0) or datapath.aiv_count)
    for slots, cand_simt in cand_modes:
        live: list[LiveBufferSpec] = []
        if has_aiv and row_fp32_bytes > 0:
            live.append(LiveBufferSpec("ub_fp32_work", "ub", row_fp32_bytes, 0, 1, owner_kind="aiv", slots=slots))
        if has_cube and l1_tile > 0:
            live.append(LiveBufferSpec("l1_cube_tile", "l1", l1_tile, 0, 1, owner_kind="aic", slots=1))
        if has_cube and l0_tile > 0:
            live.append(LiveBufferSpec("l0c_fp32_accum", "l0c", l0_tile, 0, 1, owner_kind="aic", slots=1))
        algo: Literal["resident_1pass", "online_reduce"] = (
            "resident_1pass" if slots == _UB_DOUBLE_BUFFER_SLOTS else "online_reduce"
        )
        candidates.append(TileCandidate(
            algorithm=algo,
            tile_shape=TileShape(1, max(1, tile_n), _CUBE_TILE_K_ELEMS if has_cube else 1),
            depth=slots,
            owner_partition=owner_part,
            work_items=1,
            tiles_per_owner=1,
            buffers=tuple(live),
            uses_simt=cand_simt,
            owner_axis="aic" if (has_cube and not has_aiv) else "aiv",
            fused=is_fused,
        ))
    tile_spec = TilePipelineSpec(
        spec.family or "formula_kernel", tuple(candidates),
        simt_ub_carveout_bytes=carveout, fused=is_fused,
    )
    buffer_units: dict[str, int] = {"ub": datapath.aiv_count, "l1": datapath.aic_count, "l0c": datapath.aic_count, "l2": 1}
    hw = SimpleNamespace(
        datapath=eff_dp,
        buffers=eff_bufs,
        buffer_units=buffer_units,
        stream_owners=None,
    )
    if has_aiv and ub_raw <= 0:
        return Slot.of(tile_spec), "unbounded", f"(M=1, N={tile_n}, K=1)", 0, 0, l1_tile, l1_budget, l0_tile, l0_budget, 1, False
    try:
        solved = solve(tile_spec, EMPTY_SLOT, hw)
        peaks = {p.pool: int(p.peak_bytes) for p in solved.pool_peaks}
        caps = {p.pool: int(p.capacity_bytes) for p in solved.pool_peaks}
        ub_pk = peaks.get("ub", row_fp32_bytes) if has_aiv else 0
        eff_ub_budget = caps.get("ub", max_ub_budget) if has_aiv else max_ub_budget
        l1_pk = peaks.get("l1", l1_tile) if has_cube else 0
        l0_pk = peaks.get("l0c", l0_tile) if has_cube else 0
        ok = (
            (not has_aiv or ub_pk <= eff_ub_budget)
            and (not has_cube or (l1_pk <= l1_budget and l0_pk <= l0_budget))
        )
        sh = solved.tile_shape
        return (
            Slot.of(tile_spec), solved.algorithm, f"(M={sh.m}, N={sh.n}, K={sh.k})",
            ub_pk, eff_ub_budget, l1_pk, l1_budget, l0_pk, l0_budget, solved.depth, ok,
        )
    except TileInfeasibleError:
        fail_algo = "ub_infeasible" if (has_aiv and row_fp32_bytes > max_ub_budget) else "sram_infeasible"
        return (
            Slot.of(tile_spec), fail_algo, f"(M=1, N={tile_n}, K={_CUBE_TILE_K_ELEMS if has_cube else 1})",
            row_fp32_bytes, max_ub_budget, l1_tile, l1_budget, l0_tile, l0_budget, 1, False,
        )


def _compute_peak_for_dtype(peaks: Mapping[str, float], dtype: str) -> float:
    tok = str(dtype or "").strip().lower()
    if not tok:
        raise ModelingError("formula_kernel_compute_dtype_missing")
    canon = _PEAK_DTYPE_ALIASES.get(tok, tok)
    for key in (tok, canon):
        val = float(peaks.get(key, 0.0) or 0.0)
        if val > 0.0:
            return val
    raise ModelingError(f"formula_kernel_compute_peak_missing:{dtype}")


def _resolve_formula_work_bytes(spec: FormulaKernelSpec) -> tuple[float, float, float, float]:
    """Return ``(mte2_bytes, mte3_bytes, hbm_bytes, vector_ops_fp32)`` for ``spec``."""
    in_bytes = sum(t.byte_size for t in (*spec.inputs, *spec.weights) if t.hbm_resident)
    out_bytes = sum(t.byte_size for t in spec.outputs if t.hbm_resident)
    mte2 = spec.mte2_bytes_override.value_or(in_bytes)
    mte3 = spec.mte3_bytes_override.value_or(out_bytes)
    hbm = spec.hbm_bytes_override.value_or(mte2 + mte3)
    vec_ops = float(spec.vector_ops_fp32)
    return max(0.0, mte2), max(0.0, mte3), max(0.0, hbm), max(0.0, vec_ops)


def _resolve_formula_owner_pipes(
    spec: FormulaKernelSpec,
    datapath: DatapathCapabilitySpec,
    mte2: float,
) -> tuple[float, float, float]:
    """Split MTE2 by owner and price declared or inferred Fixpipe transfers."""
    from .contracts import _extract_op_operand_ports

    ops = spec.atomic_ops
    if not ops:
        has_cube = any(fl > 0.0 for _, fl in spec.matrix_flops)
        return (mte2, 0.0, 0.0) if has_cube else (0.0, mte2, 0.0)
    is_mat = {op.op_id: _infer_op_symbolic_kind(op)[1] for op in ops}
    declared_fixpipe = {op.op_id: Work.from_op(op).resources.get("fixpipe", 0.0) for op in ops}
    fixpipe_b = sum(declared_fixpipe.values())
    if not (any(is_mat.values()) and any(not v for v in is_mat.values())):
        aic_read = mte2 if any(is_mat.values()) else 0.0
        return aic_read, mte2 - aic_read, fixpipe_b
    by_id = {op.op_id: op for op in ops}
    raw_aic = sum(float(op.mte2_bytes or 0.0) for op in ops if is_mat[op.op_id])
    raw_aiv = sum(float(op.mte2_bytes or 0.0) for op in ops if not is_mat[op.op_id])
    saved_read = max(0.0, (raw_aic + raw_aiv) - mte2)
    aiv_handoff = 0.0
    cube_to_vec_handoff = 0.0
    cube_prod_rem = {
        op.op_id: float(op.mte3_bytes or 0.0) for op in ops if is_mat[op.op_id]
    }
    for op in ops:
        op_in_cap = float(op.mte2_bytes or 0.0)
        if is_mat[op.op_id] or op_in_cap <= 0.0:
            continue
        tot_edges = 0.0
        inferred_fixpipe = 0.0
        for prod_id, pname, ver in _extract_op_operand_ports(op):
            src = by_id.get(prod_id)
            if src is None:
                continue
            edge_b = _op_port_edge_bytes(src, op, pname, ver, src_is_matrix=is_mat[prod_id])
            if edge_b <= 0.0:
                continue
            if is_mat[prod_id]:
                avail = cube_prod_rem[prod_id]
                used = min(edge_b, avail) if avail > 0.0 else edge_b
                if avail > 0.0:
                    cube_prod_rem[prod_id] = max(0.0, avail - used)
                edge_b = used
                if not declared_fixpipe[prod_id]:
                    inferred_fixpipe += edge_b
            tot_edges += edge_b
        if tot_edges > op_in_cap:
            inferred_fixpipe *= op_in_cap / tot_edges
            tot_edges = op_in_cap
        aiv_handoff += tot_edges
        cube_to_vec_handoff += inferred_fixpipe
    aiv_saved = min(raw_aiv, aiv_handoff, saved_read)
    aic_saved = min(raw_aic, max(0.0, saved_read - aiv_saved))
    rem_saved = max(0.0, saved_read - aiv_saved - aic_saved)
    mte2_aiv = max(0.0, raw_aiv - aiv_saved - rem_saved)
    mte2_aic = max(0.0, mte2 - mte2_aiv)
    if datapath.has_l0c_to_ub and cube_to_vec_handoff > 0.0 and aiv_saved > 0.0:
        fixpipe_b += (
            cube_to_vec_handoff * (aiv_saved / aiv_handoff)
            if aiv_handoff > 0.0 and aiv_saved < aiv_handoff
            else min(cube_to_vec_handoff, aiv_saved)
        )
    return mte2_aic, mte2_aiv, fixpipe_b


def _formula_mte1_bytes(spec: FormulaKernelSpec, mte2_aic: float) -> float:
    """Use issued staging bytes or the logical one-pass cube operand volume."""
    if spec.atomic_ops:
        total = 0.0
        for op in spec.atomic_ops:
            work = Work.from_op(op)
            if any(amount > 0.0 for amount in work.matrix.values()):
                # Residency can eliminate a GM load without eliminating L1-to-L0 staging.
                total += work.resources.get("mte1", float(op.mte2_bytes or 0.0))
        return total if total > 0.0 else mte2_aic
    if spec.vector_ops_fp32 <= 0.0:
        # Declarative cube-only inputs include operands already resident in L1.
        operand_bytes = sum(tensor.byte_size for tensor in (*spec.inputs, *spec.weights))
        if operand_bytes > 0.0:
            return operand_bytes
    return mte2_aic


def _build_formula_engine_inputs(
    spec: FormulaKernelSpec,
    rates: Mapping[str, float],
    peaks: Mapping[str, float],
    datapath: DatapathCapabilitySpec,
    *,
    mte2: float,
    mte3: float,
    hbm: float,
    vec_ops: float,
    fabric_rate: float,
    aic_eff: int,
    aiv_eff: int,
) -> tuple[list[Resource], dict[str, str], dict[str, float], dict[str, int], dict[str, float], dict[str, float], dict[str, float], float]:
    has_cube = any(fl > 0.0 for _, fl in spec.matrix_flops)
    total_flops = sum(float(fl) for _, fl in spec.matrix_flops if fl > 0.0)
    aic_scale = float(aic_eff) / float(max(1, datapath.aic_count))
    aiv_scale = float(aiv_eff) / float(max(1, datapath.aiv_count))
    cube_ms = 0.0
    for dt, fl in spec.matrix_flops:
        if fl <= 0.0:
            continue
        pk = _compute_peak_for_dtype(peaks, dt) * aic_scale
        cube_ms += _MS_PER_SECOND * float(fl) / pk

    fallback_hbm = float(rates.get("hbm") or 0.0)
    hbm_read_bps = datapath.hbm_read_bytes_per_s.value_or(0.0) or fallback_hbm
    hbm_write_bps = datapath.hbm_write_bytes_per_s.value_or(0.0) or fallback_hbm
    alpha_rw = max(0.0, min(1.0, datapath.hbm_rw_alpha))
    if hbm > 0.0 and hbm_read_bps > 0.0 and hbm_write_bps > 0.0:
        eff_w = min(hbm, mte3)
        eff_r = hbm - eff_w
        t_r_s = (eff_r / hbm_read_bps if eff_r > 0.0 else 0.0) + (
            alpha_rw * eff_w / hbm_write_bps if eff_w > 0.0 else 0.0
        )
        t_w_s = (eff_w / hbm_write_bps if eff_w > 0.0 else 0.0) + (
            alpha_rw * eff_r / hbm_read_bps if eff_r > 0.0 else 0.0
        )
        hbm_time_s = max(t_r_s, t_w_s)
        hbm_rate = (hbm / hbm_time_s) if hbm_time_s > 0.0 else max(hbm_read_bps, hbm_write_bps)
    else:
        hbm_rate = max(hbm_read_bps, hbm_write_bps, fallback_hbm)
    vec_rate = float(rates.get("vector") or 0.0) * aiv_scale
    mte1_rate = float(rates.get("mte1") or 0.0) * aic_scale
    mte2_aic_rate = float(rates.get("mte2_aic") or rates.get("mte2") or 0.0) * aic_scale
    mte2_aiv_rate = float(rates.get("mte2_aiv") or rates.get("mte2") or 0.0) * aiv_scale
    mte3_rate = float(rates.get("mte3") or 0.0) * aiv_scale
    fixpipe_rate = float(rates.get("fixpipe") or 0.0) * aic_scale

    mte2_aic_b, mte2_aiv_b, fixpipe_b = _resolve_formula_owner_pipes(spec, datapath, mte2)
    mte1_b = _formula_mte1_bytes(spec, mte2_aic_b) if has_cube and mte1_rate > 0.0 else 0.0

    res_list: list[Resource] = [Resource("matrix@0", 1.0, "peak_ms", "fair", aic_eff)]
    res_names: dict[str, str] = {"cube": "matrix@0"}
    res_rates: dict[str, float] = {"matrix@0": 1.0}
    res_units: dict[str, int] = {"cube": aic_eff}
    work_map: dict[str, float] = {}
    native_work: dict[str, float] = {}
    if cube_ms > 0.0:
        work_map["matrix@0"] = cube_ms
        native_work["cube"] = total_flops
    pipe_rows: list[tuple[str, str, float, str, int, float]] = [
        ("hbm", "memory@0", hbm_rate, "bytes", 1, hbm),
        ("mte3", "mte3@0", mte3_rate, "bytes", aiv_eff, mte3),
        ("vector", "vector@0", vec_rate, "ops", aiv_eff, vec_ops),
        ("link", "link:0", fabric_rate, "bytes", 1, float(spec.link_bytes)),
    ]
    if mte1_b > 0.0:
        pipe_rows.append(("mte1", "mte1@0", mte1_rate, "bytes", aic_eff, mte1_b))
    if mte2_aic_b > 0.0:
        pipe_rows.append(("mte2_aic", "mte2_aic@0", mte2_aic_rate, "bytes", aic_eff, mte2_aic_b))
    if mte2_aiv_b > 0.0:
        pipe_rows.append(("mte2_aiv", "mte2_aiv@0", mte2_aiv_rate, "bytes", aiv_eff, mte2_aiv_b))
    if fixpipe_b > 0.0:
        pipe_rows.append(("fixpipe", "fixpipe@0", fixpipe_rate, "bytes", aic_eff, fixpipe_b))
    pipe_times_us = dict.fromkeys(("cube", "vector", "hbm", "mte2", "mte3", "fixpipe", "link", "mte1"), 0.0)
    pipe_times_us["cube"] = cube_ms * _US_PER_MS
    for role, rname, rate_s, unit, units, amount in pipe_rows:
        if not isfinite(rate_s) or rate_s <= 0.0:
            if amount > 0.0:
                raise ModelingError(f"formula_kernel_{role}_rate_missing")
            continue
        if role == "link" and amount <= 0.0:
            continue
        res_list.append(Resource(rname, rate_s / _MS_PER_SECOND, unit, "fair", units))
        res_names[role] = rname
        res_rates[rname] = rate_s / _MS_PER_SECOND
        res_units[role] = units
        if amount > 0.0:
            work_map[rname] = amount
            native_work[role] = amount
            # Keep the evaluation receipt's common MTE2 bottleneck label.
            category = "mte2" if role in {"mte2_aic", "mte2_aiv"} else role
            pipe_times_us[category] = max(pipe_times_us[category], (amount / rate_s) * _US_PER_SECOND)
    return res_list, res_names, res_rates, res_units, work_map, native_work, pipe_times_us, hbm_rate


@dataclass(frozen=True, slots=True)
class _NominalFormulaEvaluation(FormulaKernelEvaluation):
    calibrated: Literal[False] = False

    def to_dict(self) -> JsonObject:
        return {**FormulaKernelEvaluation.to_dict(self), "calibrated": self.calibrated}


def evaluate_formula_kernel(
    spec: FormulaKernelSpec,
    hardware: Case | Hardware | Device | DatapathCapabilitySpec,
    *,
    calibration_source: TileLangCalibrationSource,
    formula_calibration: Slot[FormulaCalibration] = EMPTY_SLOT,
    active_aic: int | None = None,
    active_aiv: int | None = None,
    replica: int = 0,
) -> FormulaKernelEvaluation:
    """Evaluate a Layer-1 ``FormulaKernelSpec`` through ``TileSolver`` + ``Engine`` L0 pipes."""
    stages = {op.stage for op in spec.atomic_ops}
    if len(stages) > 1:
        raise ModelingError("formula_kernel_multi_stage_region")
    stage = next(iter(stages), 0)
    datapath, rates, peaks, service_modes, launch_vec, launch_cube, sku = _extract_hardware_supply(
        hardware, formula_calibration, calibration_source=calibration_source, stage=stage, replica=replica,
    )
    nominal = bool(sku and calibration_source.is_nominal_sku(sku))
    fabric_rate, fabric_lat_us = 0.0, 0.0
    if spec.link_bytes > 0.0:
        if not isinstance(hardware, Case):
            raise ModelingError("formula_kernel_link_route_required")
        fabric_rate, fabric_lat_us = _resolve_die_fabric_rate(hardware, spec.atomic_ops, replica=replica)
    aic_raw = datapath.aic_count if active_aic is None else active_aic
    aiv_raw = datapath.aiv_count if active_aiv is None else active_aiv
    aic_eff = min(datapath.aic_count, int(aic_raw))
    aiv_eff = min(datapath.aiv_count, int(aiv_raw))
    if aic_eff <= 0 or aiv_eff <= 0:
        raise ModelingError(f"formula_kernel_invalid_core_counts:aic={aic_raw}:aiv={aiv_raw}")
    (
        tile_spec, algo, shape_str, ub_pk, ub_cap, l1_pk, l1_cap, l0_pk, l0_cap, depth, sram_ok,
    ) = solve_formula_sram(
        spec, datapath,
        calibration_source=calibration_source, cube_budget=Slot.of(aic_eff), vec_budget=Slot.of(aiv_eff),
        sku=sku,
    )
    mte2, mte3, hbm, vec_ops = _resolve_formula_work_bytes(spec)
    has_cube = any(fl > 0.0 for _, fl in spec.matrix_flops)
    total_flops = sum(float(fl) for _, fl in spec.matrix_flops if fl > 0.0)
    res_list, res_names, res_rates, res_units, work_map, _native_work, pipe_times_us, hbm_rate = (
        _build_formula_engine_inputs(
            spec, rates, peaks, datapath,
            mte2=mte2, mte3=mte3, hbm=hbm, vec_ops=vec_ops,
            fabric_rate=fabric_rate, aic_eff=aic_eff, aiv_eff=aiv_eff,
        )
    )
    launch_us = launch_cube if has_cube else launch_vec
    setup_ms = (fabric_lat_us / _US_PER_MS) if spec.link_bytes > 0.0 else 0.0
    op_shape = spec.outputs[0].shape if spec.outputs else (spec.inputs[0].shape if spec.inputs else ())
    op_dtype = (
        spec.outputs[0].dtype if spec.outputs
        else (spec.inputs[0].dtype if spec.inputs else (spec.matrix_flops[0][0] if spec.matrix_flops else ""))
    )
    if not op_dtype:
        raise ModelingError("formula_kernel_dtype_missing")
    op_stub = OpSpec(
        op_id=spec.name, family=spec.family, phase="decode", stage=stage, layer=0,
        requests=(), semantic_shape=op_shape, local_shape=op_shape,
        padded_shape=op_shape, launch_shape=op_shape,
        dtype=op_dtype,
        flops=total_flops, matrix_flops_typed=dtype_flop_entries(spec.matrix_flops), vector_ops=vec_ops,
        hbm_bytes=hbm, mte2_bytes=mte2, mte3_bytes=mte3, link_bytes=float(spec.link_bytes),
    )
    abi_id = spec.resolved_abi_signature()
    resolved_stages = spec.pipe_stages
    if not resolved_stages and spec.atomic_ops:
        resolved_stages = _derive_pipe_stages_from_ops(spec.atomic_ops)
    elif not resolved_stages and spec.equations:
        resolved_stages = _derive_pipe_stages_from_equations(
            spec.equations,
            has_cube=has_cube,
            has_vector=(vec_ops > 0.0),
            has_link=(spec.link_bytes > 0.0),
            row_reduction=spec.row_reduction,
        )
    recipe = FusedPipelineRecipe(
        slots=depth,
        row_reduction=spec.row_reduction,
        abi_signature_id=abi_id,
        binding_state="unbound_formula_projection",
        pipe_stages=resolved_stages,
    )
    ctx = _FormulaPhaseContext(
        op=op_stub, work=work_map, resource_names=res_names, rates=res_rates,
        core_count=aic_eff if has_cube else aiv_eff,
        minimum_ms=launch_us / _US_PER_MS, setup_ms=setup_ms,
        resource_units=res_units, service_modes=service_modes, effective_aiv_cores=datapath.aiv_count,
    )
    bound_ctx = recipe.bind_context(ctx)
    if bound_ctx.service_modes.get("hbm") != ctx.service_modes.get("hbm") and "memory@0" in work_map:
        _, eff_hbm_bps = bound_ctx.service_modes["hbm"]
        if eff_hbm_bps > 0.0:
            work_map = {**work_map, "memory@0": hbm * (hbm_rate / eff_hbm_bps)}
            bound_ctx = replace(bound_ctx, work=work_map)
            pipe_times_us["hbm"] = (hbm / eff_hbm_bps) * _US_PER_SECOND

    dom_pipe = max(pipe_times_us, key=pipe_times_us.__getitem__)
    l_star_us = pipe_times_us[dom_pipe]
    if l_star_us <= 0.0:
        dom_pipe = "launch"

    engine = Engine(res_list, backend=Slot.of("python"))
    ready = engine.submit("ready")
    done = recipe.lower(bound_ctx).start(engine, spec.name, ready)
    engine.advance(until=(done,))
    if done.time is None:
        raise ModelingError("formula_kernel_completion_time_missing")
    projected_us = max(done.time * _US_PER_MS, l_star_us)
    evaluation_type = _NominalFormulaEvaluation if nominal else FormulaKernelEvaluation
    return evaluation_type(
        name=spec.name, abi_signature_id=abi_id, composed_equations=spec.equations,
        projected_us=projected_us, l_star_us=l_star_us, tile_spec=tile_spec,
        ub_peak_bytes=ub_pk, ub_budget_bytes=ub_cap, l1_peak_bytes=l1_pk, l0_peak_bytes=l0_pk,
        sram_verified=sram_ok, binding_state="unbound_formula_projection",
        has_unbound_formula_ops=True, dominant_pipe=dom_pipe,
        hbm_bytes=hbm, mte2_bytes=mte2, mte3_bytes=mte3, launch_us=launch_us,
        tile_algorithm=algo, tile_shape_str=shape_str,
        l1_budget_bytes=l1_cap, l0_budget_bytes=l0_cap,
    )


simulate_formula_kernel = evaluate_formula_kernel


def resolve_tilelang_dual_tier_bounds(
    *,
    datapath: DatapathCapabilitySpec,
    calibration_source: TileLangCalibrationSource,
    before_ms: float,
    l_star_ms: float,
    tiled_ms: float,
    ub_live_bytes: int,
    has_cube: bool,
    has_aiv: bool,
    cube_dtype: str = "",
    vector_ops: float = 0.0,
    is_vector_or_norm_region: bool = True,
    sku: str = "",
) -> tuple[Slot[float], Slot[float], Slot[str]]:
    """Compute calibrated TileLang ``T.SimtVF`` quick-win vs ``T.SimdVF / AscendC`` ceiling gains."""
    if sku and calibration_source.is_nominal_sku(sku):
        return EMPTY_SLOT, EMPTY_SLOT, EMPTY_SLOT
    match = calibration_source.lookup(str(datapath.arch_id))
    if not match.found:
        return EMPTY_SLOT, EMPTY_SLOT, EMPTY_SLOT
    cal = match.value
    simd_target_ms = max(l_star_ms, tiled_ms)
    ceil_gain_ms = before_ms - l_star_ms
    simd_gain_ms = min(ceil_gain_ms, before_ms - simd_target_ms)
    simt_prof, _ = resolve_tilelang_profile(
        datapath, calibration_source=calibration_source, uses_simt=True, calibration=Slot.of(cal),
    )
    simt_ub_ceiling = simt_prof.ub_ceiling_bytes
    simd_ub_ceiling = simt_prof.simd_ub_ceiling_bytes
    warning = cal.simt_vs_simd_ub_wall_warning(ub_live_bytes)
    ub_warn: Slot[str] = (
        Slot.of(warning.value) if (is_vector_or_norm_region or has_aiv) and warning.found else EMPTY_SLOT
    )
    if (is_vector_or_norm_region or has_aiv) and (simd_ub_ceiling <= 0 or ub_live_bytes > simd_ub_ceiling):
        ub_warn = Slot.of(ub_warn.value_or(f"simd_ub_ceiling_exceeded:{ub_live_bytes}>{simd_ub_ceiling}"))
        infeasible_gain = min(0.0, simd_gain_ms)
        return Slot.of(infeasible_gain), Slot.of(infeasible_gain), ub_warn
    if (is_vector_or_norm_region or has_aiv) and (simt_ub_ceiling <= 0 or ub_live_bytes > simt_ub_ceiling):
        ub_warn = Slot.of(ub_warn.value_or(f"simt_ub_ceiling_exceeded:{ub_live_bytes}>{simt_ub_ceiling}"))
        return Slot.of(min(0.0, simd_gain_ms)), Slot.of(simd_gain_ms), ub_warn

    disp_ms = cal.aclgraph_issue_us / _US_PER_MS
    cube_tl_ms = 0.0
    if has_cube:
        if not cube_dtype:
            raise ModelingError("tilelang_dual_tier_cube_dtype_missing")
        try:
            eta_cube = cal.cube_attainment(
                cube_dtype, blockscaled=(cube_dtype.strip().lower() == "mxfp8"),
            )
        except ModelingError as exc:
            if not str(exc).startswith("tilelang_cube_attainment_dtype_unsupported:"):
                raise
            return EMPTY_SLOT, Slot.of(simd_gain_ms), ub_warn
        cube_tl_ms = tiled_ms / eta_cube
    if has_cube and not has_aiv:
        t_quick_ms = max(simd_target_ms, cube_tl_ms, disp_ms)
    else:
        dma_simt_ms = tiled_ms / cal.dma_attainment(uses_simt=True, rw_pattern="rw21")
        vec_simt_ms = 0.0
        if vector_ops > 0.0:
            aiv_count = max(1, int(datapath.aiv_count))
            simt_ops_per_ms = (
                float(aiv_count)
                * cal.vector_ops_per_s_per_aiv(uses_simt=True, op_kind="ub_fma")
                / _MS_PER_SECOND
            )
            vec_simt_ms = float(vector_ops) / simt_ops_per_ms
        t_quick_ms = max(simd_target_ms, dma_simt_ms, vec_simt_ms, cube_tl_ms, disp_ms)
    raw_simt_gain = before_ms - t_quick_ms
    simt_gain_ms = min(simd_gain_ms, raw_simt_gain)
    return Slot.of(simt_gain_ms), Slot.of(simd_gain_ms), ub_warn


@dataclass(frozen=True, slots=True)
class ResidentTransfer:
    """A complete, private tensor version retained through a serial phase boundary."""

    producer: int
    consumers: tuple[int, ...]
    name: str
    size: int
    dtype: str


@dataclass(frozen=True, slots=True)
class ResidentRegion:
    """One issued invocation with the original leaf programs as ordered device phases."""

    phases: tuple[LeafExecutionProgram, ...]
    handoff_ms: tuple[float, ...]
    proof: MegaKernelFeasibilityProof


_EXTERNAL_REGION_PIPES = frozenset({"h2d_dma", "d2h_dma", "offload_ssd", "hccl_tx", "hccl_rx", "switch_plane"})


_RegionTxnId = tuple[int, str, int, int, int]


def _region_accesses(
    leaf: LeafExecutionProgram, direction: _AccessDirection,
) -> dict[_RegionTxnId, tuple[DirectionalHbmAccess, int]]:
    """Index executed ranges by die, allocation, byte interval and version."""
    result: dict[_RegionTxnId, tuple[DirectionalHbmAccess, int]] = {}
    ambiguous: set[_RegionTxnId] = set()
    for stage, count in leaf.stage_runs():
        for access in stage.hbm_accesses:
            if access.direction != direction or not access.access_identity.present:
                continue
            identity = access.access_identity.value
            if (identity.access_kind != direction or identity.die != access.die
                    or identity.byte_span != access.logical_bytes
                    or identity.operand_role not in {"output", "activation", "scratch"}):
                continue
            key = identity.l2_key_tuple
            if key in result:
                ambiguous.add(key)
            result[key] = access, count
    return {key: value for key, value in result.items() if key not in ambiguous}


def _region_leaf_mode(leaf: LeafExecutionProgram) -> _OwnerAxis:
    return "aic" if leaf.total_work.total_aic_flops else "aiv"


@dataclass(frozen=True, slots=True)
class _ResidentRoutes:
    pools: tuple[str, ...]
    store_alignment: int = 0
    load_alignment: int = 0


def _region_routes(datapath: DatapathCapabilitySpec, leaves: Sequence[LeafExecutionProgram], edge: ResidentTransfer) -> _ResidentRoutes:
    producer = _region_leaf_mode(leaves[edge.producer])
    consumers = {_region_leaf_mode(leaves[index]) for index in edge.consumers}
    if producer == "aiv" and consumers == {"aiv"}:
        datapath.route("ub", "ub", edge.dtype, Slot.of(0))
        return _ResidentRoutes(("ub",))
    if not datapath.aic_aiv_pairs:
        raise ModelingError("fuse_region_owner_pair_missing")
    core, lanes = datapath.aic_aiv_pairs[0]
    owners = {"aic": core, "aiv": lanes[0]}
    store = datapath.route("l0c", "ub", edge.dtype, Slot.of(owners)).path if producer == "aic" else None
    load = datapath.route("ub", "l1", edge.dtype, Slot.of(owners)).path if "aic" in consumers else None
    if (store is not None and store.unit != "fixpipe") or (load is not None and load.unit != "mte3"):
        raise ModelingError(f"fuse_region_handoff_pipe_unproven:{edge.name}")
    return _ResidentRoutes(
        ("ub", "l1") if load is not None else ("ub",),
        store.alignment_bytes if store is not None else 0, load.alignment_bytes if load is not None else 0,
    )


@dataclass(frozen=True, slots=True)
class _ResidentHandoff:
    fixpipe_bytes: int = 0
    mte3_bytes: int = 0


def _adjust_region_accesses(
    leaf: LeafExecutionProgram, removed: Mapping[int, _ResidentHandoff],
) -> LeafExecutionProgram:
    read = write = fixpipe = mte3 = 0.0
    for stage, count in leaf.stage_runs():
        for access in stage.hbm_accesses:
            if id(access) in removed:
                handoff = removed[id(access)]
                fixpipe += handoff.fixpipe_bytes * count
                mte3 += handoff.mte3_bytes * count
                if access.direction == "read":
                    read += access.dram_service_bytes * count
                else:
                    write += access.dram_service_bytes * count

    def stage_accesses(stage: LeafStageSpec) -> LeafStageSpec:
        eliminated = tuple(access for access in stage.hbm_accesses if id(access) in removed)
        if not eliminated:
            return stage
        accesses = tuple(access for access in stage.hbm_accesses if id(access) not in removed)
        moved = tuple(removed[id(access)] for access in eliminated)
        fixpipe_handoff = sum(handoff.fixpipe_bytes for handoff in moved)
        mte3_handoff = sum(handoff.mte3_bytes for handoff in moved)
        work = replace(
            stage.work,
            hbm_read_bytes=sum(access.dram_service_bytes for access in accesses if access.direction == "read"),
            hbm_write_bytes=sum(access.dram_service_bytes for access in accesses if access.direction == "write"),
            fixpipe_bytes=max(stage.work.fixpipe_bytes, fixpipe_handoff + sum(
                access.aligned_bytes for access in accesses if access.copy_pipe == "fixpipe"
            )) if fixpipe_handoff else stage.work.fixpipe_bytes,
            mte3_bytes=max(stage.work.mte3_bytes, mte3_handoff + sum(
                access.aligned_bytes for access in accesses if access.copy_pipe == "mte3"
            )) if mte3_handoff else stage.work.mte3_bytes,
        )
        return replace(stage, hbm_accesses=accesses, work=work)

    if read > leaf.total_work.hbm_read_bytes or write > leaf.total_work.hbm_write_bytes:
        raise ModelingError(f"fuse_region_hbm_transaction_billing_mismatch:{leaf.occurrence_key}")
    return replace(map_region_stages(leaf, stage_accesses), total_work=replace(
        leaf.total_work,
        hbm_read_bytes=leaf.total_work.hbm_read_bytes - read,
        hbm_write_bytes=leaf.total_work.hbm_write_bytes - write,
        fixpipe_bytes=max(leaf.total_work.fixpipe_bytes, fixpipe),
        mte3_bytes=max(leaf.total_work.mte3_bytes, mte3),
    ))


def map_region_stages(leaf: LeafExecutionProgram, transform: Callable[[LeafStageSpec], LeafStageSpec]) -> LeafExecutionProgram:
    """Map every phase stage while retaining exact periodic multiplicity."""
    def wave_stages(wave: TileWaveSpec) -> TileWaveSpec:
        def phase_stages(phase: WavePhaseSpec) -> WavePhaseSpec:
            return replace(phase, stages=tuple(map(transform, phase.stages)))

        return replace(
            wave, phases=tuple(map(phase_stages, wave.phases)),
            drain_phase=Slot(tuple(map(phase_stages, wave.drain_phase.entries))),
        )

    return replace(
        leaf, stages=tuple(map(transform, leaf.stages)), tile_waves=tuple(map(wave_stages, leaf.tile_waves)),
        branches=tuple(replace(branch, stages=tuple(map(transform, branch.stages)),
                               tile_waves=tuple(map(wave_stages, branch.tile_waves))) for branch in leaf.branches),
    )


def compile_resident_region(
    datapath: DatapathCapabilitySpec,
    leaves: tuple[LeafExecutionProgram, ...],
    transfers: tuple[ResidentTransfer, ...],
    *,
    envelope: DispatchEnvelopeSpec,
    active_parallelism: str,
    boundaries: tuple[str, ...],
    layouts: tuple[str, ...],
) -> ResidentRegion:
    """Construct a serial device schedule, retaining only checked on-chip versions."""
    if any(
        leaf.native_peer.present or leaf.total_work.hccl_bytes or leaf.total_work.aicpu_ms
        or leaf.stream_overlap.signal_events or leaf.stream_overlap.wait_events
        or any(term.pipe in _EXTERNAL_REGION_PIPES for stage, _ in leaf.stage_runs() for term in stage.work.extended)
        for leaf in leaves
    ):
        raise ModelingError("fuse_region_external_progress_required")
    modes = tuple(map(_region_leaf_mode, leaves))
    if "aic" in modes and "aiv" in modes and not (
        datapath.aic_aiv_pairs and datapath.has_l0c_to_ub and datapath.has_ub_to_l1
    ):
        raise ModelingError("fuse_region_cv_route_missing")

    for leaf in leaves:
        if leaf.memory_delta.persistent_delta_bytes:
            raise ModelingError("fuse_region_persistent_state_effect")
        if leaf.memory_delta.ub_peak_bytes == 0 and (
            leaf.total_work.total_hbm_bytes or leaf.total_work.mte2_aiv_bytes or leaf.total_work.mte3_bytes
            or any(stage.work.total_hbm_bytes or stage.work.mte2_aiv_bytes or stage.work.mte3_bytes
                   or any(access.logical_bytes for access in stage.hbm_accesses)
                   for stage, _ in leaf.stage_runs())
        ):
            raise ModelingError(f"fuse_region_ub_liveness_missing:{leaf.occurrence_key}")
    buffers = [
        LiveBufferSpec(f"phase:{index}:{pool}", pool, peak, index, index + 1,
                       owner_kind="aiv" if pool == "ub" else "aic")
        for index, leaf in enumerate(leaves)
        for pool, peak in (
            ("l1", leaf.memory_delta.l1_peak_bytes),
            ("l0a", leaf.memory_delta.l0a_peak_bytes),
            ("l0b", leaf.memory_delta.l0b_peak_bytes),
            ("l0c", leaf.memory_delta.l0c_peak_bytes),
            ("ub", leaf.memory_delta.ub_peak_bytes),
        )
    ]
    removed: list[dict[int, _ResidentHandoff]] = [{} for _ in leaves]
    reads = tuple(_region_accesses(leaf, "read") for leaf in leaves)
    writes = tuple(_region_accesses(leaf, "write") for leaf in leaves)
    for edge in transfers:
        if (not edge.consumers or len(set(edge.consumers)) != len(edge.consumers)
                or not 0 <= edge.producer < min(edge.consumers) <= max(edge.consumers) < len(leaves)):
            raise ModelingError(f"fuse_region_transfer_order_invalid:{edge.name}")
        exported = tuple(sorted(key for key in writes[edge.producer] if key[1] == edge.name))
        exported_set = set(exported)
        if (not exported or any(not exported_set <= reads[index].keys() for index in edge.consumers)
                or sum(hi - lo for _, _, lo, hi, _ in exported) != edge.size
                or len({(die, version) for die, _, _, _, version in exported}) != 1
                or any(left[3] != right[2] for left, right in pairwise(exported))):
            raise ModelingError(f"fuse_region_private_version_unproven:{edge.name}")
        accesses = tuple(
            (index, mapping[key])
            for index, mapping in ((edge.producer, writes[edge.producer]),
                                   *((idx, reads[idx]) for idx in edge.consumers))
            for key in exported
        )
        if any(count != 1 or id(access) in removed[index] for index, (access, count) in accesses):
            raise ModelingError(f"fuse_region_private_handoff_unproven:{edge.name}")
        routes = _region_routes(datapath, leaves, edge)
        for pool in routes.pools:
            for _, _, lo, hi, version in exported:
                buffers.append(LiveBufferSpec(
                    f"{edge.name}:{version}:{lo}:{hi}:{pool}", pool, hi - lo,
                    edge.producer, max(edge.consumers) + 1,
                    owner_kind="aiv" if pool == "ub" else "aic",
                    alignment_bytes=max(1, routes.store_alignment, routes.load_alignment),
                ))
        for index, (access, _) in accesses:
            store_alignment = routes.store_alignment if index == edge.producer else 0
            load_alignment = routes.load_alignment if index != edge.producer and modes[index] == "aic" else 0
            removed[index][id(access)] = _ResidentHandoff(
                ceil_div(access.logical_bytes, store_alignment) * store_alignment if store_alignment else 0,
                ceil_div(access.logical_bytes, load_alignment) * load_alignment if load_alignment else 0,
            )

    uses_simt = any(term.pipe == "simt_ops" for leaf in leaves
                    for stage, _ in leaf.stage_runs() for term in stage.work.extended)
    solution = solve_template_tile(datapath, "resident_region", TileCandidate(
        "resident_1pass", TileShape(1, 1, 1), 1, (datapath.aic_count, datapath.aiv_count),
        1, 1, tuple(buffers), uses_simt=uses_simt, owner_axis="aic" if "aic" in modes else "aiv", fused=True,
    ))
    peaks = tuple((peak.pool, peak.peak_bytes, peak.capacity_bytes) for peak in solution.pool_peaks)
    pools = {pool: (peak, budget) for pool, peak, budget in peaks}
    l1, ub = (pools.get(pool, (0, datapath.usable_bytes(pool))) for pool in ("l1", "ub"))
    phases = tuple(_adjust_region_accesses(leaf, ids) if ids else leaf
                   for leaf, ids in zip(leaves, removed, strict=True))
    handoffs = (0.0, *(envelope.paired_sync_ms if left != right else
                      envelope.aic_barrier_ms if left == "aic" else envelope.aiv_barrier_ms
                      for left, right in zip(modes[:-1], modes[1:], strict=True)))
    eliminated_bytes = sum(int(leaf.total_work.total_hbm_bytes - phase.total_work.total_hbm_bytes)
                           for leaf, phase in zip(leaves, phases, strict=True))
    proof = MegaKernelFeasibilityProof(
        True, *l1, *ub, False, True, active_parallelism, boundaries, bool(layouts), layouts, eliminated_bytes, (), peaks,
    )
    return ResidentRegion(phases, handoffs, proof)


def compile_private_l2_edge(producer: LeafExecutionProgram, consumer: LeafExecutionProgram, size: int, *, usable_bytes: int, memory_access: Slot[MemoryAccessSpec]) -> Slot[tuple[LeafExecutionProgram, LeafExecutionProgram]]:
    """Use the private-workspace cache rule for a version consumed before eviction."""
    stores, loads = _region_accesses(producer, "write"), _region_accesses(consumer, "read")
    identities = stores.keys() & loads.keys()
    if len(identities) != 1:
        return EMPTY_SLOT
    identity, = identities
    store, writes = stores[identity]
    load, reads = loads[identity]
    if writes != 1 or reads != 1 or store.logical_bytes != size or store.l2_bypass or load.l2_bypass:
        return EMPTY_SLOT
    other_demand = sum(
        count * (sum(access.aligned_bytes for access in stage.hbm_accesses
                     if access is not store and access is not load)
                 if stage.hbm_accesses else stage.work.total_hbm_bytes)
        for leaf in (producer, consumer) for stage, count in leaf.stage_runs()
    )
    peak = max(store.aligned_bytes, load.aligned_bytes) + ceil(other_demand)
    if peak > usable_bytes or not store.dram_service_bytes:
        return EMPTY_SLOT
    state = AdmissionMemoryView({store.die: usable_bytes}, memory_access=memory_access)
    _, name, base, _, version = identity
    visibility = VisibilityContract(scope="die", live_out=False, private_workspace=True)
    key = ReuseKey(store.die, name, version)
    runs = AddressRunPlan((AddressRun(base, 1, size, size),), sector_bytes=Slot.of(store.sector_bytes))
    if store.copy_pipe not in ("fixpipe", "mte3") or load.copy_pipe not in ("mte2_aic", "mte2_aiv"):
        raise ModelingError("fuse_region_private_l2_copy_pipe_invalid")
    write = MemoryAccessPattern(name, version, store.die, base, "write", store.copy_pipe, size, runs, Slot.of(key), Slot.of(peak), visibility)
    read = replace(write, direction="read", pipe=load.copy_pipe)
    for pattern, access in ((write, store), (read, load)):
        hit, miss = state.admit_access(pattern, Slot.of(access.aligned_bytes))
        if hit != access.aligned_bytes or miss:
            return EMPTY_SLOT

    def amend(leaf: LeafExecutionProgram, old: DirectionalHbmAccess) -> LeafExecutionProgram:
        new = replace(old, hit_bytes=old.aligned_bytes, miss_bytes=0, dram_service_bytes=0)

        def update(stage: LeafStageSpec) -> LeafStageSpec:
            if not any(access is old for access in stage.hbm_accesses):
                return stage
            return replace(stage, hbm_accesses=tuple(new if access is old else access for access in stage.hbm_accesses))

        return map_region_stages(leaf, update)

    return Slot.of((amend(producer, store), amend(consumer, load)))
