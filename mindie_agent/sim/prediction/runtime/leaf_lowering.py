# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compile frozen L0 leaf programs to the shared Engine."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, ItemsView, Iterator, Mapping, MutableMapping
from dataclasses import dataclass, field, replace
from functools import lru_cache
from graphlib import CycleError, TopologicalSorter
from math import inf, isfinite, isinf
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol, TypedDict, TypeGuard, Unpack, runtime_checkable

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.core.memo_scope import IdentityKey, ScopedMemo
from mindie_agent.sim.ir import ResolvedHardwareEnv
from mindie_agent.sim.ir.leaf_linkage import StreamOverlapContract
from mindie_agent.sim.ir.leaf_program import (
    DirectionalHbmAccess,
    LeafExecutionProgram,
    LeafStageSpec,
    LowerBoundFloor,
    StageRole,
    SyncEdge,
    TileWaveSpec,
    WavePhaseSpec,
)
from mindie_agent.sim.ir.memory_ledger import LeafCapacityError as _IrLeafCapacityError
from mindie_agent.sim.ir.op_enums import BusPolicy
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.runtime.stage import ProgramRuntime
from mindie_agent.sim.schema.common import ModelingError

from ..program.pipeline import PipelinePhase, PipelineTemplate, _start_template_direct
from ..program.stages import (
    IterationSeeds,
    KernelProgram,
    KernelWindow,
    NativeProgram,
    ParallelProgram,
    Program,
    Stage,
    scope_allocations,
)
from .accel_terms import (
    WAVE_DEFAULT_MAX_STEPS,
    WAVE_MAX_RESOURCES,
    WAVE_MAX_UNITS,
    PackedWavePlan,
)
from .accel_waves import run_native_periodic_waves
from .engine import Allocation, Engine, Event
from .engine_types import EventCallback, ExecutionError, Resource
from .memory_physics import HbmBusSpec, StageLimit
from .primitive_program import invocation_dispatch_ms, primitive_work
from .wave_pack import _build_packed_wave_plan_struct, _pack_wave_stage_tuple

_PIPE_ROWS = MappingProxyType({"aic": "cube", "aiv": "vector", "hccl": "link"})
_AIC_PIPES = frozenset({"cube", "mte1", "mte2_aic", "fixpipe"})
_AIV_PIPES = frozenset({"vector", "mte2_aiv", "mte3"})
_READ_PIPES = frozenset({"mte2", "mte2_aic", "mte2_aiv"})
_MS_PER_S = 1000.0
_NATIVE_WAVES_PER_PLAN = 256
_SERVICE_MODE_CACHE_SIZE = 64
_PAD_INITIALIZE_STAGE_ID = "pad_initialize"
_DUAL_FLOOR_FACTOR = 2.0
_FLOOR_COMPARE_TOL = 1e-12


@dataclass(frozen=True, slots=True)
class ServiceMode:
    role: str
    rate_per_s: float
    physical_rate_per_s: float

    @property
    def work_scale(self) -> float:
        return self.physical_rate_per_s / self.rate_per_s


@dataclass(frozen=True, slots=True)
class LeafServiceModes:
    _modes: Mapping[str, ServiceMode]

    def resolve(self, pipe: str) -> Slot[ServiceMode]:
        mode = self._modes.get(pipe)
        return Slot.of(mode) if mode is not None else EMPTY_SLOT

    def has(self, pipe: str) -> bool:
        return pipe in self._modes

    def items(self) -> ItemsView[str, ServiceMode]:
        return self._modes.items()


_ServiceModeResolver = Callable[
    [tuple[tuple[str, float], ...], tuple[tuple[str, str], ...],
     tuple[tuple[str, float], ...], tuple[tuple[str, float], ...], Slot[float]],
    LeafServiceModes,
]
_cache_service_modes: Callable[[_ServiceModeResolver], _ServiceModeResolver] = lru_cache(
    maxsize=_SERVICE_MODE_CACHE_SIZE,
)


@_cache_service_modes
def _service_modes(
    declared: tuple[tuple[str, float], ...], service_mode_roles: tuple[tuple[str, str], ...],
    physical_rates: tuple[tuple[str, float], ...], overlay_rates: tuple[tuple[str, float], ...],
    hbm_read_rate: Slot[float],
) -> LeafServiceModes:
    roles = dict(service_mode_roles)
    physical, overlay = dict(physical_rates), dict(overlay_rates)
    modes = {}
    for name, rate in declared:
        role = roles.get(name)
        if role is None:
            raise ModelingError(f"service_mode_role_required:{name}")
        nominal = physical.get(role, 0.0)
        effective = overlay.get(role, nominal)
        if nominal > 0:
            effective = min(effective, nominal)
        if not (rate > 0 and effective > 0):
            raise ModelingError(f"service_mode_rate_required:{name}:{role}")
        if name in overlay:
            rate = overlay[name]
        elif role in _READ_PIPES and name.endswith("_dram") and hbm_read_rate.present:
            rate = min(rate, hbm_read_rate.value)
        elif nominal > 0:
            rate *= effective / nominal
        modes[name] = ServiceMode(role, rate, effective)
    return LeafServiceModes(MappingProxyType(modes))


_RESOLVED_MODES = ScopedMemo[IdentityKey[ResolvedHardwareEnv], LeafServiceModes]()
_HBM_BUSES = ScopedMemo[tuple[IdentityKey[ResolvedHardwareEnv], int], HbmBusSpec]()


def resolve_leaf_service_modes(hw: ResolvedHardwareEnv) -> LeafServiceModes:
    cache = _RESOLVED_MODES.table()
    key = IdentityKey(hw)
    if key not in cache:
        cache[key] = _resolve_leaf_service_modes(hw)
    return cache[key]


def _resolve_leaf_service_modes(hw: ResolvedHardwareEnv) -> LeafServiceModes:
    if not hw.microarch.present:
        return LeafServiceModes(MappingProxyType({}))
    arch = hw.microarch.value
    overlay = hw.rate_overlay
    read = overlay.value.hbm_read_rate if overlay.present else None
    return _service_modes(
        arch.service_mode_rates_per_s, arch.service_mode_roles,
        tuple((pipe, arch.chip_pipe_rate(pipe)) for pipe, rate in arch.pipe_rates_per_s if rate > 0),
        overlay.value.rates if overlay.present else (),
        Slot.of(read.value) if read is not None and read.status == "present" else EMPTY_SLOT,
    )


class LeafAccessSubmit(Protocol):
    def __call__(
        self, engine: Engine, name: str, ready: Event, owner: str, *,
        row: str, units: tuple[int, ...], cap: float, hbm_caps: tuple[float, float], scale: float, priority: int,
        stage_limits: tuple[StageLimit, ...],
    ) -> Event: ...


LeafAccessKey = tuple[int, int]


@dataclass(frozen=True, slots=True)
class _StageTransfer:
    identity: LeafAccessKey
    submit: LeafAccessSubmit
    row: str
    units: tuple[int, ...]
    cap: float
    hbm_caps: tuple[float, float]
    hbm_rows: tuple[str, str]
    scale: float


@dataclass(frozen=True, slots=True)
class _AccessStage:
    transfers: tuple[_StageTransfer, ...]
    residual: Stage

    def bind_rank(self, binding: LeafResourceBinding) -> _AccessStage:
        return replace(self, transfers=tuple(
            replace(transfer, row=binding.row(transfer.row),
                    hbm_rows=(binding.row(transfer.hbm_rows[0]), binding.row(transfer.hbm_rows[1])))
            for transfer in self.transfers
        ), residual=binding.stage(self.residual))

    def rebind_live_accesses(self, live_accesses: Mapping[LeafAccessKey, LeafAccessSubmit]) -> _AccessStage:
        return replace(self, transfers=tuple(
            replace(transfer, submit=live_accesses[transfer.identity]) for transfer in self.transfers
        ))

    def start(self, engine: ProgramRuntime, name: str, ready: Event, *, owner: str = "") -> Event:
        if TYPE_CHECKING:
            assert isinstance(engine, Engine)
        residual = self.residual
        # Splitting a stage to resolve per-port residency must preserve the
        # aggregate limit on each physical row. Count the static share too.
        shared = tuple(
            row for row in residual.caps
            if (int(row in residual.work and residual.work[row] > 0)
                + sum(row == t.row or row in t.hbm_rows for t in self.transfers)) > 1
        )
        limits = engine.reserve_stage_limits(shared) if shared else ()
        events = [
            transfer.submit(engine, f"{name}:access{index}", ready, owner,
                            row=transfer.row, units=transfer.units, cap=transfer.cap, hbm_caps=transfer.hbm_caps,
                            scale=transfer.scale, priority=residual.priority,
                            stage_limits=tuple(limit for limit in limits
                                               if limit.source in (transfer.row, *transfer.hbm_rows)))
            for index, transfer in enumerate(self.transfers)
        ]
        if residual.work or residual.latency or residual.deliveries:
            charges = {key: residual.work[row] / residual.caps[row] for row, key in limits
                       if row in residual.work and residual.work[row] > 0}
            if charges:
                residual = replace(residual, work={**residual.work, **charges}, coupled=True)
            events.append(residual.submit(engine, f"{name}:static", (ready,),
                                          lambda items: scope_allocations(name, items), owner))
        done = events[0] if len(events) == 1 else engine.submit(f"{name}:transfers", after=tuple(events), owner=owner)
        if limits:
            engine.release_stage_limits(limits, done)
        return done


@dataclass(frozen=True, slots=True)
class _StageLowering:
    hw: ResolvedHardwareEnv
    hbm_policy: str
    local_die: int
    stream: StreamOverlapContract
    pipe_modes: LeafServiceModes
    resources: Mapping[str, Resource] = field(default_factory=dict)
    use_c11_wave_accel: bool = False
    live_accesses: Mapping[LeafAccessKey, LeafAccessSubmit] = field(default_factory=dict)

    def mode_scale(self, pipe: str, row: str) -> float:
        resolved = self.pipe_modes.resolve(pipe)
        if not resolved.present:
            return 1.0
        mode = resolved.value
        resource = self.resources.get(row) or self.resources.get(f"die:{self.local_die}:{row}")
        return resource.rate * _MS_PER_S / mode.rate_per_s if resource else mode.work_scale

    def row(self, pipe: str) -> str:
        mode = self.pipe_modes.resolve(pipe)
        if mode.present:
            pipe = mode.value.role
        if pipe == "aicpu":
            # B2a installs the physical resources and retires the host bridge.
            die_row = f"die:{self.local_die}:aicpu"
            if die_row in self.resources:
                return die_row
            return "aicpu" if "aicpu" in self.resources else "host"
        return _PIPE_ROWS.get(pipe, pipe)

    def bus(self, die: int) -> HbmBusSpec:
        buses = _HBM_BUSES.table()
        key = IdentityKey(self.hw), die
        if key in buses:
            return buses[key]
        microarch = (self.hw.microarch.value if self.hw.microarch.present else None)
        read = (microarch.hbm_read_gbps if microarch else self.hw.hbm_peak_gbps) * 1e6
        write = (microarch.hbm_write_gbps if microarch else self.hw.hbm_peak_gbps) * 1e6
        alpha = microarch.hbm_rw_alpha if microarch else 1.0
        overlay = (self.hw.rate_overlay.value if self.hw.rate_overlay.present else None)
        if overlay is not None:
            read_rate, write_rate, interleave = overlay.hbm_read_rate, overlay.hbm_write_rate, overlay.hbm_interleave_alpha
            read = read_rate.value / 1_000 if read_rate.status == "present" else read
            write = write_rate.value / 1_000 if write_rate.status == "present" else write
            alpha = interleave.value if interleave.status == "present" else alpha
        bus = buses[key] = HbmBusSpec(die, read, write, alpha)
        return bus

    def hbm(
        self, work: defaultdict[str, float], deliveries: list[tuple[str, float]],
        die: int, read: float, write: float,
    ) -> None:
        if read:
            deliveries.append((f"hbm_read@d{die}", read))
        if write:
            deliveries.append((f"hbm_write@d{die}", write))
        if not (read or write):
            return
        if self.hbm_policy == "legacy_scalar":
            work["hbm"] += read + write
            return
        bus = self.bus(die)
        row_r, row_w = bus.service_rows(read, write)
        if row_r:
            work[bus.row_r] += row_r
        if row_w:
            work[bus.row_w] += row_w

    def stage(self, stage: LeafStageSpec, edges: list[SyncEdge]) -> Stage:
        terms = stage.work
        if self.live_accesses and terms.aiv_ops_by_dtype:
            peaks = dict(self.hw.vector_peaks_tflops)
            terms = replace(terms, aiv_ops=terms.vector_time_us(peaks) * peaks["vector"] * 1e6)
        work = defaultdict(float, primitive_work(terms, self.hw))
        units = {}
        if stage.work.aicpu_ms:
            aicpu_row = self.row("aicpu")
            work[aicpu_row] = work.pop("host")
            units[aicpu_row] = "ms"
        deliveries = [(term.counter_id, term.amount) for term in stage.deliveries]
        link_by_dir: dict[str, float] = defaultdict(float)
        for term in stage.work.extended:
            if not term.amount:
                continue
            if term.fabric.present:
                port = term.fabric.value.port
                port_row = port.engine_resource_name
                if port_row in self.resources:
                    work[port_row] += term.amount
                    units[port_row] = term.unit
                else:
                    link_by_dir[port.direction] += term.amount
            else:
                row = self.row(term.pipe)
                work[row] += term.amount * self.mode_scale(term.pipe, row)
                units[row] = term.unit
        if link_by_dir:
            work["link"] += max(link_by_dir.values())
            units["link"] = "bytes"
        transfers: list[tuple[DirectionalHbmAccess, LeafAccessSubmit]] = []
        explicit_copy_pipes = frozenset(work)
        if stage.hbm_accesses:
            # Reverse direction only within a simultaneous per-die transfer.
            # Live accesses are bound separately after L2 settlement.
            by_die: defaultdict[int, tuple[float, float]] = defaultdict(lambda: (0.0, 0.0))
            for access in stage.hbm_accesses:
                if (submit := self.live_accesses.get((id(stage), id(access)))) is not None:
                    transfers.append((access, submit))
                    continue
                read, write = by_die[access.die]
                if access.direction == "read":
                    read += access.dram_service_bytes
                else:
                    write += access.dram_service_bytes
                by_die[access.die] = read, write
                copy_row = self.row(access.copy_pipe)
                if access.aligned_bytes and copy_row not in explicit_copy_pipes:
                    work[copy_row] += access.aligned_bytes * self.mode_scale(access.copy_pipe, copy_row)
                if access.hit_bytes and not (access.l2_bypass or access.l2_hits_on_copy_pipe):
                    work["l2"] += access.hit_bytes
            for die, (read, write) in by_die.items():
                self.hbm(work, deliveries, die, read, write)
        else:
            self.hbm(work, deliveries, self.local_die, stage.work.hbm_read_bytes, stage.work.hbm_write_bytes)
        placement = {
            row: partition for row in work
            if (partition := self.partition(row))
        }
        explicit_placement: dict[str, tuple[int, ...]] = {}
        for term_placement in stage.placement:
            row = self.row(term_placement.pipe)
            explicit_placement[row] = tuple(sorted(set(explicit_placement.get(row, ())) | set(term_placement.units)))
        placement.update(explicit_placement)
        caps: dict[str, float] = {}
        for cap in stage.caps:
            pipe_name = cap.pipe_name
            row = self.row(pipe_name)
            active = len(placement[row]) if row in placement else 0
            rate = (cap.resolved_chip_rate(self.hw.microarch.value, active_units=active or "installed")
                    if cap.rate_scope != "chip_total" and self.hw.microarch.present else cap.max_rate)
            for row, physical_cap in self.cap_rows(pipe_name, rate, stage):
                caps[row] = min(caps[row], physical_cap) if row in caps else physical_cap
        if stage.work.aicpu_ms and (resource := self.resources.get(aicpu_row)):
            single_core_rate = resource.rate / resource.units
            caps[aicpu_row] = min(caps.get(aicpu_row, single_core_rate), single_core_rate)
        bound: list[_StageTransfer] = []
        for access, submit in transfers:
            row = self.row(access.copy_pipe)
            bus = self.bus(access.die)
            bound.append(_StageTransfer(
                (id(stage), id(access)), submit, row, placement.get(row, self.partition(row)),
                caps.get(row, inf),
                (caps.get(bus.row_r, inf), caps.get(bus.row_w, inf)), (bus.row_r, bus.row_w),
                self.mode_scale(access.copy_pipe, row),
            ))
        # Replace the copy's static service as well as its DRAM rows. Other
        # work and buffer lifetimes remain attached to the original stage.
        static_rows = {self.row(access.copy_pipe) for access in stage.hbm_accesses
                       if (id(stage), id(access)) not in self.live_accesses} if bound else set()
        for (access, _), transfer in zip(transfers, bound, strict=True):
            if transfer.row not in static_rows:
                work.pop(transfer.row, None)
            elif transfer.row in explicit_copy_pipes:
                work[transfer.row] -= access.aligned_bytes * transfer.scale
                if work[transfer.row] <= 0:
                    work.pop(transfer.row)
        acquire, free = _allocations(stage)
        cohort = (stage.cohort.value if stage.cohort.present else None)
        lowered = Stage(
            stage.stage_id, work=work, after=tuple(edge.src_stage for edge in edges if not edge.iteration_lag),
            latency=stage.latency_ms, caps=caps, acquire=() if bound else acquire, free=() if bound else free,
            placement=placement,
            previous=tuple(edge.src_stage for edge in edges if edge.iteration_lag == 1),
            previous_lags=tuple((edge.src_stage, edge.iteration_lag) for edge in edges if edge.iteration_lag > 1),
            coupled=stage.coupled, priority=stage.priority, keep_empty=stage.keep_empty,
            work_units=units, cohort_size=cohort.cohort_size if cohort else 1,
            cohort_widened=tuple(self.row(pipe) for pipe in cohort.widened_pipes) if cohort else (),
            cohort_members={self.row(pipe): masks for pipe, masks in cohort.member_units} if cohort else {},
            deliveries=tuple(deliveries), latency_from_first_service=stage.latency_from_first_service,
            execution_origin=stage,
        )
        if not bound:
            return lowered
        # The outer stage holds buffers until both static work and all live copies finish.
        return Stage(
            lowered.name, after=lowered.after, previous=lowered.previous, previous_lags=lowered.previous_lags,
            priority=lowered.priority, acquire=acquire, free=free,
            program=Slot.of(_AccessStage(tuple(bound), lowered)),
        )

    def cap_rows(self, pipe: str, rate: float, stage: LeafStageSpec) -> Iterator[tuple[str, float]]:
        if pipe not in {"hbm_r", "hbm_w"}:
            row = self.row(pipe)
            yield row, rate * self.mode_scale(pipe, row)
        elif self.hbm_policy == "legacy_scalar":
            yield "hbm", rate
        else:
            direction = "read" if pipe == "hbm_r" else "write"
            dies = {a.die for a in stage.hbm_accesses if a.direction == direction} or {self.local_die}
            for die in sorted(dies):
                bus = self.bus(die)
                if direction == "read":
                    yield bus.row_r, rate / bus.read_bytes_per_ms
                else:
                    yield bus.row_w, rate / bus.write_bytes_per_ms

    def partition(self, row: str) -> tuple[int, ...]:
        if row in _AIC_PIPES or row.startswith(("mte1_", "mte2_aic_")):
            return self.stream.aic_core_partition
        if row in _AIV_PIPES or row.startswith(("mte2_aiv_", "mte3_", "reg_", "ub_", "pipe_", "simt")):
            return self.stream.aiv_core_partition
        return ()

    def stages(
        self, stages: tuple[LeafStageSpec, ...], edges: tuple[SyncEdge, ...], *,
        lag_sources: frozenset[str] = frozenset(),
    ) -> tuple[Stage, ...]:
        by_id = {stage.stage_id: stage for stage in stages}
        if len(by_id) != len(stages):
            raise ValueError("leaf_stage_ids_must_be_unique")
        if not edges:
            return tuple(self.stage(stage, []) for stage in stages)
        incoming: dict[str, list[SyncEdge]] = {stage_id: [] for stage_id in by_id}
        order: TopologicalSorter[str] = TopologicalSorter({stage_id: () for stage_id in by_id})
        for edge in edges:
            if edge.iteration_lag < 0:
                raise ValueError("leaf_iteration_lag_negative")
            if edge.dst_stage not in by_id:
                raise ModelingError(f"leaf_dependency_stage_missing:{edge.dst_stage}")
            if edge.src_stage not in by_id and not (edge.iteration_lag and edge.src_stage in lag_sources):
                raise ModelingError(f"leaf_dependency_stage_missing:{edge.src_stage}")
            incoming[edge.dst_stage].append(edge)
            if not edge.iteration_lag:
                order.add(edge.dst_stage, edge.src_stage)
        try:
            return tuple(self.stage(by_id[name], incoming[name]) for name in order.static_order())
        except CycleError as exc:
            raise ModelingError("leaf_zero_lag_cycle") from exc

    def phase(self, phase: WavePhaseSpec, lag_sources: frozenset[str]) -> PipelinePhase:
        stages = self.stages(phase.stages, phase.sync_edges, lag_sources=lag_sources)
        return PipelinePhase(phase.phase_id, stages, phase.repeat_count)

    def wave(self, wave: TileWaveSpec) -> _WaveProgram:
        lag_sources = frozenset(stage.stage_id for phase in wave.phases for stage in phase.stages)
        phases = [self.phase(phase, lag_sources) for phase in wave.phases]
        drain = self.phase(wave.drain_phase.value, lag_sources) if wave.drain_phase.present else None
        if drain and (drain.count != 1 or any(stage.previous_lags for stage in drain.stages)):
            raise ValueError("leaf_wave_drain_requires_single_iteration")
        bindings: dict[str, dict[str, str]] = {
            alloc.name: {"name": alloc.name, "scope": "panel" if alloc.lifetime == "stage" else alloc.lifetime}
            for phase in (*wave.phases, *wave.drain_phase.entries)
            for stage in phase.stages for alloc in stage.allocations
        }
        return _WaveProgram(
            tuple(PipelineTemplate(
                core, wave.slots_depth, tuple(phases), drain=drain.stages if drain else (),
                bindings=tuple(bindings.values()),
            ) for core in wave.owner_cores),
            wave.wave_repeats, self.use_c11_wave_accel,
        )


def _allocations(stage: LeafStageSpec) -> tuple[tuple[Allocation, ...], tuple[Allocation, ...]]:
    acquire, free = [], []
    for term in stage.allocations:
        alloc = Allocation(term.name, term.pool, term.size_bytes, term.units)
        if term.action == "acquire":
            acquire.append(alloc)
            if term.lifetime == "stage":
                free.append(alloc)
        elif alloc not in free:
            free.append(alloc)
    return tuple(acquire), tuple(free)


def native_disabled_reason(engine: Engine) -> str:
    reason = engine.accel_reason
    return reason if isinstance(reason, str) and reason else "no_native_window"


@dataclass(slots=True)
class LeafNativeStatus:
    wave_used: bool = False
    wave_reason: str = ""
    used: bool = False
    disabled_reason: str = ""


def _template_has_fifo_retirement(template: PipelineTemplate) -> bool:
    """True when per-stage serialization guarantees FIFO tile completion order."""
    active_phases = [phase for phase in template.phases if phase.count > 0]
    if not active_phases:
        return True
    prev_sinks: set[str] | None = None
    for phase in active_phases:
        names = {st.name for st in phase.stages}
        if not names:
            return False
        if prev_sinks is not None and not prev_sinks.issubset(names):
            return False
        consumed = {dep for st in phase.stages for dep in st.after}
        prev_sinks = names - consumed or names
    return True


def _passive_latency_end(engine: Engine, task_seq: int) -> Slot[float]:
    """Return completion time if ``task_seq`` is a pure passive latency-only task."""
    passive = engine._tasks[task_seq]
    event = passive.event
    if (passive.remaining or passive.demand or passive.latency <= 0 or passive.latency_from_first_service
            or event.started is None or passive.callback.present or passive.start_observer.present
            or passive.acquire or passive.free or passive.deliveries or passive.hbm_accounting
            or passive.metadata or event._callbacks or event in engine._active_until
            or any(task.waiting < 2 for seq in event._waiters if (task := engine._tasks.get(seq)) is not None)):
        return EMPTY_SLOT
    end_t = event.started + passive.latency
    return Slot.of(end_t) if isfinite(end_t) else EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class _WaveProgram:
    templates: tuple[PipelineTemplate, ...]
    repeats: int
    use_c11_wave_accel: bool
    native_status: Slot[LeafNativeStatus] = EMPTY_SLOT

    def pack(self, engine: Engine, repeats: int) -> Slot[PackedWavePlan]:
        resources = engine.resources
        used_res = {
            rname
            for template in self.templates
            for stage in (
                *(st for phase in template.phases for st in phase.stages),
                *template.drain,
            )
            for rname, amt in stage.work.items()
            if amt > 0.0
        }
        res_names = tuple(name for name in resources if name in used_res)
        if not res_names and resources:
            res_names = (next(iter(resources)),)
        cores = tuple(template.owner for template in self.templates)
        n_cores = max(cores) + 1
        slots = self.templates[0].slots
        if (not 0 < len(res_names) <= WAVE_MAX_RESOURCES or min(cores) < 0
                or n_cores > WAVE_MAX_UNITS or len(set(cores)) != len(cores)
                or repeats * sum(phase.count for template in self.templates
                                 for phase in template.phases) > WAVE_DEFAULT_MAX_STEPS):
            return EMPTY_SLOT
        arrays: dict[str, list[int | float]] = {name: [] for name in (
            "wsig_prun_off", "wsig_prun_len", "wsig_drain_phase", "prun_phase", "prun_count",
            "phase_stage_off", "phase_stage_len", "phase_stages", "st_name_id", "st_coupled",
            "st_latency", "st_link_off", "st_link_len", "st_after_off", "st_after_len",
            "st_prev_off", "st_prev_len", "st_deliv_off", "st_deliv_len", "lnk_res",
            "lnk_work", "lnk_cap", "lnk_placed", "after_local", "prev_name_id", "deliv_ctr", "deliv_amt",
        )}
        res_index = {name: index for index, name in enumerate(res_names)}
        name_ids: dict[str, int] = {}
        counters: dict[str, int] = {}
        placed: dict[int, dict[int, tuple[int, ...]]] = {}
        wave = [-1] * n_cores

        def pack_phase(stages: tuple[Stage, ...], template: PipelineTemplate, *, fifo_slot_depth: int) -> Slot[int]:
            owned: dict[str, tuple[int, ...]] = {}
            for stage in stages:
                if stage.acquire or stage.free or stage.cohort_size != 1 or stage.metadata:
                    return EMPTY_SLOT
                for row, units in stage.placement.items():
                    if owned.setdefault(row, units) != units:
                        return EMPTY_SLOT
            rows: set[int] = set()
            span = _pack_wave_stage_tuple(
                stages, Slot.of(owned), template.owner, res_index, engine._hbm_bus_aliases,
                resources, WAVE_MAX_UNITS, rows, name_ids, counters, arrays,
                fifo_slot_depth=fifo_slot_depth,
            )
            if not span.present:
                return EMPTY_SLOT
            for index in rows:
                units = owned[res_names[index]]
                by_core = placed.setdefault(index, {})
                if by_core.setdefault(template.owner, units) != units:
                    return EMPTY_SLOT
            phase = len(arrays["phase_stage_off"])
            arrays["phase_stage_off"].append(span.value[0])
            arrays["phase_stage_len"].append(span.value[1])
            return Slot.of(phase)

        for signature, template in enumerate(self.templates):
            if template.slots != slots or template.setup or template.setup_ms or template.minimum_ms:
                return EMPTY_SLOT
            fifo_depth = template.slots if _template_has_fifo_retirement(template) else 0
            wave[template.owner] = signature
            arrays["wsig_prun_off"].append(len(arrays["prun_phase"]))
            arrays["wsig_prun_len"].append(len(template.phases))
            for phase in template.phases:
                packed = pack_phase(phase.stages, template, fifo_slot_depth=fifo_depth)
                if not packed.present:
                    return EMPTY_SLOT
                arrays["prun_phase"].append(packed.value)
                arrays["prun_count"].append(phase.count)
            drain = pack_phase(template.drain, template, fifo_slot_depth=0)
            if not drain.present:
                return EMPTY_SLOT
            arrays["wsig_drain_phase"].append(drain.value)
        if not name_ids:
            return EMPTY_SLOT
        offsets = [0]
        units_flat: list[int] = []
        for core in range(n_cores):
            for index in range(len(res_names)):
                units_flat.extend(placed.get(index, {}).get(core, ()))
                offsets.append(len(units_flat))
        return Slot.of(_build_packed_wave_plan_struct(
            n_cores, repeats, len(self.templates), len(name_ids), res_names, tuple(counters), cores,
            wave * repeats, offsets, units_flat, arrays, slots_depth=slots,
            res_units=tuple(resources[name].units for name in res_names),
            res_policies=tuple(resources[name].policy for name in res_names),
            hbm_bus_aliases=tuple(sorted(engine._hbm_bus_aliases.items())),
        ))

    def run_native(self, engine: Engine, repeats: int, plans: dict[int, Slot[PackedWavePlan]]) -> str:
        backend = engine._accel.value if engine._accel.present else None
        if backend is None or backend.closed:
            return native_disabled_reason(engine)
        if engine._trace_maxlen or engine._wave_recorder.present or engine._observers:
            return "wave_observer_requires_stage_events"
        if (not isinf(engine._active_horizon) or engine._periodic_runs
                or engine._live_read_step_rec.present or engine.state_ledger.present
                or backend.applying):
            return "wave_incompatible_engine_state"
        if (engine._ready_heap or engine._completable or engine._releases
                or len(engine._active) > 1 or engine._deferred_wave_hooks or engine._has_sibling_wave_hooks):
            return "wave_shared_frontier"
        passive_ends: list[tuple[float, int]] = []
        passive_seqs: set[int] = set()
        if engine._active:
            seq = next(iter(engine._active))
            end_slot = _passive_latency_end(engine, seq)
            if not end_slot.present:
                return "wave_shared_frontier"
            passive_seqs.add(seq)
            passive_ends.append((end_slot.value, seq))
        break_t = passive_ends[0][0] if passive_ends else inf
        if repeats not in plans:
            plans[repeats] = self.pack(engine, repeats)
        packed = plans[repeats]
        if not packed.present:
            return "wave_plan_ineligible"
        # Inspect the live frontier only for an executable wave. Packing is pure
        # and cached, whereas the blocked queue can hold the entire layer stack.
        if any(seq not in passive_seqs and (task.event.started is not None or not task.waiting)
               for seq, task in engine._tasks.items()):
            return "wave_shared_frontier"
        plan = packed.value
        result = run_native_periodic_waves(engine, plan, break_t=break_t)
        if not result.present:
            return "wave_native_unavailable" if not backend.wave_arena.present else "wave_native_rejected"
        end, _, _, steps, completed, sequence, _, busy, serviced, delivered = result.value
        engine.now = end
        engine.busy_ms.update(zip(plan.res_names, busy, strict=True))
        engine.serviced.update(zip(plan.res_names, serviced, strict=True))
        engine.delivered.update(zip(plan.counter_names, delivered, strict=True))
        engine.advance_steps += steps
        engine.completed_count += completed
        engine._sequence = sequence
        backend.cohort_checked_seq = sequence
        backend.native_steps += steps
        backend.native_calls += 1
        backend.native_epochs_executed += 1
        wave_steps = engine._accel_telemetry.get("native_wave_steps", 0)
        if type(wave_steps) is not int:
            raise ModelingError("native_wave_steps_not_int")
        engine._accel_telemetry["native_wave_steps"] = wave_steps + steps
        backend.made_progress = True
        backend.seeded = False
        for end_t, seq in sorted(passive_ends):
            if end_t <= end:
                passive = engine._tasks.get(seq)
                if passive is None:
                    continue
                if seq in engine._native_slots:
                    backend.release(engine, seq)
                    engine._native_seqs.discard(seq)
                    if engine._native_active > 0:
                        engine._native_active -= 1
                engine._complete(passive, moment=Slot.of(end_t))
        return ""

    def start(self, engine: ProgramRuntime, name: str, ready: Event, *, owner: str = "") -> Event:
        # Submit on the live Engine frontier so native service, releases and
        # observer records share the same solver timestamps.
        if TYPE_CHECKING:
            assert isinstance(engine, Engine)
        complete = engine.future(f"{name}:complete")
        plans: dict[int, Slot[PackedWavePlan]] = {}
        try_native = self.use_c11_wave_accel or (
            engine._accel.present
            and engine._accel.value.mode != "python"
            and self.repeats * sum(phase.count for template in self.templates for phase in template.phases) >= 2
        )

        def issue(index: int, dependency: Event) -> None:
            nonlocal issue
            if index == self.repeats:
                # Release the recursive callback once the last wave retires.
                del issue
                engine.resolve(complete)
                return
            accel = engine._accel.value if engine._accel.present else None
            if try_native and accel is not None and accel.applying:
                def _deferred(idx: int = index, dep: Event = dependency) -> None:
                    issue(idx, dep)

                engine._deferred_wave_hooks.append(_deferred)
                return
            label = f"{name}:wave{index}"

            def next_wave(event: Event) -> None:
                issue(index + 1, event)

            if try_native:
                repeats = min(self.repeats - index, _NATIVE_WAVES_PER_PLAN)
                reason = self.run_native(engine, repeats, plans)
                if self.use_c11_wave_accel or not reason:
                    engine._accel_telemetry["wave_disabled_reason"] = reason
                if self.native_status.present:
                    status = self.native_status.value
                    status.wave_used |= not reason
                    if reason and self.use_c11_wave_accel:
                        status.wave_reason = reason
                if not reason:
                    if index + repeats == self.repeats:
                        del issue
                        engine.resolve(complete)
                        return

                    def next_batch(event: Event) -> None:
                        issue(index + repeats, event)

                    engine.submit(f"{label}:join", after=(dependency,), owner=owner,
                                  on_complete=next_batch, native_hook=True)
                    return
            events = tuple(_start_template_direct(
                engine, template, f"{label}:core{template.owner}", dependency, owner,
            ) for template in self.templates)
            engine.submit(f"{label}:join", after=events, owner=owner,
                          on_complete=next_wave, native_hook=True)

        def begin(event: Event) -> None:
            issue(0, event)

        engine.submit(f"{name}:begin", after=(ready,), owner=owner, on_complete=begin, native_hook=True)
        return complete


@dataclass(frozen=True, slots=True)
class _SerialProgram:
    programs: tuple[Program, ...]

    def start(self, engine: ProgramRuntime, name: str, ready: Event, *, owner: str = "") -> Event:
        if TYPE_CHECKING:
            assert isinstance(engine, Engine)
        for i, program in enumerate(self.programs):
            ready = program.start(engine, f"{name}:{i}", ready, owner=owner)
        return ready


@dataclass(frozen=True, slots=True)
class _FloorProgram:
    program: Program
    floor: LowerBoundFloor

    def start(self, engine: ProgramRuntime, name: str, ready: Event, *, owner: str = "") -> Event:
        if TYPE_CHECKING:
            assert isinstance(engine, Engine)
        minimum = max(self.floor.minimum_ms, self.floor.dispatch_floor_ms, self.floor.barrier_floor_ms)
        origin = (StageRole.LAUNCH if minimum == self.floor.dispatch_floor_ms else
                  StageRole.SYNC if minimum == self.floor.barrier_floor_ms else StageRole.WORK)
        observation = engine.submit(
            f"{name}:floor", after=(ready,), latency=minimum, owner=owner, execution_origin=origin,
        ) if minimum else None
        if self.floor.setup_ms:
            ready = engine.submit(f"{name}:setup", after=(ready,), latency=self.floor.setup_ms, owner=owner)
        done = self.program.start(engine, name, ready, owner=owner)
        if observation is None:
            return done
        return engine.submit(f"{name}:complete", after=(done, observation), owner=owner)


@dataclass(frozen=True, slots=True)
class _CausalDualLaunchProgram:
    """Two causally chained device launches (``MemSet -> PadV3``), each with its own floor and issue."""

    first: Program
    second: Program
    single_floor_ms: float
    second_issue_ms: float
    die: int
    captured: bool
    second_floor_ms: Slot[float] = EMPTY_SLOT

    def bind_rank(self, binding: LeafResourceBinding) -> _CausalDualLaunchProgram:
        bound_die = self.die
        for physical in binding.resource_names.values():
            if physical.startswith("die:"):
                parts = physical.split(":", 2)
                if len(parts) >= 2 and parts[1].isdigit():
                    bound_die = int(parts[1])
                    break
        return replace(
            self,
            first=_bind_rank_program(self.first, binding),
            second=_bind_rank_program(self.second, binding),
            die=bound_die,
        )

    def start(self, engine: ProgramRuntime, name: str, ready: Event, *, owner: str = "") -> Event:
        if TYPE_CHECKING:
            assert isinstance(engine, Engine)
        first_floor = LowerBoundFloor(
            minimum_ms=self.single_floor_ms,
            provenance="hardware_invocation" if self.single_floor_ms else "none",
        )
        first_done = _FloorProgram(self.first, first_floor).start(engine, f"{name}:memset", ready, owner=owner)
        second_ready = first_done
        if self.second_issue_ms:
            if self.captured:
                row = f"die:{self.die}:stars_issue"
                if row not in engine.resources:
                    engine.extend((Resource(row, 1.0, "ms", "fifo"),))
                second_ready = engine.submit(
                    f"{name}:padv3:graph_task_issue", {row: self.second_issue_ms},
                    after=(first_done,), owner=owner, execution_origin=StageRole.LAUNCH,
                )
            else:
                second_ready = engine.submit(
                    f"{name}:padv3:launch_issue", after=(first_done,),
                    latency=self.second_issue_ms, owner=owner, execution_origin=StageRole.LAUNCH,
                )
        pad_floor_ms = self.second_floor_ms.value_or(self.single_floor_ms)
        second_floor = LowerBoundFloor(
            minimum_ms=pad_floor_ms,
            provenance="hardware_invocation" if pad_floor_ms else "none",
        )
        return _FloorProgram(self.second, second_floor).start(engine, f"{name}:padv3", second_ready, owner=owner)


def _branch(
    stages: tuple[LeafStageSpec, ...], edges: tuple[SyncEdge, ...],
    waves: tuple[TileWaveSpec, ...], lowering: _StageLowering,
) -> Program:
    programs: list[Program] = []
    if stages:
        programs.append(KernelProgram(lowering.stages(stages, edges)))
    programs.extend(lowering.wave(wave) for wave in waves)
    if len(programs) == 1:
        return programs[0]
    return _SerialProgram(tuple(programs))


NativePeerBinder = Callable[[LeafExecutionProgram, ResolvedHardwareEnv], NativeProgram]


_INITIAL_ITERATION = 0


class _LeafStartOptions(TypedDict, total=False):
    stream_events: MutableMapping[str, Event]
    native_status: LeafNativeStatus
    iterations: int
    start_iteration: int
    iteration_seeds: IterationSeeds


class _LeafLoweringOptions(TypedDict, total=False):
    bind_native_peer: NativePeerBinder
    live_accesses: Mapping[LeafAccessKey, LeafAccessSubmit]
    rank_resources: Mapping[str, Resource]


@runtime_checkable
class _PeerLaunch(Protocol):
    def start_with_handles(self, engine: Engine, name: str, ready: Event) -> Event: ...


def _is_engine_program(program: Program | NativeProgram) -> TypeGuard[Program]:
    return not isinstance(program, _PeerLaunch)


@dataclass(frozen=True, slots=True)
class LeafResourceBinding:
    """Bind a leaf's declared pipe and pool names to one physical rank."""

    resources: Mapping[str, Resource]
    resource_names: Mapping[str, str]
    pool_names: Mapping[str, str]
    link_bytes_by_resource: Mapping[str, float] = field(default_factory=dict)
    source_link_bytes: float = 0.0

    def row(self, name: str) -> str:
        physical = self.resource_names.get(name, name)
        if ":" not in physical or physical not in self.resources:
            raise ModelingError(f"cohort_resource_missing:{physical}")
        return physical

    def stage(self, stage: Stage) -> Stage:
        def buffers(items: tuple[Allocation, ...]) -> tuple[Allocation, ...]:
            return tuple(replace(item, pool=self.pool_names.get(item.pool, item.pool)) for item in items)

        routed_link = "link" in stage.work and bool(self.link_bytes_by_resource)
        omit_link = routed_link or stage.work.get("link") == 0
        bound_work = {self.row(name): value for name, value in stage.work.items()
                      if not (omit_link and name == "link")}
        caps = {self.row(name): value for name, value in stage.caps.items()
                if not (omit_link and name == "link")}
        units = {self.row(name): unit for name, unit in stage.work_units.items()
                 if not (omit_link and name == "link")}
        if routed_link:
            if not self.source_link_bytes:
                raise ModelingError("leaf_routed_stage_requires_source_link_bytes")
            for name, amount in self.link_bytes_by_resource.items():
                scale = amount / self.source_link_bytes
                row = self.row(name)
                bound_work[row] = stage.work["link"] * scale
                units[row] = "bytes"
                if "link" in stage.caps:
                    caps[row] = stage.caps["link"] * scale
        return replace(
            stage, work=bound_work, caps=caps,
            placement={self.row(name): units for name, units in stage.placement.items()},
            work_units=units,
            cohort_widened=tuple(self.row(name) for name in stage.cohort_widened),
            cohort_members={self.row(name): units for name, units in stage.cohort_members.items()},
            acquire=buffers(stage.acquire), free=buffers(stage.free),
            program=Slot.of(stage.program.value.bind_rank(self))
            if stage.program.present and isinstance(stage.program.value, _AccessStage) else stage.program,
        )

    def phase(self, phase: PipelinePhase) -> PipelinePhase:
        return replace(
            phase, stages=tuple(map(self.stage, phase.stages)),
            residue_stages=tuple(tuple(map(self.stage, residue)) for residue in phase.residue_stages),
        )

    def template(self, template: PipelineTemplate) -> PipelineTemplate:
        return replace(
            template, phases=tuple(map(self.phase, template.phases)),
            motif_phases=tuple(map(self.phase, template.motif_phases)),
            setup=tuple(map(self.stage, template.setup)), drain=tuple(map(self.stage, template.drain)),
        )


@runtime_checkable
class _RankBindableProgram(Protocol):
    def bind_rank(self, binding: LeafResourceBinding) -> Program: ...


def _bind_rank_program(program: Program, binding: LeafResourceBinding) -> Program:
    if isinstance(program, KernelProgram):
        return replace(program, stages=tuple(map(binding.stage, program.stages)))
    if isinstance(program, (ParallelProgram, _SerialProgram)):
        return replace(program, programs=tuple(_bind_rank_program(child, binding) for child in program.programs))
    if isinstance(program, _WaveProgram):
        return replace(program, templates=tuple(map(binding.template, program.templates)))
    if isinstance(program, _RankBindableProgram):
        return program.bind_rank(binding)
    raise ModelingError(f"leaf_rank_binding_unsupported:{type(program).__name__}")


def _rebind_stage_live_accesses(
    stage: Stage, live_accesses: Mapping[LeafAccessKey, LeafAccessSubmit],
) -> Stage:
    if stage.program.present and isinstance(stage.program.value, _AccessStage):
        return replace(stage, program=Slot.of(stage.program.value.rebind_live_accesses(live_accesses)))
    return stage


def _rebind_stage_tuple_live_accesses(
    stages: tuple[Stage, ...], live_accesses: Mapping[LeafAccessKey, LeafAccessSubmit],
) -> tuple[Stage, ...]:
    if not any(st.program.present and isinstance(st.program.value, _AccessStage) for st in stages):
        return stages
    return tuple(_rebind_stage_live_accesses(st, live_accesses) for st in stages)


def _rebind_phase_live_accesses(
    phase: PipelinePhase, live_accesses: Mapping[LeafAccessKey, LeafAccessSubmit],
) -> PipelinePhase:
    stages = _rebind_stage_tuple_live_accesses(phase.stages, live_accesses)
    residues = tuple(_rebind_stage_tuple_live_accesses(res, live_accesses) for res in phase.residue_stages)
    if stages is phase.stages and all(new is old for new, old in zip(residues, phase.residue_stages, strict=True)):
        return phase
    return replace(phase, stages=stages, residue_stages=residues)


def _rebind_template_live_accesses(
    template: PipelineTemplate, live_accesses: Mapping[LeafAccessKey, LeafAccessSubmit],
) -> PipelineTemplate:
    phases = tuple(_rebind_phase_live_accesses(p, live_accesses) for p in template.phases)
    motifs = tuple(_rebind_phase_live_accesses(p, live_accesses) for p in template.motif_phases)
    setup = _rebind_stage_tuple_live_accesses(template.setup, live_accesses)
    drain = _rebind_stage_tuple_live_accesses(template.drain, live_accesses)
    if (setup is template.setup and drain is template.drain
            and all(new is old for new, old in zip(phases, template.phases, strict=True))
            and all(new is old for new, old in zip(motifs, template.motif_phases, strict=True))):
        return template
    return replace(template, phases=phases, motif_phases=motifs, setup=setup, drain=drain)


def _rebind_program_live_accesses(
    program: Program, live_accesses: Mapping[LeafAccessKey, LeafAccessSubmit],
) -> Program:
    match program:
        case KernelProgram():
            stages = _rebind_stage_tuple_live_accesses(program.stages, live_accesses)
            return program if stages is program.stages else replace(program, stages=stages)
        case ParallelProgram() | _SerialProgram():
            children = tuple(_rebind_program_live_accesses(child, live_accesses) for child in program.programs)
            if all(new is old for new, old in zip(children, program.programs, strict=True)):
                return program
            return replace(program, programs=children)
        case _WaveProgram():
            templates = tuple(_rebind_template_live_accesses(t, live_accesses) for t in program.templates)
            if all(new is old for new, old in zip(templates, program.templates, strict=True)):
                return program
            return replace(program, templates=templates)
        case _AccessStage():
            return program.rebind_live_accesses(live_accesses)
        case _:
            return program


def _bind_native_status(program: Program, status: LeafNativeStatus) -> Program:
    if isinstance(program, _WaveProgram):
        return replace(program, native_status=Slot.of(status))
    if isinstance(program, (ParallelProgram, _SerialProgram)):
        return replace(program, programs=tuple(_bind_native_status(child, status) for child in program.programs))
    return program


@dataclass(frozen=True, slots=True)
class _ScalarHbmBinding:
    """Original transfers retained until the physical rank declares its buses."""

    lowering: _StageLowering
    buses: tuple[HbmBusSpec, ...]


@dataclass(frozen=True, slots=True)
class LoweredLeafProgram:
    """Engine executable with its exact L0 source, buses and stream linkage."""

    source: LeafExecutionProgram
    program: Program | NativeProgram
    buses: tuple[HbmBusSpec, ...]
    stream_event_ms: float
    dispatch_ms: float = 0.0
    _resource_lowering: Slot[_StageLowering] = EMPTY_SLOT
    _scalar_binding: Slot[_ScalarHbmBinding] = EMPTY_SLOT

    def rebind_live_accesses(self, live_accesses: Mapping[LeafAccessKey, LeafAccessSubmit]) -> LoweredLeafProgram:
        """Swap per-occurrence live-transfer callables onto a cached lowered program."""
        if not live_accesses or not _is_engine_program(self.program):
            return self
        program = _rebind_program_live_accesses(self.program, live_accesses)
        return self if program is self.program else replace(self, program=program)

    def bind_resources(self, resources: Mapping[str, Resource]) -> LoweredLeafProgram:
        if not self._resource_lowering.present:
            return self
        lowering = replace(self._resource_lowering.value, resources=resources)
        return replace(self, program=_lower_stage_program(self.source, lowering), _resource_lowering=EMPTY_SLOT)

    def bind_rank(self, binding: LeafResourceBinding) -> LoweredLeafProgram:
        """Bind all finite stage declarations before they enter the shared engine."""
        leaf = self
        if self._scalar_binding.present:
            # A scalar replay and a directional peer on one die must debit
            # the same controller. Re-lower the typed read/write split and
            # physical caps only when the rank explicitly binds a bus.
            scalar = self._scalar_binding.value
            if any(row in binding.resource_names for bus in scalar.buses for row in (bus.row_r, bus.row_w)):
                leaf = replace(
                    self, buses=scalar.buses, _scalar_binding=EMPTY_SLOT,
                    _resource_lowering=Slot.of(replace(scalar.lowering, hbm_policy="coupled_directional")),
                )
        leaf = leaf.bind_resources(binding.resources)
        if not _is_engine_program(leaf.program):
            raise ModelingError("leaf_native_peer_requires_cohort_launch")
        return replace(
            leaf, program=_bind_rank_program(leaf.program, binding),
            buses=tuple(replace(bus, row_r=binding.row(bus.row_r), row_w=binding.row(bus.row_w)) for bus in leaf.buses),
        )

    def start_window(
        self, engine: Engine, name: str, ready: Event, *, iterations: int,
        seeds: IterationSeeds, start_iteration: int = 0, owner: str = "",
    ) -> KernelWindow:
        leaf = self.bind_resources(engine.resources)
        if not isinstance(leaf.program, KernelProgram):
            raise ModelingError("leaf_seeded_window_requires_stage_program")
        overlap = leaf.source.stream_overlap
        if overlap.signal_events or overlap.wait_events:
            raise ModelingError("leaf_seeded_window_requires_unlinked_stages")
        for bus in leaf.buses:
            if bus.row_r not in engine.resources or bus.row_w not in engine.resources:
                engine.add_hbm_bus(bus)
        floor = leaf.source.floor
        setup_ms = leaf.dispatch_ms + floor.setup_ms
        if setup_ms and start_iteration == _INITIAL_ITERATION:
            ready = engine.submit(f"{name}:setup", after=(ready,), latency=setup_ms, owner=owner, execution_origin=StageRole.LAUNCH)
        kernel = replace(leaf.program, minimum_ms=max(
            leaf.program.minimum_ms, floor.minimum_ms, floor.dispatch_floor_ms, floor.barrier_floor_ms,
        ))
        return kernel.start_window(
            engine, name, ready, iterations=iterations, seeds=seeds,
            start_iteration=start_iteration, owner=owner,
        )

    def start(
        self, engine: ProgramRuntime, name: str, ready: Event, *, owner: str = "",
        **options: Unpack[_LeafStartOptions],
    ) -> Event:
        if TYPE_CHECKING:
            assert isinstance(engine, Engine)
        if ("iteration_seeds" in options or "iterations" in options or "start_iteration" in options
                or isinstance(self.program, KernelProgram) and self.program.has_iteration_lag):
            return self.start_window(
                engine, name, ready, iterations=options.get("iterations", 1),
                seeds=options.get("iteration_seeds", {}),
                start_iteration=options.get("start_iteration", _INITIAL_ITERATION), owner=owner,
            ).complete
        if self._resource_lowering.present:
            return self.bind_resources(engine.resources).start(
                engine, name, ready, owner=owner, **options,
            )
        for bus in self.buses:
            if bus.row_r not in engine.resources or bus.row_w not in engine.resources:
                engine.add_hbm_bus(bus)
        if self.dispatch_ms:
            ready = engine.submit(f"{name}:dispatch", after=(ready,), latency=self.dispatch_ms, owner=owner, execution_origin=StageRole.LAUNCH)
        overlap = self.source.stream_overlap
        stream_events = options.get("stream_events")
        if (overlap.signal_events or overlap.wait_events) and stream_events is None:
            raise ValueError("leaf_stream_events_require_shared_table")
        if stream_events is None:
            stream_events = {}
        if any(wait.wait_stage for wait in overlap.wait_events) or any(signal.signal_stage for signal in overlap.signal_events):
            if not isinstance(self.program, KernelProgram):
                raise ValueError("leaf_stage_stream_links_require_finite_dag")
            return _start_linked_dag(self, self.program, engine, name, ready, owner, stream_events)
        deps = (ready, *(_stream_event(engine, stream_events, wait.event_id) for wait in overlap.wait_events))
        if overlap.wait_events:
            ready = engine.submit(f"{name}:stream_wait", after=deps, latency=self.stream_event_ms, owner=owner, execution_origin=StageRole.SYNC)
        if not _is_engine_program(self.program):
            raise ValueError("leaf_native_peer_requires_cohort_launch")
        program = self.program
        if (status := options.get("native_status")) is not None:
            program = _bind_native_status(program, status)
        if isinstance(program, _CausalDualLaunchProgram):
            outer_floor = self.source.floor
            if outer_floor.minimum_ms > _DUAL_FLOOR_FACTOR * program.single_floor_ms + _FLOOR_COMPARE_TOL:
                program = replace(program, second_floor_ms=Slot.of(max(program.single_floor_ms, outer_floor.minimum_ms)))
            residual_floor = replace(outer_floor, minimum_ms=0.0)
            done = _FloorProgram(program, residual_floor).start(engine, name, ready, owner=owner)
        else:
            done = _FloorProgram(program, self.source.floor).start(engine, name, ready, owner=owner)
        for signal in overlap.signal_events:
            promise = _stream_event(engine, stream_events, signal.event_id)
            engine.on_complete(done, _resolve_on_completion(engine, promise), native_hook=True)
        return done


def _resolve_on_completion(engine: Engine, target: Event) -> EventCallback:
    def resolve(_: Event) -> None:
        engine.resolve(target)
    return resolve


def _stream_event(engine: Engine, events: MutableMapping[str, Event], event_id: str) -> Event:
    if event_id not in events:
        events[event_id] = engine.future(event_id)
    return events[event_id]


@dataclass(frozen=True, slots=True)
class _LinkedDag:
    stages: tuple[Stage, ...]
    stream: StreamOverlapContract
    stream_event_ms: float
    events: MutableMapping[str, Event]

    def start(self, engine: ProgramRuntime, name: str, ready: Event, *, owner: str = "") -> Event:
        if TYPE_CHECKING:
            assert isinstance(engine, Engine)
        by_id: dict[str, Event] = {}
        waits: defaultdict[str, list[Event]] = defaultdict(list)
        signals: defaultdict[str, list[Event]] = defaultdict(list)
        for wait in self.stream.wait_events:
            waits[wait.wait_stage].append(_stream_event(engine, self.events, wait.event_id))
        for signal in self.stream.signal_events:
            signals[signal.signal_stage].append(_stream_event(engine, self.events, signal.event_id))
        for stage in self.stages:
            deps = tuple(by_id[key] for key in stage.after) or (ready,)
            if extra := waits[stage.name]:
                deps = (engine.submit(f"{name}:{stage.name}:stream_wait", after=(*deps, *extra),
                                      latency=self.stream_event_ms, owner=owner, execution_origin=StageRole.SYNC),)
            after = stage.submit(engine, f"{name}:{stage.name}", deps,
                                 lambda items: scope_allocations(name, items), owner)
            by_id[stage.name] = after
            for signal_event in signals[stage.name]:
                engine.on_complete(after, _resolve_on_completion(engine, signal_event), native_hook=True)
        return engine.submit(f"{name}:dag_done", after=tuple(by_id.values()) or (ready,), owner=owner)


def _start_linked_dag(
    leaf: LoweredLeafProgram, program: KernelProgram, engine: Engine, name: str,
    ready: Event, owner: str, events: MutableMapping[str, Event],
) -> Event:
    overlap = leaf.source.stream_overlap
    stages = {stage.name for stage in program.stages}
    links = {wait.wait_stage for wait in overlap.wait_events} | {signal.signal_stage for signal in overlap.signal_events}
    if missing := links - stages - {""}:
        raise ValueError(f"leaf_stream_stage_missing:{sorted(missing)}")
    waits = tuple(_stream_event(engine, events, wait.event_id) for wait in overlap.wait_events if not wait.wait_stage)
    if waits:
        ready = engine.submit(f"{name}:stream_wait", after=(ready, *waits), latency=leaf.stream_event_ms, owner=owner, execution_origin=StageRole.SYNC)
    dag = _LinkedDag(program.stages, overlap, leaf.stream_event_ms, events)
    done = _FloorProgram(dag, leaf.source.floor).start(engine, name, ready, owner=owner)
    for signal in overlap.signal_events:
        if not signal.signal_stage:
            promise = _stream_event(engine, events, signal.event_id)
            engine.on_complete(done, _resolve_on_completion(engine, promise), native_hook=True)
    return done


class LeafCapacityError(ExecutionError, _IrLeafCapacityError):
    """A leaf's typed allocation or declared peak exceeds a hardware pool."""

    def __init__(self, op_id: str, pool: str, requested_bytes: int,
                 pool_capacity_bytes: int, tile_shape: Slot[str]) -> None:
        self.op_id = op_id
        self.pool = pool
        self.requested_bytes = requested_bytes
        self.pool_capacity_bytes = pool_capacity_bytes
        self.tile_shape = (tile_shape.value if tile_shape.present else None)
        super().__init__(f"leaf_capacity_exceeded:{op_id}:{pool}:"
                         f"{requested_bytes}>{pool_capacity_bytes}:{self.tile_shape}")


def _validate_capacity(
    leaf: LeafExecutionProgram, hw: ResolvedHardwareEnv,
    stages: tuple[LeafStageSpec, ...], waves: tuple[TileWaveSpec, ...],
) -> None:
    microarch = (hw.microarch.value if hw.microarch.present else None)
    capacities = {"hbm": hw.installed_hbm_bytes}
    memory = leaf.memory_delta
    peaks = (
        ("l0a", memory.l0a_peak_bytes), ("l0b", memory.l0b_peak_bytes),
        ("l0c", memory.l0c_peak_bytes), ("l1", memory.l1_peak_bytes),
        ("ub", memory.ub_peak_bytes),
    )
    if microarch is not None:
        capacities.update(l0a=microarch.l0a_bytes, l0b=microarch.l0b_bytes,
                          l0c=microarch.l0c_bytes, l1=microarch.l1_bytes,
                          ub=microarch.ub_bytes, l2=microarch.l2_bytes)

    def check(pool: str, size: int, tile_shape: Slot[str]) -> None:
        capacity = capacities.get(pool)
        if capacity is not None and size > capacity:
            raise LeafCapacityError(leaf.occurrence_key[3], pool, size, capacity, tile_shape)

    for stage in stages:
        for alloc in stage.allocations:
            check(alloc.pool, alloc.size_bytes, Slot.of(stage.stage_id))
    slot_allocations = (
        (wave.slots_depth, stage.stage_id, alloc)
        for wave in waves
        for stage, _ in wave.stage_runs()
        for alloc in stage.allocations
        if alloc.action == "acquire" and alloc.lifetime == "slot"
    )
    for slots, stage_id, alloc in slot_allocations:
        check(alloc.pool, alloc.size_bytes * slots, Slot.of(stage_id))
    for pool, peak in peaks:
        check(pool, peak, EMPTY_SLOT)


def _dual_pad_stage_split(leaf: LeafExecutionProgram) -> tuple[
    tuple[LeafStageSpec, ...], tuple[SyncEdge, ...], tuple[LeafStageSpec, ...], tuple[SyncEdge, ...],
] | None:
    if (
        leaf.execution_kind != "dag" or leaf.tile_waves or leaf.branches
        or leaf.lineage.aclnn_symbol != cann_symbols.ConstantPadNd
        or any(w.wait_stage for w in leaf.stream_overlap.wait_events)
        or any(s.signal_stage for s in leaf.stream_overlap.signal_events)
    ):
        return None
    init_idx = next((i for i, st in enumerate(leaf.stages) if st.stage_id == _PAD_INITIALIZE_STAGE_ID), -1)
    if init_idx < 0 or init_idx + 1 >= len(leaf.stages):
        return None
    first_stages, second_stages = leaf.stages[:init_idx + 1], leaf.stages[init_idx + 1:]
    first_ids = frozenset(st.stage_id for st in first_stages)
    second_ids = frozenset(st.stage_id for st in second_stages)
    if any(edge.src_stage in second_ids and edge.dst_stage in first_ids for edge in leaf.sync_edges):
        return None
    first_edges = tuple(edge for edge in leaf.sync_edges if edge.src_stage in first_ids and edge.dst_stage in first_ids)
    second_edges = tuple(edge for edge in leaf.sync_edges if edge.src_stage in second_ids and edge.dst_stage in second_ids)
    return first_stages, first_edges, second_stages, second_edges


def _lower_stage_program(leaf: LeafExecutionProgram, lowering: _StageLowering) -> Program:
    if leaf.execution_kind == "parallel_branches":
        return ParallelProgram(tuple(
            _branch(branch.stages, branch.sync_edges, branch.tile_waves, lowering)
            for branch in leaf.branches
        ))
    if (split := _dual_pad_stage_split(leaf)) is not None:
        first_stages, first_edges, second_stages, second_edges = split
        hw = lowering.hw
        arch_floor = (
            next((ms for role, ms in reversed(hw.microarch.value.invocation_floors_ms) if role == "vector"), 0.0)
            if hw.microarch.present else 0.0
        )
        single_floor_ms = arch_floor if arch_floor > 0.0 else (leaf.floor.minimum_ms / _DUAL_FLOOR_FACTOR)
        env = hw.dispatch_envelope.value if hw.dispatch_envelope.present else None
        captured = leaf.lineage.capture.effective_capture_mode != "eager"
        second_issue_ms = (
            env.graph_task_issue_ms if captured and env is not None
            else (env.issue_interval_ms if env is not None else 0.0)
        )
        return _CausalDualLaunchProgram(
            _branch(first_stages, first_edges, (), lowering),
            _branch(second_stages, second_edges, (), lowering),
            single_floor_ms, second_issue_ms, lowering.local_die, captured,
        )
    return _branch(leaf.stages, leaf.sync_edges, leaf.tile_waves, lowering)


def lower_leaf_program(
    leaf: LeafExecutionProgram, hw: ResolvedHardwareEnv, *,
    include_dispatch: bool = False,
    **options: Unpack[_LeafLoweringOptions],
) -> LoweredLeafProgram:
    """Lower symbolic stages once. Peer providers supply topology-specific native bindings."""
    _, _, die, _ = leaf.occurrence_key
    lowering = _StageLowering(
        hw, leaf.hbm_bus_policy, die, leaf.stream_overlap,
        pipe_modes=resolve_leaf_service_modes(hw), use_c11_wave_accel=leaf.use_c11_wave_accel,
        live_accesses=options.get("live_accesses", {}),
    )
    waves = (*leaf.tile_waves, *(wave for branch in leaf.branches for wave in branch.tile_waves))
    stages = (
        *leaf.stages,
        *(stage for branch in leaf.branches for stage in branch.stages),
        *(stage for wave in waves for phase in wave.phases for stage in phase.stages),
        *(stage for wave in waves for phase in wave.drain_phase.entries for stage in phase.stages),
    )
    _validate_capacity(leaf, hw, stages, waves)
    resource_lowering: Slot[_StageLowering] = EMPTY_SLOT
    program: Program | NativeProgram
    if leaf.execution_kind == "native_peer":
        bind_native_peer = options.get("bind_native_peer")
        if bind_native_peer is None:
            raise ValueError("leaf_native_peer_requires_protocol_binder")
        program = bind_native_peer(leaf, hw)
    else:
        if any(
            stage.work.aicpu_ms
            or any(term.fabric.present or lowering.pipe_modes.has(term.pipe) for term in stage.work.extended)
            or any(lowering.pipe_modes.has(cap.pipe_name) for cap in stage.caps)
            or any(lowering.pipe_modes.has(access.copy_pipe) for access in stage.hbm_accesses)
            for stage in stages
        ):
            if "rank_resources" in options:
                lowering = replace(lowering, resources=options["rank_resources"])
            else:
                resource_lowering = Slot.of(lowering)
        program = _lower_stage_program(leaf, lowering)
    dies = {access.die for stage in stages for access in stage.hbm_accesses if access.dram_service_bytes}
    if any(stage.work.total_hbm_bytes and not stage.hbm_accesses for stage in stages):
        dies.add(die)
    buses = tuple(lowering.bus(key) for key in sorted(dies))
    scalar_binding: Slot[_ScalarHbmBinding] = EMPTY_SLOT
    if leaf.hbm_bus_policy == BusPolicy.LEGACY_SCALAR.value and buses:
        scalar_binding = Slot.of(_ScalarHbmBinding(lowering, buses))
        buses = ()
    env = (hw.dispatch_envelope.value if hw.dispatch_envelope.present else None)
    return LoweredLeafProgram(
        leaf, program, buses, env.stream_event_ms if env is not None else 0.0,
        invocation_dispatch_ms(hw, leaf.lineage.capture) if include_dispatch else 0.0,
        resource_lowering, scalar_binding,
    )
