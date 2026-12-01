# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compile frozen L0 leaf programs to the shared Engine and C11 wave ABI."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, MutableMapping
from ctypes import c_int32
from dataclasses import dataclass
from graphlib import TopologicalSorter
from math import isinf

from mindie_agent.sim.ir import ResolvedHardwareEnv
from mindie_agent.sim.ir.leaf_linkage import StreamOverlapContract
from mindie_agent.sim.ir.leaf_program import (
    LeafExecutionProgram,
    LeafStageSpec,
    LowerBoundFloor,
    SyncEdge,
    TileWaveSpec,
    WavePhaseSpec,
)

from ..program.pipeline import PipelinePhase, PipelineTemplate, _start_template_direct
from ..program.stages import (
    KernelProgram,
    NativeProgram,
    ParallelProgram,
    Program,
    Stage,
    scope_allocations,
)
from .accel_terms import WAVE_MAX_UNITS, MsimWavePlan, PackedWavePlan, run_native_periodic_waves
from .engine import Allocation, Engine, Event
from .engine_types import ExecutionError
from .memory_physics import HbmBusSpec
from .primitive_program import invocation_dispatch_ms, primitive_work
from .wave_pack import _build_packed_wave_plan_struct, _pack_wave_stage_tuple

_PIPE_ROWS = {"aic": "cube", "aiv": "vector", "hccl": "link", "aicpu": "host"}
_AIC_PIPES = frozenset({"cube", "mte1", "mte2_aic", "fixpipe"})
_AIV_PIPES = frozenset({"vector", "mte2_aiv", "mte3"})
_I32_MAX = (1 << 31) - 1


def _row(pipe: str) -> str:
    return _PIPE_ROWS.get(pipe, pipe)


@dataclass(frozen=True, slots=True)
class _StageLowering:
    hw: ResolvedHardwareEnv
    hbm_policy: str
    local_die: int
    stream: StreamOverlapContract

    def bus(self, die: int) -> HbmBusSpec:
        microarch = self.hw.microarch
        if microarch is None:
            rate = self.hw.hbm_peak_gbps * 1e6
            return HbmBusSpec(die, rate, rate, 1.0)
        return HbmBusSpec(
            die, microarch.hbm_read_gbps * 1e6, microarch.hbm_write_gbps * 1e6,
            microarch.hbm_rw_alpha,
        )

    def hbm(self, work, deliveries, die: int, direction: str, byte_count: float) -> None:
        if not byte_count:
            return
        deliveries.append((f"hbm_{direction}@d{die}", byte_count))
        if self.hbm_policy == "legacy_scalar":
            work["hbm"] += byte_count
            return
        for term in self.bus(die).terms_for(direction, byte_count):
            if term.ms_per_progress:
                work[term.row_id] += term.ms_per_progress

    def stage(self, stage: LeafStageSpec, edges: list[SyncEdge]) -> Stage:
        work = defaultdict(float, primitive_work(stage.work, self.hw))
        units = {}
        for term in stage.work.extended:
            if term.amount:
                work[_row(term.pipe)] += term.amount
                units[_row(term.pipe)] = term.unit
        deliveries = [(term.counter_id, term.amount) for term in stage.deliveries]
        if stage.hbm_accesses:
            for access in stage.hbm_accesses:
                self.hbm(work, deliveries, access.die, access.direction, access.dram_service_bytes)
                if access.aligned_bytes:
                    work[_row(access.copy_pipe)] += access.aligned_bytes
                if access.hit_bytes:
                    work["l2"] += access.hit_bytes
        else:
            self.hbm(work, deliveries, self.local_die, "read", stage.work.hbm_read_bytes)
            self.hbm(work, deliveries, self.local_die, "write", stage.work.hbm_write_bytes)
        placement = {
            row: partition for row in work
            if (partition := self.partition(row))
        }
        placement.update((_row(term.pipe), term.units) for term in stage.placement)
        caps = dict(pair for cap in stage.caps for pair in self.cap_rows(cap.pipe, cap.max_rate, stage))
        acquire, free = _allocations(stage)
        cohort = stage.cohort
        return Stage(
            stage.stage_id, work=work, after=tuple(edge.src_stage for edge in edges if not edge.iteration_lag),
            latency=stage.latency_ms, caps=caps, acquire=acquire, free=free, placement=placement,
            previous=tuple(edge.src_stage for edge in edges if edge.iteration_lag == 1),
            previous_lags=tuple((edge.src_stage, edge.iteration_lag) for edge in edges if edge.iteration_lag > 1),
            coupled=stage.coupled, priority=stage.priority, keep_empty=stage.keep_empty,
            work_units=units, cohort_size=cohort.cohort_size if cohort else 1,
            cohort_widened=tuple(_row(pipe) for pipe in cohort.widened_pipes) if cohort else (),
            cohort_members={_row(pipe): masks for pipe, masks in cohort.member_units} if cohort else {},
            deliveries=tuple(deliveries), latency_from_first_service=stage.latency_from_first_service,
        )

    def cap_rows(self, pipe: str, rate: float, stage: LeafStageSpec):
        if pipe not in {"hbm_r", "hbm_w"}:
            yield _row(pipe), rate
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

    def stages(self, stages: tuple[LeafStageSpec, ...], edges: tuple[SyncEdge, ...]) -> tuple[Stage, ...]:
        by_id = {stage.stage_id: stage for stage in stages}
        if len(by_id) != len(stages):
            raise ValueError("leaf_stage_ids_must_be_unique")
        incoming = {stage_id: [] for stage_id in by_id}
        order = TopologicalSorter({stage_id: () for stage_id in by_id})
        for edge in edges:
            if edge.iteration_lag < 0:
                raise ValueError("leaf_iteration_lag_negative")
            incoming[edge.dst_stage].append(edge)
            if not edge.iteration_lag:
                if edge.src_stage not in by_id:
                    raise ValueError(f"leaf_dependency_stage_missing:{edge.src_stage}")
                order.add(edge.dst_stage, edge.src_stage)
        return tuple(self.stage(by_id[name], incoming[name]) for name in order.static_order())

    def phase(self, phase: WavePhaseSpec) -> PipelinePhase:
        return PipelinePhase(phase.phase_id, self.stages(phase.stages, phase.sync_edges), phase.repeat_count)

    def wave(self, wave: TileWaveSpec, *, use_c11: bool) -> _WaveProgram:
        phases = [self.phase(phase) for phase in wave.phases]
        drain = self.phase(wave.drain_phase) if wave.drain_phase else None
        if drain and (drain.count != 1 or any(stage.previous_lags for stage in drain.stages)):
            raise ValueError("leaf_wave_drain_requires_single_iteration")
        bindings = {
            alloc.name: {"name": alloc.name, "scope": {"stage": "panel"}.get(alloc.lifetime, alloc.lifetime)}
            for phase in (*wave.phases, *((wave.drain_phase,) if wave.drain_phase else ()))
            for stage in phase.stages for alloc in stage.allocations
        }
        return _WaveProgram(
            tuple(PipelineTemplate(
                core, wave.slots_depth, tuple(phases), drain=drain.stages if drain else (),
                bindings=tuple(bindings.values()),
            ) for core in wave.owner_cores),
            wave.wave_repeats, use_c11,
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


def _short_stage(stage: Stage) -> bool:
    return not (
        stage.acquire or stage.free or stage.metadata or stage.previous_lags
        or stage.priority or stage.keep_empty or stage.latency_from_first_service
        or stage.cohort_size != 1 or stage.cohort_members or stage.cohort_widened
    )


def _pack_template(template: PipelineTemplate, cores: tuple[int, ...], engine: Engine) -> PackedWavePlan | None:
    stages = tuple(stage for phase in template.phases for stage in phase.stages) + template.drain
    if not stages or not all(map(_short_stage, stages)) or not template.phases:
        return None
    if template.tiles > _I32_MAX or not all(0 <= core < WAVE_MAX_UNITS for core in cores):
        return None
    resources = engine.resources
    rows = tuple(resources)
    row_index = {row: i for i, row in enumerate(rows)}
    masks = dict(pair for stage in stages for pair in stage.placement.items())
    for stage in stages:
        if any(masks[row] != units for row, units in stage.placement.items()):
            return None
    if any(not units or any(unit < 0 or unit >= resources[row].units for unit in units)
           for row, units in masks.items()):
        return None
    arrays = {name: [] for name, kind in MsimWavePlan._fields_ if kind is not c_int32}
    # The struct's pointer fields are the flattened CSR arrays.
    ids, counters, placed = {}, {}, set()
    phases = tuple(phase.stages for phase in template.phases)
    if template.drain:
        phases += (template.drain,)
    for phase in phases:
        span = _pack_wave_stage_tuple(
            phase, masks, cores[0], row_index, engine._hbm_bus_aliases, resources,
            WAVE_MAX_UNITS, placed, ids, counters, arrays,
        )
        if span is None:
            return None
        arrays["phase_stage_off"].append(span[0])
        arrays["phase_stage_len"].append(span[1])
    count = len(template.phases)
    arrays["wsig_prun_off"] = [0]
    arrays["wsig_prun_len"] = [count]
    arrays["wsig_drain_phase"] = [count if template.drain else -1]
    arrays["prun_phase"] = list(range(count))
    arrays["prun_count"] = [phase.count for phase in template.phases]
    core_units, offsets = [], []
    n_cores = max(cores) + 1
    for core in range(n_cores):
        for i, row in enumerate(rows):
            offsets.append(len(core_units))
            if i in placed and core in cores:
                core_units.extend(masks[row])
    offsets.append(len(core_units))
    return _build_packed_wave_plan_struct(
        n_cores, 1, 1, len(ids), rows, tuple(counters), cores,
        [0 if core in cores else -1 for core in range(n_cores)], offsets, core_units, arrays,
        slots_depth=template.slots,
        res_units=tuple(resources[row].units for row in rows),
        res_policies=tuple(resources[row].policy for row in rows),
        hbm_bus_aliases=tuple(sorted(engine._hbm_bus_aliases.items())),
    )


@dataclass(frozen=True, slots=True)
class _WaveProgram:
    templates: tuple[PipelineTemplate, ...]
    repeats: int
    use_c11: bool

    def pack(self, engine: Engine) -> PackedWavePlan | None:
        if self.use_c11:
            return _pack_template(self.templates[0], tuple(template.owner for template in self.templates), engine)
        return None

    def start(self, engine: Engine, name: str, ready: Event, *, owner: str = "") -> Event:
        packed = self.pack(engine)
        complete = engine.future(f"{name}:complete")

        def issue(index: int, dependency: Event) -> None:
            if index == self.repeats:
                engine.resolve(complete)
                return
            label = f"{name}:wave{index}"
            if packed is not None and _run_wave(engine, packed):
                engine.submit(label, after=(dependency,), owner=owner,
                              on_complete=lambda event: issue(index + 1, event), native_hook=True)
                return
            events = tuple(_start_template_direct(
                engine, template, f"{label}:core{template.owner}", dependency, owner,
            ) for template in self.templates)
            engine.submit(f"{label}:join", after=events, owner=owner,
                          on_complete=lambda event: issue(index + 1, event), native_hook=True)

        engine.submit(f"{name}:begin", after=(ready,), owner=owner,
                      on_complete=lambda event: issue(0, event), native_hook=True)
        return complete


def _run_wave(engine: Engine, packed: PackedWavePlan) -> bool:
    accel, ledger = engine._accel, engine.state_ledger
    if (accel is None or accel.mode == "python" or engine._tasks or engine._native_slots
            or engine._periodic_runs or engine._trace_maxlen or engine._wave_recorder is not None
            or not isinf(engine._active_horizon)
            or (ledger is not None and (ledger._event_commits or ledger._causal_stack))):
        return False
    result = run_native_periodic_waves(engine, packed)
    if result is None:
        return False
    end, _, _, steps, completed, sequence, _, busy, serviced, delivered = result
    engine.now = end
    engine.busy_ms.update(zip(packed.res_names, busy, strict=True))
    engine.serviced.update(zip(packed.res_names, serviced, strict=True))
    engine.delivered.update(zip(packed.counter_names, delivered, strict=True))
    engine.advance_steps += steps
    engine.completed_count += completed
    engine._sequence = sequence
    accel.native_steps += steps
    accel.native_calls += 1
    accel.native_epochs_executed += 1
    accel.made_progress = True
    accel.seeded = False
    return True


@dataclass(frozen=True, slots=True)
class _SerialProgram:
    programs: tuple[Program, ...]

    def start(self, engine: Engine, name: str, ready: Event, *, owner: str = "") -> Event:
        for i, program in enumerate(self.programs):
            ready = program.start(engine, f"{name}:{i}", ready, owner=owner)
        return ready


@dataclass(frozen=True, slots=True)
class _FloorProgram:
    program: Program
    floor: LowerBoundFloor

    def start(self, engine: Engine, name: str, ready: Event, *, owner: str = "") -> Event:
        minimum = max(self.floor.minimum_ms, self.floor.dispatch_floor_ms, self.floor.barrier_floor_ms)
        observation = engine.submit(f"{name}:floor", after=(ready,), latency=minimum, owner=owner) if minimum else None
        if self.floor.setup_ms:
            ready = engine.submit(f"{name}:setup", after=(ready,), latency=self.floor.setup_ms, owner=owner)
        done = self.program.start(engine, name, ready, owner=owner)
        if observation is None:
            return done
        return engine.submit(f"{name}:complete", after=(done, observation), owner=owner)


def _branch(stages, edges, waves, lowering, use_c11):
    programs = []
    if stages:
        if any(edge.iteration_lag for edge in edges):
            raise ValueError("leaf_iteration_lag_requires_periodic_wave")
        programs.append(KernelProgram(lowering.stages(stages, edges)))
    programs.extend(lowering.wave(wave, use_c11=use_c11) for wave in waves)
    if len(programs) == 1:
        return programs[0]
    return _SerialProgram(tuple(programs))


NativePeerBinder = Callable[[LeafExecutionProgram, ResolvedHardwareEnv], NativeProgram]


@dataclass(frozen=True, slots=True)
class LoweredLeafProgram:
    """Engine executable with its exact L0 source, buses and stream linkage."""

    source: LeafExecutionProgram
    program: Program | NativeProgram
    buses: tuple[HbmBusSpec, ...]
    stream_event_ms: float
    dispatch_ms: float = 0.0

    def start(
        self, engine: Engine, name: str, ready: Event, *, owner: str = "",
        stream_events: MutableMapping[str, Event] | None = None,
    ) -> Event:
        for bus in self.buses:
            if bus.row_r not in engine.resources or bus.row_w not in engine.resources:
                engine.add_hbm_bus(bus)
        if self.dispatch_ms:
            ready = engine.submit(f"{name}:dispatch", after=(ready,), latency=self.dispatch_ms, owner=owner)
        overlap = self.source.stream_overlap
        if (overlap.signal_events or overlap.wait_events) and stream_events is None:
            raise ValueError("leaf_stream_events_require_shared_table")
        if stream_events is None:
            stream_events = {}
        if any(wait.wait_stage for wait in overlap.wait_events) or any(signal.signal_stage for signal in overlap.signal_events):
            if not isinstance(self.program, KernelProgram):
                raise ValueError("leaf_stage_stream_links_require_finite_dag")
            return _start_linked_dag(self, engine, name, ready, owner, stream_events)
        deps = (ready, *(_stream_event(engine, stream_events, wait.event_id) for wait in overlap.wait_events))
        if overlap.wait_events:
            ready = engine.submit(f"{name}:stream_wait", after=deps, latency=self.stream_event_ms, owner=owner)
        if isinstance(self.program, NativeProgram):
            raise ValueError("leaf_native_peer_requires_cohort_launch")
        done = _FloorProgram(self.program, self.source.floor).start(engine, name, ready, owner=owner)
        for signal in overlap.signal_events:
            promise = _stream_event(engine, stream_events, signal.event_id)
            engine.on_complete(done, lambda _, event=promise: engine.resolve(event), native_hook=True)
        return done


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

    def start(self, engine: Engine, name: str, ready: Event, *, owner: str = "") -> Event:
        by_id = {}
        waits, signals = defaultdict(list), defaultdict(list)
        for wait in self.stream.wait_events:
            waits[wait.wait_stage].append(_stream_event(engine, self.events, wait.event_id))
        for signal in self.stream.signal_events:
            signals[signal.signal_stage].append(_stream_event(engine, self.events, signal.event_id))
        for stage in self.stages:
            deps = tuple(by_id[key] for key in stage.after) or (ready,)
            if extra := waits[stage.name]:
                deps = (engine.submit(f"{name}:{stage.name}:stream_wait", after=(*deps, *extra),
                                      latency=self.stream_event_ms, owner=owner),)
            after = stage.submit(engine, f"{name}:{stage.name}", deps,
                                 lambda items: scope_allocations(name, items), owner)
            by_id[stage.name] = after
            for signal in signals[stage.name]:
                engine.on_complete(after, lambda _, event=signal: engine.resolve(event), native_hook=True)
        return engine.submit(f"{name}:dag_done", after=tuple(by_id.values()) or (ready,), owner=owner)


def _start_linked_dag(leaf, engine, name, ready, owner, events):
    overlap = leaf.source.stream_overlap
    stages = {stage.name for stage in leaf.program.stages}
    links = {wait.wait_stage for wait in overlap.wait_events} | {signal.signal_stage for signal in overlap.signal_events}
    if missing := links - stages - {""}:
        raise ValueError(f"leaf_stream_stage_missing:{sorted(missing)}")
    waits = tuple(_stream_event(engine, events, wait.event_id) for wait in overlap.wait_events if not wait.wait_stage)
    if waits:
        ready = engine.submit(f"{name}:stream_wait", after=(ready, *waits), latency=leaf.stream_event_ms, owner=owner)
    dag = _LinkedDag(leaf.program.stages, overlap, leaf.stream_event_ms, events)
    done = _FloorProgram(dag, leaf.source.floor).start(engine, name, ready, owner=owner)
    for signal in overlap.signal_events:
        if not signal.signal_stage:
            promise = _stream_event(engine, events, signal.event_id)
            engine.on_complete(done, lambda _, event=promise: engine.resolve(event), native_hook=True)
    return done


class LeafCapacityError(ExecutionError):
    """A leaf's typed allocation or declared peak exceeds a hardware pool."""

    def __init__(self, op_id: str, pool: str, requested_bytes: int,
                 pool_capacity_bytes: int, tile_shape: str | None):
        self.op_id = op_id
        self.pool = pool
        self.requested_bytes = requested_bytes
        self.pool_capacity_bytes = pool_capacity_bytes
        self.tile_shape = tile_shape
        super().__init__(f"leaf_capacity_exceeded:{op_id}:{pool}:"
                         f"{requested_bytes}>{pool_capacity_bytes}:{tile_shape}")


def _validate_capacity(leaf, hw, stages, waves) -> None:
    microarch = hw.microarch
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

    def check(pool: str, size: int, tile_shape: str | None) -> None:
        capacity = capacities.get(pool)
        if capacity is not None and size > capacity:
            raise LeafCapacityError(leaf.occurrence_key[3], pool, size, capacity, tile_shape)

    for stage in stages:
        for alloc in stage.allocations:
            check(alloc.pool, alloc.size_bytes, stage.stage_id)
    slot_allocations = (
        (wave.slots_depth, stage.stage_id, alloc)
        for wave in waves
        for stage, _ in wave.stage_runs()
        for alloc in stage.allocations
        if alloc.action == "acquire" and alloc.lifetime == "slot"
    )
    for slots, stage_id, alloc in slot_allocations:
        check(alloc.pool, alloc.size_bytes * slots, stage_id)
    for pool, peak in peaks:
        check(pool, peak, None)


def lower_leaf_program(
    leaf: LeafExecutionProgram, hw: ResolvedHardwareEnv, *,
    bind_native_peer: NativePeerBinder | None = None,
    include_dispatch: bool = False,
) -> LoweredLeafProgram:
    """Lower symbolic stages once. Peer providers supply topology-specific native bindings."""
    _, _, die, _ = leaf.occurrence_key
    lowering = _StageLowering(hw, leaf.hbm_bus_policy, die, leaf.stream_overlap)
    waves = (*leaf.tile_waves, *(wave for branch in leaf.branches for wave in branch.tile_waves))
    stages = (
        *leaf.stages,
        *(stage for branch in leaf.branches for stage in branch.stages),
        *(stage for wave in waves for phase in wave.phases for stage in phase.stages),
        *(stage for wave in waves if wave.drain_phase for stage in wave.drain_phase.stages),
    )
    _validate_capacity(leaf, hw, stages, waves)
    if leaf.execution_kind == "native_peer":
        if bind_native_peer is None:
            raise ValueError("leaf_native_peer_requires_protocol_binder")
        program = bind_native_peer(leaf, hw)
    elif leaf.execution_kind == "parallel_branches":
        program = ParallelProgram(tuple(
            _branch(branch.stages, branch.sync_edges, branch.tile_waves,
                    lowering, leaf.use_c11_wave_accel) for branch in leaf.branches
        ))
    else:
        program = _branch(leaf.stages, leaf.sync_edges, leaf.tile_waves, lowering, leaf.use_c11_wave_accel)
    dies = {access.die for stage in stages for access in stage.hbm_accesses if access.dram_service_bytes}
    if any(stage.work.total_hbm_bytes and not stage.hbm_accesses for stage in stages):
        dies.add(die)
    buses = tuple(lowering.bus(key) for key in sorted(dies)) if leaf.hbm_bus_policy != "legacy_scalar" else ()
    env = hw.dispatch_envelope
    return LoweredLeafProgram(
        leaf, program, buses, env.stream_event_ms if env is not None else 0.0,
        invocation_dispatch_ms(hw, leaf.lineage.capture) if include_dispatch else 0.0,
    )
