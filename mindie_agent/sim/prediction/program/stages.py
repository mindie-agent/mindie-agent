# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Executable stage declarations and leaf kernel/parallel programs.

[Role] Define native, parallel, and kernel programs on the shared Engine and
  re-export the stage declarations used to build them.
[Invariants] ``Stage`` mappings are frozen copies (``MappingProxyType``) and
  cohort widening metadata uses exact immutable builtins. Pure zero-work stages
  never invent service demand, and acquired allocations hold through completion.
[Timeouts & Locks] Pure virtual submission; compiled-plan caches are bounded by
  ``_COMPILED_CACHE_LIMIT`` with no I/O, threads, or locks.
[Side-Effect Policy] Submits tasks only to the caller's ``Engine`` instance.
"""
from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from fractions import Fraction
from graphlib import CycleError, TopologicalSorter
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Literal,
    Protocol,
    TypeAlias,
    TypedDict,
    Unpack,
    overload,
    runtime_checkable,
)

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.runtime.stage import ProgramRuntime
from mindie_agent.sim.schema.common import ModelingError

from ..runtime.engine import Engine, Event
from ..runtime.engine_types import Allocation, _PreparedOptions, _PreparedTask
from ..runtime.stage import Program as Program
from ..runtime.stage import Stage as Stage
from ..runtime.stage import scope_allocations as scope_allocations
from ..runtime.stage import stage_from_fragment as stage_from_fragment

#: Default live-stage bound for coalescing a repeated finite pipeline window.
PIPELINE_UNROLL_LIMIT = 64
_COMPILED_CACHE_LIMIT = 4096


_AllocationSpecs: TypeAlias = tuple[tuple[str, str, float, tuple[int, ...]], ...]
_CompiledOp: TypeAlias = (
    tuple[str, _PreparedTask, _AllocationSpecs | None, _AllocationSpecs | None, Literal[0], float]
    | tuple[str, _PreparedTask, _AllocationSpecs | None, _AllocationSpecs | None, Literal[1], int]
    | tuple[str, _PreparedTask, _AllocationSpecs | None, _AllocationSpecs | None, Literal[2], tuple[int, ...]]
)
_CompiledLeaf: TypeAlias = tuple[tuple[_CompiledOp, ...], int, int, bool, bool]

_ParallelPlan: TypeAlias = tuple[tuple[_CompiledOp, ...], int, bool]
_FloorPlan: TypeAlias = tuple[tuple[_CompiledOp, ...], tuple[int, ...], bool]
_KernelPlan: TypeAlias = tuple[
    tuple[_CompiledOp, ...], int, tuple[str, _PreparedTask] | None, bool, bool,
    tuple[str, _PreparedTask, float] | None,
]
_CompiledPlan: TypeAlias = _ParallelPlan | _FloorPlan | _KernelPlan | Literal[False]
_CompiledCache: TypeAlias = dict[int, tuple[Program, _CompiledPlan]]


@runtime_checkable
class _CompiledCacheOwner(Protocol):
    _compiled_programs: _CompiledCache


@runtime_checkable
class _CompiledSubmission(Protocol):
    @property
    def now(self) -> float: ...

    @property
    def _empty_task(self) -> _PreparedTask: ...

    def _prepare(
        self, name: str, work: Mapping[str, float] | None, *, latency: float,
    ) -> _PreparedTask: ...

    @overload
    def _submit_prepared(
        self, prepared: _PreparedTask, name: str, **options: Unpack[_PreparedOptions],
    ) -> Event: ...

    @overload
    def _submit_prepared(
        self, prepared: _PreparedTask, name: str, *,
        after: Event | tuple[Event | None, ...] | None,
        release: float | None, owner: str,
        acquire_override: tuple[Allocation, ...] = (), free_override: tuple[Allocation, ...] = (),
    ) -> Event: ...


def _compiled_cache(engine: ProgramRuntime) -> _CompiledCache | None:
    # Flattening discards typed stage origins and merges root delays into release times.
    if isinstance(engine, Engine) and engine.recording_execution:
        return None
    # The runtime's cache is shared by kernel, parallel, and floor plans.
    if TYPE_CHECKING:
        assert isinstance(engine, _CompiledCacheOwner)
    with suppress(AttributeError):
        return engine._compiled_programs
    return None


def _compact_step(engine: Engine) -> bool:
    with suppress(AttributeError):
        return engine._compact_step
    return False


def _tuple_ready(ready: Event | tuple[Event, ...]) -> bool:
    return ready.__class__ is tuple


_NativeSignal: TypeAlias = "Event | Mapping[int | str, _NativeSignal]"
_NativePeers: TypeAlias = Mapping[int | str, _NativeSignal] | Mapping[str, Event] | Mapping[int, Event]
_NativePlaceholders: TypeAlias = Mapping[str, Event] | Mapping[tuple[int, int, str], Event]
_NativeHandles: TypeAlias = Mapping[str, Event | Mapping[str, "Event | Mapping[str, Event]"]]
class _NativeLaunch(Protocol):
    @property
    def rank(self) -> int: ...


class _NativeTransportRun(Protocol):
    @property
    def completions(self) -> Sequence[Event]: ...


_NativeTransport: TypeAlias = _NativeTransportRun | Collection[str]


class _NativeOptions(TypedDict, total=False):
    owner: str
    peer_ready: _NativePeers | None
    peer_send: _NativePeers | None
    launch: _NativeLaunch | None
    source_send: Mapping[str, Event] | None
    send_placeholders: _NativePlaceholders | None
    transport: _NativeTransport


@runtime_checkable
class _NativeBody(Protocol):
    def start(self, engine: ProgramRuntime, name: str, ready: Event, **options: Unpack[_NativeOptions]) -> Event: ...

    def start_with_handles(
        self, engine: ProgramRuntime, name: str, ready: Event, **options: Unpack[_NativeOptions],
    ) -> tuple[Event, _NativeHandles]: ...


@dataclass(frozen=True, slots=True)
class _NativeWork:
    resource: str
    amount: Fraction


@dataclass(frozen=True, slots=True)
class _NativeProgramFields:
    program: Program
    work_terms: tuple[_NativeWork, ...]
    fidelity: str = "native_program"


class NativeProgram(_NativeProgramFields):
    """Canonical executable native program plus its exact source ledger."""

    __slots__ = ()

    def __init__(
        self,
        program: Program,
        work: tuple[tuple[str, Fraction], ...] | None = None,
        fidelity: str = 'native_program',
        *,
        work_terms: tuple[_NativeWork, ...] = (),
    ) -> None:
        if work is not None:
            work_terms = tuple(_NativeWork(resource, amount) for resource, amount in work)
        _NativeProgramFields.__init__(
            self, program, work_terms, fidelity,
        )

    @property
    def work(self) -> tuple[tuple[str, Fraction], ...]:
        return tuple((row.resource, row.amount) for row in self.work_terms)

    def start(
        self, engine: ProgramRuntime, name: str, ready: Event, *,
        peer_ready: _NativePeers | None = None, peer_send: _NativePeers | None = None,
        launch: _NativeLaunch | None = None, source_send: Mapping[str, Event] | None = None,
        send_placeholders: _NativePlaceholders | None = None, transport: _NativeTransport | None = None,
    ) -> Event:
        if (
            peer_ready is None and peer_send is None and launch is None
            and source_send is None and send_placeholders is None
            and transport is None
        ):
            return self.program.start(engine, name, ready)
        if TYPE_CHECKING:
            assert isinstance(self.program, _NativeBody)
        arguments: _NativeOptions = {
            "peer_ready": peer_ready, "peer_send": peer_send, "launch": launch,
            "source_send": source_send, "send_placeholders": send_placeholders,
        }
        if transport is not None:
            arguments["transport"] = transport
        return self.program.start(engine, name, ready, **arguments)

    def start_with_handles(
        self, engine: ProgramRuntime, name: str, ready: Event, *,
        peer_ready: _NativePeers | None = None, peer_send: _NativePeers | None = None,
        launch: _NativeLaunch | None = None, source_send: Mapping[str, Event] | None = None,
        send_placeholders: _NativePlaceholders | None = None, transport: _NativeTransport | None = None,
    ) -> tuple[Event, _NativeHandles]:
        if TYPE_CHECKING:
            assert isinstance(self.program, _NativeBody)
        arguments: _NativeOptions = {
            "peer_ready": peer_ready, "peer_send": peer_send, "launch": launch,
            "source_send": source_send, "send_placeholders": send_placeholders,
        }
        if transport is not None:
            arguments["transport"] = transport
        return self.program.start_with_handles(engine, name, ready, **arguments)


def native_program_binding(program: Program | NativeProgram) -> Slot[NativeProgram]:
    return Slot.of(program) if isinstance(program, NativeProgram) else EMPTY_SLOT


@dataclass(frozen=True)
class ParallelProgram:
    programs: tuple[Program, ...]

    def start(self, engine: ProgramRuntime, name: str, ready: Event, *, owner: str = "") -> Event:
        if TYPE_CHECKING:
            assert isinstance(engine, Engine)
        if len(self.programs) == 1:
            return self.programs[0].start(engine, f"{name}:group0", ready, owner=owner)
        comp_cache = _compiled_cache(engine)
        if comp_cache is not None and self.programs:
            hit = comp_cache.get(id(self))
            if hit is not None and hit[0] is self:
                plan = hit[1]
            else:
                all_ops: list[_CompiledOp] = []
                branch_sinks = []
                next_slot = 1
                ok = True
                any_root_delay = False
                for index, program in enumerate(self.programs):
                    if not isinstance(program, KernelProgram):
                        ok = False
                        break
                    compiled = _compile_leaf_kernel_ops(
                        engine, program, f":group{index}", next_slot
                    )
                    if compiled is None:
                        ok = False
                        break
                    b_ops, b_sink, next_slot, _, b_root_delay = compiled
                    if b_root_delay:
                        any_root_delay = True
                    all_ops.extend(b_ops)
                    branch_sinks.append(b_sink)
                if ok:
                    unique_sinks = tuple(dict.fromkeys(branch_sinks, False)) or (0,)
                    join_slot = next_slot
                    if len(unique_sinks) == 1:
                        all_ops.append((":complete", engine._empty_task, None, None, 1, unique_sinks[0]))
                    else:
                        all_ops.append((":complete", engine._empty_task, None, None, 2, unique_sinks))
                    plan = (tuple(all_ops), join_slot, any_root_delay)
                else:
                    plan = False
                if len(comp_cache) >= _COMPILED_CACHE_LIMIT:
                    comp_cache.clear()
                comp_cache[id(self)] = (self, plan)
            if plan is not False:
                if TYPE_CHECKING:
                    assert len(plan) == 3 and isinstance(plan[1], int)
                plan_ops, sink_slot, any_root_delay = plan
                if not any_root_delay or (
                    not _tuple_ready(ready)
                    and ready.time is not None
                    and (not engine._trace_maxlen or _compact_step(engine))
                    and not engine._periodic_runs
                    and not engine.occurrence_metrics
                ):
                    ev = _run_compiled_ops(engine, name, ready, owner, plan_ops)
                    return ev[sink_slot]
        events = tuple(
            program.start(engine, f"{name}:group{index}", ready, owner=owner)
            for index, program in enumerate(self.programs)
        )
        return engine.submit(name + ":complete", after=events or (ready,), owner=owner)


def _declares_no_work(stage: Stage) -> bool:
    """True when a Stage owns no service demand, time, buffer or supply."""
    return (
        not stage.keep_empty and not any(stage.work.values())
        and stage.latency <= 0.0 and not stage.acquire and not stage.free
        and not any(stage.caps.values()) and not stage.coupled
        and stage.priority == 0 and not stage.fragment.present
        and not stage.metadata and not stage.deliveries
    )


def _is_pure_root_delay(stage: Stage, all_consumed: set[str], stages: Sequence[Stage]) -> bool:
    """True when a root stage is a pure clock delay before sole-dep stages."""
    return (
        not stage.after and stage.name in all_consumed and not stage.keep_empty
        and not any(stage.work.values()) and stage.latency > 0.0
        and not stage.acquire and not stage.free and not any(stage.caps.values())
        and not stage.coupled and stage.priority == 0 and not stage.program.present
        and not stage.fragment.present and not stage.previous and not stage.previous_lags
        and not stage.metadata and not stage.deliveries
        and all(st.after == (stage.name,) for st in stages if stage.name in st.after)
    )


def _compile_leaf_kernel_ops(
    engine: ProgramRuntime, prog: KernelProgram, group_prefix: str, next_slot: int,
) -> _CompiledLeaf | None:
    """Compile a leaf KernelProgram into flat prepared submission instructions."""
    if TYPE_CHECKING:
        assert isinstance(engine, _CompiledSubmission)
    stages = prog.stages
    for s in stages:
        if (s.program.present or s.fragment.present or s.metadata or s.deliveries
                or s.latency_from_first_service or s.previous or s.previous_lags):
            return None
    if _order_kernel_stages(stages) != stages:
        return None
    all_consumed = {k for st in stages for k in st.after}
    slot_by_name: dict[str, int] = {}
    delay_by_name: dict[str, float] = {}
    consumed: set[str] = set()
    has_acquire = False
    has_root_delay = False
    ops: list[_CompiledOp] = []
    for s in stages:
        preds: tuple[int, ...]
        if _is_pure_root_delay(s, all_consumed, stages):
            delay_by_name[s.name] = s.latency
            has_root_delay = True
            continue
        from_delay = None
        if s.after:
            consumed.update(s.after)
            if len(s.after) == 1 and s.after[0] in delay_by_name:
                from_delay = delay_by_name[s.after[0]]
                preds = (0,)
            else:
                preds = tuple(slot_by_name[k] for k in s.after)
        else:
            preds = (0,)
        if from_delay is None and _declares_no_work(s) and len(preds) == 1:
            slot_by_name[s.name] = preds[0]
            continue
        static = engine.prepared_stage(s, s.acquire, s.free)
        task_suf = f"{group_prefix}:{s.name}"
        if s.acquire:
            has_acquire = True
            acq_specs = tuple(
                (f"{group_prefix}:{a.name}", a.pool, a.size, a.units)
                for a in s.acquire
            )
        else:
            acq_specs = None
        free_specs = (
            tuple((f"{group_prefix}:{a.name}", a.pool, a.size, a.units) for a in s.free)
            if s.free else None
        )
        if from_delay is not None:
            op: _CompiledOp = (task_suf, static, acq_specs, free_specs, 0, from_delay)
        elif len(preds) == 1:
            op = (task_suf, static, acq_specs, free_specs, 1, preds[0])
        else:
            op = (task_suf, static, acq_specs, free_specs, 2, preds)
        my_slot = next_slot
        next_slot += 1
        slot_by_name[s.name] = my_slot
        ops.append(op)
    term_slots = [slot_by_name[s.name] for s in stages if s.name not in consumed]
    if prog.minimum_ms:
        obs_prep = engine._prepare(
            f"{group_prefix}:observation", None, latency=prog.minimum_ms
        )
        obs_slot = next_slot
        next_slot += 1
        ops.append((f"{group_prefix}:observation", obs_prep, None, None, 1, 0))
        term_slots.append(obs_slot)
    unique_terms = tuple(dict.fromkeys(term_slots, False)) or (0,)
    if len(unique_terms) == 1 and not prog.minimum_ms:
        sink_slot = unique_terms[0]
    else:
        join_slot = next_slot
        next_slot += 1
        if len(unique_terms) == 1:
            ops.append((f"{group_prefix}:complete", engine._empty_task, None, None, 1, unique_terms[0]))
        else:
            ops.append((f"{group_prefix}:complete", engine._empty_task, None, None, 2, unique_terms))
        sink_slot = join_slot
    return (
        tuple(ops), sink_slot, next_slot,
        has_acquire or has_root_delay, has_root_delay,
    )


def _build_scoped_allocs(name: str, specs: _AllocationSpecs) -> tuple[Allocation, ...]:
    if len(specs) == 1:
        a0 = specs[0]
        return (Allocation(name + a0[0], a0[1], a0[2], a0[3]),)
    return tuple(Allocation(name + s, p, sz, u) for s, p, sz, u in specs)


@overload
def _run_compiled_ops(
    engine: ProgramRuntime, name: str, ready: Event,
    owner: str, plan_ops: tuple[_CompiledOp, ...],
) -> Sequence[Event]: ...


@overload
def _run_compiled_ops(
    engine: ProgramRuntime, name: str, ready: tuple[Event, ...],
    owner: str, plan_ops: tuple[_CompiledOp, ...],
) -> Sequence[Event | None]: ...


def _run_compiled_ops(
    engine: ProgramRuntime, name: str, ready: Event | tuple[Event, ...],
    owner: str, plan_ops: tuple[_CompiledOp, ...],
) -> Sequence[Event | None]:
    if TYPE_CHECKING:
        assert isinstance(engine, _CompiledSubmission)
    sub_prep = engine._submit_prepared
    now = engine.now
    if TYPE_CHECKING:
        group = ready if isinstance(ready, tuple) else None
        event = ready if isinstance(ready, Event) else None
    else:
        group, event = (ready, None) if _tuple_ready(ready) else (None, ready)
    ready_t = event.time if event is not None else None
    ev: list[Event | None] = [event]
    delay_base = now if (ready_t is None or ready_t <= now) else ready_t
    ev_append = ev.append
    for instruction in plan_ops:
        task_suf, static, acq_specs, free_specs, _, _ = instruction
        after: Event | tuple[Event | None, ...] | None
        rel = None
        if instruction[4] == 1:
            predecessor = instruction[5]
            after = group if group is not None and predecessor == 0 else ev[predecessor]
        elif instruction[4] == 0:
            after = ()
            rel = delay_base + instruction[5]
        elif group is not None and 0 in instruction[5]:
            after = (*group, *(ev[i] for i in instruction[5] if i != 0))
        else:
            after = tuple(ev[i] for i in instruction[5])
        if acq_specs is None and free_specs is None:
            ev_append(sub_prep(static, name + task_suf, after=after, release=rel, owner=owner))
        else:
            acq = _build_scoped_allocs(name, acq_specs) if acq_specs is not None else ()
            fr = _build_scoped_allocs(name, free_specs) if free_specs is not None else ()
            ev_append(sub_prep(
                static, name + task_suf, after=after, release=rel, owner=owner,
                acquire_override=acq, free_override=fr,
            ))
    return ev


IterationSeeds: TypeAlias = Mapping[tuple[int, str], Event]


@dataclass(frozen=True, slots=True)
class KernelWindow:
    complete: Event
    carry_out: IterationSeeds


def _order_kernel_stages(stages: tuple[Stage, ...]) -> tuple[Stage, ...]:
    by_name = {stage.name: stage for stage in stages}
    if len(by_name) != len(stages):
        raise ModelingError("kernel_stage_ids_must_be_unique")
    seen: set[str] = set()
    ordered = True
    for stage in stages:
        if any(dep not in seen for dep in stage.after):
            ordered = False
            if any(dep not in by_name for dep in stage.after):
                raise ModelingError(f"kernel_dependency_stage_missing:{stage.name}")
        seen.add(stage.name)
    if ordered:
        return stages
    sorter = TopologicalSorter({stage.name: stage.after for stage in stages})
    try:
        return tuple(by_name[name] for name in sorter.static_order())
    except CycleError as exc:
        raise ModelingError("kernel_zero_lag_cycle") from exc


@dataclass(frozen=True, slots=True)
class KernelProgram:
    stages: tuple[Stage, ...]
    minimum_ms: float = 0.0

    @property
    def has_iteration_lag(self) -> bool:
        return any(stage.previous or stage.previous_lags for stage in self.stages)

    def start_window(
        self, engine: ProgramRuntime, name: str, ready: Event, *, iterations: int,
        seeds: IterationSeeds, start_iteration: int = 0, owner: str = "",
    ) -> KernelWindow:
        """Run a finite lagged window and retain its live predecessor frontier."""
        if iterations < 1 or start_iteration < 0:
            raise ModelingError("kernel_iteration_window_invalid")
        stages = _order_kernel_stages(self.stages)
        stage_names = {stage.name for stage in stages}
        dependencies = {
            stage.name: tuple(dict.fromkeys((
                *((pred, 1) for pred in stage.previous), *stage.previous_lags,
            ), False))
            for stage in stages
        }
        lags: dict[str, int] = {}
        for edges in dependencies.values():
            for predecessor, distance in edges:
                if predecessor not in stage_names:
                    raise ModelingError(f"kernel_dependency_stage_missing:{predecessor}")
                if distance <= 0:
                    raise ModelingError("kernel_iteration_lag_invalid")
                lags[predecessor] = max(lags.get(predecessor, 0), distance)
        history: dict[tuple[int, str], Event] = {}
        for predecessor, lag in lags.items():
            for epoch in range(start_iteration - lag, start_iteration):
                seed = seeds.get((epoch, predecessor))
                if seed is None:
                    raise ModelingError(f"kernel_iteration_seed_missing:{predecessor}:{epoch}")
                history[epoch, predecessor] = seed
        end = start_iteration + iterations
        consumed = {dep for stage in stages for dep in stage.after}
        terminals: list[Event] = []
        for epoch in range(start_iteration, end):
            local: dict[str, Event] = {}
            iteration_name = f"{name}:iter{epoch}"

            def scoped(items: Sequence[Allocation], label: str = iteration_name) -> tuple[Allocation, ...]:
                return scope_allocations(label, items)

            for stage in stages:
                deps = (
                    ready, *(local[dep] for dep in stage.after),
                    *(history[epoch - lag, pred] for pred, lag in dependencies[stage.name]),
                )
                local[stage.name] = stage.submit(
                    engine, f"{iteration_name}:{stage.name}", tuple(dict.fromkeys(deps, False)), scoped, owner,
                )
            for predecessor, lag in lags.items():
                history[epoch, predecessor] = local[predecessor]
                del history[epoch - lag, predecessor]
            terminals.extend(local[stage.name] for stage in stages if stage.name not in consumed)
        if self.minimum_ms and start_iteration == 0:
            terminals.append(engine.submit(
                f"{name}:observation", after=(ready,), latency=self.minimum_ms, owner=owner,
            ))
        complete = engine.submit(f"{name}:complete", after=tuple(dict.fromkeys(terminals, False)) or (ready,), owner=owner)
        return KernelWindow(complete, MappingProxyType(history))

    def start(self, engine: ProgramRuntime, name: str, ready: Event, *, owner: str = "") -> Event:
        if TYPE_CHECKING:
            assert isinstance(engine, Engine)
        if self.has_iteration_lag:
            return self.start_window(engine, name, ready, iterations=1, seeds={}, owner=owner).complete
        comp_cache = _compiled_cache(engine)
        if comp_cache is not None:
            hit = comp_cache.get(id(self))
            if hit is not None and hit[0] is self:
                plan = hit[1]
            else:
                compiled = _compile_leaf_kernel_ops(engine, self, "", 1)
                if compiled is not None:
                    c_ops, c_sink, _, has_acq_or_delay, has_root_delay = compiled
                    single_fast = None
                    delay_fast = None
                    if (
                        len(c_ops) == 1 and c_sink == 1
                        and c_ops[0][2] is None and c_ops[0][3] is None
                    ):
                        if not has_root_delay and c_ops[0][4] == 1 and c_ops[0][5] == 0:
                            single_fast = (c_ops[0][0], c_ops[0][1])
                        elif (op := c_ops[0])[4] == 0:
                            delay_fast = (op[0], op[1], op[5])
                    plan = (
                        c_ops, c_sink, single_fast, has_acq_or_delay,
                        has_root_delay, delay_fast,
                    )
                else:
                    plan = False
                if len(comp_cache) >= _COMPILED_CACHE_LIMIT:
                    comp_cache.clear()
                comp_cache[id(self)] = (self, plan)
            if plan is not False:
                if TYPE_CHECKING:
                    assert len(plan) == 6
                (
                    plan_ops, sink_slot, single_fast, _has_ad,
                    has_root_delay, delay_fast,
                ) = plan
                if single_fast is not None:
                    return engine._submit_prepared(
                        single_fast[1], name + single_fast[0], after=ready, owner=owner,
                    )
                if not has_root_delay or (
                    not _tuple_ready(ready)
                    and ready.time is not None
                    and (not engine._trace_maxlen or engine._compact_step)
                    and not engine._periodic_runs
                    and not engine.occurrence_metrics
                ):
                    if delay_fast is not None:
                        ready_time = ready.time
                        if TYPE_CHECKING:
                            assert ready_time is not None
                        base_t = engine.now if ready_time <= engine.now else ready_time
                        return engine._submit_prepared(
                            delay_fast[1], name + delay_fast[0],
                            release=base_t + delay_fast[2], owner=owner,
                        )
                    if not plan_ops:
                        return ready
                    ev = _run_compiled_ops(engine, name, ready, owner, plan_ops)
                    return ev[sink_slot]
        events: dict[str, Event] = {}
        consumed: set[str] = set()

        def scoped(items: Sequence[Allocation]) -> tuple[Allocation, ...]:
            return scope_allocations(name, items)

        for stage in _order_kernel_stages(self.stages):
            if stage.after:
                consumed.update(stage.after)
            predecessors = tuple(events[key] for key in stage.after) or (ready,)
            if (
                not stage.program.present and _declares_no_work(stage)
                and len(predecessors) == 1
            ):
                events[stage.name] = predecessors[0]
                continue
            events[stage.name] = stage.submit(
                engine, f"{name}:{stage.name}", predecessors, scoped, owner
            )
        terminal_list = [
            events[stage.name] for stage in self.stages if stage.name not in consumed
        ]
        if self.minimum_ms:
            obs = engine.submit(
                name + ":observation", after=(ready,), latency=self.minimum_ms, owner=owner,
            )
            events["observation"] = obs
            terminal_list.append(obs)
        terminal = tuple(dict.fromkeys(terminal_list, False)) or (ready,)
        if len(terminal) == 1 and not self.minimum_ms:
            return terminal[0]
        return engine.submit(name + ":complete", after=terminal, owner=owner)
