# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Fragment work admission and repeat execution.

[Role] Submit fragments with state checks, ordered repeats and real release events.
[Invariants] Checks precede admission. Repeats preserve work and allocation lifetimes.
[Timeouts & Locks] Homogeneous repeats can batch. Other repeats issue within the
  expansion limit.
[Side-Effect Policy] Submits to the caller's Engine and updates the conductor's live
  records.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Hashable, Mapping, Sequence, Set
from dataclasses import dataclass
from functools import partial
from random import Random
from typing import Literal, Protocol, runtime_checkable

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonValue, Slot
from mindie_agent.sim.schema.json_wire import encode_json, parse_json
from mindie_agent.sim.schema.operators import ProgramFragment, StateEffect
from mindie_agent.sim.schema.workload import IterationPlan

from ..engine import Allocation, Engine, Event
from ..runtime.engine_types import EventCallback, _MemoryBindings
from .allocations import _AllocationPlan
from .state import (
    _STATE_ACTIONS_WRITE,
    FragmentContractError,
    RestartCheckpoint,
    StateLedger,
    UnsupportedFragmentSemantics,
    _restart_digest,
)
from .templates import _PipelinePlan, start_pipeline_template


@dataclass(frozen=True, slots=True)
class _AllocationBoundary:
    name: str
    event: Event


@dataclass(frozen=True, slots=True)
class _FragmentHandleFields:
    fragment: ProgramFragment
    event: Event
    release_events: tuple[Event, ...] = ()
    grants: tuple[_AllocationBoundary, ...] = ()
    releases: tuple[_AllocationBoundary, ...] = ()
    batched: bool = False
    repeat_count: int = 1
    sequence: int = 0


class FragmentHandle(_FragmentHandleFields):
    """Completion handle for one fragment occurrence, not a retained history."""

    __slots__ = ()

    def __init__(
        self,
        fragment: ProgramFragment,
        event: Event,
        release_events: tuple[Event, ...] = (),
        grant_by_name: tuple[tuple[str, Event], ...] | None = None,
        release_by_name: tuple[tuple[str, Event], ...] | None = None,
        batched: bool = False,
        repeat_count: int = 1,
        sequence: int = 0,
        *,
        grants: tuple[_AllocationBoundary, ...] = (),
        releases: tuple[_AllocationBoundary, ...] = (),
    ) -> None:
        if grant_by_name is not None:
            grants = tuple(_AllocationBoundary(name, event) for name, event in grant_by_name)
        if release_by_name is not None:
            releases = tuple(_AllocationBoundary(name, event) for name, event in release_by_name)
        _FragmentHandleFields.__init__(
            self, fragment, event, release_events, grants, releases, batched, repeat_count, sequence,
        )

    @property
    def grant_by_name(self) -> tuple[tuple[str, Event], ...]:
        return tuple((row.name, row.event) for row in self.grants)

    @property
    def release_by_name(self) -> tuple[tuple[str, Event], ...]:
        return tuple((row.name, row.event) for row in self.releases)


_EventInput = Event | FragmentHandle


@runtime_checkable
class _ReadyPort(Protocol):
    @property
    def ready(self) -> _EventInput | None: ...


@runtime_checkable
class _RecordedPort(Protocol):
    @property
    def binding(self) -> str: ...
    @property
    def binding_name(self) -> str: ...


_PortValue = _EventInput | _ReadyPort | _RecordedPort | JsonValue
_PortInput = _PortValue | Sequence["_PortInput"] | Mapping[str, "_PortInput"] | None
_OutputSource = tuple[Literal["work"]] | tuple[Literal["explicit", "grant", "release"], str]

class _FragmentHost(Protocol):
    @property
    def engine(self) -> Engine: ...
    @property
    def state(self) -> StateLedger: ...
    @property
    def prefix(self) -> str: ...
    @property
    def stream_limit(self) -> int: ...
    @property
    def repeat_limit(self) -> int: ...
    @property
    def memory_replica(self) -> int: ...
    @property
    def memory_stage(self) -> int: ...
    _sequence: int
    _streams: dict[str, Event]
    _live: OrderedDict[int, _LiveRecord]

    def check(self, fragment: ProgramFragment, *, holds: Mapping[str, _EventInput] | None) -> tuple[str, ...]: ...
    def _validate_binding(self, fragment: ProgramFragment) -> None: ...
    def _base_dependencies(
        self, fragment: ProgramFragment, after: Sequence[Event], inputs: Mapping[str, _PortInput] | None,
    ) -> tuple[Event, ...]: ...
    def _priority(self, fragment: ProgramFragment) -> int: ...
    def _work(self, fragment: ProgramFragment, multiply: int = 1, *, kind: str = "issued") -> dict[str, float]: ...
    def _batchable(self, fragment: ProgramFragment, holds: Mapping[str, _EventInput]) -> bool: ...
    def _active_effects(
        self, fragment: ProgramFragment, conditions: Mapping[str, bool], actions: Set[str],
    ) -> tuple[StateEffect, ...]: ...
    def _plan_allocations(
        self, fragment: ProgramFragment, conditions: Mapping[str, bool], holds: Mapping[str, _EventInput],
        sequence: int,
    ) -> _AllocationPlan: ...
    def _preflight_event_publication(
        self, fragment: ProgramFragment, event_bindings: Mapping[str, _EventInput],
    ) -> dict[str, int]: ...
    def _plan_event_outputs(
        self, fragment: ProgramFragment, plan: _AllocationPlan, conditions: Mapping[str, bool],
        event_bindings: Mapping[str, _EventInput],
    ) -> dict[str, _OutputSource]: ...
    def _resolve_output_events(
        self, fragment: ProgramFragment, plan: Mapping[str, _OutputSource], work_complete: Event,
        grant_by_name: Mapping[str, Event], release_by_name: Mapping[str, Event],
        event_bindings: Mapping[str, _EventInput],
    ) -> dict[str, Event]: ...
    def _record_outputs(
        self, fragment: ProgramFragment, events: Mapping[str, Event], generations: Mapping[str, int],
    ) -> None: ...
    def _submit_task(
        self, name: str, work: Mapping[str, float], after: Sequence[Event],
        acquire: Sequence[Allocation], free: Sequence[Allocation],
        priority: int, coupled: bool, on_start: EventCallback | None,
        on_complete: EventCallback | None, owner: str, memory_bindings: _MemoryBindings | None = None,
    ) -> Event: ...
    def _finish(self, record: _LiveRecord, event: Event) -> None: ...


class _RestartConductor(Protocol):
    @property
    def engine(self) -> Engine: ...
    @property
    def state(self) -> StateLedger: ...
    def submit(self, fragment: ProgramFragment, *, after: Sequence[Event]) -> FragmentHandle: ...
    def record_event(self, name: str, event: Event, generation: int | None) -> int: ...
    def _restart_state(self) -> str: ...


class _RestartScheduler(Protocol):
    def restart_state(self) -> Hashable: ...
    def schedule(self, now: float, *, defer_capacity_failure: bool) -> IterationPlan | None: ...
    def commit(self, at_ms: float, times: Mapping[str, float] | None = None) -> None: ...
    def hold_state_consumer(self, request: str, consumer: str, *, event: Event) -> bool: ...
    def release_state_consumer(self, request: str, consumer: str) -> bool: ...
    def retire_state(self, request: str, *, force: bool = False) -> None: ...


@dataclass(slots=True)
class _LiveRecord:
    fragment: ProgramFragment
    sequence: int
    handle: FragmentHandle | None = None
    started_ms: float | None = None


def _check_fragment_reads(
    event: Event, *, conductor: _FragmentHost, record: _LiveRecord, reads: Sequence[StateEffect],
) -> None:
    at = event.started if event.started is not None else conductor.engine.now
    if record.started_ms is None:
        record.started_ms = at
    for effect in reads:
        conductor.state.check_read(effect.target, effect.version, at=at)


def _apply_fragment_writes(
    conductor: _FragmentHost, event: Event, writes: Sequence[StateEffect],
) -> None:
    at = event.time if event.time is not None else conductor.engine.now
    if writes:
        conductor.state.apply(writes, at=at, sequence=event.sequence)


def _finish_batched_fragment(
    event: Event, *, conductor: _FragmentHost, record: _LiveRecord, writes: Sequence[StateEffect],
) -> None:
    _apply_fragment_writes(conductor, event, writes)
    conductor._finish(record, event)


def _submit_fragment_repeats(
    self: _FragmentHost, fragment: ProgramFragment, plan: _AllocationPlan, name: str, *,
    base: Sequence[Event], work: Mapping[str, float], priority: int, check_reads: EventCallback,
    writes: Sequence[StateEffect], record: _LiveRecord, owner: str,
) -> tuple[Event, dict[str, Event], dict[str, Event], list[Event]]:
    grant_by_name: dict[str, Event] = {}
    work_complete = self.engine.future(name + ":work_complete")

    def finalize(event: Event) -> None:
        _apply_fragment_writes(self, event, writes)
        work_complete.started = (
            record.started_ms if record.started_ms is not None
            else event.started)
        self.engine.resolve(work_complete)
        self._finish(record, event)

    def issue(index: int, predecessors: Sequence[Event]) -> Event:
        first = index == 0
        last = index == fragment.repeats - 1
        # Program allocations are part of the first real admission
        # boundary, not a separate earlier grant. This gives all-or-
        # wait admission on one Engine: an unavailable Q cannot leave P
        # held by a half-admitted fragment while another fragment takes
        # Q. Program allocations stay live because the first repeat
        # does not free them; each is still released independently.
        acquire = (
            tuple(item.allocation for item in plan.program)
            if first else ()) + tuple(
                item.allocation for item in plan.stage)
        free = tuple(item.allocation for item in plan.stage
                     if item.local_release)

        def completed(event: Event) -> None:
            if last:
                finalize(event)
            else:
                issue(index + 1, (event,))

        allocations = (plan.program if first else ()) + tuple(plan.stage)
        bindings = {
            planned.allocation.name: planned.memory_binding()
            for planned in allocations
            if planned.memory}
        task = self._submit_task(
            f"{name}:r{index}", work, predecessors,
            acquire, free, priority, fragment.coupled,
            check_reads, completed, owner,
            memory_bindings=bindings)
        if first:
            for grant_index, planned in enumerate(plan.program):
                grant_by_name[planned.name] = self.engine.start_boundary(
                    task, f"{name}:program_grant{grant_index}")
            if fragment.repeats == 1:
                for grant_index, planned in enumerate(plan.stage):
                    grant_by_name[planned.name] = (
                        self.engine.start_boundary(
                            task, f"{name}:stage_grant{grant_index}"))
        return task

    issue(0, base)
    release_by_name, release_events = _submit_allocation_releases(
        self.engine, fragment, plan, name, owner, work_complete)
    return work_complete, grant_by_name, release_by_name, release_events


def _submit_allocation_releases(
    engine: Engine, fragment: ProgramFragment, plan: _AllocationPlan,
    name: str, owner: str, work_complete: Event,
) -> tuple[dict[str, Event], list[Event]]:
    release_by_name: dict[str, Event] = {}
    release_events: list[Event] = []
    # One release task per allocation. Independent holds never merge
    # into one max-release; a local program release is not delayed by
    # an unrelated external hold.
    for index, planned in enumerate(plan.program):
        dependencies = ((work_complete,) if planned.external_hold is None
                        else (work_complete, planned.external_hold))
        release = engine.submit(
            f"{name}:release{index}", after=dependencies,
            free=(planned.allocation,), owner=owner)
        release_by_name[planned.name] = release
        release_events.append(release)
    for index, planned in enumerate(plan.stage):
        if planned.external_hold is None:
            if planned.local_release and fragment.repeats == 1:
                release_by_name.setdefault(planned.name, work_complete)
            continue
        release = engine.submit(
            f"{name}:stage_release{index}",
            after=(work_complete, planned.external_hold),
            free=(planned.allocation,), owner=owner)
        release_by_name[planned.name] = release
        release_events.append(release)
    return release_by_name, release_events


def _submit_fragment(
    self: _FragmentHost, fragment: ProgramFragment, *,
    after: Sequence[Event] = (), inputs: Mapping[str, _PortInput] | None = None,
    conditions: Mapping[str, bool] | None = None,
    holds: Mapping[str, _EventInput] | None = None,
    event_bindings: Mapping[str, _EventInput] | None = None,
    owner: str = "",
) -> FragmentHandle:
    """Admit one fragment. Work advances only through ``engine.advance``."""
    reasons = self.check(fragment, holds=holds)
    if reasons:
        raise UnsupportedFragmentSemantics(";".join(reasons))
    conditions = dict(conditions or {})
    holds = dict(holds or {})
    event_bindings = dict(event_bindings or {})
    self._validate_binding(fragment)
    stream = fragment.occurrence.value.stream if fragment.occurrence.present else ""
    if stream and stream not in self._streams \
            and len(self._streams) >= self.stream_limit:
        raise FragmentContractError(
            f"fragment_stream_limit_exceeded:{stream}")
    # Every rejection that depends on the event registry, allocation plan,
    # bindings or repeat bound happens before the first Engine submission
    # and before the conductor's sequence/live handle changes. The whole
    # event_out batch is checked against old names plus all new names at
    # once; no port is registered (or evicted) until the batch is known to
    # be publishable.
    output_generations = self._preflight_event_publication(
        fragment, event_bindings)
    base = self._base_dependencies(fragment, after, inputs)
    priority = self._priority(fragment)
    writes = self._active_effects(fragment, conditions, _STATE_ACTIONS_WRITE)
    reads = self._active_effects(fragment, conditions, {"read"})
    prospective_sequence = self._sequence + 1
    prospective_occurrence = self.engine.next_launch + 1
    plan = self._plan_allocations(
        fragment, conditions, holds, prospective_occurrence)
    output_plan = self._plan_event_outputs(
        fragment, plan, conditions, event_bindings)
    work = self._work(fragment)
    batchable = self._batchable(fragment, holds)
    batched_work = self._work(fragment, fragment.repeats) if batchable else {}
    if batchable:
        self._work(fragment, fragment.repeats, kind="useful")
    elif fragment.repeats > self.repeat_limit:
        raise UnsupportedFragmentSemantics(
            "fragment_repeats_exceed_expansion_bound:"
            f"{fragment.repeats}:{self.repeat_limit}")
    self._sequence = prospective_sequence
    sequence = prospective_sequence
    occurrence_id = self.engine.new_occurrence(
        replica=self.memory_replica, stage=self.memory_stage).launch
    name = f"{self.prefix}{fragment.name}#{occurrence_id}"
    record = _LiveRecord(fragment, sequence)
    check_reads = partial(_check_fragment_reads, conductor=self, record=record, reads=reads)

    grant_by_name: dict[str, Event] = {}
    release_by_name: dict[str, Event] = {}
    release_events: list[Event] = []
    if batchable:
        finish = partial(_finish_batched_fragment, conductor=self, record=record, writes=writes)
        work_complete = self._submit_task(
            name, batched_work, base,
            (), (), priority, fragment.coupled, check_reads, finish, owner)
        batched = True
    else:
        batched = False
        (work_complete, grant_by_name,
         release_by_name, release_events) = _submit_fragment_repeats(
            self, fragment, plan, name, base=base, work=work, priority=priority,
            check_reads=check_reads, writes=writes, record=record, owner=owner,
        )

    handle = FragmentHandle(
        fragment=fragment, event=work_complete,
        release_events=tuple(release_events),
        grant_by_name=tuple(grant_by_name.items()),
        release_by_name=tuple(release_by_name.items()),
        batched=batched, repeat_count=fragment.repeats, sequence=sequence)
    record.handle = handle
    self._live[work_complete.sequence] = record
    output_events = self._resolve_output_events(
        fragment, output_plan, work_complete, grant_by_name,
        release_by_name, event_bindings)
    self._record_outputs(fragment, output_events, output_generations)
    if stream:
        self._streams[stream] = work_complete
    return handle


@dataclass(frozen=True, slots=True)
class RestartFragment:
    name: str
    fragment: ProgramFragment


@dataclass(frozen=True, slots=True)
class RestartTemplate:
    name: str
    template: _PipelinePlan


@dataclass(frozen=True, slots=True)
class RestartEvent:
    name: str
    event: Event


@dataclass(frozen=True, slots=True)
class RestartBindings:
    """Fresh runtime and immutable workload declarations supplied by a seed."""

    conductor: _RestartConductor
    scheduler: _RestartScheduler | None = None
    fragments: tuple[RestartFragment, ...] = ()
    templates: tuple[RestartTemplate, ...] = ()
    events: tuple[RestartEvent, ...] = ()


@dataclass(frozen=True, slots=True)
class RestartSeed:
    """Identify a reproducible scenario, including engine and memory settings.

    The factory must create a fresh runtime from the same scenario on every
    call. It may use the supplied RNG for seeded arbitration or initial work.
    Use a new identity when changing the seed declarations or factory.
    """

    identity: str
    random_seed: int
    initialize: Callable[[Random], RestartBindings]


_RestartResult = IterationPlan | FragmentHandle | Event | tuple[Event, ...] | int | bool | None


def _restart_number(value: JsonValue) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FragmentContractError("scheduler_restart_number_invalid")
    return float(value)


def _restart_integer(value: JsonValue) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise FragmentContractError("scheduler_restart_integer_invalid")
    return value


def _restart_name(value: JsonValue) -> str:
    if not isinstance(value, str) or not value:
        raise FragmentContractError("scheduler_restart_name_invalid")
    return value


def _event_state(event: Event) -> tuple[int, str, float | None, float | None, tuple[int, ...]]:
    return event.sequence, event.name, event.started, event.time, tuple(event._waiters)


class RestartRun:
    """Drive scheduler and Engine inputs through an exact, replayable journal.

    Keep all external mutations in the journal after initialization. Engine
    callbacks, allocation boundaries and template retirement run normally.
    Replaying the original cuts recreates live tasks and callbacks on a fresh
    runtime. Restoration cost grows with the journal prefix.
    """

    def __init__(self, seed: RestartSeed) -> None:
        if not seed.identity or type(seed.random_seed) is not int:
            raise FragmentContractError("scheduler_restart_seed_invalid")
        self.seed = seed
        self._rng = Random(seed.random_seed)
        self.bindings = seed.initialize(self._rng)
        self._events = {row.name: row.event for row in self.bindings.events}
        self._handles: dict[str, FragmentHandle] = {}
        self._fragments = {row.name: row.fragment for row in self.bindings.fragments}
        self._templates = {row.name: row.template for row in self.bindings.templates}
        if (len(self._events) != len(self.bindings.events)
                or len(self._fragments) != len(self.bindings.fragments)
                or len(self._templates) != len(self.bindings.templates)):
            raise FragmentContractError("scheduler_restart_seed_duplicate_binding")
        self._journal: list[str] = []
        self._applying = False
        self._failed = False
        self._initial = self._frontier()

    def _frontier(self) -> str:
        conductor = self.bindings.conductor
        engine = conductor.engine
        scheduler = self.bindings.scheduler
        pending = tuple(
            (_event_state(task.event), task.waiting, task.release, task.latency, task.priority,
             task.fifo_order, task.first_service, tuple(task.remaining.items()),
             tuple(task.service.items()), task.acquire, task.free, task.memory_grant_names,
             tuple(event.sequence for event in task.pending_preds.value) if task.pending_preds.present else ())
            for task in engine._tasks.values()
        )
        state = (
            self._random_state(),
            scheduler.restart_state() if scheduler is not None else None,
            conductor._restart_state(),
            engine.next_sequence, engine.next_launch,
            pending, tuple(engine._ready_heap), tuple(engine._releases), tuple(engine._completable),
            tuple(sorted(engine._active)), tuple(sorted(engine._latency_active)),
            tuple(_event_state(event) for event in engine._promises.values()),
            tuple(engine.allocations.items()), tuple(engine._periodic_tasks.items()),
            tuple((name, grant["replica"], grant["stage"], tuple(grant["binding"].items()))
                  for name, grant in engine._memory_grants.items()),
            tuple(engine.resources.items()), tuple(engine.pools.items()),
            tuple((key, run.get("next"), run.get("finished"), run.get("slots"))
                  for key, run in engine._periodic_runs.items()),
            tuple((name, _event_state(event)) for name, event in self._events.items()),
            tuple((name, fragment.work, fragment.allocations, fragment.state_effects,
                   fragment.ports, fragment.policies, fragment.repeats, fragment.coupled,
                   fragment.priority) for name, fragment in self._fragments.items()),
        )
        return _restart_digest(repr(state))

    def _random_state(self) -> str:
        state: tuple[int, tuple[int, ...], float | None] = self._rng.getstate()
        version, words, gaussian = state
        rows: list[JsonValue] = list(words)
        return encode_json([version, rows, JsonNull.NULL if gaussian is None else gaussian])

    def checkpoint(self) -> RestartCheckpoint:
        if self._applying or self._failed:
            raise FragmentContractError("scheduler_restart_cut_unavailable")
        return RestartCheckpoint.seal(
            self.seed.identity, self.seed.random_seed, self._random_state(),
            self._initial, self._frontier(), tuple(self._journal),
        )

    @classmethod
    def restore(cls, seed: RestartSeed, checkpoint: RestartCheckpoint) -> RestartRun:
        checkpoint.validate()
        if (seed.identity, seed.random_seed) != (checkpoint.seed_id, checkpoint.random_seed):
            raise FragmentContractError("scheduler_restart_seed_mismatch")
        restored = cls(seed)
        if restored._initial != checkpoint.initial:
            raise FragmentContractError("scheduler_restart_initial_mismatch")
        for row in checkpoint.journal:
            restored.execute(parse_json(row))
        if restored.checkpoint() != checkpoint:
            raise FragmentContractError("scheduler_restart_frontier_mismatch")
        return restored

    def event(self, name: str) -> Event:
        if name not in self._events:
            raise FragmentContractError(f"scheduler_restart_event_unbound:{name}")
        return self._events[name]

    def _check_alias(self, name: str) -> None:
        if not name or name in self._events:
            raise FragmentContractError(f"scheduler_restart_event_alias_invalid:{name}")

    def _scheduler(self) -> _RestartScheduler:
        scheduler = self.bindings.scheduler
        if scheduler is None:
            raise FragmentContractError("scheduler_restart_scheduler_unbound")
        return scheduler

    def execute(self, command: JsonValue) -> _RestartResult:
        """Apply one wire command and retain its exact position in the journal.

        Commands are positional rows. Submit and template refer to declarations
        in the seed. Their aliases and those of seeded events can be used in
        later commands. A null advance horizon drains to the named targets.
        """
        if self._applying or self._failed:
            raise FragmentContractError("scheduler_restart_journal_unavailable")
        wire = encode_json(command)
        self._applying = True
        self._failed = True
        try:
            result = self._apply(parse_json(wire))
            self._journal.append(wire)
            self._failed = False
            return result
        finally:
            self._applying = False

    def _apply(self, command: JsonValue) -> _RestartResult:
        conductor = self.bindings.conductor
        engine = conductor.engine
        match command:
            case ["submit", str(name), str(declaration), list(after)]:
                self._check_alias(name)
                if declaration not in self._fragments:
                    raise FragmentContractError(f"scheduler_restart_fragment_unbound:{declaration}")
                handle = conductor.submit(
                    self._fragments[declaration],
                    after=tuple(self.event(_restart_name(dep)) for dep in after),
                )
                self._handles[name] = handle
                self._events[name] = handle.event
                return handle
            case ["template", str(name), str(declaration), str(ready), bool(quiescent)]:
                self._check_alias(name)
                if declaration not in self._templates:
                    raise FragmentContractError(f"scheduler_restart_template_unbound:{declaration}")
                event = start_pipeline_template(
                    engine, self._templates[declaration], name, self.event(ready), quiescent=quiescent,
                )
                self._events[name] = event
                return event
            case ["boundary", str(name), str(fragment), ("grant" | "release") as kind, str(allocation)]:
                self._check_alias(name)
                existing_handle = self._handles.get(fragment)
                boundaries = () if existing_handle is None else (
                    existing_handle.grants if kind == "grant" else existing_handle.releases
                )
                for boundary in boundaries:
                    if boundary.name == allocation:
                        self._events[name] = boundary.event
                        return boundary.event
                raise FragmentContractError(f"scheduler_restart_allocation_boundary_unbound:{fragment}:{allocation}")
            case ["resolve", str(name)]:
                engine.resolve(self.event(name))
                return None
            case ["publish", str(name), str(event), generation]:
                ordinal = None if generation is JsonNull.NULL else _restart_integer(generation)
                return conductor.record_event(name, self.event(event), ordinal)
            case ["advance", horizon, list(until), bool(first), steps]:
                target = engine.now if horizon == "now" else (
                    float("inf") if horizon is JsonNull.NULL else _restart_number(horizon)
                )
                limit = EMPTY_SLOT if steps is JsonNull.NULL else Slot.of(_restart_integer(steps))
                return engine.advance(
                    horizon=target, until=tuple(self.event(_restart_name(ref)) for ref in until),
                    first=first, max_steps=limit,
                )
            case ["schedule", now, bool(defer)]:
                return self._scheduler().schedule(_restart_number(now), defer_capacity_failure=defer)
            case ["commit", now]:
                self._scheduler().commit(_restart_number(now))
                return None
            case ["commit", now, dict(times)]:
                self._scheduler().commit(
                    _restart_number(now), {name: _restart_number(time) for name, time in times.items()},
                )
                return None
            case ["hold", str(request), str(reader), str(event)]:
                return self._scheduler().hold_state_consumer(request, reader, event=self.event(event))
            case ["release", str(request), str(reader)]:
                return self._scheduler().release_state_consumer(request, reader)
            case ["retire", str(request), bool(force)]:
                self._scheduler().retire_state(request, force=force)
                return None
            case ["draw", count]:
                size = _restart_integer(count)
                if size <= 0:
                    raise FragmentContractError("scheduler_restart_draw_bound_invalid")
                return self._rng.randrange(size)
            case _:
                raise FragmentContractError("scheduler_restart_command_invalid")
