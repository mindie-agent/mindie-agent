# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Frontier task submission, promises, causal boundaries and callback hooks.

[Role] Materialize prepared tasks into live ``_Task`` records, wire predecessor
  edges, coordinate optional C11 arena mirroring and manage promises/observers.
[Invariants] Every submitted dependency must already be live or promised; live
  mirrored tasks hand back cleanly if a Python completion callback attaches.
[Timeouts & Locks] Pure heap/dict operations; no threads, sleeps, locks or I/O.
[Side-Effect Policy] Mutates the Engine's live frontier and native mirror sets.
"""
from __future__ import annotations

import heapq
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from functools import partial
from typing import TYPE_CHECKING, Protocol, TypedDict, Unpack, runtime_checkable

from mindie_agent.sim.ir.leaf_program import LeafStageSpec, StageRole
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.device_input import MemoryAccessSpec

from . import frontier
from ._engine_hbm_bus import (
    _hbm_bus_split_start_hook,
    _hbm_split_child_names,
    _HbmTaskRuntime,
    _refresh_prepared_for_hbm_bus,
    _task_needs_hbm_bus_split,
)
from .accel_runtime import NativeRuntime
from .contracts import EngineObserver, OccurrenceKey, _SubmitObservation
from .engine_types import (
    _EMPTY_METADATA,
    Event,
    EventCallback,
    ExecutionError,
    TaskSubmissionFields,
    _chain_callbacks,
    _MemoryBindings,
    _MemoryContext,
    _MemoryTracker,
    _PreparedOptions,
    _PreparedTask,
    _SubmissionOptions,
    _Task,
)
from .execution_trace import ExecutionRecorder
from .l2_residency import (
    AdmissionMemoryView,
    DirtyWriteback,
    _access_plan,
    _cov_bytes,
    _cov_overlap,
    _coverage_runs,
    _residency_runs,
    _ResidentL2Entry,
    bind_memory_access,
)
from .memory_physics import (
    CACHE_POLICY_DISABLE,
    CACHE_POLICY_LAST_USE,
    CACHE_POLICY_STREAMING,
    EMPTY_COVERAGE,
    AccessBinding,
    AddressRun,
    BoundAccess,
    BurstTurnRule,
    ByteLedger,
    DirectionalAccessRecord,
    HbmBusSpec,
    MemoryAccessPattern,
    PeriodicSectorRun,
    SectorCoverage,
    StageLimit,
    _align_up,
    _measure_byte_intervals,
    _merge_byte_intervals,
    _run_is_sector_contiguous,
    _subtract_byte_intervals,
    burst_turnaround_efficiency,
)
from .stage import ProgramRuntime, Stage
from .state import RuntimeState, _AccessIdentity, _AccessState, _OccurrenceMetrics

if TYPE_CHECKING:
    from .accel_bridge import NativeBackend


class _WritebackObserver(Protocol):
    def __call__(self, payload: int, service: float, /) -> None: ...


class _DeliveryObserver(Protocol):
    def __call__(self, ledger: ByteLedger, resident: SectorCoverage, extra: int, /) -> None: ...


class _CompletionHook(Protocol):
    def __call__(self) -> None: ...


class _RttOptions(TypedDict, total=False):
    cold_read_rtt_ms: float
    embedded_rtt_ms: float
    blocking: bool


class _WritebackOptions(TypedDict, total=False):
    on_writeback_service: _WritebackObserver


class _CustomAccessOptions(_WritebackOptions, total=False):
    on_delivery: _DeliveryObserver


class _BoundAccessOptions(_CustomAccessOptions, _RttOptions, total=False):
    release: float
    memory_state: AdmissionMemoryView | _AccessState
    pattern: MemoryAccessPattern | Callable[[], MemoryAccessPattern]


@dataclass(frozen=True, slots=True)
class LiveAccess:
    """Inputs retained until the actual admission, including fill/writeback retries."""

    state: AdmissionMemoryView
    pattern: MemoryAccessPattern | Callable[[], MemoryAccessPattern]
    binding: AccessBinding
    copy_units: tuple[int, ...]
    caps: Mapping[str, float]
    stage_limits: tuple[StageLimit, ...]
    on_delivery: Slot[_DeliveryObserver]
    on_writeback: Slot[_WritebackObserver]
    aligned: Slot[int] = EMPTY_SLOT
    rtt: _RttOptions = field(default_factory=_RttOptions)


class _AccessStartOptions(TypedDict, total=False):
    on_start: EventCallback


class _AccessCompletionOptions(TypedDict, total=False):
    on_complete: EventCallback


class _FlowOptions(TypedDict, total=False):
    release: float
    callback: EventCallback


_WritebackEntry = tuple[int, str, int, SectorCoverage, int]


def _coalesce_deliveries(deliveries: Iterable[tuple[str, float]]) -> tuple[tuple[str, float], ...]:
    """Sum duplicate delivery counter declarations while preserving first-seen order."""
    if not deliveries:
        return ()
    totals: dict[str, float] = {}
    for cid, amt in deliveries:
        val = float(amt)
        if val > 0.0:
            key = str(cid)
            totals[key] = totals.get(key, 0.0) + val
    return tuple(totals.items())


class _SubmitField(StrEnum):
    ORIGIN = "execution_origin"
    BLOCKING = "blocking"
    COLD = "cold_read_rtt_ms"
    EMBEDDED = "embedded_rtt_ms"


def _access_rtt(options: _BoundAccessOptions) -> _RttOptions:
    rtt: _RttOptions = {}
    if _SubmitField.BLOCKING in options:
        rtt["blocking"] = options["blocking"]
    if _SubmitField.COLD in options:
        rtt["cold_read_rtt_ms"] = options["cold_read_rtt_ms"]
    if _SubmitField.EMBEDDED in options:
        rtt["embedded_rtt_ms"] = options["embedded_rtt_ms"]
    return rtt


def _dirty_entries(pending: Sequence[DirtyWriteback]) -> tuple[_WritebackEntry, ...]:
    return tuple(
        (item.die, item.key.backing_allocation, item.key.tensor_version,
         item.coverage if not item.coverage.empty else SectorCoverage(intervals=item.ranges), item.bytes)
        for item in pending
    )


def _backing_identity(pattern: MemoryAccessPattern) -> tuple[int, str, int]:
    """Return canonical ``(die, backing_allocation, tensor_version)`` for coherence."""
    if pattern.reuse_key.present:
        key = pattern.reuse_key.value
        return key.die, key.backing_allocation, key.tensor_version
    return pattern.die, pattern.tensor_id, pattern.version


def resolve_admission_cold_read_rtt_ms(
    pattern: MemoryAccessPattern, ledger: ByteLedger, bus: Slot[HbmBusSpec] = EMPTY_SLOT,
    **options: Unpack[_RttOptions],
) -> float:
    """Return exposed blocking first-line cold HBM read-miss RTT at admission."""
    if pattern.direction != "read":
        return 0.0
    blocking = options.get("blocking")
    if not (pattern.blocking if blocking is None else blocking):
        return 0.0
    if ledger.dram_miss_copy_bytes <= 0 or ledger.dram_sector_bytes <= 0:
        return 0.0
    cold_override = options.get("cold_read_rtt_ms")
    raw_rtt = (
        cold_override if cold_override is not None
        else bus.value.cold_read_rtt_ms if bus.present else 0.0
    )
    if raw_rtt <= 0.0:
        return 0.0
    bus_embed = bus.value.embedded_read_rtt_ms if bus.present else 0.0
    embedded = options.get("embedded_rtt_ms")
    embed = max(pattern.embedded_rtt_ms, bus_embed) if embedded is None else embedded
    return max(0.0, raw_rtt - max(0.0, embed))


@runtime_checkable
class _SubmissionRuntime(NativeRuntime, _HbmTaskRuntime, ProgramRuntime, Protocol):
    _accel: Slot[NativeBackend]
    _memory_context: Slot[_MemoryContext]

    def _can_allocate(self, task: _Task) -> bool: ...
    def _intern_pool_set(self, pools: Iterable[str]) -> frozenset[str]: ...
    def _native_deliver(self, sequence: int) -> None: ...
    def _start_ready(self, key: int) -> None: ...


class _EngineSubmitMixin(RuntimeState):
    _wave_recorder: Slot[EngineObserver]
    now: float
    uid: str
    _sequence: int
    _max_release: float
    _tasks: dict[int, _Task]
    _promises: dict[int, Event]
    _start_waiters: dict[int, list[Event]]
    _completable: list[int]
    _ready_heap: list[tuple[int, int]]
    _ready_seen: set[int]
    _releases: list[tuple[float, int]]
    _native_seqs: set[int]
    _delivery_live: int
    _hbm_acct_live: int
    _fifo_live: int
    _inline_blocked: int
    _hbm_bus_aliases: dict[str, HbmBusSpec]
    _hbm_bus_epoch: int
    memory_pools: set[str]
    _memory_pools_frozen: frozenset[str]
    _memory_ledgers: dict[int, _MemoryTracker]
    peak_tasks: int
    occurrence_metrics: dict[str, _OccurrenceMetrics]
    _inflight_writebacks: dict[_AccessIdentity, dict[Event, SectorCoverage]]
    _inflight_l2_fills: dict[_AccessIdentity, dict[Event, tuple[SectorCoverage, SectorCoverage]]]

    def _observe_submission(
        self, wave_rec: EngineObserver, task: _Task, after: Event | Iterable[Event], owner: str,
        pending_one: Event | None, pending: tuple[Event, ...] | None, needs_hbm_split: bool, origin: LeafStageSpec | StageRole,
    ) -> None:
        """Bind the recorded dependencies and publish any physical HBM split children."""
        event = task.event
        name = event.name
        preds = (
            (pending_one.sequence,) if pending_one is not None
            else (tuple(p.sequence for p in pending) if pending is not None else ())
        )
        if isinstance(wave_rec, ExecutionRecorder):
            wave_rec.bind(task, after, origin)
        occurrence_details: _SubmitObservation = {
            "aliases": (owner,) if owner else (),
            "predecessors": preds,
        }
        if task.occurrence.present:
            occurrence_details["occurrence"] = task.occurrence.value
        if task.op_occurrence.present:
            occurrence_details["op_occ"] = task.op_occurrence.value
        wave_rec.on_submit(
            event.sequence, name,
            **occurrence_details,
        )
        if needs_hbm_split:
            occurrence_details["parent_task_id"] = event.sequence
            pre_children = []
            for c_name in _hbm_split_child_names(name, task.remaining, task.hbm_accounting):
                self._sequence += 1
                c_ev = Event(self._sequence, c_name, runtime_uid=self.uid)
                pre_children.append(c_ev)
                wave_rec.on_submit(
                    c_ev.sequence, c_name,
                    **occurrence_details,
                )
            task.split_children = tuple(pre_children)

    def _queue_unblocked(self, event: Event, release: float, now: float, priority: int) -> None:
        if release <= now:
            sequence = event.sequence
            if sequence not in self._ready_seen:
                self._ready_seen.add(sequence)
                heapq.heappush(self._ready_heap, (priority, sequence))
        else:
            heapq.heappush(self._releases, (release, event.sequence))

    def _submit_prepared(
        self, prepared: _PreparedTask, name: str, **options: Unpack[_PreparedOptions],
    ) -> Event:
        """Submit a pre-validated task while binding its live dependencies."""
        if TYPE_CHECKING:
            assert isinstance(self, _SubmissionRuntime)
        after = options.get("after", ())
        wave_rec = self._wave_recorder.value if self._wave_recorder.present else None
        if wave_rec is not None and isinstance(wave_rec, ExecutionRecorder) and not isinstance(after, Event):
            after = tuple(after)
        release = options.get("release")
        owner = options.get("owner", "")
        on_complete = options.get("on_complete")
        on_start = options.get("on_start")
        acquire_override = options.get("acquire_override")
        free_override = options.get("free_override")
        native_hook = options.get("native_hook", False)
        deliveries = options.get("deliveries", ())
        inline_control = options.get("inline_control", False)
        # Dependencies and allocations remain live invocation state. Only static
        # work, supply and placement validation can be shared by repeated tiles.
        if self._hbm_bus_aliases and prepared.hbm_bus_epoch != self._hbm_bus_epoch:
            prepared = _refresh_prepared_for_hbm_bus(self, prepared, name)
        now = self.now
        tasks = self._tasks
        pending_one = None
        pending = None
        if after:
            single, group, ready_at = self._pending_predecessors(
                name, after, Slot.of(release) if release is not None else EMPTY_SLOT, tasks,
            )
            pending_one = (single.value if single.present else None)
            pending = group or None
            release = (ready_at.value if ready_at.present else None)
        if release is None or release < now:
            release = now
        elif release > self._max_release:
            self._max_release = release
        the_metadata, bound_memory, pools, bound_bindings, memory_replica, memory_stage = (
            self._resolve_task_memory(options)
        )
        ledger = bound_memory.value if bound_memory.present else None
        bindings = bound_bindings.value if bound_bindings.present else None
        acq = prepared.acquire if acquire_override is None else acquire_override
        fr = prepared.free if free_override is None else free_override
        alloc_demands = prepared.allocation_demands
        # A compute-only task must not retain a global ledger and disable native execution.
        # Preserve explicit caller pools, which still require Python accounting.
        task_ledger = (ledger if (acq or fr or alloc_demands
                                  or bindings is not None) else None)
        self._sequence += 1
        event = Event(self._sequence, name, runtime_uid=self.uid)
        waiting_count = (1 if pending_one is not None
                         else (0 if pending is None else len(pending)))
        deliv_tuple = _coalesce_deliveries(deliveries) if deliveries else ()
        task = _Task(
            event, prepared.demand.copy() if prepared.demand else {},
            prepared.demand,
            waiting_count, release,
            prepared.latency, prepared.caps,
            acq, fr,
            owner, the_metadata, prepared.placement, alloc_demands,
            prepared.priority, prepared.coupled,
            Slot.of(on_complete) if on_complete is not None else EMPTY_SLOT,
            Slot.of(on_start) if on_start is not None else EMPTY_SLOT,
            {}, False, Slot.of(task_ledger) if task_ledger is not None else EMPTY_SLOT,
            memory_replica, memory_stage, pools,
            bound_bindings, (), prepared.cohort_size, Slot.of(prepared), EMPTY_SLOT, native_hook,
            prepared.cohort_widened, prepared.cohort_members,
            deliv_tuple, Slot.of({}) if deliv_tuple else EMPTY_SLOT, False,
            Slot.of(release) if waiting_count <= 1 else EMPTY_SLOT,
            pending_one.name if pending_one is not None else "",
            "publish" if pending_one is not None else "",
            EMPTY_SLOT, prepared.latency_from_first_service, EMPTY_SLOT,
            Slot.of(list(pending)) if wave_rec is not None and pending is not None else EMPTY_SLOT,
            prepared.hbm_accounting,
            Slot.of({}) if prepared.hbm_accounting else EMPTY_SLOT,
        )
        needs_hbm_split = bool(
            prepared.hbm_accounting and not prepared.coupled
            and _task_needs_hbm_bus_split(task)
        )
        if needs_hbm_split and not task.start_callback.present:
            task.start_callback = Slot.of(_hbm_bus_split_start_hook)
        tasks[event.sequence] = task
        ledger_state = self.state_ledger.value if self.state_ledger.present else None
        if (ledger_state is not None and after
                and (ledger_state._event_commits or ledger_state._causal_stack)):
            ledger_state._inherit_event_commits(event.sequence, after, at=now)
        if deliv_tuple:
            self._delivery_live += 1
        if prepared.hbm_accounting:
            self._hbm_acct_live += 1
        if wave_rec is not None:
            self._observe_submission(
                wave_rec, task, after, owner, pending_one, pending, needs_hbm_split,
                options["execution_origin"] if _SubmitField.ORIGIN in options else StageRole.WORK,
            )
        if self.task_uses_fifo(task):
            self._fifo_live += 1
        if self.task_blocks_native(task):
            self._inline_blocked += 1
        if the_metadata:
            occurrence = the_metadata.values_by_key.get("occurrence")
            if isinstance(occurrence, OccurrenceKey):
                record = self.occurrence_metrics.setdefault(
                    str(occurrence.launch),
                    _OccurrenceMetrics(occurrence))
                record.submitted += 1
        if pending_one is not None:
            pending_one._waiters.append(event.sequence)
        elif pending is not None:
            for predecessor in pending:
                predecessor._waiters.append(event.sequence)
        accel = self._accel.value if self._accel.present else None
        if (inline_control and accel is not None and accel.can_publish_control(self)
                and not waiting_count and release <= now and not self._completable
                and not (task.remaining or task.latency)
                and self._can_allocate(task)):
            # C has paused at the grant's dependency boundary. A zero-work
            # allocation can settle now using the ordinary Python ledger.
            self._start_ready(event.sequence)
            self._completable.pop()
            self._complete(task)
            return event
        if (accel is not None
                and not (self.state_ledger.present and self.state_ledger.value._event_commits)
                and accel.eligible(self, task)
                and not _task_needs_hbm_bus_split(task)
                and len(self._native_seqs) == len(tasks) - 1):
            pending_tup = ((pending_one,) if pending_one is not None
                           else (tuple(pending) if pending is not None else ()))
            accel.queue(self, event, task, pending_tup)
            self._native_seqs.add(event.sequence)
            if not accel.needs_external_start(task):
                if len(tasks) > self.peak_tasks:
                    self.peak_tasks = len(tasks)
                return event
        elif accel is not None and (pending_one is not None or pending is not None):
            accel.note_external_predecessors(
                self, (pending_one,) if pending_one is not None else pending or ())
        if pending_one is None and pending is None:
            self._queue_unblocked(event, release, now, prepared.priority)
        if len(tasks) > self.peak_tasks:
            self.peak_tasks = len(tasks)
        return event

    def _pending_predecessors(
        self, name: str, after: Iterable[Event] | Event, release: Slot[float],
        tasks: Mapping[int, _Task],
    ) -> tuple[Slot[Event], tuple[Event, ...], Slot[float]]:
        release_ms = (release.value if release.present else None)
        if isinstance(after, Event):
            dependencies: tuple[Event, ...] = (after,)
        else:
            dependencies = tuple(after)
            if len(dependencies) > 1:
                dependencies = tuple(dict.fromkeys(dependencies, False))
        pending: list[Event] = []
        for predecessor in dependencies:
            moment = predecessor.time
            if moment is None:
                sequence = predecessor.sequence
                if sequence not in tasks and sequence not in self._promises:
                    raise ExecutionError(f"dependency_not_submitted:{name}")
                pending.append(predecessor)
            elif release_ms is None or moment > release_ms:
                release_ms = moment
        release_slot = Slot.of(release_ms) if release_ms is not None else EMPTY_SLOT
        if len(pending) == 1:
            return Slot.of(pending[0]), (), release_slot
        return EMPTY_SLOT, tuple(pending), release_slot

    def _resolve_task_memory(
        self, options: _SubmissionOptions,
    ) -> tuple[TaskSubmissionFields, Slot[_MemoryTracker], frozenset[str], Slot[_MemoryBindings], int, int]:
        if TYPE_CHECKING:
            assert isinstance(self, _SubmissionRuntime)
        context = self._memory_context
        metadata = options["metadata"].snapshot() if "metadata" in options else _EMPTY_METADATA
        memory = options.get("memory")
        pools_source = options.get("memory_pools")
        bindings = options.get("memory_bindings")
        memory_replica = memory_stage = 0
        pools = self._memory_pools_frozen
        if context.present:
            scope = context.value
            if memory is None and scope.memory.present:
                memory = scope.memory.value
            pools = scope.pools
            memory_replica, memory_stage = scope.replica, scope.stage
            if bindings is None:
                bindings = scope.bindings
        ledger = Slot.of(memory) if memory is not None else self.memory
        if ledger.present and (pools or metadata or memory is not None):
            self._memory_ledgers[id(ledger.value)] = ledger.value
        if pools_source is not None:
            pools = pools_source if type(pools_source) is frozenset else self._intern_pool_set(pools_source)
        replica, stage = metadata.memory_coordinates(memory_replica, memory_stage)
        return metadata, ledger, pools, Slot.of(bindings) if bindings else EMPTY_SLOT, replica, stage


    def _submit_host_launch(
        self, prepared: _PreparedTask, name: str, obs_name: str,
        after: Sequence[Event] | Event, owner: str = "",
    ) -> tuple[Event, Event]:
        """Submit a host launch task and its start_boundary observer in one step."""
        if TYPE_CHECKING:
            assert isinstance(self, _SubmissionRuntime)
        if self._hbm_bus_aliases and prepared.hbm_bus_epoch != self._hbm_bus_epoch:
            prepared = _refresh_prepared_for_hbm_bus(self, prepared, name)
        now = self.now
        tasks = self._tasks
        single, group, ready_at = self._pending_predecessors(name, after, EMPTY_SLOT, tasks)
        pending_one = (single.value if single.present else None)
        pending = group or None
        release = (ready_at.value if ready_at.present else None)
        if release is None or release < now:
            release = now
        elif release > self._max_release:
            self._max_release = release
        _, bound_memory, pools, bound_bindings, memory_replica, memory_stage = self._resolve_task_memory({})
        bindings = bound_bindings.value if bound_bindings.present else None
        seq_launch = self._sequence + 1
        seq_obs = seq_launch + 1
        self._sequence = seq_obs
        launch = Event(seq_launch, name, runtime_uid=self.uid)
        obs = Event(seq_obs, obs_name, runtime_uid=self.uid)
        self._promises[seq_obs] = obs
        waiting_count = (1 if pending_one is not None
                         else (0 if pending is None else len(pending)))
        host_accounting = bool(
            prepared.acquire or prepared.free
            or prepared.allocation_demands or bindings is not None)
        task = _Task(
            launch, prepared.demand.copy() if prepared.demand else {},
            prepared.demand,
            waiting_count, release,
            prepared.latency, prepared.caps,
            prepared.acquire, prepared.free,
            owner, _EMPTY_METADATA, prepared.placement,
            prepared.allocation_demands,
            prepared.priority, prepared.coupled, EMPTY_SLOT, EMPTY_SLOT,
            {}, False,
            bound_memory if host_accounting else EMPTY_SLOT, memory_replica,
            memory_stage, pools,
            bound_bindings, (), prepared.cohort_size, Slot.of(prepared), Slot.of(obs), False,
            prepared.cohort_widened, prepared.cohort_members,
            hbm_accounting=prepared.hbm_accounting,
            hbm_credited=Slot.of({}) if prepared.hbm_accounting else EMPTY_SLOT,
        )
        tasks[seq_launch] = task
        if prepared.hbm_accounting:
            self._hbm_acct_live += 1
        wave_rec = self._wave_recorder.value if self._wave_recorder.present else None
        if wave_rec is not None:
            preds = (
                (pending_one.sequence,) if pending_one is not None
                else (tuple(p.sequence for p in pending) if pending is not None else ())
            )
            if isinstance(wave_rec, ExecutionRecorder):
                wave_rec.bind(task, after, StageRole.LAUNCH)
                wave_rec.start_boundary(launch, obs)
            wave_rec.on_submit(
                seq_launch, name,
                aliases=(owner,) if owner else (),
                predecessors=preds,
            )
        if self.task_uses_fifo(task):
            self._fifo_live += 1
        if self.task_blocks_native(task):
            self._inline_blocked += 1
        if pending_one is not None:
            pending_one._waiters.append(seq_launch)
        elif pending is not None:
            for predecessor in pending:
                predecessor._waiters.append(seq_launch)
        if pending_one is not None or pending is not None:
            if self._accel.present:
                self._accel.value.note_external_predecessors(
                    self, (pending_one,) if pending_one is not None else pending or ())
        elif release <= now:
            if seq_launch not in self._ready_seen:
                self._ready_seen.add(seq_launch)
                heapq.heappush(self._ready_heap, (prepared.priority, seq_launch))
        else:
            heapq.heappush(self._releases, (release, seq_launch))
        if len(tasks) > self.peak_tasks:
            self.peak_tasks = len(tasks)
        return launch, obs

    def _instant_done_event(self, name: str) -> Event:
        """Create an already-completed causal boundary at ``self.now``."""
        self._sequence += 1
        now = self.now
        event = Event(self._sequence, name, time=Slot.of(now), started=Slot.of(now), runtime_uid=self.uid)
        if self._wave_recorder.present and isinstance(self._wave_recorder.value, ExecutionRecorder):
            self._wave_recorder.value.publish(event)
        return event

    def future(self, name: str) -> Event:
        """A completion handle for a lazily generated finite program."""
        self._sequence += 1
        event = Event(self._sequence, name, runtime_uid=self.uid)
        self._promises[event.sequence] = event
        return event

    def boundary(self, name: str, *, after: Sequence[Event] = ()) -> Event:
        """A real zero-work causal boundary, not a fabricated duration.

        Host-submit, launch-admitted, state-visible and release markers can use
        this event instead of reusing an unrelated completion. The boundary
        becomes done with ``after`` and owns no resource work or allocation.
        """
        if TYPE_CHECKING:
            assert isinstance(self, _SubmissionRuntime)
        return self.submit(name, after=tuple(after))

    def start_boundary(self, task: Event, name: str = "") -> Event:
        """An event at the referenced task's actual start, not its completion.

        Use it to publish host submission or launch admission at the true
        boundary. An already-started task returns a completed historical
        marker at ``task.started``; an unsubmitted promise is rejected.
        """
        if not isinstance(task, Event):
            raise ExecutionError("start_boundary_requires_event")
        recorder = self._wave_recorder.value if self._wave_recorder.present else None
        label = name or task.name + ":started"
        if task.started is not None:
            self._sequence += 1
            event = Event(self._sequence, label, time=Slot.of(task.started),
                          started=Slot.of(task.started), runtime_uid=self.uid)
            if isinstance(recorder, ExecutionRecorder):
                recorder.start_boundary(task, event)
            return event
        t_obj = self._tasks.get(task.sequence)
        if t_obj is None:
            raise ExecutionError(f"start_boundary_requires_active_task:{task.name}")
        self._sequence += 1
        event = Event(self._sequence, label, runtime_uid=self.uid)
        self._promises[event.sequence] = event
        self._start_waiters.setdefault(task.sequence, []).append(event)
        if isinstance(recorder, ExecutionRecorder):
            recorder.start_boundary(task, event)
        return event

    def resolve(self, event: Event) -> None:
        if TYPE_CHECKING:
            assert isinstance(self, _SubmissionRuntime)
        del self._promises[event.sequence]
        event.time = self.now
        recorder = self._wave_recorder.value if self._wave_recorder.present else None
        if isinstance(recorder, ExecutionRecorder):
            recorder.publish(event)
        ledger_state = self.state_ledger.value if self.state_ledger.present else None
        saved_waiters = (
            tuple(event._waiters)
            if (ledger_state is not None and event._waiters
                and (ledger_state._event_commits or ledger_state._causal_stack
                     or event._callbacks))
            else ()
        )
        self._wake(event)
        callbacks = event._callbacks
        if callbacks:
            event._callbacks = ()
            for callback in callbacks:
                if isinstance(recorder, ExecutionRecorder):
                    recorder.invoke(callback, event)
                else:
                    callback(event)
        if (ledger_state is not None
                and (ledger_state._event_commits or ledger_state._causal_stack)):
            ledger_state._propagate_to_waiters(
                event.sequence, saved_waiters, at=event.time,
            )

    def on_complete(
        self, event: Event, callback: EventCallback, *,
        native_hook: bool = False,
    ) -> None:
        """Observe one event's completion without adding a resolver task.

        A live task appends to its own callback chain; a promise stores the
        callback and fires it exactly at ``resolve``; an already finished event
        fires immediately at the current call boundary.  No event time, order
        or dependency changes.  ``native_hook=True`` marks a pure framework
        boundary observer so the C11 kernel halts at that completion instant
        instead of handing back the whole frontier.
        """
        if TYPE_CHECKING:
            assert isinstance(self, _SubmissionRuntime)
        if event.time is not None:
            if self._wave_recorder.present and isinstance(self._wave_recorder.value, ExecutionRecorder):
                self._wave_recorder.value.invoke(callback, event)
            else:
                callback(event)
            return
        task = self._tasks.get(event.sequence)
        if task is not None:
            previous = task.callback
            task.callback = Slot.of(_chain_callbacks(previous.value, callback) if previous.present else callback)
            if native_hook:
                if not previous.present:
                    task.native_hook = True
            else:
                task.native_hook = False
            if not previous.present and self._accel.present:
                self._accel.value.on_callback_registered(
                    self, event, native_hook=native_hook)
            elif not native_hook and self._accel.present:
                self._accel.value.on_callback_registered(
                    self, event, native_hook=False)
            return
        if event.sequence in self._promises:
            event._callbacks += (callback,)
            return
        raise ExecutionError(f"callback_target_not_submitted:{event.name}")

    def _bound_access_work_and_place(
        self, bound: BoundAccess,
    ) -> tuple[dict[str, float], dict[str, tuple[int, ...]], tuple[tuple[str, float], ...]]:
        res_rates: dict[str, float] = {}
        if bound.pipe_row_id and bound.pipe_row_id in self.resources:
            res_p = self.resources[bound.pipe_row_id]
            res_rates[bound.pipe_row_id] = res_p.rate * (len(bound.copy_units) or 1) / res_p.units
        if bound.l2_row_id and bound.l2_row_id in self.resources:
            res_rates[bound.l2_row_id] = self.resources[bound.l2_row_id].rate
        raw_work = bound.stage_work(resource_rates=res_rates)
        for row_id in raw_work:
            if row_id not in self.resources:
                raise ExecutionError(f"resource_missing:{row_id}")
        place = {k: tuple(v) for k, v in bound.stage_placement().items() if k in raw_work}
        delivs = _coalesce_deliveries(
            (c.counter_id, c.work_per_progress) for c in bound.deliveries
        )
        return raw_work, place, delivs

    def _submit_allocation_boundary(
        self, name: str, stage: Stage, after: Sequence[Event], *, owner: str = "",
    ) -> Event:
        """Keep zero-work template grants and releases at native completion boundaries."""
        if TYPE_CHECKING:
            assert isinstance(self, _SubmissionRuntime)
        done = self.future(name + ":visible")
        prepared = self.prepared_stage(stage, stage.acquire, stage.free)

        annotations = TaskSubmissionFields.from_mapping(stage.metadata)

        def publish(ready: Event) -> None:
            event = self._submit_prepared(prepared, name, after=(ready,), owner=owner,
                                          metadata=annotations, inline_control=True)
            self.on_complete(event, resolve)

        def resolve(_event: Event) -> None:
            self.resolve(done)

        self.submit(name + ":allocation_ready", after=after, owner=owner,
                    on_complete=publish, native_hook=True)
        return done

    def _wait_for_dirty_sectors(
        self, name: str, memory_state: AdmissionMemoryView, bus: HbmBusSpec, event: Event,
        identity: tuple[int, str, int], coverage: SectorCoverage, resident: SectorCoverage,
        owner: str, priority: int, burst_rules: tuple[BurstTurnRule, ...],
        writeback_observer: Slot[_WritebackObserver],
    ) -> tuple[int, tuple[Event, ...]]:
        """Start outstanding evictions and wait only for overlapping nonresident sectors."""
        wb_die, wb_alloc, wb_ver = identity
        pending = memory_state.pop_matching_writebacks(wb_die, wb_alloc, wb_ver, coverage)
        if pending:
            self._launch_access_writebacks(
                name + ":dirty_writeback", _dirty_entries(pending), (event,),
                memory_state, bus, owner, priority, burst_rules=burst_rules, writeback_observer=writeback_observer,
            )
        active = self._inflight_writebacks
        row = (memory_state, wb_die, wb_alloc, wb_ver)
        waits = _overlapping_writebacks(active[row], coverage, resident) if row in active else ()
        return sum(item.bytes for item in pending), waits

    def submit_bound_access(
        self, name: str, bound: BoundAccess, *, after: Sequence[Event] = (),
        owner: str = "", priority: int = 0, **options: Unpack[_BoundAccessOptions],
    ) -> Event:
        """Submit a coupled transfer and publish live residency after delivery."""
        if TYPE_CHECKING:
            assert isinstance(self, _SubmissionRuntime)
        release = options.get("release", self.now)
        memory_state = options.get("memory_state")
        pattern = options.get("pattern")
        if memory_state is None or pattern is None:
            return self._submit_access_flow(name, bound, after=after, release=release,
                                            owner=owner, priority=priority)

        if not isinstance(memory_state, AdmissionMemoryView) or not bound.bind_config.present:
            return self._submit_custom_access(
                name, bound, memory_state, pattern, after, release, owner, priority, options,
            )

        on_delivery = options.get("on_delivery")
        on_writeback = options.get("on_writeback_service")
        access = LiveAccess(
            memory_state, pattern, bound.bind_config.value, bound.copy_units, bound.caps, bound.stage_limits,
            Slot.of(on_delivery) if on_delivery is not None else EMPTY_SLOT,
            Slot.of(on_writeback) if on_writeback is not None else EMPTY_SLOT,
            EMPTY_SLOT if callable(pattern) else Slot.of(bound.ledger.aligned_transfer_bytes),
            _access_rtt(options),
        )
        return self.submit_live_access(name, access, after=after, owner=owner, priority=priority, release=release)

    def submit_live_access(
        self, name: str, access: LiveAccess, *, after: Sequence[Event], owner: str, priority: int, release: float,
    ) -> Event:
        """Bind the transfer once its dependencies and preceding writes are settled."""
        if TYPE_CHECKING:
            assert isinstance(self, _SubmissionRuntime)
        done = self.future(name)
        admit = partial(self._admit_live_access, access, name, done, owner, priority)
        self.submit(name + ":admit", {}, after=after, release=release, owner=owner, priority=priority,
                    on_complete=admit, native_hook=True)
        return done

    def _admit_live_access(
        self, access: LiveAccess, name: str, done: Event, owner: str, priority: int,
        event: Event, resolved: Slot[MemoryAccessPattern] = EMPTY_SLOT, admit_extra: int = 0,
    ) -> None:
        # Retry via the method, never a recursive closure retaining the Engine
        # and the entire transfer graph until a cyclic collection.
        if TYPE_CHECKING:
            assert isinstance(self, _SubmissionRuntime)
        pattern, memory_state = access.pattern, access.state
        bus, burst_rules = access.binding.bus, access.binding.burst_rules
        writeback_observer = access.on_writeback
        pat = resolved.value if resolved.present else pattern() if callable(pattern) else pattern
        aligned = access.aligned if access.aligned.present else Slot.of(pat.runs.aligned_copy_bytes())
        resident = memory_state.resident_coverage_for(pat, aligned)
        coverage, working_set = memory_state.access_geometry(pat, aligned)
        wb_die, wb_alloc, wb_ver = _backing_identity(pat)
        if pat.direction == "read" and not coverage.empty:
            extra, wb_waits = self._wait_for_dirty_sectors(
                name, memory_state, bus, event, (wb_die, wb_alloc, wb_ver), coverage, resident,
                owner, priority, burst_rules, writeback_observer,
            )
            admit_extra += extra
            if wb_waits:
                def retry_wb(ready: Event) -> None:
                    resolved = pat
                    if not callable(pattern) and pat.reuse_key.present:
                        reuse = memory_state.resolve_reuse_key(pat.reuse_key.value)
                        if memory_state.is_resident(reuse):
                            resolved = replace(pat, reuse_key=Slot.of(reuse))
                    self._admit_live_access(access, name, done, owner, priority, ready, Slot.of(resolved), admit_extra)

                self.submit(name + ":wait_writeback", {}, after=wb_waits, owner=owner, priority=priority,
                            on_complete=retry_wb, native_hook=True)
                return

        key = pat.reuse_key.value if pat.reuse_key.present else None
        identity = None
        cacheable = (key is not None and aligned.value > 0
                     and pat.cache_policy not in (CACHE_POLICY_DISABLE, CACHE_POLICY_STREAMING))
        if key is not None and cacheable and key.die == pat.die and pat.direction == "read":
            identity = memory_state, key.die, key.backing_allocation, key.tensor_version
        fills = self._inflight_l2_fills
        pending = fills.get(identity) if identity is not None else None
        eff_l2 = memory_state._preview_effective_l2(key) if key is not None else 0
        can_fill = (
            eff_l2 > 0
            and memory_state._hit_fraction(working_set, eff_l2, die=key.die) > 0.0
        ) if key is not None else False
        waits = _overlapping_fills(pending, coverage, resident) if pending and can_fill else ()
        if waits:
            def retry(ready: Event) -> None:
                # Primitive callers may name different reuse streams for
                # the same allocation. Template lifetimes pin their key.
                resolved = pat
                if not callable(pattern) and key is not None:
                    reuse = memory_state.resolve_reuse_key(key)
                    if memory_state.is_resident(reuse):
                        resolved = replace(pat, reuse_key=Slot.of(reuse))
                self._admit_live_access(access, name, done, owner, priority, ready, Slot.of(resolved), admit_extra)

            self.submit(name + ":wait_fill", {}, after=waits, owner=owner, priority=priority,
                        on_complete=retry, native_hook=True)
            return

        live = _rebind_access(
            access.binding, pat, memory_state, access.copy_units, access.caps, access.stage_limits,
        )
        if key is not None and cacheable:
            # Other streams see the working-set pressure during the copy.
            memory_state._activate_key(key)
        ledger = live.ledger
        if not ledger.l2_hit_bytes:
            resident = EMPTY_COVERAGE
        fill = None
        retains_fill = not (not memory_state.arch_id.present and pat.cache_policy == CACHE_POLICY_LAST_USE)
        if identity is not None and key is not None and ledger.dram_sector_bytes and retains_fill:
            eff_post = memory_state._preview_effective_l2(key)
            if eff_post > 0 and memory_state._hit_fraction(working_set, eff_post, die=key.die) > 0.0:
                fill = self.future(name + ":l2_fill")
                fills.setdefault(identity, {})[fill] = coverage, resident

        def publish(extra: int) -> None:
            if fill is not None and identity is not None:
                del fills[identity][fill]
                if not fills[identity]:
                    del fills[identity]
                self.resolve(fill)
            if access.on_delivery.present:
                access.on_delivery.value(ledger, resident, extra)
            self.resolve(done)

        def complete(transfer: Event) -> None:
            extra_self = _settle_access(memory_state, pat, ledger, resident, coverage)
            drained = memory_state.drain_writebacks(bus.die)
            entries = []
            if extra_self:
                entries.append((wb_die, wb_alloc, wb_ver, coverage, extra_self))
            entries.extend(_dirty_entries(drained))
            extra = sum(amt for _, _, _, _, amt in entries)
            if entries:
                self._launch_access_writebacks(
                    name + ":dirty_writeback", entries, (transfer,),
                    memory_state, bus, owner, priority, burst_rules=burst_rules,
                    on_done=Slot.of(lambda: publish(admit_extra + extra)),
                    writeback_observer=writeback_observer)
            else:
                publish(admit_extra)

        exposed_rtt_ms = resolve_admission_cold_read_rtt_ms(
            pat, ledger, Slot.of(bus), **access.rtt,
        )
        transfer_after = (event,)
        if exposed_rtt_ms > 0.0:
            rtt_ev = self.submit(
                name + ":cold_read_rtt", {}, after=(event,),
                latency=exposed_rtt_ms, owner=owner, priority=priority,
            )
            transfer_after = (rtt_ev,)
        done.started = event.time
        self._submit_access_flow(
            name, live, after=transfer_after, owner=owner, priority=priority,
            callback=complete,
        )

    def _launch_access_writebacks(
        self, tag: str, entries: Sequence[_WritebackEntry], after_events: Sequence[Event],
        memory_state: AdmissionMemoryView | _AccessState, bus: HbmBusSpec, owner: str, priority: int,
        *, burst_rules: Sequence[BurstTurnRule] = (),
        writeback_observer: Slot[_WritebackObserver] = EMPTY_SLOT,
        on_done: Slot[_CompletionHook] = EMPTY_SLOT,
    ) -> Event:
        if TYPE_CHECKING:
            assert isinstance(self, _SubmissionRuntime)
        total_payload = sum(amt for _, _, _, _, amt in entries)
        total_service = 0.0
        for die, _, _, cov, amt in entries:
            spec = bus.memory_access
            if not spec.present and isinstance(memory_state, AdmissionMemoryView):
                spec = memory_state.memory_access_for(die)
            total_service += _writeback_service_bytes(cov, amt, spec, burst_rules)
        wb_done = self.future(tag + ":done")
        wbs = self._inflight_writebacks
        registered = []
        for die, alloc, version, cov, _ in entries:
            ident = memory_state, die, alloc, version
            bucket = wbs.setdefault(ident, {})
            bucket[wb_done] = bucket[wb_done].union(cov) if wb_done in bucket else cov
            registered.append(ident)
        registered = list(dict.fromkeys(registered, False))

        def finish(_ev: Event) -> None:
            for ident in registered:
                bucket = wbs.get(ident)
                if bucket is not None:
                    bucket.pop(wb_done, None)
                    if not bucket:
                        del wbs[ident]
            if isinstance(memory_state, AdmissionMemoryView):
                for die, alloc, version, cov, amt in entries:
                    memory_state.record_writeback_coverage(die, alloc, version, cov, amt)
            if writeback_observer.present:
                writeback_observer.value(total_payload, total_service)
            self.resolve(wb_done)
            if on_done.present:
                on_done.value()

        work = {term.row_id: term.ms_per_progress for term in bus.terms_for("write", total_service)
                if term.ms_per_progress}
        self.submit(tag, work, after=after_events, owner=owner, priority=priority,
                    coupled=len(work) > 1, deliveries=((bus.ctr_w, total_payload),),
                    on_complete=finish, native_hook=True)
        return wb_done

    def _submit_custom_access(
        self, name: str, bound: BoundAccess, state: AdmissionMemoryView | _AccessState,
        pattern: MemoryAccessPattern | Callable[[], MemoryAccessPattern], after: Sequence[Event],
        release: float, owner: str, priority: int, options: _BoundAccessOptions,
    ) -> Event:
        """Preview custom admission state at start and settle residency strictly at completion."""
        if TYPE_CHECKING:
            assert isinstance(self, _SubmissionRuntime)
        on_delivery = options.get("on_delivery")
        on_writeback_service = options.get("on_writeback_service")
        writeback_observer = Slot.of(on_writeback_service) if on_writeback_service is not None else EMPTY_SLOT
        work, placement, deliveries = self._bound_access_work_and_place(bound)
        is_view = isinstance(state, AdmissionMemoryView)
        live_pat = None
        live_ledger = bound.ledger
        live_resident = EMPTY_COVERAGE
        live_cov = EMPTY_COVERAGE
        done = self.future(name) if is_view else None

        def admit(event: Event) -> None:
            nonlocal live_pat, live_ledger, live_resident, live_cov
            pat = pattern() if callable(pattern) else pattern
            live_pat = pat
            if isinstance(state, AdmissionMemoryView):
                pat_aligned = pat.runs.aligned_copy_bytes() if callable(pattern) else bound.ledger.aligned_transfer_bytes
                live_resident = state.resident_coverage_for(pat, Slot.of(pat_aligned))
                live_cov, _ = state.access_geometry(pat, Slot.of(pat_aligned))
                if not bound.ledger.l2_hit_bytes:
                    live_resident = EMPTY_COVERAGE
            if not bound.bind_config.present:
                return
            live = _rebind_access(
                bound.bind_config.value, pat, state, bound.copy_units, bound.caps, bound.stage_limits,
            )
            live_ledger = live.ledger
            live_work, live_place, live_deliveries = self._bound_access_work_and_place(live)
            task = self._tasks[event.sequence]
            had_fifo, had_deliveries = self.task_uses_fifo(task), bool(task.deliveries)
            task.demand, task.remaining, task.placement = live_work, dict(live_work), live_place
            task.coupled, task.prepared = bool(live_work), EMPTY_SLOT
            task.deliveries, task.delivered_acc = live_deliveries, Slot.of({}) if live_deliveries else EMPTY_SLOT
            self._fifo_live += self.task_uses_fifo(task) - had_fifo
            self._delivery_live += bool(live_deliveries) - had_deliveries

        def settle(transfer: Event) -> None:
            pat = live_pat if live_pat is not None else (pattern() if callable(pattern) else pattern)
            if not isinstance(state, AdmissionMemoryView):
                state.admit_access(pat, live_ledger.aligned_transfer_bytes)
                if on_delivery is not None:
                    on_delivery(live_ledger, EMPTY_COVERAGE, 0)
                return
            extra_self = _settle_access(state, pat, live_ledger, live_resident, live_cov)
            drained = state.drain_writebacks(pat.die)
            wb_die, wb_alloc, wb_ver = _backing_identity(pat)
            entries = []
            if extra_self:
                entries.append((wb_die, wb_alloc, wb_ver, live_cov, extra_self))
            for item in drained:
                item_cov = item.coverage if not item.coverage.empty else SectorCoverage(intervals=item.ranges)
                entries.append((item.die, item.key.backing_allocation, item.key.tensor_version, item_cov, item.bytes))
            extra = sum(amt for _, _, _, _, amt in entries)
            if entries:
                bus = next((b for b in self._hbm_bus_aliases.values() if b.die == pat.die), None)
                if bus is None:
                    raise ExecutionError(f"dirty_writeback_requires_hbm_bus:d{pat.die}:{extra}")
                self._launch_access_writebacks(
                    name + ":dirty_writeback", entries, (transfer,),
                    state, bus, owner, priority,
                    on_done=Slot.of(lambda: _finish_custom_view(extra)),
                    writeback_observer=writeback_observer,
                )
            else:
                _finish_custom_view(0)

        def _finish_custom_view(extra: int) -> None:
            if on_delivery is not None:
                on_delivery(live_ledger, live_resident, extra)
            if done is None:
                raise ExecutionError("admission_memory_view_completion_required")
            self.resolve(done)

        needs_start = is_view or bound.bind_config.present or callable(pattern)
        hooks: _AccessStartOptions = {"on_start": admit} if needs_start else {}
        ev = self.submit(
            name, work=work, after=after, release=release, owner=owner, priority=priority,
            placement=placement, coupled=bool(work), caps=bound.caps,
            on_complete=settle,
            native_hook=not needs_start,
            deliveries=deliveries, **hooks,
        )
        if done is not None:
            return done
        return ev

    def _submit_access_flow(
        self, name: str, bound: BoundAccess, *, after: Sequence[Event], owner: str,
        priority: int, **options: Unpack[_FlowOptions],
    ) -> Event:
        if TYPE_CHECKING:
            assert isinstance(self, _SubmissionRuntime)
        release = options.get("release", self.now)
        callback = options.get("callback")
        work, placement, deliveries = self._bound_access_work_and_place(bound)
        hooks: _AccessCompletionOptions = {"on_complete": callback} if callback is not None else {}
        return self.submit(
            name, work=work, after=after, release=release, owner=owner, priority=priority,
            placement=placement, coupled=bool(work), deliveries=deliveries, caps=bound.caps,
            native_hook=callback is not None, **hooks,
        )

    def _wake(self, event: Event, *, native: bool = False) -> None:
        if TYPE_CHECKING:
            assert isinstance(self, _SubmissionRuntime)
        frontier.wake_successors(
            self, event, native_sequences=self._native_seqs, deliver_native=self._native_deliver, native=native,
        )
    def _push_ready(self, key: int) -> None:
        frontier.push_ready(self, key)
    def _push_completable(self, key: int) -> None:
        frontier.push_completable(self, key)
    def _queue(self, task: _Task) -> None:
        frontier.queue_ready(self, task)


def _rebind_access(
    config: AccessBinding, pattern: MemoryAccessPattern, state: AdmissionMemoryView | _AccessState,
    copy_units: tuple[int, ...], caps: Mapping[str, float], stage_limits: tuple[StageLimit, ...],
) -> BoundAccess:
    return bind_memory_access(
        pattern, Slot.of(state) if isinstance(state, AdmissionMemoryView) else EMPTY_SLOT,
        hbm_bus=config.bus, copy_hit_bytes_per_ms=config.hit_rate, copy_miss_bytes_per_ms=config.miss_rate,
        l2_bytes_per_ms=config.l2_rate, pipe_row_id=config.pipe_row, l2_row_id=config.l2_row,
        burst_rules=config.burst_rules, nominal_pipe_bytes_per_ms=Slot.of(config.nominal_rate),
        copy_units=copy_units, caps=caps, stage_limits=stage_limits,
    )


def _writeback_service_bytes(cov: SectorCoverage, payload_amt: int, spec: Slot[MemoryAccessSpec], burst_rules: Sequence[BurstTurnRule]) -> float:
    """Compute representation-invariant burst-aligned HBM write service bytes."""
    burst = spec.value.hbm_burst_granule_bytes if spec.present else 0
    if cov.empty or (burst <= 0 and not burst_rules):
        return float(payload_amt)
    has_gaps = bool(cov.periodic) or len(cov.intervals) > 1
    payload_svc = 0.0
    if has_gaps and burst > 0:
        burst_ivs = [((lo // burst) * burst, _align_up(hi, burst)) for lo, hi in cov.intervals]
        burst_per: list[PeriodicSectorRun] = []
        for pr in cov.periodic:
            run = AddressRun(pr.base_byte, pr.rows, pr.row_bytes, pr.stride_bytes)
            if _run_is_sector_contiguous(run, burst):
                end_b = pr.base_byte + (pr.rows - 1) * pr.stride_bytes + pr.row_bytes
                burst_ivs.append(((pr.base_byte // burst) * burst, _align_up(end_b, burst)))
            else:
                burst_per.append(
                    PeriodicSectorRun(pr.base_byte, pr.rows, pr.row_bytes, pr.stride_bytes, burst).canonical()
                )
        burst_cov = SectorCoverage(
            intervals=_merge_byte_intervals(burst_ivs) if burst_ivs else (),
            periodic=tuple(dict.fromkeys(burst_per, False)),
        )
        payload_svc = float(burst_cov.measure_bytes())
    elif cov.intervals:
        payload_svc = float(_measure_byte_intervals(cov.intervals))
    if burst_rules:
        rule_svc = 0.0
        for pr in cov.periodic:
            eff = burst_turnaround_efficiency(pr.row_bytes, pr.stride_bytes, burst_rules)
            rule_svc += pr.total_bytes() / eff
        ivs = cov.intervals
        n_ivs = len(ivs)
        for idx, (lo, hi) in enumerate(ivs):
            width = hi - lo
            stride = (
                (ivs[idx + 1][0] - lo) if idx + 1 < n_ivs
                else ((lo - ivs[idx - 1][0]) if idx > 0 else width)
            )
            rule_svc += width / burst_turnaround_efficiency(width, stride, burst_rules)
        payload_svc = max(payload_svc, rule_svc)
    scale_svc = float(_measure_byte_intervals(cov.scale_intervals)) if cov.scale_intervals else 0.0
    return max(float(payload_amt), payload_svc + scale_svc)


def _overlapping_writebacks(
    pending: Mapping[Event, SectorCoverage], requested: SectorCoverage, resident: SectorCoverage,
) -> tuple[Event, ...]:
    waits = []
    for done, wb_cov in pending.items():
        overlap = _cov_overlap(requested, wb_cov)
        if overlap:
            if resident.empty:
                waits.append(done)
            else:
                excluded = (_cov_overlap(requested, resident) + _cov_overlap(wb_cov, resident)
                            - _cov_overlap(requested.union(wb_cov), resident))
                if overlap > excluded:
                    waits.append(done)
    return tuple(waits)


def _overlapping_fills(
    pending: Mapping[Event, tuple[SectorCoverage, SectorCoverage]], requested: SectorCoverage, resident: SectorCoverage,
) -> tuple[Event, ...]:
    waits = []
    for done, (filling, previously_resident) in pending.items():
        overlap = _cov_overlap(requested, filling)
        if overlap:
            if resident.empty and previously_resident.empty:
                waits.append(done)
                continue
            available = resident.union(previously_resident)
            excluded = (_cov_overlap(requested, available) + _cov_overlap(filling, available)
                        - _cov_overlap(requested.union(filling), available))
            if overlap > excluded:
                waits.append(done)
    return tuple(waits)


def _admit_cold_scale_intervals(
    state: AdmissionMemoryView, pattern: MemoryAccessPattern,
    scale_ivs: tuple[tuple[int, int], ...], aligned: int,
) -> None:
    """Admit cold scale-only sectors when payload sectors were warm and evicted in flight."""
    reuse = state._key(pattern, aligned)
    if not reuse.present:
        return
    key = reuse.value
    state._activate_key(key)
    eff = state.effective_l2_bytes(key.die)
    legacy_last = not state.arch_id.present and pattern.cache_policy == CACHE_POLICY_LAST_USE
    scale_cov = SectorCoverage(scale_intervals=scale_ivs)
    scale_bytes = _measure_byte_intervals(scale_ivs)
    sec = pattern.runs._resolved_sector_bytes()
    state.record_directional_access(
        DirectionalAccessRecord(
            direction=pattern.direction,
            die=key.die,
            allocation_id=key.backing_allocation,
            tensor_version=key.tensor_version,
            sector_bytes=sec,
            sector_coverage=Slot.of(scale_cov),
            missed_coverage=Slot.of(scale_cov),
            scale_intervals=scale_ivs,
            dram_miss_bytes=scale_bytes,
            dram_sector_bytes=scale_bytes,
            l2_hit_bytes=0,
            writeback=False,
        ),
        use_missed=True,
    )
    spec = state.memory_access_for(pattern.die)
    line = (
        pattern.runs.l2_line_bytes.value_or(0) or (spec.value.l2_line_bytes if spec.present else 0)
        or pattern.runs.l2_sector_bytes.value_or(0) or (spec.value.l2_sector_bytes if spec.present else 0)
    )
    footprint = state._footprint(scale_cov, line)
    ws = max(pattern.reuse_distance_bytes.value_or(footprint), footprint)
    if eff <= 0 or legacy_last or not state._hit_fraction(ws, eff, die=key.die):
        return
    existing = state._existing(pattern, key, eff, preview=False)
    if existing.present:
        ov = _cov_overlap(scale_cov, existing.value.coverage_snapshot())
        if state._merge_entry_inplace(
            existing.value, pattern, scale_cov, ws, eff,
            True, False, EMPTY_COVERAGE, scale_bytes, ov,
        ):
            state._evict_over_capacity(key.die, protect_key=Slot.of(key))
            return
    previous = state._resident.get(key)
    if previous is not None and not previous.evicted:
        state._settle_eviction(previous)
    state._touch_resident(_ResidentL2Entry(
        key=key, working_set_bytes=ws, version=pattern.version,
        dirty=False, private_workspace=pattern.visibility.private_workspace,
        resident_coverage=scale_cov, resident_bytes=scale_bytes,
        cache_policy=pattern.cache_policy,
        resident_scale_intervals=scale_ivs,
    ))
    state._evict_over_capacity(key.die, protect_key=Slot.of(key))


def _settle_access(
    state: AdmissionMemoryView, pattern: MemoryAccessPattern, ledger: ByteLedger,
    resident: SectorCoverage, coverage: SectorCoverage,
) -> int:
    aligned = ledger.aligned_transfer_bytes
    if pattern.direction == "read" and not resident.empty:
        current = state.resident_coverage_for(pattern, Slot.of(aligned))
        if current != resident and _cov_overlap(coverage, current.union(resident)) > _cov_overlap(coverage, current):
            # Previously warm sectors that were evicted in flight were never
            # fetched. Only the cold part (payload and/or scales) can return to L2.
            cold_payload = tuple(
                run for warm, run in _residency_runs(
                    tuple(_coverage_runs(coverage)), tuple(_coverage_runs(resident)),
                ) if not warm
            )
            cold_scale_ivs = (
                _subtract_byte_intervals(coverage.scale_intervals, resident.scale_intervals)
                if (coverage.scale_intervals and resident.scale_intervals)
                else coverage.scale_intervals
            )
            if not cold_payload and not cold_scale_ivs:
                return 0
            if not cold_payload:
                _admit_cold_scale_intervals(state, pattern, cold_scale_ivs, aligned)
                return 0
            plan = _access_plan(pattern.runs, state.memory_access_for(pattern.die))
            if cold_scale_ivs:
                lo0, hi0 = cold_scale_ivs[0]
                cold_plan = replace(
                    plan, runs=cold_payload, scale_bytes=hi0 - lo0, scale_base_byte=Slot.of(lo0),
                )
            else:
                cold_plan = replace(plan, runs=cold_payload, scale_bytes=0, scale_base_byte=EMPTY_SLOT)
            state.admit_access(replace(pattern, runs=cold_plan), Slot.of(aligned))
            if len(cold_scale_ivs) > 1:
                _admit_cold_scale_intervals(state, pattern, cold_scale_ivs[1:], aligned)
            return 0
    if pattern.direction == "write" and ledger.dram_sector_bytes:
        # The original flow already published these bytes to HBM.
        pattern = replace(pattern, visibility=replace(pattern.visibility, live_out=True))
    _, miss = state.admit_access(pattern, Slot.of(aligned))
    if pattern.direction == "write" and ledger.l2_hit_bytes and miss:
        # Reservation or stream pressure can remove capacity during the write.
        return _cov_bytes(coverage)
    return 0
