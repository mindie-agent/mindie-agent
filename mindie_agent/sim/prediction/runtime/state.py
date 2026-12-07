# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""The one mutable execution root for a causal runtime.

[Role] Own every mutable array of one causal universe: live tasks, frontier
  heaps, event counters, resource occupancy, capacity domains, state versions,
  host cursors, program cursors and bounded observers.
[Invariants] Exactly one owner runtime per domain; Engine is the only writer of
  the clock/frontier/transaction fields. Memory, conductors and executions hold
  views into this object, never a second allocation/state dictionary.
[Timeouts & Locks] None; all mutation happens on the calling Engine thread.
[Side-Effect Policy] Construction allocates the bounded containers; helpers
  here expose ownership/claim/snapshot only.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Hashable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    NamedTuple,
    Protocol,
    Self,
    TypedDict,
    TypeVar,
    Unpack,
    overload,
    runtime_checkable,
)
from uuid import uuid4

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonValue, Slot

from .contracts import AllocationKey, CapacityDomainState, OccurrenceKey, PortBinding
from .engine_types import Allocation, Event, Resource, _CoupledRows, _MemoryTracker
from .l2_residency import AdmissionMemoryView
from .memory_physics import MemoryAccessPattern, ReuseKey

if TYPE_CHECKING:
    from _typeshed import SupportsKeysAndGetItem

    from ..engine_periodic.detector import CycleDetector
    from .engine_types import (
        TaskSubmissionFields,
        _MemoryGrant,
        _PairCacheEntry,
        _PreparedTask,
        _SubmissionValue,
        _Task,
    )
    from .host import HostCursor
    from .memory_physics import SectorCoverage
    from .state_ledger import StateLedger

    _ResourceRows = SupportsKeysAndGetItem[str, Resource] | Iterable[tuple[str, Resource]]


_RunId = int | str
_PeriodicTask = tuple[_RunId, int, int, str]
_PeriodicEpoch = tuple[tuple[_RunId, int, int], ...]
_PeriodicLandmark = tuple[_PeriodicEpoch, int] | tuple[_PeriodicEpoch, int, int]
_AllocationInventory = tuple[tuple[str, float, tuple[int, ...], int], ...]
_PoolInventory = tuple[tuple[str, float, tuple[tuple[int, float], ...]], ...]
_GrantInventory = tuple[tuple[str, int, tuple[tuple[str, Hashable], ...]], ...]
_AllocationFrontier = tuple[_AllocationInventory, _PoolInventory, _GrantInventory]
_AllocationFrontierCache = tuple[int, _AllocationInventory, _PoolInventory, _GrantInventory]
_LiveFoldBaseline = tuple[
    tuple[int, int], tuple[Hashable, ...], float, int, int, int, int,
    dict[str, float], dict[str, float], dict[str, float], dict[str, float], str,
]


class _LiveSkipHook(Protocol):
    def __call__(self, cycles: int, /) -> None: ...


class _WaveHook(Protocol):
    def __call__(self) -> None: ...


class _PeriodicRun(TypedDict, total=False):
    phase_ordinal: int
    phase_end: int
    total: int
    next: int
    finished: int
    slots: tuple[int, ...]
    persistent_allocations: tuple[Allocation, ...]
    indexed: bool
    live_read_fold: bool
    name_prefix: str
    live_tiles: set[int]
    retire_tiles: dict[int, int]
    on_live_skip_commit: _LiveSkipHook
    plateau_eligible: bool
    view: AdmissionMemoryView
    die: int
    _fold_prev: _LiveFoldBaseline
    period_completions: list[tuple[MemoryAccessPattern, int]]
    obs_records: list[tuple[MemoryAccessPattern, Slot[ReuseKey], int, int, int]]


@dataclass(slots=True)
class _PeriodicObservation:
    now: float
    sequence: int
    serviced: dict[str, float]
    busy: dict[str, float]
    delivered: dict[str, float]
    hbm_accounting: dict[str, float]
    advance_steps: int
    clock_steps: Slot[list[float]]
    landmark: _PeriodicLandmark
    allocation_event_count: int
    completed: int
    external_completions: int
    runs: dict[_RunId, tuple[int, int]]


_StreamKey = int | tuple[int, int]


@dataclass(slots=True)
class _CatalogCursor:
    nodes: dict[int, Event] = field(default_factory=dict)
    starts: dict[int, Event] = field(default_factory=dict)
    ports: dict[str, PortBinding] = field(default_factory=dict)
    allocations: dict[str, AllocationKey] = field(default_factory=dict)
    next_index: int = 0
    finished: int = 0
    live: set[int] = field(default_factory=set)
    closed: bool = False
    previous: dict[_StreamKey, Event] = field(default_factory=dict)
    previous_starts: dict[_StreamKey, Event] = field(default_factory=dict)


@dataclass(slots=True)
class _OccurrenceMetrics:
    occurrence: OccurrenceKey
    submitted: int = 0
    started: int = 0
    completed: int = 0
    service: dict[str, float] = field(default_factory=dict)


class _CoupledService(NamedTuple):
    demand: dict[str, float]
    cap_limit: float
    solo_rates: tuple[tuple[str, float], ...]
    rows: Slot[_CoupledRows]


class _AccessState(Protocol):
    def admit_access(self, pattern: MemoryAccessPattern, aligned: int, /) -> int: ...


_AccessIdentity = tuple[AdmissionMemoryView | _AccessState, int, str, int]


class _CacheDomain(Protocol):
    def clone(self) -> Self: ...


#: Immutable empty pool set shared by runtimes that declare no memory domain.
_EMPTY_FROZENSET: frozenset[str] = frozenset()


#: Allocation evidence is an independent bounded audit stream.  It is not the
#: opt-in task trace: disabling the verbose ``trace`` must never change what
#: allocation evidence a settled run reports.
ALLOCATION_TRACE_CAPACITY = 8192
DEFAULT_ZERO_PROGRESS_LIMIT = 100_000
_NO_POOL_CAPACITIES: Mapping[str, float] = MappingProxyType({})
_NO_POOL_UNITS: Mapping[str, int] = MappingProxyType({})


class _TraceLimits(TypedDict, total=False):
    maxlen: int


@runtime_checkable
class _BoundedTrace(Protocol):
    @property
    def maxlen(self) -> int: ...


_TaskTraceValue = (
    JsonValue | Mapping[str, JsonValue] | dict[str, float]
    | dict[str, tuple[int, ...]]
)
_TaskTraceRecord = dict[str, "_TaskTraceValue | Mapping[str, _SubmissionValue]"]
_TaskTraceEntry = _TaskTraceRecord | tuple[
    str, str, Slot[float], float, dict[str, float], dict[str, float],
    "TaskSubmissionFields", dict[str, tuple[int, ...]], bool,
]
_AllocationTraceRecord = dict[str, str | float | tuple[int, ...]]
_AllocationTraceEntry = _AllocationTraceRecord | tuple[float, bool, "Allocation", str]


class _LazyTraceDeque:
    """Bounded ring buffer materializing task trace dicts only when read."""

    __slots__ = ("_dq", "maxlen", "_ext_mut")

    def __init__(self, iterable: Iterable[_TaskTraceEntry] = (), **limits: Unpack[_TraceLimits]) -> None:
        self._dq = deque(iterable, maxlen=limits.get("maxlen"))
        self.maxlen = self._dq.maxlen
        self._ext_mut = 0

    @staticmethod
    def _to_dict(row: _TaskTraceEntry) -> _TaskTraceRecord:
        if isinstance(row, dict):
            return row
        name, owner, start, end, demand, service, annotations, placement, coupled = row
        return {
            "task": name,
            "owner": owner,
            "start_ms": start.value if start.present else JsonNull.NULL,
            "end_ms": end,
            "demand": demand.copy() if demand else {},
            "serviced": service,
            "metadata": annotations.values_by_key,
            "placement": placement.copy() if placement else {},
            "coupled": coupled,
        }

    def append(self, item: _TaskTraceEntry) -> None:
        self._dq.append(item)
        self._ext_mut += 1

    def clear(self) -> None:
        self._dq.clear()
        self._ext_mut += 1

    def __len__(self) -> int:
        return len(self._dq)

    def __bool__(self) -> bool:
        return bool(self._dq)

    def __iter__(self) -> Iterator[_TaskTraceRecord]:
        return (self._to_dict(r) for r in self._dq)

    def __reversed__(self) -> Iterator[_TaskTraceRecord]:
        return (self._to_dict(r) for r in reversed(self._dq))

    def __getitem__(self, index: int) -> _TaskTraceRecord:
        return self._to_dict(self._dq[index])

    def __repr__(self) -> str:
        return repr(deque((self._to_dict(r) for r in self._dq), maxlen=self.maxlen))


class _LazyAllocTraceDeque:
    """Bounded ring buffer materializing allocation audit dicts only when read."""

    __slots__ = ("_dq", "maxlen", "_ext_mut")

    def __init__(self, iterable: Iterable[_AllocationTraceEntry] = (), **limits: Unpack[_TraceLimits]) -> None:
        self._dq = deque(iterable, maxlen=limits.get("maxlen"))
        self.maxlen = self._dq.maxlen
        self._ext_mut = 0

    @staticmethod
    def _to_dict(row: _AllocationTraceEntry) -> _AllocationTraceRecord:
        if isinstance(row, dict):
            return row
        t_ms, is_acq, item, tname = row
        return {
            "time": t_ms,
            "action": "acquire" if is_acq else "release",
            "name": item.name,
            "pool": item.pool,
            "size": item.size,
            "units": item.units,
            "task": tname,
        }

    def append(self, item: _AllocationTraceEntry) -> None:
        self._dq.append(item)
        self._ext_mut += 1

    def clear(self) -> None:
        self._dq.clear()
        self._ext_mut += 1

    def __len__(self) -> int:
        return len(self._dq)

    def __bool__(self) -> bool:
        return bool(self._dq)

    def __iter__(self) -> Iterator[_AllocationTraceRecord]:
        return (self._to_dict(r) for r in self._dq)

    def __reversed__(self) -> Iterator[_AllocationTraceRecord]:
        return (self._to_dict(r) for r in reversed(self._dq))

    def __getitem__(self, index: int) -> _AllocationTraceRecord:
        return self._to_dict(self._dq[index])

    def __repr__(self) -> str:
        return repr(deque((self._to_dict(r) for r in self._dq), maxlen=self.maxlen))


_Default = TypeVar("_Default")


class _ResourceTable(dict[str, "Resource"]):
    """Track edits while keeping resource lookups on the dict fast path."""

    def __init__(self, resources: Mapping[str, Resource], version: int) -> None:
        super().__init__(resources)
        self.version = version

    def __setitem__(self, name: str, resource: Resource, /) -> None:
        super().__setitem__(name, resource)
        self.version += 1

    def __delitem__(self, name: str, /) -> None:
        super().__delitem__(name)
        self.version += 1

    def clear(self) -> None:
        super().clear()
        self.version += 1

    @overload
    def pop(self, name: str, /) -> Resource: ...

    @overload
    def pop(self, name: str, default: _Default, /) -> Resource | _Default: ...

    def pop(self, name: str, /, *default: _Default) -> Resource | _Default:
        if len(default) > 1:
            raise TypeError(f"pop expected at most 2 arguments, got {1 + len(default)}")
        resource = super().pop(name, default[0]) if default else super().pop(name)
        self.version += 1
        return resource

    def popitem(self) -> tuple[str, Resource]:
        item = super().popitem()
        self.version += 1
        return item

    def setdefault(self, name: str, default: Resource, /) -> Resource:
        if name not in self:
            self[name] = default
        return self[name]

    def update(self, rows: _ResourceRows = (), /, **kwargs: Resource) -> None:
        # A failing iterable can still have inserted some of its rows.
        self.version += 1
        super().update(rows, **kwargs)



class RuntimeState:
    def __init__(
        self, *, resources: Mapping[str, Resource], pools: Mapping[str, float] = _NO_POOL_CAPACITIES,
        trace_limit: int = 0, pool_units: Mapping[str, int] = _NO_POOL_UNITS,
        zero_progress_limit: int = DEFAULT_ZERO_PROGRESS_LIMIT,
    ) -> None:
        self.uid = uuid4().hex
        self.capacity_domains: dict[str, CapacityDomainState] = {}
        self.state_versions: dict[str, list[int]] = {}
        self.cache_domains: dict[str, _CacheDomain] = {}
        self.program_cursors: dict[int, _CatalogCursor] = {}
        self.occurrence_metrics: dict[str, _OccurrenceMetrics] = {}
        self.host_fifos: dict[str, HostCursor] = {}
        self.dirty_resource_components: set[str] = set()
        self._resources = _ResourceTable(resources, 0)
        self.pools = dict(pools)
        self.pool_units = {name: pool_units.get(name, 1) for name in self.pools}
        self.zero_progress_limit = zero_progress_limit
        # Optional T08 Memory budget. None keeps pure hardware-only contexts.
        self.memory: Slot[_MemoryTracker] = EMPTY_SLOT
        self.memory_pools: set[str] = set()
        #: Frozen view of ``memory_pools``; rebuilt only when the set changes.
        self._memory_pools_frozen: frozenset[str] = _EMPTY_FROZENSET
        #: Interned Engine-owned pool sets created by ``memory_scope``.
        self._engine_pool_sets: dict[tuple[str, ...], frozenset[str]] = {}
        self._engine_pool_set_ids: set[int] = set()
        # Actual granted allocation name -> binding/replica/ledger. The grant
        # stays live until the allocation's real free boundary, not when the
        # acquiring task happens to complete.
        self._memory_grants: dict[str, _MemoryGrant] = {}
        self._inflight_writebacks: dict[_AccessIdentity, dict[Event, SectorCoverage]] = {}
        self._inflight_l2_fills: dict[_AccessIdentity, dict[Event, tuple[SectorCoverage, SectorCoverage]]] = {}
        self._memory_pending: set[str] = set()
        self._memory_ledgers: dict[int, _MemoryTracker] = {}
        self.allocated = dict.fromkeys(self.pools, 0.0)
        self.peak_allocated = dict(self.allocated)
        self._unit_allocated: dict[tuple[str, int], float] = {}
        self._unit_alloc_dirty: bool = False
        self._pool_unit_masks: dict[str, int] = dict.fromkeys(self.pools, 0)
        self._pair_rate_cache: dict[tuple[int, int], _PairCacheEntry] = {}
        self.peak_unit_allocated: dict[tuple[str, int], float] = {}
        self.allocations: dict[str, Allocation] = {}
        self.now = 0.0
        self.serviced = dict.fromkeys(self.resources, 0.0)
        self.delivered: dict[str, float] = {}
        self.busy_ms = dict.fromkeys(self.resources, 0.0)
        self._tasks: dict[int, _Task] = {}
        self._promises: dict[int, Event] = {}
        self._start_waiters: dict[int, list[Event]] = {}
        # Ready and completable heaps are sequence-ordered. Running tasks stay
        # out of the completable heap until work and latency are both done, so
        # a zero-work chain does not re-sort every overlapping active task.
        # Admission-ready entries are (priority, sequence): lower priority
        # values are admitted first, then submission order. The Engine never
        # preempts a started task.
        self._ready_heap: list[tuple[int, int]] = []
        self._ready_seen: set[int] = set()
        self._completable: list[int] = []
        self._completable_seen: set[int] = set()
        self._active: set[int] = set()
        #: Active tasks that still owe a declared latency interval.  A task
        #: with ``latency == 0`` is pushed to the completable heap the moment
        #: its remaining work empties, so no step needs to scan every active
        #: task to discover a finished one.
        self._latency_active: set[int] = set()
        #: Active-task counters for the pure arbiter fast paths: an Engine with
        #: no coupled task skips the coupled solver, and one with no placement
        #: skips per-resource pinned partitions.
        self._coupled_active = 0
        self._placed_active = 0
        self._delivery_live = 0
        #: Structural cache of validated immutable Stage declarations.  Only
        #: static work/caps/placement validation is shared; every occurrence
        #: still binds and validates its own scoped allocations.
        self._stage_prepared: dict[tuple[Hashable, ...], _PreparedTask] = {}
        self._coupled_service_prepared: dict[tuple[Hashable, ...], _CoupledService] = {}
        self._stage_prepared_id: dict[int, tuple[Hashable, ...]] = {}
        self._releases: list[tuple[float, int]] = []
        self._max_release: float = 0.0
        self._sequence = 0
        self._next_launch = 0
        # Periodic acceleration registries are populated by the template
        # producer (scheduling.start_pipeline_template). The detector is a pure
        # read-only helper; this Engine remains the only clock/state owner.
        self._periodic_runs: dict[_RunId, _PeriodicRun] = {}
        self._periodic_tasks: dict[int, _PeriodicTask] = {}
        self._periodic_detector: Slot[CycleDetector] = EMPTY_SLOT
        self._periodic_last: Slot[_PeriodicObservation] = EMPTY_SLOT
        self._periodic_stall_epoch: _PeriodicEpoch = ()
        self._periodic_stall_obs = 0
        self._periodic_last_next_sum = -1
        self._periodic_no_issue_streak = 0
        #: Monotone mutation counter for the allocation/grant frontier.  Every
        #: acquire/release of a live buffer or memory grant bumps it, so the
        #: periodic observer can reuse its previous structural view instead of
        #: re-walking persistent weights and KV grants on every micro-step.
        self._alloc_state_version = 0
        self._periodic_alloc_cache: _AllocationFrontierCache = (-1, (), (), ())
        #: Non-periodic tasks that really completed.  A plain counter is
        #: sufficient evidence of external interference inside one interval
        #: and never scans the whole blocked frontier.
        self._external_completions = 0
        self.completed_count = 0
        self.peak_tasks = 0
        self._trace_view = _LazyTraceDeque(maxlen=trace_limit)
        self._trace_dq = self._trace_view._dq
        self._trace_maxlen = int(trace_limit)
        self._trace_appends = 0
        self._trace_gen = 0
        self.trace_dropped = 0
        self._evicted_service_spans: dict[str, list[tuple[float, float]]] = {}
        # One authoritative typed state ledger. FragmentConductor and
        # Execution hold views of this object, never a second version map.
        self.state_ledger: Slot[StateLedger] = EMPTY_SLOT
        # Bounded allocation event evidence; default aggregation keeps counts
        # only. Completed objects themselves are still reclaimed immediately.
        self._alloc_trace_view = _LazyAllocTraceDeque(maxlen=ALLOCATION_TRACE_CAPACITY)
        self._alloc_trace_dq = self._alloc_trace_view._dq
        self._alloc_trace_maxlen = ALLOCATION_TRACE_CAPACITY
        self.allocation_event_count = 0
        self.advance_calls = 0
        self.advance_steps = 0
        self._settle_rounds = 0
        self._compact_step = False

    @property
    def resources(self) -> _ResourceTable:
        return self._resources

    @resources.setter
    def resources(self, resources: Mapping[str, Resource]) -> None:
        if resources is self._resources:
            # An augmented assignment mutates and then reassigns the same table.
            self._resources.version += 1
        else:
            self._resources = _ResourceTable(resources, self._resource_version + 1)

    @property
    def _resource_version(self) -> int:
        return self._resources.version

    def _sync_unit_allocated(self) -> dict[tuple[str, int], float]:
        if self._unit_alloc_dirty:
            ua = self._unit_allocated
            ua.clear()
            for rem_a in self.allocations.values():
                rpool = rem_a.pool
                rsize = rem_a.size
                for u in rem_a.units:
                    pair = (rpool, u)
                    ua[pair] = ua.get(pair, 0.0) + rsize
            self._unit_alloc_dirty = False
        return self._unit_allocated

    @property
    def unit_allocated(self) -> dict[tuple[str, int], float]:
        return self._sync_unit_allocated()

    @unit_allocated.setter
    def unit_allocated(self, value: dict[tuple[str, int], float]) -> None:
        self._unit_allocated = value
        self._unit_alloc_dirty = False
        pm = dict.fromkeys(self.pools, 0)
        for (p, u), amt in value.items():
            if amt:
                pm[p] = pm.get(p, 0) | (1 << u)
        self._pool_unit_masks = pm

    @property
    def trace(self) -> _LazyTraceDeque:
        return self._trace_view

    @trace.setter
    def trace(self, value: Iterable[_TaskTraceEntry]) -> None:
        if isinstance(value, _LazyTraceDeque):
            self._trace_view = value
        elif isinstance(value, deque):
            self._trace_view = (
                _LazyTraceDeque(value, maxlen=value.maxlen) if value.maxlen is not None else _LazyTraceDeque(value)
            )
        elif isinstance(value, _BoundedTrace):
            self._trace_view = _LazyTraceDeque(value, maxlen=value.maxlen)
        else:
            self._trace_view = _LazyTraceDeque(value)
        self._trace_dq = self._trace_view._dq
        ml = self._trace_view.maxlen
        self._trace_maxlen = -1 if ml is None else int(ml)
        self._trace_appends = 0
        self._trace_gen += 1

    @property
    def allocation_trace(self) -> _LazyAllocTraceDeque:
        return self._alloc_trace_view

    @allocation_trace.setter
    def allocation_trace(self, value: Iterable[_AllocationTraceEntry]) -> None:
        if isinstance(value, _LazyAllocTraceDeque):
            self._alloc_trace_view = value
        elif isinstance(value, deque):
            self._alloc_trace_view = (
                _LazyAllocTraceDeque(value, maxlen=value.maxlen)
                if value.maxlen is not None else _LazyAllocTraceDeque(value)
            )
        elif isinstance(value, _BoundedTrace):
            self._alloc_trace_view = _LazyAllocTraceDeque(value, maxlen=value.maxlen)
        else:
            self._alloc_trace_view = _LazyAllocTraceDeque(value)
        self._alloc_trace_dq = self._alloc_trace_view._dq
        ml = self._alloc_trace_view.maxlen
        self._alloc_trace_maxlen = -1 if ml is None else int(ml)

    # -- Public causal-root identity -------------------------------------
    @property
    def now_ms(self) -> float:
        return self.now

    @property
    def next_sequence(self) -> int:
        return self._sequence

    @property
    def next_launch(self) -> int:
        return self._next_launch

    def ensure_state_ledger(
        self, initial: Mapping[str, int] | StateLedger = MappingProxyType({}), *,
        version_limit: int = 64,
    ) -> StateLedger:
        """Return the one typed state ledger owned by this runtime root.

        Consumers (``Execution.fragment_state`` and every
        ``FragmentConductor``) receive this exact object, so a catalog commit
        and a fragment commit cannot disagree. ``initial`` only seeds targets
        that are not already known; a conflicting version is an error rather
        than a silent overwrite. A ledger already owned by another runtime is
        rejected instead of being shared as a second truth.
        """
        from .state_ledger import StateLedger

        candidate = self.state_ledger.value if self.state_ledger.present else None
        if candidate is None:
            candidate = (initial if isinstance(initial, StateLedger)
                         else StateLedger(initial or {}, version_limit=version_limit))
        else:
            if isinstance(initial, StateLedger):
                if initial is not candidate:
                    raise ValueError("state_ledger_conflict:explicit")
            else:
                candidate.initialize(initial)
        owner = candidate.runtime_uid
        if not owner.present:
            candidate.runtime_uid = Slot.of(self.uid)
        elif owner.value != self.uid:
            # Reject before installing: a failed adoption must not leave a
            # foreign ledger attached to this runtime.
            raise ValueError(f"state_ledger_runtime_conflict:{owner.value}")
        self.state_ledger = Slot.of(candidate)
        return candidate

    def claim_capacity_domain(self, domain: CapacityDomainState) -> None:
        owner = domain.owner_runtime_uid
        if owner and owner != self.uid:
            raise ValueError("memory_runtime_conflict")
        existing = self.capacity_domains.get(domain.domain_id)
        if existing is not None and existing is not domain:
            raise ValueError(f"capacity_domain_conflict:{domain.domain_id}")
        domain.owner_runtime_uid = self.uid
        self.capacity_domains[domain.domain_id] = domain

    def snapshot(self) -> Mapping[str, str | float | int | Mapping[str, float]]:
        return MappingProxyType({
            "uid": self.uid,
            "now_ms": self.now,
            "next_sequence": self._sequence,
            "live_tasks": len(self._tasks),
            "completed_tasks": self.completed_count,
            "serviced": MappingProxyType(dict(self.serviced)),
            "busy_ms": MappingProxyType(dict(self.busy_ms)),
            "capacities": MappingProxyType(dict(self.pools)),
            "allocated": MappingProxyType(dict(self.allocated)),
            "peak_allocated": MappingProxyType(dict(self.peak_allocated)),
            "state_versions": len(self.state_versions),
            "program_cursors": len(self.program_cursors),
        })
