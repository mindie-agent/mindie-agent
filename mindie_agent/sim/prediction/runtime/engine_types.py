# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Core value types, task structures and binding helpers for the causal Engine.

[Role] Define immutable resource/allocation descriptors, Event handles, prepared
  task templates, live task records and memory-binding helpers shared across the
  runtime Engine mixins and the native C11 ABI bridge.
[Invariants] ``Resource`` validates finite positive rates and unit counts at
  construction; ``_PreparedTask`` is frozen and reusable across repeated tiles;
  empty sentinel maps are read-only.
[Timeouts & Locks] Pure in-memory data structures; no locks, sleeps or I/O.
[Side-Effect Policy] Mutates only a local bounded unit-mask memo.
"""
from __future__ import annotations

import math
from collections.abc import Hashable, Iterable, Iterator, Mapping, Sequence, Set
from collections.abc import Mapping as _AbcMapping
from dataclasses import dataclass, field
from enum import Enum
from functools import cached_property
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Literal,
    Never,
    Protocol,
    TypeAlias,
    TypedDict,
)

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.prediction.ownership import _unit_mask

from .contracts import Event as Event
from .contracts import EventCallback as EventCallback
from .contracts import OccurrenceKey, _json_to_wire, _JsonData, _snapshot_json

if TYPE_CHECKING:
    from mindie_agent.sim.ir.leaf_program import LeafStageSpec, StageRole
    from mindie_agent.sim.schema.step import OpOccurrence


HbmAccountingEntry = tuple[str, float, float, float, float, str, float, str, float, str]


class ExecutionError(ValueError):
    pass


#: Small repeated catalogs are fully validated before publication. Larger ones
#: validate their declared live window up front and each remaining panel at the
#: real activation boundary, so preflight stays independent of ``finite.total``.
_FULL_FINITE_PREFLIGHT = 4096

_EMPTY_FROZENSET: frozenset[Never] = frozenset()
#: Shared immutable-empty declarations for prepared tasks that declare neither
#: a supply cap nor a placement.  ``_Task`` only ever reads them.
_EMPTY_CAPS: Mapping[str, float] = MappingProxyType({})
_EMPTY_PLACEMENT: Mapping[str, tuple[int, ...]] = MappingProxyType({})
_NO_POOL_MASKS: Slot[tuple[tuple[str, int], ...]] = Slot.of(())


@dataclass(frozen=True)
class Resource:
    name: str
    rate: float
    unit: str = "work"
    policy: str = "fair"
    units: int = 1

    def __post_init__(self) -> None:
        if not math.isfinite(self.rate) or self.rate <= 0:
            raise ExecutionError(f"resource_rate_invalid:{self.name}")
        if self.policy not in {"fair", "fifo"}:
            raise ExecutionError(f"resource_policy_invalid:{self.policy}")
        if self.units < 1:
            raise ExecutionError(f"resource_units_invalid:{self.name}")


@dataclass(unsafe_hash=True, slots=True)
class Allocation:
    name: str
    pool: str
    size: float
    units: tuple[int, ...] = (0,)





_units_to_mask = _unit_mask


def _compute_pool_unit_masks(
    acquire: tuple[Allocation, ...],
) -> Slot[tuple[tuple[str, int], ...]]:
    if not acquire:
        return _NO_POOL_MASKS
    if len(acquire) == 1:
        a0 = acquire[0]
        if a0.size <= 0:
            return EMPTY_SLOT
        return Slot.of(((a0.pool, _units_to_mask(a0.units)),))
    masks: dict[str, int] = {}
    for a in acquire:
        if a.size <= 0:
            return EMPTY_SLOT
        m = _units_to_mask(a.units)
        p = a.pool
        masks[p] = masks.get(p, 0) | m
    return Slot.of(tuple(masks.items()))


_MemoryField = JsonValue | Event | tuple[tuple[int, int], ...] | tuple[str, ...]
_MemoryBindings = Mapping[str, Mapping[str, _MemoryField]]


_SubmissionValue: TypeAlias = "_MemoryField | OccurrenceKey | OpOccurrence"
_MemoryData: TypeAlias = "_JsonData | Event | tuple[tuple[int, int], ...] | tuple[str, ...]"
_SubmissionData: TypeAlias = "_MemoryData | OccurrenceKey | OpOccurrence"


def _snapshot_memory_value(value: _MemoryField) -> _MemoryData:
    match value:
        case Event() | tuple():
            return value
        case _:
            return _snapshot_json(value)


def _project_memory_value(value: _MemoryData) -> _MemoryField:
    match value:
        case Event() | tuple():
            return value
        case _:
            return _json_to_wire(value)


@dataclass(frozen=True, slots=True)
class _SubmissionField:
    name: str
    data: _SubmissionData

    @classmethod
    def snapshot(cls, name: str, value: _SubmissionValue) -> _SubmissionField:
        from mindie_agent.sim.schema.step import OpOccurrence

        if isinstance(value, (OccurrenceKey, OpOccurrence)):
            return cls(name, value)
        return cls(name, _snapshot_memory_value(value))

    def to_wire(self) -> _SubmissionValue:
        from mindie_agent.sim.schema.step import OpOccurrence

        if isinstance(self.data, (OccurrenceKey, OpOccurrence)):
            return self.data
        return _project_memory_value(self.data)


@dataclass(frozen=True, slots=True)
class _TaskSubmissionRecords:
    fields: tuple[_SubmissionField, ...]


class TaskSubmissionFields(_TaskSubmissionRecords, Mapping[str, _SubmissionValue]):
    """Declared task annotations and the scalar fields used for memory binding."""

    __slots__ = ()

    def __init__(self, values_by_key: Mapping[str, _SubmissionValue]) -> None:
        _TaskSubmissionRecords.__init__(
            self, tuple(_SubmissionField.snapshot(key, value) for key, value in values_by_key.items()),
        )

    @classmethod
    def from_mapping(cls, fields: Mapping[str, _SubmissionValue]) -> TaskSubmissionFields:
        """Bind caller annotations for snapshotting at Engine submission."""
        return cls(fields) if fields else _EMPTY_METADATA

    @property
    def values_by_key(self) -> Mapping[str, _SubmissionValue]:
        return {row.name: row.to_wire() for row in self.fields}

    def __getitem__(self, key: str) -> _SubmissionValue:
        for row in self.fields:
            if row.name == key:
                return row.to_wire()
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return (row.name for row in self.fields)

    def __len__(self) -> int:
        return len(self.fields)

    def snapshot(self) -> TaskSubmissionFields:
        return self

    def memory_coordinates(self, replica: int, stage: int) -> tuple[int, int]:
        replica_value = self.get("memory_replica", replica)
        stage_value = self.get("memory_stage", stage)
        if not isinstance(replica_value, (int, float, str)) or not isinstance(stage_value, (int, float, str)):
            raise ExecutionError("task_memory_scope_invalid")
        return int(replica_value), int(stage_value)


_EMPTY_METADATA = TaskSubmissionFields({})


class _MemoryLedger(Protocol):
    def grant_batch(
        self, replica: int, grants: Sequence[Mapping[str, _MemoryField]], *, stage: int,
    ) -> bool: ...

    def release_grants(self, replica: int, names: Sequence[str]) -> float: ...


class _MemoryGrant(TypedDict):
    replica: int
    ledger: _MemoryLedger
    binding: dict[str, _MemoryField]
    stage: int


@dataclass(slots=True)
class _Task:
    event: Event
    remaining: dict[str, float]
    demand: dict[str, float]
    waiting: int
    release: float
    latency: float
    caps: dict[str, float]
    acquire: tuple[Allocation, ...]
    free: tuple[Allocation, ...]
    owner: str
    metadata: TaskSubmissionFields
    placement: dict[str, tuple[int, ...]]
    allocation_demands: tuple[tuple[tuple[str, int], float], ...]
    priority: int = 0
    coupled: bool = False
    callback: Slot[EventCallback] = EMPTY_SLOT
    start_callback: Slot[EventCallback] = EMPTY_SLOT
    service: dict[str, float] = field(default_factory=dict)
    memory_granted: bool = False
    #: Per-task T08 binding captured at submit. A conductor may share one
    #: Engine between PD endpoints with different ledgers, so the ledger is
    #: attached to the task instead of overwriting ``Engine.memory``.
    memory_ledger: Slot[_MemoryLedger] = EMPTY_SLOT
    memory_replica: int = 0
    memory_stage: int = 0
    memory_pools: frozenset[str] = frozenset()
    memory_bindings: Slot[_MemoryBindings] = EMPTY_SLOT
    memory_grant_names: tuple[str, ...] = ()
    cohort_size: int = 1
    prepared: Slot[_PreparedTask] = EMPTY_SLOT
    start_observer: Slot[Event] = EMPTY_SLOT
    #: The completion hook is a pure, bounded frontier expansion: the kernel may
    #: mirror this row and stops at its completion instant (``F_CALLBACK``)
    #: before Python admits the pre-prepared successors.  Only rows whose hook
    #: is virtual-time independent set this.
    native_hook: bool = False
    cohort_widened: Sequence[str] = ()
    cohort_members: tuple[tuple[str, tuple[tuple[int, ...], ...]], ...] = ()
    deliveries: tuple[tuple[str, float], ...] = ()
    delivered_acc: Slot[dict[str, float]] = EMPTY_SLOT
    is_split_child: bool = False
    ready_at: Slot[float] = EMPTY_SLOT
    blocker_event: str = ""
    blocker_reason: str = ""
    fifo_order: Slot[tuple[int, int]] = EMPTY_SLOT
    latency_from_first_service: bool = False
    first_service: Slot[float] = EMPTY_SLOT
    pending_preds: Slot[list[Event]] = EMPTY_SLOT
    hbm_accounting: tuple[HbmAccountingEntry, ...] = ()
    hbm_credited: Slot[dict[str, float]] = EMPTY_SLOT
    split_children: tuple[Event, ...] = ()

    @property
    def occurrence(self) -> Slot[OccurrenceKey | OpOccurrence]:
        from mindie_agent.sim.schema.step import OpOccurrence

        match self.metadata:
            case {"occurrence": OccurrenceKey() | OpOccurrence() as occurrence}:
                return Slot.of(occurrence)
        return EMPTY_SLOT

    @property
    def op_occurrence(self) -> Slot[OpOccurrence]:
        from mindie_agent.sim.schema.step import OpOccurrence

        match self.metadata:
            case {"op_occ": OpOccurrence() as occurrence}:
                return Slot.of(occurrence)
        return EMPTY_SLOT

    @property
    def admission_generation(self) -> Slot[int]:
        match self.metadata:
            case {"generation": int() | str() as generation}:
                return Slot.of(int(generation))
            case {"generation": _}:
                raise ExecutionError("task_admission_generation_invalid")
        return EMPTY_SLOT


_CoupledUnitRow = tuple[float, float, float, float, tuple[int, ...]]
_CoupledRows = tuple[
    dict[str, _CoupledUnitRow], tuple[tuple[str, float], ...], dict[str, float],
]
_UncoupledRows = dict[str, tuple[float, float, float, float, float, tuple[int, ...]]]


@dataclass(frozen=True, slots=True)
class _PoolUnit:
    pool: str
    unit: int


@dataclass(frozen=True, slots=True)
class _PoolMask:
    pool: str
    unit_mask: int


_EMPTY_TYPED_POOL_MASKS: Slot[tuple[_PoolMask, ...]] = Slot.of(())


@dataclass(frozen=True, slots=True)
class _ResourceAmount:
    resource: str
    amount: float


@dataclass(frozen=True, slots=True)
class _CoupledUnitTerms:
    resource: str
    terms: _CoupledUnitRow


@dataclass(frozen=True, slots=True)
class _CoupledResourceTerms:
    units: tuple[_CoupledUnitTerms, ...]
    demand: tuple[_ResourceAmount, ...]
    exclusive_rates: tuple[_ResourceAmount, ...]


class _CoupledResources(_CoupledResourceTerms):
    @classmethod
    def from_rows(cls, rows: _CoupledRows) -> _CoupledResources:
        units, demand, exclusive = rows
        return cls(
            tuple(_CoupledUnitTerms(resource, terms) for resource, terms in units.items()),
            tuple(_ResourceAmount(resource, amount) for resource, amount in demand),
            tuple(_ResourceAmount(resource, rate) for resource, rate in exclusive.items()),
        )

    @cached_property
    def rows(self) -> _CoupledRows:
        return (
            {row.resource: row.terms for row in self.units},
            tuple((row.resource, row.amount) for row in self.demand),
            {row.resource: row.amount for row in self.exclusive_rates},
        )


_CohortMemberRows = tuple[tuple[str, tuple[tuple[int, ...], ...]], ...]


@dataclass(frozen=True, slots=True)
class _CohortPlacement:
    resource: str
    members: tuple[tuple[int, ...], ...]


@dataclass(frozen=True, slots=True)
class _CohortPlacements:
    placements: tuple[_CohortPlacement, ...] = ()


class _PreparedCohort(_CohortPlacements):
    @cached_property
    def rows(self) -> _CohortMemberRows:
        # The native eligibility check compares the runtime task's view by identity.
        return tuple((row.resource, row.members) for row in self.placements)


_EMPTY_COHORT = _PreparedCohort()


@dataclass(frozen=True, slots=True)
class _PreparedTaskFields:
    """Validated static service; each submission owns its remaining work."""

    demand: dict[str, float]
    latency: float
    caps: dict[str, float]
    acquire: tuple[Allocation, ...]
    free: tuple[Allocation, ...]
    placement: dict[str, tuple[int, ...]]
    coupled: bool
    allocation_demands: tuple[tuple[tuple[str, int], float], ...]
    priority: int = 0
    cohort_size: int = 1
    acquire_assigns: tuple[tuple[tuple[tuple[str, int], float], ...], ...] = ()
    free_units: tuple[tuple[_PoolUnit, ...], ...] = ()
    acquire_pools: frozenset[str] = _EMPTY_FROZENSET
    static_id: int = 0
    fits_empty_pools: bool = True
    coupled_demand: dict[str, float] = field(default_factory=dict)
    coupled_cap_limit: float = math.inf
    coupled_rates: tuple[_ResourceAmount, ...] = ()
    demand_keys: frozenset[tuple[str, int]] = _EMPTY_FROZENSET
    solo_rates: dict[str, float] = field(default_factory=dict)
    coupled_terms: Slot[_CoupledResources] = EMPTY_SLOT
    uncoupled_res_info: _UncoupledRows = field(default_factory=dict)
    pool_masks: Slot[tuple[_PoolMask, ...]] = _EMPTY_TYPED_POOL_MASKS
    cohort_widened: Sequence[str] = ()
    cohort_placements: _PreparedCohort = _EMPTY_COHORT
    latency_from_first_service: bool = False
    hbm_bus_epoch: int = 0
    hbm_accounting: tuple[HbmAccountingEntry, ...] = ()
    static_stable: bool = False
    explicit_units: int = 0
    effective_units: int = 0


def _coupled_rows(resources: _CoupledResources) -> _CoupledRows:
    return resources.rows


def _pool_masks_from_pairs(pairs: tuple[tuple[str, int], ...]) -> tuple[_PoolMask, ...]:
    return tuple(_PoolMask(pool, mask) for pool, mask in pairs)


def _pool_mask_pairs(masks: tuple[_PoolMask, ...]) -> tuple[tuple[str, int], ...]:
    return tuple((row.pool, row.unit_mask) for row in masks)


class _PreparedTask(_PreparedTaskFields):
    __slots__ = ()

    def __init__(
        self,
        demand: dict[str, float],
        latency: float,
        caps: dict[str, float],
        acquire: tuple[Allocation, ...],
        free: tuple[Allocation, ...],
        placement: dict[str, tuple[int, ...]],
        coupled: bool,
        allocation_demands: tuple[tuple[tuple[str, int], float], ...],
        priority: int = 0,
        cohort_size: int = 1,
        acquire_assigns: tuple[tuple[tuple[tuple[str, int], float], ...], ...] = (),
        free_pairs: tuple[tuple[tuple[str, int], ...], ...] | None = None,
        acquire_pools: frozenset[str] = _EMPTY_FROZENSET,
        static_id: int = 0,
        fits_empty_pools: bool = True,
        coupled_demand: dict[str, float] | None = None,
        coupled_cap_limit: float = math.inf,
        coupled_solo_rates: tuple[tuple[str, float], ...] | None = None,
        demand_keys: frozenset[tuple[str, int]] = _EMPTY_FROZENSET,
        solo_rates: dict[str, float] | None = None,
        coupled_res_info: Slot[_CoupledRows] = EMPTY_SLOT,
        uncoupled_res_info: _UncoupledRows | None = None,
        pool_unit_masks: Slot[tuple[tuple[str, int], ...]] = _NO_POOL_MASKS,
        cohort_widened: Sequence[str] = (),
        cohort_members: _CohortMemberRows | None = None,
        latency_from_first_service: bool = False,
        hbm_bus_epoch: int = 0,
        hbm_accounting: tuple[HbmAccountingEntry, ...] = (),
        static_stable: bool = False,
        explicit_units: int = 0,
        effective_units: int = 0,
        *,
        free_units: tuple[tuple[_PoolUnit, ...], ...] = (),
        coupled_rates: tuple[_ResourceAmount, ...] = (),
        coupled_terms: Slot[_CoupledResources] = EMPTY_SLOT,
        pool_masks: Slot[tuple[_PoolMask, ...]] = _EMPTY_TYPED_POOL_MASKS,
        cohort_placements: _PreparedCohort = _EMPTY_COHORT,
    ) -> None:
        if free_pairs is not None:
            free_units = tuple(tuple(_PoolUnit(pool, unit) for pool, unit in group) for group in free_pairs)
        if coupled_demand is None:
            coupled_demand = {}
        if coupled_solo_rates is not None:
            coupled_rates = tuple(_ResourceAmount(resource, rate) for resource, rate in coupled_solo_rates)
        if solo_rates is None:
            solo_rates = {}
        if coupled_res_info.present:
            coupled_terms = coupled_res_info.map(_CoupledResources.from_rows)
        if uncoupled_res_info is None:
            uncoupled_res_info = {}
        if pool_unit_masks is not _NO_POOL_MASKS:
            pool_masks = pool_unit_masks.map(_pool_masks_from_pairs)
        if cohort_members is not None:
            cohort_placements = (
                _PreparedCohort(tuple(_CohortPlacement(resource, members) for resource, members in cohort_members))
                if cohort_members else _EMPTY_COHORT
            )
        _PreparedTaskFields.__init__(
            self, demand, latency, caps, acquire, free, placement, coupled, allocation_demands, priority,
            cohort_size, acquire_assigns, free_units, acquire_pools, static_id, fits_empty_pools, coupled_demand,
            coupled_cap_limit, coupled_rates, demand_keys, solo_rates, coupled_terms, uncoupled_res_info,
            pool_masks, cohort_widened, cohort_placements, latency_from_first_service, hbm_bus_epoch,
            hbm_accounting, static_stable, explicit_units, effective_units,
        )

    @property
    def free_pairs(self) -> tuple[tuple[tuple[str, int], ...], ...]:
        return tuple(tuple((row.pool, row.unit) for row in group) for group in self.free_units)

    @property
    def coupled_solo_rates(self) -> tuple[tuple[str, float], ...]:
        return tuple((row.resource, row.amount) for row in self.coupled_rates)

    @property
    def coupled_res_info(self) -> Slot[_CoupledRows]:
        return self.coupled_terms.map(_coupled_rows)

    @property
    def pool_unit_masks(self) -> Slot[tuple[tuple[str, int], ...]]:
        return self.pool_masks.map(_pool_mask_pairs)

    @property
    def cohort_members(self) -> tuple[tuple[str, tuple[tuple[int, ...], ...]], ...]:
        return self.cohort_placements.rows


_EMPTY_TASK = _PreparedTask({}, 0.0, {}, (), (), {}, False, (), 0, static_stable=True)

def _memory_binding(submission: TaskSubmissionFields) -> dict[str, _MemoryField]:
    """Project one allocation's physical binding from typed submission fields.

    FragmentConductor historically wrote ``memory_owner`` etc. while Engine
    read the bare names. Both spellings now resolve to the same fields; bare
    names win only when both are present and differ is impossible because the
    producer writes one spelling per call.
    """
    from mindie_agent.sim.schema.step import OpOccurrence

    fields = (
        ("owner", submission.get("owner"), submission.get("memory_owner")),
        ("storage", submission.get("storage"), submission.get("memory_storage")),
        ("tier", submission.get("tier"), submission.get("memory_tier")),
        ("rank", submission.get("rank"), submission.get("memory_rank")),
        ("stage", submission.get("stage"), submission.get("memory_stage")),
        ("generation", submission.get("generation"), submission.get("memory_generation")),
        ("ranges", submission.get("ranges"), submission.get("memory_ranges")),
        ("event", submission.get("event"), submission.get("memory_event")),
        ("host_bytes", submission.get("host_bytes"), submission.get("memory_host_bytes")),
        ("physical_key", submission.get("physical_key"), submission.get("memory_physical_key")),
        ("unit", submission.get("unit"), submission.get("memory_unit")),
        ("last_use", submission.get("last_use"), submission.get("memory_last_use")),
    )
    result: dict[str, _MemoryField] = {}
    for name, bare, prefixed in fields:
        value = bare if bare is not None else prefixed
        if isinstance(value, (OccurrenceKey, OpOccurrence)):
            raise ExecutionError(f"task_memory_field_invalid:{name}")
        if value is not None:
            result[name] = value
    return result


def _structural_value(value: _MemoryField | tuple[int, int]) -> Hashable:
    """Hashable structural view for Memory/Persistent frontier state."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Event):
        return ("event", value.sequence, value.name)
    if isinstance(value, (tuple, list)):
        return tuple(_structural_value(item) for item in value)
    if isinstance(value, _AbcMapping):
        fields: Mapping[str, _MemoryField] = value
        return tuple(sorted((str(key), _structural_value(item))
                            for key, item in fields.items()))
    return str(value)


def _chain_callbacks(first: EventCallback, second: EventCallback) -> EventCallback:
    """Run two real completion observers in their original registration order."""
    def chained(event: Event) -> None:
        first(event)
        second(event)
    return chained


def _binding_for(name: str, bindings: _MemoryBindings) -> dict[str, _MemoryField]:
    """Resolve an allocation binding by exact name or scoped suffix.

    ``KernelProgram.start`` scopes allocation names as ``name:stage:buffer``
    without exposing that scoped identity to the caller. A unique suffix is
    therefore the producer's declared buffer identity, not a guessed layer or
    event name.
    """
    if not bindings:
        return {}
    exact = bindings.get(name)
    if exact is not None:
        return dict(exact)
    matches = []
    for key, value in bindings.items():
        stem = str(key)
        if (name.endswith(":" + stem) or name.endswith("#" + stem)
                or name.endswith("/" + stem)):
            matches.append((len(stem), dict(value)))
    if not matches:
        return {}
    def specificity(match: tuple[int, dict[str, _MemoryField]]) -> int:
        return match[0]

    matches.sort(key=specificity, reverse=True)
    if len(matches) > 1 and matches[0][0] == matches[1][0]:
        raise ExecutionError(f"memory_binding_ambiguous:{name}")
    return matches[0][1]


PreparedStage = _PreparedTask

class _PairPlanMiss(Enum):
    UNSUPPORTED = "unsupported"
    UNCACHEABLE = "uncacheable"


_CachedPairPlan = (
    tuple[Literal[1], tuple[tuple[str, float], ...], tuple[tuple[str, float, bool], ...]]
    | tuple[Literal[3], bool, tuple[tuple[str, float], ...], str, float, bool, float]
    | tuple[Literal[4], str, float, str, float]
)
_PairCacheEntry = tuple[_PreparedTask, _PreparedTask, _CachedPairPlan | _PairPlanMiss]


class _MemoryTracker(_MemoryLedger, Protocol):
    """Grant ledger and budget version observed by the runtime."""

    @property
    def budget_version(self) -> int: ...


class _PreparationOptions(TypedDict, total=False):
    latency: float
    caps: Mapping[str, float]
    acquire: Sequence[Allocation]
    free: Sequence[Allocation]
    placement: Mapping[str, Sequence[int]]
    coupled: bool
    priority: int
    cohort_size: int
    cohort_widened: Sequence[str]
    cohort_members: Mapping[str, Sequence[Sequence[int]]] | Sequence[tuple[str, Sequence[Sequence[int]]]]
    latency_from_first_service: bool


class _SubmissionOptions(TypedDict, total=False):
    execution_origin: LeafStageSpec | StageRole
    after: Iterable[Event] | Event
    release: float
    owner: str
    metadata: TaskSubmissionFields
    on_complete: EventCallback
    on_start: EventCallback
    memory: _MemoryTracker
    memory_pools: Iterable[str]
    memory_bindings: _MemoryBindings
    native_hook: bool
    deliveries: Sequence[tuple[str, float]]


class _PreparedOptions(_SubmissionOptions, total=False):
    acquire_override: tuple[Allocation, ...]
    free_override: tuple[Allocation, ...]
    inline_control: bool


@dataclass(frozen=True, slots=True)
class _MemoryBindingField:
    name: str
    value: _MemoryData


@dataclass(frozen=True, slots=True)
class _AllocationBinding:
    allocation: str
    fields: tuple[_MemoryBindingField, ...]


@dataclass(frozen=True, slots=True)
class _MemoryContextFields:
    memory: Slot[_MemoryTracker]
    pools: frozenset[str]
    replica: int
    stage: int
    allocations: tuple[_AllocationBinding, ...]


class _MemoryContext(_MemoryContextFields):
    __slots__ = ()

    def __init__(
        self, memory: Slot[_MemoryTracker], pools: frozenset[str], replica: int, stage: int,
        bindings: _MemoryBindings,
    ) -> None:
        allocations = tuple(
            _AllocationBinding(allocation, tuple(
                _MemoryBindingField(name, _snapshot_memory_value(value)) for name, value in fields.items()
            ))
            for allocation, fields in bindings.items()
        )
        _MemoryContextFields.__init__(self, memory, pools, replica, stage, allocations)

    @property
    def bindings(self) -> _MemoryBindings:
        return {
            row.allocation: {field.name: _project_memory_value(field.value) for field in row.fields}
            for row in self.allocations
        }


class _ProjectedTask:
    """Read-only projection of an uncoupled task onto one coupled resource component."""

    __slots__ = (
        "remaining", "caps", "placement", "priority", "event", "fifo_order",
        "service", "coupled", "cohort_size", "cohort_widened",
        "cohort_members", "latency_from_first_service", "prepared",
    )

    def __init__(self, task: _ArbiterTask, comp_res: Set[str]) -> None:
        self.remaining: dict[str, float] = {
            r: amt for r, amt in task.remaining.items()
            if amt > 0.0 and r in comp_res
        }
        caps = task.caps
        self.caps: dict[str, float] = {r: caps[r] for r in self.remaining if r in caps} if caps else {}
        pl = task.placement
        self.placement: dict[str, tuple[int, ...]] = {r: pl[r] for r in self.remaining if r in pl} if pl else {}
        self.priority: int = task.priority
        self.event: Event = task.event
        self.fifo_order: Slot[tuple[int, int]] = task.fifo_order
        self.service: dict[str, float] = task.service
        self.coupled = False
        self.cohort_size: int = task.cohort_size
        self.cohort_widened: Sequence[str] = task.cohort_widened
        self.cohort_members: tuple[tuple[str, tuple[tuple[int, ...], ...]], ...] = task.cohort_members
        self.latency_from_first_service: bool = task.latency_from_first_service
        self.prepared = EMPTY_SLOT


_ArbiterTask = _Task | _ProjectedTask
_Resources = Mapping[str, Resource]
_Tasks = Mapping[int, _ArbiterTask]
