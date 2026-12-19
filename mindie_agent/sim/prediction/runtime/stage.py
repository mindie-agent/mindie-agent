# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Finite stage declarations shared by the Engine and its program producers."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import InitVar, dataclass, field
from types import MappingProxyType
from typing import Never, Protocol, TypedDict, Unpack

from mindie_agent.sim.ir.leaf_program import LeafStageSpec, StageRole
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.operators import ProgramFragment

from .engine_types import (
    Allocation,
    Event,
    TaskSubmissionFields,
    _PreparationOptions,
    _PreparedOptions,
    _PreparedTask,
    _SubmissionOptions,
)

_StageValue = bool | int | float | str
_CohortMembers = Mapping[str, tuple[tuple[int, ...], ...]]
_ScopeAllocations = Callable[[tuple[Allocation, ...]], tuple[Allocation, ...]]
_StageDependencies: tuple[str, ...] = ()
_EMPTY_MAP: Mapping[str, Never] = MappingProxyType({})


@dataclass(frozen=True, slots=True, eq=False)
class StageAnnotations(Mapping[str, _StageValue]):
    """Scalar annotations preserved in the task trace."""

    values_by_key: Mapping[str, _StageValue]

    @classmethod
    def snapshot(
        cls, name: str, entries: Mapping[str, _StageValue],
    ) -> StageAnnotations:
        if not entries:
            return _EMPTY_ANNOTATIONS
        values = dict(entries)
        for key, value in values.items():
            if type(key) is not str or key == "occurrence" or type(value) not in _STAGE_METADATA_BUILTINS:
                raise ModelingError(f"stage_metadata_invalid:{name}:{key!r}")
        return cls(MappingProxyType(values))

    def __getitem__(self, key: str) -> _StageValue:
        return self.values_by_key[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.values_by_key)

    def __len__(self) -> int:
        return len(self.values_by_key)


_EMPTY_ANNOTATIONS = StageAnnotations(MappingProxyType({}))
_STAGE_METADATA_BUILTINS = frozenset({bool, int, float, str})


def scope_allocations(name: str, items: Sequence[Allocation]) -> tuple[Allocation, ...]:
    """Rename immutable buffer identities without reflecting dataclass fields."""
    if not items:
        return ()
    n = len(items)
    pfx = name + ":"
    if n == 1:
        a0 = items[0]
        return (Allocation(pfx + a0.name, a0.pool, a0.size, a0.units),)
    if n == 2:
        a0, a1 = items
        return (
            Allocation(pfx + a0.name, a0.pool, a0.size, a0.units),
            Allocation(pfx + a1.name, a1.pool, a1.size, a1.units),
        )
    return tuple(Allocation(pfx + a.name, a.pool, a.size, a.units) for a in items)


@dataclass(frozen=True, slots=True)
class _StageDelivery:
    name: str
    amount: float


@dataclass(frozen=True, slots=True)
class _PreviousLag:
    predecessor: str
    distance: int


@dataclass(frozen=True, slots=True, weakref_slot=True)
class _StageFields:
    """One finite stage on the existing Engine's resources.

    ``work`` is issued service demand. ``acquire``/``free`` are grants and
    releases held until completion including ``latency``. ``coupled=True``
    requests fixed-proportion progress across all resources. ``priority`` is
    non-preemptive admission order. ``cohort_widened`` names resources whose
    ``placement`` is a disjoint union across ``cohort_size`` symmetric members
    (distinguishing widened disjoint slices from shared multi-unit placements);
    ``cohort_members`` optionally retains each member's original unit tuple so
    the Engine can split the cohort if mid-flight interference breaks symmetry.
    """

    name: str
    work: Mapping[str, float] = field(default_factory=dict)
    after: tuple[str, ...] = _StageDependencies
    latency: float = 0.0
    caps: Mapping[str, float] = field(default_factory=dict)
    acquire: tuple[Allocation, ...] = ()
    free: tuple[Allocation, ...] = ()
    program: Slot[Program] = EMPTY_SLOT
    placement: Mapping[str, tuple[int, ...]] = field(default_factory=dict)
    previous: tuple[str, ...] = _StageDependencies
    coupled: bool = False
    work_units: Mapping[str, str] = field(default_factory=dict)
    priority: int = 0
    fragment: Slot[ProgramFragment] = EMPTY_SLOT
    cohort_size: int = 1
    keep_empty: bool = False
    cohort_widened: tuple[str, ...] = _StageDependencies
    cohort_members: _CohortMembers = field(default_factory=dict)
    metadata: StageAnnotations = field(default_factory=lambda: _EMPTY_ANNOTATIONS)
    delivery_terms: tuple[_StageDelivery, ...] = ()
    latency_from_first_service: bool = False
    lagged_dependencies: tuple[_PreviousLag, ...] = ()
    execution_origin: LeafStageSpec | StageRole = field(default=StageRole.WORK, repr=False)
    deliveries: InitVar[tuple[tuple[str, float], ...] | None] = field(default=None, kw_only=True)
    previous_lags: InitVar[tuple[tuple[str, int], ...] | None] = field(default=None, kw_only=True)


class Stage(_StageFields):
    """Immutable finite stage with normalized service, placement and buffers."""

    __slots__ = ()

    def __init__(
        self, name: str, work: Mapping[str, float] = MappingProxyType({}),
        after: Sequence[str] = _StageDependencies, latency: float = 0.0,
        caps: Mapping[str, float] = MappingProxyType({}),
        acquire: Sequence[Allocation] = (), free: Sequence[Allocation] = (),
        program: Slot[Program] = EMPTY_SLOT,
        placement: Mapping[str, Sequence[int]] = MappingProxyType({}),
        previous: Sequence[str] = _StageDependencies, coupled: bool = False,
        work_units: Mapping[str, str] = MappingProxyType({}), priority: int = 0,
        fragment: Slot[ProgramFragment] = EMPTY_SLOT, cohort_size: int = 1,
        keep_empty: bool = False, cohort_widened: Sequence[str] = _StageDependencies,
        cohort_members: Mapping[str, Sequence[Sequence[int]]] = MappingProxyType({}),
        metadata: Mapping[str, _StageValue] = _EMPTY_ANNOTATIONS,
        deliveries: tuple[tuple[str, float], ...] | None = None,
        latency_from_first_service: bool = False,
        previous_lags: tuple[tuple[str, int], ...] | None = None,
        *, delivery_terms: tuple[_StageDelivery, ...] = (),
        lagged_dependencies: tuple[_PreviousLag, ...] = (),
        execution_origin: LeafStageSpec | StageRole = StageRole.WORK,
    ) -> None:
        if isinstance(priority, bool) or not isinstance(priority, int) or priority < 0:
            raise ModelingError(f"stage_priority_invalid:{name}")
        if isinstance(cohort_size, bool) or not isinstance(cohort_size, int) or cohort_size < 1:
            raise ModelingError(f"stage_cohort_size_invalid:{name}")
        if not isinstance(keep_empty, bool):
            raise ModelingError(f"stage_keep_empty_invalid:{name}")
        if fragment.present and not isinstance(fragment.value, ProgramFragment):
            raise ModelingError(f"stage_fragment_invalid:{name}")
        units = MappingProxyType(dict(work_units)) if work_units else _EMPTY_MAP
        if units and any(not isinstance(key, str) or not isinstance(unit, str) or not unit
                         for key, unit in units.items()):
            raise ModelingError(f"stage_work_unit_invalid:{name}")
        widened = tuple(cohort_widened)
        if widened and any(type(key) is not str for key in widened):
            raise ModelingError(f"stage_cohort_widened_invalid:{name}")
        members = MappingProxyType({
            key: tuple(tuple(row) for row in rows) for key, rows in cohort_members.items()
        }) if cohort_members else _EMPTY_MAP
        if members and any(type(key) is not str or not rows for key, rows in members.items()):
            raise ModelingError(f"stage_cohort_members_invalid:{name}")
        if deliveries is not None:
            delivery_terms = tuple(_StageDelivery(label, amount) for label, amount in deliveries)
        normalized_lags = list(lagged_dependencies) if previous_lags is None else []
        for entry in previous_lags or ():
            if not isinstance(entry, tuple) or len(entry) != 2:
                raise ModelingError(f"stage_previous_lags_invalid:{name}")
            dep, delta = entry
            if type(dep) is not str or not dep or type(delta) is not int or delta < 1:
                raise ModelingError(f"stage_previous_lags_invalid:{name}")
            normalized_lags.append(_PreviousLag(dep, delta))
        _StageFields.__init__(
            self, name, MappingProxyType(dict(work)) if work else _EMPTY_MAP, tuple(after), latency,
            MappingProxyType(dict(caps)) if caps else _EMPTY_MAP, tuple(acquire), tuple(free),
            program,
            MappingProxyType({key: tuple(rows) for key, rows in placement.items()}) if placement else _EMPTY_MAP,
            tuple(previous), coupled, units, priority,
            fragment, cohort_size, keep_empty, widened, members,
            StageAnnotations.snapshot(name, metadata),
            delivery_terms, latency_from_first_service, tuple(normalized_lags), execution_origin,
        )

    def _with_buffers(self, acquire: tuple[Allocation, ...], free: tuple[Allocation, ...]) -> Stage:
        """Clone an already-validated Stage replacing only tuple acquire/free."""
        clone = Stage.__new__(Stage)
        _StageFields.__init__(
            clone, self.name, self.work, self.after, self.latency, self.caps,
            acquire, free, self.program, self.placement, self.previous, self.coupled,
            self.work_units, self.priority, self.fragment, self.cohort_size,
            self.keep_empty, self.cohort_widened, self.cohort_members, self.metadata,
            self.delivery_terms, self.latency_from_first_service, self.lagged_dependencies, self.execution_origin,
        )
        return clone

    @property
    def deliveries(self) -> tuple[tuple[str, float], ...]:
        return tuple((row.name, row.amount) for row in self.delivery_terms)

    @property
    def previous_lags(self) -> tuple[tuple[str, int], ...]:
        return tuple((row.predecessor, row.distance) for row in self.lagged_dependencies)

    @property
    def prototype(self) -> Stage:
        return self

    def prepare(self, engine: ProgramRuntime, name: str, scoped: _ScopeAllocations) -> _PreparedTask:
        """Freeze static stage validation on the public Engine surface."""
        return engine.prepare_stage(
            name, self.work, latency=self.latency, caps=self.caps,
            acquire=scoped(self.acquire), free=() if self.program.present else scoped(self.free),
            placement=self.placement, coupled=self.coupled, priority=self.priority,
            cohort_size=self.cohort_size, cohort_widened=self.cohort_widened,
            cohort_members=self.cohort_members,
            latency_from_first_service=self.latency_from_first_service,
        )

    def submit(
        self, engine: ProgramRuntime, name: str, predecessors: Sequence[Event],
        scoped: _ScopeAllocations, owner: str, **options: Unpack[_StageSubmitOptions],
    ) -> Event:
        acquire = scoped(self.acquire) if self.acquire else ()
        free = scoped(self.free) if self.free and not self.program.present else ()
        if (
            self.program.present and not self.work and self.latency <= 0.0
            and not self.acquire and not self.free and not self.caps
            and not self.coupled and self.priority == 0
            and not self.keep_empty and not self.metadata and not self.deliveries
            and not self.fragment.present and len(predecessors) == 1
        ):
            return self.program.value.start(
                engine, name + ":program", predecessors[0], owner=owner
            )
        annotations = TaskSubmissionFields.from_mapping(self.metadata)
        prepared = options.get("prepared")
        if prepared is None and not self.program.present:
            prepared = engine.prepared_stage(self, acquire, free)
        if prepared is not None:
            event = engine._submit_prepared(
                prepared, name, after=predecessors, owner=owner,
                metadata=annotations, deliveries=self.deliveries, execution_origin=self.execution_origin,
            )
        else:
            event = engine.submit(
                name, self.work, after=predecessors, latency=self.latency, caps=self.caps,
                acquire=acquire, free=free, placement=self.placement, coupled=self.coupled,
                priority=self.priority, owner=owner, metadata=annotations, execution_origin=self.execution_origin,
                deliveries=self.deliveries, cohort_size=self.cohort_size,
                cohort_widened=self.cohort_widened, cohort_members=self.cohort_members,
                latency_from_first_service=self.latency_from_first_service,
            )
        if self.program.present:
            event = self.program.value.start(engine, name + ":program", event, owner=owner)
            if self.free:
                event = engine.submit(
                    name + ":free", after=(event,), free=scoped(self.free), owner=owner
                )
        return event


class _StageSubmitOptions(TypedDict, total=False):
    prepared: _PreparedTask


def stage_from_fragment(
    fragment: ProgramFragment,
    *,
    name: str = "",
    after: tuple[str, ...] = _StageDependencies,
    latency: float = 0.0,
) -> Stage:
    """Project a fragment's finite work onto one existing Stage."""
    if not isinstance(fragment, ProgramFragment):
        raise ModelingError("stage_from_fragment_requires_program_fragment")
    blockers = fragment.stage_projection_blockers
    if blockers:
        raise ModelingError(
            "stage_from_fragment_unsupported:" + ",".join(blockers)
        )
    acquire = tuple(
        Allocation(effect.name, effect.pool, effect.size, effect.units)
        for effect in fragment.allocations
        if effect.action == "acquire" and effect.lifetime in {"stage", "slot"}
    )
    free = tuple(
        Allocation(effect.name, effect.pool, effect.size, effect.units)
        for effect in fragment.allocations
        if effect.action == "release" and effect.lifetime in {"stage", "slot"}
    )
    units = {item.resource: item.unit for item in fragment.work.issued()}
    return Stage(
        name or fragment.name, fragment.service_work, after=after,
        latency=latency, acquire=acquire, free=free, work_units=units,
        priority=fragment.priority, coupled=fragment.coupled, fragment=Slot.of(fragment),
    )


_NO_WORK: Mapping[str, float] = MappingProxyType({})
_NO_PLACEMENT: Mapping[str, Sequence[int]] = MappingProxyType({})


class ProgramRuntime(Protocol):
    """Stage validation and submission used by finite program declarations."""

    def prepare_stage(
        self, name: str, work: Mapping[str, float] = _NO_WORK, **options: Unpack[_PreparationOptions],
    ) -> _PreparedTask: ...

    def prepared_stage(
        self, stage: Stage, acquire: tuple[Allocation, ...] = (), free: tuple[Allocation, ...] = (),
    ) -> _PreparedTask: ...

    def _submit_prepared(
        self, prepared: _PreparedTask, name: str, **options: Unpack[_PreparedOptions],
    ) -> Event: ...

    def submit(
        self, name: str, work: Mapping[str, float] = _NO_WORK, *,
        latency: float = 0.0, caps: Mapping[str, float] = _NO_WORK,
        acquire: Sequence[Allocation] = (), free: Sequence[Allocation] = (),
        placement: Mapping[str, Sequence[int]] = _NO_PLACEMENT,
        coupled: bool = False, priority: int = 0, cohort_size: int = 1,
        cohort_widened: Sequence[str] = (),
        cohort_members: Mapping[str, Sequence[Sequence[int]]] | Sequence[tuple[str, Sequence[Sequence[int]]]] = (),
        latency_from_first_service: bool = False,
        **options: Unpack[_SubmissionOptions],
    ) -> Event: ...


class Program(Protocol):
    def start(self, engine: ProgramRuntime, name: str, ready: Event, *, owner: str = "") -> Event: ...
