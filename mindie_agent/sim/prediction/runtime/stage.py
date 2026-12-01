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

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Protocol

from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.operators import ProgramFragment

from .engine_types import Allocation, Event

_EMPTY_MAPPING = MappingProxyType({})
_STAGE_METADATA_BUILTINS = frozenset({bool, int, float, str})


def scope_allocations(name: str, items) -> tuple[Allocation, ...]:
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


@dataclass(frozen=True)
class Stage:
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
    after: tuple[str, ...] = ()
    latency: float = 0.0
    caps: Mapping[str, float] = field(default_factory=dict)
    acquire: tuple[Allocation, ...] = ()
    free: tuple[Allocation, ...] = ()
    program: Program | None = None
    placement: Mapping[str, tuple[int, ...]] = field(default_factory=dict)
    previous: tuple[str, ...] = ()
    coupled: bool = False
    work_units: Mapping[str, str] = field(default_factory=dict)
    priority: int = 0
    fragment: ProgramFragment | None = None
    cohort_size: int = 1
    keep_empty: bool = False
    cohort_widened: tuple[str, ...] = ()
    cohort_members: Mapping[str, tuple[tuple[int, ...], ...]] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    deliveries: tuple[tuple[str, float], ...] = ()
    latency_from_first_service: bool = False
    previous_lags: tuple[tuple[str, int], ...] = ()

    def __post_init__(self):
        work = MappingProxyType(dict(self.work)) if self.work else _EMPTY_MAPPING
        caps = MappingProxyType(dict(self.caps)) if self.caps else _EMPTY_MAPPING
        if not self.placement:
            placement = _EMPTY_MAPPING
        else:
            placement = MappingProxyType({
                k: u if u.__class__ is tuple else tuple(u)
                for k, u in self.placement.items()
            })
        if not self.work_units:
            units = _EMPTY_MAPPING
        else:
            units = MappingProxyType(dict(self.work_units))
            for resource, unit in units.items():
                if not isinstance(resource, str) or not isinstance(unit, str) or not unit:
                    raise ModelingError(f"stage_work_unit_invalid:{self.name}")
        object.__setattr__(self, "work", work)
        object.__setattr__(self, "caps", caps)
        object.__setattr__(self, "placement", placement)
        object.__setattr__(self, "work_units", units)
        if not (
            self.priority.__class__ is int and self.priority >= 0
            and self.cohort_size.__class__ is int and self.cohort_size >= 1
            and self.keep_empty.__class__ is bool and self.fragment is None
        ):
            if not isinstance(self.priority, int) or isinstance(self.priority, bool) or self.priority < 0:
                raise ModelingError(f"stage_priority_invalid:{self.name}")
            if not isinstance(self.cohort_size, int) or isinstance(self.cohort_size, bool) or self.cohort_size < 1:
                raise ModelingError(f"stage_cohort_size_invalid:{self.name}")
            if not isinstance(self.keep_empty, bool):
                raise ModelingError(f"stage_keep_empty_invalid:{self.name}")
            if self.fragment is not None and not isinstance(self.fragment, ProgramFragment):
                raise ModelingError(f"stage_fragment_invalid:{self.name}")
        for attr in ("after", "acquire", "free", "previous"):
            val = getattr(self, attr)
            if val.__class__ is not tuple:
                object.__setattr__(self, attr, tuple(val))
        if self.cohort_widened:
            widened = self.cohort_widened if self.cohort_widened.__class__ is tuple else tuple(self.cohort_widened)
            if any(type(key) is not str for key in widened):
                raise ModelingError(f"stage_cohort_widened_invalid:{self.name}")
            object.__setattr__(self, "cohort_widened", widened)
        elif self.cohort_widened.__class__ is not tuple:
            object.__setattr__(self, "cohort_widened", ())
        if self.cohort_members:
            members = MappingProxyType({
                key: tuple(m if m.__class__ is tuple else tuple(m) for m in rows)
                for key, rows in self.cohort_members.items()
            })
            if any(type(key) is not str or not rows for key, rows in members.items()):
                raise ModelingError(f"stage_cohort_members_invalid:{self.name}")
            object.__setattr__(self, "cohort_members", members)
        else:
            object.__setattr__(self, "cohort_members", _EMPTY_MAPPING)
        if self.metadata:
            raw_meta = dict(self.metadata)
            for mk, mv in raw_meta.items():
                if type(mk) is not str or mk == "occurrence" or type(mv) not in _STAGE_METADATA_BUILTINS:
                    raise ModelingError(f"stage_metadata_invalid:{self.name}:{mk!r}")
            object.__setattr__(self, "metadata", MappingProxyType(raw_meta))
        else:
            object.__setattr__(self, "metadata", _EMPTY_MAPPING)
        if self.previous_lags:
            lags = tuple(self.previous_lags)
            normalized_lags = []
            for entry in lags:
                if not isinstance(entry, tuple) or len(entry) != 2:
                    raise ModelingError(f"stage_previous_lags_invalid:{self.name}")
                dep, delta = entry
                if type(dep) is not str or not dep or type(delta) is not int or delta < 1:
                    raise ModelingError(f"stage_previous_lags_invalid:{self.name}")
                normalized_lags.append((dep, delta))
            object.__setattr__(self, "previous_lags", tuple(normalized_lags))
        elif self.previous_lags.__class__ is not tuple:
            object.__setattr__(self, "previous_lags", ())

    def _with_buffers(self, acquire: tuple[Allocation, ...], free: tuple[Allocation, ...]) -> Stage:
        """Clone an already-validated Stage replacing only tuple acquire/free."""
        clone = object.__new__(Stage)
        for attr in (
            "name", "work", "after", "latency", "caps", "program", "placement",
            "previous", "coupled", "work_units", "priority", "fragment",
            "cohort_size", "keep_empty", "cohort_widened", "cohort_members",
            "metadata", "deliveries", "latency_from_first_service", "previous_lags",
        ):
            object.__setattr__(clone, attr, getattr(self, attr))
        object.__setattr__(clone, "acquire", acquire)
        object.__setattr__(clone, "free", free)
        object.__setattr__(clone, "_proto_stage", getattr(self, "_proto_stage", self))
        return clone

    def prepare(self, engine, name, scoped):
        """Freeze static stage validation on the public Engine surface."""
        prepare = getattr(engine, "prepare_stage", None)
        acquire = scoped(self.acquire)
        free = () if self.program else scoped(self.free)
        if callable(prepare):
            extra: dict[str, Any] = {}
            if self.cohort_widened:
                extra["cohort_widened"] = self.cohort_widened
            if self.cohort_members:
                extra["cohort_members"] = self.cohort_members
            if self.latency_from_first_service:
                extra["latency_from_first_service"] = True
            return prepare(
                name, self.work, latency=self.latency, caps=self.caps,
                acquire=acquire, free=free, placement=self.placement,
                coupled=self.coupled, priority=self.priority,
                cohort_size=self.cohort_size, **extra,
            )
        return _PreparedStageDeclaration(
            name, self.work, self.latency, self.caps, acquire, free,
            self.placement, self.coupled, self.priority, self.cohort_size,
            self.cohort_widened, self.cohort_members, self.metadata,
            self.deliveries, self.latency_from_first_service,
        )

    def submit(self, engine, name, predecessors, scoped, owner, prepared=None):
        acquire = scoped(self.acquire) if self.acquire else ()
        free = scoped(self.free) if self.free and self.program is None else ()
        if (
            self.program is not None and not self.work and self.latency <= 0.0
            and not self.acquire and not self.free and not self.caps
            and not self.coupled and self.priority == 0
            and not self.keep_empty and not self.metadata and not self.deliveries
            and self.fragment is None and len(predecessors) == 1
        ):
            return self.program.start(
                engine, name + ":program", predecessors[0], owner=owner
            )
        extra_kw: dict[str, Any] = {}
        if self.metadata:
            extra_kw["metadata"] = dict(self.metadata)
        if self.deliveries:
            extra_kw["deliveries"] = self.deliveries
        if prepared is not None and not isinstance(prepared, _PreparedStageDeclaration):
            sub_fn = getattr(engine, "_submit_prepared", None) or engine.submit_prepared
            event = sub_fn(prepared, name, after=predecessors, owner=owner, **extra_kw)
        else:
            prepare = getattr(engine, "prepared_stage", None)
            if prepare is not None and not self.program:
                prepared = prepare(self, acquire, free)
                sub_fn = getattr(engine, "_submit_prepared", None) or engine.submit_prepared
                event = sub_fn(prepared, name, after=predecessors, owner=owner, **extra_kw)
            else:
                kwargs: dict[str, Any] = dict(extra_kw)
                if self.cohort_size != 1:
                    kwargs["cohort_size"] = self.cohort_size
                if self.cohort_widened:
                    kwargs["cohort_widened"] = self.cohort_widened
                if self.cohort_members:
                    kwargs["cohort_members"] = self.cohort_members
                if self.latency_from_first_service:
                    kwargs["latency_from_first_service"] = True
                event = engine.submit(
                    name, self.work, after=predecessors, latency=self.latency,
                    caps=self.caps, acquire=acquire, free=free,
                    placement=self.placement, coupled=self.coupled,
                    priority=self.priority, owner=owner, **kwargs,
                )
        if self.program is not None:
            event = self.program.start(engine, name + ":program", event, owner=owner)
            if self.free:
                event = engine.submit(
                    name + ":free", after=(event,), free=scoped(self.free), owner=owner
                )
        return event


@dataclass(frozen=True, slots=True)
class _PreparedStageDeclaration:
    """Local static declaration used only when Engine lacks prepare_stage."""

    name: str
    work: Mapping[str, float]
    latency: float
    caps: Mapping[str, float]
    acquire: tuple[Allocation, ...]
    free: tuple[Allocation, ...]
    placement: Mapping[str, tuple[int, ...]]
    coupled: bool
    priority: int
    cohort_size: int = 1
    cohort_widened: tuple[str, ...] = ()
    cohort_members: Mapping[str, tuple[tuple[int, ...], ...]] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    deliveries: tuple[tuple[str, float], ...] = ()
    latency_from_first_service: bool = False


def stage_from_fragment(
    fragment: ProgramFragment,
    *,
    name: str = "",
    after: tuple[str, ...] = (),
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
        priority=fragment.priority, coupled=fragment.coupled, fragment=fragment,
    )


class Program(Protocol):
    def start(self, engine: Any, name: str, ready: Event, *, owner: str = "") -> Event: ...
