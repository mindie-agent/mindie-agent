# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Two-phase native peer cohort launcher and rank-local Engine view.

[Role]
  Launch multi-rank native peer programs (e.g., MC2 / dispatch-combine cohorts)
  onto one shared ``Engine`` using prebound directed ``(src, dst, phase)``
  placeholder futures and shallow launch-local resource views.

[Invariants]
  * Cached ``NativeProgram`` objects are never mutated; each launch receives
    its own shallow resource view and ``Mc2LaunchView``.
  * Directed peer futures are resolved strictly by the sender's actual Engine
    send event; receivers never consume global phase barriers when directed
    edges exist.

[Timeouts & Locks]
  Bounded per-cohort future registries cleared upon final deferred start; no I/O.

[Side-Effect Policy]
  Submits tasks and resolves futures only on the caller-supplied Engine.
"""
from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from copy import copy
from dataclasses import InitVar, dataclass, field, replace
from fractions import Fraction
from functools import partial
from typing import (
    TYPE_CHECKING,
    NotRequired,
    Protocol,
    TypeAlias,
    TypedDict,
    TypeGuard,
    TypeVar,
    Unpack,
    runtime_checkable,
)

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.runtime.engine_types import (
    Allocation,
    Event,
    EventCallback,
    Resource,
    _PreparationOptions,
    _PreparedOptions,
    _PreparedTask,
    _SubmissionOptions,
)
from mindie_agent.sim.schema.common import ModelingError

if TYPE_CHECKING:
    from ..execution.context import _NativeTransport
    from ..program.stages import NativeProgram, _CompiledCache, _NativeHandles
    from ..runtime.engine import Engine
    from ..runtime.memory_physics import HbmBusSpec
    from ..runtime.stage import Program, Stage
    from ..runtime.state import _OccurrenceMetrics, _PeriodicRun, _RunId


_Value = TypeVar("_Value")
_Amount: TypeAlias = float | Fraction
_Work: TypeAlias = tuple[tuple[str, _Amount], ...]
_PhaseWork: TypeAlias = Mapping[str, Mapping[str, _Amount]]
_FrameInput: TypeAlias = Mapping[int, int] | Iterable[tuple[int, int]]
_ResourceNames: TypeAlias = Mapping[str, str] | Iterable[tuple[str, str]]
_PlaceholderKey: TypeAlias = tuple[int, int, str]
_Placeholders: TypeAlias = dict[_PlaceholderKey, Event]


class _LaunchInput(TypedDict, total=False):
    program: NativeProgram
    name: str
    ready: Event
    rank_index: int
    peer_count: int
    node_ranks: int | None
    peer_labels: Iterable[int] | None
    peer_classes: Iterable[tuple[int, str]] | None
    peer_weights: Iterable[Fraction] | None
    intra_latency_ms: _Amount | None
    inter_latency_ms: _Amount | None
    resource_names: _ResourceNames | None
    payload_frames: _FrameInput | None
    payload_packet_bytes: int | None
    payload_basis: str | None
    payload_local_frames: int | None
    operator_id: str
    transport: _NativeTransport | None


class _Launch(TypedDict):
    name: str
    rank: int
    view: Mc2LaunchView
    program: NativeProgram
    ready: Event
    operator_id: str
    resource_names: dict[str, str]
    payload_frames: dict[int, int]
    payload_packet_bytes: int
    payload_basis: str
    payload_local_frames: int
    transport: _NativeTransport | None
    engine_view: NotRequired[PrefixedResourceView]


class _PartialEdge(TypedDict):
    rank: int
    name: str
    phase: str
    basis: str
    reason: str
    peer: NotRequired[int]


class _EdgeBindings(TypedDict):
    placeholders: _Placeholders
    unresolved: list[tuple[str, int, int]]
    partial_edges: list[_PartialEdge]
    protocol_edges: int
    directed_edges: int
    directed_frames: int
    fullmesh_by_rank: dict[str, tuple[str, ...]]
    payload_packet_by_rank: dict[str, int]


_HandleValue: TypeAlias = "Event | str | int | float | Fraction | Iterable[int] | None | Mapping[str, _HandleValue]"
_Metrics: TypeAlias = dict[str, dict[str, _HandleValue]]


class _RankResult(TypedDict):
    parent: Event
    start: Event
    operators: dict[str, Event]
    phases: dict[str, Event]
    handles: _NativeHandles | Mapping[str, bool]
    work: _Work
    link_by_phase: dict[str, dict[str, float]]
    transport: _Metrics
    transport_work: dict[str, float]


class _CohortSummary(TypedDict):
    schema: str
    finishes: dict[str, Event]
    parents: dict[str, Event]
    join: Event
    starts: dict[str, Event]
    operators: dict[str, dict[str, Event]]
    handles: dict[str, _NativeHandles | Mapping[str, bool]]
    phases_by_rank: dict[str, dict[str, Event]]
    work_by_rank: dict[str, _Work]
    link_by_phase_by_rank: dict[str, dict[str, dict[str, float]]]
    transport_by_rank: dict[str, _Metrics]
    transport_work_by_rank: dict[str, dict[str, float]]
    transport_tx_bytes: float
    transport_rx_bytes: float
    transport_frames: int
    transport_edges: int


class NativeCohortResult(_CohortSummary):
    directed_edges: int
    directed_frames: int
    rank_indices: dict[str, int]
    payload_basis: dict[str, str]
    payload_packet_bytes: dict[str, int]
    payload_frames: dict[str, dict[int, int]]
    protocol_edges: int
    unresolved_edges: int
    partial: tuple[_PartialEdge, ...]


class _ImmediateCohortResult(NativeCohortResult):
    by_rank: dict[int, _RankResult]
    names_by_rank: dict[int, str]
    phases: tuple[str, ...]
    link_phases: tuple[str, ...]
    fullmesh_phases: dict[str, tuple[str, ...]]
    unresolved_peers: tuple[int, ...]


def peer_class_for(
    rank: int, index: int, peer: int, *, node_ranks: int, peer_count: int,
    classes: Iterable[tuple[int, str]] | Mapping[int, str] | None,
) -> str:
    """Classify one declared EP edge for an arbitrary launch rank."""
    declared = dict(classes or {})
    if peer in declared:
        return declared[peer]
    if rank >= 0 and node_ranks > 0:
        return "hccs" if peer // node_ranks == rank // node_ranks else "roce"
    local = (min(max(1, int(peer_count)), node_ranks) - 1
             if node_ranks > 0 else max(0, int(peer_count) - 1))
    return "hccs" if index < local else "roce"


@dataclass(frozen=True, slots=True)
class _LaunchResource:
    role: str
    physical_name: str


@dataclass(frozen=True, slots=True)
class _Mc2LaunchViewFields:
    rank: int
    peer_labels: tuple[int, ...]
    peer_classes: tuple[tuple[int, str], ...] = ()
    peer_weights: tuple[Fraction, ...] = ()
    node_ranks: int = 0
    intra_latency_ms: _Amount = Fraction(0)
    inter_latency_ms: _Amount = Fraction(0)
    resources: tuple[_LaunchResource, ...] = ()
    payload_frames: tuple[tuple[int, int], ...] = ()
    payload_packet_bytes: int = 0
    payload_basis: str = "unknown"
    payload_local_frames: int = 0
    resource_names: InitVar[tuple[tuple[str, str], ...] | None] = field(default=None, kw_only=True)



class Mc2LaunchView(_Mc2LaunchViewFields):
    """Immutable launch-local rank/topology/fabric view."""

    __slots__ = ()

    def __init__(
        self,
        rank: int,
        peer_labels: tuple[int, ...],
        peer_classes: tuple[tuple[int, str], ...] = (),
        peer_weights: tuple[Fraction, ...] = (),
        node_ranks: int = 0,
        intra_latency_ms: _Amount = Fraction(0),
        inter_latency_ms: _Amount = Fraction(0),
        resource_names: tuple[tuple[str, str], ...] | None = None,
        payload_frames: tuple[tuple[int, int], ...] = (),
        payload_packet_bytes: int = 0,
        payload_basis: str = 'unknown',
        payload_local_frames: int = 0,
        *,
        resources: tuple[_LaunchResource, ...] = (),
    ) -> None:
        if resource_names is not None:
            resources = tuple(_LaunchResource(role, physical_name) for role, physical_name in resource_names)
        _Mc2LaunchViewFields.__init__(
            self, rank, peer_labels, peer_classes, peer_weights, node_ranks, intra_latency_ms, inter_latency_ms,
            resources, payload_frames, payload_packet_bytes, payload_basis, payload_local_frames,
        )

    @property
    def resource_names(self) -> tuple[tuple[str, str], ...]:
        return tuple((row.role, row.physical_name) for row in self.resources)

    def class_for(self, index: int, peer: int) -> str:
        return peer_class_for(
            self.rank, index, peer, node_ranks=self.node_ranks,
            peer_count=len(self.peer_labels) + 1,
            classes=self.peer_classes)

    def latency_for(self, klass: str) -> _Amount:
        return self.inter_latency_ms if klass == "roce" else self.intra_latency_ms


def build_launch_view(
    source_view: Mc2LaunchView | None,
    rank: int,
    labels: tuple[int, ...],
    *,
    node_ranks: int | None = None,
    peer_classes: Iterable[tuple[int, str]] | None = None,
    peer_weights: Iterable[Fraction] | None = None,
    intra_latency_ms: _Amount | None = None,
    inter_latency_ms: _Amount | None = None,
    resource_names: _ResourceNames | None = None,
    payload_frames: tuple[tuple[int, int], ...] = (),
    payload_packet_bytes: int = 0,
    payload_basis: str = "unknown",
    payload_local_frames: int = 0,
    inherit_source_resources: bool = False,
) -> Mc2LaunchView:
    """Construct an immutable ``Mc2LaunchView`` without mutating cached programs."""
    classes = tuple(peer_classes or ())
    weights = tuple(peer_weights or ())
    if source_view is not None and source_view.rank == rank:
        if not classes:
            classes = tuple(source_view.peer_classes)
        if not weights:
            weights = tuple(source_view.peer_weights)
    node = int(node_ranks if node_ranks is not None else
               (source_view.node_ranks if source_view is not None else 0))
    intra = intra_latency_ms if intra_latency_ms is not None else (
        source_view.intra_latency_ms if source_view is not None else Fraction(0)
    )
    inter = inter_latency_ms if inter_latency_ms is not None else (
        source_view.inter_latency_ms if source_view is not None else Fraction(0)
    )
    raw_res = (
        resource_names
        or (source_view.resource_names if inherit_source_resources and source_view is not None else ())
    )
    return Mc2LaunchView(
        rank=rank, peer_labels=labels, peer_classes=classes,
        peer_weights=weights, node_ranks=node,
        intra_latency_ms=intra, inter_latency_ms=inter,
        resource_names=tuple(sorted(
            (str(name), str(value)) for name, value in dict(raw_res or ()).items())),
        payload_frames=payload_frames,
        payload_packet_bytes=payload_packet_bytes,
        payload_basis=payload_basis,
        payload_local_frames=payload_local_frames,
    )


class _SubmitOptions(_PreparationOptions, _SubmissionOptions):
    pass


class _RankEngine:
    """Name-mapping view over the one shared Engine."""

    def __init__(self, base: Engine, resource_names: Mapping[str, str]) -> None:
        self.base = base
        self.resource_names = {str(key): str(value) for key, value in resource_names.items()}
        self.resources: Mapping[str, Resource] = base.resources
        self._compiled_programs: _CompiledCache = {}

    @property
    def now(self) -> float:
        return self.base.now

    @property
    def pools(self) -> Mapping[str, float]:
        return self.base.pools

    @property
    def occurrence_metrics(self) -> Mapping[str, _OccurrenceMetrics]:
        return self.base.occurrence_metrics

    @property
    def _empty_task(self) -> _PreparedTask:
        return self.base._empty_task

    @property
    def _trace_maxlen(self) -> int:
        return self.base._trace_maxlen

    @property
    def _compact_step(self) -> bool:
        return self.base._compact_step

    @property
    def _periodic_runs(self) -> Mapping[_RunId, _PeriodicRun]:
        return self.base._periodic_runs

    def _work(self, work: Mapping[str, float] | None) -> dict[str, float]:
        return self._keys(work)

    def _keys(self, values: Mapping[str, _Value] | Iterable[tuple[str, _Value]] | None) -> dict[str, _Value]:
        return {self.resource_names.get(str(key), str(key)): value
                for key, value in dict(values or ()).items()}

    def submit(self, name: str, work: Mapping[str, float] | None = None, **options: Unpack[_SubmitOptions]) -> Event:
        if work is None:
            return self.base.submit(name, **options)
        return self.base.submit(name, self._work(work), **options)

    def _prepare(
        self, name: str, work: Mapping[str, float] | None = None, **options: Unpack[_PreparationOptions],
    ) -> _PreparedTask:
        options["caps"] = self._keys(options.get("caps"))
        options["placement"] = self._keys(options.get("placement"))
        if work is None:
            return self.base._prepare(name, **options)
        return self.base._prepare(name, self._work(work), **options)

    def prepare_stage(
        self, name: str, work: Mapping[str, float] | None = None, **options: Unpack[_PreparationOptions],
    ) -> _PreparedTask:
        if work is None:
            return self.base.prepare_stage(name, **options)
        return self.base.prepare_stage(name, work, **options)

    def prepared_stage(
        self, stage: Stage, acquire: tuple[Allocation, ...] = (), free: tuple[Allocation, ...] = (),
    ) -> _PreparedTask:
        return self.base.prepared_stage(stage, acquire, free)

    def _submit_prepared(self, prepared: _PreparedTask, name: str, **options: Unpack[_PreparedOptions]) -> Event:
        return self.base._submit_prepared(prepared, name, **options)

    def future(self, name: str) -> Event:
        return self.base.future(name)

    def resolve(self, event: Event) -> None:
        self.base.resolve(event)

    def on_complete(self, event: Event, callback: EventCallback, *, native_hook: bool = False) -> None:
        self.base.on_complete(event, callback, native_hook=native_hook)

    def extend(self, resources: Sequence[Resource]) -> None:
        self.base.extend(resources)

    def add_hbm_bus(self, bus: HbmBusSpec, *, base: Slot[str] = EMPTY_SLOT) -> tuple[Resource, Resource]:
        return self.base.add_hbm_bus(bus, base=base)


class PrefixedResourceView(_RankEngine):
    """Bind local pipes and scratch pools to a physical die on a shared engine."""

    def __init__(self, engine: Engine, physical_die_id: int,
                 resource_names: Mapping[str, str] | Iterable[tuple[str, str]] = ()) -> None:
        prefix = f"die:{physical_die_id}:"
        names = {name[len(prefix):]: name for name in engine.resources if name.startswith(prefix)}
        names.update(dict(resource_names))
        for physical in names.values():
            if physical not in engine.resources:
                raise ModelingError(f"cohort_resource_missing:{physical}")
        super().__init__(engine, names)
        self.prefix = prefix
        self.pool_names = {name[len(prefix):]: name for name in engine.pools if name.startswith(prefix)}
        physical_resources: Mapping[str, Resource] = engine.resources
        self.resources: dict[str, Resource] = {
            **physical_resources,
            **{name: physical_resources[physical] for name, physical in names.items()},
        }
        self._prepared_stages: dict[tuple[Hashable, ...], _PreparedTask] = {}

    def _keys(self, values: Mapping[str, _Value] | Iterable[tuple[str, _Value]] | None) -> dict[str, _Value]:
        mapped = super()._keys(values)
        for row in mapped:
            if ":" not in row:
                raise ModelingError(f"cohort_resource_missing:{self.prefix}{row}")
            if row not in self.base.resources:
                raise ModelingError(f"cohort_resource_missing:{row}")
        return mapped

    def _allocations(self, allocations: Sequence[Allocation]) -> tuple[Allocation, ...]:
        return tuple(replace(alloc, pool=self.pool_names.get(alloc.pool, alloc.pool))
                     for alloc in allocations)

    def _map_preparation(self, options: _PreparationOptions) -> None:
        if options.get("caps"):
            options["caps"] = self._keys(options["caps"])
        if options.get("placement"):
            options["placement"] = self._keys(options["placement"])
        if options.get("cohort_members"):
            options["cohort_members"] = self._keys(options["cohort_members"])
        if options.get("acquire"):
            options["acquire"] = self._allocations(options["acquire"])
        if options.get("free"):
            options["free"] = self._allocations(options["free"])
        if widened := options.get("cohort_widened"):
            options["cohort_widened"] = tuple(self._keys((name, None) for name in widened))

    def submit(self, name: str, work: Mapping[str, float] | None = None, **options: Unpack[_SubmitOptions]) -> Event:
        self._map_preparation(options)
        return super().submit(name, work, **options)

    def _prepare(
        self, name: str, work: Mapping[str, float] | None = None, **options: Unpack[_PreparationOptions],
    ) -> _PreparedTask:
        self._map_preparation(options)
        return self.base._prepare(name, self._work(work), **options)

    def prepared_stage(
        self, stage: Stage, acquire: tuple[Allocation, ...] = (), free: tuple[Allocation, ...] = (),
    ) -> _PreparedTask:
        # Scoped buffer names differ on each tile. The physical pool geometry
        # and work remain reusable on this rank's resource view.
        key = (
            self.base._hbm_bus_epoch, tuple(stage.work.items()), stage.latency, tuple(stage.caps.items()),
            tuple(stage.placement.items()), stage.coupled, stage.priority, stage.cohort_size,
            stage.cohort_widened, tuple(stage.cohort_members.items()), stage.latency_from_first_service,
            tuple((item.pool, item.size, item.units) for item in acquire),
            tuple((item.pool, item.size, item.units) for item in free),
        )
        if (cached := self._prepared_stages.get(key)) is not None and len({item.name for item in acquire}) == len(acquire):
            return self.base.clone_prepared_scoped(cached, self._allocations(acquire), self._allocations(free)) if (
                acquire or free
            ) else cached
        prepared = self._prepare(
            stage.name, stage.work, latency=stage.latency, caps=stage.caps,
            acquire=acquire, free=free, placement=stage.placement, coupled=stage.coupled,
            priority=stage.priority, cohort_size=stage.cohort_size,
            cohort_widened=stage.cohort_widened, cohort_members=stage.cohort_members,
            latency_from_first_service=stage.latency_from_first_service,
        )
        self._prepared_stages[key] = prepared
        return prepared

    def _submit_prepared(self, prepared: _PreparedTask, name: str, **options: Unpack[_PreparedOptions]) -> Event:
        if options.get("acquire_override"):
            options["acquire_override"] = self._allocations(options["acquire_override"])
        return super()._submit_prepared(prepared, name, **options)

    def add_hbm_bus(self, bus: HbmBusSpec, *, base: Slot[str] = EMPTY_SLOT) -> tuple[Resource, Resource]:
        # The typed planner registers and binds each directional bus before launch.
        if bus.row_r in self.resource_names and bus.row_w in self.resource_names:
            return self.resources[bus.row_r], self.resources[bus.row_w]
        return self.base.add_hbm_bus(bus, base=base)


@runtime_checkable
class _Names(Protocol):
    names: Mapping[str, str]


@runtime_checkable
class _ResourceRates(Protocol):
    rates: Mapping[str, float]
    units: Mapping[str, int]


if TYPE_CHECKING:
    @runtime_checkable
    class _ResourceBoundProgram(Program, _Names, _ResourceRates, Protocol):
        pass


def _bind_native_resource_view(program: NativeProgram, resource_names: Mapping[str, str], engine: Engine) -> NativeProgram:
    """Shallow launch-local resource view; cached program is not mutated."""
    if not resource_names:
        return program
    from ..program import NativeProgram

    inner = copy(program.program)
    names = dict(inner.names) if isinstance(inner, _Names) else {}
    match inner:
        case _ResourceRates():
            rates = dict(inner.rates)
            units = dict(inner.units)
        case _:
            rates = {}
            units = {}
    for pipe, physical in resource_names.items():
        names[str(pipe)] = str(physical)
        resource = engine.resources.get(str(physical))
        if resource is not None:
            rates[str(pipe)] = resource.rate
            rates[str(physical)] = resource.rate
            units[str(pipe)] = resource.units
            units[str(physical)] = resource.units
    if TYPE_CHECKING:
        assert isinstance(inner, _ResourceBoundProgram)
    inner.names = names
    inner.rates = rates
    inner.units = units
    return NativeProgram(inner, program.work)


@runtime_checkable
class _NativeView(Protocol):
    @property
    def view(self) -> Mc2LaunchView | None: ...


@runtime_checkable
class _NativePeerCount(Protocol):
    @property
    def peer_count(self) -> int: ...


@runtime_checkable
class _FramesForRank(Protocol):
    @property
    def frames_for(self) -> Callable[[int], _FrameInput] | None: ...


@runtime_checkable
class _BasisForRank(Protocol):
    @property
    def payload_basis_for(self) -> Callable[[int], str] | None: ...


@runtime_checkable
class _LocalFramesForRank(Protocol):
    @property
    def local_frames_for(self) -> Callable[[int], int] | None: ...


class _NamedPhase(Protocol):
    @property
    def name(self) -> str: ...


@runtime_checkable
class _NativePhases(Protocol):
    @property
    def phases(self) -> Sequence[_NamedPhase | str]: ...


@runtime_checkable
class _PhaseLinks(Protocol):
    @property
    def link_by_phase(self) -> _PhaseWork: ...


@runtime_checkable
class _RankPhaseLinks(Protocol):
    def link_by_phase_for(self, rank: int) -> _PhaseWork: ...


@runtime_checkable
class _RankWork(Protocol):
    def work_for_rank(self, rank: int) -> Iterable[tuple[str, _Amount]] | Mapping[str, _Amount]: ...


class _ReadTransportCells(Protocol):
    def __call__(
        self, transport: _NativeTransport, *, count: bool,
    ) -> Iterable[tuple[int, int, int, int, _Amount, int]]: ...


@runtime_checkable
class _TransportCells(Protocol):
    @property
    def transport_cells(self) -> _ReadTransportCells: ...


@runtime_checkable
class _TransportAccounting(Protocol):
    def transport_account(self, transport: _NativeTransport, /) -> tuple[Mapping[str, _HandleValue], Mapping[str, _HandleValue]]: ...


def _source_view(inner: Program) -> Mc2LaunchView | None:
    return inner.view if isinstance(inner, _NativeView) else None


def _frame_items(inner: Program, rank: int) -> _FrameInput | None:
    return inner.frames_for(rank) if isinstance(inner, _FramesForRank) and callable(inner.frames_for) else None


def _basis_for(inner: Program, rank: int, default: str) -> str:
    return inner.payload_basis_for(rank) if isinstance(inner, _BasisForRank) and callable(inner.payload_basis_for) else default


def _frame_dict(frames: _FrameInput | None) -> dict[int, int]:
    if frames is None:
        return {}
    return dict(frames.items() if isinstance(frames, Mapping) else frames)


def _phase_names(inner: Program) -> tuple[str, ...]:
    return tuple(phase if isinstance(phase, str) else phase.name for phase in inner.phases) if isinstance(inner, _NativePhases) else ()


def _phase_links(inner: Program) -> _PhaseWork:
    return inner.link_by_phase if isinstance(inner, _PhaseLinks) else {}


def _rank_links(program: NativeProgram, rank: int) -> dict[str, dict[str, float]]:
    inner = program.program
    links = inner.link_by_phase_for(rank) if isinstance(inner, _RankPhaseLinks) else _phase_links(inner)
    return {phase: {str(pipe): float(amount) for pipe, amount in values.items()} for phase, values in links.items()}


def _rank_work(program: NativeProgram, rank: int) -> _Work:
    inner = program.program
    if not isinstance(inner, _RankWork):
        return program.work
    work = inner.work_for_rank(rank)
    return tuple(work.items() if isinstance(work, Mapping) else work)


def _collect_cohort_launches(launches: Iterable[_LaunchInput]) -> tuple[list[_Launch], tuple[str, ...]]:
    from ..program import NativeProgram

    infos: list[_Launch] = []
    by_rank: set[int] = set()
    names: set[str] = set()
    phases: tuple[str, ...] | None = None
    for raw in launches:
        program = raw.get("program")
        if not isinstance(program, NativeProgram):
            raise ModelingError("native_cohort_requires_native_program")
        name = str(raw.get("name") or "")
        if not name or name in names:
            raise ModelingError(f"native_cohort_launch_name_invalid:{name}")
        names.add(name)
        rank_index = raw.get("rank_index")
        if rank_index is None:
            raise ModelingError(f"native_cohort_rank_missing:{name}")
        rank = int(rank_index)
        if rank in by_rank:
            raise ModelingError(f"native_cohort_rank_duplicate:{rank}")
        inner = program.program
        source_view = _source_view(inner)
        peer_count = int(raw.get("peer_count") or (inner.peer_count if isinstance(inner, _NativePeerCount) else 0))
        if peer_count <= 0:
            raise ModelingError(f"native_cohort_peer_count_missing:{name}")
        if not 0 <= rank < peer_count:
            raise ModelingError(f"native_cohort_rank_out_of_range:{name}:{rank}")
        raw_labels = raw.get("peer_labels")
        labels = (tuple(int(item) for item in raw_labels)
                  if raw_labels is not None else
                  tuple(item for item in range(peer_count) if item != rank))
        if len(set(labels)) != len(labels) or (
                rank in labels
                or any(not 0 <= item < peer_count for item in labels)):
            raise ModelingError(f"native_cohort_peer_labels_invalid:{name}")
        frames_raw = raw.get("payload_frames")
        if frames_raw is None:
            frames_raw = _frame_items(inner, rank)
        if frames_raw is None and source_view is not None:
            frames_raw = source_view.payload_frames
        payload_frames = tuple(sorted(
            (int(peer), int(frames)) for peer, frames in _frame_dict(frames_raw).items()
            if int(frames) > 0))
        packet = raw.get("payload_packet_bytes")
        if packet is None and source_view is not None:
            packet = source_view.payload_packet_bytes
        payload_packet = int(packet or 0)
        basis = raw.get("payload_basis")
        if basis is None:
            basis = _basis_for(inner, rank, source_view.payload_basis if source_view is not None else "unknown")
        local_frames = raw.get("payload_local_frames")
        if local_frames is None and isinstance(inner, _LocalFramesForRank) and callable(inner.local_frames_for):
            local_frames = inner.local_frames_for(rank)
        if local_frames is None and source_view is not None:
            local_frames = source_view.payload_local_frames
        payload_local = int(local_frames or 0)
        resource_names = dict(raw.get("resource_names") or ())
        view = build_launch_view(
            source_view, rank, labels,
            node_ranks=raw.get("node_ranks"), peer_classes=raw.get("peer_classes"),
            peer_weights=raw.get("peer_weights"), intra_latency_ms=raw.get("intra_latency_ms"),
            inter_latency_ms=raw.get("inter_latency_ms"), resource_names=resource_names,
            payload_frames=payload_frames, payload_packet_bytes=payload_packet,
            payload_basis=basis, payload_local_frames=payload_local,
            inherit_source_resources=True,
        )
        phase_names = _phase_names(inner)
        if phases is None:
            phases = phase_names
        elif set(phases) != set(phase_names):
            raise ModelingError(
                f"native_cohort_phase_mismatch:{name}:"
                f"{sorted(set(phases) ^ set(phase_names))}")
        ready = raw.get("ready")
        if ready is None:
            raise ModelingError(f"native_cohort_ready_missing:{name}")
        infos.append({
            "name": name, "rank": rank, "view": view,
            "program": program, "ready": ready,
            "operator_id": str(raw.get("operator_id", "mc2")),
            "resource_names": resource_names,
            "payload_frames": dict(payload_frames),
            "payload_packet_bytes": payload_packet,
            "payload_basis": basis,
            "payload_local_frames": payload_local,
            "transport": raw.get("transport"),
        })
        by_rank.add(rank)
    if phases is None:
        raise ModelingError("native_cohort_empty")
    return infos, phases


def _bind_peer_placeholders(
    engine: Engine, infos: Sequence[_Launch], phases: tuple[str, ...], name_prefix: str,
) -> _EdgeBindings:
    programs_by_rank = {info["rank"]: info["program"] for info in infos}
    unresolved: list[tuple[str, int, int]] = []
    partial_edges: list[_PartialEdge] = []
    placeholders: _Placeholders = {}
    for info in infos:
        transport = info.get("transport")
        inner = info["program"].program
        if transport is None or not isinstance(inner, _TransportCells):
            continue
        for phase_name, count_phase in (
                ("payload_exchange", False), ("count_status_exchange", True)):
            if phase_name not in (phases or ()):
                continue
            for _si, di, _src, _dst, useful, _frames in inner.transport_cells(
                    transport, count=count_phase):
                if useful <= 0 or _si == di:
                    continue
                placeholders.setdefault(
                    (_si, di, phase_name),
                    engine.future(f"{name_prefix}:{phase_name}:{_si}->{di}"))
    protocol_edges = 0
    directed_edges = 0
    directed_frames = 0
    fullmesh_by_rank = {}
    payload_packet_by_rank = {}
    for info in infos:
        source_inner = info["program"].program
        view = info["view"]
        rank = int(info["rank"])
        source_phases = tuple(
            (str(phase), links) for phase, links
            in _phase_links(source_inner).items() if links)
        fullmesh = tuple(sorted(
            phase for phase, _links in source_phases
            if phase != "payload_exchange"))
        fullmesh_by_rank[info["name"]] = fullmesh
        for phase, _links in source_phases:
            if phase != "payload_exchange":
                for peer in view.peer_labels:
                    if peer in programs_by_rank:
                        key = (rank, peer, phase)
                        if key not in placeholders:
                            placeholders[key] = engine.future(
                                f"{name_prefix}:{phase}:{rank}->{peer}")
                        protocol_edges += 1
                    else:
                        edge = (phase, rank, peer)
                        if edge not in unresolved:
                            unresolved.append(edge)
                continue
            frames = dict(info.get("payload_frames") or {})
            basis = str(info.get("payload_basis") or "unknown")
            packet = int(info.get("payload_packet_bytes") or 0)
            payload_packet_by_rank[info["name"]] = packet
            if frames:
                if packet <= 0:
                    partial_edges.append({
                        "rank": rank, "name": info["name"],
                        "phase": "payload_exchange", "basis": basis,
                        "reason": "payload_packet_bytes_missing"})
                    continue
                for peer, whole_frames in frames.items():
                    peer = int(peer)
                    whole_frames = int(whole_frames)
                    if whole_frames <= 0:
                        continue
                    if peer not in view.peer_labels:
                        partial_edges.append({
                            "rank": rank, "name": info["name"],
                            "phase": "payload_exchange", "peer": peer,
                            "basis": basis,
                            "reason": "destination_not_declared"})
                        continue
                    if peer in programs_by_rank:
                        key = (rank, peer, "payload_exchange")
                        if key not in placeholders:
                            placeholders[key] = engine.future(
                                f"{name_prefix}:payload_exchange:"
                                f"{rank}->{peer}")
                        directed_edges += 1
                        directed_frames += whole_frames
                    else:
                        edge = ("payload_exchange", rank, peer)
                        if edge not in unresolved:
                            unresolved.append(edge)
                continue
            if "zero" in basis.lower():
                continue
            partial_edges.append({
                "rank": rank, "name": info["name"],
                "phase": "payload_exchange", "basis": basis,
                "reason": "payload_destinations_unknown"})
        if not any(phase == "payload_exchange"
                   for phase, _links in source_phases):
            frames = dict(info.get("payload_frames") or {})
            basis = str(info.get("payload_basis") or "unknown")
            if not frames and "zero" not in basis.lower():
                partial_edges.append({
                    "rank": rank, "name": info["name"],
                    "phase": "payload_exchange", "basis": basis,
                    "reason": "payload_destinations_unknown"})
    return {
        "placeholders": placeholders, "unresolved": unresolved, "partial_edges": partial_edges,
        "protocol_edges": protocol_edges, "directed_edges": directed_edges,
        "directed_frames": directed_frames, "fullmesh_by_rank": fullmesh_by_rank,
        "payload_packet_by_rank": payload_packet_by_rank,
    }


def _declared_metrics(info: _Launch) -> tuple[_Metrics, dict[str, float]]:
    transport = info["transport"]
    inner = info["program"].program
    if not isinstance(inner, _TransportAccounting):
        return {}, {}
    if TYPE_CHECKING:
        # A native body without an explicit launch transport accepts the empty declaration.
        assert transport is not None
    payload, count = inner.transport_account(transport if transport else {})
    phases = _phase_names(inner)
    basis = _basis_for(inner, info["rank"], info["payload_basis"])
    records: _Metrics = {}
    if payload:
        records["payload_exchange"] = {**payload, "basis": basis, "count": False}
    transport_work = _transport_work(payload.get("work"))
    if "count_status_exchange" in phases:
        if count:
            records["count_status_exchange"] = {**count, "basis": basis, "count": True}
        for pipe, amount in _transport_work(count.get("work")).items():
            transport_work[pipe] = transport_work.get(pipe, 0.0) + float(amount)
    return records, transport_work


def _begin_deferred_rank(
    _event: Event, *, engine: Engine, item: _Launch, promise: Event, placeholders: _Placeholders,
    remaining_starts: list[int], owner: str,
) -> None:
    rank_engine = item.get("engine_view") or _RankEngine(engine, item["resource_names"])
    finish, _handles = item["program"].start_with_handles(
        rank_engine, item["name"], item["ready"],
        launch=item["view"], send_placeholders=placeholders,
        transport=item["transport"])

    def complete(_event: Event) -> None:
        engine.resolve(promise)

    engine.submit(item["name"] + ":parent_finish", after=(finish,), owner=owner,
                  on_complete=complete, native_hook=True)
    remaining_starts[0] -= 1
    if remaining_starts[0] == 0:
        placeholders.clear()


def _start_deferred_cohort(
    engine: Engine, infos: Sequence[_Launch], names_by_rank: Mapping[int, str], bindings: _EdgeBindings,
    name_prefix: str, owner: str,
) -> NativeCohortResult:
    cohort: dict[int, _RankResult] = {}
    remaining_starts = [len(infos)]
    placeholders = bindings["placeholders"]
    for info in infos:
        name, rank = info["name"], info["rank"]
        parent = engine.future(name + ":program_complete")
        records, transport_work = _declared_metrics(info)
        cohort[rank] = {
            "parent": parent, "start": info["ready"],
            "operators": {}, "phases": {},
            "handles": {"deferred": True},
            "work": _rank_work(info["program"], rank),
            "link_by_phase": _rank_links(info["program"], rank),
            "transport": records,
            "transport_work": transport_work,
        }
        begin: EventCallback = partial(
            _begin_deferred_rank, engine=engine, item=info, promise=parent,
            placeholders=placeholders, remaining_starts=remaining_starts, owner=owner,
        )
        engine.submit(name + ":begin", after=(info["ready"],), owner=owner,
                      native_hook=True, on_complete=begin)
    summary = _native_cohort_summary(engine, cohort, names_by_rank, name_prefix, owner)
    transport_by_rank = summary["transport_by_rank"]
    payload_basis: dict[str, str] = {}
    payload_packet_bytes: dict[str, int] = {}
    payload_frames: dict[str, dict[int, int]] = {}
    for info in infos:
        inner = info["program"].program
        name, rank = info["name"], info["rank"]
        view = _source_view(inner)
        payload_basis[name] = _basis_for(inner, rank, info["payload_basis"])
        payload_packet_bytes[name] = view.payload_packet_bytes if view is not None else 0
        payload_frames[name] = _frame_dict(_frame_items(inner, rank))
    return {
        **summary,
        "directed_edges": sum(
            int(_metric_number(value.get("edges", 0)))
            for details in transport_by_rank.values()
            for value in details.values() if not value.get("count")),
        "directed_frames": summary["transport_frames"],
        "rank_indices": {names_by_rank[rank]: rank for rank in cohort},
        "payload_basis": payload_basis,
        "payload_packet_bytes": payload_packet_bytes,
        "payload_frames": payload_frames,
        "protocol_edges": sum(1 for key in placeholders if key[2] != "payload_exchange"),
        "unresolved_edges": len(bindings["unresolved"]),
        "partial": tuple(bindings["partial_edges"]),
    }


def _event(value: _HandleValue, label: str) -> Event:
    if isinstance(value, Event):
        return value
    raise ModelingError(f"native_cohort_handle_invalid:{label}")


def _is_handle_map(value: _HandleValue) -> TypeGuard[Mapping[str, _HandleValue]]:
    return isinstance(value, Mapping)


def _handle_map(value: _HandleValue, label: str) -> Mapping[str, _HandleValue]:
    if value is None:
        return {}
    if _is_handle_map(value):
        return value
    raise ModelingError(f"native_cohort_handle_invalid:{label}")


def _metric_number(value: _HandleValue) -> int | float | str | Fraction:
    if isinstance(value, (int, float, str, Fraction)):
        return value
    raise ModelingError(f"native_cohort_metric_invalid:{value}")


def _transport_work(value: _HandleValue) -> dict[str, float]:
    return {
        pipe: float(_metric_number(amount))
        for pipe, amount in _handle_map(value, "transport_work").items()
    }


def _start_native_ranks(
    engine: Engine, infos: Sequence[_Launch], placeholders: _Placeholders,
) -> dict[int, _RankResult]:
    cohort: dict[int, _RankResult] = {}
    for info in infos:
        rank_engine = info.get("engine_view") or _RankEngine(engine, info["resource_names"])
        parent, launch_handles = info["program"].start_with_handles(
            rank_engine, info["name"], info["ready"],
            launch=info["view"], send_placeholders=placeholders,
            transport=info["transport"])
        handles: Mapping[str, _HandleValue] = launch_handles
        op_id = info["operator_id"]
        operators = {name: _event(value, name) for name, value in _handle_map(handles.get("operators"), "operators").items()}
        if op_id != "mc2" and "mc2" in operators:
            operators = {op_id: operators["mc2"]}
        rank = info["rank"]
        cohort[rank] = {
            "parent": parent,
            "start": _event(handles.get("start", info["ready"]), "start"),
            "operators": operators,
            "phases": {phase: _event(value, phase)
                       for phase, value in _handle_map(handles.get("phase_complete"), "phase_complete").items()},
            "handles": launch_handles,
            "work": _rank_work(info["program"], rank),
            "link_by_phase": _rank_links(info["program"], rank),
            "transport": {phase: dict(_handle_map(value, phase))
                          for phase, value in _handle_map(handles.get("transport"), "transport").items()},
            "transport_work": _transport_work(handles.get("transport_work")),
        }
    return cohort


def _native_cohort_summary(
    engine: Engine, cohort: Mapping[int, _RankResult], names_by_rank: Mapping[int, str], name_prefix: str, owner: str,
) -> _CohortSummary:
    parents = {names_by_rank[rank]: item["parent"]
               for rank, item in cohort.items()}
    starts = {names_by_rank[rank]: item["start"]
              for rank, item in cohort.items()}
    operators = {names_by_rank[rank]: item["operators"]
                 for rank, item in cohort.items()}
    handles = {names_by_rank[rank]: item["handles"]
               for rank, item in cohort.items()}
    phases_by_rank = {names_by_rank[rank]: item["phases"]
                      for rank, item in cohort.items()}
    work_by_rank = {names_by_rank[rank]: item["work"]
                    for rank, item in cohort.items()}
    link_by_phase_by_rank = {
        names_by_rank[rank]: item["link_by_phase"]
        for rank, item in cohort.items()}
    transport_by_rank = {
        names_by_rank[rank]: item["transport"]
        for rank, item in cohort.items()}
    transport_work_by_rank = {
        names_by_rank[rank]: item["transport_work"]
        for rank, item in cohort.items()}
    transport_tx = sum(
        float(_metric_number(phase.get("tx_bytes", 0.0)))
        for details in transport_by_rank.values()
        for phase in details.values())
    transport_rx = sum(
        float(_metric_number(phase.get("rx_bytes", 0.0)))
        for details in transport_by_rank.values()
        for phase in details.values())
    transport_frames = sum(
        int(_metric_number(phase.get("frames", 0)))
        for details in transport_by_rank.values()
        for phase in details.values())
    transport_edges = sum(
        int(_metric_number(phase.get("edges", 0)))
        for details in transport_by_rank.values()
        for phase in details.values())
    join = engine.submit(f"{name_prefix}:join", after=tuple(parents.values()),
                         owner=owner)
    return {
        "schema": "mindie-sim/native-cohort/3",
        "finishes": parents, "parents": parents, "join": join,
        "starts": starts, "operators": operators, "handles": handles,
        "phases_by_rank": phases_by_rank, "work_by_rank": work_by_rank,
        "link_by_phase_by_rank": link_by_phase_by_rank,
        "transport_by_rank": transport_by_rank,
        "transport_work_by_rank": transport_work_by_rank,
        "transport_tx_bytes": transport_tx,
        "transport_rx_bytes": transport_rx,
        "transport_frames": transport_frames,
        "transport_edges": transport_edges,
    }


def launch_native_cohort(
    engine: Engine, launches: Iterable[_LaunchInput], *, name_prefix: str = "native_cohort",
    owner: str = "native_cohort", defer: bool = False, die_map: Mapping[int, int] | None = None,
) -> NativeCohortResult:
    """Two-phase launch of native peer programs on one shared Engine."""
    infos, phases = _collect_cohort_launches(launches)
    link_phases = tuple(
        phase for phase in (phases or ())
        if any(_phase_links(info["program"].program).get(phase)
               for info in infos))
    for info in infos:
        if die_map is not None:
            rank = info["rank"]
            if rank not in die_map:
                raise ModelingError(f"cohort_die_map_missing:{rank}")
            view = PrefixedResourceView(engine, die_map[rank], info["resource_names"])
            for pipe, amount in info["program"].work:
                if amount:
                    view._work({pipe: float(amount)})
            info["engine_view"] = view
            info["resource_names"] = view.resource_names
            info["view"] = replace(info["view"], resource_names=tuple(view.resource_names.items()))
        info["program"] = _bind_native_resource_view(
            info["program"], info["resource_names"], engine)
    names_by_rank = {info["rank"]: info["name"] for info in infos}
    bindings = _bind_peer_placeholders(engine, infos, phases, name_prefix)
    if defer:
        return _start_deferred_cohort(
            engine, infos, names_by_rank, bindings, name_prefix, owner)
    cohort = _start_native_ranks(engine, infos, bindings["placeholders"])
    result: _ImmediateCohortResult = {
        **_native_cohort_summary(engine, cohort, names_by_rank, name_prefix, owner),
        "by_rank": cohort,
        "names_by_rank": dict(names_by_rank),
        "phases": tuple(phases or ()), "link_phases": link_phases,
        "fullmesh_phases": bindings["fullmesh_by_rank"],
        "payload_frames": {
            info["name"]: dict(info.get("payload_frames") or {})
            for info in infos},
        "payload_basis": {
            info["name"]: str(info.get("payload_basis") or "unknown")
            for info in infos},
        "payload_packet_bytes": bindings["payload_packet_by_rank"],
        "partial": tuple(bindings["partial_edges"]),
        "protocol_edges": bindings["protocol_edges"],
        "directed_edges": bindings["directed_edges"],
        "directed_frames": bindings["directed_frames"],
        "unresolved_peers": tuple(sorted({peer for _, _, peer in bindings["unresolved"]})),
        "unresolved_edges": len(bindings["unresolved"]),
        "rank_indices": {info["name"]: info["rank"] for info in infos},
    }
    return result
