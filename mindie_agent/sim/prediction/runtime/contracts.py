# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Frozen causal-runtime records shared by every T04 producer and consumer.

[Role] Typed identities, immutable bindings and program/catalog records.
[Invariants] Keyword-only construction; frozen records recursively snapshot
  supplied mappings/sequences; no runtime state, cache or policy inference.
[Timeouts & Locks] None: pure values only.
[Side-Effect Policy] None after construction.
"""
from __future__ import annotations

import ctypes
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import InitVar, dataclass, field
from enum import IntEnum
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Literal,
    Protocol,
    TypeAlias,
    TypedDict,
    TypeVar,
    Unpack,
    runtime_checkable,
)

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonValue, Slot

if TYPE_CHECKING:
    from mindie_agent.sim.ir.cache_abi import StateEffect
    from mindie_agent.sim.schema.step import OpOccurrence
    from mindie_agent.sim.schema.tensors import TensorValue


_Key = TypeVar("_Key")
_Value = TypeVar("_Value")


def empty_map() -> Mapping[_Key, _Value]:
    return MappingProxyType({})


_Labels: tuple[str, ...] = ()
_SlotIndices: tuple[int, ...] = ()
_ServiceGrant = tuple[str, int, int, float, float, float]
_AdmissionBlocker = tuple[str, str, float, str]
GeometryValue = (
    JsonNull | bool | int | float | str
    | Mapping[str, "GeometryValue"] | tuple["GeometryValue", ...] | list["GeometryValue"]
)

@dataclass(frozen=True, slots=True)
class _JsonArray:
    items: tuple[_JsonData, ...]

    def to_wire(self) -> list[JsonValue]:
        return [_json_to_wire(item) for item in self.items]


@dataclass(frozen=True, slots=True)
class _JsonRecord:
    fields: tuple[JsonField, ...]

    def to_wire(self) -> dict[str, JsonValue]:
        return project_json_fields(self.fields)


_JsonData: TypeAlias = "_JsonArray | _JsonRecord | JsonNull | bool | int | float | str"


@dataclass(frozen=True, slots=True)
class JsonField:
    """An owned field of a JSON payload retained by a runtime record."""

    name: str
    data: _JsonData

    @classmethod
    def snapshot(cls, name: str, value: JsonValue) -> JsonField:
        return cls(name, _snapshot_json(value))

    def to_wire(self) -> JsonValue:
        return _json_to_wire(self.data)


def _snapshot_json(value: JsonValue) -> _JsonData:
    match value:
        case dict():
            return _JsonRecord(tuple(JsonField.snapshot(key, item) for key, item in sorted(value.items())))
        case list():
            return _JsonArray(tuple(_snapshot_json(item) for item in value))
        case _:
            return value


def _json_to_wire(value: _JsonData) -> JsonValue:
    if isinstance(value, (_JsonRecord, _JsonArray)):
        return value.to_wire()
    return value


def snapshot_json_fields(values: Mapping[str, JsonValue]) -> tuple[JsonField, ...]:
    return tuple(JsonField.snapshot(name, value) for name, value in values.items())


def project_json_fields(fields: tuple[JsonField, ...]) -> dict[str, JsonValue]:
    return {field.name: field.to_wire() for field in fields}


class EventCallback(Protocol):
    def __call__(self, event: Event, /) -> None: ...


class Event:
    __slots__ = ("sequence", "name", "time", "started", "runtime_uid", "_waiters", "_callbacks")

    def __init__(self, sequence: int, name: str,
                 time: Slot[float] = EMPTY_SLOT, started: Slot[float] = EMPTY_SLOT,
                 runtime_uid: str = "") -> None:
        self.sequence = sequence
        self.name = name
        self.time = time.value if time.present else None
        self.started = started.value if started.present else None
        self.runtime_uid = str(runtime_uid) if runtime_uid else ""
        self._waiters: list[int] = []
        self._callbacks: tuple[EventCallback, ...] = ()

    @property
    def done(self) -> bool:
        return self.time is not None

    def __repr__(self) -> str:
        return (f"Event(sequence={self.sequence!r}, name={self.name!r}, "
                f"time={self.time!r}, started={self.started!r})")


@dataclass(frozen=True, slots=True, kw_only=True)
class OccurrenceKey:
    runtime_uid: str
    launch: int
    ordinal: int = 0
    replica: int = 0
    rank: int = 0
    stage: int = 0
    op_id: str = ""


class SyncKind(IntEnum):
    NONE = 0
    HARD_EVENT_SET_WAIT_FLAG = 1
    FFTS_CROSS_CORE = 2
    STARS_EVENT_SYNC = 3
    NOTIFY_RECORD_WAIT = 4
    AICPU_TO_DEVICE = 5
    BARRIER = 6


MsimSyncKind = SyncKind


class MsimObsRecord(ctypes.Structure):
    """Native 64-byte msim_obs, with phase and slot in the low and high nibbles.

    Phase ordinals follow setup, steady, fold, drain. UINT64_MAX encodes
    an absent predecessor and sync_kind holds a SyncKind ordinal.
    """

    _fields_ = [
        ("t_start_ns", ctypes.c_uint64),
        ("t_end_ns", ctypes.c_uint64),
        ("task_id", ctypes.c_uint64),
        ("occ_id", ctypes.c_uint64),
        ("pred_task_id", ctypes.c_uint64),
        ("work_done", ctypes.c_double),
        ("pipe_id", ctypes.c_uint32),
        ("owner_id", ctypes.c_uint32),
        ("kind", ctypes.c_uint16),
        ("reason_code", ctypes.c_uint16),
        ("stage_id", ctypes.c_uint16),
        ("phase", ctypes.c_uint8, 4),
        ("ping_pong_slot", ctypes.c_uint8, 4),
        ("sync_kind", ctypes.c_uint8),
    ]


@dataclass(frozen=True, slots=True)
class SettledFrontier:
    """Retain binary64 solver timestamps for fold and release ordering."""

    now_ms: float
    next_release_ms: Slot[float]
    completed_transitions: int
    settled_task_ids: tuple[int, ...]
    budget_exhausted: bool = False


class _SubmitObservation(TypedDict, total=False):
    aliases: tuple[str, ...]
    predecessors: tuple[int, ...]
    occurrence: OccurrenceKey | OpOccurrence
    op_occ: OpOccurrence
    parent_task_id: int


class _AllocationObservation(TypedDict, total=False):
    task_id: int


@runtime_checkable
class EngineObserver(Protocol):
    """Exact live read-only observer protocol attached to ``Engine``."""

    def register_pipe(self, name: str) -> int: ...

    def on_submit(
        self,
        task_id: int,
        name: str = "",
        **observation: Unpack[_SubmitObservation],
    ) -> None: ...

    def on_admit(
        self,
        task_id: int,
        now_ms: float,
        *,
        owners: tuple[int, ...] = (),
        generation: int = 0,
        blockers: tuple[_AdmissionBlocker, ...] = (),
    ) -> None: ...

    def allocate_slot_generation(self, pool: str, unit: int, name: str) -> tuple[int, int]: ...

    def release_slot_generation(self, pool: str, unit: int, name: str) -> tuple[int, int]: ...

    def on_allocation(
        self,
        pool: str,
        unit: int,
        slot_id: int,
        generation: int,
        size_bytes: int,
        now_ms: float,
        action: str,
        **observation: Unpack[_AllocationObservation],
    ) -> None: ...

    def on_service(
        self,
        task_id: int,
        physical_row: str,
        owner: int,
        t0_ms: float,
        t1_ms: float,
        delivered: float,
    ) -> None: ...

    def extract_cycle_pattern(
        self, start_ms: float, end_ms: float,
    ) -> tuple[tuple[_ServiceGrant, ...], tuple[()]]: ...

    def on_period(
        self,
        anchor_ms: float,
        period_ms: float,
        repeats: int,
        *,
        template_id: str = "",
        state_digest: str = "",
        service_pattern: Sequence[_ServiceGrant] = (),
        handoff_pattern: tuple[()] = (),
    ) -> None: ...

    def on_obs_batch(self, records: tuple[MsimObsRecord, ...]) -> None:
        """Consume an optional packed observation batch."""
        return None


@dataclass(frozen=True, slots=True, kw_only=True)
class AllocationKey:
    occurrence: OccurrenceKey
    scope_kind: str
    scope_ordinal: int
    symbol: int
    generation: int = 0

@dataclass(frozen=True, slots=True, kw_only=True)
class BackingKey:
    physical_domain: str
    rank: int
    tier: str
    storage_id: str
    generation: int = 0

@dataclass(frozen=True, slots=True, kw_only=True)
class EventKey:
    runtime_uid: str
    sequence: int
    generation: int = 0


@dataclass(frozen=True)
class LocalBoundaryToken:
    """Completed synthetic boundary marker scoped to the owning RuntimeState."""

    sequence: int
    time: float = 0.0
    runtime_uid: str = ""

    @property
    def done(self) -> bool:
        return True

@dataclass(frozen=True, slots=True, kw_only=True)
class PoolKey:
    physical_domain: str
    rank: int
    tier: str
    name: str
    unit: int = 0
    quantity_unit: str = 'bytes'

@dataclass(frozen=True, slots=True, kw_only=True)
class PortBinding:
    ready: Event
    value: Slot[TensorValue] = EMPTY_SLOT
    allocation: Slot[AllocationKey] = EMPTY_SLOT
    backing: Slot[BackingKey] = EMPTY_SLOT
    byte_ranges: tuple[tuple[int, int], ...] = ()
    access: str = 'read'
    version: Slot[int] = EMPTY_SLOT
    producer: Slot[OccurrenceKey] = EMPTY_SLOT
    output: str = ''

@dataclass(frozen=True, slots=True, kw_only=True)
class PortSpec:
    name: str
    kind: str = 'tensor'
    direction: str = 'in'
    value_descriptor: Slot[TensorValue] = EMPTY_SLOT
    access: str = 'read'
    optional: bool = False
    alias_symbol: Slot[int] = EMPTY_SLOT
    state_target: Slot[str] = EMPTY_SLOT
    state_version_expr: Slot[ScalarExpr] = EMPTY_SLOT
    # Output readiness references the actual producing local node, not the parent join.
    producer_node: Slot[int] = EMPTY_SLOT
    producer_boundary: str = 'done'

@dataclass(frozen=True, slots=True, kw_only=True)
class VersionBinding:
    target: str
    version: int
    ready: Event
    value: Slot[PortBinding] = EMPTY_SLOT

@dataclass(frozen=True, slots=True, kw_only=True)
class AllocationBinding:
    key: AllocationKey
    pool: PoolKey
    amount: float
    backing: Slot[BackingKey] = EMPTY_SLOT
    byte_ranges: tuple[tuple[int, int], ...] = ()
    reservation_parent: Slot[AllocationKey] = EMPTY_SLOT
    owner: str = ''
    storage: str = ''
    access: str = 'readwrite'
    last_use: Slot[Event] = EMPTY_SLOT
    # False means externally supplied reference; binding alone never reacquires it.
    acquire: bool = True

class ScalarExpr(Protocol):
    def evaluate(self, binding: BindingFrame) -> float: ...
# ScalarExpr implementations must be immutable, deterministic and contain no live runtime.
Scalar = int | float | ScalarExpr

@dataclass(frozen=True, slots=True, kw_only=True)
class EdgeSpec:
    source_node: Slot[int] = EMPTY_SLOT
    external_port: Slot[str] = EMPTY_SLOT
    source_boundary: str = 'done'
    iteration_delta: int = 0
    kind: str = 'data'

@dataclass(frozen=True, slots=True, kw_only=True)
class WorkTerm:
    physical_resource_role: str
    issued: Scalar
    useful: Scalar = 0.0
    unit: str = 'work'
    service_conversion: float = 1.0

@dataclass(frozen=True, slots=True, kw_only=True)
class CapTerm:
    physical_resource_role: str
    rate: Scalar

@dataclass(frozen=True, slots=True, kw_only=True)
class PlacementSpec:
    physical_resource_role: str
    units: tuple[int, ...]

@dataclass(frozen=True, slots=True, kw_only=True)
class AllocationSpec:
    symbol: int
    label: str
    pool_role: str
    amount: Scalar
    scope_kind: str = 'invocation'
    units: tuple[int, ...] = (0,)
    external_port: Slot[str] = EMPTY_SLOT
    condition: Slot[str] = EMPTY_SLOT
    generation: int = 0

@dataclass(frozen=True, slots=True, kw_only=True)
class ReleaseSpec:
    symbol: int
    scope_kind: str = 'invocation'
    condition: Slot[str] = EMPTY_SLOT
    last_reader_port: Slot[str] = EMPTY_SLOT

@dataclass(frozen=True, slots=True)
class _DeliverySpec:
    name: str
    amount: Scalar


@dataclass(frozen=True, slots=True, kw_only=True)
class _StageSpecFields:
    local_id: int
    label: str
    class_id: int = 0
    relative_after: tuple[EdgeSpec, ...] = ()
    stream_symbol: Slot[int] = EMPTY_SLOT
    work: tuple[WorkTerm, ...] = ()
    latency_expr: Scalar = 0.0
    caps: tuple[CapTerm, ...] = ()
    coupled: bool = False
    priority: int = 0
    #: Symmetric owner multiplicity of a merged coupled cohort; the Engine
    #: normalizes joint progress by this count, exactly like ``Stage``.
    cohort_size: int = 1
    cohort_widened: tuple[str, ...] = _Labels
    placement: tuple[PlacementSpec, ...] = ()
    acquire: tuple[AllocationSpec, ...] = ()
    release: tuple[ReleaseSpec, ...] = ()
    state_effects: tuple[StateEffect, ...] = ()
    output_ports: tuple[str, ...] = ()
    nested_catalog: Slot[ProgramCatalog] = EMPTY_SLOT
    condition: Slot[str] = EMPTY_SLOT
    latency_from_first_service: bool = False
    delivery_terms: tuple[_DeliverySpec, ...] = ()
    deliveries: InitVar[tuple[tuple[str, Scalar], ...] | None] = field(default=None, kw_only=True)



class StageSpec(_StageSpecFields):
    __slots__ = ()

    def __init__(
        self,
        *,
        local_id: int,
        label: str,
        class_id: int = 0,
        relative_after: tuple[EdgeSpec, ...] = (),
        stream_symbol: Slot[int] = EMPTY_SLOT,
        work: tuple[WorkTerm, ...] = (),
        latency_expr: Scalar = 0.0,
        caps: tuple[CapTerm, ...] = (),
        coupled: bool = False,
        priority: int = 0,
        cohort_size: int = 1,
        cohort_widened: tuple[str, ...] = _Labels,
        placement: tuple[PlacementSpec, ...] = (),
        acquire: tuple[AllocationSpec, ...] = (),
        release: tuple[ReleaseSpec, ...] = (),
        state_effects: tuple[StateEffect, ...] = (),
        output_ports: tuple[str, ...] = (),
        nested_catalog: Slot[ProgramCatalog] = EMPTY_SLOT,
        condition: Slot[str] = EMPTY_SLOT,
        latency_from_first_service: bool = False,
        deliveries: tuple[tuple[str, Scalar], ...] | None = None,
        delivery_terms: tuple[_DeliverySpec, ...] = (),
    ) -> None:
        if deliveries is not None:
            delivery_terms = tuple(_DeliverySpec(name, amount) for name, amount in deliveries)
        _StageSpecFields.__init__(
            self, local_id=local_id, label=label, class_id=class_id, relative_after=relative_after,
            stream_symbol=stream_symbol, work=work, latency_expr=latency_expr, caps=caps, coupled=coupled,
            priority=priority, cohort_size=cohort_size, cohort_widened=cohort_widened, placement=placement,
            acquire=acquire, release=release, state_effects=state_effects, output_ports=output_ports,
            nested_catalog=nested_catalog, condition=condition,
            latency_from_first_service=latency_from_first_service, delivery_terms=delivery_terms,
        )

    @property
    def deliveries(self) -> tuple[tuple[str, Scalar], ...]:
        return tuple((row.name, row.amount) for row in self.delivery_terms)

@dataclass(frozen=True, slots=True, kw_only=True)
class StageClass:
    class_id: int
    stages: tuple[StageSpec, ...]

@dataclass(frozen=True, slots=True, kw_only=True)
class CatalogGeneration:
    schema_version: str = 'causal-runtime/1'
    registry_generation: str = '0'
    implementation_generation: str = '0'
    hardware_fingerprint: str = ''
    calibration_generation: str = '0'
    structural_guard_fingerprint: str = ''

@dataclass(frozen=True, slots=True)
class _CoordinateTranslation:
    coordinate: str
    offset: int


@dataclass(frozen=True, slots=True, kw_only=True)
class _TranslationCertificateFields:
    rule: str
    producer_generation: str
    region_start: int
    region_end: int
    period: int
    # Pure, canonical immutable producer expressions/rules, never sampled timings.
    coordinate_steps: tuple[_CoordinateTranslation, ...] = ()
    slot_permutation: tuple[int, ...] = _SlotIndices
    guard_expressions: tuple[ScalarExpr, ...] = ()
    allocation_translation: tuple[tuple[int, int], ...] = ()
    external_cut_ports: tuple[str, ...] = ()
    callback_free: bool = True
    hidden_state_free: bool = True


class TranslationCertificate(_TranslationCertificateFields):
    __slots__ = ()

    def __init__(
        self,
        *,
        rule: str,
        producer_generation: str,
        region_start: int,
        region_end: int,
        period: int,
        coordinate_translation: tuple[tuple[str, int], ...] | None = None,
        slot_permutation: tuple[int, ...] = _SlotIndices,
        guard_expressions: tuple[ScalarExpr, ...] = (),
        allocation_translation: tuple[tuple[int, int], ...] = (),
        external_cut_ports: tuple[str, ...] = (),
        callback_free: bool = True,
        hidden_state_free: bool = True,
        coordinate_steps: tuple[_CoordinateTranslation, ...] = (),
    ) -> None:
        if coordinate_translation is not None:
            coordinate_steps = tuple(_CoordinateTranslation(coordinate, offset) for coordinate, offset in coordinate_translation)
        _TranslationCertificateFields.__init__(
            self, rule=rule, producer_generation=producer_generation, region_start=region_start,
            region_end=region_end, period=period, coordinate_steps=coordinate_steps,
            slot_permutation=slot_permutation, guard_expressions=guard_expressions,
            allocation_translation=allocation_translation, external_cut_ports=external_cut_ports,
            callback_free=callback_free, hidden_state_free=hidden_state_free,
        )

    @property
    def coordinate_translation(self) -> tuple[tuple[str, int], ...]:
        return tuple((row.coordinate, row.offset) for row in self.coordinate_steps)

@dataclass(frozen=True, slots=True, kw_only=True)
class FiniteProgramSpec:
    total: int
    slots: int
    classes: tuple[StageClass, ...]
    # Returns class_id, end_exclusive, output_ordinal, panel_ordinal, slot_ordinal.
    index_of: Callable[[int], tuple[int, int, int, int, int]]
    setup: tuple[StageSpec, ...] = ()
    drain: tuple[StageSpec, ...] = ()
    setup_ms: Scalar = 0.0
    minimum_ms: Scalar = 0.0
    translation: Slot[TranslationCertificate] = EMPTY_SLOT

@dataclass(frozen=True, slots=True, kw_only=True)
class HostProgramSpec:
    fifo_role: str
    submit_work_ms: Scalar = 0.0
    captured: bool = False
    host_dependency_ports: tuple[str, ...] = ()
    # An empty slot means no modeled queue-credit restriction.
    queue_capacity: Slot[int] = EMPTY_SLOT

@dataclass(frozen=True, slots=True, kw_only=True)
class ProgramCatalog:
    catalog_id: str
    implementation_id: str
    generation: CatalogGeneration = field(default_factory=CatalogGeneration)
    stages: tuple[StageSpec, ...] = ()
    ports: tuple[PortSpec, ...] = ()
    external_edges: tuple[EdgeSpec, ...] = ()
    allocation_symbols: tuple[AllocationSpec, ...] = ()
    state_schema: tuple[StateEffect, ...] = ()
    finite: Slot[FiniteProgramSpec] = EMPTY_SLOT
    host_spec: Slot[HostProgramSpec] = EMPTY_SLOT
    selected_call_count: int = 1
    semantic_sources: tuple[str, ...] = ()
    guard: Callable[[BindingFrame], bool] | Literal[False] = False
    translation: Slot[TranslationCertificate] = EMPTY_SLOT

def _freeze_geometry(value: GeometryValue) -> GeometryValue:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze_geometry(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_geometry(item) for item in value)
    return value


@dataclass(frozen=True, slots=True, kw_only=True)
class _BindingFields:
    occurrence: OccurrenceKey
    geometry: Mapping[str, GeometryValue] = field(default_factory=empty_map)
    values: Mapping[str, PortBinding] = field(default_factory=empty_map)
    resources: Mapping[str, str] = field(default_factory=empty_map)
    allocations: Mapping[int, AllocationBinding] = field(default_factory=empty_map)
    state_reads: Mapping[str, VersionBinding] = field(default_factory=empty_map)
    conditions: Mapping[str, bool] = field(default_factory=empty_map)
    placement: Mapping[str, tuple[int, ...]] = field(default_factory=empty_map)
    host_fifo: Slot[str] = EMPTY_SLOT
    stream_bindings: Mapping[int, str] = field(default_factory=empty_map)
    memory_domain: Slot[str] = EMPTY_SLOT
    pool_bindings: Mapping[str, PoolKey] = field(default_factory=empty_map)
    # Reserved runtime coordinates; populated fresh by the finite cursor.
    coordinates: Mapping[str, int] = field(default_factory=empty_map)

@dataclass(frozen=True, slots=True, kw_only=True, init=False)
class BindingFrame(_BindingFields):
    def __init__(
        self, *, occurrence: OccurrenceKey,
        geometry: Mapping[str, GeometryValue] = MappingProxyType({}),
        values: Mapping[str, PortBinding] = MappingProxyType({}),
        resources: Mapping[str, str] = MappingProxyType({}),
        allocations: Mapping[int, AllocationBinding] = MappingProxyType({}),
        state_reads: Mapping[str, VersionBinding] = MappingProxyType({}),
        conditions: Mapping[str, bool] = MappingProxyType({}),
        placement: Mapping[str, Sequence[int]] = MappingProxyType({}),
        host_fifo: Slot[str] = EMPTY_SLOT,
        stream_bindings: Mapping[int, str] = MappingProxyType({}),
        memory_domain: Slot[str] = EMPTY_SLOT,
        pool_bindings: Mapping[str, PoolKey] = MappingProxyType({}),
        coordinates: Mapping[str, int] = MappingProxyType({}),
    ) -> None:
        _BindingFields.__init__(
            self, occurrence=occurrence,
            geometry=MappingProxyType({key: _freeze_geometry(item) for key, item in geometry.items()}),
            values=MappingProxyType(dict(values)),
            resources=MappingProxyType(dict(resources)),
            allocations=MappingProxyType(dict(allocations)),
            state_reads=MappingProxyType(dict(state_reads)),
            conditions=MappingProxyType(dict(conditions)),
            placement=MappingProxyType({row: tuple(units) for row, units in placement.items()}),
            host_fifo=host_fifo,
            stream_bindings=MappingProxyType(dict(stream_bindings)),
            memory_domain=memory_domain,
            pool_bindings=MappingProxyType(dict(pool_bindings)),
            coordinates=MappingProxyType(dict(coordinates)),
        )

@dataclass(frozen=True, slots=True, kw_only=True)
class Submission:
    occurrence: OccurrenceKey
    start: Event
    done: Event
    ports: Mapping[str, PortBinding] = field(default_factory=empty_map)
    allocations: Mapping[str, AllocationKey] = field(default_factory=empty_map)
    selected_program_id: str = ''

@dataclass(frozen=True, slots=True, kw_only=True)
class ReaderKey:
    allocation: AllocationKey
    event: EventKey
    ordinal: int = 0

@dataclass(frozen=True, slots=True, kw_only=True)
class GrantResult:
    granted: bool
    allocations: tuple[AllocationKey, ...] = ()
    blocked_pools: tuple[PoolKey, ...] = ()
    epoch: int = 0
    reason: Slot[str] = EMPTY_SLOT

@dataclass(frozen=True, slots=True, kw_only=True)
class ReleaseResult:
    released: bool
    deferred: bool = False
    freed_by_pool: tuple[tuple[PoolKey, float], ...] = ()
    epoch: int = 0

_ByteRange = Sequence[int | float]


class LedgerError(ValueError):
    """Explicit ledger protocol violation with a stable reason token."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def normalise_ranges(
    ranges: Iterable[_ByteRange],
    *,
    extent: float = 0.0,
) -> tuple[tuple[int, int], ...]:
    """Canonical sorted disjoint half-open integer byte intervals.

    ``None``/empty means ``[0, floor(extent))``.  Adjacent and overlapping
    intervals are merged; zero-width intervals are dropped.  All bounds must
    be finite, non-negative and integral byte positions.
    """
    if extent < 0 or not math.isfinite(float(extent)):
        raise LedgerError("range_extent_invalid")
    items = tuple(ranges) if ranges else ()
    if not items:
        limit = int(math.floor(float(extent)))
        return ((0, limit),) if limit > 0 else ()
    parsed: list[tuple[int, int]] = []
    for item in items:
        try:
            lo, hi = item
        except (TypeError, ValueError):
            raise LedgerError("range_pair_invalid") from None
        for bound in (lo, hi):
            if isinstance(bound, bool) or not isinstance(bound, (int, float)):
                raise LedgerError("range_bound_invalid")
            if not math.isfinite(float(bound)) or float(bound) < 0:
                raise LedgerError("range_bound_invalid")
            if float(bound) != math.floor(float(bound)):
                raise LedgerError("range_bound_not_integral")
        start, end = int(lo), int(hi)
        if end < start:
            raise LedgerError("range_reversed")
        if end > start:
            parsed.append((start, end))
    if not parsed:
        return ()
    parsed.sort()
    merged: list[tuple[int, int]] = []
    for start, end in parsed:
        if merged and start <= merged[-1][1]:
            previous = merged[-1]
            if end > previous[1]:
                merged[-1] = (previous[0], end)
        else:
            merged.append((start, end))
    return tuple(merged)


def ranges_bytes(ranges: Iterable[tuple[int, int]]) -> int:
    return sum(int(hi) - int(lo) for lo, hi in ranges)


def union_ranges(
    ranges: Iterable[tuple[int, int]],
) -> tuple[tuple[int, int], ...]:
    return normalise_ranges(ranges)


@dataclass(slots=True)
class BackingRecord:
    """One physical backing: canonical union plus its live holders and active reader pins.

    ``segments`` is an ordered disjoint list of ``(lo, hi)``; ``holders`` maps
    an AllocationKey to its normalised ranges and ``reader_pins`` pins byte
    ranges for active reader leases (including aliases). Bytes are counted once
    per backing regardless of how many holders or readers reference the same range.
    """

    key: BackingKey
    pool: PoolKey
    holders: dict[AllocationKey, tuple[tuple[int, int], ...]] = field(
        default_factory=dict)
    reader_pins: dict[ReaderKey, tuple[tuple[int, int], ...]] = field(
        default_factory=dict)
    segments: tuple[tuple[int, int], ...] = ()
    parent: Slot[AllocationKey] = EMPTY_SLOT

    @property
    def used_bytes(self) -> int:
        return ranges_bytes(self.segments)

    def coverage(self) -> int:
        return self.used_bytes

    def contains(self, ranges: tuple[tuple[int, int], ...]) -> bool:
        return all(
            any(start >= lo and end <= hi for lo, hi in self.segments)
            for start, end in ranges
        )

    def rebuild(self) -> int:
        parts = [
            *(part for value in self.holders.values() for part in value),
            *(part for value in self.reader_pins.values() for part in value),
        ]
        before = self.used_bytes
        self.segments = union_ranges(parts)
        return self.used_bytes - before


@dataclass(slots=True)
class ReaderLease:
    key: ReaderKey
    allocation: AllocationKey
    backing: Slot[BackingKey]
    ranges: tuple[tuple[int, int], ...]
    active: bool = True


@dataclass(slots=True)
class _Grant:
    key: AllocationKey
    pool: PoolKey
    amount: float
    backing: Slot[BackingKey]
    ranges: tuple[tuple[int, int], ...]
    holder: str
    access: str
    storage: str
    acquired_generation: int
    acquire: bool
    reservation_parent: Slot[AllocationKey]
    acquired_at: EventKey
    last_use: Slot[EventKey] = EMPTY_SLOT
    last_use_done: bool = False
    pending_uses: set[EventKey] = field(default_factory=set)
    readers: set[ReaderKey] = field(default_factory=set)
    children: set[AllocationKey] = field(default_factory=set)
    children_pool_bytes: float = 0.0
    released: bool = False
    deferred: bool = False



# Canonical ledger mutable payload belongs to RuntimeState only. M implements algorithms.
@dataclass(slots=True, kw_only=True)
class CapacityDomainState:
    domain_id: str
    owner_runtime_uid: str = ""
    capacities: dict[PoolKey, float] = field(default_factory=dict)
    # Grant/backing/reader payloads may use M-private records, referenced only here.
    grants: dict[AllocationKey, _Grant] = field(default_factory=dict)
    backings: dict[BackingKey, BackingRecord] = field(default_factory=dict)
    readers: dict[ReaderKey, ReaderLease] = field(default_factory=dict)
    current: dict[PoolKey, float] = field(default_factory=dict)
    peaks: dict[PoolKey, float] = field(default_factory=dict)
    epoch: int = 0

# StateEffect and TensorValue refer to their canonical classes.
# Event is the actual new runtime Event implementation, never a second protocol wrapper.
