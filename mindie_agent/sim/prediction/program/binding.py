# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Recipe binding context, 3-ledger access/vector binding, and RecipeBook.

[Role] Provide ``RecipeContext`` (including ``bind``, ``bind_access``, and
  ``bind_vector``), ``Recipe``, ``TransferRecipe``, and shared binding helpers.
[Invariants] ``bind_access`` conserves 3-ledger byte accounting; ``bind_vector``
  lowers onto ``vec_issue`` and sub-pipes without a competing total vector row.
[Timeouts & Locks] Pure in-memory resolution; no I/O or locks.
[Side-Effect Policy] Pure recipe dispatch and binding; state mutations occur
  only on caller-supplied ``AdmissionMemoryView`` passed to ``bind_access``.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import InitVar, dataclass, field, replace
from enum import Enum
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Final,
    Literal,
    Protocol,
    Self,
    TypeAlias,
    TypedDict,
    runtime_checkable,
)

from mindie_agent.sim.ir.bindings import (
    PrimitiveBandKey,
    PrimitiveTableBinding,
    parse_dtype_code,
)
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_semantics import NormPointwiseSemantics, VectorSemantics
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, kernel_work_totals
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonValue, Slot
from mindie_agent.sim.primitives.schema import PrimitiveCell, PrimitiveTable
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import DatapathCapabilitySpec
from mindie_agent.sim.schema.hardware import NATIVE_WORK_UNITS
from mindie_agent.sim.schema.hardware_links import TransportOptions
from mindie_agent.sim.schema.json_codec import FrozenJsonMapping, FrozenJsonValue, freeze_json
from mindie_agent.sim.schema.json_wire import is_wire_null, project_json
from mindie_agent.sim.schema.operators import Work

from ..engine import Allocation
from ..ownership import unit_group
from ..runtime.contracts import JsonField, project_json_fields, snapshot_json_fields
from ..runtime.l2_residency import (
    AdmissionMemoryView,
    bind_memory_access,
    cache_policy_for_arch,
    primitive_working_set_sweep,
)
from ..runtime.memory_physics import (
    BoundAccess,
    BurstTurnRule,
    HbmBusSpec,
    MemoryAccessPattern,
)
from ..runtime.prepared_terms import (
    BoundVectorOp,
    VectorInstructionGroup,
    bind_vector_groups,
)
from .stages import KernelProgram, ParallelProgram, Program, Stage

if TYPE_CHECKING:
    from mindie_agent.sim.ir.feature_plan import CaptureSegmentKey
    from mindie_agent.sim.schema.compute_arch import ComputeArchSpec
    from mindie_agent.sim.schema.device_input import MemoryAccessBurstPenalty
    from mindie_agent.sim.schema.invocation import InvocationTiming
    from mindie_agent.sim.schema.physical_mechanisms import PhysicalMechanismSpec
    from mindie_agent.sim.schema.workload import RequestView

    from ..collectives.band_plan import BandCollectivePlan
    from ..collectives.direct_peer import DirectMeshPlan
    from ..runtime.tile_solver import LiveBufferSpec, OwnerPoolPeak
    from ..streams import StreamOwners

_MS_PER_SECOND = 1000.0
_DATACOPY_PRIMITIVE: Final = "P01_datacopy"


_MetadataValue: TypeAlias = (
    "CaptureSegmentKey | Hashable | Sequence[_MetadataValue] | Mapping[str, _MetadataValue]"
)

class _ServiceCurve(Protocol):
    @property
    def model_id(self) -> str: ...
    @property
    def resource(self) -> str: ...
    @property
    def work_unit(self) -> str: ...
    @property
    def boundary(self) -> str: ...
    @property
    def active_units(self) -> int: ...
    def to_dict(self) -> Mapping[str, _MetadataValue]: ...


class _ServiceRecorder(Protocol):
    def __call__(self, curve: _ServiceCurve, basis: str, /, *, capacity_limited: bool = False) -> None: ...


@runtime_checkable
class _HbmAlpha(Protocol):
    hbm_rw_alpha: float


_TransportSlot: TypeAlias = Slot[float | str]
_IdentityValue: TypeAlias = (
    "TransportOptions | Mapping[str, _IdentityValue] | Sequence[_IdentityValue] "
    "| JsonValue | FrozenJsonValue | None"
)
_IdentityData: TypeAlias = "_IdentityMap | _IdentitySequence | TransportOptions | JsonNull | bool | int | float | str | None"


class _TransportProjection(TypedDict):
    chunk_bytes: _TransportSlot
    hop_startup_us: float
    receive_capacity_bytes: list[list[float]]
    receive_buffer_ids: list[list[int | str]]
    receive_capacity_bytes_per_peer: _TransportSlot
    receive_buffer_id: _TransportSlot
    max_inflight_per_rank: _TransportSlot
    max_physical_chunks: _TransportSlot


_IdentityProjection: TypeAlias = (
    "_IdentityValue | _TransportProjection | Mapping[str, _IdentityProjection] | Sequence[_IdentityProjection]"
)


@dataclass(frozen=True, slots=True)
class _IdentityField:
    name: str
    value: _IdentityData


@dataclass(frozen=True, slots=True)
class _IdentityMap:
    fields: tuple[_IdentityField, ...]
    form: Literal["dict", "frozen", "readonly"] = "dict"


@dataclass(frozen=True, slots=True)
class _IdentitySequence:
    items: tuple[_IdentityData, ...]
    form: Literal["list", "tuple"]


def _snapshot_identity(value: _IdentityValue) -> _IdentityData:
    match value:
        case FrozenJsonMapping():
            return _IdentityMap(_snapshot_identity_fields(value), "frozen")
        case Mapping():
            return _IdentityMap(_snapshot_identity_fields(value), "dict" if type(value) is dict else "readonly")
        case str():
            return value
        case Sequence():
            return _IdentitySequence(
                tuple(_snapshot_identity(item) for item in value),
                "list" if type(value) is list else "tuple",
            )
        case _:
            return value


def _snapshot_identity_fields(
    values: Mapping[str, _IdentityValue],
) -> tuple[_IdentityField, ...]:
    return tuple(_IdentityField(key, _snapshot_identity(value)) for key, value in values.items())


def _project_identity(value: _IdentityData) -> _IdentityValue:
    match value:
        case _IdentityMap():
            fields = _project_identity_fields(value.fields)
            if value.form == "frozen":
                return FrozenJsonMapping({key: freeze_json(project_json(item)) for key, item in fields.items()})
            if value.form == "readonly":
                return MappingProxyType(fields)
            return fields
        case _IdentitySequence():
            items = tuple(_project_identity(item) for item in value.items)
            return list(items) if value.form == "list" else items
        case _:
            return value


def _project_identity_fields(fields: tuple[_IdentityField, ...]) -> dict[str, _IdentityValue]:
    return {row.name: _project_identity(row.value) for row in fields}


@dataclass(frozen=True, slots=True)
class _DerivedTransportIdentity:
    options: _IdentityData


@dataclass(frozen=True, slots=True)
class _StoreQueue:
    name: str
    fields: tuple[JsonField, ...]


class _RecipeInput(Enum):
    OMITTED = 0


def _burst_rule(item: BurstTurnRule | MemoryAccessBurstPenalty | Mapping[str, JsonValue | FrozenJsonValue]) -> BurstTurnRule:
    if isinstance(item, BurstTurnRule):
        return item
    if not isinstance(item, Mapping):
        item = item.to_dict()
    max_row, max_stride = item.get("max_row_bytes", JsonNull.NULL), item.get("max_stride_bytes", JsonNull.NULL)
    min_row, min_stride = item.get("min_row_bytes", 0), item.get("min_stride_bytes", 0)
    if TYPE_CHECKING:
        assert isinstance(min_row, int) and isinstance(min_stride, int)
        assert isinstance(max_row, (int, JsonNull)) and isinstance(max_stride, (int, JsonNull))
    row_limit = EMPTY_SLOT if is_wire_null(max_row) else Slot.of(int(max_row)) if isinstance(max_row, int) else EMPTY_SLOT
    stride_limit = EMPTY_SLOT if is_wire_null(max_stride) else Slot.of(int(max_stride)) if isinstance(max_stride, int) else EMPTY_SLOT
    penalty = item["penalty_bytes"]
    match item:
        case {"evidence_id": evidence_id}:
            pass
        case _:
            evidence_id = ""
    if TYPE_CHECKING:
        assert isinstance(penalty, (int, float)) and isinstance(evidence_id, str)
    return BurstTurnRule(min_row, row_limit, min_stride, stride_limit, penalty, evidence_id)


def proportional_coupled_placement(
    aic_units: Sequence[int],
    aiv_units: Sequence[int],
    aic_total: int,
    aiv_total: int,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Trim ``(aic_units, aiv_units)`` to the largest proportional AIC/AIV subset."""
    if aic_total < 1 or aiv_total < 1:
        raise ModelingError(f"proportional_totals_invalid:{aic_total}:{aiv_total}")
    aic = tuple(sorted(set(int(u) for u in aic_units)))
    aiv = tuple(sorted(set(int(u) for u in aiv_units)))
    g = math.gcd(aic_total, aiv_total)
    step_c = aic_total // g
    step_v = aiv_total // g
    groups = min(len(aic) // step_c, len(aiv) // step_v)
    if groups < 1:
        raise ModelingError(
            f"stream_proportional_subset_empty:{len(aic)}/{aic_total}:{len(aiv)}/{aiv_total}"
        )
    return aic[: groups * step_c], aiv[: groups * step_v]


def _transport_identity(value: _IdentityValue) -> _IdentityProjection:
    """Stable T09 field projection; never stringifies or drops explicit None."""
    if isinstance(value, TransportOptions):
        return {
            "chunk_bytes": value.chunk_bytes,
            "hop_startup_us": value.hop_startup_us,
            "receive_capacity_bytes": [
                [int(rank), float(amount)]
                for rank, amount in sorted(value.receive_capacity_bytes)
            ],
            "receive_buffer_ids": [
                [int(rank), str(name)]
                for rank, name in sorted(value.receive_buffer_ids)
            ],
            "receive_capacity_bytes_per_peer": value.receive_capacity_bytes_per_peer,
            "receive_buffer_id": value.receive_buffer_id,
            "max_inflight_per_rank": value.max_inflight_per_rank,
            "max_physical_chunks": value.max_physical_chunks,
        }
    if isinstance(value, dict):
        rows: Mapping[str, _IdentityValue] = value
        return {str(key): _transport_identity(item) for key, item in rows.items()}
    return value


def _stable_identity(value: _IdentityValue) -> _IdentityValue:
    """Copy service identity into JSON-shaped containers."""
    match value:
        case dict():
            rows: Mapping[str, _IdentityValue] = value
            return {str(key): _stable_identity(item) for key, item in rows.items()}
        case list() | tuple():
            entries: Sequence[_IdentityValue] = value
            return [_stable_identity(item) for item in entries]
        case float():
            if not math.isfinite(value):
                raise ValueError(f"service_identity_non_finite:{value!r}")
            return value
        case str() | int() | None:
            return value
        case _:
            raise TypeError(f"service_identity_value_not_serializable:{type(value).__name__}")


_ProgramOp: TypeAlias = LogicalOpNode | PhysicalKernelOp


@dataclass(frozen=True, slots=True)
class _RecipeContextFields:
    """Keep the positional field order of the public RecipeContext dataclass."""

    op: _ProgramOp | None
    work: Mapping[str, float]
    resource_names: Mapping[str, str]
    rates: Mapping[str, float]
    core_count: int
    minimum_ms: float = 0.0
    minimum_fields: tuple[JsonField, ...] = ()
    setup_ms: float = 0.0
    pool_names: Mapping[str, str] = field(default_factory=dict)
    resource_units: Mapping[str, int] = field(default_factory=dict)
    compute_peaks: Mapping[str, float] = field(default_factory=dict)
    pool_units: Mapping[str, int] = field(default_factory=dict)
    service_modes: Mapping[str, tuple[str, float]] = field(default_factory=dict)
    native_work: Mapping[str, float] = field(default_factory=dict)
    identity_fields: tuple[_IdentityField, ...] = ()
    record_service: _ServiceRecorder | None = None
    work_units: Mapping[str, str] = field(default_factory=lambda: dict(NATIVE_WORK_UNITS))
    service_boundary: str = "device_kernel"
    transaction_frames: Mapping[str, tuple[int, int]] = field(default_factory=dict)
    collective_plan: Callable[[], DirectMeshPlan | BandCollectivePlan] | None = None
    pool_capacities: Mapping[str, float] = field(default_factory=dict)
    record_mapping: Callable[[dict[str, JsonValue]], None] | None = None
    invocation_timing: InvocationTiming | None = None
    queue_fields: tuple[_StoreQueue, ...] = ()
    group_buffers: tuple[str, ...] = ()
    joint_service_fields: tuple[JsonField, ...] | None = None
    regime_fields: tuple[JsonField, ...] | None = None
    mac_caps: Mapping[str, float] = field(default_factory=dict)
    mac_service_fields: tuple[JsonField, ...] | None = None
    program_recipe: Recipe | None = None
    transport_data: _IdentityData = None
    transport_projection: _IdentityData | _DerivedTransportIdentity = None
    physical_mechanisms: PhysicalMechanismSpec | _HbmAlpha | None = None
    compute_arch: ComputeArchSpec | None = None
    datapath: DatapathCapabilitySpec | None = None
    stream_owners: StreamOwners | None = None
    primitive_table: PrimitiveTable | PrimitiveTableBinding | None = None
    primitive_coverage_gaps: tuple[str, ...] = ()
    physical_rate_fields: tuple[_IdentityField, ...] | None = None
    admission_memory_view: AdmissionMemoryView | None = None
    allocation_versions: Mapping[str, int] = field(default_factory=dict)
    requests: tuple[RequestView, ...] = ()
    padded_tokens: int = 0
    layout: str = ""
    service_caps: Mapping[str, float] = field(default_factory=dict)
    phase_link_work: Mapping[str, Mapping[str, float]] = field(default_factory=dict)


    minimum_provenance: InitVar[Mapping[str, JsonValue] | None] = field(default=None, kw_only=True)
    service_identity: InitVar[Mapping[str, _IdentityValue] | None] = field(default=None, kw_only=True)
    store_queues: InitVar[Mapping[str, Mapping[str, JsonValue]] | None] = field(default=None, kw_only=True)
    joint_native_service: InitVar[Mapping[str, JsonValue] | None | _RecipeInput] = field(default=_RecipeInput.OMITTED, kw_only=True)
    service_regime: InitVar[Mapping[str, JsonValue] | None | _RecipeInput] = field(default=_RecipeInput.OMITTED, kw_only=True)
    mac_service: InitVar[Mapping[str, JsonValue] | None | _RecipeInput] = field(default=_RecipeInput.OMITTED, kw_only=True)
    transport_options: InitVar[_IdentityValue | _RecipeInput] = field(default=_RecipeInput.OMITTED, kw_only=True)
    declared_physical_rates: InitVar[Mapping[str, _IdentityValue] | None | _RecipeInput] = field(default=_RecipeInput.OMITTED, kw_only=True)


class RecipeContext(_RecipeContextFields):
    __slots__ = ()

    def __init__(
        self,
        op: _ProgramOp | None,
        work: Mapping[str, float],
        resource_names: Mapping[str, str],
        rates: Mapping[str, float],
        core_count: int,
        minimum_ms: float = 0.0,
        minimum_provenance: Mapping[str, JsonValue] | None = None,
        setup_ms: float = 0.0,
        pool_names: Mapping[str, str] | None = None,
        resource_units: Mapping[str, int] | None = None,
        compute_peaks: Mapping[str, float] | None = None,
        pool_units: Mapping[str, int] | None = None,
        service_modes: Mapping[str, tuple[str, float]] | None = None,
        native_work: Mapping[str, float] | None = None,
        service_identity: Mapping[str, _IdentityValue] | None = None,
        record_service: _ServiceRecorder | None = None,
        work_units: Mapping[str, str] | None = None,
        service_boundary: str = 'device_kernel',
        transaction_frames: Mapping[str, tuple[int, int]] | None = None,
        collective_plan: Callable[[], DirectMeshPlan | BandCollectivePlan] | None = None,
        pool_capacities: Mapping[str, float] | None = None,
        record_mapping: Callable[[dict[str, JsonValue]], None] | None = None,
        invocation_timing: InvocationTiming | None = None,
        store_queues: Mapping[str, Mapping[str, JsonValue]] | None = None,
        group_buffers: tuple[str, ...] = (),
        joint_native_service: Mapping[str, JsonValue] | None | _RecipeInput = _RecipeInput.OMITTED,
        service_regime: Mapping[str, JsonValue] | None | _RecipeInput = _RecipeInput.OMITTED,
        mac_caps: Mapping[str, float] | None = None,
        mac_service: Mapping[str, JsonValue] | None | _RecipeInput = _RecipeInput.OMITTED,
        program_recipe: Recipe | None = None,
        transport_options: _IdentityValue | _RecipeInput = _RecipeInput.OMITTED,
        transport_identity: _IdentityValue | _RecipeInput = _RecipeInput.OMITTED,
        physical_mechanisms: PhysicalMechanismSpec | _HbmAlpha | None = None,
        compute_arch: ComputeArchSpec | None = None,
        datapath: DatapathCapabilitySpec | None = None,
        stream_owners: StreamOwners | None = None,
        primitive_table: PrimitiveTable | PrimitiveTableBinding | None = None,
        primitive_coverage_gaps: tuple[str, ...] = (),
        declared_physical_rates: Mapping[str, _IdentityValue] | None | _RecipeInput = _RecipeInput.OMITTED,
        admission_memory_view: AdmissionMemoryView | None = None,
        allocation_versions: Mapping[str, int] | None = None,
        requests: tuple[RequestView, ...] = (),
        padded_tokens: int = 0,
        layout: str = '',
        service_caps: Mapping[str, float] | None = None,
        phase_link_work: Mapping[str, Mapping[str, float]] | None = None,
        *,
        minimum_fields: tuple[JsonField, ...] = (),
        identity_fields: tuple[_IdentityField, ...] = (),
        queue_fields: tuple[_StoreQueue, ...] = (),
        joint_service_fields: tuple[JsonField, ...] | None = None,
        regime_fields: tuple[JsonField, ...] | None = None,
        mac_service_fields: tuple[JsonField, ...] | None = None,
        transport_data: _IdentityData = None,
        transport_projection: _IdentityData | _DerivedTransportIdentity = None,
        physical_rate_fields: tuple[_IdentityField, ...] | None = None,
    ) -> None:
        if minimum_provenance is not None:
            minimum_fields = snapshot_json_fields(minimum_provenance)
        if store_queues is not None:
            queue_fields = tuple(_StoreQueue(name, snapshot_json_fields(values)) for name, values in store_queues.items())
        if joint_native_service is not _RecipeInput.OMITTED:
            joint_service_fields = None if joint_native_service is None else snapshot_json_fields(joint_native_service)
        if service_regime is not _RecipeInput.OMITTED:
            regime_fields = None if service_regime is None else snapshot_json_fields(service_regime)
        if mac_service is not _RecipeInput.OMITTED:
            mac_service_fields = None if mac_service is None else snapshot_json_fields(mac_service)
        if transport_identity is not _RecipeInput.OMITTED:
            transport_projection = _snapshot_identity(transport_identity)
        if declared_physical_rates is not _RecipeInput.OMITTED:
            physical_rate_fields = None if declared_physical_rates is None else _snapshot_identity_fields(declared_physical_rates)
        identity = _project_identity_fields(identity_fields) if service_identity is None else dict(service_identity)
        declared_transport = identity.pop("transport_options", None)
        if transport_options is _RecipeInput.OMITTED:
            transport_options = _project_identity(transport_data)
        if transport_options is None:
            transport_options = declared_transport
        _RecipeContextFields.__init__(
            self, op, work, resource_names, rates, core_count, minimum_ms, minimum_fields, setup_ms,
            {} if pool_names is None else pool_names, {} if resource_units is None else resource_units,
            {} if compute_peaks is None else compute_peaks, {} if pool_units is None else pool_units,
            {} if service_modes is None else service_modes, {} if native_work is None else native_work,
            _snapshot_identity_fields(identity), record_service,
            dict(NATIVE_WORK_UNITS) if work_units is None else work_units, service_boundary,
            {} if transaction_frames is None else transaction_frames, collective_plan,
            {} if pool_capacities is None else pool_capacities, record_mapping, invocation_timing,
            queue_fields, group_buffers, joint_service_fields, regime_fields,
            {} if mac_caps is None else mac_caps, mac_service_fields, program_recipe,
            _snapshot_identity(transport_options), transport_projection, physical_mechanisms,
            compute_arch, datapath, stream_owners, primitive_table, primitive_coverage_gaps,
            physical_rate_fields, admission_memory_view,
            {} if allocation_versions is None else allocation_versions, requests, padded_tokens, layout,
            {} if service_caps is None else service_caps, {} if phase_link_work is None else phase_link_work,
        )

    @property
    def minimum_provenance(self) -> Mapping[str, JsonValue]:
        return project_json_fields(self.minimum_fields)

    @property
    def service_identity(self) -> Mapping[str, _IdentityValue]:
        return _project_identity_fields(self.identity_fields)

    @property
    def store_queues(self) -> Mapping[str, Mapping[str, JsonValue]]:
        return {queue.name: project_json_fields(queue.fields) for queue in self.queue_fields}

    @property
    def joint_native_service(self) -> Mapping[str, JsonValue] | None:
        return None if self.joint_service_fields is None else project_json_fields(self.joint_service_fields)

    @property
    def service_regime(self) -> Mapping[str, JsonValue] | None:
        return None if self.regime_fields is None else project_json_fields(self.regime_fields)

    @property
    def mac_service(self) -> Mapping[str, JsonValue] | None:
        return None if self.mac_service_fields is None else project_json_fields(self.mac_service_fields)

    @property
    def transport_options(self) -> _IdentityValue:
        return _project_identity(self.transport_data)

    @property
    def transport_identity(self) -> _IdentityProjection:
        projection = self.transport_projection
        if isinstance(projection, _DerivedTransportIdentity):
            return _transport_identity(_project_identity(projection.options))
        return _project_identity(projection)

    @property
    def declared_physical_rates(self) -> Mapping[str, _IdentityValue] | None:
        return None if self.physical_rate_fields is None else _project_identity_fields(self.physical_rate_fields)

    def stage_caps_for(
        self,
        demand: Mapping[str, float],
        *,
        share: Mapping[str, float] | None = None,
    ) -> dict[str, float]:
        """Return declared sustainable rate ceilings for active physical resources."""
        if not self.service_caps or not demand:
            return {}
        caps: dict[str, float] = {}
        for name, ceiling in self.service_caps.items():
            if float(demand.get(name, 0.0)) <= 0.0:
                continue
            rate = float(ceiling)
            if rate <= 0.0:
                continue
            factor = float(share[name]) if (share is not None and name in share) else 1.0
            if factor > 0.0:
                caps[name] = rate * factor
        return caps

    def wave_count(self, tiles: int, *, kind: str = "aic") -> int:
        """Return ``ceil(tiles / active_cores)`` under this stream's core budget."""
        if tiles <= 0:
            return 0
        active = self.effective_aic_cores if kind == "aic" else self.effective_aiv_cores
        if active <= 0:
            raise ModelingError(f"stream_zero_{kind}_budget:wave_count")
        return (int(tiles) + active - 1) // active

    def for_phase(
        self, work: Work, *, kernel: str, dtype: str | None = None,
        layout: str | None = None, axes: _IdentityValue = None,
    ) -> Self:
        """Bind explicitly identified phase work without repeating kernel setup."""
        current = self.op
        if current is None:
            raise ModelingError("for_phase_requires_operator")
        identity = {**self.service_identity, "kernel": kernel}
        if isinstance(current, LogicalOpNode):
            lowering = replace(current.execution.lowering, kernel=Slot.of(SymbolName(kernel)))
            outputs = (
                tuple(replace(spec, dtype=parse_dtype_code(dtype)) for spec in current.logical_outputs)
                if (dtype is not None and current.logical_outputs) else current.logical_outputs
            )
            attrs = (
                replace(current.logical_attrs, view=Slot.of(True))
                if (layout is not None and layout.strip().lower() == "strided") else current.logical_attrs
            )
            op: _ProgramOp = replace(
                current, logical_outputs=outputs, logical_attrs=attrs,
                execution=replace(current.execution, lowering=lowering),
            )
        else:
            abi = replace(current.abi_binding, implementation_id=kernel)
            phys_outputs = (
                tuple(replace(out, dtype=parse_dtype_code(dtype)) for out in current.outputs)
                if (dtype is not None and current.outputs) else current.outputs
            )
            op = replace(current, abi_binding=abi, outputs=phys_outputs)
        if dtype is not None:
            identity["dtype"] = dtype
        if layout is not None:
            identity["layout"] = layout
        if axes is not None:
            identity["axes"] = axes
        transport = self.transport_options
        if transport is None:
            transport = identity.get("transport_options")
        identity.pop("transport_options", None)
        transport_projection = (
            _DerivedTransportIdentity(_snapshot_identity(transport)) if transport is not None else None
        )
        wire_identity = {key: _stable_identity(value) for key, value in identity.items()}
        native = {**work.resources, "cube": sum(work.matrix.values())}
        return replace(
            self, op=op, work=self.bind(work),
            native_work={role: amount for role, amount in native.items() if amount},
            setup_ms=0, minimum_ms=0, service_identity=wire_identity,
            transport_options=transport, transport_projection=transport_projection,
            service_boundary="resource_phase", invocation_timing=None,
        )

    def physical_role(self, role: str) -> str:
        return self.service_modes.get(role, (role, 0.0))[0]

    def service_rate(self, role: str) -> float | None:
        """Return the declared physical service rate for a named service mode."""
        rate = self.service_modes.get(role, (role, math.nan))[1]
        return None if math.isnan(rate) else float(rate)

    def placement(self, role: str, units: Iterable[int]) -> dict[str, tuple[int, ...]]:
        return {self.resource_names[self.physical_role(role)]: tuple(units)}

    def allocate(self, name: str, pool: str, size: float, units: Iterable[int]) -> Allocation:
        return Allocation(name, self.pool_names[pool], size, tuple(units))

    def owned(self, owner: int, owners: int, roles: Iterable[str]) -> dict[str, tuple[int, ...]]:
        res_names = self.resource_names
        res_units = self.resource_units
        core_count = self.core_count
        return {
            res_names[role]: unit_group(owner, owners, res_units.get(role, core_count))
            for role in {self.physical_role(role) for role in roles} if role in res_names
        }

    def read_pipe(self, *, aiv: bool | None = None) -> str:
        """Declared operand-read pipe for this op's consumer owner."""
        from ..ownership import read_role
        names = self.resource_names
        if not {"mte2_aic", "mte2_aiv"}.intersection(names):
            return "mte2"
        op = self.op
        match op:
            case LogicalOpNode():
                declared = op.execution.memory.read_pipe.text_or("")
                if declared in {"aic", "aiv"}:
                    return read_role(names, aiv=0 if declared == "aiv" else None)
            case _:
                pass
        if aiv is None:
            cube = float(self.native_work["cube"]) if "cube" in self.native_work else 0.0
            vec = float(self.native_work["vector"]) if "vector" in self.native_work else 0.0
            if cube > 0.0 or vec > 0.0:
                aiv = cube <= 0.0 and vec > 0.0
            else:
                match op:
                    case PhysicalKernelOp():
                        aic_ops, aiv_ops = kernel_work_totals(op)
                        aiv = aic_ops <= 0 and aiv_ops > 0
                    case LogicalOpNode():
                        core = op.execution.lowering.execution_core.text_or("")
                        if core in {"aic", "aiv"}:
                            aiv = core == "aiv"
                        elif op.execution.lowering.program_kind == Slot.of("matmul") or op.logical_attrs.matrix_geometry.present:
                            aiv = False
                        else:
                            aiv = op.semantics.present and isinstance(op.semantics.value, (VectorSemantics, NormPointwiseSemantics))
                    case None:
                        aiv = False
        return read_role(names, aiv=0 if aiv else None)

    def _op_family(self) -> str:
        match self.op:
            case LogicalOpNode() as op:
                sem_family = op.execution.lowering.semantic_family
                return sem_family.value.value if sem_family.present else op.semantic_kind
            case PhysicalKernelOp() as op:
                return op.family
            case None:
                return ""

    def _op_binding_label(self) -> str:
        match self.op:
            case PhysicalKernelOp() as op:
                abi = op.abi_binding
                return abi.implementation_id or abi.abi_id or abi.aclnn_symbol
            case LogicalOpNode() as op:
                lowering = op.execution.lowering
                if lowering.kernel.present:
                    return lowering.kernel.value.value
                if lowering.implementation.present:
                    return lowering.implementation.value
                if lowering.native_kind.present:
                    return lowering.native_kind.value.value
                if lowering.aclnn_symbol.present:
                    return lowering.aclnn_symbol.value.value
                return ""
            case None:
                return ""

    def _op_stream(self) -> str:
        match self.op:
            case LogicalOpNode() as op:
                return op.stream
            case PhysicalKernelOp() as op:
                return f"s{op.stream_id}" if op.stream_id else ""
            case None:
                return ""

    def bind(self, work: Work) -> dict[str, float]:
        """Resolve typed stage work onto shared physical resources, in ms units."""
        demand: dict[str, float] = {}
        for dtype, flops in work.matrix.items():
            if not flops:
                continue
            try:
                peak = self.compute_peaks[dtype]
            except KeyError:
                raise ModelingError(f"compute_precision_rate_required:{dtype}") from None
            name = self.resource_names["cube"]
            demand[name] = demand.get(name, 0) + _MS_PER_SECOND * flops / peak
        matrix_consumer = any(float(value) > 0.0 for value in work.matrix.values())
        for role, amount in work.resources.items():
            if not amount:
                continue
            resource, rate = self.service_modes.get(role, (role, math.nan))
            if not math.isnan(rate):
                name = self.resource_names[resource]
                amount *= self.rates[name] * _MS_PER_SECOND / rate
                role = resource
            if role == "mte2" and role not in self.resource_names:
                if not {"mte2_aic", "mte2_aiv"}.intersection(self.resource_names):
                    continue
                role = self.read_pipe(aiv=False if matrix_consumer else None)
            if role == "mte3" and role not in self.resource_names:
                continue
            if role not in self.resource_names:
                raise ModelingError(
                    f"physical_resource_rate_missing:{role}:"
                    f"{self._op_family()}:"
                    f"{self._op_binding_label()}"
                )
            name = self.resource_names[role]
            demand[name] = demand.get(name, 0) + amount
        return demand

    @property
    def effective_aic_cores(self) -> int:
        if self.stream_owners is not None:
            return int(self.stream_owners.aic_limit)
        if self.datapath is not None:
            return int(self.datapath.aic_count)
        return int(self.core_count)

    def _units_for(self, role: str, physical: str, default: int) -> int:
        if physical in self.resource_units:
            return max(1, int(self.resource_units[physical]))
        if role in self.resource_units:
            return max(1, int(self.resource_units[role]))
        if role.startswith("mte2") and "mte2" in self.resource_units:
            return max(1, int(self.resource_units["mte2"]))
        return max(1, int(default))

    @property
    def effective_aiv_cores(self) -> int:
        if self.stream_owners is not None:
            return int(self.stream_owners.aiv_limit)
        if self.datapath is not None:
            return int(self.datapath.aiv_count)
        return self._units_for("vector", self.resource_names.get("vector", "vector"), self.core_count)

    def bind_coupled_stream_placement(
        self, aic_role: str = "cube", aiv_role: str = "vector",
    ) -> dict[str, tuple[int, ...]]:
        """Bind largest proportional AIC/AIV subset from active ``stream_owners``."""
        owners = self.stream_owners
        if owners is None or owners.isolation != "disjoint":
            return {}
        aic_name = self.resource_names.get(aic_role, aic_role)
        aiv_name = self.resource_names.get(aiv_role, aiv_role)
        aic_sub, aiv_sub = proportional_coupled_placement(
            owners.aic, owners.aiv,
            self._units_for(aic_role, aic_name, self.core_count),
            self._units_for(aiv_role, aiv_name, self.core_count),
        )
        return {aic_name: aic_sub, aiv_name: aiv_sub}

    def stream_owner_units(self, role: str, *, buffer_pool: bool = False) -> tuple[int, ...]:
        """Return physical core IDs owned by the active stream for ``role``."""
        owners = self.stream_owners
        if owners is None:
            return ()
        return owners.pool_for_role(role, datapath=self.datapath, buffer_pool=buffer_pool)

    def stream_aic_aiv_pairs(
        self, *, require_full_pair: bool = False,
    ) -> tuple[tuple[int, tuple[int, ...]], ...]:
        """Resolve physical ``(aic, paired_aivs)`` groups from ``datapath.aic_aiv_pairs``."""
        if self.datapath is None:
            return ()
        from ..streams import resolve_aic_aiv_pairs

        return resolve_aic_aiv_pairs(
            self.datapath, self.stream_owners, require_full_pair=require_full_pair,
        )

    def validate_stage_placement(
        self, stage: Stage, *, stream_owners: StreamOwners | None = None, require_placement: bool = True,
    ) -> None:
        """Validate post-binding per-owner placement and private buffer units on one ``Stage``."""
        from ..streams import MAIN_STREAM, validate_stage_owners

        validate_stage_owners(
            stage, self.datapath, resource_names=self.resource_names, resource_units=self.resource_units,
            owners=self.stream_owners if stream_owners is None else stream_owners,
            stream_id=self._op_stream() or MAIN_STREAM, pool_names=self.pool_names,
            pool_units=self.pool_units, require_placement=require_placement,
        )

    def validate_program_placement(
        self, program: Program, *, stream_owners: StreamOwners | None = None, require_placement: bool = True,
    ) -> None:
        """Validate post-binding per-owner placements and grant/release pairs on a ``Program``."""
        from ..streams import MAIN_STREAM, validate_program_owners

        validate_program_owners(
            program, self.datapath, resource_names=self.resource_names, resource_units=self.resource_units,
            owners=self.stream_owners if stream_owners is None else stream_owners,
            stream_id=self._op_stream() or MAIN_STREAM, pool_names=self.pool_names,
            pool_units=self.pool_units, require_placement=require_placement,
        )

    def check_live_buffers(
        self, buffers: Sequence[LiveBufferSpec], *, family: str = "", uses_simt: bool = False,
        fused: bool = False, kernel_abi: str = "", simt_ub_carveout_bytes: int = 0,
    ) -> tuple[OwnerPoolPeak, ...]:
        """Verify live on-chip/L2 buffer peaks via ``tile_solver.check_live_buffers``."""
        from ..runtime.tile_solver import check_live_buffers

        return check_live_buffers(
            buffers, self, family=family or str(self._op_family() or "buffers"),
            uses_simt=uses_simt, fused=fused, kernel_abi=kernel_abi,
            simt_ub_carveout_bytes=simt_ub_carveout_bytes,
        )

    @property
    def logical_op(self) -> LogicalOpNode | None:
        return self.op if isinstance(self.op, LogicalOpNode) else None

    @property
    def physical_op(self) -> PhysicalKernelOp | None:
        return self.op if isinstance(self.op, PhysicalKernelOp) else None

    @property
    def template_datapath(self) -> DatapathCapabilitySpec | None:
        return self.datapath if isinstance(self.datapath, DatapathCapabilitySpec) else None

    def with_service_modes(self, modes: Mapping[str, tuple[str, float]]) -> Self:
        return replace(self, service_modes=modes)

    @property
    def primitive_sku(self) -> str:
        table = self.primitive_table
        if isinstance(table, PrimitiveTableBinding):
            return table.sku_id
        return table.sku if table is not None else ""

    def working_set_sweep(self) -> Mapping[int | str, float]:
        table = self.primitive_table
        return primitive_working_set_sweep(Slot.of(table)) if isinstance(table, PrimitiveTable) else {}

    def copy_rates(self, pipe: str, count: int, nominal: float) -> tuple[float, float]:
        primitive = self._datacopy_cell()
        return (
            self._copy_rate(pipe, "hit", count, nominal, primitive),
            self._copy_rate(pipe, "miss", count, nominal, primitive),
        )

    def _datacopy_cell(self) -> PrimitiveCell | None:
        table = self.primitive_table
        if table is None or isinstance(table, PrimitiveTableBinding):
            return None
        return table.cell(_DATACOPY_PRIMITIVE)

    def _copy_rate(self, pipe: str, phase: str, count: int, nominal: float, primitive: PrimitiveCell | None) -> float:
        measured = None
        metric = f"{pipe}_{phase}_bytes_per_s_per_core"
        if primitive is not None and primitive.supported:
            band = primitive.metrics.get(metric)
            if band is not None and band.p50.present:
                measured = band.p50.value
        elif isinstance(self.primitive_table, PrimitiveTableBinding):
            lookup = self.primitive_table.lookup_band(PrimitiveBandKey(_DATACOPY_PRIMITIVE, metric))
            if lookup.found:
                measured = lookup.value
        if measured is not None and measured > 0:
            return float(measured) / _MS_PER_SECOND
        mode = f"{pipe}_{'l2' if phase == 'hit' else 'dram'}"
        rate = self.service_rate(mode)
        return nominal if rate is None else rate / count / _MS_PER_SECOND

    def bind_access(
        self,
        pattern: MemoryAccessPattern,
        state: AdmissionMemoryView | None = None,
        *,
        hbm_bus: HbmBusSpec | None = None,
        burst_rules: Sequence[BurstTurnRule] | None = None,
        copy_hit_bytes_per_ms: float | None = None,
        copy_miss_bytes_per_ms: float | None = None,
        l2_bytes_per_ms: float | None = None,
        commit: bool = False,
    ) -> BoundAccess:
        """Bind a ``MemoryAccessPattern`` into exact 3-ledger byte accounting and row terms."""
        pipe_role: str = pattern.pipe
        if pipe_role not in self.resource_names and pipe_role.startswith("mte2"):
            pipe_role = "mte2"
        if pipe_role not in self.resource_names:
            raise ModelingError(f"bind_access_pipe_missing:{pattern.pipe}")
        pipe_row = self.resource_names[pipe_role]
        pipe_units = self._units_for(pattern.pipe, pipe_row, self._units_for(pipe_role, pipe_row, 1))
        pipe_rate = float(self.rates[pipe_row]) / float(pipe_units)
        primitive = self._datacopy_cell()
        hit_rate = (self._copy_rate(pattern.pipe, "hit", pipe_units, pipe_rate, primitive)
                    if copy_hit_bytes_per_ms is None else float(copy_hit_bytes_per_ms))
        miss_rate = (self._copy_rate(pattern.pipe, "miss", pipe_units, pipe_rate, primitive)
                     if copy_miss_bytes_per_ms is None else float(copy_miss_bytes_per_ms))
        memory = (memory_access_entry.value if (memory_access_entry := self.datapath.memory_access).present else None) if self.datapath is not None else None
        if burst_rules is None:
            rules = memory.burst_turn_penalty if memory is not None else ()
            if not rules and primitive is not None and primitive.supported:
                declared_rules = primitive.parameters.get("burst_turn_penalty", ())
                if TYPE_CHECKING:
                    assert isinstance(declared_rules, tuple)
                decoded: list[BurstTurnRule] = []
                for row in declared_rules:
                    if TYPE_CHECKING:
                        assert isinstance(row, Mapping)
                    decoded.append(_burst_rule(row))
                burst_rules = tuple(decoded)
            else:
                burst_rules = tuple(_burst_rule(item) for item in rules)
        arch = self.datapath.arch_id if self.datapath is not None else "generic"
        if arch != "generic":
            cache_policy_for_arch(arch, pattern.cache_policy)
        l2_row = self.resource_names.get("l2", "l2")
        l2_rate = (
            float(l2_bytes_per_ms) if l2_bytes_per_ms is not None
            else (float(self.rates[l2_row]) if l2_row in self.rates else hit_rate)
        )
        bus = hbm_bus
        if bus is None:
            if "hbm" not in self.resource_names:
                raise ModelingError("bind_access_hbm_rate_missing")
            hbm_name = self.resource_names["hbm"]
            hbm_rate = float(self.rates[hbm_name])
            mechanisms = self.physical_mechanisms
            alpha: float | None = mechanisms.hbm_rw_alpha if isinstance(mechanisms, _HbmAlpha) else None
            if alpha is None:
                alpha = self.datapath.hbm_rw_alpha if self.datapath is not None else 0.0
                if not alpha and primitive is not None and primitive.supported:
                    band = primitive.metrics.get("hbm_rw_alpha")
                    alpha = band.p50.value_or(alpha) if band is not None else alpha
            bus = HbmBusSpec(
                die=pattern.die, read_bytes_per_ms=hbm_rate, write_bytes_per_ms=hbm_rate,
                alpha_rw=float(alpha or 0.0), row_r=f"{hbm_name}:r", row_w=f"{hbm_name}:w",
                ctr_r=f"{hbm_name}:ctr_r", ctr_w=f"{hbm_name}:ctr_w",
            )
        if memory is not None and not bus.memory_access.present:
            bus = replace(bus, memory_access=Slot.of(memory))
        return bind_memory_access(
            pattern, state=Slot.of(state) if state is not None else EMPTY_SLOT, hbm_bus=bus,
            copy_hit_bytes_per_ms=hit_rate, copy_miss_bytes_per_ms=miss_rate, l2_bytes_per_ms=l2_rate,
            nominal_pipe_bytes_per_ms=Slot.of(pipe_rate), pipe_row_id=pipe_row, l2_row_id=l2_row,
            burst_rules=burst_rules, commit=commit,
        )

    def bind_vector(
        self, groups: Sequence[VectorInstructionGroup], *, clock_hz: float | None = None, target_eff: float = 1.0,
    ) -> BoundVectorOp:
        """Lower typed AIV instruction groups onto ``vec_issue`` and sub-pipes."""
        issue_name = self.resource_names.get("vec_issue", "vec_issue")
        if issue_name not in self.rates:
            raise ModelingError("bind_vector_issue_rate_missing")
        pipe_rates: dict[str, float] = {}
        res_map: dict[str, str] = {"vec_issue": issue_name}
        for pipe in ("vec_alu", "vec_sfu", "vec_reduce"):
            rname = self.resource_names.get(pipe, pipe)
            if rname in self.rates:
                pipe_rates[pipe] = float(self.rates[rname])
                res_map[pipe] = rname
        raw_clock = clock_hz
        if raw_clock is None and self.compute_arch is not None and self.compute_arch.clock_hz.present:
            raw_clock = self.compute_arch.clock_hz.value
        if raw_clock is None and self.datapath is not None and self.datapath.clock_hz.present:
            raw_clock = self.datapath.clock_hz.value
        if raw_clock is None or isinstance(raw_clock, bool):
            raise ModelingError("bind_vector_clock_hz_missing")
        resolved_clock = float(raw_clock)
        if not math.isfinite(resolved_clock) or resolved_clock <= 0.0:
            raise ModelingError("bind_vector_clock_hz_missing")
        return bind_vector_groups(
            groups, issue_rate_per_ms=float(self.rates[issue_name]), pipe_rates_per_ms=pipe_rates,
            clock_hz=resolved_clock, target_eff=target_eff, resource_names=res_map,
        )


class Recipe(Protocol):
    def lower(self, context: RecipeContext) -> Program: ...


@dataclass(frozen=True)
class TransferRecipe:
    """Per-path transactions with slots held through post-service response."""

    transaction_bytes: int | None = None
    outstanding: int | None = None
    response_ms: float = 0.0

    def lower(self, context: RecipeContext) -> KernelProgram:
        from ..runtime.credit_transfer import FiniteTransfer
        paths = []
        for resource, amount in context.work.items():
            frame = context.transaction_frames.get(resource)
            if frame is not None:
                payload, wire = frame
                if self.transaction_bytes is not None and self.transaction_bytes != payload:
                    raise ModelingError(f"transfer_granule_conflicts_with_link:{resource}")
                granule = wire
            else:
                granule = self.transaction_bytes if self.transaction_bytes is not None else 1
            paths.append(
                FiniteTransfer(
                    {resource: amount}, granule,
                    Slot.of(self.outstanding) if self.outstanding is not None else EMPTY_SLOT,
                    self.response_ms,
                )
            )
        return KernelProgram((
            Stage("setup", latency=context.setup_ms),
            Stage("transactions", after=("setup",), program=Slot.of(ParallelProgram(tuple(paths)))),
        ), minimum_ms=context.minimum_ms)
