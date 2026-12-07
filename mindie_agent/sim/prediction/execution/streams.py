# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Metadata normalization, cache keys, and N-stream owner/FIFO helpers.

[Role]
  Provide canonical layer-normalized operator metadata keys, bounded metadata
  diffs/patches, rank-token normalization, and N-stream (``N >= 1``) stream
  owner application helpers for ``mindie_sim.prediction.execution``.

[Invariants]
  * Metadata caches are strictly bounded by ``META_CACHE_LIMIT`` /
    ``NO_REV_OPS_CACHE_LIMIT`` and cache only immutable structural projections,
    never simulated durations or served counts.
  * Stream helpers impose no fixed two-stream ceiling and preserve per-stream
    ordering across arbitrary ``N >= 1`` declared stream identifiers.

[Timeouts & Locks]
  Bounded in-memory dictionary lookups and structural projections; no I/O.

[Side-Effect Policy]
  Maintains bounded process-local structural key caches only.
"""
from __future__ import annotations

from collections.abc import Callable, Hashable, Iterator, Mapping
from dataclasses import dataclass
from fractions import Fraction
from operator import itemgetter
from typing import TYPE_CHECKING, Protocol, TypeAlias, TypedDict, TypeGuard, TypeVar, Unpack

from mindie_agent.core.memo_scope import ScopedMemo
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import DatapathCapabilitySpec
from mindie_agent.sim.schema.operators import OpSpec

from ..collectives.band_plan import BandCollectivePlan
from ..collectives.direct_peer import DirectMeshPlan
from ..collectives.topology_program import MESH_ALGORITHM, lower_topology_collective
from ..physical_recipe_base import build_plan
from ..program.binding import _MetadataValue as _MetadataValue
from ..program.binding import _ServiceCurve as _ServiceCurve

if TYPE_CHECKING:
    from mindie_agent.sim.ir.bindings import PrimitiveTableBinding
    from mindie_agent.sim.primitives.schema import PrimitiveTable
    from mindie_agent.sim.schema.case import Case
    from mindie_agent.sim.schema.hardware import Device, FrozenHardwareView
    from mindie_agent.sim.schema.json_wire import JsonObject

    from ..mechanism import Geometry, OperatorPlan
    from ..network.cost import CostLedger, CostModel, OpCost, _RegimeOptions
    from ..program.binding import RecipeContext
    from ..program.primitives import PrimitiveKey, PrimitiveStore, PrimitiveTiming
    from ..program.stages import NativeProgram
    from ..runtime.contracts import Event
    from ..runtime.engine_types import Resource
    from ..runtime.stage import Program, ProgramRuntime
    from ..streams import StreamOwners

# The graph expansion API also supplies external wire annotations here.
_Metadata: TypeAlias = tuple[tuple[str, _MetadataValue], ...] | Mapping[str, _MetadataValue]
class _PrimitiveLookup(TypedDict):
    key: PrimitiveKey
    timing: PrimitiveTiming | None


class _NativeExecution(Protocol):
    @property
    def execution(self) -> Mapping[str, _MetadataValue] | None: ...


META_CACHE_LIMIT = 512
NO_REV_OPS_CACHE_LIMIT = 16
DEFAULT_STREAM_ID = "main"

_SCAN_REBIND_KEYS = frozenset({
    "state_accesses", "memory_accesses", "memory_bindings", "memory_binding",
})
_SCAN_MEM_BIND_KEYS = frozenset({"memory_bindings", "memory_binding"})

_META_KEY_CACHE: ScopedMemo[int, tuple[_Metadata, tuple[Hashable, ...]]] = ScopedMemo()
_META_SCAN_CACHE: ScopedMemo[int, tuple[_Metadata, bool, bool, bool]] = ScopedMemo()
_NO_REV_OPS_CACHE: ScopedMemo[int, tuple[OpSpec, ...]] = ScopedMemo()
_DEVICE_UNITS_CACHE: ScopedMemo[int, tuple[Device, Hashable]] = ScopedMemo()


def clear_stream_caches() -> None:
    """Release bounded structural metadata caches between independent sweep candidates."""
    device_units = _DEVICE_UNITS_CACHE.table()
    metadata_keys = _META_KEY_CACHE.table()
    metadata_scans = _META_SCAN_CACHE.table()
    no_reverse_ops = _NO_REV_OPS_CACHE.table()
    for cache in (
        metadata_keys,
        metadata_scans, no_reverse_ops, device_units,
    ):
        cache.clear()


def _is_metadata_tuple(value: _MetadataValue) -> TypeGuard[tuple[_MetadataValue, ...]]:
    return isinstance(value, tuple)


def _is_metadata_list(value: _MetadataValue) -> TypeGuard[list[_MetadataValue]]:
    return isinstance(value, list)


def _is_metadata_set(value: _MetadataValue) -> TypeGuard[set[Hashable] | frozenset[Hashable]]:
    return isinstance(value, (set, frozenset))


def _is_metadata_mapping(value: _MetadataValue) -> TypeGuard[Mapping[str, _MetadataValue]]:
    return isinstance(value, Mapping)


def _freeze_key(value: _MetadataValue) -> Hashable:
    if isinstance(value, (str, int, float, bool, bytes, type(None))):
        return value
    if _is_metadata_tuple(value):
        return tuple(_freeze_key(item) for item in value)
    if _is_metadata_list(value):
        return ("__list__", tuple(_freeze_key(item) for item in value))
    if _is_metadata_set(value):
        return ("__set__", tuple(sorted((_freeze_key(item) for item in value), key=repr)))
    if _is_metadata_mapping(value):
        return ("__map__", tuple(sorted(
            ((str(k), _freeze_key(v)) for k, v in value.items()),
            key=itemgetter(0),
        )))
    try:
        hash(value)
        return value
    except TypeError:
        return ("__repr__", type(value), repr(value))


def _has_reverse_collective(declared: Mapping[str, _MetadataValue]) -> bool:
    return bool(declared.get("reverse_of_collective"))


def meta_scan_flags(metadata: _Metadata) -> tuple[bool, bool, bool]:
    """Return cached ``(has_rebind_keys, has_reverse_of_collective, has_mem_bind_keys)``."""
    metadata_scans = _META_SCAN_CACHE.table()
    if not metadata:
        return False, False, False
    hit = metadata_scans.get(id(metadata))
    if hit is not None and hit[0] is metadata:
        return hit[1], hit[2], hit[3]
    if isinstance(metadata, Mapping):
        has_reb = any(k in _SCAN_REBIND_KEYS for k in metadata)
        has_rev = _has_reverse_collective(metadata)
        has_mb = any(k in _SCAN_MEM_BIND_KEYS for k in metadata)
    else:
        has_reb = False
        has_rev = False
        has_mb = False
        for k, v in metadata:
            if not has_reb and k in _SCAN_REBIND_KEYS:
                has_reb = True
            if not has_mb and k in _SCAN_MEM_BIND_KEYS:
                has_mb = True
            if k == "reverse_of_collective" and v:
                has_rev = True
    if len(metadata_scans) >= META_CACHE_LIMIT:
        metadata_scans.clear()
    metadata_scans[id(metadata)] = (metadata, has_reb, has_rev, has_mb)
    return has_reb, has_rev, has_mb


def mark_no_rev_collective(ops: tuple[OpSpec, ...]) -> None:
    no_reverse_ops = _NO_REV_OPS_CACHE.table()
    if len(no_reverse_ops) >= NO_REV_OPS_CACHE_LIMIT:
        no_reverse_ops.clear()
    no_reverse_ops[id(ops)] = ops


def seed_meta_id_key(metadata: _Metadata, key: tuple[Hashable, ...]) -> None:
    metadata_keys = _META_KEY_CACHE.table()
    if len(metadata_keys) >= META_CACHE_LIMIT:
        metadata_keys.clear()
    metadata_keys[id(metadata)] = (metadata, key)


def inherit_meta_id_key(old_meta: _Metadata, new_meta: _Metadata) -> None:
    metadata_keys = _META_KEY_CACHE.table()
    hit = metadata_keys.get(id(old_meta))
    if hit is not None and hit[0] is old_meta:
        if len(metadata_keys) >= META_CACHE_LIMIT:
            metadata_keys.clear()
        metadata_keys[id(new_meta)] = (new_meta, hit[1])


def op_meta_key_from_metadata(metadata: _Metadata) -> tuple[Hashable, ...]:
    """Layer-zero canonical projection of one immutable metadata declaration."""
    metadata_keys = _META_KEY_CACHE.table()
    from ..program.physical_key import operator_metadata_key
    hit = metadata_keys.get(id(metadata))
    if hit is not None and hit[0] is metadata:
        return hit[1]
    key: tuple[Hashable, ...] = operator_metadata_key(metadata, 0, 0)
    seed_meta_id_key(metadata, key)
    return key


def _op_meta_key(op: OpSpec) -> tuple[Hashable, ...]:
    """Canonical occurrence-relative projection of one operator's metadata."""
    from ..program.physical_key import operator_contract_key
    return operator_contract_key(op)


def _rank_token(context: RecipeContext) -> str | None:
    """Replica marker embedded in physical resource names, such as ``@r3``."""
    for name in context.resource_names.values():
        start = name.find("@r")
        if start < 0:
            continue
        end = start + 2
        while end < len(name) and name[end].isdigit():
            end += 1
        if end > start + 2:
            return name[start:end]
    return None


_NATIVE_BASIS_FLOAT_TOL = 1e-9


def _exact_collective_bytes(wire_bytes: float, numerator: int, denominator: int) -> Fraction:
    raw = Fraction(str(wire_bytes)) * numerator / denominator
    if raw.denominator == 1:
        return raw
    rounded = round(float(wire_bytes) * numerator / denominator)
    reconstructed = float(rounded) * denominator / numerator
    if abs(float(wire_bytes) - reconstructed) <= _NATIVE_BASIS_FLOAT_TOL * max(1.0, abs(float(wire_bytes))):
        return Fraction(rounded)
    return raw


def _collective_native_basis(
    op: OpSpec,
    group_size: int,
) -> tuple[str, Fraction | None, str | None]:
    """Logical per-rank native input admitted by a TP/DP collective op."""
    sharding = op.sharding
    collective = (sharding.collective.value if sharding.collective.present else op.family).lower()
    collective = {
        "allgather": "all_gather",
        "reducescatter": "reduce_scatter",
        "alltoall": "all_to_all",
        "alltoallv": "all_to_allv",
        "allreduce": "all_reduce",
    }.get(collective, collective)
    n = max(1, int(group_size))
    declared_n = sharding.comm_group_size.value_or(0) or len(sharding.group_ranks)
    if declared_n <= 1 and sharding.steps.value_or(0) > 0:
        steps = sharding.steps.value
        declared_n = (steps // 2) + 1 if collective == "all_reduce" and steps % 2 == 0 else steps + 1
    if declared_n is not None and 1 < declared_n < n:
        n = declared_n
    count = max(1, n - 1)
    expected: Fraction | None
    if collective == "all_gather" and op.link_bytes > 0:
        expected = _exact_collective_bytes(op.link_bytes, 1, count)
    elif collective == "reduce_scatter" and op.link_bytes > 0:
        expected = _exact_collective_bytes(op.link_bytes, n, count)
    elif collective == "all_reduce" and op.link_bytes > 0:
        expected = (
            _exact_collective_bytes(op.link_bytes, n, 2 * count)
            if n > 1 else Fraction(str(op.link_bytes))
        )
    else:
        expected = Fraction(op.link_bytes) if op.link_bytes > 0 else None
    precision = op.quant.payload_dtype
    dtype = precision.value.value if precision.present else op.dtype or None
    return collective, expected, dtype


def _normalize_token(value: _MetadataValue, token: str) -> _MetadataValue:
    if isinstance(value, str):
        return value.replace(token, "@r*")
    if _is_metadata_tuple(value):
        return tuple(_normalize_token(item, token) for item in value)
    if _is_metadata_list(value):
        return [_normalize_token(item, token) for item in value]
    if _is_metadata_mapping(value):
        return {str(key): _normalize_token(item, token) for key, item in value.items()}
    return value


def _isolated_script_key(
    prog_key: tuple[Hashable, ...],
    context: RecipeContext,
    token: str,
) -> tuple[_MetadataValue, tuple[tuple[str, float], ...], tuple[tuple[str, float], ...], int]:
    """Physical identity shared by equal ranks. Replica ids are not part of it."""
    rates = tuple(sorted(
        (role, context.rates[name])
        for role, name in context.resource_names.items()
        if name in context.rates
    ))
    pools = tuple(sorted(
        (str(key), float(value)) for key, value in context.pool_capacities.items()
    ))
    return (_normalize_token(prog_key[1:], token), rates, pools, int(context.core_count))


def stream_id_for_op(op: OpSpec) -> str:
    """Resolve canonical N-stream identifier for an operator (``N >= 1``)."""
    return str(op.stream or DEFAULT_STREAM_ID)


class _StreamProgramBinder(Protocol):
    def __call__(
        self, program: Program | NativeProgram, owners: StreamOwners, datapath: DatapathCapabilitySpec, *,
        resource_names: Mapping[str, str], resource_units: Mapping[str, int],
        rates: Mapping[str, float], stream_id: str, quota_resources: Mapping[str, str] | None,
        pool_names: Mapping[str, str], pool_units: Mapping[str, int],
    ) -> Program | NativeProgram: ...


def apply_stream_owners(
    stream_quota_by_res: Mapping[tuple[str, str], str],
    context: RecipeContext,
    program: Program | NativeProgram,
) -> Program | NativeProgram:
    """Apply declared N-stream owner quotas and placements to a lowered program."""
    owners, datapath = context.stream_owners, context.datapath
    if owners is None or datapath is None:
        return program
    from ..streams import (
        MAIN_STREAM,
        StreamOwners,
        apply_stream_owners_to_program,
        check_work_against_stream_budget,
        validate_program_owners,
    )
    if not isinstance(owners, StreamOwners) or not isinstance(datapath, DatapathCapabilitySpec):
        raise ModelingError("stream_owner_application_requires_typed_context")
    op = context.op
    stream_id = (op.stream if isinstance(op, OpSpec) else "") or MAIN_STREAM
    check_work_against_stream_budget(
        context.work,
        owners,
        resource_names=context.resource_names,
        stream_id=stream_id,
        label=str(op.op_id) if isinstance(op, OpSpec) else "op",
        datapath=datapath,
    )
    quota_map = {
        phys: stream_quota_by_res[(phys, stream_id)]
        for phys in context.resource_names.values()
        if (phys, stream_id) in stream_quota_by_res
    }
    bind: _StreamProgramBinder = apply_stream_owners_to_program
    bound = bind(
        program,
        owners,
        datapath,
        resource_names=context.resource_names,
        resource_units=context.resource_units,
        rates=context.rates,
        stream_id=stream_id,
        quota_resources=quota_map or None,
        pool_names=context.pool_names,
        pool_units=context.pool_units,
    )
    validate_program_owners(
        bound,
        datapath,
        resource_names=context.resource_names,
        resource_units=context.resource_units,
        owners=owners,
        stream_id=stream_id,
        pool_names=context.pool_names,
        pool_units=context.pool_units,
        require_placement=False,
    )
    return bound


class ResourceRates(Mapping[str, float]):
    """Read-only live rate view; PD extends the same Engine with new namespaces."""

    def __init__(self, resources: Mapping[str, Resource]) -> None:
        self.resources = resources

    def __getitem__(self, key: str) -> float:
        return self.resources[key].rate

    def __iter__(self) -> Iterator[str]:
        return iter(self.resources)

    def __len__(self) -> int:
        return len(self.resources)


@dataclass(frozen=True)
class _ServiceSetupProgram:
    """One declared resource-service fixed term before an existing body."""

    body: Program
    setup_ms: float

    def start(self, engine: ProgramRuntime, name: str, ready: Event, *, owner: str = "") -> Event:
        setup = engine.submit(name + ":service_setup", after=(ready,),
                              latency=self.setup_ms, owner=owner)
        return self.body.start(engine, name, ready=setup, owner=owner)


class _DiagnosticLookup(Protocol):
    def __call__(
        self, op: OpSpec, scope: str, /, *, ledger: CostLedger,
    ) -> _PrimitiveLookup | None: ...


class _MappingRecorder(Protocol):
    def __call__(self, value: Mapping[str, _MetadataValue], /, *, ledger: CostLedger) -> None: ...


class _ServiceRecorder(Protocol):
    def __call__(
        self, curve: _ServiceCurve, basis: str, /, *, capacity_limited: bool, ledger: CostLedger,
    ) -> None: ...


class _NativeRecorder(Protocol):
    def __call__(self, selection: _NativeExecution, cost: OpCost, /, *, ledger: CostLedger) -> None: ...


class _LedgerBoundCost:
    """CostModel view whose diagnostic records belong to one execution."""

    def __init__(self, model: CostModel, ledger: CostLedger) -> None:
        self.model, self.ledger = model, ledger

    @property
    def case(self) -> Case:
        return self.model.case

    @property
    def primitives(self) -> PrimitiveStore | None:
        return self.model.primitives

    @property
    def counts(self) -> dict[str, int]:
        return self.ledger.counts

    @property
    def services(self) -> dict[str, dict[str, _MetadataValue]]:
        records: dict[str, dict[str, _MetadataValue]] = self.ledger.services
        return records

    @property
    def mappings(self) -> dict[str, dict[str, _MetadataValue]]:
        records: dict[str, dict[str, _MetadataValue]] = self.ledger.mappings
        return records

    @property
    def invocations(self) -> dict[str, dict[str, _MetadataValue]]:
        records: dict[str, dict[str, _MetadataValue]] = self.ledger.invocations
        return records

    @property
    def regimes(self) -> dict[str, dict[str, _MetadataValue]]:
        records: dict[str, dict[str, _MetadataValue]] = self.ledger.regimes
        return records

    @property
    def joint_native(self) -> dict[tuple[str, str], dict[str, _MetadataValue]]:
        records: dict[tuple[str, str], dict[str, _MetadataValue]] = self.ledger.joint_native
        return records

    @property
    def diagnostic_primitive_lookups(self) -> int:
        return self.ledger.diagnostic_primitive_lookups

    @property
    def diagnostic_primitive_hits(self) -> int:
        return self.ledger.diagnostic_primitive_hits

    def price(self, op: OpSpec, scope: str) -> OpCost:
        return self.model.price(op, scope, ledger=self.ledger)

    def lookup_diagnostic(self, op: OpSpec, scope: str) -> _PrimitiveLookup | None:
        lookup: _DiagnosticLookup = self.model.lookup_diagnostic
        return lookup(op, scope, ledger=self.ledger)

    def record_mapping(self, mapping: Mapping[str, _MetadataValue]) -> None:
        write: _MappingRecorder = self.model.record_mapping
        return write(mapping, ledger=self.ledger)

    def record_service(
        self,
        curve: _ServiceCurve,
        basis: str,
        *,
        capacity_limited: bool = False,
    ) -> None:
        write: _ServiceRecorder = self.model.record_service
        return write(curve, basis, capacity_limited=capacity_limited, ledger=self.ledger)

    def record_invocation(self, record: Mapping[str, _MetadataValue]) -> None:
        write: _MappingRecorder = self.model.record_invocation
        return write(record, ledger=self.ledger)

    def record_regime(
        self, model: Mapping[str, _MetadataValue], key: str, basis: str, **kwargs: Unpack[_RegimeOptions],
    ) -> None:
        self.model.record_regime(model, key, basis, ledger=self.ledger, **kwargs)

    def record_joint_native(self, selection: _NativeExecution, reference_cost: OpCost) -> None:
        write: _NativeRecorder = self.model.record_joint_native
        return write(selection, reference_cost, ledger=self.ledger)

    def summary(self, ledger: CostLedger | None = None) -> dict[str, _MetadataValue]:
        summary: dict[str, _MetadataValue] = self.model.summary(
            self.ledger if ledger is None else ledger)
        return summary

    @property
    def hardware_view(self) -> FrozenHardwareView:
        return self.model.hardware_view

    @property
    def hardware(self) -> JsonObject:
        return self.model.hardware

    @property
    def primitive_table(self) -> PrimitiveTable | PrimitiveTableBinding | None:
        table: PrimitiveTable | PrimitiveTableBinding | None = self.model.primitive_table
        return table

    @property
    def unrecorded_mappings(self) -> int:
        count: int = self.model.unrecorded_mappings
        return count


_RecordResult = TypeVar("_RecordResult", covariant=True)


class _Recorder(Protocol[_RecordResult]):
    def __call__(self, *args: _MetadataValue, ledger: CostLedger, **kwargs: _MetadataValue) -> _RecordResult: ...


class _BoundRecorder(Protocol[_RecordResult]):
    def __call__(self, *args: _MetadataValue, **kwargs: _MetadataValue) -> _RecordResult: ...


def _ledger_recorder(method: _Recorder[_RecordResult], ledger: CostLedger) -> _BoundRecorder[_RecordResult]:
    """Bind one CostModel recorder to this execution's private ledger."""
    def record(*args: _MetadataValue, **kwargs: _MetadataValue) -> _RecordResult:
        return method(*args, ledger=ledger, **kwargs)
    return record


@dataclass(frozen=True)
class _CollectivePlanBinding:
    """One selected collective algorithm and its lazily built topology plan."""

    algorithm: str
    plan: DirectMeshPlan | BandCollectivePlan | None = None
    factory: Callable[[], DirectMeshPlan | BandCollectivePlan] | None = None

    def __call__(self) -> DirectMeshPlan | BandCollectivePlan:
        if self.plan is not None:
            return self.plan
        if self.factory is None:
            raise ModelingError("collective_plan_factory_missing")
        return self.factory()


@dataclass(frozen=True)
class TopologyCollectiveRecipe:
    """Compatibility binding for shared-engine topology programs."""

    traffic_rewrite_capable: bool = True
    mesh_capable: bool = True

    def build(self, op: OpSpec, geometry: Geometry) -> OperatorPlan:
        return build_plan(self, op, geometry)

    def lower(self, context: RecipeContext) -> Program:
        binding = context.collective_plan
        plan = None
        if isinstance(binding, _CollectivePlanBinding):
            selected = binding() if binding.algorithm == MESH_ALGORITHM else binding.plan
            if isinstance(selected, (DirectMeshPlan, BandCollectivePlan)):
                plan = selected
        lower: Callable[[RecipeContext, DirectMeshPlan | BandCollectivePlan | None], Program] = lower_topology_collective
        return lower(context, plan)


COLLECTIVE = TopologyCollectiveRecipe()
