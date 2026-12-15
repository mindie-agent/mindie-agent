# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""SSA stream owner/FIFO helpers, contract keys, and collective basis projection.

[Role]
  Provide canonical SSA contract keys, collective native-basis projection,
  ledger-bound cost views, and N-stream (``N >= 1``) stream owner application
  helpers for ``mindie_sim.prediction.execution``.

[Invariants]
  * Caches are strictly bounded by ``META_CACHE_LIMIT`` /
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
from dataclasses import dataclass, replace
from fractions import Fraction
from operator import itemgetter
from typing import TYPE_CHECKING, Protocol, TypedDict, TypeGuard, Unpack

from mindie_agent.core.memo_scope import ScopedMemo
from mindie_agent.sim.ir.bindings import canonical_json_value
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_PORT_CONTRACT,
    EMPTY_OP_QUANT_CONTRACT,
    EMPTY_OP_SHARDING_CONTRACT,
)
from mindie_agent.sim.ir.op_execution_contracts import EMPTY_OP_EXECUTION_CONTRACT
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import DatapathCapabilitySpec

from ..collectives.band_plan import BandCollectivePlan
from ..collectives.direct_peer import DirectMeshPlan
from ..collectives.topology_program import MESH_ALGORITHM, lower_topology_collective
from ..fusion_regions import lookup_or
from ..physical_recipe_base import build_plan
from ..program.binding import _MetadataValue as _MetadataValue
from ..program.binding import _ServiceCurve as _ServiceCurve

if TYPE_CHECKING:
    from mindie_agent.sim.ir.bindings import PrimitiveTableBinding
    from mindie_agent.sim.primitives.schema import PrimitiveTable
    from mindie_agent.sim.schema.hardware import Device, FrozenHardwareView
    from mindie_agent.sim.schema.json_wire import JsonObject
    from mindie_agent.sim.schema.runtime_contracts import Case

    from ..mechanism import Geometry, OperatorPlan
    from ..network.cost import CostLedger, CostModel, OpCost, _RegimeOptions
    from ..program.binding import RecipeContext
    from ..program.primitives import PrimitiveKey, PrimitiveStore, PrimitiveTiming
    from ..program.stages import NativeProgram
    from ..runtime.engine_types import Resource
    from ..runtime.stage import Program
    from ..streams import StreamOwners


class _PrimitiveLookup(TypedDict):
    key: PrimitiveKey
    timing: PrimitiveTiming | None


class _NativeExecution(Protocol):
    @property
    def execution(self) -> Mapping[str, _MetadataValue] | None: ...


META_CACHE_LIMIT = 512
NO_REV_OPS_CACHE_LIMIT = 16
DEFAULT_STREAM_ID = "main"

_NO_REV_OPS_CACHE: ScopedMemo[int, tuple[LogicalOpNode, ...]] = ScopedMemo()
_DEVICE_UNITS_CACHE: ScopedMemo[int, tuple[Device, Hashable]] = ScopedMemo()

_COLLECTIVE_BASIS_ALIASES = {
    "allgather": "all_gather",
    "reducescatter": "reduce_scatter",
    "alltoall": "all_to_all",
    "alltoallv": "all_to_allv",
    "allreduce": "all_reduce",
}
_NATIVE_BASIS_FLOAT_TOL = 1e-9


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
        return ("__map__", tuple(sorted(((str(k), _freeze_key(v)) for k, v in value.items()), key=itemgetter(0))))
    try:
        hash(value)
        return value
    except TypeError:
        return ("__repr__", type(value), repr(value))


def mark_no_rev_collective_logical(nodes: tuple[LogicalOpNode, ...]) -> None:
    """Record a pure SSA node tuple with no reverse-collective declarations."""
    no_reverse_ops = _NO_REV_OPS_CACHE.table()
    if len(no_reverse_ops) >= NO_REV_OPS_CACHE_LIMIT:
        no_reverse_ops.clear()
    no_reverse_ops[id(nodes)] = nodes


mark_no_rev_collective = mark_no_rev_collective_logical


def _node_wire_bytes(node: LogicalOpNode) -> float:
    if node.sharding.wire_bytes.present:
        return float(node.sharding.wire_bytes.value)
    work = node.execution.lowering.resource_work
    return float(work.value.hccl_bytes) if (work.present and work.value.hccl_bytes > 0.0) else 0.0


def _node_primary_dtype(node: LogicalOpNode) -> str:
    if node.logical_outputs:
        return node.logical_outputs[0].dtype.value
    if node.logical_inputs:
        return node.logical_inputs[0].dtype.value
    if node.quant.output_dtype.present:
        return node.quant.output_dtype.value.value
    return node.quant.output_format.text_or("")


def _node_contract_key(node: LogicalOpNode) -> tuple[Hashable, ...]:
    """Occurrence-relative identity of one SSA LogicalOpNode's typed contracts."""
    from ..program.physical_key import normalize_graph_value

    sharding = node.sharding
    if sharding.collective_id.present or sharding.reverse_of_collective.present:
        sharding = replace(sharding, collective_id=EMPTY_SLOT, reverse_of_collective=EMPTY_SLOT)
    sections = (
        ("semantics", node.semantics, EMPTY_SLOT),
        ("ports", node.ports, EMPTY_OP_PORT_CONTRACT),
        ("quant", node.quant, EMPTY_OP_QUANT_CONTRACT),
        ("sharding", sharding, EMPTY_OP_SHARDING_CONTRACT),
        ("execution", node.execution, EMPTY_OP_EXECUTION_CONTRACT),
    )
    key: list[Hashable] = [
        (name, normalize_graph_value(canonical_json_value(value), node.stage, node.layer_idx))
        for name, value, empty in sections if value != empty
    ]
    if node.capture.present:
        declaration = node.capture.value
        if declaration.layer.present:
            declaration = replace(declaration, layer=Slot.of(declaration.layer.value - node.layer_idx))
        key.append(("capture", normalize_graph_value(canonical_json_value(declaration), node.stage, node.layer_idx)))
    return tuple(key)


def _node_physical_key_logical(node: LogicalOpNode) -> tuple[Hashable, ...]:
    from ..program.physical_key import IDENTITY_VERSION, normalize_graph_value

    return (
        IDENTITY_VERSION,
        node.semantic_kind,
        node.role,
        tuple((s.name, s.shape, s.dtype.value, s.logical_bytes) for s in node.logical_inputs),
        tuple((s.name, s.shape, s.dtype.value, s.logical_bytes) for s in node.logical_outputs),
        node.quant_role,
        node.source_boundary,
        node.speculative_role.text_or(""),
        node.kv_pointwise_kind.text_or(""),
        normalize_graph_value(canonical_json_value(node.logical_attrs), node.stage, node.layer_idx),
        _node_contract_key(node),
    )


def _op_meta_key(op: LogicalOpNode) -> tuple[Hashable, ...]:
    """Canonical occurrence-relative projection of one node's typed contracts."""
    return _node_contract_key(op)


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


def _exact_collective_bytes(wire_bytes: float, numerator: int, denominator: int) -> Fraction:
    raw = Fraction(str(wire_bytes)) * numerator / denominator
    if raw.denominator == 1:
        return raw
    rounded = round(float(wire_bytes) * numerator / denominator)
    reconstructed = float(rounded) * denominator / numerator
    if abs(float(wire_bytes) - reconstructed) <= _NATIVE_BASIS_FLOAT_TOL * max(1.0, abs(float(wire_bytes))):
        return Fraction(rounded)
    return raw


def collective_native_basis_logical(
    node: LogicalOpNode,
    group_size: int,
) -> tuple[str, Fraction | None, str | None]:
    """Logical per-rank native input admitted by an SSA TP/DP collective node."""
    sharding = node.sharding
    raw_kind = (
        sharding.collective.value if sharding.collective.present
        else node.execution.lowering.semantic_family.value.value
        if node.semantic_kind == "custom" and node.execution.lowering.semantic_family.present
        else node.semantic_kind
    )
    collective = lookup_or(_COLLECTIVE_BASIS_ALIASES, raw_kind.lower(), raw_kind.lower())
    n = max(1, int(group_size))
    declared_n = sharding.comm_group_size.value_or(0) or len(sharding.group_ranks)
    if declared_n <= 1 and sharding.steps.value_or(0) > 0:
        steps = sharding.steps.value
        declared_n = (steps // 2) + 1 if collective == "all_reduce" and steps % 2 == 0 else steps + 1
    if 1 < declared_n < n:
        n = declared_n
    count = max(1, n - 1)
    wire_bytes = _node_wire_bytes(node)
    expected: Fraction | None
    if collective == "all_gather" and wire_bytes > 0:
        expected = _exact_collective_bytes(wire_bytes, 1, count)
    elif collective == "reduce_scatter" and wire_bytes > 0:
        expected = _exact_collective_bytes(wire_bytes, n, count)
    elif collective == "all_reduce" and wire_bytes > 0:
        expected = _exact_collective_bytes(wire_bytes, n, 2 * count) if n > 1 else Fraction(str(wire_bytes))
    else:
        expected = Fraction(wire_bytes) if wire_bytes > 0 else None
    precision = node.quant.payload_dtype
    dtype = precision.value.value if precision.present else _node_primary_dtype(node) or None
    return collective, expected, dtype


_collective_native_basis = collective_native_basis_logical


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
    if isinstance(op, LogicalOpNode):
        stream_id = op.stream or MAIN_STREAM
        label = str(op.op_id)
    else:
        stream_id = MAIN_STREAM
        label = "op"
    check_work_against_stream_budget(
        context.work,
        owners,
        resource_names=context.resource_names,
        stream_id=stream_id,
        label=label,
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


class _DiagnosticLookup(Protocol):
    def __call__(
        self, op: LogicalOpNode, scope: str, /, *, ledger: CostLedger,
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

    def price(self, op: LogicalOpNode, scope: str) -> OpCost:
        return self.model.price(op, scope, ledger=self.ledger)

    def lookup_diagnostic(self, op: LogicalOpNode, scope: str) -> _PrimitiveLookup | None:
        lookup: _DiagnosticLookup = self.model.lookup_diagnostic
        return lookup(op, scope, ledger=self.ledger)

    def record_mapping(self, mapping: Mapping[str, _MetadataValue]) -> None:
        write: _MappingRecorder = self.model.record_mapping
        return write(mapping, ledger=self.ledger)

    def record_service(
        self, curve: _ServiceCurve, basis: str, *, capacity_limited: bool = False,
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
        summary: dict[str, _MetadataValue] = self.model.summary(self.ledger if ledger is None else ledger)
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

    def build(self, op: LogicalOpNode, geometry: Geometry) -> OperatorPlan:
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
