# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""One model-independent pricing path for lowered operations.

[Role] Combine physical work with declared resource/phase supply; primitive
  observations are explicit diagnostics, never a production completion floor.
[Invariants] Physical FLOPs/bytes are never inflated to fit measured latency.
[Timeouts & Locks] Pure arithmetic; diagnostic store reads are indexed/cached.
[Side-Effect Policy] Pricing does not record measurements or start device work.
"""
from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Protocol, TypeAlias, TypedDict, runtime_checkable

from mindie_agent.sim.ir.bindings import (
    PrimitiveTableBinding,
    ResolvedHardwareEnv,
    canonical_json_value,
)
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.leaf_specs import CollectiveKernelSpec, MatrixKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_semantics import CollectiveSemantics
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, abi_cube_work, kernel_work_totals
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot
from mindie_agent.sim.prediction.program.primitives import (
    PrimitiveKey,
    PrimitiveStore,
    PrimitiveTiming,
)
from mindie_agent.sim.prediction.sharding.sequence_parallel import derive_node_link_bytes
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.hardware import Device, FrozenHardwareView
from mindie_agent.sim.schema.json_wire import (
    JsonTree,
    plain_json_object,
    plain_json_value,
    project_json,
    wire_array,
    wire_mapping,
)
from mindie_agent.sim.schema.report import US_PER_MS
from mindie_agent.sim.schema.runtime_contracts import Case as CaseSpec
from mindie_agent.sim.schema.step import MS_PER_SECOND

from ..fusion_regions import (
    node_primary_dtype,
    node_primary_shape,
)
from ..program.binding import _MetadataValue, _ServiceCurve
from ..values.iteration_work import (
    is_structural_iteration_node,
    iteration_resource_work,
    iteration_wire_bytes,
)

MAX_RECORDED_MAPPINGS = 32
COUNT_STEP = 1

_NetworkOp: TypeAlias = LogicalOpNode | PhysicalKernelOp


def _node_family_name(node: LogicalOpNode) -> str:
    if node.semantic_kind == "custom" and node.execution.lowering.semantic_family.present:
        return node.execution.lowering.semantic_family.value.value
    return node.semantic_kind


def _node_primary_shape(node: LogicalOpNode) -> tuple[int, ...]:
    if node.execution.matrix.present and node.execution.matrix.value.matrix_shape.present:
        return node.execution.matrix.value.matrix_shape.value
    if node.logical_attrs.matrix_geometry.present:
        g = node.logical_attrs.matrix_geometry.value
        return (g.m, g.n, g.k)
    return node_primary_shape(node)


def _collective_matrix_wire_bytes(matrix: Sequence[Sequence[int | float]]) -> float:
    return sum(float(v) for i, r in enumerate(matrix) for j, v in enumerate(r) if i != j and float(v) > 0.0) / float(len(matrix)) if matrix else 0.0


def _node_wire_bytes(node: LogicalOpNode) -> float:
    wire = iteration_wire_bytes(node)
    if node.sharding.wire_bytes.present or wire > 0.0 or is_structural_iteration_node(node):
        return wire
    if node.semantics.present and isinstance(sem := node.semantics.value, CollectiveSemantics) and sem.peer_bytes_matrix:
        return _collective_matrix_wire_bytes(sem.peer_bytes_matrix)
    return derive_node_link_bytes(node)


def _physical_link_bytes(op: PhysicalKernelOp) -> float:
    if isinstance(spec := op.spec, CollectiveKernelSpec):
        if spec.payload_matrix_bytes:
            return _collective_matrix_wire_bytes(spec.payload_matrix_bytes)
        if spec.collective == "alltoallv" and spec.send_counts:
            return float(sum(spec.send_counts)) * float(dtype_bytes(spec.dtype.value))
        payload, gs = float(spec.payload_bytes), len(op.hccl_group.value.ranks) if op.hccl_group.present else 1
        if payload <= 0.0 or gs <= 1:
            return max(0.0, payload)
        if spec.collective == "allreduce":
            return payload * 2.0 * float(gs - 1) / float(gs)
        if spec.collective in {"reduce_scatter", "alltoall"}:
            return payload * float(gs - 1) / float(gs)
        if spec.collective == "allgather":
            return payload * float(gs - 1) if (op.outputs and op.outputs[0].payload_bytes > spec.payload_bytes) else payload * float(gs - 1) / float(gs)
        return payload
    return _collective_matrix_wire_bytes(sem.peer_bytes_matrix) if op.semantics.present and isinstance(sem := op.semantics.value, CollectiveSemantics) else 0.0


def _add_resource_work(work: dict[str, float], extra: ResourceWorkTerms, *, include_cube: bool = True) -> None:
    for res, amt in (
        ("cube", extra.total_aic_flops if include_cube else 0.0), ("vector", extra.total_aiv_ops),
        ("mte1", extra.mte1_bytes), ("mte2_aic", extra.mte2_aic_bytes), ("mte2_aiv", extra.mte2_aiv_bytes),
        ("mte3", extra.mte3_bytes), ("fixpipe", extra.fixpipe_bytes), ("hbm", extra.total_hbm_bytes),
        ("l2", extra.l2_bytes), ("link", extra.hccl_bytes), ("aicpu", extra.aicpu_ms),
        *((t.pipe, t.amount) for t in extra.extended), *((t.port.engine_resource_name, float(t.byte_count)) for t in extra.fabric_work),
    ):
        if amt:
            work[res] = work.get(res, 0.0) + float(amt)


def _occ_coords_logical(node: LogicalOpNode) -> tuple[int, int, int]:
    occ = node.execution.lowering.occurrence if node.execution.lowering.occurrence.present else node.execution.lowering.op_occ
    return (occ.value.replica.value_or(0) if occ.present else 0), int(node.stage), (occ.value.rank.value_or(-1) if occ.present else -1)


def _scope_heterogeneous_hardware(
    case: CaseSpec, op: _NetworkOp, hardware: Mapping[str, JsonTree],
) -> tuple[Mapping[str, JsonTree], str]:
    machine, architecture = case.machine, case.machine.arch_family
    if machine.homogeneous:
        return hardware, architecture
    match op:
        case PhysicalKernelOp():
            replica, stage, rank_val, _ = op.occurrence_key
        case LogicalOpNode():
            replica, stage, rank_val = _occ_coords_logical(op)
    exec_dies: tuple[Device, ...] = tuple(d for d in machine.dies if rank_val >= 0 and int(d.rank) == int(rank_val))[:1]
    if not exec_dies:
        p = case.runtime.parallel
        if 0 <= replica < max(1, int(p.external_dp) * int(p.dp)) and 0 <= stage < int(p.pp):
            pl = machine.validate_placement(p)
            exec_dies = tuple(pl.die_for_rank(r) for r in pl.stage_ranks(replica, stage))
    if not exec_dies:
        return hardware, architecture
    by_rank: dict[int, JsonObject] = {}
    if "dies" in hardware:
        for raw in wire_array(project_json(hardware["dies"]), "cost_hardware_dies_invalid"):
            die = wire_mapping(raw, "cost_hardware_die_invalid")
            by_rank[int(_number(die["rank"]))] = die
    scoped_hardware = {
        **hardware,
        "execution_dies": [{k: v for k, v in (by_rank[int(d.rank)] if int(d.rank) in by_rank else d.to_dict()).items() if k != "rank"} for d in exec_dies],
        "execution_compute_peaks": [dict(d.compute_peaks) for d in exec_dies],
    }
    exec_arches = {str(d.arch_family) for d in exec_dies if d.arch_family}
    return scoped_hardware, (next(iter(exec_arches)) if len(exec_arches) == 1 else architecture)


def _work_logical(node: LogicalOpNode) -> tuple[dict[str, float], dict[str, float]]:
    if is_structural_iteration_node(node):
        return {}, {}
    work: dict[str, float] = {}
    terms = iteration_resource_work(node)
    matrix_map = {str(dt): float(fl) for dt, fl in terms.aic_flops if fl}
    _add_resource_work(work, terms)
    for key, amount in (
        ("mte1", node.execution.memory.mte1_bytes.value_or(0.0)), ("fixpipe", node.quant.fixpipe_bytes.value_or(0.0)),
        ("hbm", node.execution.memory.cert_hbm_bytes.value_or(0.0)),
    ):
        if key not in work and amount > 0.0:
            work[key] = float(amount)
    if "link" not in work and (wire := _node_wire_bytes(node)) > 0.0:
        work["link"] = wire
    return ({k: float(v) for k, v in work.items() if v}, matrix_map)


def _work_physical(op: PhysicalKernelOp) -> tuple[dict[str, float], dict[str, float]]:
    aic, aiv = kernel_work_totals(op)
    hbm = float(sum(t.physical_bytes for t in (*op.inputs, *op.outputs)))
    return {k: v for k, v in (("cube", float(aic)), ("vector", float(aiv)), ("hbm", hbm), ("link", _physical_link_bytes(op))) if v}, {dt: float(fl) for dt, fl in abi_cube_work(op) if fl}


def _op_work_vector(op: _NetworkOp) -> tuple[dict[str, float], dict[str, float]]:
    """Derive resource work and precision-scoped cube FLOPs without double-counting."""
    match op:
        case LogicalOpNode():
            return _work_logical(op)
        case PhysicalKernelOp():
            return _work_physical(op)


@dataclass(frozen=True, slots=True)
class OpCost:
    op: _NetworkOp
    key: PrimitiveKey | None
    work: Mapping[str, float]

    @property
    def basis(self) -> str:
        return "analytic_work"


def primitive_key(case: CaseSpec, op: _NetworkOp, replay_scope: str, *, hardware: Mapping[str, JsonTree] | None = None) -> PrimitiveKey:
    hardware, architecture = _scope_heterogeneous_hardware(case, op, hardware if hardware is not None else FrozenHardwareView.from_machine(case.machine).payload())
    impl: dict[str, JsonTree] = {
        "runtime": case.runtime.stack_impl, "revision": case.runtime.stack_version, "format": case.runtime.kernel_format,
        "kernel_bindings": plain_json_value(case.runtime.kernels), "graph": replay_scope if replay_scope else "none",
    }
    match op:
        case LogicalOpNode() as node:
            low = node.execution.lowering
            has_dt = bool(node.logical_outputs or node.logical_inputs or node.quant.output_dtype.present or node.quant.output_format.present)
            dtype = node.quant.compute_format.text_or(node_primary_dtype(node).value if has_dt else case.model.compute_dtype)
            impl.update(quantization=node.quant.weight_format.text_or(dtype), axes=low.implementation.value_or(""))
            if node.sharding.peer_traffic.present:
                impl["peer_traffic"] = plain_json_value(canonical_json_value(node.sharding.peer_traffic.value))
            work_vec, matrix_map = _work_logical(node)
            extra: dict[str, JsonTree] = {
                "kernel": low.kernel.value.value if low.kernel.present else (low.aclnn_symbol.value.value if low.aclnn_symbol.present else low.implementation.value_or(node.semantic_kind)),
                "family": _node_family_name(node), "recipe": low.implementation.value_or(low.abi_id.value_or("")), "phase": str(node.role), "dtype": dtype,
                "layout": "strided" if node.logical_attrs.view.value_or(False) else (node.ports.output_layout.value.format if node.ports.output_layout.present else ""),
                "shape": {"logical": list(_node_primary_shape(node))},
                "work": {**work_vec, **({"matrix_flops": matrix_map} if matrix_map else {}), "resource_work": plain_json_value(canonical_json_value(iteration_resource_work(node))) if work_vec or low.resource_work.present else {}},
                "scope": "resource_phase" if node.execution.fusion.fusion_group_key.present else "device_kernel",
            }
        case PhysicalKernelOp():
            dtype = op.outputs[0].dtype.value if op.outputs else (op.inputs[0].dtype.value if op.inputs else case.model.compute_dtype)
            impl.update(quantization=dtype, axes=op.abi_binding.abi_id)
            dims = [op.spec.m, op.spec.n, op.spec.k] if isinstance(op.spec, MatrixKernelSpec) else (list(op.outputs[0].physical_shape) if op.outputs else (list(op.inputs[0].physical_shape) if op.inputs else []))
            work_vec, matrix_map = _work_physical(op)
            extra = {
                "kernel": op.abi_binding.abi_id if op.abi_binding.abi_id else (op.abi_binding.aclnn_symbol if op.abi_binding.aclnn_symbol else op.family),
                "family": str(op.family), "recipe": op.abi_binding.abi_id, "phase": "physical", "dtype": dtype,
                "layout": op.outputs[0].storage_format if op.outputs else (op.inputs[0].storage_format if op.inputs else ""),
                "shape": {"physical": dims}, "work": {**work_vec, **({"matrix_flops": matrix_map} if matrix_map else {})},
                "scope": "resource_phase" if op.region_members else "device_kernel",
            }
    payload: dict[str, JsonTree] = {"hardware": hardware, "architecture": architecture, "implementation": impl, **extra}
    return PrimitiveKey.from_mapping(plain_json_object(wire_mapping(project_json(payload), "primitive_key_requires_mapping")))


def physical_pipe_capacities(hardware: ResolvedHardwareEnv) -> dict[str, float]:
    """Return chip-wide physical service supply in work units per millisecond."""
    return {e.pipe.value: hardware.chip_physical_upper_rate(e.pipe.value) / MS_PER_SECOND for e in hardware.microarch.value.pipe_rate_entries} if hardware.microarch.present else {}


class _PrimitiveLookup(TypedDict):
    key: PrimitiveKey
    timing: PrimitiveTiming | None


class _NativeExecution(Protocol):
    @property
    def execution(self) -> Mapping[str, _MetadataValue] | None: ...


@runtime_checkable
class _NativeSelection(Protocol):
    @property
    def rule_id(self) -> str | None: ...
    @property
    def continuity_group(self) -> str | None: ...
    @property
    def mode(self) -> str: ...
    @property
    def response_basis(self) -> str | None: ...
    @property
    def coordinate_values(self) -> Mapping[str, float] | None: ...
    @property
    def duration_ms(self) -> float: ...


def _number(value: _MetadataValue) -> int | float:
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        return float(value)
    raise ModelingError("cost_ledger_number_required")


def _text(value: _MetadataValue) -> str:
    if isinstance(value, str):
        return value
    raise ModelingError("cost_ledger_text_required")


@dataclass(frozen=True, slots=True)
class _Range:
    lo: float
    hi: float

    def include(self, value: float) -> _Range:
        return _Range(min(value, self.lo), max(value, self.hi))


def _increment(counts: Counter[str], key: str | None) -> Counter[str]:
    if key is None:
        return counts
    updated = counts.copy()
    updated[key] += 1
    return updated


def _coordinates(
    ranges: Mapping[str, _Range], coords: Mapping[str, float],
) -> dict[str, _Range]:
    updated = dict(ranges)
    for name, value in coords.items():
        updated[name] = ranges[name].include(value) if name in ranges else _Range(value, value)
    return updated


def _range_wire(ranges: Mapping[str, _Range]) -> dict[str, dict[str, float]]:
    return {name: {"min": span.lo, "max": span.hi} for name, span in ranges.items()}


@dataclass(frozen=True, slots=True)
class _CountedDeclaration:
    """Preserve the external declaration verbatim while counting calls separately."""

    declaration: Mapping[str, _MetadataValue]
    invocations: int = 1

    def to_wire(self) -> dict[str, _MetadataValue]:
        return {**self.declaration, "invocations": self.invocations}


@dataclass(frozen=True, slots=True)
class _ServiceUsage:
    curve: _ServiceCurve
    queries: Counter[str] = field(default_factory=Counter)
    limited: int = 0

    def to_wire(self) -> dict[str, _MetadataValue]:
        data = self.curve.to_dict()
        out: dict[str, _MetadataValue] = {
            "model_id": self.curve.model_id, "resource": self.curve.resource, "work_unit": self.curve.work_unit,
            "identity": data["identity"], "boundary": self.curve.boundary, "active_units": self.curve.active_units,
            "provenance": data["provenance"], "capacity_limited_queries": self.limited,
        }
        out["queries"] = dict(self.queries)
        return out


@dataclass(frozen=True, slots=True)
class _RegimeUsage:
    model_id: str
    rule_id: str
    response_kind: str
    declaration: Mapping[str, _MetadataValue]
    queries: Counter[str] = field(default_factory=Counter)
    responses: Counter[str] = field(default_factory=Counter)
    groups: Counter[str] = field(default_factory=Counter)
    modes: Counter[str] = field(default_factory=Counter)
    policies: Counter[str] = field(default_factory=Counter)
    mismatches: Counter[str] = field(default_factory=Counter)
    coordinates: Mapping[str, _Range] = field(default_factory=dict)
    issued_work: Slot[float] = EMPTY_SLOT
    rate: Slot[float] = EMPTY_SLOT
    owners: Slot[int] = EMPTY_SLOT
    stage: Slot[str] = EMPTY_SLOT
    duration_us: Slot[_Range] = EMPTY_SLOT
    total_ms: float = field(default_factory=float)

    @classmethod
    def from_model(cls, key: str, model: Mapping[str, _MetadataValue]) -> _RegimeUsage:
        response = wire_mapping(project_json(model["response"]), "cost_regime_response_required")
        return cls(key, _text(model["id"]), _text(response["kind"]), dict(model))

    def to_wire(self) -> dict[str, _MetadataValue]:
        result: dict[str, _MetadataValue] = {"model_id": self.model_id, **self.declaration}
        result["queries"] = dict(self.queries)
        result["response_us_min"] = self.duration_us.value.lo if self.duration_us.present else None
        result["response_us_max"] = self.duration_us.value.hi if self.duration_us.present else None
        for name, counts in (
            ("response_relations", self.responses), ("response_bases", self.responses),
            ("continuity_groups", self.groups), ("execution_modes", self.modes),
            ("exterior_policies", self.policies), ("mismatched_axes", self.mismatches),
        ):
            if counts:
                result[name] = dict(counts)
        if self.issued_work.present:
            result["issued_work"] = self.issued_work.value
        if self.rate.present:
            result["rate_flops_per_s"] = self.rate.value
        if self.owners.present:
            result["active_owners"] = self.owners.value
        if self.stage.present:
            result["stage"] = self.stage.value
        if self.coordinates:
            result["coordinate_ranges"] = _range_wire(self.coordinates)
        if self.duration_us.present:
            result["response_ms_total"] = self.total_ms
            result["response_ms_max"] = max(0.0, self.duration_us.value.hi / US_PER_MS)
        return result


@dataclass(frozen=True, slots=True)
class _JointUsage:
    declaration: Mapping[str, _MetadataValue]
    calls: int = 0
    replaced: int = 0
    rules: Counter[str] = field(default_factory=Counter)
    bases: Counter[str] = field(default_factory=Counter)
    group: Slot[str] = EMPTY_SLOT
    mode: str = ""
    values: Slot[Mapping[str, float]] = EMPTY_SLOT
    coordinates: Mapping[str, _Range] = field(default_factory=dict)
    duration: Slot[float] = EMPTY_SLOT
    min_ms: float = field(default_factory=float)
    max_ms: float = field(default_factory=float)
    total_ms: float = field(default_factory=float)
    work: Mapping[str, float] = field(default_factory=dict)

    def record(self, selection: _NativeSelection, reference_cost: OpCost, replaced: bool) -> _JointUsage:
        rules = _increment(self.rules, selection.rule_id)
        bases = _increment(self.bases, selection.response_basis)
        group = selection.continuity_group
        coords = dict(selection.coordinate_values) if selection.coordinate_values is not None else {}
        duration = selection.duration_ms
        work = dict(self.work)
        for role, amount in reference_cost.work.items():
            work[role] = work.get(role, 0.0) + amount
        return replace(
            self, calls=self.calls + 1, replaced=self.replaced + int(replaced),
            rules=rules, bases=bases, mode=selection.mode,
            group=Slot.of(group) if group is not None and (
                not self.calls or self.group.present and self.group.value == group) else EMPTY_SLOT,
            values=Slot.of(coords) if not self.calls or self.values.present and self.values.value == coords else EMPTY_SLOT,
            coordinates=_coordinates(self.coordinates, coords),
            duration=Slot.of(duration) if not self.calls or self.duration.present and self.duration.value == duration else EMPTY_SLOT,
            min_ms=min(self.min_ms, duration) if self.calls else duration,
            max_ms=max(self.max_ms, duration) if self.calls else duration,
            total_ms=self.total_ms + duration, work=work,
        )

    def to_wire(self) -> dict[str, _MetadataValue]:
        rules, bases = sorted(self.rules), sorted(self.bases)
        out: dict[str, _MetadataValue] = {
            **self.declaration, "invocations": self.calls,
            "replaced_primitive_count": self.replaced, "execution_basis": "declared_joint_native_service_queue",
            "rule_id": rules[0] if len(rules) == 1 else None,
            "response_basis": bases[0] if len(bases) == 1 else None,
            "continuity_group": self.group.value if self.group.present else None, "execution_mode": self.mode,
            "coordinate_values": self.values.value if self.values.present else None,
            "response_duration_ms": self.duration.value if self.duration.present else None,
            "response_ms_min": self.min_ms, "response_ms_max": self.max_ms, "response_ms_total": self.total_ms,
        }
        out["analytical_reference_work"] = dict(self.work)
        out["unmodeled"] = ["internal_resource_occupancy", "internal_buffer_occupancy"]
        out["rule_counts"] = dict(sorted(self.rules.items()))
        out["response_bases"] = dict(sorted(self.bases.items()))
        out["rule_ids"] = rules
        out["coordinate_ranges"] = _range_wire(self.coordinates)
        return out


def _service_regimes(case: CaseSpec) -> tuple[JsonObject, ...]:
    """Read legacy diagnostic rules only at the runtime JSON boundary."""
    kernels = case.runtime.kernels
    if "service_regimes" not in kernels:
        return ()
    return tuple(
        wire_mapping(rule, "cost_service_regime_invalid")
        for rule in wire_array(kernels["service_regimes"], "cost_service_regimes_invalid")
    )


class _RegimeOptions(TypedDict, total=False):
    duration_us: float | None
    coordinate_values: Mapping[str, float] | None
    response_basis: str | None
    mismatched_axes: Sequence[str]
    continuity_group: str | None
    execution_mode: str | None
    exterior_policy: str | None
    issued_work: float | None
    rate_flops_per_s: float | None
    active_owners: int | None
    stage: str | None


class CostLedger:
    """Mutable diagnostic records owned by exactly one isolated execution."""

    __slots__ = (
        "counts", "_services", "_mappings", "unrecorded_mappings", "_invocations",
        "_regimes", "_joint_native", "diagnostic_primitive_lookups", "diagnostic_primitive_hits",
    )

    def __init__(self) -> None:
        self.counts = {"measured_primitive": 0, "analytic_work": 0}
        self._services: dict[str, _ServiceUsage] = {}
        self._mappings: dict[str, _CountedDeclaration] = {}
        self._invocations: dict[str, _CountedDeclaration] = {}
        self._regimes: dict[str, _RegimeUsage] = {}
        self._joint_native: dict[tuple[str, str], _JointUsage] = {}
        self.unrecorded_mappings = self.diagnostic_primitive_lookups = self.diagnostic_primitive_hits = 0

    def account(self, basis: str) -> None:
        self.counts[basis] = self.counts.get(basis, 0) + COUNT_STEP

    @property
    def services(self) -> dict[str, dict[str, _MetadataValue]]:
        return {k: v.to_wire() for k, v in self._services.items()}

    @property
    def mappings(self) -> dict[str, dict[str, _MetadataValue]]:
        return {k: v.to_wire() for k, v in self._mappings.items()}

    @property
    def invocations(self) -> dict[str, dict[str, _MetadataValue]]:
        return {k: v.to_wire() for k, v in self._invocations.items()}

    @property
    def regimes(self) -> dict[str, dict[str, _MetadataValue]]:
        return {k: v.to_wire() for k, v in self._regimes.items()}

    @property
    def joint_native(self) -> dict[tuple[str, str], dict[str, _MetadataValue]]:
        return {k: v.to_wire() for k, v in self._joint_native.items()}


class CostModel:
    def __init__(
        self, case: CaseSpec, primitives: PrimitiveStore | None = None,
        *, hardware: FrozenHardwareView | None = None, ledger: CostLedger | None = None,
        primitive_table: PrimitiveTable | PrimitiveTableBinding | None = None,
    ) -> None:
        self.case, self.primitives, self.primitive_table = case, primitives, primitive_table
        self.hardware_view = FrozenHardwareView.from_machine(case.machine) if hardware is None else hardware
        self.hardware = self.hardware_view.payload()
        self.ledger = CostLedger() if ledger is None else ledger

    @property
    def counts(self) -> dict[str, int]:
        return self.ledger.counts

    @property
    def unrecorded_mappings(self) -> int:
        return self.ledger.unrecorded_mappings

    def lookup_diagnostic(self, op: _NetworkOp, replay_scope: str, *, ledger: CostLedger | None = None) -> _PrimitiveLookup | None:
        """Explicit primitive-evidence read; never a production price or floor."""
        if self.primitives is None:
            return None
        ledger = self.ledger if ledger is None else ledger
        key = primitive_key(self.case, op, replay_scope, hardware=self.hardware)
        ledger.diagnostic_primitive_lookups += COUNT_STEP
        timing = self.primitives.lookup(key)
        ledger.diagnostic_primitive_hits += int(timing is not None)
        return {"key": key, "timing": timing}

    def price(self, op: _NetworkOp, replay_scope: str, *, ledger: CostLedger | None = None) -> OpCost:
        del replay_scope
        result = OpCost(op, None, _op_work_vector(op)[0])
        (self.ledger if ledger is None else ledger).account(result.basis)
        return result

    def record_service(self, curve: _ServiceCurve, basis: str, *, capacity_limited: bool = False, ledger: CostLedger | None = None) -> None:
        services = (self.ledger if ledger is None else ledger)._services
        current = services[curve.model_id] if curve.model_id in services else _ServiceUsage(curve)
        services[curve.model_id] = replace(
            current, queries=_increment(current.queries, basis), limited=current.limited + int(capacity_limited),
        )

    def record_mapping(self, mapping: Mapping[str, _MetadataValue], *, ledger: CostLedger | None = None) -> None:
        ledger = self.ledger if ledger is None else ledger
        key = json.dumps(mapping, sort_keys=True, separators=(",", ":"))
        if key in ledger._mappings:
            current = ledger._mappings[key]
            ledger._mappings[key] = replace(current, invocations=current.invocations + 1)
        elif len(ledger._mappings) < MAX_RECORDED_MAPPINGS:
            ledger._mappings[key] = _CountedDeclaration(dict(mapping))
        else:
            ledger.unrecorded_mappings += COUNT_STEP

    def record_invocation(self, record: Mapping[str, _MetadataValue], *, ledger: CostLedger | None = None) -> None:
        invocations = (self.ledger if ledger is None else ledger)._invocations
        key = _text(record["id"])
        if key in invocations:
            current = invocations[key]
            invocations[key] = replace(current, invocations=current.invocations + 1)
        else:
            invocations[key] = _CountedDeclaration(dict(record))

    def record_regime(
        self, model: Mapping[str, _MetadataValue], key: str, basis: str, *,
        duration_us: float | None = None, coordinate_values: Mapping[str, float] | None = None,
        response_basis: str | None = None, mismatched_axes: Sequence[str] = (),
        continuity_group: str | None = None, execution_mode: str | None = None,
        exterior_policy: str | None = None, issued_work: float | None = None,
        rate_flops_per_s: float | None = None, active_owners: int | None = None,
        stage: str | None = None, ledger: CostLedger | None = None,
    ) -> None:
        regimes = (self.ledger if ledger is None else ledger)._regimes
        record = regimes[key] if key in regimes else _RegimeUsage.from_model(key, model)
        duration = record.duration_us
        if duration_us is not None:
            duration = Slot.of(
                duration.value.include(duration_us) if duration.present else _Range(duration_us, duration_us)
            )
        regimes[key] = replace(
            record, queries=_increment(record.queries, basis), responses=_increment(record.responses, response_basis),
            groups=_increment(record.groups, continuity_group), modes=_increment(record.modes, execution_mode),
            policies=_increment(record.policies, exterior_policy), mismatches=record.mismatches + Counter(mismatched_axes),
            issued_work=Slot.of(max(record.issued_work.value_or(0.0), issued_work)) if issued_work is not None else record.issued_work,
            rate=Slot.of(float(rate_flops_per_s)) if rate_flops_per_s is not None else record.rate,
            owners=Slot.of(int(active_owners)) if active_owners is not None else record.owners,
            stage=Slot.of(stage) if stage is not None else record.stage,
            coordinates=_coordinates(record.coordinates, coordinate_values) if coordinate_values else record.coordinates,
            duration_us=duration, total_ms=record.total_ms + (duration_us / US_PER_MS if duration_us is not None else 0.0),
        )

    def record_joint_native(self, selection: _NativeExecution, reference_cost: OpCost, *, ledger: CostLedger | None = None) -> None:
        ledger = self.ledger if ledger is None else ledger
        if not isinstance(selection, _NativeSelection):
            raise ModelingError("cost_native_selection_invalid")
        declaration = selection.execution
        if declaration is None:
            raise ModelingError("cost_native_execution_required")
        key = (_text(declaration["native_kernel"]), _text(declaration["resource"]))
        current = ledger._joint_native[key] if key in ledger._joint_native else _JointUsage(dict(declaration))
        mode = self.case.runtime.graph_capture_mode
        has_prim = self.primitives is not None and any(
            self.primitives.lookup(primitive_key(self.case, reference_cost.op, s, hardware=self.hardware)) is not None
            for s in ((mode,) if mode == "none" else (mode, "none"))
        )
        ledger._joint_native[key] = current.record(selection, reference_cost, has_prim)
        ledger.counts[reference_cost.basis] -= COUNT_STEP
        ledger.account("joint_native_service")

    def summary(self, ledger: CostLedger | None = None) -> dict[str, _MetadataValue]:
        ledger = self.ledger if ledger is None else ledger
        regimes = ledger._regimes
        pt = self.primitive_table if isinstance(self.primitive_table, PrimitiveTable) else None
        pt_warnings = pt.warnings if pt is not None else ()
        calibration = [
            *([("calibrated_primitive_table_rescaled" if "primitive_table_rescaled_to_declared_die" in pt_warnings else "calibrated_primitive_table")] if pt is not None and pt.provenance.calibrated else []),
            *(["diagnostic_primitive_evidence_not_production"] if ledger.diagnostic_primitive_hits else []),
            *(["resource_service_curves"] if ledger._services else []),
        ]
        selected_bases = {"observable_response", "joint_native_service", "linear_outside_support"}
        selected_regimes = {r.rule_id for r in regimes.values() if selected_bases.intersection(r.queries)}
        queried_regimes = {r.rule_id for r in regimes.values() if set(r.queries) - {"physical_identity_mismatch"}}
        if any(r.rule_id in selected_regimes and r.response_kind != "roofline" for r in regimes.values()):
            calibration.append("observable_kernel_regimes")
        declared_regimes = [_text(rule["id"]) for rule in _service_regimes(self.case)]
        return {
            "operator_occurrences": dict(ledger.counts), "production_price_basis": "physical_work_only",
            "diagnostic_primitive_lookups": ledger.diagnostic_primitive_lookups,
            "diagnostic_primitive_hits": ledger.diagnostic_primitive_hits,
            "calibration": "+".join(calibration) if calibration else "none",
            "primitive_provenance": {
                "declared_sku": str(self.case.machine.sku) if self.case.machine.sku else "",
                "primitive_table_sku": pt.sku if pt is not None else None,
                "cann_version": pt.cann_version if pt is not None else None,
                "envelope_sha256": pt.envelope_sha256 if pt is not None else None, "warnings": list(pt_warnings),
            },
            "declared_parameter_sources": (),
            **({"invocation_models": [entry.to_wire() for entry in ledger._invocations.values()]} if ledger._invocations else {}),
            **({"service_models": [entry.to_wire() for entry in ledger._services.values()]} if ledger._services else {}),
            **({"service_regimes": [entry.to_wire() for entry in ledger._regimes.values()]} if regimes else {}),
            **({"joint_native_services": [entry.to_wire() for entry in ledger._joint_native.values()],
                "work_basis": "logical_and_analytical_reference; joint_native_queues_replace_selected_service"} if ledger._joint_native else {}),
            **({"regime_selection": {"declared": declared_regimes, "unmatched": sorted(set(declared_regimes) - queried_regimes), "unselected": sorted(set(declared_regimes) - selected_regimes)}} if declared_regimes else {}),
            **({"matrix_mappings": [entry.to_wire() for entry in ledger._mappings.values()], "unrecorded_mapping_invocations": ledger.unrecorded_mappings} if ledger._mappings else {}),
        }
