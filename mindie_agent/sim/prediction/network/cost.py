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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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
    wire_mapping,
)
from mindie_agent.sim.schema.report import US_PER_MS
from mindie_agent.sim.schema.runtime_contracts import Case as CaseSpec
from mindie_agent.sim.schema.step import MS_PER_SECOND

from ..fusion_regions import node_primary_dtype, node_primary_shape
from ..program.binding import _MetadataValue, _ServiceCurve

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
    if node.sharding.wire_bytes.present:
        return float(node.sharding.wire_bytes.value)
    if (terms := node.execution.lowering.resource_work).present and terms.value.hccl_bytes > 0.0:
        return float(terms.value.hccl_bytes)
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
    raw_dies = hardware.get("dies")
    by_rank = {int(_number(e["rank"])): e for e in raw_dies if isinstance(e, Mapping) and "rank" in e} if isinstance(raw_dies, Sequence) and not isinstance(raw_dies, str) else {}
    scoped_hardware = {
        **hardware,
        "execution_dies": [{k: v for k, v in (by_rank[int(d.rank)] if int(d.rank) in by_rank else d.to_dict()).items() if k != "rank"} for d in exec_dies],
        "execution_compute_peaks": [dict(d.compute_peaks) for d in exec_dies],
    }
    exec_arches = {str(d.arch_family) for d in exec_dies if d.arch_family}
    return scoped_hardware, (next(iter(exec_arches)) if len(exec_arches) == 1 else architecture)


def _work_logical(node: LogicalOpNode) -> tuple[dict[str, float], dict[str, float]]:
    work: dict[str, float] = {}
    matrix_map: dict[str, float] = {}
    if (terms := node.execution.lowering.resource_work).present:
        matrix_map = {str(dt): float(fl) for dt, fl in terms.value.aic_flops if fl}
        _add_resource_work(work, terms.value)
    for key, amount in (
        ("mte1", node.execution.memory.mte1_bytes.value_or(0.0)), ("fixpipe", node.quant.fixpipe_bytes.value_or(0.0)),
        ("hbm", node.execution.memory.cert_hbm_bytes.value_or(0.0)), ("link", _node_wire_bytes(node)),
    ):
        if key not in work and amount > 0.0:
            work[key] = float(amount)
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


@dataclass(frozen=True)
class OpCost:
    op: _NetworkOp
    key: PrimitiveKey | None
    work: Mapping[str, float]

    @property
    def basis(self) -> str:
        return "analytic_work"


def _key_fields_logical(case: CaseSpec, node: LogicalOpNode, impl: dict[str, JsonTree]) -> dict[str, JsonTree]:
    low = node.execution.lowering
    has_dt = bool(node.logical_outputs or node.logical_inputs or node.quant.output_dtype.present or node.quant.output_format.present)
    dtype = node.quant.compute_format.text_or(node_primary_dtype(node).value if has_dt else case.model.compute_dtype)
    impl.update(quantization=node.quant.weight_format.text_or(dtype), axes=low.implementation.value_or(""))
    if node.sharding.peer_traffic.present:
        impl["peer_traffic"] = plain_json_value(canonical_json_value(node.sharding.peer_traffic.value))
    work_vec, matrix_map = _work_logical(node)
    return {
        "kernel": low.kernel.value.value if low.kernel.present else (low.aclnn_symbol.value.value if low.aclnn_symbol.present else low.implementation.value_or(node.semantic_kind)),
        "family": _node_family_name(node), "recipe": low.implementation.value_or(low.abi_id.value_or("")), "phase": str(node.role), "dtype": dtype,
        "layout": "strided" if node.logical_attrs.view.value_or(False) else (node.ports.output_layout.value.format if node.ports.output_layout.present else ""),
        "shape": {"logical": list(_node_primary_shape(node))},
        "work": {**work_vec, **({"matrix_flops": matrix_map} if matrix_map else {}), "resource_work": plain_json_value(canonical_json_value(low.resource_work.value)) if low.resource_work.present else {}},
        "scope": "resource_phase" if node.execution.fusion.fusion_group_key.present else "device_kernel",
    }


def _key_fields_physical(case: CaseSpec, op: PhysicalKernelOp, impl: dict[str, JsonTree]) -> dict[str, JsonTree]:
    dtype = op.outputs[0].dtype.value if op.outputs else (op.inputs[0].dtype.value if op.inputs else case.model.compute_dtype)
    impl.update(quantization=dtype, axes=op.abi_binding.abi_id)
    dims = [op.spec.m, op.spec.n, op.spec.k] if isinstance(op.spec, MatrixKernelSpec) else (list(op.outputs[0].physical_shape) if op.outputs else (list(op.inputs[0].physical_shape) if op.inputs else []))
    work_vec, matrix_map = _work_physical(op)
    return {
        "kernel": op.abi_binding.abi_id if op.abi_binding.abi_id else (op.abi_binding.aclnn_symbol if op.abi_binding.aclnn_symbol else op.family),
        "family": str(op.family), "recipe": op.abi_binding.abi_id, "phase": "physical", "dtype": dtype,
        "layout": op.outputs[0].storage_format if op.outputs else (op.inputs[0].storage_format if op.inputs else ""),
        "shape": {"physical": dims}, "work": {**work_vec, **({"matrix_flops": matrix_map} if matrix_map else {})},
        "scope": "resource_phase" if op.region_members else "device_kernel",
    }


def primitive_key(case: CaseSpec, op: _NetworkOp, replay_scope: str, *, hardware: Mapping[str, JsonTree] | None = None) -> PrimitiveKey:
    hardware, architecture = _scope_heterogeneous_hardware(case, op, hardware if hardware else FrozenHardwareView.from_machine(case.machine).payload())
    impl: dict[str, JsonTree] = {
        "runtime": case.runtime.stack_impl, "revision": case.runtime.stack_version, "format": case.runtime.kernel_format,
        "kernel_bindings": plain_json_value(case.runtime.kernels), "graph": replay_scope if replay_scope else "none",
    }
    match op:
        case LogicalOpNode():
            extra = _key_fields_logical(case, op, impl)
        case PhysicalKernelOp():
            extra = _key_fields_physical(case, op, impl)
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


def _mapping(value: _MetadataValue) -> Mapping[str, _MetadataValue]:
    if isinstance(value, Mapping):
        return value
    return {}


def _count(row: dict[str, _MetadataValue], field: str, key: str) -> None:
    counts = _mapping(row.get(field))
    prev = int(_number(counts[key])) if key in counts else 0
    row[field] = {**counts, key: prev + COUNT_STEP}


def _coordinates(row: dict[str, _MetadataValue], coords: Mapping[str, float]) -> None:
    ranges: dict[str, Mapping[str, float]] = {
        name: {"min": _number(_mapping(raw)["min"]), "max": _number(_mapping(raw)["max"])}
        for name, raw in _mapping(row.get("coordinate_ranges")).items()
    }
    for name, value in coords.items():
        cur = ranges.get(name)
        ranges[name] = {"min": value if cur is None else min(cur["min"], value), "max": value if cur is None else max(cur["max"], value)}
    row["coordinate_ranges"] = ranges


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
        "counts", "services", "mappings", "unrecorded_mappings", "invocations",
        "regimes", "joint_native", "diagnostic_primitive_lookups", "diagnostic_primitive_hits",
    )

    def __init__(self) -> None:
        self.counts = {"measured_primitive": 0, "analytic_work": 0}
        self.services: dict[str, dict[str, _MetadataValue]] = {}
        self.mappings: dict[str, dict[str, _MetadataValue]] = {}
        self.invocations: dict[str, dict[str, _MetadataValue]] = {}
        self.regimes: dict[str, dict[str, _MetadataValue]] = {}
        self.joint_native: dict[tuple[str, str], dict[str, _MetadataValue]] = {}
        self.unrecorded_mappings = self.diagnostic_primitive_lookups = self.diagnostic_primitive_hits = 0

    def account(self, basis: str) -> None:
        self.counts[basis] = self.counts.get(basis, 0) + COUNT_STEP


def _consensus(row: Mapping[str, _MetadataValue], key: str, calls: int, value: _MetadataValue) -> _MetadataValue:
    return value if calls == 1 or row.get(key) == value else None


def _sorted_counts(row: dict[str, _MetadataValue], field: str, value: str | None) -> list[str]:
    if value is not None:
        _count(row, field, value)
    counts = _mapping(row.get(field))
    keys = sorted(counts)
    row[field] = {k: counts[k] for k in keys}
    return keys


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
        services = (self.ledger if ledger is None else ledger).services
        if curve.model_id not in services:
            data = curve.to_dict()
            queries: Mapping[str, int] = {}
            services[curve.model_id] = {
                "model_id": curve.model_id, "resource": curve.resource, "work_unit": curve.work_unit,
                "identity": data["identity"], "boundary": curve.boundary, "active_units": curve.active_units,
                "provenance": data["provenance"], "queries": queries, "capacity_limited_queries": 0,
            }
        record = services[curve.model_id]
        _count(record, "queries", basis)
        record["capacity_limited_queries"] = int(_number(record["capacity_limited_queries"])) + int(capacity_limited)

    def record_mapping(self, mapping: Mapping[str, _MetadataValue], *, ledger: CostLedger | None = None) -> None:
        ledger = self.ledger if ledger is None else ledger
        key = json.dumps(mapping, sort_keys=True, separators=(",", ":"))
        if key in ledger.mappings:
            ledger.mappings[key]["invocations"] = int(_number(ledger.mappings[key]["invocations"])) + COUNT_STEP
        elif len(ledger.mappings) < MAX_RECORDED_MAPPINGS:
            ledger.mappings[key] = {**mapping, "invocations": COUNT_STEP}
        else:
            ledger.unrecorded_mappings += COUNT_STEP

    def record_invocation(self, record: Mapping[str, _MetadataValue], *, ledger: CostLedger | None = None) -> None:
        invocations = (self.ledger if ledger is None else ledger).invocations
        key = _text(record["id"])
        row = invocations.setdefault(key, {**record, "invocations": 0})
        row["invocations"] = int(_number(row["invocations"])) + COUNT_STEP

    def record_regime(
        self, model: Mapping[str, _MetadataValue], key: str, basis: str, *,
        duration_us: float | None = None, coordinate_values: Mapping[str, float] | None = None,
        response_basis: str | None = None, mismatched_axes: Sequence[str] = (),
        continuity_group: str | None = None, execution_mode: str | None = None,
        exterior_policy: str | None = None, issued_work: float | None = None,
        rate_flops_per_s: float | None = None, active_owners: int | None = None,
        stage: str | None = None, ledger: CostLedger | None = None,
    ) -> None:
        queries: Mapping[str, int] = {}
        record = (self.ledger if ledger is None else ledger).regimes.setdefault(
            key, {"model_id": key, **model, "queries": queries, "response_us_min": None, "response_us_max": None},
        )
        for field, value in (
            ("queries", basis), ("response_relations", response_basis), ("response_bases", response_basis),
            ("continuity_groups", continuity_group), ("execution_modes", execution_mode), ("exterior_policies", exterior_policy),
        ):
            if value is not None:
                _count(record, field, value)
        if issued_work is not None:
            record["issued_work"] = max(_number(record["issued_work"]) if "issued_work" in record else 0.0, issued_work)
        for field, scalar in (("rate_flops_per_s", None if rate_flops_per_s is None else float(rate_flops_per_s)), ("active_owners", None if active_owners is None else int(active_owners)), ("stage", None if stage is None else str(stage))):
            if scalar is not None:
                record[field] = scalar
        for axis in mismatched_axes:
            _count(record, "mismatched_axes", axis)
        if coordinate_values:
            _coordinates(record, coordinate_values)
        if duration_us is not None:
            prev_min, prev_max = record["response_us_min"], record["response_us_max"]
            record["response_us_min"] = duration_us if prev_min is None else min(_number(prev_min), duration_us)
            record["response_us_max"] = duration_us if prev_max is None else max(_number(prev_max), duration_us)
            dms = duration_us / US_PER_MS
            record["response_ms_total"] = (_number(record["response_ms_total"]) if "response_ms_total" in record else 0.0) + dms
            record["response_ms_max"] = max(_number(record["response_ms_max"]) if "response_ms_max" in record else 0.0, dms)

    def record_joint_native(self, selection: _NativeExecution, reference_cost: OpCost, *, ledger: CostLedger | None = None) -> None:
        ledger = self.ledger if ledger is None else ledger
        if not isinstance(selection, _NativeSelection):
            raise ModelingError("cost_native_selection_invalid")
        declaration = dict(selection.execution) if selection.execution is not None else {}
        ledger.counts[reference_cost.basis] -= COUNT_STEP
        ledger.counts["joint_native_service"] = ledger.counts.get("joint_native_service", 0) + COUNT_STEP
        ref_work: Mapping[str, float] = {}
        unmodeled: Sequence[str] = ["internal_resource_occupancy", "internal_buffer_occupancy"]
        row = ledger.joint_native.setdefault((_text(declaration["native_kernel"]), _text(declaration["resource"])), {
            **declaration, "invocations": 0, "analytical_reference_work": ref_work, "replaced_primitive_count": 0,
            "execution_basis": "declared_joint_native_service_queue", "unmodeled": unmodeled,
        })
        calls = int(_number(row["invocations"])) + COUNT_STEP
        row["invocations"] = calls
        mode = self.case.runtime.graph_capture_mode
        has_prim = self.primitives is not None and any(
            self.primitives.lookup(primitive_key(self.case, reference_cost.op, s, hardware=self.hardware)) is not None
            for s in ((mode,) if mode == "none" else (mode, "none"))
        )
        row["replaced_primitive_count"] = int(_number(row["replaced_primitive_count"])) + int(has_prim)
        rule_ids = _sorted_counts(row, "rule_counts", selection.rule_id)
        bases = _sorted_counts(row, "response_bases", selection.response_basis)
        row["rule_ids"], row["rule_id"] = rule_ids, (rule_ids[0] if len(rule_ids) == 1 else None)
        row["response_basis"] = bases[0] if len(bases) == 1 else None
        row["continuity_group"] = _consensus(row, "continuity_group", calls, selection.continuity_group)
        row["execution_mode"] = selection.mode
        coords = dict(selection.coordinate_values) if selection.coordinate_values is not None else {}
        prev_coords = row.get("coordinate_values")
        row["coordinate_values"] = coords if calls == 1 or (isinstance(prev_coords, Mapping) and prev_coords == coords) else None
        _coordinates(row, coords)
        dur = selection.duration_ms
        row["response_duration_ms"] = _consensus(row, "response_duration_ms", calls, dur)
        row["response_ms_min"] = min(_number(row["response_ms_min"]) if "response_ms_min" in row else dur, dur)
        row["response_ms_max"] = max(_number(row["response_ms_max"]) if "response_ms_max" in row else dur, dur)
        row["response_ms_total"] = (_number(row["response_ms_total"]) if "response_ms_total" in row else 0.0) + dur
        work = dict(_mapping(row["analytical_reference_work"]))
        for role, value in reference_cost.work.items():
            work[role] = (_number(work[role]) if role in work else 0) + value
        row["analytical_reference_work"] = work

    def summary(self, ledger: CostLedger | None = None) -> dict[str, _MetadataValue]:
        ledger = self.ledger if ledger is None else ledger
        regimes = ledger.regimes
        pt = self.primitive_table if isinstance(self.primitive_table, PrimitiveTable) else None
        pt_warnings = pt.warnings if pt is not None else ()
        calibration = [
            *([("calibrated_primitive_table_rescaled" if "primitive_table_rescaled_to_declared_die" in pt_warnings else "calibrated_primitive_table")] if pt is not None and pt.provenance.calibrated else []),
            *(["diagnostic_primitive_evidence_not_production"] if ledger.diagnostic_primitive_hits else []),
            *(["resource_service_curves"] if ledger.services else []),
        ]
        selected_regimes = {_text(r["id"]) for r in regimes.values() if any(_mapping(r["queries"]).get(k) for k in ("observable_response", "joint_native_service", "linear_outside_support"))}
        queried_regimes = {_text(r["id"]) for r in regimes.values() if set(_mapping(r["queries"])) - {"physical_identity_mismatch"}}
        if any(_text(r["id"]) in selected_regimes and _mapping(r["response"]).get("kind") != "roofline" for r in regimes.values()):
            calibration.append("observable_kernel_regimes")
        raw_regimes = self.case.runtime.kernels.get("service_regimes")
        declared_regimes = [_text(r["id"]) for r in raw_regimes if isinstance(r, Mapping)] if isinstance(raw_regimes, Sequence) and not isinstance(raw_regimes, str) else []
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
            **({"invocation_models": list(ledger.invocations.values())} if ledger.invocations else {}),
            **({"service_models": list(ledger.services.values())} if ledger.services else {}),
            **({"service_regimes": list(regimes.values())} if regimes else {}),
            **({"joint_native_services": list(ledger.joint_native.values()),
                "work_basis": "logical_and_analytical_reference; joint_native_queues_replace_selected_service"} if ledger.joint_native else {}),
            **({"regime_selection": {"declared": declared_regimes, "unmatched": sorted(set(declared_regimes) - queried_regimes), "unselected": sorted(set(declared_regimes) - selected_regimes)}} if declared_regimes else {}),
            **({"matrix_mappings": list(ledger.mappings.values()), "unrecorded_mapping_invocations": ledger.unrecorded_mappings} if ledger.mappings else {}),
        }
