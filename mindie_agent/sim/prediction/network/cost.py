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

[Role] Combine physical work with the declared resource/phase supply.  Primitive
  observations are explicit diagnostics, never a production completion floor.
[Invariants] Physical FLOPs/bytes are never inflated to fit a measured latency.
  Ordinary ``price`` consumes physical work only.  A PrimitiveStore lookup is
  available only through ``lookup_diagnostic`` and never enters
  ``minimum_ms``.  A normalized T06 profile attached to the Case is exposed
  for the executor/recipe owner; this module does not invent a second service.
[Timeouts & Locks] Pure arithmetic; diagnostic store reads are indexed/cached.
[Side-Effect Policy] Pricing does not record measurements or start device work.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, TypedDict, runtime_checkable

from mindie_agent.sim.ir.bindings import (
    PrimitiveTableBinding,
    ResolvedHardwareEnv,
    canonical_json_value,
)
from mindie_agent.sim.prediction.program.primitives import (
    PrimitiveKey,
    PrimitiveStore,
    PrimitiveTiming,
)
from mindie_agent.sim.primitives.schema import PrimitiveTable
from mindie_agent.sim.schema.case import Case as CaseSpec
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware import Device, FrozenHardwareView
from mindie_agent.sim.schema.json_wire import (
    JsonTree,
    plain_json_object,
    plain_json_value,
    project_json,
    wire_mapping,
)
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.report import US_PER_MS
from mindie_agent.sim.schema.step import MS_PER_SECOND

from ..program.binding import _MetadataValue, _ServiceCurve

MAX_RECORDED_MAPPINGS = 32
MATRIX_FLOPS_REL_TOL = 1e-9


@dataclass(frozen=True)
class OpCost:
    op: OpSpec
    key: PrimitiveKey | None
    work: Mapping[str, float]

    @property
    def basis(self) -> str:
        return "analytic_work"


def _scope_heterogeneous_hardware(
    case: CaseSpec,
    op: OpSpec,
    hardware: Mapping[str, JsonTree],
) -> tuple[Mapping[str, JsonTree], str]:
    machine = case.machine
    architecture = machine.arch_family
    if machine.homogeneous:
        return hardware, architecture
    exec_dies: tuple[Device, ...] = ()
    occurrence = op.execution.lowering.occurrence
    if not occurrence.present:
        occurrence = op.execution.lowering.op_occ
    rank_val = occurrence.value.rank.value_or(-1) if occurrence.present else -1
    if rank_val >= 0:
        target_rank = int(rank_val)
        matched = tuple(die for die in machine.dies if int(die.rank) == target_rank)
        if matched:
            exec_dies = (matched[0],)
    if not exec_dies:
        parallel = case.runtime.parallel
        replica = occurrence.value.replica.value_or(0) if occurrence.present else 0
        stage = int(op.stage)
        total_replicas = max(1, int(parallel.external_dp) * int(parallel.dp))
        if 0 <= replica < total_replicas and 0 <= stage < int(parallel.pp):
            placement = machine.validate_placement(parallel)
            ranks = placement.stage_ranks(replica, stage)
            exec_dies = tuple(placement.die_for_rank(rank) for rank in ranks)
    if not exec_dies:
        return hardware, architecture
    by_rank: dict[int, Mapping[str, JsonTree]] = {}
    raw_dies = hardware.get("dies")
    if isinstance(raw_dies, Sequence) and not isinstance(raw_dies, str):
        for entry in raw_dies:
            if isinstance(entry, Mapping) and "rank" in entry:
                by_rank[int(_number(entry["rank"]))] = entry
    exec_payloads = [
        {k: v for k, v in (by_rank.get(int(die.rank)) or die.to_dict()).items() if k != "rank"}
        for die in exec_dies
    ]
    scoped_hardware = {
        **hardware,
        "execution_dies": exec_payloads,
        "execution_compute_peaks": [dict(die.compute_peaks) for die in exec_dies],
    }
    exec_arches = {str(die.arch_family) for die in exec_dies if die.arch_family}
    if len(exec_arches) == 1:
        architecture = next(iter(exec_arches))
    return scoped_hardware, architecture


def primitive_key(case: CaseSpec, op: OpSpec, replay_scope: str, *, hardware: Mapping[str, JsonTree] | None = None) -> PrimitiveKey:
    lowering = op.execution.lowering
    implementation: dict[str, JsonTree] = {
        "runtime": case.runtime.stack_impl,
        "revision": case.runtime.stack_version,
        "format": case.runtime.kernel_format,
        "kernel_bindings": plain_json_value(case.runtime.kernels),
        "graph": replay_scope or "none",
        "quantization": op.quant.weight_format.text_or(op.dtype),
        "axes": lowering.implementation.value_or(""),
    }
    if op.sharding.peer_traffic.present:
        implementation["peer_traffic"] = plain_json_value(canonical_json_value(op.sharding.peer_traffic.value))
    if not hardware:
        hardware = FrozenHardwareView.from_machine(case.machine).payload()
    hardware, architecture = _scope_heterogeneous_hardware(case, op, hardware)
    return PrimitiveKey.from_mapping(plain_json_object(wire_mapping(project_json({
        "hardware": hardware,
        "architecture": architecture,
        "implementation": implementation,
        "kernel": lowering.kernel.value.value if lowering.kernel.present else op.recipe,
        "family": op.family,
        "recipe": op.recipe,
        "phase": op.phase,
        "dtype": op.dtype or case.model.compute_dtype,
        "layout": op.layout,
        "shape": {
            "semantic": list(op.semantic_shape), "local": list(op.local_shape),
            "padded": list(op.padded_shape), "launch": list(op.launch_shape),
        },
        "work": {
            "flops": op.flops, "vector_ops": op.vector_ops,
            **({"matrix_flops": {term.dtype.value: term.flops for term in op.matrix_flops_typed} or dict(op.matrix_flops)} if op.matrix_flops else {}),
            "hbm_bytes": op.hbm_bytes, "mte2_bytes": op.mte2_bytes,
            "mte3_bytes": op.mte3_bytes, "link_bytes": op.link_bytes,
            "resource_work": plain_json_value(canonical_json_value(lowering.resource_work.value)) if lowering.resource_work.present else {},
        },
        "scope": "resource_phase" if op.execution.fusion.fusion_group_key.present else "device_kernel",
    }), "primitive_key_requires_mapping")))


def physical_pipe_capacities(hardware: ResolvedHardwareEnv) -> dict[str, float]:
    """Return chip-wide physical service supply in work units per millisecond."""
    if not hardware.microarch.present:
        return {}
    return {
        entry.pipe.value: hardware.chip_physical_upper_rate(entry.pipe.value) / MS_PER_SECOND
        for entry in hardware.microarch.value.pipe_rate_entries
    }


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
    row[field] = {**counts, key: int(_number(counts.get(key, 0))) + COUNT_STEP}


def _coordinates(
    row: dict[str, _MetadataValue], coords: Mapping[str, float],
) -> None:
    ranges: dict[str, Mapping[str, float]] = {}
    for name, raw in _mapping(row.get("coordinate_ranges")).items():
        bounds = _mapping(raw)
        ranges[name] = {"min": _number(bounds["min"]), "max": _number(bounds["max"])}
    for name, value in coords.items():
        bounds_for_axis = ranges.get(name, {})
        ranges[name] = {"min": min(bounds_for_axis.get("min", value), value),
                        "max": max(bounds_for_axis.get("max", value), value)}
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
    """Mutable diagnostic records owned by exactly one isolated execution.

    ``CostModel`` supplies immutable hardware/service declarations and pricing
    logic.  Counts of what was priced, recorded mappings/invocations/regimes
    and diagnostic primitive lookups live here, so an isolated row's ``basis``
    contains only its own records and the main graph cannot absorb later
    isolated-analysis counts.
    """

    __slots__ = (
        "counts", "services", "mappings", "unrecorded_mappings",
        "invocations", "regimes", "joint_native",
        "diagnostic_primitive_lookups", "diagnostic_primitive_hits",
    )

    def __init__(self) -> None:
        self.counts = {"measured_primitive": 0, "analytic_work": 0}
        self.services: dict[str, dict[str, _MetadataValue]] = {}
        self.mappings: dict[str, dict[str, _MetadataValue]] = {}
        self.unrecorded_mappings = 0
        self.invocations: dict[str, dict[str, _MetadataValue]] = {}
        self.regimes: dict[str, dict[str, _MetadataValue]] = {}
        self.joint_native: dict[tuple[str, str], dict[str, _MetadataValue]] = {}
        self.diagnostic_primitive_lookups = 0
        self.diagnostic_primitive_hits = 0

    def account(self, basis: str) -> None:
        self.counts[basis] = self.counts.get(basis, 0) + COUNT_STEP

    def summary(self, model: CostModel) -> dict[str, _MetadataValue]:
        return model.summary(self)


COUNT_STEP = 1


class CostModel:
    def __init__(
        self, case: CaseSpec, primitives: PrimitiveStore | None = None,
        *, hardware: FrozenHardwareView | None = None, ledger: CostLedger | None = None,
        primitive_table: PrimitiveTable | PrimitiveTableBinding | None = None,
    ) -> None:
        self.case = case
        # The store is retained only for explicit diagnostic reads.  It is not
        # consulted by price() and cannot set a production completion floor.
        self.primitives = primitives
        self.primitive_table = primitive_table
        if hardware is None:
            hardware = FrozenHardwareView.from_machine(case.machine)
        self.hardware_view = hardware
        self.hardware = hardware.payload()
        self.ledger = ledger if ledger is not None else CostLedger()

    @property
    def counts(self) -> dict[str, int]:
        return self.ledger.counts

    @property
    def services(self) -> dict[str, dict[str, _MetadataValue]]:
        return self.ledger.services

    @property
    def mappings(self) -> dict[str, dict[str, _MetadataValue]]:
        return self.ledger.mappings

    @property
    def unrecorded_mappings(self) -> int:
        return self.ledger.unrecorded_mappings

    @property
    def invocations(self) -> dict[str, dict[str, _MetadataValue]]:
        return self.ledger.invocations

    @property
    def regimes(self) -> dict[str, dict[str, _MetadataValue]]:
        return self.ledger.regimes

    @property
    def joint_native(self) -> dict[tuple[str, str], dict[str, _MetadataValue]]:
        return self.ledger.joint_native

    @property
    def diagnostic_primitive_lookups(self) -> int:
        return self.ledger.diagnostic_primitive_lookups

    @property
    def diagnostic_primitive_hits(self) -> int:
        return self.ledger.diagnostic_primitive_hits


    def lookup_diagnostic(self, op: OpSpec, replay_scope: str, *, ledger: CostLedger | None = None) -> _PrimitiveLookup | None:
        """Explicit primitive-evidence read; never a production price or floor."""
        if self.primitives is None:
            return None
        ledger = self.ledger if ledger is None else ledger
        key = primitive_key(self.case, op, replay_scope, hardware=self.hardware)
        ledger.diagnostic_primitive_lookups += COUNT_STEP
        timing = self.primitives.lookup(key)
        if timing is not None:
            ledger.diagnostic_primitive_hits += COUNT_STEP
        return {"key": key, "timing": timing}



    def price(self, op: OpSpec, replay_scope: str, *, ledger: CostLedger | None = None) -> OpCost:
        matrix = tuple((row.dtype.value, row.flops) for row in op.matrix_flops_typed) or op.matrix_flops
        matrix_sum = sum(float(value) for _, value in matrix)
        declared_flops = float(op.flops)
        if (matrix and declared_flops > 0.0
                and not math.isclose(matrix_sum, declared_flops,
                                     rel_tol=MATRIX_FLOPS_REL_TOL)):
            raise ValueError("matrix_precision_work_must_sum_to_operator_flops")
        cube_flops = matrix_sum if matrix else declared_flops
        work = {
            "cube": cube_flops, "vector": op.vector_ops, "hbm": op.hbm_bytes,
            "mte2": op.mte2_bytes, "mte3": op.mte3_bytes, "link": op.link_bytes,
        }
        for resource, declared in (
            ("mte1", op.execution.memory.mte1_bytes),
            ("fixpipe", op.quant.fixpipe_bytes),
        ):
            if declared.value_or(0.0):
                work[resource] = declared.value
        terms = op.execution.lowering.resource_work
        if terms.present:
            extra = terms.value
            for resource, amount in (
                ("cube", extra.total_aic_flops if cube_flops <= 0.0 else 0.0),
                ("vector", extra.total_aiv_ops), ("mte1", extra.mte1_bytes),
                ("mte2_aic", extra.mte2_aic_bytes), ("mte2_aiv", extra.mte2_aiv_bytes),
                ("mte3", extra.mte3_bytes), ("fixpipe", extra.fixpipe_bytes),
                ("hbm", extra.total_hbm_bytes), ("l2", extra.l2_bytes),
                ("link", extra.hccl_bytes), ("aicpu", extra.aicpu_ms),
                *((term.pipe, term.amount) for term in extra.extended),
                *((term.port.engine_resource_name, float(term.byte_count)) for term in extra.fabric_work),
            ):
                if amount:
                    work[resource] = work.get(resource, 0.0) + amount
        result = OpCost(op, None, {k: float(v) for k, v in work.items() if v})
        (self.ledger if ledger is None else ledger).account(result.basis)
        return result

    def record_service(self, curve: _ServiceCurve, basis: str, *, capacity_limited: bool = False, ledger: CostLedger | None = None) -> None:
        ledger = self.ledger if ledger is None else ledger
        services = ledger.services
        if curve.model_id not in services:
            data = curve.to_dict()
            queries: Mapping[str, int] = {}
            services[curve.model_id] = {
                "model_id": curve.model_id, "resource": curve.resource,
                "work_unit": curve.work_unit, "identity": data["identity"],
                "boundary": curve.boundary, "active_units": curve.active_units,
                "provenance": data["provenance"], "queries": queries,
                "capacity_limited_queries": 0,
            }
        record = services[curve.model_id]
        _count(record, "queries", basis)
        record["capacity_limited_queries"] = int(_number(record["capacity_limited_queries"])) + int(capacity_limited)

    def record_mapping(self, mapping: Mapping[str, _MetadataValue], *, ledger: CostLedger | None = None) -> None:
        import json
        ledger = self.ledger if ledger is None else ledger
        key = json.dumps(mapping, sort_keys=True, separators=(",", ":"))
        mappings = ledger.mappings
        if key in mappings:
            mappings[key]["invocations"] = int(_number(mappings[key]["invocations"])) + COUNT_STEP
        elif len(mappings) < MAX_RECORDED_MAPPINGS:
            mappings[key] = {**mapping, "invocations": COUNT_STEP}
        else:
            ledger.unrecorded_mappings += COUNT_STEP

    def record_invocation(self, record: Mapping[str, _MetadataValue], *, ledger: CostLedger | None = None) -> None:
        ledger = self.ledger if ledger is None else ledger
        key = _text(record["id"])
        invocations = ledger.invocations
        if key not in invocations:
            invocations[key] = {**record, "invocations": 0}
        invocations[key]["invocations"] = int(_number(invocations[key]["invocations"])) + COUNT_STEP

    def record_regime(
        self, model: Mapping[str, _MetadataValue], key: str, basis: str, *,
        duration_us: float | None = None, coordinate_values: Mapping[str, float] | None = None,
        response_basis: str | None = None, mismatched_axes: Sequence[str] = (),
        continuity_group: str | None = None, execution_mode: str | None = None,
        exterior_policy: str | None = None, issued_work: float | None = None,
        rate_flops_per_s: float | None = None, active_owners: int | None = None,
        stage: str | None = None, ledger: CostLedger | None = None,
    ) -> None:
        ledger = self.ledger if ledger is None else ledger
        queries: Mapping[str, int] = {}
        record = ledger.regimes.setdefault(key, {
            "model_id": key, **model, "queries": queries, "response_us_min": None,
            "response_us_max": None})
        _count(record, "queries", basis)
        for field, value in (
            ("response_relations", response_basis), ("response_bases", response_basis),
            ("continuity_groups", continuity_group), ("execution_modes", execution_mode),
            ("exterior_policies", exterior_policy),
        ):
            if value is not None:
                _count(record, field, value)
        if issued_work is not None:
            record["issued_work"] = max(_number(record.get("issued_work", 0.0)), issued_work)
        if rate_flops_per_s is not None:
            record["rate_flops_per_s"] = float(rate_flops_per_s)
        if active_owners is not None:
            record["active_owners"] = int(active_owners)
        if stage is not None:
            record["stage"] = str(stage)
        for axis in mismatched_axes:
            _count(record, "mismatched_axes", axis)
        if coordinate_values:
            _coordinates(record, coordinate_values)
        if duration_us is not None:
            prev_min, prev_max = record["response_us_min"], record["response_us_max"]
            record["response_us_min"] = duration_us if prev_min is None else min(_number(prev_min), duration_us)
            record["response_us_max"] = duration_us if prev_max is None else max(_number(prev_max), duration_us)
            duration_ms = duration_us / US_PER_MS
            record["response_ms_total"] = _number(record.get("response_ms_total", 0.0)) + duration_ms
            record["response_ms_max"] = max(_number(record.get("response_ms_max", 0.0)), duration_ms)

    def record_joint_native(self, selection: _NativeExecution, reference_cost: OpCost, *, ledger: CostLedger | None = None) -> None:
        ledger = self.ledger if ledger is None else ledger
        if not isinstance(selection, _NativeSelection):
            raise ModelingError("cost_native_selection_invalid")
        declaration = dict(selection.execution or {})
        counts = ledger.counts
        counts[reference_cost.basis] -= COUNT_STEP
        counts["joint_native_service"] = counts.get(
            "joint_native_service", 0) + COUNT_STEP
        key = _text(declaration["native_kernel"]), _text(declaration["resource"])
        reference_work: Mapping[str, float] = {}
        unmodeled: Sequence[str] = ["internal_resource_occupancy", "internal_buffer_occupancy"]
        row = ledger.joint_native.setdefault(key, {
            **declaration, "invocations": 0, "analytical_reference_work": reference_work,
            "replaced_primitive_count": 0,
            "execution_basis": "declared_joint_native_service_queue",
            "unmodeled": unmodeled})
        calls = int(_number(row["invocations"])) + COUNT_STEP
        row["invocations"] = calls
        has_primitive = False
        if self.primitives is not None:
            for scope in dict.fromkeys((self.case.runtime.graph_capture_mode, "none"), False):
                if self.primitives.lookup(primitive_key(self.case, reference_cost.op, scope, hardware=self.hardware)) is not None:
                    has_primitive = True
                    break
        row["replaced_primitive_count"] = int(_number(row["replaced_primitive_count"])) + int(has_primitive)
        if selection.rule_id is not None:
            _count(row, "rule_counts", selection.rule_id)
        rule_counts = _mapping(row.get("rule_counts"))
        rule_ids = sorted(rule_counts)
        row["rule_counts"] = {key: rule_counts[key] for key in rule_ids}
        row["rule_ids"] = rule_ids
        row["rule_id"] = rule_ids[0] if len(rule_ids) == 1 else None
        row["continuity_group"] = (selection.continuity_group if calls == 1
                                   or row.get("continuity_group") == selection.continuity_group
                                   else None)
        row["execution_mode"] = selection.mode
        if selection.response_basis is not None:
            _count(row, "response_bases", selection.response_basis)
        bases = _mapping(row.get("response_bases"))
        row["response_bases"] = {key: bases[key] for key in sorted(bases)}
        row["response_basis"] = next(iter(bases)) if len(bases) == 1 else None
        coords = dict(selection.coordinate_values or {})
        previous_coords = row.get("coordinate_values")
        row["coordinate_values"] = (
            coords if calls == 1 or (isinstance(previous_coords, Mapping) and previous_coords == coords) else None
        )
        _coordinates(row, coords)
        duration = selection.duration_ms
        row["response_duration_ms"] = (
            duration if calls == 1 or row.get("response_duration_ms") == duration else None)
        row["response_ms_min"] = min(_number(row.get("response_ms_min", duration)), duration)
        row["response_ms_max"] = max(_number(row.get("response_ms_max", duration)), duration)
        row["response_ms_total"] = _number(row.get("response_ms_total", 0.0)) + duration
        work = dict(_mapping(row["analytical_reference_work"]))
        for role, value in reference_cost.work.items():
            work[role] = _number(work.get(role, 0)) + value
        row["analytical_reference_work"] = work

    def summary(self, ledger: CostLedger | None = None) -> dict[str, _MetadataValue]:
        ledger = self.ledger if ledger is None else ledger
        counts, services = ledger.counts, ledger.services
        regimes, invocations = ledger.regimes, ledger.invocations
        mappings, joint_native = ledger.mappings, ledger.joint_native
        sources = next((value for key, value in reversed(self.case.runtime.metadata)
                        if key == "primitive_parameter_sources"), ())
        calibration = []
        pt = self.primitive_table if isinstance(self.primitive_table, PrimitiveTable) else None
        pt_warnings = pt.warnings if pt is not None else ()
        rescaled = "primitive_table_rescaled_to_declared_die" in pt_warnings
        if pt is not None and pt.provenance.calibrated:
            calibration.append(
                "calibrated_primitive_table_rescaled" if rescaled
                else "calibrated_primitive_table"
            )
        if ledger.diagnostic_primitive_hits:
            calibration.append("diagnostic_primitive_evidence_not_production")
        if sources:
            calibration.append("declared_primitive_service_parameters")
        if services:
            calibration.append("resource_service_curves")
        selected_regimes = {
            _text(r["id"]) for r in regimes.values()
            if (_mapping(r["queries"]).get("observable_response")
                or _mapping(r["queries"]).get("joint_native_service")
                or _mapping(r["queries"]).get("linear_outside_support"))}
        queried_regimes = {_text(r["id"]) for r in regimes.values()
                           if set(_mapping(r["queries"])) - {"physical_identity_mismatch"}}
        if any(_text(r["id"]) in selected_regimes and _mapping(r["response"]).get("kind") != "roofline"
               for r in regimes.values()):
            calibration.append("observable_kernel_regimes")
        raw_regimes = self.case.runtime.kernels.get("service_regimes", ())
        declared_regimes = [
            _text(row["id"]) for row in raw_regimes if isinstance(row, Mapping)
        ] if isinstance(raw_regimes, Sequence) and not isinstance(raw_regimes, str) else []
        primitive_provenance = {
            "declared_sku": str(self.case.machine.sku or ""),
            "primitive_table_sku": pt.sku if pt is not None else None,
            "cann_version": pt.cann_version if pt is not None else None,
            "envelope_sha256": pt.envelope_sha256 if pt is not None else None,
            "warnings": list(pt_warnings),
        }
        return {
            "operator_occurrences": dict(counts),
            "production_price_basis": "physical_work_only",
            "diagnostic_primitive_lookups": ledger.diagnostic_primitive_lookups,
            "diagnostic_primitive_hits": ledger.diagnostic_primitive_hits,
            "calibration": "+".join(calibration) or "none",
            "primitive_provenance": primitive_provenance,
            "declared_parameter_sources": sources,
            **({"invocation_models": list(invocations.values())} if invocations else {}),
            **({"service_models": list(services.values())} if services else {}),
            **({"service_regimes": list(regimes.values())} if regimes else {}),
            **({"joint_native_services": list(joint_native.values()),
                "work_basis": "logical_and_analytical_reference; joint_native_queues_replace_selected_service"}
               if joint_native else {}),
            **({"regime_selection": {"declared": declared_regimes,
                "unmatched": sorted(set(declared_regimes) - queried_regimes),
                "unselected": sorted(set(declared_regimes) - selected_regimes)}}
               if declared_regimes else {}),
            **({"matrix_mappings": list(mappings.values()),
                "unrecorded_mapping_invocations": ledger.unrecorded_mappings}
               if mappings else {}),
        }
