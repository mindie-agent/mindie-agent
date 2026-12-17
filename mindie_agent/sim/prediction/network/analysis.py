# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Network efficiency, occurrence DAGs and hardware scaling.

[Role] Aggregate operator work, report physical critical-path bounds and
  construct hardware-scaled cases.
[Invariants] Occurrence reports preserve multiplicity, realized dependencies
  and resource identities. Scaling preserves the case's modeling boundary.
[Timeouts & Locks] Uses the simulator's evaluation context and active deadline.
[Side-Effect Policy] Analysis reads input records and scaling returns a new
  case when rates or capacity change.
"""
from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, NotRequired, TypeAlias, TypedDict, TypeVar

from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.ir.bindings import OccurrenceKey, cached_canonical_sha256, parse_soc_arch
from mindie_agent.sim.ir.leaf_specs import MatrixKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.origin_receipt import EvaluatedKernelReceipt, EvaluatedOriginReceipt
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonValue, LookupResult, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import (
    JsonTree,
    PlainJsonValue,
    plain_json_object,
    plain_json_value,
    project_json,
    wire_array,
    wire_mapping,
)
from mindie_agent.sim.schema.report import US_PER_MS
from mindie_agent.sim.schema.runtime_contracts import Case as CaseSpec
from mindie_agent.sim.schema.step import Phase, Scope, StepRequest

from ..execution.operator_replay import operator_costs_logical
from ..fusion_regions import node_primary_dtype
from ..graph_analysis import graph_costs
from ..operator_analysis import target_graphs_logical
from ..program.physical_key import normalize_reference
from ..structure import parse_case
from ..structure_types import LogicalTargetGraphSet, consume_target_declaration
from .cost import _node_primary_shape, physical_pipe_capacities
from .peaks import (
    _BOUNDS,
    _KINDS,
    DEFAULT_CONTEXT,
    DEFAULT_SEQUENCES,
    DEFAULT_TOKENS,
    _analyze_operator,
    _array,
    _cv_overlap,
    _integer,
    _invocation_bounds,
    _op_native_call_id,
    _OperatorMetrics,
    _OperatorRow,
    _optional_integer,
    _optional_number,
    _OriginExecution,
    _pairs,
    _PricedExecution,
    _record,
    _ReportedOp,
    _split_link_namespace,
    _stage_peaks,
    _StagePeaks,
    _validate_geometry,
    _wire_float,
    _wire_text,
    _Work,
    legacy_service_regime_diagnostics,
    resolve_efficiency_scope,
)
from .peaks import (
    scale_case_hardware as scale_case_hardware,
)
from .resource_attribution import (
    PhysicalWorkGraph,
    PhysicalWorkNode,
    RooflineTargets,
    _decode_occurrence,
    _LinkService,
    _Occurrence,
    _occurrence_graph,
    _OccurrenceService,
    _ResourceIdentity,
    _stage_exposure,
    critical_path_roofline,
    physical_resource_supply,
)

if TYPE_CHECKING:
    from ..evaluation import EvaluationContext

_OCCURRENCE_IDENTITY = re.compile(r"(?<![\w.])s(\d+)\.l(\d+)")
_WORK_SIGNATURE_PRECISION_DIGITS = 6
_PIPE_EQUIV_TOL = 1e-12
_DURATION_MATCH_REL_TOL = 1e-9
_SITE_RESOURCE_PREFIX = MappingProxyType({
    "cube": "matrix",
    "vector": "vector",
    "hbm": "memory",
    "link": "link",
})


@dataclass(frozen=True, slots=True)
class _PipeService:
    cube_ms: float = field(default_factory=float)
    vector_ms: float = field(default_factory=float)
    hbm_ms: float = field(default_factory=float)
    link_ms: float = field(default_factory=float)
    other_non_hbm_ms: float = field(default_factory=float)
    fixed_ms: float = field(default_factory=float)
    minimum_ms: float = field(default_factory=float)
    dominant_link_resource: str | None = None
    link_service_by_resource: Mapping[str, float] = field(default_factory=dict)

    def executed(
        self, analytical: bool, cube: float | None, vector: float | None, hbm: float | None, link: float | None,
    ) -> _PipeService:
        if analytical:
            return _PipeService(fixed_ms=self.fixed_ms, minimum_ms=self.minimum_ms)
        return replace(
            self, cube_ms=self.cube_ms if cube is None else cube,
            vector_ms=self.vector_ms if vector is None else vector, hbm_ms=self.hbm_ms if hbm is None else hbm,
            link_ms=self.link_ms if link is None else link,
        )


@dataclass(frozen=True, slots=True)
class _PipeMetrics:
    pipes: _PipeService
    duration_ms: float
    row_replica: int
    is_cross_replica_collective: bool
    stage: int
    layer: int
    op_id: str
    physical_id: str
    family: str
    recipe: str
    program: str
    phase: str
    dtype: str
    local_shape: tuple[int, ...]
    native_call_id: str


@dataclass(frozen=True, slots=True)
class _ServiceRow:
    metrics: _PipeMetrics
    execution: _PipeService
    serviced: Mapping[str, float]
    occurrences: int
    total_ms: float
    work: _Work

    @classmethod
    def from_analysis(cls, row: _OperatorMetrics) -> _ServiceRow:
        priced = row.details if isinstance(row.details, _PricedExecution) else None
        pipes = _PipeService(
            row.t_cube_ideal_ms, row.t_vec_ideal_ms, row.t_hbm_ideal_ms, row.t_link_ideal_ms,
            priced.t_other_non_hbm_ms if priced else 0.0, row.fixed_ms, row.minimum_ms,
            priced.dominant_link_resource if priced else None, priced.link_service_by_resource if priced else {},
        )
        metrics = _PipeMetrics(
            pipes, row.duration_ms, row.replica, priced.is_cross_replica_collective if priced else False,
            row.stage, row.layer, row.op_id, row.physical_id, row.family, row.recipe, row.program,
            row.phase, row.dtype, row.local_shape, priced.native_call_id if priced else "",
        )
        executed = pipes.executed(
            row.work_basis == "analytical_reference", priced.t_cube_exec_ms, priced.t_vec_exec_ms,
            priced.t_hbm_exec_ms, priced.t_link_exec_ms,
        ) if priced else pipes
        return cls(
            metrics, executed, {}, row.occurrences, row.total_ms,
            _Work(row.flops, row.vector_ops, row.hbm_bytes, row.link_bytes),
        )

    @classmethod
    def from_wire(
        cls, /, *, operator: JsonTree = None, occurrences: JsonTree = 1, duration_ms: JsonTree = None,
        total_ms: JsonTree = None, t_cube_ideal_ms: JsonTree = None, t_vec_ideal_ms: JsonTree = None,
        t_hbm_ideal_ms: JsonTree = None, t_link_ideal_ms: JsonTree = None, t_cube_exec_ms: JsonTree = None,
        t_vec_exec_ms: JsonTree = None, t_hbm_exec_ms: JsonTree = None, t_link_exec_ms: JsonTree = None,
        t_other_non_hbm_ms: JsonTree = None, fixed_ms: JsonTree = None, minimum_ms: JsonTree = None,
        dominant_link_resource: JsonTree = None, link_service_by_resource: JsonTree = None,
        work_basis: JsonTree = None, basis: JsonTree = None, joint_native_service: JsonTree = None,
        serviced: JsonTree = None, replica: JsonTree = 0, native_call_id: JsonTree = "",
        is_cross_replica_collective: JsonTree = False, isolation_boundary: JsonTree = None,
        physical_id: JsonTree = "", program: JsonTree = "", **fields: JsonTree,
    ) -> _ServiceRow:
        count = _integer(occurrences)
        if isinstance(occurrences, bool) or count < 1:
            raise ModelingError(f"operator_occurrences_must_be_positive:{occurrences}")
        total = _optional_number(total_ms)
        duration = _wire_float(duration_ms, total.value_or(0.0) / count)
        nested = operator is not None and operator is not JsonNull.NULL
        op = _ReportedOp.from_wire(**({**fields, **_record(operator)} if nested else fields))
        call_id = _wire_text(native_call_id)
        if not call_id and nested:
            call_id = _op_native_call_id(op)
        analyzed = any(value is not None and value is not JsonNull.NULL for value in (
            t_cube_ideal_ms, t_vec_ideal_ms, t_hbm_ideal_ms, t_link_ideal_ms,
        ))
        bounds = _invocation_bounds(**_record(basis)) if not analyzed else EMPTY_SLOT
        pipes = _PipeService(
            _wire_float(t_cube_ideal_ms), _wire_float(t_vec_ideal_ms), _wire_float(t_hbm_ideal_ms),
            _wire_float(t_link_ideal_ms), _wire_float(t_other_non_hbm_ms),
            bounds.value.startup_ms if bounds.present else _wire_float(fixed_ms),
            bounds.value.minimum_ms if bounds.present else _wire_float(minimum_ms),
            _wire_text(dominant_link_resource) or None, _number_map(link_service_by_resource),
        )
        metrics = _PipeMetrics(
            pipes, duration, _integer(replica), is_cross_replica_collective is True
            or isolation_boundary == "complete_collective_cohort",
            op.stage, op.layer, op.op_id, _wire_text(physical_id), op.family, op.recipe,
            _wire_text(program), op.phase, op.dtype, op.local_shape, call_id,
        )

        def optional_time(value: JsonTree) -> float | None:
            return None if value is None or value is JsonNull.NULL else _wire_float(value)

        executed = pipes.executed(
            work_basis == "analytical_reference", optional_time(t_cube_exec_ms), optional_time(t_vec_exec_ms),
            optional_time(t_hbm_exec_ms), optional_time(t_link_exec_ms),
        )
        joint = joint_native_service is not JsonNull.NULL and bool(joint_native_service)
        return cls(metrics, executed, {} if analyzed or joint else _number_map(serviced),
                   count, total.value_or(duration * count), op.work)


@dataclass(frozen=True, slots=True)
class _ReplayResource:
    resource: str
    unit: str | None
    work: float
    capacity_per_ms: float
    capacity_bound_ms: float
    busy_ms: float

    @classmethod
    def from_wire(
        cls, /, *, resource: JsonTree, unit: JsonTree = None, work: JsonTree = None,
        capacity_per_ms: JsonTree = None, capacity_bound_ms: JsonTree = None,
        busy_ms: JsonTree = None, **_other: JsonTree,
    ) -> _ReplayResource:
        return cls(
            _wire_text(resource), None if unit is None or unit is JsonNull.NULL else str(unit),
            _wire_float(work), _wire_float(capacity_per_ms), _wire_float(capacity_bound_ms),
            max(0.0, _wire_float(busy_ms)),
        )


@dataclass(frozen=True, slots=True)
class _Timeline:
    occurrence: _Occurrence
    op_id: str
    stage: int
    layer: int
    norm_id: str
    physical_id: str = ""
    family: str = ""
    recipe: str = ""
    program: str = ""
    phase: str = ""
    call_id: str = ""
    dtype: str = ""
    dimensions: tuple[int, ...] = ()
    ready: Slot[float] = EMPTY_SLOT
    complete: Slot[float] = EMPTY_SLOT
    isolated: Slot[float] = EMPTY_SLOT
    elapsed: float = 0.0

    @classmethod
    def from_wire(
        cls, entry: _Occurrence, /, *, op_id: JsonTree = None, layer: JsonTree = None,
        physical_id: JsonTree = None, family: JsonTree = None, recipe: JsonTree = None,
        program: JsonTree = None, phase: JsonTree = None, native_call: JsonTree = None,
        dtype: JsonTree = None, local_shape: JsonTree = None, ready_ms: JsonTree = None,
        complete_ms: JsonTree = None, isolated_ms: JsonTree = None, elapsed_ms: JsonTree = None,
        **_other: JsonTree,
    ) -> _Timeline:
        name = _wire_text(op_id)
        match = _OCCURRENCE_IDENTITY.search(name)
        stage = entry.stage.value_or(int(match.group(1)) if match else 0)
        layer_idx = _optional_integer(layer)
        index = layer_idx.value_or(int(match.group(2)) if match else 0)
        normalized = normalize_reference(name, stage, index) if match or layer_idx.present else name
        native = _record(native_call)
        typed = _record(native["typed"]) if "typed" in native else {}
        shapes = _record(typed["shapes"]) if "shapes" in typed else {}
        if (local_shape is None or local_shape is JsonNull.NULL) and "local" in shapes:
            local_shape = shapes["local"]
        if (dtype is None or dtype is JsonNull.NULL) and "dtype" in typed:
            dtype = typed["dtype"]
        return cls(
            entry, name, stage, index, normalized, _wire_text(physical_id), _wire_text(family),
            _wire_text(recipe), _wire_text(program), _wire_text(phase),
            _wire_text(native["call_id"]) if "call_id" in native else "", _wire_text(dtype),
            tuple(map(_integer, _array(local_shape))), _optional_number(ready_ms),
            _optional_number(complete_ms), _optional_number(isolated_ms), _wire_float(elapsed_ms),
        )


@dataclass(frozen=True, slots=True)
class _AnalysisGraph:
    duration_ms: float
    timeline: tuple[_Timeline, ...]
    boundary: str
    input_ready_ms: float = field(default_factory=float)
    complete_ms: float = field(default_factory=float)
    resources: tuple[_ReplayResource, ...] = ()
    isolated: Slot[tuple[_ServiceRow, ...]] = EMPTY_SLOT
    isolated_ms: float = field(default_factory=float)
    operator_occurrences: int = 0
    accel_status: JsonTree = None
    engine_backend: JsonTree = None

    @classmethod
    def from_wire(
        cls, /, *, duration_ms: JsonTree = None, timeline: JsonTree = None, resources: JsonTree = None,
        input_ready_ms: JsonTree = None, complete_ms: JsonTree = None, boundary: JsonTree = "device_graph",
        isolated: JsonTree = None, operator_occurrences: JsonTree = 0,
        accel_status: JsonTree = None, engine_backend: JsonTree = None, **_other: JsonTree,
    ) -> _AnalysisGraph:
        used: set[str] = set()
        rows = tuple(
            _Timeline.from_wire(_decode_occurrence(i, used, **row), **row)
            for i, row in enumerate(_mapping_rows(timeline))
        )
        source = _record(isolated)
        isolated_rows: Slot[tuple[_ServiceRow, ...]] = EMPTY_SLOT
        if isolated is not None and isolated is not JsonNull.NULL:
            isolated_rows = Slot.of(tuple(_ServiceRow.from_wire(**row) for row in _mapping_rows(source["operators"]))
                                    if "operators" in source else ())
        duration = _wire_float(duration_ms)
        return cls(
            duration, rows, _wire_text(boundary), _wire_float(input_ready_ms), _wire_float(complete_ms, duration),
            tuple(_ReplayResource.from_wire(**row) for row in _mapping_rows(resources)),
            isolated_rows, _wire_float(source["operator_sum_ms"]) if "operator_sum_ms" in source else 0.0,
            _integer(operator_occurrences), accel_status, engine_backend,
        )


@dataclass(frozen=True, slots=True)
class _OccurrenceIndex:
    op_id: dict[tuple[int | None, str], list[_PipeMetrics]] = field(default_factory=dict)
    physical_id: dict[tuple[int | None, int, str], list[_PipeMetrics]] = field(default_factory=dict)
    norm_call: dict[tuple[int | None, int, str, str, str, str, str, str], list[_PipeMetrics]] = field(default_factory=dict)
    call: dict[tuple[int | None, int, str, str, str, str, str], list[_PipeMetrics]] = field(default_factory=dict)
    norm_shape: dict[tuple[int | None, int, str, str, str, str, str, str, tuple[int, ...]], list[_PipeMetrics]] = field(default_factory=dict)
    norm_meta: dict[tuple[int | None, int, str, str, str, str, str], list[_PipeMetrics]] = field(default_factory=dict)
    replicas: set[int] = field(default_factory=set)


_BucketKey = TypeVar("_BucketKey")
_PipeProfile = tuple[str, str, str, str, str, str, str, str, str | None, tuple[tuple[str, str], ...]]


def _mapping_rows(value: JsonTree) -> Iterable[Mapping[str, JsonTree]]:
    for item in _array(value):
        yield _record(item)


def _number_map(value: JsonTree) -> dict[str, float]:
    return {key: _wire_float(item) for key, item in _record(value).items()}


def _graph_resource_rates(
    graph: _AnalysisGraph | None, physical_pipe_rates: Mapping[str, float] | None = None,
) -> dict[str, float]:
    rates: dict[str, float] = {}
    if graph is not None:
        for resource in graph.resources:
            name, cap = resource.resource, resource.capacity_per_ms
            if name and cap > 0.0:
                physical = physical_resource_supply(name, physical_pipe_rates) if physical_pipe_rates else None
                rates[name] = cap if physical is None else physical
    return rates


def _raw_serviced_pipes(row: _ServiceRow, rate_by_resource: Mapping[str, float]) -> _PipeService:
    serviced = row.serviced
    cube_ms = vector_ms = hbm_ms = link_ms = other_non_hbm_ms = 0.0
    dominant_link: str | None = None
    link_service_by_resource: dict[str, float] = {}
    for raw_name in sorted(serviced):
        amount = serviced[raw_name]
        if amount <= 0.0:
            continue
        name = str(raw_name)
        if name.startswith(("scheduler@", "native_call_service")):
            continue
        split = _split_link_namespace(name)
        if split is not None and split[1].startswith("sdma_flow:"):
            svc_ms = amount
        else:
            rate = LookupResult.find(rate_by_resource, name).value_or(0.0)
            if rate <= 0.0:
                continue
            svc_ms = amount / rate
        if name.startswith(("memory@", "gm_hbm")):
            hbm_ms = max(hbm_ms, svc_ms)
        elif name.startswith("matrix@"):
            cube_ms = max(cube_ms, svc_ms)
        elif name.startswith("vector@"):
            vector_ms = max(vector_ms, svc_ms)
        elif split is not None or name.startswith("ub_inj:") or ":ub_inj:" in name:
            link_service_by_resource[name] = svc_ms
            if svc_ms > link_ms:
                link_ms = svc_ms
                dominant_link = name
        else:
            other_non_hbm_ms = max(other_non_hbm_ms, svc_ms)
    return _PipeService(
        cube_ms, vector_ms, hbm_ms, link_ms, other_non_hbm_ms,
        row.metrics.pipes.fixed_ms, row.metrics.pipes.minimum_ms, dominant_link, link_service_by_resource,
    )


def _pipe_profile_key(metrics: _PipeMetrics) -> _PipeProfile:
    service = metrics.pipes
    return (
        f"{service.cube_ms:.12g}", f"{service.vector_ms:.12g}",
        f"{service.hbm_ms:.12g}", f"{service.link_ms:.12g}",
        f"{service.other_non_hbm_ms:.12g}", f"{service.fixed_ms:.12g}",
        f"{service.minimum_ms:.12g}", f"{metrics.duration_ms:.12g}",
        service.dominant_link_resource,
        tuple((k, f"{v:.12g}") for k, v in sorted(service.link_service_by_resource.items())),
    )


def _record_bucket(
    buckets: dict[_BucketKey, list[_PipeMetrics]],
    key: _BucketKey,
    metrics: _PipeMetrics,
) -> None:
    entries = buckets.setdefault(key, [])
    sig = _pipe_profile_key(metrics)
    if not any(_pipe_profile_key(existing) == sig for existing in entries):
        entries.append(metrics)


def _build_occurrence_index(
    operator_rows: Sequence[_ServiceRow], graph_report: _AnalysisGraph, *,
    prefer_executed: bool = False, physical_pipe_rates: Mapping[str, float] | None = None,
) -> _OccurrenceIndex:
    """Index actual operator profiles without merging distinct layer shapes."""
    rates = _graph_resource_rates(graph_report, physical_pipe_rates)
    index = _OccurrenceIndex()
    for row in operator_rows:
        pipes = _raw_serviced_pipes(row, rates) if row.serviced else row.execution if prefer_executed else row.metrics.pipes
        metrics = replace(row.metrics, pipes=pipes)
        op_id = metrics.op_id
        if not op_id:
            continue
        rep, stage, layer = metrics.row_replica, metrics.stage, metrics.layer
        index.replicas.add(rep)
        norm_id = normalize_reference(op_id, stage, layer)
        family, recipe, program, phase = (
            metrics.family, metrics.recipe, metrics.program, metrics.phase
        )
        call_id, dtype, shape = metrics.native_call_id, metrics.dtype, metrics.local_shape
        for rep_key in (rep, None):
            _record_bucket(index.op_id, (rep_key, op_id), metrics)
            if metrics.physical_id:
                _record_bucket(index.physical_id, (rep_key, stage, metrics.physical_id), metrics)
            if call_id:
                _record_bucket(index.norm_call, (rep_key, stage, norm_id, family, recipe, program, phase, call_id), metrics)
                _record_bucket(index.call, (rep_key, stage, family, recipe, program, phase, call_id), metrics)
            if shape:
                _record_bucket(index.norm_shape, (rep_key, stage, norm_id, family, recipe, program, phase, dtype, shape), metrics)
            _record_bucket(index.norm_meta, (rep_key, stage, norm_id, family, recipe, program, phase), metrics)
    return index


def _pick_unambiguous(
    candidates: Sequence[_PipeMetrics] | None,
    item: _Timeline,
) -> _PipeMetrics | None:
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    if item.isolated.present:
        target = item.isolated.value
        tol = max(_PIPE_EQUIV_TOL, _DURATION_MATCH_REL_TOL * max(1.0, abs(target)))
        matches = [cand for cand in candidates if abs(cand.duration_ms - target) <= tol]
        if len(matches) == 1:
            return matches[0]
    return None


def _match_for_replica_scope(
    item: _Timeline, index: _OccurrenceIndex, rep_key: int | None, phys_id: str,
) -> _PipeMetrics | None:
    op_id, stage, norm_id = item.op_id, item.stage, item.norm_id
    family, recipe, program, phase = item.family, item.recipe, item.program, item.phase
    call_id, dtype, shape = item.call_id, item.dtype, item.dimensions
    buckets: list[Sequence[_PipeMetrics] | None] = [index.op_id.get((rep_key, op_id))]
    if phys_id:
        buckets.append(index.physical_id.get((rep_key, stage, phys_id)))
    if call_id:
        buckets.append(index.norm_call.get((rep_key, stage, norm_id, family, recipe, program, phase, call_id)))
        buckets.append(index.call.get((rep_key, stage, family, recipe, program, phase, call_id)))
    if shape:
        buckets.append(index.norm_shape.get((rep_key, stage, norm_id, family, recipe, program, phase, dtype, shape)))
    buckets.append(index.norm_meta.get((rep_key, stage, norm_id, family, recipe, program, phase)))
    for candidates in buckets:
        if (chosen := _pick_unambiguous(candidates, item)) is not None:
            return chosen
    return None


def _match_timeline_item(
    item: _Timeline, index: _OccurrenceIndex, op_physical_ids: Mapping[tuple[int, str], str] | None = None,
) -> _PipeMetrics | None:
    if not item.op_id:
        return None
    replica = item.occurrence.replica
    physical = item.physical_id
    if not physical and op_physical_ids:
        physical = LookupResult.find(op_physical_ids, (replica.value_or(0), item.op_id)).value_or("")
    if replica.present:
        chosen = _match_for_replica_scope(item, index, replica.value, physical)
        if chosen is not None or replica.value in index.replicas:
            return chosen
    if not physical and op_physical_ids:
        physical = LookupResult.find(op_physical_ids, (0, item.op_id)).value_or("")
    return _match_for_replica_scope(item, index, None, physical)


def _scope_link_identity(
    name: str,
    *,
    rep: int,
    stage: int,
    matched: _PipeMetrics,
) -> str:
    is_cohort_priced = matched.is_cross_replica_collective
    same_replica = matched.row_replica == rep
    if not is_cohort_priced and same_replica:
        return str(name)
    return f"{name}@r{rep}:s{stage}"


def _scoped_service(item: _Occurrence, matched: _PipeMetrics | None, *, executed: bool) -> _OccurrenceService:
    """Bind a measured service to the occurrence's replica and stage."""
    service = item.service
    if matched is None:
        return service
    pipes = matched.pipes
    rep, stage = item.replica.value_or(0), item.stage.value_or(0)
    identities, links = service.identities, service.links
    explicit = {entry.resource for entry in identities}
    if item.replica.present or item.stage.present:
        def identity(role: str, prefix: str) -> str:
            if role == "link" and pipes.dominant_link_resource:
                return _scope_link_identity(pipes.dominant_link_resource, rep=rep, stage=stage, matched=matched)
            return f"{prefix}@r{rep}:s{stage}"

        identities += tuple(
            _ResourceIdentity(role, identity(role, prefix))
            for role, prefix in _SITE_RESOURCE_PREFIX.items() if role not in explicit
        )
    if not executed and "link" not in explicit and not links.value_or(()) and pipes.link_service_by_resource:
        links = Slot.of(tuple(
            _LinkService(_scope_link_identity(name, rep=rep, stage=stage, matched=matched), duration)
            for name, duration in sorted(pipes.link_service_by_resource.items()) if duration > 0
        ))
    return _OccurrenceService(
        Slot.of(pipes.cube_ms), Slot.of(pipes.vector_ms), Slot.of(pipes.hbm_ms), Slot.of(pipes.link_ms),
        identities, links,
    )


def _services(rows: Sequence[Mapping[str, JsonTree]] | None) -> tuple[_ServiceRow, ...]:
    return tuple(_ServiceRow.from_wire(**row) for row in rows) if rows else ()


def occurrence_work_graph(
    graph_report: Mapping[str, JsonTree] | None, operator_rows: Sequence[Mapping[str, JsonTree]],
    *, op_physical_ids: Mapping[tuple[int, str], str] | None = None,
    physical_pipe_rates: Mapping[str, float] | None = None,
) -> PhysicalWorkGraph | None:
    """Realized occurrence DAG with physical service fields and site identities."""
    if not graph_report:
        return None
    return _ideal_graph(_AnalysisGraph.from_wire(**graph_report), _services(operator_rows), op_physical_ids, physical_pipe_rates)


def _ideal_graph(
    graph: _AnalysisGraph | None, rows: Sequence[_ServiceRow],
    ids: Mapping[tuple[int, str], str] | None, rates: Mapping[str, float] | None,
) -> PhysicalWorkGraph | None:
    if graph is None or not graph.timeline:
        return None
    index = _build_occurrence_index(rows, graph, physical_pipe_rates=rates)
    occurrences: list[_Occurrence] = []
    for item in graph.timeline:
        matched = _match_timeline_item(item, index, ids)
        entry = item.occurrence
        if matched is not None:
            entry = replace(entry, service=_scoped_service(entry, matched, executed=False), fixed_ms=matched.pipes.fixed_ms)
        occurrences.append(entry)
    return _occurrence_graph(occurrences)


def _causal_split(timeline: Sequence[_Timeline], input_ready_ms: float) -> Iterable[tuple[float, float, float]]:
    """Per-row causal wait, executed service and absolute release offset."""
    complete = {row.occurrence.node_id: row.complete.value for row in timeline if row.complete.present}
    for item in timeline:
        if item.ready.present and item.complete.present:
            ready, done = item.ready.value, item.complete.value
            floor = max(
                (complete[pred] for pred in item.occurrence.predecessors.value_or(()) if pred in complete),
                default=input_ready_ms,
            )
            yield max(0.0, ready - floor), max(0.0, done - max(ready, floor)), max(0.0, ready - input_ready_ms)
        else:
            yield 0.0, max(0.0, item.elapsed), 0.0


def _unique_aux_id(base: str, suffix: str, used: set[str]) -> str:
    candidate = f"{base}:{suffix}"
    while candidate in used:
        candidate = f"{candidate}#"
    used.add(candidate)
    return candidate


def _executed_stage_rows(
    item: _Occurrence, preds: tuple[str, ...], matched: _PipeMetrics | None, elapsed: float, used: set[str],
) -> tuple[_Occurrence, ...]:
    scoped = _scoped_service(item, matched, executed=True)

    def stage(
        node: str, parents: tuple[str, ...], cube: float, vector: float, memory: float, link: float,
        fixed: float, launch: float,
    ) -> _Occurrence:
        return replace(
            item, node_id=node, predecessors=Slot.of(parents), fixed_ms=fixed, launch_ms=launch,
            service=_OccurrenceService(
                Slot.of(cube), Slot.of(vector), Slot.of(memory), Slot.of(link), scoped.identities, scoped.links,
            ),
        )

    node_id = item.node_id
    if matched is None:
        return (stage(node_id, preds, 0.0, 0.0, 0.0, 0.0, elapsed, elapsed),)
    pipes = matched.pipes
    cube = min(max(0.0, pipes.cube_ms), elapsed)
    vec = min(max(0.0, pipes.vector_ms), elapsed)
    hbm = min(max(0.0, pipes.hbm_ms), elapsed)
    link = min(max(0.0, pipes.link_ms), elapsed)
    other = min(max(0.0, pipes.other_non_hbm_ms), elapsed)
    fixed_in = min(max(0.0, pipes.fixed_ms), elapsed)
    min_in = min(max(0.0, pipes.minimum_ms), elapsed)
    non_hbm_floor = min(elapsed, max(min_in, fixed_in + max(cube, vec, link, other)))
    zero_h = min(elapsed, max(non_hbm_floor, elapsed - hbm))
    exposed_h = max(0.0, elapsed - zero_h)
    if exposed_h > _PIPE_EQUIV_TOL and zero_h > _PIPE_EQUIV_TOL:
        pre_id = _unique_aux_id(node_id, "non_hbm", used)
        h_cov = min(max(0.0, hbm - exposed_h), max(cube, vec))
        return (
            stage(pre_id, preds, cube, vec, h_cov, link, max(0.0, zero_h - max(cube, vec, link)), zero_h),
            stage(node_id, (pre_id,), 0.0, 0.0, exposed_h, 0.0, 0.0, 0.0),
        )
    if exposed_h > _PIPE_EQUIV_TOL:
        return (stage(node_id, preds, 0.0, 0.0, exposed_h, 0.0, max(0.0, elapsed - exposed_h), 0.0),)
    h_cov = min(hbm, max(cube, vec))
    return (stage(node_id, preds, cube, vec, h_cov, link, max(0.0, elapsed - max(cube, vec, link)), elapsed),)


def executed_occurrence_work_graph(
    graph_report: Mapping[str, JsonTree] | None, operator_rows: Sequence[Mapping[str, JsonTree]],
    *, op_physical_ids: Mapping[tuple[int, str], str] | None = None,
) -> PhysicalWorkGraph | None:
    """Reconcile the realized occurrence DAG with the Engine's executed spans."""
    if not graph_report:
        return None
    return _executed_graph(_AnalysisGraph.from_wire(**graph_report), _services(operator_rows), op_physical_ids)


def _executed_graph(
    graph: _AnalysisGraph, rows: Sequence[_ServiceRow], ids: Mapping[tuple[int, str], str] | None,
) -> PhysicalWorkGraph | None:
    if not graph.timeline:
        return None
    index = _build_occurrence_index(rows, graph, prefer_executed=True)
    used = {item.occurrence.node_id for item in graph.timeline}
    occurrences: list[_Occurrence] = []
    for item, (wait, elapsed, release) in zip(
        graph.timeline, _causal_split(graph.timeline, graph.input_ready_ms), strict=True,
    ):
        entry = item.occurrence
        preds = entry.predecessors.value_or(())
        if wait > _PIPE_EQUIV_TOL and release > _PIPE_EQUIV_TOL:
            rel_id = _unique_aux_id(entry.node_id, "release", used)
            occurrences.append(_Occurrence(rel_id, Slot.of(()), fixed_ms=release, launch_ms=release))
            preds = (*preds, rel_id)
        matched = _match_timeline_item(item, index, ids)
        occurrences.extend(_executed_stage_rows(entry, preds, matched, elapsed, used))
    return _occurrence_graph(occurrences)


class _OccurrenceRoofline(TypedDict):
    critical_path_ideal_ms: float
    critical_path_target_ms: float
    physical_ideal_ms: float
    resource_totals: dict[str, float]
    resource_cut_bounds: dict[str, float]
    critical_path_nodes: tuple[str, ...]
    occurrence_nodes: int
    basis: str


def occurrence_critical_path(
    graph_report: Mapping[str, JsonTree] | None, operator_rows: Sequence[Mapping[str, JsonTree]],
    *, graph: PhysicalWorkGraph | None = None,
) -> _OccurrenceRoofline | None:
    """Critical-path roofline over actual timeline occurrences, never grouped rows."""
    if graph is None:
        graph = occurrence_work_graph(graph_report, operator_rows)
    if graph is None:
        return None
    roofline = critical_path_roofline(graph, RooflineTargets(cube=1.0, vector=1.0, hbm=1.0, link=1.0))
    return {
        "critical_path_ideal_ms": roofline.critical_path_ideal_ms,
        "critical_path_target_ms": roofline.critical_path_target_ms,
        "physical_ideal_ms": roofline.physical_ideal_ms,
        "resource_totals": dict(roofline.resource_totals),
        "resource_cut_bounds": dict(roofline.resource_cut_bounds),
        "critical_path_nodes": tuple(roofline.critical_path_nodes),
        "occurrence_nodes": len(graph.nodes),
        "basis": "actual_execution_occurrences_with_realized_dependency_edges",
    }


OCCURRENCE_DAG_SCHEMA = "mindie-sim.occurrence-dag/1"


def _export_occurrence_dag(graph: PhysicalWorkGraph | None) -> dict[str, JsonTree] | None:
    """Serialize the realized occurrence DAG as public node/edge rows."""
    if graph is None:
        return None
    return {
        "schema": OCCURRENCE_DAG_SCHEMA,
        "nodes": tuple((
            str(n.node_id), float(n.cube_ms), float(n.vector_ms), float(n.hbm_ms), float(n.link_ms),
            float(n.launch_ms), float(n.fixed_ms), tuple(str(b) for b in n.predecessors), int(n.occurrences),
            tuple((str(r), str(i)) for r, i in n.resource_ids),
            tuple((str(i), float(s)) for i, s in n.link_services),
        ) for n in graph.nodes),
        "edges": tuple((str(b), str(a)) for b, a in graph.edges),
    }


def _occurrence_dag_graph(payload: JsonTree) -> PhysicalWorkGraph | None:
    """Rebuild the realized occurrence DAG from its public node/edge form."""
    record = _record(payload)
    if "schema" not in record or record["schema"] != OCCURRENCE_DAG_SCHEMA:
        return None
    nodes = []
    for raw_node in _array(record["nodes"]):
        match _array(raw_node):
            case [node_id, cube, vector, hbm, link, launch, fixed, preds, count, ids, *rest]:
                nodes.append(PhysicalWorkNode(
                    node_id=str(node_id), cube_ms=float(_efficiency_number(cube)),
                    vector_ms=float(_efficiency_number(vector)), hbm_ms=float(_efficiency_number(hbm)),
                    link_ms=float(_efficiency_number(link)), launch_ms=float(_efficiency_number(launch)),
                    fixed_ms=float(_efficiency_number(fixed)),
                    predecessors=tuple(str(p) for p in _array(preds)),
                    occurrences=int(_efficiency_number(count)),
                    resource_ids=tuple((str(r), str(i)) for r, i in _pairs(ids)),
                    link_services=tuple((str(i), float(_efficiency_number(s))) for i, s in _pairs(rest[0] if rest else None)),
                ))
            case _:
                raise ModelingError("efficiency_occurrence_dag_node_invalid")
    return PhysicalWorkGraph(tuple(nodes), tuple((str(b), str(a)) for b, a in _pairs(record["edges"])))


def _analyze_operator_rows(
    rows: Sequence[_OperatorRow], parsed: CaseSpec, obs_map: Mapping[str, float],
    pmu_map: Mapping[str, Mapping[str, float]], resource_rates: Mapping[str, float] | None = None,
) -> list[_OperatorMetrics]:
    analyzed_list: list[_OperatorMetrics] = []
    peaks_by_site: dict[tuple[int, int], _StagePeaks] = {}
    for row in rows:
        op, physical = row.op, row.physical_id
        site = row.replica, op.stage
        if site not in peaks_by_site:
            peaks_by_site[site] = _stage_peaks(parsed, op.stage, row.replica)
        sources = (op.op_id, physical, f"{op.family}:{op.recipe}")
        observed = next((obs_map[key] for key in sources if key in obs_map), None)
        pmu = next((pmu_map[key] for key in sources if key in pmu_map), None)
        analyzed_list.append(_analyze_operator(row, parsed, peaks_by_site[site], observed, pmu, resource_rates))
    return analyzed_list


_RECEIPT_BOUNDS = MappingProxyType({
    "aic": "cube_bound", "aiv": "vector_bound", "hbm": "memory_bound", "l2": "memory_bound",
    "link": "link_bound", "host_dma": "link_bound",
})


_PureNetworkOp: TypeAlias = LogicalOpNode | PhysicalKernelOp


def _op_id(op: _PureNetworkOp) -> str:
    return op.occurrence_key[-1] if isinstance(op, PhysicalKernelOp) else op.op_id


def _op_identity(op: _PureNetworkOp) -> str:
    match op:
        case PhysicalKernelOp():
            return op.kernel_sha256
        case LogicalOpNode():
            return cached_canonical_sha256(op)


def _op_has_kernel_group(op: _PureNetworkOp) -> bool:
    match op:
        case PhysicalKernelOp():
            return bool(op.region_members)
        case LogicalOpNode():
            return op.execution.lowering.kernel_group.present


def _receipt_source_fields(
    source: _PureNetworkOp | None, kernel: EvaluatedKernelReceipt, op_id: str, default_dtype: str,
    *, layer_idx: int | None = None,
) -> tuple[str, str, int, str, tuple[int, ...]]:
    match source:
        case None:
            return kernel.implementation_id, op_id, (0 if layer_idx is None else layer_idx), default_dtype, ()
        case LogicalOpNode():
            has_dt = bool(source.logical_outputs or source.logical_inputs or source.quant.output_dtype.present or source.quant.output_format.present)
            dtype = source.quant.compute_format.text_or(node_primary_dtype(source).value if has_dt else default_dtype)
            return source.execution.lowering.implementation.value_or(kernel.implementation_id), cached_canonical_sha256(source), source.layer_idx, dtype, _node_primary_shape(source)
        case PhysicalKernelOp():
            label = kernel.implementation_id if kernel.implementation_id else source.abi_binding.abi_id
            dtype = source.outputs[0].dtype.value if source.outputs else (source.inputs[0].dtype.value if source.inputs else default_dtype)
            shape = (source.spec.m, source.spec.n, source.spec.k) if isinstance(source.spec, MatrixKernelSpec) else (source.outputs[0].logical_shape if source.outputs else (source.inputs[0].logical_shape if source.inputs else ()))
            return label, source.kernel_sha256, (0 if layer_idx is None else layer_idx), dtype, shape


def _receipt_operator_row(
    kernel: EvaluatedKernelReceipt, source: _PureNetworkOp | None, case: CaseSpec, phase: str,
    observed: Mapping[str, float], pmu: Mapping[str, Mapping[str, float]],
    *, layer_idx: int | None = None,
) -> _OperatorMetrics:
    replica, stage, rank, op_id = kernel.occurrence_key
    recipe, physical, layer, dtype, local_shape = _receipt_source_fields(
        source, kernel, op_id, case.model.compute_dtype, layer_idx=layer_idx,
    )
    recipe_key = f"{kernel.family}:{recipe}"
    baseline_ms = kernel.duration_us / US_PER_MS
    if op_id in observed:
        duration_ms = observed[op_id]
    elif physical in observed:
        duration_ms = observed[physical]
    elif recipe_key in observed:
        duration_ms = observed[recipe_key]
    else:
        duration_ms = baseline_ms
    if isinstance(duration_ms, bool) or not isinstance(duration_ms, (int, float)) or not math.isfinite(duration_ms) or duration_ms < 0:
        raise ValueError(f"operator_duration_must_be_nonnegative_finite:{duration_ms}")
    denom_ms = max(duration_ms, 1e-12)
    cube_ms, vec_ms = kernel.mfu * baseline_ms, kernel.vec_mfu * baseline_ms
    hbm_ms, link_ms = kernel.mbu * baseline_ms, kernel.link_util * baseline_ms
    work = kernel.issued_work
    kind = (
        "cv_fused" if kernel.compute_ops and kernel.vector_ops else "cube" if kernel.compute_ops
        else "vector" if kernel.vector_ops else "communication" if kernel.link_bytes else "memory_only"
    )
    bound = _RECEIPT_BOUNDS.get(kernel.bound_type, "launch_bound")
    cv_overlap: float | None = None
    if kind == "cv_fused":
        cv_overlap = kernel.cv_overlap_ratio
        counters = pmu[op_id] if op_id in pmu else (pmu[physical] if physical in pmu else pmu.get(recipe_key))
        if counters is not None and any(k in counters for k in ("aic_mac_time_us", "aiv_vec_time_us", "compute_span_us")):
            cv_overlap = _cv_overlap(counters, cube_ms, vec_ms, duration_ms, 0.0, cube_ms + vec_ms)
    roofline_ms = kernel.l_star_us / US_PER_MS
    return _OperatorMetrics(
        physical, op_id, kernel.family, recipe, replica=replica, program=kernel.implementation_id, phase=phase,
        stage=stage, layer=layer, dtype=dtype, local_shape=local_shape, occurrences=1, duration_ms=duration_ms,
        total_ms=duration_ms, fixed_ms=0.0, minimum_ms=0.0, work_basis=kernel.traffic_basis,
        flops=kernel.compute_ops, matrix_flops=dict(work.value.aic_flops) if work.present else {},
        vector_ops=kernel.vector_ops, hbm_bytes=kernel.hbm_total_bytes,
        mte1_bytes=work.value.mte1_bytes if work.present else 0.0,
        mte2_bytes=work.value.mte2_aic_bytes + work.value.mte2_aiv_bytes if work.present else 0.0,
        mte3_bytes=work.value.mte3_bytes if work.present else 0.0, link_bytes=kernel.link_bytes,
        t_cube_ideal_ms=cube_ms, t_vec_ideal_ms=vec_ms, t_hbm_ideal_ms=hbm_ms, t_link_ideal_ms=link_ms,
        roofline_ideal_ms=roofline_ms, cube_mfu=cube_ms / denom_ms if kernel.compute_ops else None,
        vec_mfu=vec_ms / denom_ms if kernel.vector_ops else None,
        mbu=hbm_ms / denom_ms if kernel.hbm_total_bytes else None,
        link_util=link_ms / denom_ms if kernel.link_bytes else None, roofline_efficiency=roofline_ms / denom_ms,
        operator_kind=kind, dominant_bound=bound,
        cv_dominant_bound=f"cv_{bound}" if kind == "cv_fused" else None,
        cv_roofline_efficiency=roofline_ms / denom_ms if kind == "cv_fused" else None,
        cv_compute_share_ratio=vec_ms / (cube_ms + vec_ms) if kind == "cv_fused" and cube_ms + vec_ms else None,
        cv_overlap_ratio=cv_overlap,
        details=_OriginExecution(
            rank=rank, start_ms=kernel.start_us / US_PER_MS, exposed_ms=kernel.exposed_us / US_PER_MS,
            hbm_read_bytes=kernel.hbm_read_bytes, hbm_write_bytes=kernel.hbm_write_bytes,
            l2_hit_bytes=kernel.l2_hit_bytes, bound_type=kernel.bound_type,
        ),
    )


def _receipt_graph_report(
    plan: PhysicalKernelPlan, receipt: EvaluatedOriginReceipt, timeline_replicas: Iterable[int] | None,
) -> _AnalysisGraph:
    replicas = None if timeline_replicas is None else set(timeline_replicas)
    node_ids: dict[OccurrenceKey, str] = {}
    predecessors: dict[OccurrenceKey, list[str]] = {}
    for kernel in receipt.kernels:
        replica, stage, rank, op_id = key = kernel.occurrence_key
        if replicas is not None and replica not in replicas:
            continue
        node_ids[key] = f"r{replica}:s{stage}:d{rank}:{op_id}"
        predecessors[key] = []
    keys = {(key[0], key[-1]): key for key in node_ids}
    streams: dict[tuple[int, int, int, int], str] = {}
    for _, kernels in plan.kernels_by_rank:
        for physical_kernel in kernels:
            replica, stage, rank, _ = key = physical_kernel.occurrence_key
            if key not in node_ids:
                continue
            preds = predecessors[key]
            for dep in (*physical_kernel.data_deps, *physical_kernel.control_deps):
                if (source := keys.get((replica, dep))) is not None and source != key:
                    preds.append(node_ids[source])
            stream = replica, stage, rank, physical_kernel.stream_id
            if stream in streams:
                preds.append(streams[stream])
            streams[stream] = node_ids[key]
    for edge in receipt.stream_sync_edges:
        src, dst = edge.src_occurrence_key, edge.dst_occurrence_key
        if src != dst and src in node_ids and dst in node_ids:
            predecessors[dst].append(node_ids[src])
    timeline: list[_Timeline] = []
    for kernel in receipt.kernels:
        replica, stage, rank, name = key = kernel.occurrence_key
        if key not in node_ids:
            continue
        identities = tuple(_ResourceIdentity(role, f"{prefix}@d{rank}") for role, prefix in _SITE_RESOURCE_PREFIX.items())
        entry = _Occurrence(
            node_ids[key], Slot.of(tuple(predecessors[key])), _OccurrenceService(identities=identities),
            Slot.of(replica), Slot.of(stage),
        )
        match = _OCCURRENCE_IDENTITY.search(name)
        layer = int(match.group(2)) if match else 0
        timeline.append(_Timeline(
            entry, name, stage, layer, normalize_reference(name, stage, layer) if match else name,
            family=kernel.family, ready=Slot.of(kernel.start_us / US_PER_MS),
            complete=Slot.of((kernel.start_us + kernel.duration_us) / US_PER_MS), elapsed=kernel.duration_us / US_PER_MS,
        ))
    duration = receipt.summary.step_span_us / US_PER_MS
    return _AnalysisGraph(duration, tuple(timeline), "evaluated_origin_receipt", complete_ms=duration)


def _receipt_attribution(receipt: EvaluatedOriginReceipt, timeline_available: bool) -> dict[str, JsonTree]:
    summary = receipt.summary
    return {
        "schema": "mindie-sim.attribution/1", "boundary": "evaluated_origin_receipt",
        "timeline_available": timeline_available, "span_ms": summary.step_span_us / US_PER_MS,
        "active_span_ms": summary.active_span_us / US_PER_MS,
        "work_ms": sum(kernel.duration_us for kernel in receipt.kernels) / US_PER_MS,
        "work_occurrences": len(receipt.kernels),
        "work_basis": "evaluated_kernel_occurrences",
        "wait_ms": summary.idle_or_wait_ns / (US_PER_MS * US_PER_MS),
        "busy_ms": None, "resource_service": [], "service_utilization_by_role": {},
        "exposed_ms": {
            "cube": summary.exposed_cube_us / US_PER_MS,
            "vector": summary.exposed_vector_us / US_PER_MS,
            "hbm": summary.exposed_hbm_us / US_PER_MS,
            "link": summary.exposed_comm_us / US_PER_MS,
            "aicpu": summary.exposed_aicpu_us / US_PER_MS,
            "host": summary.exposed_host_bubble_us / US_PER_MS,
        },
        "critical_path": {"work_path_ms": summary.l_star_critical_path_us / US_PER_MS,
                          "basis": "evaluated_origin_receipt"},
        "exposed_hbm_fixed_plan_ms": None,
    }


_InputValue = TypeVar("_InputValue")
_PhysicalIds = Mapping[tuple[int, str], str]


def _report_value(value: _InputValue) -> JsonTree:
    return plain_json_value(project_json(value))


def _json_row(value: _InputValue) -> dict[str, JsonTree]:
    return dict(plain_json_object(wire_mapping(project_json(value), "efficiency_report_row_must_be_mapping")))


def _graph_projection(report: Mapping[str, _InputValue]) -> _AnalysisGraph:
    fields = ("duration_ms", "timeline", "resources", "input_ready_ms", "complete_ms",
              "boundary", "isolated", "operator_occurrences", "accel_status", "engine_backend")
    return _AnalysisGraph.from_wire(**{key: _report_value(report[key]) for key in fields if key in report})


def _operator_rows(value: _InputValue) -> list[Mapping[str, JsonTree]]:
    rows = wire_array(project_json(value), "efficiency_operator_rows_must_be_array")
    return [plain_json_object(wire_mapping(row, "efficiency_operator_row_must_be_mapping")) for row in rows]


class _OperatorReport(TypedDict):
    operators: Sequence[Mapping[str, JsonTree]]
    _all_replica_operators: NotRequired[Sequence[Mapping[str, JsonTree]]]
    _op_physical_ids: NotRequired[_PhysicalIds]


def _read_physical_ids(value: _PhysicalIds) -> _PhysicalIds:
    ids: dict[tuple[int, str], str] = {}
    for key, physical in value.items():
        match key, physical:
            case ((int(replica), str(op_id)), str(identity)):
                ids[replica, op_id] = identity
            case _:
                raise TypeError("efficiency_physical_id_entry_invalid")
    return ids


def _efficiency_number(value: _InputValue) -> int | float:
    match value:
        case int() | float():
            return value
        case str():
            return float(value)
    raise TypeError(f"efficiency_numeric_value_required:{value!r}")


def _physical_pipe_rates(case: CaseSpec, graph_report: _AnalysisGraph | None) -> dict[str, float]:
    if graph_report is None or not graph_report.resources:
        return {}
    from mindie_agent.sim.backends.abi_registry import registered_soc_archs
    from mindie_agent.sim.hub.hardware_env import resolve_hardware_env

    machine = case.machine
    if not machine.sku or not machine.dies or not machine.homogeneous:
        return {}
    if parse_soc_arch(machine.arch_family) not in registered_soc_archs():
        return {}
    # The legacy graph already carries the actual replay rate. Resolve supply
    # from the case declaration, including any explicit hardware scaling.
    return physical_pipe_capacities(resolve_hardware_env(machine, mode="disabled"))


_OperatorRows = Sequence[_OperatorMetrics]
_ReplicaGraphs: TypeAlias = Mapping[int, Sequence[_PureNetworkOp]]
_PrecomputedGraph: TypeAlias = tuple[_ReplicaGraphs, CaseSpec, _AnalysisGraph]


def _efficiency_inputs(
    case: CaseSpec, *, phase: str, tokens: int, context: int, sequences: int, scope: str,
    operator_report: _OperatorReport | None, graph_report: _AnalysisGraph | None,
    precomputed_graph: _PrecomputedGraph | None, observed_durations_ms: Mapping[str, float] | None,
    pmu_by_op: Mapping[str, Mapping[str, float]] | None, run_graph: bool,
    evaluation_context: EvaluationContext | None, timeline_replicas: Iterable[int] | None,
    admission_mode: SimulationAdmissionMode,
) -> tuple[_OperatorRows, _OperatorRows, _AnalysisGraph | None, _PhysicalIds | None, EvaluatedOriginReceipt | None]:
    obs_map, pmu_map = observed_durations_ms or {}, pmu_by_op or {}
    if operator_report is None and precomputed_graph is None:
        from mindie_agent.sim.hub.spine import CanonicalOriginSpine

        step_phase: Phase = "prefill" if phase == "prefill" else "decode"
        step_scope: Scope = "body" if scope == "body" else "model"
        request = StepRequest(step_phase, tokens, context, sequences, step_scope, admission_mode=admission_mode)
        table = evaluation_context.bindings.primitive_table if evaluation_context is not None else None
        plan, receipt, logical_ranks = CanonicalOriginSpine.analyze_network_efficiency(
            case, request, primitive_table=Slot.of(table) if table is not None else Slot(),
        )
        logical_by_id: dict[tuple[int, str], LogicalOpNode] = {
            (replica, node.op_id): node for replica, nodes in logical_ranks for node in nodes
        }
        region_layers: dict[tuple[int, str], int] = {
            (reg.replica, oid): reg.layer
            for reg in plan.semantic_regions
            for oid in reg.op_ids
        }
        physical_by_key: dict[OccurrenceKey, PhysicalKernelOp] = {
            pk.occurrence_key: pk for _, kernels in plan.kernels_by_rank for pk in kernels
        }
        analyzed: list[_OperatorMetrics] = []
        for kernel in receipt.kernels:
            replica = kernel.occurrence_key[0]
            src_key = (replica, kernel.occurrence_key[-1])
            logical_src = logical_by_id.get(src_key)
            phys_src = physical_by_key.get(kernel.occurrence_key)
            src: _PureNetworkOp | None = logical_src if logical_src is not None else phys_src
            resolved_layer: int | None
            if logical_src is not None:
                resolved_layer = logical_src.layer_idx
            elif phys_src is not None:
                resolved_layer = next(
                    (
                        logical_by_id[replica, lid].layer_idx
                        for lid in phys_src.source_logical_ids
                        if (replica, lid) in logical_by_id
                    ),
                    region_layers.get(src_key),
                )
            else:
                resolved_layer = region_layers.get(src_key)
            analyzed.append(
                _receipt_operator_row(kernel, src, case, phase, obs_map, pmu_map, layer_idx=resolved_layer)
            )
        if graph_report is None and run_graph:
            graph_report = _receipt_graph_report(plan, receipt, timeline_replicas)
        return analyzed, analyzed, graph_report, None, receipt

    if operator_report is not None:
        all_raw_rows = _declared_rows(operator_report["operators"])
        extra_source = all_raw_rows
        if "_all_replica_operators" in operator_report:
            extra_source = _declared_rows(operator_report["_all_replica_operators"])
        op_physical_ids = (
            _read_physical_ids(operator_report["_op_physical_ids"]) if "_op_physical_ids" in operator_report else None
        )
    else:
        assert precomputed_graph is not None
        precomputed_ops, auto_graph = _fast_operator_and_graph_reports(
            precomputed_graph, evaluation_context=evaluation_context,
        )
        if graph_report is None:
            graph_report = auto_graph
        all_raw_rows, extra_source, op_physical_ids = (
            precomputed_ops.lead, precomputed_ops.all_replicas, precomputed_ops.physical_ids,
        )

    lead_replica = min((row.replica for row in all_raw_rows), default=0)
    lead_rows = [row for row in all_raw_rows if row.replica == lead_replica]
    extra_rows = [row for row in extra_source if row.replica != lead_replica]
    all_analyzed = _analyze_operator_rows(
        [*lead_rows, *extra_rows], case, obs_map, pmu_map, resource_rates=_graph_resource_rates(graph_report) or None,
    )
    lead_analyzed = all_analyzed[:len(lead_rows)] if extra_rows else all_analyzed
    return lead_analyzed, all_analyzed, graph_report, op_physical_ids, None


@dataclass(frozen=True, slots=True)
class _PipeTotals:
    cube_ms: float = field(default_factory=float)
    vec_ms: float = field(default_factory=float)
    hbm_ms: float = field(default_factory=float)
    link_ms: float = field(default_factory=float)

    def add(self, row: _OperatorMetrics) -> _PipeTotals:
        return _PipeTotals(
            self.cube_ms + row.t_cube_ideal_ms * row.occurrences,
            self.vec_ms + row.t_vec_ideal_ms * row.occurrences,
            self.hbm_ms + row.t_hbm_ideal_ms * row.occurrences,
            self.link_ms + row.t_link_ideal_ms * row.occurrences,
        )

    @property
    def bound(self) -> float:
        return max(self.cube_ms, self.vec_ms, self.hbm_ms, self.link_ms)


@dataclass(frozen=True, slots=True)
class _Nominal:
    cube_mfu: float
    vec_mfu: float
    mbu: float
    link_util: float
    roofline_efficiency: float
    semantics: str

    def to_wire(self) -> dict[str, JsonTree]:
        return {
            "cube_mfu": self.cube_mfu, "vec_mfu": self.vec_mfu, "mbu": self.mbu,
            "link_util": self.link_util, "roofline_efficiency": self.roofline_efficiency,
            "denominator": "graph_span_ms", "semantics": self.semantics,
        }


def _operator_breakdowns(
    analyzed_ops: _OperatorRows, safe_graph_ms: float, operator_sum_ms: float, *, include_exposure: bool,
) -> dict[str, JsonTree]:
    def aggregate(items: _OperatorRows) -> dict[str, float]:
        g_ms = sum(row.total_ms for row in items)
        denom = max(g_ms, 1e-12)
        pipes = _PipeTotals()
        for row in items:
            pipes = pipes.add(row)
        result = {
            "occurrences": sum(row.occurrences for row in items), "duration_ms": g_ms, "total_ms": g_ms,
            "share_of_step": g_ms / safe_graph_ms, "share_of_operator_sum": g_ms / max(operator_sum_ms, 1e-12),
            "mbu": pipes.hbm_ms / denom, "cube_mfu": pipes.cube_ms / denom, "vec_mfu": pipes.vec_ms / denom,
            "link_util": pipes.link_ms / denom, "roofline_efficiency": pipes.bound / denom,
        }
        if include_exposure:
            result["exposed_ms"] = sum(row.details.exposed_ms for row in items if isinstance(row.details, _OriginExecution))
        return result

    families: defaultdict[tuple[str, str], list[_OperatorMetrics]] = defaultdict(list)
    bounds: defaultdict[str, list[_OperatorMetrics]] = defaultdict(list)
    kinds: defaultdict[str, list[_OperatorMetrics]] = defaultdict(list)
    for item in analyzed_ops:
        families[item.family, item.recipe].append(item)
        bounds[item.dominant_bound].append(item)
        kinds[item.operator_kind].append(item)
    def descending_duration(key: tuple[str, str]) -> float:
        return -sum(item.total_ms for item in families[key])

    ordered = sorted(families, key=descending_duration)
    return {
        "breakdown_by_family": [
            {"family": family, "recipe": recipe, **aggregate(families[family, recipe])}
            for family, recipe in ordered
        ],
        "breakdown_by_bound": {bound: aggregate(bounds[bound]) for bound in _BOUNDS},
        "breakdown_by_kind": {kind: aggregate(kinds[kind]) for kind in _KINDS},
    }


@dataclass(frozen=True, slots=True)
class _OperatorTotals:
    flops: float
    vector_ops: float
    hbm_bytes: float
    link_bytes: float
    roofline_ms: float
    pipes: _PipeTotals
    stages: Mapping[int, _PipeTotals]


def _sum_operator_work(rows: _OperatorRows) -> _OperatorTotals:
    totals = _PipeTotals()
    stages: dict[int, _PipeTotals] = {}
    flops = vector_ops = hbm_bytes = link_bytes = roofline_ms = 0.0
    for row in rows:
        totals = totals.add(row)
        stages[row.stage] = stages.setdefault(row.stage, _PipeTotals()).add(row)
        flops += row.flops * row.occurrences
        vector_ops += row.vector_ops * row.occurrences
        hbm_bytes += row.hbm_bytes * row.occurrences
        link_bytes += row.link_bytes * row.occurrences
        roofline_ms += row.roofline_ideal_ms * row.occurrences
    return _OperatorTotals(flops, vector_ops, hbm_bytes, link_bytes, roofline_ms, totals, stages)


def _validate_efficiency_reports(
    parsed: CaseSpec, operator_report: _OperatorReport | None, graph_report: Mapping[str, JsonTree] | None,
) -> None:
    """Apply the same modeled-operator checks to supplied and replayed reports."""
    from .unmodeled_gate import assert_report_supported, assert_timing_supported

    assert_timing_supported(parsed, entry="analyze_network_efficiency")
    if operator_report is not None:
        assert_report_supported(
            {"operators": project_json(operator_report["operators"])}, entry="analyze_network_efficiency",
        )
        if "_all_replica_operators" in operator_report:
            assert_report_supported(
                {"operators": project_json(operator_report["_all_replica_operators"])}, entry="analyze_network_efficiency",
            )
    if graph_report is not None:
        assert_report_supported(
            {key: project_json(graph_report[key]) for key in ("operators", "timeline") if key in graph_report},
            entry="analyze_network_efficiency",
        )


def analyze_network_efficiency(
    case: CaseSpec | Mapping[str, JsonTree], *, phase: str = "decode", tokens: int = DEFAULT_TOKENS, context: int = DEFAULT_CONTEXT, sequences: int = DEFAULT_SEQUENCES, scope: str | None = None,
    operator_report: _OperatorReport | None = None, graph_report: Mapping[str, JsonTree] | None = None,
    observed_durations_ms: Mapping[str, float] | None = None, pmu_by_op: Mapping[str, Mapping[str, float]] | None = None,
    run_graph: bool = True, _precomputed_graph: _PrecomputedGraph | None = None,
    evaluation_context: EvaluationContext | None = None, _retain_graph: bool = False,
    timeline_replicas: Iterable[int] | None = None,
    admission_mode: SimulationAdmissionMode = SimulationAdmissionMode.CERTIFIED_SHIPPING,
) -> dict[str, JsonTree | PhysicalWorkGraph]:
    """Project network efficiency from the canonical replay under INV-SINGLE-RECEIPT-SURFACE."""
    parsed = parse_case(case)
    scope = resolve_efficiency_scope(parsed, scope)
    _validate_geometry(phase, tokens, context, sequences, scope)
    _validate_efficiency_reports(parsed, operator_report, graph_report)
    caller_supplied_graph = graph_report is not None
    # Bind public identity to a full, unmodified projection of the evaluated plan.
    pure_receipt_projection = (
        not caller_supplied_graph and operator_report is None and _precomputed_graph is None
        and observed_durations_ms is None and pmu_by_op is None and timeline_replicas is None
    )
    analyzed_ops, graph_analyzed_ops, graph, op_physical_ids, receipt = _efficiency_inputs(
        parsed, phase=phase, tokens=tokens, context=context, sequences=sequences, scope=scope,
        operator_report=operator_report, graph_report=_AnalysisGraph.from_wire(**graph_report) if graph_report is not None else None,
        precomputed_graph=_precomputed_graph,
        observed_durations_ms=observed_durations_ms, pmu_by_op=pmu_by_op, run_graph=run_graph,
        evaluation_context=evaluation_context, timeline_replicas=timeline_replicas, admission_mode=admission_mode,
    )
    totals = _sum_operator_work(analyzed_ops)
    operator_sum_ms = sum(row.total_ms for row in analyzed_ops)
    canonical_receipt = receipt if pure_receipt_projection else None
    if canonical_receipt is not None:
        graph_duration_ms = canonical_receipt.summary.step_span_us / US_PER_MS
    elif graph is not None and (caller_supplied_graph or receipt is None) and observed_durations_ms is None:
        graph_duration_ms = graph.duration_ms
    else:
        graph_duration_ms = operator_sum_ms
    safe_graph_ms = max(graph_duration_ms, 1e-12)
    stage_count = max(1, len(totals.stages))
    tot_flops, tot_vec_ops = totals.flops, totals.vector_ops
    tot_hbm_b, tot_link_b = totals.hbm_bytes, totals.link_bytes
    tot_cube_id, tot_vec_id = totals.pipes.cube_ms, totals.pipes.vec_ms
    tot_hbm_id, tot_link_id = totals.pipes.hbm_ms, totals.pipes.link_ms
    serial_roof_id = totals.roofline_ms
    tot_roof_id = max((pipes.bound for pipes in totals.stages.values()), default=0.0)
    cv_ops = [(x.cv_overlap_ratio, x.total_ms) for x in analyzed_ops
              if x.operator_kind == "cv_fused" and x.cv_overlap_ratio is not None]
    cv_ms = sum(duration for _, duration in cv_ops)
    network_cv_overlap = sum(overlap * duration for overlap, duration in cv_ops) / cv_ms if cv_ms > 0 else None

    physical_pipe_rates = _physical_pipe_rates(parsed, graph)
    service_rows = tuple(map(_ServiceRow.from_analysis, graph_analyzed_ops))
    occurrence_graph = _ideal_graph(graph, service_rows, op_physical_ids, physical_pipe_rates)
    if receipt is not None and not caller_supplied_graph:
        attribution = _receipt_attribution(receipt, occurrence_graph is not None)
        utilization: Mapping[str, float] = {}
        pipe_cut_ms = 0.0
    else:
        result = _attribute_program(
            graph, service_rows[:len(analyzed_ops)], occurrence_graph=occurrence_graph,
            graph_operator_rows=service_rows if graph_analyzed_ops is not analyzed_ops else None,
            op_physical_ids=op_physical_ids, physical_pipe_rates=physical_pipe_rates,
        )
        attribution, utilization, pipe_cut_ms = result.report, result.utilization, result.pipe_cut_ms
    occurrence_roofline = (
        critical_path_roofline(occurrence_graph, RooflineTargets(cube=1.0, vector=1.0, hbm=1.0, link=1.0))
        if occurrence_graph is not None else None
    )
    if occurrence_roofline is not None:
        tot_roof_id = occurrence_roofline.physical_ideal_ms
    critical_ms = occurrence_roofline.critical_path_ideal_ms if occurrence_roofline else None
    target_ms = occurrence_roofline.critical_path_target_ms if occurrence_roofline else None
    cut_ms = max(occurrence_roofline.resource_cut_bounds.values(), default=0.0) if occurrence_roofline else None
    if pipe_cut_ms > 0.0:
        cut_ms = max(cut_ms, pipe_cut_ms) if cut_ms is not None else pipe_cut_ms
        tot_roof_id = max(tot_roof_id, pipe_cut_ms)
    stage_span_ms = stage_count * safe_graph_ms
    nominal = _Nominal(
        tot_cube_id / stage_span_ms, tot_vec_id / stage_span_ms, tot_hbm_id / stage_span_ms,
        tot_link_id / safe_graph_ms, tot_roof_id / safe_graph_ms, "nominal_peak_relative_work_over_span",
    )
    graph_accel = graph.accel_status if graph is not None else None
    engine_backend = graph.engine_backend if graph is not None else None
    if receipt is not None and not caller_supplied_graph:
        summary = receipt.summary
        nominal = _Nominal(
            summary.mfu, summary.vec_mfu, summary.mbu, summary.link_util, summary.overlap_efficiency,
            "evaluated_origin_receipt_over_step_span",
        )
        critical_ms = target_ms = summary.l_star_critical_path_us / US_PER_MS
        cut_ms = summary.l_star_resource_cut_us / US_PER_MS
        tot_roof_id = summary.l_star_step_us / US_PER_MS
        engine_backend = "c_native" if summary.native_op_count or any(
            kernel.native_accel_used for kernel in receipt.kernels
        ) else "python"
        graph_accel = {"backend": engine_backend, "native_steps": summary.native_op_count,
                       "python_steps": summary.python_continuation_count, "reasons": summary.native_disabled_reasons}
    from ..structure_types import describe_included_components
    report: dict[str, JsonTree | PhysicalWorkGraph] = {
        "schema": "mindie-sim.efficiency/1",
        "engine_backend": engine_backend,
        "accel_status": graph_accel,
        "geometry": {"phase": phase, "tokens": tokens, "context": context, "sequences": sequences, "scope": scope},
        "included_components": describe_included_components(parsed, scope=scope),
        "total_flops": tot_flops, "total_vector_ops": tot_vec_ops, "total_hbm_bytes": tot_hbm_b, "total_link_bytes": tot_link_b,
        "total_cube_ideal_ms": tot_cube_id, "total_vec_ideal_ms": tot_vec_id, "total_hbm_ideal_ms": tot_hbm_id, "total_link_ideal_ms": tot_link_id,
        "total_roofline_ideal_ms": tot_roof_id, "operator_serial_roofline_ideal_ms": serial_roof_id, "operator_sum_ms": operator_sum_ms, "graph_duration_ms": graph_duration_ms,
        "network_cube_mfu": nominal.cube_mfu, "network_vec_mfu": nominal.vec_mfu, "network_mbu": nominal.mbu,
        "network_link_util": nominal.link_util, "network_roofline_efficiency": nominal.roofline_efficiency,
        "nominal": nominal.to_wire(), "effective_service_utilization": dict(utilization),
        "critical_path_roofline_ms": critical_ms,
        "critical_path_roofline_target_ms": target_ms,
        "critical_path_nodes": (occurrence_roofline.critical_path_nodes
                                if occurrence_roofline else ()),
        "critical_path_occurrence_nodes": (len(occurrence_graph.nodes)
                                           if occurrence_graph else 0),
        "physical_resource_cut_ms": cut_ms,
        "attribution": attribution,
        "operator_serial_roofline_efficiency": serial_roof_id / max(operator_sum_ms, 1e-12), "network_cv_overlap": network_cv_overlap,
        **_operator_breakdowns(analyzed_ops, safe_graph_ms, operator_sum_ms, include_exposure=receipt is not None),
        "operators": [op.to_wire() for op in analyzed_ops],
        # The compact DAG preserves realized edges in serialized reports.
        # A caller retaining the object graph already has those edges.
    }
    diagnostics: dict[str, JsonTree] | None = legacy_service_regime_diagnostics(parsed)
    if diagnostics is not None:
        report["legacy_service_regime_diagnostics"] = diagnostics
    if occurrence_graph is not None and (not _retain_graph or receipt is not None):
        report["occurrence_dag"] = _export_occurrence_dag(occurrence_graph)
    if canonical_receipt is not None:
        report.update(
            physical_plan_sha256=canonical_receipt.physical_plan_sha256,
            receipt_sha256=canonical_receipt.receipt_sha256,
        )
    if receipt is not None:
        return dict(plain_json_object(wire_mapping(project_json(report), "efficiency_report_must_be_mapping")))
    if _retain_graph:
        report["_occurrence_graph"] = occurrence_graph
    return report


@dataclass(frozen=True, slots=True)
class _FitOperator:
    op_id: str
    family: str
    recipe: str
    operator_kind: str
    dominant_bound: str
    occurrences: int
    duration_ms: float
    fixed_ms: float
    minimum_ms: float
    ideals: _PipeTotals
    dtype: str
    local_shape: tuple[int, ...]
    flops: float
    vector_ops: float
    hbm_bytes: float
    link_bytes: float

    @classmethod
    def from_wire(
        cls, /, *, op_id: JsonTree, family: JsonTree, recipe: JsonTree, operator_kind: JsonTree,
        dominant_bound: JsonTree, occurrences: JsonTree, duration_ms: JsonTree, fixed_ms: JsonTree,
        t_cube_ideal_ms: JsonTree, t_vec_ideal_ms: JsonTree, t_hbm_ideal_ms: JsonTree, t_link_ideal_ms: JsonTree,
        minimum_ms: JsonTree = None, dtype: JsonTree = "", local_shape: JsonTree = None,
        flops: JsonTree = 0.0, vector_ops: JsonTree = 0.0, hbm_bytes: JsonTree = 0.0, link_bytes: JsonTree = 0.0,
        **_other: JsonTree,
    ) -> _FitOperator:
        return cls(
            _wire_text(op_id), str(family), str(recipe), str(operator_kind), str(dominant_bound),
            _integer(occurrences), _efficiency_number(duration_ms), float(_efficiency_number(fixed_ms)),
            _wire_float(minimum_ms), _PipeTotals(
                float(_efficiency_number(t_cube_ideal_ms)), float(_efficiency_number(t_vec_ideal_ms)),
                float(_efficiency_number(t_hbm_ideal_ms)), float(_efficiency_number(t_link_ideal_ms)),
            ),
            _wire_text(dtype), tuple(map(_integer, _array(local_shape))),
            float(_efficiency_number(flops)), float(_efficiency_number(vector_ops)),
            float(_efficiency_number(hbm_bytes)), float(_efficiency_number(link_bytes)),
        )

    def signature(self) -> str:
        signature = {
            "op_id": self.op_id, "family": self.family, "recipe": self.recipe,
            "dtype": self.dtype, "local_shape": self.local_shape,
            "flops": round(self.flops, _WORK_SIGNATURE_PRECISION_DIGITS),
            "vector_ops": round(self.vector_ops, _WORK_SIGNATURE_PRECISION_DIGITS),
            "hbm_bytes": round(self.hbm_bytes, _WORK_SIGNATURE_PRECISION_DIGITS),
            "link_bytes": round(self.link_bytes, _WORK_SIGNATURE_PRECISION_DIGITS),
        }
        return json.dumps(signature, sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True, slots=True)
class _PipeDecomposition:
    """Total duration bounds utilization but cannot identify a bottleneck."""

    fixed_ms: float
    minimum_ms: float
    service_ms: float
    ideals: Mapping[str, float]
    utilization: Mapping[str, float | None]
    candidates: tuple[str, ...]

    @classmethod
    def fit(cls, op: _FitOperator) -> _PipeDecomposition:
        fixed = min(max(op.fixed_ms, op.minimum_ms), op.duration_ms)
        service_ms = max(0.0, op.duration_ms - fixed)
        ideals = {
            "hbm": op.ideals.hbm_ms, "cube": op.ideals.cube_ms,
            "vec": op.ideals.vec_ms, "link": op.ideals.link_ms,
        }
        return cls(
            fixed, op.minimum_ms, service_ms, ideals,
            {pipe: (demand / service_ms if service_ms > 0.0 else None) for pipe, demand in ideals.items()},
            tuple(sorted(pipe for pipe, demand in ideals.items() if demand > 0.0)),
        )

    def to_wire(self) -> dict[str, JsonTree]:
        return {
            "fixed_ms": self.fixed_ms, "minimum_ms": self.minimum_ms, "service_ms": self.service_ms,
            "work_ideal_ms": self.ideals, "roofline_ideal_ms": max(0.0, *self.ideals.values()),
            "nominal_work_lower_bound_utilization": self.utilization,
            "candidate_pipes": self.candidates, "bottleneck_pipe": None,
            "bottleneck_identified": False, "bottleneck_evidence": None,
            "identification": "total_duration_does_not_identify_pipe_bottleneck",
            "unidentified_pipes": self.candidates,
            "t_hbm_eff_ms": None, "t_cube_eff_ms": None, "t_vec_eff_ms": None, "t_link_eff_ms": None,
            "effective_mbu": None, "effective_cube_mfu": None,
            "effective_vec_mfu": None, "effective_link_util": None,
        }


def fit_case_roofline_regimes(case: CaseSpec | Mapping[str, JsonTree], *, phase: str = "decode", tokens: int = 1, context: int = DEFAULT_CONTEXT, sequences: int = 1, scope: str | None = None, observed_durations_ms: Mapping[str, float] | None = None, baseline_analysis: Mapping[str, JsonTree | PhysicalWorkGraph] | None = None) -> dict[str, PlainJsonValue]:
    """Fit multi-pipe roofline parameters (fixed_us, effective_mbu/cube_mfu/vec_mfu) per operator."""
    base = baseline_analysis if baseline_analysis is not None else analyze_network_efficiency(
        case, phase=phase, tokens=tokens, context=context, sequences=sequences, scope=scope,
        observed_durations_ms=observed_durations_ms,
    )
    fitted_ops: list[dict[str, JsonTree]] = []
    by_key: dict[str, dict[str, JsonTree]] = {}
    by_recipe: defaultdict[tuple[str, str], list[_PipeDecomposition]] = defaultdict(list)
    for raw in _operator_rows(base["operators"]):
        op = _FitOperator.from_wire(**raw)
        dec, sig_key = _PipeDecomposition.fit(op), op.signature()
        fields = dec.to_wire()
        by_key[sig_key] = fields
        by_recipe[op.family, op.recipe].append(dec)
        fitted_ops.append({
            "signature_key": sig_key, "op_id": op.op_id, "family": op.family, "recipe": op.recipe,
            "operator_kind": op.operator_kind, "dominant_bound": op.dominant_bound,
            "occurrences": op.occurrences, "duration_ms": op.duration_ms, "fixed_us": dec.fixed_ms * US_PER_MS,
            **fields,
        })
    summaries: list[dict[str, JsonTree]] = []
    for (family, recipe), items in sorted(by_recipe.items()):
        summaries.append({
            "family": family, "recipe": recipe,
            "fixed_us": sum(item.fixed_ms for item in items) / len(items) * US_PER_MS,
            "candidate_pipes": sorted({pipe for item in items for pipe in item.candidates}),
            "nominal_work_lower_bound_utilization": {
                pipe: max((value for item in items if (value := item.utilization[pipe]) is not None), default=0.0)
                for pipe in ("hbm", "cube", "vec", "link")
            },
            "bottleneck_pipe": None, "bottleneck_identified": False,
            "identification": "total_duration_does_not_identify_pipe_bottleneck",
            "effective_mbu": None, "effective_cube_mfu": None,
            "effective_vec_mfu": None, "effective_link_util": None,
        })
    report = {
        "schema": "mindie-sim.roofline-fit/1", "geometry": _report_value(base["geometry"]),
        "fitted_regimes": summaries, "operators": fitted_ops, "by_key": by_key,
        "identification_scope": "total_duration_exports_nominal_work_bounds_but_does_not_identify_pipe_bottleneck",
    }

    return plain_json_object(wire_mapping(project_json(report), "efficiency_fit_report_must_be_mapping"))


_LinkSignature = tuple[str, str, float, tuple[float, ...], int, tuple[tuple[int, float], ...]]


def _replica_link_signature(case: CaseSpec, replica: int) -> tuple[_LinkSignature, ...]:
    from ..collectives.topology import Topology

    topology = Topology(case.machine, case.runtime.parallel)
    ranks = [int(rank) for st in range(case.runtime.parallel.pp) for rank in topology.ranks(replica, st)]
    local_idx, rank_set = {rank: idx for idx, rank in enumerate(ranks)}, set(ranks)
    sig = sorted(
        (lnk.channel, lnk.semantics, float(lnk.capacity_bytes_per_ms), lnk.switch_capacity_bytes_per_ms.entries, len(lnk.members),
         tuple(sorted((local_idx[int(r)], float(rate)) for r, rate in lnk.endpoint_rates if int(r) in local_idx)))
        for lnk in case.machine.links if rank_set & set(lnk.members)
    )
    return tuple(sig)


def _can_reuse_lead_replica(eff_case: CaseSpec, graphs: _ReplicaGraphs, lead: int) -> bool:
    from ..sharding.local_tp import rank_zero_graph_reuse

    has_kg = any(_op_has_kernel_group(op) for op in graphs[lead])
    if not eff_case.machine.homogeneous or not rank_zero_graph_reuse(eff_case.runtime.parallel, len(graphs), has_kg):
        return False
    if len(graphs) <= 1:
        return True
    lead_work, lead_links = tuple(_op_identity(op) for op in graphs[lead]), _replica_link_signature(eff_case, lead)
    return all(
        tuple(_op_identity(op) for op in rep_ops) == lead_work and _replica_link_signature(eff_case, int(rep)) == lead_links
        for rep, rep_ops in graphs.items() if rep != lead
    )


def _as_logical_graphs(graphs: _ReplicaGraphs) -> Mapping[int, tuple[LogicalOpNode, ...]]:
    if isinstance(graphs, LogicalTargetGraphSet):
        return graphs

    def _to_node(op: _PureNetworkOp) -> LogicalOpNode:
        match op:
            case LogicalOpNode():
                return op
            case PhysicalKernelOp():
                raise ModelingError("physical_kernel_graph_requires_canonical_origin_replay")

    return {rep: tuple(_to_node(op) for op in ops) for rep, ops in graphs.items()}


def _lower_and_run_graph(
    case: CaseSpec, *, phase: str, tokens: int, context: int, sequences: int, scope: str,
    run_graph: bool = True, lowered_graphs: _ReplicaGraphs | None = None,
    include_submission: bool = False, overlap_async_scheduler: bool = False,
    evaluation_context: EvaluationContext | None = None, fast_span_only: bool = False,
    timeline_replicas: Iterable[int] | None = None,
) -> tuple[_ReplicaGraphs, CaseSpec, _AnalysisGraph | None]:
    graphs: _ReplicaGraphs = lowered_graphs if lowered_graphs is not None else target_graphs_logical(
        case, phase=phase, tokens=tokens, context=context, sequences=sequences, scope=scope,
    )
    lead, logical_graphs = min(graphs), _as_logical_graphs(graphs)
    eff_case = consume_target_declaration(case, logical_graphs)
    if not run_graph:
        return graphs, eff_case, None
    ext_in = {"analysis_input": 0} if scope == "body" else None
    sg: Mapping[int, tuple[LogicalOpNode, ...]] = (
        LogicalTargetGraphSet(
            {lead: logical_graphs[lead]},
            kernels=logical_graphs.effective_kernels,
            selection=logical_graphs.default_selection,
        )
        if isinstance(logical_graphs, LogicalTargetGraphSet) else {lead: logical_graphs[lead]}
    ) if _can_reuse_lead_replica(eff_case, graphs, lead) else logical_graphs
    if not include_submission:
        from ..execution.layer_runs import execute_native_cohort_graph_logical
        report, _, _ = execute_native_cohort_graph_logical(
            eff_case, sg, external_inputs=ext_in, include_submission=False, isolated=False,
            evaluation=evaluation_context, fast_span_only=fast_span_only,
            timeline_replicas=tuple(timeline_replicas) if timeline_replicas is not None else None,
        )
    else:
        report = graph_costs(
            eff_case, sg, external_inputs=ext_in, include_submission=include_submission, isolated=False,
            evaluation=evaluation_context, fast_span_only=fast_span_only, timeline_replicas=timeline_replicas,
        )
    return graphs, eff_case, _graph_projection(dict(report))


@dataclass(frozen=True, slots=True)
class _PrecomputedOperators:
    lead: tuple[_OperatorRow, ...]
    all_replicas: tuple[_OperatorRow, ...]
    physical_ids: _PhysicalIds


def _declared_rows(raw: _InputValue, *, replica: int = 0) -> tuple[_OperatorRow, ...]:
    return tuple(_OperatorRow.from_wire(**{"replica": replica, **row}) for row in _operator_rows(raw))


def _fast_operator_and_graph_reports(
    precomputed_graph: _PrecomputedGraph, *, evaluation_context: EvaluationContext | None = None,
) -> tuple[_PrecomputedOperators, _AnalysisGraph]:
    """Price operator rows for an explicitly precomputed graph."""
    from ..sharding.local_tp import local_tp_spans_dp

    graphs, eff_case, graph_rep = precomputed_graph
    lead, parallel = min(graphs), eff_case.runtime.parallel
    needs_cohort = bool(parallel.ep_spans_dp or local_tp_spans_dp(parallel) or parallel.cp_spans_dp)
    op_physical_ids = {(rep, _op_id(op)): _op_identity(op) for rep, rep_ops in graphs.items() for op in rep_ops}
    logical_graphs = _as_logical_graphs(graphs)
    if (needs_cohort or len(graphs) > 1) and not _can_reuse_lead_replica(eff_case, graphs, lead):
        rows = _declared_rows(
            operator_costs_logical(eff_case, logical_graphs, evaluation=evaluation_context)["operators"], replica=lead,
        )
        return _PrecomputedOperators(tuple(row for row in rows if row.replica == lead), rows, op_physical_ids), graph_rep
    rows = _declared_rows(
        operator_costs_logical(eff_case, logical_graphs[lead], replica=lead, evaluation=evaluation_context)["operators"],
        replica=lead,
    )
    return _PrecomputedOperators(rows, rows, op_physical_ids), graph_rep


def _resource_role(name: str) -> str:
    text = str(name or "")
    if text.startswith(("memory@", "gm_hbm")):
        return "hbm"
    if text.startswith("mte2"):
        return "mte2"
    if text.startswith("mte3"):
        return "mte3"
    if text.startswith(("l2@", "l2")):
        return "l2"
    if text.startswith(("matrix@", "mte1", "fixpipe")):
        return "cube"
    if text.startswith(("vector@", "vreg_", "sreg_", "reg_", "ub_", "scalar_", "pipe_v_", "vbitsort", "aiv")):
        return "vector"
    if text.startswith("link") or ":switch_plane" in text:
        return "link"
    return "other"


def _interval_union_ms(intervals: Sequence[tuple[float, float]]) -> tuple[float, list[tuple[float, float]]]:
    merged: list[tuple[float, float]] = []
    for start, end in sorted((float(a), float(b)) for a, b in intervals if float(b) > float(a)):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return sum(end - start for start, end in merged), merged


def _critical_path_work(
    graph_report: _AnalysisGraph,
    operator_rows: Sequence[_ServiceRow],
    *,
    op_physical_ids: Mapping[tuple[int, str], str] | None = None,
) -> dict[str, JsonTree] | None:
    """Longest dependency path over per-operator service work, never over total duration shares."""
    timeline = graph_report.timeline
    if not timeline:
        return None
    index = _build_occurrence_index(operator_rows, graph_report, prefer_executed=False)
    nodes = {row.occurrence.node_id: row for row in timeline}
    # Resolve the declared dependency edges once: every later stage consumes the
    # same reduced predecessor tuple instead of re-deriving it per node.
    predecessors: dict[str, tuple[str, ...]] = {}
    successors: dict[str, list[str]] = defaultdict(list)
    for key, row in nodes.items():
        preds = tuple(dict.fromkeys(
            (str(dep) for dep in row.occurrence.predecessors.value_or(()) if str(dep) in nodes), False))
        predecessors[key] = preds
        for dep in preds:
            successors[dep].append(key)
    waiting = {key: len(preds) for key, preds in predecessors.items()}
    ready = [key for key, count in waiting.items() if count == 0]
    ends: dict[str, float] = {}
    parent: dict[str, str | None] = {}
    isolated_basis, elapsed_fallback, service_matches = False, 0, 0
    while ready:
        key = ready.pop()
        row = nodes[key]
        preds = predecessors[key]
        best = (max(preds, key=ends.__getitem__) if preds else None)
        parent[key] = best
        if row.isolated.present:
            cost, isolated_basis = max(0.0, row.isolated.value), True
            service_matches += 1
        elif (matched := _match_timeline_item(row, index, op_physical_ids=op_physical_ids)) is not None:
            cost, service_matches = max(0.0, matched.duration_ms), service_matches + 1
        else:
            cost, elapsed_fallback = max(0.0, row.elapsed), elapsed_fallback + 1
        ends[key] = (ends[best] if best is not None else 0.0) + cost
        for successor in successors.get(key, ()):
            waiting[successor] -= 1
            if waiting[successor] == 0:
                ready.append(successor)
    if len(ends) != len(nodes):
        raise ValueError("graph_attribution_dependency_cycle")
    leaf = max(ends, key=ends.__getitem__) if ends else None
    path, cursor = [], leaf
    while cursor is not None:
        path.append(cursor)
        cursor = parent.get(cursor)
    path.reverse()
    if isolated_basis:
        basis = "isolated_costs_with_data_stream_and_collective_dependencies"
        if elapsed_fallback:
            basis = "isolated_costs_with_elapsed_fallback_for_unmapped_rows"
    elif elapsed_fallback:
        basis = "operator_service_durations_with_elapsed_fallback_for_unmapped_rows" if service_matches else "elapsed_timeline_path_includes_resource_queue"
    else:
        basis = "operator_service_durations_with_data_stream_and_collective_dependencies"
    return {"work_path_ms": ends[leaf] if leaf is not None else 0.0,
            "operators": path, "basis": basis, "service_matched_nodes": service_matches,
            "elapsed_fallback_nodes": elapsed_fallback,
            "interpretation": "dependency_path_over_work_not_a_wall_clock_saving"}


@dataclass(frozen=True, slots=True)
class _ResourceUtilization:
    count: int = 0
    busy_sum: float = 0.0
    busy_max: float = 0.0
    capacity_sum: float = 0.0
    peak_share: float = 0.0

    def add(self, busy_ms: float, bound_ms: float, span: float) -> _ResourceUtilization:
        return _ResourceUtilization(
            self.count + 1, self.busy_sum + busy_ms, max(self.busy_max, busy_ms),
            self.capacity_sum + bound_ms, max(self.peak_share, busy_ms / span) if span > 0 else 0.0,
        )

    def to_wire(self) -> dict[str, JsonTree]:
        return {
            "resource_count": self.count, "busy_sum_over_resources_ms": self.busy_sum, "busy_max_ms": self.busy_max,
            "capacity_bound_sum_ms": self.capacity_sum, "max_busy_share_of_span": self.peak_share,
            "busy_sum_interpretation": "sum_over_resources_not_wall_time",
        }


@dataclass(frozen=True, slots=True)
class _AttributedResource:
    replay: _ReplayResource
    role: str
    bound: float
    physical_capacity: Slot[float]

    def to_wire(self, span: float, timed: bool) -> dict[str, JsonTree]:
        raw = self.replay
        return {
            "resource": raw.resource, "role": self.role, "unit": raw.unit, "work": raw.work,
            "capacity_per_ms": raw.capacity_per_ms, "capacity_bound_ms": self.bound, "busy_ms": raw.busy_ms,
            "busy_share_of_span": raw.busy_ms / span if span > 0.0 else None,
            "idle_ms": max(0.0, span - raw.busy_ms) if timed else None,
            **({"physical_capacity_per_ms": self.physical_capacity.value} if self.physical_capacity.present else {}),
        }


@dataclass(frozen=True, slots=True)
class _Attribution:
    report: dict[str, JsonTree]
    utilization: Mapping[str, float]
    pipe_cut_ms: float


def attribute_program(
    graph_report: Mapping[str, JsonTree] | None,
    operator_rows: Sequence[Mapping[str, JsonTree]] | None = None,
    *,
    occurrence_graph: PhysicalWorkGraph | None = None,
    graph_operator_rows: Sequence[Mapping[str, JsonTree]] | None = None,
    op_physical_ids: Mapping[tuple[int, str], str] | None = None,
    physical_pipe_rates: Mapping[str, float] | None = None,
) -> dict[str, JsonTree]:
    """Separate isolated work, active presence, per-resource busy, span and work path.

    Ready-to-complete intervals prove an operator is in flight; they do not prove
    service busy or dependency wait.  Per-resource busy times overlap and are not
    summed into a total-duration percentage, and no pipe occupancy is inferred
    from span.
    """
    return _attribute_program(
        _AnalysisGraph.from_wire(**graph_report) if graph_report is not None else None, _services(operator_rows),
        occurrence_graph=occurrence_graph,
        graph_operator_rows=_services(graph_operator_rows) if graph_operator_rows is not None else None,
        op_physical_ids=op_physical_ids, physical_pipe_rates=physical_pipe_rates,
    ).report


def _attribute_program(
    graph: _AnalysisGraph | None, operator_rows: Sequence[_ServiceRow], *,
    occurrence_graph: PhysicalWorkGraph | None, graph_operator_rows: Sequence[_ServiceRow] | None,
    op_physical_ids: _PhysicalIds | None, physical_pipe_rates: Mapping[str, float] | None,
) -> _Attribution:
    if graph is None:
        return _Attribution({
            "schema": "mindie-sim.attribution/1", "timeline_available": False,
            "span_ms": None, "work_ms": None, "busy_ms": None, "wait_ms": None,
            "resource_service": [], "service_utilization_by_role": {}, "critical_path": None,
            "notes": ["operator_report_without_graph_report_has_no_wall_clock_attribution"],
        }, {}, 0.0)
    span = max(0.0, graph.duration_ms)
    timeline = graph.timeline
    intervals = [(row.ready.value_or(0.0), row.complete.value_or(0.0)) for row in timeline]
    active_ms, merged = _interval_union_ms(intervals)
    work_ms: float | None = None
    work_occ = 0
    physical: dict[str, float] | None = None
    from_graph = not operator_rows and graph.isolated.present
    source_rows = graph.isolated.value if from_graph else operator_rows
    if source_rows:
        work_ms = sum(row.total_ms for row in source_rows)
        work_occ = sum(row.occurrences for row in source_rows)
        physical = {
            "flops": sum(row.work.cube * row.occurrences for row in source_rows),
            "vector_ops": sum(row.work.vector * row.occurrences for row in source_rows),
            "hbm_bytes": sum(row.work.hbm * row.occurrences for row in source_rows),
            "link_bytes": sum(row.work.link * row.occurrences for row in source_rows),
        }
    elif graph.isolated.present:
        work_ms, work_occ = graph.isolated_ms, graph.operator_occurrences
    resources: list[_AttributedResource] = []
    by_role: dict[str, _ResourceUtilization] = {}
    pipe_cut_ms = 0.0
    for raw in graph.resources:
        name = raw.resource
        supply = physical_resource_supply(name, physical_pipe_rates) if physical_pipe_rates else None
        bound = raw.work / supply if supply is not None else max(0.0, raw.capacity_bound_ms)
        role = _resource_role(name)
        if supply is not None:
            pipe_cut_ms = max(pipe_cut_ms, bound)
        resources.append(_AttributedResource(raw, role, bound, Slot.of(supply) if supply is not None else EMPTY_SLOT))
        by_role[role] = by_role.setdefault(role, _ResourceUtilization()).add(raw.busy_ms, bound, span)
    resources.sort(key=lambda item: item.bound, reverse=True)
    utilization = {role: group.peak_share for role, group in sorted(by_role.items())}
    dag_rows = graph_operator_rows if graph_operator_rows is not None else source_rows
    if occurrence_graph is None:
        occurrence_graph = _ideal_graph(graph, dag_rows, op_physical_ids, physical_pipe_rates)
    stage_clock: dict[str, JsonTree] | None = None
    stage_graph = _executed_graph(graph, dag_rows, op_physical_ids)
    if stage_graph is None and not physical_pipe_rates:
        stage_graph = occurrence_graph
    exposed: float | None = None
    if stage_graph is not None:
        stage = _stage_exposure(stage_graph, boundary=graph.boundary, duration_ms=span)
        stage_clock = {
            key: _report_value(value) for key, value in stage.to_wire().items()
            if key not in {"clocks_by_node", "terminal_clocks"}
        }
        exposed = stage.hbm_ms.value if stage.hbm_ms.present else None
        terminal = stage.terminal_clocks
        stage_clock["terminal_clocks"] = {
            "all_ms": terminal.all_ms, "without_communication_ms": terminal.without_communication_ms,
            "compute_ms": terminal.compute_ms, "cube_ms": terminal.cube_ms,
        }
    return _Attribution({
        "schema": "mindie-sim.attribution/1",
        "timeline_available": bool(timeline),
        "boundary": graph.boundary,
        "scope": {"work": "supplied_operator_rows", "active": "graph_timeline_all_evaluated_replicas",
                  "busy": "per_resource_engine_busy_only", "span": "graph_complete_ms",
                  "critical_path": "supplied_work_with_timeline_dependencies"},
        "work_ms": work_ms, "work_occurrences": work_occ,
        "physical_work": physical if source_rows else None,
        "work_basis": ("sum_of_operator_service_spans_with_invariant_physical_work" if source_rows and not from_graph else
                       "graph_isolated_operator_rows" if from_graph else
                       "graph_isolated_operator_sum" if graph.isolated.present else None),
        "active_span_ms": active_ms if timeline else None,
        "active_share_of_span": active_ms / span if timeline and span > 0 else None,
        "unaccounted_active_gap_ms": max(0.0, span - active_ms) if timeline else None,
        "busy_ms": None,
        "busy_basis": "no_whole_graph_service_interval_union_available_per_resource_busy_kept",
        "service_busy_union_ms": None,
        "wait_ms": None,
        "wait_basis": "service_start_end_or_pmu_required_not_inferable_from_ready_complete",
        "span_ms": span,
        "complete_ms": graph.complete_ms,
        "active_intervals": len(merged),
        "resource_service": [item.to_wire(span, bool(timeline)) for item in resources],
        "service_utilization_by_role": utilization,
        "by_role": {role: totals.to_wire() for role, totals in by_role.items()},
        "critical_path": _critical_path_work(
            graph, dag_rows, op_physical_ids=op_physical_ids),
        "stage_clock_attribution": stage_clock,
        "exposed_hbm_fixed_plan_ms": exposed,
        "notes": [
            "work_ms is isolated service work and may exceed span_ms when resources overlap",
            "active_span_ms is the union of ready-to-complete operator intervals; it proves presence, not service busy",
            "busy_ms is not published because per-resource Engine busy intervals are not a whole-graph union",
            "per-resource busy_ms and idle_ms are retained; they are not additive across overlapping resources",
            "wait_ms is not inferable from ready-to-complete intervals and stays None without service start/end or PMU evidence",
            "service_utilization_by_role is engine busy/span and is not a nominal MFU/MBU denominator",
            "mte2, mte3 and l2 are reported as their own roles, never folded into hbm",
        ],
    }, utilization, pipe_cut_ms)


_OVERLAP_DEFAULT_SEQUENCES = 16
_OVERLAP_TOLERANCE = 1e-12


@dataclass(frozen=True, slots=True)
class _OverlapMeasurement:
    step_ms: float
    flops: float
    hbm_bytes: float
    operator_sum_ms: float


def analyze_shared_expert_overlap(
    case: CaseSpec | Mapping[str, JsonTree], *, phase: str = "decode", tokens: int = DEFAULT_TOKENS,
    context: int = DEFAULT_CONTEXT, sequences: int = _OVERLAP_DEFAULT_SEQUENCES, scope: str = "body",
) -> dict[str, JsonValue]:
    """Evaluate the causal engine with and without the shared-expert stream."""
    parsed = parse_case(case)

    def evaluate(enabled: bool) -> _OverlapMeasurement:
        runtime = replace(parsed.runtime, multistream_overlap_shared_expert=bool(enabled))
        source = analyze_network_efficiency(
            replace(parsed, runtime=runtime),
            phase=phase, tokens=tokens, context=context, sequences=sequences, scope=scope,
        )

        return _OverlapMeasurement(
            float(_efficiency_number(source["graph_duration_ms"])), float(_efficiency_number(source["total_flops"])),
            float(_efficiency_number(source["total_hbm_bytes"])), float(_efficiency_number(source["operator_sum_ms"])),
        )

    base, over = evaluate(False), evaluate(True)
    b_ms, o_ms = base.step_ms, over.step_ms
    b_fl, o_fl = base.flops, over.flops
    b_hb, o_hb = base.hbm_bytes, over.hbm_bytes
    return {
        "schema": "mindie-sim.shared-expert-overlap/1", "phase": phase, "tokens": int(tokens), "context": int(context),
        "sequences": int(sequences), "scope": scope, "baseline_step_ms": b_ms, "overlapped_step_ms": o_ms,
        "saved_ms": b_ms - o_ms, "speedup_ratio": b_ms / max(o_ms, _OVERLAP_TOLERANCE),
        "baseline_operator_sum_ms": base.operator_sum_ms,
        "overlapped_operator_sum_ms": over.operator_sum_ms,
        "baseline_total_flops": b_fl, "overlapped_total_flops": o_fl,
        "baseline_total_hbm_bytes": b_hb, "overlapped_total_hbm_bytes": o_hb,
        "flops_conserved": math.isclose(b_fl, o_fl, rel_tol=_OVERLAP_TOLERANCE, abs_tol=0.0),
        "hbm_bytes_conserved": math.isclose(b_hb, o_hb, rel_tol=_OVERLAP_TOLERANCE, abs_tol=0.0),
    }
