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
from dataclasses import replace
from types import MappingProxyType
from typing import TYPE_CHECKING, NotRequired, TypedDict, TypeVar

from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.ir.bindings import OccurrenceKey, parse_soc_arch
from mindie_agent.sim.ir.origin_receipt import EvaluatedKernelReceipt, EvaluatedOriginReceipt
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import JsonValue, Slot
from mindie_agent.sim.schema.case import Case as CaseSpec
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware import Device
from mindie_agent.sim.schema.json_wire import (
    JsonTree,
    PlainJsonValue,
    plain_json_object,
    plain_json_value,
    project_json,
    wire_mapping,
)
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.report import US_PER_MS
from mindie_agent.sim.schema.step import Phase, Scope, StepRequest

from ..body_defaults import TargetGraphSet, consume_target_declaration
from ..graph_analysis import graph_costs
from ..operator_analysis import operator_costs, physical_id, target_graphs
from ..program.kernel_groups import declaration as kernel_group_declaration
from ..program.physical_key import normalize_reference
from ..structure import parse_case
from .cost import physical_pipe_capacities
from .peaks import (
    _BOUNDS,
    _KINDS,
    DEFAULT_CONTEXT,
    DEFAULT_SEQUENCES,
    DEFAULT_TOKENS,
    _op_native_call_id,
    _split_link_namespace,
    _validate_geometry,
    analyze_operator_row,
    extract_hardware_peaks,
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
    attribute_stage_dag,
    critical_path_roofline,
    graph_from_occurrences,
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


class _PipeService(TypedDict):
    cube_ms: float
    vector_ms: float
    hbm_ms: float
    link_ms: float
    other_non_hbm_ms: float
    fixed_ms: float
    minimum_ms: float
    dominant_link_resource: str | None
    link_service_by_resource: dict[str, float]


class _PipeMetrics(_PipeService):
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


class _OccurrenceIndex(TypedDict):
    op_id: dict[tuple[int | None, str], list[_PipeMetrics]]
    physical_id: dict[tuple[int | None, int, str], list[_PipeMetrics]]
    norm_call: dict[tuple[int | None, int, str, str, str, str, str, str], list[_PipeMetrics]]
    call: dict[tuple[int | None, int, str, str, str, str, str], list[_PipeMetrics]]
    norm_shape: dict[tuple[int | None, int, str, str, str, str, str, str, tuple[int, ...]], list[_PipeMetrics]]
    norm_meta: dict[tuple[int | None, int, str, str, str, str, str], list[_PipeMetrics]]
    replicas: set[int]


_BucketKey = TypeVar("_BucketKey")
_PipeProfile = tuple[str, str, str, str, str, str, str, str, str | None, tuple[tuple[str, str], ...]]


def _row_sequence(value: JsonTree) -> Sequence[JsonTree]:
    if isinstance(value, Sequence) and not isinstance(value, str):
        return value
    return ()


def _mapping_rows(value: JsonTree) -> Iterable[Mapping[str, JsonTree]]:
    for item in _row_sequence(value):
        if isinstance(item, Mapping):
            yield item


def _number_map(value: JsonTree) -> dict[str, float]:
    if isinstance(value, Mapping):
        return {key: float(_efficiency_number(item or 0.0)) for key, item in value.items()}
    return {}


def _pairs(value: JsonTree) -> Iterable[tuple[JsonTree, JsonTree]]:
    if isinstance(value, Mapping):
        yield from value.items()
    else:
        for pair in _row_sequence(value):
            if not isinstance(pair, Sequence) or isinstance(pair, str) or len(pair) != 2:
                raise ModelingError("efficiency_expected_pair")
            yield pair[0], pair[1]


def _graph_resource_rates(
    graph_report: Mapping[str, JsonTree] | None,
    physical_pipe_rates: Mapping[str, float] | None = None,
) -> dict[str, float]:
    rates: dict[str, float] = {}
    for raw in _mapping_rows((graph_report or {}).get("resources")):
        name = str(raw.get("resource") or "")
        cap = float(_efficiency_number(raw.get("capacity_per_ms", 0.0) or 0.0))
        if name and cap > 0.0:
            physical = physical_resource_supply(name, physical_pipe_rates) if physical_pipe_rates else None
            rates[name] = cap if physical is None else physical
    return rates


def _raw_serviced_pipes(
    row: Mapping[str, JsonTree],
    rate_by_resource: Mapping[str, float],
) -> _PipeService:
    serviced = row.get("serviced")
    cube_ms = vector_ms = hbm_ms = link_ms = other_non_hbm_ms = 0.0
    dominant_link: str | None = None
    link_service_by_resource: dict[str, float] = {}
    if isinstance(serviced, Mapping) and not row.get("joint_native_service"):
        for raw_name in sorted(serviced):
            amount = float(_efficiency_number(serviced[raw_name] or 0.0))
            if amount <= 0.0:
                continue
            name = str(raw_name)
            if name.startswith(("scheduler@", "native_call_service")):
                continue
            split = _split_link_namespace(name)
            if split is not None and split[1].startswith("sdma_flow:"):
                svc_ms = amount
            else:
                rate = float(_efficiency_number(rate_by_resource.get(name, 0.0) or 0.0))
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
    basis = row.get("basis")
    inv_models = tuple(_mapping_rows(basis.get("invocation_models"))) if isinstance(basis, Mapping) else ()
    fixed_ms = max(
        (float(_efficiency_number(item.get("startup_ms", 0.0) or 0.0)) for item in inv_models if isinstance(item, Mapping)),
        default=float(_efficiency_number(row.get("fixed_ms", 0.0) or 0.0)),
    )
    minimum_ms = max(
        (float(_efficiency_number(item.get("minimum_ms", 0.0) or 0.0)) for item in inv_models if isinstance(item, Mapping)),
        default=float(_efficiency_number(row.get("minimum_ms", 0.0) or 0.0)),
    )
    return {
        "cube_ms": cube_ms,
        "vector_ms": vector_ms,
        "hbm_ms": hbm_ms,
        "link_ms": link_ms,
        "other_non_hbm_ms": other_non_hbm_ms,
        "fixed_ms": fixed_ms,
        "minimum_ms": minimum_ms,
        "dominant_link_resource": dominant_link,
        "link_service_by_resource": link_service_by_resource,
    }


def _pipe_profile_key(metrics: _PipeMetrics) -> _PipeProfile:
    link_map = metrics.get("link_service_by_resource") or {}
    return (
        f"{float(metrics['cube_ms']):.12g}",
        f"{float(metrics['vector_ms']):.12g}",
        f"{float(metrics['hbm_ms']):.12g}",
        f"{float(metrics['link_ms']):.12g}",
        f"{float(metrics['other_non_hbm_ms']):.12g}",
        f"{float(metrics['fixed_ms']):.12g}",
        f"{float(metrics['minimum_ms']):.12g}",
        f"{float(metrics['duration_ms']):.12g}",
        metrics.get("dominant_link_resource"),
        tuple((str(k), f"{float(v):.12g}") for k, v in sorted(link_map.items())),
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


def _row_pipe_metrics(
    row: Mapping[str, JsonTree],
    rate_by_resource: Mapping[str, float],
    *,
    prefer_executed: bool,
) -> _PipeMetrics:
    raw_op = row.get("operator")
    op = raw_op if isinstance(raw_op, Mapping) else row
    count = max(1, int(_efficiency_number(row.get("occurrences", 1) or 1)))
    raw_total = float(_efficiency_number(row.get("total_ms", 0.0) or 0.0))
    duration_ms = float(_efficiency_number(row.get("duration_ms", raw_total / count if raw_total else 0.0) or 0.0))
    has_analyzed = any(
        key in row for key in ("t_cube_ideal_ms", "t_vec_ideal_ms", "t_hbm_ideal_ms", "t_link_ideal_ms")
    )
    if has_analyzed:
        is_analytical_only = prefer_executed and row.get("work_basis") == "analytical_reference"

        def _pick(exec_key: str, ideal_key: str) -> float:
            if is_analytical_only:
                return 0.0
            if prefer_executed and row.get(exec_key) is not None:
                return float(_efficiency_number(row[exec_key] or 0.0))
            return float(_efficiency_number(row.get(ideal_key, 0.0) or 0.0))

        pipes: _PipeService = {
            "cube_ms": _pick("t_cube_exec_ms", "t_cube_ideal_ms"),
            "vector_ms": _pick("t_vec_exec_ms", "t_vec_ideal_ms"),
            "hbm_ms": _pick("t_hbm_exec_ms", "t_hbm_ideal_ms"),
            "link_ms": _pick("t_link_exec_ms", "t_link_ideal_ms"),
            "other_non_hbm_ms": 0.0 if is_analytical_only else float(_efficiency_number(row.get("t_other_non_hbm_ms", 0.0) or 0.0)),
            "fixed_ms": float(_efficiency_number(row.get("fixed_ms", 0.0) or 0.0)),
            "minimum_ms": float(_efficiency_number(row.get("minimum_ms", 0.0) or 0.0)),
            "dominant_link_resource": None if is_analytical_only else _optional_text(row.get("dominant_link_resource")),
            "link_service_by_resource": (
                {} if is_analytical_only
                else _number_map(row.get("link_service_by_resource"))
            ),
        }
    else:
        pipes = _raw_serviced_pipes(row, rate_by_resource)
    native_call_id = str(row.get("native_call_id") or "")
    if not native_call_id and isinstance(raw_op, Mapping):
        native_call_id = _op_native_call_id(raw_op)
    is_cohort_priced = bool(
        row.get("is_cross_replica_collective", False)
        or row.get("isolation_boundary") == "complete_collective_cohort"
    )
    return {
        **pipes,
        "duration_ms": duration_ms,
        "row_replica": int(_efficiency_number(row.get("replica", 0) or 0)),
        "is_cross_replica_collective": is_cohort_priced,
        "stage": int(_efficiency_number(op.get("stage", row.get("stage", 0)) or 0)),
        "layer": int(_efficiency_number(op.get("layer", row.get("layer", 0)) or 0)),
        "op_id": str(op.get("op_id") or row.get("op_id") or ""),
        "physical_id": str(row.get("physical_id") or ""),
        "family": str(op.get("family") or row.get("family") or ""),
        "recipe": str(op.get("recipe") or row.get("recipe") or ""),
        "program": str(row.get("program") or ""),
        "phase": str(op.get("phase") or row.get("phase") or ""),
        "dtype": str(op.get("dtype") or row.get("dtype") or ""),
        "local_shape": tuple(int(_efficiency_number(dim)) for dim in _row_sequence(op.get("local_shape") or row.get("local_shape"))),
        "native_call_id": native_call_id,
    }


def _optional_text(value: JsonTree) -> str | None:
    return str(value) if value else None


def _build_occurrence_index(
    operator_rows: Sequence[Mapping[str, JsonTree]] | None,
    graph_report: Mapping[str, JsonTree] | None = None,
    *,
    prefer_executed: bool = False,
    physical_pipe_rates: Mapping[str, float] | None = None,
) -> _OccurrenceIndex:
    """Build multi-key structural lookup tables without colliding distinct layer shapes."""
    rates = _graph_resource_rates(graph_report, physical_pipe_rates)
    index: _OccurrenceIndex = {
        "op_id": {},
        "physical_id": {},
        "norm_call": {},
        "call": {},
        "norm_shape": {},
        "norm_meta": {},
        "replicas": set(),
    }
    for row in operator_rows or ():
        metrics = _row_pipe_metrics(row, rates, prefer_executed=prefer_executed)
        op_id = metrics["op_id"]
        if not op_id:
            continue
        rep, stage, layer = metrics["row_replica"], metrics["stage"], metrics["layer"]
        index["replicas"].add(rep)
        norm_id = normalize_reference(op_id, stage, layer)
        family, recipe, program, phase = (
            metrics["family"], metrics["recipe"], metrics["program"], metrics["phase"]
        )
        call_id, dtype, shape = metrics["native_call_id"], metrics["dtype"], metrics["local_shape"]
        for rep_key in (rep, None):
            _record_bucket(index["op_id"], (rep_key, op_id), metrics)
            if metrics["physical_id"]:
                _record_bucket(index["physical_id"], (rep_key, stage, metrics["physical_id"]), metrics)
            if call_id:
                _record_bucket(index["norm_call"], (rep_key, stage, norm_id, family, recipe, program, phase, call_id), metrics)
                _record_bucket(index["call"], (rep_key, stage, family, recipe, program, phase, call_id), metrics)
            if shape:
                _record_bucket(index["norm_shape"], (rep_key, stage, norm_id, family, recipe, program, phase, dtype, shape), metrics)
            _record_bucket(index["norm_meta"], (rep_key, stage, norm_id, family, recipe, program, phase), metrics)
    return index


def _pick_unambiguous(
    candidates: Sequence[_PipeMetrics] | None,
    item: Mapping[str, JsonTree],
) -> _PipeMetrics | None:
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    raw_val = item.get("isolated_ms")
    if raw_val is not None:
        target = float(_efficiency_number(raw_val))
        tol = max(_PIPE_EQUIV_TOL, _DURATION_MATCH_REL_TOL * max(1.0, abs(target)))
        matches = [cand for cand in candidates if abs(cand["duration_ms"] - target) <= tol]
        if len(matches) == 1:
            return matches[0]
    return None


def _match_for_replica_scope(
    item: Mapping[str, JsonTree],
    index: _OccurrenceIndex,
    rep_key: int | None,
    *,
    op_id: str,
    stage: int,
    norm_id: str,
    phys_id: str,
    family: str,
    recipe: str,
    program: str,
    phase: str,
    call_id: str,
    dtype: str,
    shape: tuple[int, ...],
) -> _PipeMetrics | None:
    cands = index["op_id"].get((rep_key, op_id))
    if cands:
        chosen = _pick_unambiguous(cands, item)
        if chosen is not None:
            return chosen
    if phys_id:
        chosen = _pick_unambiguous(index["physical_id"].get((rep_key, stage, phys_id)), item)
        if chosen is not None:
            return chosen
    if call_id:
        exact = index["norm_call"].get((rep_key, stage, norm_id, family, recipe, program, phase, call_id))
        by_call = index["call"].get((rep_key, stage, family, recipe, program, phase, call_id))
        for candidates in (exact, by_call):
            chosen = _pick_unambiguous(candidates, item)
            if chosen is not None:
                return chosen
    if shape:
        chosen = _pick_unambiguous(
            index["norm_shape"].get((rep_key, stage, norm_id, family, recipe, program, phase, dtype, shape)),
            item,
        )
        if chosen is not None:
            return chosen
    return _pick_unambiguous(
        index["norm_meta"].get((rep_key, stage, norm_id, family, recipe, program, phase)),
        item,
    )


class _OccurrenceMatchFields(TypedDict):
    op_id: str
    stage: int
    norm_id: str
    family: str
    recipe: str
    program: str
    phase: str
    call_id: str
    dtype: str
    shape: tuple[int, ...]


def _match_timeline_item(
    item: Mapping[str, JsonTree],
    index: _OccurrenceIndex,
    op_physical_ids: Mapping[tuple[int, str], str] | None = None,
) -> _PipeMetrics | None:
    op_id = str(item.get("op_id") or "")
    if not op_id:
        return None
    has_rep = item.get("replica") is not None
    item_rep = int(_efficiency_number(item["replica"])) if has_rep else 0
    match = _OCCURRENCE_IDENTITY.search(op_id)
    stage = int(_efficiency_number(item["stage"])) if item.get("stage") is not None else (int(match.group(1)) if match else 0)
    layer = int(_efficiency_number(item["layer"])) if item.get("layer") is not None else (int(match.group(2)) if match else 0)
    norm_id = normalize_reference(op_id, stage, layer) if (match is not None or item.get("layer") is not None) else op_id
    family = str(item.get("family") or "")
    recipe = str(item.get("recipe") or "")
    program = str(item.get("program") or "")
    phase = str(item.get("phase") or "")
    native_call = item.get("native_call")
    call_id = str(native_call.get("call_id") or "") if isinstance(native_call, Mapping) else ""
    typed = native_call.get("typed") if isinstance(native_call, Mapping) else None
    shapes = typed.get("shapes") if isinstance(typed, Mapping) else None
    raw_shape = item.get("local_shape") or (shapes.get("local") if isinstance(shapes, Mapping) else None)
    shape = tuple(int(_efficiency_number(dim)) for dim in _row_sequence(raw_shape))
    native_dtype = typed.get("dtype") if isinstance(typed, Mapping) else None
    dtype = str(item.get("dtype") or native_dtype or "")
    common = _OccurrenceMatchFields(
        op_id=op_id, stage=stage, norm_id=norm_id, family=family, recipe=recipe,
        program=program, phase=phase, call_id=call_id, dtype=dtype, shape=shape,
    )
    exact_phys_id = str(item.get("physical_id") or "")
    if not exact_phys_id and op_physical_ids:
        exact_phys_id = str(op_physical_ids.get((item_rep, op_id)) or "")
    if has_rep:
        chosen = _match_for_replica_scope(item, index, item_rep, phys_id=exact_phys_id, **common)
        if chosen is not None:
            return chosen
        if item_rep in index["replicas"]:
            return None
    fallback_phys_id = exact_phys_id
    if not fallback_phys_id and op_physical_ids:
        fallback_phys_id = str(op_physical_ids.get((0, op_id)) or "")
    return _match_for_replica_scope(item, index, None, phys_id=fallback_phys_id, **common)


def _existing_resource_ids(item: Mapping[str, JsonTree]) -> dict[str, str]:
    return {str(key): str(value) for key, value in _pairs(item.get("resource_ids"))}


def _scope_link_identity(
    name: str,
    *,
    rep: int,
    stage: int,
    matched: _PipeMetrics,
) -> str:
    is_cohort_priced = matched["is_cross_replica_collective"]
    same_replica = matched["row_replica"] == rep
    if not is_cohort_priced and same_replica:
        return str(name)
    return f"{name}@r{rep}:s{stage}"


def _occurrence_resource_ids(
    item: Mapping[str, JsonTree],
    matched: _PipeMetrics | None,
) -> dict[str, str] | None:
    if item.get("replica") is None and item.get("stage") is None:
        return None
    rep = int(_efficiency_number(item.get("replica", 0) or 0))
    stage = int(_efficiency_number(item.get("stage", 0) or 0))
    resolved = _existing_resource_ids(item)
    for logical in ("cube", "vector", "hbm"):
        resolved.setdefault(logical, f"{_SITE_RESOURCE_PREFIX[logical]}@r{rep}:s{stage}")
    if "link" not in resolved:
        dom = matched.get("dominant_link_resource") if matched is not None else None
        if dom and matched is not None:
            resolved["link"] = _scope_link_identity(str(dom), rep=rep, stage=stage, matched=matched)
        else:
            resolved["link"] = f"link@r{rep}:s{stage}"
    return resolved


def _occurrence_link_services(
    item: Mapping[str, JsonTree],
    matched: _PipeMetrics | None,
) -> tuple[tuple[str, float], ...]:
    if matched is None:
        return ()
    if "link" in _existing_resource_ids(item) or item.get("link_services"):
        return ()
    link_map = matched["link_service_by_resource"]
    rep = int(_efficiency_number(item.get("replica", 0) or 0))
    stage = int(_efficiency_number(item.get("stage", 0) or 0))
    return tuple(
        (_scope_link_identity(str(name), rep=rep, stage=stage, matched=matched), float(val))
        for name, val in sorted(link_map.items())
        if float(val) > 0.0
    )


def occurrence_work_graph(
    graph_report: Mapping[str, JsonTree] | None,
    operator_rows: Sequence[Mapping[str, JsonTree]],
    *,
    op_physical_ids: Mapping[tuple[int, str], str] | None = None,
    physical_pipe_rates: Mapping[str, float] | None = None,
) -> PhysicalWorkGraph | None:
    """Realized occurrence DAG with per-node physical service fields and site identities."""
    if not graph_report:
        return None
    timeline = tuple(_mapping_rows(graph_report.get("timeline")))
    if not timeline:
        return None
    index = _build_occurrence_index(operator_rows, graph_report, physical_pipe_rates=physical_pipe_rates)
    rows: list[dict[str, JsonTree]] = []
    for item in timeline:
        matched = _match_timeline_item(item, index, op_physical_ids=op_physical_ids)
        res_ids = _occurrence_resource_ids(item, matched)
        link_svcs = _occurrence_link_services(item, matched)
        pipes = (
            {
                "cube_ms": matched["cube_ms"],
                "vector_ms": matched["vector_ms"],
                "hbm_ms": matched["hbm_ms"],
                "link_ms": matched["link_ms"],
                "fixed_ms": matched["fixed_ms"],
            }
            if matched is not None else {}
        )
        row_out: dict[str, JsonTree] = {**item, **pipes}
        if res_ids is not None:
            row_out["resource_ids"] = res_ids
        if link_svcs:
            row_out["link_services"] = link_svcs
        rows.append(row_out)
    return graph_from_occurrences(rows)


def _causal_split(timeline: Sequence[Mapping[str, JsonTree]], input_ready_ms: float) -> list[tuple[float, float, float]]:
    """Per-row ``(causal wait, executed service, absolute release offset)`` split."""
    complete = {str(item["id"]): float(_efficiency_number(item["complete_ms"]))
                for item in timeline
                if item.get("id") is not None and item.get("complete_ms") is not None}
    split: list[tuple[float, float, float]] = []
    for item in timeline:
        if item.get("ready_ms") is not None and item.get("complete_ms") is not None:
            ready = float(_efficiency_number(item["ready_ms"]))
            done = float(_efficiency_number(item["complete_ms"]))
            floor = max((complete[str(pred)] for pred in _row_sequence(item.get("predecessors"))
                         if str(pred) in complete), default=float(input_ready_ms))
            split.append((
                max(0.0, ready - floor),
                max(0.0, done - max(ready, floor)),
                max(0.0, ready - float(input_ready_ms)),
            ))
        else:
            split.append((0.0, max(0.0, float(_efficiency_number(item.get("elapsed_ms", 0.0) or 0.0))), 0.0))
    return split


def _priced_pipes(
    operator_rows: Sequence[Mapping[str, JsonTree]],
    graph_report: Mapping[str, JsonTree] | None = None,
) -> _OccurrenceIndex:
    return _build_occurrence_index(operator_rows, graph_report, prefer_executed=True)


def _unique_aux_id(base: str, suffix: str, used: set[str]) -> str:
    candidate = f"{base}:{suffix}"
    while candidate in used:
        candidate = f"{candidate}#"
    used.add(candidate)
    return candidate


def _executed_stage_rows(
    item: Mapping[str, JsonTree],
    node_id: str,
    preds: tuple[str, ...],
    res_ids: Mapping[str, str] | None,
    matched: _PipeMetrics | None,
    elapsed: float,
    used: set[str],
) -> list[dict[str, JsonTree]]:
    base_extra = {"resource_ids": res_ids} if res_ids is not None else {}
    if matched is None:
        return [{
            **item, "id": node_id, "predecessors": preds, **base_extra,
            "cube_ms": 0.0, "vector_ms": 0.0, "hbm_ms": 0.0, "link_ms": 0.0,
            "fixed_ms": elapsed, "launch_ms": elapsed,
        }]
    cube = min(max(0.0, float(matched["cube_ms"])), elapsed)
    vec = min(max(0.0, float(matched["vector_ms"])), elapsed)
    hbm = min(max(0.0, float(matched["hbm_ms"])), elapsed)
    link = min(max(0.0, float(matched["link_ms"])), elapsed)
    other = min(max(0.0, float(matched.get("other_non_hbm_ms", 0.0) or 0.0)), elapsed)
    fixed_in = min(max(0.0, float(matched.get("fixed_ms", 0.0) or 0.0)), elapsed)
    min_in = min(max(0.0, float(matched.get("minimum_ms", 0.0) or 0.0)), elapsed)
    non_hbm_floor = min(elapsed, max(min_in, fixed_in + max(cube, vec, link, other)))
    zero_h = min(elapsed, max(non_hbm_floor, elapsed - hbm))
    exposed_h = max(0.0, elapsed - zero_h)
    if exposed_h > _PIPE_EQUIV_TOL and zero_h > _PIPE_EQUIV_TOL:
        pre_id = _unique_aux_id(node_id, "non_hbm", used)
        h_cov = min(max(0.0, hbm - exposed_h), max(cube, vec))
        return [
            {
                **item, "id": pre_id, "predecessors": preds, **base_extra,
                "cube_ms": cube, "vector_ms": vec, "hbm_ms": h_cov, "link_ms": link,
                "fixed_ms": max(0.0, zero_h - max(cube, vec, link)),
                "launch_ms": zero_h,
            },
            {
                **item, "id": node_id, "predecessors": (pre_id,), **base_extra,
                "cube_ms": 0.0, "vector_ms": 0.0, "hbm_ms": exposed_h, "link_ms": 0.0,
                "fixed_ms": 0.0, "launch_ms": 0.0,
            },
        ]
    if exposed_h > _PIPE_EQUIV_TOL:
        return [{
            **item, "id": node_id, "predecessors": preds, **base_extra,
            "cube_ms": 0.0, "vector_ms": 0.0, "hbm_ms": exposed_h, "link_ms": 0.0,
            "fixed_ms": max(0.0, elapsed - exposed_h), "launch_ms": 0.0,
        }]
    h_cov = min(hbm, max(cube, vec))
    return [{
        **item, "id": node_id, "predecessors": preds, **base_extra,
        "cube_ms": cube, "vector_ms": vec, "hbm_ms": h_cov, "link_ms": link,
        "fixed_ms": max(0.0, elapsed - max(cube, vec, link)),
        "launch_ms": elapsed,
    }]


def executed_occurrence_work_graph(
    graph_report: Mapping[str, JsonTree] | None,
    operator_rows: Sequence[Mapping[str, JsonTree]],
    *,
    op_physical_ids: Mapping[tuple[int, str], str] | None = None,
) -> PhysicalWorkGraph | None:
    """Realized occurrence DAG reconciled to the Engine's executed spans without rescaling pipes."""
    if not graph_report:
        return None
    timeline = tuple(_mapping_rows(graph_report.get("timeline")))
    if not timeline:
        return None
    index = _priced_pipes(operator_rows, graph_report)
    input_ready = float(_efficiency_number(graph_report.get("input_ready_ms", 0.0) or 0.0))
    used: set[str] = {
        str(item["id"]) for item in timeline if item.get("id") is not None
    }
    rows: list[dict[str, JsonTree]] = []
    for idx, (item, (wait, elapsed, abs_release)) in enumerate(
        zip(timeline, _causal_split(timeline, input_ready), strict=True)
    ):
        node_id = str(item["id"]) if item.get("id") is not None else f"occurrence{idx}"
        used.add(node_id)
        preds = tuple(str(pred) for pred in _row_sequence(item.get("predecessors")))
        if wait > _PIPE_EQUIV_TOL and abs_release > _PIPE_EQUIV_TOL:
            rel_id = _unique_aux_id(node_id, "release", used)
            rows.append({
                "id": rel_id, "predecessors": (),
                "cube_ms": 0.0, "vector_ms": 0.0, "hbm_ms": 0.0, "link_ms": 0.0,
                "fixed_ms": abs_release, "launch_ms": abs_release,
            })
            preds = (*preds, rel_id)
        matched = _match_timeline_item(item, index, op_physical_ids=op_physical_ids)
        res_ids = _occurrence_resource_ids(item, matched)
        rows.extend(_executed_stage_rows(item, node_id, preds, res_ids, matched, elapsed, used))
    return graph_from_occurrences(rows)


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
    graph_report: Mapping[str, JsonTree] | None,
    operator_rows: Sequence[Mapping[str, JsonTree]],
    *,
    graph: PhysicalWorkGraph | None = None,
) -> _OccurrenceRoofline | None:
    """Critical-path roofline over actual timeline occurrences, never grouped rows.

    Every timeline node retains its own physical resource service and the
    realized data/stream/state/rendezvous predecessor edges.  Occurrences are
    never deduplicated: repeated layers keep their full multiplicity.
    """
    if graph is None:
        graph = occurrence_work_graph(graph_report, operator_rows)
    if graph is None:
        return None
    roofline = critical_path_roofline(
        graph, RooflineTargets(cube=1.0, vector=1.0,
                               hbm=1.0, link=1.0))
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
    """Serialize the realized occurrence DAG as public node/edge rows.

    The object graph stays available through ``_retain_graph``. The compact
    public form preserves realized predecessors and physical resource identities
    when a report is serialized.
    """
    if graph is None:
        return None
    return {
        "schema": OCCURRENCE_DAG_SCHEMA,
        "nodes": tuple((
            str(node.node_id),
            float(node.cube_ms), float(node.vector_ms),
            float(node.hbm_ms), float(node.link_ms),
            float(node.launch_ms), float(node.fixed_ms),
            tuple(str(before) for before in node.predecessors),
            int(node.occurrences),
            tuple((str(resource), str(identity))
                  for resource, identity in node.resource_ids),
            tuple((str(identity), float(service))
                  for identity, service in node.link_services),
        ) for node in graph.nodes),
        "edges": tuple((str(before), str(after))
                       for before, after in graph.edges),
    }


def _occurrence_dag_graph(payload: JsonTree) -> PhysicalWorkGraph | None:
    """Rebuild the realized occurrence DAG from its public node/edge form."""
    if not isinstance(payload, Mapping) or payload.get("schema") != OCCURRENCE_DAG_SCHEMA:
        return None
    nodes = []
    for raw_node in _row_sequence(payload.get("nodes")):
        match _row_sequence(raw_node):
            case [node_id, cube, vector, hbm, link, launch, fixed, preds, count, ids, *rest]:
                nodes.append(PhysicalWorkNode(
                    node_id=str(node_id), cube_ms=float(_efficiency_number(cube)),
                    vector_ms=float(_efficiency_number(vector)), hbm_ms=float(_efficiency_number(hbm)),
                    link_ms=float(_efficiency_number(link)), launch_ms=float(_efficiency_number(launch)),
                    fixed_ms=float(_efficiency_number(fixed)),
                    predecessors=tuple(str(pred) for pred in _row_sequence(preds)),
                    occurrences=int(_efficiency_number(count)),
                    resource_ids=tuple((str(role), str(identity)) for role, identity in _pairs(ids)),
                    link_services=tuple((str(identity), float(_efficiency_number(service)))
                                        for identity, service in _pairs(rest[0] if rest else None)),
                ))
            case _:
                raise ModelingError("efficiency_occurrence_dag_node_invalid")
    return PhysicalWorkGraph(
        tuple(nodes),
        tuple((str(before), str(after)) for before, after in _pairs(payload.get("edges"))),
    )


_HardwarePeaks = Mapping[str, Device | tuple[Device, ...] | Mapping[str, float] | float | str]


def _analyze_operator_rows(
    rows: Sequence[Mapping[str, JsonTree]],
    parsed: CaseSpec,
    obs_map: Mapping[str, float],
    pmu_map: Mapping[str, Mapping[str, float]],
    resource_rates: Mapping[str, float] | None = None,
) -> list[dict[str, JsonTree]]:
    analyzed_list: list[dict[str, JsonTree]] = []
    peaks_by_site: dict[tuple[int, int], _HardwarePeaks] = {}
    for row in rows:
        op = row["operator"]
        if not isinstance(op, Mapping):
            raise ModelingError("efficiency_operator_must_be_mapping")
        rep, st = int(_efficiency_number(row.get("replica", 0) or 0)), int(_efficiency_number(op.get("stage", 0) or 0))
        site = (rep, st)
        if site not in peaks_by_site:
            raw_peaks: _HardwarePeaks = extract_hardware_peaks(parsed, stage=st, replica=rep)
            peaks_by_site[site] = raw_peaks
        op_id, phys_id = str(op.get("op_id") or ""), str(row.get("physical_id") or "")
        rec_key = f"{op.get('family', '')}:{op.get('recipe', '')}"
        analyzed: dict[str, JsonTree] = analyze_operator_row(
            row, parsed, peaks=peaks_by_site[site],
            observed_duration_ms=obs_map.get(op_id, obs_map.get(phys_id, obs_map.get(rec_key))),
            pmu=pmu_map.get(op_id, pmu_map.get(phys_id, pmu_map.get(rec_key))),
            resource_rates=resource_rates,
        )
        analyzed_list.append(analyzed)
    return analyzed_list




_RECEIPT_BOUNDS = MappingProxyType({
    "aic": "cube_bound", "aiv": "vector_bound", "hbm": "memory_bound", "l2": "memory_bound",
    "link": "link_bound", "host_dma": "link_bound",
})


def _receipt_operator_row(
    kernel: EvaluatedKernelReceipt, source: OpSpec | None, case: CaseSpec, phase: str,
    observed: Mapping[str, float], pmu: Mapping[str, Mapping[str, float]],
) -> dict[str, JsonTree]:
    replica, stage, rank, op_id = kernel.occurrence_key
    recipe = source.recipe if source is not None else kernel.implementation_id
    physical = physical_id(source) if source is not None else op_id
    recipe_key = f"{kernel.family}:{recipe}"
    baseline_ms = kernel.duration_us / US_PER_MS
    duration_ms = observed.get(op_id, observed.get(physical, observed.get(recipe_key, baseline_ms)))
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
    cv_overlap = None
    if kind == "cv_fused":
        cv_overlap = kernel.cv_overlap_ratio
        counters = pmu.get(op_id, pmu.get(physical, pmu.get(recipe_key, {})))
        if any(key in counters for key in {"aic_mac_time_us", "aiv_vec_time_us", "compute_span_us"}):
            cube_us = counters.get("aic_mac_time_us", cube_ms * US_PER_MS)
            vec_us = counters.get("aiv_vec_time_us", vec_ms * US_PER_MS)
            slower_us = max(cube_us, vec_us)
            default_span_us = max(duration_ms * US_PER_MS, slower_us)
            if any(key in counters for key in {"aic_wait_time_us", "aiv_wait_time_us"}):
                default_span_us = max(cube_us + counters.get("aic_wait_time_us", 0.0),
                                      vec_us + counters.get("aiv_wait_time_us", 0.0))
            overlap_us = cube_us + vec_us - counters.get("compute_span_us", default_span_us)
            cv_overlap = max(0.0, min(1.0, overlap_us / min(cube_us, vec_us))) if min(cube_us, vec_us) > 0 else 0.0
    roofline_ms = kernel.l_star_us / US_PER_MS
    return {
        "physical_id": physical, "op_id": op_id, "family": kernel.family, "recipe": recipe,
        "replica": replica, "stage": stage, "rank": rank, "layer": source.layer if source is not None else 0,
        "phase": phase, "dtype": source.dtype if source is not None else case.model.compute_dtype,
        "local_shape": source.local_shape if source is not None else (),
        "program": kernel.implementation_id, "occurrences": 1, "duration_ms": duration_ms,
        "total_ms": duration_ms, "start_ms": kernel.start_us / US_PER_MS,
        "exposed_ms": kernel.exposed_us / US_PER_MS, "work_basis": kernel.traffic_basis,
        "fixed_ms": 0.0, "minimum_ms": 0.0, "flops": kernel.compute_ops,
        "matrix_flops": dict(work.value.aic_flops) if work.present else {},
        "vector_ops": kernel.vector_ops, "hbm_bytes": kernel.hbm_total_bytes,
        "hbm_read_bytes": kernel.hbm_read_bytes, "hbm_write_bytes": kernel.hbm_write_bytes,
        "l2_hit_bytes": kernel.l2_hit_bytes, "link_bytes": kernel.link_bytes,
        "mte1_bytes": work.value.mte1_bytes if work.present else 0.0,
        "mte2_bytes": work.value.mte2_aic_bytes + work.value.mte2_aiv_bytes if work.present else 0.0,
        "mte3_bytes": work.value.mte3_bytes if work.present else 0.0,
        "t_cube_ideal_ms": cube_ms, "t_vec_ideal_ms": vec_ms, "t_hbm_ideal_ms": hbm_ms, "t_link_ideal_ms": link_ms,
        "cube_mfu": cube_ms / denom_ms if kernel.compute_ops else None,
        "vec_mfu": vec_ms / denom_ms if kernel.vector_ops else None,
        "mbu": hbm_ms / denom_ms if kernel.hbm_total_bytes else None,
        "link_util": link_ms / denom_ms if kernel.link_bytes else None,
        "bound_type": kernel.bound_type, "dominant_bound": bound, "operator_kind": kind,
        "roofline_ideal_ms": roofline_ms, "roofline_efficiency": roofline_ms / denom_ms,
        "cv_overlap_ratio": cv_overlap, "cv_dominant_bound": f"cv_{bound}" if kind == "cv_fused" else None,
        "cv_roofline_efficiency": roofline_ms / denom_ms if kind == "cv_fused" else None,
        "cv_compute_share_ratio": vec_ms / (cube_ms + vec_ms) if kind == "cv_fused" and cube_ms + vec_ms else None,
    }


def _receipt_graph_report(
    plan: PhysicalKernelPlan, receipt: EvaluatedOriginReceipt, timeline_replicas: Iterable[int] | None,
) -> dict[str, JsonTree]:
    replicas = None if timeline_replicas is None else set(timeline_replicas)
    timeline: list[dict[str, JsonTree]] = []
    node_ids: dict[OccurrenceKey, str] = {}
    predecessors: dict[OccurrenceKey, list[str]] = {}
    for kernel in receipt.kernels:
        replica, stage, rank, op_id = key = kernel.occurrence_key
        if replicas is not None and replica not in replicas:
            continue
        node_ids[key] = f"r{replica}:s{stage}:d{rank}:{op_id}"
        predecessors[key] = []
        timeline.append({
            "id": node_ids[key], "op_id": op_id, "replica": replica, "stage": stage,
            "family": kernel.family, "predecessors": predecessors[key],
            "resource_ids": {role: f"{prefix}@d{rank}" for role, prefix in _SITE_RESOURCE_PREFIX.items()},
            "ready_ms": kernel.start_us / US_PER_MS, "complete_ms": (kernel.start_us + kernel.duration_us) / US_PER_MS,
            "elapsed_ms": kernel.duration_us / US_PER_MS,
        })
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
    return {
        "boundary": "evaluated_origin_receipt",
        "duration_ms": receipt.summary.step_span_us / US_PER_MS,
        "timeline": timeline,
    }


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


def _graph_projection(report: Mapping[str, _InputValue]) -> dict[str, JsonTree]:
    fields = ("duration_ms", "timeline", "resources", "input_ready_ms", "complete_ms",
              "boundary", "isolated", "operator_occurrences", "accel_status", "engine_backend")
    return {key: _report_value(report[key]) for key in fields if key in report}


def _operator_rows(value: _InputValue) -> list[Mapping[str, JsonTree]]:
    if not isinstance(value, Iterable):
        raise TypeError("efficiency_operator_rows_must_be_iterable")
    rows: list[Mapping[str, JsonTree]] = []
    for row in value:
        if not isinstance(row, Mapping):
            raise TypeError("efficiency_operator_row_must_be_mapping")
        rows.append(_json_row(row))
    return rows


def _read_physical_ids(value: _InputValue) -> _PhysicalIds | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError("efficiency_physical_ids_must_be_mapping")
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


def _physical_pipe_rates(case: CaseSpec, graph_report: Mapping[str, JsonTree] | None) -> dict[str, float]:
    if graph_report is None or not graph_report.get("resources"):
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


_OperatorRows = Sequence[Mapping[str, JsonTree]]
_PrecomputedGraph = tuple[Mapping[int, Sequence[OpSpec]], CaseSpec, dict[str, JsonTree]]


def _efficiency_inputs(
    case: CaseSpec, *, phase: str, tokens: int, context: int, sequences: int, scope: str,
    operator_report: Mapping[str, _InputValue] | None, graph_report: Mapping[str, JsonTree] | None,
    precomputed_graph: _PrecomputedGraph | None, observed_durations_ms: Mapping[str, float] | None,
    pmu_by_op: Mapping[str, Mapping[str, float]] | None, run_graph: bool,
    evaluation_context: EvaluationContext | None, timeline_replicas: Iterable[int] | None,
    admission_mode: SimulationAdmissionMode,
) -> tuple[_OperatorRows, _OperatorRows, Mapping[str, JsonTree] | None, _PhysicalIds | None, EvaluatedOriginReceipt | None]:
    obs_map, pmu_map = observed_durations_ms or {}, pmu_by_op or {}
    if operator_report is None and precomputed_graph is None:
        from mindie_agent.sim.hub.spine import CanonicalOriginSpine

        step_phase: Phase = "prefill" if phase == "prefill" else "decode"
        step_scope: Scope = "body" if scope == "body" else "model"
        request = StepRequest(step_phase, tokens, context, sequences, step_scope, admission_mode=admission_mode)
        table = evaluation_context.bindings.primitive_table if evaluation_context is not None else None
        plan, receipt, executable = CanonicalOriginSpine.analyze_network_efficiency(
            case, request, primitive_table=Slot.of(table) if table is not None else Slot(),
        )
        sources = {(entry.replica, op.op_id): op for entry in executable for op in entry.ops}
        analyzed = [
            _receipt_operator_row(kernel, sources.get((kernel.occurrence_key[0], kernel.occurrence_key[-1])),
                                  case, phase, obs_map, pmu_map)
            for kernel in receipt.kernels
        ]
        if graph_report is None and run_graph:
            graph_report = _receipt_graph_report(plan, receipt, timeline_replicas)
        return analyzed, analyzed, graph_report, None, receipt

    if operator_report is not None:
        all_raw_rows = _operator_rows(operator_report["operators"])
        extra = operator_report.get("_all_replica_operators")
        extra_source = _operator_rows(extra) if extra else all_raw_rows
        op_physical_ids = _read_physical_ids(operator_report.get("_op_physical_ids"))
    else:
        assert precomputed_graph is not None
        precomputed_ops, auto_graph = _fast_operator_and_graph_reports(
            precomputed_graph, evaluation_context=evaluation_context,
        )
        if graph_report is None:
            graph_report = auto_graph
        all_raw_rows = precomputed_ops["operators"]
        extra_source = precomputed_ops.get("_all_replica_operators", all_raw_rows)
        op_physical_ids = precomputed_ops["_op_physical_ids"]

    lead_replica = min((int(_efficiency_number(row.get("replica") or 0)) for row in all_raw_rows), default=0)
    lead_rows = [row for row in all_raw_rows if int(_efficiency_number(row.get("replica") or 0)) == lead_replica]
    extra_rows = [row for row in extra_source if int(_efficiency_number(row.get("replica") or 0)) != lead_replica]
    all_analyzed = _analyze_operator_rows(
        [*lead_rows, *extra_rows], case, obs_map, pmu_map, resource_rates=_graph_resource_rates(graph_report) or None,
    )
    lead_analyzed = all_analyzed[:len(lead_rows)] if extra_rows else all_analyzed
    return lead_analyzed, all_analyzed, graph_report, op_physical_ids, None


def _operator_breakdowns(
    analyzed_ops: _OperatorRows, safe_graph_ms: float, operator_sum_ms: float, *, include_exposure: bool,
) -> dict[str, JsonTree]:
    def _agg(items: Sequence[Mapping[str, JsonTree]]) -> dict[str, float]:
        g_ms = sum(_efficiency_number(row["total_ms"]) for row in items)
        denom = max(g_ms, 1e-12)
        occurrences = [int(_efficiency_number(row["occurrences"])) for row in items]
        h_id, c_id, v_id, l_id = (
            sum(_efficiency_number(row[field]) * count for row, count in zip(items, occurrences, strict=True))
            for field in ("t_hbm_ideal_ms", "t_cube_ideal_ms", "t_vec_ideal_ms", "t_link_ideal_ms")
        )
        return {
            "occurrences": sum(occurrences), "duration_ms": g_ms, "total_ms": g_ms,
            "share_of_step": g_ms / safe_graph_ms, "share_of_operator_sum": g_ms / max(operator_sum_ms, 1e-12),
            "mbu": h_id / denom, "cube_mfu": c_id / denom, "vec_mfu": v_id / denom, "link_util": l_id / denom,
            "roofline_efficiency": max(h_id, c_id, v_id, l_id) / denom,
            **({"exposed_ms": sum(_efficiency_number(row["exposed_ms"]) for row in items)}
               if include_exposure else {}),
        }

    fam_g: defaultdict[tuple[str, str], list[Mapping[str, JsonTree]]] = defaultdict(list)
    bound_g: defaultdict[str, list[Mapping[str, JsonTree]]] = defaultdict(list)
    kind_g: defaultdict[str, list[Mapping[str, JsonTree]]] = defaultdict(list)
    for x in analyzed_ops:
        fam_g[str(x["family"]), str(x["recipe"])].append(x)
        bound_g[str(x["dominant_bound"])].append(x)
        kind_g[str(x["operator_kind"])].append(x)

    by_family: list[dict[str, JsonTree]] = [{"family": f, "recipe": r, **_agg(items)} for (f, r), items in fam_g.items()]
    by_family.sort(key=lambda row: -_efficiency_number(row["total_ms"]))
    return {
        "breakdown_by_family": by_family,
        "breakdown_by_bound": {bound: _agg(bound_g.get(bound, ())) for bound in _BOUNDS},
        "breakdown_by_kind": {kind: _agg(kind_g.get(kind, ())) for kind in _KINDS},
    }


def _sum_operator_work(rows: _OperatorRows) -> tuple[dict[str, float], dict[int, dict[str, float]]]:
    totals = {"flops": 0.0, "vector_ops": 0.0, "hbm_bytes": 0.0,
              "link_bytes": 0.0, "cube_ms": 0.0, "vec_ms": 0.0,
              "hbm_ms": 0.0, "link_ms": 0.0, "roofline_ms": 0.0}
    stage_pipes: dict[int, dict[str, float]] = {}
    for analyzed in rows:
        occurrences = int(_efficiency_number(analyzed["occurrences"]))
        totals["flops"] += _efficiency_number(analyzed["flops"]) * occurrences
        totals["vector_ops"] += _efficiency_number(analyzed["vector_ops"]) * occurrences
        totals["hbm_bytes"] += _efficiency_number(analyzed["hbm_bytes"]) * occurrences
        totals["link_bytes"] += _efficiency_number(analyzed["link_bytes"]) * occurrences
        totals["cube_ms"] += _efficiency_number(analyzed["t_cube_ideal_ms"]) * occurrences
        totals["vec_ms"] += _efficiency_number(analyzed["t_vec_ideal_ms"]) * occurrences
        totals["hbm_ms"] += _efficiency_number(analyzed["t_hbm_ideal_ms"]) * occurrences
        totals["link_ms"] += _efficiency_number(analyzed["t_link_ideal_ms"]) * occurrences
        totals["roofline_ms"] += _efficiency_number(analyzed["roofline_ideal_ms"]) * occurrences
        st_bucket = stage_pipes.setdefault(
            int(_efficiency_number(analyzed["stage"])), {"cube": 0.0, "vec": 0.0, "hbm": 0.0, "link": 0.0})
        st_bucket["cube"] += _efficiency_number(analyzed["t_cube_ideal_ms"]) * occurrences
        st_bucket["vec"] += _efficiency_number(analyzed["t_vec_ideal_ms"]) * occurrences
        st_bucket["hbm"] += _efficiency_number(analyzed["t_hbm_ideal_ms"]) * occurrences
        st_bucket["link"] += _efficiency_number(analyzed["t_link_ideal_ms"]) * occurrences
    return totals, stage_pipes


def analyze_network_efficiency(
    case: CaseSpec | Mapping[str, JsonTree], *, phase: str = "decode", tokens: int = DEFAULT_TOKENS, context: int = DEFAULT_CONTEXT, sequences: int = DEFAULT_SEQUENCES, scope: str | None = None,
    operator_report: Mapping[str, _InputValue] | None = None, graph_report: Mapping[str, JsonTree] | None = None,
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
    # A supplied report is not an escape hatch: its rows must be modeled too.
    from ..network.unmodeled_gate import assert_report_supported, assert_timing_supported

    assert_timing_supported(parsed, entry="analyze_network_efficiency")
    for external_report in (operator_report, graph_report):
        if external_report is not None:
            assert_report_supported(
                {key: project_json(external_report[key]) for key in ("operators", "timeline") if key in external_report},
                entry="analyze_network_efficiency",
            )
    caller_supplied_graph = graph_report is not None
    # Bind public identity to a full, unmodified projection of the evaluated plan.
    pure_receipt_projection = (
        not caller_supplied_graph and operator_report is None and _precomputed_graph is None
        and observed_durations_ms is None and pmu_by_op is None and timeline_replicas is None
    )
    analyzed_ops, graph_analyzed_ops, graph_report, op_physical_ids, receipt = _efficiency_inputs(
        parsed, phase=phase, tokens=tokens, context=context, sequences=sequences, scope=scope,
        operator_report=operator_report, graph_report=graph_report, precomputed_graph=_precomputed_graph,
        observed_durations_ms=observed_durations_ms, pmu_by_op=pmu_by_op, run_graph=run_graph,
        evaluation_context=evaluation_context, timeline_replicas=timeline_replicas, admission_mode=admission_mode,
    )
    totals, stage_pipes = _sum_operator_work(analyzed_ops)
    operator_sum_ms = sum(_efficiency_number(row["total_ms"]) for row in analyzed_ops)
    canonical_receipt = receipt if pure_receipt_projection else None
    if canonical_receipt is not None:
        graph_duration_ms = canonical_receipt.summary.step_span_us / US_PER_MS
    elif graph_report is not None and (caller_supplied_graph or receipt is None) and observed_durations_ms is None:
        graph_duration_ms = _efficiency_number(graph_report["duration_ms"])
    else:
        graph_duration_ms = operator_sum_ms
    safe_graph_ms = max(graph_duration_ms, 1e-12)
    stage_count = max(1, len(stage_pipes))
    tot_flops, tot_vec_ops = totals["flops"], totals["vector_ops"]
    tot_hbm_b, tot_link_b = totals["hbm_bytes"], totals["link_bytes"]
    tot_cube_id, tot_vec_id = totals["cube_ms"], totals["vec_ms"]
    tot_hbm_id, tot_link_id = totals["hbm_ms"], totals["link_ms"]
    serial_roof_id = totals["roofline_ms"]
    tot_roof_id = max(
        (max(bucket.values(), default=0.0) for bucket in stage_pipes.values()),
        default=0.0,
    )
    cv_ops = [x for x in analyzed_ops if x["operator_kind"] == "cv_fused" and x["cv_overlap_ratio"] is not None]
    cv_ms = sum(_efficiency_number(x["total_ms"]) for x in cv_ops)
    network_cv_overlap = (sum(_efficiency_number(x["cv_overlap_ratio"]) * _efficiency_number(x["total_ms"]) for x in cv_ops) / cv_ms) if cv_ms > 0 else None

    physical_pipe_rates = _physical_pipe_rates(parsed, graph_report)
    occurrence_graph = occurrence_work_graph(
        graph_report, graph_analyzed_ops, op_physical_ids=op_physical_ids,
        physical_pipe_rates=physical_pipe_rates,
    )
    attribution = (
        _receipt_attribution(receipt, occurrence_graph is not None)
        if receipt is not None and not caller_supplied_graph
        else attribute_program(
            graph_report, analyzed_ops, occurrence_graph=occurrence_graph,
            graph_operator_rows=graph_analyzed_ops if graph_analyzed_ops is not analyzed_ops else None,
            op_physical_ids=op_physical_ids, physical_pipe_rates=physical_pipe_rates,
        )
    )
    occurrence_roofline = occurrence_critical_path(graph_report, graph_analyzed_ops, graph=occurrence_graph)
    if occurrence_roofline is not None:
        tot_roof_id = occurrence_roofline["physical_ideal_ms"]
    critical_ms = occurrence_roofline["critical_path_ideal_ms"] if occurrence_roofline else None
    target_ms = occurrence_roofline["critical_path_target_ms"] if occurrence_roofline else None
    cut_ms = max(occurrence_roofline["resource_cut_bounds"].values(), default=0.0) if occurrence_roofline else None
    pipe_cut_ms = max(
        (_efficiency_number(row["capacity_bound_ms"])
         for row in _mapping_rows(attribution.get("resource_service")) if "physical_capacity_per_ms" in row),
        default=0.0,
    )
    if pipe_cut_ms > 0.0:
        cut_ms = max(cut_ms or 0.0, pipe_cut_ms)
        tot_roof_id = max(tot_roof_id, pipe_cut_ms)
    stage_span_ms = stage_count * safe_graph_ms
    nominal: dict[str, JsonTree] = {
        "cube_mfu": tot_cube_id / stage_span_ms, "vec_mfu": tot_vec_id / stage_span_ms,
        "mbu": tot_hbm_id / stage_span_ms, "link_util": tot_link_id / safe_graph_ms,
        "roofline_efficiency": tot_roof_id / safe_graph_ms,
        "denominator": "graph_span_ms", "semantics": "nominal_peak_relative_work_over_span",
    }
    graph_accel = graph_report.get("accel_status") if graph_report is not None else None
    engine_backend = (graph_report or {}).get("engine_backend")
    if receipt is not None and not caller_supplied_graph:
        summary = receipt.summary
        nominal.update(cube_mfu=summary.mfu, vec_mfu=summary.vec_mfu, mbu=summary.mbu,
                       link_util=summary.link_util, roofline_efficiency=summary.overlap_efficiency,
                       semantics="evaluated_origin_receipt_over_step_span")
        critical_ms = target_ms = summary.l_star_critical_path_us / US_PER_MS
        cut_ms = summary.l_star_resource_cut_us / US_PER_MS
        tot_roof_id = summary.l_star_step_us / US_PER_MS
        engine_backend = "c_native" if summary.native_op_count or any(
            kernel.native_accel_used for kernel in receipt.kernels
        ) else "python"
        graph_accel = {"backend": engine_backend, "native_steps": summary.native_op_count,
                       "python_steps": summary.python_continuation_count, "reasons": summary.native_disabled_reasons}
    utilization = attribution.get("service_utilization_by_role")
    from ..frontend.body_spec import describe_included_components
    report: dict[str, JsonTree | PhysicalWorkGraph] = {
        "schema": "mindie-sim.efficiency/1",
        "engine_backend": engine_backend,
        "accel_status": graph_accel,
        "geometry": {"phase": phase, "tokens": tokens, "context": context, "sequences": sequences, "scope": scope},
        "included_components": describe_included_components(parsed, scope=scope),
        "total_flops": tot_flops, "total_vector_ops": tot_vec_ops, "total_hbm_bytes": tot_hbm_b, "total_link_bytes": tot_link_b,
        "total_cube_ideal_ms": tot_cube_id, "total_vec_ideal_ms": tot_vec_id, "total_hbm_ideal_ms": tot_hbm_id, "total_link_ideal_ms": tot_link_id,
        "total_roofline_ideal_ms": tot_roof_id, "operator_serial_roofline_ideal_ms": serial_roof_id, "operator_sum_ms": operator_sum_ms, "graph_duration_ms": graph_duration_ms,
        "network_cube_mfu": nominal["cube_mfu"], "network_vec_mfu": nominal["vec_mfu"], "network_mbu": nominal["mbu"],
        "network_link_util": nominal["link_util"], "network_roofline_efficiency": nominal["roofline_efficiency"],
        "nominal": nominal, "effective_service_utilization": dict(utilization) if isinstance(utilization, Mapping) else {},
        "critical_path_roofline_ms": critical_ms,
        "critical_path_roofline_target_ms": target_ms,
        "critical_path_nodes": (occurrence_roofline["critical_path_nodes"]
                                if occurrence_roofline else ()),
        "critical_path_occurrence_nodes": (occurrence_roofline["occurrence_nodes"]
                                           if occurrence_roofline else 0),
        "physical_resource_cut_ms": cut_ms,
        "attribution": attribution,
        "operator_serial_roofline_efficiency": serial_roof_id / max(operator_sum_ms, 1e-12), "network_cv_overlap": network_cv_overlap,
        **_operator_breakdowns(analyzed_ops, safe_graph_ms, operator_sum_ms, include_exposure=receipt is not None),
        "operators": analyzed_ops,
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


def _operator_fit_signature(op: Mapping[str, JsonTree]) -> str:
    signature: dict[str, JsonTree] = {"op_id": op.get("op_id") or "", "family": op.get("family", ""), "recipe": op.get("recipe", ""), "dtype": op.get("dtype", ""), "local_shape": list(_row_sequence(op.get("local_shape"))), "flops": round(float(_efficiency_number(op.get("flops", 0.0))), _WORK_SIGNATURE_PRECISION_DIGITS), "vector_ops": round(float(_efficiency_number(op.get("vector_ops", 0.0))), _WORK_SIGNATURE_PRECISION_DIGITS), "hbm_bytes": round(float(_efficiency_number(op.get("hbm_bytes", 0.0))), _WORK_SIGNATURE_PRECISION_DIGITS), "link_bytes": round(float(_efficiency_number(op.get("link_bytes", 0.0))), _WORK_SIGNATURE_PRECISION_DIGITS)}
    return json.dumps(signature, sort_keys=True, separators=(",", ":"))


class _PipeDecomposition(TypedDict):
    fixed_ms: float
    minimum_ms: float
    service_ms: float
    work_ideal_ms: dict[str, float]
    roofline_ideal_ms: float
    nominal_work_lower_bound_utilization: dict[str, float | None]
    candidate_pipes: list[str]
    bottleneck_pipe: None
    bottleneck_identified: bool
    bottleneck_evidence: None
    identification: str
    unidentified_pipes: list[str]
    t_hbm_eff_ms: None
    t_cube_eff_ms: None
    t_vec_eff_ms: None
    t_link_eff_ms: None
    effective_mbu: None
    effective_cube_mfu: None
    effective_vec_mfu: None
    effective_link_util: None


def _decompose_operator_pipes(op: Mapping[str, JsonTree]) -> _PipeDecomposition:
    """Export per-pipe work/nominal bounds without identifying a bottleneck from total duration."""
    t_base, t_min = float(_efficiency_number(op["duration_ms"])), float(_efficiency_number(op.get("minimum_ms", 0.0) or 0.0))
    t_fixed = min(max(float(_efficiency_number(op["fixed_ms"])), t_min), t_base)
    service_ms = max(0.0, t_base - t_fixed)
    ideals = {"hbm": float(_efficiency_number(op["t_hbm_ideal_ms"])), "cube": float(_efficiency_number(op["t_cube_ideal_ms"])),
              "vec": float(_efficiency_number(op["t_vec_ideal_ms"])), "link": float(_efficiency_number(op["t_link_ideal_ms"]))}
    active = {pipe: value for pipe, value in ideals.items() if value > 0.0}
    nominal_lower = {pipe: (value / service_ms if service_ms > 0.0 else None) for pipe, value in ideals.items()}
    return {
        "fixed_ms": t_fixed, "minimum_ms": t_min, "service_ms": service_ms,
        "work_ideal_ms": ideals, "roofline_ideal_ms": max(active.values(), default=0.0),
        "nominal_work_lower_bound_utilization": nominal_lower,
        "candidate_pipes": sorted(active),
        "bottleneck_pipe": None,
        "bottleneck_identified": False,
        "bottleneck_evidence": None,
        "identification": "total_duration_does_not_identify_pipe_bottleneck",
        "unidentified_pipes": sorted(active),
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
    by_recipe: defaultdict[str, list[_PipeDecomposition]] = defaultdict(list)
    for op in _operator_rows(base["operators"]):
        dec, sig_key = _decompose_operator_pipes(op), _operator_fit_signature(op)
        fields = _json_row(dec)
        by_key[sig_key] = fields
        by_recipe[f"{op['family']}:{op['recipe']}"].append(dec)
        fitted_ops.append({"signature_key": sig_key, "op_id": op["op_id"], "family": op["family"], "recipe": op["recipe"], "operator_kind": op["operator_kind"], "dominant_bound": op["dominant_bound"], "occurrences": op["occurrences"], "duration_ms": op["duration_ms"], "fixed_us": dec["fixed_ms"] * 1000.0, **fields})
    summaries: list[dict[str, JsonTree]] = []
    for rk, items in sorted(by_recipe.items()):
        summaries.append({
            "family": rk.split(":", 1)[0], "recipe": rk.split(":", 1)[1],
            "fixed_us": sum(x["fixed_ms"] for x in items) / len(items) * 1000.0,
            "candidate_pipes": sorted({pipe for x in items for pipe in x["candidate_pipes"]}),
            "nominal_work_lower_bound_utilization": {
                pipe: max((x["nominal_work_lower_bound_utilization"].get(pipe) or 0.0) for x in items)
                for pipe in ("hbm", "cube", "vec", "link")
            },
            "bottleneck_pipe": None, "bottleneck_identified": False,
            "identification": "total_duration_does_not_identify_pipe_bottleneck",
            "effective_mbu": None, "effective_cube_mfu": None,
            "effective_vec_mfu": None, "effective_link_util": None,
        })
    report = {"schema": "mindie-sim.roofline-fit/1", "geometry": _report_value(base["geometry"]), "fitted_regimes": summaries, "operators": fitted_ops, "by_key": by_key,
            "identification_scope": "total_duration_exports_nominal_work_bounds_but_does_not_identify_pipe_bottleneck"}


    return plain_json_object(wire_mapping(project_json(report), "efficiency_fit_report_must_be_mapping"))


_LinkSignature = tuple[str, str, float, tuple[float, ...], int, tuple[tuple[int, float], ...]]


def _replica_link_signature(case: CaseSpec, replica: int) -> tuple[_LinkSignature, ...]:
    from ..collectives.topology import Topology

    topology = Topology(case.machine, case.runtime.parallel)
    ranks = [
        int(rank)
        for st in range(case.runtime.parallel.pp)
        for rank in topology.ranks(replica, st)
    ]
    local_idx = {rank: idx for idx, rank in enumerate(ranks)}
    rank_set = set(ranks)
    sig: list[_LinkSignature] = []
    for lnk in case.machine.links:
        if not (rank_set & set(lnk.members)):
            continue
        ep_sig = tuple(sorted(
            (local_idx[int(r)], float(rate))
            for r, rate in lnk.endpoint_rates
            if int(r) in local_idx
        ))
        sig.append((
            lnk.channel, lnk.semantics, float(lnk.capacity_bytes_per_ms),
            lnk.switch_capacity_bytes_per_ms.entries, len(lnk.members), ep_sig,
        ))
    sig.sort()
    return tuple(sig)


def _can_reuse_lead_replica(
    eff_case: CaseSpec,
    graphs: Mapping[int, Sequence[OpSpec]],
    lead: int,
    has_kg: bool,
) -> bool:
    from ..sharding.local_tp import rank_zero_graph_reuse

    if not eff_case.machine.homogeneous:
        return False
    if not rank_zero_graph_reuse(eff_case.runtime.parallel, len(graphs), has_kg):
        return False
    if len(graphs) <= 1:
        return True
    lead_work = tuple(physical_id(op) for op in graphs[lead])
    lead_links = _replica_link_signature(eff_case, lead)
    for rep, rep_ops in graphs.items():
        if rep == lead:
            continue
        if tuple(physical_id(op) for op in rep_ops) != lead_work:
            return False
        if _replica_link_signature(eff_case, int(rep)) != lead_links:
            return False
    return True


def _lower_and_run_graph(
    case: CaseSpec, *, phase: str, tokens: int, context: int, sequences: int, scope: str,
    run_graph: bool = True, lowered_graphs: Mapping[int, tuple[OpSpec, ...]] | None = None,
    include_submission: bool = False, overlap_async_scheduler: bool = False,
    evaluation_context: EvaluationContext | None = None, fast_span_only: bool = False,
    timeline_replicas: Iterable[int] | None = None,
) -> tuple[Mapping[int, Sequence[OpSpec]], CaseSpec, dict[str, JsonTree] | None]:
    graphs = lowered_graphs if lowered_graphs is not None else target_graphs(case, phase=phase, tokens=tokens, context=context, sequences=sequences, scope=scope)
    lead = min(graphs)
    eff_case = consume_target_declaration(case, graphs)
    has_kg = any(kernel_group_declaration(op) for op in graphs[lead])
    if not run_graph:
        # An explicit run_graph=False is a caller control: a selected MC2 or
        # Local-TP kernel group must not turn it into a full cohort DES run.
        return graphs, eff_case, None
    ext_in = {"analysis_input": 0} if scope == "body" else None
    reuse_lead = _can_reuse_lead_replica(eff_case, graphs, lead, has_kg)
    sg = (TargetGraphSet({lead: graphs[lead]}, kernels=graphs.effective_kernels,
                         selection=graphs.default_selection)
          if isinstance(graphs, TargetGraphSet) else {lead: graphs[lead]}) \
        if reuse_lead else graphs
    # Submission work is represented by the declared scheduler resource on the
    # ordinary submission path; no duration max() is synthesized here.
    if not include_submission:
        from ..execution.layer_runs import execute_native_cohort_graph
        report, _, _ = execute_native_cohort_graph(
            eff_case, sg, external_inputs=ext_in,
            include_submission=False, isolated=False,
            evaluation=evaluation_context,
            fast_span_only=fast_span_only,
            timeline_replicas=tuple(timeline_replicas) if timeline_replicas is not None else None,
        )
    else:
        report = graph_costs(eff_case, sg, external_inputs=ext_in,
                             include_submission=include_submission, isolated=False,
                             evaluation=evaluation_context,
                             fast_span_only=fast_span_only,
                             timeline_replicas=timeline_replicas)
    return graphs, eff_case, _graph_projection(dict(report))


class _PrecomputedOperators(TypedDict):
    operators: list[Mapping[str, JsonTree]]
    _all_replica_operators: NotRequired[list[Mapping[str, JsonTree]]]
    _op_physical_ids: _PhysicalIds


def _fast_operator_and_graph_reports(
    precomputed_graph: tuple[Mapping[int, Sequence[OpSpec]], CaseSpec, dict[str, JsonTree]],
    *, evaluation_context: EvaluationContext | None = None,
) -> tuple[_PrecomputedOperators, dict[str, JsonTree]]:
    """Price operator rows for an explicitly precomputed legacy graph."""
    from ..sharding.local_tp import local_tp_spans_dp

    graphs, eff_case, graph_rep = precomputed_graph
    lead = min(graphs)
    lead_ops = graphs[lead]
    parallel = eff_case.runtime.parallel
    needs_cohort = bool(
        parallel.ep_spans_dp or local_tp_spans_dp(parallel) or parallel.cp_spans_dp
    )
    has_kg = any(kernel_group_declaration(op) for op in lead_ops)
    reuse_lead = _can_reuse_lead_replica(eff_case, graphs, lead, has_kg)
    op_physical_ids = {
        (rep, op.op_id): physical_id(op)
        for rep, rep_ops in graphs.items()
        for op in rep_ops
    }
    if (needs_cohort or len(graphs) > 1) and not reuse_lead:
        cohort_rep = operator_costs(eff_case, graphs, evaluation=evaluation_context)
        cohort_rows = _operator_rows(cohort_rep["operators"])
        return {
            "operators": [row for row in cohort_rows if row.get("replica", lead) == lead],
            "_all_replica_operators": cohort_rows,
            "_op_physical_ids": op_physical_ids,
        }, graph_rep
    op_rep = operator_costs(eff_case, lead_ops, replica=lead, evaluation=evaluation_context)
    lead_rows = _operator_rows(op_rep["operators"])
    if lead != 0:
        lead_rows = [{"replica": lead, **row} for row in lead_rows]
    return {"operators": lead_rows, "_op_physical_ids": op_physical_ids}, graph_rep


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
    graph_report: Mapping[str, JsonTree],
    operator_rows: Sequence[Mapping[str, JsonTree]] | None = None,
    *,
    op_physical_ids: Mapping[tuple[int, str], str] | None = None,
) -> dict[str, JsonTree] | None:
    """Longest dependency path over per-operator service work, never over total duration shares."""
    timeline = tuple(_mapping_rows(graph_report.get("timeline")))
    if not timeline:
        return None
    index = _build_occurrence_index(operator_rows, graph_report, prefer_executed=False)
    nodes = {str(row["id"]): row for row in timeline}
    # Resolve the declared dependency edges once: every later stage consumes the
    # same reduced predecessor tuple instead of re-deriving it per node.
    predecessors: dict[str, tuple[str, ...]] = {}
    successors: dict[str, list[str]] = defaultdict(list)
    for key, row in nodes.items():
        preds = tuple(dict.fromkeys(
            (str(dep) for dep in _row_sequence(row.get("predecessors")) if str(dep) in nodes), False))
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
        raw_isolated = row.get("isolated_ms")
        matched = (
            _match_timeline_item(row, index, op_physical_ids=op_physical_ids)
            if raw_isolated is None else None
        )
        if raw_isolated is not None:
            cost, isolated_basis = max(0.0, float(_efficiency_number(raw_isolated))), True
            service_matches += 1
        elif matched is not None:
            cost, service_matches = max(0.0, float(matched["duration_ms"])), service_matches + 1
        else:
            cost, elapsed_fallback = max(0.0, float(_efficiency_number(row.get("elapsed_ms", 0.0) or 0.0))), elapsed_fallback + 1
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


class _ResourceUtilization(TypedDict):
    resource_count: int
    busy_sum_over_resources_ms: float
    busy_max_ms: float
    capacity_bound_sum_ms: float
    max_busy_share_of_span: float
    busy_sum_interpretation: str


class _AttributedResource(TypedDict):
    resource: str
    role: str
    unit: JsonTree
    work: float
    capacity_per_ms: float
    capacity_bound_ms: float
    physical_capacity_per_ms: NotRequired[float]
    busy_ms: float
    busy_share_of_span: float | None
    idle_ms: float | None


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
    if not graph_report:
        return {"schema": "mindie-sim.attribution/1", "timeline_available": False,
                "span_ms": None, "work_ms": None, "busy_ms": None, "wait_ms": None,
                "resource_service": [], "service_utilization_by_role": {},
                "critical_path": None,
                "notes": ["operator_report_without_graph_report_has_no_wall_clock_attribution"]}
    span = max(0.0, float(_efficiency_number(graph_report.get("duration_ms") or 0.0)))
    timeline = list(_mapping_rows(graph_report.get("timeline")))
    intervals = [(float(_efficiency_number(row.get("ready_ms", 0.0) or 0.0)), float(_efficiency_number(row.get("complete_ms", 0.0) or 0.0))) for row in timeline]
    active_ms, merged = _interval_union_ms(intervals)
    work_ms: float | None = None
    work_occ = 0
    physical = {field: 0.0 for field in ("flops", "vector_ops", "hbm_bytes", "link_bytes")}
    source_rows = list(operator_rows or ())
    isolated = graph_report.get("isolated")
    isolated_map = isolated if isinstance(isolated, Mapping) else None
    from_graph = not source_rows and isolated_map is not None
    if not source_rows and isolated_map is not None:
        source_rows = list(_mapping_rows(isolated_map.get("operators")))
    if source_rows:
        work_ms, work_occ = 0.0, 0
        for row in source_rows:
            nested_op = row.get("operator")
            op = nested_op if isinstance(nested_op, Mapping) else row
            count = max(1, int(_efficiency_number(row.get("occurrences", 1) or 1)))
            raw_total = float(_efficiency_number(row.get("total_ms", 0.0) or 0.0))
            work_ms += raw_total if raw_total else float(_efficiency_number(row.get("duration_ms") or 0.0)) * count
            work_occ += count
            for field in physical:
                physical[field] += float(_efficiency_number(op.get(field, 0.0) or 0.0)) * count
    elif isolated_map:
        work_ms = float(_efficiency_number(isolated_map.get("operator_sum_ms") or 0.0))
        work_occ = int(_efficiency_number(graph_report.get("operator_occurrences", 0) or 0))
    resources: list[_AttributedResource] = []
    by_role: dict[str, _ResourceUtilization] = {}
    for raw in _mapping_rows(graph_report.get("resources")):
        name = str(raw.get("resource", ""))
        busy = max(0.0, float(_efficiency_number(raw.get("busy_ms", 0.0) or 0.0)))
        work = float(_efficiency_number(raw.get("work") or 0.0))
        replay_capacity = float(_efficiency_number(raw.get("capacity_per_ms") or 0.0))
        physical_capacity = (
            physical_resource_supply(name, physical_pipe_rates)
            if physical_pipe_rates else None
        )
        bound = (work / physical_capacity if physical_capacity is not None
                 else max(0.0, float(_efficiency_number(raw.get("capacity_bound_ms") or 0.0))))
        role = _resource_role(name)
        item: _AttributedResource = {"resource": name, "role": role, "unit": raw.get("unit"),
                "work": work, "capacity_per_ms": replay_capacity,
                "capacity_bound_ms": bound, "busy_ms": busy,
                "busy_share_of_span": busy / span if span > 0 else None,
                "idle_ms": max(0.0, span - busy) if timeline else None}
        if physical_capacity is not None:
            item["physical_capacity_per_ms"] = physical_capacity
        resources.append(item)
        group = by_role.setdefault(role, {"resource_count": 0, "busy_sum_over_resources_ms": 0.0, "busy_max_ms": 0.0,
                                          "capacity_bound_sum_ms": 0.0, "max_busy_share_of_span": 0.0,
                                          "busy_sum_interpretation": "sum_over_resources_not_wall_time"})
        group["resource_count"] += 1
        group["busy_sum_over_resources_ms"] += busy
        group["busy_max_ms"] = max(group["busy_max_ms"], busy)
        group["capacity_bound_sum_ms"] += bound
        if span > 0:
            group["max_busy_share_of_span"] = max(group["max_busy_share_of_span"], busy / span)
    resources.sort(key=lambda row: row["capacity_bound_ms"], reverse=True)
    utilization = {role: row["max_busy_share_of_span"] for role, row in sorted(by_role.items())}
    dag_rows = graph_operator_rows if graph_operator_rows is not None else source_rows
    if occurrence_graph is None:
        occurrence_graph = occurrence_work_graph(
            graph_report, dag_rows, op_physical_ids=op_physical_ids,
            physical_pipe_rates=physical_pipe_rates,
        )
    stage_clock: dict[str, JsonTree] | None = None
    stage_dag_graph = executed_occurrence_work_graph(
        graph_report, dag_rows, op_physical_ids=op_physical_ids,
    )
    if stage_dag_graph is None and not physical_pipe_rates:
        stage_dag_graph = occurrence_graph
    if stage_dag_graph is not None:
        stage_attribution = attribute_stage_dag(
            stage_dag_graph,
            boundary=str(graph_report.get("boundary", "device_graph")),
            duration_ms=span,
        )
        stage_clock = {
            key: _report_value(value) for key, value in stage_attribution.items()
            if key not in {"clocks_by_node", "terminal_clocks"}
        }
        # The public attribution is a JSON report; per-node clock objects stay
        # an internal projection, while the terminal clocks are published as a
        # plain mapping.
        terminal = stage_attribution["terminal_clocks"]
        stage_clock["terminal_clocks"] = {
            "all_ms": float(terminal.all_ms),
            "without_communication_ms": float(terminal.without_communication_ms),
            "compute_ms": float(terminal.compute_ms),
            "cube_ms": float(terminal.cube_ms),
        }
    return {
        "schema": "mindie-sim.attribution/1",
        "timeline_available": bool(timeline),
        "boundary": graph_report.get("boundary", "device_graph"),
        "scope": {"work": "supplied_operator_rows", "active": "graph_timeline_all_evaluated_replicas",
                  "busy": "per_resource_engine_busy_only", "span": "graph_complete_ms",
                  "critical_path": "supplied_work_with_timeline_dependencies"},
        "work_ms": work_ms, "work_occurrences": work_occ,
        "physical_work": physical if source_rows else None,
        "work_basis": ("sum_of_operator_service_spans_with_invariant_physical_work" if source_rows and not from_graph else
                       "graph_isolated_operator_rows" if from_graph else
                       "graph_isolated_operator_sum" if graph_report.get("isolated") else None),
        "active_span_ms": active_ms if timeline else None,
        "active_share_of_span": active_ms / span if timeline and span > 0 else None,
        "unaccounted_active_gap_ms": max(0.0, span - active_ms) if timeline else None,
        "busy_ms": None,
        "busy_basis": "no_whole_graph_service_interval_union_available_per_resource_busy_kept",
        "service_busy_union_ms": None,
        "wait_ms": None,
        "wait_basis": "service_start_end_or_pmu_required_not_inferable_from_ready_complete",
        "span_ms": span,
        "complete_ms": float(_efficiency_number(graph_report.get("complete_ms", span) or 0.0)),
        "active_intervals": len(merged),
        "resource_service": [_json_row(item) for item in resources],
        "service_utilization_by_role": utilization,
        "by_role": {role: _json_row(totals) for role, totals in by_role.items()},
        "critical_path": _critical_path_work(
            graph_report, dag_rows, op_physical_ids=op_physical_ids),
        "stage_clock_attribution": stage_clock,
        "exposed_hbm_fixed_plan_ms": (
            stage_clock.get("exposed_hbm_estimate_ms")
            if stage_clock is not None else None),
        "notes": [
            "work_ms is isolated service work and may exceed span_ms when resources overlap",
            "active_span_ms is the union of ready-to-complete operator intervals; it proves presence, not service busy",
            "busy_ms is not published because per-resource Engine busy intervals are not a whole-graph union",
            "per-resource busy_ms and idle_ms are retained; they are not additive across overlapping resources",
            "wait_ms is not inferable from ready-to-complete intervals and stays None without service start/end or PMU evidence",
            "service_utilization_by_role is engine busy/span and is not a nominal MFU/MBU denominator",
            "mte2, mte3 and l2 are reported as their own roles, never folded into hbm",
        ],
    }


_OVERLAP_DEFAULT_SEQUENCES = 16
_OVERLAP_TOLERANCE = 1e-12


def analyze_shared_expert_overlap(
    case: CaseSpec | Mapping[str, JsonTree], *, phase: str = "decode", tokens: int = DEFAULT_TOKENS,
    context: int = DEFAULT_CONTEXT,
    sequences: int = _OVERLAP_DEFAULT_SEQUENCES, scope: str = "body",
) -> dict[str, JsonValue]:
    """Evaluate the causal engine with and without the shared-expert stream."""
    parsed = parse_case(case)

    def evaluate(enabled: bool) -> dict[str, JsonTree | PhysicalWorkGraph]:
        runtime_fields = tuple((key, value) for key, value in parsed.runtime.metadata
                               if key != "overlap_shared_expert")
        runtime = replace(
            parsed.runtime,
            multistream_overlap_shared_expert=bool(enabled),
            metadata=tuple(sorted((*runtime_fields, ("overlap_shared_expert", bool(enabled))))))
        report = analyze_network_efficiency(
            replace(parsed, runtime=runtime), phase=phase, tokens=tokens,
            context=context, sequences=sequences, scope=scope)
        return report

    baseline = evaluate(False)
    overlapped = evaluate(True)
    baseline_ms = float(_efficiency_number(baseline["graph_duration_ms"]))
    overlapped_ms = float(_efficiency_number(overlapped["graph_duration_ms"]))
    baseline_flops = float(_efficiency_number(baseline["total_flops"]))
    overlapped_flops = float(_efficiency_number(overlapped["total_flops"]))
    baseline_hbm = float(_efficiency_number(baseline["total_hbm_bytes"]))
    overlapped_hbm = float(_efficiency_number(overlapped["total_hbm_bytes"]))
    return {
        "schema": "mindie-sim.shared-expert-overlap/1",
        "phase": phase, "tokens": int(tokens), "context": int(context),
        "sequences": int(sequences), "scope": scope,
        "baseline_step_ms": baseline_ms,
        "overlapped_step_ms": overlapped_ms,
        "saved_ms": baseline_ms - overlapped_ms,
        "speedup_ratio": baseline_ms / max(overlapped_ms, _OVERLAP_TOLERANCE),
        "baseline_operator_sum_ms": float(_efficiency_number(baseline["operator_sum_ms"])),
        "overlapped_operator_sum_ms": float(_efficiency_number(overlapped["operator_sum_ms"])),
        "baseline_total_flops": baseline_flops,
        "overlapped_total_flops": overlapped_flops,
        "baseline_total_hbm_bytes": baseline_hbm,
        "overlapped_total_hbm_bytes": overlapped_hbm,
        "flops_conserved": math.isclose(
            baseline_flops, overlapped_flops, rel_tol=_OVERLAP_TOLERANCE, abs_tol=0.0),
        "hbm_bytes_conserved": math.isclose(
            baseline_hbm, overlapped_hbm, rel_tol=_OVERLAP_TOLERANCE, abs_tol=0.0),
    }
