# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exposed-memory attribution and fixed-plan counterfactuals.

[Role] Propagate the four ordered service clocks through a realized physical
  stage DAG, attribute the terminal clocks to Cube/Vector/HBM/Link, and report
  the exact same-plan zero-HBM counterfactual when an execution boundary
  reconciles with the plan.  Service times, never byte/FLOP proportions, drive
  the propagation.
[Invariants] A clock is ``(all, without_communication, compute, cube)``; a
  physical stage contributes ``(max(C,V,H,L), max(C,V,H), max(C,V), C)`` and
  serial composition adds service times instead of rescaling them.  Terminal
  clocks are componentwise maxima over the realized DAG sinks.  HBM exposure is
  ``T_baseline - T_same_plan_zero_hbm``; when the boundary or counterfactual is
  not available the result is ``None``, never a fabricated proportion.  Buckets
  remain nonnegative and telescope to the reported span when the graph is total.
[Timeouts & Locks] Pure arithmetic over bounded node sets; no I/O or locks.
[Side-Effect Policy] Returns new mappings; does not mutate reports or plans.
"""
from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import NotRequired, TypedDict

from mindie_agent.sim.prediction.network.exposed_breakdown import (
    CLOCK_GAP_ABS_FLOOR_MS,
    CLOCK_GAP_LIMIT_FRACTION,
    ExposedClocks,
    finish_breakdown,
    roofline_clocks,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import JsonTree

RESOURCES: tuple[str, ...] = ("cube", "vector", "hbm", "link")
RESOURCE_FIELDS: Mapping[str, str] = {
    "cube": "cube_ms",
    "vector": "vector_ms",
    "hbm": "hbm_ms",
    "link": "link_ms",
}
OCCURRENCE_ID_KEYS: tuple[str, ...] = ("occurrence_id", "node_id", "id")
ROW_ID_KEYS: tuple[str, ...] = ("physical_id", "op_id", "layer")
PREDECESSOR_KEYS: tuple[str, ...] = ("predecessors", "predecessor_ids", "deps")
SERVICE_ROW_KEYS: Mapping[str, tuple[str, ...]] = {
    "cube": ("cube_ms", "t_cube_ideal_ms"),
    "vector": ("vector_ms", "t_vec_ideal_ms"),
    "hbm": ("hbm_ms", "t_hbm_ideal_ms"),
    "link": ("link_ms", "t_link_ideal_ms"),
}
OCCURRENCE_KEYS: tuple[str, ...] = ("occurrences", "occurrence_count", "count")
FIXED_KEYS: tuple[str, ...] = ("fixed_ms", "fixed_launch_ms")
LAUNCH_KEYS: tuple[str, ...] = ("launch_ms",)
RESOURCE_ID_SUFFIXES: tuple[str, ...] = ("_resource", "_physical_id", "_device")
_SITE_RESOURCE_PREFIX: Mapping[str, str] = {
    "cube": "matrix",
    "vector": "vector",
    "hbm": "memory",
    "link": "link",
}


def physical_resource_supply(
    resource: str, pipe_capacities_per_ms: Mapping[str, float],
) -> float | None:
    """Resolve an engine resource to its evidenced die-wide pipe supply.

    Engine site suffixes identify distinct resources. Matrix queues account in
    peak-ms, so only same-unit pipe declarations may replace a denominator.
    """
    pipe = resource.split("@", 1)[0]
    if pipe == "memory":
        pipe = "hbm"
    return pipe_capacities_per_ms.get(pipe)


@dataclass(frozen=True)
class RooflineTargets:
    cube: float = 1.0
    vector: float = 1.0
    hbm: float = 1.0
    link: float = 1.0

    def __post_init__(self) -> None:
        if any(not math.isfinite(value) or value <= 0.0
               or value > 1.0
               for value in (self.cube, self.vector, self.hbm, self.link)):
            raise ModelingError("roofline_target_efficiency_must_be_in_unit_interval")

    def for_resource(self, resource: str) -> float:
        return {
            "cube": self.cube,
            "vector": self.vector,
            "hbm": self.hbm,
            "link": self.link,
        }.get(resource, 1.0)


@dataclass(frozen=True, slots=True)
class _ResourceIdentity:
    resource: str
    identity: str


@dataclass(frozen=True, slots=True)
class _LinkService:
    identity: str
    milliseconds: float


@dataclass(frozen=True, slots=True)
class _PhysicalWorkNodeFields:
    node_id: str = ""
    cube_ms: float = 0.0
    vector_ms: float = 0.0
    hbm_ms: float = 0.0
    link_ms: float = 0.0
    launch_ms: float = 0.0
    fixed_ms: float = 0.0
    predecessors: tuple[str, ...] = ()
    occurrences: int = 1
    identities: tuple[_ResourceIdentity, ...] = ()
    services: tuple[_LinkService, ...] = ()


class PhysicalWorkNode(_PhysicalWorkNodeFields):
    """One actual execution occurrence (or an explicit serial multiplicity).

    ``resource_ids`` maps a logical service class (cube/vector/hbm/link) to the
    physical device identity that serves it.  Absent identities fall back to the
    logical class name, which is the degenerate single-device case.  The default
    multiplicity is one; grouped rows that already fold ``N`` identical
    occurrences may declare ``occurrences=N`` and are then serialized at this
    DAG position by construction, never deduplicated with other rows.
    """

    __slots__ = ()

    def __init__(
        self, node_id: str = "", cube_ms: float = 0.0, vector_ms: float = 0.0,
        hbm_ms: float = 0.0, link_ms: float = 0.0, launch_ms: float = 0.0,
        fixed_ms: float = 0.0, predecessors: tuple[str, ...] = (), occurrences: int = 1,
        resource_ids: tuple[tuple[str, str], ...] = (), link_services: tuple[tuple[str, float], ...] = (),
    ) -> None:
        super().__init__(
            node_id, cube_ms, vector_ms, hbm_ms, link_ms, launch_ms, fixed_ms, predecessors, occurrences,
            tuple(_ResourceIdentity(*entry) for entry in resource_ids),
            tuple(_LinkService(*entry) for entry in link_services),
        )
        self._validate()

    @property
    def resource_ids(self) -> tuple[tuple[str, str], ...]:
        return tuple((entry.resource, entry.identity) for entry in self.identities)

    @property
    def link_services(self) -> tuple[tuple[str, float], ...]:
        return tuple((entry.identity, entry.milliseconds) for entry in self.services)

    def _validate(self) -> None:
        if any(not math.isfinite(value) or value < 0.0
               for value in (self.cube_ms, self.vector_ms, self.hbm_ms,
                             self.link_ms, self.launch_ms, self.fixed_ms)):
            raise ModelingError("physical_work_node_duration_must_be_nonnegative")
        seen_links: set[str] = set()
        for entry in self.services:
            identity, value = entry.identity, entry.milliseconds
            if not identity:
                raise ModelingError(
                    "physical_work_node_resource_identity_must_be_nonempty")
            if not math.isfinite(value) or value < 0.0:
                raise ModelingError("physical_work_node_duration_must_be_nonnegative")
            if identity in seen_links:
                raise ModelingError(
                    f"physical_work_node_resource_duplicate:{identity}")
            seen_links.add(identity)
        if (isinstance(self.occurrences, bool)
                or not isinstance(self.occurrences, int)
                or self.occurrences < 1):
            raise ModelingError(
                "physical_work_node_occurrences_must_be_positive_integer")
        seen: dict[str, str] = {}
        for identity_entry in self.identities:
            resource, identity = identity_entry.resource, identity_entry.identity
            if resource not in RESOURCE_FIELDS:
                raise ModelingError(
                    f"physical_work_node_resource_unknown:{resource}")
            if not identity:
                raise ModelingError(
                    "physical_work_node_resource_identity_must_be_nonempty")
            if resource in seen:
                raise ModelingError(
                    f"physical_work_node_resource_duplicate:{resource}")
            seen[resource] = identity

    def service_ms(self, resource: str) -> float:
        """Total service of one logical class across this node's occurrences."""
        if resource not in RESOURCE_FIELDS:
            raise ModelingError(f"physical_work_node_resource_unknown:{resource}")
        durations = {"cube": self.cube_ms, "vector": self.vector_ms, "hbm": self.hbm_ms, "link": self.link_ms}
        return self.occurrences * durations[resource]

    def physical_resource_id(self, resource: str) -> str:
        """Physical identity serving ``resource`` for this occurrence."""
        if resource not in RESOURCE_FIELDS:
            raise ModelingError(f"physical_work_node_resource_unknown:{resource}")
        for entry in self.identities:
            if entry.resource == resource:
                return entry.identity
        return resource

    @property
    def ideal_ms(self) -> float:
        service = max(self.cube_ms, self.vector_ms, self.hbm_ms, self.link_ms)
        return float(self.occurrences) * max(
            self.launch_ms, self.fixed_ms + service)

    def target_ms(self, targets: RooflineTargets) -> float:
        if not isinstance(targets, RooflineTargets):
            raise ModelingError("physical_work_node_targets_required")
        service = max(
            self.cube_ms / targets.cube,
            self.vector_ms / targets.vector,
            self.hbm_ms / targets.hbm,
            self.link_ms / targets.link,
        )
        raw = max(self.launch_ms, self.fixed_ms + service)
        per_occurrence = max(
            max(self.launch_ms, self.fixed_ms + max(
                self.cube_ms, self.vector_ms, self.hbm_ms, self.link_ms)),
            raw)
        return float(self.occurrences) * per_occurrence


@dataclass(frozen=True, slots=True)
class _WorkEdge:
    before: str
    after: str


@dataclass(frozen=True, slots=True)
class _PhysicalWorkGraphFields:
    nodes: tuple[PhysicalWorkNode, ...] = ()
    dependencies: tuple[_WorkEdge, ...] = ()


class PhysicalWorkGraph(_PhysicalWorkGraphFields):
    __slots__ = ()

    def __init__(
        self, nodes: tuple[PhysicalWorkNode, ...] = (), edges: tuple[tuple[str, str], ...] = (),
    ) -> None:
        super().__init__(nodes, tuple(_WorkEdge(*edge) for edge in edges))
        self._validate()

    @property
    def edges(self) -> tuple[tuple[str, str], ...]:
        return tuple((edge.before, edge.after) for edge in self.dependencies)

    def _validate(self) -> None:
        ids = [node.node_id for node in self.nodes]
        if len(ids) != len(set(ids)):
            raise ModelingError("physical_work_graph_duplicate_node")
        known = set(ids)
        for node in self.nodes:
            for before in node.predecessors:
                if before not in known:
                    raise ModelingError(
                        "physical_work_graph_edge_unknown_node")
        for edge in self.dependencies:
            if edge.before not in known or edge.after not in known:
                raise ModelingError("physical_work_graph_edge_unknown_node")

    def predecessors(self) -> dict[str, tuple[str, ...]]:
        result = {node.node_id: tuple(dict.fromkeys(node.predecessors, False))
                  for node in self.nodes}
        for edge in self.dependencies:
            result[edge.after] = tuple(dict.fromkeys((*result[edge.after], edge.before), False))
        return result


@dataclass(frozen=True)
class RooflineResult:
    physical_ideal_ms: float
    target_duration_ms: float
    critical_path_ideal_ms: float
    critical_path_target_ms: float
    resource_totals: Mapping[str, float]
    resource_cut_bounds: Mapping[str, float]
    node_ideal_ms: Mapping[str, float]
    node_target_ms: Mapping[str, float]
    critical_path_nodes: tuple[str, ...]
    target_step_basis: str = "dag_critical_path_and_resource_conservation"

    @property
    def target_step_duration_ms(self) -> float:
        return self.target_duration_ms


def _topological_order(nodes: Mapping[str, PhysicalWorkNode],
                       predecessors: Mapping[str, tuple[str, ...]]) -> tuple[str, ...]:
    successors: dict[str, list[str]] = {node_id: [] for node_id in nodes}
    indegree = {}
    for node_id in nodes:
        indegree[node_id] = len(predecessors.get(node_id, ()))
        for predecessor in predecessors.get(node_id, ()):
            if predecessor not in nodes:
                raise ModelingError("physical_work_graph_edge_unknown_node")
            successors[predecessor].append(node_id)
    ready = deque(node_id for node_id in nodes if indegree[node_id] == 0)
    order: list[str] = []
    while ready:
        node_id = ready.popleft()
        order.append(node_id)
        for successor in successors[node_id]:
            indegree[successor] -= 1
            if indegree[successor] == 0:
                ready.append(successor)
    if len(order) != len(nodes):
        raise ModelingError("physical_work_graph_cycle")
    return tuple(order)


def physical_graph_order(graph: PhysicalWorkGraph) -> tuple[str, ...]:
    """Topological order of a physical work graph; a cycle is an error."""
    if not isinstance(graph, PhysicalWorkGraph):
        raise ModelingError("physical_graph_order_requires_physical_graph")
    nodes = {node.node_id: node for node in graph.nodes}
    return _topological_order(nodes, graph.predecessors())


def _longest_path(nodes: Mapping[str, PhysicalWorkNode],
                  predecessors: Mapping[str, tuple[str, ...]],
                  weights: Mapping[str, float]) -> tuple[float, tuple[str, ...]]:
    order = _topological_order(nodes, predecessors)
    best: dict[str, float] = {}
    path: dict[str, tuple[str, ...]] = {}
    for node_id in order:
        finish = 0.0
        chosen: tuple[str, ...] = tuple()
        for predecessor in predecessors.get(node_id, ()):
            if best[predecessor] > finish:
                finish, chosen = best[predecessor], path[predecessor]
        best[node_id] = weights[node_id] + finish
        path[node_id] = (*chosen, node_id)
    maximum = 0.0
    critical: tuple[str, ...] = tuple()
    for node_id in order:
        if best[node_id] > maximum:
            maximum, critical = best[node_id], path[node_id]
    return maximum, critical


def _resource_totals(
        nodes: Iterable[PhysicalWorkNode]) -> tuple[dict[str, str], dict[str, float]]:
    """Per-physical-resource service totals, keyed by physical identity."""
    nodes = tuple(nodes)
    explicit = any(node.identities or node.services for node in nodes)
    logical_by_key: dict[str, str] = {}
    values_by_key: dict[str, list[float]] = {}
    for node in nodes:
        for resource in RESOURCES:
            if resource == "link" and node.services:
                for entry in node.services:
                    key, raw_service = entry.identity, entry.milliseconds
                    service = float(node.occurrences) * float(raw_service)
                    if service <= 0.0:
                        continue
                    previous = logical_by_key.get(key)
                    if previous is not None and previous != "link":
                        raise ModelingError(
                            f"physical_resource_identity_conflict:{key}")
                    logical_by_key[key] = "link"
                    values_by_key.setdefault(key, []).append(service)
                continue
            service = node.service_ms(resource)
            if service <= 0.0:
                continue
            key = node.physical_resource_id(resource)
            previous = logical_by_key.get(key)
            if previous is not None and previous != resource:
                raise ModelingError(
                    f"physical_resource_identity_conflict:{key}")
            logical_by_key[key] = resource
            values_by_key.setdefault(key, []).append(service)
    if not explicit:
        for resource in RESOURCES:
            logical_by_key.setdefault(resource, resource)
            values_by_key.setdefault(resource, [])
    totals = {key: math.fsum(values)
              for key, values in values_by_key.items()}
    return logical_by_key, totals


def critical_path_roofline(graph: PhysicalWorkGraph,
                           targets: RooflineTargets) -> RooflineResult:
    """Compute dependency and per-physical-resource roofline bounds.

    The graph must already contain the realized occurrence nodes and their
    data/stream/state/collective-rendezvous predecessors.  This function does
    not create missing edges, and its bound is only as sound as the supplied
    graph and pipe rates; the construction is the caller's responsibility.
    """
    if not isinstance(graph, PhysicalWorkGraph):
        raise ModelingError("critical_path_roofline_requires_physical_graph")
    if not isinstance(targets, RooflineTargets):
        raise ModelingError("critical_path_roofline_requires_targets")
    nodes = {node.node_id: node for node in graph.nodes}
    predecessors = graph.predecessors()
    ideal_weights = {node_id: node.ideal_ms for node_id, node in nodes.items()}
    target_weights = {node_id: node.target_ms(targets)
                      for node_id, node in nodes.items()}
    cp_ideal, critical = _longest_path(nodes, predecessors, ideal_weights)
    cp_target, target_critical = _longest_path(nodes, predecessors, target_weights)
    logical_by_key, resource_totals = _resource_totals(graph.nodes)
    resource_cut_bounds = {
        key: (total / targets.for_resource(logical_by_key[key])
              if total > 0.0 else 0.0)
        for key, total in resource_totals.items()
    }
    physical_ideal = max(cp_ideal, max(resource_totals.values(), default=0.0))
    target_bound = max(cp_target, max(resource_cut_bounds.values(),
                                      default=0.0))
    target_bound = max(physical_ideal, target_bound)
    return RooflineResult(
        physical_ideal_ms=physical_ideal,
        target_duration_ms=target_bound,
        critical_path_ideal_ms=cp_ideal,
        critical_path_target_ms=cp_target,
        resource_totals=resource_totals,
        resource_cut_bounds=resource_cut_bounds,
        node_ideal_ms=ideal_weights,
        node_target_ms=target_weights,
        critical_path_nodes=(critical if cp_ideal >= cp_target else target_critical),
    )


def _row_value(row: Mapping[str, JsonTree], keys: Iterable[str], default: JsonTree = None) -> JsonTree:
    for key in keys:
        if key in row and row[key] is not None:
            return row[key]
    return default


def _numeric_input(value: JsonTree) -> int | float | str:
    if isinstance(value, (int, float, str)):
        return value
    raise TypeError("numeric service value required")


def _nonnegative_float(value: JsonTree, label: str) -> float:
    try:
        number = float(_numeric_input(value))
    except (TypeError, ValueError):
        raise ModelingError(
            f"graph_from_occurrences_service_invalid:{label}") from None
    if not math.isfinite(number) or number < 0.0:
        raise ModelingError(f"graph_from_occurrences_service_invalid:{label}")
    return number


def _row_ids(value: JsonTree) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    if not isinstance(value, Iterable):
        raise ModelingError("graph_from_occurrences_ids_invalid")
    return tuple(str(item) for item in value)


def _row_pairs(raw: JsonTree, label: str) -> Iterable[tuple[JsonTree, JsonTree]]:
    match raw:
        case Mapping():
            yield from raw.items()
            return
        case str():
            raise ModelingError(f"graph_from_occurrences_pairs_invalid:{label}")
        case Sequence():
            pass
        case _:
            raise ModelingError(f"graph_from_occurrences_pairs_invalid:{label}")
    for pair in raw:
        match pair:
            case [key, value]:
                yield key, value
            case _:
                raise ModelingError(f"graph_from_occurrences_pairs_invalid:{label}")


def _row_resource_ids(
    row: Mapping[str, JsonTree],
    supplied: Mapping[str, JsonTree] | None = None,
) -> tuple[tuple[str, str], ...]:
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    for source in (row, supplied):
        if source is None:
            continue
        raw = source.get("resource_ids")
        if raw:
            mapping_ids = isinstance(raw, Mapping)
            for name, identity in _row_pairs(raw, "resource_ids"):
                key = str(name)
                if key not in seen or (source is row and not mapping_ids):
                    pairs.append((key, str(identity)))
                    seen.add(key)
        for resource in RESOURCES:
            if resource in seen:
                continue
            for suffix in RESOURCE_ID_SUFFIXES:
                identity = source.get(f"{resource}{suffix}")
                if identity:
                    pairs.append((resource, str(identity)))
                    seen.add(resource)
                    break
    if row.get("replica") is not None or row.get("stage") is not None:
        replica = int(_numeric_input(row.get("replica") or 0))
        stage = int(_numeric_input(row.get("stage") or 0))
        for resource in RESOURCES:
            if resource not in seen:
                pairs.append(
                    (resource, f"{_SITE_RESOURCE_PREFIX[resource]}@r{replica}:s{stage}")
                )
    return tuple(pairs)


def _row_link_services(
    row: Mapping[str, JsonTree],
    supplied: Mapping[str, JsonTree] | None,
    node_id: str,
) -> tuple[tuple[str, float], ...]:
    raw = row.get("link_services")
    if raw is None and supplied is not None:
        raw = supplied.get("link_services")
    if not raw:
        return ()
    return tuple(
        (str(key), _nonnegative_float(val, f"{node_id}:link:{key}"))
        for key, val in _row_pairs(raw, f"{node_id}:link_services")
    )


def _occurrence_node_id(row: Mapping[str, JsonTree], index: int,
                        used: set[str]) -> str:
    explicit = _row_value(row, OCCURRENCE_ID_KEYS, None)
    if explicit is None:
        base = str(_row_value(row, ROW_ID_KEYS, f"occurrence{index}"))
        candidate = f"{base}#{index}"
        while candidate in used:
            candidate = f"{candidate}#"
        used.add(candidate)
        return candidate
    base = str(explicit)
    candidate = base
    suffix = 1 + 1
    while candidate in used:
        candidate = f"{base}#{suffix}"
        suffix += 1
    used.add(candidate)
    return candidate


def graph_from_occurrences(
    rows: Iterable[Mapping[str, JsonTree]],
    edges: Iterable[tuple[str, str]] = (),
    *,
    service_by_id: Mapping[str, Mapping[str, JsonTree]] | None = None,
) -> PhysicalWorkGraph:
    """Build a physical work DAG from ACTUAL execution occurrence rows.

    Each row is one execution occurrence.  Service work is read from
    ``cube_ms``/``t_cube_ideal_ms`` (likewise vector, hbm, link),
    ``fixed_ms``/``fixed_launch_ms`` and ``launch_ms``; ``occurrences`` is an
    explicit serial multiplicity and is never used to merge rows.  Duplicate
    explicit identities receive an occurrence suffix instead of disappearing.

    Dependency identity is read from ``predecessors``/``predecessor_ids``/
    ``deps``.  When the rows do not carry it, the caller MUST pass ``edges``;
    this function never invents data, stream, state or rendezvous edges.  Rows
    that carry both are unioned.  A row predecessor that does not identify
    another row is an external boundary input and is cut, not fabricated.
    Rows without an occurrence identity receive an index-qualified identity
    (``<physical_id>#<row index>``); pass explicit occurrence ids when an edge
    must name one occurrence.  ``service_by_id`` optionally supplies the
    service fields for an occurrence identity, which lets a caller join a
    realized timeline to its priced occurrence rows without collapsing either.
    ``service_by_id`` keys are occurrence identities; supply unique explicit
    ids when more than one occurrence shares a physical identity.
    """
    materialized = tuple(rows)
    if not materialized:
        return PhysicalWorkGraph((), tuple(edges or ()))
    edge_list = tuple((str(before), str(after)) for before, after in (edges or ()))
    has_dependency_field = tuple(
        _row_value(row, PREDECESSOR_KEYS, None) is not None
        for row in materialized)
    if len(materialized) > 1 and not edge_list and not all(has_dependency_field):
        raise ModelingError("graph_from_occurrences_requires_explicit_edges")
    prepared = []
    used: set[str] = set()
    for index, row in enumerate(materialized):
        node_id = _occurrence_node_id(row, index, used)
        prepared.append((node_id, row, _row_ids(
            _row_value(row, PREDECESSOR_KEYS, None))))
    known = {node_id for node_id, _row, _predecessors in prepared}
    nodes = []
    for node_id, row, raw_predecessors in prepared:
        service = {
            resource: _row_value(row, SERVICE_ROW_KEYS[resource], 0.0)
            for resource in RESOURCES
        }
        supplied = (
            service_by_id[node_id]
            if service_by_id is not None and node_id in service_by_id
            else None
        )
        if supplied is not None:
            for resource in RESOURCES:
                value = _row_value(supplied, SERVICE_ROW_KEYS[resource], None)
                if value is not None:
                    service[resource] = value
        count = _row_value(row, OCCURRENCE_KEYS, 1)
        if (isinstance(count, bool) or not isinstance(count, int)
                or count < 1):
            raise ModelingError(
                f"graph_from_occurrences_occurrences_invalid:{node_id}")
        nodes.append(PhysicalWorkNode(
            node_id=node_id,
            cube_ms=_nonnegative_float(service["cube"], f"{node_id}:cube"),
            vector_ms=_nonnegative_float(service["vector"], f"{node_id}:vector"),
            hbm_ms=_nonnegative_float(service["hbm"], f"{node_id}:hbm"),
            link_ms=_nonnegative_float(service["link"], f"{node_id}:link"),
            fixed_ms=_nonnegative_float(
                _row_value(row, FIXED_KEYS, 0.0), f"{node_id}:fixed"),
            launch_ms=_nonnegative_float(
                _row_value(row, LAUNCH_KEYS, 0.0), f"{node_id}:launch"),
            predecessors=tuple(
                predecessor for predecessor in raw_predecessors
                if predecessor in known),
            occurrences=count,
            resource_ids=_row_resource_ids(row, supplied),
            link_services=_row_link_services(row, supplied, node_id),
        ))
    return PhysicalWorkGraph(tuple(nodes), edge_list)



EXPOSURE_RECONCILE_FRACTION = 1e-3
EXPOSURE_RECONCILE_FLOOR_MS = 1e-6


@dataclass(frozen=True)
class ExposedHbm:
    memory_ms: float
    cube_covered_ms: float
    vector_covered_ms: float
    exposed_ms: float
    basis: str

    def to_dict(self) -> dict[str, float | str]:
        return {
            "memory_ms": self.memory_ms,
            "cube_covered_ms": self.cube_covered_ms,
            "vector_covered_ms": self.vector_covered_ms,
            "exposed_ms": self.exposed_ms,
            "basis": self.basis,
        }


def estimate_exposed_hbm(memory_ms: float, cube_ms: float, vector_ms: float, *,
                         cube_cover_fraction: float,
                         vector_cover_fraction: float) -> float:
    """Return ``max(0, mem - eta_C*cube - eta_V*vector)`` without clipping inputs."""
    values = (memory_ms, cube_ms, vector_ms)
    if any(not math.isfinite(value) or value < 0.0 for value in values):
        raise ModelingError("exposed_hbm_requires_nonnegative_finite_service")
    for name, value in (("cube_cover_fraction", cube_cover_fraction),
                        ("vector_cover_fraction", vector_cover_fraction)):
        if not math.isfinite(value) or value < 0.0 or value > 1.0:
            raise ModelingError(f"exposed_hbm_cover_fraction_invalid:{name}")
    covered = (float(cube_cover_fraction) * float(cube_ms)
               + float(vector_cover_fraction) * float(vector_ms))
    return max(0.0, float(memory_ms) - covered)


def join_clocks(terminal_clocks: Sequence[ExposedClocks]) -> ExposedClocks:
    """Componentwise maximum of terminal clocks; empty terminals are all zero."""
    clocks = tuple(terminal_clocks)
    if not clocks:
        return ExposedClocks(0.0, 0.0, 0.0, 0.0)
    for clock in clocks:
        if not isinstance(clock, ExposedClocks):
            raise ModelingError("resource_attribution_clock_required")
    return ExposedClocks(
        max(clock.all_ms for clock in clocks),
        max(clock.without_communication_ms for clock in clocks),
        max(clock.compute_ms for clock in clocks),
        max(clock.cube_ms for clock in clocks),
    )


def advance_clocks(predecessor_clocks: Sequence[ExposedClocks],
                   local: ExposedClocks) -> ExposedClocks:
    """Join predecessor clocks, then add this stage's service clocks.

    The addition is serial service-time composition; it never rescales, divides
    or redistributes a memory phase into a compute phase.
    """
    if not isinstance(local, ExposedClocks):
        raise ModelingError("resource_attribution_local_clock_required")
    joined = join_clocks(predecessor_clocks)
    return ExposedClocks(
        joined.all_ms + local.all_ms,
        joined.without_communication_ms + local.without_communication_ms,
        joined.compute_ms + local.compute_ms,
        joined.cube_ms + local.cube_ms,
    )


def node_local_clocks(node: PhysicalWorkNode) -> ExposedClocks:
    """Service clocks of one physical work node, including explicit control."""
    if not isinstance(node, PhysicalWorkNode):
        raise ModelingError("physical_local_clocks_require_physical_node")
    service = roofline_clocks(
        cube_ms=node.service_ms("cube"),
        vector_ms=node.service_ms("vector"),
        memory_ms=node.service_ms("hbm"),
        communication_ms=node.service_ms("link"),
    )
    control = max(0.0, node.ideal_ms - service.all_ms)
    return ExposedClocks(
        service.all_ms + control,
        service.without_communication_ms + control,
        service.compute_ms + control,
        service.cube_ms,
    )


def _clock_order(nodes: Iterable[str],
                 predecessors: Mapping[str, Sequence[str]]) -> tuple[str, ...]:
    keys = tuple(nodes)
    successors: dict[str, list[str]] = {node_id: [] for node_id in keys}
    indegree = {}
    for node_id in keys:
        indegree[node_id] = len(predecessors.get(node_id, ()))
        for predecessor in predecessors.get(node_id, ()):
            successors[predecessor].append(node_id)
    ready = [node_id for node_id in keys if indegree[node_id] == 0]
    order: list[str] = []
    cursor = 0
    while cursor < len(ready):
        node_id = ready[cursor]
        cursor += 1
        order.append(node_id)
        for successor in successors[node_id]:
            indegree[successor] -= 1
            if indegree[successor] == 0:
                ready.append(successor)
    if len(order) != len(keys):
        raise ModelingError("realized_clock_dag_cycle")
    return tuple(order)


def realized_clock_dag(
    local_by_node: Mapping[str, ExposedClocks],
    predecessors: Mapping[str, Sequence[str]] | None = None,
    *,
    allow_external_predecessors: bool = False,
) -> tuple[dict[str, ExposedClocks], ExposedClocks]:
    """Propagate local service clocks over one realized physical-stage DAG.

    ``predecessors`` must contain the actual data, stream, state and
    collective-rendezvous ordering.  Unknown predecessors are an error unless
    ``allow_external_predecessors`` is set, which is the explicit cut boundary
    case.  Returns ``(clocks_by_node, terminal_clocks)`` where the terminal is
    the componentwise join over DAG sinks.
    """
    for node_id, local in local_by_node.items():
        if not isinstance(local, ExposedClocks):
            raise ModelingError(
                f"realized_clock_dag_local_clock_required:{node_id}")
    normalized: dict[str, tuple[str, ...]] = {}
    for node_id in local_by_node:
        selected = []
        for predecessor in (predecessors or {}).get(node_id, ()):
            predecessor = str(predecessor)
            if predecessor not in local_by_node:
                if allow_external_predecessors:
                    continue
                raise ModelingError(
                    f"realized_clock_dag_unknown_predecessor:{predecessor}")
            if predecessor not in selected:
                selected.append(predecessor)
        normalized[node_id] = tuple(selected)
    order = _clock_order(local_by_node, normalized)
    clocks: dict[str, ExposedClocks] = {}
    successors = {node_id: 0 for node_id in local_by_node}
    for node_id in order:
        clocks[node_id] = advance_clocks(
            [clocks[predecessor] for predecessor in normalized[node_id]],
            local_by_node[node_id])
        for predecessor in normalized[node_id]:
            successors[predecessor] += 1
    terminals = [clocks[node_id] for node_id in order
                 if successors[node_id] == 0]
    return clocks, join_clocks(terminals)


_Counterfactual = dict[str, float | str | bool]


def fixed_plan_exposure(plan: PhysicalWorkGraph) -> _Counterfactual:
    """Same-plan zero-HBM counterfactual under the graph's dependency order."""
    if not isinstance(plan, PhysicalWorkGraph):
        raise ModelingError("fixed_plan_exposure_requires_physical_graph")
    nodes = {node.node_id: node for node in plan.nodes}
    predecessors = plan.predecessors()
    order = physical_graph_order(plan)
    baseline: dict[str, float] = {}
    zero_hbm: dict[str, float] = {}
    for node_id in order:
        node = nodes[node_id]
        baseline[node_id] = node.ideal_ms + max(
            (baseline[predecessor]
             for predecessor in predecessors.get(node_id, ())),
            default=0.0)
        zero_own = float(node.occurrences) * max(
            node.launch_ms,
            node.fixed_ms + max(node.cube_ms, node.vector_ms, node.link_ms))
        zero_hbm[node_id] = zero_own + max(
            (zero_hbm[predecessor]
             for predecessor in predecessors.get(node_id, ())),
            default=0.0)
    baseline_span = max(baseline.values(), default=0.0)
    zero_span = max(zero_hbm.values(), default=0.0)
    delta = exposed_hbm_delta_ms(baseline_span, zero_span)
    return {
        "baseline_ms": baseline_span,
        "zero_hbm_service_ms": zero_span,
        "delta_h_ms": (delta if delta is not None else 0.0),
        "available": delta is not None,
        "basis": "same_plan_same_dependencies_zero_hbm_service",
    }


def _boundary_reconciles(first: float, second: float) -> bool:
    tolerance = max(EXPOSURE_RECONCILE_FLOOR_MS,
                    EXPOSURE_RECONCILE_FRACTION * max(abs(first), abs(second)))
    return abs(first - second) <= tolerance


def exposed_hbm_delta_ms(
    baseline_ms: float | str | None, zero_hbm_ms: float | str | None,
) -> float | None:
    """Return ``T_baseline - T_same_plan_zero_hbm`` or ``None`` if unavailable."""
    numbers = []
    for value in (baseline_ms, zero_hbm_ms):
        if value is None or isinstance(value, bool):
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(number) or number < 0.0:
            return None
        numbers.append(number)
    baseline, zero = numbers
    tolerance = max(EXPOSURE_RECONCILE_FLOOR_MS,
                    EXPOSURE_RECONCILE_FRACTION * max(baseline, zero))
    if zero > baseline + tolerance:
        return None
    return max(0.0, baseline - zero)


class _StageDagAttribution(TypedDict):
    available: bool
    boundary: str
    evidence: str
    clocks_by_node: dict[str, ExposedClocks]
    terminal_clocks: ExposedClocks
    modeled_span_ms: float
    reported_span_ms: float
    memory_service_ms: float
    exposed_hbm_estimate_ms: float | None
    fixed_plan_counterfactual: _Counterfactual
    buckets: dict[str, dict[str, JsonTree]] | None
    basis: str
    unavailable_reason: NotRequired[str]
    exposed_hbm_unavailable_reason: NotRequired[str]


def attribute_stage_dag(
    plan: PhysicalWorkGraph,
    *,
    boundary: str = "stage_dag",
    duration_ms: float | None = None,
) -> _StageDagAttribution:
    """Attribute service and exposed time over one realized stage DAG.

    ``duration_ms`` is the executed boundary.  When supplied it must reconcile
    with the plan's own critical path; otherwise the attribution is unavailable
    rather than rescaled.  With ``duration_ms=None`` the plan's own modeled span
    is used and the evidence basis says so explicitly.
    """
    if not isinstance(plan, PhysicalWorkGraph):
        raise ModelingError("attribute_stage_dag_requires_physical_graph")
    local = {node.node_id: node_local_clocks(node) for node in plan.nodes}
    clocks, terminal = realized_clock_dag(local, plan.predecessors())
    modeled_span = terminal.all_ms
    counterfactual = fixed_plan_exposure(plan)
    if duration_ms is None:
        span, available, evidence = modeled_span, True, "modeled"
    else:
        try:
            span = float(duration_ms)
        except (TypeError, ValueError):
            raise ModelingError(
                "attribute_stage_dag_duration_invalid") from None
        if not math.isfinite(span) or span < 0.0:
            raise ModelingError("attribute_stage_dag_duration_invalid")
        available = _boundary_reconciles(modeled_span, span)
        evidence = "executed"
        if not available:
            counterfactual.update(
                available=False,
                unavailable_reason="unreconciled_execution_boundary")
    memory_service = math.fsum(node.service_ms("hbm") for node in plan.nodes)
    result: _StageDagAttribution = {
        "available": bool(available),
        "boundary": str(boundary),
        "evidence": evidence,
        "clocks_by_node": clocks,
        "terminal_clocks": terminal,
        "modeled_span_ms": modeled_span,
        "reported_span_ms": span,
        "memory_service_ms": memory_service,
        "exposed_hbm_estimate_ms": None,
        "fixed_plan_counterfactual": counterfactual,
        "buckets": None,
        "basis": "four_clock_realized_stage_dag_service_propagation",
    }
    if not available:
        result["unavailable_reason"] = "unreconciled_stage_dag_boundary"
        return result
    gap_limit = max(span * CLOCK_GAP_LIMIT_FRACTION, CLOCK_GAP_ABS_FLOOR_MS)
    if abs(span - terminal.all_ms) > gap_limit:
        result["available"] = False
        result["unavailable_reason"] = "unreconciled_service_clock_boundary"
        result["basis"] = "unavailable_service_clock_boundary"
        return result
    control_ms = math.fsum(
        max(0.0,
            node.ideal_ms - max(node.service_ms(resource)
                                for resource in RESOURCES))
        for node in plan.nodes)
    breakdown = finish_breakdown(
        terminal, duration_ms=span, boundary=str(boundary),
        control_ms=control_ms)
    values = breakdown["exposed_breakdown_ms"]
    service = {
        resource: math.fsum(node.service_ms(resource) for node in plan.nodes)
        for resource in RESOURCES
    }
    result["buckets"] = {
        "cube": {"service_ms": service["cube"], "exposed_ms": values["cube"]},
        "vector": {"service_ms": service["vector"],
                   "exposed_ms": values["vector"]},
        "hbm": {"memory_service_ms": service["hbm"],
                "exposed_ms": values["memory"]},
        "link": {"service_ms": service["link"],
                 "exposed_ms": values["communication"]},
        "control": {
            "launch_or_idle_ms": max(0.0, span - modeled_span),
            "fixed_or_launch_service_ms": control_ms,
        },
    }
    delta = exposed_hbm_delta_ms(
        span if evidence == "executed" else counterfactual["baseline_ms"],
        counterfactual["zero_hbm_service_ms"])
    if evidence == "executed" and delta is not None:
        counterfactual.update(
            baseline_ms=span,
            delta_h_ms=delta,
            available=True,
            basis="executed_baseline_same_plan_zero_hbm_service")
    result["exposed_hbm_estimate_ms"] = delta
    if evidence == "executed" and delta is None:
        result["exposed_hbm_unavailable_reason"] = (
            "zero_hbm_counterfactual_not_available")
    return result


def attribute_resource_exposure(report: Mapping[str, JsonTree],
                                plan: PhysicalWorkGraph) -> Mapping[str, JsonTree]:
    """Attach four physical buckets and the fixed-plan HBM counterfactual."""
    if not isinstance(plan, PhysicalWorkGraph):
        raise ModelingError("resource_attribution_requires_physical_graph")
    span_raw = report["graph_duration_ms"] if "graph_duration_ms" in report else report.get("duration_ms")
    try:
        span = float(_numeric_input(span_raw or 0.0))
    except (TypeError, ValueError):
        raise ModelingError(
            "resource_attribution_duration_invalid") from None
    if not math.isfinite(span) or span < 0.0:
        raise ModelingError("resource_attribution_duration_invalid")
    if span <= 0.0:
        return {
            "available": False,
            "buckets": None,
            "memory_service_ms": math.fsum(
                node.service_ms("hbm") for node in plan.nodes),
            "exposed_hbm_estimate_ms": None,
            "fixed_plan_counterfactual": {
                **fixed_plan_exposure(plan),
                "available": False,
                "unavailable_reason": "execution_boundary_missing",
            },
            "basis": "unavailable_execution_boundary_missing",
        }
    attribution = attribute_stage_dag(
        plan, boundary="device_step", duration_ms=span)
    counterfactual = attribution["fixed_plan_counterfactual"]
    if not attribution["available"]:
        return {
            "available": False,
            "buckets": None,
            "memory_service_ms": attribution["memory_service_ms"],
            "exposed_hbm_estimate_ms": None,
            "fixed_plan_counterfactual": counterfactual,
            "basis": "unavailable_unreconciled_execution_boundary",
        }
    physical_bytes = report.get("hbm_bytes", 0.0)
    logical = float(_numeric_input(report.get("logical_hbm_bytes", physical_bytes) or 0.0))
    physical = float(_numeric_input(physical_bytes or 0.0))
    l2_hit = float(_numeric_input(report.get("l2_hit_bytes") or 0.0))
    buckets = attribution["buckets"]
    if buckets is None:
        raise ModelingError("resource_attribution_missing_buckets")
    buckets["hbm"] = {
        "logical_bytes": logical,
        "physical_hbm_bytes": physical,
        "l2_hit_bytes": l2_hit,
        "memory_service_ms": attribution["memory_service_ms"],
        "exposed_hbm_estimate_ms": attribution["exposed_hbm_estimate_ms"],
        "exposure_basis": "fixed_plan_zero_hbm_counterfactual",
        "exposed_ms": buckets["hbm"]["exposed_ms"],
    }
    return {
        "available": True,
        "buckets": buckets,
        "memory_service_ms": attribution["memory_service_ms"],
        "exposed_hbm_estimate_ms": attribution["exposed_hbm_estimate_ms"],
        "fixed_plan_counterfactual": counterfactual,
        "basis": ("four_clock_realized_stage_dag_and_"
                  "fixed_plan_zero_hbm_counterfactual"),
    }
