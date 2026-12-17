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
from dataclasses import dataclass, field, replace
from typing import NotRequired, TypedDict

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, Slot
from mindie_agent.sim.prediction.network.exposed_breakdown import (
    CLOCK_GAP_ABS_FLOOR_MS,
    CLOCK_GAP_LIMIT_FRACTION,
    ExposedClocks,
    finish_breakdown,
    roofline_clocks,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import JsonTree, project_json, wire_mapping

RESOURCES: tuple[str, ...] = ("cube", "vector", "hbm", "link")
RESOURCE_FIELDS: Mapping[str, str] = {
    "cube": "cube_ms",
    "vector": "vector_ms",
    "hbm": "hbm_ms",
    "link": "link_ms",
}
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


@dataclass(frozen=True, slots=True)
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


@dataclass(frozen=True, slots=True)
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
    """The report ABI accepts either an ordered pair array or a keyed object."""
    if isinstance(raw, Sequence) and not isinstance(raw, str):
        for pair in raw:
            match pair:
                case [key, value]:
                    yield key, value
                case _:
                    raise ModelingError(f"graph_from_occurrences_pairs_invalid:{label}")
        return
    yield from wire_mapping(project_json(raw), f"graph_from_occurrences_pairs_invalid:{label}").items()


def _optional_text(value: JsonTree) -> Slot[str]:
    return EMPTY_SLOT if value is None or value is JsonNull.NULL else Slot.of(str(value))


def _site_index(value: JsonTree) -> Slot[int]:
    return EMPTY_SLOT if value is None or value is JsonNull.NULL else Slot.of(int(_numeric_input(value)))


def _service_time(declared: JsonTree, ideal: JsonTree, label: str) -> Slot[float]:
    value = ideal if declared is None else declared
    if value is None or value is JsonNull.NULL:
        return EMPTY_SLOT
    return Slot.of(_nonnegative_float(value, label))


@dataclass(frozen=True, slots=True)
class _OccurrenceService:
    cube_ms: Slot[float] = EMPTY_SLOT
    vector_ms: Slot[float] = EMPTY_SLOT
    hbm_ms: Slot[float] = EMPTY_SLOT
    link_ms: Slot[float] = EMPTY_SLOT
    identities: tuple[_ResourceIdentity, ...] = ()
    links: Slot[tuple[_LinkService, ...]] = EMPTY_SLOT


def _decode_service(
    node_id: str, /, *, cube_ms: JsonTree = None, vector_ms: JsonTree = None,
    hbm_ms: JsonTree = None, link_ms: JsonTree = None, t_cube_ideal_ms: JsonTree = None,
    t_vec_ideal_ms: JsonTree = None, t_hbm_ideal_ms: JsonTree = None, t_link_ideal_ms: JsonTree = None,
    resource_ids: JsonTree = None, link_services: JsonTree = None,
    cube_resource: JsonTree = None, cube_physical_id: JsonTree = None, cube_device: JsonTree = None,
    vector_resource: JsonTree = None, vector_physical_id: JsonTree = None, vector_device: JsonTree = None,
    hbm_resource: JsonTree = None, hbm_physical_id: JsonTree = None, hbm_device: JsonTree = None,
    link_resource: JsonTree = None, link_physical_id: JsonTree = None, link_device: JsonTree = None,
    **_extra: JsonTree,
) -> _OccurrenceService:
    identities = [
        _ResourceIdentity(str(key), str(value)) for key, value in _row_pairs(resource_ids, "resource_ids")
    ] if resource_ids is not None and resource_ids is not JsonNull.NULL else []
    explicit = {entry.resource for entry in identities}
    for name, resource, physical, device in (
        ("cube", cube_resource, cube_physical_id, cube_device),
        ("vector", vector_resource, vector_physical_id, vector_device),
        ("hbm", hbm_resource, hbm_physical_id, hbm_device),
        ("link", link_resource, link_physical_id, link_device),
    ):
        if name in explicit:
            continue
        identity = resource if resource is not None else physical if physical is not None else device
        if identity is not None and identity is not JsonNull.NULL:
            identities.append(_ResourceIdentity(name, str(identity)))
    links: Slot[tuple[_LinkService, ...]] = EMPTY_SLOT
    if link_services is not None and link_services is not JsonNull.NULL:
        links = Slot.of(tuple(
            _LinkService(str(key), _nonnegative_float(val, f"{node_id}:link:{key}"))
            for key, val in _row_pairs(link_services, f"{node_id}:link_services")
        ))
    return _OccurrenceService(
        _service_time(cube_ms, t_cube_ideal_ms, f"{node_id}:cube"),
        _service_time(vector_ms, t_vec_ideal_ms, f"{node_id}:vector"),
        _service_time(hbm_ms, t_hbm_ideal_ms, f"{node_id}:hbm"),
        _service_time(link_ms, t_link_ideal_ms, f"{node_id}:link"), tuple(identities), links,
    )


@dataclass(frozen=True, slots=True)
class _Occurrence:
    node_id: str
    predecessors: Slot[tuple[str, ...]]
    service: _OccurrenceService = _OccurrenceService()
    replica: Slot[int] = EMPTY_SLOT
    stage: Slot[int] = EMPTY_SLOT
    occurrences: int = 1
    fixed_ms: float = field(default_factory=float)
    launch_ms: float = field(default_factory=float)

    def node(self, known: set[str], supplied: _OccurrenceService) -> PhysicalWorkNode:
        own = self.service
        identities = list(own.identities)
        seen = {item.resource for item in identities}
        for item in supplied.identities:
            if item.resource not in seen:
                identities.append(item)
                seen.add(item.resource)
        if self.replica.present or self.stage.present:
            site = f"@r{self.replica.value_or(0)}:s{self.stage.value_or(0)}"
            identities.extend(
                _ResourceIdentity(name, prefix + site)
                for name, prefix in _SITE_RESOURCE_PREFIX.items() if name not in seen
            )
        return PhysicalWorkNode(
            node_id=self.node_id, predecessors=tuple(p for p in self.predecessors.value_or(()) if p in known),
            cube_ms=supplied.cube_ms.value_or(own.cube_ms.value_or(0.0)),
            vector_ms=supplied.vector_ms.value_or(own.vector_ms.value_or(0.0)),
            hbm_ms=supplied.hbm_ms.value_or(own.hbm_ms.value_or(0.0)),
            link_ms=supplied.link_ms.value_or(own.link_ms.value_or(0.0)),
            fixed_ms=self.fixed_ms, launch_ms=self.launch_ms, occurrences=self.occurrences,
            resource_ids=tuple((entry.resource, entry.identity) for entry in identities),
            link_services=tuple(
                (entry.identity, entry.milliseconds) for entry in own.links.value_or(supplied.links.value_or(()))
            ),
        )


def _occurrence_node_id(explicit: Slot[str], origin: Slot[str], index: int, used: set[str]) -> str:
    if not explicit.present:
        candidate = f"{origin.value_or(f'occurrence{index}')}#{index}"
        while candidate in used:
            candidate += "#"
    else:
        candidate = explicit.value
        suffix = 2
        while candidate in used:
            candidate = f"{explicit.value}#{suffix}"
            suffix += 1
    used.add(candidate)
    return candidate


def _decode_occurrence(
    index: int, used: set[str], /, *, occurrence_id: JsonTree = None, node_id: JsonTree = None,
    id: JsonTree = None, physical_id: JsonTree = None, op_id: JsonTree = None, layer: JsonTree = None,
    predecessors: JsonTree = None, predecessor_ids: JsonTree = None, deps: JsonTree = None,
    occurrences: JsonTree = None, occurrence_count: JsonTree = None, count: JsonTree = 1,
    fixed_ms: JsonTree = None, fixed_launch_ms: JsonTree = None, launch_ms: JsonTree = None,
    replica: JsonTree = None, stage: JsonTree = None, **service: JsonTree,
) -> _Occurrence:
    explicit = occurrence_id if occurrence_id is not None else node_id if node_id is not None else id
    origin = physical_id if physical_id is not None else op_id if op_id is not None else layer
    name = _occurrence_node_id(_optional_text(explicit), _optional_text(origin), index, used)
    multiplicity = occurrences if occurrences is not None else occurrence_count if occurrence_count is not None else count
    if not isinstance(multiplicity, int) or isinstance(multiplicity, bool) or multiplicity < 1:
        raise ModelingError(f"graph_from_occurrences_occurrences_invalid:{name}")
    parents = predecessors if predecessors is not None else predecessor_ids if predecessor_ids is not None else deps
    return _Occurrence(
        name, Slot.of(_row_ids(parents)) if parents is not None else EMPTY_SLOT,
        _decode_service(name, **service), _site_index(replica), _site_index(stage), multiplicity,
        _service_time(fixed_ms, fixed_launch_ms, f"{name}:fixed").value_or(0.0),
        _service_time(launch_ms, None, f"{name}:launch").value_or(0.0),
    )


def _occurrence_graph(
    rows: Sequence[_Occurrence], edges: tuple[tuple[str, str], ...] = (),
    services: Mapping[str, _OccurrenceService] | None = None,
) -> PhysicalWorkGraph:
    if len(rows) > 1 and not edges and any(not row.predecessors.present for row in rows):
        raise ModelingError("graph_from_occurrences_requires_explicit_edges")
    known = {row.node_id for row in rows}
    empty = _OccurrenceService()
    return PhysicalWorkGraph(tuple(
        row.node(known, services[row.node_id] if services is not None and row.node_id in services else empty)
        for row in rows
    ), edges)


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
    used: set[str] = set()
    records = tuple(_decode_occurrence(i, used, **row) for i, row in enumerate(rows))
    supplied = {
        row.node_id: _decode_service(row.node_id, **service_by_id[row.node_id])
        for row in records if service_by_id is not None and row.node_id in service_by_id
    }
    return _occurrence_graph(records, tuple((str(a), str(b)) for a, b in edges), supplied)


EXPOSURE_RECONCILE_FRACTION = 1e-3
EXPOSURE_RECONCILE_FLOOR_MS = 1e-6


@dataclass(frozen=True, slots=True)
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


@dataclass(frozen=True, slots=True)
class _Exposure:
    baseline_ms: float
    zero_hbm_service_ms: float
    delta_h_ms: float
    available: bool
    basis: str = "same_plan_same_dependencies_zero_hbm_service"
    unavailable_reason: str = ""

    def to_wire(self) -> _Counterfactual:
        fields: _Counterfactual = {
            "baseline_ms": self.baseline_ms, "zero_hbm_service_ms": self.zero_hbm_service_ms,
            "delta_h_ms": self.delta_h_ms, "available": self.available, "basis": self.basis,
        }
        if self.unavailable_reason:
            fields["unavailable_reason"] = self.unavailable_reason
        return fields


def fixed_plan_exposure(plan: PhysicalWorkGraph) -> _Counterfactual:
    return _fixed_exposure(plan).to_wire()


def _fixed_exposure(plan: PhysicalWorkGraph) -> _Exposure:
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
    return _Exposure(baseline_span, zero_span, delta if delta is not None else 0.0, delta is not None)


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


@dataclass(frozen=True, slots=True)
class _StageBuckets:
    cube_service: float
    vector_service: float
    hbm_service: float
    link_service: float
    cube_exposed: float
    vector_exposed: float
    hbm_exposed: float
    link_exposed: float
    idle_ms: float
    control_ms: float

    def to_wire(self) -> dict[str, dict[str, JsonTree]]:
        return {
            "cube": {"service_ms": self.cube_service, "exposed_ms": self.cube_exposed},
            "vector": {"service_ms": self.vector_service, "exposed_ms": self.vector_exposed},
            "hbm": {"memory_service_ms": self.hbm_service, "exposed_ms": self.hbm_exposed},
            "link": {"service_ms": self.link_service, "exposed_ms": self.link_exposed},
            "control": {"launch_or_idle_ms": self.idle_ms, "fixed_or_launch_service_ms": self.control_ms},
        }


@dataclass(frozen=True, slots=True)
class _StageExposure:
    boundary: str
    evidence: str
    clocks_by_node: dict[str, ExposedClocks]
    terminal_clocks: ExposedClocks
    reported_span_ms: float
    memory_service_ms: float
    counterfactual: _Exposure
    buckets: Slot[_StageBuckets] = EMPTY_SLOT
    hbm_ms: Slot[float] = EMPTY_SLOT
    basis: str = "four_clock_realized_stage_dag_service_propagation"
    unavailable_reason: str = ""
    hbm_unavailable_reason: str = ""

    def to_wire(self) -> _StageDagAttribution:
        result: _StageDagAttribution = {
            "available": self.buckets.present, "boundary": self.boundary, "evidence": self.evidence,
            "clocks_by_node": self.clocks_by_node, "terminal_clocks": self.terminal_clocks,
            "modeled_span_ms": self.terminal_clocks.all_ms, "reported_span_ms": self.reported_span_ms,
            "memory_service_ms": self.memory_service_ms,
            "exposed_hbm_estimate_ms": self.hbm_ms.value if self.hbm_ms.present else None,
            "fixed_plan_counterfactual": self.counterfactual.to_wire(),
            "buckets": self.buckets.value.to_wire() if self.buckets.present else None, "basis": self.basis,
        }
        if self.unavailable_reason:
            result["unavailable_reason"] = self.unavailable_reason
        if self.hbm_unavailable_reason:
            result["exposed_hbm_unavailable_reason"] = self.hbm_unavailable_reason
        return result


def attribute_stage_dag(
    plan: PhysicalWorkGraph, *, boundary: str = "stage_dag", duration_ms: float | None = None,
) -> _StageDagAttribution:
    """Project clocks and counterfactual exposure for a realized stage DAG."""
    return _stage_exposure(plan, boundary=boundary, duration_ms=duration_ms).to_wire()


def _stage_exposure(
    plan: PhysicalWorkGraph,
    *,
    boundary: str = "stage_dag",
    duration_ms: float | None = None,
) -> _StageExposure:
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
    counterfactual = _fixed_exposure(plan)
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
            counterfactual = replace(
                counterfactual, available=False, unavailable_reason="unreconciled_execution_boundary",
            )
    memory_service = math.fsum(node.service_ms("hbm") for node in plan.nodes)
    result = _StageExposure(str(boundary), evidence, clocks, terminal, span, memory_service, counterfactual)
    if not available:
        return replace(result, unavailable_reason="unreconciled_stage_dag_boundary")
    gap_limit = max(span * CLOCK_GAP_LIMIT_FRACTION, CLOCK_GAP_ABS_FLOOR_MS)
    if abs(span - terminal.all_ms) > gap_limit:
        return replace(
            result, unavailable_reason="unreconciled_service_clock_boundary", basis="unavailable_service_clock_boundary",
        )
    control_ms = math.fsum(
        max(0.0,
            node.ideal_ms - max(node.service_ms(resource)
                                for resource in RESOURCES))
        for node in plan.nodes)
    breakdown = finish_breakdown(
        terminal, duration_ms=span, boundary=str(boundary),
        control_ms=control_ms)
    values = breakdown["exposed_breakdown_ms"]
    buckets = _StageBuckets(
        math.fsum(node.service_ms("cube") for node in plan.nodes),
        math.fsum(node.service_ms("vector") for node in plan.nodes), memory_service,
        math.fsum(node.service_ms("link") for node in plan.nodes),
        values["cube"], values["vector"], values["memory"], values["communication"],
        max(0.0, span - modeled_span), control_ms,
    )
    delta = exposed_hbm_delta_ms(
        span if evidence == "executed" else counterfactual.baseline_ms,
        counterfactual.zero_hbm_service_ms,
    )
    if evidence == "executed" and delta is not None:
        counterfactual = replace(
            counterfactual, baseline_ms=span, delta_h_ms=delta, available=True,
            basis="executed_baseline_same_plan_zero_hbm_service",
        )
    return replace(
        result, buckets=Slot.of(buckets), counterfactual=counterfactual,
        hbm_ms=Slot.of(delta) if delta is not None else EMPTY_SLOT,
        hbm_unavailable_reason="zero_hbm_counterfactual_not_available" if evidence == "executed" and delta is None else "",
    )


@dataclass(frozen=True, slots=True)
class _ExposureInput:
    span_ms: float
    physical_bytes: float
    logical_bytes: float
    l2_hit_bytes: float

    @classmethod
    def from_wire(
        cls, /, *, graph_duration_ms: JsonTree = None, duration_ms: JsonTree = 0.0,
        hbm_bytes: JsonTree = 0.0, logical_hbm_bytes: JsonTree = None, l2_hit_bytes: JsonTree = 0.0,
        **_extra: JsonTree,
    ) -> _ExposureInput:
        raw = duration_ms if graph_duration_ms is None else graph_duration_ms
        try:
            span = float(_numeric_input(raw)) if raw is not None else 0.0
        except (TypeError, ValueError):
            raise ModelingError("resource_attribution_duration_invalid") from None
        if not math.isfinite(span) or span < 0:
            raise ModelingError("resource_attribution_duration_invalid")
        physical = float(_numeric_input(hbm_bytes)) if hbm_bytes is not None else 0.0
        logical = physical if logical_hbm_bytes is None else float(_numeric_input(logical_hbm_bytes))
        return cls(span, physical, logical, float(_numeric_input(l2_hit_bytes)) if l2_hit_bytes is not None else 0.0)


def attribute_resource_exposure(report: Mapping[str, JsonTree],
                                plan: PhysicalWorkGraph) -> Mapping[str, JsonTree]:
    """Attach four physical buckets and the fixed-plan HBM counterfactual."""
    if not isinstance(plan, PhysicalWorkGraph):
        raise ModelingError("resource_attribution_requires_physical_graph")
    inputs = _ExposureInput.from_wire(**report)
    span = inputs.span_ms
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
    attribution = _stage_exposure(
        plan, boundary="device_step", duration_ms=span)
    counterfactual = attribution.counterfactual.to_wire()
    if not attribution.buckets.present:
        return {
            "available": False,
            "buckets": None,
            "memory_service_ms": attribution.memory_service_ms,
            "exposed_hbm_estimate_ms": None,
            "fixed_plan_counterfactual": counterfactual,
            "basis": "unavailable_unreconciled_execution_boundary",
        }
    buckets = attribution.buckets.value.to_wire()
    delta = attribution.hbm_ms.value if attribution.hbm_ms.present else None
    buckets["hbm"].update(
        logical_bytes=inputs.logical_bytes, physical_hbm_bytes=inputs.physical_bytes,
        l2_hit_bytes=inputs.l2_hit_bytes, exposed_hbm_estimate_ms=delta,
        exposure_basis="fixed_plan_zero_hbm_counterfactual",
    )
    return {
        "available": True,
        "buckets": buckets,
        "memory_service_ms": attribution.memory_service_ms,
        "exposed_hbm_estimate_ms": delta,
        "fixed_plan_counterfactual": counterfactual,
        "basis": ("four_clock_realized_stage_dag_and_"
                  "fixed_plan_zero_hbm_counterfactual"),
    }
