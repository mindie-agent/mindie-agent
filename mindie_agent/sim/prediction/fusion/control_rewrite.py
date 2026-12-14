# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Contraction-boundary control preservation on SSA ``LogicalOpNode`` graphs.

[Role] Extract the control-boundary logic of a contraction natively on
  ``LogicalOpNode`` + ``ir/graph_rewriter.py``: collect external control
  predecessors of a region's members, classify the fused node's boundary, and
  rewrite surviving consumers' scheduling and control references.
[Invariants] An external producer that is a genuine data operand of any member
  stays a data operand even when another member declares it as a control; only
  pure-control predecessors become ``control_deps`` on the fused node. Every
  reference to a contracted member in deps or control edges is rewritten and
  deduplicated in first-occurrence order. A genuine dependency cycle raises
  ``fusion_boundary_order_invalid``. Only one SSA implementation exists.
[Timeouts & Locks] Finite tuple/mapping arithmetic; no I/O, clocks or locks.
[Side-Effect Policy] Pure functions over immutable nodes and port contracts.
"""
from __future__ import annotations

import heapq
from collections.abc import Mapping
from dataclasses import replace

from mindie_agent.sim.ir.domain_types import NodeId, PortName
from mindie_agent.sim.ir.graph_rewriter import build_def_use_index, rewire_port_contract
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import (
    ControlEdgeKind,
    ControlEdgeRecord,
    OpPortContract,
    PortBindingRecord,
)
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.values.uses import _node_input_ports

_CONTROL_FAMILIES = frozenset({"event", "barrier"})


def _declared_control_order_logical(node: LogicalOpNode) -> tuple[str, ...]:
    edges = node.ports.control_edges.value_or(())
    return tuple(dict.fromkeys((*(e.predecessor.value for e in edges), *node.control_deps), False))


def _is_control_node_logical(node_id: str, by_name: Mapping[str, LogicalOpNode]) -> bool:
    if str(node_id).startswith(("event:", "barrier:")):
        return True
    node = by_name.get(node_id)
    return (
        node is not None and node.semantic_kind in _CONTROL_FAMILIES
        and not (node.sharding.sequence_parallel.present and node.ports.materialization == Slot.of("view"))
    )


def _control_dependency_names_logical(
    node: LogicalOpNode, by_name: Mapping[str, LogicalOpNode],
) -> frozenset[str]:
    explicit = {dep for dep, _port in _node_input_ports(node)}
    names = set(_declared_control_order_logical(node))
    for dep in node.data_deps:
        dep_s = str(dep)
        if dep_s.startswith("control:") or (_is_control_node_logical(dep_s, by_name) and dep_s not in explicit):
            names.add(dep_s)
    return frozenset(names - explicit)


def _declared_order_logical(node: LogicalOpNode, by_name: Mapping[str, LogicalOpNode]) -> tuple[str, ...]:
    controls = _control_dependency_names_logical(node, by_name)
    return tuple(name for name in _declared_control_order_logical(node) if name in controls)


def _node_control_order_logical(node: LogicalOpNode, by_name: Mapping[str, LogicalOpNode]) -> tuple[str, ...]:
    controls = _control_dependency_names_logical(node, by_name)
    ordered: list[str] = []
    for dep in node.data_deps:
        name = str(dep)
        if name in controls and name not in ordered:
            ordered.append(name)
    for name in _declared_order_logical(node, by_name):
        if name not in ordered:
            ordered.append(name)
    return tuple(ordered)


def external_control_names_logical(
    member_nodes: tuple[LogicalOpNode, ...], members: set[str], by_name: Mapping[str, LogicalOpNode],
) -> tuple[str, ...]:
    """Every external control predecessor carried by an SSA region's members."""
    found: list[str] = []
    for node in member_nodes:
        for name in _node_control_order_logical(node, by_name):
            if name not in members and name not in found:
                found.append(name)
    return tuple(found)


def external_declared_control_names_logical(
    member_nodes: tuple[LogicalOpNode, ...], members: set[str], by_name: Mapping[str, LogicalOpNode],
) -> tuple[str, ...]:
    """Only control predecessors declared through a typed control edge or ``control_deps``."""
    found: list[str] = []
    for node in member_nodes:
        for name in _declared_order_logical(node, by_name):
            if name not in members and name not in found:
                found.append(name)
    return tuple(found)


def incoming_boundary_controls_logical(
    member_nodes: tuple[LogicalOpNode, ...], members: set[str],
    boundary: tuple[tuple[str, str], ...], by_name: Mapping[str, LogicalOpNode],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return the fused SSA scheduling deps and its pure-control declarations."""
    external = external_control_names_logical(member_nodes, members, by_name)
    declared = external_declared_control_names_logical(member_nodes, members, by_name)
    data = {str(dep) for dep, _port in boundary}
    pure = tuple(name for name in declared if name not in data)
    scheduled = tuple(
        name for name in external
        if name in by_name or any(name in node.data_deps for node in member_nodes)
    )
    deps = [str(dep) for dep, _port in boundary]
    deps.extend(scheduled)
    return tuple({dep: None for dep in deps}), pure


def apply_incoming_controls_logical(
    fused: LogicalOpNode, member_nodes: tuple[LogicalOpNode, ...], members: set[str],
    boundary: tuple[tuple[str, str], ...], by_name: Mapping[str, LogicalOpNode],
) -> LogicalOpNode:
    """Carry a region's external control classification onto the fused ``LogicalOpNode``."""
    deps, pure = incoming_boundary_controls_logical(member_nodes, members, boundary, by_name)
    ports = fused.ports
    if pure:
        controls = tuple(edge for edge in ports.control_edges.value_or(()) if edge.kind != "control_deps")
        controls += tuple(ControlEdgeRecord(NodeId(name)) for name in pure)
        ports = replace(ports, control_edges=Slot.of(controls))
    return replace(fused, data_deps=deps, control_deps=pure if pure else fused.control_deps, ports=ports)


def rewrite_control_edges(ports: OpPortContract, replacements: Mapping[str, str]) -> OpPortContract:
    """Redirect controls via ``ir/graph_rewriter.rewire_port_contract``, keeping first per (kind, target)."""
    if not ports.control_edges.present or not replacements:
        return ports
    redirects = {NodeId(src): NodeId(dst) for src, dst in replacements.items() if src != dst}
    rewired = (
        rewire_port_contract(
            OpPortContract(control_edges=ports.control_edges), redirects,
            preserve_shape=False, preserve_dtype=False,
        ).control_edges.value_or(())
        if redirects else ports.control_edges.value
    )
    deduped: dict[tuple[ControlEdgeKind, str], ControlEdgeRecord] = {}
    for edge in rewired:
        key = (edge.kind, edge.predecessor.value)
        if key not in deduped:
            deduped[key] = edge
    return replace(ports, control_edges=Slot.of(tuple(deduped.values())))


def _region_boundary_ports_logical(
    nodes: tuple[LogicalOpNode, ...], members: set[str],
    operand_layout: Mapping[str, tuple[tuple[str, str], ...]],
) -> tuple[tuple[str, str], ...]:
    found: list[tuple[str, str]] = []
    for node in nodes:
        if node.op_id not in members:
            continue
        for dep, port in operand_layout[node.op_id]:
            if dep in members:
                continue
            pair = (dep, port)
            if pair not in found:
                found.append(pair)
    return tuple(found)


def _references_member_logical(node: LogicalOpNode, members: set[str]) -> bool:
    if any(str(dep) in members for dep in node.data_deps):
        return True
    return any(name in members for name in _declared_control_order_logical(node))


def _ordering_prerequisites_logical(all_nodes: tuple[LogicalOpNode, ...]) -> dict[str, set[str]]:
    def_use = build_def_use_index(all_nodes)
    prerequisites: dict[str, set[str]] = {node.op_id: set() for node in all_nodes}
    for prod_id, consumer_ids in def_use.items():
        pid = prod_id.value
        for cid in consumer_ids:
            if cid.value != pid:
                prerequisites[cid.value].add(pid)
    return prerequisites


def _stable_topological_placement_logical(
    rewritten: list[LogicalOpNode], fused: LogicalOpNode, first_member: int,
) -> tuple[list[LogicalOpNode], int]:
    fused_id = fused.op_id
    all_nodes = (*rewritten, fused)
    by_id = {node.op_id: node for node in all_nodes}
    prerequisites = _ordering_prerequisites_logical(all_nodes)
    successors: dict[str, list[str]] = {nid: [] for nid in prerequisites}
    for nid, deps in prerequisites.items():
        for dep in deps:
            successors[dep].append(nid)
    keys = {nid: (index, 0) for index, nid in enumerate(by_id)}
    keys[fused_id] = (first_member, -1)
    ready = [(keys[nid], nid) for nid, deps in prerequisites.items() if not deps]
    heapq.heapify(ready)
    ordered: list[str] = []
    while ready:
        _key, current = heapq.heappop(ready)
        ordered.append(current)
        for successor in successors[current]:
            prerequisites[successor].discard(current)
            if not prerequisites[successor]:
                heapq.heappush(ready, (keys[successor], successor))
    if len(ordered) != len(prerequisites):
        raise ValueError("fusion_boundary_order_invalid")
    anchor = ordered.index(fused_id)
    return [by_id[nid] for nid in ordered if nid != fused_id], anchor


def _remap_id(dep: str, replacements: Mapping[str, str]) -> str:
    target = replacements.get(dep)
    return dep if target is None else target


def _rewritten_deps_logical(
    node: LogicalOpNode, positions: tuple[tuple[str, str], ...],
    replacements: Mapping[str, str], by_name: Mapping[str, LogicalOpNode],
) -> tuple[str, ...]:
    data = [str(dep) for dep, _port in positions]
    controls = _control_dependency_names_logical(node, by_name)
    deps = [str(dep) for dep in node.data_deps]
    ordered = [dep for dep in deps if dep in controls or dep in data]
    ordered.extend(dep for dep in deps if dep not in ordered)
    ordered.extend(dep for dep in data if dep not in ordered)
    return tuple(dict.fromkeys((_remap_id(d, replacements) for d in ordered), False))


def _rewrite_consumers_logical(
    nodes: tuple[LogicalOpNode, ...], members: set[str],
    operand_layout: Mapping[str, tuple[tuple[str, str], ...]],
    fused: LogicalOpNode, value_port: Mapping[str, str],
    by_name: Mapping[str, LogicalOpNode],
) -> tuple[tuple[LogicalOpNode, ...], int]:
    member_set = set(members)
    fused_id = fused.op_id
    replacements = {name: fused_id for name in member_set}
    rewritten: list[LogicalOpNode] = []
    for node in nodes:
        if node.op_id in member_set:
            continue
        control_node = _is_control_node_logical(node.op_id, by_name)
        explicit_ports = frozenset(_node_input_ports(node))
        port_entries: list[tuple[str, str]] = []
        replaced = False
        for dep, port in operand_layout[node.op_id]:
            if dep not in member_set:
                port_entries.append((dep, port))
                continue
            if control_node and (dep, port) not in explicit_ports:
                continue
            port_id = value_port.get(port)
            if port_id is None:
                raise ValueError(f"retained_port_missing:{port}:{node.op_id}")
            port_entries.append((fused_id, port_id))
            replaced = True
        if not replaced and not _references_member_logical(node, member_set):
            rewritten.append(node)
            continue
        bindings = tuple(PortBindingRecord(NodeId(p), PortName(out)) for p, out in port_entries)
        ports = rewrite_control_edges(replace(node.ports, input_bindings=Slot.of(bindings)), replacements)
        scheduled = _rewritten_deps_logical(node, operand_layout[node.op_id], replacements, by_name)
        if fused_id not in scheduled:
            scheduled = (*scheduled, fused_id)
        ctrl_deps = tuple(dict.fromkeys((_remap_id(d, replacements) for d in node.control_deps), False))
        producers = tuple((idx, p, out) for idx, (p, out) in enumerate(port_entries)) if node.input_producers else ()
        rewritten.append(replace(node, data_deps=scheduled, control_deps=ctrl_deps, ports=ports, input_producers=producers))
    first_member = min(i for i, node in enumerate(nodes) if node.op_id in member_set)
    prerequisites = _ordering_prerequisites_logical((*rewritten, fused))
    dependencies = prerequisites[fused_id]
    last_dep = max((i for i, node in enumerate(rewritten) if node.op_id in dependencies), default=-1)
    consumers = [i for i, node in enumerate(rewritten) if fused_id in prerequisites[node.op_id]]
    lower, upper = last_dep + 1, (min(consumers) if consumers else len(rewritten))
    if lower <= upper:
        anchor = min(max(first_member, lower), upper)
        placed = [*rewritten[:anchor], fused, *rewritten[anchor:]]
        position = {node.op_id: index for index, node in enumerate(placed)}
        if all(position[dep] < position[nid] for nid, deps in prerequisites.items() for dep in deps):
            return tuple(rewritten), anchor
    ordered, anchor = _stable_topological_placement_logical(rewritten, fused, first_member)
    return tuple(ordered), anchor
