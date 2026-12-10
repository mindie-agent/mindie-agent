# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Controlled def-use SSA graph rewriting for LogicalOpNode and LogicalModelGraph.

[Role] Provide one single def-use rewriting primitive (``replace_all_uses_with``,
  ``replace_subgraph``, ``rewire_port_contract``) shared by logical frontend
  transforms, graph fusions, and optimization witnesses.
[Invariants] Preserves LogicalModelGraph and LogicalOpNode structural invariants:
  unique op IDs, graph convexity, topological order, matching producer output
  ports/dtypes, component exits, published call outputs, and state ownership.
[Timeouts & Locks] Pure O((|V| + |E|) log |V|) in-memory transforms; no I/O or locks.
[Side-Effect Policy] Strictly immutable; returns new graph and node records only.
"""
from __future__ import annotations

import heapq
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TypeAlias, overload

from mindie_agent.sim.ir.affine_legalize import AffinePortRealization, AffinePortReference
from mindie_agent.sim.ir.bindings import (
    CanonicalValueEncoder,
    LogicalSourceBinding,
    ModelingError,
    NodeId,
    PortName,
)
from mindie_agent.sim.ir.logical_graph import (
    LogicalModelGraph,
    LogicalOpNode,
    LogicalPublishedOutput,
    LogicalStateEffect,
    TensorSpec,
    call_exit_id,
)
from mindie_agent.sim.ir.op_contracts import ControlEdgeRecord, OpPortContract, PortBindingRecord
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot


@dataclass(frozen=True, slots=True)
class PortRef:
    """Typed reference to one producer node and named output port."""
    op_id: NodeId
    port: PortName

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"op_id": encode(self.op_id), "port": encode(self.port)}


@dataclass(frozen=True, slots=True)
class SubgraphRewriteReceipt:
    """Auditable receipt describing one completed SSA subgraph replacement."""
    rank: int
    removed_op_ids: tuple[NodeId, ...]
    inserted_op_ids: tuple[NodeId, ...]
    rewired_consumer_ids: tuple[NodeId, ...]
    transferred_exits: tuple[NodeId, ...]
    transferred_publications: tuple[PortRef, ...]

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "rank": encode(self.rank), "removed_op_ids": encode(self.removed_op_ids),
            "inserted_op_ids": encode(self.inserted_op_ids), "rewired_consumer_ids": encode(self.rewired_consumer_ids),
            "transferred_exits": encode(self.transferred_exits), "transferred_publications": encode(self.transferred_publications),
        }


OutputRedirectMap: TypeAlias = Mapping[PortRef, PortRef] | Mapping[NodeId, NodeId] | Sequence[tuple[PortRef, PortRef] | tuple[NodeId, NodeId]]
MatchedNodeSpec: TypeAlias = Sequence[NodeId] | Sequence[LogicalOpNode]
_Redirects: TypeAlias = tuple[dict[PortRef, PortRef], dict[NodeId, NodeId], dict[NodeId, tuple[NodeId, ...]]]


def _nid(value: NodeId | str) -> NodeId:
    return value if isinstance(value, NodeId) else NodeId(value)


def _pname(value: PortName | str) -> PortName:
    return value if isinstance(value, PortName) else PortName(value)


def _txt(value: NodeId | PortName | str) -> str:
    return value if isinstance(value, str) else value.value


def _normalize_redirects(output_map: OutputRedirectMap) -> _Redirects:
    port_aliases: dict[PortRef, PortRef] = {}
    node_aliases: dict[NodeId, NodeId] = {}
    grouped: dict[NodeId, list[NodeId]] = {}
    for old_key, new_val in (output_map.items() if isinstance(output_map, Mapping) else output_map):
        match (old_key, new_val):
            case (PortRef() as old_ref, PortRef() as new_ref):
                if old_ref in port_aliases and port_aliases[old_ref] != new_ref:
                    raise ModelingError(f"conflicting_subgraph_redirect:{old_ref.op_id.value}:{old_ref.port.value}")
                port_aliases[old_ref] = new_ref
                src_id, dst_id = old_ref.op_id, new_ref.op_id
            case (NodeId() as old_id, NodeId() as new_id):
                if old_id in node_aliases and node_aliases[old_id] != new_id:
                    raise ModelingError(f"conflicting_subgraph_redirect:{old_id.value}")
                node_aliases[old_id] = new_id
                src_id, dst_id = old_id, new_id
            case _:
                raise ModelingError("subgraph_output_map_entry_type_mismatch")
        targets = grouped.setdefault(src_id, [])
        if dst_id not in targets:
            targets.append(dst_id)
    for old_ref, new_ref in port_aliases.items():
        if old_ref.op_id in node_aliases and PortRef(node_aliases[old_ref.op_id], old_ref.port) != new_ref:
            raise ModelingError(f"conflicting_subgraph_redirect:{old_ref.op_id.value}:{old_ref.port.value}")
    return port_aliases, node_aliases, {old_id: tuple(targets) for old_id, targets in grouped.items()}


def _node_predecessors(node: LogicalOpNode) -> tuple[str, ...]:
    return tuple(dict.fromkeys((
        *(_txt(d) for d in node.data_deps), *(_txt(d) for d in node.control_deps),
        *(_txt(src) for _, src, _ in node.input_producers),
        *(v.producer.value.value for v in node.logical_attrs.source_views if v.producer.present),
        *(b.binding.source_id.value for b in node.source_bindings if isinstance(b.binding.source_id, NodeId)),
    )))


def build_def_use_index(nodes: Sequence[LogicalOpNode]) -> dict[NodeId, tuple[NodeId, ...]]:
    """Build deterministic producer -> ordered consumer NodeId adjacency."""
    consumers: dict[NodeId, list[NodeId]] = {_nid(node.op_id): [] for node in nodes}
    for node in nodes:
        cid = _nid(node.op_id)
        for pred in _node_predecessors(node):
            pid = _nid(pred)
            if pid in consumers and cid not in consumers[pid]:
                consumers[pid].append(cid)
    return {pid: tuple(users) for pid, users in consumers.items()}


def _strip_prefix(op_id: str, port: str) -> str:
    prefix = f"{op_id}."
    return port[len(prefix):] if port.startswith(prefix) else port


def _resolve_output_spec(node: LogicalOpNode, port: str) -> TensorSpec | None:
    nid = _txt(node.op_id)
    short = _strip_prefix(nid, port)
    for name in dict.fromkeys((port, f"{nid}.{short}", short)):
        matches = [spec for spec in node.logical_outputs if _txt(spec.name) == name]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ModelingError(f"ambiguous_logical_output_port:{nid}:{name}")
    return None


def _redirect_ref(op_id: NodeId, port: PortName, redirects: _Redirects, *, available: Mapping[str, LogicalOpNode] | None = None) -> PortRef | None:
    port_aliases, node_aliases, _ = redirects
    short = _strip_prefix(op_id.value, port.value)
    mapped: PortRef | None = None
    for candidate in dict.fromkeys((port.value, short, f"{op_id.value}.{short}")):
        ref = PortRef(op_id, _pname(candidate))
        if ref in port_aliases:
            mapped = port_aliases[ref]
            break
    if mapped is None and op_id in node_aliases:
        target_id = node_aliases[op_id]
        remapped = f"{target_id.value}.{short}" if port.value.startswith(f"{op_id.value}.") else port.value
        mapped = PortRef(target_id, _pname(remapped))
    if mapped is not None and available is not None and mapped.op_id.value in available:
        spec = _resolve_output_spec(available[mapped.op_id.value], mapped.port.value)
        if spec is not None:
            return PortRef(mapped.op_id, _pname(spec.name))
    return mapped


def _redirect_geometry(
    geometry: TensorGeometry, redirects: _Redirects, *, removed_ids: frozenset[str] = frozenset(),
    available: Mapping[str, LogicalOpNode] | None = None,
) -> TensorGeometry:
    if not geometry.producer.present:
        return geometry
    old_op = geometry.producer.value
    if geometry.producer_port.present:
        mapped = _redirect_ref(old_op, geometry.producer_port.value, redirects, available=available)
        if mapped is not None:
            return replace(geometry, producer=Slot.of(mapped.op_id), producer_port=Slot.of(mapped.port))
    elif old_op in redirects[1]:
        return replace(geometry, producer=Slot.of(redirects[1][old_op]))
    if old_op.value in removed_ids:
        raise ModelingError(f"unmapped_subgraph_source_view:{old_op.value}")
    return geometry


def _redirect_source_binding(
    attached: LogicalSourceBinding, node_aliases: Mapping[NodeId, NodeId],
    node_targets: Mapping[NodeId, tuple[NodeId, ...]], removed_ids: frozenset[str],
) -> LogicalSourceBinding:
    source_id = attached.binding.source_id
    if not isinstance(source_id, NodeId):
        return attached
    if source_id in node_aliases:
        return replace(attached, binding=replace(attached.binding, source_id=node_aliases[source_id]))
    if source_id.value in removed_ids:
        if source_id in node_targets and len(node_targets[source_id]) == 1:
            return replace(attached, binding=replace(attached.binding, source_id=node_targets[source_id][0]))
        raise ModelingError(f"unmapped_subgraph_source_binding:{attached.consumer_op_id}:{source_id.value}")
    return attached


def _remap_dep_list(
    deps: tuple[str, ...], redirects: _Redirects, *, node_id: str, removed_ids: frozenset[str],
    mapped_by_old: Mapping[str, list[str]], retained_old: frozenset[str], error_tag: str,
) -> tuple[tuple[str, ...], bool]:
    _, node_aliases, node_targets = redirects
    out: list[str] = []
    changed = False
    for dep in deps:
        dep_str, dep_id = _txt(dep), _nid(dep)
        if dep_str in mapped_by_old:
            if dep_str in retained_old:
                out.append(dep_str)
            out.extend(mapped_by_old[dep_str])
            changed = True
        elif dep_id in node_aliases:
            out.append(node_aliases[dep_id].value)
            changed = True
        elif dep_str in removed_ids and dep_id in node_targets:
            out.extend(t.value for t in node_targets[dep_id])
            changed = True
        elif dep_str in removed_ids:
            raise ModelingError(f"{error_tag}:{node_id}:{dep_str}")
        else:
            out.append(dep_str)
    return tuple(dict.fromkeys(out)), changed


def _rewire_single_node(
    node: LogicalOpNode, redirects: _Redirects, *, removed_ids: frozenset[str],
    available: Mapping[str, LogicalOpNode] | None = None,
) -> tuple[LogicalOpNode, bool]:
    port_aliases, node_aliases, node_targets = redirects
    node_id, new_inputs = _txt(node.op_id), list(node.logical_inputs)
    new_producers: list[tuple[int, str, str]] = []
    mapped_by_old: dict[str, list[str]] = {}
    retained_old: set[str] = set()
    changed = False
    for index, producer_id, producer_port in node.input_producers:
        prod_str, port_str = _txt(producer_id), _txt(producer_port)
        mapped = _redirect_ref(_nid(producer_id), _pname(producer_port), redirects, available=available)
        if mapped is not None:
            dst_op, dst_port, missing_tag = mapped.op_id.value, mapped.port.value, "subgraph_redirect_target_port_invalid"
            if 0 <= index < len(new_inputs) and _txt(new_inputs[index].name) != dst_port:
                new_inputs[index] = replace(new_inputs[index], name=dst_port)
            mapped_by_old.setdefault(prod_str, []).append(dst_op)
            changed = True
        else:
            if prod_str in removed_ids:
                raise ModelingError(f"unmapped_subgraph_output_use:{node_id}:{prod_str}:{port_str}")
            dst_op, dst_port, missing_tag = prod_str, port_str, f"unmapped_subgraph_output_use:{node_id}"
            retained_old.add(prod_str)
        if available is not None and dst_op in available:
            spec = _resolve_output_spec(available[dst_op], dst_port)
            if spec is None:
                raise ModelingError(f"{missing_tag}:{dst_op}:{dst_port}")
            if 0 <= index < len(new_inputs) and spec.dtype != new_inputs[index].dtype:
                raise ModelingError(f"subgraph_redirect_dtype_mismatch:{node_id}:{spec.dtype}!={new_inputs[index].dtype}")
        new_producers.append((index, dst_op, dst_port))

    data_deps, data_chg = _remap_dep_list(node.data_deps, redirects, node_id=node_id, removed_ids=removed_ids, mapped_by_old=mapped_by_old, retained_old=frozenset(retained_old), error_tag="unmapped_subgraph_data_dep")
    ctrl_deps, ctrl_chg = _remap_dep_list(node.control_deps, redirects, node_id=node_id, removed_ids=removed_ids, mapped_by_old={}, retained_old=frozenset(), error_tag="unmapped_subgraph_control_dep")
    new_views = tuple(_redirect_geometry(v, redirects, removed_ids=removed_ids, available=available) for v in node.logical_attrs.source_views) if (port_aliases or node_aliases or removed_ids) else node.logical_attrs.source_views
    new_bindings = tuple(_redirect_source_binding(b, node_aliases, node_targets, removed_ids) for b in node.source_bindings) if (node_aliases or removed_ids) else node.source_bindings
    if not (changed or data_chg or ctrl_chg or new_views != node.logical_attrs.source_views or new_bindings != node.source_bindings):
        return node, False
    attrs = replace(node.logical_attrs, source_views=new_views) if new_views != node.logical_attrs.source_views else node.logical_attrs
    return replace(node, logical_inputs=tuple(new_inputs), data_deps=data_deps, control_deps=ctrl_deps, input_producers=tuple(new_producers), source_bindings=new_bindings, logical_attrs=attrs), True


def _rewire_graph_metadata(
    graph: LogicalModelGraph, rank: int, new_ranks: tuple[tuple[int, tuple[LogicalOpNode, ...]], ...],
    redirects: _Redirects, *, removed_ids: frozenset[str], available: Mapping[str, LogicalOpNode],
) -> LogicalModelGraph:
    _, node_aliases, node_targets = redirects
    published: list[LogicalPublishedOutput] = []
    for (replica, src_op), src_port, exit_id, exit_port, shape in graph.published_outputs:
        if replica == rank:
            mapped = _redirect_ref(_nid(src_op), _pname(src_port), redirects, available=available)
            if mapped is not None:
                new_key = (replica, mapped.op_id.value)
                new_exit = call_exit_id(new_key, exit_port) if exit_id == call_exit_id((replica, src_op), exit_port) else exit_id
                published.append((new_key, mapped.port.value, new_exit, exit_port, shape))
                continue
            if src_op in removed_ids or (src_op in available and _resolve_output_spec(available[src_op], src_port) is None):
                raise ModelingError(f"unmapped_published_output:{src_op}:{src_port}")
        published.append(((replica, src_op), src_port, exit_id, exit_port, shape))
    effects: list[LogicalStateEffect] = []
    for (replica, owner_op), native_layer, plane, resident, write, v_before, v_after in graph.state_effects:
        if replica == rank:
            old_id = _nid(owner_op)
            new_owner = node_aliases[old_id].value if old_id in node_aliases else (
                node_targets[old_id][0].value if owner_op in removed_ids and old_id in node_targets and len(node_targets[old_id]) == 1 else None
            )
            if new_owner is not None:
                effects.append(((replica, new_owner), native_layer, plane, resident, write, v_before, v_after))
                continue
            if owner_op in removed_ids:
                raise ModelingError(f"unmapped_state_effect_owner:{owner_op}")
        effects.append(((replica, owner_op), native_layer, plane, resident, write, v_before, v_after))
    return replace(graph, nodes_by_rank=new_ranks, published_outputs=tuple(published), state_effects=tuple(effects))


@overload
def replace_all_uses_with(target: Sequence[LogicalOpNode], old: PortRef | NodeId, new: PortRef | NodeId, *, skip_op_ids: Collection[NodeId] = (), rank: int = 0) -> tuple[LogicalOpNode, ...]: ...
@overload
def replace_all_uses_with(target: LogicalModelGraph, old: PortRef | NodeId, new: PortRef | NodeId, *, skip_op_ids: Collection[NodeId] = (), rank: int = 0) -> LogicalModelGraph: ...


def replace_all_uses_with(
    target: Sequence[LogicalOpNode] | LogicalModelGraph, old: PortRef | NodeId, new: PortRef | NodeId,
    *, skip_op_ids: Collection[NodeId] = (), rank: int = 0,
) -> tuple[LogicalOpNode, ...] | LogicalModelGraph:
    """Redirect every downstream def-use reference from ``old`` to ``new``."""
    match (old, new):
        case (PortRef() as old_p, PortRef() as new_p):
            redirects = _normalize_redirects({old_p: new_p})
        case (NodeId() as old_n, NodeId() as new_n):
            redirects = _normalize_redirects({old_n: new_n})
        case _:
            raise ModelingError("ssa_replace_uses_target_mismatch")
    skip_set, empty = frozenset(op_id.value for op_id in skip_op_ids), frozenset[str]()

    def _rewire_seq(seq: Sequence[LogicalOpNode]) -> tuple[tuple[LogicalOpNode, ...], dict[str, LogicalOpNode]]:
        by_id = {_txt(n.op_id): n for n in seq}
        return tuple(n if _txt(n.op_id) in skip_set else _rewire_single_node(n, redirects, removed_ids=empty, available=by_id)[0] for n in seq), by_id

    if not isinstance(target, LogicalModelGraph):
        return _rewire_seq(target)[0]
    found, ranks, rank_by_id = False, [], dict[str, LogicalOpNode]()
    for entry_rank, rank_nodes in target.nodes_by_rank:
        if entry_rank != rank:
            ranks.append((entry_rank, rank_nodes))
        else:
            found = True
            updated, rank_by_id = _rewire_seq(rank_nodes)
            ranks.append((entry_rank, updated))
    if not found:
        raise ModelingError(f"logical_graph_rank_not_found:{rank}")
    return _rewire_graph_metadata(target, rank, tuple(ranks), redirects, removed_ids=empty, available=rank_by_id)


def _extract_matched_ids(matched_nodes: MatchedNodeSpec) -> tuple[NodeId, ...]:
    ids = tuple(_nid(item.op_id) if isinstance(item, LogicalOpNode) else item for item in matched_nodes)
    if not ids:
        raise ModelingError("empty_matched_subgraph")
    if len(set(ids)) != len(ids):
        raise ModelingError("duplicate_matched_subgraph_node")
    return ids


def _validate_redirect_targets(redirects: _Redirects, old_by_id: Mapping[str, LogicalOpNode], available: Mapping[str, LogicalOpNode]) -> None:
    port_aliases, node_aliases, _ = redirects
    pairs: list[tuple[str, str, str, str]] = [(o.op_id.value, o.port.value, n.op_id.value, n.port.value) for o, n in port_aliases.items()]
    for old_op, target_op in node_aliases.items():
        if target_op.value not in available:
            raise ModelingError(f"subgraph_redirect_target_missing:{target_op.value}")
        if old_op.value in old_by_id:
            pairs.extend((old_op.value, _txt(s.name), target_op.value, _strip_prefix(old_op.value, _txt(s.name))) for s in old_by_id[old_op.value].logical_outputs)
    for old_op_s, old_port_s, new_op_s, new_port_s in pairs:
        if new_op_s not in available:
            raise ModelingError(f"subgraph_redirect_target_missing:{new_op_s}")
        target_spec = _resolve_output_spec(available[new_op_s], new_port_s)
        if target_spec is None:
            raise ModelingError(f"subgraph_redirect_target_port_invalid:{new_op_s}:{new_port_s}")
        if old_op_s in old_by_id:
            old_spec = _resolve_output_spec(old_by_id[old_op_s], old_port_s)
            if old_spec is None:
                raise ModelingError(f"subgraph_redirect_source_port_invalid:{old_op_s}:{old_port_s}")
            if old_spec.dtype != target_spec.dtype:
                raise ModelingError(f"subgraph_redirect_dtype_mismatch:{old_op_s}:{old_spec.dtype}!={target_spec.dtype}")


def _check_convexity_and_toposort(
    old_nodes: Sequence[LogicalOpNode], matched_set: frozenset[str],
    surviving: Sequence[LogicalOpNode], replacements: Sequence[LogicalOpNode],
    old_pos: Mapping[str, int], insert_anchor: int,
) -> tuple[LogicalOpNode, ...]:
    old_ids = {_txt(n.op_id) for n in old_nodes}
    preds: dict[str, set[str]] = {nid: set() for nid in old_ids}
    succs: dict[str, set[str]] = {nid: set() for nid in old_ids}
    for node in old_nodes:
        nid = _txt(node.op_id)
        for p in _node_predecessors(node):
            if p in old_ids:
                preds[nid].add(p)
                succs[p].add(nid)

    def _walk(adj: Mapping[str, set[str]]) -> set[str]:
        reached, stack = set(), list(matched_set)
        while stack:
            for nxt in adj[stack.pop()]:
                if nxt not in matched_set and nxt not in reached:
                    reached.add(nxt)
                    stack.append(nxt)
        return reached

    if _walk(succs) & _walk(preds):
        raise ModelingError("non_convex_subgraph_rewrite")

    by_id = {_txt(n.op_id): n for n in (*surviving, *replacements)}
    priority = {
        **{_txt(n.op_id): (old_pos[_txt(n.op_id)], 0) for n in surviving},
        **{_txt(n.op_id): (insert_anchor, idx + 1) for idx, n in enumerate(replacements)},
    }
    indegree, post_succs = dict.fromkeys(by_id, 0), {nid: list[str]() for nid in by_id}
    for nid, node in by_id.items():
        for pred in _node_predecessors(node):
            if pred in by_id:
                post_succs[pred].append(nid)
                indegree[nid] += 1
    ready = [(priority[nid], nid) for nid, deg in indegree.items() if deg == 0]
    heapq.heapify(ready)
    ordered: list[LogicalOpNode] = []
    while ready:
        _, nid = heapq.heappop(ready)
        ordered.append(by_id[nid])
        for nxt in post_succs[nid]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                heapq.heappush(ready, (priority[nxt], nxt))
    if len(ordered) != len(by_id):
        raise ModelingError("subgraph_rewrite_cycle")
    return tuple(ordered)


def _transfer_boundary_markers(
    matched_list: Sequence[LogicalOpNode], replacement_list: list[LogicalOpNode],
    surviving_list: list[LogicalOpNode], redirects: _Redirects, rep_set: frozenset[str],
) -> tuple[tuple[NodeId, ...], tuple[PortRef, ...]]:
    _, node_aliases, node_targets = redirects
    loc = {**{_txt(n.op_id): (surviving_list, i) for i, n in enumerate(surviving_list)}, **{_txt(n.op_id): (replacement_list, i) for i, n in enumerate(replacement_list)}}
    exits, pubs = [], []
    for old_node in matched_list:
        old_str, old_id = _txt(old_node.op_id), _nid(old_node.op_id)
        if old_node.is_component_exit:
            target_id = node_aliases[old_id] if old_id in node_aliases else node_targets[old_id][-1] if old_id in node_targets else old_id if old_str in rep_set else None
            if target_id is None:
                raise ModelingError(f"unmapped_component_exit:{old_str}")
            if target_id.value in loc:
                bucket, idx = loc[target_id.value]
                if not bucket[idx].is_component_exit:
                    bucket[idx] = replace(bucket[idx], is_component_exit=True)
                    exits.append(target_id)
        if old_node.published_call_output_port.present:
            pub_str = _txt(old_node.published_call_output_port.value)
            pub_name = _pname(pub_str)
            direct = _redirect_ref(old_id, pub_name, redirects)
            target_op = (
                node_aliases[old_id] if old_id in node_aliases else direct.op_id if direct is not None
                else node_targets[old_id][0] if old_id in node_targets and len(node_targets[old_id]) == 1
                else old_id if old_str in rep_set else None
            )
            if target_op is None:
                raise ModelingError(f"unmapped_published_call_output:{old_str}:{pub_str}")
            if target_op.value in loc:
                bucket, idx = loc[target_op.value]
                existing = bucket[idx].published_call_output_port
                if existing.present and _txt(existing.value) != pub_str:
                    raise ModelingError(f"conflicting_published_call_output:{target_op.value}:{pub_str}")
                if not existing.present:
                    bucket[idx] = replace(bucket[idx], published_call_output_port=Slot.of(pub_str))
                    pubs.append(PortRef(target_op, pub_name))
    return tuple(dict.fromkeys(exits)), tuple(pubs)


def _replace_subgraph_core(
    nodes: Sequence[LogicalOpNode], matched_ids: tuple[NodeId, ...],
    replacement_nodes: Sequence[LogicalOpNode], redirects: _Redirects, *, rank: int,
) -> tuple[tuple[LogicalOpNode, ...], SubgraphRewriteReceipt, dict[str, LogicalOpNode], frozenset[str]]:
    matched_set, old_by_id = frozenset(nid.value for nid in matched_ids), {_txt(n.op_id): n for n in nodes}
    if len(old_by_id) != len(nodes):
        raise ModelingError("duplicate_logical_op_id_in_graph")
    for nid in matched_ids:
        if nid.value not in old_by_id:
            raise ModelingError(f"matched_subgraph_node_not_found:{nid.value}")
    rep_ids = tuple(_nid(n.op_id) for n in replacement_nodes)
    if len(set(rep_ids)) != len(rep_ids):
        raise ModelingError("duplicate_replacement_node_id")
    rep_set, old_pos, surviving_raw, first_matched = frozenset(nid.value for nid in rep_ids), dict[str, int](), list[LogicalOpNode](), len(nodes)
    for pos, node in enumerate(nodes):
        key = _txt(node.op_id)
        old_pos[key] = pos
        if key in matched_set:
            first_matched = min(first_matched, pos)
        elif key in rep_set:
            raise ModelingError(f"replacement_node_id_collides_with_surviving:{key}")
        else:
            surviving_raw.append(node)
    replacement_list = list(replacement_nodes)
    available = {_txt(n.op_id): n for n in (*surviving_raw, *replacement_list)}
    _validate_redirect_targets(redirects, old_by_id, available)
    removed_ids, rewired_surviving, rewired_ids = matched_set - rep_set, list[LogicalOpNode](), list[NodeId]()
    for node in surviving_raw:
        updated, changed = _rewire_single_node(node, redirects, removed_ids=removed_ids, available=available)
        rewired_surviving.append(updated)
        if changed:
            rewired_ids.append(_nid(updated.op_id))
    exits, pubs = _transfer_boundary_markers(tuple(old_by_id[nid.value] for nid in matched_ids), replacement_list, rewired_surviving, redirects, rep_set)
    result = _check_convexity_and_toposort(nodes, matched_set, rewired_surviving, replacement_list, old_pos, first_matched)
    return result, SubgraphRewriteReceipt(rank, matched_ids, rep_ids, tuple(rewired_ids), exits, pubs), {_txt(n.op_id): n for n in result}, removed_ids


def replace_subgraph_nodes(
    nodes: Sequence[LogicalOpNode], matched_nodes: MatchedNodeSpec,
    replacement_nodes: Sequence[LogicalOpNode], output_map: OutputRedirectMap, *, rank: int = 0,
) -> tuple[tuple[LogicalOpNode, ...], SubgraphRewriteReceipt]:
    """Replace ``matched_nodes`` with ``replacement_nodes`` and rewire all consumers."""
    result, receipt, _, _ = _replace_subgraph_core(nodes, _extract_matched_ids(matched_nodes), replacement_nodes, _normalize_redirects(output_map), rank=rank)
    return result, receipt


def replace_subgraph(
    graph: LogicalModelGraph, matched_nodes: MatchedNodeSpec, replacement_nodes: Sequence[LogicalOpNode],
    output_map: OutputRedirectMap, *, rank: int = 0,
) -> LogicalModelGraph:
    """Replace a matched subgraph on ``rank`` inside a ``LogicalModelGraph``."""
    matched_ids, redirects = _extract_matched_ids(matched_nodes), _normalize_redirects(output_map)
    found, ranks, final_by_id, removed_ids = False, list[tuple[int, tuple[LogicalOpNode, ...]]](), dict[str, LogicalOpNode](), frozenset[str]()
    for entry_rank, rank_nodes in graph.nodes_by_rank:
        if entry_rank != rank:
            ranks.append((entry_rank, rank_nodes))
        else:
            found = True
            updated, _, final_by_id, removed_ids = _replace_subgraph_core(rank_nodes, matched_ids, replacement_nodes, redirects, rank=rank)
            ranks.append((entry_rank, updated))
    if not found:
        raise ModelingError(f"logical_graph_rank_not_found:{rank}")
    return _rewire_graph_metadata(graph, rank, tuple(ranks), redirects, removed_ids=removed_ids, available=final_by_id)


def _redirect_source_output(ports: OpPortContract, redirects: _Redirects) -> Slot[PortName]:
    if not ports.source_output.present:
        return EMPTY_SLOT
    old_port = ports.source_output.value
    producers = [
        *([] if not ports.producer_link.present or ports.producer_link.value.port != old_port else [ports.producer_link.value.producer]),
        *(rec.producer for rec in ports.input_bindings.value_or(()) if rec.port == old_port),
        *(slot.value for slot in (ports.alias_of, ports.activation_producer, ports.payload_producer) if slot.present),
        *(g.producer.value for g in (*ports.source_views, *ports.tensor_inputs)
          if g.producer.present and (g.producer_port.value if g.producer_port.present else g.port) == old_port),
    ]
    mapped = {m.port for pid in dict.fromkeys(producers) if (m := _redirect_ref(pid, old_port, redirects)) is not None}
    return Slot.of(next(iter(mapped))) if len(mapped) == 1 else ports.source_output


def rewire_port_contract(ports: OpPortContract, output_map: OutputRedirectMap) -> OpPortContract:
    """Rewire ``OpPortContract`` bindings, controls, views, outputs, and write targets."""
    redirects = _normalize_redirects(output_map)
    port_aliases, node_aliases, _ = redirects
    if not port_aliases and not node_aliases:
        return ports

    def _slot(slot: Slot[NodeId]) -> Slot[NodeId]:
        return Slot.of(node_aliases[slot.value]) if slot.present and slot.value in node_aliases else slot

    def _bind(rec: PortBindingRecord) -> PortBindingRecord:
        mapped = _redirect_ref(rec.producer, rec.port, redirects)
        return PortBindingRecord(mapped.op_id, mapped.port) if mapped is not None else rec

    per_port: dict[str, set[str]] = {}
    for rec in ports.input_bindings.value_or(()):
        mapped = _redirect_ref(rec.producer, rec.port, redirects)
        if mapped is not None and mapped.port != rec.port:
            per_port.setdefault(rec.port.value, set()).add(mapped.port.value)
    op_renames = {old_p: next(iter(new_ps)) for old_p, new_ps in per_port.items() if len(new_ps) == 1}

    def _affine(real: AffinePortRealization) -> AffinePortRealization:
        upd = real
        if upd.write_target.present:
            t = upd.write_target.value
            m = _redirect_ref(_nid(t.producer_op_id), _pname(t.producer_port_name), redirects)
            if m is not None:
                upd = replace(upd, write_target=Slot.of(AffinePortReference(m.op_id.value, m.port.value, t.version)))
        if upd.operand_port and upd.operand_port in op_renames:
            new_op = op_renames[upd.operand_port]
            upd = replace(upd, operand_port="" if new_op == upd.port_name else new_op)
        return upd

    ctrl = ports.control_edges
    if ctrl.present and node_aliases:
        ctrl = Slot.of(tuple(dict.fromkeys(
            ControlEdgeRecord(node_aliases[e.predecessor], e.kind, e.rewritten_from if e.rewritten_from.present else Slot.of(e.predecessor))
            if e.predecessor in node_aliases else e for e in ctrl.value
        )))
    return replace(
        ports,
        input_bindings=Slot.of(tuple(dict.fromkeys(_bind(r) for r in ports.input_bindings.value))) if ports.input_bindings.present else EMPTY_SLOT,
        control_edges=ctrl, alias_of=_slot(ports.alias_of), activation_producer=_slot(ports.activation_producer),
        payload_producer=_slot(ports.payload_producer), topk_ids_producer=_slot(ports.topk_ids_producer),
        source_output=_redirect_source_output(ports, redirects),
        producer_link=Slot.of(_bind(ports.producer_link.value)) if ports.producer_link.present else EMPTY_SLOT,
        native_tensor_view=Slot.of(_redirect_geometry(ports.native_tensor_view.value, redirects)) if ports.native_tensor_view.present else EMPTY_SLOT,
        native_tensor_views=tuple(_redirect_geometry(g, redirects) for g in ports.native_tensor_views),
        tensor_inputs=tuple(_redirect_geometry(g, redirects) for g in ports.tensor_inputs),
        tensor_outputs=tuple(_redirect_geometry(g, redirects) for g in ports.tensor_outputs),
        source_views=tuple(_redirect_geometry(g, redirects) for g in ports.source_views),
        input_port_versions=tuple(_redirect_geometry(g, redirects) for g in ports.input_port_versions),
        output_port_aliases=tuple(_redirect_geometry(g, redirects) for g in ports.output_port_aliases),
        affine_realizations=tuple(_affine(r) for r in ports.affine_realizations),
    )


__all__ = (
    "MatchedNodeSpec", "OutputRedirectMap", "PortRef", "SubgraphRewriteReceipt",
    "build_def_use_index", "replace_all_uses_with", "replace_subgraph", "replace_subgraph_nodes",
    "rewire_port_contract",
)
