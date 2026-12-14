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
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from math import prod
from typing import TypeAlias, overload

from mindie_agent.sim.ir.affine_legalize import (
    BITS_PER_BYTE,
    AffinePortRealization,
    AffinePortReference,
    BitAffineLayout,
    check_write_injective,
)
from mindie_agent.sim.ir.bindings import (
    BitAffineIndexMap,
    CanonicalValueEncoder,
    DTypeCode,
    LogicalSourceBinding,
    ModelingError,
    NodeId,
    PortName,
)
from mindie_agent.sim.ir.cache_abi import dtype_bytes
from mindie_agent.sim.ir.logical_graph import (
    LogicalModelGraph,
    LogicalOpNode,
    LogicalPublishedOutput,
    LogicalStateEffect,
    TensorSpec,
    call_exit_id,
)
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_PORT_CONTRACT,
    ControlEdgeRecord,
    OpPortContract,
    PortBindingRecord,
)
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
        return {"rank": encode(self.rank), "removed_op_ids": encode(self.removed_op_ids), "inserted_op_ids": encode(self.inserted_op_ids), "rewired_consumer_ids": encode(self.rewired_consumer_ids), "transferred_exits": encode(self.transferred_exits), "transferred_publications": encode(self.transferred_publications)}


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


def _dtype_bits(dtype: DTypeCode) -> int:
    return int(round(BITS_PER_BYTE * dtype_bytes(dtype.value)))


def _bit_map_bounds(index: BitAffineIndexMap) -> tuple[int, int]:
    if 0 in index.domain_shape:
        return index.base_offset_bits, index.base_offset_bits
    deltas = tuple((size - 1) * stride for size, stride in zip(index.domain_shape, index.stride_bits, strict=True))
    return index.base_offset_bits + sum(min(0, d) for d in deltas), index.base_offset_bits + sum(max(0, d) for d in deltas) + index.elem_bits


def _validate_bit_map_against_spec(index: BitAffineIndexMap, spec: TensorSpec, *, tag: str, check_injective: bool = False) -> None:
    expected_bits = _dtype_bits(spec.dtype)
    if index.elem_bits != expected_bits:
        raise ModelingError(f"{tag}_elem_bits_mismatch:{index.elem_bits}!={expected_bits}")
    alloc_bits = max(spec.logical_bytes * BITS_PER_BYTE, prod(spec.shape) * expected_bits)
    lo, hi = _bit_map_bounds(index)
    if lo < 0 or hi > alloc_bits:
        raise ModelingError(f"{tag}_out_of_producer_bounds:[{lo},{hi})>{alloc_bits}")
    if check_injective and not check_write_injective(BitAffineLayout(spec.name, alloc_bits, BITS_PER_BYTE, index.base_offset_bits, index.domain_shape, index.stride_bits, index.elem_bits, spec.dtype)):
        raise ModelingError(f"{tag}_non_injective_write_target:{spec.name}")


def _append_port_predecessors(ports: OpPortContract, out: list[str]) -> None:
    if ports.input_bindings.entries:
        out.extend(rec.producer.value for rec in ports.input_bindings.entries[0])
    if ports.control_edges.entries:
        out.extend(edge.predecessor.value for edge in ports.control_edges.entries[0])
    if ports.producer_link.entries:
        out.append(ports.producer_link.entries[0].producer.value)
    for slot in (ports.alias_of, ports.activation_producer, ports.payload_producer, ports.topk_ids_producer):
        if slot.entries:
            out.append(slot.entries[0].value)
    for group in (ports.tensor_inputs, ports.source_views, ports.input_port_versions, ports.native_tensor_views):
        if group:
            out.extend(g.producer.entries[0].value for g in group if g.producer.entries)
    if ports.native_tensor_view.entries and ports.native_tensor_view.entries[0].producer.entries:
        out.append(ports.native_tensor_view.entries[0].producer.entries[0].value)
    if ports.affine_realizations:
        out.extend(r.write_target.entries[0].producer_op_id for r in ports.affine_realizations if r.write_target.entries)


def _node_predecessors(node: LogicalOpNode) -> tuple[str, ...]:
    out: list[str] = [*node.data_deps, *node.control_deps] if node.control_deps else list(node.data_deps)
    if node.input_producers:
        out.extend(src for _, src, _ in node.input_producers)
    if node.logical_attrs.source_views:
        out.extend(v.producer.entries[0].value for v in node.logical_attrs.source_views if v.producer.entries)
    for b in node.source_bindings:
        match b.binding.source_id:
            case NodeId() as sid:
                out.append(sid.value)
    if node.ports is not EMPTY_OP_PORT_CONTRACT:
        _append_port_predecessors(node.ports, out)
    return tuple(dict.fromkeys(out, False)) if len(out) > 1 else tuple(out)


def build_def_use_index(nodes: Sequence[LogicalOpNode]) -> dict[NodeId, tuple[NodeId, ...]]:
    """Build deterministic producer -> ordered consumer NodeId adjacency."""
    str_to_nid = {node.op_id: NodeId(node.op_id) for node in nodes}
    consumers: dict[str, list[NodeId]] = {op_id: [] for op_id in str_to_nid}
    for node in nodes:
        cid = str_to_nid[node.op_id]
        for pred in _node_predecessors(node):
            if (bucket := consumers.get(pred)) is not None and cid not in bucket:
                bucket.append(cid)
    return {str_to_nid[pid]: tuple(users) for pid, users in consumers.items()}


def _strip_prefix(op_id: str, port: str) -> str:
    prefix = f"{op_id}."
    return port[len(prefix):] if port.startswith(prefix) else port


def _resolve_output_spec(node: LogicalOpNode, port: str) -> TensorSpec | None:
    nid = _txt(node.op_id)
    short = _strip_prefix(nid, port)
    for name in {item: True for item in (port, f"{nid}.{short}", short)}:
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
    for candidate in {item: True for item in (port.value, short, f"{op_id.value}.{short}")}:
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
    preserve_shape: bool = True, preserve_dtype: bool = True,
) -> TensorGeometry:
    if not geometry.producer.present:
        return geometry
    old_op = geometry.producer.value
    updated: TensorGeometry | None = None
    target_port: str | None = None
    if geometry.producer_port.present:
        mapped = _redirect_ref(old_op, geometry.producer_port.value, redirects, available=available)
        if mapped is not None:
            updated = replace(geometry, producer=Slot.of(mapped.op_id), producer_port=Slot.of(mapped.port))
            target_port = mapped.port.value
    elif old_op in redirects[1]:
        updated = replace(geometry, producer=Slot.of(redirects[1][old_op]))
        target_port = geometry.port.value
    if updated is None:
        if old_op.value in removed_ids:
            raise ModelingError(f"unmapped_subgraph_source_view:{old_op.value}")
        updated = geometry
        target_port = geometry.producer_port.value.value if geometry.producer_port.present else geometry.port.value
    if available is not None and updated.producer.value.value in available and target_port is not None:
        spec = _resolve_output_spec(available[updated.producer.value.value], target_port)
        if spec is not None:
            if updated.dtype.present and updated.dtype.value != spec.dtype:
                if preserve_dtype:
                    raise ModelingError(f"subgraph_redirect_dtype_mismatch:{updated.port.value}:{spec.dtype}!={updated.dtype.value}")
                updated = replace(updated, dtype=Slot.of(spec.dtype))
            if updated.shape.present and updated.shape.value != spec.shape:
                if preserve_shape:
                    raise ModelingError(f"subgraph_redirect_shape_mismatch:{updated.port.value}:{spec.shape}!={updated.shape.value}")
                updated = replace(updated, shape=Slot.of(spec.shape))
    return updated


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
    return tuple({item: True for item in out}), changed


def _rewire_single_node(
    node: LogicalOpNode, redirects: _Redirects, *, removed_ids: frozenset[str],
    available: Mapping[str, LogicalOpNode] | None = None,
    preserve_shape: bool = True, preserve_dtype: bool = True,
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
            if 0 <= index < len(new_inputs):
                cur = new_inputs[index]
                if spec.dtype != cur.dtype:
                    if preserve_dtype:
                        raise ModelingError(f"subgraph_redirect_dtype_mismatch:{node_id}:{spec.dtype}!={cur.dtype}")
                    cur = replace(cur, dtype=spec.dtype, logical_bytes=spec.logical_bytes)
                    changed = True
                if spec.shape != cur.shape:
                    if preserve_shape:
                        raise ModelingError(f"subgraph_redirect_shape_mismatch:{node_id}:{spec.shape}!={cur.shape}")
                    cur = replace(cur, shape=spec.shape, logical_bytes=spec.logical_bytes)
                    changed = True
                new_inputs[index] = cur
        new_producers.append((index, dst_op, dst_port))

    data_deps, data_chg = _remap_dep_list(node.data_deps, redirects, node_id=node_id, removed_ids=removed_ids, mapped_by_old=mapped_by_old, retained_old=frozenset(retained_old), error_tag="unmapped_subgraph_data_dep")
    ctrl_deps, ctrl_chg = _remap_dep_list(node.control_deps, redirects, node_id=node_id, removed_ids=removed_ids, mapped_by_old={}, retained_old=frozenset(), error_tag="unmapped_subgraph_control_dep")
    check_geo = bool(port_aliases or node_aliases or removed_ids or not preserve_shape or not preserve_dtype)
    new_views = tuple(_redirect_geometry(v, redirects, removed_ids=removed_ids, available=available, preserve_shape=preserve_shape, preserve_dtype=preserve_dtype) for v in node.logical_attrs.source_views) if (check_geo and node.logical_attrs.source_views) else node.logical_attrs.source_views
    new_bindings = tuple(_redirect_source_binding(b, node_aliases, node_targets, removed_ids) for b in node.source_bindings) if (node_aliases or removed_ids) else node.source_bindings
    new_ports = _rewire_port_contract_core(node.ports, redirects, removed_ids=removed_ids, available=available, preserve_shape=preserve_shape, preserve_dtype=preserve_dtype, node_input_producers=tuple(new_producers)) if node.ports is not EMPTY_OP_PORT_CONTRACT else node.ports
    if not (changed or data_chg or ctrl_chg or new_views != node.logical_attrs.source_views or new_bindings != node.source_bindings or new_ports != node.ports):
        return node, False
    attrs = replace(node.logical_attrs, source_views=new_views) if new_views != node.logical_attrs.source_views else node.logical_attrs
    return replace(node, logical_inputs=tuple(new_inputs), data_deps=data_deps, control_deps=ctrl_deps, input_producers=tuple(new_producers), source_bindings=new_bindings, logical_attrs=attrs, ports=new_ports), True


def _rewire_graph_metadata(
    graph: LogicalModelGraph, rank: int, new_ranks: tuple[tuple[int, tuple[LogicalOpNode, ...]], ...],
    redirects: _Redirects, *, removed_ids: frozenset[str], available: Mapping[str, LogicalOpNode],
    preserve_shape: bool = True,
) -> LogicalModelGraph:
    _, node_aliases, node_targets = redirects
    published: list[LogicalPublishedOutput] = []
    for (replica, src_op), src_port, exit_id, exit_port, shape in graph.published_outputs:
        if replica == rank:
            mapped = _redirect_ref(_nid(src_op), _pname(src_port), redirects, available=available)
            if mapped is not None:
                new_key = (replica, mapped.op_id.value)
                new_exit = call_exit_id(new_key, exit_port) if exit_id == call_exit_id((replica, src_op), exit_port) else exit_id
                new_shape = shape
                if mapped.op_id.value in available:
                    spec = _resolve_output_spec(available[mapped.op_id.value], mapped.port.value)
                    if spec is not None and spec.shape != shape:
                        if preserve_shape:
                            raise ModelingError(f"subgraph_redirect_shape_mismatch:{src_op}:{shape}!={spec.shape}")
                        new_shape = spec.shape
                published.append((new_key, mapped.port.value, new_exit, exit_port, new_shape))
                continue
            if src_op in removed_ids or (src_op in available and _resolve_output_spec(available[src_op], src_port) is None):
                raise ModelingError(f"unmapped_published_output:{src_op}:{src_port}")
            if src_op in available:
                spec = _resolve_output_spec(available[src_op], src_port)
                if spec is not None and spec.shape != shape:
                    if preserve_shape:
                        raise ModelingError(f"subgraph_redirect_shape_mismatch:{src_op}:{shape}!={spec.shape}")
                    published.append(((replica, src_op), src_port, exit_id, exit_port, spec.shape))
                    continue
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
def replace_all_uses_with(
    target: Sequence[LogicalOpNode], old: PortRef | NodeId, new: PortRef | NodeId, *,
    skip_op_ids: Collection[NodeId] = (), rank: int = 0, preserve_shape: bool = True, preserve_dtype: bool = True,
) -> tuple[LogicalOpNode, ...]: ...
@overload
def replace_all_uses_with(
    target: LogicalModelGraph, old: PortRef | NodeId, new: PortRef | NodeId, *,
    skip_op_ids: Collection[NodeId] = (), rank: int = 0, preserve_shape: bool = True, preserve_dtype: bool = True,
) -> LogicalModelGraph: ...


def replace_all_uses_with(
    target: Sequence[LogicalOpNode] | LogicalModelGraph, old: PortRef | NodeId, new: PortRef | NodeId,
    *, skip_op_ids: Collection[NodeId] = (), rank: int = 0, preserve_shape: bool = True, preserve_dtype: bool = True,
) -> tuple[LogicalOpNode, ...] | LogicalModelGraph:
    """Redirect every downstream def-use reference from ``old`` to ``new``."""
    match (old, new):
        case (PortRef() as old_p, PortRef() as new_p):
            redirects = _normalize_redirects({old_p: new_p})
            target_op_id = new_p.op_id.value
        case (NodeId() as old_n, NodeId() as new_n):
            redirects = _normalize_redirects({old_n: new_n})
            target_op_id = new_n.value
        case _:
            raise ModelingError("ssa_replace_uses_target_mismatch")
    skip_set, empty = frozenset(op_id.value for op_id in skip_op_ids), frozenset[str]()

    def _rewire_seq(seq: Sequence[LogicalOpNode]) -> tuple[tuple[LogicalOpNode, ...], dict[str, LogicalOpNode]]:
        by_id = {_txt(n.op_id): n for n in seq}
        if target_op_id in by_id:
            _validate_redirect_targets(redirects, by_id, by_id, preserve_shape=preserve_shape, preserve_dtype=preserve_dtype)
        return tuple(n if _txt(n.op_id) in skip_set else _rewire_single_node(n, redirects, removed_ids=empty, available=by_id, preserve_shape=preserve_shape, preserve_dtype=preserve_dtype)[0] for n in seq), by_id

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
    return _rewire_graph_metadata(target, rank, tuple(ranks), redirects, removed_ids=empty, available=rank_by_id, preserve_shape=preserve_shape)


def _extract_matched_ids(matched_nodes: MatchedNodeSpec) -> tuple[NodeId, ...]:
    ids = tuple(_nid(item.op_id) if isinstance(item, LogicalOpNode) else item for item in matched_nodes)
    if not ids:
        raise ModelingError("empty_matched_subgraph")
    if len(set(ids)) != len(ids):
        raise ModelingError("duplicate_matched_subgraph_node")
    return ids


def _validate_redirect_targets(
    redirects: _Redirects, old_by_id: Mapping[str, LogicalOpNode], available: Mapping[str, LogicalOpNode],
    *, preserve_shape: bool = True, preserve_dtype: bool = True,
) -> None:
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
            if preserve_dtype and old_spec.dtype != target_spec.dtype:
                raise ModelingError(f"subgraph_redirect_dtype_mismatch:{old_op_s}:{old_spec.dtype}!={target_spec.dtype}")
            if preserve_shape and old_spec.shape != target_spec.shape:
                raise ModelingError(f"subgraph_redirect_shape_mismatch:{old_op_s}:{old_spec.shape}!={target_spec.shape}")


def _check_convexity_and_toposort(
    old_nodes: Sequence[LogicalOpNode], matched_set: frozenset[str], surviving: Sequence[LogicalOpNode],
    replacements: Sequence[LogicalOpNode], old_pos: Mapping[str, int], insert_anchor: int,
    old_preds: Mapping[str, tuple[str, ...]], changed_ids: frozenset[str],
) -> tuple[LogicalOpNode, ...]:
    old_ids = {n.op_id for n in old_nodes}
    preds, succs = {nid: set[str]() for nid in old_ids}, {nid: set[str]() for nid in old_ids}
    for node in old_nodes:
        nid = node.op_id
        for p in old_preds[nid]:
            if p in old_ids:
                preds[nid].add(p)
                succs[p].add(nid)

    def _walk(adj: Mapping[str, set[str]]) -> set[str]:
        reached, stack = set[str](), list(matched_set)
        while stack:
            for nxt in adj[stack.pop()]:
                if nxt not in matched_set and nxt not in reached:
                    reached.add(nxt)
                    stack.append(nxt)
        return reached

    if _walk(succs) & _walk(preds):
        raise ModelingError("non_convex_subgraph_rewrite")
    by_id = {n.op_id: n for n in (*surviving, *replacements)}
    priority = {**{n.op_id: (old_pos[n.op_id], 0) for n in surviving}, **{n.op_id: (insert_anchor, idx + 1) for idx, n in enumerate(replacements)}}
    indegree, post_succs = dict.fromkeys(by_id, 0), {nid: list[str]() for nid in by_id}
    for nid, node in by_id.items():
        for pred in (old_preds[nid] if (nid in old_preds and nid not in changed_ids) else _node_predecessors(node)):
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
    return tuple({item: True for item in exits}), tuple(pubs)


def _replace_subgraph_core(
    nodes: Sequence[LogicalOpNode], matched_ids: tuple[NodeId, ...],
    replacement_nodes: Sequence[LogicalOpNode], redirects: _Redirects, *, rank: int,
    preserve_shape: bool = True, preserve_dtype: bool = True,
    extra_available: Mapping[str, LogicalOpNode] | None = None,
) -> tuple[tuple[LogicalOpNode, ...], SubgraphRewriteReceipt, dict[str, LogicalOpNode], frozenset[str]]:
    matched_set, old_by_id = frozenset(nid.value for nid in matched_ids), {n.op_id: n for n in nodes}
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
        key = node.op_id
        old_pos[key] = pos
        if key in matched_set:
            first_matched = min(first_matched, pos)
        elif key in rep_set:
            raise ModelingError(f"replacement_node_id_collides_with_surviving:{key}")
        else:
            surviving_raw.append(node)
    replacement_list, removed_ids = list(replacement_nodes), matched_set - rep_set
    available = {n.op_id: n for n in (*surviving_raw, *replacement_list)}
    if extra_available is not None:
        for targets in redirects[2].values():
            for tgt in targets:
                if tgt.value not in available and tgt.value not in removed_ids and (ext := extra_available.get(tgt.value)) is not None:
                    available[tgt.value] = ext
    _validate_redirect_targets(redirects, old_by_id, available, preserve_shape=preserve_shape, preserve_dtype=preserve_dtype)
    old_preds = {n.op_id: _node_predecessors(n) for n in nodes}
    watch_ids = matched_set | rep_set | {k.op_id.value for k in redirects[0]} | {k.value for k in redirects[1]}
    rewired_surviving, rewired_ids, changed_set = list[LogicalOpNode](), list[NodeId](), set[str](rep_set)
    for node in surviving_raw:
        preds = old_preds[node.op_id]
        if not (any(p in watch_ids for p in preds) or (node.ports is not EMPTY_OP_PORT_CONTRACT and any(g.producer.entries and g.producer.entries[0].value in watch_ids for g in (*node.ports.tensor_outputs, *node.ports.output_port_aliases)))):
            rewired_surviving.append(node)
            continue
        if extra_available is not None:
            for p in preds:
                if p not in available and p not in removed_ids and (ext := extra_available.get(p)) is not None:
                    available[p] = ext
        updated, changed = _rewire_single_node(node, redirects, removed_ids=removed_ids, available=available, preserve_shape=preserve_shape, preserve_dtype=preserve_dtype)
        rewired_surviving.append(updated)
        if changed:
            rewired_ids.append(_nid(updated.op_id))
            changed_set.add(updated.op_id)
    exits, pubs = _transfer_boundary_markers(tuple(old_by_id[nid.value] for nid in matched_ids), replacement_list, rewired_surviving, redirects, rep_set)
    result = _check_convexity_and_toposort(nodes, matched_set, rewired_surviving, replacement_list, old_pos, first_matched, old_preds, frozenset(changed_set))
    return result, SubgraphRewriteReceipt(rank, matched_ids, rep_ids, tuple(rewired_ids), exits, pubs), {n.op_id: n for n in result}, removed_ids


def replace_subgraph_nodes(
    nodes: Sequence[LogicalOpNode], matched_nodes: MatchedNodeSpec, replacement_nodes: Sequence[LogicalOpNode],
    output_map: OutputRedirectMap, *, rank: int = 0, preserve_shape: bool = True, preserve_dtype: bool = True,
) -> tuple[tuple[LogicalOpNode, ...], SubgraphRewriteReceipt]:
    """Replace ``matched_nodes`` with ``replacement_nodes`` and rewire all consumers."""
    result, receipt, _, _ = _replace_subgraph_core(nodes, _extract_matched_ids(matched_nodes), replacement_nodes, _normalize_redirects(output_map), rank=rank, preserve_shape=preserve_shape, preserve_dtype=preserve_dtype)
    return result, receipt


def replace_subgraph(
    graph: LogicalModelGraph, matched_nodes: MatchedNodeSpec, replacement_nodes: Sequence[LogicalOpNode],
    output_map: OutputRedirectMap, *, rank: int = 0, preserve_shape: bool = True, preserve_dtype: bool = True,
) -> LogicalModelGraph:
    """Replace a matched subgraph on ``rank`` inside a ``LogicalModelGraph``."""
    matched_ids, redirects = _extract_matched_ids(matched_nodes), _normalize_redirects(output_map)
    found, ranks, final_by_id, removed_ids = False, list[tuple[int, tuple[LogicalOpNode, ...]]](), dict[str, LogicalOpNode](), frozenset[str]()
    for entry_rank, rank_nodes in graph.nodes_by_rank:
        if entry_rank != rank:
            ranks.append((entry_rank, rank_nodes))
        else:
            found = True
            updated, _, final_by_id, removed_ids = _replace_subgraph_core(rank_nodes, matched_ids, replacement_nodes, redirects, rank=rank, preserve_shape=preserve_shape, preserve_dtype=preserve_dtype)
            ranks.append((entry_rank, updated))
    if not found:
        raise ModelingError(f"logical_graph_rank_not_found:{rank}")
    return _rewire_graph_metadata(graph, rank, tuple(ranks), redirects, removed_ids=removed_ids, available=final_by_id, preserve_shape=preserve_shape)


def _redirect_source_output(ports: OpPortContract, redirects: _Redirects, *, available: Mapping[str, LogicalOpNode] | None = None) -> Slot[PortName]:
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
    mapped = {m.port for pid in {item: True for item in producers} if (m := _redirect_ref(pid, old_port, redirects, available=available)) is not None}
    return Slot.of(next(iter(mapped))) if len(mapped) == 1 else ports.source_output


def _rewire_port_contract_core(
    ports: OpPortContract, redirects: _Redirects, *, removed_ids: frozenset[str] = frozenset(),
    available: Mapping[str, LogicalOpNode] | None = None,
    preserve_shape: bool = True, preserve_dtype: bool = True,
    node_input_producers: tuple[tuple[int, str, str], ...] = (),
) -> OpPortContract:
    port_aliases, node_aliases, node_targets = redirects
    if not port_aliases and not node_aliases and not removed_ids and available is None:
        return ports

    def _slot(slot: Slot[NodeId]) -> Slot[NodeId]:
        if not slot.present:
            return slot
        if slot.value in node_aliases:
            return Slot.of(node_aliases[slot.value])
        if slot.value.value in removed_ids:
            if slot.value in node_targets and len(node_targets[slot.value]) == 1:
                return Slot.of(node_targets[slot.value][0])
            raise ModelingError(f"unmapped_port_contract_producer_slot:{slot.value.value}")
        return slot

    def _bind(rec: PortBindingRecord) -> PortBindingRecord:
        mapped = _redirect_ref(rec.producer, rec.port, redirects, available=available)
        if mapped is not None:
            if available is not None and mapped.op_id.value in available and _resolve_output_spec(available[mapped.op_id.value], mapped.port.value) is None:
                raise ModelingError(f"subgraph_redirect_target_port_invalid:{mapped.op_id.value}:{mapped.port.value}")
            return PortBindingRecord(mapped.op_id, mapped.port)
        if rec.producer.value in removed_ids:
            raise ModelingError(f"unmapped_port_contract_input_binding:{rec.producer.value}:{rec.port.value}")
        return rec

    per_port: dict[str, set[str]] = {}
    for rec in ports.input_bindings.value_or(()):
        mapped = _redirect_ref(rec.producer, rec.port, redirects, available=available)
        if mapped is not None and mapped.port != rec.port:
            per_port.setdefault(rec.port.value, set()).add(mapped.port.value)
    op_renames = {old_p: next(iter(new_ps)) for old_p, new_ps in per_port.items() if len(new_ps) == 1}
    new_input_bindings = Slot.of(tuple({_bind(r): True for r in ports.input_bindings.value})) if ports.input_bindings.present else EMPTY_SLOT
    def _geo(g: TensorGeometry) -> TensorGeometry:
        return _redirect_geometry(g, redirects, removed_ids=removed_ids, available=available, preserve_shape=preserve_shape, preserve_dtype=preserve_dtype)

    new_tensor_inputs = tuple(_geo(g) for g in ports.tensor_inputs)
    bound_specs: dict[str, TensorSpec] = {}
    if available is not None and ports.affine_realizations:
        for _, prod_id, prod_port in node_input_producers:
            if prod_id in available and (sp := _resolve_output_spec(available[prod_id], prod_port)) is not None:
                bound_specs[prod_port] = bound_specs[_strip_prefix(prod_id, prod_port)] = sp
        for rec in new_input_bindings.value_or(()):
            if rec.producer.value in available and (sp := _resolve_output_spec(available[rec.producer.value], rec.port.value)) is not None:
                bound_specs[rec.port.value] = bound_specs[_strip_prefix(rec.producer.value, rec.port.value)] = sp
        for g in new_tensor_inputs:
            if g.producer.present and g.producer.value.value in available:
                p_port = g.producer_port.value.value if g.producer_port.present else g.port.value
                if (sp := _resolve_output_spec(available[g.producer.value.value], p_port)) is not None:
                    bound_specs[g.port.value] = bound_specs[p_port] = sp

    def _affine(real: AffinePortRealization) -> AffinePortRealization:
        upd = real
        write_spec: TensorSpec | None = None
        if upd.write_target.present:
            t = upd.write_target.value
            m = _redirect_ref(_nid(t.producer_op_id), _pname(t.producer_port_name), redirects, available=available)
            if m is not None:
                upd = replace(upd, write_target=Slot.of(AffinePortReference(m.op_id.value, m.port.value, t.version)))
            elif t.producer_op_id in removed_ids:
                raise ModelingError(f"unmapped_affine_write_target:{t.producer_op_id}:{t.producer_port_name}")
            wt = upd.write_target.value
            if available is not None and wt.producer_op_id in available:
                write_spec = _resolve_output_spec(available[wt.producer_op_id], wt.producer_port_name)
                if write_spec is None:
                    raise ModelingError(f"invalid_affine_write_target_port:{wt.producer_op_id}:{wt.producer_port_name}")
                if upd.intent in {"copy_into", "view_write"} and upd.required_dtype and upd.required_dtype != write_spec.dtype:
                    raise ModelingError(f"affine_write_target_dtype_mismatch:{wt.producer_op_id}:{write_spec.dtype}!={upd.required_dtype}")
                if upd.destination.present:
                    _validate_bit_map_against_spec(upd.destination.value, write_spec, tag="affine_destination", check_injective=True)
        if upd.operand_port and upd.operand_port in op_renames:
            new_op = op_renames[upd.operand_port]
            upd = replace(upd, operand_port="" if new_op == upd.port_name else new_op)
        src_spec = bound_specs.get(upd.operand_port or upd.port_name) or bound_specs.get(upd.port_name)
        if upd.source.present:
            if src_spec is not None:
                _validate_bit_map_against_spec(upd.source.value, src_spec, tag="affine_source")
            if upd.intent in {"copy_into", "view_write"} and upd.destination.present and upd.source.value.domain_shape != upd.destination.value.domain_shape:
                raise ModelingError(f"affine_copy_shape_mismatch:{upd.port_name}:{upd.source.value.domain_shape}!={upd.destination.value.domain_shape}")
        if upd.intent in {"copy_into", "view_write"} and src_spec is not None and write_spec is not None and src_spec.dtype != write_spec.dtype:
            raise ModelingError(f"affine_write_target_dtype_mismatch:{upd.port_name}:{src_spec.dtype}!={write_spec.dtype}")
        return upd

    ctrl = ports.control_edges
    if ctrl.present and (node_aliases or removed_ids):
        remapped_ctrl: list[ControlEdgeRecord] = []
        for edge in ctrl.value:
            if edge.predecessor in node_aliases:
                remapped_ctrl.append(ControlEdgeRecord(node_aliases[edge.predecessor], edge.kind, edge.rewritten_from if edge.rewritten_from.present else Slot.of(edge.predecessor)))
            elif edge.predecessor.value in removed_ids:
                if edge.predecessor in node_targets:
                    remapped_ctrl.extend(ControlEdgeRecord(tgt, edge.kind, edge.rewritten_from if edge.rewritten_from.present else Slot.of(edge.predecessor)) for tgt in node_targets[edge.predecessor])
                else:
                    raise ModelingError(f"unmapped_port_contract_control_edge:{edge.predecessor.value}")
            else:
                remapped_ctrl.append(edge)
        ctrl = Slot.of(tuple({item: True for item in remapped_ctrl}))
    return replace(
        ports, input_bindings=new_input_bindings, control_edges=ctrl, alias_of=_slot(ports.alias_of),
        activation_producer=_slot(ports.activation_producer), payload_producer=_slot(ports.payload_producer), topk_ids_producer=_slot(ports.topk_ids_producer),
        source_output=_redirect_source_output(ports, redirects, available=available),
        producer_link=Slot.of(_bind(ports.producer_link.value)) if ports.producer_link.present else EMPTY_SLOT,
        native_tensor_view=Slot.of(_geo(ports.native_tensor_view.value)) if ports.native_tensor_view.present else EMPTY_SLOT,
        native_tensor_views=tuple(_geo(g) for g in ports.native_tensor_views), tensor_inputs=new_tensor_inputs,
        tensor_outputs=tuple(_geo(g) for g in ports.tensor_outputs), source_views=tuple(_geo(g) for g in ports.source_views),
        input_port_versions=tuple(_geo(g) for g in ports.input_port_versions), output_port_aliases=tuple(_geo(g) for g in ports.output_port_aliases),
        affine_realizations=tuple(_affine(r) for r in ports.affine_realizations),
    )


def rewire_port_contract(
    ports: OpPortContract, output_map: OutputRedirectMap, *, removed_ids: Collection[NodeId] = (),
    available: Mapping[str, LogicalOpNode] | None = None, preserve_shape: bool = True, preserve_dtype: bool = True,
) -> OpPortContract:
    """Rewire ``OpPortContract`` bindings, controls, views, outputs, and affine realizations."""
    return _rewire_port_contract_core(ports, _normalize_redirects(output_map), removed_ids=frozenset(op_id.value for op_id in removed_ids), available=available, preserve_shape=preserve_shape, preserve_dtype=preserve_dtype)


class SubgraphRewriteSession:
    """Incremental def-use index + local convex-window SSA subgraph rewriter."""
    __slots__ = ("nodes", "by_id", "pos", "_preds", "_users")

    def __init__(self, nodes: Sequence[LogicalOpNode]) -> None:
        self.nodes, self.by_id, self.pos = list(nodes), dict[str, LogicalOpNode](), dict[str, int]()
        self._preds, self._users = dict[str, tuple[str, ...]](), dict[str, set[str]]()
        for idx, node in enumerate(self.nodes):
            self._index_node(node, idx)

    def _index_node(self, node: LogicalOpNode, idx: int) -> None:
        nid, preds = node.op_id, _node_predecessors(node)
        self.by_id[nid], self.pos[nid], self._preds[nid] = node, idx, preds
        for p in preds:
            self._users.setdefault(p, set()).add(nid)

    def users_of(self, op_id: str) -> tuple[str, ...]:
        raw = self._users.get(op_id)
        return () if not raw else (next(iter(raw)),) if len(raw) == 1 else tuple(sorted(raw, key=self.pos.__getitem__))

    def window_span(self, matched_ids: Sequence[str], replacements: Sequence[LogicalOpNode], redirect_targets: Iterable[str]) -> tuple[int, int, set[str]]:
        matched_set = frozenset(matched_ids)
        for nid in matched_ids:
            if nid not in self.pos:
                raise ModelingError(f"matched_subgraph_node_not_found:{nid}")
        for rep in replacements:
            if rep.op_id in self.pos and rep.op_id not in matched_set:
                raise ModelingError(f"replacement_node_id_collides_with_surviving:{rep.op_id}")
        lo, hi, direct = min(self.pos[nid] for nid in matched_ids), max(self.pos[nid] for nid in matched_ids), set[str]()
        for nid in matched_ids:
            for cid in self._users.get(nid) or ():
                if (cpos := self.pos.get(cid)) is not None:
                    lo, hi = min(lo, cpos), max(hi, cpos)
                    if cid not in matched_set:
                        direct.add(cid)
        for tid in redirect_targets:
            if (tpos := self.pos.get(tid)) is not None:
                lo, hi = min(lo, tpos), max(hi, tpos)
        for rep in replacements:
            for dep in _node_predecessors(rep):
                if (dpos := self.pos.get(dep)) is not None and dpos > hi:
                    hi = dpos
        return lo, hi, direct

    def splice(self, lo: int, hi: int, final_window: Sequence[LogicalOpNode]) -> None:
        old_slice = self.nodes[lo : hi + 1]
        for node in old_slice:
            nid = node.op_id
            for p in self._preds.pop(nid, ()):
                if (bucket := self._users.get(p)) is not None:
                    bucket.discard(nid)
            self.by_id.pop(nid, None)
            self.pos.pop(nid, None)
        self.nodes[lo : hi + 1] = final_window
        for offset, node in enumerate(final_window):
            self._index_node(node, lo + offset)
        if len(final_window) != len(old_slice):
            for idx in range(lo + len(final_window), len(self.nodes)):
                self.pos[self.nodes[idx].op_id] = idx

    def replace_window(self, pass_window: Sequence[LogicalOpNode], matched_nodes: MatchedNodeSpec, replacement_nodes: Sequence[LogicalOpNode], output_map: OutputRedirectMap, *, rank: int = 0, preserve_shape: bool = True, preserve_dtype: bool = True) -> tuple[tuple[LogicalOpNode, ...], SubgraphRewriteReceipt]:
        rewritten, receipt, _, _ = _replace_subgraph_core(pass_window, _extract_matched_ids(matched_nodes), replacement_nodes, _normalize_redirects(output_map), rank=rank, preserve_shape=preserve_shape, preserve_dtype=preserve_dtype, extra_available=self.by_id)
        return rewritten, receipt

    def replace_subgraph(self, matched_nodes: MatchedNodeSpec, replacement_nodes: Sequence[LogicalOpNode], output_map: OutputRedirectMap, *, rank: int = 0, preserve_shape: bool = True, preserve_dtype: bool = True) -> SubgraphRewriteReceipt:
        matched_ids, redirects = _extract_matched_ids(matched_nodes), _normalize_redirects(output_map)
        lo, hi, _ = self.window_span(tuple(n.value for n in matched_ids), replacement_nodes, (t.value for ts in redirects[2].values() for t in ts))
        rewritten, receipt, _, _ = _replace_subgraph_core(self.nodes[lo : hi + 1], matched_ids, replacement_nodes, redirects, rank=rank, preserve_shape=preserve_shape, preserve_dtype=preserve_dtype, extra_available=self.by_id)
        self.splice(lo, hi, rewritten)
        return receipt

    def result(self) -> tuple[LogicalOpNode, ...]:
        return tuple(self.nodes)


__all__ = (
    "MatchedNodeSpec", "OutputRedirectMap", "PortRef", "SubgraphRewriteReceipt", "SubgraphRewriteSession",
    "build_def_use_index", "replace_all_uses_with", "replace_subgraph", "replace_subgraph_nodes",
    "rewire_port_contract",
)
