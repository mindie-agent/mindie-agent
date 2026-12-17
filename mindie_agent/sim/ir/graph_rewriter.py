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
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from math import prod
from typing import TypeAlias, overload

from mindie_agent.sim.ir import op_enums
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
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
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
    OpQuantContract,
    PortBindingRecord,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
    OpPointwiseContract,
)
from mindie_agent.sim.ir.op_semantics import (
    ActivationScalarSpec,
    NormPointwiseSemantics,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot


class _OrderingBoundary(StrEnum):
    EVENT = "event"
    BARRIER = "barrier"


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
    checked_ports: Collection[tuple[str, str]] = (),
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
        return geometry
    # A consumer can select rows or declare a padded physical view. When
    # source and destination definitions have already matched, keep that
    # view intact. Standalone contract rewrites still check the target.
    if preserve_shape and preserve_dtype and (old_op.value, _strip_prefix(old_op.value, geometry.producer_port.value_or(geometry.port).value)) in checked_ports:
        return updated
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
    checked_ports: Collection[tuple[str, str]] = (),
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
            if (mapped is not None and 0 <= index < len(new_inputs)
                    and not (preserve_shape and preserve_dtype and (prod_str, _strip_prefix(prod_str, port_str)) in checked_ports)):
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
    new_views = tuple(_redirect_geometry(v, redirects, removed_ids=removed_ids, available=available, preserve_shape=preserve_shape, preserve_dtype=preserve_dtype, checked_ports=checked_ports) for v in node.logical_attrs.source_views) if (check_geo and node.logical_attrs.source_views) else node.logical_attrs.source_views
    new_bindings = tuple(_redirect_source_binding(b, node_aliases, node_targets, removed_ids) for b in node.source_bindings) if (node_aliases or removed_ids) else node.source_bindings
    new_ports = _rewire_port_contract_core(node.ports, redirects, removed_ids=removed_ids, available=available, preserve_shape=preserve_shape, preserve_dtype=preserve_dtype, node_input_producers=tuple(new_producers), checked_ports=checked_ports) if node.ports is not EMPTY_OP_PORT_CONTRACT else node.ports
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
        checked: frozenset[tuple[str, str]] = frozenset()
        if target_op_id in by_id:
            checked = _validate_redirect_targets(redirects, by_id, by_id, preserve_shape=preserve_shape, preserve_dtype=preserve_dtype)
        return tuple(n if _txt(n.op_id) in skip_set else _rewire_single_node(n, redirects, removed_ids=empty, available=by_id, preserve_shape=preserve_shape, preserve_dtype=preserve_dtype, checked_ports=checked)[0] for n in seq), by_id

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
) -> frozenset[tuple[str, str]]:
    checked: set[tuple[str, str]] = set()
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
            checked.add((old_op_s, _strip_prefix(old_op_s, old_port_s)))
    return frozenset(checked)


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
    checked = _validate_redirect_targets(redirects, old_by_id, available, preserve_shape=preserve_shape, preserve_dtype=preserve_dtype)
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
        updated, changed = _rewire_single_node(node, redirects, removed_ids=removed_ids, available=available, preserve_shape=preserve_shape, preserve_dtype=preserve_dtype, checked_ports=checked)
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
    checked_ports: Collection[tuple[str, str]] = (),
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
        return _redirect_geometry(g, redirects, removed_ids=removed_ids, available=available, preserve_shape=preserve_shape, preserve_dtype=preserve_dtype, checked_ports=checked_ports)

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
        # Implicit operands name their source by the formal port. Keep
        # that formal stable when a contraction changes the source name.
        operand = upd.operand_port or upd.port_name
        if operand in op_renames:
            new_op = op_renames[operand]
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


_NORM_REWRITE_DTYPES = frozenset({DTypeCode.BF16, DTypeCode.FP16})
_ATTENTION_KERNEL_KINDS = frozenset({"mla", "gqa", "paged_attention", "flash_attention", "rotary"})


@dataclass(frozen=True, slots=True)
class NormTraitsHint:
    """Pure-IR per-layer normalization/residual traits derived by frontend."""
    eps: float
    gamma_offset: float
    standalone_gemma_rmsnorm: bool
    has_sandwich_norm: bool
    fp32_residual: bool = False


@dataclass(frozen=True, slots=True)
class MlaLayerGeometryHint:
    """Layer facts for checking latent MQA fusion eligibility."""
    q_lora_rank: int
    mla_variant: str = ""


def _ir_tensor_bytes(shape: Sequence[int], dtype: DTypeCode) -> int:
    return (prod(shape) * _dtype_bits(dtype) + 7) // 8 if shape else 0


def _norm_pw(eps: float, width: int, *, gamma_offset: float, has_weight: bool) -> OpPointwiseContract:
    return OpPointwiseContract(norm_type=Slot.of("rmsnorm"), norm_eps=Slot.of(eps), norm_weight_offset=Slot.of(gamma_offset), norm_has_weight=Slot.of(has_weight), norm_has_bias=Slot.of(False), hidden_size=Slot.of(width), reduction_width=Slot.of(width))


def _norm_semantics(node: LogicalOpNode) -> NormPointwiseSemantics | None:
    return node.semantics.value if (node.semantics.present and isinstance(node.semantics.value, NormPointwiseSemantics)) else None


def _make_gamma_shift_node(
    anchor: LogicalOpNode, width: int, dt: DTypeCode, gamma_source: DeclarationSource,
) -> LogicalOpNode:
    num_fmt = Slot.of(op_enums.parse_numeric_format(dt.value))
    return LogicalOpNode(
        op_id=f"{anchor.op_id}.gamma_shift",
        semantic_kind="elementwise", layer_idx=anchor.layer_idx, role=anchor.role,
        logical_inputs=(), logical_outputs=(TensorSpec("gamma", (width,), dt, _ir_tensor_bytes((width,), dt)),),
        data_deps=(), control_deps=(), quant_role="vector", stage=anchor.stage,
        requests=anchor.requests, stream=anchor.stream, capture=anchor.capture,
        capture_intent=anchor.capture_intent, ports=EMPTY_OP_PORT_CONTRACT,
        quant=OpQuantContract(input_format=num_fmt, output_format=num_fmt, weight_offset=Slot.of(1.0)),
        execution=OpExecutionContract(lowering=OpLoweringContract(semantic_family=Slot.of(OpFamilyId("elementwise")), native_source=Slot.of(gamma_source))),
    )


def _capture_compatible(a: LogicalOpNode, b: LogicalOpNode) -> bool:
    if a.capture_intent != b.capture_intent or a.capture.present != b.capture.present:
        return False
    if not a.capture.present:
        return True
    first, second = a.capture.value, b.capture.value
    # Layer labels may differ in a cross-layer residual. All placement,
    # replay, synchronization, generation and bucket facts must agree.
    return first == second or replace(first, layer=second.layer) == second


def _isolated_pair(session: SubgraphRewriteSession, first: LogicalOpNode, second: LogicalOpNode) -> bool:
    """Reject a candidate before replacing any node if its boundaries cannot be preserved."""
    if (first.stage != second.stage or first.role != second.role or first.stream != second.stream
            or first.requests != second.requests or not _capture_compatible(first, second)
            or session.pos[first.op_id] >= session.pos[second.op_id]):
        return False
    for member in (first, second):
        if (member.control_deps or member.ports.control_edges.value_or(()) or member.cross_stream_events
                or member.source_boundary or member.source_bindings or member.state_aliases or member.state_transactions
                or member.ports.alias_of.present or member.ports.output_port_aliases or member.ports.affine_realizations
                or member.is_component_exit or member.ports.component_exit.value_or(False)
                or member.published_call_output_port.present or member.ports.published_call_output.present
                or member.execution.lowering.structure_subgraphs or member.contraction_members):
            return False
        for user_id in session.users_of(member.op_id):
            user = session.by_id[user_id]
            if (user.ports.alias_of == Slot.of(NodeId(member.op_id)) or any(
                r.write_target.present and r.write_target.value.producer_op_id == member.op_id
                for r in user.ports.affine_realizations
            )):
                return False
            if (member.op_id in user.control_deps or any(
                edge.predecessor.value == member.op_id for edge in user.ports.control_edges.value_or(())
            )):
                return False
            if user_id != second.op_id and session.pos[user_id] < session.pos[second.op_id]:
                return False
    return not any(
        n.cross_stream_events or n.semantic_kind in {_OrderingBoundary.EVENT, _OrderingBoundary.BARRIER}
        or n.state_transactions or n.state_aliases
        for n in session.nodes[session.pos[first.op_id] + 1:session.pos[second.op_id]]
    )


def _ref(node: LogicalOpNode, port: str) -> PortRef:
    return PortRef(NodeId(node.op_id), PortName(port))


def _has_int4_quantize(work: Sequence[LogicalOpNode]) -> bool:
    return any(n.semantic_kind == "quantize" and n.logical_outputs and n.logical_outputs[0].dtype in {DTypeCode.INT4, DTypeCode.FP4_E2M1} for n in work)


def _feeds_msa_packed_qkv(q: LogicalOpNode, users: Mapping[str, list[str]], by_id: Mapping[str, LogicalOpNode]) -> bool:
    return q.op_id in users and any(any(p.port.value == "index_query" for p in by_id[u].ports.packed_projection_slices) for u in users[q.op_id] if u in by_id)


def _is_sp_pre_ffn_dep(dep_id: str, by_id: Mapping[str, LogicalOpNode]) -> bool:
    src = by_id.get(dep_id)
    if src is None:
        return False
    if src.execution.lowering.structure_block == Slot.of("ffn") and src.sharding.sequence_parallel.present:
        return True
    if src.semantic_kind == "view" and len(src.data_deps) == 1:
        parent = by_id.get(src.data_deps[0])
        return parent is not None and parent.execution.lowering.structure_block == Slot.of("ffn") and parent.sharding.sequence_parallel.present
    return False


def _apply_norm_quant_fusion(
    work: list[LogicalOpNode], fuse_q: Mapping[str, str],
    traits_of: Callable[[LogicalOpNode], NormTraitsHint | None],
    gamma_source: DeclarationSource, mx_scale_fmt: Slot[op_enums.ScaleFormat], *, include_residual: bool,
) -> list[LogicalOpNode]:
    session = SubgraphRewriteSession(work)
    for norm_id, quant_id in fuse_q.items():
        norm, quant = session.by_id[norm_id], session.by_id[quant_id]
        if not _isolated_pair(session, norm, quant) or len(quant.logical_outputs) != 2:
            continue
        if len(norm.logical_outputs) != (2 if include_residual else 1):
            continue
        if tuple((p, name) for _, p, name in quant.input_producers) != ((norm_id, norm.logical_outputs[0].name),):
            continue
        external = [session.by_id[uid] for uid in session.users_of(norm_id) if uid != quant_id]
        if external and (not include_residual or not all(_reads_only_residual(n, norm_id) for n in external)):
            continue
        payload, scale = quant.logical_outputs
        width, src_dt = norm.logical_outputs[0].shape[-1], norm.logical_outputs[0].dtype
        is_mx = scale.dtype == DTypeCode.FP8_E8M0 or quant.quant.activation_scale_format == mx_scale_fmt
        prefix = "AddRmsNormDynamic" if include_residual else "RmsNormDynamic"
        native_name = f"{prefix}MxQuant" if is_mx else f"{prefix}Quant"
        tr = traits_of(norm)
        eps = tr.eps if tr is not None else norm.execution.pointwise.norm_eps.value_or(1e-6)
        gamma_dt = norm.quant.norm_weight_dtype.value_or(src_dt)
        deps, inputs, producers = norm.data_deps, norm.logical_inputs, norm.input_producers
        before: tuple[LogicalOpNode, ...] = ()
        if norm.execution.pointwise.norm_weight_offset == Slot.of(1.0) and not any(
            producer in session.by_id and session.by_id[producer].execution.lowering.native_source == Slot.of(gamma_source)
            for producer in deps
        ):
            shift = _make_gamma_shift_node(norm, width, gamma_dt, gamma_source)
            before = (shift,)
            deps = (*deps, shift.op_id)
            producers = (*producers, (len(inputs), shift.op_id, "gamma"))
            inputs = (*inputs, shift.logical_outputs[0])
        fused_q = replace(quant.quant, source_dtype=Slot.of(src_dt), input_dtype=Slot.of(src_dt), norm_weight_dtype=Slot.of(gamma_dt))
        low = replace(norm.execution.lowering, native_kind=Slot.of(SymbolName(native_name)))
        sem = NormPointwiseSemantics(
            "add_rmsnorm" if include_residual else "rmsnorm", Slot.of(eps), 0.0, True, False,
            "pre_add_emit_both" if include_residual else "none", "none", EMPTY_SLOT, ActivationScalarSpec("none"), EMPTY_SLOT,
        )
        outputs = (payload, scale, *norm.logical_outputs[1:])
        geometry = tuple(
            TensorGeometry(PortName(out.name), Slot.of(out.dtype), Slot.of(out.shape)) for out in outputs
        )
        fused = replace(
            norm, semantic_kind="add_rmsnorm_quant" if include_residual else "rmsnorm_quant",
            data_deps=deps, logical_inputs=inputs, input_producers=producers, logical_outputs=outputs,
            quant=fused_q, semantics=Slot.of(sem),
            logical_attrs=replace(norm.logical_attrs, native_kind=low.native_kind, norm_weight_offset=Slot.of(0.0)),
            ports=replace(norm.ports, primary_output=Slot.of(PortName(payload.name)), tensor_outputs=geometry),
            execution=replace(norm.execution, lowering=low, pointwise=_norm_pw(eps, width, gamma_offset=0.0, has_weight=True)),
        )
        redirects = {_ref(quant, out.name): _ref(fused, out.name) for out in quant.logical_outputs}
        if include_residual:
            redirects[_ref(norm, "residual")] = _ref(fused, "residual")
        session.replace_subgraph((norm, quant), (*before, fused), redirects)
    return session.nodes


def _reads_only_residual(node: LogicalOpNode, norm_id: str) -> bool:
    ports = [p for _, src, p in node.input_producers if src == norm_id]
    ports.extend(b.port.value for b in node.ports.input_bindings.value_or(()) if b.producer.value == norm_id)
    contract = node.ports
    views = (
        *node.logical_attrs.source_views, *contract.tensor_inputs, *contract.source_views, *contract.input_port_versions,
        *contract.native_tensor_views, *contract.native_tensor_view.entries,
    )
    ports.extend(g.producer_port.value.value if g.producer_port.present else "" for g in views if g.producer == Slot.of(NodeId(norm_id)))
    return bool(ports) and all(port == "residual" for port in ports)


def _fuse_add_rmsnorm_quant_ir(
    work: list[LogicalOpNode], traits_of: Callable[[LogicalOpNode], NormTraitsHint | None], *,
    gamma_source: DeclarationSource, static_quant_symbol: Slot[SymbolName],
) -> list[LogicalOpNode]:
    if _has_int4_quantize(work):
        return work
    by_id, users = {n.op_id: n for n in work}, dict[str, list[str]]()
    for n in work:
        for dep in (*n.data_deps, *n.control_deps):
            users.setdefault(dep, []).append(n.op_id)
    fuse_q: dict[str, str] = {}
    mx_scale_fmt = Slot.of(op_enums.parse_scale_format(DTypeCode.FP8_E8M0.value))
    for q in work:
        if q.semantic_kind != "quantize" or q.source_boundary or q.control_deps or len(q.data_deps) != 1 or q.execution.lowering.native_kind == static_quant_symbol or len(q.logical_outputs) < 2 or q.logical_outputs[0].dtype in {DTypeCode.INT4, DTypeCode.FP4_E2M1}:
            continue
        norm = by_id.get(q.data_deps[0])
        if (norm is None or norm.semantic_kind != "add_rmsnorm" or norm.source_boundary or norm.execution.lowering.native_implementation.present
                or not norm.logical_outputs or len(norm.logical_outputs[0].shape) != 2 or norm.logical_outputs[0].dtype not in _NORM_REWRITE_DTYPES
                or norm.logical_outputs[0].shape != q.logical_outputs[0].shape or norm.stage != q.stage or norm.stream != q.stream
                or not _capture_compatible(norm, q) or norm.op_id in fuse_q or not any(s.name == "residual" for s in norm.logical_outputs)):
            continue
        tr = traits_of(norm)
        offset = tr.gamma_offset if tr is not None else norm.execution.pointwise.norm_weight_offset.value_or(0.0)
        is_mx = q.logical_outputs[1].dtype == DTypeCode.FP8_E8M0 or q.quant.activation_scale_format == mx_scale_fmt
        if q.logical_outputs[0].dtype == DTypeCode.FP8_E4M3 and (not is_mx or (q.quant.activation_group_size.value_or(0) > 0 and offset == 0.0)):
            continue
        if offset not in {0.0, 1.0} or (offset != 0.0 and (_feeds_msa_packed_qkv(q, users, by_id) or any(_is_sp_pre_ffn_dep(d, by_id) for d in norm.data_deps))):
            continue
        fuse_q[norm.op_id] = q.op_id
    return _apply_norm_quant_fusion(work, fuse_q, traits_of, gamma_source, mx_scale_fmt, include_residual=True) if fuse_q else work


def _fuse_rmsnorm_dynamic_quant_ir(
    work: list[LogicalOpNode], traits_of: Callable[[LogicalOpNode], NormTraitsHint | None], *,
    hidden_size: int, has_gated_ring: bool, mla_layers: Mapping[int, MlaLayerGeometryHint],
    gamma_source: DeclarationSource, static_quant_symbol: Slot[SymbolName],
) -> list[LogicalOpNode]:
    if _has_int4_quantize(work):
        return work
    pos, by_id, users = {n.op_id: idx for idx, n in enumerate(work)}, {n.op_id: n for n in work}, dict[str, list[str]]()
    last_attn_pos: dict[tuple[int, int], int] = {}
    for idx, n in enumerate(work):
        for dep in (*n.data_deps, *n.control_deps):
            users.setdefault(dep, []).append(n.op_id)
        if n.semantic_kind in _ATTENTION_KERNEL_KINDS:
            lk = (n.stage, n.layer_idx)
            last_attn_pos[lk] = max(last_attn_pos[lk], idx) if lk in last_attn_pos else idx
    mx_scale_fmt, inpl_rot_sym = Slot.of(op_enums.parse_scale_format(DTypeCode.FP8_E8M0.value)), Slot.of(SymbolName("InplacePartialRotaryMul"))
    inpl_rot_counts, inverse_rot_layers = dict[tuple[int, int], int](), set[tuple[int, int]]()
    for n in work:
        if n.execution.lowering.native_kind == inpl_rot_sym:
            lk = (n.stage, n.layer_idx)
            inpl_rot_counts[lk] = (prev if (prev := inpl_rot_counts.get(lk)) is not None else 0) + 1
            if n.execution.attention.inverse == Slot.of(True):
                inverse_rot_layers.add(lk)
    opaque_layers = frozenset(inverse_rot_layers) | frozenset(k for k, cnt in inpl_rot_counts.items() if cnt >= 3)
    fuse_q: dict[str, str] = {}
    for q in work:
        if q.semantic_kind != "quantize" or q.source_boundary or q.control_deps or len(q.data_deps) != 1 or q.execution.lowering.native_kind == static_quant_symbol or len(q.logical_outputs) < 2:
            continue
        q_dt = q.logical_outputs[0].dtype
        is_mx = q_dt == DTypeCode.FP8_E4M3 and (q.logical_outputs[1].dtype == DTypeCode.FP8_E8M0 or q.quant.activation_scale_format == mx_scale_fmt)
        if q_dt != DTypeCode.INT8 and not is_mx:
            continue
        norm = by_id.get(q.data_deps[0])
        if (norm is None or norm.semantic_kind != "rmsnorm" or norm.source_boundary or norm.execution.lowering.native_implementation.present
                or not norm.logical_outputs or len(norm.logical_outputs[0].shape) != 2 or norm.logical_outputs[0].dtype not in _NORM_REWRITE_DTYPES
                or norm.logical_outputs[0].shape != q.logical_outputs[0].shape or norm.stage != q.stage or norm.stream != q.stream
                or not _capture_compatible(norm, q) or norm.op_id in fuse_q or not norm.execution.pointwise.norm_has_weight.value_or(True)
                or norm.execution.pointwise.hc_mult.present or users.get(norm.op_id) != [q.op_id]):
            continue
        lkey = (q.stage, q.layer_idx)
        attn_end = pos_val if (pos_val := last_attn_pos.get(lkey)) is not None else -1
        in_attn = q.execution.lowering.structure_block == Slot.of("attention") or norm.execution.lowering.structure_block == Slot.of("attention") or pos[norm.op_id] < attn_end
        if is_mx and lkey in opaque_layers and in_attn:
            continue
        if q_dt == DTypeCode.INT8:
            q_users: Sequence[str] = qu if (qu := users.get(q.op_id)) is not None else ()
            q_dst, width = (by_id.get(q_users[0]) if len(q_users) == 1 else None), norm.logical_outputs[0].shape[1]
            hint = mla_layers.get(norm.layer_idx) if norm.role != "draft" else None
            is_lat = width != hidden_size and q_dst is not None and q_dst.semantic_kind == "gemm" and bool(q_dst.logical_outputs) and q_dst.logical_outputs[0].shape[-1] == hidden_size
            is_mqa_q = hint is not None and not has_gated_ring and hint.mla_variant == "latent_mqa" and hint.q_lora_rank > 0 and width == hint.q_lora_rank and q_dst is not None and q_dst.semantic_kind == "gemm"
            if not (is_lat or is_mqa_q):
                continue
        tr = traits_of(norm)
        offset = tr.gamma_offset if tr is not None else norm.execution.pointwise.norm_weight_offset.value_or(0.0)
        if offset != 0.0 and not (is_mx and offset == 1.0 and not _feeds_msa_packed_qkv(q, users, by_id)):
            continue
        fuse_q[norm.op_id] = q.op_id
    return _apply_norm_quant_fusion(work, fuse_q, traits_of, gamma_source, mx_scale_fmt, include_residual=False) if fuse_q else work


def _fuse_add_rmsnorm_ir(
    work: list[LogicalOpNode], traits_of: Callable[[LogicalOpNode], NormTraitsHint | None],
    gamma_source: DeclarationSource, unit_native_source_class: Slot[op_enums.RmsNormSourceClass],
) -> list[LogicalOpNode]:
    session = SubgraphRewriteSession(work)
    for candidate in work:
        if candidate.semantic_kind != "rmsnorm":
            continue
        norm = session.by_id[candidate.op_id]
        low, pw = norm.execution.lowering, norm.execution.pointwise
        sem, traits = _norm_semantics(norm), traits_of(norm)
        if ((traits is not None and (traits.standalone_gemma_rmsnorm or traits.has_sandwich_norm))
                or (low.native_implementation.present and low.rms_norm_source_class != unit_native_source_class)
                or len(norm.logical_outputs) != 1 or len(norm.logical_outputs[0].shape) != 2
                or not pw.norm_has_weight.value_or(True) or pw.hc_mult.present
                or sem is None or sem.op_kind != "rmsnorm" or not norm.data_deps):
            continue
        add = session.by_id.get(norm.data_deps[0])
        if (add is None or add.semantic_kind != "add" or add.execution.moe.ffn_role.present
                or len(add.data_deps) != 2 or len(add.logical_inputs) != 2 or len(add.logical_outputs) != 1
                or len(add.input_producers) != 2 or not _isolated_pair(session, add, norm)):
            continue
        src, out = add.logical_outputs[0], norm.logical_outputs[0]
        if (src.shape != out.shape or src.dtype != out.dtype or any(t.shape != src.shape for t in add.logical_inputs)
                or not norm.input_producers or norm.input_producers[0] != (0, add.op_id, src.name)):
            continue
        add_traits = traits_of(add)
        if add_traits is not None and add_traits.has_sandwich_norm:
            continue
        gamma = tuple(session.by_id[d] for d in norm.data_deps[1:] if d in session.by_id)
        if (len(gamma) != len(norm.data_deps) - 1 or len(gamma) > 1
                or any(g.execution.lowering.native_source != Slot.of(gamma_source) for g in gamma)):
            continue
        before: tuple[LogicalOpNode, ...] = ()
        if not gamma and sem.gamma_offset == 1.0:
            gamma = before = (_make_gamma_shift_node(norm, out.shape[-1], norm.quant.norm_weight_dtype.value_or(out.dtype), gamma_source),)
        # A standalone unit-offset kernel becomes an ordinary residual norm
        # consuming an explicit shifted weight when the add is contracted.
        if low.rms_norm_source_class == unit_native_source_class:
            low = replace(low, native_implementation=EMPTY_SLOT, native_kind=EMPTY_SLOT, rms_norm_source_class=EMPTY_SLOT)
        if gamma:
            low = replace(low, native_kind=Slot.of(SymbolName("AddRmsNorm")))
        offset = 0.0 if gamma else sem.gamma_offset
        residual = replace(src, name="residual")
        semantic = replace(sem, op_kind="add_rmsnorm", residual_order="pre_add_emit_both", gamma_offset=offset)
        ports = replace(
            norm.ports, input_bindings=add.ports.input_bindings,
            tensor_inputs=tuple(replace(g, port=PortName("x" if i == 0 else "residual")) for i, g in enumerate(add.ports.tensor_inputs)),
            tensor_outputs=(*norm.ports.tensor_outputs, TensorGeometry(PortName("residual"), Slot.of(src.dtype), Slot.of(src.shape))),
        )
        fused = replace(
            norm, semantic_kind="add_rmsnorm", data_deps=(*add.data_deps, *(g.op_id for g in gamma)),
            logical_inputs=(*add.logical_inputs, *(g.logical_outputs[0] for g in gamma)),
            input_producers=(*add.input_producers, *((2, g.op_id, g.logical_outputs[0].name) for g in gamma)),
            logical_outputs=(out, residual), semantics=Slot.of(semantic), ports=ports,
            logical_attrs=replace(norm.logical_attrs, native_kind=low.native_kind, norm_weight_offset=Slot.of(offset)),
            execution=replace(norm.execution, lowering=low, pointwise=replace(pw, norm_weight_offset=Slot.of(offset))),
        )
        session.replace_subgraph((add, norm), (*before, fused), {
            _ref(add, src.name): _ref(fused, residual.name),
            _ref(norm, out.name): _ref(fused, out.name),
        })
    return session.nodes


def canonicalize_norm_residual_graph_ir(
    nodes: Sequence[LogicalOpNode], *, traits_of: Callable[[LogicalOpNode], NormTraitsHint | None],
    hidden_size: int, has_gated_ring: bool,
    mla_layers: Mapping[int, MlaLayerGeometryHint],
    allow_norm_quant_fusion: bool, gamma_source: DeclarationSource,
    unit_native_source_class: Slot[op_enums.RmsNormSourceClass], static_quant_symbol: Slot[SymbolName],
) -> tuple[LogicalOpNode, ...]:
    """Contract convex norm patterns before boundary binding and conservation admission."""
    work = _fuse_add_rmsnorm_ir(list(nodes), traits_of, gamma_source, unit_native_source_class)
    if allow_norm_quant_fusion:
        work = _fuse_add_rmsnorm_quant_ir(work, traits_of, gamma_source=gamma_source, static_quant_symbol=static_quant_symbol)
        work = _fuse_rmsnorm_dynamic_quant_ir(work, traits_of, hidden_size=hidden_size, has_gated_ring=has_gated_ring, mla_layers=mla_layers, gamma_source=gamma_source, static_quant_symbol=static_quant_symbol)
    return tuple(work)


__all__ = (
    "MatchedNodeSpec", "MlaLayerGeometryHint", "NormTraitsHint",
    "OutputRedirectMap", "PortRef", "SubgraphRewriteReceipt", "SubgraphRewriteSession",
    "build_def_use_index",
    "canonicalize_norm_residual_graph_ir", "replace_all_uses_with",
    "replace_subgraph", "replace_subgraph_nodes", "rewire_port_contract",
)
