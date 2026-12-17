# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed SSA fusion ownership, subgraph closure, and rewriting helpers."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import replace
from typing import TypeVar, get_args

from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, domain_id_text, parse_dtype_code
from mindie_agent.sim.ir.domain_types import (
    CommunicatorId,
    NodeId,
    OpFamilyId,
    PortName,
    SymbolName,
)
from mindie_agent.sim.ir.graph_rewriter import (
    OutputRedirectMap,
    PortRef,
    SubgraphRewriteSession,
    rewire_port_contract,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    ControlEdgeRecord,
    OpPortContract,
    OpShardingContract,
    PhysicalCaptureDeclaration,
    PortBindingRecord,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    FusionBoundaryDeclaration,
    FusionOriginScope,
    StructureMembership,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError

from .values.iteration_work import iteration_resource_work as iteration_resource_work

_COLLECTIVE_FAMILIES = frozenset({
    "allgather", "reduce_scatter", "allreduce", "alltoall", "alltoallv", "all_to_all", "all_to_allv",
    "broadcast", "gather", "scatter", "send", "recv", "sendrecv", "send_recv", "allgatherv",
    "tp_allreduce", "tp_all_reduce", "tp_allgather", "tp_reduce_scatter", "sp_allgather",
    "sp_reduce_scatter", "p2p", "p2p_send_recv", "pp_p2p", "collective", "collectives",
    "custom_collective", "allgather_matmul", "all_gather_matmul", "matmul_reduce_scatter",
    "kv_offload_exchange", "moe_dispatch", "moe_combine", "mc2", "mc2_combine", "mc2_transport",
    "mc2_protocol", "cache_transfer",
})
_ADD_SYMBOL = Slot.of(SymbolName("Add"))
_EMPTY_CAPTURE = PhysicalCaptureDeclaration()
_KERNEL_FAMILY_TOKENS: tuple[op_enums.KernelFamily, ...] = get_args(op_enums.KernelFamily)
_SAFE_KERNEL_FAMILIES: frozenset[str] = frozenset(_KERNEL_FAMILY_TOKENS)
_PAIR_RANK = 2
_MATRIX_PAYLOAD_RANK = 3
_MATRIX_PAYLOAD_FAMILIES = frozenset({
    "gemm", "grouped_gemm", "matmul", "linear", "projection", "qkv_projection", "output_projection",
    "gate_up_projection", "down_projection", "lm_head", "logits", "quant_matmul",
    "allgather_matmul", "all_gather_matmul", "matmul_reduce_scatter",
})
_K = TypeVar("_K")
_V = TypeVar("_V")
_D = TypeVar("_D")


def lookup_or(table: Mapping[_K, _V], key: _K, default: _D) -> _V | _D:
    """Return ``table[key]`` when present or explicit ``default`` otherwise."""
    if key in table:
        return table[key]
    return default


def _ssa_role(phase: str) -> LogicalRole:
    match phase:
        case "prefill" | "decode" | "mixed" | "denoise" | "text_encode" | "vae_decode" | "vision_encode" | "draft" | "verify":
            return phase
        case "primitive":
            return "decode"
        case "draft_prefill":
            return "draft"
        case "denoise_step":
            return "denoise"
        case _:
            raise ModelingError(f"unsupported_ssa_logical_role:{phase}")


def node_primary_shape(node: LogicalOpNode) -> tuple[int, ...]:
    """Derive a node's primary logical tensor shape strictly from SSA contracts."""
    if node.logical_outputs and node.logical_outputs[0].shape:
        return node.logical_outputs[0].shape
    if node.ports.tensor_outputs and node.ports.tensor_outputs[0].shape.present:
        return node.ports.tensor_outputs[0].shape.value
    if node.ports.output_layout.present and node.ports.output_layout.value.shape.present:
        return node.ports.output_layout.value.shape.value
    if node.ports.output_shape.present:
        return node.ports.output_shape.value
    if node.logical_inputs and node.logical_inputs[0].shape:
        return node.logical_inputs[0].shape
    if node.ports.tensor_inputs and node.ports.tensor_inputs[0].shape.present:
        return node.ports.tensor_inputs[0].shape.value
    return node.ports.input_shape.value_or(())


def node_matrix_shape(node: LogicalOpNode) -> tuple[int, ...]:
    """Derive ``(M, N, K)`` strictly from typed matrix execution and SSA ports."""
    matrix = node.execution.matrix
    if matrix.present and matrix.value.matrix_shape.present:
        return matrix.value.matrix_shape.value
    if node.logical_attrs.matrix_geometry.present:
        geo = node.logical_attrs.matrix_geometry.value
        return (geo.m, geo.n, geo.k)
    out_shape = node_primary_shape(node)
    in_shape = (
        node.logical_inputs[0].shape if node.logical_inputs and node.logical_inputs[0].shape
        else node.ports.tensor_inputs[0].shape.value_or(()) if node.ports.tensor_inputs
        else node.ports.input_shape.value_or(())
    )
    if len(out_shape) == _PAIR_RANK and len(in_shape) >= _PAIR_RANK:
        return (out_shape[0], out_shape[1], in_shape[-1])
    return ()


def node_payload_shape(node: LogicalOpNode) -> tuple[int, ...]:
    """Keep the SSA tensor rank unless a matrix program requires M/N/K."""
    if node.semantic_kind in _MATRIX_PAYLOAD_FAMILIES and not node.execution.moe.megamoe_geometry.present:
        matrix = node_matrix_shape(node)
        if len(matrix) == _MATRIX_PAYLOAD_RANK:
            return matrix
    return node_primary_shape(node)


def node_primary_dtype(node: LogicalOpNode) -> DTypeCode:
    """Resolve a node's primary output dtype code."""
    if node.logical_outputs:
        return node.logical_outputs[0].dtype
    if node.quant.output_dtype.present:
        return node.quant.output_dtype.value
    if node.quant.output_format.present:
        return parse_dtype_code(node.quant.output_format.value)
    return node.logical_inputs[0].dtype if node.logical_inputs else DTypeCode.BF16


def node_output_spec(node: LogicalOpNode, port: str = "") -> TensorSpec | None:
    """Resolve a named or primary output ``TensorSpec`` on ``node``."""
    if not node.logical_outputs:
        return None
    if not port:
        return node.logical_outputs[0]
    prefix = f"{node.op_id}."
    short = port[len(prefix):] if port.startswith(prefix) else port
    for candidate in (port, short, f"{node.op_id}.{short}"):
        for spec in node.logical_outputs:
            if spec.name == candidate:
                return spec
    return None


def node_users_map(nodes: Sequence[LogicalOpNode]) -> defaultdict[str, list[str]]:
    """Build deterministic producer -> data-consumer op_id adjacency (excludes control edges)."""
    users: defaultdict[str, list[str]] = defaultdict(list)
    node_ids = {node.op_id for node in nodes}
    for node in nodes:
        for pid in dict.fromkeys((*node.data_deps, *(p for _, p, _ in node.input_producers), *(r.producer.value for r in node.ports.input_bindings.value_or(()))), False):
            if pid in node_ids:
                users[pid].append(node.op_id)
    return users


def is_residual_add_node(node: LogicalOpNode) -> bool:
    """Return True iff ``node`` is a binary residual elementwise Add."""
    return node.semantic_kind == "elementwise" and node.execution.lowering.native_kind == _ADD_SYMBOL and len(node.data_deps) == _PAIR_RANK and node.layer_idx >= 0


def is_sandwich_residual_node(node: LogicalOpNode) -> bool:
    """Return True iff ``node`` is a sandwich-norm exposed residual Add."""
    return node.semantic_kind == "add" and node.execution.lowering.structure_role == Slot.of("residual")


def node_has_collective(node: LogicalOpNode) -> bool:
    """Return True iff ``node`` carries collective or inter-rank link transport."""
    return node.semantic_kind in _COLLECTIVE_FAMILIES or node.sharding.collective.present or node.sharding.peer_traffic.present


def node_capture(node: LogicalOpNode) -> PhysicalCaptureDeclaration:
    """Return the node's capture declaration with its owning layer defaulted."""
    capture = node.capture.value_or(_EMPTY_CAPTURE)
    return capture if capture.layer.present else replace(capture, layer=Slot.of(node.layer_idx))


def rewire_execution_producers_logical(
    node: LogicalOpNode, aliases: Mapping[str, str], port_renames: Mapping[tuple[str, str], str] | None = None,
) -> LogicalOpNode:
    """Redirect non-port execution producer references (operands & active mask)."""
    if not aliases:
        return node
    execution, changed = node.execution, False
    if execution.operands.present:
        old = execution.operands.value

        def _slot(slot: Slot[NodeId]) -> Slot[NodeId]:
            return Slot.of(NodeId(aliases[slot.value.value])) if slot.present and slot.value.value in aliases else slot

        act_scale, grp_list, inv_idx = _slot(old.activation_scale_producer), _slot(old.group_list_producer), _slot(old.inverse_index_producer)
        read_bytes = old.operand_read_bytes
        if port_renames and read_bytes.present and isinstance(read_bytes.value, tuple):
            named, renamed = {entry.port: entry for entry in read_bytes.value}, False
            for (member, old_port), new_port in port_renames.items():
                dest = PortName(new_port)
                for candidate in (PortName(member), PortName(old_port)):
                    if (entry := named.pop(candidate, None)) is not None:
                        named.setdefault(dest, replace(entry, port=dest))
                        renamed = True
            if renamed:
                read_bytes = Slot.of(tuple(named.values()))
        if act_scale is not old.activation_scale_producer or grp_list is not old.group_list_producer or inv_idx is not old.inverse_index_producer or read_bytes is not old.operand_read_bytes:
            execution = replace(execution, operands=Slot.of(replace(
                old, activation_scale_producer=act_scale, group_list_producer=grp_list,
                inverse_index_producer=inv_idx, operand_read_bytes=read_bytes,
            )))
            changed = True
    mask_prod = execution.moe.mc2_active_mask_producer
    if mask_prod.present and mask_prod.value.value in aliases:
        execution = replace(execution, moe=replace(execution.moe, mc2_active_mask_producer=Slot.of(NodeId(aliases[mask_prod.value.value]))))
        changed = True
    return replace(node, execution=execution) if changed else node


def _sync_redirected_port_bindings(
    old_node: LogicalOpNode, passed_node: LogicalOpNode, new_node: LogicalOpNode, available: Mapping[str, LogicalOpNode],
) -> LogicalOpNode:
    ports, changed = new_node.ports, False
    if new_node.input_producers != old_node.input_producers:
        old_set, existing = set(old_node.input_producers), list(ports.input_bindings.value_or(()))
        for entry in new_node.input_producers:
            if entry in old_set or (prod := available.get(entry[1])) is None:
                continue
            primary = prod.logical_outputs[0].name if prod.logical_outputs else "output"
            if len(prod.logical_outputs) > 1 or entry[2] != primary:
                rec = PortBindingRecord(NodeId(entry[1]), PortName(entry[2]))
                if rec not in existing:
                    existing.append(rec)
                    changed = True
        if changed:
            ports = replace(ports, input_bindings=Slot.of(tuple(existing)))
    if old_node.ports.tensor_inputs and len(old_node.ports.tensor_inputs) == len(ports.tensor_inputs) == len(passed_node.ports.tensor_inputs):
        restored = tuple(
            replace(ng, shape=og.shape if og.shape.present else ng.shape, dtype=og.dtype if og.dtype.present else ng.dtype)
            if og != pg and ng.producer != og.producer else ng
            for og, pg, ng in zip(old_node.ports.tensor_inputs, passed_node.ports.tensor_inputs, ports.tensor_inputs, strict=True)
        )
        if restored != ports.tensor_inputs:
            ports, changed = replace(ports, tensor_inputs=restored), True
    return replace(new_node, ports=ports) if changed else new_node


def _canonicalize_matched_output_bindings(
    node: LogicalOpNode, primary_non_output: Mapping[str, PortName], port_only_ports: Mapping[str, tuple[str, ...]],
) -> LogicalOpNode:
    if not primary_non_output and not port_only_ports:
        return node
    ports, attrs, changed, legacy_out = node.ports, node.logical_attrs, False, Slot.of(PortName("output"))
    if primary_non_output and ports.input_bindings.present:
        recs = tuple(
            PortBindingRecord(r.producer, primary_non_output[r.producer.value])
            if r.producer.value in primary_non_output and r.port.value == "output" else r
            for r in ports.input_bindings.value
        )
        if recs != ports.input_bindings.value:
            ports, changed = replace(ports, input_bindings=Slot.of(recs)), True

    def _fix_geo(g: TensorGeometry) -> TensorGeometry:
        if not g.producer.present:
            return g
        pid = g.producer.value.value
        if pid in port_only_ports:
            pnames = port_only_ports[pid]
            if not g.producer_port.present:
                return replace(g, producer_port=Slot.of(PortName(g.port.value if g.port.value in pnames else pnames[0])))
            if g.producer_port.value.value not in pnames and f"{pid}.{g.producer_port.value.value}" not in pnames:
                return replace(g, producer_port=Slot.of(PortName(pnames[0])))
        if g.producer_port.present and pid in primary_non_output and g.producer_port == legacy_out:
            return replace(g, producer_port=Slot.of(primary_non_output[pid]))
        return g

    def _fix_tuple(geos: tuple[TensorGeometry, ...]) -> tuple[TensorGeometry, ...]:
        return tuple(_fix_geo(g) for g in geos) if geos else geos

    new_ports = replace(
        ports, tensor_inputs=_fix_tuple(ports.tensor_inputs), source_views=_fix_tuple(ports.source_views),
        native_tensor_views=_fix_tuple(ports.native_tensor_views), input_port_versions=_fix_tuple(ports.input_port_versions),
        tensor_outputs=_fix_tuple(ports.tensor_outputs), output_port_aliases=_fix_tuple(ports.output_port_aliases),
        native_tensor_view=Slot.of(_fix_geo(ports.native_tensor_view.value)) if ports.native_tensor_view.present else EMPTY_SLOT,
    )
    if new_ports != ports:
        ports, changed = new_ports, True
    if (new_lsvs := _fix_tuple(attrs.source_views)) != attrs.source_views:
        attrs, changed = replace(attrs, source_views=new_lsvs), True
    return replace(node, ports=ports, logical_attrs=attrs) if changed else node


def _validate_redirect_conservation(
    output_map: OutputRedirectMap, old_by_id: Mapping[str, LogicalOpNode], target_by_id: Mapping[str, LogicalOpNode],
    *, preserve_shape: bool, preserve_dtype: bool,
) -> None:
    if not (preserve_shape or preserve_dtype):
        return
    entries = output_map.items() if isinstance(output_map, Mapping) else output_map
    pairs: list[tuple[str, str, str, str]] = []
    for old_k, new_v in entries:
        if isinstance(old_k, PortRef) and isinstance(new_v, PortRef):
            pairs.append((old_k.op_id.value, old_k.port.value, new_v.op_id.value, new_v.port.value))
        elif isinstance(old_k, NodeId) and isinstance(new_v, NodeId) and old_k.value in old_by_id:
            pfx = f"{old_k.value}."
            for spec in old_by_id[old_k.value].logical_outputs:
                short = spec.name[len(pfx):] if spec.name.startswith(pfx) else spec.name
                pairs.append((old_k.value, spec.name, new_v.value, short))
    for old_op, old_port, new_op, new_port in pairs:
        if old_op not in old_by_id or new_op not in target_by_id:
            continue
        old_spec, new_spec = node_output_spec(old_by_id[old_op], old_port), node_output_spec(target_by_id[new_op], new_port)
        if old_spec is None or new_spec is None:
            continue
        if preserve_dtype and old_spec.dtype != new_spec.dtype:
            raise ModelingError(f"subgraph_redirect_dtype_mismatch:{old_op}:{old_spec.dtype}!={new_spec.dtype}")
        if preserve_shape and old_spec.shape != new_spec.shape:
            raise ModelingError(f"subgraph_redirect_shape_mismatch:{old_op}:{old_spec.shape}!={new_spec.shape}")


def apply_subgraph_rewrite_session(
    session: SubgraphRewriteSession, matched: Sequence[LogicalOpNode] | Sequence[NodeId],
    replacements: Sequence[LogicalOpNode], output_map: OutputRedirectMap, *,
    preserve_shape: bool = True, preserve_dtype: bool = True, rank: int = 0,
    execution_aliases: Mapping[str, str] | None = None, port_renames: Mapping[tuple[str, str], str] | None = None,
) -> None:
    """Apply ``ir.graph_rewriter`` in place on a convex local span using an incremental session."""
    matched_ids = tuple(item.op_id if isinstance(item, LogicalOpNode) else item.value for item in matched)
    matched_set, rep_ids = frozenset(matched_ids), {n.op_id for n in replacements}
    map_entries = tuple(output_map.items()) if isinstance(output_map, Mapping) else tuple(output_map)
    node_alias_ids, raw_port_map, inferred_aliases, targets = set[str](), dict[str, list[str]](), dict[str, str](), list[str]()
    for old_k, new_v in map_entries:
        match (old_k, new_v):
            case (PortRef() as old_p, PortRef() as new_p):
                if old_p.op_id.value in matched_set:
                    raw_port_map.setdefault(old_p.op_id.value, []).append(old_p.port.value)
                inferred_aliases.setdefault(old_p.op_id.value, new_p.op_id.value)
                targets.append(new_p.op_id.value)
            case (NodeId() as old_n, NodeId() as new_n):
                node_alias_ids.add(old_n.value)
                inferred_aliases.setdefault(old_n.value, new_n.value)
                targets.append(new_n.value)
            case _:
                continue
    lo, hi, direct_consumers = session.window_span(matched_ids, replacements, targets)
    window = session.nodes[lo : hi + 1]
    old_by_id = {n.op_id: n for n in window}
    target_by_id = {**{nid: n for nid, n in old_by_id.items() if nid not in matched_set}, **{n.op_id: n for n in replacements}}
    _validate_redirect_conservation(output_map, old_by_id, target_by_id, preserve_shape=preserve_shape, preserve_dtype=preserve_dtype)
    primary_non_output = {
        nid: PortName(old_by_id[nid].logical_outputs[0].name)
        for nid in matched_set if nid in old_by_id and old_by_id[nid].logical_outputs and all(s.name != "output" for s in old_by_id[nid].logical_outputs)
    }
    port_only_ports = {nid: tuple(dict.fromkeys(ps, False)) for nid, ps in raw_port_map.items() if nid not in node_alias_ids}
    pass_window = tuple(
        _canonicalize_matched_output_bindings(n, primary_non_output, port_only_ports) if n.op_id in direct_consumers
        else (replace(n, ports=replace(n.ports, affine_realizations=())) if n.op_id not in matched_set and n.ports.affine_realizations else n)
        for n in window
    )
    rewritten_window, receipt = session.replace_window(pass_window, matched, replacements, output_map, rank=rank, preserve_shape=False, preserve_dtype=False)
    affected_ids = rep_ids | direct_consumers | {nid.value for nid in receipt.transferred_exits} | {ref.op_id.value for ref in receipt.transferred_publications}
    available, aliases = {n.op_id: n for n in rewritten_window}, dict(execution_aliases) if execution_aliases else inferred_aliases
    passed_by_id = {n.op_id: n for n in pass_window}
    final_window: list[LogicalOpNode] = []
    for node in rewritten_window:
        prev = old_by_id.get(node.op_id)
        if prev is not None and node.op_id not in affected_ids:
            node = prev
        elif prev is not None and node.op_id not in rep_ids:
            node = _sync_redirected_port_bindings(prev, passed_by_id[node.op_id], node, available)
        if aliases and node.op_id not in rep_ids:
            node = rewire_execution_producers_logical(node, aliases, port_renames)
        final_window.append(node)
    session.splice(lo, hi, final_window)


def apply_subgraph_rewrite_logical(
    nodes: Sequence[LogicalOpNode], matched: Sequence[LogicalOpNode] | Sequence[NodeId],
    replacements: Sequence[LogicalOpNode], output_map: OutputRedirectMap, *,
    preserve_shape: bool = True, preserve_dtype: bool = True, rank: int = 0,
    execution_aliases: Mapping[str, str] | None = None, port_renames: Mapping[tuple[str, str], str] | None = None,
) -> tuple[LogicalOpNode, ...]:
    """Apply ``ir.graph_rewriter.replace_subgraph_nodes`` on a convex local span."""
    session = SubgraphRewriteSession(nodes)
    apply_subgraph_rewrite_session(
        session, matched, replacements, output_map, preserve_shape=preserve_shape, preserve_dtype=preserve_dtype,
        rank=rank, execution_aliases=execution_aliases, port_renames=port_renames,
    )
    return session.result()


def attach_quantized_ports_logical(
    nodes: Sequence[LogicalOpNode], fused_ids: Collection[str],
) -> tuple[LogicalOpNode, ...]:
    """Bind ``payload`` and ``activation_scales`` ports on matmul consumers of fused quantizers."""
    if not fused_ids:
        return tuple(nodes)
    fused_set, by_id = frozenset(fused_ids), {node.op_id: node for node in nodes}
    result: list[LogicalOpNode] = []
    for node in nodes:
        if node.execution.lowering.program_kind.text_or("") != "matmul":
            result.append(node)
            continue
        operands = node.execution.operands
        scales_in_read = operands.present and operands.value.activation_scale_in_mte2.value_or(False)
        if not (node.quant.activation_scale_bytes.value_or(0.0) or scales_in_read):
            result.append(node)
            continue
        existing = list(node.ports.input_bindings.value_or(()))
        bound_by_prod = {rec.producer.value: rec.port.value for rec in existing}
        new_inputs, new_producers = list(node.logical_inputs), list(node.input_producers)
        existing_prod_ports = {(prod, port) for _, prod, port in new_producers}
        added = False
        for dep in node.data_deps:
            if dep not in fused_set or bound_by_prod.get(dep) == "residual":
                continue
            fused = by_id.get(dep)
            if fused is None or node_output_spec(fused, "payload") is None:
                continue
            for port_name in ("payload", "activation_scales"):
                rec = PortBindingRecord(NodeId(dep), PortName(port_name))
                if rec not in existing:
                    existing.append(rec)
                    added = True
                if (dep, port_name) not in existing_prod_ports:
                    spec = node_output_spec(fused, port_name)
                    if spec is not None:
                        new_producers.append((len(new_inputs), dep, spec.name))
                        new_inputs.append(spec)
                        existing_prod_ports.add((dep, port_name))
        result.append(
            replace(
                node, logical_inputs=tuple(new_inputs), input_producers=tuple(new_producers),
                ports=replace(node.ports, input_bindings=Slot.of(tuple(existing))),
            ) if added else node,
        )
    return tuple(result)


def _node_source_ids(node: LogicalOpNode) -> tuple[str, ...]:
    fusion = node.execution.fusion
    typed = fusion.fusion_boundary if fusion.fusion_boundary.present else fusion.transform_boundary
    if typed.present and typed.value.replaced_occurrences:
        return tuple(dict.fromkeys(typed.value.replaced_occurrences, False))
    if fusion.fusion_semantic_ids:
        return tuple(dict.fromkeys(fusion.fusion_semantic_ids, False))
    if node.contraction_members:
        return tuple(dict.fromkeys((member.op_id for member in node.contraction_members), False))
    return (node.op_id,)


def fold_fusion_execution_logical(
    anchor: LogicalOpNode, operands: Sequence[LogicalOpNode], *, implementation: str = "",
) -> OpExecutionContract:
    """Retain ordered members and their subgraph ownership on a pure SSA contraction."""
    if not operands:
        return anchor.execution
    origins: dict[str, FusionOriginScope] = {}
    sources: list[str] = []
    groups: dict[str, StructureMembership] = {}
    memberships: dict[str, StructureMembership] = {}
    entries: dict[str, StructureMembership] = {}
    for node in operands:
        lowering = node.execution.lowering
        for origin in node.execution.fusion.fused_origin_scopes:
            origins.setdefault(origin.op_id, origin)
        origins[node.op_id] = FusionOriginScope(
            node.op_id, scope=lowering.structure_block,
            family=Slot.of(OpFamilyId(node.semantic_kind)), recipe=Slot.of(node.semantic_kind),
        )
        sources.extend(_node_source_ids(node))
        for group in lowering.structure_subgraphs:
            if groups.setdefault(group.key, group) != group:
                raise ModelingError(f"fusion_region_conflicting_subgraph_declaration:{group.key}")
        for group in lowering.structure_subgraph_memberships:
            memberships.setdefault(group.key, group)
        for group in lowering.structure_subgraph_entries:
            entries.setdefault(group.key, group)
    execution = anchor.execution
    if len(operands) > 1:
        impl = implementation or domain_id_text(execution.lowering.native_kind) or anchor.semantic_kind
        boundary = FusionBoundaryDeclaration(
            implementation=Slot.of(impl),
            replaced_occurrences=tuple({source: None for source in sources}),
            external_outputs=execution.fusion.fusion_external_outputs,
        )
        fusion = replace(
            execution.fusion, fusion_boundary=Slot.of(boundary),
            fused_origin_scopes=tuple(origins.values()), fused_members=tuple(node.op_id for node in operands),
            fusion_semantic_ids=boundary.replaced_occurrences, member_recipes=tuple(node.semantic_kind for node in operands),
        )
    else:
        fusion = replace(execution.fusion, fused_origin_scopes=tuple(origins.values()))
    return replace(
        execution, fusion=fusion,
        lowering=replace(
            execution.lowering, structure_subgraphs=tuple(groups.values()),
            structure_subgraph_memberships=tuple(memberships.values()), structure_subgraph_entries=tuple(entries.values()),
        ),
    )


def resolve_subgraph_groups_logical(
    nodes: Sequence[LogicalOpNode],
) -> Iterator[tuple[StructureMembership, LogicalOpNode, tuple[LogicalOpNode, ...]]]:
    """Yield declared subgraphs, their anchor node, and ordered SSA member nodes."""
    declarations: dict[str, tuple[StructureMembership, LogicalOpNode]] = {}
    seeds: dict[str, set[str]] = defaultdict(set)
    inputs: dict[str, set[str]] = defaultdict(set)
    by_id = {node.op_id: node for node in nodes}
    positions = {node.op_id: index for index, node in enumerate(nodes)}
    for node in nodes:
        lowering = node.execution.lowering
        for group in lowering.structure_subgraphs:
            if declarations.setdefault(group.key, (group, node))[0] != group:
                raise ModelingError("native_fusion_group_declaration_conflict:" + group.key)
        for group in lowering.structure_subgraph_memberships:
            seeds[group.key].add(node.op_id)
        for group in lowering.structure_subgraph_entries:
            inputs[group.key].update(node.data_deps)
    for key, (group, anchor) in declarations.items():
        members = seeds[key] | {item.value for item in group.member_ids if item.value in by_id}
        pending = list(members)
        while pending:
            for dep in by_id[pending.pop()].data_deps:
                if dep in by_id and dep not in inputs[key] and dep not in members:
                    members.add(dep)
                    pending.append(dep)
        yield group, anchor, tuple(by_id[item] for item in sorted(members, key=positions.__getitem__))


def _collect_port_renames(
    ports: OpPortContract, *, src_pfx: str, dst_pfx: str, src_prev: str, dst_prev: str,
) -> dict[NodeId, NodeId]:
    raws: list[str] = [r.producer.value for r in ports.input_bindings.value_or(())]
    raws.extend(e.predecessor.value for e in ports.control_edges.value_or(()))
    if ports.producer_link.present:
        raws.append(ports.producer_link.value.producer.value)
    raws.extend(s.value.value for s in (ports.alias_of, ports.activation_producer, ports.payload_producer, ports.topk_ids_producer) if s.present)
    for geometries in (
        ports.tensor_inputs, ports.tensor_outputs, ports.source_views, ports.native_tensor_views,
        ports.input_port_versions, ports.output_port_aliases, ports.native_tensor_view.entries,
    ):
        raws.extend(g.producer.value.value for g in geometries if g.producer.present)
    raws.extend(r.write_target.value.producer_op_id for r in ports.affine_realizations if r.write_target.present)
    return {NodeId(raw): NodeId(m) for raw in raws if (m := dst_prev if raw == src_prev else raw.replace(src_pfx, dst_pfx)) != raw}


def _retarget_contracts_logical(
    node: LogicalOpNode, src_pfx: str, dst_pfx: str, src_prev: str, dst_prev: str,
) -> tuple[OpPortContract, OpShardingContract, OpExecutionContract]:
    def name(value: str) -> str:
        return dst_prev if value == src_prev else value.replace(src_pfx, dst_pfx)

    def node_slot(slot: Slot[NodeId]) -> Slot[NodeId]:
        return slot if not slot.present or (r := name(slot.value.value)) == slot.value.value else Slot.of(NodeId(r))

    def comm(slot: Slot[CommunicatorId]) -> Slot[CommunicatorId]:
        return slot if not slot.present or (r := name(slot.value.value)) == slot.value.value else Slot.of(CommunicatorId(r))

    ports, sharding, execution = node.ports, node.sharding, node.execution
    redirects = _collect_port_renames(ports, src_pfx=src_pfx, dst_pfx=dst_pfx, src_prev=src_prev, dst_prev=dst_prev)
    if redirects:
        ports = rewire_port_contract(ports, redirects)
    if ports.control_edges.present:
        edges = tuple(ControlEdgeRecord(NodeId(name(e.predecessor.value)), e.kind, node_slot(e.rewritten_from)) for e in node.ports.control_edges.value)
        if edges != ports.control_edges.value:
            ports = replace(ports, control_edges=Slot.of(edges))
    coll_id, rev_coll = comm(sharding.collective_id), comm(sharding.reverse_of_collective)
    rev_parts = sharding.reverse_of_collective_parts
    new_rev = tuple(v if (r := name(v.value)) == v.value else CommunicatorId(r) for v in rev_parts) if rev_parts else rev_parts
    if coll_id is not sharding.collective_id or rev_coll is not sharding.reverse_of_collective or new_rev != rev_parts:
        sharding = replace(sharding, collective_id=coll_id, reverse_of_collective=rev_coll, reverse_of_collective_parts=new_rev)
    if execution.operands.present:
        ops = execution.operands.value
        a, g, i = node_slot(ops.activation_scale_producer), node_slot(ops.group_list_producer), node_slot(ops.inverse_index_producer)
        segs = ops.activation_input_segments
        new_segs = tuple(s if (r := name(s.producer.value)) == s.producer.value else replace(s, producer=NodeId(r)) for s in segs) if segs else segs
        if a is not ops.activation_scale_producer or g is not ops.group_list_producer or i is not ops.inverse_index_producer or new_segs != segs:
            execution = replace(execution, operands=Slot.of(replace(ops, activation_scale_producer=a, group_list_producer=g, inverse_index_producer=i, activation_input_segments=new_segs)))
    if execution.fusion.fusion_boundary.present:
        f = execution.fusion
        execution = replace(execution, fusion=replace(
            f, fusion_boundary=Slot.of(replace(f.fusion_boundary.value, replaced_occurrences=tuple(map(name, f.fusion_boundary.value.replaced_occurrences)))),
            fusion_semantic_ids=tuple(map(name, f.fusion_semantic_ids)), fused_members=tuple(map(name, f.fused_members)),
            fused_origin_scopes=tuple(replace(o, op_id=name(o.op_id)) for o in f.fused_origin_scopes),
        ))
    return ports, sharding, execution


def retarget_layer_node(
    node: LogicalOpNode, *, src_pfx: str, src_layer: int, src_prev: str,
    dst_pfx: str, dst_layer: int, dst_prev: str,
) -> LogicalOpNode:
    """Clone and retarget one SSA ``LogicalOpNode`` from representative layer to ``dst_layer``."""
    def name(value: str) -> str:
        return dst_prev if value == src_prev else value.replace(src_pfx, dst_pfx)

    ports, sharding, execution = _retarget_contracts_logical(node, src_pfx, dst_pfx, src_prev, dst_prev)
    capture = (
        Slot.of(replace(node.capture.value, layer=Slot.of(dst_layer)))
        if node.capture.present and node.capture.value.layer == Slot.of(src_layer) else node.capture
    )
    return replace(
        node, op_id=node.op_id.replace(src_pfx, dst_pfx), layer_idx=dst_layer,
        data_deps=tuple(name(dep) for dep in node.data_deps),
        control_deps=tuple(name(dep) for dep in node.control_deps),
        input_producers=tuple((idx, name(prod), port) for idx, prod, port in node.input_producers),
        ports=ports, sharding=sharding, execution=execution, capture=capture,
    )


def retarget_layer_bindings_logical(
    node: LogicalOpNode, src_pfx: str, dst_pfx: str, src_prev: str, dst_prev: str,
) -> LogicalOpNode:
    """Retarget port/sharding/execution producer contracts on a ``LogicalOpNode``."""
    ports, sharding, execution = _retarget_contracts_logical(node, src_pfx, dst_pfx, src_prev, dst_prev)
    if ports is node.ports and sharding is node.sharding and execution is node.execution:
        return node
    return replace(node, ports=ports, sharding=sharding, execution=execution)


def strip_legacy_port_shapes(ports: OpPortContract) -> OpPortContract:
    """Clear deprecated port shape slots while preserving typed tensor/layout contracts."""
    return replace(ports, input_shape=EMPTY_SLOT, output_shape=EMPTY_SLOT)


__all__ = (
    "apply_subgraph_rewrite_logical",
    "apply_subgraph_rewrite_session",
    "attach_quantized_ports_logical",
    "fold_fusion_execution_logical",
    "is_residual_add_node",
    "is_sandwich_residual_node",
    "lookup_or",
    "node_capture",
    "node_has_collective",
    "node_matrix_shape",
    "node_output_spec",
    "node_payload_shape",
    "node_primary_dtype",
    "node_primary_shape",
    "node_users_map",
    "resolve_subgraph_groups_logical",
    "retarget_layer_bindings_logical",
    "retarget_layer_node",
    "rewire_execution_producers_logical",
    "strip_legacy_port_shapes",
)
