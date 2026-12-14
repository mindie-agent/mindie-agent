# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""SSA LogicalOpNode graph and port rewrites backed by ``ir/graph_rewriter.py``.

[Role] Preserve graph placement, value identities and consumer access plans
  when a lowering or transform replaces operators, using one pure SSA
  ``LogicalOpNode`` core delegated to ``ir/graph_rewriter.py``.
[Invariants] Replacement mappings cover dependencies, named ports, control
  edges, operand slots, and affine realizations together. Unrelated consumer
  edges and source provenance are preserved. Only one SSA rewrite engine exists.
[Timeouts & Locks] No blocking operations or locks.
[Side-Effect Policy] Return new immutable nodes and local metadata copies.
"""
from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, TypeAlias

from mindie_agent.sim.ir.bindings import NodeId, PortName
from mindie_agent.sim.ir.graph_rewriter import (
    PortRef,
    replace_all_uses_with,
    rewire_port_contract,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import (
    ControlEdgeKind,
    ControlEdgeRecord,
    OpPortContract,
    PortBindingRecord,
)
from mindie_agent.sim.ir.op_extended_contracts import PortByteCount
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.values.typed import produced_values_logical
from mindie_agent.sim.prediction.values.uses import (
    _node_input_ports,
    consumer_value_uses_logical,
)
from mindie_agent.sim.schema.common import ModelingError

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.values.typed import LoweringValue
    from mindie_agent.sim.prediction.values.uses import _ValueName, _ValuesById, _ValueUse

    _PortTarget: TypeAlias = tuple[str, _ValueName] | tuple[str, _ValueName, LoweringValue]
    _PortMap: TypeAlias = Mapping[_ValueUse, _PortTarget]


def set_input_ports_logical(node: LogicalOpNode, entries: Iterable[Mapping[str, str | int]]) -> LogicalOpNode:
    """Replace named consumer ports on a ``LogicalOpNode``, including revoking producers."""
    bindings: list[PortBindingRecord] = []
    for entry in entries:
        if not entry:
            continue
        producer = entry.get("op")
        output = entry.get("output")
        if not isinstance(producer, str) or not producer or output is None:
            raise ModelingError("input_port_binding_requires_producer_and_output")
        binding = PortBindingRecord(NodeId(producer), PortName(str(output)))
        if binding not in bindings:
            bindings.append(binding)
    ports = replace(node.ports, input_bindings=Slot.of(tuple(bindings)))
    producers = (
        tuple((idx, b.producer.value, b.port.value) for idx, b in enumerate(bindings))
        if node.input_producers else node.input_producers
    )
    return replace(node, ports=ports, input_producers=producers)


def _attach_quantized_ports_logical(
    nodes: Iterable[LogicalOpNode], replacements: Mapping[str, LogicalOpNode], *,
    _payload_ids: Collection[str] | None = None,
) -> list[LogicalOpNode]:
    """Name payload and scale ports for matrix ``LogicalOpNode`` consumers of a fused quantizer."""
    result = list(nodes)
    for index, node in enumerate(result):
        if node.execution.lowering.program_kind.text_or("") != "matmul":
            continue
        operands = node.execution.operands
        scales_in_read = operands.present and operands.value.activation_scale_in_mte2.value_or(False)
        if not (node.quant.activation_scale_bytes.value_or(0.0) or scales_in_read):
            continue
        existing_ports = dict(_node_input_ports(node))
        new_bindings: list[PortBindingRecord] = []
        for dep in node.data_deps:
            fused = replacements.get(dep)
            if fused is None or existing_ports.get(dep) == "residual":
                continue
            has_payload = (
                dep in _payload_ids if _payload_ids is not None
                else any(val["output"] == "payload" for val in produced_values_logical(fused))
            )
            if not has_payload:
                continue
            new_bindings.extend((
                PortBindingRecord(NodeId(dep), PortName("payload")),
                PortBindingRecord(NodeId(dep), PortName("activation_scales")),
            ))
        if new_bindings:
            merged = tuple({b: None for b in (*node.ports.input_bindings.value_or(()), *new_bindings)})
            if merged != node.ports.input_bindings.value_or(()):
                result[index] = replace(node, ports=replace(node.ports, input_bindings=Slot.of(merged)))
    return result


def _move_access_slots(
    access: Slot[float | tuple[PortByteCount, ...]],
    uses: Iterable[_ValueUse],
    port_map: _PortMap,
) -> Slot[float | tuple[PortByteCount, ...]]:
    """Move issued bytes to the replacement port while preserving explicit slots."""
    if not access.present or isinstance(access.value, (float, int)):
        return access
    named = {entry.port: entry for entry in access.value}
    for member, output in uses:
        target = port_map.get((member, output))
        if target is None:
            continue
        dest = PortName(str(target[1]))
        for old in (PortName(member), PortName(str(output))):
            entry = named.pop(old, None)
            if entry is not None:
                named.setdefault(dest, replace(entry, port=dest))
    return Slot.of(tuple(named.values()))


def _dedup_control_edges(edges: tuple[ControlEdgeRecord, ...]) -> tuple[ControlEdgeRecord, ...]:
    deduped: dict[tuple[ControlEdgeKind, str], ControlEdgeRecord] = {}
    for edge in edges:
        key = (edge.kind, edge.predecessor.value)
        if key not in deduped:
            deduped[key] = edge
    return tuple(deduped.values())


def _rewire_value_graph_logical(
    nodes: Iterable[LogicalOpNode], *, replacements: Mapping[str, LogicalOpNode],
    aliases: Mapping[str, str], removed: Collection[str], port_map: _PortMap,
    values_by_id: _ValuesById | None,
) -> list[LogicalOpNode]:
    """Single SSA def-use value-graph rewriter backed by ``ir/graph_rewriter.py``.

    Redirects deps, named ports, control edges, tensor views/affine realizations,
    SSA ``input_producers``/``source_bindings``, and operand producer/byte slots.
    """
    member_ids = set(aliases)
    values = values_by_id or {}
    replacement_ports: dict[str, set[_ValueName]] = {}
    port_redirects: dict[PortRef, PortRef] = {}
    for (old_op, old_out), target in port_map.items():
        replacement_ports.setdefault(target[0], set()).add(target[1])
        port_redirects[PortRef(NodeId(old_op), PortName(str(old_out)))] = PortRef(NodeId(target[0]), PortName(str(target[1])))
    control_redirects: dict[NodeId, NodeId] = {
        NodeId(src): NodeId(dst) for src, dst in aliases.items() if src != dst
    }

    def rewire_node(node: LogicalOpNode) -> LogicalOpNode:
        ports = node.ports
        operands = node.execution.operands
        old_ports = _node_input_ports(node)
        producer_slots: tuple[Slot[NodeId], ...] = (ports.activation_producer, ports.payload_producer, ports.topk_ids_producer)
        if operands.present:
            producer_slots += (
                operands.value.activation_scale_producer,
                operands.value.group_list_producer,
                operands.value.inverse_index_producer,
            )
        producer_fields = {slot.value.value for slot in producer_slots if slot.present}
        controls = tuple(dict.fromkeys((e.predecessor.value for e in ports.control_edges.value_or(())), True))
        all_controls = tuple(dict.fromkeys((*controls, *node.control_deps), True))
        if not (
            any(dep in aliases for dep in (*node.data_deps, *all_controls))
            or any(producer in aliases for producer, _ in old_ports)
            or producer_fields.intersection(aliases)
        ):
            dedup = tuple(dict.fromkeys(node.data_deps, False))
            return replace(node, data_deps=dedup) if dedup != node.data_deps else node

        def _remap(dep: str) -> str:
            mapped = aliases.get(dep)
            return dep if mapped is None else mapped

        data_deps = tuple(dict.fromkeys((_remap(d) for d in (*node.data_deps, *controls)), False))
        control_deps = tuple(dict.fromkeys((_remap(d) for d in node.control_deps), False))
        raw_ctrl = ports.control_edges.value_or(tuple(ControlEdgeRecord(NodeId(dep)) for dep in controls))
        if raw_ctrl and control_redirects:
            ctrl_rewired = rewire_port_contract(
                OpPortContract(control_edges=Slot.of(raw_ctrl)), control_redirects,
                preserve_shape=False, preserve_dtype=False,
            ).control_edges.value_or(())
            control_edges = _dedup_control_edges(ctrl_rewired)
        else:
            control_edges = raw_ctrl

        uses = consumer_value_uses_logical(node, member_ids, values)
        existing = [PortBindingRecord(NodeId(producer), PortName(port)) for producer, port in old_ports if producer not in aliases]
        explicit_old = {producer for producer, _ in old_ports}
        target_counts: dict[str, int] = {}
        for use in uses:
            target = port_map.get(use)
            if target is not None:
                prev = target_counts.get(target[0])
                target_counts[target[0]] = 1 if prev is None else prev + 1
        for member, output in uses:
            target = port_map.get((member, output))
            if target is None:
                continue
            available = values.get(member)
            primary = available[0].get("output") if available else None
            folded = target_counts[target[0]] > 1 or len(replacement_ports[target[0]]) > 1
            if output == primary and member not in explicit_old and member not in producer_fields and not folded:
                continue
            binding = PortBindingRecord(NodeId(target[0]), PortName(str(target[1])))
            if binding not in existing:
                existing.append(binding)

        def redirect_slot(producer: Slot[NodeId], output: _ValueName | None = None) -> Slot[NodeId]:
            if not producer.present or producer.value.value not in aliases:
                return producer
            name = producer.value.value
            available = values.get(name)
            port = output if output is not None else (available[0]["output"] if available else None)
            target = port_map.get((name, port)) if port is not None else None
            return Slot.of(NodeId(target[0])) if target is not None else producer

        rewired_ports = (
            rewire_port_contract(ports, port_redirects, preserve_shape=False, preserve_dtype=False)
            if port_redirects else ports
        )
        updated_ports = replace(
            rewired_ports,
            activation_producer=redirect_slot(ports.activation_producer),
            payload_producer=redirect_slot(ports.payload_producer),
            topk_ids_producer=redirect_slot(ports.topk_ids_producer, "topk_ids"),
            control_edges=Slot.of(control_edges) if control_edges else ports.control_edges,
            input_bindings=Slot.of(tuple(existing)) if old_ports or existing else ports.input_bindings,
        )
        updated_operands = operands
        if operands.present:
            old = operands.value
            updated_operands = Slot.of(replace(
                old,
                activation_scale_producer=redirect_slot(old.activation_scale_producer, "activation_scales"),
                group_list_producer=redirect_slot(old.group_list_producer, "group_list"),
                inverse_index_producer=redirect_slot(old.inverse_index_producer, "inverse_index"),
                operand_read_bytes=_move_access_slots(old.operand_read_bytes, uses, port_map),
            ))
        updated_node = node
        if node.input_producers or node.logical_attrs.source_views:
            for old_ref, new_ref in port_redirects.items():
                if old_ref != new_ref:
                    (updated_node,) = replace_all_uses_with(
                        (updated_node,), old_ref, new_ref, preserve_shape=False, preserve_dtype=False,
                    )
        if node.source_bindings:
            for old_nid, new_nid in control_redirects.items():
                (updated_node,) = replace_all_uses_with(
                    (updated_node,), old_nid, new_nid, preserve_shape=False, preserve_dtype=False,
                )
        return replace(
            updated_node,
            data_deps=data_deps, control_deps=control_deps, ports=updated_ports,
            execution=replace(node.execution, operands=updated_operands),
        )

    result: list[LogicalOpNode] = []
    for node in nodes:
        if node.op_id in replacements:
            result.append(rewire_node(replacements[node.op_id]))
            continue
        if node.op_id in removed:
            continue
        result.append(rewire_node(node))
    return result


def _rewire_replacements_logical(
    nodes: Iterable[LogicalOpNode], *, replacements: Mapping[str, LogicalOpNode],
    aliases: Mapping[str, str], removed: Iterable[str],
    ports: Mapping[str, _ValueName | Mapping[_ValueName, _ValueName]],
    _values_by_id: _ValuesById | None = None,
    _replacement_values: _ValuesById | None = None,
) -> list[LogicalOpNode]:
    """Apply one shared SSA value map to any number of ``LogicalOpNode`` replacements."""
    seq = tuple(nodes)
    removed_set = set(removed)
    affected = set(replacements) | removed_set | set(aliases)
    values_by_id: dict[str, tuple[LoweringValue, ...]] = (
        {k: tuple(v) for k, v in _values_by_id.items()}
        if _values_by_id is not None
        else {candidate.op_id: produced_values_logical(candidate) for candidate in seq if candidate.op_id in affected}
    )
    port_map: dict[_ValueUse, _PortTarget] = {}
    for old_id in set(replacements) | removed_set:
        fused = replacements.get(old_id)
        if fused is None and (rep_id := aliases.get(old_id)) is not None:
            fused = replacements.get(rep_id)
        if fused is None:
            continue
        fused_seq = _replacement_values[fused.op_id] if _replacement_values is not None and fused.op_id in _replacement_values else produced_values_logical(fused)
        fused_values = {val["output"]: val for val in fused_seq}
        requested = ports.get(old_id)
        for val in values_by_id.get(old_id) or ():
            if isinstance(requested, Mapping):
                mapped_req = requested.get(val["output"])
                target_name = val["output"] if mapped_req is None else mapped_req
            else:
                target_name = requested or val["output"]
            target = fused_values.get(target_name)
            if target is not None:
                port_map[(old_id, val["output"])] = (fused.op_id, target["output"], target)
    return _rewire_value_graph_logical(
        seq, replacements=replacements, aliases=aliases, removed=removed_set,
        port_map=port_map, values_by_id=values_by_id,
    )
