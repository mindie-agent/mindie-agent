# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed graph and port rewrites for physical replacements.

[Role] Preserve graph placement, value identities and consumer access plans
  when a lowering or transform replaces operators.
[Invariants] Replacement mappings cover dependencies and named ports together.
  Unrelated consumer edges and source provenance are preserved.
[Timeouts & Locks] No blocking operations or locks.
[Side-Effect Policy] Build replacement operators and edit local metadata copies.
"""
from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, TypeAlias

from mindie_agent.sim.ir.bindings import NodeId, PortName
from mindie_agent.sim.ir.op_contracts import ControlEdgeRecord, PortBindingRecord
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry
from mindie_agent.sim.ir.op_extended_contracts import PortByteCount
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.program.implementation_audit import (
    add_input_ports as add_input_ports,
)
from mindie_agent.sim.prediction.values.typed import produced_values
from mindie_agent.sim.prediction.values.uses import consumer_value_uses
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.operators import (
    declared_control_order,
    input_port_entries,
    replace_input_ports,
    rewritten_control_edges,
)

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.values.typed import LoweringValue
    from mindie_agent.sim.prediction.values.uses import _ValueName, _ValuesById, _ValueUse
    from mindie_agent.sim.schema.operators import OpSpec

    _PortTarget: TypeAlias = tuple[str, _ValueName] | tuple[str, _ValueName, LoweringValue]
    _PortMap: TypeAlias = Mapping[_ValueUse, _PortTarget]




def preserve_graph(source: OpSpec, semantic: OpSpec) -> OpSpec:
    """Keep semantic identity, graph placement and the declared result contract."""
    source_ports = source.ports
    semantic_ports = semantic.ports
    ports = replace(
        source_ports,
        control_edges=semantic_ports.control_edges if semantic_ports.control_edges.present else source_ports.control_edges,
        input_bindings=source_ports.input_bindings if source_ports.input_bindings.present else semantic_ports.input_bindings,
        retained_ports=source_ports.retained_ports if source_ports.retained_ports.present else semantic_ports.retained_ports,
        tensor_outputs=source_ports.tensor_outputs or semantic_ports.tensor_outputs,
        request_shapes=semantic_ports.request_shapes,
        primary_output=source_ports.primary_output if source_ports.primary_output.present else semantic_ports.primary_output,
    )
    source_lowering = source.execution.lowering
    semantic_lowering = semantic.execution.lowering
    lowering = replace(
        source_lowering,
        structure_block=semantic_lowering.structure_block if semantic_lowering.structure_block.present else source_lowering.structure_block,
        structure_role=semantic_lowering.structure_role if semantic_lowering.structure_role.present else source_lowering.structure_role,
    )
    return replace(
        source, op_id=semantic.op_id, family=semantic.family, phase=semantic.phase,
        stage=semantic.stage, layer=semantic.layer, requests=semantic.requests,
        deps=semantic.deps, stream=semantic.stream, semantic_shape=semantic.semantic_shape,
        semantics=semantic.semantics if semantic.semantics.present else source.semantics,
        capture=semantic.capture if semantic.capture.present else source.capture,
        ports=ports, execution=replace(source.execution, lowering=lowering),
        notes=semantic.notes + source.notes,
    )


def set_input_ports(op: OpSpec, entries: Iterable[Mapping[str, str | int]]) -> OpSpec:
    """Replace named consumer ports, including removal of revoked producers."""
    bindings = []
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
    return replace_input_ports(op, tuple(bindings))


def attach_quantized_ports(ops: Iterable[OpSpec], replacements: Mapping[str, OpSpec]) -> list[OpSpec]:
    """Name payload and scale ports for matrix consumers of a fused quantizer.

    A matrix consumer reads both the low-precision payload and its scale.  A
    producer of scales (``add_rmsnorm_quant``) is not a consumer of them, and a
    reader that already owns a named ``residual`` port keeps that edge.
    """
    result = list(ops)
    for index, op in enumerate(result):
        if op.execution.lowering.program_kind.text_or("") != "matmul":
            continue
        operands = op.execution.operands
        scales_in_read = operands.present and operands.value.activation_scale_in_mte2.value_or(False)
        if not (op.quant.activation_scale_bytes.value_or(0.0) or scales_in_read):
            continue
        existing = dict(input_port_entries(op))
        entries: list[dict[str, str]] = []
        for dep in op.deps:
            fused = replacements.get(dep)
            if fused is None or existing.get(dep) == "residual":
                continue
            if not any(value["output"] == "payload"
                       for value in produced_values(fused)):
                continue
            entries.extend((
                {"op": dep, "output": "payload", "source_op": dep},
                {"op": dep, "output": "activation_scales", "source_op": dep},
            ))
        if entries:
            result[index] = add_input_ports(op, entries)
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


def rewire_value_graph(
    ops: Iterable[OpSpec], *, replacements: Mapping[str, OpSpec], aliases: Mapping[str, str],
    removed: Collection[str], port_map: _PortMap, values_by_id: _ValuesById | None,
) -> list[OpSpec]:
    """One replacement result for ordinary nodes and replacement nodes.

    ``port_map`` maps ``(old producer, output)`` to ``(new producer, port,
    value)``.  The same pass rewrites deps, named ports, producer references
    and unrelated ports; a bare primary edge is implicit only when it is the
    sole old-primary edge folded into one replacement.
    """
    member_ids = set(aliases)
    values = values_by_id or {}
    replacement_ports: dict[str, set[_ValueName]] = {}
    for target in port_map.values():
        replacement_ports.setdefault(target[0], set()).add(target[1])

    def rewire_node(op: OpSpec) -> OpSpec:
        ports = op.ports
        operands = op.execution.operands
        old_ports = input_port_entries(op)
        producer_slots: tuple[Slot[NodeId], ...] = (ports.activation_producer, ports.payload_producer, ports.topk_ids_producer)
        if operands.present:
            producer_slots += (operands.value.activation_scale_producer, operands.value.group_list_producer,
                               operands.value.inverse_index_producer)
        producer_fields = {slot.value.value for slot in producer_slots if slot.present}
        controls = declared_control_order(ports)
        if not (
            any(dep in aliases for dep in (*op.deps, *controls))
            or any(producer in aliases for producer, _ in old_ports)
            or producer_fields.intersection(aliases)
        ):
            dedup = tuple(dict.fromkeys(op.deps, False))
            return replace(op, deps=dedup) if dedup != op.deps else op
        deps = tuple(dict.fromkeys((aliases.get(dep, dep) for dep in (*op.deps, *controls)), False))
        control_edges = rewritten_control_edges(
            ports.control_edges.value_or(tuple(ControlEdgeRecord(NodeId(dep)) for dep in controls)),
            {source: (target,) for source, target in aliases.items()},
        )
        uses = consumer_value_uses(op, member_ids, values)
        existing = [PortBindingRecord(NodeId(producer), PortName(port))
                    for producer, port in old_ports if producer not in aliases]
        explicit_old = {producer for producer, _ in old_ports}
        target_counts: dict[str, int] = {}
        for use in uses:
            target = port_map.get(use)
            if target is not None:
                target_counts[target[0]] = target_counts.get(target[0], 0) + 1
        for member, output in uses:
            target = port_map.get((member, output))
            if target is None:
                continue
            available = values.get(member)
            primary = available[0].get("output") if available else None
            folded = (target_counts[target[0]] > 1 or len(replacement_ports[target[0]]) > 1)
            if output == primary and member not in explicit_old and member not in producer_fields and not folded:
                continue
            binding = PortBindingRecord(NodeId(target[0]), PortName(str(target[1])))
            if binding not in existing:
                existing.append(binding)

        def redirect(producer: Slot[NodeId], output: _ValueName | None = None) -> Slot[NodeId]:
            if not producer.present or producer.value.value not in aliases:
                return producer
            name = producer.value.value
            available = values.get(name)
            port = output if output is not None else (available[0]["output"] if available else None)
            target = port_map.get((name, port)) if port is not None else None
            return Slot.of(NodeId(target[0])) if target is not None else producer

        def redirect_geometry(geometry: TensorGeometry) -> TensorGeometry:
            if not geometry.producer.present or not geometry.producer_port.present:
                return geometry
            target = port_map.get((geometry.producer.value.value, geometry.producer_port.value.value))
            return replace(geometry, producer=Slot.of(NodeId(target[0])),
                           producer_port=Slot.of(PortName(str(target[1])))) if target is not None else geometry

        ports = replace(
            ports,
            activation_producer=redirect(ports.activation_producer),
            payload_producer=redirect(ports.payload_producer),
            topk_ids_producer=redirect(ports.topk_ids_producer, "topk_ids"),
            control_edges=Slot.of(control_edges) if control_edges else ports.control_edges,
            tensor_inputs=tuple(redirect_geometry(item) for item in ports.tensor_inputs),
            input_port_versions=tuple(redirect_geometry(item) for item in ports.input_port_versions),
            input_bindings=Slot.of(tuple(existing)) if old_ports or existing else ports.input_bindings,
        )
        if operands.present:
            old = operands.value
            operands = Slot.of(replace(
                old,
                activation_scale_producer=redirect(old.activation_scale_producer, "activation_scales"),
                group_list_producer=redirect(old.group_list_producer, "group_list"),
                inverse_index_producer=redirect(old.inverse_index_producer, "inverse_index"),
                operand_read_bytes=_move_access_slots(old.operand_read_bytes, uses, port_map),
            ))
        return replace(op, deps=deps, ports=ports, execution=replace(op.execution, operands=operands))

    result = []
    for op in ops:
        if op.op_id in replacements:
            result.append(rewire_node(replacements[op.op_id]))
            continue
        if op.op_id in removed:
            continue
        result.append(rewire_node(op))
    return result


def rewire_replacements(
    ops: Iterable[OpSpec], *, replacements: Mapping[str, OpSpec], aliases: Mapping[str, str],
    removed: Iterable[str], ports: Mapping[str, _ValueName | Mapping[_ValueName, _ValueName]],
) -> list[OpSpec]:
    """Apply one shared value map to any number of generic replacements."""
    values_by_id: dict[str, tuple[LoweringValue, ...]] = {}
    for candidate in ops:
        try:
            values_by_id[candidate.op_id] = produced_values(candidate)
        except ModelingError:
            values_by_id[candidate.op_id] = ()
    port_map: dict[_ValueUse, _PortTarget] = {}
    for old_id in set(replacements) | set(removed):
        fused = replacements.get(old_id)
        if fused is None:
            replacement_id = aliases.get(old_id)
            if replacement_id is not None:
                fused = replacements.get(replacement_id)
        if fused is None:
            continue
        fused_values = {value["output"]: value for value in produced_values(fused)}
        requested = ports.get(old_id)
        for value in values_by_id.get(old_id, ()):
            if isinstance(requested, dict):
                target_name = requested.get(value["output"], value["output"])
            else:
                target_name = requested or value["output"]
            target = fused_values.get(target_name)
            if target is not None:
                port_map[(old_id, value["output"])] = (
                    fused.op_id, target["output"], target)
    return rewire_value_graph(
        ops, replacements=replacements, aliases=aliases,
        removed=set(removed), port_map=port_map, values_by_id=values_by_id)


def rewire_replacement(
    ops: Iterable[OpSpec], *, replacement_key: str, fused: OpSpec,
    removed: Iterable[str], ports: Mapping[str, _ValueName],
) -> list[OpSpec]:
    """Generic-transform adapter for the shared replacement mapping."""
    removed = set(removed)
    aliases = {key: replacement_key for key in removed}
    aliases[replacement_key] = replacement_key
    values_by_id: dict[str, tuple[LoweringValue, ...]] = {}
    for candidate in ops:
        try:
            values_by_id[candidate.op_id] = produced_values(candidate)
        except ModelingError:
            values_by_id[candidate.op_id] = ()
    fused_values = {value["output"]: value for value in produced_values(fused)}
    port_map: dict[_ValueUse, _PortTarget] = {}
    for old in ops:
        if old.op_id != replacement_key and old.op_id not in removed:
            continue
        requested = ports.get(old.op_id)
        for value in values_by_id.get(old.op_id, ()):
            target_name = requested or value["output"]
            target = fused_values.get(target_name)
            if target is None and requested is None:
                target = next(iter(fused_values.values()), None)
            if target is not None:
                port_map[(old.op_id, value["output"])] = (
                    fused.op_id, target["output"], target)
    return rewire_value_graph(
        ops, replacements={replacement_key: fused}, aliases=aliases,
        removed=removed, port_map=port_map, values_by_id=values_by_id)
