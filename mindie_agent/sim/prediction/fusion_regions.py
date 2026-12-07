# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Fold typed fusion ownership and resolve subgraph dependency closure."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace

from mindie_agent.sim.ir.domain_types import CommunicatorId, NodeId, OpFamilyId
from mindie_agent.sim.ir.op_contracts import ControlEdgeRecord, OpPortContract, OpShardingContract
from mindie_agent.sim.ir.op_domain_contracts import (
    FusionBoundaryDeclaration,
    FusionOriginScope,
    StructureMembership,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract
from mindie_agent.sim.ir.total_values import JsonObject, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import project_json
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.structure_native import WireValue

from .structure_groups import group_wire_fields


def fold_fusion_execution(
    anchor: OpSpec, operands: Sequence[OpSpec], *, implementation: str = "",
) -> OpExecutionContract:
    """Retain ordered members and their subgraph ownership at the contraction."""
    if not operands:
        return anchor.execution

    origins: dict[str, FusionOriginScope] = {}
    sources: list[str] = []
    groups: dict[str, StructureMembership] = {}
    memberships: dict[str, StructureMembership] = {}
    entries: dict[str, StructureMembership] = {}
    for op in operands:
        execution = op.execution
        lowering = execution.lowering
        for origin in execution.fusion.fused_origin_scopes:
            origins.setdefault(origin.op_id, origin)
        origins[op.op_id] = FusionOriginScope(
            op.op_id, scope=lowering.structure_block, family=Slot.of(OpFamilyId(op.family)), recipe=Slot.of(op.recipe),
        )
        sources.extend(op.contraction_source_ids or (op.op_id,))
        for group in lowering.structure_subgraphs:
            previous = groups.setdefault(group.key, group)
            if previous != group:
                raise ModelingError(f"fusion_region_conflicting_subgraph_declaration:{group.key}")
        for group in lowering.structure_subgraph_memberships:
            memberships.setdefault(group.key, group)
        for group in lowering.structure_subgraph_entries:
            entries.setdefault(group.key, group)

    execution = anchor.execution
    if len(operands) > 1:
        boundary = FusionBoundaryDeclaration(
            implementation=Slot.of(implementation or anchor.recipe),
            replaced_occurrences=tuple({source: None for source in sources}),
            external_outputs=execution.fusion.fusion_external_outputs,
        )
        fusion = replace(
            execution.fusion, fusion_boundary=Slot.of(boundary),
            fused_origin_scopes=tuple(origins.values()), fused_members=tuple(op.op_id for op in operands),
            fusion_semantic_ids=boundary.replaced_occurrences, member_recipes=tuple(op.recipe for op in operands),
        )
    else:
        fusion = replace(execution.fusion, fused_origin_scopes=tuple(origins.values()))
    return replace(
        execution, fusion=fusion,
        lowering=replace(
            execution.lowering, structure_subgraphs=tuple(groups.values()),
            structure_subgraph_memberships=tuple(memberships.values()),
            structure_subgraph_entries=tuple(entries.values()),
        ),
    )


def fold_region_metadata_dict(
    operands: Sequence[OpSpec],
    *,
    primary_anchor_id: str | None = None,
    output_port_aliases: Mapping[str, WireValue] | None = None,
    extra: Sequence[tuple[str, WireValue]] | Mapping[str, WireValue] = (),
) -> dict[str, WireValue]:
    """Project a typed fold for callers that still emit the structure wire format."""
    if not operands:
        return dict(extra)
    anchor = next((op for op in operands if op.op_id == primary_anchor_id), operands[-1])
    execution = fold_fusion_execution(anchor, operands)
    lowering = execution.lowering
    by_key = {group.key: op for op in operands for group in op.execution.lowering.structure_subgraphs}
    fields: dict[str, WireValue] = {
        "fused_origin_scopes": [
            {"op_id": origin.op_id, "block": project_json(origin.scope),
             "family": project_json(origin.family), "recipe": project_json(origin.recipe)}
            for origin in execution.fusion.fused_origin_scopes
        ],
    }
    if len(operands) > 1:
        fields["absorbed_source_ops"] = execution.fusion.fusion_semantic_ids
    if lowering.structure_block.present:
        fields["structure_block"] = lowering.structure_block.value
    if lowering.structure_role.present:
        fields["structure_role"] = lowering.structure_role.value
    if lowering.structure_subgraph_memberships:
        fields["structure_subgraph_memberships"] = tuple(group.key for group in lowering.structure_subgraph_memberships)
    if lowering.structure_subgraph_entries:
        fields["structure_subgraph_entries"] = tuple(group.key for group in lowering.structure_subgraph_entries)
    if lowering.structure_subgraphs:
        fields["structure_subgraphs"] = [
            {**group_wire_fields(group, by_key[group.key]), "anchor": anchor.op_id}
            for group in lowering.structure_subgraphs
        ]
    if output_port_aliases:
        fields["output_port_aliases"] = tuple(output_port_aliases.items())
    fields.update(dict(extra))
    return fields


def fold_region_metadata(
    operands: Sequence[OpSpec],
    *,
    primary_anchor_id: str | None = None,
    output_port_aliases: Mapping[str, WireValue] | None = None,
    extra: Sequence[tuple[str, WireValue]] | Mapping[str, WireValue] = (),
) -> tuple[tuple[str, WireValue], ...]:
    """Return the structure wire projection as ordered field pairs."""
    return tuple(fold_region_metadata_dict(
        operands, primary_anchor_id=primary_anchor_id, output_port_aliases=output_port_aliases, extra=extra,
    ).items())


def resolve_subgraph_groups(
    ops: Sequence[OpSpec],
) -> Iterator[tuple[JsonObject, list[OpSpec]]]:
    """Yield declared subgraphs and their members in physical topological order."""
    declarations: dict[str, tuple[StructureMembership, OpSpec]] = {}
    seeds: dict[str, set[str]] = defaultdict(set)
    inputs: dict[str, set[str]] = defaultdict(set)
    by_id = {op.op_id: op for op in ops}
    positions = {op.op_id: index for index, op in enumerate(ops)}
    for op in ops:
        lowering = op.execution.lowering
        for group in lowering.structure_subgraphs:
            previous = declarations.setdefault(group.key, (group, op))
            if previous[0] != group:
                raise ModelingError("native_fusion_group_declaration_conflict:" + group.key)
        for group in lowering.structure_subgraph_memberships:
            seeds[group.key].add(op.op_id)
        for group in lowering.structure_subgraph_entries:
            inputs[group.key].update(op.deps)
    for key, (group, anchor) in declarations.items():
        members = seeds[key] | {item.value for item in group.member_ids if item.value in by_id}
        pending = list(members)
        while pending:
            current = pending.pop()
            for dependency in by_id[current].deps:
                if dependency in by_id and dependency not in inputs[key] and dependency not in members:
                    members.add(dependency)
                    pending.append(dependency)
        yield group_wire_fields(group, anchor), [by_id[item] for item in sorted(members, key=positions.__getitem__)]


__all__ = (
    "fold_fusion_execution",
    "fold_region_metadata",
    "fold_region_metadata_dict",
    "resolve_subgraph_groups",
)


def _retarget_contracts(
    op: OpSpec, src_pfx: str, dst_pfx: str, src_prev: str, dst_prev: str,
) -> tuple[OpPortContract, OpShardingContract, OpExecutionContract]:
    def name(value: str) -> str:
        return dst_prev if value == src_prev else value.replace(src_pfx, dst_pfx)

    def node(slot: Slot[NodeId]) -> Slot[NodeId]:
        if not slot.present:
            return slot
        raw = slot.value.value
        renamed = name(raw)
        return slot if renamed == raw else Slot.of(NodeId(renamed))

    def communicator(slot: Slot[CommunicatorId]) -> Slot[CommunicatorId]:
        if not slot.present:
            return slot
        raw = slot.value.value
        renamed = name(raw)
        return slot if renamed == raw else Slot.of(CommunicatorId(renamed))

    def tensor(geometry: TensorGeometry) -> TensorGeometry:
        producer = node(geometry.producer)
        return geometry if producer is geometry.producer else replace(geometry, producer=producer)

    def tensors(items: tuple[TensorGeometry, ...]) -> tuple[TensorGeometry, ...]:
        if not items:
            return items
        updated = tuple(map(tensor, items))
        return items if all(a is b for a, b in zip(items, updated, strict=True)) else updated

    ports = op.ports
    inputs, controls, link = ports.input_bindings, ports.control_edges, ports.producer_link
    new_inputs = inputs
    if inputs.present:
        updated_inputs = tuple(
            binding if (renamed := name(binding.producer.value)) == binding.producer.value
            else replace(binding, producer=NodeId(renamed))
            for binding in inputs.value
        )
        if any(a is not b for a, b in zip(inputs.value, updated_inputs, strict=True)):
            new_inputs = Slot.of(updated_inputs)
    new_controls = controls
    if controls.present:
        def _retarget_edge(edge: ControlEdgeRecord) -> ControlEdgeRecord:
            renamed = name(edge.predecessor.value)
            rew = node(edge.rewritten_from)
            if renamed == edge.predecessor.value and rew is edge.rewritten_from:
                return edge
            return replace(edge, predecessor=NodeId(renamed), rewritten_from=rew)

        updated_controls = tuple(map(_retarget_edge, controls.value))
        if any(a is not b for a, b in zip(controls.value, updated_controls, strict=True)):
            new_controls = Slot.of(updated_controls)
    new_link = link
    if link.present and (renamed_link := name(link.value.producer.value)) != link.value.producer.value:
        new_link = Slot.of(replace(link.value, producer=NodeId(renamed_link)))
    act_prod = node(ports.activation_producer)
    alias_of = node(ports.alias_of)
    payload_prod = node(ports.payload_producer)
    topk_prod = node(ports.topk_ids_producer)
    t_in = tensors(ports.tensor_inputs)
    t_out = tensors(ports.tensor_outputs)
    src_views = tensors(ports.source_views)
    native_views = tensors(ports.native_tensor_views)
    native_view = ports.native_tensor_view
    if native_view.present:
        updated_nv = tensor(native_view.value)
        if updated_nv is not native_view.value:
            native_view = Slot.of(updated_nv)
    in_vers = tensors(ports.input_port_versions)
    out_aliases = tensors(ports.output_port_aliases)
    if (
        new_inputs is not inputs or new_controls is not controls or new_link is not link
        or act_prod is not ports.activation_producer or alias_of is not ports.alias_of
        or payload_prod is not ports.payload_producer or topk_prod is not ports.topk_ids_producer
        or t_in is not ports.tensor_inputs or t_out is not ports.tensor_outputs
        or src_views is not ports.source_views or native_views is not ports.native_tensor_views
        or native_view is not ports.native_tensor_view
        or in_vers is not ports.input_port_versions or out_aliases is not ports.output_port_aliases
    ):
        ports = replace(
            ports, input_bindings=new_inputs, control_edges=new_controls, producer_link=new_link,
            activation_producer=act_prod, alias_of=alias_of, payload_producer=payload_prod,
            topk_ids_producer=topk_prod, tensor_inputs=t_in, tensor_outputs=t_out,
            source_views=src_views, native_tensor_views=native_views, native_tensor_view=native_view,
            input_port_versions=in_vers, output_port_aliases=out_aliases,
        )

    sharding = op.sharding
    coll_id = communicator(sharding.collective_id)
    rev_coll = communicator(sharding.reverse_of_collective)
    rev_parts = sharding.reverse_of_collective_parts
    new_rev_parts = rev_parts
    if rev_parts:
        updated_parts = tuple(
            value if (renamed := name(value.value)) == value.value else CommunicatorId(renamed)
            for value in rev_parts
        )
        if any(a is not b for a, b in zip(rev_parts, updated_parts, strict=True)):
            new_rev_parts = updated_parts
    if coll_id is not sharding.collective_id or rev_coll is not sharding.reverse_of_collective or new_rev_parts is not rev_parts:
        sharding = replace(
            sharding, collective_id=coll_id, reverse_of_collective=rev_coll,
            reverse_of_collective_parts=new_rev_parts,
        )

    execution = op.execution
    if execution.operands.present:
        operands = execution.operands.value
        act_scale = node(operands.activation_scale_producer)
        grp_list = node(operands.group_list_producer)
        inv_idx = node(operands.inverse_index_producer)
        segs = operands.activation_input_segments
        new_segs = segs
        if segs:
            updated_segs = tuple(
                seg if (renamed := name(seg.producer.value)) == seg.producer.value
                else replace(seg, producer=NodeId(renamed))
                for seg in segs
            )
            if any(a is not b for a, b in zip(segs, updated_segs, strict=True)):
                new_segs = updated_segs
        if (
            act_scale is not operands.activation_scale_producer
            or grp_list is not operands.group_list_producer
            or inv_idx is not operands.inverse_index_producer
            or new_segs is not segs
        ):
            execution = replace(execution, operands=Slot.of(replace(
                operands, activation_scale_producer=act_scale, group_list_producer=grp_list,
                inverse_index_producer=inv_idx, activation_input_segments=new_segs,
            )))
    fusion = execution.fusion
    if fusion.fusion_boundary.present:
        boundary = fusion.fusion_boundary.value
        fusion = replace(
            fusion,
            fusion_boundary=Slot.of(replace(boundary, replaced_occurrences=tuple(map(name, boundary.replaced_occurrences)))),
            fusion_semantic_ids=tuple(map(name, fusion.fusion_semantic_ids)),
            fused_members=tuple(map(name, fusion.fused_members)),
            fused_origin_scopes=tuple(replace(origin, op_id=name(origin.op_id)) for origin in fusion.fused_origin_scopes),
        )
        execution = replace(execution, fusion=fusion)
    return ports, sharding, execution


def retarget_layer_operator(
    op: OpSpec, *, src_pfx: str, src_layer: int, src_prev: str,
    dst_pfx: str, dst_layer: int, dst_prev: str,
) -> OpSpec:
    deps = tuple(dst_prev if dep == src_prev else dep.replace(src_pfx, dst_pfx) for dep in op.deps)
    ports, sharding, execution = _retarget_contracts(op, src_pfx, dst_pfx, src_prev, dst_prev)
    capture = op.capture
    if capture.present and capture.value.layer == Slot.of(src_layer):
        capture = Slot.of(replace(capture.value, layer=Slot.of(dst_layer)))
    return replace(
        op, op_id=op.op_id.replace(src_pfx, dst_pfx), deps=deps, layer=dst_layer,
        ports=ports, sharding=sharding, execution=execution, capture=capture,
    )


def retarget_layer_bindings(op: OpSpec, src_pfx: str, dst_pfx: str, src_prev: str, dst_prev: str) -> OpSpec:
    ports, sharding, execution = _retarget_contracts(op, src_pfx, dst_pfx, src_prev, dst_prev)
    if ports is op.ports and sharding is op.sharding and execution is op.execution:
        return op
    return replace(op, ports=ports, sharding=sharding, execution=execution)
