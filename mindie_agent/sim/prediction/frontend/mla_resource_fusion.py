# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Bind declared MLA prolog subgraphs and their explicit local cache traffic."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from graphlib import TopologicalSorter
from typing import TYPE_CHECKING

from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, PortName, domain_id_text
from mindie_agent.sim.ir.domain_types import NodeId, OpFamilyId
from mindie_agent.sim.ir.leaf_specs import prolog_vector_work
from mindie_agent.sim.ir.op_domain_contracts import (
    FusionBoundaryDeclaration,
    FusionPhaseDeclaration,
    TensorGeometry,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.packed_prolog import (
    PROFILE as PACKED_PROFILE,
)
from mindie_agent.sim.prediction.frontend.packed_prolog import validate_view
from mindie_agent.sim.prediction.frontend.packed_prolog import view as packed_view
from mindie_agent.sim.prediction.fusion_regions import resolve_subgraph_groups
from mindie_agent.sim.prediction.mechanism import Work
from mindie_agent.sim.prediction.program.implementation_audit import (
    capture_fusion_overlap,
)
from mindie_agent.sim.prediction.structure_groups import declared_mla_prolog
from mindie_agent.sim.prediction.values.rewrite import rewire_value_graph
from mindie_agent.sim.prediction.values.typed import produced_values
from mindie_agent.sim.prediction.values.uses import consumer_index, external_value_plan
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import JsonValue, project_json, wire_integer, wire_mapping
from mindie_agent.sim.schema.operators import OpSpec, full_operand_ports, replace_input_ports

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.frontend.packed_prolog import _PackedDeclaration
    from mindie_agent.sim.prediction.values.typed import LoweringValue

    _ConsumerIndex = tuple[dict[str, OpSpec], dict[str, list[tuple[int, OpSpec]]]]
    _PortMap = dict[tuple[str, str | int], tuple[str, str | int, LoweringValue]]


RECIPE = "declared_native_fusion"
_ROLE = "mla_prolog"
_ARCH35_PROFILE = "mla_prolog_arch35_split_m_n_ae923905"
_PROFILES = frozenset({"preserve_workspaces", PACKED_PROFILE, _ARCH35_PROFILE})
_INPUT_NORM_PORT = PortName("input_norm_weight")
_INPUT_NORM_PORTS = frozenset({"input_norm", "input_norm_weight", "weight_input_norm", "rmsnorm_gamma_input"})
_WEIGHTED_NORM_FAMILIES = frozenset({"rmsnorm", "rmsnorm_quant", "add_rmsnorm", "add_rmsnorm_quant", "layernorm"})


def _geometry_value(view: Mapping[str, JsonValue], key: str) -> int:
    value = view.get(key)
    return wire_integer(value, "native_fusion_invalid_geometry") if value is not None else 0


def _geometry_text(view: Mapping[str, JsonValue], key: str) -> str:
    value = view.get(key)
    return _require_dtype(value) if value is not None else ""


def _require_dtype(value: JsonValue) -> str:
    if isinstance(value, str):
        return value
    raise ModelingError("native_fusion_invalid_dtype")


def _validate_packed_group_view(view: Mapping[str, JsonValue]) -> None:
    token_dtype = _geometry_text(view, "token_dtype")
    cache_dtype = _geometry_text(view, "cache_dtype")
    latent_rank = _geometry_value(view, "latent_rank")
    rope_width = _geometry_value(view, "rope_width")
    expected = packed_view(latent_rank, rope_width, query_format=token_dtype, cache_dtype=cache_dtype)
    weight_dtypes = view.get("projection_weight_dtypes")
    declaration: _PackedDeclaration = {
        "latent_rank": latent_rank, "rope_width": rope_width,
        "token_dtype": token_dtype, "cache_dtype": cache_dtype,
        "projection_weight_dtypes": tuple(
            _require_dtype(dtype) for dtype in weight_dtypes
        ) if isinstance(weight_dtypes, (tuple, list)) else (),
        "absorbed_weight_dtype": _geometry_text(view, "absorbed_weight_dtype"),
        "norm_dtype": _geometry_text(view, "norm_dtype"),
        "query_norm_dtype": _geometry_text(view, "query_norm_dtype"),
    }
    if project_json(view.get("packed_cache")) == project_json(expected):
        declaration["packed_cache"] = expected
    validate_view(declaration)


def _resource_work(op: OpSpec) -> Work:
    extended = op.execution.lowering.resource_work
    if not extended.present and not op.execution.memory.mte1_bytes.present:
        return Work.from_op(op)
    terms = extended.value if extended.present else None
    matrix: dict[str, float] = {}
    for item in op.matrix_flops_typed:
        precision = item.dtype.value
        matrix[precision] = matrix.get(precision, 0.0) + item.flops
    if not matrix and op.flops:
        matrix[op.dtype] = op.flops
    resources = {
        "hbm": op.hbm_bytes, "mte2": op.mte2_bytes, "mte3": op.mte3_bytes,
        "vector": op.vector_ops, "link": op.link_bytes,
        "mte1": op.execution.memory.mte1_bytes.value_or(0.0),
    }
    if terms is not None:
        for resource, amount in (
            ("hbm", terms.hbm_read_bytes + terms.hbm_write_bytes), ("mte2", terms.mte2_aic_bytes + terms.mte2_aiv_bytes),
            ("mte3", terms.mte3_bytes), ("mte1", terms.mte1_bytes), ("vector", terms.total_aiv_ops),
            ("fixpipe", terms.fixpipe_bytes), ("link", terms.hccl_bytes), ("l2", terms.l2_bytes),
        ):
            if amount:
                resources[resource] = resources.get(resource, 0.0) + amount
        for term in terms.extended:
            resources[term.pipe] = resources.get(term.pipe, 0.0) + term.amount
    return Work(matrix, {role: value for role, value in resources.items() if value})


def _local_cache_traffic(
    members: Sequence[OpSpec], view: Mapping[str, JsonValue], external: set[str],
) -> tuple[tuple[OpSpec, ...], float, float]:
    norm = next(op for op in members if op.recipe == "kv_norm")
    store = next(op for op in members if op.recipe == "kv_store")
    rotary = next((op for op in members if op.recipe == "rotary"), None)
    latent = _geometry_value(view, "latent_rank")
    rope = _geometry_value(view, "rope_width")
    latent_read = min(store.mte2_bytes * latent / max(1, latent + rope), norm.mte3_bytes, store.mte2_bytes)
    transfers = [(norm, latent_read)]
    if rotary is not None:
        transfers.append((rotary, min(rotary.mte3_bytes, store.mte2_bytes - latent_read)))
    writes = dict.fromkeys((op.op_id for op in members), 0.0)
    writes.update({op.op_id: amount for op, amount in transfers if op.op_id not in external})
    reads = sum(amount for _, amount in transfers)
    adjusted = tuple(replace(
        op, hbm_bytes=op.hbm_bytes - writes[op.op_id] - (reads if op is store else 0),
        mte3_bytes=op.mte3_bytes - writes[op.op_id],
        mte2_bytes=op.mte2_bytes - (reads if op is store else 0),
    ) for op in members)
    return adjusted, reads, sum(writes.values())


def _profile(options: Mapping[str, JsonValue]) -> str:
    roles = options.get("roles")
    if roles not in ((_ROLE,), [_ROLE]) or options.get("program_profiles") or options.get("program_options"):
        raise ModelingError("native_fusion_requires_typed_leaf_for_selected_roles")
    traffic = options.get("traffic_profile", "preserve_workspaces")
    if isinstance(traffic, Mapping):
        traffic = traffic.get(_ROLE, "preserve_workspaces")
    if not isinstance(traffic, str) or traffic not in _PROFILES:
        raise ModelingError("native_fusion_traffic_profile_unknown")
    return traffic


def _prolog_input_views(
    members: Sequence[OpSpec], member_ids: Mapping[str, int],
) -> tuple[tuple[TensorGeometry, ...], tuple[TensorGeometry, ...]]:
    tensor_inputs: dict[TensorGeometry, None] = {}
    source_views: dict[TensorGeometry, None] = {}
    for member in members:
        ports = member.ports
        call = member.execution.lowering.native_call
        declared = (*ports.tensor_inputs, *ports.source_views, *(call.value.inputs if call.present else ()))
        input_norms = tuple(view for view in declared if view.port.value in _INPUT_NORM_PORTS)
        pointwise = member.execution.pointwise
        absorbs_norm = pointwise.norm_has_weight.value_or(member.family in _WEIGHTED_NORM_FAMILIES) and (
            member.recipe == "input_norm" or any(
                source_id.rsplit(".", 1)[-1] in {"norm1", "input_norm"} for source_id in member.contraction_source_ids
            )
        )
        if absorbs_norm and not input_norms:
            gamma = next((view for view in declared if view.port.value in {"gamma", "weight"}), None)
            if gamma is None:
                width = pointwise.reduction_width.value_or(member.local_shape[-1] if member.local_shape else 0)
                dtype = member.quant.norm_weight_dtype.value_or(DTypeCode(member.dtype))
                gamma = TensorGeometry(
                    _INPUT_NORM_PORT, Slot.of(dtype), Slot.of((width,)), producer=Slot.of(NodeId(member.op_id)),
                )
            input_norms = (replace(gamma, port=_INPUT_NORM_PORT),)
        for view in input_norms:
            source_views[view] = None
            if domain_id_text(view.producer) in member_ids:
                view = replace(view, producer=EMPTY_SLOT, producer_port=EMPTY_SLOT)
            tensor_inputs[view] = None
        for view in ports.tensor_inputs:
            producer = domain_id_text(view.producer)
            if producer and producer not in member_ids and view.port.value not in _INPUT_NORM_PORTS:
                tensor_inputs[view] = None
    return tuple(tensor_inputs), tuple(source_views)


def lower_native_fusions(
    ops: tuple[OpSpec, ...], runtime: Software, options: Mapping[str, JsonValue],
    *, public_outputs: tuple[str, ...] = (), binding_required: bool = True,
) -> tuple[OpSpec, ...]:
    """Contract the declared MLA group with one launch and the retained phase DAG."""
    profile = _profile(options)
    groups = tuple((declaration, members) for declaration, members in resolve_subgraph_groups(ops)
                   if declaration["role"] == _ROLE)
    eligible = tuple(
        (group, members) for group, members in groups
        if group.get("native_fusion_eligible", True) is not False
    )
    if not eligible:
        if not binding_required or groups or runtime.parallel.pp > 1 or all(
            op.phase in {"draft", "draft_prefill"} or op.family == "native_fusion" for op in ops
        ):
            return ops
        raise ModelingError("native_fusion_selected_roles_unmatched:mla_prolog")
    build_consumer_index: Callable[[tuple[OpSpec, ...]], _ConsumerIndex] = consumer_index
    consumers = build_consumer_index(ops)
    original_by_id = {op.op_id: op for op in ops}
    values_by_id = {op.op_id: produced_values(op) for op in ops}
    aliases: dict[str, str] = {}
    replacements: dict[str, OpSpec] = {}
    ports: _PortMap = {}
    for group, members in eligible:
        ids = {op.op_id: index for index, op in enumerate(members)}
        if ids.keys() & aliases.keys():
            raise ModelingError("native_fusion_selected_groups_overlap")
        if len({(op.stage, op.phase, op.stream) for op in members}) != 1:
            raise ModelingError("native_fusion_crosses_stage_phase_or_stream")
        capture = capture_fusion_overlap(members, kind="native_fusion")["capture"]
        captured, segment = capture["graph_captured"], capture["graph_segment"]
        if captured == "mixed" or segment == "mixed":
            raise ModelingError("native_fusion_crosses_graph_capture_boundary")
        if (captured is not None and type(captured) is not bool
                or segment is not None and (type(segment) is not int or segment < 0)):
            raise ModelingError("native_fusion_invalid_capture_assignment")
        if any(op.source_boundary or op.link_bytes for op in members):
            raise ModelingError("native_fusion_source_call_or_collective_requires_own_plan")
        external = external_value_plan(ops, members, values_by_id,
                                 public_outputs=public_outputs, consumer_map=consumers)
        view = group["tensor_view"]
        adjusted: Sequence[OpSpec] = members
        if profile in {PACKED_PROFILE, _ARCH35_PROFILE}:
            if not isinstance(view, Mapping):
                raise ModelingError("native_fusion_tensor_view_invalid")
            view_record = wire_mapping(project_json(view), "native_fusion_tensor_view_invalid")
            if profile == PACKED_PROFILE:
                _validate_packed_group_view(view_record)
            else:
                adjusted, _, _ = _local_cache_traffic(members, view_record, set(external["member_ids"]))
        anchor = members[-1]
        key = group["key"]
        if not isinstance(key, str):
            raise ModelingError("native_fusion_group_key_invalid")
        op_id = key + ".native"
        work = Work()
        for phase in adjusted:
            work += _resource_work(phase)
        deps = tuple({dep: None for op in members for dep in op.deps if dep not in ids})
        returns: list[str] = []
        for port in external["returns"]:
            if not isinstance(port, str):
                raise ModelingError(f"native_fusion_return_port_requires_name:{port}")
            returns.append(port)
        lowering = replace(
            anchor.execution.lowering, structure_subgraphs=(),
            structure_subgraph_entries=(), structure_subgraph_memberships=(),
        )
        prolog = next((declared_mla_prolog(declaration) for member in members
                       for declaration in member.execution.lowering.structure_subgraphs
                       if declaration.key == key), EMPTY_SLOT)
        attention = anchor.execution.attention
        quant = anchor.quant
        if prolog.present and prolog.value.call.present:
            prolog_view = prolog.value
            native_vector_ops = sum(prolog_vector_work(prolog_view.call.value.geometry))
            resources = dict(work.resources)
            resources["vector"] = max(resources.get("vector", 0.0), native_vector_ops)
            work = Work(work.matrix, resources)
            attention = replace(attention, attention_contract=prolog_view.call)
            lowering = replace(lowering, native_kind=Slot.of(prolog_view.call.value.abi),
                               native_implementation=EMPTY_SLOT, program_kind=EMPTY_SLOT)
            quant = replace(quant, weight_dtype=Slot.of(DTypeCode(prolog_view.projection_weight_dtypes[0])),
                            norm_parameter_dtype=Slot.of(DTypeCode(prolog_view.norm_dtype)),
                            query_dtype=Slot.of(DTypeCode(prolog_view.query_norm_dtype)),
                            kv_cache_dtype=Slot.of(DTypeCode(prolog_view.cache_dtype)))
        outputs = tuple(TensorGeometry(
            PortName(str(value["port"])), Slot.of(DTypeCode(value["dtype"])), Slot.of(tuple(value["logical_shape"])),
        ) for value in external["values"])
        inputs, input_norm_views = _prolog_input_views(members, ids)
        input_views = (*(
            view for view in anchor.ports.tensor_inputs
            if domain_id_text(view.producer) not in ids and view.port.value not in _INPUT_NORM_PORTS
        ), *inputs)
        source_views = (*(
            view for view in anchor.ports.source_views
            if domain_id_text(view.producer) not in ids and view.port.value not in _INPUT_NORM_PORTS
        ), *input_norm_views)
        fused = work.apply(replace(
            anchor, op_id=op_id, family="native_fusion", recipe=RECIPE, deps=deps,
            source_boundary="kernel", coverage="declared_native_resource_phases", returns=tuple(returns),
            ports=replace(anchor.ports, tensor_outputs=outputs, native_tensor_view=EMPTY_SLOT,
                          tensor_inputs=tuple({view: None for view in input_views}), source_views=source_views),
            execution=replace(anchor.execution, lowering=lowering, attention=attention), quant=quant,
            precision_abi=EMPTY_SLOT, kernel_binding=EMPTY_SLOT, owner_schedule=EMPTY_SLOT,
        ))
        operands = tuple((producer, port) for member in members
                         for producer, port in full_operand_ports(member, original_by_id)
                         if producer not in ids)
        fusion = replace(
            anchor.execution.fusion,
            fusion_group_key=Slot.of(key), fusion_role=Slot.of(op_enums.parse_fusion_role(_ROLE)),
            fusion_semantic_ids=tuple(ids), member_recipes=tuple(phase.recipe for phase in adjusted),
            fusion_external_outputs=external["member_ids"],
            fusion_boundary=Slot.of(FusionBoundaryDeclaration(
                implementation=Slot.of(RECIPE), replaced_occurrences=tuple(ids),
                external_outputs=external["member_ids"], output_ports=tuple(PortName(port) for port in returns),
            )),
            fusion_phases=tuple(FusionPhaseDeclaration(
                name=phase.op_id, source_id=Slot.of(NodeId(phase.op_id)), family=Slot.of(OpFamilyId(phase.family)),
                recipe=Slot.of(phase.recipe), phase=Slot.of(op_enums.parse_fusion_phase(phase.phase)), ordinal=Slot.of(i),
                flops=Slot.of(phase.flops), hbm_bytes=Slot.of(phase.hbm_bytes),
                vector_ops=Slot.of(phase.vector_ops), link_bytes=Slot.of(phase.link_bytes),
                shape=Slot.of(phase.local_shape),
            ) for i, phase in enumerate(adjusted)),
        )
        fused = replace_input_ports(fused.with_execution(replace(fused.execution, fusion=fusion)), operands)
        aliases.update(dict.fromkeys(ids, op_id))
        replacements[members[0].op_id] = fused
        ports.update({(v["member"], v["output"]): (op_id, v["port"], v) for v in external["values"]})
    result = rewire_value_graph(ops, replacements=replacements, aliases=aliases,
                                removed=set(aliases), port_map=ports, values_by_id=values_by_id)
    by_id = {op.op_id: op for op in result}
    order = TopologicalSorter({key: tuple(dep for dep in op.deps if dep in by_id) for key, op in by_id.items()})
    return tuple(by_id[key] for key in order.static_order())
