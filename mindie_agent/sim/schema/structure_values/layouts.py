# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Declared operator layouts, views and state values.

[Role] Project native layouts, source views and operator-specific value facts.
[Invariants] Preserve producer ports, state and representation attributes from declared declaration.
[Timeouts & Locks] Bounded by operator metadata and input ports. No I/O, waits or locks.
[Side-Effect Policy] Builds structural facts from the operator and producer records.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TypeAlias

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, Slot
from mindie_agent.sim.schema.json_wire import project_json
from mindie_agent.sim.schema.structure_native import (
    NULL,
    Contract,
    LayoutDeclaration,
    StructureOperator,
    ValueDeclarations,
    WireFields,
    WireMap,
    WireValue,
    is_wire_array,
    wire_array,
    wire_field,
    wire_int,
    wire_map,
    wire_number,
    wire_shape,
    wire_text,
    wire_truth,
)

from .records import (
    AttentionProjection,
    AuditProjection,
    LayoutProjection,
    ValueProjection,
    ValueRecord,
    _first_wire,
    _nbytes,
    _port_name,
    _shape,
    _typed_record_value,
    _value,
    _value_attrs,
    _wire_records,
)


@dataclass(frozen=True, slots=True)
class ValueContext:
    """Already-declared producer outputs and source views for one projection."""

    outputs_by_id: Mapping[str, Sequence[WireMap]]
    source_layouts_by_id: Mapping[str, tuple[LayoutDeclaration, ...]]
    produced: Sequence[WireMap]
    producer_inputs: Sequence[WireMap]


EMPTY_VALUE_CONTEXT = ValueContext(MappingProxyType({}), MappingProxyType({}), (), ())



_EXPLICIT_LAYOUT_KINDS = frozenset({
    "native_tensor_abi", "layernorm_active", "attention_active_qkv",
    "sparse_attention_active", "quant_lightning_indexer_active",
    "lightning_indexer_active", "attention_paged_active_qkv",
    "attention_paged_mla_qk_rope", "mla_prolog_active", "dynamic_quant_active",
    "add_rmsnorm_dynamic_quant_active", "rmsnorm_mxquant_active",
})


def _layout_hint(operator: StructureOperator) -> str | JsonNull:
    return "strided" if operator.layout in ("contiguous", "strided") else NULL


def _input_ports(declaration: ValueDeclarations) -> list[WireMap]:
    ports = []
    for record in _wire_records(declaration.fused_origin_scopes):
        if wire_field(record, "kind") == "input_ports":
            for port in _wire_records(wire_field(record, "ports")):
                if port not in ports:
                    ports.append(port)
    return ports


def _metadata_boundary(declaration: ValueDeclarations) -> Slot[WireMap]:
    for record in reversed(_wire_records(declaration.fused_origin_scopes)):
        if wire_field(record, "kind") in {"transform_boundary", "native_fusion_boundary",
                                  "activation_materialization"}:
            boundary = wire_field(record, "boundary")
            if isinstance(boundary, Mapping):
                return Slot.of(boundary)
    return declaration.transform_boundary


def _audit_inputs(
    operator: StructureOperator, boundary: WireMap, typed: WireMap,
) -> tuple[list[WireMap], list[WireMap]]:
    if wire_truth(wire_field(boundary, "inputs")):
        return _wire_records(boundary["inputs"]), []
    if wire_truth(wire_field(typed, "operands")):
        return _wire_records(typed["operands"]), []
    candidates = _wire_records(_first_wire(wire_field(boundary, "typed_inputs"), wire_field(typed, "inputs")))
    deps = set(operator.deps)
    actual = [record for record in candidates
              if wire_text(wire_field(record, "producer")) in deps
              and wire_text(wire_field(record, "role")) in {"activation", "input"}]
    if not actual:
        actual = [record for record in candidates
                  if wire_truth(wire_field(record, "producer"))
                  and wire_text(wire_field(record, "role")) in {"activation", "input"}]
    declarations = [record for record in candidates if record not in actual]
    return actual, declarations


def _audit_projection(operator: StructureOperator, boundary: WireMap) -> AuditProjection:
    op_id = operator.op_id
    typed = wire_map(wire_field(boundary, "typed"))
    raw_inputs, declaration_inputs = _audit_inputs(operator, boundary, typed)
    raw_outputs = _wire_records(_first_wire(wire_field(boundary, "typed_outputs"), wire_field(typed, "external_outputs")))
    inputs = [_typed_record_value(record, "input", name=f"input{index}", op_id=op_id)
              for index, record in enumerate(raw_inputs)]
    for value, record in zip(inputs, raw_inputs, strict=True):
        if wire_truth(wire_field(record, "consumer")) and wire_field(record, "consumer") != op_id:
            _value_attrs(value)["declared_consumer"] = record["consumer"]
            _value_attrs(value)["consumer"] = op_id
            _value_attrs(value)["consumer_basis"] = "producer_dependency"
    outputs = [_typed_record_value(record, "output", name=wire_field(record, "output"),
                                   op_id=op_id)
               for record in raw_outputs]
    declared = []
    seen = {(wire_text(value["producer"]), _port_name(value["output"])) for value in (*inputs, *outputs)}
    for record in declaration_inputs:
        value = _typed_record_value(record, wire_text(wire_field(record, "role")) or "parameter",
                                    name=_port_name(wire_field(record, "output")) or wire_field(record, "field"),
                                    op_id=op_id)
        _value_attrs(value)["declaration_only"] = True
        if value["output"] in [item["output"] for item in outputs] and (
                value["producer"] != op_id):
            _value_attrs(value)["conflict_with_output"] = True
        key = (wire_text(value["producer"]), _port_name(value["output"]))
        if key not in seen:
            declared.append(value)
            seen.add(key)
    for record in _wire_records(wire_field(typed, "internal")):
        key = (wire_text(wire_field(record, "producer")), _port_name(wire_field(record, "output")))
        if key in seen:
            continue
        value = _typed_record_value(record, "internal", name=wire_field(record, "output"),
                                    op_id=op_id)
        _value_attrs(value)["internal"] = True
        declared.append(value)
        seen.add(key)
    for record in _wire_records(wire_field(typed, "inputs")):
        value = _typed_record_value(record, wire_text(wire_field(record, "role")) or "parameter",
                                    name=wire_field(record, "field"), op_id=op_id)
        _value_attrs(value)["declaration_only"] = True
        declared.append(value)
    roles = dict(wire_map(wire_field(boundary, "typed_roles")))
    roles.update(wire_map(wire_field(typed, "roles")))
    for role, records in roles.items():
        if role in {"input", "output"}:
            continue
        for record in _wire_records(records):
            field = _port_name(wire_field(record, "field"), role)
            key = (op_id, field)
            if key in seen:
                continue
            declared.append(_value(
                f"{role}:{field}", role, producer=op_id, output=field,
                dtype=wire_field(record, "dtype"), shape=wire_field(record, "shape"),
                layout_kind=wire_text(wire_field(record, "layout_kind")) or "strided",
                attrs={"source": f"{op_id}:typed_roles.{role}.{field}",
                       "declared_contract": "typed_role"},
                contract="typed_role"))
            seen.add(key)
    external_outputs = _first_wire(wire_field(boundary, "external_outputs"),
                                   wire_field(typed, "external_ports"),
                                   [value["output"] for value in outputs])
    return {
        "inputs": inputs, "outputs": outputs, "declared": declared,
        "external_outputs": list(wire_array(external_outputs)),
        "external_ports": list(wire_array(wire_field(typed, "external_ports"))),
        "external_consumers": list(wire_array(wire_field(boundary, "external_consumers"))),
        "field_dispositions": list(wire_array(wire_field(boundary, "field_dispositions"))),
        "selection": wire_field(boundary, "selection"),
        "basis": "typed_records",
    }


def _layout_value(
    name: str, role: str, *, producer: str, output: WireValue, dtype: WireValue,
    layout: LayoutDeclaration, attrs: WireMap, materialized: bool = True, contract: str = "declared_view",
) -> ValueRecord:
    return _value(
        name, role, producer=producer, output=output, dtype=dtype,
        shape=layout.shape.value if layout.shape.present else NULL, storage_shape=layout.storage_shape.value if layout.storage_shape.present else NULL,
        strides=layout.strides.value if layout.strides.present else NULL, offset=layout.offset,
        layout_kind="strided", attrs=attrs, materialized=materialized,
        contract=contract)


def _view_values(operator: StructureOperator, context: ValueContext) -> Slot[LayoutProjection]:
    source = operator.values.source_layout
    target = operator.values.target_layout
    if not source.present and not target.present:
        return EMPTY_SLOT
    op_id = operator.op_id
    deps = operator.deps
    native = operator.values.native_source
    common = {
        "materialization_reason": operator.values.materialization_reason,
        "source_output": operator.values.source_output,
        "native_source": {key: wire_field(native, key) for key in
                          ("repository", "revision", "path", "sha256", "symbol",
                           "source_state") if wire_truth(wire_field(native, key))},
    }
    inputs: list[ValueRecord] = []
    outputs: list[ValueRecord] = []
    gaps: list[WireFields] = []
    producer = ""
    producer_output = _port_name(operator.values.source_output, "source")
    producer_basis = "unresolved"
    if source.present and len(deps) == 1:
        resolved = _producer_inputs(operator, context)
        if len(resolved) == 1 and resolved[0]["producer"]:
            producer = wire_text(resolved[0]["producer"])
            producer_output = _port_name(resolved[0]["output"], producer_output)
            producer_basis = "single_declared_dependency"
    if source.present:
        inputs.append(_layout_value(
            "source_view", "input", producer=producer,
            output=producer_output,
            dtype=wire_text(operator.precision.input_format) or operator.dtype,
            layout=source.value,
            attrs={**common, "source": "operator.metadata.source_layout",
                   "layout_source": "declared_source_layout",
                   "producer_basis": producer_basis,
                   "producer_unresolved": not bool(producer),
                   "view": "source"}))
        if not producer:
            gaps.append({"code": "source_view_producer_unresolved",
                         "detail": {"op_id": op_id, "deps": list(deps),
                                    "source_output": operator.values.source_output}})
    else:
        gaps.append({"code": "view_source_layout_missing",
                     "detail": {"op_id": op_id}})
    if target.present:
        outputs.append(_layout_value(
            "target_view", "output", producer=op_id, output="output",
            dtype=wire_text(operator.precision.output_format) or operator.dtype,
            layout=target.value,
            attrs={**common, "source": "operator.metadata.target_layout",
                   "layout_source": "declared_target_layout",
                   "view": "target"}))
    else:
        gaps.append({"code": "view_target_layout_missing",
                     "detail": {"op_id": op_id}})
    result: LayoutProjection = {"inputs": inputs, "outputs": outputs, "declared": [],
                                "basis": "declared_view", "gaps": gaps}
    return Slot.of(result)


def _producer_inputs(operator: StructureOperator, context: ValueContext) -> list[ValueRecord]:
    records = context.producer_inputs
    return [_typed_record_value(record, "input", name=wire_text(wire_field(record, "role")) or "input",
                                op_id=operator.op_id)
            for record in records]


def _swiglu_values(
    operator: StructureOperator, contract: Contract, context: ValueContext,
) -> LayoutProjection:
    op_id = operator.op_id
    shape, dtype = _shape(contract[1]), contract[2]
    output = _value("output", "output", producer=op_id, dtype=dtype, shape=shape,
                    storage_shape=shape, layout_kind=_layout_hint(operator),
                    attrs={"source": "contract[1:3]", "shape_basis": "swiglu_output"},
                    contract="swiglu_semantic_output")
    inputs = _producer_inputs(operator, context)
    gaps: list[WireFields] = []
    if not inputs:
        rows = shape[0] if isinstance(shape, list) and shape else NULL
        width = shape[-1] if isinstance(shape, list) and shape else NULL
        read = operator.values.read_bytes_override.value_or(operator.values.read_bytes)
        dtype_bytes = _nbytes(dtype, [1])
        input_width: Slot[int] = EMPTY_SLOT
        read_count = wire_number(read)
        if (isinstance(rows, int) and rows and read_count.present and read_count.value
                and isinstance(dtype_bytes, float) and dtype_bytes):
            unit = read_count.value / (rows * dtype_bytes)
            if float(unit).is_integer():
                input_width = Slot.of(int(unit))
        basis = "declared_read_bytes"
        if (not input_width.present and isinstance(width, int) and width
                and operator.values.activation_kind == "silu"):
            input_width = Slot.of(2 * width)
            basis = "swiglu_gate_up_width_2x"
        if isinstance(rows, int) and rows and input_width.present and input_width.value:
            inputs = [_value(
                "input", "input", producer="",
                output="output", dtype=wire_text(operator.precision.input_format) or operator.dtype,
                shape=[rows, input_width.value], storage_shape=[rows, input_width.value],
                layout_kind=_layout_hint(operator),
                attrs={"source": "swiglu_declared_geometry", "shape_basis": basis},
                contract="declared_operand_value")]
        else:
            gaps.append({"code": "swiglu_input_unresolved",
                         "detail": {"rows": rows, "output_width": width,
                                    "read_bytes": read}})
    if inputs and not inputs[0].get("producer"):
        gaps.append({"code": "swiglu_input_producer_unresolved",
                     "detail": {"deps": list(operator.deps)}})
    return {"inputs": inputs, "outputs": [output], "declared": [],
            "basis": "contract+producer" if inputs else "contract",
            "gaps": gaps}


def _source_layout_producer(
    operator: StructureOperator, layout: LayoutDeclaration, context: ValueContext,
) -> str:
    if not layout.storage_shape.present or not layout.storage_shape.value:
        return ""
    target_elements = math.prod(layout.storage_shape.value)
    matches = []
    for dep in operator.deps:
        for candidate in context.source_layouts_by_id.get(dep, ()):
            storage = candidate.storage_shape.value_or(())
            if (target_elements and storage
                    and math.prod(storage) == target_elements):
                if dep not in matches:
                    matches.append(dep)
                break
    return matches[0] if len(matches) == 1 else ""


def _source_view_value(
    name: str, role: str, *, producer: str, output: str, dtype: WireValue, layout: LayoutDeclaration,
    contract_shape: Sequence[int], source_index: int, producer_basis: str = "",
    output_unresolved: bool = False, root_version: WireValue = NULL,
) -> ValueRecord:
    shape = _shape(layout.shape.value if layout.shape.present else NULL)
    storage = _shape(layout.storage_shape.value if layout.storage_shape.present else NULL)
    attrs: WireFields = {
        "source": f"operator.metadata.source_layouts[{source_index}]",
        "shape_basis": "declared_source_layout",
        "source_layout_index": source_index,
        "contract_shape": list(contract_shape) if contract_shape else NULL,
        "shared_storage": True,
        "separate_materialization": False,
        "producer_basis": producer_basis,
        "producer_unresolved": not bool(producer),
        "producer_output_unresolved": output_unresolved,
        "root_storage_shape": list(storage) if isinstance(storage, list) and storage else NULL,
        "root_storage_bytes": _nbytes(dtype, storage),
        "root_producer": producer,
        "root_output": output,
        "root_state_version": root_version,
    }
    return _value(
        name, role, producer=producer, output=output, dtype=dtype,
        shape=shape, storage_shape=storage, strides=layout.strides.value if layout.strides.present else NULL,
        offset=layout.offset, layout_kind="strided", attrs=attrs,
        materialized=True, contract="declared_source_view", write_bytes=0.0)


def _recurrent_values(
    operator: StructureOperator, contract: Contract, context: ValueContext,
) -> LayoutProjection:
    op_id = operator.op_id
    tokens, key_heads, heads, dk, dv = wire_shape(contract[1]).value
    state_dtype = contract[3]
    dtype = operator.dtype or operator.precision.input_format
    layouts = operator.values.source_layouts
    q_shape = [tokens, key_heads, dk]
    k_shape = [tokens, key_heads, dk]
    v_shape = [tokens, heads, dv]
    operand_unresolved = []

    def operand(
        name: str, role: str, shape: list[int], layout: Slot[LayoutDeclaration] = EMPTY_SLOT,
        source_index: int = 0,
    ) -> ValueRecord:
        if layout.present:
            producer = _source_layout_producer(operator, layout.value, context)
            root_version: WireValue = NULL
            for root in context.outputs_by_id.get(producer, ()):
                if wire_field(root, "output") == "output":
                    root_version = wire_field(root, "state_version")
                    break
            return _source_view_value(
                name, role, producer=producer, output=("output" if producer else ""),
                dtype=dtype, layout=layout.value, contract_shape=shape,
                source_index=source_index,
                producer_basis=("shared_source_layout" if producer else
                                "unresolved"),
                output_unresolved=not bool(producer),
                root_version=root_version)
        producer = ""
        if context.source_layouts_by_id:
            operand_unresolved.append(name)
        return _value(
            name, role, producer=producer, output="output", dtype=dtype,
            shape=shape, layout_kind=_layout_hint(operator),
            attrs={"source": "contract[1]",
                   "shape_basis": "recurrent_declared_geometry",
                   "producer_unresolved": True},
            contract="declared_operand_value")

    q = operand("query", "input", q_shape,
                Slot.of(layouts[0]) if len(layouts) > 0 else EMPTY_SLOT, 0)
    k = operand("key", "input", k_shape,
                Slot.of(layouts[1]) if len(layouts) > 1 else EMPTY_SLOT, 1)
    v = operand("value", "input", v_shape,
                Slot.of(layouts[2]) if len(layouts) > 2 else EMPTY_SLOT, 2)
    declared_state, _ = _state_facts(operator)
    state = wire_map(declared_state)
    layout = wire_field(state, "state_layout")
    raw_active_slots = wire_field(state, "active_slots")
    active_count: Slot[int] = EMPTY_SLOT
    if is_wire_array(raw_active_slots):
        active_count = Slot.of(len(raw_active_slots))
    elif wire_field(state, "slots") is not NULL:
        active_count = Slot.of(wire_int(state["slots"]))
    raw_capacity = wire_field(state, "state_capacity")
    capacity: int | JsonNull = (
        raw_capacity if isinstance(raw_capacity, int)
        and not isinstance(raw_capacity, bool) and raw_capacity >= 1 else NULL
    )
    active_shape: list[int] | JsonNull = NULL
    if active_count.present and layout == "V,K":
        active_shape = [active_count.value, heads, dv, dk]
    elif active_count.present and layout == "K,V":
        active_shape = [active_count.value, heads, dk, dv]
    capacity_shape: list[int] | JsonNull = NULL
    if active_shape is not NULL and capacity is not NULL:
        capacity_shape = [capacity, *active_shape[1:]]
    state_attrs = {
        "source": "operator.metadata.gdn_state_contract",
        "shape_basis": "declared_state_layout",
        "state_layout": layout, "active_slots": wire_field(state, "active_slots"),
        "state_capacity": capacity,
        "state_capacity_lower_bound": wire_field(state, "state_capacity_lower_bound"),
        "targets": wire_field(state, "targets"),
        "slot_indices": wire_field(state, "slot_indices"),
        "slot_source": wire_field(state, "slot_source"),
        "publish_point": wire_field(state, "publish_point"),
        "read_versions": wire_field(state, "read_versions"),
        "capacity_basis": ("declared_state_capacity" if capacity is not NULL
                           else "capacity_not_declared"),
    }
    output = _value("output", "output", producer=op_id, output="output", dtype=dtype,
                    shape=v_shape, layout_kind=_layout_hint(operator),
                    attrs={"source": "contract[1]",
                           "shape_basis": "recurrent_declared_geometry"},
                    contract="recurrent_semantic_output")
    state_value = _value(
        "state", "input", producer="", output="state", dtype=state_dtype,
        shape=active_shape, storage_shape=capacity_shape,
        storage_unknown=capacity_shape is NULL,
        layout_kind=wire_text(layout) or NULL, attrs=state_attrs,
        contract="declared_state_value")
    state_out = _value(
        "state_out", "output", producer=op_id, output="state", dtype=state_dtype,
        shape=active_shape, storage_shape=capacity_shape,
        storage_unknown=capacity_shape is NULL,
        layout_kind=wire_text(layout) or NULL,
        attrs={**state_attrs, "commit_versions": wire_field(state, "commit_versions")},
        contract="declared_state_value")
    gaps: list[WireFields] = []
    if active_shape is NULL:
        gaps.append({"code": "state_shape_not_declared",
                     "detail": {"state_layout": layout,
                                "active_slots": wire_field(state, "active_slots"),
                                "heads": heads, "dk": dk, "dv": dv}})
    if operand_unresolved:
        gaps.append({"code": "operand_producer_unresolved",
                     "detail": {"operands": operand_unresolved,
                                "effect": "no unique source_layout producer"}})
    if any(not value["producer"] for value in (q, k, v)):
        gaps.append({"code": "source_view_producer_unresolved",
                     "detail": {"operands": [value["name"] for value in (q, k, v)
                                             if not value["producer"]]}})
    if capacity_shape is NULL:
        gaps.append({"code": "state_capacity_not_declared",
                     "detail": {"state_layout": layout,
                                "active_shape": active_shape,
                                "active_slots": wire_field(state, "active_slots"),
                                "state_capacity": wire_field(state, "state_capacity"),
                                "effect": "storage_shape/storage_bytes unknown; active bytes retained"}})
    return {"inputs": [q, k, v, state_value], "outputs": [output, state_out],
            "declared": [], "basis": "contract+state", "gaps": gaps}


HashableAttr: TypeAlias = (
    JsonNull | bool | int | float | str | tuple["HashableAttr", ...]
)


def _hashable_attr_value(value: WireValue) -> HashableAttr:
    if isinstance(value, Mapping):
        return ("dict", tuple((key, _hashable_attr_value(value[key])) for key in sorted(value)))
    if is_wire_array(value):
        return ("seq", tuple(_hashable_attr_value(item) for item in value))
    if isinstance(value, (str, int, float, JsonNull)):
        return value
    return NULL


def _audit_member_attributes(boundary: WireMap) -> list[WireValue]:
    """Render the normalization and quantization facts of replaced members."""
    attributes: list[WireValue] = []
    for record in _wire_records(wire_field(boundary, "transform_members")):
        member = StructureOperator.from_wire(record)
        semantics = member.op_semantics
        precision = member.precision
        for name, value in (
            ("reduction_width", project_json(semantics.reduction_width)),
            ("norm_eps", project_json(semantics.norm_eps)),
            ("epsilon", project_json(semantics.epsilon)),
            ("activation_group_size", project_json(semantics.activation_group_size)),
            ("activation_scale_shape", precision.activation_scale_shape),
            ("activation_scale_format", precision.activation_scale_format),
        ):
            if value is not NULL:
                attributes.append({"name": name, "value": value, "unit": "", "source": member.op_id})
    return attributes


def _project_semantic_attributes(op: StructureOperator, source_attributes: Sequence[WireValue]) -> list[WireValue]:
    attrs = list(source_attributes)
    seen = {(wire_text(wire_field(item, "name")), _hashable_attr_value(wire_field(item, "value")))
            for item in attrs if isinstance(item, Mapping)}
    semantics = op.op_semantics
    for key, declared in (
        ("norm_eps", semantics.norm_eps),
        ("epsilon", semantics.epsilon),
        ("norm_has_weight", semantics.norm_has_weight),
        ("norm_has_bias", semantics.norm_has_bias),
        ("norm_weight_offset", semantics.norm_weight_offset),
        ("norm_gamma_runtime_format", semantics.norm_gamma_runtime_format),
        ("norm_gamma_storage_format", semantics.norm_gamma_storage_format),
        ("reduction_width", semantics.reduction_width),
        ("activation_kind", semantics.activation_kind),
        ("activation_beta", semantics.activation_beta),
        ("activation_linear_beta", semantics.activation_linear_beta),
        ("activation_compute_dtype", semantics.activation_compute_dtype),
        ("activation_group_size", semantics.activation_group_size),
        ("causal", semantics.causal),
        ("window", semantics.window),
        ("scale", semantics.scale),
        ("state_dtype", semantics.state_dtype),
        ("conv_state_dtype", semantics.conv_state_dtype),
        ("conv_kernel", semantics.conv_kernel),
        ("state_layout", semantics.state_layout),
        ("slots", semantics.slots),
        ("commit_policy", semantics.commit_policy),
        ("query_tokens", semantics.query_tokens),
        ("context_tokens", semantics.context_tokens),
        ("query_heads", semantics.query_heads),
        ("kv_heads", semantics.kv_heads),
        ("head_dim", semantics.head_dim),
        ("cp", semantics.cp),
        ("query_dtype", semantics.query_dtype),
        ("kv_dtype", semantics.kv_dtype),
    ):
        if not declared.present:
            continue
        value = declared.value
        marker = (key, _hashable_attr_value(value))
        if marker not in seen:
            attrs.append({"name": key, "value": value, "unit": "", "source": f"{op.op_id}.op_semantics"})
            seen.add(marker)
    return attrs


def _state_facts(operator: StructureOperator) -> tuple[WireValue, WireValue]:
    execution = operator.values.program_execution
    contract = _first_wire(operator.values.gdn_state_contract, wire_field(execution, "state_contract"))
    effects = _first_wire(operator.values.gdn_state_effects, wire_field(execution, "state_effects"))
    return contract, effects


def _postprocess_compact_layout(
    values: ValueProjection, operator: StructureOperator, contract: Contract,
) -> None:
    if wire_text(contract[0]) in _EXPLICIT_LAYOUT_KINDS:
        return
    hint = _layout_hint(operator)
    for value in (*values["inputs"], *values["outputs"], *values["declared"]):
        if value["layout_kind"] == "ND" and str(wire_field(_value_attrs(value), "source", "")).startswith("contract"):
            value["layout_kind"] = hint
            value["layout"] = hint
            _value_attrs(value)["layout_basis"] = "compact_contract_does_not_declare_layout"


def _tensor_copy_values(operator: StructureOperator) -> Slot[LayoutProjection]:
    """Public values for a copy/concatenate without a target view.

    A concatenate's source_layouts describe slices of one root allocation.  The
    public output is that root (shape from its declared semantic size when it
    agrees with the root storage); consumers keep their own view shapes.
    """
    op_id = operator.op_id
    layouts = operator.values.source_layouts
    if not layouts:
        return EMPTY_SLOT
    dtype = wire_text(operator.precision.output_format) or operator.dtype
    storage = _shape(layouts[0].storage_shape.value if layouts[0].storage_shape.present else NULL)
    storage_elements = math.prod(storage) if isinstance(storage, list) and storage else NULL
    semantic = list(operator.semantic_shape.value_or(()) or operator.local_shape)
    shape = semantic if semantic and (storage_elements is NULL or not storage_elements
                                      or math.prod(semantic) == storage_elements) else storage
    if shape is NULL:
        return EMPTY_SLOT
    output = _value(
        "output", "output", producer=op_id, output="output", dtype=dtype,
        shape=shape, storage_shape=storage, layout_kind="strided",
        attrs={"source": "operator.metadata.source_layouts",
               "shape_basis": "declared_semantic_shape" if semantic and
               math.prod(shape) == math.prod(semantic) else "root_storage",
               "materialization_reason": operator.values.materialization_reason,
               "root_storage_shape": list(storage) if isinstance(storage, list) and storage else NULL,
               "root_elements": storage_elements,
               "source_views": [{"shape": list(item.shape.value_or(())),
                                 "offset": item.offset,
                                 "strides": list(item.strides.value_or(()))}
                                for item in layouts]},
        contract="declared_copy_output")
    gaps: list[WireFields] = []
    if len(layouts) > 1:
        gaps.append({"code": "copy_source_views_preserved",
                     "detail": {"op_id": op_id, "views": len(layouts),
                                "root_storage_shape": list(storage) if isinstance(storage, list) and storage else NULL}})
    result: LayoutProjection = {"inputs": [], "outputs": [output], "declared": [], "gaps": gaps,
                                "basis": "source_layouts"}
    return Slot.of(result)


def _attention_values(operator: StructureOperator, produced: Sequence[WireMap]) -> AttentionProjection:
    gqa = operator.values.gqa_decode
    execution = operator.values.program_execution
    cache_access = wire_field(execution, "kv_cache_access")
    kv = wire_map(cache_access)
    op_id = operator.op_id
    query_dtype = wire_text(wire_field(gqa, "query_dtype")) or operator.dtype
    kv_dtype = wire_text(wire_field(gqa, "kv_dtype")) or query_dtype
    requests = wire_array(wire_field(gqa, "requests"))
    if requests:
        total_query_tokens: WireValue = sum(wire_int(wire_array(req)[0]) for req in requests)
    else:
        total_query_tokens = wire_field(gqa, "uniform_query_tokens")
    query_attrs = {
        "source": "operator.metadata.gqa_decode",
        "shape_basis": "semantic_geometry_only",
        "query_tokens": total_query_tokens,
        "per_request_query_tokens": wire_field(gqa, "uniform_query_tokens"),
        "query_heads": wire_field(gqa, "query_heads"),
        "kv_heads": wire_field(gqa, "kv_heads"),
        "head_dim": wire_field(gqa, "head_dim"),
        "causal": wire_field(gqa, "causal"),
        "window": wire_field(gqa, "window"),
        "cp": wire_field(gqa, "cp"),
    }
    cache_attrs = {
        "source": "operator.metadata.program_execution.kv_cache_access",
        "shape_basis": "native_cache_storage_not_declared",
        "kv_heads": wire_field(gqa, "kv_heads"),
        "head_dim": wire_field(gqa, "head_dim"),
        "context_tokens": wire_field(gqa, "uniform_context_tokens"),
        "storage": wire_field(kv, "storage"),
        "page_size": wire_field(kv, "page_size"),
        "key_format": wire_field(kv, "key_format"),
        "value_format": wire_field(kv, "value_format"),
        "key_payload_row_bytes": wire_field(kv, "key_payload_row_bytes"),
        "value_payload_row_bytes": wire_field(kv, "value_payload_row_bytes"),
        "payload_scope": wire_field(kv, "payload_scope"),
    }
    inputs = [
        _value("query", "input", output="query", dtype=query_dtype, shape=NULL,
               attrs={**query_attrs, "producer_unresolved": True},
               contract="declared_semantic_geometry"),
        _value("key_cache", "input", output="key_cache", dtype=kv_dtype,
               shape=NULL, attrs={**cache_attrs, "external": True},
               contract="declared_cache_access"),
        _value("value_cache", "input", output="value_cache", dtype=kv_dtype,
               shape=NULL, attrs={**cache_attrs, "external": True},
               contract="declared_cache_access"),
    ]
    outputs = [_typed_record_value(record, "output", op_id=op_id) for record in produced]
    attrs: list[WireValue] = [
        {"name": "query_tokens", "value": total_query_tokens,
         "unit": "tokens", "source": "operator.metadata.gqa_decode"},
        {"name": "context_tokens", "value": wire_field(gqa, "uniform_context_tokens"),
         "unit": "tokens", "source": "operator.metadata.gqa_decode"},
        {"name": "query_heads", "value": wire_field(gqa, "query_heads"),
         "unit": "heads", "source": "operator.metadata.gqa_decode"},
        {"name": "kv_heads", "value": wire_field(gqa, "kv_heads"),
         "unit": "heads", "source": "operator.metadata.gqa_decode"},
        {"name": "head_dim", "value": wire_field(gqa, "head_dim"),
         "unit": "elements", "source": "operator.metadata.gqa_decode"},
        {"name": "query_dtype", "value": query_dtype, "unit": "",
         "source": "operator.metadata.gqa_decode"},
        {"name": "kv_dtype", "value": kv_dtype, "unit": "",
         "source": "operator.metadata.gqa_decode"},
        {"name": "causal", "value": wire_field(gqa, "causal"), "unit": "",
         "source": "operator.metadata.gqa_decode"},
        {"name": "window", "value": wire_field(gqa, "window"), "unit": "tokens",
         "source": "operator.metadata.gqa_decode"},
        {"name": "cp", "value": wire_field(gqa, "cp"), "unit": "",
         "source": "operator.metadata.gqa_decode"},
    ]
    gaps: list[WireFields] = [{"code": "attention_native_slots_unresolved",
             "detail": {"recipe": operator.recipe,
                        "missing": ["query_layout", "key_cache_layout",
                                    "value_cache_layout", "mask", "scale",
                                    "block_table", "sequence_lengths",
                                    "output_layout", "cache_capacity"],
                        "known": ["query_tokens", "context_tokens", "query_heads",
                                  "kv_heads", "head_dim", "query_dtype", "kv_dtype",
                                  "causal", "window", "kv_cache_access"]}}]
    return {"inputs": inputs, "outputs": outputs, "declared": [],
            "basis": "semantic_geometry", "gaps": gaps,
            "geometry_attributes": attrs, "kv_cache_access": cache_access}
