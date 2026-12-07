# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Assemble typed operator values for structural export.

[Role] Reconcile value records, producer bindings, scales and representation gaps.
[Invariants] Preserve declared ports and record missing geometry as explicit gaps.
[Timeouts & Locks] Bounded by the supplied operator and its value records. No waits or locks.
[Side-Effect Policy] Returns per-value structure facts without running the cost engine.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, Slot
from mindie_agent.sim.schema.structure_native import (
    NULL,
    Contract,
    PrecisionDeclaration,
    StructureOperator,
    WireFields,
    WireMap,
    WireValue,
    wire_field,
    wire_text,
    wire_truth,
)

from .layouts import (
    EMPTY_VALUE_CONTEXT,
    ValueContext,
    _attention_values,
    _audit_member_attributes,
    _audit_projection,
    _input_ports,
    _layout_hint,
    _metadata_boundary,
    _postprocess_compact_layout,
    _project_semantic_attributes,
    _recurrent_values,
    _state_facts,
    _swiglu_values,
    _tensor_copy_values,
    _view_values,
)
from .records import (
    _QUANT_DTYPES,
    AttentionProjection,
    CompactValues,
    PortName,
    ValueProjection,
    ValueRecord,
    _common_values,
    _first_wire,
    _matrix_values,
    _port_name,
    _scan_tensors,
    _shape,
    _typed_record_value,
    _value,
    _value_attrs,
)


def _quantization(operator: StructureOperator) -> Slot[WireFields]:
    precision = operator.precision
    fields = {
        key: value
        for key, value in (
            ("quantization", precision.quantization),
            ("quant_category", precision.quant_category),
            ("activation_format", precision.activation_format),
            ("weight_format", precision.weight_format),
            ("output_format", precision.output_format),
            ("input_format", precision.input_format),
            ("compute_format", precision.compute_format),
            ("activation_scale_format", precision.activation_scale_format),
            ("weight_scale_format", precision.weight_scale_format),
        )
        if value not in (NULL, "")
    }
    if not fields:
        return EMPTY_SLOT
    activation = wire_text(precision.activation_format) or wire_text(precision.input_format)
    weight = wire_text(precision.weight_format)
    output = wire_text(precision.output_format)
    scheme: WireValue = NULL
    if activation and weight:
        if activation == weight == "int8":
            scheme = "w8a8"
        elif activation == "int8" and weight == "int4":
            scheme = "w4a8"
        elif weight == "mxfp4":
            scheme = "mxfp4"
        elif activation.startswith("fp8") and weight.startswith("fp8"):
            scheme = "fp8"
        elif activation == weight == "bf16":
            scheme = "bf16"
        else:
            scheme = f"a_{activation}_w_{weight}"
    elif output in _QUANT_DTYPES:
        # A standalone quantize/cast value, not a matrix weight scheme.
        scheme = f"dynamic_{output}"
    result: WireFields = {"scheme": scheme, **fields}
    return Slot.of(result)


def _declared_metadata_values(operator: StructureOperator) -> tuple[list[ValueRecord], list[ValueRecord]]:
    """Explicit operator shapes, used only when they name their own value."""
    dtype = operator.dtype
    layout = _layout_hint(operator)
    dtypes = {
        "input": wire_text(operator.precision.input_dtype) or wire_text(operator.precision.activation_format) or dtype,
        "weight": wire_text(operator.precision.weight_dtype) or wire_text(operator.precision.weight_format) or dtype,
        "output": wire_text(operator.precision.output_dtype) or wire_text(operator.precision.output_format) or dtype,
    }
    inputs: list[ValueRecord] = []
    outputs: list[ValueRecord] = []
    for name, raw_shape, role in (
        ("input", operator.precision.input_shape, "input"),
        ("weight", operator.precision.weight_shape, "input"),
        ("output", operator.precision.output_shape, "output"),
    ):
        shape = _shape(raw_shape)
        if shape is NULL:
            continue
        value = _value(
            name, role, producer=operator.op_id if role == "output" else "",
            output=name, dtype=dtypes[name], shape=shape, storage_shape=shape,
            layout_kind=layout,
            attrs={"source": f"operator.metadata.{name}_shape",
                   "layout_source": "operator.layout" if layout is not NULL else "not_declared"},
            contract="declared_operator_value")
        (outputs if role == "output" else inputs).append(value)
    bias_shape = _shape(operator.precision.bias_shape)
    if bias_shape is not NULL and wire_truth(operator.precision.bias_dtype):
        inputs.append(_value(
            "bias", "input", output="bias", dtype=operator.precision.bias_dtype,
            shape=bias_shape, storage_shape=bias_shape, layout_kind=layout,
            attrs={"source": "operator.metadata.bias_shape",
                   "layout_source": "operator.layout" if layout is not NULL else "not_declared"},
            contract="declared_operator_value"))
    return inputs, outputs


@dataclass(frozen=True, slots=True)
class ScaleDetail:
    source: str
    format: str
    shape: list[int] | JsonNull
    storage_format: str | JsonNull = NULL
    group_size: int | float | JsonNull = NULL
    byte_count: int | float | JsonNull = NULL
    storage_bytes: int | float | JsonNull = NULL
    in_mte2: bool | JsonNull = NULL
    producer: str | JsonNull = NULL

    def wire_fields(self) -> WireFields:
        return {
            key: value for key, value in (
                ("format", self.format), ("storage_format", self.storage_format),
                ("shape", self.shape), ("group_size", self.group_size),
                ("bytes", self.byte_count), ("storage_bytes", self.storage_bytes),
                ("in_mte2", self.in_mte2), ("producer", self.producer),
            ) if value is not NULL
        }


def _scale_details(precision: PrecisionDeclaration) -> dict[str, ScaleDetail]:
    details: dict[str, ScaleDetail] = {}
    activation_format = wire_text(precision.activation_scale_format)
    weight_format = wire_text(precision.weight_scale_format)
    output_format = wire_text(precision.output_scale_format)
    if activation_format:
        details["activation"] = ScaleDetail(
            "operator.metadata.activation_scale_format", activation_format,
            _shape(precision.activation_scale_shape) if wire_truth(precision.activation_scale_shape) else NULL,
            group_size=precision.activation_group_size, byte_count=precision.activation_scale_bytes,
            in_mte2=precision.activation_scale_in_mte2, producer=precision.activation_producer,
        )
    if weight_format:
        details["weight"] = ScaleDetail(
            "operator.metadata.weight_scale_format", weight_format,
            _shape(precision.weight_scale_shape) if wire_truth(precision.weight_scale_shape) else NULL,
            storage_format=precision.weight_scale_storage_format,
            group_size=precision.weight_scale_group_size, byte_count=precision.weight_scale_bytes,
            storage_bytes=precision.weight_scale_storage_bytes,
        )
    if output_format:
        details["output"] = ScaleDetail(
            "operator.metadata.output_scale_format", output_format,
            _shape(precision.output_scale_shape) if wire_truth(precision.output_scale_shape) else NULL,
            byte_count=precision.output_scale_bytes,
        )
    return details


def _scale_values(
    operator: StructureOperator, values: ValueProjection, quantization: Slot[WireFields],
) -> None:
    details = _scale_details(operator.precision)
    if not details:
        return
    op_id = operator.op_id
    returns = set(operator.returns)
    output_names = {_port_name(value["output"]) for value in values["outputs"]}
    scale_output = bool({"activation_scales", "activation_scale"} &
                        (returns | output_names))
    inputs_by_name = {_port_name(value["name"]): value for value in values["inputs"]}
    inputs_by_output = {_port_name(value["output"]): value for value in values["inputs"]}
    outputs_by_output = {_port_name(value["output"]): value for value in values["outputs"]}
    for role, detail in details.items():
        name = f"{role}_scale"
        attrs = {
            "source": detail.source, "association": role,
            "format": detail.format,
            "storage_format": _first_wire(detail.storage_format, detail.format),
            "group_size": detail.group_size,
            "bytes": detail.byte_count,
            "storage_bytes": detail.storage_bytes,
            "shape_basis": ("declared_scale_shape" if wire_truth(detail.shape)
                            else "not_declared"),
        }
        if role == "activation":
            attrs.update(in_mte2=detail.in_mte2,
                         producer=detail.producer)
        if role == "activation" and scale_output:
            value = (next((item for item in values["outputs"]
                           if item["output"] in {"activation_scales", "activation_scale"}
                           and item["producer"] == op_id), None)
                     or outputs_by_output.get("activation_scales")
                     or outputs_by_output.get("activation_scale"))
            if value is None:
                value = _value("activation_scales", "scale", producer=op_id,
                               output="activation_scales",
                               dtype=detail.format, shape=detail.shape,
                               storage_shape=detail.shape,
                               layout_kind=_layout_hint(operator), attrs=attrs,
                               contract="declared_scale_output")
                values["outputs"].append(value)
                outputs_by_output[_port_name(value["output"])] = value
            value["dtype"] = detail.format
            value["shape"] = _first_wire(value["shape"], detail.shape)
            value["logical_shape"] = value["shape"]
            value["storage_shape"] = _first_wire(value["storage_shape"], value["shape"])
            attrs.update(payload="payload", payload_producer=op_id)
            _value_attrs(value).update(attrs)
        else:
            value = inputs_by_name.get(name) or inputs_by_output.get(
                "activation_scales" if role == "activation" else name)
            if role == "activation":
                payload = (inputs_by_name.get("activation")
                           or inputs_by_output.get("payload"))
                if payload is not None:
                    attrs.update(payload_producer=payload["producer"],
                                 payload_output=payload["output"])
            if value is None:
                value = _value(name, "scale" if role != "output" else "auxiliary",
                               producer=op_id, output=f"{role}_scales",
                               dtype=detail.format, shape=detail.shape,
                               storage_shape=detail.shape,
                               layout_kind=_layout_hint(operator),
                               attrs=attrs,
                               contract="declared_scale_association")
                target = values["inputs"] if role == "activation" else values["declared"]
                target.append(value)
            else:
                value["dtype"] = detail.format
                value["shape"] = _first_wire(value["shape"], detail.shape)
                value["logical_shape"] = value["shape"]
                value["storage_shape"] = _first_wire(value["storage_shape"], value["shape"])
                _value_attrs(value).update(attrs)
            inputs_by_name[_port_name(value["name"])] = value
            inputs_by_output[_port_name(value["output"])] = value
    if quantization.present:
        quantization.value["scales"] = {
            role: detail.wire_fields() for role, detail in details.items()
        }


def _record_key(value: ValueRecord) -> tuple[PortName, str, PortName]:
    return _port_name(value["name"]), wire_text(value["producer"]), _port_name(value["output"])


def _merge_values(values: ValueProjection, extra: ValueProjection) -> None:
    for group, additional in (
        (values["inputs"], extra["inputs"]),
        (values["outputs"], extra["outputs"]),
        (values["declared"], extra["declared"]),
    ):
        existing = {_record_key(value): value for value in group}
        for value in additional:
            current = existing.get(_record_key(value))
            if current is None:
                group.append(value)
                existing[_record_key(value)] = value
            else:
                for field, item in value.items():
                    if wire_field(current, field) in (NULL, "", []) and item not in (NULL, "", []):
                        current[field] = item
                _value_attrs(current).update({name: item for name, item in _value_attrs(value).items()
                                         if item is not NULL})


def _contract_gap(
    operator: StructureOperator, contract: Slot[Contract], declared: Sequence[ValueRecord],
) -> Slot[WireFields]:
    family, recipe = operator.family, operator.recipe
    if not contract.present:
        if operator.source_boundary == "call":
            return Slot.of({"code": "source_call_boundary",
                    "detail": {"recipe": recipe,
                               "effect": "native tensors belong to expanded children"}})
        if operator.native.program_kind == "matmul":
            return Slot.of({"code": "matrix_tensor_abi_unavailable",
                    "detail": {"recipe": recipe,
                               "matrix_groups": operator.matrix.matrix_groups.value_or(NULL),
                               "activation_format": operator.precision.activation_format,
                               "weight_format": operator.precision.weight_format,
                               "output_format": operator.precision.output_format,
                               "bias": operator.precision.bias,
                               "activation_scale_shape": operator.precision.activation_scale_shape}})
        if family == "attention":
            return Slot.of({"code": "attention_tensor_abi_unavailable",
                    "detail": {"recipe": recipe,
                               "attention_tensor_view": operator.native.attention_tensor_wire}})
        return Slot.of({"code": "native_tensor_abi_unavailable",
                "detail": {"family": family, "recipe": recipe}})
    kind = contract.value[0]
    if not declared:
        return Slot.of({"code": "contract_value_layout_unmodeled",
                "detail": {"contract_kind": kind,
                           "effect": "contract tuple retained; no per-value projection"}})
    return EMPTY_SLOT


def _apply_input_ports(
    operator: StructureOperator, values: ValueProjection, context: ValueContext, gaps: list[WireFields],
) -> None:
    ports = _input_ports(operator.values)
    if not ports:
        return
    outputs_by_id = context.outputs_by_id
    op_id = operator.op_id
    used = set()
    for port in ports:
        producer = wire_text(wire_field(port, "op"))
        name = _port_name(wire_field(port, "output"))
        if not producer or not name:
            continue
        candidates = [value for value in values["inputs"]
                      if id(value) not in used]
        target = None
        if name in {"payload", "activation", "output"}:
            target = next((value for value in candidates
                           if value["name"] in {"activation", "input", "source_view"}),
                          None)
        elif name in {"activation_scales", "activation_scale"}:
            target = next((value for value in candidates
                           if value["name"] in {"activation_scale", "activation_scales"}
                           or value["role"] == "scale"), None)
        if target is None:
            target = next((value for value in candidates
                           if value["name"] == name or value["output"] == name), None)
        if target is None:
            continue
        used.add(id(target))
        produced = outputs_by_id.get(producer, ())
        source = next((value for value in produced
                       if value.get("output") == name), None)
        target["producer"] = producer
        target["output"] = name
        _value_attrs(target)["input_port"] = dict(port)
        _value_attrs(target)["input_port_source"] = "operator.metadata.input_ports"
        if source is None:
            _value_attrs(target)["producer_output_unresolved"] = True
            gaps.append({"code": "input_port_producer_unresolved",
                         "detail": {"op_id": op_id, "producer": producer,
                                    "output": name}})
            continue
        for key in ("dtype", "shape", "logical_shape", "storage_shape", "strides",
                    "offset", "layout", "layout_kind", "quant", "bytes",
                    "storage_bytes", "write_bytes", "declared_bytes", "storage",
                    "alias_of", "state_version", "binding", "binding_name"):
            if wire_field(source, key) is not NULL:
                target[key] = source[key]
        _value_attrs(target)["producer_output"] = name
        _value_attrs(target)["producer_contract"] = wire_field(source, "contract")


def _fill_from_produced(
    existing: ValueRecord, produced: ValueRecord, *, replace: bool = False,
    contract: Slot[Contract] = EMPTY_SLOT,
) -> None:
    keep_attrs = dict(_value_attrs(existing))
    ordinal = keep_attrs.get("abi_ordinal")
    matrix = contract.present and str(contract.value[0]).startswith(
        ("matrix", "grouped_matrix"))
    for key in ("dtype", "shape", "logical_shape", "storage_shape", "strides",
                "offset", "layout", "layout_kind", "quant", "bytes",
                "storage_bytes", "write_bytes", "declared_bytes", "storage",
                "alias_of", "state_version", "binding", "binding_name",
                "materialized", "producer", "output"):
        if wire_field(produced, key) is NULL:
            continue
        if matrix and key in {"layout", "layout_kind"} and not replace:
            continue
        if replace or wire_field(existing, key) in (NULL, "", []):
            existing[key] = produced[key]
    if not replace and (wire_field(existing, "shape") != wire_field(produced, "shape")):
        keep_attrs["produced_shape_conflict"] = {
            "existing": wire_field(existing, "shape"), "produced": wire_field(produced, "shape")}
    if replace:
        existing["name"] = _first_wire(produced["output"], produced["name"])
    keep_attrs["identity_source"] = "produced_values"
    if ordinal is not None:
        keep_attrs["abi_ordinal"] = ordinal
    existing["attrs"] = {**keep_attrs, **{
        key: value for key, value in _value_attrs(produced).items()
        if value is not NULL}}


def _merge_produced_outputs(
    operator: StructureOperator, contract: Slot[Contract], values: ValueProjection,
    produced: Sequence[WireMap],
) -> None:
    if not produced:
        return
    outputs = values["outputs"]
    op_id = operator.op_id
    produced_names = {_port_name(wire_field(record, "output"), "output") for record in produced}
    generic_pattern = r"output\d+" if "output" in produced_names else r"output\d*"
    for record in produced:
        actual = _typed_record_value(record, "output",
                                     name=_port_name(wire_field(record, "output"), "output"),
                                     op_id=op_id)
        match = next((value for value in outputs
                      if value.get("output") == actual["output"]
                      or value.get("name") == actual["name"]), None)
        if match is not None:
            _fill_from_produced(match, actual, contract=contract)
            continue
        generic = next((value for value in outputs
                        if re.fullmatch(generic_pattern, str(value.get("name")))),
                       None)
        if generic is not None:
            _value_attrs(generic)["abi_ordinal"] = outputs.index(generic)
            _fill_from_produced(generic, actual, replace=True, contract=contract)
            continue
        outputs.append(actual)
    # A native norm's auxiliary value is independent even when the producer
    # helper exposes only the primary output.  Keep the ABI ordinal mapping.
    if contract.present and contract.value[0] == "native_tensor_abi":
        native = str(contract.value[1])
        if "RmsNorm" in native or "LayerNorm" in native:
            for ordinal, value in enumerate(outputs):
                if value.get("name") in {"output0", "output1"}:
                    _value_attrs(value)["abi_ordinal"] = ordinal
                    if ordinal == 0 and value["dtype"] not in (NULL, "fp32"):
                        value["name"] = value["output"] = "norm"
                    elif ordinal == 1 and value["dtype"] == "fp32":
                        value["name"] = value["output"] = "rstd"


def _reconcile_native_abi_slots(
    values: ValueProjection, projected_inputs: Sequence[ValueRecord],
    projected_outputs: Sequence[ValueRecord],
) -> bool:
    """Fill missing native ABI input/output slots without erasing bound records."""
    changed = False
    existing_inputs = values["inputs"]
    orig_inputs = list(existing_inputs)
    used_inputs = set()
    slot_matches: list[tuple[ValueRecord, Slot[ValueRecord]]] = []
    for slot in projected_inputs:
        role_name = _value_attrs(slot).get("abi_role") or slot["name"]
        matched_idx = next(
            (idx for idx, item in enumerate(orig_inputs)
             if idx not in used_inputs
             and (item["name"] == role_name or item["output"] == role_name)),
            None,
        )
        if matched_idx is not None:
            used_inputs.add(matched_idx)
            slot_matches.append((slot, Slot.of(orig_inputs[matched_idx])))
        else:
            slot_matches.append((slot, EMPTY_SLOT))

    unused_non_param = [
        idx for idx, item in enumerate(orig_inputs)
        if idx not in used_inputs
        and (item.get("producer")
             or (item.get("role") != "parameter"
                 and _value_attrs(item).get("parameter") is not True))
    ]
    non_param_cursor = 0
    for pos, (slot, matched) in enumerate(slot_matches):
        is_param = bool(_value_attrs(slot).get("parameter")) or slot["role"] == "parameter"
        if not matched.present and not is_param and non_param_cursor < len(unused_non_param):
            idx = unused_non_param[non_param_cursor]
            non_param_cursor += 1
            used_inputs.add(idx)
            slot_matches[pos] = (slot, Slot.of(orig_inputs[idx]))

    for slot, matched in slot_matches:
        ordinal = _value_attrs(slot).get("abi_ordinal")
        role_name = _value_attrs(slot).get("abi_role") or slot["name"]
        is_param = bool(_value_attrs(slot).get("parameter")) or slot["role"] == "parameter"
        if matched.present:
            if ordinal is not None:
                _value_attrs(matched.value).setdefault("abi_ordinal", ordinal)
            _value_attrs(matched.value).setdefault("abi_role", role_name)
            _value_attrs(matched.value)["parameter"] = False if matched.value.get("producer") else is_param
        else:
            existing_inputs.append(slot)
            changed = True
    if changed:
        existing_inputs.sort(
            key=lambda item: (
                0 if isinstance(_value_attrs(item).get("abi_ordinal"), int) else 1,
                _value_attrs(item).get("abi_ordinal", 0),
            )
        )

    existing_outputs = values["outputs"]
    orig_outputs = list(existing_outputs)
    used_outputs = set()
    out_matches: list[tuple[ValueRecord, Slot[ValueRecord]]] = []
    for slot in projected_outputs:
        role_name = _value_attrs(slot).get("abi_role") or slot["output"]
        matched_idx = next(
            (idx for idx, item in enumerate(orig_outputs)
             if idx not in used_outputs
             and (item["output"] == role_name or item["name"] == role_name)),
            None,
        )
        if matched_idx is not None:
            used_outputs.add(matched_idx)
            out_matches.append((slot, Slot.of(orig_outputs[matched_idx])))
        else:
            out_matches.append((slot, EMPTY_SLOT))

    out_changed = False
    for slot, matched in out_matches:
        ordinal = _value_attrs(slot).get("abi_ordinal")
        role_name = _value_attrs(slot).get("abi_role") or slot["output"]
        if not matched.present and re.fullmatch(r"output\d*", str(role_name or "")):
            cand_idx = (
                ordinal
                if isinstance(ordinal, int) and 0 <= ordinal < len(orig_outputs)
                and ordinal not in used_outputs
                else next((idx for idx in range(len(orig_outputs)) if idx not in used_outputs), None)
            )
            if cand_idx is not None:
                used_outputs.add(cand_idx)
                matched = Slot.of(orig_outputs[cand_idx])
        if matched.present:
            if ordinal is not None:
                _value_attrs(matched.value).setdefault("abi_ordinal", ordinal)
            _value_attrs(matched.value).setdefault("abi_role", role_name)
        else:
            existing_outputs.append(slot)
            out_changed = True
            changed = True
    if out_changed:
        existing_outputs.sort(
            key=lambda item: (
                0 if isinstance(_value_attrs(item).get("abi_ordinal"), int) else 1,
                _value_attrs(item).get("abi_ordinal", 0),
            )
        )
    return changed


def _bind_value_ports(
    operator: StructureOperator, contract: Slot[Contract], values: ValueProjection,
    context: ValueContext, gaps: list[WireFields], op_id: str,
) -> None:
    for value in values["outputs"]:
        if not value["producer"]:
            value["producer"] = op_id
        if value["output"] is NULL:
            value["output"] = value["name"]

    _apply_input_ports(operator, values, context, gaps)
    native_norm = (contract.present and contract.value[0] == "native_tensor_abi"
                   and ("RmsNorm" in str(contract.value[1])
                        or "LayerNorm" in str(contract.value[1])))
    for value in values["inputs"]:
        is_declared_param = (
            not value["producer"]
            and (
                value["role"] == "parameter"
                or value["name"] in {"gamma", "beta", "weight", "bias"}
                or _value_attrs(value).get("parameter") is True
            )
        )
        if native_norm and value["producer"]:
            _value_attrs(value)["parameter"] = False
        if (value["producer"] or value["role"] not in {"input", "activation"}
                or value["name"] in {"weight", "bias", "gamma", "beta", "state",
                                     "key_cache", "value_cache"}
                or is_declared_param):
            if native_norm and is_declared_param:
                _value_attrs(value)["parameter"] = True
            continue
        _value_attrs(value)["producer_unresolved"] = True
        gaps.append({"code": "operand_producer_unresolved",
                     "detail": {"value": value["name"],
                                "deps": list(operator.deps),
                                "effect": "no actual input port; not inferred by position"}})
    if contract.present and str(contract.value[0]).startswith(
            ("matrix", "grouped_matrix")):
        for value in values["inputs"]:
            if value["name"] == "weight" and not value["producer"]:
                _value_attrs(value)["weight_source_unresolved"] = True
                gaps.append({"code": "weight_source_unresolved",
                             "detail": {"matrix_kind": contract.value[0],
                                        "weight_shape": wire_field(value, "shape"),
                                        "effect": "declared weight retained; producer not named"}})


def _compact_values(contract: Contract, operator: StructureOperator) -> Slot[CompactValues]:
    matrix = _matrix_values(contract)
    return matrix if matrix.present else _common_values(contract, operator)


def _project_non_boundary_values(
    operator: StructureOperator, contract: Slot[Contract], context: ValueContext,
    gaps: list[WireFields],
) -> tuple[ValueProjection, Slot[AttentionProjection], list[WireValue]]:
    """Project values for operators that do not declare an audit boundary."""
    if (operator.family == "attention"
            and operator.values.gqa_decode
            and not contract.present):
        attention = _attention_values(operator, context.produced)
        gaps.extend(attention["gaps"])
        return attention, Slot.of(attention), [
            value["output"] for value in attention["outputs"]
        ]
    view = _view_values(operator, context)
    if view.present:
        gaps.extend(view.value["gaps"])
        return view.value, EMPTY_SLOT, []
    family = operator.family
    if family == "swiglu" and contract.present:
        values = _swiglu_values(operator, contract.value, context)
        gaps.extend(values["gaps"])
        return values, EMPTY_SLOT, []
    if family == "recurrent_vector" and contract.present:
        values = _recurrent_values(operator, contract.value, context)
        gaps.extend(values["gaps"])
        return values, EMPTY_SLOT, []
    if family == "tensor_copy":
        copied = _tensor_copy_values(operator)
        if copied.present:
            gaps.extend(copied.value["gaps"])
            return copied.value, EMPTY_SLOT, []
        inputs, outputs = _declared_metadata_values(operator)
        basis = "operator_metadata" if inputs or outputs else "unavailable"
        return {"inputs": inputs, "outputs": outputs, "declared": [], "basis": basis}, EMPTY_SLOT, []
    projected = (_compact_values(contract.value, operator)
                 if contract.present else EMPTY_SLOT)
    if projected.present:
        inputs, outputs, declared, _extra = projected.value
        return {"inputs": inputs, "outputs": outputs, "declared": declared, "basis": "contract"}, EMPTY_SLOT, []
    if contract.present:
        scanned = _scan_tensors(contract.value, "contract")
        declared = [
            _value(
                f"declared{index}", "declared", dtype=spec[1],
                shape=spec[0], storage_shape=spec[0],
                layout_kind=spec[2], attrs={"source": path},
                contract="native_tensor_contract")
            for index, (path, spec) in enumerate(scanned)
        ]
        if declared:
            gaps.append({"code": "tensor_roles_not_distinguished",
                         "detail": {"contract_kind": contract.value[0],
                                    "value_count": len(declared)}})
        return {"inputs": [], "outputs": [], "declared": declared, "basis": "contract_scan"}, EMPTY_SLOT, []
    inputs, outputs = _declared_metadata_values(operator)
    basis = "operator_metadata" if inputs or outputs else "unavailable"
    return {"inputs": inputs, "outputs": outputs, "declared": [], "basis": basis}, EMPTY_SLOT, []


def typed_values(
    operator: StructureOperator, contract: Slot[Contract], *, context: ValueContext = EMPTY_VALUE_CONTEXT,
) -> WireFields:
    """Project one operator's declared values and representation facts.

    Existing typed records (transform/native-fusion audits), declared source
    views and producer outputs take precedence over the compact comparison
    tuple. The tuple fills only fields it actually declares. Recognition is
    metadata-only: no measurement table, target duration or hardware rate is
    consulted, and an unmeasured shape is accepted.
    """
    op_id = operator.op_id
    gaps: list[WireFields] = []
    quantization = _quantization(operator)
    state_contract, state_effects = _state_facts(operator)
    source_attributes: list[WireValue] = []
    external_outputs: list[WireValue] = []
    external_consumers: list[WireValue] = []
    external_ports: list[WireValue] = []
    field_dispositions: list[WireValue] = []
    selection: WireValue = NULL
    attention_data: Slot[AttentionProjection] = EMPTY_SLOT
    boundary = _metadata_boundary(operator.values)

    if boundary.present:
        audit = _audit_projection(operator, boundary.value)
        values: ValueProjection = {
            "inputs": audit["inputs"], "outputs": audit["outputs"],
            "declared": audit["declared"], "basis": "typed_records",
        }
        source_attributes = _audit_member_attributes(boundary.value)
        external_outputs = audit["external_outputs"]
        external_ports = audit["external_ports"]
        external_consumers = audit["external_consumers"]
        field_dispositions = audit["field_dispositions"]
        selection = audit["selection"]
        if contract.present:
            projected = _compact_values(contract.value, operator)
            if projected.present:
                if not values["inputs"] or not values["outputs"]:
                    extra: ValueProjection = {"inputs": projected.value[0], "outputs": projected.value[1],
                                              "declared": projected.value[2], "basis": "contract"}
                    _merge_values(values, extra)
                    if projected.value[0] or projected.value[1]:
                        values["basis"] = "typed_records+contract"
                elif contract.value[0] == "native_tensor_abi" and _reconcile_native_abi_slots(
                    values, projected.value[0], projected.value[1],
                ):
                    values["basis"] = "typed_records+contract"
    else:
        values, attention_data, external_outputs = (
            _project_non_boundary_values(operator, contract, context, gaps)
        )
        if attention_data.present:
            source_attributes = attention_data.value["geometry_attributes"]

    if contract.present:
        _postprocess_compact_layout(values, operator, contract.value)

    produced = context.produced
    if produced and not attention_data.present and operator.family not in {
            "recurrent_vector", "tensor_copy"}:
        _merge_produced_outputs(operator, contract, values, produced)

    _bind_value_ports(operator, contract, values, context, gaps, op_id)
    _scale_values(operator, values, quantization)
    if not external_outputs:
        external_outputs = [
            value["output"] for value in values["outputs"]
            if value["materialized"] is not False
            and value["role"] in {"output", "activation", "residual", "auxiliary"}]

    contract_gap = _contract_gap(operator, contract,
                        values["inputs"] or values["outputs"] or values["declared"])
    if contract_gap.present:
        gaps.append(contract_gap.value)
    for value in (*values["inputs"], *values["outputs"], *values["declared"]):
        missing = [key for key in ("dtype", "layout") if wire_field(value, key) is NULL]
        if missing:
            gaps.append({"code": "value_representation_partial",
                         "detail": {"value": value["name"], "missing": missing}})
        if wire_field(value, "shape") is NULL:
            gaps.append({"code": "value_shape_not_declared",
                         "detail": {"value": value["name"],
                                    "shape_basis": wire_field(_value_attrs(value), "shape_basis")}})
    unique = []
    for gap in gaps:
        if gap not in unique:
            unique.append(gap)
    return {
        "basis": values["basis"],
        "contract_kind": contract.value[0] if contract.present else NULL,
        "kv_cache_access": attention_data.value["kv_cache_access"] if attention_data.present else NULL,
        "inputs": values["inputs"],
        "outputs": values["outputs"],
        "declared": values["declared"],
        "quantization": quantization.value if quantization.present else NULL,
        "semantic_attributes": _project_semantic_attributes(operator, source_attributes),
        "state_contract": state_contract,
        "state_effects": state_effects,
        "external_outputs": external_outputs,
        "external_ports": external_ports,
        "external_consumers": external_consumers,
        "field_dispositions": field_dispositions,
        "input_ports": _input_ports(operator.values),
        "selection": selection,
        "gaps": unique,
    }
