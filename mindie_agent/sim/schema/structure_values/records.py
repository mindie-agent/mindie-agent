# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Core tensor records for structural export.

[Role] Project compact and typed tensor declarations into per-value records.
[Invariants] Logical and storage representations retain their declared units and provenance.
[Timeouts & Locks] Bounded metadata arithmetic. No I/O, waits or locks.
[Side-Effect Policy] Returns JSON-ready records.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import islice
from types import MappingProxyType
from typing import TypeAlias, TypedDict, TypeGuard

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, Slot
from mindie_agent.sim.schema.common import dtype_bytes as _dtype_bytes
from mindie_agent.sim.schema.structure_native import (
    NULL,
    Contract,
    Shape,
    StructureOperator,
    WireFields,
    WireMap,
    WireValue,
    is_wire_array,
    is_wire_dict,
    wire_array,
    wire_field,
    wire_int,
    wire_map,
    wire_shape,
    wire_text,
    wire_truth,
)

TensorSpec: TypeAlias = tuple[Shape, str | JsonNull, str | JsonNull]
PortName: TypeAlias = str | int
ValueRecord: TypeAlias = WireFields
CompactValues: TypeAlias = tuple[list[ValueRecord], list[ValueRecord], list[ValueRecord], WireFields]



class ValueProjection(TypedDict):
    inputs: list[ValueRecord]
    outputs: list[ValueRecord]
    declared: list[ValueRecord]
    basis: str


class LayoutProjection(ValueProjection):
    gaps: list[WireFields]


class AuditProjection(ValueProjection):
    external_outputs: list[WireValue]
    external_ports: list[WireValue]
    external_consumers: list[WireValue]
    field_dispositions: list[WireValue]
    selection: WireValue


class AttentionProjection(LayoutProjection):
    geometry_attributes: list[WireValue]
    kv_cache_access: WireValue



def _value_attrs(value: ValueRecord) -> WireFields:
    attrs = value["attrs"]
    if not is_wire_dict(attrs):
        raise ValueError("structure_value_attributes_required")
    return attrs


def _first_wire(*values: WireValue) -> WireValue:
    return next((value for value in values if wire_truth(value)), NULL)


def _port_name(value: WireValue, default: PortName = "") -> PortName:
    if isinstance(value, str) and value:
        return value
    if isinstance(value, int) and not isinstance(value, bool) and value:
        return value
    return default


def _wire_records(value: WireValue) -> list[WireMap]:
    return [wire_map(item) for item in wire_array(value)]


# --- Typed value projection -------------------------------------------------
# A native contract is a compact comparison tuple.  Consumers that bind an
# actual call also need one record per value with its own representation.  The
# projection preserves existing typed records/views/state; it never invents a
# tensor that neither the contract nor the declared metadata contains.

_TENSOR_LAYOUTS = frozenset({
    "ND", "NCL", "NZ", "NDCHW", "NHWC", "TND", "BNSD", "NBSD", "NDHWC",
})
_QUANT_DTYPES = frozenset({
    "int8", "int4", "int2", "fp8_e4m3", "fp8_e5m2", "mxfp4", "fp4", "fp4_e2m1",
})


_EMPTY_FIELDS: WireMap = MappingProxyType({})


def _shape(value: WireValue) -> list[int] | JsonNull:
    shape = wire_shape(value)
    return list(shape.value) if shape.present else NULL


def _tensor_field(spec: Sequence[WireValue], index: int) -> WireValue:
    value = spec[index]
    return NULL if value is None else value


def _tensor_spec(value: WireValue) -> Slot[TensorSpec]:
    if not is_wire_array(value) or len(value) != 3:
        return EMPTY_SLOT
    raw_shape, _, _ = value
    dtype, layout = _tensor_field(value, 1), _tensor_field(value, 2)
    shape = wire_shape(raw_shape)
    if not shape.present:
        return EMPTY_SLOT
    if not isinstance(dtype, (str, JsonNull)):
        return EMPTY_SLOT
    if not (isinstance(layout, JsonNull)
            or isinstance(layout, str) and layout.upper() in _TENSOR_LAYOUTS):
        return EMPTY_SLOT
    return Slot.of((shape.value, dtype, layout))


def _tensor_representation(value: WireValue) -> tuple[str | JsonNull, str | JsonNull]:
    _, dtype, layout = _tensor_spec(value).value
    return dtype, layout


def _is_tensor(value: WireValue) -> bool:
    """A declared tensor shape, dtype and layout triple."""
    return _tensor_spec(value).present


def _is_tensor_seq(value: WireValue) -> TypeGuard[Sequence[WireValue]]:
    return is_wire_array(value) and bool(value) and all(_is_tensor(item) for item in value)


def _nbytes(dtype: WireValue, shape: WireValue) -> float | JsonNull:
    dims = wire_shape(shape)
    if not isinstance(dtype, str) or not dtype or not dims.present:
        return NULL
    return float(math.prod(dims.value) * _dtype_bytes(dtype))


def _value(
    name: PortName, role: str, *, producer: str = "", output: WireValue = NULL,
    dtype: WireValue = NULL, shape: WireValue = NULL, storage_shape: WireValue = NULL,
    strides: WireValue = NULL, offset: WireValue = 0, layout_kind: WireValue = NULL,
    quant: WireValue = "", attrs: WireMap = _EMPTY_FIELDS, materialized: WireValue = NULL,
    contract: str = "", logical_bytes: WireValue = NULL, storage_bytes: WireValue = NULL,
    write_bytes: WireValue = NULL, declared_bytes: WireValue = NULL, storage: WireValue = "",
    alias_of: WireValue = "", state_version: WireValue = NULL, binding: WireValue = NULL,
    binding_name: WireValue = NULL, storage_unknown: bool = False,
) -> ValueRecord:
    """One per-value record with logical/storage representation and provenance."""
    logical = _shape(shape)
    physical = NULL if storage_unknown else _shape(storage_shape)
    if physical is NULL and not storage_unknown:
        physical = logical
    record_attrs: WireFields = {"source": "", **attrs}
    if logical_bytes is NULL:
        logical_bytes = _nbytes(dtype, logical)
    if storage_bytes is NULL and not storage_unknown:
        storage_bytes = _nbytes(dtype, physical)
    return {
        "name": name,
        "output": output if output is not NULL else name,
        "role": role,
        "producer": producer,
        "shape": logical,
        "logical_shape": logical,
        "storage_shape": physical,
        "strides": _shape(strides),
        "offset": wire_int(offset) if wire_truth(offset) else 0,
        "dtype": dtype,
        "layout": layout_kind,
        "layout_kind": layout_kind,
        "quant": quant if wire_truth(quant) else (dtype if wire_text(dtype) in _QUANT_DTYPES else ""),
        "attrs": record_attrs,
        "materialized": materialized,
        "contract": contract,
        "bytes": logical_bytes,
        "storage_bytes": storage_bytes,
        "write_bytes": write_bytes,
        "declared_bytes": declared_bytes,
        "storage": storage,
        "alias_of": alias_of,
        "state_version": state_version,
        "binding": binding,
        "binding_name": binding_name,
    }


def _tensor_record(
    name: str, role: str, spec: WireValue, path: str, *,
    attrs: WireMap = _EMPTY_FIELDS, producer: str = "", output: WireValue = NULL,
    layout_kind: WireValue = NULL, storage_unknown: bool = False,
) -> ValueRecord:
    parts = wire_array(spec)
    if len(parts) != 3:
        raise ValueError("structure_tensor_triple_required")
    shape = parts[0]
    dtype, layout = _tensor_field(parts, 1), _tensor_field(parts, 2)
    return _value(
        name, role, producer=producer, output=output,
        dtype=dtype, shape=shape,
        storage_shape=shape,
        layout_kind=layout if layout_kind is NULL else layout_kind,
        attrs={"source": path, **attrs}, contract="native_tensor_contract",
        storage_unknown=storage_unknown,
    )


def _named_tensors(prefix: str, role: str, specs: WireValue, path: str) -> list[ValueRecord]:
    records = []
    for index, raw in enumerate(wire_array(specs)):
        spec = _tensor_spec(raw)
        if spec.present and (spec.value[1], spec.value[2]) != (NULL, NULL):
            records.append(_tensor_record(f"{prefix}{index}", role, spec.value, f"{path}[{index}]"))
    return records


def _cache_head_tensors(
    prefix: str, role: str, specs: WireValue, path: str, *, paged_page: bool = False,
) -> list[ValueRecord]:
    """Project partial cache descriptors without claiming total backing storage."""
    records = []
    for index, raw in enumerate(wire_array(specs)):
        spec = _tensor_spec(raw).value
        if spec[1] is NULL and spec[2] is NULL:
            continue
        desc_shape = list(spec[0])
        attrs: WireFields
        if paged_page and len(desc_shape) >= 2:
            row_shape = [1, *desc_shape[1:]]
            attrs = {
                "page_shape": desc_shape,
                "page_bytes": _nbytes(spec[1], desc_shape),
                "page_tokens": desc_shape[0],
                "row_shape": row_shape,
                "row_bytes": _nbytes(spec[1], row_shape),
                "shape_basis": "cache_page_descriptor_only",
                "capacity_basis": "capacity_not_declared",
            }
        else:
            attrs = {
                "row_shape": desc_shape,
                "row_bytes": _nbytes(spec[1], desc_shape),
                "shape_basis": "cache_head_row_descriptor_only",
                "capacity_basis": "capacity_not_declared",
            }
        records.append(_tensor_record(
            f"{prefix}{index}", role, spec, f"{path}[{index}]",
            storage_unknown=True,
            attrs=attrs,
        ))
    return records


def _matrix_values(contract: Contract) -> Slot[CompactValues]:
    kind = contract[0]
    geometry = wire_shape(contract[1]).value if kind in {"matrix", "matrix_bias", "grouped_matrix"} else ()
    if kind == "matrix":
        m, n, k = geometry
        activation, weight, output = contract[2], contract[3], contract[4]
        scale_shape, scale_format = contract[5], contract[6]
        inputs = [
            _tensor_record("activation", "input", ([m, k], activation, "ND"),
                           "contract[2]", attrs={"matrix_geometry": [m, n, k],
                                                 "shape_basis": "matrix_m_n_k_convention"}),
            _tensor_record("weight", "input", ([n, k], weight, "ND"),
                           "contract[3]", attrs={"matrix_geometry": [m, n, k],
                                                 "shape_basis": "matrix_m_n_k_convention"}),
        ]
        if wire_truth(scale_shape):
            inputs.append(_tensor_record(
                "activation_scale", "input", (scale_shape, scale_format, "ND"),
                "contract[5]", attrs={"not_a_payload_value": True}))
        outputs = [_tensor_record("output", "output", ([m, n], output, "ND"),
                                  "contract[4]", attrs={"matrix_geometry": [m, n, k]})]
        return Slot.of((inputs, outputs, [], {"matrix_geometry": [m, n, k]}))
    if kind == "matrix_bias":
        m, n, k = geometry
        activation, weight, output = contract[2], contract[3], contract[4]
        bias_shape, bias_dtype = contract[5], contract[6]
        inputs = [
            _tensor_record("activation", "input", ([m, k], activation, "ND"),
                           "contract[2]", attrs={"shape_basis": "matrix_m_n_k_convention"}),
            _tensor_record("weight", "input", ([n, k], weight, "ND"),
                           "contract[3]", attrs={"shape_basis": "matrix_m_n_k_convention"}),
            _tensor_record("bias", "input", (bias_shape, bias_dtype, "ND"), "contract[5]"),
        ]
        outputs = [_tensor_record("output", "output", ([m, n], output, "ND"), "contract[4]")]
        return Slot.of((inputs, outputs, [], {"matrix_geometry": [m, n, k]}))
    if kind == "grouped_matrix":
        bank, m, n, k = geometry
        activation, weight, output = contract[2], contract[3], contract[4]
        scale_shape, scale_format = contract[5], contract[6]
        inputs = [
            _tensor_record("activation", "input", ([m, k], activation, "ND"),
                           "contract[2]", attrs={"shape_basis": "matrix_m_n_k_convention"}),
            _tensor_record("weight", "input", ([bank, n, k], weight, "ND"),
                           "contract[3]", attrs={"expert_bank": bank,
                                                 "shape_basis": "grouped_matrix_m_n_k_convention"}),
        ]
        if wire_truth(scale_shape):
            inputs.append(_tensor_record(
                "activation_scale", "input", (scale_shape, scale_format, "ND"),
                "contract[5]", attrs={"not_a_payload_value": True}))
        outputs = [_tensor_record("output", "output", ([m, n], output, "ND"), "contract[4]")]
        return Slot.of((inputs, outputs, [], {"expert_bank": bank, "matrix_geometry": [m, n, k]}))
    return EMPTY_SLOT


def _common_attention_values(contract: Contract) -> Slot[CompactValues]:
    """Project attention and MLA-prolog contract variants."""
    kind = contract[0]
    if kind == "attention_active_qkv":
        if (len(contract) == 4 and len(wire_array(contract[2])) == 3
                and len(wire_array(contract[3])) == 1
                and _is_tensor_seq(contract[2]) and _is_tensor_seq(contract[3])):
            inputs = [_tensor_record(name, "input", spec, f"contract[2][{index}]")
                      for index, (name, spec) in enumerate(zip(("query", "key", "value"),
                                                               contract[2], strict=True))]
            outputs = [_tensor_record("output", "output", contract[3][0], "contract[3][0]")]
            return Slot.of((inputs, outputs, [], {}))
        return EMPTY_SLOT
    if kind in {"sparse_attention_active", "quant_lightning_indexer_active",
                "lightning_indexer_active"}:
        # (query/weights..., cache heads..., primary output); the cache may be
        # repeated for key and value, so each entry keeps its own index.
        if len(contract) == 5 and _is_tensor_seq(contract[2]) \
                and _is_tensor_seq(contract[3]) and _is_tensor(contract[4]):
            inputs = (_named_tensors("input", "input", contract[2], "contract[2]")
                      + _cache_head_tensors("cache", "input", contract[3], "contract[3]"))
            outputs = [_tensor_record("output", "output", contract[4], "contract[4]")]
            return Slot.of((inputs, outputs, [], {}))
        return EMPTY_SLOT
    if kind == "attention_paged_active_qkv":
        if (len(contract) == 6 and _is_tensor(contract[2])
                and _is_tensor_seq(contract[3]) and _is_tensor(contract[4])):
            inputs = [_tensor_record("query", "input", contract[2], "contract[2]")]
            inputs += _cache_head_tensors(
                "cache", "input", contract[3], "contract[3]", paged_page=True,
            )
            outputs = [_tensor_record("output", "output", contract[4], "contract[4]")]
            return Slot.of((inputs, outputs, [], {"batch_count": contract[5]}))
        return EMPTY_SLOT
    if kind == "attention_paged_mla_qk_rope":
        if (len(contract) == 6 and _is_tensor_seq(contract[2])
                and _is_tensor_seq(contract[3]) and _is_tensor(contract[4])):
            inputs = (_named_tensors("query", "input", contract[2], "contract[2]")
                      + _cache_head_tensors("cache", "input", contract[3], "contract[3]"))
            outputs = [_tensor_record("output", "output", contract[4], "contract[4]")]
            return Slot.of((inputs, outputs, [], {"batch_count": contract[5]}))
        return EMPTY_SLOT
    if kind == "mla_prolog_active":
        if (len(contract) == 6 and _is_tensor(contract[2])
                and _is_tensor_seq(contract[3]) and _is_tensor_seq(contract[4])
                and _is_tensor_seq(contract[5])):
            inputs = ([_tensor_record("input", "input", contract[2], "contract[2]")]
                      + _named_tensors("parameter", "input", contract[3], "contract[3]")
                      + _cache_head_tensors("cache", "input", contract[4], "contract[4]"))
            outputs = _named_tensors("output", "output", contract[5], "contract[5]")
            return Slot.of((inputs, outputs, [], {}))
        return EMPTY_SLOT
    return EMPTY_SLOT


_NATIVE_NORM_SLOTS = MappingProxyType({
    "AddRmsNormBias": (
        (("x", False), ("residual", False), ("gamma", True), ("beta", True)),
        ("norm", "rstd", "residual"),
    ),
    "AddRmsNorm": (
        (("x", False), ("residual", False), ("gamma", True), ("beta", True)),
        ("norm", "rstd", "residual"),
    ),
    "GemmaRmsNorm": (
        (("x", False), ("gamma", True)),
        ("norm", "rstd"),
    ),
    "_layer_norm_fwd_1pass_kernel_npu": (
        (("x", False), ("gamma", True), ("gate", False)),
        ("output", "rstd"),
    ),
})


def _native_tensor_abi_values(contract: Contract) -> CompactValues:
    native = str(contract[1])
    slot_spec = _NATIVE_NORM_SLOTS.get(native)
    if slot_spec is None:
        return (_named_tensors("input", "input", contract[2], "contract[2]"),
                _named_tensors("output", "output", contract[3], "contract[3]"), [], {})
    in_specs, out_names = slot_spec
    inputs = []
    for index, spec in enumerate(wire_array(contract[2])):
        if _tensor_representation(spec) == (NULL, NULL):
            continue
        if index < len(in_specs):
            slot_name, is_param = in_specs[index]
        else:
            slot_name, is_param = f"input{index}", False
        inputs.append(_tensor_record(
            slot_name, "parameter" if is_param else "input", spec, f"contract[2][{index}]",
            attrs={"abi_ordinal": index, "abi_role": slot_name, "parameter": is_param},
        ))
    outputs = []
    for index, spec in enumerate(wire_array(contract[3])):
        if _tensor_representation(spec) == (NULL, NULL):
            continue
        slot_name = out_names[index] if index < len(out_names) else f"output{index}"
        outputs.append(_tensor_record(
            slot_name, "output", spec, f"contract[3][{index}]",
            output=slot_name,
            attrs={"abi_ordinal": index, "abi_role": slot_name},
        ))
    return inputs, outputs, [], {}


def _common_values(contract: Contract, operator: StructureOperator) -> Slot[CompactValues]:
    """Project the contract shapes that share an unambiguous tensor order."""
    kind = contract[0]
    if kind == "native_tensor_abi":
        if len(contract) == 4 and _is_tensor_seq(contract[2]) and _is_tensor_seq(contract[3]):
            return Slot.of(_native_tensor_abi_values(contract))
        return EMPTY_SLOT
    if kind == "layernorm_active":
        # x, weight, bias, output; the native boundary is one row-wise call.
        if len(contract) == 6 and all(_is_tensor(item) for item in islice(contract, 2, len(contract))):
            inputs = [_tensor_record("x", "input", contract[2], "contract[2]"),
                      _tensor_record("weight", "input", contract[3], "contract[3]"),
                      _tensor_record("bias", "input", contract[4], "contract[4]")]
            outputs = [_tensor_record("output", "output", contract[5], "contract[5]")]
            return Slot.of((inputs, outputs, [], {}))
        return EMPTY_SLOT
    if kind in {
        "attention_active_qkv", "sparse_attention_active",
        "quant_lightning_indexer_active", "lightning_indexer_active",
        "attention_paged_active_qkv", "attention_paged_mla_qk_rope",
        "mla_prolog_active",
    }:
        return _common_attention_values(contract)
    if kind == "dynamic_quant_active":
        if len(contract) == 5 and all(_is_tensor(item) for item in islice(contract, 2, len(contract))):
            return Slot.of(([_tensor_record("x", "input", contract[2], "contract[2]")],
                    [_tensor_record("output", "output", contract[3], "contract[3]"),
                     _tensor_record("scale", "output", contract[4], "contract[4]",
                                    attrs={"not_a_payload_value": True})], [], {}))
        return EMPTY_SLOT
    if kind == "add_rmsnorm_dynamic_quant_active":
        if (len(contract) == 5 and _is_tensor_seq(contract[2])
                and _is_tensor_seq(contract[3])):
            names = ("x", "residual", "gamma", "beta")
            inputs = [_tensor_record(names[index], "input", spec, f"contract[2][{index}]",
                                     attrs={"not_a_payload_value": names[index] == "beta"})
                      for index, spec in enumerate(wire_array(contract[2]))
                      if _tensor_representation(spec) != (NULL, NULL)]
            outputs = _named_tensors("output", "output", contract[3], "contract[3]")
            return Slot.of((inputs, outputs, [], {}))
        return EMPTY_SLOT
    if kind == "rmsnorm_mxquant_active":
        if len(contract) == 6 and all(_is_tensor(item) for item in islice(contract, 2, len(contract))):
            return Slot.of(([_tensor_record("x", "input", contract[2], "contract[2]"),
                     _tensor_record("gamma", "input", contract[3], "contract[3]")],
                    [_tensor_record("output", "output", contract[4], "contract[4]"),
                     _tensor_record("scale", "output", contract[5], "contract[5]",
                                    attrs={"not_a_payload_value": True})], [], {}))
        return EMPTY_SLOT
    if kind in {"swiglu", "relu"}:
        if len(contract) == 3:
            spec = (contract[1], contract[2], "ND")
            return Slot.of(([_tensor_record("input", "input", spec, "contract[1:3]")],
                    [_tensor_record("output", "output", spec, "contract[1:3]")], [], {}))
        return EMPTY_SLOT
    if kind == "slice_copy":
        if len(contract) == 5:
            source = (contract[1], contract[3], "ND")
            target = (contract[2], contract[4], "ND")
            return Slot.of(([_tensor_record("input", "input", source, "contract[1,3]")],
                    [_tensor_record("output", "output", target, "contract[2,4]")], [], {}))
        return EMPTY_SLOT
    if kind == "transpose_batchmatmul_active":
        if len(contract) == 6:
            batch, rows, n, k = wire_shape(contract[2]).value
            view = operator.native.native_tensor_view
            if view.kind == "transpose_batchmatmul":
                in_shape = _shape(view.input_shape.value if view.input_shape.present else NULL)
                wt_shape = _shape(view.weight_shape.value if view.weight_shape.present else NULL)
                out_shape = _shape(view.output_shape.value if view.output_shape.present else NULL)
            else:
                in_shape = wt_shape = out_shape = NULL
            if in_shape is not NULL and wt_shape is not NULL and out_shape is not NULL:
                in_attrs: WireFields = {"shape_basis": "declared_native_tensor_view"}
                if view.input_permutation.present and view.input_permutation.value:
                    in_attrs["permutation"] = list(view.input_permutation.value)
                out_attrs: WireFields = {"shape_basis": "declared_native_tensor_view"}
                if view.output_permutation.present and view.output_permutation.value:
                    out_attrs["permutation"] = list(view.output_permutation.value)
                return Slot.of((
                    [_tensor_record("input", "input", (in_shape, contract[3], "ND"),
                                    "contract[2:5]", attrs=in_attrs),
                     _tensor_record("weight", "input", (wt_shape, contract[4], "ND"),
                                    "contract[2:5]", attrs={"shape_basis": "declared_native_tensor_view"})],
                    [_tensor_record("output", "output", (out_shape, contract[5], "ND"),
                                    "contract[2:5]", attrs=out_attrs)], [], {},
                ))
            activation = ([batch, rows, k], contract[3], "ND")
            weight = ([batch, k, n], contract[4], "ND")
            output = ([batch, rows, n], contract[5], "ND")
            return Slot.of(([_tensor_record("input", "input", activation, "contract[2:5]",
                                    attrs={"shape_basis": "batch_rows_n_k_convention"}),
                     _tensor_record("weight", "input", weight, "contract[2:5]",
                                    attrs={"shape_basis": "batch_rows_n_k_convention"})],
                    [_tensor_record("output", "output", output, "contract[2:5]")], [], {}))
        return EMPTY_SLOT
    if kind == "causal_conv1d_active":
        if len(contract) == 7 and all(_is_tensor(item) for item in islice(contract, 2, len(contract))):
            inputs = [
                _tensor_record("x", "input", contract[2], "contract[2]"),
                _tensor_record("weight", "input", contract[3], "contract[3]"),
                _tensor_record("history", "input", contract[5], "contract[5]",
                               attrs={"state": True}),
            ]
            if _tensor_representation(contract[4]) != (NULL, NULL):
                inputs.append(_tensor_record("bias", "input", contract[4], "contract[4]"))
            outputs = [_tensor_record("output", "output", contract[6], "contract[6]")]
            return Slot.of((inputs, outputs, [], {}))
        return EMPTY_SLOT
    if kind == "kv_cache_store_active_elements":
        if len(contract) == 4 and len(wire_array(contract[2])) == 2:
            values = []
            for name, element_spec in zip(("key", "value"), wire_array(contract[2]), strict=True):
                elements, dtype = wire_array(element_spec)
                values.append(_value(
                    name, "input", dtype=dtype, shape=NULL,
                    attrs={"source": "contract[2]", "elements": elements,
                           "shape_basis": "active_element_count_only"},
                    contract="active_element_count"))
            return Slot.of((values, [], [], {"slot_shape": list(wire_array(contract[3]))}))
        return EMPTY_SLOT
    if kind in {"rmsnorm", "add_rmsnorm"}:
        if len(contract) == 4:
            spec = (contract[1], contract[2], "ND")
            inputs = [_tensor_record("x", "input", spec, "contract[1:3]")]
            if contract[3]:
                inputs.append(_tensor_record("weight", "input",
                                             ((wire_shape(contract[1]).value[-1],), contract[2], "ND"),
                                             "contract[1,3]"))
            outputs = [_tensor_record("output", "output", spec, "contract[1:3]")]
            return Slot.of((inputs, outputs, [], {}))
        return EMPTY_SLOT
    return EMPTY_SLOT


def _scan_tensors(value: WireValue, path: str) -> list[tuple[str, TensorSpec]]:
    """Collect declared tensor triples with their structural path."""
    tensor = _tensor_spec(value)
    if tensor.present:
        return [(path, tensor.value)] if (tensor.value[1], tensor.value[2]) != (NULL, NULL) else []
    return [
        item
        for index, child in enumerate(wire_array(value))
        for item in _scan_tensors(child, f"{path}[{index}]")
    ]


def _typed_record_value(
    record: WireMap, default_role: str, *, name: WireValue = NULL, op_id: str = "",
) -> ValueRecord:
    raw_layout = wire_map(wire_field(record, "layout"))
    logical = _first_wire(wire_field(record, "logical_shape"), wire_field(record, "shape"), wire_field(raw_layout, "shape"))
    storage = _first_wire(wire_field(record, "storage_shape"), wire_field(raw_layout, "storage_shape"), logical)
    strides = _first_wire(wire_field(record, "strides"), wire_field(raw_layout, "strides"))
    offset = wire_field(record, "offset", wire_field(raw_layout, "offset", 0))
    output = _port_name(wire_field(record, "output"), _port_name(name, default_role))
    attrs: WireFields = {
        "source": wire_text(wire_field(record, "source")) or f"{op_id}:{output}",
        "layout_source": "typed_record" if raw_layout else "not_declared",
        "declared_contract": wire_field(record, "contract", ""),
    }
    for key in ("consumer", "consumer_field", "value_id", "semantic_op",
                "semantic_producer", "semantic_output", "access_shape",
                "read_elements", "repeats", "read_bytes", "member", "port"):
        if wire_field(record, key) is not NULL:
            attrs[key] = record[key]
    if wire_field(record, "hbm_materialized") is not NULL:
        attrs["hbm_materialized"] = record["hbm_materialized"]
    layout_kind = wire_field(record, "layout_kind")
    if not (isinstance(layout_kind, str)
            and (layout_kind.upper() in _TENSOR_LAYOUTS or layout_kind == "strided")):
        layout_kind = "strided" if raw_layout else NULL
    return _value(
        _port_name(name, output), wire_text(wire_field(record, "role")) or default_role,
        producer=wire_text(wire_field(record, "producer")) or op_id, output=output,
        dtype=wire_field(record, "dtype"), shape=logical, storage_shape=storage,
        strides=strides, offset=offset, layout_kind=layout_kind,
        quant=wire_field(record, "quant", ""), attrs=attrs,
        materialized=wire_field(record, "materialized"),
        contract=wire_text(wire_field(record, "contract")), logical_bytes=wire_field(record, "bytes"),
        storage_bytes=wire_field(record, "storage_bytes"), write_bytes=wire_field(record, "write_bytes"),
        declared_bytes=wire_field(record, "declared_bytes"), storage=wire_field(record, "storage", ""),
        alias_of=wire_field(record, "alias_of", ""), state_version=wire_field(record, "state_version"),
        binding=wire_field(record, "binding"), binding_name=wire_field(record, "binding_name"))
