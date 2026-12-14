# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Canonical matrix and native operator structure contracts.

[Role] Project matrix and native operator execution metadata into canonical
  structure contract dictionaries consumed by structure exports and profiler SSOT.
[Invariants] Pure deterministic projections preserving exact contract keys.
[Timeouts & Locks] In-memory metadata inspection; no I/O or locks.
[Side-Effect Policy] Pure read-only projections."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TypeAlias, TypeGuard

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.op_contracts import EMPTY_STRUCTURE_OP_SEMANTICS, StructureOpSemantics
from mindie_agent.sim.ir.op_extended_contracts import StructureExecutionDeclaration
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, Slot

WireValue: TypeAlias = (
    JsonNull | bool | int | float | str | Sequence["WireValue"] | Mapping[str, "WireValue"]
)
WireMap: TypeAlias = Mapping[str, WireValue]
WireFields: TypeAlias = dict[str, WireValue]
Contract: TypeAlias = tuple[WireValue, ...]
Shape: TypeAlias = tuple[int, ...]
NULL = JsonNull.NULL
ABSENT_TENSOR: tuple[Shape, JsonNull, JsonNull] = ((), NULL, NULL)


def is_wire_array(value: WireValue) -> TypeGuard[Sequence[WireValue]]:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def is_wire_dict(value: WireValue) -> TypeGuard[WireFields]:
    return isinstance(value, dict)


def wire_array(value: WireValue) -> Sequence[WireValue]:
    return value if is_wire_array(value) else ()


def wire_map(value: WireValue) -> WireMap:
    return value if isinstance(value, Mapping) else {}


def wire_field(fields: WireMap, key: str, default: WireValue = NULL) -> WireValue:
    # Historical exports use Python null. Keep it at the wire boundary.
    value = fields.get(key, default)
    return NULL if value is None else value


def wire_text(value: WireValue, default: str = "") -> str:
    return value if isinstance(value, str) else default


def wire_int(value: WireValue) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("structure_integer_required")
    return value


def wire_number(value: WireValue) -> Slot[float]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return Slot.of(float(value))
    return EMPTY_SLOT


def wire_shape(value: WireValue) -> Slot[Shape]:
    if not is_wire_array(value):
        return EMPTY_SLOT
    dims = []
    for dim in value:
        if not isinstance(dim, int) or isinstance(dim, bool):
            return EMPTY_SLOT
        dims.append(dim)
    return Slot.of(tuple(dims))


def wire_truth(value: WireValue) -> bool:
    return value is not NULL and bool(value)


def _read_text(fields: WireMap, key: str) -> str | JsonNull:
    value = wire_field(fields, key)
    return value if isinstance(value, str) else NULL


def _read_number(fields: WireMap, key: str) -> int | float | JsonNull:
    value = wire_field(fields, key)
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else NULL


def _read_flag(fields: WireMap, key: str) -> bool | JsonNull:
    value = wire_field(fields, key)
    return value if isinstance(value, bool) else NULL


def _read_array(fields: WireMap, key: str) -> Sequence[WireValue] | JsonNull:
    value = wire_field(fields, key)
    return value if is_wire_array(value) else NULL


def _read_map(fields: WireMap, key: str) -> WireMap:
    return wire_map(wire_field(fields, key))


def _read_slot(fields: WireMap, key: str) -> Slot[WireValue]:
    return Slot.of(wire_field(fields, key)) if key in fields else EMPTY_SLOT


def _read_map_slot(fields: WireMap, key: str) -> Slot[WireMap]:
    value = wire_field(fields, key)
    return Slot.of(value) if isinstance(value, Mapping) else EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class PrecisionDeclaration:
    activation_format: str | JsonNull
    input_format: str | JsonNull
    weight_format: str | JsonNull
    output_format: str | JsonNull
    compute_format: str | JsonNull
    input_dtype: str | JsonNull
    weight_dtype: str | JsonNull
    output_dtype: str | JsonNull
    bias_dtype: str | JsonNull
    activation_scale_format: str | JsonNull
    weight_scale_format: str | JsonNull
    weight_scale_storage_format: str | JsonNull
    output_scale_format: str | JsonNull
    activation_producer: str | JsonNull
    quant_category: str | JsonNull
    activation_group_size: int | float | JsonNull
    activation_scale_bytes: int | float | JsonNull
    weight_scale_bytes: int | float | JsonNull
    weight_scale_storage_bytes: int | float | JsonNull
    weight_scale_group_size: int | float | JsonNull
    output_scale_bytes: int | float | JsonNull
    bias: bool
    activation_scale_in_mte2: bool | JsonNull
    dequant_before_compute: bool | JsonNull
    input_shape: Sequence[WireValue] | JsonNull
    weight_shape: Sequence[WireValue] | JsonNull
    output_shape: Sequence[WireValue] | JsonNull
    bias_shape: Sequence[WireValue] | JsonNull
    physical_shape: Sequence[WireValue] | JsonNull
    activation_scale_shape: Sequence[WireValue] | JsonNull
    weight_scale_shape: Sequence[WireValue] | JsonNull
    output_scale_shape: Sequence[WireValue] | JsonNull
    quantization: WireValue

    @classmethod
    def from_wire(cls, fields: WireMap) -> PrecisionDeclaration:
        return cls(
            activation_format=_read_text(fields, "activation_format"),
            input_format=_read_text(fields, "input_format"),
            weight_format=_read_text(fields, "weight_format"),
            output_format=_read_text(fields, "output_format"),
            compute_format=_read_text(fields, "compute_format"),
            input_dtype=_read_text(fields, "input_dtype"),
            weight_dtype=_read_text(fields, "weight_dtype"),
            output_dtype=_read_text(fields, "output_dtype"),
            bias_dtype=_read_text(fields, "bias_dtype"),
            activation_scale_format=_read_text(fields, "activation_scale_format"),
            weight_scale_format=_read_text(fields, "weight_scale_format"),
            weight_scale_storage_format=_read_text(fields, "weight_scale_storage_format"),
            output_scale_format=_read_text(fields, "output_scale_format"),
            activation_producer=_read_text(fields, "activation_producer"),
            quant_category=_read_text(fields, "quant_category"),
            activation_group_size=_read_number(fields, "activation_group_size"),
            activation_scale_bytes=_read_number(fields, "activation_scale_bytes"),
            weight_scale_bytes=_read_number(fields, "weight_scale_bytes"),
            weight_scale_storage_bytes=_read_number(fields, "weight_scale_storage_bytes"),
            weight_scale_group_size=_read_number(fields, "weight_scale_group_size"),
            output_scale_bytes=_read_number(fields, "output_scale_bytes"),
            bias=wire_truth(wire_field(fields, "bias")),
            activation_scale_in_mte2=_read_flag(fields, "activation_scale_in_mte2"),
            dequant_before_compute=_read_flag(fields, "dequant_before_compute"),
            input_shape=_read_array(fields, "input_shape"),
            weight_shape=_read_array(fields, "weight_shape"),
            output_shape=_read_array(fields, "output_shape"),
            bias_shape=_read_array(fields, "bias_shape"),
            physical_shape=_read_array(fields, "physical_shape"),
            activation_scale_shape=_read_array(fields, "activation_scale_shape"),
            weight_scale_shape=_read_array(fields, "weight_scale_shape"),
            output_scale_shape=_read_array(fields, "output_scale_shape"),
            quantization=wire_field(fields, "quantization"),
        )


@dataclass(frozen=True, slots=True)
class MatrixDeclaration:
    matrix_mapping_domain: str | JsonNull
    routing_basis: str | JsonNull
    matrix_weight_bank_groups: int | float | JsonNull
    matrix_groups: Slot[WireValue]
    expected_rows: Slot[WireValue]
    mc2_unfused_storage: Slot[WireMap]
    matrix_wrapper: WireMap
    w4a8_msd_down_ledger: WireMap
    w4a8_msd_down: WireMap
    input_capacity_shape: Sequence[WireValue] | JsonNull
    output_capacity_shape: Sequence[WireValue] | JsonNull
    activation_scale_capacity_shape: Sequence[WireValue] | JsonNull
    w4a8_msd_down_phases: Sequence[WireValue] | JsonNull
    w4a8_msd_down_limitations: Sequence[WireValue] | JsonNull

    @classmethod
    def from_wire(cls, fields: WireMap) -> MatrixDeclaration:
        return cls(
            matrix_mapping_domain=_read_text(fields, "matrix_mapping_domain"),
            routing_basis=_read_text(fields, "routing_basis"),
            matrix_weight_bank_groups=_read_number(fields, "matrix_weight_bank_groups"),
            matrix_groups=_read_slot(fields, "matrix_groups"),
            expected_rows=_read_slot(fields, "expected_rows"),
            mc2_unfused_storage=_read_map_slot(fields, "mc2_unfused_storage"),
            matrix_wrapper=_read_map(fields, "matrix_wrapper"),
            w4a8_msd_down_ledger=_read_map(fields, "w4a8_msd_down_ledger"),
            w4a8_msd_down=_read_map(fields, "w4a8_msd_down"),
            input_capacity_shape=_read_array(fields, "input_capacity_shape"),
            output_capacity_shape=_read_array(fields, "output_capacity_shape"),
            activation_scale_capacity_shape=_read_array(fields, "activation_scale_capacity_shape"),
            w4a8_msd_down_phases=_read_array(fields, "w4a8_msd_down_phases"),
            w4a8_msd_down_limitations=_read_array(fields, "w4a8_msd_down_limitations"),
        )


@dataclass(frozen=True, slots=True)
class NormalizationDeclaration:
    native_norm_kind: str | JsonNull
    norm_parameter_dtype: str | JsonNull
    norm_kind: str | JsonNull
    norm_auxiliary_scope: str | JsonNull
    norm_has_weight: bool | JsonNull
    norm_has_bias: bool | JsonNull
    gate_present: bool | JsonNull
    norm_multiply_before_output_cast: bool | JsonNull
    norm_group_width: int | float | JsonNull
    norm_weight_offset: int | float | JsonNull

    @classmethod
    def from_wire(cls, fields: WireMap) -> NormalizationDeclaration:
        return cls(
            native_norm_kind=_read_text(fields, "native_norm_kind"),
            norm_parameter_dtype=_read_text(fields, "norm_parameter_dtype"),
            norm_kind=_read_text(fields, "norm_kind"),
            norm_auxiliary_scope=_read_text(fields, "norm_auxiliary_scope"),
            norm_has_weight=_read_flag(fields, "norm_has_weight"),
            norm_has_bias=_read_flag(fields, "norm_has_bias"),
            gate_present=_read_flag(fields, "gate_present"),
            norm_multiply_before_output_cast=_read_flag(fields, "norm_multiply_before_output_cast"),
            norm_group_width=_read_number(fields, "norm_group_width"),
            norm_weight_offset=_read_number(fields, "norm_weight_offset"),
        )


@dataclass(frozen=True, slots=True)
class RecurrentDeclaration:
    gate_dtype: str | JsonNull
    beta_dtype: str | JsonNull
    a_dtype: str | JsonNull
    b_dtype: str | JsonNull
    a_log_dtype: str | JsonNull
    legacy_a_log_dtype: str | JsonNull
    decay_dtype: str | JsonNull
    dt_bias_dtype: str | JsonNull
    state_dtype: str | JsonNull
    dtype: str | JsonNull
    caller_implementation: str | JsonNull
    recurrent_attention_kind: str | JsonNull
    heads: int | float | JsonNull
    key_heads: int | float | JsonNull
    dk: int | float | JsonNull
    dv: int | float | JsonNull
    head_dim_k: int | float | JsonNull
    head_dim_v: int | float | JsonNull
    chunk: int | float | JsonNull
    dim: int | float | JsonNull
    width: int | float | JsonNull
    state_history_slots: int | float | JsonNull
    state_element_bytes: int | float | JsonNull
    kernel_width: int | float | JsonNull
    tokens: int | float | JsonNull
    state_v_first: bool | JsonNull
    use_initial_state: bool | JsonNull
    output_final_state: bool | JsonNull
    has_dt_bias: bool | JsonNull
    lengths: Sequence[WireValue] | JsonNull
    outputs: Sequence[WireValue] | JsonNull
    cache_indices: WireValue
    has_initial_state: WireValue
    sequence_tokens: Sequence[WireValue] | JsonNull
    state_rows: WireValue
    dispatch: WireMap
    index_dtypes: WireMap
    output_dtypes: WireMap

    @classmethod
    def from_wire(cls, fields: WireMap) -> RecurrentDeclaration:
        return cls(
            gate_dtype=_read_text(fields, "gate_dtype"),
            beta_dtype=_read_text(fields, "beta_dtype"),
            a_dtype=_read_text(fields, "a_dtype"),
            b_dtype=_read_text(fields, "b_dtype"),
            a_log_dtype=_read_text(fields, "a_log_dtype"),
            legacy_a_log_dtype=_read_text(fields, "A_log_dtype"),
            decay_dtype=_read_text(fields, "decay_dtype"),
            dt_bias_dtype=_read_text(fields, "dt_bias_dtype"),
            state_dtype=_read_text(fields, "state_dtype"),
            dtype=_read_text(fields, "dtype"),
            caller_implementation=_read_text(fields, "caller_implementation"),
            recurrent_attention_kind=_read_text(fields, "recurrent_attention_kind"),
            heads=_read_number(fields, "heads"),
            key_heads=_read_number(fields, "key_heads"),
            dk=_read_number(fields, "dk"),
            dv=_read_number(fields, "dv"),
            head_dim_k=_read_number(fields, "head_dim_k"),
            head_dim_v=_read_number(fields, "head_dim_v"),
            chunk=_read_number(fields, "chunk"),
            dim=_read_number(fields, "dim"),
            width=_read_number(fields, "width"),
            state_history_slots=_read_number(fields, "state_history_slots"),
            state_element_bytes=_read_number(fields, "state_element_bytes"),
            kernel_width=_read_number(fields, "kernel_width"),
            tokens=_read_number(fields, "tokens"),
            state_v_first=_read_flag(fields, "state_v_first"),
            use_initial_state=_read_flag(fields, "use_initial_state"),
            output_final_state=_read_flag(fields, "output_final_state"),
            has_dt_bias=_read_flag(fields, "has_dt_bias"),
            lengths=_read_array(fields, "lengths"),
            outputs=_read_array(fields, "outputs"),
            cache_indices=wire_field(fields, "cache_indices"),
            has_initial_state=wire_field(fields, "has_initial_state"),
            sequence_tokens=_read_array(fields, "sequence_tokens"),
            state_rows=wire_field(fields, "state_rows"),
            dispatch=_read_map(fields, "dispatch"),
            index_dtypes=_read_map(fields, "metadata_dtypes"),
            output_dtypes=_read_map(fields, "output_dtypes"),
        )


@dataclass(frozen=True, slots=True)
class NativeTensorView:
    kind: str
    query_dtype: str
    cache_dtype: str
    weight_dtype: str
    scale_dtype: str
    output_dtype: str
    layout: str
    input_shape: Slot[Shape]
    weight_shape: Slot[Shape]
    query_shape: Slot[Shape]
    cache_head_shape: Slot[Shape]
    output_shape: Slot[Shape]
    input_permutation: Slot[Shape]
    output_permutation: Slot[Shape]
    batch: int | float | JsonNull
    rows: int | float | JsonNull
    n: int | float | JsonNull
    k: int | float | JsonNull

    @classmethod
    def from_wire(cls, fields: WireMap) -> NativeTensorView:
        return cls(
            kind=wire_text(wire_field(fields, "kind")),
            query_dtype=wire_text(wire_field(fields, "query_dtype")),
            cache_dtype=wire_text(wire_field(fields, "cache_dtype")),
            weight_dtype=wire_text(wire_field(fields, "weight_dtype")),
            scale_dtype=wire_text(wire_field(fields, "scale_dtype")),
            output_dtype=wire_text(wire_field(fields, "output_dtype")),
            layout=wire_text(wire_field(fields, "layout")),
            input_shape=wire_shape(wire_field(fields, "input_shape")),
            weight_shape=wire_shape(wire_field(fields, "weight_shape")),
            query_shape=wire_shape(wire_field(fields, "query_shape")),
            cache_head_shape=wire_shape(wire_field(fields, "cache_head_shape")),
            output_shape=wire_shape(wire_field(fields, "output_shape")),
            input_permutation=wire_shape(wire_field(fields, "input_permutation")),
            output_permutation=wire_shape(wire_field(fields, "output_permutation")),
            batch=_read_number(fields, "batch"),
            rows=_read_number(fields, "rows"),
            n=_read_number(fields, "n"),
            k=_read_number(fields, "k"),
        )


@dataclass(frozen=True, slots=True)
class AttentionTensorView:
    kind: str
    compressor_kind: str
    arch_family: str
    logical_layout: str
    kv_storage: str
    query_dtype: str
    key_dtype: str
    value_dtype: str
    cache_dtype: str
    output_dtype: str
    query_shape: Slot[Shape]
    key_shape: Slot[Shape]
    value_shape: Slot[Shape]
    output_shape: Slot[Shape]
    key_tail_shape: Slot[Shape]
    value_tail_shape: Slot[Shape]
    query_rope_shape: Slot[Shape]
    cache_head_shape: Slot[Shape]
    rope_cache_head_shape: Slot[Shape]
    batch_count: int | float | JsonNull
    original_cache_row_bytes: int | float | JsonNull
    compressed_cache_row_bytes: int | float | JsonNull
    kv_quant_mode: int | float | JsonNull
    compressed_cache: bool | JsonNull

    @classmethod
    def from_wire(cls, fields: WireMap) -> AttentionTensorView:
        return cls(
            kind=wire_text(wire_field(fields, "kind")),
            compressor_kind=wire_text(wire_field(fields, "compressor_kind")),
            arch_family=wire_text(wire_field(fields, "arch_family")),
            logical_layout=wire_text(wire_field(fields, "logical_layout")),
            kv_storage=wire_text(wire_field(fields, "kv_storage")),
            query_dtype=wire_text(wire_field(fields, "query_dtype")),
            key_dtype=wire_text(wire_field(fields, "key_dtype")),
            value_dtype=wire_text(wire_field(fields, "value_dtype")),
            cache_dtype=wire_text(wire_field(fields, "cache_dtype")),
            output_dtype=wire_text(wire_field(fields, "output_dtype")),
            query_shape=wire_shape(wire_field(fields, "query_shape")),
            key_shape=wire_shape(wire_field(fields, "key_shape")),
            value_shape=wire_shape(wire_field(fields, "value_shape")),
            output_shape=wire_shape(wire_field(fields, "output_shape")),
            key_tail_shape=wire_shape(wire_field(fields, "key_tail_shape")),
            value_tail_shape=wire_shape(wire_field(fields, "value_tail_shape")),
            query_rope_shape=wire_shape(wire_field(fields, "query_rope_shape")),
            cache_head_shape=wire_shape(wire_field(fields, "cache_head_shape")),
            rope_cache_head_shape=wire_shape(wire_field(fields, "rope_cache_head_shape")),
            batch_count=_read_number(fields, "batch_count"),
            original_cache_row_bytes=_read_number(fields, "original_cache_row_bytes"),
            compressed_cache_row_bytes=_read_number(fields, "compressed_cache_row_bytes"),
            kv_quant_mode=_read_number(fields, "kv_quant_mode"),
            compressed_cache=_read_flag(fields, "compressed_cache"),
        )


@dataclass(frozen=True, slots=True)
class CacheTensorView:
    key_shape: Slot[Shape]
    value_shape: Slot[Shape]
    slot_shape: Slot[Shape]
    key_dtype: str
    value_dtype: str

    @classmethod
    def from_wire(cls, fields: WireMap) -> CacheTensorView:
        return cls(
            key_shape=wire_shape(wire_field(fields, "key_shape")),
            value_shape=wire_shape(wire_field(fields, "value_shape")),
            slot_shape=wire_shape(wire_field(fields, "slot_shape")),
            key_dtype=wire_text(wire_field(fields, "key_dtype")),
            value_dtype=wire_text(wire_field(fields, "value_dtype")),
        )


@dataclass(frozen=True, slots=True)
class NativeDeclaration:
    native_kind: str | JsonNull
    program_kind: str | JsonNull
    native_tensor_layout: str | JsonNull
    cache_kind: str | JsonNull
    native_tensor_view: NativeTensorView
    attention_tensor_view: AttentionTensorView
    attention_tensor_wire: WireValue
    cache_tensor_view: CacheTensorView
    implementation_binding: WireMap
    paged_mla_geometry: WireMap
    indexed_attention_geometry: WireMap
    sharedkv_attention_geometry: WireMap

    @classmethod
    def from_wire(cls, fields: WireMap) -> NativeDeclaration:
        attention_wire = wire_field(fields, "attention_tensor_view")
        return cls(
            native_kind=_read_text(fields, "native_kind"),
            program_kind=_read_text(fields, "program_kind"),
            native_tensor_layout=_read_text(fields, "native_tensor_layout"),
            cache_kind=_read_text(fields, "cache_kind"),
            native_tensor_view=NativeTensorView.from_wire(_read_map(fields, "native_tensor_view")),
            attention_tensor_view=AttentionTensorView.from_wire(wire_map(attention_wire)),
            attention_tensor_wire=attention_wire,
            cache_tensor_view=CacheTensorView.from_wire(_read_map(fields, "cache_tensor_view")),
            implementation_binding=_read_map(fields, "implementation_binding"),
            paged_mla_geometry=_read_map(fields, "paged_mla_geometry"),
            indexed_attention_geometry=_read_map(fields, "indexed_attention_geometry"),
            sharedkv_attention_geometry=_read_map(fields, "sharedkv_attention_geometry"),
        )


@dataclass(frozen=True, slots=True)
class LayoutDeclaration:
    """A source or target view as declared, including partial historical views."""

    shape: Slot[Shape]
    storage_shape: Slot[Shape]
    strides: Slot[Shape]
    offset: int

    @classmethod
    def from_wire(cls, fields: WireMap) -> LayoutDeclaration:
        offset = wire_field(fields, "offset")
        return cls(
            shape=wire_shape(wire_field(fields, "shape")),
            storage_shape=wire_shape(wire_field(fields, "storage_shape")),
            strides=wire_shape(wire_field(fields, "strides")),
            offset=wire_int(offset) if wire_truth(offset) else 0,
        )


def _read_layout(fields: WireMap, key: str) -> Slot[LayoutDeclaration]:
    value = _read_map(fields, key)
    return Slot.of(LayoutDeclaration.from_wire(value)) if value else EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class ValueDeclarations:
    materialization_reason: str | JsonNull
    source_output: str | JsonNull
    activation_kind: str | JsonNull
    read_bytes: int | float | JsonNull
    read_bytes_override: Slot[WireValue]
    fused_origin_scopes: Sequence[WireValue] | JsonNull
    source_layouts: tuple[LayoutDeclaration, ...]
    source_layout: Slot[LayoutDeclaration]
    target_layout: Slot[LayoutDeclaration]
    native_source: WireMap
    gqa_decode: WireMap
    program_execution: WireMap
    transform_boundary: Slot[WireMap]
    gdn_state_contract: WireValue
    gdn_state_effects: WireValue

    @classmethod
    def from_wire(cls, fields: WireMap) -> ValueDeclarations:
        return cls(
            materialization_reason=_read_text(fields, "materialization_reason"),
            source_output=_read_text(fields, "source_output"),
            activation_kind=_read_text(fields, "activation_kind"),
            read_bytes=_read_number(fields, "read_bytes"),
            read_bytes_override=_read_slot(fields, "read_bytes_override"),
            fused_origin_scopes=_read_array(fields, "fused_origin_scopes"),
            source_layouts=tuple(
                LayoutDeclaration.from_wire(value)
                for value in wire_array(wire_field(fields, "source_layouts"))
                if isinstance(value, Mapping)
            ),
            source_layout=_read_layout(fields, "source_layout"),
            target_layout=_read_layout(fields, "target_layout"),
            native_source=_read_map(fields, "native_source"),
            gqa_decode=_read_map(fields, "gqa_decode"),
            program_execution=_read_map(fields, "program_execution"),
            transform_boundary=_read_map_slot(fields, "transform_boundary"),
            gdn_state_contract=wire_field(fields, "gdn_state_contract"),
            gdn_state_effects=wire_field(fields, "gdn_state_effects"),
        )


def _structure_op_semantics(fields: WireMap) -> StructureOpSemantics:
    """Decode the named structure semantics at the wire boundary."""
    def integer(key: str, source: WireMap = fields) -> Slot[int]:
        value = wire_field(source, key)
        return Slot.of(value) if isinstance(value, int) and not isinstance(value, bool) else EMPTY_SLOT

    def text(key: str, source: WireMap = fields) -> Slot[str]:
        value = _read_text(source, key)
        return Slot.of(value) if isinstance(value, str) else EMPTY_SLOT

    def flag(key: str) -> Slot[bool]:
        value = _read_flag(fields, key)
        return Slot.of(value) if isinstance(value, bool) else EMPTY_SLOT

    def dtype(key: str) -> Slot[DTypeCode]:
        name = wire_text(wire_field(fields, key)).strip().lower()
        return next((Slot.of(code) for code in DTypeCode if code.value == name), EMPTY_SLOT)

    execution_fields = _read_map_slot(fields, "execution").value_or(fields)
    absorbed = wire_field(execution_fields, "absorbed_source_ops")
    execution = StructureExecutionDeclaration(
        gate_width=integer("gate_width", execution_fields),
        input_capacity_rows=integer("input_capacity_rows", execution_fields),
        semantic_recipe=text("semantic_recipe", execution_fields),
        structure_model_scope=text("structure_model_scope", execution_fields).map(op_enums.parse_model_scope),
        absorbed_source_ops=Slot.of(tuple(value for value in absorbed if isinstance(value, str)))
        if is_wire_array(absorbed) and all(isinstance(value, str) for value in absorbed) else EMPTY_SLOT,
    )
    return StructureOpSemantics(
        norm_eps=wire_number(wire_field(fields, "norm_eps")),
        epsilon=wire_number(wire_field(fields, "epsilon")),
        norm_weight_offset=wire_number(wire_field(fields, "norm_weight_offset")),
        activation_beta=wire_number(wire_field(fields, "activation_beta")),
        activation_linear_beta=wire_number(wire_field(fields, "activation_linear_beta")),
        scale=wire_number(wire_field(fields, "scale")),
        execution=Slot.of(execution) if execution != StructureExecutionDeclaration() else EMPTY_SLOT,
        norm_has_weight=flag("norm_has_weight"), norm_has_bias=flag("norm_has_bias"), causal=flag("causal"),
        reduction_width=integer("reduction_width"), activation_group_size=integer("activation_group_size"),
        window=integer("window"), conv_kernel=integer("conv_kernel"), slots=integer("slots"),
        query_tokens=integer("query_tokens"), context_tokens=integer("context_tokens"),
        query_heads=integer("query_heads"), kv_heads=integer("kv_heads"), head_dim=integer("head_dim"), cp=integer("cp"),
        norm_gamma_runtime_format=text("norm_gamma_runtime_format").map(op_enums.parse_numeric_format),
        norm_gamma_storage_format=text("norm_gamma_storage_format").map(op_enums.parse_numeric_format),
        activation_kind=text("activation_kind").map(op_enums.parse_activation_kind), state_layout=text("state_layout").map(op_enums.parse_recurrent_state_layout), commit_policy=text("commit_policy").map(op_enums.parse_commit_policy),
        activation_compute_dtype=dtype("activation_compute_dtype"), state_dtype=dtype("state_dtype"),
        conv_state_dtype=dtype("conv_state_dtype"), query_dtype=dtype("query_dtype"), kv_dtype=dtype("kv_dtype"),
    )


@dataclass(frozen=True, slots=True)
class StructureOperator:
    """Declared operator geometry and named structural declarations."""

    family: str
    recipe: str
    local_shape: Shape
    padded_shape: Shape
    semantic_shape: Slot[Shape]
    dtype: str
    source_boundary: str
    phase: str
    op_id: str
    layout: str
    deps: tuple[str, ...]
    returns: tuple[str, ...]
    precision: PrecisionDeclaration
    matrix: MatrixDeclaration
    norm: NormalizationDeclaration
    recurrent: RecurrentDeclaration
    native: NativeDeclaration
    values: ValueDeclarations
    op_semantics: StructureOpSemantics = EMPTY_STRUCTURE_OP_SEMANTICS

    @classmethod
    def from_wire(cls, fields: WireMap) -> StructureOperator:
        declared = _read_map(fields, "metadata")
        semantic = _read_map(declared, "semantic_metadata")
        typed = _read_map_slot(fields, "op_semantics")
        op_semantics = _structure_op_semantics(typed.value if typed.present else {**declared, **semantic})
        return cls(
            family=wire_text(wire_field(fields, "family")),
            recipe=wire_text(wire_field(fields, "recipe")),
            local_shape=wire_shape(wire_field(fields, "local_shape")).value_or(()),
            padded_shape=wire_shape(wire_field(fields, "padded_shape")).value_or(()),
            semantic_shape=wire_shape(wire_field(fields, "semantic_shape")),
            dtype=wire_text(wire_field(fields, "dtype")),
            source_boundary=wire_text(wire_field(fields, "source_boundary")),
            phase=wire_text(wire_field(fields, "phase")),
            op_id=wire_text(wire_field(fields, "op_id")),
            layout=wire_text(wire_field(fields, "layout")),
            deps=tuple(wire_text(value) for value in wire_array(wire_field(fields, "deps"))),
            returns=tuple(wire_text(value) for value in wire_array(wire_field(fields, "returns"))),
            precision=PrecisionDeclaration.from_wire(declared),
            matrix=MatrixDeclaration.from_wire(declared),
            norm=NormalizationDeclaration.from_wire(declared),
            recurrent=RecurrentDeclaration.from_wire(declared),
            native=NativeDeclaration.from_wire(declared),
            values=ValueDeclarations.from_wire(declared),
            op_semantics=op_semantics,
        )

def mxfp4_reference_coverage() -> WireFields:
    """Packed payload accounting does not supply native MXFP4 execution."""
    return {
        "kind": "partial_program",
        "reason": "mxfp4_native_execution_unmodeled",
        "missing_work": ["native_fp8_fp4_matrix_service_or_explicit_operand_conversion",
                         "microscale_application"],
        "basis": (
            "The declared program uses BF16 matrix service after an assumed fused "
            "dequantization; packed weight bytes and scale traffic are retained, "
            "but conversion and native MX execution have no physical program."),
    }


def matrix_contract(op: StructureOperator) -> Slot[Contract]:
    shape = op.local_shape
    if len(shape) != 3:
        return EMPTY_SLOT
    precision = (op.precision.activation_format, op.precision.weight_format, op.precision.output_format)
    if any(dtype is NULL for dtype in precision):
        return EMPTY_SLOT
    scales = (wire_shape(op.precision.activation_scale_shape).value_or(()),
              wire_text(op.precision.activation_scale_format))
    wrapper = op.matrix.matrix_mapping_domain == "single_group_dense_wrapper"
    grouped = (op.family == "grouped_gemm" or wrapper
               or wire_text(op.matrix.matrix_mapping_domain) in {"aggregate_experts", "equal_expert_groups"})
    if grouped:
        bank = op.matrix.matrix_weight_bank_groups
        if not isinstance(bank, int) or bank < 1 or op.precision.bias:
            return EMPTY_SLOT
        if wrapper:
            wrapper_fields = op.matrix.matrix_wrapper
            if (bank != 1 or wire_field(wrapper_fields, "input_rank") != 2
                    or wire_field(wrapper_fields, "graph_mode") != "eager"
                    or wire_shape(wire_field(wrapper_fields, "group_list_values")).value_or(()) != (shape[0],)):
                return EMPTY_SLOT
        if op.matrix.expected_rows.present and op.matrix.expected_rows.value != shape[0]:
            return EMPTY_SLOT
        if op.matrix.mc2_unfused_storage.present:
            storage = op.matrix.mc2_unfused_storage.value
            capacity = wire_int(storage["capacity_rows"])
            if (storage["valid_rows"] != shape[0] or capacity < shape[0]
                    or wire_shape(op.matrix.input_capacity_shape).value_or(()) != (capacity, shape[2])
                    or wire_shape(op.matrix.output_capacity_shape).value_or(()) != (capacity, shape[1])
                    or wire_shape(op.matrix.activation_scale_capacity_shape).value_or(()) != (capacity,)):
                return EMPTY_SLOT
            shape, scales = (capacity, shape[1], shape[2]), ((capacity,), scales[1])
        return Slot.of(("grouped_matrix", (bank, *shape), *precision, *scales))
    if op.matrix.matrix_groups.value_or(1) != 1:
        # The generic shape stores aggregate M; it does not encode batch axes.
        # Native TransposeBatchMatMul has its own explicit typed projection.
        return EMPTY_SLOT
    if op.precision.bias:
        if not wire_truth(op.precision.bias_shape) or not wire_truth(op.precision.bias_dtype) or scales[0]:
            return EMPTY_SLOT
        return Slot.of(("matrix_bias", shape, *precision,
                wire_shape(op.precision.bias_shape).value, op.precision.bias_dtype))
    return Slot.of(("matrix", shape, *precision, *scales))


def _has_w4a8_down_epilogue(op: StructureOperator) -> bool:
    phases = ("pre", "matrix", "post_dequant", "output")
    return (
        op.source_boundary == "kernel"
        and op.precision.compute_format == "int4"
        and bool(op.matrix.w4a8_msd_down)
        and tuple(wire_array(op.matrix.w4a8_msd_down_phases)) == phases
        and all(phase in op.matrix.w4a8_msd_down_ledger for phase in phases)
    )


def matrix_comparison_scope(op: StructureOperator) -> WireFields:
    grouped = op.family == "grouped_gemm" or wire_truth(op.matrix.matrix_mapping_domain)
    compared = ["logical_M_N_K", "activation_weight_output_precision",
                     "activation_scale_shape_dtype", *(["expert_bank_count"] if grouped else [])]
    not_compared = ["weight_scale_storage_representation", "scale_values",
                         "native_dispatch", "tiling",
                         *(["per_expert_row_histogram", "active_weight_reads", "group_list_values"]
                           if grouped else [])]
    scope: WireFields = {
        "kind": "grouped_matrix_active_geometry" if grouped else "matrix_active_geometry",
        "compared": compared,
        "not_compared": not_compared,
        "basis": "independently_declared_tensor_geometry; no_occurrence_or_workload_realization_proof",
    }
    if grouped:
        scope["routing_basis"] = wire_text(op.matrix.routing_basis, "undeclared")
        scope["work_assumption"] = (
            "Total rows constrain GEMM FLOPs, but the expert histogram and active weight "
            "reads remain those declared by the case.")
    if op.matrix.mc2_unfused_storage.present:
        scope["kind"] = "grouped_matrix_allocated_tensor_geometry"
        compared[0] = "allocated_M_and_matrix_N_K"
        not_compared.append("valid_grouped_rows_not_proven_by_tensor_capacity")
        scope["work_assumption"] = (
            "MC2 determines allocated tensor rows. Declared integer group-list values "
            "alone determine matrix FLOPs and active weight reads; allocation is not valid work.")
    if op.matrix.matrix_mapping_domain == "single_group_dense_wrapper":
        wrapper_fields = op.matrix.matrix_wrapper
        scope["kind"] = "source_selected_single_bank_matrix_geometry"
        scope["routing_basis"] = "source_wrapper_all_rows_in_one_group"
        scope["declared_group_list"] = list(wire_array(wrapper_fields["group_list_values"]))
        scope["work_assumption"] = (
            "One independently declared dense projection supplies every row to a "
            "single weight bank. The existing matrix program prices that projection; "
            "the wrapper declaration does not identify the captured occurrence.")
        scope["source_wrapper"] = wrapper_fields
    if wire_text(op.precision.weight_format) in {"int4", "w4a8"} and op.precision.activation_format == "int8":
        epilogue = ["packed_int4_output_rescale", "quantization_offset_correction"]
        if _has_w4a8_down_epilogue(op):
            binding_impl = wire_text(wire_field(op.native.implementation_binding, "implementation"))
            program_name = binding_impl if binding_impl else "ascend_w4a8_msd_grouped_down"
            scope["implemented_quantized_epilogue"] = {
                "program": program_name, "work": epilogue,
                "basis": "source_pre_matrix_post_dequant_output_ledger",
            }
            scope["source_program_limitations"] = list(wire_array(op.matrix.w4a8_msd_down_limitations))
        else:
            # Packed bytes alone do not implement MSD assist correction and
            # output rescaling. Only the selected complete source program does.
            scope["prediction_coverage"] = {
                "kind": "partial_program", "reason": "quantized_epilogue_unmodeled",
                "missing_work": epilogue,
                "basis": "declared_int4_int8_program_has_no_supported_correction_epilogue",
            }
    if op.precision.activation_scale_format == "fp8_e8m0":
        scope["mx_execution_assumption"] = (
            "Declared matrix compute-format work and operand-scale traffic; MX scale "
            "application and native instruction scheduling are not separately resolved. "
            "This does not infer an additional output epilogue from tensor descriptors.")
    if (wire_text(op.precision.weight_format) in {"mxfp4", "fp4", "fp4_e2m1"}
            and wire_truth(op.precision.dequant_before_compute)
            and wire_text(op.precision.compute_format) in {"bf16", "fp8_e4m3", "fp8_e5m2"}):
        scope["prediction_coverage"] = mxfp4_reference_coverage()
    return scope


#: CANN 9.2.1 official mixed-quant sparse MLA vs folded 544/320 DSL ABI.
MQSMLA_RECIPE = "cann_mixed_quant_sparse_flash_mla"
MQSMLA_SOURCE_RECIPE = "mixed_quant_sparse_flash_mla"
MQSMLA_NATIVE_KIND = cann_symbols.MixedQuantSparseFlashMla
DSL_MQSMLA_NATIVE_KIND = "tilelang_dsl.mixed_quant_sparse_flash_mla"
MQSMLA_RECIPES = frozenset({MQSMLA_RECIPE, MQSMLA_SOURCE_RECIPE})
MQSMLA_NATIVE_KINDS = frozenset({MQSMLA_NATIVE_KIND, DSL_MQSMLA_NATIVE_KIND})
MIXED_QUANT_NATIVE_KIND = "MixedQuantSparseFlashMla"
SPARSE_FLASH_ATTENTION_NATIVE = "SparseFlashAttention"
SPARSE_MLA_NATIVE_KIND = "SparseFlashMla"
SPARSE_SHARED_KV_NATIVE_KIND = "SparseAttnSharedkv"
GATED_RING_COMPRESSOR = "gated_ring"
A5_ARCH_FAMILY = "A5"
FLOATING_CACHE_DTYPES = frozenset({"bf16", "fp16", "bfloat16", "float16"})
# Packed window (FP8 values + BF16 scale per 32) and compressed
# (two FP4 per byte + BF16 scale per 16) rows of one 512-wide cache entry.
MQSMLA_WINDOW_ROW_BYTES = 544
MQSMLA_COMPRESSED_ROW_BYTES = 320
MQSMLA_FP8_ROW_BYTES = 608
MQSMLA_MXFP8_ROW_BYTES = 584
MQSMLA_CANN_PACKED_WIDTHS = frozenset({MQSMLA_FP8_ROW_BYTES, MQSMLA_MXFP8_ROW_BYTES})
MQSMLA_ORIGINAL_ROW_WIDTHS = frozenset({
    MQSMLA_WINDOW_ROW_BYTES, MQSMLA_FP8_ROW_BYTES, MQSMLA_MXFP8_ROW_BYTES,
})
MQSMLA_DSL_ROW_WIDTH_PAIR = (MQSMLA_WINDOW_ROW_BYTES, MQSMLA_COMPRESSED_ROW_BYTES)
MQSMLA_CANN_ROW_WIDTH_PAIRS = frozenset({
    (MQSMLA_FP8_ROW_BYTES, MQSMLA_FP8_ROW_BYTES),
    (MQSMLA_MXFP8_ROW_BYTES, MQSMLA_MXFP8_ROW_BYTES),
})
MQSMLA_ROW_WIDTH_PAIRS = frozenset({MQSMLA_DSL_ROW_WIDTH_PAIR}) | MQSMLA_CANN_ROW_WIDTH_PAIRS
MQSMLA_KV_QUANT_MODE_WIDTHS = {1: MQSMLA_FP8_ROW_BYTES, 2: MQSMLA_MXFP8_ROW_BYTES}
MQSMLA_HEAD_WIDTH = 512
MQSMLA_QUERY_RANK = 3
MQSMLA_CANN_CACHE_DTYPE = "fp8_e4m3"
MQSMLA_DSL_CACHE_DTYPE = "uint8"
MQSMLA_CACHE_DTYPE = MQSMLA_DSL_CACHE_DTYPE


def shared_kv_native_name(*, compressor_kind: str, arch_family: str, cache_dtype: str) -> str:
    """Generation and hardware select the native sparse operator family.

    ``gated_ring`` (V4.1) is always the sparse-flash MLA kernel. On A5 the V4
    ``weighted_pool`` family also uses sparse flash MLA, taking the mixed-quant
    variant whenever the cache is not a plain floating representation. The
    legacy A2/A3 shared-KV operator stays restricted to ``weighted_pool``.
    """
    if compressor_kind == GATED_RING_COMPRESSOR:
        return SPARSE_MLA_NATIVE_KIND
    if arch_family == A5_ARCH_FAMILY:
        return (SPARSE_MLA_NATIVE_KIND
                if cache_dtype in FLOATING_CACHE_DTYPES
                else MIXED_QUANT_NATIVE_KIND)
    return SPARSE_SHARED_KV_NATIVE_KIND


def grouped_situ_contract(view: WireMap) -> Slot[Contract]:
    """Verified MX A8W4 channel domain; routed row values remain independent."""
    experts, width, intermediate = (wire_int(view[key]) for key in (
        "local_experts", "input_width", "intermediate_width"))
    activation = wire_map(view["activation"])
    beta = wire_number(wire_field(activation, "activation_beta"))
    linear_beta = wire_number(wire_field(activation, "activation_linear_beta"))
    if (experts < 1 or width <= 0 or width % 64 or intermediate <= 0 or intermediate % 64
            or (view["input_dtype"], view["weight_dtype"], view["output_dtype"])
            != ("fp8_e4m3", "mxfp4", "fp8_e4m3")
            or wire_field(view, "intermediate_dtype") != "bf16"
            or wire_field(view, "weight_scale_group_size") != 32
            or wire_field(view, "input_scale_dtype") != "fp8_e8m0"
            or wire_field(view, "output_scale_dtype") != "fp8_e8m0"
            or wire_field(view, "input_scale_group_size") != 32
            or wire_field(view, "output_scale_group_size") != 32
            or wire_shape(wire_field(view, "input_scale_tail")).value_or(()) != (width // 64, 2)
            or wire_shape(wire_field(view, "output_scale_tail")).value_or(()) != (intermediate // 64, 2)
            or wire_field(activation, "activation_kind") != "situ"
            or wire_field(activation, "activation_compute_dtype") != "fp32"
            or not beta.present or beta.value <= 0
            or not linear_beta.present or linear_beta.value <= 0):
        return EMPTY_SLOT
    return Slot.of((
        "grouped_mlp_parameters_active", "GroupedMatmulSituQuant",
        (experts, width, intermediate), ("fp8_e4m3", "mxfp4", "fp8_e4m3"),
    ))


def add_rmsnorm_bias_contract(op: StructureOperator) -> Slot[Contract]:
    shape = op.local_shape
    if (op.norm.native_norm_kind != "AddRmsNormBias" or len(shape) != 2
            or not wire_truth(op.norm.norm_has_weight) or wire_truth(op.norm.norm_weight_offset)):
        return EMPTY_SLOT
    x = (shape, op.dtype, "ND")
    affine = ((shape[-1],), op.dtype, "ND")
    beta = affine if wire_truth(op.norm.norm_has_bias) else ABSENT_TENSOR
    return Slot.of(("native_tensor_abi", "AddRmsNormBias", (x, x, affine, beta),
            (x, ((shape[0], 1), "fp32", "ND"), x)))


def layer_norm_contract(op: StructureOperator) -> Slot[Contract]:
    """Mean/variance normalization with explicitly declared affine parameters."""
    shape = op.local_shape
    parameter_dtype = wire_text(op.norm.norm_parameter_dtype)
    if (op.family != "layernorm" or len(shape) != 2
            or not wire_truth(op.norm.norm_has_weight) or not wire_truth(op.norm.norm_has_bias)
            or not parameter_dtype):
        return EMPTY_SLOT
    x = (shape, op.dtype, "ND")
    affine = ((shape[-1],), parameter_dtype, "ND")
    return Slot.of(("layernorm_active", "LayerNormV3", x, affine, affine, x))


def transpose_batchmatmul_contract(op: StructureOperator) -> Slot[Contract]:
    """Compare batch matrix geometry separately from its physical permutation."""
    view = op.native.native_tensor_view
    if view.kind != "transpose_batchmatmul":
        return EMPTY_SLOT
    batch, rows, n, k = (wire_int(value) for value in (view.batch, view.rows, view.n, view.k))
    if (op.local_shape != (batch * rows, n, k)
            or op.matrix.matrix_groups.value_or(NULL) != batch
            or op.precision.bias or wire_truth(op.precision.activation_scale_shape)):
        return EMPTY_SLOT
    activation = wire_text(op.precision.activation_format)
    weight = wire_text(op.precision.weight_format)
    output = wire_text(op.precision.output_format)
    dtypes = (activation, weight, output)
    if any(dtype not in {"bf16", "fp16", "fp32"} for dtype in dtypes):
        return EMPTY_SLOT
    return Slot.of(("transpose_batchmatmul_active", "TransposeBatchMatMul",
            (batch, rows, n, k), activation, weight, output))


def gated_norm_contract(op: StructureOperator) -> Slot[Contract]:
    """RMS gated output with weight, no bias and one group per declared row."""
    shape = op.local_shape
    if (len(shape) != 2
            or op.norm.norm_kind != "rmsnorm"
            or op.norm.norm_has_weight is not True
            or op.norm.norm_has_bias is not False
            or op.norm.gate_present is not True
            or op.norm.norm_group_width != shape[-1]):
        return EMPTY_SLOT
    rows, width = shape
    dtype = op.dtype
    tensor = (shape, dtype, "ND")
    if op.recurrent.recurrent_attention_kind == "kda":
        return Slot.of(("gated_norm_active_rows", "layer_norm_gated_fwd_kernel",
                tensor, ((width,), dtype, "ND")))
    return Slot.of((
        "native_tensor_abi", "_layer_norm_fwd_1pass_kernel_npu",
        (tensor, ((width,), dtype, "ND"), tensor),
        (tensor, ((rows,), "fp32", "ND")),
    ))


def gemma_norm_contract(op: StructureOperator) -> Slot[Contract]:
    """The declared weight offset distinguishes Gemma RMS from ordinary RMS."""
    shape = op.local_shape
    if (op.family != "rmsnorm" or len(shape) != 2
            or op.norm.norm_weight_offset != 1.0
            or op.norm.norm_multiply_before_output_cast is not True
            or op.norm.norm_has_weight is not True):
        return EMPTY_SLOT
    tensor = (shape, op.dtype, "ND")
    return Slot.of(("native_tensor_abi", "GemmaRmsNorm",
            (tensor, ((shape[-1],), op.dtype, "ND")),
            (tensor, ((shape[0], 1), "fp32", "ND"))))


def _mqsmla_attention_contract(op: StructureOperator, view: AttentionTensorView) -> Slot[Contract]:
    """One packed-cache batch kernel per layer, not a captured binary ABI."""
    binding = op.native.implementation_binding
    native_kind = wire_text(op.native.native_kind)
    if (native_kind not in MQSMLA_NATIVE_KINDS
            or wire_field(binding, "implementation") not in MQSMLA_RECIPES
            or wire_field(binding, "capture_binary_identity") != "not_established"
            or op.source_boundary != "kernel"):
        return EMPTY_SLOT
    shape = view.query_shape.value_or(())
    orig_bytes = view.original_cache_row_bytes
    compressed_cache = view.compressed_cache
    if (len(shape) != MQSMLA_QUERY_RANK
            or any(dim <= 0 for dim in shape)
            or shape[-1] != MQSMLA_HEAD_WIDTH
            or view.output_shape.value_or(()) != shape
            or view.query_dtype != "bf16"
            or view.output_dtype != "bf16"
            or not isinstance(orig_bytes, int) or isinstance(orig_bytes, bool)
            or orig_bytes not in MQSMLA_ORIGINAL_ROW_WIDTHS
            or not isinstance(compressed_cache, bool)):
        return EMPTY_SLOT
    kv_quant_mode = view.kv_quant_mode
    if orig_bytes in MQSMLA_CANN_PACKED_WIDTHS:
        if native_kind != MQSMLA_NATIVE_KIND:
            return EMPTY_SLOT
        if (kv_quant_mode is not NULL
                and (not isinstance(kv_quant_mode, int)
                     or MQSMLA_KV_QUANT_MODE_WIDTHS.get(kv_quant_mode) != orig_bytes)):
            return EMPTY_SLOT
        contract_kind = MQSMLA_NATIVE_KIND
        cache_dtype = MQSMLA_CANN_CACHE_DTYPE
        allowed_pairs = MQSMLA_CANN_ROW_WIDTH_PAIRS
    else:
        if kv_quant_mode is not NULL:
            return EMPTY_SLOT
        contract_kind = DSL_MQSMLA_NATIVE_KIND
        cache_dtype = MQSMLA_DSL_CACHE_DTYPE
        allowed_pairs = frozenset({MQSMLA_DSL_ROW_WIDTH_PAIR})
    compressed: tuple[Shape, str | JsonNull, str | JsonNull] = ABSENT_TENSOR
    if compressed_cache:
        comp_bytes = view.compressed_cache_row_bytes
        if (not isinstance(comp_bytes, int) or isinstance(comp_bytes, bool)
                or (orig_bytes, comp_bytes) not in allowed_pairs):
            return EMPTY_SLOT
        compressed = ((1, comp_bytes), cache_dtype, "ND")
    query = (shape, "bf16", "ND")
    return Slot.of((
        "sparse_attention_active", contract_kind, (query,),
        (((1, orig_bytes), cache_dtype, "ND"), compressed),
        query,
    ))


def attention_contract(op: StructureOperator) -> Slot[Contract]:
    """Source-declared dense or paged tensors, not the entire native ABI."""
    view = op.native.attention_tensor_view
    impl = wire_text(wire_field(op.native.implementation_binding, "implementation"))
    native_kind = wire_text(op.native.native_kind)
    if op.source_boundary == "kernel" and (impl in MQSMLA_RECIPES or native_kind in MQSMLA_NATIVE_KINDS):
        return _mqsmla_attention_contract(op, view)
    if impl == "sharedkv_scfa" or wire_field(op.native.sharedkv_attention_geometry, "branch") == "SCFA":
        return _scfa_attention_contract(op, view)
    if impl == "ascend_sparse_flash_attention_arch22":
        return _indexed_attention_contract(op, view)
    if impl in {"ascend_paged_mla_decode_arch35", "ascend_paged_mla_decode_arch22"}:
        return _paged_mla_attention_contract(op, view)
    if op.source_boundary:
        return EMPTY_SLOT
    if view.kind in {"indexed_latent", "shared_kv"}:
        return _sparse_attention_contract(view)
    if view.kind == "mixed_quant_shared_kv":
        # A packed ABI selects the mixed-quant producer; a plain floating
        # override keeps the generation's own sparse-MLA family.
        floating = view.cache_dtype in FLOATING_CACHE_DTYPES
        return _sparse_attention_contract(
            view, native_name="" if floating else MIXED_QUANT_NATIVE_KIND)
    if view.kind == "paged_gqa":
        return _paged_attention_contract(view)
    if (view.logical_layout != "TND"
            or view.kv_storage != "contiguous"):
        return EMPTY_SLOT
    query, key, value, output = (
        _attention_tensor(shape, dtype)
        for shape, dtype in (
            (view.query_shape, view.query_dtype), (view.key_shape, view.key_dtype),
            (view.value_shape, view.value_dtype), (view.output_shape, view.output_dtype),
        )
    )
    if not all(tensor.present for tensor in (query, key, value, output)):
        return EMPTY_SLOT
    return Slot.of(("attention_active_qkv", "FusedInferAttentionScore",
                    (query.value, key.value, value.value), (output.value,)))



def _paged_mla_attention_contract(op: StructureOperator, view: AttentionTensorView) -> Slot[Contract]:
    """Native BNSD query/NBSD output; cache capacity and index values excluded."""
    geometry = op.native.paged_mla_geometry
    active = len(wire_array(wire_field(geometry, "contexts")))
    batch = wire_field(geometry, "native_query_capacity", active)
    heads, page = wire_field(geometry, "heads"), wire_field(geometry, "page_size")
    impl = wire_text(wire_field(op.native.implementation_binding, "implementation"))
    key_tile = 512 if impl == "ascend_paged_mla_decode_arch22" else 128
    if (view.kind != "paged_latent"
            or op.source_boundary != "kernel"
            or impl not in {"ascend_paged_mla_decode_arch35", "ascend_paged_mla_decode_arch22"}
            or active < 1 or not isinstance(batch, int) or batch < active
            or not isinstance(heads, int) or not 1 <= heads <= 64
            or not isinstance(page, int) or page < 1 or key_tile % page
            or op.local_shape != (active, heads, 1, 512)
            or op.padded_shape != (batch, heads, 1, 512)
            or view.query_shape.value_or(()) != (batch, heads, 1, 512)
            or view.query_rope_shape.value_or(()) != (batch, heads, 1, 64)
            or view.output_shape.value_or(()) != (heads, batch, 1, 512)
            or view.cache_head_shape.value_or(()) != (1, 512)
            or view.rope_cache_head_shape.value_or(()) != (1, 64)
            or (view.query_dtype, view.cache_dtype, view.output_dtype) != ("bf16", "bf16", "bf16")):
        return EMPTY_SLOT
    query = ((batch, heads, 1, 512), "bf16", "ND")
    rope = ((batch, heads, 1, 64), "bf16", "ND")
    cache = ((1, page, 512), "bf16", "ND")
    rope_cache = ((1, page, 64), "bf16", "ND")
    output = ((heads, batch, 1, 512), "bf16", "ND")
    return Slot.of(("attention_paged_mla_qk_rope", "FusedInferAttentionScore",
            (query, rope), (cache, cache, rope_cache), output, batch))


def _indexed_attention_contract(op: StructureOperator, view: AttentionTensorView) -> Slot[Contract]:
    """A source binding retains the same active tensors, not binary identity."""
    shape = op.native.indexed_attention_geometry
    heads = wire_field(shape, "heads")
    if (op.source_boundary != "kernel"
            or view.kind != "indexed_latent"
            or wire_field(op.native.implementation_binding, "implementation")
            != "ascend_sparse_flash_attention_arch22"
            or wire_field(shape, "window") != 0 or wire_field(shape, "compression_ratio") != 1
            or wire_field(shape, "cp") != 1 or wire_field(shape, "sparse_block_size", 1) != 1
            or (wire_field(shape, "latent"), wire_field(shape, "rope")) != (512, 64)
            or not isinstance(heads, int) or not 1 <= heads <= 16):
        return EMPTY_SLOT
    query = (wire_field(shape, "query"), heads, 512)
    if (view.query_shape.value_or(()) != query
            or view.output_shape.value_or(()) != query
            or view.query_rope_shape.value_or(()) != (query[0], heads, 64)
            or view.cache_head_shape.value_or(()) != (1, 512)
            or view.rope_cache_head_shape.value_or(()) != (1, 64)
            or (view.query_dtype, view.cache_dtype, view.output_dtype) != ("bf16", "bf16", "bf16")
            or any(wire_field(shape, key + "_dtype") != "bf16" for key in ("query", "cache"))):
        return EMPTY_SLOT
    return _sparse_attention_contract(view)


def _scfa_attention_contract(op: StructureOperator, view: AttentionTensorView) -> Slot[Contract]:
    """Keep the kernel boundary while exposing only its active tensor contract."""
    source = op.native.sharedkv_attention_geometry
    if (op.source_boundary != "kernel"
            or view.kind != "shared_kv" or not wire_truth(view.compressed_cache)
            or wire_field(source, "branch") != "SCFA"
            or wire_field(op.native.implementation_binding, "implementation")
            != "sharedkv_scfa"):
        return EMPTY_SLOT
    shape = (wire_field(source, "query"), wire_field(source, "heads"), wire_field(source, "width"))
    if (view.query_shape.value_or(()) != shape
            or view.output_shape.value_or(()) != shape
            or view.cache_head_shape.value_or(()) != (1, wire_field(source, "width"))
            or (view.query_dtype, view.cache_dtype, view.output_dtype)
            != tuple(wire_field(source, name + "_dtype") for name in ("query", "cache", "output"))):
        return EMPTY_SLOT
    return _sparse_attention_contract(view)


def _attention_tensor(shape: Slot[Shape], dtype: str) -> Slot[tuple[Shape, str, str]]:
    return Slot.of((shape.value, dtype, "ND")) if shape.present and dtype else EMPTY_SLOT


def _paged_attention_contract(view: AttentionTensorView) -> Slot[Contract]:
    if view.logical_layout != "TND" or view.kv_storage != "paged":
        return EMPTY_SLOT
    query = view.query_shape.value_or(())
    output = view.output_shape.value_or(())
    key = view.key_tail_shape.value_or(())
    value = view.value_tail_shape.value_or(())
    dtypes = (view.query_dtype, view.key_dtype, view.value_dtype, view.output_dtype)
    batch = view.batch_count
    if (len(query) != 3 or output != query or len(key) != 2 or len(value) != 2
            or key[0] != value[0] or any(dim <= 0 for dim in (*query, *key, *value))
            or not isinstance(batch, int) or batch < 1 or len(set(dtypes)) != 1
            or dtypes[0] not in {"bf16", "fp16"}):
        return EMPTY_SLOT
    # The frontend supplies block size and packed KV row width independently.
    # No observed cache capacity or factorization of the packed width is used.
    return Slot.of((
        "attention_paged_active_qkv", "FusedInferAttentionScore",
        (query, dtypes[0], "ND"),
        ((key, dtypes[1], "ND"), (value, dtypes[2], "ND")),
        (output, dtypes[3], "ND"), batch,
    ))


def _sparse_attention_contract(
    view: AttentionTensorView, native_name: str = "",
) -> Slot[Contract]:
    query = _attention_tensor(view.query_shape, view.query_dtype)
    output = _attention_tensor(view.output_shape, view.output_dtype)
    cache = _attention_tensor(view.cache_head_shape, view.cache_dtype)
    if not (query.present and output.present and cache.present):
        return EMPTY_SLOT
    if view.kind == "indexed_latent":
        rope = _attention_tensor(view.query_rope_shape, view.query_dtype)
        rope_cache = _attention_tensor(view.rope_cache_head_shape, view.cache_dtype)
        if not (rope.present and rope_cache.present):
            return EMPTY_SLOT
        return Slot.of(("sparse_attention_active", native_name or SPARSE_FLASH_ATTENTION_NATIVE,
                        (query.value, rope.value), (cache.value, cache.value, rope_cache.value),
                        output.value))
    if view.compressed_cache is NULL:
        return EMPTY_SLOT
    compressed = cache.value if view.compressed_cache else ABSENT_TENSOR
    selected = native_name or shared_kv_native_name(
        compressor_kind=view.compressor_kind, arch_family=view.arch_family, cache_dtype=view.cache_dtype,
    )
    return Slot.of(("sparse_attention_active", selected, (query.value,),
                    (cache.value, compressed), output.value))


def cache_contract(op: StructureOperator) -> Slot[Contract]:
    """Active input element counts and slot count, without native storage claims."""
    view = op.native.cache_tensor_view
    if (op.source_boundary or op.native.cache_kind != "gqa"
            or not (view.key_shape.present and view.value_shape.present and view.slot_shape.present)
            or not (view.key_dtype and view.value_dtype)):
        return EMPTY_SLOT
    return Slot.of((
        "kv_cache_store_active_elements", "ScatterPaKvCache",
        ((math.prod(view.key_shape.value), view.key_dtype),
         (math.prod(view.value_shape.value), view.value_dtype)),
        view.slot_shape.value,
    ))
