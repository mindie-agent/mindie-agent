# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Build logical grouped int32 operators."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Literal, Protocol

from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.domain_types import NodeId, OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_specs import GroupedMatrixParams
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    FusionOriginScope,
    NativeSelection,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    MatrixBackingDeclaration,
    MatrixExecutionDeclaration,
    OperandExecutionDeclaration,
)
from mindie_agent.sim.ir.op_semantics import LinearSemantics
from mindie_agent.sim.ir.provenance import OpaqueProvenance
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.operators import OpSpec, TensorPrecisionABI

TARGET_BACKEND: Literal["ascend"] = "ascend"


SELECTOR = "grouped_int8_caller"


IMPLEMENTATION = "ascend_grouped_int32_dequant_swiglu"


RECIPE = "grouped_int32_dequant_swiglu"


_INT32_BYTES = int(dtype_bytes("int32"))


_FP32_BYTES = int(dtype_bytes("fp32"))


SOURCES: tuple[SourceRef, ...] = (
    SourceRef(
        repository="vllm-ascend",
        revision="175ef4d49c2072f9233619636f0309f4f88b4e2c",
        relative_path="vllm_ascend/ops/fused_moe/moe_mlp.py",
        source_sha256="6b5f4f6d3259cb14e0613a6f7b1c2592331f143a14cf7240dd9d49a0a57dd53b",
    ),
    SourceRef(
        repository="vllm-ascend",
        revision="175ef4d49c2072f9233619636f0309f4f88b4e2c",
        relative_path="csrc/moe/dequant_swiglu_quant/op_kernel/dequant_swiglu_quant.h",
        source_sha256="2e516dc7332449057ea8379eebd61a0b6f2a2917907b7f88d07b6025d3cf72b2",
    ),
)


_SOURCE = DeclarationSource(
    name="DequantSwigluQuant", repository=SOURCES[1].repository,
    revision=SOURCES[1].revision, path=SOURCES[1].relative_path, sha256=SOURCES[1].source_sha256,
)
_EVIDENCE = OpaqueProvenance.from_pairs((
    ("caller_path", SOURCES[0].relative_path),
    ("caller_sha256", SOURCES[0].source_sha256),
    ("caller_lines", "326-361"),
    ("kernel_lines", "210-277,374-495,555-589"),
))


class _DequantOptions(Protocol):
    def get(self, key: Literal["dequant_program", "input_capacity_rows"], /) -> JsonValue | tuple[JsonValue, ...] | None: ...


def _one(items: Sequence[OpSpec], reason: str) -> OpSpec:
    if len(items) != 1:
        raise ModelingError("grouped_int32_" + reason)
    return items[0]


def _row_scale(gate: OpSpec, by_id: Mapping[str, OpSpec], rows: int) -> OpSpec:
    operands = gate.execution.operands.value_or(OperandExecutionDeclaration())
    explicit = operands.activation_scale_producer.value.value if operands.activation_scale_producer.present else ""
    if not explicit:
        return _one([by_id[dep] for dep in gate.deps if dep in by_id and _local_row_scale(by_id[dep], rows)],
                    "requires_one_input_row_scale_producer")
    if explicit not in gate.deps or explicit not in by_id:
        raise ModelingError("grouped_int32_input_row_scale_producer_not_ready")
    scale = by_id[explicit]
    # A collective supplies the gate's received rows, even on an idle sender.
    received = (scale.recipe == "expert_scale_dispatch" and scale.execution.memory.payload_kind.text_or("") == "row_scale"
                and scale.quant.payload_dtype == Slot.of(DTypeCode.FP32)
                and scale.execution.memory.row_bytes.value_or(0.0) == _FP32_BYTES)
    if not (received or _local_row_scale(scale, rows)):
        raise ModelingError("grouped_int32_input_row_scale_contract_mismatch")
    return scale


def _local_row_scale(op: OpSpec, rows: int) -> bool:
    return ("activation_scales" in op.returns and op.quant.activation_scale_format.text_or("") == "fp32"
            and op.quant.activation_scale_shape.value_or(()) == (rows,))


def _rewrite(ops: Sequence[OpSpec], gate: OpSpec, capacity: int | Literal["valid_rows"] | None) -> tuple[OpSpec, ...]:
    by_id = {op.op_id: op for op in ops}
    users: dict[str, set[str]] = {op.op_id: set() for op in ops}
    for op in ops:
        for dep in op.deps:
            if dep in users:
                users[dep].add(op.op_id)
    gate_quant = gate.quant
    rows, columns, hidden = gate.local_shape
    groups = gate.execution.lowering.matrix_group_rows
    if (not groups or any(type(n) is not int or n < 0 for n in groups)
            or sum(groups) != rows or columns % 2):
        raise ModelingError("grouped_int32_requires_integral_expert_rows_and_even_columns")
    alloc_rows = max(1, rows) if capacity == "valid_rows" else capacity
    if (gate_quant.activation_format != Slot.of(DTypeCode.INT8) or gate_quant.weight_format.text_or("") != "int8"
            or gate_quant.activation_scale_format.text_or("") != "fp32"
            or gate_quant.activation_scale_shape.value_or(()) != (rows,)):
        raise ModelingError("grouped_int32_requires_int8_and_fp32_row_scales")
    if gate.plan_required:
        raise ModelingError("grouped_int32_cannot_rewrite_selected_source_matrix")
    width = columns // 2
    scale = _row_scale(gate, by_id, rows)
    activation = _one([by_id[key] for key in users[gate.op_id]
                       if by_id[key].family == "swiglu"], "requires_one_swiglu_consumer")
    quant = _one([by_id[key] for key in users[activation.op_id]
                  if by_id[key].family == "quantize"], "requires_one_output_quantizer")
    down = _one([by_id[key] for key in users[quant.op_id]
                 if by_id[key].family == "grouped_gemm"], "requires_one_down_matrix")
    if (users[gate.op_id] != {activation.op_id} or users[activation.op_id] != {quant.op_id}
            or users[quant.op_id] != {down.op_id} or activation.deps != (gate.op_id,)
            or quant.deps != (activation.op_id,) or down.deps != (quant.op_id,)):
        raise ModelingError("grouped_int32_requires_exclusive_activation_chain")
    if (tuple(activation.local_shape) != (rows, width)
            or quant.quant.output_format.text_or("") != "int8" or quant.quant.activation_scale_format.text_or("") != "fp32"
            or down.quant.activation_format != Slot.of(DTypeCode.INT8)
            or down.execution.lowering.matrix_group_rows != groups
            or down.quant.activation_scale_shape.value_or(()) != (rows,)):
        raise ModelingError("grouped_int32_activation_and_down_contract_mismatch")
    # The selected GMM call supplies no scale argument and writes INT32.
    # Scales remain external weight storage and move to the activation consumer.
    active = sum(n > 0 for n in groups)
    weight = active * columns * hidden
    read, write = rows * hidden + weight, rows * columns * _INT32_BYTES
    gate_matrix = gate.execution.matrix.value_or(MatrixExecutionDeclaration())
    backing = replace(
        gate_matrix.backing.value_or(MatrixBackingDeclaration()),
        weight_representation=Slot.of("int8_payload_without_matrix_scales"),
    )
    gate_matrix = replace(
        gate_matrix, backing=Slot.of(backing), dtype_c=Slot.of("int32"), dtype_acc=Slot.of("int32"),
        matrix_output_contract=Slot.of("int32_quant_matmul_without_epilogue"), mx_quant=EMPTY_SLOT,
    )
    gate_operands = replace(
        gate.execution.operands.value_or(OperandExecutionDeclaration()),
        activation_scale_in_mte2=Slot.of(False), weight_bytes=Slot.of(float(weight)),
    )
    gate_quant = replace(
        gate_quant, output_format=Slot.of("int32"), packed_weight_bytes=Slot.of(weight),
        matrix_epilogue=EMPTY_SLOT, activation_scale_bytes=EMPTY_SLOT, activation_scale_shape=EMPTY_SLOT,
        activation_scale_format=EMPTY_SLOT,
    )
    gate_semantics = next(iter(gate.semantics.entries), None)
    gate_lowering = replace(
        gate.execution.lowering, selection=Slot.of(NativeSelection(implementation=IMPLEMENTATION, selector_label=SELECTOR)),
    )
    new_gate_abi: Slot[TensorPrecisionABI] = EMPTY_SLOT
    if gate.precision_abi.present:
        precision = replace(
            gate.precision_abi.value,
            output_dtype="int32",
            accum_dtype="int32",
            weight_scale_dtype="",
            weight_scale_bytes=0,
            act_scale_dtype="",
            act_scale_pack="",
            act_group_size=0,
        )
        new_gate_abi = Slot.of(precision)
    new_gate = replace(
        gate, hbm_bytes=read + write, mte2_bytes=read, mte3_bytes=write, vector_ops=0,
        precision_abi=new_gate_abi, quant=gate_quant,
        semantics=Slot.of(replace(gate_semantics, accum_dtype=DTypeCode.INT32))
        if isinstance(gate_semantics, LinearSemantics) else gate.semantics,
        execution=replace(
            gate.execution, lowering=gate_lowering, matrix=Slot.of(gate_matrix), operands=Slot.of(gate_operands),
        ),
        provenance=gate.provenance.merged(_EVIDENCE),
    )
    lowering = activation.execution.lowering
    quant_lowering = quant.execution.lowering
    lowering = replace(
        lowering,
        structure_subgraph_memberships=tuple({
            entry: None for entry in (*lowering.structure_subgraph_memberships, *quant_lowering.structure_subgraph_memberships)
        }),
        structure_subgraph_entries=tuple({
            entry: None for entry in (*lowering.structure_subgraph_entries, *quant_lowering.structure_subgraph_entries)
        }),
        native_kind=Slot.of(SymbolName("DequantSwigluQuant")), source=Slot.of(_SOURCE),
        invocation_class=Slot.of("vector"), matrix_group_rows=groups,
    )
    fusion = replace(activation.execution.fusion, fused_origin_scopes=tuple(
        FusionOriginScope(
            op.op_id, scope=Slot.of(op_enums.parse_fusion_scope(op.phase)), family=Slot.of(OpFamilyId(op.family)), recipe=Slot.of(op.recipe),
        ) for op in (activation, quant)
    ))
    act_matrix = replace(
        activation.execution.matrix.value_or(MatrixExecutionDeclaration()), variant=Slot.of("dequant_swiglu_quant"),
        expert_rows=Slot.of(groups), matrix_capacity_rows=Slot.of(alloc_rows) if alloc_rows is not None else EMPTY_SLOT,
        matrix_shape=Slot.of((rows, width, columns)),
        grouped=Slot.of(GroupedMatrixParams(group_rows=groups, allocated_rows=alloc_rows or rows, group_list_type="count")),
        group_list_values=Slot.of(groups),
    )
    act_operands = replace(
        activation.execution.operands.value_or(OperandExecutionDeclaration()),
        activation_scale_producer=Slot.of(NodeId(scale.op_id)), group_list_dtype=Slot.of("int64"),
    )
    new_act_abi: Slot[TensorPrecisionABI] = EMPTY_SLOT
    if activation.precision_abi.present:
        precision = replace(
            activation.precision_abi.value,
            input_dtype="int32",
            output_dtype="int8",
            act_scale_dtype="fp32",
            activation_quant_mode="dynamic_per_token",
        )
        new_act_abi = Slot.of(precision)
    consumer = replace(
        activation, deps=(gate.op_id, scale.op_id), recipe=RECIPE, family="dequant_swiglu_quant",
        dtype="int8", source_boundary="kernel", precision_abi=new_act_abi, returns=("activation_scales",),
        flops=0.0, matrix_flops_typed=(), hbm_bytes=0.0, mte2_bytes=0.0,
        mte3_bytes=0.0, vector_ops=0.0, link_bytes=0.0,
        quant=replace(
            activation.quant, input_format=Slot.of("int32"), output_format=Slot.of("int8"),
            activation_scale_format=Slot.of("fp32"), activation_scale_shape=Slot.of((rows,)),
            activation_scale_bytes=Slot.of(float(rows * _FP32_BYTES)),
        ),
        execution=replace(
            activation.execution, lowering=lowering, fusion=fusion, matrix=Slot.of(act_matrix),
            operands=Slot.of(act_operands),
        ),
        provenance=activation.provenance.merged(_EVIDENCE),
    )
    producer = Slot.of(NodeId(consumer.op_id))
    down_operands = replace(
        down.execution.operands.value_or(OperandExecutionDeclaration()), activation_scale_producer=producer,
    )
    new_down = replace(
        down, deps=(consumer.op_id,), ports=replace(down.ports, activation_producer=producer),
        execution=replace(down.execution, operands=Slot.of(down_operands)),
    )
    replacements = {gate.op_id: new_gate, activation.op_id: consumer, down.op_id: new_down}
    return tuple(replacements.get(op.op_id, op) for op in ops if op.op_id != quant.op_id)


def lower(ops: Sequence[OpSpec], options: _DequantOptions, _native_roles: set[str]) -> tuple[OpSpec, ...]:
    capacity = options.get("input_capacity_rows")
    if options and (options.get("dequant_program") != "arch35_full_load"
                    or not (type(capacity) is int or capacity == "valid_rows")):
        raise ModelingError("grouped_int32_source_dequant_requires_arch35_full_load_and_capacity")
    selected_capacity: int | Literal["valid_rows"] | None = (
        capacity if type(capacity) is int else "valid_rows" if capacity == "valid_rows" else None
    )
    current = tuple(ops)
    for gate in ops:
        selection = gate.execution.lowering.selection
        if (gate.family == "grouped_gemm" and gate.recipe in {"grouped_gate_up", "balanced_grouped_gate_up"}
                and not (selection.present and selection.value.selector_label == SELECTOR)):
            current = _rewrite(current, gate, selected_capacity)
    return current
