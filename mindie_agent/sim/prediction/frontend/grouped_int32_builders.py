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
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.domain_types import NodeId, OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_specs import GroupedMatrixParams
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import PortBindingRecord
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
from mindie_agent.sim.prediction.fusion_regions import (
    node_matrix_shape,
    node_output_spec,
    node_primary_shape,
)
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef

TARGET_BACKEND: Literal["ascend"] = "ascend"
SELECTOR = "grouped_int8_caller"
IMPLEMENTATION = "ascend_grouped_int32_dequant_swiglu"
RECIPE = "grouped_int32_dequant_swiglu"
_INT32_BYTES = int(dtype_bytes("int32"))
_FP32_BYTES = int(dtype_bytes("fp32"))
_MATRIX_RANK = 3
_SCALE_DISPATCH_KINDS = frozenset({"alltoall", "alltoallv", "moe_transport"})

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


def _one_node(items: Sequence[LogicalOpNode], reason: str) -> LogicalOpNode:
    if len(items) != 1:
        raise ModelingError("grouped_int32_" + reason)
    return items[0]


def _local_row_scale_logical(node: LogicalOpNode, rows: int) -> bool:
    return (
        node_output_spec(node, "activation_scales") is not None
        and node.quant.activation_scale_format.text_or("") == "fp32"
        and node.quant.activation_scale_shape.value_or(()) == (rows,)
    )


def _row_scale_logical(
    gate: LogicalOpNode, by_id: Mapping[str, LogicalOpNode], rows: int,
) -> LogicalOpNode:
    operands = gate.execution.operands.value_or(OperandExecutionDeclaration())
    explicit = operands.activation_scale_producer.value.value if operands.activation_scale_producer.present else ""
    if not explicit:
        return _one_node(
            [by_id[dep] for dep in gate.data_deps if dep in by_id and _local_row_scale_logical(by_id[dep], rows)],
            "requires_one_input_row_scale_producer",
        )
    if explicit not in gate.data_deps or explicit not in by_id:
        raise ModelingError("grouped_int32_input_row_scale_producer_not_ready")
    scale = by_id[explicit]
    # A collective supplies the gate's received rows, even on an idle sender.
    received = (
        (scale.execution.moe.ffn_role == Slot.of("expert_scale_dispatch")
         or scale.semantic_kind in _SCALE_DISPATCH_KINDS)
        and scale.execution.memory.payload_kind.text_or("") == "row_scale"
        and scale.quant.payload_dtype == Slot.of(DTypeCode.FP32)
        and scale.execution.memory.row_bytes.value_or(0.0) == _FP32_BYTES
    )
    if not (received or _local_row_scale_logical(scale, rows)):
        raise ModelingError("grouped_int32_input_row_scale_contract_mismatch")
    return scale


def _group_rows_logical(node: LogicalOpNode, rows: int) -> tuple[int, ...]:
    explicit = (
        node.execution.lowering.matrix_group_rows or node.sharding.group_rows
        or (node.execution.matrix.value.expert_rows.value_or(()) if node.execution.matrix.present else ())
    )
    if explicit:
        return explicit
    banks = node.execution.lowering.matrix_weight_bank_groups.value_or(0)
    if banks <= 0 or rows < 0:
        return ()
    base, rem = divmod(rows, banks)
    return tuple(base + (1 if idx < rem else 0) for idx in range(banks))


def _data_users_logical(nodes: Sequence[LogicalOpNode]) -> dict[str, set[str]]:
    users: dict[str, set[str]] = {node.op_id: set() for node in nodes}
    for node in nodes:
        controls = frozenset(node.control_deps) | {edge.predecessor.value for edge in node.ports.control_edges.value_or(())}
        for dep in node.data_deps:
            if dep in users and dep not in controls:
                users[dep].add(node.op_id)
    return users


def _is_grouped_gate_up_logical(
    node: LogicalOpNode, by_id: Mapping[str, LogicalOpNode], users: Mapping[str, set[str]],
) -> bool:
    if node.semantic_kind != "grouped_gemm":
        return False
    selection = node.execution.lowering.selection
    if selection.present and selection.value.selector_label == SELECTOR:
        return False
    weight_kind = node.execution.moe.expert_slot_weight_kind
    if weight_kind == Slot.of("gate_up"):
        return True
    if any(g.role.text_or("").startswith("grouped_gate_up") for g in node.execution.lowering.structure_subgraph_memberships):
        return True
    if weight_kind == Slot.of("down"):
        return False
    node_users = users.get(node.op_id) or ()
    return any(by_id[user].semantic_kind == "swiglu" for user in node_users)


def _rewrite_logical(
    nodes: Sequence[LogicalOpNode], gate: LogicalOpNode, capacity: int | Literal["valid_rows"] | None,
) -> tuple[LogicalOpNode, ...]:
    """Pure SSA rewrite contracting INT8 grouped gate_up + SwiGlu + quantize into INT32 + DequantSwigluQuant."""
    by_id = {node.op_id: node for node in nodes}
    users = _data_users_logical(nodes)
    gate_quant = gate.quant
    mat_shape = node_matrix_shape(gate)
    if len(mat_shape) != _MATRIX_RANK:
        raise ModelingError("grouped_int32_requires_integral_expert_rows_and_even_columns")
    rows, columns, hidden = mat_shape
    groups = _group_rows_logical(gate, rows)
    if (not groups or any(type(n) is not int or n < 0 for n in groups)
            or sum(groups) != rows or columns % 2):
        raise ModelingError("grouped_int32_requires_integral_expert_rows_and_even_columns")
    alloc_rows = max(1, rows) if capacity == "valid_rows" else capacity
    if (gate_quant.activation_format != Slot.of(DTypeCode.INT8) or gate_quant.weight_format.text_or("") != "int8"
            or gate_quant.activation_scale_format.text_or("") != "fp32"
            or gate_quant.activation_scale_shape.value_or(()) != (rows,)):
        raise ModelingError("grouped_int32_requires_int8_and_fp32_row_scales")
    if gate.source_boundary:
        raise ModelingError("grouped_int32_cannot_rewrite_selected_source_matrix")
    width = columns // 2
    scale = _row_scale_logical(gate, by_id, rows)
    activation = _one_node(
        [by_id[key] for key in users[gate.op_id] if by_id[key].semantic_kind == "swiglu"],
        "requires_one_swiglu_consumer",
    )
    quant = _one_node(
        [by_id[key] for key in users[activation.op_id] if by_id[key].semantic_kind == "quantize"],
        "requires_one_output_quantizer",
    )
    down = _one_node(
        [by_id[key] for key in users[quant.op_id] if by_id[key].semantic_kind == "grouped_gemm"],
        "requires_one_down_matrix",
    )
    if (users[gate.op_id] != {activation.op_id} or users[activation.op_id] != {quant.op_id}
            or users[quant.op_id] != {down.op_id} or activation.data_deps != (gate.op_id,)
            or quant.data_deps != (activation.op_id,) or down.data_deps != (quant.op_id,)):
        raise ModelingError("grouped_int32_requires_exclusive_activation_chain")
    if (node_primary_shape(activation) != (rows, width)
            or quant.quant.output_format.text_or("") != "int8" or quant.quant.activation_scale_format.text_or("") != "fp32"
            or down.quant.activation_format != Slot.of(DTypeCode.INT8)
            or _group_rows_logical(down, rows) != groups
            or down.quant.activation_scale_shape.value_or(()) != (rows,)):
        raise ModelingError("grouped_int32_activation_and_down_contract_mismatch")
    active = sum(n > 0 for n in groups)
    weight = active * columns * hidden
    gate_matrix = gate.execution.matrix.value_or(MatrixExecutionDeclaration())
    backing = replace(
        gate_matrix.backing.value_or(MatrixBackingDeclaration()),
        weight_representation=Slot.of("int8_payload_without_matrix_scales"),
    )
    gate_matrix = replace(
        gate_matrix, backing=Slot.of(backing), dtype_c=Slot.of(DTypeCode.INT32), dtype_acc=Slot.of(DTypeCode.INT32),
        matrix_output_contract=Slot.of("int32_quant_matmul_without_epilogue"), mx_quant=EMPTY_SLOT,
    )
    gate_operands = replace(
        gate.execution.operands.value_or(OperandExecutionDeclaration()),
        activation_scale_in_mte2=Slot.of(False), weight_bytes=Slot.of(float(weight)),
    )
    gate_quant = replace(
        gate_quant, output_format=Slot.of(DTypeCode.INT32), packed_weight_bytes=Slot.of(weight),
        matrix_epilogue=EMPTY_SLOT, activation_scale_bytes=EMPTY_SLOT, activation_scale_shape=EMPTY_SLOT,
        activation_scale_format=EMPTY_SLOT, weight_scale_bytes=EMPTY_SLOT, weight_scale_shape=EMPTY_SLOT,
        weight_scale_format=EMPTY_SLOT,
    )
    gate_semantics = next(iter(gate.semantics.entries), None)
    gate_lowering = replace(
        gate.execution.lowering, selection=Slot.of(NativeSelection(implementation=IMPLEMENTATION, selector_label=SELECTOR)),
    )
    gate_out_name = gate.logical_outputs[0].name if gate.logical_outputs else "output"
    gate_outputs = (
        TensorSpec(gate_out_name, (rows, columns), DTypeCode.INT32, rows * columns * _INT32_BYTES),
        *gate.logical_outputs[1:],
    )
    new_gate = replace(
        gate, logical_outputs=gate_outputs, quant=gate_quant,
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
        kernel=Slot.of(SymbolName("npu_dequant_swiglu_quant")),
        aclnn_symbol=EMPTY_SLOT, native_kinds=(), native_implementation=EMPTY_SLOT,
        native_kind=Slot.of(SymbolName("DequantSwigluQuant")), source=Slot.of(_SOURCE),
        invocation_class=Slot.of("vector"), matrix_group_rows=groups,
    )
    fusion = replace(activation.execution.fusion, fused_origin_scopes=tuple(
        FusionOriginScope(
            node.op_id, scope=Slot.of(op_enums.parse_fusion_scope(node.role)),
            family=Slot.of(OpFamilyId(node.semantic_kind)), recipe=Slot.of(node.semantic_kind),
        ) for node in (activation, quant)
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
        activation_scale_producer=Slot.of(NodeId(scale.op_id)), group_list_dtype=Slot.of(DTypeCode.INT64),
    )
    act_quant = replace(
        activation.quant, input_format=Slot.of(DTypeCode.INT32), output_format=Slot.of(DTypeCode.INT8),
        activation_scale_format=Slot.of(DTypeCode.FP32), activation_scale_shape=Slot.of((rows,)),
        activation_scale_bytes=Slot.of(float(rows * _FP32_BYTES)),
    )
    scale_port = PortName("activation_scales" if node_output_spec(scale, "activation_scales") is not None else "output")
    consumer_ports = replace(
        activation.ports,
        input_bindings=Slot.of((
            PortBindingRecord(producer=NodeId(gate.op_id), port=PortName("output")),
            PortBindingRecord(producer=NodeId(scale.op_id), port=scale_port),
        )),
    )
    act_out_name = activation.logical_outputs[0].name if activation.logical_outputs else "output"
    scale_spec = node_output_spec(scale, scale_port.value) or TensorSpec(scale_port.value, (rows,), DTypeCode.FP32, rows * _FP32_BYTES)
    consumer = replace(
        activation, semantic_kind="dequant_swiglu_quant", data_deps=(gate.op_id, scale.op_id),
        source_boundary="kernel",
        logical_inputs=(gate_outputs[0], scale_spec),
        logical_outputs=(
            TensorSpec(act_out_name, (rows, width), DTypeCode.INT8, rows * width),
            TensorSpec("activation_scales", (rows,), DTypeCode.FP32, rows * _FP32_BYTES),
        ),
        input_producers=((0, gate.op_id, gate_out_name), (1, scale.op_id, scale_port.value)),
        ports=consumer_ports, quant=act_quant,
        execution=replace(
            activation.execution, lowering=lowering, fusion=fusion, matrix=Slot.of(act_matrix),
            operands=Slot.of(act_operands),
            pointwise=replace(
                activation.execution.pointwise,
                activation=Slot.of(activation.execution.pointwise.activation.value_or("swiglu")),
            ),
        ),
        provenance=activation.provenance.merged(_EVIDENCE),
    )
    producer = Slot.of(NodeId(consumer.op_id))
    down_operands = replace(
        down.execution.operands.value_or(OperandExecutionDeclaration()), activation_scale_producer=producer,
    )
    new_down = replace(
        down, data_deps=(consumer.op_id,),
        input_producers=((0, consumer.op_id, act_out_name),),
        ports=replace(down.ports, activation_producer=producer),
        execution=replace(down.execution, operands=Slot.of(down_operands)),
    )
    replacements = {gate.op_id: new_gate, activation.op_id: consumer, down.op_id: new_down}
    return tuple(replacements.get(node.op_id) or node for node in nodes if node.op_id != quant.op_id)


def _lower_logical(
    nodes: Sequence[LogicalOpNode], options: _DequantOptions, _native_roles: set[str],
) -> tuple[LogicalOpNode, ...]:
    """Pure SSA entrypoint lowering eligible grouped INT8 gate_up chains."""
    capacity = options.get("input_capacity_rows")
    if options and (options.get("dequant_program") != "arch35_full_load"
                    or not (type(capacity) is int or capacity == "valid_rows")):
        raise ModelingError("grouped_int32_source_dequant_requires_arch35_full_load_and_capacity")
    selected_capacity: int | Literal["valid_rows"] | None = (
        capacity if type(capacity) is int else "valid_rows" if capacity == "valid_rows" else None
    )
    current = tuple(nodes)
    initial_by_id = {node.op_id: node for node in current}
    initial_users = _data_users_logical(current)
    for gate in nodes:
        if _is_grouped_gate_up_logical(gate, initial_by_id, initial_users):
            current = _rewrite_logical(current, gate, selected_capacity)
    return current


rewrite_logical = _rewrite_logical
lower_logical = _lower_logical
