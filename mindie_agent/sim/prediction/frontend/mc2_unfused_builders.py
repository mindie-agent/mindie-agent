# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Build logical mc2 unfused operators."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import EMPTY_OP_PORT_CONTRACT, OpQuantContract
from mindie_agent.sim.ir.op_domain_contracts import DeclarationSource, MatrixEpilogueContract
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
from mindie_agent.sim.ir.op_extended_contracts import (
    MatrixBackingDeclaration,
    MatrixExecutionDeclaration,
    OperandExecutionDeclaration,
    TransportExecutionDeclaration,
)
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.fusion_regions import (
    node_matrix_shape,
    node_output_spec,
    node_primary_dtype,
    node_primary_shape,
)
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.tensors import TensorLayout

if TYPE_CHECKING:
    from collections.abc import Container, Mapping, Sequence

    from mindie_agent.sim.ir.total_values import JsonValue


@dataclass(frozen=True, slots=True)
class _ReceiveGeometry:
    capacity_rows: int
    valid_rows: int
    local_experts: int
    active_experts: int


FP32_SCALE_BYTES = int(dtype_bytes("fp32"))
_BF16_BYTES = 2
_MATRIX_RANK = 3


TARGET_BACKEND: Literal["ascend", "hardware_neutral"] = "ascend"
_UPSTREAM_SOURCE_REV = "0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb"
_OPS_TRANSFORMER_REV = "2d3f4f6db0231ac2e9e487cf62e94f6e173eb946"
SOURCES: tuple[SourceRef, ...] = (
    SourceRef(
        repository="cann/ops-transformer",
        revision=_OPS_TRANSFORMER_REV,
        relative_path="mc2/moe_distribute_dispatch_v3/op_host/moe_distribute_dispatch_v3_infershape.cpp",
        source_sha256="32725689b52ccceab8ecdeb73503fc599185db0ac86db53990b03f42e3c27221",
    ),
    SourceRef(
        repository="vllm-project/vllm-ascend",
        revision=_UPSTREAM_SOURCE_REV,
        relative_path="vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py",
        source_sha256="47444be0a5017d012401685d89134200f39c5e706f7941797fa7ecfccf1bba0d",
    ),
    SourceRef(
        repository="vllm-project/vllm-ascend",
        revision=_UPSTREAM_SOURCE_REV,
        relative_path="vllm_ascend/ops/fused_moe/moe_mlp.py",
        source_sha256="7882f9d0847e0303c78f2b216cfc50da9d3d062d6bd6f0cd22c94d1c7e78af0e",
    ),
)
IMPLEMENTATION = "ascend_mc2_unfused_w8a8"
_FP32_STORAGE_BYTES = 4.0
SOURCE = DeclarationSource(
    name=IMPLEMENTATION, repository=SOURCES[0].repository, revision=SOURCES[0].revision,
    path=SOURCES[0].relative_path, sha256=SOURCES[0].source_sha256,
)


def _one_node(items: Sequence[LogicalOpNode], reason: str) -> LogicalOpNode:
    if len(items) != 1:
        raise ModelingError("mc2_unfused_" + reason)
    return items[0]


def _scale_storage(quant: OpQuantContract) -> tuple[str, float]:
    """Resolve the declared representation of one scale element before conversion."""
    scale_format = quant.weight_scale_format.text_or("")
    scale_bytes = quant.weight_scale_bytes.value_or(0.0)
    if (scale_format, scale_bytes) not in {("fp32", _FP32_STORAGE_BYTES), ("bf16", float(_BF16_BYTES))}:
        raise ModelingError("mc2_unfused_requires_bf16_runtime_scale_from_declared_storage")
    return scale_format, scale_bytes


def _chain_logical(
    gate: LogicalOpNode, by_id: Mapping[str, LogicalOpNode], users: Mapping[str, set[str]],
) -> tuple[LogicalOpNode, LogicalOpNode, LogicalOpNode]:
    activation = _one_node(
        [by_id[key] for key in users[gate.op_id] if by_id[key].semantic_kind == "swiglu"],
        "requires_one_swiglu",
    )
    quant = _one_node(
        [by_id[key] for key in users[activation.op_id] if by_id[key].semantic_kind == "quantize"],
        "requires_one_quantizer",
    )
    down = _one_node(
        [by_id[key] for key in users[quant.op_id] if by_id[key].semantic_kind == "grouped_gemm"],
        "requires_one_down_matrix",
    )
    if (users[gate.op_id] != {activation.op_id}
            or users[activation.op_id] != {quant.op_id} or users[quant.op_id] != {down.op_id}
            or activation.data_deps != (gate.op_id,) or quant.data_deps != (activation.op_id,)
            or down.data_deps != (quant.op_id,)
            or any(node.source_boundary or node.execution.lowering.native_call.present or node.execution.lowering.selection.present
                   for node in (gate, activation, quant, down))):
        raise ModelingError("mc2_unfused_requires_ordinary_exclusive_activation_chain")
    return activation, quant, down


def _contract_logical(gate: LogicalOpNode, down: LogicalOpNode, dispatch: LogicalOpNode) -> _ReceiveGeometry:
    gate_mat = node_matrix_shape(gate)
    down_mat = node_matrix_shape(down)
    if len(gate_mat) != _MATRIX_RANK or len(down_mat) != _MATRIX_RANK:
        raise ModelingError("mc2_unfused_requires_matching_integer_expert_matrices")
    rows, columns, hidden = gate_mat
    counts = gate.execution.lowering.matrix_group_rows or gate.sharding.group_rows
    down_counts = down.execution.lowering.matrix_group_rows or down.sharding.group_rows
    transport = dispatch.execution.transport.value_or(TransportExecutionDeclaration())
    phase = transport.mc2_phase.value if transport.mc2_phase.present else None
    if (not counts or any(type(n) is not int or n < 0 for n in counts)
            or sum(counts) != rows or columns % 2 or rows < 1 or down_counts != counts
            or down_mat != (rows, hidden, columns // 2)):
        raise ModelingError("mc2_unfused_requires_matching_integer_expert_matrices")
    operands = gate.execution.operands.value_or(OperandExecutionDeclaration())
    activation = gate.ports.activation_producer
    if (phase is None or phase.kind != Slot.of("dispatch")
            or phase.dispatch_quant != Slot.of("per_token_int8")
            or dispatch.execution.lowering.implementation.value_or("") != "arch35_fullmesh_per_token_int8"
            or activation != Slot.of(NodeId(dispatch.op_id))
            or operands.activation_scale_producer != Slot.of(NodeId(dispatch.op_id))
            or gate.data_deps != (dispatch.op_id,) or node_output_spec(dispatch, "activation_scales") is None):
        raise ModelingError("mc2_unfused_requires_owned_mc2_int8_receiver")
    ep, top_k, experts = phase.ep.value_or(0), phase.top_k.value_or(0), phase.experts.value_or(0)
    source_rows = int(phase.source_tokens.value_or(0))
    tp = gate.sharding.local_tp_degree.value_or(gate.sharding.tp.value_or(1))
    dispatch_out_shape = dispatch.ports.output_shape.value_or(node_primary_shape(dispatch))
    if (ep < 1 or tp < 1 or experts % ep or experts // ep != len(counts) or ep < tp or ep % tp
            or phase.source_tokens.value_or(0.0) != source_rows or phase.received_assignments.value_or(0.0) != rows
            or dispatch_out_shape != (rows, hidden)
            or dispatch.quant.activation_scale_shape.value_or(()) != (rows,)):
        raise ModelingError("mc2_unfused_receiver_geometry_disagrees_with_expert_work")
    if phase.valid_source_tokens.present and phase.valid_source_tokens.value != source_rows:
        ledger = gate.execution.moe.routing_realization
        if (gate.execution.moe.routing_basis.text_or("") != "source_force_eplb_masked_integer_counts"
                or not ledger.present or dispatch.execution.moe.routing_realization != ledger):
            raise ModelingError("mc2_unfused_padded_call_requires_explicit_source_mask_ledger")
    for node, mat in ((gate, gate_mat), (down, down_mat)):
        quant = node.quant
        if (quant.activation_format != Slot.of(DTypeCode.INT8) or quant.weight_format.text_or("") != "int8"
                or quant.output_format.text_or("") != "bf16" or node.execution.pointwise.bias.value_or(False)
                or quant.activation_scale_format.text_or("") != "fp32"
                or quant.activation_group_size.value_or(0) != mat[-1]
                or quant.activation_scale_shape.value_or(()) != (rows,)):
            raise ModelingError("mc2_unfused_requires_int8_bf16_and_per_row_fp32_scales")
    capacity = source_rows * ep * min(len(counts), top_k)
    if capacity < rows:
        raise ModelingError("mc2_unfused_valid_rows_exceed_receive_capacity")
    return _ReceiveGeometry(capacity, rows, len(counts), sum(n > 0 for n in counts))


def _lowering_logical(node: LogicalOpNode, kind: str) -> OpLoweringContract:
    return replace(node.execution.lowering, implementation=Slot.of(IMPLEMENTATION),
                   native_kind=Slot.of(SymbolName(kind)), native_source=Slot.of(SOURCE))


def _matrix_logical(
    node: LogicalOpNode, contract: _ReceiveGeometry, *, scale_producer: str | None = None,
) -> LogicalOpNode:
    _, n, k = node_matrix_shape(node)
    capacity = contract.capacity_rows
    payload, scales = contract.active_experts * n * k, contract.active_experts * n * _BF16_BYTES
    weight = payload + scales
    epilogue = replace(node.quant.matrix_epilogue.value_or(MatrixEpilogueContract()), column_scale_bytes=scales)
    quant = replace(
        node.quant, weight_scale_shape=Slot.of((contract.local_experts, n)),
        weight_scale_format=Slot.of(DTypeCode.BF16), weight_scale_bytes=Slot.of(float(_BF16_BYTES)),
        packed_weight_bytes=Slot.of(weight), matrix_epilogue=Slot.of(epilogue),
        int8_weight_metadata=Slot.of("scale_only"),
    )
    matrix = node.execution.matrix.value_or(MatrixExecutionDeclaration())
    backing = matrix.backing.value_or(MatrixBackingDeclaration())
    deps = node.data_deps
    if scale_producer:
        backing = replace(backing, weight_scale_producer=Slot.of(NodeId(scale_producer)))
        deps = (*deps, scale_producer)
    matrix = replace(
        matrix, backing=Slot.of(backing), matrix_capacity_rows=Slot.of(capacity),
        matrix_input_capacity_shape=Slot.of((capacity, k)), matrix_output_capacity_shape=Slot.of((capacity, n)),
        group_list_values=Slot.of(node.execution.lowering.matrix_group_rows or node.sharding.group_rows),
    )
    return replace(
        node, data_deps=deps, quant=quant,
        execution=replace(node.execution, matrix=Slot.of(matrix), lowering=_lowering_logical(node, "GroupedMatmul")),
    )


def _pointwise_logical(
    node: LogicalOpNode, contract: _ReceiveGeometry, *, quantize: bool = False,
) -> LogicalOpNode:
    rows, width = node_primary_shape(node)
    capacity = contract.capacity_rows
    quant = node.quant
    primary_dt = node_primary_dtype(node)
    if rows != contract.valid_rows or (quant.input_format.text_or(primary_dt.value) != "bf16" and primary_dt != DTypeCode.BF16):
        raise ModelingError("mc2_unfused_pointwise_input_must_match_expert_rows")
    if quantize:
        if (quant.output_format.text_or("") != "int8" or quant.activation_scale_format.text_or("") != "fp32"
                or quant.activation_group_size.value_or(0) != width or quant.activation_scale_shape.value_or(()) != (rows,)):
            raise ModelingError("mc2_unfused_requires_per_token_int8_output_quantization")
        quant = replace(
            quant, activation_scale_shape=Slot.of((capacity,)),
            activation_scale_bytes=Slot.of(float(capacity * FP32_SCALE_BYTES)),
        )
        kind = "DynamicQuantV2"
    else:
        if node.execution.pointwise.activation.text_or("") != "silu":
            raise ModelingError("mc2_unfused_requires_unclipped_silu")
        kind = "SwiGlu"
    builder = LogicalGraphBuilder(
        layer_idx=node.layer_idx, role=node.role, stage=node.stage, requests=node.requests,
    )
    src_val = builder.input(
        "x", (rows, width), DTypeCode.BF16,
        producer=NodeId(node.data_deps[0]) if node.data_deps else None,
    )
    out_dt = DTypeCode.INT8 if quantize else DTypeCode.BF16
    out_layout = replace(TensorLayout.contiguous((rows, width)), storage_shape=(capacity, width))
    builder.native_vector(
        ((PortName("x"), src_val),), family=OpFamilyId(node.semantic_kind),
        output_dtype=Slot.of(out_dt), output_layout=Slot.of(out_layout),
        name=node.op_id, stream=node.stream, capture=node.capture,
    )
    (emitted,) = builder.emit_logical_nodes(stage=node.stage, requests=node.requests)
    prim_out = emitted.logical_outputs[0]
    if node.logical_outputs:
        prim_out = replace(prim_out, name=node.logical_outputs[0].name)
    logical_outputs = (prim_out, *node.logical_outputs[1:])
    return replace(
        emitted, data_deps=node.data_deps, logical_outputs=logical_outputs,
        source_boundary=node.source_boundary,
        ports=replace(node.ports, output_layout=emitted.ports.output_layout),
        quant=quant, sharding=node.sharding, semantics=node.semantics, provenance=node.provenance,
        execution=replace(node.execution, lowering=_lowering_logical(node, kind)),
    )


def _scale_cast_logical(node: LogicalOpNode, banks: int, columns: int) -> LogicalOpNode:
    builder = LogicalGraphBuilder(
        layer_idx=node.layer_idx, role=node.role, stage=node.stage, requests=node.requests,
    )
    src_val = builder.input(
        "x", (banks, columns), DTypeCode.FP32,
        producer=NodeId(node.data_deps[0]) if node.data_deps else None,
    )
    builder.native_vector(
        ((PortName("x"), src_val),), family=OpFamilyId("cast"),
        output_dtype=Slot.of(DTypeCode.BF16),
        extra_deps=tuple(NodeId(dep) for dep in node.data_deps[1:]),
        name=node.op_id + ".weight_scale_cast", stream=node.stream, capture=node.capture,
    )
    (emitted,) = builder.emit_logical_nodes(stage=node.stage, requests=node.requests)
    return replace(
        emitted, data_deps=node.data_deps, ports=EMPTY_OP_PORT_CONTRACT,
        quant=OpQuantContract(
            input_dtype=Slot.of(DTypeCode.FP32), input_format=Slot.of(DTypeCode.FP32),
            output_dtype=Slot.of(DTypeCode.BF16), output_format=Slot.of(DTypeCode.BF16),
        ),
        execution=OpExecutionContract(lowering=replace(
            _lowering_logical(node, "Cast"), semantic_family=Slot.of(OpFamilyId("cast")),
        )),
    )


def _is_grouped_gate_up_logical(
    node: LogicalOpNode, by_id: Mapping[str, LogicalOpNode], users: Mapping[str, set[str]],
) -> bool:
    if (node.semantic_kind != "grouped_gemm"
            or node.execution.lowering.implementation.value_or("") == IMPLEMENTATION):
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


def _rewrite_logical(nodes: Sequence[LogicalOpNode], gate: LogicalOpNode) -> tuple[LogicalOpNode, ...]:
    """Pure SSA rewrite expanding MC2 unfused W8A8 capacity geometry and weight-scale casts."""
    by_id = {node.op_id: node for node in nodes}
    users: dict[str, set[str]] = {node.op_id: set() for node in nodes}
    for node in nodes:
        for dep in node.data_deps:
            if dep in users:
                users[dep].add(node.op_id)
    activation, quant, down = _chain_logical(gate, by_id, users)
    dispatch = _one_node([by_id[key] for key in gate.data_deps if key in by_id], "requires_one_receiver")
    contract = _contract_logical(gate, down, dispatch)
    casts: dict[str, LogicalOpNode] = {}
    for proj in (gate, down):
        scale_format, _ = _scale_storage(proj.quant)
        if scale_format == "fp32":
            casts[proj.op_id] = _scale_cast_logical(proj, contract.local_experts, node_matrix_shape(proj)[1])
    d_shape = node_primary_shape(dispatch)
    d_rows = d_shape[0] if d_shape else contract.valid_rows
    d_width = d_shape[-1] if d_shape else node_matrix_shape(gate)[-1]
    d_out_dtype = node_primary_dtype(dispatch)
    d_in_dtype = parse_dtype_code(
        dispatch.quant.input_format.text_or(
            dispatch.logical_inputs[0].dtype.value if dispatch.logical_inputs else "bf16",
        ),
    )
    d_builder = LogicalGraphBuilder(
        layer_idx=dispatch.layer_idx, role=dispatch.role, stage=dispatch.stage, requests=dispatch.requests,
    )
    d_src = d_builder.input(
        "x", (d_rows, d_width), d_in_dtype,
        producer=NodeId(dispatch.data_deps[0]) if dispatch.data_deps else None,
    )
    d_builder.moe_transport(
        d_src, kind="mc2_protocol", axis="ep",
        world_size=max(1, dispatch.sharding.comm_group_size.value_or(1)),
        stage="dispatch", output_rows=Slot.of(d_rows), capacity_rows=Slot.of(contract.capacity_rows),
        output_dtype=Slot.of(d_out_dtype), name=dispatch.op_id, stream=dispatch.stream, capture=dispatch.capture,
    )
    (emitted_dispatch,) = d_builder.emit_logical_nodes(stage=dispatch.stage, requests=dispatch.requests)
    replacements = {
        gate.op_id: _matrix_logical(gate, contract, scale_producer=casts[gate.op_id].op_id if gate.op_id in casts else None),
        activation.op_id: _pointwise_logical(activation, contract),
        quant.op_id: _pointwise_logical(quant, contract, quantize=True),
        down.op_id: _matrix_logical(down, contract, scale_producer=casts[down.op_id].op_id if down.op_id in casts else None),
        dispatch.op_id: replace(
            emitted_dispatch, data_deps=dispatch.data_deps,
            logical_outputs=(emitted_dispatch.logical_outputs[0], *dispatch.logical_outputs[1:]),
            source_boundary=dispatch.source_boundary,
            ports=replace(dispatch.ports, output_layout=emitted_dispatch.ports.output_layout),
            sharding=dispatch.sharding, execution=dispatch.execution,
            semantics=dispatch.semantics, provenance=dispatch.provenance,
            quant=replace(dispatch.quant, activation_scale_shape=Slot.of((contract.capacity_rows,))),
        ),
    }
    result: list[LogicalOpNode] = []
    for node in nodes:
        if node.op_id in casts:
            result.append(casts[node.op_id])
        result.append(replacements.get(node.op_id) or node)
    return tuple(result)


def _lower_logical(
    nodes: Sequence[LogicalOpNode], options: Mapping[str, JsonValue], native_roles: Container[str],
) -> tuple[LogicalOpNode, ...]:
    """Pure SSA entrypoint lowering MC2 unfused W8A8 expert chains."""
    if options != {"global_bs": 0} or type(options["global_bs"]) is not int:
        raise ModelingError("mc2_unfused_requires_explicit_global_bs0")
    if "grouped_gate_up_activation_quant" in native_roles:
        raise ModelingError("mc2_unfused_cannot_select_grouped_fusion")
    current = tuple(nodes)
    initial_by_id = {node.op_id: node for node in current}
    initial_users: dict[str, set[str]] = {node.op_id: set() for node in current}
    for node in current:
        for dep in node.data_deps:
            if dep in initial_users:
                initial_users[dep].add(node.op_id)
    for gate in nodes:
        if _is_grouped_gate_up_logical(gate, initial_by_id, initial_users):
            current = _rewrite_logical(current, gate)
    return current


lower_logical = _lower_logical
