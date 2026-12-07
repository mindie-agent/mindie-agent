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

from mindie_agent.sim.catalog.ops import vector_op
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.op_contracts import OpQuantContract
from mindie_agent.sim.ir.op_domain_contracts import DeclarationSource, MatrixEpilogueContract
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
from mindie_agent.sim.ir.op_extended_contracts import (
    MatrixBackingDeclaration,
    MatrixExecutionDeclaration,
    OperandExecutionDeclaration,
    TransportExecutionDeclaration,
)
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef

if TYPE_CHECKING:
    from collections.abc import Container, Mapping, Sequence

    from mindie_agent.sim.ir.total_values import JsonValue
    from mindie_agent.sim.schema.operators import OpSpec


@dataclass(frozen=True, slots=True)
class _ReceiveGeometry:
    capacity_rows: int
    valid_rows: int
    local_experts: int
    active_experts: int


FP32_SCALE_BYTES = int(dtype_bytes("fp32"))


_CALLER_ASCEND_CALLER_REPOSITORY = SourceRef('vllm-ascend', '', '', '')


_CALLER_OPS_FUSED_MOE_MOE_MLP_PY_47_55_95 = SourceRef('', '', 'vllm_ascend/ops/fused_moe/moe_mlp.py:47-55,95', '')


_CALLER_QUANTIZATION_METHODS_W8A8_W8A8_DYNAMIC_PY = SourceRef('', '', 'vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py', '')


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


SELECTOR = "grouped_int8_caller"


IMPLEMENTATION = "ascend_mc2_unfused_w8a8"


METADATA = "mc2_unfused_storage"


_FP32_STORAGE_BYTES = 4.0


_DYNAMIC_QUANT_OPS_PER_ELEMENT = 4


_SWIGLU_INPUT_BYTES_PER_OUTPUT = 4


_SWIGLU_OPS_PER_OUTPUT = 4


SOURCE = DeclarationSource(
    name=IMPLEMENTATION, repository=SOURCES[0].repository, revision=SOURCES[0].revision,
    path=SOURCES[0].relative_path, sha256=SOURCES[0].source_sha256,
)


def _one(items: Sequence[OpSpec], reason: str) -> OpSpec:
    if len(items) != 1:
        raise ModelingError("mc2_unfused_" + reason)
    return items[0]


def _scale_storage(quant: OpQuantContract) -> tuple[str, float]:
    """Resolve the declared representation of one scale element before conversion."""
    scale_format = quant.weight_scale_format.text_or("")
    scale_bytes = quant.weight_scale_bytes.value_or(0.0)
    if (scale_format, scale_bytes) not in {("fp32", _FP32_STORAGE_BYTES), ("bf16", 2.0)}:
        raise ModelingError("mc2_unfused_requires_bf16_runtime_scale_from_declared_storage")
    return scale_format, scale_bytes


def _chain(
    gate: OpSpec, by_id: Mapping[str, OpSpec], users: Mapping[str, set[str]],
) -> tuple[OpSpec, OpSpec, OpSpec]:
    activation = _one([by_id[key] for key in users[gate.op_id]
                       if by_id[key].family == "swiglu"], "requires_one_swiglu")
    quant = _one([by_id[key] for key in users[activation.op_id]
                  if by_id[key].family == "quantize"], "requires_one_quantizer")
    down = _one([by_id[key] for key in users[quant.op_id]
                 if by_id[key].family == "grouped_gemm"], "requires_one_down_matrix")
    if (users[gate.op_id] != {activation.op_id}
            or users[activation.op_id] != {quant.op_id} or users[quant.op_id] != {down.op_id}
            or activation.deps != (gate.op_id,) or quant.deps != (activation.op_id,)
            or down.deps != (quant.op_id,)
            or any(op.plan_required or op.execution.lowering.native_call.present or op.execution.lowering.selection.present
                   for op in (gate, activation, quant, down))):
        raise ModelingError("mc2_unfused_requires_ordinary_exclusive_activation_chain")
    return activation, quant, down


def _contract(gate: OpSpec, down: OpSpec, dispatch: OpSpec) -> _ReceiveGeometry:
    rows, columns, hidden = gate.local_shape
    counts = gate.execution.lowering.matrix_group_rows or gate.sharding.group_rows
    down_counts = down.execution.lowering.matrix_group_rows or down.sharding.group_rows
    transport = dispatch.execution.transport.value_or(TransportExecutionDeclaration())
    phase = transport.mc2_phase.value if transport.mc2_phase.present else None
    if (not counts or any(type(n) is not int or n < 0 for n in counts)
            or sum(counts) != rows or columns % 2 or rows < 1 or down_counts != counts
            or down.local_shape != (rows, hidden, columns // 2)):
        raise ModelingError("mc2_unfused_requires_matching_integer_expert_matrices")
    operands = gate.execution.operands.value_or(OperandExecutionDeclaration())
    activation = gate.ports.activation_producer
    if (phase is None or phase.kind != Slot.of("dispatch")
            or phase.dispatch_quant != Slot.of("per_token_int8")
            or dispatch.execution.lowering.implementation.value_or("") != "arch35_fullmesh_per_token_int8"
            or activation != Slot.of(NodeId(dispatch.op_id))
            or operands.activation_scale_producer != Slot.of(NodeId(dispatch.op_id))
            or gate.deps != (dispatch.op_id,) or "activation_scales" not in dispatch.returns):
        raise ModelingError("mc2_unfused_requires_owned_mc2_int8_receiver")
    ep, top_k, experts = phase.ep.value_or(0), phase.top_k.value_or(0), phase.experts.value_or(0)
    source_rows = int(phase.source_tokens.value_or(0))
    tp = gate.sharding.local_tp_degree.value_or(gate.sharding.tp.value_or(1))
    if (ep < 1 or tp < 1 or experts % ep or experts // ep != len(counts) or ep < tp or ep % tp
            or phase.source_tokens.value_or(0.0) != source_rows or phase.received_assignments.value_or(0.0) != rows
            or dispatch.ports.output_shape.value_or(()) != (rows, hidden)
            or dispatch.quant.activation_scale_shape.value_or(()) != (rows,)):
        raise ModelingError("mc2_unfused_receiver_geometry_disagrees_with_expert_work")
    if phase.valid_source_tokens.present and phase.valid_source_tokens.value != source_rows:
        ledger = gate.execution.moe.routing_realization
        if (gate.execution.moe.routing_basis.text_or("") != "source_force_eplb_masked_integer_counts"
                or not ledger.present or dispatch.execution.moe.routing_realization != ledger):
            raise ModelingError("mc2_unfused_padded_call_requires_explicit_source_mask_ledger")
    for op in (gate, down):
        quant = op.quant
        if (quant.activation_format != Slot.of(DTypeCode.INT8) or quant.weight_format.text_or("") != "int8"
                or quant.output_format.text_or("") != "bf16" or op.execution.pointwise.bias.value_or(False)
                or quant.activation_scale_format.text_or("") != "fp32"
                or quant.activation_group_size.value_or(0) != op.local_shape[-1]
                or quant.activation_scale_shape.value_or(()) != (rows,)):
            raise ModelingError("mc2_unfused_requires_int8_bf16_and_per_row_fp32_scales")
    capacity = source_rows * ep * min(len(counts), top_k)
    if capacity < rows:
        raise ModelingError("mc2_unfused_valid_rows_exceed_receive_capacity")
    return _ReceiveGeometry(capacity, rows, len(counts), sum(n > 0 for n in counts))


def _lowering(op: OpSpec, kind: str) -> OpLoweringContract:
    return replace(op.execution.lowering, implementation=Slot.of(IMPLEMENTATION),
                   native_kind=Slot.of(SymbolName(kind)), native_source=Slot.of(SOURCE))


def _matrix(op: OpSpec, contract: _ReceiveGeometry, *, scale_producer: str | None = None) -> OpSpec:
    _, n, k = op.local_shape
    capacity = contract.capacity_rows
    payload, scales = contract.active_experts * n * k, contract.active_experts * n * 2
    weight = payload + scales
    read = op.mte2_bytes - op.quant.packed_weight_bytes.value_or(0) + weight
    epilogue = replace(op.quant.matrix_epilogue.value_or(MatrixEpilogueContract()), column_scale_bytes=scales)
    quant = replace(
        op.quant, weight_scale_shape=Slot.of((contract.local_experts, n)),
        weight_scale_format=Slot.of("bf16"), weight_scale_bytes=Slot.of(2.0),
        packed_weight_bytes=Slot.of(weight), matrix_epilogue=Slot.of(epilogue),
        int8_weight_metadata=Slot.of("scale_only"),
    )
    matrix = op.execution.matrix.value_or(MatrixExecutionDeclaration())
    backing = matrix.backing.value_or(MatrixBackingDeclaration())
    deps = op.deps
    if scale_producer:
        backing = replace(backing, weight_scale_producer=Slot.of(NodeId(scale_producer)))
        deps = (*deps, scale_producer)
    matrix = replace(
        matrix, backing=Slot.of(backing), matrix_capacity_rows=Slot.of(capacity),
        matrix_input_capacity_shape=Slot.of((capacity, k)), matrix_output_capacity_shape=Slot.of((capacity, n)),
        group_list_values=Slot.of(op.execution.lowering.matrix_group_rows or op.sharding.group_rows),
    )
    precision_abi = op.precision_abi
    if precision_abi.present:
        precision_abi = Slot.of(replace(precision_abi.value, weight_scale_dtype="bf16", weight_scale_bytes=2))
    return replace(
        op, deps=deps, padded_shape=(capacity, n, k), mte2_bytes=read, hbm_bytes=read + op.mte3_bytes,
        precision_abi=precision_abi, quant=quant,
        execution=replace(op.execution, matrix=Slot.of(matrix), lowering=_lowering(op, "GroupedMatmul")),
    )


def _pointwise(op: OpSpec, contract: _ReceiveGeometry, *, quantize: bool = False) -> OpSpec:
    rows, width = op.local_shape
    capacity = contract.capacity_rows
    quant = op.quant
    if rows != contract.valid_rows or op.dtype != "bf16":
        raise ModelingError("mc2_unfused_pointwise_input_must_match_expert_rows")
    if quantize:
        if (quant.output_format.text_or("") != "int8" or quant.activation_scale_format.text_or("") != "fp32"
                or quant.activation_group_size.value_or(0) != width or quant.activation_scale_shape.value_or(()) != (rows,)):
            raise ModelingError("mc2_unfused_requires_per_token_int8_output_quantization")
        read = capacity * width * 2
        write = capacity * width + capacity * FP32_SCALE_BYTES
        vector = capacity * (_DYNAMIC_QUANT_OPS_PER_ELEMENT * width + 2)
        quant = replace(quant, activation_scale_shape=Slot.of((capacity,)),
                        activation_scale_bytes=Slot.of(float(capacity * FP32_SCALE_BYTES)))
        kind = "DynamicQuantV2"
    else:
        if op.execution.pointwise.activation.text_or("") != "silu":
            raise ModelingError("mc2_unfused_requires_unclipped_silu")
        read = capacity * width * _SWIGLU_INPUT_BYTES_PER_OUTPUT
        write = capacity * width * 2
        vector = capacity * width * _SWIGLU_OPS_PER_OUTPUT
        kind = "SwiGlu"
    return replace(
        op, padded_shape=(capacity, width), launch_shape=(capacity, width), mte2_bytes=read,
        mte3_bytes=write, hbm_bytes=read + write, vector_ops=vector, quant=quant,
        execution=replace(op.execution, lowering=_lowering(op, kind)),
    )


def _scale_cast(op: OpSpec, banks: int, columns: int, storage_bytes: float) -> OpSpec:
    cast = vector_op(
        op_id=op.op_id + ".weight_scale_cast", deps=op.deps, stage=op.stage,
        layer=op.layer, requests=op.requests, phase=op.phase, dtype="bf16",
        family="cast", recipe="expert_weight_scale_cast", elements=banks * columns,
        ops_per_element=1, shape=Slot.of((banks, columns)),
        read_bytes_override=Slot.of(banks * columns * storage_bytes),
        write_bytes_override=Slot.of(banks * columns * 2),
        execution=OpExecutionContract(lowering=_lowering(op, "Cast")), capture=op.capture,
        quant_contract=OpQuantContract(input_dtype=Slot.of(DTypeCode.FP32), input_format=Slot.of("fp32"),
                                      output_dtype=Slot.of(DTypeCode.BF16), output_format=Slot.of("bf16")),
    )
    return replace(cast, stream=op.stream)


def _rewrite(ops: Sequence[OpSpec], gate: OpSpec) -> tuple[OpSpec, ...]:
    by_id = {op.op_id: op for op in ops}
    users: dict[str, set[str]] = {op.op_id: set() for op in ops}
    for op in ops:
        for dep in op.deps:
            if dep in users:
                users[dep].add(op.op_id)
    activation, quant, down = _chain(gate, by_id, users)
    dispatch = _one([by_id[key] for key in gate.deps if key in by_id], "requires_one_receiver")
    contract = _contract(gate, down, dispatch)
    casts = {}
    for proj in (gate, down):
        scale_format, scale_bytes = _scale_storage(proj.quant)
        if scale_format == "fp32":
            casts[proj.op_id] = _scale_cast(proj, contract.local_experts, proj.local_shape[1], scale_bytes)
    capacity_shape = (contract.capacity_rows, gate.local_shape[-1])
    replacements = {
        gate.op_id: _matrix(gate, contract,
                            scale_producer=casts[gate.op_id].op_id if gate.op_id in casts else None),
        activation.op_id: _pointwise(activation, contract),
        quant.op_id: _pointwise(quant, contract, quantize=True),
        down.op_id: _matrix(down, contract,
                            scale_producer=casts[down.op_id].op_id if down.op_id in casts else None),
        dispatch.op_id: replace(
            dispatch, padded_shape=capacity_shape, launch_shape=capacity_shape,
            quant=replace(dispatch.quant, activation_scale_shape=Slot.of((contract.capacity_rows,))),
        ),
    }
    result = []
    for op in ops:
        if op.op_id in casts:
            result.append(casts[op.op_id])
        result.append(replacements.get(op.op_id, op))
    return tuple(result)


def lower(
    ops: Sequence[OpSpec], options: Mapping[str, JsonValue], native_roles: Container[str],
) -> tuple[OpSpec, ...]:
    if options != {"global_bs": 0} or type(options["global_bs"]) is not int:
        raise ModelingError("mc2_unfused_requires_explicit_global_bs0")
    if "grouped_gate_up_activation_quant" in native_roles:
        raise ModelingError("mc2_unfused_cannot_select_grouped_fusion")
    current = tuple(ops)
    for gate in ops:
        if (gate.family == "grouped_gemm" and gate.recipe in {"grouped_gate_up", "balanced_grouped_gate_up"}
                and gate.execution.lowering.implementation.value_or("") != IMPLEMENTATION):
            current = _rewrite(current, gate)
    return current
