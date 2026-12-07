# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Build logical shared expert operators."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import replace
from math import isfinite
from typing import TYPE_CHECKING, Literal

from mindie_agent.sim.catalog.ops import vector_op
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
from mindie_agent.sim.ir.op_contracts import ControlEdgeRecord
from mindie_agent.sim.ir.op_domain_contracts import DeclarationSource, FusionBoundaryDeclaration
from mindie_agent.sim.ir.op_extended_contracts import (
    MatrixBackingDeclaration,
    MatrixExecutionDeclaration,
)
from mindie_agent.sim.ir.op_semantics import ActivationScalarSpec, NormPointwiseSemantics
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.fusion.ports import control_dependency_names
from mindie_agent.sim.prediction.values.typed import rebind_op_precision
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.operators import declared_control_order, input_port_entries

if TYPE_CHECKING:
    from mindie_agent.sim.schema.operators import OpSpec

_CALLER_ASCEND_CALLER_UPSTREAM = SourceRef('vllm-project/vllm-ascend', '', '', '')


_CALLER_OPS_FUSED_MOE_SHARED_EXPERTS_PY = SourceRef('', '', 'vllm_ascend/ops/fused_moe/shared_experts.py', '')


TARGET_BACKEND: Literal["ascend", "hardware_neutral"] = "ascend"


FP32_BYTES = 4


INT32_BYTES = 4


CLAMP_OPS_PER_ELEMENT = 3


SCALE_BROADCAST_OPS_PER_ROW = 8


BINDING_SELECTOR = "shared_expert"


RECIPE = "ascend_shared_dequant_swiglu_quant"


SOURCE_METADATA = "dequant_swiglu_quant"


LIMITATIONS = (
        "source_coarse_logical_ledger_does_not_claim_native_pipeline_overlap",
        "native_core_partition_and_ub_tiling_not_reconstructed",
        "weight_scale_is_read_once_logically_while_native_cores_may_refetch",
        "down_matrix_BF16_epilogue_remains_an_ordinary_matrix_dequant",
        "captured_CANN_binary_identity_not_established",
    )


SOURCE = DeclarationSource(
    "shared_expert_caller",
    repository=_CALLER_ASCEND_CALLER_UPSTREAM.repository,
    revision="ae923905948f360f4b7ab06df52d0789a0c9316e",
    path=_CALLER_OPS_FUSED_MOE_SHARED_EXPERTS_PY.relative_path,
    sha256="f1780df8ec2fc290bfeb946e5d48edcb8c1b4aee0f50c1bd9d10291def201e77",
    line=Slot.of(305),
)

_INT32_GATE_OUTPUT = "int32_quant_matmul_without_epilogue"


def _integer(value: int | float, name: str, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ModelingError(f"shared_quant_{name}_must_be_integer_at_least_{minimum}")
    return value


def _number(value: int | float, name: str, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ModelingError(f"shared_quant_{name}_must_be_finite")
    value = float(value)
    if minimum is not None and value < minimum:
        raise ModelingError(f"shared_quant_{name}_below_{minimum}")
    return value


def vector_ledger(rows: int, width: int, *, clamp_limit: float = 0.0) -> dict[str, int]:
    """Logical source expression counts on [rows, 2*width] -> [rows, width]."""
    rows = _integer(rows, "ledger_rows")
    width = _integer(width, "ledger_width")
    clamp = _number(clamp_limit, "ledger_clamp", 0.0)
    gate = 2 * width
    count = rows * width
    return {
        # ComputeDequant: Cast INT32->FP32, per-channel Mul, per-token Mul.
        "dequant_cast": rows * gate,
        "channel_scale_multiply": rows * gate,
        "token_scale_multiply": rows * gate,
        # SwiGluGate: gate bias add, optional 2 gate clamps + 1 act clamp,
        # -alpha multiply, Exp, +1, Div, gate multiply.
        "gate_bias_add": count,
        "clamp": CLAMP_OPS_PER_ELEMENT * count if clamp > 0 else 0,
        "silu_alpha_multiply": count,
        "silu_exp": count,
        "silu_add_one": count,
        "silu_divide": count,
        "gate_multiply": count,
        # DynamicQuant: Abs, row max reduction, max/127 factor, 8-way
        # broadcast construction, divide by scale, three casts.
        "absolute": count,
        "row_max_reduction": rows * max(0, width - 1),
        "quant_factor": rows,
        "scale_broadcast": SCALE_BROADCAST_OPS_PER_ROW * rows,
        "quant_divide": count,
        "cast_float_to_int32": count,
        "cast_int32_to_half": count,
        "cast_half_to_int8": count,
    }


def transfer_ledger(rows: int, width: int, *, weight_scale_bytes: int) -> dict[str, int]:
    read = INT32_BYTES * rows * (2 * width) + weight_scale_bytes + FP32_BYTES * rows
    write = rows * width + FP32_BYTES * rows
    return {"read_bytes": read, "write_bytes": write}


def _weight_scale_descriptor(gate: OpSpec, gate_width: int) -> tuple[str, int]:
    quant = gate.quant
    matrix = gate.execution.matrix.value_or(MatrixExecutionDeclaration())
    abi = gate.precision_abi
    aliases = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}
    abi_raw = abi.value.weight_scale_dtype if abi.present else ""
    declared_format = quant.weight_scale_format.text_or("")
    abi_fmt = aliases.get(abi_raw, abi_raw)
    declared_fmt = aliases.get(declared_format, declared_format)
    if abi_fmt and declared_fmt and abi_fmt != declared_fmt:
        raise ModelingError(f"shared_gate_up_weight_scale_format_conflict:{abi_fmt}:{declared_fmt}")
    fmt = abi_fmt or declared_fmt or "bf16"
    if fmt not in {"bf16", "fp16", "fp32"}:
        raise ModelingError(f"shared_gate_up_weight_scale_format_unsupported:{fmt}")
    unit_bytes = int(dtype_bytes(fmt))
    abi_bytes = abi.value.weight_scale_bytes if abi.present else 0
    if abi_bytes and abi_bytes != unit_bytes:
        raise ModelingError("shared_gate_up_weight_scale_bytes_disagree_with_abi")
    expected = gate_width * unit_bytes
    declared = quant.weight_scale_bytes.value_or(float(expected))
    if (matrix.matrix_output_contract.text_or("") == "int32_cast_row_scale_column_scale_output_cast"
            and declared == unit_bytes):
        declared = float(expected)
    if not isfinite(declared) or declared != expected:
        raise ModelingError("shared_gate_up_weight_scale_bytes_disagree_with_abi")
    return fmt, expected


def _has_scales(op: OpSpec) -> bool:
    return "activation_scales" in op.returns


def _scale_matches(op: OpSpec, rows: int) -> bool:
    quant = op.quant
    return ((quant.output_format.text_or("") or op.dtype) == "int8"
            and quant.activation_scale_shape.value_or(()) == (rows,)
            and quant.activation_scale_bytes.value_or(0.0) == FP32_BYTES * rows)

def _scale_source(gate: OpSpec, by_id: Mapping[str, OpSpec]) -> OpSpec:
    rows = gate.local_shape[0]
    matches = [by_id[dep] for dep in gate.deps
               if dep in by_id and _has_scales(by_id[dep]) and _scale_matches(by_id[dep], rows)]
    if len(matches) != 1:
        raise ModelingError(
            "shared_quant_requires_one_original_activation_scale_producer:"
            f"{len(matches)}")
    return matches[0]


def _roles(op: OpSpec) -> tuple[str, str]:
    moe = op.execution.moe
    return moe.ffn_category.text_or(""), moe.ffn_role.text_or("")


def _build_dequant_swiglu_consumer(
    gate: OpSpec, activation: OpSpec, scale_source: OpSpec,
    rows: int, width: int, gate_width: int,
    *, extra_deps: tuple[str, ...] = (), extra_control_deps: tuple[str, ...] = (),
) -> OpSpec:
    activation_law = (
        activation.semantics.value.activation
        if activation.semantics.present and isinstance(activation.semantics.value, NormPointwiseSemantics)
        else ActivationScalarSpec("swiglu")
    )
    clamp_limit = activation_law.clamp_limit.value_or(0.0)
    weight_scale_bytes = FP32_BYTES * gate_width
    ledger = vector_ledger(rows, width, clamp_limit=clamp_limit)
    transfer = transfer_ledger(rows, width, weight_scale_bytes=weight_scale_bytes)
    controls = tuple(dict.fromkeys((*declared_control_order(activation), *extra_control_deps), False))
    consumer_deps = tuple(dict.fromkeys((gate.op_id, scale_source.op_id, *activation.deps, *extra_deps), False))
    consumer = vector_op(
        op_id=activation.op_id, deps=consumer_deps,
        stage=activation.stage, layer=activation.layer,
        requests=activation.requests, elements=rows * width, ops_per_element=0,
        dtype="int8", family="dequant_swiglu_quant", phase=activation.phase,
        recipe=RECIPE, shape=Slot.of((rows, width)),
        read_bytes_override=Slot.of(transfer["read_bytes"]),
        write_bytes_override=Slot.of(transfer["write_bytes"]),
        vector_ops_override=Slot.of(sum(ledger.values())), returns=("activation_scales",),
        semantics=activation.semantics,
        quant_contract=replace(
            activation.quant, input_format=Slot.of("int32"), output_format=Slot.of("int8"),
            weight_scale_format=Slot.of("fp32"), weight_scale_bytes=Slot.of(float(weight_scale_bytes)),
            activation_scale_format=Slot.of("fp32"), activation_scale_shape=Slot.of((rows,)),
            activation_scale_bytes=Slot.of(float(FP32_BYTES * rows)),
        ),
        ports=replace(
            activation.ports, primary_output=Slot.of(PortName("output")),
            control_edges=Slot.of(tuple(ControlEdgeRecord(NodeId(dep)) for dep in controls)),
        ),
        execution=replace(
            activation.execution,
            lowering=replace(
                activation.execution.lowering, kernel=Slot.of(SymbolName("npu_dequant_swiglu_quant")),
                native_source=Slot.of(SOURCE), semantic_family=Slot.of(OpFamilyId(activation.family)),
            ),
            fusion=replace(activation.execution.fusion, transform_boundary=Slot.of(FusionBoundaryDeclaration(
                implementation=Slot.of(RECIPE), replaced_occurrences=(activation.op_id,),
                input_ports=(PortName("accumulator"), PortName("input_row_scales")),
                output_ports=(PortName("output"), PortName("activation_scales")),
            ))),
        ),
        notes=(
            "source_boundary=kernel:npu_dequant_swiglu_quant",
            "one_source_kernel_per_shared_expert_caller",
            *LIMITATIONS,
        ),
    )
    consumer = replace(consumer, source_boundary="kernel", layout="contiguous", stream=activation.stream)
    return consumer


def _rewrite(ops: tuple[OpSpec, ...], gate: OpSpec) -> tuple[OpSpec, ...]:
    """[Cohesive-Pipeline] Single-pass graph rewrite fusing shared MX-quantized matrix producer/consumer chains."""
    by_id = {op.op_id: op for op in ops}
    users: dict[str, list[str]] = {op.op_id: [] for op in ops}
    data_users: dict[str, list[str]] = {op.op_id: [] for op in ops}
    for op in ops:
        controls = control_dependency_names(op, by_id)
        seen_data: set[str] = set()
        for dep in op.deps:
            users.setdefault(dep, []).append(op.op_id)
            if dep not in controls:
                data_users.setdefault(dep, []).append(op.op_id)
                seen_data.add(dep)
        for dep, _port in input_port_entries(op):
            if dep not in seen_data:
                data_users.setdefault(dep, []).append(op.op_id)
                seen_data.add(dep)
            if op.op_id not in users.setdefault(dep, []):
                users[dep].append(op.op_id)
    rows, gate_width, hidden = gate.local_shape
    if gate_width % 2:
        raise ModelingError("shared_quant_gate_width_must_be_even")
    width = gate_width // 2
    scale_source = _scale_source(gate, by_id)
    activations = [op for op in ops
                   if _roles(op) == ("shared_expert", "activation")
                   and gate.op_id in op.deps]
    if len(activations) != 1:
        raise ModelingError(
            f"shared_quant_requires_one_activation_consumer:{len(activations)}")
    activation = activations[0]
    if set(data_users.get(gate.op_id, ())) != {activation.op_id}:
        raise ModelingError("shared_quant_gate_has_other_consumers")
    if activation.family == "situ":
        raise ModelingError("shared_quant_situ_unsupported")
    if activation.family != "swiglu":
        raise ModelingError(f"shared_quant_activation_unsupported:{activation.family}")
    if tuple(activation.local_shape) != (rows, width):
        raise ModelingError("shared_quant_activation_geometry_mismatch")

    def consumes_activation(op: OpSpec) -> bool:
        if op.deps == (activation.op_id,):
            return True
        return (len(op.deps) == 1 and op.deps[0] in by_id
                and by_id[op.deps[0]].family == "quantize"
                and activation.op_id in by_id[op.deps[0]].deps)

    downs = [op for op in ops
             if _roles(op) == ("shared_expert", "down")
             and op.family == "down_projection" and consumes_activation(op)]
    if len(downs) != 1:
        raise ModelingError(f"shared_quant_requires_one_down_consumer:{len(downs)}")
    down = downs[0]
    if down.local_shape[-1] != width:
        raise ModelingError("shared_quant_down_width_mismatch")
    if (down.quant.activation_format.value_or(DTypeCode("int8")).value != "int8"
            or down.quant.activation_scale_shape.value_or(()) != (rows,)
            or down.quant.activation_scale_bytes.value_or(0.0) != FP32_BYTES * rows):
        raise ModelingError("shared_quant_down_requires_consumer_int8_row_scale")

    quant = None
    if down.deps == (activation.op_id,):
        pass
    elif len(down.deps) == 1 and down.deps[0] in by_id:
        candidate = by_id[down.deps[0]]
        if candidate.family == "quantize" and activation.op_id in candidate.deps:
            quant = candidate
        else:
            raise ModelingError("shared_quant_down_must_consume_activation_or_its_quantize")
    else:
        raise ModelingError("shared_quant_down_dependency_ambiguous")
    if quant is not None:
        if users.get(activation.op_id) != [quant.op_id]:
            raise ModelingError("shared_quant_activation_has_other_consumers")
        if users.get(quant.op_id) != [down.op_id]:
            raise ModelingError("shared_quant_down_quantize_has_other_consumers")
    elif users.get(activation.op_id) != [down.op_id]:
        raise ModelingError("shared_quant_activation_has_other_consumers")

    weight_scale_format, weight_scale_bytes = _weight_scale_descriptor(gate, gate_width)
    weight_payload = gate_width * hidden
    if gate.quant.packed_weight_bytes.present and gate.quant.packed_weight_bytes.value < weight_payload:
        raise ModelingError("shared_gate_up_weight_payload_must_be_int8_matrix")
    matrix = gate.execution.matrix.value_or(MatrixExecutionDeclaration())
    backing = matrix.backing.value_or(MatrixBackingDeclaration())
    if backing.dequant_weight_scale_format.value_or("fp32") not in {"fp32", "float32"}:
        raise ModelingError("shared_quant_consumer_requires_fp32_weight_scale")
    matrix = replace(
        matrix, matrix_output_contract=Slot.of(op_enums.parse_matrix_output_contract(_INT32_GATE_OUTPUT)),
        backing=Slot.of(replace(backing, dequant_weight_scale_format=Slot.of("fp32"))),
    )
    gate_read = rows * hidden + weight_payload + weight_scale_bytes
    gate_write = INT32_BYTES * rows * gate_width
    new_gate = replace(
        gate, hbm_bytes=gate_read + gate_write, mte2_bytes=gate_read,
        mte3_bytes=gate_write, vector_ops=0,
        quant=replace(
            gate.quant, output_format=Slot.of("int32"), matrix_epilogue=EMPTY_SLOT,
            weight_scale_format=Slot.of(op_enums.parse_scale_format(weight_scale_format)), weight_scale_bytes=Slot.of(float(weight_scale_bytes)),
            packed_weight_bytes=Slot.of(weight_payload + weight_scale_bytes),
            activation_scale_shape=EMPTY_SLOT, activation_scale_format=EMPTY_SLOT,
            activation_scale_bytes=EMPTY_SLOT,
        ),
        execution=replace(gate.execution, matrix=Slot.of(matrix)),
    )
    if gate.precision_abi.present:
        new_gate_abi = replace(
            gate.precision_abi.value,
            output_dtype="int32",
            weight_scale_dtype=weight_scale_format,
            weight_scale_bytes=int(dtype_bytes(weight_scale_format)),
            act_group_size=0,
            act_scale_dtype="",
            act_scale_pack="",
            activation_quant_mode="none",
        )
        new_gate = rebind_op_precision(new_gate, new_gate_abi)

    quant_extra_deps = (
        tuple(dep for dep in quant.deps if dep != activation.op_id)
        if quant is not None else ()
    )
    act_data_deps = (
        {gate.op_id, scale_source.op_id}
        | (set(activation.deps) - set(control_dependency_names(activation, by_id)))
        | {dep for dep, _port in input_port_entries(activation)}
    )
    quant_controls = control_dependency_names(quant, by_id) if quant is not None else frozenset()
    quant_extra_controls = tuple(
        dep for dep in quant_extra_deps
        if dep in quant_controls and dep not in act_data_deps
    )
    consumer = _build_dequant_swiglu_consumer(
        gate, activation, scale_source, rows, width, gate_width,
        extra_deps=quant_extra_deps,
        extra_control_deps=quant_extra_controls,
    )

    new_down = replace(down, deps=(consumer.op_id,), ports=replace(
        down.ports, payload_producer=Slot.of(NodeId(consumer.op_id)),
    ))

    result = []
    for op in ops:
        if op.op_id == gate.op_id:
            result.append(new_gate)
        elif op.op_id == activation.op_id:
            if quant is None:
                result.append(consumer)
        elif quant is not None and op.op_id == quant.op_id:
            result.append(consumer)
        elif op.op_id == down.op_id:
            result.append(new_down)
        else:
            if quant is not None and quant.op_id in op.deps:
                raise ModelingError("shared_quant_down_quantize_has_consumer")
            result.append(op)
    return tuple(result)


def lower_shared_experts(ops: Iterable[OpSpec]) -> tuple[OpSpec, ...]:
    """Apply only the explicitly selected structural shared-expert branch."""
    current = tuple(ops)
    gates = [op for op in current if _roles(op) == ("shared_expert", "gate_up")
             and op.execution.lowering.program_kind.text_or("") == "matmul"
             and op.execution.matrix.value_or(MatrixExecutionDeclaration()).matrix_output_contract.text_or("")
             != _INT32_GATE_OUTPUT]
    for gate in gates:
        if gate.quant.weight_format.text_or("") not in {"int8", "w8a8"}:
            continue
        if gate.quant.activation_format.value_or(DTypeCode(gate.quant.input_format.value_or("int8"))).value != "int8":
            raise ModelingError("shared_gate_up_int32_requires_int8_activations")
        current = _rewrite(current, next(
            op for op in current if op.op_id == gate.op_id))
    return current
