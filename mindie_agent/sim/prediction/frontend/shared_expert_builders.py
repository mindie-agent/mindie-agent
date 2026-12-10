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

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.catalog.ops import vector_op
from mindie_agent.sim.hub.abi_resolver import (
    SHARED_SWIGLU_GATE_RECIPE,
    SwiGluBoundary,
    shared_swiglu_fused_width,
)
from mindie_agent.sim.hub.abi_resolver import (
    SHARED_SWIGLU_RECIPE as RECIPE,
)
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
from mindie_agent.sim.ir.op_contracts import ControlEdgeRecord, PortBindingRecord
from mindie_agent.sim.ir.op_domain_contracts import DeclarationSource, FusionBoundaryDeclaration
from mindie_agent.sim.ir.op_extended_contracts import (
    MatrixBackingDeclaration,
    MatrixExecutionDeclaration,
    OperandExecutionDeclaration,
)
from mindie_agent.sim.ir.op_semantics import NormPointwiseSemantics
from mindie_agent.sim.ir.physical_plan import is_shared_dequant_swiglu, shared_dequant_swiglu_work
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.values.typed import LoweringValue, rebind_op_precision, typed_value
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.operators import (
    control_dependency_names,
    declared_control_order,
    input_port_entries,
)

if TYPE_CHECKING:
    from mindie_agent.sim.schema.operators import OpSpec

_CALLER_ASCEND_CALLER_UPSTREAM = SourceRef('vllm-project/vllm-ascend', '', '', '')


_CALLER_OPS_FUSED_MOE_SHARED_EXPERTS_PY = SourceRef('', '', 'vllm_ascend/ops/fused_moe/shared_experts.py', '')


TARGET_BACKEND: Literal["ascend", "hardware_neutral"] = "ascend"


FP32_BYTES = 4


INT32_BYTES = 4


BINDING_SELECTOR = "shared_expert"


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


def transfer_ledger(rows: int, width: int, *, weight_scale_bytes: int) -> dict[str, int]:
    read = INT32_BYTES * rows * (2 * width) + weight_scale_bytes + FP32_BYTES * rows
    write = rows * width + FP32_BYTES * rows
    return {"read_bytes": read, "write_bytes": write}


def _verify_weight_scale_descriptor(gate: OpSpec, gate_width: int) -> op_enums.ScaleFormat:
    quant = gate.quant
    matrix = gate.execution.matrix.value_or(MatrixExecutionDeclaration())
    abi = gate.precision_abi
    abi_scale = abi.value.weight_scale_dtype if abi.present else ""
    abi_fmt = canonical_format(abi_scale) if abi_scale else ""
    declared_fmt = canonical_format(quant.weight_scale_format.value) if quant.weight_scale_format.present else ""
    if abi_fmt and declared_fmt and abi_fmt != declared_fmt:
        raise ModelingError(f"shared_gate_up_weight_scale_format_conflict:{abi_fmt}:{declared_fmt}")
    fmt = abi_fmt or declared_fmt
    if fmt != "bf16" and fmt != "fp32":
        raise ModelingError(f"shared_gate_up_weight_scale_format_unsupported:{fmt}")
    unit_bytes = int(dtype_bytes(fmt))
    abi_bytes = abi.value.weight_scale_bytes if abi.present else 0
    if abi_bytes and abi_bytes != unit_bytes:
        raise ModelingError("shared_gate_up_weight_scale_bytes_disagree_with_abi")
    expected = gate_width * unit_bytes
    declared = quant.weight_scale_bytes.value_or(float(expected))
    if (quant.matrix_epilogue.present
            or matrix.matrix_output_contract.text_or("") == "int32_cast_row_scale_column_scale_output_cast"
    ) and declared == unit_bytes:
        declared = float(expected)
    if not isfinite(declared) or declared != expected:
        raise ModelingError("shared_gate_up_weight_scale_bytes_disagree_with_abi")
    return op_enums.parse_scale_format(fmt)


def _has_scales(op: OpSpec) -> bool:
    return "activation_scales" in op.returns


def _scale_matches(op: OpSpec, rows: int) -> bool:
    quant = op.quant
    return ((quant.output_format.text_or("") or op.dtype) == "int8"
            and quant.activation_scale_format.text_or("") == "fp32"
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


def swiglu_boundary(op: OpSpec) -> Slot[SwiGluBoundary]:
    matrix = op.execution.matrix.value_or(MatrixExecutionDeclaration())
    if is_shared_dequant_swiglu(op.execution.matrix):
        return Slot.of("shared_dequant")
    if matrix.variant.value_or("dense_gemm") == "grouped_swiglu_quant":
        return Slot.of("grouped_epilogue")
    if (_roles(op) == ("shared_expert", "gate_up")
            and matrix.matrix_output_contract.text_or("") == _INT32_GATE_OUTPUT):
        return Slot.of("shared_accumulator")
    return EMPTY_SLOT


def shared_gate_inputs(op: OpSpec, inputs: tuple[LoweringValue, ...]) -> tuple[LoweringValue, ...]:
    scale = typed_value(
        producer="", dtype=op.quant.weight_scale_format.value, shape=op.quant.weight_scale_shape.value,
        output="x2_scale", role="weight", source=f"{op.op_id}:x2_scale", layout_name="ND",
    )
    return (*(value for value in inputs if value["output"] != "activation_scales"), scale)


def shared_swiglu_inputs(op: OpSpec, inputs: tuple[LoweringValue, ...]) -> tuple[LoweringValue, ...]:
    if len(inputs) != 2:
        raise ModelingError(f"shared_dequant_swiglu_quant_requires_accumulator_and_row_scales:{op.op_id}")
    accumulator, row_scale = inputs
    scale = typed_value(
        producer="", dtype="fp32", shape=(2 * op.local_shape[-1],), output="weight_scale",
        role="weight", source=f"{op.op_id}:weight_scale", layout_name="ND",
    )
    return accumulator, {**scale, "consumer_field": "weight_scale"}, row_scale


def shared_swiglu_replay_inputs(op: OpSpec) -> tuple[LoweringValue, ...]:
    accumulator, row_scale = op.ports.input_bindings.value
    rows, width = op.local_shape
    return (
        typed_value(producer="", output=accumulator.port.value,
                    dtype="int32", shape=(rows, 2 * width), role="input", layout_name="ND",
                    source=f"{accumulator.producer.value}:{accumulator.port.value}"),
        typed_value(producer="", output=row_scale.port.value,
                    dtype="fp32", shape=(rows,), role="input", layout_name="ND",
                    source=f"{row_scale.producer.value}:{row_scale.port.value}"),
    )


def _build_dequant_swiglu_consumer(
    gate: OpSpec, activation: OpSpec, scale_source: OpSpec,
    rows: int, width: int, gate_width: int,
    *, quantizer: OpSpec | None = None, extra_control_deps: tuple[str, ...] = (),
) -> OpSpec:
    weight_scale_bytes = FP32_BYTES * gate_width
    transfer = transfer_ledger(rows, width, weight_scale_bytes=weight_scale_bytes)
    controls = tuple(dict.fromkeys(
        (dep for dep in (*declared_control_order(activation), *extra_control_deps)
         if dep not in {gate.op_id, scale_source.op_id}), False,
    ))
    consumer_deps = tuple(dict.fromkeys((gate.op_id, scale_source.op_id, *controls), False))
    tail = quantizer if quantizer is not None else activation
    consumer = vector_op(
        op_id=tail.op_id, deps=consumer_deps,
        stage=activation.stage, layer=activation.layer,
        requests=activation.requests, elements=rows * width, ops_per_element=0,
        dtype="int8", family="dequant_swiglu_quant", phase=activation.phase,
        recipe=RECIPE, shape=Slot.of((rows, width)),
        read_bytes_override=Slot.of(transfer["read_bytes"]),
        write_bytes_override=Slot.of(transfer["write_bytes"]),
        vector_ops_override=Slot.of(sum(shared_dequant_swiglu_work(rows, width))), returns=("activation_scales",),
        semantics=activation.semantics,
        quant_contract=replace(
            activation.quant, input_format=Slot.of("int32"), output_format=Slot.of("int8"),
            input_dtype=Slot.of(DTypeCode.INT32), output_dtype=Slot.of(DTypeCode.INT8),
            weight_scale_format=Slot.of("fp32"), weight_scale_bytes=Slot.of(float(weight_scale_bytes)),
            activation_scale_format=Slot.of("fp32"), activation_scale_shape=Slot.of((rows,)),
            activation_scale_bytes=Slot.of(float(FP32_BYTES * rows)),
        ),
        ports=replace(
            activation.ports, primary_output=Slot.of(PortName("output")),
            input_bindings=Slot.of((
                PortBindingRecord(NodeId(gate.op_id), gate.ports.primary_output.value_or(PortName("output"))),
                PortBindingRecord(NodeId(scale_source.op_id), PortName("activation_scales")),
            )),
            control_edges=Slot.of(tuple(ControlEdgeRecord(NodeId(dep)) for dep in controls)),
        ),
        capture=tail.capture,
        sharding=activation.sharding,
        execution=replace(
            activation.execution,
            matrix=Slot.of(MatrixExecutionDeclaration(variant=Slot.of("dequant_swiglu_quant"))),
            lowering=replace(
                activation.execution.lowering, kernel=Slot.of(SymbolName("npu_dequant_swiglu_quant")),
                aclnn_symbol=EMPTY_SLOT, native_kinds=(), native_source=Slot.of(SOURCE),
                semantic_family=Slot.of(OpFamilyId("dequant_swiglu_quant")),
            ),
            fusion=replace(activation.execution.fusion, transform_boundary=Slot.of(FusionBoundaryDeclaration(
                implementation=Slot.of(RECIPE), replaced_occurrences=tuple(dict.fromkeys((activation.op_id, tail.op_id), False)),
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


def _rewrite(ops: tuple[OpSpec, ...], gate: OpSpec, revision: str) -> tuple[OpSpec, ...]:
    """Bind the shared INT32 accumulator and its independent row scale."""
    by_id = {op.op_id: op for op in ops}
    users: dict[str, set[str]] = {}
    for op in ops:
        for dep in {*op.deps, *declared_control_order(op), *(dep for dep, _ in input_port_entries(op))}:
            users.setdefault(dep, set()).add(op.op_id)
    if len(gate.local_shape) != 3 or min(gate.local_shape) <= 0:
        raise ModelingError(f"shared_quant_invalid_gate_geometry:{gate.op_id}")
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
    if users.get(gate.op_id) != {activation.op_id}:
        raise ModelingError("shared_quant_gate_has_other_consumers")
    if activation.family == "situ":
        raise ModelingError("shared_quant_situ_unsupported")
    if activation.family != "swiglu":
        raise ModelingError(f"shared_quant_activation_unsupported:{activation.family}")
    if tuple(activation.local_shape) != (rows, width):
        raise ModelingError("shared_quant_activation_geometry_mismatch")
    if not shared_swiglu_fused_width(revision, width):
        return ops
    if (activation.semantics.present and isinstance(algebra := activation.semantics.value, NormPointwiseSemantics)
            and (algebra.activation.kind == "clipped_swiglu" or algebra.activation.clamp_limit.value_or(0.0) > 0)
            and (algebra.activation.alpha != 1.0 or algebra.activation.beta != 0.0)):
        return ops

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
        if users.get(activation.op_id) != {quant.op_id}:
            raise ModelingError("shared_quant_activation_has_other_consumers")
        if users.get(quant.op_id) != {down.op_id}:
            raise ModelingError("shared_quant_down_quantize_has_other_consumers")
    elif users.get(activation.op_id) != {down.op_id}:
        raise ModelingError("shared_quant_activation_has_other_consumers")

    scale_dtype = _verify_weight_scale_descriptor(gate, gate_width)
    scale_bytes = gate_width * dtype_bytes(scale_dtype)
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
    gate_read = rows * hidden + weight_payload + scale_bytes
    gate_write = INT32_BYTES * rows * gate_width
    new_gate = replace(
        gate, recipe=SHARED_SWIGLU_GATE_RECIPE, hbm_bytes=gate_read + gate_write, mte2_bytes=gate_read,
        mte3_bytes=gate_write, vector_ops=0,
        quant=replace(
            gate.quant, output_format=Slot.of("int32"), matrix_epilogue=EMPTY_SLOT,
            weight_scale_format=EMPTY_SLOT, weight_scale_bytes=EMPTY_SLOT, weight_scale_shape=EMPTY_SLOT,
            weight_storage_format=EMPTY_SLOT, packed_weight_bytes=Slot.of(weight_payload),
            activation_scale_shape=EMPTY_SLOT, activation_scale_format=EMPTY_SLOT,
            activation_scale_bytes=EMPTY_SLOT,
        ),
        ports=replace(gate.ports, input_bindings=Slot.of(tuple(
            binding for binding in gate.ports.input_bindings.value_or(())
            if binding.port.value != "activation_scales"
        ))),
        execution=replace(gate.execution, matrix=Slot.of(matrix), operands=Slot.of(replace(
            gate.execution.operands.value_or(OperandExecutionDeclaration()),
            activation_scale_producer=EMPTY_SLOT, activation_scale_in_mte2=EMPTY_SLOT,
        ))),
    )
    if gate.precision_abi.present:
        new_gate_abi = replace(
            gate.precision_abi.value,
            output_dtype="int32",
            weight_scale_dtype="",
            weight_scale_bytes=0,
            act_group_size=0,
            act_scale_dtype="",
            act_scale_pack="",
            activation_quant_mode="none",
        )
        new_gate = rebind_op_precision(new_gate, new_gate_abi)
    new_gate = replace(new_gate, quant=replace(
        new_gate.quant, weight_scale_format=Slot.of(scale_dtype), weight_scale_bytes=Slot.of(scale_bytes),
        weight_scale_shape=Slot.of((gate_width,)),
    ))

    if set(activation.deps) - control_dependency_names(activation, by_id) != {gate.op_id}:
        raise ModelingError("shared_quant_activation_requires_single_accumulator")
    quant_controls = control_dependency_names(quant, by_id) if quant is not None else frozenset()
    if quant is not None and set(quant.deps) - quant_controls != {activation.op_id}:
        raise ModelingError("shared_quant_requires_unary_requantizer")
    quant_extra_controls = tuple(
        dep for dep in (quant.deps if quant is not None else ())
        if dep in quant_controls and dep not in {gate.op_id, scale_source.op_id}
    )
    consumer = _build_dequant_swiglu_consumer(
        gate, activation, scale_source, rows, width, gate_width,
        quantizer=quant,
        extra_control_deps=quant_extra_controls,
    )

    producer = NodeId(consumer.op_id)
    new_down = replace(down, deps=(consumer.op_id,), ports=replace(
        down.ports, payload_producer=Slot.of(producer), activation_producer=Slot.of(producer),
        input_bindings=Slot.of((
            PortBindingRecord(producer, PortName("output")),
            PortBindingRecord(producer, PortName("activation_scales")),
        )),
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


def lower_shared_experts(ops: Iterable[OpSpec], revision: str = "", *, explicit: bool = True) -> tuple[OpSpec, ...]:
    """Apply the source-owned shared INT8 path to eligible SwiGLU regions."""
    current = tuple(ops)
    activations = {
        op.deps[0] for op in current if _roles(op) == ("shared_expert", "activation")
        and op.deps and op.family == "swiglu" and not (op.source_boundary or op.plan_required)
        and (not op.execution.lowering.aclnn_symbol.present
             or op.execution.lowering.aclnn_symbol == Slot.of(SymbolName(cann_symbols.ClippedSwiglu)))
        and (not op.execution.lowering.native_implementation.present
             or op.execution.lowering.native_implementation.value.abi_id == Slot.of(cann_symbols.ClippedSwiglu))
    }
    gates = [op for op in current if _roles(op) == ("shared_expert", "gate_up")
             and op.execution.lowering.program_kind.text_or("") == "matmul"
             and op.execution.matrix.value_or(MatrixExecutionDeclaration()).matrix_output_contract.text_or("")
             != _INT32_GATE_OUTPUT]
    for gate in gates:
        if gate.quant.weight_format.text_or("") not in {"int8", "w8a8", "w8a8_dynamic"}:
            continue
        if not explicit and (
            gate.op_id not in activations or not gate.ports.activation_producer.present
            or gate.plan_required or gate.source_boundary or gate.execution.pointwise.bias.value_or(False)
        ):
            continue
        if gate.quant.activation_format.value_or(DTypeCode(gate.quant.input_format.value_or("int8"))).value != "int8":
            raise ModelingError("shared_gate_up_int32_requires_int8_activations")
        current = _rewrite(current, next(
            op for op in current if op.op_id == gate.op_id), revision)
    return current
