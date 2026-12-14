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

from collections.abc import Collection, Iterable, Mapping
from dataclasses import replace
from math import isfinite
from typing import Literal

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.hub.abi_resolver import (
    SHARED_SWIGLU_RECIPE as RECIPE,
)
from mindie_agent.sim.hub.abi_resolver import (
    SwiGluBoundary,
    shared_swiglu_fused_width,
)
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import ControlEdgeRecord, PortBindingRecord
from mindie_agent.sim.ir.op_domain_contracts import DeclarationSource, FusionBoundaryDeclaration
from mindie_agent.sim.ir.op_extended_contracts import (
    MatrixBackingDeclaration,
    MatrixExecutionDeclaration,
    OperandExecutionDeclaration,
)
from mindie_agent.sim.ir.physical_plan import is_shared_dequant_swiglu
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.fusion_regions import (
    node_matrix_shape,
    node_output_spec,
    node_primary_dtype,
    node_primary_shape,
)
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.prediction.values.typed import LoweringValue, typed_value
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.datapath import SourceRef

_CALLER_ASCEND_CALLER_UPSTREAM = SourceRef('vllm-project/vllm-ascend', '', '', '')


_CALLER_OPS_FUSED_MOE_SHARED_EXPERTS_PY = SourceRef('', '', 'vllm_ascend/ops/fused_moe/shared_experts.py', '')


TARGET_BACKEND: Literal["ascend", "hardware_neutral"] = "ascend"


FP32_BYTES = 4


INT32_BYTES = 4


SOURCE = DeclarationSource(
    "shared_expert_caller",
    repository=_CALLER_ASCEND_CALLER_UPSTREAM.repository,
    revision="ae923905948f360f4b7ab06df52d0789a0c9316e",
    path=_CALLER_OPS_FUSED_MOE_SHARED_EXPERTS_PY.relative_path,
    sha256="f1780df8ec2fc290bfeb946e5d48edcb8c1b4aee0f50c1bd9d10291def201e77",
    line=Slot.of(305),
)

_INT32_GATE_OUTPUT = "int32_quant_matmul_without_epilogue"


def _verify_weight_scale_descriptor_logical(
    gate: LogicalOpNode, gate_width: int, *, abi_scale_dtype: str = "", abi_scale_bytes: int = 0,
) -> op_enums.ScaleFormat:
    quant = gate.quant
    matrix = gate.execution.matrix.value_or(MatrixExecutionDeclaration())
    abi_fmt = canonical_format(abi_scale_dtype) if abi_scale_dtype else ""
    declared_fmt = canonical_format(quant.weight_scale_format.value) if quant.weight_scale_format.present else ""
    if abi_fmt and declared_fmt and abi_fmt != declared_fmt:
        raise ModelingError(f"shared_gate_up_weight_scale_format_conflict:{abi_fmt}:{declared_fmt}")
    fmt = abi_fmt or declared_fmt
    if fmt != "bf16" and fmt != "fp32":
        raise ModelingError(f"shared_gate_up_weight_scale_format_unsupported:{fmt}")
    unit_bytes = int(dtype_bytes(fmt))
    if abi_scale_bytes and abi_scale_bytes != unit_bytes:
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


def _node_control_order(node: LogicalOpNode) -> tuple[str, ...]:
    edges = tuple(e.predecessor.value for e in node.ports.control_edges.value_or(()))
    return tuple(dict.fromkeys((*edges, *node.control_deps), False))


def _node_input_port_producers(node: LogicalOpNode) -> tuple[str, ...]:
    return tuple(b.producer.value for b in node.ports.input_bindings.value_or(()))


def _node_control_dep_names(node: LogicalOpNode, by_id: Mapping[str, LogicalOpNode]) -> frozenset[str]:
    names = set(_node_control_order(node))
    for dep in node.data_deps:
        if (src := by_id.get(dep)) is not None and src.semantic_kind == "barrier":
            names.add(dep)
    return frozenset(names)


def _has_scales_logical(node: LogicalOpNode) -> bool:
    return node_output_spec(node, "activation_scales") is not None


def _scale_matches_logical(node: LogicalOpNode, rows: int) -> bool:
    quant = node.quant
    return ((quant.output_format.text_or("") or node_primary_dtype(node).value) == "int8"
            and quant.activation_scale_format.text_or("") == "fp32"
            and quant.activation_scale_shape.value_or(()) == (rows,)
            and quant.activation_scale_bytes.value_or(0.0) == FP32_BYTES * rows)


def _scale_source_logical(gate: LogicalOpNode, by_id: Mapping[str, LogicalOpNode]) -> LogicalOpNode:
    rows = node_matrix_shape(gate)[0]
    matches = [by_id[dep] for dep in gate.data_deps
               if dep in by_id and _has_scales_logical(by_id[dep]) and _scale_matches_logical(by_id[dep], rows)]
    if len(matches) != 1:
        raise ModelingError(f"shared_quant_requires_one_original_activation_scale_producer:{len(matches)}")
    return matches[0]


def _roles_logical(node: LogicalOpNode) -> tuple[str, str]:
    moe = node.execution.moe
    return moe.ffn_category.text_or(""), moe.ffn_role.text_or("")


def swiglu_boundary_logical(node: LogicalOpNode) -> Slot[SwiGluBoundary]:
    """Classify a shared/grouped SwiGLU boundary directly on an SSA ``LogicalOpNode``."""
    execution = node.execution
    matrix = execution.matrix.value_or(MatrixExecutionDeclaration())
    if is_shared_dequant_swiglu(execution.matrix):
        return Slot.of("shared_dequant")
    if matrix.variant.value_or("dense_gemm") == "grouped_swiglu_quant":
        return Slot.of("grouped_epilogue")
    moe = execution.moe
    if (moe.ffn_category.text_or("") == "shared_expert" and moe.ffn_role.text_or("") == "gate_up"
            and matrix.matrix_output_contract.text_or("") == _INT32_GATE_OUTPUT):
        return Slot.of("shared_accumulator")
    return EMPTY_SLOT


def shared_gate_inputs_logical(
    node: LogicalOpNode, inputs: tuple[LoweringValue, ...],
) -> tuple[LoweringValue, ...]:
    """Attach the static ``x2_scale`` weight input for a shared INT32 gate-up SSA node."""
    scale = typed_value(
        producer="", dtype=node.quant.weight_scale_format.value, shape=node.quant.weight_scale_shape.value,
        output="x2_scale", role="weight", source=f"{node.op_id}:x2_scale", layout_name="ND",
    )
    return (*(value for value in inputs if value["output"] != "activation_scales"), scale)


def shared_swiglu_inputs_logical(
    node: LogicalOpNode, inputs: tuple[LoweringValue, ...],
) -> tuple[LoweringValue, ...]:
    """Bind accumulator, FP32 weight scale, and row scale inputs on an SSA dequant-SwiGLU node."""
    if len(inputs) != 2:
        raise ModelingError(f"shared_dequant_swiglu_quant_requires_accumulator_and_row_scales:{node.op_id}")
    accumulator, row_scale = inputs
    width = node_primary_shape(node)[-1]
    scale = typed_value(
        producer="", dtype="fp32", shape=(2 * width,), output="weight_scale",
        role="weight", source=f"{node.op_id}:weight_scale", layout_name="ND",
    )
    return accumulator, {**scale, "consumer_field": "weight_scale"}, row_scale


def shared_swiglu_replay_inputs_logical(node: LogicalOpNode) -> tuple[LoweringValue, ...]:
    """Reconstruct leaf replay input descriptors for an SSA ``dequant_swiglu_quant`` node."""
    accumulator, row_scale = node.ports.input_bindings.value
    rows, width = node_primary_shape(node)
    return (
        typed_value(producer="", output=accumulator.port.value, dtype="int32", shape=(rows, 2 * width),
                    role="input", layout_name="ND", source=f"{accumulator.producer.value}:{accumulator.port.value}"),
        typed_value(producer="", output=row_scale.port.value, dtype="fp32", shape=(rows,),
                    role="input", layout_name="ND", source=f"{row_scale.producer.value}:{row_scale.port.value}"),
    )


def _build_dequant_swiglu_consumer_logical(
    gate: LogicalOpNode, activation: LogicalOpNode, scale_source: LogicalOpNode,
    rows: int, width: int, gate_width: int,
    *, quantizer: LogicalOpNode | None = None, extra_control_deps: tuple[str, ...] = (),
) -> LogicalOpNode:
    weight_scale_bytes = FP32_BYTES * gate_width
    controls = tuple(dict.fromkeys(
        (dep for dep in (*_node_control_order(activation), *extra_control_deps) if dep not in {gate.op_id, scale_source.op_id}),
        False,
    ))
    consumer_deps = tuple(dict.fromkeys((gate.op_id, scale_source.op_id, *controls), False))
    tail = quantizer if quantizer is not None else activation
    builder = LogicalGraphBuilder(
        layer_idx=activation.layer_idx, role=activation.role, stage=activation.stage, requests=activation.requests,
    )
    acc_val = builder.input(
        "accumulator", (rows, 2 * width), DTypeCode.INT32, producer=NodeId(gate.op_id),
        port=gate.ports.primary_output.value_or(PortName("output")),
    )
    rs_val = builder.input(
        "input_row_scales", (rows,), DTypeCode.FP32, producer=NodeId(scale_source.op_id),
        port=PortName("activation_scales"),
    )
    builder.native_vector(
        ((PortName("accumulator"), acc_val), (PortName("input_row_scales"), rs_val)),
        family=OpFamilyId("dequant_swiglu_quant"), output_dtype=Slot.of(DTypeCode.INT8),
        name=tail.op_id, stream=activation.stream, capture=tail.capture,
    )
    (raw,) = builder.emit_logical_nodes()
    out_specs = (
        TensorSpec("output", (rows, width), DTypeCode.INT8, rows * width),
        TensorSpec("activation_scales", (rows,), DTypeCode.FP32, FP32_BYTES * rows),
    )
    return replace(
        raw, data_deps=consumer_deps, control_deps=controls, logical_outputs=out_specs,
        semantics=activation.semantics,
        source_boundary="kernel", stream=activation.stream, capture=tail.capture, sharding=activation.sharding,
        quant=replace(
            activation.quant, input_format=Slot.of(DTypeCode.INT32), output_format=Slot.of(DTypeCode.INT8),
            input_dtype=Slot.of(DTypeCode.INT32), output_dtype=Slot.of(DTypeCode.INT8),
            weight_scale_format=Slot.of(DTypeCode.FP32), weight_scale_bytes=Slot.of(float(weight_scale_bytes)),
            activation_scale_format=Slot.of(DTypeCode.FP32), activation_scale_shape=Slot.of((rows,)),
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
    )


def _rewrite_logical(
    nodes: tuple[LogicalOpNode, ...], gate: LogicalOpNode, revision: str, *,
    abi_scale_dtype: str = "", abi_scale_bytes: int = 0,
) -> tuple[LogicalOpNode, ...]:
    """Bind the shared INT32 accumulator and its independent row scale in pure SSA."""
    by_id = {node.op_id: node for node in nodes}
    users: dict[str, set[str]] = {}
    for node in nodes:
        for dep in {*node.data_deps, *_node_control_order(node), *_node_input_port_producers(node)}:
            users.setdefault(dep, set()).add(node.op_id)
    gate_shape = node_matrix_shape(gate)
    if len(gate_shape) != 3 or min(gate_shape) <= 0:
        raise ModelingError(f"shared_quant_invalid_gate_geometry:{gate.op_id}")
    rows, gate_width, hidden = gate_shape
    if gate_width % 2:
        raise ModelingError("shared_quant_gate_width_must_be_even")
    width = gate_width // 2
    scale_source = _scale_source_logical(gate, by_id)
    activations = [node for node in nodes if _roles_logical(node) == ("shared_expert", "activation") and gate.op_id in node.data_deps]
    if len(activations) != 1:
        raise ModelingError(f"shared_quant_requires_one_activation_consumer:{len(activations)}")
    activation = activations[0]
    if users.get(gate.op_id) != {activation.op_id}:
        raise ModelingError("shared_quant_gate_has_other_consumers")
    if activation.semantic_kind == "situ":
        raise ModelingError("shared_quant_situ_unsupported")
    if activation.semantic_kind != "swiglu":
        raise ModelingError(f"shared_quant_activation_unsupported:{activation.semantic_kind}")
    if tuple(node_primary_shape(activation)) != (rows, width):
        raise ModelingError("shared_quant_activation_geometry_mismatch")
    if not shared_swiglu_fused_width(revision, width):
        return nodes

    def consumes_activation(node: LogicalOpNode) -> bool:
        if node.data_deps == (activation.op_id,):
            return True
        return (len(node.data_deps) == 1 and node.data_deps[0] in by_id
                and by_id[node.data_deps[0]].semantic_kind == "quantize"
                and activation.op_id in by_id[node.data_deps[0]].data_deps)

    downs = [node for node in nodes if _roles_logical(node) == ("shared_expert", "down")
             and node.semantic_kind == "down_projection" and consumes_activation(node)]
    if len(downs) != 1:
        raise ModelingError(f"shared_quant_requires_one_down_consumer:{len(downs)}")
    down = downs[0]
    down_shape = node_matrix_shape(down)
    if not down_shape or down_shape[-1] != width:
        raise ModelingError("shared_quant_down_width_mismatch")
    if (down.quant.activation_format.value_or(DTypeCode("int8")).value != "int8"
            or down.quant.activation_scale_shape.value_or(()) != (rows,)
            or down.quant.activation_scale_bytes.value_or(0.0) != FP32_BYTES * rows):
        raise ModelingError("shared_quant_down_requires_consumer_int8_row_scale")

    quant: LogicalOpNode | None = None
    if down.data_deps == (activation.op_id,):
        pass
    elif len(down.data_deps) == 1 and down.data_deps[0] in by_id:
        candidate = by_id[down.data_deps[0]]
        if candidate.semantic_kind == "quantize" and activation.op_id in candidate.data_deps:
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

    scale_dtype = _verify_weight_scale_descriptor_logical(
        gate, gate_width, abi_scale_dtype=abi_scale_dtype, abi_scale_bytes=abi_scale_bytes,
    )
    scale_bytes = gate_width * dtype_bytes(scale_dtype)
    weight_payload = gate_width * hidden
    if gate.quant.packed_weight_bytes.present and gate.quant.packed_weight_bytes.value < weight_payload:
        raise ModelingError("shared_gate_up_weight_payload_must_be_int8_matrix")
    matrix = gate.execution.matrix.value_or(MatrixExecutionDeclaration())
    backing = matrix.backing.value_or(MatrixBackingDeclaration())
    if backing.dequant_weight_scale_format.value_or(DTypeCode.FP32) != DTypeCode.FP32:
        raise ModelingError("shared_quant_consumer_requires_fp32_weight_scale")
    matrix = replace(
        matrix, matrix_output_contract=Slot.of(op_enums.parse_matrix_output_contract(_INT32_GATE_OUTPUT)),
        backing=Slot.of(replace(backing, dequant_weight_scale_format=Slot.of(DTypeCode.FP32))),
    )
    new_gate = replace(
        gate,
        logical_outputs=(TensorSpec("output", (rows, gate_width), DTypeCode.INT32, INT32_BYTES * rows * gate_width),),
        quant=replace(
            gate.quant, output_format=Slot.of(DTypeCode.INT32), output_dtype=Slot.of(DTypeCode.INT32), matrix_epilogue=EMPTY_SLOT,
            weight_scale_format=Slot.of(scale_dtype), weight_scale_bytes=Slot.of(float(scale_bytes)),
            weight_scale_shape=Slot.of((gate_width,)), weight_storage_format=EMPTY_SLOT,
            packed_weight_bytes=Slot.of(weight_payload), activation_scale_shape=EMPTY_SLOT,
            activation_scale_format=EMPTY_SLOT, activation_scale_bytes=EMPTY_SLOT,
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
    if set(activation.data_deps) - _node_control_dep_names(activation, by_id) != {gate.op_id}:
        raise ModelingError("shared_quant_activation_requires_single_accumulator")
    quant_controls = _node_control_dep_names(quant, by_id) if quant is not None else frozenset()
    if quant is not None and set(quant.data_deps) - quant_controls != {activation.op_id}:
        raise ModelingError("shared_quant_requires_unary_requantizer")
    quant_extra_controls = tuple(
        dep for dep in (quant.data_deps if quant is not None else ())
        if dep in quant_controls and dep not in {gate.op_id, scale_source.op_id}
    )
    consumer = _build_dequant_swiglu_consumer_logical(
        gate, activation, scale_source, rows, width, gate_width,
        quantizer=quant, extra_control_deps=quant_extra_controls,
    )
    producer = NodeId(consumer.op_id)
    new_down = replace(down, data_deps=(consumer.op_id,), ports=replace(
        down.ports, payload_producer=Slot.of(producer), activation_producer=Slot.of(producer),
        input_bindings=Slot.of((
            PortBindingRecord(producer, PortName("output")),
            PortBindingRecord(producer, PortName("activation_scales")),
        )),
    ))
    result: list[LogicalOpNode] = []
    for node in nodes:
        if node.op_id == gate.op_id:
            result.append(new_gate)
        elif node.op_id == activation.op_id:
            if quant is None:
                result.append(consumer)
        elif quant is not None and node.op_id == quant.op_id:
            result.append(consumer)
        elif node.op_id == down.op_id:
            result.append(new_down)
        else:
            if quant is not None and quant.op_id in node.data_deps:
                raise ModelingError("shared_quant_down_quantize_has_consumer")
            result.append(node)
    return tuple(result)


def _down_consumes_int8_activation_logical(nodes: tuple[LogicalOpNode, ...], gate: LogicalOpNode) -> bool:
    act_ids = {node.op_id for node in nodes if _roles_logical(node) == ("shared_expert", "activation") and gate.op_id in node.data_deps}
    if not act_ids:
        return False
    quant_ids = {node.op_id for node in nodes if node.semantic_kind == "quantize" and any(dep in act_ids for dep in node.data_deps)}
    producers = act_ids | quant_ids
    downs = [
        node for node in nodes
        if _roles_logical(node) == ("shared_expert", "down")
        and node.semantic_kind == "down_projection"
        and any(dep in producers for dep in node.data_deps)
    ]
    return len(downs) == 1 and downs[0].quant.activation_format.value_or(DTypeCode("bf16")).value == "int8"


def lower_shared_experts_logical(
    nodes: Iterable[LogicalOpNode], revision: str = "", *, explicit: bool = True,
    locked_ids: Collection[str] = (), gate_abi_scale: Mapping[str, tuple[str, int]] | None = None,
) -> tuple[LogicalOpNode, ...]:
    """Apply the source-owned shared INT8 path to eligible SwiGLU SSA regions."""
    current = tuple(nodes)
    locked = frozenset(locked_ids)
    activations = {
        node.data_deps[0] for node in current if _roles_logical(node) == ("shared_expert", "activation")
        and node.data_deps and node.semantic_kind == "swiglu" and not (node.source_boundary or node.op_id in locked)
        and (not node.execution.lowering.aclnn_symbol.present
             or node.execution.lowering.aclnn_symbol == Slot.of(SymbolName(cann_symbols.ClippedSwiglu)))
        and (not node.execution.lowering.native_implementation.present
             or node.execution.lowering.native_implementation.value.abi_id == Slot.of(cann_symbols.ClippedSwiglu))
    }
    gates = [
        node for node in current if _roles_logical(node) == ("shared_expert", "gate_up")
        and node.execution.lowering.program_kind.text_or("") == "matmul"
        and node.execution.matrix.value_or(MatrixExecutionDeclaration()).matrix_output_contract.text_or("") != _INT32_GATE_OUTPUT
    ]
    for gate in gates:
        if gate.quant.weight_format.text_or("") not in {"int8", "w8a8", "w8a8_dynamic"}:
            continue
        if not explicit and (
            gate.op_id not in activations or not gate.ports.activation_producer.present
            or gate.op_id in locked or gate.source_boundary or gate.execution.pointwise.bias.value_or(False)
            or not _down_consumes_int8_activation_logical(current, gate)
        ):
            continue
        if gate.quant.activation_format.value_or(DTypeCode(gate.quant.input_format.value_or(DTypeCode.INT8))).value != "int8":
            raise ModelingError("shared_gate_up_int32_requires_int8_activations")
        abi_dt, abi_b = gate_abi_scale[gate.op_id] if (gate_abi_scale and gate.op_id in gate_abi_scale) else ("", 0)
        current = _rewrite_logical(
            current, next(node for node in current if node.op_id == gate.op_id), revision,
            abi_scale_dtype=abi_dt, abi_scale_bytes=abi_b,
        )
    return current
