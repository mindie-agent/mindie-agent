# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""SSA LogicalOpNode producer/consumer value references and operand accounting.

[Role] Resolve SSA def-use edges to named values and derive each consumer's
  read work natively on ``LogicalOpNode``.
[Invariants] Explicit ports take precedence over bare producer dependencies.
  Access geometry, repeats and issued bytes belong to the consumer. Only one
  SSA def-use analysis implementation exists.
[Timeouts & Locks] No blocking operations or locks.
[Side-Effect Policy] Read nodes and descriptors and return immutable records.
"""
from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol, TypeAlias

from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, domain_id_text
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import PortBindingRecord
from mindie_agent.sim.ir.op_extended_contracts import (
    MatrixExecutionDeclaration,
    OperandExecutionDeclaration,
    PortByteCount,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.values.contracts import (
    CacheStore,
    LoweringRole,
    LoweringValue,
    RoutingUse,
    ValueOperation,
    ValuePort,
)
from mindie_agent.sim.prediction.values.typed import (
    _node_dtype,
    _node_local_shape,
    _row_shape_logical,
    _strip_port_prefix,
    batched_matrix_weight_shape,
    produced_values_logical,
    project_consumer_input_views_logical,
    project_matmul_input_view_logical,
    typed_value,
)
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.tensors import TensorLayout

if TYPE_CHECKING:
    _ValueName: TypeAlias = str | int
    _ValueUse: TypeAlias = tuple[str, _ValueName]
    _ValuesById: TypeAlias = Mapping[str, Sequence[LoweringValue]]
    _PortsByDep: TypeAlias = Mapping[str, Sequence[str]]
    _SelectedValue: TypeAlias = tuple[LoweringValue | None, _ValueName | None]
    _SelectValue: TypeAlias = Callable[[str], _SelectedValue]
    _JoinedValues: TypeAlias = dict[str, tuple[LoweringValue, LoweringValue]]
    _LogicalConsumerIndex: TypeAlias = tuple[dict[str, LogicalOpNode], dict[str, list[tuple[int, LogicalOpNode]]]]

    class _AddAccess(Protocol):
        def __call__(
            self, value: LoweringValue, *, role: LoweringRole, field: _ValueName,
            shape: Sequence[int] | None = None, dependency: str = "",
            repeats_value: int = 1, explicit_bytes: float | None = None,
            expected_elements: float | None = None,
        ) -> LoweringValue: ...

class _WeightMethod(StrEnum):
    W8A16 = "w8a16"
    W4A16 = "w4a16"


class _WeightMetadata(StrEnum):
    SCALE_OFFSET = "scale_offset"


class _Program(StrEnum):
    MATMUL = "matmul"
    TRANSPOSE_QUANT_BATCH_MATMUL = "TransposeQuantBatchMatMul"


class _Stream(StrEnum):
    KDA_BFG = "kda_bfg"


class _Phase(StrEnum):
    DRAFT = "draft"
    MIXED = "mixed"


class _Projection(StrEnum):
    MLA_OUTPUT = "mla.o"


_GROUP_LIST_OUTPUTS = frozenset((ValuePort.GROUP_LIST, ValuePort.EXPERT_TOKENS_COUNT, ValuePort.EXPERT_TOKEN_NUMS))
_PRIMARY_OUTPUTS = frozenset((ValuePort.ACTIVATION, ValuePort.PAYLOAD, ValuePort.OUTPUT))
_SCALE_OUTPUTS = frozenset((ValuePort.ACTIVATION_SCALES, ValuePort.SCALE))
_ROUTING_OUTPUTS = frozenset((ValuePort.WEIGHTS, ValuePort.PROBS, ValuePort.IDS, ValuePort.EXPERT_IDX, ValuePort.INVERSE_INDICES, ValuePort.GROUP_LIST))
_GROUPED_MATRICES = frozenset((ValueOperation.GROUPED_GEMM, ValueOperation.GROUPED_MOE))
_PHASE_DEP = re.compile(r"(.+)\.phase[0-9]+\.(.+)")
_LAST_ENTRY = -1
_FIRST_SLOT = 0


def override_primary_output(node: LogicalOpNode, shape: tuple[int, ...], *, dtype: Slot[DTypeCode] = EMPTY_SLOT) -> LogicalOpNode:
    pt = replace(node.ports, output_shape=Slot.of(shape)) if shape else node.ports
    q = replace(node.quant, output_format=Slot.of(dtype.value)) if dtype.present else node.quant
    if not node.logical_outputs:
        return replace(node, ports=pt, quant=q)
    h = node.logical_outputs[0]
    n_sh, n_dt = shape or h.shape, dtype.value if dtype.present else h.dtype
    out0 = TensorSpec(h.name, n_sh, n_dt, math.ceil(math.prod(n_sh) * dtype_bytes(n_dt)))
    return replace(node, ports=pt, quant=q, logical_outputs=(out0, *node.logical_outputs[1:]))


def _primary_write_bytes(operands: OperandExecutionDeclaration, primary: LoweringValue) -> Slot[float]:
    if operands.primary_write_bytes.present:
        return operands.primary_write_bytes
    if operands.write_bytes.present:
        amount = operands.write_bytes.value
        if not isinstance(amount, tuple):
            return Slot.of(float(amount))
        for entry in amount:
            if entry.port.value == str(primary.output):
                return Slot.of(float(entry.bytes))
    return primary.write_bytes


def native_output_values(node: LogicalOpNode, *, route_pack: bool) -> tuple[LoweringValue, ...]:
    """Bind the producer's storage and write declarations to its materialized SSA outputs."""
    raw = produced_values_logical(node)
    ports = node.ports
    if not raw or ports.tensor_outputs or ports.retained_ports.value_or(()):
        return raw
    primary = raw[0]
    operands = node.execution.operands.value_or(OperandExecutionDeclaration())
    declared = ports.output_layout if ports.output_layout.present else ports.target_layout
    layout = primary.layout
    if declared.present:
        decl = declared.value
        if decl.strides or decl.offset:
            layout = replace(layout, strides=decl.strides or layout.strides, offset=decl.offset or layout.offset)
    name = (declared.value.format if declared.present else "") or primary.layout_name
    kind = "strided" if node.logical_attrs.view.value_or(False) else primary.layout_kind
    missing = (node.semantic_kind == ValueOperation.TENSOR_COPY.value
               and not (ports.source_layout.present or ports.source_views or declared.present))
    result = [replace(
        primary, layout=layout, layout_name=name or operands.output_layout_name.text_or(operands.semantic_layout.text_or("")),
        layout_kind=operands.output_layout_kind.value_or(kind), source_outputs=operands.source_outputs,
        write_bytes=_primary_write_bytes(operands, primary), layout_gap="missing_source_layout" if missing else primary.layout_gap,
    )]
    scale_bytes, scale_shape = node.quant.activation_scale_bytes, node.quant.native_scale_shape
    for value in raw[1:]:
        if scale_bytes.present and value.output == ValuePort.ACTIVATION_SCALES:
            value = replace(value, write_bytes=Slot.of(float(scale_bytes.value)))
        elif scale_shape.present and value.output == ValuePort.INDEX_SCALES:
            size = math.prod(scale_shape.value) * dtype_bytes(value.dtype)
            value = replace(value, storage_shape=scale_shape.value, storage_bytes=size)
        result.append(value)
    if route_pack:
        names = {value.output for value in result}
        rows = primary.storage_shape[0] if primary.storage_shape else 0
        experts = node.execution.moe.num_experts.value_or(0)
        if not {ValuePort.INVERSE_INDICES, ValuePort.EXPANDED_ROW_IDX} & names:
            result.append(typed_value(
                producer=node.op_id, dtype=DTypeCode.INT32, shape=(rows,), output=ValuePort.INVERSE_INDICES.value,
                source=f"{node.op_id}:route_pack", role="declared_output", materialized=primary.materialized,
            ))
        if experts and ValuePort.EXPERT_TOKENS_COUNT not in names:
            result.append(typed_value(
                producer=node.op_id, dtype=DTypeCode.INT64, shape=(experts,), output=ValuePort.EXPERT_TOKENS_COUNT.value,
                source=f"{node.op_id}:route_pack", role="declared_output", materialized=primary.materialized,
            ))
    return tuple(result)


def explicit_producers(node: LogicalOpNode) -> set[str]:
    return {entry.producer.value for entry in node.ports.input_bindings.value_or(())}


_CONTROL_FAMILIES = frozenset((ValueOperation.EVENT, ValueOperation.BARRIER))
_DRAFT_CONSUMERS = frozenset((ValueOperation.RMSNORM, ValueOperation.ADD_RMSNORM, ValueOperation.ELEMENTWISE))
_BFG_CONSUMERS = frozenset((ValueOperation.VIEW, ValueOperation.CAST, ValueOperation.TENSOR_COPY, ValueOperation.SIGMOID))
_BFG_REASONS = frozenset(("packed_BFG_beta_Cast.AutoContiguous", "packed_BFG_beta_float", "packed_BFG_raw_gate_contiguous"))


def _dependencies(node: LogicalOpNode) -> tuple[str, ...]:
    return tuple(dict.fromkeys((*node.data_deps, *node.control_deps), True))


def ordered_edges(
    node: LogicalOpNode, by_id: Mapping[str, LogicalOpNode],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Separate data and control dependencies while preserving the first occurrence of each SSA edge."""
    explicit = explicit_producers(node)
    deps = _dependencies(node)
    controls = tuple(edge.predecessor.value for edge in node.ports.control_edges.value_or(()))
    control = set((*node.control_deps, *controls)) - explicit
    index_store = node.execution.attention.cache_kind.text_or("") == CacheStore.INDEX_STORE
    draft = node.role == _Phase.DRAFT.value and node.semantic_kind in _DRAFT_CONSUMERS
    aliases: dict[str, str] = {}
    for dep in deps:
        if dep not in by_id:
            continue
        source = by_id[dep]
        if (dep not in explicit and source.semantic_kind in _CONTROL_FAMILIES
                and not (source.sharding.sequence_parallel.present and source.ports.materialization.text_or("") == ValueOperation.VIEW)):
            control.add(dep)
        if index_store and source.execution.attention.cache_kind.text_or("") == CacheStore.INDEX_SCALE_STORE:
            control.add(dep)
        if draft and source.execution.speculation.draft_vocab_size.present:
            while len(parents := _dependencies(source)) == 1 and parents[0] in by_id:
                parent = by_id[parents[0]]
                if source.semantic_kind == ValueOperation.LOGITS.value:
                    aliases[dep] = parent.op_id
                    control.add(dep)
                    break
                source = parent
    if ((node.stream == _Stream.KDA_BFG and node.semantic_kind in _BFG_CONSUMERS)
            or node.ports.materialization_reason.text_or("") in _BFG_REASONS):
        control.update(set(deps[1:]) - explicit)
    data = []
    for dep in deps:
        if dep in aliases:
            data.append(aliases[dep])
        elif dep not in control:
            data.append(dep)
    ordered = (dep for dep in (*deps, *controls) if dep in control)
    return tuple(dict.fromkeys(data, True)), tuple(dict.fromkeys(ordered, True))


def with_input_ports(node: LogicalOpNode, extra: Sequence[tuple[str, str]]) -> LogicalOpNode:
    if not extra:
        return node
    bindings = list(node.ports.input_bindings.value_or(()))
    for producer, name in extra:
        binding = PortBindingRecord(NodeId(producer), PortName(name))
        if binding not in bindings:
            bindings.append(binding)
    return replace(node, ports=replace(node.ports, input_bindings=Slot.of(tuple(bindings))), input_producers=())


def routing_input_values(
    node: LogicalOpNode, values: _ValuesById, dtype: str, use: RoutingUse,
) -> tuple[LoweringValue, ...]:
    """Bind routing operands by producing port, preserving explicit producer choices."""
    deps, ports = node.data_deps, node.ports
    operands = node.execution.operands.value_or(OperandExecutionDeclaration())
    fields: tuple[tuple[str, tuple[ValuePort, ...], ValuePort], ...]
    if use is RoutingUse.UNPACK:
        weights = next((dep for dep in deps if dep in values and any(v.output == ValuePort.WEIGHTS for v in values[dep])), "")
        fields = (
            (domain_id_text(operands.inverse_index_producer), (ValuePort.INVERSE_INDICES, ValuePort.EXPANDED_ROW_IDX), ValuePort.INVERSE_INDICES),
            (weights, (ValuePort.WEIGHTS,), ValuePort.WEIGHTS),
        )
    else:
        index_role = ValuePort.INDICES if use is RoutingUse.GATHER else ValuePort.EXPERT_IDX
        fields = (
            (domain_id_text(ports.topk_ids_producer), (ValuePort.IDS, ValuePort.EXPERT_IDX, ValuePort.TOPK_IDS), index_role),
            (domain_id_text(operands.activation_scale_producer), (ValuePort.ACTIVATION_SCALES, ValuePort.OUTPUT), ValuePort.SCALE),
        )
    explicit = explicit_producers(node)
    bindings: list[tuple[str, str]] = []
    roles: dict[_ValueUse, ValuePort] = {}
    for producer, outputs, role in fields:
        if producer not in deps:
            continue
        if producer not in values:
            raise ModelingError(f"routing_producer_missing:{node.op_id}:{producer}")
        available = values[producer]
        selected = next((v for v in available if v.output in outputs), None)
        if (selected is None and role in {ValuePort.INDICES, ValuePort.EXPERT_IDX}
                and available and available[0].dtype is DTypeCode.INT32):
            selected = available[0]
        if selected is not None:
            if producer not in explicit:
                bindings.append((producer, str(selected.output)))
            roles[producer, selected.output] = role
    payload = domain_id_text(ports.payload_producer)
    if use is RoutingUse.PACK and not node.execution.moe.moe_init_routing.present and payload in deps and roles:
        keep = {payload, *explicit, *(producer for producer, _ in roles)}
        node = replace(node, data_deps=tuple(dep for dep in deps if dep in keep))
    inputs = producer_input_values_logical(with_input_ports(node, bindings), values, dtype)
    return tuple(
        replace(value, consumer_field=roles[value.producer, value.output].value)
        if (value.producer, value.output) in roles else value
        for value in inputs
    )


def vision_operand(name: str, dtype: str, shape: tuple[int, ...]) -> LoweringValue:
    return typed_value(producer="", dtype=dtype, shape=shape, output=name, source="vision_operand", role="input", consumer_field=name)


def vision_slice_input(node: LogicalOpNode, values: _ValuesById, shape: tuple[int, ...]) -> LoweringValue:
    source, = (values[dep][0] for dep in node.data_deps)
    layout = TensorLayout.contiguous(source.logical_shape)
    if node.ports.vision_slice_start.present:
        row, col = node.ports.vision_slice_start.value
        batch, length, heads, width = shape
        view = layout.narrow(0, row, batch * length).narrow(1, col, heads * width).reshape_view(shape)
        if not view.found:
            raise ModelingError(f"vision_qkv_slice_layout_invalid:{node.op_id}")
        layout = view.value
    else:
        layout = layout.narrow(-1, 0, shape[-1])
    return typed_value(producer=source.producer, dtype=source.dtype, shape=shape, output=source.output,
                       source="vision_operand", layout=layout, role="input", consumer_field="src")


def cached_zero_inputs(node: LogicalOpNode, values: _ValuesById, dtype: str) -> tuple[LoweringValue, LoweringValue]:
    actual = producer_input_values_logical(node, values, dtype)
    if len(actual) != 1 or len(node.logical_inputs) != 2 or len(node.logical_outputs) != 1:
        raise ModelingError(f"cached_zero_concat_operands_invalid:{node.op_id}")
    x, zeros = node.logical_inputs
    if (x.dtype != zeros.dtype or not zeros.shape or not x.shape or x.shape[1:] != zeros.shape[1:]
            or (x.shape[0] + zeros.shape[0], *x.shape[1:]) != node.logical_outputs[0].shape):
        raise ModelingError(f"cached_zero_concat_shape_invalid:{node.op_id}")
    return actual[0], typed_value(producer="", dtype=zeros.dtype.value, shape=zeros.shape,
                                  output=zeros.name, role="input", source="cached_zero_slice")


def _node_input_ports(node: LogicalOpNode) -> tuple[tuple[str, str], ...]:
    if node.ports.input_bindings.present:
        return tuple((entry.producer.value, entry.port.value) for entry in node.ports.input_bindings.value)
    if node.input_producers:
        return tuple((prod, _strip_port_prefix(prod, port)) for _, prod, port in node.input_producers)
    return ()


def _operand_bytes(
    declared: Slot[float | tuple[PortByteCount, ...]], port: _ValueName | None, producer: str = "",
) -> float | None:
    if not declared.present:
        return None
    value = declared.value
    if isinstance(value, (float, int)):
        return value if port is None or port in _PRIMARY_OUTPUTS else None
    for key in (str(port) if port is not None else "", producer):
        for item in value:
            if item.port.value == key:
                return item.bytes
    return None


def _select_named_value(
    dependency: str, requested: _ValueName | None, outputs_by_id: _ValuesById,
) -> LoweringValue | None:
    if dependency not in outputs_by_id or not (available := outputs_by_id[dependency]):
        return None
    if requested is not None:
        exact = next((val for val in available if val.output == requested), None)
        if exact is not None:
            return exact
        return available[0] if requested in _PRIMARY_OUTPUTS else None
    return available[0]


def _producer_name(producer: Slot[NodeId], deps: Sequence[str]) -> str:
    if producer.present and (not deps or producer.value.value in deps):
        return producer.value.value
    return ""


def _active_bank_runs(active_indices: Sequence[int]) -> tuple[tuple[int, int, int], ...]:
    """Partition sorted active bank indices into exact affine ``(start, count, step)`` runs."""
    if not active_indices:
        return ()
    if len(active_indices) == 1:
        return ((active_indices[0], 1, 1),)
    steps = {b - a for a, b in zip(active_indices, active_indices[1:], strict=False)}
    if len(steps) == 1:
        return ((active_indices[0], len(active_indices), next(iter(steps))),)
    runs: list[tuple[int, int, int]] = []
    start = prev = active_indices[0]
    count = 1
    for idx in active_indices[1:]:
        if idx == prev + 1:
            count += 1
        else:
            runs.append((start, count, 1))
            start, count = idx, 1
        prev = idx
    runs.append((start, count, 1))
    return tuple(runs)


def _group_list_input_value_logical(
    node: LogicalOpNode, operands: OperandExecutionDeclaration, group_list_producer: str,
    produced_by_dep: _ValuesById, selected: _SelectValue, add: _AddAccess,
) -> LoweringValue:
    group_list_val = None
    if group_list_producer in produced_by_dep:
        group_list_val = next((val for val in produced_by_dep[group_list_producer]
                               if val.output in _GROUP_LIST_OUTPUTS), None)
    if group_list_val is None:
        group_list_val, _ = selected(group_list_producer)
    if group_list_val is not None and operands.group_list_shape.present and (
        group_list_val.logical_shape != operands.group_list_shape.value
        or group_list_val.dtype != operands.group_list_dtype.value_or(DTypeCode.INT64)
    ):
        raise ModelingError(f"grouped_matrix_bad_group_list:{node.op_id}")
    if group_list_val is None:
        gl_dtype = operands.group_list_dtype.value_or(DTypeCode.INT64)
        gl_shape = operands.group_list_shape.value_or((node.execution.lowering.matrix_weight_bank_groups.value_or(1),))
        group_list_val = typed_value(
            producer=group_list_producer, dtype=gl_dtype, shape=gl_shape, storage_shape=gl_shape,
            output="group_list", role="index", source=f"{node.op_id}:group_list_producer",
            materialized=True, contract="declared_group_list_operand",
        )
    return add(
        group_list_val, role="index", field="group_list",
        shape=group_list_val.logical_shape, dependency=group_list_producer,
        repeats_value=operands.input_repeats.value_or(1),
        explicit_bytes=_operand_bytes(operands.operand_read_bytes, "group_list", group_list_producer),
    )


def _weight_input_values_logical(
    node: LogicalOpNode, operands: OperandExecutionDeclaration, weight_dtype: str, add: _AddAccess,
    *, weight_n: int, weight_k: int,
) -> tuple[LoweringValue, ...]:
    if batch_weight := batched_matrix_weight_shape(node):
        weight = typed_value(producer="", dtype=weight_dtype, shape=batch_weight, output="weight", role="weight",
                             source=f"{node.op_id}:weight_format", contract="parameter_value")
        bound = add(weight, role="weight", field="weight", shape=batch_weight)
        if _Program.TRANSPOSE_QUANT_BATCH_MATMUL.value in node.execution.lowering.native_implementation.value.native_kinds:
            dims = node.quant.weight_scale_shape.value
            scales = typed_value(producer="", dtype=node.quant.weight_scale_format.value, shape=dims,
                                 output="x2_scale", role="scale", source=f"{node.op_id}:x2_scale", contract="parameter_value")
            return bound, add(scales, role="scale", field="x2_scale", shape=dims)
        return (bound,)
    if (node.semantic_kind not in {ValueOperation.GROUPED_GEMM.value, ValueOperation.GROUPED_MOE.value}
            and node.quant.linear_method.text_or("") in {_WeightMethod.W8A16, _WeightMethod.W4A16}):
        matrix = node.execution.matrix.value
        payload = (weight_n, weight_k) if matrix.b_transposed.value_or(True) else (weight_k, weight_n)
        scale_dtype, scale_shape = node.quant.weight_scale_format.value, node.quant.weight_scale_shape.value
        metadata = ("antiquant_scale", "antiquant_offset") if node.quant.int8_weight_metadata.value == _WeightMetadata.SCALE_OFFSET.value else ("antiquant_scale",)
        params = (("weight", weight_dtype, payload), *((name, scale_dtype, scale_shape) for name in metadata))
        return tuple(
            add(
                typed_value(producer="", dtype=dtype, shape=shape, output=name, role="weight",
                            source=f"{node.op_id}:{name}", contract="parameter_value"),
                role="weight", field=name, shape=shape, repeats_value=operands.input_repeats.value_or(1),
                explicit_bytes=_operand_bytes(operands.operand_read_bytes, name),
            ) for name, dtype, shape in params
        )
    sharding = node.sharding
    col_span = sharding.ep_alltoall_column_span
    col_start, full_n = 0, weight_n
    has_col_split = col_span.present
    if has_col_split:
        col_start = col_span.value.start
        full_n = max(col_span.value.stop, weight_n)
    bank_elems, full_bank_elems = weight_n * weight_k, full_n * weight_k
    pack = node.quant.packed_weight_bytes
    total_write_bytes = next(iter(operands.weight_bytes.entries), next(iter(pack.entries), None))
    total_explicit = _operand_bytes(operands.operand_read_bytes, "weight")
    weight_repeats = operands.input_repeats.value_or(1)
    expected_weight_elements = None
    storage_shape: tuple[int, ...] = (full_n, weight_k)
    lowering = node.execution.lowering
    bank_groups = lowering.matrix_weight_bank_groups.value_or(0)
    shape: tuple[int, ...]
    if node.semantic_kind == ValueOperation.GROUPED_GEMM.value and bank_groups != 1:
        matrix = node.execution.matrix.value_or(MatrixExecutionDeclaration())
        group_rows = matrix.rows_by_expert.value_or(lowering.matrix_group_rows)
        expected = node.execution.moe.expected_active_experts
        active_groups = next(iter(expected.entries), next(iter(lowering.matrix_groups.entries), None))
        if group_rows and sharding.ep_alltoall_segment_expert_bank_rows.present:
            active_groups = sum(rows > 0 for rows in group_rows)
        if active_groups is not None:
            if not has_col_split:
                active_groups *= sharding.ep_alltoall_weight_scale.value_or(1.0)
            group_dim = int(math.ceil(active_groups)) if active_groups > 0 else 0
            shape = (group_dim, weight_n, weight_k)
            if active_groups != group_dim:
                expected_weight_elements = active_groups * bank_elems
            active_indices = [idx for idx, rows in enumerate(group_rows) if rows > 0]
            storage_shape = (max(bank_groups, group_dim, len(group_rows)), full_n, weight_k)
            if active_indices and len(active_indices) == group_dim:
                runs = _active_bank_runs(active_indices)
                results: list[LoweringValue] = []
                for run_idx, (start, count, step) in enumerate(runs):
                    run_shape = (count, weight_n, weight_k)
                    share = float(count) / float(group_dim)
                    out_name = "weight" if len(runs) == 1 else f"weight_slice{run_idx}"
                    weight = typed_value(
                        producer="", dtype=weight_dtype, shape=run_shape, storage_shape=storage_shape,
                        strides=(step * full_bank_elems, weight_k, 1), offset=start * full_bank_elems + col_start * weight_k,
                        output=out_name, role="weight", source=f"{node.op_id}:weight_format", materialized=True,
                        write_bytes=total_write_bytes * share if total_write_bytes is not None else None,
                        contract="parameter_value",
                    )
                    results.append(add(
                        weight, role="weight", field=out_name, shape=run_shape, dependency="",
                        repeats_value=weight_repeats,
                        explicit_bytes=total_explicit * share if total_explicit is not None else None,
                        expected_elements=expected_weight_elements * share if expected_weight_elements is not None else None,
                    ))
                return tuple(results)
        else:
            shape = (weight_n, weight_k)
    else:
        shape = (weight_n, weight_k)
    weight = typed_value(
        producer="", dtype=weight_dtype, shape=shape, storage_shape=storage_shape,
        strides=(full_bank_elems, weight_k, 1) if len(shape) == 3 and has_col_split else None,
        offset=col_start * weight_k, output="weight", role="weight",
        source=f"{node.op_id}:weight_format", materialized=True, write_bytes=total_write_bytes, contract="parameter_value",
    )
    return (add(
        weight, role="weight", field="weight", shape=shape, dependency="", repeats_value=weight_repeats,
        explicit_bytes=total_explicit, expected_elements=expected_weight_elements,
    ),)


def _phase_sibling_activations_logical(
    node: LogicalOpNode, deps: Sequence[str], logical: tuple[int, ...], storage: tuple[int, ...], selected: _SelectValue,
) -> _JoinedValues:
    if len(deps) <= 1 or not logical:
        return {}
    groups: dict[tuple[str, ...], list[str]] = {}
    for dep in dict.fromkeys(deps, True):
        if match := _PHASE_DEP.fullmatch(dep):
            s1, e1 = match.span(1)
            s2, e2 = match.span(2)
            groups.setdefault((dep[s1:e1], dep[s2:e2]), []).append(dep)
    if node.role == _Phase.MIXED.value and domain_id_text(node.execution.matrix.value_or(MatrixExecutionDeclaration()).quant_category) == _Projection.MLA_OUTPUT:
        groups[("mla_output",)] = list(dict.fromkeys(deps, True))
    result: _JoinedValues = {}
    for group in groups.values():
        if len(group) <= 1:
            continue
        sources = tuple(val for dep in group if (val := selected(dep)[0]) is not None and val.logical_shape)
        if len(sources) != len(group):
            continue
        primary = sources[0]
        dtype, quant, trailing = primary.dtype, primary.quant, primary.logical_shape[1:]
        if any(v.dtype != dtype or v.quant != quant or v.logical_shape[1:] != trailing for v in sources):
            continue
        width = math.prod(trailing)
        shape, physical = logical, storage
        if len(logical) == 1 and trailing and width and storage[0] % width == 0:
            shape, physical = _row_shape_logical(node, (storage[0] // width, width))
        rows = sum(val.logical_shape[0] for val in sources)
        if rows != shape[0] or rows != node.execution.token_work.expected_rows.value_or(rows) or math.prod(shape[1:]) != width:
            continue
        activation = typed_value(
            producer="", dtype=dtype, quant=quant, shape=shape, storage_shape=physical,
            output="activation", role="activation", source=f"{node.op_id}:phase_sibling_concat", materialized=False,
        )
        activation = replace(activation, value_id=f"{node.op_id}.activation.{group[0]}")
        for dep, val in zip(group, sources, strict=True):
            result[dep] = (val, activation)
    return result


def _join_activation_parts_logical(
    node: LogicalOpNode, deps: Sequence[str], logical: tuple[int, ...], storage: tuple[int, ...],
    axis: int, selected: _SelectValue,
) -> _JoinedValues:
    sources = tuple(val for dep in deps if (val := selected(dep)[0]) is not None)
    if not sources or len(sources) != len(deps):
        raise ModelingError(f"activation_part_source_missing:{node.op_id}")
    dtype, quant = sources[0].dtype, sources[0].quant
    rows, heads, width = logical
    if (any(val.dtype != dtype or val.quant != quant
            or (val.logical_shape[:axis] + val.logical_shape[axis + 1:]) != (heads, width)
            for val in sources)
            or sum(val.logical_shape[axis] for val in sources) != rows):
        raise ModelingError(f"activation_part_geometry_mismatch:{node.op_id}")
    if len(storage) == 2:
        row_width = storage[-1]
        if row_width not in (width, heads * width) or row_width <= 0:
            raise ModelingError(f"activation_part_geometry_mismatch:{node.op_id}")
        logical = (rows * heads * width // row_width, row_width)
    joined = typed_value(
        producer="", dtype=dtype, quant=quant, shape=logical, storage_shape=storage,
        output="activation", role="activation", source=f"{node.op_id}:phase_sibling_concat", materialized=False,
    )
    joined = replace(joined, value_id=f"{node.op_id}.activation.{deps[0]}")
    return {dep: (val, joined) for dep, val in zip(deps, sources, strict=True)}


def _matmul_input_values_logical(
    node: LogicalOpNode, operands: OperandExecutionDeclaration, source_dtype: str | None,
    produced_by_dep: _ValuesById, ports_by_dep: _PortsByDep, selected: _SelectValue, add: _AddAccess,
    *, local_shape: tuple[int, ...],
) -> tuple[LoweringValue, ...]:
    # Batch axes contribute to the activation rows. The final two axes are N and K.
    m, n, k = math.prod(local_shape[:-2]), local_shape[-2], local_shape[-1]
    rows = node.execution.token_work.expected_rows
    expected_rows = rows.value_or(m)
    shape_rows = int(math.ceil(expected_rows)) if expected_rows > 0 else 0
    group_list_producer = _producer_name(operands.group_list_producer, node.data_deps)
    activation_deps = tuple(dep for dep in node.data_deps if dep != group_list_producer) or node.data_deps
    payload_producer = _producer_name(node.ports.payload_producer, node.data_deps)
    scale_producer = _producer_name(operands.activation_scale_producer, node.data_deps)
    payload_output = node.ports.source_output.value.value if node.ports.source_output.present else ""
    scale_output = "activation_scales" if scale_producer else ""
    repeats, explicit = operands.input_repeats.value_or(1), operands.operand_read_bytes
    if not scale_producer:
        for dep in activation_deps:
            for port_out in ports_by_dep[dep]:
                if port_out in _SCALE_OUTPUTS:
                    scale_producer, scale_output = dep, port_out
                    break
            if scale_producer:
                break
    if payload_producer:
        dependency = payload_producer
    else:
        non_scale_deps = tuple(d for d in activation_deps if d != scale_producer) if scale_producer else activation_deps
        candidates = non_scale_deps or activation_deps
        port_dep = next(
            (d for d in activation_deps if any(p not in _SCALE_OUTPUTS and p != ValuePort.GROUP_LIST for p in ports_by_dep[d])),
            "",
        )
        if node.semantic_kind in _GROUPED_MATRICES:
            for dep in candidates:
                val, out = selected(dep)
                if val is None or out in _ROUTING_OUTPUTS:
                    continue
                sh = val.logical_shape
                if len(sh) >= 2 and sh[-2 if operands.is_a_trans.value_or(False) else -1] == k:
                    port_dep = dep
                    break
        dependency = port_dep or (candidates[0] if candidates else "")
    primary_output: _ValueName | None
    if dependency and payload_output:
        primary = _select_named_value(dependency, payload_output, produced_by_dep)
        primary_output = payload_output if primary is not None else None
        if primary is None:
            primary, primary_output = selected(dependency)
    elif dependency:
        primary, primary_output = selected(dependency)
    else:
        primary, primary_output = (None, None)
    logical, storage = _row_shape_logical(node, (shape_rows, k))
    expected_elements = expected_rows * k if rows.present and expected_rows != shape_rows else None
    if primary is None:
        activation_dtype = str(
            (source_dtype if dependency not in produced_by_dep or not produced_by_dep[dependency] else "")
            or node.quant.input_format.text_or("")
            or (node.quant.activation_format.value.value if node.quant.activation_format.present else "")
        )
        if not activation_dtype:
            return ()
        primary = typed_value(
            producer=dependency, dtype=activation_dtype, shape=logical, storage_shape=storage,
            output="activation", role="activation", source=f"{node.op_id}:activation_format",
            materialized=True, contract="declared_operand_value",
        )
        primary_output = "activation"
    explicit_primary = _operand_bytes(explicit, primary_output, dependency)
    joined = None
    if operands.activation_concat_shape.present:
        deps = activation_deps[:operands.activation_concat_inputs.value_or(len(activation_deps))]
        _, joined = _join_activation_parts_logical(node, deps, operands.activation_concat_shape.value, storage, 0, selected)[dependency]
    elif operands.activation_concat_axis.present:
        view = node.ports.native_tensor_view
        if not view.present or not view.value.shape.present:
            raise ModelingError("activation_concat_requires_native_tensor_shape")
        logical, physical = _row_shape_logical(node, view.value.shape.value)
        _, joined = _join_activation_parts_logical(node, activation_deps, logical, physical, operands.activation_concat_axis.value, selected)[dependency]
    elif not payload_producer and (
        _PHASE_DEP.fullmatch(dependency)
        or (node.role == _Phase.MIXED.value and domain_id_text(node.execution.matrix.value_or(MatrixExecutionDeclaration()).quant_category) == _Projection.MLA_OUTPUT)
    ):
        phase_inputs = _phase_sibling_activations_logical(node, activation_deps, logical, storage, selected)
        if dependency in phase_inputs:
            joined = phase_inputs[dependency][1]
    values = [add(
        joined or primary, role="activation", field=primary_output if primary_output is not None else "activation", shape=logical,
        dependency="" if joined else dependency, repeats_value=repeats, explicit_bytes=explicit_primary,
        expected_elements=expected_elements,
    )]
    values[0] = project_matmul_input_view_logical(node, values[0], storage)
    seen_outputs = {primary_output}
    if dependency in ports_by_dep:
        for out in ports_by_dep[dependency]:
            if out in _PRIMARY_OUTPUTS or out in _GROUP_LIST_OUTPUTS or out in seen_outputs:
                continue
            seen_outputs.add(out)
            val = _select_named_value(dependency, out, produced_by_dep)
            if val is not None:
                values.append(add(
                    val, role="input", field=out or "input", shape=val.logical_shape,
                    dependency=dependency, repeats_value=repeats, explicit_bytes=_operand_bytes(explicit, out),
                ))
    scale_dep = scale_producer or dependency
    if scale_output:
        scale = _select_named_value(scale_dep, scale_output, produced_by_dep)
    else:
        scale = None
        if scale_dep in produced_by_dep:
            scale = next((v for v in produced_by_dep[scale_dep] if v.output == ValuePort.ACTIVATION_SCALES), None)
        if scale is None and scale_producer and scale_producer != dependency:
            scale, _ = selected(scale_producer)
    if scale is None and node.quant.activation_scale_format.present:
        s_shape = node.quant.activation_scale_shape.value_or(())
        scale = typed_value(
            producer=scale_dep, dtype=node.quant.activation_scale_format.value, shape=s_shape,
            storage_shape=_row_shape_logical(node, s_shape)[1], output="activation_scales", role="scale",
            source=f"{node.op_id}:activation_scale_format", materialized=True,
            write_bytes=next(iter(node.quant.activation_scale_bytes.entries), None), contract="declared_scale_operand",
        )
    if scale is not None and not (scale_dep == dependency and (scale_output or "activation_scales") in seen_outputs):
        values.append(add(
            scale, role="scale", field="activation_scales", shape=scale.logical_shape,
            dependency=scale_dep, repeats_value=repeats,
            explicit_bytes=_operand_bytes(explicit, "activation_scales", scale_dep),
        ))
    if group_list_producer:
        values.append(_group_list_input_value_logical(node, operands, group_list_producer, produced_by_dep, selected, add))
    weight_dtype = node.quant.weight_format.text_or("") or (node.quant.weight_dtype.value.value if node.quant.weight_dtype.present else "")
    if weight_dtype:
        values.extend(_weight_input_values_logical(
            node, operands, weight_dtype, add, weight_n=n, weight_k=k,
        ))
    return tuple(values)


def producer_input_values_logical(
    node: LogicalOpNode, outputs_by_id: _ValuesById | None = None, source_dtype: str | None = None,
) -> tuple[LoweringValue, ...]:
    """Resolve every consumer operand on ``LogicalOpNode`` by value identity."""
    operands = node.execution.operands.value_or(OperandExecutionDeclaration())
    local_shape = _node_local_shape(node)
    is_matmul = node.execution.lowering.program_kind.text_or("") == _Program.MATMUL and len(local_shape) >= 3
    if not node.data_deps and not (is_matmul and (source_dtype or node.quant.input_format.present)):
        return ()
    produced_by_dep = outputs_by_id or {}
    ports_by_dep: dict[str, list[str]] = {}
    for producer, port_name in _node_input_ports(node):
        ports_by_dep.setdefault(producer, []).append(port_name)
    if not is_matmul and node.ports.source_output.present and node.data_deps:
        ports_by_dep.setdefault(node.data_deps[0], [node.ports.source_output.value.value])
    for dep in node.data_deps:
        ports_by_dep.setdefault(dep, [])
    repeats, explicit = operands.input_repeats.value_or(1), operands.operand_read_bytes

    def selected(dep: str) -> _SelectedValue:
        if dep not in produced_by_dep or not (available := produced_by_dep[dep]):
            return None, None
        if dep not in ports_by_dep:
            return available[0], available[0].output
        dep_ports = ports_by_dep[dep]
        req = next((out for out in dep_ports if out not in _SCALE_OUTPUTS), None)
        if req and (val := _select_named_value(dep, req, produced_by_dep)) is not None:
            return val, req
        for out in dep_ports:
            if (val := _select_named_value(dep, out, produced_by_dep)) is not None:
                return val, out
        return available[0], available[0].output

    def add(
        value: LoweringValue, *, role: LoweringRole, field: _ValueName, shape: Sequence[int] | None = None,
        dependency: str = "", repeats_value: int = 1, explicit_bytes: float | None = None,
        expected_elements: float | None = None,
    ) -> LoweringValue:
        access = tuple(shape) if shape else value.logical_shape
        elements = math.prod(access) if access else 0
        base = (elements if expected_elements is None else expected_elements) * dtype_bytes(value.dtype)
        explicit = explicit_bytes is not None
        return replace(
            value, role=role, consumer=node.op_id, consumer_field=str(field), producer=dependency or value.producer,
            access_shape=Slot.of(access), read_elements=elements, repeats=repeats_value, base_read_bytes=base,
            contract="explicit_operand_access" if explicit else "declared_operand_geometry",
            read_bytes=Slot.of(explicit_bytes if explicit_bytes is not None else base * repeats_value),
        )

    if is_matmul:
        return _matmul_input_values_logical(
            node, operands, source_dtype, produced_by_dep, ports_by_dep, selected, add,
            local_shape=local_shape,
        )
    logical, storage = _row_shape_logical(node, local_shape)
    phase_inputs = _phase_sibling_activations_logical(node, node.data_deps, logical, storage, selected)
    if operands.activation_concat_shape.present:
        deps = node.data_deps[:operands.activation_concat_inputs.value_or(len(node.data_deps))]
        phase_inputs.update(_join_activation_parts_logical(node, deps, operands.activation_concat_shape.value, local_shape, 0, selected))
    values: list[LoweringValue] = []
    seen: set[tuple[str, _ValueName | None, str]] = set()
    node_dtype = _node_dtype(node)
    for dep in node.data_deps:
        selected_entries: list[tuple[LoweringValue, _ValueName | None]] = []
        for port in ports_by_dep[dep]:
            if (val := _select_named_value(dep, port, produced_by_dep)) is not None:
                selected_entries.append((val, port))
        if not selected_entries:
            primary, out = selected(dep)
            if primary is not None:
                selected_entries.append((primary, out))
        for val, out in selected_entries:
            is_joined = dep in phase_inputs and val is phase_inputs[dep][0]
            if is_joined:
                val = phase_inputs[dep][1]
                key: tuple[str, _ValueName | None, str] = ("", "activation", val.value_id)
            else:
                key = (dep, out, val.value_id)
            if key in seen:
                continue
            seen.add(key)
            field = "ep_send_counts" if node.semantic_kind == ValueOperation.MC2_PROTOCOL.value and out == ValuePort.EP_RECV_COUNTS else out
            values.append(add(
                val, role="input", field=field if field is not None else "input", shape=val.logical_shape,
                dependency="" if is_joined else dep, repeats_value=repeats,
                explicit_bytes=_operand_bytes(explicit, out, dep),
            ))
        if selected_entries:
            continue
        act_dtype = str((source_dtype if dep not in produced_by_dep and source_dtype else "") or node.quant.input_format.text_or("") or node_dtype or "")
        if not act_dtype:
            continue
        declared_val = typed_value(
            producer=dep, dtype=act_dtype, shape=logical, storage_shape=storage, output="activation",
            role="activation", source=f"{node.op_id}:input_format", materialized=True, contract="declared_operand_value",
        )
        values.append(add(
            declared_val, role="input", field="activation", shape=logical, dependency=dep,
            repeats_value=repeats, explicit_bytes=_operand_bytes(explicit, None, dep),
        ))
    return project_consumer_input_views_logical(node, tuple(values), storage)


def _node_producer_ports(node: LogicalOpNode) -> tuple[tuple[str, str | None], ...]:
    ports = node.ports
    out: list[tuple[str, str | None]] = []
    if ports.activation_producer.entries:
        out.append((ports.activation_producer.entries[0].value, None))
    if ports.payload_producer.entries:
        out.append((ports.payload_producer.entries[0].value, None))
    if ports.topk_ids_producer.entries:
        out.append((ports.topk_ids_producer.entries[0].value, "topk_ids"))
    if node.execution.operands.entries:
        operands = node.execution.operands.entries[0]
        if operands.activation_scale_producer.entries:
            out.append((operands.activation_scale_producer.entries[0].value, "activation_scales"))
        if operands.inverse_index_producer.entries:
            out.append((operands.inverse_index_producer.entries[0].value, "inverse_index"))
        if operands.group_list_producer.entries:
            out.append((operands.group_list_producer.entries[0].value, "group_list"))
    return tuple(out)


def _node_producer_refs(node: LogicalOpNode) -> set[str]:
    refs = set(node.data_deps)
    for producer, _ in _node_input_ports(node):
        refs.add(producer)
    for producer, _ in _node_producer_ports(node):
        refs.add(producer)
    return refs


def consumer_index_logical(nodes: Iterable[LogicalOpNode]) -> _LogicalConsumerIndex:
    """Index candidate consumers by producer op_id in single-pass topological order."""
    seq = tuple(nodes)
    by_id: dict[str, LogicalOpNode] = {}
    by_producer: dict[str, list[tuple[int, LogicalOpNode]]] = {}
    for index, node in enumerate(seq):
        by_id[node.op_id] = node
        item = (index, node)
        for producer in _node_producer_refs(node):
            by_producer.setdefault(producer, []).append(item)
    return by_id, by_producer


def consumer_value_uses_logical(
    node: LogicalOpNode, member_ids: Iterable[str], values_by_id: _ValuesById,
) -> tuple[_ValueUse, ...]:
    """Resolve the exact ``(member, output)`` values a ``LogicalOpNode`` reader uses."""
    member_set = frozenset(member_ids)
    if not member_set:
        return ()
    ports = _node_input_ports(node)
    producers = _node_producer_ports(node)
    has_dep_hit = any(dep in member_set for dep in node.data_deps)
    if not (has_dep_hit or any(producer in member_set for producer, _ in (*ports, *producers))):
        return ()
    uses: list[_ValueUse] = []

    def add(member: str | None, requested: _ValueName | None, *, allow_primary: bool = True) -> None:
        if member is None or member not in member_set or member not in values_by_id:
            return
        produced = values_by_id[member]
        available = {val.output for val in produced}
        if requested is not None and requested in available:
            output = requested
        elif (allow_primary or requested is None or requested in _PRIMARY_OUTPUTS) and produced:
            output = produced[0].output
        else:
            return
        if output == "":
            return
        pair = (member, output)
        if pair not in uses:
            uses.append(pair)

    for producer, port in ports:
        add(producer, port, allow_primary=False)
    for producer, output in producers:
        add(producer, output, allow_primary=output is None)
    if has_dep_hit:
        for dep in node.data_deps:
            if dep in member_set and not any(member == dep for member, _ in uses):
                add(dep, None)
    return tuple(uses)
