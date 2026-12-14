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
from typing import TYPE_CHECKING, Protocol, TypeAlias

from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, domain_id_text
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_extended_contracts import (
    MatrixExecutionDeclaration,
    OperandExecutionDeclaration,
    PortByteCount,
)
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.values.typed import (
    LoweringValue,
    _node_dtype,
    _node_local_shape,
    _row_shape_logical,
    _strip_port_prefix,
    batched_matrix_weight_shape,
    project_consumer_input_views_logical,
    project_matmul_input_view_logical,
    typed_value,
)
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes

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
            self, value: LoweringValue, *, role: str, field: _ValueName,
            shape: Sequence[int] | None = None, dependency: str = "",
            repeats_value: int = 1, explicit_bytes: float | None = None,
            expected_elements: float | None = None,
        ) -> LoweringValue: ...

_PHASE_DEP = re.compile(r"(.+)\.phase[0-9]+\.(.+)")
_LAST_ENTRY = -1
_FIRST_SLOT = 0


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
        return value if port in {None, "activation", "payload", "output"} else None
    for key in (str(port) if port is not None else "", producer):
        for item in value:
            if item.port.value == key:
                return item.bytes
    return None


def _access_bytes(
    value: LoweringValue, *, shape: Sequence[int] | None = None, repeats: int = 1,
    explicit: float | None = None, expected_elements: float | None = None,
    contract: str = "declared_operand_geometry",
) -> LoweringValue:
    shape = tuple(shape or value.get("logical_shape") or value.get("shape") or ())
    dtype = value.get("dtype")
    elements = int(math.prod(shape)) if shape else 0
    effective_elements = elements if expected_elements is None else expected_elements
    try:
        base_read: float | None = float(effective_elements * dtype_bytes(str(dtype)))
    except (KeyError, ValueError):
        base_read = None
    if explicit is not None:
        read_bytes: float | None = explicit
        contract = "explicit_operand_access"
    else:
        read_bytes = base_read
    result = value.copy()
    result.update({
        "access_shape": list(shape), "read_elements": elements, "repeats": repeats,
        "base_read_bytes": base_read, "contract": contract,
    })
    if read_bytes is not None:
        result["read_bytes"] = read_bytes if explicit is not None else read_bytes * repeats
    return result


def _select_named_value(
    dependency: str, requested: _ValueName | None, outputs_by_id: _ValuesById | None,
) -> LoweringValue | None:
    available = list((outputs_by_id or {}).get(dependency) or ())
    if not available:
        return None
    if requested:
        exact = next((val for val in available if val.get("output") == requested), None)
        if exact is not None:
            return exact
        return available[0] if requested in {"payload", "output", "activation"} else None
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
    candidates = produced_by_dep.get(group_list_producer) or ()
    group_list_val = next((val for val in candidates
                           if val["output"] in {"group_list", "expert_tokens_count", "expert_token_nums"}), None)
    if group_list_val is None:
        group_list_val, _ = selected(group_list_producer)
    if group_list_val is not None and operands.group_list_shape.present and (
        tuple(group_list_val["logical_shape"]) != operands.group_list_shape.value
        or group_list_val["dtype"] != operands.group_list_dtype.value_or(DTypeCode.INT64)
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
        shape=tuple(group_list_val.get("logical_shape") or ()), dependency=group_list_producer,
        repeats_value=operands.input_repeats.value_or(1),
        explicit_bytes=_operand_bytes(operands.operand_read_bytes, "group_list", group_list_producer),
    )


def _weight_input_values_logical(
    node: LogicalOpNode, operands: OperandExecutionDeclaration, weight_dtype: str, add: _AddAccess,
    *, local_shape: tuple[int, ...], semantic_shape: tuple[int, ...],
) -> tuple[LoweringValue, ...]:
    weight_n, weight_k = local_shape[1], local_shape[2]
    if batch_weight := batched_matrix_weight_shape(node):
        weight = typed_value(producer="", dtype=weight_dtype, shape=batch_weight, output="weight", role="weight",
                             source=f"{node.op_id}:weight_format", contract="parameter_value")
        bound = add(weight, role="weight", field="weight", shape=batch_weight)
        if "TransposeQuantBatchMatMul" in node.execution.lowering.native_implementation.value.native_kinds:
            dims = node.quant.weight_scale_shape.value
            scales = typed_value(producer="", dtype=node.quant.weight_scale_format.value, shape=dims,
                                 output="x2_scale", role="scale", source=f"{node.op_id}:x2_scale", contract="parameter_value")
            return bound, add(scales, role="scale", field="x2_scale", shape=dims)
        return (bound,)
    if node.semantic_kind not in {"grouped_gemm", "grouped_moe"} and node.quant.linear_method.text_or("") in {"w8a16", "w4a16"}:
        matrix = node.execution.matrix.value
        payload = (weight_n, weight_k) if matrix.b_transposed.value_or(True) else (weight_k, weight_n)
        scale_dtype, scale_shape = node.quant.weight_scale_format.value, node.quant.weight_scale_shape.value
        metadata = ("antiquant_scale", "antiquant_offset") if node.quant.int8_weight_metadata.value == "scale_offset" else ("antiquant_scale",)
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
        sem_n = semantic_shape[1] if len(semantic_shape) > 1 else weight_n
        full_n = max(col_span.value.stop, sem_n, weight_n)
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
    if node.semantic_kind == "grouped_gemm" and bank_groups != 1:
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
                        producer="", dtype=str(weight_dtype), shape=run_shape, storage_shape=storage_shape,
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
        producer="", dtype=str(weight_dtype), shape=shape, storage_shape=storage_shape,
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
    if node.role == "mixed" and domain_id_text(node.execution.matrix.value_or(MatrixExecutionDeclaration()).quant_category) == "mla.o":
        groups[("mla_output",)] = list(dict.fromkeys(deps, True))
    result: _JoinedValues = {}
    for group in groups.values():
        if len(group) <= 1:
            continue
        sources = tuple(val for dep in group if (val := selected(dep)[0]) is not None and val["logical_shape"])
        if len(sources) != len(group):
            continue
        primary = sources[0]
        dtype, quant, trailing = primary["dtype"], primary["quant"], primary["logical_shape"][1:]
        if any(v["dtype"] != dtype or v["quant"] != quant or v["logical_shape"][1:] != trailing for v in sources):
            continue
        width = math.prod(trailing)
        shape, physical = logical, storage
        if len(logical) == 1 and trailing and width and storage[0] % width == 0:
            shape, physical = _row_shape_logical(node, (storage[0] // width, width))
        rows = sum(val["logical_shape"][0] for val in sources)
        if rows != shape[0] or rows != node.execution.token_work.expected_rows.value_or(rows) or math.prod(shape[1:]) != width:
            continue
        activation = typed_value(
            producer="", dtype=dtype, quant=quant, shape=shape, storage_shape=physical,
            output="activation", role="activation", source=f"{node.op_id}:phase_sibling_concat", materialized=False,
        )
        activation["value_id"] = f"{node.op_id}.activation.{group[0]}"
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
    dtype, quant = sources[0]["dtype"], sources[0]["quant"]
    rows, heads, width = logical
    if (any(val["dtype"] != dtype or val["quant"] != quant
            or (tuple(val["logical_shape"][:axis]) + tuple(val["logical_shape"][axis + 1:])) != (heads, width)
            for val in sources)
            or sum(val["logical_shape"][axis] for val in sources) != rows):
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
    joined["value_id"] = f"{node.op_id}.activation.{deps[0]}"
    return {dep: (val, joined) for dep, val in zip(deps, sources, strict=True)}


def _matmul_input_values_logical(
    node: LogicalOpNode, operands: OperandExecutionDeclaration, source_dtype: str | None,
    produced_by_dep: _ValuesById, ports_by_dep: _PortsByDep, selected: _SelectValue, add: _AddAccess,
    *, local_shape: tuple[int, ...], semantic_shape: tuple[int, ...],
) -> tuple[LoweringValue, ...]:
    m, _, k = local_shape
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
            for port_out in ports_by_dep.get(dep) or ():
                if port_out in {"activation_scales", "scale"}:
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
            (d for d in activation_deps if any(p not in {"activation_scales", "scale", "group_list"} for p in (ports_by_dep.get(d) or ()))),
            "",
        )
        if node.semantic_kind in {"grouped_gemm", "grouped_moe"}:
            for dep in candidates:
                val, out = selected(dep)
                if val is None or out in {"weights", "probs", "ids", "expert_idx", "inverse_indices", "group_list"}:
                    continue
                sh = val["logical_shape"]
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
            (source_dtype if not produced_by_dep.get(dependency) and source_dtype else "")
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
        or (node.role == "mixed" and domain_id_text(node.execution.matrix.value_or(MatrixExecutionDeclaration()).quant_category) == "mla.o")
    ):
        phase_inputs = _phase_sibling_activations_logical(node, activation_deps, logical, storage, selected)
        matched = phase_inputs.get(dependency)
        joined = matched[1] if matched is not None else None
    values = [add(
        joined or primary, role="activation", field=primary_output or "activation", shape=logical,
        dependency="" if joined else dependency, repeats_value=repeats, explicit_bytes=explicit_primary,
        expected_elements=expected_elements,
    )]
    project_matmul_input_view_logical(node, values[0], storage)
    seen_outputs = {primary_output}
    for out in ports_by_dep.get(dependency) or ():
        if out in {"payload", "output", "activation", "expert_tokens_count", "expert_token_nums", "group_list", None} or out in seen_outputs:
            continue
        seen_outputs.add(out)
        val = _select_named_value(dependency, out, produced_by_dep)
        if val is not None:
            values.append(add(
                val, role="input", field=out or "input", shape=tuple(val.get("logical_shape") or ()),
                dependency=dependency, repeats_value=repeats, explicit_bytes=_operand_bytes(explicit, out),
            ))
    scale_dep = scale_producer or dependency
    if scale_output:
        scale = _select_named_value(scale_dep, scale_output, produced_by_dep)
    else:
        scale = next((v for v in (produced_by_dep.get(scale_dep) or ()) if v.get("output") == "activation_scales"), None)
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
            scale, role="scale", field="activation_scales", shape=tuple(scale.get("logical_shape") or ()),
            dependency=scale_dep, repeats_value=repeats,
            explicit_bytes=_operand_bytes(explicit, "activation_scales", scale_dep),
        ))
    if group_list_producer:
        values.append(_group_list_input_value_logical(node, operands, group_list_producer, produced_by_dep, selected, add))
    weight_dtype = node.quant.weight_format.text_or("") or (node.quant.weight_dtype.value.value if node.quant.weight_dtype.present else "")
    if weight_dtype:
        values.extend(_weight_input_values_logical(
            node, operands, weight_dtype, add, local_shape=local_shape, semantic_shape=semantic_shape,
        ))
    return tuple(values)


def producer_input_values_logical(
    node: LogicalOpNode, outputs_by_id: _ValuesById | None = None, source_dtype: str | None = None,
) -> tuple[LoweringValue, ...]:
    """Resolve every consumer operand on ``LogicalOpNode`` by value identity."""
    operands = node.execution.operands.value_or(OperandExecutionDeclaration())
    local_shape = _node_local_shape(node)
    semantic_shape = local_shape
    is_matmul = node.execution.lowering.program_kind.text_or("") == "matmul" and len(local_shape) >= 3
    if not node.data_deps and not (is_matmul and (source_dtype or node.quant.input_format.present)):
        return ()
    produced_by_dep = outputs_by_id or {}
    ports_by_dep: dict[str, list[str]] = {}
    for producer, port_name in _node_input_ports(node):
        ports_by_dep.setdefault(producer, []).append(port_name)
    if not is_matmul and node.ports.source_output.present and node.data_deps:
        ports_by_dep.setdefault(node.data_deps[0], [node.ports.source_output.value.value])
    repeats, explicit = operands.input_repeats.value_or(1), operands.operand_read_bytes

    def selected(dep: str) -> _SelectedValue:
        available = list(produced_by_dep.get(dep) or ())
        dep_ports = ports_by_dep.get(dep) or ()
        req = next((out for out in dep_ports if out not in {"activation_scales", "scale"}), None)
        if req and (val := _select_named_value(dep, req, produced_by_dep)) is not None:
            return val, req
        for out in dep_ports:
            if (val := _select_named_value(dep, out, produced_by_dep)) is not None:
                return val, out
        return (available[0], available[0].get("output")) if available else (None, None)

    def add(
        value: LoweringValue, *, role: str, field: _ValueName, shape: Sequence[int] | None = None,
        dependency: str = "", repeats_value: int = 1, explicit_bytes: float | None = None,
        expected_elements: float | None = None,
    ) -> LoweringValue:
        out = _access_bytes(value, shape=shape, repeats=repeats_value, explicit=explicit_bytes, expected_elements=expected_elements)
        prod_name = out.get("producer")
        out.update({"role": role, "consumer": node.op_id, "consumer_field": field, "producer": dependency or ("" if prod_name is None else prod_name)})
        return out

    if is_matmul:
        return _matmul_input_values_logical(
            node, operands, source_dtype, produced_by_dep, ports_by_dep, selected, add,
            local_shape=local_shape, semantic_shape=semantic_shape,
        )
    logical, storage = _row_shape_logical(node, local_shape)
    phase_inputs = _phase_sibling_activations_logical(node, node.data_deps, logical, storage, selected)
    if operands.activation_concat_shape.present:
        deps = node.data_deps[:operands.activation_concat_inputs.value_or(len(node.data_deps))]
        phase_inputs.update(_join_activation_parts_logical(node, deps, operands.activation_concat_shape.value, local_shape, 0, selected))
    values: list[LoweringValue] = []
    seen: set[tuple[str, _ValueName | None, str | None]] = set()
    node_dtype = _node_dtype(node)
    for dep in node.data_deps:
        selected_entries: list[tuple[LoweringValue, _ValueName | None]] = []
        for port in ports_by_dep.get(dep) or ():
            if (val := _select_named_value(dep, port, produced_by_dep)) is not None:
                selected_entries.append((val, port))
        if not selected_entries:
            primary, out = selected(dep)
            if primary is not None:
                selected_entries.append((primary, out))
        for val, out in selected_entries:
            joined = phase_inputs.get(dep)
            is_joined = joined is not None and val is joined[0]
            if is_joined and joined is not None:
                val = joined[1]
                key: tuple[str, _ValueName | None, str | None] = ("", "activation", val["value_id"])
            else:
                key = (dep, out, val.get("value_id"))
            if key in seen:
                continue
            seen.add(key)
            field = "ep_send_counts" if node.semantic_kind == "mc2_protocol" and out == "ep_recv_counts" else out
            values.append(add(
                val, role="input", field=field or "input", shape=tuple(val.get("logical_shape") or ()),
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
    project_consumer_input_views_logical(node, values, storage)
    return tuple(values)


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
            bucket = by_producer.get(producer)
            if bucket is None:
                by_producer[producer] = [item]
            else:
                bucket.append(item)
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
        if member is None or member not in member_set:
            return
        produced = values_by_id.get(member)
        available = {val.get("output") for val in (produced or ())}
        if requested and requested in available:
            output = requested
        elif (allow_primary or requested in {None, "payload", "output", "activation"}) and produced:
            output = produced[0]["output"]
        else:
            return
        if not output:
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
