# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Producer and consumer value references and operand accounting.

[Role] Resolve graph edges to named values and derive each consumer's read work.
[Invariants] Explicit ports take precedence over bare producer dependencies.
  Access geometry, repeats and issued bytes belong to the consumer.
[Timeouts & Locks] No blocking operations or locks.
[Side-Effect Policy] Read operators and descriptors and return new records.
"""
from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Protocol, TypeAlias, TypedDict

from mindie_agent.sim.ir.bindings import NodeId, domain_id_text
from mindie_agent.sim.ir.op_extended_contracts import (
    MatrixExecutionDeclaration,
    OperandExecutionDeclaration,
    PortByteCount,
)
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.values.typed import (
    LoweringValue,
    _row_shape,
    typed_value,
)
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.operators import input_port_entries

if TYPE_CHECKING:
    from mindie_agent.sim.schema.operators import OpSpec

    _ValueName: TypeAlias = str | int
    _ValueUse: TypeAlias = tuple[str, _ValueName]
    _ValuesById: TypeAlias = Mapping[str, Sequence[LoweringValue]]
    _PortsByDep: TypeAlias = Mapping[str, Sequence[str]]
    _SelectedValue: TypeAlias = tuple[LoweringValue | None, _ValueName | None]
    _SelectValue: TypeAlias = Callable[[str], _SelectedValue]
    _JoinedValues: TypeAlias = dict[str, tuple[LoweringValue, LoweringValue]]
    _ConsumerIndex: TypeAlias = tuple[dict[str, OpSpec], dict[str, list[tuple[int, OpSpec]]]]

    class _AddAccess(Protocol):
        def __call__(
            self, value: LoweringValue, *, role: str, field: _ValueName,
            shape: Sequence[int] | None = None, dependency: str = "",
            repeats_value: int = 1, explicit_bytes: float | None = None,
            expected_elements: float | None = None,
        ) -> LoweringValue: ...



    class _ExternalValue(LoweringValue):
        member: str
        port: _ValueName

    class _ExternalConsumer(TypedDict):
        consumer: str
        member: str
        output: _ValueName

    class _ExternalValuePlan(TypedDict):
        member_ids: tuple[str, ...]
        values: tuple[_ExternalValue, ...]
        references: tuple[_ValueUse, ...]
        ports: dict[_ValueUse, _ValueName]
        returns: tuple[_ValueName, ...]
        consumers: tuple[_ExternalConsumer, ...]


def _operand_bytes(
    declared: Slot[float | tuple[PortByteCount, ...]],
    port: _ValueName | None,
    producer: str = "",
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
    value: LoweringValue, *, shape: Sequence[int] | None = None,
    repeats: int = 1, explicit: float | None = None,
    expected_elements: float | None = None, contract: str = "declared_operand_geometry",
) -> LoweringValue:
    shape = tuple(shape or value.get("logical_shape") or value.get("shape") or ())
    dtype = value.get("dtype")
    elements = int(math.prod(shape)) if shape else 0
    effective_elements = elements if expected_elements is None else expected_elements
    try:
        base_read = float(effective_elements * dtype_bytes(str(dtype)))
    except (KeyError, ValueError):
        base_read = None
    read_bytes: float | None
    if explicit is not None:
        # Convention: operand_read_bytes is total issued bytes for this
        # operand and already includes repeats.
        read_bytes = explicit
        contract = "explicit_operand_access"
    else:
        read_bytes = base_read
    result = value.copy()
    result.update({
        "access_shape": list(shape),
        "read_elements": elements,
        "repeats": repeats,
        "base_read_bytes": base_read,
        "contract": contract,
    })
    if read_bytes is not None:
        result["read_bytes"] = (read_bytes if explicit is not None
                                else read_bytes * repeats)
    return result


def _select_named_value(
    op: OpSpec, dependency: str, requested: _ValueName | None,
    outputs_by_id: _ValuesById | None,
) -> LoweringValue | None:
    available = list((outputs_by_id or {}).get(dependency, ()))
    if not available:
        return None
    if requested:
        exact = next((value for value in available
                      if value.get("output") == requested), None)
        if exact is not None:
            return exact
        if requested in {"payload", "output", "activation"}:
            return available[0]
        return None
    return available[0]


def producer_input_values(
    op: OpSpec, outputs_by_id: _ValuesById | None = None,
    source_dtype: str | None = None,
) -> tuple[LoweringValue, ...]:
    """Resolve every consumer operand by value identity, not by first output.

    Named ``input_ports`` select the exact producer output (for example a BF16
    residual port of an INT8-payload fusion).  A bare dependency is only the
    explicit primary-output compatibility rule.  Each returned value carries a
    per-operand access shape, repeat count and issued read bytes; a producer's
    write bytes are never substituted for the consumer's access plan.
    """
    kind = op.execution.lowering.program_kind
    operands = op.execution.operands.value_or(OperandExecutionDeclaration())
    is_matmul = kind.text_or("") == "matmul" and len(op.local_shape) >= 3
    if not op.deps and not (is_matmul and (source_dtype or op.quant.input_format.present)):
        return ()
    produced_by_dep = outputs_by_id or {}
    ports_by_dep: dict[str, list[str]] = {}
    for producer, port_name in input_port_entries(op):
        ports_by_dep.setdefault(producer, []).append(port_name)
    source_port = op.ports.source_output
    if not is_matmul and source_port.present:
        ports_by_dep.setdefault(op.deps[0], [source_port.value.value])
    repeats = operands.input_repeats.value_or(1)
    explicit = operands.operand_read_bytes

    def requested(dependency: str) -> _ValueName | None:
        return next((output for output in ports_by_dep.get(dependency, ())
                     if output not in {"activation_scales", "scale"}), None)

    def selected(dependency: str) -> _SelectedValue:
        available = list(produced_by_dep.get(dependency, ()))
        requested_value = requested(dependency)
        if requested_value:
            value = _select_named_value(op, dependency, requested_value, produced_by_dep)
            if value is not None:
                return value, requested_value
        for output in ports_by_dep.get(dependency, ()):
            value = _select_named_value(op, dependency, output, produced_by_dep)
            if value is not None:
                return value, output
        return (available[0], available[0].get("output")) if available else (None, None)

    def add(
        value: LoweringValue, *, role: str, field: _ValueName,
        shape: Sequence[int] | None = None, dependency: str = "",
        repeats_value: int = 1, explicit_bytes: float | None = None,
        expected_elements: float | None = None,
    ) -> LoweringValue:
        value = _access_bytes(value, shape=shape, repeats=repeats_value,
                              explicit=explicit_bytes,
                              expected_elements=expected_elements)
        value.update({"role": role, "consumer": op.op_id,
                      "consumer_field": field, "producer": dependency or
                      value.get("producer", "")})
        return value

    if is_matmul:
        return _matmul_input_values(
            op, operands, source_dtype, produced_by_dep, ports_by_dep, selected, add)

    logical, storage = _row_shape(op, tuple(op.local_shape))
    phase_inputs = _phase_sibling_activations(op, op.deps, logical, storage, selected)
    if operands.activation_concat_shape.present:
        concat_shape = operands.activation_concat_shape.value
        deps = op.deps[:operands.activation_concat_inputs.value_or(len(op.deps))]
        phase_inputs.update(_join_activation_parts(
            op, deps, concat_shape, tuple(op.local_shape), 0, selected,
        ))
    values = []
    seen = set()
    for dependency in op.deps:
        selected_entries: list[tuple[LoweringValue, _ValueName | None]] = []
        for port in ports_by_dep.get(dependency, ()):
            value = _select_named_value(op, dependency, port, produced_by_dep)
            if value is not None:
                selected_entries.append((value, port))
        if not selected_entries:
            primary, output = selected(dependency)
            if primary is not None:
                selected_entries.append((primary, output))
        for value, output in selected_entries:
            joined = phase_inputs.get(dependency)
            is_joined = joined is not None and value is joined[0]
            if joined is not None and value is joined[0]:
                value = joined[1]
                key: tuple[str, _ValueName | None, str | None] = ("", "activation", value["value_id"])
            else:
                key = (dependency, output, value.get("value_id"))
            if key in seen:
                continue
            seen.add(key)
            values.append(add(
                value, role="input", field=output or "input",
                shape=tuple(value.get("logical_shape") or ()),
                dependency="" if is_joined else dependency,
                repeats_value=repeats,
                explicit_bytes=_operand_bytes(explicit, output, dependency)))
        if selected_entries:
            continue
        activation_dtype = str(
            (source_dtype if dependency not in produced_by_dep and source_dtype else "")
            or op.quant.input_format.text_or("") or op.dtype or "")
        if not activation_dtype:
            continue
        fallback = typed_value(
            producer=dependency, dtype=activation_dtype, shape=logical,
            storage_shape=storage, output="activation", role="activation",
            source=f"{op.op_id}:input_format", materialized=True,
            contract="declared_operand_value")
        values.append(add(fallback, role="input", field="activation",
                          shape=logical, dependency=dependency,
                          repeats_value=repeats,
                          explicit_bytes=_operand_bytes(explicit, None, dependency)))
    return tuple(values)


def _group_list_input_value(
    op: OpSpec, operands: OperandExecutionDeclaration, group_list_producer: str,
    produced_by_dep: _ValuesById,
    selected: _SelectValue, add: _AddAccess,
) -> LoweringValue:
    group_list_val = _select_named_value(
        op, group_list_producer, "group_list", produced_by_dep,
    )
    if group_list_val is None:
        group_list_val, _ = selected(group_list_producer)
    if group_list_val is None:
        gl_dtype = operands.group_list_dtype.value_or("int64")
        gl_shape = operands.group_list_shape.value_or(
            (op.execution.lowering.matrix_weight_bank_groups.value_or(1),)
        )
        group_list_val = typed_value(
            producer=group_list_producer, dtype=gl_dtype, shape=gl_shape,
            storage_shape=gl_shape, output="group_list", role="index",
            source=f"{op.op_id}:group_list_producer", materialized=True,
            contract="declared_group_list_operand",
        )
    return add(
        group_list_val, role="index", field="group_list",
        shape=tuple(group_list_val.get("logical_shape") or ()),
        dependency=group_list_producer,
        repeats_value=operands.input_repeats.value_or(1),
        explicit_bytes=_operand_bytes(operands.operand_read_bytes, "group_list", group_list_producer),
    )


def _active_bank_runs(active_indices: Sequence[int]) -> tuple[tuple[int, int, int], ...]:
    """Partition sorted active bank indices into exact affine ``(start, count, step)`` runs."""
    if not active_indices:
        return ()
    if len(active_indices) == 1:
        return ((active_indices[0], 1, 1),)
    steps = {b - a for a, b in zip(active_indices, active_indices[1:], strict=False)}
    if len(steps) == 1:
        return ((active_indices[0], len(active_indices), next(iter(steps))),)
    runs = []
    start = prev = active_indices[0]
    count = 1
    for idx in active_indices[1:]:
        if idx == prev + 1:
            count += 1
        else:
            runs.append((start, count, 1))
            start = idx
            count = 1
        prev = idx
    runs.append((start, count, 1))
    return tuple(runs)


def _weight_input_values(
    op: OpSpec, operands: OperandExecutionDeclaration, weight_dtype: str, add: _AddAccess,
) -> tuple[LoweringValue, ...]:
    weight_n, weight_k = op.local_shape[1], op.local_shape[2]
    sharding = op.sharding
    col_span = sharding.ep_alltoall_column_span
    col_start, full_n = 0, weight_n
    has_col_split = col_span.present
    if has_col_split:
        col_start = col_span.value.start
        full_n = max(col_span.value.stop, op.semantic_shape[1], weight_n)
    bank_elems = weight_n * weight_k
    full_bank_elems = full_n * weight_k
    pack = op.quant.packed_weight_bytes
    total_write_bytes = next(iter(operands.weight_bytes.entries), next(iter(pack.entries), None))
    total_explicit = _operand_bytes(operands.operand_read_bytes, "weight")
    weight_repeats = operands.input_repeats.value_or(1)
    expected_weight_elements = None
    storage_shape: tuple[int, ...] = (full_n, weight_k)
    shape: tuple[int, ...]
    lowering = op.execution.lowering
    bank_groups = lowering.matrix_weight_bank_groups.value_or(0)
    if op.family == "grouped_gemm" and bank_groups != 1:
        matrix = op.execution.matrix.value_or(MatrixExecutionDeclaration())
        group_rows = matrix.rows_by_expert.value_or(lowering.matrix_group_rows)
        expected = op.execution.moe.expected_active_experts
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
            active_indices = [index for index, rows in enumerate(group_rows) if rows > 0]
            resident_banks = max(bank_groups, group_dim, len(group_rows))
            storage_shape = (resident_banks, full_n, weight_k)
            if active_indices and len(active_indices) == group_dim:
                runs = _active_bank_runs(active_indices)
                results = []
                for run_idx, (start, count, step) in enumerate(runs):
                    run_shape = (count, weight_n, weight_k)
                    run_strides = (step * full_bank_elems, weight_k, 1)
                    run_offset = start * full_bank_elems + col_start * weight_k
                    share = float(count) / float(group_dim)
                    out_name = "weight" if len(runs) == 1 else f"weight_slice{run_idx}"
                    run_write = (
                        total_write_bytes * share
                        if total_write_bytes is not None else None
                    )
                    run_explicit = (
                        total_explicit * share
                        if total_explicit is not None else None
                    )
                    weight = typed_value(
                        producer="", dtype=str(weight_dtype), shape=run_shape,
                        storage_shape=storage_shape, strides=run_strides,
                        offset=run_offset, output=out_name, role="weight",
                        source=f"{op.op_id}:weight_format", materialized=True,
                        write_bytes=run_write, contract="parameter_value",
                    )
                    run_expected = (
                        expected_weight_elements * share
                        if expected_weight_elements is not None else None
                    )
                    results.append(add(
                        weight, role="weight", field=out_name, shape=run_shape,
                        dependency="", repeats_value=weight_repeats,
                        explicit_bytes=run_explicit,
                        expected_elements=run_expected,
                    ))
                return tuple(results)
        else:
            shape = (weight_n, weight_k)
    else:
        shape = (weight_n, weight_k)
    default_offset = col_start * weight_k
    default_strides = (
        (full_bank_elems, weight_k, 1) if len(shape) == 3 and has_col_split else None
    )
    weight = typed_value(
        producer="", dtype=str(weight_dtype), shape=shape,
        storage_shape=storage_shape, strides=default_strides,
        offset=default_offset, output="weight", role="weight",
        source=f"{op.op_id}:weight_format", materialized=True,
        write_bytes=total_write_bytes, contract="parameter_value")
    return (add(
        weight, role="weight", field="weight", shape=shape,
        dependency="", repeats_value=weight_repeats,
        explicit_bytes=total_explicit,
        expected_elements=expected_weight_elements,
    ),)


def _producer_name(producer: Slot[NodeId], deps: Sequence[str]) -> str:
    if producer.present and (not deps or producer.value.value in deps):
        return producer.value.value
    return ""


_PHASE_DEP = re.compile(r"(.+)\.phase[0-9]+\.(.+)")


def _phase_sibling_activations(
    op: OpSpec, deps: Sequence[str],
    logical: tuple[int, ...], storage: tuple[int, ...], selected: _SelectValue,
) -> _JoinedValues:
    """Bind compatible phase-local row blocks to one operand in dependency order."""
    if len(deps) <= 1 or not logical:
        return {}
    groups: dict[tuple[str, ...], list[str]] = {}
    for dep in dict.fromkeys(deps, True):
        if match := _PHASE_DEP.fullmatch(dep):
            groups.setdefault(match.groups(), []).append(dep)
    if op.phase == "mixed" and domain_id_text(op.execution.matrix.value_or(MatrixExecutionDeclaration()).quant_category) == "mla.o":
        # Dense prefill and absorbed decode use different producers for the
        # same token-major projection input.
        groups[("mla_output",)] = list(dict.fromkeys(deps, True))

    result: _JoinedValues = {}
    for group in groups.values():
        if len(group) <= 1:
            continue
        sources = tuple(value for dep in group
                        if (value := selected(dep)[0]) is not None and value["logical_shape"])
        if len(sources) != len(group):
            continue
        primary = sources[0]
        dtype, quant = primary["dtype"], primary["quant"]
        trailing = primary["logical_shape"][1:]
        if any(value["dtype"] != dtype or value["quant"] != quant
               or value["logical_shape"][1:] != trailing for value in sources):
            continue

        width = math.prod(trailing)
        shape, physical = logical, storage
        if len(logical) == 1 and trailing and width and storage[0] % width == 0:
            # Some vector consumers declare only a flat element count.
            shape, physical = _row_shape(op, (storage[0] // width, width))
        rows = sum(value["logical_shape"][0] for value in sources)
        if (rows != shape[0] or rows != op.execution.token_work.expected_rows.value_or(rows)
                or math.prod(shape[1:]) != width):
            continue

        # The data dependencies retain the writers of this logical operand.
        activation = typed_value(
            producer="", dtype=dtype, quant=quant, shape=shape,
            storage_shape=physical, output="activation", role="activation",
            source=f"{op.op_id}:phase_sibling_concat", materialized=False,
        )
        activation["value_id"] = f"{op.op_id}.activation.{group[0]}"
        for dep, value in zip(group, sources, strict=True):
            result[dep] = (value, activation)
    return result


def _join_activation_parts(
    op: OpSpec, deps: Sequence[str], logical: tuple[int, ...], storage: tuple[int, ...],
    axis: int, selected: _SelectValue,
) -> _JoinedValues:
    """Bind declared token partitions to one operand while keeping their data edges."""
    sources = tuple(value for dep in deps if (value := selected(dep)[0]) is not None)
    if not sources or len(sources) != len(deps):
        raise ModelingError(f"activation_part_source_missing:{op.op_id}")
    dtype, quant = sources[0]["dtype"], sources[0]["quant"]
    rows, heads, width = logical
    if (any(value["dtype"] != dtype or value["quant"] != quant
            or (tuple(value["logical_shape"][:axis]) + tuple(value["logical_shape"][axis + 1:])) != (heads, width)
            for value in sources)
            or sum(value["logical_shape"][axis] for value in sources) != rows):
        raise ModelingError(f"activation_part_geometry_mismatch:{op.op_id}")
    if len(storage) == 2:
        row_width = storage[-1]
        if row_width not in (width, heads * width) or row_width <= 0:
            raise ModelingError(f"activation_part_geometry_mismatch:{op.op_id}")
        logical = (rows * heads * width // row_width, row_width)
    joined = typed_value(
        producer="", dtype=dtype, quant=quant, shape=logical, storage_shape=storage,
        output="activation", role="activation", source=f"{op.op_id}:phase_sibling_concat",
        materialized=False,
    )
    joined["value_id"] = f"{op.op_id}.activation.{deps[0]}"
    return {dep: (value, joined) for dep, value in zip(deps, sources, strict=True)}


def _matmul_input_values(
    op: OpSpec, operands: OperandExecutionDeclaration, source_dtype: str | None,
    produced_by_dep: _ValuesById, ports_by_dep: _PortsByDep,
    selected: _SelectValue, add: _AddAccess,
) -> tuple[LoweringValue, ...]:
    m, _, k = op.local_shape
    rows = op.execution.token_work.expected_rows
    expected_rows = rows.value_or(m)
    shape_rows = int(math.ceil(expected_rows)) if expected_rows > 0 else 0
    group_list_producer = _producer_name(operands.group_list_producer, op.deps)
    activation_deps = tuple(dep for dep in op.deps if dep != group_list_producer)
    payload_producer = _producer_name(op.ports.payload_producer, op.deps)
    scale_producer = _producer_name(operands.activation_scale_producer, op.deps)
    payload_output = op.ports.source_output.value.value if op.ports.source_output.present else ""
    scale_output = "activation_scales" if scale_producer else ""
    repeats = operands.input_repeats.value_or(1)
    explicit = operands.operand_read_bytes
    if not scale_producer:
        for dep in activation_deps:
            for port_out in ports_by_dep.get(dep, ()):
                if port_out == "activation_scales" or port_out == "scale":
                    scale_producer = dep
                    scale_output = port_out
                    break
            if scale_producer:
                break
    if payload_producer:
        dependency = payload_producer
    else:
        non_scale_deps = (
            tuple(dep for dep in activation_deps if dep != scale_producer)
            if scale_producer else activation_deps
        )
        candidates = non_scale_deps or activation_deps
        # A quantizer can provide both payload and scales on the same edge.
        port_dep = next(
            (
                dep for dep in activation_deps
                if any(
                    port not in {"activation_scales", "scale", "group_list"}
                    for port in ports_by_dep.get(dep, ())
                )
            ),
            "",
        )
        if op.family in {"grouped_gemm", "grouped_moe"}:
            # Routing probabilities and indices can precede the dispatched hidden tensor.
            for dep in candidates:
                value, output = selected(dep)
                if value is None or output in {"weights", "probs", "ids", "expert_idx",
                                                "inverse_indices", "group_list"}:
                    continue
                shape = value["logical_shape"]
                if len(shape) >= 2 and shape[-2 if operands.is_a_trans.value_or(False) else -1] == k:
                    port_dep = dep
                    break
        dependency = port_dep or (candidates[0] if candidates else "")
    primary_output: _ValueName | None
    if dependency and payload_output:
        primary = _select_named_value(op, dependency, payload_output, produced_by_dep)
        primary_output = payload_output if primary is not None else None
        if primary is None:
            primary, primary_output = selected(dependency)
    elif dependency:
        primary, primary_output = selected(dependency)
    else:
        primary, primary_output = (None, None)
    logical, storage = _row_shape(op, (shape_rows, k))
    expected_elements = (
        expected_rows * k
        if rows.present and expected_rows != shape_rows
        else None
    )
    if primary is None:
        activation_dtype = str(
            (source_dtype if not produced_by_dep.get(dependency) and source_dtype else "")
            or op.quant.input_format.text_or("")
            or (op.quant.activation_format.value.value if op.quant.activation_format.present else ""))
        if not activation_dtype:
            return ()
        primary = typed_value(
            producer=dependency, dtype=activation_dtype, shape=logical,
            storage_shape=storage, output="activation", role="activation",
            source=f"{op.op_id}:activation_format",
            materialized=True, contract="declared_operand_value")
        primary_output = "activation"
    explicit_primary = _operand_bytes(explicit, primary_output, dependency)
    joined = None
    if operands.activation_concat_shape.present:
        deps = activation_deps[:operands.activation_concat_inputs.value_or(len(activation_deps))]
        _, joined = _join_activation_parts(
            op, deps, operands.activation_concat_shape.value, storage, 0, selected,
        )[dependency]
    elif operands.activation_concat_axis.present:
        view = op.ports.native_tensor_view
        if not view.present or not view.value.shape.present:
            raise ModelingError("activation_concat_requires_native_tensor_shape")
        logical, physical = _row_shape(op, view.value.shape.value)
        _, joined = _join_activation_parts(
            op, activation_deps, logical, physical, operands.activation_concat_axis.value, selected,
        )[dependency]
    elif not payload_producer and (
        _PHASE_DEP.fullmatch(dependency) or (op.phase == "mixed" and domain_id_text(op.execution.matrix.value_or(MatrixExecutionDeclaration()).quant_category) == "mla.o")
    ):
        phase_inputs = _phase_sibling_activations(
            op, activation_deps, logical, storage, selected,
        )
        _, joined = phase_inputs.get(dependency, (None, None))
    values = [add(joined or primary, role="activation", field=primary_output or "activation",
                  shape=logical, dependency="" if joined else dependency,
                  repeats_value=repeats, explicit_bytes=explicit_primary,
                  expected_elements=expected_elements)]
    seen_outputs = {primary_output}
    for output in ports_by_dep.get(dependency, ()):
        if output in {"payload", "output", "activation", None}:
            continue
        if output in seen_outputs:
            continue
        seen_outputs.add(output)
        value = _select_named_value(op, dependency, output, produced_by_dep)
        if value is not None:
            values.append(add(value, role="input",
                              field=output or "input",
                              shape=tuple(value.get("logical_shape") or ()),
                              dependency=dependency,
                              repeats_value=repeats,
                              explicit_bytes=_operand_bytes(explicit, output)))
    scale_dep = scale_producer or dependency
    if scale_output:
        scale = _select_named_value(op, scale_dep, scale_output, produced_by_dep)
    else:
        scale = next((value for value in produced_by_dep.get(scale_dep, ())
                      if value.get("output") == "activation_scales"), None)
        if scale is None and scale_producer and scale_producer != dependency:
            scale, _ = selected(scale_producer)
    if scale is None and op.quant.activation_scale_format.present:
        shape = op.quant.activation_scale_shape.value_or(())
        scale = typed_value(
            producer=scale_dep,
            dtype=op.quant.activation_scale_format.value, shape=shape,
            storage_shape=_row_shape(op, shape)[1],
            output="activation_scales", role="scale",
            source=f"{op.op_id}:activation_scale_format",
            materialized=True,
            write_bytes=next(iter(op.quant.activation_scale_bytes.entries), None),
            contract="declared_scale_operand")
    scale_already_seen = (
        scale_dep == dependency
        and (scale_output or "activation_scales") in seen_outputs
    )
    if scale is not None and not scale_already_seen:
        values.append(add(scale, role="scale", field="activation_scales",
                          shape=tuple(scale.get("logical_shape") or ()),
                          dependency=scale_dep,
                          repeats_value=repeats,
                          explicit_bytes=_operand_bytes(explicit, "activation_scales", scale_dep)))
    if group_list_producer:
        values.append(_group_list_input_value(
            op, operands, group_list_producer, produced_by_dep, selected, add,
        ))
    weight_dtype = op.quant.weight_format.text_or("") or (
        op.quant.weight_dtype.value.value if op.quant.weight_dtype.present else ""
    )
    if weight_dtype:
        values.extend(_weight_input_values(
            op, operands, weight_dtype, add,
        ))
    return tuple(values)


def _producer_ports(op: OpSpec) -> tuple[tuple[str, str | None], ...]:
    ports = op.ports
    operands = op.execution.operands.value_or(OperandExecutionDeclaration())
    return tuple((identifier.value.value, output) for identifier, output in (
        (ports.activation_producer, None), (ports.payload_producer, None),
        (ports.topk_ids_producer, "topk_ids"),
        (operands.activation_scale_producer, "activation_scales"),
        (operands.inverse_index_producer, "inverse_index"),
        (operands.group_list_producer, "group_list"),
    ) if identifier.present)


def _op_producer_refs(op: OpSpec) -> set[str]:
    return set(op.deps).union(
        producer for producer, _ in (*input_port_entries(op), *_producer_ports(op))
    )


_LAST_ENTRY = -1
_FIRST_SLOT = 0


def consumer_index(ops: Iterable[OpSpec]) -> _ConsumerIndex:
    """Index candidate consumers by producer op_id while preserving ``ops`` order."""
    by_producer: dict[str, list[tuple[int, OpSpec]]] = {}
    by_id: dict[str, OpSpec] = {}
    for index, op in enumerate(ops):
        by_id[op.op_id] = op
        item = (index, op)
        for producer in _op_producer_refs(op):
            bucket = by_producer.get(producer)
            if bucket is None:
                by_producer[producer] = [item]
            elif bucket[_LAST_ENTRY][_FIRST_SLOT] != index:
                bucket.append(item)
    return by_id, by_producer


def consumer_value_uses(
    op: OpSpec, member_ids: Iterable[str], values_by_id: _ValuesById,
) -> tuple[_ValueUse, ...]:
    """Resolve the actual ``(member, output)`` values an external reader uses.

    Explicit ports are authoritative.  Producer-reference metadata is used
    next, and a bare dependency falls back to that producer's primary output.
    A reader of one member output never implicitly marks the member's other
    returns external.
    """
    member_set = frozenset(member_ids)
    if not member_set:
        return ()
    ports = input_port_entries(op)
    producers = _producer_ports(op)
    has_dep_hit = any(dep in member_set for dep in op.deps)
    if not (has_dep_hit or any(producer in member_set for producer, _ in (*ports, *producers))):
        return ()
    uses: list[_ValueUse] = []

    def names(member: str) -> set[_ValueName | None]:
        return {value.get("output") for value in values_by_id.get(member, ())}

    def add(member: str | None, requested: _ValueName | None, *, fallback: bool = True) -> None:
        if member is None or member not in member_set:
            return
        available = names(member)
        if requested and requested in available:
            output = requested
        elif (fallback or requested in {None, "payload", "output", "activation"}) and values_by_id.get(member):
            output = values_by_id[member][0].get("output")
        else:
            return
        if not output:
            return
        pair = (member, output)
        if pair not in uses:
            uses.append(pair)

    for producer, port in ports:
        add(producer, port, fallback=False)
    for producer, output in producers:
        add(producer, output, fallback=output is None)
    if has_dep_hit:
        for dependency in op.deps:
            if dependency in member_set and not any(
                    member == dependency for member, _ in uses):
                add(dependency, None)
    return tuple(uses)


def external_value_plan(
    ops: Iterable[OpSpec], members: Sequence[OpSpec], values_by_id: _ValuesById,
    public_outputs: Iterable[str | Sequence[_ValueName]] | None = (), *,
    consumer_map: _ConsumerIndex | None = None,
) -> _ExternalValuePlan:
    """Exact externally-live values for one selected fusion group.

    ``ops`` includes the region around the group.  A member with no consumer
    at all is a call/region public root: all of its produced values remain
    public even when no node follows it (independent native/subgraph calls).
    Consumers inside the group are internal edges, not public readers.
    """
    member_ids = {member.op_id for member in members}
    specs: list[_ValueUse] = []
    consumers: list[_ExternalConsumer] = []
    consumed_members = set()
    if consumer_map is not None:
        by_id, by_producer = consumer_map
        cand_by_pos = {}
        for m_id in member_ids:
            for pos, op in by_producer.get(m_id, ()):
                if op.op_id not in member_ids:
                    cand_by_pos[pos] = op
        outside = [cand_by_pos[pos] for pos in sorted(cand_by_pos)]
        group_ops = [by_id[m_id] for m_id in member_ids if m_id in by_id]
    else:
        outside = [op for op in ops if op.op_id not in member_ids]
        group_ops = [op for op in ops if op.op_id in member_ids]
    for op in outside:
        for member_id, output in consumer_value_uses(op, member_ids, values_by_id):
            consumed_members.add(member_id)
            pair = (member_id, output)
            if pair not in specs:
                specs.append(pair)
            consumer: _ExternalConsumer = {"consumer": op.op_id, "member": member_id,
                     "output": output}
            if consumer not in consumers:
                consumers.append(consumer)
    public_refs: set[_ValueUse] = set()
    for entry in public_outputs or ():
        if isinstance(entry, str):
            member_id, output = entry.rsplit(".", 1) if "." in entry else (entry, "output")
        else:
            public_member, output = entry[:2]
            if not isinstance(public_member, str):
                continue
            member_id = public_member
        if member_id in member_ids:
            public_refs.add((member_id, output))
            if (member_id, output) not in specs:
                specs.append((member_id, output))
    internal_uses = [
        (op.op_id, {m_id for m_id, _ in consumer_value_uses(op, member_ids, values_by_id)})
        for op in group_ops
    ]
    for member in members:
        member_public = {pair for pair in public_refs if pair[0] == member.op_id}
        if member_public:
            for pair in member_public:
                if pair not in specs:
                    specs.append(pair)
            continue
        if (member.op_id in consumed_members
                or any(member.op_id in used for op_id, used in internal_uses
                       if op_id != member.op_id)):
            continue
        for value in values_by_id.get(member.op_id, ()):
            pair = (member.op_id, value["output"])
            if pair not in specs:
                specs.append(pair)
    counts: dict[_ValueName, int] = {}
    for _, output in specs:
        counts[output] = counts.get(output, 0) + 1
    seen: dict[_ValueName, int] = {}
    port_for: dict[_ValueUse, _ValueName] = {}
    values: list[_ExternalValue] = []
    for member_id, output in specs:
        matched = next((item for item in values_by_id.get(member_id, ())
                        if item.get("output") == output), None)
        if matched is None:
            continue
        duplicate = counts[output]
        if duplicate == 1:
            port = output
        else:
            ordinal = seen.get(output, 0)
            seen[output] = ordinal + 1
            port = f"{output}__{ordinal}"
        port_for[(member_id, output)] = port
        descriptor: _ExternalValue = {
            **matched, "member": member_id, "output": output,
            "port": port, "materialized": bool(matched.get("materialized", True)),
        }
        values.append(descriptor)
    member_ids_out = tuple(dict.fromkeys((member_id for member_id, _ in specs), True))
    anchor = members[-1].op_id if members else None
    anchor_values = values_by_id.get(anchor) if anchor is not None else None
    anchor_primary = anchor_values[0].get("output") if anchor_values else None
    explicit_public = {(value["member"], value["output"])
                       for value in values
                       if (value["member"], value["output"]) in public_refs}
    returns = tuple(
        value["port"] for value in values
        if (value["member"], value["output"]) in explicit_public
        or not (value["member"] == anchor and value["output"] == anchor_primary)
    )
    return {
        "member_ids": member_ids_out,
        "values": tuple(values),
        "references": tuple((value["member"], value["output"]) for value in values),
        "ports": port_for,
        "returns": tuple(dict.fromkeys(returns, True)),
        "consumers": tuple(consumers),
    }
