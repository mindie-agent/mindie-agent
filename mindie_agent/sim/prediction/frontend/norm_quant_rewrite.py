# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""RMSNorm + dynamic quantization and residual + RMSNorm fusion passes.

[Role]
  Rewrite adjacent ``rmsnorm -> quantize`` and ``residual_add -> rmsnorm``
  occurrences into single fused operators when capture boundaries and consumer
  domains agree, preserving live external norm and residual outputs.

[Invariants]
  * Capture boundaries are respected: producers and consumers in distinct
    graph-capture segments never fuse across segment boundaries.
  * Declared native prolog/compressor groups own their own normalization and
    quantization boundaries and are never rewritten here.
  * Contractions retain the typed memberships and source occurrences.

[Timeouts & Locks]
  Linear O(|V| + |E|) passes over one active layer graph; no locks or I/O.

[Side-Effect Policy]
  Pure functional transforms returning new immutable ``OpSpec`` sequences.
"""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, SupportsFloat, SupportsIndex, TypeVar

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry, TensorLayoutDeclaration
from mindie_agent.sim.ir.op_extended_contracts import OperandExecutionDeclaration, PortByteCount
from mindie_agent.sim.ir.op_semantics import NormPointwiseSemantics
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.native_norm_builders import _generic_norm_quant_work
from mindie_agent.sim.prediction.fusion_regions import fold_fusion_execution
from mindie_agent.sim.prediction.values.rewrite import attach_quantized_ports, rewire_replacements
from mindie_agent.sim.prediction.values.typed import produced_values
from mindie_agent.sim.prediction.values.uses import producer_input_values
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format

if TYPE_CHECKING:
    from collections.abc import Collection

    from mindie_agent.sim.ir.feature_plan import CaptureSegmentKey
    from mindie_agent.sim.ir.total_values import JsonValue
    from mindie_agent.sim.prediction.values.typed import LoweringValue
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.operators import OpSpec

    _CaptureState = tuple[bool, CaptureSegmentKey]
    _CapturePartition = Mapping[str, _CaptureState]
    _ConsumerSelectors = Sequence[Mapping[str, str]]
    _KernelField = JsonValue | tuple["_KernelField", ...] | Mapping[str, "_KernelField"]

_OWNED_FUSION_ROLES = ("mla_prolog", "compressor")
_OPAQUE_ATTENTION_ROTARY_RECIPE = "output_inverse_rotary"
_OPAQUE_ATTENTION_ROTARY_SYMBOL = Slot.of(SymbolName(cann_symbols.InplacePartialRotaryMul))
_BINARY_RESIDUAL_INPUTS = 2
_ASCEND_NATIVE_NORM_IMPL = "ascend_native_norm"
_Unvalidated = TypeVar("_Unvalidated")


def _output_geometry(value: LoweringValue, port: str) -> TensorGeometry:
    shape = tuple(value.get("logical_shape") or ())
    storage = tuple(value.get("storage_shape") or shape)
    return TensorGeometry(
        PortName(port), Slot.of(DTypeCode(canonical_format(str(value["dtype"])))), Slot.of(shape),
        layout=Slot.of(TensorLayoutDeclaration(shape=Slot.of(shape), storage_shape=Slot.of(storage))),
    )


def _parameter_reads(left: OpSpec, right: OpSpec) -> Slot[float | tuple[PortByteCount, ...]]:
    left_reads = left.execution.operands.value_or(OperandExecutionDeclaration()).parameter_read_bytes
    right_reads = right.execution.operands.value_or(OperandExecutionDeclaration()).parameter_read_bytes
    if left_reads.present and right_reads.present and isinstance(left_reads.value, tuple) and isinstance(right_reads.value, tuple):
        entries = {item.port: item for item in (*left_reads.value, *right_reads.value)}
        return Slot.of(tuple(entries.values()))
    return Slot.of(_parameter_read_bytes(left) + _parameter_read_bytes(right))


def _byte_count(value: _Unvalidated) -> float:
    if isinstance(value, (str, bytes, bytearray, SupportsFloat, SupportsIndex)):
        return float(value)
    raise TypeError("norm_quant_byte_count_expected")


def _value_map(ops: Sequence[OpSpec]) -> dict[str, tuple[LoweringValue, ...]]:
    result = {}
    for op in ops:
        values = produced_values(op)
        if not values and (op.returns or op.mte3_bytes):
            raise ModelingError(f"fusion_producer_output_unresolved:{op.op_id}")
        result[op.op_id] = values
    return result


def _same_representation(op: OpSpec, values: Sequence[LoweringValue]) -> bool:
    if not values:
        return not op.deps and not op.ports.input_bindings.value_or(())
    operands = op.execution.operands.value_or(OperandExecutionDeclaration())
    if operands.input_repeats.value_or(0) or operands.operand_read_bytes.present:
        return False
    declared = (
        op.quant.input_format.text_or("")
        or (op.quant.activation_format.value.value if op.quant.activation_format.present else "")
        or op.dtype
    )
    elements = math.prod(op.local_shape)
    for value in values:
        if str(value.get("dtype")) != declared:
            return False
        logical_elems = math.prod(value.get("logical_shape") or ())
        storage_elems = math.prod(value.get("storage_shape") or ())
        written_bytes = value.get("write_bytes")
        try:
            expected_bytes = elements * dtype_bytes(declared)
        except (KeyError, ValueError, TypeError):
            expected_bytes = None
        if (logical_elems != elements and storage_elems != elements
                and (written_bytes is None or expected_bytes is None
                     or not math.isclose(_byte_count(written_bytes), float(expected_bytes)))):
            return False
    return True


def _parameter_read_bytes(op: OpSpec) -> float:
    operands = op.execution.operands.value_or(OperandExecutionDeclaration())
    typed_reads = operands.parameter_read_bytes.value_or(0.0)
    typed_gamma = op.execution.pointwise.norm_gamma_runtime_bytes.value_or(0.0)
    if isinstance(typed_reads, tuple):
        total = sum(item.bytes for item in typed_reads)
        if typed_gamma and not any(any(token in item.port.value.lower() for token in ("gamma", "weight"))
                                   for item in typed_reads):
            total += typed_gamma
    else:
        total = typed_reads
    return max(total, typed_gamma, operands.parameter_bytes.value_or(0.0))


def _eliminated_norm_read_bytes(
    norm: OpSpec, op: OpSpec, norm_values: Sequence[LoweringValue], quant_inputs: Sequence[LoweringValue],
) -> float:
    primary = norm_values[0] if norm_values else None
    if primary is None:
        return float(norm.mte3_bytes)
    logical_read = _access_read(
        quant_inputs,
        _byte_count(primary.get("write_bytes") or primary.get("bytes") or norm.mte3_bytes),
    )
    storage = primary.get("storage_bytes")
    op_act_read = float(op.mte2_bytes) - _parameter_read_bytes(op)
    if (storage is not None and float(storage) > logical_read
            and float(norm.mte3_bytes) >= float(storage)
            and op_act_read >= float(storage)):
        return float(storage)
    return logical_read


def _resolve_residual_norm_dep(
    norm: OpSpec, by_id: Mapping[str, OpSpec],
    users: Mapping[str, list[str]], rebindable_native_norm: bool,
) -> tuple[str | None, str | None]:
    if len(norm.deps) == 1:
        return norm.deps[0], None
    if rebindable_native_norm and len(norm.deps) == _BINARY_RESIDUAL_INPUTS:
        gamma_id = norm.op_id + ".gamma_shift"
        gamma_op = by_id.get(gamma_id)
        if (gamma_id in norm.deps and gamma_op is not None
                and gamma_op.family == "elementwise" and not gamma_op.deps
                and gamma_op.quant.weight_offset.value_or(0.0) != 0.0
                and users[gamma_id] == [norm.op_id]):
            other = next(dep for dep in norm.deps if dep != gamma_id)
            return other, gamma_id
    return None, None


def _access_read(values: Sequence[LoweringValue], fallback: float) -> float:
    reads: list[float] = []
    for value in values:
        read = value.get("read_bytes")
        if read is not None:
            if not isinstance(read, (int, float)):
                raise TypeError("norm_quant_read_bytes_expected")
            reads.append(read)
    return sum(reads) if reads else fallback


def _users(ops: Sequence[OpSpec]) -> defaultdict[str, list[str]]:
    users: defaultdict[str, list[str]] = defaultdict(list)
    for op in ops:
        producers: dict[str, bool] = dict.fromkeys((
            *op.deps,
            *(binding.producer.value for binding in op.ports.input_bindings.value_or(())),
            *(producer.value for producer in op.ports.activation_producer.entries),
        ), False)
        for dep in producers:
            users[dep].append(op.op_id)
    return users


def _declared_fusion_owns(op: OpSpec) -> bool:
    return any(
        membership.key.rsplit(".", 1)[-1] in _OWNED_FUSION_ROLES
        for membership in op.execution.lowering.structure_subgraph_memberships
    )


def _opaque_custom_attention_layers(ops: Sequence[OpSpec]) -> frozenset[tuple[int, int]]:
    """Identify layers whose attention block executes inside an opaque custom op.

    Upstream ``DeepseekV41Attention.forward`` (``deepseek_v41/model.py:338-340``)
    isolates ``q_a``/``q_norm``/``q_b`` inside ``torch.ops.vllm.dsa_v41_forward``,
    preventing Inductor's ``RMSNormDynamicMXQuantPattern`` from fusing attention
    norms with MXFP quantization.  Its structural signature is the layer's
    ``output_inverse_rotary`` using ``aclnnInplacePartialRotaryMul``.
    """
    return frozenset(
        (op.stage, op.layer)
        for op in ops
        if op.recipe == _OPAQUE_ATTENTION_ROTARY_RECIPE
        and op.execution.lowering.aclnn_symbol == _OPAQUE_ATTENTION_ROTARY_SYMBOL
    )


def _binding_uses_ascend_native_norm(raw: _KernelField | None) -> bool:
    if isinstance(raw, str):
        return raw == _ASCEND_NATIVE_NORM_IMPL
    if not isinstance(raw, Mapping):
        return False
    if raw.get("implementation") == _ASCEND_NATIVE_NORM_IMPL:
        return True
    if "cases" in raw:
        cases = raw.get("cases") or ()
        if not isinstance(cases, (Sequence, Mapping)):
            raise TypeError("norm_quant_binding_cases_expected")
        if any(
            isinstance(case, Mapping)
            and _binding_uses_ascend_native_norm(case.get("binding"))
            for case in cases
        ):
            return True
        return _binding_uses_ascend_native_norm(raw.get("otherwise"))
    return False


def _ascend_native_norm_quant_scopes(kernels: Mapping[str, _KernelField]) -> tuple[bool, bool]:
    lowerings = kernels.get("lowerings")
    if not isinstance(lowerings, Mapping):
        return False, False
    return (
        _binding_uses_ascend_native_norm(lowerings.get("rmsnorm_quant")),
        _binding_uses_ascend_native_norm(lowerings.get("add_rmsnorm_quant")),
    )


_NORM_QUANT_EXTERNAL_MODES = frozenset({
    "eliminate",
    "materialize",
    "native_eliminate",
    "native_add_eliminate",
    "native_add_materialize",
})


def _norm_quant_domain(kernels: Mapping[str, _KernelField]) -> tuple[tuple[dict[str, str], ...] | None, str]:
    domains = kernels.get("fusion_domains", {})
    if not isinstance(domains, Mapping) or set(domains) - {"norm_quant"}:
        raise ModelingError("fusion_domains_require_declared_norm_quant_consumer_domain")
    raw = domains.get("norm_quant")
    native_plain, native_add = _ascend_native_norm_quant_scopes(kernels)
    if raw is None:
        if native_plain:
            return None, "native_eliminate"
        if native_add:
            return None, "native_add_eliminate"
        return None, "eliminate"
    if not isinstance(raw, Mapping) or set(raw) - {"consumers", "external_outputs"} or "consumers" not in raw:
        raise ModelingError("norm_quant_domain_requires_consumers")
    selectors = raw["consumers"]
    fields = {"recipe", "family", "structure_block", "structure_role"}
    error = "norm_quant_consumers_require_semantic_recipe_family_or_structure_selectors"
    if not isinstance(selectors, (list, tuple)):
        raise ModelingError(error)
    rules: list[dict[str, str]] = []
    for item in selectors:
        if not isinstance(item, Mapping) or not item or set(item) - fields:
            raise ModelingError(error)
        rule: dict[str, str] = {}
        for key, value in item.items():
            if not isinstance(value, str) or not value:
                raise ModelingError(error)
            rule[key] = value
        rules.append(rule)
    external = raw.get("external_outputs", "eliminate")
    if not isinstance(external, str) or external not in {"eliminate", "materialize"}:
        raise ModelingError("norm_quant_external_output_mode_unknown")
    # CANN AddRmsNormDynamicQuant / RmsNormDynamicMxQuant / AddRmsNormDynamicMxQuant
    # materialize neither unquantized "norm" nor "rstd" (only payload, scales, and residual).
    # Scope the restriction strictly to ops whose bound selector uses native norm lowering.
    if native_plain:
        external = "native_eliminate"
    elif native_add:
        external = "native_add_materialize" if external == "materialize" else "native_add_eliminate"
    return tuple(rules), external


def _consumers_match(
    consumer_ids: Sequence[str], by_id: Mapping[str, OpSpec], selectors: _ConsumerSelectors | None,
) -> bool:
    if selectors is None:
        return True

    def matches(op: OpSpec, rule: Mapping[str, str]) -> bool:
        lowering = op.execution.lowering
        return (
            rule.get("family", op.family) == op.family
            and rule.get("recipe", op.recipe) == op.recipe
            and rule.get("structure_block", lowering.structure_block.text_or("")) == lowering.structure_block.text_or("")
            and rule.get("structure_role", lowering.structure_role.text_or("")) == lowering.structure_role.text_or("")
        )

    return bool(consumer_ids) and all(
        any(matches(by_id[node], rule) for rule in selectors) for node in consumer_ids
    )


def _capture_state(op: OpSpec, partition: _CapturePartition | None) -> _CaptureState | None:
    return partition.get(op.op_id) if partition is not None else None


def norm_quant(
    ops: Sequence[OpSpec], _: str | Software | None, *, consumers: _ConsumerSelectors | None = None,
    external_output: str = "eliminate", capture_state: _CapturePartition | None = None,
) -> list[OpSpec]:
    """[Cohesive-Pipeline] Lower one RMSNorm + dynamic/static quantization vector pipeline."""
    if external_output not in _NORM_QUANT_EXTERNAL_MODES:
        raise ModelingError("norm_quant_external_output_mode_unknown")
    by_id, users = {op.op_id: op for op in ops}, _users(ops)
    opaque_attention_layers = _opaque_custom_attention_layers(ops)
    positions = {op.op_id: idx for idx, op in enumerate(ops)}
    values_by_id = _value_map(ops)
    replacements: dict[str, OpSpec] = {}
    ports: dict[str, Mapping[str | int, str | int]] = {}
    removed_map: dict[str, str] = {}
    removed: set[str] = set()
    residual_targets: set[str] = set()
    for op in ops:
        if op.plan_required or op.family != "quantize" or len(op.deps) != 1:
            continue
        norm = by_id.get(op.deps[0])
        if (norm is None or norm.plan_required or norm.family != "rmsnorm"
                or norm.local_shape != op.local_shape
                or norm.stage != op.stage or norm.stream != op.stream
                or _declared_fusion_owns(norm) or _declared_fusion_owns(op)
                or ((op.stage, op.layer) in opaque_attention_layers
                    and (op.execution.lowering.structure_block.text_or("") == "attention"
                         or norm.execution.lowering.structure_block.text_or("") == "attention"))
                or op.op_id not in users[norm.op_id]):
            continue
        external = [user for user in users[norm.op_id] if user != op.op_id]
        norm_values = values_by_id[norm.op_id]
        if not norm_values or not values_by_id[op.op_id]:
            continue
        norm_primary = norm_values[0]["output"]
        external_norm_outputs = set()
        for user in external:
            entries = tuple(binding for binding in by_id[user].ports.input_bindings.value_or(()) if binding.producer.value == norm.op_id)
            if entries:
                names = {v.get("output") for v in norm_values}
                for entry in entries:
                    out = entry.port.value if entry.port.value in names else norm_primary
                    external_norm_outputs.add(out)
            else:
                external_norm_outputs.add(norm_primary)
        external_primary = norm_primary in external_norm_outputs
        residual = by_id.get(norm.deps[0]) if len(norm.deps) == 1 else None
        has_residual_producer = _can_absorb_residual(
            residual, norm, users, positions, removed, capture_state, values_by_id,
            consumer_position=positions[op.op_id],
        )
        quant_format = canonical_format(op.quant.output_format.text_or(op.dtype))
        if quant_format == "int8" and not has_residual_producer:
            continue
        native_norm_applies = (
            external_output == "native_eliminate"
            or (external_output in {"native_add_eliminate", "native_add_materialize"} and has_residual_producer)
        )
        can_materialize_primary = (
            external_output in {"materialize", "native_add_materialize"} and not native_norm_applies
        )
        unsupported_native_external = native_norm_applies and (
            external_primary or "rstd" in external_norm_outputs
        )
        if ((external_primary and not can_materialize_primary)
                or unsupported_native_external
                or [u for u in users[norm.op_id] if by_id[u].family == "quantize"] != [op.op_id]
                or any(positions[u] < positions[op.op_id] for u in external)
                or _capture_state(norm, capture_state) != _capture_state(op, capture_state)
                or not _consumers_match(users[op.op_id], by_id, consumers)):
            continue
        norm_inputs = producer_input_values(norm, values_by_id)
        declared_outputs: tuple[LoweringValue, ...] = produced_values(op, materialized=True)
        outputs = [
            _output_geometry(value, "payload" if index == 0 else str(value["output"]))
            for index, value in enumerate(declared_outputs)
        ]
        exposed: dict[str | int, str | int] = {}
        exposed_names: list[str] = []
        for nv in norm_values:
            original_port = nv["output"]
            if original_port not in external_norm_outputs:
                continue
            port = "norm" if original_port == norm_primary else str(original_port)
            exposed[original_port] = port
            exposed_names.append(port)
            outputs.append(_output_geometry(nv, port))
        norm_read = (
            norm.mte2_bytes if _same_representation(norm, norm_inputs)
            else (_access_read(norm_inputs, norm.mte2_bytes) + _parameter_read_bytes(norm))
        )
        quant_inputs = producer_input_values(op, values_by_id)
        if _same_representation(op, quant_inputs):
            quant_extra_read = max(
                0.0,
                float(op.mte2_bytes)
                - _eliminated_norm_read_bytes(norm, op, norm_values, quant_inputs),
            )
        else:
            quant_extra_read = _parameter_read_bytes(op)
        read = norm_read + quant_extra_read
        ext_writes = sum(
            _byte_count(v.get("write_bytes") or 0.0) for v in norm_values
            if (v.get("output") == norm_primary and external_primary) or v.get("output") in external_norm_outputs
        )
        write = op.mte3_bytes + ext_writes
        returned = tuple(dict.fromkeys((*op.returns, *exposed_names), False))
        execution = fold_fusion_execution(op, (norm, op), implementation="norm_quant")
        boundary = execution.fusion.fusion_boundary.value
        operands = execution.operands.value_or(OperandExecutionDeclaration())
        replacements[op.op_id] = replace(
            op, family="rmsnorm_quant", recipe="rmsnorm_quantize", deps=norm.deps,
            vector_ops=norm.vector_ops + op.vector_ops, mte2_bytes=read, mte3_bytes=write,
            hbm_bytes=read + write, returns=returned,
            ports=replace(op.ports, primary_output=Slot.of(PortName("payload")), tensor_outputs=tuple(outputs),
                          input_bindings=norm.ports.input_bindings),
            quant=replace(op.quant, norm_parameter_dtype=norm.quant.norm_parameter_dtype,
                          norm_weight_dtype=norm.quant.norm_weight_dtype),
            execution=replace(
                execution, pointwise=norm.execution.pointwise,
                operands=Slot.of(replace(operands, parameter_read_bytes=_parameter_reads(norm, op))),
                fusion=replace(execution.fusion, fusion_boundary=Slot.of(replace(boundary, external_outputs=tuple(exposed_names)))),
            ),
        )
        removed.add(norm.op_id)
        removed_map[norm.op_id] = op.op_id
        if has_residual_producer and residual is not None:
            residual_targets.add(op.op_id)
            removed.add(residual.op_id)
        if exposed:
            ports[norm.op_id] = exposed
    if not replacements:
        return list(ops)
    aliases = {**{old: old for old in replacements}, **removed_map}
    removed_ids = set(removed_map)
    result: list[OpSpec] = rewire_replacements(
        ops, replacements=replacements, aliases=aliases, removed=removed_ids, ports=ports,
    )
    result = attach_quantized_ports(result, replacements)
    return residual_norm(result, None, capture_state=capture_state, targets=residual_targets)


def _can_absorb_residual(
    residual: OpSpec | None, norm: OpSpec, users: Mapping[str, list[str]], positions: Mapping[str, int],
    removed: Collection[str], capture_state: _CapturePartition | None,
    values_by_id: Mapping[str, tuple[LoweringValue, ...]], *, consumer_position: int,
) -> bool:
    return (
        residual is not None and not residual.plan_required and residual.recipe == "residual_add"
        and len(residual.deps) == _BINARY_RESIDUAL_INPUTS and residual.op_id not in removed
        and bool(values_by_id[residual.op_id]) and bool(values_by_id[norm.op_id])
        and norm.stage == residual.stage and norm.stream == residual.stream
        and math.prod(norm.local_shape) == math.prod(residual.local_shape)
        and all(user == norm.op_id or positions[user] >= consumer_position for user in users[residual.op_id])
        and _capture_state(norm, capture_state) == _capture_state(residual, capture_state)
    )


def residual_norm(
    ops: Sequence[OpSpec], _: str | Software | None, *,
    capture_state: _CapturePartition | None = None, targets: Collection[str] | None = None,
) -> list[OpSpec]:
    by_id, users = {op.op_id: op for op in ops}, _users(ops)
    positions = {op.op_id: idx for idx, op in enumerate(ops)}
    values_by_id = _value_map(ops)
    replacements: dict[str, OpSpec] = {}
    residual_map: dict[str, str] = {}
    ports: dict[str, str] = {}
    removed: set[str] = set()
    for norm in ops:
        if targets is not None and norm.op_id not in targets:
            continue
        native = norm.execution.lowering.native_implementation
        rebindable_native_norm = (
            norm.family == "rmsnorm_quant" and native.present
            and native.value.abi_id.value_or("") == "RmsNormDynamicMxQuant"
        )
        if (norm.plan_required or (native.present and not rebindable_native_norm)
                or norm.family not in {"rmsnorm", "rmsnorm_quant"}):
            continue
        residual_dep, gamma_dep = _resolve_residual_norm_dep(norm, by_id, users, rebindable_native_norm)
        residual = by_id.get(residual_dep) if residual_dep is not None else None
        if residual is None or not _can_absorb_residual(residual, norm, users, positions, removed, capture_state, values_by_id,
                                    consumer_position=positions[norm.op_id]):
            continue
        norm_vector_ops = norm.vector_ops
        operands = norm.execution.operands.value_or(OperandExecutionDeclaration())
        prior_norm = operands.native_norm_vector_ops
        prior_quant = operands.native_norm_quant_vector_ops
        if (
            rebindable_native_norm and prior_norm.present and prior_quant.present
            and norm.vector_ops == prior_norm.value + prior_quant.value + operands.native_norm_extra_vector_ops.value_or(0.0)
        ):
            rows, width = norm.local_shape
            groups = math.ceil(width / norm.quant.activation_group_size.value)
            component = _generic_norm_quant_work(rows, width, groups)
            norm_vector_ops = norm.vector_ops - prior_quant.value + component
        res_in = producer_input_values(residual, values_by_id)
        norm_in = producer_input_values(
            replace(norm, deps=(residual.op_id,)) if gamma_dep is not None else norm,
            values_by_id,
        )
        if _same_representation(residual, res_in) and _same_representation(norm, norm_in):
            read = residual.mte2_bytes + norm.mte2_bytes - residual.mte3_bytes
        else:
            read = (_access_read(res_in, residual.mte2_bytes) + _parameter_read_bytes(residual)
                    + _access_read(norm_in, norm.mte2_bytes) + _parameter_read_bytes(norm)
                    - residual.mte3_bytes)
        write = norm.mte3_bytes + residual.mte3_bytes
        quantized = norm.family == "rmsnorm_quant"
        generated_outputs = produced_values(norm, materialized=True)
        outputs = tuple(
            _output_geometry(value, "norm" if index == 0 and not quantized else str(value["output"]))
            for index, value in enumerate(generated_outputs)
        ) + (_output_geometry(values_by_id[residual.op_id][0], "residual"),)
        returned = tuple(dict.fromkeys((*norm.returns, "residual"), False))
        execution = fold_fusion_execution(norm, (residual, norm), implementation="residual_norm")
        boundary = execution.fusion.fusion_boundary.value
        ext_outs = ("residual",) + (("norm",) if not quantized or "norm" in norm.returns else ())
        lowering, pointwise = execution.lowering, execution.pointwise
        if gamma_dep is not None:
            pointwise = replace(pointwise, norm_weight_offset=by_id[gamma_dep].quant.weight_offset)
        if rebindable_native_norm:
            lowering = replace(lowering, native_implementation=EMPTY_SLOT, native_source=EMPTY_SLOT, native_kind=EMPTY_SLOT)
            operands = replace(
                operands, native_norm_vector_ops=EMPTY_SLOT, native_norm_quant_vector_ops=EMPTY_SLOT,
                native_norm_extra_vector_ops=EMPTY_SLOT,
            )
        replacements[norm.op_id] = replace(
            norm, deps=residual.deps,
            family="add_rmsnorm_quant" if quantized else "add_rmsnorm",
            recipe="add_rmsnorm_quantize" if quantized else "add_rmsnorm",
            vector_ops=residual.vector_ops + norm_vector_ops,
            mte2_bytes=read, mte3_bytes=write, hbm_bytes=read + write, returns=returned,
            ports=replace(norm.ports, primary_output=Slot.of(PortName("payload" if quantized else "norm")),
                          tensor_outputs=outputs, input_bindings=residual.ports.input_bindings),
            execution=replace(
                execution, pointwise=pointwise, lowering=lowering,
                operands=Slot.of(replace(operands, parameter_read_bytes=_parameter_reads(residual, norm))),
                fusion=replace(execution.fusion, fusion_boundary=Slot.of(replace(boundary, external_outputs=ext_outs))),
            ),
        )
        semantics = norm.semantics.value if norm.semantics.present else None
        if isinstance(semantics, NormPointwiseSemantics) and semantics.gamma_offset == 1.0:
            replacements[norm.op_id] = replacements[norm.op_id].with_semantics(replace(
                semantics, op_kind="add_rmsnorm", residual_order="pre_add_emit_both",
            ))
        removed.add(residual.op_id)
        if gamma_dep is not None:
            removed.add(gamma_dep)
        residual_map[residual.op_id] = norm.op_id
        ports[residual.op_id] = "residual"
    if not replacements:
        return list(ops)
    aliases = {**{old: old for old in replacements}, **residual_map}
    result: list[OpSpec] = rewire_replacements(ops, replacements=replacements, aliases=aliases, removed=removed, ports=ports)
    rewritten: list[OpSpec] = attach_quantized_ports(result, replacements)
    return rewritten


__all__ = ("_norm_quant_domain", "norm_quant", "residual_norm")
