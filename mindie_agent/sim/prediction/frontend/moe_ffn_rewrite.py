# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Rewrite expert activation and projection operators."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol

from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import PortName
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.op_domain_contracts import (
    ExpertAssignmentLedger,
    FusionBoundaryDeclaration,
)
from mindie_agent.sim.ir.op_extended_contracts import MatrixExecutionDeclaration
from mindie_agent.sim.ir.op_semantics import NormPointwiseSemantics
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.mx_quant_matrix import (
    SWIGLU_MX_AIV_UNITS,
    SWIGLU_MX_GROUP,
)
from mindie_agent.sim.prediction.rewrite_mhc_rules import users_map
from mindie_agent.sim.prediction.values.rewrite import attach_quantized_ports, rewire_replacements
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes

from .moe_fusion_declarations import _normalize_abi_dtype
from .moe_router_builders import _DEQUANT_SITU, _SWIGLU_QUANT, MX32_SCALE_PAIR, NO_PORTS

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from mindie_agent.sim.schema.operators import OpSpec
    from mindie_agent.sim.schema.stack import StackPairs

    class _LocalExpertRows(Protocol):
        @property
        def local_expert_rows(self) -> tuple[int, ...]: ...

    class _RewireReplacements(Protocol):
        def __call__(
            self, ops: Iterable[OpSpec], /, *, replacements: Mapping[str, OpSpec],
            aliases: Mapping[str, str], removed: Iterable[str],
            ports: Mapping[str, str | int | Mapping[str | int, str | int]],
        ) -> list[OpSpec]: ...


_rewire_replacements: _RewireReplacements = rewire_replacements
_attach_quantized_ports: Callable[[Sequence[OpSpec], dict[str, OpSpec]], list[OpSpec]] = attach_quantized_ports


def routed_expert_work(
    op: OpSpec, *, n: int, k: int, weights: float, weight_kind: str, local_rows: float,
    active_experts: float, local_experts: int, local_ep_rank: int,
    routing_realization: _LocalExpertRows | None,
    routing_metadata: StackPairs, balanced: bool, routing_valid_tokens: int,
    matrix_capacity_rows: int | None = None,
    assignment_ledger: Slot[ExpertAssignmentLedger] = EMPTY_SLOT,
) -> OpSpec:
    """Scale one aggregated expert matrix to the activated group-list rows."""
    fraction = local_rows / op.local_shape[0]
    read = (op.mte2_bytes - weights) * fraction + weights
    write = op.mte3_bytes * fraction
    group_rows = routing_realization.local_expert_rows if routing_realization is not None else ()
    mapping = "aggregate_experts"
    if routing_realization is not None:
        mapping = "integer_expert_groups" if len(set(group_rows) - {0}) > 1 else "equal_expert_groups"
    capacity = matrix_capacity_rows
    if capacity is None:
        raw_capacity = next((value for key, value in reversed(routing_metadata)
                             if key == "matrix_capacity_rows"), 0)
        if type(raw_capacity) is not int:
            raise ModelingError("matrix_capacity_rows_must_be_integer")
        capacity = raw_capacity
    matrix = op.execution.matrix.value_or(MatrixExecutionDeclaration())
    matrix = replace(matrix, matrix_capacity_rows=Slot.of(capacity) if capacity else EMPTY_SLOT,
                     routed_rows=Slot.of(int(local_rows)))
    if capacity > local_rows:
        # The native eager allocation is larger than the activated group-list
        # rows. Keep active matrix_m in local_shape and the allocation in
        # padded/capacity geometry; the matrix work above is charged only on
        # the activated rows.
        matrix = replace(
            matrix, matrix_input_capacity_shape=Slot.of((capacity, k)),
            matrix_output_capacity_shape=Slot.of((capacity, n)),
        )
        padded_shape = (capacity, *op.padded_shape[1:])
    else:
        padded_shape = op.padded_shape
    # Packed-weight dequantization follows the active weight bytes already
    # selected for this occurrence; only row-dependent vector work scales with
    # the activated row fraction.
    quant = op.quant
    weight_dequant_ops = quant.dequant_ops_per_weight.value_or(0.0) * quant.dequant_weight_elements.value_or(0.0)
    row_ops = max(0.0, float(op.vector_ops) - weight_dequant_ops)
    typed_epilogue = quant.matrix_epilogue
    if typed_epilogue.present:
        typed_epilogue = Slot.of(replace(
            typed_epilogue.value, row_scale_bytes=typed_epilogue.value.row_scale_bytes * fraction,
            operations_per_output=typed_epilogue.value.operations_per_output * fraction,
        ))
    scale_bytes = quant.activation_scale_bytes
    if scale_bytes.present:
        scale_bytes = Slot.of(scale_bytes.value * fraction)
    moe = replace(
        op.execution.moe, routed_weight_read_bytes=Slot.of(weights), expert_slot_weight_kind=Slot.of(op_enums.parse_expert_slot_weight_kind(weight_kind)),
        assignment_ledger=assignment_ledger, expected_active_experts=Slot.of(active_experts),
        routing_valid_tokens=Slot.of(routing_valid_tokens),
        routing_basis=Slot.of(op_enums.parse_moe_routing_basis(assignment_ledger.value.basis)) if assignment_ledger.present else op.execution.moe.routing_basis,
    )
    lowering = replace(
        op.execution.lowering, matrix_mapping_domain=Slot.of(op_enums.parse_matrix_mapping_domain(mapping)),
        matrix_weight_bank_groups=Slot.of(local_experts), matrix_group_rows=group_rows,
        matrix_groups=Slot.of(int(active_experts)) if routing_realization is not None else EMPTY_SLOT,
    )
    return replace(
        op, flops=2 * local_rows * n * k, hbm_bytes=read + write,
        vector_ops=row_ops * fraction + weight_dequant_ops, mte2_bytes=read, mte3_bytes=write,
        padded_shape=padded_shape, recipe=("balanced_" + op.recipe) if balanced else op.recipe,
        quant=replace(quant, activation_scale_bytes=scale_bytes, matrix_epilogue=typed_epilogue),
        sharding=replace(op.sharding, ep_rank=Slot.of(local_ep_rank)),
        execution=replace(op.execution, moe=moe, lowering=lowering, matrix=Slot.of(matrix)),
    )


_MX_QUANT_DTYPES = frozenset({"fp8_e4m3fn", "fp8_e5m2", "fp4_e2m1", "fp4_e1m2"})


_MX_FP4_DTYPES = frozenset({"fp4_e2m1", "fp4_e1m2"})


_MX_SCALE_DTYPES = frozenset({"fp8_e8m0", "e8m0", "uint8"})


_SWIGLU_INT8_INPUT_DTYPES = frozenset({"bf16", "fp16"})


_SITU_INT8_INPUT_DTYPES = frozenset({"int8", "int32"})


_GMM_GATE_UP_RECIPES = frozenset({"grouped_gate_up", "grouped_expert_gemm", "balanced_grouped_gate_up"})


_FUSED_ACT_QUANT_RECIPES = frozenset({"swiglu_quantize", "situ_quantize"})


_FUSED_ACT_QUANT_KERNELS = frozenset({"npu_swiglu_mx_quant", _SWIGLU_QUANT, _DEQUANT_SITU})


def _resolve_activation_quant_abi(
    act: OpSpec, quant: OpSpec, source_dtype: str,
) -> tuple[str, Slot[int]] | None:
    """Return the matching fused kernel and its declared active AIV count."""
    precision = quant.quant
    in_fmt = _normalize_abi_dtype(str(act.dtype or source_dtype or ""))
    out_fmt = _normalize_abi_dtype(str(precision.output_format.text_or("") or quant.dtype or ""))
    scale_fmt = _normalize_abi_dtype(str(
        precision.activation_scale_format.text_or("") or precision.scale_format.text_or("")
    ))
    group_size = precision.activation_group_size.value_or(0)
    if act.family == "swiglu":
        if (out_fmt in _MX_QUANT_DTYPES
                and in_fmt in _SWIGLU_INT8_INPUT_DTYPES
                and group_size == SWIGLU_MX_GROUP
                and scale_fmt in _MX_SCALE_DTYPES):
            if len(act.local_shape) < 2 or tuple(act.local_shape) != tuple(quant.local_shape):
                return None
            leading = tuple(int(d) for d in quant.local_shape[:-1])
            rows = math.prod(leading)
            width = int(quant.local_shape[-1])
            if rows <= 0 or width <= 0:
                return None
            expected_scale_tail = (math.ceil(width / MX32_SCALE_PAIR), 2)
            expected_scale_bytes = rows * expected_scale_tail[0] * 2
            scale_shape = precision.activation_scale_shape.value_or(())
            if (precision.activation_scale_shape.present
                    and scale_shape != (*leading, *expected_scale_tail)):
                return None
            scale_bytes = precision.activation_scale_bytes.value_or(0.0)
            if (precision.activation_scale_bytes.present
                    and scale_bytes != expected_scale_bytes):
                return None
            payload_row = math.ceil(width / 2) if out_fmt in _MX_FP4_DTYPES else width
            if float(quant.mte3_bytes) > 0.0 and float(quant.mte3_bytes) < rows * payload_row + expected_scale_bytes:
                return None
            if (float(act.mte2_bytes) > 0.0
                    and float(act.mte2_bytes) < rows * 2 * width * dtype_bytes(in_fmt)):
                return None
            return "npu_swiglu_mx_quant", Slot.of(SWIGLU_MX_AIV_UNITS)
        if out_fmt == "int8" and in_fmt in _SWIGLU_INT8_INPUT_DTYPES and scale_fmt in {"fp32", ""}:
            return (_SWIGLU_QUANT, EMPTY_SLOT)
        return None
    if act.family == "situ":
        if out_fmt == "int8" and in_fmt in _SITU_INT8_INPUT_DTYPES and scale_fmt in {"fp32", ""}:
            return (_DEQUANT_SITU, EMPTY_SLOT)
        return None
    return None


def activation_quant_fusion(ops: Sequence[OpSpec], source_dtype: str) -> list[OpSpec]:
    """Fuse activation + ``dynamic_quantize`` only when activation & quant ABI match."""
    by_id, users = {op.op_id: op for op in ops}, users_map(ops)
    replacements: dict[str, OpSpec] = {}
    removed: set[str] = set()
    aliases: dict[str, str] = {}
    for quant in ops:
        if quant.plan_required or quant.family != "quantize" or len(quant.deps) != 1:
            continue
        act = by_id.get(quant.deps[0])
        semantics = act.semantics.value if act is not None and act.semantics.present else None
        limit = (
            semantics.activation.clamp_limit.value_or(0.0) if isinstance(semantics, NormPointwiseSemantics)
            else 0.0
        )
        if (act is None or act.plan_required or act.family not in {"swiglu", "situ"}
                or limit > 0.0
                or act.stage != quant.stage or act.stream != quant.stream):
            continue
        if users[act.op_id] != [quant.op_id]:
            continue
        abi_match = _resolve_activation_quant_abi(act, quant, source_dtype)
        if abi_match is None:
            continue
        fused_kernel, active_aivs = abi_match
        read = float(act.mte2_bytes)
        write = float(quant.mte3_bytes)
        boundary = FusionBoundaryDeclaration(
            implementation=Slot.of("activation_quant"), native=Slot.of(SymbolName(fused_kernel)),
            replaced_occurrences=(act.op_id, quant.op_id), output_ports=(PortName("payload"),),
        )
        lowering = replace(
            quant.execution.lowering, kernel=Slot.of(SymbolName(fused_kernel)), active_aivs=active_aivs,
        )
        fusion = replace(
            quant.execution.fusion, member_recipes=(act.family, "quantize"), transform_boundary=Slot.of(boundary),
        )
        replacements[quant.op_id] = replace(
            quant, deps=act.deps, family="quantize", recipe=f"{act.family}_quantize",
            vector_ops=float(act.vector_ops) + float(quant.vector_ops),
            mte2_bytes=read, mte3_bytes=write, hbm_bytes=read + write,
            ports=replace(quant.ports, primary_output=Slot.of(PortName("payload"))),
            execution=replace(quant.execution, lowering=lowering, fusion=fusion),
        )
        removed.add(act.op_id)
        aliases[act.op_id] = quant.op_id
    if not replacements:
        return list(ops)
    full_aliases = {old: old for old in replacements}
    full_aliases.update(aliases)
    rewired = _rewire_replacements(
        ops, replacements=replacements, aliases=full_aliases,
        removed=removed, ports=NO_PORTS,
    )
    return _attach_quantized_ports(rewired, replacements)


def gmm_swiglu_quant_fusion(ops: Sequence[OpSpec], source_dtype: str) -> list[OpSpec]:
    """Keep the ``grouped_gemm`` activation payload on chip for the fused quant epilogue.

    The gate/up matrix phase stops writing its ``[M, 2*I]`` payload to HBM and the
    activation+quantize phase stops reading it back, while every Cube FLOP,
    scale epilogue and Vector OP is preserved.  A single submitted native kernel
    additionally requires a source-verified ``declared_native_fusion`` plan
    binding; this pass never fabricates that binding, so it models the traffic
    elimination without claiming an unverified launch reduction.
    """
    ops = activation_quant_fusion(ops, source_dtype)
    by_id, users = {op.op_id: op for op in ops}, users_map(ops)
    replacements: dict[str, OpSpec] = {}
    for tail in ops:
        if (tail.plan_required or tail.recipe not in _FUSED_ACT_QUANT_RECIPES
                or tail.family != "quantize" or len(tail.deps) != 1):
            continue
        prev_fused = tail.execution.fusion.member_recipes
        has_act_provenance = (
            (tail.execution.lowering.kernel.present
             and tail.execution.lowering.kernel.value.value in _FUSED_ACT_QUANT_KERNELS)
            or bool({"swiglu", "situ"} & set(prev_fused))
        )
        if not has_act_provenance:
            continue
        gate = by_id.get(tail.deps[0])
        if (gate is None or gate.plan_required or gate.family != "grouped_gemm"
                or gate.recipe not in _GMM_GATE_UP_RECIPES
                or gate.stage != tail.stage or gate.stream != tail.stream):
            continue
        if len(gate.local_shape) >= 2 and len(tail.local_shape) >= 2:
            gate_m = int(gate.local_shape[-3]) if len(gate.local_shape) >= 3 else int(gate.local_shape[0])
            gate_n = int(gate.local_shape[-2]) if len(gate.local_shape) >= 3 else int(gate.local_shape[1])
            tail_m = math.prod(int(d) for d in tail.local_shape[:-1])
            tail_n = int(tail.local_shape[-1])
            if gate_m != tail_m or gate_n != 2 * tail_n:
                continue
        if users[gate.op_id] != [tail.op_id]:
            continue
        if gate.op_id in replacements or tail.op_id in replacements:
            continue
        act_dtype = gate.quant.output_format.text_or("") or (tail.dtype or gate.dtype)
        if len(gate.local_shape) >= 2:
            gate_rows = int(gate.local_shape[-3]) if len(gate.local_shape) >= 3 else int(gate.local_shape[0])
            gate_cols = int(gate.local_shape[-2]) if len(gate.local_shape) >= 3 else int(gate.local_shape[1])
            intermediate_bytes = float(gate_rows * gate_cols * dtype_bytes(act_dtype))
        else:
            intermediate_bytes = min(float(gate.mte3_bytes), float(tail.mte2_bytes))
        eliminated_write = min(float(gate.mte3_bytes), intermediate_bytes)
        eliminated_read = min(float(tail.mte2_bytes), intermediate_bytes)
        new_gate_mte3 = max(0.0, float(gate.mte3_bytes) - eliminated_write)
        new_gate_hbm = max(0.0, float(gate.hbm_bytes) - eliminated_write)
        new_tail_mte2 = max(0.0, float(tail.mte2_bytes) - eliminated_read)
        new_tail_hbm = max(0.0, float(tail.hbm_bytes) - eliminated_read)
        replacements[gate.op_id] = replace(
            gate,
            mte3_bytes=new_gate_mte3,
            hbm_bytes=new_gate_hbm,
            execution=replace(
                gate.execution, fusion=replace(
                    gate.execution.fusion, activation_fusion_mode=Slot.of("declared_onchip_handoff"),
                ),
            ),
        )
        replacements[tail.op_id] = replace(
            tail, mte2_bytes=new_tail_mte2, hbm_bytes=new_tail_hbm,
            execution=replace(
                tail.execution, fusion=replace(
                    tail.execution.fusion, activation_fusion_mode=Slot.of("declared_onchip_handoff"),
                    member_recipes=("grouped_gemm", *(prev_fused or (tail.recipe,))),
                ),
            ),
        )
    if not replacements:
        return list(ops)
    return [replacements.get(op.op_id, op) for op in ops]


def moe_tail_residual_fusion(ops: Sequence[OpSpec], source_dtype: str) -> list[OpSpec]:
    """Fold MoE ``shared + routed`` elementwise combine into post-MoE ``residual_add`` (PR #21999)."""
    del source_dtype
    by_id, users = {op.op_id: op for op in ops}, users_map(ops)
    replacements: dict[str, OpSpec] = {}
    removed: set[str] = set()
    aliases: dict[str, str] = {}
    for res in ops:
        if res.recipe != "residual_add" or len(res.deps) != 2:
            continue
        comb = by_id.get(res.deps[0])
        if (comb is None or comb.plan_required or comb.family not in {"elementwise", "add"}
                or comb.recipe in {"residual_add"} or users[comb.op_id] != [res.op_id]
                or comb.stage != res.stage or comb.stream != res.stream
                or math.prod(comb.local_shape) != math.prod(res.local_shape)):
            continue
        # 3-way add (shared + routed + saved_residual): eliminates intermediate [T, H] write+read
        fused_read = max(0.0, float(comb.mte2_bytes) + float(res.mte2_bytes) - float(comb.mte3_bytes))
        fused_write = float(res.mte3_bytes)
        replacements[res.op_id] = replace(
            res,
            deps=tuple(dict.fromkeys((*comb.deps, res.deps[1]), False)),
            vector_ops=float(comb.vector_ops) + float(res.vector_ops),
            mte2_bytes=fused_read,
            mte3_bytes=fused_write,
            hbm_bytes=fused_read + fused_write,
            execution=replace(
                res.execution,
                fusion=replace(res.execution.fusion, transform_boundary=Slot.of(FusionBoundaryDeclaration(
                    implementation=Slot.of("moe_tail_residual"), replaced_occurrences=(comb.op_id, res.op_id),
                ))),
            ),
        )
        removed.add(comb.op_id)
        aliases[comb.op_id] = res.op_id
    if not replacements:
        return list(ops)
    full_aliases = {old: old for old in replacements}
    full_aliases.update(aliases)
    return _rewire_replacements(
        ops, replacements=replacements, aliases=full_aliases,
        removed=removed, ports=NO_PORTS,
    )
