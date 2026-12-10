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

from mindie_agent.sim.hub.abi_resolver import _GROUPED_SWIGLU_RECIPE
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    PortName,
    parse_dtype_code,
    parse_optional_dtype_code,
)
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.leaf_linkage import ScalePlaneKind, TensorPortContract
from mindie_agent.sim.ir.leaf_specs import MxQuantEpilogueParams, mx_quant_terms, vector_cast
from mindie_agent.sim.ir.op_contracts import OpPortContract
from mindie_agent.sim.ir.op_domain_contracts import (
    ExpertAssignmentLedger,
    FusionBoundaryDeclaration,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_extended_contracts import MatrixExecutionDeclaration
from mindie_agent.sim.ir.op_semantics import (
    NormPointwiseSemantics,
    OpAlgebraicSemantics,
    VectorSemantics,
    VectorTermBinding,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.fusion_regions import fold_fusion_execution
from mindie_agent.sim.prediction.rewrite_mhc_rules import users_map
from mindie_agent.sim.prediction.ssa_builder import bit_affine_index_map
from mindie_agent.sim.prediction.values.rewrite import attach_quantized_ports, rewire_replacements
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.tensors import TensorLayout

from .moe_fusion_declarations import _normalize_abi_dtype
from .moe_router_builders import _DEQUANT_SITU, _SWIGLU_QUANT, MX32_SCALE_GROUP, NO_PORTS

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from mindie_agent.sim.prediction.values.typed import LoweringValue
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
_SWIGLU_QUANT_MAX_N = 8192
_SWIGLU_QUANT_N_ALIGNMENT = 2
_SWIGLU_GROUP_QUANT = "_C_ascend.npu_swiglu_group_quant"
_SWIGLU_GROUP_QUANT_INPUT_DTYPES = frozenset({"bf16"})
_SWIGLU_GROUP_QUANT_OUTPUT_DTYPES = frozenset({"fp8_e4m3fn"})
_SWIGLU_GROUP_QUANT_RANK = 2
_SWIGLU_GROUP_QUANT_X_ALIGN = 128
_MXFP4_WEIGHT_FORMATS = frozenset({"mxfp4", "fp4_e2m1", "fp4_e1m2"})


_SITU_INT8_INPUT_DTYPES = frozenset({"int8", "int32"})


_GMM_GATE_UP_RECIPES = frozenset({"grouped_gate_up", "grouped_expert_gemm", "balanced_grouped_gate_up"})


_FUSED_ACT_QUANT_RECIPES = frozenset({"swiglu_quantize", "situ_quantize"})


_FUSED_ACT_QUANT_KERNELS = frozenset({"npu_swiglu_mx_quant", _SWIGLU_QUANT, _DEQUANT_SITU})


def _fused_output_ports(
    gate_ports: OpPortContract,
    tail_ports: OpPortContract,
    *,
    output_layout: Slot[TensorLayoutDeclaration],
    tensor_outputs: tuple[TensorGeometry, ...],
) -> OpPortContract:
    """Reconstruct fused output ports without carrying stale legacy shape slots."""
    return OpPortContract(
        input_bindings=gate_ports.input_bindings,
        retained_ports=gate_ports.retained_ports,
        control_edges=gate_ports.control_edges,
        alias_of=gate_ports.alias_of,
        activation_producer=gate_ports.activation_producer,
        payload_producer=gate_ports.payload_producer,
        topk_ids_producer=gate_ports.topk_ids_producer,
        primary_output=tail_ports.primary_output,
        source_input=gate_ports.source_input,
        source_output=gate_ports.source_output,
        published_call_output=tail_ports.published_call_output,
        input_rows=gate_ports.input_rows,
        input_tensor_count=gate_ports.input_tensor_count,
        output_count=gate_ports.output_count,
        materialized=gate_ports.materialized,
        component_exit=gate_ports.component_exit,
        materialization=gate_ports.materialization,
        materialization_reason=gate_ports.materialization_reason,
        layout_b=gate_ports.layout_b,
        layout_key=gate_ports.layout_key,
        layout_query=gate_ports.layout_query,
        source_layout=gate_ports.source_layout,
        target_layout=gate_ports.target_layout,
        output_layout=output_layout,
        native_tensor_view=gate_ports.native_tensor_view,
        native_tensor_views=gate_ports.native_tensor_views,
        tensor_inputs=gate_ports.tensor_inputs,
        tensor_outputs=tensor_outputs,
        source_views=gate_ports.source_views,
        compact_indices_shape=gate_ports.compact_indices_shape,
        vision_slice_shape=gate_ports.vision_slice_shape,
        vision_slice_start=gate_ports.vision_slice_start,
        outputs=gate_ports.outputs,
        kv_ports=gate_ports.kv_ports,
        request_shapes=gate_ports.request_shapes,
        packed_projection_slices=gate_ports.packed_projection_slices,
        input_port_versions=gate_ports.input_port_versions,
        output_port_aliases=gate_ports.output_port_aliases,
        producer_link=gate_ports.producer_link,
        affine_realizations=gate_ports.affine_realizations,
    )


def grouped_swiglu_candidate(
    gate: OpSpec, tail: OpSpec, members: Sequence[OpSpec], outputs: tuple[LoweringValue, ...],
    matrix: MatrixExecutionDeclaration, epilogue: MxQuantEpilogueParams, scale_plane: ScalePlaneKind,
    *, clipped_activation: Slot[OpAlgebraicSemantics],
) -> OpSpec:
    payload, _ = outputs
    execution = fold_fusion_execution(gate, members, implementation=_GROUPED_SWIGLU_RECIPE)
    precision = replace(gate.precision_abi.value, output_dtype=payload["dtype"])
    quant = gate.quant
    read = gate.mte2_bytes
    if precision.linear_method == "mx_fp8" and precision.weight_layout == "fp8_block1x32_fp8_e8m0":
        precision = replace(precision, weight_layout="FRACTAL_NZ")
    elif (precision.linear_method == "w8a8" and precision.weight_layout == "int8_per_channel"
          and precision.weight_quant.storage_scale_format.text_or("") == "fp32"
          and quant.matrix_epilogue.present and precision.weight_scale_bytes):
        scale_bytes = int(dtype_bytes("fp32"))
        column_bytes = quant.matrix_epilogue.value.column_scale_bytes
        scale_delta = column_bytes * (scale_bytes / precision.weight_scale_bytes - 1)
        precision = replace(precision, weight_layout="FRACTAL_NZ", weight_scale_dtype="fp32",
                            weight_scale_bytes=scale_bytes)
        packed = quant.packed_weight_bytes
        quant = replace(
            quant, weight_scale_format=Slot.of("fp32"), weight_scale_bytes=Slot.of(float(scale_bytes)),
            matrix_epilogue=Slot.of(replace(quant.matrix_epilogue.value, column_scale_bytes=column_bytes + scale_delta)),
            packed_weight_bytes=Slot.of(math.ceil(packed.value + scale_delta)) if packed.present else packed,
        )
        read += scale_delta
    payload_shape = tuple(payload["logical_shape"])
    payload_storage = tuple(payload["storage_shape"])
    out_layout = (
        tail.ports.output_layout
        if tail.ports.output_layout.present
        else Slot.of(TensorLayoutDeclaration(
            shape=Slot.of(payload_shape), storage_shape=Slot.of(payload_storage),
        ))
    )
    fused_outputs = tuple(
        TensorGeometry(
            PortName(str(value["output"])), Slot.of(DTypeCode(value["dtype"])),
            Slot.of(tuple(value["logical_shape"])),
        )
        for value in outputs
    )
    return replace(
        gate, op_id=tail.op_id, recipe=_GROUPED_SWIGLU_RECIPE, returns=tail.returns,
        semantics=clipped_activation if clipped_activation.present else gate.semantics,
        ports=_fused_output_ports(
            gate.ports, tail.ports, output_layout=out_layout, tensor_outputs=fused_outputs,
        ),
        precision_abi=Slot.of(precision),
        quant=replace(quant, output_format=tail.quant.output_format,
                      output_dtype=tail.quant.output_dtype, precision_abi_signature=Slot.of(precision.abi_signature)),
        execution=replace(execution, matrix=Slot.of(replace(
            matrix, variant=Slot.of("grouped_swiglu_quant"), mx_quant=Slot.of(replace(
                epilogue, epilogue_activation="swiglu",
                epilogue_quant_dtype=parse_optional_dtype_code(payload["dtype"]),
                epilogue_scale_plane=scale_plane,
            )),
        ))),
        vector_ops=sum(op.vector_ops for op in members),
        hbm_bytes=read + tail.mte3_bytes, mte2_bytes=read, mte3_bytes=tail.mte3_bytes,
    )


def _swiglu_group_quant_semantics(act: OpSpec, quant: OpSpec, source_dtype: str) -> VectorSemantics:
    """Build typed VectorSemantics for A5 MXFP ``SwigluGroupQuant``."""
    rows, width = int(quant.local_shape[0]), int(quant.local_shape[1])
    shape = (rows, width)
    packed_shape = (rows, _SWIGLU_QUANT_N_ALIGNMENT * width)
    packed_layout = TensorLayout.contiguous(packed_shape)
    in_dtype_name = act.dtype or source_dtype
    if not in_dtype_name:
        raise ModelingError(f"swiglu_group_quant_source_dtype_missing:{quant.op_id}")
    out_dtype_name = quant.quant.output_format.text_or(quant.dtype)
    if not out_dtype_name:
        raise ModelingError(f"swiglu_group_quant_output_dtype_missing:{quant.op_id}")
    in_dtype = parse_dtype_code(in_dtype_name)
    out_dtype = parse_dtype_code(out_dtype_name)
    fp32 = DTypeCode.FP32
    scale_shape = quant.quant.activation_scale_shape.value_or(())
    if not scale_shape or math.prod(scale_shape) != math.prod(shape) // MX32_SCALE_GROUP:
        scale_shape = (rows, width // MX32_SCALE_GROUP)
    packed_bytes = int(math.prod(packed_shape) * dtype_bytes(in_dtype.value))
    payload_bytes = int(math.prod(shape) * dtype_bytes(out_dtype.value))
    scale_bytes = int(math.prod(scale_shape) * dtype_bytes(DTypeCode.FP8_E8M0.value))
    source = TensorPortContract("packed", "ND", in_dtype, packed_shape, packed_shape, packed_bytes, packed_bytes)
    payload = TensorPortContract("payload", "ND", out_dtype, shape, shape, payload_bytes, payload_bytes)
    scales = TensorPortContract(
        "activation_scales", "ND", DTypeCode.FP8_E8M0, scale_shape, scale_shape, scale_bytes, scale_bytes,
    )
    terms: list[VectorTermBinding] = []
    for index, branch in enumerate(("gate", "up")):
        name = branch if in_dtype == fp32 else f"{branch}_narrow"
        terms.append(VectorTermBinding(
            name, "indexed_move", "slice", ("packed",), shape, in_dtype,
            source_index=(
                Slot.of(bit_affine_index_map(packed_layout.narrow(-1, index * width, width), in_dtype))
                if rows else EMPTY_SLOT
            ),
        ))
        if in_dtype != fp32:
            terms.append(vector_cast(branch, name, shape, in_dtype, fp32))
    terms.extend((
        VectorTermBinding("gate_sigmoid", "unary", "sigmoid", ("gate",), shape, fp32),
        VectorTermBinding("gate_silu", "binary", "mul", ("gate", "gate_sigmoid"), shape, fp32),
        VectorTermBinding("swiglu_product", "binary", "mul", ("gate_silu", "up"), shape, fp32),
    ))
    terms.extend(mx_quant_terms(
        "swiglu_product", shape, scale_shape, out_dtype, MX32_SCALE_GROUP, input_dtype=fp32,
    ))
    return VectorSemantics(
        ((PortName("packed"), source),),
        tuple(terms),
        ((PortName("mx_payload"), payload), (PortName("mx_scales"), scales)),
        independent_rows=rows,
    )


def _resolve_activation_quant_abi(
    act: OpSpec, quant: OpSpec, source_dtype: str, *, gate: Slot[OpSpec] = EMPTY_SLOT,
) -> str:
    """Return the modeled standalone fused activation-quantizer symbol."""
    precision = quant.quant
    in_fmt = _normalize_abi_dtype(str(act.dtype or source_dtype or ""))
    out_fmt = _normalize_abi_dtype(str(precision.output_format.text_or("") or quant.dtype or ""))
    scale_fmt = _normalize_abi_dtype(str(
        precision.activation_scale_format.text_or("") or precision.scale_format.text_or("")
    ))
    is_mxfp4_routed = (
        act.recipe == "grouped_swiglu"
        and gate.present
        and gate.value.quant.weight_format.text_or("") in _MXFP4_WEIGHT_FORMATS
    )
    if (act.family == "swiglu"
            and in_fmt in _SWIGLU_GROUP_QUANT_INPUT_DTYPES
            and out_fmt in _SWIGLU_GROUP_QUANT_OUTPUT_DTYPES
            and scale_fmt in _MX_SCALE_DTYPES
            and precision.activation_group_size.value_or(0) == MX32_SCALE_GROUP
            and len(quant.local_shape) == _SWIGLU_GROUP_QUANT_RANK
            and quant.local_shape[-1] > 0
            and (_SWIGLU_QUANT_N_ALIGNMENT * quant.local_shape[-1]) % _SWIGLU_GROUP_QUANT_X_ALIGN == 0
            and (is_mxfp4_routed
                 or act.execution.moe.ffn_category.text_or("") == "shared_expert")):
        return _SWIGLU_GROUP_QUANT
    if out_fmt != "int8" or scale_fmt not in {"fp32", ""}:
        return ""
    if (act.family == "swiglu" and in_fmt in _SWIGLU_INT8_INPUT_DTYPES and quant.local_shape
            and 0 < quant.local_shape[-1] <= _SWIGLU_QUANT_MAX_N
            and quant.local_shape[-1] % _SWIGLU_QUANT_N_ALIGNMENT == 0
            and precision.activation_group_size.value_or(0) in {0, quant.local_shape[-1]}):
        return _SWIGLU_QUANT
    if act.family == "situ" and in_fmt in _SITU_INT8_INPUT_DTYPES:
        return _DEQUANT_SITU
    return ""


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
        if (act is None or act.plan_required or act.source_boundary or act.family not in {"swiglu", "situ"}
                or limit > 0.0
                or act.stage != quant.stage or act.stream != quant.stream):
            continue
        if users[act.op_id] != [quant.op_id]:
            continue
        gate_op = by_id.get(act.deps[0]) if act.deps else None
        gate = Slot.of(gate_op) if gate_op is not None else EMPTY_SLOT
        fused_kernel = _resolve_activation_quant_abi(act, quant, source_dtype, gate=gate)
        if not fused_kernel:
            continue
        if (act.family == "swiglu"
                and act.execution.moe.ffn_category.text_or("") == "shared_expert"
                and fused_kernel != _SWIGLU_GROUP_QUANT):
            continue
        read = float(act.mte2_bytes)
        write = float(quant.mte3_bytes)
        boundary = FusionBoundaryDeclaration(
            implementation=Slot.of("activation_quant"), native=Slot.of(SymbolName(fused_kernel)),
            replaced_occurrences=(act.op_id, quant.op_id), output_ports=(PortName("payload"),),
        )
        lowering = replace(
            quant.execution.lowering, kernel=Slot.of(SymbolName(fused_kernel)), active_aivs=EMPTY_SLOT,
        )
        fusion = replace(
            quant.execution.fusion, member_recipes=(act.family, "quantize"), transform_boundary=Slot.of(boundary),
        )
        fused_semantics = (
            Slot.of(_swiglu_group_quant_semantics(act, quant, source_dtype))
            if fused_kernel == _SWIGLU_GROUP_QUANT
            else quant.semantics
        )
        replacements[quant.op_id] = replace(
            quant, deps=act.deps, family="quantize", recipe=f"{act.family}_quantize",
            vector_ops=float(act.vector_ops) + float(quant.vector_ops),
            mte2_bytes=read, mte3_bytes=write, hbm_bytes=read + write,
            semantics=fused_semantics,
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
        if (tail.execution.lowering.kernel == Slot.of(SymbolName(_SWIGLU_GROUP_QUANT))
                and gate.quant.weight_format.text_or("") in _MXFP4_WEIGHT_FORMATS):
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
