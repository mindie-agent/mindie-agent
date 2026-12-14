# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""SSA rewrite passes for expert activation, grouped GEMM, and MoE tail fusion."""
from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol

from mindie_agent.sim.hub.abi_resolver import GROUPED_SWIGLU_RECIPE, is_shipping_abi_available
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    NodeId,
    PortName,
    parse_dtype_code,
    parse_optional_dtype_code,
)
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.graph_rewriter import PortRef, SubgraphRewriteSession
from mindie_agent.sim.ir.leaf_linkage import ScalePlaneKind, TensorPortContract
from mindie_agent.sim.ir.leaf_specs import MxQuantEpilogueParams, mx_quant_terms, vector_cast
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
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
from mindie_agent.sim.prediction import fusion_regions as fr
from mindie_agent.sim.prediction.ssa_builder import bit_affine_index_map
from mindie_agent.sim.prediction.values.typed import typed_value
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.tensors import TensorLayout

from .moe_fusion_declarations import _normalize_abi_dtype
from .moe_router_builders import _DEQUANT_SITU, _SWIGLU_QUANT, MX32_SCALE_GROUP

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindie_agent.sim.prediction.values.typed import LoweringValue
    from mindie_agent.sim.schema.stack import StackPairs

    class _LocalExpertRows(Protocol):
        @property
        def local_expert_rows(self) -> tuple[int, ...]: ...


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
_GROUPED_SITU_MSD_ABI = "GroupedMatmulSituQuantMsd"
_SITU_ACT_RANK = 2
_GMM_SHAPE_RANK = 3
_FUSED_ACT_QUANT_KERNELS = frozenset({"npu_swiglu_mx_quant", _SWIGLU_QUANT, _DEQUANT_SITU})
_ACT_QUANT_BOUNDARY_IMPL = Slot.of("activation_quant")


def _is_grouped_gate_up_node(node: LogicalOpNode) -> bool:
    if node.semantic_kind != "grouped_gemm":
        return False
    if node.execution.moe.expert_slot_weight_kind == Slot.of("gate_up"):
        return True
    if any(g.role.text_or("").startswith("grouped_gate_up") for g in node.execution.lowering.structure_subgraph_memberships):
        return True
    return node.execution.moe.expert_slot_weight_kind != Slot.of("down") and not node.execution.moe.expert_slot_weight_kind.present


def _is_grouped_swiglu_node(act: LogicalOpNode, gate: Slot[LogicalOpNode]) -> bool:
    if act.semantic_kind != "swiglu":
        return False
    if gate.present and gate.value.semantic_kind == "grouped_gemm":
        return True
    return any(g.role.text_or("").startswith("grouped_gate_up") for g in act.execution.lowering.structure_subgraph_memberships)


def _capacity_rows_logical(node: LogicalOpNode) -> int:
    if node.ports.output_layout.present:
        layout = node.ports.output_layout.value
        for slot in (layout.storage_shape, layout.shape):
            if slot.present and slot.value:
                return int(slot.value[0])
    matrix = node.execution.matrix
    if matrix.present and matrix.value.matrix_output_capacity_shape.present and matrix.value.matrix_output_capacity_shape.value:
        return int(matrix.value.matrix_output_capacity_shape.value[0])
    return 0


def _fused_output_ports(
    gate_ports: OpPortContract, tail_ports: OpPortContract, *,
    output_layout: Slot[TensorLayoutDeclaration], tensor_outputs: tuple[TensorGeometry, ...],
) -> OpPortContract:
    return replace(
        fr.strip_legacy_port_shapes(gate_ports),
        primary_output=tail_ports.primary_output, published_call_output=tail_ports.published_call_output,
        output_layout=output_layout, tensor_outputs=tensor_outputs,
    )


def routed_expert_work_logical(
    node: LogicalOpNode, *, n: int, k: int, weights: float, weight_kind: str, local_rows: float,
    active_experts: float, local_experts: int, local_ep_rank: int,
    routing_realization: _LocalExpertRows | None, routing_metadata: StackPairs,
    routing_valid_tokens: int, matrix_capacity_rows: int | None = None,
    assignment_ledger: Slot[ExpertAssignmentLedger] = EMPTY_SLOT,
) -> LogicalOpNode:
    """Scale one aggregated expert matrix node's typed routing/capacity contracts in SSA."""
    mat_sh = fr.node_matrix_shape(node)
    orig_rows = mat_sh[0] if mat_sh else (fr.node_primary_shape(node)[0] if fr.node_primary_shape(node) else 1)
    fraction = local_rows / orig_rows if orig_rows else 1.0
    group_rows = routing_realization.local_expert_rows if routing_realization is not None else ()
    mapping = (
        ("integer_expert_groups" if len(set(group_rows) - {0}) > 1 else "equal_expert_groups")
        if routing_realization is not None else "aggregate_experts"
    )
    capacity = matrix_capacity_rows
    if capacity is None:
        raw_capacity = next((value for key, value in reversed(routing_metadata) if key == "matrix_capacity_rows"), 0)
        if type(raw_capacity) is not int:
            raise ModelingError("matrix_capacity_rows_must_be_integer")
        capacity = raw_capacity
    matrix = replace(
        node.execution.matrix.value_or(MatrixExecutionDeclaration()),
        matrix_capacity_rows=Slot.of(capacity) if capacity else EMPTY_SLOT,
        routed_rows=Slot.of(int(local_rows)),
    )
    if capacity > local_rows:
        matrix = replace(matrix, matrix_input_capacity_shape=Slot.of((capacity, k)), matrix_output_capacity_shape=Slot.of((capacity, n)))
    quant = node.quant
    typed_epi = quant.matrix_epilogue
    if typed_epi.present:
        typed_epi = Slot.of(replace(
            typed_epi.value, row_scale_bytes=typed_epi.value.row_scale_bytes * fraction,
            operations_per_output=typed_epi.value.operations_per_output * fraction,
        ))
    scale_b = Slot.of(quant.activation_scale_bytes.value * fraction) if quant.activation_scale_bytes.present else quant.activation_scale_bytes
    moe = replace(
        node.execution.moe, routed_weight_read_bytes=Slot.of(weights),
        expert_slot_weight_kind=Slot.of(op_enums.parse_expert_slot_weight_kind(weight_kind)),
        assignment_ledger=assignment_ledger, expected_active_experts=Slot.of(active_experts),
        routing_valid_tokens=Slot.of(routing_valid_tokens),
        routing_basis=Slot.of(op_enums.parse_moe_routing_basis(assignment_ledger.value.basis)) if assignment_ledger.present else node.execution.moe.routing_basis,
    )
    lowering = replace(
        node.execution.lowering, matrix_mapping_domain=Slot.of(op_enums.parse_matrix_mapping_domain(mapping)),
        matrix_weight_bank_groups=Slot.of(local_experts), matrix_group_rows=group_rows,
        matrix_groups=Slot.of(int(active_experts)) if routing_realization is not None else EMPTY_SLOT,
    )
    return replace(
        node, quant=replace(quant, activation_scale_bytes=scale_b, matrix_epilogue=typed_epi),
        sharding=replace(node.sharding, ep_rank=Slot.of(local_ep_rank)),
        execution=replace(node.execution, moe=moe, lowering=lowering, matrix=Slot.of(matrix)),
    )


def grouped_swiglu_candidate_logical(
    gate: LogicalOpNode, tail: LogicalOpNode, members: Sequence[LogicalOpNode], outputs: tuple[LoweringValue, ...],
    matrix: MatrixExecutionDeclaration, epilogue: MxQuantEpilogueParams, scale_plane: ScalePlaneKind,
    *, clipped_activation: Slot[OpAlgebraicSemantics],
) -> LogicalOpNode:
    """Build a pure SSA fused grouped-GEMM + activation + quantize ``LogicalOpNode``."""
    payload, _ = outputs
    execution = fr.fold_fusion_execution_logical(gate, members, implementation=GROUPED_SWIGLU_RECIPE)
    payload_shape, payload_storage = tuple(payload["logical_shape"]), tuple(payload["storage_shape"])
    cap_rows = max(_capacity_rows_logical(gate), _capacity_rows_logical(tail))
    if payload_storage and cap_rows > int(payload_storage[0]):
        payload_storage = (cap_rows, *payload_storage[1:])
    out_layout = (
        Slot.of(TensorLayoutDeclaration(shape=Slot.of(payload_shape), storage_shape=Slot.of(payload_storage)))
        if payload_storage != tuple(payload["storage_shape"]) or not tail.ports.output_layout.present
        else tail.ports.output_layout
    )
    fused_outputs = tuple(
        TensorGeometry(
            PortName(str(v["output"])), Slot.of(DTypeCode(v["dtype"])), Slot.of(tuple(v["logical_shape"])),
            layout=(
                Slot.of(TensorLayoutDeclaration(shape=Slot.of(tuple(v["logical_shape"])), storage_shape=Slot.of(stor)))
                if (stor := payload_storage if idx == 0 else tuple(v["storage_shape"])) != tuple(v["logical_shape"])
                else EMPTY_SLOT
            ),
        )
        for idx, v in enumerate(outputs)
    )
    out_specs = tuple(
        TensorSpec(str(v["output"]), tuple(v["logical_shape"]), DTypeCode(v["dtype"]),
                   round(math.prod(tuple(v["logical_shape"])) * dtype_bytes(str(v["dtype"]))))
        for v in outputs
    )
    fused_ports = _fused_output_ports(gate.ports, tail.ports, output_layout=out_layout, tensor_outputs=fused_outputs)
    fused_quant = replace(gate.quant, output_format=tail.quant.output_format, output_dtype=tail.quant.output_dtype)
    if (fused_quant.linear_method == Slot.of("mx_fp8")
            and (fused_quant.weight_layout.text_or("") == "fp8_block1x32_fp8_e8m0"
                 or (fused_quant.weight_format == Slot.of(DTypeCode.FP8_E4M3)
                     and fused_quant.weight_scale_format == Slot.of(DTypeCode.FP8_E8M0)))):
        fused_ports = replace(fused_ports, layout_b=Slot.of("NZ"))
        fused_quant = replace(fused_quant, weight_layout=Slot.of("FRACTAL_NZ"))
    elif (fused_quant.linear_method == Slot.of("w8a8")
          and fused_quant.weight_format == Slot.of(DTypeCode.INT8)
          and not fused_quant.weight_block.present
          and fused_quant.matrix_epilogue.present
          and (wsb := fused_quant.weight_scale_bytes.value_or(0.0)) > 0.0):
        scale_bytes = int(dtype_bytes("fp32"))
        col_bytes = fused_quant.matrix_epilogue.value.column_scale_bytes
        scale_delta = col_bytes * (scale_bytes / wsb - 1.0)
        packed = fused_quant.packed_weight_bytes
        fused_ports = replace(fused_ports, layout_b=Slot.of("NZ"))
        fused_quant = replace(
            fused_quant,
            weight_layout=Slot.of("FRACTAL_NZ"),
            weight_scale_format=Slot.of(DTypeCode.FP32),
            weight_scale_bytes=Slot.of(float(scale_bytes)),
            matrix_epilogue=Slot.of(replace(fused_quant.matrix_epilogue.value, column_scale_bytes=col_bytes + scale_delta)),
            packed_weight_bytes=Slot.of(math.ceil(packed.value + scale_delta)) if packed.present else packed,
        )
    return replace(
        gate, op_id=tail.op_id, logical_outputs=out_specs,
        semantics=clipped_activation if clipped_activation.present else gate.semantics,
        ports=fused_ports,
        quant=fused_quant,
        execution=replace(execution, matrix=Slot.of(replace(
            matrix, variant=Slot.of("grouped_swiglu_quant"),
            mx_quant=Slot.of(replace(
                epilogue, epilogue_activation="swiglu",
                epilogue_quant_dtype=parse_optional_dtype_code(payload["dtype"]), epilogue_scale_plane=scale_plane,
            )),
        ))),
    )


def _swiglu_group_quant_semantics_logical(act: LogicalOpNode, quant: LogicalOpNode, source_dtype: str) -> VectorSemantics:
    q_sh = fr.node_primary_shape(quant)
    rows, width = int(q_sh[0]), int(q_sh[1])
    phys_rows = max(rows, _capacity_rows_logical(quant))
    shape, phys_shape = (rows, width), (phys_rows, width)
    packed_shape, phys_packed = (rows, _SWIGLU_QUANT_N_ALIGNMENT * width), (phys_rows, _SWIGLU_QUANT_N_ALIGNMENT * width)
    packed_layout = TensorLayout.contiguous(packed_shape)
    in_name = fr.node_primary_dtype(act).value or source_dtype
    if not in_name:
        raise ModelingError(f"swiglu_group_quant_source_dtype_missing:{quant.op_id}")
    out_name = quant.quant.output_format.text_or(fr.node_primary_dtype(quant).value)
    if not out_name:
        raise ModelingError(f"swiglu_group_quant_output_dtype_missing:{quant.op_id}")
    in_dt, out_dt, fp32 = parse_dtype_code(in_name), parse_dtype_code(out_name), DTypeCode.FP32
    scale_sh = quant.quant.activation_scale_shape.value_or(())
    if not scale_sh or math.prod(scale_sh) != math.prod(shape) // MX32_SCALE_GROUP:
        scale_sh = (rows, width // MX32_SCALE_GROUP)
    pb, qb, sb = int(math.prod(packed_shape) * dtype_bytes(in_dt.value)), int(math.prod(shape) * dtype_bytes(out_dt.value)), int(math.prod(scale_sh) * dtype_bytes(DTypeCode.FP8_E8M0.value))
    terms: list[VectorTermBinding] = []
    for idx, branch in enumerate(("gate", "up")):
        name = branch if in_dt == fp32 else f"{branch}_narrow"
        terms.append(VectorTermBinding(
            name, "indexed_move", "slice", ("packed",), shape, in_dt,
            source_index=Slot.of(bit_affine_index_map(packed_layout.narrow(-1, idx * width, width), in_dt)) if rows else EMPTY_SLOT,
        ))
        if in_dt != fp32:
            terms.append(vector_cast(branch, name, shape, in_dt, fp32))
    terms.extend((
        VectorTermBinding("gate_sigmoid", "unary", "sigmoid", ("gate",), shape, fp32),
        VectorTermBinding("gate_silu", "binary", "mul", ("gate", "gate_sigmoid"), shape, fp32),
        VectorTermBinding("swiglu_product", "binary", "mul", ("gate_silu", "up"), shape, fp32),
        *mx_quant_terms("swiglu_product", shape, scale_sh, out_dt, MX32_SCALE_GROUP, input_dtype=fp32),
    ))
    return VectorSemantics(
        ((PortName("packed"), TensorPortContract("packed", "ND", in_dt, packed_shape, phys_packed, pb, pb)),),
        tuple(terms),
        ((PortName("mx_payload"), TensorPortContract("payload", "ND", out_dt, shape, phys_shape, qb, qb)),
         (PortName("mx_scales"), TensorPortContract("activation_scales", "ND", DTypeCode.FP8_E8M0, scale_sh, scale_sh, sb, sb))),
        independent_rows=rows,
    )


def _resolve_activation_quant_abi_logical(
    act: LogicalOpNode, quant: LogicalOpNode, source_dtype: str, *, gate: Slot[LogicalOpNode] = EMPTY_SLOT,
) -> str:
    prec = quant.quant
    in_fmt = _normalize_abi_dtype(str(fr.node_primary_dtype(act).value or source_dtype or ""))
    out_fmt = _normalize_abi_dtype(str(prec.output_format.text_or("") or fr.node_primary_dtype(quant).value or ""))
    scale_fmt = _normalize_abi_dtype(str(prec.activation_scale_format.text_or("") or prec.scale_format.text_or("")))
    q_sh = fr.node_primary_shape(quant)
    grouped_sw = _is_grouped_swiglu_node(act, gate)
    is_mxfp4_routed = grouped_sw and gate.present and gate.value.quant.weight_format.text_or("") in _MXFP4_WEIGHT_FORMATS
    if (act.semantic_kind == "swiglu" and in_fmt in _SWIGLU_GROUP_QUANT_INPUT_DTYPES
            and out_fmt in _SWIGLU_GROUP_QUANT_OUTPUT_DTYPES and scale_fmt in _MX_SCALE_DTYPES
            and prec.activation_group_size.value_or(0) == MX32_SCALE_GROUP
            and len(q_sh) == _SWIGLU_GROUP_QUANT_RANK and q_sh[-1] > 0
            and (_SWIGLU_QUANT_N_ALIGNMENT * q_sh[-1]) % _SWIGLU_GROUP_QUANT_X_ALIGN == 0
            and (is_mxfp4_routed or act.execution.moe.ffn_category.text_or("") == "shared_expert")):
        return _SWIGLU_GROUP_QUANT
    if out_fmt != "int8" or scale_fmt not in {"fp32", ""}:
        return ""
    if (grouped_sw and in_fmt in _SWIGLU_INT8_INPUT_DTYPES and q_sh
            and 0 < q_sh[-1] <= _SWIGLU_QUANT_MAX_N and q_sh[-1] % _SWIGLU_QUANT_N_ALIGNMENT == 0
            and prec.activation_group_size.value_or(0) in {0, q_sh[-1]}):
        return _SWIGLU_QUANT
    if act.semantic_kind == "situ" and in_fmt in _SITU_INT8_INPUT_DTYPES:
        return _DEQUANT_SITU
    return ""


def activation_quant_fusion_logical(nodes: Sequence[LogicalOpNode], source_dtype: str) -> tuple[LogicalOpNode, ...]:
    """Fuse ``swiglu/situ -> dynamic_quantize`` on pure SSA ``LogicalOpNode``s."""
    work = tuple(nodes)
    by_id, users = {n.op_id: n for n in work}, fr.node_users_map(work)
    rewrites: list[tuple[LogicalOpNode, LogicalOpNode, LogicalOpNode]] = []
    fused_ids: set[str] = set()
    for quant in work:
        if quant.source_boundary or quant.semantic_kind != "quantize" or len(quant.data_deps) != 1:
            continue
        act = by_id.get(quant.data_deps[0])
        sem = act.semantics.value if act is not None and act.semantics.present else None
        limit = sem.activation.clamp_limit.value_or(0.0) if isinstance(sem, NormPointwiseSemantics) else 0.0
        if (act is None or act.source_boundary or act.semantic_kind not in {"swiglu", "situ"}
                or limit > 0.0 or act.stage != quant.stage or act.stream != quant.stream
                or users.get(act.op_id) != [quant.op_id]):
            continue
        gate_node = by_id.get(act.data_deps[0]) if act.data_deps else None
        fused_kernel = _resolve_activation_quant_abi_logical(act, quant, source_dtype, gate=Slot.of(gate_node) if gate_node else EMPTY_SLOT)
        if not fused_kernel or (act.semantic_kind == "swiglu" and act.execution.moe.ffn_category.text_or("") == "shared_expert" and fused_kernel != _SWIGLU_GROUP_QUANT):
            continue
        boundary = FusionBoundaryDeclaration(
            implementation=_ACT_QUANT_BOUNDARY_IMPL, native=Slot.of(SymbolName(fused_kernel)),
            replaced_occurrences=(act.op_id, quant.op_id), output_ports=(PortName("payload"),),
        )
        lowering = replace(quant.execution.lowering, kernel=Slot.of(SymbolName(fused_kernel)), active_aivs=EMPTY_SLOT)
        fusion = replace(quant.execution.fusion, member_recipes=(act.semantic_kind, "quantize"), transform_boundary=Slot.of(boundary))
        cap_rows = max(_capacity_rows_logical(act), _capacity_rows_logical(gate_node) if gate_node else 0, _capacity_rows_logical(quant))
        q_sh = fr.node_primary_shape(quant)
        merged_ctrl = tuple(dict.fromkeys((*act.ports.control_edges.value_or(()), *quant.ports.control_edges.value_or(())), False))
        q_ports = replace(
            quant.ports, primary_output=Slot.of(PortName("payload")),
            control_edges=Slot.of(merged_ctrl) if merged_ctrl else quant.ports.control_edges,
        )
        if q_sh and cap_rows > int(q_sh[0]):
            q_ports = replace(q_ports, output_layout=Slot.of(TensorLayoutDeclaration(shape=Slot.of(q_sh), storage_shape=Slot.of((cap_rows, *q_sh[1:])))))
        fused_sem = Slot.of(_swiglu_group_quant_semantics_logical(act, replace(quant, ports=q_ports), source_dtype)) if fused_kernel == _SWIGLU_GROUP_QUANT else quant.semantics
        fused = replace(
            quant, semantic_kind="quantize", data_deps=act.data_deps, control_deps=act.control_deps,
            logical_inputs=act.logical_inputs, input_producers=act.input_producers,
            semantics=fused_sem, ports=q_ports, execution=replace(quant.execution, lowering=lowering, fusion=fusion),
        )
        rewrites.append((act, quant, fused))
        fused_ids.add(quant.op_id)
    if not rewrites:
        return work
    session = SubgraphRewriteSession(work)
    for act, quant, fused in rewrites:
        cur = session.by_id
        if act.op_id not in cur or quant.op_id not in cur:
            continue
        cur_act = cur[act.op_id]
        cur_fused = replace(
            fused, data_deps=cur_act.data_deps, control_deps=cur_act.control_deps,
            logical_inputs=cur_act.logical_inputs, input_producers=cur_act.input_producers,
        )
        primary_out = cur_fused.logical_outputs[0].name
        out_map: dict[PortRef, PortRef] = {
            **{PortRef(NodeId(act.op_id), PortName(s.name)): PortRef(NodeId(quant.op_id), PortName(primary_out)) for s in cur_act.logical_outputs},
            **{PortRef(NodeId(quant.op_id), PortName(s.name)): PortRef(NodeId(quant.op_id), PortName(s.name)) for s in quant.logical_outputs},
        }
        fr.apply_subgraph_rewrite_session(
            session, (cur_act, cur[quant.op_id]), (cur_fused,), out_map,
            preserve_shape=False, preserve_dtype=False, execution_aliases={act.op_id: quant.op_id},
        )
    return fr.attach_quantized_ports_logical(session.result(), fused_ids)


def _contract_grouped_situ_msd_logical(nodes: Sequence[LogicalOpNode]) -> tuple[LogicalOpNode, ...]:
    if not is_shipping_abi_available(_GROUPED_SITU_MSD_ABI, "A3"):
        return tuple(nodes)
    work = tuple(nodes)
    by_id, users = {n.op_id: n for n in work}, fr.node_users_map(work)
    rewrites: list[tuple[LogicalOpNode, LogicalOpNode, LogicalOpNode]] = []
    for act in work:
        act_sh = fr.node_primary_shape(act)
        if (act.source_boundary or fr.node_has_collective(act) or act.semantic_kind != "situ" or len(act.data_deps) != 1
                or act.quant.output_format.text_or("") != "int8" or act.quant.activation_scale_format.text_or("") != "fp32"
                or fr.node_output_spec(act, "activation_scales") is None
                or len(act_sh) != _SITU_ACT_RANK or act_sh[0] <= 0 or act_sh[1] <= 0):
            continue
        gate = by_id.get(act.data_deps[0])
        if gate is None:
            continue
        gate_sh = fr.node_matrix_shape(gate)
        is_w4a8 = (
            (gate.quant.dtype_a == Slot.of(DTypeCode.INT8) or gate.quant.activation_format == Slot.of(DTypeCode.INT8))
            and (gate.quant.dtype_b == Slot.of(DTypeCode.INT4) or gate.quant.weight_format == Slot.of(DTypeCode.INT4))
        )
        if (gate.source_boundary or fr.node_has_collective(gate) or not _is_grouped_gate_up_node(gate)
                or not is_w4a8 or len(gate_sh) != _GMM_SHAPE_RANK
                or (gate.stage, gate.stream, fr.node_capture(gate)) != (act.stage, act.stream, fr.node_capture(act))
                or users.get(gate.op_id) != [act.op_id]
                or gate_sh[0] != act_sh[0] or gate_sh[1] != _SWIGLU_QUANT_N_ALIGNMENT * act_sh[1]
                or not any(g.role.text_or("") == "grouped_gate_up_situ_quant" for g in gate.execution.lowering.structure_subgraph_memberships)):
            continue
        rows, width = int(act_sh[0]), int(act_sh[1])
        cap_rows = max(_capacity_rows_logical(gate), _capacity_rows_logical(act), rows)
        outputs = (
            typed_value(producer=act.op_id, dtype="int8", shape=(rows, width), storage_shape=(cap_rows, width), output="payload", role="activation", source=f"{act.op_id}:output_format"),
            typed_value(producer=act.op_id, dtype="fp32", shape=(rows,), storage_shape=(rows,), output="activation_scales", role="scale", source=f"{act.op_id}:returns.activation_scales"),
        )
        fused = grouped_swiglu_candidate_logical(gate, act, (gate, act), outputs, gate.execution.matrix.value_or(MatrixExecutionDeclaration()), MxQuantEpilogueParams(), "per_token_fp32", clipped_activation=act.semantics)
        mat = fused.execution.matrix.value
        fused = replace(fused, execution=replace(
            fused.execution, pointwise=act.execution.pointwise,
            matrix=Slot.of(replace(mat, mx_quant=Slot.of(replace(mat.mx_quant.value, epilogue_activation="situ")))),
        ))
        rewrites.append((gate, act, fused))
    if not rewrites:
        return work
    session = SubgraphRewriteSession(work)
    for gate, act, fused in rewrites:
        cur = session.by_id
        if gate.op_id not in cur or act.op_id not in cur:
            continue
        cur_gate = cur[gate.op_id]
        cur_fused = replace(
            fused, data_deps=cur_gate.data_deps, control_deps=cur_gate.control_deps,
            logical_inputs=cur_gate.logical_inputs, input_producers=cur_gate.input_producers,
            ports=replace(fused.ports, input_bindings=cur_gate.ports.input_bindings),
        )
        out_map = {
            **{PortRef(NodeId(gate.op_id), PortName(s.name)): PortRef(NodeId(act.op_id), PortName("payload")) for s in cur_gate.logical_outputs},
            **{PortRef(NodeId(act.op_id), PortName(s.name)): PortRef(NodeId(act.op_id), PortName("payload" if i == 0 else s.name)) for i, s in enumerate(act.logical_outputs)},
        }
        fr.apply_subgraph_rewrite_session(
            session, (cur_gate, cur[act.op_id]), (cur_fused,), out_map,
            preserve_shape=False, preserve_dtype=False, execution_aliases={gate.op_id: act.op_id},
        )
    return session.result()


def gmm_swiglu_quant_fusion_logical(nodes: Sequence[LogicalOpNode], source_dtype: str) -> tuple[LogicalOpNode, ...]:
    """Keep grouped gate/up activation payloads on-chip for fused quant epilogues in SSA."""
    work = _contract_grouped_situ_msd_logical(activation_quant_fusion_logical(nodes, source_dtype))
    by_id, users = {n.op_id: n for n in work}, fr.node_users_map(work)
    updates: dict[str, LogicalOpNode] = {}
    for tail in work:
        tb = tail.execution.fusion.transform_boundary
        if (tail.source_boundary or tail.semantic_kind != "quantize" or len(tail.data_deps) != 1
                or not (tb.present and tb.value.implementation == _ACT_QUANT_BOUNDARY_IMPL)):
            continue
        prev_fused = tail.execution.fusion.member_recipes
        has_prov = (tail.execution.lowering.kernel.present and tail.execution.lowering.kernel.value.value in _FUSED_ACT_QUANT_KERNELS) or bool({"swiglu", "situ"} & set(prev_fused))
        if not has_prov:
            continue
        gate = by_id.get(tail.data_deps[0])
        if (gate is None or gate.source_boundary or not _is_grouped_gate_up_node(gate)
                or gate.stage != tail.stage or gate.stream != tail.stream
                or (tail.execution.lowering.kernel == Slot.of(SymbolName(_SWIGLU_GROUP_QUANT)) and gate.quant.weight_format.text_or("") in _MXFP4_WEIGHT_FORMATS)
                or users.get(gate.op_id) != [tail.op_id] or gate.op_id in updates or tail.op_id in updates):
            continue
        gate_sh, tail_sh = fr.node_matrix_shape(gate) or fr.node_primary_shape(gate), fr.node_primary_shape(tail)
        if len(gate_sh) >= _SITU_ACT_RANK and len(tail_sh) >= _SITU_ACT_RANK:
            gm = int(gate_sh[-3]) if len(gate_sh) >= _GMM_SHAPE_RANK else int(gate_sh[0])
            gn = int(gate_sh[-2]) if len(gate_sh) >= _GMM_SHAPE_RANK else int(gate_sh[1])
            if gm != math.prod(int(d) for d in tail_sh[:-1]) or gn != _SWIGLU_QUANT_N_ALIGNMENT * int(tail_sh[-1]):
                continue
        updates[gate.op_id] = replace(gate, execution=replace(gate.execution, fusion=replace(gate.execution.fusion, activation_fusion_mode=Slot.of("declared_onchip_handoff"))))
        updates[tail.op_id] = replace(tail, execution=replace(tail.execution, fusion=replace(
            tail.execution.fusion, activation_fusion_mode=Slot.of("declared_onchip_handoff"),
            member_recipes=("grouped_gemm", *(prev_fused or (tail.semantic_kind,))),
        )))
    return tuple(fr.lookup_or(updates, n.op_id, n) for n in work) if updates else work


def moe_tail_residual_fusion_logical(nodes: Sequence[LogicalOpNode], source_dtype: str) -> tuple[LogicalOpNode, ...]:
    """Fold MoE ``shared + routed`` join into post-MoE ``residual_add`` via SSA rewriter."""
    del source_dtype
    work = tuple(nodes)
    by_id, users = {n.op_id: n for n in work}, fr.node_users_map(work)
    rewrites: list[tuple[LogicalOpNode, LogicalOpNode, LogicalOpNode]] = []
    for res in work:
        if not fr.is_residual_add_node(res):
            continue
        comb = by_id.get(res.data_deps[0])
        if (comb is None or comb.source_boundary or comb.semantic_kind not in {"elementwise", "add"}
                or fr.is_residual_add_node(comb) or users.get(comb.op_id) != [res.op_id]
                or comb.stage != res.stage or comb.stream != res.stream
                or math.prod(fr.node_primary_shape(comb)) != math.prod(fr.node_primary_shape(res))):
            continue
        fused = replace(
            res, data_deps=tuple(dict.fromkeys((*comb.data_deps, res.data_deps[1]), False)),
            execution=replace(res.execution, fusion=replace(res.execution.fusion, transform_boundary=Slot.of(
                FusionBoundaryDeclaration(implementation=Slot.of("moe_tail_residual"), replaced_occurrences=(comb.op_id, res.op_id)),
            ))),
        )
        rewrites.append((comb, res, fused))
    if not rewrites:
        return work
    session = SubgraphRewriteSession(work)
    for comb, res, fused in rewrites:
        cur = session.by_id
        if comb.op_id not in cur or res.op_id not in cur:
            continue
        cur_comb, cur_res = cur[comb.op_id], cur[res.op_id]
        deps = tuple(dict.fromkeys((*cur_comb.data_deps, cur_res.data_deps[1]), False))
        in_specs, in_prods = list(cur_comb.logical_inputs), list(cur_comb.input_producers)
        res_other = cur_res.data_deps[1]
        if (prod := cur.get(res_other)) is not None and prod.logical_outputs and not any(p == res_other for _, p, _ in in_prods):
            in_prods.append((len(in_specs), res_other, prod.logical_outputs[0].name))
            in_specs.append(prod.logical_outputs[0])
        cur_fused = replace(fused, data_deps=deps, logical_inputs=tuple(in_specs), input_producers=tuple(in_prods))
        out_map = {PortRef(NodeId(res.op_id), PortName(s.name)): PortRef(NodeId(res.op_id), PortName(s.name)) for s in cur_res.logical_outputs}
        fr.apply_subgraph_rewrite_session(
            session, (cur_comb, cur_res), (cur_fused,), out_map,
            preserve_shape=False, preserve_dtype=False, execution_aliases={comb.op_id: res.op_id},
        )
    return session.result()
