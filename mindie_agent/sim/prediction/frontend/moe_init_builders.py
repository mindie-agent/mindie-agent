# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Build logical moe init operators."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import replace
from math import ceil
from typing import TYPE_CHECKING, Literal

from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.domain_types import NodeId, PortName, SymbolName
from mindie_agent.sim.ir.leaf_specs import MoeRoutingKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    NativeSelection,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    KernelExecutionDeclarations,
    OperandExecutionDeclaration,
)
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.fusion_regions import (
    lookup_or,
    node_matrix_shape,
    node_primary_dtype,
    node_primary_shape,
)
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef

if TYPE_CHECKING:
    from mindie_agent.sim.schema.case import Software

INDEX_BYTES = int(dtype_bytes("int32"))

RECIPE = "ascend_moe_init_routing_v3_mxfp8"

MX_SCALE_GROUP_SIZE = 32

MAX_COUNT_MODE_EXPERTS = 10240

def mxfp8_scale_cols(width: int) -> int:
    """CANN ``MoeInitRoutingV3`` quant mode 3 scale width: ``CeilAlign(CeilDiv(width, 32), 2)``."""
    valid_groups = ceil(width / MX_SCALE_GROUP_SIZE)
    return ceil(valid_groups / 2) * 2


TARGET_BACKEND: Literal["ascend"] = "ascend"


SOURCES: tuple[SourceRef, ...] = (
    SourceRef(
        repository="cann/ops-transformer",
        revision="a3925fd49cd256ad478d2faf983bf2961b8ae2c8",
        relative_path="moe/moe_init_routing_v3/op_host/moe_init_routing_v3_tiling_arch35.cpp",
        source_sha256="1507153599d4ccae0cc056dc5b1e4f4849c02cf97893736f3d6913a43b52385d",
    ),
    SourceRef(
        repository="cann/ops-transformer",
        revision="a3925fd49cd256ad478d2faf983bf2961b8ae2c8",
        relative_path="moe/moe_init_routing_v3/op_kernel/arch35/moe_v3_gather_mxfp8_quant.h",
        source_sha256="34b49b8e82da39bfe59dc4e80c46fc3eea96f93ae16ade54b913c0cfea5df813",
    ),
)


def _is_route_pack_node(node: LogicalOpNode) -> bool:
    if node.semantic_kind != "routing" or node.execution.moe.moe_init_routing.present:
        return False
    if node.execution.lowering.native_kind == Slot.of(SymbolName("MoeInitRoutingV3")):
        return False
    return (
        node.execution.moe.ffn_role == Slot.of("route_pack")
        or node.quant.packed_layout.text_or("") == "expert_grouped"
        or (node.ports.topk_ids_producer.present and node.ports.payload_producer.present)
    )


def _is_grouped_gate_up_node(node: LogicalOpNode) -> bool:
    if node.semantic_kind != "grouped_gemm":
        return False
    w_kind = node.execution.moe.expert_slot_weight_kind
    if w_kind == Slot.of("gate_up"):
        return True
    if any(g.role.text_or("").startswith("grouped_gate_up") for g in node.execution.lowering.structure_subgraph_memberships):
        return True
    return w_kind != Slot.of("down") and not w_kind.present


def _is_route_unpack_node(node: LogicalOpNode) -> bool:
    if node.semantic_kind != "routing":
        return False
    role = node.execution.moe.ffn_role.text_or("")
    if role == "route_unpack":
        return True
    if role in {"combine_unorder", "receive_reorder", "route_pack"}:
        return False
    return (
        "moe_weighted_unpermute" in node.execution.fusion.semantic_effects
        or (node.execution.operands.present and node.execution.operands.value.inverse_index_producer.present)
    )


def _apply_logical(
    nodes: Sequence[LogicalOpNode], runtime: Software, *, locked_pack_ids: Collection[str] = (),
) -> tuple[LogicalOpNode, ...]:
    """Lower local BF16 ``route_pack`` + MXFP8 grouped gate-up into native ``MoeInitRoutingV3`` SSA nodes."""
    arch_family = runtime.stack_context.target_arch.strip().upper()
    if arch_family and arch_family != "A5":
        raise ModelingError(f"moe_init_mxfp8_requires_arch35_a5:{arch_family}")
    if runtime.parallel.ep != 1 or runtime.kernels.get("moe_transport"):
        raise ModelingError("moe_init_mxfp8_requires_local_experts_without_transport_quantization")
    locked = frozenset(locked_pack_ids)
    replacements: dict[str, LogicalOpNode] = {}
    absorbed: set[str] = set()
    for pack in nodes:
        if not _is_route_pack_node(pack):
            continue
        if pack.op_id in locked or pack.execution.lowering.selection.present:
            raise ModelingError("moe_init_mxfp8_conflicts_with_explicit_route_pack_implementation")
        pack_shape = node_primary_shape(pack)
        if len(pack_shape) != 2:
            raise ModelingError("moe_init_mxfp8_requires_positive_topk")
        tokens, topk = pack_shape
        if type(topk) is not int or topk < 1:
            raise ModelingError("moe_init_mxfp8_requires_positive_topk")
        if not tokens:
            continue
        matrices = [node for node in nodes if _is_grouped_gate_up_node(node) and pack.op_id in node.data_deps]
        if not matrices:
            quantizers = [node for node in nodes if pack.op_id in node.data_deps and node.semantic_kind == "quantize"]
            if len(quantizers) == 1:
                producer = quantizers[0]
                matrices = [node for node in nodes if _is_grouped_gate_up_node(node) and producer.op_id in node.data_deps]
                if len(matrices) == 1 and tuple(matrices[0].data_deps) != (producer.op_id,):
                    matrices = []
                elif len(matrices) == 1:
                    absorbed.add(producer.op_id)
        if len(matrices) != 1:
            raise ModelingError("moe_init_mxfp8_requires_direct_unique_grouped_gate_up_consumer")
        matrix = matrices[0]
        mat_shape = node_matrix_shape(matrix)
        if len(mat_shape) != 3:
            raise ModelingError("moe_init_mxfp8_requires_positive_width")
        rows, width = mat_shape[0], mat_shape[2]
        if type(width) is not int or width < 1:
            raise ModelingError("moe_init_mxfp8_requires_positive_width")
        scale_cols = mxfp8_scale_cols(width)
        scale_shape = (rows, scale_cols)
        if (node_primary_dtype(pack) != DTypeCode.BF16 or matrix.quant.activation_format != Slot.of(DTypeCode.FP8_E4M3)
                or matrix.quant.activation_scale_format.text_or("") != "fp8_e8m0"
                or matrix.quant.activation_group_size.value_or(0) != MX_SCALE_GROUP_SIZE
                or rows != tokens * topk or matrix.execution.token_work.expected_rows.value_or(float(rows)) != rows
                or matrix.quant.activation_scale_bytes.value_or(0.0) != rows * scale_cols):
            raise ModelingError("moe_init_mxfp8_requires_complete_BF16_to_E4M3_MX32_assignments")
        for producer_slot in (pack.ports.topk_ids_producer, pack.ports.payload_producer):
            if not producer_slot.present or producer_slot.value.value not in pack.data_deps:
                raise ModelingError("moe_init_mxfp8_requires_actual_ids_and_payload_producer")
        experts = pack.execution.moe.num_experts.value_or(0)
        if type(experts) is not int or experts < 1:
            raise ModelingError("moe_init_mxfp8_requires_positive_local_experts")
        if experts > MAX_COUNT_MODE_EXPERTS:
            raise ModelingError(
                f"moe_init_mxfp8_count_mode_experts_exceed_limit:{experts}:{MAX_COUNT_MODE_EXPERTS}"
            )
        source = SOURCES[0]
        lowering = replace(
            pack.execution.lowering,
            implementation=Slot.of(RECIPE),
            selection=Slot.of(NativeSelection(implementation=RECIPE, selector_label="moe_init_routing")),
            native_kind=Slot.of(SymbolName("MoeInitRoutingV3")), invocation_class=Slot.of("vector"),
            source=Slot.of(DeclarationSource(
                name="MoeInitRoutingV3", repository=source.repository, revision=source.revision,
                path=source.relative_path, sha256=source.source_sha256,
            )),
        )
        kernels = replace(pack.execution.kernels.value_or(KernelExecutionDeclarations()), routing=Slot.of(
            MoeRoutingKernelSpec(
                variant="moe_init_routing_v3", tokens=tokens, hidden_size=width,
                num_experts=experts, top_k=topk, quant_mode="dynamic_mxfp8", expert_tokens_num_type="count",
                dtype=DTypeCode.BF16, output_dtype=DTypeCode.FP8_E4M3, expert_range_end=experts,
                routing=pack.execution.moe.routing_realization,
            ),
        ))
        ports = replace(pack.ports, tensor_outputs=(
            TensorGeometry(PortName("expanded_x"), dtype=Slot.of(DTypeCode.FP8_E4M3), shape=Slot.of((rows, width))),
            TensorGeometry(PortName("expanded_row_idx"), dtype=Slot.of(DTypeCode.INT32), shape=Slot.of((rows,))),
            TensorGeometry(PortName("expert_counts"), dtype=Slot.of(DTypeCode.INT32), shape=Slot.of((experts,))),
            TensorGeometry(PortName("expanded_scale"), dtype=Slot.of(DTypeCode.FP8_E8M0), shape=Slot.of(scale_shape)),
        ))
        logical_outputs = (
            TensorSpec("expanded_x", (rows, width), DTypeCode.FP8_E4M3, rows * width),
            TensorSpec("expanded_row_idx", (rows,), DTypeCode.INT32, rows * INDEX_BYTES),
            TensorSpec("expert_counts", (experts,), DTypeCode.INT32, experts * INDEX_BYTES),
            TensorSpec("expanded_scale", scale_shape, DTypeCode.FP8_E8M0, rows * scale_cols),
        )
        replacements[pack.op_id] = replace(
            pack, semantic_kind="moe_init_routing", source_boundary="kernel",
            logical_outputs=logical_outputs, ports=ports,
            execution=replace(
                pack.execution,
                moe=replace(pack.execution.moe, ffn_role=Slot.of("route_pack")),
                lowering=lowering, kernels=Slot.of(kernels),
            ),
            quant=replace(
                pack.quant, input_format=Slot.of(DTypeCode.BF16), output_format=Slot.of(DTypeCode.FP8_E4M3),
                activation_scale_format=Slot.of(DTypeCode.FP8_E8M0), activation_group_size=Slot.of(MX_SCALE_GROUP_SIZE),
                activation_scale_shape=Slot.of(scale_shape),
            ),
        )
        matrix_operands = replace(
            matrix.execution.operands.value_or(OperandExecutionDeclaration()),
            activation_scale_producer=Slot.of(NodeId(pack.op_id)),
        )
        deps = (pack.op_id,) if any(dep in absorbed for dep in matrix.data_deps) else matrix.data_deps
        replacements[matrix.op_id] = replace(
            matrix, data_deps=deps,
            ports=replace(matrix.ports, activation_producer=Slot.of(NodeId(pack.op_id))),
            execution=replace(matrix.execution, operands=Slot.of(matrix_operands)),
        )
        inverse_bytes = rows * INDEX_BYTES
        for unpack in nodes:
            if not _is_route_unpack_node(unpack):
                continue
            operands = unpack.execution.operands.value_or(OperandExecutionDeclaration())
            if not operands.inverse_index_producer.present or operands.inverse_index_producer.value.value != pack.op_id:
                continue
            if operands.inverse_index_bytes.value_or(0) > 0:
                continue
            operands = replace(
                operands, inverse_index_dtype=Slot.of(DTypeCode.INT32), inverse_index_bytes=Slot.of(inverse_bytes),
            )
            replacements[unpack.op_id] = replace(
                unpack, execution=replace(unpack.execution, operands=Slot.of(operands)),
            )
    return tuple(
        node for node in (lookup_or(replacements, node.op_id, node) for node in nodes)
        if node.op_id not in absorbed
    )


apply_logical = _apply_logical
