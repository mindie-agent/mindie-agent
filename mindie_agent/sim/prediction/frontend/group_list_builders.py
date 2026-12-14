# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Build logical group list operators."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import replace
from itertools import accumulate
from typing import Literal

from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.domain_types import NodeId, SymbolName
from mindie_agent.sim.ir.leaf_specs import GroupedMatrixParams
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import OpShardingContract
from mindie_agent.sim.ir.op_domain_contracts import DeclarationSource
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
from mindie_agent.sim.ir.op_extended_contracts import (
    MatrixExecutionDeclaration,
    OperandExecutionDeclaration,
)
from mindie_agent.sim.ir.provenance import OpaqueProvenance
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.fusion_regions import node_output_spec
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef

_CALLER_ASCEND_CALLER_REPOSITORY = SourceRef('vllm-ascend', '', '', '')


_CALLER_OPS_FUSED_MOE_MOE_UTILS_PY_205_214 = SourceRef('', '', 'vllm_ascend/ops/fused_moe/moe_utils.py:205-214', '')


_CALLER_QUANTIZATION_METHODS_W8A8_W8A8_DYNAMIC_PY_408_415 = SourceRef('', '', 'vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py:408-415', '')


TARGET_BACKEND: Literal["ascend"] = "ascend"


SOURCES: tuple[SourceRef, ...] = (
    SourceRef(
        repository="vllm-project/vllm-ascend",
        revision="175ef4d49c2072f9233619636f0309f4f88b4e2c",
        relative_path="vllm_ascend/ops/fused_moe/moe_mlp.py",
        source_sha256="6b5f4f6d3259cb14e0613a6f7b1c2592331f143a14cf7240dd9d49a0a57dd53b",
    ),
    SourceRef(
        repository="Ascend/op-plugin",
        revision="48189acf95882e23fae56ea96ceeb89358cb42da",
        relative_path="op_plugin/ops/opapi/GroupedMatmulKernelNpuOpApi.cpp",
        source_sha256="a58dd51addfa3511735fcf1f46355a4597f62920cc5d24edc335b59610128fdc",
    ),
)


_CUMSUM_DTYPE = "int64"


_CUMSUM_ELEMENT_BYTES = int(dtype_bytes(_CUMSUM_DTYPE))


SOURCE = DeclarationSource(
    name="expert_group_list_conversion",
    repository=_CALLER_ASCEND_CALLER_REPOSITORY.repository,
    revision="8c30e4f491f73cba737a1dacc522894e437cdf3d",
    path=_CALLER_QUANTIZATION_METHODS_W8A8_W8A8_DYNAMIC_PY_408_415.relative_path,
    symbol="group_list.cumsum",
)


def bind_local_group_list(
    node: LogicalOpNode, source: str, local_experts: int, capacity: int, encoding: Literal["count", "cumsum"],
) -> LogicalOpNode:
    """Bind the router's complete local group table, including empty experts."""
    if node.semantic_kind != "grouped_gemm":
        return node
    matrix = node.execution.matrix.value_or(MatrixExecutionDeclaration())
    operands = node.execution.operands.value_or(OperandExecutionDeclaration())
    if operands.group_list_producer.present:
        return node
    group = matrix.grouped.value_or(GroupedMatrixParams(allocated_rows=capacity))
    if group.group_list and group.group_list_type != encoding:
        raise ModelingError("routed_group_list_encoding_mismatch")
    execution = replace(
        node.execution,
        matrix=Slot.of(replace(matrix, grouped=Slot.of(replace(group, group_list_type=encoding)))),
        operands=Slot.of(replace(
            operands, group_list_producer=Slot.of(NodeId(source)),
            group_list_dtype=Slot.of(DTypeCode.INT64), group_list_shape=Slot.of((local_experts,)),
        )),
    )
    return replace(node, data_deps=tuple(dict.fromkeys((*node.data_deps, source), True)), execution=execution)


def _is_grouped_gate_up_node(node: LogicalOpNode) -> bool:
    if node.semantic_kind != "grouped_gemm":
        return False
    w_kind = node.execution.moe.expert_slot_weight_kind
    if w_kind == Slot.of("gate_up"):
        return True
    if any(g.role.text_or("").startswith("grouped_gate_up") for g in node.execution.lowering.structure_subgraph_memberships):
        return True
    return w_kind != Slot.of("down") and not w_kind.present


def _is_dispatch_exchange(source: LogicalOpNode) -> bool:
    return (
        source.execution.moe.ffn_role == Slot.of("expert_dispatch")
        or source.semantic_kind in {"alltoall", "alltoallv", "mc2_protocol"}
    )


def _is_aux_exchange(source: LogicalOpNode) -> bool:
    return (
        source.execution.moe.ffn_role == Slot.of("expert_scale_dispatch")
        or source.execution.memory.payload_kind.text_or("") in {"row_scale", "block_scale"}
        or source.sharding.ep_alltoall_relay_stage.text_or("") == "inter_relay"
        or source.sharding.ep_alltoall_overlap_branch.value_or(False)
    )


def _is_pack_producer(source: LogicalOpNode) -> bool:
    if not source.execution.moe.num_experts.value_or(0):
        return False
    return (
        source.execution.moe.ffn_role == Slot.of("route_pack")
        or source.execution.moe.moe_init_routing.present
        or source.semantic_kind == "moe_init_routing"
        or (
            source.semantic_kind == "routing"
            and (
                source.quant.packed_layout.text_or("") == "expert_grouped"
                or (source.ports.topk_ids_producer.present and source.ports.payload_producer.present)
            )
        )
    )


def _lower_logical(nodes: Sequence[LogicalOpNode], native_roles: Collection[str]) -> tuple[LogicalOpNode, ...]:
    """Insert pure SSA ``prefix_sum`` group-list conversions ahead of INT8 grouped gate-up nodes."""
    if "grouped_gate_up_activation_quant" not in native_roles:
        raise ModelingError("group_list_prefix_requires_fused_gate_up_quant_consumer")
    by_id = {node.op_id: node for node in nodes}
    result: list[LogicalOpNode] = []
    pos_by_id: dict[str, int] = {}
    materialized_producers: set[str] = set()
    for node in nodes:
        if not _is_grouped_gate_up_node(node):
            pos_by_id[node.op_id] = len(result)
            result.append(node)
            continue
        if node.quant.activation_format != Slot.of(DTypeCode.INT8) or node.quant.weight_format.text_or("") != "int8":
            raise ModelingError("group_list_prefix_requires_selected_int8_fused_gate_up")
        pending, visited, pack_producers, dispatch_producers = list(node.data_deps), set(), [], []
        while pending:
            key = pending.pop()
            if key in visited or key not in by_id:
                continue
            visited.add(key)
            source = by_id[key]
            if source.layer_idx != node.layer_idx:
                continue
            if _is_dispatch_exchange(source):
                if not _is_aux_exchange(source):
                    dispatch_producers.append(source)
                pending.extend(source.data_deps)
            elif _is_pack_producer(source):
                pack_producers.append(source)
            else:
                pending.extend(source.data_deps)
        if len(pack_producers) != 1 or len(dispatch_producers) > 1:
            raise ModelingError("group_list_prefix_requires_one_local_count_producer")
        pack_producer = pack_producers[0]
        producer = dispatch_producers[0] if dispatch_producers else pack_producer
        global_experts = pack_producer.execution.moe.num_experts.value_or(0)
        experts = node.execution.lowering.matrix_weight_bank_groups.value_or(global_experts)
        if experts < 1 or experts > global_experts:
            raise ModelingError("group_list_prefix_requires_local_count_list")
        if not dispatch_producers and experts != global_experts:
            raise ModelingError("group_list_prefix_requires_receiver_local_count_producer")
        count_bytes = experts * _CUMSUM_ELEMENT_BYTES
        if (
            node_output_spec(producer, "expert_counts") is None
            and producer.op_id not in materialized_producers
            and producer.op_id in pos_by_id
        ):
            idx = pos_by_id[producer.op_id]
            current = result[idx]
            result[idx] = replace(
                current,
                logical_outputs=(
                    *current.logical_outputs,
                    TensorSpec("expert_counts", (experts,), DTypeCode.INT64, count_bytes),
                ),
            )
            materialized_producers.add(producer.op_id)
        name = producer.op_id + ".group_list_prefix"
        builder = LogicalGraphBuilder(
            layer_idx=node.layer_idx, role=node.role, stage=node.stage, requests=node.requests,
        )
        counts_val = builder.input(
            "expert_counts", (experts,), DTypeCode.INT64,
            producer=NodeId(producer.op_id), port=PortName("expert_counts"),
        )
        builder.moe_routing(
            counts_val, kind="prefix_sum",
            output_dtype=Slot.of(DTypeCode.INT64),
            single_block_launch=Slot.of(True),
            name=name, stream=node.stream, capture=node.capture,
        )
        (raw_prefix,) = builder.emit_logical_nodes()
        prefix = replace(
            raw_prefix,
            source_boundary="kernel",
            sharding=OpShardingContract(group_count=Slot.of(experts)),
            execution=OpExecutionContract(lowering=OpLoweringContract(
                source=Slot.of(SOURCE), native_kind=Slot.of(SymbolName("Cumsum")),
                execution_core=Slot.of("aicore_simd"),
                structure_block=node.execution.lowering.structure_block,
                structure_role=node.execution.lowering.structure_role,
            )),
            provenance=OpaqueProvenance.from_diagnostic(
                "conversion", _CALLER_OPS_FUSED_MOE_MOE_UTILS_PY_205_214.relative_path,
            ),
        )
        pos_by_id[name] = len(result)
        pos_by_id[node.op_id] = len(result) + 1
        matrix = node.execution.matrix.value_or(MatrixExecutionDeclaration())
        grouped = matrix.grouped.value_or(GroupedMatrixParams(group_rows=node.sharding.group_rows))
        counts = grouped.group_rows if not grouped.group_list else grouped.group_list
        prefixes = tuple(accumulate(counts)) if grouped.group_list_type != "cumsum" else grouped.group_list
        execution = replace(
            node.execution,
            matrix=Slot.of(replace(matrix, grouped=Slot.of(replace(
                grouped, group_list_type="cumsum", group_list=prefixes,
            )))),
            operands=Slot.of(replace(
                node.execution.operands.value_or(OperandExecutionDeclaration()),
                group_list_producer=Slot.of(NodeId(name)),
                group_list_dtype=Slot.of(op_enums.parse_numeric_format(_CUMSUM_DTYPE)),
            )),
        )
        result.extend((prefix, replace(node, data_deps=(*node.data_deps, name), execution=execution)))
    return tuple(result)


lower_logical = _lower_logical
