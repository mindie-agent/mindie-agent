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
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.domain_types import NodeId, SymbolName
from mindie_agent.sim.ir.leaf_specs import GroupedMatrixParams
from mindie_agent.sim.ir.op_contracts import OpShardingContract
from mindie_agent.sim.ir.op_domain_contracts import DeclarationSource
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
from mindie_agent.sim.ir.op_extended_contracts import (
    MatrixExecutionDeclaration,
    OperandExecutionDeclaration,
)
from mindie_agent.sim.ir.provenance import OpaqueProvenance
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.operators import OpSpec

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


RECIPE = "expert_group_list_cumsum"


_CUMSUM_DTYPE = "int64"


_CUMSUM_ELEMENT_BYTES = int(dtype_bytes(_CUMSUM_DTYPE))


SOURCE = DeclarationSource(
    name="expert_group_list_conversion",
    repository=_CALLER_ASCEND_CALLER_REPOSITORY.repository,
    revision="8c30e4f491f73cba737a1dacc522894e437cdf3d",
    path=_CALLER_QUANTIZATION_METHODS_W8A8_W8A8_DYNAMIC_PY_408_415.relative_path,
    symbol="group_list.cumsum",
)


def lower(ops: Sequence[OpSpec], native_roles: Collection[str]) -> tuple[OpSpec, ...]:
    if "grouped_gate_up_activation_quant" not in native_roles:
        raise ModelingError("group_list_prefix_requires_fused_gate_up_quant_consumer")
    by_id = {op.op_id: op for op in ops}
    result: list[OpSpec] = []
    pos_by_id: dict[str, int] = {}
    materialized_producers: set[str] = set()
    for op in ops:
        if op.family != "grouped_gemm" or op.recipe not in {
                "grouped_gate_up", "balanced_grouped_gate_up"}:
            pos_by_id[op.op_id] = len(result)
            result.append(op)
            continue
        if op.quant.activation_format != Slot.of(DTypeCode.INT8) or op.quant.weight_format.text_or("") != "int8":
            raise ModelingError("group_list_prefix_requires_selected_int8_fused_gate_up")
        # Resolve the receiver-local count producer: under EP > 1 the dispatch
        # collective establishes receiver-local expert counts; under EP == 1 the
        # local route_pack/moe_init_routing_v3 producer owns them directly.
        pending, visited, pack_producers, dispatch_producers = list(op.deps), set(), [], []
        while pending:
            key = pending.pop()
            if key in visited or key not in by_id:
                continue
            visited.add(key)
            source = by_id[key]
            if source.layer != op.layer:
                continue
            if (
                source.recipe == "expert_dispatch"
                or source.family in {"alltoall", "alltoallv", "mc2_protocol"}
            ):
                is_aux_exchange = (
                    source.recipe == "expert_scale_dispatch"
                    or source.execution.memory.payload_kind.text_or("") in {"row_scale", "block_scale"}
                    or source.sharding.ep_alltoall_relay_stage.text_or("") == "inter_relay"
                    or source.sharding.ep_alltoall_overlap_branch.value_or(False)
                )
                if not is_aux_exchange:
                    dispatch_producers.append(source)
                pending.extend(source.deps)
            elif (source.recipe in {"route_pack", "moe_init_routing_v3"}
                    and source.execution.moe.num_experts.value_or(0)):
                pack_producers.append(source)
            else:
                pending.extend(source.deps)
        if len(pack_producers) != 1:
            raise ModelingError("group_list_prefix_requires_one_local_count_producer")
        if len(dispatch_producers) > 1:
            raise ModelingError("group_list_prefix_requires_one_local_count_producer")
        pack_producer = pack_producers[0]
        producer = dispatch_producers[0] if dispatch_producers else pack_producer
        global_experts = pack_producer.execution.moe.num_experts.value_or(0)
        experts = op.execution.lowering.matrix_weight_bank_groups.value_or(global_experts)
        if experts < 1 or experts > global_experts:
            raise ModelingError("group_list_prefix_requires_local_count_list")
        if not dispatch_producers and experts != global_experts:
            raise ModelingError("group_list_prefix_requires_receiver_local_count_producer")
        count_bytes = experts * _CUMSUM_ELEMENT_BYTES
        if (
            "expert_counts" not in producer.returns
            and producer.op_id not in materialized_producers
            and producer.op_id in pos_by_id
        ):
            idx = pos_by_id[producer.op_id]
            current = result[idx]
            result[idx] = replace(
                current,
                mte3_bytes=float(current.mte3_bytes) + float(count_bytes),
                hbm_bytes=float(current.hbm_bytes) + float(count_bytes),
                returns=(*current.returns, "expert_counts"),
            )
            materialized_producers.add(producer.op_id)
        name = producer.op_id + ".group_list_prefix"
        adds = max(0, experts - 1)
        count_and_prefix_bytes = 2 * count_bytes
        prefix = OpSpec(
            precision_abi=EMPTY_SLOT,
            op_id=name, family="prefix_sum", phase=op.phase, stage=op.stage,
            layer=op.layer, requests=op.requests, deps=(producer.op_id,),
            semantic_shape=(experts,), local_shape=(experts,),
            padded_shape=(experts,), launch_shape=(1,), dtype=_CUMSUM_DTYPE, layout="flat",
            recipe=RECIPE,
            vector_ops=float(adds),
            hbm_bytes=count_and_prefix_bytes + _CUMSUM_ELEMENT_BYTES,
            mte2_bytes=float(count_bytes), mte3_bytes=float(count_bytes),
            source_boundary="kernel", stream=op.stream,
            capture=op.capture,
            sharding=OpShardingContract(group_count=Slot.of(experts)),
            execution=OpExecutionContract(lowering=OpLoweringContract(
                source=Slot.of(SOURCE), native_kind=Slot.of(SymbolName("Cumsum")),
                execution_core=Slot.of("aicore_simd"),
                structure_block=op.execution.lowering.structure_block,
                structure_role=op.execution.lowering.structure_role,
            )),
            provenance=OpaqueProvenance.from_diagnostic(
                "conversion", _CALLER_OPS_FUSED_MOE_MOE_UTILS_PY_205_214.relative_path,
            ),
        )
        pos_by_id[name] = len(result)
        pos_by_id[op.op_id] = len(result) + 1
        matrix = op.execution.matrix.value_or(MatrixExecutionDeclaration())
        grouped = matrix.grouped.value_or(GroupedMatrixParams(group_rows=op.sharding.group_rows))
        counts = grouped.group_list or grouped.group_rows
        prefixes = tuple(accumulate(counts)) if grouped.group_list_type != "cumsum" else grouped.group_list
        execution = replace(
            op.execution,
            matrix=Slot.of(replace(matrix, grouped=Slot.of(replace(
                grouped, group_list_type="cumsum", group_list=prefixes,
            )))),
            operands=Slot.of(replace(
                op.execution.operands.value_or(OperandExecutionDeclaration()),
                group_list_producer=Slot.of(NodeId(name)), group_list_dtype=Slot.of(op_enums.parse_numeric_format(_CUMSUM_DTYPE)),
            )),
        )
        result.extend((prefix, replace(op, deps=(*op.deps, name), execution=execution)))
    return tuple(result)
