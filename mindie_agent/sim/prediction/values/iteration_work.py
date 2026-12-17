# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Logical iteration work from typed IR ports and explicit lowering declarations.

[Role] Share the resource and wire projection used by replay and collectives.
[Invariants] Structural boundaries have no device work. An explicit zero-byte
    declaration is distinct from an absent declaration.
[Timeouts & Locks] Finite per-node projections with no I/O or shared state.
[Side-Effect Policy] Read sealed nodes and return immutable work terms.
"""
from __future__ import annotations

from collections.abc import Mapping
from math import prod

from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.leaf_program import ComputePrecision, ResourceWorkTerms
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, is_zero_kernel_view_node
from mindie_agent.sim.schema.common import ModelingError

_ITERATION_PRECISION: Mapping[DTypeCode, ComputePrecision] = {
    DTypeCode.BF16: "bf16", DTypeCode.FP16: "fp16", DTypeCode.FP32: "fp32", DTypeCode.INT8: "int8",
    DTypeCode.INT4: "int4", DTypeCode.FP8_E4M3: "fp8_e4m3", DTypeCode.FP8_E5M2: "fp8_e5m2", DTypeCode.FP4_E2M1: "fp4_e2m1",
}
_ITERATION_COLLECTIVES = frozenset({"allreduce", "allgather", "reduce_scatter", "alltoall", "p2p", "transport"})
_NO_WORK = ResourceWorkTerms()


def is_structural_iteration_node(node: LogicalOpNode) -> bool:
    """Exclude synchronization boundaries and views that launch no device work."""
    return node.semantic_kind in {"barrier", "event"} or is_zero_kernel_view_node(node)


def iteration_resource_work(node: LogicalOpNode) -> ResourceWorkTerms:
    """Price one logical iteration operation from its declaration or its actual tensor ports."""
    if is_structural_iteration_node(node):
        return _NO_WORK
    declared = node.execution.lowering.resource_work
    if declared.present:
        return declared.value
    inputs, outputs = node.logical_inputs, node.logical_outputs
    if not inputs and not outputs and not node.sharding.wire_bytes.present:
        return _NO_WORK
    read = float(sum(t.logical_bytes for t in inputs))
    write = float(sum(t.logical_bytes for t in outputs))
    if node.semantic_kind in _ITERATION_COLLECTIVES:
        return ResourceWorkTerms(
            hccl_bytes=float(node.sharding.wire_bytes.value_or(max(read, write))),
            hbm_read_bytes=read, hbm_write_bytes=write,
        )
    if (node.semantic_kind in {"gemm", "grouped_gemm", "batched_gemm", "logits"}
            and inputs and outputs and inputs[0].shape and outputs[0].shape):
        m, k, n = prod(inputs[0].shape[:-1]), inputs[0].shape[-1], outputs[0].shape[-1]
        dtype = outputs[0].dtype
        if dtype not in _ITERATION_PRECISION:
            raise ModelingError(f"unsupported_iteration_gemm_dtype:{node.op_id}:{dtype.value}")
        matrix_read = max(read, float(k * n * 2))
        return ResourceWorkTerms(
            aic_flops=((_ITERATION_PRECISION[dtype], float(2 * m * n * k)),),
            mte2_aic_bytes=matrix_read, mte3_bytes=write, hbm_read_bytes=matrix_read, hbm_write_bytes=write,
        )
    return ResourceWorkTerms(
        aiv_ops=float(sum(prod(t.shape) for t in outputs)), mte2_aiv_bytes=read, mte3_bytes=write,
        hbm_read_bytes=read, hbm_write_bytes=write,
    )


def iteration_wire_bytes(node: LogicalOpNode) -> float:
    """Read the wire demand for replay without pricing unrelated compute nodes."""
    if is_structural_iteration_node(node):
        return 0.0
    if node.sharding.wire_bytes.present:
        return float(node.sharding.wire_bytes.value)
    if node.execution.lowering.resource_work.present or node.semantic_kind in _ITERATION_COLLECTIVES:
        return iteration_resource_work(node).hccl_bytes
    return 0.0
