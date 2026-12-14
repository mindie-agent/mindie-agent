# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Bind selected MC2 calls in the logical expert graph."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import OpPortContract, OpQuantContract
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.fusion_regions import node_primary_dtype
from mindie_agent.sim.prediction.operators.moe_transport.leaf import project_native_dispatch_ports
from mindie_agent.sim.schema.abi import OperandPortSig
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.scenario import resolve_layer_geometry

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.operators.moe_transport.leaf import _PrecisionAbiView
    from mindie_agent.sim.schema.abi import AbiQueryKey
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.operators import TensorPrecisionABI
    from mindie_agent.sim.schema.parallel import ParallelSpec


_DISPATCH_V2 = cann_symbols.MoeDistributeDispatchV2.removeprefix(cann_symbols.CANN_CALL_NAMESPACE)
_DISPATCH_V3 = cann_symbols.MoeDistributeDispatchV3.removeprefix(cann_symbols.CANN_CALL_NAMESPACE)
_COMBINE_V2 = cann_symbols.MoeDistributeCombineV2.removeprefix(cann_symbols.CANN_CALL_NAMESPACE)
_COMBINE_V3 = cann_symbols.MoeDistributeCombineV3.removeprefix(cann_symbols.CANN_CALL_NAMESPACE)
_MC2_NATIVE_KINDS = frozenset({_DISPATCH_V2, _DISPATCH_V3, _COMBINE_V2, _COMBINE_V3})


@dataclass(slots=True)
class _MutableAbiView:
    input_dtype: str
    output_dtype: str
    act_scale_dtype: str


@dataclass(slots=True)
class _LogicalDispatchPortView:
    op_id: str
    dtype: str
    ports: OpPortContract
    precision_abi: Slot[_PrecisionAbiView]
    quant: OpQuantContract
    execution: OpExecutionContract


def bind_mc2_call_logical(
    query: AbiQueryKey | None, node: LogicalOpNode, by_id: Mapping[str, LogicalOpNode],
    model: ModelSpec, parallel: ParallelSpec, *, dispatch_precision_abi: Slot[TensorPrecisionABI] = EMPTY_SLOT,
    dispatch_input_dtype: str = "",
) -> AbiQueryKey | None:
    """Bind the native signature and V3 dispatch-to-combine buffers directly on SSA ``LogicalOpNode``."""
    native_kind = node.execution.lowering.native_kind.map(lambda kind: kind.value).text_or()
    if query is None or native_kind not in _MC2_NATIVE_KINDS:
        return query
    v3 = native_kind in {_DISPATCH_V3, _COMBINE_V3}
    dispatch_kind = _DISPATCH_V3 if v3 else _DISPATCH_V2
    dispatch: LogicalOpNode | None = node if native_kind == dispatch_kind else None
    if dispatch is None:
        for dep in node.data_deps:
            upstream = by_id.get(dep)
            if upstream is not None and upstream.execution.lowering.native_kind.map(lambda kind: kind.value).text_or() == dispatch_kind:
                dispatch = upstream
                break
    if dispatch is None:
        raise ModelingError(f"mc2_combine_requires_dispatch_frame:{node.op_id}")
    geom = resolve_layer_geometry(model, parallel, node.layer_idx)
    eff_dtype = (
        dispatch_input_dtype
        or (dispatch.logical_inputs[0].dtype.value if dispatch.logical_inputs else "")
        or node_primary_dtype(dispatch).value
    )
    abi_slot: Slot[_PrecisionAbiView] = (
        Slot.of(_MutableAbiView(
            dispatch_precision_abi.value.input_dtype,
            dispatch_precision_abi.value.output_dtype,
            dispatch_precision_abi.value.act_scale_dtype,
        )) if dispatch_precision_abi.present else EMPTY_SLOT
    )
    dispatch_view = _LogicalDispatchPortView(
        op_id=dispatch.op_id, dtype=eff_dtype, ports=dispatch.ports,
        precision_abi=abi_slot, quant=dispatch.quant, execution=dispatch.execution,
    )
    inputs, outputs, mode = project_native_dispatch_ports(
        dispatch_view, geom=geom, world_size=query.world_size, soc_arch=query.soc_arch,
    )
    expert_ids = inputs[1]
    query = replace(query, top_k=expert_ids.shape[-1], moe_expert_num=geom.num_routed_experts)
    returned = {port.role: port for port in outputs}
    if v3:
        # The producer declares all of the native return buffers. Use
        # their actual extents for both calls, including assist metadata.
        geometries = {g.port.value: g for g in dispatch.ports.tensor_outputs}
        for role in ("assist_info_for_combine", "expert_token_nums", "ep_recv_counts", "expand_scales"):
            tensor = geometries.get(role)
            if tensor is None or not tensor.shape.present or tensor.dtype.value.value != returned[role].dtype:
                raise ModelingError(f"mc2_dispatch_missing_return_buffer:{dispatch.op_id}:{role}")
            returned[role] = replace(returned[role], shape=tensor.shape.value)
        outputs = tuple(returned[port.role] for port in outputs)
    if dispatch is node:
        return replace(query, operands=inputs, outputs=outputs, dispatch_quant_mode=mode)
    scales = OperandPortSig.create("expert_scales", "fp32", "ND", False, expert_ids.shape, "dense", (), "none", ())
    query = replace(query, operands=(
        replace(query.operands[0], role="expand_x", quant_mode="dense"), expert_ids,
        returned["assist_info_for_combine"], replace(returned["ep_recv_counts"], role="ep_send_counts"), scales,
        *((returned["expand_scales"],) if v3 else ()),
    ), outputs=(replace(query.outputs[0], role="x_out"),))
    return query
