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

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.prediction.operators.moe_transport.leaf import project_native_dispatch_ports
from mindie_agent.sim.prediction.values.typed import LoweringValue, typed_value
from mindie_agent.sim.schema.abi import OperandPortSig
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.scenario import resolve_layer_geometry

from .mc2_fullmesh_calls import lower_fullmesh
from .mc2_v2_calls import lower_v2
from .moe_communication import ARCH22_PROTOCOL, FUSED_MC2
from .moe_fusion import _FUSED_MC2_MODE_DISPATCH, try_lower_fused_frame

if TYPE_CHECKING:
    from mindie_agent.sim.schema.abi import AbiQueryKey
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.operators import OpSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec

    from .mc2_fullmesh_calls import _FullmeshSelection, _SourceRouting

    class _NativeSelection(_FullmeshSelection, total=False):
        kind: str
        selected_method: str
        fused_mc2_level: int | float | str | None


_DISPATCH_V2 = cann_symbols.MoeDistributeDispatchV2.removeprefix(cann_symbols.CANN_CALL_NAMESPACE)
_DISPATCH_V3 = cann_symbols.MoeDistributeDispatchV3.removeprefix(cann_symbols.CANN_CALL_NAMESPACE)
_COMBINE_V2 = cann_symbols.MoeDistributeCombineV2.removeprefix(cann_symbols.CANN_CALL_NAMESPACE)
_COMBINE_V3 = cann_symbols.MoeDistributeCombineV3.removeprefix(cann_symbols.CANN_CALL_NAMESPACE)
_V3_RETURN_BUFFERS = (
    ("assist_info_for_combine", "assist_info_for_combine"),
    ("ep_recv_counts", "ep_send_counts"),
    ("expand_scales", "expand_scales"),
)


def bind_mc2_call(
    query: AbiQueryKey | None, op: OpSpec, by_id: Mapping[str, OpSpec], model: ModelSpec, parallel: ParallelSpec,
) -> tuple[AbiQueryKey | None, tuple[LoweringValue, ...], tuple[LoweringValue, ...]]:
    """Bind the native signature and the V3 dispatch-to-combine buffers."""
    native_kind = op.execution.lowering.native_kind.map(lambda kind: kind.value).text_or()
    if query is None or native_kind not in {_DISPATCH_V2, _DISPATCH_V3, _COMBINE_V2, _COMBINE_V3}:
        return query, (), ()
    v3 = native_kind in {_DISPATCH_V3, _COMBINE_V3}
    dispatch_kind = _DISPATCH_V3 if v3 else _DISPATCH_V2
    dispatch = op if native_kind == dispatch_kind else next((
        upstream for dep in op.deps if (upstream := by_id.get(dep)) is not None
        and upstream.execution.lowering.native_kind.map(lambda kind: kind.value).text_or() == dispatch_kind
    ), None)
    if dispatch is None:
        raise ModelingError(f"mc2_combine_requires_dispatch_frame:{op.op_id}")
    geom = resolve_layer_geometry(model, parallel, op.layer)
    inputs, outputs, mode = project_native_dispatch_ports(
        dispatch, geom=geom, world_size=query.world_size, soc_arch=query.soc_arch,
    )
    expert_ids = inputs[1]
    query = replace(query, top_k=expert_ids.shape[-1], moe_expert_num=geom.num_routed_experts)
    returned = {port.role: port for port in outputs}
    return_ports = tuple(returned[name] for name, _ in _V3_RETURN_BUFFERS) if v3 else ()
    buffers = tuple(
        typed_value(producer=dispatch.op_id, dtype=port.dtype, shape=port.shape,
                    output=port.role, role=port.role, source=dispatch_kind)
        for port in return_ports
    )
    if dispatch is op:
        return replace(query, operands=inputs, outputs=outputs, dispatch_quant_mode=mode), (), buffers
    scales = OperandPortSig.create("expert_scales", "fp32", "ND", False, expert_ids.shape, "dense", (), "none", ())
    query = replace(query, operands=(
        replace(query.operands[0], role="expand_x", quant_mode="dense"), expert_ids,
        returned["assist_info_for_combine"], replace(returned["ep_recv_counts"], role="ep_send_counts"), scales,
        *return_ports[-1:],
    ), outputs=(replace(query.outputs[0], role="x_out"),))
    side_inputs: tuple[LoweringValue, ...] = tuple(
        {**value, "consumer_field": role} for value, (_, role) in zip(buffers, _V3_RETURN_BUFFERS, strict=True)
    ) if v3 else ()
    return query, side_inputs, ()


def lower_native_moe(
    ops: list[OpSpec], *, selected: _NativeSelection, runtime: Software, prefix: str,
    tokens: int, top_k: int, width: int, experts: int, ep: int, source_partitions: int,
    received_assignments: float, dtype: str, source_routing: _SourceRouting | None,
    valid_tokens: float | None, source_rows_by_replica: Sequence[int] | None,
    destination_rows_by_rank: Sequence[int] | None,
) -> list[OpSpec]:
    """Preserve the graph's source-selected fused or separate native calls."""
    arch22 = selected["kind"] == ARCH22_PROTOCOL
    by_id = {op.op_id: op for op in ops}
    if selected.get("selected_method") == FUSED_MC2 and received_assignments:
        redundant = runtime.parallel.redundant_experts_per_rank
        pack, dispatch, combine, unpack = (
            by_id.get(prefix + ".pack"), by_id.get(prefix + ".dispatch"),
            by_id.get(prefix + ".combine"), by_id.get(prefix + ".unpack"),
        )
        if (not redundant and pack is not None and dispatch is not None
                and combine is not None and unpack is not None):
            fused = try_lower_fused_frame(
                ops, by_id, {"fused_mc2_level": selected.get("fused_mc2_level") or _FUSED_MC2_MODE_DISPATCH},
                runtime, prefix, tokens, width, top_k, received_assignments,
                ep, dtype, pack, dispatch, combine, unpack, by_id.get(prefix + ".pack.quantize"),
                allow_int8_arch22=arch22, experts=experts,
            )
            if fused is not None:
                return fused
    if arch22:
        global_bs = selected.get("global_bs") or 0
        if not isinstance(global_bs, int):
            raise ModelingError("arch22_v2_global_bs_requires_int")
        return lower_v2(
            ops, selected={"global_bs": global_bs}, runtime=runtime, prefix=prefix, tokens=tokens, top_k=top_k,
            width=width, experts=experts, ep=ep, source_partitions=source_partitions,
            received_assignments=received_assignments, dtype=dtype, source_routing=source_routing,
            valid_tokens=valid_tokens,
        )
    return lower_fullmesh(
        ops, selected=selected, runtime=runtime, prefix=prefix, tokens=tokens, top_k=top_k,
        width=width, experts=experts, ep=ep, source_partitions=source_partitions,
        received_assignments=received_assignments, dtype=dtype, source_routing=source_routing,
        valid_tokens=valid_tokens, source_rows_by_replica=source_rows_by_replica,
        destination_rows_by_rank=destination_rows_by_rank,
    )
