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

from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

from mindie_agent.sim.ir.op_contracts import EMPTY_OP_QUANT_CONTRACT
from mindie_agent.sim.schema.common import ModelingError

from .mc2_fullmesh_calls import lower_fullmesh
from .mc2_v2_calls import lower_v2
from .moe_communication import ARCH22_PROTOCOL, FUSED_MC2
from .moe_fusion import (
    _FUSED_MC2_MODE_DISPATCH,
    _FUSED_MC2_MODE_MEGAMOE,
    _rebind_fused_mc2_op,
    try_lower_fused_frame,
)

if TYPE_CHECKING:
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.operators import OpSpec

    from .mc2_fullmesh_calls import _FullmeshSelection, _SourceRouting

    class _NativeSelection(_FullmeshSelection, total=False):
        kind: str
        selected_method: str
        fused_mc2_level: int | float | str | None

    class _RebindFusedOp(Protocol):
        def __call__(
            self, ops: list[OpSpec], fused_level: int, weight_dtype: str, /, *, experts: int, ep: int,
        ) -> list[OpSpec]: ...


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
    gate = by_id.get(prefix + ".expert_up")
    gate_quant = gate.quant if gate is not None else EMPTY_OP_QUANT_CONTRACT
    if selected.get("selected_method") == FUSED_MC2 and received_assignments:
        redundant = runtime.parallel.redundant_experts_per_rank
        pack, dispatch, combine, unpack = (
            by_id.get(prefix + ".pack"), by_id.get(prefix + ".dispatch"),
            by_id.get(prefix + ".combine"), by_id.get(prefix + ".unpack"),
        )
        if (not redundant and pack is not None and dispatch is not None
                and combine is not None and unpack is not None):
            level = int(selected.get("fused_mc2_level") or _FUSED_MC2_MODE_DISPATCH)
            if arch22:
                level = min(_FUSED_MC2_MODE_MEGAMOE, max(_FUSED_MC2_MODE_DISPATCH, level))
            fused = try_lower_fused_frame(
                ops, by_id, {"fused_mc2_level": level}, runtime, prefix, tokens, width, top_k, received_assignments,
                ep, dtype, pack, dispatch, combine, unpack, by_id.get(prefix + ".pack.quantize"),
                allow_int8_arch22=arch22,
            )
            if fused is not None:
                if arch22:
                    if not gate_quant.weight_format.present:
                        raise ModelingError(f"fused_mc2_weight_dtype_required:{prefix}")
                    weights = gate_quant.weight_format.value
                    rebind: _RebindFusedOp = _rebind_fused_mc2_op
                    return rebind(fused, level, weights, experts=experts, ep=ep)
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
