# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Bind expert slots and classify MoE graph phases."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol

from mindie_agent.sim.catalog.expert_slots import expert_slot_plan
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.moe_routing.leaf import (
    PhysicalSlotWork,
    physical_slot_work,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.parallel import (
    AxisPartition,
    ReshardAction,
    TensorShardingSpec,
    derive_reshard,
)
from mindie_agent.sim.schema.runtime_features import split_routing_features
from mindie_agent.sim.schema.subgraphs import MOE_PHASE_NAMES

if TYPE_CHECKING:
    from mindie_agent.sim.catalog.expert_slots import ExpertSlotPlan
    from mindie_agent.sim.prediction.operators.moe_routing.leaf import RoutingPolicy
    from mindie_agent.sim.schema.json_wire import JsonValue
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan
    from mindie_agent.sim.schema.parallel import ParallelSpec

    class _Transport(Protocol):
        @property
        def mxfp8(self) -> bool: ...
        @property
        def fp8(self) -> bool: ...
        @property
        def quantized(self) -> bool: ...
        @property
        def scale_group(self) -> int: ...
        @property
        def kind(self) -> str: ...
        @property
        def payload_dtype(self) -> str: ...
        @property
        def dispatch_dtype(self) -> str: ...

    class _SlotRoutingRealization(Protocol):
        @property
        def rank_expert_rows(self) -> tuple[tuple[int, ...], ...]: ...
        @property
        def expert_placement(self) -> tuple[tuple[int, int], ...]: ...
        @property
        def expert_rows(self) -> tuple[int, ...]: ...
        @property
        def basis(self) -> str: ...
        @property
        def ep(self) -> int: ...


def bind_transport_gate(
    gate: OpSpec, down: OpSpec, *, transport: _Transport, latent: int,
    local_rows: float, payload: str, scale: str,
) -> OpSpec:
    """Bind one routed-expert matrix to its declared transport representation.

    The receive-side conversion must publish exactly the payload and scale
    representation the expert gate-up matrix reads, and the first expert
    branch must return BF16 rows for the declared combine.
    """
    quant = gate.quant
    abi = gate.precision_abi
    input_dtype = str(quant.activation_format.value) if quant.activation_format.present else (
        abi.value.input_dtype if abi.present else ""
    )
    expected_rows = math.ceil(local_rows)
    shape = quant.activation_scale_shape.value_or(())
    if transport.mxfp8:
        tail = 1
        for extent in shape[1:]:
            tail *= int(extent)
        needed = math.ceil(latent / max(1, transport.scale_group))
        payload_ok = input_dtype == transport.payload_dtype
    elif transport.fp8:
        payload_ok = (
            input_dtype == transport.payload_dtype
            and (shape == () or (
                shape == (expected_rows,)
                and quant.activation_scale_format.value_or("fp32") in {"fp32", "float32"}
                and quant.activation_group_size.value_or(latent) >= latent)))
    elif transport.quantized:
        payload_ok = (
            input_dtype == transport.payload_dtype
            and quant.activation_scale_format.value_or("fp32") in {"fp32", "float32"}
            and quant.activation_group_size.value_or(latent) >= latent
            and shape == (expected_rows,))
    else:
        payload_ok = input_dtype == transport.payload_dtype
    if transport.mxfp8:
        payload_ok = bool(
            payload_ok and shape[:1] == (expected_rows,)
            and quant.activation_scale_format.text_or("") in {"fp8_e8m0", "e8m0"}
            and quant.activation_group_size.value_or(0) == transport.scale_group
            and tail >= needed)
    if not payload_ok:
        raise ModelingError("moe_transport_gate_requires_matching_quantized_payload")
    if down.quant.output_format.text_or(down.precision_abi.value.output_dtype if down.precision_abi.present else "") != "bf16":
        raise ModelingError("moe_transport_initial_branch_requires_bf16_expert_output")
    return replace(
        gate,
        ports=replace(
            gate.ports, activation_producer=Slot.of(NodeId("explicit_transport_quantization")),
            payload_producer=Slot.of(NodeId(payload)) if payload else EMPTY_SLOT,
        ),
        execution=replace(gate.execution, moe=replace(gate.execution.moe, moe_transport_kind=Slot.of(op_enums.parse_moe_transport_kind(transport.kind)))),
        quant=replace(gate.quant, dispatch_dtype=Slot.of(DTypeCode(transport.dispatch_dtype))),
    )


def _exact_slot_realization(
    routing_realization: _SlotRoutingRealization | None, slot_plan: ExpertSlotPlan, num_experts: int,
) -> dict[int, dict[int, int]] | dict[int, int] | None:
    """Extract an exact per-rank or per-expert routing map when explicitly declared."""
    if routing_realization is None:
        return None
    rank_rows = routing_realization.rank_expert_rows
    placement = routing_realization.expert_placement
    slot_ids = slot_plan.expert_ids_by_rank
    owned = [frozenset(ids) for ids in slot_ids]
    if rank_rows and len(rank_rows) == len(slot_ids):
        by_rank: dict[int, dict[int, int]] = {rank: {} for rank in range(len(rank_rows))}
        if placement and len(placement) == num_experts:
            for expert, (rank, bank) in enumerate(placement):
                rk, bk = int(rank), int(bank)
                by_rank[rk][int(expert)] = int(rank_rows[rk][bk])
        else:
            for rank, banks in enumerate(rank_rows):
                base = rank * len(banks)
                for bank, count in enumerate(banks):
                    by_rank[rank][base + bank] = int(count)
        if all(
            expert in owned[rank]
            for rank, mapping in by_rank.items()
            for expert, count in mapping.items()
            if count > 0
        ):
            return by_rank
    declared = tuple(routing_realization.expert_rows or ())
    if not declared or len(declared) != num_experts:
        return None
    if (
        routing_realization.basis == "forced_balanced_integer_counts"
        and int(routing_realization.ep or 0) == len(slot_ids)
    ):
        ep = len(slot_ids)
        strided: dict[int, dict[int, int]] = {rank: {} for rank in range(ep)}
        if ep <= num_experts:
            for expert, count in enumerate(declared):
                if int(count) > 0:
                    strided[expert % ep][expert] = int(count)
        else:
            for rank in range(ep):
                expert = rank % num_experts
                replicas = 1 + (ep - 1 - expert) // num_experts
                rep = rank // num_experts
                cnt = int(declared[expert]) // replicas + int(rep < int(declared[expert]) % replicas)
                if cnt > 0:
                    strided[rank][expert] = cnt
        if all(
            expert in owned[rank]
            for rank, mapping in strided.items()
            for expert, count in mapping.items()
            if count > 0
        ):
            return strided
        # BalancedRouting assigns experts strided across EP ranks, whereas the
        # base slot layout without full redundancy is contiguous per rank; map
        # each rank's balanced local bank counts onto that rank's base slots so
        # per-rank active counts and weight reads match BalancedRouting 1:1.
        base = (num_experts + ep - 1) // ep
        per_rank: dict[int, dict[int, int]] = {rank: {} for rank in range(ep)}
        for rank in range(ep):
            local_counts = declared[rank::ep]
            for bank, count in enumerate(local_counts):
                if int(count) > 0:
                    slot_expert = (rank * base + bank) % num_experts
                    per_rank[rank][slot_expert] = per_rank[rank].get(slot_expert, 0) + int(count)
        if all(
            expert in owned[rank]
            for rank, mapping in per_rank.items()
            for expert, count in mapping.items()
            if count > 0
        ):
            return per_rank
    return {expert: int(count) for expert, count in enumerate(declared)}


def bind_expert_slot_work(
    ops: Sequence[OpSpec],
    *,
    slot_work: PhysicalSlotWork,
    barrier: bool | str = False,
) -> tuple[OpSpec, ...]:
    """Attach resolved physical-slot reads to routed grouped-GEMM records.

    Per-rank physical operators bind additive ``weight_read_bytes(rank)`` so
    summing across EP ranks conserves total routed cold weight reads; multi-rank
    stochastic cohorts pass ``barrier="rank"`` to bind per-owner order-statistic
    reads ``rank_barrier_weight_read_bytes(rank)``; single-rank barrier callers
    pass ``barrier=True`` to bind ``critical_rank_weight_read_bytes()``.
    """
    result = []
    barrier_bytes = slot_work.critical_rank_weight_read_bytes()
    for op in ops:
        moe = op.execution.moe
        rank_slot = op.sharding.ep_rank
        if not rank_slot.present or not (
            moe.routed_weight_read_bytes.present or op.execution.lowering.matrix_weight_bank_groups.present
        ):
            result.append(op)
            continue
        rank = rank_slot.value
        if rank < 0 or rank >= len(slot_work.per_rank_slot_rows):
            raise ModelingError(f"expert_slot_work_rank_invalid:{rank}")
        mean_bytes = slot_work.weight_read_bytes(rank)
        if barrier == "rank":
            active_bytes = slot_work.rank_barrier_weight_read_bytes(rank)
        elif barrier:
            active_bytes = barrier_bytes
        else:
            active_bytes = mean_bytes
        previous = moe.routed_weight_read_bytes.value_or(0.0)
        result.append(replace(
            op,
            mte2_bytes=max(0.0, float(op.mte2_bytes)
                           - previous + active_bytes),
            hbm_bytes=max(0.0, float(op.hbm_bytes)
                          - previous + active_bytes),
            quant=replace(op.quant, packed_weight_bytes=Slot.of(int(active_bytes)) if active_bytes.is_integer() else EMPTY_SLOT),
            execution=replace(op.execution, moe=replace(moe, routed_weight_read_bytes=Slot.of(active_bytes))),
        ))
    return tuple(result)


def bind_expert_slots(
    ops: Sequence[OpSpec], *, model: ModelSpec, plan: LayerPlan, parallel: ParallelSpec,
    routing: RoutingPolicy, runtime_routing: Mapping[str, JsonValue],
    routing_realization: _SlotRoutingRealization | None, group_tokens: int,
    expert_width: int, latent: int, barrier: bool | str = False,
) -> list[OpSpec]:
    """Bind each routed matrix's active weight read to its physical slot plan."""
    _, slot_routing = split_routing_features(runtime_routing)
    slot_plan = expert_slot_plan(plan, parallel, routing=slot_routing)
    exact_realization = _exact_slot_realization(
        routing_realization, slot_plan, int(plan.num_experts),
    )
    declared = routing_realization.expert_rows if routing_realization is not None else ()
    if declared and len(declared) == int(plan.num_experts):
        assignments = sum(float(value) for value in declared)
        denominator = assignments / max(1, int(plan.top_k))
        inclusions = tuple(
            float(value) / denominator if denominator > 0.0 else 0.0
            for value in declared)
    else:
        rows, _active = routing.expert_moments(model, plan, int(group_tokens))
        denominator = float(group_tokens)
        inclusions = tuple(
            float(value) / denominator if denominator > 0.0 else 0.0
            for value in rows)
    experts = max(1, int(plan.num_experts))
    gate_unit = float(model.quant.value.matrix_bytes(
        2 * expert_width, latent, "routed_expert"))
    down_unit = float(model.quant.value.matrix_bytes(
        latent, expert_width, "routed_expert"))
    gate_work = physical_slot_work(
        slot_plan=slot_plan, logical_inclusions=inclusions,
        global_tokens=int(group_tokens),
        packed_weight_bytes=tuple([gate_unit] * experts),
        routing_realization=exact_realization)
    down_work = physical_slot_work(
        slot_plan=slot_plan, logical_inclusions=inclusions,
        global_tokens=int(group_tokens),
        packed_weight_bytes=tuple([down_unit] * experts),
        routing_realization=exact_realization)
    kinds = {
        op.op_id: op.execution.moe.expert_slot_weight_kind.text_or("")
        for op in ops
    }
    gate_bound = {
        op.op_id: op for op in bind_expert_slot_work(
            tuple(op for op in ops if kinds[op.op_id] == "gate_up"),
            slot_work=gate_work, barrier=barrier)
    }
    down_bound = {
        op.op_id: op for op in bind_expert_slot_work(
            tuple(op for op in ops if kinds[op.op_id] == "down"),
            slot_work=down_work, barrier=barrier)
    }
    return [gate_bound.get(op.op_id, down_bound.get(op.op_id, op)) for op in ops]


_MOE_ROUTE_FAMILIES = frozenset({
    "router", "topk", "sigmoid", "moe_init_routing", "histogram",
})


_MOE_COLLECTIVE_FAMILIES = frozenset({
    "alltoall", "alltoallv", "allgather", "allreduce", "reduce_scatter", "mc2_protocol",
})


_MOE_ACTIVATION_FAMILIES = frozenset({
    "swiglu", "situ", "gelu", "silu", "activation", "dequant_swiglu_quant", "situ_mx_quant",
})


def derive_ep_alltoall_reshard(
    logical_shape: tuple[int, ...],
    *,
    ep: int,
    elem_bytes: int | float | None,
    remote_fraction: float | None = None,
    tensor_role: str = "moe_ep_exchange",
    remote_slice_shape: tuple[int, ...] | None = None,
    op_id: str = "",
) -> ReshardAction:
    """Derive MoE EP AllToAll collective and directional bytes via single-source ShardingIR."""
    width = max(1, int(ep))
    shape = tuple(max(0, int(d)) for d in logical_shape)
    token_dim = 0 if shape else None
    src = TensorShardingSpec(
        tensor_role=tensor_role,
        logical_shape=shape,
        partitions=(AxisPartition("token", "dp", width, dim=Slot.of(token_dim) if token_dim is not None else Slot()),),
    )
    dst = TensorShardingSpec(
        tensor_role=tensor_role,
        logical_shape=shape,
        partitions=(AxisPartition("expert", "ep", width, dim=Slot.of(token_dim) if token_dim is not None else Slot()),),
    )
    return derive_reshard(
        src, dst,
        elem_bytes=Slot.of(elem_bytes) if elem_bytes is not None else Slot(),
        ep_remote_fraction=(Slot.of(bound_ep_remote_fraction) if (bound_ep_remote_fraction := None if remote_fraction is None else float(remote_fraction)) is not None else Slot()),
        remote_slice_shape=Slot.of(remote_slice_shape) if remote_slice_shape is not None else Slot(),
        op_id=op_id,
    )


def _moe_ancestors_and_descendants(ops: Sequence[OpSpec]) -> tuple[set[str], set[str], set[str]]:
    """Compute structural ancestor/descendant sets around ``grouped_gemm`` ops."""
    local_ids = {op.op_id for op in ops}
    preds = {op.op_id: tuple(d for d in op.deps if d in local_ids) for op in ops}
    succs: dict[str, list[str]] = {op.op_id: [] for op in ops}
    for op in ops:
        for dep in preds[op.op_id]:
            succs[dep].append(op.op_id)
    gmm_ids = {op.op_id for op in ops if op.family == "grouped_gemm"}
    ancestors: set[str] = set()
    stack = list(gmm_ids)
    while stack:
        cur = stack.pop()
        for dep in preds.get(cur, ()):
            if dep not in ancestors:
                ancestors.add(dep)
                stack.append(dep)
    descendants: set[str] = set()
    stack = list(gmm_ids)
    while stack:
        cur = stack.pop()
        for nxt in succs.get(cur, ()):
            if nxt not in descendants:
                descendants.add(nxt)
                stack.append(nxt)
    return gmm_ids, ancestors, descendants


def _classify_moe_op_phases(
    op: OpSpec, *, gmm_ids: set[str], ancestors: set[str], descendants: set[str],
) -> tuple[str, ...]:
    """Classify one MoE op into its pure mathematical phase(s) (zero recipe strings)."""
    if op.execution.moe.ffn_category.text_or("") == "shared_expert":
        return ()
    effects = set(op.execution.fusion.semantic_effects)
    if op.family == "grouped_gemm":
        has_ep_exchange = (
            float(op.link_bytes) > 0.0
            or op.sharding.comm_group_size.value_or(1) > 1
            or op.sharding.peer_traffic.present
        )
        is_fused_moe = (
            has_ep_exchange
            or op.sharding.collective.present
            or (
                not op.execution.moe.expert_slot_weight_kind.present
                and len(gmm_ids) == 1
                and float(op.vector_ops) > 0.0
            )
        )
        if is_fused_moe:
            phases = ["grouped_expert_gemm_up", "gated_activation", "grouped_expert_gemm_down", "cross_rank_combine"]
            if has_ep_exchange:
                phases.insert(0, "cross_rank_dispatch")
            return tuple(phases)
        w_kind = op.execution.moe.expert_slot_weight_kind.text_or("")
        if w_kind == "down" or (w_kind != "gate_up" and op.op_id in descendants):
            return ("grouped_expert_gemm_down",)
        return ("grouped_expert_gemm_up",)
    if op.family in _MOE_ACTIVATION_FAMILIES:
        return ("gated_activation",)
    if op.family == "quantize" and (
        bool({"swiglu", "situ"} & set(op.execution.fusion.member_recipes))
        or (op.op_id in descendants and op.op_id in ancestors)
    ):
        return ("gated_activation",)
    if "moe_weighted_unpermute" in effects:
        return ("cross_rank_combine",)
    if op.family in _MOE_COLLECTIVE_FAMILIES:
        return ("cross_rank_combine",) if op.op_id in descendants else ("cross_rank_dispatch",)
    if op.family in _MOE_ROUTE_FAMILIES or (op.family == "routing" and op.op_id not in descendants):
        return ("moe_route",)
    if op.family == "routing" and op.op_id in descendants:
        return ("cross_rank_combine",)
    if op.op_id in descendants and op.op_id in ancestors:
        return ("gated_activation",)
    if gmm_ids and op.op_id in ancestors and op.family in {"elementwise", "cast", "tensor_select"}:
        return ("moe_route",)
    return ()


def derive_moe_phase_op_ids(ops: Sequence[OpSpec]) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Map MoE block ops into the 6 pure mathematical MoE phases (zero recipe matching)."""
    gmm_ids, ancestors, descendants = _moe_ancestors_and_descendants(ops)
    buckets: dict[str, list[str]] = {phase: [] for phase in MOE_PHASE_NAMES}
    for op in ops:
        for phase in _classify_moe_op_phases(
            op,
            gmm_ids=gmm_ids, ancestors=ancestors, descendants=descendants,
        ):
            buckets[phase].append(op.op_id)
    return tuple((phase, tuple(buckets[phase])) for phase in MOE_PHASE_NAMES if buckets[phase])
