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
from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol

from mindie_agent.sim.catalog.expert_slots import expert_slot_plan
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.fusion_regions import (
    lookup_or,
    node_primary_dtype,
)
from mindie_agent.sim.prediction.operators.moe_routing.leaf import (
    PhysicalSlotWork,
    physical_slot_work,
)
from mindie_agent.sim.schema.common import ModelingError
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


def bind_transport_gate_logical(
    gate: LogicalOpNode, down: LogicalOpNode, *, transport: _Transport, latent: int,
    local_rows: float, payload: str, scale: str,
    gate_abi_input_dtype: str = "", down_abi_output_dtype: str = "",
) -> LogicalOpNode:
    """Bind one routed-expert SSA ``LogicalOpNode`` to its declared transport representation."""
    del scale
    quant = gate.quant
    input_dtype = (
        str(quant.activation_format.value) if quant.activation_format.present
        else gate_abi_input_dtype or (node_primary_dtype(gate).value if gate.logical_inputs else "")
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
                and quant.activation_scale_format.value_or(DTypeCode.FP32) == DTypeCode.FP32
                and quant.activation_group_size.value_or(latent) >= latent)))
    elif transport.quantized:
        payload_ok = (
            input_dtype == transport.payload_dtype
            and quant.activation_scale_format.value_or(DTypeCode.FP32) == DTypeCode.FP32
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
    down_out = down.quant.output_format.text_or(
        down_abi_output_dtype or (down.logical_outputs[0].dtype.value if down.logical_outputs else ""),
    )
    if down_out != "bf16":
        raise ModelingError("moe_transport_initial_branch_requires_bf16_expert_output")
    return replace(
        gate,
        ports=replace(
            gate.ports, activation_producer=Slot.of(NodeId("explicit_transport_quantization")),
            payload_producer=Slot.of(NodeId(payload)) if payload else EMPTY_SLOT,
        ),
        execution=replace(
            gate.execution,
            moe=replace(gate.execution.moe, moe_transport_kind=Slot.of(op_enums.parse_moe_transport_kind(transport.kind))),
        ),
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


def bind_expert_slot_work_logical(
    nodes: Sequence[LogicalOpNode], *, slot_work: PhysicalSlotWork, barrier: bool | str = False,
) -> tuple[LogicalOpNode, ...]:
    """Attach resolved physical-slot reads to routed grouped-GEMM SSA ``LogicalOpNode`` records."""
    result: list[LogicalOpNode] = []
    barrier_bytes = slot_work.critical_rank_weight_read_bytes()
    for node in nodes:
        moe = node.execution.moe
        rank_slot = node.sharding.ep_rank
        if not rank_slot.present or not (
            moe.routed_weight_read_bytes.present or node.execution.lowering.matrix_weight_bank_groups.present
        ):
            result.append(node)
            continue
        rank = rank_slot.value
        if rank < 0 or rank >= len(slot_work.per_rank_slot_rows):
            raise ModelingError(f"expert_slot_work_rank_invalid:{rank}")
        if barrier == "rank":
            active_bytes = slot_work.rank_barrier_weight_read_bytes(rank)
        elif barrier:
            active_bytes = barrier_bytes
        else:
            active_bytes = slot_work.weight_read_bytes(rank)
        result.append(replace(
            node,
            quant=replace(
                node.quant,
                packed_weight_bytes=Slot.of(int(active_bytes)) if active_bytes.is_integer() else EMPTY_SLOT,
            ),
            execution=replace(node.execution, moe=replace(moe, routed_weight_read_bytes=Slot.of(active_bytes))),
        ))
    return tuple(result)


def bind_expert_slots_logical(
    nodes: Sequence[LogicalOpNode], *, model: ModelSpec, plan: LayerPlan, parallel: ParallelSpec,
    routing: RoutingPolicy, runtime_routing: Mapping[str, JsonValue],
    routing_realization: _SlotRoutingRealization | None, group_tokens: int,
    expert_width: int, latent: int, barrier: bool | str = False,
) -> tuple[LogicalOpNode, ...]:
    """Bind each routed SSA matrix's active weight read to its physical slot plan."""
    _, slot_routing = split_routing_features(runtime_routing)
    slot_plan = expert_slot_plan(plan, parallel, routing=slot_routing)
    exact_realization = _exact_slot_realization(routing_realization, slot_plan, int(plan.num_experts))
    declared = routing_realization.expert_rows if routing_realization is not None else ()
    if declared and len(declared) == int(plan.num_experts):
        assignments = sum(float(value) for value in declared)
        denominator = assignments / max(1, int(plan.top_k))
        inclusions = tuple(float(value) / denominator if denominator > 0.0 else 0.0 for value in declared)
    else:
        rows, _active = routing.expert_moments(model, plan, int(group_tokens))
        denominator = float(group_tokens)
        inclusions = tuple(float(value) / denominator if denominator > 0.0 else 0.0 for value in rows)
    experts = max(1, int(plan.num_experts))
    gate_unit = float(model.quant.value.matrix_bytes(2 * expert_width, latent, "routed_expert"))
    down_unit = float(model.quant.value.matrix_bytes(latent, expert_width, "routed_expert"))
    gate_work = physical_slot_work(
        slot_plan=slot_plan, logical_inclusions=inclusions, global_tokens=int(group_tokens),
        packed_weight_bytes=tuple([gate_unit] * experts), routing_realization=exact_realization,
    )
    down_work = physical_slot_work(
        slot_plan=slot_plan, logical_inclusions=inclusions, global_tokens=int(group_tokens),
        packed_weight_bytes=tuple([down_unit] * experts), routing_realization=exact_realization,
    )
    kinds = {node.op_id: node.execution.moe.expert_slot_weight_kind.text_or("") for node in nodes}
    gate_bound = {
        node.op_id: node for node in bind_expert_slot_work_logical(
            tuple(node for node in nodes if kinds[node.op_id] == "gate_up"),
            slot_work=gate_work, barrier=barrier,
        )
    }
    down_bound = {
        node.op_id: node for node in bind_expert_slot_work_logical(
            tuple(node for node in nodes if kinds[node.op_id] == "down"),
            slot_work=down_work, barrier=barrier,
        )
    }
    return tuple(
        lookup_or(gate_bound, node.op_id, lookup_or(down_bound, node.op_id, node))
        for node in nodes
    )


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


def _moe_ancestors_and_descendants_logical(
    nodes: Sequence[LogicalOpNode],
) -> tuple[set[str], set[str], set[str]]:
    """Compute structural ancestor/descendant sets around ``grouped_gemm`` SSA nodes."""
    local_ids = {node.op_id for node in nodes}
    preds = {node.op_id: tuple(d for d in node.data_deps if d in local_ids) for node in nodes}
    succs: dict[str, list[str]] = {node.op_id: [] for node in nodes}
    for node in nodes:
        for dep in preds[node.op_id]:
            succs[dep].append(node.op_id)
    gmm_ids = {node.op_id for node in nodes if node.semantic_kind == "grouped_gemm"}
    ancestors: set[str] = set()
    stack = list(gmm_ids)
    while stack:
        cur = stack.pop()
        for dep in lookup_or(preds, cur, ()):
            if dep not in ancestors:
                ancestors.add(dep)
                stack.append(dep)
    descendants: set[str] = set()
    stack = list(gmm_ids)
    while stack:
        cur = stack.pop()
        for nxt in lookup_or(succs, cur, ()):
            if nxt not in descendants:
                descendants.add(nxt)
                stack.append(nxt)
    return gmm_ids, ancestors, descendants


def _classify_moe_node_phases_logical(
    node: LogicalOpNode, *, gmm_ids: set[str], ancestors: set[str], descendants: set[str],
    has_ep_transport: bool = False, has_fused_work: bool = False,
) -> tuple[str, ...]:
    """Classify one MoE SSA ``LogicalOpNode`` into its pure mathematical phase(s)."""
    if node.execution.moe.ffn_category.text_or("") == "shared_expert":
        return ()
    effects = set(node.execution.fusion.semantic_effects)
    family = node.semantic_kind
    if family == "grouped_gemm":
        mega = node.execution.moe.megamoe_geometry
        mega_comm = mega.present and (mega.value.dispatch_link_bytes > 0.0 or mega.value.combine_link_bytes > 0.0)
        has_ep_exchange = (
            has_ep_transport
            or mega_comm
            or node.sharding.comm_group_size.value_or(1) > 1
            or node.sharding.peer_traffic.present
        )
        is_fused_moe = (
            has_ep_exchange
            or node.sharding.collective.present
            or mega.present
            or (
                not node.execution.moe.expert_slot_weight_kind.present
                and len(gmm_ids) == 1
                and has_fused_work
            )
        )
        if is_fused_moe:
            phases = ["grouped_expert_gemm_up", "gated_activation", "grouped_expert_gemm_down", "cross_rank_combine"]
            if has_ep_exchange:
                phases.insert(0, "cross_rank_dispatch")
            return tuple(phases)
        w_kind = node.execution.moe.expert_slot_weight_kind.text_or("")
        if w_kind == "down" or (w_kind != "gate_up" and node.op_id in descendants):
            return ("grouped_expert_gemm_down",)
        return ("grouped_expert_gemm_up",)
    if family in _MOE_ACTIVATION_FAMILIES:
        return ("gated_activation",)
    if family == "quantize" and (
        bool({"swiglu", "situ"} & set(node.execution.fusion.member_recipes))
        or (node.op_id in descendants and node.op_id in ancestors)
    ):
        return ("gated_activation",)
    if "moe_weighted_unpermute" in effects:
        return ("cross_rank_combine",)
    if family in _MOE_COLLECTIVE_FAMILIES:
        return ("cross_rank_combine",) if node.op_id in descendants else ("cross_rank_dispatch",)
    if family in _MOE_ROUTE_FAMILIES or (family == "routing" and node.op_id not in descendants):
        return ("moe_route",)
    if family == "routing" and node.op_id in descendants:
        return ("cross_rank_combine",)
    if node.op_id in descendants and node.op_id in ancestors:
        return ("gated_activation",)
    if gmm_ids and node.op_id in ancestors and family in {"elementwise", "cast", "tensor_select"}:
        return ("moe_route",)
    return ()


def derive_moe_phase_op_ids_logical(
    nodes: Sequence[LogicalOpNode], *, ep_transport_ids: Collection[str] = (), fused_work_ids: Collection[str] = (),
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Map MoE block SSA nodes into the 6 pure mathematical MoE phases."""
    gmm_ids, ancestors, descendants = _moe_ancestors_and_descendants_logical(nodes)
    ep_set, work_set = frozenset(ep_transport_ids), frozenset(fused_work_ids)
    buckets: dict[str, list[str]] = {phase: [] for phase in MOE_PHASE_NAMES}
    for node in nodes:
        for phase in _classify_moe_node_phases_logical(
            node, gmm_ids=gmm_ids, ancestors=ancestors, descendants=descendants,
            has_ep_transport=node.op_id in ep_set, has_fused_work=node.op_id in work_set,
        ):
            buckets[phase].append(node.op_id)
    return tuple((phase, tuple(buckets[phase])) for phase in MOE_PHASE_NAMES if buckets[phase])
