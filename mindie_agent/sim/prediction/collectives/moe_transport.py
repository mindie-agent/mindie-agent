# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""MoE transport ABI binding, actual source-issuance accounting, and shared overlap ordering.

[Role] Retain the three backend core routines previously embedded in
  ``feedforward.py``: routed transport ABI binding, actual owner source-token
  issuance calculation, and staged-MC2 shared-expert overlap reordering.
[Invariants] Zero frontend graph assembly logic; operates purely on typed
  contracts and SSA ``LogicalOpNode`` sequences.
[Timeouts & Locks] Pure in-memory transforms; no locks or I/O.
[Side-Effect Policy] Returns immutable contracts and node tuples.
"""
from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, Protocol, runtime_checkable

from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.hub_contracts import (
    MoeTransportBindingContract,
    ResolvedAbiCapability,
)
from mindie_agent.sim.ir.leaf_linkage import (
    RoutingAllocationBasis,
    RoutingApplicabilityScope,
    RoutingPolicyKind,
    RoutingRealizationContract,
    RoutingRealizationMode,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    OpQuantContract,
)
from mindie_agent.sim.ir.op_enums import (
    MoeExpectedPairing,
    MoeRoutingBasis,
    MoeTransportKind,
    NumericFormat,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    LogicalAbiDeclaration,
    Mc2RoutingDeclaration,
    TransportExecutionDeclaration,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.fusion_regions import lookup_or
from mindie_agent.sim.prediction.sharding.routing import (
    ContinuousBalancedRouting,
    ExplicitTokenRouting,
    GroupedBalancedRouting,
    SourceForceEplb,
    continuous_balanced_ledger,
    grouped_balanced_ledger,
)
from mindie_agent.sim.prediction.sharding.routing import (
    ledger as force_eplb_ledger,
)
from mindie_agent.sim.prediction.sharding.sequence_parallel import SequenceParallelPlan
from mindie_agent.sim.prediction.ssa.params import SsaOpSpec
from mindie_agent.sim.schema.common import (
    ModelingError,
    align_up,
    dtype_bytes,
    normal_max_order_z,
)
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.runtime_contracts import Software
from mindie_agent.sim.schema.subgraphs import MOE_PHASE_NAMES
from mindie_agent.sim.schema.workload import RequestView

_MOE_ROUTE_FAMILIES = frozenset({
    "router", "topk", "sigmoid", "moe_init_routing", "histogram",
})
_MOE_COLLECTIVE_FAMILIES = frozenset({
    "alltoall", "alltoallv", "allgather", "allreduce", "reduce_scatter", "mc2_protocol",
})
_MOE_ACTIVATION_FAMILIES = frozenset({
    "swiglu", "situ", "gelu", "silu", "activation", "dequant_swiglu_quant", "situ_mx_quant",
})


@runtime_checkable
class SourceTrafficView(Protocol):
    @property
    def valid_local_tokens(self) -> int: ...


@runtime_checkable
class TokenPartitionView(Protocol):
    @property
    def allocated_rows(self) -> int: ...

    @property
    def tp(self) -> int: ...

    @property
    def valid_per_rank(self) -> tuple[int, ...]: ...

    def expected_traffic(self, top_k: int) -> SourceTrafficView: ...


def bind_moe_transport_logical(node: LogicalOpNode, runtime: Software, abi: ResolvedAbiCapability) -> MoeTransportBindingContract:
    """Bind the emitted routed transport SSA node to its admitted ABI."""
    policy = runtime.sharding_overrides.moe_dispatch_quantization or "none"
    if policy not in {"none", "routed_expert"}:
        raise ModelingError(f"moe_transport_quant_policy_invalid:{policy}")
    binding = MoeTransportBindingContract("none" if policy == "none" else "routed_expert", abi)
    if (mode := node.quant.comm_quant_mode).present and mode.value != str(binding.comm_quant_mode):
        raise ModelingError(f"moe_transport_quant_mode_mismatch:{node.op_id}:{mode.value}:{binding.comm_quant_mode}")
    return binding


def _resolve_tp_lane(*, tp: int, tp_lane: int | None = None, ep_owner: int | None = None, parallel: ParallelSpec | None = None) -> int:
    if tp <= 0:
        return 0
    if tp_lane is not None:
        return int(tp_lane) % tp
    if ep_owner is None:
        return 0
    if parallel is not None and parallel.rank_table.present:
        lanes = {int(g[int(ep_owner)]) % tp for g in parallel.rank_table.value if 0 <= int(ep_owner) < len(g)}
        if len(lanes) == 1:
            return next(iter(lanes))
    return int(ep_owner) % tp


def source_issuance(
    *, routing_realization: ExplicitTokenRouting | SourceForceEplb | None, token_partition: TokenPartitionView | None,
    sequence_plan: SequenceParallelPlan | None, plan: LayerPlan, tokens: int, full_tokens: int,
    ep_owner: int | None = None, tp_lane: int | None = None, parallel: ParallelSpec | None = None,
) -> tuple[SourceTrafficView | None, int]:
    """Declared source-traffic view and the rows this owner really issues."""
    source_traffic: SourceTrafficView | None = None
    if isinstance(routing_realization, SourceForceEplb) or (isinstance(routing_realization, ExplicitTokenRouting) and routing_realization.basis == "explicit_token_routing_integer"):
        source_traffic = routing_realization
    elif token_partition and token_partition.allocated_rows != full_tokens:
        source_traffic = token_partition.expected_traffic(plan.top_k)
    if sequence_plan is not None and sum(sequence_plan.valid_per_tp) == 0:
        issued = 0
    elif token_partition is not None:
        issued = token_partition.valid_per_rank[_resolve_tp_lane(tp=token_partition.tp, tp_lane=tp_lane, ep_owner=ep_owner, parallel=parallel)]
    elif source_traffic is not None:
        issued = source_traffic.valid_local_tokens
    elif (sequence_plan is not None and sequence_plan.padding == "right_to_tp" and routing_realization is None
          and sequence_plan.valid_per_tp and 0 < sequence_plan.valid_global < sequence_plan.tokens_global):
        issued = sequence_plan.valid_per_tp[_resolve_tp_lane(tp=sequence_plan.tp, tp_lane=tp_lane, ep_owner=ep_owner, parallel=parallel)]
    else:
        issued = tokens
    return source_traffic, issued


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


_MX_DISPATCH_GROUP = 32
_MX_E4M3_COMBINE_MODE = 4
_MC2_ASSIST_WORDS_PER_SLOT = 128
_A3_TRIPLE_META_BYTES = 76
_FP32_BYTES = 4
_A5_FRAME_PAYLOAD = 480
_A5_FRAME_WIRE = 512
_A5_UB_ALIGN = 32
_ORDER_EPS = 1e-12
Mc2DispatchQuant = Literal["none", "mx", "per_token_int8"]


@dataclass(frozen=True, slots=True)
class MoeEpTokenPartition:
    """Resolved per-EP-rank valid and padded/right-to-TP token ownership."""

    local_allocated_tokens: int
    local_valid_tokens: int
    global_valid_tokens: int
    valid_rows_by_rank: tuple[int, ...]
    allocated_rows_by_rank: tuple[int, ...]
    uses_right_to_tp: bool


MoeAllocationLedger = SourceForceEplb | ContinuousBalancedRouting | GroupedBalancedRouting


@dataclass(frozen=True, slots=True)
class MoeEpLoadEstimate:
    """Resolved EP received-row count, active-expert moment, and optional unified allocation ledger."""

    received_rows: int
    expected_active_experts: float
    is_probabilistic: bool
    allocation_ledger: MoeAllocationLedger | None = None


@dataclass(frozen=True, slots=True)
class Mc2StagedSpecBundle:
    """Canonical staged-MC2 phase declarations and port geometry for Arch22/Arch35."""

    forward_phase: Mc2RoutingDeclaration
    backward_phase: Mc2RoutingDeclaration
    dispatch_transport_kind: MoeTransportKind
    combine_transport_kind: MoeTransportKind
    dispatch_quant: Mc2DispatchQuant
    payload_dtype: DTypeCode
    combine_comm_quant_mode: int
    capacity_rows: int
    assist_words: int
    scale_dtype: Slot[DTypeCode]
    scale_shape: tuple[int, ...]
    scale_bytes: int
    scale_group: int


def resolve_ep_owner(*, ep: int, dp: int, replica: int) -> int:
    """Map a DP replica to the leading EP rank of its ordered TP lanes."""
    if dp > 1 and ep > dp and ep % dp == 0:
        return (replica * (ep // dp)) % ep
    return replica % max(1, ep)


def resolve_ep_token_partition(
    *,
    ep: int,
    dp: int,
    tp: int,
    replica: int,
    active_tokens: int,
    capture_padded_tokens: int,
    views_by_replica: Mapping[int, tuple[RequestView, ...]] | None = None,
    input_sharded: bool = False,
    allocated_dp_rows: tuple[int, ...] = (),
) -> MoeEpTokenPartition:
    """Resolve per-rank token counts across DP-replicated and right-to-TP EP layouts."""
    def valid_chunk_rows(valid: int, allocated: int) -> tuple[int, ...]:
        # Runner padding after a ReduceScatter cannot move valid rows between TP lanes.
        width = math.ceil(valid / tp) if input_sharded else allocated
        return tuple(max(0, min(width, valid - lane * width)) for lane in range(tp))

    padded = max(active_tokens, capture_padded_tokens)
    if ep <= 1:
        return MoeEpTokenPartition(padded, active_tokens, active_tokens, (active_tokens,), (padded,), False)
    if dp <= 1 and tp > 1:
        local_alloc = max(1, math.ceil(padded / tp))
        valid_tp = valid_chunk_rows(active_tokens, local_alloc)
        valid_ep = tuple(valid_tp[rank % tp] for rank in range(ep))
        alloc_ep = (local_alloc,) * ep
        return MoeEpTokenPartition(local_alloc, valid_tp[replica % tp], sum(valid_ep), valid_ep, alloc_ep, True)
    dp_rows: tuple[int, ...]
    if views_by_replica and len(views_by_replica) == dp:
        dp_rows = tuple(
            sum(v.q_len for v in views_by_replica[rep] if not v.padding)
            for rep in sorted(views_by_replica)
        )
    else:
        dp_rows = (active_tokens,) * max(1, dp)
    if allocated_dp_rows:
        if (len(allocated_dp_rows) != dp or not 0 <= replica < dp or allocated_dp_rows[replica] != padded
                or any(cap < count for cap, count in zip(allocated_dp_rows, dp_rows, strict=True))):
            raise ModelingError(f"moe_invalid_dp_allocation:{replica}:{dp_rows}:{allocated_dp_rows}:{padded}")
    else:
        allocated_dp_rows = tuple(
            max(padded, count) if rank == replica else count for rank, count in enumerate(dp_rows)
        )
    if tp <= 1 or ep == dp:
        valid_ep = tuple(dp_rows[rank % dp] for rank in range(ep))
        alloc_ep = tuple(allocated_dp_rows[rank % dp] for rank in range(ep))
        local = replica % dp
        return MoeEpTokenPartition(allocated_dp_rows[local], dp_rows[local], sum(valid_ep), valid_ep, alloc_ep, False)
    valid_list: list[int] = []
    alloc_list: list[int] = []
    for rep_tokens, allocation in zip(dp_rows, allocated_dp_rows, strict=True):
        rep_alloc = max(1, math.ceil(allocation / tp))
        valid_list.extend(valid_chunk_rows(rep_tokens, rep_alloc))
        alloc_list.extend((rep_alloc,) * tp)
    valid_ep = tuple(valid_list[rank % len(valid_list)] for rank in range(ep))
    alloc_ep = tuple(alloc_list[rank % len(alloc_list)] for rank in range(ep))
    my_rank = resolve_ep_owner(ep=ep, dp=dp, replica=replica)
    return MoeEpTokenPartition(alloc_ep[my_rank], valid_ep[my_rank], sum(valid_ep), valid_ep, alloc_ep, True)


def _straggler_ep_moments(
    num_experts: int, top_k: int, ep: int, global_tokens: int, local_experts: int,
) -> tuple[float, float]:
    """Closed-form O(1) uniform order-statistic slowest EP rank rows and active experts."""
    if global_tokens <= 0 or top_k <= 0 or num_experts <= 0 or local_experts <= 0:
        return 0.0, 0.0
    total_rows = float(global_tokens * top_k)
    mean_rows = total_rows / float(max(1, ep))
    inclusion = min(1.0, float(top_k) / float(num_experts))
    a_i = -math.expm1(global_tokens * math.log1p(-inclusion)) if 0.0 < inclusion < 1.0 else 1.0
    if ep <= 1:
        return mean_rows, float(local_experts) * a_i
    rank_share = min(1.0, max(0.0, mean_rows / max(1.0, total_rows)))
    fpc = max(0.0, 1.0 - float(top_k - 1) / float(max(1, num_experts - 1)))
    hypergeom_var = total_rows * rank_share * (1.0 - rank_share) * fpc
    uncertain_local = float(local_experts) * inclusion
    uncertain_var = min(uncertain_local * (1.0 - inclusion), uncertain_local * (1.0 - rank_share))
    row_var = min(hypergeom_var, float(global_tokens) * uncertain_var)
    active_ranks = min(ep, max(1, math.ceil(total_rows - _ORDER_EPS)))
    z_order = normal_max_order_z(active_ranks)
    row_upper = min(total_rows, float(global_tokens * min(top_k, local_experts)))
    row_lower = float(math.ceil(mean_rows - _ORDER_EPS))
    r_max = float(min(int(round(row_upper)), max(int(row_lower), int(round(mean_rows + z_order * math.sqrt(max(0.0, row_var)))))))
    mu_act = float(local_experts) * a_i
    total_act = float(num_experts) * a_i
    var_act = float(local_experts) * a_i * (1.0 - a_i) * (1.0 - 1.0 / float(max(2, ep)))
    act_lower = max(1.0, float(math.ceil(total_act / float(ep) - _ORDER_EPS)))
    a_max = min(float(local_experts), r_max, max(act_lower, mu_act + z_order * math.sqrt(max(0.0, var_act))))
    return r_max, a_max


def resolve_ep_load_estimate(
    *,
    model: ModelSpec,
    plan: LayerPlan,
    schema_parallel: ParallelSpec,
    partition: MoeEpTokenPartition,
    top_k: int,
    ep: int,
    force_eplb_active: bool,
    total_redundant_slots: int,
    probabilistic_allowed: bool,
    routing_assumption: Literal["probabilistic", "continuous_balanced", "grouped_balanced"] = "probabilistic",
    routing_phase: int = 0,
    ep_rank: int = 0,
    physical_experts: int = 0,
) -> MoeEpLoadEstimate:
    """Resolve slowest-rank received rows and unified integer allocation ledger for grouped MoE."""
    del model, schema_parallel
    experts_n = physical_experts if physical_experts > 0 else (plan.num_experts + total_redundant_slots)
    owner = ep_rank % max(1, ep)
    can_build_ledger = (
        ep > 1
        and experts_n > 0
        and experts_n % ep == 0
        and 0 < top_k <= experts_n
        and len(partition.valid_rows_by_rank) == ep
        and len(partition.allocated_rows_by_rank) == ep
    )
    if can_build_ledger and force_eplb_active and partition.allocated_rows_by_rank[owner] > 0:
        src_ledger = force_eplb_ledger(
            experts_n, ep, top_k, partition.allocated_rows_by_rank[owner],
            sum(partition.valid_rows_by_rank),
            valid_by_rank=partition.valid_rows_by_rank,
            allocated_by_rank=partition.allocated_rows_by_rank,
            owner=owner,
        )
        return MoeEpLoadEstimate(
            received_rows=sum(src_ledger.local_expert_rows),
            expected_active_experts=float(src_ledger.active),
            is_probabilistic=False,
            allocation_ledger=src_ledger,
        )
    if can_build_ledger and not force_eplb_active and routing_assumption == "grouped_balanced":
        groups_used = plan.router_group_topk if plan.router_group_topk > 0 else min(top_k, ep)
        if top_k % groups_used != 0:
            groups_used = min(top_k, ep)
        max_groups = plan.router_group_topk if plan.router_group_topk > 0 else groups_used
        grp_ledger = grouped_balanced_ledger(
            experts_n, ep, top_k, partition.valid_rows_by_rank,
            groups_used=groups_used,
            max_groups=max_groups,
            allocated_by_rank=partition.allocated_rows_by_rank,
            owner=owner,
        )
        active_cnt = sum(1 for c in grp_ledger.local_expert_rows if c > 0)
        return MoeEpLoadEstimate(
            received_rows=sum(grp_ledger.local_expert_rows),
            expected_active_experts=float(active_cnt),
            is_probabilistic=False,
            allocation_ledger=grp_ledger,
        )
    if can_build_ledger and not force_eplb_active and routing_assumption == "continuous_balanced":
        bal_ledger = continuous_balanced_ledger(
            experts_n, ep, top_k, partition.valid_rows_by_rank,
            allocated_by_rank=partition.allocated_rows_by_rank,
            phase=routing_phase, owner=owner,
        )
        return MoeEpLoadEstimate(
            received_rows=sum(bal_ledger.local_expert_rows),
            expected_active_experts=float(bal_ledger.active),
            is_probabilistic=False,
            allocation_ledger=bal_ledger,
        )
    if ep > 1 and probabilistic_allowed and not force_eplb_active and total_redundant_slots == 0:
        local_experts = max(1, plan.num_experts // ep)
        recv_f, active_f = _straggler_ep_moments(plan.num_experts, top_k, ep, partition.global_valid_tokens, local_experts)
        return MoeEpLoadEstimate(
            received_rows=max(1, math.ceil(recv_f)),
            expected_active_experts=active_f,
            is_probabilistic=True,
        )
    if can_build_ledger and not force_eplb_active:
        bal_ledger = continuous_balanced_ledger(
            experts_n, ep, top_k, partition.valid_rows_by_rank,
            allocated_by_rank=partition.allocated_rows_by_rank,
            phase=routing_phase, owner=owner,
        )
        recv_rows = sum(bal_ledger.local_expert_rows)
        return MoeEpLoadEstimate(
            received_rows=recv_rows if sum(partition.valid_rows_by_rank) > 0 else max(1, recv_rows),
            expected_active_experts=float(bal_ledger.active),
            is_probabilistic=False,
            allocation_ledger=bal_ledger,
        )
    balanced_rows = max(1, (partition.global_valid_tokens * top_k + max(1, ep) - 1) // max(1, ep))
    return MoeEpLoadEstimate(
        received_rows=balanced_rows,
        expected_active_experts=float(balanced_rows),
        is_probabilistic=False,
    )


def _a5_framed_packet_bytes(payload_bytes: int, scale_bytes: int, *, is_dispatch: bool) -> int:
    if is_dispatch:
        aligned = align_up(payload_bytes + scale_bytes, _A5_UB_ALIGN)
        return math.ceil((aligned + _A5_UB_ALIGN) / _A5_FRAME_PAYLOAD) * _A5_FRAME_WIRE
    return math.ceil(payload_bytes / _A5_FRAME_PAYLOAD) * _A5_FRAME_WIRE


def build_mc2_staged_bundle(
    *,
    mc2_uses_v3: bool,
    ep: int,
    hidden: int,
    top_k: int,
    logical_experts: int,
    local_physical_experts: int,
    act_dtype: DTypeCode,
    act_quant_kind: Literal["none", "dynamic_quant", "dynamic_mx_quant"],
    quant_act_dtype: DTypeCode,
    linear_method: str,
    is_mx: bool,
    partition: MoeEpTokenPartition,
    load: MoeEpLoadEstimate,
    routing_contract: RoutingRealizationContract | None = None,
    mc2_global_bs: int | None = None,
) -> Mc2StagedSpecBundle:
    """Build exact Arch35 fullmesh or Arch22 V2 MC2 routing declarations and buffer geometry."""
    if partition.valid_rows_by_rank and sum(partition.valid_rows_by_rank) != partition.global_valid_tokens:
        raise ModelingError("mc2_staged_partition_valid_tokens_conservation_mismatch")
    if routing_contract is not None and partition.valid_rows_by_rank:
        expected_slots = sum(partition.valid_rows_by_rank) * top_k
        if routing_contract.drop_pad_mode == "dropless" and routing_contract.global_routed_tokens != expected_slots:
            raise ModelingError("mc2_staged_routing_contract_valid_slots_mismatch")
    is_a5 = mc2_uses_v3
    if is_a5 and is_mx and quant_act_dtype == DTypeCode.FP8_E4M3:
        d_quant: Mc2DispatchQuant = "mx"
        payload_dt = DTypeCode.FP8_E4M3
    elif act_quant_kind == "dynamic_quant" and quant_act_dtype == DTypeCode.INT8:
        d_quant = "per_token_int8"
        payload_dt = DTypeCode.INT8
    else:
        d_quant = "none"
        payload_dt = act_dtype
    exact_peers = (
        routing_contract.peer_assignment_rows
        if (routing_contract is not None and routing_contract.peer_assignment_rows)
        else ()
    )
    recv_rows = routing_contract.local_received_tokens if (exact_peers and routing_contract is not None) else load.received_rows
    disp_payload_b = round(hidden * dtype_bytes(payload_dt.value))
    disp_scale_row_b = (hidden // _MX_DISPATCH_GROUP) if d_quant == "mx" else (_FP32_BYTES if d_quant == "per_token_int8" else 0)
    if is_a5:
        combine_mode = _MX_E4M3_COMBINE_MODE if linear_method == "mx_fp8" else 0
        d_pkt_b = _a5_framed_packet_bytes(disp_payload_b, disp_scale_row_b, is_dispatch=True)
        comb_payload_b = hidden if combine_mode == _MX_E4M3_COMBINE_MODE else round(hidden * dtype_bytes(act_dtype.value))
        c_pkt_b = _a5_framed_packet_bytes(comb_payload_b, 0, is_dispatch=False)
        if exact_peers:
            fwd_mat = tuple(
                tuple(0.0 if s == d else float(exact_peers[s][d] * d_pkt_b) for d in range(ep))
                for s in range(ep)
            )
            bwd_mat = tuple(
                tuple(0.0 if s == d else float(exact_peers[d][s] * c_pkt_b) for d in range(ep))
                for s in range(ep)
            )
            basis_val: MoeRoutingBasis = (
                "source_cursor_and_active_mask_exact_integer_matrix"
                if (routing_contract is not None and routing_contract.routing_policy == "source_force_eplb")
                else "continuous_cursor_exact_integer_matrix"
            )
            pairing_val: MoeExpectedPairing = "source"
        else:
            src_vals = tuple(float(rows * top_k) for rows in partition.valid_rows_by_rank)
            total_src = sum(src_vals)
            dst_vals = (total_src / float(ep),) * ep if total_src > 0.0 else (0.0,) * ep
            fwd_mat = tuple(
                tuple(
                    (src_vals[s] * dst_vals[d] / total_src * float(d_pkt_b)) if total_src > 0.0 else 0.0
                    for d in range(ep)
                )
                for s in range(ep)
            )
            bwd_mat = tuple(
                tuple(
                    (src_vals[d] * dst_vals[s] / total_src * float(c_pkt_b)) if total_src > 0.0 else 0.0
                    for d in range(ep)
                )
                for s in range(ep)
            )
            basis_val = "uniform_peer_payload"
            pairing_val = "conditional_uniform_destination"
        eff_global_bs = (
            mc2_global_bs
            if mc2_global_bs is not None
            else (0 if partition.valid_rows_by_rank != partition.allocated_rows_by_rank else partition.local_allocated_tokens * ep)
        )
        capacity = max(recv_rows, partition.local_allocated_tokens * ep * min(local_physical_experts, top_k))
        assist_words = max(partition.local_allocated_tokens * top_k, capacity * _MC2_ASSIST_WORDS_PER_SLOT)
        scale_dt: Slot[DTypeCode]
        if d_quant == "mx":
            scale_dt = Slot.of(DTypeCode.FP8_E8M0)
            scale_shape: tuple[int, ...] = (recv_rows, hidden // (2 * _MX_DISPATCH_GROUP), 2)
            scale_bytes = recv_rows * (hidden // _MX_DISPATCH_GROUP)
            scale_group = _MX_DISPATCH_GROUP
        elif d_quant == "per_token_int8":
            scale_dt = Slot.of(DTypeCode.FP32)
            scale_shape = (recv_rows,)
            scale_bytes = recv_rows * _FP32_BYTES
            scale_group = hidden
        else:
            scale_dt, scale_shape, scale_bytes, scale_group = EMPTY_SLOT, (), 0, 0
        fwd_phase = Mc2RoutingDeclaration(
            kind=Slot.of("dispatch"), width=Slot.of(hidden), dtype=Slot.of(act_dtype),
            payload_dtype=Slot.of(payload_dt), experts=Slot.of(logical_experts), ep=Slot.of(ep), top_k=Slot.of(top_k),
            global_bs=Slot.of(eff_global_bs),
            source_tokens=Slot.of(float(partition.local_allocated_tokens)),
            valid_source_tokens=Slot.of(float(partition.local_valid_tokens)),
            source_assignments=Slot.of(float(partition.local_valid_tokens * top_k)),
            received_assignments=Slot.of(float(recv_rows)),
            dispatch_quant=Slot.of(d_quant), route_reverse=Slot.of(False),
            payload_basis=Slot.of(basis_val),
            moe_expected_pairing=Slot.of(pairing_val),
            route_matrix=exact_peers,
            route_matrix_bytes=fwd_mat,
        )
        bwd_phase = Mc2RoutingDeclaration(
            kind=Slot.of("combine"), width=Slot.of(hidden), dtype=Slot.of(act_dtype),
            experts=Slot.of(logical_experts), ep=Slot.of(ep), top_k=Slot.of(top_k),
            global_bs=Slot.of(eff_global_bs),
            source_tokens=Slot.of(float(partition.local_valid_tokens)),
            valid_source_tokens=Slot.of(float(partition.local_valid_tokens)),
            source_assignments=Slot.of(float(recv_rows)),
            received_assignments=Slot.of(float(partition.local_valid_tokens * top_k)),
            comm_quant_mode=Slot.of(combine_mode), route_reverse=Slot.of(True),
            payload_basis=Slot.of(basis_val),
            moe_expected_pairing=Slot.of(pairing_val),
            route_matrix=exact_peers,
            route_matrix_bytes=bwd_mat,
        )
        disp_kind = op_enums.parse_moe_transport_kind(f"arch35_fullmesh_{d_quant}")
        return Mc2StagedSpecBundle(
            forward_phase=fwd_phase, backward_phase=bwd_phase,
            dispatch_transport_kind=disp_kind, combine_transport_kind="arch35_fullmesh",
            dispatch_quant=d_quant, payload_dtype=payload_dt, combine_comm_quant_mode=combine_mode,
            capacity_rows=capacity, assist_words=assist_words,
            scale_dtype=scale_dt, scale_shape=scale_shape, scale_bytes=scale_bytes, scale_group=scale_group,
        )

    disp_wire_row = disp_payload_b + disp_scale_row_b + _A3_TRIPLE_META_BYTES
    comb_wire_row = round(hidden * dtype_bytes(act_dtype.value))
    alloc_global_bs = partition.local_allocated_tokens * ep
    global_bs = mc2_global_bs if mc2_global_bs is not None else alloc_global_bs
    capacity_a3 = max(recv_rows, alloc_global_bs * min(local_physical_experts, top_k))
    assist_a3 = max(partition.local_allocated_tokens * top_k, capacity_a3 * _MC2_ASSIST_WORDS_PER_SLOT)
    if exact_peers:
        fwd_mat_a3 = tuple(
            tuple(0.0 if s == d else float(exact_peers[s][d] * disp_wire_row) for d in range(ep))
            for s in range(ep)
        )
        bwd_mat_a3 = tuple(
            tuple(0.0 if s == d else float(exact_peers[d][s] * comb_wire_row) for d in range(ep))
            for s in range(ep)
        )
    else:
        fwd_peer = (float(partition.local_valid_tokens * top_k) / float(ep)) * float(disp_wire_row)
        bwd_peer = (float(recv_rows) / float(ep)) * float(comb_wire_row)
        fwd_mat_a3 = tuple(tuple(0.0 if s == d else fwd_peer for d in range(ep)) for s in range(ep))
        bwd_mat_a3 = tuple(tuple(0.0 if s == d else bwd_peer for d in range(ep)) for s in range(ep))
    if d_quant == "per_token_int8":
        sc_dt_a3: Slot[DTypeCode] = Slot.of(DTypeCode.FP32)
        sc_shape_a3: tuple[int, ...] = (recv_rows,)
        sc_bytes_a3 = recv_rows * _FP32_BYTES
        sc_grp_a3 = hidden
    else:
        sc_dt_a3, sc_shape_a3, sc_bytes_a3, sc_grp_a3 = EMPTY_SLOT, (), 0, 0
    fwd_a3 = Mc2RoutingDeclaration(
        kind=Slot.of("dispatch"), width=Slot.of(hidden), input_dtype=Slot.of(act_dtype),
        experts=Slot.of(logical_experts), ep=Slot.of(ep), top_k=Slot.of(top_k),
        global_bs=Slot.of(global_bs), enable_group_send=Slot.of(False),
        source_tokens=Slot.of(float(partition.local_allocated_tokens)),
        valid_source_tokens=Slot.of(float(partition.local_valid_tokens)),
        source_assignments=Slot.of(float(partition.local_valid_tokens * top_k)),
        received_assignments=Slot.of(float(recv_rows)),
        dispatch_quant=Slot.of(d_quant), route_matrix=exact_peers, route_matrix_bytes=fwd_mat_a3,
    )
    bwd_a3 = Mc2RoutingDeclaration(
        kind=Slot.of("combine"), width=Slot.of(hidden), input_dtype=Slot.of(act_dtype),
        experts=Slot.of(logical_experts), ep=Slot.of(ep), top_k=Slot.of(top_k),
        global_bs=Slot.of(global_bs), enable_group_send=Slot.of(False),
        source_tokens=Slot.of(float(partition.local_allocated_tokens)),
        valid_source_tokens=Slot.of(float(partition.local_valid_tokens)),
        source_assignments=Slot.of(float(partition.local_valid_tokens * top_k)),
        received_assignments=Slot.of(float(recv_rows)),
        dispatch_quant=Slot.of(d_quant), route_matrix=exact_peers, route_matrix_bytes=bwd_mat_a3,
    )
    return Mc2StagedSpecBundle(
        forward_phase=fwd_a3, backward_phase=bwd_a3,
        dispatch_transport_kind="arch22_mc2_v2", combine_transport_kind="arch22_mc2_v2",
        dispatch_quant=d_quant, payload_dtype=payload_dt, combine_comm_quant_mode=0,
        capacity_rows=capacity_a3, assist_words=assist_a3,
        scale_dtype=sc_dt_a3, scale_shape=sc_shape_a3, scale_bytes=sc_bytes_a3, scale_group=sc_grp_a3,
    )


def bind_mc2_staged_node_contracts(
    node: SsaOpSpec,
    *,
    ep: int,
    ep_rank: int,
    top_k: int,
    num_experts: int,
    native_sym: str,
    comm_stage: Literal["dispatch", "combine"],
    bundle: Mc2StagedSpecBundle,
    act_dtype: DTypeCode,
    partition: MoeEpTokenPartition,
) -> SsaOpSpec:
    """Attach canonical Arch22/Arch35 staged MC2 phase, quant, and port contracts."""
    nk = Slot.of(SymbolName(native_sym))
    base_abi = node.logical_attrs.abi.value_or(LogicalAbiDeclaration())
    is_disp = comm_stage == "dispatch"
    phase = bundle.forward_phase if is_disp else bundle.backward_phase
    tr_kind = bundle.dispatch_transport_kind if is_disp else bundle.combine_transport_kind
    tr = replace(node.execution.transport.value_or(TransportExecutionDeclaration()), mc2_phase=Slot.of(phase))
    q_node, log_ins, cqm = node.quant, node.logical_inputs, node.logical_attrs.comm_quant_mode
    ports_node = node.ports
    if is_disp:
        qmode: op_enums.CommQuantMode = (
            "mxfp8" if bundle.dispatch_quant == "mx"
            else ("per_token_int8" if bundle.dispatch_quant == "per_token_int8" else "none")
        )
        q_node = replace(
            q_node, source_dtype=Slot.of(act_dtype), input_format=Slot.of(act_dtype), input_dtype=Slot.of(act_dtype),
            output_format=Slot.of(bundle.payload_dtype), output_dtype=Slot.of(bundle.payload_dtype),
            payload_dtype=Slot.of(bundle.payload_dtype), dispatch_dtype=Slot.of(bundle.payload_dtype),
            dispatch_quant_mode=Slot.of(qmode),
            activation_scale_format=Slot.of(bundle.scale_dtype.value) if bundle.scale_dtype.present else EMPTY_SLOT,
            activation_scale_shape=Slot.of(bundle.scale_shape) if bundle.scale_shape else EMPTY_SLOT,
            activation_scale_bytes=Slot.of(float(bundle.scale_bytes)) if bundle.scale_bytes else EMPTY_SLOT,
            activation_group_size=Slot.of(bundle.scale_group) if bundle.scale_group else EMPTY_SLOT,
        )
        if log_ins:
            w = log_ins[0].shape[-1]
            x_in = TensorSpec(
                log_ins[0].name, (partition.local_allocated_tokens, w), act_dtype,
                round(partition.local_allocated_tokens * w * dtype_bytes(act_dtype.value)),
            )
            id_in = (
                TensorSpec(log_ins[1].name, (partition.local_valid_tokens, top_k), DTypeCode.INT32, partition.local_valid_tokens * top_k * 4)
                if len(log_ins) > 1 else None
            )
            log_ins = (x_in, id_in, *log_ins[2:]) if id_in is not None else (x_in, *log_ins[1:])
            if ports_node.tensor_inputs:
                upd_ti = []
                for idx_t, tg in enumerate(ports_node.tensor_inputs):
                    if idx_t == 0:
                        upd_ti.append(replace(tg, shape=Slot.of((partition.local_allocated_tokens, w)), layout=EMPTY_SLOT))
                    elif idx_t == 1 and id_in is not None:
                        upd_ti.append(replace(tg, shape=Slot.of((partition.local_valid_tokens, top_k)), layout=EMPTY_SLOT))
                    else:
                        upd_ti.append(tg)
                ports_node = replace(ports_node, tensor_inputs=tuple(upd_ti))
    else:
        q_node = replace(
            q_node, source_dtype=Slot.of(act_dtype), input_format=Slot.of(act_dtype),
            output_format=Slot.of(act_dtype), combine_dtype=Slot.of(act_dtype),
        )
        if bundle.combine_comm_quant_mode > 0:
            cqm = Slot.of(bundle.combine_comm_quant_mode)
    return replace(
        node, source_boundary="kernel", logical_inputs=log_ins, ports=ports_node, quant=q_node,
        sharding=replace(node.sharding, ep_rank=Slot.of(ep_rank)),
        logical_attrs=replace(
            node.logical_attrs,
            abi=Slot.of(replace(base_abi, comm_stage=Slot.of(comm_stage), moe_transport_kind=Slot.of(tr_kind))),
            native_kind=nk, ep=Slot.of(ep), top_k=Slot.of(top_k), num_experts=Slot.of(num_experts), comm_quant_mode=cqm,
        ),
        execution=replace(
            node.execution, transport=Slot.of(tr), lowering=replace(node.execution.lowering, native_kind=nk),
            moe=replace(
                node.execution.moe, num_experts=Slot.of(num_experts), top_k=Slot.of(top_k),
                moe_transport_kind=Slot.of(tr_kind), routing_realization=EMPTY_SLOT,
            ),
        ),
    )


def _build_ledger_routing_realization(
    *,
    eff_ledger: MoeAllocationLedger,
    stage: int,
    layer_idx: int,
    role: str,
    ep: int,
    owner: int,
    logical_experts: int,
    physical_experts: int,
    total_redundant_slots: int,
    top_k: int,
    tokens: int,
    verify_width: int,
    padded_transport_tokens: int | None,
) -> RoutingRealizationContract:
    """Build exact-ledger ``RoutingRealizationContract`` preserving full five-way slot accounting."""
    rank_banks = eff_ledger.rank_expert_rows
    loc_group = rank_banks[owner]
    loc_recv = sum(loc_group)
    rank_totals = tuple(sum(bank) for bank in rank_banks)
    global_routed = sum(rank_totals)
    mean_recv = float(global_routed) / float(ep)
    max_recv = max(rank_totals)
    heaviest_idx = rank_totals.index(max_recv)
    skew = (float(max_recv) / mean_recv) if mean_recv > 0.0 else 1.0
    peer_rows = eff_ledger.peer_assignments
    src_assigns = tuple(sum(row) for row in peer_rows)
    dedup_rows, dedup_red = eff_ledger.deduplicated_peer_traffic()
    src_valid = eff_ledger.valid_tokens_per_rank
    src_alloc = eff_ledger.allocated_by_rank or (tokens,) * ep
    valid_slots_vec = tuple(v * top_k for v in src_valid) if len(src_valid) == ep else src_assigns
    valid_slots_total = sum(valid_slots_vec)
    alloc_slots_vec = tuple(a * top_k for a in src_alloc) if len(src_alloc) == ep else ()
    capacity_slots_total = sum(alloc_slots_vec)
    padded_slots_total = (
        padded_transport_tokens * top_k
        if padded_transport_tokens is not None
        else capacity_slots_total
    )
    dup_sends = max(0, sum(src_assigns) - sum(sum(row) for row in dedup_rows)) if (peer_rows and dedup_rows) else 0
    policy: RoutingPolicyKind
    alloc_basis: RoutingAllocationBasis
    app_scope: RoutingApplicabilityScope
    if isinstance(eff_ledger, SourceForceEplb):
        policy = "source_force_eplb"
        alloc_basis = "source_force_eplb_cursor"
        app_scope = "force_eplb_source_ledger"
        contract_id = f"{stage}:{layer_idx}:{role}:force_eplb:{ep}:r{total_redundant_slots}"
    elif isinstance(eff_ledger, GroupedBalancedRouting):
        policy = "balanced"
        alloc_basis = "grouped_balanced_cursor"
        app_scope = "balanced_expert_ledger"
        suffix = f":r{total_redundant_slots}" if total_redundant_slots > 0 else ""
        contract_id = f"{stage}:{layer_idx}:{role}:grouped_balanced_ep:{ep}{suffix}"
    else:
        policy = "balanced"
        alloc_basis = "continuous_balanced_cursor"
        app_scope = "balanced_expert_ledger"
        suffix = f":r{total_redundant_slots}" if total_redundant_slots > 0 else ""
        contract_id = f"{stage}:{layer_idx}:{role}:continuous_balanced_ep:{ep}{suffix}"
    return RoutingRealizationContract(
        contract_id=contract_id,
        routing_policy=policy,
        ep_world_size=ep,
        num_logical_experts=logical_experts,
        num_physical_experts=physical_experts,
        redundant_slots=total_redundant_slots,
        top_k=top_k,
        global_routed_tokens=global_routed,
        local_input_tokens=tokens,
        local_received_tokens=loc_recv,
        per_expert_token_counts=loc_group,
        active_experts_per_rank=sum(1 for count in loc_group if count > 0),
        mean_rank_received_tokens=mean_recv,
        max_rank_received_tokens=max_recv,
        straggler_skew_ratio=skew,
        straggler_rank_token_counts=rank_banks[heaviest_idx],
        is_draft_layer=role == "draft",
        verify_width=verify_width,
        valid_tokens=eff_ledger.valid_global_tokens,
        uniform_source_assignments=valid_slots_vec,
        peer_assignment_rows=peer_rows,
        deduplicated_peer_rows=dedup_rows,
        deduplicated_combine_reductions=dedup_red,
        source_valid_tokens=src_valid,
        source_allocated_tokens=src_alloc,
        allocation_basis=alloc_basis,
        valid_slots=valid_slots_total,
        source_valid_slots=valid_slots_vec,
        capacity_slots=capacity_slots_total,
        source_allocated_slots=alloc_slots_vec,
        padded_transport_slots=max(valid_slots_total, padded_slots_total),
        duplicate_send_slots=dup_sends,
        dropped_routed_tokens=0,
        realization_mode="exact_routing",
        applicability_scope=app_scope,
    )


def _build_probabilistic_or_uniform_routing_realization(
    *,
    stage: int,
    layer_idx: int,
    role: str,
    ep: int,
    logical_experts: int,
    physical_experts: int,
    total_redundant_slots: int,
    top_k: int,
    tokens: int,
    group_rows: tuple[int, ...],
    verify_width: int,
    valid_rank_tokens: tuple[int, ...],
    allocated_rank_tokens: tuple[int, ...],
    padded_transport_tokens: int | None,
    is_probabilistic: bool,
    peak_groups: tuple[int, ...],
) -> RoutingRealizationContract:
    """Build globally valid-slot conserved ``RoutingRealizationContract`` without silent skewed uniformization."""
    routed_rows = sum(group_rows)
    active_experts = sum(1 for count in group_rows if count > 0)
    source_valid = valid_rank_tokens if len(valid_rank_tokens) == ep else (tokens,) * ep
    source_alloc = allocated_rank_tokens if len(allocated_rank_tokens) == ep else source_valid
    valid_global = sum(source_valid)
    valid_slots_vec = tuple(v * top_k for v in source_valid)
    valid_slots_total = sum(valid_slots_vec)
    alloc_slots_vec = tuple(a * top_k for a in source_alloc)
    capacity_slots_total = sum(alloc_slots_vec)
    padded_slots_total = (
        padded_transport_tokens * top_k
        if padded_transport_tokens is not None
        else capacity_slots_total
    )
    mean_received = (float(valid_slots_total) / float(ep)) if ep > 0 else float(routed_rows)
    max_received = max(routed_rows, sum(peak_groups), math.ceil(mean_received))
    skew_ratio = (float(max_received) / mean_received) if mean_received > 0.0 else 1.0
    is_uniform_exact = (
        not is_probabilistic
        and len(set(source_valid)) <= 1
        and source_valid == source_alloc
        and routed_rows * ep == valid_slots_total
        and padded_slots_total == valid_slots_total
    )
    policy: RoutingPolicyKind
    alloc_basis: RoutingAllocationBasis
    realization_mode: RoutingRealizationMode
    app_scope: RoutingApplicabilityScope
    suffix = f":r{total_redundant_slots}" if total_redundant_slots > 0 else ""
    if is_uniform_exact:
        policy = "balanced"
        alloc_basis = "uniform_balanced"
        realization_mode = "exact_routing"
        app_scope = "synthetic_uniform_test"
        contract_id = f"{stage}:{layer_idx}:{role}:balanced_ep:{ep}{suffix}"
    else:
        policy = "skewed" if len(set(source_valid)) > 1 else "balanced"
        alloc_basis = "probabilistic_ep_estimate"
        realization_mode = "probabilistic_estimate"
        app_scope = "probabilistic_straggler_ep_bound"
        contract_id = f"{stage}:{layer_idx}:{role}:probabilistic_ep:{ep}{suffix}"
    return RoutingRealizationContract(
        contract_id=contract_id,
        routing_policy=policy,
        ep_world_size=ep,
        num_logical_experts=logical_experts,
        num_physical_experts=physical_experts,
        redundant_slots=total_redundant_slots,
        top_k=top_k,
        global_routed_tokens=valid_slots_total,
        local_input_tokens=tokens,
        local_received_tokens=routed_rows,
        per_expert_token_counts=group_rows,
        active_experts_per_rank=active_experts,
        mean_rank_received_tokens=mean_received,
        max_rank_received_tokens=max_received,
        straggler_skew_ratio=skew_ratio,
        straggler_rank_token_counts=peak_groups or group_rows,
        is_draft_layer=role == "draft",
        verify_width=verify_width,
        valid_tokens=valid_global,
        uniform_source_assignments=valid_slots_vec,
        source_valid_tokens=valid_rank_tokens if len(valid_rank_tokens) == ep else source_valid,
        source_allocated_tokens=allocated_rank_tokens if len(allocated_rank_tokens) == ep else source_alloc,
        allocation_basis=alloc_basis,
        valid_slots=valid_slots_total,
        source_valid_slots=valid_slots_vec,
        capacity_slots=capacity_slots_total,
        source_allocated_slots=alloc_slots_vec,
        padded_transport_slots=max(valid_slots_total, padded_slots_total),
        duplicate_send_slots=0,
        dropped_routed_tokens=0,
        realization_mode=realization_mode,
        applicability_scope=app_scope,
    )


def build_ep_routing_realization(
    *,
    stage: int,
    layer_idx: int,
    role: str,
    ep: int,
    logical_experts: int,
    physical_experts: int,
    total_redundant_slots: int,
    force_eplb_active: bool,
    top_k: int,
    tokens: int,
    group_rows: tuple[int, ...],
    verify_width: int,
    ep_rank: int = 0,
    source_ledger: MoeAllocationLedger | None = None,
    valid_rank_tokens: tuple[int, ...] = (),
    allocated_rank_tokens: tuple[int, ...] = (),
    padded_transport_tokens: int | None = None,
    is_probabilistic: bool = False,
    peak_groups: tuple[int, ...] = (),
) -> RoutingRealizationContract:
    """Build exact conserved ``RoutingRealizationContract`` driven by one unified allocation ledger."""
    owner = ep_rank % max(1, ep)
    eff_ledger = source_ledger
    if (
        eff_ledger is None
        and force_eplb_active
        and ep > 1
        and physical_experts > 0
        and physical_experts % ep == 0
        and 0 < top_k <= physical_experts
    ):
        alloc = allocated_rank_tokens if len(allocated_rank_tokens) == ep else (tokens,) * ep
        valid = valid_rank_tokens if len(valid_rank_tokens) == ep else alloc
        if any(a > 0 for a in alloc):
            eff_ledger = force_eplb_ledger(
                physical_experts, ep, top_k, alloc[owner], sum(valid),
                valid_by_rank=valid, allocated_by_rank=alloc, owner=owner,
            )
    if eff_ledger is not None:
        return _build_ledger_routing_realization(
            eff_ledger=eff_ledger,
            stage=stage,
            layer_idx=layer_idx,
            role=role,
            ep=ep,
            owner=owner,
            logical_experts=logical_experts,
            physical_experts=physical_experts,
            total_redundant_slots=total_redundant_slots,
            top_k=top_k,
            tokens=tokens,
            verify_width=verify_width,
            padded_transport_tokens=padded_transport_tokens,
        )
    if force_eplb_active:
        raise ModelingError("source_force_eplb_requires_allocation_ledger")
    return _build_probabilistic_or_uniform_routing_realization(
        stage=stage,
        layer_idx=layer_idx,
        role=role,
        ep=ep,
        logical_experts=logical_experts,
        physical_experts=physical_experts,
        total_redundant_slots=total_redundant_slots,
        top_k=top_k,
        tokens=tokens,
        group_rows=group_rows,
        verify_width=verify_width,
        valid_rank_tokens=valid_rank_tokens,
        allocated_rank_tokens=allocated_rank_tokens,
        padded_transport_tokens=padded_transport_tokens,
        is_probabilistic=is_probabilistic,
        peak_groups=peak_groups,
    )


def megamoe_quant_contract(
    weight_dtype: DTypeCode,
    act_dtype: DTypeCode,
    *,
    weight_format: NumericFormat,
    input_format: NumericFormat,
    output_format: NumericFormat,
    weight_scale_format: Slot[DTypeCode | Literal["none"]],
    act_scale_format: Slot[DTypeCode | Literal["none"]],
) -> OpQuantContract:
    """Build ``OpQuantContract`` attached to a fused ``megamoe`` node."""
    return OpQuantContract(
        weight_dtype=Slot.of(weight_dtype), weight_format=Slot.of(weight_format),
        input_format=Slot.of(input_format), output_format=Slot.of(output_format),
        weight_scale_format=weight_scale_format, activation_scale_format=act_scale_format,
        weight_layout=Slot.of("NZ" if weight_dtype != DTypeCode.BF16 else "ND"),
        compute_dtype=Slot.of(act_dtype),
    )


def bind_ep_collective_node_contracts(
    node: SsaOpSpec,
    *,
    ep: int,
    top_k: int,
    num_experts: int,
    transport_kind: MoeTransportKind,
    comm_stage: Literal["dispatch", "combine"],
    ep_routing: Slot[RoutingRealizationContract],
    scale_dtype: Slot[DTypeCode] = EMPTY_SLOT,
    scale_shape: Sequence[int] | None = None,
    scale_bytes: int = 0,
    scale_group: int = 0,
) -> SsaOpSpec:
    """Attach EP collective ABI, routing realization, and optional scale contract."""
    base_abi = node.logical_attrs.abi.value_or(LogicalAbiDeclaration())
    fusion = node.execution.fusion
    if comm_stage == "dispatch" and transport_kind in {"alltoallv", "alltoall", "ep_alltoall"}:
        effects = (
            fusion.semantic_effects
            if "moe_dispatch" in fusion.semantic_effects
            else (*fusion.semantic_effects, "moe_dispatch")
        )
        fusion = replace(fusion, semantic_effects=effects)
    q_node = node.quant
    if comm_stage == "dispatch" and scale_dtype.present and scale_bytes > 0:
        q_node = replace(
            q_node,
            activation_scale_format=Slot.of(scale_dtype.value),
            activation_scale_shape=Slot.of(tuple(scale_shape)) if scale_shape else EMPTY_SLOT,
            activation_scale_bytes=Slot.of(float(scale_bytes)),
            activation_group_size=Slot.of(scale_group),
        )
    return replace(
        node, quant=q_node,
        logical_attrs=replace(
            node.logical_attrs,
            abi=Slot.of(replace(base_abi, moe_transport_kind=Slot.of(transport_kind), comm_stage=Slot.of(comm_stage))),
            ep=Slot.of(ep), top_k=Slot.of(top_k), num_experts=Slot.of(num_experts),
        ),
        execution=replace(
            node.execution, fusion=fusion,
            moe=replace(
                node.execution.moe, num_experts=Slot.of(num_experts), top_k=Slot.of(top_k),
                moe_transport_kind=Slot.of(transport_kind), routing_realization=ep_routing,
            ),
        ),
    )
