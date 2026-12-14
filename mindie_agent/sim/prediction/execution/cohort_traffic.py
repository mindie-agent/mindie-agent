# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Bind forward and inverse expert traffic from one complete active cohort.

[Role] Give dispatch and combine the same directed source/destination ledger.
[Invariants] Combine transposes dispatch; it never reuses a rank's source total
  as its return total. Scope is this graph, stage and explicit collective ID.
  Unequal DP batches do not imply known unequal expert routing. An explicit
  forward/reverse row-width pair converts rows before transposition; absent it
  preserves the historical byte transpose.
[Timeouts & Locks] O(active graphs + participating ranks squared), no I/O.
[Side-Effect Policy] Returns replaced immutable ops; no engine history.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace

from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import OpShardingContract, PeerTraffic, PeerTrafficRow
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.collectives.plans import bind_peer_traffic, collective_group_axis
from mindie_agent.sim.prediction.frontend.features import FeatureConfig
from mindie_agent.sim.prediction.runtime.contracts import JsonField
from mindie_agent.sim.prediction.sharding.sequence_parallel import derive_node_link_bytes
from mindie_agent.sim.prediction.topology import Topology
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import project_json
from mindie_agent.sim.schema.workload import RequestView

_CROSS_REPLICA_AXES = frozenset({"ep", "dp", "cp", "dcp", "dcp_dp", "dcp_a2a", "local_tp"})
_ALLTOALL_KINDS = frozenset({"alltoall", "alltoallv", "all_to_all", "all_to_allv"})
_ALLTOALLV_KINDS = frozenset({"alltoallv", "all_to_allv"})


def _rank_wire_bytes(node: LogicalOpNode, index: int, size: int) -> float:
    if node.sharding.wire_bytes.present:
        return float(node.sharding.wire_bytes.value)
    work = node.execution.lowering.resource_work
    if work.present and work.value.hccl_bytes > 0.0:
        return float(work.value.hccl_bytes)
    if node.sharding.peer_traffic.present:
        return bind_peer_traffic(node.sharding.peer_traffic.value, size).row_total(index)
    return derive_node_link_bytes(node)


def _node_wire_bytes(node: LogicalOpNode) -> float:
    if node.sharding.wire_bytes.present:
        return float(node.sharding.wire_bytes.value)
    work = node.execution.lowering.resource_work
    if work.present and work.value.hccl_bytes > 0.0:
        return float(work.value.hccl_bytes)
    return derive_node_link_bytes(node)


def collective_participant_replicas_logical(
    topology: Topology, node: LogicalOpNode, replica: int, *,
    cache: dict[tuple[int, int, OpShardingContract], tuple[int, ...]] | None = None,
) -> tuple[int, ...]:
    """Resolve DP owners of an actual SSA communication occurrence's ordered ranks."""
    from ..frontend.ports import resolve_transport_rank_groups_logical

    sharding, transport = node.sharding, node.execution.transport
    axis = collective_group_axis(sharding, "")
    has_payload = (_node_wire_bytes(node) or sharding.peer_traffic.present
                   or node.execution.moe.megamoe_geometry.present
                   or (transport.present and transport.value.mc2_phase.present))
    if node.semantic_kind == "barrier" or not has_payload or (axis not in _CROSS_REPLICA_AXES and not sharding.group_ranks):
        return (replica,)
    stage = sharding.source_stage.value_or(node.stage)
    key = replica, stage, sharding
    if cache is not None and key in cache:
        return cache[key]
    groups = resolve_transport_rank_groups_logical(topology, node, replica)
    first = (replica // topology.parallel.dp) * topology.parallel.dp
    owners = {rank: rep for rep in range(first, first + topology.parallel.dp) for rank in topology.ranks(rep, stage)}
    ranks = {rank for group in groups for rank in group}
    if not ranks <= owners.keys():
        raise ModelingError(f"collective_rank_owner_missing:{node.op_id}:{sorted(ranks - owners.keys())}")
    participants = tuple(sorted({owners[rank] for rank in ranks}))
    if cache is not None:
        cache[key] = participants
    return participants


collective_participant_replicas = collective_participant_replicas_logical


def has_reverse_collective_logical(node: LogicalOpNode) -> bool:
    """True when ``node`` declares a reverse collective paired to a forward dispatch."""
    return node.sharding.reverse_of_collective.present


has_reverse_collective = has_reverse_collective_logical


def _resolve_forward_group_logical(
    part_id: str, group: tuple[int, ...], stage: int, axis: str, owner: Mapping[int, int],
    declarations: Mapping[tuple[int, int, str], LogicalOpNode], replacements: dict[tuple[int, str], LogicalOpNode],
) -> PeerTraffic:
    """Validate and bind one forward SSA collective part over a physical group."""
    source_nodes: list[LogicalOpNode] = []
    for rank in group:
        if rank not in owner or (owner[rank], stage, part_id) not in declarations:
            raise ModelingError("inverse_traffic_requires_complete_dispatch_cohort")
        node = declarations[owner[rank], stage, part_id]
        if collective_group_axis(node.sharding, "ep") != axis or node.semantic_kind not in _ALLTOALL_KINDS:
            raise ModelingError("inverse_traffic_requires_matching_dispatch_group")
        source_nodes.append(node)
    traffic, size = [node.sharding.peer_traffic for node in source_nodes], len(group)
    if not any(item.present for item in traffic):
        if any(node.semantic_kind in _ALLTOALLV_KINDS for node in source_nodes):
            raise ModelingError("alltoallv_requires_explicit_peer_matrix")
        forward = PeerTraffic(model=Slot.of("uniform_peers"),
                              source_bytes=tuple(_node_wire_bytes(node) for node in source_nodes))
    elif not all(item.present for item in traffic):
        raise ModelingError("dispatch_peer_traffic_declarations_differ")
    elif all(item == traffic[0] for item in traffic):
        forward = traffic[0].value
    elif all(
        node.sharding.ep_transport_mode.value_or(False)
        and node.execution.moe.routing_basis.text_or("") == "probability_moments"
        and item.value.model.value_or("matrix") == "matrix"
        for node, item in zip(source_nodes, traffic, strict=True)
    ):
        plans = tuple(bind_peer_traffic(item.value, size) for item in traffic)
        forward = PeerTraffic(
            rows=tuple(PeerTrafficRow(i, tuple(plan.payload(i, d) for d in range(size))) for i, plan in enumerate(plans)),
            model=Slot.of("matrix"))
    else:
        raise ModelingError("dispatch_peer_traffic_declarations_differ")
    row_total: Callable[[int], float] = bind_peer_traffic(forward, size).row_total
    for index, node in enumerate(source_nodes):
        expected_wire = row_total(index)
        if not math.isclose(expected_wire, _rank_wire_bytes(node, index, size), rel_tol=1e-12, abs_tol=1e-9):
            raise ModelingError("dispatch_peer_traffic_row_total_mismatch")
        key = owner[group[index]], node.op_id
        if key in replacements and replacements[key].sharding.peer_traffic != Slot.of(forward):
            raise ModelingError("representative_dispatch_groups_require_equal_traffic")
        wire_slot = node.sharding.wire_bytes if node.sharding.wire_bytes.present else Slot.of(expected_wire)
        replacements[key] = replace(node, sharding=replace(node.sharding, peer_traffic=Slot.of(forward), wire_bytes=wire_slot))
    return forward


def _reverse_traffic(parts: Sequence[PeerTraffic], size: int) -> PeerTraffic:
    if len(parts) == 1:
        t = parts[0]
        return replace(t, direction="transpose" if t.direction == "forward" else "forward")
    plans = tuple(bind_peer_traffic(part, size) for part in parts)
    return PeerTraffic(
        rows=tuple(PeerTrafficRow(s, tuple(math.fsum(p.payload(d, s) for p in plans) for d in range(size)))
                   for s in range(size)),
        model=Slot.of("matrix"))


def bind_cohort_traffic_logical(
    case: Case, graphs: Mapping[int, Sequence[LogicalOpNode]],
) -> dict[int, tuple[LogicalOpNode, ...]]:
    """Bind forward/reverse peer traffic directly on SSA ``LogicalOpNode`` graphs."""
    cohort = {replica: tuple(nodes) for replica, nodes in graphs.items()}
    inverse = [(r, node) for r, nodes in cohort.items() for node in nodes if has_reverse_collective_logical(node)]
    if not inverse:
        return cohort
    topology = Topology(case.machine, case.runtime.parallel,
                        collective_startup_mode=case.runtime.collective_startup_mode)
    declarations: dict[tuple[int, int, str], LogicalOpNode] = {}
    for replica, nodes in cohort.items():
        for node in nodes:
            if node.sharding.collective_id.present:
                key = replica, node.sharding.source_stage.value_or(node.stage), node.sharding.collective_id.value.value
                if key in declarations:
                    raise ModelingError(f"cohort_traffic_duplicate_collective_identity:{key}")
                declarations[key] = node
    replacements: dict[tuple[int, str], LogicalOpNode] = {}
    groups_cache: dict[tuple[int, str, tuple[str, ...], tuple[int, ...]], PeerTraffic] = {}
    for replica, reverse in inverse:
        sharding = reverse.sharding
        stage, axis = sharding.source_stage.value_or(reverse.stage), collective_group_axis(sharding, "ep")
        part_ids = tuple(p.value for p in sharding.reverse_of_collective_parts) or (sharding.reverse_of_collective.value.value,)
        owner = {rank: member for member in cohort for rank in topology.ranks(member, stage)}
        descriptors: list[PeerTraffic] = []
        totals: list[float] = []
        for group in topology.groups(axis, replica, stage, sharding=sharding):
            cache_key = stage, axis, part_ids, group
            backward = groups_cache.get(cache_key)
            if backward is None:
                parts = tuple(_resolve_forward_group_logical(
                    pid, group, stage, axis, owner, declarations, replacements) for pid in part_ids)
                backward = groups_cache[cache_key] = _reverse_traffic(parts, len(group))
            descriptors.append(backward)
            row_total: Callable[[int], float] = bind_peer_traffic(backward, len(group)).row_total
            totals.extend(row_total(i) for i, rank in enumerate(group) if owner.get(rank) == replica)
        if not totals:
            raise ModelingError("cohort_reverse_collective_group_missing")
        if any(item != descriptors[0] for item in descriptors):
            raise ModelingError("representative_combine_groups_require_equal_traffic")
        if any(not math.isclose(value, totals[0], rel_tol=1e-12, abs_tol=1e-9) for value in totals):
            raise ModelingError("representative_tp_sources_require_equal_return_rows")
        peer = Slot.of(descriptors[0])
        if sharding.peer_traffic.present and (
            sharding.peer_traffic != peer or not math.isclose(_node_wire_bytes(reverse), totals[0], rel_tol=1e-12, abs_tol=1e-9)
        ):
            raise ModelingError("bound_combine_traffic_disagrees_with_dispatch")
        replacements[replica, reverse.op_id] = replace(
            reverse, sharding=replace(sharding, peer_traffic=peer, wire_bytes=Slot.of(totals[0])))

    def _pick(rep: int, node: LogicalOpNode) -> LogicalOpNode:
        if (rep, node.op_id) in replacements:
            return replacements[rep, node.op_id]
        return node

    return {r: tuple(_pick(r, n) for n in nodes) for r, nodes in cohort.items()}


bind_cohort_traffic = bind_cohort_traffic_logical


def synchronize_moe_allgather_cohort(
    case: Case, phase: str, logical_views: Mapping[int, tuple[RequestView, ...]], *, pad_idle: bool,
    default_context: int = 0, prefix: str = "analysis",
) -> tuple[dict[int, tuple[RequestView, ...]], int | None]:
    """Synchronize DP replica extents for captured idle lanes and MoE collectives."""
    from ..graph import GraphPolicy

    gp, participants = GraphPolicy(), tuple(logical_views.keys())
    active_rows = {r: sum(v.q_len + v.draft_proposal_tokens for v in logical_views[r]) for r in participants}
    cohort_bucket = 0
    if pad_idle:
        for r in participants:
            if logical_views[r]:
                b_sel, _ = gp.select(logical_views[r], case.runtime)
                cohort_bucket = max(cohort_bucket, int(b_sel or active_rows[r]))
    non_sp_allgather = requires_nonzero_local = False
    if len(participants) > 1 and case.model.num_experts > 0 and case.runtime.parallel.ep > 1 and any(active_rows.values()):
        from mindie_agent.sim.prediction.feedforward import select_moe_comm
        from mindie_agent.sim.prediction.frontend.moe_communication import MoeSelectionFeatures
        mf = FeatureConfig.from_runtime(case.runtime, case.model, machine=case.machine)
        sel_feat = MoeSelectionFeatures(
            tuple(JsonField.snapshot(n, project_json(v)) for n, v in mf.declarations),
            mf.graph_buckets, mf.tp, case.runtime.resolved_moe_comm)
        sel = select_moe_comm(
            case.runtime, sel_feat, tokens=max(active_rows.values(), default=0),
            top_k=case.model.top_k, experts=case.model.num_experts, ep=case.runtime.parallel.ep)
        sel_kind = sel["kind"] if sel is not None else ""
        if "sequence_parallel" not in case.runtime.kernels:
            non_sp_allgather = case.runtime.sharding_overrides.moe_comm_mode.strip().lower() == "allgather"
        requires_nonzero_local = bool(
            (sel is not None and sel_kind == "arch22_v2_caller" and not sel.get("global_bs"))
            or (isinstance(sel, Mapping) and sel.get("requires_nonzero_local_tokens")))
    max_dp_rows = max(cohort_bucket, max(active_rows.values(), default=0)) if pad_idle else max(active_rows.values(), default=0)
    eager_dp_dummy = (not pad_idle and not non_sp_allgather and phase == "decode"
                      and any(active_rows.values()) and bool(case.runtime.parallel.ep_spans_dp) and requires_nonzero_local)

    def _pad(rep: int, tag: str, q_len: int) -> RequestView:
        return RequestView.create(f"{prefix}{rep}:{tag}", q_len, default_context, False, phase,
                                  padding=True, draft_verify=False, draft_prepare=False)

    views: dict[int, tuple[RequestView, ...]] = {}
    for r in participants:
        cur, cur_rows = logical_views[r], active_rows[r]
        if not cur and pad_idle:
            phys = int(cohort_bucket or gp.select((_pad(r, "bucket_probe", 0),), case.runtime)[0] or 0)
            views[r] = (_pad(r, "padding", phys),) if phys else ()
        elif non_sp_allgather and cur_rows < max_dp_rows:
            views[r] = (*cur, _pad(r, "dp_allgather_pad", max_dp_rows - cur_rows))
        else:
            views[r] = (_pad(r, "dummy_run", 1),) if (not cur and eager_dp_dummy) else cur
    return views, (len(participants) * max_dp_rows if (non_sp_allgather and max_dp_rows > 0) else None)
