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
from dataclasses import dataclass, replace

from mindie_agent.sim.ir.op_contracts import OpShardingContract, PeerTraffic, PeerTrafficRow
from mindie_agent.sim.ir.total_values import JsonValue, Slot
from mindie_agent.sim.prediction.collectives.plans import bind_peer_traffic, collective_group_axis
from mindie_agent.sim.prediction.frontend.features import FeatureConfig
from mindie_agent.sim.prediction.runtime.contracts import JsonField
from mindie_agent.sim.prediction.topology import Topology
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.json_wire import project_json
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.workload import RequestView

_CROSS_REPLICA_AXES = frozenset({"ep", "dp", "cp", "dcp", "dcp_dp", "dcp_a2a", "local_tp"})


def collective_participant_replicas(
    topology: Topology,
    op: OpSpec,
    replica: int,
    *,
    cache: dict[tuple[int, int, OpShardingContract], tuple[int, ...]] | None = None,
) -> tuple[int, ...]:
    """Resolve DP owners of an actual communication occurrence's ordered ranks."""
    from ..frontend.ports import resolve_transport_rank_groups

    sharding = op.sharding
    axis = collective_group_axis(sharding, "")
    transport = op.execution.transport
    has_payload = (op.link_bytes or sharding.peer_traffic.present
                   or op.execution.moe.megamoe_geometry.present
                   or (transport.present and transport.value.mc2_phase.present))
    if (op.family == "barrier" or not has_payload
            or (axis not in _CROSS_REPLICA_AXES and not sharding.group_ranks)):
        return (replica,)
    stage = sharding.source_stage.value_or(op.stage)
    key = replica, stage, sharding
    if cache is not None and key in cache:
        return cache[key]
    groups = resolve_transport_rank_groups(topology, op, replica)
    parallel = topology.parallel
    first = (replica // parallel.dp) * parallel.dp
    owners = {rank: rep for rep in range(first, first + parallel.dp)
              for rank in topology.ranks(rep, stage)}
    ranks = {rank for group in groups for rank in group}
    if not ranks <= owners.keys():
        raise ModelingError(f"collective_rank_owner_missing:{op.op_id}:{sorted(ranks - owners.keys())}")
    participants = tuple(sorted({owners[rank] for rank in ranks}))
    if cache is not None:
        cache[key] = participants
    return participants


def has_reverse_collective(op: OpSpec) -> bool:
    return op.sharding.reverse_of_collective.present


def _resolve_forward_group(
    part_id: str,
    group: tuple[int, ...],
    stage: int,
    axis: str,
    owner: Mapping[int, int],
    declarations: Mapping[tuple[int, int, str], OpSpec],
    replacements: dict[tuple[int, str], OpSpec],
) -> PeerTraffic:
    """Validate and bind one forward collective part over a physical group."""
    source_ops = []
    for rank in group:
        if rank not in owner or (owner[rank], stage, part_id) not in declarations:
            raise ModelingError("inverse_traffic_requires_complete_dispatch_cohort")
        op = declarations[owner[rank], stage, part_id]
        if (collective_group_axis(op.sharding, "ep") != axis
                or op.family not in {"alltoall", "alltoallv", "all_to_all", "all_to_allv"}):
            raise ModelingError("inverse_traffic_requires_matching_dispatch_group")
        source_ops.append(op)
    traffic = [op.sharding.peer_traffic for op in source_ops]
    size = len(group)
    if not any(item.present for item in traffic):
        if any(op.family in {"alltoallv", "all_to_allv"} for op in source_ops):
            raise ModelingError("alltoallv_requires_explicit_peer_matrix")
        forward = PeerTraffic(model=Slot.of("uniform_peers"),
                              source_bytes=tuple(op.link_bytes for op in source_ops))
    elif not all(item.present for item in traffic):
        raise ModelingError("dispatch_peer_traffic_declarations_differ")
    elif all(item == traffic[0] for item in traffic):
        forward = traffic[0].value
    elif all(
        op.sharding.ep_transport_mode.value_or(False)
        and op.execution.moe.routing_basis.text_or("") == "probability_moments"
        and item.value.model.value_or("matrix") == "matrix"
        for op, item in zip(source_ops, traffic, strict=True)
    ):
        plans = tuple(bind_peer_traffic(item.value, size) for item in traffic)
        forward = PeerTraffic(
            rows=tuple(PeerTrafficRow(index, tuple(plan.payload(index, dest) for dest in range(size)))
                       for index, plan in enumerate(plans)),
            model=Slot.of("matrix"),
        )
    else:
        raise ModelingError("dispatch_peer_traffic_declarations_differ")
    plan = bind_peer_traffic(forward, size)
    row_total: Callable[[int], float] = plan.row_total
    for index, op in enumerate(source_ops):
        if not math.isclose(row_total(index), op.link_bytes, rel_tol=1e-12, abs_tol=1e-9):
            raise ModelingError("dispatch_peer_traffic_row_total_mismatch")
        key = owner[group[index]], op.op_id
        if key in replacements and replacements[key].sharding.peer_traffic != Slot.of(forward):
            raise ModelingError("representative_dispatch_groups_require_equal_traffic")
        replacements[key] = op.with_sharding(replace(op.sharding, peer_traffic=Slot.of(forward)))
    return forward


def _reverse_traffic(parts: Sequence[PeerTraffic], size: int) -> PeerTraffic:
    if len(parts) == 1:
        traffic = parts[0]
        return replace(traffic, direction="transpose" if traffic.direction == "forward" else "forward")
    plans = tuple(bind_peer_traffic(part, size) for part in parts)
    return PeerTraffic(
        rows=tuple(PeerTrafficRow(source, tuple(
            math.fsum(plan.payload(destination, source) for plan in plans)
            for destination in range(size)
        )) for source in range(size)),
        model=Slot.of("matrix"),
    )


def bind_cohort_traffic(
    case: Case, graphs: Mapping[int, Sequence[OpSpec]]
) -> dict[int, tuple[OpSpec, ...]]:
    cohort = {replica: tuple(ops) for replica, ops in graphs.items()}
    inverse = [(r, op) for r, ops in cohort.items() for op in ops if has_reverse_collective(op)]
    if not inverse:
        return cohort
    topology = Topology(
        case.machine, case.runtime.parallel,
        collective_startup_mode=case.runtime.collective_startup_mode)
    declarations: dict[tuple[int, int, str], OpSpec] = {}
    for replica, ops in cohort.items():
        for op in ops:
            identity = op.sharding.collective_id
            if identity.present:
                key = replica, op.sharding.source_stage.value_or(op.stage), identity.value.value
                if key in declarations:
                    raise ModelingError(f"cohort_traffic_duplicate_collective_identity:{key}")
                declarations[key] = op
    replacements: dict[tuple[int, str], OpSpec] = {}
    groups_cache: dict[tuple[int, str, tuple[str, ...], tuple[int, ...]], PeerTraffic] = {}
    for replica, reverse in inverse:
        sharding = reverse.sharding
        stage = sharding.source_stage.value_or(reverse.stage)
        axis = collective_group_axis(sharding, "ep")
        source_id = sharding.reverse_of_collective.value.value
        part_ids = tuple(part.value for part in sharding.reverse_of_collective_parts) or (source_id,)
        owner = {rank: member for member in cohort for rank in topology.ranks(member, stage)}
        descriptors: list[PeerTraffic] = []
        totals: list[float] = []
        for group in topology.groups(axis, replica, stage, sharding=sharding):
            cache_key = stage, axis, part_ids, group
            backward = groups_cache.get(cache_key)
            if backward is None:
                parts = tuple(_resolve_forward_group(
                    part_id, group, stage, axis, owner, declarations, replacements,
                ) for part_id in part_ids)
                backward = _reverse_traffic(parts, len(group))
                groups_cache[cache_key] = backward
            descriptors.append(backward)
            plan = bind_peer_traffic(backward, len(group))
            row_total: Callable[[int], float] = plan.row_total
            totals.extend(row_total(index) for index, rank in enumerate(group) if owner.get(rank) == replica)
        if not totals:
            raise ModelingError("cohort_reverse_collective_group_missing")
        if any(item != descriptors[0] for item in descriptors):
            raise ModelingError("representative_combine_groups_require_equal_traffic")
        if any(not math.isclose(value, totals[0], rel_tol=1e-12, abs_tol=1e-9) for value in totals):
            raise ModelingError("representative_tp_sources_require_equal_return_rows")
        peer = Slot.of(descriptors[0])
        if sharding.peer_traffic.present and (
                sharding.peer_traffic != peer
                or not math.isclose(reverse.link_bytes, totals[0], rel_tol=1e-12, abs_tol=1e-9)):
            raise ModelingError("bound_combine_traffic_disagrees_with_dispatch")
        replacements[replica, reverse.op_id] = replace(
            reverse, link_bytes=totals[0], sharding=replace(sharding, peer_traffic=peer))
    return {r: tuple(replacements.get((r, op.op_id), op) for op in ops)
            for r, ops in cohort.items()}


@dataclass(frozen=True, slots=True)
class _MoeSelectionFeatures:
    # The existing frontend selector takes Software's configuration wire format.
    declarations: tuple[JsonField, ...]
    graph_buckets: tuple[int, ...]
    tp: int

    @property
    def metadata(self) -> tuple[tuple[str, JsonValue], ...]:
        return tuple((field.name, field.to_wire()) for field in self.declarations)


def synchronize_moe_allgather_cohort(
    case: Case, phase: str, logical_views: Mapping[int, tuple[RequestView, ...]], *, pad_idle: bool,
    default_context: int = 0, prefix: str = "analysis",
) -> tuple[dict[int, tuple[RequestView, ...]], int | None]:
    """Synchronize DP replica extents for captured idle lanes and MoE collectives."""

    from ..graph import GraphPolicy

    gp = GraphPolicy()
    participants = tuple(logical_views.keys())
    active_rows = {
        r: sum(v.q_len + v.draft_proposal_tokens for v in logical_views[r])
        for r in participants
    }
    cohort_bucket = 0
    if pad_idle:
        for r in participants:
            if logical_views[r]:
                b_sel, _ = gp.select(logical_views[r], case.runtime)
                cohort_bucket = max(cohort_bucket, int(b_sel or active_rows[r]))
    non_sp_allgather = False
    requires_nonzero_local = False
    if (len(participants) > 1
            and case.model.num_experts > 0
            and case.runtime.parallel.ep > 1
            and any(active_rows.values())):
        from mindie_agent.sim.prediction.feedforward import select_moe_comm
        moe_features = FeatureConfig.from_runtime(
            case.runtime, case.model, machine=case.machine)
        selection_features = _MoeSelectionFeatures(
            tuple(JsonField.snapshot(name, project_json(value)) for name, value in moe_features.declarations),
            moe_features.graph_buckets, moe_features.tp,
        )
        sel = select_moe_comm(
            case.runtime, selection_features,
            tokens=max(active_rows.values(), default=0),
            top_k=case.model.top_k, experts=case.model.num_experts,
            ep=case.runtime.parallel.ep,
        )
        sel_kind = sel["kind"] if sel is not None else ""
        entries = case.runtime.metadata
        if "sequence_parallel" not in case.runtime.kernels:
            mode = declared_field(entries, "moe_comm_mode").value_or("")
            non_sp_allgather = str(mode or "").strip().lower() == "allgather"
        requires_nonzero_local = bool(
            (sel is not None and sel_kind == "arch22_v2_caller" and not sel.get("global_bs"))
            or (isinstance(sel, Mapping) and sel.get("requires_nonzero_local_tokens"))
            or bool(declared_field(entries, "eager_dp_dummy_run").value_or(False))
        )
    max_dp_rows = (
        max(cohort_bucket, max(active_rows.values(), default=0))
        if pad_idle else max(active_rows.values(), default=0)
    )
    eager_dp_dummy = (
        not pad_idle and not non_sp_allgather
        and phase == "decode"
        and any(active_rows.values())
        and bool(case.runtime.parallel.ep_spans_dp)
        and requires_nonzero_local
    )
    views: dict[int, tuple[RequestView, ...]] = {}
    for r in participants:
        cur = logical_views[r]
        cur_rows = active_rows[r]
        if not cur and pad_idle:
            probe = RequestView.create(
                f"{prefix}{r}:bucket_probe", 0, default_context, False, phase,
                padding=True, draft_verify=False, draft_prepare=False)
            b0, _ = gp.select((probe,), case.runtime)
            phys = int(cohort_bucket or b0 or 0)
            views[r] = ((RequestView.create(
                f"{prefix}{r}:padding", phys, default_context, False, phase,
                padding=True, draft_verify=False, draft_prepare=False),)
                if phys else ())
        elif non_sp_allgather and cur_rows < max_dp_rows:
            pad_q = max_dp_rows - cur_rows
            views[r] = (*cur, RequestView.create(
                f"{prefix}{r}:dp_allgather_pad", pad_q, default_context, False,
                phase, padding=True, draft_verify=False, draft_prepare=False))
        elif not cur and eager_dp_dummy:
            views[r] = (RequestView.create(
                f"{prefix}{r}:dummy_run", 1, default_context, False, phase,
                padding=True, draft_verify=False, draft_prepare=False),)
        else:
            views[r] = cur
    padded_total = (
        len(participants) * max_dp_rows
        if (non_sp_allgather and max_dp_rows > 0) else None
    )
    return views, padded_total
