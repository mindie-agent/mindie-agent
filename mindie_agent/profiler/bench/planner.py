# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compile a timed cut and its collective scopes before entering the runtime."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ...contracts.codec import CODEC, seal_case
from ...contracts.digest import canonical_digest
from ...contracts.ir import (
    BenchPlanSpec,
    ExecutionPlan,
    Group,
    NodeGroupBinding,
    RankPlacement,
    SealedBenchCase,
    TimedLeaf,
    TimingProtocolSpec,
)
from ..sources.events import ProfilerUsageError
from .profiles import profile_section


@dataclass(frozen=True, slots=True)
class BackendCapabilities:
    backend: str = "hccl"
    preserves_group_order: bool = False


@dataclass(frozen=True, slots=True)
class GangPlan:
    world_ranks: tuple[int, ...]
    create_order: tuple[Group, ...]
    case_plans: tuple[ExecutionPlan, ...]
    sha256: str


def _group(ranks: tuple[int, ...], world: tuple[int, ...], caps: BackendCapabilities) -> Group:
    members = tuple(sorted(set(ranks)))
    if len(members) != len(ranks) or not set(ranks) <= set(world) or not members:
        raise ProfilerUsageError(f"bench_collective_invalid_membership: {ranks}")
    if ranks != members and not caps.preserves_group_order:
        raise ProfilerUsageError(f"bench_collective_backend_rank_order_unsupported: {ranks}")
    signature = ','.join(map(str, ranks))
    return Group(id=f"{caps.backend}@{signature}", members=members, ordered_ranks=ranks,
                 backend=caps.backend)


def _ordered_groups(groups: Sequence[Group]) -> tuple[Group, ...]:
    return tuple(sorted(set(groups), key=lambda group: (group.backend, group.members, group.id)))


def _build_plan(
    case_sha: str, world: tuple[int, ...], explicit: tuple[int, ...],
    scopes: dict[str, tuple[Group, ...]], timed: tuple[str, ...],
    edges: Sequence[tuple[str, str]], protocol: TimingProtocolSpec,
) -> ExecutionPlan:
    groups = _ordered_groups([group for per_node in scopes.values() for group in per_node])
    ranks = tuple(sorted({rank for group in groups for rank in group.members})) or explicit or world
    timed_scopes = [scopes[node] for node in timed if node in scopes]
    if any(scope != timed_scopes[0] for scope in timed_scopes[1:]):
        raise ProfilerUsageError("unsupported_mixed_timed_cut: bench_mixed_collective_rank_groups")
    for producer, consumer in edges:
        if producer in scopes and consumer in scopes and not _covers(scopes[producer], scopes[consumer]):
            raise ProfilerUsageError("bench_collective_cross_rank_dependency")
    if timed_scopes:
        leaves = tuple(TimedLeaf(id=group.id, member_ranks=group.members, group_id=group.id,
                                 timed_op_ids=timed, rendezvous="same_stream_all_reduce")
                       for group in timed_scopes[0])
    else:
        compute_scopes = (ranks,) if groups or explicit else tuple((rank,) for rank in ranks)
        leaves = tuple(TimedLeaf(id=f"compute@{','.join(map(str, members))}", member_ranks=members,
                                 group_id=None, timed_op_ids=timed,
                                 rendezvous="local" if len(members) == 1 else "control")
                       for members in compute_scopes)
    return ExecutionPlan(case_sha256=case_sha, world_ranks=world, create_order=groups, case_ranks=ranks,
                         node_groups=tuple(NodeGroupBinding(op_id=node, group_id=group.id,
                                                           semantic_rank_order=group.ordered_ranks)
                                           for node, per_node in scopes.items() for group in per_node),
                         timed_leaves=leaves, timing=protocol)


def _covers(producers: tuple[Group, ...], consumers: tuple[Group, ...]) -> bool:
    return {rank for group in consumers for rank in group.members} <= {
        rank for group in producers for rank in group.members
    }


def _axis_scopes(placement: RankPlacement, axis: str) -> tuple[tuple[int, ...], ...]:
    axes = ("pp", "pcp", "dp", "tp")
    index = axes.index(axis)
    cosets: dict[tuple[int, ...], list[int]] = {}
    for rank in placement.ranks:
        coord = (rank.pp, rank.pcp, rank.dp, rank.tp)
        fixed = coord[:index] + coord[index + 1:]
        cosets.setdefault(fixed, []).append(rank.rank)
    return tuple(tuple(ranks) for ranks in cosets.values())


def compile_execution_plan(
    case: SealedBenchCase, protocol: TimingProtocolSpec, placement: RankPlacement,
    caps: BackendCapabilities,
) -> ExecutionPlan:
    """Resolve typed group intents and preserve the sealed DAG and timing policy."""
    if seal_case(case.body).sha256 != case.sha256 or placement != case.body.placement:
        raise ProfilerUsageError("bench_case_seal_or_placement_mismatch")
    world = tuple(rank.rank for rank in placement.ranks)
    graph = case.body.subgraph
    scopes: dict[str, tuple[Group, ...]] = {}
    for node in graph.nodes:
        if node.comm is None:
            continue
        intent = node.comm.group_intent
        if intent.selection == "explicit" and intent.ordered_ranks:
            members = (intent.ordered_ranks,)
        elif intent.template_axis in {"pp", "pcp", "dp", "tp"}:
            members = _axis_scopes(placement, intent.template_axis)
        elif intent.name == "world":
            members = (world,)
        else:
            raise ProfilerUsageError(f"bench_collective_axis_unresolved: {node.op_id}")
        if set(node.comm.send_splits) != set(node.comm.recv_splits):
            raise ProfilerUsageError(f"bench_collective_split_mismatch: {node.op_id}")
        scopes[node.op_id] = _ordered_groups([_group(ranks, world, caps) for ranks in members])
    edges = [(edge.producer, edge.consumer) for edge in graph.edges if edge.kind == "data"]
    return _build_plan(case.sha256, world, (), scopes, graph.timed_op_ids, edges, protocol)


def compile_gang(cases: tuple[ExecutionPlan, ...], caps: BackendCapabilities) -> GangPlan:
    if not cases:
        raise ProfilerUsageError("bench_plan_cases_missing")
    world = cases[0].world_ranks
    groups = _ordered_groups([group for case in cases for group in case.create_order])
    if any(case.world_ranks != world for case in cases) or any(g.backend != caps.backend for g in groups):
        raise ProfilerUsageError("bench_gang_inconsistent_placement_or_backend")
    hashes = tuple(CODEC.digest("profiler-execution-plan", case) for case in cases)
    digest = canonical_digest("profiler-gang-plan", list(hashes))
    return GangPlan(world, groups, cases, digest)


def compile_bench_plan(plan: BenchPlanSpec, caps: BackendCapabilities) -> GangPlan:
    return compile_gang(tuple(compile_execution_plan(case, plan.timing, case.body.placement, caps)
                              for case in plan.cases), caps)


def timed_leaf_for_rank(plan: ExecutionPlan, rank: int) -> TimedLeaf | None:
    return next((leaf for leaf in plan.timed_leaves if rank in leaf.member_ranks), None)


def node_group_for_rank(plan: ExecutionPlan, op_id: str, rank: int) -> str | None:
    return next((binding.group_id for binding in plan.node_groups
                 if binding.op_id == op_id and rank in binding.semantic_rank_order), None)


def _wire_rank_tuple(value: object) -> tuple[int, ...]:
    return tuple(value) if isinstance(value, (list, tuple)) else ()


def _wire_members(
    node: Mapping[str, Any], explicit: tuple[int, ...], parallel: Mapping[str, int],
    world: tuple[int, ...],
) -> tuple[tuple[int, ...], ...]:
    ranks = _wire_rank_tuple(node.get("group_ranks") or node.get("participants"))
    axis = str(node.get("group") or node.get("route") or "").lower()
    shape = node.get("shape") or {}
    size = int(node.get("group_size") or shape.get("group_size") or parallel.get(axis, 0) or 0)
    if axis == "world" and not ranks:
        return (world,)
    if ranks:
        size = len(ranks)
        if explicit or axis not in {"tp", "ep", "sp", "mc2"} or ranks[0] != 0 or size < 2:
            return (ranks,)
        stride = ranks[1] - ranks[0]
        if stride > 0 and ranks == tuple(range(0, size * stride, stride)) and len(world) % (size * stride) == 0:
            return tuple(tuple(base + lane + offset for offset in ranks)
                         for base in range(0, len(world), size * stride) for lane in range(stride))
        return (ranks,)
    if explicit:
        return (explicit,)
    if size in (0, len(world)):
        return (world,)
    candidates = [name for name, count in parallel.items() if count == size]
    if (not axis and len(candidates) != 1) or size < 1 or len(world) % size:
        raise ProfilerUsageError(f"bench_collective_axis_unresolved: {axis or size}")
    return tuple(world[i:i + size] for i in range(0, len(world), size))


_REDUCE_SCATTER = frozenset({"reduce_scatter", "reduce_scatter_tensor", "reducescatter"})


def _canonical_collective_shape(node: Mapping[str, Any], world_size: int) -> Mapping[str, Any]:
    shape = node["shape"]
    if node.get("builder") not in _REDUCE_SCATTER or "output_bytes" not in shape:
        return shape
    members = node.get("group_ranks") or node.get("participants")
    size = len(members) if members else int(shape.get("group_size") or world_size)
    input_bytes = int(shape["output_bytes"]) * size
    if "input_bytes" in shape and shape["input_bytes"] != input_bytes:
        raise ProfilerUsageError("bench_reduce_scatter_input_size_mismatch")
    return {**shape, "input_bytes": input_bytes}


def _effective_wire_case(case: Mapping[str, Any], world_size: int) -> Mapping[str, Any]:
    effective = {name: value for name, value in case.items()
                 if name not in {"case_id", "legacy_case_id", "acquisition_uid", "canonical_key_digest"}}
    nodes = case.get("nodes") or ()
    if len(nodes) == 1 and nodes[0].get("builder") in _REDUCE_SCATTER:
        node = {**nodes[0], "shape": _canonical_collective_shape(nodes[0], world_size)}
        effective["nodes"] = [node]
        effective["canonical_key"] = {**case["canonical_key"], "canonical_shapes": node["shape"]}
    return effective


def compile_wire_case(
    case: Mapping[str, Any], world_size: int, *, stage: str, caps: BackendCapabilities,
    declaration: Mapping[str, Any] | None = None,
    parallel_defaults: Mapping[str, int] | None = None,
) -> ExecutionPlan:
    # Legacy ingress has no ordered physical-coordinate or tensor-slot manifest.
    from .campaign_store import sha256_canonical
    from .subgraph_runtime import _joint_split, is_collective, plan_timed_cut, topological_order

    if parallel_defaults:
        case = {**case, "parallel": {**parallel_defaults, **(case.get("parallel") or {})}}
    world = tuple(range(world_size))
    key = case.get("canonical_key") or {}
    explicit = _wire_rank_tuple(case.get("group_ranks") or case.get("participants")
                                or key.get("ordered_rank_placement"))
    if len(set(explicit)) != len(explicit) or not set(explicit) <= set(world):
        raise ProfilerUsageError(f"bench_case_invalid_placement: {explicit}")
    ordered = topological_order(case)
    collective = [node for node in ordered if is_collective(node)]
    if stage == "s1_joint" or collective:
        _, timed, _ = _joint_split(case, ordered)
    else:
        timed = plan_timed_cut(case, ordered)["timed"]
    scopes = {str(node["node_id"]): _ordered_groups([
        _group(members, world, caps)
        for members in _wire_members(node, explicit, case.get("parallel") or {}, world)
    ]) for node in collective}
    edges = [(edge["from"], edge["to"]) for edge in case.get("edges", ()) if edge.get("kind") == "data"]
    digest = sha256_canonical(_effective_wire_case(case, world_size))
    return _build_plan(digest, world, explicit, scopes, tuple(str(node["node_id"]) for node in timed),
                       edges, _wire_protocol(case, declaration or {}))


def _wire_protocol(case: Mapping[str, Any], declaration: Mapping[str, Any]) -> TimingProtocolSpec:
    defaults = profile_section("timing")
    iterations = case.get("iterations")
    mode = case.get("timing_mode")
    return TimingProtocolSpec(
        protocol_version=str(declaration.get("protocol_version", "profiler-collective-plan/1")),
        timing_modes=(str(mode),) if mode else tuple(declaration.get("timing_modes", ())),
        warmups=int(case.get("warmup", declaration.get("warmups", defaults["warmups"]))),
        trials=1 if iterations is not None else int(declaration.get("trials", defaults["trials"])),
        repeats_per_trial=int(iterations if iterations is not None else declaration.get("repeats_per_trial", defaults["repeats"])),
        burst_repeats_per_arm=int(declaration.get("burst_repeats_per_arm", defaults["blocker_max_burst_repeats"])),
        require_single_repeat_mode=declaration.get("require_single_repeat_mode", False),
        l2_ring_multiple=int(declaration.get("l2_ring_multiple", defaults["l2_ring_multiple"])),
        l2_evict_multiple=int(declaration.get("l2_evict_multiple", defaults["l2_evict_multiple"])),
        blocker_target_ns=int(declaration.get("blocker_target_ns", defaults["blocker_target_ms"] * 1_000_000)),
        vram_budget_bytes=declaration.get("vram_budget_bytes"),
    )
