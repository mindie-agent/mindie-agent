# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed inputs and outputs for the resource relaxation and Engine analysis."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from fractions import Fraction
from math import fsum, isclose, isfinite

from mindie_agent.sim.ir.bindings import CanonicalValueEncoder, ModelingError
from mindie_agent.sim.ir.logical_graph import ParallelTopology
from mindie_agent.sim.ir.modeling_contracts import (
    Bottleneck,
    BottleneckBreakdown,
    BoundSummary,
    CriticalInterval,
    FusionOpportunity,
    GapBreakdown,
    MegaKernelFeasibilityProof,
    ModelingReport,
    OptimizationKind,
    OptimizationOpportunity,
    ResourceBound,
)
from mindie_agent.sim.ir.physical_plan import (
    PhysicalKernelPlan,
    ReplayRequestView,
    SealedPlacementPhysics,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject
from mindie_agent.sim.prediction.runtime.execution_trace import ExecutionTrace, RecordedTask
from mindie_agent.sim.primitives import PrimitiveTable

__all__ = [
    "Bottleneck", "BottleneckBreakdown", "BoundSummary", "CriticalInterval", "DualSubgradientReport",
    "FusionOpportunity", "GapBreakdown", "MegaKernelFeasibilityProof", "ModelingExecution",
    "ModelingReport", "OptimizationKind", "OptimizationOpportunity", "ResourceBound", "ResourceChoiceProgram",
    "same_placement_allocation", "same_replay_workload",
]


def same_placement_allocation(first: SealedPlacementPhysics, second: SealedPlacementPhysics) -> bool:
    """Match identical placement physics or an iso-chip repartition of the same physical dies."""
    if first == second:
        return True
    return (
        replace(first, stage_ranks=()) == replace(second, stage_ranks=())
        and {rank for _, ranks in first.stage_ranks for rank in ranks}
        == {rank for _, ranks in second.stage_ranks for rank in ranks}
    )


def _allocated_dies(parallel: ParallelTopology) -> int:
    return parallel.tp * parallel.pcp * parallel.pp * parallel.dp * parallel.external_dp


def _replica_scale(plan: PhysicalKernelPlan) -> int:
    """Return how many symmetric DP replicas each materialized replica represents."""
    if not plan.replay_context.present:
        return 1
    parallel = plan.replay_context.value.parallel
    dp_world = parallel.dp * parallel.external_dp
    materialized = len(plan.requests_by_replica)
    if materialized == dp_world or materialized == 0:
        return 1
    if materialized == 1 and dp_world > 1:
        return dp_world
    return 0


def same_replay_workload(original: PhysicalKernelPlan, trial: PhysicalKernelPlan) -> bool:
    """Match semantic requests, state publications and iso-chip workload conservation."""
    if original.replay_context.present != trial.replay_context.present:
        return False
    same_topology = True
    orig_scale = _replica_scale(original)
    trial_scale = _replica_scale(trial)
    if original.replay_context.present:
        a, b = original.replay_context.value, trial.replay_context.value
        same_topology = a.parallel == b.parallel
        if not orig_scale or not trial_scale:
            return False
        if (a.logical_phase != b.logical_phase or a.prompt_tokens != b.prompt_tokens
                or a.context_tokens != b.context_tokens
                or a.batch_size * orig_scale != b.batch_size * trial_scale
                or _allocated_dies(a.parallel) != _allocated_dies(b.parallel)
                or a.speculative != b.speculative or a.role != b.role
                or a.runner_io != b.runner_io):
            return False
    if not same_topology and original.execution_envelope.present != trial.execution_envelope.present:
        return False
    if original.execution_envelope.present and trial.execution_envelope.present:
        if not same_topology and not same_placement_allocation(
            original.execution_envelope.value.placement_physics,
            trial.execution_envelope.value.placement_physics,
        ):
            return False
        left = original.execution_envelope.value.five_tuple_key
        right = trial.execution_envelope.value.five_tuple_key
        if left.present != right.present:
            return False
        if left.present and (left.value.family != right.value.family
                             or left.value.scope.verified_layers != right.value.scope.verified_layers):
            return False

    if same_topology:
        def requests(plan: PhysicalKernelPlan) -> tuple[tuple[int, ReplayRequestView], ...]:
            # Capture padding and executor mode may change without changing a
            # request. Keep proposal/acceptance, KV prefix and state identities.
            return tuple(
                (replica, replace(item, padded_q_len=0, padded_seq_len=0, execution_mode=""))
                for replica, views in plan.requests_by_replica for item in views if not item.padding
            )

        return original.requests_by_replica == trial.requests_by_replica or requests(original) == requests(trial)

    def global_requests(plan: PhysicalKernelPlan, scale: int) -> Counter[ReplayRequestView]:
        # Cross-topology comparison conserves the global non-padding request
        # multiset after stripping replica-local synthetic IDs and slot indices
        # and scaling single-representative symmetric DP replicas to cluster total.
        counts: Counter[ReplayRequestView] = Counter()
        for _, views in plan.requests_by_replica:
            for item in views:
                if item.padding:
                    continue
                normalized = replace(
                    item,
                    request_id="" if item.request_id.startswith("analysis") else item.request_id,
                    state_slot=EMPTY_SLOT,
                    padded_q_len=0,
                    padded_seq_len=0,
                    execution_mode="",
                )
                counts[normalized] += scale
        return counts

    return global_requests(original, orig_scale) == global_requests(trial, trial_scale)


@dataclass(frozen=True, slots=True)
class ModelingExecution:
    trace: ExecutionTrace
    primitive_table: PrimitiveTable

    def __post_init__(self) -> None:
        trace = self.trace
        if trace.primitive_table_sha256 and trace.primitive_table_sha256 != self.primitive_table.envelope_sha256:
            raise ModelingError("modeling_primitive_table_mismatch")
        indexed = {task.sequence: task for task in trace.tasks}
        resources = {row.name for row in trace.resources}
        if len(indexed) != len(trace.tasks) or len(resources) != len(trace.resources):
            raise ModelingError("modeling_duplicate_trace_identity")
        seen: set[int] = set()
        for task in trace.tasks:
            if not 0 <= task.start_ns <= task.end_ns or not 0 <= task.latency_ms < float("inf"):
                raise ModelingError("modeling_invalid_task_interval")
            if any(src not in indexed or indexed[src].end_ns > task.start_ns for src in task.predecessors):
                raise ModelingError("modeling_invalid_predecessor")
            if any(src not in seen for src in task.predecessors):
                raise ModelingError("modeling_cyclic_or_unordered_trace")
            seen.add(task.sequence)
            _validate_grants(task, resources)
        terminals = trace.terminal_ids or tuple(indexed)
        if not set(terminals) <= indexed.keys() or max(
            (indexed[i].end_ns for i in terminals), default=0
        ) != trace.span_ns:
            raise ModelingError("modeling_invalid_terminals")

    @property
    def tasks(self) -> tuple[RecordedTask, ...]:
        """Exclude obligations that complete beyond the selected terminal."""
        tasks, span = self.trace.tasks, self.trace.span_ns
        if not self.trace.terminal_ids or all(task.end_ns <= span for task in tasks):
            return tasks
        return tuple(task for task in tasks if task.end_ns <= span)


def _validate_grants(task: RecordedTask, resources: set[str]) -> None:
    if not task.demand and not task.grants:
        return
    demands = dict(task.demand)
    if len(demands) != len(task.demand) or not demands.keys() <= resources:
        raise ModelingError("modeling_invalid_demand_rows")
    delivered: defaultdict[str, list[float]] = defaultdict(list)
    for grant in task.grants:
        if (grant.resource not in demands or not 0 < grant.delivered < float("inf")
                or not task.start_ns <= grant.start_ns <= grant.end_ns <= task.end_ns):
            raise ModelingError("modeling_invalid_service_interval")
        delivered[grant.resource].append(grant.delivered)
    for row, amount in demands.items():
        if not isfinite(amount) or amount < 0 or not isclose(
            fsum(delivered[row]), amount, rel_tol=1e-8, abs_tol=1e-10,
        ):
            raise ModelingError(f"modeling_incomplete_service:{row}")


@dataclass(frozen=True, slots=True)
class ResourceChoiceProgram:
    num_resources: int
    global_work: tuple[int, ...]
    site_modes: tuple[tuple[tuple[int, ...], ...], ...]


@dataclass(frozen=True, slots=True)
class DualSubgradientReport:
    resource_names: tuple[str, ...]
    weights: tuple[Fraction, ...]
    tight_resources: tuple[str, ...]
    lp_optimum_ns: Fraction
    solve_ms: float

    def wire_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "resource_names": encode(self.resource_names),
            "weights": encode(self.weights),
            "tight_resources": encode(self.tight_resources),
            "lp_optimum_ns": encode(self.lp_optimum_ns),
            "solve_ms": encode(self.solve_ms),
        }
