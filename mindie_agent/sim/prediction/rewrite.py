# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Graph rewrite pipeline and indexer rewrite rules.

[Role] Own RewritePipeline orchestration, sharding/fusion pass registration,
  and sparse-indexer graph rewrite rules.
[Invariants] Preserves SSA value lineage and pass priority determinism.
[Timeouts & Locks] Pure in-memory graph rewriting; no locks.
[Side-Effect Policy] Pure functional transforms."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Protocol, TypeAlias, TypedDict

from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.physical_mechanisms import StreamEvent, StreamId, StreamLane
from mindie_agent.sim.schema.step import LoweringRequest, RankOps, ResolvedBase, StepRequest
from mindie_agent.sim.schema.step import _SequenceContext as _SequenceContext
from mindie_agent.sim.schema.workload import RequestView

from .body_defaults import TargetGraphSet
from .mechanism import Geometry, OperatorPlan
from .program.binding import RecipeContext
from .program.recipes import ExecutionPrograms, RecipeBinding
from .streams import StreamPlan, lower_stream_edges

if TYPE_CHECKING:
    from .operator_analysis import ModelGraphSet

_StreamPlanKey = tuple[tuple[StreamLane, ...], tuple[tuple[str, StreamId], ...], tuple[StreamEvent, ...]]
_RuleCache = dict[tuple[int, _StreamPlanKey | None], list[tuple[tuple[OpSpec, ...], tuple[OpSpec, ...]]]]
_PreparedRecipe: TypeAlias = "tuple[OpSpec, RecipeBinding | OperatorPlan]"
_Views = tuple[RequestView, ...]
_RoutingGeometry = tuple[int | None, tuple[int, ...], int | None]


class _CohortOptions(TypedDict, total=False):
    global_tokens: int | None
    global_views: _Views
    source_rows_by_replica: tuple[int, ...]
    routing_global_tokens: int | None
    cohort_views_by_replica: Mapping[int, _Views]
    routing_views: _Views


def _stream_plan_key(plan: StreamPlan | None) -> _StreamPlanKey | None:
    """Rank-invariant equivalence key for ``lower_stream_edges`` (which ignores ``plan.rank``)."""
    if plan is None:
        return None
    return (plan.lanes, plan.assignments, plan.events)


def _step_padded_tokens(entries: tuple[StepRequest, ...]) -> int:
    if not entries:
        raise AttributeError("'NoneType' object has no attribute 'padded_tokens'")
    return entries[0].padded_tokens


def _padded_tokens_for_ops(ops: Sequence[OpSpec]) -> int:
    return max(
        (op.capture_replay.graph_physical_query_rows.value_or(0) for op in ops),
        default=0,
    )


def _rebind_native_fusion_replica(
    canon_in: tuple[OpSpec, ...],
    canon_out: tuple[OpSpec, ...],
    target_in: tuple[OpSpec, ...],
) -> tuple[OpSpec, ...] | None:
    """Reuse ``lower_native_fusions`` output across provably isomorphic DP replicas."""
    if len(target_in) != len(canon_in):
        return None
    canon_in_by_id = {op.op_id: op for op in canon_in}
    target_in_by_id = {op.op_id: op for op in target_in}
    for original, target in zip(canon_in, target_in, strict=True):
        if original is target:
            continue
        if replace(target, requests=original.requests).semantic_projection() != original.semantic_projection():
            return None

    rebuilt: list[OpSpec] = []
    for op0 in canon_out:
        a_orig = canon_in_by_id.get(op0.op_id)
        if a_orig is None:
            sem_ids = op0.contraction_source_ids
            if not sem_ids or sem_ids[-1] not in target_in_by_id:
                return None
            b_anchor = target_in_by_id[sem_ids[-1]]
            rebuilt.append(
                op0 if b_anchor.requests == op0.requests else replace(op0, requests=b_anchor.requests)
            )
            continue
        b_orig = target_in_by_id[op0.op_id]
        if op0 is a_orig:
            rebuilt.append(b_orig)
        else:
            rebuilt.append(replace(op0, requests=b_orig.requests))
    return tuple(rebuilt)


class RewriteRule(Protocol):
    """Single deterministic operator-graph transformation pass."""

    @property
    def name(self) -> str: ...

    def apply(
        self,
        ops: tuple[OpSpec, ...],
        base: ResolvedBase,
        /,
    ) -> tuple[OpSpec, ...]: ...


@dataclass(frozen=True, slots=True)
class RewrittenStep:
    """Logical and executable per-rank operator sequences after rewrite passes."""

    base: ResolvedBase
    logical: tuple[RankOps, ...]
    executable: tuple[RankOps, ...]
    streams: tuple[StreamPlan, ...]
    target_graphs: TargetGraphSet | ModelGraphSet | None = None
    request_views: Mapping[int, tuple[RequestView, ...]] = field(default_factory=dict)
    padded_tokens: Mapping[int, int] = field(default_factory=dict)

    def sequence_context(self, replica: int, op: OpSpec) -> _SequenceContext:
        """Read the replica batch and scope constituent operators to their rows."""
        step = self.base.request.step
        views = self.request_views.get(replica, ())
        if op.requests:
            ids = frozenset(op.requests)
            if any(v.request_id in ids for v in views if not v.padding):
                views = tuple(v for v in views if v.padding or v.request_id in ids)
        if op.ports.request_shapes:
            by_id = {view.request_id: view for view in views}
            views = tuple(
                replace(by_id[row.request_id], q_len=row.shape[0], context=row.shape[1])
                if row.request_id in by_id else RequestView.create(
                    row.request_id, row.shape[0], row.shape[1], False, op.phase,
                )
                for row in op.ports.request_shapes
                if len(row.shape) == 2
            )
        return {
            "requests": views,
            "padded_tokens": op.capture_replay.graph_physical_query_rows.value_or(self.padded_tokens.get(replica, 0)),
            "layout": (step.value.layout if step.present else "") or op.layout,
        }


class ReplayExecutionPrograms(ExecutionPrograms):
    """Bind sequence geometry by occurrence during graph replay and isolated pricing."""

    graph: RewrittenStep

    def prepare(self, op: OpSpec, geometry: Geometry) -> _PreparedRecipe:
        prepare: Callable[[OpSpec, Geometry], _PreparedRecipe] = super().prepare
        # Deferred engine tasks may lower after another replica was submitted.
        # Bind by the occurrence's replica at the existing recipe boundary.
        if geometry.replica not in self.graph.request_views and not op.ports.request_shapes:
            return prepare(op, geometry)
        sequence = self.graph.sequence_context(geometry.replica, op)
        prepared, recipe = prepare(op, replace(geometry, **sequence))
        if isinstance(recipe, OperatorPlan):
            def bind(context: RecipeContext) -> RecipeContext:
                return recipe.bind_context(replace(context, **sequence))

            return prepared, replace(recipe, context_binder=bind)
        return prepared, recipe


class RewritePipeline:
    """Ordered sequence of ``RewriteRule`` passes plus N-stream edge lowering."""

    __slots__ = ("rules",)

    def __init__(self, rules: tuple[RewriteRule, ...] = (), /) -> None:
        self.rules = tuple(rules)

    def _run_rules(
        self,
        ops: tuple[OpSpec, ...],
        base: ResolvedBase,
        plan: StreamPlan | None,
    ) -> tuple[OpSpec, ...]:
        current = tuple(ops)
        for rule in self.rules:
            current = tuple(rule.apply(current, base))
        if plan is not None:
            current = lower_stream_edges(current, plan)
        return current

    def _run_rules_cached(
        self,
        ops: tuple[OpSpec, ...],
        base: ResolvedBase,
        plan: StreamPlan | None,
        cache: _RuleCache,
    ) -> tuple[OpSpec, ...]:
        if not self.rules and plan is None:
            return ops if type(ops) is tuple else tuple(ops)
        ops_tuple = ops if type(ops) is tuple else tuple(ops)
        bucket_key = (len(ops_tuple), _stream_plan_key(plan))
        bucket = cache.setdefault(bucket_key, [])
        for cached_in, cached_out in bucket:
            if cached_in == ops_tuple:
                return cached_out
        out = self._run_rules(ops_tuple, base, plan)
        bucket.append((ops_tuple, out))
        return out

    def apply(
        self,
        base: ResolvedBase,
        /,
        *,
        streams: tuple[StreamPlan, ...] = (),
    ) -> RewrittenStep:
        """Emit logical and executable graphs for ``base`` in one pass."""
        request = base.request
        stream_by_rank = {int(plan.rank): plan for plan in streams}
        if len(stream_by_rank) != len(streams):
            raise ModelingError("stream_duplicate_rank_plan")

        if request.step.present:
            return self.rewrite_step_graphs(base, self.build_step_graphs(base), streams=streams)

        if request.declared_ops:
            logical = tuple(request.declared_ops)
            unmatched = set(stream_by_rank) - {entry.replica for entry in logical}
            if unmatched:
                raise ModelingError(
                    "stream_plan_unmatched_rank:"
                    + ",".join(str(r) for r in sorted(unmatched))
                )
            rule_cache: _RuleCache = {}
            executable = tuple(
                RankOps(
                    replica=entry.replica,
                    ops=self._run_rules_cached(
                        entry.ops, base, stream_by_rank.get(entry.replica), rule_cache,
                    ),
                )
                for entry in logical
            )
            return RewrittenStep(
                base=base,
                logical=logical,
                executable=executable,
                streams=tuple(streams),
            )

        return self._apply_iterations(base, request, stream_by_rank, streams)

    def build_step_graphs(self, base: ResolvedBase) -> TargetGraphSet | ModelGraphSet:
        from .operator_analysis import target_graphs

        request = base.request
        if not request.step.present:
            raise AttributeError("'NoneType' object has no attribute 'phase'")
        step = request.step.value
        media_tokens = step.media_tokens_per_sequence
        quant_plan = base.runtime_quant_plan
        if not quant_plan.present:
            raise AttributeError("'NoneType' object has no attribute 'stack_id'")
        return target_graphs(
            base.case,
            phase=step.phase,
            tokens=step.tokens,
            context=step.context,
            sequences=step.sequences,
            scope=step.scope,
            media_tokens_per_sequence=media_tokens.value if media_tokens.present else None,
            resource_fusion=False,
            draft_prepare=step.draft_prepare,
            apply_body_defaults=request.apply_body_defaults,
            requests=step.requests,
            padded_tokens=step.padded_tokens,
            layout=step.layout,
            quant_plan=quant_plan.value,
            stack_id=quant_plan.value.stack_id,
        )

    def rewrite_step_graphs(
        self, base: ResolvedBase, graphs: TargetGraphSet | ModelGraphSet, *, streams: tuple[StreamPlan, ...] = (),
        resource_fusion: bool = True,
    ) -> RewrittenStep:
        from .body_defaults import consume_target_declaration
        from .transforms import apply_resource_fusion

        step = base.request.step
        stream_by_rank = {int(plan.rank): plan for plan in streams}
        if len(stream_by_rank) != len(streams):
            raise ModelingError("stream_duplicate_rank_plan")
        effective_case = consume_target_declaration(base.case, graphs)
        logical = tuple(
            RankOps(replica=int(replica), ops=tuple(ops))
            for replica, ops in sorted(graphs.items())
        )
        unmatched = set(stream_by_rank) - {entry.replica for entry in logical}
        if unmatched:
            raise ModelingError(
                "stream_plan_unmatched_rank:"
                + ",".join(str(r) for r in sorted(unmatched))
            )
        nf_cache: list[tuple[tuple[OpSpec, ...], tuple[OpSpec, ...]]] = []
        rule_cache: _RuleCache = {}
        exec_rows: list[RankOps] = []
        for entry in logical:
            fused = entry.ops
            if resource_fusion:
                for canon_in, canon_out in nf_cache:
                    if (prior := _rebind_native_fusion_replica(canon_in, canon_out, entry.ops)) is not None:
                        fused = prior
                        break
                else:
                    fused = apply_resource_fusion(entry.ops, effective_case.runtime)
                    nf_cache.append((entry.ops, fused))
            exec_ops = self._run_rules_cached(
                fused, base, stream_by_rank.get(entry.replica), rule_cache,
            )
            exec_rows.append(RankOps(replica=entry.replica, ops=exec_ops))
        executable = tuple(exec_rows)
        return RewrittenStep(
            base=base,
            logical=logical,
            executable=executable,
            streams=tuple(streams),
            target_graphs=graphs,
            request_views=graphs.request_views,
            padded_tokens={
                replica: _step_padded_tokens(step.entries) or _padded_tokens_for_ops(ops)
                for replica, ops in graphs.items()
            },
        )

    def _apply_iterations(
        self,
        base: ResolvedBase,
        request: LoweringRequest,
        stream_by_rank: Mapping[int, StreamPlan],
        streams: tuple[StreamPlan, ...],
    ) -> RewrittenStep:
        from mindie_agent.sim.prediction.execution.cohort_traffic import (
            synchronize_moe_allgather_cohort,
        )
        from mindie_agent.sim.prediction.frontend.driver import (
            Frontend,
            attention_policy_from_fields,
        )
        from mindie_agent.sim.prediction.graph import graph_padded_idle
        from mindie_agent.sim.schema.workload import IterationPlan, selected_mode

        from .execution.cohort_traffic import bind_cohort_traffic
        from .execution.dispatch import cohorts as topology_cohorts
        from .execution.rank_ledger import ep_replica_group
        from .frontend.body import _verify_query_len
        from .operator_analysis import _ep_routing_geometry_by_replica
        from .sharding.local_tp import local_projection_policy, lower_local_projection_tp_cohort

        routing_geometry: Callable[
            [Case, tuple[int, ...], Mapping[int, _Views], Mapping[int, int], int | None],
            dict[int, _RoutingGeometry],
        ] = _ep_routing_geometry_by_replica
        frontend = Frontend(
            attention_policy=attention_policy_from_fields(base.case.runtime.attention_policy)
        )
        iterations = tuple((int(replica), iteration) for replica, iteration in request.iterations)
        known_replicas = {replica for replica, _ in iterations}
        if len(known_replicas) != len(iterations):
            raise ModelingError("iteration_duplicate_replica")
        unmatched = set(stream_by_rank) - known_replicas
        if unmatched:
            raise ModelingError(
                "stream_plan_unmatched_rank:"
                + ",".join(str(r) for r in sorted(unmatched))
            )
        by_replica = dict(iterations)
        sharding = local_projection_policy(base.case.runtime)
        topo_groups = [
            tuple(int(r) for r in group)
            for group in topology_cohorts(base.case.runtime.parallel, base.case.machine, sharding=sharding)
        ]
        assigned: set[int] = set()
        iteration_groups: list[tuple[int, ...]] = []
        for group in topo_groups:
            present = tuple(r for r in group if r in by_replica)
            if present:
                iteration_groups.append(present)
                assigned.update(present)
        for replica, _ in iterations:
            if replica not in assigned:
                iteration_groups.append((replica,))
                assigned.add(replica)

        realizations = base.case.runtime.routing.get("realizations") or ()
        if not isinstance(realizations, (tuple, list, str, dict)):
            raise TypeError(f"{type(realizations).__name__!r} object is not iterable")
        has_cohort_realization = any(
            isinstance(item, Mapping) and bool(item.get("cohort", False))
            for item in realizations
        )
        request_views: dict[int, tuple[RequestView, ...]] = {}
        padded_tokens: dict[int, int] = {}
        raw_graphs: dict[int, tuple[OpSpec, ...]] = {}
        for group in iteration_groups:
            if len(group) == 1 and sharding is None:
                replica = group[0]
                work = frontend(
                    by_replica[replica], base.case.model, base.case.runtime, base.case.machine,
                    replica=replica,
                )
                request_views[replica] = work.plan.requests
                padded_tokens[replica] = work.padded_tokens
                ops = tuple(work.ops)
                if base.case.runtime.parallel.ep > 1:
                    ops = bind_cohort_traffic(base.case, {replica: ops})[replica]
                raw_graphs[replica] = ops
                continue
            logical_views = {r: tuple(by_replica[r].requests) for r in group}
            routing_count_views = {
                r: tuple(
                    replace(v, q_len=_verify_query_len(v), draft_proposal_tokens=0)
                    for v in logical_views[r]
                )
                for r in group
            }
            active_views = tuple(
                v for r in group for v in logical_views[r] if not v.padding
            )
            cohort_phase = (
                selected_mode(IterationPlan(active_views))
                if active_views else "idle"
            )
            counts = {r: len(logical_views[r]) for r in group}
            pad_idle = graph_padded_idle(base.case, cohort_phase, counts)
            default_context = next((v.context for v in active_views), 0)
            synced_counts, allgather_padded = synchronize_moe_allgather_cohort(
                base.case, cohort_phase, routing_count_views,
                pad_idle=pad_idle, default_context=default_context, prefix="iteration",
            )
            active_rows = {
                r: sum(v.q_len for v in routing_count_views[r])
                for r in group
            }
            global_views = tuple(v for r in group for v in logical_views[r])
            ep_routing_by_r = routing_geometry(
                base.case, group, routing_count_views, active_rows, allgather_padded,
            )
            cohort_graphs: dict[int, tuple[OpSpec, ...]] = {}
            for replica in group:
                extra_padding = synced_counts[replica][len(logical_views[replica]):]
                plan_in = (
                    replace(by_replica[replica], requests=logical_views[replica] + extra_padding)
                    if extra_padding else by_replica[replica]
                )
                cohort_tokens, source_rows, routing_tokens = ep_routing_by_r[replica]
                cohort_kwargs: _CohortOptions = {
                    "global_tokens": cohort_tokens,
                    "global_views": global_views,
                    "source_rows_by_replica": source_rows,
                    "routing_global_tokens": routing_tokens,
                    "cohort_views_by_replica": logical_views,
                }
                if has_cohort_realization:
                    ep_reps = ep_replica_group(
                        base.case.runtime.parallel, base.case.machine, group, replica,
                    )
                    cohort_kwargs["routing_views"] = tuple(
                        v for r in ep_reps for v in logical_views[r]
                    )
                work = frontend(
                    plan_in, base.case.model, base.case.runtime, base.case.machine,
                    replica=replica, **cohort_kwargs,
                )
                request_views[replica] = work.plan.requests
                padded_tokens[replica] = work.padded_tokens
                cohort_graphs[replica] = tuple(work.ops)
            cohort_graphs = bind_cohort_traffic(base.case, cohort_graphs)
            cohort_graphs = lower_local_projection_tp_cohort(
                cohort_graphs,
                model=base.case.model,
                runtime=base.case.runtime,
                machine=base.case.machine,
                policy=sharding,
            )
            raw_graphs.update(cohort_graphs)
        logical_rows: list[RankOps] = []
        executable_rows: list[RankOps] = []
        rule_cache: _RuleCache = {}
        for replica, _ in iterations:
            ops = tuple(raw_graphs[replica])
            logical_rows.append(RankOps(replica=replica, ops=ops))
            executable_rows.append(RankOps(
                replica=replica,
                ops=self._run_rules_cached(ops, base, stream_by_rank.get(replica), rule_cache),
            ))
        return RewrittenStep(
            base=base,
            logical=tuple(logical_rows),
            executable=tuple(executable_rows),
            streams=tuple(streams),
            request_views=request_views,
            padded_tokens=padded_tokens,
        )


__all__ = (
    "RewritePipeline",
    "RewriteRule",
    "RewrittenStep",
)
