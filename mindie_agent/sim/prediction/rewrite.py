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
from typing import TYPE_CHECKING, Protocol, TypedDict

from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.physical_mechanisms import StreamEvent, StreamId, StreamLane
from mindie_agent.sim.schema.step import LoweringRequest, ResolvedBase, StepRequest
from mindie_agent.sim.schema.step import _SequenceContext as _SequenceContext
from mindie_agent.sim.schema.workload import IterationPlan, RequestView

from .body_defaults import LogicalTargetGraphSet
from .streams import StreamPlan, lower_stream_edges

if TYPE_CHECKING:
    from mindie_agent.sim.ir.linear_sharding import PerLinearShardingPolicy

    from .operator_analysis import LogicalModelGraphSet

_StreamPlanKey = tuple[tuple[StreamLane, ...], tuple[tuple[str, StreamId], ...], tuple[StreamEvent, ...]]
_LogicalRuleCache = dict[tuple[int, _StreamPlanKey | None], list[tuple[tuple[LogicalOpNode, ...], tuple[LogicalOpNode, ...]]]]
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


def _padded_tokens_for(items: Sequence[LogicalOpNode]) -> int:
    return max((i.capture.value.graph_physical_query_rows.value_or(0) for i in items if i.capture.present), default=0)


def _contraction_source_ids_logical(node: LogicalOpNode) -> tuple[str, ...]:
    fusion = node.execution.fusion
    typed = fusion.fusion_boundary if fusion.fusion_boundary.present else fusion.transform_boundary
    if typed.present and typed.value.replaced_occurrences:
        return tuple(dict.fromkeys(typed.value.replaced_occurrences, False))
    return tuple(dict.fromkeys(fusion.fusion_semantic_ids, False)) if fusion.fusion_semantic_ids else (node.op_id,)


def _nodes_replica_isomorphic(a: LogicalOpNode, b: LogicalOpNode) -> bool:
    """Compare slotted SSA fields directly without JSON ``semantic_projection()``."""
    return a is b or (
        a.op_id == b.op_id and a.semantic_kind == b.semantic_kind and a.layer_idx == b.layer_idx
        and a.role == b.role and a.logical_inputs == b.logical_inputs and a.logical_outputs == b.logical_outputs
        and a.data_deps == b.data_deps and a.control_deps == b.control_deps and a.quant_role == b.quant_role
        and a.semantics == b.semantics and a.input_producers == b.input_producers
        and a.native_layer_id == b.native_layer_id and a.source_bindings == b.source_bindings
        and a.is_component_exit == b.is_component_exit and a.published_call_output_port == b.published_call_output_port
        and a.logical_attrs == b.logical_attrs and a.ports == b.ports and a.quant == b.quant
        and a.sharding == b.sharding and a.execution == b.execution and a.capture == b.capture
        and a.stage == b.stage and a.stream == b.stream and a.source_boundary == b.source_boundary
        and a.speculative_role == b.speculative_role and a.kv_pointwise_kind == b.kv_pointwise_kind
        and len(a.contraction_members) == len(b.contraction_members)
        and all(_nodes_replica_isomorphic(ma, mb) for ma, mb in zip(a.contraction_members, b.contraction_members, strict=True))
    )


def _rebind_native_fusion_replica_logical(
    canon_in: tuple[LogicalOpNode, ...], canon_out: tuple[LogicalOpNode, ...], target_in: tuple[LogicalOpNode, ...],
) -> tuple[LogicalOpNode, ...] | None:
    """Reuse native-fusion output across isomorphic DP replicas without ``semantic_projection()``."""
    if len(target_in) != len(canon_in):
        return None
    canon_by_id, target_by_id = {x.op_id: x for x in canon_in}, {x.op_id: x for x in target_in}
    for orig, tgt in zip(canon_in, target_in, strict=True):
        if orig is tgt:
            continue
        if not _nodes_replica_isomorphic(orig, tgt):
            return None
    rebuilt: list[LogicalOpNode] = []
    for item0 in canon_out:
        a_orig = canon_by_id.get(item0.op_id)
        if a_orig is None:
            sem_ids = _contraction_source_ids_logical(item0)
            if not sem_ids or sem_ids[-1] not in target_by_id:
                return None
            anchor = target_by_id[sem_ids[-1]]
            rebuilt.append(item0 if anchor.requests == item0.requests else replace(item0, requests=anchor.requests))
            continue
        b_orig = target_by_id[item0.op_id]
        rebuilt.append(b_orig if item0 is a_orig else replace(item0, requests=b_orig.requests))
    return tuple(rebuilt)


class RewriteRule(Protocol):
    """Single deterministic operator-graph transformation pass."""

    @property
    def name(self) -> str: ...

    def apply(
        self,
        ops: tuple[LogicalOpNode, ...],
        base: ResolvedBase,
        /,
    ) -> tuple[LogicalOpNode, ...]: ...


@dataclass(frozen=True, slots=True)
class RewrittenStep:
    """Logical and executable per-rank operator sequences after rewrite passes."""

    base: ResolvedBase
    streams: tuple[StreamPlan, ...] = ()
    target_graphs: LogicalTargetGraphSet | LogicalModelGraphSet | None = None
    request_views: Mapping[int, tuple[RequestView, ...]] = field(default_factory=dict)
    padded_tokens: Mapping[int, int] = field(default_factory=dict)
    logical_nodes: tuple[tuple[int, tuple[LogicalOpNode, ...]], ...] = ()
    executable_nodes: tuple[tuple[int, tuple[LogicalOpNode, ...]], ...] = ()

    def sequence_context(self, replica: int, op: LogicalOpNode) -> _SequenceContext:
        """Read the replica batch and scope constituent operators to their rows."""
        step = self.base.request.step
        views = self.request_views.get(replica) or ()
        if op.requests:
            ids = frozenset(op.requests)
            if any(v.request_id in ids for v in views if not v.padding):
                views = tuple(v for v in views if v.padding or v.request_id in ids)
        if op.ports.request_shapes:
            by_id = {view.request_id: view for view in views}
            default_phase = (
                (step.value.phase if step.present else "")
                or (views[0].phase if views else "")
                or op.role
            )
            views = tuple(
                replace(by_id[row.request_id], q_len=row.shape[0], context=row.shape[1])
                if row.request_id in by_id else RequestView.create(
                    row.request_id, row.shape[0], row.shape[1], False, default_phase,
                )
                for row in op.ports.request_shapes
                if len(row.shape) == 2
            )
        default_pad = pad if (pad := self.padded_tokens.get(replica)) is not None else 0
        padded = op.capture.value.graph_physical_query_rows.value_or(default_pad) if op.capture.present else default_pad
        node_layout = (
            ("strided" if op.logical_attrs.view.value_or(False) else "")
            or (
                op.ports.tensor_outputs[0].layout.value.format
                if op.ports.tensor_outputs and op.ports.tensor_outputs[0].layout.present
                else ""
            )
        )
        return {
            "requests": views,
            "padded_tokens": padded,
            "layout": (step.value.layout if step.present else "") or node_layout,
        }


def _stream_rank_map(streams: tuple[StreamPlan, ...], known: set[int] | None = None) -> dict[int, StreamPlan]:
    by_rank = {int(plan.rank): plan for plan in streams}
    if len(by_rank) != len(streams):
        raise ModelingError("stream_duplicate_rank_plan")
    if known is not None and (unmatched := set(by_rank) - known):
        raise ModelingError("stream_plan_unmatched_rank:" + ",".join(str(r) for r in sorted(unmatched)))
    return by_rank


def _plan_iteration_cohorts(
    base: ResolvedBase, request: LoweringRequest, stream_by_rank: Mapping[int, StreamPlan],
) -> tuple[
    tuple[tuple[int, IterationPlan], ...], dict[int, IterationPlan],
    list[tuple[int, ...]], PerLinearShardingPolicy | None, bool,
]:
    from .execution.dispatch import cohorts as topology_cohorts
    from .sharding.local_tp import local_projection_policy

    iterations = tuple((int(r), it) for r, it in request.iterations)
    known = {r for r, _ in iterations}
    if len(known) != len(iterations):
        raise ModelingError("iteration_duplicate_replica")
    if unmatched := set(stream_by_rank) - known:
        raise ModelingError("stream_plan_unmatched_rank:" + ",".join(str(r) for r in sorted(unmatched)))
    by_replica, sharding = dict(iterations), local_projection_policy(base.case.runtime)
    assigned: set[int] = set()
    groups: list[tuple[int, ...]] = []
    for grp in topology_cohorts(base.case.runtime.parallel, base.case.machine, sharding=sharding):
        if present := tuple(int(r) for r in grp if int(r) in by_replica):
            groups.append(present)
            assigned.update(present)
    for r, _ in iterations:
        if r not in assigned:
            groups.append((r,))
            assigned.add(r)
    realizations = base.case.runtime.routing.get("realizations") or ()
    if not isinstance(realizations, (tuple, list, str, dict)):
        raise TypeError(f"{type(realizations).__name__!r} object is not iterable")
    has_cohort = any(isinstance(i, Mapping) and bool(i.get("cohort")) for i in realizations)
    return iterations, by_replica, groups, sharding, has_cohort


def _cohort_replica_inputs(
    base: ResolvedBase, group: tuple[int, ...], by_replica: Mapping[int, IterationPlan], *, has_cohort_realization: bool,
) -> list[tuple[int, IterationPlan, _CohortOptions]]:
    from mindie_agent.sim.prediction.execution.cohort_traffic import (
        synchronize_moe_allgather_cohort,
    )
    from mindie_agent.sim.prediction.execution.rank_ledger import ep_replica_group
    from mindie_agent.sim.prediction.frontend.body import _verify_query_len
    from mindie_agent.sim.prediction.graph import graph_padded_idle
    from mindie_agent.sim.prediction.operator_analysis import _ep_routing_geometry_by_replica
    from mindie_agent.sim.schema.workload import selected_mode

    routing_geometry: Callable[
        [Case, tuple[int, ...], Mapping[int, _Views], Mapping[int, int], int | None], dict[int, _RoutingGeometry],
    ] = _ep_routing_geometry_by_replica
    logical_views = {r: tuple(by_replica[r].requests) for r in group}
    rc_views = {r: tuple(replace(v, q_len=_verify_query_len(v), draft_proposal_tokens=0) for v in logical_views[r]) for r in group}
    active_views = tuple(v for r in group for v in logical_views[r] if not v.padding)
    cohort_phase = selected_mode(IterationPlan(active_views)) if active_views else "idle"
    pad_idle = graph_padded_idle(base.case, cohort_phase, {r: len(logical_views[r]) for r in group})
    synced, ag_pad = synchronize_moe_allgather_cohort(
        base.case, cohort_phase, rc_views, pad_idle=pad_idle,
        default_context=next((v.context for v in active_views), 0), prefix="iteration",
    )
    global_views = tuple(v for r in group for v in logical_views[r])
    ep_routing = routing_geometry(base.case, group, rc_views, {r: sum(v.q_len for v in rc_views[r]) for r in group}, ag_pad)
    planned: list[tuple[int, IterationPlan, _CohortOptions]] = []
    for replica in group:
        extra = synced[replica][len(logical_views[replica]):]
        plan_in = replace(by_replica[replica], requests=logical_views[replica] + extra) if extra else by_replica[replica]
        ctok, srows, rtok = ep_routing[replica]
        kw: _CohortOptions = {
            "global_tokens": ctok, "global_views": global_views, "source_rows_by_replica": srows,
            "routing_global_tokens": rtok, "cohort_views_by_replica": logical_views,
        }
        if has_cohort_realization:
            ep_reps = ep_replica_group(base.case.runtime.parallel, base.case.machine, group, replica)
            kw["routing_views"] = tuple(v for r in ep_reps for v in logical_views[r])
        planned.append((replica, plan_in, kw))
    return planned


class RewritePipeline:
    """Ordered sequence of ``RewriteRule`` passes plus N-stream edge lowering."""

    __slots__ = ("rules",)

    def __init__(self, rules: tuple[RewriteRule, ...] = (), /) -> None:
        self.rules = tuple(rules)

    def _run_rules_logical(
        self, nodes: tuple[LogicalOpNode, ...], base: ResolvedBase, plan: StreamPlan | None,
    ) -> tuple[LogicalOpNode, ...]:
        current = tuple(nodes)
        for rule in self.rules:
            current = tuple(rule.apply(current, base))
        return lower_stream_edges(current, plan) if plan is not None else current

    def _run_rules_logical_cached(
        self, nodes: tuple[LogicalOpNode, ...], base: ResolvedBase, plan: StreamPlan | None, cache: _LogicalRuleCache,
    ) -> tuple[LogicalOpNode, ...]:
        if not self.rules and plan is None:
            return nodes
        bucket = cache.setdefault((len(nodes), _stream_plan_key(plan)), [])
        for cached_in, cached_out in bucket:
            if cached_in == nodes:
                return cached_out
        out_nodes = self._run_rules_logical(nodes, base, plan)
        bucket.append((nodes, out_nodes))
        return out_nodes

    def build_step_graphs_logical(self, base: ResolvedBase) -> LogicalTargetGraphSet | LogicalModelGraphSet:
        from .operator_analysis import target_graphs_logical

        request = base.request
        if not request.step.present:
            raise AttributeError("'NoneType' object has no attribute 'phase'")
        step, quant_plan = request.step.value, base.runtime_quant_plan
        if not quant_plan.present:
            raise AttributeError("'NoneType' object has no attribute 'stack_id'")
        mt = step.media_tokens_per_sequence
        return target_graphs_logical(
            base.case, phase=step.phase, tokens=step.tokens, context=step.context, sequences=step.sequences,
            scope=step.scope, media_tokens_per_sequence=mt.value if mt.present else None, resource_fusion=False,
            draft_prepare=step.draft_prepare, apply_body_defaults=request.apply_body_defaults,
            requests=step.requests, padded_tokens=step.padded_tokens, layout=step.layout,
            quant_plan=quant_plan.value, stack_id=quant_plan.value.stack_id,
        )

    def rewrite_step_graphs_logical(
        self, base: ResolvedBase, graphs: Mapping[int, Sequence[LogicalOpNode]], *,
        streams: tuple[StreamPlan, ...] = (), resource_fusion: bool = True,
        request_views: Mapping[int, tuple[RequestView, ...]] | None = None,
        target_graphs: LogicalTargetGraphSet | LogicalModelGraphSet | None = None,
    ) -> RewrittenStep:
        """Pure SSA per-rank resource fusion and rule rewrite."""
        from .body_defaults import consume_target_declaration
        from .transforms import apply_resource_fusion_logical

        step = base.request.step
        effective_case = consume_target_declaration(base.case, target_graphs) if target_graphs is not None else base.case
        logical_nodes = tuple((int(r), tuple(ns)) for r, ns in sorted(graphs.items()))
        stream_by_rank = _stream_rank_map(streams, {r for r, _ in logical_nodes})
        nf_cache: list[tuple[tuple[LogicalOpNode, ...], tuple[LogicalOpNode, ...]]] = []
        rule_cache: _LogicalRuleCache = {}
        exec_nodes: list[tuple[int, tuple[LogicalOpNode, ...]]] = []
        for replica, nodes in logical_nodes:
            fused = nodes
            if resource_fusion:
                for canon_in, canon_out in nf_cache:
                    if (prior := _rebind_native_fusion_replica_logical(canon_in, canon_out, nodes)) is not None:
                        fused = prior
                        break
                else:
                    fused = apply_resource_fusion_logical(nodes, effective_case.runtime)
                    nf_cache.append((nodes, fused))
            exec_nodes.append((replica, self._run_rules_logical_cached(fused, base, stream_by_rank.get(replica), rule_cache)))
        padded = {r: (_step_padded_tokens(step.entries) if step.present else 0) or _padded_tokens_for(ns) for r, ns in logical_nodes}
        return RewrittenStep(
            base=base, streams=tuple(streams),
            target_graphs=target_graphs,
            request_views=dict(request_views) if request_views is not None else {},
            padded_tokens=padded, logical_nodes=logical_nodes, executable_nodes=tuple(exec_nodes),
        )

    def apply_logical(
        self, base: ResolvedBase, /, *, streams: tuple[StreamPlan, ...] = (),
        declared_nodes: Sequence[tuple[int, Sequence[LogicalOpNode]]] = (),
    ) -> RewrittenStep:
        """Pure SSA entry emitting ``RewrittenStep`` via ``Frontend.lower_iteration_logical``."""
        if declared_nodes:
            logical_nodes = tuple((int(r), tuple(ns)) for r, ns in declared_nodes)
            stream_by_rank = _stream_rank_map(streams, {r for r, _ in logical_nodes})
            rule_cache: _LogicalRuleCache = {}
            exec_nodes = tuple((r, self._run_rules_logical_cached(ns, base, stream_by_rank.get(r), rule_cache)) for r, ns in logical_nodes)
            return RewrittenStep(base=base, streams=tuple(streams), logical_nodes=logical_nodes, executable_nodes=exec_nodes)
        if base.request.step.present:
            step_graphs = self.build_step_graphs_logical(base)
            return self.rewrite_step_graphs_logical(
                base, step_graphs, streams=streams,
                request_views=step_graphs.request_views, target_graphs=step_graphs,
            )
        return self._apply_iterations_logical(base, base.request, _stream_rank_map(streams), streams)

    def _apply_iterations_logical(
        self, base: ResolvedBase, request: LoweringRequest, stream_by_rank: Mapping[int, StreamPlan], streams: tuple[StreamPlan, ...],
    ) -> RewrittenStep:
        from mindie_agent.sim.prediction.execution.cohort_traffic import bind_cohort_traffic_logical
        from mindie_agent.sim.prediction.frontend.driver import (
            Frontend,
            attention_policy_from_fields,
        )
        from mindie_agent.sim.prediction.sharding.local_tp import (
            lower_local_projection_tp_cohort_logical,
        )

        frontend = Frontend(attention_policy=attention_policy_from_fields(base.case.runtime.attention_policy))
        iterations, by_replica, groups, sharding, has_cohort = _plan_iteration_cohorts(base, request, stream_by_rank)
        request_views: dict[int, tuple[RequestView, ...]] = {}
        padded_tokens: dict[int, int] = {}
        raw_nodes: dict[int, tuple[LogicalOpNode, ...]] = {}
        for group in groups:
            if len(group) == 1 and sharding is None:
                r = group[0]
                lw = frontend.lower_iteration_logical(by_replica[r], base.case.model, base.case.runtime, base.case.machine, replica=r)
                request_views[r], padded_tokens[r], nodes = lw.plan.requests, lw.padded_tokens, lw.nodes
                if base.case.runtime.parallel.ep > 1:
                    nodes = bind_cohort_traffic_logical(base.case, {r: nodes})[r]
                raw_nodes[r] = nodes
                continue
            cohort_nodes: dict[int, tuple[LogicalOpNode, ...]] = {}
            for r, plan_in, kw in _cohort_replica_inputs(base, group, by_replica, has_cohort_realization=has_cohort):
                lw = frontend.lower_iteration_logical(plan_in, base.case.model, base.case.runtime, base.case.machine, replica=r, **kw)
                request_views[r], padded_tokens[r], cohort_nodes[r] = lw.plan.requests, lw.padded_tokens, lw.nodes
            cohort_nodes = bind_cohort_traffic_logical(base.case, cohort_nodes)
            raw_nodes.update(lower_local_projection_tp_cohort_logical(
                cohort_nodes, model=base.case.model, runtime=base.case.runtime, machine=base.case.machine, policy=sharding,
            ))
        rule_cache: _LogicalRuleCache = {}
        logical_rows = tuple((r, raw_nodes[r]) for r, _ in iterations)
        exec_rows = tuple((r, self._run_rules_logical_cached(raw_nodes[r], base, stream_by_rank.get(r), rule_cache)) for r, _ in iterations)
        return RewrittenStep(
            base=base, streams=tuple(streams),
            request_views=request_views, padded_tokens=padded_tokens, logical_nodes=logical_rows, executable_nodes=exec_rows,
        )

    def apply(self, base: ResolvedBase, /, *, streams: tuple[StreamPlan, ...] = ()) -> RewrittenStep:
        """Emit pure-SSA logical and executable graphs for ``base`` in one pass."""
        if base.request.declared_logical_ops:
            return self.apply_logical(base, streams=streams, declared_nodes=base.request.declared_logical_ops)
        return self.apply_logical(base, streams=streams)


_rebind_native_fusion_replica_any = _rebind_native_fusion_replica_logical


__all__ = (
    "RewritePipeline",
    "RewriteRule",
    "RewrittenStep",
)
