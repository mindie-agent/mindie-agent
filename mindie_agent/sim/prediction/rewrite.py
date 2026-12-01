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

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.step import RankOps, ResolvedBase
from mindie_agent.sim.schema.workload import RequestView

from .mechanism import OperatorPlan
from .program import RecipeBook
from .streams import StreamPlan, lower_stream_edges

_NATIVE_FUSION_ORTHOGONAL_META_KEYS: frozenset[str] = frozenset({
    "ep_rank",
    "routing_price_owner",
    "attention_tensor_view",
    "native_state_access",
    "native_attention_abi",
    "memory_accesses",
    "kda_state_effects",
    "state_targets",
    "kda_state_contract",
    "state_bindings",
    "state_accesses",
})
_ATTENTION_VIEW_VALUE_KEYS: tuple[str, ...] = (
    "output_shape",
    "query_shape",
    "output_layout",
    "logical_layout",
)


def _stream_plan_key(plan: StreamPlan | None) -> object:
    """Rank-invariant equivalence key for ``lower_stream_edges`` (which ignores ``plan.rank``)."""
    if plan is None:
        return None
    return (plan.lanes, plan.assignments, plan.events)


def _padded_tokens_for_ops(ops: Sequence[OpSpec]) -> int:
    best = 0
    for op in ops:
        for key, value in op.metadata:
            if key == "graph_physical_query_rows":
                rows = int(value or 0)
                if rows > best:
                    best = rows
                break
    return best


def _meta_diff_is_fusion_orthogonal(
    meta_a: tuple[tuple[str, Any], ...],
    meta_b: tuple[tuple[str, Any], ...],
) -> bool:
    """True iff ``meta_a`` and ``meta_b`` share key sets and differ only on fusion-orthogonal keys."""
    if len(meta_a) != len(meta_b):
        return False
    ma = dict(meta_a)
    mb = dict(meta_b)
    if len(ma) != len(meta_a) or len(mb) != len(meta_b) or ma.keys() != mb.keys():
        return False
    for ka, va in ma.items():
        vb = mb[ka]
        if va == vb:
            continue
        if ka not in _NATIVE_FUSION_ORTHOGONAL_META_KEYS:
            return False
        if ka == "attention_tensor_view" and not (
            isinstance(va, Mapping)
            and isinstance(vb, Mapping)
            and all(va.get(fld) == vb.get(fld) for fld in _ATTENTION_VIEW_VALUE_KEYS)
        ):
            return False
    return True


def _rebind_native_fusion_replica(
    canon_in: tuple[OpSpec, ...],
    canon_out: tuple[OpSpec, ...],
    target_in: tuple[OpSpec, ...],
) -> tuple[OpSpec, ...] | None:
    """Reuse ``lower_native_fusions`` output across provably isomorphic DP replicas."""
    if target_in == canon_in:
        return canon_out
    if len(target_in) != len(canon_in):
        return None
    canon_in_by_id = {op.op_id: op for op in canon_in}
    target_in_by_id = {op.op_id: op for op in target_in}
    out_ids = {op.op_id for op in canon_out}
    absorbed_ids: set[str] = {op.op_id for op in canon_in if op.op_id not in out_ids}
    for op0 in canon_out:
        if op0.op_id not in canon_in_by_id:
            sem_ids = next((v for k, v in op0.metadata if k == "fusion_semantic_ids"), None)
            if isinstance(sem_ids, Sequence) and not isinstance(sem_ids, (str, bytes)):
                absorbed_ids.update(str(mid) for mid in sem_ids)

    for a, b in zip(canon_in, target_in, strict=False):
        if a is b:
            continue
        if a.op_id != b.op_id or a.deps != b.deps:
            return None
        if a.metadata == b.metadata:
            if a.requests != b.requests:
                if replace(b, requests=a.requests) != a:
                    return None
            elif a != b:
                return None
            continue
        if a.op_id in absorbed_ids:
            return None
        if replace(b, requests=a.requests, metadata=a.metadata) != a:
            return None
        if not _meta_diff_is_fusion_orthogonal(a.metadata, b.metadata):
            return None

    rebuilt: list[OpSpec] = []
    for op0 in canon_out:
        a_orig = canon_in_by_id.get(op0.op_id)
        if a_orig is None:
            sem_ids = next((v for k, v in op0.metadata if k == "fusion_semantic_ids"), None)
            if (
                not isinstance(sem_ids, Sequence)
                or isinstance(sem_ids, (str, bytes))
                or not sem_ids
                or sem_ids[-1] not in target_in_by_id
            ):
                return None
            b_anchor = target_in_by_id[sem_ids[-1]]
            rebuilt.append(
                op0 if b_anchor.requests == op0.requests else replace(op0, requests=b_anchor.requests)
            )
            continue
        b_orig = target_in_by_id[op0.op_id]
        if op0 == a_orig:
            rebuilt.append(b_orig)
        elif a_orig.metadata == b_orig.metadata:
            rebuilt.append(
                op0 if b_orig.requests == op0.requests else replace(op0, requests=b_orig.requests)
            )
        else:
            a_meta = dict(a_orig.metadata)
            merged_meta = dict(b_orig.metadata)
            for k, v in op0.metadata:
                if k not in a_meta or a_meta[k] != v:
                    merged_meta[k] = v
            rebuilt.append(
                replace(op0, requests=b_orig.requests, metadata=tuple(merged_meta.items()))
            )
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
    target_graphs: Any = None
    request_views: Mapping[int, tuple[RequestView, ...]] = field(default_factory=dict)
    padded_tokens: Mapping[int, int] = field(default_factory=dict)

    def sequence_context(self, replica: int, op: OpSpec) -> dict[str, Any]:
        """Read the replica batch and scope constituent operators to their rows."""
        meta = dict(op.metadata)
        step = self.base.request.step
        if "request_views" in meta:
            views = tuple(
                v if isinstance(v, RequestView) else RequestView(**dict(v))
                for v in meta["request_views"]
            )
        else:
            views = self.request_views.get(replica, ())
            if op.requests:
                ids = frozenset(op.requests)
                if any(v.request_id in ids for v in views if not v.padding):
                    views = tuple(v for v in views if v.padding or v.request_id in ids)
        return {
            "requests": views,
            "padded_tokens": int(meta.get("padded_tokens", self.padded_tokens.get(replica, 0))),
            "layout": str(meta.get("sequence_layout") or (step.layout if step else "") or op.layout),
        }


class ReplayRecipeBook(RecipeBook):
    """Bind sequence geometry by occurrence during graph replay and isolated pricing."""

    graph: RewrittenStep

    def prepare(self, op, geometry):
        # Deferred engine tasks may lower after another replica was submitted.
        # Bind by the occurrence's replica at the existing recipe boundary.
        if geometry.replica not in self.graph.request_views and "request_views" not in dict(op.metadata):
            return super().prepare(op, geometry)
        sequence = self.graph.sequence_context(geometry.replica, op)
        prepared, recipe = super().prepare(op, replace(geometry, **sequence))
        if isinstance(recipe, OperatorPlan):
            def bind(context):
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
        cache: dict[tuple[int, object], list[tuple[tuple[OpSpec, ...], tuple[OpSpec, ...]]]],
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

        if request.step is not None:
            return self.rewrite_step_graphs(base, self.build_step_graphs(base), streams=streams)

        if request.declared_ops:
            logical = tuple(request.declared_ops)
            unmatched = set(stream_by_rank) - {entry.replica for entry in logical}
            if unmatched:
                raise ModelingError(
                    "stream_plan_unmatched_rank:"
                    + ",".join(str(r) for r in sorted(unmatched))
                )
            rule_cache = {}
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

    def build_step_graphs(self, base: ResolvedBase):
        from .operator_analysis import target_graphs

        step = base.request.step
        request = base.request
        return target_graphs(
            base.case,
            phase=step.phase,
            tokens=step.tokens,
            context=step.context,
            sequences=step.sequences,
            scope=step.scope,
            media_tokens_per_sequence=step.media_tokens_per_sequence,
            resource_fusion=False,
            draft_prepare=step.draft_prepare,
            apply_body_defaults=request.apply_body_defaults,
            requests=step.requests,
            padded_tokens=step.padded_tokens,
            layout=step.layout,
            quant_plan=base.runtime_quant_plan,
            stack_id=base.runtime_quant_plan.stack_id,
        )

    def rewrite_step_graphs(
        self, base: ResolvedBase, graphs, *, streams: tuple[StreamPlan, ...] = (),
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
        rule_cache: dict[tuple[int, object], list[tuple[tuple[OpSpec, ...], tuple[OpSpec, ...]]]] = {}
        exec_rows: list[RankOps] = []
        for entry in logical:
            fused: tuple[OpSpec, ...] | None = None
            for canon_in, canon_out in nf_cache:
                fused = _rebind_native_fusion_replica(canon_in, canon_out, entry.ops)
                if fused is not None:
                    break
            if fused is None:
                fused = (apply_resource_fusion(entry.ops, effective_case.runtime)
                         if resource_fusion else entry.ops)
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
                replica: step.padded_tokens or _padded_tokens_for_ops(ops)
                for replica, ops in graphs.items()
            },
        )

    def _apply_iterations(
        self,
        base: ResolvedBase,
        request: Any,
        stream_by_rank: Mapping[int, StreamPlan],
        streams: tuple[StreamPlan, ...],
    ) -> RewrittenStep:
        from mindie_agent.sim.prediction.execution.cohort_traffic import (
            synchronize_moe_allgather_cohort,
        )
        from mindie_agent.sim.prediction.frontend.driver import Frontend
        from mindie_agent.sim.prediction.graph import graph_padded_idle
        from mindie_agent.sim.prediction.operators.attention.attention import AttentionPolicy
        from mindie_agent.sim.schema.workload import IterationPlan, selected_mode

        from .execution.cohort_traffic import bind_cohort_traffic
        from .execution.dispatch import cohorts as topology_cohorts
        from .execution.rank_ledger import ep_replica_group
        from .frontend.body import _verify_query_len
        from .operator_analysis import _ep_routing_geometry_by_replica
        from .sharding.local_tp import lower_local_projection_tp_cohort

        frontend = Frontend(
            attention_policy=AttentionPolicy(**base.case.runtime.attention_policy)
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
        topo_groups = [
            tuple(int(r) for r in group)
            for group in topology_cohorts(base.case.runtime.parallel, base.case.machine)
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

        has_cohort_realization = any(
            isinstance(item, Mapping) and bool(item.get("cohort", False))
            for item in (base.case.runtime.routing.get("realizations") or ())
        )
        request_views: dict[int, tuple[RequestView, ...]] = {}
        padded_tokens: dict[int, int] = {}
        raw_graphs: dict[int, tuple[OpSpec, ...]] = {}
        for group in iteration_groups:
            if len(group) == 1:
                replica = group[0]
                work = frontend(
                    by_replica[replica], base.case.model, base.case.runtime, base.case.machine,
                    replica=replica,
                )
                request_views[replica] = work.plan.requests
                padded_tokens[replica] = work.padded_tokens
                raw_graphs[replica] = tuple(work.ops)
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
                v for r in group for v in logical_views[r] if not getattr(v, "padding", False)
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
            ep_routing_by_r = _ep_routing_geometry_by_replica(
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
                cohort_kwargs: dict[str, Any] = {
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
            )
            raw_graphs.update(cohort_graphs)
        logical_rows: list[RankOps] = []
        executable_rows: list[RankOps] = []
        rule_cache: dict[tuple[int, object], list[tuple[tuple[OpSpec, ...], tuple[OpSpec, ...]]]] = {}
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


__all__ = [
    "RewritePipeline",
    "RewriteRule",
    "RewrittenStep",
]
