# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Isolated device-program replay for operators and transport cohorts.

[Role] Price one operator or one complete replica->operator cohort on a fresh
  execution engine, before any serving policy is applied.
[Invariants] An isolated span is not a concurrent graph span; operator names,
  layers and request identities never change physical cost.  Collective wire is
  attributed to its physical source ranks and must conserve the engine service
  totals exactly.  A homogeneously priced cached row restores the current
  declaration identity without repricing physical work.
[Timeouts & Locks] Bounded by the declared operators in one active graph; no
  I/O, locks, device contexts or measurements.
[Side-Effect Policy] Pure in-memory evaluation of immutable inputs; returns new
  rows and never mutates the caller's operators, recipes or case.
"""
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from hashlib import sha256

from mindie_agent.sim.coverage import model_coverage
from mindie_agent.sim.prediction.body_defaults import consume_target_declaration
from mindie_agent.sim.prediction.execution.cohort import CollectiveParticipant
from mindie_agent.sim.prediction.execution.cohort_traffic import bind_cohort_traffic
from mindie_agent.sim.prediction.execution.runner import Execution
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes

_WARM_DURATION_EPS_MS = 1e-12
_COLLECTIVE_FAMILY_ALIASES = {
    "all_reduce": "allreduce",
    "tp_allreduce": "allreduce",
    "tp_all_reduce": "allreduce",
    "all_gather": "allgather",
    "tp_reduce_scatter": "reduce_scatter",
    "all_to_all": "alltoall",
    "all_to_all_v": "alltoallv",
    "hcclalltoallv": "alltoallv",
    "hcom_alltoallv": "alltoallv",
    "hccl_alltoallv": "alltoallv",
    "hcclalltoall": "alltoall",
    "hcom_alltoall": "alltoall",
}
_ALLTOALLV_ABI_NAMES = frozenset({"hcclalltoallv", "hcom_alltoallv", "hccl_alltoallv"})
_ALLTOALLV_BUILDER_NAMES = frozenset({"all_to_all_v", "alltoallv"})
_ALLTOALLV_RECIPE_ALIASES = frozenset({"all_to_all_v", "alltoallv"})
_SPLIT_STYLE_CIRCULANT = frozenset({"skew_circulant", "circulant"})
_SPLIT_STYLE_PER_DEST = frozenset({"per_destination", "fixed_dest", "asymmetric", "hotspot", "skew"})
_RECEIPT_REBIND_DROP_KEYS = frozenset({"op_id", "replica", "stage", "invocation_id"})


def _make_warm_entry_view(src):
    """Clone ``src`` into a first-touch-warm ``AdmissionMemoryView`` for lower bounds."""
    from mindie_agent.sim.prediction.runtime.l2_residency import (
        AdmissionMemoryView,
        _ResidentL2Entry,
    )
    from mindie_agent.sim.prediction.runtime.memory_physics import (
        SectorCoverage,
        _subtract_byte_intervals,
    )

    class _WarmEntryAdmissionView(AdmissionMemoryView):
        def _unseen_coverage(self, pattern, key, coverage, working_set, eff):
            if pattern.direction != "read" or eff <= 0 or coverage.empty:
                return SectorCoverage()
            if not self._hit_fraction(working_set, eff, die=pattern.die):
                return SectorCoverage()
            seen = self._seen_by_key.get((key, pattern.version))
            if seen is None:
                return coverage
            if not coverage.periodic and not seen.periodic:
                u_ivs = (
                    _subtract_byte_intervals(coverage.intervals, seen.intervals)
                    if seen.intervals else coverage.intervals
                )
                u_scale = (
                    _subtract_byte_intervals(coverage.scale_intervals, seen.scale_intervals)
                    if seen.scale_intervals else coverage.scale_intervals
                )
                return SectorCoverage(intervals=u_ivs, scale_intervals=u_scale, _canonical=True)
            return SectorCoverage() if seen == coverage else coverage

        def resident_coverage_for(self, pattern, aligned_bytes=None):
            base = super().resident_coverage_for(pattern, aligned_bytes)
            eff_aligned = pattern.runs.aligned_copy_bytes() if aligned_bytes is None else aligned_bytes
            key = self._key(pattern, eff_aligned)
            if key is not None and pattern.direction == "read":
                eff = self._preview_effective_l2(key)
                coverage, working_set = self._geometry(pattern, eff_aligned)
                unseen = self._unseen_coverage(pattern, key, coverage, working_set, eff)
                if not unseen.empty:
                    return unseen if base.empty else base.union(unseen)
            return base

        def _classify_access_with_overlap(
            self, pattern, aligned_bytes, eff, coverage, working_set, entry,
            *, write_allocate: bool = True,
        ):
            if pattern.direction == "read" and eff > 0:
                key = self._key(pattern, aligned_bytes)
                if key is not None:
                    unseen = self._unseen_coverage(pattern, key, coverage, working_set, eff)
                    if not unseen.empty:
                        if entry is None and unseen == coverage:
                            frac = self._hit_fraction(working_set, eff, die=pattern.die)
                            hit = aligned_bytes if frac == 1.0 else round(aligned_bytes * frac)
                            return hit, aligned_bytes - hit, None
                        merged = unseen if entry is None else entry.coverage_snapshot().union(unseen)
                        synth = _ResidentL2Entry(
                            key=key, working_set_bytes=working_set, version=pattern.version,
                            dirty=False, private_workspace=False,
                            resident_coverage=merged, resident_bytes=merged.measure_bytes(),
                            cache_policy=pattern.cache_policy,
                            resident_scale_intervals=merged.scale_intervals,
                        )
                        return super()._classify_access_with_overlap(
                            pattern, aligned_bytes, eff, coverage, working_set, synth,
                            write_allocate=write_allocate,
                        )
            return super()._classify_access_with_overlap(
                pattern, aligned_bytes, eff, coverage, working_set, entry,
                write_allocate=write_allocate,
            )

        def _admit_access_with_prior(self, pattern, aligned_bytes):
            key = self._key(pattern, aligned_bytes)
            coverage = SectorCoverage()
            if key is not None and pattern.direction == "read":
                coverage, working_set = self._geometry(pattern, aligned_bytes)
                eff = self.effective_l2_bytes(key.die)
                existing = self._existing(pattern, key, eff, preview=False)
                unseen = self._unseen_coverage(pattern, key, coverage, working_set, eff)
                if existing is not None and not unseen.empty:
                    merged = existing.coverage_snapshot().union(unseen)
                    existing.resident_intervals_mut = None
                    existing.resident_coverage = merged
                    existing.resident_bytes = merged.measure_bytes()
                    existing.resident_scale_intervals = merged.scale_intervals
                    existing.working_set_bytes = max(existing.working_set_bytes, working_set)
                    self._evict_over_capacity(key.die, protect_key=key)
            res = super()._admit_access_with_prior(pattern, aligned_bytes)
            if key is not None and not coverage.empty:
                prev = self._seen_by_key.get((key, pattern.version))
                self._seen_by_key[(key, pattern.version)] = (
                    coverage if prev is None else prev.union(coverage)
                )
            return res

    view = _WarmEntryAdmissionView(
        dict(src._l2_capacity),
        memory_access=src._memory_access_default,
        memory_access_by_die=dict(src._memory_access_by_die),
        granule_bytes=src.granule_bytes,
        arch_id=src.arch_id,
    )
    view._knee_curves_by_die = dict(src._knee_curves_by_die)
    view._granule_by_die = dict(src._granule_by_die)
    view._knee_curve = src._knee_curve
    view._seen_by_key = {}
    return view


def _probe_warm_entry_duration(execution, program, input_ready_ms: float) -> float:
    """Measure first-touch-warm lower-bound duration on a fresh silent probe Engine."""
    cold_view = execution.engine.admission_memory_view
    warm_engine = execution._new_engine()
    try:
        warm_view = _make_warm_entry_view(cold_view)
        warm_engine.attach_admission_memory_view(warm_view)
        orig_submit_bound = warm_engine.submit_bound_access

        def _silent_warm_bound_access(
            name, bound, *, after=(), release=None, owner="", priority=0,
            memory_state=None, pattern=None, on_delivery=None,
            on_writeback_service=None,
        ):
            del on_delivery, on_writeback_service
            target_state = warm_view if memory_state is cold_view else memory_state
            return orig_submit_bound(
                name, bound, after=after, release=release, owner=owner, priority=priority,
                memory_state=target_state, pattern=pattern, on_delivery=None,
                on_writeback_service=None,
            )

        warm_engine.submit_bound_access = _silent_warm_bound_access
        warm_ready = warm_engine.submit("operator_warm:input_ready", release=input_ready_ms)
        warm_complete = program.start(warm_engine, "operator_warm", warm_ready)
        warm_engine.advance(until=(warm_complete,))
        return float(warm_complete.time) - float(input_ready_ms)
    finally:
        if hasattr(warm_engine, "close"):
            warm_engine.close()


def physical_signature(op):
    """Deterministic serialization of the canonical physical key."""
    from mindie_agent.sim.prediction.program.physical_key import physical_signature as _signature
    return _signature(op)


def physical_id(op):
    from mindie_agent.sim.prediction.program.physical_key import physical_id as _identifier
    return _identifier(op)


def _collective_participant_replicas(topology, op, replica: int) -> tuple[int, ...]:
    """Return sorted DP replicas owning the physical ranks of ``op``'s collective group."""
    from mindie_agent.sim.prediction.sharding.local_tp import (
        LOCAL_TP_AXIS,
        local_tp_replica_cohorts,
        local_tp_spans_dp,
    )
    from mindie_agent.sim.schema.parallel import expert_tp_groups

    meta = dict(getattr(op, "metadata", ()) or ())
    axis = str(meta.get("group_axis") or "")
    if axis not in {
        "cp", "dcp", "dcp_tp", "dcp_pcp", "dcp_dp", "dcp_a2a",
        "etp", "pcp", "ep", "tp", "dp", LOCAL_TP_AXIS,
    }:
        return (int(replica),)
    stage = int(meta.get("source_stage", getattr(op, "stage", 0)))
    parallel = topology.parallel
    ext_dp = max(1, int(getattr(parallel, "external_dp", 1) or 1))
    replicas = max(1, ext_dp * int(parallel.dp))
    owner: dict[int, int] = {}
    for rep_i in range(replicas):
        for rk in topology.ranks(rep_i, stage):
            owner[int(rk)] = rep_i
    declared = meta.get("group_ranks")
    if declared:
        groups = (tuple(declared),)
    elif axis == "etp":
        groups = expert_tp_groups(topology, replica=int(replica), stage=stage)
    elif axis == LOCAL_TP_AXIS and int(meta.get("local_tp_width", 0) or 0) <= 0:
        if not local_tp_spans_dp(parallel):
            return (int(replica),)
        for cohort in local_tp_replica_cohorts(topology.machine, parallel):
            if int(replica) in cohort:
                return tuple(sorted(int(r) for r in cohort))
        return (int(replica),)
    else:
        groups = tuple(topology.groups(axis, int(replica), stage, metadata=meta))
    members = {
        owner[int(rk)]
        for grp in groups
        for rk in grp
        if int(rk) in owner
    }
    return tuple(sorted(members)) if len(members) > 1 else (int(replica),)


def requires_collective_cohort(case, op, recipe, *, topology=None, replica=None):
    from mindie_agent.sim.prediction.collectives.waves import startup_waves_recipe
    from mindie_agent.sim.prediction.topology import Topology

    recipe = startup_waves_recipe(op, recipe, case.runtime.collective_startup_mode)
    if not getattr(recipe, "algorithm", None):
        return False
    topo = topology if topology is not None else Topology(case.machine, case.runtime.parallel)
    rep = int(dict(getattr(op, "metadata", ()) or ()).get("replica", 0) if replica is None else replica)
    return len(_collective_participant_replicas(topo, op, rep)) > 1


def _service_regime_row(context, duration):
    """Selected response evidence, with response and executed duration distinct."""
    selected = context.service_regime or context.joint_native_service
    if not selected:
        return {}
    fields = ("rule_id", "continuity_group", "execution_mode", "response_basis",
              "coordinate_values", "response_duration_ms", "exterior_policy",
              "reference_program", "reference_primitive_ms")
    row = {key: selected[key] for key in fields if key in selected}
    row["executed_duration_ms"] = duration
    return {"service_regime": row}


def _cost_row(execution, op, recipe, context, *, identity, count, duration,
              input_ready_ms, serviced, early_service):
    engine = execution.engine
    return {
        "physical_id": identity,
        "operator": replace(op, deps=(), requests=()).to_dict(),
        "occurrences": count, "program": ("JointNativeService" if context.joint_native_service
                                          is not None else type(recipe).__name__),
        "declared_service": dict(context.work),
        **({"joint_native_service": dict(context.joint_native_service),
            "analytical_reference_work": dict(context.native_work),
            "work_basis": "native_joint_service; operator_work_is_unexecuted_analytical_reference"}
           if context.joint_native_service is not None else {}),
        **_service_regime_row(context, duration),
        "service_delta": {
            key: serviced.get(key, 0) - context.work.get(key, 0)
            for key in serviced.keys() | context.work.keys()
            if serviced.get(key, 0) != context.work.get(key, 0)},
        "duration_ms": duration, "total_ms": duration * count,
        "input_ready_ms": input_ready_ms, "service_before_input": early_service,
        "serviced": {key: value for key, value in serviced.items() if value},
        "peak_buffers": engine.peak_allocated,
        "peak_buffers_per_unit": engine.summary()["peak_allocated_per_unit"],
        "remaining_buffers": dict(engine.allocated),
        "live_tasks": engine.summary()["live_tasks"],
        "basis": execution.cost.summary(),
    }


def _remap_replica_refs(value, source: int, target: int):
    """Rename one replica's resource scope, recursively, without touching work."""
    if source == target:
        return value
    old, new = f"@r{source}:", f"@r{target}:"
    if isinstance(value, str):
        return value.replace(old, new)
    if isinstance(value, Mapping):
        return {_remap_replica_refs(key, source, target):
                _remap_replica_refs(item, source, target)
                for key, item in value.items()}
    if isinstance(value, list):
        return [_remap_replica_refs(item, source, target) for item in value]
    if isinstance(value, tuple):
        return tuple(_remap_replica_refs(item, source, target) for item in value)
    return value


_REPLICA_SCOPED_FIELDS = (
    "declared_service", "serviced", "service_before_input", "service_delta",
    "peak_buffers", "remaining_buffers", "peak_buffers_per_unit",
)


def _remap_replica_scopes(row, source: int, target: int):
    """Rename only resource-keyed row fields; operator metadata is current."""
    if source == target:
        return row
    old, new = f"@r{source}:", f"@r{target}:"
    for key in _REPLICA_SCOPED_FIELDS:
        value = row.get(key)
        if isinstance(value, Mapping):
            row[key] = {str(name).replace(old, new): item
                        for name, item in value.items()}
    if "communication" in row:
        row["communication"] = _remap_replica_refs(
            row["communication"], int(source), int(target))
    return row


def _prepared_meta_diff(raw_meta: Mapping, prep_meta: Mapping):
    """Capture keys added, modified, or removed by ``execution.prepare()``."""
    changed = {
        key: value for key, value in prep_meta.items()
        if key not in raw_meta or raw_meta[key] != value
    }
    removed = tuple(key for key in raw_meta if key not in prep_meta)
    return (changed, removed) if (changed or removed) else None


def _cached_operator_row(cached, op, identity, replica, count, *, meta_diff=None):
    """Restore current declaration identity while preserving prepared work fields."""
    row = dict(cached)
    cached_op = cached.get("operator")
    if isinstance(cached_op, Mapping):
        prepared_op = dict(cached_op)
        prepared_op["op_id"] = op.op_id
        prepared_op["stage"] = op.stage
        prepared_op["layer"] = op.layer
        prepared_op["stream"] = op.stream
        prepared_op["notes"] = list(op.notes)
        prepared_op["deps"] = []
        prepared_op["requests"] = []
        meta = dict(op.metadata)
        if meta_diff is not None:
            changed, removed = meta_diff
            for key in removed:
                meta.pop(key, None)
            meta.update(changed)
        prepared_op["metadata"] = meta
        row["operator"] = prepared_op
    else:
        row["operator"] = replace(op, deps=(), requests=()).to_dict()
    row["physical_id"] = identity
    row = _remap_replica_scopes(row, 0, int(replica))
    basis = row.get("basis")
    old_id = str(dict(cached.get("operator") or {}).get("op_id") or "")
    if isinstance(basis, Mapping) and old_id and old_id != op.op_id:
        occurrences = basis.get("operator_occurrences")
        if isinstance(occurrences, Mapping) and old_id in occurrences:
            occurrences = dict(occurrences)
            occurrences[op.op_id] = occurrences.pop(old_id)
            basis = dict(basis)
            basis["operator_occurrences"] = occurrences
            row["basis"] = basis
    row["occurrences"] = int(count)
    row["total_ms"] = float(cached["duration_ms"]) * int(count)
    cached_receipt = row.get("transport_obligations")
    if isinstance(cached_receipt, Mapping):
        old_rep = int(cached_receipt.get("replica", 0) or 0)
        old_stage = int(cached_receipt.get("stage", 0) or 0)
        src_stage = int(dict(op.metadata).get("source_stage", op.stage))
        if old_id != op.op_id or old_rep != int(replica) or old_stage != src_stage:
            from mindie_agent.sim.prediction.collectives.protocol import (
                publish_evaluated_transport_receipt,
            )

            rebound_src = {
                k: v for k, v in cached_receipt.items()
                if k not in _RECEIPT_REBIND_DROP_KEYS
                and not (k == "communicator_id" and str(v) == old_id)
            }
            refreshed = publish_evaluated_transport_receipt(
                rebound_src,
                op_id=str(op.op_id),
                replica=int(replica),
                stage=src_stage,
                family=str(op.family),
            )
            row["transport_obligations"] = refreshed
            row["transport_bound_ms"] = float(refreshed["bound_ms"])
    return row


def _communication_description(accounting, recipe):
    describe = getattr(recipe, "accounting_description", None)
    return describe(accounting) if describe else accounting.to_dict()


def cohort_operator_costs(case, ops, *, recipes, primitives=None,
                          replay_scope="none", input_ready_ms=0,
                          evaluation=None, stream_plans=None):
    """Isolate one complete transport cohort, attributing wire to source ranks."""
    from mindie_agent.sim.prediction.evaluation import EvaluationContext, context_for
    from mindie_agent.sim.prediction.network.cost import CostLedger
    ctx = (context_for(case, evaluation, recipes) if evaluation is not None
           else EvaluationContext.create(case, recipes, primitives))
    if stream_plans:
        from mindie_agent.sim.prediction.streams import validate_stream_plan_ranks
        stream_plans = validate_stream_plan_ranks(stream_plans, {int(r) for r in ops})
    execution = Execution(
        case, ctx.cost, recipes=recipes,
        bindings=ctx.bindings, ledger=CostLedger(), evaluation=ctx,
        stream_plans=stream_plans)
    try:
        execution._compact_step = not execution.legacy_diagnostics
        execution.engine._compact_step = execution._compact_step
        engine, participants, identities, replica_scopes = execution.engine, [], {}, {}
        for replica, original in ops.items():
            identities[replica] = physical_id(original)
            op, recipe = execution.prepare(original, replica)
            scope = replay_scope[replica] if isinstance(replay_scope, Mapping) else replay_scope
            replica_scopes[replica] = scope
            context = execution._context(op, replica, scope, recipe=recipe)
            ready = engine.submit(f"r{replica}:input", release=input_ready_ms)
            participants.append(CollectiveParticipant(
                replica, ready, context, recipe, f"r{replica}:isolated",
                engine.future(f"r{replica}:complete")))
        rank_events = execution._start_joint_collective("isolated", participants)
        engine.advance(horizon=input_ready_ms)
        early_service = {key: value for key, value in engine.serviced.items()
                         if value and "stream_quota@" not in key}
        engine.advance(until=tuple(item.completion for item in participants), first=False)
        rows, attributed = [], {}
        duration = max(item.completion.time for item in participants) - input_ready_ms
        cohort_band_plan = None
        if participants:
            from mindie_agent.sim.prediction.collectives.ring_pairwise import (
                plan_options as collective_options,
            )

            first = participants[0]
            first_algo = getattr(first.recipe, "algorithm", None)
            if first_algo in {"ring", "pairwise"} and not collective_options(first.recipe, first.context.op):
                participants_vol = {
                    item.replica: item.context.native_work.get("link", 0)
                    for item in participants
                }
                cohort_band_plan = execution.topology.band_collective_plan(
                    first.context.op, participants_vol, algorithm=first_algo,
                )
        cohort_ordered_groups = (
            [list(group.ranks) for group in cohort_band_plan.groups]
            if cohort_band_plan is not None else None
        )
        for item in participants:
            context = item.context
            transport = execution.transport_options_for(
                context.op, item.replica, replica_scopes.get(item.replica, "none"))
            accounting = execution.topology.accounting(
                context.op, item.replica, volume=context.native_work.get("link", 0),
                transport=transport, recipe=item.recipe, band_plan=cohort_band_plan)
            for resource, amount in accounting.wire_by_resource.items():
                attributed[resource] = attributed.get(resource, 0) + amount
            row_context = (
                replace(context, work=dict(accounting.wire_by_resource))
                if ((getattr(item.recipe, "algorithm", None) == "oneshot"
                     or cohort_band_plan is not None)
                    and context.joint_native_service is None)
                else context
            )
            row = _cost_row(
                execution, context.op, item.recipe, row_context,
                identity=identities[item.replica], count=1,
                duration=item.completion.time - input_ready_ms,
                input_ready_ms=input_ready_ms, serviced=accounting.wire_by_resource,
                early_service=early_service)
            row_receipt_fields = {}
            if cohort_band_plan is not None:
                src_stage = int(dict(context.op.metadata).get("source_stage", context.op.stage))
                local_ranks = frozenset(
                    int(rk) for rk in execution.topology.ranks(item.replica, src_stage)
                )
                item_receipt = cohort_band_plan.evaluated_transport_receipt(
                    op_id=str(context.op.op_id),
                    replica=int(item.replica),
                    stage=src_stage,
                    family=str(context.op.family),
                    source_ranks=local_ranks,
                )
                row_receipt_fields = {
                    "transport_obligations": item_receipt,
                    "transport_bound_ms": float(item_receipt["bound_ms"]),
                    "evaluated_group_ranks": cohort_ordered_groups,
                }
            rows.append({
                "replica": item.replica, **row,
                "communication": _communication_description(accounting, item.recipe),
                "isolation_boundary": "complete_collective_cohort",
                "cohort_replicas": list(ops), "cohort_duration_ms": duration,
                "service_attribution": "physical_source_ranks",
                **row_receipt_fields,
            })
        actual = {key: value for key, value in engine.serviced.items()
                  if value and "stream_quota@" not in key}
        expected_service = dict(attributed)
        if cohort_band_plan is not None:
            for key, amount in _band_plan_aux_service(cohort_band_plan).items():
                expected_service[key] = expected_service.get(key, 0.0) + amount
        if any(not math.isclose(expected_service.get(key, 0), actual.get(key, 0),
                                rel_tol=1e-12, abs_tol=1e-9)
               for key in expected_service.keys() | actual.keys()):
            raise ValueError("collective_cohort_source_wire_accounting_mismatch")
        cohort_receipt_fields = {}
        if cohort_band_plan is not None and participants:
            first_op = participants[0].context.op
            first_stage = int(dict(first_op.metadata).get("source_stage", first_op.stage))
            cohort_receipt = cohort_band_plan.evaluated_transport_receipt(
                op_id=str(first_op.op_id),
                replica=int(participants[0].replica),
                stage=first_stage,
                family=str(first_op.family),
            )
            cohort_receipt_fields = {
                "transport_obligations": cohort_receipt,
                "transport_bound_ms": float(cohort_receipt["bound_ms"]),
                "evaluated_group_ranks": cohort_ordered_groups,
            }
        return {
            "boundary": "complete_collective_cohort",
            "duration_ms": duration, "replicas": list(ops),
            "rank_completion_ms": {str(rank): event.time for rank, event in rank_events.items()},
            "serviced": actual, "operators": rows,
            **cohort_receipt_fields,
        }
    finally:
        if hasattr(execution.engine, "close"):
            execution.engine.close()


def _cohort_costs(case, graphs, recipes, primitives, replay_scope, input_ready_ms,
                  evaluation=None, stream_plans=None, target_replicas=None):
    """Isolate joint transports once, retaining each replica's local programs."""
    from mindie_agent.sim.prediction.execution.dispatch import cohorts

    target_set = (
        frozenset(int(r) for r in target_replicas)
        if target_replicas is not None else None
    )

    if stream_plans:
        from mindie_agent.sim.prediction.streams import validate_stream_plan_ranks
        stream_plans = validate_stream_plan_ranks(stream_plans, {int(r) for r in graphs})
    group_for = {
        rank: group
        for group in cohorts(case.runtime.parallel, case.machine)
        for rank in group
    }
    from mindie_agent.sim.prediction.topology import Topology

    topology = Topology(case.machine, case.runtime.parallel)
    expanded = {rank: tuple(recipes.expand(items)) for rank, items in graphs.items()}
    expanded = bind_cohort_traffic(case, expanded)
    scopes, joins, joint_nodes, isolation = {}, {}, set(), []
    for rank, items in expanded.items():
        if rank not in group_for:
            raise ValueError("operator_replica_outside_declared_placement")
        scopes[rank] = _replay_scope(items, replay_scope)
        for op in items:
            joint = requires_collective_cohort(
                case, op, recipes.select(op), topology=topology, replica=rank,
            )
            if ((joint or case.runtime.parallel.ep_spans_dp)
                    and dict(op.metadata).get("group_axis") == "ep"):
                isolation.append((rank, op.stage, op.op_id,
                                  "complete_cohort" if joint else "per_replica"))
            if not joint:
                continue
            group = _collective_participant_replicas(topology, op, rank)
            if len(group) <= 1:
                group = group_for[rank]
            if set(group) - expanded.keys():
                raise ValueError("operator_collective_requires_complete_cohort")
            members = joins.setdefault((group, op.op_id), {})
            if rank in members:
                raise ValueError(f"operator_duplicate_collective:{op.op_id}")
            members[rank] = op
            joint_nodes.add((rank, op.op_id))

    rows, cache = [], {}
    for (group, identifier), members in joins.items():
        if set(members) != set(group):
            raise ValueError(f"operator_collective_participants_mismatch:{identifier}")
        if target_set is not None and not any(int(r) in target_set for r in group):
            continue
        key = tuple((rank, op.stage, physical_id(op))
                    for rank, op in sorted(members.items()))
        if key not in cache:
            result = cohort_operator_costs(
                case, dict(sorted(members.items())), recipes=recipes, primitives=primitives,
                replay_scope={rank: scopes[rank] for rank in members},
                input_ready_ms=input_ready_ms, evaluation=evaluation,
                stream_plans=stream_plans)
            result.update(id=f"cohort{len(cache)}", occurrences=0)
            for row in result["operators"]:
                row.update(cohort_id=result["id"], occurrences=0, total_ms=0)
                if target_set is None or int(row.get("replica", -1)) in target_set:
                    rows.append(row)
            cache[key] = result
        result = cache[key]
        result["occurrences"] += 1
        for row in result["operators"]:
            row["occurrences"] += 1
            row["total_ms"] += row["duration_ms"]

    for rank, items in expanded.items():
        if target_set is not None and int(rank) not in target_set:
            continue
        local = tuple(op for op in items if (rank, op.op_id) not in joint_nodes)
        rank_plans = (
            tuple(p for p in stream_plans if int(p.rank) == int(rank))
            if stream_plans else None
        )
        result = operator_costs(
            case, local, recipes=recipes, primitives=primitives,
            replay_scope=scopes[rank], input_ready_ms=input_ready_ms, replica=rank,
            evaluation=evaluation, stream_plans=rank_plans or None)
        rows.extend({"replica": rank, **row} for row in result["operators"])
    isolation_modes = {item[-1] for item in isolation}
    cohort_transport_obs = {
        f"r{row['replica']}:{row['operator']['op_id']}": row["transport_obligations"]
        for row in rows
        if isinstance(row.get("transport_obligations"), Mapping)
    }
    return {
        "schema": "mindie-sim.operators/1",
        **model_coverage(case.model),
        "boundary": "sum_of_isolated_device_programs",
        "replicas": list(graphs),
        "cross_dp_transport_isolation": (
            "mixed" if len(isolation_modes) > 1 else
            next(iter(isolation_modes), "per_replica")),
        # Dispatch and combine can select different scopes. A summary label alone
        # cannot establish comparable isolation when only one call is replaced.
        "transport_isolation_signature": sha256(
            json.dumps(sorted(isolation), separators=(",", ":")).encode()).hexdigest(),
        "operator_occurrences": sum(row["occurrences"] for row in rows),
        "operator_sum_ms": sum(row["total_ms"] for row in rows),
        "operators": rows,
        **({"transport_obligations": cohort_transport_obs} if cohort_transport_obs else {}),
        **({"collective_cohorts": [
            {key: value for key, value in result.items() if key != "operators"}
            for result in cache.values()],
            "sum_interpretation": "sum_of_replica_representative_completion_spans"}
           if cache else {}),
    }


def _band_plan_aux_service(plan) -> dict[str, float]:
    """Derive SDMA-flow engine ms-service for a ``BandCollectivePlan``."""
    from ..collectives.ports import sdma_flow_resource_name
    from ..collectives.protocol import _effective_hop_flow_cap

    aux: dict[str, float] = {}
    for group in plan.groups:
        lowered = group.lowered
        ns = str(getattr(lowered, "namespace", "") or "")
        for phase in lowered.phases:
            for transfer in phase.transfers:
                has_per_hop_caps = any(
                    hop.flow_cap_bytes_per_ms is not None for hop in transfer.hops
                )
                for hop in transfer.hops:
                    hop_cap = _effective_hop_flow_cap(transfer, hop, has_per_hop_caps)
                    if hop_cap is not None:
                        sdma_ms = transfer.wire_bytes / hop_cap
                        stx = sdma_flow_resource_name(hop.source, "tx", namespace=ns)
                        srx = sdma_flow_resource_name(hop.destination, "rx", namespace=ns)
                        aux[stx] = aux.get(stx, 0.0) + sdma_ms
                        aux[srx] = aux.get(srx, 0.0) + sdma_ms
    return aux


def _replay_scope(ops, declared):
    if declared is not None:
        return declared
    scopes = {dict(op.metadata)["graph_replay_scope"] for op in ops
              if "graph_replay_scope" in dict(op.metadata)}
    if len(scopes) > 1:
        raise ValueError("operator_replay_scopes_differ")
    return next(iter(scopes), "none")


def _normalize_rank_tuple(raw, *, field_name: str) -> tuple[int, ...] | None:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)):
        raise ModelingError(f"{field_name}_must_be_sequence")
    if not raw:
        return None
    ranks: list[int] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ModelingError(f"{field_name}_rank_invalid:{item!r}")
        ranks.append(int(item))
    return tuple(ranks)


def _resolve_collective_family(op, meta: Mapping) -> str:
    """Resolve canonical collective family, never collapsing ``all_to_all_v``/``hcclAlltoAllV``."""
    raw_family = str(meta.get("collective") or getattr(op, "family", "") or "").strip().lower()
    norm_family = _COLLECTIVE_FAMILY_ALIASES.get(raw_family, raw_family)
    abi_name = str(meta.get("implementation") or meta.get("upstream_abi") or "").strip().lower()
    builder_name = str(meta.get("bench_builder") or "").strip().lower()
    if abi_name in _ALLTOALLV_ABI_NAMES or builder_name in _ALLTOALLV_BUILDER_NAMES:
        return "alltoallv"
    return norm_family


def _explicit_communicator_ranks(op) -> tuple[int, ...] | None:
    """Extract ordered explicit physical ranks from rank-placement metadata keys."""
    meta = dict(getattr(op, "metadata", ()) or ())
    candidates = (
        _normalize_rank_tuple(meta.get("group_ranks"), field_name="group_ranks"),
        _normalize_rank_tuple(
            meta.get("ordered_rank_placement"), field_name="ordered_rank_placement",
        ),
        _normalize_rank_tuple(
            meta.get("explicit_group_ranks"), field_name="explicit_group_ranks",
        ),
    )
    resolved: tuple[int, ...] | None = None
    for cand in candidates:
        if cand is None:
            continue
        if resolved is not None and cand != resolved:
            raise ModelingError(f"explicit_communicator_ranks_conflict:{resolved}!={cand}")
        resolved = cand
    return resolved


def _require_nonneg_int(value, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ModelingError(f"{label}:{value!r}")
    return int(value)


def _resolve_alltoallv_elem_bytes(op, meta: Mapping) -> int:
    if str(meta.get("split_units") or "").strip().lower() == "bytes":
        return 1
    dtypes_map = meta.get("dtypes")
    map_dtype = (
        dtypes_map.get("input") or dtypes_map.get("payload")
        if isinstance(dtypes_map, Mapping) else None
    )
    raw_dtype = (
        meta.get("payload_dtype")
        or meta.get("input_dtype")
        or meta.get("dtype")
        or map_dtype
        or getattr(op, "dtype", None)
    )
    if not raw_dtype:
        raise ModelingError("alltoallv_dtype_required")
    try:
        elem_bytes = int(dtype_bytes(str(raw_dtype)))
    except (TypeError, ValueError) as exc:
        raise ModelingError(f"alltoallv_dtype_invalid:{raw_dtype!r}") from exc
    if elem_bytes <= 0:
        raise ModelingError(f"alltoallv_dtype_invalid:{raw_dtype!r}")
    return elem_bytes


def _decode_alltoallv_elem_matrix(raw_splits, meta: Mapping, comm_size: int) -> tuple[tuple[int, ...], ...]:
    if not isinstance(raw_splits, (list, tuple)) or len(raw_splits) != comm_size:
        raise ModelingError(f"alltoallv_split_sizes_shape_invalid:{comm_size}")
    if all(isinstance(row, (list, tuple)) for row in raw_splits):
        rows: list[tuple[int, ...]] = []
        for row in raw_splits:
            if len(row) != comm_size:
                raise ModelingError(f"alltoallv_split_sizes_shape_invalid:{comm_size}")
            rows.append(tuple(_require_nonneg_int(v, "alltoallv_split_size_invalid") for v in row))
        return tuple(rows)
    splits = tuple(_require_nonneg_int(v, "alltoallv_split_size_invalid") for v in raw_splits)
    op_attrs = meta.get("op_attrs")
    raw_style = meta.get("split_style")
    if raw_style is None and isinstance(op_attrs, Mapping):
        raw_style = op_attrs.get("split_style")
    if raw_style is None or str(raw_style).strip() == "":
        return tuple(tuple(splits[c] for c in range(comm_size)) for _ in range(comm_size))
    style = str(raw_style).strip().lower()
    if style in _SPLIT_STYLE_CIRCULANT:
        return tuple(
            tuple(splits[(c - r) % comm_size] for c in range(comm_size))
            for r in range(comm_size)
        )
    if style == "uniform":
        if len(set(splits)) > 1:
            raise ModelingError("alltoallv_uniform_split_sizes_mismatch")
        return tuple(tuple(splits[c] for c in range(comm_size)) for _ in range(comm_size))
    if style in _SPLIT_STYLE_PER_DEST:
        return tuple(tuple(splits[c] for c in range(comm_size)) for _ in range(comm_size))
    raise ModelingError(f"alltoallv_split_style_unsupported:{style}")


def _decode_alltoallv_splits(
    op, meta: Mapping, comm_size: int,
) -> tuple[dict[str, object], tuple[int, ...], tuple[tuple[int, ...], ...]]:
    """Decode ``split_sizes`` + dtype + ``split_style`` into off-diagonal ``peer_traffic`` & local copies."""
    if isinstance(comm_size, bool) or not isinstance(comm_size, int) or comm_size < 1:
        raise ModelingError(f"alltoallv_group_size_invalid:{comm_size}")
    raw_splits = meta.get("split_sizes")
    if raw_splits is None:
        raw_splits = meta.get("send_split_sizes")
    if raw_splits is None:
        raise ModelingError("alltoallv_split_sizes_required")
    elem_bytes = _resolve_alltoallv_elem_bytes(op, meta)
    elem_matrix = _decode_alltoallv_elem_matrix(raw_splits, meta, comm_size)
    local_copy_bytes = tuple(int(elem_matrix[r][r] * elem_bytes) for r in range(comm_size))
    offdiag_matrix = tuple(
        tuple(0 if r == c else int(elem_matrix[r][c] * elem_bytes) for c in range(comm_size))
        for r in range(comm_size)
    )
    peer_dict: dict[str, object] = {"kind": "matrix", "payload_bytes": offdiag_matrix}
    return peer_dict, local_copy_bytes, offdiag_matrix


def _resolve_alltoallv_comm_size(
    op, meta: Mapping, case, explicit_ranks: tuple[int, ...] | None,
) -> int:
    if explicit_ranks is not None:
        return len(explicit_ranks)
    raw_size = meta.get("comm_group_size")
    if isinstance(raw_size, int) and not isinstance(raw_size, bool) and raw_size >= 1:
        return int(raw_size)
    axis = str(meta.get("group_axis") or meta.get("comm_axis") or "").strip().lower()
    par = case.runtime.parallel
    if axis == "ep":
        return max(1, int(par.ep))
    if axis == "dp":
        return max(1, int(par.dp))
    if axis == "cp":
        return max(1, int(par.cp))
    return max(1, int(par.tp))


def _prepare_op_for_replay(
    op, *, case, explicit_override: tuple[int, ...] | None = None, decode_alltoallv: bool = True,
):
    """Canonicalize explicit communicator ranks and ``alltoallv`` split-decoded peer traffic."""
    meta = dict(getattr(op, "metadata", ()) or ())
    norm_family = _resolve_collective_family(op, meta)
    explicit_ranks = _explicit_communicator_ranks(op)
    is_collective = bool(
        norm_family in {"allreduce", "allgather", "reduce_scatter", "alltoall", "alltoallv"}
        or meta.get("collective")
        or meta.get("group_axis")
        or float(getattr(op, "link_bytes", 0.0) or 0.0) > 0.0
        or explicit_ranks is not None
    )
    changed = False
    if explicit_override is not None and is_collective:
        if explicit_ranks is not None and explicit_ranks != explicit_override:
            raise ModelingError(
                f"explicit_communicator_ranks_conflict:{explicit_ranks}!={explicit_override}"
            )
        explicit_ranks = explicit_override
        meta["explicit_group_ranks"] = explicit_override
        meta["group_ranks"] = explicit_override
        meta.setdefault("comm_group_size", len(explicit_override))
        changed = True
    if norm_family != "alltoallv":
        if not changed:
            return op
        return replace(op, metadata=tuple(sorted(meta.items())))

    new_family = "alltoallv"
    new_recipe = "alltoall" if str(op.recipe or "").strip().lower() in _ALLTOALLV_RECIPE_ALIASES else op.recipe
    new_link_bytes = op.link_bytes
    if meta.get("collective") != "alltoallv":
        meta["collective"] = "alltoallv"
        changed = True
    if op.family != new_family or op.recipe != new_recipe:
        changed = True
    if decode_alltoallv and "peer_traffic" not in meta:
        comm_size = _resolve_alltoallv_comm_size(op, meta, case, explicit_ranks)
        peer_dict, local_copy_bytes, offdiag_matrix = _decode_alltoallv_splits(op, meta, comm_size)
        meta["peer_traffic"] = peer_dict
        meta["local_copy_bytes"] = local_copy_bytes
        total_offdiag = sum(sum(row) for row in offdiag_matrix)
        max_send = max((sum(row) for row in offdiag_matrix), default=0)
        new_link_bytes = float(total_offdiag) / float(comm_size)
        if "api_bytes_per_rank" in meta:
            meta["api_bytes_per_rank"] = float(max_send)
        changed = True
    if not changed:
        return op
    return replace(
        op,
        family=new_family,
        recipe=new_recipe,
        link_bytes=new_link_bytes,
        metadata=tuple(sorted(meta.items())),
    )


def _validate_explicit_communicator_ranks(ranks: tuple[int, ...], machine) -> None:
    if len(set(ranks)) != len(ranks):
        raise ModelingError(f"explicit_communicator_duplicate_rank:{ranks}")
    valid_ranks = {int(die.rank) for die in machine.dies}
    missing = tuple(rk for rk in ranks if rk not in valid_ranks)
    if missing:
        raise ModelingError(
            f"explicit_communicator_rank_out_of_range:{missing}:available={len(valid_ranks)}"
        )


def _band_plan_ranks(plan) -> set[int]:
    ranks: set[int] = set()
    for group in plan.groups:
        ranks.update(int(rk) for rk in group.ranks)
        for phase in group.lowered.phases:
            for transfer in phase.transfers:
                ranks.add(int(transfer.source))
                ranks.add(int(transfer.destination))
                for hop in transfer.hops:
                    ranks.add(int(hop.source))
                    ranks.add(int(hop.destination))
    return ranks


def _extend_engine_for_band_plan(execution, plan) -> None:
    """Register any missing physical link and die-injection resources for ``plan``."""
    plan_ranks = _band_plan_ranks(plan)
    extra_resources = tuple(
        res for res in execution.topology.resources_for_ranks(plan_ranks)
        if res.name not in execution.engine.resources
    )
    if extra_resources:
        execution.engine.extend(extra_resources)
    plan.register_die_injection_resources(execution.engine)


def _is_link_resource_key(name: str) -> bool:
    return (
        name.startswith("link:")
        or ":link:" in name
        or name.startswith("ub_inj:")
        or ":ub_inj:" in name
        or name.startswith("sdma_flow:")
        or ":sdma_flow:" in name
    )


def _build_explicit_band_plan(
    execution, op, *, explicit_ranks: tuple[int, ...], link_volume: float,
):
    """Build a ``BandCollectivePlan`` on the exact requested ordered physical communicator."""
    from mindie_agent.sim.prediction.collectives.band_plan import (
        build_band_collective_plan,
        build_band_collective_plan_from_reshard,
    )
    from mindie_agent.sim.prediction.collectives.protocol import (
        SUPPORTED_COLLECTIVES,
        _candidate_bands,
        _infer_group_scope,
    )
    from mindie_agent.sim.prediction.collectives.topology import _declared_peer_traffic
    from mindie_agent.sim.schema.hardware_links import api_bytes_from_link_volume
    from mindie_agent.sim.schema.parallel import ReshardAction

    meta = dict(getattr(op, "metadata", ()) or ())
    norm_family = _resolve_collective_family(op, meta)
    if norm_family not in SUPPORTED_COLLECTIVES:
        return None
    plan_meta = {
        **meta,
        "collective": norm_family,
        "group_ranks": explicit_ranks,
        "comm_group_size": len(explicit_ranks),
    }
    raw_algo = meta.get("collective_algorithm")
    req_algo = str(raw_algo).strip() if raw_algo else None
    exp_mode = meta.get("expansion_mode")
    rail_id = meta.get("transport_rail_id")
    stack_id = str(meta.get("stack_id") or meta.get("collective_stack") or "default")
    if norm_family == "alltoallv" and "peer_traffic" not in plan_meta:
        peer_dict, local_copy_bytes, _ = _decode_alltoallv_splits(
            op, plan_meta, len(explicit_ranks),
        )
        plan_meta["peer_traffic"] = peer_dict
        plan_meta["local_copy_bytes"] = local_copy_bytes
    peer = (
        _declared_peer_traffic(plan_meta, len(explicit_ranks))
        if "peer_traffic" in plan_meta else None
    )
    if norm_family == "alltoallv" and peer is None:
        raise ModelingError("alltoallv_split_sizes_required")
    volume_by_rank = (
        {
            rk: float(sum(peer.payload(src_i, dst_i) for dst_i in range(len(explicit_ranks))))
            for src_i, rk in enumerate(explicit_ranks)
        }
        if (norm_family == "alltoallv" and peer is not None)
        else {rk: float(link_volume) for rk in explicit_ranks}
    )
    topology = execution.topology
    has_bands = bool(_candidate_bands(
        explicit_ranks, topology, _infer_group_scope(explicit_ranks, topology),
        rail_id=rail_id,
    ))
    if has_bands or exp_mode:
        return build_band_collective_plan(
            topology,
            norm_family,
            (explicit_ranks,),
            volume_by_rank,
            plan_meta,
            peer=peer,
            stack=stack_id,
            expansion_mode=exp_mode,
            dtype=getattr(op, "dtype", None) or None,
            rail_id=rail_id,
            collective_algorithm=req_algo,
        )
    src_stage = int(meta.get("source_stage", op.stage))
    axis = str(meta.get("group_axis") or meta.get("comm_axis") or "tp")
    api_bytes = api_bytes_from_link_volume(norm_family, len(explicit_ranks), link_volume, plan_meta)
    peer_matrix = ()
    if peer is not None:
        count = len(explicit_ranks)
        peer_matrix = tuple(
            tuple(int(round(peer.payload(r_i, c_i))) for c_i in range(count))
            for r_i in range(count)
        )
    action = ReshardAction(
        norm_family,
        axis,
        len(explicit_ranks),
        int(round(link_volume)),
        link_volume > 0.0 or bool(peer_matrix),
        "explicit_communicator",
        op_id=str(op.op_id),
        group_ranks=explicit_ranks,
        packed_bytes=int(round(api_bytes)) if api_bytes > 0.0 else None,
        peer_matrix_bytes=peer_matrix,
        transport_rail_id=rail_id,
    )
    return build_band_collective_plan_from_reshard(
        topology,
        action,
        replica=0,
        stage=src_stage,
        stack=stack_id,
        dtype=getattr(op, "dtype", None) or None,
        metadata=plan_meta,
        collective_algorithm=req_algo,
    )


def _rebind_explicit_communicator(
    execution, op, recipe, context, *, explicit_ranks: tuple[int, ...] | None,
):
    """Bind ``context`` and ``execution.engine`` to the exact requested physical communicator."""
    from mindie_agent.sim.prediction.collectives.band_plan import BandCollectivePlan
    from mindie_agent.sim.prediction.execution.streams import _CollectivePlanBinding

    cp_binding = getattr(context, "collective_plan", None)
    cp_plan = getattr(cp_binding, "plan", None) if cp_binding is not None else None
    meta = dict(getattr(op, "metadata", ()) or ())
    norm_family = _resolve_collective_family(op, meta)
    recipe_algo = getattr(recipe, "algorithm", None)
    if (
        explicit_ranks is None
        or len(explicit_ranks) < 2
        or (not context.native_work.get("link") and norm_family != "alltoallv")
        or context.joint_native_service is not None
        or recipe_algo is not None
    ):
        return context, cp_plan
    req_algo = str(meta.get("collective_algorithm") or "").strip().lower()
    if isinstance(cp_plan, BandCollectivePlan):
        plan_groups = tuple(group.ranks for group in cp_plan.groups)
        plan_algo = str(cp_plan.groups[0].lowered.band.algorithm).strip().lower() if cp_plan.groups else ""
        if (
            plan_groups == (explicit_ranks,)
            and cp_plan.family == norm_family
            and (not req_algo or plan_algo == req_algo)
            and set(cp_plan.accounting().wire_by_resource).issubset(execution.engine.resources)
        ):
            return context, cp_plan
    explicit_plan = _build_explicit_band_plan(
        execution, op, explicit_ranks=explicit_ranks,
        link_volume=float(context.native_work.get("link", 0.0)),
    )
    if explicit_plan is None:
        return context, cp_plan
    _extend_engine_for_band_plan(execution, explicit_plan)
    old_link_keys = (
        set(cp_plan.accounting().wire_by_resource)
        if hasattr(cp_plan, "accounting") else set()
    )
    old_link_keys.update(k for k in context.work if _is_link_resource_key(str(k)))
    explicit_acc = explicit_plan.accounting()
    new_work = {k: v for k, v in context.work.items() if k not in old_link_keys}
    new_work.update(explicit_acc.wire_by_resource)
    new_frames = {
        k: v for k, v in dict(context.transaction_frames).items()
        if k not in old_link_keys
    }
    new_frames.update(explicit_acc.transaction_frames)
    rebound = replace(
        context,
        work=new_work,
        setup_ms=float(explicit_acc.setup_ms),
        transaction_frames=new_frames,
        collective_plan=_CollectivePlanBinding("ring", plan=explicit_plan),
    )
    return rebound, explicit_plan


def _publish_row_transport_receipt(
    execution, op, *, replica: int, cp_plan, comm_accounting,
) -> tuple[dict[str, object] | None, list[list[int]] | None]:
    """Publish the single canonical evaluated transport receipt for one isolated row."""
    from mindie_agent.sim.prediction.collectives.band_plan import BandCollectivePlan

    src_stage = int(dict(getattr(op, "metadata", ()) or ()).get("source_stage", op.stage))
    if isinstance(cp_plan, BandCollectivePlan):
        receipt = cp_plan.evaluated_transport_receipt(
            op_id=str(op.op_id),
            replica=int(replica),
            stage=src_stage,
            family=str(op.family),
        )
        ordered_groups = [list(group.ranks) for group in cp_plan.groups]
        return receipt, ordered_groups
    if comm_accounting is None:
        return None, None
    from mindie_agent.sim.prediction.frontend.ports import project_directed_transport_obligations

    dies = execution.stage_dies.get((int(replica), src_stage), ())
    first_rank = int(dies[0].rank) if dies else 0
    try:
        projected = project_directed_transport_obligations(
            (op,), topology=execution.topology, replica=int(replica),
            source_rank=first_rank,
        )
    except (ModelingError, ValueError):
        return None, None
    entry = projected.get(op.op_id)
    if not isinstance(entry, Mapping):
        return None, None
    receipt = entry.get("receipt")
    if not isinstance(receipt, Mapping):
        return None, None
    proj_plan = entry.get("plan")
    ordered_groups = (
        [list(group.ranks) for group in proj_plan.groups]
        if isinstance(proj_plan, BandCollectivePlan) else None
    )
    return dict(receipt), ordered_groups


def _evaluate_isolated_group(
    execution, op, *, replica: int, replay_scope: str, input_ready_ms: float,
    identity: str, count: int, compute_warm: bool = False,
):
    from mindie_agent.sim.prediction.program import NativeProgram

    op, recipe = execution.prepare(op, replica)
    if requires_collective_cohort(
        execution.case, op, recipe, topology=execution.topology, replica=replica,
    ):
        raise ValueError("operator_collective_requires_complete_cohort:use_graph_costs")
    explicit_ranks = _explicit_communicator_ranks(op)
    if explicit_ranks is not None:
        _validate_explicit_communicator_ranks(explicit_ranks, execution.case.machine)
    op_meta = dict(getattr(op, "metadata", ()) or ())
    eval_op = (
        replace(op, metadata=tuple(sorted({**op_meta, "group_ranks": explicit_ranks}.items())))
        if explicit_ranks is not None and "group_ranks" not in op_meta
        else op
    )
    if (
        explicit_ranks is not None
        and _resolve_collective_family(op, op_meta) == "alltoallv"
        and "peer_traffic" in op_meta
    ):
        from mindie_agent.sim.prediction.collectives.topology import _declared_peer_traffic

        peer = _declared_peer_traffic(op_meta, len(explicit_ranks))
        all_vols = [
            float(sum(peer.payload(src_i, dst_i) for dst_i in range(len(explicit_ranks))))
            for src_i in range(len(explicit_ranks))
        ]
        if len(set(all_vols)) == 1:
            eval_op = replace(eval_op, link_bytes=all_vols[0])
        elif len(set(all_vols)) > 1:
            ctx_meta = {k: v for k, v in dict(eval_op.metadata).items() if k != "peer_traffic"}
            ctx_meta["collective"] = "alltoall"
            eval_op = replace(
                eval_op,
                family="alltoall",
                link_bytes=max(all_vols),
                metadata=tuple(sorted(ctx_meta.items())),
            )
    context = execution._context(eval_op, replica, replay_scope, recipe=recipe)
    context, cp_plan = _rebind_explicit_communicator(
        execution, op, recipe, context, explicit_ranks=explicit_ranks,
    )
    engine = execution.engine
    l2_view = getattr(engine, "admission_memory_view", None)
    l2_fp_fn = getattr(l2_view, "residency_fingerprint", None)
    l2_before = str(l2_fp_fn()) if callable(l2_fp_fn) else ""
    ready = engine.submit("input_ready", release=input_ready_ms)
    program = execution.lower_program(context, recipe)
    cp_binding = getattr(context, "collective_plan", None)
    if (cp_plan is not None
            and hasattr(cp_plan, "lower_with_local_work")
            and getattr(recipe, "algorithm", None) is None
            and getattr(cp_binding, "algorithm", None) != "direct_mesh"
            and context.joint_native_service is None):
        program = cp_plan.lower_with_local_work(context, program)
    program = execution._apply_stream_owners_program(context, program)
    if isinstance(program, NativeProgram):
        rank_index = execution.participant_rank_index(replica, op.stage)
        complete = execution.start_native_participant_with_handles(
            program, "operator", ready, rank_index=rank_index,
            resource_names=execution.native_resource_names(
                context, program, rank=rank_index, replica=replica),
            transport=execution.native_transport(op, replica))[0]
    else:
        complete = program.start(engine, "operator", ready)
    engine.advance(horizon=input_ready_ms)
    early_service = {k: v for k, v in engine.serviced.items() if v and "stream_quota@" not in k}
    engine.advance(until=(complete,))
    duration = complete.time - input_ready_ms
    hw_serviced = {k: v for k, v in engine.serviced.items() if "stream_quota@" not in k}
    l2_after = str(l2_fp_fn()) if callable(l2_fp_fn) else ""
    from mindie_agent.sim.prediction.collectives.band_plan import BandCollectivePlan

    has_band_plan = (
        isinstance(cp_plan, BandCollectivePlan)
        and context.joint_native_service is None
        and not isinstance(program, NativeProgram)
        and (bool(context.native_work.get("link")) or cp_plan.family == "alltoallv")
    )
    if has_band_plan:
        comm_accounting = cp_plan.accounting()
    elif context.native_work.get("link"):
        comm_accounting = execution.topology.accounting(
            op, replica, volume=context.native_work["link"],
            transport=execution.transport_options_for(op, replica, replay_scope),
            recipe=recipe)
    else:
        comm_accounting = None
    row_context = (
        replace(context, work=dict(comm_accounting.wire_by_resource))
        if (comm_accounting is not None
            and getattr(recipe, "algorithm", None) == "oneshot"
            and context.joint_native_service is None)
        else context
    )
    receipt, ordered_groups = _publish_row_transport_receipt(
        execution,
        op,
        replica=replica,
        cp_plan=cp_plan if has_band_plan else None,
        comm_accounting=comm_accounting,
    )
    local_copy_bytes = op_meta.get("local_copy_bytes")
    row = {
        **_cost_row(
            execution, op, recipe, row_context, identity=identity,
            count=count, duration=duration,
            input_ready_ms=input_ready_ms, serviced=hw_serviced,
            early_service=early_service),
        **({"communication": _communication_description(comm_accounting, recipe)}
           if comm_accounting is not None else {}),
        **({
            "transport_obligations": receipt,
            "transport_bound_ms": float(receipt["bound_ms"]),
            **({"evaluated_group_ranks": ordered_groups} if ordered_groups else {}),
        } if receipt is not None else {}),
        **({
            "local_copy_bytes": [int(v) for v in local_copy_bytes],
        } if isinstance(local_copy_bytes, (list, tuple)) else {}),
    }
    if compute_warm and l2_after != l2_before and not isinstance(program, NativeProgram):
        from mindie_agent.sim.prediction.runtime.l2_residency import AdmissionMemoryView
        if isinstance(l2_view, AdmissionMemoryView):
            warm_duration = _probe_warm_entry_duration(execution, program, input_ready_ms)
            if warm_duration + _WARM_DURATION_EPS_MS < duration:
                row["warm_duration_ms"] = warm_duration
    return row


def operator_costs(case, ops, *, recipes=None, primitives=None, replay_scope=None,
                    input_ready_ms=0, replica=0, evaluation=None, stream_plans=None,
                    _compute_warm: bool = False, target_replicas=None,
                    explicit_group_ranks: Sequence[int] | None = None):
    """[Cohesive-Pipeline] Price local operators or complete replica->operators cohort mappings."""
    if input_ready_ms < 0 or not math.isfinite(input_ready_ms):
        raise ValueError("operator_input_ready_time_must_be_finite_and_nonnegative")
    from mindie_agent.sim.prediction.evaluation import EvaluationContext, context_for
    case = consume_target_declaration(parse_case(case), ops)
    explicit_override = _normalize_rank_tuple(
        explicit_group_ranks, field_name="explicit_group_ranks",
    )
    if explicit_override is not None:
        _validate_explicit_communicator_ranks(explicit_override, case.machine)
    ctx = (context_for(case, evaluation, recipes) if evaluation is not None
           else EvaluationContext.create(case, recipes, primitives))
    recipes = recipes or ctx.bindings.recipes
    from mindie_agent.sim.prediction.network.unmodeled_gate import assert_timing_supported
    if isinstance(ops, Mapping):
        norm_ops = {}
        for rep_id, items in ops.items():
            pre_items = tuple(
                _prepare_op_for_replay(
                    item,
                    case=case,
                    explicit_override=explicit_override,
                    decode_alltoallv=not bool(dict(item.metadata).get("reverse_of_collective")),
                )
                for item in tuple(items)
            )
            prepared_items = tuple(
                _prepare_op_for_replay(
                    item,
                    case=case,
                    explicit_override=explicit_override,
                    decode_alltoallv=not bool(dict(item.metadata).get("reverse_of_collective")),
                )
                for item in recipes.expand(pre_items)
            )
            assert_timing_supported(case, prepared_items, entry="operator_costs")
            norm_ops[rep_id] = prepared_items
        from mindie_agent.sim.prediction.network.exposed_breakdown import unavailable_breakdown
        result = _cohort_costs(
            case, norm_ops, recipes, primitives, replay_scope, input_ready_ms,
            evaluation=ctx, stream_plans=stream_plans,
            target_replicas=target_replicas)
        result.update(unavailable_breakdown(
            "operator_only", boundary="operator_sum"))
        return result
    pre_ops = tuple(
        _prepare_op_for_replay(
            op,
            case=case,
            explicit_override=explicit_override,
            decode_alltoallv=not bool(dict(op.metadata).get("reverse_of_collective")),
        )
        for op in tuple(ops)
    )
    ops = tuple(
        _prepare_op_for_replay(
            op,
            case=case,
            explicit_override=explicit_override,
            decode_alltoallv=not bool(dict(op.metadata).get("reverse_of_collective")),
        )
        for op in recipes.expand(pre_ops)
    )
    # Refuse to fabricate an isolated operator duration for a core hole. This
    # precedes the barrier-family skip below.
    assert_timing_supported(case, ops, entry="operator_costs")
    unbound_inverse = any(dict(op.metadata).get("reverse_of_collective")
                          and "peer_traffic" not in dict(op.metadata) for op in ops)
    if unbound_inverse and case.runtime.parallel.ep_spans_dp:
        raise ValueError("inverse_traffic_requires_complete_dispatch_cohort:pass_replica_mapping")
    if unbound_inverse:
        ops = bind_cohort_traffic(case, {replica: ops})[replica]
        ops = tuple(
            _prepare_op_for_replay(
                op, case=case, explicit_override=explicit_override, decode_alltoallv=True,
            )
            for op in ops
        )
    replay_scope = _replay_scope(ops, replay_scope)
    groups = {}
    for op in ops:
        if op.family == "barrier":
            continue
        stream_key = (op.stream or "main") if stream_plans else ""
        key = op.stage, physical_signature(op), stream_key
        if key not in groups:
            groups[key] = {"op": op, "count": 0}
        groups[key]["count"] += 1
    rows = []
    isolated_cache = getattr(ctx, "isolated_results", None)
    execution = None
    stream_owners_lookup = {}
    if stream_plans:
        from mindie_agent.sim.prediction.streams import (
            bind_stream_owners,
            validate_stream_plan_ranks,
        )
        plans_seq = validate_stream_plan_ranks(stream_plans, {int(replica)})
        stream_plans = plans_seq
        for plan in plans_seq:
            for profile in ctx.bindings.stage_profiles:
                if profile.replica == int(replica):
                    bound = bind_stream_owners(plan, profile.datapath)
                    for sid, owners in bound.items():
                        stream_owners_lookup[(int(replica), profile.stage, sid)] = owners
    try:
        for group in groups.values():
            op = group["op"]
            signature = physical_signature(op)
            identity = physical_id(op)
            profile_key = ctx.bindings.profile_key(replica, op.stage)
            op_owners = stream_owners_lookup.get((int(replica), int(op.stage), op.stream or "main"))
            explicit_ranks = _explicit_communicator_ranks(op)
            link_scope = (
                (int(replica), explicit_ranks)
                if (float(getattr(op, "link_bytes", 0.0) or 0.0) > 0.0
                    or dict(op.metadata).get("group_axis")
                    or explicit_ranks is not None)
                else ()
            )
            cache_key = (profile_key, int(op.stage), signature, replay_scope,
                         float(input_ready_ms), op_owners, link_scope, bool(_compute_warm))
            if isolated_cache is not None:
                entry = isolated_cache.get(cache_key)
                if entry is not None:
                    if isinstance(entry, tuple) and len(entry) == 2:
                        cached_row, meta_diff = entry
                    else:
                        cached_row, meta_diff = entry, None
                    rows.append(_cached_operator_row(
                        cached_row, op, identity, replica, int(group["count"]),
                        meta_diff=meta_diff))
                    continue
            from mindie_agent.sim.prediction.network.cost import CostLedger
            if execution is None:
                execution = Execution(
                    case, ctx.cost, recipes=recipes,
                    bindings=ctx.bindings, ledger=CostLedger(),
                    isolated_replica=int(replica), evaluation=ctx,
                    stream_plans=stream_plans)
                execution._compact_step = not execution.legacy_diagnostics
            else:
                execution.reset_engine()
            execution.engine._compact_step = execution._compact_step
            row = _evaluate_isolated_group(
                execution, op, replica=replica, replay_scope=replay_scope,
                input_ready_ms=input_ready_ms, identity=identity, count=group["count"],
                compute_warm=bool(_compute_warm),
            )
            rows.append(row)
            if isolated_cache is not None:
                prep_meta = dict((row.get("operator") or {}).get("metadata") or ())
                meta_diff = _prepared_meta_diff(dict(op.metadata), prep_meta)
                isolated_cache.put(
                    cache_key,
                    (_remap_replica_scopes(dict(row), int(replica), 0), meta_diff))
    finally:
        if execution is not None and hasattr(execution.engine, "close"):
            execution.engine.close()
    from mindie_agent.sim.prediction.network.exposed_breakdown import unavailable_breakdown
    transport_obs = {
        str(row["operator"]["op_id"]): row["transport_obligations"]
        for row in rows
        if isinstance(row.get("transport_obligations"), Mapping)
    }
    return {
        "schema": "mindie-sim.operators/1",
        **model_coverage(case.model),
        "boundary": "sum_of_isolated_device_programs",
        "operator_occurrences": sum(row["occurrences"] for row in rows),
        "operator_sum_ms": sum(row["total_ms"] for row in rows),
        "operators": rows,
        **({"transport_obligations": transport_obs} if transport_obs else {}),
        **unavailable_breakdown("operator_only", boundary="operator_sum"),
    }
