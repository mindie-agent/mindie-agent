# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Proof of target exclusion from retained physical operations.

[Role] Intersect two sealed executions, remove the full change set and price
  only identical, observable work with independent SKU rate ceilings.
[Invariants] No measured quantile, issued delay, residency hit rate, guessed
  dependence or serialization of parallel ranks can establish a lower bound.
[Timeouts & Locks] One pass over recorded service, plus a sparse DAG and LP.
[Side-Effect Policy] Read-only. Never changes or runs a proposed plan.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from math import floor
from types import MappingProxyType

from mindie_agent.sim.hub.hardware_env import sku_capacity_contracts
from mindie_agent.sim.ir.bindings import (
    ModelingError,
    OccurrenceKey,
    ResolvedHardwareEnv,
    ResourceKey,
)
from mindie_agent.sim.ir.ceiling_ir import DagEdge, DualBoundCertificate, EventDagSpec
from mindie_agent.sim.ir.decision_contracts import CapacityCut, DecisionLimit, RetainedWorkProof
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.runtime.execution_trace import RecordedLeaf
from mindie_agent.sim.schema.step import NS_PER_SECOND

from .contracts import (
    ModelingExecution,
    ResourceChoiceProgram,
    same_placement_allocation,
    same_replay_workload,
)
from .linear_program import check_bound_certificate, solve_checked_critical_path, solve_farkas_dual


@dataclass(frozen=True, slots=True)
class BoundInputs:
    execution: ModelingExecution
    plan: PhysicalKernelPlan
    ops: Mapping[OccurrenceKey, PhysicalKernelOp]
    leaves: Mapping[OccurrenceKey, RecordedLeaf]
    work: Mapping[OccurrenceKey, Mapping[str, int]]


def _declared_rows(leaf: RecordedLeaf) -> dict[str, int]:
    """Retain only dimensional work with explicit units at the lowering boundary."""
    work = leaf.program.total_work
    rows: Counter[str] = Counter({
        "mte1": floor(work.mte1_bytes), "mte2_aic": floor(work.mte2_aic_bytes),
        "mte2_aiv": floor(work.mte2_aiv_bytes), "mte3": floor(work.mte3_bytes),
        "fixpipe": floor(work.fixpipe_bytes), "vector": floor(work.total_aiv_ops),
    })
    for term in work.extended:
        if term.pipe.startswith(("reg_", "pipe_", "ub_")):
            rows[term.pipe] += floor(term.amount)
    for dtype, amount in work.aic_flops:
        name = f"cube.{dtype}"
        rows[name] += floor(amount)
    # Cache hits and replacement are schedule-dependent. A bypass explicitly
    # attached to the retained program cannot be discharged by a later L2 hit.
    bypass = sum(
        min(access.logical_bytes, floor(access.dram_service_bytes)) * repeat
        for stage, repeat in leaf.program.stage_runs() for access in stage.hbm_accesses
        if access.l2_bypass and access.die == leaf.program.occurrence_key[2]
        and access.direction == "read"
    )
    rows["hbm"] = min(bypass, leaf.dram_read_bytes)
    return rows


def _work(
    execution: ModelingExecution, leaves: Mapping[OccurrenceKey, RecordedLeaf], *, fixed_issued: bool = False,
) -> dict[OccurrenceKey, Mapping[str, int]]:
    # Strip the die prefix once per registered row, keeping rank ownership exact.
    ranks = {str(key[2]): key[2] for key in leaves}
    local: defaultdict[int, dict[str, str]] = defaultdict(dict)
    for row in execution.trace.resources:
        parts = row.name.split(":", 2)
        if len(parts) == 3 and parts[0] == "die" and parts[1] in ranks:
            local[ranks[parts[1]]][row.name] = parts[2]
    delivered: defaultdict[OccurrenceKey, Counter[str]] = defaultdict(Counter)
    for task in execution.tasks:
        if not task.demand or not task.occurrence.present:
            continue
        key = task.occurrence.value
        pipes = local[key[2]]
        totals = delivered[key]
        for name, amount in task.demand:
            if amount > 0 and name in pipes:
                # Normalized cube and HBM rows are times. Use their presence
                # only. Their units of work come from the typed program.
                pipe = pipes[name]
                if pipe in {"cube", "hbm_read", "hbm_write", "hbm"}:
                    totals[pipe] = 1
                else:
                    totals[pipe] += floor(amount)
    result: dict[OccurrenceKey, Mapping[str, int]] = {}
    for key, leaf in leaves.items():
        if not leaf.start_ns < leaf.end_ns <= execution.trace.span_ns:
            continue
        issued = delivered[key]
        matched: dict[str, int] = {}
        for pipe, amount in _declared_rows(leaf).items():
            if amount <= 0:
                continue
            if pipe.startswith("cube."):
                if issued["cube"]:
                    matched[pipe] = amount
            elif pipe == "hbm":
                if issued["hbm_read"] or issued["hbm"]:
                    matched[pipe] = amount
            elif issued[pipe]:
                matched[pipe] = min(amount, issued[pipe])
        if fixed_issued:
            # A direction requires its own settled byte witness. Never
            # interpret mixed row service or a turnaround penalty as bytes.
            matched.pop("hbm", 0)
            if issued["hbm_read"] and leaf.dram_read_bytes:
                matched["hbm_read"] = leaf.dram_read_bytes
            if issued["hbm_write"] and leaf.dram_write_bytes:
                matched["hbm_write"] = leaf.dram_write_bytes
            if issued["hbm"]:
                matched["hbm"] = max(leaf.dram_read_bytes, leaf.dram_write_bytes)
        result[key] = MappingProxyType(matched)
    return result


def bound_inputs(execution: ModelingExecution, plan: PhysicalKernelPlan) -> BoundInputs:
    trace = execution.trace
    if (trace.physical_plan_sha256 != plan.physical_plan_sha256 or not trace.origin_receipt_sha256
            or not trace.hardware_env.present or trace.hardware_env.value != plan.hardware_env
            or not plan.execution_envelope.present
            or plan.execution_envelope.value.primitive_supply.primitive_table_sha256 != trace.primitive_table_sha256):
        raise ModelingError("decision_plan_execution_mismatch")
    ops = {op.occurrence_key: op for _, group in plan.kernels_by_rank for op in group}
    leaves = {leaf.program.occurrence_key: leaf for leaf in trace.leaves}
    if len(leaves) != len(trace.leaves) or not leaves.keys() <= ops.keys():
        raise ModelingError("decision_invalid_leaf_binding")
    return BoundInputs(execution, plan, MappingProxyType(ops), MappingProxyType(leaves),
                       MappingProxyType(_work(execution, leaves)))


def validate_comparable(original: PhysicalKernelPlan, trial: PhysicalKernelPlan) -> None:
    if not original.execution_envelope.present or not trial.execution_envelope.present:
        raise ModelingError("decision_trial_environment_mismatch")
    first, second = original.execution_envelope.value, trial.execution_envelope.value
    if (original.hardware_env != trial.hardware_env
            or not same_placement_allocation(first.placement_physics, second.placement_physics)
            or original.stack_id != trial.stack_id or first.provenance_tier != second.provenance_tier
            or first.replay_scope != second.replay_scope
            or first.admission_mode != second.admission_mode
            or first.primitive_supply.primitive_table_sha256 != second.primitive_supply.primitive_table_sha256):
        raise ModelingError("decision_trial_environment_mismatch")

    if not same_replay_workload(original, trial):
        raise ModelingError("decision_trial_workload_mismatch")


@dataclass(frozen=True, slots=True)
class _Capacity:
    rate: float
    evidence: str
    unit_ns: Fraction

    def time_ns(self, amount: int) -> int:
        return amount * self.unit_ns.numerator // self.unit_ns.denominator


def _capacities(hw: ResolvedHardwareEnv) -> dict[str, _Capacity]:
    """An empirical overlay may invalidate a SKU ceiling, never create one."""
    return {
        cap.pipe.value: _Capacity(
            cap.physical_upper_rate, cap.upper_evidence_ref,
            Fraction(NS_PER_SECOND) / Fraction(str(cap.physical_upper_rate)),
        )
        for cap in sku_capacity_contracts(hw)
    }


def fixed_issued_cuts(execution: ModelingExecution) -> dict[str, CapacityCut]:
    """Certified work for this recorded run only, including its settled DRAM traffic.

    Do not transfer these costs to a candidate. A modified schedule can
    remove misses, change traffic or eliminate arithmetic. The retained-work
    proof below has a separate, stricter set of obligations.
    """
    trace = execution.trace
    if not trace.hardware_env.present or not trace.origin_receipt_sha256 or not trace.physical_plan_sha256:
        return {}
    leaves = {leaf.program.occurrence_key: leaf for leaf in trace.leaves}
    if len(leaves) != len(trace.leaves):
        raise ModelingError("decision_invalid_leaf_binding")
    caps = _capacities(trace.hardware_env.value)
    totals: Counter[tuple[int, str]] = Counter()
    for key, work in _work(execution, leaves, fixed_issued=True).items():
        for pipe, amount in work.items():
            totals[key[2], pipe] += amount
    results: dict[str, CapacityCut] = {}
    for (die, pipe), amount in sorted(totals.items()):
        capacity = "hbm" if pipe in {"hbm_read", "hbm_write"} else pipe
        if not amount or capacity not in caps:
            continue
        cap = caps[capacity]
        # Precision-specific Cube rows share one Engine resource. Use the
        # strongest individual cut, without assuming the modes serialize.
        name = f"die:{die}:" + ("cube" if pipe.startswith("cube.") else pipe)
        duration = cap.time_ns(amount)
        if name not in results or duration > results[name].lower_ns:
            results[name] = CapacityCut(die, ResourceKey(pipe), amount, cap.rate, cap.evidence, duration)
    return results


def _unchanged(first: BoundInputs, second: BoundInputs, key: OccurrenceKey) -> bool:
    """Stream/capture can change. Work, inputs, ABI and producer edges must match."""
    old = first.ops[key]
    new = second.ops.get(key)
    if new is None or key not in first.leaves or key not in second.leaves:
        return False
    before, after = first.leaves[key].program, second.leaves[key].program
    return (
        old.source_logical_ids == new.source_logical_ids and old.family == new.family
        and old.abi_binding == new.abi_binding and old.spec == new.spec and old.semantics == new.semantics
        and old.inputs == new.inputs and old.outputs == new.outputs
        and old.input_ports == new.input_ports and old.output_ports == new.output_ports
        and old.data_deps == new.data_deps and old.control_deps == new.control_deps
        and before.implementation_id == after.implementation_id and before.total_work == after.total_work
    )


def _retained_dag(
    original: BoundInputs, trial: BoundInputs, keys: tuple[OccurrenceKey, ...], quanta: tuple[int, ...],
) -> EventDagSpec:
    """Keep common data dependencies only, excluding launch order and joins on shared resources."""
    index = {(key[0], key[3]): i for i, key in enumerate(keys)}
    if len(index) != len(keys):
        raise ModelingError("decision_ambiguous_dependency")
    edges: list[DagEdge] = []
    for dst, key in enumerate(keys):
        for producer in original.ops[key].data_deps:
            src = index.get((key[0], producer))
            if src is not None and all(
                run.leaves[keys[src]].end_ns <= run.leaves[key].start_ns for run in (original, trial)
            ):
                edges.append(DagEdge(src, dst, 0))
    return EventDagSpec(quanta, tuple(edges))


def retained_bound(
    original: BoundInputs, trial: BoundInputs, affected: frozenset[OccurrenceKey], *, screen_only: bool = False,
) -> tuple[Slot[RetainedWorkProof], tuple[DecisionLimit, ...]]:
    """Relax the entire modified region to zero work and delete its incident edges."""
    if screen_only and original is not trial:
        raise ModelingError("decision_screen_cannot_consume_trial")
    if original is not trial:
        validate_comparable(original.plan, trial.plan)
    keys = tuple(key for key in original.ops if key not in affected)
    if not keys:
        return EMPTY_SLOT, (DecisionLimit.NO_RETAINED_WORK,)
    if any(key not in original.leaves or (original is not trial and not _unchanged(original, trial, key)) for key in keys):
        return EMPTY_SLOT, (DecisionLimit.CHANGED_OUTSIDE_REGION,)

    base_caps = _capacities(original.plan.hardware_env)
    trial_caps = base_caps if original is trial else _capacities(trial.plan.hardware_env)
    caps = {pipe: cap for pipe, cap in base_caps.items() if trial_caps.get(pipe) == cap}
    totals: Counter[tuple[int, str]] = Counter()
    quanta: list[int] = []
    for key in keys:
        quantum = 0
        if key in original.work and key in trial.work:
            for pipe, work in original.work[key].items():
                if pipe not in trial.work[key] or pipe not in caps:
                    continue
                amount = min(work, trial.work[key][pipe])
                if amount:
                    totals[key[2], pipe] += amount
                    quantum = max(quantum, caps[pipe].time_ns(amount))
        if any(quantum > run.leaves[key].end_ns - run.leaves[key].start_ns for run in (original, trial)):
            return EMPTY_SLOT, (DecisionLimit.INCONSISTENT_CAPACITY,)
        quanta.append(quantum)
    rows = tuple(
        CapacityCut(die, ResourceKey(pipe), amount, caps[pipe].rate, caps[pipe].evidence, caps[pipe].time_ns(amount))
        for (die, pipe), amount in sorted(totals.items())
    )
    if not any(row.lower_ns for row in rows):
        return EMPTY_SLOT, (DecisionLimit.NO_HARD_CAPACITY,)
    dag = _retained_dag(original, trial, keys, tuple(quanta))
    program = ResourceChoiceProgram(len(rows), tuple(row.lower_ns for row in rows), ())
    farkas, _ = solve_farkas_dual(program)
    path, sink, path_ns = solve_checked_critical_path(dag)
    lower = max(farkas.lower_bound_ns, path_ns)
    cert = DualBoundCertificate(farkas, path, sink, lower)
    if not check_bound_certificate(program, dag, cert):
        raise ModelingError("decision_invalid_retained_certificate")
    if lower > min(original.execution.trace.span_ns, trial.execution.trace.span_ns):
        return EMPTY_SLOT, (DecisionLimit.INCONSISTENT_CAPACITY,)
    witness = tuple(keys[dag.edges[index].src] for index in path) + (keys[sink],)
    return Slot.of(RetainedWorkProof(
        original.execution.trace.physical_plan_sha256,
        EMPTY_SLOT if screen_only else Slot.of(trial.execution.trace.physical_plan_sha256),
        len(keys), rows, witness, path_ns, cert,
    )), ()
