# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""A conditional time lower bound for a retained physical Engine program.

[Role] Relax every grant to solo service and every modified leaf to zero.
[Invariants] Keep only local event causality, data/control edges and explicit
  same-stream order shared by the two verified plans. Remove waits, release
  offsets, shared native cohort work, all L2 traffic and avoidable DRAM.
[Timeouts & Locks] Linear passes over the two topologically sorted traces.
[Side-Effect Policy] Pure. No schedule is run or mutated.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from math import ceil, floor

from mindie_agent.sim.ir.bindings import OccurrenceKey
from mindie_agent.sim.ir.ceiling_ir import DagEdge, EventDagSpec
from mindie_agent.sim.ir.decision_contracts import FixedEnvironmentProof
from mindie_agent.sim.ir.leaf_program import LeafStageSpec, StageRole
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.runtime import HbmBusSpec, Resource
from mindie_agent.sim.prediction.runtime.execution_trace import RecordedTask
from mindie_agent.sim.prediction.runtime.host_submission import kernel_minimum_ms
from mindie_agent.sim.schema.step import NS_PER_MS

from .attribution import directional_ms, physical_pipe
from .decision_bounds import BoundInputs
from .linear_program import solve_checked_critical_path

_EXCLUDED = frozenset({
    "hbm", "hbm_read", "hbm_write", "l2", "stars", "stars_issue", "host", "host_dispatch",
    "framework_dispatch", "host_rc", "pcie_rc", "host_solo", "h2d_dma", "d2h_dma",
})


def _required_read_bytes(inputs: BoundInputs, key: OccurrenceKey, explicit_allocations: set[str]) -> int:
    """Count bypassed reads and private external weights from a cold admission.

    The evaluator namespaces an anonymous external weight by its physical
    operator and port. Its first fill has no producer and cannot be served by
    another activation. Explicitly addressed aliases disqualify that proof.
    """
    op = inputs.ops[key]
    replica, stage, die, op_id = key
    ports = {
        p.port_name: p.physical_bytes
        for p in op.input_ports if p.port_name in {"weight", "weights"} and not p.producer_op_id
        and not p.onchip_ub_resident and f"weight:{replica}:{stage}:{op_id}:{p.port_name}" not in explicit_allocations
    }
    reads: defaultdict[str, int] = defaultdict(int)
    bypass = 0
    for block, count in inputs.leaves[key].program.stage_runs():
        for access in block.hbm_accesses:
            if access.direction != "read" or access.die != die:
                continue
            amount = min(access.logical_bytes, floor(access.dram_service_bytes)) * count
            if access.l2_bypass:
                bypass += amount
            elif access.operand_port.present and not access.access_identity.present:
                port = access.operand_port.value.value
                if port in ports:
                    reads[port] += amount
    return bypass + sum(min(ports[port], amount) for port, amount in reads.items())


@dataclass(slots=True)
class _LocalCost:
    solo_ns: int = 0
    with_reads_ns: int = 0
    issue_ns: int = 0
    read_bytes: float = 0
    slowest_bytes_per_ms: float = float("inf")


def _service(
    cost: _LocalCost, task: RecordedTask, resources: Mapping[str, Resource], buses: Mapping[str, HbmBusSpec],
) -> tuple[int, int]:
    """One atomic event may overlap its latency and all of its physical rows."""
    solo = 0
    if isinstance(task.origin, LeafStageSpec) and task.origin.stage_role is not StageRole.RANK_READY_SKEW:
        solo = floor(min(task.latency_ms, task.origin.latency_ms) * NS_PER_MS)
    if not task.demand:
        return solo, solo
    read_ns = 0
    caps, placements = dict(task.caps), dict(task.placement)
    for row, demand in task.demand:
        if not demand:
            continue
        resource = resources[row]
        rate = resource.rate
        if resource.policy != "fifo" and row in placements:
            rate *= len(placements[row]) / resource.units
        if row in caps:
            rate = min(rate, caps[row])
        if rate <= 0:
            continue
        if row in buses:
            bus = buses[row]
            direction = directional_ms(task, bus)
            if direction and direction[0]:
                read_ms = direction[0]
                cost.read_bytes += read_ms * bus.read_bytes_per_ms
                cost.slowest_bytes_per_ms = min(cost.slowest_bytes_per_ms, bus.read_bytes_per_ms * rate)
                read_ns = max(read_ns, floor(read_ms * NS_PER_MS / rate))
        elif physical_pipe(row) not in _EXCLUDED and isinstance(task.origin, LeafStageSpec):
            solo = max(solo, floor(demand * NS_PER_MS / rate))
    return solo, max(solo, read_ns)


def _intrinsic_costs(inputs: BoundInputs, keys: frozenset[OccurrenceKey]) -> dict[OccurrenceKey, int]:
    """Project each immutable leaf's causal chain with no cross-operator waits."""
    trace = inputs.execution.trace
    resources = {resource.name: resource for resource in trace.resources}
    buses = {bus.row_r: bus for bus in trace.buses}
    costs: defaultdict[OccurrenceKey, _LocalCost] = defaultdict(_LocalCost)
    chains: dict[int, tuple[OccurrenceKey, int, int]] = {}
    for task in inputs.execution.tasks:
        parents = [chains[p] for p in task.predecessors if p in chains]
        if not task.occurrence.present:
            if task.demand or task.latency_ms or not parents or any(p[0] != parents[0][0] for p in parents):
                continue
            # Zero-work event publications convey precedence only.
            key = parents[0][0]
        else:
            key = task.occurrence.value
        if key not in keys:
            continue
        leaf, cost = inputs.leaves[key], costs[key]
        if leaf.program.native_peer.present:
            # Cohort launch can attribute a shared service to one member.
            # Without a per-rank proof it cannot form a serial local node.
            continue
        if task.start_ns < leaf.start_ns or task.end_ns > leaf.end_ns:
            # Replay STARS tasks alone are explicitly downstream of data_ready.
            # Eager descriptor work and host service may overlap predecessors.
            for name, amount in task.demand:
                if name == f"die:{key[2]}:stars_issue" and task.end_ns <= leaf.start_ns:
                    cost.issue_ns = max(cost.issue_ns, floor(amount * NS_PER_MS / resources[name].rate))
            continue
        solo, reads = _service(cost, task, resources, buses)
        prior_solo = prior_reads = 0
        for parent, prior, with_reads in parents:
            if parent == key:
                prior_solo = max(prior_solo, prior)
                prior_reads = max(prior_reads, with_reads)
        solo += prior_solo
        reads += prior_reads
        chains[task.sequence] = key, solo, reads
        cost.solo_ns = max(cost.solo_ns, solo)
        cost.with_reads_ns = max(cost.with_reads_ns, reads)

    allocations = {
        access.access_identity.value.alloc
        for leaf in trace.leaves for block, _ in leaf.program.stage_runs()
        for access in block.hbm_accesses if access.access_identity.present
    }
    envelope = inputs.plan.hardware_env.dispatch_envelope
    table = Slot.of(inputs.execution.primitive_table)
    result: dict[OccurrenceKey, int] = {}
    for key in keys:
        leaf, cost = inputs.leaves[key], costs[key]
        program = leaf.program
        if program.native_peer.present:
            result[key] = 0
            continue
        minimum = max(program.floor.minimum_ms, program.floor.dispatch_floor_ms, program.floor.barrier_floor_ms)
        work = program.total_work
        if work.total_aic_flops or work.total_aiv_ops or work.extended:
            minimum = max(minimum, kernel_minimum_ms(envelope, table, program.core_type.lower()))
        # Remove every byte that could hit under a different schedule at the
        # slowest retained cap. This also covers redistribution of those hits
        # along the local critical chain, independent of actual residency.
        compulsory = min(leaf.dram_read_bytes, _required_read_bytes(inputs, key, allocations))
        variable = max(leaf.dram_read_bytes, cost.read_bytes) - compulsory
        debit = ceil(variable * NS_PER_MS / cost.slowest_bytes_per_ms)
        # A setup event precedes the body in every local floor program.
        # The minimum starts at invocation and can overlap both.
        body = max(cost.solo_ns, cost.with_reads_ns - debit)
        estimate = max(floor(program.floor.setup_ms * NS_PER_MS) + body, floor(minimum * NS_PER_MS))
        if estimate > leaf.end_ns - leaf.start_ns:
            # A staged duration can include a rank's work outside this leaf's
            # local receipt. It cannot serve as evidence for this node.
            estimate = 0
        result[key] = estimate + cost.issue_ns
    return result


def _edges(
    inputs: BoundInputs, indices: Mapping[OccurrenceKey, int],
) -> set[tuple[int, int]]:
    """Preserve only dependencies enforced by the typed scheduler."""
    names = {(key[0], key[3]): key for key in indices}
    streams: dict[tuple[int, int, int, int], OccurrenceKey] = {}
    result: set[tuple[int, int]] = set()
    for key, op in inputs.ops.items():
        if key not in indices:
            continue
        stream = key[0], key[1], key[2], op.stream_id
        sources = [names[key[0], dep] for dep in (*op.data_deps, *op.control_deps) if (key[0], dep) in names]
        if stream in streams:
            sources.append(streams[stream])
        streams[stream] = key
        for source in sources:
            if inputs.leaves[source].end_ns <= inputs.leaves[key].start_ns:
                result.add((indices[source], indices[key]))
    return result


def screen_service_costs(inputs: BoundInputs) -> Mapping[OccurrenceKey, int]:
    """Price all mandatory local service once, independently of the proposed cut."""
    return _intrinsic_costs(inputs, frozenset(inputs.leaves))


def fixed_environment_bound(
    original: BoundInputs, trial: BoundInputs, affected: frozenset[OccurrenceKey], *,
    screen_costs: Slot[Mapping[OccurrenceKey, int]] = EMPTY_SLOT,
) -> Slot[FixedEnvironmentProof]:
    """Only for a verified common physical subgraph with all changed leaves removed."""
    if original.plan.hardware_env != trial.plan.hardware_env:
        return EMPTY_SLOT
    keys = tuple(key for key in original.ops if key not in affected and key in trial.ops
                 and key in original.leaves and key in trial.leaves
                 and original.leaves[key].program == trial.leaves[key].program)
    if not keys:
        return EMPTY_SLOT
    retained = frozenset(keys)
    index = {key: i for i, key in enumerate(keys)}
    edges = _edges(original, index)
    if original is not trial:
        edges.intersection_update(_edges(trial, index))
    first = screen_costs.value if screen_costs.present else _intrinsic_costs(original, retained)
    second = first if trial is original else _intrinsic_costs(trial, retained)
    quanta = tuple(min(first[key], second[key]) for key in keys)
    dag = EventDagSpec(quanta, tuple(DagEdge(src, dst, 0) for src, dst in sorted(edges)))
    path, sink, duration = solve_checked_critical_path(dag)
    if duration <= 0 or duration > min(original.execution.trace.span_ns, trial.execution.trace.span_ns):
        return EMPTY_SLOT
    nodes = (*(dag.edges[i].src for i in path), sink)
    return Slot.of(FixedEnvironmentProof(
        original.execution.trace.origin_receipt_sha256,
        EMPTY_SLOT if screen_costs.present else Slot.of(trial.execution.trace.origin_receipt_sha256),
        original.execution.trace.primitive_table_sha256, len(keys),
        tuple(keys[i] for i in nodes), tuple(quanta[i] for i in nodes), duration,
    ))
