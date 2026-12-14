# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Project a causal terminal chain onto the Engine's recorded service grants.

[Role] Resolve dependencies by publication identity and service by physical row.
[Invariants] One half-open interval owns each nanosecond. Overlapped grants
  compete for attribution and never add to the clock. No stage-name heuristics.
[Timeouts & Locks] Linear graph traversal and a local sort of each grant sweep.
[Side-Effect Policy] Read-only execution evidence. No replay or rate mutation.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from math import fsum, isclose

from mindie_agent.sim.ir.bindings import ModelingError, OccurrenceKey
from mindie_agent.sim.ir.decision_contracts import OccurrenceAttribution
from mindie_agent.sim.ir.hbm import hbm_row_times
from mindie_agent.sim.ir.leaf_program import LeafStageSpec, StageRole
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.runtime import Engine, HbmBusSpec, Resource
from mindie_agent.sim.prediction.runtime.execution_trace import RecordedTask
from mindie_agent.sim.primitives import PrimitiveTable
from mindie_agent.sim.schema.step import NS_PER_MS

from .contracts import Bottleneck, BottleneckBreakdown, CriticalInterval, ModelingExecution

_PIPES = {
    Bottleneck.CUBE: ("cube", "aic"),
    Bottleneck.VECTOR_ALU: (
        "aiv", "vector", "alu", "reg_alu_lanes", "reg_issue_slots", "reg_shuffle_lanes",
        "pipe_v_lanes", "pipe_v_issue",
    ),
    Bottleneck.VECTOR_SFU: ("sfu", "reg_special_lanes"),
    Bottleneck.VECTOR_REDUCE: ("reduce", "reg_reduce_lanes", "cast"),
    Bottleneck.VECTOR_SORT: ("sort", "sort_topk"),
    Bottleneck.SIMT: ("simt", "simt_ops"),
    Bottleneck.HBM_READ: ("hbm_read", "hbm_r"),
    Bottleneck.HBM_WRITE: ("hbm_write", "hbm_w"),
    Bottleneck.HBM_SHARED: ("hbm", "die_hbm"),
    Bottleneck.L2: ("l2",),
    Bottleneck.MTE1: ("mte1", "mte1_l0a", "mte1_l0b", "mte1_l0b_transpose", "mte1_l1_ub"),
    Bottleneck.MTE2: (
        "mte2", "mte2_aic", "mte2_aiv", "mte2_aic_dram", "mte2_aiv_dram", "mte2_aic_l2", "mte2_aiv_l2",
    ),
    Bottleneck.MTE3: ("mte3", "mte3_ub_gm"),
    Bottleneck.MTE3_UB_L1: ("mte3_ub_l1",),
    Bottleneck.FIXPIPE: ("fixpipe",),
    Bottleneck.ATOMIC: ("atomic", "atomic_rmw", "hbm_atomic_rmw"),
    Bottleneck.SYNC: ("sync", "barrier", "device_commit"),
    Bottleneck.LAUNCH: ("stars", "stars_sq", "stars_issue", "launch"),
    Bottleneck.HOST_DISPATCH: ("host", "host_dispatch", "framework_dispatch"),
    Bottleneck.AICPU: ("aicpu",),
    Bottleneck.HCCL: ("hccl", "link", "hccl_tx", "hccl_rx", "switch_plane", "nic_port", "switch_rail", "hccs_port"),
    Bottleneck.MSO: ("sdma", "mso", "sio_link"),
    Bottleneck.CCU: ("ccu",),
    Bottleneck.PCIE: ("pcie", "pcie_rc", "host_solo", "host_rc", "h2d_dma", "d2h_dma", "offload_dma"),
    Bottleneck.OFFLOAD_SSD: ("offload_ssd",),
    Bottleneck.SCALAR: ("pipe_s_issue", "scalar_store_issue", "scalar"),
    Bottleneck.UB: (
        "ub", "ub_copy", "ub_read_bytes", "ub_write_bytes", "reg_ub_accesses", "reg_ub_stores", "reg_data_writes",
    ),
}
_BY_PIPE = {pipe: category for category, pipes in _PIPES.items() for pipe in pipes}
# Only the latency term of these roles is generic. Row-specific grants
# inside the same stages still use the physical classification above.
_SERVICE_LATENCY_ROLES = (
    StageRole.WORK, StageRole.TRANSFER, StageRole.GM_READ, StageRole.RESIDUAL_STORE,
    StageRole.RESULT_STORE, StageRole.CACHE_LOAD, StageRole.CACHE_STORE, StageRole.LOAD_L0,
    StageRole.CUBE_COMPUTE, StageRole.PAIRED_VECTOR, StageRole.RECURRENT_STEP, StageRole.RECURRENT_VERIFY,
    StageRole.PEER_ARRIVAL, StageRole.PUBLISH_OPERAND, StageRole.DISPATCH_SCALES, StageRole.DISPATCH_PAYLOAD,
)
_LATENCY = {
    **dict.fromkeys(_SERVICE_LATENCY_ROLES, Bottleneck.SERVICE_LATENCY),
    StageRole.LAUNCH: Bottleneck.LAUNCH,
    StageRole.FIXPIPE_SETUP: Bottleneck.FIXPIPE,
    StageRole.SYNC: Bottleneck.SYNC,
    StageRole.AICPU: Bottleneck.AICPU,
    StageRole.DMA_READ: Bottleneck.MTE2,
    StageRole.DMA_WRITE: Bottleneck.MTE3,
    StageRole.WIRE_LAUNCH: Bottleneck.LAUNCH,
    StageRole.WIRE_STARTUP: Bottleneck.HCCL,
    StageRole.WIRE_EXCHANGE: Bottleneck.HCCL,
    StageRole.WIRE_REDUCE: Bottleneck.HCCL,
    StageRole.RANK_BARRIER: Bottleneck.SYNC,
    StageRole.CCU_PRESYNC: Bottleneck.CCU,
    StageRole.CCU_POSTSYNC: Bottleneck.CCU,
    StageRole.RANK_READY_SKEW: Bottleneck.STREAM_WAIT_BUBBLE,
}


def capture_execution(engine: Engine, *, primitive_table: PrimitiveTable) -> ModelingExecution:
    """Freeze a completed Engine run, including the exact frontier used for its receipt."""
    return ModelingExecution(engine.execution_trace(), primitive_table)


def physical_pipe(row: str) -> str:
    """Parse the resource namespace used by Engine registrations, never event labels."""
    parts = row.split(":")
    if len(parts) >= 3 and parts[0] == "die" and parts[1].isdecimal():
        parts = parts[2:]
    return parts[0].partition("@")[0]


def _category(row: str, task: RecordedTask) -> Bottleneck:
    pipe = physical_pipe(row)
    if pipe == "host" and isinstance(task.origin, LeafStageSpec) and task.origin.work.aicpu_ms:
        return Bottleneck.AICPU
    if pipe not in _BY_PIPE:
        raise ModelingError(f"modeling_unknown_service_row:{row}")
    return _BY_PIPE[pipe]


def directional_ms(task: RecordedTask, bus: HbmBusSpec) -> tuple[float, float] | tuple[()]:
    """Use actual bound bytes first, then the invertible two-row equations.

    With symmetric rows alone the transfer's direction is unidentifiable. A
    missing byte witness must never be taken as evidence of a read or a write.
    """
    # A missing sparse row has no grants. A task on an unrelated bus
    # carries no directional evidence, even when the bus is symmetric.
    first = fsum(row.amount for row in task.demand if row.resource == bus.row_r)
    second = fsum(row.amount for row in task.demand if row.resource == bus.row_w)
    if not (first or second):
        return ()
    entries = tuple(a for a in task.hbm if a.row_r == bus.row_r and a.row_w == bus.row_w)
    if entries:
        read = fsum(a.read_bytes for a in entries)
        write = fsum(a.write_bytes for a in entries)
    else:
        read = fsum(amt for key, amt in task.deliveries if key == bus.ctr_r)
        write = fsum(amt for key, amt in task.deliveries if key == bus.ctr_w)
    x, y = read / bus.read_bytes_per_ms, write / bus.write_bytes_per_ms
    row_r, row_w = hbm_row_times(x, y, bus.alpha_rw)
    if (x or y) and isclose(row_r, first, rel_tol=1e-8) and isclose(row_w, second, rel_tol=1e-8):
        return x, y
    alpha = bus.alpha_rw
    if alpha < 1:
        den = 1 - alpha * alpha
        x, y = (first - alpha * second) / den, (second - alpha * first) / den
        if x >= 0 and y >= 0:
            return x, y
    return ()


def _hbm_parts(
    task: RecordedTask, bus: HbmBusSpec, row: str,
) -> tuple[tuple[Bottleneck, float], ...]:
    times = directional_ms(task, bus)
    if not times:
        return ((Bottleneck.HBM_SHARED, 1.0),)
    read, write = times
    # Only the issuing row's share is exposed. Extra cost above serialized
    # reads and writes is the non-convex turnaround, paid only on mixed work.
    if bus.alpha_rw <= 1:
        if row == bus.row_r:
            write *= bus.alpha_rw
        else:
            read *= bus.alpha_rw
    penalty = max(bus.alpha_rw - 1, 0) * min(read, write)
    return tuple((kind, amount) for kind, amount in (
        (Bottleneck.HBM_READ, read),
        (Bottleneck.HBM_WRITE, write),
        (Bottleneck.HBM_TURNAROUND, penalty),
    ) if amount > 0)


def _terminal_chain(execution: ModelingExecution) -> tuple[RecordedTask, ...]:
    """At each join follow the last publisher, preferring more explained time on ties."""
    if not execution.tasks:
        return ()
    indexed = {task.sequence: task for task in execution.tasks}
    parent: dict[int, int] = {}
    score: dict[int, tuple[int, int, int]] = {}
    for task in execution.tasks:
        explained = task.end_ns - task.start_ns
        if task.predecessors:
            previous = max(task.predecessors, key=score.__getitem__)
            parent[task.sequence] = previous
            explained += score[previous][1]
        score[task.sequence] = task.end_ns, explained, -task.sequence
    current = max(execution.trace.terminal_ids or tuple(indexed), key=score.__getitem__)
    reverse = [indexed[current]]
    while current in parent:
        current = parent[current]
        reverse.append(indexed[current])
    return tuple(reversed(reverse))


def _append(
    intervals: list[CriticalInterval], seq: int, lo: int, hi: int, resource: Bottleneck,
) -> None:
    if hi <= lo:
        return
    if intervals and intervals[-1].task_id == seq and intervals[-1].resource == resource and intervals[-1].end_ns == lo:
        lo = intervals.pop().start_ns
    intervals.append(CriticalInterval(seq, lo, hi, resource))


def _append_service(
    intervals: list[CriticalInterval], task: RecordedTask, lo: int, hi: int, row: str,
    buses: Mapping[str, HbmBusSpec],
) -> None:
    if row not in buses:
        _append(intervals, task.sequence, lo, hi, _category(row, task))
        return
    parts = _hbm_parts(task, buses[row], row)
    total = fsum(time for _, time in parts)
    if not total:
        raise ModelingError(f"modeling_empty_bus_grant:{row}")
    left = lo
    cumulative = 0.0
    for index, (kind, cost) in enumerate(parts, 1):
        cumulative += cost
        right = hi if index == len(parts) else lo + round((hi - lo) * (cumulative / total))
        _append(intervals, task.sequence, left, right, kind)
        left = right


def latency_window(task: RecordedTask) -> tuple[int, int]:
    """Service latency starts either at release or at the first actual grant."""
    start = task.start_ns
    if task.from_first_service and task.grants:
        start = min(grant.start_ns for grant in task.grants)
    return start, min(task.end_ns, start + round(task.latency_ms * NS_PER_MS))


def _attribute_task(
    intervals: list[CriticalInterval], task: RecordedTask, rows: Mapping[str, Resource], buses: Mapping[str, HbmBusSpec],
) -> None:
    """Sweep actual grants. Prefer the row that finishes last, then its busy share."""
    if task.end_ns == task.start_ns:
        return
    role = task.origin.stage_role if isinstance(task.origin, LeafStageSpec) else task.origin
    latency = _LATENCY[role]
    origin, deadline = latency_window(task)
    cuts: defaultdict[int, list[tuple[str, int]]] = defaultdict(list)
    last: defaultdict[str, int] = defaultdict(int)
    for grant in task.grants:
        if grant.start_ns < grant.end_ns:
            cuts[grant.start_ns].append((grant.resource, 1))
            cuts[grant.end_ns].append((grant.resource, -1))
            last[grant.resource] = max(last[grant.resource], grant.end_ns)
    rank = {row: (last[row], amount / rows[row].rate, row) for row, amount in task.demand if row in last}
    points = sorted({task.start_ns, task.end_ns, origin, deadline, *cuts})
    serving: Counter[str] = Counter()
    for lo, hi in zip(points, points[1:], strict=False):
        for row, change in cuts[lo]:
            serving[row] += change
            if not serving[row]:
                del serving[row]
        if serving:
            active = max(serving, key=rank.__getitem__)
            if rows[active].unit == "stage_fraction":
                active = active.partition("@stage_limit:")[0]
            _append_service(intervals, task, lo, hi, active, buses)
        else:
            kind = latency if origin <= lo < deadline else Bottleneck.STREAM_WAIT_BUBBLE
            _append(intervals, task.sequence, lo, hi, kind)


def build_attribution(execution: ModelingExecution) -> BottleneckBreakdown:
    rows = {row.name: row for row in execution.trace.resources}
    buses = {name: bus for bus in execution.trace.buses for name in (bus.row_r, bus.row_w)}
    intervals: list[CriticalInterval] = []
    cursor = 0
    for task in _terminal_chain(execution):
        _append(intervals, task.sequence, cursor, task.start_ns, Bottleneck.STREAM_WAIT_BUBBLE)
        _attribute_task(intervals, task, rows, buses)
        cursor = task.end_ns
    return BottleneckBreakdown(execution.trace.span_ns, tuple(intervals))


def critical_by_occurrence(execution: ModelingExecution) -> tuple[OccurrenceAttribution, ...]:
    """Partition the critical chain by explicit owners, preserving unknowns.

    A release bubble belongs to the schedule. Sharing a launch or stage object
    across ranks never transfers ownership of its service.
    """
    tasks = {t.sequence: t for t in execution.tasks}
    totals: defaultdict[Slot[OccurrenceKey], Counter[Bottleneck]] = defaultdict(Counter)
    for interval in build_attribution(execution).intervals:
        owner = tasks[interval.task_id].occurrence
        if interval.resource is Bottleneck.STREAM_WAIT_BUBBLE:
            owner = EMPTY_SLOT
        totals[owner][interval.resource] += interval.end_ns - interval.start_ns
    rows = tuple(
        OccurrenceAttribution(key, counts.total(), tuple(sorted(counts.items())))
        for key, counts in totals.items()
    )
    def order(row: OccurrenceAttribution) -> tuple[int, tuple[OccurrenceKey, ...]]:
        return -row.critical_ns, row.occurrence.entries

    return tuple(sorted(rows, key=order))
