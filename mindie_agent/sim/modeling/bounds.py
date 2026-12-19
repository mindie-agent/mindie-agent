# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Checkable lower bounds for the physical work issued by one Engine run.

[Role] Relax observed obligations to full-chip capacities, then reinstate
  installed rates, event dependencies, per-task caps and placement.
[Invariants] Never sum across unrelated dies, infer an alternative algorithm
  or truncate individual contributions before accumulating a resource row.
[Timeouts & Locks] Exact rational arithmetic and two linear DAG traversals.
[Side-Effect Policy] No simulator invocations or lookups outside the captured table.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from math import floor, inf, isfinite
from typing import Literal

from mindie_agent.core.memo_scope import _bounded_lru_cache
from mindie_agent.sim.ir.bindings import ModelingError, ResourceKey
from mindie_agent.sim.ir.ceiling_ir import DagEdge, EventDagSpec
from mindie_agent.sim.ir.hbm import hbm_linear_alpha
from mindie_agent.sim.ir.leaf_program import LeafStageSpec
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.runtime import HbmBusSpec, Resource
from mindie_agent.sim.prediction.runtime.accel_bridge import trace_paths_native
from mindie_agent.sim.prediction.runtime.execution_trace import RecordedTask
from mindie_agent.sim.primitives import PrimitiveTable
from mindie_agent.sim.schema.step import MS_PER_SECOND, NS_PER_MS, NS_PER_SECOND

from .attribution import directional_ms, physical_pipe
from .contracts import (
    BoundSummary,
    GapBreakdown,
    ModelingExecution,
    ResourceBound,
    ResourceChoiceProgram,
)
from .decision_bounds import fixed_issued_cuts
from .linear_program import check_farkas_dual, solve_checked_critical_path, solve_farkas_dual

# Units are per second in the table and per millisecond in Engine. Only
# per-core table entries receive the physical row's installed unit count.
_CAPACITY = {
    "mte2_aic": ("P01_datacopy", "mte2_aic_hit_bytes_per_s_per_core", True),
    "mte2_aiv": ("P01_datacopy", "mte2_aiv_hit_bytes_per_s_per_core", True),
    "mte1_l0a": ("P02_load_data", "l1_to_l0a_bytes_per_s_per_aic", True),
    "mte1_l0b": ("P02_load_data", "l1_to_l0b_bytes_per_s_per_aic", True),
    "mte1_l0b_transpose": ("P02_load_data", "l1_to_l0b_transpose_bytes_per_s_per_aic", True),
    "fixpipe": ("P03_fixpipe", "fixpipe_out_bytes_per_s_per_aic", True),
    "mte3": ("P04_mte3_store", "mte3_store_bytes_per_s_per_aiv", True),
    "atomic_rmw": ("P04_mte3_store", "atomic_rmw_bytes_per_s", False),
    "l2": ("P05_l2_residency_reuse", "l2_die_bytes_per_s", False),
    "vector": ("P07_vec_alu", "vec_alu_ops_per_s_per_aiv", True),
    "sfu": ("P08_vec_sfu", "vec_sfu_ops_per_s_per_aiv", True),
    "reduce": ("P09_vec_reduce_cast", "vec_reduce_ops_per_s_per_aiv", True),
    "cast": ("P09_vec_reduce_cast", "cast_bytes_per_s_per_aiv", True),
    "sort": ("P10_sort_topk", "sort_elems_per_s_per_aiv", True),
    "link": ("P18_hccl_collective_band", "link_bytes_per_s", False),
    "sio_link": ("P19_direct_peer_window", "peer_bytes_per_s", False),
}
_ALIASES = {
    "mte2_aic_l2": "mte2_aic", "mte2_aiv_l2": "mte2_aiv", "mte3_ub_gm": "mte3",
    "atomic": "atomic_rmw", "hbm_atomic_rmw": "atomic_rmw", "aiv": "vector", "sort_topk": "sort",
    "hccl": "link", "hccl_tx": "link", "hccl_rx": "link", "nic_port": "link", "hccs_port": "link",
    "switch_rail": "link", "switch_plane": "link",
}
_HOST = frozenset({"host_rc", "pcie_rc", "host_solo", "h2d_dma", "d2h_dma", "offload_dma"})
_SOFTWARE = frozenset({"framework_dispatch", "host_dispatch", "host", "launch", "stars", "stars_sq", "stars_issue"})
_Source = Literal["engine", "primitive", "software"]
_SCALAR_CACHE_SIZE = 4096
_ZERO = Fraction()


@_bounded_lru_cache(maxsize=_SCALAR_CACHE_SIZE)
def _q(value: float) -> Fraction:
    """Keep the decimal interpretation of rates, including near clock boundaries."""
    return Fraction(str(value))


@_bounded_lru_cache(maxsize=_SCALAR_CACHE_SIZE)
def _scaled(value: float) -> Fraction:
    return _q(value) * NS_PER_MS


@_bounded_lru_cache(maxsize=_SCALAR_CACHE_SIZE)
def _installed_ns(demand: float, rate: float) -> Fraction:
    return _scaled(demand) / _q(rate)


@_bounded_lru_cache(maxsize=_SCALAR_CACHE_SIZE)
def _solo_ns(demand: float, rate: float, placed: int, units: int, cap: float) -> int:
    """Round only after applying both placement and the per-event service cap."""
    if placed == units and cap >= rate:
        return floor(_installed_ns(demand, rate))
    effective = _q(rate) * placed / units
    if isfinite(cap):
        effective = min(effective, _q(cap))
    return floor(_scaled(demand) / effective)


class _RowSum:
    """Group equal denominators before the exact sum, never floor individual charges."""

    __slots__ = ("_numerators",)

    def __init__(self) -> None:
        self._numerators: defaultdict[int, int] = defaultdict(int)

    def add(self, cost: Fraction) -> None:
        self._numerators[cost.denominator] += cost.numerator

    def floor_ns(self) -> int:
        return floor(sum((Fraction(n, d) for d, n in self._numerators.items()), _ZERO))


def _upper(table: PrimitiveTable, cell: str, metric: str) -> Fraction:
    band = table.cell(cell).band(metric)
    value = band.certified_upper_capacity
    if band.bound_kind != "rate_upper" or not isfinite(value) or value <= 0:
        raise ModelingError(f"modeling_invalid_capacity:{cell}:{metric}")
    return _q(value)


def _host_metric(name: str, pipe: str) -> str:
    directions = {item for item in name.split(":") if item in {"h2d", "d2h"}}
    if pipe in {"h2d_dma", "d2h_dma"}:
        directions.add(pipe.split("_")[0])
    if len(directions) != 1:
        raise ModelingError(f"modeling_host_direction_required:{name}")
    prefix = "host_rc" if pipe in {"host_rc", "pcie_rc"} else "host"
    return f"{prefix}_{directions.pop()}_bytes_per_s"


def _capacity(row: Resource, table: PrimitiveTable) -> tuple[Fraction, _Source]:
    """Return a schedule-independent rate upper bound and its provenance."""
    pipe = physical_pipe(row.name)
    if pipe in _ALIASES:
        pipe = _ALIASES[pipe]
    installed = _q(row.rate)
    if pipe in _SOFTWARE or row.unit == "stage_fraction":
        # P15 dispatch costs constrain this plan but are not a global hardware obligation.
        return installed, "software"
    if pipe in {"simt", "simt_ops"}:
        # P11 can carry a loose vector-width limit. The registered SIMT row
        # is a stricter independent constraint and cannot issue at P07 rates.
        if not table.cell("P11_simt").supported:
            raise ModelingError("modeling_simt_unsupported")
        return installed, "engine"
    if pipe == "mte1":
        per_core = max(_upper(table, "P02_load_data", f"l1_to_l0{x}_bytes_per_s_per_aic") for x in ("a", "b"))
        rate = per_core * row.units
    elif pipe in _CAPACITY:
        cell, metric, per_unit = _CAPACITY[pipe]
        rate = _upper(table, cell, metric) * (row.units if per_unit else 1)
    elif pipe in _HOST:
        rate = _upper(table, "P20_host_dma_sync", _host_metric(row.name, pipe))
    elif pipe in {"hbm", "hbm_read", "hbm_write"} and row.unit != "row_fraction":
        directions = ("read", "write") if pipe == "hbm" else (pipe.removeprefix("hbm_"),)
        rate = max(_upper(table, "P01_datacopy", f"hbm_{direction}_bytes_per_s") for direction in directions)
    else:
        # CCU, on-chip UB/L1 paths, AICPU and other machine-defined rows
        # have no interchangeable table metric. Their admitted rate is binding.
        return installed, "engine"
    return max(installed, rate / MS_PER_SECOND), "primitive"


def _cube_ns(task: RecordedTask, row: Resource, table: PrimitiveTable) -> Fraction:
    if not isinstance(task.origin, LeafStageSpec):
        raise ModelingError("modeling_missing_cube_origin")
    total = Fraction()
    for precision, flops in task.origin.work.aic_flops:
        if not flops:
            continue
        # P06 seals fp4_e2m1 as the native payload of the mxfp4 mode.
        mode = "mxfp4" if precision == "fp4_e2m1" else precision
        capacity = table.certified_upper_capacity("P06_mmad", "cube_only_rate", mode=Slot.of(mode))
        if not isfinite(capacity) or capacity <= 0:
            raise ModelingError(f"modeling_invalid_cube_capacity:{mode}")
        total += _q(flops) * NS_PER_SECOND / (_q(capacity) * row.units)
    return total


@dataclass(frozen=True, slots=True)
class _BusRelaxation:
    bus: HbmBusSpec
    read_scale: Fraction
    write_scale: Fraction

    @classmethod
    def from_table(cls, bus: HbmBusSpec, table: PrimitiveTable) -> _BusRelaxation:
        x = _q(bus.read_bytes_per_ms) * MS_PER_SECOND
        y = _q(bus.write_bytes_per_ms) * MS_PER_SECOND
        return cls(
            bus, x / max(x, _upper(table, "P01_datacopy", "hbm_read_bytes_per_s")),
            y / max(y, _upper(table, "P01_datacopy", "hbm_write_bytes_per_s")),
        )

    def lower_ns(self, task: RecordedTask, name: str, normalized_ns: Fraction) -> Fraction:
        times = directional_ms(task, self.bus)
        if not times:
            # With only symmetric service s = max(x,y) + a*min(x,y),
            # x+y >= 2*s/(1+a) for a >= 1. Never charge a pure read at a*x.
            a = max(_q(self.bus.alpha_rw), Fraction(1))
            return normalized_ns * min(self.read_scale, self.write_scale) * 2 / (1 + a)
        x = _q(times[0]) * self.read_scale
        y = _q(times[1]) * self.write_scale
        alpha = _q(hbm_linear_alpha(self.bus.alpha_rw))
        value = x + alpha * y if name == self.bus.row_r else y + alpha * x
        return min(normalized_ns, value * NS_PER_MS)


def _resource_key(name: str) -> ResourceKey:
    # Fabric endpoints may contain arrows. Preserve an injective and reversible
    # external Engine name without expanding the IR domain-id alphabet.
    if name.startswith("hex.") or not all(c.isascii() and (c.isalnum() or c in "_.:/@+-") for c in name):
        return ResourceKey("hex." + name.encode("utf-8").hex())
    return ResourceKey(name)


class _Obligations:
    """One exact sum per registered row and one solo quantum per event."""

    def __init__(self, execution: ModelingExecution, *, conditional_device_clock: bool = False) -> None:
        self.sku_scope = not conditional_device_clock and bool(
            execution.trace.hardware_env.present or execution.trace.physical_plan_sha256
        )
        self.cuts = fixed_issued_cuts(execution) if self.sku_scope else {}
        self.table = execution.primitive_table
        self.rows = {row.name: row for row in execution.trace.resources}
        self.buses: dict[str, _BusRelaxation] = {}
        if not self.sku_scope:
            for bus in execution.trace.buses:
                self.buses[bus.row_r] = self.buses[bus.row_w] = _BusRelaxation.from_table(bus, self.table)
        self.rates: dict[str, tuple[Fraction, _Source]] = {}
        self.installed: defaultdict[str, _RowSum] = defaultdict(_RowSum)
        self.hardware: defaultdict[str, _RowSum] = defaultdict(_RowSum)
        self.sources: dict[str, _Source] = {}

    def charge(self, task: RecordedTask, name: str, demand: float) -> tuple[Fraction, Fraction]:
        """Accumulate one term and return its installed and peak-capacity costs in ns."""
        row = self.rows[name]
        installed = _installed_ns(demand, row.rate)
        self.installed[name].add(installed)
        if self.sku_scope:
            # Fixed physical obligations come from the settled leaf and
            # typed inventory, not an equivalent rate in Engine units.
            return installed, _ZERO
        if name not in self.rates:
            self.rates[name] = _capacity(row, self.table)
        upper, source = self.rates[name]
        if name in self.buses:
            charge = self.buses[name].lower_ns(task, name, installed)
            source = "primitive"
        elif (physical_pipe(name) == "cube" and isinstance(task.origin, LeafStageSpec)
              and task.origin.work.aic_flops):
            charge = min(installed, _cube_ns(task, row, self.table))
            source = "primitive"
        elif source == "software":
            charge = _ZERO
        else:
            charge = installed if upper == _q(row.rate) else _scaled(demand) / upper
        self.hardware[name].add(charge)
        if name in self.sources and self.sources[name] != source:
            source = "engine"
        self.sources[name] = source
        return installed, charge

    def issue(self, task: RecordedTask) -> int:
        # P12..P17 latencies and dispatch floors already belong to the Engine
        # stage. They overlap its work. They are never charged a second time.
        # Floor commutes with max, but not with a resource sum. Keep the
        # unrounded charge above separate from this per-event path quantum.
        solo = floor(_scaled(task.latency_ms)) if task.latency_ms else 0
        if not task.demand:
            return solo
        caps, placements = dict(task.caps), dict(task.placement)
        for name, demand in task.demand:
            if not demand:
                continue
            row = self.rows[name]
            self.charge(task, name, demand)
            placed = len(placements[name]) if row.policy != "fifo" and name in placements else row.units
            # A task may omit a cap when only the installed resource limits service.
            limit = caps.get(name)
            cap = inf if limit is None else limit
            if not placed or (isfinite(cap) and cap <= 0):
                raise ModelingError(f"modeling_invalid_solo_rate:{name}")
            solo = max(solo, _solo_ns(demand, row.rate, placed, row.units, cap))
        return solo

    def freeze(self) -> tuple[ResourceBound, ...]:
        if self.sku_scope:
            rows: list[ResourceBound] = []
            for name, service in sorted(self.installed.items()):
                installed = service.floor_ns()
                cut = self.cuts.get(name)
                if cut and 0 < cut.lower_ns <= installed:
                    rows.append(ResourceBound(_resource_key(name), cut.lower_ns, installed, "sku", cut.upper_evidence_ref))
                else:
                    rows.append(ResourceBound(
                        _resource_key(name), 0, installed,
                        "software" if (physical_pipe(name) in _SOFTWARE or self.rows[name].unit == "stage_fraction")
                        else "unproven",
                    ))
            return tuple(rows)
        return tuple(
            ResourceBound(_resource_key(name), self.hardware[name].floor_ns(), self.installed[name].floor_ns(), self.sources[name])
            for name in sorted(self.installed)
        )


def _program(rows: tuple[ResourceBound, ...]) -> ResourceChoiceProgram:
    # Physical work is fixed. There are no hypothetical alternative modes to
    # price without an independently lowered and admissible alternative.
    return ResourceChoiceProgram(len(rows), tuple(row.hardware_ns for row in rows), ())


def build_device_problem(
    execution: ModelingExecution, *, device_ranks: tuple[int, ...],
) -> tuple[ResourceChoiceProgram, EventDagSpec]:
    """Relax a rank-local device clock using work and dependency evidence.

    The clock is a maximum over participating ranks. Only typed per-die
    resources enter these cuts. Cross-rank dependency edges, host service
    and latency-only markers cannot establish a local busy-time obligation.
    Within one event the physical rows may overlap, so take their maximum.
    """
    if not device_ranks or any(type(rank) is not int or rank < 0 for rank in device_ranks):
        raise ModelingError("modeling_device_ranks_required")
    obligations = _Obligations(execution, conditional_device_clock=True)
    participating = set(device_ranks)
    excluded = _SOFTWARE | _HOST | {"host_memory", "host_vector", "scheduler"}
    rows: dict[str, int] = {}
    for resource in execution.trace.resources:
        tag, _, suffix = resource.name.partition(":")
        rank_text, _, _ = suffix.partition(":")
        if (tag == "die" and rank_text.isdecimal() and resource.unit != "stage_fraction"
                and physical_pipe(resource.name) not in excluded):
            rank = int(rank_text)
            if rank in participating:
                rows[resource.name] = rank
    indices: dict[tuple[int, int], int] = {}
    quanta: list[int] = []
    edges: list[DagEdge] = []
    for task in execution.tasks:
        charges: dict[int, int] = {}
        for name, demand in task.demand:
            if demand and name in rows:
                rank = rows[name]
                _, cost = obligations.charge(task, name, demand)
                charges[rank] = max(charges.get(rank, 0), floor(cost))
        for rank, quantum in sorted(charges.items()):
            dst = len(quanta)
            indices[(rank, task.sequence)] = dst
            quanta.append(quantum)
            for predecessor in task.predecessors:
                if (rank, predecessor) in indices:
                    edges.append(DagEdge(indices[(rank, predecessor)], dst, 0))
    if not quanta:
        raise ModelingError("modeling_device_work_missing")
    return _program(obligations.freeze()), EventDagSpec(tuple(quanta), tuple(edges))


def _paths(tasks: tuple[RecordedTask, ...], quanta: tuple[int, ...]) -> tuple[int, tuple[int, ...], int]:
    if not quanta:
        return 0, (), 0
    indices = {task.sequence: index for index, task in enumerate(tasks)}
    elapsed = tuple(task.end_ns - task.start_ns for task in tasks)
    if any(solo > observed for solo, observed in zip(quanta, elapsed, strict=True)):
        raise ModelingError("modeling_solo_obligation_exceeds_observation")
    result = trace_paths_native(tasks, indices, quanta, elapsed)
    if result.present:
        return result.value
    edges = tuple(
        DagEdge(indices[src], index, 0)
        for index, task in enumerate(tasks) for src in task.predecessors
    )
    path, sink, duration = solve_checked_critical_path(EventDagSpec(quanta, edges))
    witness = tuple(tasks[edges[i].src].sequence for i in path) + (tasks[sink].sequence,)
    _, _, realized = solve_checked_critical_path(EventDagSpec(elapsed, edges))
    return duration, witness, realized


def build_bounds(execution: ModelingExecution) -> BoundSummary:
    """Form nested cuts for capacity, dependencies, realized service and release gaps.

    Contention is the extra critical-chain residence above the ideal solo DAG,
    after accounting for throughput constraints. Wait is the schedule slack
    beyond both realized residence and installed throughput. Neither component
    is a counterfactual speedup.
    """
    obligations = _Obligations(execution)
    tasks = execution.tasks
    quanta = tuple(obligations.issue(task) for task in tasks)
    rows = obligations.freeze()
    certificate, _ = solve_farkas_dual(_program(rows))
    hardware = certificate.lower_bound_ns
    installed = max((row.installed_ns for row in rows), default=0)
    critical, witness, realized = _paths(tasks, quanta)
    practical = max(critical, installed)
    occupied = max(realized, installed)
    span = execution.trace.span_ns
    gaps = GapBreakdown(installed - hardware, practical - installed, occupied - practical, span - occupied)
    return BoundSummary(
        span, hardware, practical, gaps, rows, certificate, critical, witness, realized,
        "fixed_issued_work" if obligations.sku_scope else "fixed_engine_service",
    )


def check_bounds(execution: ModelingExecution, summary: BoundSummary) -> bool:
    """Rebuild obligations from evidence and verify the supplied dual and path witness."""
    obligations = _Obligations(execution)
    tasks = execution.tasks
    quanta = tuple(obligations.issue(task) for task in tasks)
    rows = obligations.freeze()
    if rows != summary.resources or not check_farkas_dual(_program(rows), summary.farkas):
        return False
    return (
        execution.trace.span_ns == summary.t_sim_ns
        and summary.scope == ("fixed_issued_work" if obligations.sku_scope else "fixed_engine_service")
        and summary.l_hw_global_ns == max((row.hardware_ns for row in rows), default=0)
        and _paths(tasks, quanta) == (
            summary.critical_path_ns, summary.critical_task_ids, summary.realized_path_ns,
        )
    )
