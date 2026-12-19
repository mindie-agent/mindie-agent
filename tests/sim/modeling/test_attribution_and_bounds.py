# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exact synthetic Engine witnesses, including malformed traces and asymmetric hardware."""

from dataclasses import replace

import pytest
from mindie_agent.sim.ir.bindings import ModelingError
from mindie_agent.sim.ir.hbm import hbm_row_times
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    LeafStageSpec,
    ResourceWorkTerms,
    StageRole,
)
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.modeling import (
    Bottleneck,
    ModelingExecution,
    build_bounds,
    build_device_problem,
    build_modeling_report,
    capture_execution,
    check_bounds,
    solve_checked_critical_path,
)
from mindie_agent.sim.prediction.runtime import Engine, HbmBusSpec, Resource
from mindie_agent.sim.prediction.runtime.accel_bridge import trace_paths_native
from mindie_agent.sim.primitives import PrimitiveTable, load_primitives


@pytest.fixture(scope="module")
def table() -> PrimitiveTable:
    return load_primitives("Ascend950DT_9582")


def _engine(*resources: Resource) -> Engine:
    return Engine(resources, backend=Slot.of("python"), record_execution=True)


def _capture(engine: Engine, table: PrimitiveTable) -> ModelingExecution:
    engine.advance()
    execution = capture_execution(engine, primitive_table=table)
    report = build_modeling_report(execution)
    bounds = report.bounds
    assert check_bounds(execution, bounds)
    assert bounds.scope == "fixed_engine_service"
    assert sum(ns for _, ns in report.attribution.by_resource_ns) == report.t_sim_ns
    assert bounds.gaps.total_ns == report.t_sim_ns - bounds.l_hw_global_ns
    assert 0 <= bounds.l_hw_global_ns <= bounds.l_arch_practical_ns <= report.t_sim_ns
    return execution


def test_parallel_join_release_latency_and_overlap(table: PrimitiveTable) -> None:
    engine = _engine(Resource("cube", 1.0), Resource("vector", 1.0))
    early = engine.submit("identical", {"cube": 1.5})
    late = engine.submit("identical", {"vector": 2.0}, release=1.0)
    wait = engine.submit("identical", after=(early, late), latency=0.5, execution_origin=StageRole.SYNC)
    terminal = engine.submit("identical", {"cube": 2.0, "vector": 0.5}, after=wait)
    engine.set_execution_terminals((terminal,))
    execution = _capture(engine, table)
    report = build_modeling_report(execution)
    totals = dict(report.attribution.by_resource_ns)
    assert totals[Bottleneck.STREAM_WAIT_BUBBLE] == 1_000_000
    assert totals[Bottleneck.CUBE] == 2_000_000
    assert totals[Bottleneck.VECTOR_ALU] == 2_000_000
    assert totals[Bottleneck.SYNC] == 500_000
    assert report.bounds.critical_task_ids == (late.sequence, wait.sequence, terminal.sequence)
    assert report.bounds.l_arch_practical_ns == 4_500_000
    assert report.bounds.gaps.wait_ns == 1_000_000
    assert report.bounds.gaps.dependency_ns == 1_000_000
    tampered = replace(report.bounds, critical_task_ids=(early.sequence, wait.sequence, terminal.sequence))
    assert not check_bounds(execution, tampered)
    bad_cert = replace(report.bounds.farkas, lambda_num=(0, 0))
    assert not check_bounds(execution, replace(report.bounds, farkas=bad_cert))
    with pytest.raises(ModelingError, match="gap_not_conserved"):
        replace(report.bounds, gaps=replace(report.bounds.gaps, wait_ns=0))
    with pytest.raises(ModelingError, match="not_contiguous"):
        replace(report.attribution, intervals=report.attribution.intervals[1:])


def test_placement_contention_and_frontier(table: PrimitiveTable) -> None:
    engine = _engine(Resource("cube", 4, units=4), Resource("simt", 1.0))
    first = engine.submit("a", {"cube": 1.0}, placement={"cube": (1,)})
    second = engine.submit("b", {"cube": 1.0}, placement={"cube": (1,)})
    end = engine.submit("join", after=(first, second))
    engine.submit("after terminal", {"simt": 5.0}, after=end)
    engine.set_execution_terminals((end,))
    execution = _capture(engine, table)
    report = build_modeling_report(execution)
    assert report.t_sim_ns == 2_000_000
    assert len(report.bounds.resources) == 1
    assert report.bounds.l_hw_global_ns == 500_000
    assert report.bounds.gaps.dependency_ns == 500_000
    assert report.bounds.gaps.contention_ns == 1_000_000
    assert not report.bounds.gaps.wait_ns


def test_simt_is_never_priced_at_vector_throughput(table: PrimitiveTable) -> None:
    engine = _engine(Resource("simt_ops", 2, units=2), Resource("vector", 1e9, units=2))
    engine.submit("vector", {"simt_ops": 4.0, "vector": 1e5})
    report = build_modeling_report(_capture(engine, table))
    assert report.bounds.l_hw_global_ns == 2_000_000
    assert dict(report.attribution.by_resource_ns)[Bottleneck.SIMT] == report.t_sim_ns
    assert report.bounds.resources[0].capacity_source == "engine"


@pytest.mark.parametrize(("alpha", "read", "write"), [(1.355, 1, 0), (1.355, 0, 1), (1.355, 2, 1), (0.5, 2, 1)])
def test_two_direction_bus_and_turnaround(table: PrimitiveTable, alpha: float, read: int, write: int) -> None:
    engine = _engine(Resource("cube", 1))
    bus = HbmBusSpec(
        0, table.certified_upper_capacity("P01_datacopy", "hbm_read_bytes_per_s") / 1000,
        table.certified_upper_capacity("P01_datacopy", "hbm_write_bytes_per_s") / 1000, alpha,
    )
    engine.add_hbm_bus(bus)
    r, w = hbm_row_times(read, write, alpha)
    counters = ((bus.ctr_r, bus.read_bytes_per_ms * read), (bus.ctr_w, bus.write_bytes_per_ms * write))
    engine.submit("opaque", {bus.row_r: r, bus.row_w: w}, deliveries=counters)
    report = build_modeling_report(_capture(engine, table))
    totals = dict(report.attribution.by_resource_ns)
    assert report.bounds.l_hw_global_ns == round(1e6 * (max(read, write) + min(alpha, 1) * min(read, write)))
    assert totals[Bottleneck.HBM_TURNAROUND] == round(1e6 * max(0.0, alpha - 1) * min(read, write))
    assert bool(totals[Bottleneck.HBM_READ]) == bool(read)
    assert bool(totals[Bottleneck.HBM_WRITE]) == bool(write)
    assert not totals[Bottleneck.HBM_SHARED]


@pytest.mark.parametrize("precision", ["mxfp4", "fp4_e2m1", "hifloat8", "int4"])
def test_precision_resolves_its_own_cube_mode(precision: ComputePrecision) -> None:
    table = load_primitives("Ascend910_9382" if precision == "int4" else "Ascend950DT_9582")
    mode = "mxfp4" if precision == "fp4_e2m1" else precision
    rate = table.certified_upper_capacity("P06_mmad", "cube_only_rate", mode=Slot.of(mode))
    engine = _engine(Resource("cube", 1.0, units=2))
    stage = LeafStageSpec("opaque", work=ResourceWorkTerms(aic_flops=((precision, rate / 1000),)))
    engine.submit("opaque", {"cube": 1.0}, execution_origin=stage)
    report = build_modeling_report(_capture(engine, table))
    assert report.bounds.l_hw_global_ns == 500_000
    assert report.bounds.gaps.capacity_ns == 500_000


def test_reject_invented_dependency_missing_grant_and_wrong_table(table: PrimitiveTable) -> None:
    engine = _engine(Resource("cube", 1.0))
    marker = engine.submit("zero")
    engine.submit("tiny", {"cube": 1.6e-6}, after=marker)
    engine.advance()
    trace = engine.execution_trace()
    first, second = trace.tasks
    with pytest.raises(ModelingError, match="cyclic"):
        ModelingExecution(replace(trace, tasks=(replace(first, predecessors=(first.sequence,)), second)), table)
    with pytest.raises(ModelingError, match="invalid_predecessor"):
        ModelingExecution(replace(trace, tasks=(replace(first, predecessors=(12345,)), second)), table)
    with pytest.raises(ModelingError, match="incomplete_service"):
        ModelingExecution(replace(trace, tasks=(first, replace(second, grants=()))), table)
    with pytest.raises(ModelingError, match="primitive_table_mismatch"):
        ModelingExecution(replace(trace, primitive_table_sha256="0" * 64), table)


def test_sub_nanosecond_stages_aggregate_before_rounding(table: PrimitiveTable) -> None:
    engine = _engine(Resource("cube", 1.0))
    term = engine.submit("tiny", {"cube": 0.4e-6})
    for _ in range(9):
        term = engine.submit("tiny", {"cube": 0.4e-6}, after=term)
    report = build_modeling_report(_capture(engine, table))
    assert report.t_sim_ns == report.bounds.l_hw_global_ns == 4
    assert dict(report.attribution.by_resource_ns)[Bottleneck.CUBE] == 4


def test_mixed_denominators_are_rounded_once_per_row(table: PrimitiveTable) -> None:
    engine = _engine(Resource("simt", 1.0))
    term = engine.submit("first", {"simt": 0.125e-6})
    for demand in (0.375e-6, 0.2e-6, 0.3e-6):
        term = engine.submit("fraction", {"simt": demand}, after=term)
    execution = _capture(engine, table)
    assert build_bounds(execution).resources[0].installed_ns == 1


def test_same_demand_keeps_distinct_cap_and_placement_quanta(table: PrimitiveTable) -> None:
    engine = _engine(Resource("simt", 4.0, units=4))
    first = engine.submit("capped", {"simt": 1.0}, placement={"simt": (0, 1)}, caps={"simt": 1.0})
    second = engine.submit("half", {"simt": 1.0}, placement={"simt": (0, 1)}, caps={"simt": 4.0}, after=first)
    end = engine.submit("full", {"simt": 1.0}, caps={"simt": 4.0}, after=second)
    engine.set_execution_terminals((end,))
    execution = _capture(engine, table)
    assert execution.tasks is execution.trace.tasks
    bounds = build_bounds(execution)
    assert bounds.critical_path_ns == 1_750_000
    assert bounds.resources[0].installed_ns == 750_000


def test_device_problem_excludes_delays_and_cross_rank_serialization(table: PrimitiveTable) -> None:
    first_row, peer_row = "die:0:scalar", "die:1:scalar"
    engine = _engine(Resource(first_row, 1.0), Resource(peer_row, 1.0))
    first = engine.submit("first", {first_row: 1.0}, latency=3.0)
    second = engine.submit("second", {first_row: 2.0}, after=first)
    engine.submit("peer", {peer_row: 4.0}, after=second, release=8.0)
    execution = _capture(engine, table)
    program, dag = build_device_problem(execution, device_ranks=(0, 1))
    assert program.global_work == (3_000_000, 4_000_000)
    assert dag.node_quantum_ns == (1_000_000, 2_000_000, 4_000_000)
    assert solve_checked_critical_path(dag)[2] == 4_000_000
    local, chain = build_device_problem(execution, device_ranks=(0,))
    assert local.global_work == (3_000_000,)
    assert solve_checked_critical_path(chain)[2] == 3_000_000
    with pytest.raises(ModelingError, match="device_work_missing"):
        build_device_problem(execution, device_ranks=(3,))
    engine.close()


def test_trace_paths_preserve_fifo_ties_and_arbitrary_precision(
    table: PrimitiveTable, monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine(Resource("cube", 1.0))
    try:
        first = engine.submit("first", latency=1.0)
        child = engine.submit("child", latency=1.0, after=first)
        other = engine.submit("other", latency=2.0)
        end = engine.submit("end", latency=1.0, after=(child, other))
        engine.advance()
        trace = engine.execution_trace()
    finally:
        engine.close()
    # A valid topological order can differ from the FIFO order of ready nodes.
    events = first, child, other, end
    indexed = {task.sequence: task for task in trace.tasks}
    tasks = tuple(indexed[event.sequence] for event in events)
    execution = ModelingExecution(replace(trace, tasks=tasks), table)
    monkeypatch.setenv("MINDIE_SIM_ACCEL", "python")
    reference = build_bounds(execution)
    assert reference.critical_task_ids == (other.sequence, end.sequence)
    monkeypatch.setenv("MINDIE_SIM_ACCEL", "c")
    assert build_bounds(execution) == reference
    indices = {task.sequence: i for i, task in enumerate(tasks)}
    zero = (0,) * len(tasks)
    assert trace_paths_native(tasks, indices, zero, zero).value == (0, (first.sequence,), 0)
    assert trace_paths_native(tasks, indices, (1, 1, 2, 1), (1, 4, 2, 1)).value == (
        3, (other.sequence, end.sequence), 6,
    )
    assert not trace_paths_native(tasks, indices, zero, (0, 0, 0, 1 << 64)).present
