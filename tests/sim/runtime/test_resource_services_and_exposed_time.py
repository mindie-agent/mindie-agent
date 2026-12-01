# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared-capacity services, physical traffic conservation, and exposed time.

[Role]
  Pin the numerical resource laws behind the runtime: declared HBM service
  curves and shared-capacity scheduling, GM cacheline supply, matrix hierarchy
  reuse (shared HBM fill vs private MTE2 refill), M2 physical traffic
  conservation, and four-clock max-plus exposed-time attribution.
[Invariants]
  * A curve extrapolates only through declared physics, never a latency floor;
    a fixed owner cannot borrow an idle sibling's bandwidth.
  * Work is conserved per physical resource and per clock bucket; percentages
    use ``math.fsum`` with a deterministic residual assignment.
  * Every expected time/byte count is hand-derived from declared rates, knots
    or datasheet supply; no prediction is read back as its own expectation.
[Timeouts & Locks] Pure in-memory Engine/observer runs; no threads or locks.
[Side-Effect Policy] No filesystem, environment or network writes.
"""
from __future__ import annotations

from dataclasses import replace
import math
from types import SimpleNamespace

import pytest

from mindie_agent.sim import operator_costs
from mindie_agent.sim.backends import parse_hardware
from mindie_agent.sim.backends.ascend import materialize, profiles
from mindie_agent.sim.catalog.ops import gemm_op
from mindie_agent.sim.catalog.quant import quant_preset
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.prediction.operators.attention.batch_prefix_attention import apply_attention_prefix_reads
from mindie_agent.sim.prediction.network.cost import CostModel
from mindie_agent.sim.prediction.engine import Engine, Resource
from mindie_agent.sim.prediction import memory_traffic as traffic
from mindie_agent.sim.prediction.network import (
    exposed_breakdown as eb, exposed_program as exposed,
    resource_attribution as attribution, roofline_graph as roof)
from mindie_agent.sim.prediction.execution.runner import Execution
from mindie_agent.sim.prediction.operators.matrix.matrix import TiledMatmul
from mindie_agent.sim.prediction.mechanism import (
    Geometry as PlanGeometry, Work)
from mindie_agent.sim.prediction.operator_analysis import target_operators
from mindie_agent.sim.prediction.operators.kda.kda_recurrent import Params, summarize_work
from mindie_agent.sim.prediction.physical_recipe_base import Phase, _phase_amounts
from mindie_agent.sim.prediction.operators.recipe_book import build_recipe_book, recipe_book_from_mapping
from mindie_agent.sim.prediction.program import KernelProgram, RecipeContext, Stage
from mindie_agent.sim.prediction.runtime import exposed_intervals as intervals
from mindie_agent.sim.prediction.runtime.exposed_observer import ExposedObserver
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.operators import IterationWork, OpSpec
from mindie_agent.sim.schema.physical_mechanisms import MemoryHierarchySpec
from mindie_agent.sim.schema.workload import IterationPlan, RequestView

from _support.hardware import hardware_case

pytestmark = pytest.mark.tier0

M2_SKU = "Ascend950DT_9582"
CACHELINE_SKU, CACHELINE_ROLE = "Ascend950PR_958b", "gm_hbm_cacheline_128b"
REFILL_MODEL = "deepseek-v3.2"
CACHELINE_RATE = 488281250.0
SHARED_PREFIX_ROWS, QUERY_ROWS, SHARED_ROW_BYTES = 4096, 1024, 1024
QO_BYTES = 16 * 1024 * 1024

def execute(ops, recipe, raw=None, release_ms=0):
    parsed = parse_case(raw or hardware_case())
    execution = Execution(parsed, CostModel(parsed),
                          recipes=build_recipe_book({"copy": recipe}), trace_limit=200)
    plan = IterationPlan((RequestView("r", 1, 0, True, "prefill"),))
    step = execution.add(IterationWork(tuple(ops), plan, 1, 1, 1, None, "prefill",
                                       "resource_service_control"), 0, release_ms)
    execution.engine.advance(until=(step.completion,))
    return step, execution

def copy_row(operations, recipe, raw=None, **kwargs):
    return operator_costs(raw or hardware_case(), tuple(operations),
                          recipes=build_recipe_book({"copy": recipe}), **kwargs)["operators"][0]


def cacheline_run(lines, *, owner=0):
    device = parse_hardware({"backend": "ascend", "sku": M2_SKU,
                                    "num_devices": 1, "device": {}}).dies[0]
    rates = {name: float(rate) / 1000.0 for name, rate in device.rates}
    units = {name: int(device.units(name)) for name in rates}
    engine = Engine([Resource(name, rate, units=units[name]) for name, rate in rates.items()])
    context = RecipeContext(None, {}, {name: name for name in rates}, rates, 64,
                            resource_units=units)
    work = Work(resources={CACHELINE_ROLE: lines})
    done = KernelProgram((Stage("line", context.bind(work),
                                placement=context.owned(owner, 64, work.resources)),)).start(
        engine, "line", engine.submit("ready", release=0))
    engine.advance(until=(done,))
    return done.time * 1e6, engine.serviced, device

def matrix_execution(m, n, k, *, tile=(1, 1, 1), reuse=True, mte2_rate=100,
                     hbm_rate=100, quant="bf16", cores=2):
    operation = gemm_op(op_id="matrix", deps=(), stage=0, layer=0, requests=(),
                        m=m, n=n, k=k,
                        quant=QuantSpec("bf16") if quant == "bf16" else quant_preset(quant),
                        category="dense_mlp", phase="prefill")
    rates = {"cube": 100, "hbm": hbm_rate, "mte2": mte2_rate, "mte3": 100}
    if operation.vector_ops:
        rates["vector"] = 100
    names = {name: name for name in rates}
    units = {"cube": cores, "hbm": 1, "mte2": cores, "mte3": cores, "vector": cores}
    engine = Engine([Resource(name, rate, units=units[name]) for name, rate in rates.items()])
    context = RecipeContext(
        operation, {"cube": operation.flops,
                    **({"vector": operation.vector_ops} if operation.vector_ops else {})},
        names, rates, cores, resource_units=units)
    done = TiledMatmul(*tile, slots=2, reuse_inputs=reuse, reuse_weights=reuse).lower(
        context).start(engine, "matrix", engine.submit("ready"))
    engine.advance(until=(done,))
    return engine, done.time

def mechanism_op(family="elementwise", recipe="residual_add", shape=(8, 7168)):
    return OpSpec("op", family, "decode", 0, 0, ("r",), shape, shape, shape, shape,
                  recipe=recipe, dtype="bf16")

def exposed_table():
    roofline = eb.roofline_clocks
    return (
        (roofline(cube_ms=10, vector_ms=0, memory_ms=4, communication_ms=0), 10, (10, 0, 0, 0)),
        (roofline(cube_ms=4, vector_ms=0, memory_ms=10, communication_ms=0), 10, (4, 0, 6, 0)),
        (eb.advance_clocks((eb.cube_clocks(4),), eb.vector_clocks(3)), 7, (4, 3, 0, 0)),
        (eb.join_clocks((eb.cube_clocks(4), eb.vector_clocks(7))), 7, (4, 3, 0, 0)),
        (eb.join_clocks((eb.communication_clocks(3),
                      roofline(cube_ms=5, vector_ms=0, memory_ms=7, communication_ms=0))),
         7, (5, 0, 2, 0)),
        (eb.advance_clocks((eb.control_clocks(2),),
                        roofline(cube_ms=5, vector_ms=0, memory_ms=3, communication_ms=0)),
         7, (5, 2, 0, 0)),
    )







@pytest.mark.parametrize("lines", (1, 1025))
def test_gm_cacheline_supply_matches_the_declared_hbm_share(lines):
    elapsed, serviced, device = cacheline_run(lines)
    # One 128 B line at 488.28125 lines/us costs exactly 1e9/rate us.
    assert elapsed == pytest.approx(lines * 1e9 / CACHELINE_RATE, rel=1e-12)
    assert serviced.get(CACHELINE_ROLE) == lines and sum(serviced.values()) == lines
    assert float(dict(device.rates)[CACHELINE_ROLE]) == 31250000000.0
    assert device.units(CACHELINE_ROLE) == 64
    assert dict(device.work_units)[CACHELINE_ROLE] == "cachelines"
    for unpriced in ("scalar_gm_access", "scalar_alu_issue"):
        assert unpriced not in dict(device.rates)
    # One equal per-AIV HBM share: 1025 lines take 5.9977 us on one AIV.
    profile = profiles()[CACHELINE_SKU]["device"]
    service = profile["compute_arch"]["instruction_services"][CACHELINE_ROLE]
    owners, hbm = profile["resource_units"]["vector"], profile["rates"]["hbm"]
    assert service["per_owner_rate"] == pytest.approx(hbm / (128 * owners))
    assert 1025 / service["per_owner_rate"] * 1e9 == pytest.approx(5997.7, abs=.2)

def test_shared_hbm_hits_preserve_private_copies_without_hiding_a_bottleneck():
    shared, _ = matrix_execution(1, 2, 1)
    uncached, _ = matrix_execution(1, 2, 1, reuse=False)
    # BF16 A is 2 B and B is 4 B. Each of two owners needs its own 2 B A and
    # 2 B B, even when the shared cache fetches A from HBM once.
    assert all((shared.serviced == {"cube": 4, "hbm": 10, "mte2": 8, "mte3": 4}, uncached.serviced == {"cube": 4, "hbm": 12, "mte2": 8, "mte3": 4}))
    shared, shared_ms = matrix_execution(1, 2, 1, mte2_rate=2)
    uncached, uncached_ms = matrix_execution(1, 2, 1, reuse=False, mte2_rate=2)
    # Four local bytes per owner at 1 B/ms, then 4 FLOP/100 and 4 B/100.
    assert all((shared_ms == uncached_ms == pytest.approx(4.08), shared.serviced["hbm"] < uncached.serviced["hbm"]))
    _, limited_shared = matrix_execution(1, 2, 1, hbm_rate=2)
    _, limited_uncached = matrix_execution(1, 2, 1, reuse=False, hbm_rate=2)
    assert limited_shared == pytest.approx(5.04) and limited_uncached == pytest.approx(6.04)

def test_tail_tiles_and_packed_scales_stay_in_their_memory_boundaries():
    shared, _ = matrix_execution(3, 5, 7, tile=(2, 3, 4))
    uncached, _ = matrix_execution(3, 5, 7, tile=(2, 3, 4), reuse=False)
    # Two M tiles and two N tiles include both tails; K panels add no whole
    # operand duplicate in this declared tile model.
    activation, weight, output = 3 * 7 * 2, 5 * 7 * 2, 3 * 5 * 2
    local_reads = 2 * activation + 2 * weight
    assert [shared.serviced["mte2"], uncached.serviced["mte2"]] == pytest.approx(
        [local_reads] * 2)
    assert shared.serviced["hbm"] == pytest.approx(activation + weight + output)
    assert uncached.serviced["hbm"] == pytest.approx(local_reads + output)
    assert [shared.serviced["cube"], uncached.serviced["cube"]] == pytest.approx(
        [2 * 3 * 5 * 7] * 2)
    shared, _ = matrix_execution(2, 4, 3, tile=(1, 2, 3), quant="w8a8_int8")
    uncached, _ = matrix_execution(2, 4, 3, tile=(1, 2, 3), reuse=False, quant="w8a8_int8")
    # INT8 A 6 B plus two FP32 activation scales 8 B; B 12 B plus a BF16
    # per-channel runtime weight scale 8 B; BF16 output 16 B.
    activation, packed_weight, output = 14, 20, 16
    assert all((shared.serviced["hbm"] == activation + packed_weight + output, shared.serviced["mte2"] == 2 * activation + 2 * packed_weight))
    assert all((uncached.serviced["hbm"] == 2 * activation + 2 * packed_weight + output, shared.serviced["mte2"] == uncached.serviced["mte2"]))
    assert shared.serviced["vector"] == uncached.serviced["vector"] == 4 * 2 * 4

def test_traffic_plans_conserve_shared_prefix_and_selected_rows():
    machine = parse_hardware(materialize(
        {"backend": "ascend", "sku": M2_SKU, "num_devices": 8, "ranks_per_node": 8}))
    die, pair = machine.dies[0], next(
        link for link in machine.links if "d2d_intra_node" in link.channel)
    # L2 128 MiB, 256x256 base tile, and 0.85 of the 56 TB/s per-pair service.
    assert (die.physical_mechanisms.memory_hierarchy.l2_capacity_bytes,
            (256, 256) in die.physical_mechanisms.matrix.base_tiles) == (134217728, True)
    assert (pair.semantics, pair.capacity_bytes_per_ms,
            pair.peak_capacity_bytes_per_ms) == ("per_pair", 47_500_000, 56_000_000)
    with pytest.raises(ModelingError, match="unmodeled_operator_mechanism"):
        build_recipe_book().select(mechanism_op(family="unmodeled_test", recipe="unknown"))
    hierarchy, spec = MemoryHierarchySpec(134217728, 0.75, 128, True, {}), traffic.AttentionAccessSpec
    dense = traffic.plan_attention_traffic(
        spec(q_lengths=(128,), context_lengths=(4096,), unique_rows=4224,
             refill_rows=8192, row_bytes=576, phase="prefill"),
        hierarchy, traffic.AttentionSchedule(query_tile=128))
    assert (dense.hbm_read_bytes, dense.private_refill_bytes,
            dense.l2_hit_bytes) == (4224 * 576, 8192 * 576, (8192 - 4224) * 576)
    sparse = traffic.plan_attention_traffic(
        spec(q_lengths=(1,), context_lengths=(32768,), unique_rows=32768,
             refill_rows=2048, selected_rows=2048, row_bytes=576,
             phase="decode", topk=2048), hierarchy, traffic.AttentionSchedule())
    assert (sparse.hbm_read_bytes, sparse.residency_basis) == (
        2048 * 576, "unknown_dynamic_topk_per_query_gather")
    prefix = traffic.plan_index_key_traffic(
        traffic.IndexAccessSpec(query_rows=4, prefix_tokens=4096,
                                private_tokens=(128, 128, 128, 128), row_bytes=576),
        hierarchy, traffic.IndexSchedule(batch_tile=True))
    assert prefix.hbm_read_bytes == (4096 + 512) * 576 and prefix.l2_hit_bytes > 0
    work = summarize_work(Params.parse({
        "lengths": (1,), "heads": 4, "key_heads": 2, "dk": 128, "dv": 128,
        "dtype": "bf16", "state_dtype": "fp32"}), PlanGeometry(
            32, {"vector": 64, "mte2_aiv": 64, "mte2_aic": 32, "mte3": 64},
            {"ub": 253952}, {"ub": 64}))
    assert work.resources["hbm"] > 0 and work.resources["vector"] > 0
    assert work.resources["mte2_aiv"] > 0

def test_critical_path_link_and_exposed_hbm_are_raw():
    graph = roof.PhysicalWorkGraph((
        roof.PhysicalWorkNode("load", hbm_ms=10.0),
        roof.PhysicalWorkNode("compute", cube_ms=20.0, predecessors=("load",))))
    result = roof.critical_path_roofline(
        graph, roof.RooflineTargets(cube=0.8, vector=0.8, hbm=0.8, link=0.8))
    assert all((math.isclose(result.critical_path_ideal_ms, 30.0), result.physical_ideal_ms >= 30.0))
    assert result.target_duration_ms >= result.physical_ideal_ms
    repeated = roof.graph_from_occurrences(tuple(
        {"id": f"copy{index}", "hbm_ms": 1.0,
         "predecessors": (() if index == 0 else (f"copy{index - 1}",))} for index in range(3)))
    total = roof.critical_path_roofline(
        repeated, roof.RooflineTargets(cube=1.0, vector=1.0, hbm=1.0, link=1.0))
    assert all((total.critical_path_ideal_ms == pytest.approx(3.0), total.resource_totals["hbm"] == pytest.approx(3.0)))
    utilization = roof.link_utilization({"link:a": 120.0}, {"link:a": 100.0}, 1.0)
    assert math.isclose(utilization.maximum, 1.2) and utilization.violations == ("link:a",)
    assert attribution.estimate_exposed_hbm(
        10.0, 8.0, 4.0, cube_cover_fraction=0.5, vector_cover_fraction=0.5) == 4.0
    serial = roof.graph_from_occurrences((
        {"id": "cube", "cube_ms": 1.0, "predecessors": ()},
        {"id": "memory", "hbm_ms": 1.0, "predecessors": ("cube",)}))
    attributed = attribution.attribute_stage_dag(serial, duration_ms=2.0)
    assert attributed["available"] is True
    assert attributed["buckets"]["cube"]["exposed_ms"] == pytest.approx(1.0)
    assert attributed["buckets"]["hbm"]["exposed_ms"] == pytest.approx(1.0)
    assert attributed["terminal_clocks"].all_ms == pytest.approx(2.0)

def test_shared_prefix_and_asymmetric_link_work_are_not_redistributed():
    views = tuple(SimpleNamespace(
        request_id=str(i), q_len=QUERY_ROWS, context=SHARED_PREFIX_ROWS,
        prefix_tokens=SHARED_PREFIX_ROWS, prefix_key="shared",
        kv_len=SHARED_PREFIX_ROWS + QUERY_ROWS, phase="prefill") for i in range(2))
    q_read = out_write = QO_BYTES // 2
    kv_precharged = 2 * (SHARED_PREFIX_ROWS + QUERY_ROWS) * SHARED_ROW_BYTES
    shape = (QUERY_ROWS, SHARED_PREFIX_ROWS + QUERY_ROWS, 1, 1)
    operation = OpSpec("attention", "attention", "prefill", 0, 0, ("r",), shape, shape,
                       shape, shape, hbm_bytes=kv_precharged + QO_BYTES,
                       mte2_bytes=kv_precharged + q_read, mte3_bytes=out_write,
                       recipe="flash_attention")
    updated = apply_attention_prefix_reads(
        operation, views=views, sweeps_by_view=(SHARED_PREFIX_ROWS + QUERY_ROWS,) * 2,
        shared_sweeps_by_view=(SHARED_PREFIX_ROWS,) * 2, row_bytes=SHARED_ROW_BYTES,
        layer_index=0, runtime=SimpleNamespace(prefix_cache_mode="shared",
                                               prefix_read_mode="auto"),
        kernel_reuse="tile", allow_recipe_rebind=False,
        kv_hbm_bytes=kv_precharged, kv_mte2_bytes=kv_precharged)
    cold_kv = (SHARED_PREFIX_ROWS + 2 * QUERY_ROWS) * SHARED_ROW_BYTES
    # Replacement unions the external fill but keeps query/output traffic and
    # every per-tile MTE2 refill.
    assert (updated.hbm_bytes, updated.hbm_bytes - cold_kv) == pytest.approx(
        (cold_kv + QO_BYTES, QO_BYTES))
    assert updated.mte3_bytes == pytest.approx(out_write)
    assert updated.mte2_bytes == pytest.approx(kv_precharged + q_read)
    context = SimpleNamespace(
        op=OpSpec("collective", "allreduce", "decode", 0, 0, (), (), (), (), ()),
        work={"link:a": 9_000_000.0, "link:b": 1_000_000.0},
        resource_names={"link": "link"})
    amounts = _phase_amounts(context, (Phase("first", {"link": 0.5}),
                                      Phase("second", {"link": 0.5})))
    # Each physical resource conserves its own work; neither link is rescaled.
    assert (amounts[0]["link:a"], amounts[1]["link:a"]) == pytest.approx(
        (4_500_000.0, 4_500_000.0))
    assert (amounts[0]["link:b"], amounts[1]["link:b"]) == pytest.approx((500_000.0, 500_000.0))
    assert (sum(row.get("link:a", 0.0) for row in amounts),
            sum(row.get("link:b", 0.0) for row in amounts)) == pytest.approx((9e6, 1e6))

def test_split_pipes_receive_private_refill_service():
    case = parse_case(compose_case(REFILL_MODEL, hardware=M2_SKU, tp=8, ep=1, dp=1, pp=1,
                                   layers=1, prompt_tokens=512, output_tokens=2,
                                   concurrency=1))
    operations = target_operators(case, phase="decode", tokens=1, context=4096,
                                  sequences=1, scope="body")
    attention = next(item for item in operations if item.family == "attention")
    traffic = dict(dict(attention.metadata)["attention_traffic_plan"])
    assert attention.mte2_bytes >= traffic["private_refill_bytes"]
    row = operator_costs(case, (attention,), input_ready_ms=7)["operators"][0]
    assert row["serviced"]["mte2_aic@r0:s0"] == pytest.approx(attention.mte2_bytes)
    norm = next(
        item for item in operations
        if item.family in {"rmsnorm", "add_rmsnorm", "rmsnorm_quant", "add_rmsnorm_quant"}
    )
    norm_row = operator_costs(case, (norm,), input_ready_ms=7)["operators"][0]
    assert norm_row["serviced"].get("mte2_aiv@r0:s0", 0.0) > 0.0

@pytest.mark.parametrize("clocks,duration,expected", exposed_table())
def test_exposed_table_examples_conserve_four_clocks(clocks, duration, expected):
    values = eb.finish_breakdown(clocks, duration_ms=duration,
                              boundary="device_step")["exposed_breakdown_ms"]
    assert tuple(values[name] for name in
                 ("cube", "vector", "memory", "communication")) == pytest.approx(expected)

def test_zero_unavailable_and_invalid_clock_results_are_explicit():
    clocks = eb.roofline_clocks(cube_ms=3.0, vector_ms=5.0, memory_ms=7.0,
                               communication_ms=11.0)
    result = eb.finish_breakdown(clocks, duration_ms=11.0, boundary="device_step",
                                 control_ms=2.0, opaque_control_ms=1.0)
    values, percentages = result["exposed_breakdown_ms"], result["exposed_breakdown_pct"]
    assert math.fsum(values.values()) == pytest.approx(11.0)
    assert math.fsum(percentages.values()) == pytest.approx(
        100.0, abs=eb.ATTRIBUTION_PERCENT_TOLERANCE)
    assert all(value >= 0 for value in values.values())
    basis = result["exposed_breakdown_basis"]
    assert basis["vector_control_ms"] == 2.0 and basis["opaque_control_ms"] == 1.0
    assert basis["counterfactual_speedup"] is False
    zero = eb.finish_breakdown(eb.ExposedClocks(0, 0, 0, 0), duration_ms=0,
                            boundary="device_step")
    assert all((set(zero["exposed_breakdown_ms"].values()) == {0}, zero["exposed_breakdown_basis"]["available"] is True))
    unavailable = eb.unavailable_breakdown("operator_only", boundary="operator_sum")
    assert all((unavailable["exposed_breakdown_ms"] is None, unavailable["exposed_breakdown_basis"]["available"] is False))
    assert unavailable["exposed_breakdown_basis"]["reason"] == "operator_only"
    with pytest.raises(ModelingError, match="clock_mismatch"):
        eb.finish_breakdown(eb.cube_clocks(5), duration_ms=10, boundary="device_step")
    with pytest.raises(ModelingError, match="clock_order_invalid"):
        eb.ExposedClocks(1, 2, 0, 0)
    with pytest.raises(ModelingError, match="clock_invalid"):
        eb.ExposedClocks(-1, 0, 0, 0)
    clocks = eb.roofline_clocks(cube_ms=2, vector_ms=0, memory_ms=3, communication_ms=0)
    with pytest.raises(ModelingError, match="clock_mismatch"):
        eb.finish_breakdown(clocks, duration_ms=10, boundary="device_step")
    even = eb.ExposedClocks(3.0, 3.0, 3.0, 3.0)
    first = eb.finish_breakdown(even, duration_ms=3.0, boundary="device_step")
    second = eb.finish_breakdown(even, duration_ms=3.0, boundary="device_step")
    assert first == second and first["exposed_breakdown_pct"]["cube"] == pytest.approx(100.0)

def test_serial_parallel_and_control_program_attribution():
    observer = ExposedObserver()
    observer.begin_scope("serial", 0)
    serial = observer.finish_scope("serial", observer.program_scope("serial", 0, (
        exposed.StageDescriptor("cube", cube_ms=4), exposed.StageDescriptor("vector", vector_ms=3))))
    assert serial["exposed_breakdown_ms"] == {
        "cube": 4.0, "vector": 3.0, "memory": 0.0, "communication": 0.0}
    observer = ExposedObserver()
    observer.begin_scope("parallel", 0, inputs={"cube": None, "vector": None})
    D = exposed.StageDescriptor
    observer.on_submit("cube", declaration=D("cube", cube_ms=4))
    observer.on_submit("vector", declaration=D("vector", vector_ms=7))
    observer.on_resolve("cube", moment_ms=4)
    observer.on_resolve("vector", moment_ms=7)
    joined = observer.finish_scope("parallel", ("cube", "vector"))
    assert all((joined["exposed_breakdown_ms"]["cube"] == pytest.approx(4), joined["exposed_breakdown_ms"]["vector"] == pytest.approx(3)))
    observer = ExposedObserver()
    observer.begin_scope("control", 0)
    control = observer.finish_scope("control", observer.program_scope("control", 0, (
        exposed.StageDescriptor("control", control_ms=2, opaque_control_ms=1),
        exposed.StageDescriptor("coupled", cube_ms=5, memory_ms=3))))
    basis = control["exposed_breakdown_basis"]
    assert basis["vector_control_ms"] <= control["exposed_breakdown_ms"]["vector"]
    assert all((basis["opaque_control_ms"] <= control["exposed_breakdown_ms"]["vector"], basis["method"] == "ordered_critical_span_v1"))
    class Program:
        stages = tuple(SimpleNamespace(work=work, latency=0.0, after=after, coupled=False)
                       for work, after in (({"cube": 100.0}, ()), ({"hbm": 100.0}, ("c0",))))
    rates = {"cube": 100.0, "hbm": 50.0}
    assert [item.role for item in exposed.program_descriptors(Program(), rates)] == ["cube", "memory"]
    declarations = exposed.declarations_from_program(Program(), rates)
    assert all((declarations[0]["cube_ms"] == pytest.approx(1.0), declarations[1]["memory_ms"] == pytest.approx(2.0)))

def test_service_intervals_and_periodic_skips_share_one_clock_law():
    interval = intervals.interval_clocks(delivered_work={"hbm": 100.0, "cube": 100.0},
                               offered_capacities={"hbm": 25.0, "cube": 100.0})
    assert interval.clocks.cube_ms == pytest.approx(1.0)
    assert (interval.clocks.without_communication_ms
            - interval.clocks.compute_ms) == pytest.approx(3.0)
    blocked = intervals.interval_clocks(delivered_work={"hbm": 100.0}, offered_capacities={"hbm": 0.0})
    assert blocked.blockers == ("hbm",) and blocked.clocks.all_ms == 0
    assert intervals.residual_capacity({"hbm": 100.0}, {"hbm": 30.0}) == {"hbm": 70.0}
    assert all((intervals.service_role("link:fabric") == "communication", intervals.service_role("memory@r0") == "memory"))
    clocks, control, opaque = intervals.bind_interval(interval=blocked, control_ms=2.0, opaque_control_ms=1.0)
    assert all((clocks.compute_ms - clocks.cube_ms == pytest.approx(2.0), control == 2.0 and opaque == 1.0))
    with pytest.raises(ModelingError, match="control_invalid"):
        intervals.bind_interval(interval=interval, control_ms=-1.0)
    observer = ExposedObserver(max_events=8)
    observer.begin_scope("periodic", 0)
    for index in range(20):
        observer.on_submit(f"extra{index}", declaration=exposed.StageDescriptor("cube", cube_ms=1))
    observer.on_submit("stage0", declaration=exposed.StageDescriptor(
        "coupled", cube_ms=2, vector_ms=3, memory_ms=1))
    observer.on_periodic_skip(
        correspondence={"stage0": "stage0"}, repeat=3,
        clock_delta={"all_ms": 3, "without_communication_ms": 3, "compute_ms": 3,
                     "cube_ms": 2})
    result = observer.finish_scope("periodic", "stage0")
    assert all((len(observer.scope_events("periodic")) <= 8, result["exposed_breakdown_basis"]["periodic_skips"] == 3))
    assert sum(result["exposed_breakdown_ms"].values()) == pytest.approx(
        result["exposed_breakdown_basis"]["duration_ms"])


def test_active_die_calibration_cohort_reuse_async_release_and_pd_l2_isolation():
    from _support.axes import REPRESENTATIVE_SKUS
    from _support.memory_cases import case as mem_case, linear_work as mem_linear
    from mindie_agent.sim import graph_costs
    from mindie_agent.sim.prediction.call_builders import build_aclnn_call
    from mindie_agent.sim.prediction.execution.cohort_reuse import prepare_cohort_graphs
    from mindie_agent.sim.prediction.runtime.l2_residency import (
        RawDieL2Bytes, resolve_engine_admission_view,
    )
    from mindie_agent.sim.prediction.structure import parse_case
    from mindie_agent.sim.schema.operators import OpSpec
    from mindie_agent.sim.schema.workload import IterationPlan, RequestView

    # Idle spare die (different HBM or SKU) must not disable calibrated primitive binding on active die.
    base = compose_case(
        "qwen3-32b", REPRESENTATIVE_SKUS["a5"], layers=1, tp=1, dp=1,
        num_devices=1, prompt_tokens=1, output_tokens=1,
    )
    hw = parse_case(base).machine.to_dict()
    active_dev = hw["devices"][0]
    spare_dev = {**active_dev, "rank": 1, "package": 1, "memory_bytes": active_dev["memory_bytes"] // 2}
    other_sku_dev = {**spare_dev, "sku": REPRESENTATIVE_SKUS["a3"]}
    mm = build_aclnn_call({"api": "aclnnMatmul", "m": 16, "n": 1024, "k": 1024})
    d_active = graph_costs(parse_case({**base, "machine": {**hw, "devices": [active_dev]}}), mm.ops, recipes=mm.recipes, isolated=False)["duration_ms"]
    d_spare = graph_costs(parse_case({**base, "machine": {**hw, "devices": [active_dev, spare_dev]}}), mm.ops, recipes=mm.recipes, isolated=False)["duration_ms"]
    d_mixed = graph_costs(parse_case({**base, "machine": {**hw, "sku": "mixed", "devices": [active_dev, other_sku_dev]}}), mm.ops, recipes=mm.recipes, isolated=False)["duration_ms"]
    assert d_spare == pytest.approx(d_active, rel=1e-12)
    assert d_mixed == pytest.approx(d_active, rel=1e-12)

    # Cohort template reuse rejects swapped producer wiring and mismatched TP rank slots.
    dp_case = parse_case(mem_case(dp=2))
    def mk_op(name, stream, deps=(), **work):
        return OpSpec(name, "vector", "decode", 0, 0, (), (1,), (1,), (1,), (1,), stream=stream, deps=deps, **work)
    g0 = (mk_op("a", "main", vector_ops=1e6), mk_op("b", "aux", hbm_bytes=1000), mk_op("end", "aux", ("a",), hbm_bytes=1e6))
    g1 = (replace(g0[0], op_id="b"), replace(g0[1], op_id="a"), g0[2])
    dur_off = graph_costs(dp_case, prepare_cohort_graphs(dp_case, {0: g0, 1: g1}, reuse="off").graphs[1], isolated=False)["duration_ms"]
    dur_auto = graph_costs(dp_case, prepare_cohort_graphs(dp_case, {0: g0, 1: g1}, reuse="auto").graphs[1], isolated=False)["duration_ms"]
    assert dur_auto == pytest.approx(dur_off, rel=1e-12)
    tp_dp_case = parse_case(mem_case(dp=2, tp=2))
    slot_g0 = (mk_op("x", "main", ("input@r0",), vector_ops=1e4),)
    slot_g1 = (mk_op("x", "main", ("input@r3",), vector_ops=1e4),)
    slot_prep = prepare_cohort_graphs(tp_dp_case, {0: slot_g0, 1: slot_g1}, reuse="auto")
    assert slot_prep.template_reused is False and slot_prep.graphs[1][0].deps == ("input@r3",)

    # Async schedule preparation still enforces batch release_ms.
    async_raw = mem_case()
    async_raw["runtime"]["async_scheduling"] = True
    async_case = parse_case(async_raw)
    def mk_work(step_idx):
        plan = IterationPlan((RequestView("r", 1, 4 + step_idx, True, "decode"),), iteration=step_idx)
        return mem_linear(plan, async_case.model, async_case.runtime, async_case.machine)
    times = []
    for prep in (False, True):
        ex = Execution(async_case, CostModel(async_case),
                       recipes=recipe_book_from_mapping(async_case.runtime.kernels))
        ex.engine.advance(until=(ex.add(mk_work(0), 0, 0).completion,))
        if prep:
            ex.prepare_next(0)
        batch = ex.add(mk_work(1), 0, 100)
        ex.engine.advance(until=(batch.completion,))
        times.append(batch.device_complete.time)
    assert times[0] == pytest.approx(101.0) and times[1] == pytest.approx(101.0)

    # Shared PD Engine isolates decode AdmissionMemoryView and registers decode dies.
    p_case = parse_case(mem_case(tp=1))
    d_raw = mem_case(tp=2)
    d_raw["machine"]["devices"] = [{"rank": 2}, {"rank": 3}]
    for link in d_raw["machine"].get("links", []):
        link["members"] = [2, 3]
    d_case = parse_case(d_raw)
    shared = Engine([])
    p_ex = Execution(p_case, CostModel(p_case),
                     recipes=recipe_book_from_mapping(p_case.runtime.kernels),
                     engine=shared, namespace="prefill:")
    d_ex = Execution(d_case, CostModel(d_case),
                     recipes=recipe_book_from_mapping(d_case.runtime.kernels),
                     engine=shared, namespace="decode:")
    assert p_ex.admission_memory_view is shared.admission_memory_view
    assert d_ex.admission_memory_view is not p_ex.admission_memory_view
    assert p_ex.admission_memory_view.pool_namespace == "prefill:"
    assert d_ex.admission_memory_view.pool_namespace == "decode:"
    assert d_ex.admission_memory_view.has_die(2) and d_ex.admission_memory_view.has_die(3)
    assert d_ex._live_admission_memory_view() is d_ex.admission_memory_view
    resolved = resolve_engine_admission_view(shared, die=2, raw_l2=RawDieL2Bytes(1024), pool_namespace="decode:")
    assert resolved is not p_ex.admission_memory_view and resolved.pool_namespace == "decode:"


def test_rank_table_cohort_replay_filtered_precedence_and_exposed_attribution():
    from _support.collective_cases import case as coll_case, exchange
    from _support.operator_cases import declared_case
    from mindie_agent.sim import graph_costs
    from mindie_agent.sim.catalog.ops import comm_op, vector_op
    from mindie_agent.sim.prediction.execution.operator_replay import cohort_operator_costs
    from mindie_agent.sim.prediction.structure import parse_case
    from mindie_agent.sim.schema.operators import OpSpec

    # Explicit rank_table and DP-axis collectives route through cohort replay in both operator_costs and default graph_costs.
    rt_raw = coll_case(dp=2, tp=2, ep=2)
    rt_raw["runtime"].update(
        rank_table=[[0, 2], [1, 3]],
        kernels={"families": {"alltoall": {"kind": "pairwise_collective"}}},
    )
    rt_raw["model"].update(ffn="moe", num_experts=4, top_k=1, moe_intermediate_size=32)
    rt_case = parse_case(rt_raw)
    ex_op = exchange(100, axis="ep")
    book = recipe_book_from_mapping(rt_case.runtime.kernels)
    cohort_ms = cohort_operator_costs(rt_case, {0: ex_op, 1: ex_op}, recipes=book)["duration_ms"]
    replay_sum = operator_costs(rt_case, {0: (ex_op,), 1: (ex_op,)})["operator_sum_ms"]
    rt_graph = graph_costs(rt_case, {0: (ex_op,), 1: (ex_op,)})
    assert cohort_ms == pytest.approx(0.4)
    assert replay_sum == pytest.approx(2 * cohort_ms)
    assert rt_graph["duration_ms"] == pytest.approx(cohort_ms)
    assert rt_graph["isolated"]["operator_sum_ms"] == pytest.approx(2 * cohort_ms)

    dp_coll = coll_case(dp=2, tp=1, ep=1)
    dp_coll["runtime"]["kernels"] = {"families": {"allreduce": {"kind": "ring_collective"}}}
    dp_ar = comm_op(
        op_id="dp_ar", deps=(), stage=0, layer=0, requests=(), phase="decode",
        family="allreduce", recipe="dp_allreduce", link_bytes=100, shape=(16,),
        metadata=(("group_axis", "dp"),),
    )
    dp_op_res = operator_costs(dp_coll, {0: (dp_ar,), 1: (dp_ar,)})
    dp_gr_res = graph_costs(dp_coll, {0: (dp_ar,), 1: (dp_ar,)})
    assert dp_op_res["operator_sum_ms"] == pytest.approx(dp_gr_res["isolated"]["operator_sum_ms"])
    assert dp_gr_res["duration_ms"] > 0.0

    # Filtering timeline_replicas preserves full DAG precedence without false cycles.
    ep_raw = declared_case(dp=2, ep=2)
    ep_raw["model"].update(layers=1, ffn="moe", num_experts=4, top_k=2, moe_intermediate_size=32)
    def mk_ep_graph(rep):
        kw = dict(stage=0, layer=0, requests=(), phase="decode")
        pre = vector_op(op_id=f"p{rep}", deps=(), elements=16, ops_per_element=1, dtype="bf16",
                        family="elementwise", recipe="scale", **kw)
        ag = comm_op(op_id="g", deps=(pre.op_id,), family="allgather", recipe="ep_gather",
                     link_bytes=32, shape=(16,), metadata=(("group_axis", "ep"),), **kw)
        return pre, ag
    full_res = graph_costs(ep_raw, {i: mk_ep_graph(i) for i in range(2)}, timeline_replicas=None)
    sub_res = graph_costs(ep_raw, {i: mk_ep_graph(i) for i in range(2)}, timeline_replicas=(0,))
    assert sub_res["duration_ms"] == pytest.approx(full_res["duration_ms"])
    assert sub_res["bounds"]["precedence"]["duration_ms"] == pytest.approx(full_res["bounds"]["precedence"]["duration_ms"])
    assert {row["replica"] for row in sub_res["timeline"]} == {0}

    # Mixed-precision matrix_flops attributes cube service across all declared precision phases.
    mix_raw = declared_case()
    mix_raw["model"]["layers"] = 1
    mix_raw["machine"]["device"]["compute_peaks"] = {"bf16": 100e9, "fp32": 1e9}
    mix_op = OpSpec(
        "mix", "native_fusion", "decode", 0, 0, (), (1, 1000, 500), (1, 1000, 500), (1,), (1,),
        dtype="bf16", matrix_flops=(("bf16", 1_000_000), ("fp32", 1_000_000)), vector_ops=100_000,
    )
    mix_res = graph_costs(mix_raw, (mix_op,), isolated=False)
    assert mix_res["exposed_breakdown_ms"]["cube"] == pytest.approx(mix_res["duration_ms"])
    assert mix_res["exposed_breakdown_ms"]["vector"] == pytest.approx(0.0)

    # Exposed breakdown selects the critical replica regardless of DP replica numbering or timeline_replicas.
    renum_raw = declared_case(dp=2)
    renum_raw["model"]["layers"] = 1
    def mk_vec(rows):
        return vector_op(op_id="v", deps=(), stage=0, layer=0, requests=(), phase="decode",
                         family="elementwise", recipe="scale", elements=rows, ops_per_element=8, dtype="bf16")
    r_lo = graph_costs(renum_raw, {0: (mk_vec(16),), 1: (mk_vec(128),)}, isolated=False)
    r_hi = graph_costs(renum_raw, {0: (mk_vec(128),), 1: (mk_vec(16),)}, isolated=False)
    r_filt = graph_costs(renum_raw, {0: (mk_vec(16),), 1: (mk_vec(128),)}, isolated=False, timeline_replicas=(0,))
    assert r_lo["exposed_breakdown_ms"] is not None and r_hi["exposed_breakdown_ms"] is not None
    assert r_lo["exposed_breakdown_ms"]["vector"] == pytest.approx(r_hi["exposed_breakdown_ms"]["vector"])
    assert r_filt["exposed_breakdown_ms"] is not None
    assert r_filt["exposed_breakdown_basis"]["replica"] == 1
    assert r_filt["exposed_breakdown_ms"]["vector"] == pytest.approx(r_lo["exposed_breakdown_ms"]["vector"])
    assert [row["replica"] for row in r_filt["timeline"]] == [0]
