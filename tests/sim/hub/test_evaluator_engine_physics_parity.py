# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise Track A against the physical Engine frontier and its settled ledgers."""

from dataclasses import replace

import pytest
from _support.kernel_invocation import seal_kernel_probe
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import api
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.hub.evaluator import (
    _cohort_engine,
    _cold_read_floor,
    _typed_engine,
    build_typed_replay,
    submit_iteration_plan,
)
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir import ResolvedAbiCapability, ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import DTypeCode, ResourceKey, ServiceModeRateEntry
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TensorPortContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    BufferAllocation,
    DeliveryTerm,
    DirectionalHbmAccess,
    LeafExecutionProgram,
    LeafStageSpec,
    LowerBoundFloor,
    PipeCapTerm,
    PipePlacement,
    PipeWorkTerm,
    ResourceWorkTerms,
    SyncEdge,
    TileWaveSpec,
    WavePhaseSpec,
)
from mindie_agent.sim.ir.leaf_specs import MatrixKernelSpec
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.program.pipeline import (
    PipelinePhase,
    PipelineTemplate,
    PipelineTemplateProgram,
)
from mindie_agent.sim.prediction.program.stages import Stage
from mindie_agent.sim.prediction.runtime.accel_build import discover_compiler
from mindie_agent.sim.prediction.runtime.engine import Engine
from mindie_agent.sim.prediction.runtime.leaf_lowering import (
    LoweredLeafProgram,
    lower_leaf_program,
    resolve_leaf_service_modes,
)
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.primitives.loader import CalibratedRateOverlay, load_primitives
from mindie_agent.sim.public.api_support import compile_origin_step
from mindie_agent.sim.schema.device_input import StarsSpec
from mindie_agent.sim.schema.step import StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


def _op(name, stream=0, die=0, **fields):
    abi = ResolvedAbiCapability("gemm", "aclnnMm", True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT)
    return replace(PhysicalKernelOp(
        (die, 0, die, name), (name,), "matrix", abi, (), (), MatrixKernelSpec(),
        0, EMPTY_SLOT, stream, "eager", (), (),
    ), **fields)


def _plan(hw, ops, *, machine=None):
    dies = sorted({op.occurrence_key[2] for op in ops})
    plan = PhysicalKernelPlan("logical", hw, "test", "rewrite", tuple(
        (die, tuple(op for op in ops if op.occurrence_key[2] == die)) for die in dies
    ), (), ())
    return seal_kernel_probe(plan, machine=machine)


def _source(op, stages, *, wave=EMPTY_SLOT, accelerate=False):
    lineage = CaptureAndCalibrationLineage(
        op.occurrence_key, op.source_logical_ids, op.family, "gemm", "aclnnMm", "AIV",
        CaptureEligibility(True, op.capture_mode, "device_kernel"), TheoreticalLowerBound(0, 0, 0),
    )
    return LeafExecutionProgram(
        op.occurrence_key, op.family, "gemm", "periodic_waves" if wave.present else "dag",
        ResourceWorkTerms(), lineage, StreamOverlapContract(op.stream_id, "compute_main"),
        stages=stages, tile_waves=wave.entries, use_c11_wave_accel=accelerate,
    )


def _case():
    return parse_case(compose_case(
        "qwen3-32b", "A5", tp=2, num_devices=2, layers=1,
        admission_mode=_PROBE,
    ))


def _hardware():
    hw = resolve_hardware_env("Ascend910_9382")
    return replace(hw, rate_overlay=EMPTY_SLOT,
                   primitive_binding=replace(hw.primitive_binding, dispatch_envelope=EMPTY_SLOT))


def _port(name, size, *, producer=""):
    return TensorPortContract(
        name, "ND", DTypeCode.UINT8, (size,), (size,), size, size,
        producer_op_id=producer, producer_port_name="output" if producer else "",
    )


def _access(direction, size, *, die=0):
    pipe = "mte2_aiv" if direction == "read" else "mte3"
    return LeafStageSpec("transfer", hbm_accesses=(
        DirectionalHbmAccess(die, direction, size, size, 0, size, 32, size, pipe),
    ), placement=(PipePlacement(pipe, (0,)),))


def test_finite_pipeline_catalog_matches_direct_service() -> None:
    program = PipelineTemplateProgram(PipelineTemplate(
        owner=0,
        slots=1,
        phases=(PipelinePhase("body", (Stage("body", {"framework_dispatch": 4.0}),), 3),),
    ))
    catalog_engine = _typed_engine(_hardware(), ())
    direct_engine = Engine(tuple(catalog_engine.resources.values()), backend=Slot.of("python"))

    for engine in (catalog_engine, direct_engine):
        ready = engine.submit("ready")
        done = program.start(engine, "pipeline", ready)
        engine.advance(until=(done,))
        assert done.time == 12.0
        assert engine.serviced["framework_dispatch"] == 12.0

    assert catalog_engine.occurrence_metrics
    assert not direct_engine.occurrence_metrics


def test_dirty_eviction_settles_writeback_and_consumer_waits(monkeypatch):
    monkeypatch.setenv("MINDIE_SIM_ACCEL", "python")
    hw = _hardware()
    size = 512
    arch = replace(hw.microarch.value, l2_bytes=size, l2_effective_fraction=1,
                   hbm_read_gbps=1, hbm_write_gbps=0.001, hbm_rw_alpha=1)
    hw = replace(hw, microarch=Slot.of(arch))
    producer = _op("producer", output_ports=(_port("output", size),))
    pressure = _op("pressure", 1, data_deps=("producer",), input_ports=(_port("weight", size),))
    timer = _op("timer", 2, data_deps=("producer",))
    reader = _op("reader", 2, data_deps=("producer",), input_ports=(_port("input", size, producer="producer"),))
    ops = producer, pressure, timer, reader

    def lower(op, hardware):
        name = op.occurrence_key[-1]
        stage = (LeafStageSpec("delay", latency_ms=0.002) if name == "timer"
                 else _access("write" if name == "producer" else "read", size))
        return lower_leaf_program(_source(op, (stage,)), hardware)

    plan = _plan(hw, ops)
    submitted = submit_iteration_plan(plan, ops, lower)
    engine = submitted.engine
    engine.advance()
    assert engine.admission_memory_view.value.memory_access_for(0).value.l2_sector_bytes == arch.l2_sector_bytes
    assert engine.delivered["hbm_write@d0"] == size
    assert engine.delivered["hbm_read@d0"] == 2 * size
    assert submitted.events[(0, "reader")][0].time < submitted.completion[(0, "pressure")].time
    assert submitted.completion[(0, "reader")].time > submitted.completion[(0, "pressure")].time

    produced, evicted, _, consumed = build_typed_replay(plan, ops, lower).kernels
    assert (produced.hbm_write_bytes, produced.l2_hit_bytes, produced.l2_miss_bytes.value) == (0, size, 0)
    assert (evicted.hbm_read_bytes, evicted.hbm_write_bytes, evicted.hbm_total_bytes) == (size, size, 2 * size)
    assert (consumed.hbm_read_bytes, consumed.l2_hit_bytes, consumed.l2_miss_bytes.value) == (size, 0, size)
    assert all(row.duration_us >= row.l_star_us for row in (produced, evicted, consumed))


def test_shared_live_view_charges_rtt_only_on_cold_read(monkeypatch):
    monkeypatch.setenv("MINDIE_SIM_ACCEL", "python")
    hw = _hardware()
    size = 1024
    port = _port("input", size, producer="external")
    ops = tuple(_op(name, input_ports=(port,)) for name in ("cold", "warm"))

    def lower(op, hardware):
        leaf = lower_leaf_program(_source(op, (_access("read", size),)), hardware)
        return replace(leaf, buses=tuple(replace(bus, cold_read_rtt_ms=0.004) for bus in leaf.buses))

    engine, _, _ = _cohort_engine(hw, {(0, "cold"): lower(ops[0], hw)}, {(0, "cold"): 0}, {})
    view = EMPTY_SLOT
    for op in ops:
        iteration = submit_iteration_plan(
            _plan(hw, (op,)), (op,), lower, engine=Slot.of(engine), die_map=Slot.of({0: 0}),
        )
        engine.advance()
        transferred = iteration.traffic[0, op.occurrence_key[-1]]
        ready, done, source = iteration.events[0, op.occurrence_key[-1]]
        if op is ops[0]:
            view = engine.admission_memory_view
            assert done.time - ready.time > 0.004
            assert transferred.settle(source)[1].read_bytes == size
        else:
            assert engine.admission_memory_view.value is view.value
            assert done.time - ready.time < 0.004
            assert transferred.settle(source)[1].l2_hit_bytes == size
    assert engine.delivered["hbm_read@d0"] == size


def test_disjoint_replica_replay_projects_settled_traffic(monkeypatch):
    monkeypatch.setenv("MINDIE_SIM_ACCEL", "python")
    hw = _hardware()
    machine = _case().machine
    size = 1024
    port = _port("input", size, producer="external")
    ops = tuple(_op(name, die=die, input_ports=(port,))
                for die in range(2) for name in ("cold", "warm"))

    def lower(op, hardware):
        stage = _access("read", size, die=op.occurrence_key[2])
        return lower_leaf_program(_source(op, (stage,)), hardware)

    _, _, _, source = compile_origin_step(_case(), StepRequest("decode", admission_mode=_PROBE))
    context = source.replay_context.value
    plan = replace(_plan(hw, ops, machine=machine), replay_context=Slot.of(replace(
        context, parallel=replace(context.parallel, tp=1, dp=2, ep=2, expert_tp=1, rank_table=()),
    )))
    replay = submit_iteration_plan(plan, ops, lower, machine=Slot.of(machine), reuse_replay=True)
    assert replay.replay_dies == {0: 0, 1: 0}
    replay.engine.advance()
    assert replay.engine.delivered["hbm_read@d0"] == size
    assert "hbm_read@d1" not in replay.engine.delivered
    receipts = build_typed_replay(plan, ops, lower, machine=Slot.of(machine), reuse_replay=True).kernels
    assert [(row.hbm_read_bytes, row.l2_hit_bytes, row.l2_miss_bytes.value) for row in receipts] == [
        (size, 0, size), (0, size, 0), (size, 0, size), (0, size, 0),
    ]


def test_live_transfer_keeps_hbm_cap_and_copy_placement(monkeypatch):
    monkeypatch.setenv("MINDIE_SIM_ACCEL", "python")
    hw = _hardware()
    size = 4096
    rate = 1e6
    pipe = "mte2_aiv"
    op = _op("read", input_ports=(_port("weight", size),))

    def lower(kernel, hardware):
        flops = int(hardware.native_cube_peak_tflops("bf16") * 1e6)
        stage = replace(_access("read", size), work=ResourceWorkTerms(aic_flops=(("bf16", flops),)),
                        caps=(PipeCapTerm("hbm_r", rate),),
                        placement=(PipePlacement(pipe, (0, 1)),))
        return lower_leaf_program(_source(kernel, (stage,)), hardware)

    plan = _plan(hw, (op,))
    submitted = submit_iteration_plan(plan, (op,), lower)
    submitted.engine.advance()
    ready, done, source = submitted.events[(0, "read")]
    assert done.time - ready.time == pytest.approx(size / rate)
    assert submitted.engine.serviced[f"die:0:{pipe}"] == pytest.approx(size)
    assert submitted.traffic[(0, "read")].settle(source)[1].read_bytes == size
    kernel, = build_typed_replay(plan, (op,), lower).kernels
    assert kernel.bound_type == "hbm"


def test_capped_matrix_store_reaches_same_die_consumer() -> None:
    case = api.compose_case("qwen3-8b", "A3", options={"admission_mode": _PROBE, "tp": 2, "layers": 1})
    result = api.evaluate_step(case, StepRequest("prefill", tokens=512, context=0, sequences=1, admission_mode=_PROBE))
    rows = {row.occurrence_key[-1]: row for row in result.evaluated_origin.kernels if row.occurrence_key[2] == 0}
    producer = rows["s0.l0.gate_up"]
    consumer = rows["s0.l0.swiglu"]
    assert producer.hbm_write_bytes == consumer.hbm_read_bytes == 0
    assert consumer.l2_hit_bytes == 12_582_912


def _assert_exposure_and_native_rollup(origin: EvaluatedOriginReceipt) -> None:
    active = sorted((row for row in origin.kernels if row.duration_ns), key=lambda row: row.start_ns)
    assert active
    union_ns = end_ns = 0
    for row in active:
        assert 0 < row.exposed_ns <= row.duration_ns
        assert row.exposed_us > 0
        assert row.exposed_us * 1000 == pytest.approx(row.exposed_ns, abs=1)
        if row.end_ns > end_ns:
            union_ns += row.end_ns - max(end_ns, row.start_ns)
            end_ns = row.end_ns
    assert sum(row.exposed_ns for row in origin.kernels) == union_ns
    summary = origin.summary
    for bounds, exposure_us in (
        (("aic",), summary.exposed_cube_us),
        (("aiv",), summary.exposed_vector_us),
        (("hbm", "l2"), summary.exposed_hbm_us),
        (("link",), summary.exposed_comm_us),
        (("aicpu",), summary.exposed_aicpu_us),
    ):
        assert round(exposure_us * 1000) == sum(row.exposed_ns for row in active if row.bound_type in bounds)
    kernel_host_ns = sum(row.exposed_ns for row in active if row.bound_type in ("launch", "host_dma"))
    host_wait_ns = round(summary.exposed_host_bubble_us * 1000) - kernel_host_ns
    assert host_wait_ns >= 0
    assert union_ns + host_wait_ns + summary.idle_or_wait_ns == summary.step_span_ns
    assert round(summary.l_star_step_us * 1000) <= summary.step_span_ns
    assert summary.native_op_count == sum(row.native_accel_used for row in origin.kernels)
    assert summary.python_continuation_count == sum(not row.native_accel_used for row in origin.kernels)
    assert summary.native_disabled_reasons == tuple(sorted({
        row.native_disabled_reason for row in origin.kernels if row.native_disabled_reason
    }))


def test_streamed_swiglu_pays_one_cold_read_rtt() -> None:
    case = api.compose_case("qwen3-8b", "A3", options={"admission_mode": _PROBE, "tp": 2, "layers": 1})
    origin = api.evaluate_step(case, StepRequest("prefill", tokens=8192, context=0, sequences=1, admission_mode=_PROBE)).evaluated_origin
    swiglu = next(row for row in origin.kernels if row.occurrence_key[2:] == (0, "s0.l0.swiglu"))
    assert swiglu.hbm_read_bytes > 0
    assert 210 <= swiglu.duration_us <= 220
    _assert_exposure_and_native_rollup(origin)


@pytest.mark.parametrize("sku", ["Ascend910B2", "Ascend910_9382"])
def test_nominal_service_modes_obey_silicon_limits(sku: str) -> None:
    modes = resolve_leaf_service_modes(resolve_hardware_env(sku))
    assert 0 < modes.resolve("mte1_l0a").value.rate_per_s <= 11.06e12
    assert 0 < modes.resolve("mte1_l0b").value.rate_per_s <= 5.53e12


def test_a5_copy_service_modes_scale_with_observed_clock() -> None:
    sku = "Ascend950DT_9582"
    nominal = resolve_leaf_service_modes(resolve_hardware_env(sku))
    hw = resolve_hardware_env(sku, observed_aicore_freq_mhz=Slot.of(304.3))
    observed = resolve_leaf_service_modes(hw)
    for name, limit in (("mte2_aic_l2", 0.98e12), ("mte2_aiv_l2", 1.95e12), ("mte3_ub_l1", 2.50e12)):
        rate = observed.resolve(name).value.rate_per_s
        assert 0 < rate <= limit
        assert rate == pytest.approx(nominal.resolve(name).value.rate_per_s * hw.observed_clock.value.ratio_vs_nominal)


def test_a5_decode_live_store_preserves_read_floor_and_fixpipe_bytes() -> None:
    case = api.compose_case("qwen3-30b-a3b", "Ascend950DT_9582", options={"admission_mode": _PROBE, "dp": 1, "tp": 8, "ep": 8, "layers": 1})
    request = StepRequest("decode", tokens=1, context=512, sequences=1, admission_mode=_PROBE)
    spine, _, _, plan = compile_origin_step(case, request)
    hw = plan.hardware_env
    primitive_table = load_primitives(hw.canonical_sku)
    assert primitive_table is not None
    table = Slot.of(primitive_table)
    ops = tuple(op for _, group in plan.kernels_by_rank for op in group)
    submitted = submit_iteration_plan(
        plan, ops, spine.lower_kernel,
        primitive_table=table, runner_step=True,
    )
    submitted.engine.advance()
    key = (0, "s0.l0.output")
    ready, done, source = submitted.events[key]
    assert ready.time is not None and done.time is not None
    duration_ms = done.time - ready.time
    assert duration_ms * 1000 >= 2.016
    assert duration_ms >= _cold_read_floor(hw, table) - 1e-12
    traffic = submitted.traffic[key]
    assert traffic.read_delta == 0 and traffic.write_delta < 0
    assert traffic.settle(source)[1].read_bytes == 2_113_536
    fixpipe_bytes = sum(leaf.source.total_work.fixpipe_bytes for op_key, leaf in submitted.leaves.items() if op_key[0] == 0)
    assert fixpipe_bytes > 0
    assert submitted.engine.serviced["die:0:fixpipe"] == pytest.approx(fixpipe_bytes)


def test_live_store_cap_releases_fixpipe_capacity_to_concurrent_store() -> None:
    hw = _hardware()
    size = 4096
    arch = hw.microarch.value
    unit_rate = arch.chip_pipe_rate("fixpipe") / arch.aic_count / 1000
    stores = tuple(_op(name, stream, output_ports=(_port("output", size),))
                   for stream, name in enumerate(("capped", "uncapped")))
    readers = tuple(_op(f"read_{name}", stream, data_deps=(name,), input_ports=(_port("input", size, producer=name),))
                    for stream, name in enumerate(("capped", "uncapped")))
    ops = (*stores, *readers)

    def lower(op: PhysicalKernelOp, hardware: ResolvedHardwareEnv) -> LoweredLeafProgram:
        name = op.occurrence_key[-1]
        if name.startswith("read_"):
            stage = _access("read", size)
        else:
            stage = _access("write", size)
            stage = replace(stage, hbm_accesses=(replace(stage.hbm_accesses[0], copy_pipe="fixpipe"),),
                            placement=(PipePlacement("fixpipe", (0,)),),
                            caps=(PipeCapTerm("fixpipe", unit_rate / 4),) if name == "capped" else ())
        return lower_leaf_program(_source(op, (stage,)), hardware)

    submitted = submit_iteration_plan(_plan(hw, ops), ops, lower)
    submitted.engine.advance()
    for name, fraction in (("capped", 0.25), ("uncapped", 0.75)):
        key = (0, name)
        ready, done, source = submitted.events[key]
        assert ready.time == 0
        assert done.time == pytest.approx(size / (unit_rate * fraction))
        assert submitted.traffic[key].settle(source)[1].write_bytes == 0
    assert submitted.engine.serviced["die:0:fixpipe"] == pytest.approx(2 * size)


def test_sub_burst_read_retains_rounded_hbm_service() -> None:
    hw = resolve_hardware_env("Ascend950DT_9582")
    arch = hw.microarch.value
    size = arch.l2_sector_bytes
    burst = arch.hbm_burst_granule_bytes
    assert size < burst
    op = _op("sub_burst", input_ports=(_port("weight", size),))

    def lower(kernel: PhysicalKernelOp, hardware: ResolvedHardwareEnv) -> LoweredLeafProgram:
        stage = _access("read", size)
        access = replace(stage.hbm_accesses[0], sector_bytes=size, dram_service_bytes=burst)
        stage = replace(stage, hbm_accesses=(access,))
        return lower_leaf_program(_source(kernel, (stage,)), hardware)

    row, = build_typed_replay(_plan(hw, (op,)), (op,), lower).kernels
    assert row.hbm_read_bytes == burst


def test_aclgraph_replay_keeps_scoped_stars_pacing_out_of_host_submit() -> None:
    case = api.compose_case("qwen3-8b", "A3", options={
        "admission_mode": _PROBE,
        "tp": 2, "layers": 1, "graph_capture_mode": "decode_only_graph_capture",
    })
    origin = api.evaluate_step(case, StepRequest("decode", tokens=1, context=512, sequences=1, admission_mode=_PROBE)).evaluated_origin
    norm = next(row for row in origin.kernels if row.occurrence_key[2:] == (0, "s0.l0.norm1"))
    assert norm.capture_lineage.value.capture.effective_capture_mode == "aclgraph_full"
    assert norm.host_submit_ns == 1153
    assert norm.descriptor_issue_ns == 0


def test_a3_moe_exposure_conserves_step_span() -> None:
    case = api.compose_case("qwen3-30b-a3b", "A3", options={"admission_mode": _PROBE, "dp": 1, "tp": 8, "ep": 8, "layers": 1})
    origin = api.evaluate_step(case, StepRequest("decode", tokens=1, context=512, sequences=1, admission_mode=_PROBE)).evaluated_origin
    _assert_exposure_and_native_rollup(origin)


def test_overlapping_kernel_intervals_share_exposure() -> None:
    hw = _hardware()
    ops = (_op("short"), _op("long", 1))

    def lower(op: PhysicalKernelOp, hardware: ResolvedHardwareEnv) -> LoweredLeafProgram:
        stage = LeafStageSpec("launch", latency_ms=0.001, stage_role="launch") if op.stream_id == 0 else LeafStageSpec("timer", latency_ms=0.003)
        return lower_leaf_program(_source(op, (stage,)), hardware)

    replay = build_typed_replay(_plan(hw, ops), ops, lower)
    assert [row.exposed_ns for row in replay.kernels] == [500, 2500]
    exposure = {entry.resource: entry.duration_ns for entry in replay.exposed_ns}
    assert exposure["host_bubble"] == 500
    assert exposure["vector"] == 2500
    assert replay.step_span_ns == 3000


def test_store_with_unmanaged_reader_retains_hbm_write(monkeypatch):
    monkeypatch.setenv("MINDIE_SIM_ACCEL", "python")
    hw = _hardware()
    size = 4096
    port = _port("input", size, producer="producer")
    producer = _op("producer", output_ports=(_port("output", size),))
    reader = _op("reader", 1, data_deps=("producer",), input_ports=(port,))
    unmatched = _op("unmatched", 2, data_deps=("producer",), input_ports=(port,))

    def lower(op, hardware):
        name = op.occurrence_key[-1]
        stage = _access("write" if name == "producer" else "read", size * 2 if name == "unmatched" else size)
        return lower_leaf_program(_source(op, (stage,)), hardware)

    ops = producer, reader, unmatched
    produced, _, _ = build_typed_replay(_plan(hw, ops), ops, lower).kernels
    assert produced.hbm_write_bytes == size


def test_modes_scale_caps_and_contend_on_the_same_units(monkeypatch):
    monkeypatch.setenv("MINDIE_SIM_ACCEL", "python")
    hw = _hardware()
    arch = replace(hw.microarch.value, service_mode_rate_entries=(
        ServiceModeRateEntry(ResourceKey("mte1_l0a"), 8e9),
        ServiceModeRateEntry(ResourceKey("mte1_l0b"), 4e9),
    ))
    overlay = CalibratedRateOverlay(hw.canonical_sku, "", "test", rates=(("mte1", 8e9),))
    hw = replace(hw, microarch=Slot.of(arch), rate_overlay=Slot.of(overlay))
    ops = _op("a", 0), _op("b", 1)
    nominal = arch.chip_pipe_rate("mte1")
    amount = 8192

    def lower(op, hardware):
        mode = "mte1_l0a" if op.stream_id == 0 else "mte1_l0b"
        work = ResourceWorkTerms(extended=(PipeWorkTerm(mode, amount, "bytes"),))
        stage = LeafStageSpec("copy", work, placement=(PipePlacement(mode, (0,)),),
                              caps=(PipeCapTerm(mode, 8e6),))
        return lower_leaf_program(_source(op, (stage,)), hardware)

    replay = submit_iteration_plan(_plan(hw, ops), ops, lower)
    replay.engine.advance()
    total_physical = amount * (nominal / 8e9 + nominal / 4e9)
    per_unit = 8e6 / arch.aic_count
    assert replay.engine.serviced["die:0:mte1"] == pytest.approx(total_physical)
    assert not {"die:0:mte1_l0a", "die:0:mte1_l0b"} & replay.engine.resources.keys()
    assert replay.completion[(0, "b")].time == pytest.approx(total_physical / per_unit)
    assert replay.completion[(0, "a")].time == pytest.approx(2 * amount * nominal / 8e9 / per_unit)


@pytest.mark.parametrize("lanes, first_issues", [(1, (0.005, 0.007)), (2, (0.005, 0.005))])
def test_stars_shares_package_lanes_and_credits(monkeypatch, lanes, first_issues):
    monkeypatch.setenv("MINDIE_SIM_ACCEL", "python")
    hw = _hardware()
    case = _case()
    stars = StarsSpec("package", 2, lanes, 2, 3, "descriptor_ready", "measured")
    dies = tuple(replace(die, node=0, package=0,
                         dispatch_sync=Slot.of(replace(die.dispatch_sync.value, stars=stars)))
                 for die in case.machine.dies)
    case = replace(case, machine=replace(case.machine, dies=dies),
                   runtime=replace(case.runtime, submission={"device_only": True}))
    ops = tuple(_op(f"{die}-{stream}", stream, die) for stream in range(2) for die in range(2))

    def lower(op, hardware):
        return lower_leaf_program(_source(op, (LeafStageSpec("kernel", latency_ms=0.01),)), hardware)

    submitted = submit_iteration_plan(_plan(hw, ops, machine=case.machine), ops, lower)
    engine = submitted.engine
    engine.advance()
    issues = [submitted.dispatch[(op.occurrence_key[0], op.occurrence_key[-1])][-1].time for op in ops]
    assert tuple(issues[:2]) == pytest.approx(first_issues)
    assert min(issues[2:]) >= min(first_issues) + 0.01
    assert engine.peak_allocated["stars:n0:pkg0:credits"] == 2
    assert engine.allocated["stars:n0:pkg0:credits"] == 0
    assert "die:0:stars_sq" not in engine.resources


def test_stars_placeholder_uses_net_calibrated_dispatch(monkeypatch):
    monkeypatch.setenv("MINDIE_SIM_ACCEL", "python")
    hw = resolve_hardware_env("Ascend910_9382")
    dispatch = replace(hw.dispatch_envelope.value, issue_interval_ms=0.006, min_kernel_floor_ms=0.004,
                       aiv_first_issue_ms=0.008, issue_interval_includes_min_kernel=True, stars_queue_depth=3)
    hw = replace(hw, primitive_binding=replace(hw.primitive_binding, dispatch_envelope=Slot.of(dispatch)))
    case = _case()
    case = replace(case, runtime=replace(case.runtime, submission={"device_only": True}))
    op = _op("kernel")

    def lower(kernel, hardware):
        return lower_leaf_program(_source(kernel, (LeafStageSpec("kernel", latency_ms=0.02),)), hardware)

    submitted = submit_iteration_plan(_plan(hw, (op,), machine=case.machine), (op,), lower)
    submitted.engine.advance()
    _, _, credit, issued = submitted.dispatch[(0, "kernel")]
    assert issued.time - credit.time == pytest.approx(0.004)
    assert submitted.engine.pools["stars:die0:credits"] == 3


def test_settled_grouped_gemm_preserves_hbm_bound() -> None:
    case = api.compose_case("qwen3-30b-a3b", "Ascend950DT_9582", options={"admission_mode": _PROBE, "dp": 1, "tp": 8, "ep": 8})
    result = api.evaluate_step(case, StepRequest("decode", tokens=1, context=512, sequences=1, admission_mode=_PROBE))
    expert_up = next(row for row in result.evaluated_origin.kernels
                     if row.occurrence_key[2:] == (0, "s0.l0.expert_up"))
    assert expert_up.implementation_id == "grouped_gemm"
    assert expert_up.bound_type == "hbm"


def test_settled_grouped_gemm_preserves_hbm_bound_at_observed_clock() -> None:
    case = api.compose_case("qwen3-30b-a3b", "Ascend950DT_9582", options={
        "admission_mode": _PROBE,
        "dp": 1, "tp": 8, "ep": 8, "quant": "bf16", "sp": False,
        "graph_capture_mode": "decode_only_graph_capture",
        "prompt_tokens": 512, "output_tokens": 24, "concurrency": 8,
    })
    request = StepRequest("decode", tokens=1, context=512, sequences=8, scope="model", admission_mode=_PROBE)
    spine, _, _, plan = compile_origin_step(case, request)
    hw = resolve_hardware_env(case.machine, runtime_env=plan.hardware_env.runtime_env,
                              observed_aicore_freq_mhz=Slot.of(304.3))
    assert hw.observed_clock.value.nominal_clock_mhz == 1650.0
    result = spine.evaluate(replace(plan, hardware_env=hw), request.scope)
    expert_up = next(row for row in result.kernels if row.occurrence_key[2:] == (0, "s0.l0.expert_up"))
    assert expert_up.implementation_id == "grouped_gemm"
    assert expert_up.duration_us == pytest.approx(72.909, abs=0.001)
    assert expert_up.bound_type == "hbm"


@pytest.mark.skipif(not discover_compiler()[0].present, reason="C11 Engine parity requires a native compiler")
def test_periodic_wave_uses_c11_and_matches_python_counters(monkeypatch):
    hw = _hardware()
    op = _op("wave")
    plan = _plan(hw, (op,))
    stages = (
        LeafStageSpec("load", ResourceWorkTerms(mte1_bytes=8192), deliveries=(DeliveryTerm("loaded", 8192),)),
        LeafStageSpec("math", ResourceWorkTerms(aiv_ops=4096)),
    )
    phase = WavePhaseSpec("regular", stages, (SyncEdge("load", "math"),), repeat_count=5)
    wave = TileWaveSpec(0, (0,), (phase,), wave_repeats=3)

    def replay(backend, *, allocation=False, floor_ms=0.0, trace=False):
        monkeypatch.setenv("MINDIE_SIM_ACCEL", backend)

        def lower(kernel, hardware):
            recipe = wave
            if allocation:
                buffered = replace(stages[0], allocations=(BufferAllocation("tile", "l1", 64),))
                recipe = replace(wave, phases=(replace(phase, stages=(buffered, stages[1])),))
            source = _source(kernel, (), wave=Slot.of(recipe), accelerate=True)
            return lower_leaf_program(replace(source, floor=LowerBoundFloor(minimum_ms=floor_ms)), hardware)

        if trace:
            provisioned, _, _ = _cohort_engine(hw, {}, {(0, "wave"): 0}, {})
            engine = Engine(tuple(provisioned.resources.values()), pools=provisioned.pools, trace_limit=256)
            submitted = submit_iteration_plan(
                plan, (op,), lower, engine=Slot.of(engine), die_map=Slot.of({0: 0}),
            )
        else:
            submitted = submit_iteration_plan(plan, (op,), lower)
        submitted.engine.advance()
        receipt, = build_typed_replay(plan, (op,), lower).kernels
        return submitted, receipt

    python, python_receipt = replay("python")
    assert not python_receipt.native_accel_used
    assert python_receipt.native_disabled_reason == "requested_python"
    native, native_receipt = replay("c")
    assert native.native[(0, "wave")].wave_used
    assert native_receipt.native_accel_used and native_receipt.native_disabled_reason == ""
    assert native_receipt.duration_us == python_receipt.duration_us
    assert native.engine.busy_ms == python.engine.busy_ms
    assert native.engine.serviced == python.engine.serviced
    assert native.engine.delivered == python.engine.delivered == {"loaded": 15 * 8192}
    assert native.engine.accel_status()["native_steps"] > 0
    assert native.engine.accel_status()["native_wave_steps"] > 0
    with_floor, floor_receipt = replay("c", floor_ms=0.001)
    python_floor, python_floor_receipt = replay("python", floor_ms=0.001)
    assert with_floor.native[(0, "wave")].wave_used
    assert floor_receipt.duration_us == python_floor_receipt.duration_us == 1.0
    assert with_floor.engine.busy_ms == python_floor.engine.busy_ms
    traced, _ = replay("c", trace=True)
    python_traced, _ = replay("python", trace=True)
    assert traced.native[(0, "wave")].wave_reason == "wave_observer_requires_stage_events"
    assert list(traced.engine.trace) == list(python_traced.engine.trace)
    buffered, buffered_receipt = replay("c", allocation=True)
    assert not buffered.native[(0, "wave")].wave_used
    assert buffered.native[(0, "wave")].wave_reason == "wave_plan_ineligible"
    assert buffered.engine.peak_allocated["die:0:l1"] == 64
    assert buffered_receipt.native_accel_used == (buffered.engine.accel_status()["native_steps"] > 0)
