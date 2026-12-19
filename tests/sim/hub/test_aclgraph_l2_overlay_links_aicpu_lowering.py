# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Physical resources, STARS, and receipt regressions for typed step replay."""

from dataclasses import replace

import pytest
from _support.kernel_invocation import seal_kernel_probe
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.hub.evaluator import (
    _cohort_engine,
    build_typed_replay,
    evaluate_plan,
    submit_iteration_plan,
)
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir import FabricPortKey, ResolvedAbiCapability
from mindie_agent.sim.ir.domain_types import SubmissionScheduleSpec
from mindie_agent.sim.ir.feature_plan import CaptureSegmentKey
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram, LeafStageSpec, ResourceWorkTerms
from mindie_agent.sim.ir.leaf_specs import MatrixKernelSpec
from mindie_agent.sim.ir.logical_graph import logical_boundary_sha256
from mindie_agent.sim.ir.physical_plan import (
    PhysicalKernelOp,
    PhysicalKernelPlan,
    executable_port_bindings,
)
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.runtime.engine import Engine
from mindie_agent.sim.prediction.runtime.host_submission import (
    StarsDescriptorQueue,
    SubmissionPolicy,
)
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.primitives.loader import CalibratedRateOverlay
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.step import StepRequest
from tests.sim.hub._fixtures import compose_hub_case as compose_case

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_DEFAULT_SUBMISSION = SubmissionPolicy()


def _op(name, rank=0, replica=0, **changes):
    abi = ResolvedAbiCapability("gemm", "aclnnMm", True, Slot(), "aclnn", "caller", Slot())
    return replace(PhysicalKernelOp(
        (replica, 0, rank, name), (name,), "matrix", abi, (), (), MatrixKernelSpec(),
        0, Slot.empty(), 0, "eager", (), (),
    ), **changes)


def _plan(hw, *ops, submission=_DEFAULT_SUBMISSION):
    by_rank = {}
    for op in ops:
        by_rank.setdefault(op.occurrence_key[2], []).append(op)
    plan = PhysicalKernelPlan("logical", hw, "test", "rewrite",
                              tuple((rank, tuple(kernels)) for rank, kernels in sorted(by_rank.items())), (), ())
    return seal_kernel_probe(plan, submission=submission)


def _lower(work, core="AIC"):
    def lower(op, hw):
        lineage = CaptureAndCalibrationLineage(
            op.occurrence_key, op.source_logical_ids, op.family, op.abi_binding.implementation_id,
            op.abi_binding.aclnn_symbol, core, CaptureEligibility(True, op.capture_mode, "device_kernel"),
            TheoreticalLowerBound(0, 0, 0),
        )
        source = LeafExecutionProgram(op.occurrence_key, op.family, op.abi_binding.implementation_id,
                                      "dag", work, lineage, StreamOverlapContract(op.stream_id, "compute_main"),
                                      stages=(LeafStageSpec("service", work),))
        return lower_leaf_program(source, hw)
    return lower


@pytest.fixture
def symmetric_tp4():
    case = compose_case("qwen3-32b", "A5", admission_mode=_PROBE, tp=4, num_devices=4, layers=1, prompt_tokens=128, output_tokens=4)
    spine = CanonicalOriginSpine(parse_case(case))
    request = StepRequest("decode", admission_mode=_PROBE, context=128, scope="model")
    environment = spine.resolve_environment(request)
    invocation = spine.resolve_invocation(request, environment=environment)
    return spine, spine.compile_physical_plan(invocation.program, invocation)


def test_aicpu_known_resources_match_late_binding():
    hw = resolve_hardware_env("Ascend910_9382")
    engine, _, _ = _cohort_engine(hw, {}, {0: 0}, {})
    try:
        leaf = _lower(ResourceWorkTerms(aicpu_ms=0.008), "AICPU")(_op("aicpu"), hw)
        known = lower_leaf_program(leaf.source, hw, rank_resources=engine.resources)
        assert known == leaf.bind_resources(engine.resources)
        known.start(engine, "aicpu", engine.submit("ready"))
        engine.advance()
        assert engine.serviced["die:0:aicpu"] == 0.008
        assert engine.now == pytest.approx(0.008)
    finally:
        engine.close()


def test_aicpu_uses_physical_die_and_completes_at_one_core_rate():
    hw = resolve_hardware_env("Ascend910_9382")
    first, second = _op("first"), _op("second", replica=1)
    work = ResourceWorkTerms(aicpu_ms=0.008)
    lower = _lower(work, "AICPU")
    engine, _, _ = _cohort_engine(hw, {}, {0: 4, 1: 6}, {})
    submission = SubmissionPolicy(device_only=True)
    a = submit_iteration_plan(_plan(hw, first, submission=submission), (first,), lower, engine=Slot.of(engine), die_map=Slot.of({0: 4}), namespace="p:")
    b = submit_iteration_plan(_plan(hw, second, submission=submission), (second,), lower, engine=Slot.of(engine), die_map=Slot.of({0: 6}), namespace="d:")
    engine.advance()
    assert tuple(event.time for iteration in (a, b) for event in iteration.completion.values()) == (0.008, 0.008)
    assert engine.serviced["die:4:aicpu"] == engine.serviced["die:6:aicpu"] == 0.008
    replay = build_typed_replay(_plan(hw, first), (first,), lower)
    assert replay.kernels[0].bound_type == "aicpu"
    exposure = {entry.resource: entry.duration_ns for entry in replay.exposed_ns}
    assert exposure["aicpu"] == 8_000
    with pytest.raises(ModelingError, match="cohort_die_map_missing:0"):
        submit_iteration_plan(_plan(hw, first), (first,), lower, engine=Slot.of(engine), die_map=Slot.of({}))


@pytest.mark.parametrize(("die", "missing_pipe"), ((3, ".+"), (4, "vector")))
def test_shared_engine_rejects_missing_physical_rows_at_submission(die, missing_pipe):
    hw = resolve_hardware_env("Ascend910_9382")
    op = _op("vector")
    lower = _lower(ResourceWorkTerms(aiv_ops=1_000_000), "AIV")
    provisioned, _, _ = _cohort_engine(hw, {}, {0: 4}, {})
    engine = Engine(tuple(row for name, row in provisioned.resources.items() if name != "die:4:vector"))
    with pytest.raises(ModelingError, match=rf"^cohort_resource_missing:die:{die}:{missing_pipe}$"):
        submit_iteration_plan(_plan(hw, op), (op,), lower, engine=Slot.of(engine), die_map=Slot.of({0: die}))


def test_shared_engine_keeps_stars_fifo_across_iterations():
    hw = resolve_hardware_env("Ascend910_9382")
    first_ms, interval_ms = 0.003, 0.001
    envelope = replace(hw.dispatch_envelope.value_or(None), aiv_first_issue_ms=first_ms, issue_interval_ms=interval_ms,
                       issue_interval_includes_min_kernel=False)
    hw = replace(hw, primitive_binding=replace(hw.primitive_binding, dispatch_envelope=Slot.of(envelope) if envelope is not None else Slot()))
    op = _op("vector")
    lower = _lower(ResourceWorkTerms(aiv_ops=1_000_000), "AIV")
    engine, _, _ = _cohort_engine(hw, {}, {0: 4}, {})
    submission = SubmissionPolicy(device_only=True)
    iterations = [
        submit_iteration_plan(_plan(hw, op, submission=submission), (op,), lower, engine=Slot.of(engine), die_map=Slot.of({0: 4}),
                              namespace=f"{iteration}:")
        for iteration in range(3)
    ]
    engine.advance()
    assert [item.dispatch[(0, "vector")][-1].time for item in iterations] == pytest.approx(
        [first_ms + iteration * interval_ms for iteration in range(3)]
    )


def test_stars_arbitrates_after_readiness_and_debits_one_credit():
    engine = Engine(())
    queue = StarsDescriptorQueue.for_physical_die(4)
    queue.ensure_engine_resources(engine)
    row = engine.resources["die:4:stars_sq"]
    assert (row.policy, row.units, engine.pools[queue.credit_pool]) == ("fifo", 64, 64)
    issues = []
    for name, release in (("late", 0.020), ("early", 0.010), ("queued", 0.010)):
        ready = engine.submit(name + ":ready", release=release)
        completion = engine.future(name + ":completed")
        _, issued = queue.submit_ready(engine, name, ready, completion, interval_ms=0.001, first_ms=0.003)
        engine.on_complete(issued, lambda _, event=completion: engine.resolve(event), native_hook=True)
        issues.append(issued)
    engine.advance()
    assert [issue.time for issue in issues] == pytest.approx([0.023, 0.013, 0.014])


def test_leaf_only_wire_bytes_provision_physical_fabric():
    hw = resolve_hardware_env("Ascend910_9382")
    op = _op("gather")
    lower = _lower(ResourceWorkTerms(hccl_bytes=65_536))
    scheduled = submit_iteration_plan(_plan(hw, op), (op,), lower)
    scheduled.engine.advance()
    names = {name for name, amount in scheduled.engine.serviced.items() if amount}
    assert any(name.startswith(("hccs_port:", "sio_link:", "switch_rail:")) for name in names)
    assert "link" not in scheduled.engine.resources
    assert all(term.fabric.present and isinstance(term.fabric.value.port, FabricPortKey)
               for stage, _ in scheduled.leaves[(0, "gather")].source.stage_runs() for term in stage.work.extended)


def test_l2_and_fixpipe_overlay_set_service_rates_at_boost_clock():
    nominal = resolve_hardware_env("Ascend910B4")
    hw = resolve_hardware_env("Ascend910B4", observed_aicore_freq_mhz=Slot.of(nominal.observed_clock.value.nominal_clock_mhz * 1.1))
    overlay = CalibratedRateOverlay(hw.canonical_sku, "", "test", rates=(("l2", 2e12), ("fixpipe", 1e12)))
    hw = replace(hw, rate_overlay=Slot.of(overlay))
    op = _op("overlay")
    work = ResourceWorkTerms(l2_bytes=4_000_000, fixpipe_bytes=4_000_000)
    replay = build_typed_replay(_plan(hw, op), (op,), _lower(work))
    # INV-ROOFLINE-UPPER-SUPPLY uses the physical fixpipe rate for the floor.
    assert replay.kernels[0].l_star_us == pytest.approx(2)
    assert replay.kernels[0].duration_us >= 4
    assert hw.observed_clock.value.ratio_vs_nominal > 1


def test_piecewise_explicit_segment_seals_once_per_graph():
    hw = resolve_hardware_env("Ascend910_9382")
    first, second = (_op(name, capture_mode="aclgraph_piecewise") for name in ("first", "second"))
    lower = _lower(ResourceWorkTerms(aicpu_ms=0.001), "AICPU")
    plan = _plan(hw, first, second)

    segmented = replace(plan, capture_segments=(
        (first.occurrence_key, CaptureSegmentKey("pool", "invocation", 0)),
        (second.occurrence_key, CaptureSegmentKey("pool", "invocation", 1)),
    ))
    replay = build_typed_replay(segmented, (first, second), lower)
    assert replay.capture.graph_replay_count == 2
    assert tuple(row.capture_segment_key.value for row in replay.kernels) == tuple(key for _, key in segmented.capture_segments)


@pytest.mark.parametrize(("device_only", "overhead_us"), ((False, 5_000), (True, 0)))
def test_piecewise_sync_charges_once_per_graph(device_only, overhead_us):
    hw = resolve_hardware_env("Ascend910_9382")
    kernels = tuple(_op(name, capture_mode="aclgraph_piecewise") for name in ("first", "second"))
    lower = _lower(ResourceWorkTerms(aicpu_ms=0.001), "AICPU")
    baseline = build_typed_replay(_plan(hw, *kernels, submission=SubmissionPolicy(device_only=device_only)), kernels, lower)
    synchronized = _plan(hw, *kernels, submission=SubmissionPolicy(device_only=device_only, piecewise_sync_ms=5.0))
    replay = build_typed_replay(synchronized, kernels, lower)
    assert replay.capture.graph_replay_count == 1
    assert replay.host_dispatch_work_us - baseline.host_dispatch_work_us == pytest.approx(overhead_us)
    assert replay.duration_us - baseline.duration_us == pytest.approx(overhead_us)


def test_symmetric_tp_counts_all_participating_dies(symmetric_tp4):
    spine, plan = symmetric_tp4
    assert len(plan.kernels_by_rank) == 1
    summary = spine.evaluate(plan).summary
    assert summary.used_dies == summary.allocated_dies == 4
    assert summary.goodput_tps_per_used_die == summary.goodput_tps_per_allocated_die > 0


def test_step_conservation_at_half_nanosecond(symmetric_tp4):
    spine, step_plan = symmetric_tp4
    envelope = step_plan.execution_envelope.value
    schedule = replace(envelope.runner_schedule, runner_io=False, submission=SubmissionScheduleSpec(device_only=True))
    work = ResourceWorkTerms(aicpu_ms=0.0002295)
    matrix = next(kernel for _, kernels in step_plan.kernels_by_rank for kernel in kernels
                  if isinstance(kernel.spec, MatrixKernelSpec))
    op = replace(matrix, spec=MatrixKernelSpec(), capture_mode="eager",
                 data_deps=(), control_deps=(), input_ports=(), output_ports=())
    plan = _plan(step_plan.hardware_env, op)
    lower = _lower(work, "AICPU")
    envelope = replace(envelope, runner_schedule=schedule, logical_roots=((op.occurrence_key[0], op.occurrence_key[-1]),),
                       subgraph_demand_sha256=plan.execution_envelope.value.subgraph_demand_sha256,
                       pre_contraction_demand_sha256=plan.execution_envelope.value.pre_contraction_demand_sha256)
    graph_sha = logical_boundary_sha256(envelope.logical_graph_payload_sha256, envelope.logical_roots)
    plan = replace(plan, logical_graph_sha256=graph_sha, replay_context=step_plan.replay_context,
                   execution_envelope=Slot.of(envelope.with_port_bindings(
                       graph_sha, executable_port_bindings(plan.kernels_by_rank),
                   )))
    receipt = evaluate_plan(plan, "model", registry=spine.leaf_registry, lower=lower)
    summary = receipt.summary
    assert summary.step_span_ns == receipt.kernels[0].end_ns == 230
    assert summary.idle_or_wait_ns >= 0
    exposed_us = (summary.exposed_cube_us, summary.exposed_vector_us, summary.exposed_hbm_us,
                  summary.exposed_comm_us, summary.exposed_aicpu_us, summary.exposed_host_bubble_us)
    assert sum(round(value * 1_000) for value in exposed_us) + summary.idle_or_wait_ns - summary.step_span_ns == 0
