# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Single-execution causal evidence tests using the Engine and sealed plans."""

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.hub.evaluator import evaluate_recorded_plan
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.modeling import (
    ModelingReplay,
    build_modeling_report,
    capture_execution,
    check_bounds,
)
from mindie_agent.sim.prediction.runtime import Engine, Event, ExecutionError, Resource
from mindie_agent.sim.public import sdk
from mindie_agent.sim.schema.step import StepRequest


def test_recording_is_opt_in_and_complete() -> None:
    engine = Engine((Resource("cube", 1.0),), backend=Slot.of("python"))
    with pytest.raises(ExecutionError, match="recording_required"):
        engine.execution_trace()
    engine.enable_execution_recording()
    first = engine.submit("duplicate", {"cube": 1.0})
    promise = engine.future("publication")

    def publish(_: Event) -> None:
        engine.resolve(promise)

    engine.on_complete(first, publish)
    second = engine.submit("duplicate", {"cube": 1.0}, after=(promise,))
    with pytest.raises(ExecutionError, match="unsettled"):
        engine.execution_trace()
    engine.advance()
    final = engine.submit("duplicate", {"cube": 1.0}, after=(item for item in (first, second)))
    engine.advance()
    recorded = engine.execution_trace()
    tasks = {task.sequence: task for task in recorded.tasks}
    assert tasks[promise.sequence].predecessors == (first.sequence,)
    assert tasks[second.sequence].predecessors == (promise.sequence,)
    assert tasks[final.sequence].predecessors == (first.sequence, second.sequence)
    assert tasks[final.sequence].grants[0].delivered == 1.0
    assert recorded.span_ns == 3_000_000
    with pytest.raises(ExecutionError, match="fresh_engine"):
        engine.enable_execution_recording()


def test_evaluator_records_the_actual_plan() -> None:
    mode = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
    case = sdk.compose_case("qwen3-32b", "A5", options={
        "admission_mode": mode, "layers": 1, "tp": 2, "quant": "bf16", "runtime_stack": "vllm_ascend",
    })
    spine = CanonicalOriginSpine(case)
    request = StepRequest("decode", admission_mode=mode, tokens=1, context=16, scope="model")
    invocation = spine.resolve_invocation(request)
    plan = spine.compile_physical_plan(invocation.program, invocation)
    receipt, engine, table = evaluate_recorded_plan(plan)
    trace = engine.execution_trace()
    assert trace.span_ns == receipt.summary.step_span_ns
    assert trace.primitive_table_sha256 == table.envelope_sha256
    assert trace.origin_receipt_sha256 == receipt.receipt_sha256
    assert trace.physical_plan_sha256 == plan.physical_plan_sha256
    assert trace.terminal_ids
    assert any(task.grants for task in trace.tasks)
    known = {task.sequence for task in trace.tasks}
    assert not {source for task in trace.tasks for source in task.predecessors} - known
    captured = capture_execution(engine, primitive_table=table)
    report = build_modeling_report(captured)
    assert check_bounds(captured, report.bounds)
    assert report.t_sim_ns == receipt.summary.step_span_ns
    attribution = report.attribution
    assert sum(ns for _, ns in attribution.by_resource_ns) == receipt.summary.step_span_ns
    replay = ModelingReplay(plan, invocation.logical_graph, request.scope)
    enriched = build_modeling_report(captured, replay=Slot.of(replay))
    assert enriched.bounds == report.bounds
    assert enriched.attribution == report.attribution
    assert enriched.fusion_candidates >= enriched.fusion_evaluated > 0
    assert all(item.delta_ms > 0 for item in enriched.fusion_opportunities)
    engine.close()


@pytest.mark.parametrize(("model", "platform", "quant", "phase", "layers", "tp", "dp", "ep"), [
    ("qwen3-32b", "A3", "bf16", "prefill", 1, 2, 1, 1),
    ("qwen3-32b", "A5", "bf16", "prefill", 1, 2, 1, 1),
    ("qwen3-30b-a3b", "Ascend950DT_9582", "bf16", "decode", 1, 1, 4, 4),
    ("deepseek-v3.2", "Ascend910_9362", "w8a8", "decode", 4, 4, 1, 4),
    ("kimi-k3.1", "Ascend950DT_9582", "mxfp8_mxfp4", "decode", 2, 2, 1, 2),
])
def test_complete_recorded_rows(
    model: str, platform: str, quant: str, phase: str, layers: int, tp: int, dp: int, ep: int,
) -> None:
    mode = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
    case = sdk.compose_case(model, platform, options={
        "admission_mode": mode, "layers": layers, "tp": tp, "dp": dp, "ep": ep, "quant": quant,
        "runtime_stack": "vllm_ascend",
    })
    spine = CanonicalOriginSpine(case)
    request = StepRequest(phase, admission_mode=mode, tokens=16 if phase == "prefill" else 1, context=16, scope="model")
    invocation = spine.resolve_invocation(request)
    plan = spine.compile_physical_plan(invocation.program, invocation)
    receipt, engine, table = evaluate_recorded_plan(plan)
    try:
        execution = capture_execution(engine, primitive_table=table)
    finally:
        engine.close()
    report = build_modeling_report(execution)
    assert report.t_sim_ns == receipt.summary.step_span_ns
    assert report.t_sim_ns == spine.evaluate(plan, request.scope).summary.step_span_ns
    assert check_bounds(execution, report.bounds)
