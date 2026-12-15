# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Host dispatch wall-clock attribution on real replay and export paths."""

from __future__ import annotations

import os
from dataclasses import replace
from itertools import pairwise
from time import monotonic_ns

import pytest
from _support.clean_step import build_clean_spec, compose_clean_case, evaluate_clean_step
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.export.bundle import project_sealed_winner
from mindie_agent.sim.frontend.driver import build_logical_graph
from mindie_agent.sim.ir.origin_receipt import ObsWallTiming
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.api import predict
from mindie_agent.sim.prediction.capacity import Memory
from mindie_agent.sim.prediction.disaggregated.serving import _submit_pd_retirements
from mindie_agent.sim.prediction.evaluation import context_for
from mindie_agent.sim.prediction.graph_analysis import DeclaredGraphReplay
from mindie_agent.sim.prediction.runtime.engine import Engine
from mindie_agent.sim.prediction.runtime.host_submission import (
    NS_PER_MS,
    DispatchInterval,
    ScheduledIteration,
    SubmissionPolicy,
    clock_ns,
    settle_obs_wall,
)
from mindie_agent.sim.prediction.scheduler.batching import Scheduler
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.json_wire import project_json
from mindie_agent.sim.schema.step import OriginStepEvaluation, StepRequest
from mindie_agent.sim.schema.workload import IterationPlan, RequestView
from mindie_agent.sim.spec import VerifyRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A5 = "Ascend950DT_9582"
_BUCKET = 4


def _assert_complement(timing: ObsWallTiming) -> None:
    assert 0 <= timing.s_ns <= timing.a_ns <= timing.b_ns <= timing.w_ns
    assert timing.wall_ns - timing.forward_ns == (
        timing.a_ns - timing.s_ns + timing.w_ns - timing.b_ns
    ) == sum((
        timing.host_dispatch_work_exposed_ns, timing.stars_uncovered_issue_ns,
        timing.stream_sync_edges_ns, timing.d2h_barriers_ns, timing.uncovered_gap_ns,
    ))


def test_overlapping_engine_intervals_are_charged_once() -> None:
    engine = Engine(())
    intervals = tuple(
        DispatchInterval(kind, engine.submit(kind, release=start / 1_000_000, latency=(end - start) / 1_000_000))
        for kind, start, end in (
            ("host", 1, 8), ("host", 2, 4), ("stars", 0, 7), ("sync", 6, 10), ("d2h", 9, 12),
        )
    )
    engine.advance()
    timing = settle_obs_wall(0, 4, 7, 13, intervals)
    _assert_complement(timing)
    assert (timing.host_dispatch_work_exposed_ns, timing.stars_uncovered_issue_ns,
            timing.stream_sync_edges_ns, timing.d2h_barriers_ns, timing.uncovered_gap_ns) == (4, 1, 2, 2, 1)
    assert timing.host_dispatch_work_ns == 9
    assert timing.stars_issue_service_ns == 7
    with pytest.raises(ValueError, match="obs_wall_forward_outside_wall"):
        replace(timing, b_ns=14)
    with pytest.raises(ValueError, match="obs_wall_complement_does_not_conserve_span"):
        replace(timing, uncovered_gap_ns=0)


def test_shared_signal_counts_once_per_signal_across_consumers() -> None:
    engine = Engine(())
    release = engine.submit("release", release=2 / NS_PER_MS)
    later = engine.submit("later", release=4 / NS_PER_MS)
    signal = engine.submit("shared", release=9 / NS_PER_MS)
    independent = engine.submit("independent", release=9 / NS_PER_MS)
    engine.advance()
    timing = settle_obs_wall(0, 10, 11, 12, (
        DispatchInterval("sync", signal, Slot.of((release,))),
        DispatchInterval("sync", signal, Slot.of((release,))),
        DispatchInterval("sync", signal, Slot.of((later,))),
        DispatchInterval("sync", independent, Slot.of((release,))),
    ))
    _assert_complement(timing)
    assert timing.stream_sync_service_ns == 14
    assert timing.stream_sync_edges_ns == 7


@pytest.fixture
def isolated_replay():
    case = compose_clean_case("qwen3-8b", _A5, options={
        "admission_mode": _PROBE, "layers": 1, "tp": 1, "num_devices": 1,
        "prompt_tokens": 32, "output_tokens": 4, "concurrency": 1,
    })
    evaluation = context_for(case, None, None, None)
    replay = DeclaredGraphReplay(
        case, evaluation.cost, bindings=evaluation.bindings, evaluation=evaluation,
        engine=Engine(()), namespace="decode:",
        submission=SubmissionPolicy(scheduler_ms=0.002, completion_ms=0.003),
    )
    return case, replay


def test_isolated_pd_preserves_origin_wall_and_reserves_only_forward(isolated_replay) -> None:
    case, replay = isolated_replay
    view = RequestView.create("request", 1, 128, True, "decode")
    evaluated = evaluate_clean_step(case, StepRequest("decode", 1, 128, requests=(view,), admission_mode=_PROBE))
    assert isinstance(evaluated, OriginStepEvaluation)
    origin = evaluated.evaluated_origin
    sealed = origin.summary.obs_wall.value
    assert sealed.wall_ns > sealed.forward_ns

    engine = replay.engine
    release = engine.submit("prior_step", latency=0.01)
    step = replay.submit_isolated_step(IterationPlan((view,)), view, origin, after=(release,))
    engine.advance()
    timing = step.obs_wall
    _assert_complement(timing)
    scheduler_ns = clock_ns(replay.submission.scheduler_ms)
    completion_ns = clock_ns(replay.submission.completion_ms)
    shift = clock_ns(release.time) + scheduler_ns - sealed.s_ns
    assert (timing.a_ns, timing.b_ns, timing.w_ns) == (
        shift + sealed.a_ns, shift + sealed.b_ns, shift + sealed.w_ns + completion_ns,
    )
    assert timing.host_dispatch_work_exposed_ns == sealed.host_dispatch_work_exposed_ns + scheduler_ns + completion_ns
    assert timing.uncovered_gap_ns == sealed.uncovered_gap_ns + clock_ns(release.time)
    assert clock_ns(engine.serviced["decode:die0:device_commit"]) == sealed.forward_ns


def test_pd_retirement_trace_attributes_scheduler_and_completion(isolated_replay) -> None:
    case, replay = isolated_replay
    memory = Memory(case)
    request, = case.workload.requests
    scheduler = Scheduler(case, [request], memory)
    assert memory.resize(0, request.request_id, 1, query_tokens=1)
    memory.defer_release(0, request.request_id, steps=1)
    flights = {}
    _submit_pd_retirements(
        "decode", (0,), {"decode": [scheduler]}, {"decode": memory},
        {"decode": replay}, replay.engine, flights, 0,
    )
    replay.engine.advance()
    step = flights["decode", 0]
    timing = step.obs_wall
    _assert_complement(timing)
    assert step.mode == "retire" and timing.forward_ns == 0 and timing.wall_ns > 0
    assert timing.host_dispatch_work_exposed_ns == timing.host_dispatch_work_ns == timing.wall_ns
    assert timing.uncovered_gap_ns == 0
    assert step.to_dict()["obs_wall"] == project_json(timing)


def test_mtp_origin_archetypes_follow_the_executed_dspark_slot() -> None:
    opts = {
        "admission_mode": _PROBE, "layers": 4, "tp": 1, "spec_method": "dspark",
        "mtp_proposal_tokens": 1, "mtp_acceptance_length": 1.0,
    }
    case = compose_clean_case("deepseek-v4.1-flash", "Ascend910_9362", options=opts)
    aux = case.model.auxiliary.value
    assert not aux.mtp.present
    dspark = aux.dspark
    assert dspark.value.kind == "dspark"
    assert dspark.value.layers > 0
    scenario = resolve_scenario(build_clean_spec("deepseek-v4.1-flash", "Ascend910_9362", options=opts))
    built = build_logical_graph(resolve_step(scenario, VerifyRequest(bs=1, ctx=128, proposal_tokens=1)))
    draft_nodes = [node for node in built.nodes_by_rank[0][1] if node.op_id.startswith("draft0.")]
    draft_layers = {node.layer_idx for node in draft_nodes if node.layer_idx >= 0}
    assert len(draft_layers) == dspark.value.layers
    assert any(node.op_id == "draft0.proposals" for node in draft_nodes)


@pytest.mark.parametrize("mode", ("full", "piecewise", "shipping_eager", "raw_eager"))
def test_origin_wall_is_monotonic_at_capture_bucket_edges(mode: str) -> None:
    options = {"admission_mode": _PROBE, "layers": 1, "tp": 1, "concurrency": _BUCKET + 1,
               "graph_capture_mode": mode if mode in {"full", "piecewise"} else "none",
               "raw_eager": mode == "raw_eager"}
    case = compose_clean_case("qwen3-8b", _A5, options=options)
    timings = []
    buckets = []
    for sequences in (_BUCKET - 1, _BUCKET, _BUCKET + 1):
        request = StepRequest("decode", 1, 128, sequences, scope="model", admission_mode=_PROBE)
        evaluated = evaluate_clean_step(case, request)
        assert isinstance(evaluated, OriginStepEvaluation)
        summary = evaluated.evaluated_origin.summary
        timing = summary.obs_wall.value
        _assert_complement(timing)
        assert timing.wall_ns == summary.step_span_ns
        assert summary.effective_tokens_per_step == sequences
        capture = evaluated.evaluated_origin.step_capture_summary.value
        if mode in {"full", "piecewise"}:
            assert capture.capture_mode == f"aclgraph_{mode}"
        else:
            assert capture.capture_mode == "eager"
        buckets.append(capture.capture_bucket.value_or(0))
        timings.append(timing)
    wall = [timing.wall_ns for timing in timings]
    complement = [timing.wall_ns - timing.forward_ns for timing in timings]
    assert complement == sorted(complement)
    if mode in {"full", "piecewise"}:
        assert buckets == [_BUCKET, _BUCKET, 2 * _BUCKET]
        assert complement[0] == complement[1]
        assert wall[2] >= max(wall[:2])
    else:
        assert wall == sorted(wall)


def test_two_async_decode_steps_observe_result_before_next_dispatch() -> None:
    case = compose_clean_case("qwen3-8b", _A5, options={
        "admission_mode": _PROBE, "layers": 1, "tp": 1, "concurrency": 1,
        "async_scheduling": True, "graph_capture_mode": "full",
        "prompt_tokens": 32, "output_tokens": 4,
    })
    case = replace(case, runtime=replace(case.runtime, serving_io={
        "d2h": {"bytes_per_s": 10_000_000, "bytes_per_token": 4, "latency_us": 3.25},
        "host_result_ms": 0.002,
    }))
    observed: list[ScheduledIteration] = []
    predict(case, observer=observed.append, max_model_steps=3, event_limit=0, admission_mode=_PROBE)
    decode = [step for step in observed if step.mode == "decode"]
    assert len(decode) >= 2
    for first, second in pairwise(decode):
        for step in (first, second):
            timing = step.obs_wall
            _assert_complement(timing)
            assert timing.d2h_barriers_ns > 0
            assert timing.w_ns >= max(clock_ns(event.time) for event in step.host_results.values())
            assert step.to_dict()["obs_wall"] == project_json(timing)
        assert first.obs_wall.w_ns <= second.obs_wall.s_ns
        assert min(clock_ns(event.time) for _, _, event in second.host_submits) >= first.obs_wall.w_ns


def test_speculative_origin_preserves_eagle3_labels_and_clock() -> None:
    case = compose_clean_case("qwen3-32b", _A5, options={
        "admission_mode": _PROBE, "layers": 4, "tp": 1, "spec_method": "eagle3",
        "draft_model": "angelslim/qwen3-32b_eagle3",
        "mtp_proposal_tokens": 2, "mtp_acceptance_length": 1.0,
        "graph_capture_mode": "full_decode_only", "prompt_tokens": 512, "output_tokens": 16,
    })
    request = StepRequest("decode", 3, 512, 1, scope="model", admission_mode=_PROBE)
    evaluated = evaluate_clean_step(case, request)
    assert isinstance(evaluated, OriginStepEvaluation)
    bundle = project_sealed_winner(evaluated.evaluated_origin, evaluated.physical_plan, request, model_name="qwen3-32b")
    assert bundle.spec_method.upper() == "EAGLE3"
    timing = evaluated.evaluated_origin.summary.obs_wall.value
    _assert_complement(timing)
    assert bundle.kpi_receipt.value.obs_wall.value == timing


@pytest.mark.live_npu
@pytest.mark.case_timeout(45)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
def test_live_two_step_pinned_copy_read_after_ready() -> None:
    import torch
    import torch_npu

    torch_npu.npu.set_device(0)
    device = torch.device("npu", 0)
    host = torch.empty(8, dtype=torch.int32, pin_memory=True)
    compute = torch_npu.npu.Stream()
    copy = torch_npu.npu.Stream()
    previous_wall = 0
    for expected in (1, 2):
        release = monotonic_ns()
        with torch_npu.npu.stream(compute):
            forward_start = monotonic_ns()
            output = torch.full_like(host, expected, device=device)
            ready = torch_npu.npu.Event()
            ready.record()
        ready.synchronize()
        forward_end = monotonic_ns()
        with torch_npu.npu.stream(copy):
            host.copy_(output, non_blocking=True)
            copied = torch_npu.npu.Event()
            copied.record()
        copied.synchronize()
        wall = monotonic_ns()
        assert previous_wall <= release <= forward_start <= forward_end <= wall
        assert host.tolist() == [expected] * host.numel()
        previous_wall = wall
