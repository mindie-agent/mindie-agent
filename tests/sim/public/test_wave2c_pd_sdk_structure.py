# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise the PD origin replay and the SDK serving and structure contracts."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import api
from mindie_agent.sim.hub.roofline import US_PER_MS
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.pd_connector.connector import ClusterFabricTopology
from mindie_agent.sim.public.api import simulate_service
from mindie_agent.sim.public.api_support import compile_origin_step, evaluate_origin_step
from mindie_agent.sim.public.structure import export_structure
from mindie_agent.sim.public.workflow_efficiency import (
    analyze_efficiency_4d,
    project_origin_efficiency_4d,
)
from mindie_agent.sim.public.workflow_facade import compare_skus_public, export_one_layer_probe_plan
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware_links import Link, MessageFlow
from mindie_agent.sim.schema.json_codec import FrozenJsonMapping
from mindie_agent.sim.schema.json_wire import plain_json_object
from mindie_agent.sim.schema.step import (
    NS_PER_MS,
    Phase,
    ReplayOptions,
    ServiceEvaluation,
    StepRequest,
    StructureRequest,
)
from mindie_agent.sim.schema.workload import RequestView
from mindie_agent.sim.solve import _EvaluatedRole, _origin_roofline, solve_deployment

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier0


def _case(model: str = "qwen3-8b", **options: Any) -> Case:
    return api.compose_case(model, "a5", options={
        "admission_mode": _PROBE,
        "layers": 1, "prompt_tokens": 32, "output_tokens": 2, **options,
    })


def _pd_declaration(case: Case) -> dict[str, Any]:
    return {
        **plain_json_object(case.to_dict()),
        "pools": {
            "prefill": {"slo": {"ttft_ms": 100}},
            "decode": {"slo": {"tpot_ms": 100}},
        },
        "connector": {"bytes_per_s": 12.5e9},
    }


def _evaluate_view(case: Case, view: RequestView) -> EvaluatedOriginReceipt:
    phase: Phase = "prefill" if view.phase == "prefill" else "decode"
    return CanonicalOriginSpine._evaluate_sla_step(case, StepRequest(
        phase, view.q_len, view.context, admission_mode=_PROBE, scope="model",
        requests=(view,), draft_prepare=view.draft_prepare,
    ))


def test_pd_fabric_transport_freezes_placement_and_endpoint_rates():
    source, destination = 3, 5
    nodes = {source: 0, destination: 1}
    topology = ClusterFabricTopology(
        Link("connector", 1_000, (0, 1)), nodes, legacy_link_name="shared-fabric",
        rank_endpoints=((source, 300.0, "custom-port"),),
    )
    rail = "second-rail"
    flow = MessageFlow(source, destination, 256, rail_id=Slot.of(rail))
    expected_cuts = topology.cuts(source, destination, rail)
    expected_chunk = topology.route_message(replace(flow, payload_bytes=128))
    plan = topology.transport_plan((flow,), chunk_bytes=128)

    nodes[destination] = 2
    topology.rank_endpoints[source] = (100.0, "different-port")
    assert topology.cuts(source, destination, rail) != expected_cuts
    assert plan.topology.cuts(source, destination, rail) == expected_cuts
    assert {resource.name: resource.rate for resource in plan.resources()} == expected_cuts
    assert tuple(plan.flows[0].chunks) == (expected_chunk, expected_chunk)


def test_pd_isolated_steps_follow_the_active_replica_and_cached_prefix():
    case = _case(tp=2, dp=2, num_devices=4, concurrency=2, arrival_gap_ms=10,
                 prefix_tokens=24, max_num_batched_tokens=8, enable_chunked_prefill=False)
    prefill_views: list[RequestView] = []

    def evaluate_prefill(pool: Case, view: RequestView) -> EvaluatedOriginReceipt:
        prefill_views.append(view)
        return _evaluate_view(pool, view)

    report: dict[str, Any] = CanonicalOriginSpine.predict_pd(
        _pd_declaration(case), trace_limit=4, event_limit=0, admission_mode=_PROBE,
        evaluate_isolated_prefill=evaluate_prefill, evaluate_isolated_decode=_evaluate_view,
    )
    assert report["status"] == "modeled"
    assert report["execution"]["prefill_replay_basis"] == "isolated_origin_step"
    assert report["execution"]["decode_replay_basis"] == "first_and_tail_origin_steps"
    assert [(view.request_id, view.context, view.q_len) for view in prefill_views] == [
        ("req-0", 24, 8), ("req-1", 24, 8),
    ]
    assert [(step["pool"], step["replica"]) for step in report["traces"]] == [
        ("prefill", 0), ("decode", 0), ("prefill", 1), ("decode", 1),
    ]
    assert report["execution"]["handoffs"] == 2
    assert report["metrics"]["output_tokens"] == 4


def test_pd_isolated_steps_commit_speculative_moe_decode():
    case = _case("qwen3.5-35b-a3b", output_tokens=5, mtp_proposal_tokens=1,
                 spec_method="mtp", mtp_acceptance_length=2.0)
    report: dict[str, Any] = CanonicalOriginSpine.predict_pd(
        _pd_declaration(case), trace_limit=3, event_limit=32, admission_mode=_PROBE,
        evaluate_isolated_prefill=_evaluate_view, evaluate_isolated_decode=_evaluate_view,
    )
    assert report["status"] == "modeled"
    assert report["metrics"]["output_tokens"] == 5
    assert [event["metadata"]["boundary"] for event in report["events"]
            if "origin_sha256" in event["metadata"]] == [
        "isolated_prefill_origin", "isolated_decode_origin", "isolated_decode_origin",
    ]


def test_pd_chunked_prefill_retains_shared_engine():
    report: dict[str, Any] = CanonicalOriginSpine.predict_pd(
        _pd_declaration(_case(max_num_batched_tokens=8, enable_chunked_prefill=True)),
        event_limit=0, admission_mode=_PROBE,
        evaluate_isolated_prefill=_evaluate_view, evaluate_isolated_decode=_evaluate_view,
    )
    assert report["status"] == "modeled"
    assert report["execution"]["prefill_replay_basis"] == "shared_engine"
    assert report["execution"]["decode_replay_basis"] == "shared_engine"
    assert report["metrics"]["output_tokens"] == 2


def test_pd_batched_steps_report_shared_engine():
    report = CanonicalOriginSpine.predict_pd(
        _pd_declaration(_case(concurrency=4, dp=1)), event_limit=0, admission_mode=_PROBE,
        evaluate_isolated_prefill=_evaluate_view, evaluate_isolated_decode=_evaluate_view,
    )
    assert report["execution"]["peak_batch_per_dp"] == {"prefill": 4, "decode": 4}
    assert report["execution"]["prefill_replay_basis"] == "shared_engine"
    assert report["execution"]["decode_replay_basis"] == "shared_engine"


def test_pd_mixed_steps_report_both_replay_paths():
    case = _case(concurrency=3, dp=1)
    first, *rest = case.workload.requests
    requests = (first, *(replace(request, arrival_ms=20.0) for request in rest))
    case = replace(case, workload=replace(case.workload, requests=requests))
    report = CanonicalOriginSpine.predict_pd(
        _pd_declaration(case), event_limit=0, admission_mode=_PROBE,
        evaluate_isolated_prefill=_evaluate_view, evaluate_isolated_decode=_evaluate_view,
    )
    assert report["execution"]["prefill_replay_basis"] == "mixed"
    assert report["execution"]["decode_replay_basis"] == "mixed"


def test_pd_isolated_steps_charge_runtime_submission():
    case = _case()
    submission = {"scheduler_ms": 0.125, "completion_ms": 0.25}
    with_submission = replace(case, runtime=replace(case.runtime, submission=submission))

    baseline, measured = (
        CanonicalOriginSpine.predict_pd(
            _pd_declaration(declaration), trace_limit=2, event_limit=0, admission_mode=_PROBE,
            evaluate_isolated_prefill=_evaluate_view, evaluate_isolated_decode=_evaluate_view,
        )
        for declaration in (case, with_submission)
    )
    assert measured["execution"]["prefill_replay_basis"] == "isolated_origin_step"
    assert measured["execution"]["decode_replay_basis"] == "first_and_tail_origin_steps"
    for original, replayed in zip(baseline["traces"], measured["traces"], strict=True):
        assert replayed["duration_ms"] == pytest.approx(original["duration_ms"] + sum(submission.values()))
        assert replayed["end_ms"] - replayed["device_end_ms"] == pytest.approx(submission["completion_ms"])
        summary = measured["execution"]["step_summary"][replayed["pool"]]["total"]
        assert summary["steps"] == summary["request_events"]["commits"] == 1
        assert summary["duration_ms"]["sum"] == pytest.approx(replayed["duration_ms"])


def test_pd_cross_replica_collectives_replay_idle_peers():
    case = _case("qwen3-30b-a3b", dp=2, tp=1, ep=2, num_devices=2)

    def unexpected_isolated_step(_case: Case, _view: RequestView) -> EvaluatedOriginReceipt:
        pytest.fail("A single request still needs its coupled EP peers")

    report = CanonicalOriginSpine.predict_pd(
        _pd_declaration(case), event_limit=0, admission_mode=_PROBE,
        evaluate_isolated_prefill=unexpected_isolated_step, evaluate_isolated_decode=unexpected_isolated_step,
    )
    assert report["status"] == "modeled"
    assert report["execution"]["handoffs"] == 1
    assert report["metrics"]["output_tokens"] == 2


def test_pd_replays_shared_stars_controllers_on_the_shared_engine():
    case = _case(dp=2, num_devices=2, concurrency=2)
    dies = []
    for die in case.machine.dies:
        dispatch = die.dispatch_sync.value
        stars = replace(dispatch.stars, queue_scope="node", issue_interval_us=0.5)
        dies.append(replace(die, dispatch_sync=Slot.of(replace(dispatch, stars=stars))))
    case = replace(case, machine=replace(case.machine, dies=tuple(dies)))
    report = CanonicalOriginSpine.predict_pd(
        _pd_declaration(case), event_limit=0, admission_mode=_PROBE,
        evaluate_isolated_prefill=_evaluate_view, evaluate_isolated_decode=_evaluate_view,
    )
    assert report["status"] == "modeled"
    assert report["execution"]["peak_batch_per_dp"] == {"prefill": 1, "decode": 1}
    assert report["execution"]["prefill_replay_basis"] == "shared_engine"
    assert report["execution"]["decode_replay_basis"] == "shared_engine"


@pytest.mark.parametrize("disaggregated", [False, True], ids=["colocated", "pd"])
def test_sdk_service_returns_frozen_serving_metrics(disaggregated: bool):
    case = _case()
    declaration = _pd_declaration(case) if disaggregated else case
    result = api.evaluate_service(declaration, admission_mode=_PROBE)
    assert isinstance(result, ServiceEvaluation)
    assert result.summary["schema"] == "mindie-sim.predict/2"
    assert result.summary["status"] == "modeled"
    metrics = result.summary["metrics"]
    assert isinstance(metrics, FrozenJsonMapping)
    assert (result.completed_requests, result.emitted_tokens) == (1, 2)
    assert result.span_ms > 0
    assert result.span_ms == metrics["makespan_ms"]
    legacy = simulate_service(declaration, admission_mode=_PROBE, event_limit=0)
    assert legacy["production_entry"] == "simulate_service"
    assert legacy["metrics"]["makespan_ms"] == result.span_ms
    with pytest.raises(ModelingError, match="service_replay_requires_shared_execution"):
        api.evaluate_service(declaration, admission_mode=_PROBE, replay=ReplayOptions(isolated=True))


def test_modeling_bounds_are_bound_to_the_origin_step():
    case = _case()
    request = StepRequest("decode", admission_mode=_PROBE, context=32, scope="model")
    step = api.evaluate_step(case, request)
    report = api.evaluate_modeling(case, request)
    bounds = report.bounds
    assert bounds.t_sim_ns == round(step.span_ms * NS_PER_MS)
    assert 0 < bounds.l_hw_global_ns <= bounds.l_arch_practical_ns <= bounds.t_sim_ns
    assert report.optimization_evaluated == report.fusion_evaluated == 0
    with pytest.raises(ModelingError, match="modeling_requires_complete_step"):
        api.evaluate_modeling(case, request, replay=ReplayOptions(include_submission=True))
    with pytest.raises(ModelingError, match="modeling_positive_trial_budget_required"):
        api.evaluate_modeling(case, request, search=True, max_trials=0)


def test_internal_solve_rejects_artifacts_without_a_writer(tmp_path: Path):
    path = tmp_path / "solve.xlsx"
    with pytest.raises(ModelingError, match="^solve_artifacts_require_public_solve$"):
        solve_deployment("qwen3-8b", "a5", admission_mode=_PROBE, xlsx_path=path)
    assert not path.exists()


@pytest.mark.parametrize(("model", "sku"), [("deepseek-v3", "a5"), ("qwen3.5-35b-a3b", "a2")])
def test_pd_solver_with_undeclared_catalog_mtp(model: str, sku: str):
    solution = api.solve_deployment(
        model, sku, admission_mode=_PROBE, deployment_mode="pd_disaggregated", mode="simulation",
        layers=1, num_devices=2, prompt_tokens=256, output_tokens=8, ttft_slo_ms=500, tpot_slo_ms=100,
        pinned_parallel={"tp": 1, "dp": 1, "ep": 1}, max_sequences_per_dp=1, jobs=1,
        exclude_optimizations=("mla_prolog_fusion",),
    )
    assert solution["feasible"] is True
    assert solution["recommended_deployment"]["best_configuration"]["mtp_proposal_tokens"] == 0


def test_compare_skus_uses_ttft_for_prefill_and_projects_the_winners():
    report = compare_skus_public(
        "qwen3-8b", admission_mode=_PROBE, skus=("a3", "a5"), deployment_mode="pd_prefill", mode="simulation",
        layers=1, num_devices=1, context=32, output_budget=1, sla_ms=250.0,
        pinned_parallel={"tp": 1, "dp": 1, "ep": 1}, max_batch=1, jobs=1,
        efficiency_options={"phase": "prefill"},
    )
    for solution in report["comparison"]["per_sku"].values():
        assert solution["scenario"]["ttft_slo_ms"] == 250.0
        assert solution["scenario"]["tpot_slo_ms"] is None
        assert solution["efficiency_4d"]["phase"] == "prefill"
        assert solution["efficiency_4d"]["roofline"]["realized_ms"] == pytest.approx(
            solution["bottleneck_roofline"]["step_ms"], abs=1e-6,
        )


def test_compare_skus_requires_an_explicit_device_budget():
    with pytest.raises(ModelingError, match="missing_required_scenario_fields:num_devices"):
        compare_skus_public("qwen3-8b", admission_mode=_PROBE, skus=("a3", "a5"), context=32, output_budget=1)


def test_compare_skus_validates_all_calibrations_before_solving():
    with pytest.raises(ValueError, match="CALIBRATION_SKU_MISMATCH"):
        compare_skus_public(
            "unknown-model", admission_mode=_PROBE, skus=("a3", "a5"), num_devices=1, context=32, output_budget=1,
            calibration_bundle={"sku": "Ascend910_9392"},
        )


def test_efficiency_rejects_unknown_options():
    with pytest.raises(ValueError, match="^efficiency_unknown_options:bogus_flag$"):
        analyze_efficiency_4d(_case(), admission_mode=_PROBE, bogus_flag=1)


@pytest.mark.parametrize(("tp", "dp"), [(2, 2), (1, 4)])
def test_moe_family_exposure_conserves_wall_time_across_replicas(tp: int, dp: int):
    case = api.compose_case("qwen3-30b-a3b", "Ascend910_9382", options={
        "admission_mode": _PROBE,
        "tp": tp, "dp": dp, "ep": 4, "num_devices": 4,
        "layers": 1, "prompt_tokens": 32, "output_tokens": 2,
    })
    request = StepRequest("decode", admission_mode=_PROBE, context=128, scope="model")
    spine, _, _, plan = compile_origin_step(case, request)
    origin = evaluate_origin_step(spine, plan, request, ReplayOptions())
    assert {kernel.occurrence_key[0] for kernel in origin.kernels} == set(range(dp))

    projected = project_origin_efficiency_4d(origin, request)
    analyzed = analyze_efficiency_4d(case, admission_mode=_PROBE, context=request.context, scope=request.scope)
    assert analyzed["breakdown_by_family"] == projected["breakdown_by_family"]

    winner = _EvaluatedRole("colocated", plain_json_object(case.to_dict()), request, origin, None)
    solved = _origin_roofline(winner)
    # The host bucket includes exposed launch and DMA kernels alongside host waits.
    kernel_host_ns = sum(kernel.exposed_ns for kernel in origin.kernels if kernel.bound_type in ("launch", "host_dma"))
    host_wait_ns = round(origin.summary.exposed_host_bubble_us * US_PER_MS) - kernel_host_ns
    wait_ms = (host_wait_ns + origin.summary.idle_or_wait_ns) / NS_PER_MS
    for families, realized_ms in (
        (projected["breakdown_by_family"], projected["roofline"]["realized_ms"]),
        (solved["top_families"], solved["step_ms"]),
    ):
        assert sum(row["exposed_ms"] for row in families) + wait_ms == pytest.approx(realized_ms, abs=1e-5)


def test_sdk_solve_accepts_the_canonical_artifact_writer_option():
    solution = api.solve_deployment(
        "qwen3-8b", "a5", admission_mode=_PROBE, deployment_mode="pd_prefill", mode="simulation",
        layers=1, num_devices=1, prompt_tokens=32, output_tokens=1, ttft_slo_ms=100,
        pinned_parallel={"tp": 1, "dp": 1, "ep": 1}, max_sequences_per_dp=1,
        artifact_writer=None,
    )
    assert solution["schema"] == "mindie-sim.deployment-solution/1"
    assert solution["deployment_mode"] == "pd_prefill"


def test_structure_exports_keep_the_typed_and_profiler_wire_contracts():
    case = _case()
    request = StepRequest("prefill", admission_mode=_PROBE, tokens=32, scope="model")
    typed = api.export_structure(case, StructureRequest(request))
    wire = export_structure(case, admission_mode=_PROBE, phase="prefill", tokens=32)
    assert typed.payload["schema"] == "mindie-sim.canonical-structure/1"
    assert typed.graph_id == typed.payload["physical_plan_sha256"]
    assert wire["schema_version"] == "mindie-model-structure/1"
    assert wire["execution"]["phase"] == request.phase
    assert {"iteration_input", "embedding", "logits"} <= {node["op_id"] for node in wire["nodes"]}
    attributed = export_structure(
        case, admission_mode=_PROBE, phase="prefill", tokens=32,
        source={"kind": "case_file", "admission_mode": "certified_shipping", "provenance_tier": "SEALED_SIMULATION"},
    )
    assert attributed["graph_id"] == wire["graph_id"]
    assert attributed["source"] == {
        "kind": "case_file", "admission_mode": _PROBE.value, "provenance_tier": "UNCERTIFIED_STRUCTURAL_PROBE",
    }


def test_one_layer_plan_is_an_explicit_timing_free_probe():
    plan = export_one_layer_probe_plan("qwen3-8b", sku="a3", input_len=16, output_len=2)
    assert plan["timing_free"] is True and plan["admission_mode"] == _PROBE.value
    prefill, decode = plan["cases"]
    assert (prefill["phase"], prefill["tokens"], prefill["context"]) == ("prefill", 16, 0)
    assert (decode["phase"], decode["tokens"], decode["context"]) == ("decode", 1, 16)
    assert prefill["graph_id"] != decode["graph_id"]
    assert all(row["layers"] == 1 and row["node_count"] > 0 for row in (prefill, decode))
