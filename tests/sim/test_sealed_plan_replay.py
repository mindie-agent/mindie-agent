# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression coverage for sealed physical candidates and SDK receipt projection."""

import json
from dataclasses import fields, replace
from time import monotonic

from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import analyze_network_efficiency, api
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import canonical_json_value
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.optimization.framework_solver import (
    FrameworkSolveBudget,
    apply_physical_contractions,
    private_l2_trial,
    replay_physical_trial,
)
from mindie_agent.sim.optimization.ladder import _CROSS_UNIT_LEVEL, _collect_physical_contractions
from mindie_agent.sim.prediction.network.analysis import _receipt_graph_report
from mindie_agent.sim.rewrite.apply import resolve_scenario
from mindie_agent.sim.schema.report import US_PER_MS
from mindie_agent.sim.schema.step import NS_PER_MS, ReplayOptions, StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

_SKU = "Ascend950DT_9582"


def _reconstruct(plan):
    return PhysicalKernelPlan(**{
        field.name: getattr(plan, field.name) for field in fields(PhysicalKernelPlan) if field.init
    })


def test_private_l2_candidate_replays_from_sealed_leaf_programs():
    case = api.compose_case("qwen3-8b", _SKU, options={"admission_mode": _PROBE, "layers": 1, "quant": "w8a8"})
    request = StepRequest("decode", admission_mode=_PROBE, context=64)
    baseline = api.evaluate_step(case, request)
    candidate = private_l2_trial(baseline, allow_stream_fences=True)
    assert candidate.sealed_leaf_programs
    assert baseline.physical_plan.sealed_leaf_programs == ()
    wire = canonical_json_value(baseline.physical_plan)
    assert isinstance(wire, dict)
    assert ["sealed_leaf_programs", {"$tuple": []}] in wire["fields"]
    assert candidate.physical_plan_sha256 != replace(candidate, sealed_leaf_programs=()).physical_plan_sha256

    trial = replay_physical_trial(baseline, candidate, baseline.pipelines, ReplayOptions(), FrameworkSolveBudget(1))
    spine = CanonicalOriginSpine(case)
    replay = spine.evaluate(_reconstruct(candidate), request.scope)
    assert replay.receipt_sha256 == trial.evaluated_origin.receipt_sha256

    (occurrence, program), *remaining = candidate.sealed_leaf_programs
    delayed = replace(program, floor=replace(program.floor, minimum_ms=1.0))
    changed = replace(candidate, sealed_leaf_programs=((occurrence, delayed), *remaining))
    delayed_replay = spine.evaluate(_reconstruct(changed), request.scope)
    assert changed.physical_plan_sha256 != candidate.physical_plan_sha256
    delayed_kernel = next(kernel for kernel in delayed_replay.kernels if kernel.occurrence_key == occurrence)
    assert delayed_kernel.duration_ns >= NS_PER_MS
    assert delayed_replay.summary.step_span_us > replay.summary.step_span_us


def test_contracted_region_replays_from_sealed_phases():
    case = api.compose_case("qwen3-8b", _SKU, options={
        "admission_mode": _PROBE,
        "layers": 1, "quant": "bf16", "runtime_stack": "vllm_ascend",
    })
    request = StepRequest("decode", admission_mode=_PROBE, context=128, scope="model")
    baseline = api.evaluate_step(case, request)
    scenario = resolve_scenario(case, request)
    groups = _collect_physical_contractions(baseline, scenario, _CROSS_UNIT_LEVEL, monotonic() + 10)
    contraction = next(placed.items for group in groups for placed in group if placed.items)
    candidate, pipelines = apply_physical_contractions(baseline.physical_plan, contraction)
    assert candidate.sealed_region_programs
    assert candidate.physical_plan_sha256 != replace(candidate, sealed_region_programs=()).physical_plan_sha256
    for (_, program), item in zip(candidate.sealed_region_programs, contraction, strict=True):
        assert program.phase_handoffs_ms.value == item.program.handoff_ms

    trial = replay_physical_trial(baseline, candidate, pipelines, ReplayOptions(), FrameworkSolveBudget(1))
    replay = CanonicalOriginSpine(case).evaluate(_reconstruct(candidate), request.scope)
    assert replay.receipt_sha256 == trial.evaluated_origin.receipt_sha256


def test_network_overlays_preserve_modeled_work_without_receipt_identity():
    case = api.compose_case("qwen3-8b", _SKU, options={"admission_mode": _PROBE, "layers": 1, "runtime_stack": "vllm_ascend"})
    step = api.evaluate_step(case, StepRequest("decode", admission_mode=_PROBE, context=64, scope="model"))
    origin = step.evaluated_origin
    baseline = analyze_network_efficiency(case, admission_mode=_PROBE, context=64, scope="model")
    kernel = next(row for row in baseline["operators"] if row["operator_kind"] == "cv_fused")
    op_id = kernel["op_id"]
    overlay = analyze_network_efficiency(
        case, admission_mode=_PROBE, context=64, scope="model",
        observed_durations_ms={op_id: 0.25},
        pmu_by_op={op_id: {"aic_mac_time_us": 4.0, "aiv_vec_time_us": 4.0, "compute_span_us": 5.0}},
    )
    observed = next(row for row in overlay["operators"] if row["op_id"] == op_id)
    assert observed["duration_ms"] == 0.25
    assert observed["cv_overlap_ratio"] == 0.75
    assert baseline["receipt_sha256"] == origin.receipt_sha256
    assert baseline["physical_plan_sha256"] == origin.physical_plan_sha256
    assert baseline["graph_duration_ms"] == origin.summary.step_span_us / US_PER_MS
    assert "receipt_sha256" not in overlay
    assert "physical_plan_sha256" not in overlay
    assert overlay["graph_duration_ms"] == overlay["operator_sum_ms"]
    assert overlay["network_mbu"] == origin.summary.mbu
    assert overlay["total_hbm_bytes"] == sum(kernel.hbm_total_bytes for kernel in origin.kernels)
    assert overlay["critical_path_roofline_ms"] == origin.summary.l_star_critical_path_us / US_PER_MS
    assert overlay["physical_resource_cut_ms"] == origin.summary.l_star_resource_cut_us / US_PER_MS
    assert overlay["occurrence_dag"] == baseline["occurrence_dag"]
    assert overlay["attribution"]["span_ms"] == baseline["graph_duration_ms"]
    assert json.loads(json.dumps(overlay, allow_nan=False)) == overlay


def test_network_external_graph_cannot_claim_canonical_receipt():
    case = api.compose_case("qwen3-8b", _SKU, options={"admission_mode": _PROBE, "layers": 1})
    request = StepRequest("decode", admission_mode=_PROBE, context=64, scope="model")
    step = api.evaluate_step(case, request)
    origin = step.evaluated_origin
    baseline = analyze_network_efficiency(case, admission_mode=_PROBE, context=64, scope="model")
    graph = _receipt_graph_report(step.physical_plan, origin, None)
    first, *_ = graph["timeline"]
    truncated_graph = {**graph, "timeline": [first], "duration_ms": first["complete_ms"]}

    external = analyze_network_efficiency(case, admission_mode=_PROBE, context=64, scope="model", graph_report=truncated_graph)

    assert baseline["receipt_sha256"] == origin.receipt_sha256
    assert baseline["physical_plan_sha256"] == origin.physical_plan_sha256
    assert len(baseline["occurrence_dag"]["nodes"]) > 1
    assert len(external["occurrence_dag"]["nodes"]) == 1
    assert external["critical_path_nodes"] == [first["id"]]
    assert external["graph_duration_ms"] == external["attribution"]["span_ms"] == first["complete_ms"]
    assert "receipt_sha256" not in external
    assert "physical_plan_sha256" not in external
