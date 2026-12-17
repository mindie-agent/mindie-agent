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

from _support.clean_step import compose_clean_case, evaluate_clean_step
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import analyze_network_efficiency
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.prediction.network.analysis import _receipt_graph_report
from mindie_agent.sim.schema.report import US_PER_MS
from mindie_agent.sim.schema.step import StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

_SKU = "Ascend950DT_9582"


def test_network_overlays_preserve_modeled_work_without_receipt_identity():
    case = compose_clean_case("qwen3-8b", _SKU, options={"admission_mode": _PROBE, "layers": 1, "runtime_stack": "vllm_ascend"})
    request = StepRequest("decode", admission_mode=_PROBE, context=64, scope="model")
    step = evaluate_clean_step(case, request)
    _, origin, _ = CanonicalOriginSpine.analyze_network_efficiency(case, request)
    assert origin.summary.step_span_us == step.evaluated_origin.summary.step_span_us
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
    case = compose_clean_case("qwen3-8b", _SKU, options={"admission_mode": _PROBE, "layers": 1})
    request = StepRequest("decode", admission_mode=_PROBE, context=64, scope="model")
    step = evaluate_clean_step(case, request)
    plan, origin, _ = CanonicalOriginSpine.analyze_network_efficiency(case, request)
    assert origin.summary.step_span_us == step.evaluated_origin.summary.step_span_us
    baseline = analyze_network_efficiency(case, admission_mode=_PROBE, context=64, scope="model")
    graph = _receipt_graph_report(plan, origin, None)
    entry = graph.timeline[0]
    first = {
        "id": entry.occurrence.node_id, "op_id": entry.op_id, "family": entry.family,
        "replica": entry.occurrence.replica.value, "stage": entry.stage,
        "predecessors": entry.occurrence.predecessors.value, "ready_ms": entry.ready.value,
        "complete_ms": entry.complete.value, "elapsed_ms": entry.elapsed,
        "resource_ids": {item.resource: item.identity for item in entry.occurrence.service.identities},
    }
    truncated_graph = {"boundary": graph.boundary, "timeline": [first], "duration_ms": first["complete_ms"]}

    external = analyze_network_efficiency(case, admission_mode=_PROBE, context=64, scope="model", graph_report=truncated_graph)

    assert baseline["receipt_sha256"] == origin.receipt_sha256
    assert baseline["physical_plan_sha256"] == origin.physical_plan_sha256
    assert len(baseline["occurrence_dag"]["nodes"]) > 1
    assert len(external["occurrence_dag"]["nodes"]) == 1
    assert external["critical_path_nodes"] == [first["id"]]
    assert external["graph_duration_ms"] == external["attribution"]["span_ms"] == first["complete_ms"]
    assert "receipt_sha256" not in external
    assert "physical_plan_sha256" not in external
