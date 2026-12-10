# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from dataclasses import replace
from pickle import dumps, loads

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import api
from mindie_agent.sim.export.ooxml import Worksheet
from mindie_agent.sim.export.xlsx_summary import populate_summary_sheet
from mindie_agent.sim.ir.total_values import Metric, Slot
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.public.api_support import (
    compile_origin_step,
    evaluate_origin_step,
    project_origin_step,
)
from mindie_agent.sim.public.origin import OriginStepEvaluation, finalize_evaluation
from mindie_agent.sim.public.reporting import (
    TamperedSurfaceProjectionError,
    _attach_serving_plan,
    project_surface_metrics,
    verify_surface_projection,
)
from mindie_agent.sim.schema.report import ServingPlanReceipt
from mindie_agent.sim.schema.step import NS_PER_MS, ReplayOptions, StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


@pytest.fixture(scope="module")
def evaluated_steps() -> tuple[OriginStepEvaluation, OriginStepEvaluation]:
    case = parse_case(api.compose_case("qwen3-8b", "a3", options={"admission_mode": _PROBE, "tp": 1, "layers": 1}))
    request = StepRequest("decode", admission_mode=_PROBE, context=32, scope="model")
    spine, environment, _, plan = compile_origin_step(case, request)
    fast = evaluate_origin_step(spine, plan, request, ReplayOptions())
    kernel = plan.kernels_by_rank[0][1][0]
    source = spine.lower_kernel(kernel, plan.hardware_env).source
    delayed = replace(source, floor=replace(source.floor, minimum_ms=2 * fast.summary.step_span_ns / NS_PER_MS))
    slow_plan = replace(plan, sealed_leaf_programs=((kernel.occurrence_key, delayed),))
    slow = evaluate_origin_step(spine, slow_plan, request, ReplayOptions())
    assert fast.summary.step_span_ns < slow.summary.step_span_ns
    table = spine.primitive_table.value if spine.primitive_table.present else None
    return (
        project_origin_step(case, request, environment, plan, fast, rewritten=plan, primitive_table=table),
        project_origin_step(case, request, environment, slow_plan, slow, rewritten=slow_plan, primitive_table=table),
    )


def test_surface_rejects_slower_winner_and_altered_goodput(evaluated_steps) -> None:
    fast, slow = evaluated_steps
    receipts = slow.evaluated_origin, fast.evaluated_origin
    metrics = project_surface_metrics(receipts)
    assert metrics == project_surface_metrics(receipts[::-1])
    assert metrics.winner_origin_sha256 == fast.evaluated_origin.receipt_sha256
    assert metrics.step_ms == fast.span_ms
    with pytest.raises(TamperedSurfaceProjectionError, match="winner_origin_sha256"):
        verify_surface_projection(receipts, {"winner_origin_sha256": slow.evaluated_origin.receipt_sha256})
    slow_bundle = api.build_export_bundle(finalize_evaluation(slow.effective_case.value, step_eval=slow))
    plan = ServingPlanReceipt(
        slow.evaluated_origin.receipt_sha256, fast.evaluated_origin.receipt_sha256,
        slow.evaluated_origin.resolved_deployment_sha256, slow.evaluated_origin.workload_binding_sha256,
        slow_bundle.representative_detail_ref.value, slow_bundle.kpi_receipt.value, "mindie sim solve",
    )
    with pytest.raises(TamperedSurfaceProjectionError):
        _attach_serving_plan(slow_bundle, plan, receipts=receipts)

    bundle = api.build_export_bundle(finalize_evaluation(fast.effective_case.value, step_eval=fast))
    tampered = replace(bundle, kpi_receipt=type(bundle.kpi_receipt).of(
        replace(bundle.kpi_receipt.value, goodput_cluster_tps=Metric.present(3.0)),
    ))
    with pytest.raises(TamperedSurfaceProjectionError, match="goodput_cluster_tps"):
        populate_summary_sheet(Worksheet("Summary"), tampered)


def test_origin_equality_and_pickle_include_ir(evaluated_steps) -> None:
    fast, slow = evaluated_steps
    assert loads(dumps(fast)) == fast
    first = fast.operators[0]
    assert loads(dumps(first)) == first
    assert replace(fast, physical_plan=slow.physical_plan) != fast
    assert replace(fast, evaluated_origin=slow.evaluated_origin) != fast


def test_surface_rejects_altered_used_die_goodput_and_tpot(evaluated_steps) -> None:
    fast, _ = evaluated_steps
    bundle = api.build_export_bundle(finalize_evaluation(fast.effective_case.value, step_eval=fast))
    receipts = bundle.evaluated_origins
    kpis = bundle.kpi_receipt.value
    goodput = kpis.goodput_tps_per_used_die.value
    tpot = fast.evaluated_origin.summary.tpot_ms.value
    verify_surface_projection(receipts, {"goodput_tps_per_used_die": goodput, "tpot_p95_ms": tpot})
    for field, value in (("goodput_tps_per_used_die", goodput), ("tpot_p95_ms", tpot)):
        with pytest.raises(TamperedSurfaceProjectionError, match=field):
            verify_surface_projection(receipts, {field: value + 1})
    plan = ServingPlanReceipt(
        fast.evaluated_origin.receipt_sha256, "", bundle.resolved_deployment_sha256, bundle.workload_binding_sha256,
        bundle.representative_detail_ref.value, kpis, "mindie sim solve",
    )
    forged_kpis = replace(kpis, goodput_tps_per_used_die=Metric.present(goodput + 1))
    with pytest.raises(TamperedSurfaceProjectionError, match="goodput_tps_per_used_die"):
        verify_surface_projection(receipts, replace(plan, kpi_receipt=forged_kpis))
    with pytest.raises(TamperedSurfaceProjectionError, match="goodput_tps_per_used_die"):
        api.build_export_bundle(replace(bundle, kpi_receipt=Slot.of(forged_kpis)))


def test_surface_rejects_altered_prefill_ttft() -> None:
    case = parse_case(api.compose_case("qwen3-8b", "a3", options={"admission_mode": _PROBE, "tp": 1, "layers": 1}))
    request = StepRequest("prefill", admission_mode=_PROBE, tokens=32, scope="model")
    spine, environment, _, plan = compile_origin_step(case, request)
    receipt = evaluate_origin_step(spine, plan, request, ReplayOptions())
    step = project_origin_step(case, request, environment, plan, receipt, rewritten=plan,
                               primitive_table=spine.primitive_table.value_or(None))
    bundle = api.build_export_bundle(finalize_evaluation(case, step_eval=step))
    ttft = receipt.summary.ttft_ms.value
    kpis = replace(bundle.kpi_receipt.value, ttft_p95_ms=Metric.present(ttft))
    verified = replace(bundle, kpi_receipt=Slot.of(kpis))
    assert api.build_export_bundle(verified) is verified
    serving_plan = ServingPlanReceipt(
        receipt.receipt_sha256, "", bundle.resolved_deployment_sha256, bundle.workload_binding_sha256,
        bundle.representative_detail_ref.value, kpis, "mindie sim solve",
    )
    assert _attach_serving_plan(verified, serving_plan) is verified
    forged_kpis = replace(kpis, ttft_p95_ms=Metric.present(ttft + 1))
    with pytest.raises(TamperedSurfaceProjectionError, match="ttft_p95_ms"):
        _attach_serving_plan(verified, replace(serving_plan, kpi_receipt=forged_kpis))
    tampered = replace(verified, kpi_receipt=Slot.of(forged_kpis))
    with pytest.raises(TamperedSurfaceProjectionError, match="ttft_p95_ms"):
        populate_summary_sheet(Worksheet("Summary"), tampered)


@pytest.mark.parametrize("claim", (
    {"goodput_cluster_tps": 10.0}, {"throughput_per_die_tokens_per_s": 10.0},
    {"step_ms": 10.0}, {"serving_output_tps_per_die": 10.0}, {"winner_origin_sha256": "forged"},
))
def test_surface_claims_require_verified_receipts(claim) -> None:
    with pytest.raises(TamperedSurfaceProjectionError, match="surface_projection_missing_verified_receipts"):
        verify_surface_projection((), claim)


def test_report_workbook_and_serving_plan_require_referenced_receipts(evaluated_steps) -> None:
    fast, slow = evaluated_steps
    bundle = api.build_export_bundle(finalize_evaluation(fast.effective_case.value, step_eval=fast))
    stripped = replace(bundle, evaluated_origins=())
    winner = fast.evaluated_origin
    plan = ServingPlanReceipt(
        winner.receipt_sha256, "", winner.resolved_deployment_sha256, winner.workload_binding_sha256,
        bundle.representative_detail_ref.value, bundle.kpi_receipt.value, "mindie sim solve",
    )
    for receipts in ((), (slow.evaluated_origin,)):
        with pytest.raises(TamperedSurfaceProjectionError, match="surface_projection_missing_verified_receipts"):
            verify_surface_projection(receipts, plan)
    for publish in (api.build_export_bundle, lambda value: populate_summary_sheet(Worksheet("Summary"), value),
                    lambda value: _attach_serving_plan(value, plan)):
        with pytest.raises(TamperedSurfaceProjectionError, match="surface_projection_missing_verified_receipts"):
            publish(stripped)
