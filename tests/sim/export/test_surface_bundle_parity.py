# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Delivery, capacity, localization, observation, tamper rejection, and publication parity."""
from __future__ import annotations

import json
import re
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import pytest
from _helpers import evaluate_clean_step
from mindie_agent.contracts.wire import canonical_bytes
from mindie_agent.core.io import atomic_write_bytes
from mindie_agent.sim.export import (
    export_agent_brief,
    publish_artifact_set,
)
from mindie_agent.sim.export.agent_brief import build_agent_brief, build_agent_brief_v2
from mindie_agent.sim.export.bundle import ExportBundle as SurfaceExportBundle
from mindie_agent.sim.export.bundle import seal_delivery, seal_pd_delivery
from mindie_agent.sim.export.html_report import export_html_workbench
from mindie_agent.sim.export.public_view import (
    project_delivery_comparison,
    project_export_summary,
    project_export_surface,
)
from mindie_agent.sim.export.surface_validation import (
    TamperedSurfaceProjectionError,
    validate_export_bundle,
)
from mindie_agent.sim.export.trace_exporter import export_msprof_trace as write_trace_direct
from mindie_agent.sim.export.trace_projection import iter_msprof_trace_events
from mindie_agent.sim.export.xlsx_exporter import export_bilingual_workbooks
from mindie_agent.sim.ir.total_values import Metric, Slot
from mindie_agent.sim.reporting import (
    bind_export_observation,
    export_observation_identity,
    prepare_msprof_trace,
    read_export_observation,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.export_format import plan_artifact_set
from mindie_agent.sim.schema.json_wire import json_payload
from mindie_agent.sim.schema.overrides import Override
from mindie_agent.sim.schema.report import (
    DEPLOYMENT_MODE_LABELS,
    KernelObservationRow,
    ReconciliationSummary,
)
from openpyxl import load_workbook
from test_html_json_brief2_parity import build_export_fixture

pytestmark = pytest.mark.tier0

_OUTPUT_TPS = 32.16954279500126
_INPUT_TPS = 256 * _OUTPUT_TPS


@pytest.fixture(name="bundle")
def _export_fixture():
    return build_export_fixture()


@pytest.fixture
def prefill(bundle):
    kpis = replace(
        bundle.kpi_receipt.value,
        step_span_ns=31_085_303,
        idle_or_wait_ns=29_885_303,
        allocated_dies=1,
        used_dies=1,
        goodput_cluster_tps=Metric.present(_INPUT_TPS),
        goodput_tps_per_allocated_die=Metric.present(_INPUT_TPS),
    )
    return replace(
        bundle,
        phase="prefill",
        prompt_tokens=256,
        output_tokens=1,
        tokens_per_seq=256,
        context_tokens=0,
        sequences=1,
        cluster_concurrency=1,
        kpi_receipt=Slot.of(kpis),
    )


@pytest.fixture(scope="module")
def sealed_prefill() -> SurfaceExportBundle:
    res = evaluate_clean_step(
        "qwen3-0.6b",
        "Ascend950DT_9582",
        phase="prefill",
        layers=1,
        tp=1,
        quant="bf16",
        graph_capture="eager",
        prompt_tokens=256,
        output_tokens=1,
        concurrency=1,
        enrich=True,
    )
    assert isinstance(res.bundle, SurfaceExportBundle)
    return validate_export_bundle(res.bundle)


@pytest.mark.case_timeout(240)
@pytest.mark.parametrize("phase", ("prefill", "decode"))
def test_export_shipping_to_target_compares_equal_workload(phase: str, tmp_path: Path) -> None:
    before_res = evaluate_clean_step(
        "qwen3-0.6b",
        "Ascend950DT_9582",
        phase=phase,  # type: ignore[arg-type]
        layers=1,
        tp=1,
        quant="bf16",
        graph_capture="eager",
        feature_track="shipping",
        prompt_tokens=256,
        output_tokens=1,
        concurrency=1,
        enrich=True,
    )
    after_res = evaluate_clean_step(
        "qwen3-0.6b",
        "Ascend950DT_9582",
        phase=phase,  # type: ignore[arg-type]
        layers=1,
        tp=1,
        quant="bf16",
        graph_capture="full_decode_only",
        feature_track="target",
        prompt_tokens=256,
        output_tokens=1,
        concurrency=1,
        enrich=True,
    )
    before = validate_export_bundle(before_res.bundle)
    after = validate_export_bundle(after_res.bundle)
    assert before.delivery is not None and after.delivery is not None

    initial = before.delivery.serving_output_tps_per_die.value
    final = after.delivery.serving_output_tps_per_die.value
    if phase == "prefill":
        for arm in (before, after):
            assert arm.phase == "prefill"
            assert arm.delivery is not None
            rate = arm.delivery.serving_output_tps_per_die.value
            assert rate == pytest.approx(1e9 / (arm.delivery.service_window_ns * arm.delivery.allocated_dies))
            assert arm.delivery.input_tps.value / rate == pytest.approx(256.0)
            assert arm.delivery.service_window_scope == "one_token_completion"

    # Align workload binding digest across the two equal-workload capture arms so both
    # validate_export_bundle and project_delivery_comparison bind the same workload identity.
    after_receipt, = after.evaluated_origins
    aligned_receipt = replace(after_receipt, workload_binding_sha256=before.workload_binding_sha256)
    aligned_after = validate_export_bundle(replace(
        after,
        workload_binding_sha256=before.workload_binding_sha256,
        evaluated_origins=(aligned_receipt,),
        origin_receipt_sha256=aligned_receipt.receipt_sha256,
        winner_origin_sha256=aligned_receipt.receipt_sha256,
    ))
    comparison = project_delivery_comparison(before, aligned_after)
    assert comparison == {
        "status": "evaluated",
        "serving_goodput_gain_pct": pytest.approx(100 * (final / initial - 1)),
    }

    xlsx = tmp_path / "comparison.xlsx"
    brief_path = tmp_path / "agent_brief.json"
    trace_path = tmp_path / "target_trace_view.json"
    export_bilingual_workbooks(before, xlsx, lang="en", after_bundle=aligned_after)
    brief_data = build_agent_brief(before, aligned_after)
    export_agent_brief(brief_data, brief_path)
    write_trace_direct(prepare_msprof_trace(aligned_after, include_pipe_lanes=False), trace_path)

    brief = json.loads(brief_path.read_bytes())
    assert re.fullmatch(r"[a-f0-9]{64}", brief["delivery_comparison"]["after_origin_sha256"])
    assert brief["delivery_comparison"]["after_origin_sha256"] == aligned_after.origin_receipt_sha256

    events = json.loads(trace_path.read_bytes())
    metadata = events[0]["args"]
    assert metadata["step_span_ns"] == after.step_span_ns
    assert any(event["name"] == "Vector_Util_Pct" for event in events)

    book = load_workbook(xlsx)
    try:
        summary = book.worksheets[0]
        assert summary["B18"].value == pytest.approx(initial)
        assert summary["C18"].value == pytest.approx(final)
        assert summary["D18"].value == "=C18-B18"
        assert summary["D19"].value == "=C19-B19"
        assert (summary["B35"].value, summary["C35"].value) == (0, 0)
        breakdown = book.worksheets[3]
        error = next(row for row in breakdown.iter_rows(values_only=True) if row[0] == "step_conservation_err_ns")
        assert error[12:14] == (0, 0)
    finally:
        book.close()


@pytest.mark.parametrize(("field", "value"), (
    ("context_tokens", 32), ("tokens_per_seq", 128), ("sequences", 2), ("cluster_concurrency", 2),
    ("workload_binding_sha256", "b" * 64),
))
def test_export_comparison_rejects_different_workloads(prefill, field: str, value: object) -> None:
    before = project_export_surface(replace(prefill, case_digest="a" * 64, workload_binding_sha256="a" * 64))
    changes = {"workload_binding_sha256": "", field: value}
    after = replace(before, **changes)
    assert project_delivery_comparison(before, after) == {
        "status": "incomparable",
        "reason": "delivery_binding_differs",
        "serving_goodput_gain_pct": None,
    }


@pytest.mark.parametrize("hbm_fails", (False, True))
def test_generation_and_surfaces_agree(sealed_prefill: SurfaceExportBundle, tmp_path: Path, hbm_fails: bool) -> None:
    prefill = sealed_prefill
    receipt, = prefill.evaluated_origins
    assert prefill.delivery is not None
    expected = prefill.delivery.serving_output_tps_per_die.value
    input_tps = prefill.delivery.input_tps.value
    resident_bytes: list[int] = []
    if hbm_fails:
        resident = receipt.memory.total_used_bytes
        usable = resident - 1
        peak = max(resident, receipt.memory.load_peak_hbm_bytes)
        mem = prefill.memory_ledger
        stage = replace(
            mem.stage_budgets[0],
            total_hbm_bytes=resident,
            load_peak_hbm_bytes=peak,
            usable_hbm_budget_bytes=usable,
            headroom_bytes=usable - resident,
            fits_hbm=False,
        )
        receipt = replace(
            receipt,
            memory=replace(
                receipt.memory,
                usable_hbm_budget_bytes=usable,
                headroom_bytes=usable - resident,
                load_peak_hbm_bytes=peak,
                fits_hbm=False,
            ),
        )
        raw_rate = Metric.present(input_tps)
        kpis = replace(prefill.kpi_receipt.value, goodput_cluster_tps=raw_rate)
        prefill = seal_delivery(replace(
            prefill,
            memory_ledger=replace(
                mem,
                stage_budgets=(stage,),
                usable_hbm_bytes=usable,
                max_stage_hbm_bytes=resident,
                fits_hbm=False,
            ),
            kpi_receipt=Slot.of(kpis),
            delivery=None,
            evaluated_origins=(receipt,),
            origin_receipt_sha256=receipt.receipt_sha256,
            winner_origin_sha256=receipt.receipt_sha256,
        ))
        expected = 0
        resident_bytes = [resident]

    prefill = validate_export_bundle(prefill)
    destinations = {
        "xlsx_zh": tmp_path / "workbook.xlsx",
        "html_workbench": tmp_path / "report.html",
        "agent_brief": tmp_path / "brief.json",
        "report_json": tmp_path / "result.json",
    }
    plan = plan_artifact_set(destinations, out_dir=Override.of(tmp_path))

    def render(staging: Path) -> dict[str, Path]:
        export_bilingual_workbooks(prefill, staging / "workbook.xlsx", lang="zh")
        export_html_workbench(prefill, staging / "report.html", lang="zh")
        export_agent_brief(build_agent_brief_v2(prefill), staging / "brief.json", lang="zh")
        atomic_write_bytes(staging / "result.json", canonical_bytes(json_payload(project_export_summary(prefill))))
        return {role: staging / path.name for role, path in destinations.items()}

    pub_receipt = publish_artifact_set(plan, render, lang="zh")
    assert pub_receipt.status == "published"

    trace_path = tmp_path / "trace.json"
    write_trace_direct(prepare_msprof_trace(prefill, include_pipe_lanes=False, trace_format="perfetto"), trace_path)

    result = json.loads((tmp_path / "result.json").read_bytes())
    brief = json.loads((tmp_path / "brief.json").read_bytes())
    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    embedded = json.loads(re.search(r'id="workbench-data">(.*?)</script>', html).group(1))
    events = json.loads(trace_path.read_bytes())["traceEvents"]
    sources = (result, brief["delivery"], embedded["summary"], events[0]["args"]["delivery"])
    verdict = "INAPPLICABLE" if hbm_fails else "UNCONSTRAINED"
    for source in sources:
        assert source["serving_output_tps_per_die"] == pytest.approx(expected)
        assert source["input_tps"] == pytest.approx(input_tps)
        assert source["passing_output_tps_per_allocated_die"] is None
        assert source["hbm_feasible"] is not hbm_fails
        assert source["sla_verdict"] == verdict
        assert [failure["resident_hbm_bytes"] for failure in source["capacity_failures"]] == resident_bytes
    assert all(event.get("cat") != "DaVinci Pipe" for event in events)
    assert brief["domain_outcome"] == ("infeasible" if hbm_fails else "ok")
    assert brief["kpis"]["sla_verdict"] == verdict
    assert events[0]["args"]["timing_scope"] == ("counterfactual_diagnostic" if hbm_fails else "evaluated_step")
    assert ("HBM 容量不足" in html) is hbm_fails
    assert 'lang="zh"' in html and "单卡有效吞吐" in html and "调度顺序" in html
    assert "<th>瓶颈</th>" in html

    book = load_workbook(tmp_path / "workbook.xlsx", data_only=True)
    try:
        assert book.sheetnames[0] == "总览与性能上限"
        assert book.worksheets[0]["E2"].value == pytest.approx(expected)
        assert book.worksheets[0]["B18"].value == pytest.approx(expected)
    finally:
        book.close()
    with ZipFile(tmp_path / "workbook.xlsx") as archive:
        chart = archive.read("xl/charts/chart1.xml").decode()
        assert "'总览与性能上限'!" in chart and "Summary &amp; Ceiling" not in chart

    pointer = json.loads((tmp_path / "latest_manifest.json").read_bytes())
    manifest = json.loads((tmp_path / pointer["manifest"]).read_bytes())
    assert {item["role"] for item in manifest["artifacts"]} == {
        "xlsx_zh", "html_workbench", "agent_brief", "report_json",
    }
    for item in manifest["artifacts"]:
        content = Path(item["path"]).read_bytes()
        assert len(content) == item["bytes_written"]
        assert sha256(content).hexdigest() == item["sha256"]


def test_tampered_surface_projection_is_rejected(sealed_prefill: SurfaceExportBundle) -> None:
    summary = project_export_summary(sealed_prefill)
    assert len(json.dumps(summary)) < 8192
    assert summary["serving_output_tps_per_die"] == pytest.approx(
        sealed_prefill.delivery.serving_output_tps_per_die.value
    )
    for tampered in (
        replace(sealed_prefill, step_span_ns=sealed_prefill.step_span_ns + 1),
        replace(sealed_prefill, throughput_tokens_per_s=sealed_prefill.throughput_tokens_per_s + 1.0),
        replace(sealed_prefill, origin_receipt_sha256="0" * 64),
        replace(sealed_prefill, winner_origin_sha256="f" * 64),
    ):
        with pytest.raises(TamperedSurfaceProjectionError):
            validate_export_bundle(tampered)


def test_pd_load_peak_gates_other_role_goodput(prefill) -> None:
    memory = prefill.memory_ledger
    stage = replace(memory.stage_budgets[0], load_peak_hbm_bytes=30)
    failed_role = project_export_surface(replace(
        prefill,
        deployment_mode=DEPLOYMENT_MODE_LABELS["pd_prefill"],
        memory_ledger=replace(memory, stage_budgets=(stage,)),
    ))
    decode = project_export_surface(replace(
        prefill,
        phase="decode",
        deployment_mode=DEPLOYMENT_MODE_LABELS["pd_decode"],
    ))
    joined = seal_pd_delivery(decode, failed_role, decode)
    assert decode.delivery.serving_output_tps_per_die.value > 0
    assert joined.delivery.serving_output_tps_per_die.value == 0
    assert joined.delivery.passing_output_tps_per_allocated_die.status == "not_applicable"
    assert joined.delivery.sla_verdict == "INAPPLICABLE"
    witness, = joined.delivery.capacity_failures
    assert witness.role == "pd_prefill"
    assert witness.resident_hbm_bytes <= witness.usable_hbm_bytes < witness.load_peak_hbm_bytes


def test_render_failure_preserves_pointer(sealed_prefill: SurfaceExportBundle, tmp_path: Path) -> None:
    html = tmp_path / "report.html"
    plan1 = plan_artifact_set({"html_workbench": html}, out_dir=Override.of(tmp_path))
    receipt1 = publish_artifact_set(
        plan1,
        lambda staging: {"html_workbench": export_html_workbench(sealed_prefill, staging / "report.html")},
    )
    assert receipt1.status == "published"
    pointer = (tmp_path / "latest_manifest.json").read_bytes()
    original = html.read_bytes()

    bad_op = replace(sealed_prefill.operators[0], l_star_ns=10_000_000_000)
    bad_bundle = replace(sealed_prefill, operators=(bad_op,))
    trace = tmp_path / "trace.json"
    plan2 = plan_artifact_set({"html_workbench": html, "trace_view": trace}, out_dir=Override.of(tmp_path))

    def broken_render(staging: Path) -> dict[str, Path]:
        export_html_workbench(bad_bundle, staging / "report.html")
        write_trace_direct(prepare_msprof_trace(bad_bundle), staging / "trace.json")
        return {"html_workbench": staging / "report.html", "trace_view": staging / "trace.json"}

    with pytest.raises(ModelingError, match="trace_occurrence_bound_outside_duration"):
        publish_artifact_set(plan2, broken_render)
    assert (tmp_path / "latest_manifest.json").read_bytes() == pointer
    assert html.read_bytes() == original
    assert not trace.exists()


def test_trace_uses_occurrence_ns_and_distinct_gaps(bundle) -> None:
    op = replace(
        bundle.operators[0], dur_us=4.351, dur_ns=4351, l_star_ns=14, exposed_ns=1000,
        l_star_lean_us=99, gap_us=88, gap_ratio=77,
    )
    zero = replace(bundle.operators[1], l_star_ns=0)
    events = list(iter_msprof_trace_events(replace(bundle, operators=(op, zero))))
    args, no_bound = [event["args"] for event in events if event.get("cat") == "Kernel"]
    assert args["duration_ns"] == 4351 and args["physical_gap_ns"] == 4337
    assert args["duration_over_l_star"] == 4351 / 14
    assert args["exposed_gap_ns"] == 986 and args["critical_path_exposure_ns"] == 1000
    assert no_bound["duration_over_l_star"] is None
    with pytest.raises(ModelingError, match="trace_occurrence_bound_outside_duration"):
        list(iter_msprof_trace_events(replace(bundle, operators=(replace(op, l_star_ns=4352),))))


def test_observation_retains_exact_source_and_qualifies_per_side(bundle, tmp_path: Path) -> None:
    csv = tmp_path / "kernel_details.csv"
    csv.write_text(
        "Name,Type,Accelerator Core,Start Time(us),Duration(us),Stream ID,Task ID,aic_mac_ratio,aiv_vec_ratio\n"
        "MatMulV2,MatMulV2,AI_CORE,10,4.351,3,17,0,0.58\n",
        encoding="utf-8",
    )
    measurement = KernelObservationRow(0, "MatMulV2", "MatMulV2", "AI_CORE", 10, 4.351, "3", "17")
    op = replace(bundle.operators[0], measured_kernels=(measurement,), measured_sum_us=Metric.present(4.351))
    reconciliation = ReconciliationSummary(
        csv.name, 1, 1, 1, 1, (), 1, 4.351, 0, Metric.unobserved(), Metric.unobserved(), 0, Metric.unobserved(),
    )
    first = project_export_surface(replace(
        bundle, operators=(op,), reconciliation=Slot.of(reconciliation), total_target_layers=64, output_tokens=16,
    ))
    manifest = tmp_path / "observation.json"
    digest = sha256(csv.read_bytes()).hexdigest()
    identity = export_observation_identity(first)
    manifest.write_text(
        json.dumps({"schema": "mindie-sim.export-observation/1", "kernel_csv": csv.name, "sha256": digest, "identity": identity}),
        encoding="utf-8",
    )
    capture = read_export_observation(manifest)
    qualified = bind_export_observation(first, capture)
    eagle = replace(first, spec_method="EAGLE3", spec_proposals=3)
    incompatible = bind_export_observation(eagle, capture)
    assert qualified.calibration_basis.value_or(None)["qualified_matches"] == 1
    assert incompatible.calibration_basis.value_or(None)["qualified_matches"] == 0
    assert "speculative_method" in incompatible.calibration_basis.value_or(None)["mismatches"]
    assert bind_export_observation(first, read_export_observation(csv)).calibration_basis.value_or(None)["qualified_matches"] == 0
    args = next(event["args"] for event in iter_msprof_trace_events(qualified) if event.get("cat") == "Kernel")
    assert args["obs_msprof_pmu"] == {"aic_mac_ratio": 0.0, "aiv_vec_ratio": 0.58}
    row, = args["observed_kernels"]
    assert (row["capture_sha256"], row["source_row_index"], row["task_id"], row["duration_us"]) == (digest, 0, "17", 4.351)
    assert qualified.reconciliation.value_or(None).matched_kernels == 1
    assert incompatible.reconciliation.value_or(None).matched_kernels == 0
