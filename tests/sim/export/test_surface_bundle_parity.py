# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Delivery, capacity, localization, observation, and publication parity."""

import json
import re
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.cli import _main
from mindie_agent.sim.cli import export as export_cli
from mindie_agent.sim.export.bundle import seal_pd_delivery
from mindie_agent.sim.export.public_view import project_delivery_comparison, project_export_surface
from mindie_agent.sim.export.trace_projection import iter_msprof_trace_events
from mindie_agent.sim.ir.total_values import Metric, Slot
from mindie_agent.sim.public import reporting
from mindie_agent.sim.public.origin import OriginExportBundle
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.reporting import (
    bind_export_observation,
    export_observation_identity,
    read_export_observation,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.report import (
    DEPLOYMENT_MODE_LABELS,
    KernelObservationRow,
    ReconciliationSummary,
)
from mindie_agent.sim.schema.step import StepRequest
from openpyxl import load_workbook
from test_html_json_brief2_parity import build_export_fixture

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier0

_OUTPUT_TPS = 32.16954279500126
_INPUT_TPS = 256 * _OUTPUT_TPS
_CLI = ["export", "--model", "qwen3-0.6b", "--hardware", "950dt",
        "--prompt-tokens", "256", "--output-tokens", "1", "--quiet", "--json", "--admission-mode", _PROBE.value]


@pytest.fixture(name="bundle")
def _export_fixture():
    return build_export_fixture()


@pytest.fixture
def prefill(bundle):
    kpis = replace(
        bundle.kpi_receipt.value, step_span_ns=31_085_303, idle_or_wait_ns=29_885_303,
        allocated_dies=1, used_dies=1, goodput_cluster_tps=Metric.present(_INPUT_TPS),
        goodput_tps_per_allocated_die=Metric.present(_INPUT_TPS),
    )
    return replace(
        bundle, phase="prefill", prompt_tokens=256, output_tokens=1, tokens_per_seq=256, context_tokens=0,
        sequences=1, cluster_concurrency=1, kpi_receipt=Slot.of(kpis),
    )


def _install_arm(monkeypatch, bundle):
    def evaluate(case, request, observation_path, **options):
        assert request.phase == "prefill"
        return project_export_surface(bundle)

    monkeypatch.setattr(export_cli, "_evaluate_export_arm", evaluate)


@pytest.fixture(scope="module")
def sealed_prefill():
    case = compose_case("qwen3-0.6b", "950dt", options={
        "admission_mode": _PROBE,
        "layers": 1, "prompt_tokens": 256, "output_tokens": 1, "concurrency": 1,
    })
    origin = reporting.evaluate_origin(case, request=StepRequest("prefill", admission_mode=_PROBE, tokens=256, scope="model"))
    bundle = reporting.build_export_bundle(origin)
    assert isinstance(bundle, OriginExportBundle)
    return bundle


# Each arm runs the full model through canonical replay before rendering the workbook.
@pytest.mark.case_timeout(240)
@pytest.mark.parametrize("phase", ("prefill", "decode"))
def test_export_shipping_to_target_compares_equal_workload(phase, tmp_path, capsys):
    xlsx = tmp_path / "comparison.xlsx"
    brief_path = tmp_path / "agent_brief.json"
    trace_path = tmp_path / "target_trace_view.json"
    rc = _main([
        *_CLI, "--phase", phase, "--target-track", "target", "--lang", "en", "--xlsx", str(xlsx),
        "--brief", str(brief_path), "--trace", str(trace_path), "--no-pipe-lanes", "--budget-s", "210",
    ])
    captured = capsys.readouterr()
    assert rc == 0, captured.out + captured.err
    payload = json.loads(captured.out)["payload"]
    before, after = (payload["sides"][side] for side in ("before", "after"))
    initial, final = (arm["serving_output_tps_per_die"] for arm in (before, after))
    if phase == "prefill":
        for arm in (before, after):
            assert arm["phase"] == "prefill"
            rate = arm["serving_output_tps_per_die"]
            assert rate == pytest.approx(1e9 / (arm["service_window_ns"] * arm["allocated_dies"]))
            assert arm["input_tps"] / rate == 256.0
            assert arm["service_window_scope"] == "one_token_completion"
    assert payload["comparison"] == {
        "status": "evaluated", "serving_goodput_gain_pct": 100 * (final / initial - 1),
    }
    brief = json.loads(brief_path.read_bytes())
    assert re.fullmatch(r"[a-f0-9]{64}", brief["delivery_comparison"]["after_origin_sha256"])
    assert brief["delivery_comparison"]["after_origin_sha256"] == after["origin_receipt_sha256"]
    events = json.loads(trace_path.read_bytes())
    metadata = events[0]["args"]
    exposure = sum(event["args"].get("critical_path_exposure_ns", 0) for event in events)
    assert exposure + metadata["exposed_host_bubble_ns"] + metadata["idle_or_wait_ns"] == metadata["step_span_ns"]
    assert any(event["name"] == "Vector_Util_Pct" for event in events)
    assert not list((tmp_path / ".runs").rglob(trace_path.name))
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
def test_export_comparison_rejects_different_workloads(prefill, field, value):
    before = project_export_surface(replace(prefill, case_digest="a" * 64, workload_binding_sha256="a" * 64))
    changes = {"workload_binding_sha256": "", field: value}
    after = replace(before, **changes)
    assert project_delivery_comparison(before, after) == {
        "status": "incomparable", "reason": "delivery_binding_differs", "serving_goodput_gain_pct": None,
    }


@pytest.mark.parametrize("hbm_fails", (False, True))
def test_generation_and_surfaces_agree(sealed_prefill, tmp_path, monkeypatch, capsys, hbm_fails):
    prefill = sealed_prefill
    receipt, = prefill.evaluated_origins
    assert prefill.delivery is not None
    expected = prefill.delivery.serving_output_tps_per_die.value
    input_tps = prefill.delivery.input_tps.value
    resident_bytes = []
    if hbm_fails:
        resident = receipt.memory.total_used_bytes
        usable = resident - 1
        peak = max(resident, receipt.memory.load_peak_hbm_bytes)
        mem = prefill.memory_ledger
        stage = replace(mem.stage_budgets[0], total_hbm_bytes=resident, load_peak_hbm_bytes=peak,
                        usable_hbm_budget_bytes=usable, headroom_bytes=usable - resident, fits_hbm=False)
        receipt = replace(receipt, memory=replace(
            receipt.memory, usable_hbm_budget_bytes=usable, headroom_bytes=usable - resident,
            load_peak_hbm_bytes=peak, fits_hbm=False,
        ))
        # Rebind the projected fields to the evaluated capacity failure.
        raw_rate = Metric.present(input_tps)
        kpis = replace(prefill.kpi_receipt.value, goodput_cluster_tps=raw_rate)
        prefill = replace(prefill, memory_ledger=replace(
            mem, stage_budgets=(stage,), usable_hbm_bytes=usable,
            max_stage_hbm_bytes=resident, fits_hbm=False,
        ), kpi_receipt=Slot.of(kpis), delivery=None, evaluated_origins=(receipt,),
            origin_receipt_sha256=receipt.receipt_sha256, winner_origin_sha256=receipt.receipt_sha256)
        expected = 0
        resident_bytes = [resident]
    _install_arm(monkeypatch, prefill)
    argv = [*_CLI, "--lang", "zh", "--xlsx", str(tmp_path / "workbook.xlsx"), "--html", str(tmp_path / "report.html"),
            "--brief", str(tmp_path / "brief.json"), "--trace", str(tmp_path / "trace.json"),
            "--trace-format", "perfetto", "--no-pipe-lanes", "--receipt", str(tmp_path / "result.json")]
    assert _main(argv) == (3 if hbm_fails else 0)
    output = json.loads(capsys.readouterr().out)["payload"]
    result = json.loads((tmp_path / "result.json").read_bytes())
    brief = json.loads((tmp_path / "brief.json").read_bytes())
    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    embedded = json.loads(re.search(r'id="workbench-data">(.*?)</script>', html).group(1))
    events = json.loads((tmp_path / "trace.json").read_bytes())["traceEvents"]
    sources = output, result, brief["delivery"], embedded["summary"], events[0]["args"]["delivery"]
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
    assert set(item["role"] for item in manifest["artifacts"]) == {
        "xlsx_zh", "html_workbench", "agent_brief", "report_json",
    }
    trace, = [item for item in output["artifact_set"]["artifacts"] if item["role"] == "trace_view"]
    assert trace["path"] == str(tmp_path / "trace.json")
    assert output["artifact_set"]["atomicity_scope"] == "per_file_only"
    assert not list((tmp_path / ".runs").rglob("trace.json"))
    for item in (*manifest["artifacts"], trace):
        content = Path(item["path"]).read_bytes()
        assert len(content) == item["bytes_written"]
        assert sha256(content).hexdigest() == item["sha256"]


def test_stdout_only_has_no_files_and_rejects_destinations(prefill, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    _install_arm(monkeypatch, prefill)
    assert _main([*_CLI, "--stdout-only"]) == 0
    payload = json.loads(capsys.readouterr().out)["payload"]
    assert payload["artifact_availability"] == "not_published_stdout_only"
    assert payload["serving_output_tps_per_die"] == pytest.approx(_OUTPUT_TPS)
    assert len(json.dumps(payload)) < 8192
    for flags in (["--stdout-only", "--brief", "forbidden.json"], ["--trace", "forbidden.json", "--stdout-only"]):
        assert _main([*_CLI, *flags]) == 2
    assert list(tmp_path.iterdir()) == []


def test_pd_load_peak_gates_other_role_goodput(prefill):
    memory = prefill.memory_ledger
    stage = replace(memory.stage_budgets[0], load_peak_hbm_bytes=30)
    failed_role = project_export_surface(replace(
        prefill, deployment_mode=DEPLOYMENT_MODE_LABELS["pd_prefill"],
        memory_ledger=replace(memory, stage_budgets=(stage,)),
    ))
    decode = project_export_surface(replace(
        prefill, phase="decode", deployment_mode=DEPLOYMENT_MODE_LABELS["pd_decode"],
    ))
    joined = seal_pd_delivery(decode, failed_role, decode)
    assert decode.delivery.serving_output_tps_per_die.value > 0
    assert joined.delivery.serving_output_tps_per_die.value == 0
    assert joined.delivery.passing_output_tps_per_allocated_die.status == "not_applicable"
    assert joined.delivery.sla_verdict == "INAPPLICABLE"
    witness, = joined.delivery.capacity_failures
    assert witness.role == "pd_prefill"
    assert witness.resident_hbm_bytes <= witness.usable_hbm_bytes < witness.load_peak_hbm_bytes


def test_render_failure_preserves_pointer(prefill, tmp_path, monkeypatch, capsys):
    _install_arm(monkeypatch, prefill)
    html = tmp_path / "report.html"
    assert _main([*_CLI, "--html", str(html)]) == 0
    capsys.readouterr()
    pointer = (tmp_path / "latest_manifest.json").read_bytes()
    original = html.read_bytes()
    bad_op = replace(prefill.operators[0], l_star_ns=10_000_000)
    _install_arm(monkeypatch, replace(prefill, operators=(bad_op,)))
    assert _main([*_CLI, "--html", str(html), "--trace", str(tmp_path / "trace.json")]) == 2
    assert (tmp_path / "latest_manifest.json").read_bytes() == pointer
    assert html.read_bytes() == original
    assert not (tmp_path / "trace.json").exists()


def test_trace_uses_occurrence_ns_and_distinct_gaps(bundle):
    op = replace(bundle.operators[0], dur_us=4.351, dur_ns=4351, l_star_ns=14, exposed_ns=1000,
                 l_star_lean_us=99, gap_us=88, gap_ratio=77)
    zero = replace(bundle.operators[1], l_star_ns=0)
    events = list(iter_msprof_trace_events(replace(bundle, operators=(op, zero))))
    args, no_bound = [event["args"] for event in events if event.get("cat") == "Kernel"]
    assert args["duration_ns"] == 4351 and args["physical_gap_ns"] == 4337
    assert args["duration_over_l_star"] == 4351 / 14
    assert args["exposed_gap_ns"] == 986 and args["critical_path_exposure_ns"] == 1000
    assert no_bound["duration_over_l_star"] is None
    with pytest.raises(ModelingError, match="trace_occurrence_bound_outside_duration"):
        list(iter_msprof_trace_events(replace(bundle, operators=(replace(op, l_star_ns=4352),))))


def test_observation_retains_exact_source_and_qualifies_per_side(bundle, tmp_path):
    csv = tmp_path / "kernel_details.csv"
    csv.write_text(
        "Name,Type,Accelerator Core,Start Time(us),Duration(us),Stream ID,Task ID,aic_mac_ratio,aiv_vec_ratio\n"
        "MatMulV2,MatMulV2,AI_CORE,10,4.351,3,17,0,0.58\n",
        encoding="utf-8",
    )
    measurement = KernelObservationRow(0, "MatMulV2", "MatMulV2", "AI_CORE", 10, 4.351, "3", "17")
    op = replace(bundle.operators[0], measured_kernels=(measurement,), measured_sum_us=Metric.present(4.351))
    reconciliation = ReconciliationSummary(csv.name, 1, 1, 1, 1, (), 1, 4.351, 0, Metric.unobserved(), Metric.unobserved(), 0, Metric.unobserved())
    first = project_export_surface(replace(
        bundle, operators=(op,), reconciliation=Slot.of(reconciliation), total_target_layers=64, output_tokens=16,
    ))
    manifest = tmp_path / "observation.json"
    digest = sha256(csv.read_bytes()).hexdigest()
    identity = export_observation_identity(first)
    manifest.write_text(json.dumps(
        {"schema": "mindie-sim.export-observation/1", "kernel_csv": csv.name, "sha256": digest, "identity": identity}
    ), encoding="utf-8")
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
