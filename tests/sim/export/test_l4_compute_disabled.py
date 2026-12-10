# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise the report writers with real evaluated Ascend cases and sealed inputs."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.contracts.wire import read_bench_plan
from mindie_agent.sim import api, reporting
from mindie_agent.sim.backends.ascend import profiles
from mindie_agent.sim.compose.runtime import resolve_step_contracts
from mindie_agent.sim.export import (
    matrix_projection as matrix_origin,
)
from mindie_agent.sim.export import matrix_writer, xlsx_exporter
from mindie_agent.sim.export import (
    trace_projection as trace_receipt,
)
from mindie_agent.sim.export.xlsx_summary import SUM_KPI_STEP_ROW
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction import spine
from mindie_agent.sim.prediction.collectives.topology import Topology
from mindie_agent.sim.prediction.network import metrics
from mindie_agent.sim.prediction.runtime.engine import Engine
from mindie_agent.sim.public import origin as origin_receipt
from mindie_agent.sim.public import reporting as report_api
from mindie_agent.sim.schema.bench_matrix import HardwareNominalSpec, MatrixSpec, ParallelArmSpec
from mindie_agent.sim.schema.step import OpOccurrence, StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier0

NS = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
SIX_SHEETS = (
    "Summary & Ceiling", "SLA Concurrency Ramp", "Per-Op Trajectory & ABI",
    "Kernel Breakdown & Regions", "HBM & KV Memory", "Pending & Provenance",
)


def _fail_compute(*_args, **_kwargs):
    raise AssertionError("a prepared export reached computation")


def _read_sheet(archive: ZipFile, index: int) -> ElementTree.Element:
    return ElementTree.fromstring(archive.read(f"xl/worksheets/sheet{index}.xml"))


def _verify_workbook(path: Path, step_us: float) -> None:
    with ZipFile(path) as workbook:
        assert workbook.testzip() is None
        assert all("vbaProject" not in name and "externalLink" not in name for name in workbook.namelist())
        metadata = ElementTree.fromstring(workbook.read("xl/workbook.xml"))
        sheets = metadata.findall("./x:sheets/x:sheet", NS)
        assert tuple(sheet.attrib["name"] for sheet in sheets) == SIX_SHEETS
        assert all(sheet.attrib.get("state", "visible") == "visible" for sheet in sheets)
        summary = _read_sheet(workbook, 1)
        value = summary.findtext(f".//x:c[@r='B{SUM_KPI_STEP_ROW}']/x:v", namespaces=NS)
        assert float(value) == pytest.approx(step_us / 1000, abs=1e-6)
        assert any(_read_sheet(workbook, index).findall(".//x:f", NS) for index in range(1, 7))


def _matrix_for_origin(bundle, case, request, arm, sku):
    nominal = HardwareNominalSpec.from_ascend_profile(sku, profiles()[sku])
    rows, reverse, keys, step, dag = matrix_origin.project_matrix_cell(
        bundle, parsed_case=case, topology=Topology(case.machine, case.runtime.parallel),
        step_req=request, cell_id=bundle.case_digest,
        model_id="Qwen3-32B", sku=sku, nominal_spec=nominal,
        phase=request.phase, seq_len=256, cliff_kind="anchor", concurrency=1,
        arm=arm, arm_display_id=arm.arm_id, stage="before",
    )
    spec = MatrixSpec.create(
        models=("qwen3-32b",), skus=(sku,), phases=(request.phase,),
        seq_min=256, seq_max=256, anchor_ladder=(256,),
        auto_physical_cliffs=False, parallel_arms=(arm,),
    )
    return matrix_origin.finalize_operator_matrix_manifest(
        spec=spec, nominal_specs={sku: nominal}, cliffs=(), hbm_receipts=(),
        rows=rows, step_summaries=(step,), reverse_index=reverse,
        canonical_keys=keys, step_dags={step.cell_id: dag},
    )


@pytest.mark.parametrize(("sku", "phase"), [
    ("Ascend910B4", "decode"), ("Ascend910B4-1", "prefill"),
])
def test_real_report_writers_after_compute_disabled(tmp_path, monkeypatch, sku, phase):
    arm = ParallelArmSpec.create(arm_id="tp2", dp=1, tp=2, pp=1, ep=1, num_devices=Slot.of(2))
    case = api.compose_case("qwen3-32b", sku, options={
        "admission_mode": _PROBE,
        "layers": 2, "quant": "bf16", "tp": 2, "dp": 1, "pp": 1, "ep": 1, "num_devices": 2,
        "prompt_tokens": 256, "output_tokens": 64, "concurrency": 1,
        "tpot_slo_ms": 25.0, "ttft_slo_ms": 300.0,
    })
    request = StepRequest(phase, admission_mode=_PROBE, tokens=256 if phase == "prefill" else 1,
                          context=0 if phase == "prefill" else 256, scope="model")
    origin = api.evaluate_origin(case, request=request)
    bundle = api.build_export_bundle(origin)
    assert origin_receipt._resolve_die_for_occ(case, OpOccurrence(1, 0, Slot.of(1), "tp_lane")) == case.machine.dies[1]
    assert origin.evaluation.value.graph_sha256 == bundle.graph_id
    assert origin.evaluation.value.step_metrics.duration_ns == bundle.step_span_ns
    assert bundle.step_certificate_valid and 0 < bundle.step_l_star_ns <= bundle.step_span_ns
    assert bundle.macro_wall_trigger.value_or(None) is not None
    assert bundle.memory_ledger.die_hbm_capacity_bytes == case.machine.dies[0].memory_bytes
    if sku == "Ascend910B4-1":
        assert bundle.memory_ledger.die_hbm_capacity_bytes == 68_719_476_736
    with pytest.raises(FrozenInstanceError):
        origin.evaluation.value.cohort_id = "different-case"

    manifest = _matrix_for_origin(bundle, case, request, arm, sku)
    matrix = report_api.prepare_operator_matrix_export(manifest, include_fabric=False, emit_bench_plan=True)
    trace = reporting.prepare_msprof_trace(bundle)
    xlsx_path = tmp_path / "report.xlsx"
    brief_path = tmp_path / "agent_brief.json"
    xlsx = xlsx_exporter.prepare_comparison_xlsx(
        bundle, artifact_names={"comparison_xlsx": xlsx_path.name, "agent_brief_json": brief_path.name},
    )

    for module, names in (
        (spine.PredictionSpine, ("prepare_base", "lower")),
        (CanonicalOriginSpine, ("compile_physical_plan", "evaluate")),
        (Engine, ("__init__",)),
        (metrics, ("evaluate_macro_wall_trigger",)),
        (origin_receipt, ("evaluate_macro_wall_trigger", "finalize_evaluation")),
        (reporting, ("prepare_msprof_trace", "prepare_blind_plan")),
        (report_api, ("finalize_evaluation", "prepare_operator_matrix_export",
                      "prepare_msprof_trace", "prepare_comparison_xlsx", "prepare_blind_plan")),
        (trace_receipt, ("_iter_msprof_trace_json_lines",)),
        (matrix_writer, ("prepare_operator_matrix", "_build_operator_scaling_curves")),
        (xlsx_exporter, ("prepare_comparison_xlsx", "_populate_workbook_sheets")),
    ):
        for name in names:
            monkeypatch.setattr(module, name, _fail_compute)

    with ThreadPoolExecutor(max_workers=3) as pool:
        summaries = tuple(pool.map(
            lambda _: api.export_comparison_xlsx(xlsx, xlsx_path, agent_brief_path=brief_path),
            range(3),
        ))
    assert all(summary.sheets == SIX_SHEETS for summary in summaries)
    _verify_workbook(xlsx_path, bundle.step_span_us)
    html_path = api.export_html_report(origin, tmp_path / "report.html")
    step_ms = f"{bundle.step_span_us / 1000:.6f}".rstrip("0").rstrip(".")
    assert f'<div data-kpi="step_span_ns"><span>Step Span</span><strong>{step_ms}</strong><small>ms</small>' in (
        html_path.read_text()
    )
    trace_path = tmp_path / "trace_view.json"
    trace_summary = api.export_msprof_trace(trace, trace_path)
    events = json.loads(trace_path.read_bytes())
    assert len(events) == trace_summary.total_events and any(event["ph"] == "X" for event in events)
    step = next(event for event in events if event["name"] == "mindie_sim_run_metadata")
    assert step["args"]["step_span_ns"] == bundle.step_span_ns
    assert len(brief_path.read_bytes()) < 8192
    brief = json.loads(brief_path.read_bytes())
    assert brief["kpis"]["step_span_ns"] == bundle.step_span_ns

    with ThreadPoolExecutor(max_workers=2) as pool:
        matrix_summary, other = pool.map(
            lambda _: api.export_operator_matrix(matrix, tmp_path / "matrix", admission_mode=_PROBE, emit_bench_plan_dir=tmp_path / "plans"),
            range(2),
        )
    assert matrix_summary == other
    assert matrix_summary.step_count == 1
    assert manifest.step_summaries[0].sim_step_us.value == pytest.approx(bundle.step_span_us, abs=0.001)
    matrix_xlsx, = (tmp_path / "matrix").glob("models/*/Operator_Breakdown.xlsx")
    with ZipFile(matrix_xlsx) as workbook_archive:
        assert workbook_archive.testzip() is None
        workbook_names = ElementTree.fromstring(workbook_archive.read("xl/workbook.xml"))
        assert tuple(sheet.get("name") for sheet in workbook_names.findall("./x:sheets/x:sheet", NS)) == (
            "Step_Summary", "Op_Breakdown", "Scaling_Curves", "Operator_Scaling_Charts", "Hardware_Nominal_Specs",
        )
        assert not _read_sheet(workbook_archive, 2).findall(".//x:f", NS)
        assert _read_sheet(workbook_archive, 5).findall(".//x:f", NS)
    plan_path, = matrix_summary.bench_plan_paths
    plan_bytes = Path(plan_path).read_bytes()
    assert read_bench_plan(plan_bytes, blind=True).cases
    assert all(key not in plan_bytes for key in (b"reference_eval", b"predicted_", b"reverse_index", b"measured_"))
    by_id = {}
    for row in manifest.rows:
        by_id.setdefault(row.bench_case_id, row)
    for plan_case in json.loads(plan_bytes)["cases"]:
        row = by_id[plan_case["case_id"]]
        assert plan_case["work_hbm_bytes"] == row.hbm_total_bytes
        assert plan_case["work_link_payload_bytes"] == row.link_bytes
    assert not tuple(tmp_path.rglob("*.tmp"))


@pytest.mark.parametrize(("model", "hardware", "phase", "deployment"), [
    ("deepseek-v3", "a3", "decode", "pd_decode"),
    ("kimi-k3.1", "950dt", "decode", "colocated"),
    ("qwen3.8-27b", "950dt", "prefill", "pd_prefill"),
])
def test_origin_projection_of_serving_roles(tmp_path, monkeypatch, model, hardware, phase, deployment):
    options = {
        "layers": 2, "tp": 1, "dp": 1, "pp": 1, "ep": 1, "num_devices": 1,
        "prompt_tokens": 256, "output_tokens": 64, "concurrency": 1,
        "deployment_mode": deployment,
    }
    if deployment == "pd_prefill":
        options["ttft_slo_ms"] = 300.0
    case = api.compose_case(model, hardware, options={"admission_mode": _PROBE, **options})
    request = StepRequest(phase, admission_mode=_PROBE, tokens=256 if phase == "prefill" else 1,
                          context=0 if phase == "prefill" else 256, scope="model")
    scenario, _, _ = resolve_step_contracts(case, request)
    assert scenario.deployment_mode == deployment
    if deployment == "pd_prefill":
        assert scenario.pools == ()
    origin = api.evaluate_origin(case, request=request)
    bundle = api.build_export_bundle(origin)
    assert bundle.phase == phase
    assert bundle.graph_id == origin.evaluation.value.graph_sha256
    assert bundle.memory_ledger.die_hbm_capacity_bytes == case.machine.dies[0].memory_bytes
    for op in (*origin.evaluation.value.occurrence_metrics, origin.evaluation.value.step_metrics):
        if op.bound.lower_ns is not None:
            assert 0 <= op.bound.lower_ns <= op.duration_ns
            assert op.bound.gap_ns == op.duration_ns - op.bound.lower_ns
    monkeypatch.setattr(Engine, "__init__", _fail_compute)
    monkeypatch.setattr(report_api, "finalize_evaluation", _fail_compute)
    monkeypatch.setattr(origin_receipt, "evaluate_macro_wall_trigger", _fail_compute)
    api.export_comparison_xlsx(origin, tmp_path / "report.xlsx")
    _verify_workbook(tmp_path / "report.xlsx", bundle.step_span_us)
    assert api.export_msprof_trace(origin, tmp_path / "trace_view.json").graph_id == bundle.graph_id
