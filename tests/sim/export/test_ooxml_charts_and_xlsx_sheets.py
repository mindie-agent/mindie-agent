# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Validate bilingual workbook receipts and their ECMA-376 projections."""
from __future__ import annotations

import csv
import warnings
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pytest
from mindie_agent.contracts.abi_invocation import AbiInvocationSpec, AbiTensorArg
from mindie_agent.contracts.ir.capability import CapabilityGap
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import api
from mindie_agent.sim.backends.ascend import profiles
from mindie_agent.sim.export import matrix_writer, xlsx_exporter
from mindie_agent.sim.export.ooxml import NS_CHART, NS_MAIN
from mindie_agent.sim.ir.ceiling_ir import FiveLevelLadderMetrics
from mindie_agent.sim.ir.origin_receipt import (
    AccuracyGateVerdict,
    NonKernelRecord,
    NonKernelRecordLedger,
)
from mindie_agent.sim.ir.pipeline_schedule import KernelDesignCard
from mindie_agent.sim.ir.sla_ramp import (
    SlaDimensionResult,
    SlaOpExposure,
    SlaRampPoint,
    SlaRampSeries,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot, scalar_present
from mindie_agent.sim.ir.workload_distribution import (
    FeatureProductionViability,
    SessionTurnTemplate,
    VariableLengthTaxReceipt,
    WorkloadDistributionSpec,
    WorkloadQuantileBucket,
)
from mindie_agent.sim.public import reporting
from mindie_agent.sim.public.origin import OriginExportBundle
from mindie_agent.sim.schema.bench_matrix import (
    HardwareNominalSpec,
    MatrixSpec,
    OperatorMatrixManifest,
    OperatorMatrixRow,
    ParallelArmSpec,
    StepSummary,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.export_format import BANNED_ZH_TECH_TRANSLATIONS
from mindie_agent.sim.schema.report import (
    EXPORT_BUNDLE_V3_SCHEMA,
    GIB_BYTES,
    KernelObservationRow,
    ReconciliationSummary,
    SlaDimensionReceipt,
    StepKpiReceipt,
)
from mindie_agent.sim.schema.step import StepRequest
from openpyxl import load_workbook
from openpyxl.utils.cell import range_boundaries

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier0
NS = {"s": NS_MAIN, "c": NS_CHART}
TABS = (
    "Summary & Ceiling", "SLA Concurrency Ramp", "Per-Op Trajectory & ABI",
    "Kernel Breakdown & Regions", "HBM & KV Memory", "Pending & Provenance",
)
ZH_TABS = (
    "总览与性能上限", "SLA 并发扫描", "逐算子轨迹与 ABI", "内核明细与区域", "HBM 与 KV 内存", "待优化项与来源",
)


@pytest.fixture(scope="module")
def bundle() -> OriginExportBundle:
    case = api.compose_case("qwen3-32b", "Ascend910B4", options={
        "admission_mode": _PROBE,
        "layers": 1, "num_devices": 1, "quant": "bf16", "prompt_tokens": 64,
        "output_tokens": 16, "concurrency": 1,
    })
    origin = reporting.evaluate_origin(case, request=StepRequest(admission_mode=_PROBE, phase="decode", tokens=1, context=64))
    base = reporting.build_export_bundle(origin)
    assert isinstance(base, OriginExportBundle)
    evaluated, = base.evaluated_origins
    # Use a sealed step with deterministic timing for the workbook formula caches.
    step_rate = 1 / 0.006
    summary = replace(
        evaluated.summary, step_span_us=6_000, step_span_ns=6_000_000, l_star_step_us=4_000,
        idle_or_wait_ns=1_000_000, exposed_cube_us=5_000, exposed_vector_us=0,
        exposed_hbm_us=0, exposed_comm_us=0, exposed_aicpu_us=0, exposed_host_bubble_us=0,
        effective_tokens_per_step=1, allocated_dies=1, used_dies=1,
    )
    evaluated = replace(evaluated, summary=summary)
    tensor = AbiTensorArg(0, "weight", "input", "weight", "tensor", shape=(32, 32),
                          dtype="bf16", storage_format="FRACTAL_NZ", provenance="modeled")
    abi = AbiInvocationSpec("matmul-bf16", "aclnnMatmul", "cann_aclnn", "matmul", "modeled_sim",
                            "complete", (tensor,), (), ())
    op = replace(base.operators[0], repeat_count=1, subgraph_region="attention", capture_segment_id="segment-4",
                 abi_invocation=EMPTY_SLOT if abi is None else Slot.of(abi), is_overlapped=False, dur_us=5_000.0, dur_ns=5_000_000,
                 exposed_dur_us=5_000.0, exposed_ns=5_000_000, l_star_lean_us=4_000.0, l_star_ns=4_000_000)
    dimension = SlaDimensionReceipt("tpot_ms", 0.99, "tail", "client_delivery", "step_latency", Slot.of(10.0), Metric.present(6.0),
                                   "PASS", 100, 100.0, Metric.present(0.2), "certified", "sample-set-1")
    kpi = StepKpiReceipt(6_000_000, 1_000_000, 4_000_000, 0, Metric.unobserved(), 1, 1, 5_000_000, 0, 0, 0, 0, 0,
                         goodput_cluster_tps=Metric.present(step_rate), goodput_tps_per_allocated_die=Metric.present(step_rate),
                         step_latency_ms=Metric.present(6.0), tpot_mean_ctx_ms=Metric.present(5.0), tpot_tail_ctx_ms=Metric.present(6.0),
                         sla_dimensions=(dimension,), sla_verdict="PASS", tail_status="certified", b_active_per_dp=Metric.present(1),
                         b_sla_max=Metric.present(7), b_sla_certified_global=False, cube_mfu_pct=Metric.present(65.0), hbm_mbu_pct=Metric.present(18.0), link_util_pct=Metric.present(5.0))
    points = tuple(SlaRampPoint(
        b, int(ms * 1_000_000), scalar_present(ms - 1), scalar_present(ms), b * 200.0, GIB_BYTES * b, ms <= 10, True,
        "cube", op_exposures=(SlaOpExposure(op.op_id, (ms - 1) * 1000),),
    ) for b, ms in enumerate((6.0, 7.0, 8.0, 12.0, 12.0, 9.0, 9.0, 13.0), 1))
    ramp = SlaRampSeries("decode", "tpot_ms", 10.0, tuple(reversed(points)), 3, 7, 8, 7, False, ((9, 12),),
                         dimension_results=(SlaDimensionResult("b_sla_max", 7, False, "B ≤ 12", ((9, 12),)),))
    ladder = FiveLevelLadderMetrics(4_000_000, 3_500_000, 4_500_000, 5_000_000, 6_000_000, 5_500_000,
                                    1_000_000, 500_000, 1_000_000, 500_000, 10.0, 3_000_000, "global",
                                    4_000_000, 3_900_000, 5_000_000, 4_500_000, 0)
    workload = WorkloadDistributionSpec(workload_mode="ideal_fixed", joint_dependence_model="degenerate",
                                        badge="IDEAL_FIXED_UPPER_BOUND", buckets=(WorkloadQuantileBucket(
                                            "fixed", 1.0, (SessionTurnTemplate(0, 64, 16),),
                                        ),))
    mem = base.memory_ledger
    mem = replace(mem, weight_rows=(replace(mem.weight_rows[0], hbm_resident_bytes=2 * GIB_BYTES,
                                          host_offload_bytes=3 * GIB_BYTES),),
                  stage_budgets=(replace(mem.stage_budgets[0], load_peak_hbm_bytes=4 * GIB_BYTES,
                                         comm_buffer_bytes=GIB_BYTES // 2, allocator_fragmentation_bytes=GIB_BYTES // 4,
                                         offload_ssd_bytes=GIB_BYTES // 8, recurrent_snapshot_hbm_bytes=GIB_BYTES // 16),))
    card = KernelDesignCard(op.family, abi.symbol, "tile_rebalance", 5000, 4000, 900, 512,
                            "AscendC", "verified_bound", "Preserve " + BANNED_ZH_TECH_TRANSLATIONS[0])
    return replace(
        base, schema=EXPORT_BUNDLE_V3_SCHEMA, operators=(op,), memory_ledger=mem, step_span_us=6_000,
        step_span_ns=6_000_000, idle_or_wait_ns=1_000_000, step_l_star_ns=4_000_000,
        throughput_tokens_per_s=step_rate, throughput_per_die_tokens_per_s=step_rate, delivery=None,
        evaluated_origins=(evaluated,), origin_receipt_sha256=evaluated.receipt_sha256,
        winner_origin_sha256=evaluated.receipt_sha256,
        kpi_receipt=EMPTY_SLOT if kpi is None else Slot.of(kpi), five_level_ladder=EMPTY_SLOT if ladder is None else Slot.of(ladder), sla_ramp=EMPTY_SLOT if ramp is None else Slot.of(ramp), workload_distribution=EMPTY_SLOT if workload is None else Slot.of(workload),
        variable_length_tax=EMPTY_SLOT if (raw_variable_length_tax := VariableLengthTaxReceipt("computed", reference_isl=64, reference_osl=16)) is None else Slot.of(raw_variable_length_tax),
        kernel_design_cards=(card,), framework_capability_gaps=(CapabilityGap(
            "gap-1", "NOT_SHIPPING", "framework_shipping", "stack", "revision", "Piecewise", "Missing support",
        ),), feature_viabilities=(FeatureProductionViability("ACLGraph", "production_ready", 1.0, 0.5, 0.1, "Stable"),),
        accuracy_verdict=EMPTY_SLOT if (raw_accuracy_verdict := AccuracyGateVerdict("tier1_single_op_2pct", 2, Metric.present(1.7), Metric.present(0.9), True)) is None else Slot.of(raw_accuracy_verdict),
        non_kernel_ledger=EMPTY_SLOT if (raw_non_kernel_ledger := NonKernelRecordLedger((NonKernelRecord(
            "event_wait", "EVENT_WAIT", "window-1", 0, 0, 2, 10, 1, "edge-1", 100, 0,
        ),))) is None else Slot.of(raw_non_kernel_ledger),
    )


def _numeric_cells(sheet: ET.Element) -> dict[str, str]:
    return {cell.attrib["r"]: cell.findtext("s:v", namespaces=NS)
            for cell in sheet.findall(".//s:c", NS)
            if cell.get("t") not in {"s", "str", "inlineStr"} and cell.find("s:v", NS) is not None}


def _assert_filter_layout(root: ET.Element) -> None:
    filter_node = root.find("s:autoFilter", NS)
    merges = root.find("s:mergeCells", NS)
    if filter_node is None or merges is None:
        return
    assert list(root).index(filter_node) < list(root).index(merges)
    fl, ft, fr, fb = range_boundaries(filter_node.attrib["ref"])
    for merge in merges:
        ml, mt, mr, mb = range_boundaries(merge.attrib["ref"])
        assert mr < fl or ml > fr or mb < ft or mt > fb, (filter_node.attrib, merge.attrib)


def _find_row(sheet, title):
    return next(row for row in sheet.values if row[0] == title)


def test_bilingual_localized_projections_preserve_numeric_caches_and_openpyxl(bundle, tmp_path, monkeypatch):
    locales = []
    populate = xlsx_exporter._populate_workbook_sheets

    def record_locale(wb, before, after, macro_rows, plan, **kwargs):
        locales.append(plan.lang)
        return populate(wb, before, after, macro_rows, plan, **kwargs)

    monkeypatch.setattr(xlsx_exporter, "_populate_workbook_sheets", record_locale)
    receipt = xlsx_exporter.export_bilingual_workbooks(bundle, tmp_path / "report.xlsx")
    assert locales == ["en", "zh"]
    artifacts = {item.role: item for item in receipt.artifacts}
    assert receipt.atomicity_scope == "per_file_only"
    assert set(artifacts) == {"xlsx_en", "xlsx_zh", "xlsx_compat"}
    en, zh, compat = (Path(artifacts[key].path) for key in ("xlsx_en", "xlsx_zh", "xlsx_compat"))
    assert (en.name, zh.name, compat.name) == ("report_en.xlsx", "report_zh.xlsx", "report.xlsx")
    assert compat.read_bytes() == en.read_bytes()
    assert artifacts["xlsx_compat"].alias_of == "xlsx_en"
    assert artifacts["xlsx_en"].sha256 == sha256(en.read_bytes()).hexdigest()

    with ZipFile(en) as left, ZipFile(zh) as right:
        assert left.testzip() is None and right.testzip() is None
        assert left.namelist() == right.namelist()
        for archive, tabs in ((left, TABS), (right, ZH_TABS)):
            sheets = ET.fromstring(archive.read("xl/workbook.xml")).findall(".//s:sheet", NS)
            assert tuple(sheet.get("name") for sheet in sheets) == tabs
        for archive in (left, right):
            for member in archive.namelist():
                xml = archive.read(member).decode()
                assert all(term not in xml for term in BANNED_ZH_TECH_TRANSLATIONS)
            strings = archive.read("xl/sharedStrings.xml").decode()
            assert all(term in strings for term in ("Prefill", "Decode", "TTFT", "TPOT", "MFU", "MBU", "HBM", "Cube", "Vector", "ACLGraph"))
        assert "部署与工作负载" in right.read("xl/sharedStrings.xml").decode()
        assert "Deployment &amp; Workload" in left.read("xl/sharedStrings.xml").decode()
        for i in range(1, 7):
            member = f"xl/worksheets/sheet{i}.xml"
            first, second = (ET.fromstring(archive.read(member)) for archive in (left, right))
            assert _numeric_cells(first) == _numeric_cells(second)
            for sheet in (first, second):
                _assert_filter_layout(sheet)
                for cell in sheet.findall(".//s:c", NS):
                    formula = cell.find("s:f", NS)
                    if formula is not None:
                        assert cell.find("s:v", NS) is not None
                        assert "INDEX(" not in formula.text and "MATCH(" not in formula.text
        for i, chart_tag in enumerate(("barChart", "barChart", "lineChart", "lineChart", "areaChart"), 1):
            member = f"xl/charts/chart{i}.xml"
            first, second = (ET.fromstring(archive.read(member)) for archive in (left, right))
            assert first.find(f".//c:{chart_tag}", NS) is not None
            assert [ET.tostring(node) for node in first.findall(".//c:numCache", NS)] == [
                ET.tostring(node) for node in second.findall(".//c:numCache", NS)
            ]
        combo = ET.fromstring(left.read("xl/charts/chart3.xml"))
        assert len(combo.findall(".//c:lineChart", NS)) == 2
        assert [axis.find("c:axPos", NS).attrib["val"] for axis in combo.findall(".//c:valAx", NS)] == ["l", "r"]
        assert b'<a:prstDash val="dash"/>' in left.read("xl/charts/chart3.xml")

    for path, tabs in ((en, TABS), (zh, ZH_TABS)):
        for data_only in (False, True):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                book = load_workbook(path, data_only=data_only)
                try:
                    assert tuple(book.sheetnames) == tabs
                    assert [len(book[tab]._charts) for tab in tabs[:3]] == [2, 2, 1]
                    assert book[tabs[3]].freeze_panes == "D3"
                    assert book[tabs[3]].max_column == 14
                    error_label = "step_conservation_err_ns" if tabs == TABS else "单步守恒误差 (ns)"
                    assert _find_row(book[tabs[3]], error_label)[11] == 0
                    idle_label = "idle_or_wait" if tabs == TABS else "空闲与等待"
                    assert _find_row(book[tabs[3]], idle_label)[11] == 1_000_000
                    assert book[tabs[3]]["H3"].value == "weight: FRACTAL_NZ(C0=16)"
                    assert book[tabs[3]]["I3"].value == "attention"
                    assert book[tabs[3]]["J3"].value == "segment-4"
                    assert book[tabs[2]]["J3"].alignment.wrap_text
                    abi = bundle.operators[0].abi_invocation.value
                    assert book[tabs[2]]["J3"].value == abi.render_call_signature()
                    assert book[tabs[1]]["B2"].value == 3 and book[tabs[1]]["D2"].value == 7
                    assert book[tabs[1]]["B3"].value == "9–12"
                    assert book[tabs[1]]["D3"].value == "4–5, 8"
                    assert book[tabs[5]].merged_cells.ranges
                finally:
                    book.close()
            assert caught == []


def test_single_locale_comparison_and_measured_tabs(bundle, tmp_path):
    op = bundle.operators[0]
    samples = tuple(KernelObservationRow(i, f"kernel-{i}", "MatMul", "Cube", i * 2500, 2500) for i in range(2))
    measured = replace(bundle, reconciliation=Slot.of(ReconciliationSummary(
        "msprof.csv", 1, 1, 2, 2, (), 5000, 5000, 0, Metric.present(0.0), Metric.present(0.0), 1, Metric.present(100.0),
    )), operators=(replace(op, measured_kernels=samples, measured_sum_us=Metric.present(5000.0), ape_pct=Metric.present(0.0)),))
    for lang in ("en", "zh"):
        tabs = TABS if lang == "en" else ZH_TABS
        measured_tab = "Reconciliation_msprof" if lang == "en" else "msprof 测量对账"
        output = tmp_path / f"single-{lang}.xlsx"
        receipt = xlsx_exporter.export_bilingual_workbooks(bundle, output, lang=lang, after_bundle=measured)
        art, = receipt.artifacts
        assert art.role == f"xlsx_{lang}" and art.path == str(output) and not art.alias_of
        with ZipFile(output) as archive:
            sheet = ET.fromstring(archive.read("xl/worksheets/sheet4.xml"))
            assert sheet.find("s:dimension", NS).attrib["ref"].split(":")[-1].startswith("S")
            assert measured_tab.encode() in archive.read("xl/workbook.xml")
        book = load_workbook(output, data_only=True)
        try:
            assert tuple(book.sheetnames) == (*tabs, measured_tab)
            assert book[tabs[3]].max_column == 19
            residual = _find_row(book[tabs[3]], "step_conservation_err_ns" if lang == "en" else "单步守恒误差 (ns)")
            assert residual[12:14] == (0, 0)
            assert book[measured_tab]["L3"].value == 5000.0
        finally:
            book.close()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["single-en.xlsx", "single-zh.xlsx"]


def test_single_point_denoise_and_direct_ledger_fields(bundle, tmp_path):
    peak = tmp_path / "single.xlsx"
    xlsx_exporter.export_bilingual_workbooks(replace(bundle, sla_ramp=EMPTY_SLOT), peak, lang="en")
    book = load_workbook(peak, data_only=True)
    try:
        assert book[TABS[1]].max_row == 1
        assert book[TABS[1]]["A1"].value == "Single-Point Ramp"
        mem = book[TABS[4]]
        assert mem["E4"].value == "Ascend NPU HBM Utilization"
        assert (mem["H9"].value, mem["I9"].value) == (2, 3)
        budget_header = next(row for row in mem.iter_rows() if row[12].value == "Load Peak HBM (GiB)")
        assert [mem.cell(budget_header[0].row + 1, col).value for col in range(13, 18)] == [4, 0.5, 0.25, 0.125, 0.0625]
        pending = [cell.value for row in book[TABS[5]] for cell in row]
        assert {"Headroom to L* (us)", "KernelDesignCard", "CapabilityGap", "FeatureProductionViability",
                "AccuracyGateVerdict", "NonKernelRecordLedger", "EVENT_WAIT"}.issubset(pending)
        assert "Before Exposed (ms)" not in pending
    finally:
        book.close()
    dit = tmp_path / "dit.xlsx"
    xlsx_exporter.export_bilingual_workbooks(replace(bundle, phase="denoise_step", sla_ramp=EMPTY_SLOT), dit, lang="en")
    book = load_workbook(dit)
    try:
        assert book[TABS[1]]["D1"].value == "unavailable"
        assert book[TABS[1]]["F1"].value == "denoise_step"
    finally:
        book.close()


def test_artifact_alias_collision_and_matrix_locale_check(bundle, tmp_path):
    output = tmp_path / "report.xlsx"
    target = tmp_path / "report_en.xlsx"
    target.touch()
    output.symlink_to(target)
    with pytest.raises(ValueError, match="ARTIFACT_PATH_COLLISION"):
        xlsx_exporter.export_bilingual_workbooks(bundle, output)
    assert not (tmp_path / "report_zh.xlsx").exists()
    assert target.stat().st_size == 0

    directory = tmp_path / "text"
    directory.mkdir()
    (directory / "label.txt").write_text("模型", encoding="utf-8")
    matrix_writer.assert_zero_internal_jargon(directory, allow_cjk=True)
    with pytest.raises(ModelingError, match="outward_cjk_character_leak"):
        matrix_writer.assert_zero_internal_jargon(directory)
    html = matrix_writer._render_scaling_explorer_html(())
    assert all(text in html for text in ("Log2", "Linear", "rightMax = 4000", "yMax = dualAxis ? 100",
                                         "onpointermove", "@media print", "No evaluated scaling points"))


def test_matrix_workbook_projects_sealed_denoise_rows(tmp_path):
    model, sku = "qwen3-32b", "Ascend910B4-1"
    nominal = HardwareNominalSpec.from_ascend_profile(sku, profiles()[sku])
    arm = ParallelArmSpec.create(arm_id="tp1", dp=1, tp=1, ep=1, pp=1, num_devices=Slot.of(1))
    spec = MatrixSpec.create(models=(model,), skus=(sku,), phases=("denoise_step",), seq_min=64, seq_max=64,
                      anchor_ladder=(64,), concurrencies=(1,), parallel_arms=(arm,))
    op = OperatorMatrixRow.create(
        cell_id="case", model_id=model, sku=sku, soc_arch=nominal.soc_arch, phase="denoise_step",
        seq_len=64, seq_point_kind="anchor", concurrency=1, parallel_arm=arm.arm_id, layer_archetype_id="layer",
        native_layer=0, model_scope="target", replica=0, rank=Slot.of(0), op_id="matmul", occurrence_count=1,
        family="matmul", recipe="matmul", abi_backend="aclnn", upstream_abi="aclnnMatmul", bench_builder="matmul",
        bench_case_id="matmul-case", capture_mode="aclgraph", formula_symbolic="M*N*K", formula_terms={},
        nominal_theo_us=0.733, per_call_stage0_us=2.0, model_exposed_stage0_us=2.0, step_share_pct=100.0,
        l_star_us=0.733, hbm_read_bytes=GIB_BYTES, hbm_write_bytes=0, sim_mfu_pct=45.0, sim_mbu_rw_pct=30.0,
        sim_mbu_read_pct=20.0, cube_flops=12_340_000_000_000, vector_ops=10,
    )
    assert op.achieved_bw_gbps.status == "unobserved"
    op = replace(op, achieved_bw_gbps=Metric.present(536_870.912))
    assert OperatorMatrixRow.from_mapping(op.to_dict()).achieved_bw_gbps == op.achieved_bw_gbps
    step = StepSummary(
        cell_id=op.cell_id, model_id=model, sku=sku, soc_arch=nominal.soc_arch, phase=op.phase, seq_len=64,
        concurrency=1, parallel_arm=arm.arm_id, num_dies=1, admissible=True, sim_step_us=Metric.present(2.0), l_star_step_us=Metric.present(0.0),
        active_weight_bytes=GIB_BYTES, kv_read_bytes=0, new_kv_write_bytes=0, total_step_hbm_rw_bytes=GIB_BYTES,
        total_step_cube_flops=op.cube_flops, model_mbu_pct=12.0, hbm_bus_util_pct=30.0, step_sim_mfu_pct=45.0,
    )
    manifest = OperatorMatrixManifest.create(spec, {sku: nominal}, (), (), (op,), (step,), {})
    projection = matrix_writer.prepare_operator_matrix(manifest)
    matrix_writer.export_operator_matrix(projection, tmp_path)
    workbook_path, = tmp_path.glob("models/*/Operator_Breakdown.xlsx")
    workbook = load_workbook(workbook_path)
    try:
        assert workbook.sheetnames == [
            "Step_Summary", "Op_Breakdown", "Scaling_Curves", "Operator_Scaling_Charts", "Hardware_Nominal_Specs",
        ]
        summary = workbook["Step_Summary"]
        cols = {cell.value: cell.column for cell in summary[1]}
        assert summary.cell(2, cols["Phase"]).value == "Denoise Step"
        flops = summary.cell(2, cols["Total TFLOPs"])
        traffic = summary.cell(2, cols["HBM Traffic (GiB)"])
        assert (flops.value, flops.number_format) == (12.34, "#,##0.00")
        assert (traffic.value, traffic.number_format) == (1, "#,##0.000")
        breakdown = workbook["Op_Breakdown"]
        assert all(cell.data_type != "f" for row in breakdown for cell in row)
        roofline = next(cell.column for cell in breakdown[1] if cell.value == "Theoretical Roofline(us)")
        assert breakdown.cell(2, roofline).value == op.nominal_theo_us
    finally:
        workbook.close()
    with workbook_path.with_name("scaling_curves.csv").open(encoding="utf-8", newline="") as fh:
        step_row, op_row = csv.DictReader(fh)
    assert float(step_row["Theoretical Roofline(us)"]) == 0
    assert float(step_row["Step Model MBU(%)"]) == 12 and step_row["HBM Read MBU(%)"] == ""
    assert op_row["Step Model MBU(%)"] == "" and float(op_row["HBM Read MBU(%)"]) == 20
    with (tmp_path / "operators/operator_scaling_curves.csv").open(encoding="utf-8", newline="") as fh:
        result, = csv.DictReader(fh)
    assert result["Vector Utilization(%)"] == ""
    assert result["Achieved Bandwidth(GB/s)"] == "536870.91"
    assert result["Bandwidth Resource"] == "HBM"
    without_ops = matrix_writer.prepare_operator_matrix(replace(manifest, rows=()))
    assert without_ops.summary.row_count == 0
    assert without_ops.summary.step_count == 1
