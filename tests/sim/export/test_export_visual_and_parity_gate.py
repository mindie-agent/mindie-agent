# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Verify export parity and ensure the gate rejects corrupted artifacts."""
from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import replace
from decimal import Decimal
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pytest
import yaml
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.export.comparison import build_macro_module_breakdown
from mindie_agent.sim.export.kernel_catalog import classify_macro_module, classify_submodule
from mindie_agent.sim.export.ooxml import STYLE_FLOAT2
from mindie_agent.sim.export.public_view import project_export_surface
from mindie_agent.sim.export.xlsx_exporter import export_bilingual_workbooks
from mindie_agent.sim.export.xlsx_summary import SUMMARY_ZH
from mindie_agent.sim.public.origin import _describe_layer_plan
from mindie_agent.sim.schema.export_format import BANNED_ZH_TECH_TRANSLATIONS
from mindie_agent.sim.schema.model_types import LayerPlan
from mindie_agent.sim.schema.report import (
    CANONICAL_EXPORT_SUBMODULES,
    MACRO_L1_HIERARCHY,
    MACRO_MOD_COLLECTIVES,
    MACRO_MOD_GATED_O_PROJ,
    SUB_GATED_MLA_O,
)
from scripts.ci import verify_sim_export_visuals as gate

pytestmark = pytest.mark.tier0


@pytest.fixture(scope="module")
def generation(tmp_path_factory):
    bundle = project_export_surface(gate.build_fixture(admission_mode=SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE))
    directory = tmp_path_factory.mktemp("visual-gate")
    return bundle, directory, gate.export_generation(bundle, directory)


def test_six_artifacts_conserve_raw_and_display_values(generation):
    bundle, output, receipt = generation
    gate.verify_generation(output, receipt)
    report = json.loads((output / "report.json").read_bytes())
    brief = json.loads((output / "agent_brief.json").read_bytes())
    assert report["kpi_receipt"] == brief["kpis"]
    assert report["origin_receipt_sha256"] == brief["origin_receipt_sha256"] == bundle.origin_receipt_sha256
    source = (output / "report.html").read_text(encoding="utf-8")
    gate.verify_terms(source)
    html = gate.Workbench(source)
    meta = gate.trace_metadata(gate._read_trace(output / "trace_view.json"))
    assert meta["step_span_ns"] == brief["kpis"]["step_span_ns"]
    assert meta["step_conservation_err_ns"] == json.loads(html.payload)["step_conservation_err_ns"] == 0
    assert Decimal(html.kpis["goodput_tps_per_allocated_die"]) == Decimal(
        f"{brief['kpis']['goodput_tps_per_allocated_die']:.6f}"
    )


def test_export_guard_trips_at_both_evaluation_entry_points():
    with gate.disable_evaluation():
        for call in (
            gate.spine.CanonicalOriginSpine.evaluate, gate.spine.evaluate_physical_plan, gate.evaluator.evaluate_plan,
        ):
            with pytest.raises(gate.VerificationError, match="REQ_SIM_046_LIVE_EVAL_FORBIDDEN"):
                call()


@pytest.mark.parametrize("expression", (
    "utilization_pcts(receipt)", "op.flops / accelerator_peak", "max(op.hbm_write_bytes, op.mte3_bytes)",
    "evaluate_origin(case)", "StepRequest('decode', tokens=1)",
))
def test_export_ast_rejects_recomputation(expression, tmp_path):
    path = tmp_path / "export.py"
    path.write_text(f"def export_report():\n    return {expression}\n", encoding="utf-8")
    with pytest.raises(gate.VerificationError, match="REQ-SIM-046"):
        gate.verify_export_ast(path)


def test_real_export_modules_pass_static_receipt_lock():
    gate.verify_export_math()


def test_cli_uses_checkout_module(tmp_path, monkeypatch):
    inherited_path = str(tmp_path / "other-packages")
    monkeypatch.setenv("PYTHONPATH", inherited_path)
    monkeypatch.setattr(gate, "which", lambda _tool: str(tmp_path / "stale-mindie"))
    run_owned = gate.run_owned

    def verify_process(spec):
        assert spec.argv == (sys.executable, "-m", "mindie_agent", "sim", "export", "--help")
        assert spec.env_overrides == (("PYTHONPATH", os.pathsep.join((str(gate.ROOT), inherited_path))),)
        return run_owned(spec)

    monkeypatch.setattr(gate, "run_owned", verify_process)
    assert "usage: mindie sim export" in gate._run_cli(("export", "--help"), tmp_path)


@pytest.mark.parametrize("flag", ("--html-output", "--html"))
def test_cli_html_uses_advertised_flag(tmp_path, monkeypatch, flag):
    target = tmp_path / "report.html"

    def run_cli(args, output):
        assert output == tmp_path
        if args == ("export", "--help"):
            return f"  {flag} HTML_OUTPUT\n"
        assert args == ("export", "--model", "qwen3-8b", "--hardware", "Ascend910_9392", flag, str(target))
        target.write_text("<!doctype html><title>Report</title>", encoding="utf-8")
        return ""

    monkeypatch.setattr(gate, "_run_cli", run_cli)
    gate.verify_cli_html(tmp_path)
    assert list(tmp_path.iterdir()) == [target]


def test_cli_html_requires_supported_flag(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "_run_cli", lambda *_: "--xlsx XLSX_OUTPUT --html-output-dir DIRECTORY")
    with pytest.raises(gate.VerificationError, match="does not advertise --html-output or --html"):
        gate.verify_cli_html(tmp_path)


def test_artifacts_reject_mismatched_publish_digest(generation, tmp_path):
    bundle, output, _ = generation
    receipt = gate.export_generation(bundle, tmp_path)
    (tmp_path / "report.json").write_bytes((output / "report.json").read_bytes() + b"\n")
    with pytest.raises(gate.VerificationError, match="Alias diverged from generation"):
        gate.verify_generation(tmp_path, receipt)


@pytest.mark.parametrize("role", gate.STRIPPED_KPI_ROLES)
def test_stripped_kpi_fails_closed(generation, tmp_path, role):
    bundle, _, _ = generation
    with gate.disable_evaluation():
        gate.verify_stripped_kpi(bundle, tmp_path, role)


@pytest.mark.parametrize("size,tier", gate.BRIEF_BOUNDARIES)
def test_agent_brief_utf8_wire_boundaries(generation, size, tier):
    bundle, _, _ = generation
    gate.verify_brief_boundary(bundle, size, tier)


def test_infeasible_brief_omits_kpis(generation, tmp_path):
    bundle, _, _ = generation
    with gate.disable_evaluation():
        gate.verify_infeasible(gate.infeasible_bundle(bundle), tmp_path)


@pytest.mark.parametrize("phrase", gate.BANNED_ZH_TECH_TRANSLATIONS)
def test_banned_term_is_detected(phrase):
    with pytest.raises(gate.VerificationError, match="BANNED_ZH_TECH_TRANSLATIONS"):
        gate.verify_terms(f"状态 · {phrase} · Details")


def test_technical_term_near_misses_are_allowed():
    gate.verify_terms("Prefill 阶段 HBM MBU 受限；DiT 编解码")
    with pytest.raises(gate.VerificationError, match="解码"):
        gate.verify_terms("DiT 编解码；LLM 解码")


@pytest.mark.parametrize("lang", ("en", "zh"))
def test_ooxml_and_openpyxl_reloads(generation, lang):
    _, output, _ = generation
    workbook = output / f"report_{lang}.xlsx"
    gate.verify_workbook_xml(workbook)
    pytest.importorskip("openpyxl")
    gate.verify_openpyxl(workbook)


@pytest.mark.parametrize("lang", ("en", "zh"))
def test_charts_do_not_cover_worksheet_data(generation, lang):
    _, output, _ = generation
    gate.verify_chart_layout(output / f"report_{lang}.xlsx")


@pytest.mark.parametrize("failure", ("order", "overlap"))
def test_ooxml_rejects_misplaced_filter(generation, failure):
    _, output, _ = generation
    with ZipFile(output / "report_en.xlsx") as workbook:
        sheet = next(sheet for name in gate._sheet_parts(workbook).values()
                     if (sheet := gate._xml(workbook, name)).find("s:autoFilter", gate.NS) is not None)
    auto_filter = sheet.find("s:autoFilter", gate.NS)
    if failure == "order":
        sheet.remove(auto_filter)
        sheet.append(auto_filter)
        match = "order violation"
    else:
        merges = sheet.find("s:mergeCells", gate.NS)
        if merges is None:
            merges = ET.Element(f"{{{gate.NS_MAIN}}}mergeCells")
            sheet.insert(list(sheet).index(auto_filter) + 1, merges)
        ET.SubElement(merges, f"{{{gate.NS_MAIN}}}mergeCell", ref=auto_filter.attrib["ref"])
        match = "autoFilter intersects mergeCell"
    with pytest.raises(gate.VerificationError, match=match):
        gate.verify_worksheet(sheet)


def test_ooxml_rejects_narrow_numeric_columns():
    sheet = ET.fromstring(f'''
        <worksheet xmlns="{gate.NS_MAIN}">
          <cols><col min="1" max="2" width="6.5"/></cols>
          <sheetData><row r="1"><c r="B1" s="{STYLE_FLOAT2}"><f>SUM(B2:B3)</f><v>1</v></c></row></sheetData>
        </worksheet>''')
    gate.verify_worksheet(sheet)
    column = sheet.find("s:cols/s:col", gate.NS)
    for width in ("1.0", "6.49"):
        column.set("width", width)
        with pytest.raises(gate.VerificationError, match=r"Numeric column width at B1 .*needs 6\.5"):
            gate.verify_worksheet(sheet)


@pytest.mark.parametrize(("offset", "address"), (("colOff", "B1"), ("rowOff", "A2")))
def test_chart_end_offset_can_cover_data_cell(tmp_path, offset, address):
    part = "xl/worksheets/sheet1.xml"
    sheet = ET.fromstring(f'''
        <worksheet xmlns="{gate.NS_MAIN}" xmlns:r="{gate.NS_REL_DOC}">
          <sheetData><row><c r="{address}"><v>1</v></c></row></sheetData>
          <drawing r:id="rId1"/>
        </worksheet>''')
    drawing = ET.fromstring(f'''
        <wsDr xmlns="{gate.NS_DRAWING_XDR}">
          <twoCellAnchor>
            <from><col>0</col><colOff>0</colOff><row>0</row><rowOff>0</rowOff></from>
            <to><col>1</col><colOff>0</colOff><row>1</row><rowOff>0</rowOff></to>
          </twoCellAnchor>
        </wsDr>''')
    workbook = tmp_path / "anchor.xlsx"
    for offset_value in ("0", "1"):
        drawing.find(f"xdr:twoCellAnchor/xdr:to/xdr:{offset}", gate.NS).text = offset_value
        with ZipFile(workbook, "w") as book:
            book.writestr("xl/worksheets/_rels/sheet1.xml.rels", f'''
                <Relationships xmlns="{gate.NS_REL_PKG}">
                  <Relationship Id="rId1" Target="../drawings/drawing1.xml"/>
                </Relationships>''')
            book.writestr("xl/drawings/drawing1.xml", ET.tostring(drawing))
        with ZipFile(workbook) as book:
            if offset_value == "0":
                gate._verify_drawing(book, part, sheet)
            else:
                with pytest.raises(gate.VerificationError, match=f"Chart covers data cell {part}:{address}"):
                    gate._verify_drawing(book, part, sheet)


def test_stale_numeric_chart_cache_is_rejected(generation, tmp_path):
    _, output, _ = generation
    changed = False
    stale = tmp_path / "stale.xlsx"
    with ZipFile(output / "report_en.xlsx") as source, ZipFile(stale, "w") as target:
        gate.verify_chart_caches(source)
        chart_parts = gate._chart_parts(source)
        for member in source.namelist():
            content = source.read(member)
            if member in chart_parts and not changed:
                chart = ET.fromstring(content)
                value = chart.find(".//c:numCache/c:pt/c:v", gate.NS)
                if value is not None:
                    value.text = str(Decimal(value.text) + 1)
                    content = ET.tostring(chart)
                    changed = True
            target.writestr(member, content)
    assert changed
    with ZipFile(stale) as workbook, pytest.raises(gate.VerificationError, match="Stale chart numCache"):
        gate.verify_chart_caches(workbook)


def test_trace_has_only_truthful_operator_pipe_and_dispatch_intervals(generation, tmp_path):
    bundle, output, _ = generation
    trace = output / "trace_view.json"
    gate.verify_trace(bundle, trace)
    events = json.loads(trace.read_bytes())
    pipe = next(event for event in events if event.get("cat") == "DaVinci Pipe")
    events.append(pipe)
    corrupt = tmp_path / "trace_view.json"
    corrupt.write_text(json.dumps(events), encoding="utf-8")
    with pytest.raises(gate.VerificationError, match="fabricated Tier-B"):
        gate.verify_trace(bundle, corrupt)


@pytest.mark.parametrize("resource", (
    '<script src="https://example.invalid/script.js"></script>',
    '<img src="//example.invalid/image.png">',
    '<link rel="stylesheet" href="styles.css">',
    '<style>p { background: url(https://example.invalid/img.png); }</style>',
    '<style>@import "remote.css";</style>',
))
def test_static_html_rejects_network_resources(resource):
    with pytest.raises(gate.VerificationError, match="External HTML resource|CSS import"):
        gate.Workbench(f"<!doctype html>{resource}")


def test_static_geometry_and_missing_tools(generation, monkeypatch, tmp_path, capsys):
    bundle, output, _ = generation
    source = (output / "report.html").read_text(encoding="utf-8")
    (tmp_path / "report.html").write_text(source, encoding="utf-8")
    monkeypatch.setitem(sys.modules, "playwright", None)
    monkeypatch.setattr(gate, "which", lambda _tool: None)
    assert gate.verify_visuals(bundle, tmp_path, require_browser=False, strict_visual=False) == (False, False)
    assert "Chromium SKIP" in capsys.readouterr().out
    with pytest.raises(gate.VerificationError, match="Playwright is required"):
        gate.verify_visuals(bundle, tmp_path, require_browser=True, strict_visual=False)
    with pytest.raises(gate.VerificationError, match="Playwright is required"):
        gate.verify_visuals(bundle, tmp_path, require_browser=False, strict_visual=True)
    with pytest.raises(gate.VerificationError, match="Strict workbook rendering requires"):
        gate.verify_libreoffice([], tmp_path, required=True)


def test_static_geometry_rejects_overlaid_text_anchors(tmp_path):
    path = tmp_path / "collision.html"
    path.write_text('''<svg aria-label="Test" viewBox="0 0 40 40"><rect width="2" height="2"/>
    <text x="1" y="10">First</text><text x="1" y="10">Second</text></svg>''', encoding="utf-8")
    with pytest.raises(gate.VerificationError, match="Duplicate SVG label anchors"):
        gate.verify_static_html(path, chart_count=1)


@pytest.mark.parametrize("error", ("###", "#REF!", "#VALUE!", "#NAME?", "#DIV/0!"))
def test_pdf_text_check_rejects_spreadsheet_errors(error):
    gate.verify_spreadsheet_text("Sheet 1\nValue 6.00\f", "clean.pdf")
    with pytest.raises(gate.VerificationError, match=re.escape(error)):
        gate.verify_spreadsheet_text(f"Sheet 2\n{error}\f", "invalid.pdf")


def test_ci_uses_only_repository_governance_docs():
    gate.verify_workflow_docs()
    workflow_path = gate.ROOT / ".github/workflows/ci.yml"
    workflow_source = workflow_path.read_text(encoding="utf-8")
    workflow = yaml.safe_load(workflow_source)
    assert not re.search(r"sim_v2_spec|SIM_V2_0[0-5]|/scratch/|\.gemini|/home/|~/(?:docs|specs)", workflow_source, re.I)
    static = "\n".join(step.get("run", "") for step in workflow["jobs"]["static-gates"]["steps"])
    assert "check_sim_hub_dag.py --phase all --strict-leaf-purity" in static
    assert "check_sim_decouple.py --phase b4_strict" in static
    assert "check_lean_no_sorry.py" in static
    assert "check_sim_cli_abi_docs_parity.py" in static
    assert "verify_sim_export_visuals.py --docs-only" in static
    visual = "\n".join(step.get("run", "") for step in workflow["jobs"]["sim-export-visuals"]["steps"])
    assert "verify_sim_export_visuals.py --layers 1,2,3 --strict-visual" in visual
    sanitizer = "\n".join(step.get("run", "") for step in workflow["jobs"]["sim-c11-sanitizers"]["steps"])
    assert "test_engine_accel_parity_and_abi.py" in sanitizer and "test_c11_sanitizers.py" in sanitizer
    r3 = "\n".join(step.get("run", "") for step in workflow["jobs"]["sim-r3"]["steps"])
    assert "check_r3_blind_holdout.py --manifest tests/sim/reconciliation/fixtures/r3_blind_holdout_manifest.json" in r3


@pytest.mark.parametrize("required_doc", gate.REQUIRED_SIM_DOCS)
@pytest.mark.parametrize("contents", (None, "", " \n"))
def test_docs_gate_rejects_missing_or_empty_required_doc(tmp_path, required_doc, contents):
    for doc in gate.REQUIRED_SIM_DOCS:
        target = tmp_path / doc
        target.parent.mkdir(parents=True, exist_ok=True)
        if doc != required_doc:
            target.write_text("# Sim documentation\n", encoding="utf-8")
        elif contents is not None:
            target.write_text(contents, encoding="utf-8")
    with pytest.raises(gate.VerificationError, match=f"nonempty in-repo documentation {re.escape(required_doc)}"):
        gate.verify_workflow_docs(tmp_path)


def test_gated_dsa_and_mla_oproj_export_labels_truthful(generation, tmp_path):
    base_plan = LayerPlan(index=0, attention="mla", ffn="moe")
    assert _describe_layer_plan(replace(base_plan, mla_output_gate=True, indexer=True)) == (
        "Gated-DSA (MLA + Lightning Indexer) + MoE", "Gated-DSA+MoE",
    )
    assert _describe_layer_plan(replace(base_plan, mla_output_gate=True, indexer=False)) == (
        "Gated-MLA + MoE", "Gated-MLA+MoE",
    )
    assert _describe_layer_plan(replace(base_plan, mla_output_gate=False, indexer=True)) == (
        "MLA + DSA (Lightning Indexer) + MoE", "MLA+DSA+MoE",
    )
    assert _describe_layer_plan(replace(base_plan, mla_output_gate=False, indexer=False)) == (
        "MLA + MoE", "MLA+MoE",
    )

    assert SUB_GATED_MLA_O == "MLA / DSA O-Proj, Gate & TP Comm"
    assert MACRO_MOD_GATED_O_PROJ == "MLA / DSA O-Proj & Output Gate"
    assert SUB_GATED_MLA_O in CANONICAL_EXPORT_SUBMODULES
    assert "Gated-MLA O-Proj & TP Comm" not in CANONICAL_EXPORT_SUBMODULES
    for _, children in MACRO_L1_HIERARCHY:
        for mod in children:
            key = f"L2 · {mod}"
            assert key in SUMMARY_ZH
            assert all(term not in SUMMARY_ZH[key] for term in BANNED_ZH_TECH_TRANSLATIONS)

    assert classify_submodule("s0.l0.output", "gemm", layer_attention="mla") == SUB_GATED_MLA_O
    assert classify_submodule("s0.l0.gated_output", "elementwise", layer_attention="mla") == SUB_GATED_MLA_O
    assert classify_submodule("s0.l0.output_reduce", "allreduce", layer_attention="mla") == SUB_GATED_MLA_O

    bundle, _, _ = generation
    base_op = bundle.operators[0]
    oproj_op = replace(base_op, op_id="s0.l0.output", family="gemm", task_type="AI_CORE", submodule=SUB_GATED_MLA_O)
    gate_op = replace(base_op, op_id="s0.l0.gated_output", family="elementwise", task_type="AI_VECTOR_CORE", submodule=SUB_GATED_MLA_O)
    tp_op = replace(base_op, op_id="s0.l0.output_reduce", family="allreduce", task_type="HCCL", submodule=SUB_GATED_MLA_O)
    assert classify_macro_module(oproj_op) == MACRO_MOD_GATED_O_PROJ
    assert classify_macro_module(gate_op) == MACRO_MOD_GATED_O_PROJ
    assert classify_macro_module(tp_op) == MACRO_MOD_COLLECTIVES

    mla_bundle = replace(bundle, operators=(oproj_op, *bundle.operators[1:]))
    assert any(row.module_name == MACRO_MOD_GATED_O_PROJ for row in build_macro_module_breakdown(mla_bundle))
    export_bilingual_workbooks(mla_bundle, tmp_path / "mla_labels.xlsx", lang="both")
    with ZipFile(tmp_path / "mla_labels_en.xlsx") as archive:
        en_strings = archive.read("xl/sharedStrings.xml").decode("utf-8")
    with ZipFile(tmp_path / "mla_labels_zh.xlsx") as archive:
        zh_strings = archive.read("xl/sharedStrings.xml").decode("utf-8")
    assert "L2 · MLA / DSA O-Proj &amp; Output Gate" in en_strings
    assert "L2 · MLA / DSA 输出投影与门控" in zh_strings
    assert "Gated-MLA" not in en_strings
    assert "门控 MLA" not in zh_strings
