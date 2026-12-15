# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify export visual parity, OOXML/SVG/trace integrity, and corruption rejection."""
from __future__ import annotations

import ast
import json
import re
import warnings
from contextlib import contextmanager
from dataclasses import replace
from decimal import Decimal
from hashlib import sha256
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pytest
import yaml
from _helpers import evaluate_clean_step
from mindie_agent.contracts.ir.capability import CapabilityGap
from mindie_agent.contracts.wire import canonical_bytes
from mindie_agent.core.io import atomic_write_bytes
from mindie_agent.sim import export
from mindie_agent.sim.export.agent_brief import (
    InfeasibleDiagnosticReceipt,
    build_agent_brief_v2,
    encode_agent_brief,
    export_agent_brief,
)
from mindie_agent.sim.export.comparison import build_macro_module_breakdown
from mindie_agent.sim.export.html_report import export_html_workbench
from mindie_agent.sim.export.kernel_catalog import classify_macro_module, classify_submodule
from mindie_agent.sim.export.ooxml import (
    NS_CHART,
    NS_DRAWING_MAIN,
    NS_DRAWING_XDR,
    NS_MAIN,
    NS_REL_DOC,
    NS_REL_PKG,
    STYLE_FLOAT2,
)
from mindie_agent.sim.export.public_view import (
    ExportContractError,
    project_export_summary,
    project_export_surface,
    require_step_kpis,
)
from mindie_agent.sim.export.surface_validation import validate_export_bundle
from mindie_agent.sim.export.trace_exporter import export_msprof_trace as write_trace
from mindie_agent.sim.export.trace_projection import NS_PER_US
from mindie_agent.sim.export.xlsx_exporter import export_bilingual_workbooks
from mindie_agent.sim.export.xlsx_summary import SUMMARY_ZH
from mindie_agent.sim.hub import evaluator, spine
from mindie_agent.sim.ir.origin_receipt import NonKernelRecord, NonKernelRecordLedger
from mindie_agent.sim.ir.pipeline_schedule import (
    KernelDesignCard,
    KernelPipelineSchedule,
    PipeSpan,
    PipeSyncEdge,
    RationalTick,
)
from mindie_agent.sim.ir.sla_ramp import SlaRampPoint, SlaRampSeries
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot, scalar_present
from mindie_agent.sim.ir.workload_distribution import VariableLengthTaxReceipt
from mindie_agent.sim.reporting import prepare_trace
from mindie_agent.sim.schema.export_format import BANNED_ZH_TECH_TRANSLATIONS, plan_artifact_set
from mindie_agent.sim.schema.json_codec import json_payload
from mindie_agent.sim.schema.overrides import Override
from mindie_agent.sim.schema.report import (
    CANONICAL_EXPORT_SUBMODULES,
    MACRO_L1_HIERARCHY,
    MACRO_MOD_COLLECTIVES,
    MACRO_MOD_GATED_O_PROJ,
    SUB_GATED_MLA_O,
    ExportBundle,
)
from openpyxl import load_workbook
from openpyxl.utils.cell import column_index_from_string, range_boundaries

pytestmark = pytest.mark.tier0

ROOT = Path(__file__).resolve().parents[3]
REQUIRED_SIM_DOCS: tuple[str, ...] = (
    "docs/architecture/mindie-sim.md",
    "docs/cli-and-mcp.md",
)
NS = {"s": NS_MAIN, "c": NS_CHART, "a": NS_DRAWING_MAIN, "xdr": NS_DRAWING_XDR, "rel": NS_REL_PKG}
SHEET_ORDER = [
    "sheetPr", "dimension", "sheetViews", "sheetFormatPr", "cols", "sheetData", "sheetCalcPr",
    "sheetProtection", "protectedRanges", "scenarios", "autoFilter", "sortState", "dataConsolidate",
    "customSheetViews", "mergeCells", "phoneticPr", "conditionalFormatting", "dataValidations",
    "hyperlinks", "printOptions", "pageMargins", "pageSetup", "headerFooter", "rowBreaks", "colBreaks",
    "customProperties", "cellWatches", "ignoredErrors", "smartTags", "drawing", "legacyDrawing",
    "legacyDrawingHF", "picture", "oleObjects", "controls", "webPublishItems", "tableParts", "extLst",
]
SPREADSHEET_ERRORS = re.compile(r"#{3,}|#(?:REF!|VALUE!|NAME\?|DIV/0!|NUM!|NULL!|N/A)")
BRIEF_BOUNDARIES = ((4607, "T1"), (4608, "T5"), (8191, "T5"), (8192, None))
STRIPPED_KPI_ROLES = ("html_workbench", "trace_view", "agent_brief", "report_json", "xlsx_compat")
ARTIFACTS = {
    "xlsx_en": "report_en.xlsx", "xlsx_zh": "report_zh.xlsx", "xlsx_compat": "report.xlsx",
    "html_workbench": "report.html", "trace_view": "trace_view.json", "agent_brief": "agent_brief.json",
    "report_json": "report.json",
}
_FORBIDDEN_EXPORT_CALLS = frozenset({
    "utilization_pcts", "evaluate_origin", "evaluate_plan", "evaluate_physical_plan", "StepRequest",
})


class GateError(ValueError):
    """Export visual or parity gate failure."""


def _forbid_eval(*_args, **_kwargs):
    raise GateError("REQ_SIM_046_LIVE_EVAL_FORBIDDEN")


@contextmanager
def _disable_evaluation():
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(evaluator, "evaluate_plan", _forbid_eval)
        mp.setattr(spine, "evaluate_physical_plan", _forbid_eval)
        mp.setattr(spine.CanonicalOriginSpine, "evaluate", _forbid_eval)
        yield


class _WorkbenchParser(HTMLParser):
    def __init__(self, source: str) -> None:
        super().__init__()
        self.kpis: dict[str, str] = {}
        self.payload = ""
        self._in_kpi: str | None = None
        self._in_strong = False
        self._in_data = False
        self._in_style = False
        self.feed(source)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if tag in {"script", "img"} and attr_map.get("src"):
            raise GateError(f"External HTML resource: <{tag} src={attr_map['src']!r}>")
        if tag == "link" and attr_map.get("href"):
            raise GateError(f"External HTML resource: <link href={attr_map['href']!r}>")
        if tag == "div" and "data-kpi" in attr_map:
            self._in_kpi = attr_map["data-kpi"]
        elif tag == "strong" and self._in_kpi is not None:
            self._in_strong = True
        elif tag == "script" and attr_map.get("id") == "workbench-data":
            self._in_data = True
        elif tag == "style":
            self._in_style = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "strong":
            self._in_strong = False
        elif tag == "div" and self._in_kpi is not None:
            self._in_kpi = None
        elif tag == "script" and self._in_data:
            self._in_data = False
        elif tag == "style":
            self._in_style = False

    def handle_data(self, data: str) -> None:
        if self._in_style:
            if "@import" in data:
                raise GateError("CSS import forbidden in offline HTML")
            if re.search(r"url\s*\(\s*['\"]?https?://", data, re.IGNORECASE):
                raise GateError("External HTML resource in CSS url()")
        if self._in_kpi is not None and self._in_strong:
            self.kpis[self._in_kpi] = self.kpis.get(self._in_kpi, "") + data.strip()
        if self._in_data:
            self.payload += data


def _verify_terms(text: str) -> None:
    for term in BANNED_ZH_TECH_TRANSLATIONS:
        cleaned = text.replace("编解码", "") if term == "解码" else text
        if term in cleaned:
            raise GateError(f"BANNED_ZH_TECH_TRANSLATIONS:{term}")


def _verify_export_ast(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn_name = (
                node.func.id if isinstance(node.func, ast.Name)
                else node.func.attr if isinstance(node.func, ast.Attribute)
                else ""
            )
            if fn_name in _FORBIDDEN_EXPORT_CALLS:
                raise GateError(f"REQ-SIM-046 forbidden call {fn_name} in {path.name}")
            if fn_name == "max" and len(node.args) == 2:
                src = ast.unparse(node)
                if "hbm_write_bytes" in src and "mte3_bytes" in src:
                    raise GateError(f"REQ-SIM-046 recomputed max(hbm, mte3) in {path.name}")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            src = ast.unparse(node)
            if "flops" in src and "peak" in src:
                raise GateError(f"REQ-SIM-046 recomputed flops/peak in {path.name}")


def _verify_worksheet(sheet: ET.Element) -> None:
    tags = [child.tag.split("}")[-1] for child in sheet]
    known = [SHEET_ORDER.index(tag) for tag in tags if tag in SHEET_ORDER]
    if known != sorted(known):
        raise GateError("Worksheet XML child element order violation")
    auto_filter = sheet.find("s:autoFilter", NS)
    merges = sheet.find("s:mergeCells", NS)
    if auto_filter is not None and merges is not None:
        fl, ft, fr, fb = range_boundaries(auto_filter.attrib["ref"])
        for merge in merges:
            ml, mt, mr, mb = range_boundaries(merge.attrib["ref"])
            if not (mr < fl or ml > fr or mb < ft or mt > fb):
                raise GateError(f"autoFilter intersects mergeCell {merge.attrib['ref']}")
    widths: dict[int, float] = {}
    for col in sheet.findall("s:cols/s:col", NS):
        w = float(col.attrib.get("width", "0"))
        for idx in range(int(col.attrib["min"]), int(col.attrib["max"]) + 1):
            widths[idx] = w
    for cell in sheet.findall(".//s:c", NS):
        if cell.get("s") == str(STYLE_FLOAT2):
            ref = cell.attrib["r"]
            col_letters = "".join(ch for ch in ref if ch.isalpha())
            col_idx = column_index_from_string(col_letters)
            width = widths.get(col_idx, 0.0)
            if width < 6.5:
                raise GateError(f"Numeric column width at {ref} ({width}) needs 6.5")


def _sheet_parts(book: ZipFile) -> dict[str, str]:
    wb = ET.fromstring(book.read("xl/workbook.xml"))
    rels = ET.fromstring(book.read("xl/_rels/workbook.xml.rels"))
    rel_map = {r.attrib["Id"]: r.attrib["Target"] for r in rels}
    out: dict[str, str] = {}
    for s in wb.findall(".//s:sheet", NS):
        rid = s.attrib[f"{{{NS_REL_DOC}}}id"]
        target = rel_map[rid].lstrip("/")
        out[s.attrib["name"]] = target if target.startswith("xl/") else f"xl/{target}"
    return out


def _verify_drawing(book: ZipFile, part: str, sheet: ET.Element) -> None:
    drawing = sheet.find("s:drawing", NS)
    if drawing is None:
        return
    rid = drawing.attrib[f"{{{NS_REL_DOC}}}id"]
    rels_part = f"xl/worksheets/_rels/{Path(part).name}.rels"
    if rels_part not in book.namelist():
        return
    rels = ET.fromstring(book.read(rels_part))
    target = next((r.attrib["Target"] for r in rels if r.attrib["Id"] == rid), "")
    draw_part = f"xl/drawings/{Path(target).name}"
    if draw_part not in book.namelist():
        return
    draw_xml = ET.fromstring(book.read(draw_part))
    data_cells: set[tuple[int, int, str]] = set()
    for cell in sheet.findall(".//s:c", NS):
        if cell.find("s:v", NS) is not None or cell.find("s:is", NS) is not None:
            ref = cell.attrib["r"]
            col_letters = "".join(ch for ch in ref if ch.isalpha())
            row_num = int("".join(ch for ch in ref if ch.isdigit()))
            data_cells.add((column_index_from_string(col_letters) - 1, row_num - 1, ref))
    for anchor in draw_xml.findall("xdr:twoCellAnchor", NS):
        fr = anchor.find("xdr:from", NS)
        to = anchor.find("xdr:to", NS)
        assert fr is not None and to is not None
        c0, r0 = int(fr.findtext("xdr:col", "0", NS)), int(fr.findtext("xdr:row", "0", NS))
        c1, r1 = int(to.findtext("xdr:col", "0", NS)), int(to.findtext("xdr:row", "0", NS))
        c1_off, r1_off = int(to.findtext("xdr:colOff", "0", NS)), int(to.findtext("xdr:rowOff", "0", NS))
        c_end = c1 + (1 if c1_off > 0 else 0)
        r_end = r1 + (1 if r1_off > 0 else 0)
        for col_i, row_i, ref in data_cells:
            if c0 <= col_i < c_end and r0 <= row_i < r_end:
                raise GateError(f"Chart covers data cell {part}:{ref}")


def _verify_chart_caches(book: ZipFile) -> None:
    parts = _sheet_parts(book)
    cell_vals: dict[tuple[str, str], str] = {}
    for title, part in parts.items():
        sheet = ET.fromstring(book.read(part))
        for c in sheet.findall(".//s:c", NS):
            v = c.findtext("s:v", namespaces=NS)
            if v is not None:
                cell_vals[(title, c.attrib["r"])] = v
    for member in book.namelist():
        if not (member.startswith("xl/charts/chart") and member.endswith(".xml")):
            continue
        chart = ET.fromstring(book.read(member))
        for num_ref in chart.findall(".//c:numRef", NS):
            formula = num_ref.findtext("c:f", "", NS)
            if "!" not in formula:
                continue
            sheet_part, rng = formula.split("!", 1)
            sheet_title = sheet_part.strip("'")
            c0, r0, c1, r1 = range_boundaries(rng.replace("$", ""))
            expected: list[str] = []
            for r in range(r0, r1 + 1):
                for c in range(c0, c1 + 1):
                    col_l = ""
                    n = c
                    while n > 0:
                        n, rem = divmod(n - 1, 26)
                        col_l = chr(65 + rem) + col_l
                    val = cell_vals.get((sheet_title, f"{col_l}{r}"))
                    if val is not None:
                        expected.append(val)
            cached = [pt.findtext("c:v", "", NS) for pt in num_ref.findall("c:numCache/c:pt", NS)]
            for exp_v, got_v in zip(expected, cached, strict=False):
                if Decimal(exp_v) != Decimal(got_v):
                    raise GateError(f"Stale chart numCache in {member}: {got_v} != {exp_v}")


def _verify_trace(bundle: ExportBundle, trace_path: Path) -> None:
    events = json.loads(trace_path.read_bytes())
    expected_pipes = sum(
        len(op.pipeline_schedule.value.spans)
        for op in bundle.operators
        if op.pipeline_schedule.present
    )
    actual_pipes = [e for e in events if e.get("cat") == "DaVinci Pipe"]
    if len(actual_pipes) != expected_pipes:
        raise GateError(f"fabricated Tier-B pipe count {len(actual_pipes)} != {expected_pipes}")


def _verify_static_html(path: Path, *, chart_count: int) -> None:
    src = path.read_text(encoding="utf-8")
    svgs = re.findall(r"<svg\b.*?</svg>", src, flags=re.DOTALL)
    if len(svgs) < chart_count:
        raise GateError(f"Expected at least {chart_count} SVGs, found {len(svgs)}")
    for svg in svgs:
        anchors = re.findall(r'<text\b[^>]*\bx="([^"]+)"[^>]*\by="([^"]+)"', svg)
        if len(anchors) != len(set(anchors)):
            raise GateError("Duplicate SVG label anchors detected")


def _verify_spreadsheet_text(text: str, label: str) -> None:
    match = SPREADSHEET_ERRORS.search(text)
    if match:
        raise GateError(f"Spreadsheet error {match.group(0)} in {label}")


def _verify_workflow_docs(root: Path = ROOT) -> None:
    for doc in REQUIRED_SIM_DOCS:
        p = root / doc
        if not p.is_file() or not p.read_text(encoding="utf-8").strip():
            raise GateError(f"Missing nonempty in-repo documentation {doc}")


def _export_generation(bundle: ExportBundle, directory: Path):
    plan = plan_artifact_set({role: directory / name for role, name in ARTIFACTS.items()}, out_dir=Override.of(directory))

    def render(staging: Path) -> dict[str, Path]:
        files: dict[str, Path] = {role: staging / name for role, name in ARTIFACTS.items()}
        export_bilingual_workbooks(bundle, files["xlsx_compat"], lang="both")
        export_html_workbench(bundle, files["html_workbench"], lang="en")
        write_trace(prepare_trace(bundle), files["trace_view"])
        for sidecar in staging.glob("non_kernel_ledger.*.json"):
            files["non_kernel_ledger_json"] = sidecar
        export_agent_brief(build_agent_brief_v2(bundle), files["agent_brief"])
        surface = project_export_surface(bundle)
        report = {**project_export_summary(surface), "kpi_receipt": require_step_kpis(surface)}
        atomic_write_bytes(files["report_json"], canonical_bytes(json_payload(report)))
        return files

    with _disable_evaluation():
        receipt = export.publish_artifact_set(plan, render)
    assert receipt.status == "published"
    return receipt


def _verify_generation(directory: Path, receipt) -> None:
    pointer = json.loads((directory / "latest_manifest.json").read_bytes())
    manifest = json.loads((directory / pointer["manifest"]).read_bytes())
    assert manifest["run_id"] == receipt.run_id
    for item in manifest["artifacts"]:
        gen_path = Path(item["path"])
        alias_path = directory / item["rel_path"]
        gen_bytes = gen_path.read_bytes()
        alias_bytes = alias_path.read_bytes()
        if gen_bytes != alias_bytes:
            raise GateError(f"Alias diverged from generation for {item['rel_path']}")
        if sha256(alias_bytes).hexdigest() != item["sha256"]:
            raise GateError(f"Digest mismatch for {item['rel_path']}")


@pytest.fixture(scope="module")
def generation(tmp_path_factory):
    res = evaluate_clean_step(
        "qwen3-8b",
        "Ascend910_9362",
        layers=1,
        tp=1,
        quant="bf16",
        graph_capture="eager",
        prompt_tokens=2048,
        output_tokens=64,
        concurrency=1,
        include_modeling=True,
        enrich=True,
    )
    bundle = res.bundle
    kpis = require_step_kpis(bundle)
    span = kpis.step_span_ns
    model = bundle.modeling_report.value
    assert model.t_sim_ns == span and model.origin_receipt_sha256 == bundle.origin_receipt_sha256
    assert model.bounds.gaps.total_ns + model.bounds.l_hw_global_ns == span
    points = (
        SlaRampPoint(1, span, scalar_present(0.6), scalar_present(0.65), 1300, 800_000_000, True, True, "hbm"),
        SlaRampPoint(2, 1_500_000, scalar_present(1.4), scalar_present(1.5), 1500, 850_000_000, False, True, "hbm"),
        SlaRampPoint(5, 850_000, scalar_present(0.8), scalar_present(0.85), 2500, 950_000_000, True, True, "hbm"),
    )
    ramp = SlaRampSeries("decode", "tpot_ms", 1.0, points, 1, 5, 5, 5, False, ((3, 4),))
    op = next(row for row in bundle.operators if row.flops and row.abi_invocation.present and row.dur_ns > 1)
    split = op.dur_ns // 2
    key = (op.occurrence.replica, op.occurrence.stage, op.occurrence.rank.value_or(0), op.occurrence.op_id)
    schedule = KernelPipelineSchedule(
        key, op.dur_ns,
        (
            PipeSpan("aic_mte2", "service", RationalTick(0), RationalTick(split)),
            PipeSpan("aic_cube", "service", RationalTick(split), RationalTick(op.dur_ns)),
        ),
        sync_edges=(PipeSyncEdge(0, 1, "HardEvent_SetWaitFlag"),),
    )
    card = KernelDesignCard(
        op.family, op.abi_invocation.value.symbol, "tile_rebalance", op.dur_us,
        op.dur_us, 0, 0, "AscendC", "proposed_unvalidated", "Check tiling balance",
    )
    ledger = NonKernelRecordLedger((NonKernelRecord(
        "event_wait", "EVENT_WAIT", "gate", 0, 0, 0, 0, 0, "", 0, 0, "unmatched",
    ),))
    issue_ns = round(op.start_us * NS_PER_US)
    timed_op = replace(
        op,
        pipeline_schedule=Slot.of(schedule),
        capture_segment_id="gate-graph-segment",
        host_submit_ns=max(0, issue_ns - 200),
        descriptor_issue_ns=issue_ns,
    )
    rich = validate_export_bundle(replace(
        bundle,
        stack_label="Neutral Stack",
        sla_ramp=Slot.of(ramp),
        operators=tuple(timed_op if row is op else row for row in bundle.operators),
        variable_length_tax=Slot.of(VariableLengthTaxReceipt("unavailable", "No matched variable-length workload")),
        framework_capability_gaps=(CapabilityGap(
            "gate", "STACK_ADAPTER_UNSHIPPED", "framework_target",
            "sim_core", "", "future_tile", "No target tile receipt",
            severity="advisory", blocking_shipping=False,
        ),),
        kernel_design_cards=(card,),
        non_kernel_ledger=Slot.of(ledger),
    ))
    directory = tmp_path_factory.mktemp("visual-gate")
    return rich, directory, _export_generation(rich, directory)


def test_six_artifacts_conserve_raw_and_display_values(generation) -> None:
    bundle, output, receipt = generation
    _verify_generation(output, receipt)
    report = json.loads((output / "report.json").read_bytes())
    brief = json.loads((output / "agent_brief.json").read_bytes())
    assert report["kpi_receipt"] == brief["kpis"]
    assert report["origin_receipt_sha256"] == brief["origin_receipt_sha256"] == bundle.origin_receipt_sha256
    source = (output / "report.html").read_text(encoding="utf-8")
    _verify_terms(source)
    html = _WorkbenchParser(source)
    events = json.loads((output / "trace_view.json").read_bytes())
    meta = next(e["args"] for e in events if e["name"] == "mindie_sim_run_metadata")
    assert meta["step_span_ns"] == brief["kpis"]["step_span_ns"]
    assert meta["step_conservation_err_ns"] == json.loads(html.payload)["step_conservation_err_ns"] == 0
    assert Decimal(html.kpis["goodput_tps_per_allocated_die"]) == Decimal(
        f"{brief['kpis']['goodput_tps_per_allocated_die']:.6f}"
    )


def test_export_guard_trips_at_both_evaluation_entry_points() -> None:
    with _disable_evaluation():
        for call in (
            spine.CanonicalOriginSpine.evaluate, spine.evaluate_physical_plan, evaluator.evaluate_plan,
        ):
            with pytest.raises(GateError, match="REQ_SIM_046_LIVE_EVAL_FORBIDDEN"):
                call()


@pytest.mark.parametrize("expression", (
    "utilization_pcts(receipt)", "op.flops / accelerator_peak", "max(op.hbm_write_bytes, op.mte3_bytes)",
    "evaluate_origin(case)", "StepRequest('decode', tokens=1)",
))
def test_export_ast_rejects_recomputation(expression: str, tmp_path: Path) -> None:
    path = tmp_path / "export.py"
    path.write_text(f"def export_report():\n    return {expression}\n", encoding="utf-8")
    with pytest.raises(GateError, match="REQ-SIM-046"):
        _verify_export_ast(path)


def test_real_export_modules_pass_static_receipt_lock() -> None:
    export_dir = ROOT / "mindie_agent" / "sim" / "export"
    for path in sorted(export_dir.glob("*.py")):
        if path.name == "bundle.py":
            continue
        _verify_export_ast(path)


def test_artifacts_reject_mismatched_publish_digest(generation, tmp_path: Path) -> None:
    bundle, output, _ = generation
    receipt = _export_generation(bundle, tmp_path)
    (tmp_path / "report.json").write_bytes((output / "report.json").read_bytes() + b"\n")
    with pytest.raises(GateError, match="Alias diverged from generation"):
        _verify_generation(tmp_path, receipt)


@pytest.mark.parametrize("role", STRIPPED_KPI_ROLES)
def test_stripped_kpi_fails_closed(generation, tmp_path: Path, role: str) -> None:
    bundle, _, _ = generation
    stripped_kpi = replace(bundle.kpi_receipt.value)
    object.__delattr__(stripped_kpi, "step_span_ns")
    broken = replace(bundle, kpi_receipt=Slot.of(stripped_kpi))
    with _disable_evaluation(), pytest.raises(ExportContractError, match="EXPORT_STEP_KPI_RECEIPT_REQUIRED"):
        if role == "html_workbench":
            export_html_workbench(broken, tmp_path / "bad.html")
        elif role == "trace_view":
            prepare_trace(broken)
        elif role == "agent_brief":
            build_agent_brief_v2(broken)
        elif role == "report_json":
            require_step_kpis(broken)
        else:
            export_bilingual_workbooks(broken, tmp_path / "bad.xlsx", lang="en")


@pytest.mark.parametrize("size,tier", BRIEF_BOUNDARIES)
def test_agent_brief_utf8_wire_boundaries(generation, size: int, tier: str | None) -> None:
    bundle, _, _ = generation
    minimal = replace(
        bundle,
        recommended_checkpoint=EMPTY_SLOT,
        dual_track_bounds=EMPTY_SLOT,
        modeling_report=EMPTY_SLOT,
        comparison_decision=EMPTY_SLOT,
    )
    overhead = len(encode_agent_brief(build_agent_brief_v2(minimal, run_id="x"))) - 1
    count, remainder = divmod(size - overhead, len("测".encode()))
    run_id = "测" * count + "x" * remainder
    if tier is None:
        with pytest.raises(ExportContractError, match="AGENT_BRIEF_REQUIRED_FIELDS_EXCEED_BUDGET"):
            build_agent_brief_v2(minimal, run_id=run_id)
    else:
        brief = build_agent_brief_v2(minimal, run_id=run_id)
        assert len(encode_agent_brief(brief)) == size and brief["run_id"] == run_id
        assert brief["compaction_receipt"]["tier_applied"] == tier


def test_infeasible_brief_omits_kpis(generation, tmp_path: Path) -> None:
    bundle, _, _ = generation
    infeasible = replace(
        bundle,
        infeasible_receipt=Slot.of(InfeasibleDiagnosticReceipt("insufficient_hbm", (1,), 100, 64, 2, "rerun --dies 2")),
    )
    with _disable_evaluation():
        brief = build_agent_brief_v2(infeasible)
        assert brief["domain_outcome"] == "infeasible" and brief["kpis"] is None
        html = export_html_workbench(infeasible, tmp_path / "infeasible.html").read_text(encoding="utf-8")
        assert "data-kpi=" not in html and "rerun --dies 2" in html


@pytest.mark.parametrize("phrase", BANNED_ZH_TECH_TRANSLATIONS)
def test_banned_term_is_detected(phrase: str) -> None:
    with pytest.raises(GateError, match="BANNED_ZH_TECH_TRANSLATIONS"):
        _verify_terms(f"状态 · {phrase} · Details")


def test_technical_term_near_misses_are_allowed() -> None:
    _verify_terms("Prefill 阶段 HBM MBU 受限；DiT 编解码")
    with pytest.raises(GateError, match="解码"):
        _verify_terms("DiT 编解码；LLM 解码")


@pytest.mark.parametrize("lang", ("en", "zh"))
def test_ooxml_and_openpyxl_reloads(generation, lang: str) -> None:
    _, output, _ = generation
    workbook = output / f"report_{lang}.xlsx"
    with ZipFile(workbook) as archive:
        assert archive.testzip() is None
        for part in _sheet_parts(archive).values():
            _verify_worksheet(ET.fromstring(archive.read(part)))
        _verify_chart_caches(archive)
    for data_only in (False, True):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            book = load_workbook(workbook, data_only=data_only)
            try:
                assert len(book.sheetnames) == 6
            finally:
                book.close()
        assert caught == []


@pytest.mark.parametrize("lang", ("en", "zh"))
def test_charts_do_not_cover_worksheet_data(generation, lang: str) -> None:
    _, output, _ = generation
    with ZipFile(output / f"report_{lang}.xlsx") as archive:
        for part in _sheet_parts(archive).values():
            _verify_drawing(archive, part, ET.fromstring(archive.read(part)))


@pytest.mark.parametrize("failure", ("order", "overlap"))
def test_ooxml_rejects_misplaced_filter(generation, failure: str) -> None:
    _, output, _ = generation
    with ZipFile(output / "report_en.xlsx") as workbook:
        sheet = next(
            s for name in _sheet_parts(workbook).values()
            if (s := ET.fromstring(workbook.read(name))).find("s:autoFilter", NS) is not None
        )
    auto_filter = sheet.find("s:autoFilter", NS)
    assert auto_filter is not None
    if failure == "order":
        sheet.remove(auto_filter)
        sheet.append(auto_filter)
        match = "order violation"
    else:
        merges = sheet.find("s:mergeCells", NS)
        if merges is None:
            merges = ET.Element(f"{{{NS_MAIN}}}mergeCells")
            sheet.insert(list(sheet).index(auto_filter) + 1, merges)
        ET.SubElement(merges, f"{{{NS_MAIN}}}mergeCell", ref=auto_filter.attrib["ref"])
        match = "autoFilter intersects mergeCell"
    with pytest.raises(GateError, match=match):
        _verify_worksheet(sheet)


def test_ooxml_rejects_narrow_numeric_columns() -> None:
    sheet = ET.fromstring(f'''
        <worksheet xmlns="{NS_MAIN}">
          <cols><col min="1" max="2" width="6.5"/></cols>
          <sheetData><row r="1"><c r="B1" s="{STYLE_FLOAT2}"><f>SUM(B2:B3)</f><v>1</v></c></row></sheetData>
        </worksheet>''')
    _verify_worksheet(sheet)
    column = sheet.find("s:cols/s:col", NS)
    assert column is not None
    for width in ("1.0", "6.49"):
        column.set("width", width)
        with pytest.raises(GateError, match=r"Numeric column width at B1 .*needs 6\.5"):
            _verify_worksheet(sheet)


@pytest.mark.parametrize(("offset", "address"), (("colOff", "B1"), ("rowOff", "A2")))
def test_chart_end_offset_can_cover_data_cell(tmp_path: Path, offset: str, address: str) -> None:
    part = "xl/worksheets/sheet1.xml"
    sheet = ET.fromstring(f'''
        <worksheet xmlns="{NS_MAIN}" xmlns:r="{NS_REL_DOC}">
          <sheetData><row><c r="{address}"><v>1</v></c></row></sheetData>
          <drawing r:id="rId1"/>
        </worksheet>''')
    drawing = ET.fromstring(f'''
        <wsDr xmlns="{NS_DRAWING_XDR}">
          <twoCellAnchor>
            <from><col>0</col><colOff>0</colOff><row>0</row><rowOff>0</rowOff></from>
            <to><col>1</col><colOff>0</colOff><row>1</row><rowOff>0</rowOff></to>
          </twoCellAnchor>
        </wsDr>''')
    workbook = tmp_path / "anchor.xlsx"
    for offset_value in ("0", "1"):
        node = drawing.find(f"xdr:twoCellAnchor/xdr:to/xdr:{offset}", NS)
        assert node is not None
        node.text = offset_value
        with ZipFile(workbook, "w") as book:
            book.writestr("xl/worksheets/_rels/sheet1.xml.rels", f'''
                <Relationships xmlns="{NS_REL_PKG}">
                  <Relationship Id="rId1" Target="../drawings/drawing1.xml"/>
                </Relationships>''')
            book.writestr("xl/drawings/drawing1.xml", ET.tostring(drawing))
        with ZipFile(workbook) as book:
            if offset_value == "0":
                _verify_drawing(book, part, sheet)
            else:
                with pytest.raises(GateError, match=f"Chart covers data cell {part}:{address}"):
                    _verify_drawing(book, part, sheet)


def test_stale_numeric_chart_cache_is_rejected(generation, tmp_path: Path) -> None:
    _, output, _ = generation
    changed = False
    stale = tmp_path / "stale.xlsx"
    with ZipFile(output / "report_en.xlsx") as source, ZipFile(stale, "w") as target:
        _verify_chart_caches(source)
        chart_parts = {m for m in source.namelist() if m.startswith("xl/charts/chart") and m.endswith(".xml")}
        for member in source.namelist():
            content = source.read(member)
            if member in chart_parts and not changed:
                chart = ET.fromstring(content)
                value = chart.find(".//c:numCache/c:pt/c:v", NS)
                if value is not None and value.text is not None:
                    value.text = str(Decimal(value.text) + 1)
                    content = ET.tostring(chart)
                    changed = True
            target.writestr(member, content)
    assert changed
    with ZipFile(stale) as workbook, pytest.raises(GateError, match="Stale chart numCache"):
        _verify_chart_caches(workbook)


def test_trace_has_only_truthful_operator_pipe_and_dispatch_intervals(generation, tmp_path: Path) -> None:
    bundle, output, _ = generation
    trace = output / "trace_view.json"
    _verify_trace(bundle, trace)
    events = json.loads(trace.read_bytes())
    pipe = next(event for event in events if event.get("cat") == "DaVinci Pipe")
    events.append(pipe)
    corrupt = tmp_path / "trace_view.json"
    corrupt.write_text(json.dumps(events), encoding="utf-8")
    with pytest.raises(GateError, match="fabricated Tier-B"):
        _verify_trace(bundle, corrupt)


@pytest.mark.parametrize("resource", (
    '<script src="https://example.invalid/script.js"></script>',
    '<img src="//example.invalid/image.png">',
    '<link rel="stylesheet" href="styles.css">',
    '<style>p { background: url(https://example.invalid/img.png); }</style>',
    '<style>@import "remote.css";</style>',
))
def test_static_html_rejects_network_resources(resource: str) -> None:
    with pytest.raises(GateError, match="External HTML resource|CSS import"):
        _WorkbenchParser(f"<!doctype html>{resource}")


def test_static_geometry_rejects_overlaid_text_anchors(tmp_path: Path) -> None:
    path = tmp_path / "collision.html"
    path.write_text(
        '<svg aria-label="Test" viewBox="0 0 40 40"><rect width="2" height="2"/>'
        '<text x="1" y="10">First</text><text x="1" y="10">Second</text></svg>',
        encoding="utf-8",
    )
    with pytest.raises(GateError, match="Duplicate SVG label anchors"):
        _verify_static_html(path, chart_count=1)


@pytest.mark.parametrize("error", ("###", "#REF!", "#VALUE!", "#NAME?", "#DIV/0!"))
def test_pdf_text_check_rejects_spreadsheet_errors(error: str) -> None:
    _verify_spreadsheet_text("Sheet 1\nValue 6.00\f", "clean.pdf")
    with pytest.raises(GateError, match=re.escape(error)):
        _verify_spreadsheet_text(f"Sheet 2\n{error}\f", "invalid.pdf")


def test_ci_uses_only_repository_governance_docs() -> None:
    _verify_workflow_docs()
    workflow_path = ROOT / ".github/workflows/ci.yml"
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


@pytest.mark.parametrize("required_doc", REQUIRED_SIM_DOCS)
@pytest.mark.parametrize("contents", (None, "", " \n"))
def test_docs_gate_rejects_missing_or_empty_required_doc(tmp_path: Path, required_doc: str, contents: str | None) -> None:
    for doc in REQUIRED_SIM_DOCS:
        target = tmp_path / doc
        target.parent.mkdir(parents=True, exist_ok=True)
        if doc != required_doc:
            target.write_text("# Sim documentation\n", encoding="utf-8")
        elif contents is not None:
            target.write_text(contents, encoding="utf-8")
    with pytest.raises(GateError, match=f"nonempty in-repo documentation {re.escape(required_doc)}"):
        _verify_workflow_docs(tmp_path)


def test_gated_dsa_and_mla_oproj_export_labels_truthful(generation, tmp_path: Path) -> None:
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


def test_static_geometry_accepts_valid_workbench_html(generation) -> None:
    _, output, _ = generation
    html_path = output / "report.html"
    _verify_static_html(html_path, chart_count=4)
    html = html_path.read_text(encoding="utf-8")
    assert "Content-Security-Policy" in html
    assert "default-src 'none'" in html


def test_generation_manifest_covers_all_seven_roles(generation) -> None:
    _, output, receipt = generation
    pointer = json.loads((output / "latest_manifest.json").read_bytes())
    manifest = json.loads((output / pointer["manifest"]).read_bytes())
    roles = {item["role"] for item in manifest["artifacts"]}
    assert set(ARTIFACTS) <= roles
    assert manifest["run_id"] == receipt.run_id
    assert len(manifest["data_manifest_sha256"]) == 64


def test_export_bundle_rejects_tampered_kpis_in_visual_gate(generation) -> None:
    from mindie_agent.sim.export.surface_validation import TamperedSurfaceProjectionError

    bundle, _, _ = generation
    tampered = replace(bundle, step_span_ns=bundle.step_span_ns + 7)
    with pytest.raises(TamperedSurfaceProjectionError):
        validate_export_bundle(tampered)


def test_bilingual_workbooks_preserve_identical_numeric_caches(generation) -> None:
    _, output, _ = generation
    with ZipFile(output / "report_en.xlsx") as en_book, ZipFile(output / "report_zh.xlsx") as zh_book:
        for idx in range(1, 7):
            member = f"xl/worksheets/sheet{idx}.xml"
            en_vals = [
                (c.attrib["r"], c.findtext("s:v", namespaces=NS))
                for c in ET.fromstring(en_book.read(member)).findall(".//s:c", NS)
                if c.get("t") not in {"s", "str", "inlineStr"} and c.find("s:v", NS) is not None
            ]
            zh_vals = [
                (c.attrib["r"], c.findtext("s:v", namespaces=NS))
                for c in ET.fromstring(zh_book.read(member)).findall(".//s:c", NS)
                if c.get("t") not in {"s", "str", "inlineStr"} and c.find("s:v", NS) is not None
            ]
            assert en_vals == zh_vals

