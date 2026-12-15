# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Verify Sim export parity, visual renderings, and repository documentation."""
# ruff: noqa: E402
# Standalone invocation needs the checkout root before importing the project.
from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
import sys
import warnings
from collections import Counter, defaultdict
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import replace
from decimal import Decimal
from hashlib import sha256
from html.parser import HTMLParser
from importlib.util import find_spec
from itertools import combinations
from pathlib import Path, PurePosixPath
from posixpath import normpath
from shutil import which
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch
from xml.etree import ElementTree as ET
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
REQUIRED_SIM_DOCS: tuple[str, ...] = (
    "docs/architecture/mindie-sim.md",
    "docs/cli-and-mcp.md",
)
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from mindie_agent.contracts.ir.capability import CapabilityGap
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.contracts.wire import canonical_bytes
from mindie_agent.core.io import atomic_write_bytes
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.sim import export
from mindie_agent.sim.export import EXPORT_BUNDLE_SCHEMA, ExportBundle
from mindie_agent.sim.export.agent_brief import (
    InfeasibleDiagnosticReceipt,
    build_agent_brief_v2,
    encode_agent_brief,
    export_agent_brief,
)
from mindie_agent.sim.export.bundle import project_sealed_winner
from mindie_agent.sim.export.html_report import export_html_workbench
from mindie_agent.sim.export.ooxml import (
    NS_CHART,
    NS_DRAWING_MAIN,
    NS_DRAWING_XDR,
    NS_MAIN,
    NS_REL_DOC,
    NS_REL_PKG,
    _formatted_number,
)
from mindie_agent.sim.export.public_view import (
    ExportContractError,
    project_export_summary,
    project_export_surface,
    require_step_kpis,
)
from mindie_agent.sim.export.trace_exporter import export_msprof_trace as write_trace
from mindie_agent.sim.export.trace_projection import NS_PER_US, TracePidAllocator
from mindie_agent.sim.export.xlsx_exporter import _ZH_SHEETS, export_bilingual_workbooks
from mindie_agent.sim.export.xlsx_summary import SHEET_SUMMARY
from mindie_agent.sim.frontend.driver import admit_and_compile_step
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
from mindie_agent.sim.modeling.report_builder import build_modeling_report, record_plan_execution
from mindie_agent.sim.reporting import prepare_trace
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.export_format import BANNED_ZH_TECH_TRANSLATIONS, plan_artifact_set
from mindie_agent.sim.schema.json_codec import json_payload
from mindie_agent.sim.schema.overrides import Override
from mindie_agent.sim.spec import (
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    ParallelSpec,
    SimulationSpec,
)

NS = {"s": NS_MAIN, "c": NS_CHART, "a": NS_DRAWING_MAIN, "xdr": NS_DRAWING_XDR, "rel": NS_REL_PKG}
POSITIVE_LABELS = ("Vector", "Cube", "Prefill", "Decode", "MFU", "MBU", "HBM", "TPOT", "TTFT", "ACLGraph")
ARTIFACTS = {
    "xlsx_en": "report_en.xlsx", "xlsx_zh": "report_zh.xlsx", "xlsx_compat": "report.xlsx",
    "html_workbench": "report.html", "trace_view": "trace_view.json", "agent_brief": "agent_brief.json",
    "report_json": "report.json",
}
SHEET_ORDER = ["sheetPr", "dimension", "sheetViews", "sheetFormatPr", "cols", "sheetData", "sheetCalcPr", "sheetProtection", "protectedRanges", "scenarios", "autoFilter", "sortState", "dataConsolidate", "customSheetViews", "mergeCells", "phoneticPr", "conditionalFormatting", "dataValidations", "hyperlinks", "printOptions", "pageMargins", "pageSetup", "headerFooter", "rowBreaks", "colBreaks", "customProperties", "cellWatches", "ignoredErrors", "smartTags", "drawing", "legacyDrawing", "legacyDrawingHF", "picture", "oleObjects", "controls", "webPublishItems", "tableParts", "extLst"]
STYLE_ORDER = ["numFmts", "fonts", "fills", "borders", "cellStyleXfs", "cellXfs", "cellStyles", "dxfs", "tableStyles", "colors", "extLst"]
FORMULA_TOKEN = re.compile(r"(?:SUM|SUBTOTAL|MIN|MAX|IF|ABS|\$?[A-Z]{1,3}\$?[1-9]\d*|\d+(?:\.\d+)?|[\s():,+<>*/=-])+")
SPREADSHEET_ERRORS = re.compile(r"#{3,}|#(?:REF!|VALUE!|NAME\?|DIV/0!|NUM!|NULL!|N/A)")
BRIEF_BOUNDARIES = ((4607, "T1"), (4608, "T5"), (8191, "T5"), (8192, None))
STRIPPED_KPI_ROLES = ("html_workbench", "trace_view", "agent_brief", "report_json", "xlsx_compat")
VIEWPORTS = ((1440, 900), (1280, 800))
KPI_CELLS = {
    "step_span_ns": "B14", "step_l_star_ns": "B20", "idle_or_wait_ns": "B24", "step_conservation_err_ns": "B35",
    "goodput_tps_per_allocated_die": "B18", "cube_mfu_pct": "B28", "vec_mfu_pct": "B29", "hbm_mbu_pct": "B30",
}
NS_PER_MS = 1_000_000
NUMERIC_COLUMN_PADDING = 2.5


class VerificationError(ValueError):
    """One of the export contracts failed."""


def require(condition: object, message: str) -> None:
    if not condition:
        raise VerificationError(message)


def _forbid_evaluation(*_args, **_kwargs):
    raise VerificationError("REQ_SIM_046_LIVE_EVAL_FORBIDDEN")


@contextmanager
def disable_evaluation():
    # Patch both the implementation and the binding imported by the spine.
    with (
        patch.object(evaluator, "evaluate_plan", _forbid_evaluation),
        patch.object(spine, "evaluate_physical_plan", _forbid_evaluation),
        patch.object(spine.CanonicalOriginSpine, "evaluate", _forbid_evaluation),
    ):
        yield


def build_fixture(*, admission_mode: SimulationAdmissionMode) -> ExportBundle:
    tier = (
        "certified_shipping"
        if admission_mode == SimulationAdmissionMode.CERTIFIED_SHIPPING
        else "structural_probe"
    )
    spec = SimulationSpec(
        model="qwen3-8b",
        hardware=HardwareTarget(sku="Ascend910_9392", num_devices=1),
        parallel=ParallelSpec(tp=1),
        expert=ExpertOverrides(layers=1),
        admission_tier=tier,
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    step = resolve_step(scenario, DecodeRequest(bs=1, ctx=2048))
    compiled = admit_and_compile_step(step, evaluate=False)
    bridge_req = compiled.build_result.bridge.request
    origin, execution = record_plan_execution(compiled.physical_plan, scope=bridge_req.scope)
    modeling = build_modeling_report(execution)
    bundle = project_sealed_winner(
        origin, compiled.physical_plan, bridge_req, model_name="qwen3-8b",
    )
    if not bundle.modeling_report.present:
        bundle = replace(bundle, modeling_report=Slot.of(modeling))
    kpis = require_step_kpis(bundle)
    span = kpis.step_span_ns
    model = bundle.modeling_report.value
    require(model.t_sim_ns == span and model.origin_receipt_sha256 == bundle.origin_receipt_sha256,
            "The origin and its modeling report must be recorded together")
    require(model.bounds.gaps.total_ns + model.bounds.l_hw_global_ns == span,
            "Modeling gaps must account for the full distance to the hardware bound")
    points = (
        SlaRampPoint(1, span, scalar_present(0.6), scalar_present(0.65), 1300, 800_000_000, True, True, "hbm"),
        SlaRampPoint(2, 1_500_000, scalar_present(1.4), scalar_present(1.5), 1500, 850_000_000, False, True, "hbm"),
        SlaRampPoint(5, 850_000, scalar_present(0.8), scalar_present(0.85), 2500, 950_000_000, True, True, "hbm"),
    )
    ramp = SlaRampSeries("decode", "tpot_ms", 1.0, points, 1, 5, 5, 5, False, ((3, 4),))
    op = next(
        row for row in bundle.operators
        if row.flops and (row.abi_invocation.present or row.implementation) and (row.dur_ns > 1 or row.dur_us > 0.0)
    )
    op_dur_ns = op.dur_ns if op.dur_ns > 1 else max(2, round(op.dur_us * NS_PER_US))
    split = op_dur_ns // 2
    key = (op.occurrence.replica, op.occurrence.stage, op.occurrence.rank.value_or(0), op.occurrence.op_id)
    schedule = KernelPipelineSchedule(key, op_dur_ns, (
        PipeSpan("aic_mte2", "service", RationalTick(0), RationalTick(split)),
        PipeSpan("aic_cube", "service", RationalTick(split), RationalTick(op_dur_ns)),
    ), sync_edges=(PipeSyncEdge(0, 1, "HardEvent_SetWaitFlag"),))
    op_symbol = op.abi_invocation.value.symbol if op.abi_invocation.present else op.implementation
    card = KernelDesignCard(op.family, op_symbol, "tile_rebalance", op.dur_us,
                            op.dur_us, 0, 0, "AscendC", "proposed_unvalidated", "Check tiling balance")
    ledger = NonKernelRecordLedger((NonKernelRecord(
        "event_wait", "EVENT_WAIT", "gate", 0, 0, 0, 0, 0, "", 0, 0, "unmatched",
    ),))
    launch_delay_ns = 200
    issue_ns = round(op.start_us * NS_PER_US)
    timed_op = replace(
        op, pipeline_schedule=Slot.of(schedule), capture_segment_id="gate-graph-segment",
        host_submit_ns=issue_ns - launch_delay_ns, descriptor_issue_ns=issue_ns,
    )
    return replace(
        bundle, stack_label="Neutral Stack", sla_ramp=Slot.of(ramp),
        operators=tuple(timed_op if row is op else row for row in bundle.operators),
        variable_length_tax=Slot.of(VariableLengthTaxReceipt("unavailable", "No matched variable-length workload")),
        framework_capability_gaps=(CapabilityGap("gate", "STACK_ADAPTER_UNSHIPPED", "framework_target",
                                                "sim_core", "", "future_tile", "No target tile receipt",
                                                severity="advisory", blocking_shipping=False),),
        kernel_design_cards=(card,), non_kernel_ledger=Slot.of(ledger),
    )


def write_report(bundle: ExportBundle, path: Path) -> None:
    surface = project_export_surface(bundle)
    report = {**project_export_summary(surface), "kpi_receipt": require_step_kpis(surface)}
    atomic_write_bytes(path, canonical_bytes(json_payload(report)))


def export_generation(bundle: ExportBundle, output: Path):
    destinations = {role: output / name for role, name in ARTIFACTS.items()}

    def render(staging):
        files = {role: staging / name for role, name in ARTIFACTS.items()}
        workbook = export_bilingual_workbooks(bundle, files["xlsx_compat"])
        for artifact in workbook.artifacts:
            payload = files[artifact.role].read_bytes()
            require(sha256(payload).hexdigest() == artifact.sha256, f"Workbook digest mismatch {artifact.role}")
        export_html_workbench(bundle, files["html_workbench"], lang="zh")
        write_trace(prepare_trace(bundle), files["trace_view"])
        files["non_kernel_ledger_json"], = staging.glob("non_kernel_ledger.*.json")
        export_agent_brief(build_agent_brief_v2(bundle), files["agent_brief"])
        write_report(bundle, files["report_json"])
        return files

    with disable_evaluation():
        started = monotonic()
        receipt = export.publish_artifact_set(plan_artifact_set(destinations, out_dir=Override.of(output)), render)
    require(receipt.status == "published", f"Artifact publication failed {receipt.failed_roles}")
    require(monotonic() - started < 5, "Dual workbook and HTML export exceeded 5 seconds")
    return receipt


def _expect_contract_error(callback, code: str) -> None:
    try:
        callback()
    except ExportContractError as error:
        require(code in str(error), f"Expected {code}, got {error}")
    except (AttributeError, TypeError) as error:
        raise VerificationError(f"Expected {code}, got {type(error).__name__}: {error}") from error
    else:
        raise VerificationError(f"Expected {code}")


def verify_stripped_kpi(bundle: ExportBundle, output: Path, role: str) -> None:
    broken = replace(require_step_kpis(bundle))
    object.__delattr__(broken, "step_span_ns")
    stripped = replace(bundle, kpi_receipt=Slot.of(broken))
    if role == "agent_brief":
        _expect_contract_error(lambda: build_agent_brief_v2(stripped), "EXPORT_STEP_KPI_RECEIPT_REQUIRED")
        return
    renderer = {
        "html_workbench": export_html_workbench, "xlsx_compat": export_bilingual_workbooks,
        "trace_view": lambda b, p: write_trace(prepare_trace(b), p), "report_json": write_report,
    }[role]
    target = output / ARTIFACTS[role]
    _expect_contract_error(lambda: renderer(stripped, target), "EXPORT_STEP_KPI_RECEIPT_REQUIRED")
    require(not any(output.iterdir()), f"Stripped receipt published files for {role}")


def verify_brief_boundary(bundle: ExportBundle, size: int, tier: str | None) -> None:
    # Use a mandatory UTF-8 field so compaction cannot delete the boundary payload.
    minimal = replace(bundle, recommended_checkpoint=EMPTY_SLOT, dual_track_bounds=EMPTY_SLOT,
                      modeling_report=EMPTY_SLOT, comparison_decision=EMPTY_SLOT)
    overhead = len(encode_agent_brief(build_agent_brief_v2(minimal, run_id="x"))) - 1
    count, remainder = divmod(size - overhead, len("测".encode()))
    run_id = "测" * count + "x" * remainder
    if tier is None:
        _expect_contract_error(lambda: build_agent_brief_v2(minimal, run_id=run_id),
                               "AGENT_BRIEF_REQUIRED_FIELDS_EXCEED_BUDGET")
        return
    brief = build_agent_brief_v2(minimal, run_id=run_id)
    require(len(encode_agent_brief(brief)) == size and brief["run_id"] == run_id,
            f"agent_brief/2 UTF-8 boundary {size} changed")
    require(brief["compaction_receipt"]["tier_applied"] == tier, f"Wrong compaction tier at {size} bytes")


def infeasible_bundle(bundle: ExportBundle) -> ExportBundle:
    return replace(bundle, schema=EXPORT_BUNDLE_SCHEMA, kpi_receipt=EMPTY_SLOT, operators=(),
                   infeasible_receipt=Slot.of(InfeasibleDiagnosticReceipt(
        "insufficient_hbm", (1, 2), Slot.of(100), Slot.of(64), Slot.of(4), "rerun --dies 4",
    )))


def verify_infeasible(bundle: ExportBundle, output: Path) -> None:
    path = output / "infeasible_brief.json"
    export_agent_brief(build_agent_brief_v2(bundle), path)
    brief = json.loads(path.read_bytes())
    require(brief["domain_outcome"] == brief["status"] == "infeasible" and brief["kpis"] is None
            and brief["top_bottlenecks"] == [] and brief["unavailable_reason"] == "pre_eval_infeasible",
            "Infeasible brief leaked evaluated metrics")
    require(brief["infeasible_receipt"] == json_payload(bundle.infeasible_receipt), "Infeasible diagnostic mismatch")


def verify_terms(text: str) -> None:
    # The DiT term 编解码 is permitted, including its 解码 substring.
    prose = text.replace("编解码", "")
    found = [term for term in BANNED_ZH_TECH_TRANSLATIONS if term in prose]
    require(not found, f"BANNED_ZH_TECH_TRANSLATIONS found {found}")


def _names(node: ast.AST) -> set[str]:
    return {
        item.id if isinstance(item, ast.Name) else item.attr
        for item in ast.walk(node) if isinstance(item, (ast.Name, ast.Attribute))
    }


def verify_export_ast(path: Path) -> None:
    """Reject raw KPI math and live evaluation in serialization functions."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = ast.unparse(node.func).rsplit(".", 1)[-1]
            if func in {"utilization_pcts", "cube_peak_for_dtype"}:
                raise VerificationError(f"REQ-SIM-046 {path.name}:{node.lineno} calls {func}")
            if func == "max":
                fields = _names(node)
                require(not (any("hbm_write" in field for field in fields) and any("mte3" in field for field in fields)),
                        f"REQ-SIM-046 {path.name}:{node.lineno} recomputes workspace")
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.FloorDiv)):
            has_work = any(re.search(r"flops|vector_ops|hbm_(?:read|write|total|bytes)|link_bytes", value)
                           for value in _names(node.left))
            require(not (has_work and any("peak" in name for name in _names(node.right))),
                    f"REQ-SIM-046 {path.name}:{node.lineno} normalizes raw work by hardware peak")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
            node.name.startswith(("_render", "export_", "_emit", "_export"))
        ):
            calls = {ast.unparse(call.func).rsplit(".", 1)[-1] for call in ast.walk(node) if isinstance(call, ast.Call)}
            require(not calls & {"StepRequest", "evaluate_origin", "evaluate_plan", "evaluate_physical_plan", "evaluate_step"},
                    f"REQ-SIM-046 {path.name}:{node.lineno} evaluates in {node.name}")


def verify_export_math() -> None:
    sim = ROOT / "mindie_agent/sim"
    for path in (*sorted((sim / "export").glob("*.py")), sim / "cli/render.py", sim / "reporting.py"):
        verify_export_ast(path)


def _run_cli(arguments: tuple[str, ...], output: Path) -> str:
    python_path = os.environ.get("PYTHONPATH")
    checkout_path = os.pathsep.join((str(ROOT), python_path)) if python_path else str(ROOT)
    result = run_owned(ProcessSpec(
        (sys.executable, "-m", "mindie_agent", "sim", *arguments),
        Deadline.from_timeout(45), cwd=output, env_overrides=(("PYTHONPATH", checkout_path),),
    ))
    if result.exit_code != 0 or result.timed_out:
        detail = (result.stderr or result.stdout).decode(errors="replace").strip()
        outcome = "timed out" if result.timed_out else f"exited {result.exit_code}"
        raise VerificationError(f"mindie sim {arguments[0]} {outcome}. {detail}")
    return result.stdout.decode(encoding="utf-8", errors="replace")


def verify_cli_html(output: Path) -> None:
    raw = _run_cli(
        (
            "predict", "--model", "qwen3-8b", "--sku", "Ascend910_9392",
            "--layers", "1", "--ctx", "2048", "--admission-tier", "structural_probe", "--json",
        ),
        output,
    )
    payload = json.loads(raw)
    require(payload.get("ok") is True, "Clean-sheet sim predict --json did not return ok=true")
    bundle = build_fixture(admission_mode=SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE)
    target = output / "report.html"
    export_html_workbench(bundle, target, lang="zh")
    require(target.is_file() and not list(output.glob("*.xlsx")), "HTML-only export did not publish HTML alone")
    Workbench(target.read_text(encoding="utf-8"))


def verify_cli_xlsx(output: Path) -> None:
    spec_path = output / "spec.json"
    target = output / "report.xlsx"
    spec = SimulationSpec(
        model="qwen3-8b",
        hardware=HardwareTarget(sku="Ascend910_9392", num_devices=1),
        parallel=ParallelSpec(tp=1),
        expert=ExpertOverrides(layers=1),
        admission_tier="structural_probe",
    )
    atomic_write_bytes(spec_path, canonical_bytes(spec.to_dict()))
    bundle = build_fixture(admission_mode=SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE)
    export_bilingual_workbooks(bundle, target)
    paths = [target, output / "report_en.xlsx", output / "report_zh.xlsx"]
    require(all(path.is_file() for path in paths), "Bilingual export did not publish all three workbook paths")
    digests = [sha256(path.read_bytes()).hexdigest() for path in paths]
    require(digests[0] == digests[1] != digests[2], "Workbook alias and locales have incorrect digests")


def _xml(book: ZipFile, path: str) -> ET.Element:
    return ET.fromstring(book.read(path))


def _find(node: ET.Element, path: str) -> ET.Element:
    found = node.find(path, NS)
    require(found is not None, f"Missing XML element {path}")
    return found


def _rels(book: ZipFile, part: str) -> dict[str, str]:
    path = PurePosixPath(part)
    rels = _xml(book, str(path.parent / "_rels" / f"{path.name}.rels"))
    targets = {}
    for rel in rels:
        target = rel.attrib["Target"]
        require(rel.get("TargetMode") != "External", f"External workbook relationship {target}")
        targets[rel.attrib["Id"]] = target.lstrip("/") if target.startswith("/") else normpath(str(path.parent / target))
    return targets


def _sheet_parts(book: ZipFile) -> dict[str, str]:
    part = "xl/workbook.xml"
    targets = _rels(book, part)
    return {sheet.attrib["name"]: targets[sheet.attrib[f"{{{NS_REL_DOC}}}id"]]
            for sheet in _xml(book, part).findall("s:sheets/s:sheet", NS)}


def _local_tag(node: ET.Element) -> str:
    return node.tag.rsplit("}", 1)[-1]


def _shared_strings(book: ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in book.namelist():
        return []
    return ["".join(t.text or "" for t in item.findall(".//s:t", NS)) for item in _xml(book, "xl/sharedStrings.xml")]


def _cells(sheet: ET.Element) -> dict[str, ET.Element]:
    return {cell.attrib["r"]: cell for cell in sheet.findall("s:sheetData/s:row/s:c", NS)}


def _numeric_cells(sheet: ET.Element) -> dict[str, str]:
    return {addr: value for addr, cell in _cells(sheet).items()
            if cell.get("t", "n") == "n" and (value := cell.findtext("s:v", namespaces=NS)) is not None}


def _cell_text(cell: ET.Element, strings: list[str]) -> str | None:
    value = cell.findtext("s:v", namespaces=NS)
    if cell.get("t") == "s" and value is not None:
        return strings[int(value)]
    if cell.get("t") == "inlineStr":
        return "".join(t.text or "" for t in cell.findall(".//s:t", NS))
    if cell.get("t") == "b" and value is not None:
        return "TRUE" if value == "1" else "FALSE"
    return value


def _chart_parts(book: ZipFile) -> list[str]:
    return sorted(name for name in book.namelist() if re.fullmatch(r"xl/charts/chart\d+\.xml", name))


def verify_workbook_parity(en: Path, zh: Path, bundle: ExportBundle) -> None:
    kpis = require_step_kpis(bundle)
    with ZipFile(en) as english, ZipFile(zh) as chinese:
        sheets = _sheet_parts(english)
        zh_sheets = _sheet_parts(chinese)
        expected_zh = {_ZH_SHEETS.get(name, name): path for name, path in sheets.items()}
        require(expected_zh == zh_sheets, "Bilingual worksheet identities changed")
        for name, path in sheets.items():
            en_values = _numeric_cells(_xml(english, path))
            zh_values = _numeric_cells(_xml(chinese, path))
            require(en_values == zh_values, f"Bilingual raw <v> mismatch in {name}")
        summary = _numeric_cells(_xml(english, sheets[SHEET_SUMMARY]))
        for field, address in KPI_CELLS.items():
            expected = getattr(kpis, field)
            actual = Decimal(summary[address])
            if field in {"step_span_ns", "step_l_star_ns"}:
                require(actual * NS_PER_MS == expected, f"Workbook nanoseconds changed for {field}")
            elif field.endswith("_ns"):
                require(actual == expected, f"Workbook {field} changed")
            else:
                require(math.isclose(float(actual), expected, rel_tol=0, abs_tol=1e-6), f"Workbook {field} changed")
        require(_chart_parts(english) == _chart_parts(chinese), "Bilingual chart inventories changed")
        for name in _chart_parts(english):
            caches = ".//c:numCache"
            require([ET.tostring(x) for x in _xml(english, name).findall(caches, NS)] ==
                    [ET.tostring(x) for x in _xml(chinese, name).findall(caches, NS)],
                    f"Bilingual numeric chart cache mismatch in {name}")
        for book in (english, chinese):
            strings = _shared_strings(book)
            chart_labels = [node.text or "" for path in _chart_parts(book) for node in _xml(book, path).iter()
                            if node.tag in {f"{{{NS_CHART}}}v", f"{{{NS_DRAWING_MAIN}}}t"}]
            verify_terms("\n".join(strings + chart_labels))
        require(_shared_strings(english) != _shared_strings(chinese), "Workbook locale has no effect")


def _read_trace(path: Path):
    require(path.stat().st_size < 25_000_000, "Trace exceeds the 25 MB limit")
    return json.loads(path.read_bytes())


def trace_metadata(events):
    metadata, = (event for event in events if event["name"] == "mindie_sim_run_metadata")
    return metadata["args"]


def verify_generation(output: Path, receipt) -> None:
    pointer = json.loads((output / "latest_manifest.json").read_bytes())
    generation = Path(receipt.generation_dir)
    require(generation == output / ".runs" / receipt.run_id and pointer["run_id"] == receipt.run_id,
            "Latest manifest references a different generation")
    manifest_path = output / pointer["manifest"]
    require(manifest_path.parent == generation, "Manifest escaped the immutable generation")
    manifest = json.loads(manifest_path.read_bytes())
    data = []
    require({item["role"] for item in manifest["artifacts"]} == {*ARTIFACTS, "non_kernel_ledger_json"},
            "Unexpected generation roles")
    for item in manifest["artifacts"]:
        name = item["rel_path"]
        require(Path(name).name == name, f"Invalid generation member {name}")
        content = (generation / name).read_bytes()
        require(len(content) == item["bytes_written"] and sha256(content).hexdigest() == item["sha256"],
                f"Generation digest mismatch {name}")
        require(content == (output / name).read_bytes(), f"Alias diverged from generation {name}")
        if item["role"] != "agent_brief":
            data.append(item)
    brief = json.loads((output / ARTIFACTS["agent_brief"]).read_bytes())
    require(brief["run_id"] == receipt.run_id and brief["data_manifest_sha256"] == manifest["data_manifest_sha256"] ==
            sha256(canonical_bytes(data)).hexdigest(), "Generation data→brief→manifest digest mismatch")
    require((output / "report.xlsx").read_bytes() == (output / "report_en.xlsx").read_bytes(),
            "Compatibility workbook differs from English canonical workbook")


class Workbench(HTMLParser):
    """Read public HTML fields and reject resources outside the offline document."""

    def __init__(self, source: str):
        super().__init__()
        self.kpis: dict[str, str] = {}
        self.payload = ""
        self.svgs: list[ET.Element] = []
        self._kpi = None
        self._capture = ""
        self.feed(source)
        self.close()
        for match in re.finditer(r"<svg\b.*?</svg>", source, re.S):
            self.svgs.append(ET.fromstring(match[0]))
        styles = re.findall(r"<style\b[^>]*>(.*?)</style>", source, re.S | re.I)
        for style in styles:
            self._check_css(style)

    @staticmethod
    def _check_url(value: str) -> None:
        require(value.strip().lower().startswith(("#", "data:")), f"External HTML resource {value}")

    @classmethod
    def _check_css(cls, value: str) -> None:
        require(not re.search(r"@import\b", value, re.I), "Offline HTML contains a CSS import")
        for url in re.findall(r"url\(([^)]*)\)", value, re.I):
            cls._check_url(url.strip().strip("'\""))

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        for name, value in attrs:
            if name in {"src", "href", "xlink:href", "poster", "action", "formaction", "data", "background"} and value:
                self._check_url(value)
            if name == "style" and value:
                self._check_css(value)
        require(not attributes.get("srcset") and not attributes.get("ping"), "Offline HTML contains network attributes")
        require(attributes.get("http-equiv", "").lower() != "refresh", "Offline HTML contains an automatic redirect")
        if "data-kpi" in attributes:
            self._kpi = attributes["data-kpi"]
        if tag == "strong" and self._kpi:
            self._capture = "kpi"
            self.kpis[self._kpi] = ""
        if tag == "script" and attributes.get("id") == "workbench-data":
            self._capture = "json"

    def handle_endtag(self, tag):
        if tag in {"script", "strong"}:
            self._capture = ""
        if tag == "div":
            self._kpi = None

    def handle_data(self, data):
        if self._capture == "kpi":
            self.kpis[self._kpi] += data
        if self._capture == "json":
            self.payload += data


def verify_parity(bundle: ExportBundle, output: Path, receipt) -> None:
    verify_generation(output, receipt)
    verify_workbook_parity(output / "report_en.xlsx", output / "report_zh.xlsx", bundle)
    expected = json_payload(require_step_kpis(project_export_surface(bundle)))
    report = json.loads((output / "report.json").read_bytes())
    brief_path = output / "agent_brief.json"
    brief = json.loads(brief_path.read_bytes())
    require(brief["schema"] == "mindie-sim.agent-brief/2" and brief_path.stat().st_size < 4608,
            "Canonical agent_brief/2 exceeds CI budget or changed schema")
    require(report["kpi_receipt"] == brief["kpis"] == expected, "Raw report/brief KPI parity failed")
    for artifact in (report, brief):
        require(artifact["origin_receipt_sha256"] == bundle.origin_receipt_sha256 != "", "Origin digest mismatch")
    require(expected["step_conservation_err_ns"] == 0 and expected["step_span_ns"] == expected["idle_or_wait_ns"] + sum(
        expected[f"exposed_{bucket}_ns"] for bucket in ("cube", "vector", "hbm", "comm", "aicpu", "host_bubble")
    ), "Sealed KPI receipt does not conserve nanoseconds")
    meta = trace_metadata(_read_trace(output / "trace_view.json"))
    for key in ("step_span_ns", "idle_or_wait_ns", "step_l_star_ns", "step_conservation_err_ns"):
        require(type(meta[key]) is int and meta[key] == expected[key], f"Trace raw parity failed for {key}")
    source = (output / "report.html").read_text(encoding="utf-8")
    verify_terms(source)
    html = Workbench(source)
    payload = json.loads(html.payload)
    require(payload["step_conservation_err_ns"] == 0 and payload["walls"] == {
        name: value for name, value in brief["walls"].items() if name.startswith("b_")
    }, "HTML machine metadata differs from sealed brief")
    for lang in ("en", "zh"):
        for term in POSITIVE_LABELS:
            require(payload["labels"][lang].get(term.lower()) == term and f">{term}<" in source,
                    f"Missing canonical English label {term} ({lang})")
    fields = {"step_span_ns", "tpot_tail_ctx_ms", "goodput_tps_per_allocated_die",
              "cube_mfu_pct", "vec_mfu_pct", "hbm_mbu_pct"}
    require(html.kpis.keys() == fields, "HTML KPI tiles changed")
    for key, display in html.kpis.items():
        raw = expected[key]
        if raw is None:
            require(display == "—", f"HTML invented a value for {key}")
        else:
            value = raw / NS_PER_MS if key == "step_span_ns" else raw
            precision = 4 if key.endswith("_pct") else 6
            require(Decimal(display) == Decimal(f"{value:.{precision}f}"), f"HTML display rounding changed for {key}")


def _cell_coordinate(address: str) -> tuple[int, int]:
    match = re.fullmatch(r"\$?([A-Z]{1,3})\$?([1-9]\d*)", address)
    require(match is not None, f"Invalid cell address {address}")
    col = 0
    for letter in match[1]:
        col = col * 26 + ord(letter) - ord("A") + 1
    return int(match[2]), col


def _rectangle(ref: str) -> tuple[int, int, int, int]:
    start, _, end = ref.partition(":")
    r1, c1 = _cell_coordinate(start)
    r2, c2 = _cell_coordinate(end or start)
    require(r1 <= r2 and c1 <= c2, f"Invalid worksheet range {ref}")
    return r1, c1, r2, c2


def _intersects(left, right) -> bool:
    r1, c1, r2, c2 = left
    a1, b1, a2, b2 = right
    return r1 <= a2 and a1 <= r2 and c1 <= b2 and b1 <= c2


def _check_order(node: ET.Element, order: list[str]) -> None:
    tags = [_local_tag(child) for child in node]
    require(all(tag in order for tag in tags), f"Unknown ECMA-376 element in {_local_tag(node)} {tags}")
    require(tags == sorted(tags, key=order.index), f"ECMA-376 {_local_tag(node)} order violation {tags}")


def verify_worksheet(sheet: ET.Element) -> None:
    _check_order(sheet, SHEET_ORDER)
    filter_node = sheet.find("s:autoFilter", NS)
    if filter_node is not None:
        filter_range = _rectangle(filter_node.attrib["ref"])
        for merge in sheet.findall("s:mergeCells/s:mergeCell", NS):
            ref = merge.attrib["ref"]
            require(not _intersects(filter_range, _rectangle(ref)), f"autoFilter intersects mergeCell {ref}")
    for view in sheet.findall("s:sheetViews/s:sheetView", NS):
        pane = view.find("s:pane", NS)
        if pane is not None and pane.get("state") == "frozen":
            require(any(sel.get("pane") == pane.get("activePane") for sel in view.findall("s:selection", NS)),
                    "Frozen worksheet pane has no matching selection")
    column_widths = [
        (int(col.attrib["min"]), int(col.attrib["max"]), float(col.attrib["width"]))
        for col in sheet.findall("s:cols/s:col", NS)
    ]
    for address, cell in _cells(sheet).items():
        require(cell.get("t") != "e", f"Excel error in {address}")
        value = cell.findtext("s:v", namespaces=NS)
        formula = cell.findtext("s:f", namespaces=NS)
        if formula is not None:
            require(value, f"Missing formula cache {address}")
            require(FORMULA_TOKEN.fullmatch(formula), f"Formula exceeds the workbook projection scope {address}: {formula}")
        if cell.get("t", "n") == "n" and value is not None:
            _, column = _cell_coordinate(address)
            width = min((width for first, last, width in column_widths if first <= column <= last), default=0.0)
            number = int(value) if re.fullmatch(r"[+-]?\d+", value) else float(value)
            formatted = _formatted_number(number, int(cell.get("s", "0")))
            minimum = len(formatted) + NUMERIC_COLUMN_PADDING
            require(width >= minimum, f"Numeric column width at {address} is {width:g}, needs {minimum:g}")


def _verify_drawing(book: ZipFile, part: str, sheet: ET.Element) -> None:
    drawing = sheet.find("s:drawing", NS)
    if drawing is None:
        return
    path = _rels(book, part)[drawing.attrib[f"{{{NS_REL_DOC}}}id"]]
    anchors = []
    for anchor in _xml(book, path).findall("xdr:twoCellAnchor", NS):
        start = _find(anchor, "xdr:from")
        end = _find(anchor, "xdr:to")
        # A positive end offset extends the anchor into that row or column.
        last_row = int(_find(end, "xdr:row").text) + (int(end.findtext("xdr:rowOff", "0", NS) or "0") > 0)
        last_col = int(_find(end, "xdr:col").text) + (int(end.findtext("xdr:colOff", "0", NS) or "0") > 0)
        anchors.append((int(_find(start, "xdr:row").text) + 1, int(_find(start, "xdr:col").text) + 1,
                        last_row, last_col))
    require(all(not _intersects(left, right) for left, right in combinations(anchors, 2)), f"Overlapping charts in {part}")
    for addr in _cells(sheet):
        row, col = _cell_coordinate(addr)
        require(all(not _intersects((row, col, row, col), anchor) for anchor in anchors),
                f"Chart covers data cell {part}:{addr}")


def verify_chart_caches(book: ZipFile) -> None:
    """Resolve chart references through workbook relationships and compare every point."""
    strings = _shared_strings(book)
    sources = {name: {_cell_coordinate(addr): _cell_text(cell, strings)
                      for addr, cell in _cells(_xml(book, path)).items()}
               for name, path in _sheet_parts(book).items()}
    chart_parts = _chart_parts(book)
    require(len(chart_parts) >= 3, "Workbook requires at least three native charts")
    for path in chart_parts:
        chart = _xml(book, path)
        refs = [(kind, ref) for kind in ("num", "str") for ref in chart.findall(f".//c:{kind}Ref", NS)]
        require(any(kind == "num" for kind, _ in refs), f"Chart has no numeric source {path}")
        for kind, ref in refs:
            formula = _find(ref, "c:f").text
            name, sep, address = formula.rpartition("!")
            require(sep and name, f"Chart requires an explicit source sheet {formula}")
            if name.startswith("'") and name.endswith("'"):
                name = name[1:-1].replace("''", "'")
            require(name in sources, f"Chart points to a missing worksheet {formula}")
            r1, c1, r2, c2 = _rectangle(address)
            require(r1 == r2 or c1 == c2, f"Chart source is two-dimensional {formula}")
            values = [sources[name].get((row, col)) for row in range(r1, r2 + 1) for col in range(c1, c2 + 1)]
            expected = {i: value for i, value in enumerate(values) if value not in (None, "")}
            cache = _find(ref, f"c:{kind}Cache")
            points = cache.findall("c:pt", NS)
            actual = {int(point.attrib["idx"]): _find(point, "c:v").text for point in points}
            count = int(_find(cache, "c:ptCount").attrib["val"])
            if kind == "num":
                expected = {i: Decimal(value) for i, value in expected.items()}
                actual = {i: Decimal(value) for i, value in actual.items()}
            require(count == len(values) and len(points) == len(actual) and actual == expected,
                    f"Stale chart {kind}Cache in {path} for {formula}")


def verify_workbook_xml(path: Path) -> None:
    with ZipFile(path) as book:
        require(book.testzip() is None, f"Invalid OOXML archive {path}")
        for part in _sheet_parts(book).values():
            verify_worksheet(_xml(book, part))
        _check_order(_xml(book, "xl/styles.xml"), STYLE_ORDER)
        verify_chart_caches(book)


def verify_chart_layout(path: Path) -> None:
    with ZipFile(path) as book:
        for part in _sheet_parts(book).values():
            _verify_drawing(book, part, _xml(book, part))


def verify_openpyxl(path: Path) -> None:
    from openpyxl import load_workbook

    with ZipFile(path) as book:
        formatting_counts = {
            name: len(_xml(book, part).findall("s:conditionalFormatting", NS))
            for name, part in _sheet_parts(book).items()
        }
    with warnings.catch_warnings(record=True) as emitted:
        warnings.simplefilter("always")
        workbook = load_workbook(path, data_only=False)
        try:
            cached = load_workbook(path, data_only=True)
            try:
                require(len(workbook.sheetnames) == len(cached.sheetnames), "openpyxl reload changed sheet count")
                require(sum(len(sheet._charts) for sheet in workbook) >= 3, "openpyxl lost workbook charts")
                require(any(sheet.freeze_panes for sheet in workbook), "openpyxl lost frozen panes")
                require(any(sheet.auto_filter.ref for sheet in workbook), "openpyxl lost worksheet filters")
                for sheet in workbook:
                    require(len(sheet.conditional_formatting) == formatting_counts[sheet.title],
                            f"openpyxl lost conditional formatting for {sheet.title}")
                    for row in sheet.iter_rows():
                        for cell in row:
                            if cell.data_type == "f":
                                require(cached[sheet.title][cell.coordinate].value is not None,
                                        f"openpyxl lost cached formula {sheet.title}:{cell.coordinate}")
            finally:
                cached.close()
        finally:
            workbook.close()
    require(not emitted, f"openpyxl emitted warnings loading {path.name}: {[str(item.message) for item in emitted]}")


def _trace_ns(value: float) -> int:
    return round(value * NS_PER_US)


def verify_trace(bundle: ExportBundle, path: Path) -> None:
    events = _read_trace(path)
    threads = [(event["pid"], event["tid"]) for event in events if event["name"] == "thread_name"]
    processes = [event for event in events if event["name"] == "process_name"]
    pids = {event["pid"]: event["args"]["name"] for event in processes}
    active = {(event["pid"], event["tid"]) for event in events if event["ph"] != "M"}
    require(set(threads) == active and len(threads) == len(active), "Trace has empty, duplicate or unregistered lanes")
    require(len(pids) == len(processes) and pids.keys() == {pid for pid, _ in active}, "Trace PID collision or dead PID")
    require(pids[0] == bundle.stack_label and pids[1] == "CANN Runtime / Host Dispatch", "Trace host PID labels changed")
    require("vllm-ascend" not in path.read_text(encoding="utf-8").lower(), "Trace leaks a stack-specific name")
    fixtures = bundle.operators
    allocator = TracePidAllocator(bundle.stack_label, (
        (op.occurrence.replica, op.occurrence.stage, op.occurrence.rank.value_or(0)) for op in fixtures
    ))
    for pid, name in pids.items():
        if pid not in {0, 1}:
            match = re.match(r"Device (\d+) · ", name)
            require(match and pid == TracePidAllocator.device_pid(int(match[1]), pid % 100), f"Invalid device PID {pid}")
    tasks = [event for event in events if "Task Id" in event["args"]]
    require(len(tasks) == len(fixtures), "Trace lost or fabricated Tier-A operator spans")
    expected_pipes = Counter()
    host_clocks = {(op.host_submit_ns, op.descriptor_issue_ns - op.host_submit_ns) for op in fixtures
                   if op.descriptor_issue_ns > op.host_submit_ns}
    for task_id, (op, event) in enumerate(zip(fixtures, tasks, strict=True), start=1):
        args = event["args"]
        start = _trace_ns(op.start_us)
        end = _trace_ns(op.start_us + op.dur_us)
        require(event["ph"] == "X" and (event["pid"], event["tid"]) == allocator.operator(op),
                f"Tier-A operator on wrong device lane {op.op_id}")
        require(args["Task Id"] == task_id and _trace_ns(event["ts"]) == start and _trace_ns(event["dur"]) == end - start,
                f"Tier-A span timing mismatch {op.op_id}")
        require(args["Sim Pred (us)"] == op.dur_us and args["HBM Total (B)"] == op.hbm_total_bytes,
                f"Tier-A raw operator values changed {op.op_id}")
        if op.pipeline_schedule.present:
            pid = allocator.device_pid(allocator.die(op), 50)
            for span in op.pipeline_schedule.value.spans:
                begin = round(op.start_us * NS_PER_US + span.start_tick.num_ns / span.start_tick.den)
                finish = round(op.start_us * NS_PER_US + span.end_tick.num_ns / span.end_tick.den)
                expected_pipes[pid, task_id, span.pipe, begin, finish - begin] += 1
    pipes = Counter()
    flows = defaultdict(dict)
    host_ends = {}
    runtime = sorted((event for event in events if event.get("cat") == "Runtime"), key=lambda event: event["ts"])
    timed_launches = set()
    for event in runtime:
        start, tid = _trace_ns(event["ts"]), event["tid"]
        require(event["pid"] == 1, "Runtime event escaped Host Dispatch")
        if event["ph"] == "X":
            duration = _trace_ns(event["dur"])
            require(duration > 0 and (start, duration) in host_clocks and event["args"]["host_timing"] == "sealed",
                    "Trace fabricated a host launch duration")
            require(host_ends.get(tid, 0) <= start, "Host launch spans overlap")
            host_ends[tid] = start + duration
            timed_launches.add((start, duration))
        else:
            require(event["ph"] == "i" and "dur" not in event, "Unmeasured host launch must be an instant")
    require(timed_launches == host_clocks and timed_launches, "Trace lost a launch with sealed clock evidence")
    for event in events:
        args = event["args"]
        require(event.get("dur", 0) >= 0, "Trace has negative duration")
        if event["ph"] == "X":
            require(event.get("cat") in {
                "Runtime", "Framework", "Kernel", "AICPU", "SDMA", "Communication",
                "MSTX_Layer", "MSTX_Subgraph", "DaVinci Pipe", "Overlap",
            }, f"Unrecognized duration lane {event.get('cat')}")
        if event.get("cat") == "DaVinci Pipe":
            require(event["ph"] == "X", "Tier-B pipe must have a measured span")
            pipes[event["pid"], args["task_id"], args["pipe"], _trace_ns(event["ts"]), _trace_ns(event["dur"])] += 1
        if event["ph"] == "C":
            require(len(args) == 1, "Trace combines independent hardware counters")
        if event["ph"] in {"s", "f"}:
            pair = flows[event["id"]]
            require(event["ph"] not in pair, "Duplicate flow endpoint")
            pair[event["ph"]] = event
    require(pipes == expected_pipes and pipes, "Trace lost or fabricated Tier-B DaVinci pipe spans")
    sync_count = 0
    for pair in flows.values():
        require(pair.keys() == {"s", "f"}, "Missing flow endpoint")
        start, end = pair["s"], pair["f"]
        require(start["name"] == end["name"] and start["ts"] <= end["ts"] and end["bp"] == "e", "Trace flow violates causality")
        if start["name"] == "HardEvent_SetWaitFlag":
            require(start["pid"] == end["pid"] and start["pid"] % 100 == 50, "HardEvent escaped an intra-kernel lane")
            sync_count += 1
        if start["name"] == "STARS_EventSync":
            require((start["pid"], start["tid"]) != (end["pid"], end["tid"]), "STARS flow must cross streams")
    require(sync_count == sum(len(op.pipeline_schedule.value.sync_edges) for op in fixtures if op.pipeline_schedule.present),
            "Missing or fabricated Tier-B pipe synchronization")
    meta = trace_metadata(events)
    reference = meta["non_kernel_ledger_ref"]
    require(Path(reference["rel_path"]).name == reference["rel_path"], "Trace ledger ref escapes the artifact directory")
    ledger = path.with_name(reference["rel_path"]).read_bytes()
    require(len(ledger) == reference["bytes_written"] and sha256(ledger).hexdigest() == reference["sha256"],
            "Trace ledger digest changed")
    require(json.loads(ledger) == json_payload(bundle.non_kernel_ledger), "Trace ledger content changed")
    require(meta["non_kernel_ledger_summary"]["record_count"] == len(bundle.non_kernel_ledger.value.records),
            "Trace ledger summary count changed")


def verify_static_html(path: Path, *, chart_count: int) -> None:
    html = Workbench(path.read_text(encoding="utf-8"))
    require(len(html.svgs) == chart_count, f"Unexpected SVG panel count in {path.name}")
    for svg in html.svgs:
        left, top, width, height = map(float, svg.attrib["viewBox"].split())
        require(width > 0 and height > 0 and svg.get("aria-label"), "SVG needs a visible, named viewBox")
        labels = svg.findall(".//text")
        require(labels and any(item.tag in {"rect", "path", "circle"} for item in svg.iter()), "Empty SVG chart")
        anchors = []
        for label in labels:
            x, y = float(label.attrib["x"]), float(label.attrib["y"])
            require(left <= x < left + width and top < y <= top + height, f"Clipped SVG label anchor {label.text}")
            anchors.append((x, y))
        require(len(set(anchors)) == len(anchors), "Duplicate SVG label anchors")


_BROWSER_GEOMETRY = """() => {
    const issues = [];
    if (document.documentElement.scrollWidth > innerWidth + 1) issues.push('horizontal page overflow');
    for (const svg of document.querySelectorAll('main svg')) {
        const view = svg.viewBox.baseVal;
        const labels = [...svg.querySelectorAll('text')].map(label => ({box: label.getBBox(), text: label.textContent}));
        const name = svg.getAttribute('aria-label');
        for (const [i, {box: a, text}] of labels.entries()) {
            if (a.x < view.x || a.y < view.y || a.x + a.width > view.x + view.width ||
                a.y + a.height > view.y + view.height) issues.push(`${name}: clipped label ${text}`);
            for (const {box: b, text: other} of labels.slice(i + 1)) {
                if (Math.min(a.x + a.width, b.x + b.width) > Math.max(a.x, b.x) &&
                    Math.min(a.y + a.height, b.y + b.height) > Math.max(a.y, b.y)) {
                    issues.push(`${name}: overlapping labels ${text} / ${other}`);
                }
            }
        }
    }
    return issues;
}"""


def _check_workbench_controls(page) -> None:
    page.locator('[data-lang="en"]').press("Enter")
    require(page.locator("html").get_attribute("lang") == "en", "Keyboard locale toggle failed")
    page.locator('[data-lang="zh"]').click()
    require(page.locator("html").get_attribute("lang") == "zh", "Chinese locale toggle failed")
    page.locator("#op-filter").fill("no-matching-bound-canary")
    require(page.locator("#ops tbody tr:visible").count() == 0, "Operator filter left nonmatching rows")
    page.locator("#op-filter").fill("")
    page.locator("#op-sort").select_option("time")
    times = page.locator("#ops tbody tr").evaluate_all("rows => rows.map(row => Number(row.dataset.time))")
    require(len(times) > 1 and times == sorted(times, reverse=True), "Operator exposure sort failed")
    page.locator("#roofline svg a").first.press("Enter")
    drawer = page.locator("#drawer[open]")
    require(drawer.is_visible() and "aclnn" in drawer.text_content(), "Roofline keyboard drawer lost ABI detail")
    page.keyboard.press("Escape")
    require(not drawer.is_visible(), "Workbench drawer cannot be dismissed with Escape")


def verify_browser(paths: list[Path], output: Path, *, required: bool) -> bool:
    try:
        from playwright.sync_api import Error as PlaywrightError
        from playwright.sync_api import sync_playwright
    except ModuleNotFoundError as error:
        if error.name not in {"playwright", "playwright.sync_api"}:
            raise
        require(not required, "Playwright is required. Install playwright and run python -m playwright install chromium")
        print("Layer 3 Chromium SKIP (Playwright missing; static HTML checks ran)")
        return False
    with sync_playwright() as playwright:
        executable = Path(playwright.chromium.executable_path)
        if not executable.is_file():
            chromium = which("chromium") or which("chromium-browser")
            require(chromium or not required, "Chromium is required. Run python -m playwright install chromium")
            if not chromium:
                print("Layer 3 Chromium SKIP (Chromium missing; static HTML checks ran)")
                return False
            executable = Path(chromium)
        try:
            browser = playwright.chromium.launch(executable_path=str(executable), headless=True, timeout=20_000)
        except PlaywrightError as error:
            detail = str(error).split("Call log:", 1)[0].strip()
            if required:
                raise VerificationError(f"Required Chromium could not launch. {detail}") from error
            print(f"Layer 3 Chromium SKIP (launch failed; static HTML checks ran). {detail}")
            return False
        try:
            for width, height in VIEWPORTS:
                _verify_browser_viewport(browser, paths, output, width, height)
        finally:
            browser.close()
    return True


def _verify_browser_viewport(browser, paths: list[Path], output: Path, width: int, height: int) -> None:
    blocked: list[str] = []
    errors: list[str] = []
    allowed = {path.resolve().as_uri() for path in paths}

    def route_request(route):
        url = route.request.url
        if url in allowed or url.startswith("data:"):
            route.continue_()
        else:
            blocked.append(url)
            route.abort()

    def record_console(message):
        if message.type == "error":
            errors.append(message.text)

    context = browser.new_context(viewport={"width": width, "height": height}, service_workers="block")
    try:
        context.route("**/*", route_request)
        page = context.new_page()
        page.set_default_timeout(5_000)
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("console", record_console)
        for path in paths:
            page.goto(path.resolve().as_uri(), wait_until="load")
            page.evaluate("document.fonts.ready")
            issues = page.evaluate(_BROWSER_GEOMETRY)
            require(not issues, f"{path.name} at {width}×{height}: {'; '.join(issues)}")
            page.screenshot(path=output / f"{path.stem}-{width}x{height}.png")
            if path.name == "report.html":
                _check_workbench_controls(page)
            require(not blocked and not errors, f"Offline browser errors for {path.name}: {blocked + errors}")
    finally:
        context.close()


def _run_renderer(argv: tuple[str, ...], directory: Path) -> bytes:
    result = run_owned(ProcessSpec(argv, Deadline.from_timeout(30), cwd=directory))
    require(result.exit_code == 0 and not result.timed_out and not result.stdout_truncated,
            f"{Path(argv[0]).name} failed (exit {result.exit_code}): {result.stderr.decode(errors='replace')}")
    return result.stdout


def verify_spreadsheet_text(text: str, name: str) -> None:
    found = sorted(set(SPREADSHEET_ERRORS.findall(text)))
    require(not found, f"Rendered spreadsheet {name} contains {found}")


def verify_libreoffice(workbooks: list[Path], output: Path, *, required: bool) -> bool:
    tools = {name: which(name) for name in ("soffice", "pdftotext", "pdftoppm")}
    if missing := [name for name, binary in tools.items() if not binary]:
        require(not required, f"Strict workbook rendering requires {', '.join(missing)} (LibreOffice Calc and Poppler)")
        print(f"Layer 3 LibreOffice SKIP (missing {', '.join(missing)}; workbook XML checks ran)")
        return False
    profile = (output / "libreoffice-profile").resolve().as_uri()
    _run_renderer((tools["soffice"], f"-env:UserInstallation={profile}", "--headless", "--convert-to", "pdf",
                   "--outdir", str(output), *(str(book) for book in workbooks)), output)
    for book in workbooks:
        pdf = output / f"{book.stem}.pdf"
        require(pdf.is_file(), f"LibreOffice produced no PDF for {book.name}")
        text = _run_renderer((tools["pdftotext"], "-layout", str(pdf), "-"), output).decode("utf-8")
        require(text.strip(), f"LibreOffice PDF has no extractable text for {book.name}")
        verify_spreadsheet_text(text, book.name)
        _run_renderer((tools["pdftoppm"], "-r", "96", "-png", str(pdf), str(output / book.stem)), output)
        pages = list(output.glob(f"{book.stem}-*.png"))
        require(len(pages) == text.count("\f") > 0 and all(page.stat().st_size for page in pages),
                f"LibreOffice PDF page rasterization incomplete for {book.name}")
    return True


def verify_workflow_docs(root: Path = ROOT) -> None:
    """Require the Sim architecture and CLI documentation in the checkout."""
    docs = root.resolve() / "docs"
    for required_doc in REQUIRED_SIM_DOCS:
        path = root / required_doc
        require(path.resolve().is_relative_to(docs) and path.is_file() and path.read_text(encoding="utf-8").strip(),
                f"Required Sim docs must resolve to nonempty in-repo documentation {required_doc}")


def verify_visuals(bundle: ExportBundle, output: Path, *, require_browser: bool, strict_visual: bool) -> tuple[bool, bool]:
    paths = [output / "report.html"]
    ramp = bundle.sla_ramp.value
    variants = (
        ("infeasible", infeasible_bundle(bundle), 0),
        ("single-point", replace(bundle, sla_ramp=Slot.of(replace(ramp, points=ramp.points[:1]))), 5),
        ("long-cjk", replace(bundle, model_name="模型推理性能分析" * 32), 6),
    )
    verify_static_html(paths[0], chart_count=6)
    with disable_evaluation():
        for name, variant, svg_count in variants:
            path = output / f"{name}.html"
            export_html_workbench(variant, path, lang="zh")
            verify_static_html(path, chart_count=svg_count)
            paths.append(path)
    browser = verify_browser(paths, output, required=require_browser or strict_visual)
    office = verify_libreoffice([output / "report_en.xlsx", output / "report_zh.xlsx"], output, required=strict_visual)
    return browser, office


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", default="1,2,3", help="Comma-separated layer numbers (default: 1,2,3)")
    parser.add_argument("--require-browser", action="store_true", help="Require Playwright and Chromium for layer 3")
    parser.add_argument("--strict-visual", action="store_true", help="Require Chromium, LibreOffice, Poppler and openpyxl")
    parser.add_argument("--docs-only", action="store_true", help="Verify required Sim documentation")
    args = parser.parse_args(argv)
    layers = set(args.layers.split(","))
    if not layers or layers - {"1", "2", "3"}:
        parser.error("--layers must contain only 1, 2, and 3")
    if (args.require_browser or args.strict_visual) and ("3" not in layers or args.docs_only):
        parser.error("Visual tool requirements need layer 3")
    try:
        if args.docs_only:
            verify_workflow_docs()
            print("Sim documentation PASS")
            return 0
        with TemporaryDirectory(prefix="mindie-sim-visual-") as temporary:
            output = Path(temporary).resolve()
            bundle = build_fixture(admission_mode=SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE)
            receipt = export_generation(bundle, output)
            failures: list[str] = []

            def check(name: str, callback: Callable[..., object], *params) -> None:
                try:
                    callback(*params)
                except TimeoutError:
                    raise
                except (OSError, ValueError) as error:
                    failures.append(f"{name}: {error}")
                    print(f"{name} FAIL: {error}", file=sys.stderr)
                else:
                    print(f"{name} PASS")

            if "1" in layers:
                check("Layer 1 sealed six-artifact parity", verify_parity, bundle, output, receipt)
                check("Layer 1 export AST", verify_export_math)
                with disable_evaluation():
                    for role in STRIPPED_KPI_ROLES:
                        invalid = output / f"stripped-{role}"
                        invalid.mkdir()
                        check(f"Layer 1 stripped KPI ({role})", verify_stripped_kpi, bundle, invalid, role)
                    check("Layer 1 infeasible brief", verify_infeasible, infeasible_bundle(bundle), output)
                    for size, tier in BRIEF_BOUNDARIES:
                        check(f"Layer 1 agent_brief/2 at {size} B", verify_brief_boundary, bundle, size, tier)
                for name, verify_cli in (("html", verify_cli_html), ("xlsx", verify_cli_xlsx)):
                    directory = output / f"cli-{name}"
                    directory.mkdir()
                    check(f"Layer 1 CLI {name}", verify_cli, directory)
            if args.strict_visual and find_spec("openpyxl") is None:
                failures.append("Strict workbook reload requires openpyxl")
                print(f"Layer 2 openpyxl FAIL: {failures[-1]}", file=sys.stderr)
            if "2" in layers:
                for workbook in (output / "report_en.xlsx", output / "report_zh.xlsx"):
                    check(f"Layer 2 OOXML and chart caches ({workbook.name})", verify_workbook_xml, workbook)
                    check(f"Layer 2 chart layout ({workbook.name})", verify_chart_layout, workbook)
                    if find_spec("openpyxl") is not None:
                        check(f"Layer 2 openpyxl reload ({workbook.name})", verify_openpyxl, workbook)
                    elif not args.strict_visual:
                        print(f"Layer 2 openpyxl SKIP ({workbook.name}: openpyxl missing; XML checks ran)")
                check("Layer 2 two-tier Ascend trace", verify_trace, bundle, output / "trace_view.json")
            if "3" in layers:
                try:
                    browser, office = verify_visuals(bundle, output, require_browser=args.require_browser,
                                                     strict_visual=args.strict_visual)
                except TimeoutError:
                    raise
                except (VerificationError, OSError) as error:
                    failures.append(f"Layer 3: {error}")
                    print(f"Layer 3 FAIL: {error}", file=sys.stderr)
                else:
                    print(f"Layer 3 {'PASS' if browser and office else 'PARTIAL'} (static HTML, "
                          f"Chromium {'PASS' if browser else 'SKIP'}, LibreOffice {'PASS' if office else 'SKIP'})")
            return int(bool(failures))
    except TimeoutError:
        raise
    except (ValueError, OSError) as error:
        print(f"SIM_EXPORT_VISUALS FAIL: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
