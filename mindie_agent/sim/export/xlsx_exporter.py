# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Prepare one canonical workbook and publish localized OOXML artifacts."""
from __future__ import annotations

import io
import re
import zipfile
from collections.abc import Mapping
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import Literal, Protocol, TypeGuard, runtime_checkable
from xml.sax.saxutils import escape, unescape

from mindie_agent.core.io import atomic_write_bytes
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.export_format import (
    BANNED_ZH_TECH_TRANSLATIONS,
    ArtifactDescriptor,
    ArtifactRole,
    ArtifactSetReceipt,
    plan_artifact_set,
    resolve_dual_output_paths,
)
from mindie_agent.sim.schema.json_wire import JsonTree, JsonValue, PlainJsonValue
from mindie_agent.sim.schema.report import (
    ComparisonRequest,
    ExportBundle,
    MacroModuleRow,
    XlsxProjection,
)
from mindie_agent.sim.schema.report import (
    WorkbookParts as WorkbookPartsView,
)
from mindie_agent.sim.schema.report import XlsxExportSummary as XlsxExportSummary
from mindie_agent.sim.schema.stack_contracts import load_five_tuple_ledger
from mindie_agent.sim.schema.step import FrozenJsonMapping

from .action_plan import ComparisonPlan, build_comparison_plan
from .agent_brief import build_agent_brief, encode_agent_brief
from .comparison import (
    assert_comparison_polarity,
    build_default_comparison_request,
    build_macro_module_breakdown,
)
from .ooxml import NS_MAIN as NS_MAIN
from .ooxml import Workbook, WorkbookParts, quote_sheet_ref
from .public_view import project_export_surface, public_report_text, require_step_kpis
from .xlsx_breakdown import (
    BREAKDOWN_ZH,
    CMP_COLS,
    STD_COLS,
    populate_comparison_breakdown_sheet,
    populate_measured_calibration_sheet,
    populate_standalone_breakdown_sheet,
)
from .xlsx_memory import MEMORY_COLS, MEMORY_ZH, populate_memory_sheet
from .xlsx_pending import PENDING_COLS, PENDING_ZH, populate_pending_kernel_details_sheet
from .xlsx_ramp import (
    RAMP_ZH,
    SHEET_RAMP,
    SHEET_TRAJECTORY,
    write_op_trajectory_sheet,
    write_sla_ramp_sheet,
)
from .xlsx_summary import (
    SHEET_BREAKDOWN,
    SHEET_MEASURED,
    SHEET_MEMORY,
    SHEET_PENDING_KERNELS,
    SHEET_SUMMARY,
    SUMMARY_COLS,
    SUMMARY_ZH,
    populate_summary_sheet,
    validate_export_bundle,
)

#: Schema tag for XLSX export receipts.
XLSX_EXPORT_RECEIPT_SCHEMA = "mindie-sim.xlsx-export-receipt/3"


def _validate_xlsx_bundles(
    before_bundle: ExportBundle,
    after_bundle: ExportBundle | None,
    comparison_request: ComparisonRequest | None = None,
) -> tuple[ExportBundle, ExportBundle | None]:
    """Validate pure ``ExportBundle`` inputs and enforce comparison polarity lock."""
    if not isinstance(before_bundle, ExportBundle):
        raise ModelingError(
            "export_comparison_xlsx_requires_export_bundle: pass ExportBundle(s) or call "
            "mindie_sim.reporting.export_comparison_xlsx for Case inputs"
        )
    if after_bundle is not None and not isinstance(after_bundle, ExportBundle):
        raise ModelingError(
            "export_comparison_xlsx_requires_export_bundle: after_bundle must be an ExportBundle"
        )
    before_bundle = validate_export_bundle(before_bundle)
    require_step_kpis(before_bundle)
    if after_bundle is not None:
        after_bundle = validate_export_bundle(after_bundle)
        require_step_kpis(after_bundle)
        eff_cmp_req = (
            comparison_request
            if comparison_request is not None
            else build_default_comparison_request(before_bundle, after_bundle)
        )
        assert_comparison_polarity(before_bundle, after_bundle, eff_cmp_req)
    return project_export_surface(before_bundle), project_export_surface(after_bundle) if after_bundle is not None else None


def _populate_workbook_sheets(
    wb: Workbook,
    bundle: ExportBundle,
    compare_bundle: ExportBundle | None,
    macro_rows: tuple[MacroModuleRow, ...],
    plan: ComparisonPlan,
    *,
    is_script_audit: bool,
) -> tuple[tuple[str, ...], dict[str, int]]:
    target = compare_bundle or bundle
    ws_summary = wb.create_sheet(SHEET_SUMMARY)
    populate_summary_sheet(
        ws_summary, bundle, compare_bundle=compare_bundle, macro_rows=macro_rows,
        roadmap=plan.roadmap, codesign_note=plan.codesign_note, is_script_audit=is_script_audit, lang=plan.lang,
    )
    ws_summary.validate_max_column(SUMMARY_COLS)
    write_sla_ramp_sheet(wb.create_sheet(SHEET_RAMP), target)
    write_op_trajectory_sheet(wb.create_sheet(SHEET_TRAJECTORY), target)
    ws_breakdown = wb.create_sheet(SHEET_BREAKDOWN)
    if compare_bundle is not None:
        populate_comparison_breakdown_sheet(
            ws_breakdown, bundle, compare_bundle, plan.aligned_rows, plan.group_accounting,
        )
        ws_breakdown.validate_max_column(CMP_COLS)
    else:
        populate_standalone_breakdown_sheet(ws_breakdown, bundle)
        ws_breakdown.validate_max_column(STD_COLS)
    ws_memory = wb.create_sheet(SHEET_MEMORY)
    populate_memory_sheet(ws_memory, target)
    ws_memory.validate_max_column(MEMORY_COLS)
    ws_pending = wb.create_sheet(SHEET_PENDING_KERNELS)
    stage_waterfall: tuple[Mapping[str, PlainJsonValue | JsonValue], ...] = plan.stage_waterfall
    populate_pending_kernel_details_sheet(
        ws_pending, plan.pending_items, target, is_comparison=compare_bundle is not None,
        waterfall=plan.waterfall if compare_bundle is not None else None,
        stage_waterfall=stage_waterfall, lang=plan.lang,
    )
    ws_pending.validate_max_column(PENDING_COLS)
    if bundle.reconciliation.present:
        populate_measured_calibration_sheet(wb.create_sheet(SHEET_MEASURED), bundle)
    if compare_bundle is not None and compare_bundle.reconciliation.present:
        title = SHEET_MEASURED if not bundle.reconciliation.present else "Reconciliation After"
        populate_measured_calibration_sheet(wb.create_sheet(title), compare_bundle)
    return tuple(ws.title for ws in wb.worksheets), {ws.title: len(ws.merged_ranges) for ws in wb.worksheets}


_AuditMapping = Mapping[str, JsonTree]


@runtime_checkable
class _AuditRecord(Protocol):
    def to_dict(self) -> _AuditMapping: ...


def _integer_counts(counts: FrozenJsonMapping) -> TypeGuard[Mapping[str, int]]:
    return all(isinstance(value, int) for value in counts.values())


def _freeze_merge_counts(counts: Mapping[str, int]) -> Mapping[str, int]:
    frozen = FrozenJsonMapping(counts)
    if not _integer_counts(frozen):
        raise TypeError("xlsx_merge_counts_must_be_integers")
    return frozen


def prepare_comparison_xlsx(
    before_bundle: ExportBundle,
    *,
    after_bundle: ExportBundle | None = None,
    comparison_request: ComparisonRequest | None = None,
    artifact_names: Mapping[str, str] | None = None,
    script_audit: _AuditMapping | _AuditRecord | None = None,
    comparison_plan: ComparisonPlan | None = None,
    lang: WorkbookLanguage = "both",
) -> XlsxProjection:
    """Materialize sheet cells, cached values and the optional companion brief."""
    bundle, compare_bundle = _validate_xlsx_bundles(
        before_bundle, after_bundle, comparison_request,
    )

    macro_rows = build_macro_module_breakdown(bundle, compare_bundle)
    locale: Literal["en", "zh"] = "zh" if lang == "zh" else "en"
    if comparison_plan is not None and comparison_plan.lang == locale:
        plan = comparison_plan
    else:
        plan = build_comparison_plan(bundle, compare_bundle, script_audit=script_audit,
                                     comparison_request=comparison_request, lang=locale)

    def render(sheet_plan: ComparisonPlan) -> tuple[WorkbookParts, tuple[str, ...], dict[str, int]]:
        wb = Workbook()
        names, merges = _populate_workbook_sheets(
            wb, bundle, compare_bundle, macro_rows, sheet_plan, is_script_audit=script_audit is not None,
        )
        return _localize(wb.project(), sheet_plan.lang), names, merges

    primary, sheet_names, merge_counts = render(plan)
    english = None if lang == "zh" else primary
    chinese = primary if lang == "zh" else None
    if lang == "both":
        zh_plan = comparison_plan if comparison_plan is not None and comparison_plan.lang == "zh" else (
            build_comparison_plan(bundle, compare_bundle, script_audit=script_audit,
                                  comparison_request=comparison_request, lang="zh")
        )
        chinese, _, _ = render(zh_plan)

    brief_bytes = None
    if artifact_names is not None:
        audit_dict = (
            script_audit.to_dict() if isinstance(script_audit, _AuditRecord)
            else (dict(script_audit) if isinstance(script_audit, Mapping) else None)
        )
        brief: Mapping[str, PlainJsonValue] = build_agent_brief(
            bundle, compare_bundle,
            generated_files=artifact_names,
            script_audit=audit_dict,
            comparison_plan=plan,
            comparison_request=comparison_request,
            lang=locale,
        )
        brief_bytes = encode_agent_brief(brief)

    new_cnt = sum(1 for item in plan.pending_items if item.category == "new_fused_kernel")
    opt_cnt = len(plan.pending_items) - new_cnt
    summary = XlsxExportSummary(
        schema=XLSX_EXPORT_RECEIPT_SCHEMA,
        output_path="",
        model_name=bundle.model_name,
        hardware_sku=bundle.hardware_sku,
        phase=bundle.phase,
        graph_id=bundle.graph_id,
        sheets=sheet_names,
        merge_cell_counts=_freeze_merge_counts(merge_counts),
        operator_rows=len(bundle.operators),
        weight_rows=len((compare_bundle or bundle).memory_ledger.weight_rows),
        has_comparison=compare_bundle is not None,
        has_measured=SHEET_MEASURED in sheet_names,
        bytes_written=0,
        new_kernel_backlog_count=new_cnt,
        to_optimize_kernel_count=opt_cnt,
    )

    return XlsxProjection(
        EMPTY_SLOT if english is None else Slot.of(english), summary,
        EMPTY_SLOT if brief_bytes is None else Slot.of(brief_bytes),
        workbook_zh=EMPTY_SLOT if chinese is None else Slot.of(chinese),
        ledger_sha256=str(bundle.effective_config["ledger_sha256"]),
    )


WorkbookLanguage = Literal["en", "zh", "both"]
_ZH_LABELS = {**SUMMARY_ZH, **RAMP_ZH, **BREAKDOWN_ZH, **MEMORY_ZH, **PENDING_ZH}
_ZH_SHEETS = {
    SHEET_SUMMARY: "总览与性能上限",
    SHEET_RAMP: RAMP_ZH[SHEET_RAMP],
    SHEET_TRAJECTORY: RAMP_ZH[SHEET_TRAJECTORY],
    SHEET_BREAKDOWN: "内核明细与区域",
    SHEET_MEMORY: "HBM 与 KV 内存",
    SHEET_PENDING_KERNELS: "待优化项与来源",
    SHEET_MEASURED: "msprof 测量对账",
    "Reconciliation After": "比较侧 msprof 测量对账",
}
_TECH_TERMS = dict(zip(BANNED_ZH_TECH_TRANSLATIONS, (
    "Prefill", "Decode", "Fusion Boundary", "MFU", "HBM MBU", "Bandwidth Utilization",
    "TP", "EP", "PP", "DCP", "Sequence Parallel", "Speculative Decode", "Prefix Caching",
    "Chunked Prefill", "ACLGraph", "Memory Bound", "Compute Bound", "Communication Bound",
    "Ascend NPU HBM Utilization", "TTFT", "TPOT", "Full ACLGraph", "Piecewise ACLGraph",
    "Compute Bound", "Memory Bound", "TP", "PP",
), strict=True))
_TECH_PATTERN = re.compile("|".join(map(re.escape, sorted(_TECH_TERMS, key=len, reverse=True))))
_SHARED_TEXT = re.compile(r'(<t xml:space="preserve">)(.*?)(</t>)', re.DOTALL)
_CHART_TITLE = re.compile(r"(<a:t>)(.*?)(</a:t>)", re.DOTALL)
_CHART_TEXT = re.compile(r"(<c:v>)(.*?)(</c:v>)", re.DOTALL)
_CHART_STRING_CACHE = re.compile(r"<c:strCache>.*?</c:strCache>", re.DOTALL)
_FORMULA = re.compile(r"(<(?:c:)?f(?: [^>]*)?>)(.*?)(</(?:c:)?f>)", re.DOTALL)


def _localize(workbook: WorkbookParts, lang: Literal["en", "zh"]) -> WorkbookParts:
    """Localize sheet identities, their references, and visible text together."""
    translations = _ZH_LABELS if lang == "zh" else {}

    def tech_term(match: re.Match[str]) -> str:
        return _TECH_TERMS[match[0]]

    def render_text(match: re.Match[str]) -> str:
        raw: str = match[2]
        original = unescape(raw)
        translated = translations.get(original, original)
        if lang == "zh":
            translated = translated.replace("msprof 1-to-1 Alignment (", "msprof 一对一匹配 (")
        clean = _TECH_PATTERN.sub(tech_term, translated)
        if "://" in clean:
            clean = public_report_text(clean)
        prefix: str = match[1]
        suffix: str = match[3]
        return prefix + escape(clean) + suffix

    def render_chart_text(match: re.Match[str]) -> str:
        return _CHART_TEXT.sub(render_text, match[0])

    def render_formula(match: re.Match[str]) -> str:
        formula: str = match[2]
        for source, title in _ZH_SHEETS.items():
            formula = formula.replace(escape(quote_sheet_ref(source, "")), escape(quote_sheet_ref(title, "")))
        prefix: str = match[1]
        suffix: str = match[3]
        return prefix + formula + suffix

    entries = []
    for member, xml in workbook.entries:
        if member == "xl/sharedStrings.xml":
            xml = _SHARED_TEXT.sub(render_text, xml)
        elif member.startswith("xl/charts/"):
            xml = _CHART_TITLE.sub(render_text, xml)
            xml = re.sub(r"<c:tx><c:v>.*?</c:v></c:tx>",
                         render_chart_text, xml, flags=re.DOTALL)
            xml = _CHART_STRING_CACHE.sub(render_chart_text, xml)
            if lang == "zh":
                xml = xml.replace('<c:lang val="en-US"/>', '<c:lang val="zh-CN"/>')
        elif member == "xl/styles.xml" and lang == "zh":
            xml = xml.replace('name val="Calibri"', 'name val="Microsoft YaHei UI"')
        if lang == "zh":
            if member == "xl/workbook.xml":
                for source, title in _ZH_SHEETS.items():
                    xml = xml.replace(f'name="{escape(source)}"', f'name="{escape(title)}"')
            if member.startswith(("xl/charts/", "xl/worksheets/")):
                xml = _FORMULA.sub(render_formula, xml)
        entries.append((member, xml))
    return WorkbookParts(tuple(entries))


def _workbook_bytes(workbook: WorkbookPartsView) -> bytes:
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for member, xml in workbook.entries:
            archive.writestr(zipfile.ZipInfo(member), xml, compress_type=zipfile.ZIP_DEFLATED)
    return output.getvalue()


def _publish_compat_last(entry: tuple[ArtifactRole, Path]) -> bool:
    return entry[0] == "xlsx_compat"


def _workbook_artifact_plan(
    output_path: str | Path,
    lang: WorkbookLanguage,
    *,
    agent_brief_path: str | Path | None = None,
) -> ArtifactSetReceipt:
    if not str(output_path):
        raise ValueError("export_comparison_xlsx_requires_output_path")
    if lang not in ("en", "zh", "both"):
        raise ValueError(f"invalid_xlsx_language:{lang}")
    destinations = dict(resolve_dual_output_paths(Path(output_path), lang))
    if agent_brief_path is not None:
        destinations["agent_brief"] = Path(agent_brief_path)
    return plan_artifact_set(destinations)


def _publish_workbooks(projection: XlsxProjection, plan: ArtifactSetReceipt) -> ArtifactSetReceipt:
    destinations = dict(plan.destinations)
    payloads = {}
    for role, parts in (("xlsx_en", projection.workbook), ("xlsx_zh", projection.workbook_zh)):
        if role in destinations:
            if not parts.present:
                raise ValueError(f"missing_prepared_workbook:{role}")
            payloads[role] = _workbook_bytes(parts.value)
    artifacts = []
    # Publish the compatibility path after its canonical English counterpart.
    for role, path in sorted(plan.destinations, key=_publish_compat_last):
        if role == "agent_brief":
            continue
        locale: Literal["en", "zh"] = "zh" if role == "xlsx_zh" else "en"
        content = payloads["xlsx_en" if role == "xlsx_compat" else role]
        atomic_write_bytes(path, content)
        digest = sha256(content).hexdigest()
        artifacts.append(ArtifactDescriptor(
            role=role, lang=locale, path=str(path), rel_path=path.name, artifact_id=f"sha256:{digest}",
            schema=XLSX_EXPORT_RECEIPT_SCHEMA, bytes_written=len(content), sha256=digest,
            alias_of="xlsx_en" if role == "xlsx_compat" else "",
        ))
    return ArtifactSetReceipt(atomicity_scope=plan.atomicity_scope, artifacts=tuple(artifacts))


def export_bilingual_workbooks(
    before_bundle: ExportBundle | XlsxProjection,
    output_path: str | Path,
    *,
    lang: WorkbookLanguage = "both",
    after_bundle: ExportBundle | None = None,
    comparison_request: ComparisonRequest | None = None,
    comparison_plan: ComparisonPlan | None = None,
) -> ArtifactSetReceipt:
    """Publish the requested languages and return the canonical artifact descriptors."""
    plan = _workbook_artifact_plan(output_path, lang)
    if isinstance(before_bundle, XlsxProjection):
        if after_bundle is not None or comparison_request is not None or comparison_plan is not None:
            raise ValueError("prepared_workbook_already_binds_comparison")
        projection = before_bundle
    else:
        projection = prepare_comparison_xlsx(
            before_bundle, after_bundle=after_bundle, comparison_request=comparison_request,
            comparison_plan=comparison_plan, lang=lang,
        )
    if projection.ledger_sha256 != load_five_tuple_ledger().ledger_sha256:
        raise ModelingError("export_receipt_admission_mismatch:ledger_sha256")
    return _publish_workbooks(projection, plan)


def export_comparison_xlsx(
    projection: XlsxProjection,
    output_path: str | Path,
    *,
    agent_brief_path: str | Path | None = None,
    lang: WorkbookLanguage = "both",
) -> XlsxExportSummary:
    """Write a prepared workbook and optional brief while preserving the summary receipt."""
    if agent_brief_path is not None and not projection.agent_brief.present:
        raise ValueError("export_comparison_xlsx_requires_prepared_agent_brief")
    plan = _workbook_artifact_plan(output_path, lang, agent_brief_path=agent_brief_path)
    artifacts = _publish_workbooks(projection, plan)
    if agent_brief_path is not None and projection.agent_brief.present:
        atomic_write_bytes(agent_brief_path, projection.agent_brief.value)
    return replace(
        projection.summary, output_path=str(output_path), bytes_written=artifacts.artifacts[-1].bytes_written,
        sheets=tuple(_ZH_SHEETS.get(name, name) for name in projection.summary.sheets) if lang == "zh"
        else projection.summary.sheets,
        merge_cell_counts=_freeze_merge_counts({_ZH_SHEETS.get(name, name): count
                                            for name, count in projection.summary.merge_cell_counts.items()})
        if lang == "zh" else projection.summary.merge_cell_counts,
        agent_brief_path=str(agent_brief_path) if agent_brief_path is not None else "",
    )


export_xlsx = export_bilingual_workbooks
write_xlsx = export_comparison_xlsx


__all__ = [
    "ComparisonRequest", "NS_MAIN", "SHEET_BREAKDOWN", "SHEET_MEASURED", "SHEET_MEMORY",
    "SHEET_PENDING_KERNELS", "SHEET_RAMP", "SHEET_SUMMARY", "SHEET_TRAJECTORY", "XLSX_EXPORT_RECEIPT_SCHEMA",
    "XlsxExportSummary", "assert_comparison_polarity", "export_bilingual_workbooks", "export_comparison_xlsx",
    "export_xlsx", "write_xlsx",
]
