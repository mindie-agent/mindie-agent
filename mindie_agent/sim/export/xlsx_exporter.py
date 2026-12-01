# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Human-native Ascend optimization OOXML ``.xlsx`` workbook orchestrator.

[Role] Expose the single public ``export_comparison_xlsx`` entrypoint, bundle
  resolution, ``XlsxExportSummary`` receipt, and 4-sheet (plus conditional 5th
  calibration sheet) workbook orchestration delegating each worksheet domain to
  its dedicated cohesive module (``xlsx_summary``, ``xlsx_breakdown``,
  ``xlsx_memory``, ``xlsx_pending``).
[Invariants] Zero third-party OOXML deps, zero free-text prose overrides (retired
  in favor of verified ``--rewrite-plan`` receipts), single ``ComparisonPlan``
  shared identically across Sheet 1, Sheet 2, Sheet 4, and optional
  ``agent_brief.json``, and atomic same-directory ``os.replace`` persistence.
[Timeouts & Locks] Bounded O(Archetypes) in-memory XML serialization; no locks
  or device contexts.
[Side-Effect Policy] Writes only the caller-requested ``.xlsx`` (and optional
  ``agent_brief.json``) output path.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from mindie_agent.core.io import atomic_write_bytes
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.report import (
    PENDING_KIND_TO_IMPLEMENT,
    AlignedComparisonRow,
    ComparisonRequest,
    ExportBundle,
    XlsxProjection,
)
from mindie_agent.sim.schema.report import XlsxExportSummary as XlsxExportSummary
from mindie_agent.sim.schema.step import FrozenJsonMapping

from .action_plan import ComparisonPlan, build_comparison_plan
from .agent_brief import build_agent_brief, encode_agent_brief
from .comparison import (
    align_before_after_operators,
    assert_comparison_polarity,
    build_default_comparison_request,
    build_macro_module_breakdown,
)
from .ooxml import NS_MAIN as NS_MAIN
from .ooxml import Workbook
from .xlsx_breakdown import (
    CMP_COLS,
    MEAS_COLS,
    populate_comparison_breakdown_sheet,
    populate_measured_calibration_sheet,
    populate_standalone_breakdown_sheet,
)
from .xlsx_memory import MEMORY_COLS, populate_memory_sheet
from .xlsx_pending import PENDING_COLS, populate_pending_kernel_details_sheet
from .xlsx_summary import (
    SHEET_BREAKDOWN,
    SHEET_MEASURED,
    SHEET_MEMORY,
    SHEET_PENDING_KERNELS,
    SHEET_SUMMARY,
    SUMMARY_COLS,
    populate_summary_sheet,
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
    if after_bundle is not None:
        eff_cmp_req = (
            comparison_request
            if comparison_request is not None
            else build_default_comparison_request(before_bundle, after_bundle)
        )
        assert_comparison_polarity(before_bundle, after_bundle, eff_cmp_req)
    return before_bundle, after_bundle


def _populate_workbook_sheets(
    wb: Workbook,
    bundle: ExportBundle,
    compare_bundle: ExportBundle | None,
    macro_rows: Any,
    plan: ComparisonPlan,
    *,
    is_script_audit: bool,
) -> tuple[list[str], dict[str, int]]:
    ws_summary = wb.create_sheet(SHEET_SUMMARY)
    ws_breakdown = wb.create_sheet(SHEET_BREAKDOWN)
    ws_memory = wb.create_sheet(SHEET_MEMORY)
    populate_summary_sheet(
        ws_summary, bundle, compare_bundle=compare_bundle,
        macro_rows=macro_rows, roadmap=plan.roadmap,
        codesign_note=plan.codesign_note, is_script_audit=is_script_audit,
        stage_waterfall=plan.stage_waterfall,
    )
    ws_summary.validate_max_column(SUMMARY_COLS)
    if compare_bundle is not None:
        s2_receipt = populate_comparison_breakdown_sheet(
            ws_breakdown, bundle, compare_bundle, plan.aligned_rows, plan.group_accounting,
        )
        ws_breakdown.validate_max_column(CMP_COLS)
    else:
        s2_receipt = populate_standalone_breakdown_sheet(ws_breakdown, bundle)
        ws_breakdown.validate_max_column(CMP_COLS)
    populate_memory_sheet(ws_memory, compare_bundle or bundle)
    ws_memory.validate_max_column(MEMORY_COLS)
    sheet_names = [SHEET_SUMMARY, SHEET_BREAKDOWN, SHEET_MEMORY]
    merge_counts = {
        SHEET_SUMMARY: len(ws_summary.merged_ranges),
        SHEET_BREAKDOWN: len(ws_breakdown.merged_ranges),
        SHEET_MEMORY: len(ws_memory.merged_ranges),
    }
    target_bundle = compare_bundle or bundle
    ws_pending = wb.create_sheet(SHEET_PENDING_KERNELS)
    populate_pending_kernel_details_sheet(
        ws_pending, plan.pending_items, target_bundle,
        is_comparison=(compare_bundle is not None),
        waterfall=(plan.waterfall if compare_bundle is not None else None),
        breakdown_receipt=s2_receipt,
        before_bundle=bundle,
        group_accounting=plan.group_accounting,
        co_design_opportunities=target_bundle.co_design_opportunities,
    )
    ws_pending.validate_max_column(PENDING_COLS)
    sheet_names.append(SHEET_PENDING_KERNELS)
    merge_counts[SHEET_PENDING_KERNELS] = len(ws_pending.merged_ranges)
    if bundle.reconciliation is not None:
        ws_meas = wb.create_sheet(SHEET_MEASURED)
        populate_measured_calibration_sheet(ws_meas, bundle)
        ws_meas.validate_max_column(MEAS_COLS)
        sheet_names.append(SHEET_MEASURED)
        merge_counts[SHEET_MEASURED] = len(ws_meas.merged_ranges)
    return sheet_names, merge_counts


def prepare_comparison_xlsx(
    before_bundle: ExportBundle,
    *,
    after_bundle: ExportBundle | None = None,
    comparison_request: ComparisonRequest | None = None,
    artifact_names: Mapping[str, str] | None = None,
    script_audit: Any = None,
    comparison_plan: ComparisonPlan | None = None,
) -> XlsxProjection:
    """Materialize sheet cells, cached values and the optional companion brief."""
    bundle, compare_bundle = _validate_xlsx_bundles(
        before_bundle, after_bundle, comparison_request,
    )

    macro_rows = build_macro_module_breakdown(bundle, compare_bundle)
    if comparison_plan is not None:
        plan = comparison_plan
    else:
        if compare_bundle is not None:
            aligned_rows = align_before_after_operators(bundle, compare_bundle)
        else:
            aligned_rows = tuple(
                AlignedComparisonRow(
                    op.archetype_id, op.archetype_title or op.layer_label, op.repeat_count,
                    op.submodule, (op,), (op,), "1->1", "",
                )
                for op in bundle.operators
            )
        plan = build_comparison_plan(
            bundle, compare_bundle, aligned_rows,
            script_audit=script_audit, comparison_request=comparison_request,
        )

    pending_items = plan.pending_items
    wb = Workbook()
    sheet_names, merge_counts = _populate_workbook_sheets(
        wb, bundle, compare_bundle, macro_rows, plan,
        is_script_audit=(script_audit is not None),
    )

    brief_bytes = None
    if artifact_names is not None:
        audit_dict = (
            script_audit.to_dict() if hasattr(script_audit, "to_dict")
            else (dict(script_audit) if isinstance(script_audit, Mapping) else None)
        )
        brief = build_agent_brief(
            bundle, compare_bundle,
            generated_files=artifact_names,
            script_audit=audit_dict,
            comparison_plan=plan,
            comparison_request=comparison_request,
        )
        brief_bytes = encode_agent_brief(brief)

    new_cnt = sum(1 for item in pending_items if item.category == PENDING_KIND_TO_IMPLEMENT)
    opt_cnt = len(pending_items) - new_cnt
    summary = XlsxExportSummary(
        schema=XLSX_EXPORT_RECEIPT_SCHEMA,
        output_path="",
        model_name=bundle.model_name,
        hardware_sku=bundle.hardware_sku,
        phase=bundle.phase,
        graph_id=bundle.graph_id,
        sheets=tuple(sheet_names),
        merge_cell_counts=FrozenJsonMapping(merge_counts),
        operator_rows=len(bundle.operators),
        weight_rows=len((compare_bundle or bundle).memory_ledger.weight_rows),
        has_comparison=compare_bundle is not None,
        has_measured=bundle.reconciliation is not None,
        bytes_written=0,
        new_kernel_backlog_count=new_cnt,
        to_optimize_kernel_count=opt_cnt,
    )

    return XlsxProjection(wb.project(), summary, brief_bytes)


def export_comparison_xlsx(
    projection: XlsxProjection,
    output_path: str | Path,
    *,
    agent_brief_path: str | Path | None = None,
) -> XlsxExportSummary:
    """Atomically write the workbook and optional brief from their prepared data."""
    if not str(output_path):
        raise ValueError("export_comparison_xlsx_requires_output_path")
    if agent_brief_path is not None and projection.agent_brief is None:
        raise ValueError("export_comparison_xlsx_requires_prepared_agent_brief")
    size = projection.workbook.save(output_path)
    if agent_brief_path is not None:
        atomic_write_bytes(agent_brief_path, projection.agent_brief)
    return replace(
        projection.summary, output_path=str(output_path), bytes_written=size,
        agent_brief_path=str(agent_brief_path) if agent_brief_path is not None else "",
    )


__all__ = [
    "ComparisonRequest",
    "NS_MAIN",
    "SHEET_BREAKDOWN",
    "SHEET_MEASURED",
    "SHEET_MEMORY",
    "SHEET_PENDING_KERNELS",
    "SHEET_SUMMARY",
    "XLSX_EXPORT_RECEIPT_SCHEMA",
    "XlsxExportSummary",
    "assert_comparison_polarity",
    "export_comparison_xlsx",
]
