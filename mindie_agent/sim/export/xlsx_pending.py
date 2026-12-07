# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Project pending kernel work, signed waterfall, and typed provenance receipts."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

from mindie_agent.sim.schema.export_format import EXPORT_LABELS_EN, label
from mindie_agent.sim.schema.json_wire import JsonValue, PlainJsonValue
from mindie_agent.sim.schema.report import GIB_BYTES, ExportBundle, PendingKernelItem

from .action_plan import WaterfallSummary
from .ooxml import STYLE_FLOAT3, STYLE_TEXT_WRAP, Worksheet
from .public_view import KERNEL_STATUS_LABELS_ZH
from .xlsx_summary import (
    apply_col_widths,
    write_banner,
    write_headers,
    write_optimization_ladder,
    write_values,
)

PENDING_COLS = 14
PENDING_ZH = {
    **KERNEL_STATUS_LABELS_ZH,
    "ABI Symbol": "ABI 符号", "Required SRAM (GiB)": "所需 SRAM (GiB)", "Gap ID": "缺口编号",
    "Code": "编码", "Scope": "范围", "Stack": "软件栈", "Revision": "版本", "Blocking Shipping": "阻碍交付",
    "Graph Fallback (%)": "图回退率 (%)", "Shape Variance CV": "形状变异系数", "DCP Top-K Recall": "DCP Top-K 召回率",
    "Measured MAPE (%)": "实测 MAPE (%)", "Kendall Tau": "肯德尔等级相关系数",
    "Artifact": "产物", "Schema": "模式版本", "schema": "模式版本", "graph_id": "图编号",
    "Capture Window ID": "捕获窗口编号", "Device ID": "设备编号", "Stream ID": "流编号", "Task ID": "任务编号",
    "Event Generation": "事件代次", "Parent Edge ID": "父边编号", "Start (ns)": "开始时刻 (ns)",
    "stage_id": "阶段编号", "stack_track": "实现路径", "status": "状态", "span_ns": "耗时 (ns)",
    "delta_ns": "差值 (ns)", "l_star_ns": "物理下界 L* (ns)", "idle_or_wait_ns": "空闲与等待 (ns)",
    "origin_receipt_sha256": "来源凭据 SHA-256", "resolved_deployment_sha256": "部署配置 SHA-256",
    "workload_binding_sha256": "工作负载绑定 SHA-256", "repro_status": "复现状态", "repro_cmd": "复现命令",
    "bound_implementation": "已绑定实现", "unbound_formula_projection": "未绑定的公式推演",

    "Pending & Provenance": "待办与来源", "Priority": "优先级", "Category Token": "类别编码", "Category Label": "类别名称",
    "Target Kernel": "目标内核", "Backend": "后端", "Calls / Step": "每步调用次数", "Card ID": "卡片编号",
    "Headroom to L* (ms)": "距 L* 的余量 (ms)", "Headroom to L* (us)": "距 L* 的余量 (us)",
    "Expected Saving (ms)": "预计节省 (ms)", "Expected Saving (us)": "预计节省 (us)", "Current Exposed (ms)": "当前暴露耗时 (ms)",
    "No pending kernel work recorded.": "没有待处理的内核工作记录。", "Kernel Design Cards": "内核设计卡片",
    "Operator Family": "算子族", "Current (us)": "当前耗时 (us)", "Target Bound (us)": "目标下界 (us)",
    "Rationale": "依据", "Framework Capability Gaps": "框架能力缺口", "Feature Viability in Production": "特性生产可行性",
    "Reason": "原因", "Remediation": "补救措施", "Severity": "严重程度", "Feature": "特性", "Viability": "可行性",
    "Accuracy Gate Verdict": "准确性门槛判定", "Tier": "层级", "Threshold (%)": "阈值 (%)",
    "Passed": "通过", "Non-Kernel Event Ledger": "非内核事件台账", "Record Kind": "记录类型",
    "Event Name": "事件名称", "Duration (ns)": "耗时 (ns)", "Join Status": "关联状态",
    "Waterfall Reconciliation": "收益瀑布对账", "Configuration": "配置", "New Kernel": "新内核", "Kernel Tuning": "内核调优",
    "Residual": "残余量", "Reconstructed After": "重建优化后结果", "Reconciliation Error": "对账误差",
    "Stage Waterfall": "阶段收益瀑布", "Origin & Reproduction": "来源与复现", "Field": "字段", "Value": "值",
    "Replacement Chain": "替换链", "Tensor Contract": "张量约定", "Kernel Action": "内核操作",
    "Framework Action": "框架操作", "Source References": "来源引用",
}

_PENDING_CATEGORIES = frozenset({"new_fused_kernel", "tune_existing_kernel", "at_physical_floor"})
PENDING_ZH.update({label(key, "en"): label(key, "zh") for key in _PENDING_CATEGORIES})


def _pending_label(category: str) -> str:
    return label(category, "en") if category in EXPORT_LABELS_EN else category


def _write_waterfall(ws: Worksheet, start: int, waterfall: WaterfallSummary) -> int:
    write_banner(ws, start, PENDING_COLS, "Waterfall Reconciliation")
    write_headers(ws, start + 1, ("Stage", "Latency (ms)", "Time / Token / Die (us)"))
    first = start + 2
    rows = (
        ("Before", waterfall.before_step_ms, waterfall.before_upt),
        ("Configuration", waterfall.config_saved_ms, waterfall.config_saved_upt),
        ("New Kernel", waterfall.new_kernel_saved_ms, waterfall.new_kernel_saved_upt),
        ("Kernel Tuning", waterfall.tune_kernel_saved_ms, waterfall.tune_kernel_saved_upt),
        ("Residual", waterfall.residual_saved_ms, waterfall.residual_saved_upt),
        ("Reconstructed After", waterfall.reconstructed_after_ms, None),
        ("After", waterfall.after_step_ms, waterfall.after_upt),
        ("Reconciliation Error", waterfall.reconciliation_error_ms, waterfall.reconciliation_error_upt),
    )
    for row, values in enumerate(rows, first):
        write_values(ws, row, values)
    ws.set_cell(first + 5, 2, waterfall.reconstructed_after_ms,
                formula=f"B{first}-SUM(B{first + 1}:B{first + 4})", style=STYLE_FLOAT3)
    ws.set_cell(first + 7, 2, waterfall.reconciliation_error_ms,
                formula=f"B{first + 5}-B{first + 6}", style=STYLE_FLOAT3)
    write_values(ws, first + 7, ("Exact (ns)", waterfall.reconciliation_error_ns), start_col=4)
    return first + len(rows) + 1


def _write_backlog_details(ws: Worksheet, row: int, pending: Sequence[PendingKernelItem]) -> int:
    for item in pending:
        write_banner(ws, row, PENDING_COLS, item.card_id or item.target_kernel)
        for index, (heading, value) in enumerate((
            ("Replacement Chain", item.replaces_chain), ("Tensor Contract", item.tensor_contract),
            ("Kernel Action", item.kernel_action), ("Framework Action", item.framework_action),
            ("Source References", item.source_refs),
        ), row + 1):
            ws.set_cell(index, 1, heading, style=STYLE_TEXT_WRAP)
            ws.set_cell(index, 2, value, style=STYLE_TEXT_WRAP)
            ws.merge_range(index, 2, index, PENDING_COLS)
        row += 7
    return row


def _write_receipt_banner(
    ws: Worksheet, row: int, title: str, receipt_type: str, lang: Literal["en", "zh"],
) -> None:
    # Keep the source type available for lookup in the English provenance view.
    write_banner(ws, row, PENDING_COLS if lang == "zh" else PENDING_COLS - 2, title)
    if lang == "en":
        write_values(ws, row, ("Receipt Type", receipt_type), start_col=PENDING_COLS - 1)


def _write_typed_receipts(
    ws: Worksheet, row: int, bundle: ExportBundle, *, comparison: bool, lang: Literal["en", "zh"],
) -> int:
    if bundle.kernel_design_cards:
        _write_receipt_banner(ws, row, "Kernel Design Cards", "KernelDesignCard", lang)
        write_headers(ws, row + 1, ("Operator Family", "ABI Symbol", "Action", "Current (us)", "Target Bound (us)",
                                    "Expected Saving (us)" if comparison else "Headroom to L* (us)",
                                    "Required SRAM (GiB)", "Backend", "Status", "Rationale", "Evidence"))
        for index, card in enumerate(bundle.kernel_design_cards, row + 2):
            saving = card.expected_saving_us if comparison else card.current_us - card.target_bound_us
            write_values(ws, index, (card.op_family, card.abi_symbol, card.action_class, card.current_us,
                                     card.target_bound_us, saving, card.required_sram_bytes / GIB_BYTES, card.target_backend,
                                     card.status, card.rationale, bundle.origin_receipt_sha256))
        row += len(bundle.kernel_design_cards) + 3
    if bundle.framework_capability_gaps:
        _write_receipt_banner(ws, row, "Framework Capability Gaps", "CapabilityGap", lang)
        write_headers(ws, row + 1, ("Gap ID", "Code", "Scope", "Stack", "Revision", "Feature", "Reason", "Severity",
                                    "Blocking Shipping", "Phase", "Role", "Hardware", "Remediation"))
        for index, gap in enumerate(bundle.framework_capability_gaps, row + 2):
            write_values(ws, index, (gap.gap_id, gap.code, gap.gap_scope, gap.stack_id, gap.stack_revision, gap.feature_or_knob,
                                     gap.reason, gap.severity, gap.blocking_shipping, gap.phase, gap.role, gap.hw_arch, gap.remediation))
        row += len(bundle.framework_capability_gaps) + 3
    if bundle.feature_viabilities:
        _write_receipt_banner(ws, row, "Feature Viability in Production", "FeatureProductionViability", lang)
        write_headers(ws, row + 1, ("Feature", "Viability", "Padding Waste (%)", "Graph Fallback (%)", "Shape Variance CV",
                                    "DCP Top-K Recall", "Reason"))
        for index, feature in enumerate(bundle.feature_viabilities, row + 2):
            write_values(ws, index, (feature.feature_id, feature.viability, feature.padding_waste_pct,
                                     feature.graph_fallback_rate_pct, feature.shape_variance_cv, (feature.dcp_topk_recall.value if feature.dcp_topk_recall.status == "present" else None), feature.reason))
        row += len(bundle.feature_viabilities) + 3
    if bundle.accuracy_verdict.present:
        verdict = bundle.accuracy_verdict.value
        _write_receipt_banner(ws, row, "Accuracy Gate Verdict", "AccuracyGateVerdict", lang)
        write_headers(ws, row + 1, ("Tier", "Threshold (%)", "Measured MAPE (%)", "Kendall Tau", "Passed"))
        write_values(ws, row + 2, (verdict.tier, verdict.threshold_pct,
                                    verdict.measured_mape_pct.value if verdict.measured_mape_pct.status == "present" else None,
                                    verdict.kendall_tau.value if verdict.kendall_tau.status == "present" else None,
                                    verdict.passed))
        row += 4
    return row


def _write_non_kernel_ledger(
    ws: Worksheet, row: int, bundle: ExportBundle, lang: Literal["en", "zh"],
) -> int:
    ledger = bundle.non_kernel_ledger.value if bundle.non_kernel_ledger.present else None
    ref = bundle.non_kernel_ledger_ref.value if bundle.non_kernel_ledger_ref.present else None
    if ledger is None and ref is None:
        return row
    _write_receipt_banner(ws, row, "Non-Kernel Event Ledger", "NonKernelRecordLedger", lang)
    if ref is not None:
        write_values(ws, row + 1, ("Artifact", ref.rel_path, ref.schema, ref.sha256))
        row += 1
    if ledger is not None:
        write_values(ws, row + 1, ("Schema", ledger.schema_version))
        write_headers(ws, row + 2, ("Record Kind", "Event Name", "Capture Window ID", "Rank", "Device ID", "Stream ID", "Task ID",
                                    "Event Generation", "Parent Edge ID", "Start (ns)", "Duration (ns)", "Join Status"))
        for index, event in enumerate(ledger.records, row + 3):
            write_values(ws, index, (event.record_kind, event.op_or_event_name, event.capture_window_id, event.rank, event.device_id,
                                     event.stream_id, event.task_id, event.event_gen, event.parent_edge_id,
                                     event.start_ns, event.duration_ns, event.join_status))
        row += len(ledger.records) + 3
    return row + 2


def populate_pending_kernel_details_sheet(
    ws: Worksheet,
    pending_items: Sequence[PendingKernelItem],
    target_bundle: ExportBundle,
    *,
    is_comparison: bool = True,
    waterfall: WaterfallSummary | None = None,
    stage_waterfall: Sequence[Mapping[str, PlainJsonValue | JsonValue]] = (),
    lang: Literal["en", "zh"] = "en",
) -> None:
    apply_col_widths(ws, (25, 23, 20, 24, 23, 21, 23, 22, 22, 24, 25, 22, 25, 28))
    write_banner(ws, 1, 3, "Pending & Provenance")
    ws.freeze_panes(2, 2)
    write_headers(ws, 2, ("Priority", "Category Token", "Category Label", "Target Kernel", "Backend", "Status", "Calls / Step",
                          "Expected Saving (ms)" if is_comparison else "Headroom to L* (ms)",
                          "Before Exposed (ms)" if is_comparison else "Current Exposed (ms)",
                          "After Exposed (ms)" if is_comparison else "L* (ms)", "Binding State", "Card ID"))
    for row, item in enumerate(pending_items, 3):
        write_values(ws, row, (item.priority, item.category, _pending_label(item.category), item.target_kernel,
                               item.suggested_backend, item.status, item.total_calls_per_step,
                               item.expected_gain_ms if is_comparison else item.gap_vs_lstar_ms,
                               item.before_model_ms, item.after_model_ms if is_comparison else item.lstar_model_ms,
                               item.binding_state, item.card_id))
    ws.set_auto_filter(f"A2:L{2 + len(pending_items)}")
    row = 4 + len(pending_items)
    if not pending_items:
        write_banner(ws, row, PENDING_COLS, "No pending kernel work recorded.")
        row += 2
    if waterfall is not None:
        row = _write_waterfall(ws, row, waterfall)
    if stage_waterfall:
        write_banner(ws, row, PENDING_COLS, "Stage Waterfall")
        fields = ("stage_id", "stack_track", "status", "span_ns", "delta_ns", "l_star_ns", "idle_or_wait_ns")
        write_headers(ws, row + 1, fields)
        for index, stage in enumerate(stage_waterfall, row + 2):
            write_values(ws, index, tuple(stage.get(field) for field in fields))
        row += len(stage_waterfall) + 3
    row = write_optimization_ladder(ws, row, target_bundle, columns=PENDING_COLS, lang=lang)
    row = _write_backlog_details(ws, row, pending_items)
    row = _write_typed_receipts(ws, row, target_bundle, comparison=is_comparison, lang=lang)
    row = _write_non_kernel_ledger(ws, row, target_bundle, lang)
    write_banner(ws, row, PENDING_COLS, "Origin & Reproduction")
    write_headers(ws, row + 1, ("Field", "Value"))
    provenance = (
        ("schema", target_bundle.schema),
        ("graph_id", target_bundle.graph_id),
        ("origin_receipt_sha256", target_bundle.origin_receipt_sha256),
        ("resolved_deployment_sha256", target_bundle.resolved_deployment_sha256),
        ("workload_binding_sha256", target_bundle.workload_binding_sha256),
        ("repro_status", target_bundle.repro_status),
        ("repro_cmd", target_bundle.repro_cmd),
    )
    for index, entry in enumerate(provenance, row + 2):
        write_values(ws, index, entry)
        ws.merge_range(index, 2, index, PENDING_COLS)
