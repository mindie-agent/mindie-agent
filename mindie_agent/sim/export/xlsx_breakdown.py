# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Project standalone and aligned kernel rows and optional msprof reconciliation."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from mindie_agent.sim.schema.common import ModelingError, _elem_bits_for_dtype
from mindie_agent.sim.schema.report import (
    AlignedComparisonRow,
    ExportBundle,
    OperatorExportRow,
    bundle_step_int_ns,
    op_exposed_int_ns,
    op_lstar_int_ns,
)

from .action_plan import GroupAccounting
from .ooxml import (
    STYLE_FLOAT3,
    STYLE_INT,
    STYLE_PCT,
    STYLE_TEXT,
    STYLE_TEXT_WRAP,
    STYLE_TITLE,
    STYLE_TOTAL_FLOAT3,
    STYLE_TOTAL_PCT,
    STYLE_TOTAL_TEXT,
    Worksheet,
    column_letter,
)
from .xlsx_summary import (
    PCT_DIVISOR,
    apply_col_widths,
    write_banner,
    write_headers,
    write_row,
    write_values,
)

STD_COLS = 14
CMP_COLS = 19
MEAS_COLS = 14
DATA_START_ROW = 3
MEAS_DATA_START_ROW = 3
MEAS_SIM_MERGE_COLS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 14)
MEAS_COL_SIM_US = 9
MEAS_COL_KERN_NAME = 10
MEAS_COL_KERN_US = 11
MEAS_COL_SUM_US = 12
MEAS_COL_APE = 13
MEAS_COL_BOUND = 14
MEAS_TOTAL_SUM_COLS = (8, 9, 11, 12)
MEAS_COL_WIDTHS = (28, 22, 24, 24, 24, 28, 12, 14, 14, 28, 14, 14, 12, 20)

_STANDALONE_HEADERS = (
    "Archetype", "Submodule", "Operator", "Calls", "Ascend Kernel", "Core / Stream", "Rank-Local Shapes & Dtype",
    "FRACTAL_NZ(C0)", "SubgraphRegion", "capture_segment_id", "Per-Call Duration (us)", "Exposed (ns)", "L* (ns)", "Bound",
)
_COMPARISON_HEADERS = (
    "Archetype", "Submodule", "Relation", "Before Operator", "After Operator", "Before Calls", "After Calls",
    "Before Kernel", "After Kernel", "FRACTAL_NZ(C0)", "SubgraphRegion", "capture_segment_id",
    "Before Exposed (ns)", "After Exposed (ns)", "Saved (ns)", "After L* (ns)", "Before Bound", "After Bound", "Action",
)
BREAKDOWN_ZH = {
    "Kernel Breakdown & Regions": "内核明细与区域", "Archetype": "层原型", "Submodule": "子模块", "Operator": "算子",
    "Calls": "调用次数", "Ascend Kernel": "Ascend 内核", "Core / Stream": "执行核 / 流",
    "Rank-Local Shapes & Dtype": "Rank 本地形状与类型", "Per-Call Duration (us)": "单次调用耗时 (us)",
    "Exposed (ns)": "暴露耗时 (ns)", "Relation": "对齐关系", "Before Operator": "优化前算子", "After Operator": "优化后算子",
    "Before Calls": "优化前调用次数", "After Calls": "优化后调用次数", "Before Kernel": "优化前内核", "After Kernel": "优化后内核",
    "Before Exposed (ns)": "优化前暴露耗时 (ns)", "After Exposed (ns)": "优化后暴露耗时 (ns)",
    "Saved (ns)": "节省耗时 (ns)", "After L* (ns)": "优化后 L* (ns)", "Before Bound": "优化前瓶颈", "After Bound": "优化后瓶颈",
    "TOTAL": "合计", "Measured Kernel (msprof)": "实测内核 (msprof)", "Kernel Measured (us)": "实测内核耗时 (us)",
    "Measured Sum (us)": "实测总耗时 (us)", "Bottleneck": "瓶颈", "Logical Role": "逻辑角色",
    "Observation Status": "观测状态", "Qualified Matches": "合格匹配数",
    "Bound": "主导瓶颈", "SubgraphRegion": "子图区域", "capture_segment_id": "捕获片段编号",
    "L* (ns)": "物理下界 L* (ns)", "idle_or_wait": "空闲与等待",
    "exposed_host_bubble": "暴露的主机调度空档", "step_conservation_err_ns": "单步守恒误差 (ns)",
    "memory_bound": "HBM 瓶颈", "cube_bound": "Cube 瓶颈", "vector_bound": "Vector 瓶颈",
    "link_bound": "链路瓶颈", "host_h2d_bound": "主机到设备传输瓶颈", "launch_bound": "启动延迟瓶颈",
    "eliminated": "已移除", "added": "已新增",
    "Sim Op ID": "仿真算子编号", "L2 Hit %": "L2 命中率 (%)", "L* Floor (us)": "物理下界 L* (us)",
    "Sim Pred (us)": "仿真预测 (us)", "APE %": "绝对百分比误差 (%)", "(Unmatched)": "（未匹配）",
    "compatible": "兼容", "incompatible": "不兼容", "unidentified": "未识别来源",
}


@dataclass(frozen=True, slots=True)
class BreakdownSheetReceipt:
    row_spans: dict[int, tuple[int, int]]
    last_detail_row: int
    grand_total_row: int
    idle_row: int = 0
    idle_before_ns: int = 0
    idle_after_ns: int = 0


def _nz_layout(layout: str, dtype: str) -> str:
    layout = layout.upper()
    if layout != "NZ" and not layout.startswith("FRACTAL_NZ"):
        return ""
    prefix = "FRACTAL_NZ_C0_"
    if layout.startswith(prefix):
        return f"FRACTAL_NZ(C0={layout.removeprefix(prefix)})"
    try:
        return f"FRACTAL_NZ(C0={256 // _elem_bits_for_dtype(dtype)})"
    except ModelingError:
        return "FRACTAL_NZ(C0 unavailable)"


def _fractal_nz(op: OperatorExportRow) -> str:
    layouts: list[str] = []
    abi = op.abi_invocation.value if op.abi_invocation.present else None
    if abi is not None:
        for arg in (*abi.inputs, *abi.outputs):
            for tensor in arg.list_items or (arg,):
                layout = _nz_layout(tensor.storage_format or "", tensor.dtype or "")
                if layout:
                    layouts.append(f"{tensor.name}: {layout}")
    precision = op.precision_abi.value if op.precision_abi.present else None
    if not layouts and precision is not None:
        layout = _nz_layout(precision.weight_layout, precision.weight_dtype)
        if layout:
            layouts.append(f"Weight: {layout}")
    return "\n".join(layouts)


def _setup_breakdown(ws: Worksheet, headers: Sequence[str]) -> None:
    write_banner(ws, 1, len(headers), "Kernel Breakdown & Regions")
    apply_col_widths(ws, tuple(26 if col < 4 else 20 for col in range(len(headers))))
    write_headers(ws, 2, headers)
    ws.freeze_panes(2, 3)


def _step_accounting(bundle: ExportBundle, exposed_ns: int) -> tuple[int, int, int, int]:
    kpi = bundle.kpi_receipt.value if bundle.kpi_receipt.present else None
    if kpi is not None:
        host = kpi.non_operator_host_bubble_ns(exposed_ns)
        return kpi.step_span_ns, kpi.idle_or_wait_ns, host, kpi.step_span_ns - kpi.idle_or_wait_ns - host - exposed_ns
    span = bundle_step_int_ns(bundle)
    idle = max(0, span - exposed_ns)
    return span, idle, 0, span - idle - exposed_ns


def _write_totals(ws: Worksheet, row: int, col: int, total: int, residual: int) -> None:
    ws.set_cell(row, 1, "TOTAL", style=STYLE_TOTAL_TEXT)
    letter = column_letter(col)
    ws.set_cell(row, col, total - residual, formula=f"SUM({letter}{DATA_START_ROW}:{letter}{row - 1})", style=STYLE_INT)
    ws.set_cell(row + 1, 1, "step_conservation_err_ns", style=STYLE_TEXT)
    ws.set_cell(row + 1, col, residual, style=STYLE_INT)


def populate_standalone_breakdown_sheet(ws: Worksheet, bundle: ExportBundle) -> BreakdownSheetReceipt:
    _setup_breakdown(ws, _STANDALONE_HEADERS)
    total = 0
    for index, op in enumerate(bundle.operators, DATA_START_ROW):
        exposed = op.exposed_ns if bundle.kpi_receipt.present else op_exposed_int_ns(op, op.repeat_count)
        lstar = op.l_star_ns if bundle.kpi_receipt.present else op_lstar_int_ns(op, op.repeat_count)
        write_values(ws, index, (
            op.archetype_title or op.layer_label, op.submodule, op.op_id, op.repeat_count,
            op.ascend_kernel or op.recipe, " / ".join(filter(None, (op.core_type, op.stream))),
            op.tensor_contract or f"{op.shape} {op.dtype}", _fractal_nz(op), op.subgraph_region,
            op.capture_segment_id, op.dur_us, exposed, lstar, op.dominant_bound,
        ))
        total += exposed
    idle_row = DATA_START_ROW + len(bundle.operators)
    span, idle, host_bubble, residual = _step_accounting(bundle, total)
    ws.set_cell(idle_row, 1, "idle_or_wait", style=STYLE_TEXT)
    ws.set_cell(idle_row, 12, idle, style=STYLE_INT)
    ws.set_auto_filter(f"A2:N{idle_row - 1}")
    bubble_row = idle_row + 1
    ws.set_cell(bubble_row, 1, "exposed_host_bubble", style=STYLE_TEXT)
    ws.set_cell(bubble_row, 12, host_bubble, style=STYLE_INT)
    _write_totals(ws, bubble_row + 1, 12, span, residual)
    return BreakdownSheetReceipt({}, bubble_row, bubble_row + 1, idle_row, idle, 0)


def _join_ops(operators: Sequence[OperatorExportRow], field: Callable[[OperatorExportRow], str]) -> str:
    return "\n".join({value: None for op in operators if (value := field(op))})


def _group_ns(ops: Sequence[OperatorExportRow], repeats: int, *, lstar: bool = False) -> int:
    resolve = op_lstar_int_ns if lstar else op_exposed_int_ns
    return sum(resolve(op, repeats) for op in ops)


def _side_values(
    before: Sequence[OperatorExportRow],
    after: Sequence[OperatorExportRow],
    field: Callable[[OperatorExportRow], str],
) -> str:
    return " → ".join((_join_ops(before, field) or "—", _join_ops(after, field) or "—"))


def populate_comparison_breakdown_sheet(
    ws: Worksheet,
    before_bundle: ExportBundle,
    after_bundle: ExportBundle,
    aligned_rows: Sequence[AlignedComparisonRow],
    group_accounting: Sequence[GroupAccounting] = (),
) -> BreakdownSheetReceipt:
    _setup_breakdown(ws, _COMPARISON_HEADERS)
    spans = {}
    before_exposed = after_exposed = 0
    accounting = {group.row_index: group for group in group_accounting}
    for index, item in enumerate(aligned_rows):
        row = DATA_START_ROW + index
        before, after = item.before_ops, item.after_ops
        b_repeat, a_repeat = item.effective_before_repeat, item.effective_after_repeat
        b_ns, a_ns = _group_ns(before, b_repeat), _group_ns(after, a_repeat)
        ws.set_cell(row, 15, b_ns - a_ns, formula=f"M{row}-N{row}", style=STYLE_INT)
        write_values(ws, row, (
            item.archetype_title or item.archetype_id, item.submodule, item.relation,
            _join_ops(before, lambda op: op.op_id), _join_ops(after, lambda op: op.op_id), b_repeat, a_repeat,
            _join_ops(before, lambda op: op.ascend_kernel), _join_ops(after, lambda op: op.ascend_kernel),
            "\n".join({layout: None for op in (*before, *after) if (layout := _fractal_nz(op))}),
            _side_values(before, after, lambda op: op.subgraph_region),
            _side_values(before, after, lambda op: op.capture_segment_id), b_ns, a_ns,
        ))
        acct = accounting.get(index)
        write_values(ws, row, (
            _group_ns(after, a_repeat, lstar=True), _join_ops(before, lambda op: op.dominant_bound),
            _join_ops(after, lambda op: op.dominant_bound), item.action_note or (acct.reason if acct else ""),
        ), start_col=16)
        before_exposed += b_ns
        after_exposed += a_ns
        spans[index] = (row, row)
    idle_row = DATA_START_ROW + len(aligned_rows)
    b_span, b_idle, b_host, b_residual = _step_accounting(before_bundle, before_exposed)
    a_span, a_idle, a_host, a_residual = _step_accounting(after_bundle, after_exposed)
    for row, name, before_ns, after_ns in (
        (idle_row, "idle_or_wait", b_idle, a_idle),
        (idle_row + 1, "exposed_host_bubble", b_host, a_host),
    ):
        ws.set_cell(row, 1, name, style=STYLE_TEXT)
        write_values(ws, row, (before_ns, after_ns), start_col=13)
        ws.set_cell(row, 15, before_ns - after_ns, formula=f"M{row}-N{row}", style=STYLE_INT)
    ws.set_auto_filter(f"A2:S{idle_row - 1}")
    total_row = idle_row + 2
    _write_totals(ws, total_row, 13, b_span, b_residual)
    _write_totals(ws, total_row, 14, a_span, a_residual)
    ws.set_cell(total_row, 15, b_span - b_residual - a_span + a_residual,
                formula=f"M{total_row}-N{total_row}", style=STYLE_INT)
    return BreakdownSheetReceipt(spans, total_row - 1, total_row, idle_row, b_idle, a_idle)


def populate_measured_calibration_sheet(ws: Worksheet, bundle: ExportBundle) -> None:
    """Conditional sheet emitted ONLY when ``observations_path`` is supplied."""
    apply_col_widths(ws, MEAS_COL_WIDTHS)
    ws.freeze_panes(2, 2)
    rec = bundle.reconciliation.value if bundle.reconciliation.present else None
    src_lbl = rec.source_label if rec is not None else "msprof"
    write_banner(
        ws, 1, MEAS_COLS,
        f"msprof 1-to-1 Alignment ({src_lbl}) | {bundle.model_name} @ {bundle.hardware_sku}",
        STYLE_TITLE,
    )
    headers = (
        "Archetype", "Submodule", "Sim Op ID", "Logical Role", "Ascend Kernel",
        "Rank-Local Shapes & Dtype", "L2 Hit %", "L* Floor (us)", "Sim Pred (us)",
        "Measured Kernel (msprof)", "Kernel Measured (us)", "Measured Sum (us)",
        "APE %", "Bottleneck",
    )
    write_headers(ws, 2, headers)

    row_cursor = MEAS_DATA_START_ROW
    for op in bundle.operators:
        k_count = max(1, len(op.measured_kernels))
        r_start = row_cursor
        r_end = row_cursor + k_count - 1
        write_row(ws, r_start, (
            (op.archetype_title or op.layer_label, None, STYLE_TEXT_WRAP),
            (op.submodule, None, STYLE_TEXT_WRAP), (op.op_id, None, STYLE_TEXT),
            (op.logical_role, None, STYLE_TEXT_WRAP), (op.ascend_kernel, None, STYLE_TEXT_WRAP),
            (op.tensor_contract, None, STYLE_TEXT_WRAP), (op.l2_hit_pct / PCT_DIVISOR, None, STYLE_PCT),
            (op.l_star_lean_us, None, STYLE_FLOAT3), (op.dur_us, None, STYLE_FLOAT3),
        ))
        if op.measured_kernels:
            for offset, k_row in enumerate(op.measured_kernels):
                ws.set_cell(r_start + offset, MEAS_COL_KERN_NAME, k_row.name, style=STYLE_TEXT)
                ws.set_cell(r_start + offset, MEAS_COL_KERN_US, k_row.duration_us, style=STYLE_FLOAT3)
            ws.set_cell(r_start, MEAS_COL_SUM_US, sum(kernel.duration_us for kernel in op.measured_kernels), formula=f"=SUM(K{r_start}:K{r_end})", style=STYLE_FLOAT3)
            ws.set_cell(r_start, MEAS_COL_APE, ((op.ape_pct.value if op.ape_pct.status == "present" else None) / PCT_DIVISOR) if op.ape_pct.status == "present" else 0.0, formula=f"=IF(L{r_start}>0,ABS(I{r_start}-L{r_start})/L{r_start},0)", style=STYLE_PCT)
        else:
            write_row(ws, r_start, (
                ("(Unmatched)", None, STYLE_TEXT), (None, None, STYLE_FLOAT3),
                (None, None, STYLE_FLOAT3), (None, None, STYLE_PCT),
            ), start_col=MEAS_COL_KERN_NAME)
        ws.set_cell(r_start, MEAS_COL_BOUND, op.bound_display, style=STYLE_TEXT)
        if k_count > 1:
            for col in MEAS_SIM_MERGE_COLS:
                ws.merge_range(r_start, col, r_end, col)
        row_cursor = r_end + 1

    data_end = row_cursor - 1
    tot_row = row_cursor
    ws.set_cell(tot_row, 1, "TOTAL", style=STYLE_TOTAL_TEXT)
    ws.merge_range(tot_row, 1, tot_row, MEAS_COL_SIM_US - 2)
    total_vals = (
        sum(op.l_star_lean_us for op in bundle.operators),
        sum(op.dur_us for op in bundle.operators),
        sum(k.duration_us for op in bundle.operators for k in op.measured_kernels),
        sum((op.measured_sum_us.value if op.measured_sum_us.status == "present" else None) or 0.0 for op in bundle.operators),
    )
    for col, val in zip(MEAS_TOTAL_SUM_COLS, total_vals, strict=True):
        c_let = column_letter(col)
        formula = f"=SUM({c_let}{MEAS_DATA_START_ROW}:{c_let}{data_end})" if data_end >= MEAS_DATA_START_ROW else "=0"
        ws.set_cell(tot_row, col, val, formula=formula, style=STYLE_TOTAL_FLOAT3)
    meas_tot = sum((op.measured_sum_us.value if op.measured_sum_us.status == "present" else None) or 0.0 for op in bundle.operators)
    sim_tot = sum(op.dur_us for op in bundle.operators if ((op.measured_sum_us.value if op.measured_sum_us.status == "present" else None) or 0.0) > 0.0)
    agg_ape = (abs(sim_tot - meas_tot) / meas_tot) if meas_tot > 0.0 else 0.0
    ape_formula = (
        f'=IF(L{tot_row}>0,ABS(SUMIF(L{MEAS_DATA_START_ROW}:L{data_end},">0",I{MEAS_DATA_START_ROW}:I{data_end})-L{tot_row})/L{tot_row},0)'
        if data_end >= MEAS_DATA_START_ROW else "=0"
    )
    ws.set_cell(tot_row, MEAS_COL_APE, agg_ape, formula=ape_formula, style=STYLE_TOTAL_PCT)
    basis = bundle.calibration_basis.value if bundle.calibration_basis.present else None
    write_values(ws, tot_row + 2, ("Observation Status", basis["status"] if basis else "unidentified",
                                   "Qualified Matches", basis["qualified_matches"] if basis else 0))
    ws.validate_max_column(MEAS_COLS)


