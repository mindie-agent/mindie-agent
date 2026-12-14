# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Project immutable operator rows into scaling curves and workbooks."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from operator import itemgetter

from mindie_agent.sim.schema.bench_matrix import (
    OperatorMatrixRow,
    StepSummary,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.report import FabricOperatorCurvePoint, matrix_hbm_bytes

from .matrix_tables import (
    _BYTES_PER_MB,
    _CLIFF_DISPLAY_LABELS,
    _COL_WIDTH_PAD_CHARS,
    _FABRIC_MODEL_LABEL,
    _HEADER_ROW_HEIGHT_PT,
    _MAX_COL_WIDTH_CHARS,
    _MAX_OPERATOR_CHARTS_PER_SHEET,
    _MIN_COL_WIDTH_CHARS,
    _OP_CHART_COL_GAP,
    _OP_CHART_COL_SPAN,
    _OP_CHART_DATA_TABLE_PAD_COLS,
    _OP_CHART_GRID_COLS,
    _OP_CHART_ROW_SPAN,
    _OP_CHART_ROW_STRIDE,
    _PCT_SCALE,
    _STEP_CHART_ANCHOR_COL_END,
    _STEP_CHART_ANCHOR_COL_START,
    _STEP_CHART_LAT_ROW_END,
    _STEP_CHART_LAT_ROW_START,
    _STEP_CHART_UTIL_ROW_END,
    _STEP_CHART_UTIL_ROW_START,
    CATALOG_COLUMNS,
    HW_NOMINAL_COLUMNS,
    OPERATOR_CATALOG_INDEX_COLUMNS,
    OPERATOR_CHART_INDEX_COLUMNS,
    OPERATOR_SCALING_CURVE_COLUMNS,
    OUTWARD_OP_COLUMNS,
    SCALING_CURVE_COLUMNS,
    STEP_SUMMARY_COLUMNS,
    _display_arm_label,
    _dominant_row_rank,
    _outward_op_row_values,
    _sanitize_outward_str,
    _TableCell,
)
from .ooxml import (
    STYLE_ALERT_HIGH,
    STYLE_FLOAT2,
    STYLE_FLOAT3,
    STYLE_HEADER,
    STYLE_INT,
    STYLE_TEXT,
    ChartSeries,
    LineChartSpec,
    Workbook,
    WorkbookParts,
    Worksheet,
    column_letter,
)
from .xlsx_summary import phase_label


def _build_scaling_curve_rows(
    model_rows: Sequence[OperatorMatrixRow],
    model_steps: Sequence[StepSummary],
    *,
    stage_by_cell: Mapping[str, str] | None = None,
    multi_stage: bool = False,
) -> list[list[_TableCell]]:
    out: list[list[_TableCell]] = []
    # 1. Step-level scaling rows (one per admissible step point; graph-derived bound, honest empty P99)
    by_cell_rows: dict[str, list[OperatorMatrixRow]] = defaultdict(list)
    for r in model_rows:
        by_cell_rows[r.cell_id].append(r)

    def step_key(step: StepSummary) -> tuple[str, str, str, int, int]:
        return step.sku, step.phase, step.parallel_arm, step.concurrency, step.seq_len

    for step in sorted(model_steps, key=step_key):
        if not step.admissible:
            continue
        c_rows = by_cell_rows[step.cell_id]
        if stage_by_cell is not None and step.cell_id in stage_by_cell:
            st_lbl = stage_by_cell[step.cell_id]
        elif c_rows:
            st_lbl = c_rows[0].stage
        elif multi_stage:
            raise ModelingError(f"matrix_missing_step_stage:{step.cell_id}")
        else:
            st_lbl = ""
        cliff_lbl = _CLIFF_DISPLAY_LABELS[c_rows[0].seq_point_kind] if c_rows else ""
        out.append([
            _sanitize_outward_str(step.model_id),
            _sanitize_outward_str(step.sku),
            phase_label(step.phase),
            _display_arm_label(step.parallel_arm, stage=st_lbl, multi_stage=multi_stage),
            "Step Total",
            int(step.seq_len),
            int(step.concurrency),
            cliff_lbl,
            round(step.l_star_step_us.value, 3),
            round(float(step.sim_step_us.value), 3),
            round(float(step.measured_step_us.value), 3) if step.measured_step_us.status == "present" else "",
            "",
            round(float(step.step_sim_mfu_pct), 2),
            round(float(step.hbm_bus_util_pct), 2),
            round(float(step.model_mbu_pct), 2),
            "",
        ])
    # 2. Per-operator scaling rows (deduplicated per cell & op_scope to eliminate duplicate-X sawtooth)
    best_by_point: dict[tuple[str, str, str, str, str, int, int], OperatorMatrixRow] = {}
    for r in model_rows:
        op_scope = _sanitize_outward_str(f"{r.op_type or r.family}: {r.kernel_name or r.upstream_abi}")
        arm_disp = _display_arm_label(r.parallel_arm, stage=r.stage, multi_stage=multi_stage)
        pt_key = (
            _sanitize_outward_str(r.model_id),
            _sanitize_outward_str(r.sku),
            phase_label(r.phase),
            arm_disp,
            op_scope,
            int(r.concurrency),
            int(r.seq_len),
        )
        prev = best_by_point.get(pt_key)
        if prev is None or _dominant_row_rank(r) > _dominant_row_rank(prev):
            best_by_point[pt_key] = r
    for pt_key in sorted(best_by_point):
        model_s, sku_s, phase_s, arm_disp, op_scope, conc_i, seq_i = pt_key
        r = best_by_point[pt_key]
        out.append([
            model_s,
            sku_s,
            phase_s,
            arm_disp,
            op_scope,
            seq_i,
            conc_i,
            _CLIFF_DISPLAY_LABELS[r.seq_point_kind],
            round(float(r.nominal_theo_us), 3),
            round(float(r.per_call_stage0_us), 3),
            round(float(r.measured_us.value), 3) if r.measured_us.status == "present" else "",
            round(float(r.measured_p99_us.value), 3) if r.measured_p99_us.status == "present" else "",
            round(float(r.sim_mfu_pct), 2),
            round(float(r.sim_mbu_rw_pct), 2),
            "",
            round(float(r.sim_mbu_read_pct), 2),
        ])
    return out


def _build_operator_scaling_curves(
    op_rows: Sequence[OperatorMatrixRow],
    *,
    fabric_points: Sequence[FabricOperatorCurvePoint] = (),
    multi_stage: bool = False,
) -> list[list[str | int | float]]:
    """[Cohesive-Pipeline] Build deduplicated contiguous per-operator scaling curves across models and fabric."""
    seqs_by_grp: dict[tuple[str, str, str, str, str, str], set[int]] = defaultdict(set)
    batches_by_grp: dict[tuple[str, str, str, str, str, str], set[int]] = defaultdict(set)
    sigs_by_pt: dict[
        tuple[str, str, str, str, str, str, int, int], set[tuple[str, int, int, int, int, int]],
    ] = defaultdict(set)
    for r in op_rows:
        op_type = _sanitize_outward_str(r.op_type or r.family)
        kern = _sanitize_outward_str(r.kernel_name or r.upstream_abi)
        arm_disp = _display_arm_label(r.parallel_arm, stage=r.stage, multi_stage=multi_stage)
        grp_k = (
            op_type, kern, _sanitize_outward_str(r.sku), _sanitize_outward_str(r.model_id),
            phase_label(r.phase), arm_disp,
        )
        seq_i, batch_i = int(r.seq_len), int(r.concurrency)
        seqs_by_grp[grp_k].add(seq_i)
        batches_by_grp[grp_k].add(batch_i)
        phys_sig = (
            str(r.input_shapes),
            int(r.cube_flops),
            int(r.vector_ops),
            int(r.hbm_read_bytes),
            int(r.hbm_write_bytes),
            int(r.link_bytes),
        )
        sigs_by_pt[(*grp_k, seq_i, batch_i)].add(phys_sig)

    seq_sensitive_grp: dict[tuple[str, str, str, str, str, str], bool] = {}
    batch_sensitive_grp: dict[tuple[str, str, str, str, str, str], bool] = {}
    for grp_k in seqs_by_grp:
        seq_sensitive_grp[grp_k] = any(
            len({frozenset(sigs_by_pt[(*grp_k, s, b)]) for s in seqs_by_grp[grp_k] if (*grp_k, s, b) in sigs_by_pt}) > 1
            for b in batches_by_grp[grp_k]
        )
        batch_sensitive_grp[grp_k] = any(
            len({frozenset(sigs_by_pt[(*grp_k, s, b)]) for b in batches_by_grp[grp_k] if (*grp_k, s, b) in sigs_by_pt}) > 1
            for s in seqs_by_grp[grp_k]
        )

    dedup_model: dict[tuple[str, str, str, str, str, str, str, str, int], OperatorMatrixRow] = {}
    for r in op_rows:
        op_type = _sanitize_outward_str(r.op_type or r.family)
        kern = _sanitize_outward_str(r.kernel_name or r.upstream_abi)
        sku_s = _sanitize_outward_str(r.sku)
        model_s = _sanitize_outward_str(r.model_id)
        phase_s = phase_label(r.phase)
        arm_disp = _display_arm_label(r.parallel_arm, stage=r.stage, multi_stage=multi_stage)
        grp_k = (op_type, kern, sku_s, model_s, phase_s, arm_disp)
        has_multi_seq = len(seqs_by_grp[grp_k]) >= 2
        has_multi_batch = len(batches_by_grp[grp_k]) >= 2
        seq_sens = seq_sensitive_grp[grp_k]
        batch_sens = batch_sensitive_grp[grp_k]
        axes_to_emit: list[tuple[str, int, str]] = []
        if has_multi_batch and (batch_sens or not has_multi_seq):
            axes_to_emit.append(("Batch Size", int(r.concurrency), f"Seq={int(r.seq_len)}"))
        if (has_multi_seq and seq_sens) or not axes_to_emit:
            axes_to_emit.append(("Sequence Length", int(r.seq_len), f"Batch={int(r.concurrency)}"))
        for x_axis, x_val, fixed_slice in axes_to_emit:
            dedup_key = (op_type, kern, sku_s, model_s, phase_s, arm_disp, fixed_slice, x_axis, x_val)
            prev = dedup_model.get(dedup_key)
            if prev is None or _dominant_row_rank(r) > _dominant_row_rank(prev):
                dedup_model[dedup_key] = r

    merged_rows: dict[tuple[str, str, str, str, str, str, str, str, int], list[str | int | float]] = {}
    for dedup_key, r in dedup_model.items():
        op_type, kern, sku_s, model_s, phase_s, arm_disp, fixed_slice, x_axis, x_val = dedup_key
        bandwidth = r.achieved_bw_gbps
        merged_rows[dedup_key] = [
            op_type,
            kern,
            _sanitize_outward_str(r.accelerator_core),
            sku_s,
            model_s,
            phase_s,
            arm_disp,
            fixed_slice,
            x_axis,
            x_val,
            _sanitize_outward_str(r.input_shapes),
            _sanitize_outward_str(r.output_shapes),
            round(float(r.nominal_theo_us), 3),
            round(float(r.per_call_stage0_us), 3),
            round(float(r.measured_us.value), 3) if r.measured_us.status == "present" else "",
            round(float(r.measured_p99_us.value), 3) if r.measured_p99_us.status == "present" else "",
            _sanitize_outward_str(r.bound_type),
            round(float(r.hbm_read_bytes) / _BYTES_PER_MB, 4),
            round(float(r.hbm_write_bytes) / _BYTES_PER_MB, 4),
            round(r.sim_mfu_pct, 2) if r.cube_flops else "",
            round(r.sim_vec_mfu_pct.value, 2) if r.sim_vec_mfu_pct.status == "present" else "",
            round(bandwidth.value, 2) if bandwidth.status == "present" else "",
            r.link_tier if r.link_bytes else "HBM" if matrix_hbm_bytes(r) else "",
            "" if bandwidth.status == "present" else "No timed bandwidth traffic",
            "" if r.sim_vec_mfu_pct.status == "present" else "No vector work" if not r.vector_ops else "Vector utilization unavailable",
        ]

    for pt in fabric_points:
        op_type = _sanitize_outward_str(pt.op_type)
        kern = _sanitize_outward_str(pt.kernel_name)
        sku_s = _sanitize_outward_str(pt.sku)
        arm_disp = _sanitize_outward_str(f"{pt.route} ({pt.participants}P)")
        fixed_slice = _sanitize_outward_str(f"Ranks={pt.participants} ({pt.route})")
        x_axis = "Message Bytes"
        x_val = int(pt.payload_bytes)
        dedup_key = (op_type, kern, sku_s, _FABRIC_MODEL_LABEL, "Fabric", arm_disp, fixed_slice, x_axis, x_val)
        shape_tag = f"[{x_val}B x {int(pt.participants)}P]"
        merged_rows[dedup_key] = [
            op_type,
            kern,
            "HCCL",
            sku_s,
            _FABRIC_MODEL_LABEL,
            "Fabric",
            arm_disp,
            fixed_slice,
            x_axis,
            x_val,
            shape_tag,
            shape_tag,
            round(float(pt.nominal_theo_us), 3),
            round(float(pt.predicted_us), 3),
            round(pt.measured_p50_us.value, 3) if pt.measured_p50_us.status == "present" else "",
            round(pt.measured_p99_us.value, 3) if pt.measured_p99_us.status == "present" else "",
            _sanitize_outward_str(pt.bound_type),
            0.0,
            0.0,
            "",
            "",
            round(float(pt.achieved_bw_gb_s), 2),
            pt.route,
            "",
            "Fabric collective",
        ]

    return [merged_rows[k] for k in sorted(merged_rows)]


def _build_operator_catalog_index(curve_rows: Sequence[Sequence[_TableCell]]) -> list[list[_TableCell]]:
    idx_map = {name: i for i, name in enumerate(OPERATOR_SCALING_CURVE_COLUMNS)}
    grouped: dict[tuple[str, str], list[Sequence[_TableCell]]] = defaultdict(list)
    for row in curve_rows:
        grouped[(str(row[idx_map["OP Type"]]), str(row[idx_map["Kernel Name"]]))].append(row)

    out: list[list[_TableCell]] = []
    for (op_type, kern), grp in sorted(grouped.items()):
        cores = sorted({str(r[idx_map["Accelerator Core"]]) for r in grp})
        phases = {str(r[idx_map["Phase"]]) for r in grp}
        scope = "Fabric Collective" if phases == {"Fabric"} else (
            "Model + Fabric" if "Fabric" in phases else "Model Operator"
        )
        skus = {str(r[idx_map["Ascend SKU"]]) for r in grp}
        models = {str(r[idx_map["Model"]]) for r in grp}
        series_keys = {
            (
                str(r[idx_map["Ascend SKU"]]),
                str(r[idx_map["Model"]]),
                str(r[idx_map["Phase"]]),
                str(r[idx_map["Parallel Config"]]),
                str(r[idx_map["Fixed Slice"]]),
                str(r[idx_map["X Axis"]]),
            )
            for r in grp
        }
        x_axes = sorted({str(r[idx_map["X Axis"]]) for r in grp})
        xs = [int(r[idx_map["X Value"]]) for r in grp]
        preds = [float(r[idx_map["Predicted Task Duration(us)"]]) for r in grp]
        effs = [
            (float(r[idx_map["Theoretical Roofline(us)"]]) / float(r[idx_map["Predicted Task Duration(us)"]])) * _PCT_SCALE
            for r in grp
            if float(r[idx_map["Predicted Task Duration(us)"]]) > 0.0 and float(r[idx_map["Theoretical Roofline(us)"]]) > 0.0
        ]
        apes = [
            abs(float(r[idx_map["Predicted Task Duration(us)"]]) - float(r[idx_map["msprof P50(us)"]]))
            / float(r[idx_map["msprof P50(us)"]]) * _PCT_SCALE
            for r in grp
            if r[idx_map["msprof P50(us)"]] != "" and float(r[idx_map["msprof P50(us)"]]) > 0.0
        ]
        bound_counts: dict[str, int] = defaultdict(int)
        for r in grp:
            bound_counts[str(r[idx_map["Roofline Bound"]])] += 1
        primary_bound = max(sorted(bound_counts.items()), key=itemgetter(1))[0]
        mean_eff = round(sum(effs) / float(len(effs)), 2) if effs else 0.0
        mean_ape: _TableCell = round(sum(apes) / float(len(apes)), 2) if apes else ""
        out.append([
            op_type,
            kern,
            ", ".join(cores),
            scope,
            len(skus),
            len(models),
            len(series_keys),
            len(grp),
            " / ".join(x_axes),
            min(xs),
            max(xs),
            round(min(preds), 3),
            round(max(preds), 3),
            mean_eff,
            len(apes),
            mean_ape,
            primary_bound,
        ])
    return out


def _populate_table_sheet(
    ws: Worksheet, headers: Sequence[str], rows: Sequence[Sequence[_TableCell]],
) -> None:
    ws.freeze_panes(1, 0)
    ws.set_row_height(1, _HEADER_ROW_HEIGHT_PT)
    for col_idx, heading in enumerate(headers, start=1):
        ws.set_cell(1, col_idx, heading, style=STYLE_HEADER)
        ws.set_col_width(
            col_idx,
            max(_MIN_COL_WIDTH_CHARS, min(_MAX_COL_WIDTH_CHARS, float(len(heading)) + _COL_WIDTH_PAD_CHARS)),
        )
    for row_offset, rvals in enumerate(rows, start=2):
        for col_idx, val in enumerate(rvals, start=1):
            match val:
                case str():
                    ws.set_cell(row_offset, col_idx, val or None, style=STYLE_TEXT)
                case bool():
                    ws.set_cell(row_offset, col_idx, "Yes" if val else "No", style=STYLE_TEXT)
                case int():
                    ws.set_cell(row_offset, col_idx, val, style=STYLE_INT)
                case float():
                    style = STYLE_FLOAT2 if headers[col_idx - 1] == "Total TFLOPs" else STYLE_FLOAT3
                    ws.set_cell(row_offset, col_idx, val, style=style)


_ChartSpan = tuple[int, int, Sequence[_TableCell], bool, float]


def _attach_operator_line_charts(
    chart_ws: Worksheet,
    data_sheet_name: str,
    curve_rows: Sequence[Sequence[_TableCell]],
    *,
    anchor_col_start: int,
    max_charts: int = _MAX_OPERATOR_CHARTS_PER_SHEET,
) -> list[list[_TableCell]]:
    """Attach non-overlapping native OOXML ``<c:lineChart>`` charts per unique canonical operator."""
    if not curve_rows:
        return []
    col_i = {name: i for i, name in enumerate(OPERATOR_SCALING_CURVE_COLUMNS)}
    x_col = column_letter(col_i["X Value"] + 1)
    theo_col = column_letter(col_i["Theoretical Roofline(us)"] + 1)
    pred_col = column_letter(col_i["Predicted Task Duration(us)"] + 1)
    p50_col = column_letter(col_i["msprof P50(us)"] + 1)
    p99_col = column_letter(col_i["msprof P99(us)"] + 1)
    last_col_l = column_letter(len(OPERATOR_SCALING_CURVE_COLUMNS))

    # Identify contiguous series spans (start_row, end_row) in 1-based Excel row indices.
    spans_by_op: dict[tuple[str, str], list[_ChartSpan]] = defaultdict(list)
    cur_key: tuple[str, str, str, str, str, str, str, str] | None = None
    span_start = 2
    span_has_meas = False
    span_max_pred = 0.0
    span_first: Sequence[_TableCell] = curve_rows[0]

    def _flush_span(end_row: int) -> None:
        if cur_key is None:
            return
        spans_by_op[(cur_key[0], cur_key[1])].append(
            (span_start, end_row, span_first, span_has_meas, span_max_pred),
        )

    for offset, row in enumerate(curve_rows, start=2):
        series_key = (
            str(row[col_i["OP Type"]]),
            str(row[col_i["Kernel Name"]]),
            str(row[col_i["Ascend SKU"]]),
            str(row[col_i["Model"]]),
            str(row[col_i["Phase"]]),
            str(row[col_i["Parallel Config"]]),
            str(row[col_i["Fixed Slice"]]),
            str(row[col_i["X Axis"]]),
        )
        has_m = row[col_i["msprof P50(us)"]] != ""
        pred_v = float(row[col_i["Predicted Task Duration(us)"]])
        if series_key != cur_key:
            _flush_span(offset - 1)
            cur_key = series_key
            span_start = offset
            span_first = row
            span_has_meas = has_m
            span_max_pred = pred_v
        else:
            span_has_meas = span_has_meas or has_m
            span_max_pred = max(span_max_pred, pred_v)
    _flush_span(len(curve_rows) + 1)

    def span_key(span: _ChartSpan) -> tuple[int, int, float, int]:
        start, end, _, has_measurement, prediction = span
        return int(has_measurement), end - start + 1, prediction, -start

    def chart_key(item: tuple[tuple[str, str], _ChartSpan]) -> tuple[int, float, str, str]:
        (op_type, kernel), (start, end, _, _, prediction) = item
        return int(end - start + 1 < 2), -prediction, op_type, kernel

    selected = [(op_key, max(spans, key=span_key)) for op_key, spans in sorted(spans_by_op.items())]
    selected.sort(key=chart_key)
    chart_index_rows: list[list[_TableCell]] = []
    for chart_idx, ((op_type, kern), (r_start, r_end, rep, _has_m, _max_p)) in enumerate(selected[:max_charts]):
        sku_s = str(rep[col_i["Ascend SKU"]])
        model_s = str(rep[col_i["Model"]])
        phase_s = str(rep[col_i["Phase"]])
        arm_s = str(rep[col_i["Parallel Config"]])
        slice_s = str(rep[col_i["Fixed Slice"]])
        x_axis_s = str(rep[col_i["X Axis"]])
        grid_col = chart_idx % _OP_CHART_GRID_COLS
        grid_row = chart_idx // _OP_CHART_GRID_COLS
        c1 = anchor_col_start + grid_col * (_OP_CHART_COL_SPAN + _OP_CHART_COL_GAP)
        c2 = c1 + _OP_CHART_COL_SPAN
        r1 = 1 + grid_row * _OP_CHART_ROW_STRIDE
        r2 = r1 + _OP_CHART_ROW_SPAN
        cat_ref = f"{data_sheet_name}!${x_col}${r_start}:${x_col}${r_end}"
        chart_ws.add_line_chart(LineChartSpec(
            title=f"{op_type} ({kern}) | {sku_s} {phase_s} {slice_s}",
            x_title=x_axis_s,
            y_title="Duration (us)",
            anchor_from=(c1, r1),
            anchor_to=(c2, r2),
            series=(
                ChartSeries("Theoretical Roofline(us)", cat_ref, f"{data_sheet_name}!${theo_col}${r_start}:${theo_col}${r_end}", "1F4E78"),
                ChartSeries("Predicted Task Duration(us)", cat_ref, f"{data_sheet_name}!${pred_col}${r_start}:${pred_col}${r_end}", "E67E22"),
                ChartSeries("msprof P50(us)", cat_ref, f"{data_sheet_name}!${p50_col}${r_start}:${p50_col}${r_end}", "2E7D32"),
                ChartSeries("msprof P99(us)", cat_ref, f"{data_sheet_name}!${p99_col}${r_start}:${p99_col}${r_end}", "C62828"),
            ),
        ))
        chart_index_rows.append([
            chart_idx + 1,
            op_type,
            kern,
            sku_s,
            model_s,
            phase_s,
            arm_s,
            slice_s,
            x_axis_s,
            r_end - r_start + 1,
            f"{data_sheet_name}!A{r_start}:{last_col_l}{r_end}",
        ])
    return chart_index_rows


def _prepare_operator_scaling_curves_xlsx(
    catalog_index_rows: Sequence[Sequence[_TableCell]],
    all_op_curve_rows: Sequence[Sequence[_TableCell]],
) -> WorkbookParts:
    """Build standalone 3-sheet ``operators/Operator_Scaling_Curves.xlsx`` with native OOXML charts."""
    wb = Workbook()
    ws_idx = wb.create_sheet("Operator_Catalog_Index")
    _populate_table_sheet(ws_idx, OPERATOR_CATALOG_INDEX_COLUMNS, catalog_index_rows)
    ws_all = wb.create_sheet("All_Operator_Curves")
    _populate_table_sheet(ws_all, OPERATOR_SCALING_CURVE_COLUMNS, all_op_curve_rows)
    ws_charts = wb.create_sheet("Operator_Charts")
    chart_anchor_col = len(OPERATOR_CHART_INDEX_COLUMNS) + _OP_CHART_DATA_TABLE_PAD_COLS
    chart_idx_rows = _attach_operator_line_charts(
        ws_charts,
        "All_Operator_Curves",
        all_op_curve_rows,
        anchor_col_start=chart_anchor_col,
    )
    _populate_table_sheet(ws_charts, OPERATOR_CHART_INDEX_COLUMNS, chart_idx_rows)
    return wb.project()


def _populate_hardware_nominal_sheet(
    ws: Worksheet, nominal_rows: Sequence[Sequence[_TableCell]],
) -> None:
    _populate_table_sheet(ws, HW_NOMINAL_COLUMNS, nominal_rows)
    cube_idx = HW_NOMINAL_COLUMNS.index("Nominal Cube Peak(TFLOPS)") + 1
    vec_idx = HW_NOMINAL_COLUMNS.index("Nominal Vector Peak(TFLOPS)") + 1
    tot_idx = HW_NOMINAL_COLUMNS.index("Nominal Total Peak Cube+Vector(TFLOPS)") + 1
    cube_col = column_letter(cube_idx)
    vec_col = column_letter(vec_idx)
    for r_idx, row in enumerate(nominal_rows, start=2):
        ws.set_cell(r_idx, cube_idx, row[cube_idx - 1], style=STYLE_FLOAT2)
        ws.set_cell(r_idx, vec_idx, row[vec_idx - 1], style=STYLE_FLOAT2)
        ws.set_cell(
            r_idx,
            tot_idx,
            row[tot_idx - 1],
            formula=f"={cube_col}{r_idx}+{vec_col}{r_idx}",
            style=STYLE_FLOAT2,
        )


def _prepare_executive_summary_xlsx(
    nominal_rows: Sequence[Sequence[_TableCell]],
    step_rows: Sequence[Sequence[_TableCell]],
    catalog_rows: Sequence[Sequence[_TableCell]],
    operator_curve_rows: Sequence[Sequence[_TableCell]] = (),
) -> WorkbookParts:
    wb = Workbook()
    ws_step = wb.create_sheet("Executive_Summary")
    _populate_table_sheet(ws_step, STEP_SUMMARY_COLUMNS, step_rows)
    adm_col = STEP_SUMMARY_COLUMNS.index("HBM Admissible") + 1
    for r_idx, row in enumerate(step_rows, start=2):
        if row[adm_col - 1] == "No":
            ws_step.set_cell(r_idx, adm_col, "No", style=STYLE_ALERT_HIGH)
    ws_hw = wb.create_sheet("Hardware_Nominal_Specs")
    _populate_hardware_nominal_sheet(ws_hw, nominal_rows)
    ws_cat = wb.create_sheet("Unique_Kernel_Catalog")
    _populate_table_sheet(ws_cat, CATALOG_COLUMNS, catalog_rows)
    ws_op_charts = wb.create_sheet("Operator_Scaling_Charts")
    _populate_table_sheet(ws_op_charts, OPERATOR_SCALING_CURVE_COLUMNS, operator_curve_rows)
    _attach_operator_line_charts(
        ws_op_charts,
        "Operator_Scaling_Charts",
        operator_curve_rows,
        anchor_col_start=len(OPERATOR_SCALING_CURVE_COLUMNS) + _OP_CHART_DATA_TABLE_PAD_COLS,
    )
    return wb.project()


def _first_contiguous_step_span(scaling_rows: Sequence[Sequence[_TableCell]]) -> tuple[int, int] | None:
    """Return 1-based ``(start_row, end_row)`` of the first clean single-slice Step Total curve."""
    first_slice: tuple[_TableCell, ...] | None = None
    start_row = 2
    end_row = 2
    for offset, row in enumerate(scaling_rows, start=2):
        if row[4] != "Step Total":
            if first_slice is not None:
                break
            continue
        slice_key = (row[0], row[1], row[2], row[3], row[6])
        if first_slice is None:
            first_slice = slice_key
            start_row = offset
            end_row = offset
        elif slice_key == first_slice:
            end_row = offset
        else:
            break
    if first_slice is None:
        return None
    return start_row, end_row


def _prepare_model_operator_breakdown_xlsx(
    nominal_rows: Sequence[Sequence[_TableCell]],
    model_step_rows: Sequence[Sequence[_TableCell]],
    model_op_rows: Sequence[OperatorMatrixRow],
    scaling_rows: Sequence[Sequence[_TableCell]],
    *,
    operator_curve_rows: Sequence[Sequence[_TableCell]] = (),
    multi_stage: bool = False,
) -> WorkbookParts:
    """Build the five-sheet projection from evaluated rows and chart caches."""
    wb = Workbook()
    ws_step = wb.create_sheet("Step_Summary")
    _populate_table_sheet(ws_step, STEP_SUMMARY_COLUMNS, model_step_rows)
    ws_op = wb.create_sheet("Op_Breakdown")
    _populate_table_sheet(ws_op, OUTWARD_OP_COLUMNS, [
        _outward_op_row_values(row, multi_stage=multi_stage) for row in model_op_rows
    ])

    # Sheet 3: Scaling_Curves + Native OOXML Step-Level Line Charts (xl/charts/chart1..2.xml)
    ws_sc = wb.create_sheet("Scaling_Curves")
    _populate_table_sheet(ws_sc, SCALING_CURVE_COLUMNS, scaling_rows)
    if (step_span := _first_contiguous_step_span(scaling_rows)) is not None:
        chart_start, chart_end = step_span
        seq_col_l = column_letter(SCALING_CURVE_COLUMNS.index("Sequence Length") + 1)
        theo_col_l = column_letter(SCALING_CURVE_COLUMNS.index("Theoretical Roofline(us)") + 1)
        pred_col_l = column_letter(SCALING_CURVE_COLUMNS.index("Predicted Task Duration(us)") + 1)
        p50_col_l = column_letter(SCALING_CURVE_COLUMNS.index("msprof Task Duration P50(us)") + 1)
        p99_col_l = column_letter(SCALING_CURVE_COLUMNS.index("msprof Task Duration P99(us)") + 1)
        mfu_col_l = column_letter(SCALING_CURVE_COLUMNS.index("MFU(%)") + 1)
        mbu_col_l = column_letter(SCALING_CURVE_COLUMNS.index("HBM Bandwidth Utilization(%)") + 1)
        model_mbu_col_l = column_letter(SCALING_CURVE_COLUMNS.index("Step Model MBU(%)") + 1)
        cat_ref = f"Scaling_Curves!${seq_col_l}${chart_start}:${seq_col_l}${chart_end}"
        ws_sc.add_line_chart(LineChartSpec(
            title="Latency Scaling: Theoretical Roofline vs Predicted vs msprof",
            x_title="Sequence Length (Tokens)",
            y_title="Duration (us)",
            anchor_from=(_STEP_CHART_ANCHOR_COL_START, _STEP_CHART_LAT_ROW_START),
            anchor_to=(_STEP_CHART_ANCHOR_COL_END, _STEP_CHART_LAT_ROW_END),
            series=(
                ChartSeries("Theoretical Roofline(us)", cat_ref, f"Scaling_Curves!${theo_col_l}${chart_start}:${theo_col_l}${chart_end}", "1F4E78"),
                ChartSeries("Predicted Task Duration(us)", cat_ref, f"Scaling_Curves!${pred_col_l}${chart_start}:${pred_col_l}${chart_end}", "E67E22"),
                ChartSeries("msprof P50(us)", cat_ref, f"Scaling_Curves!${p50_col_l}${chart_start}:${p50_col_l}${chart_end}", "2E7D32"),
                ChartSeries("msprof P99(us)", cat_ref, f"Scaling_Curves!${p99_col_l}${chart_start}:${p99_col_l}${chart_end}", "C62828"),
            ),
        ))
        ws_sc.add_line_chart(LineChartSpec(
            title="Hardware Efficiency Scaling: MFU(%) & HBM Utilization(%)",
            x_title="Sequence Length (Tokens)",
            y_title="Utilization (%)",
            anchor_from=(_STEP_CHART_ANCHOR_COL_START, _STEP_CHART_UTIL_ROW_START),
            anchor_to=(_STEP_CHART_ANCHOR_COL_END, _STEP_CHART_UTIL_ROW_END),
            series=(
                ChartSeries("MFU(%)", cat_ref, f"Scaling_Curves!${mfu_col_l}${chart_start}:${mfu_col_l}${chart_end}", "1F4E78"),
                ChartSeries("HBM Bandwidth Utilization(%)", cat_ref, f"Scaling_Curves!${mbu_col_l}${chart_start}:${mbu_col_l}${chart_end}", "2E7D32"),
                ChartSeries("Step Model MBU(%)", cat_ref, f"Scaling_Curves!${model_mbu_col_l}${chart_start}:${model_mbu_col_l}${chart_end}", "8E44AD"),
            ),
        ))

    # Sheet 4: Operator_Scaling_Charts (contiguous per-operator curves + native OOXML line charts)
    ws_op_charts = wb.create_sheet("Operator_Scaling_Charts")
    _populate_table_sheet(ws_op_charts, OPERATOR_SCALING_CURVE_COLUMNS, operator_curve_rows)
    _attach_operator_line_charts(
        ws_op_charts,
        "Operator_Scaling_Charts",
        operator_curve_rows,
        anchor_col_start=len(OPERATOR_SCALING_CURVE_COLUMNS) + _OP_CHART_DATA_TABLE_PAD_COLS,
    )
    ws_hw = wb.create_sheet("Hardware_Nominal_Specs")
    _populate_hardware_nominal_sheet(ws_hw, nominal_rows)
    return wb.project()


# Pure-English README.md & Interactive Zero-Dependency HTML Viewer
