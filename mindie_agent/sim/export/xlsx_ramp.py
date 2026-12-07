# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Project sampled SLA search and operator trajectories without replaying a batch."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from mindie_agent.sim.ir.sla_ramp import SlaRampPoint
from mindie_agent.sim.schema.export_format import ns_to_ms_exact, ns_to_us_exact
from mindie_agent.sim.schema.report import GIB_BYTES, ExportBundle, OperatorExportRow

from .ooxml import (
    STYLE_ABI_SIGNATURE,
    AreaChartSpec,
    ChartSeries,
    ComboDualAxisChartSpec,
    LineChartSpec,
    Worksheet,
    column_letter,
)
from .xlsx_summary import apply_col_widths, write_banner, write_headers, write_values

SHEET_RAMP = "SLA Concurrency Ramp"
SHEET_TRAJECTORY = "Per-Op Trajectory & ABI"
RAMP_ZH = {
    SHEET_RAMP: "SLA 并发扫描", SHEET_TRAJECTORY: "逐算子轨迹与 ABI", "Concurrency Ramp Unavailable": "并发扫描不可用",
    "Single-Point Ramp": "单点并发评估", "TPS / Allocated Die": "单卡 TPS", "Latency Target (ms)": "延迟目标 (ms)",
    "Step (ms)": "单步耗时 (ms)", "SLA Pass": "SLA 通过", "HBM Pass": "HBM 通过", "HBM Used (GiB)": "已用 HBM (GiB)",
    "Infeasible Islands": "不满足约束的批量区间", "Objective": "目标", "Incumbent B": "当前最优 B", "Certified Exhaustive": "已穷尽证明",
    "Proof Domain": "证明范围", "SLA Throughput & Latency": "SLA 吞吐与延迟", "Ramp Utilization": "并发扫描利用率",
    "Utilization (%)": "利用率 (%)", "Allocated Die TPS / L* (ms)": "单卡 TPS / L* (ms)", "Exposed (us)": "暴露耗时 (us)",
    "Operator ID": "算子 ID", "ABI Call Signature": "ABI 调用签名", "Operator Exposure vs B": "各批量的算子暴露耗时",
    "No operator trajectory samples were recorded.": "没有记录算子轨迹采样。", "Remaining Operators": "其余算子",
}
_LATENCY_LABELS = {"tpot_ms": "TPOT Tail (ms)", "ttft_ms": "TTFT (ms)", "step_latency_ms": "Step Latency (ms)"}
_MAX_AREA_SERIES = 12


def _intervals(intervals: Sequence[tuple[int, int]]) -> str:
    return ", ".join(str(lo) if lo == hi else f"{lo}–{hi}" for lo, hi in intervals)


def _infeasible_intervals(points: Sequence[SlaRampPoint]) -> tuple[tuple[int, int], ...]:
    intervals: list[tuple[int, int]] = []
    for point in points:
        if point.sla_pass and point.hbm_pass:
            continue
        batch = point.batch_per_dp
        if intervals and intervals[-1][1] + 1 == batch:
            intervals[-1] = (intervals[-1][0], batch)
        else:
            intervals.append((batch, batch))
    return tuple(intervals)


def _chart_series(name: str, col: int, start: int, end: int, *, dashed: bool = False) -> ChartSeries:
    letter = column_letter(col)
    return ChartSeries(name, f"A{start}:A{end}", f"{letter}{start}:{letter}{end}", dashed=dashed)


def _active_batch(bundle: ExportBundle) -> int:
    if bundle.kpi_receipt.present:
        active = bundle.kpi_receipt.value.b_active_per_dp
        if active.status == "present" and active.value:
            return active.value
    return bundle.memory_ledger.concurrency


def _batch_per_dp(point: SlaRampPoint) -> int:
    return point.batch_per_dp


def write_sla_ramp_sheet(ws: Worksheet, bundle: ExportBundle) -> None:
    """Write the sampled search domain and both native charts when a ramp exists."""
    ramp = bundle.sla_ramp.value if bundle.sla_ramp.present else None
    kpi = bundle.kpi_receipt.value if bundle.kpi_receipt.present else None
    apply_col_widths(ws, (20, 21, 21, 20, 21, 20, 20, 20, 17, 17, 21, 21, 18, 19, 23))
    unavailable_phase = ramp.unavailable_for_phase if ramp else None
    if bundle.phase == "denoise_step" or unavailable_phase:
        write_banner(ws, 1, 3, "Concurrency Ramp Unavailable")
        write_values(ws, 1, ("unavailable", "unavailable_for_phase", unavailable_phase or bundle.phase), start_col=4)
        return
    if ramp is None or len(ramp.points) <= 1:
        point = ramp.points[0] if ramp and ramp.points else None
        write_banner(ws, 1, 3, "Single-Point Ramp")
        batch = point.batch_per_dp if point else bundle.memory_ledger.concurrency
        goodput = point.goodput_tps_per_allocated_die if point else (kpi.goodput_tps_per_allocated_die.value if kpi.goodput_tps_per_allocated_die.status == "present" else None) if kpi else None
        write_values(ws, 1, ("Batch / DP", batch, "TPS / Allocated Die", goodput,
                             "tail_status", kpi.tail_status if kpi else "not_applicable"), start_col=4)
        return

    points = sorted(ramp.points, key=_batch_per_dp)
    write_banner(ws, 1, 15, SHEET_RAMP)
    write_values(ws, 2, ("b_prefix_max", ramp.b_prefix_max, "b_sla_max", ramp.b_sla_max,
                         "b_sla_certified_global", kpi.b_sla_certified_global if kpi and kpi.b_sla_max.status == "present"
                         else ramp.certified_exhaustive,
                         "b_goodput_opt", ramp.b_goodput_opt, "b_vram_max", ramp.b_vram_max,
                         "tail_status", kpi.tail_status if kpi else "not_applicable"))
    write_values(ws, 3, ("unresolved_intervals", _intervals(ramp.unresolved_intervals),
                         "Infeasible Islands", _intervals(_infeasible_intervals(points))))
    latency_name = _LATENCY_LABELS[ramp.sla_metric]
    headers = (
        "Batch / DP", "TPS / Allocated Die", "L* (ms)", latency_name, "Latency Target (ms)", "TPOT Mean (ms)",
        "Step (ms)", "HBM Used (GiB)", "SLA Pass", "HBM Pass", "Cube MFU (%)", "HBM MBU (%)", "Link Util (%)",
        "Bound", "tail_status",
    )
    write_headers(ws, 5, headers)
    ws.freeze_panes(5, 1)
    start = 6
    active_batch = _active_batch(bundle)
    for row, point in enumerate(points, start):
        step_kpi = kpi if kpi and point.batch_per_dp == active_batch and point.step_ns == kpi.step_span_ns else None
        step_ms = ns_to_ms_exact(point.step_ns)
        tail = point.tpot_tail_ctx_ms
        mean = point.tpot_mean_ctx_ms
        latency = ((tail.value if tail.status == "present" else None) if ramp.sla_metric == "tpot_ms"
                   else step_ms if ramp.sla_metric == "step_latency_ms"
                   else ((step_kpi.ttft_p99_ms.value if step_kpi.ttft_p99_ms.status == "present" else None) if step_kpi is not None and step_kpi.ttft_p99_ms.status == "present" else step_ms))
        write_values(ws, row, (
            point.batch_per_dp, point.goodput_tps_per_allocated_die,
            ns_to_ms_exact(step_kpi.step_l_star_ns) if step_kpi else None, latency, ramp.sla_target_ms,
            mean.value if mean.status == "present" else None, step_ms, point.hbm_used_bytes / GIB_BYTES, point.sla_pass, point.hbm_pass,
            (step_kpi.cube_mfu_pct.value if step_kpi.cube_mfu_pct.status == "present" else None) if step_kpi else None, (step_kpi.hbm_mbu_pct.value if step_kpi.hbm_mbu_pct.status == "present" else None) if step_kpi else None,
            (step_kpi.link_util_pct.value if step_kpi.link_util_pct.status == "present" else None) if step_kpi else None, point.dominant_bound, step_kpi.tail_status if step_kpi else None,
        ))
    end = start + len(points) - 1
    ws.set_auto_filter(f"A5:O{end}")
    ws.add_chart(ComboDualAxisChartSpec(
        "SLA Throughput & Latency", "Batch / DP", "Allocated Die TPS / L* (ms)", (16, 1), (24, 17),
        (_chart_series(headers[1], 2, start, end), _chart_series(headers[2], 3, start, end)),
        latency_name, (_chart_series(latency_name, 4, start, end),
                       _chart_series(headers[4], 5, start, end, dashed=True)),
    ))
    ws.add_chart(LineChartSpec(
        "Ramp Utilization", "Batch / DP", "Utilization (%)", (16, 18), (24, 34),
        tuple(_chart_series(headers[col - 1], col, start, end) for col in (11, 12, 13)),
    ))
    row = end + 2
    if ramp.dimension_results or ramp.proof_domains:
        write_headers(ws, row, ("Objective", "Incumbent B", "Certified Exhaustive", "Proof Domain", "unresolved_intervals"))
        for index, objective in enumerate(ramp.dimension_results, row + 1):
            write_values(ws, index, (objective.objective, objective.incumbent_b, objective.certified_exhaustive,
                                     objective.proof_domain, _intervals(objective.unresolved_intervals)))
        for index, (objective_name, proof) in enumerate(ramp.proof_domains, row + 1 + len(ramp.dimension_results)):
            write_values(ws, index, (objective_name, None, None, proof))


@dataclass(frozen=True, slots=True)
class OpTrajectoryView:
    batch: int
    op_key: str
    exposed_us: float | None
    operator: OperatorExportRow | None


def _trajectory_order(view: OpTrajectoryView) -> tuple[int, str]:
    return view.batch, view.op_key


def op_trajectory_views(bundle: ExportBundle) -> tuple[OpTrajectoryView, ...]:
    """Join sampled exposure by exact identity and retain ABI-only operators."""
    ramp = bundle.sla_ramp.value if bundle.sla_ramp.present else None
    by_id = {op.op_id: op for op in bundle.operators}
    by_key: dict[str, list[OperatorExportRow]] = defaultdict(list)
    for op in bundle.operators:
        if op.canonical_op_key:
            by_key[op.canonical_op_key].append(op)
    active_batch = _active_batch(bundle)
    joined: list[OpTrajectoryView] = []
    included: set[str] = set()
    if ramp is not None and not ramp.unavailable_for_phase:
        for point in ramp.points:
            for key, exposed in point.per_op_exposed_us:
                matches = by_key.get(key, ())
                matched_op = by_id.get(key) or (matches[0] if len(matches) == 1 else None)
                if matched_op is not None and point.batch_per_dp == active_batch:
                    included.add(matched_op.op_id)
                joined.append(OpTrajectoryView(point.batch_per_dp, matched_op.op_id if matched_op else key,
                                               exposed, matched_op))
    joined.extend(OpTrajectoryView(active_batch, op.op_id, ns_to_us_exact(op.exposed_ns), op)
                  for op in bundle.operators if op.op_id not in included)
    return tuple(sorted(joined, key=_trajectory_order))


def _write_area_chart(ws: Worksheet, views: Sequence[OpTrajectoryView]) -> None:
    by_batch: dict[int, dict[str, float]] = defaultdict(dict)
    totals: dict[str, float] = defaultdict(float)
    for view in views:
        if view.exposed_us is not None:
            exposures_by_op = by_batch[view.batch]
            exposures_by_op[view.op_key] = exposures_by_op.get(view.op_key, 0.0) + view.exposed_us
            totals[view.op_key] += view.exposed_us
    if not totals:
        return

    def rank_key(op: str) -> tuple[float, str]:
        return -totals[op], op

    ranked = sorted(totals, key=rank_key)
    head, remainder = ranked[:_MAX_AREA_SERIES], ranked[_MAX_AREA_SERIES:]
    chart_names = (*head, "Remaining Operators") if remainder else tuple(head)
    first_col = 13
    write_headers(ws, 2, ("Batch / DP", *chart_names), start_col=first_col)
    for row, (batch, values) in enumerate(sorted(by_batch.items()), 3):
        exposures = [values.get(key) for key in head]
        if remainder:
            tail = [values[key] for key in remainder if key in values]
            exposures.append(sum(tail) if tail else None)
        write_values(ws, row, (batch, *exposures), start_col=first_col)
    end = 2 + len(by_batch)
    chart = AreaChartSpec("Operator Exposure vs B", "Batch / DP", "Exposed (us)", (12, end + 1), (24, end + 17), tuple(
        ChartSeries(name, f"M3:M{end}", f"{column_letter(col)}3:{column_letter(col)}{end}")
        for col, name in enumerate(chart_names, first_col + 1)
    ))
    ws.add_chart(chart)


def write_op_trajectory_sheet(ws: Worksheet, bundle: ExportBundle) -> None:
    write_banner(ws, 1, 11, SHEET_TRAJECTORY)
    apply_col_widths(ws, (15, 32, 20, 20, 19, 19, 21, 21, 28, 60, 32))
    write_headers(ws, 2, ("Batch / DP", "Operator ID", "Operator Family", "Exposed (us)", "Cube MFU (%)",
                          "Vector MFU (%)", "HBM MBU (%)", "Link Util (%)", "capture_segment_id",
                          "ABI Call Signature", "signature_digest"))
    ws.freeze_panes(2, 2)
    views = op_trajectory_views(bundle)
    active_batch = _active_batch(bundle)
    for row, view in enumerate(views, 3):
        op = view.operator
        abi = op.abi_invocation.value if op and op.abi_invocation.present else None
        active_op = op if view.batch == active_batch else None
        write_values(ws, row, (view.batch, view.op_key, op.family if op else None, view.exposed_us,
                               (active_op.mfu_pct.value if active_op.mfu_pct.status == "present" else None) if active_op else None, (active_op.vec_mfu_pct.value if active_op.vec_mfu_pct.status == "present" else None) if active_op else None,
                               (active_op.mbu_pct.value if active_op.mbu_pct.status == "present" else None) if active_op else None, (active_op.link_util_pct.value if active_op.link_util_pct.status == "present" else None) if active_op else None,
                               op.capture_segment_id if op else None))
        ws.set_cell(row, 10, abi.render_call_signature() if abi else op.abi_call_signature if op else None,
                    style=STYLE_ABI_SIGNATURE)
        write_values(ws, row, (abi.signature_digest() if abi else op.abi_signature_digest if op else None,), start_col=11)
    ws.set_auto_filter(f"A2:K{len(views) + 2}")
    if views:
        _write_area_chart(ws, views)
    else:
        write_banner(ws, 4, 11, "No operator trajectory samples were recorded.")
