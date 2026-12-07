# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Offline HTML workbench over sealed Sim export receipts."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict
from html import escape
from math import isfinite, log10
from pathlib import Path
from shlex import join
from typing import Literal

from mindie_agent.core.io import atomic_write_text
from mindie_agent.sim.ir.sla_ramp import SlaRampPoint
from mindie_agent.sim.ir.total_values import Metric
from mindie_agent.sim.schema.export_format import (
    BANNED_ZH_TECH_TRANSLATIONS,
    EXPORT_LABELS_EN,
    EXPORT_LABELS_ZH,
    EXPOSED_BUCKET_MAP,
    label,
    ns_to_ms_exact,
    ns_to_us_exact,
)
from mindie_agent.sim.schema.json_wire import json_payload, project_json
from mindie_agent.sim.schema.report import (
    GIB_BYTES,
    MACRO_L1_HIERARCHY,
    ExportBundle,
    OperatorExportRow,
    StepKpiReceipt,
)

from .kernel_catalog import classify_macro_module
from .public_view import (
    ExportContractError,
    _is_mapping,
    _plain_record,
    _Stringifiable,
    project_export_summary,
    project_export_surface,
    project_public_scenario_config,
    require_step_kpis,
)

_PHASE_LABELS = {"prefill": "prefill", "decode": "decode"}
_TECH_LABELS = ("prefill", "decode", "ttft", "tpot", "mfu", "mbu", "hbm", "cube", "vector", "aclgraph")
_COLORS = ("#54c6aa", "#75aafa", "#f6b96c", "#ae9af6", "#77d4e7", "#eea0b8", "#8b9da9")
_WORKBENCH_TEXT = {
    "workbench": "Sim Workbench", "step": "Step Latency", "panels": "Execution analysis",
    "exposed": "L1/L2 Exposed Latency", "ladder": "5-Level Ceiling Ladder & Waterfall",
    "roofline": "Ascend Log-Log Roofline", "memory": "Per-Die HBM Budget & Concurrency Wall",
    "schedule": "Multi-Stream Schedule & SubgraphRegion", "ramp": "Concurrency Throughput & SLA",
    "operators": "Per-Op Workbench", "filter": "Filter operators", "unavailable": "Unavailable",
    "infeasible": "Infeasible before evaluation", "reconciliation": "Measurement reconciliation",
    "close": "Close", "copy": "Copy repro-op", "copied": "Copied", "sort": "Sort operators",
}
_WORKBENCH_ZH = dict(zip(_WORKBENCH_TEXT, (
    "Sim 工作台", "Step Latency", "执行分析", "L1/L2 暴露耗时", "五级上界与瀑布图",
    "Ascend 双对数 Roofline", "单 Die HBM 预算与并发上限", "多流调度与 SubgraphRegion",
    "并发吞吐量与 SLA", "算子工作台", "筛选算子", "暂无数据", "评估前判定不可行",
    "测量对账", "关闭", "复制 repro-op", "已复制", "排序算子",
), strict=True))
_CHART_ZH = {
    "Unavailable": "不可用", "Goodput / Die": "单卡有效吞吐", "Step Span": "单步耗时",
    "Input throughput (tokens/s)": "输入吞吐 (tokens/s)", "HBM infeasible": "HBM 容量不足",
    "Counterfactual diagnostic timing": "假设运行的诊断耗时", "INAPPLICABLE": "不适用",
    "Observation status": "观测状态", "Qualified matches": "合格匹配数", "1-to-1 alignment": "一对一匹配",
    "Role": "角色", "Resident HBM (GiB)": "驻留 HBM (GiB)", "Load Peak HBM (GiB)": "加载期 HBM 峰值 (GiB)",
    "Usable HBM (GiB)": "可用 HBM (GiB)", "Installed HBM (GiB)": "已安装 HBM (GiB)",
    "Measure": "指标", "Value": "数值", "Source": "来源", "Operator": "算子", "Family": "类型",
    "Stream": "流", "Capture": "捕获", "Exposed (µs)": "暴露耗时 (µs)", "Bound": "瓶颈", "Reason": "原因",
    "Schedule order": "调度顺序", "Exposure, descending": "按暴露耗时降序", "Operator name": "算子名称",
    "Inspect": "查看", "Ratio": "比率", "PMU metric": "PMU 指标",
    "L1/L2 exposed and masked latency": "L1/L2 暴露与掩盖耗时", "Exposed / Masked (µs)": "暴露与掩盖耗时 (µs)",
    "Ceiling ladder and waterfall": "性能上限与耗时瀑布图", "Waterfall delta": "耗时差值",
    "L1 · Mainline": "L1 · 主线实现", "L2 · Framework": "L2 · 框架", "L3 · Operator DSL": "L3 · 算子 DSL",
    "L4 · Physical Sol": "L4 · 物理下界", "L5 · Hardware ceiling": "L5 · 硬件上限",
    "Communication": "通信", "Host Bubble": "主机空档", "Idle or Wait": "空闲或等待",
    "Per-die HBM budget by stage": "各阶段单卡 HBM 预算", "Concurrency wall": "并发上限",
    "Fits HBM": "满足 HBM 预算", "Exceeds HBM": "超出 HBM 预算", "Batch per DP": "每 DP 批量",
    "Weights": "权重", "Workspace": "工作区", "Reserve": "预留", "Headroom": "余量",
    "Representative multi-stream schedule": "代表性多流调度", "Single-Archetype Representative": "代表性层型",
    "Goodput (tokens/s/Die)": "单卡有效吞吐 (tokens/s)", "Concurrency per DP": "每 DP 并发数",
    "Batch / DP": "每 DP 批量", "SLA pass": "满足 SLA", "HBM pass": "满足 HBM 预算",
    "Ramp evidence": "扫描依据", "Goodput": "有效吞吐", "Stage": "阶段", "Batch": "批量",
    "Exposed": "暴露耗时", "Masked": "掩盖耗时", "Unresolved": "未证实",
    "Observed reconciliation receipt unavailable.": "无测量对账凭据。",
    "SLA ramp receipt unavailable.": "无 SLA 扫描凭据。",
    "Five-level ladder receipt unavailable.": "无五级上限凭据。",
    "Representative archetype schedule unavailable.": "无代表性层调度数据。",
    "PMU ratios unavailable.": "无 PMU 比率数据。",
    "The step has no recorded latency.": "此步无耗时记录。",
    "No operators have positive Cube and HBM Roofline telemetry.": "无 Cube 和 HBM Roofline 遥测均为正的算子。",
    "Per-die HBM stage budgets unavailable.": "无各阶段的单卡 HBM 预算。",
    "Representative archetype has no scheduled spans.": "代表性层型无调度区间。",
    "Operator rows unavailable.": "无算子数据。", "Workload receipt unavailable": "无工作负载凭据",
    "Production Tax receipt unavailable.": "无生产负载开销凭据。",
    "Production Tax": "生产负载开销", "Unassigned region": "未分配区域",
    "Single-point ramp at batch": "单点扫描，批量",
    "Green": "绿色", "Blue": "蓝色", "Red": "红色", "Infeasible": "不可行", "Shaded": "阴影",
    "Before": "初始方案", "After": "比较方案", "Side": "方案", "SLA verdict": "SLA 判定",
    "compatible": "兼容", "incompatible": "不兼容", "unidentified": "未识别来源",
}
_CHART_TEXT = re.compile(r'(<(?:title|text|th|td|option|p|small|span|button)\b[^>]*>)([^<>]+)(</\w+>)')
_CHART_WORDS = re.compile(r"\b(?:" + "|".join(map(re.escape, sorted(_CHART_ZH, key=len, reverse=True))) + r")\b")


def _localize_chart_text(body: str, lang: Literal["en", "zh"]) -> str:
    if lang == "en":
        return body

    def translate_word(word: re.Match[str]) -> str:
        return _CHART_ZH[word[0]]

    def translate(match: re.Match[str]) -> str:
        opening: str = match[1]
        value: str = match[2]
        closing: str = match[3]
        localized = _CHART_ZH.get(value, value)
        if localized == value and opening.startswith(("<title", "<text", "<p")):
            localized = _CHART_WORDS.sub(translate_word, value)
        return opening + localized + closing

    return _CHART_TEXT.sub(translate, body)


def _clean_text(value: _Stringifiable) -> str:
    text = re.sub(r"(?:https?:)?//[^\s<>]+", "[URL omitted]", str(value))
    for banned in BANNED_ZH_TECH_TRANSLATIONS:
        text = text.replace(banned, "[term omitted]")
    return text


def _text(value: _Stringifiable) -> str:
    return escape(_clean_text(value))


def _escape_script_json(value: str) -> str:
    replacements: dict[str, str | int | None] = {
        "<": r"\u003c", ">": r"\u003e", "&": r"\u0026", "\u2028": r"\u2028", "\u2029": r"\u2029",
    }
    return value.translate(str.maketrans(replacements))


def _number(value: _Stringifiable, *, digits: int = 6) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        return f"{value:.{digits}f}".rstrip("0").rstrip(".") or "0"
    return str(value)


def _localized(key: str, lang: Literal["en", "zh"]) -> str:
    catalog = _WORKBENCH_TEXT if lang == "en" else _WORKBENCH_ZH
    value = catalog[key] if key in catalog else label(key, lang)
    return f'<span data-i18n="{_text(key)}">{_text(value)}</span>'


def _table(headings: Sequence[str], rows: Iterable[Sequence[_Stringifiable]]) -> str:
    header = "".join(f'<th scope="col">{_text(value)}</th>' for value in headings)
    body = "".join(
        "<tr>" + "".join(f"<td>{_text(_number(value))}</td>" for value in row) + "</tr>" for row in rows
    )
    return f'<div class="scroll"><table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>'


def _svg(title: str, body: str, height: int) -> str:
    return (f'<svg role="img" aria-label="{_text(title)}" viewBox="0 0 760 {height}">'
            f'<title>{_text(title)}</title>{body}</svg>')


def _svg_text(x: float, y: float, value: _Stringifiable) -> str:
    return f'<text x="{x:.2f}" y="{y:.2f}">{_text(value)}</text>'


def _rect(x: float, y: float, width: float, height: float, color: str, title: _Stringifiable, *, masked: bool = False) -> str:
    opacity = ' opacity=".32"' if masked else ""
    return (f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" height="{height:.2f}" rx="3" '
            f'fill="{color}"{opacity}><title>{_text(title)}</title></rect>')


def _status(code: str, message: _Stringifiable) -> str:
    return f'<p class="status" data-state="{_text(code)}">{_text(message)}</p>'


def _exposed_chart(bundle: ExportBundle, kpis: StepKpiReceipt) -> str:
    masked: defaultdict[str, int] = defaultdict(int)
    modules: defaultdict[str, list[OperatorExportRow]] = defaultdict(list)
    for op in bundle.operators:
        modules[classify_macro_module(op)].append(op)
        bucket = EXPOSED_BUCKET_MAP.get(op.dominant_bound)
        if bucket is not None:
            masked[bucket] += max(0, op.dur_ns - op.exposed_ns)
    rows = [
        ("Cube", kpis.exposed_cube_ns, masked["cube"], False),
        ("Vector", kpis.exposed_vector_ns, masked["vector"], False),
        ("HBM", kpis.exposed_hbm_ns, masked["hbm"], False),
        ("Communication", kpis.exposed_comm_ns, masked["comm"], False),
        ("AICPU", kpis.exposed_aicpu_ns, masked["aicpu"], False),
        ("Host Bubble", kpis.exposed_host_bubble_ns, masked["host_bubble"], False),
        ("Idle or Wait", kpis.idle_or_wait_ns, 0, False),
    ]
    for parent, children in MACRO_L1_HIERARCHY:
        child_rows = []
        for child in children:
            if child not in modules:
                continue
            exposed = sum(op.exposed_ns for op in modules[child])
            hidden = sum(max(0, op.dur_ns - op.exposed_ns) for op in modules[child])
            child_rows.append((child.split(" (", 1)[0], exposed, hidden, True))
        if child_rows:
            rows.append((parent.split(". ", 1)[-1].split(" (", 1)[0],
                         sum(row[1] for row in child_rows), sum(row[2] for row in child_rows), False))
            rows.extend(child_rows)
    scale = max((exposed + hidden for _, exposed, hidden, _ in rows), default=0)
    if not scale:
        return _status("empty_exposed", "The step has no recorded latency.")
    elements = []
    for index, (name, exposed, hidden, is_child) in enumerate(rows):
        y = 12 + 31 * index
        color = _COLORS[index % len(_COLORS)]
        width = 290 * exposed / scale
        elements.append(_svg_text(22 if is_child else 10, y + 14, name))
        if exposed:
            elements.append(_rect(275, y, width, 18, color, f"{name}: Exposed {exposed} ns"))
        if hidden:
            elements.append(_rect(275 + width, y, 290 * hidden / scale, 18, color, f"{name}: Masked {hidden} ns", masked=True))
        elements.append(_svg_text(575, y + 14, f"{_number(ns_to_us_exact(exposed))} / {_number(ns_to_us_exact(hidden))} µs"))
    return _svg("L1/L2 exposed and masked latency", "".join(elements), 31 * len(rows) + 10) + '<p class="legend">Exposed / Masked (µs)</p>'


def _ladder_chart(bundle: ExportBundle) -> str:
    if not bundle.five_level_ladder.present:
        return _status("ladder_unavailable", "Five-level ladder receipt unavailable.")
    ladder = bundle.five_level_ladder.value
    measured = bundle.dual_track_bounds
    levels = [
        ("L1 · Mainline", ladder.m_mainline_ns), ("L2 · Framework", ladder.a_star_framework_ns),
        ("L3 · Operator DSL", ladder.a_star_dsl_ns), ("L4 · Physical Sol", ladder.l_star_hw_ns),
        ("L5 · Hardware ceiling", ladder.l_global_ns),
    ]
    if measured.present and measured.value.t_obs_ns.status == "present":
        levels.append(("T_obs", measured.value.t_obs_ns.value))
    scale = max(ns for _, ns in levels) or 1
    elements = []
    for index, (name, ns) in enumerate(levels):
        y = 10 + 32 * index
        elements.append(_svg_text(10, y + 15, name))
        if ns > 0:
            elements.append(_rect(180, y, 385 * ns / scale, 19, _COLORS[index], f"{name}: {ns} ns"))
        elements.append(_svg_text(577, y + 15, f"{_number(ns_to_ms_exact(ns))} ms"))
    waterfall = _table(("Waterfall delta", "ns"), (
        ("Shipping", ladder.delta_shipping_ns), ("Framework", ladder.delta_framework_ns),
        ("Operator DSL", ladder.delta_operator_dsl_ns), ("Optimality gap", ladder.delta_optimality_gap_ns),
    ))
    deltas = (ladder.delta_shipping_ns, ladder.delta_framework_ns, ladder.delta_operator_dsl_ns,
              ladder.delta_optimality_gap_ns)
    for index, delta in enumerate(deltas):
        upper = levels[index][1]
        if delta:
            x = 180 + 385 * min(upper, upper - delta) / scale
            y = 31 + 32 * index
            elements.append(_rect(x, y, 385 * abs(delta) / scale, 7, _COLORS[index],
                                  f"Waterfall delta: {delta} ns", masked=True))
    return _svg("Ceiling ladder and waterfall", "".join(elements), 32 * len(levels) + 10) + waterfall


def _log_axis(values: Sequence[float], start: float, span: float) -> tuple[float, ...]:
    logs = [log10(value) for value in values]
    lo, hi = min(logs), max(logs)
    return tuple(start + span * (value - lo) / (hi - lo) if hi > lo else start + span / 2 for value in logs)


def _roofline_chart(bundle: ExportBundle) -> str:
    dots = []
    skipped = []
    for index, op in enumerate(bundle.operators):
        telemetry = op.microarch.value if op.microarch.present else None
        if op.flops <= 0 or op.hbm_total_bytes <= 0:
            reason = "Vector-only" if op.flops <= 0 and op.vector_ops > 0 else "Zero FLOPs" if op.flops <= 0 else "Zero HBM bytes"
        elif telemetry is None or not all(isfinite(value) and value > 0 for value in (
            telemetry.arithmetic_intensity, telemetry.achieved_tflops,
        )):
            reason = "Positive Roofline telemetry unavailable"
        else:
            dots.append((index, op, telemetry.arithmetic_intensity, telemetry.achieved_tflops))
            continue
        skipped.append((op.op_id, reason))
    if dots:
        xs = _log_axis([item[2] for item in dots], 76, 610)
        ys = _log_axis([item[3] for item in dots], 215, -177)
        elements = ['<path class="axis" d="M65 22V228H708"/>',
                    _svg_text(72, 18, "Cube TFLOP/s (log)"), _svg_text(518, 258, "FLOPs / HBM byte (log)")]
        for x, y, (index, op, intensity, achieved) in zip(xs, ys, dots, strict=True):
            tooltip = _text(f"{op.op_id} · {_number(intensity)} FLOPs/byte · {_number(achieved)} TFLOP/s")
            elements.append(f'<a href="#op-{index}" data-op="{index}" aria-label="{tooltip}">'
                            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5"><title>{tooltip}</title></circle></a>')
        chart = _svg("Ascend log-log Roofline", "".join(elements), 268)
    else:
        chart = _status("roofline_unavailable", "No operators have positive Cube and HBM Roofline telemetry.")
    if skipped:
        chart += '<details class="excluded"><summary>not_applicable_log_roofline</summary>' + _table(("Operator", "Reason"), skipped) + '</details>'
    return chart


def _memory_chart(bundle: ExportBundle, kpis: StepKpiReceipt) -> str:
    ledger = bundle.memory_ledger
    budgets = ledger.stage_budgets if ledger is not None else ()
    elements = []
    scale = max((max(row.usable_hbm_budget_bytes, row.total_hbm_bytes) for row in budgets), default=0)
    for index, row in enumerate(budgets if scale > 0 else ()):
        y = 12 + 35 * index
        x = 90.0
        elements.append(_svg_text(10, y + 14, f"Stage {row.stage}"))
        segments = (
            ("Weights", row.weight_payload_bytes + row.weight_scale_aux_bytes),
            ("Engram / PLE", row.engram_ple_hbm_bytes), ("KV / state", row.cache_bytes),
            ("Workspace", row.workspace_peak_bytes), ("Reserve", row.reserve_bytes), ("Headroom", row.headroom_bytes),
        )
        for color, (name, count) in zip(_COLORS[:len(segments)], segments, strict=True):
            if count > 0:
                width = 490 * count / scale
                elements.append(_rect(x, y, width, 19, color, f"{name}: {_number(count)} bytes"))
                x += width
        elements.append(_svg_text(600, y + 14, "Fits HBM" if row.fits_hbm else "Exceeds HBM"))
    chart = (_svg("Per-die HBM budget by stage", "".join(elements), 35 * len(budgets) + 14) if elements
             else _status("hbm_budget_unavailable", "Per-die HBM stage budgets unavailable."))
    chart += _table(("Concurrency wall", "Batch per DP"), (
        ("b_active", kpis.b_active_per_dp), ("b_prefix_max", kpis.b_prefix_max), ("b_sla_max", kpis.b_sla_max),
        ("b_vram_max", kpis.b_vram_max), ("b_goodput_opt", kpis.b_goodput_opt),
    ))
    tax = bundle.variable_length_tax.value if bundle.variable_length_tax.present else None
    if tax is not None and tax.status == "computed":
        chart += _table(("Production Tax", "Step Latency (ms)", "Tokens/s/Die"), (
            ("IDEAL_FIXED_UPPER_BOUND", tax.ideal_fixed_step_ms, tax.ideal_fixed_tps_per_die),
            ("PRODUCTION_VARIABLE_LENGTH", tax.variable_length_expected_step_ms, tax.variable_length_tps_per_die),
        ))
        chart += f'<p class="legend">Production Tax {_text(_number(tax.variable_length_tax_pct, digits=4))}%</p>'
    else:
        chart += _status("production_tax_unavailable", tax.unavailable_reason if tax else "Production Tax receipt unavailable.")
    return chart


def _schedule_chart(bundle: ExportBundle) -> str:
    representative = next((op for op in bundle.operators if op.archetype_id and op.layer.present), None)
    if representative is None:
        return _status("representative_unavailable", "Representative archetype schedule unavailable.")
    rows = [(index, op) for index, op in enumerate(bundle.operators)
            if op.archetype_id == representative.archetype_id and op.end_us > op.start_us]
    if not rows:
        return _status("representative_unavailable", "Representative archetype has no scheduled spans.")
    lanes = sorted({(op.stream_index, op.subgraph_region or "Unassigned region") for _, op in rows})
    lane_index = {lane: index for index, lane in enumerate(lanes)}
    start = min(op.start_us for _, op in rows)
    span = max(op.end_us for _, op in rows) - start
    elements = [_svg_text(10, 24 + 30 * index, f"Stream {stream} · {region}")
                for index, (stream, region) in enumerate(lanes)]
    for index, op in rows:
        lane = lane_index[(op.stream_index, op.subgraph_region or "Unassigned region")]
        bar = _rect(235 + 510 * (op.start_us - start) / span, 10 + lane * 30,
                    510 * (op.end_us - op.start_us) / span, 19, _COLORS[lane % len(_COLORS)], op.op_id)
        elements.append(f'<a href="#op-{index}" data-op="{index}">{bar}</a>')
    return (f'<p class="badge">Single-Archetype Representative · {_text(representative.archetype_id)}</p>'
            + _svg("Representative multi-stream schedule", "".join(elements), 30 * len(lanes) + 15))


def _batch_per_dp(point: SlaRampPoint) -> int:
    return point.batch_per_dp


def _ramp_chart(bundle: ExportBundle, kpis: StepKpiReceipt) -> str:
    if not bundle.sla_ramp.present or not bundle.sla_ramp.value.points:
        return _status("ramp_unavailable", "SLA ramp receipt unavailable.")
    ramp = bundle.sla_ramp.value
    metric_name = {"tpot_ms": "TPOT tail", "ttft_ms": "TTFT", "step_latency_ms": "Step Latency"}[ramp.sla_metric]
    def latency(point: SlaRampPoint) -> float | None:
        if ramp.sla_metric in ("step_latency_ms", "ttft_ms"):
            return ns_to_ms_exact(point.step_ns)
        tail = point.tpot_tail_ctx_ms
        return tail.value if ramp.sla_metric == "tpot_ms" and tail.status == "present" else None

    if len(ramp.points) == 1:
        point = ramp.points[0]
        return _status("single_point_ramp", f"Single-point ramp at batch {point.batch_per_dp}.") + _table(
            ("Batch / DP", "Goodput (tokens/s/Die)", f"{metric_name} (ms)", "SLA pass", "HBM pass"),
            ((point.batch_per_dp, point.goodput_tps_per_allocated_die, latency(point), point.sla_pass, point.hbm_pass),),
        )
    points = sorted(ramp.points, key=_batch_per_dp)
    first, last = points[0].batch_per_dp, points[-1].batch_per_dp

    def pos_x(batch: int) -> float:
        return 70 + 590 * (batch - first) / max(1, last - first)

    goodput_scale = max(point.goodput_tps_per_allocated_die for point in points) or 1
    latencies = tuple(latency(point) for point in points)
    latency_scale = max(ramp.sla_target_ms, *(value if value is not None else 0 for value in latencies)) or 1
    intervals = ramp.unresolved_intervals or kpis.unresolved_intervals
    elements = ['<path class="axis" d="M70 35V227H660V35"/>', _svg_text(15, 19, "Goodput (tokens/s/Die)"),
                _svg_text(550, 19, f"{metric_name} (ms)"), _svg_text(270, 263, "Concurrency per DP")]
    for lo, hi in intervals:
        if hi >= first and lo <= last:
            left, right = pos_x(max(first, lo)), pos_x(min(last, hi))
            elements.append(_rect(left - 3, 35, right - left + 6, 192, _COLORS[3], f"Unresolved {lo}–{hi}", masked=True))
    target_y = 227 - 192 * ramp.sla_target_ms / latency_scale
    elements.append(f'<path class="target" d="M70 {target_y:.2f}H660"/>')
    elements.append(_svg_text(665, target_y, f"{_number(ramp.sla_target_ms)} SLA"))
    for metric, values, scale, color in (
        ("Goodput", (point.goodput_tps_per_allocated_die for point in points), goodput_scale, _COLORS[0]),
        (metric_name, iter(latencies), latency_scale, _COLORS[1]),
    ):
        previous = None
        for point, value in zip(points, values, strict=True):
            if value is None:
                previous = None
                continue
            x, y = pos_x(point.batch_per_dp), 227 - 192 * value / scale
            feasible = point.sla_pass and point.hbm_pass
            if previous is not None and feasible and not any(previous[2] <= hi and point.batch_per_dp >= lo for lo, hi in intervals):
                elements.append(f'<path d="M{previous[0]:.2f} {previous[1]:.2f}L{x:.2f} {y:.2f}" stroke="{color}" fill="none"/>')
            mark = color if feasible else "#f28b8b"
            elements.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" fill="{mark}">'
                            f'<title>{_text(f"Batch {point.batch_per_dp}: {_number(value)} ({metric})")}</title></circle>')
            previous = (x, y, point.batch_per_dp) if feasible else None
    for name, batch in (("b_goodput_opt", ramp.b_goodput_opt), ("b_sla_max", ramp.b_sla_max)):
        if first <= batch <= last:
            x = pos_x(batch)
            elements.append(f'<path class="target" d="M{x:.2f} 35V227"><title>{name}={batch}</title></path>')
    elements.extend((_svg_text(67, 246, first), _svg_text(650, 246, last), _svg_text(12, 38, _number(goodput_scale)),
                     _svg_text(665, 38, _number(latency_scale))))
    return (_svg(f"Goodput and {metric_name} vs SLA", "".join(elements), 275)
            + f'<p class="legend">Green: Goodput · Blue: {_text(metric_name)} · Red: Infeasible · Shaded: Unresolved</p>'
            + _table(("Ramp evidence", "Value"), (("b_goodput_opt", ramp.b_goodput_opt), ("b_sla_max", ramp.b_sla_max),
                                                 ("unresolved_intervals", intervals))))


def _display_record(items: list[tuple[str, _Stringifiable]]) -> dict[str, _Stringifiable]:
    return dict(items)


def _operator_details(index: int, op: OperatorExportRow, bundle: ExportBundle) -> str:
    abi = op.abi_invocation.value if op.abi_invocation.present else None
    digest = abi.signature_digest() if abi else op.abi_signature_digest
    signature = abi.render_call_signature() if abi else op.abi_call_signature
    symbol = op.ascend_kernel or (abi.symbol if abi else "")
    cards = [card for card in bundle.kernel_design_cards if card.op_family == op.family
             and (not card.abi_symbol or card.abi_symbol in {symbol, abi.abi_id if abi else ""})]
    design = "".join(_table(("KernelDesignCard", "Value"), asdict(card, dict_factory=_display_record).items()) for card in cards)
    simulated = (
        ("sim_aic_mac_ratio", op.sim_aic_mac_ratio),
        ("sim_aic_mte1_ratio", op.sim_aic_mte1_ratio),
        ("sim_aic_mte2_active_ratio", op.sim_aic_mte2_active_ratio),
        ("sim_aic_mte2_stall_ratio", op.sim_aic_mte2_stall_ratio),
        ("sim_aic_fixpipe_ratio", op.sim_aic_fixpipe_ratio),
        ("sim_aic_scalar_ratio", op.sim_aic_scalar_ratio),
        ("sim_aiv_vec_ratio", op.sim_aiv_vec_ratio),
        ("sim_aiv_mte2_active_ratio", op.sim_aiv_mte2_active_ratio),
        ("sim_aiv_mte2_stall_ratio", op.sim_aiv_mte2_stall_ratio),
        ("sim_aiv_mte3_ratio", op.sim_aiv_mte3_ratio),
        ("flag_wait_ratio", op.flag_wait_ratio),
        ("cv_sync_wait_ratio", op.cv_sync_wait_ratio),
    )
    pmu = "".join(f'<p class="badge">{title}</p>' + (_table(("PMU metric", "Ratio"), values) if values else
                  _status("pmu_unavailable", "PMU ratios unavailable.")) for title, values in (
                      ("simulated_model", simulated), ("observed_msprof", tuple(((op.obs_msprof_pmu.value if op.obs_msprof_pmu.status == "present" else None) or {}).items())),
                  ))
    selector = ("--abi-id", abi.abi_id) if abi and abi.abi_id else ("--row", "<bound-occurrence.json>")
    repro = join(("mindie", "profiler", "repro-op", *selector))
    repro_label = "repro-op · registry ABI" if selector[0] == "--abi-id" else "repro-op template · requires a bound occurrence JSON"
    return (f'<div id="op-detail-{index}"><p class="badge">AbiInvocationSpec</p><pre>{_text(signature or "Unavailable")}</pre>'
            f'<p>signature_digest <code>{_text(digest or "Unavailable")}</code></p>'
            + (design or _status("kernel_design_unavailable", "KernelDesignCard unavailable.")) + pmu
            + f'<p>{_text(repro_label)}</p><pre class="repro">{_text(repro)}</pre>'
            '<button type="button" data-copy data-i18n="copy" hidden>Copy repro-op</button></div>')


def _operators(bundle: ExportBundle, lang: Literal["en", "zh"]) -> str:
    if not bundle.operators:
        return _status("operators_unavailable", "Operator rows unavailable.")
    rows = []
    for index, op in enumerate(bundle.operators):
        name = op.logical_role or op.op_id
        summary = f'{_text(name)} <small>{_text(op.op_id)}</small>' if name != op.op_id else _text(name)
        rows.append(f'<tr id="op-{index}" data-time="{op.exposed_ns}" data-name="{_text(name)}">'
                    f'<td><details><summary>{summary}</summary>{_operator_details(index, op, bundle)}</details>'
                    f'<button type="button" data-op="{index}" hidden>Inspect</button></td>'
                    f'<td>{_text(op.family)}</td><td>{_text(op.stream)}</td><td>{_text(op.capture_mode or "—")}</td>'
                    f'<td>{_text(_number(ns_to_us_exact(op.exposed_ns)))}</td><td>{_text(op.dominant_bound)}</td></tr>')
    return (f'<div class="controls" id="op-controls" hidden><label>{_localized("filter", lang)} <input id="op-filter" type="search"></label>'
            f'<label>{_localized("sort", lang)} <select id="op-sort"><option value="order">Schedule order</option>'
            '<option value="time">Exposure, descending</option><option value="name">Operator name</option></select></label></div>'
            '<div class="scroll"><table id="ops"><thead><tr><th>Operator</th><th>Family</th><th>Stream</th>'
            '<th>Capture</th><th>Exposed (µs)</th><th>Bound</th></tr></thead><tbody>'
            + "".join(rows) + '</tbody></table></div>')


def _kpi_strip(kpis: StepKpiReceipt, phase: str) -> str:
    phase_metric = ("ttft_p99_ms", "TTFT P99", kpis.ttft_p99_ms.value if kpis.ttft_p99_ms.status == "present" else None, "ms")
    if phase == "decode":
        phase_metric = ("tpot_tail_ctx_ms", "TPOT tail", kpis.tpot_tail_ctx_ms.value if kpis.tpot_tail_ctx_ms.status == "present" else None, "ms")
    elif phase == "denoise_step":
        phase_metric = ("step_latency_ms", "Step Latency", kpis.step_latency_ms.value if kpis.step_latency_ms.status == "present" else None, "ms")
    tiles = (
        ("step_span_ns", "Step Span", ns_to_ms_exact(kpis.step_span_ns), "ms"), phase_metric,
        ("goodput_tps_per_allocated_die", "Goodput / Die", kpis.goodput_tps_per_allocated_die.value if kpis.goodput_tps_per_allocated_die.status == "present" else None, "tokens/s"),
        ("cube_mfu_pct", "Cube MFU", kpis.cube_mfu_pct.value if kpis.cube_mfu_pct.status == "present" else None, "%"),
        ("vec_mfu_pct", "Vector MFU", kpis.vec_mfu_pct.value if kpis.vec_mfu_pct.status == "present" else None, "%"), ("hbm_mbu_pct", "HBM MBU", kpis.hbm_mbu_pct.value if kpis.hbm_mbu_pct.status == "present" else None, "%"),
    )
    return '<div class="tiles">' + "".join(
        f'<div data-kpi="{key}"><span>{_text(name)}</span><strong>{_text(_number(value, digits=4 if unit == "%" else 6))}</strong>'
        f'<small>{_text(unit if value is not None else "Unavailable")}</small></div>' for key, name, value, unit in tiles
    ) + '</div>'


def _panel(key: str, body: str, lang: Literal["en", "zh"]) -> str:
    return f'<section class="panel" id="{key}"><h2>{_localized(key, lang)}</h2>{body}</section>'


_CSS = """
:root{color-scheme:dark;--bg:#101923;--panel:#172535;--fg:#e9f0f8;--muted:#acc0d3;--line:#335069}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif}
header{position:sticky;top:0;z-index:2;display:flex;flex-wrap:wrap;align-items:center;gap:12px;padding:12px max(16px,calc((100vw - 1280px)/2));background:#152334;border-bottom:1px solid var(--line)}
header strong{margin-right:auto}main{max-width:1280px;margin:auto;padding:24px 16px}h1{margin:0;font-size:clamp(24px,3vw,38px)}h2{margin:0 0 12px;font-size:18px}
button,input,select{font:inherit;background:#203549;color:var(--fg);border:1px solid #54718d;border-radius:5px;padding:.3rem .55rem}button{cursor:pointer}
button[aria-pressed=true]{background:#315875}.controls{display:flex;flex-wrap:wrap;gap:10px;margin-bottom:12px}[hidden]{display:none!important}
.badge{display:inline-block;border:1px solid var(--line);padding:2px 9px;border-radius:20px;color:var(--muted)}.PASS{color:#8de6bc}.FAIL,.INFEASIBLE{color:#ffacac}.UNRESOLVED{color:#f6cb80}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:20px 0}.tiles>div,.panel{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:15px}
.tiles strong{display:block;font:600 24px/1.3 system-ui,sans-serif}.tiles small,.legend,small{color:var(--muted)}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,480px),1fr));gap:14px;margin:16px 0}
.status{border-left:3px solid #6381a0;padding:.4rem .75rem;background:#203247}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;text-align:left}
td,th{padding:5px 8px;border-bottom:1px solid var(--line);vertical-align:top}th{color:var(--muted)}summary{cursor:pointer}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#101923;padding:10px}code{overflow-wrap:anywhere}
svg{display:block;width:100%;height:auto}svg text{fill:var(--fg);font:13px system-ui,sans-serif}.axis,.target{fill:none;stroke:#7990a5}.target{stroke-dasharray:4 3}svg a circle{fill:#54c6aa;stroke:#152334;cursor:pointer}svg a:focus circle,svg a:hover circle{stroke:white;stroke-width:2}
dialog{position:fixed;inset:0 0 0 auto;margin:0;height:100%;max-height:100%;width:min(680px,100%);max-width:100%;background:var(--panel);color:var(--fg);border:1px solid var(--line);padding:18px}dialog::backdrop{background:#0009}
tr:target{outline:2px solid #54c6aa;scroll-margin-top:5rem}#drawer-title{overflow-wrap:anywhere}.excluded{max-height:20rem;overflow:auto}
"""

_JS = """
const catalogs = JSON.parse(document.querySelector('#workbench-data').textContent).labels;
function applyLocale(lang) {
  document.documentElement.lang = lang;
  document.querySelectorAll('[data-i18n]').forEach(node => {
    node.textContent = catalogs[lang][node.dataset.i18n];
  });
  document.querySelectorAll('[data-lang]').forEach(button => {
    button.setAttribute('aria-pressed', String(button.dataset.lang === lang));
  });
}
const drawer = document.querySelector('#drawer');
document.querySelectorAll('[data-lang], [data-copy], button[data-op], #op-controls').forEach(node => node.hidden = false);
document.addEventListener('click', event => {
  const lang = event.target.closest('[data-lang]');
  if (lang) applyLocale(lang.dataset.lang);
  const target = event.target.closest('[data-op]');
  if (target) {
    const row = document.querySelector('#op-' + target.dataset.op);
    if (row && typeof drawer.showModal === 'function') {
      event.preventDefault();
      document.querySelector('#drawer-title').textContent = row.dataset.name;
      const details = document.querySelector('#op-detail-' + target.dataset.op).cloneNode(true);
      details.removeAttribute('id');
      document.querySelector('#drawer-body').replaceChildren(details);
      applyLocale(document.documentElement.lang);
      if (!drawer.open) drawer.showModal();
    }
  }
  const copy = event.target.closest('[data-copy]');
  if (copy) {
    const range = document.createRange();
    range.selectNodeContents(copy.previousElementSibling);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    const copied = document.execCommand('copy');
    selection.removeAllRanges();
    if (copied) copy.textContent = catalogs[document.documentElement.lang].copied;
  }
});
const table = document.querySelector('#ops tbody');
if (table) {
  const original = Array.from(table.rows);
  document.querySelector('#op-filter').addEventListener('input', event => {
    const query = event.target.value.toLowerCase();
    original.forEach(row => row.hidden = !row.textContent.toLowerCase().includes(query));
  });
  document.querySelector('#op-sort').addEventListener('change', event => {
    const order = original.slice();
    if (event.target.value === 'time') order.sort((left, right) => Number(right.dataset.time) - Number(left.dataset.time));
    if (event.target.value === 'name') order.sort((left, right) => left.dataset.name.localeCompare(right.dataset.name));
    table.append(...order);
  });
}
"""


def export_html_workbench(
    bundle: ExportBundle, output_path: str | Path, *, lang: Literal["en", "zh"] = "en",
    comparison_before: ExportBundle | None = None,
) -> Path:
    """Render the finalized report as a single air-gapped HTML file."""
    if lang not in ("en", "zh"):
        raise ExportContractError("EXPORT_HTML_LOCALE_INVALID")
    html = _render_html(bundle, lang, comparison_before)
    target = Path(output_path)
    atomic_write_text(target, html)
    return target


def _render_html(bundle: ExportBundle, lang: Literal["en", "zh"], comparison_before: ExportBundle | None) -> str:
    bundle = project_export_surface(bundle)
    diagnostic = bundle.infeasible_receipt.value if bundle.infeasible_receipt.present else None
    delivery = bundle.delivery
    kpis = require_step_kpis(bundle) if diagnostic is None else None
    title = f"{bundle.model_name} · {bundle.hardware_sku}"
    phase = _localized(_PHASE_LABELS[bundle.phase], lang) if bundle.phase in _PHASE_LABELS else _text(bundle.phase)
    verdict = delivery.sla_verdict if delivery is not None else "INFEASIBLE"
    workload = bundle.workload_distribution.value if bundle.workload_distribution.present else None
    workload_badge = f"[{workload.badge}]" if workload is not None else "Workload receipt unavailable"
    summary = project_export_summary(bundle)
    sides = {}
    if comparison_before is not None:
        sides = {"before": project_export_summary(project_export_surface(comparison_before)), "after": summary}
    if diagnostic is not None:
        values = _plain_record(diagnostic.wire_fields(project_json))
        body = _panel("infeasible", _table(("Receipt", "Value"), values.items()), lang)
    else:
        assert kpis is not None
        body = _kpi_strip(kpis, bundle.phase)
        if sides:
            body += _table(("Side", "Goodput / Die", "SLA verdict", "Qualified matches"), (
                (role.title(), arm["serving_output_tps_per_die"], arm["sla_verdict"],
                 observation["qualified_matches"] if _is_mapping(observation := arm["observation"]) and observation else None)
                for role, arm in sides.items()
            ))
        if delivery is not None:
            if not delivery.hbm_feasible:
                body += _status("hbm_infeasible", "HBM infeasible · Counterfactual diagnostic timing")
                body += _table(
                    ("Role", "Rank", "Stage", "Resident HBM (GiB)", "Load Peak HBM (GiB)",
                     "Usable HBM (GiB)", "Installed HBM (GiB)"),
                    ((failure.role, failure.rank.value if failure.rank.present else None, failure.stage, failure.resident_hbm_bytes / GIB_BYTES,
                      failure.load_peak_hbm_bytes / GIB_BYTES, failure.usable_hbm_bytes / GIB_BYTES,
                      failure.installed_hbm_bytes / GIB_BYTES) for failure in delivery.capacity_failures),
                )
            input_tps = delivery.input_tps.value if delivery.input_tps.status == "present" else None
            body += _table(("Measure", "Value"), (("Input throughput (tokens/s)", input_tps),))
        body += f'<p class="badge">step_conservation_err_ns == 0 · {_text(kpis.step_conservation_err_ns == 0)}</p>'
        if kpis.tail_status == "unresolved_tail" or verdict == "UNRESOLVED":
            body += _status("unresolved_tail", f"UNRESOLVED tail · unresolved_intervals {_number(kpis.unresolved_intervals)}")
        if bundle.phase == "denoise_step":
            body += _status("denoise_step", "denoise_step · Step Latency and diffusion step metrics")
        charts = (
            ("exposed", _exposed_chart(bundle, kpis)), ("ladder", _ladder_chart(bundle)),
            ("roofline", _roofline_chart(bundle)), ("memory", _memory_chart(bundle, kpis)),
            ("schedule", _schedule_chart(bundle)), ("ramp", _ramp_chart(bundle, kpis)),
        )
        body += '<div class="grid">' + "".join(_panel(key, chart, lang) for key, chart in charts) + '</div>'
        reconciliation = bundle.reconciliation
        basis = bundle.calibration_basis
        observation = basis.value if basis.present else None
        body += _panel("reconciliation", _table(("Source", "Observation status", "Qualified matches"), (
            (reconciliation.value.source_label, observation["status"] if observation else "unidentified",
             observation["qualified_matches"] if observation else 0),
        )) if reconciliation.present else _status("reconciliation_unavailable", "Observed reconciliation receipt unavailable."), lang)
        body += _panel("operators", _operators(bundle, lang), lang)
    ramp = bundle.sla_ramp
    walls: dict[str, Metric[int] | bool] | None = None
    if kpis is not None:
        walls = {
            "b_active_per_dp": kpis.b_active_per_dp, "b_prefix_max": kpis.b_prefix_max, "b_sla_max": kpis.b_sla_max,
            "b_sla_certified_global": kpis.b_sla_certified_global, "b_vram_max": kpis.b_vram_max,
            "b_goodput_opt": kpis.b_goodput_opt,
        }
    payload: dict[str, _Stringifiable] = {
        "labels": {"en": {**EXPORT_LABELS_EN, **_WORKBENCH_TEXT}, "zh": {**EXPORT_LABELS_ZH, **_WORKBENCH_ZH}},
        "step_conservation_err_ns": kpis.step_conservation_err_ns if kpis is not None else None,
        "walls": walls,
        "summary": summary,
        "sides": sides,
        "configuration": project_public_scenario_config(bundle),
        "ramp": [
            {
                "batch_per_dp": point.batch_per_dp, "step_ns": point.step_ns,
                "serving_output_tps_per_die": point.goodput_tps_per_allocated_die,
                "hbm_pass": point.hbm_pass, "sla_pass": point.sla_pass,
            }
            for point in ramp.value.points
        ] if ramp.present else [],
        "operators": [
            {"operator": _clean_text(op.op_id), "rank": op.gap_radar_rank, "duration_ns": op.dur_ns,
             "l_star_ns": op.l_star_ns, "exposed_ns": op.exposed_ns}
            for op in bundle.operators
        ],
    }
    data = _escape_script_json(json.dumps(json_payload(payload), ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    return f'''<!doctype html>
<html lang="{lang}"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:;">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{_text(title)}</title><style>{_CSS}</style></head>
<body><header><strong>{_localized("workbench", lang)} · {_text(bundle.stack_label)}</strong>
<span class="badge">{_text(workload_badge)}</span><span class="badge {_text(verdict)}">{_text(_CHART_ZH.get(verdict, verdict) if lang == "zh" else verdict)}</span>
<button type="button" data-lang="en" aria-pressed="{str(lang == 'en').lower()}" hidden>EN</button>
<button type="button" data-lang="zh" aria-pressed="{str(lang == 'zh').lower()}" hidden>中文</button></header>
<main><h1>{_text(title)}</h1><p>{phase} · {_localized("aclgraph", lang)} {_text(bundle.graph_capture_mode)}</p>
<p class="legend">{' · '.join(_localized(key, lang) for key in _TECH_LABELS)}</p>{_localize_chart_text(body, lang)}</main>
<dialog id="drawer" aria-labelledby="drawer-title"><form method="dialog"><button type="submit" data-i18n="close">{_text(_WORKBENCH_ZH["close"] if lang == "zh" else "Close")}</button></form>
<h2 id="drawer-title"></h2><div id="drawer-body"></div></dialog>
<script type="application/json" id="workbench-data">{data}</script><script>{_JS}</script></body></html>
'''
export_html_report = export_html_workbench
