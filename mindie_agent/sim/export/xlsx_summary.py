# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Project deployment, step KPIs, and ceiling witnesses into the summary sheet."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, Protocol, runtime_checkable

from mindie_agent.contracts.diagnostic import OnboardingGapLedger
from mindie_agent.contracts.stage_e_admission import ProvenanceTier, StackReleasePin
from mindie_agent.sim.catalog.hardware_family import NS_PER_US
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt, StepSummaryMetrics
from mindie_agent.sim.ir.total_values import Metric
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.export_format import OVERLAP_EXPOSED_EPS_MS, ns_to_ms_exact
from mindie_agent.sim.schema.json_wire import (
    JsonValue,
    PlainJsonValue,
    is_wire_null,
    plain_json_value,
    project_json,
)
from mindie_agent.sim.schema.report import (
    GIB_BYTES,
    MACRO_L1_HIERARCHY,
    NS_PER_MS,
    ActionRoadmapRow,
    ExportBundle,
    MacroModuleRow,
    ServingPlanReceipt,
    StepKpiReceipt,
    bundle_step_int_ns,
)
from mindie_agent.sim.schema.scenario import DualTrackBoundSummary
from mindie_agent.sim.schema.stack import validate_admission_commitment
from mindie_agent.sim.schema.step import NS_PER_SECOND

from .bundle import ExportBundle as SurfaceBundle
from .ooxml import (
    HEADER_ROW_HEIGHT_PT,
    STYLE_CARD_HDR,
    STYLE_FLOAT3,
    STYLE_HEADER,
    STYLE_INT,
    STYLE_KPI_HIGHLIGHT,
    STYLE_L1_TEXT,
    STYLE_MASKED_NUM,
    STYLE_MERGED,
    STYLE_SECTION,
    STYLE_TEXT,
    STYLE_TEXT_WRAP,
    STYLE_TOTAL_FLOAT3,
    STYLE_TOTAL_TEXT,
    BarChartSpec,
    ChartSeries,
    Worksheet,
)
from .public_view import (
    DEPLOYMENT_LABELS_ZH,
    OPTIMIZATION_LEVELS,
    PUBLIC_ATTRIBUTION_CATEGORY_ORDER,
    deployment_label,
    project_delivery_comparison,
    project_export_surface,
    project_tiered_optimization_ladder,
    require_step_kpis,
)
from .xlsx_labels import (
    CANDIDATE_HEADERS,
    CANDIDATE_TITLE,
    LADDER_HEADERS,
    OPTIMIZATION_EFFORT,
    optimization_effort,
    optimization_label,
    optimization_reason,
)

SHEET_SUMMARY = "Summary & Ceiling"
SHEET_BREAKDOWN = "Kernel Breakdown & Regions"
SHEET_MEMORY = "HBM & KV Memory"
SHEET_PENDING_KERNELS = "Pending & Provenance"
SHEET_MEASURED = "Reconciliation_msprof"
SUMMARY_COLS = 13
SUM_KPI_STEP_ROW = 14
SUM_KPI_AMORTIZED_ROW = 25
SUM_KPI_NTOK_ROW = 26
SUM_KPI_WALL_ROW = 27
SUM_B5_NS_COL = 2
SUM_B5_MS_COL = 3
SUM_B5_CAT_COL = 4
SUM_B5_NOTE_START = 5
PCT_DIVISOR = 100.0

OPTIMIZATION_LEVEL_LABELS = dict(zip(OPTIMIZATION_LEVELS, (
    "L1 · Deployment & Runtime",
    "L2 · Graph Cleanup & Compute–Memory Tradeoffs",
    "L3 · Local Vector Fusion",
    "L4 · Cross-Unit CV & MC2 Fusion",
    "L5 · Ultimate Mega-Kernel Ceiling",
), strict=True))
_OPTIMIZATION_LEVEL_LABELS_ZH = dict(zip(OPTIMIZATION_LEVEL_LABELS.values(), (
    "L1 · 部署与运行时",
    "L2 · 图级去冗余与算存权衡",
    "L3 · 局部向量算子融合",
    "L4 · 跨单元 CV 与 MC2 通信计算融合",
    "L5 · 终极 Mega-Kernel 上限",
), strict=True))
OPTIMIZATION_LADDER_TITLE = "Composable Five-Level Optimization Ladder"
_TIER_LEVELS = {
    **dict(zip((
        "l1_deployment_runtime", "l2_graph_redundancy_tradeoffs", "l3_local_vector_fusion",
        "l4_cross_unit_cv_mc2_fusion", "l5_ultimate_mega_kernel",
    ), OPTIMIZATION_LEVELS, strict=True)),
    **{level: level for level in OPTIMIZATION_LEVELS},
}
_LEVEL_EFFORT = dict(zip(OPTIMIZATION_LEVELS, OPTIMIZATION_EFFORT, strict=True))
_BYTES_PER_MB = 1_000_000

SUMMARY_ZH = {
    **DEPLOYMENT_LABELS_ZH,
    **_OPTIMIZATION_LEVEL_LABELS_ZH,
    OPTIMIZATION_LADDER_TITLE: "可组合五级优化阶梯",
    "TPOT mean (ms)": "TPOT 均值 (ms)", "TTFT P50 (ms)": "TTFT 第 50 百分位 (ms)",
    "TTFT P95 (ms)": "TTFT 第 95 百分位 (ms)", "Cube MFU (%)": "Cube 利用率（MFU，%）",
    "Vector MFU (%)": "Vector 单元利用率（MFU，%）", "HBM MBU (%)": "HBM 读写利用率（MBU，%）",
    "Link Util (%)": "链路利用率 (%)", "Binding State": "绑定状态", "UNCONSTRAINED": "无约束",
    "tail_status": "尾部状态", "step_conservation_err_ns": "单步守恒误差 (ns)",
    "not_applicable": "不适用", "unresolved_tail": "尾部待确认", "UNRESOLVED": "待确认",
    "PASS": "通过", "FAIL": "未通过", "L* (ms)": "物理下界 L* (ms)", "RV": "随机变量",
    "Bound Scope": "界限范围", "L* Lean (ns)": "精简物理下界 L* (ns)", "Shipping Delta (ns)": "主线差值 (ns)",
    "Framework Delta (ns)": "框架差值 (ns)", "Operator DSL Delta (ns)": "算子 DSL 差值 (ns)",
    "Optimality Gap (ns)": "最优性差距 (ns)", "Topology": "拓扑", "Denoise Step": "去噪单步",
    "Denoise Steps": "去噪步数", "CFG Scale": "CFG 比例", "Latent Grid": "潜空间网格", "Total Video (s)": "视频时长 (s)",
    "Load Peak HBM (GiB)": "加载峰值 HBM (GiB)", "Usable HBM Budget (GiB)": "可用 HBM 预算 (GiB)",
    "ISL P50/P90/P99": "输入长度 P50/P90/P99", "OSL P50/P90/P99": "输出长度 P50/P90/P99",
    "Router Affinity": "路由亲和性", "Joint Dependence": "联合依赖", "Arrival SCV": "到达间隔 SCV",
    "Seed": "随机种子", "Turn": "轮次", "Event Kind": "事件类别", "Padding Waste (%)": "填充浪费 (%)",
    "Reference ISL": "参考输入长度", "Reference OSL": "参考输出长度", "Prefix Hit Rate": "前缀命中率",
    "CVaR P95 (ms)": "CVaR 第 95 百分位 (ms)", "PP Bubble Increase (%)": "PP 空档增幅 (%)",
    "Sync Barrier Skew (%)": "同步屏障偏差 (%)", "N/A": "不适用", "Value (ms)": "值 (ms)",
    "Dual-Track Metric": "双路径指标", "Category / Scope": "类别与范围", "Definition (Zero Clamping)": "定义（保留有符号值）",
    "ACLGraph": "ACLGraph 模式", "Graph Capture": "图捕获模式",
    "Engram / PLE HBM (GiB)": "Engram / PLE 的 HBM 占用 (GiB)",
    "signature_digest": "签名摘要", "unresolved_intervals": "待确认区间",
    "Dual-Track Bounds & 4-Gap Attribution": "双路径界限与四类差距归因",
    "L1 · Attention": "L1 · 注意力", "L1 · MoE / FFN": "L1 · MoE 与前馈网络",
    "L1 · Residual / Norm / Memory": "L1 · 残差、归一化与记忆",
    "L1 · Unfused Collectives": "L1 · 未融合的集合通信", "L1 · Speculative Draft & LM Head": "L1 · 投机草稿与词表头",
    "L2 · Idle / Wait": "L2 · 空闲与等待", "L2 · Exposed Host Bubble": "L2 · 暴露的主机调度空档",
    "L2 · KDA / GDN Linear Attention": "L2 · KDA / GDN 线性注意力",
    "L2 · MLA Prolog (Q/KV Low-Rank & Absorb)": "L2 · MLA 前置处理（Q/KV 低秩分解与吸收）",
    "L2 · DSA / Sparse Indexer (LI)": "L2 · DSA 与稀疏索引器 (LI)",
    "L2 · Latent / Core Attention & DCP": "L2 · 潜空间注意力、核心注意力与 DCP",
    "L2 · MLA / DSA O-Proj & Output Gate": "L2 · MLA / DSA 输出投影与门控",
    "L2 · MoE Router & Dispatch/Combine": "L2 · MoE 路由与分发、合并",
    "L2 · MoE Routed Experts (GMM1 / Act / GMM2)": "L2 · MoE 路由专家（GMM1 / 激活 / GMM2）",
    "L2 · MoE Shared Experts (MSO Overlapped vs Exposed)": "L2 · MoE 共享专家（MSO 掩盖与暴露）",
    "L2 · Dense FFN": "L2 · 稠密前馈网络", "L2 · Block AttnRes / mHC / RMSNorm": "L2 · 分块 AttnRes / mHC / RMSNorm",
    "L2 · Exposed TP/SP/DCP Collectives": "L2 · 暴露的 TP/SP/DCP 集合通信",
    "L2 · Draft Layers (DSpark / MTP)": "L2 · 草稿层（DSpark / MTP）",
    "L2 · Verify & LM Head / Embedding": "L2 · 验证、词表头与嵌入",
    "L2 · Engram / PLE Memory": "L2 · Engram / PLE 记忆", "L2 · Vision / Multimodal Encoder": "L2 · 视觉与多模态编码器",
    "Hardware SKU": "硬件型号", "PD Pool": "PD 池化配比", "PD Transfer": "PD 传输模式",
    "Prompt / Output": "序列长度", "Parallelism": "并行切分策略", "Batch / Concurrency": "并发批量",
    "Speculative": "投机配置", "Quant / Cache": "量化与缓存配置", "Fused MC2": "MC2 融合等级",
    "MSO": "共享专家多流掩盖", "Sheet 1 Block 1": "总览表部署配置",

    "Step Span (ms)": "单步耗时 (ms)", "Goodput / Die (tokens/s)": "单卡有效吞吐 (tokens/s)",
    "Decode TPOT Tail (ms)": "Decode TPOT 尾部 (ms)", "Prefill TTFT P99 (ms)": "Prefill TTFT 第 99 百分位 (ms)",
    "TPOT tail (ms)": "TPOT 尾部 (ms)", "Step Latency (ms)": "单步延迟 (ms)",
    "Deployment & Workload": "部署与工作负载", "Model": "模型", "Hardware": "硬件",
    "Deployment": "部署", "Phase": "阶段", "Batch / DP": "每 DP 批量", "Allocated Dies": "已分配芯片",
    "Prompt Tokens": "输入 Tokens", "Output Tokens": "输出 Tokens", "Workload Profile": "工作负载配置",
    "Workload Source": "工作负载来源", "Admission Policy": "准入策略", "Variable Length Tax": "变长负载开销",
    "Workload Bucket": "工作负载分桶", "Weight": "权重", "ISL Tokens": "ISL Tokens", "OSL Tokens": "OSL Tokens",
    "Metric": "指标", "Evaluated": "评估值", "Before": "优化前", "After": "优化后", "Delta": "差值",
    "Goodput (tokens/s)": "有效吞吐 (tokens/s)", "SLA Verdict": "SLA 判定", "SLA Target (ms)": "SLA 目标 (ms)",
    "Tokens / Die": "单卡 Token 数", "Time / Token / Die (us)": "单卡单 Token 耗时 (us)",
    "Idle / Wait (ns)": "空闲与等待 (ns)", "SLA Dimensions": "SLA 维度", "Quantile": "分位数",
    "Delivery Boundary": "交付边界", "Target": "目标值", "Observed": "观测值", "Status": "状态",
    "Samples": "样本数", "Effective Samples": "有效样本数", "Evidence": "依据",
    "Five-Level Ceiling Ladder": "五级性能上限", "Level": "级别", "Exact (ns)": "精确值 (ns)",
    "Latency (ms)": "延迟 (ms)", "L1 · Mainline": "L1 · 主线实现", "L2 · Framework": "L2 · 框架",
    "L3 · Operator DSL": "L3 · 算子 DSL", "L4 · Physical Sol": "L4 · 物理下界", "L5 · Hardware Ceiling": "L5 · 硬件上限",
    "L1/L2 Exposed Breakdown": "L1/L2 暴露耗时明细", "Module": "模块", "Exposed (ms)": "暴露耗时 (ms)",
    "Masked (ms)": "被掩盖耗时 (ms)", "Before Exposed (ms)": "优化前暴露耗时 (ms)",
    "After Exposed (ms)": "优化后暴露耗时 (ms)", "Before Masked (ms)": "优化前被掩盖耗时 (ms)",
    "After Masked (ms)": "优化后被掩盖耗时 (ms)", "Action Roadmap": "优化路线图",
    "Script Audit Action Roadmap": "脚本审核优化路线图", "Action": "操作", "Detail": "详情", "Expected Gain (ms)": "预计收益 (ms)",
    "Step KPIs": "单步指标",
    "Workload Distribution": "工作负载分布",
    "Variable-Length Workload Overhead": "变长负载开销",
    "Unavailable": "不可用", "Deployment Mode": "部署模式", "Context Basis": "上下文基准",
    "Serving Delivery": "服务交付", "Input (tokens/s)": "输入吞吐 (tokens/s)",
    "Output / Die (tokens/s)": "单卡输出吞吐 (tokens/s)",
    "Passing Goodput / Die (tokens/s)": "满足 SLA 的单卡有效吞吐 (tokens/s)",
    "Service Window (ns)": "服务时间窗口 (ns)", "Used Dies": "已使用芯片",
    "HBM Infeasible": "HBM 容量不足", "HBM Admissible": "满足 HBM 容量",
    "INAPPLICABLE": "不适用", "Diagnostic Step": "诊断单步",
    "Summary & Ceiling": "总览与性能上限",
    "Failed HBM Ranks": "HBM 容量不足的 Rank", "Role": "角色", "Rank": "Rank", "Stage": "阶段",
    "Installed HBM (GiB)": "已安装 HBM (GiB)", "Resident HBM (GiB)": "驻留 HBM (GiB)",
}


def apply_col_widths(ws: Worksheet, widths: Sequence[float | None]) -> None:
    for col, width in enumerate(widths, start=1):
        if width is not None:
            ws.set_col_width(col, width)


def write_banner(ws: Worksheet, row: int, col_end: int, text: str, style: int = STYLE_SECTION) -> None:
    ws.set_cell(row, 1, text, style=style)
    ws.merge_range(row, 1, row, col_end)


_CellValue = bool | int | float | str | None
_WireCellValue = JsonValue | PlainJsonValue


def write_row(
    ws: Worksheet, row: int, entries: Sequence[tuple[_CellValue, str | None, int]], *, start_col: int = 1,
) -> None:
    for col, (value, formula, style) in enumerate(entries, start_col):
        ws.set_cell(row, col, value, formula=formula, style=style)


def write_values(ws: Worksheet, row: int, values: Sequence[_WireCellValue], *, start_col: int = 1) -> None:
    for col, raw in enumerate(values, start_col):
        if raw is None:
            value = None
        elif isinstance(raw, (bool, int, float, str)):
            value = raw
        else:
            raise TypeError(f"non_primitive_xlsx_cell_value:{row}:{col}:{type(raw).__name__}")
        style = STYLE_INT if type(value) is int else STYLE_FLOAT3 if isinstance(value, float) else STYLE_TEXT_WRAP
        ws.set_cell(row, col, value, style=style)


def write_headers(ws: Worksheet, row: int, labels: Sequence[str], *, start_col: int = 1) -> None:
    ws.set_row_height(row, HEADER_ROW_HEIGHT_PT)
    for col, text in enumerate(labels, start_col):
        ws.set_cell(row, col, text, style=STYLE_HEADER)


def phase_label(phase: str) -> str:
    return {"prefill": "Prefill", "decode": "Decode", "denoise_step": "Denoise Step"}[phase]


def _metric_value(metric: Metric[float]) -> float | None:
    return metric.value if metric.status == "present" else None


def _sla_verdict(bundle: SurfaceBundle) -> str:
    if bundle.delivery is None:
        raise AttributeError("'NoneType' object has no attribute 'sla_verdict'")
    return bundle.delivery.sla_verdict


def _write_kpis(ws: Worksheet, bundle: SurfaceBundle, after: SurfaceBundle | None) -> None:
    target = after or bundle
    kpi = target.kpi_receipt.value if target.kpi_receipt.present else None
    latency_label, latency = {
        "prefill": ("Prefill TTFT P99 (ms)", (kpi.ttft_p99_ms.value if kpi.ttft_p99_ms.status == "present" else None) if kpi else None),
        "decode": ("Decode TPOT Tail (ms)", (kpi.tpot_tail_ctx_ms.value if kpi.tpot_tail_ctx_ms.status == "present" else None) if kpi else None),
        "denoise_step": ("Step Latency (ms)", (kpi.step_latency_ms.value if kpi.step_latency_ms.status == "present" else None) if kpi else None),
    }[target.phase]
    for col, (text, value) in enumerate((
        ("Step Span (ms)", ns_to_ms_exact(kpi.step_span_ns if kpi else bundle_step_int_ns(target))), (latency_label, latency),
        ("Goodput / Die (tokens/s)", (kpi.goodput_tps_per_allocated_die.value if kpi.goodput_tps_per_allocated_die.status == "present" else None) if kpi else None),
        ("Cube MFU (%)", (kpi.cube_mfu_pct.value if kpi.cube_mfu_pct.status == "present" else None) if kpi else target.network_cube_mfu),
        ("Vector MFU (%)", (kpi.vec_mfu_pct.value if kpi.vec_mfu_pct.status == "present" else None) if kpi else target.network_vec_mfu),
        ("HBM MBU (%)", (kpi.hbm_mbu_pct.value if kpi.hbm_mbu_pct.status == "present" else None) if kpi else target.network_mbu),
    ), start=1):
        start = 2 * col - 1
        ws.set_cell(1, start, text, style=STYLE_CARD_HDR)
        ws.merge_range(1, start, 1, start + 1)
        ws.set_cell(2, start, value if value is not None else "Unavailable", style=STYLE_KPI_HIGHLIGHT)
        ws.merge_range(2, start, 2, start + 1)

    write_banner(ws, 12, SUMMARY_COLS, "Step KPIs")
    write_headers(ws, 13, ("Metric", "Before", "After", "Delta") if after else ("Metric", "Evaluated"))
    metrics: tuple[tuple[int, str, Callable[[SurfaceBundle], _CellValue]], ...] = (
        (14, "Step Span (ms)", lambda b: ns_to_ms_exact(b.kpi_receipt.value.step_span_ns if b.kpi_receipt.present else bundle_step_int_ns(b))),
        (15, "TPOT mean (ms)", lambda b: _metric_value(b.kpi_receipt.value.tpot_mean_ctx_ms)),
        (16, "Decode TPOT Tail (ms)", lambda b: _metric_value(b.kpi_receipt.value.tpot_tail_ctx_ms)),
        (17, "Prefill TTFT P99 (ms)", lambda b: _metric_value(b.kpi_receipt.value.ttft_p99_ms)),
        (18, "Goodput / Die (tokens/s)", lambda b: _metric_value(b.kpi_receipt.value.goodput_tps_per_allocated_die)),
        (19, "Goodput (tokens/s)", lambda b: _metric_value(b.kpi_receipt.value.goodput_cluster_tps)),
        (20, "L* (ms)", lambda b: ns_to_ms_exact(b.kpi_receipt.value.step_l_star_ns)),
        (21, "SLA Verdict", _sla_verdict),
        (22, "tail_status", lambda b: b.kpi_receipt.value.tail_status),
        (23, "SLA Target (ms)", lambda b: (
            b.kpi_receipt.value.sla_target_ms.value if b.kpi_receipt.value.sla_target_ms.present else None
        )),
        (24, "Idle / Wait (ns)", lambda b: b.kpi_receipt.value.idle_or_wait_ns),
        (SUM_KPI_AMORTIZED_ROW, "Time / Token / Die (us)", lambda b: b.us_per_tok_die),
        (SUM_KPI_NTOK_ROW, "Tokens / Die", lambda b: b.n_tok_per_die),
        (SUM_KPI_WALL_ROW, "Binding State", lambda b: b.binding_state),
        (28, "Cube MFU (%)", lambda b: _metric_value(b.kpi_receipt.value.cube_mfu_pct)),
        (29, "Vector MFU (%)", lambda b: _metric_value(b.kpi_receipt.value.vec_mfu_pct)),
        (30, "HBM MBU (%)", lambda b: _metric_value(b.kpi_receipt.value.hbm_mbu_pct)),
        (31, "Link Util (%)", lambda b: _metric_value(b.kpi_receipt.value.link_util_pct)),
        (32, "Step Latency (ms)", lambda b: _metric_value(b.kpi_receipt.value.step_latency_ms)),
        (33, "TTFT P50 (ms)", lambda b: _metric_value(b.kpi_receipt.value.ttft_p50_ms)),
        (34, "TTFT P95 (ms)", lambda b: _metric_value(b.kpi_receipt.value.ttft_p95_ms)),
        (35, "step_conservation_err_ns", lambda b: b.kpi_receipt.value.step_conservation_err_ns),
    )
    legacy_rows = {SUM_KPI_STEP_ROW, SUM_KPI_AMORTIZED_ROW, SUM_KPI_NTOK_ROW, SUM_KPI_WALL_ROW}
    comparable = False
    if after is not None:
        delivery_comparison: Mapping[str, PlainJsonValue] = project_delivery_comparison(bundle, after)
        comparable = delivery_comparison["status"] == "evaluated"
    for row, text, get in metrics:
        before_value = get(bundle) if bundle.kpi_receipt.present or row in legacy_rows else None
        write_values(ws, row, (text, before_value))
        if after is not None:
            after_value = get(after) if after.kpi_receipt.present or row in legacy_rows else None
            write_values(ws, row, (after_value,), start_col=3)
            if ((row not in {18, 19} or comparable) and isinstance(before_value, (int, float))
                    and isinstance(after_value, (int, float))):
                ws.set_cell(row, 4, after_value - before_value, formula=f"C{row}-B{row}", style=STYLE_FLOAT3)


def _write_delivery(ws: Worksheet, row: int, bundle: SurfaceBundle, marker: str) -> int:
    delivery = bundle.delivery
    if delivery is None:
        return row
    write_banner(ws, row, SUMMARY_COLS, "Serving Delivery")
    write_values(ws, row + 1, (marker, "HBM Admissible" if delivery.hbm_feasible else "HBM Infeasible",
                               "Service Window (ns)", delivery.service_window_ns, delivery.role,
                               delivery.service_window_scope if delivery.hbm_feasible else "Diagnostic Step"))
    write_values(ws, row + 2, ("Input (tokens/s)", plain_json_value(project_json(delivery.input_tps)), "Allocated Dies", delivery.allocated_dies,
                               "Used Dies", delivery.used_dies))
    write_values(ws, row + 3, ("Passing Goodput / Die (tokens/s)",
                               plain_json_value(project_json(delivery.passing_output_tps_per_allocated_die)), "SLA Verdict", delivery.sla_verdict,
                               "Output / Die (tokens/s)", plain_json_value(project_json(delivery.serving_output_tps_per_die))))
    row += 5
    if delivery.capacity_failures:
        write_banner(ws, row, SUMMARY_COLS, "Failed HBM Ranks")
        write_headers(ws, row + 1, ("Role", "Rank", "Stage", "Resident HBM (GiB)", "Load Peak HBM (GiB)",
                                    "Usable HBM Budget (GiB)", "Installed HBM (GiB)"))
        row += 2
        for failure in delivery.capacity_failures:
            write_values(ws, row, (failure.role, (failure.rank.value if failure.rank.present else None), failure.stage, failure.resident_hbm_bytes / GIB_BYTES,
                                   failure.load_peak_hbm_bytes / GIB_BYTES, failure.usable_hbm_bytes / GIB_BYTES,
                                   failure.installed_hbm_bytes / GIB_BYTES))
            row += 1
        row += 1
    return row


def _write_deployment(ws: Worksheet, bundle: ExportBundle) -> None:
    mem = bundle.memory_ledger
    workload = bundle.workload_distribution.value if bundle.workload_distribution.present else None
    write_banner(ws, 4, SUMMARY_COLS, "Deployment & Workload")
    write_values(ws, 5, ("Model", bundle.model_name, "Hardware", bundle.hardware_sku, "Phase", phase_label(bundle.phase)))
    write_values(ws, 6, ("Deployment Mode", deployment_label(bundle.deployment_mode), "Batch / DP", mem.concurrency,
                         "Allocated Dies", bundle.deployment_total_dies or mem.total_dies))
    write_values(ws, 7, ("TP", mem.tp, "DP", mem.dp, "PP", mem.pp, "EP", mem.ep, "DCP", mem.dcp, "PCP", mem.pcp))
    write_values(ws, 8, ("Prompt Tokens", bundle.prompt_tokens, "Output Tokens", bundle.output_tokens,
                         "ACLGraph", bundle.graph_capture_mode, "Topology", bundle.topology_preset))
    if workload is not None:
        write_values(ws, 9, ("Workload Distribution", workload.profile_id, f"[{workload.badge}]",
                             "Workload Source", workload.source_kind, "Admission Policy", workload.admission_policy))
        write_values(ws, 10, ("ISL P50/P90/P99", workload.isl_p50, workload.isl_p90, workload.isl_p99,
                              "OSL P50/P90/P99", workload.osl_p50, workload.osl_p90, workload.osl_p99))
    else:
        write_values(ws, 9, ("Workload Distribution", "Unavailable"))
    if bundle.dit_schedule_summary.present:
        dit = bundle.dit_schedule_summary.value
        write_values(ws, 11, ("Denoise Steps", dit.denoise_steps, "CFG Scale", dit.cfg_scale,
                              "Latent Grid", " × ".join(map(str, dit.latent_grid)), "Total Video (s)", dit.total_video_s))


def _write_sla_dimensions(ws: Worksheet, row: int, bundle: ExportBundle, marker: str) -> int:
    dimensions = bundle.kpi_receipt.value.sla_dimensions if bundle.kpi_receipt.present else ()
    for dim in dimensions:
        write_values(ws, row, (marker, dim.metric, dim.quantile, dim.context_basis, dim.delivery_boundary,
                               dim.rv, dim.target.value if dim.target.present else None, _metric_value(dim.observed),
                               dim.status, dim.sample_count,
                               dim.effective_sample_count, dim.tail_status, dim.evidence_ref))
        row += 1
    return row


_OptimizationRecord = dict[str, PlainJsonValue]


def _optimization_record(value: PlainJsonValue) -> _OptimizationRecord:
    if isinstance(value, dict):
        return value
    raise TypeError("xlsx_optimization_expected_record")


def _optimization_text(value: PlainJsonValue) -> str:
    if isinstance(value, str):
        return value
    raise TypeError("xlsx_optimization_expected_text")


def _optimization_number(value: PlainJsonValue) -> int | float:
    if isinstance(value, (int, float)):
        return value
    raise TypeError("xlsx_optimization_expected_number")


def _optimization_items(value: PlainJsonValue) -> list[PlainJsonValue]:
    if isinstance(value, list):
        return value
    raise TypeError("xlsx_optimization_expected_array")


def _optimization_rank(proposal: _OptimizationRecord) -> int | float:
    return _optimization_number(proposal["roi_rank"])


def _optimization_level(proposal: _OptimizationRecord) -> str:
    return _TIER_LEVELS[_optimization_text(proposal["tier"])]


def _optimization_clock_ns(item: PlainJsonValue, step_ms: PlainJsonValue) -> int | float | None:
    if isinstance(item, dict):
        for key in ("step_span_ns", "span_ns", "latency_ns"):
            value = item.get(key)
            if value is not None:
                return _optimization_number(value)
        step_ms = item.get("latency_ms", item.get("step_latency_ms", step_ms))
    elif item is not None:
        return _optimization_number(item)
    return round(_optimization_number(step_ms) * NS_PER_MS) if step_ms is not None else None


def _optimization_proofs(
    proposals: Sequence[_OptimizationRecord], lang: Literal["en", "zh"],
) -> str:
    proofs = [_optimization_record(proof) for proposal in proposals if (proof := proposal["feasibility"]) is not None]
    if not proofs:
        return optimization_label("Not assessed", lang)
    checks = (
        ("SRAM", "pipeline_sram_fits"), ("Parallel", "parallelism_safe"), ("Varlen", "varlen_seqlen_safe"),
    )
    summary = " / ".join(
        f"{optimization_label(label, lang)} {optimization_label('Pass' if all(p[key] for p in proofs) else 'Fail', lang)}"
        for label, key in checks
    )
    reasons = {
        _optimization_text(reason): None
        for proof in proofs for reason in _optimization_items(proof["blocking_reasons"])
    }
    return "\n".join((summary, *(optimization_reason(reason, lang) for reason in reasons)))


def _write_optimization_candidates(
    ws: Worksheet, row: int, proposals: Sequence[_OptimizationRecord], lang: Literal["en", "zh"],
) -> int:
    write_banner(ws, row, SUMMARY_COLS, optimization_label(CANDIDATE_TITLE, lang))
    write_headers(ws, row + 1, tuple(optimization_label(label, lang) for label in CANDIDATE_HEADERS))
    for index, proposal in enumerate(proposals, row + 2):
        title = _optimization_text(proposal["title"])
        status = _optimization_text(proposal["status"])
        if status in {"rejected", "unsupported"} and "_" in title:
            title = optimization_reason(title, lang)
        write_values(ws, index, (
            proposal["roi_rank"], _optimization_level(proposal), optimization_label(title, lang),
            optimization_label(_optimization_text(proposal["target_block"]), lang),
            ", ".join(map(_optimization_text, _optimization_items(proposal["replaces_op_ids"]))) or optimization_label("none", lang),
            proposal["resulting_kernel_count"], proposal["saved_kernel_launches"],
            _optimization_number(proposal["eliminated_hbm_bytes"]) / _BYTES_PER_MB,
            optimization_label(_optimization_text(proposal["compute_vs_memory_delta"]), lang),
            proposal["incremental_gain_ms"], optimization_effort(_optimization_text(proposal["engineering_cost_tier"]), lang),
            _optimization_proofs((proposal,), lang), optimization_label(status, lang),
        ))
    if not proposals:
        write_values(ws, row + 2, (optimization_label("Unavailable", lang),))
    return row + max(1, len(proposals)) + 3


def write_optimization_ladder(
    ws: Worksheet, row: int, bundle: ExportBundle, *, columns: int, chart: bool = False,
    lang: Literal["en", "zh"] = "en",
) -> int:
    ladder = bundle.five_level_ladder.value if bundle.five_level_ladder.present else None
    tiered_slot = bundle.tiered_optimization_ladder
    sealed = tiered_slot.value if tiered_slot.present else None
    raw = sealed or bundle.effective_config.get("tiered_optimization_ladder")
    tiered: _OptimizationRecord = project_tiered_optimization_ladder(raw)
    raw_levels = tiered.get("levels", tiered)
    if isinstance(raw_levels, list):
        levels: _OptimizationRecord = {}
        for entry in raw_levels:
            level_record = _optimization_record(entry)
            levels[_optimization_text(level_record["level"])] = level_record
    else:
        levels = _optimization_record(raw_levels)
    proposals = sorted(
        map(_optimization_record, _optimization_items(tiered["proposals"])), key=_optimization_rank,
    ) if "proposals" in tiered else []
    legacy_spans = (
        (ladder.m_mainline_ns, ladder.a_star_framework_ns, ladder.a_star_dsl_ns, ladder.l_star_hw_ns, ladder.l_global_ns)
        if ladder else (bundle_step_int_ns(bundle), None, None, None, None)
    )
    spans = tuple(
        _optimization_clock_ns(levels.get(level), tiered.get(f"{level.lower()}_step_ms"))
        for level in OPTIMIZATION_LEVELS
    ) if tiered else legacy_spans
    baseline_ms = tiered.get("baseline_step_ms")
    baseline_ns = round(_optimization_number(baseline_ms) * NS_PER_MS) if baseline_ms is not None else spans[0]
    write_banner(ws, row, columns, OPTIMIZATION_LADDER_TITLE)
    write_headers(ws, row + 1, tuple(optimization_label(label, lang) for label in LADDER_HEADERS))
    write_headers(ws, row + 1, (optimization_label("Baseline (ns)", lang),), start_col=11)
    write_values(ws, row + 1, (baseline_ns,), start_col=12)
    start = row + 2
    baseline_ref = f"$L${row + 1}"
    previous_ns, previous_ref = baseline_ns, baseline_ref
    unavailable = optimization_label("Unavailable", lang)
    for index, ((level, title), ns) in enumerate(zip(OPTIMIZATION_LEVEL_LABELS.items(), spans, strict=True), start):
        item = levels.get(level)
        candidates = [proposal for proposal in proposals if _optimization_level(proposal) == level]
        committed = [proposal for proposal in candidates if proposal["status"] == "committed"]
        status = item.get("status") if isinstance(item, dict) else None
        if candidates:
            statuses = [proposal["status"] for proposal in candidates]
            status = "committed" if committed else "retained_parent" if "retained_parent" in statuses else statuses[0]
        if status is None:
            status = "Unavailable" if ns is None else "Reported" if tiered else "Legacy estimate"
        effort = candidates[0]["engineering_cost_tier"] if candidates else _LEVEL_EFFORT[level]
        write_values(ws, index, (
            title, ns if ns is not None else unavailable, ns / float(NS_PER_MS) if ns is not None else None,
            optimization_label(_optimization_text(status), lang), unavailable, unavailable,
            sum(_optimization_number(p["eliminated_hbm_bytes"]) for p in committed) / _BYTES_PER_MB if candidates else unavailable,
            sum(_optimization_number(p["saved_kernel_launches"]) for p in committed) if candidates else unavailable,
            optimization_effort(_optimization_text(effort), lang),
            _optimization_proofs(committed or candidates, lang),
        ))
        if ns is not None and baseline_ns is not None and baseline_ns > 0:
            ws.set_cell(index, 5, 100 * (baseline_ns - ns) / baseline_ns,
                        formula=f"IF({baseline_ref}>0,100*({baseline_ref}-B{index})/{baseline_ref},0)", style=STYLE_FLOAT3)
        if ns is not None and previous_ns is not None:
            ws.set_cell(index, 6, (previous_ns - ns) / float(NS_PER_MS),
                        formula=f"({previous_ref}-B{index})/{NS_PER_MS}", style=STYLE_FLOAT3)
        previous_ns, previous_ref = ns, f"B{index}"
    end = start + len(OPTIMIZATION_LEVELS) - 1
    if chart:
        latency = optimization_label("Latency (ms)", lang)
        ws.add_chart(BarChartSpec(OPTIMIZATION_LADDER_TITLE, optimization_label("Level", lang), latency,
                                 (columns, row + 1), (columns + 8, row + 14), (
            ChartSeries(latency, f"A{start}:A{end}", f"C{start}:C{end}"),
        )))
        if tiered:
            return _write_optimization_candidates(ws, end + 2, proposals, lang)
    if chart and ladder is not None and not tiered:
        write_values(ws, start + 5, ("Bound Scope", ladder.bound_scope, "L* Lean (ns)", ladder.l_star_lean_ns))
        write_values(ws, start + 6, ("Shipping Delta (ns)", ladder.delta_shipping_ns,
                                    "Framework Delta (ns)", ladder.delta_framework_ns,
                                    "Operator DSL Delta (ns)", ladder.delta_operator_dsl_ns,
                                    "Optimality Gap (ns)", ladder.delta_optimality_gap_ns))
    return row + 15 if chart else end + 2


def _write_macro_breakdown(ws: Worksheet, row: int, macro_rows: Sequence[MacroModuleRow], *, compare: bool) -> int:
    write_banner(ws, row, SUMMARY_COLS, "L1/L2 Exposed Breakdown")
    headers = ("Module", "Before Exposed (ms)", "After Exposed (ms)", "Before Masked (ms)", "After Masked (ms)") if compare else (
        "Module", "Exposed (ms)", "Masked (ms)",
    )
    write_headers(ws, row + 1, headers)
    nested_rows = []
    for name, _ in MACRO_L1_HIERARCHY:
        children = [item for item in macro_rows if item.l1_group == name]
        if children:
            nested_rows.append(replace(
                children[0], module_name=name, before_ms=sum(item.before_ms for item in children),
                after_ms=sum(item.after_ms for item in children),
                masked_before_ms=sum(item.masked_before_ms for item in children),
                masked_after_ms=sum(item.masked_after_ms for item in children),
            ))
            nested_rows.extend(children)
    nested_rows.extend(item for item in macro_rows if not item.l1_group)
    start = row + 2
    for index, item in enumerate(nested_rows, start):
        parent = next((name for name, _ in MACRO_L1_HIERARCHY if name == item.module_name), None)
        name = f"L1 · {parent.split('. ', 1)[-1].split(' (', 1)[0]}" if parent else f"L2 · {item.module_name}"
        ws.set_cell(index, 1, name, style=STYLE_L1_TEXT if parent else STYLE_TEXT_WRAP)
        values = (item.before_ms, item.after_ms, item.masked_before_ms, item.masked_after_ms) if compare else (
            item.before_ms, item.masked_before_ms,
        )
        exposed_cols = 2 if compare else 1
        for col, ms in enumerate(values, 2):
            style = STYLE_MASKED_NUM if col > 1 + exposed_cols or ms <= OVERLAP_EXPOSED_EPS_MS else STYLE_FLOAT3
            ws.set_cell(index, col, ms, style=style)
    end = max(start, start + len(nested_rows) - 1)
    if not macro_rows:
        ws.set_cell(start, 1, "Unavailable")
    series: tuple[ChartSeries, ...] = (ChartSeries(headers[1], f"A{start}:A{end}", f"B{start}:B{end}"),)
    if compare:
        series += (ChartSeries(headers[2], f"A{start}:A{end}", f"C{start}:C{end}"),)
    ws.add_chart(BarChartSpec("L1/L2 Exposed Breakdown", "Module", "Exposed (ms)",
                              (5, row), (13, row + max(17, len(nested_rows) + 3)), series))
    return max(end + 2, row + max(17, len(nested_rows) + 3) + 1)


def _write_workload_details(ws: Worksheet, row: int, bundle: ExportBundle) -> int:
    workload = bundle.workload_distribution.value if bundle.workload_distribution.present else None
    if workload is not None:
        write_banner(ws, row, SUMMARY_COLS, "Workload Distribution")
        write_values(ws, row + 1, ("Router Affinity", workload.router_affinity, "Joint Dependence",
                                    workload.joint_dependence_model, "Arrival SCV", workload.arrival_scv,
                                    "Seed", workload.seed, "Evidence", workload.ordered_trace_ref))
        write_headers(ws, row + 2, ("Workload Bucket", "Weight", "Turn", "ISL Tokens", "OSL Tokens", "Event Kind"))
        detail_row = row + 3
        for bucket in workload.buckets:
            for turn in bucket.session_turns:
                write_values(ws, detail_row, (bucket.bucket_id, bucket.weight, turn.turn_index,
                                              turn.isl_new_tokens, turn.osl_tokens, turn.event_kind))
                detail_row += 1
        row = detail_row + 1
    tax = bundle.variable_length_tax.value if bundle.variable_length_tax.present else None
    if tax is not None:
        write_banner(ws, row, SUMMARY_COLS, "Variable-Length Workload Overhead")
        write_values(ws, row + 1, ("Status", tax.status, tax.unavailable_reason))
        if tax.status == "computed":
            write_headers(ws, row + 2, ("Workload Profile", "Latency (ms)", "Goodput / Die (tokens/s)"))
            write_values(ws, row + 3, ("[IDEAL_FIXED_UPPER_BOUND]", tax.ideal_fixed_step_ms, tax.ideal_fixed_tps_per_die))
            write_values(ws, row + 4, ("[PRODUCTION_VARIABLE_LENGTH]", tax.variable_length_expected_step_ms,
                                        tax.variable_length_tps_per_die))
            write_values(ws, row + 5, ("Variable Length Tax", tax.variable_length_tax_pct, "CVaR P95 (ms)",
                                        tax.variable_length_cvar_p95_ms, "Padding Waste (%)", tax.padding_waste_pct))
            write_values(ws, row + 6, ("Reference ISL", tax.reference_isl, "Reference OSL", tax.reference_osl,
                                        "Prefix Hit Rate", tax.matched_prefix_hit_rate, "PP Bubble Increase (%)",
                                        tax.pp_bubble_increase_pct, "Sync Barrier Skew (%)", tax.sync_barrier_skew_pct))
        row = ws.max_row + 2
    return row


def _write_dual_track_row(
    ws: Worksheet,
    row: int,
    label: str,
    val_ns: int | None,
    tag: str,
    note: str,
    *,
    ns_style: int = STYLE_INT,
    ms_style: int = STYLE_FLOAT3,
    text_style: int = STYLE_TEXT,
    ns_formula: str | None = None,
    ms_formula: str | None = None,
) -> None:
    ws.set_cell(row, 1, label, style=text_style)
    if val_ns is None:
        ws.set_cell(row, SUM_B5_NS_COL, "N/A", style=STYLE_MERGED)
        ws.set_cell(row, SUM_B5_MS_COL, "", style=STYLE_MERGED)
    else:
        ws.set_cell(row, SUM_B5_NS_COL, int(val_ns), formula=ns_formula, style=ns_style)
        ws.set_cell(row, SUM_B5_MS_COL, float(val_ns) / float(NS_PER_MS), formula=ms_formula, style=ms_style)
    ws.set_cell(row, SUM_B5_CAT_COL, tag, style=STYLE_MERGED if text_style == STYLE_TEXT else text_style)
    ws.set_cell(row, SUM_B5_NOTE_START, note, style=text_style)
    ws.merge_range(row, SUM_B5_NOTE_START, row, SUMMARY_COLS)


def _populate_summary_dual_track_block(
    ws: Worksheet, start_row: int, summary: DualTrackBoundSummary | None,
) -> int:
    if summary is None:
        return start_row
    if not isinstance(summary, DualTrackBoundSummary):
        raise ModelingError(f"summary_sheet_dual_track_bounds_invalid:{type(summary).__name__}")
    r_banner = start_row + 1
    write_banner(
        ws, r_banner, SUMMARY_COLS,
        "Dual-Track Bounds & 4-Gap Attribution",
        STYLE_SECTION,
    )
    r_hdr = r_banner + 1
    ws.set_row_height(r_hdr, HEADER_ROW_HEIGHT_PT)
    for c1, c2, lbl in (
        (1, 1, "Dual-Track Metric"),
        (SUM_B5_NS_COL, SUM_B5_NS_COL, "Exact (ns)"),
        (SUM_B5_MS_COL, SUM_B5_MS_COL, "Value (ms)"),
        (SUM_B5_CAT_COL, SUM_B5_CAT_COL, "Category / Scope"),
        (SUM_B5_NOTE_START, SUMMARY_COLS, "Definition (Zero Clamping)"),
    ):
        ws.set_cell(r_hdr, c1, lbl, style=STYLE_HEADER)
        if c2 > c1:
            ws.merge_range(r_hdr, c1, r_hdr, c2)

    r_cur = r_hdr + 1
    bound_rows: list[tuple[str, int | None, str, str]] = [
        ("bound_scope", None, summary.bound_scope, "Pre-lowering / current-op bound scope"),
        ("T_sim", summary.t_sim_ns, "bound", "Simulated step span"),
        ("L_global", summary.l_global_ns, "bound", "Global pre-lowering physical lower bound"),
        ("L_cur(ship)", summary.l_cur_ship_ns, "bound", "Current-op shipping physical lower bound"),
        ("L_cur(fused)", summary.l_cur_fused_ns, "bound", "Current-op fused physical lower bound"),
        ("U_cur", summary.u_cur_ns, "bound", "Current-op executable witness upper bound"),
        ("U_fused", summary.u_fused_ns, "bound", "Fused executable witness upper bound"),
    ]
    if summary.t_obs_ns.status == "present":
        bound_rows.append(("T_obs", summary.t_obs_ns.value if summary.t_obs_ns.status == "present" else None, "observed", "Measured hardware step latency"))
    gap_rows: list[tuple[str, int | None, str, str]] = [
        ("Gap 1: T_sim - L_global (gap_global_ns)", summary.gap_global_ns, "gap", "Headroom to global pre-lowering physical bound"),
        ("Gap 2: T_sim - L_cur(ship) (gap_cur_op_ns)", summary.gap_cur_op_ns, "gap", "Headroom under fixed current-op shipping lowering"),
        ("Gap 3: T_sim - U_fused (gap_witness_fused_ns)", summary.gap_witness_fused_ns, "gap", "Executable fused witness gain (attribution target)"),
        ("Gap 4: T_obs - T_sim (gap_sim_vs_obs_ns)", gap.value if (gap := summary.gap_sim_vs_obs_ns).status == "present" else None, "gap", "Signed simulator-vs-observed residual (unclamped)"),
        ("Fusion Breakthrough (fusion_breakthrough_ns)", summary.fusion_breakthrough_ns, "breakthrough", "max(0, L_cur(ship) - U_fused): fusion breaking current-op bound"),
    ]
    for label, val_ns, tag, note in (*bound_rows, *gap_rows):
        _write_dual_track_row(ws, r_cur, label, val_ns, tag, note)
        r_cur += 1

    totals = {cat: 0 for cat in PUBLIC_ATTRIBUTION_CATEGORY_ORDER}
    for rec in summary.attributions:
        totals[rec.category] += int(rec.attributed_gain_ns)
    attr_start = r_cur
    for cat in PUBLIC_ATTRIBUTION_CATEGORY_ORDER:
        _write_dual_track_row(
            ws, r_cur, f"Attribution: {cat}", totals[cat], cat,
            "One-way post-witness ABI attribution category total",
        )
        r_cur += 1
    attr_end = r_cur - 1
    attr_sum = sum(totals.values())
    _write_dual_track_row(
        ws, r_cur, "Attribution Total (Conserved = T_sim - U_fused)", attr_sum, "conservation",
        "One-way attribution conservation sum",
        ns_style=STYLE_INT, ms_style=STYLE_TOTAL_FLOAT3, text_style=STYLE_TOTAL_TEXT,
        ns_formula=f"=SUM(B{attr_start}:B{attr_end})",
        ms_formula=f"=B{r_cur}/{NS_PER_MS}",
    )
    return r_cur + 1


class TamperedSurfaceProjectionError(ModelingError):
    """A reported metric or winner disagrees with its evaluated evidence."""


@dataclass(frozen=True, slots=True)
class SurfaceMetrics:
    winner_origin_sha256: str
    physical_plan_sha256: str
    step_span_ns: int
    step_ms: float
    goodput_cluster_tps: float
    throughput_per_die_tokens_per_s: float


def project_surface_metrics(receipts: tuple[EvaluatedOriginReceipt, ...]) -> SurfaceMetrics:
    """Project the fastest sealed step with a physical-plan digest tie break."""
    if not receipts:
        raise TamperedSurfaceProjectionError("surface_projection_requires_evaluated_receipts")

    def winner_key(receipt: EvaluatedOriginReceipt) -> tuple[int, str]:
        return receipt.summary.step_span_ns, receipt.physical_plan_sha256

    winner = min(receipts, key=winner_key)
    summary = winner.summary
    ns = summary.step_span_ns
    cluster = summary.effective_tokens_per_step / (ns / NS_PER_SECOND) if ns else 0.0
    per_die = cluster / summary.allocated_dies if summary.allocated_dies else 0.0
    return SurfaceMetrics(winner.receipt_sha256, winner.physical_plan_sha256, ns, ns / NS_PER_MS, cluster, per_die)


@runtime_checkable
class _SurfaceEvidence(Protocol):
    @property
    def evaluated_origins(self) -> tuple[EvaluatedOriginReceipt, ...]: ...


def surface_evidence(bundle: ExportBundle) -> tuple[EvaluatedOriginReceipt, ...]:
    return bundle.evaluated_origins if isinstance(bundle, _SurfaceEvidence) else ()


def admission_payload(receipt: EvaluatedOriginReceipt) -> dict[str, str]:
    return {
        "provenance_tier": receipt.provenance_tier.value,
        "admission_mode": receipt.admission_mode.value,
        "scope_sha256": receipt.scope_sha256,
        "ledger_sha256": receipt.ledger_sha256,
    }


def validate_export_bundle(bundle: ExportBundle | OnboardingGapLedger) -> ExportBundle:
    if isinstance(bundle, OnboardingGapLedger) or (
        bundle.effective_config.get("provenance_tier") == ProvenanceTier.DIAGNOSTIC_UNSEALED
    ):
        raise ModelingError("diagnostic_unsealed_execution_forbidden")
    evidence = surface_evidence(bundle)
    config: dict[str, JsonValue] = dict(bundle.effective_config)
    for receipt in evidence:
        key = receipt.five_tuple_key
        stack = (StackReleasePin.IDEAL_TARGET.value
                 if key.present and key.value.stack_pin_and_cann == StackReleasePin.IDEAL_TARGET.value else "")
        validate_admission_commitment(receipt, stack_id=stack)
    verify_surface_projection(evidence, bundle)
    for receipt in evidence:
        if receipt.receipt_sha256 == bundle.origin_receipt_sha256:
            if bundle.graph_id != receipt.physical_plan_sha256 or bundle.model_name != receipt.five_tuple_key.value.family:
                raise ModelingError("export_receipt_plan_mismatch")
            if bundle.workload_binding_sha256 != receipt.workload_binding_sha256:
                raise ModelingError("export_receipt_workload_mismatch")
            for name, expected in admission_payload(receipt).items():
                if name in config and config[name] != expected:
                    raise ModelingError(f"export_receipt_admission_mismatch:{name}")
                config[name] = expected
    return replace(bundle, effective_config=config) if config != bundle.effective_config else bundle


def _verify_scalar(field: str, actual: JsonValue | None, expected: str | int | float) -> None:
    if isinstance(actual, bool) or actual != expected:
        raise TamperedSurfaceProjectionError(f"surface_projection_mismatch:{field}")


def _require_surface_references(
    receipts: tuple[EvaluatedOriginReceipt, ...], references: Sequence[JsonValue | None],
) -> None:
    verified = {receipt.receipt_sha256 for receipt in receipts}
    if not verified or any(isinstance(ref, str) and ref and ref not in verified for ref in references):
        raise TamperedSurfaceProjectionError("surface_projection_missing_verified_receipts")


def _bundle_references(bundle: ExportBundle) -> tuple[str, ...]:
    if isinstance(bundle, SurfaceBundle):
        return bundle.origin_receipt_sha256, bundle.winner_origin_sha256, bundle.challenger_origin_sha256
    return (bundle.origin_receipt_sha256,)


def _verify_derived_kpis(
    claims: Mapping[str, JsonValue | None], summary: StepSummaryMetrics, cluster: float,
) -> None:
    # A sealed step provides one latency sample for each phase it executed.
    # Its latency is also the percentile when this is the only sample.
    expected = {
        "goodput_tps_per_used_die": cluster / summary.used_dies if summary.used_dies else 0.0,
        "ttft_p95_ms": _metric_value(summary.ttft_ms),
        "tpot_p95_ms": _metric_value(summary.tpot_ms),
    }
    for field, scalar in expected.items():
        actual = claims.get(field)
        if scalar is not None and actual is not None and not is_wire_null(actual):
            _verify_scalar(field, actual, scalar)


def _step_kpi_claims(kpis: StepKpiReceipt) -> dict[str, float | None]:
    return {
        "goodput_tps_per_used_die": _metric_value(kpis.goodput_tps_per_used_die),
        "ttft_p95_ms": _metric_value(kpis.ttft_p95_ms),
    }


def _verify_plan_projection(
    receipts: tuple[EvaluatedOriginReceipt, ...], plan: ServingPlanReceipt, delivery_bundle: ExportBundle | None,
) -> SurfaceMetrics:
    _require_surface_references(receipts, (plan.winner_origin_sha256, plan.challenger_origin_sha256))
    metrics = project_surface_metrics(receipts)
    _verify_scalar("winner_origin_sha256", plan.winner_origin_sha256, metrics.winner_origin_sha256)
    winner = next(receipt for receipt in receipts if receipt.receipt_sha256 == metrics.winner_origin_sha256)
    cluster = _bundle_cluster(winner, metrics.goodput_cluster_tps, delivery_bundle)
    _verify_derived_kpis(_step_kpi_claims(plan.kpi_receipt), winner.summary, cluster)
    return metrics


def verify_surface_projection(
    receipts: tuple[EvaluatedOriginReceipt, ...],
    row_or_bundle: Mapping[str, JsonValue] | ExportBundle | ServingPlanReceipt,
    *, delivery_bundle: ExportBundle | None = None,
) -> SurfaceMetrics:
    """Reject scalar or winner claims inconsistent with the full receipt set."""
    if isinstance(row_or_bundle, ExportBundle):
        _require_surface_references(receipts, _bundle_references(row_or_bundle))
        return _verify_bundle_projection(receipts, row_or_bundle)
    if isinstance(row_or_bundle, ServingPlanReceipt):
        return _verify_plan_projection(receipts, row_or_bundle, delivery_bundle)
    _require_surface_references(receipts, tuple(row_or_bundle.get(field) for field in (
        "origin_receipt_sha256", "winner_origin_sha256", "receipt_sha256", "challenger_origin_sha256",
    )))
    metrics = project_surface_metrics(receipts)
    winner = next(receipt for receipt in receipts if receipt.receipt_sha256 == metrics.winner_origin_sha256)
    kpi_cluster = _bundle_cluster(winner, metrics.goodput_cluster_tps, delivery_bundle)
    expected: dict[str, str | int | float] = {
        "winner_origin_sha256": metrics.winner_origin_sha256,
        "origin_receipt_sha256": metrics.winner_origin_sha256,
        "receipt_sha256": metrics.winner_origin_sha256,
        "physical_plan_sha256": metrics.physical_plan_sha256,
        "step_span_ns": metrics.step_span_ns,
        "step_span_us": metrics.step_span_ns / NS_PER_US,
        "step_ms": metrics.step_ms,
        "step_latency_ms": metrics.step_ms,
        "goodput_cluster_tps": metrics.goodput_cluster_tps,
        "throughput_tokens_per_s": metrics.goodput_cluster_tps,
        "throughput_per_die_tokens_per_s": metrics.throughput_per_die_tokens_per_s,
        "goodput_tps_per_allocated_die": metrics.throughput_per_die_tokens_per_s,
        "serving_output_tps_per_die": metrics.throughput_per_die_tokens_per_s,
    }
    for field, scalar in expected.items():
        if field in row_or_bundle:
            _verify_scalar(field, row_or_bundle[field], scalar)
    _verify_derived_kpis(row_or_bundle, winner.summary, kpi_cluster)
    nested_kpis = row_or_bundle.get("kpi_receipt")
    if isinstance(nested_kpis, dict):
        _verify_derived_kpis(nested_kpis, winner.summary, kpi_cluster)
    return metrics


def _bundle_cluster(winner: EvaluatedOriginReceipt, cluster: float, bundle: ExportBundle | None) -> float:
    if isinstance(bundle, SurfaceBundle) and bundle.delivery is not None:
        if not winner.memory.fits_hbm:
            return 0.0
        if bundle.phase == "prefill":
            completes = bundle.context_tokens + bundle.tokens_per_seq >= bundle.prompt_tokens
            return cluster / bundle.tokens_per_seq if completes and bundle.scope == "model" and bundle.tokens_per_seq else 0.0
    return cluster


def _verify_bundle_projection(receipts: tuple[EvaluatedOriginReceipt, ...], bundle: ExportBundle) -> SurfaceMetrics:
    metrics = project_surface_metrics(receipts)
    winner = next(receipt for receipt in receipts if receipt.receipt_sha256 == metrics.winner_origin_sha256)
    summary = winner.summary
    cluster = _bundle_cluster(winner, metrics.goodput_cluster_tps, bundle)
    delivery = bundle.delivery if isinstance(bundle, SurfaceBundle) else None
    per_die = cluster / summary.allocated_dies if summary.allocated_dies else 0.0
    _verify_scalar("origin_receipt_sha256", bundle.origin_receipt_sha256, metrics.winner_origin_sha256)
    if isinstance(bundle, SurfaceBundle):
        _verify_scalar("winner_origin_sha256", bundle.winner_origin_sha256, metrics.winner_origin_sha256)
    _verify_scalar("step_span_ns", bundle.step_span_ns, metrics.step_span_ns)
    _verify_scalar("step_span_us", bundle.step_span_us, metrics.step_span_ns / NS_PER_US)
    _verify_scalar("throughput_tokens_per_s", bundle.throughput_tokens_per_s, cluster)
    _verify_scalar("throughput_per_die_tokens_per_s", bundle.throughput_per_die_tokens_per_s, per_die)
    if bundle.kpi_receipt.present:
        kpis = require_step_kpis(bundle)
        _verify_scalar("kpi.step_span_ns", kpis.step_span_ns, metrics.step_span_ns)
        _verify_scalar("kpi.allocated_dies", kpis.allocated_dies, summary.allocated_dies)
        _verify_scalar("kpi.used_dies", kpis.used_dies, summary.used_dies)
        _verify_scalar("kpi.step_latency_ms", _metric_value(kpis.step_latency_ms), metrics.step_ms)
        _verify_scalar("goodput_cluster_tps", _metric_value(kpis.goodput_cluster_tps), cluster)
        _verify_derived_kpis(_step_kpi_claims(kpis), summary, cluster)
        if summary.allocated_dies:
            _verify_scalar("goodput_tps_per_allocated_die", _metric_value(kpis.goodput_tps_per_allocated_die), per_die)
    if delivery is not None and summary.allocated_dies:
        _verify_scalar("serving_output_tps_per_die", _metric_value(delivery.serving_output_tps_per_die), per_die)
    return metrics


def populate_summary_sheet(
    ws: Worksheet,
    bundle: ExportBundle,
    *,
    compare_bundle: ExportBundle | None = None,
    macro_rows: Sequence[MacroModuleRow] = (),
    roadmap: Sequence[ActionRoadmapRow] = (),
    codesign_note: str = "",
    is_script_audit: bool = False,
    stage_waterfall: Sequence[Mapping[str, _WireCellValue]] = (),
    lang: Literal["en", "zh"] = "en",
) -> None:
    """Write the KPI strip and the sealed receipts behind both native charts."""
    for source in (bundle, compare_bundle):
        if source is not None:
            verify_surface_projection(surface_evidence(source), source)
    apply_col_widths(ws, (34, 18, 29, 23, None, None, None, None, None, None, None, None, 30))
    ws.freeze_panes(2)
    before = project_export_surface(bundle)
    after = project_export_surface(compare_bundle) if compare_bundle is not None else None
    target = after or before
    _write_kpis(ws, before, after)
    _write_deployment(ws, target)
    write_banner(ws, 37, SUMMARY_COLS, "SLA Dimensions")
    write_headers(ws, 38, ("Deployment", "Metric", "Quantile", "Context Basis", "Delivery Boundary", "RV", "Target",
                           "Observed", "Status", "Samples", "Effective Samples", "tail_status", "Evidence"))
    row = _write_sla_dimensions(ws, 39, bundle, "Before" if compare_bundle else "Evaluated")
    if compare_bundle is not None:
        row = _write_sla_dimensions(ws, row, compare_bundle, "After")
    if row == 39:
        ws.set_cell(row, 1, "Unavailable")
        row += 1
    row = _write_delivery(ws, row + 1, before, "Before" if after else "Evaluated")
    if after is not None:
        row = _write_delivery(ws, row, after, "After")
    row = write_optimization_ladder(ws, row, target, columns=SUMMARY_COLS, chart=True, lang=lang)
    row = _write_macro_breakdown(ws, row, macro_rows, compare=compare_bundle is not None)
    row = _write_workload_details(ws, row, target)
    target_bounds = target.dual_track_bounds.value if target.dual_track_bounds.present else None
    before_bounds = bundle.dual_track_bounds.value if bundle.dual_track_bounds.present else None
    row = _populate_summary_dual_track_block(ws, row, target_bounds or before_bounds)
    if roadmap or codesign_note:
        write_banner(ws, row, SUMMARY_COLS,
                     "Script Audit Action Roadmap" if is_script_audit else "Action Roadmap")
        if codesign_note and not roadmap:
            write_banner(ws, row + 1, SUMMARY_COLS, codesign_note, STYLE_TEXT_WRAP)
        write_headers(ws, row + 2, ("Action", "Expected Gain (ms)", "Detail", "Evidence"))
        for index, action in enumerate(roadmap, row + 3):
            gain = action.expected_gain_ms
            write_values(ws, index, (action.title, gain.value if gain.present else None,
                                     action.action_detail, action.cross_ref))
    if stage_waterfall:
        row = ws.max_row + 2
        write_banner(ws, row, SUMMARY_COLS, "Stage Waterfall")
        write_headers(ws, row + 1, ("stage_id", "span_ns", "delta_ns", "status"))
        for index, stage in enumerate(stage_waterfall, row + 2):
            write_values(ws, index, (stage.get("stage_id"), stage.get("span_ns"), stage.get("delta_ns"), stage.get("status")))
