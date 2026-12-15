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
from dataclasses import replace
from io import BytesIO
from typing import Literal
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from mindie_agent.sim.ir.modeling_contracts import FusionOpportunity, ModelingReport
from mindie_agent.sim.ir.total_values import Metric
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.export_format import OVERLAP_EXPOSED_EPS_MS, ns_to_ms_exact
from mindie_agent.sim.schema.json_wire import (
    JsonValue,
    PlainJsonValue,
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
    bundle_step_int_ns,
)
from mindie_agent.sim.schema.scenario_contracts import DualTrackBoundSummary

from .bundle import ExportBundle as SurfaceBundle
from .modeling import intervention_label, ranked_opportunities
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
    Workbook,
    Worksheet,
)
from .public_view import (
    DEPLOYMENT_LABELS_ZH,
    PUBLIC_ATTRIBUTION_CATEGORY_ORDER,
    deployment_label,
    project_delivery_comparison,
    project_export_surface,
)
from .surface_validation import (
    SurfaceMetrics as SurfaceMetrics,
)
from .surface_validation import (
    TamperedSurfaceProjectionError as TamperedSurfaceProjectionError,
)
from .surface_validation import (
    admission_payload as admission_payload,
)
from .surface_validation import (
    project_surface_metrics as project_surface_metrics,
)
from .surface_validation import (
    surface_evidence as surface_evidence,
)
from .surface_validation import (
    validate_export_bundle as validate_export_bundle,
)
from .surface_validation import (
    verify_surface_projection as verify_surface_projection,
)
from .xlsx_labels import projection_labels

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

SUMMARY_ZH = {
    **DEPLOYMENT_LABELS_ZH,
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
    if target.modeling_report.present:
        row = write_modeling_rows(ws, row, target.modeling_report.value, lang=lang)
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


def write_modeling_rows(ws: Worksheet, row: int, report: ModelingReport, *, lang: Literal["en", "zh"]) -> int:
    """Project the same actual exposure and replay budget as the JSON result."""
    text = projection_labels(lang)
    bounds = report.bounds
    write_banner(ws, row, SUMMARY_COLS, text["scope"])
    write_headers(ws, row + 1, (text["clock"], text["hardware"], text["practical"]))
    write_values(ws, row + 2, (report.t_sim_ns, bounds.l_hw_global_ns, bounds.l_arch_practical_ns))
    write_banner(ws, row + 4, SUMMARY_COLS, text["gaps"])
    write_headers(ws, row + 5, tuple(text[k] for k in ("capacity", "dependency", "contention", "wait")))
    g = bounds.gaps
    write_values(ws, row + 6, (g.capacity_ns, g.dependency_ns, g.contention_ns, g.wait_ns))
    write_banner(ws, row + 8, SUMMARY_COLS, text["timing"])
    write_headers(ws, row + 9, (text["resource"], text["exposed"], text["share"]))
    row += 10
    for kind, ns in report.attribution.by_resource_ns:
        if ns:
            write_values(ws, row, (kind.value, ns, 100 * ns / report.t_sim_ns))
            row += 1
    write_headers(ws, row + 1, tuple(text[k] for k in ("coverage", "candidates", "evaluated", "positive")))
    write_values(ws, row + 2, (
        text["fusion"], report.fusion_candidates, report.fusion_evaluated, len(report.fusion_opportunities),
    ))
    write_values(ws, row + 3, (
        text["optimization"], report.optimization_candidates, report.optimization_evaluated, len(report.optimization_opportunities),
    ))
    row += 5
    if report.fusion_candidates > report.fusion_evaluated or report.optimization_candidates > report.optimization_evaluated:
        write_banner(ws, row, SUMMARY_COLS, text["unknown"])
        row += 2
    items = ranked_opportunities(report)
    if items:
        write_banner(ws, row, SUMMARY_COLS, text["alternatives"])
        write_headers(ws, row + 1, tuple(text[k] for k in (
            "kind", "before", "after", "saving", "launches", "traffic", "difficulty", "peak", "limit", "kernels",
        )))
        row += 2
        for item in items:
            fusion = item if isinstance(item, FusionOpportunity) else None
            write_values(ws, row, (
                text["fusion"] if isinstance(item, FusionOpportunity) else intervention_label(item),
                item.before_ns, item.after_ns, item.before_ns - item.after_ns,
                fusion.launches_saved if fusion else None,
                fusion.proof.eliminated_intermediate_hbm_bytes if fusion else None,
                fusion.difficulty if fusion else None, fusion.proof.ub_peak_bytes if fusion else None,
                fusion.proof.ub_budget_bytes if fusion else None, ", ".join(key.value for key in item.kernel_ids),
            ))
            row += 1
    return row + 1


def render_modeling_workbook(report: ModelingReport, *, lang: Literal["en", "zh"] = "en") -> bytes:
    """Serialize in memory so a caller can stage a complete bundle atomically."""
    text = projection_labels(lang)
    book = Workbook(lang=lang)
    summary = book.create_sheet(text["summary"])
    apply_col_widths(summary, (29, 28, 29, 26, 20, 24, 16, 20, 20, 56))
    summary.freeze_panes(1)
    write_modeling_rows(summary, 1, report, lang=lang)
    rows = book.create_sheet(text["resources"])
    apply_col_widths(rows, (55, 26, 26, 26, 26, 26))
    rows.freeze_panes(5)
    for index, (key, digest) in enumerate((
        ("table", report.primitive_table_sha256), ("plan", report.physical_plan_sha256), ("origin", report.origin_receipt_sha256),
    ), 1):
        write_values(rows, index, (text[key], digest))
        rows.merge_range(index, 2, index, 6)
    write_headers(rows, 5, tuple(text[k] for k in ("resource", "basis", "hardware", "installed", "witness", "denominator")))
    cert = report.bounds.farkas
    for i, (row, number) in enumerate(zip(report.bounds.resources, cert.lambda_num, strict=True), 6):
        write_values(rows, i, (row.row_name, row.capacity_source, row.hardware_ns, row.installed_ns, number, cert.scale_d))
    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        for path, xml in book.project().entries:
            archive.writestr(ZipInfo(path), xml.encode("utf-8"), compress_type=ZIP_DEFLATED)
    return buffer.getvalue()
