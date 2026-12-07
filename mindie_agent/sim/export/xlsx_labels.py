# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Workbook labels for tiered optimization evidence."""
from __future__ import annotations

from typing import Literal

LADDER_HEADERS = (
    "Level", "Exact (ns)", "Latency (ms)", "Status", "Cumulative Gain (%)", "Incremental Saving (ms)",
    "Eliminated HBM (MB)", "Saved Launches", "Engineering Effort", "Feasibility (SRAM / Parallel / Varlen)",
)
CANDIDATE_TITLE = "Physics-Ranked Optimization Candidates"
CANDIDATE_HEADERS = (
    "Rank", "Tier", "Proposal", "Target Block", "Replaced Ops", "Resulting Kernels", "Saved Launches",
    "Eliminated HBM (MB)", "Tradeoff", "Saving (ms)", "Effort", "Feasibility", "Status",
)
OPTIMIZATION_EFFORT = {
    "zero_custom_kernel": ("No custom kernel", "无需自定义内核"),
    "graph_level_zero_custom_kernel": ("Graph changes · No custom kernel", "图级改造 · 无需自定义内核"),
    "low": ("Low", "低"),
    "medium_high": ("Medium–High", "中高"),
    "high": ("Custom Mega-Kernel · High", "自定义 Mega-Kernel · 高"),
}

_OPTIMIZATION_ZH = {
    **dict(zip(LADDER_HEADERS, (
        "优化层级", "精确耗时 (ns)", "单步时延 (ms)", "状态", "累计收益 (%)", "层级增量收益 (ms)",
        "消除 HBM 访存 (MB)", "减少核启动次数", "工程改造代价", "物理可行性 (片上缓存/并行/变长)",
    ), strict=True)),
    CANDIDATE_TITLE: "按物理收益排序的优化候选项",
    "Rank": "排名", "Tier": "层级", "Proposal": "优化方案", "Target Block": "目标区块",
    "Replaced Ops": "被替换算子", "Resulting Kernels": "改造后内核数", "Tradeoff": "算存权衡",
    "Saving (ms)": "节省耗时 (ms)", "Effort": "工程代价", "Feasibility": "物理可行性",
    "Baseline (ns)": "基准耗时 (ns)", "Unavailable": "不可用", "Not assessed": "未评估",
    "Legacy estimate": "旧版上限估算", "Reported": "已报告",
    "SRAM": "片上缓存", "Parallel": "并行", "Varlen": "变长", "Pass": "通过", "Fail": "未通过",
    "committed": "已采用", "retained_parent": "沿用上一级", "rejected": "已拒绝",
    "unsupported": "不支持", "unsearched": "未搜索",
    "none": "无", "recompute_saves_hbm": "重算减少 HBM 访存", "cache_saves_compute": "缓存减少计算",
    "Resolved runtime execution": "已解析的运行时执行",
    "ACLGraph decode capture": "使用 ACLGraph 捕获解码执行",
    "Elide identical-format casts": "省略输入输出格式相同的类型转换",
    "Retain private intermediates through last use": "将私有中间结果保留至最后一次使用",
    "Resident phase replay": "片上驻留阶段回放",
    "Verified region replay": "已验证的区域回放",
    "Schedule and wait time outside replaced regions": "替换区域之外的调度与等待耗时",
    "Evaluate C8 KV with an admitted numeric contract": "按已验证的数值约定评估 C8 KV 缓存",
    "Evaluate weight-read reuse with a declared acceptance workload": "按声明的接收负载评估权重读取复用",
    "Evaluate attention-local TP against the exposed collective cut": "按集合通信暴露耗时评估注意力模块内的 TP",
    "Bound native communication and compute overlap": "约束原生通信与计算的重叠范围",
    "No executable witness found": "未找到可执行方案",
    "Synthesis unsearched": "未搜索合成方案",
    "Whole region blocked": "整块区域无法融合",
    "Whole-MoE Mega-Kernel": "整块 MoE Mega-Kernel",
    "Whole-Attention Mega-Kernel": "整块注意力 Mega-Kernel",
    "step": "单步",
}

_OPTIMIZATION_EN = {
    "committed": "Committed", "retained_parent": "Retained parent", "rejected": "Rejected",
    "unsupported": "Unsupported", "unsearched": "Unsearched",
    "none": "None", "recompute_saves_hbm": "Recompute saves HBM", "cache_saves_compute": "Caching saves compute",
    "step": "Step",
}

_OPTIMIZATION_REASONS = {
    "target_typed_fusion_binding_unavailable": ("Typed fusion binding unavailable", "缺少带类型约定的融合绑定"),
    "target_typed_fusion_ports_unverified": ("Typed fusion ports unverified", "融合端口的类型约定未经验证"),
    "target_typed_lowering_recipe_unavailable": ("Typed lowering recipe unavailable", "缺少带类型约定的降级规则"),
    "precision_abi_mismatch": ("ABI precision mismatch", "ABI 精度不匹配"),
    "missing_tensor_shape": ("Missing tensor shape", "缺少张量形状"),
    "whole_region_parallelism_unverified": ("Whole-region parallelism unverified", "区域整体并行性未经验证"),
    "ragged_domain_unverified": ("Ragged input domain unverified", "非规则输入域未经验证"),
    "attention_whole_region_schedule_unverified": ("Whole-attention schedule unverified", "整块注意力调度未经验证"),
    "megamoe_sram_budget": ("MoE SRAM budget exceeded", "超出 MoE 片上缓存预算"),
    "megamoe_expert_row_ledger_missing_or_invalid": ("Missing or invalid expert row ledger", "专家行数记录缺失或无效"),
    "megamoe_invalid_expert_placement": ("Invalid expert placement", "专家部署位置无效"),
    "megamoe_direct_cv_route_missing": ("Missing direct MoE Cube–Vector path", "缺少 MoE Cube–Vector 直连路径"),
    "megamoe_peer_progress_unverified": ("MoE peer progress unverified", "MoE 对等方进度未经验证"),
    "megamoe_whole_region_schedule_unverified": ("Whole-MoE schedule unverified", "整块 MoE 调度未经验证"),
    "paged_mla_sram_budget": ("Paged MLA SRAM budget exceeded", "超出分页 MLA 片上缓存预算"),
    "paged_mla_tnd_page_or_chunk_unverified": ("MLA page mapping or chunk order unverified", "MLA 页面映射或分块顺序未经验证"),
    "paged_mla_direct_l0c_ub_l1_route_missing": ("Missing direct MLA L0C–UB–L1 path", "缺少 MLA L0C–UB–L1 直连路径"),
    "paged_mla_parallel_cuts_invalid": ("Invalid MLA parallel boundaries", "MLA 并行边界无效"),
    "paged_mla_whole_region_schedule_unverified": ("Whole-MLA schedule unverified", "整块 MLA 调度未经验证"),
}


def optimization_label(text: str, lang: Literal["en", "zh"]) -> str:
    labels = _OPTIMIZATION_ZH if lang == "zh" else _OPTIMIZATION_EN
    return labels.get(text, text)


def optimization_effort(code: str, lang: Literal["en", "zh"]) -> str:
    en, zh = OPTIMIZATION_EFFORT[code]
    return zh if lang == "zh" else en


def optimization_reason(code: str, lang: Literal["en", "zh"]) -> str:
    en, zh = _OPTIMIZATION_REASONS.get(code, (f"Reason code ({code})", f"原因编号（{code}）"))
    return zh if lang == "zh" else en
