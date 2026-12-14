# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Bilingual labels for the same fixed-work bounds and independent replays."""

from typing import Literal

_EN = {
    "summary": "Execution and bounds", "resources": "Resource bounds", "timing": "Critical path",
    "coverage": "Replays", "candidates": "Candidates", "evaluated": "Evaluated", "positive": "Faster",
    "fusion": "Fusion", "optimization": "Configuration", "kind": "Change", "saving": "Saving (ns)",
    "after": "After (ns)", "before": "Before (ns)", "hardware": "Hardware bound (ns)",
    "installed": "Installed bound (ns)", "practical": "Practical bound (ns)", "basis": "Capacity source",
    "scope": "Bounds apply to the work issued in this execution.",
    "resource": "Resource", "clock": "Simulation (ns)", "gaps": "Gap breakdown (ns)",
    "capacity": "Capacity", "dependency": "Dependencies", "contention": "Contention", "wait": "Wait",
    "share": "Share (%)", "exposed": "Exposed (ns)", "kernels": "Kernel IDs", "traffic": "HBM bytes saved",
    "launches": "Launches saved", "difficulty": "Difficulty", "limit": "UB budget (bytes)",
    "peak": "UB peak (bytes)", "alternatives": "Independent alternatives. Savings cannot be added.",
    "plan": "Physical plan SHA-256", "origin": "Origin receipt SHA-256",
    "unknown": "Savings are unknown for candidates without a replay.",
    "table": "Primitive table SHA-256", "witness": "Dual numerator", "denominator": "Dual denominator",
}
_ZH = {
    "summary": "执行和下界", "resources": "资源下界", "timing": "关键路径",
    "coverage": "重放统计", "candidates": "候选数", "evaluated": "已重放", "positive": "耗时缩短",
    "fusion": "融合", "optimization": "配置", "kind": "变更", "saving": "节省 (ns)",
    "after": "变更后 (ns)", "before": "变更前 (ns)", "hardware": "硬件下界 (ns)",
    "installed": "装机约束下界 (ns)", "practical": "实际架构下界 (ns)", "basis": "容量依据",
    "scope": "下界只适用于本次执行发出的工作。",
    "resource": "资源", "clock": "仿真耗时 (ns)", "gaps": "差距分解 (ns)",
    "capacity": "容量", "dependency": "依赖", "contention": "争用", "wait": "等待",
    "share": "占比 (%)", "exposed": "暴露时间 (ns)", "kernels": "算子标识", "traffic": "减少 HBM 字节",
    "launches": "减少发射次数", "difficulty": "难度", "limit": "UB 预算（字节）",
    "peak": "UB 峰值（字节）", "alternatives": "各备选方案独立重放，节省时间不能相加。",
    "plan": "物理执行计划 SHA-256", "origin": "原始回执 SHA-256",
    "unknown": "尚未重放的候选方案收益未知。",
    "table": "原语表 SHA-256", "witness": "对偶权重分子", "denominator": "对偶权重分母",
}


def projection_labels(lang: Literal["en", "zh"]) -> dict[str, str]:
    return dict(_ZH if lang == "zh" else _EN)
