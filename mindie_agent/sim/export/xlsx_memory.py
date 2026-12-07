# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Project sealed Ascend NPU weight, cache, and stage-budget receipts in GiB."""
from __future__ import annotations

from mindie_agent.sim.schema.memory import MemoryCalculatorLedger, WeightLedgerRow
from mindie_agent.sim.schema.report import EXPORT_BUNDLE_V3_SCHEMA, GIB_BYTES, ExportBundle

from .ooxml import STYLE_FLOAT3, STYLE_PCT, STYLE_TOTAL_FLOAT3, Worksheet, column_letter
from .xlsx_summary import apply_col_widths, write_banner, write_headers, write_values

MEMORY_COLS = 18
MEMORY_ZH = {
    "HBM & KV Memory": "HBM 与 KV 内存", "Ascend NPU HBM Utilization": "Ascend NPU HBM 使用率",
    "Max Stage HBM (GiB)": "阶段 HBM 峰值 (GiB)", "Min Headroom (GiB)": "最小余量 (GiB)",
    "Die HBM Capacity (GiB)": "单卡 HBM 容量 (GiB)", "Usable HBM Budget (GiB)": "可用 HBM 预算 (GiB)",
    "Max HBM Concurrency / DP": "每 DP 的 HBM 并发上限", "Weight Ledger": "权重账本", "Group": "组",
    "Tensor": "张量", "Category": "类别", "Local Shape": "本地形状", "Quant Format": "量化格式",
    "Payload (GiB)": "载荷 (GiB)", "Scale / Aux (GiB)": "缩放与辅助数据 (GiB)",
    "HBM Resident (GiB)": "HBM 驻留 (GiB)", "Host Offload (GiB)": "主机卸载 (GiB)",
    "KV & Recurrent State": "KV 与循环状态", "Component": "组件", "Cache Kind": "缓存类型",
    "Layers / Stage": "每阶段层数", "Per Request (GiB)": "单请求 (GiB)", "Batch Total (GiB)": "批量合计 (GiB)",
    "Per-Stage HBM Budget": "各阶段 HBM 预算", "Stage": "阶段", "Owned Layers": "负责层数",
    "KV / State (GiB)": "KV 与状态 (GiB)", "Workspace (GiB)": "工作区 (GiB)",
    "Reserve (GiB)": "预留 (GiB)", "Runtime HBM (GiB)": "运行时 HBM (GiB)",
    "Load Peak HBM (GiB)": "加载期 HBM 峰值 (GiB)", "Comm Buffer (GiB)": "通信缓冲区 (GiB)",
    "Allocator Fragmentation (GiB)": "分配器碎片 (GiB)", "SSD Offload (GiB)": "SSD 卸载 (GiB)",
    "Recurrent Snapshot HBM (GiB)": "循环状态快照 HBM (GiB)", "Headroom (GiB)": "余量 (GiB)",
    "Fits HBM": "满足 HBM 预算",
    "KV Cache Dtype": "KV 缓存数据类型",
}


def _weight_residency(row: WeightLedgerRow, ledger: MemoryCalculatorLedger, *, v3: bool) -> tuple[int, int]:
    if v3 or row.hbm_resident_bytes or row.host_offload_bytes:
        return row.hbm_resident_bytes, row.host_offload_bytes
    if row.is_vision and not ledger.include_vision_tower:
        return 0, 0
    if row.is_engram_or_ple and ledger.engram_host_offload:
        return 0, row.per_die_bytes
    return row.per_die_bytes, 0


def _write_weights(ws: Worksheet, ledger: MemoryCalculatorLedger, *, v3: bool) -> int:
    write_banner(ws, 7, MEMORY_COLS, "Weight Ledger")
    write_headers(ws, 8, ("Group", "Tensor", "Category", "Local Shape", "Quant Format", "Payload (GiB)",
                          "Scale / Aux (GiB)", "HBM Resident (GiB)", "Host Offload (GiB)"))
    for index, row in enumerate(ledger.weight_rows, 9):
        hbm, host = _weight_residency(row, ledger, v3=v3)
        write_values(ws, index, (row.group, row.name, row.category, f"{row.local_rows} × {row.local_cols}", row.quant_format,
                                 row.payload_bytes / GIB_BYTES, (row.scale_bytes + row.aux_bytes) / GIB_BYTES,
                                 hbm / GIB_BYTES, host / GIB_BYTES))
    ws.set_auto_filter(f"A8:I{len(ledger.weight_rows) + 8}")
    return len(ledger.weight_rows) + 10


def _write_cache(ws: Worksheet, start: int, ledger: MemoryCalculatorLedger) -> int:
    write_banner(ws, start, MEMORY_COLS, "KV & Recurrent State")
    write_headers(ws, start + 1, ("Component", "Cache Kind", "Layers / Stage", "Per Request (GiB)", "Batch Total (GiB)"))
    for index, row in enumerate(ledger.cache_rows, start + 2):
        write_values(ws, index, (row.component, row.cache_kind, " / ".join(map(str, row.active_layers_per_stage)),
                                 row.per_request_bytes / GIB_BYTES, row.batch_total_bytes / GIB_BYTES))
    return start + len(ledger.cache_rows) + 3


def _write_stage_budgets(ws: Worksheet, start: int, ledger: MemoryCalculatorLedger) -> None:
    write_banner(ws, start, MEMORY_COLS, "Per-Stage HBM Budget")
    write_headers(ws, start + 1, (
        "Stage", "Owned Layers", "Payload (GiB)", "Scale / Aux (GiB)", "Engram / PLE HBM (GiB)",
        "Host Offload (GiB)", "KV / State (GiB)", "Workspace (GiB)", "Reserve (GiB)", "Runtime HBM (GiB)",
        "Usable HBM Budget (GiB)", "Headroom (GiB)", "Load Peak HBM (GiB)", "Comm Buffer (GiB)",
        "Allocator Fragmentation (GiB)", "SSD Offload (GiB)", "Recurrent Snapshot HBM (GiB)", "Fits HBM",
    ))
    first = start + 2
    for index, row in enumerate(ledger.stage_budgets, first):
        quantities = (
            row.weight_payload_bytes, row.weight_scale_aux_bytes, row.engram_ple_hbm_bytes, row.engram_ple_host_bytes,
            row.cache_bytes, row.workspace_peak_bytes, row.reserve_bytes, row.total_hbm_bytes, row.usable_hbm_budget_bytes,
            row.headroom_bytes, row.load_peak_hbm_bytes, row.comm_buffer_bytes, row.allocator_fragmentation_bytes,
            row.offload_ssd_bytes, row.recurrent_snapshot_hbm_bytes,
        )
        write_values(ws, index, (row.stage, row.owned_layers, *(n / GIB_BYTES for n in quantities), row.fits_hbm))
    end = first + len(ledger.stage_budgets) - 1
    if end >= first:
        for col, func, source, value in (
            (6, "MAX", 10, ledger.max_stage_hbm_bytes),
            (8, "MIN", 12, min(row.headroom_bytes for row in ledger.stage_budgets)),
        ):
            letter = column_letter(source)
            ws.set_cell(5, col, value / GIB_BYTES, formula=f"{func}({letter}{first}:{letter}{end})", style=STYLE_TOTAL_FLOAT3)


def populate_memory_sheet(ws: Worksheet, bundle: ExportBundle) -> None:
    ledger = bundle.memory_ledger
    apply_col_widths(ws, (30, 24, 24, 18, 24, 19, 21, 19, 19, 19, 19, 19, 19, 19, 23, 19, 24, 16))
    ws.freeze_panes(8, 2)
    write_banner(ws, 1, MEMORY_COLS, "HBM & KV Memory")
    write_values(ws, 3, ("Model", ledger.model_name, "Hardware", ledger.hardware_sku, "Quant Format",
                         ledger.weight_quant_display or ledger.weight_quant, "KV Cache Dtype", ledger.cache_dtype))
    write_values(ws, 4, ("Die HBM Capacity (GiB)", ledger.die_hbm_capacity_bytes / GIB_BYTES,
                         "Usable HBM Budget (GiB)", ledger.usable_hbm_bytes / GIB_BYTES, "Ascend NPU HBM Utilization"))
    ws.set_cell(4, 6, ledger.gpu_memory_utilization, style=STYLE_PCT)
    write_values(ws, 5, ("Max HBM Concurrency / DP", ledger.max_hbm_concurrency_per_dp, "Fits HBM", ledger.fits_hbm,
                         "Max Stage HBM (GiB)", ledger.max_stage_hbm_bytes / GIB_BYTES,
                         "Min Headroom (GiB)", None))
    ws.set_cell(6, 3, "Host Offload (GiB)")
    ws.set_cell(6, 4, ledger.max_stage_host_offload_bytes / GIB_BYTES, style=STYLE_FLOAT3)
    start = _write_weights(ws, ledger, v3=bundle.schema == EXPORT_BUNDLE_V3_SCHEMA)
    start = _write_cache(ws, start, ledger)
    _write_stage_budgets(ws, start, ledger)
