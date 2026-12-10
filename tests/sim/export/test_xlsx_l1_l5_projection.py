# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify the cells and cached formulas in the tiered optimization workbooks."""

import re
from dataclasses import replace

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.export.xlsx_exporter import export_bilingual_workbooks
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.optimization.contracts import (
    ENGINEERING_COST_TIERS,
    OPTIMIZATION_TIERS,
    MegaKernelFeasibilityProof,
    OptimizationProposal,
    TieredOptimizationLadder,
)
from openpyxl import load_workbook
from test_ooxml_charts_and_xlsx_sheets import bundle as bundle

pytestmark = pytest.mark.tier0
_HAN = re.compile(r"[\u3400-\u9fff\U00020000-\U000323af]")
_LADDER_HEADERS = {
    "en": ("Level", "Exact (ns)", "Latency (ms)", "Status", "Cumulative Gain (%)", "Incremental Saving (ms)",
           "Eliminated HBM (MB)", "Saved Launches", "Engineering Effort", "Feasibility (SRAM / Parallel / Varlen)"),
    "zh": ("优化层级", "精确耗时 (ns)", "单步时延 (ms)", "状态", "累计收益 (%)", "层级增量收益 (ms)",
           "消除 HBM 访存 (MB)", "减少核启动次数", "工程改造代价", "物理可行性 (片上缓存/并行/变长)"),
}
_CANDIDATE_HEADERS = {
    "en": ("Rank", "Tier", "Proposal", "Target Block", "Replaced Ops", "Resulting Kernels", "Saved Launches",
           "Eliminated HBM (MB)", "Tradeoff", "Saving (ms)", "Effort", "Feasibility", "Status"),
    "zh": ("排名", "层级", "优化方案", "目标区块", "被替换算子", "改造后内核数", "减少核启动次数",
           "消除 HBM 访存 (MB)", "算存权衡", "节省耗时 (ms)", "工程代价", "物理可行性", "状态"),
}
_FEASIBLE = MegaKernelFeasibilityProof(True, 1024, 2048, 512, 1024, True, True, "TP1", (), True, ("TND",), 0, ())
_BLOCKED = replace(
    _FEASIBLE, pipeline_sram_fits=False, parallelism_safe=False, varlen_seqlen_safe=False,
    blocking_reasons=("attention_whole_region_schedule_unverified",),
)


def _proposal(tier, rank, saving, *, status="committed", proof=_FEASIBLE):
    title = "Resolved runtime execution" if tier == 0 else "Verified region replay"
    return OptimizationProposal(
        proposal_id=f"p{rank}", tier=OPTIMIZATION_TIERS[tier], category="region_fusion",
        engineering_cost_tier=ENGINEERING_COST_TIERS[tier], title=title, target_block="s0.l1.attention",
        replaces_op_ids=(f"l1.q_proj.{rank}", f"l1.k_proj.{rank}"), resulting_kernel_count=1,
        saved_kernel_launches=rank, eliminated_hbm_bytes=rank * 125_000,
        compute_vs_memory_delta="recompute_saves_hbm", delta_flops=100, delta_hbm_bytes=-rank * 125_000,
        before_exposed_ms=10, after_exposed_ms=10 - saving, l_star_ms=5, incremental_gain_ms=saving,
        incremental_gain_pct=saving * 10, roi_rank=rank, status=status, feasibility=proof,
    )


def _evidence():
    return TieredOptimizationLadder(
        "p" * 64, "r" * 64, 20, 18, 15, 12, 10, 10, 9, (
            replace(_proposal(4, 6, 0, status="unsupported", proof=_BLOCKED), title="Whole-Attention Mega-Kernel"),
            replace(_proposal(1, 2, 3), title="Retain private intermediates through last use"),
            _proposal(0, 4, 2, proof=None), replace(_proposal(3, 5, 2), title="Resident phase replay"),
            _proposal(2, 3, 3), _proposal(1, 1, 4, status="rejected", proof=_BLOCKED),
        ),
    )


def _row_number(sheet, first_value):
    return next(cell.row for (cell,) in sheet.iter_rows(max_col=1) if cell.value == first_value)


def _row_values(sheet, row, count):
    return tuple(cell.value for cell in sheet[row][:count])


def _assert_workbook_cells(book, lang):
    strings = [cell.value for sheet in book for row in sheet for cell in row if isinstance(cell.value, str)]
    errors = [(sheet.title, cell.coordinate, cell.value) for sheet in book for row in sheet for cell in row
              if cell.data_type == "e"]
    assert errors == []
    if lang == "en":
        assert [value for value in [*book.sheetnames, *strings] if _HAN.search(value)] == []
    else:
        banned = ("WorkloadDistributionSpec", "NonKernelRecordLedger", "Fully masked (0 ns exposed)", "KV Cache Dtype")
        assert [value for value in strings if any(token in value for token in banned)] == []


@pytest.mark.parametrize("comparison", [False, True], ids=["standalone", "comparison"])
def test_tiered_physics_and_roi_in_bilingual_workbooks(bundle, tmp_path, comparison):
    origin, = bundle.evaluated_origins
    assert origin.admission_mode == SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
    evidence = _evidence()
    if comparison:
        # The real report seals this payload in effective_config, on the target arm.
        before = bundle
        after = replace(bundle, feature_track="target", effective_config={"tiered_optimization_ladder": evidence.to_dict()})
    else:
        before = replace(bundle, tiered_optimization_ladder=Slot.of(evidence.to_dict()))
        after = None
    export_bilingual_workbooks(before, tmp_path / "physics.xlsx", lang="both", after_bundle=after)

    for lang, title, candidate_title, ledger_title in (
        ("en", "Composable Five-Level Optimization Ladder", "Physics-Ranked Optimization Candidates", "Non-Kernel Event Ledger"),
        ("zh", "可组合五级优化阶梯", "按物理收益排序的优化候选项", "非内核事件台账"),
    ):
        path = tmp_path / f"physics_{lang}.xlsx"
        formulas = load_workbook(path, data_only=False)
        cached = load_workbook(path, data_only=True)
        try:
            _assert_workbook_cells(formulas, lang)
            _assert_workbook_cells(cached, lang)
            summary, pending = cached.worksheets[0], cached.worksheets[5]
            ledger_row = _row_number(pending, ledger_title)
            assert pending.cell(ledger_row + 1, 2).value == bundle.non_kernel_ledger.value.schema_version
            header = _row_number(summary, title) + 1
            assert _row_values(summary, header, 10) == _LADDER_HEADERS[lang]
            assert summary.cell(header, 12).value == 20_000_000
            levels = [_row_values(summary, row, 10) for row in range(header + 1, header + 6)]
            assert [item[0][:2] for item in levels] == ["L1", "L2", "L3", "L4", "L5"]
            assert [item[1:3] for item in levels] == [
                (18_000_000, 18), (15_000_000, 15), (12_000_000, 12), (10_000_000, 10), (10_000_000, 10),
            ]
            assert [item[4:8] for item in levels] == [
                (10, 2, 0.5, 4), (25, 3, 0.25, 2), (40, 3, 0.375, 3), (50, 2, 0.625, 5), (50, 0, 0, 0),
            ]
            expected_effort = (
                ("No custom kernel", "Custom Mega-Kernel · High") if lang == "en"
                else ("无需自定义内核", "自定义 Mega-Kernel · 高")
            )
            assert (levels[0][8], levels[4][8]) == expected_effort
            assert levels[4][3] == ("Unsupported" if lang == "en" else "不支持")
            assert levels[4][9] == (
                "SRAM Fail / Parallel Fail / Varlen Fail\nWhole-attention schedule unverified" if lang == "en"
                else "片上缓存 未通过 / 并行 未通过 / 变长 未通过\n整块注意力调度未经验证"
            )
            formula_sheet = formulas.worksheets[0]
            baseline = f"$L${header}"
            previous = baseline
            for row in range(header + 1, header + 6):
                assert formula_sheet[f"E{row}"].value == f"=IF({baseline}>0,100*({baseline}-B{row})/{baseline},0)"
                assert formula_sheet[f"F{row}"].value == f"=({previous}-B{row})/1000000"
                previous = f"B{row}"

            table = _row_number(summary, candidate_title)
            assert table == header + 7
            assert _row_values(summary, table + 1, 13) == _CANDIDATE_HEADERS[lang]
            rows = [_row_values(summary, row, 13) for row in range(table + 2, table + 8)]
            assert [(item[0], item[1], item[9]) for item in rows] == [
                (1, "L2", 4), (2, "L2", 3), (3, "L3", 3), (4, "L1", 2), (5, "L4", 2), (6, "L5", 0),
            ]
            assert rows[1][2:9] == (
                "Retain private intermediates through last use" if lang == "en" else "将私有中间结果保留至最后一次使用",
                "s0.l1.attention", "l1.q_proj.2, l1.k_proj.2", 1, 2, 0.25,
                "Recompute saves HBM" if lang == "en" else "重算减少 HBM 访存",
            )
            assert rows[4][2] == ("Resident phase replay" if lang == "en" else "片上驻留阶段回放")
            assert (rows[3][10], rows[-1][10]) == expected_effort
            assert rows[-1][11] == levels[-1][9]
            assert rows[-1][12] == levels[-1][3]
            ladder_chart, macro_chart = formula_sheet._charts
            assert ladder_chart.anchor._from.col == 13
            assert ladder_chart.anchor.to.col > ladder_chart.anchor._from.col
            assert macro_chart.anchor._from.row >= table + 8
            assert summary[f"E{table + 4}"].alignment.wrap_text is True
        finally:
            formulas.close()
            cached.close()
