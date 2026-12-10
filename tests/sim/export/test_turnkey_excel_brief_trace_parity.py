# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Exact parity across localized turnkey workbooks, agent briefs and traces."""

import json
import re
from collections import defaultdict
from dataclasses import asdict, replace
from zipfile import ZipFile

import pytest
from mindie_agent.sim import runtime_advisor
from mindie_agent.sim.cli import _main
from mindie_agent.sim.export.action_plan import build_comparison_plan
from mindie_agent.sim.export.agent_brief import (
    _compact_agent_brief_to_budget,
    _wire_bytes,
    build_agent_brief,
    export_agent_brief,
    format_executive_digest_markdown,
)
from mindie_agent.sim.export.comparison import align_before_after_operators
from mindie_agent.sim.export.kernel_catalog import classify_stream_index
from mindie_agent.sim.export.public_view import (
    BRIEF_CI_LIMIT,
    BRIEF_WIRE_LIMIT,
    diff_public_scenario_configs,
)
from mindie_agent.sim.export.trace_exporter import export_msprof_trace
from mindie_agent.sim.export.xlsx_exporter import export_bilingual_workbooks
from mindie_agent.sim.ir.total_values import Metric, Slot
from mindie_agent.sim.prediction.runtime import accel_build
from mindie_agent.sim.reporting import prepare_msprof_trace
from mindie_agent.sim.schema.export_format import BANNED_ZH_TECH_TRANSLATIONS
from mindie_agent.sim.schema.report import (
    KERNEL_STATUS_EXISTING,
    FormulaEvaluationReceipt,
    TraceScheduleEntry,
)
from mindie_agent.sim.schema.scenario import DualTrackBoundSummary, EngineeringAttributionRecord
from openpyxl import load_workbook
from test_export_visual_and_trace_truth import seal_synthetic_bundle
from test_html_json_brief2_parity import bundle as bundle

pytestmark = pytest.mark.tier0
_HAN = re.compile(r"[\u3400-\u9fff]")
_ZH_BANNERS = {
    "StepKpiReceipt", "SlaDimensionReceipt", "WorkloadDistributionSpec", "VariableLengthTaxReceipt",
    "KernelDesignCard", "CapabilityGap", "FeatureProductionViability", "AccuracyGateVerdict", "NonKernelRecordLedger",
}
_ZH_OLD_LABELS = {
    "Prefill TTFT P99 (ms)", "TPOT mean (ms)", "Cube MFU (%)", "Vector MFU (%)", "Link Util (%)",
    "TTFT P50 (ms)", "TTFT P95 (ms)", "Binding State", "UNCONSTRAINED", "tail_status",
    "step_conservation_err_ns", "Bound", "优化前 Bound", "优化后 Bound", "SubgraphRegion",
}
_TIERS = {
    "L1": {"step_span_ns": 101_000},
    "L2": {"step_span_ns": 91_000},
    "L3": {"step_span_ns": 81_000},
    "L4": {"step_span_ns": 71_000},
    "L5": {"step_span_ns": 61_000},
}


@pytest.fixture
def modeled_arms(bundle):
    before_op = replace(
        bundle.operators[0], ascend_kernel="aclnnDynamicBlockQuantV2", is_shipping_abi=True,
        kernel_status=KERNEL_STATUS_EXISTING, exposed_ns=90_000, exposed_dur_us=90, dur_ns=90_000, dur_us=90,
        l_star_ns=10_000, l_star_lean_us=10, hbm_total_bytes=512,
    )
    kpis = replace(
        bundle.kpi_receipt.value, step_span_ns=101_000, step_l_star_ns=10_000, idle_or_wait_ns=1_000,
        exposed_cube_ns=90_000, exposed_vector_ns=0, exposed_hbm_ns=0, exposed_host_bubble_ns=10_000,
    )
    before = replace(bundle, operators=(before_op,), kpi_receipt=Slot.of(kpis), deployment_mode="colocated",
                     graph_capture_mode="aclgraph_full", feature_track="shipping")
    after_op = replace(
        before_op, ascend_kernel="", implementation="TargetQuantV2", exposed_ns=20_000, exposed_dur_us=20,
        dur_ns=20_000, dur_us=20, l_star_ns=10_000, hbm_total_bytes=128,
        formula_eval=Slot.of(FormulaEvaluationReceipt(
            tier=Slot.of("L3"), engineering_cost_tier=Slot.of("medium"), sram_verified=Slot.of(True),
            ub_peak_bytes=Slot.of(256), ub_budget_bytes=Slot.of(512),
        )),
    )
    after = replace(
        before, operators=(after_op,), graph_capture_mode="full", feature_track="target", origin_receipt_sha256="b" * 64,
        kpi_receipt=Slot.of(replace(kpis, step_span_ns=24_000, exposed_cube_ns=20_000, exposed_host_bubble_ns=3_000)),
        tiered_optimization_ladder=Slot.of(_TIERS),
    )
    return before, after


def _row(sheet, label):
    return next(row for row in sheet.iter_rows(values_only=True) if row[0] == label)


def test_xlsx_bubble_and_localization(modeled_arms, tmp_path):
    before, after = map(seal_synthetic_bundle, modeled_arms)
    assert diff_public_scenario_configs(before, after) == []
    eager = replace(after, graph_capture_mode="eager")
    assert diff_public_scenario_configs(before, eager) == [("Graph Capture", "full", "eager")]
    assert diff_public_scenario_configs(before, eager, lang="zh") == [("图捕获模式", "full", "eager")]
    assert align_before_after_operators(before, after)[0].action_note == (
        "Implementation change · aclnnDynamicBlockQuantV2 -> TargetQuantV2"
    )
    assert align_before_after_operators(before, after, lang="zh")[0].action_note == (
        "实现变更 · aclnnDynamicBlockQuantV2 -> TargetQuantV2"
    )
    for candidate in (None, after):
        export_bilingual_workbooks(before, tmp_path / "turnkey.xlsx", lang="both", after_bundle=candidate)
        for lang in ("en", "zh"):
            path = tmp_path / f"turnkey_{lang}.xlsx"
            with ZipFile(path) as archive:
                strings = archive.read("xl/sharedStrings.xml").decode()
            if lang == "en":
                assert _HAN.search(strings) is None
            else:
                strings_as_values = set(re.findall(r'<t xml:space="preserve">(.*?)</t>', strings))
                assert (_ZH_OLD_LABELS | _ZH_BANNERS).isdisjoint(strings_as_values)
                assert all(term not in strings for term in BANNED_ZH_TECH_TRANSLATIONS)
                assert all(term not in strings for term in (
                    "Fully masked (0 ns exposed)", "Implementation change", "KV Cache Dtype", "Δamortized=",
                ))
                assert ("实现变更 · aclnnDynamicBlockQuantV2 -&gt; TargetQuantV2" in strings) is (candidate is not None)
            book = load_workbook(path, data_only=True)
            try:
                summary, _, _, breakdown, _, pending = book.worksheets
                assert summary["B35"].value == 0
                bubble = "exposed_host_bubble" if lang == "en" else "暴露的主机调度空档"
                error = "step_conservation_err_ns" if lang == "en" else "单步守恒误差 (ns)"
                if candidate is None:
                    assert _row(breakdown, bubble)[11] == 10_000
                    assert _row(breakdown, error)[11] == 0
                else:
                    assert _row(breakdown, bubble)[12:15] == (10_000, 3_000, 7_000)
                    assert _row(breakdown, error)[12:14] == (0, 0)
                    assert _row(breakdown, "TOTAL" if lang == "en" else "合计")[12:15] == (101_000, 24_000, 77_000)
                    for sheet in (summary, pending):
                        levels = [row[0:2] for row in sheet.iter_rows(values_only=True)
                                  if str(row[0]).startswith(tuple(f"L{i} · " for i in range(1, 6)))][:5]
                        assert [value for _, value in levels] == [v["step_span_ns"] for v in _TIERS.values()]
            finally:
                book.close()

    book = load_workbook(tmp_path / "turnkey_en.xlsx")
    try:
        breakdown = book.worksheets[3]
        for row in range(3, breakdown.max_row):
            assert breakdown.cell(row, 15).value == f"=M{row}-N{row}"
    finally:
        book.close()


def test_standalone_card_uses_physical_target(modeled_arms):
    before, _ = modeled_arms
    en, = build_comparison_plan(before, None).pending_items
    zh, = build_comparison_plan(before, None, lang="zh").pending_items
    assert "Before 0.090 ms -> L* 0.010 ms" in en.kernel_action
    assert "Δamortized=" in en.default_acceptance_slot
    assert "优化前 0.090 ms -> L* 0.010 ms" in zh.kernel_action
    assert "Δ摊薄=" in zh.default_acceptance_slot
    assert (en.status, zh.status) == ("Existing CANN/HCCL", "现成可用 (CANN/HCCL)")


def test_agent_brief_keeps_physics_in_t2(modeled_arms, tmp_path):
    before, after = modeled_arms
    opportunities = ({"opportunity_id": "ub-reuse", "kind": "mega_fusion",
                      "mega_fusion": {"region_op_ids": ["cube"], "gain_expected_ms": 0.07}},)
    attrs = tuple(
        EngineeringAttributionRecord(
            region_id=f"fusion_{i}", category="framework_integration", attributed_gain_ns=1,
            abi_query_key="target::fusion_v2", detail="a" * 120,
        )
        for i in range(12)
    )
    bounds = DualTrackBoundSummary(
        t_sim_ns=24_000, l_global_ns=8_000, l_cur_ship_ns=10_000,
        l_cur_fused_ns=10_000, u_cur_ns=24_000, u_fused_ns=23_988,
        bound_scope="global_pre_lowering", attributions=attrs,
    )
    after = replace(after, co_design_opportunities=opportunities, dual_track_bounds=Slot.of(bounds))
    plan = build_comparison_plan(before, after)
    card, = plan.pending_items
    brief = build_agent_brief(before, after, comparison_plan=plan)
    assert brief["compaction_receipt"]["tier_applied"] == "T2"
    assert brief["delivery_comparison"]["after_origin_sha256"] == "b" * 64
    action, = brief["kernel_actions"]
    assert action == {
        "card_id": card.card_id, "kernel": card.target_kernel, "category": "tune_existing_kernel",
        "tier": "L3", "engineering_cost_tier": "medium", "replaces_chain": card.replaces_chain,
        "replaces_op_ids": ["cube"], "before_model_ms": 0.09, "after_model_ms": 0.02,
        "expected_gain_ms": 0.07, "lstar_model_ms": 0.01, "eliminated_hbm_bytes": 384,
        "saved_kernel_launches": 0, "sram_residency_summary": card.sram_residency_summary,
        "feasibility": [asdict(card.feasibility[0])],
    }
    assert action["feasibility"][0]["sram_verified"] is True
    assert action["feasibility"][0]["ub_budget_bytes"] == 512
    assert brief["codesign_opportunities"][0]["mega_fusion"]["gain_expected_ms"] == 0.07
    assert brief["tiered_optimization_ladder"] == _TIERS
    assert _HAN.search(format_executive_digest_markdown(brief)) is None

    path = tmp_path / "agent_brief.json"
    export_agent_brief(brief, path, lang="zh")
    on_disk = json.loads(path.read_bytes())
    assert on_disk["kernel_actions"] == brief["kernel_actions"]
    assert on_disk["codesign_opportunities"] == brief["codesign_opportunities"]
    assert on_disk["tiered_optimization_ladder"] == _TIERS
    digest = format_executive_digest_markdown(on_disk)
    assert "执行摘要" in digest and "单步延迟" in digest and "调优现有内核" in digest
    assert not {"Executive Digest", "Step Latency", "Dual-Track Bounds", "Reproduce"} & set(
        re.findall(r"^- ([^·(]+?)\s+[·(]", digest, re.MULTILINE)
    )


def test_agent_brief_uses_wire_budget_without_dual_track_bounds():
    brief = {
        "kernel_actions": [
            {"card_id": f"card-{i}", "feasibility": [{"detail": "约束" * 170}]}
            for i in range(5)
        ],
        "generated_files": {"xlsx_en": "comparison_en.xlsx"},
        "recommended_checkpoint": {"repo_id": "example/checkpoint"},
        "comparison_decision": {"status": "evaluated"},
        "observation": {"status": "modeled"},
    }
    compact = _compact_agent_brief_to_budget(brief)
    assert BRIEF_CI_LIMIT < len(_wire_bytes(compact)) <= BRIEF_WIRE_LIMIT
    assert compact == {**brief, "compaction_receipt": {"tier_applied": "T2", "omitted_counts": {}}}
    assert _compact_agent_brief_to_budget(compact) == compact


def test_doctor_json_recognizes_verified_native_host(monkeypatch, capsys):
    monkeypatch.setattr(runtime_advisor, "usable_cpu_count", lambda: 256)
    monkeypatch.setattr(runtime_advisor, "probe_memory_gib", lambda: (1966.08, 1966.08))
    monkeypatch.setattr(runtime_advisor, "_compiler_identity", lambda: (True, "gcc", None))
    monkeypatch.setattr(accel_build, "build_accel", lambda **_: {
        "ok": True, "library_ready": True, "cache_path": "accel.so",
    })
    monkeypatch.setattr(runtime_advisor, "_probe_native_step", lambda *_: True)
    assert _main(["doctor", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)["payload"]
    host, guidance = payload["runtime_environment"], payload["agent_offload_guidance"]
    assert host["native_step_verified"] and host["library_ready"] and host["c11_accel_available"]
    assert host["execution_backend"] == runtime_advisor.BACKEND_C11
    assert (guidance["offload_recommended"], guidance["severity"], guidance["reasons"]) == (False, "ok", [])


def test_trace_exact_target_intervals_and_service_lanes(bundle, tmp_path):
    main, vector, dma, collective = bundle.operators
    main = replace(main, stream="main", start_ns=1_000, end_ns=2_001, exposed_ns=1_001, host_submit_ns=200,
                   descriptor_issue_ns=1_000)
    next_main = replace(main, op_id="second", occurrence=replace(main.occurrence, op_id="second"), start_ns=2_001,
                        end_ns=3_001, exposed_ns=1_000, host_submit_ns=0, descriptor_issue_ns=0)
    vector = replace(vector, stream="gdn_proj_aux", stream_index=classify_stream_index("gdn_proj_aux", "gdn", "proj"),
                     start_ns=1_500, end_ns=2_600, vec_mfu_pct=Metric.present(37), exposed_ns=0)
    shared = replace(vector, op_id="l0.shared.down", occurrence=replace(vector.occurrence, op_id="shared.down"),
                     stream="shared.0", stream_index=classify_stream_index("shared.0", "matmul", "l0.shared.down"))
    dma = replace(dma, h2d_bytes=1024, start_ns=3_001, end_ns=4_001, exposed_ns=1_000)
    aicpu = replace(dma, op_id="service", occurrence=replace(dma.occurrence, op_id="service"), h2d_bytes=0,
                    core_type="AICPU", start_ns=4_001, end_ns=5_001)
    collective = replace(collective, ascend_kernel="HcclAllreduce", core_type="AICPU", task_type="HCCL",
                         start_ns=5_001, end_ns=6_001, exposed_ns=1_000, occurrence=replace(collective.occurrence, rank=Slot.of(2)))
    kpis = replace(bundle.kpi_receipt.value, step_span_ns=6_001, step_l_star_ns=2_000, idle_or_wait_ns=200,
                   exposed_cube_ns=2_001, exposed_vector_ns=0, exposed_hbm_ns=1_000, exposed_comm_ns=1_000,
                   exposed_aicpu_ns=1_000, exposed_host_bubble_ns=800)
    target = replace(bundle, feature_track="target", graph_capture_mode="eager", kpi_receipt=Slot.of(kpis),
                     operators=(main, next_main, vector, shared, dma, aicpu, collective), total_target_layers=1)
    path = tmp_path / "trace_view.json"
    export_msprof_trace(prepare_msprof_trace(seal_synthetic_bundle(target)), path)
    events = json.loads(path.read_bytes())
    meta = events[0]["args"]
    assert meta["exposed_host_bubble_ns"] == 800
    bubble, = [event for event in events if event["name"] == "exposed_host_bubble"]
    assert (bubble["ts"], bubble["dur"], bubble["args"]["time_basis"]) == (0.2, 0.8, "sealed")
    assert any(event["args"].get("host_submit_ns") == 200 for event in events if event.get("cat") == "Runtime")
    assert sum(event["args"].get("critical_path_exposure_ns", 0) for event in events) + (
        meta["idle_or_wait_ns"] + meta["exposed_host_bubble_ns"]
    ) == meta["step_span_ns"]
    hccl, = [event for event in events if event.get("cat") == "Communication"]
    assert (hccl["pid"], hccl["tid"], hccl["dur"]) == (320, 0, 1)
    assert any(event["name"] == "Communication" and event["dur"] == 1 for event in events)
    assert [event["ts"] for event in events if event["name"] == "Free" and event["pid"] == 130] == [0, 5.001]
    assert max(event["args"]["Vector_Util_Pct"] for event in events if event["name"] == "Vector_Util_Pct") == 37
    assert {classify_stream_index(stream, "", "") for stream in (
        "shared.0", "gdn_proj_aux", "mhc_aux", "ep_alltoall_comm_stream", "offload",
    )} == {1, 3, 4, 5, 6}
    stream_zero = defaultdict(list)
    for event in events:
        if event.get("cat") == "Kernel" and event["args"]["Stream Id"] == 0:
            stream_zero[event["pid"], event["tid"]].append((event["ts"], event["ts"] + event["dur"]))
    assert dict(stream_zero) == {(110, 0): [(1, 2.001), (2.001, 3.001)]}
    assert [(event["args"]["Die"], event["ts"], event["dur"]) for event in events if event.get("cat") == "MSTX_Layer"] == [
        (0, 1, 4.001), (2, 5.001, 1),
    ]


def test_folded_trace_retains_distinct_die_timestamps(bundle, tmp_path):
    op = replace(bundle.operators[0], archetype_id="gdn", repeat_count=2)
    other = replace(op, occurrence=replace(op.occurrence, rank=Slot.of(1)))
    target = replace(
        bundle, operators=(op, other),
        full_trace_schedule=(TraceScheduleEntry("gdn", "target", "Layer 0", Slot.of(0)),
                             TraceScheduleEntry("gdn", "target", "Layer 1", Slot.of(1))),
        per_layer_timings={
            ("target", 0): {"trace_sites": {(0, 0, 0, op.op_id): (0, 1000, 1000, 1000, 0)}, "span_us": 1},
            ("target", 1): {"trace_sites": {(0, 0, 1, op.op_id): (1001, 2001, 1000, 1000, 0)}, "span_us": 1},
        },
    )
    path = tmp_path / "trace_view.json"
    export_msprof_trace(prepare_msprof_trace(seal_synthetic_bundle(target)), path)
    events = json.loads(path.read_bytes())
    assert [(event["pid"], event["ts"], event["dur"]) for event in events if event.get("cat") == "Kernel"] == [
        (110, 0, 1), (210, 1.001, 1),
    ]
