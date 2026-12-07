# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Sealed export parity, wire limits, and matrix arm feasibility."""
from __future__ import annotations

import json
import re
from dataclasses import replace
from hashlib import sha256
from html import escape
from pathlib import Path

import pytest
from mindie_agent.contracts.abi_invocation import AbiInvocationSpec
from mindie_agent.sim.export.agent_brief import (
    build_agent_brief_v2,
    encode_agent_brief,
    export_agent_brief,
)
from mindie_agent.sim.export.html_report import _escape_script_json, export_html_workbench
from mindie_agent.sim.export.matrix_projection import enumerate_parallel_arms
from mindie_agent.sim.export.public_view import ExportContractError, project_agent_brief_mapping
from mindie_agent.sim.ir.ceiling_ir import FiveLevelLadderMetrics
from mindie_agent.sim.ir.pipeline_schedule import KernelDesignCard, KernelMicroarchTelemetry
from mindie_agent.sim.ir.sla_ramp import SlaRampPoint, SlaRampSeries
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot, scalar_present
from mindie_agent.sim.ir.workload_distribution import (
    SessionTurnTemplate,
    WorkloadDistributionSpec,
    WorkloadQuantileBucket,
)
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.export_format import BANNED_ZH_TECH_TRANSLATIONS, ns_to_ms_exact
from mindie_agent.sim.schema.json_wire import json_payload
from mindie_agent.sim.schema.memory import MemoryCalculatorLedger, StageBudgetRow
from mindie_agent.sim.schema.report import (
    ExportBundle,
    InfeasibleDiagnosticReceipt,
    OperatorExportRow,
    SlaDimensionReceipt,
    StepKpiReceipt,
)
from mindie_agent.sim.schema.step import OpOccurrence

pytestmark = pytest.mark.tier0


def _operator(op_id: str, *, flops: int, vector_ops: int, hbm_bytes: int) -> OperatorExportRow:
    return OperatorExportRow(
        ordinal=0, occurrence=OpOccurrence(0, 0, Slot.of(0), op_id), op_id=op_id, layer=Slot.of(0), layer_label="0",
        submodule="attention", family="matmul", recipe="fixture", implementation="fixture", stream="compute",
        stream_index=0, task_type="kernel", shape=(16, 16), dtype="bf16", predecessors=(),
        start_us=0, end_us=1, dur_us=1, flops=flops, vector_ops=vector_ops, hbm_read_bytes=hbm_bytes,
        hbm_write_bytes=0, hbm_total_bytes=hbm_bytes, mte2_bytes=0, mte3_bytes=0, fixpipe_bytes=0,
        link_bytes=0, l2_hit_pct=0, dominant_bound="cube" if flops else "vector", l_star_lean_us=1,
        gap_us=0, gap_ratio=Metric.unobserved(), gap_radar_rank=0, roofline_efficiency=Metric.unobserved(), absorbed_source_ops=(),
        dur_ns=1000, exposed_ns=1000, l_star_ns=1000,
        microarch=EMPTY_SLOT if (raw_microarch := KernelMicroarchTelemetry(arithmetic_intensity=4, achieved_tflops=1)) is None else Slot.of(raw_microarch),
    )


@pytest.fixture
def bundle() -> ExportBundle:
    kpis = StepKpiReceipt(
        step_span_ns=1_234_567, idle_or_wait_ns=34_567, step_l_star_ns=1_000_000,
        step_conservation_err_ns=0, waterfall_residual_ns=Metric.unobserved(), allocated_dies=2, used_dies=2,
        exposed_cube_ns=900_000, exposed_vector_ns=100_000, exposed_hbm_ns=200_000,
        exposed_comm_ns=0, exposed_aicpu_ns=0, exposed_host_bubble_ns=0,
        tpot_tail_ctx_ms=Metric.present(1.234567), goodput_tps_per_allocated_die=Metric.present(42.125), b_active_per_dp=Metric.present(4),
        cube_mfu_pct=Metric.present(32.123456789012345), vec_mfu_pct=Metric.present(4.0), hbm_mbu_pct=Metric.present(26.0), step_latency_ms=Metric.present(2.25),
    )
    memory = MemoryCalculatorLedger(
        model_name="dense", hardware_sku="A3", phase="decode", weight_quant="bf16", cache_dtype="bf16",
        engram_host_offload=False, dp=1, tp=2, ep=1, pp=1, dcp=1, pcp=1, local_tp=1, shared_tp=1,
        total_dies=2, seq_len=32, concurrency=4, block_size=16, spec_tokens=0, local_cache_tokens=32,
        die_hbm_capacity_bytes=20, gpu_memory_utilization=1, usable_hbm_bytes=20, weight_rows=(), cache_rows=(),
        stage_budgets=(StageBudgetRow(0, 1, 4, 1, 1, 0, 2, 1, 1, 10, 20, 10, True),),
        max_stage_hbm_bytes=10, max_stage_host_offload_bytes=0, fits_hbm=True,
        sim_memory_weight_bytes_by_stage=(6,), sim_memory_cache_bytes_by_stage=(2,),
    )
    return ExportBundle(
        schema="mindie-sim.export-bundle/3", model_name="dense", hardware_sku="A3", phase="decode",
        scope="model", graph_id="parity", tokens_per_seq=1, context_tokens=32, sequences=4,
        step_span_us=99, operator_sum_us=4, step_l_star_lean_us=98, step_certificate_valid=True,
        step_tight_resources=(), throughput_tokens_per_s=9, throughput_per_die_tokens_per_s=8,
        network_cube_mfu=0, network_vec_mfu=0, network_mbu=0, network_link_util=0,
        network_roofline_efficiency=0, exposed_breakdown_us={}, bottleneck_mix={}, hardware_peaks={},
        operators=(
            _operator("cube", flops=4, vector_ops=0, hbm_bytes=1),
            _operator("vector", flops=0, vector_ops=4, hbm_bytes=1),
            _operator("zero-flops", flops=0, vector_ops=0, hbm_bytes=1),
            _operator("zero-bytes", flops=4, vector_ops=0, hbm_bytes=0),
        ),
        pipelines=(), gap_radar=(), memory_ledger=memory, stack_label="Neutral Stack",
        kpi_receipt=EMPTY_SLOT if kpis is None else Slot.of(kpis), origin_receipt_sha256="a" * 64,
        repro_argv=Slot.of(("mindie-sim", "report")), repro_cmd="mindie-sim report", repro_status="runnable",
    )


@pytest.mark.parametrize("lang", ("en", "zh"))
def test_offline_workbench_and_brief_project_the_same_receipt(bundle: ExportBundle, tmp_path: Path, lang: str) -> None:
    bundle = replace(bundle, model_name="<script> & https://example.invalid/attack 预填充")
    html = export_html_workbench(bundle, tmp_path / "report.html", lang=lang).read_text(encoding="utf-8")
    manifest = sha256(b"data manifest").hexdigest()
    brief = build_agent_brief_v2(bundle, run_id="parity", data_manifest_sha256=manifest)
    exported = json.loads(export_agent_brief(brief, tmp_path / "brief.json").read_bytes())
    assert exported["kpis"] == json_payload(bundle.kpi_receipt.value)
    assert exported["data_manifest_sha256"] == manifest
    assert exported["schema"] == "mindie-sim.agent-brief/2"
    assert exported["repro_cmd_sha256"] == sha256(bundle.repro_cmd.encode()).hexdigest()
    assert len(encode_agent_brief(brief)) <= 4607
    assert "MLA Prolog" not in str(brief) and "Routed MoE" not in str(brief)
    assert f'<html lang="{lang}">' in html
    assert "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:;" in html
    assert not re.search(r'<script\s+[^>]*\bsrc\s*=|<link\s|https?://', html, re.IGNORECASE)
    assert "&lt;script&gt; &amp;" in html and "Neutral Stack" in html
    assert all(term not in html for term in BANNED_ZH_TECH_TRANSLATIONS)
    assert len(re.findall(r"<circle\b", html)) == 1
    assert all(term in html for term in ("not_applicable_log_roofline", "Vector-only", "Zero FLOPs", "Zero HBM bytes"))
    assert html.count("data-kpi=") == 6
    assert f"<strong>{ns_to_ms_exact(exported['kpis']['step_span_ns'])}</strong>" in html
    assert "<strong>32.1235</strong>" in html and "32.123456789012345" not in html
    payload = json.loads(re.search(r'id="workbench-data">(.*?)</script>', html).group(1))
    assert payload["step_conservation_err_ns"] == exported["kpis"]["step_conservation_err_ns"] == 0
    assert payload["walls"]["b_active_per_dp"] == exported["walls"]["b_active_per_dp"]
    for term in ("Prefill", "Decode", "TTFT", "TPOT", "MFU", "MBU", "HBM", "Cube", "Vector", "ACLGraph"):
        assert payload["labels"][lang][term.lower()] == term


def test_script_json_escapes_script_end_and_unicode_separators() -> None:
    assert _escape_script_json("</script>&\u2028\u2029") == r"\u003c/script\u003e\u0026\u2028\u2029"


def test_roofline_drawer_projects_abi_design_and_pmu(bundle: ExportBundle, tmp_path: Path) -> None:
    abi = AbiInvocationSpec("builder.mm", "aclnnMatmul", "cann_aclnn", "matmul", "modeled_sim", "complete", (), (), ())
    card = KernelDesignCard("matmul", abi.symbol, "tile_rebalance", 1.0, 0.5, 0.5, 256, "AscendC", "verified_bound", "Tune tiling")
    op = replace(bundle.operators[0], abi_invocation=EMPTY_SLOT if abi is None else Slot.of(abi), sim_aic_mac_ratio=Metric.present(0.5), obs_msprof_pmu=Metric.present({"aic_mac_ratio": 0.25}))
    report = replace(bundle, operators=(op,), kernel_design_cards=(card,))
    html = export_html_workbench(report, tmp_path / "drawer.html").read_text(encoding="utf-8")
    assert '<a href="#op-0" data-op="0"' in html and '<details><summary>' in html
    assert escape(abi.render_call_signature()) in html and abi.signature_digest() in html
    assert "Tune tiling" in html and "mindie profiler repro-op --abi-id builder.mm" in html
    assert all(label in html for label in ("simulated_model", "observed_msprof", "sim_aic_mac_ratio", "0.25"))


def test_denoise_step_has_its_own_tile(bundle: ExportBundle, tmp_path: Path) -> None:
    denoise = replace(bundle, phase="denoise_step")
    html = export_html_workbench(denoise, tmp_path / "denoise.html").read_text(encoding="utf-8")
    assert 'data-state="denoise_step"' in html
    assert 'data-kpi="step_latency_ms"><span>Step Latency</span><strong>2.25</strong>' in html
    assert 'data-kpi="tpot_tail_ctx_ms"' not in html and 'data-kpi="ttft_p99_ms"' not in html
    assert build_agent_brief_v2(denoise)["scenario"]["phase"] == "denoise_step"


def test_workbench_charts_and_uncertainty_states(bundle: ExportBundle, tmp_path: Path) -> None:
    points = (
        SlaRampPoint(1, 800_000, scalar_present(0.7), scalar_present(0.8), 30, 8, True, True, "cube"),
        SlaRampPoint(2, 1_500_000, scalar_present(1.2), scalar_present(1.5), 40, 10, False, True, "cube"),
        SlaRampPoint(5, 900_000, scalar_present(0.8), scalar_present(0.9), 42, 12, True, True, "hbm"),
    )
    ramp = SlaRampSeries("decode", "tpot_ms", 1.0, points, 1, 5, 6, 5, False, ((3, 4),))
    ladder = FiveLevelLadderMetrics(
        40, 40, 60, 80, 100, 100, 20, 20, 20, 20, 25.0, 20, "model", 100, 80, 100, 80, 20,
    )
    dim = SlaDimensionReceipt(
        "tpot_ms", 0.99, "context", "device_commit", "step_latency", Slot.of(1.0), Metric.unobserved(), "UNRESOLVED",
        8, 8.0, Metric.unobserved(), "unresolved_tail", "fixture",
    )
    workload = WorkloadDistributionSpec(
        workload_mode="ideal_fixed", buckets=(WorkloadQuantileBucket("fixed", 1, (SessionTurnTemplate(0, 32, 1),)),),
        joint_dependence_model="degenerate", badge="IDEAL_FIXED_UPPER_BOUND",
    )
    chart_case = replace(
        bundle, five_level_ladder=EMPTY_SLOT if ladder is None else Slot.of(ladder), sla_ramp=EMPTY_SLOT if ramp is None else Slot.of(ramp), workload_distribution=EMPTY_SLOT if workload is None else Slot.of(workload),
        kpi_receipt=Slot.of(replace(bundle.kpi_receipt.value, sla_dimensions=(dim,), sla_verdict="UNRESOLVED", tail_status="unresolved_tail")),
        operators=tuple(replace(op, archetype_id="dense", subgraph_region="attention", stream_index=index % 2)
                        for index, op in enumerate(bundle.operators)),
    )
    html = export_html_workbench(chart_case, tmp_path / "charts.html").read_text(encoding="utf-8")
    assert html.count("<svg ") == 6
    assert "Waterfall delta: 20 ns" in html and "Single-Archetype Representative · dense" in html
    assert "b_goodput_opt=5" in html and "b_sla_max=5" in html and "Unresolved 3–4" in html
    assert 'fill="#f28b8b"' in html and 'data-state="unresolved_tail"' in html
    assert "[IDEAL_FIXED_UPPER_BOUND]" in html and "Stage 0" in html
    assert build_agent_brief_v2(chart_case)["domain_outcome"] == "partial"
    single_point = replace(chart_case, sla_ramp=EMPTY_SLOT if (raw_sla_ramp := replace(ramp, points=points[:1])) is None else Slot.of(raw_sla_ramp))
    single_html = export_html_workbench(single_point, tmp_path / "single.html").read_text(encoding="utf-8")
    assert 'data-state="single_point_ramp"' in single_html and single_html.count("<svg ") == 5


def test_stripped_receipts_and_old_brief_schema_fail_closed(bundle: ExportBundle, tmp_path: Path) -> None:
    object.__delattr__(bundle.kpi_receipt.value_or(None), "step_span_ns")
    output = tmp_path / "invalid.html"
    with pytest.raises(ExportContractError, match="EXPORT_STEP_KPI_RECEIPT_REQUIRED"):
        export_html_workbench(bundle, output)
    assert not output.exists()
    with pytest.raises(ExportContractError, match="EXPORT_STEP_KPI_RECEIPT_REQUIRED"):
        build_agent_brief_v2(bundle)
    with pytest.raises(ExportContractError, match="AGENT_BRIEF_SCHEMA_REQUIRED"):
        project_agent_brief_mapping({"schema": "mindie-sim.agent-brief/1"})


@pytest.mark.parametrize("size,tier", ((4607, "T1"), (4608, "T5"), (8191, "T5"), (8192, None)))
def test_brief_exact_utf8_budget(bundle: ExportBundle, size: int, tier: str | None) -> None:
    overhead = len(encode_agent_brief(build_agent_brief_v2(bundle, run_id="x"))) - 1
    count, remainder = divmod(size - overhead, len("测".encode()))
    run_id = "测" * count + "x" * remainder
    if tier is None:
        with pytest.raises(ExportContractError, match="AGENT_BRIEF_REQUIRED_FIELDS_EXCEED_BUDGET"):
            build_agent_brief_v2(bundle, run_id=run_id)
    else:
        brief = build_agent_brief_v2(bundle, run_id=run_id)
        assert len(encode_agent_brief(brief)) == size
        assert brief["compaction_receipt"]["tier_applied"] == tier
        assert brief["run_id"] == run_id


def test_infeasible_variant_has_only_diagnostic_metrics(bundle: ExportBundle, tmp_path: Path) -> None:
    case = replace(bundle, infeasible_receipt=Slot.of(InfeasibleDiagnosticReceipt("insufficient_hbm", (1, 2), 100, 64, 4, "rerun --dies 4")))
    brief = build_agent_brief_v2(case)
    assert brief["domain_outcome"] == brief["status"] == "infeasible"
    assert brief["kpis"] is None and brief["top_bottlenecks"] == []
    assert brief["unavailable_reason"] == "pre_eval_infeasible"
    assert brief["infeasible_receipt"]["tried_dies"] == [1, 2]
    html = export_html_workbench(case, tmp_path / "infeasible.html").read_text(encoding="utf-8")
    assert "min_feasible_dies" in html and "rerun --dies 4" in html
    assert "data-kpi=" not in html


def test_qwen_gqa_dcp_requires_tp_kv_replication() -> None:
    model = compose_case("qwen3-32b", "A3").model
    arms, skipped = enumerate_parallel_arms(model, "A3")
    assert model.num_kv_heads == 8 and arms
    assert all(arm.dcp == 1 or arm.tp > model.num_kv_heads for arm in arms)
    assert {"arm_id": "pcp2_dcp2_tp4", "reason": "dcp_model_or_topology"} in skipped


def test_deepseek_local_tp_requires_dp_groups() -> None:
    model = compose_case("deepseek-v3.2", "A3").model
    arms, skipped = enumerate_parallel_arms(model, "A3")
    assert any(arm.dp == 1 and arm.tp == 8 and arm.ep == 8 for arm in arms)
    assert all(arm.arm_id != "local_tp8_sh8" for arm in arms)
    assert {"arm_id": "local_tp8_sh8", "reason": "local_tp_width_not_divisor_of_dp:8!|1"} in skipped


def test_deepseek_two_layer_prefix_has_no_moe_arms() -> None:
    model = compose_case("deepseek-v3.2", "A3").model
    assert any(plan.ffn == "moe" for plan in model.layer_plans[2:])
    arms, _ = enumerate_parallel_arms(model, "A3", layers=2)
    assert arms and all(arm.ep == 1 for arm in arms)
