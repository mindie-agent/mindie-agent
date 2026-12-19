# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Real-Engine Agent E2E loop (serve.sh -> explain -> compare), analyze bounds, and counterexamples."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
from mindie_agent import sim
from mindie_agent.sim.agent import (
    CounterfactualAdmissionError,
    ServicePrediction,
    StepPrediction,
    analyze,
    compare,
    explain,
    intervene,
    predict,
    reconcile,
    sweep,
)
from mindie_agent.sim.agent.api import (
    _published_plan,
    predict_comparison_baseline,
    predict_service_summary,
    predict_step_summary,
    summarize_prediction,
)
from mindie_agent.sim.agent.compare import FrontendCounterfactualEvaluator
from mindie_agent.sim.ir.comparison import CounterfactualAdmissionTier
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.spec import (
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    RuntimeEnv,
    SimulationSpec,
    WorkloadSpec,
    from_launch,
)

pytestmark = pytest.mark.tier0

_REAL_CSV = (
    Path(__file__).resolve().parents[1]
    / "reconciliation"
    / "fixtures"
    / "real_pf_prefill_only.csv"
)


def _qwen_spec(
    *,
    tp: int = 2,
    layers: int = 1,
    role: str = "colocated",
    capture: str = "full",
) -> SimulationSpec:
    return SimulationSpec(
        model="qwen3-32b",
        hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=tp),
        parallel=ParallelSpec(tp=tp),
        opt=OptimizationSpec(quant="bf16", graph_capture="eager" if capture == "eager" else "full"),
        env=RuntimeEnv(stack="vllm-ascend"),
        workload=WorkloadSpec(
            prompt_tokens=128,
            output_tokens=32,
            concurrency=2,
            role="pd_prefill" if role == "pd_prefill" else "pd_decode" if role == "pd_decode" else "colocated",
        ),
        expert=ExpertOverrides(layers=layers),
        admission_tier="structural_probe",
    )


def test_package_explain_forwards_opportunity_options_through_compiled_input() -> None:
    from inspect import signature

    from mindie_agent.sim.agent.api import explain as explain_step

    public = signature(sim.explain)
    assert tuple(public.parameters) == tuple(signature(explain_step).parameters)
    assert public.parameters["max_opportunity_trials"].default == signature(explain_step).parameters[
        "max_opportunity_trials"
    ].default
    scenario = resolve_scenario(_qwen_spec(), enforce_production_admission=False)
    step = resolve_step(scenario, DecodeRequest(bs=2, ctx=128))
    compiled = sim.compile_step(step)
    report = sim.explain(compiled, include_opportunities=True, max_opportunity_trials=1, jobs=1)
    assert report.physics_profile is not None
    assert report.physics_profile.modeling_report is not None
    assert report.prediction.span_ns == sim.predict(compiled).span_ns
    full = analyze(report.prediction, modeling_report=report.physics_profile.modeling_report)
    summary = summarize_prediction(report.prediction.summary())
    assert summary.modeling_report is None and summary.explain_map is None
    assert summary.top_bottlenecks == full.top_bottlenecks
    assert summary.summary_text == full.summary_text


def test_package_study_remains_callable_after_submodule_import() -> None:
    from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
    from mindie_agent.sim.resolve.deployment import resolve_deployment
    from mindie_agent.sim.study import study

    case = resolve_deployment(resolve_scenario(_qwen_spec(tp=1), enforce_production_admission=False)).as_case()
    assert callable(sim.study) and callable(study)
    result = sim.study(
        [{"id": "dense", "case": case}], [{"id": "decode", "phase": "decode", "tokens": 1, "context": 128}],
        level="graph", admission_mode=SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE,
    )
    candidates = result["candidates"]
    assert isinstance(candidates, list) and len(candidates) == 1
    assert isinstance(candidates[0], dict) and candidates[0]["status"] == "modeled"


def test_real_serve_sh_three_step_from_launch_explain_compare() -> None:
    """Real serve.sh 3-step loop: from_launch -> explain (1-screen + causal) -> compare (real Engine)."""
    serve_cmd = (
        "HCCL_OP_EXPANSION_MODE=CCU_SCHED "
        "vllm serve qwen3-32b "
        "--tensor-parallel-size 2 "
        "--max-model-len 8192 "
        "--max-num-seqs 16 "
        "--gpu-memory-utilization 0.90 "
        "--unknown-serve-flag 42"
    )
    spec, receipt = from_launch(
        serve_cmd,
        hardware="Ascend950DT_9582",
        admission_tier="structural_probe",
    )
    assert any(u.flag == "--unknown-serve-flag" for u in receipt.unconsumed_flags)

    # Keep fast 1-layer slice for unit-test latency while preserving real serve.sh config.
    slim_spec = spec.with_expert(layers=1)
    scen = resolve_scenario(slim_spec, enforce_production_admission=False)
    step = resolve_step(scen, DecodeRequest(bs=2, ctx=128))

    # Step 2: explain -> 1-screen text with SKU calibration badge & bidirectional map.
    exp = explain(step, spec_field="parallel.tp", fmt="text")
    assert exp.prediction.span_ns > 0
    assert exp.prediction.physical_plan is not None
    assert exp.forward_impact is not None
    lines = exp.rendered.splitlines()
    assert len(lines) <= 24
    assert "SKU:Ascend950DT_9582" in lines[0]

    # Step 3: compare -> real 3-layer counterfactuals with dedup, pruning, and conservation.
    arm_noop = intervene.config("noop_same_tp", {"parallel.tp": 2})
    arm_eager = intervene.config("switch_eager", {"opt.graph_capture": "eager"})
    arm_graph_tiny = intervene.graph(
        "tiny_norm_fuse",
        scope=("norm1",),
        changes={"fuse_hbm_traffic": True},
        preconditions=("capture=full",),
    )
    arm_phys_ffn = intervene.physical(
        "ffn_hbm_half",
        scope=("gate_up", "down"),
        changes={"hbm_scale": 0.5, "compute_scale": 0.5},
        preconditions=("custom_ascendc_gemm",),
    )
    arm_phys_attn = intervene.physical(
        "attn_hbm_half",
        scope=("qkv", "o_proj"),
        changes={"hbm_scale": 0.5, "compute_scale": 0.5},
        preconditions=("custom_attn_proj",),
    )
    arm_comb = intervene.combine("ffn_plus_attn", (arm_phys_ffn, arm_phys_attn))

    comp = compare(
        exp.prediction,
        target_reduction_pct=15,
        interventions=(arm_noop, arm_eager, arm_graph_tiny, arm_phys_ffn, arm_phys_attn, arm_comb),
    )
    by_id = {arm.arm_id: arm for arm in comp.counterfactual_arms}

    # 100% deduplication by realized_execution_sha256 for no-op config arm.
    assert by_id["noop_same_tp"].status == "deduplicated"
    assert by_id["noop_same_tp"].equivalent_to_arm_id == "baseline"
    assert by_id["noop_same_tp"].gain is not None
    assert by_id["noop_same_tp"].gain.independent_delta_ns is None

    # Tiny norm scope exceeds L_cond at 15% target -> conditionally_pruned, never hard_pruned!
    tiny = by_id["tiny_norm_fuse"]
    assert tiny.status == "conditionally_pruned"
    assert tiny.pruning_kind == "conditional_schedule_bound"
    assert tiny.gain is not None and tiny.gain.independent_delta_ns is None
    assert tiny.admission_tier == "counterfactual_hypothesis"

    # At 65% target, L_hard > T* -> real hard_pruned by decision.retained_bound!
    hard_comp = compare(exp.prediction, target_reduction_pct=65, interventions=(arm_graph_tiny,))
    hard_tiny = hard_comp.counterfactual_arms[0]
    assert hard_tiny.status == "hard_pruned"
    assert hard_tiny.pruning_kind == "hard_physical_bound"
    assert hard_tiny.gain is not None and hard_tiny.gain.independent_delta_ns is None

    # Real physical arms & combined arm preserve Delta_{A+B} == Delta_A + Delta_{B|A} unconditionally.
    rec_ffn = by_id["ffn_hbm_half"]
    rec_comb = by_id["ffn_plus_attn"]
    assert rec_ffn.status == "evaluated"
    assert rec_comb.status == "evaluated"
    assert rec_ffn.admission_tier == "counterfactual_hypothesis"
    assert rec_comb.admission_tier == "counterfactual_hypothesis"
    assert rec_comb.gain is not None
    assert rec_comb.gain.combined_delta_ns is not None
    assert rec_comb.gain.independent_delta_ns is not None
    assert rec_comb.gain.conditional_incremental_delta_ns is not None
    assert rec_comb.gain.combined_delta_ns == (
        rec_comb.gain.independent_delta_ns + rec_comb.gain.conditional_incremental_delta_ns
    )
    assert rec_comb.unverified_assumptions
    assert rec_comb.minimal_npu_experiment is not None


def test_predict_step_and_service_modes_and_analyze_real_decision_bounds() -> None:
    """predict(step/service) across colocated/pd_prefill/pd_decode and analyze() real modeling/decision bounds."""
    coloc_spec = _qwen_spec(tp=2, layers=1, role="colocated")
    step_pred = predict(coloc_spec, request=DecodeRequest(bs=2, ctx=128), mode="step")
    assert isinstance(step_pred, StepPrediction)
    assert step_pred.span_ns > 0

    svc_coloc = predict(coloc_spec, mode="service")
    assert isinstance(svc_coloc, ServicePrediction)
    assert svc_coloc.deployment_mode == "colocated"
    assert svc_coloc.ttft_ms is not None and svc_coloc.ttft_ms > 0
    assert svc_coloc.tpot_ms is not None and svc_coloc.tpot_ms > 0
    assert svc_coloc.prefill_step is not None and svc_coloc.decode_step is not None

    svc_p = predict(_qwen_spec(tp=2, layers=1, role="pd_prefill"), mode="service")
    assert svc_p.deployment_mode == "pd_prefill"
    assert svc_p.ttft_ms is not None and svc_p.tpot_ms is None
    assert svc_p.prefill_step is not None and svc_p.decode_step is None

    svc_d = predict(_qwen_spec(tp=2, layers=1, role="pd_decode"), mode="service")
    assert svc_d.deployment_mode == "pd_decode"
    assert svc_d.ttft_ms is None and svc_d.tpot_ms is not None
    assert svc_d.prefill_step is None and svc_d.decode_step is not None

    # analyze() wires real modeling/decision.py attribution + hard/conditional lower bounds.
    report = analyze(step_pred, target_reduction_pct=15)
    assert report.modeling_report is not None
    assert report.modeling_report.t_sim_ns == step_pred.span_ns
    assert report.hard_lower_bound_ns is not None
    assert report.conditional_lower_bound_ns is not None
    assert 0 < report.hard_lower_bound_ns <= report.conditional_lower_bound_ns <= step_pred.span_ns
    assert len(report.region_decisions) >= 2
    assert all(dec.baseline_ns == step_pred.span_ns for dec in report.region_decisions)


@pytest.mark.parametrize("role", ["colocated", "pd_prefill", "pd_decode", "pd_disaggregated"])
def test_service_summary_preserves_both_phase_metrics(role: str) -> None:
    spec = _qwen_spec(role=role)
    if role == "pd_disaggregated":
        spec = replace(spec, workload=replace(spec.workload, role="pd_disaggregated"))
    full = predict(spec, mode="service")
    summary = predict_service_summary(spec, kv_pool_num_blocks=None)
    assert full.deployment_mode == role
    assert summary == replace(
        full,
        prefill_step=full.prefill_step.summary() if full.prefill_step else None,
        decode_step=full.decode_step.summary() if full.decode_step else None,
    )
    phases = tuple(phase for phase in (full.prefill_step, full.decode_step) if phase is not None)
    assert (full.prefill_step is None) == (role == "pd_decode")
    assert (full.decode_step is None) == (role == "pd_prefill")
    assert all(phase.explain_map is not None and phase.compared_step is not None for phase in phases)


def test_single_execution_analysis_and_summary_match_full_prediction() -> None:
    spec = _qwen_spec(tp=2, layers=2)
    request = DecodeRequest(bs=2, ctx=128)
    step = resolve_step(resolve_scenario(spec, enforce_production_admission=False), request)
    full = predict(step, mode="step")
    direct = analyze(step)
    assert direct.prediction.summary() == full.summary()
    assert direct.prediction.evaluated_origin is not None
    assert direct.modeling_report is not None
    assert direct.modeling_report.origin_receipt_sha256 == direct.prediction.evaluated_origin.receipt_sha256
    assert direct.modeling_report == analyze(full).modeling_report
    assert predict_step_summary(spec, request=request, kv_pool_num_blocks=None) == full.summary()

    evaluator = FrontendCounterfactualEvaluator(target_ns=full.span_ns)
    switch = intervene.config("switch_eager", {"opt.graph_capture": "eager"})
    compare(full, interventions=(switch,), evaluator=evaluator)
    assert evaluator.prepare_calls == ["switch_eager"]
    assert not evaluator._base_cache
    plan = intervene.physical("norm", scope=("norm1",), changes={"hbm_scale": 0.5})
    compare(full, interventions=(plan,), evaluator=evaluator)
    assert len(evaluator._base_cache) == 1


def test_comparison_reuses_only_a_matching_plan_and_preserves_decisions() -> None:
    spec = _qwen_spec()
    request = DecodeRequest(bs=2, ctx=128)
    step = resolve_step(resolve_scenario(spec, enforce_production_admission=False), request)
    full = predict(step)
    published = _published_plan(full, None).value
    assert published.physical_plan is full.physical_plan
    blocks = published.physical_plan.execution_envelope.value.capacity_state.kv_pool_blocks
    assert not _published_plan(full, blocks + 1).present
    assert not _published_plan(replace(full, resolved_digest="stale"), None).present
    summary = predict_comparison_baseline(spec, request=request, kv_pool_num_blocks=None)
    assert summary.summary() == full.summary()
    assert summary.compared_step == full.compared_step
    assert summary.explain_map is None and summary.physical_plan is None
    switch = intervene.config("eager", {"opt.graph_capture": "eager"})
    plan = intervene.physical("norm", scope=("norm1",), changes={"hbm_scale": 0.5})
    arms = (plan, switch, intervene.combine("combined", (plan, switch)))
    expected = compare(summary, interventions=arms)
    assert compare(full, interventions=arms) == expected
    direct = compare(step, interventions=arms)
    assert direct.counterfactual_arms == expected.counterfactual_arms
    assert direct.pruning_audit == expected.pruning_audit
    assert direct.baseline.span_ns == expected.baseline.span_ns


def test_real_zero_false_pruning_and_sweep_and_csv_reconcile() -> None:
    """Zero false pruning on feasible arm, real sweep preserving failures, and CSV trace reconcile."""
    spec = _qwen_spec(tp=2, layers=1)
    scen = resolve_scenario(spec, enforce_production_admission=False)
    step = resolve_step(scen, DecodeRequest(bs=1, ctx=128))
    pred = sim.predict(step)

    # An arm that achieves >20% reduction on FFN must NEVER be pruned at target_reduction_pct=5.
    arm_big_ffn = intervene.physical(
        "ffn_fast",
        scope=("ffn",),
        changes={"hbm_scale": 0.1, "compute_scale": 0.1, "floor_scale": 0.1},
    )
    # A regressive arm (2x slower FFN) must be preserved with negative gain, never dropped.
    arm_regress_ffn = intervene.physical(
        "ffn_regress",
        scope=("ffn",),
        changes={"hbm_scale": 2.0, "compute_scale": 2.0},
    )
    arm_bad_scope = intervene.physical(
        "nonexistent_scope",
        scope=("definitely_not_in_graph_xyz",),
        changes={"hbm_scale": 0.5},
    )
    comp = compare(
        pred,
        target_reduction_pct=5,
        interventions=(arm_big_ffn, arm_regress_ffn, arm_bad_scope),
    )
    by_id = {arm.arm_id: arm for arm in comp.counterfactual_arms}
    assert by_id["ffn_fast"].status == "evaluated"
    assert by_id["ffn_fast"].gain is not None
    assert by_id["ffn_fast"].gain.independent_delta_ns is not None
    assert by_id["ffn_fast"].gain.independent_delta_ns > 0
    assert by_id["ffn_regress"].status == "evaluated"
    assert by_id["ffn_regress"].gain is not None
    assert by_id["ffn_regress"].gain.independent_delta_ns is not None
    assert by_id["ffn_regress"].gain.independent_delta_ns < 0
    assert by_id["nonexistent_scope"].status == "failed"
    assert "counterfactual_scope_matched_zero_ops" in by_id["nonexistent_scope"].failure_reason

    # Counterfactual cannot impersonate certified_shipping.
    with pytest.raises(CounterfactualAdmissionError):
        intervene.physical(
            "bad_tier",
            scope=("ffn",),
            changes={"hbm_scale": 0.5},
            admission_tier=cast(CounterfactualAdmissionTier, "certified_shipping"),
        )

    # Real reconcile directly against an on-disk Ascend msprof kernel_details.csv.
    rec = reconcile(pred, observed_kernels=_REAL_CSV)
    assert rec.trace_diff.expected_count > 0
    assert rec.trace_diff.observed_count > 0
    assert not rec.matched
    assert "SKU:Ascend950DT_9582" in rec.rendered.splitlines()[0]

    # Real sweep preserves failures without dropping valid points.
    sw = sweep(
        (
            ("tp2_full", spec),
            ("tp2_eager", _qwen_spec(tp=2, layers=1, capture="eager")),
            ("bad_target", "not_a_spec"),
        )
    )
    statuses = {pt.label: pt.status for pt in sw.points}
    assert statuses["tp2_full"] == "ok"
    assert statuses["tp2_eager"] == "ok"
    assert statuses["bad_target"] == "failed"
    assert set(sw.pareto_labels) == {"tp2_full", "tp2_eager"}
