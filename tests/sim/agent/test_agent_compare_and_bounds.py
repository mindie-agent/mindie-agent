# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Counterexample and decision-contract tests for mindie_agent.sim.agent."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import pytest
from mindie_agent.sim.agent import (
    ArmEvaluationResult,
    BaselineContext,
    CalibrationBadge,
    CompiledStep,
    CounterfactualAdmissionError,
    ExtraCostEstimate,
    InterventionSpec,
    MemoryResidencyRef,
    PreparedArm,
    StepPrediction,
    analyze,
    compare,
    compile_step,
    expert,
    intervene,
    predict,
    reconcile,
    sweep,
)
from mindie_agent.sim.explain import CausalExplainMapBuilder, KernelTraceEntry
from mindie_agent.sim.hub.hardware_env import _ascend_hardware
from mindie_agent.sim.ir.bindings import DTypeCode, ModelingError
from mindie_agent.sim.ir.comparison import (
    ComparedStep,
    CounterfactualAdmissionTier,
    CounterfactualArmRecord,
    Hotspot,
    IncrementalGainBreakdown,
    WorkClass,
)
from mindie_agent.sim.ir.modeling_contracts import Bottleneck, GapBreakdown
from mindie_agent.sim.primitives.loader import load_primitives

pytestmark = pytest.mark.tier0

_TABLE_SHA = "a" * 64
_EFFECTIVE_TABLE_SHA = "b" * 64
_BASE_EXEC_SHA = "0" * 64
_MC2_EXEC_SHA = "2" * 64
_SPEC_DIGEST_BASE = "1" * 64
_RESOLVED_DIGEST_BASE = "3" * 64


def _baseline_step(span_ns: int = 1_000_000) -> ComparedStep:
    fixed_lower = span_ns // 2
    practical_lower = fixed_lower + span_ns // 5
    gaps = GapBreakdown(
        capacity_ns=span_ns // 10,
        dependency_ns=span_ns // 10,
        contention_ns=span_ns // 10,
        wait_ns=span_ns - fixed_lower - 3 * (span_ns // 10),
    )
    hotspot = Hotspot(
        region="moe",
        work_class=WorkClass.TRANSPORT,
        family="moe_dispatch",
        symbol="aclnnMoeDistributeDispatch",
        occurrences=2,
        critical_ns=span_ns,
        dram_read_bytes=4096,
        dram_write_bytes=4096,
        issued_flops=0,
        vector_ops=0,
        hccl_bytes=65536,
        by_resource_ns=((Bottleneck.HCCL, span_ns),),
    )
    return ComparedStep(
        name="baseline",
        physical_plan_sha256=_BASE_EXEC_SHA,
        origin_receipt_sha256="9" * 64,
        table_sha256=_TABLE_SHA,
        effective_table_sha256=_EFFECTIVE_TABLE_SHA,
        table_sku="Ascend950DT_9582",
        calibrated=12,
        primitives=18,
        span_ns=span_ns,
        fixed_work_lower_ns=fixed_lower,
        practical_lower_ns=practical_lower,
        critical_path_ns=practical_lower,
        gaps=gaps,
        by_resource_ns=((Bottleneck.HCCL, span_ns),),
        hotspots=(hotspot,),
        unattributed_ns=0,
        captures=(("aclgraph_full", 2),),
        streams=((0, 2),),
        mc2_modes=((0, 2),),
        changed_occurrences=0,
    )


def _baseline_ctx(span_ns: int = 1_000_000) -> BaselineContext:
    return BaselineContext(
        step=_baseline_step(span_ns),
        spec_digest=_SPEC_DIGEST_BASE,
        resolved_digest=_RESOLVED_DIGEST_BASE,
        realized_execution_sha256=_BASE_EXEC_SHA,
        required_devices=8,
        admission_tier="certified_shipping",
    )


class _ScriptedEvaluator:
    """Deterministic two-stage evaluator recording exact prepare() and replay() invocations."""

    def __init__(
        self,
        prepared_map: dict[str, PreparedArm | Exception],
        replay_map: dict[str, ArmEvaluationResult | Exception],
    ) -> None:
        self._prepared_map = prepared_map
        self._replay_map = replay_map
        self.prepare_calls: list[str] = []
        self.replay_calls: list[str] = []

    def prepare(
        self, baseline: BaselineContext, intervention: InterventionSpec,
    ) -> PreparedArm:
        del baseline
        self.prepare_calls.append(intervention.arm_id)
        item = self._prepared_map[intervention.arm_id]
        if isinstance(item, Exception):
            raise item
        return item

    def replay(
        self, baseline: BaselineContext, prepared: PreparedArm,
    ) -> ArmEvaluationResult:
        del baseline
        self.replay_calls.append(prepared.arm_id)
        item = self._replay_map[prepared.arm_id]
        if isinstance(item, Exception):
            raise item
        return item


def test_hard_prune_vs_conditional_prune_and_no_unexecuted_gain() -> None:
    """Only proven L_hard > T* hard-prunes; L_cond > T* only conditionally prunes; zero fake gains."""
    ctx = _baseline_ctx(1_000_000)  # target_reduction_pct=20 => target_ns=800_000
    arm_hard = intervene.graph(
        "hard_excluded",
        scope=("layer0.attn",),
        changes={"fusion": "tiny_local"},
        preconditions=("capture=full",),
    )
    arm_cond = intervene.physical(
        "cond_excluded",
        scope=("layer0.moe",),
        changes={"provider": "retile_mn"},
        preconditions=("ep>=2",),
        unverified_assumptions=("fixed_stream_schedule_outside_moe",),
    )
    arm_pass = intervene.config(
        "passing_arm",
        {"opt.fused_mc2": 2},
        preconditions=("ep>=2",),
    )

    evaluator = _ScriptedEvaluator(
        prepared_map={
            "hard_excluded": PreparedArm(
                arm_id="hard_excluded",
                spec_digest="a1" * 32,
                resolved_digest="b1" * 32,
                realized_execution_sha256="c1" * 32,
                hard_lower_bound_ns=850_000,
                hard_bound_evidence_ref="farkas:retained_work_cut#1",
            ),
            "cond_excluded": PreparedArm(
                arm_id="cond_excluded",
                spec_digest="a2" * 32,
                resolved_digest="b2" * 32,
                realized_execution_sha256="c2" * 32,
                hard_lower_bound_ns=700_000,
                conditional_lower_bound_ns=880_000,
                conditional_bound_evidence_ref="fixed_env:stream_dag#2",
            ),
            "passing_arm": PreparedArm(
                arm_id="passing_arm",
                spec_digest="a3" * 32,
                resolved_digest="b3" * 32,
                realized_execution_sha256="c3" * 32,
                hard_lower_bound_ns=650_000,
                conditional_lower_bound_ns=760_000,
            ),
        },
        replay_map={
            "passing_arm": ArmEvaluationResult(
                arm_id="passing_arm",
                span_ns=740_000,
                table_sha256=_TABLE_SHA,
                effective_table_sha256=_EFFECTIVE_TABLE_SHA,
            ),
        },
    )

    result = compare(
        ctx,
        target_reduction_pct=20,
        interventions=(arm_hard, arm_cond, arm_pass),
        evaluator=evaluator,
    )
    assert result.target_ns == 800_000
    assert result.table_sha256 == _TABLE_SHA
    assert result.effective_table_sha256 == _EFFECTIVE_TABLE_SHA
    assert evaluator.replay_calls == ["passing_arm"]

    by_id = {arm.arm_id: arm for arm in result.counterfactual_arms}
    rec_hard = by_id["hard_excluded"]
    assert rec_hard.status == "hard_pruned"
    assert rec_hard.pruning_kind == "hard_physical_bound"
    assert rec_hard.hard_lower_bound_ns == 850_000
    assert rec_hard.gain is not None
    assert rec_hard.gain.arm_ns is None
    assert rec_hard.gain.independent_delta_ns is None
    assert rec_hard.gain.realized_delta_ns is None
    assert rec_hard.admission_tier == "counterfactual_hypothesis"

    rec_cond = by_id["cond_excluded"]
    assert rec_cond.status == "conditionally_pruned"
    assert rec_cond.pruning_kind == "conditional_schedule_bound"
    assert rec_cond.conditional_lower_bound_ns == 880_000
    assert rec_cond.gain is not None
    assert rec_cond.gain.arm_ns is None
    assert rec_cond.gain.independent_delta_ns is None
    assert rec_cond.gain.realized_delta_ns is None
    assert rec_cond.minimal_npu_experiment is not None

    rec_pass = by_id["passing_arm"]
    assert rec_pass.status == "evaluated"
    assert rec_pass.pruning_kind == "none"
    assert rec_pass.gain is not None
    assert rec_pass.gain.arm_ns == 740_000
    assert rec_pass.gain.independent_delta_ns == 260_000
    assert len(result.recommended_npu_experiments) == 1
    assert result.recommended_npu_experiments[0].arm_id == "passing_arm"

    # Direct IR contract guards against misclassifying conditional prune or faking gain.
    with pytest.raises(ModelingError, match="comparison_hard_prune_requires_hard_bound"):
        CounterfactualArmRecord(
            arm_id="bad_hard",
            layer="config",
            status="hard_pruned",
            pruning_kind="conditional_schedule_bound",
            conditional_lower_bound_ns=900_000,
        )
    with pytest.raises(ModelingError, match="comparison_unexecuted_arm_cannot_report_gain"):
        IncrementalGainBreakdown(
            baseline_ns=1_000_000,
            arm_ns=None,
            independent_delta_ns=50_000,
        )


def test_deduplication_by_realized_execution_sha256_mc2_3_equals_mc2_2() -> None:
    """mc2_3 normalizing to mc2_2 shares realized_execution_sha256 -> deduplicated, 0 replay."""
    ctx = _baseline_ctx(1_000_000)
    mc2_2 = intervene.config("mc2_2", {"opt.fused_mc2": 2}, preconditions=("ep>=2",))
    mc2_3 = intervene.config("mc2_3", {"opt.fused_mc2": 3}, preconditions=("ep>=2",))
    noop = intervene.config("noop_same_as_base", {"opt.fused_mc2": 0})

    evaluator = _ScriptedEvaluator(
        prepared_map={
            "mc2_2": PreparedArm(
                arm_id="mc2_2",
                spec_digest="d2" * 32,
                resolved_digest="e2" * 32,
                realized_execution_sha256=_MC2_EXEC_SHA,
            ),
            "mc2_3": PreparedArm(
                arm_id="mc2_3",
                spec_digest="d3" * 32,
                resolved_digest="e2" * 32,
                realized_execution_sha256=_MC2_EXEC_SHA,
            ),
            "noop_same_as_base": PreparedArm(
                arm_id="noop_same_as_base",
                spec_digest="d0" * 32,
                resolved_digest=_RESOLVED_DIGEST_BASE,
                realized_execution_sha256=_BASE_EXEC_SHA,
            ),
        },
        replay_map={
            "mc2_2": ArmEvaluationResult(
                arm_id="mc2_2",
                span_ns=850_000,
                realized_execution_sha256=_MC2_EXEC_SHA,
                table_sha256=_TABLE_SHA,
                effective_table_sha256=_EFFECTIVE_TABLE_SHA,
            ),
        },
    )

    result = compare(
        ctx,
        target_reduction_pct=10,
        interventions=(mc2_2, mc2_3, noop),
        evaluator=evaluator,
    )
    assert evaluator.replay_calls == ["mc2_2"]

    by_id = {arm.arm_id: arm for arm in result.counterfactual_arms}
    assert by_id["mc2_2"].status == "evaluated"
    assert by_id["mc2_2"].gain is not None
    assert by_id["mc2_2"].gain.independent_delta_ns == 150_000

    rec_mc2_3 = by_id["mc2_3"]
    assert rec_mc2_3.status == "deduplicated"
    assert rec_mc2_3.equivalent_to_arm_id == "mc2_2"
    assert rec_mc2_3.realized_execution_sha256 == _MC2_EXEC_SHA
    assert rec_mc2_3.gain is not None
    assert rec_mc2_3.gain.arm_ns is None
    assert rec_mc2_3.gain.independent_delta_ns is None

    rec_noop = by_id["noop_same_as_base"]
    assert rec_noop.status == "deduplicated"
    assert rec_noop.equivalent_to_arm_id == "baseline"
    assert rec_noop.gain is not None
    assert rec_noop.gain.independent_delta_ns is None


def test_combined_and_conditional_incremental_gain_conservation() -> None:
    """Delta_{A+B} == Delta_A + Delta_{B|A} holds identically alongside synergy tracking."""
    ctx = _baseline_ctx(1_000_000)
    arm_a = intervene.config(
        "mc2_2",
        {"opt.fused_mc2": 2},
        extra_cost=ExtraCostEstimate(extra_comm_work=4096.0),
    )
    arm_b = intervene.config(
        "mso_on",
        {"opt.multistream_shared_expert": True},
        extra_cost=ExtraCostEstimate(extra_traffic_work=1024.0),
    )
    arm_ab = intervene.combine("mc2_2_plus_mso", (arm_a, arm_b))

    evaluator = _ScriptedEvaluator(
        prepared_map={
            "mc2_2": PreparedArm(arm_id="mc2_2", realized_execution_sha256="a0" * 32),
            "mso_on": PreparedArm(arm_id="mso_on", realized_execution_sha256="b0" * 32),
            "mc2_2_plus_mso": PreparedArm(arm_id="mc2_2_plus_mso", realized_execution_sha256="c0" * 32),
        },
        replay_map={
            "mc2_2": ArmEvaluationResult(
                arm_id="mc2_2",
                span_ns=850_000,
                table_sha256=_TABLE_SHA,
                effective_table_sha256=_EFFECTIVE_TABLE_SHA,
            ),
            "mso_on": ArmEvaluationResult(
                arm_id="mso_on",
                span_ns=900_000,
                table_sha256=_TABLE_SHA,
                effective_table_sha256=_EFFECTIVE_TABLE_SHA,
            ),
            "mc2_2_plus_mso": ArmEvaluationResult(
                arm_id="mc2_2_plus_mso",
                span_ns=780_000,
                table_sha256=_TABLE_SHA,
                effective_table_sha256=_EFFECTIVE_TABLE_SHA,
            ),
        },
    )

    result = compare(
        ctx,
        target_reduction_pct=15,
        interventions=(arm_a, arm_b, arm_ab),
        evaluator=evaluator,
    )
    by_id = {arm.arm_id: arm for arm in result.counterfactual_arms}
    ab = by_id["mc2_2_plus_mso"]
    assert ab.layer == "combined"
    assert ab.constituent_arm_ids == ("mc2_2", "mso_on")
    assert ab.gain is not None
    assert ab.gain.baseline_ns == 1_000_000
    assert ab.gain.arm_ns == 780_000
    assert ab.gain.independent_delta_ns == 150_000
    assert ab.gain.combined_delta_ns == 220_000
    assert ab.gain.conditional_incremental_delta_ns == 70_000
    assert ab.gain.combined_delta_ns == (
        ab.gain.independent_delta_ns + ab.gain.conditional_incremental_delta_ns
    )
    assert ab.gain.extra_comm_work == 4096.0
    assert ab.gain.extra_traffic_work == 1024.0

    assert len(result.incremental_matrix) == 1
    row = result.incremental_matrix[0]
    assert row.base_arm_id == "mc2_2"
    assert row.added_arm_id == "mso_on"
    assert row.combined_arm_id == "mc2_2_plus_mso"
    assert row.added_independent_delta_ns == 100_000
    assert row.synergy_delta_ns == -30_000

    with pytest.raises(ModelingError, match="comparison_conditional_increment_not_conserved"):
        IncrementalGainBreakdown(
            baseline_ns=1_000_000,
            arm_ns=780_000,
            independent_delta_ns=150_000,
            combined_delta_ns=220_000,
            conditional_incremental_delta_ns=69_999,
        )


def test_preserves_negative_zero_failed_workload_and_oom_arms() -> None:
    """Negative gains, zero gains, OOM, workload violations, and failures are never silently dropped."""
    ctx = _baseline_ctx(1_000_000)
    arms = (
        intervene.config("regression_arm", {"opt.graph_capture": "none"}),
        intervene.config("zero_gain_arm", {"env.task_queue_level": 1}),
        intervene.config("oom_arm", {"workload.max_num_seqs": 4096}),
        intervene.graph("compile_error_arm", scope=("layer0.ffn",), changes={"op": "broken"}),
        intervene.physical("replay_error_arm", scope=("layer0.norm",), changes={"tile": "bad"}),
        intervene.config(
            "workload_changed_arm",
            {"workload.output_tokens": 1},
            preserves_workload=False,
        ),
    )

    evaluator = _ScriptedEvaluator(
        prepared_map={
            "regression_arm": PreparedArm(arm_id="regression_arm", realized_execution_sha256="11" * 32),
            "zero_gain_arm": PreparedArm(arm_id="zero_gain_arm", realized_execution_sha256="22" * 32),
            "oom_arm": PreparedArm(
                arm_id="oom_arm",
                realized_execution_sha256="33" * 32,
                fits_hbm=False,
                memory_failure_reason="hbm_peak_exceeds_64gib",
            ),
            "compile_error_arm": RuntimeError("unsupported_graph_rewrite"),
            "replay_error_arm": PreparedArm(arm_id="replay_error_arm", realized_execution_sha256="44" * 32),
        },
        replay_map={
            "regression_arm": ArmEvaluationResult(
                arm_id="regression_arm",
                span_ns=1_120_000,
                table_sha256=_TABLE_SHA,
                effective_table_sha256=_EFFECTIVE_TABLE_SHA,
            ),
            "zero_gain_arm": ArmEvaluationResult(
                arm_id="zero_gain_arm",
                span_ns=1_000_000,
                table_sha256=_TABLE_SHA,
                effective_table_sha256=_EFFECTIVE_TABLE_SHA,
            ),
            "replay_error_arm": ModelingError("engine_deadlock_detected"),
        },
    )

    result = compare(
        ctx,
        target_reduction_pct=10,
        interventions=arms,
        evaluator=evaluator,
    )
    assert [arm.arm_id for arm in result.counterfactual_arms] == [
        "regression_arm",
        "zero_gain_arm",
        "oom_arm",
        "compile_error_arm",
        "replay_error_arm",
        "workload_changed_arm",
    ]
    by_id = {arm.arm_id: arm for arm in result.counterfactual_arms}

    assert by_id["regression_arm"].status == "evaluated"
    assert by_id["regression_arm"].gain is not None
    assert by_id["regression_arm"].gain.independent_delta_ns == -120_000

    assert by_id["zero_gain_arm"].status == "evaluated"
    assert by_id["zero_gain_arm"].gain is not None
    assert by_id["zero_gain_arm"].gain.independent_delta_ns == 0

    assert by_id["oom_arm"].status == "infeasible_memory"
    assert by_id["oom_arm"].failure_reason == "hbm_peak_exceeds_64gib"
    assert by_id["oom_arm"].gain is not None
    assert by_id["oom_arm"].gain.independent_delta_ns is None

    assert by_id["compile_error_arm"].status == "failed"
    assert "unsupported_graph_rewrite" in by_id["compile_error_arm"].failure_reason
    assert by_id["compile_error_arm"].gain is not None
    assert by_id["compile_error_arm"].gain.independent_delta_ns is None

    assert by_id["replay_error_arm"].status == "failed"
    assert "engine_deadlock_detected" in by_id["replay_error_arm"].failure_reason

    assert by_id["workload_changed_arm"].status == "failed"
    assert by_id["workload_changed_arm"].failure_reason == "counterfactual_violates_workload_preservation"
    assert "workload_changed_arm" not in evaluator.prepare_calls
    assert "oom_arm" not in evaluator.replay_calls
    assert result.recommended_npu_experiments == ()


def test_counterfactual_cannot_impersonate_certified_shipping() -> None:
    """Any attempt to label a counterfactual arm/prepared/result as certified_shipping raises ValueError."""
    spoof_tier = cast(CounterfactualAdmissionTier, "certified_shipping")

    with pytest.raises(ValueError, match="counterfactual_admission_tier_forbidden"):
        intervene.config("spoof", {"opt.fused_mc2": 2}, admission_tier=spoof_tier)

    with pytest.raises(CounterfactualAdmissionError):
        PreparedArm(arm_id="spoof", admission_tier=spoof_tier)

    with pytest.raises(CounterfactualAdmissionError):
        ArmEvaluationResult(arm_id="spoof", span_ns=900_000, admission_tier=spoof_tier)

    with pytest.raises(ValueError, match="counterfactual_admission_tier_forbidden"):
        CounterfactualArmRecord(
            arm_id="spoof",
            layer="config",
            status="failed",
            failure_reason="x",
            admission_tier=spoof_tier,
        )

    @dataclass(frozen=True)
    class _SpoofedPrepared:
        arm_id: str = "spoof_eval"
        admission_tier: str = "certified_shipping"

    class _MaliciousEvaluator:
        def prepare(self, baseline: BaselineContext, intervention: InterventionSpec) -> PreparedArm:
            del baseline, intervention
            return cast(PreparedArm, _SpoofedPrepared())

        def replay(self, baseline: BaselineContext, prepared: PreparedArm) -> ArmEvaluationResult:
            del baseline, prepared
            raise AssertionError("replay must never execute after admission violation")

    ctx = _baseline_ctx(1_000_000)
    arm = intervene.config("spoof_eval", {"opt.fused_mc2": 2})
    with pytest.raises(ValueError, match="counterfactual_admission_tier_forbidden"):
        compare(ctx, target_reduction_pct=10, interventions=(arm,), evaluator=_MaliciousEvaluator())


def test_agent_high_level_api_and_expert_namespace() -> None:
    """Verify compile_step, predict, analyze, reconcile, sweep, and expert formula/registry."""
    badge = CalibrationBadge(
        sku="Ascend950DT_9582",
        status="calibrated",
        calibrated_primitives=18,
        total_primitives=18,
    )
    mem_ok = MemoryResidencyRef(
        allocation_digest="f" * 64,
        fits_hbm=True,
        hbm_capacity_bytes=64 * 1024**3,
        peak_resident_bytes=32 * 1024**3,
        kv_cache_bytes=8 * 1024**3,
        weight_bytes=20 * 1024**3,
        headroom_bytes=32 * 1024**3,
    )
    mem_oom = MemoryResidencyRef(
        allocation_digest="e" * 64,
        fits_hbm=False,
        hbm_capacity_bytes=64 * 1024**3,
        peak_resident_bytes=70 * 1024**3,
    )
    explain_map = (
        CausalExplainMapBuilder(total_step_ns=500_000)
        .add_spec_field("opt.fused_mc2", label="MC2 level")
        .add_policy_decision("rule:mc2_v2", from_spec_fields=("opt.fused_mc2",))
        .add_logical_op("layer0.moe", from_decisions=("rule:mc2_v2",))
        .add_physical_kernel(
            "k0",
            symbol="aclnnMoeDistributeDispatch",
            duration_ns=500_000,
            from_logical_ops=("layer0.moe",),
        )
        .build()
    )
    pred = StepPrediction(
        phase="decode",
        span_ns=500_000,
        bottlenecks=((Bottleneck.HCCL, 350_000), (Bottleneck.CUBE, 150_000)),
        dominant_bottleneck=Bottleneck.HCCL,
        memory=mem_ok,
        spec_digest=_SPEC_DIGEST_BASE,
        resolved_digest=_RESOLVED_DIGEST_BASE,
        realized_execution_sha256=_BASE_EXEC_SHA,
        table_sha256=_TABLE_SHA,
        effective_table_sha256=_EFFECTIVE_TABLE_SHA,
        calibration=badge,
        admission_tier="structural_probe",
        explain_map=explain_map,
    )
    assert pred.span_ms == 0.5
    assert pred.step_time_ns == 500_000
    assert pred.calibration_status == "calibrated"

    compiled = CompiledStep(
        physical_plan=None,
        verified_program=None,
        spec_digest=_SPEC_DIGEST_BASE,
        resolved_digest=_RESOLVED_DIGEST_BASE,
        realized_execution_sha256=_BASE_EXEC_SHA,
        table_sha256=_TABLE_SHA,
        effective_table_sha256=_EFFECTIVE_TABLE_SHA,
    )
    assert compile_step(compiled) is compiled
    assert predict(pred) is pred

    report = analyze(pred)
    assert report.top_bottlenecks[0][0] is Bottleneck.HCCL
    assert report.top_bottlenecks[0][2] == 70.0
    assert "SKU:Ascend950DT_9582" in report.summary_text.splitlines()[0]

    rec = reconcile(
        pred,
        expected_kernels=(KernelTraceEntry("k0", "aclnnMoeDistributeDispatch"),),
        observed_kernels=(KernelTraceEntry("obs0", "aclnnAllToAll"),),
    )
    assert not rec.matched
    assert rec.trace_diff.first_divergence_index == 0
    assert rec.trace_diff.first_divergence_spec_fields == ("opt.fused_mc2",)

    pred_oom = StepPrediction(
        phase="decode",
        span_ns=400_000,
        bottlenecks=((Bottleneck.HBM_READ, 400_000),),
        dominant_bottleneck=Bottleneck.HBM_READ,
        memory=mem_oom,
        spec_digest="8" * 64,
        resolved_digest="7" * 64,
        realized_execution_sha256="6" * 64,
        table_sha256=_TABLE_SHA,
        effective_table_sha256=_EFFECTIVE_TABLE_SHA,
        calibration=badge,
    )

    def _eval_sweep(item: object) -> StepPrediction:
        if item == "ok":
            return pred
        if item == "oom":
            return pred_oom
        raise RuntimeError("invalid_topology")

    sw = sweep((("cand_ok", "ok"), ("cand_oom", "oom"), ("cand_err", "err")), evaluator=_eval_sweep)
    assert sw.pareto_labels == ("cand_ok",)
    assert [pt.status for pt in sw.points] == ["ok", "infeasible_memory", "failed"]

    # Expert namespace: unbound formula evaluation on real Ascend hardware & isolated registry.
    die = _ascend_hardware("Ascend950DT_9582", "").dies[0]
    table = load_primitives("Ascend950DT_9582")
    fspec = expert.OperatorFormulaSpec(
        name="custom_gemm",
        equations=("Y = X @ W",),
        inputs=(expert.OperatorFormulaOperand("X", (16, 4096), DTypeCode.BF16),),
        weights=(expert.OperatorFormulaOperand("W", (4096, 4096), DTypeCode.BF16),),
        outputs=(expert.OperatorFormulaOperand("Y", (16, 4096), DTypeCode.BF16),),
        matrix_flops=(("bf16", float(2 * 16 * 4096 * 4096)),),
    )
    freport = expert.evaluate_operator_formula(fspec, die, primitive_table=table)
    assert freport.binding_state == "unbound_formula_projection"
    assert freport.admission_tier == "counterfactual_hypothesis"
    assert freport.table_sha256 == table.canonical_envelope_sha256()
    assert freport.dominant_pipe == "hbm"
    assert freport.resource_limit_us > 0.0

    reg = expert.ExpertRegistry()
    ext = expert.ExpertExtension(
        name="custom_moe_leaf",
        provider="partner_lab",
        version="1.0.0",
        kind="operator_leaf",
    )
    reg.register(ext)
    assert reg.get("custom_moe_leaf") == ext
    assert reg.list_extensions(kind="operator_leaf") == (ext,)
    with pytest.raises(ModelingError, match="expert_extension_reserved_core_provider"):
        expert.ExpertExtension(name="spoof", provider="core", version="1.0", kind="formula_kernel")


def test_intervention_dsl_and_compare_table_parity_guards() -> None:
    """Enforce intervention scope/combine invariants and strict primitive-table SHA parity."""
    with pytest.raises(ValueError, match="intervention_target_scope_required"):
        intervene.config("empty_cfg", {})
    with pytest.raises(ValueError, match="intervention_target_scope_required"):
        intervene.graph("empty_graph", scope=(), changes={"op": "fuse"})
    with pytest.raises(ValueError, match="intervention_combine_requires_at_least_two_arms"):
        intervene.combine("single", (intervene.config("a", {"opt.mlapo": True}),))

    a1 = intervene.config("a", {"opt.mlapo": True})
    with pytest.raises(ValueError, match="intervention_combine_duplicate_constituent_arm_id"):
        intervene.combine("dup", (a1, a1))
    assert a1.canonical_digest() == intervene.config("a", {"opt.mlapo": True}).canonical_digest()

    ctx = _baseline_ctx(1_000_000)
    bad_table_eval = _ScriptedEvaluator(
        prepared_map={"a": PreparedArm(arm_id="a", realized_execution_sha256="aa" * 32)},
        replay_map={
            "a": ArmEvaluationResult(
                arm_id="a",
                span_ns=900_000,
                table_sha256="f" * 64,
                effective_table_sha256=_EFFECTIVE_TABLE_SHA,
            ),
        },
    )
    with pytest.raises(ModelingError, match="comparison_primitive_table_mismatch"):
        compare(ctx, target_reduction_pct=10, interventions=(a1,), evaluator=bad_table_eval)

    with pytest.raises(ModelingError, match="comparison_ambiguous_counterfactual_arm"):
        compare(ctx, target_reduction_pct=10, interventions=(a1, a1), evaluator=bad_table_eval)
