# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""G8e switch-equivalence, signed-regression, and cross-topology counterexamples."""

from __future__ import annotations

from functools import lru_cache

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.ir.bindings import ModelingError
from mindie_agent.sim.ir.comparison import ModelingComparison
from mindie_agent.sim.ir.decision_contracts import DecisionCandidate, DecisionLimit
from mindie_agent.sim.ir.logical_graph import LogicalModelGraph
from mindie_agent.sim.ir.modeling_contracts import OptimizationKind
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.modeling.comparison import compare_plans
from mindie_agent.sim.modeling.contracts import same_replay_workload
from mindie_agent.sim.modeling.decision import assess_candidate, rank_candidates
from mindie_agent.sim.modeling.decision_bounds import validate_comparable
from mindie_agent.sim.modeling.opportunity_engine import (
    ModelingReplay,
    OptimizationTrial,
    validate_replay_pair,
)
from mindie_agent.sim.modeling.report_builder import build_modeling_report, record_plan_execution
from mindie_agent.sim.public.api_support import compile_origin_step
from mindie_agent.sim.public.sdk import compare_modeling, compose_case
from mindie_agent.sim.public.values import DeclarationValue
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.step import StepRequest

pytestmark = pytest.mark.tier0
_MODE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_MODEL = "qwen3.6-35b-a3b"
_A5 = "Ascend950DT_9582"


@lru_cache(maxsize=32)
def _case(
    batch: int, tp: int = 1, dp: int = 2, ep: int = 2, sp: bool = False, context: int = 4096,
    mc2: int = 0, moe_comm: str = "dynamic", capture: str = "full",
    shared_stream: bool = False, shared_dp: bool = False, concurrency: int | None = None,
    quant: str = "w8a8_mxfp8",
) -> Case:
    options: dict[str, DeclarationValue] = {
        "admission_mode": _MODE, "layers": 1, "tp": tp, "dp": dp, "ep": ep, "sp": sp,
        "quant": quant, "concurrency": dp * batch if concurrency is None else concurrency,
        "prompt_tokens": context, "output_tokens": 128, "runtime_stack": "vllm_ascend",
        "moe_comm_mode": moe_comm, "installed_providers": ["cann_ops_transformer"],
        "enable_fused_mc2": mc2, "multistream_overlap_shared_expert": shared_stream,
        "enable_shared_expert_dp": shared_dp, "graph_capture_mode": capture,
        "stack_version": StackReleasePin.ASCEND_NIGHTLY.value,
    }
    return compose_case(_MODEL, _A5, options=options)


def _req(sequences: int | tuple[int, ...], *, context: int = 4096) -> StepRequest:
    return StepRequest("decode", tokens=1, sequences=sequences, context=context, scope="model", admission_mode=_MODE)


@lru_cache(maxsize=24)
def _compile(
    batch: int, tp: int = 1, dp: int = 2, ep: int = 2, sp: bool = False, context: int = 4096,
    mc2: int = 0, moe_comm: str = "dynamic", capture: str = "full", shared_stream: bool = False,
    shared_dp: bool = False, sequences: tuple[int, ...] = (1, 1), concurrency: int | None = None,
    quant: str = "w8a8_mxfp8",
) -> tuple[LogicalModelGraph, PhysicalKernelPlan]:
    case = _case(batch, tp, dp, ep, sp, context, mc2, moe_comm, capture, shared_stream, shared_dp, concurrency, quant)
    _, _, graph, plan = compile_origin_step(case, _req(sequences, context=context))
    return graph, plan


@lru_cache(maxsize=16)
def _replay(
    batch: int, tp: int = 1, dp: int = 2, ep: int = 2, sp: bool = False, context: int = 4096,
    mc2: int = 0, moe_comm: str = "dynamic", capture: str = "full", shared_stream: bool = False,
    shared_dp: bool = False, sequences: tuple[int, ...] = (1, 1), quant: str = "w8a8_mxfp8",
) -> ModelingReplay:
    graph, plan = _compile(
        batch, tp, dp, ep, sp, context, mc2, moe_comm, capture, shared_stream, shared_dp, sequences, quant=quant,
    )
    return ModelingReplay(plan, graph, "model")


@lru_cache(maxsize=2)
def _compare_b1() -> ModelingComparison:
    return compare_plans(
        _replay(1),
        (("mc2_2", _replay(1, mc2=2)), ("mc2_3", _replay(1, mc2=3)),
         ("shared_dp", _replay(1, shared_dp=True))),
        target_reduction_pct=10, local_fusion=False,
    )


@lru_cache(maxsize=2)
def _compare_b16() -> ModelingComparison:
    return compare_plans(
        _replay(16, sequences=(16, 16)),
        (("fused_mc2_2", _replay(16, mc2=2, sequences=(16, 16))),
         ("shared_stream", _replay(16, shared_stream=True, sequences=(16, 16))),
         ("shared_dp", _replay(16, shared_dp=True, sequences=(16, 16))),
         ("moe_alltoall", _replay(16, moe_comm="alltoall", sequences=(16, 16))),
         ("eager", _replay(16, capture="none", sequences=(16, 16)))),
        target_reduction_pct=10, local_fusion=False,
    )


def _global_requests(plan: PhysicalKernelPlan) -> list[tuple[str, int, int]]:
    return sorted(
        (view.phase, view.q_len, view.context)
        for _, views in plan.requests_by_replica for view in views if not view.padding
    )


@pytest.mark.case_timeout(30)
def test_gated_shared_expert_downgrades_mc2_3_and_shared_dp_is_zero_change() -> None:
    """Requesting mc2=3 degrades to effective mc2=2; TP1 DP2 EP2 shared_dp is zero-change."""
    _, p_base = _compile(1)
    _, p_mc2_2 = _compile(1, mc2=2)
    _, p_mc2_3 = _compile(1, mc2=3)
    _, p_sdp = _compile(1, shared_dp=True)
    assert p_mc2_3.kernels_by_rank == p_mc2_2.kernels_by_rank
    assert p_mc2_3.persistent_buffers == p_mc2_2.persistent_buffers
    assert p_sdp.kernels_by_rank == p_base.kernels_by_rank
    assert p_sdp.persistent_buffers == p_base.persistent_buffers

    comp = _compare_b1()
    by_name = {row.step.name: row for row in comp.trials}
    assert by_name["mc2_2"].step.mc2_modes == by_name["mc2_3"].step.mc2_modes == ((2, 2),)
    assert by_name["mc2_3"].step.span_ns == by_name["mc2_2"].step.span_ns < comp.baseline.span_ns
    assert by_name["mc2_3"].step.changed_occurrences == by_name["mc2_2"].step.changed_occurrences == 8
    assert by_name["shared_dp"].step.changed_occurrences == 0 and by_name["shared_dp"].decision.net_gain_ns.value == 0
    assert DecisionLimit.NO_IDENTIFIED_SERVICE in by_name["shared_dp"].decision.limitations


def test_equivalent_realized_plans_share_physical_plan_sha256_and_effective_mc2() -> None:
    """Bit-identical lowered plans must share physical_plan_sha256 and report effective mc2=2."""
    _, p_base = _compile(1)
    _, p_mc2_2 = _compile(1, mc2=2)
    _, p_mc2_3 = _compile(1, mc2=3)
    _, p_sdp = _compile(1, shared_dp=True)

    assert p_mc2_3.feature_plan.value.moe.enable_fused_mc2 == 2
    assert p_mc2_3.physical_plan_sha256 == p_mc2_2.physical_plan_sha256
    assert p_sdp.physical_plan_sha256 == p_base.physical_plan_sha256


def test_modeling_report_deduplicates_degraded_mc2_3_against_mc2_2() -> None:
    """Passing mc2=2 and degraded mc2=3 must not double-count identical realized gains."""
    lg_base, p_base = _compile(1)
    lg_2, p_2 = _compile(1, mc2=2)
    lg_3, p_3 = _compile(1, mc2=3)
    _, base_exec = record_plan_execution(p_base, "model")
    replay = ModelingReplay(
        p_base, lg_base, "model", discover=False,
        alternatives=(
            OptimizationTrial(OptimizationKind.COMMUNICATION_MODE, p_2, lg_2),
            OptimizationTrial(OptimizationKind.COMMUNICATION_MODE, p_3, lg_3),
        ),
    )
    report = build_modeling_report(base_exec, replay=Slot.of(replay))
    assert len(report.optimization_opportunities) == 1


@pytest.mark.case_timeout(30)
def test_noop_and_regressing_switches_keep_signed_economics_and_ranking() -> None:
    """Zero-op and regressing switches keep signed deltas, never drop, and rank monotonically."""
    comp = _compare_b16()
    assert [t.step.name for t in comp.trials] == [
        "fused_mc2_2", "shared_stream", "shared_dp", "moe_alltoall", "eager",
    ]
    by_name = {row.step.name: row for row in comp.trials}
    for row in comp.trials:
        assert row.decision.net_gain_ns.value == row.decision.break_even_ns.value == comp.baseline.span_ns - row.step.span_ns
        assert row.decision.target_margin_ns.value == comp.target_ns - row.step.span_ns
    assert by_name["fused_mc2_2"].decision.net_gain_ns.value > by_name["shared_stream"].decision.net_gain_ns.value > 0
    assert by_name["shared_dp"].step.changed_occurrences == 0 and by_name["shared_dp"].decision.net_gain_ns.value == 0
    assert by_name["moe_alltoall"].step.changed_occurrences > 0 and by_name["moe_alltoall"].decision.net_gain_ns.value < 0
    assert by_name["eager"].decision.net_gain_ns.value < by_name["moe_alltoall"].decision.net_gain_ns.value < 0
    assert by_name["eager"].step.captures == (("eager", by_name["eager"].step.changed_occurrences),)

    ranked = rank_candidates(tuple(row.decision for row in comp.trials))
    assert [item.name for item in ranked] == [
        "fused_mc2_2", "shared_stream", "shared_dp", "moe_alltoall", "eager",
    ]
    gains = [item.net_gain_ns.value for item in ranked]
    assert gains == sorted(gains, reverse=True)


@pytest.mark.case_timeout(30)
def test_same_name_heterogeneous_switches_preserve_signed_deltas_across_regimes() -> None:
    """Same switch flips sign across batch (mc2=2) and activates across topology (shared_dp)."""
    w4_b1 = compare_plans(
        _replay(1, quant="w4a8_mxfp4"),
        (("mc2_2", _replay(1, mc2=2, quant="w4a8_mxfp4")),),
        target_reduction_pct=10, local_fusion=False,
    ).trials[0]
    w4_b64 = compare_plans(
        _replay(64, sequences=(64, 64), quant="w4a8_mxfp4"),
        (("fused_mc2_2", _replay(64, mc2=2, sequences=(64, 64), quant="w4a8_mxfp4")),),
        target_reduction_pct=10, local_fusion=False,
    ).trials[0]
    assert w4_b1.step.mc2_modes == w4_b64.step.mc2_modes == ((2, 2),)
    assert w4_b1.step.changed_occurrences == w4_b64.step.changed_occurrences == 10
    assert w4_b1.decision.net_gain_ns.value > 0
    assert w4_b64.decision.net_gain_ns.value < 0

    dp2_sdp = compare_plans(
        _replay(1),
        (("shared_dp", _replay(1, shared_dp=True)),),
        target_reduction_pct=10, local_fusion=False,
    ).trials[0]
    tp2 = compare_plans(
        _replay(2, tp=2, dp=1, ep=2, sp=True, sequences=(2,)),
        (("shared_dp", _replay(2, tp=2, dp=1, ep=2, sp=True, shared_dp=True, sequences=(2,))),),
        target_reduction_pct=10, local_fusion=False,
    )
    assert dp2_sdp.step.changed_occurrences == 0 and dp2_sdp.decision.net_gain_ns.value == 0
    assert tp2.trials[0].step.changed_occurrences > 0 and tp2.trials[0].decision.net_gain_ns.value > 0


def test_rank_candidates_does_not_rank_replayed_eager_regression_above_winner() -> None:
    """A replayed slowdown lacking retained work must never outrank a faster completed replay."""
    base_plan = _replay(16, sequences=(16, 16)).plan
    _, base_exec = record_plan_execution(base_plan, "model")
    target_ns = base_exec.trace.span_ns * 30 // 100
    base_ops = {op.occurrence_key: op for _, ops in base_plan.kernels_by_rank for op in ops}
    decisions = []
    for name, plan in (
        ("shared_stream", _replay(16, shared_stream=True, sequences=(16, 16)).plan),
        ("eager", _replay(16, capture="none", sequences=(16, 16)).plan),
    ):
        _, trial_exec = record_plan_execution(plan, "model")
        after = {op.occurrence_key: op for _, ops in plan.kernels_by_rank for op in ops}
        affected = tuple(k for k, op in base_ops.items() if op != after.get(k))
        decisions.append(assess_candidate(
            base_exec, DecisionCandidate(name, affected), target_ns=target_ns,
            baseline_plan=Slot.of(base_plan), trial=Slot.of(trial_exec), trial_plan=Slot.of(plan),
        ))
    ranked = rank_candidates(tuple(decisions))
    assert ranked[0].name == "shared_stream" and ranked[-1].name == "eager"


def test_cross_topology_strictly_rejects_unequal_requests_seqlen_and_chips() -> None:
    """Unequal global requests, sequence lengths, or allocated chip counts must be intercepted."""
    base_replay = _replay(1)
    p_base = base_replay.plan
    violations = (
        _compile(1, sequences=(1, 2), concurrency=3),                     # 3 vs 2 global requests
        _compile(1, tp=2, dp=1, ep=2, sp=True, sequences=(1,)),           # 1 vs 2 global requests
        _compile(1, context=2048, sequences=(1, 1)),                      # ctx 2048 vs 4096
        _compile(1, tp=2, dp=2, ep=2, sp=True, sequences=(1, 1)),         # 4 vs 2 chips
        _compile(2, tp=1, dp=1, ep=1, sp=False, sequences=(2,)),          # 1 vs 2 chips
    )
    for lg_bad, p_bad in violations:
        assert not same_replay_workload(p_base, p_bad)
        with pytest.raises(ModelingError):
            validate_replay_pair(base_replay, p_bad, lg_bad)
        with pytest.raises(ModelingError):
            validate_comparable(p_base, p_bad)
    # Public SDK compare_modeling rejects unequal chip allocation (4 dies vs 2 dies).
    with pytest.raises(ModelingError, match="changed_workload_or_stack"):
        compare_modeling(
            _case(1), _req((1, 1)), alternatives=(("four_chip", _case(1, tp=2, dp=2, ep=2, sp=True)),),
            target_reduction_pct=10, local_fusion=False,
        )


def test_iso_chip_iso_global_request_cross_topology_comparison_allowed() -> None:
    """TP1 DP2 EP2 (seqs=(1,1)) vs TP2 DP1 EP2 SP (seqs=(2,)) conserves 2 chips and 2x4096 requests."""
    dp2 = _replay(1)
    tp2 = _replay(2, tp=2, dp=1, ep=2, sp=True, sequences=(2,))
    assert dp2.plan.execution_envelope.value.placement_physics.die_count == 2
    assert tp2.plan.execution_envelope.value.placement_physics.die_count == 2
    assert dp2.plan.hardware_env == tp2.plan.hardware_env
    assert _global_requests(dp2.plan) == _global_requests(tp2.plan) == [("decode", 1, 4096), ("decode", 1, 4096)]

    comp = compare_plans(dp2, (("tp2_dp1_ep2_sp", tp2),), target_reduction_pct=10, local_fusion=False)
    trial, = comp.trials
    assert trial.decision.net_gain_ns.value == comp.baseline.span_ns - trial.step.span_ns
    sdk_comp = compare_modeling(
        _case(1), _req((1, 1)), alternatives=(("tp2_dp1_ep2_sp", _case(2, tp=2, dp=1, ep=2, sp=True)),),
        target_reduction_pct=10, local_fusion=False,
    )
    assert sdk_comp.trials[0].step.span_ns == trial.step.span_ns
