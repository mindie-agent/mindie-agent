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
from mindie_agent.sim.schema.workload import RequestView
from mindie_agent.sim.spec import DecodeRequest, SimulationSpec
from tests.sim.modeling._helpers import (
    build_modeling_spec,
    compare_modeling_specs,
    compile_modeling_step,
)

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
) -> SimulationSpec:
    return build_modeling_spec(
        _MODEL,
        _A5,
        layers=1,
        tp=tp,
        dp=dp,
        ep=ep,
        sp=sp,
        quant=quant,
        concurrency=dp * batch if concurrency is None else concurrency,
        prompt_tokens=context,
        output_tokens=128,
        moe_comm_mode=moe_comm,
        installed_providers=("cann_ops_transformer",),
        fused_mc2=mc2,
        multistream_shared_expert=shared_stream,
        shared_expert_dp=shared_dp,
        capture=capture,
        stack_pin=StackReleasePin.ASCEND_NIGHTLY.value,
        admission_mode=_MODE,
    )


def _req(sequences: int | tuple[int, ...], *, context: int = 4096) -> DecodeRequest:
    if isinstance(sequences, int):
        return DecodeRequest(bs=sequences, ctx=context)
    if len(set(sequences)) == 1:
        return DecodeRequest(bs=sequences[0], ctx=context)
    views = tuple(
        RequestView.create(f"r{replica}_dec_{idx}", 1, context, True, "decode")
        for replica, count in enumerate(sequences)
        for idx in range(count)
    )
    return DecodeRequest(bs=len(views), ctx=context, request_views=views)


@lru_cache(maxsize=24)
def _compile(
    batch: int, tp: int = 1, dp: int = 2, ep: int = 2, sp: bool = False, context: int = 4096,
    mc2: int = 0, moe_comm: str = "dynamic", capture: str = "full", shared_stream: bool = False,
    shared_dp: bool = False, sequences: tuple[int, ...] = (1, 1), concurrency: int | None = None,
    quant: str = "w8a8_mxfp8",
) -> tuple[LogicalModelGraph, PhysicalKernelPlan]:
    spec = _case(batch, tp, dp, ep, sp, context, mc2, moe_comm, capture, shared_stream, shared_dp, concurrency, quant)
    compiled = compile_modeling_step(spec, _req(sequences, context=context))
    return compiled.logical_graph, compiled.physical_plan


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


def _changed_occurrences(before: PhysicalKernelPlan, after: PhysicalKernelPlan) -> int:
    """Count removals, additions and changes to surviving occurrences on every rank."""
    left = {k.occurrence_key: k for _, kernels in before.kernels_by_rank for k in kernels}
    right = {k.occurrence_key: k for _, kernels in after.kernels_by_rank for k in kernels}
    lost = left.keys() - right.keys()
    assert {key[2] for key in lost} == {rank for rank, _ in before.kernels_by_rank}
    assert all(any(left[key].spec.kind == "moe_dispatch" and key[2] == rank for key in lost)
               for rank, _ in before.kernels_by_rank)
    return len(left.keys() ^ right.keys()) + sum(left[key] != right[key] for key in left.keys() & right.keys())


@pytest.mark.case_timeout(30)
def test_gated_shared_expert_downgrades_mc2_3_and_shared_dp_is_zero_change() -> None:
    """Requesting mc2=3 degrades to effective mc2=2; TP1 DP2 EP2 shared_dp is zero-change."""
    _, p_base = _compile(16, sequences=(16, 16))
    _, p_mc2_2 = _compile(16, mc2=2, sequences=(16, 16))
    _, p_mc2_3 = _compile(16, mc2=3, sequences=(16, 16))
    _, p_sdp = _compile(16, shared_dp=True, sequences=(16, 16))
    assert p_mc2_3.kernels_by_rank == p_mc2_2.kernels_by_rank
    assert p_mc2_3.persistent_buffers == p_mc2_2.persistent_buffers
    assert p_sdp.kernels_by_rank == p_base.kernels_by_rank
    assert p_sdp.persistent_buffers == p_base.persistent_buffers

    comp = compare_plans(
        _replay(16, sequences=(16, 16)),
        (("mc2_2", _replay(16, mc2=2, sequences=(16, 16))),
         ("mc2_3", _replay(16, mc2=3, sequences=(16, 16))),
         ("shared_dp", _replay(16, shared_dp=True, sequences=(16, 16)))),
        target_reduction_pct=10, local_fusion=False,
    )
    by_name = {row.step.name: row for row in comp.trials}
    assert by_name["mc2_2"].step.mc2_modes == by_name["mc2_3"].step.mc2_modes == ((2, 2),)
    assert by_name["mc2_3"].step.span_ns == by_name["mc2_2"].step.span_ns < comp.baseline.span_ns
    # The old 8 counted the fused MoE core alone. SSA also binds each changed producer and consumer.
    expected = _changed_occurrences(p_base, p_mc2_2)
    assert by_name["mc2_3"].step.changed_occurrences == by_name["mc2_2"].step.changed_occurrences == expected
    assert by_name["shared_dp"].step.changed_occurrences == 0 and by_name["shared_dp"].decision.net_gain_ns.value == 0
    assert DecisionLimit.NO_IDENTIFIED_SERVICE in by_name["shared_dp"].decision.limitations


def test_equivalent_realized_plans_share_physical_plan_sha256_and_effective_mc2() -> None:
    """Bit-identical lowered plans must share physical_plan_sha256 and report effective mc2=2."""
    _, p_base = _compile(1)
    _, p_mc2_2 = _compile(1, mc2=2)
    _, p_mc2_3 = _compile(1, mc2=3)
    _, p_sdp = _compile(1, shared_dp=True)

    assert p_mc2_3.feature_plan.value.moe.enable_fused_mc2 == 2
    assert p_mc2_3.workload_binding_sha256 != p_mc2_2.workload_binding_sha256
    assert p_mc2_3.logical_graph_sha256 != p_mc2_2.logical_graph_sha256
    assert p_mc2_3.physical_plan_sha256 == p_mc2_2.physical_plan_sha256
    assert p_sdp.physical_plan_sha256 == p_base.physical_plan_sha256
    assert p_mc2_2.physical_plan_sha256 != p_base.physical_plan_sha256


def test_modeling_report_deduplicates_degraded_mc2_3_against_mc2_2() -> None:
    """Passing mc2=2 and degraded mc2=3 must not double-count identical realized gains."""
    lg_base, p_base = _compile(16, sequences=(16, 16))
    lg_2, p_2 = _compile(16, mc2=2, sequences=(16, 16))
    lg_3, p_3 = _compile(16, mc2=3, sequences=(16, 16))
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
    assert by_name["fused_mc2_2"].decision.net_gain_ns.value > 0
    # Overlap may lose time to contention. Check the signed delta against a separate full replay.
    _, stream_exec = record_plan_execution(
        _replay(16, shared_stream=True, sequences=(16, 16)).plan, "model",
    )
    assert by_name["shared_stream"].step.changed_occurrences > 0
    assert by_name["shared_stream"].decision.net_gain_ns.value == comp.baseline.span_ns - stream_exec.trace.span_ns
    assert by_name["shared_dp"].step.changed_occurrences == 0 and by_name["shared_dp"].decision.net_gain_ns.value == 0
    assert by_name["moe_alltoall"].step.changed_occurrences > 0 and by_name["moe_alltoall"].decision.net_gain_ns.value < 0
    assert by_name["eager"].decision.net_gain_ns.value < by_name["moe_alltoall"].decision.net_gain_ns.value < 0
    assert by_name["eager"].step.captures == (("eager", by_name["eager"].step.changed_occurrences),)

    ranked = rank_candidates(tuple(row.decision for row in comp.trials))
    assert [item.name for item in ranked] == [
        row.step.name for row in sorted(comp.trials, key=lambda row: row.step.span_ns)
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
    for n, trial in ((1, w4_b1), (64, w4_b64)):
        control = _replay(n, sequences=(n, n), quant="w4a8_mxfp4").plan
        changed = _replay(n, mc2=2, sequences=(n, n), quant="w4a8_mxfp4").plan
        assert trial.step.changed_occurrences == _changed_occurrences(control, changed)
    # On A5 default AI_CPU HCCL expansion, MegaMoE's AICPU launch overhead dominates at bs=1 (< 0)
    # while kernel fusion savings dominate at bs=64 (> 0).
    assert w4_b1.decision.net_gain_ns.value < 0
    assert w4_b64.decision.net_gain_ns.value > 0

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
    # Clean-sheet comparison rejects unequal chip allocation (4 dies vs 2 dies).
    with pytest.raises(ModelingError, match="changed_workload_or_stack"):
        compare_modeling_specs(
            _case(1), _req((1, 1)), alternatives=(("four_chip", _case(1, tp=2, dp=2, ep=2, sp=True)),),
            target_reduction_pct=10, local_fusion=False,
        )


def test_iso_chip_iso_global_request_cross_topology_comparison_allowed() -> None:
    """TP1 DP2 EP2 (seqs=(1,1)) vs TP2 DP1 EP2 SP (seqs=(2,)) conserves 2 chips and 2x4096 requests."""
    shared_views = tuple(RequestView.create(f"dec_{idx}", 1, 4096, True, "decode") for idx in range(2))
    req = DecodeRequest(bs=2, ctx=4096, request_views=shared_views)
    c_dp2 = compile_modeling_step(_case(1), req)
    c_tp2 = compile_modeling_step(_case(2, tp=2, dp=1, ep=2, sp=True), req)
    dp2 = ModelingReplay(c_dp2.physical_plan, c_dp2.logical_graph, "model")
    tp2 = ModelingReplay(c_tp2.physical_plan, c_tp2.logical_graph, "model")
    assert dp2.plan.execution_envelope.value.placement_physics.die_count == 2
    assert tp2.plan.execution_envelope.value.placement_physics.die_count == 2
    assert dp2.plan.hardware_env == tp2.plan.hardware_env
    assert _global_requests(dp2.plan) == _global_requests(tp2.plan) == [("decode", 1, 4096), ("decode", 1, 4096)]

    comp = compare_plans(dp2, (("tp2_dp1_ep2_sp", tp2),), target_reduction_pct=10, local_fusion=False)
    trial, = comp.trials
    assert trial.decision.net_gain_ns.value == comp.baseline.span_ns - trial.step.span_ns
    sdk_comp = compare_modeling_specs(
        _case(1),
        req,
        alternatives=(("tp2_dp1_ep2_sp", _case(2, tp=2, dp=1, ep=2, sp=True)),),
        target_reduction_pct=10, local_fusion=False,
    )
    assert sdk_comp.trials[0].step.span_ns == trial.step.span_ns
