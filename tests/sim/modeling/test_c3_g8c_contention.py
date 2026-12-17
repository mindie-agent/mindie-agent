# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""G8c contention counterexamples: dual DP single-rank, dual-stream contention, and critical-path shift."""

from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import OccurrenceKey
from mindie_agent.sim.ir.decision_contracts import DecisionCandidate
from mindie_agent.sim.ir.leaf_program import LeafStageSpec, StageRole
from mindie_agent.sim.ir.logical_graph import LogicalModelGraph
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.modeling import (
    ModelingExecution,
    ModelingReplay,
    build_device_problem,
    build_modeling_report,
    check_bounds,
    solve_checked_critical_path,
)
from mindie_agent.sim.modeling.attribution import latency_window
from mindie_agent.sim.modeling.decision import (
    assess_candidate,
    critical_by_occurrence,
    screen_regions,
)
from mindie_agent.sim.modeling.fusion_finder import (
    _discover,
    replay_disjoint_fusions,
    search_fusions,
)
from mindie_agent.sim.modeling.opportunity_engine import local_optimization_trials
from mindie_agent.sim.modeling.report_builder import record_plan_execution
from mindie_agent.sim.spec import DecodeRequest, SimulationSpec
from tests.sim.modeling._helpers import (
    build_modeling_spec,
    compare_modeling_specs,
    compile_modeling_step,
)

pytestmark = pytest.mark.tier0
_MODE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A5 = "Ascend950DT_9582"


def _qwen_case(batch: int, *, quant: str, mso: bool) -> SimulationSpec:
    return build_modeling_spec(
        "qwen3.6-35b-a3b",
        _A5,
        layers=1,
        tp=1,
        dp=2,
        ep=2,
        quant=quant,
        concurrency=2 * batch,
        prompt_tokens=4096,
        output_tokens=128,
        moe_comm_mode="dynamic",
        installed_providers=("cann_ops_transformer",),
        fused_mc2=0,
        multistream_shared_expert=mso,
        capture="full",
        stack_pin=StackReleasePin.ASCEND_NIGHTLY.value,
        admission_mode=_MODE,
    )


def _compile(batch: int, *, quant: str, mso: bool, context: int = 1024) -> tuple[LogicalModelGraph, PhysicalKernelPlan]:
    compiled = compile_modeling_step(_qwen_case(batch, quant=quant, mso=mso), DecodeRequest(bs=batch, ctx=context))
    return compiled.logical_graph, compiled.physical_plan


def _retile_op(
    plan: PhysicalKernelPlan, op_name: str, *, tile_m: int | None = None, tile_n: int, tile_k: int,
) -> PhysicalKernelPlan:
    def rewrite(op: PhysicalKernelOp) -> PhysicalKernelOp:
        if op.occurrence_key[3] != op_name or op.spec.kind != "matrix":
            return op
        spec = replace(op.spec, tile_n=min(tile_n, max(16, op.spec.n)), tile_k=tile_k)
        return replace(op, spec=spec if tile_m is None else replace(spec, tile_m=tile_m))

    return replace(plan, kernels_by_rank=tuple((rank, tuple(map(rewrite, ops))) for rank, ops in plan.kernels_by_rank))


def _leaf_bounds(execution: ModelingExecution, key: OccurrenceKey) -> tuple[int, int, int]:
    leaf = next(item for item in execution.trace.leaves if item.program.occurrence_key == key)
    return leaf.start_ns, leaf.end_ns, leaf.end_ns - leaf.start_ns


def _exact_union_ns(execution: ModelingExecution, region: tuple[OccurrenceKey, ...]) -> int:
    selected = set(region)
    windows: list[tuple[int, int]] = []
    for task in execution.tasks:
        if task.occurrence.present and task.occurrence.value in selected:
            windows.extend((g.start_ns, g.end_ns) for g in task.grants if g.start_ns < g.end_ns)
            role = task.origin.stage_role if isinstance(task.origin, LeafStageSpec) else task.origin
            if task.latency_ms and role is not StageRole.RANK_READY_SKEW:
                windows.append(latency_window(task))
    total = end = 0
    for lo, hi in sorted(windows):
        if hi > end:
            total += hi - max(lo, end)
            end = hi
    return total


def _assert_conserved(execution: ModelingExecution) -> None:
    report = build_modeling_report(execution)
    span = execution.trace.span_ns
    assert check_bounds(execution, report.bounds)
    assert report.t_sim_ns == span == sum(ns for _, ns in report.attribution.by_resource_ns)
    assert sum(row.critical_ns for row in critical_by_occurrence(execution)) == span
    assert 0 <= report.bounds.l_hw_global_ns <= report.bounds.l_arch_practical_ns <= span
    assert report.bounds.gaps.total_ns == span - report.bounds.l_hw_global_ns


def _crit_by(execution: ModelingExecution, bucket: dict[OccurrenceKey, int]) -> dict[int, int]:
    totals = {0: 0, 1: 0}
    for row in critical_by_occurrence(execution):
        if row.occurrence.present:
            totals[bucket[row.occurrence.value]] += row.critical_ns
    return totals


def test_dual_dp_single_rank_speedup_has_zero_global_gain_vs_all_ranks() -> None:
    graph, plan = _compile(1, quant="w8a8_mxfp8", mso=False, context=4096)
    _, base = record_plan_execution(plan, "model")
    _assert_conserved(base)
    trial, = local_optimization_trials(base, plan)
    r0_key, r1_key = (0, 0, 0, "s0.l0.router"), (1, 0, 1, "s0.l0.router")
    assert {op.occurrence_key for op in trial.kernels} == {r0_key, r1_key}

    r0_only_plan = replace(trial, kernels=tuple(op for op in trial.kernels if op.occurrence_key == r0_key)).apply(plan)
    both_plan = trial.apply(plan)
    _, r0_exec = record_plan_execution(r0_only_plan, "model")
    _, both_exec = record_plan_execution(both_plan, "model")
    _assert_conserved(r0_exec)
    _assert_conserved(both_exec)

    # Single-rank retile accelerates rank 0 locally; unmodified rank 1 pins global span and takes the critical chain.
    assert _leaf_bounds(r0_exec, r0_key)[2] < _leaf_bounds(base, r0_key)[2]
    assert _leaf_bounds(r0_exec, r1_key)[2] == _leaf_bounds(base, r1_key)[2]
    assert r0_exec.trace.span_ns == base.trace.span_ns and both_exec.trace.span_ns < base.trace.span_ns
    rank_of = {op.occurrence_key: op.occurrence_key[0] for _, ops in plan.kernels_by_rank for op in ops}
    base_ranks, r0_ranks = _crit_by(base, rank_of), _crit_by(r0_exec, rank_of)
    assert base_ranks[0] > 0 and base_ranks[1] == 0 and r0_ranks[0] == 0 and r0_ranks[1] == base_ranks[0]
    cp_r0, cp_r1, cp_joint = (
        solve_checked_critical_path(build_device_problem(r0_exec, device_ranks=ranks)[1])[2]
        for ranks in ((0,), (1,), (0, 1))
    )
    assert cp_r0 == cp_r1 == cp_joint < cp_r0 + cp_r1

    target = base.trace.span_ns * 99 // 100
    single = assess_candidate(base, DecisionCandidate("r0_only", (r0_key,)), target_ns=target,
                              baseline_plan=Slot.of(plan), trial=Slot.of(r0_exec), trial_plan=Slot.of(r0_only_plan))
    synced = assess_candidate(base, DecisionCandidate("both_ranks", (r0_key, r1_key)), target_ns=target,
                              baseline_plan=Slot.of(plan), trial=Slot.of(both_exec), trial_plan=Slot.of(both_plan))
    assert single.net_gain_ns.value == 0 and synced.net_gain_ns.value > 0
    assert single.fixed_environment_lower_ns.value > synced.fixed_environment_lower_ns.value
    assert single.hard_lower_ns.value > synced.hard_lower_ns.value

    # Deleting all of rank 0 in screening still cannot beat rank 1's retained bound, unlike syncing both ranks.
    r0_all = tuple(op.occurrence_key for op in plan.kernels_by_rank[0][1])
    mid_target = (single.fixed_environment_lower_ns.value + synced.fixed_environment_lower_ns.value) // 2
    screens = {row.name: row for row in screen_regions(base, (
        DecisionCandidate("r0_all", r0_all), DecisionCandidate("r0_router", (r0_key,)),
        DecisionCandidate("both_router", (r0_key, r1_key)),
    ), target_ns=mid_target, baseline_plan=plan)}
    assert screens["r0_all"].affected_critical_ns == base_ranks[0]
    assert screens["r0_all"].fixed_environment_lower_ns == screens["r0_router"].fixed_environment_lower_ns
    assert screens["r0_all"].conditionally_prunable and not screens["both_router"].conditionally_prunable

    # Single-rank resident fusion claims 0 global gain; joint both-rank fusion achieves positive gain.
    direct = replace(plan, sealed_leaf_programs=tuple(
        (leaf.program.occurrence_key, replace(leaf.program, hbm_bus_policy="l2_bypass"))
        for leaf in base.trace.leaves if leaf.program.occurrence_key[3] in {"s0.l0.norm2.gamma_shift", "s0.l0.norm2"}
    ))
    _, direct_exec = record_plan_execution(direct, "model")
    direct_ctx = ModelingReplay(direct, graph, "model", max_trials=1)
    cands = _discover(direct_exec, direct_ctx)
    assert len(cands) == 2
    assert CanonicalOriginSpine.replay_resident_phases(direct, (cands[0].program,))[0] == direct_exec.trace.span_ns
    assert not search_fusions(direct_exec, direct_ctx).opportunities
    joint = replay_disjoint_fusions(direct_exec, direct_ctx).value
    assert joint.gain_ns > 0 and joint.dram_delta_bytes == joint.private_bytes > 0


def test_dual_stream_contention_causes_unchanged_or_slower_global_span() -> None:
    _, ship_plan = _compile(96, quant="bf16", mso=True)
    slow_gu_plan = _retile_op(ship_plan, "s0.l0.shared.gate_up", tile_n=128, tile_k=64)
    fast_sg_plan = _retile_op(ship_plan, "s0.l0.shared_gate", tile_m=16, tile_n=16, tile_k=128)
    _, ship_exec = record_plan_execution(ship_plan, "model")
    _, slow_gu_exec = record_plan_execution(slow_gu_plan, "model")
    _, fast_sg_exec = record_plan_execution(fast_sg_plan, "model")
    for execution in (ship_exec, slow_gu_exec, fast_sg_exec):
        _assert_conserved(execution)

    r0_ops = {op.occurrence_key: op for op in ship_plan.kernels_by_rank[0][1]}
    assert {op.stream_id for op in r0_ops.values()} == {0, 1}
    assert any(op.stream_overlap.present and op.stream_overlap.value.stream_domain == "compute_shared_expert" for op in r0_ops.values())

    # Sub-case A: accelerating shared_gate speeds up stream 1 yet leaves global span unchanged.
    sg_key, s1_tail = (0, 0, 0, "s0.l0.shared_gate"), (0, 0, 0, "s0.l0.shared_gate_apply")
    assert _leaf_bounds(fast_sg_exec, sg_key)[2] < _leaf_bounds(ship_exec, sg_key)[2]
    assert _leaf_bounds(fast_sg_exec, s1_tail)[1] < _leaf_bounds(ship_exec, s1_tail)[1]
    assert fast_sg_exec.trace.span_ns == ship_exec.trace.span_ns

    # Moving shared.down across the router interval redistributes contention.
    # Measure both intervals and the replayed cost on the entire critical path.
    gu_keys = ((0, 0, 0, "s0.l0.shared.gate_up"), (1, 0, 1, "s0.l0.shared.gate_up"))
    down_key, router_key = (0, 0, 0, "s0.l0.shared.down"), (0, 0, 0, "s0.l0.router")
    assert _leaf_bounds(ship_exec, gu_keys[0])[2] < _leaf_bounds(slow_gu_exec, gu_keys[0])[2]
    assert _leaf_bounds(ship_exec, s1_tail)[1] < _leaf_bounds(slow_gu_exec, s1_tail)[1]
    down_lo, down_hi, down_ship_dur = _leaf_bounds(ship_exec, down_key)
    rt_lo, rt_hi, rt_ship_dur = _leaf_bounds(ship_exec, router_key)
    late_down_lo, _, late_down_dur = _leaf_bounds(slow_gu_exec, down_key)
    _, late_rt_hi, late_rt_dur = _leaf_bounds(slow_gu_exec, router_key)
    assert late_rt_hi <= late_down_lo
    overlap = min(down_hi, rt_hi) - max(down_lo, rt_lo)
    assert 0 < overlap <= min(down_ship_dur, rt_ship_dur)
    assert down_ship_dur > late_down_dur
    assert down_ship_dur + rt_ship_dur > late_down_dur + late_rt_dur

    decision = assess_candidate(
        slow_gu_exec, DecisionCandidate("faster_shared_gate_up", gu_keys),
        target_ns=slow_gu_exec.trace.span_ns * 99 // 100, baseline_plan=Slot.of(slow_gu_plan),
        trial=Slot.of(ship_exec), trial_plan=Slot.of(ship_plan),
    )
    base = build_modeling_report(slow_gu_exec).bounds
    trial = build_modeling_report(ship_exec).bounds
    assert base.l_arch_practical_ns == trial.l_arch_practical_ns
    assert base.gaps.wait_ns == trial.gaps.wait_ns == 0
    gain = base.gaps.contention_ns - trial.gaps.contention_ns
    local = _leaf_bounds(slow_gu_exec, gu_keys[0])[2] - _leaf_bounds(ship_exec, gu_keys[0])[2]
    assert 0 < abs(gain) < local
    assert decision.net_gain_ns.value == decision.break_even_ns.value == gain
    assert gain == slow_gu_exec.trace.span_ns - ship_exec.trace.span_ns
    assert decision.affected_service_ns == _exact_union_ns(slow_gu_exec, gu_keys)
    assert all(p.net_gain_ns == p.saved_service_ns > 0 for p in decision.sensitivity)
    assert decision.hard_lower_ns.value <= ship_exec.trace.span_ns
    assert decision.fixed_environment_lower_ns.value <= ship_exec.trace.span_ns
    # Replay the same two schedules in the opposite direction as a negative
    # control. Positive isolated-service sensitivity cannot mask a regression.
    reverse = assess_candidate(
        ship_exec, DecisionCandidate("alternate_shared_tile", gu_keys),
        target_ns=ship_exec.trace.span_ns, baseline_plan=Slot.of(ship_plan),
        trial=Slot.of(slow_gu_exec), trial_plan=Slot.of(slow_gu_plan),
    )
    assert reverse.net_gain_ns.value == reverse.break_even_ns.value == -gain
    assert min(gain, reverse.net_gain_ns.value) < 0 < max(gain, reverse.net_gain_ns.value)


def test_critical_path_shift_interval_union_and_t0_conservation() -> None:
    _, ship_plan = _compile(1, quant="bf16", mso=True)
    hot_s1_plan = _retile_op(ship_plan, "s0.l0.shared.gate_up", tile_n=1024, tile_k=32)
    _, hot_exec = record_plan_execution(hot_s1_plan, "model")
    _, ship_exec = record_plan_execution(ship_plan, "model")
    _assert_conserved(hot_exec)
    _assert_conserved(ship_exec)

    # Optimizing stream-1 hotspot migrates critical chain onto parallel stream 0 (routed MoE).
    gu_keys = ((0, 0, 0, "s0.l0.shared.gate_up"), (1, 0, 1, "s0.l0.shared.gate_up"))
    s1_tail, join_key = (0, 0, 0, "s0.l0.shared_gate_apply"), (0, 0, 0, "s0.l0.join")
    routed_names = {"s0.l0.dispatch", "s0.l0.expert_up", "s0.l0.expert_down"}
    stream_of = {op.occurrence_key: op.stream_id for _, ops in ship_plan.kernels_by_rank for op in ops}
    assert _crit_by(hot_exec, stream_of)[1] > 0 and _crit_by(ship_exec, stream_of)[1] == 0
    assert _leaf_bounds(hot_exec, s1_tail)[1] > _leaf_bounds(hot_exec, (0, 0, 0, "s0.l0.expert_down"))[1]
    assert _leaf_bounds(ship_exec, s1_tail)[1] < _leaf_bounds(ship_exec, join_key)[0]
    assert not any(c.occurrence.present and c.occurrence.value[3] in routed_names for c in critical_by_occurrence(hot_exec))
    assert {c.occurrence.value[3] for c in critical_by_occurrence(ship_exec) if c.occurrence.present and c.occurrence.value[3] in routed_names} == routed_names

    decision = assess_candidate(
        hot_exec, DecisionCandidate("opt_s1_hotspot", gu_keys), target_ns=hot_exec.trace.span_ns * 99 // 100,
        baseline_plan=Slot.of(hot_s1_plan), trial=Slot.of(ship_exec), trial_plan=Slot.of(ship_plan),
    )
    local_speedup = _leaf_bounds(hot_exec, gu_keys[0])[2] - _leaf_bounds(ship_exec, gu_keys[0])[2]
    assert 0 < decision.net_gain_ns.value < local_speedup < decision.affected_critical_ns <= decision.affected_service_ns
    assert decision.fixed_environment_lower_ns.value <= ship_exec.trace.span_ns

    # Multi-stream and multi-replica windows cannot be summed: region service strictly equals interval union.
    s1_all = tuple(op.occurrence_key for _, ops in ship_plan.kernels_by_rank for op in ops if op.stream_id == 1)
    s0_moe = tuple(
        op.occurrence_key for _, ops in ship_plan.kernels_by_rank for op in ops
        if op.stream_id == 0 and any(tok in op.occurrence_key[3] for tok in ("router", "topk", "dispatch", "expert"))
    )
    regions = {
        "s0_moe": s0_moe, "s1_all": s1_all, "s0_plus_s1": s0_moe + s1_all,
        "r0_s1": tuple(k for k in s1_all if k[0] == 0), "r1_s1": tuple(k for k in s1_all if k[0] == 1),
    }
    scored = {name: assess_candidate(ship_exec, DecisionCandidate(name, keys), target_ns=ship_exec.trace.span_ns,
                                     baseline_plan=Slot.of(ship_plan))
              for name, keys in regions.items()}
    for name in ("s0_moe", "s1_all", "s0_plus_s1"):
        assert scored[name].affected_service_ns == _exact_union_ns(ship_exec, regions[name])
    assert scored["s0_plus_s1"].affected_service_ns < scored["s0_moe"].affected_service_ns + scored["s1_all"].affected_service_ns
    assert scored["s1_all"].affected_service_ns < scored["r0_s1"].affected_service_ns + scored["r1_s1"].affected_service_ns
    assert scored["s1_all"].affected_critical_ns == 0 < scored["s1_all"].affected_service_ns


def test_public_compare_modeling_mso_subadditivity_and_shared_expert_visibility() -> None:
    # Shared experts can leave the critical path while the two streams
    # still compete for the same pipes and pay synchronization costs.
    req = DecodeRequest(bs=16, ctx=4096)
    overlapped, serial = _qwen_case(16, quant="w8a8_mxfp8", mso=True), _qwen_case(16, quant="w8a8_mxfp8", mso=False)
    result = compare_modeling_specs(
        overlapped, req, alternatives=(("serial", serial),), target_reduction_pct=10,
        local_fusion=False, local_trials=True,
    )
    for step in (result.baseline, *(row.step for row in result.trials)):
        assert sum(ns for _, ns in step.by_resource_ns) == step.span_ns
        assert sum(item.critical_ns for item in step.hotspots) + step.unattributed_ns == step.span_ns
    trials = {row.step.name: row for row in result.trials}
    mso_retile, serial_only, serial_retile = trials["baseline+retile_mn"], trials["serial"], trials["serial+retile_mn"]
    shared = next(item for item in result.screens if item.name == "component/shared_expert")
    assert shared.affected_service_ns > 0 and shared.affected_critical_ns == 0
    assert len(result.baseline.streams) == 2 and len(serial_only.step.streams) == 1
    assert mso_retile.decision.net_gain_ns.value == result.baseline.span_ns - mso_retile.step.span_ns > 0
    for single, dual in ((serial_only.step, result.baseline), (serial_retile.step, mso_retile.step)):
        assert single.fixed_work_lower_ns == dual.fixed_work_lower_ns
        delta = single.span_ns - dual.span_ns
        assert delta == single.gaps.total_ns - dual.gaps.total_ns
        assert 0 < abs(delta) < shared.affected_service_ns
    assert serial_only.decision.net_gain_ns.value == result.baseline.span_ns - serial_only.step.span_ns
    # Coupled dual-stream contention breaks additivity between local retiling and MSO scheduling.
    serial_retile_gain_ns = serial_only.step.span_ns - serial_retile.step.span_ns
    assert serial_retile_gain_ns > 0
    assert mso_retile.decision.net_gain_ns.value != serial_retile_gain_ns
    assert serial_retile.incremental_after_local.value.gain_ns == mso_retile.step.span_ns - serial_retile.step.span_ns
    assert serial_retile.incremental_after_local.value.gain_ns != serial_only.decision.net_gain_ns.value
