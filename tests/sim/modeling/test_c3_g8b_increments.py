# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""G8b counterexamples for local substitution matching, combined marginals, and signed costs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import lru_cache

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim import compare_modeling
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import ModelingError
from mindie_agent.sim.ir.comparison import ResidentEdge, ResidentReplay
from mindie_agent.sim.ir.decision_contracts import DecisionCandidate, DecisionLimit
from mindie_agent.sim.ir.leaf_program import LeafStageSpec, PipePlacement
from mindie_agent.sim.ir.logical_graph import LogicalModelGraph
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.modeling.comparison import compare_plans
from mindie_agent.sim.modeling.contracts import ModelingExecution
from mindie_agent.sim.modeling.decision import assess_candidate, rank_candidates
from mindie_agent.sim.modeling.fusion_finder import _discover
from mindie_agent.sim.modeling.opportunity_engine import ModelingReplay, local_optimization_trials
from mindie_agent.sim.modeling.report_builder import record_plan_execution
from mindie_agent.sim.public.api_support import compile_origin_step
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.step import StepRequest

pytestmark = pytest.mark.tier0
_MODE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A5 = "Ascend950DT_9582"


@lru_cache(maxsize=6)
def _case_a3b(*, mode: int = 0, capture: str = "full") -> Case:
    return compose_case("qwen3.6-35b-a3b", _A5, options={
        "admission_mode": _MODE, "layers": 1, "tp": 1, "dp": 2, "ep": 2, "quant": "w8a8_mxfp8",
        "concurrency": 2, "prompt_tokens": 4096, "output_tokens": 128,
        "runtime_stack": "vllm_ascend", "moe_comm_mode": "dynamic",
        "installed_providers": ["cann_ops_transformer"], "enable_fused_mc2": mode,
        "multistream_overlap_shared_expert": False, "graph_capture_mode": capture,
        "stack_version": StackReleasePin.ASCEND_NIGHTLY.value,
    })


def _req_a3b() -> StepRequest:
    return StepRequest("decode", tokens=1, sequences=(1, 1), context=4096, scope="model", admission_mode=_MODE)


@lru_cache(maxsize=4)
def _compiled_a3b(*, mode: int = 0) -> tuple[LogicalModelGraph, PhysicalKernelPlan]:
    _, _, graph, plan = compile_origin_step(_case_a3b(mode=mode), _req_a3b())
    return graph, plan


@lru_cache(maxsize=4)
def _executed_a3b(*, mode: int = 0) -> tuple[PhysicalKernelPlan, ModelingExecution]:
    _, plan = _compiled_a3b(mode=mode)
    _, execution = record_plan_execution(plan, "model")
    return plan, execution


def _map_kernels(
    plan: PhysicalKernelPlan, fn: Callable[[PhysicalKernelOp], PhysicalKernelOp],
) -> PhysicalKernelPlan:
    return replace(plan, kernels_by_rank=tuple(
        (rank, tuple(fn(op) for op in ops)) for rank, ops in plan.kernels_by_rank
    ))


def test_local_substitution_mismatch_blocks_blind_increment_on_sig_rank_and_count() -> None:
    g0, p0 = _compiled_a3b()
    _, e0 = _executed_a3b()
    r0 = ModelingReplay(p0, g0, "model")
    trial0, = local_optimization_trials(e0, p0)

    # Hold baseline at rank-0-only retile (count=1, rank={0}) and vary one axis at a time:
    # 1) op signature (tile_n/tile_k), 2) rank set ({0}->{1} at count=1), 3) occurrence count (1->2).
    p_rank0 = replace(trial0, kernels=(trial0.kernels[1],)).apply(p0)
    p_rank1 = replace(trial0, kernels=(trial0.kernels[0],)).apply(p0)
    p_sig = _map_kernels(
        p_rank0,
        lambda op: replace(op, spec=replace(op.spec, tile_n=128, tile_k=128))
        if op.occurrence_key == (0, 0, 0, "s0.l0.router") and op.spec.kind == "matrix" else op,
    )
    iso = compare_plans(
        ModelingReplay(p_rank0, g0, "model"),
        (
            ("diff_sig", ModelingReplay(p_sig, g0, "model")),
            ("only_rank1", ModelingReplay(p_rank1, g0, "model")),
            ("count2", r0),
        ),
        target_reduction_pct=10, local_fusion=False, local_trials=True,
    )
    iso_rows = {row.step.name: row for row in iso.trials}
    base_loc = iso_rows["baseline+retile_mn"].local.value
    assert base_loc.changed_kernels == 1
    for name, expected_count in (("diff_sig", 1), ("only_rank1", 1), ("count2", 2)):
        loc_row = iso_rows[f"{name}+retile_mn"]
        assert loc_row.local.value.changed_kernels == expected_count
        assert loc_row.local.value.substitution_sha256 != base_loc.substitution_sha256
        assert not loc_row.incremental_after_local.present


def test_residency_edge_change_blocks_subtraction_while_zero_control_stays_zero() -> None:
    g0, p0 = _compiled_a3b()
    _, e0 = _executed_a3b()
    r0 = ModelingReplay(p0, g0, "model")
    arch = p0.hardware_env.microarch.value
    leaves0 = {leaf.program.occurrence_key: leaf.program for leaf in e0.trace.leaves}
    r1_gamma = (1, 0, 1, "s0.l0.norm2.gamma_shift")
    p_one = replace(p0, sealed_leaf_programs=((
        r1_gamma, replace(leaves0[r1_gamma], memory_delta=replace(leaves0[r1_gamma].memory_delta, ub_peak_bytes=arch.ub_bytes)),
    ),))
    res_comp = compare_plans(
        r0, (("same", r0), ("one_edge", ModelingReplay(p_one, g0, "model"))),
        target_reduction_pct=10, local_fusion=True, local_trials=True,
    )
    res_rows = {row.step.name: row for row in res_comp.trials}
    same, same_loc = res_rows["same"], res_rows["same+retile_mn"]
    assert same.decision.net_gain_ns.value == 0 and same.incremental_after_residency_ns.value == 0
    assert same_loc.incremental_after_local.value.gain_ns == 0
    assert same_loc.incremental_after_local.value.gain_with_residency_ns.value == 0
    one, one_loc = res_rows["one_edge"], res_rows["one_edge+retile_mn"]
    assert len(res_comp.baseline.resident.value.pairs) == 2 and len(one.step.resident.value.pairs) == 1
    assert not one.incremental_after_residency_ns.present
    assert one_loc.incremental_after_local.present and not one_loc.incremental_after_local.value.gain_with_residency_ns.present
    with pytest.raises(ModelingError, match="resident_intervention_mismatch"):
        replace(res_comp, trials=tuple(replace(one, incremental_after_residency_ns=Slot.of(0)) if t is one else t for t in res_comp.trials))


def test_collective_local_substitution_must_not_match_across_different_hccl_rank_sets() -> None:
    case = compose_case("qwen3-32b", _A5, options={
        "admission_mode": _MODE, "layers": 1, "tp": 2, "quant": "bf16",
        "runtime_stack": "vllm_ascend", "graph_capture_mode": "none",
    })
    request = StepRequest("decode", admission_mode=_MODE, tokens=1, context=16, scope="model")
    _, _, graph, plan = compile_origin_step(case, request)

    def with_aicpu(src: PhysicalKernelPlan, ranks: tuple[int, ...]) -> PhysicalKernelPlan:
        return _map_kernels(
            src,
            lambda op: replace(
                op, abi_binding=replace(op.abi_binding, hccl_expansion_mode=Slot.of("AI_CPU")),
                hccl_group=Slot.of(replace(op.hccl_group.value, ranks=ranks)),
            ) if op.spec.kind == "collective" and op.hccl_group.present else op,
        )

    p01, p02 = with_aicpu(plan, (0, 1)), with_aicpu(plan, (0, 2))
    p01.validate_executable_abis()
    p02.validate_executable_abis()
    assert p01.verify_work_conservation().value.is_clean and p02.verify_work_conservation().value.is_clean
    comp = compare_plans(
        ModelingReplay(p01, graph, "model"), (("alt_ranks", ModelingReplay(p02, graph, "model")),),
        target_reduction_pct=10, local_fusion=False, local_trials=True,
    )
    rows = {row.step.name: row for row in comp.trials}
    for kind in ("hccl_ccu_ms", "hccl_aiv"):
        alt = rows[f"alt_ranks+{kind}"]
        assert alt.local.value.substitution_sha256 != rows[f"baseline+{kind}"].local.value.substitution_sha256
        assert not alt.incremental_after_local.present


def test_resident_increment_must_not_match_when_resident_ub_unit_set_changes() -> None:
    g0, p0 = _compiled_a3b()
    _, e0 = _executed_a3b()
    r0 = ModelingReplay(p0, g0, "model")
    pair0 = _discover(e0, r0)[0]
    leaves = {leaf.program.occurrence_key: leaf.program for leaf in e0.trace.leaves}
    narrow_units = (0, 1)

    def restrict(stage: LeafStageSpec) -> LeafStageSpec:
        placements = tuple(
            replace(pl, units=narrow_units) if pl.pipe in {"mte3", "mte2_aiv"} else pl for pl in stage.placement
        )
        for access in stage.hbm_accesses:
            if access.copy_pipe in {"mte3", "mte2_aiv"} and not any(pl.pipe == access.copy_pipe for pl in placements):
                placements = (*placements, PipePlacement(access.copy_pipe, narrow_units))
        return replace(stage, placement=placements)

    sealed = tuple(
        (key, CanonicalOriginSpine.map_leaf_stages(leaves[key], restrict))
        for key in (pair0.program.producer.occurrence_key, pair0.program.consumer.occurrence_key)
    )
    p_narrow = replace(p0, sealed_leaf_programs=sealed)
    p_narrow.validate_executable_abis()
    assert p_narrow.verify_work_conservation().value.is_clean
    _, e_narrow = record_plan_execution(p_narrow, "model")
    r_narrow = ModelingReplay(p_narrow, g0, "model")
    assert _discover(e_narrow, r_narrow)[0].program.units == narrow_units != pair0.program.units

    comp = compare_plans(r0, (("narrow_ub_units", r_narrow),), target_reduction_pct=10, local_fusion=True, local_trials=False)
    row = comp.trials[0]
    assert comp.baseline.resident.value.pairs != row.step.resident.value.pairs
    assert not row.incremental_after_residency_ns.present


def test_combined_local_fusion_and_switch_marginals_preserve_zero_and_negative_signs() -> None:
    base, eager = _case_a3b(mode=0, capture="full"), _case_a3b(mode=0, capture="none")
    comp = compare_modeling(
        base, _req_a3b(), alternatives=(("eager", eager),),
        target_reduction_pct=10, local_fusion=True, local_trials=True,
    )
    rows = {row.step.name: row for row in comp.trials}
    ref_res, loc_ctrl = comp.baseline.resident.value, rows["baseline+retile_mn"]
    arm, combo = rows["eager"], rows["eager+retile_mn"]
    assert arm.decision.net_gain_ns.value == comp.baseline.span_ns - arm.step.span_ns < 0
    assert arm.incremental_after_residency_ns.value == ref_res.after_ns - arm.step.resident.value.after_ns < 0
    assert arm.incremental_after_residency_ns.value != arm.decision.net_gain_ns.value
    inc = combo.incremental_after_local.value
    assert inc.gain_ns == loc_ctrl.step.span_ns - combo.step.span_ns < 0
    assert inc.gain_ns != arm.decision.net_gain_ns.value
    assert inc.gain_with_residency_ns.value == (
        loc_ctrl.step.resident.value.after_ns - combo.step.resident.value.after_ns
    ) < 0
    edge = ResidentEdge("0:0:0:a", "0:0:0:b", "out", "ub", "ND", 4096)
    assert ResidentReplay(1000, 1000, (edge,), 0, 0, 4096, 0).gain_ns == 0
    assert ResidentReplay(1000, 1250, (edge,), -4096, 0, 4096, 0).gain_ns == -250


def test_signed_economics_when_added_cost_exceeds_replay_gain_and_target_budget() -> None:
    p0, e0 = _executed_a3b(mode=0)
    pm, em = _executed_a3b(mode=2)
    t0, t1 = e0.trace.span_ns, em.trace.span_ns
    gross = t0 - t1
    assert gross > 0
    ops0 = {op.occurrence_key: op for _, rank in p0.kernels_by_rank for op in rank}
    opsm = {op.occurrence_key: op for _, rank in pm.kernels_by_rank for op in rank}
    affected = tuple(k for k, op in ops0.items() if op != opsm.get(k))
    rev_affected = tuple(k for k, op in opsm.items() if op != ops0.get(k))
    target, c_over = t0 * 9 // 10, gross + 5_000

    def assess_m(name: str, cost: int, *, tgt: int = target):
        return assess_candidate(
            e0, DecisionCandidate(name, affected, added_cost_ns=cost),
            target_ns=tgt, baseline_plan=Slot.of(p0), trial=Slot.of(em), trial_plan=Slot.of(pm),
        )

    under, tie, over = assess_m("under", gross // 2), assess_m("tie", gross), assess_m("over", c_over)
    no_budget = assess_m("no_budget", target + 100)
    pending = assess_candidate(e0, DecisionCandidate("pending", affected, added_cost_ns=c_over), target_ns=target)
    assert tie.break_even_ns.value == gross > 0 and tie.net_gain_ns.value == 0
    assert tie.target_margin_ns.value == target - t1 - gross == target - t0 < 0
    assert over.break_even_ns.value == gross > 0 and over.net_gain_ns.value == t0 - t1 - c_over == -5_000 < 0
    assert over.target_margin_ns.value == target - t1 - c_over < 0
    assert over.required_efficiency.value == over.hard_lower_ns.value / (target - c_over)
    loose, exact = assess_m("loose", c_over, tgt=t1 + c_over + 500), assess_m("exact", c_over, tgt=t1 + c_over)
    assert loose.break_even_ns.value == gross > 0 and loose.net_gain_ns.value == -5_000 < 0
    assert loose.target_margin_ns.value == 500 and exact.target_margin_ns.value == 0
    assert DecisionLimit.NO_TARGET_BUDGET in no_budget.limitations and not no_budget.required_efficiency.present
    assert no_budget.break_even_ns.value == gross > 0 and no_budget.net_gain_ns.value == t0 - t1 - (target + 100) < 0
    assert no_budget.target_margin_ns.value == -t1 - 100 < 0
    slow = assess_candidate(
        em, DecisionCandidate("slow", rev_affected, added_cost_ns=2_000),
        target_ns=t1 * 9 // 10, baseline_plan=Slot.of(pm), trial=Slot.of(e0), trial_plan=Slot.of(p0),
    )
    assert slow.break_even_ns.value == t1 - t0 < 0 and slow.net_gain_ns.value == t1 - t0 - 2_000 < slow.break_even_ns.value < 0
    assert slow.target_margin_ns.value == (t1 * 9 // 10) - t0 - 2_000 < 0
    huge = assess_m("huge", over.affected_service_ns + 1_000)
    assert all(pt.net_gain_ns == pt.saved_service_ns - (over.affected_service_ns + 1_000) < 0 for pt in huge.sensitivity)
    assert [row.name for row in rank_candidates((pending, no_budget, over, tie, under))] == [
        "under", "tie", "over", "no_budget", "pending",
    ]
    with pytest.raises(ModelingError, match="decision_net_gain_invalid"):
        replace(over, net_gain_ns=Slot.of(0))
    with pytest.raises(ModelingError, match="decision_margin_invalid"):
        replace(over, target_margin_ns=Slot.of(0))
    with pytest.raises(ModelingError, match="decision_break_even_invalid"):
        replace(slow, break_even_ns=Slot.of(0))
