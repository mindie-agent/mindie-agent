# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""G8a counterexamples for modeling bounds, L==T* thresholds, empirical isolation and Farkas LP."""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
from functools import lru_cache
from typing import Literal

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import modeling
from mindie_agent.sim.hub.evaluator import replay_resident_phases
from mindie_agent.sim.hub.hardware_env import sku_capacity_contracts
from mindie_agent.sim.ir import ceiling_ir as cir
from mindie_agent.sim.ir.bindings import ModelingError, ObservedClockSpec, OccurrenceKey
from mindie_agent.sim.ir.decision_contracts import DecisionCandidate, DecisionLimit
from mindie_agent.sim.ir.logical_graph import LogicalModelGraph
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.modeling.decision import assess_candidate, screen_regions
from mindie_agent.sim.modeling.decision_bounds import _capacities
from mindie_agent.sim.modeling.fusion_finder import _discover
from mindie_agent.sim.modeling.report_builder import record_plan_execution
from mindie_agent.sim.primitives.loader import CalibratedRateOverlay, load_primitives
from mindie_agent.sim.primitives.schema import (
    PrimitiveTable,
    compute_envelope_sha256,
    parse_primitive_table,
)
from mindie_agent.sim.spec import DecodeRequest, SimulationSpec
from tests.sim.modeling._helpers import (
    build_modeling_spec,
    compare_modeling_specs,
    compile_modeling_step,
)

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


def _decode_req(dp: int = 1) -> DecodeRequest:
    return DecodeRequest(bs=dp, ctx=16)


@lru_cache(maxsize=8)
def _dense_case(
    quant: str, *, layers: int = 2, tp: int = 1, dp: int = 1, capture: str = "full", hardware: str = "A5",
    hccl_mode: Literal["AIV", "CCU_SCHED", "AI_CPU"] | None = None,
) -> SimulationSpec:
    spec = build_modeling_spec(
        "qwen3-32b",
        hardware,
        layers=layers,
        tp=tp,
        dp=dp,
        quant=quant,
        capture=capture,
        concurrency=dp if dp > 1 else None,
        admission_mode=_PROBE,
    )
    return spec.with_env(hccl_op_expansion_mode=hccl_mode) if hccl_mode is not None else spec


@lru_cache(maxsize=8)
def _compiled(
    quant: str, *, layers: int = 2, tp: int = 1, dp: int = 1, capture: str = "full", hardware: str = "A5",
    hccl_mode: Literal["AIV", "CCU_SCHED", "AI_CPU"] | None = None,
) -> tuple[LogicalModelGraph, PhysicalKernelPlan, modeling.ModelingExecution]:
    spec = _dense_case(quant, layers=layers, tp=tp, dp=dp, capture=capture, hardware=hardware, hccl_mode=hccl_mode)
    compiled = compile_modeling_step(spec, _decode_req(dp))
    graph, plan = compiled.logical_graph, compiled.physical_plan
    _, execution = record_plan_execution(plan, "model")
    return graph, plan, execution


def _ffn_keys(execution: modeling.ModelingExecution) -> tuple[OccurrenceKey, ...]:
    return tuple(
        leaf.program.occurrence_key for leaf in execution.trace.leaves
        if "gate_up" in leaf.program.occurrence_key[3] or "down" in leaf.program.occurrence_key[3]
    )


def _degraded_table() -> PrimitiveTable:
    orig = load_primitives("Ascend950DT_9582")
    raw = orig.to_envelope_dict()
    for cell in raw["primitives"].values():
        groups = [cell.get("metrics", {}), *(m for m in cell.get("modes", {}).values() if isinstance(m, dict))]
        for mapping in groups:
            for band in mapping.values():
                if isinstance(band, dict) and band.get("bound_kind") == "rate_upper" and "p50" in band:
                    for stat in ("p05", "p50", "p95", "p99", "trimmed_mean"):
                        if stat in band:
                            band[stat] = band[stat] * 0.1
                    band["certified_upper_capacity"] = band.get("p99", band["p50"])
    raw["envelope_sha256"] = compute_envelope_sha256(raw)
    return parse_primitive_table(raw, source=orig.source)


def test_quantization_workload_drop_beats_baseline_fixed_bound_without_false_pruning() -> None:
    """Invariant 1 (quantization): w4a4_mxfp4 beats bf16 fixed-work L_hw; retained bounds never prune it."""
    g_bf16, p_bf16, ex_bf16 = _compiled("bf16", layers=10, tp=1)
    g_fp4, p_fp4, ex_fp4 = _compiled("w4a4_mxfp4", layers=10, tp=1)
    bf16_fixed_lb, fp4_span = modeling.build_bounds(ex_bf16).l_hw_global_ns, ex_fp4.trace.span_ns
    assert bf16_fixed_lb > fp4_span > 0

    ops_bf16 = {op.occurrence_key: op for _, ops in p_bf16.kernels_by_rank for op in ops}
    ops_fp4 = {op.occurrence_key: op for _, ops in p_fp4.kernels_by_rank for op in ops}
    affected = tuple(key for key, op in ops_bf16.items() if op != ops_fp4.get(key))
    assert affected

    dec = assess_candidate(
        ex_bf16, DecisionCandidate("quant_w4a4", affected), target_ns=fp4_span,
        baseline_plan=Slot.of(p_bf16), trial=Slot.of(ex_fp4), trial_plan=Slot.of(p_fp4),
    )
    assert dec.hard_lower_ns.value < bf16_fixed_lb and dec.hard_lower_ns.value <= fp4_span
    assert dec.fixed_environment_lower_ns.value <= fp4_span and dec.target_margin_ns.value == 0
    assert not dec.prunable and not dec.conditionally_prunable

    scr, = screen_regions(ex_bf16, (DecisionCandidate("quant_region", affected),), target_ns=fp4_span, baseline_plan=p_bf16)
    assert scr.hard_lower_ns.value <= fp4_span and scr.fixed_environment_lower_ns.value <= fp4_span
    assert not scr.prunable and not scr.conditionally_prunable

    trial = modeling.OptimizationTrial(modeling.OptimizationKind.QUANTIZATION, p_fp4, g_fp4)
    report = modeling.build_modeling_report(ex_bf16, replay=Slot.of(modeling.ModelingReplay(p_bf16, g_bf16, "model", (trial,), discover=False)))
    opp, = report.optimization_opportunities
    assert opp.kind == modeling.OptimizationKind.QUANTIZATION and opp.after_ns == fp4_span < report.bounds.l_hw_global_ns


def test_fusion_and_topology_workload_changes_cannot_inherit_old_fixed_bound() -> None:
    """Invariant 1 (fusion & topology): resident fusion, compare_modeling and TP/DP swap never falsely prune."""
    graph, plan, base = _compiled("bf16", layers=1, tp=2, capture="none", hccl_mode="AIV")
    first, second = plan.kernels_by_rank[0][1][:2]
    pair_keys = (first.occurrence_key, second.occurrence_key)
    sealed = tuple(
        (leaf.program.occurrence_key, replace(leaf.program, hbm_bus_policy="l2_bypass"))
        for leaf in base.trace.leaves if leaf.program.occurrence_key in set(pair_keys)
    )
    direct_plan = replace(plan, sealed_leaf_programs=sealed)
    _, ex_direct = record_plan_execution(direct_plan, "model")
    pair, = _discover(ex_direct, modeling.ModelingReplay(direct_plan, graph, "model"))
    fused_span, _ = replay_resident_phases(direct_plan, (pair.program,))
    assert 0 < fused_span < ex_direct.trace.span_ns
    fused_scr, = screen_regions(ex_direct, (DecisionCandidate("resident_fuse", pair_keys),), target_ns=fused_span, baseline_plan=direct_plan)
    assert fused_scr.hard_lower_ns.value <= fused_span and fused_scr.fixed_environment_lower_ns.value <= fused_span
    assert not fused_scr.prunable and not fused_scr.conditionally_prunable

    cmp = compare_modeling_specs(
        _dense_case("bf16", layers=1, tp=2, capture="none"), _decode_req(),
        alternatives=(("full_graph", _dense_case("bf16", layers=1, tp=2, capture="full")),),
        target_reduction_pct=1, local_fusion=True,
    )
    trial, = cmp.trials
    assert cmp.baseline.resident.present and trial.step.span_ns < cmp.baseline.span_ns
    assert not trial.decision.prunable and not trial.decision.conditionally_prunable

    _, plan_dp2, ex_dp2 = _compiled("bf16", layers=1, tp=1, dp=2, capture="none", hccl_mode="AIV")
    assert modeling.build_bounds(ex_dp2).l_hw_global_ns > base.trace.span_ns > 0
    all_dp2 = tuple(leaf.program.occurrence_key for leaf in ex_dp2.trace.leaves)
    with pytest.raises(ModelingError, match="decision_trial_(workload|environment)_mismatch"):
        assess_candidate(
            ex_dp2, DecisionCandidate("topo_swap", all_dp2), target_ns=base.trace.span_ns,
            baseline_plan=Slot.of(plan_dp2), trial=Slot.of(base), trial_plan=Slot.of(plan),
        )


def test_exact_equality_and_fractional_floor_never_falsely_prune() -> None:
    """Invariant 2: L == T* never excludes, fractional W/C floors down, and added_cost_ns never hard-prunes."""
    _, plan, execution = _compiled("bf16", layers=2, tp=1)
    ffn = _ffn_keys(execution)
    cand = DecisionCandidate("ffn_cut", ffn)
    probe, = screen_regions(execution, (cand,), target_ns=execution.trace.span_ns, baseline_plan=plan)
    proof, caps = probe.hard_evidence.value, _capacities(plan.hardware_env)
    fractional = 0
    for cut in proof.cuts:
        exact = Fraction(cut.work) * caps[cut.resource.value].unit_ns
        assert cut.lower_ns == exact.numerator // exact.denominator
        if exact.denominator > 1:
            fractional += 1
            assert cut.lower_ns < exact
    assert fractional >= 4 and proof.lower_ns == proof.path_ns > proof.certificate.farkas.lower_bound_ns

    l_hard, l_fixed = probe.hard_lower_ns.value, probe.fixed_environment_lower_ns.value
    at_hard, = screen_regions(execution, (cand,), target_ns=l_hard, baseline_plan=plan)
    below_hard, = screen_regions(execution, (cand,), target_ns=l_hard - 1, baseline_plan=plan)
    assert not at_hard.prunable and at_hard.required_efficiency.value == 1.0 and below_hard.prunable
    at_fixed, = screen_regions(execution, (cand,), target_ns=l_fixed, baseline_plan=plan)
    below_fixed, = screen_regions(execution, (cand,), target_ns=l_fixed - 1, baseline_plan=plan)
    assert not at_fixed.conditionally_prunable and below_fixed.conditionally_prunable

    with_cost, = screen_regions(execution, (DecisionCandidate("ffn_cost", ffn, added_cost_ns=100),), target_ns=l_hard, baseline_plan=plan)
    assert not with_cost.prunable and with_cost.required_efficiency.value > 1.0
    no_budget, = screen_regions(execution, (DecisionCandidate("ffn_zero", ffn, added_cost_ns=l_hard),), target_ns=l_hard, baseline_plan=plan)
    assert not no_budget.prunable and DecisionLimit.NO_TARGET_BUDGET in no_budget.limitations and not no_budget.required_efficiency.present


def test_empirical_rates_and_uncertified_ceilings_never_hard_prune() -> None:
    """Invariant 3: degraded P05..P99, slow overlay, empirical refs, boost clock and derived SKUs never hard-prune."""
    case = _dense_case("bf16", layers=1, tp=1, capture="full")
    _, nom_plan, nom_ex = _compiled("bf16", layers=1, tp=1, capture="full")
    cand = DecisionCandidate("ffn", _ffn_keys(nom_ex))

    slow_plan = compile_modeling_step(case, _decode_req(), primitive_table=_degraded_table()).physical_plan
    _, slow_ex = record_plan_execution(slow_plan, "model")
    assert slow_ex.trace.span_ns > 5 * nom_ex.trace.span_ns
    slow_scr, = screen_regions(slow_ex, (cand,), target_ns=nom_ex.trace.span_ns, baseline_plan=slow_plan)
    assert slow_scr.conditionally_prunable and not slow_scr.prunable and slow_scr.hard_lower_ns.value < nom_ex.trace.span_ns
    assert all(cut.upper_evidence_ref.startswith("sku:") for cut in slow_scr.hard_evidence.value.cuts)

    hw = nom_plan.hardware_env
    overlay = hw.rate_overlay.value
    slow_ov = CalibratedRateOverlay(
        overlay.sku, overlay.cann_version, overlay.envelope_sha256,
        tuple((entry.name, entry.rate_per_s * 0.1) for entry in overlay.rate_entries),
    )
    assert {c.pipe.value: c.physical_upper_rate for c in sku_capacity_contracts(hw)} == {
        c.pipe.value: c.physical_upper_rate for c in sku_capacity_contracts(replace(hw, rate_overlay=Slot.of(slow_ov)))
    }

    arch = hw.microarch.value
    emp_refs = tuple(replace(c, upper_evidence_ref=f"empirical:p50:{c.pipe.value}") for c in arch.pipe_rate_contracts)
    emp_plan = replace(nom_plan, hardware_env=replace(hw, microarch=Slot.of(replace(arch, pipe_rate_contracts=emp_refs))))
    _, emp_ex = record_plan_execution(emp_plan, "model")
    non_vec = tuple(leaf.program.occurrence_key for leaf in emp_ex.trace.leaves if leaf.program.family != "vector")
    emp_scr, = screen_regions(emp_ex, (DecisionCandidate("non_vec", non_vec),), target_ns=1, baseline_plan=emp_plan)
    assert DecisionLimit.NO_HARD_CAPACITY in emp_scr.limitations and not emp_scr.prunable

    nom_mhz = int(round(arch.nominal_clock_hz / 1e6))
    boost = ObservedClockSpec(observed_clock_mhz=int(nom_mhz * 1.2), nominal_clock_mhz=nom_mhz, calibration_clock_mhz=nom_mhz)
    boost_pipes = {c.pipe.value for c in sku_capacity_contracts(replace(hw, observed_clock=Slot.of(boost)))}
    assert not boost_pipes.intersection({"cube.bf16", "mte1", "mte2_aic", "mte2_aiv", "mte3", "fixpipe", "vector"})

    _, der_plan, der_ex = _compiled("bf16", layers=1, tp=2, hardware="Ascend950DT_425_96")
    assert not sku_capacity_contracts(der_plan.hardware_env)
    der_scr, = screen_regions(
        der_ex, (DecisionCandidate("first_op", (der_ex.trace.leaves[0].program.occurrence_key,)),),
        target_ns=1, baseline_plan=der_plan,
    )
    assert DecisionLimit.NO_HARD_CAPACITY in der_scr.limitations and not der_scr.prunable


def test_farkas_strong_duality_complementary_slackness_and_rounding_boundary() -> None:
    """Invariant 4a: dual feasibility, strong duality, complementary slackness, and near-integer floor."""
    harm = modeling.ResourceChoiceProgram(3, (0, 0, 0), (((5, 0, 0), (0, 7, 0), (0, 0, 11)),))
    h_cert, h_rep = modeling.solve_farkas_dual(harm)
    assert modeling.check_farkas_dual(harm, h_cert) and h_rep.lp_optimum_ns == Fraction(385, 167) and h_cert.lower_bound_ns == 2
    assert sum(h_cert.lambda_num) == h_cert.scale_d and all(v > 0 for v in h_cert.lambda_num)
    primal_y = (Fraction(77, 167), Fraction(55, 167), Fraction(35, 167))
    assert sum(primal_y) == 1
    for r in range(3):
        assert sum(primal_y[m] * harm.site_modes[0][m][r] for m in range(3)) == h_rep.lp_optimum_ns
    for m in range(3):
        assert sum(w * v for w, v in zip(h_cert.lambda_num, harm.site_modes[0][m], strict=True)) == h_cert.mu_num[0]

    coupled = modeling.ResourceChoiceProgram(2, (1, 0), (((4, 0), (0, 6), (5, 5)), ((2, 1), (1, 3), (10, 0))))
    c_cert, c_rep = modeling.solve_farkas_dual(coupled)
    assert modeling.check_farkas_dual(coupled, c_cert) and c_rep.lp_optimum_ns == Fraction(23, 5) and c_cert.lower_bound_ns == 4
    assert sum(w * v for w, v in zip(c_cert.lambda_num, (5, 5), strict=True)) > c_cert.mu_num[0]
    assert sum(w * v for w, v in zip(c_cert.lambda_num, (10, 0), strict=True)) > c_cert.mu_num[1]

    near = modeling.ResourceChoiceProgram(2, (0, 0), (((1000, 0), (0, 999)),))
    n_cert, n_rep = modeling.solve_farkas_dual(near)
    assert n_rep.lp_optimum_ns == Fraction(999_000, 1999) and n_cert.lower_bound_ns == 499
    assert modeling.check_farkas_dual(near, n_cert) and not modeling.check_farkas_dual(near, replace(n_cert, lower_bound_ns=500))

    degen = modeling.ResourceChoiceProgram(5, (0, 0, 0, 0, 0), (
        ((3, 0, 0, 0, 0), (0, 3, 0, 0, 0), (1, 1, 1, 0, 0)), ((0, 0, 3, 0, 0), (0, 0, 0, 3, 0), (0, 1, 1, 1, 0)),
        ((0, 0, 0, 0, 3), (3, 0, 0, 0, 0), (1, 0, 0, 1, 1)),
        ((2, 1, 0, 0, 0), (0, 2, 1, 0, 0), (0, 0, 2, 1, 0), (0, 0, 0, 2, 1), (1, 0, 0, 0, 2)),
    ))
    d_cert, d_rep = modeling.solve_farkas_dual(degen)
    assert modeling.check_farkas_dual(degen, d_cert) and d_rep.lp_optimum_ns == Fraction(12, 5) and d_cert.lower_bound_ns == 2


def test_farkas_and_dual_bound_certificate_reject_spurious_witnesses() -> None:
    """Invariant 4b: spurious Farkas and DualBoundCertificate witnesses are rejected."""
    prog = modeling.ResourceChoiceProgram(2, (0, 0), (((10, 0), (0, 10)), ((4, 0), (0, 4))))
    cert, _ = modeling.solve_farkas_dual(prog)
    assert cert.lower_bound_ns == 7 and modeling.check_farkas_dual(prog, cert)
    assert not modeling.check_farkas_dual(prog, replace(cert, scale_d=0))
    assert not modeling.check_farkas_dual(prog, replace(cert, scale_d=-2))
    assert not modeling.check_farkas_dual(prog, cir.FarkasCertificate(10, (6, 5), (50, 20), 7))
    assert not modeling.check_farkas_dual(prog, cir.FarkasCertificate(10, (-1, 11), (0, 0), 0))
    assert not modeling.check_farkas_dual(prog, replace(cert, mu_num=(cert.mu_num[0] - 1, cert.mu_num[1] + 1)))
    assert not modeling.check_farkas_dual(modeling.ResourceChoiceProgram(2, (0, 0), ((),)), cir.FarkasCertificate(1, (1, 0), (0,), 0))

    dag = cir.EventDagSpec((10, 5), (cir.DagEdge(0, 1, 2),))
    joint = cir.DualBoundCertificate(cert, (0,), 1, 17)
    assert modeling.check_bound_certificate(prog, dag, joint)
    assert not modeling.check_bound_certificate(prog, dag, replace(joint, l_star_lean_ns=18))
    assert not modeling.check_bound_certificate(prog, dag, replace(joint, l_star_lean_ns=16))
    assert not modeling.check_bound_certificate(prog, dag, replace(joint, l_star_lean_ns=True))
    assert not modeling.check_bound_certificate(prog, cir.EventDagSpec((10, 5, 5), (cir.DagEdge(1, 2, 0), cir.DagEdge(2, 1, 0))), cir.DualBoundCertificate(cert, (), 0, 10))
    assert not modeling.check_bound_certificate(prog, cir.EventDagSpec((10, 5), (cir.DagEdge(0, 1, -1),)), cir.DualBoundCertificate(cert, (), 0, 10))
    assert not modeling.check_bound_certificate(prog, cir.EventDagSpec((10, -1), ()), cir.DualBoundCertificate(cert, (), 0, 10))
    assert modeling.eval_checked_path(dag, (-1,), 1) is None
    assert modeling.eval_checked_path(cir.EventDagSpec((1, 1), (cir.DagEdge(0, 1, 0), cir.DagEdge(1, 0, 0))), (0, 1), 0) is None
