# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""G8f counterexamples: primitive table provenance, 950DT/950PR isolation, and p95 bounds."""

from __future__ import annotations

import copy
from dataclasses import replace
from functools import lru_cache

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.ir.bindings import ModelingError
from mindie_agent.sim.ir.comparison import ModelingComparison
from mindie_agent.sim.ir.decision_contracts import DecisionCandidate, DecisionLimit
from mindie_agent.sim.ir.modeling_contracts import ModelingReport
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.modeling.bounds import build_bounds
from mindie_agent.sim.modeling.contracts import ModelingExecution
from mindie_agent.sim.modeling.decision import assess_candidate, screen_regions
from mindie_agent.sim.modeling.report_builder import record_plan_execution
from mindie_agent.sim.primitives.loader import load_primitives, resolve_primitive_rate
from mindie_agent.sim.primitives.schema import (
    PrimitiveTable,
    UncertaintyBand,
    compute_envelope_sha256,
    parse_primitive_table,
)
from mindie_agent.sim.schema.json_codec import FrozenJsonMapping
from mindie_agent.sim.spec import DecodeRequest, SimulationSpec
from tests.sim.modeling._helpers import (
    build_modeling_spec,
    compare_modeling_specs,
    compile_modeling_step,
    evaluate_modeling_spec,
    evaluate_step_spec,
)

pytestmark = pytest.mark.tier0
_MODE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_DT = "Ascend950DT_9582"
_PR = "Ascend950PR_9579"


@lru_cache(maxsize=4)
def _case(sku: str, admission: SimulationAdmissionMode = _MODE) -> SimulationSpec:
    return build_modeling_spec(
        "qwen3.6-35b-a3b",
        sku,
        layers=1,
        tp=1,
        dp=2,
        ep=2,
        quant="w8a8_mxfp8",
        concurrency=2,
        prompt_tokens=4096,
        output_tokens=128,
        moe_comm_mode="dynamic",
        installed_providers=("cann_ops_transformer",),
        fused_mc2=0,
        multistream_shared_expert=False,
        capture="full",
        stack_pin=StackReleasePin.ASCEND_NIGHTLY.value,
        admission_mode=admission,
    )


def _request() -> DecodeRequest:
    return DecodeRequest(bs=2, ctx=4096)


@lru_cache(maxsize=4)
def _scaled_hbm_table(factor: float) -> PrimitiveTable:
    base = load_primitives(_DT)
    raw = copy.deepcopy(base.to_envelope_dict())
    metrics = raw["primitives"]["P01_datacopy"]["metrics"]
    for metric in ("hbm_read_bytes_per_s", "hbm_write_bytes_per_s"):
        band = metrics[metric]
        for stat in ("p05", "p50", "p95", "p99", "trimmed_mean"):
            if stat in band and band[stat] is not None:
                band[stat] = band[stat] * factor
    raw["envelope_sha256"] = compute_envelope_sha256(raw)
    return parse_primitive_table(raw, source=base.source)


@lru_cache(maxsize=4)
def _dt_recorded(factor: float | None) -> tuple[PhysicalKernelPlan, ModelingExecution]:
    table = load_primitives(_DT) if factor is None else _scaled_hbm_table(factor)
    plan = compile_modeling_step(_case(_DT), _request(), primitive_table=table).physical_plan
    _, execution = record_plan_execution(plan, "model")
    return plan, execution


@lru_cache(maxsize=2)
def _dt_report(factor: float | None) -> ModelingReport:
    table = load_primitives(_DT) if factor is None else _scaled_hbm_table(factor)
    return evaluate_modeling_spec(_case(_DT), _request(), primitive_table=table)


@lru_cache(maxsize=2)
def _dt_compare(factor: float | None) -> ModelingComparison:
    table = load_primitives(_DT) if factor is None else _scaled_hbm_table(factor)
    return compare_modeling_specs(_case(_DT), _request(), target_reduction_pct=10, local_fusion=False, primitive_table=table)


def test_950dt_and_950pr_calibration_isolation_and_p19_gap() -> None:
    dt, pr = load_primitives(_DT), load_primitives(_PR)
    dt_uncalibrated = tuple(sorted(k for k, cell in dt.primitives.items() if cell.status != "calibrated"))
    assert dt.provenance.calibrated and dt_uncalibrated == ()
    assert dt.cell("P19_direct_peer_window").status == "calibrated"
    assert resolve_primitive_rate(dt, "P19_direct_peer_window", "status_sync_ns") == (2064.435547, ())

    assert not pr.provenance.calibrated and pr.warnings == ("uncalibrated_physics_scaled_sku",)
    assert all(cell.status == "unmeasured" for cell in pr.primitives.values())
    with pytest.raises(ModelingError, match="primitive_table_uncalibrated"):
        load_primitives(_PR, require_calibrated=True)
    with pytest.raises(ModelingError, match="primitive_unmeasured_requires_declaration:P01_datacopy"):
        resolve_primitive_rate(pr, "P01_datacopy", "hbm_read_bytes_per_s")
    with pytest.raises(ModelingError, match="primitive_unmeasured_requires_declaration:P19_direct_peer_window"):
        resolve_primitive_rate(pr, "P19_direct_peer_window", "status_sync_ns")

    req = _request()
    dt_comp = _dt_compare(None)
    pr_comp = compare_modeling_specs(_case(_PR), req, target_reduction_pct=10, local_fusion=False)
    assert dt_comp.baseline.table_sku == _DT and (dt_comp.baseline.calibrated, dt_comp.baseline.primitives) == (20, 20)
    assert dt_comp.baseline.table_sha256 == dt.envelope_sha256
    assert dt_comp.baseline.effective_table_sha256 == dt.canonical_envelope_sha256()

    assert pr_comp.baseline.table_sku == _DT and (pr_comp.baseline.calibrated, pr_comp.baseline.primitives) == (0, 20)
    assert pr_comp.baseline.table_sha256 == dt.envelope_sha256
    assert pr_comp.baseline.effective_table_sha256 == dt.canonical_envelope_sha256()
    assert all(not screen.empirical for screen in pr_comp.screens)
    with pytest.raises(ModelingError, match="sync_latency_unpriced:P13_crosscore_sync"):
        compare_modeling_specs(_case(_PR), req, target_reduction_pct=10, local_fusion=False, primitive_table=pr)

    with pytest.raises(ModelingError, match=f"primitive_table_sku_mismatch:{_PR}:{_DT}"):
        compare_modeling_specs(_case(_DT), req, target_reduction_pct=10, local_fusion=False, primitive_table=pr)
    cert = SimulationAdmissionMode.CERTIFIED_SHIPPING
    with pytest.raises(ModelingError, match="five_tuple_not_certified"):
        compare_modeling_specs(_case(_PR, cert), _request(), target_reduction_pct=10, local_fusion=False)


def test_950pr_explicit_dt_transfer_must_not_claim_calibrated_label() -> None:
    dt = load_primitives(_DT)
    result = compare_modeling_specs(_case(_PR), _request(), target_reduction_pct=10, local_fusion=False, primitive_table=dt)
    assert result.baseline.calibrated == 0
    assert all(not screen.empirical for screen in result.screens)


def test_950pr_default_sealed_table_matches_bound_rate_overlay() -> None:
    case, req = _case(_PR), _request()
    plan = compile_modeling_step(case, req).physical_plan
    comp = compare_modeling_specs(case, req, target_reduction_pct=10, local_fusion=False)
    explicit = compare_modeling_specs(case, req, target_reduction_pct=10, local_fusion=False, primitive_table=load_primitives(_DT))
    assert plan.hardware_env.rate_overlay.value.envelope_sha256 == comp.baseline.effective_table_sha256
    assert comp.baseline.span_ns == explicit.baseline.span_ns
    assert comp.baseline.calibrated == 0
    assert all(not screen.empirical for screen in comp.screens)


def test_explicit_and_effective_table_digests_track_custom_table() -> None:
    dt, custom = load_primitives(_DT), _scaled_hbm_table(0.5)
    assert dt.envelope_sha256 != dt.canonical_envelope_sha256()
    assert custom.envelope_sha256 != dt.envelope_sha256
    assert custom.canonical_envelope_sha256() != dt.canonical_envelope_sha256()
    assert custom.envelope_sha256 != custom.canonical_envelope_sha256()

    orig, cust = _dt_compare(None).baseline, _dt_compare(0.5).baseline
    assert orig.table_sha256 == dt.envelope_sha256 and orig.effective_table_sha256 == dt.canonical_envelope_sha256()
    assert cust.table_sha256 == custom.envelope_sha256 != orig.table_sha256
    assert cust.effective_table_sha256 == custom.canonical_envelope_sha256() != orig.effective_table_sha256
    assert cust.table_sha256 != cust.effective_table_sha256 and cust.span_ns > orig.span_ns

    rep_orig, rep_cust = _dt_report(None), _dt_report(0.5)
    assert rep_orig.primitive_table_sha256 == dt.envelope_sha256
    assert rep_cust.primitive_table_sha256 == custom.envelope_sha256 != rep_orig.primitive_table_sha256
    case, req = _case(_DT), _request()
    step_orig = evaluate_step_spec(case, req, primitive_table=dt)
    step_cust = evaluate_step_spec(case, req, primitive_table=custom)
    assert step_orig.physical_plan.hardware_env.rate_overlay.value.envelope_sha256 == dt.canonical_envelope_sha256()
    assert (
        step_cust.physical_plan.hardware_env.rate_overlay.value.envelope_sha256
        == custom.canonical_envelope_sha256()
        != step_orig.physical_plan.hardware_env.rate_overlay.value.envelope_sha256
    )


def test_split_declared_vs_effective_digest_and_tamper_rejection() -> None:
    dt, custom = load_primitives(_DT), _scaled_hbm_table(0.5)
    case, req = _case(_DT), _request()
    orig, cust = _dt_compare(None).baseline, _dt_compare(0.5).baseline
    split = replace(dt, primitives=custom.primitives, _envelope=FrozenJsonMapping())
    comp_split = compare_modeling_specs(case, req, target_reduction_pct=10, local_fusion=False, primitive_table=split)
    assert comp_split.baseline.table_sha256 == dt.envelope_sha256
    assert comp_split.baseline.effective_table_sha256 == custom.canonical_envelope_sha256() != orig.effective_table_sha256
    assert comp_split.baseline.span_ns == cust.span_ns

    comp_ctrl = compare_modeling_specs(
        case, req, alternatives=(("ctrl", case),), target_reduction_pct=10, local_fusion=False, primitive_table=dt,
    )
    trial = comp_ctrl.trials[0]
    with pytest.raises(ModelingError, match="comparison_primitive_table_mismatch"):
        replace(comp_ctrl, trials=(replace(trial, step=replace(trial.step, table_sha256=cust.table_sha256)),))
    with pytest.raises(ModelingError, match="comparison_primitive_table_mismatch"):
        replace(comp_ctrl, trials=(
            replace(trial, step=replace(trial.step, effective_table_sha256=cust.effective_table_sha256)),
        ))


def test_replaced_primitive_table_must_not_seal_stale_envelope_digest() -> None:
    dt, custom = load_primitives(_DT), _scaled_hbm_table(0.5)
    mutated = replace(dt, primitives=custom.primitives)
    assert mutated.envelope_sha256 == dt.envelope_sha256
    assert mutated.canonical_envelope_sha256() == custom.canonical_envelope_sha256() != dt.canonical_envelope_sha256()
    comp = compare_modeling_specs(_case(_DT), _request(), target_reduction_pct=10, local_fusion=False, primitive_table=mutated)
    assert comp.baseline.span_ns > _dt_report(None).bounds.t_sim_ns
    assert comp.baseline.effective_table_sha256 == mutated.canonical_envelope_sha256()


def test_assess_candidate_must_reject_effective_table_drift_with_same_envelope_sha() -> None:
    dt, custom = load_primitives(_DT), _scaled_hbm_table(0.5)
    split = replace(dt, primitives=custom.primitives, _envelope=FrozenJsonMapping())
    _, ex_orig = _dt_recorded(None)
    plan_split = compile_modeling_step(_case(_DT), _request(), primitive_table=split).physical_plan
    _, ex_split = record_plan_execution(plan_split, "model")
    region = tuple(leaf.program.occurrence_key for leaf in ex_orig.trace.leaves if leaf.program.family == "grouped_moe")
    with pytest.raises(ModelingError, match="decision_primitive_table_mismatch"):
        assess_candidate(
            ex_orig, DecisionCandidate("drift", region), target_ns=ex_orig.trace.span_ns, trial=Slot.of(ex_split),
        )


def test_empirical_p95_never_inflates_hard_bounds_or_triggers_hard_pruning() -> None:
    for raw_band, pattern in (
        ({"p95": 1e12}, "uncertainty_band_capacity_required"),
        ({"p05": 0.9e12, "p50": 1e12, "p95": 1.1e12, "p99": 1.2e12, "cv_pct": 1.0, "n_samples": 10},
         "uncertainty_band_capacity_required"),
        ({"certified_upper_capacity": 1.0e12, "p05": 0.9e12, "p50": 0.95e12, "p95": 1.05e12, "p99": 1.1e12,
          "cv_pct": 1.0, "n_samples": 10}, "uncertainty_band_upper_below_p99"),
    ):
        with pytest.raises(ModelingError, match=pattern):
            UncertaintyBand.from_mapping(raw_band)

    rep_orig, rep_slow = _dt_report(None), _dt_report(0.1)
    assert rep_slow.bounds.t_sim_ns > rep_orig.bounds.t_sim_ns * 2
    assert rep_slow.bounds.l_hw_global_ns == rep_orig.bounds.l_hw_global_ns

    plan_slow, ex_slow = _dt_recorded(0.1)
    non_vec = tuple(leaf.program.occurrence_key for leaf in ex_slow.trace.leaves if leaf.program.family != "vector")
    probe, = screen_regions(
        ex_slow, (DecisionCandidate("non-vector", non_vec),), target_ns=ex_slow.trace.span_ns, baseline_plan=plan_slow,
    )
    hard_lb = probe.hard_lower_ns.value
    assert max(item.at_p95_ns.value for item in probe.empirical) > hard_lb * 10
    at_lb, = screen_regions(
        ex_slow, (DecisionCandidate("non-vector", non_vec),), target_ns=hard_lb, baseline_plan=plan_slow,
    )
    assert not at_lb.prunable
    assert all(cut.upper_evidence_ref.startswith("sku:") for cut in at_lb.hard_evidence.value.cuts)


def test_missing_hard_capacity_never_falls_back_to_empirical_p95() -> None:
    plan_slow, _ = _dt_recorded(0.1)
    hw = plan_slow.hardware_env
    hw_no_hbm = replace(hw, microarch=Slot.of(replace(
        hw.microarch.value,
        pipe_rate_contracts=tuple(c for c in hw.microarch.value.pipe_rate_contracts if c.pipe.value != "hbm"),
    )))
    _, ex_no_hbm = record_plan_execution(replace(plan_slow, hardware_env=hw_no_hbm), "model")
    bounds_no_hbm = build_bounds(ex_no_hbm)
    hbm_rows = [row for row in bounds_no_hbm.resources if row.resource.value.endswith((":hbm_read", ":hbm_write"))]
    assert hbm_rows and all(row.hardware_ns == 0 and row.capacity_source == "unproven" for row in hbm_rows)
    assert bounds_no_hbm.l_hw_global_ns < _dt_report(0.1).bounds.l_hw_global_ns

    overclock = replace(
        hw_no_hbm,
        observed_clock=Slot.of(replace(
            hw.observed_clock.value, observed_clock_mhz=hw.observed_clock.value.nominal_clock_mhz * 1.1,
        )),
    )
    plan_bare = replace(plan_slow, hardware_env=overclock)
    _, ex_bare = record_plan_execution(plan_bare, "model")
    assert build_bounds(ex_bare).l_hw_global_ns == 0
    grouped = tuple(leaf.program.occurrence_key for leaf in ex_bare.trace.leaves if leaf.program.family == "grouped_moe")
    bare_dec, = screen_regions(ex_bare, (DecisionCandidate("grouped", grouped),), target_ns=1, baseline_plan=plan_bare)
    assert DecisionLimit.NO_HARD_CAPACITY in bare_dec.limitations
    assert not bare_dec.hard_lower_ns.present and not bare_dec.hard_evidence.present and not bare_dec.prunable
    assert max(item.at_p95_ns.value for item in bare_dec.empirical) > 50_000
