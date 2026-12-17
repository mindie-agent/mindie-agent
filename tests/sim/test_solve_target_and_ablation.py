# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression tests for solver track selection and the authoritative roofline."""
import json
from dataclasses import replace
from shlex import split

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.integrations.sim_launch import (
    decode_launch_winner,
    launch_winner_from_report,
    render_launch_winner,
    render_winner,
)
from mindie_agent.sim import solve
from mindie_agent.sim.schema.common import ModelingError

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

_MODEL = "qwen3-8b"
_HW = "a5"
_SCENARIO = dict(
    deployment_mode="colocated", num_devices=1, layers=1,
    prompt_tokens=32, output_tokens=1, ttft_slo_ms=20.0,
    max_sequences_per_dp=1, jobs=1,
)


@pytest.fixture(scope="module")
def _strict_target_solution():
    return solve.solve_deployment(
        _MODEL, _HW, admission_mode=_PROBE, **_SCENARIO, mode="modeling", target_track="target", allow_unbound_formula=False,
    )


@pytest.mark.case_timeout(90)
@pytest.mark.parametrize(("entrypoint", "kwargs"), [
    (solve.solve_deployment, {"mode": "modeling", "target_track": "target"}),
    (solve.solve_deployment, {"mode": "modeling", "target_track": "target", "allow_unbound_formula": True}),
])
def test_modeling_runs_the_target_sweep_and_committed_replay(entrypoint, kwargs, _strict_target_solution):
    result = entrypoint(_MODEL, _HW, admission_mode=_PROBE, **_SCENARIO, **kwargs)
    strict = _strict_target_solution

    assert result["feature_track"] == "target"
    assert result["mode"] == result["analysis_mode"] == "modeling"
    assert result["allow_unbound_formula"] is True
    comparison = result["iso_sla_comparison"]
    assert comparison["status"] == "compared"
    assert comparison["before"]["track"] == "shipping"
    assert comparison["after"]["track"] == "target"
    assert comparison["after"]["ttft_ms"] <= comparison["before"]["ttft_ms"]
    replay = comparison["after"]["replay"]
    assert replay["phase"] == "prefill"
    assert replay["step_ms"] == pytest.approx(comparison["after"]["ttft_ms"])
    strict_replay = strict["iso_sla_comparison"]["after"]["replay"]
    bounds = comparison["after"]["modeling"]
    assert bounds["origin_receipt_sha256"] == replay["origin_receipt_sha256"]
    assert bounds["physical_plan_sha256"] == replay["plan_sha256"] == strict_replay["plan_sha256"]
    assert bounds["t_sim_ns"] == pytest.approx(replay["step_ms"] * 1e6)
    assert 0 < bounds["l_hw_global_ns"] <= bounds["l_arch_practical_ns"] <= bounds["t_sim_ns"]


def test_bound_track_comparison_solves_both_tracks():
    result = solve.solve_deployment(
        _MODEL, _HW, admission_mode=_PROBE, **_SCENARIO, mode="simulation", compare_track="eager", target_track="proposed",
    )

    assert result["feature_track"] == "proposed"
    assert result["allow_unbound_formula"] is False
    comparison = result["iso_sla_comparison"]
    assert comparison["status"] == "compared"
    assert comparison["before"]["track"] == "eager"
    assert comparison["after"]["track"] == "proposed"
    assert comparison["before"]["ttft_ms"] != pytest.approx(comparison["after"]["ttft_ms"])
    assert comparison["after"]["replay"]["origin_receipt_sha256"] == result["serving_plan"]["winner_origin_sha256"]


def test_simulation_compare_track_alone_uses_that_track():
    from mindie_agent.sim.cli.parser import parse_cli_args

    result = solve.solve_deployment(_MODEL, _HW, admission_mode=_PROBE, **_SCENARIO, mode="simulation", compare_track="eager")

    assert result["feature_track"] == "eager"
    assert result["iso_sla_comparison"]["status"] == "single_plan"
    args = split(result["repro_cmd"])
    assert args[:3] == ["mindie", "sim", "ceiling"]
    assert args[args.index("--solve-mode") + 1] == "simulation"
    assert args[args.index("--admission-tier") + 1] == "structural_probe"
    assert {"--compare-track", "--target-track"}.isdisjoint(args)
    parsed = parse_cli_args(args[2:])
    assert parsed.command == "ceiling"
    assert parsed.solve_mode == "simulation"
    assert parsed.admission_tier == "structural_probe"


def test_unbound_formula_requires_target_track():
    with pytest.raises(ModelingError, match="unbound_formula_requires_target_track"):
        solve.solve_deployment(
            _MODEL, _HW, admission_mode=_PROBE, **_SCENARIO, mode="modeling", target_track="proposed", allow_unbound_formula=True,
        )






def test_infeasible_target_preserves_sla_witness():
    result = solve.solve_deployment(_MODEL, _HW, admission_mode=_PROBE, **{**_SCENARIO, "target_track": "target", "ttft_slo_ms": 1e-6})

    assert result["feasible"] is False
    comparison = result["iso_sla_comparison"]
    assert comparison["status"] == "infeasible"
    assert comparison["reason"] == result["infeasible_receipt"]["reason"] == "ttft_sla"
    assert comparison["after"]["sla_dimensions"][0]["status"] == "FAIL"
    assert "replay" not in comparison["after"]


def test_coupled_target_replays_the_selected_decode_role():
    result = solve.solve_deployment(_MODEL, _HW, admission_mode=_PROBE, **{
        **_SCENARIO, "target_track": "target", "deployment_mode": "pd_disaggregated", "num_devices": 2,
        "output_tokens": 8, "tpot_slo_ms": 50.0,
    })
    after = result["iso_sla_comparison"]["after"]
    assert after["winner_mode"] == "pd_disaggregated"
    assert after["decode_sizing_basis"] == "composed_track_sla_ramp"
    replay = after["replay"]
    assert replay["phase"] == "decode"
    assert replay["sla_dimension"]["metric"] == "tpot_ms"
    assert replay["sla_dimension"]["observed"] == pytest.approx(replay["step_ms"])
    assert replay["sla_dimension"]["status"] == "UNRESOLVED"
    assert replay["origin_receipt_sha256"] == after["modeling"]["origin_receipt_sha256"]


def test_ablation_and_export_preserve_hub_winner_roofline(tmp_path):
    baseline = solve.solve_deployment(_MODEL, _HW, admission_mode=_PROBE, **_SCENARIO, mode="simulation")
    assert {"--compare-track", "--target-track"}.isdisjoint(split(baseline["repro_cmd"]))
    workbook = tmp_path / "ablation.xlsx"
    analyzed = solve.solve_deployment(
        _MODEL, _HW, admission_mode=_PROBE, **_SCENARIO, mode="simulation", ablate_prs=True, xlsx_path=workbook,
    )

    assert analyzed["four_track_waterfall"]["waterfall"]["proposed"]["step_ms"] > 0
    assert workbook.is_file()
    roofline = baseline["bottleneck_roofline"]
    assert roofline["top_families"]
    assert analyzed["bottleneck_roofline"] == roofline
    assert roofline["step_ms"] == pytest.approx(analyzed["serving_plan"]["kpi_receipt"]["step_span_ns"] / 1e6)


@pytest.mark.case_timeout(90)
@pytest.mark.parametrize("quant", (None, "w4a8_mxfp"))
def test_qwen4_35b_solve_deployment_default_and_w4a8_mxfp_on_8x_a5(quant):
    from mindie_agent.sim.cli.parser import parse_cli_args

    result = solve.solve_deployment(
        "qwen4-35b-a3b",
        "a5",
        admission_mode=_PROBE,
        deployment_mode="colocated",
        num_devices=8,
        layers=2,
        prompt_tokens=128,
        output_tokens=16,
        tpot_slo_ms=50.0,
        max_sequences_per_dp=2,
        quant=quant,
        pinned_parallel={"dp": 8, "tp": 1, "ep": 8},
        jobs=1,
    )
    assert result["feasible"] is True
    assert result["domain_outcome"] == "ok"
    assert result["unresolved_candidates"] == 0
    argv = split(result["repro_cmd"])
    assert argv[:3] == ["mindie", "sim", "ceiling"]
    parsed = parse_cli_args(argv[2:])
    assert parsed.command == "ceiling"
    assert parsed.model == "qwen4-35b-a3b"
    assert parsed.num_devices == 8
    assert parsed.quant == quant


def test_infeasible_witness_priority_prefers_sla_and_gap_over_row0_static_oom():
    from mindie_agent.sim.ir.total_values import Metric, Slot
    from mindie_agent.sim.schema.common import UnmodeledCapabilityError
    from mindie_agent.sim.sweep.pd import (
        CapabilityGapEvidence,
        InfeasibleWitnessRecord,
        _build_deployment_outcome,
        _single_pool_sla_dimensions,
    )

    row0_oom = InfeasibleWitnessRecord("prefill_hbm_oom")
    error = UnmodeledCapabilityError(
        capability="executable_abi", entry="solve", code="executable_abi_unavailable", message="unavailable",
    )
    gap = CapabilityGapEvidence.capture(error)
    assert gap.to_wire() == error.to_dict()
    row_gap = InfeasibleWitnessRecord(error.code, capability_gap=Slot.of(gap))
    row_sla = InfeasibleWitnessRecord(
        "ttft_sla", sla_dimensions=_single_pool_sla_dimensions(999.0, 100.0, None, 50.0),
        ttft_ms=Metric.present(999.0), b_vram_max=8,
    )
    row_eval_err = InfeasibleWitnessRecord("invalid_quant_override:custom")

    out_sla, dimensions = _build_deployment_outcome(
        dep_norm="colocated", winner_row=None, witnesses=[row0_oom, row_gap, row_sla],
        recommended_case=None, prefill_case=None, decode_case=None,
        ttft=100.0, tpot=50.0,
    )
    assert out_sla.limiting_constraint == "ttft_sla"
    assert out_sla.verified_ttft_ms == Metric.present(999.0)
    assert out_sla.physical_b_vram_max == 8
    assert dimensions == row_sla.sla_dimensions

    out_gap, _ = _build_deployment_outcome(
        dep_norm="colocated", winner_row=None, witnesses=[row0_oom, row_eval_err, row_gap],
        recommended_case=None, prefill_case=None, decode_case=None,
        ttft=100.0, tpot=50.0,
    )
    assert out_gap.limiting_constraint == "executable_abi_unavailable"

    out_err, _ = _build_deployment_outcome(
        dep_norm="colocated", winner_row=None, witnesses=[row0_oom, row_eval_err],
        recommended_case=None, prefill_case=None, decode_case=None,
        ttft=100.0, tpot=50.0,
    )
    assert out_err.limiting_constraint == "invalid_quant_override:custom"

    out_oom, _ = _build_deployment_outcome(
        dep_norm="colocated", winner_row=None, witnesses=[row0_oom],
        recommended_case=None, prefill_case=None, decode_case=None,
        ttft=100.0, tpot=50.0,
    )
    assert out_oom.limiting_constraint == "prefill_hbm_oom"


def test_search_coverage_counts_each_terminal_disposition_and_preserves_empty_replay_domain():
    from mindie_agent.sim.ir.total_values import Slot
    from mindie_agent.sim.sweep.pd import SearchCoverageSummary

    coverage = SearchCoverageSummary(
        total_candidates=12, exact_evaluated=4, static_rejected=2, pruned_by_upper_bound=1,
        capability_gaps=1, evaluation_errors=1, beam_pruned_frontier=2,
    )
    assert coverage.unresolved_candidates == 3
    assert coverage.to_wire()["completed_candidates"] == 4
    assert "total_replay_candidates" not in coverage.to_wire()
    empty = SearchCoverageSummary(total_candidates=4, total_replay_candidates=Slot.of(0))
    assert empty.evaluation_total == empty.unresolved_candidates == 0
    assert empty.to_wire()["total_replay_candidates"] == 0
    with pytest.raises(ModelingError, match="dispositions_exceed_total"):
        SearchCoverageSummary(total_candidates=1, exact_evaluated=1, evaluation_errors=1)


@pytest.mark.parametrize(("deployment", "devices"), [("colocated", 1), ("pd_disaggregated", 2)])
def test_typed_winner_and_wire_decoder_agree_on_placement_and_parallelism(deployment: str, devices: int) -> None:
    report = solve.solve_deployment_typed(
        _MODEL, _HW, admission_mode=_PROBE, deployment_mode=deployment, num_devices=devices,
        prompt_tokens=32, output_tokens=8, layers=1, ttft_slo_ms=20.0, tpot_slo_ms=50.0,
        max_sequences_per_dp=2, quant="bf16", jobs=1,
    )
    runtime = {"model_path": "/models/verified checkpoint"}
    stack = "vllm-ascend"
    typed = launch_winner_from_report(report, stack=stack, runtime=runtime)
    solution = json.loads(json.dumps(report.to_wire()))
    assert "launch_options" not in solution
    solution["normalized_hardware"] = {"architecture": "A5"}
    solution["launch_options"] = {"quant": {"name": "bf16"}}
    assert decode_launch_winner(solution, stack=stack, runtime=runtime) == typed
    launch = render_launch_winner(typed)
    assert launch["codec_verified"] is True
    assert launch == render_winner(solution, stack=stack, runtime=runtime)

    winner = solution["recommended_deployment"]["best_configuration"]
    parallel = winner["parallel" if deployment == "colocated" else "decode_parallel"]
    parallel["dcp"] = parallel["cp"]
    assert decode_launch_winner(solution, stack=stack, runtime=runtime) == typed
    for invalid in (parallel["cp"] + 1, True, 1.0, None, 0):
        parallel["dcp"] = invalid
        with pytest.raises(ValueError, match="launch_conflicting_decode_parallelism|launch_positive_integer_required"):
            decode_launch_winner(solution, stack=stack, runtime=runtime)
    del parallel["dcp"]
    if deployment == "pd_disaggregated":
        ranks = winner["resolved_deployment_bindings"][1]["ordered_ranks"]
        first_rank = ranks[0]
        ranks[0] = float(first_rank)
        with pytest.raises(ValueError, match="launch_winner_binding_mismatch"):
            decode_launch_winner(solution, stack=stack, runtime=runtime)
        ranks[0] = first_rank
        fleet, = winner["decode_pool"]["parallel"]["entries"]
        fleet["dcp"] = fleet["cp"] + 1
        with pytest.raises(ValueError, match="launch_conflicting_decode_parallelism"):
            decode_launch_winner(solution, stack=stack, runtime=runtime)
        del fleet["dcp"]
        fleet["dp"] += 1
        with pytest.raises(ValueError, match="launch_pool_parallelism_mismatch"):
            decode_launch_winner(solution, stack=stack, runtime=runtime)
        fleet["dp"] -= 1
        winner["decode_pool"]["device_ids"] = winner["prefill_pool"]["device_ids"]
        with pytest.raises(ValueError, match="launch_pool_placement_mismatch"):
            decode_launch_winner(solution, stack=stack, runtime=runtime)


def test_replay_veto_clears_the_recommendation_but_keeps_the_search_incumbent() -> None:
    from mindie_agent.sim.ir.total_values import Slot
    from mindie_agent.sim.sweep.pd import solve_optimal_deployment_typed

    search = solve_optimal_deployment_typed(
        _MODEL, _HW, deployment="pd_disaggregated", num_devices=2, admission_mode=_PROBE,
        prompt_tokens=32, output_tokens=8, layers=1, ttft_sla_ms=20.0, tpot_sla_ms=50.0,
        max_sequences_per_dp=2, granted_workers=1,
    )
    assert search.feasible and search.deployment_outcome.feasible_b_per_dp > 0
    for partial in (False, True):
        decision = solve.DeploymentRecommendation.after_replay(
            "pd_disaggregated", search, veto=Slot.of("hbm_oom"), partial=partial,
        )
        outcome = decision.outcome.value
        assert not decision.feasible and not decision.best_configuration.present
        assert decision.limiting_constraint == "hbm_oom"
        assert outcome.status == ("budget_incomplete" if partial else "infeasible")
        assert outcome.feasible_b_per_dp == 0
        assert not (outcome.winner_case.present or outcome.prefill_case.present or outcome.decode_case.present)
        wire = search.outcome_wire(outcome)
        assert wire["status"] == ("partial" if partial else "infeasible")
        assert wire["has_winner_case"] is False
        assert wire["feasible_b_per_dp"] == 0
        assert decision.sweep.value.deployment_outcome.winner_case.present
        assert decision.sweep.value.best_configuration == search.best_configuration


def test_evaluation_accounting_distinguishes_censored_results_from_terminal_errors() -> None:
    from mindie_agent.sim.ir.total_values import EMPTY_SLOT
    from mindie_agent.sim.schema.common import UnmodeledCapabilityError
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.sweep.pd import SearchCoverageSummary, _capability_gap_candidate

    error = UnmodeledCapabilityError(
        capability="executable_abi", entry="solve", code="executable_abi_unavailable", message="unavailable",
    )
    gap = _capability_gap_candidate(ParallelSpec(), 0, "pd_prefill", error)
    censored = replace(gap, capability_gap=EMPTY_SLOT, limiting_constraint="pd_replay_incomplete")
    failed = replace(censored, limiting_constraint="invalid_deployment", evaluation_failed=True)
    exact = replace(censored, limiting_constraint="ttft_sla", sla_verdict="FAIL")
    coverage = SearchCoverageSummary(total_candidates=4)
    for row in (gap, censored, failed, exact):
        coverage = coverage.record_evaluation(row)
    assert coverage.capability_gaps == coverage.evaluation_errors == coverage.exact_evaluated == 1
    assert coverage.unresolved_candidates == 1
    assert gap.witness().capability_gap.value.to_wire() == error.to_dict()
    with pytest.raises(ModelingError, match="conflicting_error_dispositions"):
        replace(gap, evaluation_failed=True)
    with pytest.raises(ModelingError, match="beam_exceeds_unresolved"):
        replace(coverage, beam_pruned_frontier=2)


def test_single_token_pd_preserves_idle_decode_peak_and_prefill_representative() -> None:
    report = solve.solve_deployment_typed(
        _MODEL, _HW, deployment_mode="pd_disaggregated", num_devices=2, admission_mode=_PROBE,
        prompt_tokens=32, output_tokens=1, layers=1, ttft_slo_ms=20.0, tpot_slo_ms=50.0,
        max_sequences_per_dp=2, jobs=1,
    )
    assert report.feasible
    assert report.best_configuration.value.b_feasible == 0
    assert report.deployment_outcome.value.verified_tpot_ms.status == "unobserved"
    assert report.serving_plan.value.representative_detail_ref.role == "pd_prefill"
    assert report.bottleneck_roofline.value.geometry.phase == "prefill"
    assert tuple(role for role, _ in report.memory_capacity_receipts) == ("prefill", "decode")
    assert tuple(item.role for item in report.resolved_deployment_bindings) == ("pd_prefill", "pd_decode")
    launch = launch_winner_from_report(report, stack="vllm-ascend", runtime={})
    assert tuple(process.role for process in launch.processes) == ("prefill", "decode")
    wire = report.to_wire()
    assert wire["recommended_deployment"]["best_configuration"]["b_feasible"] == 0
