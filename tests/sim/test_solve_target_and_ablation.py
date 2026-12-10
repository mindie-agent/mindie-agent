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
from shlex import split
from zipfile import ZipFile

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import solve
from mindie_agent.sim.public import sdk
from mindie_agent.sim.rewrite.schema import Edit, OpRef, RewritePlan, SelectTemplate, plan_sha256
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
    (sdk.model_target_ceiling, {"mode": "simulation", "allow_unbound_formula": False}),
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
    assert replay["execution_key_sha256"] != strict_replay["execution_key_sha256"]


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
    result = solve.solve_deployment(_MODEL, _HW, admission_mode=_PROBE, **_SCENARIO, mode="simulation", compare_track="eager")

    assert result["feature_track"] == "eager"
    assert result["iso_sla_comparison"]["status"] == "single_plan"
    args = split(result["repro_cmd"])
    assert args[args.index("--compare-track") + 1] == "eager"
    assert "--target-track" not in args


def test_unbound_formula_requires_target_track_or_rewrite_plan():
    with pytest.raises(ModelingError, match="unbound_formula_requires_target_track_or_rewrite_plan"):
        solve.solve_deployment(
            _MODEL, _HW, admission_mode=_PROBE, **_SCENARIO, mode="modeling", target_track="proposed", allow_unbound_formula=True,
        )


def test_strict_rewrite_replays_supplied_plan_and_exports_comparison(tmp_path):
    plan = RewritePlan()
    workbook = tmp_path / "rewrite.xlsx"
    result = sdk.solve_deployment(
        _MODEL, _HW, admission_mode=_PROBE, **_SCENARIO, mode="simulation", rewrite_plan=plan, xlsx_path=workbook,
    )

    comparison = result["iso_sla_comparison"]
    assert comparison["status"] == "compared"
    assert comparison["allow_unbound_formula"] is False
    assert comparison["after"]["prefill_sizing_basis"] == "composed_track_prefill_replay"
    assert comparison["after"]["replay"]["plan_sha256"] == plan_sha256(plan)
    assert result["exports"]["replay_basis"] == "canonical_hub_winner"
    with ZipFile(workbook) as archive:
        assert archive.testzip() is None


def test_rewrite_with_wrong_graph_framing_reports_the_root_error():
    edit = Edit("select", operation=SelectTemplate(OpRef("atom", "matmul"), "K1", "gemm"))
    with pytest.raises(ModelingError, match="rewrite_digest_mismatch:base_graph_sha256"):
        solve.solve_deployment(
            _MODEL, _HW, admission_mode=_PROBE, **_SCENARIO, mode="simulation",
            rewrite_plan=RewritePlan(base_graph_sha256="0" * 64, edits=(edit,)),
        )


def test_infeasible_target_preserves_sla_witness():
    result = solve.solve_deployment(_MODEL, _HW, admission_mode=_PROBE, **{**_SCENARIO, "target_track": "target", "ttft_slo_ms": 1e-6})

    assert result["feasible"] is False
    comparison = result["iso_sla_comparison"]
    assert comparison["status"] == "infeasible"
    assert comparison["reason"] == result["infeasible_receipt"]["reason"] == "ttft_sla"
    assert comparison["after"]["sla_dimensions"][0]["status"] == "FAIL"
    assert "replay" not in comparison["after"]


def test_coupled_target_replay_surfaces_sweep_error():
    with pytest.raises(ModelingError, match="coupled_target_replay_unavailable"):
        solve.solve_deployment(_MODEL, _HW, admission_mode=_PROBE, **{
            **_SCENARIO, "target_track": "target", "deployment_mode": "pd_disaggregated", "num_devices": 2, "output_tokens": 8,
            "tpot_slo_ms": 50.0,
        })


def test_ablation_and_export_preserve_hub_winner_roofline(tmp_path):
    baseline = sdk.solve_deployment(_MODEL, _HW, admission_mode=_PROBE, **_SCENARIO, mode="simulation")
    assert {"--compare-track", "--target-track"}.isdisjoint(split(baseline["repro_cmd"]))
    workbook = tmp_path / "ablation.xlsx"
    analyzed = sdk.solve_deployment(
        _MODEL, _HW, admission_mode=_PROBE, **_SCENARIO, mode="simulation", ablate_prs=True, xlsx_path=workbook,
    )

    assert analyzed["four_track_waterfall"]["waterfall"]["proposed"]["step_ms"] > 0
    assert workbook.is_file()
    roofline = baseline["bottleneck_roofline"]
    assert roofline["top_families"]
    assert analyzed["bottleneck_roofline"] == roofline
    assert roofline["step_ms"] == pytest.approx(analyzed["serving_plan"]["kpi_receipt"]["step_span_ns"] / 1e6)
