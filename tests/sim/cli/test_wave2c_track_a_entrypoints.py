# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Track A entrypoint regressions using evaluated, one-layer model steps."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent.cli.main import main
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
from mindie_agent.sim.prediction.network.analysis import scale_case_hardware
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.public.api_support import compile_origin_step, evaluate_origin_step
from mindie_agent.sim.public.workflow_facade import compare_skus_public
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import plain_json_object
from mindie_agent.sim.schema.step import NS_PER_MS, ReplayOptions, StepRequest
from mindie_agent.sim.study import study
from mindie_agent.sim.sweep.stage import (
    LOCKED_STAGE,
    locked_plan_identity,
    locked_row,
    prepare_locked_plan,
)

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

_PROBE_FLAGS = ("--admission-mode", _PROBE.value)

PROMPT_TOKENS = 32
OUTPUT_TOKENS = 4
BATCH_LIMIT = 2
SLA_MS = 100.0
IMPOSSIBLE_SLA_MS = 1e-9
US_PER_MS = 1000.0
MS_PER_SECOND = 1000.0
EVENT_LIMIT = 2
HALF_RATE = 0.5
INSUFFICIENT_HBM_SCALE = 0.025
SKU_COUNT = 2


@pytest.fixture
def case() -> Case:
    return parse_case(compose_case(
        "qwen3-8b", "a3", deployment="colocated", tp=1, dp=1, ep=1, layers=1,
        prompt_tokens=PROMPT_TOKENS, output_tokens=OUTPUT_TOKENS, concurrency=1,
        mtp_proposal_tokens=0, admission_mode=_PROBE,
    ))


def _lock(case: Case, sla_ms: float = SLA_MS):
    return prepare_locked_plan(
        case, sla_ms=sla_ms, context=PROMPT_TOKENS, phase="decode", scope="model",
        tokens_per_seq=1, output_budget=OUTPUT_TOKENS, max_sequences_per_dp=BATCH_LIMIT, admission_mode=_PROBE,
    )


@pytest.mark.tier0
def test_prepare_locked_plan_pins_geometry_and_physical_plan(case: Case) -> None:
    locked = _lock(case)
    retained = locked["plan"]
    request = StepRequest("decode", 1, PROMPT_TOKENS, BATCH_LIMIT, "model", admission_mode=_PROBE)
    _, _, _, expected_plan = compile_origin_step(case, request)

    assert locked["parallel"] == case.runtime.parallel
    assert locked["b"] == BATCH_LIMIT
    assert retained["request"] == request
    assert retained["physical"].physical_plan_sha256 == expected_plan.physical_plan_sha256
    assert locked["plan_identity"] == locked_plan_identity(retained)
    assert locked["baseline_status"] == "feasible"


@pytest.mark.tier0
def test_prepare_locked_plan_reports_baseline_infeasibility(case: Case) -> None:
    with pytest.raises(ModelingError, match="^lock_parallel_baseline_infeasible:sla_infeasible_within_evaluated_domain$"):
        _lock(case, IMPOSSIBLE_SLA_MS)


@pytest.mark.tier0
def test_locked_row_reprices_retained_batch_on_candidate_hardware(case: Case) -> None:
    locked = _lock(case)
    candidate = scale_case_hardware(case, hbm_bw_scale=HALF_RATE)
    request = locked["plan"]["request"]
    spine, _, _, plan = compile_origin_step(candidate, request)
    expected = evaluate_origin_step(spine, plan, request, ReplayOptions()).summary
    step_ms = expected.step_span_us / US_PER_MS

    row = locked_row(candidate, locked, sla_ms=SLA_MS, output_budget=OUTPUT_TOKENS, devices=1, ranks_per_node=1)
    assert row["evaluation_stage"] == LOCKED_STAGE
    assert row["feasible"] is True
    assert row["b_evaluated"] == row["b_retained"] == BATCH_LIMIT
    assert row["plan_identity"] == locked["plan_identity"]
    assert row["step_ms_at_retained_b"] == pytest.approx(step_ms)
    assert row["tps_feasible"] == pytest.approx(BATCH_LIMIT * locked["emitted"] * MS_PER_SECOND / step_ms)
    assert row["network_mbu"] == expected.mbu
    assert row["network_cube_mfu"] == expected.mfu
    assert row["network_vec_mfu"] == expected.vec_mfu
    assert row["network_link_util"] == expected.link_util

    rejected = locked_row(
        candidate, locked, sla_ms=IMPOSSIBLE_SLA_MS, output_budget=OUTPUT_TOKENS, devices=1, ranks_per_node=1,
    )
    assert rejected["status"] == "sla_or_vram_exceeded_at_retained_batch"
    assert rejected["rejection_reason"] == "retained_batch_sla_exceeded"
    assert rejected["b_evaluated"] == row["b_evaluated"]
    assert rejected["feasible_candidate"] is None

    low_hbm = scale_case_hardware(case, hbm_capacity_scale=INSUFFICIENT_HBM_SCALE)
    rejected = locked_row(
        low_hbm, locked, sla_ms=SLA_MS, output_budget=OUTPUT_TOKENS, devices=1, ranks_per_node=1,
    )
    assert rejected["feasible"] is False
    assert rejected["rejection_reason"] == "retained_batch_vram_exceeded"
    assert rejected["b_vram_max"] == 0


@pytest.mark.tier1
def test_cli_step_views_project_the_same_evaluated_plan(case: Case, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "case.json"
    path.write_text(json.dumps(plain_json_object(case.to_dict())), encoding="utf-8")
    request = StepRequest("decode", 1, PROMPT_TOKENS, 1, "model", admission_mode=_PROBE)
    spine, _, _, plan = compile_origin_step(case, request)
    receipt = evaluate_origin_step(spine, plan, request, ReplayOptions())
    arguments = ["sim", "predict-step", str(path), *_PROBE_FLAGS, "--phase", "decode", "--scope", "model",
                 "--tokens", "1", "--context", str(PROMPT_TOKENS), "--sequences", "1"]
    reports = {}
    for view, flags in (
        ("operators", []), ("graph", ["--isolated", "--event-limit", str(EVENT_LIMIT)]), ("efficiency", []),
    ):
        assert main([*arguments, "--view", view, *flags]) == 0
        reports[view] = json.loads(capsys.readouterr().out)
        assert reports[view]["receipt_sha256"] == receipt.receipt_sha256
        assert reports[view]["physical_plan_sha256"] == plan.physical_plan_sha256

    operators, graph, efficiency = (reports[view] for view in ("operators", "graph", "efficiency"))
    assert operators["operator_occurrences"] == len(receipt.kernels)
    assert graph["isolated"]["operators"] == operators["operators"]
    assert len(graph["events"]) == EVENT_LIMIT
    assert graph["duration_ms"] == efficiency["graph_duration_ms"] == receipt.summary.step_span_ns / NS_PER_MS
    assert efficiency["network_mbu"] == receipt.summary.mbu


@pytest.mark.tier1
def test_cli_step_efficiency_accounts_for_submission(case: Case, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    submission = {"scheduler_ms": 0.125, "completion_ms": 0.25}
    case = replace(case, runtime=replace(case.runtime, submission=submission))
    path = tmp_path / "case.json"
    path.write_text(json.dumps(plain_json_object(case.to_dict())), encoding="utf-8")
    arguments = [
        "sim", "predict-step", str(path), *_PROBE_FLAGS, "--phase", "decode", "--scope", "model",
        "--tokens", "1", "--context", str(PROMPT_TOKENS), "--sequences", "1", "--view", "efficiency",
    ]
    assert main(arguments) == 0
    device = json.loads(capsys.readouterr().out)
    assert main([*arguments, "--include-submission"]) == 0
    submitted = json.loads(capsys.readouterr().out)
    device_ms = device["graph_duration_ms"]
    submitted_ms = submitted["graph_duration_ms"]
    assert submitted_ms == pytest.approx(device_ms + sum(submission.values()))
    assert submitted["receipt_sha256"] == device["receipt_sha256"]
    for key in ("network_cube_mfu", "network_vec_mfu", "network_mbu", "network_link_util", "network_roofline_efficiency"):
        assert submitted[key] * submitted_ms == pytest.approx(device[key] * device_ms)


@pytest.mark.tier1
def test_study_operators_use_kernel_receipts_with_serving(case: Case) -> None:
    request = StepRequest("decode", 1, PROMPT_TOKENS, 1, "model", admission_mode=_PROBE)
    spine, _, _, plan = compile_origin_step(case, request)
    receipt = evaluate_origin_step(spine, plan, request, ReplayOptions())
    report = study(
        [{"id": "baseline", "case": case}],
        [{"id": "decode", "phase": "decode", "tokens": 1, "context": PROMPT_TOKENS}],
        level="operators",
        serving=True, admission_mode=_PROBE,
    )

    assert report["status"] == "completed"
    row, = report["evaluations"]
    assert row["graph"] is None
    assert row["boundary"] == "sum_of_isolated_device_programs"
    assert row["operator_isolation"] == "per_replica"
    assert row["operators"]["operator_occurrences"] == len(receipt.kernels)
    assert row["duration_ms"] == pytest.approx(sum(kernel.duration_us for kernel in receipt.kernels) / US_PER_MS)
    assert report["candidates"][0]["serving"]["metrics"]["output_tokens"] == OUTPUT_TOKENS


@pytest.mark.tier1
def test_compare_skus_public_projects_each_canonical_winner() -> None:
    def project_winner(receipt: EvaluatedOriginReceipt, request: StepRequest) -> dict[str, str]:
        return {"receipt_sha256": receipt.receipt_sha256, "phase": request.phase}

    report = compare_skus_public(
        "qwen3-8b", skus=("a3", "a5"), mode="simulation", num_devices=1, layers=1,
        prompt_tokens=PROMPT_TOKENS, output_tokens=1, ttft_slo_ms=SLA_MS,
        max_sequences_per_dp=1, jobs=1, admission_mode=_PROBE,
        efficiency_options={"phase": "prefill"}, winner_efficiency_projector=project_winner,
    )

    per_sku = report["comparison"]["per_sku"]
    assert list(per_sku) == report["skus"]
    assert len(per_sku) == SKU_COUNT
    for solved in per_sku.values():
        assert solved["feasible"] is True
        assert solved["efficiency_4d"]["phase"] == "prefill"
        assert solved["efficiency_4d"]["receipt_sha256"] == solved["serving_plan"]["winner_origin_sha256"]
        assert solved["efficiency_4d"]["provenance"] == "sim-builtin-baseline"


@pytest.mark.tier0
def test_optimize_publishes_the_same_canonical_incumbent(case: Case, tmp_path, capsys) -> None:
    path = tmp_path / "case.json"
    path.write_text(json.dumps(plain_json_object(case.to_dict())), encoding="utf-8")
    assert main(["sim", "optimize", str(path), *_PROBE_FLAGS, "--phase", "decode", "--tokens", "1",
                 "--context", str(PROMPT_TOKENS), "--max-trials", "1", "--force-local"]) == 0
    envelope = json.loads(capsys.readouterr().out)
    request = StepRequest("decode", 1, PROMPT_TOKENS, scope="model", admission_mode=_PROBE)
    spine, _, _, plan = compile_origin_step(case, request)
    receipt = evaluate_origin_step(spine, plan, request, ReplayOptions())
    assert envelope["schema"] == "mindie-sim.modeling/1"
    assert envelope["physical_plan_sha256"] == receipt.physical_plan_sha256
    assert envelope["t_sim_ns"] == receipt.summary.step_span_ns
