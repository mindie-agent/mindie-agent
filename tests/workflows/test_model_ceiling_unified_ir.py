# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Canonical model-ceiling receipts and bounded campaign execution."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
from mindie_agent.core import outcome as core_outcome
from mindie_agent.core.outcome import ExitCode, OutcomeState
from mindie_agent.core.platform import LocalRamCheckResult
from mindie_agent.core.process import ProcessOutcome
from mindie_agent.offload import router
from mindie_agent.offload.api import OffloadPolicy, WorkloadTier
from mindie_agent.sim import runtime_advisor
from mindie_agent.sim.ir.total_values import Metric
from mindie_agent.sim.schema.json_wire import json_payload
from mindie_agent.sim.schema.report import (
    RepresentativeDetailRef,
    ServingPlanReceipt,
    StepKpiReceipt,
)
from mindie_agent.sim.sweep.mapreduce import HostMemoryTelemetry
from mindie_agent.workflows import model_ceiling as mc
from mindie_agent.workflows.api import CampaignState, WorkflowRunOptions

pytestmark = pytest.mark.tier0

_CELL = mc.CeilingGridCell("Ascend910_9392", "test-topology", 8, "pd_disaggregated", 128, 16, 500.0, 60.0)
_MEMORY = {"installed_hbm_bytes": 64 << 30, "usable_hbm_budget_bytes": 60 << 30,
           "total_used_bytes": 24 << 30, "fits_hbm": True}
_MODEL = {"model_type": "llama"}


@pytest.fixture
def sweep_clock(monkeypatch):
    clock = SimpleNamespace(now=100.0)
    timer = SimpleNamespace(monotonic=lambda: clock.now)
    monkeypatch.setattr(mc, "time", timer)
    monkeypatch.setattr(core_outcome, "time", timer)
    return clock


def _serving_plan(**kpi_overrides):
    kpis = StepKpiReceipt(
        step_span_ns=1_000_000, idle_or_wait_ns=0, step_l_star_ns=1_000_000,
        step_conservation_err_ns=0, waterfall_residual_ns=Metric.unobserved(), allocated_dies=8, used_dies=8,
        exposed_cube_ns=1_000_000, exposed_vector_ns=0, exposed_hbm_ns=0, exposed_comm_ns=0,
        exposed_aicpu_ns=0, exposed_host_bubble_ns=0, ttft_service_ms=Metric.present(80.0),
        tpot_mean_ctx_ms=Metric.present(20.0), goodput_tps_per_allocated_die=Metric.present(96.0),
        b_goodput_opt=Metric.present(4), qps=Metric.present(48.0), kv_transfer_total_ms=Metric.present(4.0),
    )
    result = json_payload(ServingPlanReceipt(
        "winner", "challenger", "deployment", "workload", RepresentativeDetailRef("winner", "pd_decode", 0, 0, "op"),
        kpis, "mindie sim solve --model llama",
    ))
    result["kpi_receipt"].update(kpi_overrides)
    return result


def _observation(plan, *, with_memory=True):
    solve = {"feasible": True, "domain_outcome": "ok", "serving_plan": plan,
             "recommended_deployment": {"best_configuration": {
                 "ttft_ms": 81.0, "effective_tpot_ms": 21.0, "e2e_tps_per_die": 97.0,
                 "pd_ratio": "3P:5D", "prefill_used_dies": 3, "decode_used_dies": 5,
                 "handoff_bytes": 8_000_000, "replay_request_count": 4, "kv_transfer_bw_gbps": 32.0,
             }}}
    if with_memory:
        solve["memory_capacity_receipts"] = {"prefill": _MEMORY, "decode": _MEMORY, "colocated": _MEMORY}
    return {"solve": solve}


def test_projects_sealed_plan_and_coupled_pd_evidence():
    plan = _serving_plan()
    point = mc._normalize_cell_outcome(_CELL, "unit", "key", _observation(plan), sku_info={})
    assert point["serving_plan"] == plan
    assert point["metrics"]["ttft_ms"] == 80.0
    assert point["metrics"]["tpot_ms"] == 20.0
    assert point["metrics"]["goodput_output_tps_per_die"] == 96.0
    assert point["parallel"]["p_to_d_ratio"] == "3P:5D"
    assert point["parallel"]["prefill"]["dies"] == 3
    assert point["parallel"]["decode"]["dies"] == 5
    assert point["pd_analysis"]["kv_transfer_bytes_per_req"] == 2_000_000
    assert point["pd_analysis"]["kv_transfer_ms_per_request"] == 4.0
    assert point["pd_analysis"]["kv_transfer_required_bw_gbps"] == pytest.approx(0.096)
    assert point["pd_analysis"]["kv_transfer_available_bw_gbps"] == 32.0


def test_comparison_reports_pd_goodput_improvement_without_private_threshold():
    shared = {"feasible": True, "sku": _CELL.sku, "num_devices": _CELL.num_devices}
    colocated = {**shared, "deployment_mode": "colocated", "metrics": {"goodput_output_tps_per_die": 100.0}}
    pd = {**shared, "deployment_mode": "pd_disaggregated", "metrics": {"goodput_output_tps_per_die": 104.0}}
    mc.enrich_pd_vs_colocated_analysis([colocated, pd])
    assert pd["pd_analysis"]["pd_recommended"] is True
    assert pd["pd_analysis"]["pd_vs_colocated_goodput_ratio"] == 1.04


@pytest.mark.parametrize("metric", ["ttft_service_ms", "tpot_mean_ctx_ms", "goodput_tps_per_allocated_die", "b_goodput_opt"])
@pytest.mark.parametrize("value", [0, float("nan"), float("inf")])
def test_mr4_invalid_winner_kpi_cannot_fall_back(metric, value):
    outcome = _observation(_serving_plan(**{metric: value}))
    with pytest.raises(mc.CeilingUsageError) as error:
        mc._normalize_cell_outcome(_CELL, "unit", "key", outcome, sku_info={})
    assert error.value.error_code == "CEILING_METRICS_UNCONFIRMED"


def test_mr4_prefill_uses_no_decode_metrics():
    cell = replace(_CELL, deployment_mode="pd_prefill", tpot_sla_ms=None)
    outcome = _observation(_serving_plan(tpot_mean_ctx_ms=None, goodput_tps_per_allocated_die=None))
    outcome["solve"]["recommended_deployment"]["best_configuration"] = {"used_dies": 8}
    point = mc._normalize_cell_outcome(cell, "unit", "key", outcome, sku_info={})
    assert point["metrics"]["tpot_ms"] is None
    assert point["metrics"]["goodput_prefill_tps_per_die"] == 768.0
    assert point["metrics"]["operating_batch"] == 4
    assert point["metrics"]["max_batch_feasible"] is None


@pytest.mark.parametrize("prefill_rps_per_die", [None, 16.0])
def test_pd_prefill_dies_are_required_even_with_total_dies(prefill_rps_per_die):
    outcome = _observation(_serving_plan())
    winner = outcome["solve"]["recommended_deployment"]["best_configuration"]
    del winner["prefill_used_dies"]
    if prefill_rps_per_die is not None:
        winner["prefill_rps_per_die"] = prefill_rps_per_die
    with pytest.raises(mc.CeilingUsageError) as error:
        mc._normalize_cell_outcome(_CELL, "unit", "key", outcome, sku_info={})
    assert error.value.error_code == "CEILING_METRICS_UNCONFIRMED"


def test_pd_null_prefill_rps_per_die_uses_prefill_dies():
    outcome = _observation(_serving_plan())
    outcome["solve"]["recommended_deployment"]["best_configuration"]["prefill_rps_per_die"] = None
    point = mc._normalize_cell_outcome(_CELL, "unit", "key", outcome, sku_info={})
    assert point["metrics"]["goodput_prefill_tps_per_die"] == (48.0 / 3) * _CELL.prompt_tokens


def test_feasible_plan_requires_role_memory_receipts():
    with pytest.raises(mc.CeilingUsageError) as error:
        mc._normalize_cell_outcome(_CELL, "unit", "key", _observation(_serving_plan(), with_memory=False), sku_info={})
    assert error.value.error_code == "CEILING_MEMORY_RECEIPTS_UNCONFIRMED"


@pytest.mark.parametrize("value", ["", "0", "-1", "NaN", "Infinity", "invalid"])
def test_invalid_env_budget_fails_closed_even_with_explicit_budget(monkeypatch, tmp_path, value):
    monkeypatch.setenv("MINDIE_SIM_BUDGET_S", value)
    with pytest.raises(mc.CeilingUsageError) as error:
        mc.run_model_ceiling(model=_MODEL, budget_s=10, options=WorkflowRunOptions(state_dir=tmp_path / "state"))
    assert error.value.exit_code is ExitCode.USAGE_ERROR
    assert error.value.error_code == "INVALID_SIM_BUDGET"
    assert not (tmp_path / "state").exists()


@pytest.mark.parametrize(
    ("target", "c11_active", "budget_s", "timeout_s"),
    [("local", True, 1800.0, 600.0), ("local", False, 300.0, 90.0), ("remote-test", False, 1800.0, 600.0)],
)
def test_default_budgets_probe_once_and_follow_placement(
    monkeypatch, tmp_path, sweep_clock, target, c11_active, budget_s, timeout_s,
):
    for name in ("MINDIE_SIM_DISABLE_ACCEL", "MINDIE_SIM_ACCEL", "MINDIE_SIM_ENGINE_BACKEND"):
        monkeypatch.delenv(name, raising=False)
    probe = router.LocalProbeSnapshot(16, 64, 48, c11_accel_active=c11_active)
    probes = []

    def probe_host(**kwargs):
        probes.append(probe)
        return probe

    def healthy_ram(*, min_available_bytes):
        return LocalRamCheckResult(True, 48 << 30, min_available_bytes, 64 << 30, "linux")

    route = router.route_workload
    routed_probes = []

    def route_with_healthy_ram(policy, *, local_probe, machines):
        routed_probes.append(local_probe)
        return route(policy, local_probe=local_probe, machines=machines, ram_checker=healthy_ram)

    worker_timeouts = []

    def evaluate(*args, offload_decision, offload_policy, deadline, **kwargs):
        worker_timeouts.append((offload_decision.location, offload_policy.outer_timeout_s, deadline.remaining_s()))
        sweep_clock.now += budget_s + 1
        return _observation(_serving_plan())

    monkeypatch.setattr(router, "probe_local_environment", probe_host)
    monkeypatch.setattr(router, "route_workload", route_with_healthy_ram)
    monkeypatch.setattr(runtime_advisor, "probe_host_memory_telemetry", lambda: HostMemoryTelemetry(
        probe.total_ram_gib, probe.available_ram_gib, 0.0, 0.0, 0.0, "swap", "ok",
    ))
    monkeypatch.setattr(mc, "_evaluate_cell_causal_via_bridge", evaluate)
    summary = mc.run_model_ceiling(
        model=_MODEL, sku=_CELL.sku, contexts="128:16,256:16", num_devices=8,
        target=target, auto_calibration=False, quiet=True,
        offload_machines=(router.RemoteHostCandidate(
            "remote-test", "remote-test", cpu_cores=32, ram_gib=96, available_ram_gib=64,
        ),),
        options=WorkflowRunOptions(state_dir=tmp_path / "state"),
    )
    location = "local" if target == "local" else "remote"
    assert probes == [probe]
    assert routed_probes == [probe]
    assert worker_timeouts == [(location, timeout_s, timeout_s)]
    receipt = summary.to_dict()
    assert receipt["budget_s"] == budget_s
    assert receipt["c11_active"] is (c11_active if location == "local" else None)
    assert receipt["completed_candidates"] == 1


@pytest.mark.parametrize("contexts", ["128:16", "128:16,256:16"])
def test_budget_expiry_keeps_finished_cell_and_resume_progress(monkeypatch, tmp_path, sweep_clock, contexts):
    updates = []
    update = mc.SimHeartbeatEmitter.update

    def record_progress(self, completed, total, active_workers):
        updates.append((completed, total))
        update(self, completed, total, active_workers)

    calls = []

    def evaluate(cell, *args, **kwargs):
        calls.append(cell.prompt_tokens)
        sweep_clock.now += 0.15
        return _observation(_serving_plan())

    monkeypatch.setattr(mc.SimHeartbeatEmitter, "update", record_progress)
    out_dir = tmp_path / "out"
    options = WorkflowRunOptions(state_dir=tmp_path / "state")
    probe = router.LocalProbeSnapshot(16, 64, 48, c11_accel_active=True)
    summary = mc.run_model_ceiling(
        model=_MODEL, sku=_CELL.sku, contexts=contexts, num_devices=8, auto_calibration=False,
        budget_s=0.1, quiet=True, local_probe=probe, out_dir=out_dir, options=options, cell_evaluator=evaluate,
    )
    report_path = out_dir / "ceiling_report.v1.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert calls == [128]
    assert summary.counts["succeeded"] == report["grid_summary"]["succeeded"] == len(report["points"]) == 1
    if contexts == "128:16":
        assert summary.state is CampaignState.SUCCEEDED
        assert summary.exit_code is ExitCode.OK
        assert report["domain_outcome"] == "ok"
        assert updates[-1] == (1, 1)
        return

    assert summary.state is CampaignState.PARTIAL
    assert summary.exit_code is ExitCode.DOMAIN_GATE_3
    assert summary.counts["failed_retryable"] == 1
    assert summary.to_dict()["status"] == report["status"] == "partial_budget_exceeded"
    assert summary.error_code == report["error_code"] == "SIM_BUDGET_EXHAUSTED"
    assert report["domain_outcome"] == "partial"
    assert (out_dir / "ceiling_summary.md").is_file()
    assert (out_dir / "pareto_frontier.csv").is_file()

    updates.clear()
    resumed = mc.resume_model_ceiling(
        summary.campaign_id, options=replace(options, retry_failed=True), budget_s=0.1, quiet=True,
        local_probe=probe, cell_evaluator=evaluate,
    )
    assert resumed.state is CampaignState.SUCCEEDED
    assert resumed.exit_code is ExitCode.OK
    assert resumed.counts["succeeded"] == 2
    assert calls == [128, 256]
    assert list(dict.fromkeys(updates)) == [(1, 2), (2, 2)]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["domain_outcome"] == "ok"
    assert "status" not in report
    assert len(report["points"]) == 2


def test_total_budget_limits_child_timeouts_and_keeps_completed_cells(monkeypatch, tmp_path, capsys):

    def healthy_ram(*, min_available_bytes):
        return LocalRamCheckResult(True, 48 << 30, min_available_bytes, 64 << 30, "linux")

    monkeypatch.setattr(router, "route_workload", partial(router.route_workload, ram_checker=healthy_ram))
    monkeypatch.setenv("MINDIE_SIM_DISABLE_ACCEL", "1")
    monkeypatch.setenv("MINDIE_DFX_HEARTBEAT_INTERVAL_S", "0.1")
    deadlines = []

    def run_worker(spec):
        deadlines.append(spec.deadline.deadline_monotonic)
        if len(deadlines) == 1:
            response = Path(spec.argv[-1])
            outcome = _observation(_serving_plan())
            outcome["solve"]["recommended_deployment"]["best_configuration"]["used_dies"] = 8
            response.write_text(json.dumps({"ok": True, "result": outcome}), encoding="utf-8")
        else:
            time.sleep(spec.deadline.remaining_s())
        timed_out = len(deadlines) > 1
        return ProcessOutcome(
            outcome=OutcomeState.FAILED if timed_out else OutcomeState.SUCCEEDED,
            exit_code=-9 if timed_out else 0, stdout=b"", stderr=b"", stdout_truncated=False,
            stderr_truncated=False, timed_out=timed_out, cancelled=False, elapsed_ms=0.0,
        )

    monkeypatch.setattr(mc, "run_owned", run_worker)
    summary = mc.run_model_ceiling(
        model=_MODEL, sku="Ascend910_9392", contexts="128:16,256:16,384:16", num_devices=8,
        budget_s=0.8, sim_timeout_s=50, target="local", auto_calibration=False, offload_machines=(),
        local_probe=router.LocalProbeSnapshot(cpu_count=16, total_ram_gib=64, available_ram_gib=48),
        options=WorkflowRunOptions(state_dir=tmp_path / "state"),
    )
    assert summary.exit_code is ExitCode.DOMAIN_GATE_3
    receipt = summary.to_dict()
    assert receipt["status"] == "partial_budget_exceeded"
    assert receipt["budget_exceeded"] is True
    assert receipt["budget_s"] == 0.8
    assert receipt["completed_candidates"] == 1
    assert receipt["total_candidates"] == 3
    assert receipt["c11_active"] is False
    assert receipt["best_feasible_so_far"]["metrics"]["goodput_output_tps_per_die"] == 96.0
    assert receipt["remediation"]
    assert len(deadlines) == 2 and deadlines[0] == deadlines[1]
    capture = capsys.readouterr()
    assert capture.out == ""
    beats = [json.loads(line) for line in capture.err.splitlines() if line.startswith("{")]
    assert len(beats) >= 2
    assert all(beat["schema"] == "mindie-sim-heartbeat/1" and beat["total"] == 3 for beat in beats)
    assert all(beat["active_workers"] <= 1 and beat["c11_active"] is False for beat in beats)
    assert [beat["elapsed_s"] for beat in beats] == sorted(beat["elapsed_s"] for beat in beats)
    assert [beat["heartbeat_ts"] for beat in beats] == sorted(beat["heartbeat_ts"] for beat in beats)
    assert "heartbeat_ts" not in json.dumps(receipt)


def test_isolated_worker_gets_remaining_budget_and_result_grace(monkeypatch, sweep_clock):
    def run_worker(spec):
        request = json.loads(Path(spec.argv[-2]).read_text(encoding="utf-8"))
        assert request["call_kwargs"]["budget_s"] == 9.5
        assert request["call_kwargs"]["deadline_monotonic"] == 109.5
        Path(spec.argv[-1]).write_text('{"ok":true,"result":{"solve":{}}}', encoding="utf-8")
        return ProcessOutcome(
            outcome=OutcomeState.SUCCEEDED, exit_code=0, stdout=b"", stderr=b"", stdout_truncated=False,
            stderr_truncated=False, timed_out=False, cancelled=False, elapsed_ms=0.0,
        )

    monkeypatch.setattr(mc, "run_owned", run_worker)
    assert mc._invoke_ceiling_cell_isolated(
        {"call_kwargs": {}}, target_sku=_CELL.sku, deadline=core_outcome.Deadline(110, cleanup_grace_s=0.5),
    ) == {"solve": {}}


def test_single_cell_router_grants_workers_for_the_candidate_pool():
    evidence = {"runtime_environment": {
        "c11_accel_available": True, "c11_accel_active": False, "native_steps": 0,
        "native_step_verified": True, "execution_backend": "python",
    }}
    probe = replace(
        router._local_probe_snapshot("0.2.0", evidence), cpu_count=32, available_ram_gib=64, swap_used_pct=0.0,
    )
    decision = router.route_workload(
        OffloadPolicy(WorkloadTier.T1, "workflow", "model-ceiling", force_local=True, requested_jobs=16),
        local_probe=probe, machines=(),
        ram_checker=lambda *, min_available_bytes: LocalRamCheckResult(
            True, 64 << 30, min_available_bytes, 128 << 30, "linux",
        ),
    )
    assert not probe.c11_ready
    assert probe.c11_accel_active is False
    assert decision.resolved_jobs == 16


def test_matching_ceiling_efficiency_reuses_winner_timeline(monkeypatch):
    from mindie_agent.integrations.sim_adapter import run_sim_model_ceiling
    from mindie_agent.sim.public import workflow_facade

    def replay(*_args, **_kwargs):
        pytest.fail("The winner already has a causal timeline for this geometry")

    monkeypatch.setattr(workflow_facade, "analyze_efficiency_4d", replay)
    result = run_sim_model_ceiling(
        "qwen3-8b", sku="Ascend950DT_9582", layers=1, num_devices=1, max_sequences_per_dp=1,
        prompt_tokens=64, output_tokens=8, tpot_slo_ms=50, jobs=1,
    )

    assert result["solve"]["domain_outcome"] == "ok"
    winner = result["solve"]["bottleneck_roofline"]
    efficiency = result["efficiency_4d"]
    assert efficiency["roofline"]["realized_ms"] == pytest.approx(winner["step_ms"], abs=1e-6)
    assert efficiency["efficiency_4d"]["compute_eff"] == pytest.approx(winner["roofline"]["cube_mfu"], abs=1e-6)


@pytest.mark.parametrize(("workflow_mode", "solve_kwargs", "expected_mode", "expected_formula"), [
    ("modeling", {}, "modeling", True),
    ("analytical", {}, "modeling", True),
    ("simulation", {}, "simulation", False),
    ("modeling", {"allow_unbound_formula": False}, "modeling", False),
    ("modeling", {"target_track": "proposed"}, "modeling", False),
])
def test_ceiling_worker_forwards_mode_and_formula_policy(
    workflow_mode, solve_kwargs, expected_mode, expected_formula,
):
    cell = mc.CeilingGridCell(
        "Ascend950DT_9582", "a5_pod", 1, "pd_prefill", 32, 1, 20.0, None, solve_mode=workflow_mode,
    )
    model = mc.ResolvedModelTarget("qwen3-8b", "digest", "qwen3-8b", "qwen3")
    result = mc._evaluate_cell_causal_via_bridge(
        cell, model, None, allow_cross_sku_overlay=False,
        solve_kwargs={"layers": 1, "max_sequences_per_dp": 1, **solve_kwargs},
        deadline=core_outcome.Deadline.from_timeout(15, cleanup_grace_s=0),
    )["solve"]
    assert result["domain_outcome"] == "ok"
    assert (result["mode"], result["allow_unbound_formula"]) == (expected_mode, expected_formula)


def test_analytical_workflow_preview_uses_catalog_counts_without_launching_solver(tmp_path, monkeypatch):
    def launch_worker(*_args, **_kwargs):
        pytest.fail("The analytical preview launched a simulation worker")

    monkeypatch.setattr(mc, "run_owned", launch_worker)
    output = tmp_path / "out"
    summary = mc.run_model_ceiling(
        model="qwen3-8b", sku="Ascend950DT_9582", num_devices=1, contexts="4096:1024",
        solve_mode="analytical_preview", auto_calibration=False, quiet=True,
        out_dir=output, options=WorkflowRunOptions(state_dir=tmp_path / "state"),
    )
    assert summary.exit_code is ExitCode.OK
    report = json.loads((output / "ceiling_report.v1.json").read_text(encoding="utf-8"))
    assert report["model"]["total_params_b"] == report["model"]["active_params_b"] == 8.190735360
    assert report["domain_outcome"] == "preview"
    point, = report["points"]
    assert point["roofline"]["prefill"]["ideal_ms"] > 0
    assert point["roofline"]["decode"]["ideal_ms"] > 0
    assert point["feasible"] is None


def test_partial_worker_frontier_is_preserved_for_a_retryable_cell(tmp_path, monkeypatch):
    frontier = [{"used_dies": 1, "goodput_cluster_tps": 123.0}]
    coverage = {"status": "partial_budget_exceeded", "completed_candidates": 1}
    monkeypatch.setattr(mc, "_evaluate_cell_causal_via_bridge", lambda *args, **kwargs: {"solve": {
        "domain_outcome": "partial", "pareto_frontier": frontier, "coverage_receipt": coverage,
    }})
    monkeypatch.setattr(router, "route_workload", lambda *args, **kwargs: SimpleNamespace(
        location="local", target_host=None, resolved_jobs=1, notice=None, reasons=(), outer_timeout_s=None,
    ))
    summary = mc.run_model_ceiling(
        model=_MODEL, sku=_CELL.sku, contexts="128:16", num_devices=1, quiet=True,
        local_probe=router.LocalProbeSnapshot(16, 64, 48), auto_calibration=False,
        options=WorkflowRunOptions(state_dir=tmp_path / "state"),
    )
    assert summary.error_code == "SIM_BUDGET_EXHAUSTED"
    artifact, = (item for item in summary.artifacts if item.kind == "ceiling_partial_candidate_frontier")
    evidence = json.loads(Path(artifact.path).read_text(encoding="utf-8"))
    assert evidence["pareto_frontier"] == frontier
    assert evidence["coverage_receipt"] == coverage


@pytest.mark.parametrize("flag", ("--analytical-only", "--analytical-preview"))
def test_ceiling_cli_alias_selects_preview_and_auto_workers(flag):
    from mindie_agent.workflows.cli import _build_model_ceiling_parser, _build_resume_parser

    ceiling = _build_model_ceiling_parser()
    assert ceiling.parse_args([flag]).solve_mode == "analytical_preview"
    assert ceiling.parse_args([flag]).workers is None
    assert ceiling.parse_args(["--workers", "auto"]).workers == "auto"
    assert ceiling.parse_args(["--workers", "16"]).workers == 16
    resume = _build_resume_parser()
    assert resume.parse_args(["campaign"]).workers is None
    assert resume.parse_args(["campaign", "--workers", "32"]).workers == 32
