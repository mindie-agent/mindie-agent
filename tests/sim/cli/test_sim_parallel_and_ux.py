# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression tests for Sim parallel execution, DP dedup, C11 auto-build, and CLI UX guidance."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from mindie_agent.coord.compile_lease import _resolve_target_machine
from mindie_agent.coord.container_provision import (
    ContainerProvisionError,
    _resolve_machine_for_container,
)
from mindie_agent.coord.host_queue_client import HostQueueError
from mindie_agent.coord.machines import MachinesRegistry
from mindie_agent.sim import runtime_advisor
from mindie_agent.sim.cli.commands import run_explain, run_sweep
from mindie_agent.sim.cli.parser import parse_cli_args
from mindie_agent.sim.cli.runner import _capability_gap_remediation, _main
from mindie_agent.sim.frontend import compile_logical_step
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import ModelingError
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.common import CapabilityGap
from mindie_agent.sim.spec import (
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    ParallelSpec,
    SimDiagnosticError,
    SimulationSpec,
)
from mindie_agent.sim.sweep.mapreduce import resolve_parallel_workers


def test_resolve_parallel_workers_respects_pytest_guard_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MINDIE_GRANTED_WORKERS", raising=False)
    # Default "auto" inside pytest stays 1 to prevent pytest-xdist oversubscription.
    assert resolve_parallel_workers("auto", task_count=8) == 1
    assert resolve_parallel_workers(None, task_count=8) == 1
    assert resolve_parallel_workers(1, task_count=8) == 1
    assert 1 <= resolve_parallel_workers(2, task_count=8) <= 2
    with pytest.raises(ModelingError, match="invalid_jobs"):
        resolve_parallel_workers("0", task_count=4)
    with pytest.raises(ModelingError, match="invalid_jobs"):
        resolve_parallel_workers("not-an-int", task_count=4)
    with pytest.raises(ModelingError, match="invalid_jobs"):
        resolve_parallel_workers(True, task_count=4)


def test_sim_sweep_parallel_jobs_matches_serial_and_enforces_budget() -> None:
    base_argv = [
        "sweep",
        "--model", "qwen3-30b-a3b",
        "--hardware", "Ascend910B4",
        "--num-devices", "1",
        "--tp-grid", "1",
        "--batch-grid", "1,2",
        "--layers", "1",
        "--quant", "bf16",
        "--phase", "decode",
        "--ctx", "256",
        "--admission-tier", "structural_probe",
        "--stdout-only",
    ]
    serial = run_sweep(parse_cli_args([*base_argv, "--jobs", "1"]))
    parallel = run_sweep(parse_cli_args([*base_argv, "--jobs", "2"]))
    assert serial.exit_code == 0 and parallel.exit_code == 0
    assert serial.payload["pareto_labels"] == parallel.payload["pareto_labels"]
    assert serial.payload["points"] == parallel.payload["points"]

    exhausted = run_sweep(parse_cli_args([*base_argv, "--budget-s", "0.000001", "--jobs", "1"]))
    assert exhausted.exit_code == 3
    assert exhausted.domain_error_code == "SIM_BUDGET_EXHAUSTED"
    cov = exhausted.payload["coverage_receipt"]
    assert isinstance(cov, dict)
    assert cov["budget_exceeded"] is True
    assert cov["completed_candidates"] < cov["total_candidates"]

    with pytest.raises(SimDiagnosticError) as exc_info:
        run_sweep(parse_cli_args([*base_argv, "--jobs", "0"]))
    assert exc_info.value.code == "SIM_CLI_INVALID_JOBS"


def test_sim_explain_opportunities_parallel_jobs_deterministic() -> None:
    base_argv = [
        "explain",
        "--model", "qwen3-30b-a3b",
        "--hardware", "Ascend910B4",
        "--num-devices", "1",
        "--tp", "1",
        "--dp", "1",
        "--ep", "1",
        "--layers", "1",
        "--quant", "bf16",
        "--phase", "decode",
        "--bs", "1",
        "--ctx", "256",
        "--admission-tier", "structural_probe",
        "--opportunities",
        "--max-trials", "2",
        "--stdout-only",
    ]
    serial = run_explain(parse_cli_args([*base_argv, "--jobs", "1"]))
    parallel = run_explain(parse_cli_args([*base_argv, "--jobs", "2"]))
    assert serial.exit_code == 0 and parallel.exit_code == 0
    assert serial.payload["prediction"] == parallel.payload["prediction"]
    assert serial.payload["modeling_report"] == parallel.payload["modeling_report"]


def test_dp_replica_dedup_exact_receipt_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    from mindie_agent.sim.resolve.deployment import deployment_primitives
    from mindie_agent.sim.spec import OptimizationSpec

    monkeypatch.setenv("MINDIE_SIM_ACCEL", "python")
    for graph_capture in ("full", "eager"):
        spec = SimulationSpec(
            model="qwen3-30b-a3b",
            hardware=HardwareTarget(sku="Ascend910B4", num_devices=2),
            parallel=ParallelSpec(dp=2, tp=1, ep=1),
            opt=OptimizationSpec(graph_capture=graph_capture),
            expert=ExpertOverrides(layers=1),
            admission_tier="structural_probe",
        )
        step = resolve_step(
            resolve_scenario(spec, enforce_production_admission=False),
            DecodeRequest(bs=1, ctx=256),
        )
        compiled = compile_logical_step(step)
        spine = CanonicalOriginSpine.from_deployment(
            compiled.build_result.deployment,
            deployment_primitives(step.scenario),
        )
        plan = compiled.physical_plan
        kernels = tuple(op for _, ops in plan.kernels_by_rank for op in ops)
        submitted = spine._submit_independent(plan, kernels, primitive_table=spine.primitive_table)
        assert submitted.replay_dies == {0: 0, 1: 0}

        receipt_dedup = spine.evaluate(plan, reuse_periodic_lowering=True)
        receipt_full = spine.evaluate(plan, reuse_periodic_lowering=False)
        assert receipt_dedup.summary.step_span_ns == receipt_full.summary.step_span_ns
        assert receipt_dedup.receipt_sha256 == receipt_full.receipt_sha256


def test_capability_gap_remediation_guides_to_onboarding_sdk(
    capsys: pytest.CaptureFixture[str],
) -> None:
    gap = CapabilityGap(
        capability="gqa_block_sparse_attention",
        entry="a5_cann_gbsa",
        code="SIM_CAPABILITY_GAP_V021",
        kind="unmodeled_capability",
        message=(
            "executable_abi_unavailable:s0.l3.attn:gqa:gqa_block_sparse_attention:"
            "rejected_dtype:operand_tuple_mismatch:a5_cann_gbsa"
        ),
    )
    rem = _capability_gap_remediation(gap)
    assert "mindie_agent.sim.onboarding" in rem
    assert "run_operator_onboarding" in rem
    assert "mindie-agent guide show model" in rem

    def _raise_gap(_args: object) -> None:
        raise gap

    argv_text = ["predict", "--model", "qwen3-30b-a3b", "--hardware", "Ascend910B4", "--stdout-only"]
    rc_text = _main(argv_text, execute=_raise_gap)
    captured_text = capsys.readouterr()
    assert rc_text == 2
    assert "remediation:" in captured_text.err
    assert "mindie_agent.sim.onboarding" in captured_text.err

    rc_json = _main([*argv_text, "--json"], execute=_raise_gap)
    captured_json = capsys.readouterr()
    assert rc_json == 2
    doc = json.loads(captured_json.out)
    assert doc["error_code"] == "SIM_CAPABILITY_GAP"
    assert "mindie_agent.sim.onboarding" in doc["remediation"]


def test_container_and_lease_empty_registry_hints_local_coordinator(tmp_path: Path) -> None:
    missing_path = tmp_path / "machines.json"
    empty_reg = MachinesRegistry(schema_version="mindie-machines/2", path=missing_path, machines={})

    with pytest.raises(ContainerProvisionError) as c_exc:
        _resolve_machine_for_container(
            "a5-dev",
            registry=empty_reg,
            machines_path=missing_path,
            config_home=tmp_path,
        )
    assert c_exc.value.error_code == "MACHINE_NOT_FOUND"
    assert "remote_Bash" in (c_exc.value.remediation or "")
    assert "coordinator workstation" in (c_exc.value.remediation or "")

    with pytest.raises(HostQueueError) as l_exc:
        _resolve_target_machine("a5-dev", machine=None, registry=empty_reg)
    assert l_exc.value.error_code == "MACHINE_NOT_FOUND"
    assert "remote_Bash" in (l_exc.value.remediation or "")


def test_runtime_advisor_hints_drop_deleted_sim_commands() -> None:
    deleted = ("mindie sim doctor", "mindie sim build-accel", "mindie sim compare-skus", "mindie sim sla")
    joined_actions = " ".join(runtime_advisor._PREFLIGHT_ACTIONS)
    for cmd in deleted:
        assert cmd not in joined_actions
    env = runtime_advisor.probe_host_environment(ensure_accel=False, verify_accel=False)
    advisory = runtime_advisor._agent_offload_guidance(
        {**env, "execution_backend": runtime_advisor.BACKEND_PYTHON},
        estimated_work_units=runtime_advisor.HEAVY_WORK_UNIT_THRESHOLD,
    )
    joined_steps = " ".join(advisory["agent_steps"])
    for cmd in deleted:
        assert cmd not in joined_steps
    assert "mindie sim sweep" in joined_steps
