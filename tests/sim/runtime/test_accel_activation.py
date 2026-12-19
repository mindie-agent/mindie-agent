# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise cache policy at real C11 engine, CLI, sweep and solver boundaries."""

from __future__ import annotations

from pathlib import Path

import pytest
from mindie_agent.sim import runtime_advisor, solve
from mindie_agent.sim.cli.runner import _ensure_c11_accel_ready
from mindie_agent.sim.prediction.engine import Engine, Resource
from mindie_agent.sim.prediction.runtime import accel_build
from mindie_agent.sim.prediction.runtime.accel_bridge import AUTO_MIN_TASKS
from mindie_agent.sim.prediction.runtime.accel_loader import AccelUnavailable
from mindie_agent.sim.sweep.engine import c11_backend_active

pytestmark = pytest.mark.tier1
_NEEDS_COMPILER = pytest.mark.skipif(not accel_build.discover_compiler()[0].present, reason="Cold cache needs a C compiler")


@pytest.fixture(autouse=True)
def _cold_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MINDIE_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv("MINDIE_SIM_ACCEL", "auto")
    for key in ("ACCEL_READ_ONLY", "NO_AUTO_BUILD", "DISABLE_ACCEL"):
        monkeypatch.delenv(f"MINDIE_SIM_{key}", raising=False)


def _advance(tasks: int = 2 * AUTO_MIN_TASKS) -> tuple[float, int]:
    engine = Engine((Resource("vec", 1.0),))
    try:
        for i in range(tasks):
            engine.submit(f"op-{i}", {"vec": 1.0})
        engine.advance()
        return engine.now, engine.native_steps
    finally:
        engine.close()


@_NEEDS_COMPILER
def test_auto_attaches_only_for_eligible_work_and_respects_opt_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    assert not c11_backend_active()
    assert _advance(1) == (1.0, 0)
    assert not accel_build.cache_root().exists()
    elapsed, native = _advance()
    assert native > 0 and c11_backend_active()
    host = runtime_advisor.probe_host_environment()
    assert host["execution_backend"] == runtime_advisor.BACKEND_UNOBSERVED
    assert host["c11_accel_available"] and not host["execution_observed"]
    monkeypatch.setenv("MINDIE_SIM_ACCEL_READ_ONLY", "1")
    assert _advance() == (elapsed, native)
    monkeypatch.setenv("MINDIE_SIM_DISABLE_ACCEL", "1")
    assert _advance() == (elapsed, 0)
    assert not c11_backend_active()
    assert not solve._probe_native_readiness().native_step_verified
    assert not runtime_advisor.probe_preflight_c11()
    assert runtime_advisor.doctor_report(compile_accel=False)["ok"] is False
    assert runtime_advisor.probe_host_environment()["execution_backend"] == runtime_advisor.BACKEND_PYTHON_REQUESTED


@pytest.mark.parametrize("flag", ["ACCEL_READ_ONLY", "NO_AUTO_BUILD", "DISABLE_ACCEL"])
def test_cold_auto_can_run_without_cache_writes(flag: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setenv(f"MINDIE_SIM_{flag}", "1")
    _ensure_c11_accel_ready("predict")
    assert _advance() == (2 * AUTO_MIN_TASKS, 0)
    if flag != "NO_AUTO_BUILD":
        assert not runtime_advisor.probe_native_execution_readiness(compile_accel=True).native_step_verified
        runtime_advisor.probe_host_environment(ensure_accel=True, verify_accel=True)
    assert not accel_build.cache_root().exists()


def test_required_native_fails_without_writing_a_read_only_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setenv("MINDIE_SIM_ACCEL_READ_ONLY", "1")
    monkeypatch.setenv("MINDIE_SIM_ACCEL", "c")
    with pytest.raises(AccelUnavailable):
        _advance()
    assert not accel_build.cache_root().exists()


@pytest.mark.case_timeout(45)
@_NEEDS_COMPILER
def test_multi_sku_reports_actual_steps_without_changing_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
    from mindie_agent.sim.api import compare_skus
    from mindie_agent.sim.schema.json_wire import PlainJsonValue

    assert accel_build.build_accel()["library_ready"]
    skus = ("Ascend910_9362", "Ascend910_9392")

    def evaluate(mode: str) -> tuple[list[PlainJsonValue], int]:
        monkeypatch.setenv("MINDIE_SIM_ACCEL", mode)
        report = compare_skus(
            "qwen3-8b", skus, layers=1, parallel={"tp": 1}, context=64, sla_ms=None, jobs=1,
            admission_mode=SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE, emit_advisory=False,
        )
        coverage, env, rows = report["execution_coverage"], report["runtime_environment"], report["skus"]
        assert isinstance(coverage, dict) and isinstance(env, dict) and isinstance(rows, list)
        assert coverage["engines_reported"] == len(rows) == len(skus)
        assert env["engine_backend"] == coverage["execution_backend"]
        assert env["c11_accel_active"] is (mode == "c")
        assert env["execution_observed"] is True
        native, python = coverage["native_steps"], coverage["python_steps"]
        assert type(native) is int and type(python) is int
        assert (native > 0) == (mode == "c")
        metrics = []
        for sku, row in zip(skus, rows, strict=True):
            assert isinstance(row, dict) and row["sku"] == sku
            profile = row["runtime_profile"]
            assert isinstance(profile, dict) and profile["hardware_sku"] == sku
            metrics.append(row["metrics"])
        return metrics, native + python

    baseline, steps = evaluate("python")
    assert steps > 0
    assert evaluate("c") == (baseline, steps)


def test_sku_comparison_rejects_a_conflicting_resolved_topology() -> None:
    from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
    from mindie_agent.sim.api import compare_skus
    from mindie_agent.sim.ir.bindings import ModelingError

    with pytest.raises(ModelingError, match="sku_parallel_constraint_mismatch:expert_tp"):
        compare_skus(
            "qwen3-8b", ("Ascend910_9362", "Ascend910_9392"), layers=1, parallel={"tp": 1, "etp": 2},
            admission_mode=SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE, jobs=1, emit_advisory=False,
        )


def test_sku_comparison_rejects_ambiguous_spec_options() -> None:
    from mindie_agent.sim.api import compare_skus
    from mindie_agent.sim.ir.bindings import ModelingError

    skus = ("Ascend910_9362", "Ascend910_9392")
    with pytest.raises(ModelingError, match="conflicting_optimization:engram_cpu_offload"):
        compare_skus("qwen3-8b", skus, optimizations=["engram_cpu_offload"], engram_cpu_offload=False)
    with pytest.raises(ModelingError, match="expected_boolean_optimization:quant"):
        compare_skus("qwen3-8b", skus, exclude_optimizations=["quant"])
    with pytest.raises(ModelingError, match="requires_explicit_parallel_axes"):
        compare_skus("qwen3-8b", skus, parallel="auto")
    with pytest.raises(ModelingError, match="duplicate_parallel_axes:dcp"):
        compare_skus("qwen3-8b", skus, parallel={"cp": 1}, dcp=2)
    with pytest.raises(ModelingError, match="conflicting_hardware"):
        compare_skus("qwen3-8b", ({"sku": skus[0], "base_hardware": skus[1]}, skus[1]))


@pytest.mark.case_timeout(45)
def test_efficiency_distinguishes_engine_steps_from_kernel_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
    from mindie_agent.sim.agent.efficiency import evaluate_efficiency, project_efficiency
    from mindie_agent.sim.hub.spine import CanonicalOriginSpine
    from mindie_agent.sim.schema.step import StepRequest
    from tests.sim._support.clean_step import compose_clean_case

    monkeypatch.setenv("MINDIE_SIM_ACCEL", "python")
    mode = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
    case = compose_clean_case("qwen3-8b", "Ascend910_9362", layers=1, admission_mode=mode)
    for scope in ("body", "model"):
        request = StepRequest(phase="decode", context=64, scope=scope, admission_mode=mode)
        usage = evaluate_efficiency(case, request, None)["accelerator_use"]
        assert isinstance(usage, dict) and usage["native_steps"] == 0
        count = usage["python_steps"]
        assert type(count) is int and count > 0 and count != usage["python_continuation_count"]
    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(request)
    plan = spine.compile_physical_plan(invocation.program, invocation)
    winner = spine.evaluate(plan, request.scope)
    projected = project_efficiency(winner, request)["accelerator_use"]
    assert isinstance(projected, dict) and projected["native_steps"] is projected["python_steps"] is None
    assert projected["python_continuation_count"] == winner.summary.python_continuation_count
