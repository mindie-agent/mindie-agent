# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression coverage for the Sim CLI result and host admission protocols."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest
from mindie_agent.core.cli_kit import (
    SPILL_THRESHOLD_BYTES,
    UNIFIED_EXIT_CODES,
    read_owned_spill,
    sanitize_argument_error,
)
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.sim.cli import _main, parser
from mindie_agent.sim.cli.commands import load_cli_json, read_json
from mindie_agent.sim.cli.export import _read_bounded_json_object
from mindie_agent.sim.cli.matrix import matrix_main
from mindie_agent.sim.cli.options import load_hardware_derivation, load_hardware_derivations
from mindie_agent.sim.cli.report import _load_rewrite_plan, resolve_auto_va_policy
from mindie_agent.sim.compose import compose_case

SOLVE = ("solve", "--model", "qwen3-32b", "--deployment", "colocated", "--num-devices", "32")
COMPOSE = ("compose", "--model", "qwen3-32b", "--hardware", "a5", "--layers", "2",
           "--tp", "1", "--dp", "1", "--prompt-tokens", "16", "--output-tokens", "4")
COMMANDS = (
    SOLVE,
    ("sweep", "case.json"),
    ("sla", "case.json"),
    ("matrix", "--models", "qwen3-32b", "--plan-only"),
    ("report", "--model", "qwen3-32b", "--hardware", "a5", "--stdout-only"),
    ("export", "--model", "qwen3-32b", "--hardware", "a5", "--stdout-only"),
)


@pytest.fixture
def tiny_case(tmp_path):
    path = tmp_path / "case.json"
    case = compose_case("qwen3-32b", "a5", tp=1, dp=1, layers=2, prompt_tokens=16, output_tokens=4)
    path.write_text(json.dumps(case), encoding="utf-8")
    return path


def envelope(capsys, rc):
    captured = capsys.readouterr()
    assert len(captured.out.encode("utf-8")) <= SPILL_THRESHOLD_BYTES
    assert captured.out.count("\n") == 1
    result = json.loads(captured.out)
    assert result["schema"] == "mindie.result/1"
    assert result["is_error"] == (rc != 0)
    assert result["outcome"] == ("failed" if rc else "succeeded")
    assert result["exit_code"] == rc
    return result, captured.err


@pytest.mark.parametrize(("payload", "rc", "error"), [
    ({"foo": "ok"}, 0, None),
    ({"domain_outcome": "infeasible", "error_code": "SIM_INFEASIBLE_HBM_OOM",
      "infeasible_receipt": {"reason": "hbm_oom", "min_feasible_dies": 4}}, 3, "SIM_INFEASIBLE_HBM_OOM"),
    ({"domain_outcome": "partial", "error_code": "SIM_BUDGET_EXHAUSTED",
      "coverage_receipt": {"status": "partial_budget_exceeded", "completed_candidates": 2}},
     3, "SIM_BUDGET_EXHAUSTED"),
])
def test_local_result(capsys, payload, rc, error):
    assert _main((*SOLVE, "--json"), execute=lambda _: payload) == rc
    result, _ = envelope(capsys, rc)
    assert result["error_code"] == error
    assert result["payload"] == {"domain_outcome": "ok", **payload}
    assert {0, 1, 2, 3, 4, 10, 11, 130} == UNIFIED_EXIT_CODES


def test_placed_result_forwarding(capsys):
    witness = {"reason": "hbm_oom", "tried_dies": [2], "min_feasible_dies": 4}
    payload = {"domain_outcome": "infeasible", "infeasible_receipt": witness,
               "error_code": "SIM_INFEASIBLE_HBM_OOM"}

    def place(argv, target, *, force_local, as_json):
        assert target == "auto"
        assert not force_local
        assert as_json
        return _main((*argv, "--json"), execute=lambda _: payload)

    assert _main((*SOLVE, "--target", "auto", "--json"), run_placed=place) == 3
    assert envelope(capsys, 3)[0]["payload"]["infeasible_receipt"] == witness


@pytest.mark.parametrize(("exc", "rc", "domain"), [
    (RuntimeError("HF_TOKEN=" + "hf_" + "1234567890" * 2 + r" C:\Users\testuser\config.json"), 1, "runtime_error"),
    (KeyboardInterrupt(), 130, "cancelled"),
])
def test_runtime_error_and_interrupt_are_redacted(capsys, exc, rc, domain):
    def fail(_):
        raise exc

    assert _main((*SOLVE, "--json"), execute=fail) == rc
    result, stderr = envelope(capsys, rc)
    assert result["payload"]["domain_outcome"] == domain
    text = json.dumps(result) + stderr
    assert "testuser" not in text
    assert "12345678901234567890" not in text


def test_usage_help_and_retired_flags(capsys):
    assert _main(("unknown-verb", "--json")) == 2
    assert envelope(capsys, 2)[0]["error_code"] == "UNKNOWN_SUBCOMMAND"
    assert _main(("solve", "--model", "qwen3-32b", "--json")) == 2
    message = envelope(capsys, 2)[0]["message"]
    assert "--deployment" in message
    assert "--deployment-mode" not in message
    assert _main((*SOLVE, "--prefix-hit-rate", "0.5", "--json")) == 2
    envelope(capsys, 2)
    assert _main(("--help",)) == 0
    assert "matrix" in capsys.readouterr().out.split("positional arguments:", 1)[-1]
    assert parser().parse_args(["predict", "case.json", "--phase", "denoise_step"]).phase == "denoise_step"


@pytest.mark.parametrize("route", [("reconcile-campaign",), ("obs", "reconcile-campaign")])
def test_retired_campaign_route_returns_usage_error(capsys, route):
    assert _main((*route, "--campaign", "campaign.json", "--json")) == 2
    result, stderr = envelope(capsys, 2)
    assert result["payload"]["domain_outcome"] == "usage_error"
    assert "ModuleNotFoundError" not in json.dumps(result) + stderr
    assert "diff-campaigns" in result["message"]


@pytest.mark.parametrize("prefix", ["argument ", ""])
def test_argument_values_are_redacted_before_secret_rules(prefix, capsys):
    secret = "MY_RAW_SECRET_VALUE"
    message = sanitize_argument_error(f"{prefix}--token: invalid int value: '{secret}'")
    assert "--token:" in message
    assert secret not in message
    assert sanitize_argument_error(f"unrecognized arguments: --token={secret} {secret}") == "unrecognized arguments: --token"
    assert _main((*COMPOSE, "--num-devices", secret, "--json")) == 2
    result, stderr = envelope(capsys, 2)
    assert "--num-devices" in result["message"]
    assert secret not in json.dumps(result) + stderr


@pytest.mark.parametrize("command", ["compose", "catalog", "predict-step"])
def test_large_non_plan_json_keeps_command_fields_and_spills(monkeypatch, tmp_path, capsys, tiny_case, command):
    data_home = tmp_path / "data"
    monkeypatch.setenv("MINDIE_DATA_HOME", str(data_home))
    argv, fields = {
        "compose": (COMPOSE, {"model", "machine", "workload"}),
        "catalog": (("catalog",), {"result"}),
        "predict-step": (
            ("predict-step", str(tiny_case), "--phase", "decode", "--tokens", "1", "--context", "16",
             "--sequences", "1", "--scope", "model", "--admission-mode", "uncertified_structural_probe"),
            {"graph_id", "span_ms", "operators"},
        ),
    }[command]
    assert _main((*argv, "--json")) == 0
    result, _ = envelope(capsys, 0)
    assert fields <= result["payload"].keys()
    assert result["spill"] is not None
    full = json.loads(read_owned_spill(result["spill"]["path"], data_home=data_home))
    assert fields <= full.keys()
    assert full["domain_outcome"] == "ok"


@pytest.mark.parametrize("stdout_only", [False, True])
def test_oversized_solve_keeps_compact_recommendation(monkeypatch, tmp_path, capsys, stdout_only):
    data_home = tmp_path / "data"
    monkeypatch.setenv("MINDIE_DATA_HOME", str(data_home))
    best = {"deployment_mode": "colocated", "best_configuration": {"parallel": {"tp": 4}, "b_feasible": 2}}
    recommendation = {**best, "runner_ups": [{"text": "集群" * 800}] * 5, "candidates": [1, 2]}
    assert _main((*SOLVE, "--stdout-only" if stdout_only else "--json"),
                 execute=lambda _: {"recommended_deployment": recommendation}) == 0
    result, _ = envelope(capsys, 0)
    assert result["payload"]["recommended_deployment"] == best
    if stdout_only:
        assert result["spill"] is None
        assert not data_home.exists()
    else:
        spill = result["spill"]
        full = json.loads(read_owned_spill(spill["path"], data_home=data_home))
        assert full["recommended_deployment"] == recommendation


@pytest.mark.parametrize("command", COMMANDS)
@pytest.mark.parametrize("invalid", ["0", "-1", "NaN", "inf"])
def test_budget_rejected_before_execution(capsys, monkeypatch, command, invalid):
    assert _main((*command, "--json", "--budget-s", invalid), execute=lambda _: pytest.fail("executed")) == 2
    envelope(capsys, 2)
    monkeypatch.setenv("MINDIE_SIM_BUDGET_S", invalid)
    assert _main((*command, "--json"), execute=lambda _: pytest.fail("executed")) == 2
    assert "MINDIE_SIM_BUDGET_S" in envelope(capsys, 2)[0]["message"]


@pytest.mark.parametrize("device_args", [(), ("--num-devices", "8"), SOLVE[-2:]])
def test_admission_and_acknowledged_budget(monkeypatch, capsys, device_args):
    from mindie_agent.sim import runtime_advisor
    from mindie_agent.sim.cli import commands

    monkeypatch.setattr(runtime_advisor, "probe_preflight_c11", lambda: False)
    monkeypatch.setattr(runtime_advisor, "resolve_jobs", lambda *_args, **_kwargs: 1)
    calls = []
    monkeypatch.setattr(commands, "_run_solve", lambda *args: calls.append(args) or {"ok": True})
    argv = (*SOLVE[:-2], *device_args, "--json")
    assert _main(argv) == 3
    result, _ = envelope(capsys, 3)
    assert result["error_code"] == "local_compute_insufficient"
    assert result["payload"]["decision"] == "offload_recommended"
    assert result["payload"]["candidate_count"] > (int(device_args[-1]) if device_args else 1)
    assert not calls
    assert _main((*argv, "--allow-slow-local")) == 0
    envelope(capsys, 0)
    assert _main((*argv, "--budget-s", "1")) == 0
    envelope(capsys, 0)
    assert len(calls) == 2


def test_budget_expiry_and_stderr_heartbeat(monkeypatch, capsys):
    from mindie_agent.sim import runtime_advisor
    from mindie_agent.sim.cli import export
    from mindie_agent.sim.prediction.runtime.engine import check_active_deadline

    monkeypatch.setenv("MINDIE_DFX_HEARTBEAT_INTERVAL_S", "0.1")
    monkeypatch.setattr(runtime_advisor, "probe_preflight_c11", lambda: False)

    def timeout(_args, execution):
        execution.heartbeat.update(1, 2, 1)
        time.sleep(0.15)
        check_active_deadline()
        pytest.fail("deadline disappeared")

    monkeypatch.setattr(export, "_run_oneshot_export", timeout)
    assert _main((*COMMANDS[-1], "--json", "--target-track", "target", "--budget-s", "0.12")) == 3
    result, stderr = envelope(capsys, 3)
    assert result["payload"]["coverage_receipt"]["budget_exceeded"] is True
    heartbeat = next(json.loads(line) for line in stderr.splitlines() if "mindie-sim-heartbeat/1" in line)
    assert heartbeat["stage"] == "export"
    assert heartbeat["total"] == 2
    assert heartbeat["completed"] == 1


def test_large_unicode_plan_compacts_each_stage(capsys):
    entry = {"text": "集群" * 800}
    plan = {
        "schema": "mindie-sim.serving-plan/2", "winner_origin_sha256": "winner",
        "workload_distribution": {"buckets": [entry] * 5, "dataset_sha256": "dataset"},
        "concurrency_ramp": {"b_goodput_opt": 3, "points": [{"b": i, **entry} for i in range(1, 9)]},
        "challenger_comparison": [{"id": i, "text": "壁" * 100} for i in range(60)],
        "framework_capability_gaps": [{"id": i, "text": "墙" * 100} for i in range(60)],
        "coverage_receipt": {"unresolved_candidates": list(range(100))},
    }
    assert _main((*SOLVE, "--stdout-only"), execute=lambda _: {"serving_plan": plan}) == 0
    compact = envelope(capsys, 0)[0]["payload"]["serving_plan"]
    assert len(json.dumps(compact, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) <= 13_500
    assert compact["workload_fingerprint"]["bucket_count"] == 5
    assert [row["b"] for row in compact["concurrency_ramp"]["points"]] == [1, 3]
    assert compact["omitted_challengers"] == 57
    assert compact["omitted_framework_capability_gaps_count"] == 57
    assert compact["coverage_receipt"]["unresolved_candidates_total"] == 100
    assert len(compact["coverage_receipt"]["unresolved_candidates"]) == 16


def test_doctor_no_compile_returns_cold_cache_readiness(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("MINDIE_CACHE_HOME", str(tmp_path))
    assert _main(("doctor", "--no-compile", "--json")) == 0
    receipt = envelope(capsys, 0)[0]["payload"]
    assert receipt["ok"] is False
    assert receipt["runtime_environment"]["library_reason"] == "library_not_built"


@pytest.mark.tier1
def test_compare_skus_honors_output_budget(isolated_short_root):
    result = run_owned(ProcessSpec(
        (sys.executable, "-m", "mindie_agent", "sim", "compare-skus", "--model", "qwen3-8b",
         "--skus", "a3", "a5", "--layers", "1", "--output-budget", "48", "--admission-mode", "uncertified_structural_probe", "--quiet", "--allow-slow-local"),
        deadline=Deadline.from_timeout(25),
        cwd=Path(__file__).resolve().parents[3],
        env_overrides=(("TMPDIR", str(isolated_short_root)),),
    ))
    assert result.exit_code == 0, result.stderr.decode()
    comparison = json.loads(result.stdout)
    assert comparison["output_budget"] == 48


def test_stdout_only_cold_cache_and_immutable_output(monkeypatch, tmp_path, capsys):
    from mindie_agent.sim.prediction.runtime import accel_build
    from mindie_agent.sim.schema.export_format import ArtifactDescriptor

    cold = tmp_path / "cache"
    cwd = tmp_path / "readonly"
    cwd.mkdir(mode=0o555)
    cold.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.setenv("MINDIE_CACHE_HOME", str(cold))
    sentinel = tmp_path / "user.json"
    sentinel.write_text("original", encoding="utf-8")

    def check(args):
        import os

        assert os.environ["MINDIE_SIM_ACCEL_READ_ONLY"] == "1"
        assert args.output is None
        accel_build.build_accel(read_only=True)
        return {"ok": True}

    assert _main((*SOLVE, "--stdout-only", "--output", str(sentinel)), execute=check) == 0
    assert envelope(capsys, 0)[0]["payload"]["artifact_availability"] == "not_published_stdout_only"
    assert list(cwd.iterdir()) == list(cold.iterdir()) == []
    assert sentinel.read_text(encoding="utf-8") == "original"
    assert ArtifactDescriptor.__dataclass_fields__["retention_class"].default == "user_deliverable_immutable"


@pytest.mark.parametrize("command", ["compose", "sweep", "sla", "matrix", "matrix-plan"])
def test_stdout_only_commands_write_no_files(monkeypatch, tmp_path, capsys, tiny_case, command):
    if command in {"matrix", "matrix-plan"}:
        from mindie_agent.sim.export.matrix_writer import (
            MatrixExportProjection,
            MatrixExportReceipt,
        )
        from mindie_agent.sim.public import reporting

        def prepare(_spec, *, plan_only, emit_bench_plan, **_options):
            assert plan_only == (command == "matrix-plan")
            assert not emit_bench_plan
            receipt = MatrixExportReceipt(
                out_dir="", tar_gz_path=None, bench_plan_paths=(), compat_v1_paths=(),
                model_count=1, sku_count=1, row_count=1, step_count=1, unique_kernel_count=1,
                sanitization_passed=True, manifest_json_path=None if plan_only else "manifest.json",
            )
            files = () if plan_only else (("manifest.json", b"{}"),)
            plans = (("a5.bench_plan_v2.json", b"{}"),) if plan_only else ()
            return MatrixExportProjection(files, plans, (), receipt)

        monkeypatch.setattr(reporting, "prepare_operator_matrix_export", prepare)

    cwd = tmp_path / "work"
    cold = tmp_path / "cache"
    data_home = tmp_path / "data"
    for directory in (cwd, cold, data_home):
        directory.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.setenv("MINDIE_CACHE_HOME", str(cold))
    monkeypatch.setenv("MINDIE_DATA_HOME", str(data_home))
    monkeypatch.setenv("MINDIE_DFX_DIR", str(tmp_path / "dfx"))
    existing = tmp_path / "existing.json"
    existing.write_bytes(b"existing")
    case_options = (str(tiny_case), "--admission-mode", "uncertified_structural_probe", "--context", "16", "--sla-ms", "1000",
                    "--output-budget", "4", "--max-sequences-per-dp", "1", "--output", str(existing))
    matrix_options = ("--admission-mode", "uncertified_structural_probe", "--models", "qwen3-32b", "--skus", "a5", "--layers", "1",
                      "--parallel-arms", "tp1", "--phases", "decode", "--seq-range", "16",
                      "--no-auto-cliffs", "--no-fabric", "--emit-bench-plan", "bench-plans")
    entrypoint, argv, receipt_field = {
        "compose": (_main, (*COMPOSE, "--output", str(existing)), "model"),
        "sweep": (_main, ("sweep", *case_options, "--jobs", "1", "--no-two-stage",
                          "--output-jsonl", "sweep.jsonl", "--checkpoint-jsonl", "checkpoint.jsonl"), "candidates"),
        "sla": (_main, ("sla", *case_options), "scenarios"),
        "matrix": (_main, ("matrix", *matrix_options, "--out-dir", "bundle", "--tar-gz"), "row_count"),
        "matrix-plan": (matrix_main, (*matrix_options, "--plan-only"), "row_count"),
    }[command]
    budget = () if command == "compose" else ("--budget-s", "45")
    assert entrypoint((*argv, *budget, "--stdout-only")) == 0
    result, _ = envelope(capsys, 0)
    assert receipt_field in result["payload"]
    assert result["payload"]["artifact_availability"] == "not_published_stdout_only"
    assert result["spill"] is None
    if command in {"matrix", "matrix-plan"}:
        assert result["payload"]["row_count"] == 1
        assert result["payload"]["manifest_json_path"] is None
        assert result["payload"]["bench_plan_paths"] == []
    assert list(cwd.iterdir()) == list(cold.iterdir()) == list(data_home.iterdir()) == []
    assert not (tmp_path / "dfx").exists()
    assert existing.read_bytes() == b"existing"


def test_bom_inputs(tmp_path):
    path = tmp_path / "input.json"
    obj = {"aic_count": 9}
    path.write_text(json.dumps(obj), encoding="utf-8-sig")
    assert load_cli_json(path) == read_json(path) == _read_bounded_json_object(path, "input") == obj
    assert _load_rewrite_plan(path) == load_hardware_derivation(path) == obj
    path.write_text(json.dumps([{"name": "one", **obj}]), encoding="utf-8-sig")
    assert len(load_hardware_derivations(path)) == 1


def test_compose_case_file_has_no_dfx(monkeypatch, tmp_path, capsys):
    target = tmp_path / "case.json"
    progress = tmp_path / "progress"
    monkeypatch.setenv("MINDIE_DFX_DIR", str(progress))
    assert _main(("compose", "--model", "qwen3-32b", "--hardware", "a5",
                  "--prompt-tokens", "32", "--output-tokens", "2",
                  "--output", str(target), "--json")) == 0
    envelope(capsys, 0)
    case = json.loads(target.read_bytes())
    assert case["model"]["name"] == "qwen3-32b"
    assert case["machine"]["sku"] == "Ascend950DT_9582"
    assert "dfx_stage_timings_ms" not in case
    status = json.loads((progress / "status.json").read_bytes())
    assert status["schema"] == "mindie-dfx-progress/1"
    assert status["command"] == "compose"
    assert status["state"] == "completed"


def test_report_pinned_device_floor_and_export_language(monkeypatch):
    from mindie_agent.sim.cli import report

    kw = dict(model_arg="qwen3-32b", policy={"model_spec": object(), "sku": "a5", "weight_quant": "bf16"},
              script_info=None, dep_mode="colocated", eff_phase="decode", eff_ttft=None, mode="simulation",
              rewrite_plan=None, topo_preset=None, prompt_tokens=16, output_tokens=4,
              before_track="shipping", after_track="shipping", before_quant=None, before_kv=None,
              after_quant=None, after_kv=None, after_idx_kv=None)
    args = parser().parse_args(["report", "--tp", "4", "--dp", "1"])
    assert args.lang == "both"
    monkeypatch.setattr(report, "_estimate_auto_num_devices", lambda *_: 1)
    monkeypatch.setattr(report, "_auto_solve_report_layout", lambda **options: {
        **options, "solver_feasible": False, "concurrency": 0, "spec_tokens": 0,
        **dict.fromkeys(("dp", "tp", "pp", "ep", "dcp", "pcp"), 0),
    })
    columns = report._solve_report_columns(args=args, **kw)
    assert columns["layout_after"]["num_devices"] == 4
    args.num_devices = 2
    with pytest.raises(ValueError, match="below the pinned parallelism"):
        report._solve_report_columns(args=args, **kw)


@pytest.mark.parametrize(("disposition", "expected_error"), [
    ("evaluation_errors", "SIM_NO_FEASIBLE_CANDIDATE"),
    ("capability_gaps", "executable_abi_unavailable"),
])
def test_report_auto_solve_preserves_modeling_failure(monkeypatch, capsys, disposition, expected_error):
    from mindie_agent.sim.sweep import pd

    reason = "executable_abi_unavailable:index_store:operand_tuple_mismatch"

    def solve(*args, **kwargs):
        assert 0 < kwargs["deadline_monotonic"] - time.monotonic() <= 60
        assert kwargs["apply_target_envelope"] is False
        return {
            "feasible": False, "budget_exceeded": True, "error_code": "SIM_BUDGET_EXHAUSTED",
            "best_configuration": None, "unresolved_candidates": 1,
            "search_coverage": {disposition: 1, "exact_evaluated": 0},
            "deployment_outcome": {"status": "budget_incomplete", "limiting_constraint": reason},
            "candidates": [{"capability_gap": {"code": expected_error, "message": reason}}]
            if disposition == "capability_gaps" else [],
        }

    monkeypatch.setattr(pd, "solve_optimal_deployment", solve)
    result = _main(("report", "--model", "qwen3-32b", "--hardware", "a5", "--budget-s", "60",
                    "--deployment-mode", "colocated", "--stdout-only", "--json"))
    assert result == 3
    output, _ = envelope(capsys, 3)
    assert output["error_code"] == expected_error
    assert output["payload"]["budget_exceeded"] is False
    assert output["payload"]["infeasible_receipt"]["reason"] == reason
    assert output["payload"]["infeasible_receipt"][disposition] == 1


def test_a5_auto_va_and_sla_use_the_canonical_evaluator(tmp_path: Path, capsys):
    policy = resolve_auto_va_policy("qwen3-32b", "a5", context_tokens=16)
    assert policy["kv_cache_dtype"] == "bf16"
    case = compose_case("qwen3-32b", "a5", tp=4, dp=1, layers=1, prompt_tokens=16, output_tokens=4,
                        quant=policy["compose_quant"], kv_cache_dtype=policy["kv_cache_dtype"])
    path = tmp_path / "case.json"
    path.write_text(json.dumps(case), encoding="utf-8-sig")
    assert _main(("sla", str(path), "--admission-mode", "uncertified_structural_probe", "--json", "--sla-ms", "1000", "--context", "16", "--output-budget", "4",
                  "--max-sequences-per-dp", "1", "--budget-s", "30")) == 0
    result, _ = envelope(capsys, 0)
    assert result["payload"]["scenarios"][0]["feasible"] is True


def test_artifact_envelope_records_exact_utf8_size(capsys):
    artifact_set = {"schema": "mindie-sim.artifact-set/1", "envelope_bytes": 0, "label": "双语"}
    assert _main((*SOLVE, "--json"), execute=lambda _: {"artifact_set": artifact_set}) == 0
    emitted = capsys.readouterr().out
    result = json.loads(emitted)
    assert result["payload"]["artifact_set"]["envelope_bytes"] == len(emitted.encode("utf-8"))


def test_deliverable_cannot_collide_with_maintenance_storage(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("MINDIE_DATA_HOME", str(tmp_path))
    destination = tmp_path / "spills" / "1234567890123456789-solver-op_1234567890abcdef.json"
    assert _main((*SOLVE, "--output", str(destination), "--json"),
                 execute=lambda _: pytest.fail("executed")) == 2
    assert envelope(capsys, 2)[0]["error_code"] == "ARTIFACT_PATH_COLLISION"
    assert not destination.exists()


def test_matrix_admission_does_not_publish(monkeypatch, tmp_path, capsys):
    from mindie_agent.sim import runtime_advisor

    monkeypatch.setattr(runtime_advisor, "probe_preflight_c11", lambda: False)
    out = tmp_path / "matrix"
    assert _main(("matrix", "--json", "--models", "qwen3-32b,qwen3-8b", "--out-dir", str(out))) == 3
    assert envelope(capsys, 3)[0]["payload"]["decision"] == "offload_recommended"
    assert not out.exists()


def test_solve_stdout_only_evaluates_with_cold_cache(monkeypatch, tmp_path, capsys):
    cold = tmp_path / "cache"
    cwd = tmp_path / "read-only"
    cwd.mkdir(mode=0o555)
    cold.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.setenv("MINDIE_CACHE_HOME", str(cold))
    monkeypatch.setenv("MINDIE_SIM_BUDGET_S", "30")
    assert _main((
        "solve", "--model", "qwen3-32b", "--hardware", "a5", "--deployment", "colocated",
        "--admission-mode", "uncertified_structural_probe",
        "--num-devices", "1", "--layers", "1", "--prompt-tokens", "16", "--output-tokens", "4",
        "--kv-cache-dtype", "bf16", "--max-sequences-per-dp", "1", "--tpot-slo-ms", "1000",
        "--quant", "bf16", "--mtp-tokens", "0", "--jobs", "1", "--stdout-only",
    )) == 0
    payload = envelope(capsys, 0)[0]["payload"]
    assert payload["artifact_availability"] == "not_published_stdout_only"
    assert payload["serving_plan"]["winner_origin_sha256"]
    assert list(cwd.iterdir()) == list(cold.iterdir()) == []
