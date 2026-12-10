# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Public prediction extension, study and runtime diagnostic contracts."""

import json

import pytest
from mindie_agent.cli.main import main as cli_main
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.core.cli_kit import generic_summarize_payload
from mindie_agent.sim.cli import main
from mindie_agent.sim.public.api import simulate_cann_call
from mindie_agent.sim.public.contracts import load_extensions
from mindie_agent.sim.public.sdk import compose_case, evaluate_step
from mindie_agent.sim.runtime_advisor import doctor_report
from mindie_agent.sim.schema.json_wire import plain_json_object
from mindie_agent.sim.schema.step import StepRequest, json_payload
from mindie_agent.sim.study import study

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier0

_WORKSPACE = """
from dataclasses import replace
from mindie_agent.sim.public.api import FormulaKernelSpec, FormulaTensorSpec, bind_kernel_implementation
from mindie_agent.sim.public.contracts import Provider

SPEC = FormulaKernelSpec(
    name="qkv", equations=("Y = X @ W.T",),
    inputs=(FormulaTensorSpec("x", (244, 2560), "bf16"),
            FormulaTensorSpec("weight", (6144, 2560), "bf16")),
    outputs=(FormulaTensorSpec("out", (244, 6144), "bf16"),),
    matrix_flops=(("bf16", 2 * 244 * 6144 * 2560),),
)

def step_provider(*, case, request, extensions, **options):
    assert extensions.extension("qkv").id == "qkv"
    from mindie_agent.sim.public.sdk import evaluate_step
    result = evaluate_step(case, request, **options)
    return replace(result, span_ms=result.span_ms + 1.0)

def native_provider(*, extensions, **options):
    assert extensions.extension("qkv").id == "qkv"
    return {**binding.providers[0].factory(**options), "input_ready_ms": 1.0}

binding = bind_kernel_implementation(SPEC, extension_id="qkv", cann_api="aclnnMatmul")
EXTENSION = replace(binding, providers=(
    replace(binding.providers[0], factory=native_provider),
    Provider("step", "qkv_step", step_provider),
))
"""

@pytest.fixture
def workspace(tmp_path):
    directory = tmp_path / "extension"
    directory.mkdir()
    (directory / "mindie_ext.py").write_text(_WORKSPACE, encoding="utf-8")
    return directory


def test_extension_inspection_keeps_requested_id_in_json(workspace, capsys):
    assert main(["extensions", "list", "--path", str(workspace)]) == 0
    listing = json.loads(capsys.readouterr().out)
    assert listing["extensions"][0]["providers"][0]["name"] == "bound_qkv"
    assert main(["extensions", "inspect", "qkv", "--path", str(workspace)]) == 0
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["fingerprint"] == listing["fingerprint"]
    assert inspected["inspection"]["id"] == "qkv"

    assert main(["extensions", "inspect", "unknown_id", "--path", str(workspace), "--json"]) == 2
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["payload"]["extension_id"] == "unknown_id"
    assert envelope["error_code"] == "extension_id_not_loaded"


@pytest.mark.parametrize("route", [("predict", "call"), ("call",)])
def test_cli_native_extension_selects_the_sdk_matmul_provider(workspace, tmp_path, capsys, route):
    case = compose_case("qwen3-8b", "a5", options={"admission_mode": _PROBE, "quant": "bf16", "layers": 2})
    case_file = tmp_path / "case.json"
    case_file.write_text(json.dumps(plain_json_object(case.to_dict())), encoding="utf-8")
    declaration_file = tmp_path / "call.json"
    declaration = {"builder": "aclnn", "arguments": {
        "api": "aclnnMatmul", "m": 244, "n": 6144, "k": 2560,
        "dtype": "bf16", "transpose_b": True,
    }}
    declaration_file.write_text(json.dumps(declaration), encoding="utf-8")

    assert cli_main(["sim", *route, str(case_file), str(declaration_file), "--extension-path", str(workspace)]) == 0
    cli = json.loads(capsys.readouterr().out)
    sdk = simulate_cann_call(case, declaration, extensions=load_extensions(paths=[workspace]))
    assert cli["duration_ms"] == pytest.approx(sdk["duration_ms"])
    assert cli["duration_ms"] > 0
    assert cli["input_ready_ms"] == sdk["input_ready_ms"] == 1.0
    assert cli["call"]["operator"]["local_shape"] == [244, 6144, 2560]
    assert cli["schema"] == sdk["schema"]


@pytest.mark.parametrize("route", [("predict", "step"), ("predict-step",)])
def test_cli_step_uses_sdk_context_and_preserves_result_shape(workspace, tmp_path, capsys, route):
    case = compose_case("qwen3-8b", "a5", options={"admission_mode": _PROBE, "quant": "bf16", "layers": 2})
    case_file = tmp_path / "case.json"
    case_file.write_text(json.dumps(plain_json_object(case.to_dict())), encoding="utf-8")
    request = StepRequest("decode", context=128, admission_mode=_PROBE)
    context = load_extensions(paths=[workspace])
    ordinary = json_payload(evaluate_step(case, request))
    sdk = json_payload(evaluate_step(case, request, extensions=context))
    assert cli_main([
        "sim", *route, str(case_file), "--phase", "decode", "--tokens", "1", "--context", "128",
        "--sequences", "1", "--scope", "body", "--extension-path", str(workspace), "--admission-mode", _PROBE.value,
    ]) == 0
    cli = json.loads(capsys.readouterr().out)
    provenance = cli.pop("step_request")
    assert provenance["request"] == sdk["request"]
    assert sdk.keys() == ordinary.keys() == cli.keys()
    assert cli["span_ms"] == sdk["span_ms"] == pytest.approx(ordinary["span_ms"] + 1)


def test_study_graph_submission_and_compact_summary():
    submission = {"framework_dispatch_ms": 0.02, "scheduler_ms": 0.01, "completion_ms": 0.1}
    options = {
        "quant": "bf16", "layers": 2, "graph_capture_mode": "none",
        "submission": submission,
    }
    candidates = [
        {"id": arch, "case": compose_case("qwen3-8b", arch, options={**options, "admission_mode": _PROBE})}
        for arch in ("a3", "a5")
    ]
    probes = [
        {"id": "prefill", "phase": "prefill", "tokens": 256},
        {"id": "decode", "phase": "decode", "tokens": 4, "context": 2048, "sequences": 4},
    ]
    device = study(candidates, probes, level="graph", top_families=5, admission_mode=_PROBE)
    submitted = study(candidates, probes, level="graph", top_families=5, include_submission=True, admission_mode=_PROBE)
    assert device["status"] == submitted["status"] == "completed"
    for bare, host in zip(device["evaluations"], submitted["evaluations"], strict=True):
        span_ms = bare["graph"]["duration_ms"]
        assert bare["duration_ms"] == span_ms
        assert host["graph"]["duration_ms"] == span_ms
        assert bare["graph"]["replay"] == {"boundary": "device_span", "duration_ms": span_ms}
        assert bare["boundary"] == "device_span"
        host_ms = span_ms + (submission["scheduler_ms"] + submission["completion_ms"])
        assert host["duration_ms"] == host_ms
        assert host["graph"]["replay"] == {"boundary": "host_result_ready", "duration_ms": host_ms}
        assert host["boundary"] == "host_result_ready"
    compact, _ = generic_summarize_payload(submitted)
    saved = json.loads(json.dumps(compact))["summary"]
    assert {(row["candidate"], row["probe"]) for row in saved["evaluations"]} == {
        (arch, probe["id"]) for arch in ("a3", "a5") for probe in probes
    }
    assert len(saved["winners"]) == 2
    assert {row["probe"] for row in saved["winners"]} == {"prefill", "decode"}


def test_doctor_cold_read_only_reports_acceleration_readiness(tmp_path, monkeypatch, capsys):
    cache = tmp_path / "cold"
    monkeypatch.setenv("MINDIE_CACHE_HOME", str(cache))
    assert main(["doctor", "--no-compile", "--json"]) == 0
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["exit_code"] == 0
    receipt = envelope["payload"]
    assert receipt["ok"] is False
    assert receipt["runtime_environment"]["library_reason"] == "library_not_built"
    assert not cache.exists()

    monkeypatch.setenv("MINDIE_SIM_CC", str(tmp_path / "missing-compiler"))
    report = doctor_report(compile_accel=False)
    host = report["runtime_environment"]
    assert report["ok"] is False
    assert host["library_reason"] == "compiler_unavailable:configured_override_missing"
    assert not host["compiler_available"]
    assert not host["library_ready"]
    assert not host["native_step_verified"]
    assert not host["c11_accel_active"]
    assert not cache.exists()


def test_doctor_warm_read_only_verifies_without_cache_writes(tmp_path, monkeypatch):
    monkeypatch.delenv("MINDIE_SIM_DISABLE_ACCEL", raising=False)
    monkeypatch.setenv("MINDIE_SIM_ENGINE_BACKEND", "auto")
    cache = tmp_path / "warm"
    monkeypatch.setenv("MINDIE_CACHE_HOME", str(cache))
    built = doctor_report()
    assert built["ok"] is True
    assert built["runtime_environment"]["native_step_verified"]

    def contents():
        return {
            path.relative_to(cache): (path.stat().st_mtime_ns, path.read_bytes())
            for path in cache.rglob("*") if path.is_file()
        }

    before = contents()
    assert before
    warm = doctor_report(compile_accel=False)
    host = warm["runtime_environment"]
    assert warm["ok"]
    assert host["compiler_available"]
    assert host["library_ready"] and host["cache_hit"]
    assert host["native_step_verified"]
    assert host["native_steps"] == 0 and not host["c11_accel_active"]
    assert contents() == before
