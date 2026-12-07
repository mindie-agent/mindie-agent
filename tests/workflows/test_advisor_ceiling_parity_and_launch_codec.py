# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Canonical serving receipts and verified launch bundles at the advisor boundary."""

from __future__ import annotations

import ast
import io
import json
from pathlib import Path
from shlex import join, split

import pytest
from mindie_agent.contracts.digest import canonical_bytes
from mindie_agent.core.outcome import ExitCode
from mindie_agent.integrations import sim_adapter
from mindie_agent.offload import router
from mindie_agent.offload.api import OffloadDecision
from mindie_agent.sim.public import sdk
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.stacks.vllm_ascend.launch_codec import VllmAscendLaunchCodec
from mindie_agent.workflows import cli, model_advisor

pytestmark = pytest.mark.tier1


@pytest.fixture
def isolated_advisor(monkeypatch):
    def local(policy, **_kwargs):
        return OffloadDecision(
            tier=policy.tier, location="local", target_host=None, target_container=None,
            resolved_jobs=1, ram_clamped=False, remote_workdir=None, use_subreaper_background=False,
            lease_injection=None, severity="ok",
        )

    invoke = model_advisor._invoke_sim_rank_isolated
    calls = []

    def capture(request, **kwargs):
        result = invoke(request, **kwargs)
        calls.append((request, result))
        return result

    monkeypatch.setattr(router, "route_workload", local)
    monkeypatch.setattr(model_advisor, "_invoke_sim_rank_isolated", capture)
    return calls


def _advisor_cli(tmp_path, model, sku, mode, devices, *, prompt=64, output=8):
    stdout, stderr = io.StringIO(), io.StringIO()
    out_dir = tmp_path / "out"
    code = cli.main([
        "model-advisor", "--model", str(model), "--sku", sku, "--deployment-mode", mode,
        "--num-cards", str(devices), "--max-num-seqs", "2", "--max-model-len", str(prompt + output),
        "--prompt-tokens", str(prompt), "--output-tokens", str(output), "--tpot-slo-ms", "50",
        "--no-auto-calibration", "--state-dir", str(tmp_path / "state"), "--out", str(out_dir), "--json",
    ], stdout=stdout, stderr=stderr)
    envelope = json.loads(stdout.getvalue())
    report_path = out_dir / "advisor_report.v1.json"
    assert report_path.is_file(), envelope
    return code, envelope, json.loads(report_path.read_bytes()), out_dir


def test_pd_advisor_projects_exact_serving_plan_and_verified_scripts(tmp_path, isolated_advisor):
    model = tmp_path / "weights"
    model.mkdir()
    config = model / "config.json"
    config.write_text(json.dumps({
        "model_type": "llama", "hidden_size": 1024, "intermediate_size": 2816,
        "num_hidden_layers": 2, "num_attention_heads": 8, "num_key_value_heads": 4,
        "vocab_size": 32000, "torch_dtype": "bfloat16",
    }), encoding="utf-8")
    code, envelope, report, out_dir = _advisor_cli(tmp_path, model, "Ascend950DT_9582", "pd_disaggregated", 2)
    assert code == ExitCode.OK, envelope
    assert envelope["outcome"] == "succeeded"
    assert envelope["payload"]["domain_outcome"] == "ok"
    ((request, result),) = isolated_advisor
    assert "pinned_parallel" not in request["sim_kwargs"]
    solve = result["solve"]
    plan = solve["serving_plan"]
    repro_config = Path(report["reproduction"]["config"])
    assert repro_config.is_file()
    repro_args = split(plan["repro_cmd"])
    repro_args[repro_args.index("--model") + 1] = str(repro_config)
    published_plan = {**plan, "repro_cmd": join(repro_args)}
    assert canonical_bytes(report["serving_plan"]) == canonical_bytes(published_plan)
    assert canonical_bytes(envelope["payload"]["serving_plan"]) == canonical_bytes(published_plan)
    assert report["recommended"]["hbm"] == solve["capacity_ledger"]

    ceiling = sim_adapter.run_sim_model_ceiling(
        request["model"], sku=request["sku"], deployment_mode=request["deployment_mode"],
        stack=request["stack"], include_efficiency_4d=False,
        launch_runtime_binding=request["runtime_binding"], **request["sim_kwargs"],
    )["solve"]
    assert ceiling["domain_outcome"] == "ok"
    # Independent executions measure their own elapsed time and peak RSS.
    deterministic_fields = plan.keys() - {"coverage_receipt"}
    assert canonical_bytes({key: plan[key] for key in deterministic_fields}) == canonical_bytes({
        key: ceiling["serving_plan"][key] for key in deterministic_fields
    })

    scripts = result["launch_config"]["artifacts"]
    assert set(scripts) == {"launch_prefill.sh", "launch_decode.sh", "launch_proxy.sh"}
    sheet = report["launch_sheets"]["vllm-ascend"]
    assert sheet["codec_verified"] is True
    assert sheet["launch_status"] == "template"
    assert sheet["artifacts"] == scripts
    for name, script in scripts.items():
        assert (out_dir / name).read_bytes() == script.encode()
    codec = VllmAscendLaunchCodec()
    for role in ("prefill", "decode"):
        script = scripts[f"launch_{role}.sh"]
        (decoded,) = codec.decode_launch_config(script)
        assert decoded.deployment_mode_hint.value == f"pd_{role}"
        assert dict(decoded.runtime_limits)["max_model_len"] == 72
        assert "CCU_SCHED" in script
        host_var = f"{role.upper()}_HOST"
        assert f'"${host_var}"' in scripts["launch_proxy.sh"]
        assert f': "${{{host_var}:?Set {host_var} to the serving endpoint}}"' in scripts["launch_proxy.sh"]

    # Corrupt the third artifact after emission and require independent verification to reject it.
    emit = VllmAscendLaunchCodec.emit_launch_bundle
    def corrupt_proxy(self, plan, bindings, *, runtime_by_role=None):
        bundle = emit(self, plan, bindings, runtime_by_role=runtime_by_role)
        bundle["launch_proxy.sh"] = bundle["launch_proxy.sh"].replace('"$DECODE_HOST"', '"$PREFILL_HOST"')
        return bundle

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(VllmAscendLaunchCodec, "emit_launch_bundle", corrupt_proxy)
        with pytest.raises(ModelingError, match="launch_bundle_proxy_routing_mismatch"):
            sim_adapter.render_sim_launch_config(solve, stack=request["stack"])


def test_oom_witness_matches_sdk_solve_cli_ceiling_bridge_and_advisor(tmp_path, isolated_advisor, capsys):
    model, sku, mode = "qwen3-32b", "Ascend910B4", "pd_decode"
    code, envelope, report, out_dir = _advisor_cli(tmp_path, model, sku, mode, 1)
    assert code == ExitCode.DOMAIN_GATE_3, envelope
    assert envelope["outcome"] == "failed"
    assert envelope["is_error"] is True
    assert envelope["error_code"] == "SIM_INFEASIBLE_HBM_OOM"
    assert report["domain_outcome"] == envelope["payload"]["domain_outcome"] == "infeasible"
    ((request, result),) = isolated_advisor
    solve = result["solve"]
    witness = solve["infeasible_receipt"]
    assert witness["min_required_dies_lower_bound"] > 1
    assert witness["min_feasible_dies"] is None
    assert witness["suggested_cmd"]
    assert report["launch_sheets"] == {}
    assert not list(out_dir.glob("launch_*.sh"))

    options = request["sim_kwargs"]
    from_sdk = sdk.solve_deployment(model, sku, deployment_mode=mode, runtime_stack=request["stack"], **options)
    from_ceiling = sim_adapter.run_sim_model_ceiling(
        model, sku=sku, deployment_mode=mode, stack=request["stack"], include_efficiency_4d=False, **options,
    )["solve"]
    assert sim_adapter.run_cli([
        "solve", "--model", model, "--hardware", sku, "--deployment-mode", mode, "--stack", request["stack"],
        "--mode", options["mode"], "--num-devices", "1", "--ranks-per-node", "1", "--max-sequences-per-dp", "2",
        "--prompt-tokens", "64", "--output-tokens", "8", "--tpot-slo-ms", "50",
        "--topology-preset", options["topology_preset"], "--json",
    ]) == ExitCode.DOMAIN_GATE_3
    from_cli = json.loads(capsys.readouterr().out)
    assert from_cli["error_code"] == envelope["error_code"]
    for document in (from_sdk, from_ceiling, from_cli["payload"], report, envelope["payload"]):
        assert document["domain_outcome"] == "infeasible"
        assert canonical_bytes(document["infeasible_receipt"]) == canonical_bytes(witness)


def test_advisor_and_cli_have_no_legacy_physics_or_launch_imports():
    forbidden = {
        "_sim_case_report", "_materialized_workflow_hardware", "compute_hbm_budget",
        "_estimate_analytical_roofline", "_run_model_ceiling_analytical_preview",
        "_render_analytical_vllm_script", "_resolve_phase_b_launch_config", "pinned_parallel",
    }
    for module in (model_advisor, cli):
        tree = ast.parse(Path(module.__file__).read_bytes())
        names = {node.name for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.alias))}
        names.update(node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str))
        assert names.isdisjoint(forbidden)
    advisor = ast.parse(Path(model_advisor.__file__).read_bytes())
    imports = {node.module for node in ast.walk(advisor) if isinstance(node, ast.ImportFrom)}
    assert "mindie_agent.workflows.model_ceiling" not in imports
