# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Product CLI contracts for routing, recorded steps, and runnable examples."""

import json
import os
import re
import shlex
import sys
from pathlib import Path

import pytest
from mindie_agent.cli import main
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.sim.cli import _main
from mindie_agent.sim.compose import compose_case


@pytest.mark.tier0
@pytest.mark.parametrize("stage", ["validate-contract", "run-all"])
@pytest.mark.parametrize("equals", [False, True])
def test_onboard_operator_owns_its_target(capsys, stage, equals):
    path = "operator_source.py"
    target = [f"--target={path}"] if equals else ["--target", path]
    required = [] if stage == "validate-contract" else [
        "--operator-id", "test", "--sku", "a3", "--tile-dim", "128",
        "--core-count", "24", "--l2-bytes", str(1 << 20),
    ]

    def execute(args):
        assert args.target == path
        assert args.placement_target is None
        return {"checked": True}

    assert _main(["onboard-operator", stage, *target, *required], execute=execute) == 0
    assert json.loads(capsys.readouterr().out) == {"checked": True}


@pytest.mark.tier0
def test_catalog_hardware_has_physical_rates(capsys):
    assert main(["sim", "catalog", "--hardware", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)["payload"]["hardware"]
    a5 = next(row for row in rows if row["sku"] == "Ascend950DT_9582")
    assert a5["hbm_bw_tbps"] == 4.0
    assert a5["compute_peaks"]["bf16"] > 0
    assert a5["matrix_peaks_tflops"]["bf16"] > 0
    assert a5["vector_peaks_tops"]


@pytest.fixture
def saved_case(tmp_path):
    case = compose_case(
        "qwen3-8b", "a3", deployment="colocated", tp=1, dp=1, ep=1, layers=1,
        prompt_tokens=32, output_tokens=4, concurrency=1, mtp_proposal_tokens=0,
    )
    step = {
        "phase": "prefill", "scope": "model", "selection_basis": "observed_window",
        "query_tokens": 32, "context_tokens": 0, "step_id": "prefill",
        "sequences": [{"request_id": "r0"}], "replica_assignment": {"r0": 0},
    }
    decode = dict(step, phase="decode", query_tokens=1, context_tokens=32, step_id="decode")
    path = tmp_path / "case.json"
    case["runtime"]["metadata"]["profile_step"] = step
    path.write_text(json.dumps(case), encoding="utf-8")
    return path, case, step, decode


@pytest.mark.tier1
@pytest.mark.parametrize("view", ["step", "operators", "graph", "efficiency"])
def test_prediction_views_use_the_saved_profile_step(capsys, saved_case, view):
    path, _, _, _ = saved_case
    assert main(["sim", "predict", "step", str(path), "--admission-mode", "uncertified_structural_probe", "--view", view]) == 0
    receipt = json.loads(capsys.readouterr().out)["step_request"]
    assert receipt["selection_basis"] == "observed_window"
    assert receipt["step_id"] == "prefill"
    assert receipt["request"]["phase"] == "prefill"
    assert receipt["request"]["tokens"] == 32
    assert receipt["request"]["requests"][0]["request_id"] == "r0"


@pytest.mark.tier0
def test_multiple_profile_steps_require_selector(capsys, saved_case):
    path, case, prefill, decode = saved_case
    case["runtime"]["metadata"]["profile_step"] = {"steps": [prefill, decode]}
    path.write_text(json.dumps(case), encoding="utf-8")
    assert main(["sim", "predict-step", str(path), "--json"]) == 2
    assert "--step-id" in json.loads(capsys.readouterr().out)["message"]
    assert main(["sim", "predict-step", str(path), "--admission-mode", "uncertified_structural_probe", "--step-id", "decode"]) == 0
    assert json.loads(capsys.readouterr().out)["request"]["context"] == 32
    del case["runtime"]["metadata"]["profile_step"]
    path.write_text(json.dumps(case), encoding="utf-8")
    assert main(["sim", "predict-step", str(path), "--json"]) == 2
    assert "step_geometry_required" in json.loads(capsys.readouterr().out)["message"]


@pytest.mark.tier0
def test_structure_admission_schema_and_invalid_mode(capsys):
    route = ["sim", "inspect", "structure"]
    assert main([*route, "--schema"]) == 0
    options = {row["name"]: row for row in json.loads(capsys.readouterr().out)["options"]}
    assert options["--admission-mode"]["default"] == "certified_shipping"
    assert set(options["--admission-mode"]["choices"]) == {"certified_shipping", "uncertified_structural_probe"}
    assert main([*route, "case.json", "--phase", "decode", "--tokens", "1",
                 "--admission-mode", "automatic", "--json"]) == 2
    assert "--admission-mode" in json.loads(capsys.readouterr().out)["message"]


@pytest.mark.tier0
def test_solve_naming_and_transfer_units(capsys):
    assert main(["sim", "solve", "--schema"]) == 0
    options = {row["name"]: row for row in json.loads(capsys.readouterr().out)["options"]}
    assert {"--max-concurrency", "--arrival-rps", "--spec-method", "--kv-cache-dtype",
            "--kv-transfer-bytes-per-s", "--kv-transfer-bw-gbps", "--no-kv-pooling"} <= options.keys()
    assert main(["sim", "solve", "--model", "qwen3-8b", "--kv-transfer-bytes-per-s", "10",
                 "--kv-transfer-bw-gbps", "1", "--json"]) == 2
    assert "not allowed with argument" in json.loads(capsys.readouterr().out)["message"]


@pytest.mark.tier0
@pytest.mark.parametrize(("leaf", "required"), [
    ("compose", []), ("solve", ["--model", "qwen3-8b", "--deployment", "colocated"]),
    ("feature-tracks", ["--model", "qwen3-8b"]), ("report", []),
    ("export", ["--model", "qwen3-8b", "--hardware", "a3"]),
    ("matrix", ["--models", "qwen3-8b", "--skus", "a3"]),
])
def test_mtp_acceptance_has_one_help_and_bound(capsys, leaf, required):
    assert main(["sim", leaf, "--help"]) == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "including the base token (finite in [1, K+1]; 1 when K=0)" in help_text
    for k, acceptance in [("0", "1.5"), ("1", "0.9"), ("1", "nan")]:
        assert main(["sim", leaf, *required, "--mtp-tokens", k, "--mtp-accept", acceptance, "--json"]) == 2
        assert "INVALID_ARGUMENTS" in capsys.readouterr().out


@pytest.mark.tier0
@pytest.mark.parametrize(("proposals", "acceptance"), [(0, 1.0), (1, 1.5)])
def test_mtp_acceptance_accepts_mean_commit_lengths(capsys, proposals, acceptance):
    def execute(args):
        assert (args.mtp_tokens, args.mtp_accept) == (proposals, acceptance)
        return {"validated": True}

    assert _main(["compose", "--mtp-tokens", str(proposals), "--mtp-accept", str(acceptance)],
                 execute=execute) == 0
    assert json.loads(capsys.readouterr().out) == {"validated": True}


@pytest.mark.tier0
def test_screen_contract(capsys, tmp_path):
    candidate = {"candidate_id": "tiny", "model": "qwen3-8b", "sku": "a3",
                 "num_devices": 1, "tp": 1, "dp": 1, "ep": 1, "layers": 1,
                 "input_len": 32, "output_len": 4}
    source = tmp_path / "candidates.json"
    source.write_text(json.dumps([candidate]), encoding="utf-8")
    argv = ["sim", "screen", "--input-file", str(source)]
    assert main(argv) == 0
    strict, = json.loads(capsys.readouterr().out)["candidates"]
    assert strict["status"] == "pending"
    assert "five_tuple_not_certified" in strict["infra_error_reason"]

    assert main([*argv, "--admission-mode", "uncertified_structural_probe"]) == 0
    screen = json.loads(capsys.readouterr().out)
    assert screen["schema_version"] == "sim-screen-result/1"
    assert screen["candidates"][0]["candidate_id"] == "tiny"
    assert screen["candidates"][0]["status"] == "pass", screen


@pytest.mark.tier0
def test_cli_module_entrypoints_have_clean_stderr():
    for name in ("mindie_agent.cli.main", "mindie_agent"):
        result = run_owned(ProcessSpec((sys.executable, "-m", name, "--help"), Deadline.from_timeout(15)))
        assert result.exit_code == 0 and result.stderr == b""
        assert b"MindIE-Agent" in result.stdout


@pytest.mark.tier1
def test_cli_traces_only_operational_dispatch(capsys):
    for argv in (
        ["sim", "catalog", "--help"], ["sim", "screen", "--schema"],
        ["doctor", "--json"], ["profiler", "fabric-probe", "--world-size", "2", "--dry-run"],
    ):
        main(argv)
        capsys.readouterr()
    query = ["diag", "slow", "--surface", "cli", "--threshold-ms", "0", "--json"]
    assert main(query) == 0
    assert json.loads(capsys.readouterr().out)["items"] == []
    assert main(["sim", "catalog", "--hardware"]) == 0
    capsys.readouterr()
    assert main(query) == 0
    (trace,) = json.loads(capsys.readouterr().out)["items"]
    assert trace["command_or_tool"] == "sim"
    assert trace["outcome"] == "succeeded"
    assert trace["total_ms"] > 0
    assert trace["slow_threshold_ms"] > 0


@pytest.mark.tier1
@pytest.mark.case_timeout(180)
@pytest.mark.parametrize("format", ["json", "markdown"])
def test_quickstart_commands_run_as_printed(capsys, tmp_path, format):
    assert main(["sim", "quickstart", *(["--json"] if format == "json" else [])]) == 0
    guide = capsys.readouterr().out
    if format == "json":
        examples = json.loads(guide)["payload"]["golden_commands"]
        blocks = ["\n".join([*example.get("setup", ()), example["cmd"]]) for example in examples]
    else:
        blocks = re.findall(r"^\x60{3}bash\n(.*?)^\x60{3}$", guide, flags=re.MULTILINE | re.DOTALL)
    assert len(blocks) == 5

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    launcher = bin_dir / "mindie"
    launcher.write_text(
        f"#!/bin/sh\nexec {shlex.quote(sys.executable)} -m mindie_agent \"$@\"\n", encoding="utf-8",
    )
    launcher.chmod(0o755)
    env = (
        ("PATH", os.pathsep.join((str(bin_dir), os.environ["PATH"]))),
        ("PYTHONPATH", str(Path(__file__).resolve().parents[3])),
        ("MINDIE_SIM_JOBS", "1"), ("MINDIE_DFX_HEARTBEAT", "0"),
    )
    for block in blocks:
        assert "--admission-mode uncertified_structural_probe" in block
        result = run_owned(ProcessSpec(("sh", "-eu", "-c", block), Deadline.from_timeout(110),
                                      cwd=tmp_path, env_overrides=env))
        assert result.exit_code == 0, (block, result.stdout, result.stderr)
    report = json.loads((tmp_path / "modeling.json").read_bytes())
    assert report["schema"] == "mindie-sim.modeling/1"
    assert report["t_sim_ns"] > 0
    for directory in ("", "strict", "launch", "config"):
        brief, = (tmp_path / "out" / directory).glob("*_agent_brief.json")
        assert json.loads(brief.read_bytes())["schema"]
