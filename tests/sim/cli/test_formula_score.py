# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""End-to-end formula-score JSON, text, usage failures and process gate semantics."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from mindie_agent.cli.main import main as root_cli_main
from mindie_agent.core.outcome import OutcomeState
from mindie_agent.integrations.api import IntegrationOutcome
from mindie_agent.integrations.sim_adapter import _decode_worker_document, _WorkerDocument
from mindie_agent.sim.cli import SIM_SUBCOMMANDS
from mindie_agent.sim.cli import main as sim_cli_main

pytestmark = pytest.mark.tier1
_ARGS = ["formula-score", "--hardware", "Ascend950DT_9582", "--formula-json"]
_MATH = json.dumps({
    "name": "tile",
    "inputs": [{"name": "x", "shape": [4096, 4096], "dtype": "bf16"}],
    "weights": [{"name": "w", "shape": [4096, 4096], "dtype": "bf16"}],
    "outputs": [{"name": "y", "shape": [4096, 4096], "dtype": "bf16"}],
    "stages": [{"kind": "einsum", "inputs": ["x", "w"], "output": "y", "einsum": "mk,nk->mn",
                "tile_m": 128, "tile_n": 128}],
})


def test_parser_schema_and_root_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert "formula-score" in SIM_SUBCOMMANDS
    assert root_cli_main(["sim", "formula-score", "--schema"]) == 0
    schema = json.loads(capsys.readouterr().out)
    assert schema["command"] == "mindie sim formula-score"
    options = {item["name"]: item for item in schema["options"]}
    assert options["--formula-json"]["required"] and options["--hardware"]["required"]
    assert options["--tier"]["choices"] == ["deepseek_strict", "standard"]
    assert options["--tier"]["default"] == "deepseek_strict"
    assert options["--measured-us"]["type"] == "number"
    assert sim_cli_main(["formula-score", "--help"]) == 0
    assert "exits 3" in capsys.readouterr().out


def test_inline_symbolic_with_no_measurement(capsys: pytest.CaptureFixture[str]) -> None:
    assert sim_cli_main([*_ARGS, _MATH, "--format", "json"]) == 0
    body = json.loads(capsys.readouterr().out)
    assert body["schema"] == "mindie-sim.formula-score/1"
    assert body["regime"] == "compute_bound" and body["verdict"] == "unmeasured"
    assert body["cube_flops"] == 2 * 4096**3
    assert body["compulsory_hbm_bytes"] == 6 * 4096**2
    assert body["fixpipe_floor_us"] > 0
    for key in ("mfu", "mbu", "measured_us", "physics_consistent", "observed_metric_value", "headroom_x"):
        assert key in body and body[key] is None


def _root_card(
    duration: int, verdict: str, expected_rc: int, capsys: pytest.CaptureFixture[str],
) -> _WorkerDocument:
    rc = root_cli_main(["sim", *_ARGS, _MATH, "--measured-us", str(duration), "--json"])
    captured = capsys.readouterr()
    assert rc == expected_rc, captured
    envelope = json.loads(captured.out)
    assert envelope["exit_code"] == expected_rc and envelope["is_error"] == bool(expected_rc)
    body = envelope["payload"]
    assert body["verdict"] == verdict and body["observed_metric_name"] == "mfu"
    assert body["measured_us"] == duration and body["dominant_pipe"] == "cube"
    assert body["headroom_x"] == pytest.approx(duration / body["l_star_us"])
    outcome = OutcomeState(envelope["outcome"])
    placed = _decode_worker_document("formula-score", IntegrationOutcome(outcome, rc, envelope))
    assert placed is not None and placed.payload == body
    assert placed.envelope == envelope
    inconsistent = {**envelope, "payload": {**body, "verdict": "pass" if expected_rc else "fail_below_bar"}}
    assert _decode_worker_document("formula-score", IntegrationOutcome(outcome, rc, inconsistent)) is None
    return placed


@pytest.mark.parametrize(("duration", "verdict"), ((330, "pass"), (368, "warn_headroom")))
def test_root_cli_accepts_measured_card(
    duration: int, verdict: str, capsys: pytest.CaptureFixture[str],
) -> None:
    placed = _root_card(duration, verdict, 0, capsys)
    assert placed.failure is None


@pytest.mark.parametrize(("duration", "verdict"), ((500, "fail_below_bar"), (100, "fail_physics_inversion")))
def test_root_cli_retains_measured_card_on_domain_failure(
    duration: int, verdict: str, capsys: pytest.CaptureFixture[str],
) -> None:
    placed = _root_card(duration, verdict, 3, capsys)
    assert placed.envelope is not None and placed.failure is not None
    assert placed.failure.code == placed.envelope["error_code"] == f"SIM_FORMULA_{verdict.upper()}"
    assert placed.failure.payload == placed.payload


def test_formula_file_and_explicit_work_agree_with_math(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ledger = json.loads(_MATH)
    del ledger["stages"]
    ledger.update(equations=["y = x w^T"], matrix_flops=[["bf16", 2 * 4096**3]], fixpipe_bytes=2 * 4096**2)
    source = tmp_path / "ledger.json"
    source.write_text(json.dumps(ledger), encoding="utf-8")
    options = ["--measured-us", "368", "--tier", "standard", "--format", "json"]
    assert sim_cli_main([*_ARGS, str(source), *options]) == 0
    explicit = json.loads(capsys.readouterr().out)
    assert sim_cli_main([*_ARGS, _MATH, *options]) == 0
    math = json.loads(capsys.readouterr().out)
    for key in ("l_star_us", "fixpipe_floor_us", "mfu", "mbu", "target_bar", "verdict"):
        assert explicit[key] == math[key]
    assert explicit["target_bar"] == 0.85 and explicit["verdict"] == "pass"


def test_vector_spill_diagnostic_in_text_and_markdown(capsys: pytest.CaptureFixture[str]) -> None:
    doc = json.dumps({
        "name": "affine row", "die_sram_capacity_bytes": 0,
        "inputs": [{"name": "x", "shape": [32, 64], "dtype": "bf16"}],
        "intermediates": [{"name": "norm", "shape": [32, 64], "dtype": "fp32"}],
        "outputs": [{"name": "y", "shape": [32, 64], "dtype": "mxfp4"}],
        "stages": [{"kind": "rmsnorm", "inputs": ["x"], "output": "norm"},
                   {"kind": "quantize_mxfp4", "inputs": ["norm"], "output": "y"}],
    })
    for fmt in ("text", "md"):
        assert sim_cli_main([*_ARGS, doc, "--format", fmt]) == 0
        output = capsys.readouterr().out
        assert "SRAM overflow" in output and "8192 bytes" in output and "launch_bound" in output
        assert output.startswith("### ") == (fmt == "md")


@pytest.mark.parametrize("source", (
    '{"name":"a","name":"b","equations":["x"]}',
    '{"name":"a","equations":["x"],"fixpipe_bytes":NaN}',
    '{"name":"a","equations":["x"],"matrix_flops":[["bad",1]]}',
    '{"name":"a","equations":["x"],"num_aic_tiles":true}',
    '{"name":"a","equations":["x"],"load_skew_ratio":0.9}',
    '{"name":"a","equations":["x"],"link_tier":"unknown"}',
    '{"name":"a","equations":["x"],"matrix_flops":{"bf16":3}}',
    '{"name":"a","stages":[{"kind":"relu","inputs":["x"],"output":"y"}]}',
    _MATH.replace('"tile_n": 128', '"tile_n": -1'),
    _MATH.replace('"tile_n": 128', '"tlie_n": 128'),
    _MATH.replace('"mk,nk->mn"', '"mk,nk->nn"'),
    _MATH.replace('"stages":', '"fixpipe_bytes": 0, "stages":'),
))
def test_rejects_invalid_and_ambiguous_math(source: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert sim_cli_main([*_ARGS, source, "--json"]) == 2
    response = json.loads(capsys.readouterr().out)
    assert response["is_error"] and response["exit_code"] == 2


@pytest.mark.parametrize("duration", ("", "0", "-1", "NaN", "inf"))
def test_no_unmeasured_bypass_for_invalid_times(duration: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert sim_cli_main([*_ARGS, _MATH, "--measured-us", duration]) == 2
    assert "unmeasured" not in capsys.readouterr().out
