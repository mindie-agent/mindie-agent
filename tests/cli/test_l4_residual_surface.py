# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Cold product CLI invocations for the L4 residual defects."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import median

import pytest
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from tests.gates.isolated_python import cold_commands


@pytest.fixture
def cli(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("PYTHONPATH", str(root))
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "")
    monkeypatch.setenv("MINDIE_DFX_HEARTBEAT", "0")

    def run(*args, timeout_s: float = 30.0):
        return run_owned(
            ProcessSpec(
                (sys.executable, "-m", "mindie_agent", *args),
                Deadline.from_timeout(timeout_s),
                cwd=tmp_path,
            )
        )

    return run


@pytest.mark.parametrize(
    "argv",
    [
        ("sim", "--help"),
        ("sim", "predict", "--help"),
        ("sim", "explain", "--help"),
        ("profiler", "--help"),
    ],
)
def test_cold_help(cli, argv, tmp_path):
    durations = []
    commands = ((sys.executable, "-m", "mindie_agent", *argv),) * 10
    for sample in cold_commands(commands, timeout_s=3.0, cwd=tmp_path):
        assert sample.exit_code == 0, sample.stderr
        durations.append(sample.elapsed_ms)
        assert sample.stdout and not sample.stderr
    print(f"{' '.join(argv)} cold median: {median(durations):.1f} ms")
    assert median(durations) < 150, durations


@pytest.mark.parametrize("command", ["explain", "predict", "compare", "reconcile", "sweep", "catalog", "calibrate", "ceiling", "formula-score"])
def test_sim_rejects_flags_before_preflight(cli, command, tmp_path):
    argv = (sys.executable, "-m", "mindie_agent", "sim", command, "--nonexistent-flag-xyz", "--json")
    durations = []
    for sample in cold_commands((argv,) * 3, timeout_s=3.0, cwd=tmp_path):
        assert sample.exit_code == 2, sample.stderr
        assert sample.stderr == ""
        assert json.loads(sample.stdout)["error_code"] == "INVALID_ARGUMENTS"
        durations.append(sample.elapsed_ms)
    assert median(durations) < 200, durations


@pytest.mark.parametrize("command", ["version", "doctor"])
def test_profiler_metadata_text_and_json(cli, command):
    text = cli("profiler", command)
    assert text.exit_code == 0 and not text.stderr
    assert text.stdout.strip() and not text.stdout.lstrip().startswith(b"{")
    result = cli("profiler", command, "--json")
    assert result.exit_code == 0 and not result.stderr
    envelope = json.loads(result.stdout)
    assert envelope["schema"] == "mindie.result/1"
    assert envelope["payload"]["version"]


@pytest.mark.parametrize(
    "argv", [("--help",), ("--schema",), ("fabric-probe", "--help"), ("fabric-probe", "--schema")]
)
def test_profiler_public_route(cli, argv):
    result = cli("profiler", *argv)
    assert result.exit_code == 0 and not result.stderr
    assert b"fabric-probe" in result.stdout
    assert b"mindie-profiler" not in result.stdout
    if argv == ("--schema",):
        assert "fabric-probe" in json.loads(result.stdout)["subcommands"]


@pytest.mark.parametrize("placement", [(), ("--target", "ascend-a2-jump")])
def test_fabric_dry_run_skips_leases(cli, placement):
    result = cli("profiler", "fabric-probe", *placement, "--dry-run", "--json")
    assert result.exit_code == 0 and not result.stderr
    assert json.loads(result.stdout)["payload"]["lease_check_skipped"] is True


@pytest.mark.case_timeout(100)  # Complete both search and winner replay on a loaded ARM worker.
def test_catalog_sim_ceiling(cli):
    result = cli(
        "sim",
        "ceiling",
        "--model",
        "qwen3-32b",
        "--skus",
        "Ascend910B4",
        "--devices-grid",
        "1",
        "--contexts",
        "128:16",
        "--layers",
        "1",
        "--json",
        timeout_s=90.0,
    )
    assert result.exit_code == 0, result.stdout
    assert not result.stderr
    payload = json.loads(result.stdout)["payload"]
    assert payload["schema"] == "mindie-sim.ceiling/2"
    assert payload["pareto_frontier"]
    assert "efficiency_4d" in payload["points"][0]
    assert "calibration_overlay" in payload


def test_unknown_model_gets_catalog_hint(cli):
    result = cli(
        "sim",
        "ceiling",
        "--model",
        "qwen3-32bx",
        "--skus",
        "Ascend910B4",
        "--devices-grid",
        "1",
        "--json",
    )
    error = json.loads(result.stdout)
    assert result.exit_code == 2 and not result.stderr
    assert error["error_code"] == "INVALID_ARGUMENTS"
    assert "qwen3-32b" in error["message"]


def test_fabric_probe_invalid_arguments_have_typed_diagnostics(cli):
    result = cli("profiler", "fabric-probe", "--nonexistent-flag-xyz", "--json")
    assert result.exit_code == 2 and not result.stderr
    assert json.loads(result.stdout)["error_code"] == "INVALID_ARGUMENTS"
