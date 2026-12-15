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
import time
from pathlib import Path
from statistics import median

import pytest
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned


@pytest.fixture
def cli(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("PYTHONPATH", str(root))
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "")

    def run(*args):
        return run_owned(
            ProcessSpec(
                (sys.executable, "-m", "mindie_agent", *args),
                Deadline.from_timeout(30),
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
def test_cold_help(cli, argv):
    durations = []
    for _ in range(10):
        started = time.perf_counter()
        result = cli(*argv)
        durations.append((time.perf_counter() - started) * 1000)
        assert result.exit_code == 0 and result.stdout and not result.stderr
    print(f"{' '.join(argv)} cold median: {median(durations):.1f} ms")
    assert median(durations) < 150, durations


@pytest.mark.parametrize("command", ["explain", "predict", "compare", "reconcile", "sweep", "catalog", "calibrate"])
def test_sim_rejects_flags_before_preflight(cli, command):
    result = cli("sim", command, "--nonexistent-flag-xyz", "--json")
    assert result.exit_code == 2
    assert result.stderr == b""
    assert json.loads(result.stdout)["error_code"] == "INVALID_ARGUMENTS"
    assert result.elapsed_ms < 200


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


def test_catalog_model_advisor(cli):
    result = cli(
        "workflow",
        "model-advisor",
        "--model",
        "qwen3-32b",
        "--sku",
        "Ascend910B4",
        "--analytical-only",
        "--json",
    )
    assert result.exit_code == 0, result.stdout
    assert not result.stderr
    payload = json.loads(result.stdout)["payload"]
    assert payload["counts"]["succeeded"] == payload["counts"]["total"] == 3
    assert "calibration_overlay" in payload


def test_unknown_model_gets_catalog_hint(cli):
    result = cli(
        "workflow",
        "model-advisor",
        "--model",
        "qwen3-32bx",
        "--sku",
        "Ascend910B4",
        "--analytical-only",
        "--json",
    )
    error = json.loads(result.stdout)
    assert result.exit_code == 2 and not result.stderr
    assert error["error_code"] == "MODEL_NOT_FOUND"
    assert "qwen3-32b" in error["message"]


def test_fabric_probe_invalid_arguments_have_typed_diagnostics(cli):
    result = cli("profiler", "fabric-probe", "--nonexistent-flag-xyz", "--json")
    assert result.exit_code == 2 and not result.stderr
    assert json.loads(result.stdout)["error_code"] == "INVALID_ARGUMENTS"
