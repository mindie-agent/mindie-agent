# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Workflow MCP stdout-only argument and response contracts."""

from __future__ import annotations

import json
import sys
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.core.process import SpawnSpec, spawn_owned
from mindie_agent.mcp.api import SurfaceMode
from mindie_agent.sim.compose import compose_case

pytestmark = pytest.mark.tier1
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE.value


def _exchange(data_home: Path, method: str, params: dict[str, Any], *, surface: SurfaceMode = "workflow") -> bytes:
    request = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    with spawn_owned(SpawnSpec(
        (sys.executable, "-B", "-m", "mindie_agent", "mcp", "--host", "codex", "--surface", surface),
        env_overrides=(("MINDIE_DATA_HOME", str(data_home)), ("MINDIE_DISABLE_UPDATE_CHECK", "1")),
    )) as proc:
        assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
        proc.stdin.write(json.dumps(request).encode() + b"\n")
        proc.stdin.flush()
        reply = proc.stdout.readline()
        proc.stdin.close()
        assert proc.wait(timeout=10) == 0, proc.stderr.read().decode()
        assert json.loads(reply)["id"] == 1
        assert proc.stdout.read() == b""
    return reply.rstrip(b"\n")


def _sim(data_home: Path, subcommand: str, **params: Any) -> tuple[bool, dict[str, Any]]:
    reply = _exchange(data_home, "tools/call", {
        "name": "mindie_workflow",
        "arguments": {"action": "start", "workflow": "sim", "params": {"subcommand": subcommand, **params}},
    })
    assert len(reply) <= 8192
    result = json.loads(reply)["result"]
    return result["isError"], json.loads(result["content"][0]["text"])


@pytest.mark.parametrize(("params", "spills"), [({}, True), ({"stdout_only": False}, True), ({"stdout_only": True}, False)])
def test_catalog_stdout_only_is_gateway_policy(tmp_path: Path, params: dict[str, Any], spills: bool) -> None:
    error, result = _sim(tmp_path, "catalog", hardware=True, **params)
    assert not error and result["exit_code"] == 0 and result["truncated"] is True
    store = tmp_path / "sim" / ".runs"
    if spills:
        stored, = store.glob("*/result.json")
        content = stored.read_bytes()
        hardware = json.loads(content)["payload"]["hardware"]
        assert len(hardware) == 20
        a5, = (entry for entry in hardware if entry["sku"] == "Ascend950DT_9582")
        assert a5["architecture"] == "A5"
        assert result["artifact"] == {
            "artifact_id": f"artifact://{stored.parent.name}/report_json",
            "role": "report_json", "bytes_written": len(content), "sha256": sha256(content).hexdigest(),
        }
    else:
        assert "artifact" not in result and not store.exists()


@pytest.mark.parametrize("stdout_only", [False, True])
def test_solve_stdout_only_reaches_child(tmp_path: Path, stdout_only: bool) -> None:
    error, result = _sim(
        tmp_path, "solve", stdout_only=stdout_only, budget_s=0.000001, admission_mode=_PROBE,
        model="qwen3-32b", hardware="a5", deployment="colocated", num_devices=1,
        layers=1, prompt_tokens=16, output_tokens=4, max_sequences_per_dp=1, tpot_slo_ms=1000,
    )
    assert error and result["exit_code"] == 3 and result["error_code"] == "SIM_BUDGET_EXHAUSTED"
    assert (result["payload"].get("artifact_availability") == "not_published_stdout_only") is stdout_only


@pytest.mark.parametrize("stdout_only", [False, True])
def test_report_stdout_only_controls_default_output_directory(tmp_path: Path, stdout_only: bool) -> None:
    error, result = _sim(
        tmp_path, "report", stdout_only=stdout_only, budget_s=0.000001, admission_mode=_PROBE,
        model="qwen3-32b", hardware="a5", deployment_mode="colocated", tpot_ms=1000,
    )
    assert error and result["exit_code"] == 3 and result["error_code"] == "SIM_BUDGET_EXHAUSTED", result
    assert (result["payload"].get("artifact_availability") == "not_published_stdout_only") is stdout_only
    progress = tmp_path / "sim" / ".mindie_dfx" / "status.json"
    assert progress.is_file() is (not stdout_only)


@pytest.mark.parametrize("stdout_only", [False, True])
def test_export_requires_a_destination_unless_stdout_only(tmp_path: Path, stdout_only: bool) -> None:
    error, result = _sim(
        tmp_path, "export", stdout_only=stdout_only, budget_s=0.000001, admission_mode=_PROBE,
        model="qwen3-32b", hardware="a5", deployment_mode="colocated", tpot_ms=1000, ttft_ms=1000,
    )
    assert error and result["subcommand"] == "export"
    if stdout_only:
        assert result["exit_code"] == 3 and result["error_code"] == "SIM_BUDGET_EXHAUSTED"
        assert result["payload"]["artifact_availability"] == "not_published_stdout_only"
    else:
        assert result["exit_code"] == 2 and result["error_code"] == "INVALID_ARGUMENTS"
        assert "artifact destination" in result["message"]
    assert not (tmp_path / "sim" / ".runs").exists()


@pytest.mark.parametrize("subcommand", ["structure", "export"])
def test_unsealed_sim_inputs_fail_closed_without_probe_opt_in(tmp_path: Path, subcommand: str) -> None:
    if subcommand == "structure":
        source = tmp_path / "case.json"
        source.write_text(json.dumps(compose_case(
            "qwen3-32b", "a3", tp=1, layers=1, prompt_tokens=16, output_tokens=2,
        )), encoding="utf-8")
        error, result = _sim(tmp_path, subcommand, case=str(source), phase="decode", tokens=1, context=16)
        sku = "Ascend910_9392"
    else:
        error, result = _sim(
            tmp_path, subcommand, model="qwen3-32b", hardware="a5", deployment_mode="colocated",
            prompt_tokens=16, output_tokens=4, tpot_ms=1000, ttft_ms=1000, stdout_only=True,
        )
        sku = "Ascend950DT_9582"
    assert error and result["exit_code"] == 2 and result["error_code"] == "INVALID_ARGUMENTS", result
    assert result["message"] == f"five_tuple_not_certified:qwen3-32b:{sku}:exact_cann_patch_required"
    assert "artifact" not in result and not (tmp_path / "sim" / ".runs").exists()


@pytest.mark.parametrize("stdout_only", [False, True])
def test_structure_accepts_stdout_only_as_gateway_policy(tmp_path: Path, stdout_only: bool) -> None:
    source = tmp_path / "case.json"
    source.write_text(json.dumps(compose_case(
        "qwen3-32b", "a3", tp=1, layers=1, prompt_tokens=16, output_tokens=2,
    )), encoding="utf-8")
    error, result = _sim(
        tmp_path, "structure", case=str(source), phase="decode", tokens=1, context=16, replicas=[0],
        stdout_only=stdout_only, admission_mode=_PROBE,
    )
    assert not error and result["exit_code"] == 0 and result["domain_outcome"] == "ok"
    assert result["truncated"] is True
    assert ("artifact" in result) is (not stdout_only)
    assert bool(list((tmp_path / "sim" / ".runs").glob("*/result.json"))) is (not stdout_only)


@pytest.mark.parametrize("invalid", [None, "true", 0, 1, []])
def test_gateway_rejects_non_boolean_before_launch(tmp_path: Path, invalid: object) -> None:
    error, result = _sim(tmp_path, "catalog", stdout_only=invalid)
    assert error and result["error_code"] == "invalid_argument"
    assert "stdout_only" in result["message"]
    assert "subcommand" not in result and "exit_code" not in result
    assert not (tmp_path / "sim").exists()


def test_tool_surfaces_and_read_artifact_parameter_scope(tmp_path: Path) -> None:
    for surface, count in (("all", 11), ("workflow", 1)):
        tools = json.loads(_exchange(tmp_path, "tools/list", {}, surface=surface))["result"]["tools"]
        assert len(tools) == count
    error, result = _sim(tmp_path, "read_artifact", stdout_only=False)
    assert error and result["error_code"] == "invalid_argument"
