# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock regression tests for Python 3.11 generic safety in sim hub and updated optimize guides."""

from __future__ import annotations

import json

import pytest
from mindie_agent.cli.guide import run as guide_run
from mindie_agent.sim.cli import main as sim_cli_main
from mindie_agent.sim.hub.feature_resolver import _initial_states

pytestmark = pytest.mark.tier1


def test_python311_initial_states_no_generic_dataclass_subscript_crash() -> None:
    """Guard against Python 3.11 frozen+slots Generic[T]() TypeError in feature_resolver."""
    states = _initial_states({}, {}, frozenset({"enable_kvpp"}))
    assert "enable_kvpp" in states
    assert states["enable_kvpp"].state == "disabled"


def test_qwen4_sim_predict_step_works_on_python311(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify clean-sheet sim predict --step runs cleanly on Python 3.11+ for Qwen4 A5."""
    rc = sim_cli_main([
        "predict", "--step",
        "--model", "qwen4-35b-a3b",
        "--hardware", "Ascend950DT_9582",
        "--layers", "2",
        "--tp", "1", "--dp", "1", "--ep", "1", "--pp", "1",
        "--quant", "w4a8_mxfp",
        "--stack-pin", "qwen4-35b-a3b@cd01a021",
        "--admission-tier", "structural_probe",
        "--phase", "decode",
        "--bs", "4",
        "--ctx", "4096",
        "--json",
        "--stdout-only",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["outcome"] == "succeeded"


def test_guides_document_host_override_sim_modeling_and_vllm_ascend_csrc(capsys: pytest.CaptureFixture[str]) -> None:
    expected = {
        "bootstrap": ("-host", "--host-only", "--container", "N >= 2 * C", "check checkpoint", "<= 600s", "--host-state-dir"),
        "model": ("sim ceiling", "sim predict", "sim explain", "--opportunities", "OpPhysics", "FusionBoundaries", "VerifiedOpportunities", "sim compare", "sim reconcile", "ObservedVsFloor", "sim sweep", "--override-grid", "falsifiable"),
        "profile": ("Continuous Re-Profiling Across Optimization Waves", "profiler compare"),
        "stack": ("vllm-ascend/csrc", "torch.ops._C_ascend", "ASCEND_CUSTOM_OPP_PATH", "MegaKernel"),
        "replay": ("No local speedup or numerical failure -> iterate or STOP", "near_floor", "underutilized_pipe", "Diagnose high-leverage regressions before discarding"),
        "verify": (
            "Gate 2 — Fast End-State SLO-Boundary Serving Probe", "Mid-campaign wave freeze", "Statistical non-inferiority",
            "repetition loops", "garbled/corrupt text", "N >= 2 * C",
            "exp journal frontier", "exp journal invalidate", "exp journal critic",
            "--achieved-ceiling-ratio", "--profile-wave",
        ),
    }
    for topic, markers in expected.items():
        rc_json = guide_run(["show", topic, "--json"])
        assert rc_json == 0
        payload = json.loads(capsys.readouterr().out)["payload"]
        assert payload["topic"] == topic
        rc_text = guide_run(["show", topic])
        assert rc_text == 0
        body = capsys.readouterr().out
        for marker in markers:
            assert marker in body, f"Guide {topic!r} missing expected guidance {marker!r}"


def test_sim_sweep_override_grid_expands_coupled_knobs(capsys: pytest.CaptureFixture[str]) -> None:
    rc = sim_cli_main([
        "sweep", "--model", "qwen3-32b", "--hardware", "a5",
        "--layers", "2", "--ctx", "128", "--batch-grid", "1,2",
        "--override-grid", "opt.graph_capture=eager,full",
        "--format", "json", "--stdout-only",
    ])
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["schema"] == "mindie-sim.sweep/2"
    assert doc["candidate_count"] == 4
    labels = {entry["label"] for entry in doc["points"]}
    assert "bs=1,opt.graph_capture=eager" in labels
    assert "bs=2,opt.graph_capture=full" in labels

    rc_bad = sim_cli_main([
        "sweep", "--model", "qwen3-32b", "--hardware", "a5",
        "--override-grid", "opt.graph_capture", "--format", "json", "--stdout-only",
    ])
    assert rc_bad == 2
    err = json.loads(capsys.readouterr().out)
    assert err["error"] is True
    assert err["code"] == "SIM_CLI_INVALID_GRID"
