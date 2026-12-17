# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify calibrate-stack through the top-level workflow CLI."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import create_autospec

import pytest
from mindie_agent.core.outcome import ExitCode
from mindie_agent.workflows import calibrate_stack
from mindie_agent.workflows import cli as wf_cli
from mindie_agent.workflows.api import (
    CampaignState,
    CampaignSummary,
    WorkflowType,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SIM_DATA_DIR = REPO_ROOT / "mindie_agent" / "sim" / "_data"


@pytest.fixture(autouse=True)
def _isolate_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    iso = tmp_path / "iso_phase_b"
    for key in tuple(os.environ):
        if key.startswith(("XDG_", "MINDIE_", "REMOTE_DEV_")):
            monkeypatch.delenv(key)
    for key, sub in (
        ("HOME", "home"),
        ("USERPROFILE", "home"),
        ("APPDATA", "appdata"),
        ("LOCALAPPDATA", "localappdata"),
        ("XDG_CONFIG_HOME", "xdg_cfg"),
        ("XDG_DATA_HOME", "xdg_data"),
        ("XDG_CACHE_HOME", "xdg_cache"),
        ("MINDIE_CONFIG_HOME", "mindie_cfg"),
        ("MINDIE_DATA_HOME", "mindie_data"),
        ("MINDIE_DIAGNOSTICS_ROOT", "mindie_diag"),
        ("REMOTE_DEV_AUTH_DIR", "auth"),
        ("UV_CACHE_DIR", "uv_cache"),
        ("TMPDIR", "tmp"),
        ("TEMP", "tmp"),
        ("TMP", "tmp"),
    ):
        monkeypatch.setenv(key, str(iso / sub))
    monkeypatch.setenv("MINDIE_OFFLINE", "1")
    monkeypatch.setenv("MINDIE_DISABLE_UPDATE_CHECK", "1")
    monkeypatch.setenv("MINDIE_DISABLE_FSYNC", "1")
    monkeypatch.setenv("MINDIE_SIM_ACCEL", "python")
    return iso


def _invoke_wf(argv: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    rc = wf_cli.main(argv, stdout=out, stderr=err)
    return rc, out.getvalue(), err.getvalue()


def _parse_single_result(stdout: str, stderr: str) -> dict[str, Any]:
    assert stderr == "", f"Expected empty stderr on --json output, got: {stderr!r}"
    lines = [ln for ln in stdout.splitlines() if ln.strip()]
    assert len(lines) == 1, f"Expected single JSON line on stdout, got: {stdout!r}"
    doc = json.loads(lines[0])
    assert doc["schema"] == "mindie.result/1"
    return doc


@pytest.mark.tier0
def test_phase_b_cli_schemas_and_calibrate_stack_flags() -> None:
    """Verify flag schema coverage on retained calibrate-stack workflow."""
    expected_new_flags: dict[str, set[str]] = {
        "calibrate-stack": {
            "--with-1layer",
            "--s4-capture-cmd",
            "--s4-trace-dir",
            "--enable-phase-b",
            "--require-sim-alignment",
            "--from-stage",
            "--allow-cross-sku-overlay",
        },
    }
    for subcmd, req_flags in expected_new_flags.items():
        rc, out, err = _invoke_wf([subcmd, "--schema"])
        assert rc == 0 and err == ""
        doc = json.loads(out)
        flags = {f for opt in doc["options"] for f in opt.get("flags", [])}
        missing = req_flags - flags
        assert not missing, f"{subcmd} --schema missing Phase B flags: {sorted(missing)}"


@pytest.mark.tier1
def test_e2e_cli_calibrate_stack_phase_b_flags_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`calibrate-stack` forwards --with-1layer, --enable-phase-b, --from-stage sim_reconcile cleanly."""
    run_calibration = create_autospec(
        calibrate_stack.run_calibrate_stack,
        return_value=CampaignSummary(
            campaign_id="cal-pb-1",
            workflow_type=WorkflowType.CALIBRATE_STACK,
            state=CampaignState.SUCCEEDED,
            exit_code=ExitCode.OK,
            counts={"total": 5, "succeeded": 5},
        ),
    )
    monkeypatch.setattr(calibrate_stack, "run_calibrate_stack", run_calibration)

    # 1. Omitted flags must NOT pass with_1layer/enable_phase_b so profile defaults apply.
    rc1, out1, err1 = _invoke_wf(["calibrate-stack", "--profile", "quick", "--json"])
    assert rc1 == 0
    _parse_single_result(out1, err1)
    assert run_calibration.call_count == 1
    assert "with_1layer" not in run_calibration.call_args.kwargs
    assert "enable_phase_b" not in run_calibration.call_args.kwargs

    # 2. Explicit --with-1layer, --s4-capture-cmd, --s4-trace-dir, --enable-phase-b, --require-sim-alignment, --from-stage forward cleanly.
    trace_stub = tmp_path / "s4_trace_stub"
    rc2, out2, err2 = _invoke_wf(
        [
            "calibrate-stack",
            "--profile",
            "standard",
            "--with-1layer",
            "--s4-capture-cmd",
            "python3 capture.py {output_dir}",
            "--s4-trace-dir",
            str(trace_stub),
            "--enable-phase-b",
            "--require-sim-alignment",
            "--from-stage",
            "sim_reconcile",
            "--json",
        ]
    )
    assert rc2 == 0
    _parse_single_result(out2, err2)
    assert run_calibration.call_count == 2
    forwarded = run_calibration.call_args.kwargs
    assert forwarded["with_1layer"] is True
    assert forwarded["s4_capture_cmd"] == "python3 capture.py {output_dir}"
    assert forwarded["s4_trace_dir"] == trace_stub
    assert forwarded["enable_phase_b"] is True
    assert forwarded["require_sim_alignment"] is True
    assert forwarded["options"].from_stage == "sim_reconcile"


@pytest.mark.tier1
def test_e2e_cli_calibrate_stack_phase_b_dry_run(tmp_path: Path) -> None:
    dry_state = tmp_path / "cal_pb_dry_never"
    base = [
        "calibrate-stack", "--profile", "quick", "--sku", "Ascend910_9392",
        "--state-dir", str(dry_state), "--dry-run", "--json",
    ]
    base_rc, base_out, base_err = _invoke_wf(base)
    assert base_rc == ExitCode.OK, base_out
    baseline = _parse_single_result(base_out, base_err)["payload"]
    assert baseline["dry_run"] is True
    assert baseline["counts"]["would_execute"] > 0
    assert not dry_state.exists()

    rc, out, err = _invoke_wf(
        [*base, "--with-1layer", "--enable-phase-b", "--from-stage", "sim_reconcile"]
    )
    assert rc == ExitCode.OK, out
    result = _parse_single_result(out, err)["payload"]
    assert result["dry_run"] is True
    assert result["counts"]["would_execute"] >= baseline["counts"]["would_execute"] + 2
    assert not dry_state.exists()
