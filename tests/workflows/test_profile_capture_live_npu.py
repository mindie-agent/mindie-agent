# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier-2 live Ascend NPU verification for Workflow 1 (`profile-capture`).

Skipped automatically on hosts without live Ascend NPU access (`MINDIE_LIVE_NPU_HOST` or
local `/dev/davinci0` + `msprof`). Exercises real resumable 2-shape capture with clean
interruption and zero-duplicate-work `--resume`.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.core.outcome import ExitCode
from mindie_agent.workflows.api import (
    SUMMARY_MAX_BYTES,
    CampaignState,
    UnitContext,
    WorkflowRunOptions,
)
from mindie_agent.workflows.kernel import CampaignKernel
from mindie_agent.workflows.profile_capture import (
    build_profile_capture_campaign_spec,
    make_profile_capture_executor,
    resume_profile_capture,
)

pytestmark = pytest.mark.live_npu


def _resolve_live_npu_target() -> str | None:
    env_host = os.environ.get("MINDIE_LIVE_NPU_HOST", "").strip()
    if env_host:
        return env_host
    if Path("/dev/davinci0").exists() and shutil.which("msprof") is not None:
        return "local"
    return None


@pytest.mark.live_npu
def test_live_npu_profile_capture_interrupt_resume_zero_duplicate(tmp_path: Path) -> None:
    """L2-1: interrupt after shape #1 -> resume skips shape #1 (0 duplicates), finishes shape #2, < 64 KiB summary."""
    host = _resolve_live_npu_target()
    if host is None:
        pytest.skip("Live Ascend NPU host not configured (set MINDIE_LIVE_NPU_HOST or run on an Ascend NPU host).")

    state_dir = tmp_path / "live_campaigns"
    out_dir = tmp_path / "live_out"
    override_cmd = os.environ.get("MINDIE_LIVE_NPU_CAPTURE_CMD", "").strip()
    if override_cmd:
        cmd_str = override_cmd
    elif host == "local":
        workload_py = tmp_path / "npu_matmul_smoke.py"
        workload_py.write_text(
            "import torch, torch_npu\n"
            "x = torch.randn(256, 256, device='npu')\n"
            "y = x @ x\n"
            "torch.npu.synchronize()\n",
            encoding="utf-8",
        )
        cmd_str = shlex.join((sys.executable, str(workload_py)))
    else:
        cmd_str = "python3 -c \"import torch,torch_npu;x=torch.randn(256,256,device='npu');y=x@x;torch.npu.synchronize()\""
    spec_dict: dict[str, Any] = {
        "mode": "msprof",
        "host": host,
        "command": cmd_str,
        "output_dir": str(out_dir),
        "shapes": [
            {"batch": 1, "seq": 128},
            {"batch": 2, "seq": 256},
        ],
        "analyze": True,
        "analysis": {"auto_step": False, "full_range": True},
        "thermal_guard": True,
        "lease_required": host != "local",
    }

    kernel = CampaignKernel(state_dir=state_dir)
    campaign_spec = build_profile_capture_campaign_spec(spec_dict)
    base_exec = make_profile_capture_executor(spec_dict)
    cancel_evt = threading.Event()
    observed_capture_runs: dict[str, int] = {}

    def _interrupting_exec(ctx: UnitContext) -> Any:
        if ctx.unit_spec.stage_id == "S2_CAPTURE_MATRIX":
            uid = ctx.unit_spec.unit_id
            observed_capture_runs[uid] = observed_capture_runs.get(uid, 0) + 1
        result = base_exec(ctx)
        if ctx.unit_spec.unit_id == "capture_000":
            cancel_evt.set()
        return result

    interrupted = kernel.run(
        campaign_spec,
        _interrupting_exec,
        options=WorkflowRunOptions(state_dir=state_dir, campaign_id="live_prof_cap_01"),
        cancel_event=cancel_evt,
    )
    assert interrupted.exit_code is ExitCode.CANCELLED
    assert observed_capture_runs == {"capture_000": 1}

    resumed = resume_profile_capture(
        "live_prof_cap_01",
        options=WorkflowRunOptions(state_dir=state_dir),
        kernel=kernel,
    )
    assert resumed.state is CampaignState.SUCCEEDED
    assert resumed.exit_code is ExitCode.OK
    inspected = kernel.inspect("live_prof_cap_01")
    assert inspected is not None
    attempts_by_unit = {unit["unit_id"]: unit["attempts"] for unit in inspected["units"]}
    assert len(attempts_by_unit["capture_000"]) == 1
    assert len(attempts_by_unit["capture_001"]) == 1
    assert len(json.dumps(resumed.to_dict(), separators=(",", ":")).encode("utf-8")) < SUMMARY_MAX_BYTES
