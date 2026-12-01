# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Execute the calibration workers in isolated Python processes.
[Invariants] CPU-only runs exercise the real scripts and decode their JSON output.
[Timeouts & Locks] Managed children have bounded deadlines and acquire no leases.
[Side-Effect Policy] Each worker inherits the test's isolated home and temp directories.
"""

from __future__ import annotations

import base64
import json
import socket
import sys
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.core.outcome import Deadline, ExitCode, OutcomeState
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.integrations.calibration_worker import stage_script

pytestmark = pytest.mark.tier1
REPO_ROOT = Path(__file__).resolve().parents[2]


def _run_stage(stage: int, payload: dict[str, Any], cwd: Path) -> dict[str, Any]:
    encoded = base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")
    script = stage_script(stage)
    python_flags = ("-I", "-B", "-S")
    if stage == 1:
        python_flags = ("-I", "-B")
        script = f"import sys\nsys.path.insert(0, {str(REPO_ROOT)!r})\n{script}"
    result = run_owned(
        ProcessSpec(
            argv=(sys.executable, *python_flags, "-c", script),
            deadline=Deadline.from_timeout(12),
            cwd=cwd,
            env_overrides=(("MINDIE_CAL_PAYLOAD_B64", encoded),),
            max_capture_bytes=32_768,
        )
    )
    assert result.outcome is OutcomeState.SUCCEEDED, result.stderr.decode("utf-8", errors="replace")
    assert result.exit_code == ExitCode.OK
    assert not result.stdout_truncated
    return json.loads(result.stdout)


def test_stage1_collects_cpu_stack_fingerprint_and_static_abi(tmp_path: Path) -> None:
    receipt = _run_stage(
        1,
        {"framework": "vllm-ascend@0.13.0", "sku": "Ascend910_9392", "allow_npu_smi": False},
        tmp_path,
    )
    assert receipt["topology"] == {"sku": "Ascend910_9392", "soc_arch": "A3", "dies_per_package": 2}
    env = receipt["env"]
    assert env["schema"] == "mindie-bench-env/1"
    assert env["framework_name"] == "vllm-ascend"
    assert env["framework_version"] == "0.13.0"
    assert env["env_fingerprint_id"].startswith("env-")
    abi = receipt["abi_summary"]
    assert abi["schema"] == "mindie-bench-abi-summary/1"
    assert abi["probe_mode"] == "static_catalog"
    assert abi["supported_builders"] > 0


def test_stage2_reports_missing_npu_runtime(tmp_path: Path) -> None:
    receipt = _run_stage(2, {"plan": {}}, tmp_path)
    assert receipt == {
        "status": "torch_npu_unavailable",
        "reason": "torch_npu is not installed on remote host",
    }


def test_stage3_requires_multinode_launcher_for_inter_node_proof(tmp_path: Path) -> None:
    receipt = _run_stage(3, {"tier": "inter_node_roce", "nodes": 1}, tmp_path)
    assert receipt == {
        "status": "inter_node_unverified",
        "reason": "inter_node_requires_multinode_launcher",
        "hostname": socket.gethostname(),
        "node_rank": 0,
        "nnodes": 1,
        "physical_verification": False,
    }
