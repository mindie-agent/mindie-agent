# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave 3 Pass 1 deep-review regression tests for offload/executor.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from mindie_agent.coord.api import MachineRecord
from mindie_agent.coord.machines import upsert_machine
from mindie_agent.core.api import OutcomeState
from mindie_agent.offload import OffloadPolicy, RemoteHostCandidate, WorkloadTier, route_workload
from mindie_agent.offload import executor as e
from mindie_agent.remote.target import machines_json_path
from tests.remote.test_remote_ops import (
    isolated_env as isolated_env,
)
from tests.remote.test_remote_ops import (
    loopback_ssh as loopback_ssh,
)


@pytest.mark.tier1
def test_w3_offload_checks_live_remote_output(tmp_path: Path, loopback_ssh: Path) -> None:
    with pytest.raises(e.ZeroRawPullError) as empty:
        e.enforce_zero_raw_pull_guard(b"\n")
    assert empty.value.error_code == "ZERO_RAW_PULL_EMPTY"

    upsert_machine(MachineRecord(alias="build", ssh_host="build.example"), path=machines_json_path())
    policy = OffloadPolicy(
        WorkloadTier.T2, "profiler", "analyze", target="build",
        requires_zero_raw_pull=True, max_return_bytes=32,
    )
    route = route_workload(policy, machines=(RemoteHostCandidate("build", "build.example"),))
    summary = e.execute_offloaded(
        policy, route,
        [sys.executable, "-c", "import sys; print('{\"summary\":{\"op\":\"matmul\"}}'); print('warn', file=sys.stderr)"],
        cwd=tmp_path, auto_sync_package=False,
    )
    assert summary.outcome is OutcomeState.SUCCEEDED and summary.exit_code == 0, summary.error_message
    assert summary.stdout_text == '{"summary":{"op":"matmul"}}\n'
    assert summary.parsed_json == {"summary": {"op": "matmul"}}
    assert summary.stderr_tail == "warn"

    rec = e.execute_offloaded(
        policy, route, [sys.executable, "-c", "import sys; sys.stderr.write('diagnostic ' * 20); sys.exit(7)"],
        cwd=tmp_path, auto_sync_package=False,
    )
    assert rec.outcome is OutcomeState.FAILED and rec.exit_code == 7
    assert "diagnostic" in rec.error_message
    assert len(rec.error_message.encode("utf-8")) <= 32


@pytest.mark.tier1
def test_w3_offload_reports_cleanup_from_the_live_worker(tmp_path: Path, loopback_ssh: Path) -> None:
    upsert_machine(MachineRecord(alias="build", ssh_host="build.example"), path=machines_json_path())
    policy = OffloadPolicy(WorkloadTier.T2, "sim", "sweep", target="build", work_units=16)
    route = route_workload(
        policy,
        machines=(RemoteHostCandidate("build", "build.example", cpu_cores=32, available_ram_gib=64.0),),
    )
    receipt = e.execute_offloaded(
        policy, route,
        [sys.executable, "-c", "import os, json; print(json.dumps({'workdir': os.getcwd()}))"],
        cwd=tmp_path, auto_sync_package=False,
    )
    assert receipt.outcome is OutcomeState.SUCCEEDED and receipt.exit_code == 0, receipt.error_message
    assert receipt.shm_cleaned is True and receipt.parsed_json is not None
    workdir = Path(receipt.parsed_json["workdir"])
    assert route.remote_workdir is not None and workdir.name == Path(route.remote_workdir).name
    assert not workdir.exists()
