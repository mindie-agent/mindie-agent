# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave-2 TRUE-RED real business-guarding tests for `mindie_agent.offload` (`v0.2.0-rc3a`)."""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.coord.api import MachineRecord
from mindie_agent.coord.host_queue_client import HostQueueClient
from mindie_agent.coord.machines import upsert_machine
from mindie_agent.core.api import Deadline, OutcomeState, ProcessSpec, run_owned
from mindie_agent.offload import api as offload_api
from mindie_agent.offload import executor, router
from mindie_agent.remote import remote_job
from mindie_agent.remote.api import JobAction, RemoteJobRequest, RpcResponse, TargetSpec
from mindie_agent.remote.ssh_pool import get_rpc_pool
from mindie_agent.remote.target import machines_json_path
from tests.offload.test_t1p_offload_lease_gate import LOOPBACK_HOST
from tests.offload.test_t1p_offload_lease_gate import loopback_host_queue as loopback_host_queue
from tests.remote.test_remote_ops import isolated_env as isolated_env
from tests.remote.test_remote_ops import loopback_ssh as loopback_ssh

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.tier1
def test_offload_receipt_payload_dfx_forwarding_and_slots() -> None:
    """REQ-015 / BRG-01 / DFX §1.3 / MA-P0-08."""
    from mindie_agent.core.dfx_trace import DFX_TRACE_SENTINEL

    # 1. Frozen + slots + all 8 additive default fields on OffloadReceipt.
    params = offload_api.OffloadReceipt.__dataclass_params__  # type: ignore[attr-defined]
    assert params.frozen is True and "__slots__" in offload_api.OffloadReceipt.__dict__
    field_names = [f.name for f in dataclasses.fields(offload_api.OffloadReceipt)]
    for expected in (
        "stdout_text",
        "stderr_tail",
        "parsed_json",
        "spill",
        "lease_receipt",
        "child_trace_json",
        "degraded",
        "degraded_reasons",
    ):
        assert expected in field_names, f"OffloadReceipt missing frozen field {expected!r}"

    # 2. Local T0 execution captures stdout_text, parsed_json, stderr_tail, and child_trace_json.
    policy = offload_api.OffloadPolicy(
        tier=offload_api.WorkloadTier.T0,
        command_domain="sim",
        command_name="report",
        force_local=True,
    )
    decision = router.route_workload(policy)
    child_code = (
        "import json, sys\n"
        "print(json.dumps({'tps': 1234.5, 'feasible': True}))\n"
        f"sys.stderr.write({DFX_TRACE_SENTINEL!r} + ' ' + json.dumps({{'op_id':'op-child','degraded':True,'degraded_reasons':['c11:python_fallback:no_compiler']}}) + '\\n')\n"
        "sys.stderr.write('minor stderr line\\n')\n"
    )
    receipt = executor.execute_offloaded(policy, decision, [sys.executable, "-c", child_code])
    assert receipt.outcome is OutcomeState.SUCCEEDED
    assert receipt.stdout_text is not None and "1234.5" in receipt.stdout_text
    assert receipt.parsed_json == {"tps": 1234.5, "feasible": True}
    assert receipt.stderr_tail is not None and "minor stderr line" in receipt.stderr_tail
    assert receipt.child_trace_json is not None and "op-child" in receipt.child_trace_json
    assert receipt.degraded is True
    assert len(receipt.degraded_reasons) >= 1


@pytest.mark.tier1
@pytest.mark.parametrize("command_name", ["fabric-probe", "bench:abi"])
def test_execute_with_auto_lease_and_env_only_lease_injection(
    tmp_path: Path, loopback_host_queue: HostQueueClient, command_name: str,
) -> None:
    """RT-07 / BRG-05 / RT-17."""
    import mindie_agent.offload as offload_pkg

    assert offload_api.execute_with_auto_lease is executor.execute_with_auto_lease
    assert offload_pkg.execute_with_auto_lease is executor.execute_with_auto_lease

    policy_t3 = offload_api.OffloadPolicy(
        tier=offload_api.WorkloadTier.T3,
        command_domain="exp",
        command_name=command_name,
        target=LOOPBACK_HOST,
        requires_npu_lease=True,
    )
    child = (
        "import json, os, sys\n"
        "names = ('MINDIE_LEASE_ID', 'MINDIE_FENCE_TOKEN', 'MINDIE_COORDINATION_EPOCH', "
        "'ASCEND_RT_VISIBLE_DEVICES')\n"
        "print(json.dumps({'argv': sys.argv[1:], 'env': {name: os.environ[name] for name in names}}))"
    )
    receipt = executor.execute_with_auto_lease(
        policy_t3,
        [sys.executable, "-c", child, "--", "--user-arg", "1"],
        devices=(2, 3),
        cwd=tmp_path,
        host_queue_client=loopback_host_queue,
    )
    assert receipt.outcome is OutcomeState.SUCCEEDED, receipt.error_message
    lease = receipt.lease_receipt
    assert lease is not None and receipt.remote_job_id is not None
    output = remote_job(RemoteJobRequest(JobAction.OUTPUT, LOOPBACK_HOST, receipt.remote_job_id, wait_ms=5000))
    assert output.outcome is OutcomeState.SUCCEEDED and output.payload is not None
    assert json.loads(output.payload["stdout"]) == {
        "argv": ["--allowed-phy-ids", "2,3", "--", "--user-arg", "1"],
        "env": {
            "MINDIE_LEASE_ID": lease.lease_id,
            "MINDIE_FENCE_TOKEN": str(lease.fence_token),
            "MINDIE_COORDINATION_EPOCH": lease.coordination_epoch,
            "ASCEND_RT_VISIBLE_DEVICES": "2,3",
        },
    }


@pytest.mark.tier1
def test_offload_timeout_arithmetic_reaches_the_live_rpc(
    tmp_path: Path, loopback_ssh: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    upsert_machine(MachineRecord(alias="lab", ssh_host="lab.example"), path=machines_json_path())
    pool = get_rpc_pool()
    call_builtin = pool.call_builtin
    observed: list[tuple[int, int, float]] = []

    def observe_call(
        target: TargetSpec, op: str, params: dict[str, Any], *, deadline: Deadline, **kwargs: Any,
    ) -> RpcResponse:
        if op == "subreaper.exec_fast":
            observed.append((params["yield_ms"], params["timeout_ms"], deadline.remaining_s()))
        return call_builtin(target, op, params, deadline=deadline, **kwargs)

    monkeypatch.setattr(pool, "call_builtin", observe_call)
    result = executor._default_remote_runner("lab", "printf 'rpc completed\\n'", str(tmp_path), 10.0)
    assert result.ok and result.exit_code == 0, result
    assert result.stdout == "rpc completed\n"
    (yield_ms, timeout_ms, remaining_s), = observed
    assert (yield_ms, timeout_ms) == (5000, 10_000)
    assert remaining_s >= yield_ms / 1000 + 19


@pytest.mark.tier1
def test_offload_barrel_import_stays_lazy() -> None:
    proc = run_owned(ProcessSpec(
        argv=(
            sys.executable,
            "-c",
            (
                "import sys, mindie_agent.offload; "
                "assert 'mindie_agent.offload.executor' not in sys.modules; "
                "assert 'mindie_agent.offload.router' not in sys.modules"
            ),
        ),
        cwd=REPO_ROOT,
        env_unset=("PYTHONPATH",),
        deadline=Deadline.from_timeout(10),
    ))
    assert proc.exit_code == 0, proc.stderr.decode("utf-8", errors="replace")
