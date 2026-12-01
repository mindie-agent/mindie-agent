# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""TRACK1-FINAL-POLISH regressions for H1H2 P2-1 and P2-2 in offload/*."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.coord.api import LeaseRequest, MachineRecord
from mindie_agent.coord.host_queue_client import (
    HostQueueClient,
    LocalHostQueueTransport,
    load_host_queue_payload,
    remote_script_path,
)
from mindie_agent.coord.machines import load_machines, upsert_machine
from mindie_agent.core.api import ExitCode, OutcomeState
from mindie_agent.offload.api import OffloadPolicy, WorkloadTier
from mindie_agent.offload.executor import (
    build_t3_start_spec,
    execute_with_auto_lease,
    submit_t3_background_job,
)
from mindie_agent.offload.router import OffloadRoutingError, route_workload
from mindie_agent.remote import go_gated_job, prepare_gated_job, remote_job, stop_remote_job
from mindie_agent.remote.api import (
    JobAction,
    JobLifecycleState,
    LeaseAttachment,
    RemoteError,
    RemoteJobRequest,
    RpcResponse,
    TargetSpec,
    UncertainSubmissionError,
)
from mindie_agent.remote.ops_exec import _serialize_lease_attachment
from mindie_agent.remote.ssh_pool import get_rpc_pool
from mindie_agent.remote.target import machines_json_path
from tests.remote.test_remote_ops import isolated_env as isolated_env
from tests.remote.test_remote_ops import loopback_ssh as loopback_ssh

LOOPBACK_HOST = "asc-custom"
_FOUR_CARD_A2_SMI = """\
+------------------------------------------------------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     910B2               | OK            | 75.0        40                0    / 0             |
| 0                         | 0000:C1:00.0  | 0           100 / 32768       100  / 65536         |
+---------------------------+---------------+----------------------------------------------------+
| 1     910B2               | OK            | 75.0        40                0    / 0             |
| 0                         | 0000:C2:00.0  | 0           100 / 32768       100  / 65536         |
+---------------------------+---------------+----------------------------------------------------+
| 2     910B2               | OK            | 75.0        40                0    / 0             |
| 0                         | 0000:C3:00.0  | 0           100 / 32768       100  / 65536         |
+---------------------------+---------------+----------------------------------------------------+
| 3     910B2               | OK            | 75.0        40                0    / 0             |
| 0                         | 0000:C4:00.0  | 0           100 / 32768       100  / 65536         |
+===========================+===============+====================================================+
| No running processes found in NPU 0..3                                                         |
+===========================+===============+====================================================+
"""


@pytest.fixture
def loopback_host_queue(
    tmp_path: Path, loopback_ssh: Path, monkeypatch: pytest.MonkeyPatch,
) -> HostQueueClient:
    for name, script in (
        ("npu-smi", f'[ "$*" = info ] || exit 64\ncat <<\'SMI\'\n{_FOUR_CARD_A2_SMI}SMI\n'),
        ("ss", '[ "$*" = -ltnH ]\n'),
    ):
        tool = loopback_ssh.parent / name
        tool.write_text("#!/bin/sh\n" + script, encoding="utf-8", newline="\n")
        tool.chmod(0o755)
    monkeypatch.delenv("MINDIE_HQ_TEST_HOOKS", raising=False)
    registry_path = machines_json_path()
    upsert_machine(MachineRecord(alias=LOOPBACK_HOST, ssh_host="192.0.2.1", machine_type="A2"), path=registry_path)
    host_state_dir = tmp_path / "custom_hq_dir"
    host_state_dir.mkdir(mode=0o770)
    return HostQueueClient(
        registry=load_machines(path=registry_path),
        transport=LocalHostQueueTransport(python_executable=sys.executable),
        host_state_dir=str(host_state_dir),
        data_home=tmp_path / "lease-data",
    )


# ---------------------------------------------------------------------------
# H1H2 P2-1: LeaseAttachment carries expected_phy_ids and blocks device mismatch on-host
# ---------------------------------------------------------------------------
@pytest.mark.tier1
def test_t1p_p2_1_t3_lease_attachment_serializes_expected_phy_ids_and_rejects_forged_devices(
    tmp_path: Path, loopback_host_queue: HostQueueClient,
) -> None:
    acquired = loopback_host_queue.submit_acquire(
        LeaseRequest(host_alias=LOOPBACK_HOST, owner="alice", mode="exclusive", requested_count=2),
    )
    assert acquired.allowed_phy_ids == (0, 1)
    forged_receipt = {
        **acquired.to_receipt_dict(),
        "allowed_phy_ids": [2, 3],
        "ascend_rt_visible_devices": "2,3",
    }
    policy = OffloadPolicy(
        tier=WorkloadTier.T3,
        command_domain="profiler",
        command_name="capture",
        requires_npu_lease=True,
    )
    decision = route_workload(policy, lease_receipt=forged_receipt)
    sentinel = tmp_path / "forged_should_not_exist.txt"
    spec, attachment, hook = build_t3_start_spec(
        decision,
        f"printf 'forged' > {sentinel.name}",
        cwd=str(tmp_path),
        host_state_dir=loopback_host_queue.host_state_dir,
    )

    assert attachment.expected_phy_ids == (2, 3)
    assert attachment.stop_drain_s >= attachment.stop_grace_s + 3
    assert hook.kind == "hostqueue_release" and hook.hook_id == f"hq-{acquired.lease_id}"
    assert hook.fence_token == acquired.fence_token
    wire_la = _serialize_lease_attachment(attachment)
    assert wire_la is not None
    assert wire_la["expected_phy_ids"] == [2, 3]

    default_la = LeaseAttachment(
        host_queue_script=attachment.host_queue_script,
        host_state_dir=attachment.host_state_dir,
        db_path=attachment.db_path,
        lease_id="l",
        coordination_epoch="ep",
        fence_token=1,
    )
    assert "expected_phy_ids" not in (_serialize_lease_attachment(default_la) or {})

    prepared = prepare_gated_job(LOOPBACK_HOST, spec)
    assert prepared.state is JobLifecycleState.PREPARED
    with pytest.raises(RemoteError) as rejected:
        go_gated_job(LOOPBACK_HOST, spec.job_id, lease_attachment=attachment)
    assert rejected.value.code == "device_mismatch"
    assert not sentinel.exists()
    status = loopback_host_queue.status(LOOPBACK_HOST, lease_id=acquired.lease_id)
    assert status["leases"][0]["allowed_phy_ids"] == [0, 1]


# ---------------------------------------------------------------------------
# H1H2 P2-2: Custom host_state_dir threading & pre-go hashed helper deployment
# ---------------------------------------------------------------------------
@pytest.mark.tier1
def test_t1p_p2_2_auto_lease_carries_custom_host_state_dir_and_deploys_current_helper(
    tmp_path: Path, loopback_host_queue: HostQueueClient,
) -> None:
    policy = OffloadPolicy(WorkloadTier.T3, "exp", "capture", target=LOOPBACK_HOST, requires_npu_lease=True)
    receipt = execute_with_auto_lease(
        policy, ["printf", "auto-lease\n"], host_queue_client=loopback_host_queue, cwd=tmp_path,
    )
    assert receipt.outcome is OutcomeState.SUCCEEDED, receipt.error_message
    assert receipt.lease_receipt is not None and receipt.remote_job_id is not None
    output = remote_job(RemoteJobRequest(JobAction.OUTPUT, LOOPBACK_HOST, receipt.remote_job_id, wait_ms=5000))
    assert output.outcome is OutcomeState.SUCCEEDED and output.payload is not None
    assert output.payload["stdout"] == "auto-lease\n"
    drained = remote_job(RemoteJobRequest(
        JobAction.OUTPUT, LOOPBACK_HOST, receipt.remote_job_id, wait_ms=5000,
        cursor=output.payload["cursor"], stderr_cursor=output.payload["stderr_cursor"],
    ))
    assert drained.outcome is OutcomeState.SUCCEEDED and drained.payload is not None
    assert drained.payload["eof"] is True
    lease, = loopback_host_queue.status(LOOPBACK_HOST, lease_id=receipt.lease_receipt.lease_id)["leases"]
    assert lease["state"] == "released" and lease["reason"] == "released_clean"

    saved = loopback_host_queue.submit_acquire(
        LeaseRequest(host_alias=LOOPBACK_HOST, owner="alice", mode="exclusive", requested_devices=(1,)),
    )
    assert saved.state == "active" and saved.allowed_phy_ids == (1,)
    current_script = Path(remote_script_path(loopback_host_queue.host_state_dir))
    current_script.unlink()
    stale_script = current_script.parent / "hq-0000000000000000.py"
    stale_script.write_text("raise RuntimeError('stale helper')\n", encoding="utf-8", newline="\n")

    saved_receipt = submit_t3_background_job(
        route_workload(policy, lease_receipt=saved),
        'printf \'%s\\n\' "$ASCEND_RT_VISIBLE_DEVICES"',
        cwd=str(tmp_path), lease_receipt=saved, host_queue_client=loopback_host_queue,
    )
    assert saved_receipt.outcome is OutcomeState.SUCCEEDED, saved_receipt.error_message
    assert saved_receipt.remote_job_id is not None
    assert current_script.read_bytes() == load_host_queue_payload().source_bytes
    output = remote_job(RemoteJobRequest(JobAction.OUTPUT, LOOPBACK_HOST, saved_receipt.remote_job_id, wait_ms=5000))
    assert output.outcome is OutcomeState.SUCCEEDED and output.payload is not None
    assert output.payload["stdout"] == "1\n"


@pytest.mark.tier1
def test_auto_lease_rolls_back_queued_lease_after_routing_failure(loopback_host_queue: HostQueueClient) -> None:
    blocker = loopback_host_queue.submit_acquire(
        LeaseRequest(host_alias=LOOPBACK_HOST, owner="alice", mode="exclusive", requested_count=4),
    )
    assert blocker.state == "active" and blocker.allowed_phy_ids == (0, 1, 2, 3)
    policy = OffloadPolicy(WorkloadTier.T3, "exp", "capture", target=LOOPBACK_HOST, requires_npu_lease=True)

    with pytest.raises(OffloadRoutingError) as rejected:
        execute_with_auto_lease(policy, ["printf", "unexpected"], host_queue_client=loopback_host_queue)

    assert rejected.value.error_code == "LEASE_NOT_ACTIVE"
    status = loopback_host_queue.status(LOOPBACK_HOST)
    leases = {item["lease_id"]: item for item in status["leases"]}
    blocked = leases.pop(blocker.lease_id)
    assert blocked["state"] == "active" and blocked["allowed_phy_ids"] == [0, 1, 2, 3]
    cancelled, = leases.values()
    assert cancelled["state"] == "released" and cancelled["reason"] == "cancelled_queued"


@pytest.mark.tier1
def test_auto_lease_rolls_back_after_failed_remote_preflight(
    tmp_path: Path, loopback_host_queue: HostQueueClient,
) -> None:
    upsert_machine(
        MachineRecord(
            alias=LOOPBACK_HOST, ssh_host="192.0.2.1", machine_type="A2",
            extra_fields=(("root", str(tmp_path / "allowed")), ("cwd", str(tmp_path / "outside"))),
        ),
        path=machines_json_path(),
    )
    policy = OffloadPolicy(WorkloadTier.T3, "profiler", "capture", target=LOOPBACK_HOST, requires_npu_lease=True)

    receipt = execute_with_auto_lease(
        policy, ["printf", "unexpected"], cwd=tmp_path, host_queue_client=loopback_host_queue,
    )

    assert receipt.outcome is OutcomeState.FAILED
    assert receipt.error_code == "REMOTE_PYTHON_PROBE_FAILED" and receipt.remote_job_id is None
    assert receipt.decision.lease_injection is not None
    lease, = loopback_host_queue.status(LOOPBACK_HOST)["leases"]
    assert lease["lease_id"] == receipt.decision.lease_injection.lease_id
    assert lease["state"] == "released" and lease["reason"] == "released_clean"


@pytest.mark.tier1
def test_auto_lease_preserves_active_lease_when_go_ack_is_lost(
    tmp_path: Path, loopback_host_queue: HostQueueClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = get_rpc_pool()
    call_builtin = pool.call_builtin

    def drop_go_ack(target: TargetSpec, op: str, *args: Any, **kwargs: Any) -> RpcResponse:
        response = call_builtin(target, op, *args, **kwargs)
        if op == "subreaper.go" and response.ok:
            raise UncertainSubmissionError("rpc_timeout", "Test lost the acknowledgement after go committed")
        return response

    monkeypatch.setattr(pool, "call_builtin", drop_go_ack)
    policy = OffloadPolicy(WorkloadTier.T3, "exp", "capture", target=LOOPBACK_HOST, requires_npu_lease=True)
    receipt = execute_with_auto_lease(
        policy, ["sleep", "30"], cwd=tmp_path, host_queue_client=loopback_host_queue,
    )
    assert receipt.remote_job_id is not None
    try:
        assert receipt.outcome is OutcomeState.UNKNOWN
        assert receipt.exit_code == ExitCode.UNCERTAIN and receipt.error_code == "rpc_timeout"
        assert receipt.decision.lease_injection is not None
        job = remote_job(RemoteJobRequest(JobAction.STATUS, LOOPBACK_HOST, receipt.remote_job_id))
        assert job.outcome is OutcomeState.SUCCEEDED and job.payload is not None
        assert job.payload["state"] == JobLifecycleState.RUNNING
        lease, = loopback_host_queue.status(LOOPBACK_HOST)["leases"]
        assert lease["lease_id"] == receipt.decision.lease_injection.lease_id
        assert lease["state"] == "active" and lease["allowed_phy_ids"] == [0]
    finally:
        stopped = stop_remote_job(LOOPBACK_HOST, receipt.remote_job_id, grace_ms=100)
        assert stopped.state is JobLifecycleState.KILLED
