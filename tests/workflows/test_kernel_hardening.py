# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression tests for persisted workflow state and dispatch evidence."""

import json
import shlex
from pathlib import Path

import pytest
from mindie_agent.core.outcome import ExitCode
from mindie_agent.workflows import kernel as workflow_kernel
from mindie_agent.workflows.api import (
    CampaignSpec,
    CampaignState,
    FailureClass,
    StageSpec,
    UnitContext,
    UnitExecutionResult,
    UnitState,
    WorkflowRunOptions,
    WorkflowType,
    WorkUnitSpec,
)
from mindie_agent.workflows.kernel import CampaignKernel

pytestmark = pytest.mark.tier1


def campaign_spec(*units: WorkUnitSpec) -> CampaignSpec:
    return CampaignSpec(
        workflow_type=WorkflowType.PROFILE_CAPTURE,
        campaign_id="campaign",
        stages=(StageSpec("capture"),),
        units=units or (WorkUnitSpec("upstream", "capture", max_retries=0),),
    )


def test_abort_after_dispatch_requires_reconciliation(tmp_path: Path) -> None:
    state_dir = tmp_path / "campaigns with 'quotes'"
    kernel = CampaignKernel(state_dir=state_dir)
    spec = campaign_spec()

    def crash(ctx: UnitContext) -> UnitExecutionResult:
        ctx.register_pre_dispatch(
            remote_job_id="job-1", remote_host="worker-a", lease_id="lease-1", fence_token=42,
        )
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        kernel.run(spec, crash)

    aborted = kernel.abort("campaign")
    assert aborted.state is CampaignState.ABORTED
    assert aborted.exit_code is ExitCode.CANCELLED
    assert aborted.unknown_unit_ids == ("upstream",)
    resume = shlex.split(aborted.resume_command)
    assert resume == ["mindie-agent", "workflow", "resume", "campaign", "--state-dir", str(state_dir.resolve())]
    (reconcile,) = aborted.reconcile_commands
    assert shlex.split(reconcile)[:6] == [*resume[:2], "reconcile", *resume[3:]]

    inspection = kernel.inspect("campaign")
    assert inspection is not None
    (unit,) = inspection["units"]
    assert unit["state"] == "UNKNOWN_EXTERNAL"
    (attempt,) = unit["attempts"]
    assert attempt["state"] == "UNKNOWN_EXTERNAL"
    assert attempt["submission_state"] == "uncertain"
    assert attempt["effect_state"] == "unknown"
    assert inspection["leases"] == []
    checkpoint = json.loads((kernel.campaign_dir("campaign") / "checkpoint.json").read_bytes())
    assert "active_leases" not in checkpoint
    assert checkpoint["dispatch_evidence"] == [
        {"lease_id": "lease-1", "host_alias": "worker-a", "fence_token": 42}
    ]

    def unexpected_dispatch(_ctx: UnitContext) -> UnitExecutionResult:
        pytest.fail("An unresolved dispatch was retried")

    blocked = kernel.run(spec, unexpected_dispatch, options=WorkflowRunOptions(resume=True, retry_failed=True))
    assert blocked.state is CampaignState.NEEDS_RECONCILE
    assert blocked.exit_code is ExitCode.UNCERTAIN


def test_retry_runs_previously_skipped_dependants_in_order(tmp_path: Path) -> None:
    kernel = CampaignKernel(state_dir=tmp_path)
    spec = campaign_spec(
        WorkUnitSpec("downstream", "capture", upstream_unit_ids=("upstream",)),
        WorkUnitSpec("upstream", "capture", unit_order=1, max_retries=0),
    )
    dispatched: list[str] = []

    def execute(ctx: UnitContext) -> UnitExecutionResult:
        dispatched.append(ctx.unit_spec.unit_id)
        if dispatched == ["upstream"]:
            return UnitExecutionResult(UnitState.FAILED_RETRYABLE, FailureClass.RETRYABLE_TRANSIENT)
        return UnitExecutionResult(UnitState.SUCCEEDED)

    first = kernel.run(spec, execute)
    assert first.state is CampaignState.PARTIAL
    assert first.counts["skipped"] == 1
    assert dispatched == ["upstream"]

    retried = kernel.run(spec, execute, options=WorkflowRunOptions(resume=True, retry_failed=True))
    assert retried.state is CampaignState.SUCCEEDED
    assert retried.counts["succeeded"] == 2
    assert retried.counts["skipped"] == 0
    assert dispatched == ["upstream", "upstream", "downstream"]


def test_failed_receipt_append_keeps_next_receipt_recoverable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    kernel = CampaignKernel(state_dir=tmp_path)
    write = workflow_kernel.os.write
    fail_next_write = False

    def tear_started_receipt(fd: int, data: bytes | memoryview) -> int:
        nonlocal fail_next_write
        if fail_next_write:
            fail_next_write = False
            return 0
        if b'"event":"unit_started"' in bytes(data):
            fail_next_write = True
            return write(fd, data[:32])
        return write(fd, data)

    with monkeypatch.context() as patch:
        patch.setattr(workflow_kernel.os, "write", tear_started_receipt)
        summary = kernel.run(campaign_spec(), lambda _: UnitExecutionResult(UnitState.SUCCEEDED))

    assert summary.state is CampaignState.SUCCEEDED
    assert summary.receipt_warning is not None
    assert "unit_started" in summary.receipt_warning
    cdir = kernel.campaign_dir("campaign")
    next_seq, torn = workflow_kernel.recover_receipts_journal(cdir)
    assert torn is None
    records = [json.loads(line) for line in (cdir / "receipts.jsonl").read_bytes().splitlines()]
    assert next_seq == len(records) + 1
    assert "unit_started" not in {record["event"] for record in records}
    assert "unit_finished" in {record["event"] for record in records}
