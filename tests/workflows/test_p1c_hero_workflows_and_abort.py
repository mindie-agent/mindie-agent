# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify end-to-end workflow behavior and cooperative abort."""

from __future__ import annotations

import json
import shlex
import threading
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.core.outcome import ExitCode
from mindie_agent.offload.executor import RemoteExecResult
from mindie_agent.workflows.api import (
    CampaignSpec,
    CampaignState,
    StageSpec,
    UnitContext,
    UnitExecutionResult,
    UnitState,
    WorkflowRunOptions,
    WorkflowType,
    WorkUnitSpec,
)
from mindie_agent.workflows.calibrate_stack import (
    run_calibrate_stack,
)
from mindie_agent.workflows.kernel import (
    CampaignKernel,
    abort_campaign,
    request_campaign_abort,
)

from workflows.test_calibrate_stack_core import _run_cpu_calibration_worker


@pytest.mark.tier1
def test_cooperative_campaign_abort_while_controller_holds_lock(tmp_path: Path) -> None:
    """request_campaign_abort() + abort_campaign() stop a live locked controller without deadlocking."""
    state_dir = tmp_path / "campaigns"
    cid = "wf-coop-abort-1"
    spec = CampaignSpec(
        workflow_type=WorkflowType.CALIBRATE_STACK,
        campaign_id=cid,
        env_fingerprint_id="env-test",
        stages=(StageSpec(stage_id="S1", stage_order=0),),
        units=(
            WorkUnitSpec(unit_id="u1", stage_id="S1", unit_order=0),
            WorkUnitSpec(unit_id="u2", stage_id="S1", unit_order=1, upstream_unit_ids=("u1",)),
        ),
    )

    u1_started = threading.Event()
    u1_release = threading.Event()
    executed: list[str] = []

    def _executor(ctx: UnitContext) -> UnitExecutionResult:
        executed.append(ctx.unit_spec.unit_id)
        if ctx.unit_spec.unit_id == "u1":
            u1_started.set()
            u1_release.wait(timeout=5.0)
            ctx.raise_if_cancelled()
        return UnitExecutionResult(state=UnitState.SUCCEEDED)

    holder: dict[str, Any] = {}

    def _run_bg() -> None:
        holder["summary"] = CampaignKernel(state_dir).run(
            spec,
            _executor,
            options=WorkflowRunOptions(state_dir=state_dir, campaign_id=cid),
            install_signal_handlers=False,
        )

    th = threading.Thread(target=_run_bg, daemon=True)
    th.start()
    assert u1_started.wait(timeout=5.0)

    # Write cooperative cancel request while controller holds campaign.lock!
    cancel_meta = request_campaign_abort(state_dir / cid, reason="operator stop")
    cancel_path = state_dir / cid / "cancel.request.json"
    assert isinstance(cancel_meta, dict)
    assert cancel_path.is_file()

    # abort_campaign() MUST NOT deadlock; once controller observes cancel.request.json it stops & yields lock!
    u1_release.set()
    abort_sum = abort_campaign(state_dir / cid, reason="operator stop", wait_for_controller_s=3.0)
    th.join(timeout=5.0)
    assert not th.is_alive()

    assert abort_sum.state is CampaignState.ABORTED
    assert holder["summary"].state is CampaignState.ABORTED
    assert holder["summary"].exit_code is ExitCode.CANCELLED
    assert executed == ["u1"]
    assert not cancel_path.exists()


@pytest.mark.tier1
def test_calibrate_stack_remote_host_dispatches_stages_1_to_3_via_ssh_and_lease(tmp_path: Path) -> None:
    """Execute the dispatched worker commands at the SSH boundary on a CPU-only host."""
    from mindie_agent.coord.api import LeaseReceipt

    worker_statuses: list[str] = []
    lease_events: list[str] = []

    lease_seq = 0

    class _FakeLeaseMgr:
        def acquire(self, host: str, *, cards: int = 1) -> LeaseReceipt:
            nonlocal lease_seq
            lease_seq += 1
            lease_events.append(f"acquire:{host}:{cards}")
            ids = tuple(range(cards))
            vis = ",".join(str(i) for i in ids)
            return LeaseReceipt(
                schema_version="mindie-lease-receipt/1",
                lease_id=f"lease-cal-rem-{lease_seq}",
                mode="exclusive",
                state="active",
                owner="tester",
                host="192.0.2.99",
                host_alias=host,
                container=None,
                canonical_host_id="192.0.2.99:22",
                coordination_epoch="ep-cal",
                fence_token=10 + lease_seq,
                allowed_phy_ids=ids,
                ascend_rt_visible_devices=vis,
                service_ports=(),
                compile_budget=None,
                master_addr=None,
                master_port=None,
                nnodes=1,
                node_rank=0,
                gang=None,
                nodes=(),
                expires_at="2099-01-01T00:00:00Z",
                submission_state="confirmed",
                resources_released=False,
            )

        def release(self, info: Any) -> None:
            lid = info["lease_id"] if isinstance(info, dict) else getattr(info, "lease_id", "")
            lease_events.append(f"release:{lid}")

    def _remote_runner(host: str, cmd: str, cwd: str | None, timeout_s: float) -> RemoteExecResult:
        assert host == "ascend-a2-live"
        assert cwd is None
        *prefix, interpreter, flag, script = shlex.split(cmd)
        assert (interpreter, flag) == ("python3", "-c")
        assignments: dict[str, str] = {}
        if prefix:
            assert prefix[0] == "env"
            for assignment in prefix[1:]:
                key, value = assignment.split("=", 1)
                assignments[key] = value
            assert assignments["MINDIE_LEASE_ID"] == f"lease-cal-rem-{lease_seq}"
            cards = int(lease_events[-1].rsplit(":", 1)[1])
            assert assignments["ASCEND_RT_VISIBLE_DEVICES"] == ",".join(map(str, range(cards)))
        result = _run_cpu_calibration_worker(
            script, cwd=tmp_path, env_overrides=tuple(assignments.items()), timeout_s=min(15.0, timeout_s),
        )
        receipt = json.loads(result.stdout)
        if assignments:
            assert receipt["status"] == "torch_npu_unavailable"
            worker_statuses.append("hccl_fabric" if "hostname" in receipt else "l0_curves")
        else:
            assert receipt["env"]["sku"] == "Ascend910B4-1"
            worker_statuses.append("env_abi")
        return result

    state_dir = tmp_path / "cal_state"
    out_dir = tmp_path / "cal_out"
    summary = run_calibrate_stack(
        framework="vllm-ascend@0.11",
        cann="auto",
        sku="Ascend910B4-1",
        host="ascend-a2-live",
        profile="quick",
        ops=("matmul",),
        dtypes=("bf16",),
        ranks=(2,),
        out_dir=out_dir,
        options=WorkflowRunOptions(state_dir=state_dir, campaign_id="cal-rem-1", max_failures=64),
        enable_phase_b=False,
        with_1layer=False,
        remote_runner=_remote_runner,
        lease_manager=_FakeLeaseMgr(),
    )
    assert summary.state is CampaignState.FAILED
    units = CampaignKernel(state_dir).inspect(summary.campaign_id)["units"]
    stages = [unit["stage_id"] for unit in units]
    assert stages == worker_statuses
    assert set(stages) == {"env_abi", "l0_curves", "hccl_fabric"}
    assert units[0]["state"] == UnitState.SUCCEEDED.value
    for unit in units[1:]:
        assert unit["state"] == UnitState.FAILED_TERMINAL.value
        assert unit["last_error_code"] == "TORCH_NPU_UNAVAILABLE"
        assert unit["attempt_count"] == 1
    assert lease_events == [
        "acquire:ascend-a2-live:1",
        "release:lease-cal-rem-1",
        "acquire:ascend-a2-live:2",
        "release:lease-cal-rem-2",
    ]
    assert not (out_dir / "calibration_bundle.v1.json").exists()
