# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Acquire and validate an NPU lease before routing and executing a workload."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mindie_agent.core.observability import record_degraded
from mindie_agent.core.outcome import OutcomeState

if TYPE_CHECKING:
    from mindie_agent.coord.api import LeaseReceipt
    from mindie_agent.coord.host_queue_client import HostQueueClient
    from mindie_agent.offload.api import OffloadPolicy, OffloadReceipt, WheelSyncReceipt
    from mindie_agent.offload.executor import GoGatedFn, PrepareGatedFn, RemoteRunnerFn


def execute_with_auto_lease(
    policy: OffloadPolicy,
    command_argv: Sequence[str],
    *,
    machines: Any = None,
    lease_receipt: LeaseReceipt | Mapping[str, Any] | Path | str | None = None,
    count: int = 1,
    devices: Sequence[int] = (),
    per_die_hbm_mb: int = 0,
    shared: bool = False,
    cwd: Path | str | None = None,
    env_overrides: Sequence[tuple[str, str]] = (),
    stdout_json_path: Path | None = None,
    require_json_summary: bool = False,
    wheel_sync: WheelSyncReceipt | None = None,
    remote_runner: RemoteRunnerFn | None = None,
    prepare_fn: PrepareGatedFn | None = None,
    go_fn: GoGatedFn | None = None,
    acquire_lease_fn: Callable[..., LeaseReceipt] | None = None,
    release_lease_fn: Callable[[LeaseReceipt], Any] | None = None,
    host_state_dir: str | None = None,
    host_queue_client: HostQueueClient | None = None,
    data_home: Path | None = None,
) -> OffloadReceipt:
    """Acquire a T3 NPU lease BEFORE calling pure `route_workload()` (RT-07), then execute."""
    from mindie_agent.coord.api import LeaseReceipt, LeaseRequest
    from mindie_agent.coord.host_queue_client import HostQueueClient
    from mindie_agent.coord.identity import resolve_owner
    from mindie_agent.coord.machines import MachinesRegistry
    from mindie_agent.offload.api import WorkloadTier
    from mindie_agent.offload.executor import (
        _assert_cpu_only_worker,
        _resolve_effective_host_state_dir,
        _resolve_t3_host_alias,
        execute_offloaded,
        require_remote_t3_target,
        route_workload,
    )

    _assert_cpu_only_worker(policy, command_argv)
    if policy.tier is WorkloadTier.T3:
        require_remote_t3_target(policy)
    acquired: LeaseReceipt | None = lease_receipt if isinstance(lease_receipt, LeaseReceipt) else None
    auto_acquired = policy.tier is WorkloadTier.T3 and lease_receipt is None
    hq_client: HostQueueClient | None = host_queue_client
    eff_host_state_dir = _resolve_effective_host_state_dir(
        host_state_dir,
        host_queue_client=host_queue_client,
        lease_id=acquired.lease_id if acquired is not None else None,
        data_home=data_home,
    )

    if auto_acquired:
        host_alias = _resolve_t3_host_alias(
            policy, machines, count=count, devices=devices, per_die_hbm_mb=per_die_hbm_mb, shared=shared,
        )
        if acquire_lease_fn is not None:
            acquired = acquire_lease_fn(
                host_alias=host_alias,
                count=count,
                devices=tuple(devices),
                per_die_hbm_mb=per_die_hbm_mb,
                shared=shared,
                host_state_dir=eff_host_state_dir,
            )
        else:
            if hq_client is None:
                hq_client = HostQueueClient(
                    registry=machines if isinstance(machines, MachinesRegistry) else None,
                    host_state_dir=eff_host_state_dir,
                    data_home=data_home,
                )
            req = LeaseRequest(
                host_alias=host_alias,
                owner=resolve_owner(None),
                mode="shared" if shared else "exclusive",
                requested_count=0 if devices else max(1, int(count)),
                requested_devices=tuple(int(d) for d in devices),
                per_die_hbm_mb=max(0, int(per_die_hbm_mb)),
            )
            acquired = hq_client.submit_acquire(req)
    effective_lease = acquired if auto_acquired else lease_receipt

    def _rollback_auto_lease() -> None:
        if not auto_acquired or acquired is None or not acquired.lease_id:
            return
        try:
            if release_lease_fn is not None:
                release_lease_fn(acquired)
            elif hq_client is not None:
                hq_client.release(
                    acquired.host_alias,
                    lease_id=acquired.lease_id,
                    coordination_epoch=acquired.coordination_epoch,
                    fence_token=acquired.fence_token or None,
                    quiet=True,
                )
        except TimeoutError:
            raise
        except Exception as exc:
            record_degraded(
                "auto_lease_rollback_failed",
                f"host={acquired.host_alias} lease_id={acquired.lease_id}: {type(exc).__name__}: {exc}",
            )

    try:
        decision = route_workload(
            policy,
            machines=machines,
            lease_receipt=effective_lease,
        )
        final_state_dir = _resolve_effective_host_state_dir(
            host_state_dir,
            host_queue_client=hq_client,
            lease_id=decision.lease_injection.lease_id if decision.lease_injection is not None else None,
            data_home=data_home,
        )
        receipt = execute_offloaded(
            policy,
            decision,
            command_argv,
            cwd=cwd,
            env_overrides=env_overrides,
            stdout_json_path=stdout_json_path,
            require_json_summary=require_json_summary,
            wheel_sync=wheel_sync,
            lease_receipt=acquired,
            host_state_dir=final_state_dir,
            host_queue_client=hq_client,
            data_home=data_home,
            remote_runner=remote_runner,
            prepare_fn=prepare_fn,
            go_fn=go_fn,
        )
    except BaseException:
        _rollback_auto_lease()
        raise

    if auto_acquired and receipt.outcome is OutcomeState.FAILED and receipt.remote_job_id is None:
        _rollback_auto_lease()
    return receipt
