# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Zero-NPU cgroup v2 compile lease budgeting, slot reservation, and subreaper dispatch.

[Invariants]
- Compile leases reserve strictly 0 NPU devices (`requested_count=0`, `requested_devices=()`).
- Worker budgeting uses Linux `/proc/meminfo` + cgroup v2 `memory.max`/`memory.current`/`cpu.max`
  at COMPILE_MEMORY_PER_WORKER_MB (2048 MiB/worker) across DEFAULT_MAX_COMPILE_SLOTS (4).
- Clamps build parallelism via `min(user_max_jobs, slots * jobs_per_slot)` and injects
  `MAX_JOBS`, `MINDIE_BUILD_JOBS`, and `CMAKE_BUILD_PARALLEL_LEVEL` (`COMPILE_ENV_CLAMP`).
- Validates caller `extra_env` against RESERVED_ENV_KEYS / RESERVED_ENV_PREFIXES before dispatch.
- NEVER kills remote compile jobs on `--wait` timeout; relies on remote `subreaper_daemon` exit hooks.
[Timeouts & Locks] Bounded RPC timeouts; zero local locks; zero direct subprocess calls.
[Side-Effect Policy] Acquires/releases compile_slots on remote HostQueue and dispatches via SubreaperBridge.
"""

from __future__ import annotations

import shlex
import uuid
from collections.abc import Mapping
from dataclasses import dataclass

from mindie_agent.coord.api import (
    DEFAULT_MAX_COMPILE_SLOTS,
    CompileBudget,
    CompileLeaseSpec,
    LeaseReceipt,
    LeaseRequest,
    MachineRecord,
)
from mindie_agent.coord.continuation import project_continuation, record_coord_event
from mindie_agent.coord.host_queue_client import (
    HostQueueClient,
    HostQueueError,
    SubreaperBridge,
    build_subreaper_start_spec,
    require_prepared_job,
)
from mindie_agent.coord.identity import resolve_owner
from mindie_agent.coord.machines import MachinesRegistry, load_machines, machine_to_target_spec
from mindie_agent.coord.python_selector import compute_build_jobs as compute_compile_budget_linux
from mindie_agent.coord.api import validate_user_env
from mindie_agent.core.api import ExitCode, record_degraded
from mindie_agent.remote.api import LeaseAttachment, SubreaperExitHook, SubreaperStartSpec

__all__ = (
    "COMPILE_ENV_CLAMP_KEYS",
    "CompileDispatchResult",
    "CompileLeaseAcquisition",
    "acquire_compile_lease",
    "build_compile_budget",
    "compute_compile_budget_linux",
    "compute_compile_env_clamp",
    "dispatch_compile_lease",
    "release_compile_lease",
)

COMPILE_ENV_CLAMP_KEYS: tuple[str, ...] = (
    "MAX_JOBS",
    "MINDIE_BUILD_JOBS",
    "CMAKE_BUILD_PARALLEL_LEVEL",
)


@dataclass(frozen=True, slots=True)
class CompileLeaseAcquisition:
    """Result of acquiring a 0-NPU compile slot lease via HostQueue."""

    receipt: LeaseReceipt
    compile_env: Mapping[str, str]
    clamped_jobs: int


@dataclass(frozen=True, slots=True)
class CompileDispatchResult:
    """Result of end-to-end 0-NPU compile lease dispatch via remote subreaper_daemon."""

    job_id: str
    lock_path: str | None
    receipt: LeaseReceipt
    compile_env: Mapping[str, str]
    clamped_jobs: int
    lease_attachment: LeaseAttachment
    exit_hook: SubreaperExitHook
    start_spec: SubreaperStartSpec


def build_compile_budget(
    requested_slots: int,
    max_slots: int = DEFAULT_MAX_COMPILE_SLOTS,
    *,
    meminfo_text: str | None = None,
    cgroup_memory_max: str | None = None,
    cgroup_memory_current: str | None = None,
    cgroup_cpu_max: str | None = None,
    cpu_count: int | None = None,
) -> CompileBudget | None:
    """Project Linux cgroup v2 budget into a frozen CompileBudget, or None when insufficient."""
    if requested_slots <= 0 or requested_slots > max_slots:
        raise ValueError(
            f"requested_slots must be in [1, {max_slots}], got {requested_slots}"
        )
    raw = compute_compile_budget_linux(
        requested_slots=requested_slots,
        max_slots=max_slots,
        meminfo_text=meminfo_text,
        cgroup_memory_max=cgroup_memory_max,
        cgroup_memory_current=cgroup_memory_current,
        cgroup_cpu_max=cgroup_cpu_max,
        cpu_count=cpu_count,
    )
    jobs_per_slot = int(raw["jobs_per_slot"])
    memory_limit_mb = int(raw["memory_limit_mb"])
    if jobs_per_slot < 1 or memory_limit_mb <= 0:
        return None
    return CompileBudget(
        slots=requested_slots,
        jobs_per_slot=jobs_per_slot,
        memory_limit_mb=memory_limit_mb,
        cpu_quota_cores=float(raw["cpu_quota_cores"]),
    )


def compute_compile_env_clamp(
    budget: CompileBudget,
    *,
    user_max_jobs: int | None = None,
) -> tuple[dict[str, str], int]:
    """Compute clamped job count and `COMPILE_ENV_CLAMP` dictionary."""
    if user_max_jobs is not None and user_max_jobs <= 0:
        raise ValueError(f"user_max_jobs must be positive when specified, got {user_max_jobs}")
    budget_cap = budget.max_jobs
    clamped = min(user_max_jobs, budget_cap) if user_max_jobs is not None else budget_cap
    clamped = max(1, clamped)
    env_clamp = {
        "MAX_JOBS": str(clamped),
        "MINDIE_BUILD_JOBS": str(clamped),
        "CMAKE_BUILD_PARALLEL_LEVEL": str(clamped),
    }
    return (env_clamp, clamped)


def _validate_compile_spec(spec: CompileLeaseSpec, *, require_command: bool) -> None:
    if spec.slots <= 0 or spec.slots > DEFAULT_MAX_COMPILE_SLOTS:
        raise ValueError(
            f"compile lease slots must be in [1, {DEFAULT_MAX_COMPILE_SLOTS}], got {spec.slots}"
        )
    if spec.user_max_jobs is not None and spec.user_max_jobs <= 0:
        raise ValueError(
            f"user_max_jobs must be positive when specified, got {spec.user_max_jobs}"
        )
    if require_command and not spec.command:
        raise ValueError("compile lease dispatch requires a non-empty command")
    validate_user_env(spec.extra_env)


def _resolve_target_machine(
    host_alias: str,
    *,
    machine: MachineRecord | None,
    registry: MachinesRegistry | None,
) -> MachineRecord:
    if machine is not None:
        return machine
    reg = registry if registry is not None else load_machines()
    found = reg.get(host_alias)
    if found is None:
        raise HostQueueError(
            "MACHINE_NOT_FOUND",
            f"Host alias {host_alias!r} is not registered in {reg.path}.",
            f"Register it first with `mindie-agent host add {host_alias} --host <ip>`.",
            exit_code=ExitCode.USAGE_ERROR,
        )
    return found


def acquire_compile_lease(
    spec: CompileLeaseSpec,
    *,
    client: HostQueueClient | None = None,
    registry: MachinesRegistry | None = None,
    machine: MachineRecord | None = None,
    timeout_s: float = 30.0,
) -> CompileLeaseAcquisition:
    """Acquire a 0-NPU compile slot lease via HostQueueClient and compute `COMPILE_ENV_CLAMP`."""
    _validate_compile_spec(spec, require_command=False)
    owner = resolve_owner(spec.owner or None)
    hq_client = client if client is not None else HostQueueClient(registry=registry)
    rec = _resolve_target_machine(spec.host_alias, machine=machine, registry=registry)
    container_name = (
        rec.container.name if (spec.use_container and rec.container is not None) else None
    )

    request = LeaseRequest(
        host_alias=rec.alias,
        owner=owner,
        mode="compile",
        requested_count=0,
        requested_devices=(),
        compile_slots=spec.slots,
        wait_s=spec.wait_s,
        estimated_duration_s=spec.estimated_duration_s,
        expected_epoch="auto",
        container_name=container_name,
    )
    receipt = hq_client.submit_acquire(request, machine=rec, timeout_s=timeout_s)

    if receipt.compile_budget is not None:
        compile_env, clamped_jobs = compute_compile_env_clamp(
            receipt.compile_budget, user_max_jobs=spec.user_max_jobs
        )
    else:
        compile_env, clamped_jobs = ({}, 0)

    return CompileLeaseAcquisition(
        receipt=receipt,
        compile_env=compile_env,
        clamped_jobs=clamped_jobs,
    )


def dispatch_compile_lease(
    spec: CompileLeaseSpec,
    *,
    subreaper: SubreaperBridge,
    client: HostQueueClient | None = None,
    registry: MachinesRegistry | None = None,
    machine: MachineRecord | None = None,
    yield_ms: int = 30_000,
    timeout_ms: int | None = None,
    description: str | None = None,
    timeout_s: float = 30.0,
) -> CompileDispatchResult:
    """[Cohesive-Pipeline] Execute 4-step subreaper prepare -> compile slot acquire -> clamp env -> subreaper go."""
    _validate_compile_spec(spec, require_command=True)
    user_env_pairs = validate_user_env(spec.extra_env)
    owner = resolve_owner(spec.owner or None)
    hq_client = client if client is not None else HostQueueClient(registry=registry)
    rec = _resolve_target_machine(spec.host_alias, machine=machine, registry=registry)
    use_container = spec.use_container and rec.container is not None
    cwd = spec.cwd or "/tmp"
    command_str = (
        spec.command[0] if len(spec.command) == 1 else shlex.join(list(spec.command))
    )
    target = machine_to_target_spec(rec, use_container=use_container, cwd=cwd)

    # Step 1: Prepare gated job on remote subreaper_daemon.
    requested_id = f"lease_compile_{uuid.uuid4().hex[:12]}"
    prep_spec = SubreaperStartSpec(
        job_id=requested_id,
        command=command_str,
        cwd=cwd,
        yield_ms=yield_ms,
        timeout_ms=timeout_ms,
        extra_env=user_env_pairs,
        gated=True,
        description=description or f"compile-slots={spec.slots}",
    )
    job_id = require_prepared_job(subreaper.prepare(target, prep_spec), requested_id).job_id

    # Step 2: Acquire 0-NPU compile lease in 1 RTT (expected_epoch="auto").
    request = LeaseRequest(
        host_alias=rec.alias,
        owner=owner,
        mode="compile",
        requested_count=0,
        requested_devices=(),
        compile_slots=spec.slots,
        wait_s=spec.wait_s,
        estimated_duration_s=spec.estimated_duration_s,
        expected_epoch="auto",
        container_name=rec.container.name if use_container and rec.container else None,
    )
    receipt = hq_client.submit_acquire(request, machine=rec, timeout_s=timeout_s)
    if receipt.submission_state == "uncertain":
        raise HostQueueError(
            "compile_acquire_uncertain",
            f"Compile lease acquire outcome on {rec.alias} is uncertain; inspect remote HostQueue.",
            receipt.next.native_escape_cmd if receipt.next else "",
            exit_code=ExitCode.UNCERTAIN,
            details={"receipt": receipt.to_receipt_dict()},
        )
    if receipt.state != "active" or receipt.compile_budget is None:
        raise HostQueueError(
            "compile_budget_insufficient",
            (
                f"Compile lease {receipt.lease_id or '<unassigned>'} on {rec.alias} "
                f"entered state={receipt.state!r} (wait_s={spec.wait_s}); not killing remote job."
            ),
            "Wait for active compile slots to drain or request fewer --slots.",
            exit_code=ExitCode.RUNTIME_ERROR,
            details={"receipt": receipt.to_receipt_dict()},
        )

    # Step 3: Compute COMPILE_ENV_CLAMP from granted CompileBudget and merge user extra_env.
    compile_env, clamped_jobs = compute_compile_env_clamp(
        receipt.compile_budget, user_max_jobs=spec.user_max_jobs
    )
    merged_env: dict[str, str] = dict(user_env_pairs)
    merged_env.update(compile_env)

    start_spec = build_subreaper_start_spec(
        receipt,
        job_id=job_id,
        command=command_str,
        cwd=cwd,
        extra_env=merged_env,
        yield_ms=yield_ms,
        timeout_ms=timeout_ms,
        gated=True,
        host_state_dir=hq_client.host_state_dir,
        allow_external_busy=False,
        description=description or f"compile-slots={spec.slots}",
        payload=hq_client.payload,
    )
    assert start_spec.lease_attachment is not None
    attachment = start_spec.lease_attachment
    exit_hook = start_spec.exit_hooks[0]

    # Step 4: Release gate on remote subreaper_daemon; rollback compile slot on pre-start failure.
    try:
        subreaper.go(target, job_id, merged_env, attachment, start_spec.exit_hooks)
    except TimeoutError as exc:
        cont = project_continuation(
            error_code="subreaper_go_timeout",
            submission_state="uncertain",
            resources_released=None,
            host=rec.ssh_host,
            port=rec.ssh_port,
            user=rec.ssh_user,
            lease_id=receipt.lease_id,
            job_id=job_id,
            container_name=request.container_name,
            unreleased_leases=(receipt.lease_id,),
            host_state_dir=hq_client.host_state_dir,
            remediation=(
                f"subreaper_go timed out for compile job {job_id} ({exc}); inspect remote "
                f"job and lease {receipt.lease_id} before retrying."
            ),
        )
        raise HostQueueError(
            "subreaper_go_uncertain",
            cont.remediation,
            cont.native_escape_cmd,
            exit_code=ExitCode.UNCERTAIN,
            details={"continuation": cont},
        ) from exc
    except Exception:
        try:
            hq_client.release(
                rec,
                lease_id=receipt.lease_id,
                coordination_epoch=receipt.coordination_epoch,
                fence_token=receipt.fence_token,
                quiet=True,
            )
        except Exception as rollback_exc:
            record_coord_event(
                "rollback_incomplete",
                host_alias=rec.alias,
                error_code="compile_dispatch_rollback_failed",
                detail=f"Failed to release compile lease {receipt.lease_id} after subreaper_go error: {rollback_exc}",
            )
            record_degraded(
                "compile_dispatch_rollback_failed",
                f"host={rec.alias} lease_id={receipt.lease_id}: {rollback_exc}",
            )
        raise

    return CompileDispatchResult(
        job_id=job_id,
        lock_path=None,
        receipt=receipt,
        compile_env=compile_env,
        clamped_jobs=clamped_jobs,
        lease_attachment=attachment,
        exit_hook=exit_hook,
        start_spec=start_spec,
    )


def release_compile_lease(
    receipt: LeaseReceipt,
    *,
    client: HostQueueClient,
    machine: MachineRecord | None = None,
    quiet: bool = True,
    timeout_s: float = 20.0,
) -> LeaseReceipt:
    """Release an acquired or queued 0-NPU compile slot lease via HostQueueClient."""
    target: str | MachineRecord = machine if machine is not None else receipt.host_alias
    fence = receipt.fence_token if receipt.fence_token > 0 else None
    return client.release(
        target,
        lease_id=receipt.lease_id,
        coordination_epoch=receipt.coordination_epoch,
        fence_token=fence,
        quiet=quiet,
        timeout_s=timeout_s,
    )
