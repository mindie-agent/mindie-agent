# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Zero-ceremony lease target resolution, in-process `managed_lease()`, and `lease run`.

[Invariants]
- Acyclic `coord` layer: imports `coord.{api, host_queue_client, lease_index, machines}` one-way.
- Zero background heartbeat daemon: uses an in-process `threading.Event` heartbeat thread.
- RT-22 strict shutdown ordering: ALWAYS executes `stop_event.set(); hb_thread.join(timeout=2.0)`
  strictly BEFORE `client.release()` on `__exit__`, `SIGINT`, or `SIGTERM`.
- Release failure honesty: on network/transport drop during release, performs 1 bounded read-only
  `status()` check; if still unconfirmed, raises `ManagedLeaseReleaseError` with
  `outcome=OutcomeState.UNKNOWN`, `exit_code=ExitCode.UNCERTAIN (11)`, `allow_blind_resubmit=False`.
- Zero direct `subprocess.*` imports; local execution routes through `core.api.run_owned()`.
[Timeouts & Locks] Heartbeat thread join bounded to 2.0s; status reconcile bounded to 10.0s.
[Side-Effect Policy] Acquires/renews/releases HostQueue leases and updates local `leases_index.json`.
"""

from __future__ import annotations

import contextlib
import json
import math
import shlex
import signal
import threading
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, Protocol

from mindie_agent.coord.api import (
    DEFAULT_HEARTBEAT_INTERVAL_S,
    DEFAULT_HEARTBEAT_TTL_S,
    DEFAULT_HOST_STATE_DIR,
    STOP_DRAIN_S,
    STOP_GRACE_S,
    LeaseReceipt,
    LeaseRequest,
    MachineRecord,
)
from mindie_agent.coord.container_provision import CommandRunner, inspect_container
from mindie_agent.coord.host_queue_client import (
    HostQueueClient,
    HostQueueError,
    SubreaperBridge,
    build_subreaper_start_spec,
    require_prepared_job,
)
from mindie_agent.coord.identity import resolve_owner
from mindie_agent.coord.lease_index import (
    LeaseIndexEntry,
    list_lease_entries,
    lookup_lease_entry,
)
from mindie_agent.coord.machines import (
    MachinesRegistry,
    _validate_alias,
    load_machines,
    machine_to_target_spec,
)
from mindie_agent.core.api import (
    Deadline,
    EffectState,
    ExitCode,
    MindieCoreError,
    OutcomeState,
    ProcessSpec,
    SubmissionState,
    record_degraded,
    run_owned,
)
from mindie_agent.remote.api import (
    SUBREAPER_EXIT_HOOK_TIMEOUT_MS,
    LeaseAttachment,
    RemoteError,
    RemoteJobState,
    SubreaperExitHook,
    SubreaperStartSpec,
    TargetSpec,
)
from mindie_agent.remote.target import is_valid_container_id_64, with_ssh_route

__all__ = (
    "ManagedLeaseReleaseError",
    "ManagedRunResult",
    "RemoteManagedJobBridge",
    "ResolvedLeaseTarget",
    "is_local_target",
    "managed_lease",
    "resolve_lease_target",
    "run_with_managed_lease",
)

_TERMINAL_REMOTE_STATES: frozenset[str] = frozenset({"completed", "failed", "killed"})
_LOCAL_SSH_HOSTS: frozenset[str] = frozenset({"local", "localhost", "127.0.0.1", "::1"})


def is_local_target(machine: MachineRecord) -> bool:
    """Return True strictly for non-containerized loopback/local machine entries."""
    if machine.ssh_host.strip().lower() not in _LOCAL_SSH_HOSTS or machine.container is not None:
        return False
    destination, jump, command = with_ssh_route(machine_to_target_spec(machine)).route_key
    return destination.lower() in _LOCAL_SSH_HOSTS and jump is None and command is None


def _resolve_leased_job_dispatch(
    rec: MachineRecord,
    *,
    cwd: str | None,
    use_container: bool = True,
    container_override: str | None = None,
    runner: CommandRunner | None = None,
) -> tuple[TargetSpec, str, str | None, str | None, str | None]:
    """Keep HostQueue gate & lease anchor on the host; dispatch Docker workloads into the container."""
    if container_override is not None:
        if not use_container:
            raise HostQueueError(
                "conflicting_target_scope",
                "Cannot combine bare-host execution (--host-only) with an explicit container target.",
                "Pass either `--host-only` / `<alias>-host` or `--container <name>` / `<alias>/<container>`.",
                exit_code=ExitCode.USAGE_ERROR,
            )
        target_cname = container_override.strip()
        if not target_cname or "/" in target_cname or ":" in target_cname or "\x00" in target_cname:
            raise HostQueueError(
                "invalid_container_override",
                f"Invalid container target {container_override!r}.",
                exit_code=ExitCode.USAGE_ERROR,
            )
        pinned_id = (
            (rec.container.container_id or "").lower()
            if (rec.container is not None and rec.container.mode == "docker_exec" and rec.container.name == target_cname)
            else ""
        )
        if not is_valid_container_id_64(pinned_id):
            observed = inspect_container(rec, container_name=target_cname, runner=runner)
            if (
                not observed.running
                or not is_valid_container_id_64(observed.container_id)
                or (pinned_id and not observed.container_id.startswith(pinned_id))
            ):
                raise HostQueueError(
                    "container_not_pinned",
                    f"Cannot verify a running container {target_cname!r} on {rec.alias}",
                )
            pinned_id = observed.container_id
        host_tspec = machine_to_target_spec(rec, use_container=False, cwd=None)
        return (host_tspec, "/tmp", target_cname, pinned_id, cwd)

    if use_container and rec.container is not None and rec.container.mode == "docker_exec":
        pinned_id = (rec.container.container_id or "").lower()
        if not is_valid_container_id_64(pinned_id):
            observed = inspect_container(rec, runner=runner)
            if (not observed.running or not is_valid_container_id_64(observed.container_id)
                or (pinned_id and not observed.container_id.startswith(pinned_id))
            ):
                raise HostQueueError(
                    "container_not_pinned", f"Cannot verify a running container matching the binding on {rec.alias}",
                )
            pinned_id = observed.container_id
        host_tspec = machine_to_target_spec(rec, use_container=False, cwd=None)
        return (
            host_tspec,
            "/tmp",
            rec.container.name,
            pinned_id,
            cwd,
        )
    tspec = machine_to_target_spec(rec, use_container=use_container, cwd=cwd)
    return (tspec, cwd or tspec.cwd or "/tmp", None, None, None)


@dataclass(frozen=True, slots=True)
class ManagedJobObservation:
    job_id: str
    state: str
    exit_code: int | None
    drained_clean: bool | None
    exit_hooks_receipt: Mapping[str, Any] | None
    stdout: str = ""
    stderr: str = ""

    @classmethod
    def from_wire(cls, response: Mapping[str, Any]) -> ManagedJobObservation:
        rc = response.get("exit_code")
        drained = response.get("drained_clean")
        hooks = response.get("exit_hooks_receipt")
        return cls(
            job_id=str(response.get("job_id") or ""), state=str(response.get("state") or "unknown"),
            exit_code=rc if type(rc) is int else None,
            drained_clean=drained if type(drained) is bool else None,
            exit_hooks_receipt=hooks if isinstance(hooks, Mapping) else None,
        )


class ManagedJobBridge(SubreaperBridge, Protocol):
    def wait_with_receipt(
        self, target: TargetSpec, job_id: str, *, timeout_s: float,
    ) -> ManagedJobObservation: ...

    def observe(self, target: TargetSpec, job_id: str) -> ManagedJobObservation: ...

    def stop(self, target: TargetSpec, job_id: str) -> RemoteJobState: ...


class RemoteManagedJobBridge:
    """Default remote managed-job bridge backed by `mindie_agent.remote.ops_exec`."""

    def prepare(self, target: TargetSpec, spec: SubreaperStartSpec) -> RemoteJobState:
        from mindie_agent.remote.ops_exec import prepare_gated_job

        return prepare_gated_job(target, spec)

    def go(
        self,
        target: TargetSpec,
        job_id: str,
        env_inject: Mapping[str, str] | Sequence[tuple[str, str]],
        lease_attachment: LeaseAttachment,
        exit_hooks: tuple[SubreaperExitHook, ...],
    ) -> None:
        from mindie_agent.remote.ops_exec import go_gated_job

        pairs = (
            tuple((str(k), str(v)) for k, v in env_inject.items())
            if isinstance(env_inject, Mapping)
            else tuple((str(k), str(v)) for k, v in env_inject)
        )
        job = go_gated_job(
            target,
            job_id,
            extra_env=pairs,
            lease_attachment=lease_attachment,
            exit_hooks=exit_hooks,
        )

        if job.job_id != job_id or job.state not in _TERMINAL_REMOTE_STATES | {"running"}:
            raise RemoteError(
                "invalid_dispatched_job_receipt", f"Remote dispatch did not confirm job {job_id}",
                submission_state=SubmissionState.UNCERTAIN,
            )

    def _observe_wire(
        self, target: TargetSpec, op: str, params: dict[str, Any], deadline: Deadline,
    ) -> dict[str, Any]:
        from mindie_agent.remote.ops_exec import _call_subreaper
        from mindie_agent.remote.ssh_pool import get_rpc_pool, read_only

        with read_only():
            result = _call_subreaper(get_rpc_pool(), target, op, params, lane_control=True, deadline=deadline)
        if not result.ok:
            raise HostQueueError(
                result.error_code or "remote_job_observation_failed",
                result.error_message or f"Failed to observe {params['job_id']}",
            )
        return result.result

    def observe(self, target: TargetSpec, job_id: str) -> ManagedJobObservation:
        response = self._observe_wire(
            target, "status", {"job_id": job_id}, Deadline.from_timeout(8.0, cleanup_grace_s=0.0),
        )
        return ManagedJobObservation.from_wire(response.get("job") or response)

    def wait_with_receipt(
        self, target: TargetSpec, job_id: str, *, timeout_s: float,
    ) -> ManagedJobObservation:
        """Read both output streams through EOF and retain the daemon's explicit evidence."""
        deadline = Deadline.from_timeout(timeout_s, cleanup_grace_s=0.0)
        stdout_cursor = stderr_cursor = 0
        stdout_parts: list[str] = []
        stderr_parts: list[str] = []
        while not deadline.is_expired():
            wait_ms = min(5000, max(1, int(deadline.remaining_s() * 1000)))
            response = self._observe_wire(target, "wait_event", {
                "job_id": job_id, "cursor": stdout_cursor, "stderr_cursor": stderr_cursor,
                "wait_ms": wait_ms, "full": False,
            }, deadline)
            if response.get("job_id") != job_id:
                return ManagedJobObservation.from_wire(response)
            stdout_parts.append(str(response.get("stdout") or ""))
            stderr_parts.append(str(response.get("stderr") or ""))
            stdout_cursor = int(response.get("cursor", stdout_cursor))
            stderr_cursor = int(response.get("stderr_cursor", stderr_cursor))
            if response.get("state") in _TERMINAL_REMOTE_STATES and response.get("eof") is True:
                return replace(
                    ManagedJobObservation.from_wire(response),
                    stdout="".join(stdout_parts), stderr="".join(stderr_parts),
                )
        raise TimeoutError(f"Remote job {job_id} timed out after {timeout_s:.1f}s")

    def stop(self, target: TargetSpec, job_id: str) -> RemoteJobState:
        from mindie_agent.remote.ops_exec import stop_remote_job

        return stop_remote_job(
            target,
            job_id,
            grace_ms=STOP_GRACE_S * 1000,
            drain_ms=STOP_DRAIN_S * 1000,
        )


class ManagedLeaseReleaseError(MindieCoreError):
    """Raised when managed_lease release fails and read-only status cannot confirm release."""

    def __init__(
        self,
        lease_id: str,
        host_alias: str,
        original_error: str,
        *,
        outcome: OutcomeState = OutcomeState.UNKNOWN,
        exit_code: ExitCode = ExitCode.UNCERTAIN,
        allow_blind_resubmit: bool = False,
        receipt: LeaseReceipt | None = None,
        job_id: str | None = None,
        observation: ManagedJobObservation | None = None,
        release_receipt: LeaseReceipt | None = None,
    ) -> None:
        super().__init__(
            f"Release of lease {lease_id!r} on {host_alias!r} could not be confirmed: {original_error}",
            error_code="LEASE_RELEASE_UNCERTAIN",
            remediation=(
                f"Run `mindie-agent lease status {lease_id}` before resubmitting "
                "or manually releasing the lease."
            ),
            reportable=False,
            exit_code=exit_code,
            effect_state=EffectState.UNKNOWN,
            retryable=False,
        )
        self.lease_id = lease_id
        self.host_alias = host_alias
        self.original_error = original_error
        self.outcome = outcome
        self.allow_blind_resubmit = allow_blind_resubmit
        self.receipt = receipt
        self.job_id = job_id
        self.observation = observation
        self.release_receipt = release_receipt

    def evidence(self) -> dict[str, object]:
        return {
            "lease_id": self.lease_id,
            "receipt": self.receipt.to_receipt_dict() if self.receipt else None,
            "job_id": self.job_id,
            "released": False,
            "job_state": self.observation.state if self.observation else None,
            "workload_exit_code": self.observation.exit_code if self.observation else None,
            "drained_clean": self.observation.drained_clean if self.observation else None,
            "exit_hooks_receipt": self.observation.exit_hooks_receipt if self.observation else None,
            "release_receipt": self.release_receipt.to_receipt_dict() if self.release_receipt else None,
            "allow_blind_resubmit": self.allow_blind_resubmit,
            "original_error": self.original_error,
        }


@dataclass(frozen=True, slots=True)
class ResolvedLeaseTarget:
    """Resolved `(host_alias, lease_id, coordination_epoch, fence_token, host_state_dir)` tuple."""

    lease_id: str
    host_alias: str
    coordination_epoch: str | None
    fence_token: int | None
    host_state_dir: str
    resolution_tier: str  # "explicit" | "local_index" | "single_host_default" | "fleet_scan"


@dataclass(frozen=True, slots=True)
class ManagedRunResult:
    """Structured result from `run_with_managed_lease()` (`lease run`)."""

    ok: bool
    exit_code: int
    lease: LeaseReceipt
    background: bool
    released: bool
    stdout: str = ""
    stderr: str = ""
    job_id: str | None = None
    receipt_warning: str | None = None
    drained_clean: bool | None = None
    exit_hooks_receipt: Mapping[str, Any] | None = None
    release_receipt: LeaseReceipt | None = None


def resolve_lease_target(
    lease_id: str,
    *,
    host_alias: str | None = None,
    coordination_epoch: str | None = None,
    fence_token: int | None = None,
    host_state_dir: str | None = None,
    client: HostQueueClient | None = None,
    registry: MachinesRegistry | None = None,
    data_home: Path | None = None,
    scan_timeout_s: float = 8.0,
    purpose: Literal["status", "heartbeat", "release", "reclaim"] = "status",
) -> ResolvedLeaseTarget:
    """Resolve an exact queue target from validated explicit, indexed, or live evidence."""
    def valid_epoch(value: object) -> bool:
        return (isinstance(value, str) and bool(value) and value != "auto"
                and value.isprintable() and not any(char.isspace() for char in value))

    if host_alias is not None:
        host_alias = _validate_alias(host_alias)
    if not lease_id or lease_id.strip() != lease_id or not lease_id.isprintable():
        raise HostQueueError("lease_target_invalid", "A nonempty lease ID is required")
    if coordination_epoch is not None and not valid_epoch(coordination_epoch):
        raise HostQueueError("lease_target_invalid", "An explicit epoch must be an observed queue epoch")
    if fence_token is not None and (type(fence_token) is not int or fence_token <= 0):
        raise HostQueueError("lease_target_invalid", "An explicit fence token must be a positive integer")
    if host_state_dir is not None and (
        not host_state_dir.startswith("/") or ".." in host_state_dir.split("/") or not host_state_dir.isprintable()
    ):
        raise HostQueueError("lease_target_invalid", "The host state directory must be an absolute remote path")

    if host_alias and host_state_dir and coordination_epoch and (fence_token or purpose == "reclaim"):
        return ResolvedLeaseTarget(
            lease_id, host_alias, coordination_epoch, fence_token, host_state_dir, "explicit"
        )

    indexed = lookup_lease_entry(lease_id, data_home=data_home)
    reg = registry if registry is not None else load_machines()
    default_dir = host_state_dir or (client.host_state_dir if client is not None else DEFAULT_HOST_STATE_DIR)

    def client_for_dir(target_dir: str) -> HostQueueClient:
        if client is None:
            return HostQueueClient(registry=reg, host_state_dir=target_dir, data_home=data_home)
        if client.host_state_dir == target_dir:
            return client
        if type(client) is not HostQueueClient:
            raise HostQueueError(
                "lease_meta_refresh_failed", f"The supplied client cannot query queue {target_dir!r}"
            )
        return HostQueueClient(
            registry=reg,
            transport=client._transport,
            host_state_dir=target_dir,
            shared_group=client._shared_group,
            data_home=data_home if data_home is not None else client._data_home,
        )

    def query_host(
        alias: str, target_dir: str, timeout_s: float, tier: str,
        *,
        expected_epoch: str | None = coordination_epoch,
    ) -> ResolvedLeaseTarget | None:
        def failed(message: str) -> HostQueueError:
            return HostQueueError("lease_meta_refresh_failed", f"{alias}: {message}")

        try:
            status = client_for_dir(target_dir).status(alias, lease_id=lease_id, timeout_s=timeout_s)
        except TimeoutError as exc:
            raise failed("HostQueue status timed out") from exc
        except (MindieCoreError, OSError, ValueError) as exc:
            raise failed(str(exc)) from exc
        if not isinstance(status, Mapping) or status.get("ok") is not True:
            raise failed("HostQueue status failed or returned no successful observation")
        leases = status.get("leases")
        if not isinstance(leases, list) or len(leases) > 1:
            raise failed("HostQueue status returned a malformed lease list")
        epoch = status.get("coordination_epoch")
        if not valid_epoch(epoch) and not (
            not leases and status.get("initialized") is False and epoch is None
        ):
            raise failed("HostQueue status omitted a valid coordination epoch")
        if not leases:
            return None
        item = leases[0]
        if not isinstance(item, Mapping) or item.get("lease_id") != lease_id:
            raise failed("HostQueue status returned a different or malformed lease")
        if expected_epoch is not None and expected_epoch != epoch:
            raise failed("Live coordination epoch differs from the expected epoch")

        state = item.get("state")
        fence = item.get("fence_token")
        if state not in ("queued", "active", "orphaned_busy", "released", "expired"):
            raise failed("HostQueue status returned an invalid lease state")
        if type(fence) is not int or fence < 0 or (state == "queued" and fence != 0):
            raise failed("HostQueue status returned an invalid fence token")
        if state in ("active", "orphaned_busy") and fence == 0:
            raise failed("HostQueue status omitted the live fence token")
        if fence_token is not None and fence != fence_token:
            raise failed("Live fence differs from the supplied fence token")
        if purpose == "heartbeat" and state != "active":
            raise failed("Lease is not active")
        return ResolvedLeaseTarget(lease_id, alias, epoch, fence or None, target_dir, tier)

    def not_found() -> HostQueueError:
        return HostQueueError(
            "lease_not_found",
            f"Lease {lease_id!r} was absent from the queried HostQueues.",
            "Check the lease ID or supply the exact host and host-state directory.",
            exit_code=ExitCode.USAGE_ERROR,
        )

    if indexed is not None and (host_alias is None or host_alias == indexed.host_alias) and (
        host_state_dir is None or host_state_dir == indexed.host_state_dir
    ):
        alias = indexed.host_alias
        directory = indexed.host_state_dir
        same_epoch = coordination_epoch is None or coordination_epoch == indexed.coordination_epoch
        same_fence = fence_token is None or fence_token == indexed.fence_token
        if same_epoch and same_fence and (indexed.fence_token > 0 or purpose == "reclaim"):
            return ResolvedLeaseTarget(
                lease_id, alias, indexed.coordination_epoch, indexed.fence_token or None,
                directory, "local_index",
            )
        hit = query_host(
            alias, directory, min(scan_timeout_s, 10.0), "local_index",
            expected_epoch=coordination_epoch or indexed.coordination_epoch,
        )
        if hit is None:
            raise not_found()
        return hit

    if host_alias is not None:
        hit = query_host(host_alias, default_dir, min(scan_timeout_s, 10.0), "explicit")
        if hit is None:
            raise not_found()
        return hit

    aliases = (indexed.host_alias,) if indexed is not None else reg.aliases()
    if len(aliases) == 1:
        hit = query_host(aliases[0], default_dir, min(scan_timeout_s, 10.0), "single_host_default")
        if hit is None:
            raise not_found()
        return hit

    deadline = Deadline.from_timeout(max(1.0, scan_timeout_s), cleanup_grace_s=0.0)
    errors: list[str] = []
    misses = 0
    for alias in aliases:
        remaining = deadline.remaining_s()
        if remaining <= 0.0:
            errors.append("scan deadline exceeded")
            break
        try:
            hit = query_host(alias, default_dir, min(remaining, 4.0), "fleet_scan")
        except HostQueueError as exc:
            errors.append(str(exc))
            continue
        if hit is not None:
            return hit
        misses += 1
    if aliases and misses == len(aliases):
        raise not_found()
    raise HostQueueError(
        "lease_scan_incomplete",
        f"Unable to establish whether lease {lease_id!r} exists "
        f"({misses}/{len(aliases)} authoritative misses): {'; '.join(errors) or 'no registered hosts'}.",
        "Check failed hosts or provide the exact target and fencing metadata.",
        details={"successful_misses": misses, "host_errors": errors},
    )


def _release_confirmed(
    client: HostQueueClient, target: str | MachineRecord, receipt: LeaseReceipt,
) -> LeaseReceipt:
    try:
        release = client.release(
            target, lease_id=receipt.lease_id, coordination_epoch=receipt.coordination_epoch,
            fence_token=receipt.fence_token, quiet=True,
        )
    except (TimeoutError, OSError, MindieCoreError, RemoteError) as exc:
        record_degraded("lease_release_ack_unavailable", f"lease_id={receipt.lease_id}: {exc}")
        try:
            release = client.observe_lease(
                target, lease_id=receipt.lease_id, coordination_epoch=receipt.coordination_epoch,
                fence_token=receipt.fence_token,
            )
        except (TimeoutError, OSError, MindieCoreError, RemoteError) as observation_error:
            raise ManagedLeaseReleaseError(
                receipt.lease_id, receipt.host_alias, f"{exc}; queue observation: {observation_error}",
                receipt=receipt,
            ) from observation_error
        release = client.record_observed_disposition(release)
    if not release.resources_released:
        raise ManagedLeaseReleaseError(
            receipt.lease_id, receipt.host_alias, f"Queue returned {release.state}",
            receipt=receipt, release_receipt=release,
        )
    return release


def _confirm_job_cleanup(
    observation: ManagedJobObservation, job_id: str, client: HostQueueClient,
    machine: MachineRecord, receipt: LeaseReceipt,
) -> LeaseReceipt:
    def uncertain(reason: str, release: LeaseReceipt | None = None) -> ManagedLeaseReleaseError:
        return ManagedLeaseReleaseError(
            receipt.lease_id, receipt.host_alias, reason, receipt=receipt, job_id=job_id,
            observation=observation, release_receipt=release,
        )

    if (
        observation.job_id != job_id or observation.state not in _TERMINAL_REMOTE_STATES
        or observation.exit_code is None or observation.drained_clean is not True
    ):
        raise uncertain("The remote job has no matching terminal exit and clean drain receipt")
    hooks = observation.exit_hooks_receipt
    if not hooks or hooks.get("job_id") != job_id or hooks.get("drained_clean") is not True:
        raise uncertain("The remote job has no matching exit hook receipt")
    entries = hooks.get("hooks")
    if not isinstance(entries, list):
        raise uncertain("The remote job has a malformed exit hook receipt")
    expected = [
        hook for hook in entries if isinstance(hook, Mapping)
        and hook.get("hook_id") == f"lease-release-{receipt.lease_id}"
        and hook.get("kind") == "hostqueue_release"
    ]
    if len(expected) != 1 or expected[0].get("status") not in ("ok", "already_released"):
        raise uncertain("The expected HostQueue release hook did not confirm success")
    detail = expected[0].get("detail")
    try:
        if detail is not None:
            ack = json.loads(detail)
            if not isinstance(ack, Mapping) or ack.get("ok") is not True:
                raise ValueError("Invalid HostQueue release hook acknowledgement")
            lease = ack.get("lease")
            if lease is None:
                rows = ack.get("leases")
                lease = rows[0] if isinstance(rows, list) and len(rows) == 1 else None
            if (ack.get("host_state_dir", client.host_state_dir) != client.host_state_dir
                or ack.get("coordination_epoch") != receipt.coordination_epoch
                or not isinstance(lease, Mapping) or lease.get("lease_id") != receipt.lease_id
                or type(lease.get("fence_token")) is not int or lease["fence_token"] != receipt.fence_token
                or lease.get("state") not in ("released", "expired")
            ):
                raise ValueError("Release hook acknowledgement does not match the queue generation")
        release = client.observe_lease(
            machine, lease_id=receipt.lease_id, coordination_epoch=receipt.coordination_epoch,
            fence_token=receipt.fence_token,
        )
    except (TimeoutError, OSError, MindieCoreError, RemoteError, TypeError, ValueError) as exc:
        raise uncertain(str(exc)) from exc
    release = client.record_observed_disposition(release)
    if not release.resources_released or release.owner != receipt.owner:
        raise uncertain(f"HostQueue reported {release.state} instead of a matching terminal disposition", release)
    return release


def _require_active_lease(client: HostQueueClient, target: str | MachineRecord, receipt: LeaseReceipt) -> None:
    if receipt.submission_state == "uncertain":
        raise HostQueueError(
            "lease_acquire_uncertain", f"Acquisition on {receipt.host_alias} could not be confirmed",
            exit_code=ExitCode.UNCERTAIN, details={
                "receipt": receipt.to_receipt_dict(), "submission_state": "uncertain",
                "allow_blind_resubmit": False,
            },
        )
    if receipt.state == "active" and receipt.lease_id:
        return
    if receipt.state == "queued" and receipt.lease_id:
        client.release(
            target,
            lease_id=receipt.lease_id,
            coordination_epoch=receipt.coordination_epoch,
        )
    raise HostQueueError(
        "lease_not_active",
        f"Lease acquisition on {receipt.host_alias!r} did not become active (state={receipt.state!r}).",
        "Retry with `--wait <seconds>` or inspect `mindie-agent lease status`.",
    )


@contextmanager
def managed_lease(
    target_alias: str | MachineRecord,
    *,
    count: int = 1,
    devices: Sequence[int] = (),
    per_die_hbm_mb: int = 0,
    service_port_count: int = 0,
    requested_ports: Sequence[int] = (),
    shared: bool = False,
    heartbeat_ttl_s: float = DEFAULT_HEARTBEAT_TTL_S,
    heartbeat_interval_s: float = DEFAULT_HEARTBEAT_INTERVAL_S,
    wait_s: float = 0.0,
    owner: str | None = None,
    client: HostQueueClient | None = None,
    registry: MachinesRegistry | None = None,
    host_state_dir: str | None = None,
    data_home: Path | None = None,
    _on_heartbeat_stopped: Callable[[], None] | None = None,
    _on_release: Callable[[LeaseReceipt], None] | None = None,
) -> Iterator[LeaseReceipt]:
    """Acquire lease with in-process `threading.Event` heartbeat and RT-22 safe release ordering."""
    hq = (
        client
        if client is not None
        else HostQueueClient(registry=registry, host_state_dir=host_state_dir, data_home=data_home)
    )
    alias_str = target_alias.alias if isinstance(target_alias, MachineRecord) else str(target_alias)
    req = LeaseRequest(
        host_alias=alias_str,
        owner=resolve_owner(owner),
        mode="shared" if shared else "exclusive",
        requested_count=0 if devices else max(1, int(count)),
        requested_devices=tuple(int(d) for d in devices),
        per_die_hbm_mb=max(0, int(per_die_hbm_mb)),
        service_port_count=max(0, int(service_port_count)),
        requested_ports=tuple(int(p) for p in requested_ports),
        heartbeat_ttl_s=float(heartbeat_ttl_s),
        wait_s=max(0.0, float(wait_s)),
        allow_queue=float(wait_s) > 0.0,
    )
    receipt = hq.submit_acquire(
        req,
        machine=target_alias if isinstance(target_alias, MachineRecord) else None,
    )
    _require_active_lease(hq, target_alias, receipt)

    stop_event = threading.Event()
    interval = max(0.02, float(heartbeat_interval_s))

    def _heartbeat_loop() -> None:
        while not stop_event.wait(timeout=interval):
            try:
                hq.heartbeat(
                    target_alias,
                    lease_id=receipt.lease_id,
                    coordination_epoch=receipt.coordination_epoch,
                    fence_token=receipt.fence_token,
                    timeout_s=min(15.0, max(2.0, interval)),
                )
            except TimeoutError as exc:
                record_degraded("lease_heartbeat_timeout", f"lease_id={receipt.lease_id}: {exc}")
            except (OSError, MindieCoreError, RemoteError) as exc:
                record_degraded("lease_heartbeat_failed", f"lease_id={receipt.lease_id}: {exc}")

    hb_thread = threading.Thread(
        target=_heartbeat_loop,
        name=f"mindie-lease-hb-{receipt.lease_id[:8]}",
        daemon=True,
    )
    hb_thread.start()

    in_main_thread = threading.current_thread() is threading.main_thread()
    prev_sigint: Any = None
    prev_sigterm: Any = None
    if in_main_thread:
        def _handle_sig(signum: int, _frame: Any) -> None:
            stop_event.set()
            raise KeyboardInterrupt(f"Received signal {signum}")

        with contextlib.suppress(OSError, ValueError):
            prev_sigint = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, _handle_sig)
        sigterm = getattr(signal, "SIGTERM", None)
        if sigterm is not None:
            with contextlib.suppress(OSError, ValueError):
                prev_sigterm = signal.getsignal(sigterm)
                signal.signal(sigterm, _handle_sig)

    try:
        yield receipt
    finally:
        if in_main_thread:
            if prev_sigint is not None:
                with contextlib.suppress(OSError, ValueError):
                    signal.signal(signal.SIGINT, prev_sigint)
            sigterm = getattr(signal, "SIGTERM", None)
            if sigterm is not None and prev_sigterm is not None:
                with contextlib.suppress(OSError, ValueError):
                    signal.signal(sigterm, prev_sigterm)

        # RT-22: stop & join heartbeat thread STRICTLY BEFORE calling client.release()!
        stop_event.set()
        hb_thread.join(timeout=2.0)
        if _on_heartbeat_stopped is not None:
            _on_heartbeat_stopped()

        release = _release_confirmed(hq, target_alias, receipt)
        if _on_release is not None:
            _on_release(release)


def _read_adopted_lease(
    lease_id: str, machine: MachineRecord, client: HostQueueClient,
    registry: MachinesRegistry | None, data_home: Path | None, owner: str,
    *, expected_container: str | None = None,
) -> LeaseReceipt:
    indexed = lookup_lease_entry(lease_id, data_home=data_home)
    if indexed is not None and (indexed.host_alias, indexed.host_state_dir) != (machine.alias, client.host_state_dir):
        raise HostQueueError("lease_adoption_invalid", f"Lease {lease_id} is indexed on a different queue")
    target = resolve_lease_target(
        lease_id, host_alias=machine.alias, registry=registry, client=client, data_home=data_home,
    )
    if target.host_state_dir != client.host_state_dir or not target.coordination_epoch or not target.fence_token:
        raise HostQueueError("lease_adoption_invalid", f"Lease {lease_id} has no matching fenced queue on {machine.alias}")
    receipt = client.observe_lease(
        machine, lease_id=lease_id, coordination_epoch=target.coordination_epoch, fence_token=target.fence_token,
        require_unelapsed=True,
    )
    if (
        receipt.state != "active" or receipt.mode not in ("exclusive", "shared") or receipt.owner != owner
        or not receipt.allowed_phy_ids
        or (indexed is not None and indexed.npu_ids and indexed.npu_ids != receipt.allowed_phy_ids)
        or (receipt.container is not None and (expected_container is None or receipt.container != expected_container))
    ):
        raise HostQueueError(
            "lease_adoption_invalid", f"Lease {lease_id} is not an eligible NPU allocation for {owner!r} on {machine.alias}",
        )
    return receipt


def _reject_remote_dispatch(error: RemoteError) -> HostQueueError:
    return HostQueueError(error.code, str(error), details=error.details)


def _dispatch_uncertain(
    receipt: LeaseReceipt, job_id: str, error: BaseException,
) -> ManagedLeaseReleaseError:
    return ManagedLeaseReleaseError(
        receipt.lease_id, receipt.host_alias, str(error) or type(error).__name__, receipt=receipt, job_id=job_id,
    )


def run_with_managed_lease(
    target_alias: str | MachineRecord,
    command_argv: Sequence[str],
    *,
    lease_id: str | None = None,
    count: int = 1,
    devices: Sequence[int] = (),
    per_die_hbm_mb: int = 0,
    service_port_count: int = 0,
    requested_ports: Sequence[int] = (),
    shared: bool = False,
    background: bool = False,
    cwd: str | None = None,
    wait_s: float = 0.0,
    timeout_s: float = 3600.0,
    heartbeat_ttl_s: float = DEFAULT_HEARTBEAT_TTL_S,
    heartbeat_interval_s: float = DEFAULT_HEARTBEAT_INTERVAL_S,
    owner: str | None = None,
    client: HostQueueClient | None = None,
    registry: MachinesRegistry | None = None,
    subreaper_bridge: ManagedJobBridge | None = None,
    host_state_dir: str | None = None,
    data_home: Path | None = None,
    use_container: bool = True,
    container_override: str | None = None,
) -> ManagedRunResult:
    """Execute `command_argv` under a managed NPU lease (remote managed job for SSH hosts, local for loopback)."""
    if any(not math.isfinite(seconds) or seconds <= 0 for seconds in (timeout_s, heartbeat_interval_s, heartbeat_ttl_s)):
        raise ValueError("Lease timing controls must be finite and positive")
    if not command_argv:
        raise HostQueueError(
            "empty_command",
            "`lease run` requires a command after `--`.",
            "Example: `mindie-agent lease run a3-0 --count 1 -- python3 train.py`.",
            exit_code=ExitCode.USAGE_ERROR,
        )
    hq = (
        client
        if client is not None
        else HostQueueClient(registry=registry, host_state_dir=host_state_dir, data_home=data_home)
    )
    alias_str = target_alias.alias if isinstance(target_alias, MachineRecord) else str(target_alias)
    rec = target_alias if isinstance(target_alias, MachineRecord) else hq.resolve_machine(alias_str)

    if not background and lease_id is None and container_override is None and is_local_target(rec):
        release_receipts: list[LeaseReceipt] = []
        with managed_lease(
            rec,
            count=count,
            devices=devices,
            per_die_hbm_mb=per_die_hbm_mb,
            service_port_count=service_port_count,
            requested_ports=requested_ports,
            shared=shared,
            heartbeat_ttl_s=heartbeat_ttl_s,
            heartbeat_interval_s=heartbeat_interval_s,
            wait_s=wait_s,
            owner=owner,
            client=hq,
            registry=registry,
            host_state_dir=host_state_dir,
            data_home=data_home,
            _on_release=release_receipts.append,
        ) as lease_rcpt:
            env_list: list[tuple[str, str]] = [
                ("ASCEND_RT_VISIBLE_DEVICES", lease_rcpt.ascend_rt_visible_devices),
                ("MINDIE_LEASE_ID", lease_rcpt.lease_id),
                ("MINDIE_FENCE_TOKEN", str(lease_rcpt.fence_token)),
                ("MINDIE_COORDINATION_EPOCH", lease_rcpt.coordination_epoch),
            ]
            if lease_rcpt.service_ports:
                env_list.append(("MINDIE_SERVICE_PORT", str(lease_rcpt.service_ports[0])))
                env_list.append(("MINDIE_SERVICE_PORTS", ",".join(str(p) for p in lease_rcpt.service_ports)))
            env_overrides = tuple(env_list)
            outcome = run_owned(
                ProcessSpec(
                    argv=tuple(command_argv),
                    deadline=Deadline.from_timeout(timeout_s),
                    cwd=Path(cwd) if cwd else None,
                    env_overrides=env_overrides,
                    max_capture_bytes=2 * 1024 * 1024,
                )
            )
            exit_code = outcome.exit_code if outcome.exit_code is not None else int(ExitCode.RUNTIME_ERROR)
            stdout_s = outcome.stdout.decode("utf-8", errors="replace")
            stderr_s = outcome.stderr.decode("utf-8", errors="replace")

        return ManagedRunResult(
            ok=(outcome.outcome is OutcomeState.SUCCEEDED and exit_code == 0),
            exit_code=exit_code,
            lease=lease_rcpt,
            background=False,
            released=True,
            stdout=stdout_s,
            stderr=stderr_s,
            receipt_warning=lease_rcpt.receipt_warning or hq.last_index_warning,
            release_receipt=release_receipts[0],
        )

    tspec, host_cwd, c_name, c_id, c_cwd = _resolve_leased_job_dispatch(
        rec, cwd=cwd, use_container=use_container, container_override=container_override,
    )
    bridge = subreaper_bridge or RemoteManagedJobBridge()
    resolved_owner = resolve_owner(owner)
    if lease_id is None:
        wait_clean = max(0.0, float(wait_s))
        receipt = hq.submit_acquire(LeaseRequest(
            host_alias=rec.alias, owner=resolved_owner, mode="shared" if shared else "exclusive",
            requested_count=0 if devices else count, requested_devices=tuple(devices),
            per_die_hbm_mb=per_die_hbm_mb,
            service_port_count=max(0, int(service_port_count)),
            requested_ports=tuple(int(p) for p in requested_ports),
            heartbeat_ttl_s=heartbeat_ttl_s,
            wait_s=wait_clean, allow_queue=wait_clean > 0.0, container_name=c_name,
        ), machine=rec)
        _require_active_lease(hq, rec, receipt)
    else:
        receipt = _read_adopted_lease(
            lease_id, rec, hq, registry, data_home, resolved_owner, expected_container=c_name,
        )

    # A prepared job carries no release hook. The go request installs it together with the gate.
    job_id = f"lease_run_{uuid.uuid4().hex[:12]}"
    start = build_subreaper_start_spec(
        receipt, job_id=job_id, command=shlex.join(command_argv), cwd=host_cwd, yield_ms=0,
        timeout_ms=max(1, math.ceil(timeout_s * 1000)), gated=True, host_state_dir=hq.host_state_dir,
        heartbeat_interval_s=heartbeat_interval_s, description=f"lease-run:{receipt.lease_id}",
        container_name=c_name, container_id=c_id, container_cwd=c_cwd, payload=hq.payload,
    )
    attachment = start.lease_attachment
    assert attachment is not None
    prepare = replace(start, lease_attachment=None, exit_hooks=(), extra_env=())
    try:
        require_prepared_job(bridge.prepare(tspec, prepare), job_id)
    except RemoteError as exc:
        if exc.submission_state is not SubmissionState.NOT_SENT:
            raise _dispatch_uncertain(receipt, job_id, exc) from exc
        if lease_id is None:
            _release_confirmed(hq, rec, receipt)
        raise _reject_remote_dispatch(exc) from exc
    except (TimeoutError, OSError, HostQueueError, RuntimeError, KeyboardInterrupt) as exc:
        raise _dispatch_uncertain(receipt, job_id, exc) from exc

    dispatch_error: BaseException | None = None
    try:
        bridge.go(tspec, job_id, dict(start.extra_env), attachment, start.exit_hooks)
    except RemoteError as exc:
        if exc.code == "anchor_already_live":
            raise _reject_remote_dispatch(exc) from exc
        if exc.submission_state is SubmissionState.NOT_SENT:
            if lease_id is None:
                _release_confirmed(hq, rec, receipt)
            raise _reject_remote_dispatch(exc) from exc
        dispatch_error = exc
    except (TimeoutError, OSError, HostQueueError, RuntimeError, KeyboardInterrupt) as exc:
        dispatch_error = exc

    if background:
        if dispatch_error is not None:
            raise _dispatch_uncertain(receipt, job_id, dispatch_error) from dispatch_error
        return ManagedRunResult(
            ok=True, exit_code=int(ExitCode.OK), lease=receipt, background=True, released=False,
            job_id=job_id, receipt_warning=receipt.receipt_warning or hq.last_index_warning,
        )

    interrupted: KeyboardInterrupt | None = None
    try:
        if dispatch_error is not None:
            observation = bridge.observe(tspec, job_id)
        else:
            cleanup_s = STOP_DRAIN_S + SUBREAPER_EXIT_HOOK_TIMEOUT_MS / 1000 + 5
            observation = bridge.wait_with_receipt(tspec, job_id, timeout_s=timeout_s + cleanup_s)
    except KeyboardInterrupt as exc:
        interrupted = exc
        try:
            bridge.stop(tspec, job_id)
        except (TimeoutError, OSError, MindieCoreError, RemoteError) as stop_error:
            record_degraded("lease_run_stop_ack_unavailable", f"job_id={job_id}: {stop_error}")
        try:
            observation = bridge.observe(tspec, job_id)
        except (TimeoutError, OSError, MindieCoreError, RemoteError) as observe_error:
            raise _dispatch_uncertain(receipt, job_id, observe_error) from observe_error
    except (TimeoutError, OSError, MindieCoreError, RemoteError) as exc:
        record_degraded("lease_run_observation_unavailable", f"job_id={job_id}: {exc}")
        try:
            observation = bridge.observe(tspec, job_id)
        except (TimeoutError, OSError, MindieCoreError, RemoteError) as observe_error:
            raise _dispatch_uncertain(receipt, job_id, observe_error) from exc

    release = _confirm_job_cleanup(observation, job_id, hq, rec, receipt)
    if interrupted is not None:
        raise interrupted
    exit_code = observation.exit_code
    assert exit_code is not None
    return ManagedRunResult(
        ok=observation.state == "completed" and exit_code == 0,
        exit_code=exit_code, lease=receipt, background=False, released=True,
        stdout=observation.stdout, stderr=observation.stderr, job_id=job_id,
        receipt_warning=receipt.receipt_warning or hq.last_index_warning,
        drained_clean=observation.drained_clean, exit_hooks_receipt=observation.exit_hooks_receipt,
        release_receipt=release,
    )


def list_local_leases(*, active_only: bool = False, data_home: Path | None = None) -> tuple[LeaseIndexEntry, ...]:
    """Convenience helper listing locally indexed leases."""
    return list_lease_entries(active_only=active_only, data_home=data_home)
