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
import shlex
import signal
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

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
    mark_lease_released,
    upsert_lease_entry,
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
    LockContentionError,
    MindieCoreError,
    OutcomeState,
    ProcessSpec,
    StateCorruptError,
    record_degraded,
    run_owned,
)
from mindie_agent.remote.api import (
    LeaseAttachment,
    RemoteJobState,
    SubreaperExitHook,
    SubreaperStartSpec,
    TargetSpec,
)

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
    return machine.ssh_host.strip().lower() in _LOCAL_SSH_HOSTS and machine.container is None


def _verify_clean_remote_drain(
    state_str: str,
    drained_clean: bool | None,
    exit_hooks_receipt: Mapping[str, Any] | None,
) -> tuple[bool, str | None]:
    """Return (is_clean, reason) verifying that foreground release will not override busy descendants."""
    norm_state = state_str.strip().lower()
    if norm_state not in _TERMINAL_REMOTE_STATES:
        return (False, f"remote job did not reach terminal state (state={norm_state!r})")
    if drained_clean is False:
        return (False, "remote workload descendants survived drain deadline (drained_clean=false)")
    if isinstance(exit_hooks_receipt, Mapping):
        if exit_hooks_receipt.get("drained_clean") is False:
            return (False, "remote exit-hook receipt recorded drained_clean=false")
        raw_hooks = exit_hooks_receipt.get("hooks")
        if isinstance(raw_hooks, Sequence) and not isinstance(raw_hooks, (str, bytes)):
            for hook_entry in raw_hooks:
                if not isinstance(hook_entry, Mapping):
                    continue
                h_status = str(hook_entry.get("status") or "").strip().lower()
                if h_status in ("orphaned_busy", "error"):
                    return (
                        False,
                        f"remote exit-hook reported {h_status}; preserving busy/uncertain lease state",
                    )
            if exit_hooks_receipt.get("drained_clean") is True and raw_hooks:
                return (True, None)
    if drained_clean is True:
        return (True, None)
    return (False, "remote job lacked exit-hook receipt or verified drained_clean=true")


def _resolve_leased_job_dispatch(
    rec: MachineRecord,
    *,
    cwd: str | None,
) -> tuple[TargetSpec, str, str | None, str | None, str | None]:
    """Keep HostQueue gate & lease anchor on the host; dispatch Docker workloads into the container."""
    if rec.container is not None and rec.container.mode == "docker_exec":
        host_tspec = machine_to_target_spec(rec, use_container=False, cwd=None)
        return (
            host_tspec,
            "/tmp",
            rec.container.name,
            rec.container.container_id,
            cwd,
        )
    tspec = machine_to_target_spec(rec, use_container=rec.container is not None, cwd=cwd)
    return (tspec, cwd or tspec.cwd or "/tmp", None, None, None)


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
        go_gated_job(
            target,
            job_id,
            extra_env=pairs,
            lease_attachment=lease_attachment,
            exit_hooks=exit_hooks,
        )

    def wait_with_receipt(
        self,
        target: TargetSpec,
        job_id: str,
        *,
        timeout_s: float,
    ) -> tuple[int, str, str, str, bool | None, dict[str, Any] | None]:
        """Poll remote job using launch TargetSpec, separate stdout/stderr cursors, draining through EOF."""
        from mindie_agent.remote.api import JobAction, RemoteJobRequest
        from mindie_agent.remote.ops_exec import remote_job

        deadline = Deadline.from_timeout(max(1.0, float(timeout_s)), cleanup_grace_s=0.0)
        stdout_cursor = 0
        stderr_cursor = 0
        stdout_parts: list[str] = []
        stderr_parts: list[str] = []
        terminal_seen = False
        terminal_zero_progress = 0
        while True:
            rem = deadline.remaining_s()
            if rem <= 0.0:
                raise TimeoutError(f"Remote job {job_id} timed out after {timeout_s:.1f}s")
            wait_ms = 0 if terminal_seen else max(250, min(5000, int(rem * 1000)))
            res = remote_job(
                RemoteJobRequest(
                    action=JobAction.OUTPUT,
                    target=target,
                    job_id=job_id,
                    cursor=stdout_cursor,
                    stderr_cursor=stderr_cursor,
                    wait_ms=wait_ms,
                ),
                deadline=Deadline.from_timeout(max(5.0, (wait_ms / 1000.0) + 15.0), cleanup_grace_s=0.0),
            )
            if res.is_error or not isinstance(res.payload, Mapping):
                raise HostQueueError(
                    res.error_code or "remote_job_output_failed",
                    res.message or f"Failed to poll remote job {job_id}",
                    exit_code=ExitCode.RUNTIME_ERROR,
                )
            payload = res.payload
            chunk_out = str(payload.get("stdout") or "")
            chunk_err = str(payload.get("stderr") or "")
            if chunk_out:
                stdout_parts.append(chunk_out)
            raw_err_cur = payload.get("stderr_cursor")
            if raw_err_cur is not None:
                if chunk_err:
                    stderr_parts.append(chunk_err)
                next_err_cursor = max(stderr_cursor, int(raw_err_cur))
            else:
                if chunk_err:
                    stderr_parts = [chunk_err]
                next_err_cursor = stderr_cursor
            next_out_cursor = max(stdout_cursor, int(payload.get("cursor", stdout_cursor)))
            progressed = (
                next_out_cursor > stdout_cursor
                or next_err_cursor > stderr_cursor
                or bool(chunk_out)
                or bool(chunk_err)
            )
            stdout_cursor = next_out_cursor
            stderr_cursor = next_err_cursor

            state_str = str(payload.get("state") or "unknown").lower()
            is_terminal = state_str in _TERMINAL_REMOTE_STATES
            eof_present = "eof" in payload
            eof_flag = bool(payload["eof"]) if eof_present else True

            if is_terminal:
                terminal_seen = True
                if not eof_flag:
                    if progressed:
                        terminal_zero_progress = 0
                        continue
                    terminal_zero_progress += 1
                    if terminal_zero_progress < 2:
                        continue
                raw_rc = payload.get("exit_code")
                exit_code = int(raw_rc) if raw_rc is not None else (0 if state_str == "completed" else 1)
                raw_clean = payload.get("drained_clean")
                drained_clean: bool | None = raw_clean if isinstance(raw_clean, bool) else None
                raw_hooks = payload.get("exit_hooks_receipt")
                hooks_receipt: dict[str, Any] | None = (
                    dict(raw_hooks) if isinstance(raw_hooks, Mapping) else None
                )
                if drained_clean is None and hooks_receipt is None and not deadline.is_expired():
                    st_res = remote_job(
                        RemoteJobRequest(
                            action=JobAction.STATUS,
                            target=target,
                            job_id=job_id,
                        ),
                        deadline=deadline.tighter(Deadline.from_timeout(15.0, cleanup_grace_s=0.0)),
                    )
                    if not st_res.is_error and isinstance(st_res.payload, Mapping):
                        st_clean = st_res.payload.get("drained_clean")
                        if isinstance(st_clean, bool):
                            drained_clean = st_clean
                        st_hooks = st_res.payload.get("exit_hooks_receipt")
                        if isinstance(st_hooks, Mapping):
                            hooks_receipt = dict(st_hooks)
                return (
                    exit_code,
                    "".join(stdout_parts),
                    "".join(stderr_parts),
                    state_str,
                    drained_clean,
                    hooks_receipt,
                )

    def wait(
        self,
        target: TargetSpec,
        job_id: str,
        *,
        timeout_s: float,
    ) -> tuple[int, str, str, str]:
        exit_code, stdout_s, stderr_s, state_str, _, _ = self.wait_with_receipt(
            target,
            job_id,
            timeout_s=timeout_s,
        )
        return (exit_code, stdout_s, stderr_s, state_str)

    def stop(self, target: TargetSpec, job_id: str) -> Any:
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


def _confirm_released_via_readonly_status(
    client: HostQueueClient,
    receipt: LeaseReceipt,
    *,
    timeout_s: float = 10.0,
) -> bool:
    """Confirm release only from the same queue and a valid, filtered status response."""
    host_alias, lease_id = receipt.host_alias, receipt.lease_id
    try:
        st = client.status(host_alias, lease_id=lease_id, timeout_s=timeout_s)
    except TimeoutError as exc:
        record_degraded("lease_release_confirm_timeout", f"host={host_alias} lease_id={lease_id}: {exc}")
        return False
    except Exception as exc:
        record_degraded(
            "lease_release_confirm_failed",
            f"host={host_alias} lease_id={lease_id}: {type(exc).__name__}: {exc}",
        )
        return False
    if (
        not isinstance(st, Mapping)
        or st.get("ok") is not True
        or st.get("coordination_epoch") != receipt.coordination_epoch
    ):
        return False
    leases = st.get("leases")
    if not isinstance(leases, list) or len(leases) > 1:
        return False
    if not leases:
        return True
    item = leases[0]
    return (
        isinstance(item, Mapping)
        and item.get("lease_id") == lease_id
        and item.get("fence_token") == receipt.fence_token
        and item.get("state") in ("released", "expired")
    )


def _require_active_lease(client: HostQueueClient, target: str | MachineRecord, receipt: LeaseReceipt) -> None:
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
    _should_release: Callable[[], bool] | None = None,
    _release_refusal_reason: Callable[[], str | None] | None = None,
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
        heartbeat_ttl_s=float(heartbeat_ttl_s),
        wait_s=max(0.0, float(wait_s)),
    )
    receipt = hq.submit_acquire(
        req,
        machine=target_alias if isinstance(target_alias, MachineRecord) else None,
    )
    _require_active_lease(hq, target_alias, receipt)

    # Best-effort local index write (Receipt Honesty: remote acquire already succeeded).
    try:
        upsert_lease_entry(
            LeaseIndexEntry(
                lease_id=receipt.lease_id,
                host_alias=receipt.host_alias,
                coordination_epoch=receipt.coordination_epoch,
                fence_token=receipt.fence_token,
                host_state_dir=host_state_dir or getattr(hq, "host_state_dir", DEFAULT_HOST_STATE_DIR),
                npu_ids=receipt.allowed_phy_ids,
                gang_members=(),
                acquired_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                expires_at=receipt.expires_at,
                released_at=None,
            ),
            data_home=data_home,
        )
    except TimeoutError:
        raise
    except LockContentionError as exc:
        warn = "local leases_index.json lock contended; remote lease mutation committed"
        record_degraded("leases_index_lock_contended", f"lease_id={receipt.lease_id}: {exc}")
        if not receipt.receipt_unconfirmed:
            receipt = replace(receipt, receipt_unconfirmed=True, receipt_warning=warn)
    except (OSError, StateCorruptError) as exc:
        warn = f"leases_index_update_failed:{exc}"
        record_degraded("leases_index_update_failed", f"lease_id={receipt.lease_id}: {exc}")
        if not receipt.receipt_unconfirmed:
            receipt = replace(receipt, receipt_unconfirmed=True, receipt_warning=warn)

    stop_event = threading.Event()
    interval = max(0.02, float(heartbeat_interval_s))
    hb_errors: list[str] = []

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
            except TimeoutError:
                hb_errors.append("heartbeat_timeout")
            except Exception as exc:
                hb_errors.append(str(exc))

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

        if _should_release is not None and not _should_release():
            reason = (
                (_release_refusal_reason() if _release_refusal_reason is not None else None)
                or "remote workload stop or clean drain was not confirmed; refusing blind lease release"
            )
            raise ManagedLeaseReleaseError(
                receipt.lease_id,
                receipt.host_alias,
                reason,
                outcome=OutcomeState.UNKNOWN,
                exit_code=ExitCode.UNCERTAIN,
                allow_blind_resubmit=False,
            )

        release_err: Exception | None = None
        try:
            hq.release(
                target_alias,
                lease_id=receipt.lease_id,
                coordination_epoch=receipt.coordination_epoch,
                fence_token=receipt.fence_token,
                quiet=True,
            )
        except BaseException as exc:
            if isinstance(exc, Exception):
                release_err = exc
            else:
                raise

        if release_err is not None:
            confirmed = _confirm_released_via_readonly_status(
                hq,
                receipt,
                timeout_s=10.0,
            )
            if not confirmed:
                raise ManagedLeaseReleaseError(
                    receipt.lease_id,
                    receipt.host_alias,
                    str(release_err),
                    outcome=OutcomeState.UNKNOWN,
                    exit_code=ExitCode.UNCERTAIN,
                    allow_blind_resubmit=False,
                ) from release_err

        try:
            mark_lease_released(receipt.lease_id, data_home=data_home)
        except TimeoutError:
            raise
        except (LockContentionError, OSError, StateCorruptError) as exc:
            record_degraded("leases_index_release_mark_failed", f"lease_id={receipt.lease_id}: {exc}")


def _reconcile_remote_stop(bridge: Any, target: TargetSpec, job_id: str) -> tuple[bool, str | None]:
    """Stop a remote managed job and return (clean, reason) strictly when clean drain is confirmed."""
    stop_fn = getattr(bridge, "stop", None)
    try:
        if callable(stop_fn):
            state_raw = stop_fn(target, job_id)
        else:
            state_raw = RemoteManagedJobBridge().stop(target, job_id)
    except TimeoutError as exc:
        record_degraded("lease_run_remote_stop_timeout", f"job_id={job_id}: {exc}")
        return (False, f"remote stop timed out: {exc}")
    except Exception as exc:
        record_degraded("lease_run_remote_stop_failed", f"job_id={job_id}: {type(exc).__name__}: {exc}")
        return (False, f"remote stop failed: {exc}")
    if isinstance(state_raw, str):
        norm = state_raw.strip().lower()
        ok = norm in _TERMINAL_REMOTE_STATES
        return (ok, None if ok else f"remote stop ended in non-terminal state {norm!r}")
    if isinstance(state_raw, Mapping):
        state_val = str(state_raw.get("state") or "unknown").strip().lower()
        dc = state_raw.get("drained_clean")
        hr = state_raw.get("exit_hooks_receipt")
        return _verify_clean_remote_drain(
            state_val,
            dc if isinstance(dc, bool) else None,
            hr if isinstance(hr, Mapping) else None,
        )
    state_attr = getattr(state_raw, "state", None)
    if state_attr is not None:
        val = str(state_attr.value if hasattr(state_attr, "value") else state_attr).strip().lower()
        dc = getattr(state_raw, "drained_clean", None)
        hr = getattr(state_raw, "exit_hooks_receipt", None)
        has_drain_fields = hasattr(state_raw, "drained_clean") or hasattr(state_raw, "exit_hooks_receipt")
        if has_drain_fields:
            return _verify_clean_remote_drain(
                val,
                dc if isinstance(dc, bool) else None,
                hr if isinstance(hr, Mapping) else None,
            )
        ok = val in _TERMINAL_REMOTE_STATES
        return (ok, None if ok else f"remote stop ended in non-terminal state {val!r}")
    return (False, f"remote stop returned an invalid receipt ({type(state_raw).__name__})")


def _wait_remote_job(
    bridge: Any,
    target: TargetSpec,
    job_id: str,
    *,
    timeout_s: float,
) -> tuple[int, str, str, str, bool | None, dict[str, Any] | None, bool]:
    wait_rcpt_fn = getattr(bridge, "wait_with_receipt", None)
    if callable(wait_rcpt_fn):
        rc, out, err, st, dc, hr = wait_rcpt_fn(target, job_id, timeout_s=timeout_s)
        return (rc, out, err, st, dc, hr, True)
    wait_fn = getattr(bridge, "wait", None)
    if callable(wait_fn):
        raw = wait_fn(target, job_id, timeout_s=timeout_s)
        if isinstance(raw, tuple) and len(raw) >= 6:
            return (
                int(raw[0]),
                str(raw[1]),
                str(raw[2]),
                str(raw[3]),
                raw[4] if isinstance(raw[4], bool) else None,
                dict(raw[5]) if isinstance(raw[5], Mapping) else None,
                True,
            )
        rc, out, err, st = raw
        return (int(rc), str(out), str(err), str(st), None, None, False)
    rc, out, err, st, dc, hr = RemoteManagedJobBridge().wait_with_receipt(
        target, job_id, timeout_s=timeout_s
    )
    return (rc, out, err, st, dc, hr, True)


def run_with_managed_lease(
    target_alias: str | MachineRecord,
    command_argv: Sequence[str],
    *,
    count: int = 1,
    devices: Sequence[int] = (),
    per_die_hbm_mb: int = 0,
    shared: bool = False,
    background: bool = False,
    cwd: str | None = None,
    timeout_s: float = 3600.0,
    heartbeat_ttl_s: float = DEFAULT_HEARTBEAT_TTL_S,
    heartbeat_interval_s: float = DEFAULT_HEARTBEAT_INTERVAL_S,
    owner: str | None = None,
    client: HostQueueClient | None = None,
    registry: MachinesRegistry | None = None,
    subreaper_bridge: SubreaperBridge | None = None,
    host_state_dir: str | None = None,
    data_home: Path | None = None,
) -> ManagedRunResult:
    """Execute `command_argv` under a managed NPU lease (remote managed job for SSH hosts, local for loopback)."""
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

    if background:
        bridge: Any = subreaper_bridge if subreaper_bridge is not None else RemoteManagedJobBridge()
        cmd_str = " ".join(shlex.quote(tok) for tok in command_argv)
        req = LeaseRequest(
            host_alias=rec.alias,
            owner=resolve_owner(owner),
            mode="shared" if shared else "exclusive",
            requested_count=0 if devices else max(1, int(count)),
            requested_devices=tuple(int(d) for d in devices),
            per_die_hbm_mb=max(0, int(per_die_hbm_mb)),
            heartbeat_ttl_s=float(heartbeat_ttl_s),
        )
        receipt = hq.submit_acquire(req, machine=rec)
        _require_active_lease(hq, rec, receipt)
        job_id = f"lease_run_{uuid.uuid4().hex[:12]}"
        tspec, host_cwd, c_name, c_id, c_cwd = _resolve_leased_job_dispatch(rec, cwd=cwd)
        start_spec = build_subreaper_start_spec(
            receipt,
            job_id=job_id,
            command=cmd_str,
            cwd=host_cwd,
            yield_ms=0,
            gated=True,
            host_state_dir=hq.host_state_dir,
            allow_external_busy=shared,
            description=f"lease-run:{receipt.lease_id}",
            container_name=c_name,
            container_id=c_id,
            container_cwd=c_cwd,
        )
        assert start_spec.lease_attachment is not None
        attachment = start_spec.lease_attachment
        try:
            prepared_job_id = require_prepared_job(bridge.prepare(tspec, start_spec), job_id).job_id
        except Exception as prep_error:
            try:
                rollback = hq.release(
                    rec, lease_id=receipt.lease_id, coordination_epoch=receipt.coordination_epoch,
                    fence_token=receipt.fence_token, quiet=True,
                )
                if rollback.state not in ("released", "expired"):
                    raise HostQueueError("lease_rollback_unconfirmed", f"Release returned {rollback.state!r}")
            except Exception as release_error:
                record_degraded(
                    "lease_prepare_rollback_failed",
                    f"host={rec.alias} lease_id={receipt.lease_id}: {release_error}",
                )
                if not _confirm_released_via_readonly_status(hq, receipt):
                    raise ManagedLeaseReleaseError(
                        receipt.lease_id, rec.alias, f"{prep_error}. Cleanup failed: {release_error}"
                    ) from release_error
            raise
        bridge.go(tspec, prepared_job_id, dict(start_spec.extra_env), attachment, start_spec.exit_hooks)
        return ManagedRunResult(
            ok=True,
            exit_code=int(ExitCode.OK),
            lease=receipt,
            background=True,
            released=False,
            job_id=prepared_job_id,
            receipt_warning=receipt.receipt_warning or hq.last_index_warning,
        )

    # Local loopback target: run locally under managed_lease().
    if is_local_target(rec):
        with managed_lease(
            rec,
            count=count,
            devices=devices,
            per_die_hbm_mb=per_die_hbm_mb,
            shared=shared,
            heartbeat_ttl_s=heartbeat_ttl_s,
            heartbeat_interval_s=heartbeat_interval_s,
            owner=owner,
            client=hq,
            registry=registry,
            host_state_dir=host_state_dir,
            data_home=data_home,
        ) as lease_rcpt:
            env_overrides = (
                ("ASCEND_RT_VISIBLE_DEVICES", lease_rcpt.ascend_rt_visible_devices),
                ("MINDIE_LEASE_ID", lease_rcpt.lease_id),
                ("MINDIE_FENCE_TOKEN", str(lease_rcpt.fence_token)),
                ("MINDIE_COORDINATION_EPOCH", lease_rcpt.coordination_epoch),
            )
            outcome = run_owned(
                ProcessSpec(
                    argv=tuple(command_argv),
                    deadline=Deadline.from_timeout(max(1.0, float(timeout_s))),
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
        )

    # Remote SSH host foreground path (Codex P1 #7): dispatch remotely via managed job & stop-before-release!
    remote_bridge: Any = subreaper_bridge if subreaper_bridge is not None else RemoteManagedJobBridge()
    reconcile_state: dict[str, Any] = {"reconciled": True, "reason": None}
    prepared_job_id: str | None = None
    remote_exit_code = int(ExitCode.RUNTIME_ERROR)
    remote_stdout = ""
    remote_stderr = ""
    remote_state = "failed"

    with managed_lease(
        rec,
        count=count,
        devices=devices,
        per_die_hbm_mb=per_die_hbm_mb,
        shared=shared,
        heartbeat_ttl_s=heartbeat_ttl_s,
        heartbeat_interval_s=heartbeat_interval_s,
        owner=owner,
        client=hq,
        registry=registry,
        host_state_dir=host_state_dir,
        data_home=data_home,
        _should_release=lambda: bool(reconcile_state["reconciled"]),
        _release_refusal_reason=lambda: reconcile_state["reason"],
    ) as lease_rcpt:
        tspec, host_cwd, c_name, c_id, c_cwd = _resolve_leased_job_dispatch(rec, cwd=cwd)
        cmd_str = " ".join(shlex.quote(tok) for tok in command_argv)
        job_id = f"lease_run_{uuid.uuid4().hex[:12]}"
        eff_timeout_s = max(1.0, float(timeout_s))
        start_spec = build_subreaper_start_spec(
            lease_rcpt,
            job_id=job_id,
            command=cmd_str,
            cwd=host_cwd,
            yield_ms=0,
            timeout_ms=int(eff_timeout_s * 1000),
            gated=True,
            host_state_dir=hq.host_state_dir,
            allow_external_busy=shared,
            description=f"lease-run:{lease_rcpt.lease_id}",
            container_name=c_name,
            container_id=c_id,
            container_cwd=c_cwd,
        )
        assert start_spec.lease_attachment is not None
        attachment = start_spec.lease_attachment
        env_inject = dict(start_spec.extra_env)
        prepared_job_id = require_prepared_job(remote_bridge.prepare(tspec, start_spec), job_id).job_id
        reconcile_state["reconciled"] = False
        reconcile_state["reason"] = "remote workload stop or clean drain was not confirmed"
        try:
            remote_bridge.go(tspec, prepared_job_id, env_inject, attachment, start_spec.exit_hooks)
            (
                remote_exit_code,
                remote_stdout,
                remote_stderr,
                remote_state,
                drained_clean,
                exit_hooks_receipt,
                has_drain_meta,
            ) = _wait_remote_job(
                remote_bridge,
                tspec,
                prepared_job_id,
                timeout_s=eff_timeout_s,
            )
            if remote_state in _TERMINAL_REMOTE_STATES:
                if has_drain_meta:
                    clean_ok, clean_reason = _verify_clean_remote_drain(
                        remote_state, drained_clean, exit_hooks_receipt
                    )
                    reconcile_state["reconciled"] = clean_ok
                    reconcile_state["reason"] = clean_reason
                else:
                    reconcile_state["reconciled"] = True
                    reconcile_state["reason"] = None
            else:
                stop_ok, stop_reason = _reconcile_remote_stop(
                    remote_bridge, tspec, prepared_job_id
                )
                reconcile_state["reconciled"] = stop_ok
                reconcile_state["reason"] = stop_reason
        except BaseException:
            if not reconcile_state["reconciled"] and prepared_job_id is not None:
                stop_ok, stop_reason = _reconcile_remote_stop(
                    remote_bridge, tspec, prepared_job_id
                )
                reconcile_state["reconciled"] = stop_ok
                reconcile_state["reason"] = stop_reason
            raise

    return ManagedRunResult(
        ok=(remote_state == "completed" and remote_exit_code == 0),
        exit_code=remote_exit_code,
        lease=lease_rcpt,
        background=False,
        released=True,
        stdout=remote_stdout,
        stderr=remote_stderr,
        job_id=prepared_job_id,
        receipt_warning=lease_rcpt.receipt_warning or hq.last_index_warning,
    )


def list_local_leases(*, active_only: bool = False, data_home: Path | None = None) -> tuple[LeaseIndexEntry, ...]:
    """Convenience helper listing locally indexed leases."""
    return list_lease_entries(active_only=active_only, data_home=data_home)
