# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Daemonless, deadlock-free lexicographically-ordered cross-host atomic `lease gang`.

[Invariants]
- Phase 1: Concurrent fleet probe (<=8 workers, <=15s) + pure in-memory generic topology plan (<1ms).
- Phase 2: Acquire member leases strictly in ascending `canonical_host_id` lexicographical order
  (global total order guarantees DAG resource graph => mathematically deadlock-free).
- Always requests short reservation (`heartbeat_ttl_s=spec.reservation_ttl_s`, `wait_s=0.0`,
  `expected_epoch="auto"`) so no client holds locks across hosts while waiting.
- Phase 3: On ANY failure, timeout, non-active state, or device-set mismatch, concurrently roll
  back all acquired leases with bounded retries (default 2, 5s/call). Report clean rollback as
  `state="released", resources_released=True, allow_blind_resubmit=True`, and any incomplete
  rollback or uncertain write as `submission_state="uncertain", resources_released=False,
  allow_blind_resubmit=False` with exact `unreleased_leases`.
[Timeouts & Locks] Probe <=15s; per-node acquire bounded; rollback <=5s x 2 retries concurrently.
[Side-Effect Policy] Acquires/releases leases exclusively on remote HostQueue instances; no daemon.
"""

from __future__ import annotations

import concurrent.futures
import uuid
from collections.abc import Mapping
from dataclasses import dataclass

from mindie_agent.coord.api import (
    LEASE_RECEIPT_SCHEMA_VERSION,
    PROBE_GLOBAL_DEADLINE_S,
    ChipFamily,
    FleetProbeSnapshot,
    GangLeaseSpec,
    GangTopologyInfo,
    LeaseNodeReceipt,
    LeaseReceipt,
    LeaseRequest,
    MachineRecord,
)
from mindie_agent.coord.continuation import project_continuation, record_coord_event
from mindie_agent.coord.fleet_probe import ProbeRunner, probe_hosts
from mindie_agent.coord.host_queue_client import HostQueueClient, HostQueueError
from mindie_agent.coord.identity import resolve_owner
from mindie_agent.coord.machines import MachinesRegistry, expand_host_aliases, load_machines
from mindie_agent.coord.topology_planner import (
    HostShortfall,
    PlannedNode,
    TopologyPlanError,
    plan_gang,
)
from mindie_agent.core.api import ExitCode, MindieCoreError, record_degraded

__all__ = (
    "GangLeaseError",
    "acquire_gang_lease",
    "release_gang_lease",
)


class GangLeaseError(MindieCoreError):
    """Structured error raised when gang planning or preconditions fail before acquisition."""

    def __init__(
        self,
        error_code: str,
        message: str,
        remediation: str = "",
        *,
        exit_code: ExitCode = ExitCode.RUNTIME_ERROR,
        shortfalls: tuple[HostShortfall, ...] = (),
        receipt: LeaseReceipt | None = None,
    ) -> None:
        super().__init__(
            message,
            error_code=error_code,
            remediation=remediation,
            reportable=False,
            exit_code=exit_code,
        )
        self.shortfalls = shortfalls
        self.receipt = receipt


@dataclass(frozen=True, slots=True)
class _AcquiredMember:
    planned: PlannedNode
    machine: MachineRecord
    receipt: LeaseReceipt


def _resolve_gang_machines(
    spec: GangLeaseSpec,
    *,
    registry: MachinesRegistry | None,
    machines: Mapping[str, MachineRecord] | None,
    snapshot: FleetProbeSnapshot | None,
) -> tuple[tuple[MachineRecord, ...], dict[str, MachineRecord]]:
    if machines is not None:
        mapping = dict(machines)
        if spec.hosts:
            selected: list[MachineRecord] = []
            missing: list[str] = []
            for alias in spec.hosts:
                rec = mapping.get(alias)
                if rec is None:
                    missing.append(alias)
                else:
                    selected.append(rec)
            if missing:
                raise GangLeaseError(
                    "MACHINE_NOT_FOUND",
                    f"Gang host alias(es) not found: {', '.join(missing)}.",
                    "Register missing hosts with `mindie-agent host add`.",
                    exit_code=ExitCode.USAGE_ERROR,
                )
            return (tuple(selected), mapping)
        return (tuple(mapping.values()), mapping)

    if registry is not None:
        target_specs = list(spec.hosts) if spec.hosts else None
        records = expand_host_aliases(target_specs, registry, allow_adhoc=True)
        return (records, {rec.alias: rec for rec in records})

    if snapshot is not None:
        # Synthesize minimal MachineRecord views from snapshot hosts when no registry provided.
        synth: list[MachineRecord] = []
        for host in snapshot.hosts:
            if spec.hosts and host.alias not in spec.hosts:
                continue
            ssh_host, ssh_port = (
                (host.canonical_host_id.rsplit(":", 1)[0], int(host.canonical_host_id.rsplit(":", 1)[1]))
                if ":" in host.canonical_host_id and host.canonical_host_id.rsplit(":", 1)[1].isdigit()
                else (host.canonical_host_id, 22)
            )
            synth.append(
                MachineRecord(
                    alias=host.alias,
                    ssh_host=ssh_host,
                    ssh_port=ssh_port,
                    machine_type=(
                        host.hardware.machine_type if host.hardware is not None else "unknown"
                    ),
                )
            )
        return (tuple(synth), {rec.alias: rec for rec in synth})

    loaded = load_machines()
    target_specs = list(spec.hosts) if spec.hosts else None
    records = expand_host_aliases(target_specs, loaded, allow_adhoc=True)
    return (records, {rec.alias: rec for rec in records})


def _release_single_with_retry(
    client: HostQueueClient,
    member: _AcquiredMember,
    *,
    retries: int,
    timeout_s: float,
) -> tuple[bool, str]:
    """Release a single acquired member lease with bounded retries (`quiet=True`)."""
    ident = f"{member.planned.alias}:{member.receipt.lease_id}"
    last_err = ""
    attempts = max(1, retries)
    for _ in range(attempts):
        try:
            res = client.release(
                member.machine,
                lease_id=member.receipt.lease_id,
                coordination_epoch=member.receipt.coordination_epoch,
                fence_token=member.receipt.fence_token if member.receipt.fence_token > 0 else None,
                quiet=True,
                timeout_s=timeout_s,
            )
            if res.state in ("released", "expired") and res.resources_released:
                return (True, ident)
            last_err = f"unexpected release state={res.state!r}"
        except TimeoutError as exc:
            last_err = f"timeout: {exc}"
        except Exception as exc:
            last_err = str(exc)
    return (False, f"{ident} ({last_err})" if last_err else ident)


def _rollback_members_concurrently(
    client: HostQueueClient,
    acquired: list[_AcquiredMember],
    *,
    retries: int,
    timeout_s: float,
) -> tuple[str, ...]:
    """Concurrently roll back all acquired gang member leases; return any unreleased descriptors."""
    if not acquired:
        return ()
    unreleased: list[str] = []
    max_workers = min(8, len(acquired))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_map = {
            pool.submit(
                _release_single_with_retry,
                client,
                member,
                retries=retries,
                timeout_s=timeout_s,
            ): member
            for member in acquired
        }
        for future in concurrent.futures.as_completed(future_map):
            member = future_map[future]
            try:
                ok, descriptor = future.result()
                if not ok:
                    unreleased.append(descriptor)
            except Exception as exc:
                record_degraded(
                    "gang_lease_rollback_failed",
                    f"host={member.planned.alias} lease_id={member.receipt.lease_id}: {exc}",
                )
                unreleased.append(f"{member.planned.alias}:{member.receipt.lease_id} ({exc})")
    unreleased.sort()
    return tuple(unreleased)


def acquire_gang_lease(
    spec: GangLeaseSpec,
    *,
    client: HostQueueClient | None = None,
    registry: MachinesRegistry | None = None,
    machines: Mapping[str, MachineRecord] | None = None,
    snapshot: FleetProbeSnapshot | None = None,
    probe_runner: ProbeRunner | None = None,
    refresh: bool = False,
    probe_timeout_s: float = PROBE_GLOBAL_DEADLINE_S,
    acquire_timeout_s: float = 30.0,
    rollback_timeout_s: float = 5.0,
    rollback_retries: int = 2,
    chip_family: ChipFamily | None = None,
) -> LeaseReceipt:
    """[Cohesive-Pipeline] Execute daemonless 3-phase deadlock-free cross-host atomic `lease gang`."""
    if spec.reservation_ttl_s <= 0:
        raise GangLeaseError(
            "invalid_reservation_ttl",
            f"reservation_ttl_s must be positive, got {spec.reservation_ttl_s}",
            exit_code=ExitCode.USAGE_ERROR,
        )
    if spec.service_port_per_node < 0:
        raise GangLeaseError(
            "invalid_service_port_count",
            f"service_port_per_node must be >= 0, got {spec.service_port_per_node}",
            exit_code=ExitCode.USAGE_ERROR,
        )

    owner = resolve_owner(spec.owner or None)
    target_records, machine_map = _resolve_gang_machines(
        spec,
        registry=registry,
        machines=machines,
        snapshot=snapshot,
    )
    if not target_records:
        raise GangLeaseError(
            "resource_unavailable",
            "No target hosts available for gang lease.",
            "Register hosts with `mindie-agent host add` or pass `--hosts`.",
            exit_code=ExitCode.RUNTIME_ERROR,
        )

    # Phase 1: Concurrent fleet probe (<=8 workers, <=15s) + deterministic topology planning (<1ms).
    active_snapshot = (
        snapshot
        if snapshot is not None
        else probe_hosts(
            target_records,
            registry=registry,
            runner=probe_runner,
            refresh=refresh,
            timeout_s=probe_timeout_s,
        )
    )
    try:
        plan = plan_gang(
            active_snapshot,
            spec,
            machines=machine_map,
            chip_family=chip_family,
        )
    except TopologyPlanError as exc:
        raise GangLeaseError(
            exc.error_code,
            exc.message,
            "Adjust `--hosts`, `--count`, `--topology`, or HBM requirements.",
            exit_code=ExitCode.USAGE_ERROR if exc.is_usage_error else ExitCode.RUNTIME_ERROR,
            shortfalls=exc.shortfalls,
        ) from exc

    hq_client = client if client is not None else HostQueueClient(registry=registry)
    gang_id = f"gang-{uuid.uuid4().hex[:12]}"

    # Phase 2: Strict lexicographical ascending canonical_host_id acquisition (deadlock-free),
    # bounded by a single shared outer Deadline <= reservation_ttl_s - 10s (PERF-020).
    from mindie_agent.core.outcome import Deadline

    acquire_order = sorted(
        plan.nodes,
        key=lambda node: (node.canonical_host_id, node.node_rank),
    )
    ttl_cap_s = (
        max(1.0, spec.reservation_ttl_s - 10.0)
        if spec.reservation_ttl_s > 10.0
        else max(1.0, spec.reservation_ttl_s * 0.5)
    )
    phase2_budget_s = min(ttl_cap_s, max(1.0, float(acquire_timeout_s) * max(1, len(acquire_order))))
    phase2_deadline = Deadline.from_timeout(phase2_budget_s, cleanup_grace_s=0.0)
    acquired: list[_AcquiredMember] = []
    uncertain_entries: list[str] = []
    trigger_uncertain = False
    failure_reason = ""
    failed_node: PlannedNode | None = None

    for planned in acquire_order:
        rem_phase2 = phase2_deadline.remaining_s()
        if rem_phase2 <= 0.0:
            failed_node = planned
            failure_reason = (
                f"Phase 2 gang acquire deadline ({phase2_budget_s:.1f}s) exhausted before {planned.alias}"
            )
            break
        rec = machine_map.get(planned.alias)
        if rec is None:
            rec = MachineRecord(
                alias=planned.alias,
                ssh_host=planned.ssh_host,
                ssh_port=planned.ssh_port,
                machine_type=planned.chip_family,
            )
        # Rank 0 always gets at least 1 service port in 30000..45999 for master_port.
        port_count = (
            max(1, spec.service_port_per_node)
            if planned.node_rank == 0
            else max(0, spec.service_port_per_node)
        )
        req = LeaseRequest(
            host_alias=planned.alias,
            owner=owner,
            mode="exclusive",
            requested_count=len(planned.allowed_phy_ids),
            requested_devices=planned.allowed_phy_ids,
            per_die_hbm_mb=spec.per_die_hbm_mb,
            service_port_count=port_count,
            heartbeat_ttl_s=spec.reservation_ttl_s,
            estimated_duration_s=spec.estimated_duration_s,
            expected_epoch="auto",
            wait_s=0.0,
            container_name=rec.container.name if rec.container is not None else None,
            gang_id=gang_id,
        )

        member_timeout_s = min(float(acquire_timeout_s), max(0.5, rem_phase2))
        try:
            member_receipt = hq_client.submit_acquire(
                req,
                machine=rec,
                timeout_s=member_timeout_s,
            )
        except TimeoutError as exc:
            trigger_uncertain = True
            failed_node = planned
            failure_reason = f"submit-acquire timed out on {planned.alias}: {exc}"
            uncertain_entries.append(f"{planned.alias}:uncertain_timeout")
            break
        except HostQueueError as exc:
            failed_node = planned
            failure_reason = f"HostQueue rejected {planned.alias}: {exc.error_code}: {exc}"
            if exc.exit_code == ExitCode.UNCERTAIN:
                trigger_uncertain = True
                uncertain_entries.append(f"{planned.alias}:uncertain")
            break
        except OSError as exc:
            failed_node = planned
            failure_reason = f"Transport error on {planned.alias}: {exc}"
            break

        if member_receipt.submission_state == "uncertain":
            trigger_uncertain = True
            failed_node = planned
            failure_reason = f"Uncertain submit-acquire outcome on {planned.alias}"
            uncertain_entries.append(
                f"{planned.alias}:{member_receipt.lease_id or 'uncertain'}"
            )
            break

        if member_receipt.state != "active":
            failed_node = planned
            failure_reason = (
                f"Host {planned.alias} returned state={member_receipt.state!r} "
                "(gang requires immediate active admission without cross-host wait)"
            )
            if (
                member_receipt.submission_state == "confirmed"
                and member_receipt.lease_id
                and member_receipt.state in ("queued", "active")
            ):
                acquired.append(_AcquiredMember(planned, rec, member_receipt))
            break

        if tuple(sorted(member_receipt.allowed_phy_ids)) != tuple(sorted(planned.allowed_phy_ids)):
            failed_node = planned
            failure_reason = (
                f"Topology mismatch on {planned.alias}: planned {planned.allowed_phy_ids}, "
                f"granted {member_receipt.allowed_phy_ids}"
            )
            acquired.append(_AcquiredMember(planned, rec, member_receipt))
            break

        acquired.append(_AcquiredMember(planned, rec, member_receipt))

    # Phase 3: Concurrent atomic rollback whenever any member failed.
    if failed_node is not None:
        unreleased_rollback = _rollback_members_concurrently(
            hq_client,
            acquired,
            retries=rollback_retries,
            timeout_s=rollback_timeout_s,
        )
        all_unreleased = tuple(sorted(set(unreleased_rollback) | set(uncertain_entries)))
        anchor_host = failed_node.ssh_host
        anchor_port = failed_node.ssh_port
        anchor_rec = machine_map.get(failed_node.alias)
        anchor_user = anchor_rec.ssh_user if anchor_rec is not None else "root"

        if trigger_uncertain or all_unreleased:
            record_coord_event(
                "rollback_incomplete",
                host_alias=failed_node.alias,
                error_code="gang_rollback_incomplete",
                detail=(
                    f"gang_id={gang_id}; reason={failure_reason}; "
                    f"unreleased={','.join(all_unreleased)}"
                ),
            )
            cont = project_continuation(
                error_code="gang_rollback_incomplete",
                submission_state="uncertain",
                resources_released=None,
                host=anchor_host,
                port=anchor_port,
                user=anchor_user,
                lease_id=gang_id,
                unreleased_leases=all_unreleased,
                host_state_dir=hq_client.host_state_dir,
                remediation=(
                    f"Gang lease {gang_id} aborted ({failure_reason}), and rollback could not "
                    f"confirm release of: {', '.join(all_unreleased)}. Inspect and release before retrying."
                ),
            )
            return LeaseReceipt(
                schema_version=LEASE_RECEIPT_SCHEMA_VERSION,
                lease_id=gang_id,
                mode="gang",
                state="orphaned_busy",
                owner=owner,
                host=anchor_host,
                host_alias=failed_node.alias,
                container=None,
                canonical_host_id=failed_node.canonical_host_id,
                coordination_epoch="",
                fence_token=0,
                allowed_phy_ids=(),
                ascend_rt_visible_devices="",
                service_ports=(),
                compile_budget=None,
                master_addr=None,
                master_port=None,
                nnodes=len(plan.nodes),
                node_rank=0,
                gang=None,
                nodes=(),
                expires_at="",
                submission_state="uncertain",
                resources_released=False,
                next=cont,
            )

        cont = project_continuation(
            error_code="gang_acquire_rolled_back",
            submission_state="confirmed",
            resources_released=True,
            host=anchor_host,
            port=anchor_port,
            user=anchor_user,
            lease_id=gang_id,
            host_state_dir=hq_client.host_state_dir,
            remediation=(
                f"Gang lease {gang_id} aborted ({failure_reason}); all {len(acquired)} acquired "
                "member lease(s) were atomically rolled back and confirmed released."
            ),
        )
        return LeaseReceipt(
            schema_version=LEASE_RECEIPT_SCHEMA_VERSION,
            lease_id=gang_id,
            mode="gang",
            state="released",
            owner=owner,
            host=anchor_host,
            host_alias=failed_node.alias,
            container=None,
            canonical_host_id=failed_node.canonical_host_id,
            coordination_epoch="",
            fence_token=0,
            allowed_phy_ids=(),
            ascend_rt_visible_devices="",
            service_ports=(),
            compile_budget=None,
            master_addr=None,
            master_port=None,
            nnodes=len(plan.nodes),
            node_rank=0,
            gang=None,
            nodes=(),
            expires_at="",
            submission_state="confirmed",
            resources_released=True,
            next=cont,
        )

    # All members confirmed active and topology-matched: assemble mindie-lease-receipt/1.
    ranked_members = sorted(acquired, key=lambda m: m.planned.node_rank)
    node_receipts: list[LeaseNodeReceipt] = []
    for member in ranked_members:
        r = member.receipt
        node_receipts.append(
            LeaseNodeReceipt(
                host=member.machine.ssh_host,
                host_alias=member.planned.alias,
                container=r.container,
                canonical_host_id=member.planned.canonical_host_id,
                node_rank=member.planned.node_rank,
                nproc_per_node=len(r.allowed_phy_ids),
                role=member.planned.role,
                lease_id=r.lease_id,
                coordination_epoch=r.coordination_epoch,
                fence_token=r.fence_token,
                allowed_phy_ids=r.allowed_phy_ids,
                ascend_rt_visible_devices=r.ascend_rt_visible_devices,
                service_ports=r.service_ports,
            )
        )

    rank0 = node_receipts[0]
    master_addr = rank0.host
    master_port = rank0.service_ports[0] if rank0.service_ports else None
    gang_info = GangTopologyInfo(
        master_addr=master_addr,
        master_port=master_port if master_port is not None else 0,
        nnodes=len(node_receipts),
        node_rank=0,
        nproc_per_node=rank0.nproc_per_node,
    )
    earliest_expiry = min(
        (m.receipt.expires_at for m in ranked_members if m.receipt.expires_at),
        default="",
    )
    return LeaseReceipt(
        schema_version=LEASE_RECEIPT_SCHEMA_VERSION,
        lease_id=gang_id,
        mode="gang",
        state="active",
        owner=owner,
        host=rank0.host,
        host_alias=rank0.host_alias,
        container=rank0.container,
        canonical_host_id=rank0.canonical_host_id,
        coordination_epoch=rank0.coordination_epoch,
        fence_token=rank0.fence_token,
        allowed_phy_ids=rank0.allowed_phy_ids,
        ascend_rt_visible_devices=rank0.ascend_rt_visible_devices,
        service_ports=rank0.service_ports,
        compile_budget=None,
        master_addr=master_addr,
        master_port=master_port,
        nnodes=len(node_receipts),
        node_rank=0,
        gang=gang_info,
        nodes=tuple(node_receipts),
        expires_at=earliest_expiry,
        submission_state="confirmed",
        resources_released=False,
        health_warnings=tuple(w for m in ranked_members for w in m.receipt.health_warnings),
    )


def release_gang_lease(
    receipt: LeaseReceipt,
    *,
    client: HostQueueClient,
    machines: Mapping[str, MachineRecord] | None = None,
    quiet: bool = True,
    timeout_s: float = 5.0,
    retries: int = 2,
) -> tuple[bool, tuple[str, ...]]:
    """Concurrently release every member node lease in an active gang LeaseReceipt."""
    if not receipt.nodes:
        return (True, ())

    members: list[_AcquiredMember] = []
    for node in receipt.nodes:
        rec = (
            machines.get(node.host_alias)
            if machines is not None
            else None
        )
        if rec is None:
            ssh_port = 22
            if ":" in node.canonical_host_id:
                tail = node.canonical_host_id.rsplit(":", 1)[1]
                if tail.isdigit():
                    ssh_port = int(tail)
            rec = MachineRecord(
                alias=node.host_alias,
                ssh_host=node.host,
                ssh_port=ssh_port,
            )
        planned = PlannedNode(
            alias=node.host_alias,
            ssh_host=rec.ssh_host,
            ssh_port=rec.ssh_port,
            canonical_host_id=node.canonical_host_id,
            chip_family=rec.machine_type,
            role="worker",
            node_rank=node.node_rank,
            allowed_phy_ids=node.allowed_phy_ids,
            ascend_rt_visible_devices=node.ascend_rt_visible_devices,
            min_free_hbm_mb=0,
            is_dual_die_aligned=True,
            is_contiguous_pow2=False,
        )
        synthetic_receipt = LeaseReceipt(
            schema_version=LEASE_RECEIPT_SCHEMA_VERSION,
            lease_id=node.lease_id,
            mode="exclusive",
            state="active",
            owner=receipt.owner,
            host=node.host,
            host_alias=node.host_alias,
            container=node.container,
            canonical_host_id=node.canonical_host_id,
            coordination_epoch=node.coordination_epoch,
            fence_token=node.fence_token,
            allowed_phy_ids=node.allowed_phy_ids,
            ascend_rt_visible_devices=node.ascend_rt_visible_devices,
            service_ports=node.service_ports,
            compile_budget=None,
            master_addr=None,
            master_port=None,
            nnodes=1,
            node_rank=node.node_rank,
            gang=None,
            nodes=(),
            expires_at=receipt.expires_at,
            submission_state="confirmed",
            resources_released=False,
        )
        members.append(_AcquiredMember(planned, rec, synthetic_receipt))

    _ = quiet  # Release uses quiet=True for 0s gang teardown.
    unreleased = _rollback_members_concurrently(
        client,
        members,
        retries=retries,
        timeout_s=timeout_s,
    )
    return (len(unreleased) == 0, unreleased)
