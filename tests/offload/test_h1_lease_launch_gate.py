# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave H1 TRUE-RED regressions for Codex P0 #1: stale NPU lease launch gate."""

from __future__ import annotations

import json
import time
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.coord import host_queue_remote as hqr
from mindie_agent.coord.api import LeaseReceipt
from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.offload.api import OffloadPolicy, WorkloadTier
from mindie_agent.offload.router import (
    OffloadRoutingError,
    parse_lease_receipt,
    route_workload,
)

_SAMPLE_A2_NPU_SMI = """\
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
+===========================+===============+====================================================+
| No running processes found in NPU 0..2                                                         |
+===========================+===============+====================================================+
"""


def _base_lease_dict(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "schema_version": "mindie-lease-receipt/1",
        "lease_id": "lease-h1-gate-01",
        "mode": "exclusive",
        "state": "active",
        "owner": "alice",
        "host": "asc-01",
        "host_alias": "asc-01",
        "container": "mindie-alice",
        "canonical_host_id": "alias:asc-01:22",
        "coordination_epoch": "ep-h1-001",
        "fence_token": 7,
        "allowed_phy_ids": [0, 1],
        "ascend_rt_visible_devices": "0,1",
        "service_ports": [30001],
        "expires_at": "2099-01-01T00:00:00Z",
    }
    data.update(overrides)
    return data


@pytest.mark.tier0
def test_h1_parse_lease_receipt_rejects_expired_and_inactive_receipts() -> None:
    """Codex P0 #1: saved lease receipts with past expires_at or non-active state MUST fail fast."""
    # 1. Past ISO-8601 expires_at -> LEASE_EXPIRED
    expired_iso = _base_lease_dict(expires_at="2020-01-01T00:00:00Z")
    with pytest.raises(OffloadRoutingError) as exc_iso:
        parse_lease_receipt(expired_iso)
    assert exc_iso.value.error_code == "LEASE_EXPIRED"

    # 2. Past numeric epoch expires_at -> LEASE_EXPIRED
    expired_num = _base_lease_dict(expires_at=time.time() - 60.0)
    with pytest.raises(OffloadRoutingError) as exc_num:
        parse_lease_receipt(expired_num)
    assert exc_num.value.error_code == "LEASE_EXPIRED"

    # 3. Saved state="expired" -> LEASE_EXPIRED
    with pytest.raises(OffloadRoutingError) as exc_st_exp:
        parse_lease_receipt(_base_lease_dict(state="expired"))
    assert exc_st_exp.value.error_code == "LEASE_EXPIRED"

    # 4. Saved state="released" / "queued" -> LEASE_NOT_ACTIVE
    for bad_state in ("released", "queued", "orphaned_busy"):
        with pytest.raises(OffloadRoutingError) as exc_st:
            parse_lease_receipt(_base_lease_dict(state=bad_state))
        assert exc_st.value.error_code == "LEASE_NOT_ACTIVE"

    # 5. Valid future active LeaseReceipt passes
    lr = LeaseReceipt(
        schema_version="mindie-lease-receipt/1",
        lease_id="lease-h1-valid",
        mode="exclusive",
        state="active",
        owner="alice",
        host="asc-01",
        host_alias="asc-01",
        container=None,
        canonical_host_id="alias:asc-01:22",
        coordination_epoch="ep-h1-001",
        fence_token=7,
        allowed_phy_ids=(0, 1),
        ascend_rt_visible_devices="0,1",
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
    inj = parse_lease_receipt(lr)
    assert inj.lease_id == "lease-h1-valid"


@pytest.mark.tier0
def test_h1_route_workload_t3_validates_live_hostqueue_before_launch() -> None:
    """Codex P0 #1: T3 routing MUST verify live HostQueue state, epoch, fence, phy_ids, and expiry."""
    policy_t3 = OffloadPolicy(
        tier=WorkloadTier.T3,
        command_domain="profiler",
        command_name="capture",
        requires_npu_lease=True,
    )
    receipt = _base_lease_dict()
    now_ts = 2_000_000_000.0

    class _FakeHqStatusClient:
        def __init__(self, status_resp: dict[str, Any]) -> None:
            self._resp = status_resp
            self.calls: list[tuple[str, str | None]] = []

        def status(
            self,
            host: str,
            *,
            lease_id: str | None = None,
            timeout_s: float = 15.0,
        ) -> dict[str, Any]:
            del timeout_s
            self.calls.append((host, lease_id))
            return self._resp

    # 1. Matching active live lease passes
    ok_client = _FakeHqStatusClient(
        {
            "ok": True,
            "initialized": True,
            "coordination_epoch": "ep-h1-001",
            "leases": [
                {
                    "lease_id": "lease-h1-gate-01",
                    "state": "active",
                    "fence_token": 7,
                    "allowed_phy_ids": [0, 1],
                    "expires_at": now_ts + 120.0,
                }
            ],
        }
    )
    decision = route_workload(
        policy_t3,
        lease_receipt=receipt,
        host_queue_client=ok_client,
        now=now_ts,
    )
    assert decision.location == "remote"
    assert ok_client.calls == [("asc-01", "lease-h1-gate-01")]

    # 2. Live state released -> LEASE_NOT_ACTIVE
    released_client = _FakeHqStatusClient(
        {
            "ok": True,
            "initialized": True,
            "coordination_epoch": "ep-h1-001",
            "leases": [
                {
                    "lease_id": "lease-h1-gate-01",
                    "state": "released",
                    "fence_token": 7,
                    "allowed_phy_ids": [0, 1],
                    "expires_at": now_ts + 120.0,
                }
            ],
        }
    )
    with pytest.raises(OffloadRoutingError) as exc_rel:
        route_workload(policy_t3, lease_receipt=receipt, host_queue_client=released_client, now=now_ts)
    assert exc_rel.value.error_code == "LEASE_NOT_ACTIVE"

    # 3. Live lease expired (expires_at <= now) -> LEASE_EXPIRED
    expired_client = _FakeHqStatusClient(
        {
            "ok": True,
            "initialized": True,
            "coordination_epoch": "ep-h1-001",
            "leases": [
                {
                    "lease_id": "lease-h1-gate-01",
                    "state": "active",
                    "fence_token": 7,
                    "allowed_phy_ids": [0, 1],
                    "expires_at": now_ts - 5.0,
                }
            ],
        }
    )
    with pytest.raises(OffloadRoutingError) as exc_exp:
        route_workload(policy_t3, lease_receipt=receipt, host_queue_client=expired_client, now=now_ts)
    assert exc_exp.value.error_code == "LEASE_EXPIRED"

    # 4. Live fence_token mismatch -> FENCE_MISMATCH
    fence_client = _FakeHqStatusClient(
        {
            "ok": True,
            "initialized": True,
            "coordination_epoch": "ep-h1-001",
            "leases": [
                {
                    "lease_id": "lease-h1-gate-01",
                    "state": "active",
                    "fence_token": 99,
                    "allowed_phy_ids": [0, 1],
                    "expires_at": now_ts + 120.0,
                }
            ],
        }
    )
    with pytest.raises(OffloadRoutingError) as exc_fence:
        route_workload(policy_t3, lease_receipt=receipt, host_queue_client=fence_client, now=now_ts)
    assert exc_fence.value.error_code == "FENCE_MISMATCH"

    # 5. Live coordination_epoch mismatch -> FENCE_MISMATCH
    epoch_client = _FakeHqStatusClient(
        {
            "ok": True,
            "initialized": True,
            "coordination_epoch": "ep-different",
            "leases": [
                {
                    "lease_id": "lease-h1-gate-01",
                    "state": "active",
                    "fence_token": 7,
                    "allowed_phy_ids": [0, 1],
                    "expires_at": now_ts + 120.0,
                }
            ],
        }
    )
    with pytest.raises(OffloadRoutingError) as exc_ep:
        route_workload(policy_t3, lease_receipt=receipt, host_queue_client=epoch_client, now=now_ts)
    assert exc_ep.value.error_code == "FENCE_MISMATCH"

    # 6. Live allowed_phy_ids reassigned -> FENCE_MISMATCH
    phy_client = _FakeHqStatusClient(
        {
            "ok": True,
            "initialized": True,
            "coordination_epoch": "ep-h1-001",
            "leases": [
                {
                    "lease_id": "lease-h1-gate-01",
                    "state": "active",
                    "fence_token": 7,
                    "allowed_phy_ids": [2, 3],
                    "expires_at": now_ts + 120.0,
                }
            ],
        }
    )
    with pytest.raises(OffloadRoutingError) as exc_phy:
        route_workload(policy_t3, lease_receipt=receipt, host_queue_client=phy_client, now=now_ts)
    assert exc_phy.value.error_code == "FENCE_MISMATCH"


@pytest.mark.tier0
def test_h1_subreaper_lease_attachment_carries_anchor_fields() -> None:
    """Codex P0 #1: subreaper lease_attachment payload carries all anchor gate fields incl. allowed_phy_ids."""
    from mindie_agent.offload import router

    assert hasattr(router, "build_subreaper_lease_attachment")
    inj = parse_lease_receipt(_base_lease_dict())
    att = router.build_subreaper_lease_attachment(inj, host_state_dir="/var/tmp/custom-hq")
    for key in (
        "host_queue_script",
        "db_path",
        "host_state_dir",
        "lease_id",
        "coordination_epoch",
        "fence_token",
        "allowed_phy_ids",
        "expected_phy_ids",
    ):
        assert key in att, f"Missing required lease_attachment key {key!r}"
    assert att["host_state_dir"] == "/var/tmp/custom-hq"
    assert att["db_path"] == "/var/tmp/custom-hq/queue.sqlite3"
    assert att["host_queue_script"].startswith("/var/tmp/custom-hq/scripts/hq-")
    assert att["lease_id"] == "lease-h1-gate-01"
    assert att["coordination_epoch"] == "ep-h1-001"
    assert att["fence_token"] == 7
    assert list(att["allowed_phy_ids"]) == [0, 1]
    assert list(att["expected_phy_ids"]) == [0, 1]


@pytest.mark.tier1
def test_h1_host_queue_remote_anchor_verifies_devices_and_refreshes_heartbeat(tmp_path: Path) -> None:
    """Codex P0 #1: host_queue_remote anchor/heartbeat verifies expected_phy_ids and optional refresh_heartbeat."""
    sdir = tmp_path / "hq_anchor"
    sdir.mkdir(mode=0o770)
    db_path = str(sdir / "queue.sqlite3")

    acq = hqr.handle_request(
        {
            "protocol_version": 2,
            "action": "submit-acquire",
            "host_state_dir": str(sdir),
            "db_path": db_path,
            "owner": "alice",
            "mode": "exclusive",
            "requested_count": 2,
            "heartbeat_ttl_s": 100.0,
            "expected_epoch": "auto",
        },
        now=1000.0,
        npu_smi_text=_SAMPLE_A2_NPU_SMI,
        listening_ports=[],
    )
    assert acq["ok"] is True
    ep = acq["coordination_epoch"]
    lease = acq["lease"]
    lid = lease["lease_id"]
    ft = lease["fence_token"]
    phys = lease["allowed_phy_ids"]
    assert phys == [0, 1]
    assert lease["expires_at"] == pytest.approx(1100.0)

    # 1. Anchor with mismatched expected_phy_ids -> device_mismatch
    bad_anc = hqr.handle_request(
        {
            "protocol_version": 2,
            "action": "anchor",
            "host_state_dir": str(sdir),
            "db_path": db_path,
            "lease_id": lid,
            "expected_epoch": ep,
            "fence_token": ft,
            "expected_phy_ids": [1, 2],
            "anchor": {"host_pid": 4242, "lock_path": str(sdir / "job.lock")},
        },
        now=1020.0,
    )
    assert bad_anc["ok"] is False
    assert bad_anc["error_code"] == "device_mismatch"

    # 2. Heartbeat with mismatched expected_phy_ids -> device_mismatch
    bad_hb = hqr.handle_request(
        {
            "protocol_version": 2,
            "action": "heartbeat",
            "host_state_dir": str(sdir),
            "db_path": db_path,
            "lease_id": lid,
            "expected_epoch": ep,
            "fence_token": ft,
            "expected_phy_ids": [0, 2],
        },
        now=1025.0,
    )
    assert bad_hb["ok"] is False
    assert bad_hb["error_code"] == "device_mismatch"

    # 3. Anchor with matching expected_phy_ids AND refresh_heartbeat=True writes anchor & renews expires_at
    ok_anc = hqr.handle_request(
        {
            "protocol_version": 2,
            "action": "anchor",
            "host_state_dir": str(sdir),
            "db_path": db_path,
            "lease_id": lid,
            "expected_epoch": ep,
            "fence_token": ft,
            "expected_phy_ids": [0, 1],
            "refresh_heartbeat": True,
            "anchor": {"host_pid": 4242, "lock_path": str(sdir / "job.lock")},
        },
        now=1050.0,
    )
    assert ok_anc["ok"] is True
    assert ok_anc["lease"]["expires_at"] == pytest.approx(1150.0)

    # 4. Anchor after renewed expires_at -> lease_expired
    late_anc = hqr.handle_request(
        {
            "protocol_version": 2,
            "action": "anchor",
            "host_state_dir": str(sdir),
            "db_path": db_path,
            "lease_id": lid,
            "expected_epoch": ep,
            "fence_token": ft,
            "expected_phy_ids": [0, 1],
            "refresh_heartbeat": True,
            "anchor": {"host_pid": 4242, "lock_path": str(sdir / "job.lock")},
        },
        now=1151.0,
    )
    assert late_anc["ok"] is False
    assert late_anc["error_code"] == "lease_expired"
    _ = json.dumps(ok_anc)


@pytest.mark.tier0
@pytest.mark.parametrize("expiry", [None, "", "   ", float("nan"), float("inf"), "NaN", "Infinity"])
def test_saved_lease_requires_finite_expiry(tmp_path: Path, expiry: object) -> None:
    saved = tmp_path / "lease.json"
    receipt = _base_lease_dict()
    if expiry is None:
        del receipt["expires_at"]
    else:
        receipt["expires_at"] = expiry
    saved.write_text(json.dumps(receipt), encoding="utf-8")
    policy = OffloadPolicy(WorkloadTier.T3, "profiler", "capture", requires_npu_lease=True)

    with pytest.raises(OffloadRoutingError, match="expires_at") as raised:
        route_workload(policy, lease_receipt=saved)
    assert raised.value.error_code == "INVALID_LEASE_RECEIPT"


@pytest.mark.tier0
@pytest.mark.parametrize("placement", [
    {"container": True},
    {"container": " "},
    {"gang": []},
    {"gang": {}},
    {"master_addr": 123},
    {"master_port": 0},
    {"local_rank": -1},
    {"exit_hook_timeout_ms": 0},
    {"exit_hook_timeout_ms": -10},
    {"nnodes": 1, "gang": {
        "nnodes": 2, "node_rank": 1, "nproc_per_node": 2,
        "master_addr": "rendezvous.example", "master_port": 29500,
    }},
])
def test_invalid_lease_placement_blocks_routing(placement: dict) -> None:
    policy = OffloadPolicy(WorkloadTier.T3, "profiler", "capture", requires_npu_lease=True)
    with pytest.raises(OffloadRoutingError) as raised:
        route_workload(policy, lease_receipt=_base_lease_dict(**placement))
    assert raised.value.error_code == "INVALID_LEASE_RECEIPT"


@pytest.mark.tier0
def test_lease_routes_consistent_canonical_gang_topology() -> None:
    topology = {
        "nnodes": 2, "node_rank": 1, "nproc_per_node": 2,
        "master_addr": "rendezvous.example", "master_port": 29500,
    }
    policy = OffloadPolicy(WorkloadTier.T3, "profiler", "capture", requires_npu_lease=True)
    decision = route_workload(policy, lease_receipt=_base_lease_dict(gang=topology, **topology))
    assert decision.target_container == "mindie-alice"
    env = dict(decision.lease_injection.env_overrides())
    assert env["NNODES"] == "2" and env["NODE_RANK"] == "1"
    assert env["MASTER_ADDR"] == "rendezvous.example" and env["MASTER_PORT"] == "29500"


@pytest.mark.tier0
@pytest.mark.parametrize("callback_value", [None, True, False, "active", [], object()])
def test_t3_callback_must_return_hostqueue_status(callback_value: object) -> None:
    policy = OffloadPolicy(WorkloadTier.T3, "profiler", "capture", requires_npu_lease=True)
    with pytest.raises(OffloadRoutingError) as raised:
        route_workload(policy, lease_receipt=_base_lease_dict(), lease_validator=lambda _: callback_value)
    assert raised.value.error_code == "LEASE_NOT_ACTIVE"


@pytest.mark.tier1
def test_t3_route_requires_expiry_and_epoch_in_real_queue_status(tmp_path: Path) -> None:
    state = tmp_path / "queue"
    state.mkdir(mode=0o770)
    request = {
        "protocol_version": 2,
        "host_state_dir": str(state),
        "db_path": str(state / "queue.sqlite3"),
    }
    now = 1700000000.0
    acquired = hqr.handle_request(
        {**request, "action": "submit-acquire", "owner": "alice", "mode": "exclusive",
         "requested_count": 2, "expected_epoch": "auto"},
        now=now, npu_smi_text=_SAMPLE_A2_NPU_SMI, listening_ports=[],
    )
    db_path = Path(request["db_path"])
    # Header bytes 18 and 19 record the write and read format before opening another connection.
    with db_path.open("rb") as database:
        database.seek(18)
        assert database.read(2) == b"\x02\x02"
    queue_connection = open_database(db_path, policy=SqlitePolicy(create=False))
    assert queue_connection is not None
    with closing(queue_connection) as connection:
        mode = connection.execute("PRAGMA journal_mode").fetchone()
        assert mode[0].lower() == "wal"
    live_lease = acquired["lease"]
    receipt = _base_lease_dict(
        lease_id=live_lease["lease_id"], coordination_epoch=acquired["coordination_epoch"],
        fence_token=live_lease["fence_token"], expires_at=live_lease["expires_at"],
    )
    live = hqr.handle_request(
        {**request, "action": "status", "lease_id": live_lease["lease_id"]}, now=now,
    )
    policy = OffloadPolicy(WorkloadTier.T3, "profiler", "capture", requires_npu_lease=True)

    def route(status):
        return route_workload(policy, lease_receipt=receipt, now=now, lease_validator=lambda _: status)

    assert route(live).lease_injection.lease_id == live_lease["lease_id"]
    for epoch in (None, "", "  ", "previous-epoch"):
        altered = dict(live)
        if epoch is None:
            del altered["coordination_epoch"]
        else:
            altered["coordination_epoch"] = epoch
        with pytest.raises(OffloadRoutingError) as raised:
            route(altered)
        assert raised.value.error_code == ("FENCE_MISMATCH" if epoch == "previous-epoch" else "LEASE_EPOCH_UNCONFIRMED")

    for expiry in (None, "", float("nan"), float("inf")):
        altered_lease = dict(live["leases"][0])
        if expiry is None:
            del altered_lease["expires_at"]
        else:
            altered_lease["expires_at"] = expiry
        with pytest.raises(OffloadRoutingError) as raised:
            route({**live, "leases": [altered_lease]})
        assert raised.value.error_code == "LEASE_EXPIRY_UNCONFIRMED"


@pytest.mark.tier1
def test_t3_auto_selects_only_eligible_fleet_host_and_local_never_acquires(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mindie_agent.coord import fleet_probe
    from mindie_agent.coord.api import MachineRecord
    from mindie_agent.coord.machines import load_machines, upsert_machine
    from mindie_agent.offload.executor import execute_with_auto_lease

    machines_path = tmp_path / "machines.json"
    cpu = MachineRecord("a-cpu", "cpu.example")
    npu = MachineRecord("b-ascend", "ascend.example")
    for machine in (cpu, npu):
        upsert_machine(machine, path=machines_path)
    registry = load_machines(path=machines_path)
    probes = []
    attempts = []

    def transport(machine, _script, _timeout, _cancel):
        probes.append(machine.alias)
        npu_info = _SAMPLE_A2_NPU_SMI if machine.alias == npu.alias else "npu-smi missing"
        npu_rc = 0 if machine.alias == npu.alias else 127
        return 0, (
            f"===NPU_SMI===\n{npu_info}\n===NPU_SMI_RC==={npu_rc}\n"
            "===SYS===\n32\n0.50 0.40 0.30 1/100 10\n"
            "MemTotal: 67108864 kB\nMemAvailable: 33554432 kB\n"
        ), ""

    class ReachedLeaseAcquisition(Exception):
        pass

    def acquire(**request):
        attempts.append(request)
        raise ReachedLeaseAcquisition

    monkeypatch.setattr(fleet_probe, "run_probe_via_ssh", transport)

    local = OffloadPolicy(WorkloadTier.T3, "profiler", "capture", target="local", requires_npu_lease=True)
    with pytest.raises(OffloadRoutingError) as raised:
        execute_with_auto_lease(local, ("capture",), machines=registry, acquire_lease_fn=acquire)
    assert raised.value.error_code == "T3_LOCAL_TARGET_FORBIDDEN"
    assert attempts == probes == []

    auto = OffloadPolicy(WorkloadTier.T3, "profiler", "capture", requires_npu_lease=True)
    with pytest.raises(ReachedLeaseAcquisition):
        execute_with_auto_lease(auto, ("capture",), machines=registry, count=2, acquire_lease_fn=acquire)
    assert sorted(probes) == [cpu.alias, npu.alias]
    assert [request["host_alias"] for request in attempts] == [npu.alias]
