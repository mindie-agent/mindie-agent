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
import os
import sys
import time
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.coord import host_queue_remote as hqr
from mindie_agent.coord.api import LeaseReceipt, LeaseRequest, MachineRecord
from mindie_agent.coord.host_queue_client import HostQueueClient, LocalHostQueueTransport
from mindie_agent.coord.machines import load_machines, upsert_machine
from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.offload.api import OffloadPolicy, WorkloadTier, execute_with_auto_lease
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


def _local_host_queue(
    tmp_path: Path, *machines: MachineRecord, now: float | None = None,
) -> tuple[HostQueueClient, LocalHostQueueTransport]:
    machines_path = tmp_path / "machines.json"
    for machine in machines:
        upsert_machine(machine, path=machines_path)
    hooks = {"_test_npu_smi_text": _SAMPLE_A2_NPU_SMI, "_test_listening_ports": []}
    if now is not None:
        hooks["_test_now"] = now
    transport = LocalHostQueueTransport(test_hooks=hooks, python_executable=sys.executable)
    client = HostQueueClient(
        registry=load_machines(path=machines_path),
        transport=transport,
        host_state_dir=str(tmp_path / "queue"),
        data_home=tmp_path / "coord-data",
    )
    return client, transport


@pytest.mark.tier1
def test_h1_route_workload_t3_validates_live_hostqueue_before_launch(tmp_path: Path) -> None:
    policy = OffloadPolicy(WorkloadTier.T3, "profiler", "capture", requires_npu_lease=True)
    now = 2_000_000_000.0
    client, transport = _local_host_queue(tmp_path, MachineRecord("asc-01", "ascend.example"), now=now)
    receipt = client.submit_acquire(LeaseRequest(
        host_alias="asc-01", owner="alice", mode="exclusive", requested_count=2, heartbeat_ttl_s=120.0,
    ))
    assert receipt.state == "active"
    assert receipt.allowed_phy_ids == (0, 1)
    assert (tmp_path / "queue" / "queue.sqlite3").is_file()

    decision = route_workload(policy, lease_receipt=receipt, host_queue_client=client, now=now)
    assert decision.location == "remote"
    assert decision.lease_injection.lease_id == receipt.lease_id
    assert transport.call_count == 2  # Acquire followed by a live status query.

    for stale_receipt, message in (
        (replace(receipt, fence_token=receipt.fence_token + 1), "fence_token mismatch"),
        (replace(receipt, coordination_epoch="previous-epoch"), "coordination_epoch mismatch"),
        (replace(receipt, allowed_phy_ids=(1, 2), ascend_rt_visible_devices="1,2"), "allowed_phy_ids mismatch"),
    ):
        with pytest.raises(OffloadRoutingError, match=message) as raised:
            route_workload(policy, lease_receipt=stale_receipt, host_queue_client=client, now=now)
        assert raised.value.error_code == "FENCE_MISMATCH"

    # A later expiry in the saved receipt still requires checking the live deadline.
    with pytest.raises(OffloadRoutingError, match="Live HostQueue lease") as expired:
        route_workload(
            policy,
            lease_receipt=replace(receipt, expires_at="2099-01-01T00:00:00Z"),
            host_queue_client=client,
            now=now + 121.0,
        )
    assert expired.value.error_code == "LEASE_EXPIRED"

    released = client.release(
        receipt.host_alias, lease_id=receipt.lease_id, coordination_epoch=receipt.coordination_epoch,
        fence_token=receipt.fence_token, quiet=True,
    )
    assert released.state == "released"
    with pytest.raises(OffloadRoutingError, match="state='released'") as inactive:
        route_workload(policy, lease_receipt=receipt, host_queue_client=client, now=now)
    assert inactive.value.error_code == "LEASE_NOT_ACTIVE"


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
@pytest.mark.skipif(sys.platform != "linux", reason="Requires the Linux fleet probe and POSIX SSH shim")
def test_t3_auto_selects_only_eligible_fleet_host_and_local_never_acquires(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cpu = MachineRecord("a-cpu", "cpu.example")
    npu = MachineRecord("b-ascend", "ascend.example")
    client, transport = _local_host_queue(tmp_path, cpu, npu)
    registry = load_machines(path=tmp_path / "machines.json")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    probe_log = tmp_path / "probed-hosts"
    inventory = tmp_path / "npu-inventory"
    inventory.write_text(_SAMPLE_A2_NPU_SMI, encoding="utf-8")
    for executable, script in (
        ("ssh", """\
for arg do
    [ "$arg" = "-G" ] && exit 0
    target=${command-}
    command=$arg
done
[ "$command" = 'sh -s' ] || exit 2
export OFFLOAD_PROBE_HOST="${target##*@}"
case "$OFFLOAD_PROBE_HOST" in
    cpu.example|ascend.example) ;;
    *) exit 2 ;;
esac
printf '%s\n' "$OFFLOAD_PROBE_HOST" >> "$OFFLOAD_PROBE_LOG"
exec /bin/sh -s
"""),
        ("npu-smi", """\
[ "$OFFLOAD_PROBE_HOST" = 'ascend.example' ] || exit 127
[ "$#" -eq 1 ] && [ "$1" = 'info' ] || exit 1
exec cat "$OFFLOAD_NPU_INVENTORY"
"""),
        ("docker", "exit 127\n"),
    ):
        shim = bin_dir / executable
        shim.write_text("#!/bin/sh\n" + script, encoding="utf-8")
        shim.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir), prepend=os.pathsep)
    monkeypatch.setenv("OFFLOAD_PROBE_LOG", str(probe_log))
    monkeypatch.setenv("OFFLOAD_NPU_INVENTORY", str(inventory))

    local = OffloadPolicy(WorkloadTier.T3, "profiler", "capture", target="local", requires_npu_lease=True)
    with pytest.raises(OffloadRoutingError) as raised:
        execute_with_auto_lease(local, ("capture",), machines=registry, host_queue_client=client)
    assert raised.value.error_code == "T3_LOCAL_TARGET_FORBIDDEN"
    assert not probe_log.exists()
    assert transport.call_count == 0
    assert not (tmp_path / "queue" / "queue.sqlite3").exists()

    class ReachedJobPreparation(Exception):
        pass

    def prepare(target, _spec):
        assert target == npu.alias
        lease, = client.status(npu.alias)["leases"]
        assert lease["state"] == "active"
        assert lease["allowed_phy_ids"] == [0, 1]
        raise ReachedJobPreparation

    def unexpected_go(*_args):
        pytest.fail("The fleet selection test stops at job preparation")

    auto = OffloadPolicy(WorkloadTier.T3, "profiler", "capture", requires_npu_lease=True)
    with pytest.raises(ReachedJobPreparation):
        execute_with_auto_lease(
            auto, ("capture",), machines=registry, count=2, host_queue_client=client,
            prepare_fn=prepare, go_fn=unexpected_go,
        )
    assert sorted(probe_log.read_text(encoding="utf-8").splitlines()) == [npu.ssh_host, cpu.ssh_host]
    lease, = client.status(npu.alias)["leases"]
    assert lease["state"] == "released"
