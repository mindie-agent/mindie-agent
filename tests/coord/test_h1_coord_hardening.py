# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave H1 TRUE-RED regressions for coord / HostQueue / NPU-SMI parser / fleet probe."""

from __future__ import annotations

import io
import json
import os
import re
import sys
import time
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.coord import host_queue_remote as hqr
from mindie_agent.coord.api import (
    ContainerProvisionSpec,
    HostProbeResult,
    LeaseRequest,
    MachineRecord,
)
from mindie_agent.coord.cli import CoordCliDeps
from mindie_agent.coord.cli import main as coord_main
from mindie_agent.coord.container_provision import provision_container
from mindie_agent.coord.fleet_probe import (
    FLEET_PROBE_SCRIPT,
    _host_result_to_dict,
    parse_fleet_probe_output,
    probe_hosts,
)
from mindie_agent.coord.host_queue_client import (
    HostQueueClient,
    HostQueueError,
    LocalHostQueueTransport,
)
from mindie_agent.coord.lease_index import (
    LeaseIndexEntry,
    default_leases_index_path,
    lookup_lease_entry,
    upsert_lease_entry,
)
from mindie_agent.coord.lease_manager import (
    ManagedLeaseReleaseError,
    RemoteManagedJobBridge,
    resolve_lease_target,
    run_with_managed_lease,
)
from mindie_agent.coord.machines import (
    load_machines,
    machine_from_dict,
    machine_to_dict,
    machine_to_target_spec,
    upsert_machine,
)
from mindie_agent.coord.npu_smi_parser import detect_chip_family, parse_npu_smi
from mindie_agent.core.api import Deadline, ExitCode, FileLock, StateCorruptError
from mindie_agent.core.io import atomic_write_text
from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.remote.api import JobAction, JobLifecycleState, RemoteJobRequest, RemoteJobState
from mindie_agent.remote.ops_exec import remote_job
from mindie_agent.remote.subreaper_daemon import default_run_dir, uds_call
from mindie_agent.remote.target import get_job_state, machines_json_path
from tests.coord.test_coord_gang_container import (
    install_ssh_fault_relay,
    write_queue_probe_commands,
)

_ONE_CARD_A2_SMI = """\
+------------------------------------------------------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     910B2               | OK            | 75.0        40                0    / 0             |
| 0                         | 0000:C1:00.0  | 0           100 / 32768       100  / 65536         |
+===========================+===============+====================================================+
| No running processes found in NPU 0                                                            |
+===========================+===============+====================================================+
"""

_FOUR_CARD_ZERO_HBM_SMI = """\
+------------------------------------------------------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     910B2               | OK            | 75.0        40                0    / 0             |
| 0                         | 0000:C1:00.0  | 0           0   / 0           0    / 0             |
+---------------------------+---------------+----------------------------------------------------+
| 1     910B2               | OK            | 75.0        40                0    / 0             |
| 0                         | 0000:C2:00.0  | 0           0   / 0           0    / 0             |
+---------------------------+---------------+----------------------------------------------------+
| 2     910B2               | OK            | 75.0        40                0    / 0             |
| 0                         | 0000:C3:00.0  | 0           0   / 0           0    / 0             |
+---------------------------+---------------+----------------------------------------------------+
| 3     910B2               | OK            | 75.0        40                0    / 0             |
| 0                         | 0000:C4:00.0  | 0           0   / 0           0    / 0             |
+===========================+===============+====================================================+
| No running processes found in NPU 0..3                                                         |
+===========================+===============+====================================================+
"""


def _make_local_hq(tmp_path: Path, mpath: Path, data_home: Path, hq_dir: Path) -> HostQueueClient:
    hq_dir.mkdir(parents=True, exist_ok=True)
    transport = LocalHostQueueTransport(
        test_hooks={
            "_test_npu_smi_text": _ONE_CARD_A2_SMI,
            "_test_listening_ports": [],
        },
        python_executable=sys.executable,
    )
    reg = load_machines(path=mpath)
    return HostQueueClient(
        registry=reg,
        transport=transport,
        host_state_dir=str(hq_dir),
        data_home=data_home,
    )


# ---------------------------------------------------------------------------
# Item 2: Codex P1 #7 — Foreground `lease run` executes remotely on SSH host
# ---------------------------------------------------------------------------
@pytest.mark.tier1
@pytest.mark.parametrize("stop_failure", ["disconnect", "invalid-receipt"])
def test_h1_foreground_lease_run_executes_remotely_and_stops_before_release(
    tmp_path: Path, loopback_ssh: Path, stop_failure: str,
) -> None:
    data = tmp_path / "data"
    mpath = machines_json_path()
    hq_dir = tmp_path / "hq"
    remote_machine = MachineRecord(alias="a3-remote", ssh_host="192.0.2.5", machine_type="A3")
    upsert_machine(remote_machine, path=mpath)
    upsert_machine(MachineRecord(alias="local-dev", ssh_host="127.0.0.1", machine_type="A2"), path=mpath)
    hq = _make_local_hq(tmp_path, mpath, data, hq_dir)

    # The managed job's on-host helper probes hardware outside the local client's test hooks.
    write_queue_probe_commands(loopback_ssh, _ONE_CARD_A2_SMI)
    fault_path = install_ssh_fault_relay(loopback_ssh)
    job_path = fault_path.with_name("interrupted-job")

    workload = [
        sys.executable, "-c",
        "import os; print(os.environ['ASCEND_RT_VISIBLE_DEVICES']); print(os.environ['MINDIE_LEASE_ID'])",
    ]
    res = run_with_managed_lease("a3-remote", workload, client=hq, data_home=data, cwd=str(tmp_path))
    assert res.ok and res.released
    assert res.stdout.splitlines() == ["0", res.lease.lease_id]
    status = remote_job(RemoteJobRequest(JobAction.STATUS, job_id=res.job_id, target="a3-remote"))
    assert not status.is_error and status.payload["state"] == "completed"
    assert lookup_lease_entry(res.lease.lease_id, data_home=data).released_at

    fault_path.write_text("interrupt", encoding="utf-8")
    with pytest.raises(KeyboardInterrupt):
        run_with_managed_lease("a3-remote", ["sleep", "20"], client=hq, data_home=data, cwd=str(tmp_path))
    stopped_id = job_path.read_text(encoding="utf-8")
    assert get_job_state(stopped_id).state.value == "killed"
    released = hq.status("a3-remote")["leases"]
    assert len(released) == 2 and {lease["state"] for lease in released} == {"released"}

    fault_path.write_text(f"interrupt-{stop_failure}", encoding="utf-8")
    job_path.unlink()
    target = machine_to_target_spec(remote_machine, cwd=str(tmp_path))
    bridge = RemoteManagedJobBridge()
    try:
        with pytest.raises(ManagedLeaseReleaseError) as exc_unc:
            run_with_managed_lease("a3-remote", ["sleep", "20"], client=hq, data_home=data, cwd=str(tmp_path))
        assert int(exc_unc.value.exit_code) == int(ExitCode.UNCERTAIN)
        job_id = job_path.read_text(encoding="utf-8")
        assert exc_unc.value.job_id == job_id
        active = [lease for lease in hq.status("a3-remote")["leases"] if lease["state"] == "active"]
        (lease,) = active
        assert bridge.observe(target, job_id).state == "running"
        assert lookup_lease_entry(lease["lease_id"], data_home=data).released_at is None
    finally:
        fault_path.unlink()
        if job_path.exists():
            bridge.stop(target, job_path.read_text(encoding="utf-8"))

    local = run_with_managed_lease("local-dev", workload, client=hq, data_home=data)
    assert local.ok and local.released
    assert local.stdout.splitlines() == ["0", local.lease.lease_id]


@pytest.mark.tier1
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Requires Linux pathname sockets")
def test_foreground_lease_run_with_deep_remote_home_and_tmpdir(
    tmp_path: Path, loopback_ssh: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = tmp_path / "data"
    machines_path = machines_json_path()
    upsert_machine(MachineRecord(alias="a3-remote", ssh_host="192.0.2.5", machine_type="A3"), path=machines_path)
    hq = _make_local_hq(tmp_path, machines_path, data, tmp_path / "hq")
    write_queue_probe_commands(loopback_ssh, _ONE_CARD_A2_SMI)

    home = tmp_path / ("home-" + "界" * 40)
    remote_tmp = home / "tmp"
    remote_tmp.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("TMPDIR", str(remote_tmp))
    monkeypatch.delenv("MINDIE_SUBREAPER_RUN_DIR", raising=False)
    sock_path = default_run_dir() / "daemon.sock"
    assert len(os.fsencode(sock_path)) >= 108
    assert len(os.fsencode(remote_tmp)) >= 108

    try:
        result = run_with_managed_lease(
            "a3-remote", ("/usr/bin/printenv", "ASCEND_RT_VISIBLE_DEVICES"),
            client=hq, data_home=data, cwd=str(tmp_path), timeout_s=20,
        )
        assert (result.ok, result.released, result.stdout) == (True, True, "0\n")
        assert sock_path.is_socket()
        (lease,) = hq.status("a3-remote")["leases"]
        assert (lease["state"], lease["reason"]) == ("released", "released_clean")
    finally:
        if sock_path.is_socket():
            uds_call(sock_path, {"op": "shutdown"}, timeout_s=2.0)


@pytest.mark.tier1
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Checks the live Linux subreaper anchor")
def test_h1_background_lease_run_anchors_and_releases_through_real_subreaper(
    tmp_path: Path, loopback_ssh: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MINDIE_COORD_SHARED_GROUP", raising=False)
    write_queue_probe_commands(loopback_ssh, _ONE_CARD_A2_SMI)
    data = tmp_path / "data"
    mpath = machines_json_path()
    hq_dir = tmp_path / "hq"
    machine = MachineRecord(alias="a3-remote", ssh_host="192.0.2.5", machine_type="A3")
    upsert_machine(machine, path=mpath)
    hq = _make_local_hq(tmp_path, mpath, data, hq_dir)
    bridge = RemoteManagedJobBridge()
    target = machine_to_target_spec(machine, cwd=str(tmp_path))
    finish = tmp_path / "finish"
    workload = (
        "import os, sys, time\n"
        "from pathlib import Path\n"
        "deadline = time.monotonic() + 15\n"
        "while not Path(sys.argv[1]).exists():\n"
        "    if time.monotonic() >= deadline:\n"
        "        sys.exit('Parent did not unblock the workload')\n"
        "    time.sleep(0.02)\n"
        "print(os.environ['ASCEND_RT_VISIBLE_DEVICES'])\n"
        "print(os.environ['MINDIE_LEASE_ID'])\n"
        "print(os.environ['MINDIE_FENCE_TOKEN'], file=sys.stderr)\n"
    )
    grant = hq.submit_acquire(
        LeaseRequest(host_alias=machine.alias, owner="adoption", requested_devices=(0,), heartbeat_ttl_s=20.5),
        machine=machine,
    )
    result = run_with_managed_lease(
        machine.alias, (sys.executable, "-c", workload, str(finish)),
        lease_id=grant.lease_id, owner="adoption", background=True, client=hq, data_home=data,
        cwd=str(tmp_path), heartbeat_interval_s=0.25, timeout_s=12.5,
    )
    assert (result.lease.lease_id, result.lease.fence_token) == (grant.lease_id, grant.fence_token)
    assert result.job_id is not None
    completed = False
    try:
        assert result.ok and result.background and result.released is False
        job = get_job_state(result.job_id)
        assert job.state is JobLifecycleState.RUNNING
        connection = open_database(hq_dir / "queue.sqlite3", policy=SqlitePolicy(create=False, readonly=True))
        assert connection is not None
        with closing(connection):
            row = connection.execute(
                "SELECT state, fence_token, anchor_host_pid, anchor_start_ticks, anchor_boot_id, anchor_lock_path "
                "FROM leases WHERE lease_id = ?", (result.lease.lease_id,),
            ).fetchone()
        assert row is not None
        state, fence, pid, ticks, boot, lock_path = row
        assert (state, fence) == ("active", result.lease.fence_token)
        assert pid > 0 and ticks > 0 and boot and Path(lock_path).is_file()
        assert hqr.is_anchor_alive({"host_pid": pid, "start_ticks": ticks, "boot_id": boot, "lock_path": lock_path})

        row_heartbeat = hq.status(machine)["leases"][0]["last_heartbeat_at"]
        out = io.StringIO()
        code = coord_main(
            ["lease", "run", machine.alias, "--lease-id", grant.lease_id, "--owner", "adoption",
             "--background", "--json", "--", "true"],
            deps=CoordCliDeps(machines_path=mpath, data_home=data, host_queue_client=hq, stdout=out),
        )
        assert code == 1 and json.loads(out.getvalue())["error_code"] == "anchor_already_live"
        assert len(hq.status(machine)["leases"]) == 1
        stop_at = time.monotonic() + 4
        while hq.status(machine)["leases"][0]["last_heartbeat_at"] <= row_heartbeat:
            assert time.monotonic() < stop_at
            time.sleep(0.05)

        atomic_write_text(finish, "finish\n")
        observation = bridge.wait_with_receipt(target, result.job_id, timeout_s=10)
        completed = observation.state == "completed"
        assert (observation.exit_code, observation.state, observation.drained_clean) == (0, "completed", True)
        stdout, stderr, hooks = observation.stdout, observation.stderr, observation.exit_hooks_receipt
        assert stdout.splitlines() == ["0", result.lease.lease_id]
        assert stderr.splitlines() == [str(result.lease.fence_token)]
        assert hooks is not None and hooks["job_id"] == result.job_id
        (hook,) = hooks["hooks"]
        assert (hook["kind"], hook["status"], hook["effective_quiet"]) == ("hostqueue_release", "ok", True)
        (lease,) = hq.status(machine, lease_id=result.lease.lease_id)["leases"]
        assert lease["state"] == "released" and lease["reason"] == "released_clean"
        db = open_database(hq_dir / "queue.sqlite3", policy=SqlitePolicy(create=False, readonly=True))
        with closing(db):
            event, = db.execute(
                "SELECT detail_json FROM events WHERE lease_id = ? AND action = 'released'",
                (result.lease.lease_id,),
            ).fetchone()
        assert json.loads(event)["quiet"] is hook["effective_quiet"]
    finally:
        if not completed:
            bridge.stop(target, result.job_id)


@pytest.mark.tier1
def test_lease_acquire_reports_pre_dispatch_ssh_refusal(tmp_path: Path, monkeypatch) -> None:
    machines = tmp_path / "cfg" / "machines.json"
    out = io.StringIO()
    ssh = tmp_path / "ssh"
    ssh.write_text(
        "#!/bin/sh\nprintf '%s\\n' 'ssh: connect to host offline port 22: Connection refused' >&2\nexit 255\n",
        encoding="utf-8",
    )
    ssh.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    upsert_machine(MachineRecord(alias="offline", ssh_host="127.0.0.1"), path=machines)
    rc = coord_main(
        ["lease", "acquire", "offline", "--count", "1", "--json"],
        deps=CoordCliDeps(machines_path=machines, data_home=tmp_path / "data", stdout=out),
    )
    report = json.loads(out.getvalue())
    assert rc == ExitCode.PRECONDITION_DENIED
    assert report["error_code"] == "ssh_connect_refused"
    assert report["submission"] == "not_sent"
    assert report["next"]["action"] == "retry_safe"
    assert report["next"]["allow_blind_resubmit"] is True
    assert "offline" in report["next"]["remediation"]


@pytest.mark.tier1
@pytest.mark.parametrize("action", ["acquire", "heartbeat", "release", "reclaim"])
def test_h1_leases_index_lock_contention_does_not_mask_committed_lease(tmp_path: Path, action: str) -> None:
    data = tmp_path / "data"
    mpath = tmp_path / "cfg" / "machines.json"
    upsert_machine(MachineRecord(alias="a2-0", ssh_host="198.51.100.10", machine_type="A2"), path=mpath)
    hq = _make_local_hq(tmp_path, mpath, data, tmp_path / "hq")
    request = LeaseRequest(host_alias="a2-0", owner="tester", requested_count=1, heartbeat_ttl_s=30)
    index = default_leases_index_path(data_home=data)
    index.parent.mkdir(parents=True, exist_ok=True)
    lock = index.with_suffix(".json.lock")

    before = hq.submit_acquire(request) if action != "acquire" else None
    if before is not None:
        (initial,) = hq.status("a2-0", lease_id=before.lease_id)["leases"]
    with FileLock(lock, deadline=Deadline.from_timeout(0.05)):
        if action == "acquire":
            receipt = hq.submit_acquire(request)
        else:
            lease = {"lease_id": before.lease_id, "coordination_epoch": before.coordination_epoch}
            if action == "heartbeat":
                receipt = hq.heartbeat("a2-0", **lease, fence_token=before.fence_token)
            elif action == "release":
                receipt = hq.release("a2-0", **lease, fence_token=before.fence_token, quiet=True)
            else:
                receipt = hq.reclaim("a2-0", **lease, force=True, yes=True)

    assert receipt.submission_state == "confirmed"
    assert receipt.receipt_unconfirmed
    assert receipt.receipt_warning == "local leases_index.json lock contended; remote lease mutation committed"
    (persisted,) = hq.status("a2-0", lease_id=receipt.lease_id)["leases"]
    assert persisted["state"] == receipt.state == ("active" if action in ("acquire", "heartbeat") else "released")
    assert persisted["fence_token"] == receipt.fence_token
    cached = lookup_lease_entry(receipt.lease_id, data_home=data)
    if action == "acquire":
        assert cached is None
    else:
        assert cached.expires_at == before.expires_at and cached.released_at is None
        if action == "heartbeat":
            assert persisted["expires_at"] > initial["expires_at"]


@pytest.mark.tier1
@pytest.mark.skipif(os.name != "posix", reason="POSIX hardware command fixture")
def test_h1_host_queue_wait_loop_and_remote_probes_respect_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    mpath = tmp_path / "cfg" / "machines.json"
    host_state = tmp_path / "hq"
    upsert_machine(MachineRecord(alias="a2-0", ssh_host="203.0.113.10", machine_type="A2"), path=mpath)
    transport = LocalHostQueueTransport(
        test_hooks={"_test_npu_smi_text": _ONE_CARD_A2_SMI, "_test_listening_ports": []},
        python_executable=sys.executable,
    )
    client = HostQueueClient(registry=load_machines(path=mpath), transport=transport, host_state_dir=str(host_state))
    request = LeaseRequest(host_alias="a2-0", owner="tester", requested_count=1)
    occupied = client.submit_acquire(request)
    assert occupied.state == "active"
    calls = transport.call_count
    queued_nowait = client.submit_acquire(request)
    assert queued_nowait.state == "queued" and queued_nowait.fence_token == 0
    assert transport.call_count == calls + 1
    client.release("a2-0", lease_id=queued_nowait.lease_id, coordination_epoch=queued_nowait.coordination_epoch)

    calls = transport.call_count
    waiter = client.submit_acquire(replace(request, wait_s=0.05))
    assert waiter.state == "released" and waiter.fence_token == 0
    assert transport.call_count == calls + 2
    (persisted,) = client.status("a2-0", lease_id=waiter.lease_id)["leases"]
    assert persisted["state"] == "released"
    assert persisted["lease_id"] == waiter.lease_id

    # Run the standalone helper with real device commands. The per-device probe spends the budget.
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    log = tmp_path / "usage-probes"
    monkeypatch.setenv("MINDIE_TEST_USAGE_LOG", str(log))
    smi = tmp_path / "npu-smi"
    smi.write_text(
        f"""#!/bin/sh
if [ "$#" -eq 1 ]; then
  cat <<'SMI'
{_FOUR_CARD_ZERO_HBM_SMI}SMI
else
  printf '%s\\n' "$*" >> "$MINDIE_TEST_USAGE_LOG"
  exec sleep 20
fi
""",
        encoding="utf-8",
    )
    smi.chmod(0o755)
    req = {"action": "housekeep", "protocol_version": 2, "host_state_dir": str(host_state), "budget_s": 0.5}
    t0 = time.monotonic()
    resp = LocalHostQueueTransport(test_hooks={"_test_listening_ports": []}).invoke(
        load_machines(path=mpath).get("a2-0"), payload=client.payload, host_state_dir=str(host_state),
        request=req, timeout_s=2.0,
    )
    assert resp["ok"] and resp["observation_incomplete"]
    assert log.read_text(encoding="utf-8").splitlines() == ["info -t usages -i 0"]
    assert time.monotonic() - t0 < 2.0

    # SQLite lock contention is bounded by the real short request budget.
    writer = open_database(host_state / "queue.sqlite3", policy=SqlitePolicy(create=False))
    with closing(writer):
        writer.execute("BEGIN IMMEDIATE")
        deadline = Deadline.from_timeout(0.05)
        with pytest.raises((hqr.sqlite3.OperationalError, TimeoutError)):
            hqr.handle_request(
                {**req, "budget_s": deadline.remaining_s()}, npu_smi_text=_ONE_CARD_A2_SMI, listening_ports=[],
            )
        assert deadline.remaining_s() < 0.02


# ---------------------------------------------------------------------------
# Item 5: RC3A-COORD-1ARG-HOST-STATE-DIR-001
# ---------------------------------------------------------------------------
@pytest.mark.tier1
def test_h1_one_arg_lease_cli_rebinds_indexed_host_state_dir(tmp_path: Path) -> None:
    """RC3A-COORD-1ARG-HOST-STATE-DIR-001: 1-arg status/heartbeat/release/reclaim uses indexed host_state_dir."""
    cfg = tmp_path / "cfg"
    data = tmp_path / "data"
    mpath = cfg / "machines.json"
    custom_hq_dir = tmp_path / "custom_hq_state"
    default_hq_dir = tmp_path / "default_hq_state"
    custom_hq_dir.mkdir(mode=0o770)
    default_hq_dir.mkdir(mode=0o770)

    upsert_machine(MachineRecord(alias="a2-0", ssh_host="192.0.2.10", machine_type="A2"), path=mpath)
    transport = LocalHostQueueTransport(
        test_hooks={"_test_npu_smi_text": _ONE_CARD_A2_SMI, "_test_listening_ports": []},
        python_executable=sys.executable,
    )
    reg = load_machines(path=mpath)

    # Acquire into custom_hq_dir -> recorded in leases_index.json with host_state_dir=custom_hq_dir
    custom_client = HostQueueClient(
        registry=reg, transport=transport, host_state_dir=str(custom_hq_dir), data_home=data
    )
    rcpt = custom_client.submit_acquire(LeaseRequest(host_alias="a2-0", owner="alice", requested_count=1))
    assert rcpt.state == "active"

    # Now invoke 1-arg CLI with a default client pointing at default_hq_dir (NOT custom_hq_dir!)
    default_client = HostQueueClient(
        registry=reg, transport=transport, host_state_dir=str(default_hq_dir), data_home=data
    )

    def _run_cli(argv: list[str]) -> tuple[int, dict[str, Any]]:
        out, err = io.StringIO(), io.StringIO()
        deps = CoordCliDeps(
            config_home=cfg,
            data_home=data,
            machines_path=mpath,
            host_queue_client=default_client,
            stdout=out,
            stderr=err,
        )
        rc = coord_main(argv, deps=deps)
        return rc, json.loads(out.getvalue())

    rc_st, doc_st = _run_cli(["lease", "status", rcpt.lease_id, "--json"])
    assert rc_st == 0 and doc_st["ok"] is True
    assert len(doc_st["leases"]) == 1 and doc_st["leases"][0]["lease_id"] == rcpt.lease_id

    rc_hb, doc_hb = _run_cli(["lease", "heartbeat", rcpt.lease_id, "--json"])
    assert rc_hb == 0 and doc_hb["receipt"]["state"] == "active"

    rc_rel, doc_rel = _run_cli(["lease", "release", rcpt.lease_id, "--quiet", "--json"])
    assert rc_rel == 0 and doc_rel["receipt"]["state"] == "released"

    # Re-acquire into custom_hq_dir and test 1-arg reclaim
    rcpt2 = custom_client.submit_acquire(LeaseRequest(host_alias="a2-0", owner="alice", requested_count=1))
    rc_rec, doc_rec = _run_cli(["lease", "reclaim", rcpt2.lease_id, "--force", "--yes", "--json"])
    assert rc_rec == 0 and doc_rec["receipt"]["state"] == "released"

    # Crucial invariant: default_hq_dir/queue.sqlite3 MUST NEVER have been initialized!
    assert not (default_hq_dir / "queue.sqlite3").exists()


# ---------------------------------------------------------------------------
# Item 6: RC3A-COORD-PROMOTED-WAITER-FENCE0-002
# ---------------------------------------------------------------------------
@pytest.mark.tier1
def test_h1_promoted_waiter_fence0_refreshes_live_fence_on_heartbeat_and_release(
    tmp_path: Path,
) -> None:
    """RC3A-COORD-PROMOTED-WAITER-FENCE0-002: queued lease promoted to active succeeds even when index had fence_token=0."""
    cfg = tmp_path / "cfg"
    data = tmp_path / "data"
    mpath = cfg / "machines.json"
    hq_dir = tmp_path / "hq_promoted"
    upsert_machine(MachineRecord(alias="a2-0", ssh_host="198.51.100.100", machine_type="A2"), path=mpath)
    hq = _make_local_hq(tmp_path, mpath, data, hq_dir)

    # 1. Lease 1 takes the only NPU; Lease 2 enters queued with fence_token=0 in leases_index.json
    l1 = hq.submit_acquire(LeaseRequest(host_alias="a2-0", owner="alice", requested_count=1))
    l2 = hq.submit_acquire(LeaseRequest(host_alias="a2-0", owner="bob", requested_count=1))
    assert l1.state == "active"
    assert l2.state == "queued" and l2.fence_token == 0
    idx_before = lookup_lease_entry(l2.lease_id, data_home=data)
    assert idx_before is not None and idx_before.fence_token == 0

    # 2. Release Lease 1 (quiet=False triggers scheduling) -> Lease 2 is promoted to active with fence_token >= 2
    #    on remote HostQueue, while local leases_index.json STILL has fence_token=0!
    hq.release("a2-0", lease_id=l1.lease_id, coordination_epoch=l1.coordination_epoch, fence_token=l1.fence_token, quiet=False)
    # Force-keep placeholder 0 in index to simulate stale waiter entry
    upsert_lease_entry(
        LeaseIndexEntry(
            lease_id=l2.lease_id,
            host_alias="a2-0",
            coordination_epoch=l2.coordination_epoch,
            fence_token=0,
            host_state_dir=str(hq_dir),
            npu_ids=(),
            gang_members=(),
            acquired_at=idx_before.acquired_at,
            expires_at=idx_before.expires_at,
            released_at=None,
        ),
        data_home=data,
    )

    # 3. resolve_lease_target MUST NOT return stale placeholder fence_token=0!
    resolved = resolve_lease_target(l2.lease_id, client=hq, registry=load_machines(path=mpath), data_home=data)
    assert resolved.fence_token is not None and resolved.fence_token >= 2

    # Reset index back to fence_token=0 and verify 1-arg CLI `lease heartbeat` AND `lease release` both succeed!
    upsert_lease_entry(
        LeaseIndexEntry(
            lease_id=l2.lease_id,
            host_alias="a2-0",
            coordination_epoch=l2.coordination_epoch,
            fence_token=0,
            host_state_dir=str(hq_dir),
            npu_ids=(),
            gang_members=(),
            acquired_at=idx_before.acquired_at,
            expires_at=idx_before.expires_at,
            released_at=None,
        ),
        data_home=data,
    )

    def _run_cli(argv: list[str]) -> tuple[int, dict[str, Any]]:
        out, err = io.StringIO(), io.StringIO()
        deps = CoordCliDeps(
            config_home=cfg,
            data_home=data,
            machines_path=mpath,
            host_queue_client=hq,
            stdout=out,
            stderr=err,
        )
        rc = coord_main(argv, deps=deps)
        return rc, json.loads(out.getvalue())

    rc_hb, doc_hb = _run_cli(["lease", "heartbeat", l2.lease_id, "--json"])
    assert rc_hb == 0 and doc_hb["receipt"]["state"] == "active"
    assert doc_hb["receipt"]["fence_token"] >= 2

    # Reset index to fence_token=0 once more and verify 1-arg `lease release` also succeeds!
    upsert_lease_entry(
        LeaseIndexEntry(
            lease_id=l2.lease_id,
            host_alias="a2-0",
            coordination_epoch=l2.coordination_epoch,
            fence_token=0,
            host_state_dir=str(hq_dir),
            npu_ids=(),
            gang_members=(),
            acquired_at=idx_before.acquired_at,
            expires_at=idx_before.expires_at,
            released_at=None,
        ),
        data_home=data,
    )
    rc_rel, doc_rel = _run_cli(["lease", "release", l2.lease_id, "--quiet", "--json"])
    assert rc_rel == 0 and doc_rel["receipt"]["state"] == "released"


# ---------------------------------------------------------------------------
# Item 7: RC3A-CTX06-COORD-IPV4-LEAK-001
# ---------------------------------------------------------------------------
@pytest.mark.tier1
def test_h1_no_rfc1918_ipv4_leak_in_canonical_host_id_and_cli_json(tmp_path: Path) -> None:
    """RC3A-CTX06-COORD-IPV4-LEAK-001: public canonical_host_id never exposes raw IPv4/IPv6."""
    registered_ip = "10." + "20.30.40"
    adhoc_ipv4 = "192.168." + "1.99"

    ipv4_re = re.compile(r"\b(?:10|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d{1,3}\.\d{1,3}\b")

    rec = MachineRecord(alias="a3-rack", ssh_host=registered_ip, ssh_port=22)
    assert registered_ip not in rec.canonical_host_id
    assert rec.canonical_host_id.startswith("alias:a3-rack")

    adhoc_ip = MachineRecord(alias=adhoc_ipv4, ssh_host=adhoc_ipv4, ssh_port=2222)
    assert adhoc_ipv4 not in adhoc_ip.canonical_host_id
    assert adhoc_ip.canonical_host_id.startswith("host:")

    ipv6_rec = MachineRecord(alias="2001:db8::1", ssh_host="2001:db8::1", ssh_port=22)
    assert "2001:db8::1" not in ipv6_rec.canonical_host_id
    assert ipv6_rec.canonical_host_id.startswith("host:")

    # fleet_probe._host_result_to_dict redacts even manually supplied IPv4 canonical_host_id
    raw_probe = HostProbeResult(
        alias="a3-rack",
        canonical_host_id=f"{registered_ip}:22",
        reachable=True,
        probed_at="2026-01-01T00:00:00Z",
        latency_ms=10,
    )
    serialized_probe = _host_result_to_dict(raw_probe)
    assert not ipv4_re.search(serialized_probe["canonical_host_id"])

    # CLI `probe --json`, `lease acquire --json`, `host list --json` canonical_host_id leak zero RFC1918 IPv4
    cfg = tmp_path / "cfg"
    data = tmp_path / "data"
    mpath = cfg / "machines.json"
    hq_dir = tmp_path / "hq"
    upsert_machine(rec, path=mpath)
    hq = _make_local_hq(tmp_path, mpath, data, hq_dir)

    def _probe_runner(*_a: Any) -> tuple[int, str, str]:
        return (0, "===NPU_SMI===\n" + _ONE_CARD_A2_SMI + "===NPU_SMI_RC===0\n", "")

    out_probe = io.StringIO()
    deps = CoordCliDeps(
        config_home=cfg,
        data_home=data,
        machines_path=mpath,
        probe_runner=_probe_runner,
        host_queue_client=hq,
        stdout=out_probe,
        stderr=io.StringIO(),
    )
    rc_p = coord_main(["probe", "a3-rack", "--refresh", "--json"], deps=deps)
    assert rc_p == 0
    assert not ipv4_re.search(out_probe.getvalue()), f"probe --json leaked RFC1918 IPv4: {out_probe.getvalue()}"

    out_acq = io.StringIO()
    deps_acq = CoordCliDeps(
        config_home=cfg, data_home=data, machines_path=mpath, host_queue_client=hq,
        stdout=out_acq, stderr=io.StringIO(),
    )
    rc_a = coord_main(["lease", "acquire", "a3-rack", "--count", "1", "--json"], deps=deps_acq)
    assert rc_a == 0
    assert not ipv4_re.search(out_acq.getvalue()), f"lease acquire --json leaked RFC1918 IPv4: {out_acq.getvalue()}"

    out_list = io.StringIO()
    deps_list = CoordCliDeps(
        config_home=cfg, data_home=data, machines_path=mpath, stdout=out_list, stderr=io.StringIO(),
    )
    rc_l = coord_main(["host", "list", "--json"], deps=deps_list)
    assert rc_l == 0
    list_doc = json.loads(out_list.getvalue())
    assert "canonical_host_id" in list_doc["machines"][0]
    assert not ipv4_re.search(list_doc["machines"][0]["canonical_host_id"])


# ---------------------------------------------------------------------------
# Item 8: A-INT-05 — npu_smi_parser string disambiguation & family mapping
# ---------------------------------------------------------------------------
@pytest.mark.tier0
def test_h1_npu_smi_parser_sku_disambiguation_and_a5_aliases() -> None:
    """A-INT-05: normalize Ascend whitespace, A5 aliases, 910B4 32G vs 64G (-1), raw aliases."""
    # 1. Family detection for A5 variants
    for a5_raw in ("910_95", "910_9599", "Ascend 910_9599", "9599", "950dt", "950dt_9581", "950dt_9582", "950pr", "950pr_9579"):
        assert detect_chip_family(a5_raw) == "A5", f"Expected A5 for {a5_raw!r}"

    def _smi_for(name: str, hbm_total: int) -> str:
        return (
            "+------------------------------------------------------------------------------------------------+\n"
            "| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|\n"
            "| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |\n"
            "+===========================+===============+====================================================+\n"
            f"| 0     {name:<19} | OK            | 75.0        40                0    / 0             |\n"
            f"| 0                         | 0000:C1:00.0  | 0           100 / 32768       100  / {hbm_total:<13} |\n"
            "+===========================+===============+====================================================+\n"
        )

    # 2. 910B4 32G vs 64G disambiguation + "Ascend " whitespace normalization
    dev_b4_32 = parse_npu_smi(_smi_for("Ascend 910B4", 32768))[0]
    assert dev_b4_32.chip_family == "A2"
    assert dev_b4_32.soc_name == "Ascend910B4"

    dev_b4_64 = parse_npu_smi(_smi_for("Ascend 910B4", 65536))[0]
    assert dev_b4_64.chip_family == "A2"
    assert dev_b4_64.soc_name == "Ascend910B4-1"

    dev_b4_bare_64 = parse_npu_smi(_smi_for("910B4", 65536))[0]
    assert dev_b4_bare_64.soc_name == "Ascend910B4-1"

    dev_b4_bare_32 = parse_npu_smi(_smi_for("910B4", 32768))[0]
    assert dev_b4_bare_32.soc_name == "Ascend910B4"

    # 3. Raw aliases map to canonical SKUs & chip families
    cases = [
        ("910b2c", 65536, "A2", "Ascend910B2C"),
        ("910_9372", 65536, "A3", "Ascend910_9372"),
        ("910_9381", 65536, "A3", "Ascend910_9381"),
        ("910_9391", 65536, "A3", "Ascend910_9391"),
        ("950dt_9581", 147456, "A5", "Ascend950DT_9581"),
        ("950dt_9582", 98304, "A5", "Ascend950DT_9582"),
        ("950pr_9579", 147456, "A5", "Ascend950PR_9579"),
    ]
    for raw_name, hbm, exp_fam, exp_sku in cases:
        dev = parse_npu_smi(_smi_for(raw_name, hbm))[0]
        assert dev.chip_family == exp_fam, f"{raw_name!r} -> {dev.chip_family!r}"
        assert dev.soc_name == exp_sku, f"{raw_name!r} -> {dev.soc_name!r}"


# ---------------------------------------------------------------------------
# Item 9: A-INT-09 — FLEET_PROBE_SCRIPT CANN_INFO + NPU_TOPO + MachineRecord fields
# ---------------------------------------------------------------------------
@pytest.mark.tier1
def test_h1_fleet_probe_cann_topo_and_machine_record_persistence(tmp_path: Path) -> None:
    """A-INT-09: bounded <=400B 2s CANN_INFO+NPU_TOPO probe & backward-compatible MachineRecord persistence."""
    assert "===CANN_INFO===" in FLEET_PROBE_SCRIPT
    assert "===NPU_TOPO===" in FLEET_PROBE_SCRIPT
    assert "timeout 2 npu-smi info -t topo" in FLEET_PROBE_SCRIPT
    assert len(FLEET_PROBE_SCRIPT.encode("utf-8")) <= 3072
    # Added sections combined must be <= 400 B
    cann_idx = FLEET_PROBE_SCRIPT.index('echo "===CANN_INFO==="')
    added_bytes = len(FLEET_PROBE_SCRIPT[cann_idx:].encode("utf-8"))
    assert added_bytes <= 400, f"Added CANN_INFO + NPU_TOPO exceeded 400 B: {added_bytes}"

    # Backward compatibility: old machines.json without the 4 new fields loads cleanly
    old_rec = machine_from_dict("legacy-node", {"ssh_host": "192.0.2.50", "machine_type": "A2"})
    assert old_rec.cann_version is None
    assert old_rec.driver_ready is None
    assert old_rec.local_images == ()
    assert old_rec.topology_preset_hint is None

    # Parse probe output with CANN_INFO, NPU_TOPO, and DOCKER_PS image
    mpath = tmp_path / "machines.json"
    upsert_machine(MachineRecord(alias="a2-probe", ssh_host="203.0.113.100", machine_type="A2"), path=mpath)
    reg = load_machines(path=mpath)
    rec = reg.get("a2-probe")
    assert rec is not None

    probe_out = (
        "===NPU_SMI===\n"
        + _ONE_CARD_A2_SMI
        + "===NPU_SMI_RC===0\n"
        + "===DOCKER_PS===\n"
        + "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef|mindie-dev|quay.io/ascend/vllm-ascend:v0.9-a2-cann8.1|Up 2 hours\n"
        + "===DOCKER_PS_RC===0\n"
        + "===SYS===\n64\n0.50 0.40 0.30 1/100 99\nMemTotal: 268435456 kB\nMemAvailable: 200000000 kB\n"
        + "===CANN_INFO===\nVersion=8.1.RC1\nDRIVER_READY=1\n"
        + "===NPU_TOPO===\nNPU0  NPU1\nNPU0  X     HCCS\nNPU1  HCCS  X\n"
    )
    parsed = parse_fleet_probe_output(rec, probe_out)
    assert parsed.cann_version == "8.1.RC1"
    assert parsed.driver_ready is True
    assert "quay.io/ascend/vllm-ascend:v0.9-a2-cann8.1" in parsed.local_images
    assert parsed.topology_preset_hint == "a2_standard"

    # probe_hosts persists observed metadata onto MachineRecord in machines.json
    probe_hosts(
        "a2-probe",
        registry=reg,
        runner=lambda *_a: (0, probe_out, ""),
        refresh=True,
        cache_path=tmp_path / "probe_cache.json",
    )
    reloaded = load_machines(path=mpath).get("a2-probe")
    assert reloaded is not None
    assert reloaded.cann_version == "8.1.RC1"
    assert reloaded.driver_ready is True
    assert "quay.io/ascend/vllm-ascend:v0.9-a2-cann8.1" in reloaded.local_images
    assert reloaded.topology_preset_hint == "a2_standard"
    as_dict = machine_to_dict(reloaded)
    assert as_dict["cann_version"] == "8.1.RC1"
    assert as_dict["topology_preset_hint"] == "a2_standard"

    # container_provision consumes persisted rec.cann_version (detecting CANN mismatch before SSH!)
    with pytest.raises(Exception) as exc_cann:
        provision_container(
            ContainerProvisionSpec(
                host_alias="a2-probe",
                image="quay.io/ascend/vllm-ascend:v0.9-a2-cann8.0",
            ),
            registry=load_machines(path=mpath),
            runner=lambda *_a: (_ for _ in ()).throw(AssertionError("Should fail CANN check before SSH")),
            machines_path=mpath,
        )
    assert getattr(exc_cann.value, "error_code", None) == "image_cann_mismatch"



@pytest.mark.parametrize("malformed", [None, {"lease_id": "wrong-row", "host_alias": "a2-0"}])
@pytest.mark.tier1
def test_unreadable_index_preserves_rows_and_requires_complete_target(tmp_path, malformed) -> None:
    data = tmp_path / "data"
    mpath = tmp_path / "machines.json"
    queue_dir = tmp_path / "custom-queue"
    upsert_machine(MachineRecord(alias="a2-0", ssh_host="192.0.2.10"), path=mpath)
    registry = load_machines(path=mpath)
    hq = _make_local_hq(tmp_path, mpath, data, queue_dir)
    admitted = hq.submit_acquire(LeaseRequest(host_alias="a2-0", owner="worker"))
    path = default_leases_index_path(data_home=data)
    doc = json.loads(path.read_text())
    doc["leases"]["different-lease"] = malformed
    original = json.dumps(doc)
    path.write_text(original)

    with pytest.raises(StateCorruptError, match="different-lease"):
        resolve_lease_target(admitted.lease_id, registry=registry, client=hq, data_home=data)
    with pytest.raises(StateCorruptError, match="different-lease"):
        upsert_lease_entry(LeaseIndexEntry(
            lease_id="new-lease", host_alias="a2-0", coordination_epoch=admitted.coordination_epoch,
            fence_token=0, host_state_dir=str(queue_dir),
        ), data_home=data)
    assert path.read_text() == original

    out = io.StringIO()
    code = coord_main(["lease", "status", "a2-0", "--lease-id", admitted.lease_id, "--json"], deps=CoordCliDeps(
        machines_path=mpath, data_home=data, host_queue_client=hq, stdout=out,
    ))
    assert code != ExitCode.OK and json.loads(out.getvalue())["ok"] is False

    target = resolve_lease_target(
        admitted.lease_id, host_alias="a2-0", host_state_dir=str(queue_dir),
        coordination_epoch=admitted.coordination_epoch, fence_token=admitted.fence_token,
        registry=registry, client=hq, data_home=data, purpose="heartbeat",
    )
    assert (target.host_alias, target.host_state_dir, target.fence_token) == (
        "a2-0", str(queue_dir), admitted.fence_token,
    )
    refreshed = hq.heartbeat(
        target.host_alias, lease_id=target.lease_id, coordination_epoch=target.coordination_epoch,
        fence_token=target.fence_token,
    )
    assert refreshed.state == "active"
    assert refreshed.receipt_unconfirmed and path.read_text() == original


@pytest.mark.tier1
def test_promoted_waiter_release_stops_when_live_metadata_is_rejected(tmp_path: Path) -> None:
    data = tmp_path / "data"
    mpath = tmp_path / "machines.json"
    queue_dir = tmp_path / "custom-queue"
    upsert_machine(MachineRecord(alias="a2-0", ssh_host="192.0.2.10"), path=mpath)
    hq = _make_local_hq(tmp_path, mpath, data, queue_dir)
    request = LeaseRequest(host_alias="a2-0", owner="worker")
    owner = hq.submit_acquire(request)
    waiter = hq.submit_acquire(request)
    assert waiter.state == "queued" and waiter.fence_token == 0
    hq.release("a2-0", lease_id=owner.lease_id, coordination_epoch=owner.coordination_epoch,
               fence_token=owner.fence_token, quiet=True)
    (before,) = hq.status("a2-0", lease_id=waiter.lease_id)["leases"]
    assert before["state"] == "active" and before["fence_token"] > 0

    class RejectedStatusTransport:
        def invoke(self, machine, **kwargs):
            if kwargs["request"]["action"] == "status":
                return {"ok": False, "error_code": "protocol_version_unsupported"}
            return hq._transport.invoke(machine, **kwargs)

    denied_client = HostQueueClient(
        registry=load_machines(path=mpath), transport=RejectedStatusTransport(),
        host_state_dir=str(queue_dir), data_home=data,
    )
    out = io.StringIO()
    code = coord_main(["lease", "release", waiter.lease_id, "--quiet", "--json"], deps=CoordCliDeps(
        machines_path=mpath, data_home=data, host_queue_client=denied_client, stdout=out,
    ))
    assert code != ExitCode.OK
    assert json.loads(out.getvalue())["error_code"] == "lease_meta_refresh_failed"
    assert hq.status("a2-0", lease_id=waiter.lease_id)["leases"] == [before]


@pytest.mark.tier1
def test_fleet_scan_reports_incomplete_coverage_before_authoritative_misses(tmp_path: Path) -> None:
    path = tmp_path / "machines.json"
    for alias, host in (("node-a", "192.0.2.10"), ("node-b", "192.0.2.11")):
        upsert_machine(MachineRecord(alias=alias, ssh_host=host), path=path)
    registry = load_machines(path=path)
    real = LocalHostQueueTransport(python_executable=sys.executable)

    class PerHostTransport:
        def invoke(self, machine, *, payload, host_state_dir, request, timeout_s):
            directory = str(tmp_path / machine.alias)
            response = real.invoke(
                machine, payload=payload, host_state_dir=directory,
                request={**request, "host_state_dir": directory}, timeout_s=timeout_s,
            )
            if "host_state_dir" in response:
                response["host_state_dir"] = host_state_dir
            return response

    broken = tmp_path / "node-b" / "queue.sqlite3"
    broken.parent.mkdir()
    broken.write_bytes(b"invalid SQLite file")
    client = HostQueueClient(registry=registry, transport=PerHostTransport(), data_home=tmp_path / "data")
    with pytest.raises(HostQueueError) as incomplete:
        resolve_lease_target("missing", client=client, registry=registry, data_home=tmp_path / "data")
    assert incomplete.value.error_code == "lease_scan_incomplete"
    assert incomplete.value.details["successful_misses"] == 1
    assert "node-b" in incomplete.value.details["host_errors"][0]
    broken.unlink()

    with pytest.raises(HostQueueError) as absent:
        resolve_lease_target("missing", client=client, registry=registry, data_home=tmp_path / "data")
    assert absent.value.error_code == "lease_not_found"


@pytest.mark.parametrize("wire_ok", [None, "true", 1])
@pytest.mark.tier1
def test_lease_status_requires_boolean_ok_before_success(tmp_path, wire_ok) -> None:
    mpath = tmp_path / "machines.json"
    upsert_machine(MachineRecord(alias="a2-0", ssh_host="192.0.2.10"), path=mpath)

    class DamagedStatusTransport(LocalHostQueueTransport):
        def invoke(self, machine, **kwargs):
            result = super().invoke(machine, **kwargs)
            if wire_ok is None:
                del result["ok"]
            else:
                result["ok"] = wire_ok
            return result

    data = tmp_path / "data"
    hq = HostQueueClient(
        registry=load_machines(path=mpath), transport=DamagedStatusTransport(python_executable=sys.executable),
        host_state_dir=str(tmp_path / "queue"), data_home=data,
    )
    out = io.StringIO()
    code = coord_main(["lease", "status", "a2-0", "--json"], deps=CoordCliDeps(
        machines_path=mpath, data_home=data, host_queue_client=hq, stdout=out,
    ))
    assert code == ExitCode.RUNTIME_ERROR
    assert json.loads(out.getvalue())["error_code"] == "host_queue_invalid_response"


@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize("prepared", ["wrong-id", "legacy-tuple", "wrong-state"])
@pytest.mark.tier1
def test_managed_dispatch_requires_matching_typed_preparation(tmp_path, background, prepared) -> None:
    data = tmp_path / "data"
    mpath = tmp_path / "machines.json"
    upsert_machine(MachineRecord(alias="a2-0", ssh_host="192.0.2.10"), path=mpath)
    hq = _make_local_hq(tmp_path, mpath, data, tmp_path / "queue")

    class InvalidPreparation:
        def prepare(self, target, spec):
            if prepared == "legacy-tuple":
                return (spec.job_id, None)
            if prepared == "wrong-id":
                return RemoteJobState("another-job", target.host, JobLifecycleState.PREPARED)
            return RemoteJobState(spec.job_id, target.host, JobLifecycleState.RUNNING)

        def go(self, *_):
            pytest.fail("An invalid preparation must never reach dispatch")

    with pytest.raises(ManagedLeaseReleaseError) as invalid:
        run_with_managed_lease(
            "a2-0", ["python3", "-V"], background=background, client=hq,
            subreaper_bridge=InvalidPreparation(), data_home=data,
        )
    assert invalid.value.error_code == "LEASE_RELEASE_UNCERTAIN"
    assert invalid.value.job_id
    (lease,) = hq.status("a2-0")["leases"]
    assert lease["state"] == "active"


@pytest.mark.tier1
def test_cli_release_held_and_heartbeat_ttl_are_queue_authoritative(tmp_path: Path) -> None:
    data_home = tmp_path / "data"
    path = tmp_path / "machines.json"
    machine = MachineRecord(alias="a2", ssh_host="192.0.2.15")
    upsert_machine(machine, path=path)
    transport = LocalHostQueueTransport(
        test_hooks={"_test_npu_smi_text": _ONE_CARD_A2_SMI, "_test_listening_ports": []},
        python_executable=sys.executable,
    )
    hq = HostQueueClient(
        registry=load_machines(path=path), transport=transport, host_state_dir=str(tmp_path / "queue"),
        data_home=data_home,
    )

    def cli(*args):
        out = io.StringIO()
        code = coord_main(list(args) + ["--json"], deps=CoordCliDeps(
            machines_path=path, data_home=data_home, host_queue_client=hq, stdout=out,
        ))
        return code, json.loads(out.getvalue())

    code, result = cli("lease", "acquire", "a2", "--devices", "0", "--service-port", "auto", "--ttl", "30.25")
    assert code == 0
    granted = result["receipt"]
    lease_id = granted["lease_id"]
    for action, args in (("renew", ("--ttl", "90.375")), ("heartbeat", ())):
        code, result = cli("lease", action, lease_id, *args)
        assert code == 0
        assert result["command"] == "lease heartbeat"
        assert result["receipt"]["fence_token"] == granted["fence_token"]
        assert "." in result["receipt"]["expires_at"]
    code, result = cli("lease", "status", lease_id)
    assert code == 0
    (lease,) = result["leases"]
    assert lease["heartbeat_ttl_s"] == 90.375 and lease["ttl_elapsed"] is False
    assert lease["expires_at"] - lease["last_heartbeat_at"] == 90.375

    transport._test_hooks["_test_listening_ports"] = granted["service_ports"]
    code, result = cli("lease", "release", lease_id, "--quiet")
    assert code == 1 and not result["ok"] and result["error_code"] == "orphaned_busy"
    assert result["receipt"]["resources_released"] is False
    assert result["receipt"]["service_ports"] == granted["service_ports"]
    assert result["receipt"]["busy_evidence"]["ports"] is True
    assert cli("lease", "list", "--active-only")[1]["leases"] == []
    assert cli("lease", "list")[1]["leases"][0]["state"] == "orphaned_busy"

    transport._test_hooks["_test_listening_ports"] = []
    for args in (("--settle",), ("--quiet",)):
        code, result = cli("lease", "release", lease_id, *args)
        assert code == 0 and result["receipt"]["resources_released"] is True
        assert result["receipt"]["fence_token"] == granted["fence_token"]


@pytest.mark.tier1
@pytest.mark.parametrize("missing_evidence", ["drain", "exit_code", "hook", "fence", None])
def test_foreground_requires_positive_cleanup_even_with_terminal_queue(
    tmp_path: Path, missing_evidence: str | None,
) -> None:
    from mindie_agent.coord.lease_manager import ManagedJobObservation

    data = tmp_path / "data"
    path = tmp_path / "machines.json"
    machine = MachineRecord(alias="a2", ssh_host="192.0.2.16")
    upsert_machine(machine, path=path)
    hq = _make_local_hq(tmp_path, path, data, tmp_path / "queue")

    class EvidenceBridge:
        def prepare(self, target, spec):
            assert spec.lease_attachment is None and not spec.exit_hooks
            return RemoteJobState(spec.job_id, target.host, JobLifecycleState.PREPARED)

        def go(self, target, job_id, env, attachment, hooks):
            self.hook = hooks[0]
            self.release = hq.release(
                machine, lease_id=attachment.lease_id, fence_token=attachment.fence_token,
                coordination_epoch=attachment.coordination_epoch,
            )

        def wait_with_receipt(self, target, job_id, *, timeout_s):
            fence = self.release.fence_token + (missing_evidence == "fence")
            hooks = {
                "job_id": job_id, "drained_clean": True,
                "hooks": [{
                    "hook_id": self.hook.hook_id, "kind": "hostqueue_release", "status": "ok",
                    "detail": json.dumps({
                        "ok": True, "host_state_dir": hq.host_state_dir,
                        "coordination_epoch": self.release.coordination_epoch,
                        "lease": {"lease_id": self.release.lease_id, "fence_token": fence, "state": "released"},
                    }),
                }],
            }
            return ManagedJobObservation.from_wire({
                "job_id": job_id, "state": "failed",
                "exit_code": None if missing_evidence == "exit_code" else 7,
                "drained_clean": None if missing_evidence == "drain" else True,
                "exit_hooks_receipt": None if missing_evidence == "hook" else hooks,
            })

    out = io.StringIO()
    code = coord_main(
        ["lease", "run", "a2", "--json", "--", "false"],
        deps=CoordCliDeps(machines_path=path, data_home=data, host_queue_client=hq, stdout=out,
                          subreaper_bridge=EvidenceBridge()),
    )
    result = json.loads(out.getvalue())
    assert result["ok"] is False and result["job_id"]
    assert result["receipt"]["state"] == "active"
    if missing_evidence:
        assert code == 11 and result["error_code"] == "LEASE_RELEASE_UNCERTAIN"
        assert result["released"] is False and result["allow_blind_resubmit"] is False
    else:
        assert code == 1 and result["exit_code"] == 7
        assert result["released"] is True and result["drained_clean"] is True
        assert result["release_receipt"]["resources_released"] is True
