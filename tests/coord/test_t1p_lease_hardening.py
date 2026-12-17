# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""TRACK1-FINAL-POLISH regressions for H1H2 P1-2, P1-3, P1-4, P2-3, and P2-4 in coord/*."""

from __future__ import annotations

import json
import os
import shlex
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.coord import host_queue_remote as hqr
from mindie_agent.coord.api import ContainerBinding, LeaseRequest, MachineRecord
from mindie_agent.coord.host_queue_client import (
    HostQueueClient,
    HostQueueError,
    LocalHostQueueTransport,
    SshHostQueueTransport,
    load_host_queue_payload,
)
from mindie_agent.coord.lease_manager import (
    ManagedJobObservation,
    ManagedLeaseReleaseError,
    RemoteManagedJobBridge,
    run_with_managed_lease,
)
from mindie_agent.coord.machines import load_machines, upsert_machine
from mindie_agent.core.api import Deadline, ExitCode, OutcomeState, ProcessSpec, run_owned
from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.remote.api import (
    ContainerMode,
    JobLifecycleState,
    RemoteJobState,
    SubreaperStartSpec,
    TargetSpec,
)
from mindie_agent.remote.ops_exec import go_gated_job, prepare_gated_job
from mindie_agent.remote.target import machines_json_path, resolve_target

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


def _make_local_hq(tmp_path: Path, mpath: Path, data_home: Path, hq_dir: Path) -> HostQueueClient:
    hq_dir.mkdir(parents=True, exist_ok=True)
    transport = LocalHostQueueTransport(
        test_hooks={"_test_npu_smi_text": _ONE_CARD_A2_SMI, "_test_listening_ports": []},
        python_executable=sys.executable,
    )
    return HostQueueClient(
        registry=load_machines(path=mpath),
        transport=transport,
        host_state_dir=str(hq_dir),
        data_home=data_home,
    )


# ---------------------------------------------------------------------------
# H1H2 P1-2: Post-lock clock & live-anchor conflict rejection in host_queue_remote
# ---------------------------------------------------------------------------
@pytest.mark.tier1
def test_t1p_p1_2_anchor_reads_clock_after_write_lock_and_never_revives_expired_lease(
    tmp_path: Path,
) -> None:
    """H1H2 P1-2a: Anchor waiting on SQLite write lock past expiry MUST fail lease_expired."""
    sdir = tmp_path / "hq_lock_clock"
    sdir.mkdir(mode=0o770)
    db_path = str(sdir / "queue.sqlite3")

    t0 = time.time()
    acq = hqr.handle_request(
        {
            "protocol_version": 2,
            "action": "submit-acquire",
            "host_state_dir": str(sdir),
            "db_path": db_path,
            "owner": "alice",
            "mode": "exclusive",
            "requested_count": 1,
            "heartbeat_ttl_s": 0.25,
            "expected_epoch": "auto",
        },
        now=t0,
        npu_smi_text=_ONE_CARD_A2_SMI,
        listening_ports=[],
    )
    assert acq["ok"] is True
    ep = acq["coordination_epoch"]
    lid = acq["lease"]["lease_id"]
    ft = int(acq["lease"]["fence_token"])

    # Hold BEGIN IMMEDIATE across expires_at (t0 + 0.25s) while anchor starts BEFORE expiry!
    lock_held = threading.Event()
    release_lock = threading.Event()

    def _holder() -> None:
        conn = open_database(db_path, policy=SqlitePolicy(create=False))
        assert conn is not None
        try:
            conn.execute("BEGIN IMMEDIATE;")
            lock_held.set()
            release_lock.wait(timeout=3.0)
            conn.execute("COMMIT;")
        finally:
            conn.close()

    th = threading.Thread(target=_holder, daemon=True)
    th.start()
    assert lock_held.wait(timeout=2.0)

    result_box: dict[str, Any] = {}

    def _anchor_waiter() -> None:
        result_box["resp"] = hqr.handle_request(
            {
                "protocol_version": 2,
                "action": "anchor",
                "host_state_dir": str(sdir),
                "db_path": db_path,
                "lease_id": lid,
                "expected_epoch": ep,
                "fence_token": ft,
                "refresh_heartbeat": True,
                "anchor": {"host_pid": os.getpid(), "lock_path": str(sdir / "job1.lock")},
            }
        )

    anchor_thread = threading.Thread(target=_anchor_waiter, daemon=True)
    anchor_thread.start()
    # Sleep past expires_at (0.25s) BEFORE releasing the SQLite write lock!
    time.sleep(0.40)
    release_lock.set()
    th.join(timeout=3.0)
    anchor_thread.join(timeout=3.0)

    resp = result_box["resp"]
    assert resp["ok"] is False, f"Anchor revived expired lease after waiting on lock: {resp}"
    assert resp["error_code"] == "lease_expired"


@pytest.mark.tier1
def test_host_queue_serializes_two_writer_processes_without_losing_leases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MINDIE_COORD_SHARED_GROUP", raising=False)
    db_dir = tmp_path / "hq"
    db_path = db_dir / "queue.sqlite3"
    common = {"protocol_version": 2, "host_state_dir": str(db_dir), "db_path": str(db_path)}

    def request(action, **fields):
        result = hqr.handle_request(
            {**common, **fields, "action": action}, npu_smi_text=_ONE_CARD_A2_SMI, listening_ports=[],
        )
        assert result["ok"] is True, result
        return result

    epoch = request("housekeep")["coordination_epoch"]
    worker = """\
import json
import sys
from pathlib import Path

from mindie_agent.coord import host_queue_remote as hqr
from mindie_agent.core.io import atomic_write_text

config = json.load(sys.stdin)
ready = Path(config["ready"])
open_database = hqr.open_database

def observe_write(*args, **kwargs):
    connection = open_database(*args, **kwargs)
    assert connection is not None

    def observe_begin(statement):
        if statement == "BEGIN IMMEDIATE;":
            atomic_write_text(ready, "attempted BEGIN IMMEDIATE\\n")

    if not ready.exists():
        connection.set_trace_callback(observe_begin)
    return connection

hqr.open_database = observe_write
for lease_id in config["lease_ids"]:
    result = hqr.handle_request(
        {**config["request"], "lease_id": lease_id},
        npu_smi_text=config["npu_smi"], listening_ports=[],
    )
    assert result["ok"] is True, result
    print(json.dumps(result), flush=True)
"""
    groups = [[f"writer-{writer_id}-{index}" for index in range(12)] for writer_id in range(2)]
    ready_files = [tmp_path / f"ready-{writer_id}" for writer_id in range(2)]
    port = 30017
    repo_root = Path(__file__).resolve().parents[2]

    def run_worker(ready: Path, lease_ids: list[str]):
        return run_owned(ProcessSpec(
            argv=(sys.executable, "-B", "-c", worker),
            cwd=repo_root,
            env_unset=("PYTHONPATH",),
            stdin_bytes=json.dumps({
                "ready": str(ready), "lease_ids": lease_ids, "npu_smi": _ONE_CARD_A2_SMI,
                "request": {
                    **common, "action": "submit-acquire", "requested_count": 1,
                    "expected_epoch": epoch, "requested_ports": [port],
                },
            }).encode("utf-8"),
            deadline=Deadline.from_timeout(15, cleanup_grace_s=0),
        ))

    lock = open_database(db_path, policy=SqlitePolicy(create=False))
    assert lock is not None
    with ThreadPoolExecutor(max_workers=2) as pool:
        with closing(lock):
            lock.execute("BEGIN IMMEDIATE;")
            pending = [pool.submit(run_worker, ready, lease_ids) for ready, lease_ids in zip(ready_files, groups, strict=True)]
            deadline = Deadline.from_timeout(4, cleanup_grace_s=0)
            while not all(ready.exists() for ready in ready_files) and not deadline.is_expired():
                time.sleep(0.01)
            assert all(ready.is_file() for ready in ready_files), "Both workers must attempt BEGIN while the lock is held"
            lock.execute("COMMIT;")
        results = [future.result(timeout=15) for future in pending]

    assert all(result.pid is not None for result in results)
    assert len({result.pid for result in results}) == 2
    for result, lease_ids in zip(results, groups, strict=True):
        assert result.exit_code == 0, (result.stdout.decode(), result.stderr.decode())
        replies = [json.loads(line) for line in result.stdout.splitlines()]
        assert [reply["lease"]["lease_id"] for reply in replies] == lease_ids
        assert {reply["coordination_epoch"] for reply in replies} == {epoch}
    lease_ids = {lease_id for group in groups for lease_id in group}
    released_ids = set()
    last_fence = 0
    for queued_count in range(len(lease_ids) - 1, -1, -1):
        snapshot = request("status")
        rows = snapshot["leases"]
        assert {row["lease_id"] for row in rows} == lease_ids
        assert sum(row["state"] == "queued" and row["fence_token"] == 0 for row in rows) == queued_count
        (active,) = [row for row in rows if row["state"] == "active"]
        assert active["lease_id"] not in released_ids
        assert active["fence_token"] > last_fence
        assert active["allowed_phy_ids"] == [0]
        assert snapshot["ports"] == [{"port": port, "lease_id": active["lease_id"]}]
        released = request(
            "release", lease_id=active["lease_id"], expected_epoch=epoch, fence_token=active["fence_token"],
        )
        assert released["lease"]["state"] == "released"
        released_ids.add(active["lease_id"])
        last_fence = active["fence_token"]

    final = request("status")
    assert {row["lease_id"] for row in final["leases"] if row["state"] == "released"} == lease_ids
    assert final["ports"] == []


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform == "win32", reason="fcntl.flock anchor test is POSIX-only")
def test_t1p_p1_2_anchor_rejects_overwriting_different_live_job_anchor(tmp_path: Path) -> None:
    """H1H2 P1-2b: Second job using same active receipt MUST NOT overwrite first live job's anchor."""
    import fcntl

    sdir = tmp_path / "hq_anchor_conflict"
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
            "requested_count": 1,
            "heartbeat_ttl_s": 120.0,
            "expected_epoch": "auto",
        },
        now=1000.0,
        npu_smi_text=_ONE_CARD_A2_SMI,
        listening_ports=[],
    )
    assert acq["ok"] is True
    ep = acq["coordination_epoch"]
    lid = acq["lease"]["lease_id"]
    ft = int(acq["lease"]["fence_token"])

    lock1 = sdir / "job1.lock"
    lock2 = sdir / "job2.lock"
    lock1.write_bytes(b"")
    lock2.write_bytes(b"")

    fd1 = os.open(lock1, os.O_RDWR)
    try:
        fcntl.flock(fd1, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Job 1 anchors cleanly
        anc1 = hqr.handle_request(
            {
                "protocol_version": 2,
                "action": "anchor",
                "host_state_dir": str(sdir),
                "db_path": db_path,
                "lease_id": lid,
                "expected_epoch": ep,
                "fence_token": ft,
                "anchor": {"host_pid": 1111, "start_ticks": 100, "boot_id": "boot-1", "lock_path": str(lock1)},
            },
            now=1010.0,
        )
        assert anc1["ok"] is True

        # Idempotent re-anchor by Job 1 itself is allowed
        anc1_again = hqr.handle_request(
            {
                "protocol_version": 2,
                "action": "anchor",
                "host_state_dir": str(sdir),
                "db_path": db_path,
                "lease_id": lid,
                "expected_epoch": ep,
                "fence_token": ft,
                "anchor": {"host_pid": 1111, "start_ticks": 100, "boot_id": "boot-1", "lock_path": str(lock1)},
            },
            now=1015.0,
        )
        assert anc1_again["ok"] is True

        # Job 2 (even on same subreaper host_pid=1111, different lock_path=lock2!) MUST be rejected!
        anc2 = hqr.handle_request(
            {
                "protocol_version": 2,
                "action": "anchor",
                "host_state_dir": str(sdir),
                "db_path": db_path,
                "lease_id": lid,
                "expected_epoch": ep,
                "fence_token": ft,
                "anchor": {"host_pid": 1111, "start_ticks": 100, "boot_id": "boot-1", "lock_path": str(lock2)},
            },
            now=1020.0,
        )
        assert anc2["ok"] is False, f"Second live job overwrote first job's anchor: {anc2}"
        assert anc2["error_code"] == "anchor_already_live"

        # Verify DB still holds Job 1's anchor untouched
        conn = open_database(db_path, policy=SqlitePolicy(create=False, readonly=True))
        assert conn is not None
        with closing(conn):
            row = conn.execute("SELECT anchor_lock_path FROM leases WHERE lease_id=?", (lid,)).fetchone()
            assert row == (str(lock1),)

        # Once Job 1 exits cleanly (releases flock), sequential Job 2 IS allowed to anchor!
        fcntl.flock(fd1, fcntl.LOCK_UN)
        anc2_after_exit = hqr.handle_request(
            {
                "protocol_version": 2,
                "action": "anchor",
                "host_state_dir": str(sdir),
                "db_path": db_path,
                "lease_id": lid,
                "expected_epoch": ep,
                "fence_token": ft,
                "anchor": {"host_pid": 1111, "start_ticks": 100, "boot_id": "boot-1", "lock_path": str(lock2)},
            },
            now=1030.0,
        )
        assert anc2_after_exit["ok"] is True
    finally:
        os.close(fd1)


# ---------------------------------------------------------------------------
# H1H2 P1-3: Foreground `lease run` MUST NOT quietly release when drained_clean=False
# ---------------------------------------------------------------------------
@pytest.mark.tier1
@pytest.mark.parametrize("background", [False, True])
def test_lease_run_cancels_queued_acquire(tmp_path: Path, background: bool) -> None:
    machines_file = tmp_path / "machines.json"
    host_queue = tmp_path / "hq"
    upsert_machine(MachineRecord(alias="saturated", ssh_host="203.0.113.2", machine_type="A2"), path=machines_file)
    client = _make_local_hq(tmp_path, machines_file, tmp_path / "data", host_queue)
    occupying = client.submit_acquire(LeaseRequest(host_alias="saturated", owner="holder", requested_count=1))
    assert occupying.state == "active"
    with pytest.raises(HostQueueError) as failed:
        run_with_managed_lease("saturated", ("true",), client=client, owner="runner", background=background)
    assert failed.value.error_code == "lease_not_active"
    conn = open_database(host_queue / "queue.sqlite3", policy=SqlitePolicy(create=False, readonly=True))
    try:
        assert conn.execute("SELECT COUNT(*) FROM leases WHERE state = 'queued'").fetchone()[0] == 0
        assert conn.execute("SELECT state FROM leases WHERE lease_id = ?", (occupying.lease_id,)).fetchone()[0] == "active"
    finally:
        conn.close()


@pytest.mark.tier1
def test_t1p_p1_3_foreground_lease_run_refuses_quiet_release_when_unclean_drain(
    tmp_path: Path,
) -> None:
    """H1H2 P1-3: drained_clean=false / orphaned_busy exit hook MUST block quiet release."""
    cfg = tmp_path / "cfg"
    data = tmp_path / "data"
    mpath = cfg / "machines.json"
    hq_dir = tmp_path / "hq"
    upsert_machine(MachineRecord(alias="a3-unclean", ssh_host="203.0.113.1", machine_type="A3"), path=mpath)
    hq = _make_local_hq(tmp_path, mpath, data, hq_dir)

    def retained_lease() -> dict[str, Any]:
        (lease,) = [item for item in hq.status("a3-unclean")["leases"] if item["state"] == "active"]
        db = open_database(hq_dir / "queue.sqlite3", policy=SqlitePolicy(create=False, readonly=True))
        assert db is not None
        with closing(db):
            assert db.execute(
                "SELECT action FROM events WHERE lease_id = ? AND action = 'released'", (lease["lease_id"],),
            ).fetchall() == []
        return lease

    class _UncleanWaitBridge:
        def prepare(self, target: Any, spec: Any) -> RemoteJobState:
            return RemoteJobState(spec.job_id, target.host, JobLifecycleState.PREPARED)

        def go(self, target: Any, job_id: str, env_inject: Any, la: Any, hooks: Any) -> None:
            del target, job_id, env_inject, la, hooks

        def wait_with_receipt(self, target: Any, job_id: str, *, timeout_s: float) -> ManagedJobObservation:
            return ManagedJobObservation(job_id, "completed", 0, False, {"hooks": [{"status": "orphaned_busy"}]})

    with pytest.raises(ManagedLeaseReleaseError) as exc_unclean:
        run_with_managed_lease(
            "a3-unclean",
            ["python3", "train.py"],
            count=1,
            client=hq,
            subreaper_bridge=_UncleanWaitBridge(),  # type: ignore[arg-type]
            data_home=data,
        )
    assert exc_unclean.value.outcome is OutcomeState.UNKNOWN
    assert int(exc_unclean.value.exit_code) == int(ExitCode.UNCERTAIN)
    assert exc_unclean.value.allow_blind_resubmit is False
    lease = retained_lease()

    # Clean up active lease before testing unclean stop on interrupt
    hq.release(
        "a3-unclean", lease_id=lease["lease_id"], coordination_epoch=hq.status("a3-unclean")["coordination_epoch"],
        fence_token=lease["fence_token"], quiet=True,
    )

    class _UncleanStopBridge:
        def prepare(self, target: Any, spec: Any) -> RemoteJobState:
            return RemoteJobState(spec.job_id, target.host, JobLifecycleState.PREPARED)

        def go(self, target: Any, job_id: str, env_inject: Any, la: Any, hooks: Any) -> None:
            del target, job_id, env_inject, la, hooks

        def wait_with_receipt(self, target: Any, job_id: str, *, timeout_s: float) -> Any:
            del target, job_id, timeout_s
            raise KeyboardInterrupt("SIGINT")

        def stop(self, target: Any, job_id: str) -> RemoteJobState:
            del target
            return RemoteJobState(
                job_id=job_id,
                target_key="203.0.113.1:22:root:host",
                state=JobLifecycleState.KILLED,
                drained_clean=False,
                exit_hooks_receipt={"drained_clean": False, "hooks": [{"status": "orphaned_busy"}]},
            )

        def observe(self, target: Any, job_id: str) -> ManagedJobObservation:
            return ManagedJobObservation(job_id, "killed", 143, False, None)

    with pytest.raises(ManagedLeaseReleaseError) as exc_stop:
        run_with_managed_lease(
            "a3-unclean",
            ["python3", "train.py"],
            count=1,
            client=hq,
            subreaper_bridge=_UncleanStopBridge(),  # type: ignore[arg-type]
            data_home=data,
        )
    assert int(exc_stop.value.exit_code) == int(ExitCode.UNCERTAIN)
    assert retained_lease()["lease_id"] != lease["lease_id"]


# ---------------------------------------------------------------------------
# H1H2 P1-4: Default Docker-bound machine keeps HostQueue gate on host
# ---------------------------------------------------------------------------
@pytest.mark.tier1
def test_t1p_p1_4_docker_bound_lease_run_anchors_on_host_and_dispatches_into_container(
    tmp_path: Path,
) -> None:
    """H1H2 P1-4: Both foreground & background `lease run` on Docker-bound machine keep subreaper on host."""
    cfg = tmp_path / "cfg"
    data = tmp_path / "data"
    mpath = cfg / "machines.json"
    hq_dir = tmp_path / "hq"
    cid_64 = "c" * 64
    upsert_machine(
        MachineRecord(
            alias="a3-dock",
            ssh_host="203.0.113.2",
            machine_type="A3",
            container=ContainerBinding(
                mode="docker_exec",
                name="mindie-alice",
                image="ascend:9.3",
                container_id=cid_64,
            ),
        ),
        path=mpath,
    )
    hq = _make_local_hq(tmp_path, mpath, data, hq_dir)

    seen_prep: list[tuple[TargetSpec, Any]] = []

    class _CaptureBridge:
        def prepare(self, target: TargetSpec, spec: Any) -> RemoteJobState:
            seen_prep.append((target, spec))
            return RemoteJobState(spec.job_id, target.host, JobLifecycleState.PREPARED)

        def go(self, target: TargetSpec, job_id: str, env_inject: Any, la: Any, hooks: Any) -> None:
            assert target.container_mode is ContainerMode.NONE
            self.attachment = la
            self.hook = hooks[0]

        def wait_with_receipt(
            self, target: TargetSpec, job_id: str, *, timeout_s: float
        ) -> ManagedJobObservation:
            assert target.container_mode is ContainerMode.NONE
            hq.release(
                "a3-dock", lease_id=self.attachment.lease_id,
                coordination_epoch=self.attachment.coordination_epoch, fence_token=self.attachment.fence_token,
            )
            return ManagedJobObservation(job_id, "completed", 0, True, {
                "job_id": job_id, "drained_clean": True,
                "hooks": [{"hook_id": self.hook.hook_id, "kind": self.hook.kind, "status": "ok"}],
            }, stdout="ok\n")

    res_fg = run_with_managed_lease(
        "a3-dock",
        ["python3", "train.py"],
        cwd="/workspace/model",
        client=hq,
        subreaper_bridge=_CaptureBridge(),  # type: ignore[arg-type]
        data_home=data,
    )
    assert res_fg.ok is True and res_fg.released is True
    assert len(seen_prep) == 1
    fg_target, fg_spec = seen_prep[0]
    assert fg_target.container_mode is ContainerMode.NONE
    assert fg_spec.cwd == "/tmp"
    assert fg_spec.container_name == "mindie-alice"
    assert fg_spec.container_id == cid_64
    assert fg_spec.container_cwd == "/workspace/model"

    seen_prep.clear()
    bg_bridge = _CaptureBridge()
    res_bg = run_with_managed_lease(
        "a3-dock",
        ["python3", "serve.py"],
        cwd="/workspace/serve",
        background=True,
        client=hq,
        subreaper_bridge=bg_bridge,  # type: ignore[arg-type]
        heartbeat_interval_s=0.375, timeout_s=1.75,
        data_home=data,
    )
    assert res_bg.ok is True and res_bg.background is True
    bg_target, bg_spec = seen_prep[0]
    assert bg_target.container_mode is ContainerMode.NONE
    assert bg_spec.container_name == "mindie-alice"
    assert bg_spec.container_id == cid_64
    assert bg_spec.container_cwd == "/workspace/serve"
    assert bg_spec.timeout_ms == 1750 and bg_bridge.attachment.heartbeat_interval_s == 0.375


# ---------------------------------------------------------------------------
# H1H2 P2-3: RemoteManagedJobBridge.wait reuses TargetSpec, tracks stderr_cursor, drains to EOF
# ---------------------------------------------------------------------------
@pytest.mark.tier1
def test_t1p_p2_3_wait_reuses_launch_target_spec_separate_stderr_cursor_and_drains_eof(
    tmp_path: Path, loopback_ssh: Path,
) -> None:
    registry_path = machines_json_path()
    upsert_machine(
        MachineRecord(alias="build", ssh_host="build.example", ssh_port=2222, ssh_user="tester"),
        path=registry_path,
    )
    launch_target = resolve_target("build")
    loopback_ssh.write_text(
        '#!/bin/sh\ncase " $* " in *" -p 2222 "*) ;; *) exit 255 ;; esac\n'
        'for arg do command=$arg; done\nexec /bin/sh -c "$command"\n',
        encoding="utf-8",
    )
    command = shlex.join([
        sys.executable, "-c",
        "import sys; print('o' * 350_000 + 'stdout-tail'); "
        "print('e' * 80_000 + 'stderr-tail', file=sys.stderr)",
    ])
    spec = SubreaperStartSpec(job_id="job-stream-1", command=command, cwd=str(tmp_path), gated=True)
    assert prepare_gated_job(launch_target, spec).state is JobLifecycleState.PREPARED
    assert go_gated_job(launch_target, "job-stream-1").state in (JobLifecycleState.RUNNING, JobLifecycleState.COMPLETED)

    upsert_machine(alias="build", patch={"ssh_port": 2223}, path=registry_path)
    assert resolve_target("build").port == 2223
    observation = RemoteManagedJobBridge().wait_with_receipt(
        launch_target, "job-stream-1", timeout_s=10.0,
    )
    assert (observation.exit_code, observation.state, observation.drained_clean) == (0, "completed", True)
    assert observation.stdout == "o" * 350_000 + "stdout-tail\n"
    assert observation.stderr == "e" * 80_000 + "stderr-tail\n"
    assert observation.exit_hooks_receipt is None


# ---------------------------------------------------------------------------
# H1H2 P2-4: Sub-second wait budgets never inflated to 1s & cold retry recomputes wire budget
# ---------------------------------------------------------------------------
@pytest.mark.tier1
def test_t1p_p2_4_ssh_transport_preserves_subsecond_budget_and_recomputes_cold_wire_budget(
    tmp_path: Path, loopback_ssh: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    upsert_machine(MachineRecord(alias="a2-budget", ssh_host="198.51.100.1", machine_type="A2"))
    machine = load_machines().machines["a2-budget"]
    transport = SshHostQueueTransport()
    payload = load_host_queue_payload()
    state_dir = tmp_path / "hq"
    wire_dir = tmp_path / "wire"
    wire_dir.mkdir()
    monkeypatch.setenv("TEST_HQ_WIRE_DIR", str(wire_dir))
    loopback_ssh.write_text(
        """#!/bin/sh
for arg do command=$arg; done
if [ "$TEST_HQ_BLOCK_SSH" = 1 ]; then
    cat > "$TEST_HQ_WIRE_DIR/short"
    exec sleep 2
fi
case "$command" in
    'if [ -r '*) round=hot; sleep 0.06 ;;
    *) round=cold ;;
esac
stdin="$TEST_HQ_WIRE_DIR/$round"
cat > "$stdin"
exec /bin/sh -c "$command" < "$stdin"
""",
        encoding="utf-8",
    )
    request = {"protocol_version": 2, "action": "status", "host_state_dir": str(state_dir)}
    initialized = hqr.handle_request({**request, "action": "housekeep"}, npu_smi_text="", listening_ports=[])
    assert initialized["ok"] is True, initialized
    invoke_args = {"payload": payload, "host_state_dir": str(state_dir), "request": request}
    status = transport.invoke(machine, timeout_s=1.5, **invoke_args)
    assert status["ok"] is True and status["coordination_epoch"] == initialized["coordination_epoch"]
    assert transport.upload_count == 1
    assert (state_dir / "queue.sqlite3").is_file()
    hot_req = json.loads((wire_dir / "hot").read_bytes())
    cold_input = (wire_dir / "cold").read_bytes()
    payload_end = 4 + int.from_bytes(cold_input[:4], "big")
    assert cold_input[4:payload_end] == payload.source_bytes
    cold_req = json.loads(cold_input[payload_end:])
    assert 0 < cold_req["budget_s"] <= hot_req["budget_s"] - 0.05
    assert hot_req["budget_s"] <= 1.5

    monkeypatch.setenv("TEST_HQ_BLOCK_SSH", "1")
    started = time.monotonic()
    with pytest.raises(TimeoutError, match="HostQueue RPC timed out"):
        transport.invoke(machine, timeout_s=0.15, **invoke_args)
    assert time.monotonic() - started < 0.8
    short_req = json.loads((wire_dir / "short").read_bytes())
    assert 0 < short_req["budget_s"] <= 0.15
    assert transport.upload_count == 1


@pytest.mark.tier1
def test_t1p_p2_4_queued_acquire_with_150ms_remaining_does_not_inflate_transport_budget(
    tmp_path: Path,
) -> None:
    upsert_machine(MachineRecord(alias="a2-q", ssh_host="198.51.100.2", machine_type="A2"))
    state_dir = tmp_path / "hq"
    calls: list[tuple[str, float, float]] = []

    class ObservedQueueTransport(LocalHostQueueTransport):
        def invoke(self, machine: MachineRecord, *, payload, host_state_dir, request, timeout_s):
            action = request["action"]
            calls.append((action, timeout_s, request["budget_s"]))
            response = super().invoke(
                machine, payload=payload, host_state_dir=host_state_dir, request=request, timeout_s=timeout_s,
            )
            if action == "housekeep":
                # Model a late reply after the real queue has processed the request.
                time.sleep(timeout_s)
            return response

    transport = ObservedQueueTransport(
        test_hooks={"_test_npu_smi_text": _ONE_CARD_A2_SMI, "_test_listening_ports": []},
        python_executable=sys.executable,
    )
    client = HostQueueClient(transport=transport, host_state_dir=str(state_dir))
    request = LeaseRequest(host_alias="a2-q", owner="holder", requested_count=1)
    holder = client.submit_acquire(request)
    assert holder.state == "active"
    calls.clear()

    # The first 250ms backoff leaves at most 150ms for the housekeep RPC.
    waiter = client.submit_acquire(replace(request, owner="alice", wait_s=0.40), timeout_s=30.0)
    assert waiter.state == "released"
    assert [action for action, _, _ in calls] == ["submit-acquire", "housekeep", "release"]
    _, timeout_s, budget_s = calls[1]
    assert 0 < timeout_s <= 0.15
    assert budget_s == pytest.approx(timeout_s, abs=0.001)
    leases = {lease["lease_id"]: lease for lease in client.status("a2-q")["leases"]}
    assert leases[waiter.lease_id]["state"] == "released"
    assert leases[holder.lease_id]["state"] == "active"


@pytest.mark.tier1
def test_bug19_wait_timeout_cancels_queued_lease_and_leaves_zero_ghost_rows(
    tmp_path: Path,
) -> None:
    """BUG-19: acquire --wait timeout MUST cancel the queued lease (zero ghost rows in queue.sqlite3)."""
    import sqlite3

    cfg = tmp_path / "cfg"
    data = tmp_path / "data"
    hstate = tmp_path / "hq_state"
    mpath = cfg / "machines.json"
    upsert_machine(MachineRecord(alias="a2-busy", ssh_host="198.51.100.9", machine_type="A2"), path=mpath)

    smi = (
        "+------------------------------------------------------------------------------------------------+\n"
        "| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|\n"
        "| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |\n"
        "+===========================+===============+====================================================+\n"
        "| 0     910B2               | OK            | 75.0        40                0    / 0             |\n"
        "| 0                         | 0000:C1:00.0  | 0           100 / 32768       100  / 65536         |\n"
        "+===========================+===============+====================================================+\n"
        "| No running processes found in NPU 0                                                            |\n"
        "+===========================+===============+====================================================+\n"
    )
    transport = LocalHostQueueTransport(
        test_hooks={"_test_npu_smi_text": smi, "_test_listening_ports": []},
        python_executable=sys.executable,
    )
    client = HostQueueClient(
        registry=load_machines(path=mpath),
        transport=transport,
        host_state_dir=str(hstate),
        data_home=data,
    )
    occupied = client.submit_acquire(
        LeaseRequest(host_alias="a2-busy", owner="holder", requested_count=1),
    )
    assert occupied.state == "active"

    timed_out = client.submit_acquire(
        LeaseRequest(host_alias="a2-busy", owner="waiter", requested_count=1, wait_s=0.35),
    )
    assert timed_out.state == "released"

    db_path = hstate / "queue.sqlite3"
    conn = sqlite3.connect(db_path)
    try:
        waiter_rows = conn.execute(
            "SELECT state, reason FROM leases WHERE lease_id = ?",
            (timed_out.lease_id,),
        ).fetchall()
        assert waiter_rows == [("released", "cancelled_queued")]
        ghost_queued = conn.execute("SELECT lease_id FROM leases WHERE state = 'queued'").fetchall()
        assert ghost_queued == []
    finally:
        conn.close()

    client.release(
        "a2-busy",
        lease_id=occupied.lease_id,
        coordination_epoch=occupied.coordination_epoch,
        fence_token=occupied.fence_token,
    )
    conn = sqlite3.connect(db_path)
    try:
        still_live = conn.execute(
            "SELECT lease_id, state FROM leases WHERE state IN ('queued', 'active')"
        ).fetchall()
        assert still_live == []
    finally:
        conn.close()


@pytest.mark.tier1
def test_bug23_unsatisfiable_hbm_and_device_count_rejected_before_sqlite_insert(
    tmp_path: Path,
) -> None:
    """BUG-23a: physically impossible HBM/count/device requests MUST fail before inserting any SQLite row."""
    import io

    from mindie_agent.coord.cli import CoordCliDeps
    from mindie_agent.coord.cli import main as coord_main

    cfg, data, hstate = tmp_path / "cfg", tmp_path / "data", tmp_path / "hq_unsat"
    mpath = cfg / "machines.json"
    upsert_machine(MachineRecord(alias="a2-1die", ssh_host="198.51.100.11", machine_type="A2"), path=mpath)
    transport = LocalHostQueueTransport(
        test_hooks={"_test_npu_smi_text": _ONE_CARD_A2_SMI, "_test_listening_ports": []},
        python_executable=sys.executable,
    )
    client = HostQueueClient(
        registry=load_machines(path=mpath),
        transport=transport,
        host_state_dir=str(hstate),
        data_home=data,
    )

    def _run_cli(argv: list[str]) -> tuple[int, dict[str, Any]]:
        out, err = io.StringIO(), io.StringIO()
        deps = CoordCliDeps(
            config_home=cfg,
            data_home=data,
            machines_path=mpath,
            host_queue_client=client,
            stdout=out,
            stderr=err,
        )
        rc = coord_main(argv, deps=deps)
        return rc, json.loads(out.getvalue())

    # 1. Impossible HBM (999999 MB > 65536 MB) fails instantly even with --wait 30, creating zero DB rows!
    t0 = time.monotonic()
    rc_hbm, doc_hbm = _run_cli(
        ["lease", "acquire", "a2-1die", "--count", "1", "--per-die-hbm-mb", "999999", "--wait", "30", "--json"]
    )
    assert time.monotonic() - t0 < 5.0
    assert rc_hbm == 1 and doc_hbm["ok"] is False and doc_hbm["error_code"] == "lease_hbm_unsatisfiable"
    assert not (hstate / "queue.sqlite3").exists()

    # 2. Impossible explicit device HBM
    rc_dhbm, doc_dhbm = _run_cli(
        ["lease", "acquire", "a2-1die", "--devices", "0", "--per-die-hbm-mb", "999999", "--json"]
    )
    assert rc_dhbm == 1 and doc_dhbm["error_code"] == "lease_hbm_unsatisfiable"
    assert not (hstate / "queue.sqlite3").exists()

    # 3. Impossible die count (2 dies on 1-die host)
    rc_cnt, doc_cnt = _run_cli(["lease", "acquire", "a2-1die", "--count", "2", "--json"])
    assert rc_cnt == 1 and doc_cnt["error_code"] == "lease_device_count_unsatisfiable"
    assert not (hstate / "queue.sqlite3").exists()

    # 4. Non-existent phy_id (99 on {0})
    rc_dev, doc_dev = _run_cli(["lease", "acquire", "a2-1die", "--devices", "99", "--json"])
    assert rc_dev == 1 and doc_dev["error_code"] == "lease_devices_unsatisfiable"
    assert not (hstate / "queue.sqlite3").exists()

    # 5. Duplicate phy_ids rejected cleanly
    dup = hqr.handle_request(
        {
            "protocol_version": 2,
            "action": "submit-acquire",
            "host_state_dir": str(hstate),
            "mode": "exclusive",
            "requested_devices": [0, 0],
        },
        now=1000.0,
        npu_smi_text=_ONE_CARD_A2_SMI,
        listening_ports=[],
    )
    assert dup["ok"] is False and dup["error_code"] == "lease_device_count_invalid"
    assert not (hstate / "queue.sqlite3").exists()


@pytest.mark.tier1
def test_bug23_cli_wait0_acquire_leaves_zero_ghost_queued_rows_and_never_steals_die(
    tmp_path: Path,
) -> None:
    """BUG-23b: CLI `lease acquire` with default wait_s=0 MUST leave zero queued ghost rows on failure."""
    import io
    import sqlite3

    from mindie_agent.coord.cli import CoordCliDeps
    from mindie_agent.coord.cli import main as coord_main
    from mindie_agent.coord.lease_index import lookup_lease_entry

    cfg, data, hstate = tmp_path / "cfg", tmp_path / "data", tmp_path / "hq_nowait"
    mpath = cfg / "machines.json"
    upsert_machine(MachineRecord(alias="a2-busy", ssh_host="198.51.100.12", machine_type="A2"), path=mpath)
    transport = LocalHostQueueTransport(
        test_hooks={"_test_npu_smi_text": _ONE_CARD_A2_SMI, "_test_listening_ports": []},
        python_executable=sys.executable,
    )
    client = HostQueueClient(
        registry=load_machines(path=mpath),
        transport=transport,
        host_state_dir=str(hstate),
        data_home=data,
    )

    # Occupy the sole die with an active holder lease.
    holder = client.submit_acquire(LeaseRequest(host_alias="a2-busy", owner="holder", requested_count=1))
    assert holder.state == "active"

    # CLI `lease acquire` with default wait_s=0 fails cleanly with ZERO ghost queued rows!
    out, err = io.StringIO(), io.StringIO()
    deps = CoordCliDeps(
        config_home=cfg,
        data_home=data,
        machines_path=mpath,
        host_queue_client=client,
        stdout=out,
        stderr=err,
    )
    rc = coord_main(["lease", "acquire", "a2-busy", "--count", "1", "--json"], deps=deps)
    doc = json.loads(out.getvalue())
    assert rc == 1
    assert doc["ok"] is False and doc["error_code"] == "resource_unavailable"
    assert doc["receipt"]["state"] == "released"
    assert doc["receipt"]["resources_released"] is True
    rejected_lid = doc["receipt"]["lease_id"]
    assert lookup_lease_entry(rejected_lid, data_home=data) is None

    db_path = hstate / "queue.sqlite3"
    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM leases WHERE state = 'queued'").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM leases WHERE lease_id = ?", (rejected_lid,)).fetchone()[0] == 0

    # Release holder -> die MUST stay free (zero ghost promotion / zero stolen die!).
    client.release(
        "a2-busy",
        lease_id=holder.lease_id,
        coordination_epoch=holder.coordination_epoch,
        fence_token=holder.fence_token,
    )
    with closing(sqlite3.connect(db_path)) as conn:
        live = conn.execute("SELECT lease_id, state FROM leases WHERE state IN ('queued', 'active')").fetchall()
        assert live == []

    # Cold uninitialized DB + externally busy die: SAVEPOINT rollback preserves user_version=1 & status works!
    hstate_cold = tmp_path / "hq_cold"
    busy_smi = _ONE_CARD_A2_SMI.replace("100  / 65536", "48000/ 65536").replace("| 0           100", "| 85          100")
    cold_client = HostQueueClient(
        registry=load_machines(path=mpath),
        transport=LocalHostQueueTransport(
            test_hooks={"_test_npu_smi_text": busy_smi, "_test_listening_ports": []},
            python_executable=sys.executable,
        ),
        host_state_dir=str(hstate_cold),
        data_home=data,
    )
    out2, err2 = io.StringIO(), io.StringIO()
    rc2 = coord_main(
        ["lease", "acquire", "a2-busy", "--count", "1", "--json"],
        deps=CoordCliDeps(
            config_home=cfg,
            data_home=data,
            machines_path=mpath,
            host_queue_client=cold_client,
            stdout=out2,
            stderr=err2,
        ),
    )
    assert rc2 == 1
    st = cold_client.status("a2-busy")
    assert st["ok"] is True and st["leases"] == []


@pytest.mark.tier1
def test_bug23_allow_queue_false_defense_in_depth_cancels_legacy_server_queued_response(
    tmp_path: Path,
) -> None:
    """BUG-23c: if a legacy remote server ignores allow_queue=False and returns queued, client cancels it."""
    import sqlite3

    cfg, data, hstate = tmp_path / "cfg", tmp_path / "data", tmp_path / "hq_legacy"
    mpath = cfg / "machines.json"
    upsert_machine(MachineRecord(alias="a2-leg", ssh_host="198.51.100.13", machine_type="A2"), path=mpath)
    inner = LocalHostQueueTransport(
        test_hooks={"_test_npu_smi_text": _ONE_CARD_A2_SMI, "_test_listening_ports": []},
        python_executable=sys.executable,
    )

    class _LegacyStripAllowQueueTransport:
        def invoke(self, machine, *, payload, host_state_dir, request, timeout_s):
            stripped = {k: v for k, v in request.items() if k != "allow_queue"}
            return inner.invoke(
                machine, payload=payload, host_state_dir=host_state_dir, request=stripped, timeout_s=timeout_s
            )

    client = HostQueueClient(
        registry=load_machines(path=mpath),
        transport=_LegacyStripAllowQueueTransport(),
        host_state_dir=str(hstate),
        data_home=data,
    )
    holder = client.submit_acquire(LeaseRequest(host_alias="a2-leg", owner="holder", requested_count=1))
    assert holder.state == "active"

    res = client.submit_acquire(
        LeaseRequest(host_alias="a2-leg", owner="immediate", requested_count=1, wait_s=0.0, allow_queue=False)
    )
    assert res.state == "released" and res.resources_released is True
    with closing(sqlite3.connect(hstate / "queue.sqlite3")) as conn:
        assert conn.execute("SELECT COUNT(*) FROM leases WHERE state = 'queued'").fetchone()[0] == 0


@pytest.mark.tier1
def test_bug23_cli_compile_wait0_leaves_zero_ghost_queued_rows(tmp_path: Path) -> None:
    """BUG-23d: CLI `lease compile` with wait_s=0 MUST leave zero ghost queued compile slots."""
    import io
    import sqlite3

    from mindie_agent.coord.cli import CoordCliDeps
    from mindie_agent.coord.cli import main as coord_main

    cfg, data, hstate = tmp_path / "cfg", tmp_path / "data", tmp_path / "hq_comp"
    mpath = cfg / "machines.json"
    upsert_machine(MachineRecord(alias="build-0", ssh_host="198.51.100.14", machine_type="A2"), path=mpath)
    transport = LocalHostQueueTransport(
        test_hooks={
            "_test_listening_ports": [],
            "_test_compile_budget": {
                "memory_limit_mb": 32768,
                "total_workers": 16,
                "jobs_per_slot": 4,
                "cpu_quota_cores": 16.0,
            },
        },
        python_executable=sys.executable,
    )
    client = HostQueueClient(
        registry=load_machines(path=mpath),
        transport=transport,
        host_state_dir=str(hstate),
        data_home=data,
    )
    full = client.submit_acquire(
        LeaseRequest(host_alias="build-0", owner="holder", mode="compile", requested_count=0, compile_slots=4)
    )
    assert full.state == "active"

    out, err = io.StringIO(), io.StringIO()
    rc = coord_main(
        ["lease", "compile", "build-0", "--slots", "1", "--json"],
        deps=CoordCliDeps(
            config_home=cfg,
            data_home=data,
            machines_path=mpath,
            host_queue_client=client,
            stdout=out,
            stderr=err,
        ),
    )
    doc = json.loads(out.getvalue())
    assert rc == 1
    assert doc["ok"] is False and doc["error_code"] == "compile_budget_insufficient"
    assert doc["receipt"]["state"] == "released"
    with closing(sqlite3.connect(hstate / "queue.sqlite3")) as conn:
        assert conn.execute("SELECT COUNT(*) FROM leases WHERE state = 'queued'").fetchone()[0] == 0


_A5_8DIE_THREE_TIER_HEALTH_SMI = """+------------------------------------------------------------------------------------------------+
| npu-smi 26.2.0                 Version: 26.2.0                                                 |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     Ascend950PR         | OK            | 92.0        38                0    / 0             |
| 0                         | 0000:C1:00.0  | 0           0    / 0          4700 / 131072        |
+---------------------------+---------------+----------------------------------------------------+
| 1     Ascend950PR         | OK            | 92.0        38                0    / 0             |
| 0                         | 0000:C2:00.0  | 0           0    / 0          4700 / 131072        |
+---------------------------+---------------+----------------------------------------------------+
| 2     Ascend950PR         | OK            | 92.0        39                0    / 0             |
| 0                         | 0000:C3:00.0  | 0           0    / 0          4700 / 131072        |
+---------------------------+---------------+----------------------------------------------------+
| 3     Ascend950PR         | OK            | 92.0        39                0    / 0             |
| 0                         | 0000:C4:00.0  | 0           0    / 0          4700 / 131072        |
+---------------------------+---------------+----------------------------------------------------+
| 4     Ascend950PR         | Alarm         | 92.0        40                0    / 0             |
| 0                         | 0000:C5:00.0  | 0           0    / 0          4700 / 131072        |
+---------------------------+---------------+----------------------------------------------------+
| 5     Ascend950PR         | OK            | 92.0        38                0    / 0             |
| 0                         | 0000:C6:00.0  | 0           0    / 0          4700 / 131072        |
+---------------------------+---------------+----------------------------------------------------+
| 6     Ascend950PR         | Critical      | 92.0        40                0    / 0             |
| 0                         | 0000:C7:00.0  | 0           0    / 0          4700 / 131072        |
+---------------------------+---------------+----------------------------------------------------+
| 7     Ascend950PR         | Warning       | 92.0        38                0    / 0             |
| 0                         | 0000:C8:00.0  | 0           0    / 0          4700 / 131072        |
+===========================+===============+====================================================+
| No running processes found in NPU 0                                                            |
+===========================+===============+====================================================+
"""


@pytest.mark.tier1
def test_bug40_three_tier_health_policy_alarm_admissible_critical_rejected(tmp_path: Path) -> None:
    """BUG-40 (amended): OK > Warning > Alarm (admissible with health_warnings); Critical/Fault/Error/Offline hard-rejected."""
    import io

    from mindie_agent.coord.api import FleetProbeSnapshot, HardwareSummary, HostProbeResult
    from mindie_agent.coord.cli import CoordCliDeps
    from mindie_agent.coord.cli import main as coord_main
    from mindie_agent.coord.fleet_probe import recommend_capacity
    from mindie_agent.coord.npu_smi_parser import parse_npu_smi
    from mindie_agent.coord.topology_planner import select_devices_for_host

    devs = {d.phy_id: d for d in parse_npu_smi(_A5_8DIE_THREE_TIER_HEALTH_SMI)}
    assert devs[0].is_healthy is True and devs[0].health_tier == 0 and devs[0].health_warning is None
    assert devs[7].is_healthy is True and devs[7].health_tier == 1 and devs[7].health_warning is not None
    assert devs[4].is_healthy is True and devs[4].health_tier == 2 and devs[4].can_admit_shared(1024) is True
    assert "Health=Alarm" in (devs[4].health_warning or "")
    assert devs[6].is_healthy is False and devs[6].health_tier == 3 and devs[6].can_admit_shared(0) is False
    for hard_bad in ("Critical", "Fault", "Error", "Offline", "Fail"):
        assert replace(devs[0], health=hard_bad).is_healthy is False
    for non_fatal in ("Unknown", ""):
        assert replace(devs[0], health=non_fatal).is_healthy is True

    admissible = [d for d in devs.values() if d.is_healthy]
    tp5 = select_devices_for_host(admissible, 5, "A5")
    assert tp5 is not None and [d.phy_id for d in tp5] == [0, 1, 2, 3, 5]
    tp6 = select_devices_for_host(admissible, 6, "A5")
    assert tp6 is not None and [d.phy_id for d in tp6] == [0, 1, 2, 3, 5, 7]
    tp7 = select_devices_for_host(admissible, 7, "A5")
    assert tp7 is not None and [d.phy_id for d in tp7] == [0, 1, 2, 3, 4, 5, 7]

    snap = FleetProbeSnapshot(
        probed_at="2026-12-02T00:00:00Z", from_cache=False, cache_age_s=0.0, deadline_exceeded=False,
        hosts=(
            HostProbeResult(
                alias="a5-tier", canonical_host_id="alias:a5-tier:22", reachable=True,
                probed_at="2026-12-02T00:00:00Z", latency_ms=5,
                hardware=HardwareSummary("A5", "Ascend950PR", 8, 8, 131072),
                devices=tuple(devs.values()),
            ),
        ),
    )
    assert recommend_capacity(snap, count=5)[0].recommended_phy_ids == (0, 1, 2, 3, 5)
    assert recommend_capacity(snap, count=6)[0].recommended_phy_ids == (0, 1, 2, 3, 5, 7)
    assert recommend_capacity(snap, count=7)[0].recommended_phy_ids == (0, 1, 2, 3, 4, 5, 7)
    assert recommend_capacity(snap, count=8)[0].recommended_phy_ids == ()

    cfg, data = tmp_path / "cfg", tmp_path / "data"
    mpath = cfg / "machines.json"
    upsert_machine(MachineRecord(alias="a5-tier", ssh_host="198.51.100.18", machine_type="A5"), path=mpath)

    def _run_cli(argv: list[str], hstate: Path) -> tuple[int, dict[str, Any]]:
        transport = LocalHostQueueTransport(
            test_hooks={"_test_npu_smi_text": _A5_8DIE_THREE_TIER_HEALTH_SMI, "_test_listening_ports": []},
            python_executable=sys.executable,
        )
        client = HostQueueClient(
            registry=load_machines(path=mpath), transport=transport, host_state_dir=str(hstate), data_home=data,
        )
        out, err = io.StringIO(), io.StringIO()
        deps = CoordCliDeps(
            config_home=cfg, data_home=data, machines_path=mpath,
            host_queue_client=client, stdout=out, stderr=err,
        )
        rc = coord_main(argv, deps=deps)
        return rc, json.loads(out.getvalue())

    h_crit = tmp_path / "hq_crit"
    rc6, doc6 = _run_cli(["lease", "acquire", "a5-tier", "--devices", "6", "--ttl", "30", "--wait", "0", "--json"], h_crit)
    assert rc6 == 1 and doc6["ok"] is False and doc6["error_code"] == "lease_devices_unhealthy"
    assert "6:Critical" in doc6["message"] and "[0, 1, 2, 3, 4, 5, 7]" in doc6["message"]
    assert not (h_crit / "queue.sqlite3").exists()

    rc6s, doc6s = _run_cli(["lease", "acquire", "a5-tier", "--devices", "6", "--shared", "--wait", "0", "--json"], h_crit)
    assert rc6s == 1 and doc6s["error_code"] == "lease_devices_unhealthy"

    rc8, doc8 = _run_cli(["lease", "acquire", "a5-tier", "--count", "8", "--wait", "0", "--json"], h_crit)
    assert rc8 == 1 and doc8["error_code"] == "lease_device_count_unsatisfiable"
    assert "7/8" in doc8["message"] and "[6]" in doc8["message"]
    assert not (h_crit / "queue.sqlite3").exists()

    rc4, doc4 = _run_cli(["lease", "acquire", "a5-tier", "--devices", "4", "--ttl", "30", "--wait", "0", "--json"], tmp_path / "hq_alarm4")
    assert rc4 == 0 and doc4["ok"] is True
    assert doc4["receipt"]["allowed_phy_ids"] == [4]
    assert len(doc4["health_warnings"]) == 1 and "device 4 reports Health=Alarm" in doc4["health_warnings"][0]
    assert doc4["receipt"]["health_warnings"] == doc4["health_warnings"]

    rc5, doc5 = _run_cli(["lease", "acquire", "a5-tier", "--count", "5", "--ttl", "30", "--wait", "0", "--json"], tmp_path / "hq_cnt5")
    assert rc5 == 0 and doc5["receipt"]["allowed_phy_ids"] == [0, 1, 2, 3, 5]
    assert "health_warnings" not in doc5 and doc5["receipt"]["health_warnings"] == []

    rc_w, doc_w = _run_cli(["lease", "acquire", "a5-tier", "--count", "6", "--ttl", "30", "--wait", "0", "--json"], tmp_path / "hq_cnt6")
    assert rc_w == 0 and doc_w["receipt"]["allowed_phy_ids"] == [0, 1, 2, 3, 5, 7]
    assert any("device 7 reports Health=Warning" in w for w in doc_w["health_warnings"])

    rc7, doc7 = _run_cli(["lease", "acquire", "a5-tier", "--count", "7", "--ttl", "30", "--wait", "0", "--json"], tmp_path / "hq_cnt7")
    assert rc7 == 0 and doc7["ok"] is True
    assert doc7["receipt"]["allowed_phy_ids"] == [0, 1, 2, 3, 4, 5, 7]
    assert any("device 4 reports Health=Alarm" in w for w in doc7["health_warnings"])


@pytest.mark.tier1
@pytest.mark.parametrize("bad_ttl", ["0", "-5", "nan", "inf", "-inf", "601", "86400", "3153600000"])
def test_bug41_lease_cli_rejects_nonpositive_and_nonfinite_ttl(tmp_path: Path, bad_ttl: str) -> None:
    """BUG-41: CLI lease commands reject --ttl <= 0, non-finite, or > 600s hoarding TTLs with rc=2."""
    import io

    from mindie_agent.coord.cli import CoordCliDeps
    from mindie_agent.coord.cli import main as coord_main

    cfg, data, hstate = tmp_path / "cfg", tmp_path / "data", tmp_path / "hq_ttl"
    mpath = cfg / "machines.json"
    upsert_machine(MachineRecord(alias="a2-0", ssh_host="198.51.100.19", machine_type="A2"), path=mpath)
    out, err = io.StringIO(), io.StringIO()
    deps = CoordCliDeps(config_home=cfg, data_home=data, machines_path=mpath, stdout=out, stderr=err)
    rc = coord_main(["lease", "acquire", "a2-0", "--devices", "0", "--ttl", bad_ttl, "--wait", "0", "--json"], deps=deps)
    doc = json.loads(out.getvalue())
    assert rc == 2 and doc["ok"] is False
    assert "--ttl" in doc["message"]
    assert not (hstate / "queue.sqlite3").exists()


@pytest.mark.tier1
@pytest.mark.parametrize("bad_val", [0, 0.0, -5.0, 600.1, 86400.0, 3153600000.0, float("nan"), float("inf"), float("-inf"), True, "bad"])
def test_bug41_host_queue_remote_and_contracts_reject_invalid_ttl(tmp_path: Path, bad_val: Any) -> None:
    """BUG-41: HostQueue remote RPC and LeaseRequest/GangLeaseSpec reject <=0, >600s, non-finite, or bool TTLs."""
    from mindie_agent.coord.api import GangLeaseSpec

    hstate = tmp_path / "hq_rpc_ttl"
    res = hqr.handle_request(
        {
            "protocol_version": 2,
            "action": "submit-acquire",
            "host_state_dir": str(hstate),
            "mode": "exclusive",
            "requested_devices": [0],
            "heartbeat_ttl_s": bad_val,
        },
        now=1000.0,
        npu_smi_text=_ONE_CARD_A2_SMI,
        listening_ports=[],
    )
    assert res["ok"] is False and res["error_code"] == "lease_ttl_invalid"
    assert not (hstate / "queue.sqlite3").exists()

    with pytest.raises(ValueError, match="heartbeat_ttl_s"):
        LeaseRequest(host_alias="a2-0", owner="tester", requested_count=1, heartbeat_ttl_s=bad_val)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="reservation_ttl_s"):
        GangLeaseSpec(hosts=("a2-0",), total_count=1, reservation_ttl_s=bad_val)  # type: ignore[arg-type]
