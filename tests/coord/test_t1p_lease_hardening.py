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
import struct
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from mindie_agent.coord import host_queue_remote as hqr
from mindie_agent.coord.api import ContainerBinding, LeaseRequest, MachineRecord
from mindie_agent.coord.host_queue_client import (
    _CACHE_MISS_EXIT_CODE,
    HostQueueClient,
    HostQueueError,
    LocalHostQueueTransport,
    SshHostQueueTransport,
    load_host_queue_payload,
)
from mindie_agent.coord.lease_manager import (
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
from tests.remote.test_remote_ops import (
    isolated_env as isolated_env,
)
from tests.remote.test_remote_ops import (
    loopback_ssh as loopback_ssh,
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

    release_calls: list[Any] = []
    orig_release = hq.release

    def _spy_release(*a: Any, **kw: Any) -> Any:
        release_calls.append((a, kw))
        return orig_release(*a, **kw)

    class _UncleanWaitBridge:
        def prepare(self, target: Any, spec: Any) -> RemoteJobState:
            return RemoteJobState(spec.job_id, target.host, JobLifecycleState.PREPARED)

        def go(self, target: Any, job_id: str, env_inject: Any, la: Any, hooks: Any) -> None:
            del target, job_id, env_inject, la, hooks

        def wait_with_receipt(
            self, target: Any, job_id: str, *, timeout_s: float
        ) -> tuple[int, str, str, str, bool | None, dict[str, Any] | None]:
            del target, job_id, timeout_s
            return (
                -9,
                "",
                "descendant survived",
                "killed",
                False,
                {"drained_clean": False, "hooks": [{"hook_id": "h1", "status": "orphaned_busy"}]},
            )

    with (
        patch.object(hq, "release", side_effect=_spy_release),
        pytest.raises(ManagedLeaseReleaseError) as exc_unclean,
    ):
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
    assert not release_calls, f"Quiet release was issued despite drained_clean=False: {release_calls}"

    # Clean up active lease before testing unclean stop on interrupt
    st = hq.status("a3-unclean")
    for item in st.get("leases", []):
        if item["state"] == "active":
            orig_release(
                "a3-unclean", lease_id=item["lease_id"], coordination_epoch=st["coordination_epoch"],
                fence_token=item["fence_token"], quiet=True,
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

    release_calls.clear()
    with (
        patch.object(hq, "release", side_effect=_spy_release),
        pytest.raises(ManagedLeaseReleaseError) as exc_stop,
    ):
        run_with_managed_lease(
            "a3-unclean",
            ["python3", "train.py"],
            count=1,
            client=hq,
            subreaper_bridge=_UncleanStopBridge(),  # type: ignore[arg-type]
            data_home=data,
        )
    assert int(exc_stop.value.exit_code) == int(ExitCode.UNCERTAIN)
    assert not release_calls, "Quiet release was issued after unclean stop (drained_clean=False)!"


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
            del job_id, env_inject, la, hooks
            assert target.container_mode is ContainerMode.NONE

        def wait_with_receipt(
            self, target: TargetSpec, job_id: str, *, timeout_s: float
        ) -> tuple[int, str, str, str, bool | None, dict[str, Any] | None]:
            del job_id, timeout_s
            assert target.container_mode is ContainerMode.NONE
            return (0, "ok\n", "", "completed", True, {"drained_clean": True, "hooks": [{"status": "ok"}]})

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
    res_bg = run_with_managed_lease(
        "a3-dock",
        ["python3", "serve.py"],
        cwd="/workspace/serve",
        background=True,
        client=hq,
        subreaper_bridge=_CaptureBridge(),  # type: ignore[arg-type]
        data_home=data,
    )
    assert res_bg.ok is True and res_bg.background is True
    bg_target, bg_spec = seen_prep[0]
    assert bg_target.container_mode is ContainerMode.NONE
    assert bg_spec.container_name == "mindie-alice"
    assert bg_spec.container_id == cid_64
    assert bg_spec.container_cwd == "/workspace/serve"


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
    rc, out, err, state, drained_clean, hooks = RemoteManagedJobBridge().wait_with_receipt(
        launch_target, "job-stream-1", timeout_s=10.0,
    )
    assert (rc, state, drained_clean) == (0, "completed", True)
    assert out == "o" * 350_000 + "stdout-tail\n"
    assert err == "e" * 80_000 + "stderr-tail\n"
    assert hooks is None


# ---------------------------------------------------------------------------
# H1H2 P2-4: Sub-second wait budgets never inflated to 1s & cold retry recomputes wire budget
# ---------------------------------------------------------------------------
@pytest.mark.tier1
def test_t1p_p2_4_ssh_transport_preserves_subsecond_budget_and_recomputes_cold_wire_budget() -> None:
    """H1H2 P2-4: 150ms budget MUST NOT inflate to 1s; cold upload retry MUST recompute budget_s."""
    transport = SshHostQueueTransport()
    machine = MachineRecord(alias="a2-budget", ssh_host="198.51.100.1", machine_type="A2")
    payload = load_host_queue_payload()

    seen_calls: list[tuple[float, dict[str, Any]]] = []

    def _fake_run_ssh(
        m: MachineRecord,
        remote_cmd: str,
        stdin_bytes: bytes,
        timeout_s: float,
    ) -> tuple[int, str, str, bool]:
        del m
        if f"exit {_CACHE_MISS_EXIT_CODE}" in remote_cmd:
            req_obj = json.loads(stdin_bytes.decode("utf-8"))
            seen_calls.append((timeout_s, req_obj))
            time.sleep(0.06)
            return (_CACHE_MISS_EXIT_CODE, "", "", False)
        # Cold upload stdin: [4B big-endian script len][script bytes][request json bytes]
        (slen,) = struct.unpack(">I", stdin_bytes[:4])
        req_obj = json.loads(stdin_bytes[4 + slen :].decode("utf-8"))
        seen_calls.append((timeout_s, req_obj))
        return (0, json.dumps({"ok": True, "leases": []}), "", False)

    with patch.object(transport, "_run_ssh", side_effect=_fake_run_ssh):
        res = transport.invoke(
            machine,
            payload=payload,
            host_state_dir="/var/tmp/mindie-coord/v2",
            request={"protocol_version": 2, "action": "housekeep", "budget_s": 0.15},
            timeout_s=0.15,
        )
    assert res["ok"] is True
    assert len(seen_calls) == 2
    hot_timeout, hot_req = seen_calls[0]
    cold_timeout, cold_req = seen_calls[1]
    assert hot_timeout <= 0.16, f"Hot sub-second budget was inflated: {hot_timeout}"
    assert hot_req["budget_s"] <= 0.15
    assert cold_timeout < hot_timeout, f"Cold retry did not tighten timeout: hot={hot_timeout} cold={cold_timeout}"
    assert cold_req["budget_s"] < hot_req["budget_s"], (
        f"Cold retry reused stale wire budget_s: hot={hot_req['budget_s']} cold={cold_req['budget_s']}"
    )
    assert cold_req["budget_s"] <= 0.11


@pytest.mark.tier1
def test_t1p_p2_4_queued_acquire_with_150ms_remaining_does_not_inflate_transport_budget(
    tmp_path: Path,
) -> None:
    """H1H2 P2-4: Queued acquire polling with 150ms remaining passes <=0.15s end-to-end."""
    cfg = tmp_path / "cfg"
    data = tmp_path / "data"
    mpath = cfg / "machines.json"
    upsert_machine(MachineRecord(alias="a2-q", ssh_host="198.51.100.2", machine_type="A2"), path=mpath)
    reg = load_machines(path=mpath)

    captured: list[tuple[str, float, float | None]] = []

    class _SpyTransport:
        def invoke(
            self,
            machine: MachineRecord,
            *,
            payload: Any,
            host_state_dir: str,
            request: dict[str, Any],
            timeout_s: float,
        ) -> dict[str, Any]:
            del machine, payload, host_state_dir
            act = str(request["action"])
            captured.append((act, timeout_s, request.get("budget_s")))
            if act == "submit-acquire":
                return {
                    "ok": True,
                    "coordination_epoch": "ep-q",
                    "lease": {
                        "lease_id": "lease-q-150",
                        "owner": "alice",
                        "mode": "exclusive",
                        "state": "queued",
                        "priority": 0,
                        "fence_token": 0,
                        "queued_at": 100.0,
                        "activated_at": None,
                        "expires_at": 3700.0,
                        "released_at": None,
                        "container_name": None,
                        "gang_id": None,
                        "reason": None,
                        "allowed_phy_ids": [],
                        "service_ports": [],
                        "compile_budget": None,
                    },
                }
            clock[0] += 0.16  # Consume remaining 150ms during housekeep
            return {"ok": True, "coordination_epoch": "ep-q", "activated_leases": [], "leases": []}

    clock = [5000.0]

    def _fake_sleep(secs: float) -> None:
        clock[0] += secs

    client = HostQueueClient(registry=reg, transport=_SpyTransport(), data_home=data)  # type: ignore[arg-type]
    with (
        patch("mindie_agent.coord.host_queue_client.time.monotonic", side_effect=lambda: clock[0]),
        patch("mindie_agent.coord.host_queue_client.time.sleep", side_effect=_fake_sleep),
    ):
        # wait_s=0.40 -> first sleep consumes 0.25s, leaving exactly 0.15s for housekeep!
        client.submit_acquire(
            LeaseRequest(host_alias="a2-q", owner="alice", requested_count=1, wait_s=0.40),
            timeout_s=30.0,
        )
    hk = [item for item in captured if item[0] == "housekeep"]
    assert len(hk) == 1
    assert hk[0][1] == pytest.approx(0.15, abs=0.01)
    assert hk[0][2] == pytest.approx(0.15, abs=0.01)
    # After housekeep consumed remaining budget, status MUST NOT be called!
    assert not [item for item in captured if item[0] == "status"]
