# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""E2E integration: real subreaper_daemon (UDS) + real host_queue_remote.py (SQLite) disconnect release."""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import io
import json
import os
import shutil
import signal
import socket
import sys
import tempfile
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.coord import host_queue_remote as hqr
from mindie_agent.coord.api import (
    SERVICE_PORT_MAX,
    SERVICE_PORT_MIN,
    LeaseRequest,
    MachineRecord,
    ProcessAnchor,
)
from mindie_agent.coord.cli import CoordCliDeps
from mindie_agent.coord.cli import main as coord_main
from mindie_agent.coord.host_queue_client import (
    HostQueueClient,
    HostQueueError,
    LocalHostQueueTransport,
    build_lease_attachment,
    build_subreaper_exit_hook,
)
from mindie_agent.coord.machines import load_machines, machine_to_target_spec, upsert_machine
from mindie_agent.core.api import SpawnSpec, spawn_owned
from mindie_agent.core.process import pid_is_alive
from mindie_agent.core.sqlite import SqlitePolicy, open_database
from mindie_agent.remote.api import (
    JobLifecycleState,
    LeaseAttachment,
    RemoteJobState,
    SubreaperExitHook,
    SubreaperStartSpec,
    TargetSpec,
)
from mindie_agent.remote.ssh_pool import diagnose_connection
from mindie_agent.remote.subreaper_daemon import uds_call
from mindie_agent.remote.target import build_ssh_argv, endpoint_key_for_target

REPO_ROOT = Path(__file__).resolve().parents[2]
SUBREAPER_SCRIPT = REPO_ROOT / "mindie_agent" / "remote" / "subreaper_daemon.py"
requires_posix_uds = pytest.mark.skipif(
    sys.platform == "win32" or not hasattr(socket, "AF_UNIX"),
    reason="subreaper_daemon requires POSIX process primitives and AF_UNIX",
)

SAMPLE_A2_IDLE_2_CARDS = """
+------------------------------------------------------------------------------------------------+
| npu-smi 23.0.0                   Version: 23.0.0                                               |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     910B3               | OK            | 90.0        40                0    / 0             |
| 0                         | 0000:C1:00.0  | 0           1000 / 15143      1200 / 65536         |
+===========================+===============+====================================================+
| 1     910B3               | OK            | 90.0        40                0    / 0             |
| 0                         | 0000:81:00.0  | 0           1000 / 15143      1200 / 65536         |
+===========================+===============+====================================================+
+---------------------------+---------------+----------------------------------------------------+
| NPU     Chip              | Process id    | Process name             | Process memory(MB)      |
+===========================+===============+====================================================+
| No running processes found in NPU 0                                                            |
+===========================+===============+====================================================+
"""


def _wait_for_uds_ready(sock_path: Path, timeout_s: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        if sock_path.exists():
            try:
                return uds_call(sock_path, {"op": "ping"}, timeout_s=2.0)
            except Exception as exc:
                last_err = exc
        time.sleep(0.02)
    raise AssertionError(f"subreaper_daemon did not become ready at {sock_path}: {last_err}")


@contextlib.contextmanager
def _running_subreaper(tmp_path: Path) -> Iterator[tuple[Path, Path]]:
    """Launch a real local subreaper_daemon subprocess with macOS-safe <104B UDS sun_path."""
    run_dir = tmp_path / "sr"
    jobs_dir = tmp_path / "jobs"
    sock_path = run_dir / "daemon.sock"
    short_tmp_dir: Path | None = None
    if len(str(sock_path).encode("utf-8")) >= 98:
        temp_root = tempfile.gettempdir() if sys.platform == "win32" else "/tmp"
        short_tmp_dir = Path(tempfile.mkdtemp(prefix="msr-e2e-", dir=temp_root))
        run_dir = short_tmp_dir
        sock_path = run_dir / "daemon.sock"

    proc = spawn_owned(
        SpawnSpec(
            argv=(
                sys.executable,
                "-I",
                "-u",
                str(SUBREAPER_SCRIPT),
                "--run-dir",
                str(run_dir),
                "--jobs-dir",
                str(jobs_dir),
                "--idle-exit-s",
                "30",
            ),
            stdin_pipe=False,
            stdout_pipe=True,
            stderr_pipe=True,
            start_new_session=True,
            kill_tree=True,
        )
    )
    try:
        pong = _wait_for_uds_ready(sock_path)
        assert pong["ok"] is True and pong["protocol"] == 2
        yield (sock_path, jobs_dir)
    finally:
        if sock_path.exists():
            with contextlib.suppress(Exception):
                uds_call(sock_path, {"op": "shutdown"}, timeout_s=2.0)
        if proc.poll() is None:
            proc.terminate_tree(grace_s=0.5)
        proc.close()
        if short_tmp_dir is not None and short_tmp_dir.exists():
            shutil.rmtree(short_tmp_dir, ignore_errors=True)


class _LocalUdsSubreaperBridge:
    """Real SubreaperBridge delegating prepare/go directly to local subreaper_daemon over UDS."""

    def __init__(self, sock_path: Path, *, heartbeat_interval_override_s: int | None = None) -> None:
        self._sock_path = sock_path
        self._hb_override = heartbeat_interval_override_s
        self.last_go_reply: dict[str, Any] | None = None

    def prepare(self, target: TargetSpec, spec: SubreaperStartSpec) -> RemoteJobState:
        resp = uds_call(
            self._sock_path,
            {
                "op": "prepare",
                "job_id": spec.job_id or None,
                "command": spec.command,
                "cwd": spec.cwd,
                "yield_ms": spec.yield_ms,
                "timeout_ms": spec.timeout_ms,
                "extra_env": [list(pair) for pair in spec.extra_env],
                "gated": True,
                "description": spec.description,
            },
        )
        assert resp.get("ok") is True, f"prepare failed: {resp}"
        return RemoteJobState(
            job_id=str(resp["job_id"]),
            target_key=endpoint_key_for_target(target),
            state=JobLifecycleState.PREPARED,
        )

    def go(
        self,
        target: TargetSpec,
        job_id: str,
        env_inject: Mapping[str, str],
        lease_attachment: LeaseAttachment,
        exit_hooks: tuple[SubreaperExitHook, ...],
    ) -> None:
        del target
        la_dict = dataclasses.asdict(lease_attachment)
        if self._hb_override is not None:
            la_dict["heartbeat_interval_s"] = self._hb_override
        resp = uds_call(
            self._sock_path,
            {
                "op": "go",
                "job_id": job_id,
                "extra_env": [[k, v] for k, v in env_inject.items()],
                "lease_attachment": la_dict,
                "exit_hooks": [dataclasses.asdict(h) for h in exit_hooks],
            },
        )
        assert resp.get("ok") is True, f"go failed: {resp}"
        self.last_go_reply = resp


def _make_local_machine(alias: str = "a2-local") -> MachineRecord:
    return MachineRecord(
        alias=alias,
        ssh_host="127.0.0.1",
        ssh_port=22,
        ssh_user="tester",
    )


def _wait_until(predicate: Any, *, timeout_s: float = 6.0, poll_s: float = 0.03) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(poll_s)
    return bool(predicate())


def _safe_kill_pid(pid: int | None) -> None:
    if pid is None or pid <= 1:
        return
    if pid_is_alive(pid):
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGKILL)


def _install_fake_npu_ss_bin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_bin = tmp_path / "_fake_bin"
    fake_bin.mkdir(exist_ok=True)
    npu_smi = fake_bin / "npu-smi"
    npu_smi.write_text("#!/bin/sh\ncat <<'NPU'\n" + SAMPLE_A2_IDLE_2_CARDS + "NPU\n", encoding="utf-8")
    npu_smi.chmod(0o755)
    ss_bin = fake_bin / "ss"
    ss_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    ss_bin.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}")


@pytest.fixture
def reserved_service_port() -> Iterator[int]:
    """Keep another worker from listening on the port checked at real daemon exit."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as reservation:
        for port in range(SERVICE_PORT_MAX, SERVICE_PORT_MIN - 1, -1):
            try:
                reservation.bind(("127.0.0.1", port))
            except TimeoutError:
                raise
            except OSError as exc:
                if exc.errno != errno.EADDRINUSE:
                    raise
                continue
            yield port
            return
        pytest.fail("no free HostQueue service port on loopback")


@pytest.mark.tier1
@requires_posix_uds
def test_disconnect_resilient_prepare_go_immediate_lease_release_and_grandchild_drain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reserved_service_port: int,
) -> None:
    """Hard-kill client after prepare/go -> escaped grandchild drained & lease released immediately."""
    _install_fake_npu_ss_bin(tmp_path, monkeypatch)
    hq_dir = tmp_path / "hq-v2"
    prot_file = tmp_path / "protected_regular"
    prot_file.write_text("0\n", encoding="utf-8")

    transport = LocalHostQueueTransport(
        test_hooks={
            "_test_npu_smi_text": SAMPLE_A2_IDLE_2_CARDS,
            "_test_listening_ports": [],
            "_test_protected_regular_path": str(prot_file),
        },
        python_executable=sys.executable,
    )
    client = HostQueueClient(transport=transport, host_state_dir=str(hq_dir))
    machine = _make_local_machine()

    gc_pid_file = tmp_path / "escaped_grandchild.pid"
    main_done_file = tmp_path / "main_exited.marker"
    workload_script = tmp_path / "spawn_escaped_grandchild.py"
    workload_script.write_text(
        "\n".join(
            [
                "import os, subprocess, sys, time",
                "from pathlib import Path",
                f"gc_pid_path = Path({str(gc_pid_file)!r})",
                f"done_path = Path({str(main_done_file)!r})",
                "assert os.environ.get('ASCEND_RT_VISIBLE_DEVICES') == '0'",
                "assert os.environ.get('REMOTE_DEV_JOB_TOKEN')",
                "# Spawn a grandchild that escapes into its own session/process group (setsid)",
                "gc = subprocess.Popen(",
                "    [sys.executable, '-I', '-c', 'import time; time.sleep(60)'],",
                "    start_new_session=True,",
                "    stdin=subprocess.DEVNULL,",
                "    stdout=subprocess.DEVNULL,",
                "    stderr=subprocess.DEVNULL,",
                ")",
                "gc_pid_path.write_text(str(gc.pid), encoding='utf-8')",
                "print('GRANDCHILD_SPAWNED', gc.pid, flush=True)",
                "time.sleep(0.8)",
                "done_path.write_text(str(time.monotonic()), encoding='utf-8')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    gc_pid: int | None = None
    client_proc = None
    with _running_subreaper(tmp_path) as (sock_path, jobs_dir):
        try:
            bridge = _LocalUdsSubreaperBridge(sock_path)
            dispatched = client.submit_dispatched(
                LeaseRequest(
                    host_alias=machine.alias,
                    owner="e2e-tester",
                    mode="exclusive",
                    requested_count=1,
                    service_port_count=1,
                    requested_ports=(reserved_service_port,),
                    heartbeat_ttl_s=120.0,
                ),
                command=f"{sys.executable} -I {workload_script}",
                cwd=str(tmp_path),
                subreaper=bridge,
                machine=machine,
            )
            lease_id = dispatched.receipt.lease_id
            assert dispatched.receipt.state == "active"
            assert dispatched.receipt.allowed_phy_ids == (0,)
            assert dispatched.receipt.service_ports == (reserved_service_port,)
            assert transport.upload_count == 1

            # Spawn a separate real UDS client waiting on wait_event, then hard-kill it (SSH drop).
            waiter_code = (
                "import sys; sys.path.insert(0, sys.argv[1]); "
                "from mindie_agent.remote.subreaper_daemon import uds_call; "
                "uds_call(sys.argv[2], {'op': 'wait_event', 'job_id': sys.argv[3], "
                "'wait_ms': 15000, 'cursor': 999999}, timeout_s=20.0)"
            )
            client_proc = spawn_owned(
                SpawnSpec(
                    argv=(
                        sys.executable,
                        "-I",
                        "-c",
                        waiter_code,
                        str(REPO_ROOT),
                        str(sock_path),
                        dispatched.job_id,
                    ),
                    stdin_pipe=False,
                    stdout_pipe=True,
                    stderr_pipe=True,
                    start_new_session=True,
                )
            )

            # Wait until escaped grandchild has started and written its PID.
            assert _wait_until(gc_pid_file.is_file, timeout_s=5.0), "grandchild PID file not created"
            gc_pid = int(gc_pid_file.read_text(encoding="utf-8").strip())
            assert pid_is_alive(gc_pid), f"grandchild {gc_pid} exited prematurely"

            # Hard-kill the client connection abruptly while job + grandchild are active.
            os.kill(client_proc.pid, signal.SIGKILL)
            client_proc.wait(timeout=3.0)

            # Wait for main process exit and measure release latency (must be immediate, << 120s TTL).
            assert _wait_until(main_done_file.is_file, timeout_s=5.0), "main job did not finish"
            t_main_exit = time.monotonic()

            receipt_path = jobs_dir / dispatched.job_id / "exit_hooks_receipt.json"
            assert _wait_until(receipt_path.is_file, timeout_s=5.0), (
                "subreaper_daemon did not persist exit_hooks_receipt.json after disconnect"
            )
            release_latency_s = time.monotonic() - t_main_exit
            assert release_latency_s < 5.0, (
                f"Expected immediate release (<<120s TTL), got {release_latency_s:.2f}s"
            )

            hook_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            assert hook_receipt["drained_clean"] is True
            assert hook_receipt["hooks"][0]["kind"] == "hostqueue_release"
            assert hook_receipt["hooks"][0]["status"] == "ok", f"exit_hook failed: {hook_receipt}"
            assert hook_receipt["hooks"][0]["effective_quiet"] is True

            # Verify real HostQueue SQLite DB immediately released the lease and its service port.
            st = client.status(machine, lease_id=lease_id)
            assert st["ok"] is True and len(st["leases"]) == 1
            assert st["leases"][0]["state"] == "released", f"Lease not released: {st}"
            assert st["leases"][0]["service_ports"] == []
            assert st["ports"] == []

            # Verify escaped grandchild process was reaped/killed cleanly (no orphan sleeper).
            assert _wait_until(lambda: not pid_is_alive(gc_pid), timeout_s=3.0), (
                f"Escaped grandchild PID {gc_pid} survived subreaper drain!"
            )
        finally:
            if client_proc is not None:
                if client_proc.poll() is None:
                    client_proc.terminate_tree(grace_s=0.3)
                client_proc.close()
            _safe_kill_pid(gc_pid)


@pytest.mark.tier1
@requires_posix_uds
def test_subreaper_exit_hook_sqlite_fallback_matches_real_host_queue_schema(tmp_path: Path) -> None:
    """Path #2 SQLite fallback (when host_queue_script is absent) must match real 5-table DDL."""
    hq_dir = tmp_path / "hq-fallback"
    db_path = hq_dir / "queue.sqlite3"
    prot_file = tmp_path / "protected_regular"
    prot_file.write_text("0\n", encoding="utf-8")

    acq = hqr.handle_request(
        {
            "protocol_version": 2,
            "action": "submit-acquire",
            "host_state_dir": str(hq_dir),
            "lease_id": "compile-fb-1",
            "owner": "e2e-tester",
            "mode": "compile",
            "compile_slots": 2,
            "service_port_count": 1,
            "expected_epoch": "auto",
        },
        listening_ports=[],
        compile_budget_override={
            "memory_limit_mb": 16384,
            "cpu_quota_cores": 8.0,
            "total_workers": 8,
            "jobs_per_slot": 2,
        },
        protected_regular_path=str(prot_file),
    )
    assert acq["ok"] is True and acq["lease"]["state"] == "active"
    epoch = acq["coordination_epoch"]
    fence = acq["lease"]["fence_token"]

    with _running_subreaper(tmp_path) as (sock_path, jobs_dir):
        prep = uds_call(
            sock_path,
            {
                "op": "prepare",
                "job_id": "job-fb-01",
                "command": "printf 'fallback-ok\\n'",
                "cwd": str(tmp_path),
                "gated": True,
            },
        )
        assert prep["ok"] is True

        # Omit host_queue_script to exercise Path #2 direct SQLite fallback against real DB schema.
        go_res = uds_call(
            sock_path,
            {
                "op": "go",
                "job_id": "job-fb-01",
                "exit_hooks": [
                    {
                        "hook_id": "hq-fallback-rel",
                        "kind": "hostqueue_release",
                        "db_path": str(db_path),
                        "lease_id": "compile-fb-1",
                        "coordination_epoch": epoch,
                        "fence_token": fence,
                        "quiet": True,
                        "timeout_ms": 5000,
                    }
                ],
            },
        )
        assert go_res["ok"] is True

        receipt_path = jobs_dir / "job-fb-01" / "exit_hooks_receipt.json"
        assert _wait_until(receipt_path.is_file, timeout_s=5.0)
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        assert receipt["hooks"][0]["status"] == "error", f"Missing script must fail closed: {receipt}"
        assert "host_queue_script_missing" in str(receipt["hooks"][0].get("detail", ""))

    conn = open_database(db_path, policy=SqlitePolicy(readonly=True, create=False))
    assert conn is not None
    try:
        lease_row = conn.execute(
            "SELECT state FROM leases WHERE lease_id = 'compile-fb-1'"
        ).fetchone()
        ports_cnt = conn.execute(
            "SELECT COUNT(*) FROM ports WHERE lease_id = 'compile-fb-1'"
        ).fetchone()[0]
        slots_cnt = conn.execute(
            "SELECT COUNT(*) FROM compile_slots WHERE lease_id = 'compile-fb-1'"
        ).fetchone()[0]
        assert lease_row == ("active",)
        assert ports_cnt == 1
        assert slots_cnt == 1
    finally:
        conn.close()


@pytest.mark.tier1
@requires_posix_uds
def test_subreaper_local_heartbeat_extends_real_host_queue_lease(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real subreaper_daemon local heartbeat loop must renew expires_at in real queue.sqlite3."""
    _install_fake_npu_ss_bin(tmp_path, monkeypatch)
    hq_dir = tmp_path / "hq-hb"
    db_path = hq_dir / "queue.sqlite3"
    prot_file = tmp_path / "protected_regular"
    prot_file.write_text("0\n", encoding="utf-8")

    transport = LocalHostQueueTransport(
        test_hooks={
            "_test_npu_smi_text": SAMPLE_A2_IDLE_2_CARDS,
            "_test_listening_ports": [],
            "_test_protected_regular_path": str(prot_file),
        },
        python_executable=sys.executable,
    )
    client = HostQueueClient(transport=transport, host_state_dir=str(hq_dir))
    machine = _make_local_machine("a2-hb")

    with _running_subreaper(tmp_path) as (sock_path, jobs_dir):
        bridge = _LocalUdsSubreaperBridge(sock_path, heartbeat_interval_override_s=1)
        dispatched = client.submit_dispatched(
            LeaseRequest(
                host_alias=machine.alias,
                owner="hb-tester",
                mode="exclusive",
                requested_count=1,
                heartbeat_ttl_s=60.0,
            ),
            command=f"{sys.executable} -I -c 'import time; time.sleep(2.3)'",
            cwd=str(tmp_path),
            subreaper=bridge,
            machine=machine,
        )
        lease_id = dispatched.receipt.lease_id

        conn = open_database(db_path, policy=SqlitePolicy(readonly=True, create=False))
        assert conn is not None
        try:
            initial_hb, initial_exp = conn.execute(
                "SELECT last_heartbeat_at, expires_at FROM leases WHERE lease_id = ?",
                (lease_id,),
            ).fetchone()
        finally:
            conn.close()

        def _hb_advanced() -> bool:
            c = open_database(db_path, policy=SqlitePolicy(readonly=True, create=False))
            assert c is not None
            try:
                row = c.execute(
                    "SELECT last_heartbeat_at, expires_at FROM leases WHERE lease_id = ?",
                    (lease_id,),
                ).fetchone()
                return bool(row and row[0] > initial_hb and row[1] > initial_exp)
            finally:
                c.close()

        assert _wait_until(_hb_advanced, timeout_s=4.0), (
            "subreaper_daemon local heartbeat did not advance last_heartbeat_at / expires_at"
        )

        # Wait for job completion and verify in-place exit_hooks release the lease cleanly.
        receipt_path = jobs_dir / dispatched.job_id / "exit_hooks_receipt.json"
        assert _wait_until(receipt_path.is_file, timeout_s=5.0)
        st = client.status(machine, lease_id=lease_id)
        assert st["leases"][0]["state"] == "released"


@pytest.mark.tier1
@requires_posix_uds
def test_prepare_go_lock_anchor_and_status_zero_write_lock_e2e(tmp_path: Path) -> None:
    """Real prepare/go job.lock flock anchor + read-only HostQueue status with 0 write locks."""
    hq_dir = tmp_path / "hq-anchor"
    db_path = hq_dir / "queue.sqlite3"
    prot_file = tmp_path / "protected_regular"
    prot_file.write_text("0\n", encoding="utf-8")

    transport = LocalHostQueueTransport(
        test_hooks={
            "_test_npu_smi_text": SAMPLE_A2_IDLE_2_CARDS,
            "_test_listening_ports": [],
            "_test_protected_regular_path": str(prot_file),
        },
        python_executable=sys.executable,
    )
    client = HostQueueClient(transport=transport, host_state_dir=str(hq_dir))
    machine = _make_local_machine("a2-anchor")

    with _running_subreaper(tmp_path) as (sock_path, _jobs_dir):
        prep = uds_call(
            sock_path,
            {
                "op": "prepare",
                "job_id": "job-anchor-01",
                "command": f"{sys.executable} -I -c 'import time; time.sleep(15)'",
                "cwd": str(tmp_path),
                "gated": True,
            },
        )
        assert prep["ok"] is True
        lock_path = str(prep["lock_path"])
        assert Path(lock_path).is_file()

        receipt = client.submit_acquire(
            LeaseRequest(
                host_alias=machine.alias,
                owner="anchor-user",
                mode="exclusive",
                requested_count=1,
            ),
            machine=machine,
        )
        assert receipt.state == "active"

        # Before go: job.lock is not yet locked -> anchor not alive.
        assert hqr.is_anchor_alive({"lock_path": lock_path}) is False

        # Start job -> subreaper holds exclusive flock on job.lock.
        la = build_lease_attachment(receipt, host_state_dir=str(hq_dir), payload=client.payload)
        eh = build_subreaper_exit_hook(receipt, host_state_dir=str(hq_dir), payload=client.payload)
        go_res = uds_call(
            sock_path,
            {
                "op": "go",
                "job_id": "job-anchor-01",
                "lease_attachment": dataclasses.asdict(la),
                "exit_hooks": [dataclasses.asdict(eh)],
            },
        )
        assert go_res["ok"] is True and go_res["state"] == "running"
        assert hqr.is_anchor_alive({"lock_path": lock_path}) is True

        # Register ProcessAnchor in HostQueue SQLite DB.
        anchored = client.anchor(
            machine,
            lease_id=receipt.lease_id,
            coordination_epoch=receipt.coordination_epoch,
            fence_token=receipt.fence_token,
            process_anchor=ProcessAnchor(
                host_pid=int(go_res["pid"]),
                start_ticks=int(go_res["start_ticks"] or 0),
                boot_id=str(go_res["boot_id"] or "local"),
                lock_path=lock_path,
            ),
        )
        assert anchored.state == "active"

        # Hold a BEGIN IMMEDIATE write transaction on queue.sqlite3 and verify status takes 0 write locks.
        writer = open_database(db_path, policy=SqlitePolicy(create=False))
        assert writer is not None
        try:
            writer.execute("BEGIN IMMEDIATE;")
            st = client.status(machine, lease_id=receipt.lease_id)
            assert st["ok"] is True and st["leases"][0]["state"] == "active"
            writer.execute("ROLLBACK;")
        finally:
            writer.close()

        # Stop job cleanly -> job.lock flock must be released while lock file itself stays on disk.
        stopped = uds_call(
            sock_path,
            {"op": "stop", "job_id": "job-anchor-01", "grace_ms": 200, "drain_ms": 3500},
        )
        assert stopped["ok"] is True and stopped["job"]["state"] == "killed"
        assert Path(lock_path).is_file()
        assert hqr.is_anchor_alive({"lock_path": lock_path}) is False


@pytest.mark.tier1
@pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("ssh") is None,
    reason="requires native OpenSSH and a Linux HostQueue",
)
def test_lease_run_compile_and_host_queue_use_explicit_jump(tmp_path: Path) -> None:
    """A closed jump and a DNS-invalid destination yield different native SSH failures."""
    machines_path = tmp_path / "machines.json"
    host_state_dir = str(tmp_path / "queue")
    downstream = f"{'a' * 64}.invalid"
    with socket.socket() as jump_socket:
        # Reserve a port without listening so a native connect is refused.
        jump_socket.bind(("127.0.0.1", 0))
        jump = f"127.0.0.1:{jump_socket.getsockname()[1]}"
        routed = upsert_machine(
            MachineRecord(
                alias="routed", ssh_host=downstream, ssh_port=22, ssh_user="qa",
                extra_fields=(("proxy_jump", jump),),
            ),
            path=machines_path,
        )
        direct = dataclasses.replace(routed, alias="direct", extra_fields=())
        upsert_machine(direct, path=machines_path)
        config_file = Path.home() / ".ssh" / "config"
        config_file.parent.mkdir()
        config_file.write_text("Host *\n    BatchMode yes\n", encoding="utf-8")

        argv = build_ssh_argv(machine_to_target_spec(routed), "true")
        jump_index = argv.index("-J")
        assert argv.count("-J") == 1
        assert argv[jump_index:jump_index + 2] == ("-J", jump)

        registry = load_machines(path=machines_path)
        # Replay telemetry for acquisition but let native OpenSSH perform dispatch.
        local_queue = HostQueueClient(
            registry=registry,
            transport=LocalHostQueueTransport(
                test_hooks={"_test_npu_smi_text": SAMPLE_A2_IDLE_2_CARDS, "_test_listening_ports": []},
                python_executable=sys.executable,
            ),
            host_state_dir=host_state_dir,
            data_home=tmp_path,
        )
        for action, flag in (("run", "--count"), ("compile", "--slots")):
            for alias, error in (
                (routed.alias, "ssh_connect_refused"),
                (direct.alias, "ssh_name_resolution_failed"),
            ):
                stdout = io.StringIO()
                deps = CoordCliDeps(
                    machines_path=machines_path, config_home=tmp_path, data_home=tmp_path,
                    host_queue_client=local_queue, stdout=stdout, stderr=io.StringIO(),
                )
                code = coord_main(["lease", action, alias, flag, "1", "--json", "--", "true"], deps=deps)
                result = json.loads(stdout.getvalue())
                assert code == 1, result
                assert result["error_code"] == error

        ssh_queue = HostQueueClient(registry=registry, host_state_dir=host_state_dir, data_home=tmp_path)
        with pytest.raises(HostQueueError, match="Connection refused"):
            ssh_queue.status(routed, timeout_s=4)
        with pytest.raises(HostQueueError, match="Could not resolve hostname"):
            ssh_queue.status(direct, timeout_s=4)

        invalid_jump = machine_to_target_spec(dataclasses.replace(
            routed, ssh_host="downstream.example", extra_fields=(("proxy_jump", downstream),),
        ))
        report = diagnose_connection(invalid_jump, timeout_s=4)
        assert report.diagnosis == "ssh_name_resolution_failed"
        assert downstream not in json.dumps(dataclasses.asdict(report))
