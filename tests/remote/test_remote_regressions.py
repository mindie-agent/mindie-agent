# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Focused Tier-1 regression tests for #5 (subreaper<->host_queue), #8 (RPC cancel), and #17 (run_remote_python_json)."""

from __future__ import annotations

import os
import shutil
import signal
import sqlite3
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import mindie_agent.remote as remote_pkg
import pytest
from mindie_agent.check import checkpoint as check_ckpt
from mindie_agent.check import env_check as check_env
from mindie_agent.coord import host_queue_remote as hqr
from mindie_agent.coord.host_queue_client import load_host_queue_payload as _load_hq_payload
from mindie_agent.core.api import (
    Deadline,
    SpawnSpec,
    new_cancellation_token,
    pid_is_alive,
    spawn_owned,
)
from mindie_agent.debugger import slim_moe as dbg_slim
from mindie_agent.debugger import triage as dbg_triage
from mindie_agent.remote import (
    AuthProfile,
    RpcConnection,
    RpcConnectionPool,
    TargetSpec,
    UncertainSubmissionError,
    run_remote_python_json,
)
from mindie_agent.remote import subreaper_daemon as sr
from mindie_agent.remote.subreaper_daemon import SubreaperDaemon, uds_call

_REPO_ROOT = Path(__file__).resolve().parents[2]
_RPC_WORKER = _REPO_ROOT / "mindie_agent" / "remote" / "rpc_worker.py"
_SUBREAPER = _REPO_ROOT / "mindie_agent" / "remote" / "subreaper_daemon.py"
_COMPILE_BUDGET = {
    "memory_limit_mb": 8192,
    "cpu_quota_cores": 4.0,
    "total_workers": 4,
    "jobs_per_slot": 2,
}


def _acquire_compile_lease(state_dir: Path, lease_id: str, *, now: float = 1000.0) -> dict[str, Any]:
    res = hqr.handle_request(
        {
            "protocol_version": 2,
            "action": "submit-acquire",
            "host_state_dir": str(state_dir),
            "lease_id": lease_id,
            "owner": "tester",
            "mode": "compile",
            "compile_slots": 1,
            "service_port_count": 1,
        },
        now=now,
        listening_ports=[],
        compile_budget_override=_COMPILE_BUDGET,
    )
    assert res["ok"] is True and res["lease"]["state"] == "active"
    return res


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform == "win32", reason="subreaper_daemon is POSIX-only")
def test_hostqueue_release_requires_versioned_ack_and_current_ownership(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Release and heartbeat reconcile against the live HostQueue protocol and database."""
    sdir = tmp_path / "hq"
    db = sdir / "queue.sqlite3"
    daemon = SubreaperDaemon(run_dir=tmp_path / "run", jobs_dir=tmp_path / "jobs")
    ss = tmp_path / "ss"
    ss.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    ss.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")

    # Exercise heartbeat and release through the deployed helper.
    t0 = time.time() - 5.0
    r1 = _acquire_compile_lease(sdir, "L1", now=t0)
    ep, ft1 = r1["coordination_epoch"], int(r1["lease"]["fence_token"])

    job = daemon._build_job_from_req(
        {
            "job_id": "j-hb",
            "command": "true",
            "cwd": str(tmp_path),
            "lease_attachment": {
                "host_queue_script": str((lambda p: (p.parent.mkdir(parents=True, exist_ok=True), p.exists() or (p.write_bytes(_load_hq_payload().source_bytes), p.chmod(0o700)), p)[2])(tmp_path / "_hq_zipapp" / "hq.py")),
                "host_state_dir": str(sdir),
                "db_path": str(db),
                "lease_id": "L1",
                "coordination_epoch": ep,
                "fence_token": ft1,
            },
        }
    )
    daemon._send_local_heartbeat(job)
    con = sqlite3.connect(db)
    hb_row = con.execute("SELECT last_heartbeat_at, expires_at FROM leases WHERE lease_id='L1'").fetchone()
    con.close()
    assert hb_row is not None and hb_row[0] > t0 and hb_row[1] > t0 + 120.0

    status1, _ = daemon._run_hostqueue_release_hook(
        {
            "db_path": str(db),
            "host_state_dir": str(sdir),
            "lease_id": "L1",
            "coordination_epoch": ep,
            "fence_token": ft1,
            "host_queue_script": str((lambda p: (p.parent.mkdir(parents=True, exist_ok=True), p.exists() or (p.write_bytes(_load_hq_payload().source_bytes), p.chmod(0o700)), p)[2])(tmp_path / "_hq_zipapp" / "hq.py")),
        },
        effective_quiet=True,
        timeout_s=5.0,
    )
    assert status1 == "ok"

    live = _acquire_compile_lease(sdir, "L-live", now=time.time())
    hook = {
        "db_path": str(db), "host_state_dir": str(sdir), "lease_id": "L-live",
        "coordination_epoch": ep, "fence_token": live["lease"]["fence_token"],
    }

    def assert_lease_active():
        response = hqr.handle_request({
            "protocol_version": 2, "action": "status", "db_path": str(db), "lease_id": "L-live",
        })
        lease, = response["leases"]
        assert lease["state"] == "active"
        assert any(slot["lease_id"] == "L-live" for slot in response["compile_slots"])
        assert any(port["lease_id"] == "L-live" for port in response["ports"])

    helper = tmp_path / "unconfirmed_release.py"
    invalid_replies = (
        ("", "missing_release_ack"),
        ("invalid JSON", "missing_release_ack"),
        ('{"ok":true}', "invalid_release_ack"),
        ('{"ok":true,"lease":{"lease_id":"another","state":"released"}}', "invalid_release_ack"),
        ('{"ok":true,"lease":{"lease_id":"L-live","state":"active"}}', "invalid_release_ack"),
    )
    for stdout, diagnostic in invalid_replies:
        helper.write_text(f"print({stdout!r})\n", encoding="utf-8")
        status, detail = daemon._run_hostqueue_release_hook(
            {**hook, "host_queue_script": str(helper)}, effective_quiet=True, timeout_s=5.0,
        )
        assert status == "error" and detail.startswith(diagnostic)
        assert_lease_active()

    for unavailable in (None, str(tmp_path / "missing_helper.py"), str(tmp_path)):
        status, detail = daemon._run_hostqueue_release_hook(
            {**hook, "host_queue_script": unavailable}, effective_quiet=True, timeout_s=5.0,
        )
        assert status == "error" and detail
        assert_lease_active()

    missing_db = tmp_path / "missing.sqlite3"
    status, _ = daemon._run_hostqueue_release_hook(
        {**hook, "db_path": str(missing_db), "host_queue_script": str((lambda p: (p.parent.mkdir(parents=True, exist_ok=True), p.exists() or (p.write_bytes(_load_hq_payload().source_bytes), p.chmod(0o700)), p)[2])(tmp_path / "_hq_zipapp" / "hq.py"))},
        effective_quiet=True, timeout_s=5.0,
    )
    assert status == "error" and not missing_db.exists()

    for patch, mismatch in (
        ({"fence_token": hook["fence_token"] + 1}, "fence_mismatch"),
        ({"coordination_epoch": "stale-epoch"}, "epoch_mismatch"),
    ):
        status, detail = daemon._run_hostqueue_release_hook(
            {**hook, **patch, "host_queue_script": str((lambda p: (p.parent.mkdir(parents=True, exist_ok=True), p.exists() or (p.write_bytes(_load_hq_payload().source_bytes), p.chmod(0o700)), p)[2])(tmp_path / "_hq_zipapp" / "hq.py"))}, effective_quiet=True, timeout_s=5.0,
        )
        assert status == "error" and f"stale_release_ownership:{mismatch}" in detail
        assert_lease_active()

    status, _ = daemon._run_hostqueue_release_hook(
        {**hook, "host_queue_script": str((lambda p: (p.parent.mkdir(parents=True, exist_ok=True), p.exists() or (p.write_bytes(_load_hq_payload().source_bytes), p.chmod(0o700)), p)[2])(tmp_path / "_hq_zipapp" / "hq.py"))}, effective_quiet=True, timeout_s=5.0,
    )
    assert status == "ok"
    response = hqr.handle_request({
        "protocol_version": 2, "action": "status", "db_path": str(db), "lease_id": "L-live",
    })
    lease, = response["leases"]
    assert lease["state"] == "released"
    assert all(item["lease_id"] != "L-live" for item in (*response["ports"], *response["compile_slots"]))


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform == "win32", reason="Short helpers use POSIX child wait status")
def test_short_helper_reports_lost_wait_status_with_real_child():
    assert sr._run_short_helper_posix(
        [sys.executable, "-c", "raise SystemExit(17)"], timeout_s=2.0,
    ) == (17, "")
    old_handler = signal.signal(signal.SIGCHLD, signal.SIG_IGN)
    try:
        with pytest.raises(sr._HelperExitUnconfirmed, match="Wait status unavailable"):
            sr._run_short_helper_posix(
                [sys.executable, "-c", "print('helper ran')"], timeout_s=2.0,
            )
    finally:
        signal.signal(signal.SIGCHLD, old_handler)


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform != "linux", reason="Tests Linux process observations and forces the non-proc branch")
@pytest.mark.parametrize("observer", ["proc", "container", "ps"])
def test_unavailable_drain_observation_preserves_active_lease(tmp_path, monkeypatch, observer):
    sdir = tmp_path / "hq"
    db = sdir / "queue.sqlite3"
    acquired = _acquire_compile_lease(sdir, "lease-drain", now=time.time())
    hook = {
        "hook_id": "lease-release", "kind": "hostqueue_release", "host_queue_script": str((lambda p: (p.parent.mkdir(parents=True, exist_ok=True), p.exists() or (p.write_bytes(_load_hq_payload().source_bytes), p.chmod(0o700)), p)[2])(tmp_path / "_hq_zipapp" / "hq.py")),
        "host_state_dir": str(sdir), "db_path": str(db), "lease_id": "lease-drain",
        "coordination_epoch": acquired["coordination_epoch"],
        "fence_token": acquired["lease"]["fence_token"],
    }
    if observer == "container":
        docker = tmp_path / "docker"
        docker.write_text(
            "#!/bin/sh\n"
            "case \"$*\" in *scan_complete*) printf 'docker could not enumerate\\n' >&2; exit 125;; esac\n"
            "exit 0\n",
            encoding="utf-8",
        )
        docker.chmod(0o700)
        monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)

    daemon = SubreaperDaemon(run_dir=tmp_path / "run", jobs_dir=tmp_path / "jobs")
    job = daemon._build_job_from_req({
        "job_id": "job-observation", "command": "true", "cwd": str(tmp_path), "exit_hooks": [hook],
        **({"container_id": "a" * 64} if observer == "container" else {}),
    })
    daemon._jobs[job.job_id] = job
    daemon._launch_job_process(job)
    try:
        deadline = time.monotonic() + 2.0
        while not job.main_exited and time.monotonic() < deadline:
            daemon._reap_children()
            time.sleep(0.01)
        assert job.main_exited and job.exit_code == 0

        with monkeypatch.context() as boundary:
            if observer == "proc":
                original_iterdir = Path.iterdir

                def iterdir(path):
                    if path == Path("/proc"):
                        raise PermissionError("process list is unreadable")
                    return original_iterdir(path)

                boundary.setattr(Path, "iterdir", iterdir)
            elif observer == "ps":
                original_exec = os.execvpe

                def execvpe(file, argv, env):
                    if file == "/bin/ps":
                        return original_exec(sys.executable, [sys.executable, "-c", "raise SystemExit(2)"], env)
                    return original_exec(file, argv, env)

                boundary.setattr(os, "execvpe", execvpe)
                boundary.setattr(sys, "platform", "darwin")

            job.stop_drain_deadline_mono = time.monotonic() - 1.0
            daemon._tick_timers()

        state = job.to_state_dict()
        assert state["drained"] is True and state["drained_clean"] is False
        assert "drain_observation_unavailable:" in state["lease_error"]
        receipt, = state["exit_hooks_receipt"]["hooks"]
        assert receipt["status"] == "error" and receipt["effective_quiet"] is False
        response = hqr.handle_request({
            "protocol_version": 2, "action": "status", "db_path": str(db), "lease_id": "lease-drain",
        })
        lease, = response["leases"]
        assert lease["state"] == "active"
    finally:
        daemon._sel.close()


@pytest.mark.tier0
@pytest.mark.skipif(sys.platform != "linux", reason="Tests Linux process identity records")
def test_proc_scan_rejects_missing_or_corrupt_live_identity(tmp_path):
    proc = tmp_path / "proc"
    member = proc / "5555"
    member.mkdir(parents=True)
    token = tmp_path.name
    scan = {
        "daemon_pid": 100, "my_uid": os.getuid(), "job_pgid": 4321,
        "job_start_ticks": 987654, "job_token": token, "proc_root": proc,
    }
    with pytest.raises(sr._ProcessObservationError, match="Missing process stat"):
        sr.scan_matching_descendants(**scan)
    (member / "stat").write_text("corrupt stat", encoding="utf-8")
    with pytest.raises(sr._ProcessObservationError, match="Malformed process stat"):
        sr.scan_matching_descendants(**scan)
    (member / "stat").write_text(
        "5555 (escaped worker) S 100 9999 9999 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 999000 0 0",
        encoding="utf-8",
    )
    with pytest.raises(sr._ProcessObservationError, match="Missing process environment"):
        sr.scan_matching_descendants(**scan)
    (member / "environ").write_bytes(f"{sr.REMOTE_DEV_JOB_TOKEN_ENV}={token}\x00".encode())
    assert sr.scan_matching_descendants(**scan) == [(5555, 999000)]


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform == "win32", reason="subreaper_daemon is POSIX-only")
def test_subreaper_escaped_grandchild_drain_on_normal_exit(tmp_path: Path) -> None:
    """Regression for #5 Bug #3: escaped setsid() grandchild carrying job token is killed on main exit."""
    short_run = Path(tempfile.mkdtemp(prefix="msr-reg-", dir=None if sys.platform == "win32" else "/tmp"))
    sock_path = short_run / "daemon.sock"
    jobs_dir = tmp_path / "jobs"
    pid_file = tmp_path / "grandchild.pid"

    daemon_proc = spawn_owned(
        SpawnSpec(
            argv=(
                sys.executable,
                "-I",
                "-u",
                str(_SUBREAPER),
                "--run-dir",
                str(short_run),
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
        ready_deadline = time.monotonic() + 5.0
        while time.monotonic() < ready_deadline:
            returncode = daemon_proc.poll()
            assert returncode is None, f"Subreaper exited during startup with status {returncode}"
            try:
                ping = uds_call(sock_path, {"op": "ping"}, timeout_s=0.5)
            except (FileNotFoundError, ConnectionRefusedError):
                time.sleep(0.02)
                continue
            assert ping["ok"] is True, ping
            break
        else:
            pytest.fail(f"Subreaper did not answer ping at {sock_path}")
        assert daemon_proc.poll() is None

        launcher = (
            f"{sys.executable} -I -c "
            f"\"import subprocess, sys; "
            f"p = subprocess.Popen([sys.executable, '-I', '-c', 'import time; time.sleep(30)'], "
            f"start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
            f"open({str(pid_file)!r}, 'w').write(str(p.pid))\""
        )
        res = uds_call(
            sock_path,
            {"op": "exec_fast", "job_id": "job-esc-01", "command": launcher, "cwd": str(tmp_path), "yield_ms": 0},
        )
        assert res["ok"] is True

        st: dict[str, Any] = {}
        wait_deadline = time.monotonic() + 5.0
        while time.monotonic() < wait_deadline:
            st = uds_call(sock_path, {"op": "status", "job_id": "job-esc-01"})
            if st.get("job", {}).get("state") == "completed":
                break
            time.sleep(0.05)
        assert pid_file.is_file()
        grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())
        assert st["job"]["state"] == "completed"
        assert pid_is_alive(grandchild_pid) is False

        assert daemon_proc.poll() is None
        assert uds_call(sock_path, {"op": "shutdown"})["ok"] is True
        assert daemon_proc.wait(timeout=5.0) == 0
    finally:
        if daemon_proc.poll() is None:
            daemon_proc.terminate_tree(grace_s=0.5)
        daemon_proc.close()
        shutil.rmtree(short_run, ignore_errors=True)


@pytest.mark.tier1
def test_rpc_connection_call_wakes_promptly_on_cancel_without_waiter_leak() -> None:
    """Regression for #8: RpcConnection.call wakes immediately on cancel_token.cancel() with 0 leaked waiters."""
    proc = spawn_owned(
        SpawnSpec(
            argv=(sys.executable, "-I", "-u", str(_RPC_WORKER)),
            stdin_pipe=True,
            stdout_pipe=True,
            stderr_pipe=True,
            start_new_session=True,
            kill_tree=True,
        )
    )
    assert proc.stdin is not None and proc.stdout is not None
    conn = RpcConnection(
        pool_key=("127.0.0.1", 22, "tester", "host", None),
        stdin=proc.stdin,
        stdout=proc.stdout,
        stderr=proc.stderr,
        process=proc,
    )
    try:
        conn.wait_ready(Deadline.from_timeout(5.0))
        tok = new_cancellation_token()
        timer = threading.Timer(0.2, lambda: tok.cancel("client_cancelled"))
        timer.start()
        t0 = time.monotonic()
        with pytest.raises(UncertainSubmissionError) as exc_info:
            conn.call(
                "python",
                {"code_key": "k-cancel", "source": "import time; time.sleep(3.0)"},
                deadline=Deadline.from_timeout(5.0),
                cancel_token=tok,
            )
        elapsed = time.monotonic() - t0
        timer.join(timeout=1.0)
        assert exc_info.value.code == "rpc_cancelled_in_flight"
        assert elapsed < 1.5, f"Expected prompt wake (~0.2s), took {elapsed:.2f}s"
        assert len(getattr(tok, "_waiters", ())) == 0
    finally:
        conn.close()


@pytest.mark.tier1
def test_run_remote_python_json_export_and_live_rpc_worker_roundtrip() -> None:
    """Regression for #17: mindie_agent.remote.run_remote_python_json resolved by all 4 callers & passes stdin JSON."""
    assert hasattr(remote_pkg, "run_remote_python_json")
    for mod in (check_env, check_ckpt, dbg_triage, dbg_slim):
        assert mod._resolve_default_remote_runner() is run_remote_python_json

    def _local_connector(
        tgt: TargetSpec,
        _prof: AuthProfile | None,
        id_hash: str,
        _deadline: Deadline,
    ) -> RpcConnection:
        proc = spawn_owned(
            SpawnSpec(
                argv=(sys.executable, "-I", "-u", str(_RPC_WORKER)),
                stdin_pipe=True,
                stdout_pipe=True,
                stderr_pipe=True,
                start_new_session=True,
                kill_tree=True,
            )
        )
        assert proc.stdin is not None and proc.stdout is not None
        return RpcConnection(
            pool_key=tgt.pool_key(id_hash),
            stdin=proc.stdin,
            stdout=proc.stdout,
            stderr=proc.stderr,
            process=proc,
        )

    pool = RpcConnectionPool(connector=_local_connector)
    try:
        target = TargetSpec(host="127.0.0.1", port=22, user="tester")
        # Verify real stdin payload roundtrip with real check_env remote script
        res = run_remote_python_json(
            target,
            check_env.build_remote_env_script(),
            {"pid": None, "check_shm": False},
            pool=pool,
            deadline=Deadline.from_timeout(10.0),
        )
        assert isinstance(res, dict) and isinstance(res.get("env"), dict)
        assert res["env_truncated"] is False
    finally:
        pool.close_all()


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform == "win32", reason="Subreaper helper split streams use POSIX pipes")
def test_bug44_hostqueue_release_hook_ignores_stderr_warnings_and_preserves_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BUG-44: stderr warnings (e.g. Python 3.14 SyntaxWarning) never break release hook JSON parsing."""
    ss = tmp_path / "ss"
    ss.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    ss.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    sdir = tmp_path / "hq"
    db = sdir / "queue.sqlite3"
    acq = _acquire_compile_lease(sdir, "L-bug44", now=time.time())
    ep = acq["coordination_epoch"]
    ft = int(acq["lease"]["fence_token"])
    daemon = sr.SubreaperDaemon(run_dir=tmp_path / "run", jobs_dir=tmp_path / "jobs")
    try:
        # 1. Helper emits Python 3.14 SyntaxWarning + >70 KiB noise on stderr while returning valid JSON on stdout.
        hq_real = tmp_path / "_hq_zipapp" / "hq.py"
        hq_real.parent.mkdir(parents=True, exist_ok=True)
        hq_real.write_bytes(_load_hq_payload().source_bytes)
        hq_real.chmod(0o700)
        noisy_wrapper = tmp_path / "noisy_hq_wrapper.py"
        noisy_wrapper.write_text(
            "import subprocess, sys\n"
            "sys.stderr.write(\"/tmp/hq.py:723: SyntaxWarning: 'return' in a 'finally' block\\n\")\n"
            "sys.stderr.write('W' * 70000 + '\\n')\n"
            "sys.stderr.flush()\n"
            f"proc = subprocess.run([sys.executable, '-I', {str(hq_real)!r}], input=sys.stdin.buffer.read())\n"
            "raise SystemExit(proc.returncode)\n",
            encoding="utf-8",
        )
        noisy_wrapper.chmod(0o700)
        status, detail = daemon._run_hostqueue_release_hook(
            {
                "db_path": str(db),
                "host_state_dir": str(sdir),
                "lease_id": "L-bug44",
                "coordination_epoch": ep,
                "fence_token": ft,
                "host_queue_script": str(noisy_wrapper),
            },
            effective_quiet=True,
            timeout_s=5.0,
        )
        assert status == "ok", f"Expected release ok despite stderr warning, got {status}: {detail}"
        assert "SyntaxWarning" not in (detail or "")
        st = hqr.handle_request({"protocol_version": 2, "action": "status", "db_path": str(db), "lease_id": "L-bug44"})
        assert st["leases"][0]["state"] == "released"

        # 2. Invalid stdout still fails closed AND preserves stderr diagnostic context.
        bad_helper = tmp_path / "bad_hq_helper.py"
        bad_helper.write_text(
            "import sys\n"
            "sys.stderr.write('boom-diagnostic-on-stderr\\n')\n"
            "sys.stdout.write('not-json\\n')\n",
            encoding="utf-8",
        )
        bad_helper.chmod(0o700)
        err_status, err_detail = daemon._run_hostqueue_release_hook(
            {
                "db_path": str(db),
                "host_state_dir": str(sdir),
                "lease_id": "L-bug44",
                "coordination_epoch": ep,
                "fence_token": ft,
                "host_queue_script": str(bad_helper),
            },
            effective_quiet=True,
            timeout_s=5.0,
        )
        assert err_status == "error"
        assert err_detail is not None and err_detail.startswith("missing_release_ack:")
        assert "boom-diagnostic-on-stderr" in err_detail
    finally:
        daemon._sel.close()
