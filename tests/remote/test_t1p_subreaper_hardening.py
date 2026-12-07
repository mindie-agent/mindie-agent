# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""TRACK1-FINAL-POLISH regressions for H1H2 P1-1, P1-3, P1-4, and P2-3 in remote/*."""

from __future__ import annotations

import concurrent.futures
import contextlib
import json
import os
import shutil
import socket
import stat
import struct
import sys
import tempfile
import time
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.coord import host_queue_remote as hqr
from mindie_agent.coord.api import ContainerBinding, MachineRecord
from mindie_agent.coord.host_queue_client import load_host_queue_payload as _load_hq_payload
from mindie_agent.coord.lease_manager import RemoteManagedJobBridge
from mindie_agent.coord.machines import upsert_machine
from mindie_agent.core.api import SpawnSpec, spawn_owned
from mindie_agent.remote import ops_exec, ssh_pool
from mindie_agent.remote import rpc_worker as rw
from mindie_agent.remote.api import (
    ContainerMode,
    JobLifecycleState,
    LeaseAttachment,
    SubreaperStartSpec,
)
from mindie_agent.remote.ops_exec import go_gated_job, prepare_gated_job
from mindie_agent.remote.ops_files import get_rpc_worker_source
from mindie_agent.remote.subreaper_daemon import uds_call
from mindie_agent.remote.target import get_job_state, machines_json_path, resolve_target

REPO_ROOT = Path(__file__).resolve().parents[2]
SUBREAPER_SCRIPT = REPO_ROOT / "mindie_agent" / "remote" / "subreaper_daemon.py"

_LEGACY_DAEMON_TEMPLATE = """\
import argparse, fcntl, json, os, socket, struct, sys
from pathlib import Path

HDR = struct.Struct("!I")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--jobs-dir", type=Path, default=None)
    p.add_argument("--idle-exit-s", type=float, default=30.0)
    args = p.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    lfd = os.open(args.run_dir / "daemon.lock", os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(lfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    sock_path = args.run_dir / "daemon.sock"
    if sock_path.exists():
        sock_path.unlink()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(16)
    active_jobs = __ACTIVE_JOBS__
    go_calls = 0
    try:
        while True:
            conn, _ = srv.accept()
            with conn:
                hdr = b""
                while len(hdr) < 4:
                    c = conn.recv(4 - len(hdr))
                    if not c:
                        break
                    hdr += c
                if len(hdr) < 4:
                    continue
                (n,) = HDR.unpack(hdr)
                body = b""
                while len(body) < n:
                    c = conn.recv(n - len(body))
                    if not c:
                        break
                    body += c
                req = json.loads(body.decode("utf-8"))
                op = req.get("op")
                if op == "ping":
                    # Pre-H1 ping: NO capabilities field!
                    resp = {"ok": True, "pid": os.getpid(), "active_jobs": active_jobs, "gated_jobs": 0, "protocol": 2}
                elif op == "shutdown":
                    resp = {"ok": True, "shutting_down": True}
                    raw = json.dumps(resp).encode("utf-8")
                    conn.sendall(HDR.pack(len(raw)) + raw)
                    break
                elif op == "go":
                    go_calls += 1
                    Path(__MARKER_PATH__).write_text(str(go_calls), encoding="utf-8")
                    resp = {"ok": True, "job_id": req.get("job_id"), "state": "running", "pid": 99999}
                else:
                    resp = {"ok": True, "job_id": req.get("job_id", "j"), "state": "prepared"}
                raw = json.dumps(resp).encode("utf-8")
                conn.sendall(HDR.pack(len(raw)) + raw)
    finally:
        srv.close()
        if sock_path.exists():
            sock_path.unlink()
        fcntl.flock(lfd, fcntl.LOCK_UN)
        os.close(lfd)

if __name__ == "__main__":
    main()
"""


def _wait_until(pred: Any, *, timeout_s: float = 5.0, poll_s: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(poll_s)
    return bool(pred())


def _safe_uds_ping(sock_path: Path) -> dict[str, Any] | None:
    try:
        resp = uds_call(sock_path, {"op": "ping"}, timeout_s=1.0)
        return resp if resp.get("ok") else None
    except Exception:
        return None


@contextlib.contextmanager
def _running_daemon_script(
    script_path: Path,
    tmp_path: Path,
    *,
    env_overrides: tuple[tuple[str, str], ...] = (),
) -> Iterator[tuple[Path, Path, Path]]:
    short_run = Path(tempfile.mkdtemp(prefix="msr-t1p-", dir=None if sys.platform == "win32" else "/tmp"))
    jobs_dir = tmp_path / f"jobs-{short_run.name}"
    sock_path = short_run / "daemon.sock"
    proc = spawn_owned(
        SpawnSpec(
            argv=(
                sys.executable,
                "-I",
                "-u",
                str(script_path),
                "--run-dir",
                str(short_run),
                "--jobs-dir",
                str(jobs_dir),
                "--idle-exit-s",
                "30",
            ),
            env_overrides=env_overrides,
            stdin_pipe=False,
            stdout_pipe=True,
            stderr_pipe=True,
            start_new_session=True,
            kill_tree=True,
        )
    )
    try:
        assert _wait_until(lambda: sock_path.exists() and _safe_uds_ping(sock_path) is not None)
        yield (short_run, sock_path, jobs_dir)
    finally:
        if sock_path.exists():
            with contextlib.suppress(Exception):
                uds_call(sock_path, {"op": "shutdown"}, timeout_s=2.0)
        if proc.poll() is None:
            proc.terminate_tree(grace_s=0.5)
        proc.close()
        shutil.rmtree(short_run, ignore_errors=True)


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform == "win32", reason="Subreaper uses POSIX UDS")
def test_daemon_status_distinguishes_corrupt_on_disk_jobs_from_missing_jobs(tmp_path):
    with _running_daemon_script(SUBREAPER_SCRIPT, tmp_path) as (_, sock, jobs_dir):
        corrupt = jobs_dir / "job-corrupt" / "job.json"
        corrupt.parent.mkdir(parents=True)
        corrupt.write_text('{"job_id":"job-corrupt","state":"completed"}', encoding="utf-8")
        unreadable = jobs_dir / "job-unreadable" / "job.json"
        unreadable.mkdir(parents=True)
        valid = jobs_dir / "job-valid" / "job.json"
        valid.parent.mkdir(parents=True)
        valid.write_text(json.dumps({
            "job_id": "job-valid", "target_key": "build:22:tester:host", "state": "completed",
        }), encoding="utf-8")
        for job_id in ("job-corrupt", "job-unreadable"):
            result = uds_call(sock, {"op": "status", "job_id": job_id})
            assert result["ok"] is False and result["error_code"] == "job_state_corrupt"
            assert result["job_id"] == job_id
            assert result["path"] == str(jobs_dir / job_id / "job.json")
        missing = uds_call(sock, {"op": "status", "job_id": "job-missing"})
        assert missing["error"] == "job_not_found:job-missing"
        batch = uds_call(sock, {
            "op": "batch_status", "job_ids": ["job-valid", "job-corrupt", "job-unreadable", "job-missing"],
        })
        assert batch["statuses"]["job-valid"]["state"] == "completed"
        assert batch["statuses"]["job-missing"] is None
        assert set(batch["errors"]) == {"job-corrupt", "job-unreadable"}
        assert all(row["error_code"] == "job_state_corrupt" for row in batch["errors"].values())
        assert "job-corrupt" not in batch["statuses"] and "job-unreadable" not in batch["statuses"]


# ---------------------------------------------------------------------------
# H1H2 P1-1: Require lease_gate capability before dispatching leased `go`
# ---------------------------------------------------------------------------
@pytest.mark.tier1
@pytest.mark.skipif(sys.platform == "win32", reason="subreaper_daemon is POSIX-only")
def test_t1p_p1_1_legacy_subreaper_upgrades_when_idle_and_rejects_when_busy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """H1H2 P1-1: Idle legacy daemon is upgraded before leased prepare/go; busy legacy daemon rejects."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir(parents=True, exist_ok=True)
    new_source = SUBREAPER_SCRIPT.read_text(encoding="utf-8")
    hq_script = tmp_path / "hq.py"
    hq_script.write_bytes(_load_hq_payload().source_bytes)
    hq_script.chmod(0o700)
    hq_dir = tmp_path / "hq"
    lease_id = "lease-upgrade"
    acquired = hqr.handle_request(
        {
            "protocol_version": 2,
            "action": "submit-acquire",
            "host_state_dir": str(hq_dir),
            "lease_id": lease_id,
            "owner": "tester",
            "mode": "compile",
            "compile_slots": 1,
        },
        listening_ports=[],
        compile_budget_override={
            "memory_limit_mb": 8192,
            "cpu_quota_cores": 4.0,
            "total_workers": 4,
            "jobs_per_slot": 2,
        },
    )
    assert acquired["ok"] is True and acquired["lease"]["state"] == "active"

    # Case 1: Idle legacy daemon (no capabilities) -> upgraded automatically via subreaper_source,
    # then the real lease gate rejects the wrong fence before fork.
    idle_marker = tmp_path / "legacy_idle_go_bypassed.txt"
    idle_script = tmp_path / "legacy_idle_daemon.py"
    idle_script.write_text(
        _LEGACY_DAEMON_TEMPLATE.replace("__ACTIVE_JOBS__", "0").replace(
            "__MARKER_PATH__", repr(str(idle_marker))
        ),
        encoding="utf-8",
    )
    with _running_daemon_script(idle_script, tmp_path) as (run_dir, sock_path, jobs_dir):
        old_ping = _safe_uds_ping(sock_path)
        assert old_ping is not None and "capabilities" not in old_ping
        old_pid = int(old_ping["pid"])

        tok = rw.InflightToken(req_id=1)
        prep_res, _ = rw._op_subreaper(
            "subreaper.prepare",
            {
                "subreaper_run_dir": str(run_dir),
                "subreaper_jobs_dir": str(jobs_dir),
                "subreaper_source": new_source,
                "job_id": "job-upgraded-gate",
                "command": "echo should_not_fork",
                "cwd": str(tmp_path),
                "gated": True,
            },
            tok,
        )
        assert prep_res["ok"] is True

        new_ping = _safe_uds_ping(sock_path)
        assert new_ping is not None
        assert int(new_ping["pid"]) != old_pid, "Idle legacy subreaper was NOT restarted/upgraded!"
        assert "lease_gate" in (new_ping.get("capabilities") or [])

        tok2 = rw.InflightToken(req_id=2)
        with pytest.raises(rw.WorkerOpError) as exc_gate:
            rw._op_subreaper(
                "subreaper.go",
                {
                    "subreaper_run_dir": str(run_dir),
                    "subreaper_jobs_dir": str(jobs_dir),
                    "job_id": "job-upgraded-gate",
                    "lease_attachment": {
                        "host_queue_script": str(hq_script),
                        "host_state_dir": str(hq_dir),
                        "db_path": str(hq_dir / "queue.sqlite3"),
                        "lease_id": lease_id,
                        "coordination_epoch": acquired["coordination_epoch"],
                        "fence_token": int(acquired["lease"]["fence_token"]) + 1,
                    },
                },
                tok2,
            )
        assert exc_gate.value.code == "fence_mismatch"
        assert str(exc_gate.value) == "lease_validation_failed:fence_mismatch"
        assert exc_gate.value.submission_state == "committed"
        assert exc_gate.value.details["lease_response"]["error_code"] == "fence_mismatch"
        rejected = uds_call(sock_path, {"op": "status", "job_id": "job-upgraded-gate"})
        assert rejected["job"]["state"] == "killed" and rejected["job"]["pid"] is None
        assert not idle_marker.exists(), "Legacy daemon bypassed lease gate!"

    # Case 2: Busy legacy daemon (active_jobs=1, no lease_gate) -> MUST reject leased go cleanly!
    busy_marker = tmp_path / "legacy_busy_go_bypassed.txt"
    busy_script = tmp_path / "legacy_busy_daemon.py"
    busy_script.write_text(
        _LEGACY_DAEMON_TEMPLATE.replace("__ACTIVE_JOBS__", "1").replace(
            "__MARKER_PATH__", repr(str(busy_marker))
        ),
        encoding="utf-8",
    )
    with _running_daemon_script(busy_script, tmp_path) as (run_dir, _sock_path, jobs_dir):
        tok_busy = rw.InflightToken(req_id=3)
        with pytest.raises(rw.WorkerOpError) as exc_busy:
            rw._op_subreaper(
                "subreaper.go",
                {
                    "subreaper_run_dir": str(run_dir),
                    "subreaper_jobs_dir": str(jobs_dir),
                    "subreaper_source": new_source,
                    "job_id": "job-busy-legacy",
                    "lease_attachment": {
                        "host_queue_script": str(hq_script),
                        "host_state_dir": str(hq_dir),
                        "db_path": str(hq_dir / "queue.sqlite3"),
                        "lease_id": "lease-1",
                        "coordination_epoch": "ep1",
                        "fence_token": 1,
                    },
                },
                tok_busy,
            )
        assert exc_busy.value.code == "subreaper_lease_gate_unsupported"
        assert exc_busy.value.submission_state == "not_sent"
        assert not busy_marker.exists(), "Leased go was dispatched to busy pre-H1 daemon!"

    # Case 3: Explicit legacy subreaper_script lacking lease_gate -> even if idle, MUST reject leased go!
    with _running_daemon_script(idle_script, tmp_path) as (run_dir, _sock_path, jobs_dir):
        tok_old = rw.InflightToken(req_id=4)
        with pytest.raises(rw.WorkerOpError) as exc_old:
            rw._op_subreaper(
                "subreaper.go",
                {
                    "subreaper_run_dir": str(run_dir),
                    "subreaper_jobs_dir": str(jobs_dir),
                    "subreaper_script": str(idle_script),
                    "job_id": "job-explicit-legacy",
                    "lease_attachment": {
                        "host_queue_script": str(hq_script),
                        "host_state_dir": str(hq_dir),
                        "db_path": str(hq_dir / "queue.sqlite3"),
                        "lease_id": "lease-1",
                        "coordination_epoch": "ep1",
                        "fence_token": 1,
                    },
                },
                tok_old,
            )
        assert exc_old.value.code == "subreaper_lease_gate_unsupported"
        assert not idle_marker.exists()


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform == "win32", reason="Subreaper uses POSIX UDS")
def test_busy_daemon_without_fail_closed_observation_cannot_accept_leased_go(tmp_path):
    marker = tmp_path / "legacy-go"
    script = tmp_path / "legacy_worker.py"
    script.write_text(
        _LEGACY_DAEMON_TEMPLATE.replace("__ACTIVE_JOBS__", "1")
        .replace("__MARKER_PATH__", repr(str(marker)))
        .replace('"protocol": 2}', '"protocol": 2, "capabilities": ["lease_gate"]}'),
        encoding="utf-8",
    )
    with _running_daemon_script(script, tmp_path) as (run_dir, _, jobs_dir):
        with pytest.raises(rw.WorkerOpError) as error:
            rw._op_subreaper(
                "subreaper.go",
                {
                    "subreaper_run_dir": str(run_dir), "subreaper_jobs_dir": str(jobs_dir),
                    "job_id": "legacy-job", "lease_attachment": {"lease_id": "lease-1"},
                },
                rw.InflightToken(1),
            )
        assert error.value.code == "subreaper_observation_unsupported"
        assert error.value.submission_state == "not_sent"
        assert not marker.exists()


# ---------------------------------------------------------------------------
# H1H2 P1-4: Host-anchored subreaper dispatches Docker workload into container
# ---------------------------------------------------------------------------
@pytest.mark.tier1
@pytest.mark.skipif(sys.platform == "win32", reason="subreaper_daemon is POSIX-only")
def test_t1p_p1_4_host_subreaper_anchors_on_host_and_dispatches_into_docker(
    tmp_path: Path, loopback_ssh: Path,
) -> None:
    """Lease gate and anchor run on the host while exec crosses the Docker boundary."""
    hq_dir = tmp_path / "hq_host"
    hq_db = hq_dir / "queue.sqlite3"
    acq = hqr.handle_request(
        {
            "protocol_version": 2,
            "action": "submit-acquire",
            "host_state_dir": str(hq_dir),
            "lease_id": "lease-docker-1",
            "owner": "alice",
            "mode": "compile",
            "compile_slots": 1,
            "service_port_count": 0,
        },
        now=time.time(),
        listening_ports=[],
        compile_budget_override={
            "memory_limit_mb": 8192,
            "cpu_quota_cores": 4.0,
            "total_workers": 4,
            "jobs_per_slot": 2,
        },
    )
    assert acq["ok"] is True
    ep = acq["coordination_epoch"]
    ft = int(acq["lease"]["fence_token"])

    # Fake `docker` binary recording argv and forwarded env without exposing secret values in argv!
    fake_bin = loopback_ssh.parent
    docker_log = tmp_path / "docker_calls.jsonl"
    cid_64 = "a" * 64
    fake_docker = fake_bin / "docker"
    fake_docker.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        f"log_path = {str(docker_log)!r}\n"
        "args = sys.argv[1:]\n"
        "if args and args[0] == 'inspect':\n"
        f"    print('{cid_64} true')\n"
        "    raise SystemExit(0)\n"
        "entry = {\n"
        "    'argv': args,\n"
        "    'env': {\n"
        "        'ASCEND_RT_VISIBLE_DEVICES': os.environ.get('ASCEND_RT_VISIBLE_DEVICES'),\n"
        "        'MINDIE_FENCE_TOKEN': os.environ.get('MINDIE_FENCE_TOKEN'),\n"
        "        'REMOTE_DEV_JOB_TOKEN': os.environ.get('REMOTE_DEV_JOB_TOKEN'),\n"
        "    },\n"
        "}\n"
        "with open(log_path, 'a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps(entry) + '\\n')\n"
        "if args and args[0] == 'exec' and 'scan_complete' in ' '.join(args):\n"
        "    print('scan_complete')\n"
        "    raise SystemExit(0)\n"
        "print('inside-container-ok')\n",
        encoding="utf-8",
    )
    os.chmod(fake_docker, stat.S_IRWXU)
    upsert_machine(
        MachineRecord(
            alias="build", ssh_host="build.example", ssh_user="tester",
            container=ContainerBinding(
                mode="docker_exec", name="mindie-tester", image="runtime.example/worker:1", container_id=cid_64,
            ),
        ),
        path=machines_json_path(),
    )
    docker_target = resolve_target("build")
    assert docker_target.container_mode is ContainerMode.DOCKER_EXEC
    attachment = LeaseAttachment(
        host_queue_script=str((lambda p: (p.parent.mkdir(parents=True, exist_ok=True), p.exists() or (p.write_bytes(_load_hq_payload().source_bytes), p.chmod(0o700)), p)[2])(tmp_path / "_hq_zipapp" / "hq.py")), host_state_dir=str(hq_dir), db_path=str(hq_db),
        lease_id="lease-docker-1", coordination_epoch=ep, fence_token=ft, expected_phy_ids=(),
    )
    job_id = "job-docker-ok"
    prepared = prepare_gated_job(
        docker_target, SubreaperStartSpec(
            job_id=job_id, command="python3 train.py", cwd="/workspace/nonexistent_on_host",
            gated=True, lease_attachment=attachment,
        ),
    )
    assert prepared.state is JobLifecycleState.PREPARED
    assert get_job_state(job_id).target_key == "build:22:tester:host"
    assert not docker_log.exists()
    submitted = go_gated_job(
        docker_target, job_id, lease_attachment=attachment,
        extra_env=(("ASCEND_RT_VISIBLE_DEVICES", "0,1"), ("MINDIE_FENCE_TOKEN", str(ft))),
    )
    assert submitted.state in (JobLifecycleState.RUNNING, JobLifecycleState.COMPLETED)
    assert get_job_state(job_id).target_key == "build:22:tester:host"
    observed = RemoteManagedJobBridge().wait_with_receipt(
        replace(docker_target, container_mode=ContainerMode.NONE, container_name=None, container_id=None),
        job_id, timeout_s=5.0,
    )
    assert (observed.exit_code, observed.stdout, observed.stderr, observed.state, observed.drained_clean) == (
        0, "inside-container-ok\n", "", "completed", True,
    )

    calls = [json.loads(line) for line in docker_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    exec_calls = [c for c in calls if c["argv"] and c["argv"][0] == "exec" and "train.py" in " ".join(c["argv"])]
    assert len(exec_calls) == 1
    argv = exec_calls[0]["argv"]
    assert cid_64 in argv
    assert "-w" in argv and "/workspace/nonexistent_on_host" in argv
    assert "-e" in argv and "MINDIE_FENCE_TOKEN" in argv and "REMOTE_DEV_JOB_TOKEN" in argv
    # Secret values MUST be passed via env, NEVER embedded as KEY=VAL in argv!
    assert all(f"MINDIE_FENCE_TOKEN={ft}" not in tok for tok in argv)
    assert exec_calls[0]["env"]["MINDIE_FENCE_TOKEN"] == str(ft)
    assert exec_calls[0]["env"]["ASCEND_RT_VISIBLE_DEVICES"] == "0,1"
    assert exec_calls[0]["env"]["REMOTE_DEV_JOB_TOKEN"]


# ---------------------------------------------------------------------------
# H1H2 P2-3 & P1-3: Separate stdout/stderr cursors, >256 KiB EOF drain, drained_clean
# ---------------------------------------------------------------------------
@pytest.mark.tier1
@pytest.mark.skipif(sys.platform == "win32", reason="subreaper_daemon is POSIX-only")
def test_t1p_p2_3_subreaper_separate_stderr_cursor_and_drain_past_256kib_to_eof(
    tmp_path: Path,
) -> None:
    """H1H2 P2-3: subreaper_daemon tracks stderr_cursor separately and keeps eof=False until >256 KiB drained."""
    with _running_daemon_script(SUBREAPER_SCRIPT, tmp_path) as (_run_dir, sock_path, _jobs_dir):
        # Emit ~320 KiB stdout + 4 distinct stderr lines
        cmd = (
            f"{sys.executable} -I -c "
            "\"import sys; "
            "[sys.stderr.write(f'ERR_LINE_{i}\\n') for i in range(4)]; sys.stderr.flush(); "
            "sys.stdout.write(('A' * 1023 + '\\n') * 320); sys.stdout.flush()\""
        )
        prep = uds_call(
            sock_path,
            {
                "op": "prepare",
                "job_id": "job-large-streams",
                "command": cmd,
                "cwd": str(tmp_path),
                "gated": True,
            },
        )
        assert prep["ok"] is True
        go_res = uds_call(sock_path, {"op": "go", "job_id": "job-large-streams"})
        assert go_res["ok"] is True

        assert _wait_until(
            lambda: uds_call(sock_path, {"op": "status", "job_id": "job-large-streams"}).get("job", {}).get("state")
            == "completed",
            timeout_s=5.0,
        )

        # Drain incrementally starting from cursor=0, stderr_cursor=0
        out_cur = 0
        err_cur = 0
        out_chunks: list[str] = []
        err_chunks: list[str] = []
        polls = 0
        saw_terminal_before_eof = False
        while polls < 20:
            polls += 1
            chunk = uds_call(
                sock_path,
                {
                    "op": "tail",
                    "job_id": "job-large-streams",
                    "cursor": out_cur,
                    "stderr_cursor": err_cur,
                },
            )
            assert chunk["ok"] is True
            assert chunk["drained_clean"] is True
            out_chunks.append(chunk["stdout"])
            err_chunks.append(chunk["stderr"])
            out_cur = int(chunk["cursor"])
            err_cur = int(chunk["stderr_cursor"])
            if chunk["state"] == "completed" and not chunk["eof"]:
                saw_terminal_before_eof = True
            if chunk["eof"]:
                break

        assert saw_terminal_before_eof, "Expected >256 KiB stdout to report state=completed, eof=False on chunk 1!"
        full_out = "".join(out_chunks)
        full_err = "".join(err_chunks)
        assert len(full_out) == 320 * 1024
        assert full_err == "ERR_LINE_0\nERR_LINE_1\nERR_LINE_2\nERR_LINE_3\n", (
            f"Stderr duplicated or corrupted across polls: {full_err!r}"
        )


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform == "win32", reason="subreaper_daemon is POSIX-only")
def test_bug20_slow_exit_hook_does_not_block_uds_ping_or_output_queries(
    tmp_path: Path,
) -> None:
    """BUG-20: Slow 2.5s HostQueue release exit_hook MUST NOT block UDS ping/output queries."""
    hq_state_dir = tmp_path / "hq_state"
    hq_db = hq_state_dir / "queue.sqlite3"
    acq = hqr.handle_request(
        {
            "protocol_version": 2,
            "action": "submit-acquire",
            "host_state_dir": str(hq_state_dir),
            "lease_id": "lease-bug20",
            "owner": "tester",
            "mode": "compile",
            "compile_slots": 1,
            "service_port_count": 0,
        },
        now=time.time(),
        listening_ports=[],
        compile_budget_override={
            "memory_limit_mb": 8192,
            "cpu_quota_cores": 4.0,
            "total_workers": 4,
            "jobs_per_slot": 2,
        },
    )
    assert acq["ok"] is True and acq["lease"]["state"] == "active"

    # Build a slow 2.5s wrapper script around real HostQueue zipapp to simulate slow 8-die npu-smi info.
    real_hq = tmp_path / "_hq_zipapp" / "hq_real.py"
    real_hq.parent.mkdir(parents=True, exist_ok=True)
    real_hq.write_bytes(_load_hq_payload().source_bytes)
    real_hq.chmod(0o700)

    slow_hq = tmp_path / "_hq_zipapp" / "hq_slow.py"
    slow_hq.write_text(
        "import runpy, sys, time\n"
        "time.sleep(2.5)\n"
        f"sys.argv[0] = {str(real_hq)!r}\n"
        f"runpy.run_path({str(real_hq)!r}, run_name='__main__')\n",
        encoding="utf-8",
    )
    slow_hq.chmod(0o700)

    with _running_daemon_script(SUBREAPER_SCRIPT, tmp_path) as (_run_dir, sock_path, jobs_dir):
        prep = uds_call(
            sock_path,
            {
                "op": "prepare",
                "job_id": "job-bug20",
                "command": "printf 'bug20-stdout-ok\\n'",
                "cwd": str(tmp_path),
                "gated": True,
            },
        )
        assert prep["ok"] is True
        go_res = uds_call(
            sock_path,
            {
                "op": "go",
                "job_id": "job-bug20",
                "exit_hooks": [
                    {
                        "hook_id": "hq-slow-rel",
                        "kind": "hostqueue_release",
                        "host_queue_script": str(slow_hq),
                        "db_path": str(hq_db),
                        "lease_id": "lease-bug20",
                        "coordination_epoch": acq["coordination_epoch"],
                        "fence_token": acq["lease"]["fence_token"],
                        "quiet": True,
                        "timeout_ms": 8000,
                    }
                ],
            },
        )
        assert go_res["ok"] is True

        # Wait briefly until the fast workload has exited and the 2.5s exit hook is running.
        assert _wait_until(
            lambda: bool(
                uds_call(sock_path, {"op": "status", "job_id": "job-bug20"})
                .get("job", {})
                .get("exit_hooks_pending")
            ),
            timeout_s=2.0,
        )
        # While the 2.5s exit hook is still active, ping AND output (tail) MUST return < 0.5s!
        t_ping0 = time.monotonic()
        ping_res = uds_call(sock_path, {"op": "ping"}, timeout_s=0.5)
        ping_dt = time.monotonic() - t_ping0
        assert ping_res["ok"] is True
        assert ping_dt < 0.5, f"UDS ping stalled during exit hook: {ping_dt:.3f}s"

        t_tail0 = time.monotonic()
        tail_res = uds_call(sock_path, {"op": "tail", "job_id": "job-bug20", "cursor": 0, "stderr_cursor": 0}, timeout_s=0.5)
        tail_dt = time.monotonic() - t_tail0
        assert tail_res["ok"] is True
        assert "bug20-stdout-ok\n" in tail_res["stdout"]
        assert tail_dt < 0.5, f"UDS output/tail stalled during exit hook: {tail_dt:.3f}s"

        # Wait for background exit hook to finish cleanly and persist receipt + release HostQueue lease.
        receipt_path = jobs_dir / "job-bug20" / "exit_hooks_receipt.json"
        assert _wait_until(receipt_path.is_file, timeout_s=6.0)
        final_tail = uds_call(sock_path, {"op": "tail", "job_id": "job-bug20", "cursor": 0, "stderr_cursor": 0})
        assert final_tail["eof"] is True and final_tail["drained"] is True
        assert final_tail["exit_hooks_receipt"]["hooks"][0]["status"] == "ok"
        st = hqr.handle_request({"protocol_version": 2, "action": "status", "db_path": str(hq_db), "lease_id": "lease-bug20"})
        assert st["leases"][0]["state"] == "released"


def _relay_uds(listener, daemon_sock, token, expected_op):
    # Hold the reply until the actual socket's timeout can be read.
    peer, _ = listener.accept()
    with peer, peer.makefile("rb") as request_stream:
        peer.settimeout(3)
        (size,) = struct.unpack("!I", request_stream.read(4))
        request = json.loads(request_stream.read(size))
        assert request["op"] == expected_op
        with token.lock:
            client, = token.active_sockets
            timeout = client.gettimeout()
        assert timeout is not None
        reply = json.dumps(uds_call(daemon_sock, request, timeout_s=3)).encode()
        peer.sendall(struct.pack("!I", len(reply)) + reply)
    return request, timeout


@pytest.mark.tier0
@pytest.mark.skipif(os.name != "posix", reason="Subreaper uses Unix-domain sockets")
def test_bug20_ensure_subreaper_running_ping_timeout_at_least_5s(tmp_path: Path) -> None:
    token = rw.InflightToken(req_id=1)
    with (
        _running_daemon_script(SUBREAPER_SCRIPT, tmp_path) as (_, daemon_sock, _),
        tempfile.TemporaryDirectory(prefix="msr-proxy-", dir=None if sys.platform == "win32" else "/tmp") as run_dir,
        socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener,
        concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor,
    ):
        sock = Path(run_dir) / "daemon.sock"
        listener.bind(str(sock))
        listener.listen()
        listener.settimeout(3)
        ping = executor.submit(
            rw._ensure_subreaper_running, Path(run_dir), None,
            {"subreaper_script": str(SUBREAPER_SCRIPT)}, token, required_capabilities=("lease_gate",),
        )
        _, timeout = _relay_uds(listener, daemon_sock, token, "ping")
        assert ping.result(timeout=3) == sock
        assert timeout >= 5.0


@pytest.mark.tier0
@pytest.mark.skipif(os.name != "posix", reason="Subreaper uses Unix-domain sockets")
def test_bug22_stop_uds_timeout_includes_drain_and_exit_hooks(tmp_path: Path) -> None:
    token = rw.InflightToken(req_id=1)
    with (
        _running_daemon_script(SUBREAPER_SCRIPT, tmp_path) as (_, daemon_sock, _),
        tempfile.TemporaryDirectory(prefix="msr-proxy-", dir=None if sys.platform == "win32" else "/tmp") as run_dir,
        socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener,
        concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor,
    ):
        prepared = uds_call(daemon_sock, {
            "op": "prepare", "job_id": "j-bug22", "command": "true", "cwd": str(tmp_path), "gated": True,
        })
        assert prepared["ok"]
        listener.bind(str(Path(run_dir) / "daemon.sock"))
        listener.listen()
        listener.settimeout(3)
        stopped = executor.submit(
            rw._op_subreaper, "subreaper.stop",
            {"job_id": "j-bug22", "drain_ms": 15_000, "uds_timeout_s": 1.0, "subreaper_run_dir": run_dir},
            token,
        )
        _relay_uds(listener, daemon_sock, token, "ping")
        request, timeout = _relay_uds(listener, daemon_sock, token, "stop")
        result, _ = stopped.result(timeout=3)
        assert result["job"]["state"] == "killed" and result["job"]["drained"]
        assert request["drain_ms"] == 15_000 and timeout >= 45.0


@pytest.mark.tier0
def test_bug22_stop_remote_job_default_deadline_includes_exit_hooks(loopback_ssh, tmp_path):
    from mindie_agent.remote.api import SUBREAPER_EXIT_HOOK_TIMEOUT_MS

    stop_budgets = []
    transport = ssh_pool.RpcConnectionPool(worker_source_provider=get_rpc_worker_source)

    def connect(target, profile, identity_hash, deadline):
        stop_budgets.append(deadline.remaining_s())
        return transport._default_connect(target, profile, identity_hash, deadline)

    pool = ssh_pool.RpcConnectionPool(connector=connect)
    try:
        with _running_daemon_script(SUBREAPER_SCRIPT, tmp_path) as (run_dir, daemon_sock, jobs_dir):
            prepared = uds_call(daemon_sock, {
                "op": "prepare", "job_id": "j-bug22", "command": "true", "cwd": str(tmp_path), "gated": True,
            })
            assert prepared["ok"]
            stopped = ops_exec.stop_remote_job(
                "tester@127.0.0.1:22", "j-bug22", pool=pool, state_dir=tmp_path,
                subreaper_run_dir=str(run_dir), subreaper_jobs_dir=str(jobs_dir),
            )
    finally:
        pool.close_all()
    assert stopped.state is JobLifecycleState.KILLED
    remaining, = stop_budgets
    assert remaining >= (15_000 + SUBREAPER_EXIT_HOOK_TIMEOUT_MS) / 1000 + 9


@pytest.mark.tier0
def test_bug22_exit_hook_timeout_satisfies_principle15_hostqueue_release_budget(
    tmp_path: Path,
) -> None:
    """BUG-22: Exit hook and stop-waiter budgets include the HostQueue release time."""
    from mindie_agent.coord.api import LeaseReceipt
    from mindie_agent.coord.host_queue_client import build_subreaper_exit_hook
    from mindie_agent.core.api import SubmissionState
    from mindie_agent.offload.api import LeaseEnvInjection, OffloadDecision, WorkloadTier
    from mindie_agent.offload.executor import build_t3_exit_hook
    from mindie_agent.offload.router import parse_lease_receipt
    from mindie_agent.remote.api import (
        SUBREAPER_EXIT_HOOK_TIMEOUT_MS,
        SUBREAPER_STOP_DRAIN_S,
        SUBREAPER_STOP_GRACE_S,
    )
    from mindie_agent.remote.subreaper_daemon import (
        EXIT_HOOK_TIMEOUT_MS,
        STOP_DRAIN_S,
        STOP_GRACE_S,
        SubreaperDaemon,
        _ClientConn,
        _ManagedJob,
    )

    min_inner_ms = 8000 + 3000  # npu-smi info (8s) + ss -ltnH (3s)
    assert EXIT_HOOK_TIMEOUT_MS == SUBREAPER_EXIT_HOOK_TIMEOUT_MS
    assert min_inner_ms + 2000 <= EXIT_HOOK_TIMEOUT_MS
    assert STOP_DRAIN_S == SUBREAPER_STOP_DRAIN_S
    assert STOP_GRACE_S + 3.0 <= STOP_DRAIN_S
    assert STOP_GRACE_S == SUBREAPER_STOP_GRACE_S

    receipt = LeaseReceipt(
        schema_version="mindie-lease-receipt/1",
        lease_id="lease-bug22",
        mode="exclusive",
        state="active",
        owner="tester",
        host="127.0.0.1",
        host_alias="a5-248",
        container=None,
        canonical_host_id="host-a5-248",
        coordination_epoch="epoch-1",
        fence_token=1,
        allowed_phy_ids=(0,),
        ascend_rt_visible_devices="0",
        service_ports=(),
        compile_budget=None,
        master_addr=None,
        master_port=None,
        nnodes=1,
        node_rank=0,
        gang=None,
        nodes=(),
        expires_at="2099-01-01T00:00:00Z",
        submission_state=SubmissionState.COMMITTED,
        resources_released=False,
    )
    hook = build_subreaper_exit_hook(receipt)
    assert hook.timeout_ms == SUBREAPER_EXIT_HOOK_TIMEOUT_MS
    assert hook.timeout_ms >= min_inner_ms + 2000

    inj = LeaseEnvInjection(
        lease_id="lease-bug22",
        fence_token=1,
        coordination_epoch="epoch-1",
        host="127.0.0.1",
        container=None,
        allowed_phy_ids=(0,),
        ascend_rt_visible_devices="0",
    )
    assert inj.exit_hook_timeout_ms == SUBREAPER_EXIT_HOOK_TIMEOUT_MS
    parsed_inj = parse_lease_receipt(receipt)
    assert parsed_inj.exit_hook_timeout_ms == SUBREAPER_EXIT_HOOK_TIMEOUT_MS
    t3_decision = OffloadDecision(
        tier=WorkloadTier.T3,
        location="remote",
        target_host="a5-248",
        target_container=None,
        resolved_jobs=1,
        ram_clamped=False,
        remote_workdir=None,
        use_subreaper_background=True,
        lease_injection=parsed_inj,
        severity="ok",
    )
    t3_hook = build_t3_exit_hook(t3_decision)
    assert t3_hook.timeout_ms >= 15_000

    # The daemon waiter includes the drain and both exit hooks.
    daemon = SubreaperDaemon(run_dir=tmp_path / "run", jobs_dir=tmp_path / "jobs")
    job = _ManagedJob(
        job_id="j-2hooks",
        command="sleep 10",
        cwd=str(tmp_path),
        yield_ms=0,
        timeout_ms=None,
        tty=False,
        interactive=False,
        runtime_env_file=None,
        extra_env=[],
        max_log_bytes=1024,
        gated=True,
        gate_deadline_mono=None,
        lease_attachment=None,
        exit_hooks=[
            {"hook_id": "h1", "kind": "hostqueue_release", "timeout_ms": 15_000},
            {"hook_id": "h2", "kind": "hostqueue_release", "timeout_ms": 15_000},
        ],
        description=None,
        target_key="local",
        state="running",
        exit_hooks_pending=True,
    )
    daemon._jobs[job.job_id] = job
    left, right = socket.socketpair()
    try:
        with left, right:
            conn = _ClientConn(sock=left)
            started = time.monotonic()
            daemon._op_stop(conn, {"job_id": "j-2hooks", "grace_ms": 10_000, "drain_ms": 15_000})
            assert conn.parked is True and daemon._waiters
            waiter = daemon._waiters[-1]
            assert waiter.deadline_mono - started >= 15.0 + 30.0 + 0.5
    finally:
        daemon._sel.close()
