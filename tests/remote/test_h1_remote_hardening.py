# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave H1 TRUE-RED hardening regressions for remote/{subreaper_daemon,rpc_worker,ops_search,cli,target}."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.coord import host_queue_remote as hqr
from mindie_agent.coord.host_queue_client import load_host_queue_payload as _load_hq_payload
from mindie_agent.core.api import (
    Deadline,
    OutcomeState,
    SpawnSpec,
    StateCorruptError,
    SubmissionState,
    ToolResult,
    pid_is_alive,
    spawn_owned,
)
from mindie_agent.remote import cli as remote_cli
from mindie_agent.remote import rpc_worker as rw
from mindie_agent.remote import target as target_mod
from mindie_agent.remote.api import (
    PathPolicyError,
    RemoteError,
    RemoteGrepRequest,
    TargetSpec,
)
from mindie_agent.remote.ops_search import remote_grep
from mindie_agent.remote.ssh_pool import RpcConnection, RpcConnectionPool
from mindie_agent.remote.subreaper_daemon import SubreaperDaemon, uds_call

if sys.platform != "win32":
    import fcntl

REPO_ROOT = Path(__file__).resolve().parents[2]
SUBREAPER_SCRIPT = REPO_ROOT / "mindie_agent" / "remote" / "subreaper_daemon.py"
RPC_WORKER_SCRIPT = REPO_ROOT / "mindie_agent" / "remote" / "rpc_worker.py"

_COMPILE_BUDGET = {
    "memory_limit_mb": 8192,
    "cpu_quota_cores": 4.0,
    "total_workers": 4,
    "jobs_per_slot": 2,
}


def _wait_until(pred: Any, *, timeout_s: float = 5.0, poll_s: float = 0.03) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(poll_s)
    return bool(pred())


@contextlib.contextmanager
def _running_subreaper(tmp_path: Path) -> Iterator[tuple[Path, Path]]:
    """Launch a real local subreaper_daemon subprocess with macOS-safe <104B UDS sun_path."""
    temp_root = tempfile.gettempdir() if sys.platform == "win32" else "/tmp"
    short_run = Path(tempfile.mkdtemp(prefix="msr-h1-", dir=temp_root))
    jobs_dir = tmp_path / "sr_jobs"
    sock_path = short_run / "daemon.sock"
    proc = spawn_owned(
        SpawnSpec(
            argv=(
                sys.executable,
                "-I",
                "-u",
                str(SUBREAPER_SCRIPT),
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
        ready = _wait_until(
            lambda: sock_path.exists()
            and _safe_uds_ping(sock_path),
            timeout_s=5.0,
            poll_s=0.02,
        )
        assert ready, f"subreaper_daemon did not become ready at {sock_path}"
        yield (sock_path, jobs_dir)
    finally:
        if sock_path.exists():
            with contextlib.suppress(Exception):
                uds_call(sock_path, {"op": "shutdown"}, timeout_s=2.0)
        if proc.poll() is None:
            proc.terminate_tree(grace_s=0.5)
        proc.close()
        shutil.rmtree(short_run, ignore_errors=True)


def _safe_uds_ping(sock_path: Path) -> bool:
    try:
        return bool(uds_call(sock_path, {"op": "ping"}, timeout_s=1.0).get("ok"))
    except Exception:
        return False


def _acquire_compile_lease(state_dir: Path, lease_id: str, *, now: float) -> dict[str, Any]:
    res = hqr.handle_request(
        {
            "protocol_version": 2,
            "action": "submit-acquire",
            "host_state_dir": str(state_dir),
            "lease_id": lease_id,
            "owner": "h1-tester",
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


@contextlib.contextmanager
def _local_rpc_pool(workspace: Path) -> Iterator[tuple[RpcConnectionPool, str]]:
    def _connector(
        target: TargetSpec,
        _profile: Any,
        auth_hash: str,
        _deadline: Deadline,
    ) -> RpcConnection:
        proc = spawn_owned(
            SpawnSpec(
                argv=(sys.executable, "-I", "-u", str(RPC_WORKER_SCRIPT)),
                stdin_pipe=True,
                stdout_pipe=True,
                stderr_pipe=True,
                start_new_session=True,
                kill_tree=True,
            )
        )
        assert proc.stdin is not None and proc.stdout is not None
        return RpcConnection(
            pool_key=target.pool_key(auth_hash),
            stdin=proc.stdin,
            stdout=proc.stdout,
            stderr=proc.stderr,
            process=proc,
        )

    pool = RpcConnectionPool(connector=_connector)
    try:
        yield pool, f"tester@127.0.0.1:2222:{workspace}"
    finally:
        pool.close_all()


# =============================================================================
# 1. Codex P0 #1: subreaper_daemon lease gate before fork & heartbeat rejection
# =============================================================================


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform == "win32", reason="subreaper_daemon is POSIX-only")
def test_subreaper_go_verifies_active_lease_before_fork_and_fails_closed(tmp_path: Path) -> None:
    """Codex P0 #1a: _op_go MUST anchor/verify lease before fork and NEVER spawn on mismatch/expiry/missing."""
    hq_dir = tmp_path / "hq"
    hq_db = hq_dir / "queue.sqlite3"
    now = time.time()
    acq = _acquire_compile_lease(hq_dir, "lease-gate-1", now=now)
    ep = acq["coordination_epoch"]
    ft = int(acq["lease"]["fence_token"])

    # Also acquire an already-expired lease (expires_at < now)
    exp_acq = _acquire_compile_lease(hq_dir, "lease-expired-1", now=now - 600.0)
    exp_ft = int(exp_acq["lease"]["fence_token"])

    # Spy host_queue_script capturing anchor payload & simulating device_mismatch
    captured_req = tmp_path / "captured_anchor.json"
    spy_script = tmp_path / "spy_hq.py"
    spy_script.write_text(
        "\n".join(
            [
                "import json, sys",
                "from pathlib import Path",
                "req = json.loads(sys.stdin.read())",
                f"Path({str(captured_req)!r}).write_text(json.dumps(req), encoding='utf-8')",
                "if req.get('expected_phy_ids') == [99]:",
                "    print(json.dumps({'ok': False, 'error_code': 'device_mismatch', 'expected_phy_ids': [99]}))",
                "    raise SystemExit(1)",
                "print(json.dumps({'ok': True, 'coordination_epoch': req.get('expected_epoch')}))",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with _running_subreaper(tmp_path) as (sock_path, jobs_dir):
        # Case A: Wrong fence_token -> rejected before fork, sentinel NEVER created, lock released!
        sentinel_bad = tmp_path / "should_not_exist_fence.txt"
        prep_a = uds_call(
            sock_path,
            {
                "op": "prepare",
                "job_id": "job-fence-bad",
                "command": f"echo forked > {sentinel_bad}",
                "cwd": str(tmp_path),
                "gated": True,
            },
        )
        assert prep_a["ok"] is True
        go_a = uds_call(
            sock_path,
            {
                "op": "go",
                "job_id": "job-fence-bad",
                "lease_attachment": {
                    "host_queue_script": str((lambda p: (p.parent.mkdir(parents=True, exist_ok=True), p.exists() or (p.write_bytes(_load_hq_payload().source_bytes), p.chmod(0o700)), p)[2])(tmp_path / "_hq_zipapp" / "hq.py")),
                    "host_state_dir": str(hq_dir),
                    "db_path": str(hq_db),
                    "lease_id": "lease-gate-1",
                    "coordination_epoch": ep,
                    "fence_token": ft + 999,
                },
            },
        )
        assert go_a["ok"] is False
        assert go_a.get("error_code") == "fence_mismatch"
        assert go_a.get("error") == "lease_validation_failed:fence_mismatch"
        assert isinstance(go_a.get("lease_response"), dict)
        assert not sentinel_bad.exists(), "Child process forked despite fence_mismatch!"
        assert hqr.is_anchor_alive({"lock_path": prep_a["lock_path"]}) is False
        disk_a = json.loads((jobs_dir / "job-fence-bad" / "job.json").read_text(encoding="utf-8"))
        assert disk_a["state"] == "killed"
        assert disk_a["lease_error"] == "fence_mismatch"

        # Case B: Expired lease -> rejected before fork with lease_expired
        sentinel_exp = tmp_path / "should_not_exist_exp.txt"
        uds_call(
            sock_path,
            {
                "op": "prepare",
                "job_id": "job-exp-bad",
                "command": f"echo forked > {sentinel_exp}",
                "cwd": str(tmp_path),
                "gated": True,
            },
        )
        go_b = uds_call(
            sock_path,
            {
                "op": "go",
                "job_id": "job-exp-bad",
                "lease_attachment": {
                    "host_queue_script": str((lambda p: (p.parent.mkdir(parents=True, exist_ok=True), p.exists() or (p.write_bytes(_load_hq_payload().source_bytes), p.chmod(0o700)), p)[2])(tmp_path / "_hq_zipapp" / "hq.py")),
                    "host_state_dir": str(hq_dir),
                    "db_path": str(hq_db),
                    "lease_id": "lease-expired-1",
                    "coordination_epoch": ep,
                    "fence_token": exp_ft,
                },
            },
        )
        assert go_b["ok"] is False
        assert go_b.get("error_code") == "lease_expired"
        assert not sentinel_exp.exists(), "Child process forked despite lease_expired!"

        # Case C: Missing host_queue_script -> fails closed, never forks
        sentinel_miss = tmp_path / "should_not_exist_miss.txt"
        uds_call(
            sock_path,
            {
                "op": "prepare",
                "job_id": "job-missing-script",
                "command": f"echo forked > {sentinel_miss}",
                "cwd": str(tmp_path),
                "gated": True,
            },
        )
        go_c = uds_call(
            sock_path,
            {
                "op": "go",
                "job_id": "job-missing-script",
                "lease_attachment": {
                    "host_queue_script": str(tmp_path / "nonexistent_hq.py"),
                    "host_state_dir": str(hq_dir),
                    "db_path": str(hq_db),
                    "lease_id": "lease-gate-1",
                    "coordination_epoch": ep,
                    "fence_token": ft,
                },
            },
        )
        assert go_c["ok"] is False
        assert not sentinel_miss.exists()

        # Case D: Spy script verifies exact protocol-v2 anchor request & device_mismatch rejection
        sentinel_dev = tmp_path / "should_not_exist_dev.txt"
        prep_d = uds_call(
            sock_path,
            {
                "op": "prepare",
                "job_id": "job-dev-bad",
                "command": f"echo forked > {sentinel_dev}",
                "cwd": str(tmp_path),
                "gated": True,
            },
        )
        go_d = uds_call(
            sock_path,
            {
                "op": "go",
                "job_id": "job-dev-bad",
                "lease_attachment": {
                    "host_queue_script": str(spy_script),
                    "host_state_dir": str(hq_dir),
                    "db_path": str(hq_db),
                    "lease_id": "lease-gate-1",
                    "coordination_epoch": ep,
                    "fence_token": ft,
                    "expected_phy_ids": [99],
                },
            },
        )
        assert go_d["ok"] is False
        assert go_d.get("error_code") == "device_mismatch"
        assert not sentinel_dev.exists()
        sent_req = json.loads(captured_req.read_text(encoding="utf-8"))
        assert sent_req["action"] == "anchor"
        assert sent_req["protocol_version"] == 2
        assert sent_req["refresh_heartbeat"] is True
        assert sent_req["expected_phy_ids"] == [99]
        assert sent_req["anchor"]["lock_path"] == prep_d["lock_path"]
        assert isinstance(sent_req["anchor"]["host_pid"], int) and sent_req["anchor"]["host_pid"] > 0

        # Case E: Valid active lease -> anchor succeeds, child forks & runs cleanly!
        sentinel_ok = tmp_path / "forked_ok.txt"
        uds_call(
            sock_path,
            {
                "op": "prepare",
                "job_id": "job-lease-ok",
                "command": f"echo ok > {sentinel_ok}",
                "cwd": str(tmp_path),
                "gated": True,
            },
        )
        go_e = uds_call(
            sock_path,
            {
                "op": "go",
                "job_id": "job-lease-ok",
                "lease_attachment": {
                    "host_queue_script": str((lambda p: (p.parent.mkdir(parents=True, exist_ok=True), p.exists() or (p.write_bytes(_load_hq_payload().source_bytes), p.chmod(0o700)), p)[2])(tmp_path / "_hq_zipapp" / "hq.py")),
                    "host_state_dir": str(hq_dir),
                    "db_path": str(hq_db),
                    "lease_id": "lease-gate-1",
                    "coordination_epoch": ep,
                    "fence_token": ft,
                },
            },
        )
        assert go_e["ok"] is True
        assert _wait_until(sentinel_ok.is_file, timeout_s=3.0)


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform == "win32", reason="subreaper_daemon is POSIX-only")
def test_subreaper_heartbeat_rejection_terminates_workload_and_records_error(tmp_path: Path) -> None:
    """Codex P0 #1b: Rejected heartbeat MUST stop running workload & persist lease_heartbeat_error."""
    hb_script = tmp_path / "rejecting_hb_hq.py"
    hb_script.write_text(
        "\n".join(
            [
                "import json, sys",
                "req = json.loads(sys.stdin.read())",
                "act = req.get('action')",
                "if act == 'anchor':",
                "    print(json.dumps({'ok': True, 'coordination_epoch': 'ep1'}))",
                "    raise SystemExit(0)",
                "if act == 'heartbeat':",
                "    print(json.dumps({'ok': False, 'error_code': 'fence_mismatch', 'coordination_epoch': 'ep1'}))",
                "    raise SystemExit(1)",
                "print(json.dumps({'ok': True}))",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with _running_subreaper(tmp_path) as (sock_path, jobs_dir):
        uds_call(
            sock_path,
            {
                "op": "prepare",
                "job_id": "job-hb-reject",
                "command": f"{sys.executable} -I -c 'import time; time.sleep(30)'",
                "cwd": str(tmp_path),
                "gated": True,
            },
        )
        go_res = uds_call(
            sock_path,
            {
                "op": "go",
                "job_id": "job-hb-reject",
                "lease_attachment": {
                    "host_queue_script": str(hb_script),
                    "host_state_dir": str(tmp_path),
                    "db_path": str(tmp_path / "q.sqlite3"),
                    "lease_id": "L-hb-1",
                    "coordination_epoch": "ep1",
                    "fence_token": 7,
                    "heartbeat_interval_s": 1,
                    "stop_grace_s": 0.2,
                    "stop_drain_s": 3.5,
                },
            },
        )
        assert go_res["ok"] is True
        child_pid = int(go_res["pid"])
        assert pid_is_alive(child_pid) is True

        # Wait for the 1s heartbeat tick to get fence_mismatch and kill the workload!
        def _is_killed() -> bool:
            st = uds_call(sock_path, {"op": "status", "job_id": "job-hb-reject"})
            return st.get("job", {}).get("state") == "killed"

        assert _wait_until(_is_killed, timeout_s=5.0), "Rejected heartbeat failed to terminate running job!"
        assert pid_is_alive(child_pid) is False

        st = uds_call(sock_path, {"op": "status", "job_id": "job-hb-reject"})
        assert st["job"].get("lease_heartbeat_error") == "fence_mismatch"
        disk = json.loads((jobs_dir / "job-hb-reject" / "job.json").read_text(encoding="utf-8"))
        assert disk.get("lease_heartbeat_error") == "fence_mismatch"

    # Also verify direct unit call on SubreaperDaemon._send_local_heartbeat surfaces error on state dict
    daemon = SubreaperDaemon(run_dir=tmp_path / "unit_run", jobs_dir=tmp_path / "unit_jobs")
    job = daemon._build_job_from_req(
        {
            "job_id": "unit-hb-rej",
            "command": "true",
            "cwd": str(tmp_path),
            "lease_attachment": {
                "host_queue_script": str(hb_script),
                "host_state_dir": str(tmp_path),
                "db_path": str(tmp_path / "q.sqlite3"),
                "lease_id": "L-hb-2",
                "coordination_epoch": "ep1",
                "fence_token": 7,
            },
        }
    )
    daemon._send_local_heartbeat(job)
    assert job.to_state_dict().get("lease_heartbeat_error") == "fence_mismatch"
    assert job.state == "stopping"


# =============================================================================
# 2. Codex P1 #11: rpc_worker cancellation during lock wait & before write
# =============================================================================


@pytest.mark.tier1
def test_rpc_worker_edit_cancel_during_lock_wait(tmp_path: Path) -> None:
    """Cancel during the in-process lock wait without writing the file."""
    target_file = tmp_path / "sample.txt"
    orig_text = "alpha\nbeta\ngamma\n"
    target_file.write_text(orig_text, encoding="utf-8")
    lock_dir = tmp_path / "locks"
    lock_mgr = rw.BucketLockManager(lock_dir)

    tok_edit_lock = rw.InflightToken(req_id=101)
    edit_err: list[BaseException] = []
    started_edit = threading.Event()

    with lock_mgr.lock_paths([str(target_file)]):
        def _run_edit() -> None:
            started_edit.set()
            try:
                rw._op_edit(
                    {
                        "path": str(target_file),
                        "edits": [{"old_string": "beta", "new_string": "BETA"}],
                    },
                    tok_edit_lock,
                    lock_mgr,
                )
            except BaseException as exc:
                edit_err.append(exc)

        th = threading.Thread(target=_run_edit, daemon=True)
        t0 = time.monotonic()
        th.start()
        assert started_edit.wait(timeout=1.0)
        time.sleep(0.05)
        tok_edit_lock.cancel()
        th.join(timeout=2.0)
        elapsed = time.monotonic() - t0
        assert not th.is_alive(), "_op_edit stayed blocked on lock wait after cancellation!"
        assert elapsed < 1.5

    assert len(edit_err) == 1 and isinstance(edit_err[0], rw.WorkerOpError)
    assert edit_err[0].code == "cancelled"
    assert edit_err[0].submission_state == "not_sent"
    assert target_file.read_text(encoding="utf-8") == orig_text


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX flock contention")
def test_rpc_worker_patch_cancel_during_flock_wait(tmp_path: Path) -> None:
    target_file = tmp_path / "sample.txt"
    orig_text = "alpha\nbeta\ngamma\n"
    target_file.write_text(orig_text, encoding="utf-8")
    lock_dir = tmp_path / "locks"
    lock_mgr = rw.BucketLockManager(lock_dir)

    bucket_idx, _ = rw.bucket_index_for_path(str(target_file))
    lock_dir.mkdir(parents=True, exist_ok=True)
    bucket_file = lock_dir / f"bucket-{bucket_idx:02d}.lock"
    hold_fd = os.open(bucket_file, os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(hold_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        tok_patch_lock = rw.InflightToken(req_id=102)
        patch_err: list[BaseException] = []
        started_patch = threading.Event()
        patch_text = (
            "*** Begin Patch\n"
            "*** Update File: sample.txt\n"
            "@@\n"
            " alpha\n"
            "-beta\n"
            "+PATCHED\n"
            "*** End Patch\n"
        )

        def _run_patch() -> None:
            started_patch.set()
            try:
                rw._op_apply_patch(
                    {"cwd": str(tmp_path), "root": str(tmp_path), "patch": patch_text},
                    tok_patch_lock,
                    lock_mgr,
                )
            except BaseException as exc:
                patch_err.append(exc)

        th2 = threading.Thread(target=_run_patch, daemon=True)
        t1 = time.monotonic()
        th2.start()
        assert started_patch.wait(timeout=1.0)
        time.sleep(0.05)
        tok_patch_lock.cancel()
        th2.join(timeout=2.0)
        elapsed2 = time.monotonic() - t1
        assert not th2.is_alive(), "_op_apply_patch stayed blocked on flock wait after cancellation!"
        assert elapsed2 < 1.5
    finally:
        fcntl.flock(hold_fd, fcntl.LOCK_UN)
        os.close(hold_fd)

    assert len(patch_err) == 1 and isinstance(patch_err[0], rw.WorkerOpError)
    assert patch_err[0].code == "cancelled"
    assert patch_err[0].submission_state == "not_sent"
    assert target_file.read_text(encoding="utf-8") == orig_text


@pytest.mark.tier1
@pytest.mark.parametrize("operation", ["edit", "apply_patch"])
def test_rpc_worker_cancellation_after_staging_leaves_files_untouched(tmp_path: Path, operation: str) -> None:
    target_file = tmp_path / "sample.txt"
    original = "alpha\nbeta\ngamma\n"
    target_file.write_text(original, encoding="utf-8")
    added = tmp_path / "never_created.txt"
    token = rw.InflightToken(req_id=103)
    lock_mgr = rw.BucketLockManager(tmp_path / "locks")

    if operation == "edit":
        run = rw._op_edit
        staging = rw._apply_edit_hunk
        params = {"path": str(target_file), "edits": [{"old_string": "beta", "new_string": "BETA"}]}
    else:
        run = rw._op_apply_patch
        staging = rw._apply_hunks_to_bytes
        params = {
            "cwd": str(tmp_path),
            "root": str(tmp_path),
            "patch": (
                "*** Begin Patch\n"
                "*** Add File: never_created.txt\n"
                "+should not exist\n"
                "*** Update File: sample.txt\n"
                "@@\n"
                " alpha\n"
                "-beta\n"
                "+NEVER\n"
                "*** End Patch\n"
            ),
        }

    # Cancel at the real staging return so the assertion cannot race the first write.
    def cancel_after_staging(frame, event, result):
        if event == "return" and frame.f_code is staging.__code__ and result is not None:
            token.cancel()

    previous = sys.getprofile()
    try:
        sys.setprofile(cancel_after_staging)
        with pytest.raises(rw.WorkerOpError) as error:
            run(params, token, lock_mgr)
    finally:
        sys.setprofile(previous)

    assert error.value.code == "cancelled"
    assert error.value.submission_state == "not_sent"
    assert error.value.details["stage"] == "pre_commit"
    assert not added.exists()
    assert target_file.read_text(encoding="utf-8") == original


@pytest.mark.tier0
def test_target_parsing_separates_drive_letter_from_endpoint() -> None:
    target = target_mod.parse_explicit_endpoint(r"tester@127.0.0.1:2222:C:\work\run")
    assert (target.user, target.host, target.port, target.cwd) == ("tester", "127.0.0.1", 2222, r"C:\work\run")

    target = target_mod.parse_explicit_endpoint("tester@[::1]:2222:D:/work/run")
    assert (target.host, target.port, target.cwd) == ("::1", 2222, r"D:\work\run")

    target = target_mod.parse_explicit_endpoint(r"alias:/work/C:\runs")
    assert (target.host, target.cwd) == ("alias", r"/work/C:\runs")

    with pytest.raises(RemoteError) as invalid:
        target_mod.parse_explicit_endpoint("alias:path")
    assert invalid.value.code == "invalid_target_port"


@pytest.mark.tier0
def test_target_cwd_keeps_root_boundary_for_drive_letter_paths() -> None:
    target_mod.update_machine_entry("win-work", {"host": "127.0.0.1", "root": r"C:\Work"})
    target = target_mod.resolve_target(r"win-work:c:\work\run")
    assert (target.alias, target.cwd) == ("win-work", r"c:\work\run")

    for cwd in (r"C:\Work\..\outside", r"C:\Workspace", r"D:\Work\run"):
        with pytest.raises(PathPolicyError) as outside:
            target_mod.resolve_target(f"win-work:{cwd}")
        assert outside.value.code == "path_outside_root"


# =============================================================================
# 3. Codex P1 #14: rg exit status & bounded stderr honesty
# =============================================================================


def _make_fake_rg(tmp_path: Path, name: str, body: str) -> str:
    script = tmp_path / name
    script.write_text(f"#!{sys.executable}\n{body}\n", encoding="utf-8")
    script.chmod(0o755)
    return str(script)


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX executable shim")
def test_rg_exit_status_and_bounded_stderr_honesty(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Codex P1 #14: rg exit=2 / unexpected failures MUST NOT look like clean complete/empty results."""
    search_dir = tmp_path / "repo"
    search_dir.mkdir()
    (search_dir / "ok.py").write_text("needle = 1\n", encoding="utf-8")

    # 1. Exit code 2 with partial matches + huge (>128 KiB) stderr -> bounded stderr, 0 deadlock, incomplete=True!
    rg_partial_err = _make_fake_rg(
        tmp_path,
        "rg_rc2_partial",
        (
            "import json, sys\n"
            "assert '--no-messages' not in sys.argv, 'rg must not pass --no-messages'\n"
            f"match_ev = {{'type': 'match', 'data': {{'path': {{'text': {str(search_dir / 'ok.py')!r}}}, "
            "'line_number': 1, 'lines': {'text': 'needle = 1\\n'}}}\n"
            "sys.stdout.write(json.dumps(match_ev) + '\\n')\n"
            "sys.stdout.flush()\n"
            "sys.stderr.write('rg: secret_dir: Permission denied (os error 13)\\n' * 3000)\n"
            "sys.stderr.flush()\n"
            "raise SystemExit(2)\n"
        ),
    )
    res_rc2 = rw._grep_with_rg(
        rg_partial_err,
        str(search_dir),
        pattern="needle",
        file_glob=None,
        output_mode="content",
        case_insensitive=False,
        fixed_strings=False,
        ctx_before=0,
        ctx_after=0,
        hidden=False,
        include_sensitive=False,
        limit=50,
        offset=0,
        token=rw.InflightToken(201),
    )
    assert res_rc2.get("incomplete") is True
    assert res_rc2.get("rg_exit_code") == 2
    assert "Permission denied" in str(res_rc2.get("stderr") or "")
    assert len(str(res_rc2.get("stderr") or "").encode("utf-8")) <= 16_384
    assert res_rc2.get("stderr_truncated") is True
    assert len(res_rc2["matches"]) == 1

    # 2. Exit code 1 (clean no matches) -> incomplete=False, rg_exit_code=1
    rg_nomatch = _make_fake_rg(tmp_path, "rg_rc1", "raise SystemExit(1)\n")
    res_rc1 = rw._grep_with_rg(
        rg_nomatch,
        str(search_dir),
        pattern="absent",
        file_glob=None,
        output_mode="content",
        case_insensitive=False,
        fixed_strings=False,
        ctx_before=0,
        ctx_after=0,
        hidden=False,
        include_sensitive=False,
        limit=50,
        offset=0,
        token=rw.InflightToken(202),
    )
    assert res_rc1.get("incomplete") is False
    assert res_rc1.get("rg_exit_code") == 1
    assert res_rc1["matches"] == []

    # 3. The page is bounded while the worker observes ripgrep's final status.
    rg_many = _make_fake_rg(
        tmp_path,
        "rg_many",
        (
            "import json, sys\n"
            "for i in range(1, 500):\n"
            f"    ev = {{'type': 'match', 'data': {{'path': {{'text': {str(search_dir / 'ok.py')!r}}}, "
            "'line_number': i, 'lines': {'text': f'needle {i}\\n'}}}\n"
            "    sys.stdout.write(json.dumps(ev) + '\\n')\n"
            "    sys.stdout.flush()\n"
        ),
    )
    res_lim = rw._grep_with_rg(
        rg_many,
        str(search_dir),
        pattern="needle",
        file_glob=None,
        output_mode="content",
        case_insensitive=False,
        fixed_strings=False,
        ctx_before=0,
        ctx_after=0,
        hidden=False,
        include_sensitive=False,
        limit=3,
        offset=0,
        token=rw.InflightToken(203),
    )
    assert res_lim["truncated"] is True
    assert res_lim.get("incomplete") is False
    assert len(res_lim["matches"]) == 3 and res_lim["total_matches"] == 499

    # 4. Unexpected non-limit crash (e.g. rc=139 / fatal error) -> raises WorkerOpError (never clean empty!)
    rg_crash = _make_fake_rg(
        tmp_path,
        "rg_crash",
        "import sys\nsys.stderr.write('fatal crash in rg\\n')\nraise SystemExit(139)\n",
    )
    with pytest.raises(rw.WorkerOpError) as crash_exc:
        rw._grep_with_rg(
            rg_crash,
            str(search_dir),
            pattern="needle",
            file_glob=None,
            output_mode="content",
            case_insensitive=False,
            fixed_strings=False,
            ctx_before=0,
            ctx_after=0,
            hidden=False,
            include_sensitive=False,
            limit=50,
            offset=0,
            token=rw.InflightToken(204),
        )
    assert crash_exc.value.details.get("rg_exit_code") == 139
    assert "fatal crash" in str(crash_exc.value.details.get("stderr") or "")

    # Exercise the caller's incomplete-search receipt over the real worker protocol.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    rg = bin_dir / "rg"
    shutil.copy2(rg_partial_err, rg)
    monkeypatch.setenv("PATH", str(bin_dir), prepend=os.pathsep)
    with _local_rpc_pool(search_dir) as (pool, target_str):
        result = remote_grep(RemoteGrepRequest(pattern="needle", path=str(search_dir), target=target_str), pool=pool)
    assert result.is_error and result.outcome is OutcomeState.FAILED
    assert result.payload["incomplete"] is True
    assert result.payload["rg_exit_code"] == 2
    assert len(result.payload["matches"]) == 1
    assert result.payload["stderr_truncated"] is True
    assert "Permission denied" in result.message


@pytest.mark.tier1
@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="Requires unprivileged POSIX permissions")
@pytest.mark.skipif(shutil.which("rg") is None, reason="Requires ripgrep on PATH")
@pytest.mark.parametrize("unreadable", ["candidate.txt", ".gitignore"])
def test_grep_read_error_marks_real_ripgrep_results_incomplete(tmp_path: Path, unreadable: str) -> None:
    (tmp_path / "visible.txt").write_bytes(b"needle visible\n")
    inaccessible = tmp_path / unreadable
    inaccessible.write_bytes(b"needle inaccessible\n")
    inaccessible.chmod(0)
    try:
        if os.access(inaccessible, os.R_OK):
            pytest.skip("The test account can read files with mode 000")
        with _local_rpc_pool(tmp_path) as (pool, target):
            # Include the hidden candidate so ripgrep attempts to read it.
            request = RemoteGrepRequest(
                pattern="needle", path=str(tmp_path), target=target, hidden=inaccessible.name.startswith("."),
            )
            result = remote_grep(request, pool=pool)
        assert result.is_error and result.error_code == "remote_grep_incomplete"
        assert result.payload["incomplete"] is True
        assert result.payload["rg_exit_code"] == 2
        assert unreadable in result.payload["stderr"]
        assert [item["rel_path"] for item in result.payload["matches"]] == ["visible.txt"]
    finally:
        inaccessible.chmod(0o600)


# =============================================================================
# 4. RC3A-CTX03-REMOTE-CLI-NOSPILL-001: remote CLI >16 KiB JSON spill
# =============================================================================


@pytest.mark.tier1
def test_remote_cli_emit_tool_result_spills_payload_over_16kib(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """RC3A-CTX03-REMOTE-CLI-NOSPILL-001: remote/cli.py:_emit_tool_result spills >16 KiB via core.cli_kit."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    for i in range(300):
        (workspace / f"item_{i:04d}_{'X' * 50}.txt").write_text("ok", encoding="utf-8")

    with _local_rpc_pool(workspace) as (pool, target_str):
        rc = remote_cli.run(
            ["ls", "--target", target_str, "--path", str(workspace), "--limit", "300", "--json"],
            pool=pool,
        )
    captured = capsys.readouterr()
    assert rc == 0
    assert captured.err == ""
    raw_out = captured.out
    assert len(raw_out.encode("utf-8")) <= 16_384, f"CLI JSON output was NOT spilled ({len(raw_out)} B)!"
    env = json.loads(raw_out)
    assert env["schema"] == "mindie.result/1"
    assert env["is_error"] is False
    spill = env.get("spill")
    assert isinstance(spill, dict), f"Expected SpillPointer dict, got {spill!r}"
    spill_path = Path(spill["path"])
    assert spill_path.is_file()
    expected_spills_dir = Path(os.environ["MINDIE_DATA_HOME"]) / "spills"
    assert spill_path.parent == expected_spills_dir
    spill_bytes = spill_path.read_bytes()
    assert len(spill_bytes) == spill["bytes"] > 16_384
    assert hashlib.sha256(spill_bytes).hexdigest() == spill["sha256"]
    full_payload = json.loads(spill_bytes.decode("utf-8"))
    assert len(full_payload["entries"]) == 300

    # Also verify direct _emit_tool_result helper for small vs large payloads
    small_res = ToolResult(
        outcome=OutcomeState.SUCCEEDED,
        op_id="op-small",
        payload={"ok": True, "val": 1},
        submission=SubmissionState.COMMITTED,
    )
    assert remote_cli._emit_tool_result(small_res, as_json=True) == 0
    small_env = json.loads(capsys.readouterr().out)
    assert small_env["spill"] is None and small_env["payload"] == {"ok": True, "val": 1}


# =============================================================================
# 5. RC3A-PROD04-ENVELOPE-POLISH-001: load_jobs_index StateCorruptError hint
# =============================================================================


@pytest.mark.tier0
def test_load_jobs_index_state_corrupt_populates_actionable_native_escape_hint(tmp_path: Path) -> None:
    """StateCorruptError from load_jobs_index() MUST populate a non-empty actionable native_escape_hint."""
    # Case 1: Invalid JSON syntax
    s1 = tmp_path / "s1"
    s1.mkdir()
    bad_json = s1 / "jobs_index.json"
    bad_json.write_bytes(b"{corrupt-jobs-json")
    with pytest.raises(StateCorruptError) as exc1:
        target_mod.load_jobs_index(state_dir=s1)
    assert exc1.value.native_escape_hint is not None
    assert exc1.value.native_escape_hint.strip() != ""
    assert "ssh" in exc1.value.native_escape_hint.lower() or str(bad_json) in exc1.value.native_escape_hint
    assert bad_json.read_bytes() == b"{corrupt-jobs-json"

    # Case 2: Non-dict root JSON
    s2 = tmp_path / "s2"
    s2.mkdir()
    (s2 / "jobs_index.json").write_text("[]", encoding="utf-8")
    with pytest.raises(StateCorruptError) as exc2:
        target_mod.load_jobs_index(state_dir=s2)
    assert exc2.value.native_escape_hint and exc2.value.native_escape_hint.strip()

    # Case 3: Non-dict 'jobs' field
    s3 = tmp_path / "s3"
    s3.mkdir()
    (s3 / "jobs_index.json").write_text('{"jobs": ["bad"]}', encoding="utf-8")
    with pytest.raises(StateCorruptError) as exc3:
        target_mod.load_jobs_index(state_dir=s3)
    assert exc3.value.native_escape_hint and exc3.value.native_escape_hint.strip()
