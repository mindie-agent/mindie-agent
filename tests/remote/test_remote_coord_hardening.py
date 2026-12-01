# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from __future__ import annotations

import json
import os
import shlex
import sys
from dataclasses import replace
from io import StringIO
from pathlib import Path

import pytest
from mindie_agent.coord.api import LeaseRequest, MachineRecord
from mindie_agent.coord.cli import CoordCliDeps, main
from mindie_agent.coord.host_queue_client import (
    HostQueueClient,
    LocalHostQueueTransport,
    SshHostQueueTransport,
    load_host_queue_payload,
    remote_script_path,
)
from mindie_agent.coord.machines import load_machines, upsert_machine
from mindie_agent.core.api import Deadline, FileLock, SubmissionState
from mindie_agent.offload.api import OffloadPolicy, WorkloadTier
from mindie_agent.offload.router import (
    LocalProbeSnapshot,
    OffloadRoutingError,
    RemoteHostCandidate,
    _installed_package_version,
    route_workload,
)
from mindie_agent.remote import ops_exec, rpc_worker, ssh_pool, subreaper_daemon
from mindie_agent.remote.api import (
    AuthProfile,
    ContainerMode,
    ContainerPinnedError,
    JobAction,
    JobLifecycleState,
    RemoteBashRequest,
    RemoteError,
    RemoteJobRequest,
    RemoteJobState,
    SubreaperStartSpec,
    TargetSpec,
)
from mindie_agent.remote.target import (
    get_job_state,
    machines_json_path,
    resolve_target,
    update_machine_entry,
    upsert_job_state,
)
from tests.remote.test_remote_ops import (
    isolated_env as isolated_env,
)
from tests.remote.test_remote_ops import (
    local_worker_pool as local_worker_pool,
)
from tests.remote.test_remote_ops import (
    loopback_ssh as loopback_ssh,
)

pytestmark = pytest.mark.tier0


@pytest.mark.parametrize("first_line", [b"", b"\xef\xbb\xbfside\r\n", b"\xf0\x9f!\n"])
def test_read_resumes_after_character_limit(tmp_path, first_line):
    path = tmp_path / "long.log"
    body = ("字" * 5000).encode() + b"x" * 55_000 + b"\n"
    path.write_bytes(first_line + body)
    token = rpc_worker.InflightToken(1)
    initial, _ = rpc_worker._op_read(
        {"path": str(path), "offset": 2 if first_line else 1, "max_chars": 4096}, token
    )
    assert initial["truncated"] is True
    assert initial["lines_returned"] == 0
    assert initial["next_byte_offset"] == len(first_line) + 4096 * len("字".encode())
    rest, _ = rpc_worker._op_read({"path": str(path), "byte_offset": initial["next_byte_offset"]}, token)
    assert initial["content"] + rest["content"] == body.decode()


def test_combined_job_output_budget_and_independent_cursors(tmp_path):
    daemon = subreaper_daemon.SubreaperDaemon(run_dir=tmp_path, jobs_dir=tmp_path)
    job = daemon._build_job_from_req({"job_id": "job-preview", "cwd": str(tmp_path), "command": ":"})
    stdout = "字" * 8000
    stderr = "\\" * 23_000 + "stderr tail\n"
    job.fast_stdout.append(stdout.encode())
    job.fast_stderr.append(stderr.encode())
    job.drained = True
    job.state = "completed"
    fast = daemon._build_output_chunk(job, cursor=0, stderr_cursor=0, filter_pattern=None, full=False)
    assert fast["truncated"] and not fast["eof"]
    assert fast["cursor"] != fast["stderr_cursor"]
    daemon._promote_to_disk(job)
    assert job.stdout_log is not None and job.stderr_log is not None
    try:
        preview = daemon._build_output_chunk(job, cursor=None, filter_pattern=None, full=False)
        assert preview["truncated"]
        assert preview["stderr"].endswith("stderr tail\n")
        assert preview["preview_omitted_bytes"] > 0
        assert len(json.dumps(preview, ensure_ascii=False).encode()) <= 32 * 1024
        out, err = fast["stdout"], fast["stderr"]
        for _ in range(10):
            fast = daemon._build_output_chunk(
                job, cursor=fast["cursor"], stderr_cursor=fast["stderr_cursor"], filter_pattern=None, full=False
            )
            assert len(json.dumps(fast, ensure_ascii=False).encode()) <= 32 * 1024
            out += fast["stdout"]
            err += fast["stderr"]
            if fast["eof"]:
                break
        assert fast["eof"] and out == stdout and err == stderr
    finally:
        job.stdout_log.close()
        job.stderr_log.close()
        daemon._sel.close()


def test_uncertain_bash_receipt_has_submitted_handle(loopback_ssh, tmp_path):
    upsert_machine(MachineRecord(alias="build", ssh_host="build.example", ssh_user="tester"), path=machines_json_path())
    pool = ssh_pool.get_rpc_pool()
    warm = ops_exec.remote_bash(RemoteBashRequest("true", target="build", cwd=str(tmp_path)), pool=pool)
    assert warm.payload["exit_code"] == 0

    result = ops_exec.remote_bash(
        RemoteBashRequest("sleep 10", target="build", cwd=str(tmp_path), yield_ms=5_000),
        pool=pool, deadline=Deadline.from_timeout(0.3, cleanup_grace_s=0.0),
    )
    assert result.is_error and result.submission is SubmissionState.UNCERTAIN
    job_id = result.payload["job_id"]
    assert result.payload["target_key"] == "build:22:tester:host"
    assert f"--job-id {job_id} --target build" in result.reconcile_command
    stopped = ops_exec.remote_job(RemoteJobRequest(JobAction.STOP, target="build", job_id=job_id, grace_ms=100))
    assert not stopped.is_error
    assert stopped.payload["job_id"] == job_id


@pytest.mark.parametrize("index_failure", ["corrupt JSON", "lock contention"])
def test_committed_bash_receipt_survives_local_index_failure(loopback_ssh, tmp_path, index_failure):
    upsert_machine(MachineRecord(alias="build", ssh_host="build.example"), path=machines_json_path())
    state_dir = tmp_path / "index"
    state_dir.mkdir()
    index = state_dir / "jobs_index.json"
    req = RemoteBashRequest("sleep 20", target="build", cwd=str(tmp_path), yield_ms=0)
    if index_failure == "corrupt JSON":
        index.write_text("{broken", encoding="utf-8")
        result = ops_exec.remote_bash(req, state_dir=state_dir)
        assert index.read_text(encoding="utf-8") == "{broken"
        assert "jobs_index.json" in result.receipt_warning
    else:
        with FileLock(index.with_suffix(".json.lock"), deadline=Deadline.from_timeout(0.1)):
            result = ops_exec.remote_bash(req, state_dir=state_dir)
        assert "lock" in result.receipt_warning.lower()
    assert not result.is_error and result.submission is SubmissionState.COMMITTED
    assert result.receipt_unconfirmed and result.payload["state"] == "running"
    job_id = result.payload["job_id"]
    stopped = ops_exec.remote_job(RemoteJobRequest(JobAction.STOP, target="build", job_id=job_id, grace_ms=100))
    assert not stopped.is_error and stopped.payload["job_id"] == job_id


@pytest.mark.skipif(os.name != "posix", reason="The subreaper uses POSIX sockets and job locks")
def test_prepare_gated_job_reports_daemon_lock_failure_and_can_retry(local_worker_pool, tmp_path):
    pool, target, workspace = local_worker_pool
    run_dir = os.environ["MINDIE_SUBREAPER_RUN_DIR"]
    jobs_dir = tmp_path / "jobs"
    state_dir = tmp_path / "index"
    marker = workspace / "started"
    job = SubreaperStartSpec(
        job_id="job-prepare-lock",
        command=f"touch {shlex.quote(str(marker))}",
        cwd=str(workspace),
        gated=True,
    )
    job_dir = jobs_dir / job.job_id
    lock_path = job_dir / "job.lock"
    lock_path.mkdir(parents=True)

    with pytest.raises(RemoteError) as failed:
        ops_exec.prepare_gated_job(
            target, job, pool=pool, state_dir=state_dir,
            subreaper_run_dir=run_dir, subreaper_jobs_dir=str(jobs_dir),
        )
    assert failed.value.code == "subreaper_op_error"
    assert failed.value.submission_state is SubmissionState.COMMITTED
    error_type, error_detail = failed.value.message.split(": ", 1)
    assert error_type == "IsADirectoryError"
    assert error_detail.endswith(repr(str(lock_path)))
    assert get_job_state(job.job_id, state_dir=state_dir) is None
    assert not (job_dir / "job.json").exists()
    assert not marker.exists()

    lock_path.rmdir()
    prepared = ops_exec.prepare_gated_job(
        target, job, pool=pool, state_dir=state_dir,
        subreaper_run_dir=run_dir, subreaper_jobs_dir=str(jobs_dir),
    )
    assert prepared.state is JobLifecycleState.PREPARED
    assert get_job_state(job.job_id, state_dir=state_dir) == prepared
    assert lock_path.is_file()
    assert not marker.exists()


def test_job_status_reconstructs_named_target_and_reports_probe_error(loopback_ssh, tmp_path):
    upsert_machine(MachineRecord(alias="build", ssh_host="build.example", ssh_port=2222, ssh_user="tester"), path=machines_json_path())
    jobs_dir = Path(os.environ["SUBREAPER_JOBS_DIR"])
    state_dir = tmp_path / "index"
    launched = ops_exec.remote_bash(
        RemoteBashRequest("sleep 20", target="build", cwd=str(tmp_path), yield_ms=0),
        state_dir=state_dir, subreaper_jobs_dir=str(jobs_dir),
    )
    job_id = launched.payload["job_id"]
    recorded = get_job_state(job_id, state_dir=state_dir)
    assert recorded.target_key == "build:2222:tester:host"
    status_path = jobs_dir / job_id / "status.json"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text("{broken DFX", encoding="utf-8")
    result = ops_exec.remote_job(
        RemoteJobRequest(JobAction.STATUS, job_id=job_id),
        state_dir=state_dir, subreaper_jobs_dir=str(jobs_dir),
    )
    assert not result.is_error
    assert result.payload["job_id"] == job_id
    assert result.payload["state"] == JobLifecycleState.RUNNING
    assert result.payload["dfx_probe_error"]["error_code"] == "remote_python_nonzero_exit"
    assert "remote_python_json" in result.payload["dfx_probe_error"]["message"]
    index = json.loads((state_dir / "jobs_index.json").read_text(encoding="utf-8"))
    assert index["jobs"][job_id]["endpoint"]["host"] == "build.example"
    update_machine_entry("build", {"ssh_host": "replacement.example"})
    changed = ops_exec.remote_job(RemoteJobRequest(JobAction.STATUS, job_id=job_id), state_dir=state_dir)
    assert changed.is_error and changed.error_code == "job_endpoint_changed"
    assert changed.submission is SubmissionState.NOT_SENT

    machines_json_path().write_text("{broken registry", encoding="utf-8")
    broken = ops_exec.remote_job(RemoteJobRequest(JobAction.STATUS, job_id=job_id), state_dir=state_dir)
    assert broken.is_error and broken.error_code == "machines_json_corrupt"
    assert broken.submission is SubmissionState.NOT_SENT


def test_job_list_paginates_before_remote_status(tmp_path):
    for i in range(150):
        state = JobLifecycleState.COMPLETED if i else JobLifecycleState.RUNNING
        upsert_job_state(RemoteJobState(f"job-{i}", "build:22:tester:host", state, started_at=2_000_000_000.0 + i), state_dir=tmp_path)
    result = ops_exec.remote_job(RemoteJobRequest(JobAction.LIST, active_only=False), state_dir=tmp_path)
    assert result.payload["targets_probed"] == 0
    assert result.payload["total_count"] == 150
    assert result.payload["count"] == result.payload["next_cursor"] == 25
    assert result.payload["truncated"] is True
    assert len(json.dumps(result.payload).encode()) < 15 * 1024
    second = ops_exec.remote_job(
        RemoteJobRequest(JobAction.LIST, active_only=False, cursor=25), state_dir=tmp_path,
    )
    assert second.payload["jobs"][0]["job_id"] == "job-124"


def test_stop_default_deadline_includes_drain_and_transport(loopback_ssh, tmp_path, monkeypatch):
    upsert_machine(MachineRecord(alias="build", ssh_host="build.example"), path=machines_json_path())
    pool = ssh_pool.get_rpc_pool()
    started = ops_exec.remote_bash(
        RemoteBashRequest("exec sleep 120", target="build", cwd=str(tmp_path), yield_ms=0), pool=pool,
    )
    job_id = started.payload["job_id"]
    dispatch = pool.call_builtin
    stop_budgets = []

    def observe_stop(target, op, params, *, deadline, **kwargs):
        if op == "subreaper.stop":
            stop_budgets.append((params["drain_ms"], deadline.remaining_s()))
        return dispatch(target, op, params, deadline=deadline, **kwargs)

    monkeypatch.setattr(pool, "call_builtin", observe_stop)
    stopped = ops_exec.remote_job(RemoteJobRequest(JobAction.STOP, job_id=job_id, grace_ms=60_000), pool=pool)
    assert not stopped.is_error and stopped.payload["state"] == "killed"
    assert get_job_state(job_id).state is JobLifecycleState.KILLED
    ((drain_ms, outer_seconds),) = stop_budgets
    assert drain_ms == 63_000 and outer_seconds > drain_ms / 1000


@pytest.mark.parametrize("failure", ["auth", "host_key", "timeout"])
def test_cold_container_inspect_repairs_only_predispatch_public_key_failure(loopback_ssh, monkeypatch, tmp_path, failure):
    target = TargetSpec("build.example", 22, "tester", container_mode=ContainerMode.DOCKER_EXEC, container_name="builder")
    profile = AuthProfile(
        "build-auth", target.host, target.port, target.user, str(tmp_path / "identity"), "key-hash",
        fallback_mode="env", password_env_var="MINDIE_TEST_SSH_REPAIR_VALUE",
    )
    monkeypatch.setattr(ssh_pool, "load_auth_profile_for_target", lambda _: profile)
    monkeypatch.setenv("MINDIE_TEST_SSH_REPAIR_VALUE", tmp_path.name)
    repaired = tmp_path / "repaired"
    response = {"auth": "Permission denied (publickey).", "host_key": "Host key verification failed.", "timeout": "Permission denied (publickey)."}[failure]
    stall = "sleep 10\n" if failure == "timeout" else ""
    loopback_ssh.write_text(
        f"#!/bin/sh\nif [ -f {shlex.quote(str(repaired))} ]; then printf '%s true\\n' {'a' * 64}; exit 0; fi\n"
        f"printf '%s\\n' {shlex.quote(response)} >&2\n{stall}exit 255\n",
        encoding="utf-8",
    )

    def repair(host, auth, deadline):
        assert host == replace(target, container_mode=ContainerMode.NONE, container_name=None)
        assert auth == profile and deadline.remaining_s() > 0
        repaired.touch()
        return True

    pool = ssh_pool.RpcConnectionPool(repair_fn=repair)
    if failure == "auth":
        assert pool._default_container_inspect(target) == ("a" * 64, True)
        assert repaired.is_file()
    else:
        with pytest.raises(ContainerPinnedError) as exc:
            pool._default_container_inspect(target, deadline=Deadline.from_timeout(0.3, cleanup_grace_s=0.0))
        assert exc.value.code == "container_inspect_failed"
        assert not repaired.exists()


def test_acquire_timeout_returns_exact_client_lease_id(loopback_ssh, monkeypatch, tmp_path):
    path = machines_json_path()
    upsert_machine(MachineRecord(alias="build", ssh_host="build.example"), path=path)
    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir()
    npu_smi = fake_bin / "npu-smi"
    npu_smi.write_text(
        "#!/bin/sh\n"
        "cat <<'NPU'\n"
        "+------------------------------------------------------------------------------------------------+\n"
        "| npu-smi 23.0.0                   Version: 23.0.0                                               |\n"
        "+---------------------------+---------------+----------------------------------------------------+\n"
        "| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|\n"
        "| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |\n"
        "+===========================+===============+====================================================+\n"
        "| 0     910B3               | OK            | 90.0        40                0    / 0             |\n"
        "| 0                         | 0000:C1:00.0  | 0           1024 / 15143      1024 / 65536         |\n"
        "+===========================+===============+====================================================+\n"
        "NPU\n",
        encoding="utf-8",
    )
    npu_smi.chmod(0o755)
    ss_bin = fake_bin / "ss"
    ss_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    ss_bin.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}")
    host_state = str(tmp_path / "hq")
    payload = load_host_queue_payload()
    script = Path(remote_script_path(host_state, payload=payload))
    script.parent.mkdir(parents=True)
    script.write_bytes(payload.source_bytes)
    script.chmod(0o555)
    # Commit on the remote queue, then lose the reply before the SSH caller sees it.
    loopback_ssh.write_text(
        '#!/bin/sh\nfor arg do command=$arg; done\n/bin/sh -c "$command" >/dev/null || exit $?\nexec sleep 20\n',
        encoding="utf-8",
    )
    registry = load_machines(path=path)
    client = HostQueueClient(registry=registry, transport=SshHostQueueTransport(), host_state_dir=host_state)
    receipt = client.submit_acquire(
        LeaseRequest(host_alias="build", owner="tester", mode="exclusive", requested_count=1),
        timeout_s=1.0,
    )
    assert receipt.submission_state == "uncertain"
    local = HostQueueClient(registry=registry, transport=LocalHostQueueTransport(), host_state_dir=host_state)
    (persisted,) = local.status("build")["leases"]
    assert receipt.lease_id == receipt.next.lease_id == persisted["lease_id"]
    assert receipt.lease_id.startswith("lease-")


def test_compile_command_dispatches_with_default_bridge(loopback_ssh, tmp_path):
    path = machines_json_path()
    upsert_machine(MachineRecord(alias="build", ssh_host="build.example"), path=path)
    budget = {"memory_limit_mb": 8192, "cpu_quota_cores": 4.0, "total_workers": 4, "jobs_per_slot": 1}
    transport = LocalHostQueueTransport(test_hooks={"_test_listening_ports": [], "_test_compile_budget": budget})
    client = HostQueueClient(registry=load_machines(path=path), transport=transport, host_state_dir=str(tmp_path / "hq"))
    compiled = tmp_path / "compiled.txt"
    output = StringIO()
    deps = CoordCliDeps(machines_path=path, stdout=output, host_queue_client=client)
    argv = [
        "lease", "compile", "build", "--json", "--",
        sys.executable, "-c", f"from pathlib import Path; Path({str(compiled)!r}).write_text('compiled')",
    ]
    assert main(argv, deps=deps) == 0, output.getvalue()
    job_id = json.loads(output.getvalue())["job_id"]
    from mindie_agent.coord.lease_manager import RemoteManagedJobBridge

    assert RemoteManagedJobBridge().wait(resolve_target("build"), job_id, timeout_s=5.0)[:3] == (0, "", "")
    assert compiled.read_text(encoding="utf-8") == "compiled"
    output = StringIO()
    assert main(argv, deps=replace(deps, stdout=output, subreaper_bridge=None)) != 0
    assert json.loads(output.getvalue())["error_code"] == "compile_dispatch_unavailable"


def test_compile_budget_preserves_zero_available_memory(tmp_path, monkeypatch):
    inputs = {
        "/proc/meminfo": "MemTotal: 67108864 kB\nMemAvailable: 0 kB\n",
        "/sys/fs/cgroup/memory.max": "max",
        "/sys/fs/cgroup/cpu.max": "max 100000",
    }
    from mindie_agent.coord.python_selector import compute_build_jobs

    proc_root = tmp_path / "proc"
    cgroup_root = tmp_path / "cgroup"
    proc_root.mkdir()
    cgroup_root.mkdir()
    (proc_root / "meminfo").write_text(inputs["/proc/meminfo"], encoding="utf-8")
    (cgroup_root / "memory.max").write_text(inputs["/sys/fs/cgroup/memory.max"], encoding="utf-8")
    (cgroup_root / "cpu.max").write_text(inputs["/sys/fs/cgroup/cpu.max"], encoding="utf-8")
    budget = compute_build_jobs(1, meminfo_text=inputs["/proc/meminfo"], cgroup_memory_max="max", cgroup_cpu_max="max 100000", cpu_count=16)
    assert budget["memory_limit_mb"] == budget["total_workers"] == budget["jobs_per_slot"] == 0


@pytest.mark.parametrize("target", ["auto", "build"])
def test_remote_worker_count_uses_observed_memory(target):
    policy = OffloadPolicy(
        WorkloadTier.T2, "sim", "matrix", target=target, work_units=32, min_remote_ram_gib=8.0,
    )
    local = LocalProbeSnapshot(32, 64.0, 24.0, True, True)
    remote = RemoteHostCandidate("build", "build.example", cpu_cores=32, ram_gib=64.0, available_ram_gib=8.0)
    decision = route_workload(policy, local_probe=local, machines=(remote,))
    assert decision.resolved_jobs == 4 and decision.ram_clamped is True
    with pytest.raises(OffloadRoutingError):
        route_workload(policy, local_probe=local, machines=(replace(remote, available_ram_gib=0.0),))


def test_bundled_versions_use_mindie_agent_distribution():
    assert _installed_package_version("mindie-sim") == "0.2.0"
    assert _installed_package_version("mindie-profiler") == "0.2.0"
