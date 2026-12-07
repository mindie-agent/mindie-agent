# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave 3 Pass 1 deep-review regression tests for coord/host_queue_remote.py."""

from __future__ import annotations

import os
import sqlite3
import sys
from pathlib import Path

import pytest
from mindie_agent.coord import host_queue_remote as hqr
from mindie_agent.coord.api import LeaseRequest, MachineRecord
from mindie_agent.coord.host_queue_client import (
    HostQueueClient,
    HostQueueError,
    LocalHostQueueTransport,
)
from mindie_agent.coord.machines import load_machines, upsert_machine
from mindie_agent.coord.python_selector import compute_build_jobs
from mindie_agent.core.outcome import PreconditionError


def _req(db: Path, sdir: Path, action: str, **kw: object) -> dict[str, object]:
    return {"host_state_dir": str(sdir), "db_path": str(db), "protocol_version": 2, "action": action, **kw}


@pytest.mark.tier1
def test_w3_expired_waiter_not_admitted_and_late_heartbeat_rejected(tmp_path: Path) -> None:
    sdir, db = tmp_path / "hq", tmp_path / "hq" / "queue.sqlite3"
    budget = {"total_workers": 4, "jobs_per_slot": 1, "memory_limit_mb": 8192, "cpu_quota_cores": 4.0}
    acquired = hqr.handle_request(
        _req(db, sdir, "submit-acquire", mode="compile", compile_slots=4, heartbeat_ttl_s=5.0),
        now=10.0,
        listening_ports=set(),
        compile_budget_override=budget,
    )
    a = acquired["lease"]
    epoch = acquired["coordination_epoch"]
    b = hqr.handle_request(
        _req(db, sdir, "submit-acquire", mode="compile", compile_slots=1, queue_ttl_s=1.0),
        now=11.0,
        listening_ports=set(),
        compile_budget_override=budget,
    )["lease"]
    assert a["state"] == "active" and b["state"] == "queued"

    # Late heartbeat after expires_at=15.0 MUST be rejected (not resurrect lease).
    late_hb = hqr.handle_request(
        _req(db, sdir, "heartbeat", lease_id=a["lease_id"], fence_token=a["fence_token"], expected_epoch=epoch),
        now=16.0,
        listening_ports=set(),
    )
    assert late_hb["ok"] is False and late_hb["error_code"] == "lease_expired"

    # Releasing a at t=17.0 MUST expire b (queue_ttl expired at 12.0), NOT promote b to active.
    rel = hqr.handle_request(
        _req(db, sdir, "release", lease_id=a["lease_id"], fence_token=a["fence_token"], quiet=True, expected_epoch=epoch),
        now=17.0,
        listening_ports=set(),
        compile_budget_override=budget,
    )
    assert rel["ok"] is True and rel["lease"]["state"] == "released"
    con = sqlite3.connect(db)
    b_state = con.execute("SELECT state FROM leases WHERE lease_id=?", (b["lease_id"],)).fetchone()[0]
    con.close()
    assert b_state == "expired"


def _compile_files(tmp_path: Path) -> tuple[Path, Path]:
    proc, cgroup = tmp_path / "proc", tmp_path / "cgroup"
    (proc / "self").mkdir(parents=True)
    (proc / "self/cgroup").write_text("0::/build\n")
    (proc / "meminfo").write_text("MemAvailable: 4194304 kB\nMemTotal: 16777216 kB\n")
    child = cgroup / "build"
    child.mkdir(parents=True)
    (cgroup / "memory.max").write_text("max")
    (cgroup / "cpu.max").write_text("200000 100000")
    (child / "memory.max").write_text("8589934592")
    (child / "memory.current").write_text("0")
    (child / "cpu.max").write_text("max 100000")
    return proc, cgroup


@pytest.mark.parametrize(
    ("file", "replacement"),
    [
        ("proc/meminfo", "MemTotal: 16777216 kB\n"),
        ("cgroup/build/memory.current", None),
        ("cgroup/build/memory.current", "unknown"),
        ("cgroup/build/memory.max", ""),
        ("cgroup/cpu.max", None),
        ("cgroup/cpu.max", "max 0"),
    ],
)
@pytest.mark.tier1
def test_compile_budget_refuses_missing_or_malformed_evidence(tmp_path, file, replacement) -> None:
    proc, cgroup = _compile_files(tmp_path)
    path = tmp_path / file
    if replacement is None:
        path.unlink()
    else:
        path.write_text(replacement)

    with pytest.raises(PreconditionError) as local:
        compute_build_jobs(proc_root=proc, cgroup_root=cgroup, cpu_count=8)
    assert local.value.error_code == "compile_budget_unavailable"

    machine = MachineRecord(alias="build-node", ssh_host="198.51.100.10")
    state_dir = tmp_path / "queue"
    client = HostQueueClient(
        transport=LocalHostQueueTransport(
            test_hooks={
                "_test_proc_root": str(proc),
                "_test_cgroup_root": str(cgroup),
                "_test_listening_ports": [],
            },
            python_executable=sys.executable,
        ),
        host_state_dir=str(state_dir),
        data_home=tmp_path / "data",
    )
    with pytest.raises(HostQueueError) as remote:
        client.submit_acquire(
            LeaseRequest(host_alias=machine.alias, owner="builder", mode="compile", requested_count=0, compile_slots=1),
            machine=machine,
        )
    assert remote.value.error_code == local.value.error_code
    assert not (state_dir / "queue.sqlite3").exists()


@pytest.mark.tier1
def test_compile_budget_distinguishes_kernel_root_from_missing_delegated_limits(tmp_path: Path) -> None:
    proc, cgroup = _compile_files(tmp_path)
    (proc / "self/mountinfo").write_text(f"42 1 0:42 / {cgroup} rw - cgroup2 cgroup rw\n")
    (cgroup / "cgroup.controllers").write_text("cpu memory")
    (cgroup / "memory.max").unlink()
    (cgroup / "cpu.max").unlink()
    (cgroup / "build/cpu.max").write_text("200000 100000")
    assert compute_build_jobs(proc_root=proc, cgroup_root=cgroup, cpu_count=8)["total_workers"] == 2

    (cgroup / "cgroup.type").write_text("domain")
    with pytest.raises(PreconditionError) as denied:
        compute_build_jobs(proc_root=proc, cgroup_root=cgroup, cpu_count=8)
    assert denied.value.error_code == "compile_budget_unavailable"


@pytest.mark.tier1
def test_compile_budget_preserves_observed_zero_available_memory(tmp_path: Path) -> None:
    proc, cgroup = _compile_files(tmp_path)
    (proc / "meminfo").write_text("MemAvailable: 0 kB\nMemTotal: 16777216 kB\n")
    budget = compute_build_jobs(proc_root=proc, cgroup_root=cgroup, cpu_count=16)
    assert budget == {
        "memory_limit_mb": 0, "total_workers": 0, "jobs_per_slot": 0, "cpu_quota_cores": 2.0,
    }
    machine = MachineRecord(alias="build-node", ssh_host="198.51.100.10")
    client = HostQueueClient(
        transport=LocalHostQueueTransport(
            test_hooks={
                "_test_proc_root": str(proc), "_test_cgroup_root": str(cgroup), "_test_listening_ports": [],
            },
            python_executable=sys.executable,
        ),
        host_state_dir=str(tmp_path / "queue"),
        data_home=tmp_path / "data",
    )
    request = LeaseRequest(host_alias=machine.alias, owner="builder", mode="compile", requested_count=0, compile_slots=1)
    waiting = client.submit_acquire(request, machine=machine)
    assert waiting.state == "queued"
    status = client.status(machine, lease_id=waiting.lease_id)
    assert status["leases"][0]["reason"] == "compile_budget_insufficient"
    assert status["compile_slots"] == []

    # Positive evidence from the same files allows the older waiter to be promoted.
    (proc / "meminfo").write_text("MemAvailable: 4194304 kB\nMemTotal: 16777216 kB\n")
    submitted = client.submit_acquire(request, machine=machine)
    status = client.status(machine, lease_id=waiting.lease_id)
    (promoted,) = status["leases"]
    assert promoted["state"] == "active" and promoted["fence_token"] > 0
    assert promoted["compile_budget"]["memory_limit_mb"] == 4096
    assert submitted.state == "queued"


@pytest.mark.tier1
@pytest.mark.skipif(os.name != "posix", reason="POSIX port probe executable fixture")
def test_w3_compile_budget_worker_cap_and_port_probe_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sdir, db = tmp_path / "hq", tmp_path / "hq" / "queue.sqlite3"
    proc, cgroup = _compile_files(tmp_path)
    budget = compute_build_jobs(proc_root=proc, cgroup_root=cgroup, cpu_count=2)
    assert budget["total_workers"] == 2
    leases = [
        hqr.handle_request(
            _req(db, sdir, "submit-acquire", mode="compile", compile_slots=1),
            now=20.0 + i,
            listening_ports=set(),
            proc_root=str(proc),
            cgroup_root=str(cgroup),
        )["lease"]
        for i in range(4)
    ]
    active = [lease for lease in leases if lease["state"] == "active"]
    assert len(active) == 1
    assert active[0]["compile_budget"]["jobs_per_slot"] == min(2, os.cpu_count() or 1)
    assert [lease["state"] for lease in leases] == ["active", "queued", "queued", "queued"]

    # Port probe timeout (rc=124) must fail closed instead of granting requested ports.
    ss = tmp_path / "ss"
    ss.write_text('#!/bin/sh\n[ "$*" = -ltnH ] || exit 2\nexit 124\n', encoding="utf-8")
    ss.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    res = hqr.handle_request(
        _req(db, sdir, "submit-acquire", mode="compile", compile_slots=1, requested_ports=[31017]),
        now=30.0,
        compile_budget_override={"total_workers": 8, "jobs_per_slot": 1, "memory_limit_mb": 8192, "cpu_quota_cores": 8.0},
    )
    assert res["lease"]["state"] == "queued"
    assert res["lease"]["service_ports"] == []
    assert res["lease"]["reason"] == "port_probe_failed"


@pytest.mark.tier1
def test_w2_patrol_005_v01_endpoints_migration_and_host_list_notice(tmp_path: Path) -> None:
    """W2-PATROL-005: v0.1 endpoints.json triggers read-only notice on host list and migrates cleanly."""
    import io
    import json

    from mindie_agent.coord.cli import CoordCliDeps
    from mindie_agent.coord.cli import main as coord_main
    from mindie_agent.coord.machines import load_machines
    from mindie_agent.remote.target import clear_caches, resolve_target

    cfg = tmp_path / "cfg_v01"
    cfg.mkdir(parents=True, exist_ok=True)
    ep_path = cfg / "endpoints.json"
    orig_ep_text = (
        json.dumps(
            {
                "default_alias": "patrol-synthetic",
                "endpoints": {
                    "patrol-synthetic": {
                        "host": "127.0.0.1",
                        "port": 2222,
                        "user": "tester",
                        "cwd": "/tmp",
                        "root": "/tmp",
                        "container": {"mode": "docker_exec", "name": "ctr_v01", "image": "img:1"},
                    },
                    "a3-second": {"host": "127.0.0.2", "port": 22, "user": "root"},
                },
            },
            indent=2,
        )
        + "\n"
    )
    ep_path.write_text(orig_ep_text, encoding="utf-8")

    # 1. `host list --json` stays strictly read-only & surfaces legacy endpoints notice
    out_buf, err_buf = io.StringIO(), io.StringIO()
    deps = CoordCliDeps(config_home=cfg, data_home=tmp_path / "data", stdout=out_buf, stderr=err_buf)
    rc = coord_main(["host", "list", "--json"], deps=deps)
    assert rc == 0
    listed = json.loads(out_buf.getvalue())
    assert listed["count"] == 0
    assert "endpoints.json" in listed["migration_notice"]
    assert "patrol-synthetic" in listed["legacy_endpoints"]["aliases"]
    assert not (cfg / "machines.json").exists()
    assert ep_path.read_text(encoding="utf-8") == orig_ep_text

    # 2. `host migrate --dry-run --json` previews without writing machines.json
    dry_buf = io.StringIO()
    rc_dry = coord_main(
        ["host", "migrate", "--dry-run", "--json"],
        deps=CoordCliDeps(config_home=cfg, data_home=tmp_path / "data", stdout=dry_buf, stderr=io.StringIO()),
    )
    assert rc_dry == 0
    dry_payload = json.loads(dry_buf.getvalue())
    assert dry_payload["dry_run"] is True
    assert set(dry_payload["migrated_aliases"]) == {"patrol-synthetic", "a3-second"}
    assert not (cfg / "machines.json").exists()

    # 3. `host migrate --json` writes mindie-machines/2 without altering endpoints.json
    mig_buf = io.StringIO()
    rc_mig = coord_main(
        ["host", "migrate", "--json"],
        deps=CoordCliDeps(config_home=cfg, data_home=tmp_path / "data", stdout=mig_buf, stderr=io.StringIO()),
    )
    assert rc_mig == 0
    mig_payload = json.loads(mig_buf.getvalue())
    assert mig_payload["migrated_count"] == 2
    assert mig_payload["default_alias"] == "patrol-synthetic"
    assert ep_path.read_text(encoding="utf-8") == orig_ep_text

    # 4. Resulting machines.json works across both coord.machines and remote.target
    reg = load_machines(config_home=cfg)
    assert reg.get("patrol-synthetic") is not None
    assert reg.get("patrol-synthetic").ssh_port == 2222  # type: ignore[union-attr]
    clear_caches()
    spec = resolve_target("patrol-synthetic", machines_path=cfg / "machines.json")
    assert spec.host == "127.0.0.1" and spec.port == 2222 and spec.user == "tester"
    assert spec.container_name == "ctr_v01" and spec.cwd == "/tmp"

    # 5. Second migrate without --overwrite skips existing aliases cleanly
    mig2_buf = io.StringIO()
    rc_mig2 = coord_main(
        ["host", "migrate", "--json"],
        deps=CoordCliDeps(config_home=cfg, data_home=tmp_path / "data", stdout=mig2_buf, stderr=io.StringIO()),
    )
    assert rc_mig2 == 0
    mig2_payload = json.loads(mig2_buf.getvalue())
    assert mig2_payload["migrated_count"] == 0
    assert set(mig2_payload["skipped_existing"]) == {"patrol-synthetic", "a3-second"}


@pytest.mark.tier1
def test_w2_patrol_009_lease_cli_host_state_dir_and_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """W2-PATROL-009: lease CLI exposes --host-state-dir and honors MINDIE_COORD_HOST_STATE_DIR."""
    from mindie_agent.coord.api import DEFAULT_HOST_STATE_DIR
    from mindie_agent.coord.cli import CoordCliDeps, _get_hq_client, build_coord_parser
    from mindie_agent.coord.host_queue_client import HostQueueClient

    monkeypatch.delenv("MINDIE_COORD_HOST_STATE_DIR", raising=False)
    assert _get_hq_client(CoordCliDeps(), None).host_state_dir == DEFAULT_HOST_STATE_DIR
    assert HostQueueClient().host_state_dir == DEFAULT_HOST_STATE_DIR

    monkeypatch.setenv("MINDIE_COORD_HOST_STATE_DIR", "/tmp/mindie-qa-env-hq")
    assert _get_hq_client(CoordCliDeps(), None).host_state_dir == "/tmp/mindie-qa-env-hq"
    assert HostQueueClient().host_state_dir == "/tmp/mindie-qa-env-hq"

    # Explicit override beats env var
    assert (
        _get_hq_client(CoordCliDeps(), None, host_state_dir="/tmp/mindie-qa-flag-hq").host_state_dir
        == "/tmp/mindie-qa-flag-hq"
    )

    # Parser accepts --host-state-dir both before and after lease subcommand
    parser = build_coord_parser()
    ns_after = parser.parse_args(["lease", "acquire", "a3-0", "--count", "2", "--host-state-dir", "/tmp/hq-after"])
    assert ns_after.host_state_dir == "/tmp/hq-after"
    ns_before = parser.parse_args(["lease", "--host-state-dir", "/tmp/hq-before", "status", "a3-0"])
    assert ns_before.host_state_dir == "/tmp/hq-before"


@pytest.mark.tier0
@pytest.mark.skipif(os.name != "posix", reason="POSIX SSH executable fixture")
def test_w4_fleet_probe_ssh_banner_resilience_fast_path_retry_and_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hardened fleet_probe SSH banner resilience: zero fast-path delay, 1 transient retry, strict outer budget."""
    import time

    from mindie_agent.coord import fleet_probe as fp
    from mindie_agent.core.api import new_cancellation_token

    ok_output = (
        "===NPU_SMI===\n"
        "+------------------------------------------------------------------------------------------------+\n"
        "| npu-smi 23.0.0                   Version: 23.0.0                                               |\n"
        "+---------------------------+---------------+----------------------------------------------------+\n"
        "| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|\n"
        "| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |\n"
        "+===========================+===============+====================================================+\n"
        "| 0     910B3               | OK            | 92.5        42                0    / 0             |\n"
        "| 0                         | 0000:C1:00.0  | 0           3284 / 15143      2850 / 65536         |\n"
        "+===========================+===============+====================================================+\n"
        "===NPU_SMI_RC===0\n"
        "===DOCKER_PS===\n"
        "===DOCKER_PS_RC===0\n"
        "===PROC_NPU===\n"
        "===SYS===\n32\n0.50 0.40 0.30 1/100 42\nMemTotal: 65536000 kB\nMemAvailable: 32768000 kB\n"
        "===DF===\n"
        "===TOP_CPU===\n"
    )
    upsert_machine(MachineRecord(alias="ascend-a3-host-b", ssh_host="192.0.2.3"))
    host = load_machines().machines["ascend-a3-host-b"]
    ssh_log = tmp_path / "ssh-timeouts"
    probe_output = tmp_path / "probe-output"
    probe_output.write_text(ok_output, encoding="utf-8")
    monkeypatch.setenv("TEST_SSH_LOG", str(ssh_log))
    monkeypatch.setenv("TEST_PROBE_OUTPUT", str(probe_output))
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    ssh = tmp_path / "ssh"
    ssh.write_text("""#!/bin/sh
for arg do
    case "$arg" in ConnectTimeout=*) printf '%s\\n' "$arg" >> "$TEST_SSH_LOG" ;; esac
done
cat >/dev/null
cat "$TEST_PROBE_OUTPUT"
""", encoding="utf-8")
    ssh.chmod(0o755)

    # Warm one-time lazy imports and first-exec OS check for the temp fixture script before timing fast-path RTT.
    from mindie_agent.core.api import Deadline, ProcessSpec, run_owned

    run_owned(ProcessSpec((str(ssh),), Deadline.from_timeout(5.0), stdin_bytes=b""))
    ssh_log.unlink(missing_ok=True)

    # (a) A successful probe takes one SSH round trip.
    t0 = time.monotonic()
    snap_fast = fp.probe_hosts(
        [host],
        refresh=True,
        timeout_s=5.0,
        cache_path=tmp_path / "cache_fast.json",
        now_fn=lambda: 1000.0,
    )
    fast_elapsed = time.monotonic() - t0
    assert len(ssh_log.read_text(encoding="utf-8").splitlines()) == 1
    assert snap_fast.hosts[0].reachable is True
    assert fast_elapsed < 0.25

    # (b) Transient SSH banner timeout retries once and succeeds; non-transient auth error does not retry.
    banner_attempts: list[float] = []

    def _banner_retry_runner(rec: MachineRecord, script: str, timeout_s: float, tok: object) -> tuple[int, str, str]:
        del rec, script, tok
        banner_attempts.append(timeout_s)
        if len(banner_attempts) == 1:
            return (255, "", "Connection timed out during banner exchange\n")
        return (0, ok_output, "")

    snap_retry = fp.probe_hosts(
        [host],
        runner=_banner_retry_runner,
        refresh=True,
        timeout_s=15.0,
        cache_path=tmp_path / "cache_retry.json",
        now_fn=lambda: 1010.0,
    )
    assert len(banner_attempts) == 2
    assert snap_retry.hosts[0].reachable is True
    assert snap_retry.hosts[0].error_code is None
    # Retry timeout strictly reserves cleanup grace inside the remaining outer budget.
    assert banner_attempts[1] <= 12.0

    # Non-transient auth error must fail fast with 0 retries.
    auth_calls = 0

    def _auth_fail_runner(rec: MachineRecord, script: str, timeout_s: float, tok: object) -> tuple[int, str, str]:
        nonlocal auth_calls
        del rec, script, timeout_s, tok
        auth_calls += 1
        return (255, "", "Permission denied (publickey,password).\n")

    snap_auth = fp.probe_hosts(
        [host],
        runner=_auth_fail_runner,
        refresh=True,
        timeout_s=15.0,
        cache_path=tmp_path / "cache_auth.json",
        now_fn=lambda: 1020.0,
    )
    assert auth_calls == 1
    assert snap_auth.hosts[0].reachable is False
    assert snap_auth.hosts[0].error_code == "probe_ssh_failed"

    # Persistent banner failure caps strictly at 1 retry (2 total attempts).
    always_banner_calls = 0

    def _always_banner_runner(rec: MachineRecord, script: str, timeout_s: float, tok: object) -> tuple[int, str, str]:
        nonlocal always_banner_calls
        del rec, script, timeout_s, tok
        always_banner_calls += 1
        return (255, "", "kex_exchange_identification: read: Connection reset by peer\n")

    snap_cap = fp.probe_hosts(
        [host],
        runner=_always_banner_runner,
        refresh=True,
        timeout_s=1.0,
        cache_path=tmp_path / "cache_cap.json",
        now_fn=lambda: 1030.0,
    )
    assert always_banner_calls == 2
    assert snap_cap.hosts[0].reachable is False
    assert snap_cap.hosts[0].error_code == "probe_ssh_failed"

    # (c) Hard outer timeout budget strictly prevents retry when remaining budget is exhausted.
    budget_calls = 0

    def _exhaust_budget_runner(rec: MachineRecord, script: str, timeout_s: float, tok: object) -> tuple[int, str, str]:
        nonlocal budget_calls
        del rec, script, timeout_s, tok
        budget_calls += 1
        time.sleep(0.14)
        return (255, "", "Connection timed out during banner exchange\n")

    t_b0 = time.monotonic()
    snap_budget = fp.probe_hosts(
        [host],
        runner=_exhaust_budget_runner,
        refresh=True,
        timeout_s=0.18,
        cache_path=tmp_path / "cache_budget.json",
        now_fn=lambda: 1040.0,
    )
    budget_elapsed = time.monotonic() - t_b0
    assert budget_calls == 1, "Must not start a retry when remaining outer budget is insufficient"
    assert budget_elapsed < 0.45
    assert snap_budget.hosts[0].reachable is False

    # Verify run_probe_via_ssh ConnectTimeout leaves headroom inside timeout_s and tolerates >8.1s banners.
    rc12, _, _ = fp.run_probe_via_ssh(host, fp.FLEET_PROBE_SCRIPT, 12.0, new_cancellation_token())
    rc6, _, _ = fp.run_probe_via_ssh(host, fp.FLEET_PROBE_SCRIPT, 6.0, new_cancellation_token())
    assert rc12 == 0 and rc6 == 0
    assert ssh_log.read_text(encoding="utf-8").splitlines()[1:] == ["ConnectTimeout=10", "ConnectTimeout=5"]


@pytest.mark.tier1
def test_bug21_compile_budget_supports_openeuler_cgroup_v1(tmp_path: Path) -> None:
    """BUG-21: Linux compile capacity works cleanly on openEuler 24.03 cgroup v1 hierarchies."""
    # Case A: bounded cgroup v1 slice + unlimited parent
    proc_a = tmp_path / "proc_a"
    cg_a = tmp_path / "cg_a"
    (proc_a / "self").mkdir(parents=True)
    (proc_a / "meminfo").write_text("MemTotal:       268435456 kB\nMemAvailable:   134217728 kB\n")
    (proc_a / "self/cgroup").write_text(
        "12:pids:/user.slice/user-1000.slice\n"
        "8:memory:/user.slice/user-1000.slice\n"
        "4:cpu,cpuacct:/user.slice/user-1000.slice\n"
    )
    for rel, lim, use, q, p in (
        ("memory", "9223372036854771712", "0", None, None),
        ("memory/user.slice", "9223372036854771712", "0", None, None),
        ("memory/user.slice/user-1000.slice", str(16 * 1024**3), str(2 * 1024**3), None, None),
        ("cpu", None, None, "-1", "100000"),
        ("cpu/user.slice", None, None, "-1", "100000"),
        ("cpu/user.slice/user-1000.slice", None, None, "400000", "100000"),
    ):
        d = cg_a / rel
        d.mkdir(parents=True, exist_ok=True)
        if lim is not None:
            (d / "memory.limit_in_bytes").write_text(lim)
            (d / "memory.usage_in_bytes").write_text(use)
        if q is not None:
            (d / "cpu.cfs_quota_us").write_text(q)
            (d / "cpu.cfs_period_us").write_text(p)

    bounded = compute_build_jobs(proc_root=proc_a, cgroup_root=cg_a, cpu_count=64)
    # 16 GiB * 0.9 - 2 GiB = 12.4 GiB -> 12697 MiB; CPU quota = 4.0 cores -> 4 workers
    assert bounded["cpu_quota_cores"] == 4.0
    assert bounded["memory_limit_mb"] == 12697
    assert bounded["total_workers"] == 4

    # Case B: container-mounted cgroup v1 root where /proc/self/cgroup has host subpath
    proc_b = tmp_path / "proc_b"
    cg_b = tmp_path / "cg_b"
    (proc_b / "self").mkdir(parents=True)
    (proc_b / "meminfo").write_text("MemTotal:       67108864 kB\nMemAvailable:   32768000 kB\n")
    (proc_b / "self/cgroup").write_text("8:memory:/docker/abc\n4:cpu,cpuacct:/docker/abc\n")
    (cg_b / "memory").mkdir(parents=True)
    (cg_b / "cpu,cpuacct").mkdir(parents=True)
    (cg_b / "memory/memory.limit_in_bytes").write_text("9223372036854771712")
    (cg_b / "memory/memory.usage_in_bytes").write_text("1048576")
    (cg_b / "cpu,cpuacct/cpu.cfs_quota_us").write_text("-1")
    (cg_b / "cpu,cpuacct/cpu.cfs_period_us").write_text("100000")

    unbounded = compute_build_jobs(proc_root=proc_b, cgroup_root=cg_b, cpu_count=16)
    assert unbounded["cpu_quota_cores"] == 16.0
    assert unbounded["memory_limit_mb"] == 32000
    assert unbounded["total_workers"] == 15

    # Case C: hybrid cgroup v1+v2 (0:: unified without memory/cpu + v1 memory/cpu) and ARM64 64 KiB sentinel
    proc_c = tmp_path / "proc_c"
    cg_c = tmp_path / "cg_c"
    (proc_c / "self").mkdir(parents=True)
    (proc_c / "meminfo").write_text("MemTotal:       67108864 kB\nMemAvailable:   32768000 kB\n")
    (proc_c / "self/cgroup").write_text(
        "0::/user.slice\n"
        "8:memory:/user.slice\n"
        "4:cpu,cpuacct:/user.slice\n"
    )
    (cg_c / "user.slice").mkdir(parents=True)
    (cg_c / "cgroup.controllers").write_text("pids\n")
    (cg_c / "memory/user.slice").mkdir(parents=True)
    (cg_c / "cpu,cpuacct/user.slice").mkdir(parents=True)
    (cg_c / "memory/memory.limit_in_bytes").write_text("9223372036854770272")
    (cg_c / "memory/memory.usage_in_bytes").write_text("0")
    (cg_c / "memory/user.slice/memory.limit_in_bytes").write_text("9223372036854770272")
    (cg_c / "memory/user.slice/memory.usage_in_bytes").write_text("1048576")
    (cg_c / "cpu,cpuacct/cpu.cfs_quota_us").write_text("-1")
    (cg_c / "cpu,cpuacct/cpu.cfs_period_us").write_text("100000")
    (cg_c / "cpu,cpuacct/user.slice/cpu.cfs_quota_us").write_text("600000")
    (cg_c / "cpu,cpuacct/user.slice/cpu.cfs_period_us").write_text("100000")

    hybrid = compute_build_jobs(proc_root=proc_c, cgroup_root=cg_c, cpu_count=16)
    assert hybrid["cpu_quota_cores"] == 6.0
    assert hybrid["memory_limit_mb"] == 32000
    assert hybrid["total_workers"] == 6


