# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Comprehensive Tier-0/Tier-1 tests for `mindie_agent.offload` (router + executor)."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tarfile
import uuid
import zipfile
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.coord.api import (
    ContainerBinding,
    HardwareSummary,
    LeaseReceipt,
    MachineRecord,
)
from mindie_agent.coord.machines import MachinesRegistry
from mindie_agent.core.api import (
    Deadline,
    ExitCode,
    LocalRamCheckResult,
    OutcomeState,
    PlatformKind,
    ProcessSpec,
    run_owned,
)
from mindie_agent.offload import (
    LocalProbeSnapshot,
    LocalRamCircuitBreakerError,
    OffloadPolicy,
    OffloadRoutingError,
    RemoteExecResult,
    RemoteHostCandidate,
    WheelSyncError,
    WorkloadTier,
    ZeroRawPullError,
    build_full_package_tarball,
    build_isolated_smoke_command,
    build_pure_python_wheel,
    build_shm_wrapped_command,
    collect_doctor_readiness,
    enforce_zero_raw_pull_guard,
    execute_offloaded,
    machines_to_candidates,
    parse_lease_receipt,
    parse_shm_cleaned_sentinel,
    route_workload,
    run_fixed_sim_doctor_report,
    select_cpu_offload_host,
    sync_remote_package,
    validate_zero_raw_pull_transfer,
)
from mindie_agent.offload import executor as ex
from mindie_agent.remote.artifact_stream import ArtifactPushResult


def _sample_lease_dict(*, gang: bool = False) -> dict[str, Any]:
    data: dict[str, Any] = {
        "schema_version": "mindie-lease-receipt/1",
        "lease_id": "lease-abc123",
        "mode": "gang" if gang else "exclusive",
        "expires_at": "2099-01-01T00:00:00Z",
        "state": "active",
        "owner": "tester",
        "host": "192.0.2.10",
        "host_alias": "asc-a3-01",
        "container": "mindie-dev",
        "canonical_host_id": "192.0.2.10:22",
        "coordination_epoch": "epoch-2026-01",
        "fence_token": 42,
        "allowed_phy_ids": [0, 1, 2, 3],
        "ascend_rt_visible_devices": "0,1,2,3",
        "service_ports": [30001],
        "nnodes": 2 if gang else 1,
        "node_rank": 1 if gang else 0,
        "nproc_per_node": 4,
    }
    if gang:
        data["master_addr"] = "192.0.2.9"
        data["master_port"] = 29500
    return data


def _sample_candidates() -> tuple[RemoteHostCandidate, ...]:
    return (
        RemoteHostCandidate(
            host_id="mac-arm",
            ssh_host="192.0.2.5",
            os_family="darwin",
            cpu_cores=64,
            ram_gib=128.0, available_ram_gib=128.0,
            c11_accel_cached=True,
        ),
        RemoteHostCandidate(
            host_id="linux-small",
            ssh_host="192.0.2.6",
            os_family="linux",
            cpu_cores=24,
            ram_gib=64.0, available_ram_gib=64.0,
            c11_accel_cached=False,
        ),
        RemoteHostCandidate(
            host_id="linux-b",
            ssh_host="192.0.2.13",
            os_family="linux",
            cpu_cores=64,
            ram_gib=256.0, available_ram_gib=256.0,
            c11_accel_cached=True,
        ),
        RemoteHostCandidate(
            host_id="linux-a",
            ssh_host="192.0.2.12",
            os_family="linux",
            cpu_cores=64,
            ram_gib=256.0, available_ram_gib=256.0,
            c11_accel_cached=True,
        ),
        RemoteHostCandidate(
            host_id="linux-noc11",
            ssh_host="192.0.2.14",
            os_family="linux",
            cpu_cores=128,
            ram_gib=512.0, available_ram_gib=512.0,
            c11_compiler_available=False,
            c11_accel_cached=True,
        ),
        RemoteHostCandidate(
            host_id="linux-down",
            ssh_host="192.0.2.15",
            os_family="linux",
            reachable=False,
            cpu_cores=128,
            ram_gib=512.0, available_ram_gib=512.0,
            c11_accel_cached=True,
        ),
    )


@pytest.mark.tier0
def test_route_t0_always_local_and_never_calls_ram_breaker() -> None:
    ram_calls = 0

    def fake_ram(*, min_available_bytes: int = 0) -> LocalRamCheckResult:
        nonlocal ram_calls
        ram_calls += 1
        return LocalRamCheckResult(True, 16 * 1024**3, min_available_bytes, 32 * 1024**3, PlatformKind.MACOS)

    policy = OffloadPolicy(tier=WorkloadTier.T0, command_domain="sim", command_name="catalog")
    decision = route_workload(policy, machines=_sample_candidates(), ram_checker=fake_ram)

    assert decision.location == "local"
    assert decision.target_host is None
    assert decision.resolved_jobs == 1
    assert decision.severity == "ok"
    assert ram_calls == 0


@pytest.mark.tier0
def test_select_cpu_offload_host_deterministic_and_degraded_16c() -> None:
    best, notes = select_cpu_offload_host(_sample_candidates())
    assert best is not None
    # Tie on cached=True, 64C, 256G broken deterministically by lexical host_id ("linux-a" < "linux-b").
    assert best.host_id == "linux-a"
    assert notes == ()

    # Degrade gracefully to >=16C when no >=32C Linux host exists.
    small_only = (
        RemoteHostCandidate(host_id="box-24c", ssh_host="192.0.2.8", os_family="linux", cpu_cores=24, ram_gib=96.0, available_ram_gib=96.0),
    )
    degraded, deg_notes = select_cpu_offload_host(small_only)
    assert degraded is not None
    assert degraded.host_id == "box-24c"
    assert len(deg_notes) == 1
    assert "degraded" in deg_notes[0]


@pytest.mark.tier0
def test_machines_registry_readonly_candidate_conversion(tmp_path: Path) -> None:
    rec = MachineRecord(
        alias="asc-01",
        ssh_host="192.0.2.18",
        hardware=HardwareSummary(
            machine_type="A3",
            soc_name="Ascend910C",
            npu_count=8,
            die_count=16,
            hbm_per_die_mb=65536,
            cpu_cores=96,
            memory_total_mb=512 * 1024,
        ),
        container=ContainerBinding(mode="docker_exec", name="mindie-dev", image="ascend:9.3"),
        tags=("c11_cached",),
    )
    reg = MachinesRegistry(
        schema_version="mindie-machines/2",
        path=tmp_path / "machines.json",
        machines={"asc-01": rec},
    )
    cands = machines_to_candidates(reg)
    assert len(cands) == 1
    assert cands[0].host_id == "asc-01"
    assert cands[0].cpu_cores == 96
    assert cands[0].ram_gib == pytest.approx(512.0)
    assert cands[0].c11_accel_cached is True
    assert cands[0].container_name == "mindie-dev"


@pytest.mark.tier0
def test_route_t1_local_c11_first_vs_auto_remote_offload() -> None:
    ram_calls = 0

    def fake_ram(*, min_available_bytes: int = 0) -> LocalRamCheckResult:
        nonlocal ram_calls
        ram_calls += 1
        return LocalRamCheckResult(True, 16 * 1024**3, min_available_bytes, 32 * 1024**3, PlatformKind.MACOS)

    healthy_mac = LocalProbeSnapshot(
        cpu_count=10,
        total_ram_gib=32.0,
        available_ram_gib=16.0,
        c11_accel_available=True,
        c11_accel_active=True,
        execution_backend="c11",
    )
    # Small local T1 (<4 work_units) stays local C11-first with 0 RAM breaker calls.
    policy_small = OffloadPolicy(tier=WorkloadTier.T1, command_domain="sim", command_name="report", work_units=2)
    d_local = route_workload(
        policy_small,
        local_probe=healthy_mac,
        machines=_sample_candidates(),
        ram_checker=fake_ram,
    )
    assert d_local.location == "local"
    assert d_local.severity == "ok"
    assert d_local.resolved_jobs == 2
    assert ram_calls == 0

    # Heavy T1 (work_units >= 4) auto-offloads remote-first (CPU-only) when a stronger Linux host exists.
    policy_heavy = OffloadPolicy(tier=WorkloadTier.T1, command_domain="sim", command_name="report", work_units=4)
    d_auto_remote = route_workload(
        policy_heavy,
        local_probe=healthy_mac,
        machines=_sample_candidates(),
        ram_checker=fake_ram,
    )
    assert d_auto_remote.location == "remote"
    assert d_auto_remote.target_host == "linux-a"
    assert d_auto_remote.lease_injection is None
    assert d_auto_remote.notice is not None and "Auto-offloaded to linux-a" in d_auto_remote.notice

    # No C11 locally -> auto offload to linux-a with /dev/shm workdir & 0 RAM breaker calls.
    no_c11_laptop = LocalProbeSnapshot(
        cpu_count=8,
        total_ram_gib=16.0,
        available_ram_gib=10.0,
        c11_accel_available=False,
        c11_accel_active=False,
    )
    d_remote = route_workload(
        policy_small,
        local_probe=no_c11_laptop,
        machines=_sample_candidates(),
        ram_checker=fake_ram,
        run_id="run12345",
    )
    assert d_remote.location == "remote"
    assert d_remote.target_host == "linux-a"
    assert d_remote.remote_workdir == "/dev/shm/mindie-sim-run12345"
    assert d_remote.lease_injection is None
    assert ram_calls == 0


@pytest.mark.tier0
def test_route_local_ram_circuit_breaker_clamp_and_trip() -> None:
    low_probe = LocalProbeSnapshot(
        cpu_count=16,
        total_ram_gib=8.0,
        available_ram_gib=5.0,
        c11_accel_available=False,
        c11_accel_active=False,
    )
    policy = OffloadPolicy(
        tier=WorkloadTier.T1,
        command_domain="sim",
        command_name="sweep",
        target="local",
        work_units=12,
        requested_jobs=8,
    )

    # 5.5 GiB available -> usable = 3.5 GiB -> floor(3.5 / 1.5) = 2 workers (clamped from 8).
    def tight_ram(*, min_available_bytes: int = 0) -> LocalRamCheckResult:
        avail = int(5.5 * 1024**3)
        return LocalRamCheckResult(avail >= min_available_bytes, avail, min_available_bytes, 8 * 1024**3, PlatformKind.LINUX)

    dec = route_workload(policy, local_probe=low_probe, machines=_sample_candidates(), ram_checker=tight_ram)
    assert dec.location == "local"
    assert dec.resolved_jobs == 2
    assert dec.ram_clamped is True
    assert dec.severity == "warn"
    assert "c11_unavailable_local_fallback" in dec.warnings
    assert any("local_ram_clamped_workers" in w for w in dec.warnings)

    # 2.5 GiB available < 3.5 GiB required -> LocalRamCircuitBreakerError with --target hint.
    def oom_ram(*, min_available_bytes: int = 0) -> LocalRamCheckResult:
        avail = int(2.5 * 1024**3)
        return LocalRamCheckResult(False, avail, min_available_bytes, 8 * 1024**3, PlatformKind.LINUX)

    with pytest.raises(LocalRamCircuitBreakerError) as exc_info:
        route_workload(policy, local_probe=low_probe, machines=_sample_candidates(), ram_checker=oom_ram)
    assert exc_info.value.exit_code == ExitCode.RUNTIME_ERROR
    assert exc_info.value.recommended_target == "linux-a"
    assert exc_info.value.input_repair
    assert "linux-a" in exc_info.value.input_repair[0].suggestion


@pytest.mark.tier0
def test_route_t2_heavy_and_zero_raw_pull_and_t3_lease_injection(tmp_path: Path) -> None:
    # T2 heavy sim without remote host and without force_local -> exit 2:
    # small machine triggers HEAVY_LOCAL_WORKLOAD_GUARD; large machine triggers T2_NO_REMOTE_HOST.
    p_t2 = OffloadPolicy(tier=WorkloadTier.T2, command_domain="sim", command_name="matrix", work_units=43)
    with pytest.raises(OffloadRoutingError) as exc_t2_small:
        route_workload(p_t2, local_probe=LocalProbeSnapshot(8, 16.0, 12.0, True, True), machines=())
    assert exc_t2_small.value.exit_code == ExitCode.USAGE_ERROR
    assert exc_t2_small.value.error_code == "HEAVY_LOCAL_WORKLOAD_GUARD"

    with pytest.raises(OffloadRoutingError) as exc_t2:
        route_workload(p_t2, local_probe=LocalProbeSnapshot(32, 64.0, 48.0, True, True), machines=())
    assert exc_t2.value.exit_code == ExitCode.USAGE_ERROR
    assert exc_t2.value.error_code == "T2_NO_REMOTE_HOST"

    # T2 profiler Zero-Raw-Pull forbids target="local".
    p_zrp_bad = OffloadPolicy(
        tier=WorkloadTier.T2,
        command_domain="profiler",
        command_name="analyze",
        target="local",
        requires_zero_raw_pull=True,
    )
    with pytest.raises(OffloadRoutingError) as exc_zrp:
        route_workload(p_zrp_bad, machines=_sample_candidates())
    assert exc_zrp.value.error_code == "ZERO_RAW_PULL_VIOLATION"

    # T3 requires valid mindie-lease-receipt/1.
    p_t3 = OffloadPolicy(
        tier=WorkloadTier.T3,
        command_domain="profiler",
        command_name="capture",
        requires_npu_lease=True,
    )
    with pytest.raises(OffloadRoutingError) as exc_missing:
        route_workload(p_t3)
    assert exc_missing.value.error_code == "MISSING_LEASE_RECEIPT"

    # Valid Gang lease file -> LeaseEnvInjection flags & env overrides.
    lease_file = tmp_path / "lease.json"
    lease_file.write_text(json.dumps(_sample_lease_dict(gang=True)), encoding="utf-8")
    dec_t3 = route_workload(p_t3, lease_receipt=lease_file)
    assert dec_t3.location == "remote"
    assert dec_t3.use_subreaper_background is True
    assert dec_t3.lease_injection is not None
    assert dec_t3.lease_injection.allowed_phy_ids == (0, 1, 2, 3)
    # BRG-05 / RT-17: cli_flags() defaults to (), NEVER emits --fence-token, only emits --allowed-phy-ids when allowlisted.
    assert dec_t3.lease_injection.cli_flags() == ()
    gated_flags = dec_t3.lease_injection.cli_flags("fabric-probe")
    assert gated_flags == ("--allowed-phy-ids", "0,1,2,3")
    assert "--fence-token" not in gated_flags
    env = dict(dec_t3.lease_injection.env_overrides())
    assert env["ASCEND_RT_VISIBLE_DEVICES"] == "0,1,2,3"
    assert env["MINDIE_LEASE_ID"] == "lease-abc123"
    assert env["MINDIE_FENCE_TOKEN"] == "42"
    assert env["MINDIE_COORDINATION_EPOCH"] == "epoch-2026-01"
    assert env["NNODES"] == "2"

    # Mismatched ascend_rt_visible_devices rejected.
    bad_lease = _sample_lease_dict()
    bad_lease["ascend_rt_visible_devices"] = "0,1"
    with pytest.raises(OffloadRoutingError):
        parse_lease_receipt(bad_lease)

    # Also accepts frozen LeaseReceipt directly.
    lr = LeaseReceipt(
        schema_version="mindie-lease-receipt/1",
        lease_id="lease-direct",
        mode="exclusive",
        state="active",
        owner="tester",
        host="192.0.2.10",
        host_alias="asc-01",
        container="c1",
        canonical_host_id="192.0.2.10:22",
        coordination_epoch="ep-1",
        fence_token=9,
        allowed_phy_ids=(4, 5),
        ascend_rt_visible_devices="4,5",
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
    assert inj.lease_id == "lease-direct"
    assert inj.allowed_phy_ids == (4, 5)


@pytest.mark.tier1
def test_sim11_public_report_accepts_confirmed_python_and_refuses_build_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mindie_agent.sim import runtime_advisor
    from mindie_agent.sim.prediction.runtime import accel_build

    # Supply the build-layer observation while exercising the public Sim advisor and Offload doctor.
    monkeypatch.setattr(accel_build, "build_accel", lambda **_: {"ok": False, "reason": "compiler missing"})
    report = collect_doctor_readiness(sim_runtime_advisor=runtime_advisor)
    assert report.ok is False
    assert report.execution_backend == "python_fallback"
    assert report.offload_recommended is True
    assert report.severity == "warn"
    assert "c11_accel_unavailable" in report.reasons

    monkeypatch.setattr(accel_build, "build_accel", lambda **_: {"ok": True})
    with pytest.raises(OffloadRoutingError) as exc_info:
        run_fixed_sim_doctor_report(runtime_advisor)
    assert exc_info.value.error_code == "SIM_READINESS_UNCONFIRMED"


@pytest.mark.tier0
def test_sim11_doctor_readiness_uses_bundled_sim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mindie_agent.sim import runtime_advisor

    monkeypatch.setenv("MINDIE_CACHE_HOME", str(tmp_path / "sim-cache"))
    monkeypatch.setenv("MINDIE_SIM_CC", str(tmp_path / "absent-compiler"))
    report = collect_doctor_readiness(sim_runtime_advisor=runtime_advisor, compile_accel=False)

    assert report.schema_version == "mindie-doctor-readiness/1"
    assert report.execution_backend == "python_fallback"
    assert report.c11_accel_active is False and report.c11_abi_version == 0
    assert report.compiler_available is False and "c_compiler_unavailable" in report.reasons
    assert report.ok is False and report.offload_recommended is True
    assert report.severity == "warn" and "c11_accel_unavailable" in report.reasons
    assert 1 <= report.recommended_auto_workers <= report.host_cpu_count
    assert not (tmp_path / "sim-cache").exists()


@pytest.mark.tier1
@pytest.mark.skipif(os.name != "posix", reason="Requires POSIX shells and scratch paths")
@pytest.mark.parametrize("shell", ["/bin/sh", "bash"])
@pytest.mark.parametrize("fail", [False, True])
def test_shm_wrapper_executes_and_cleans_up(tmp_path: Path, shell: str, fail: bool) -> None:
    df = tmp_path / "df"
    df.write_text(
        "#!/bin/sh\nprintf 'Filesystem 1024-blocks Used Available Capacity Mounted on\\n"
        "tmpfs 4194303 0 4194303 0%% /dev/shm\\n'\n",
        encoding="utf-8",
        newline="\n",
    )
    df.chmod(0o755)
    run_id = uuid.uuid4().hex
    command = (
        'printf "%s\\n" "$PWD" "$MINDIE_WORK_DIR" "$TMPDIR" "$WRAPPER_TEST_VALUE"\n'
        "printf 'scratch' > worker-output\n"
        "printf 'worker diagnostic\\n' >&2\n"
    )
    if fail:
        command += "(exit 7)\n"
    command += "printf 'worker finished\\n'"
    script, primary = build_shm_wrapped_command(
        command, run_id=run_id, resolved_jobs=8,
        env_overrides=(("WRAPPER_TEST_VALUE", "value with spaces"),),
    )
    assert primary == f"/dev/shm/mindie-sim-{run_id}"
    syntax = run_owned(ProcessSpec(argv=(shell, "-n", "-c", script), deadline=Deadline.from_timeout(5)))
    assert syntax.exit_code == 0, syntax.stderr
    fallback = Path(f"/tmp/mindie-sim-{run_id}")
    try:
        result = run_owned(ProcessSpec(
            argv=(shell, "-c", script),
            deadline=Deadline.from_timeout(5),
            env_overrides=(("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"]),),
        ))
        assert result.exit_code == (7 if fail else 0), result.stderr
        expected_stdout = [str(fallback)] * 3 + ["value with spaces"]
        if not fail:
            expected_stdout.append("worker finished")
        assert result.stdout.decode().splitlines() == expected_stdout
        assert parse_shm_cleaned_sentinel(result.stderr.decode()) == (True, "worker diagnostic\n")
        assert not fallback.exists()
    finally:
        for workdir in (fallback, Path(primary)):
            if workdir.exists():
                shutil.rmtree(workdir)


@pytest.mark.tier0
def test_zero_raw_pull_guard() -> None:

    # Zero-Raw-Pull artifact path blocking.
    for bad in (
        "/data/PROF_0001/ascend_pytorch_profiler.db",
        "/data/trace_view.json",
        "/data/kernel_details.csv",
        "/data/op_summary_0.csv",
    ):
        with pytest.raises(ZeroRawPullError):
            validate_zero_raw_pull_transfer(bad)

    validate_zero_raw_pull_transfer("/data/summary.json", payload_bytes=4096)

    # Zero-Raw-Pull payload size & traceEvents guards.
    ok_summary = enforce_zero_raw_pull_guard(b'{"schema_version":"mindie-profile-summary/1"}')
    assert ok_summary == {"schema_version": "mindie-profile-summary/1"}
    with pytest.raises(ZeroRawPullError):
        enforce_zero_raw_pull_guard(b'{"traceEvents": []}')
    with pytest.raises(ZeroRawPullError):
        enforce_zero_raw_pull_guard(b"{" + b" " * 40_000 + b"}")


@pytest.mark.tier1
def test_execute_offloaded_local_sets_sim_zero_device_context(tmp_path: Path) -> None:
    policy_t0 = OffloadPolicy(tier=WorkloadTier.T0, command_domain="sim", command_name="catalog")
    dec_t0 = route_workload(policy_t0)
    out_json = tmp_path / "out.json"
    rec_local = execute_offloaded(
        policy_t0,
        dec_t0,
        [sys.executable, "-I", "-c", "import json, os; print(json.dumps({'zctx': os.environ.get('MINDIE_SIM_ZERO_DEVICE_CTX')}))"],
        stdout_json_path=out_json,
    )
    assert rec_local.outcome is OutcomeState.SUCCEEDED
    assert rec_local.exit_code == 0
    assert json.loads(out_json.read_text(encoding="utf-8")) == {"zctx": "1"}

@pytest.mark.tier1
def test_wheel_sync_all_three_modes_and_isolated_smoke(tmp_path: Path) -> None:
    src_root = tmp_path / "prof_repo"
    pkg = src_root / "mindie_agent"
    for rel in (
        "__init__.py",
        "contracts/__init__.py",
        "core/__init__.py",
        "profiler/__init__.py",
        "profiler/__main__.py",
        "profiler/bench/__init__.py",
        "profiler/bench/operators.py",
        "profiler/bench/observations.py",
        "profiler/memory/__init__.py",
        "profiler/memory/memory_profile.py",
        "profiler/abi/__init__.py",
        "profiler/abi/op_api_registry.py",
        "profiler/data/ascend_op_abi_registry.json",
        "profiler/csrc/shim.c",
    ):
        p = pkg / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('{"schema": "mindie-op-abi-registry/3"}\n' if rel.endswith(".json") else "VALUE = 1\n", encoding="utf-8")
    (src_root / "pyproject.toml").write_text(
        '[project]\nname = "mindie-agent"\ndependencies = []\n', encoding="utf-8"
    )
    # Put __pycache__ file to confirm it's excluded.
    (pkg / "__pycache__").mkdir()
    (pkg / "__pycache__" / "junk.pyc").write_bytes(b"\x00\x01")

    # Verify full recursive tarball preserves ALL subpackages & non-py assets (zero whitelist).
    tar_out = tmp_path / "full.tar.gz"
    tar_sha, packed = build_full_package_tarball(pkg, tar_out)
    assert len(tar_sha) == 64
    assert "mindie_agent/contracts/__init__.py" in packed
    assert "mindie_agent/profiler/bench/operators.py" in packed
    assert "mindie_agent/profiler/data/ascend_op_abi_registry.json" in packed
    assert "mindie_agent/profiler/csrc/shim.c" in packed
    assert not any("__pycache__" in item for item in packed)

    # Extract tarball and run REAL Tier-1 `python3 -I` smoke command with the bundled Sim engine blocked!
    extract_dir = tmp_path / "extracted"
    extract_dir.mkdir()
    with tarfile.open(tar_out, "r:gz") as tf:
        tf.extractall(extract_dir, filter="data")
    smoke_cmd = build_isolated_smoke_command(
        "mindie-profiler",
        python_bin=sys.executable,
        pythonpath=str(extract_dir),
    )
    # Execute via core.process.run_owned (using sh -c on POSIX) to confirm 0 ModuleNotFoundError.
    proc = run_owned(
        ProcessSpec(
            argv=("/bin/sh", "-c", smoke_cmd),
            deadline=Deadline.from_timeout(10.0),
        )
    )
    assert proc.exit_code == 0, proc.stderr.decode("utf-8", errors="replace")
    assert json.loads(proc.stdout.decode("utf-8"))["ok"] is True
    profiler_init = extract_dir / "mindie_agent" / "profiler" / "__init__.py"
    with profiler_init.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write("\nimport mindie_agent.sim\n")
    coupled = run_owned(ProcessSpec(
        argv=("/bin/sh", "-c", smoke_cmd),
        deadline=Deadline.from_timeout(10.0),
    ))
    assert coupled.exit_code == 1
    assert b"ModuleNotFoundError: Profiler requires mindie_agent.sim" in coupled.stderr

    # Verify build_pure_python_wheel creates valid PEP 427 wheel with all files.
    whl_path, whl_sha = build_pure_python_wheel("mindie-agent", "0.2.0", pkg, tmp_path / "wheels")
    assert whl_path.name == "mindie_agent-0.2.0-py3-none-any.whl"
    assert len(whl_sha) == 64
    with zipfile.ZipFile(whl_path, "r") as zf:
        names = set(zf.namelist())
        assert "mindie_agent/contracts/__init__.py" in names
        assert "mindie_agent/profiler/bench/operators.py" in names

    expected_digest = ex._compute_local_package_tree_digest("mindie-profiler", source_root=src_root)

    def probe(installed, *, pip):
        return RemoteExecResult(True, 0, json.dumps({
            "installed_ver": installed,
            "has_module": installed is not None,
            "has_pip": pip,
            "has_venv": True,
            "missing_runtime_deps": [],
            "python_version_info": [3, 12, 0],
        }), "")

    def smoke(digest=None):
        return RemoteExecResult(True, 0, json.dumps({
            "ok": True, "version": "0.2.0", "digest": digest,
        }), "")

    # Mode 1: already_compatible (0 pushes).
    pushes: list[str] = []

    def fake_push(host: str, local_p: Path, remote_p: str) -> ArtifactPushResult:
        pushes.append(remote_p)
        return ArtifactPushResult(local_p.name, remote_p, local_p.stat().st_size, "a" * 64, False, "rpc_bin")

    def compat_runner(host: str, cmd: str, cwd: str | None, timeout_s: float) -> RemoteExecResult:
        if "importlib.metadata.version" in cmd:
            return probe("0.2.0", pip=True)
        return smoke()

    r_compat = sync_remote_package(
        "mindie-profiler",
        ">=0.2.0,<1.0",
        target_host="asc-01",
        remote_runner=compat_runner,
        require_exact_digest=False,
        push_file_fn=fake_push,
    )
    assert r_compat.mode == "already_compatible"
    assert r_compat.import_smoke_passed is True
    assert pushes == []

    # Mode 2: wheel_installed (has_pip=True, not installed).
    def pip_runner(host: str, cmd: str, cwd: str | None, timeout_s: float) -> RemoteExecResult:
        if "importlib.metadata.version" in cmd:
            return probe(None, pip=True)
        if "pip install --no-deps --no-index" in cmd:
            return RemoteExecResult(True, 0, "Successfully installed", "")
        return smoke(expected_digest)

    r_whl = sync_remote_package(
        "mindie-profiler",
        ">=0.2.0,<1.0",
        target_host="asc-01",
        source_root=src_root,
        package_version="0.2.0",
        remote_runner=pip_runner,
        push_file_fn=fake_push,
    )
    assert r_whl.mode == "wheel_installed"
    assert r_whl.wheel_sha256 is not None and len(r_whl.wheel_sha256) == 64
    assert r_whl.remote_pythonpath is None
    assert len(pushes) == 1

    # Mode 3: source_tree_fallback (has_pip=False, closed container).
    def nopip_runner(host: str, cmd: str, cwd: str | None, timeout_s: float) -> RemoteExecResult:
        if "importlib.metadata.version" in cmd:
            return probe(None, pip=False)
        if "tar -xzf" in cmd:
            return RemoteExecResult(True, 0, f"/tmp/mindie-agent-cache/staged/mindie-profiler-0.2.0-{expected_digest[:12]}", "")
        return smoke(expected_digest)

    r_src = sync_remote_package(
        "mindie-profiler",
        ">=0.2.0,<1.0",
        target_host="asc-01",
        source_root=src_root,
        package_version="0.2.0",
        remote_runner=nopip_runner,
        push_file_fn=fake_push,
    )
    assert r_src.mode == "source_tree_fallback"
    assert r_src.remote_pythonpath == f"/tmp/mindie-agent-cache/staged/mindie-profiler-0.2.0-{expected_digest[:12]}"
    assert r_src.import_smoke_passed is True

    # Smoke failure raises WheelSyncError.
    def failing_smoke(host: str, cmd: str, cwd: str | None, timeout_s: float) -> RemoteExecResult:
        if "importlib.metadata.version" in cmd:
            return probe("0.2.0", pip=True)
        return RemoteExecResult(False, 1, "", 'ModuleNotFoundError: mindie_agent.profiler.bench')

    with pytest.raises(WheelSyncError):
        sync_remote_package(
            "mindie-profiler",
            ">=0.2.0,<1.0",
            target_host="asc-01",
            remote_runner=failing_smoke,
            require_exact_digest=False,
            push_file_fn=fake_push,
        )

    assert "torch" not in sys.modules
    assert "torch_npu" not in sys.modules


@pytest.mark.tier0
def test_check_profiler_sim_decoupled_requires() -> None:
    from mindie_agent.offload.router import _check_profiler_sim_decoupled

    assert _check_profiler_sim_decoupled(()) is True
    assert _check_profiler_sim_decoupled(("pyyaml>=6.0", "mindie-sim>=0.2; extra == 'dev'")) is True
    assert _check_profiler_sim_decoupled(("pyyaml>=6.0", "mindie_sim>=0.2")) is False
