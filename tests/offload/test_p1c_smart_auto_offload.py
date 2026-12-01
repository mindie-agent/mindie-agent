# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave P1C Track 4 regression tests for 5-layer auto-offload, swap breaker, live sync & RT-LIVE-010/011."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from mindie_agent.core.outcome import ExitCode, OutcomeState
from mindie_agent.core.platform import (
    LocalRamCheckResult,
    LocalSwapUsage,
    PlatformKind,
    _read_linux_swapinfo,
    check_local_ram_circuit_breaker,
)
from mindie_agent.offload import executor as ex
from mindie_agent.offload.api import OffloadPolicy, WorkloadTier
from mindie_agent.offload.executor import (
    RemoteExecResult,
    WheelSyncError,
    discover_remote_python,
    execute_offloaded,
    missing_external_package_remediation,
    sync_remote_package,
)
from mindie_agent.offload.router import (
    LocalProbeSnapshot,
    LocalRamCircuitBreakerError,
    OffloadRoutingError,
    RemoteHostCandidate,
    parse_lease_receipt,
    route_workload,
    select_cpu_offload_host,
)
from mindie_agent.remote.artifact_stream import ArtifactPushResult


def _make_fake_sim_tree(root: Path) -> Path:
    pkg_dir = root / "mindie_agent" / "sim"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    for member in (pkg_dir.parent, pkg_dir.parent / "core", pkg_dir.parent / "contracts"):
        member.mkdir(exist_ok=True)
        (member / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "__main__.py").write_text("", encoding="utf-8")
    (pkg_dir / "__init__.py").write_text("VALUE = 1\n", encoding="utf-8")
    (pkg_dir / "api.py").write_text("API = True\n", encoding="utf-8")
    (pkg_dir / "runtime_advisor.py").write_text("ADVISOR = True\n", encoding="utf-8")
    return root


@pytest.mark.tier0
def test_swap_saturation_reader_and_ram_circuit_breaker(tmp_path: Path) -> None:
    """Cross-OS Linux /proc/meminfo swap reader & >=80% swap circuit breaker trip."""
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        "MemTotal:       16777216 kB\n"
        "MemAvailable:    8388608 kB\n"
        "SwapTotal:      16777216 kB\n"
        "SwapFree:        1677721 kB\n",
        encoding="utf-8",
    )
    swap_total, swap_used, swap_free = _read_linux_swapinfo(meminfo)
    assert swap_total == 16777216 * 1024
    assert swap_free == 1677721 * 1024
    assert (swap_used / swap_total) * 100.0 == pytest.approx(90.0, abs=0.2)

    # Even when available RAM is healthy (8 GiB >= 3.5 GiB), swap >= 80% MUST trip the breaker!
    with (
        patch(
            "mindie_agent.core.platform._read_memory_bytes",
            return_value=(16 * 1024**3, 8 * 1024**3),
        ),
        patch(
            "mindie_agent.core.platform.read_local_swap_usage",
            return_value=LocalSwapUsage(
                total_bytes=16 * 1024**3,
                used_bytes=int(14.5 * 1024**3),
                free_bytes=int(1.5 * 1024**3),
                used_pct=90.625,
                platform=PlatformKind.DARWIN,
            ),
        ),
    ):
        res = check_local_ram_circuit_breaker(min_available_bytes=int(3.5 * 1024**3))
    assert res.ok is False
    assert res.swap_saturated is True
    assert res.swap_used_pct >= 80.0

    # Local routing on a swap-saturated machine MUST raise LocalRamCircuitBreakerError recommending --target.
    mac_swapping = LocalProbeSnapshot(
        cpu_count=10,
        total_ram_gib=16.0,
        available_ram_gib=6.0,
        c11_accel_available=True,
        c11_accel_active=True,
        swap_total_gib=16.0,
        swap_used_gib=14.5,
        swap_used_pct=90.6,
    )
    remote = RemoteHostCandidate("ascend-a2", "ascend-a2", cpu_cores=64, ram_gib=256.0, available_ram_gib=256.0, c11_accel_cached=True)
    p_local = OffloadPolicy(
        tier=WorkloadTier.T1,
        command_domain="workflow",
        command_name="model-advisor",
        target="local",
        work_units=2,
    )
    with pytest.raises(LocalRamCircuitBreakerError) as exc_info:
        route_workload(p_local, local_probe=mac_swapping, machines=(remote,))
    assert "swap" in str(exc_info.value).lower()
    assert "ascend-a2" in str(exc_info.value)


@pytest.mark.tier0
def test_tier_a_and_tier_b_relative_selection_and_remote_first_notice() -> None:
    """Tier A (>=32C/64G) beats Tier B (relative >=2x cores or >=1.5x RAM); weak hosts rejected."""
    small_local = LocalProbeSnapshot(
        cpu_count=10,
        total_ram_gib=16.0,
        available_ram_gib=10.0,
        c11_accel_available=True,
        c11_accel_active=True,
    )
    weak = RemoteHostCandidate("tiny-vm", "tiny-vm", cpu_cores=4, ram_gib=8.0, available_ram_gib=8.0, c11_accel_cached=True)
    tier_b = RemoteHostCandidate("wsl-4090", "wsl-4090", cpu_cores=32, ram_gib=31.0, available_ram_gib=31.0, c11_accel_cached=True)
    tier_a = RemoteHostCandidate("ascend-a2", "ascend-a2", cpu_cores=64, ram_gib=256.0, available_ram_gib=256.0, c11_accel_cached=True)

    # Weak host never qualifies.
    picked_none, warns_none = select_cpu_offload_host(
        (weak,), local_cores=small_local.cpu_count, local_ram_gib=small_local.total_ram_gib
    )
    assert picked_none is None
    assert warns_none == ()

    # Tier B relative selection picks 32C/31G over 10C/16G local!
    picked_b, warns_b = select_cpu_offload_host(
        (weak, tier_b), local_cores=small_local.cpu_count, local_ram_gib=small_local.total_ram_gib
    )
    assert picked_b is not None and picked_b.host_id == "wsl-4090"
    assert any("tier_b" in w for w in warns_b)

    # Tier A beats Tier B.
    picked_a, warns_a = select_cpu_offload_host(
        (tier_b, tier_a), local_cores=small_local.cpu_count, local_ram_gib=small_local.total_ram_gib
    )
    assert picked_a is not None and picked_a.host_id == "ascend-a2"
    assert warns_a == ()

    # Remote-first auto-offload for heavy workflow job -> CPU-only (0 NPU lease) + exact 1-line notice.
    p_wf = OffloadPolicy(
        tier=WorkloadTier.T1,
        command_domain="workflow",
        command_name="model-ceiling",
        target="auto",
        work_units=4,
    )
    dec = route_workload(p_wf, local_probe=small_local, machines=(tier_b,))
    assert dec.location == "remote"
    assert dec.target_host == "wsl-4090"
    assert dec.lease_injection is None
    assert dec.notice == "Auto-offloaded to wsl-4090 (32C/31G, CPU-only); pass --target local to run locally"


@pytest.mark.tier0
def test_heavy_local_workload_guard_and_force_local_override() -> None:
    """No-remote heavy multi-cell job on <=16G / <=10C machine trips exit 2 guard with 3 options."""
    small_mac = LocalProbeSnapshot(
        cpu_count=10,
        total_ram_gib=16.0,
        available_ram_gib=10.0,
        c11_accel_available=True,
        c11_accel_active=True,
    )
    p_ceil = OffloadPolicy(
        tier=WorkloadTier.T1,
        command_domain="workflow",
        command_name="model-ceiling",
        target="auto",
        work_units=6,
    )
    with pytest.raises(OffloadRoutingError) as exc_info:
        route_workload(p_ceil, local_probe=small_mac, machines=())
    err = exc_info.value
    assert err.exit_code == ExitCode.USAGE_ERROR
    assert err.error_code == "HEAVY_LOCAL_WORKLOAD_GUARD"
    full_text = f"{err} {err.remediation or ''}"
    assert "mindie host add" in full_text
    assert "--analytical-only" in full_text
    assert "--force-local" in full_text

    # --force-local overrides the guard and clamps local workers safely.
    p_forced = OffloadPolicy(
        tier=WorkloadTier.T1,
        command_domain="workflow",
        command_name="model-ceiling",
        target="auto",
        force_local=True,
        work_units=6,
    )
    def ram_checker(*, min_available_bytes: int) -> LocalRamCheckResult:
        return LocalRamCheckResult(
            ok=True,
            available_bytes=10 * 1024**3,
            required_min_bytes=min_available_bytes,
            total_bytes=16 * 1024**3,
            platform=PlatformKind.DARWIN,
        )

    dec_forced = route_workload(p_forced, local_probe=small_mac, machines=(), ram_checker=ram_checker)
    assert dec_forced.location == "local"
    assert dec_forced.resolved_jobs >= 1


@pytest.mark.tier1
def test_digest_cached_sync_and_python_discovery(tmp_path: Path) -> None:
    """RT-LIVE-010: remote Python >= 3.11 discovery, REMOTE_PYTHON_TOO_OLD, digest cache, and unified remediation."""
    src_root = _make_fake_sim_tree(tmp_path / "repo")
    (src_root / "pyproject.toml").write_text(
        '[project]\nname = "mindie-agent"\ndependencies = []\n', encoding="utf-8"
    )
    local_digest = ex._compute_local_package_tree_digest("mindie-sim", source_root=src_root)
    stage_path = f"/var/tmp/mindie-agent/staged/mindie-sim-0.2.0-{local_digest[:12]}"
    cache_dir = tmp_path / "remote-stage"

    # 1. Remote host with ONLY Python 3.9.9 (live openEuler Ascend A2!) -> crystal-clear REMOTE_PYTHON_TOO_OLD.
    def py39_only_runner(host: str, cmd: str, cwd: str | None, timeout_s: float) -> RemoteExecResult:
        if "MINDIE_PY_PROBE" in cmd:
            return RemoteExecResult(True, 0, "MINDIE_PY_PROBE|OLD|/usr/bin/python3|3.9.9\n", "")
        return RemoteExecResult(False, 1, "", "unexpected call")

    with pytest.raises(WheelSyncError) as py39_exc:
        discover_remote_python("ascend-a2-live", remote_runner=py39_only_runner)
    assert py39_exc.value.error_code == "REMOTE_PYTHON_TOO_OLD"
    assert py39_exc.value.exit_code == ExitCode.PRECONDITION_DENIED
    assert "3.9.9" in str(py39_exc.value)
    assert "mindie container bind ascend-a2-live" in str(py39_exc.value)

    # 2. Remote host where /usr/bin/python3 is 3.9.9 but uv/python3.12 exists -> discovers 3.12,
    #    rewrites argv[0], stages once, and hits digest cache in 0 ms on 2nd call!
    commands_seen: list[str] = []
    pushes: list[str] = []
    remote_python = "/opt/python/3.12.7/bin/python3"

    def py312_stage_runner(host: str, cmd: str, cwd: str | None, timeout_s: float) -> RemoteExecResult:
        commands_seen.append(cmd)
        if "MINDIE_PY_PROBE" in cmd:
            return RemoteExecResult(
                True, 0, f"MINDIE_PY_PROBE|FOUND|{remote_python}|3.12.7\n", ""
            )
        if "importlib.metadata.version" in cmd:
            return RemoteExecResult(
                True,
                0,
                json.dumps(
                    {
                        "installed_ver": None,
                        "has_module": False,
                        "has_pip": False,
                        "has_venv": False,
                        "missing_runtime_deps": [],
                        "wheel_cache_dir": "/var/tmp/mindie-agent/wheels",
                        "python_version": "3.12.7",
                        "python_version_info": [3, 12, 7],
                    }
                ),
                "",
            )
        if "tar -xzf" in cmd:
            return RemoteExecResult(True, 0, stage_path, "")
        if "importlib.import_module" in cmd:
            return RemoteExecResult(True, 0, json.dumps({"ok": True, "digest": local_digest}), "")
        return RemoteExecResult(True, 0, '{"status":"ok"}', "\n__MINDIE_SHM_CLEANED__=1\n")

    def fake_push(host: str, local_p: Path, remote_p: str) -> ArtifactPushResult:
        pushes.append(remote_p)
        return ArtifactPushResult(local_p.name, remote_p, local_p.stat().st_size, "b" * 64, False, "rpc_bin")

    cand = RemoteHostCandidate("ascend-a2", "ascend-a2", cpu_cores=64, ram_gib=256.0, available_ram_gib=256.0, c11_accel_cached=True)
    policy = OffloadPolicy(tier=WorkloadTier.T2, command_domain="sim", command_name="sweep", work_units=16)
    dec = route_workload(policy, machines=(cand,), run_id="rt010")

    r1 = execute_offloaded(
        policy,
        dec,
        ["python3", "-m", 'mindie_agent.sim', "sweep"],
        remote_runner=py312_stage_runner,
        push_file_fn=fake_push,
        auto_sync_package=True,
        stage_cache_dir=cache_dir,
        package_source_root=src_root,
    )
    assert r1.outcome is OutcomeState.SUCCEEDED
    assert r1.wheel_sync is not None
    assert r1.wheel_sync.mode == "source_tree_fallback"
    assert r1.wheel_sync.remote_python_bin == remote_python
    assert len(pushes) == 1
    assert remote_python in commands_seen[-1]
    assert stage_path in commands_seen[-1]

    # Repeat invocation hits disk digest cache with 0 pushes and a fresh isolated smoke!
    commands_before = len(commands_seen)
    r2 = execute_offloaded(
        policy,
        dec,
        ["python3", "-m", 'mindie_agent.sim', "sweep"],
        remote_runner=py312_stage_runner,
        push_file_fn=fake_push,
        auto_sync_package=True,
        stage_cache_dir=cache_dir,
        package_source_root=src_root,
    )
    assert r2.outcome is OutcomeState.SUCCEEDED
    assert r2.wheel_sync is not None and r2.wheel_sync.elapsed_ms == 0
    assert len(pushes) == 1
    assert len(commands_seen) == commands_before + 2  # Isolated smoke followed by the workload.

    # 3. Unified mindie-agent remediation text (zero stale `pip install mindie-sim` / `mindie-profiler`).
    for pkg in ("mindie-sim", "mindie-profiler"):
        for loc, host in (("local", None), ("remote", "ascend-a2")):
            rem = missing_external_package_remediation(pkg, location=loc, target_host=host)
            assert "pip install mindie-sim" not in rem
            assert "pip install mindie-profiler" not in rem
            assert "mindie doctor" in rem
            assert "mindie update --repair" in rem


@pytest.mark.tier0
def test_sync_remote_package_auto_detects_py39_from_probe(tmp_path: Path) -> None:
    """When _probe_remote_package reports Python 3.9.9, sync_remote_package fails with REMOTE_PYTHON_TOO_OLD."""
    def py39_probe_runner(host: str, cmd: str, cwd: str | None, timeout_s: float) -> RemoteExecResult:
        if "MINDIE_PY_PROBE" in cmd:
            return RemoteExecResult(True, 0, "MINDIE_PY_PROBE|OLD|/usr/bin/python3|3.9.9\n", "")
        if "importlib.metadata.version" in cmd:
            return RemoteExecResult(
                True,
                0,
                json.dumps(
                    {
                        "installed_ver": None,
                        "has_module": False,
                        "has_pip": True,
                        "has_venv": True,
                        "missing_runtime_deps": [],
                        "python_version": "3.9.9",
                        "python_version_info": [3, 9, 9],
                    }
                ),
                "",
            )
        return RemoteExecResult(False, 1, "", "unexpected")

    with pytest.raises(WheelSyncError) as exc_info:
        sync_remote_package(
            "mindie-profiler",
            ">=0.2.0",
            target_host="ascend-a2",
            remote_runner=py39_probe_runner,
        )
    assert exc_info.value.error_code == "REMOTE_PYTHON_TOO_OLD"


@pytest.mark.tier0
def test_parse_lease_receipt_unwraps_mindie_result_and_nested_receipt() -> None:
    """Direct stdout piping from `mindie lease acquire <alias> --count 1 --json` works seamlessly."""
    wrapped_stdout = {
        "schema": "mindie.result/1",
        "outcome": "succeeded",
        "is_error": False,
        "exit_code": 0,
        "payload": {
            "ok": True,
            "command": "lease acquire",
            "receipt": {
                "schema_version": "mindie-lease-receipt/1",
                "lease_id": "lease-pipe-01",
                "state": "active",
                "fence_token": 7,
                "coordination_epoch": "ep-pipe",
                "host_alias": "ascend-a2",
                "host": "192.0.2.11",
                "allowed_phy_ids": [0, 1],
                "ascend_rt_visible_devices": "0,1",
                "expires_at": "2099-01-01T00:00:00Z",
            },
        },
    }
    inj = parse_lease_receipt(wrapped_stdout)
    assert inj.lease_id == "lease-pipe-01"
    assert inj.host == "ascend-a2"
    assert inj.allowed_phy_ids == (0, 1)

    # Error envelope MUST fail closed.
    err_env = {
        "schema": "mindie.result/1",
        "outcome": "failed",
        "is_error": True,
        "error_code": "NO_FREE_CARDS",
        "message": "All 8 cards busy",
        "payload": None,
    }
    with pytest.raises(OffloadRoutingError, match="NO_FREE_CARDS"):
        parse_lease_receipt(err_env)

    # Invalid receipt repair example must cite real CLI flags (no nonexistent --host/--out).
    with pytest.raises(OffloadRoutingError) as bad_exc:
        parse_lease_receipt({"schema_version": "wrong"})
    assert bad_exc.value.input_repair
    assert "--host" not in (bad_exc.value.input_repair[0].example or "")
    assert "--out" not in (bad_exc.value.input_repair[0].example or "")
