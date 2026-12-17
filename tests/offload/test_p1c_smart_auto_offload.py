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
import shlex
from pathlib import Path

import pytest
from mindie_agent.core.io import sha256_file
from mindie_agent.core.outcome import ExitCode, OutcomeState
from mindie_agent.core.platform import (
    LocalRamCheckResult,
    PlatformKind,
    _read_linux_meminfo,
    _read_linux_swapinfo,
)
from mindie_agent.offload import executor as ex
from mindie_agent.offload.api import OffloadPolicy, WorkloadTier
from mindie_agent.offload.executor import (
    RemoteExecResult,
    WheelSyncError,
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
from tests.offload.test_executor_hardening import LocalStaging


def _make_sim_source_tree(root: Path) -> Path:
    pkg_dir = root / "mindie_agent" / "sim"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    for member in (pkg_dir.parent, pkg_dir.parent / "core", pkg_dir.parent / "contracts"):
        member.mkdir(exist_ok=True)
        (member / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "__main__.py").write_text(
        "import json, sys\n"
        "print(json.dumps({'python': sys.executable, 'entry_point': __file__, 'args': sys.argv[1:]}))\n",
        encoding="utf-8",
    )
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

    total_ram, available_ram = _read_linux_meminfo(meminfo)
    gib = 1024**3
    swap_used_pct = swap_used / swap_total * 100

    def ram_check(*, min_available_bytes: int) -> LocalRamCheckResult:
        assert min_available_bytes == int(3.5 * gib)
        assert available_ram >= min_available_bytes
        return LocalRamCheckResult(True, available_ram, min_available_bytes, total_ram, PlatformKind.LINUX)

    local_probe = LocalProbeSnapshot(
        cpu_count=10,
        total_ram_gib=total_ram / gib,
        available_ram_gib=available_ram / gib,
        c11_accel_available=True,
        c11_accel_active=True,
        swap_total_gib=swap_total / gib,
        swap_used_gib=swap_used / gib,
        swap_used_pct=swap_used_pct,
    )
    remote = RemoteHostCandidate("ascend-a2", "ascend-a2", cpu_cores=64, ram_gib=256.0, available_ram_gib=256.0, c11_accel_cached=True)
    p_local = OffloadPolicy(
        tier=WorkloadTier.T1,
        command_domain="sim",
        command_name="ceiling",
        target="local",
        work_units=2,
    )
    with pytest.raises(LocalRamCircuitBreakerError) as exc_info:
        route_workload(p_local, local_probe=local_probe, machines=(remote,), ram_checker=ram_check)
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
        command_domain="sim",
        command_name="ceiling",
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
        command_domain="sim",
        command_name="ceiling",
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
    assert "--force-local" in full_text

    # When resolve_heavy_guard_fast_flag sees an exposed analytical flag, it surfaces it cleanly.
    from mindie_agent.offload.router import resolve_heavy_guard_fast_flag

    assert resolve_heavy_guard_fast_flag("sim", "ceiling") is None
    assert resolve_heavy_guard_fast_flag("sim", "ceiling", supported_flags=("--analytical-only", "--force-local")) == "--analytical-only"

    # --force-local overrides the guard and clamps local workers safely.
    p_forced = OffloadPolicy(
        tier=WorkloadTier.T1,
        command_domain="sim",
        command_name="ceiling",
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
def test_digest_cached_sync_and_python_discovery(tmp_path: Path, local_staging: LocalStaging) -> None:
    src_root = _make_sim_source_tree(tmp_path / "repo")
    (src_root / "pyproject.toml").write_text(
        '[project]\nname = "mindie-agent"\ndependencies = []\n', encoding="utf-8"
    )
    local_digest = ex._compute_local_package_tree_digest("mindie-sim", source_root=src_root)
    cache_dir = tmp_path / "remote-stage"
    remote_python = local_staging.create_python("remote interpreter", with_pip=False)
    stage_path = local_staging.home / ".cache" / "mindie-agent" / "staged" / f"mindie-sim-0.2.0-{local_digest[:12]}"

    cand = RemoteHostCandidate(
        "ascend-a2", "ascend.example", cpu_cores=64, ram_gib=256.0,
        available_ram_gib=256.0, c11_accel_cached=True,
    )
    policy = OffloadPolicy(tier=WorkloadTier.T2, command_domain="sim", command_name="sweep", work_units=16)
    decision = route_workload(policy, machines=(cand,))
    command = (str(remote_python), "-m", "mindie_agent.sim", "sweep")

    def run_workload():
        return execute_offloaded(
            policy,
            decision,
            ("env", *command),
            remote_runner=local_staging.run,
            push_file_fn=local_staging.push,
            auto_sync_package=True,
            stage_cache_dir=cache_dir,
            package_source_root=src_root,
            require_json_summary=True,
        )

    first = run_workload()
    assert first.outcome is OutcomeState.SUCCEEDED, first.error_message
    assert first.wheel_sync is not None
    assert first.wheel_sync.mode == "source_tree_fallback"
    assert first.wheel_sync.remote_python_bin == str(remote_python)
    assert first.wheel_sync.remote_pythonpath == str(stage_path)
    archive, = local_staging.uploads
    assert sha256_file(archive) == first.wheel_sync.wheel_sha256
    entry_point = stage_path / "mindie_agent" / "sim" / "__main__.py"
    assert entry_point.read_bytes() == (src_root / "mindie_agent" / "sim" / "__main__.py").read_bytes()
    assert first.parsed_json == {
        "python": str(remote_python), "entry_point": str(entry_point), "args": ["sweep"],
    }
    assert first.shm_cleaned is True

    # A cached receipt runs fresh isolated smoke followed by the workload without another upload.
    commands_before = len(local_staging.commands)
    second = run_workload()
    assert second.outcome is OutcomeState.SUCCEEDED, second.error_message
    assert second.wheel_sync is not None and second.wheel_sync.elapsed_ms == 0
    assert second.parsed_json == first.parsed_json
    assert local_staging.uploads == [archive]
    smoke, dispatch = local_staging.commands[commands_before:]
    assert "importlib.import_module" in smoke and str(stage_path) in smoke
    assert shlex.join(command) in dispatch and str(stage_path) in dispatch
    assert shlex.join(("env", *command)) not in dispatch

    for pkg in ("mindie-sim", "mindie-profiler"):
        for loc, host in (("local", None), ("remote", "ascend-a2")):
            rem = missing_external_package_remediation(pkg, location=loc, target_host=host)
            assert "pip install mindie-sim" not in rem
            assert "pip install mindie-profiler" not in rem
            assert "mindie doctor" in rem
            assert "mindie update --repair" in rem


@pytest.mark.tier0
def test_sync_remote_package_auto_detects_py39_from_probe() -> None:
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
    assert exc_info.value.exit_code == ExitCode.PRECONDITION_DENIED
    assert "3.9.9" in str(exc_info.value)
    assert "mindie container bind ascend-a2" in str(exc_info.value)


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
