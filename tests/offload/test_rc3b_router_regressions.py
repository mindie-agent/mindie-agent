# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Targeted regression tests for RC3B-POLISH offload router RAM breaker & routing honesty (P1-7).

[Invariants]
- Tier-0 tests use explicit telemetry inputs and read the live Linux memory budget.
- Verifies local RAM circuit breaker enforcement on `force_local=True` T1 and tight-budget T1 auto,
  plus fail-closed rejection of conflicting remote+force_local flags and unreachable explicit targets.
[Timeouts & Locks] Bounded file reads and in-memory routing.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from mindie_agent.core import platform
from mindie_agent.core.outcome import ExitCode
from mindie_agent.core.platform import LocalRamCheckResult, PlatformKind
from mindie_agent.offload.api import OffloadDecision, OffloadPolicy, WorkloadTier
from mindie_agent.offload.router import (
    LocalProbeSnapshot,
    LocalRamCircuitBreakerError,
    OffloadRoutingError,
    RemoteHostCandidate,
    route_workload,
)
from mindie_agent.sim.runtime_advisor import evaluate_preflight_admission
from mindie_agent.sim.sweep.mapreduce import HostMemoryTelemetry

pytestmark = pytest.mark.tier0
GIB = 2**30


def test_linux_memory_budget_respects_cgroup_limits() -> None:
    if not sys.platform.startswith("linux"):
        return

    physical_total, _ = platform._read_linux_meminfo(Path("/proc/meminfo"))
    root = Path("/sys/fs/cgroup")
    memberships = Path("/proc/self/cgroup").read_text(encoding="utf-8").splitlines()
    scope = next((root / line[3:].lstrip("/") for line in memberships if line.startswith("0::")), None)
    limits = [physical_total]
    if scope is not None:
        for group in (scope, *scope.parents):
            if not group.is_relative_to(root):
                break
            counter = group / "memory.max"
            if counter.is_file():
                limit = counter.read_text(encoding="ascii").strip()
                if limit != "max":
                    limits.append(int(limit))

    total, available = platform._read_memory_bytes(PlatformKind.LINUX)
    assert total == min(limits)
    assert 0 <= available <= total


@pytest.mark.parametrize(("limit_gib", "available_gib"), ((3, 2), (6, 5)))
def test_measured_memory_headroom_bounds_offload_admission(
    tmp_path: Path, limit_gib: int, available_gib: int,
) -> None:
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        f"MemTotal: {limit_gib * GIB // 1024} kB\nMemAvailable: {available_gib * GIB // 1024} kB\n",
        encoding="ascii",
    )
    total_bytes, available_bytes = platform._read_linux_meminfo(meminfo)
    assert (total_bytes, available_bytes) == (limit_gib * GIB, available_gib * GIB)

    def check_ram(*, min_available_bytes: int) -> LocalRamCheckResult:
        return LocalRamCheckResult(
            available_bytes >= min_available_bytes, available_bytes, min_available_bytes,
            total_bytes, PlatformKind.LINUX,
        )

    probe = LocalProbeSnapshot(
        cpu_count=8, total_ram_gib=total_bytes / GIB, available_ram_gib=available_bytes / GIB,
        c11_accel_available=True, c11_accel_active=True,
    )
    policy = OffloadPolicy(
        tier=WorkloadTier.T2, command_domain="sim", command_name="deployment_sweep",
        force_local=True, requested_jobs=4, work_units=4,
    )
    if limit_gib == 3:
        with pytest.raises(LocalRamCircuitBreakerError) as error:
            route_workload(policy, local_probe=probe, machines=(), ram_checker=check_ram)
        assert error.value.available_gib == 2.0
        assert error.value.required_gib == 3.5
        telemetry = HostMemoryTelemetry(
            probe.total_ram_gib, probe.available_ram_gib, 0.0, 0.0, 0.0, "swap", "ok",
        )
        for command in ("solve", "matrix"):
            admission = evaluate_preflight_admission(
                command, candidate_count=1, safe_workers=1, c11_active=True,
                telemetry=telemetry, allow_slow_local=True, target="local",
            )
            assert not admission.ok
            assert admission.available_ram_gib == 2.0
    else:
        decision = route_workload(policy, local_probe=probe, machines=(), ram_checker=check_ram)
        assert decision.resolved_jobs == 2
        assert decision.ram_clamped


def _sample_hosts() -> tuple[RemoteHostCandidate, ...]:
    return (
        RemoteHostCandidate(
            host_id="linux-a",
            ssh_host="192.0.2.2",
            os_family="linux",
            reachable=True,
            cpu_cores=64,
            ram_gib=256.0, available_ram_gib=256.0,
            c11_accel_cached=True,
        ),
        RemoteHostCandidate(
            host_id="linux-down",
            ssh_host="192.0.2.3",
            os_family="linux",
            reachable=False,
            cpu_cores=64,
            ram_gib=256.0, available_ram_gib=256.0,
            c11_accel_cached=True,
        ),
    )


def test_p1_7_t1_force_local_applies_local_ram_circuit_breaker() -> None:
    """P1-7: T1 with force_local=True MUST run locally and apply the local RAM circuit breaker."""
    ram_calls = 0

    def _oom_ram(*, min_available_bytes: int = 0) -> LocalRamCheckResult:
        nonlocal ram_calls
        ram_calls += 1
        return LocalRamCheckResult(
            False,
            int(2.0 * 1024**3),
            min_available_bytes,
            8 * 1024**3,
            PlatformKind.LINUX,
        )

    probe = LocalProbeSnapshot(
        cpu_count=8,
        total_ram_gib=8.0,
        available_ram_gib=2.0,
        c11_accel_available=True,
        c11_accel_active=True,
    )
    policy = OffloadPolicy(
        tier=WorkloadTier.T1,
        command_domain="sim",
        command_name="screen",
        target="auto",
        force_local=True,
        work_units=2,
    )
    with pytest.raises(LocalRamCircuitBreakerError) as exc_info:
        route_workload(policy, local_probe=probe, machines=_sample_hosts(), ram_checker=_oom_ram)
    assert ram_calls == 1
    assert exc_info.value.recommended_target == "linux-a"


def _probe_darwin(
    *,
    pressure_level: int,
    swap_total_gib: int,
    swap_used_gib: float,
    available_gib: int = 8,
) -> LocalProbeSnapshot:
    return LocalProbeSnapshot(
        cpu_count=16,
        total_ram_gib=16,
        available_ram_gib=available_gib,
        c11_accel_available=True,
        c11_accel_active=True,
        swap_total_gib=swap_total_gib,
        swap_used_gib=swap_used_gib,
        swap_used_pct=swap_used_gib / 16 * 100,
        swap_metric_kind="darwin_dynamic_swap",
        vm_pressure_level=pressure_level,
    )


def _route_with_darwin_memory(
    policy: OffloadPolicy, probe: LocalProbeSnapshot, machines: tuple[RemoteHostCandidate, ...],
) -> OffloadDecision:
    def check_ram(*, min_available_bytes: int) -> LocalRamCheckResult:
        available_bytes = int(probe.available_ram_gib * GIB)
        return LocalRamCheckResult(
            available_bytes >= min_available_bytes, available_bytes, min_available_bytes,
            int(probe.total_ram_gib * GIB), PlatformKind.DARWIN,
            swap_metric_kind="darwin_dynamic_swap",
            swap_total_bytes=int(probe.swap_total_gib * GIB),
            swap_used_bytes=int(probe.swap_used_gib * GIB),
            swap_used_pct=probe.swap_used_pct,
            vm_pressure_level=probe.vm_pressure_level,
        )

    return route_workload(policy, local_probe=probe, machines=machines, ram_checker=check_ram)


def test_healthy_darwin_dynamic_swap_allows_force_local_and_auto() -> None:
    probe = _probe_darwin(pressure_level=1, swap_total_gib=4, swap_used_gib=3.29)

    force = OffloadPolicy(
        tier=WorkloadTier.T1, command_domain="workflow", command_name="model-ceiling", force_local=True,
    )
    decision = _route_with_darwin_memory(force, probe, ())
    assert decision.location == "local"
    assert decision.reasons == ("t1_force_local",)

    auto = OffloadPolicy(tier=WorkloadTier.T1, command_domain="sim", command_name="report")
    decision = _route_with_darwin_memory(auto, probe, _sample_hosts())
    assert decision.location == "local"
    assert decision.reasons == ("tier_t1_local_c11_ready",)


@pytest.mark.parametrize(
    ("pressure_level", "swap_total_gib", "swap_used_gib", "available_gib", "saturated", "message"),
    [
        pytest.param(
            2, 0, 0.0, 8, True,
            "Local RAM/swap circuit breaker tripped: Local macOS kernel memory pressure is WARN (level 2).",
            id="warn-without-swap",
        ),
        pytest.param(
            4, 4, 1.0, 8, True,
            "Local RAM/swap circuit breaker tripped: Local macOS kernel memory pressure is CRITICAL (level 4).",
            id="critical",
        ),
        pytest.param(
            1, 14, 13.5, 8, True,
            "Local RAM/swap circuit breaker tripped: Local macOS swap uses 84.4% of physical RAM (limit 80%).",
            id="swap-over-ram-limit",
        ),
        pytest.param(
            1, 4, 3.29, 2, False,
            "Local RAM circuit breaker tripped: available 2.00 GiB < required 3.50 GiB.",
            id="insufficient-available-ram",
        ),
    ],
)
def test_darwin_force_local_enforces_memory_safety(
    pressure_level: int,
    swap_total_gib: int,
    swap_used_gib: float,
    available_gib: int,
    saturated: bool,
    message: str,
) -> None:
    probe = _probe_darwin(
        pressure_level=pressure_level, swap_total_gib=swap_total_gib,
        swap_used_gib=swap_used_gib, available_gib=available_gib,
    )
    policy = OffloadPolicy(
        tier=WorkloadTier.T1, command_domain="workflow", command_name="model-ceiling", force_local=True,
    )

    with pytest.raises(LocalRamCircuitBreakerError) as exc:
        _route_with_darwin_memory(policy, probe, ())
    assert exc.value.error_code == "LOCAL_RAM_CIRCUIT_BREAKER"
    assert exc.value.metric_kind == "darwin_dynamic_swap"
    assert exc.value.swap_saturated is saturated
    assert str(exc.value) == message


def test_p1_7_t1_auto_respects_worker_ram_budget_even_above_8g_threshold() -> None:
    """P1-7: T1 auto MUST NOT bypass per_worker_ram_gib + reserve_ram_gib when > 8 GiB."""
    ram_calls = 0

    def _fail_ram(*, min_available_bytes: int = 0) -> LocalRamCheckResult:
        nonlocal ram_calls
        ram_calls += 1
        return LocalRamCheckResult(
            False,
            int(9.0 * 1024**3),
            min_available_bytes,
            16 * 1024**3,
            PlatformKind.LINUX,
        )

    probe = LocalProbeSnapshot(
        cpu_count=16,
        total_ram_gib=16.0,
        available_ram_gib=9.0,
        c11_accel_available=True,
        c11_accel_active=True,
    )
    policy = OffloadPolicy(
        tier=WorkloadTier.T1,
        command_domain="sim",
        command_name="screen",
        target="auto",
        work_units=2,
        per_worker_ram_gib=8.0,
        reserve_ram_gib=2.0,
    )
    # With an eligible remote host -> routes remote because local RAM (9G) < worker budget (10G)
    dec_remote = route_workload(policy, local_probe=probe, machines=_sample_hosts(), ram_checker=_fail_ram)
    assert dec_remote.location == "remote"
    assert dec_remote.target_host == "linux-a"
    assert "local_available_ram_below_worker_budget" in dec_remote.reasons

    # Without remote host -> trips local RAM circuit breaker rather than bypassing it!
    with pytest.raises(LocalRamCircuitBreakerError):
        route_workload(policy, local_probe=probe, machines=(), ram_checker=_fail_ram)
    assert ram_calls == 1


def test_p1_7_explicit_remote_target_guards_conflicts_and_unreachable_hosts() -> None:
    """P1-7: Reject conflicting --target <host> + --force-local, unreachable explicit hosts, and empty targets."""
    conflict_policy = OffloadPolicy(
        tier=WorkloadTier.T1,
        command_domain="sim",
        command_name="screen",
        target="linux-a",
        force_local=True,
        work_units=1,
    )
    with pytest.raises(OffloadRoutingError) as exc_conflict:
        route_workload(conflict_policy, machines=_sample_hosts())
    assert exc_conflict.value.error_code == "CONFLICTING_TARGET_FLAGS"
    assert exc_conflict.value.exit_code is ExitCode.USAGE_ERROR

    down_policy = OffloadPolicy(
        tier=WorkloadTier.T1,
        command_domain="sim",
        command_name="screen",
        target="linux-down",
        work_units=1,
    )
    with pytest.raises(OffloadRoutingError) as exc_down:
        route_workload(down_policy, machines=_sample_hosts())
    assert exc_down.value.error_code == "TARGET_HOST_UNREACHABLE"

    blank_policy = OffloadPolicy(
        tier=WorkloadTier.T1,
        command_domain="sim",
        command_name="screen",
        target="   ",
        work_units=1,
    )
    with pytest.raises(OffloadRoutingError) as exc_blank:
        route_workload(blank_policy, machines=_sample_hosts())
    assert exc_blank.value.error_code == "INVALID_TARGET"
