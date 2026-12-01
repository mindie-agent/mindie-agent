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
- Pure Tier-0 isolated unit tests; zero SSH, zero network, zero writes outside tmp.
- Verifies local RAM circuit breaker enforcement on `force_local=True` T1 and tight-budget T1 auto,
  plus fail-closed rejection of conflicting remote+force_local flags and unreachable explicit targets.
[Timeouts & Locks] Instant in-memory routing (<1s).
[Side-Effect Policy] Read-only.
"""

from __future__ import annotations

import pytest
from mindie_agent.core.outcome import ExitCode
from mindie_agent.core.platform import LocalRamCheckResult, PlatformKind
from mindie_agent.offload.api import OffloadPolicy, WorkloadTier
from mindie_agent.offload.router import (
    LocalProbeSnapshot,
    LocalRamCircuitBreakerError,
    OffloadRoutingError,
    RemoteHostCandidate,
    route_workload,
)

pytestmark = pytest.mark.tier0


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
