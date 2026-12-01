# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Targeted hardening tests for Codex task-3653 P1-8 & P2-5 (probe freshness, RAM gating, diagnostics, Win32 commit telemetry, guard flags).

[Invariants]
- Pure Tier-0/1 isolated tests; zero live SSH, zero network, zero writes outside tmp_path.
- Verifies failed probes clear stale capacity, observed available RAM gates eligibility with total RAM tie-break,
  registry/persistence failures surface explicitly, Win32 commit-charge is never mislabeled as swap,
  and HEAVY_LOCAL_WORKLOAD_GUARD only suggests flags exposed by the real CLI command contract.
[Timeouts & Locks] In-memory / tmp_path only (<2s).
[Side-Effect Policy] Writes only under pytest tmp_path.
"""

from __future__ import annotations

import ctypes
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from mindie_agent.coord.api import (
    FleetProbeSnapshot,
    HardwareSummary,
    HostProbeResult,
    MachineRecord,
)
from mindie_agent.coord.fleet_probe import (
    persist_probe_metadata_to_machines,
    probe_hosts,
    read_probe_cache_entries,
)
from mindie_agent.coord.machines import load_machines, upsert_machine
from mindie_agent.core.observability import trace_operation
from mindie_agent.core.platform import (
    LocalRamCheckResult,
    LocalSwapUsage,
    PlatformKind,
    check_local_ram_circuit_breaker,
    read_local_swap_usage,
)
from mindie_agent.offload.api import OffloadPolicy, WorkloadTier
from mindie_agent.offload.router import (
    LocalProbeSnapshot,
    LocalRamCircuitBreakerError,
    OffloadRoutingError,
    RemoteHostCandidate,
    machines_to_candidates,
    resolve_heavy_guard_fast_flag,
    route_workload,
    select_cpu_offload_host,
)
from mindie_agent.sim.cli.matrix import build_matrix_parser
from mindie_agent.sim.cli.parser import build_parser
from mindie_agent.workflows import cli as workflows_cli


def _make_healthy_machine(
    alias: str,
    ssh_host: str,
    *,
    cpu_cores: int = 64,
    memory_total_mb: int = 256 * 1024,
    memory_avail_mb: int | None = 192 * 1024,
    tags: tuple[str, ...] = ("os:linux", "c11_cached"),
) -> MachineRecord:
    return MachineRecord(
        alias=alias,
        ssh_host=ssh_host,
        hardware=HardwareSummary(
            machine_type="A2",
            soc_name="910B4",
            npu_count=8,
            die_count=8,
            hbm_per_die_mb=65536,
            cpu_cores=cpu_cores,
            memory_total_mb=memory_total_mb,
            memory_avail_mb=memory_avail_mb,
        ),
        tags=tags,
    )


@pytest.mark.tier1
def test_p1_8_failed_probe_marks_host_ineligible_and_recovery_restores_it(tmp_path: Path) -> None:
    """P1-8: Failed probes persist unreachable state + clear stale available RAM; recovery restores eligibility."""
    mpath = tmp_path / "machines.json"
    cache_path = tmp_path / "state" / "probe_cache.json"
    rec = _make_healthy_machine("asc-a2", "192.0.2.9", cpu_cores=96, memory_total_mb=512 * 1024, memory_avail_mb=400 * 1024)
    upsert_machine(rec, path=mpath)

    reg_before = load_machines(path=mpath)
    cands_before = machines_to_candidates(reg_before)
    assert len(cands_before) == 1
    assert cands_before[0].reachable is True
    assert cands_before[0].available_ram_gib is None

    # Probe fails with SSH timeout -> must persist unreachable and clear stale memory_avail_mb!
    def _failing_runner(machine: MachineRecord, script: str, timeout_s: float, cancel_tok: object) -> tuple[int, str, str]:
        del machine, script, timeout_s, cancel_tok
        return (255, "", "ssh: connect to host 192.0.2.9 port 22: Connection refused")

    snap_fail = probe_hosts(
        ["asc-a2"],
        registry=reg_before,
        runner=_failing_runner,
        refresh=True,
        cache_path=cache_path,
        now_fn=lambda: 1000.0,
    )
    assert snap_fail.hosts[0].reachable is False

    reg_after_fail = load_machines(path=mpath)
    persisted = reg_after_fail.get("asc-a2")
    assert persisted is not None
    assert "unreachable" in persisted.tags
    assert dict(persisted.extra_fields).get("reachable") is False
    assert dict(persisted.extra_fields).get("probe_error_code") == "probe_ssh_failed"
    assert persisted.hardware is not None
    assert persisted.hardware.memory_avail_mb is None

    # Router MUST treat the failed host as INELIGIBLE for both auto and explicit routing.
    cands_after_fail = machines_to_candidates(reg_after_fail)
    assert cands_after_fail[0].reachable is False
    picked, _ = select_cpu_offload_host(cands_after_fail)
    assert picked is None

    p_auto = OffloadPolicy(tier=WorkloadTier.T2, command_domain="sim", command_name="sweep", work_units=16)
    big_local = LocalProbeSnapshot(32, 64.0, 48.0, True, True)
    with pytest.raises(OffloadRoutingError) as auto_exc:
        route_workload(p_auto, local_probe=big_local, machines=reg_after_fail)
    assert auto_exc.value.error_code == "T2_NO_REMOTE_HOST"

    p_explicit = OffloadPolicy(tier=WorkloadTier.T1, command_domain="sim", command_name="solve", target="asc-a2", work_units=4)
    with pytest.raises(OffloadRoutingError) as exp_exc:
        route_workload(p_explicit, local_probe=big_local, machines=reg_after_fail)
    assert exp_exc.value.error_code == "TARGET_HOST_UNREACHABLE"

    # Recovery probe restores reachable=True, strips "unreachable" tag, and records fresh memory_avail_mb.
    ok_output = (
        "===NPU_SMI===\nnpu-smi missing\n===NPU_SMI_RC===127\n"
        "===SYS===\n96\n0.50 0.40 0.30 1/100 10\n"
        "MemTotal: 536870912 kB\nMemAvailable: 134217728 kB\n"
    )
    recovered = probe_hosts(
        ["asc-a2"],
        registry=reg_after_fail,
        runner=lambda *_a: (0, ok_output, ""),
        refresh=True,
        cache_path=cache_path,
        now_fn=lambda: 1100.0,
    )
    reg_recovered = load_machines(path=mpath)
    rec_ok = reg_recovered.get("asc-a2")
    assert rec_ok is not None
    assert "unreachable" not in rec_ok.tags
    assert dict(rec_ok.extra_fields).get("reachable") is True
    assert rec_ok.hardware is not None
    assert rec_ok.hardware.memory_avail_mb == 134217728 // 1024

    dec_ok = route_workload(
        p_auto, local_probe=big_local, machines=reg_recovered, probe_snapshot=recovered, now=1100.0,
    )
    assert dec_ok.location == "remote"
    assert dec_ok.target_host == "asc-a2"


@pytest.mark.tier0
def test_p1_8_observed_available_ram_gates_eligibility_and_total_ram_breaks_ties() -> None:
    """P1-8: Observed available RAM gates all tiers; huge total RAM cannot rescue low available RAM."""
    huge_low_avail = RemoteHostCandidate(
        host_id="huge-pressured",
        ssh_host="192.0.2.1",
        cpu_cores=192,
        ram_gib=1536.0,
        available_ram_gib=3.5,
        c11_accel_cached=True,
    )
    # 1. Alone: huge total RAM + 192 cores MUST still be excluded when available RAM < floor!
    picked_none, _ = select_cpu_offload_host((huge_low_avail,), local_cores=8, local_ram_gib=16.0)
    assert picked_none is None

    # 2. Moderate available RAM (< 64G) loses Tier A to smaller-total host with >= 64G available!
    huge_24g_avail = RemoteHostCandidate(
        host_id="huge-24g",
        ssh_host="192.0.2.2",
        cpu_cores=128,
        ram_gib=1024.0,
        available_ram_gib=24.0,
        c11_accel_cached=True,
    )
    mid_96g_avail = RemoteHostCandidate(
        host_id="mid-96g",
        ssh_host="192.0.2.3",
        cpu_cores=64,
        ram_gib=128.0,
        available_ram_gib=96.0,
        c11_accel_cached=True,
    )
    picked_tier_a, notes_a = select_cpu_offload_host((huge_24g_avail, mid_96g_avail))
    assert picked_tier_a is not None
    assert picked_tier_a.host_id == "mid-96g"
    assert notes_a == ()

    # 3. Equal observed available RAM + cores -> total RAM breaks ties cleanly!
    tie_small_total = RemoteHostCandidate(
        host_id="a-small-total",
        ssh_host="192.0.2.4",
        cpu_cores=64,
        ram_gib=256.0,
        available_ram_gib=128.0,
        c11_accel_cached=True,
    )
    tie_big_total = RemoteHostCandidate(
        host_id="z-big-total",
        ssh_host="192.0.2.5",
        cpu_cores=64,
        ram_gib=512.0,
        available_ram_gib=128.0,
        c11_accel_cached=True,
    )
    picked_tie, _ = select_cpu_offload_host((tie_small_total, tie_big_total))
    assert picked_tie is not None
    assert picked_tie.host_id == "z-big-total"

    # 4. Probe snapshot overlay on explicit machines immediately disqualifies failed or low-avail hosts.
    rec_stale = _make_healthy_machine("stale-ok", "192.0.2.6", cpu_cores=64, memory_total_mb=512 * 1024, memory_avail_mb=400 * 1024)
    snap_low_ram = FleetProbeSnapshot(
        probed_at="2026-11-30T05:00:00Z",
        from_cache=False,
        cache_age_s=0.0,
        deadline_exceeded=False,
        hosts=(
            HostProbeResult(
                alias="stale-ok",
                canonical_host_id=rec_stale.canonical_host_id,
                reachable=True,
                probed_at="2026-11-30T05:00:00Z",
                latency_ms=15,
                hardware=HardwareSummary(
                    machine_type="A2",
                    soc_name="910B4",
                    npu_count=8,
                    die_count=8,
                    hbm_per_die_mb=65536,
                    cpu_cores=64,
                    memory_total_mb=512 * 1024,
                    memory_avail_mb=2 * 1024,  # Only 2 GiB free!
                ),
            ),
        ),
    )
    overlaid = machines_to_candidates((rec_stale,), probe_snapshot=snap_low_ram)
    assert overlaid[0].available_ram_gib == pytest.approx(2.0)
    assert select_cpu_offload_host(overlaid)[0] is None


@pytest.mark.tier1
def test_p1_8_registry_and_persistence_failures_surface_in_routing_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-8: Corrupt machines.json, persist errors, and probe cache errors surface explicitly (never silent)."""
    cfg_home = tmp_path / "cfg"
    data_home = tmp_path / "data"
    cfg_home.mkdir(parents=True)
    data_home.mkdir(parents=True)
    monkeypatch.setenv("MINDIE_CONFIG_HOME", str(cfg_home))
    monkeypatch.setenv("MINDIE_DATA_HOME", str(data_home))
    # 1. Corrupt machines.json surfaces in OffloadDecision.warnings AND T2_NO_REMOTE_HOST error message.
    (cfg_home / "machines.json").write_text("{corrupt json", encoding="utf-8")
    healthy_local = LocalProbeSnapshot(16, 64.0, 48.0, True, True)
    p_t1_local = OffloadPolicy(tier=WorkloadTier.T1, command_domain="sim", command_name="report", work_units=1)
    with trace_operation("test.p1_8.corrupt_machines") as collector:
        dec_local = route_workload(p_t1_local, local_probe=healthy_local)
    assert dec_local.location == "local"
    assert dec_local.severity == "warn"
    assert any("machines_registry_load_failed" in w for w in dec_local.warnings)
    assert any(code == "offload_machines_registry_load_failed" for code, _ in collector.degraded_reasons)

    p_t2 = OffloadPolicy(tier=WorkloadTier.T2, command_domain="sim", command_name="sweep", work_units=16)
    with pytest.raises(OffloadRoutingError) as t2_exc:
        route_workload(p_t2, local_probe=healthy_local)
    assert t2_exc.value.error_code == "T2_NO_REMOTE_HOST"
    assert "machines_registry_load_failed" in str(t2_exc.value)

    # 2. Failed persist_probe_metadata_to_machines still overlays failed probe from probe_cache.json
    #    AND surfaces probe_machines_persist_failed in routing diagnostics!
    mpath = cfg_home / "machines.json"
    mpath.unlink()
    rec = _make_healthy_machine("box-a", "192.0.2.16", cpu_cores=64, memory_total_mb=256 * 1024, memory_avail_mb=200 * 1024)
    upsert_machine(rec, path=mpath)
    reg = load_machines(path=mpath)
    cache_path = data_home / "state" / "probe_cache.json"

    registry_lock = mpath.with_suffix(".json.lock")
    registry_lock.unlink()
    registry_lock.mkdir()
    try:
        probe_hosts(
            ["box-a"],
            registry=reg,
            runner=lambda *_a: (255, "", "Connection refused"),
            refresh=True,
            cache_path=cache_path,
        )
    finally:
        registry_lock.rmdir()
    assert load_machines(path=mpath).get("box-a") == reg.get("box-a")
    entries, persist_errs, read_warns = read_probe_cache_entries(cache_path)
    assert entries["box-a"][1].reachable is False
    assert any("alias=box-a:" in e for e in persist_errs)
    assert read_warns == ()

    # machines.json still looks healthy on disk, yet router consumes probe_cache.json -> rejects box-a
    # AND surfaces probe_machines_persist_failed explicitly!
    with pytest.raises(OffloadRoutingError) as persist_exc:
        route_workload(p_t2, local_probe=healthy_local)
    assert persist_exc.value.error_code == "T2_NO_REMOTE_HOST"
    assert "probe_machines_persist_failed" in str(persist_exc.value)

    # 3. _write_probe_cache OSError records probe_cache_persist_failed (no silent pass).
    blocked_cache = tmp_path / "blocked-cache"
    blocked_cache.mkdir()
    with trace_operation("test.p1_8.cache_write_fail") as cache_collector:
        probe_hosts(
            ["box-a"],
            registry=reg,
            runner=lambda *_a: (255, "", "Connection refused"),
            refresh=True,
            cache_path=blocked_cache,
        )
    assert any(code == "probe_cache_persist_failed" for code, _ in cache_collector.degraded_reasons)

    # 4. Corrupt probe_cache.json surfaces probe_cache_read_failed in routing diagnostics.
    cache_path.write_text("{not valid json", encoding="utf-8")
    with trace_operation("test.p1_8.cache_read_fail") as read_collector:
        dec_cache_bad = route_workload(p_t1_local, local_probe=healthy_local)
    assert dec_cache_bad.severity == "warn"
    assert any("probe_cache_read_failed" in w for w in dec_cache_bad.warnings)
    assert any(code == "probe_cache_read_failed" for code, _ in read_collector.degraded_reasons)


@pytest.mark.tier0
def test_p2_5_win32_commit_charge_is_honest_and_never_mislabeled_as_swap() -> None:
    """P2-5: Windows MEMORYSTATUSEX commit counters report metric_kind='commit_charge' without mislabeling as swap."""
    gib = 1024**3

    def _fake_global_mem_status(ref: object) -> int:
        st = ctypes.cast(ref, ctypes.POINTER(ctypes.c_byte))
        del st
        obj = ref._obj  # type: ignore[attr-defined]
        obj.ullTotalPhys = 16 * gib
        obj.ullAvailPhys = 8 * gib
        obj.ullTotalPageFile = 20 * gib  # 16 GiB RAM + 4 GiB pagefile = 20 GiB commit limit
        obj.ullAvailPageFile = 3 * gib   # 17 GiB committed -> 85% commit charge
        return 1

    fake_kernel32 = SimpleNamespace(GlobalMemoryStatusEx=_fake_global_mem_status)
    with patch.object(ctypes, "WinDLL", return_value=fake_kernel32, create=True):
        usage = read_local_swap_usage(PlatformKind.WIN32)

    assert usage.platform is PlatformKind.WIN32
    assert usage.metric_kind == "commit_charge"
    # Swap fields MUST NOT be stuffed with virtual commit-limit bytes!
    assert usage.total_bytes == 0
    assert usage.used_bytes == 0
    assert usage.free_bytes == 0
    assert usage.used_pct == 0.0
    # Commit fields carry exact honest telemetry.
    assert usage.commit_total_bytes == 20 * gib
    assert usage.commit_used_bytes == 17 * gib
    assert usage.commit_free_bytes == 3 * gib
    assert usage.commit_used_pct == pytest.approx(85.0)
    assert usage.pagefile_total_bytes == 4 * gib

    # Circuit breaker trips on Windows commit saturation >= 80% with honest commit-charge wording.
    with (
        patch("mindie_agent.core.platform.current_platform", return_value=PlatformKind.WIN32),
        patch.object(ctypes, "WinDLL", return_value=fake_kernel32, create=True),
    ):
        ram_res = check_local_ram_circuit_breaker(min_available_bytes=2 * gib)

    assert ram_res.ok is False
    assert ram_res.swap_saturated is True
    assert ram_res.swap_metric_kind == "commit_charge"
    assert ram_res.swap_used_pct == 0.0
    assert ram_res.commit_used_pct == pytest.approx(85.0)
    assert ram_res.remediation is not None
    assert "commit charge" in ram_res.remediation.lower()
    assert "swap" not in ram_res.remediation.lower()

    # Router T1 auto-offload records local_commit_ge_75pct (never local_swap_ge_75pct)
    # and local circuit breaker raises with commit_charge metadata and wording.
    win_probe = LocalProbeSnapshot(
        cpu_count=16,
        total_ram_gib=16.0,
        available_ram_gib=8.0,
        c11_accel_available=True,
        c11_accel_active=True,
        swap_metric_kind="commit_charge",
        commit_total_gib=20.0,
        commit_used_gib=17.0,
        commit_used_pct=85.0,
    )
    remote = RemoteHostCandidate("asc-01", "192.0.2.8", cpu_cores=64, ram_gib=256.0, available_ram_gib=200.0)
    p_auto = OffloadPolicy(tier=WorkloadTier.T1, command_domain="sim", command_name="report", work_units=1)
    dec_auto = route_workload(p_auto, local_probe=win_probe, machines=(remote,))
    assert dec_auto.location == "remote"
    assert "local_commit_ge_75pct" in dec_auto.reasons
    assert "local_swap_ge_75pct" not in dec_auto.reasons

    p_local = OffloadPolicy(tier=WorkloadTier.T1, command_domain="sim", command_name="report", target="local", work_units=1)
    with pytest.raises(LocalRamCircuitBreakerError) as cb_exc:
        route_workload(p_local, local_probe=win_probe, machines=(remote,), ram_checker=lambda **_k: ram_res)
    assert cb_exc.value.metric_kind == "commit_charge"
    assert cb_exc.value.commit_used_pct == pytest.approx(85.0)
    assert cb_exc.value.swap_used_pct == 0.0
    assert "commit charge" in str(cb_exc.value).lower()
    assert "swap" not in str(cb_exc.value).lower()


@pytest.mark.tier0
def test_p2_5_heavy_local_workload_guard_flags_match_real_cli_contracts() -> None:
    """P2-5: HEAVY_LOCAL_WORKLOAD_GUARD NEVER suggests --fast for sim routes lacking that flag."""
    small_mac = LocalProbeSnapshot(cpu_count=8, total_ram_gib=16.0, available_ram_gib=10.0, c11_accel_available=True, c11_accel_active=True)

    # 1. All heavy sim routes lack --fast -> guard MUST NOT suggest --fast or --analytical-only anywhere!
    sim_parsers = build_parser()._subparsers._group_actions[0].choices
    for sim_cmd in ("matrix", "sweep", "solve", "optimize"):
        policy = OffloadPolicy(tier=WorkloadTier.T2, command_domain="sim", command_name=sim_cmd, work_units=16)
        with pytest.raises(OffloadRoutingError) as exc_info:
            route_workload(policy, local_probe=small_mac, machines=())
        err = exc_info.value
        assert err.error_code == "HEAVY_LOCAL_WORKLOAD_GUARD"
        all_text = " ".join(
            [
                str(err),
                err.remediation or "",
                *(f"{h.field} {h.expected} {h.suggestion} {h.example}" for h in err.input_repair),
            ]
        )
        assert "--fast" not in all_text, f"sim {sim_cmd} guard falsely suggested --fast: {all_text}"
        assert "--analytical-only" not in all_text
        assert "--force-local" in all_text
        assert "mindie host add" in all_text

        parser = build_matrix_parser() if sim_cmd == "matrix" else sim_parsers[sim_cmd]
        opts = {option for action in parser._actions for option in action.option_strings}
        assert "--fast" not in opts
        assert "--analytical-only" not in opts

    # 2. workflow model-ceiling & model-advisor expose --analytical-only (never --fast) in real parsers!
    wf_parsers = {
        "model-ceiling": workflows_cli._build_model_ceiling_parser(),
        "model-advisor": workflows_cli._build_model_advisor_parser(),
    }
    for wf_cmd, parser in wf_parsers.items():
        exposed_opts = {o for a in parser._actions for o in a.option_strings}
        assert "--analytical-only" in exposed_opts
        assert "--fast" not in exposed_opts

        policy = OffloadPolicy(tier=WorkloadTier.T2, command_domain="workflow", command_name=wf_cmd, work_units=8)
        with pytest.raises(OffloadRoutingError) as exc_info:
            route_workload(policy, local_probe=small_mac, machines=())
        err = exc_info.value
        all_text = " ".join(
            [
                str(err),
                err.remediation or "",
                *(f"{h.field} {h.expected} {h.suggestion} {h.example}" for h in err.input_repair),
            ]
        )
        assert "--analytical-only" in all_text
        assert "--fast" not in all_text

    # 3. Direct contract resolver only returns --fast when explicitly exposed.
    assert resolve_heavy_guard_fast_flag("sim", "matrix") is None
    assert resolve_heavy_guard_fast_flag("workflow", "calibrate-stack") is None
    assert resolve_heavy_guard_fast_flag("workflow", "model-ceiling") == "--analytical-only"
    assert resolve_heavy_guard_fast_flag("sim", "custom", supported_flags=("--target", "--fast")) == "--fast"
    assert resolve_heavy_guard_fast_flag("sim", "custom", supported_flags=("--target", "--force-local")) is None


@pytest.mark.tier1
def test_p1_8_persist_probe_metadata_returns_empty_on_success_and_preserves_manual_offline(tmp_path: Path) -> None:
    """Recovery strips probe-derived 'unreachable' tag while preserving operator-managed 'offline' tag."""
    mpath = tmp_path / "machines.json"
    rec = _make_healthy_machine("maint-node", "192.0.2.17", tags=("os:linux", "offline", "unreachable"))
    upsert_machine(rec, path=mpath)
    reg = load_machines(path=mpath)

    res_ok = HostProbeResult(
        alias="maint-node",
        canonical_host_id=rec.canonical_host_id,
        reachable=True,
        probed_at="2026-11-30T05:10:00Z",
        latency_ms=10,
        hardware=rec.hardware,
    )
    errs = persist_probe_metadata_to_machines((res_ok,), registry=reg)
    assert errs == ()
    reloaded = load_machines(path=mpath).get("maint-node")
    assert reloaded is not None
    assert "unreachable" not in reloaded.tags
    assert "offline" in reloaded.tags
    # Manual 'offline' tag still keeps host ineligible!
    assert machines_to_candidates(load_machines(path=mpath))[0].reachable is False
    # Explicit JSON roundtrip sanity on LocalSwapUsage default metric_kind
    assert LocalSwapUsage(100, 10, 90, 10.0, PlatformKind.LINUX).metric_kind == "swap"
    assert json.loads(mpath.read_text(encoding="utf-8"))["machines"]["maint-node"]["reachable"] is True
    assert LocalRamCheckResult(True, 10, 5, 20, PlatformKind.LINUX).swap_metric_kind == "swap"


@pytest.mark.tier0
def test_auto_cpu_offload_rejects_unknown_or_stale_headroom() -> None:
    inventory_only = _make_healthy_machine("inventory-only", "192.0.2.31", cpu_cores=128)
    observed = _make_healthy_machine("live", "192.0.2.32")
    policy = OffloadPolicy(WorkloadTier.T2, "sim", "sweep", work_units=24)
    local = LocalProbeSnapshot(16, 64.0, 48.0, True, True)
    now = 1700000000.0
    live_probe = HostProbeResult(
        observed.alias, observed.canonical_host_id, True, "2023-11-14T22:13:20Z", 3,
        hardware=observed.hardware,
    )

    decision = route_workload(
        policy, local_probe=local, machines=(inventory_only, observed),
        probe_snapshot=(live_probe,), now=now,
    )
    assert decision.target_host == "live"
    assert decision.resolved_jobs == 24

    with pytest.raises(OffloadRoutingError) as raised:
        route_workload(
            policy, local_probe=local, machines=(inventory_only, observed),
            probe_snapshot=(live_probe,), now=now + 120.0,
        )
    assert raised.value.error_code == "T2_NO_REMOTE_HOST"

    raw_inventory = {
        "inventory-only": {"hardware": {
            "cpu_cores": 128, "memory_total_mb": 512 * 1024, "memory_avail_mb": 400 * 1024,
        }},
    }
    with pytest.raises(OffloadRoutingError) as raised:
        route_workload(policy, local_probe=local, machines=raw_inventory, now=now)
    assert raised.value.error_code == "T2_NO_REMOTE_HOST"



@pytest.mark.tier0
@pytest.mark.parametrize("cpu,ram", [(32, None), (32, float("inf")), (32, float("nan")), (0, 20.0)])
def test_explicit_remote_auto_workers_require_valid_observations(cpu: int, ram: float | None) -> None:
    target = RemoteHostCandidate("build", "build.example", cpu_cores=cpu, ram_gib=128, available_ram_gib=ram)
    policy = OffloadPolicy(WorkloadTier.T1, "sim", "solve", target="build", work_units=16)
    with pytest.raises(OffloadRoutingError) as raised:
        route_workload(policy, machines=(target,))
    assert raised.value.error_code == "TARGET_CAPACITY_UNAVAILABLE"


@pytest.mark.tier1
def test_explicit_cpu_target_probes_registered_capacity_before_sizing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mindie_agent.coord import fleet_probe

    machine_path = tmp_path / "machines.json"
    machine = MachineRecord("build", "build.example")
    upsert_machine(machine, path=machine_path)
    registry = load_machines(path=machine_path)
    calls = []

    def transport(machine, _script, _timeout, _cancel):
        calls.append(machine.alias)
        return 0, (
            "===NPU_SMI===\nnpu-smi missing\n===NPU_SMI_RC===127\n"
            "===SYS===\n8\n0.50 0.40 0.30 1/100 10\n"
            "MemTotal: 67108864 kB\nMemAvailable: 8388608 kB\n"
        ), ""

    monkeypatch.setattr(fleet_probe, "run_probe_via_ssh", transport)
    policy = OffloadPolicy(WorkloadTier.T1, "sim", "solve", target="build.example:22", work_units=16)
    decision = route_workload(policy, machines=registry)
    assert calls == ["build"]
    assert decision.target_host == "build"
    assert decision.resolved_jobs == 4
    assert decision.ram_clamped is True

    unknown = OffloadPolicy(WorkloadTier.T1, "sim", "solve", target="unregistered.example")
    with pytest.raises(OffloadRoutingError) as raised:
        route_workload(unknown, machines=registry)
    assert raised.value.error_code == "TARGET_CAPACITY_UNAVAILABLE"
    assert calls == ["build"]


@pytest.mark.tier0
@pytest.mark.parametrize("evidence", [
    {"c11_accel_available": True, "c11_accel_active": True, "execution_backend": "c11"},
    {"c11_accel_available": True, "c11_accel_active": True, "execution_backend": "future", "c11_abi_version": 2},
    {"c11_accel_available": False, "c11_accel_active": True, "execution_backend": "c11", "c11_abi_version": 2},
    {"c11_accel_available": False, "c11_accel_active": False, "execution_backend": "c11"},
    {"c11_accel_available": False, "c11_accel_active": False},
    {
        "c11_accel_available": True, "c11_accel_active": True, "execution_backend": "c11",
        "c11_abi_version": 2, "native_steps": 0,
    },
])
def test_local_probe_never_invents_execution_backend_or_abi(evidence: dict) -> None:
    from mindie_agent.offload.router import probe_local_environment

    class Advisor:
        def doctor_report(self, *, compile_accel):
            return {"runtime_environment": evidence}

    with pytest.raises(OffloadRoutingError) as raised:
        probe_local_environment(advisor_module=Advisor())
    assert raised.value.error_code == "SIM_READINESS_UNCONFIRMED"


@pytest.mark.tier0
def test_doctor_propagates_advisor_type_error_without_repeating_probe() -> None:
    from mindie_agent.offload.router import collect_doctor_readiness

    calls = []

    class Advisor:
        def doctor_report(self, *, compile_accel):
            calls.append(compile_accel)
            raise TypeError("native readiness response has an invalid field")

    with pytest.raises(TypeError, match="invalid field"):
        collect_doctor_readiness(
            compile_accel=True, local_probe=LocalProbeSnapshot(16, 64.0, 48.0),
            sim_runtime_advisor=Advisor(),
        )
    assert calls == [True]


@pytest.mark.tier0
def test_doctor_keeps_confirmed_mixed_native_and_python_backend() -> None:
    from mindie_agent.offload.router import collect_doctor_readiness, probe_local_environment

    class Advisor:
        def doctor_report(self, *, compile_accel):
            return {
                "runtime_environment": {
                    "execution_backend": "c11_accel+python",
                    "c11_accel_available": True, "c11_accel_active": True, "c11_abi_version": 3,
                },
                "agent_offload_guidance": {"reasons": ()},
                "recommended_auto_workers": 16,
            }

    probe = probe_local_environment(advisor_module=Advisor())
    assert probe.execution_backend == "c11_accel+python"
    assert probe.c11_abi_version == 3
    report = collect_doctor_readiness(local_probe=probe, sim_runtime_advisor=Advisor())
    assert report.ok is True
    assert report.execution_backend == "c11_accel+python"
    assert report.c11_abi_version == 3
