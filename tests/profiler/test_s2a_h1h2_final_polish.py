# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression tests for Track 1 Final Polish: S2A P1-7, P2-2..4, and H1H2 P2 Profiler items."""

from __future__ import annotations

import contextlib
import importlib
import sqlite3
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from mindie_agent.core.outcome import OutcomeState
from mindie_agent.core.process import ProcessOutcome, ProcessSpec, SpawnSpec
from mindie_agent.profiler.bench import campaign_runner, env_fingerprint
from mindie_agent.profiler.capture import cann_abi, native_capture
from mindie_agent.profiler.repro import repro_retention
from mindie_agent.profiler.sources import _dfx_trace, storage_locks
from mindie_agent.profiler.sources.events import ProfilerUsageError, Window

analyze_mod = importlib.import_module('mindie_agent.profiler.analyze.analyze')

SRC_PROFILER = Path(__file__).resolve().parents[2] / "mindie_agent" / "profiler"


def _fake_install(root: Path) -> cann_abi.Cann9Installation:
    return cann_abi.Cann9Installation(
        cann_root=root,
        arch_dir=root / "aarch64-linux",
        arch="aarch64",
        version="9.2.0",
        major_version=9,
        minor_version=2,
        innerversion="V100",
        acl_include_dir=root / "aarch64-linux" / "include",
        mspti_include_dir=root / "tools" / "mspti" / "include",
        libascendcl_so=root / "aarch64-linux" / "lib64" / "libascendcl.so",
        libmsprofiler_so=root / "aarch64-linux" / "lib64" / "libmsprofiler.so",
        libmspti_so=root / "tools" / "mspti" / "lib64" / "libmspti.so",
        msprof_bin=root / "tools" / "profiler" / "bin" / "msprof",
    )


# ---------------------------------------------------------------------------
# S2A P1-7: single monotonic deadline across lock wait + compile + launch
# ---------------------------------------------------------------------------
@pytest.mark.tier0
def test_s2a_p1_7_single_monotonic_deadline_lock_compile_and_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    install = _fake_install(tmp_path / "cann9")
    cache = tmp_path / "cache"
    cache.mkdir()

    # 1. Lock wait spends 0.15s of a 0.80s budget -> compiler MUST receive <= 0.70s remaining!
    seen_compile_timeouts: list[float] = []

    @contextlib.contextmanager
    def _slow_lock(path: Any, *, blocking: bool = True, require_os: bool = False, timeout_s: float = 10.0):
        time.sleep(0.15)
        yield True

    def _fake_compile(spec: ProcessSpec) -> ProcessOutcome:
        seen_compile_timeouts.append(spec.deadline.remaining_s())
        out_path = Path(spec.argv[spec.argv.index("-o") + 1])
        out_path.write_bytes(b"\x7fELF-ok")
        return ProcessOutcome(OutcomeState.SUCCEEDED, 0, b"", b"", False, False, False, False, 0.0)

    monkeypatch.setattr(cann_abi, "exclusive_lock", _slow_lock)
    monkeypatch.setattr(cann_abi, "resolve_shim_compiler", lambda _c: "/usr/bin/gcc")
    monkeypatch.setattr(cann_abi, "run_owned", _fake_compile)

    so_path = cann_abi.ensure_capture_shim_binary(install, cache_root=cache, timeout_s=0.80)
    assert so_path.is_file()
    assert len(seen_compile_timeouts) == 1
    assert 0.0 < seen_compile_timeouts[0] <= 0.70

    # 2. If lock wait exhausts the entire budget, compiler MUST NOT run (raises TimeoutError/ProfilerLockTimeoutError).
    from mindie_agent.profiler.sources.events import ProfilerLockTimeoutError

    cache2 = tmp_path / "cache2"
    cache2.mkdir()
    seen_compile_timeouts.clear()
    with pytest.raises((TimeoutError, ProfilerLockTimeoutError), match="exhausted"):
        cann_abi.ensure_capture_shim_binary(install, cache_root=cache2, timeout_s=0.12)
    assert seen_compile_timeouts == []

    # 3. native_capture checks remaining budget BEFORE launching target workload.
    launch_calls: list[SpawnSpec] = []

    def _slow_shim(*_a: Any, **_kw: Any) -> Path:
        time.sleep(0.22)
        return so_path

    def _forbid_launch(spec: SpawnSpec) -> Any:
        launch_calls.append(spec)
        raise AssertionError("target workload must not launch after capture budget is exhausted")

    monkeypatch.setattr(native_capture, "discover_cann9", lambda _r=None: install)
    monkeypatch.setattr(native_capture, "capability_matrix", lambda *_a, **_kw: {"native_shim": True})
    monkeypatch.setattr(native_capture, "ensure_capture_shim_binary", _slow_shim)
    monkeypatch.setattr(native_capture, "spawn_owned", _forbid_launch)

    report = native_capture.capture_profile(
        command=[sys.executable, "-c", "pass"],
        output_dir=tmp_path / "out",
        shm_dir=tmp_path / "shm",
        gear="fast",
        warmup_timeout_s=0.08,
        capture_timeout_s=0.08,
        cleanup_grace_s=0.05,
    )
    assert report["status"] == "failed"
    assert report["failure_class"] == "timeout"
    assert report["notes"] == ["capture deadline exhausted before launching target workload"]
    assert launch_calls == []


# ---------------------------------------------------------------------------
# S2A P2-2: Windows SYNCHRONIZE + WaitForSingleObject(handle, 0) liveness
# ---------------------------------------------------------------------------
@pytest.mark.tier0
def test_s2a_p2_2_windows_synchronize_wait_and_dead_lease_eviction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_access: list[int] = []
    seen_waits: list[tuple[int, int]] = []
    closed_handles: list[int] = []

    def _make_fake_winapi(wait_rc: int) -> SimpleNamespace:
        return SimpleNamespace(
            PROCESS_ALL_ACCESS=0x1F0FFF,
            SYNCHRONIZE=0x00100000,
            WAIT_OBJECT_0=0,
            WAIT_TIMEOUT=0x102,
            STILL_ACTIVE=259,
            OpenProcess=lambda access, _inherit, _pid: (seen_access.append(access), 777)[1],
            WaitForSingleObject=lambda h, ms: (seen_waits.append((h, ms)), wait_rc)[1],
            GetExitCodeProcess=lambda _h: 259,  # Deliberate STILL_ACTIVE exit code ambiguity trap!
            CloseHandle=lambda h: closed_handles.append(h),
        )

    # Dead worker (even with exit code 259) returns True via WAIT_OBJECT_0!
    monkeypatch.setitem(sys.modules, "_winapi", _make_fake_winapi(0))
    assert storage_locks._windows_process_exited(4242) is True
    assert seen_access[-1] == 0x00100000  # SYNCHRONIZE, NOT PROCESS_ALL_ACCESS
    assert seen_waits[-1] == (777, 0)
    assert closed_handles[-1] == 777

    # Live worker returns False via WAIT_TIMEOUT!
    monkeypatch.setitem(sys.modules, "_winapi", _make_fake_winapi(0x102))
    assert storage_locks._windows_process_exited(4243) is False
    assert seen_access[-1] == 0x00100000
    assert seen_waits[-1] == (777, 0)

    # repro_retention._slot_pinned releases a dead worker's PID lease on Windows.
    slot = tmp_path / "slot_dead"
    slot.mkdir()
    pin_file = repro_retention._pin_path(slot)
    pin_file.write_text("999999\n", encoding="utf-8")
    monkeypatch.setattr(repro_retention, "process_exited", lambda _pid: True)
    assert repro_retention._slot_pinned(slot) is False


# ---------------------------------------------------------------------------
# S2A P2-3: MSPTI fixed 16 MiB pool, dropped-record exhaustion, incomplete=true
# ---------------------------------------------------------------------------
@pytest.mark.tier0
def test_s2a_p2_3_mspti_fixed_pool_and_incomplete_capture_contract() -> None:
    hdr = (SRC_PROFILER / "capture" / "_cann9_capture_mspti.h").read_text(encoding="utf-8")
    shim_c = (SRC_PROFILER / "capture" / "_cann9_capture_shim.c").read_text(encoding="utf-8")

    # Extract mspti_buf_requested body and assert zero heap malloc fallback past fixed 8x2 MiB pool.
    start = hdr.index("static void mspti_buf_requested(")
    end = hdr.index("static inline uint64_t fnv1a_hash(", start)
    buf_req_body = hdr[start:end]
    assert "malloc(" not in buf_req_body
    assert "*buffer = NULL;" in buf_req_body
    assert "*size = 0;" in buf_req_body
    assert "g_pool_exhausted_requests" in buf_req_body
    assert "mspti_pool_exhausted_requests" in hdr
    assert "incomplete" in hdr
    assert "g_pool_exhausted_requests" in shim_c

    # Python Gear-1 aggregator surfaces dropped/exhausted records as incomplete=True + limitation.
    agg = native_capture._aggregate_gear1_worker_payload(
        {
            "observed_event_span_ns": 1_000_000,
            "device_busy_union_ns": 800_000,
            "device_uncovered_ns": 200_000,
            "exposed_comm_ns": 0,
            "interval_count": 10,
            "mspti_records_dropped": 17,
            "mspti_pool_exhausted_requests": 2,
            "incomplete": True,
            "operators": [
                {
                    "kind": "kernel",
                    "op_type": "MatMul",
                    "name": "aclnnMm",
                    "count": 10,
                    "total_ns": 800_000,
                }
            ],
        },
        top_n=8,
    )
    assert agg["incomplete"] is True
    assert agg["mspti_records_dropped"] == 17
    assert agg["mspti_pool_exhausted_requests"] == 2
    assert any(item["code"] == "mspti_records_dropped" for item in agg["limitations"])


# ---------------------------------------------------------------------------
# S2A P2-4: Early platform rejection on non-Linux hosts before discovery/compile
# ---------------------------------------------------------------------------
@pytest.mark.tier0
@pytest.mark.parametrize("platform_name", ["darwin", "win32"])
def test_s2a_p2_4_non_linux_native_capture_rejected_early(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform_name: str
) -> None:
    monkeypatch.setattr(sys, "platform", platform_name)
    discover_called: list[bool] = []
    monkeypatch.setattr(
        native_capture,
        "discover_cann9",
        lambda *_a, **_kw: (discover_called.append(True), _fake_install(tmp_path))[1],
    )

    with pytest.raises(ProfilerUsageError, match="Linux Ascend host"):
        native_capture.capture_profile(
            command=[sys.executable, "-c", "pass"],
            output_dir=tmp_path / "out",
            shm_dir=tmp_path / "shm",
        )
    with pytest.raises(ProfilerUsageError, match="Linux Ascend host"):
        native_capture.prepare_standby_session("sess1", output_dir=tmp_path / "out")
    with pytest.raises(ProfilerUsageError, match="Linux Ascend host"):
        cann_abi.ensure_capture_shim_binary(_fake_install(tmp_path), cache_root=tmp_path / "c")
    with pytest.raises(ProfilerUsageError, match="Linux Ascend host"):
        cann_abi.discover_cann9(tmp_path)
    assert discover_called == []


# ---------------------------------------------------------------------------
# H1H2 P2-1: Host-event SQL enrichment monotonic progress handler + degraded evidence
# ---------------------------------------------------------------------------
@pytest.mark.tier1
def test_h1h2_host_event_sql_honors_query_budget_and_records_degraded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "unindexed_host.db"
    con = sqlite3.connect(db_path)
    con.execute("CREATE TABLE STRING_IDS (id INTEGER PRIMARY KEY, value TEXT)")
    con.execute("INSERT INTO STRING_IDS VALUES (1, 'MatMulV2'), (2, 'AI_CORE'), (3, 'MatMul')")
    con.execute(
        "CREATE TABLE TASK (startNs INTEGER, endNs INTEGER, deviceId INTEGER, streamId INTEGER, "
        "taskId INTEGER, modelId INTEGER, contextId INTEGER, taskType INTEGER, globalTaskId INTEGER, connectionId INTEGER)"
    )
    con.execute("INSERT INTO TASK VALUES (100, 1000, 0, 1, 1, 0, 0, 2, 1, 1)")
    con.execute("CREATE TABLE COMPUTE_TASK_INFO (globalTaskId INTEGER, name INTEGER, opType INTEGER, taskType INTEGER)")
    con.execute("INSERT INTO COMPUTE_TASK_INFO VALUES (1, 1, 3, 2)")
    con.execute("CREATE TABLE CANN_API (name TEXT, startNs INTEGER, endNs INTEGER)")
    # Populate enough unindexed rows to trigger progress handler checks cleanly.
    con.executemany(
        "INSERT INTO CANN_API VALUES (?, ?, ?)",
        [(f"aclrtLaunch_{i % 64}", i * 10, i * 10 + 5) for i in range(60_000)],
    )
    con.commit()
    con.close()

    from mindie_agent.profiler.analyze import correlate as correlate_mod
    from mindie_agent.profiler.sources import sql as sql_mod

    # Trigger deterministic host_events timeout during read_windowed_host_events while primary analysis succeeds.
    def _timeout_host_events(*_a: Any, **_kw: Any) -> tuple[list[dict[str, Any]], bool]:
        raise TimeoutError("simulated SQLite deadline exceeded")

    # Still exercise real monotonic deadline check directly on unindexed CANN_API in correlate.
    real_monotonic = time.monotonic
    ticks = {"n": 0}
    base = real_monotonic()

    def _advancing_monotonic() -> float:
        ticks["n"] += 1
        return base if ticks["n"] <= 3 else base + 1.0

    with monkeypatch.context() as mp:
        mp.setattr(sql_mod.time, "monotonic", _advancing_monotonic)
        from mindie_agent.profiler.sources.events import ProfilerQueryError

        src = SimpleNamespace(kind="db", db_path=str(db_path), rank_id="rank_0", trace_path=None, trace_candidates=())
        with pytest.raises((TimeoutError, ProfilerQueryError)):
            correlate_mod.read_windowed_host_events(
                src, [Window(step=0, start_ns=0, end_ns=1_000_000_000)], timeout_s=0.1, limit=10_000
            )

    monkeypatch.setattr(correlate_mod, "read_windowed_host_events", _timeout_host_events)
    _dfx_trace.reset(op_id="op-host-budget", active=True)
    t0 = real_monotonic()
    report = analyze_mod.analyze_profile(str(db_path), windows=[Window(step=0, start_ns=0, end_ns=1_000_000_000)])
    elapsed = real_monotonic() - t0
    assert elapsed < 2.0
    assert report["degraded"] is True
    assert any(item["code"] == "host_events_query_timeout" for item in report["limitations"])
    state = _dfx_trace.get_state()
    assert state["degraded"] is True
    assert any("host_events_query_timeout" in r for r in state["degraded_reasons"])


# ---------------------------------------------------------------------------
# H1H2 P2-2: Thermal bracketing does NOT treat idle DVFS (0% util) as throttling
# ---------------------------------------------------------------------------
@pytest.mark.tier0
def test_h1h2_thermal_bracket_idle_dvfs_not_proven_throttling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    common_idle_dvfs = "\n".join(
        [
            "NPU ID : 0",
            "Chip Count : 1",
            "Chip ID : 0",
            "Aicore Usage Rate(%) : 0",
            "Aicore Freq(MHZ) : 1650",
            "Aicore curFreq(MHZ) : 800",
            "Temperature(C) : 45",
            "Real-time Power(W) : 95",
        ]
    )
    monkeypatch.setattr(campaign_runner, "_resolve_npu_smi_card_chip", lambda phy: (phy, 0))
    monkeypatch.setattr(campaign_runner, "_bounded_run", lambda _cmd: common_idle_dvfs)

    sample = campaign_runner._probe_npu_smi_slice_telemetry(0)
    assert sample is not None
    assert sample["idle_dvfs"] is True
    assert sample["clock_load_qualified"] is False
    assert sample["aicore_usage_pct"] == pytest.approx(0.0)

    review, freq_min = campaign_runner._review_slice_thermal_bracket(
        sample,
        sample,
        device_id=0,
        start_ts=100,
        end_ts=200,
        nominal_clock_mhz=1650.0,
        baseline_clock_mhz=1650.0,
    )
    assert review.get("status") != "throttled_observed"
    assert review.get("throttling", {}).get("proven") is False
    assert freq_min is None

    # Contrast: load-qualified low clock (85% util at 800 MHz vs 1650 MHz nominal) IS proven throttling!
    common_throttled = common_idle_dvfs.replace("Aicore Usage Rate(%) : 0", "Aicore Usage Rate(%) : 85")
    monkeypatch.setattr(campaign_runner, "_bounded_run", lambda _cmd: common_throttled)
    loaded_sample = campaign_runner._probe_npu_smi_slice_telemetry(0)
    assert loaded_sample is not None
    assert loaded_sample["idle_dvfs"] is False
    assert loaded_sample["clock_load_qualified"] is True
    review_throttled, freq_throttled = campaign_runner._review_slice_thermal_bracket(
        loaded_sample,
        loaded_sample,
        device_id=0,
        start_ts=100,
        end_ts=200,
        nominal_clock_mhz=1650.0,
        baseline_clock_mhz=1650.0,
    )
    assert review_throttled.get("status") == "throttled_observed"
    assert review_throttled.get("throttling", {}).get("proven") is True
    assert freq_throttled == pytest.approx(800.0)
    assert env_fingerprint.classify_npu_smi_clock_sample(common_idle_dvfs)["idle_dvfs"] is True
