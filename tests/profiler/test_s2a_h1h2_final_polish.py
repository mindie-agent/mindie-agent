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
import os
import shutil
import sqlite3
import sys
import time
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from textwrap import dedent

import pytest
from mindie_agent.core.process import SpawnSpec, spawn_owned
from mindie_agent.profiler.analyze.analyze import analyze_profile
from mindie_agent.profiler.analyze.correlate import read_windowed_host_events
from mindie_agent.profiler.analyze.segment import discover_rank_sources
from mindie_agent.profiler.bench import campaign_runner, env_fingerprint
from mindie_agent.profiler.capture import cann_abi, lease_receipt, native_capture
from mindie_agent.profiler.sources import _dfx_trace
from mindie_agent.profiler.sources.events import (
    ProfilerLockTimeoutError,
    ProfilerQueryError,
    ProfilerUsageError,
    Window,
)
from tests.profiler.test_profiler_v020_cli_contracts import (
    _install_capture_probe_libraries,
    _install_compiler_command,
    _posix_executable,
    _write_cann_tree,
    _write_cpu_capture_lease,
)

SRC_PROFILER = Path(__file__).resolve().parents[2] / "mindie_agent" / "profiler"


@contextlib.contextmanager
def _hold_os_lock(path: Path, *, hold_s: float | None = None) -> Iterator[None]:
    """Hold a real OS lock in another process until its timer or stdin expires."""
    script = dedent(r"""
        import os
        import sys
        import time
        from pathlib import Path

        path, ready, hold = sys.argv[1:]
        with open(path, "a+b", buffering=0) as lock:
            if os.name == "nt":
                import msvcrt
                if lock.tell() == 0:
                    lock.write(b"\x00")
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX)
            Path(ready).touch()
            if hold:
                time.sleep(float(hold))
            else:
                sys.stdin.buffer.read(1)
    """)
    ready = path.with_name(f"{path.name}.ready")
    ready.unlink(missing_ok=True)
    with spawn_owned(SpawnSpec((sys.executable, "-c", script, str(path), str(ready), str(hold_s or "")))) as child:
        deadline = time.monotonic() + 3.0
        while not ready.exists() and child.poll() is None and time.monotonic() < deadline:
            time.sleep(0.005)
        assert ready.is_file(), "child did not acquire the OS lock"
        yield


# ---------------------------------------------------------------------------
# S2A P1-7: single monotonic deadline across lock wait + compile + launch
# ---------------------------------------------------------------------------
@pytest.mark.tier1
@pytest.mark.skipif(sys.platform != "linux", reason="native CANN capture runs on Linux")
def test_s2a_p1_7_single_monotonic_deadline_lock_compile_and_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cc = shutil.which("gcc")
    if cc is None:
        pytest.skip("gcc is required to build the CANN ABI probe libraries")
    install = _write_cann_tree(tmp_path / "cann9")
    _install_capture_probe_libraries(cc, install)
    _, log = _install_compiler_command(tmp_path, monkeypatch)

    cache = tmp_path / "cache"
    cache.mkdir()
    lock = cache / cann_abi._BUILD_LOCK_NAME
    # Each phase fits the budget by itself. A new deadline after locking would publish a shim.
    monkeypatch.setenv("MINDIE_TEST_COMPILER_DELAY", "0.55")
    with _hold_os_lock(lock, hold_s=0.30), pytest.raises(TimeoutError, match="exceeded .*shim build deadline"):
        cann_abi.ensure_capture_shim_binary(install, cache_root=cache, timeout_s=0.72)
    compiler_runs = log.read_text(encoding="utf-8").splitlines()
    assert len(compiler_runs) == 1
    assert list(cache.glob("*.so")) == []
    assert list(cache.glob("*.tmp.*")) == []

    with _hold_os_lock(lock), pytest.raises(ProfilerLockTimeoutError, match="lock"):
        cann_abi.ensure_capture_shim_binary(install, cache_root=cache, timeout_s=0.12)
    assert log.read_text(encoding="utf-8").splitlines() == compiler_runs

    # Preflight can load the test ABI, but the real compiler outlasts the capture budget.
    monkeypatch.setenv("MINDIE_TEST_COMPILER_DELAY", "2")
    ran = tmp_path / "workload-ran"
    lease = lease_receipt.load_lease_file(_write_cpu_capture_lease(tmp_path, monkeypatch))
    report = native_capture.capture_profile(
        command=[sys.executable, "-c", f"from pathlib import Path; Path({str(ran)!r}).touch()"],
        cann_root=install.cann_root,
        cache_root=cache,
        output_dir=tmp_path / "out",
        shm_dir=tmp_path / "shm",
        gear="fast",
        warmup_timeout_s=0.25,
        capture_timeout_s=0.25,
        cleanup_grace_s=0.05,
        lease_overlay=lease,
        extra_env=lease["env"],
    )
    assert report["status"] == "failed"
    assert report["failure_class"] == "timeout"
    assert len(report["notes"]) == 1
    assert "shim build deadline" in report["notes"][0]
    assert len(log.read_text(encoding="utf-8").splitlines()) == 2
    assert not ran.exists()
    assert not (tmp_path / "shm").exists()


# ---------------------------------------------------------------------------
# S2A P2-2: Windows SYNCHRONIZE + WaitForSingleObject(handle, 0) liveness
# ---------------------------------------------------------------------------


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
@pytest.mark.skipif(sys.platform == "linux", reason="exercise native capture rejection on a non-Linux host")
def test_s2a_p2_4_non_linux_native_capture_rejected_early(tmp_path: Path) -> None:
    missing_root = tmp_path / "missing-cann"
    with pytest.raises(ProfilerUsageError, match="Linux Ascend host"):
        native_capture.capture_profile(
            command=[sys.executable, "-c", "pass"],
            cann_root=missing_root,
            output_dir=tmp_path / "out",
            shm_dir=tmp_path / "shm",
        )
    with pytest.raises(ProfilerUsageError, match="Linux Ascend host"):
        native_capture.prepare_standby_session("sess1", cann_root=missing_root, output_dir=tmp_path / "out")
    # The platform check runs before compiler resolution or install inspection.
    install = cann_abi.Cann9Installation(
        missing_root, missing_root, "aarch64", "9.2.0", 9, 2, "V100",
        missing_root / "include", missing_root / "include", missing_root / "libascendcl.so",
        missing_root / "libmsprofiler.so", missing_root / "libmspti.so", missing_root / "msprof",
    )
    with pytest.raises(ProfilerUsageError, match="Linux Ascend host"):
        cann_abi.ensure_capture_shim_binary(install, cache_root=tmp_path / "cache")
    with pytest.raises(ProfilerUsageError, match="Linux Ascend host"):
        cann_abi.discover_cann9(missing_root)
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------
# H1H2 P2-1: Host-event SQL enrichment monotonic progress handler + degraded evidence
# ---------------------------------------------------------------------------
@pytest.mark.tier1
def test_h1h2_host_event_sql_honors_query_budget_and_records_degraded(tmp_path: Path) -> None:
    db_path = tmp_path / "unindexed_host.db"
    with closing(sqlite3.connect(db_path)) as con, con:
        con.executescript("""
            PRAGMA journal_mode = WAL;
            CREATE TABLE STRING_IDS (id INTEGER PRIMARY KEY, value TEXT);
            INSERT INTO STRING_IDS VALUES (1, 'MatMulV2'), (2, 'AI_CORE'), (3, 'MatMul');
            CREATE TABLE TASK (startNs INTEGER, endNs INTEGER, deviceId INTEGER, streamId INTEGER,
                taskId INTEGER, modelId INTEGER, contextId INTEGER, taskType INTEGER, globalTaskId INTEGER,
                connectionId INTEGER);
            INSERT INTO TASK VALUES (100, 1000, 0, 1, 1, 0, 0, 2, 1, 1);
            CREATE TABLE COMPUTE_TASK_INFO (globalTaskId INTEGER, name INTEGER, opType INTEGER, taskType INTEGER);
            INSERT INTO COMPUTE_TASK_INFO VALUES (1, 1, 3, 2);
            CREATE TABLE CANN_API (name TEXT, startNs INTEGER, endNs INTEGER);
            INSERT INTO CANN_API VALUES ('aclrtLaunch', 100, 180);
        """)

    sources = discover_rank_sources(db_path, source="db")
    source, = sources
    windows = [Window(step=0, start_ns=0, end_ns=2000)]
    rows, truncated = read_windowed_host_events(source, windows, timeout_s=0.5, limit=2048)
    assert [(row["name"], row["start_ns"]) for row in rows] == [("aclrtLaunch", 100)]
    assert truncated is False
    # Rows outside the selected window still require a full scan of the host table.
    with closing(sqlite3.connect(db_path)) as con, con:
        con.execute("""
            WITH RECURSIVE n(i) AS (VALUES (1) UNION ALL SELECT i + 1 FROM n WHERE i < 3000000)
            INSERT INTO CANN_API SELECT 'aclrtLaunch', i + 3000, i + 3005 FROM n
        """)
    with pytest.raises(ProfilerQueryError, match="cannot read CANN_API rows: interrupted"):
        read_windowed_host_events(source, windows, timeout_s=0.05, limit=2048)

    _dfx_trace.reset(op_id="op-host-budget", active=True)
    t0 = time.monotonic()
    report = analyze_profile(db_path, windows=windows, query_timeout_s=0.05)
    assert time.monotonic() - t0 < 2.0
    assert report["degraded"] is True
    assert any(item["code"] == "host_events_query_timeout" for item in report["limitations"])
    state = _dfx_trace.get_state()
    assert state["degraded"] is True
    assert any("host_events_query_timeout" in r for r in state["degraded_reasons"])


# ---------------------------------------------------------------------------
# H1H2 P2-2: Thermal bracketing does NOT treat idle DVFS (0% util) as throttling
# ---------------------------------------------------------------------------
@pytest.mark.tier1
@pytest.mark.skipif(os.name == "nt", reason="requires a POSIX executable telemetry command")
def test_h1h2_thermal_bracket_idle_dvfs_not_proven_throttling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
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
    from shlex import quote

    _posix_executable(tmp_path / "bin", "npu-smi", f"""
case "$*" in
    'info -m') printf '%s\\n' 'NPU ID  Chip ID  Chip Logic ID  Chip Phy-ID  Chip Name' '0  0  0  0  Ascend910';;
    'info -t common -i 0') printf '%s\\n' {quote(common_idle_dvfs.replace("Rate(%) : 0", 'Rate(%) : __USAGE__'))} |
        /bin/sed "s/__USAGE__/$TEST_AICORE_USAGE/";;
    *) exit 2;;
esac
""")
    monkeypatch.setenv("PATH", str(tmp_path / "bin"), prepend=os.pathsep)
    monkeypatch.setenv("TEST_AICORE_USAGE", "0")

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
    monkeypatch.setenv("TEST_AICORE_USAGE", "85")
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
