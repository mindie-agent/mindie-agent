# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave H1 TRUE-RED -> GREEN hardening regressions for profiler 1M-LOC pure-code bugs.

[Role]
  Pin every Wave H1 pure-code profiler fix (A-DFX-01, A-DFX-05, A-DFX-06,
  A-INT-03, A-INT-07, A-CAL-03, A-CAL-04, A-CAL-05, A-CAL-06) with focused
  Tier-0/Tier-1 behavioral regressions and zero hardware JSON parameter edits.

[Invariants]
  * CPU cases use isolated temp paths. Only the live runner case opens an NPU context.
  * Zero mindie_agent imports in src/mindie_profiler/ (ISO-02).

[Timeouts & Locks]
  CPU cases use bounded filesystem fixtures and real OS locks. The campaign
runner integration requires device-event timing on Ascend.

[Side-Effect Policy]
  Writes only under pytest tmp_path.
"""

from __future__ import annotations

import ast
import json
import os
import sqlite3
import sys
import time
import tomllib
from pathlib import Path
from shlex import quote
from statistics import quantiles
from typing import Any

import pytest
from mindie_agent.core import process
from mindie_agent.core.outcome import Deadline
from mindie_agent.integrations.profiler_adapter import _sim_export_services
from mindie_agent.profiler.analyze import advisor_rules, report_sections
from mindie_agent.profiler.analyze.accounting import account_window
from mindie_agent.profiler.analyze.analyze import analyze_profile
from mindie_agent.profiler.bench import (
    campaign_runner,
    campaign_store,
    env_fingerprint,
    fabric_probe,
    fabric_probe_fit,
    timing,
)
from mindie_agent.profiler.bench.subgraph_runtime import OperatorExecutor
from mindie_agent.profiler.capture import cann_abi
from mindie_agent.profiler.sim_export import sim_bridge, use_sim_export_services
from mindie_agent.profiler.sources import storage_locks
from mindie_agent.profiler.sources.events import (
    ClockDomain,
    Event,
    Observation,
    ProfilerLockTimeoutError,
    QueryStats,
    SourceRef,
    Window,
)
from tests.profiler.test_bench_campaign_spine import (
    GOLDEN_PATH,
    _make_v2_case,
    _make_v2_plan,
)
from tests.profiler.test_profiler_v020_cli_contracts import (
    _install_compiler_command,
    _posix_executable,
    _write_cann_tree,
)
from tests.profiler.test_s2a_h1h2_final_polish import _hold_os_lock
from tests.profiler.test_sim_bridge_anti_two_skin import _complete_raw_capture

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_unmapped_observation(event_count: int) -> Observation:
    local_clock = ClockDomain(
        domain="kernel_details_csv_us",
        unit="us",
        scale_ns=1000,
        source="local csv clock without synchronization anchor",
    )
    events = [
        Event(
            rank_id="rank_0",
            rank_index=0,
            name=f"MatMul_{i}",
            op_type="MatMulV2",
            task_type="AI_CORE",
            core="AI_CORE",
            stream_id="1",
            task_id=str(i),
            device_id=0,
            start_ns=i * 10_000,
            end_ns=i * 10_000 + 5_000,
            source_kind="csv",
            table="kernel_details.csv",
            clock=local_clock,
            block="Linear_Cube",
        )
        for i in range(event_count)
    ]
    window = Window(0, max(10_000, event_count * 10_000), step=1, label="step_1")
    return Observation(
        rank_id="rank_0",
        rank_index=0,
        window=window,
        accounting=account_window(events, window),
        events=events,
        source=SourceRef(
            rank_id="rank_0",
            rank_index=0,
            kind="csv",
            path="kernel_details.csv",
            basename="kernel_details.csv",
            sha256=None,
            size_bytes=4096,
            schema_version="csv-v1",
            schema_variant="kernel_details",
        ),
        stats=QueryStats(rank_id="rank_0", window_label="step_1"),
    )


def _build_synthetic_host_db(db_path: Path) -> None:
    """Create a minimal Ascend profiler DB with TASK + COMPUTE_TASK_INFO + CANN_API + PYTORCH_API."""
    con = sqlite3.connect(db_path)
    try:
        con.executescript(
            """
            CREATE TABLE STRING_IDS (id INTEGER PRIMARY KEY, value TEXT);
            CREATE TABLE META_DATA (name TEXT, value TEXT);
            CREATE TABLE TASK (
                globalTaskId INTEGER PRIMARY KEY,
                startNs INTEGER,
                endNs INTEGER,
                deviceId INTEGER,
                streamId INTEGER,
                taskId INTEGER,
                contextId INTEGER,
                taskType INTEGER,
                connectionId INTEGER,
                modelId INTEGER
            );
            CREATE TABLE COMPUTE_TASK_INFO (
                globalTaskId INTEGER,
                name INTEGER,
                opType INTEGER,
                taskType INTEGER,
                blockDim INTEGER,
                inputShapes INTEGER,
                inputDataTypes INTEGER,
                inputFormats INTEGER
            );
            CREATE TABLE CANN_API (
                startNs INTEGER,
                endNs INTEGER,
                type INTEGER,
                globalTid INTEGER,
                connectionId INTEGER,
                name INTEGER
            );
            CREATE TABLE PYTORCH_API (
                startNs INTEGER,
                endNs INTEGER,
                globalTid INTEGER,
                connectionId INTEGER,
                name INTEGER
            );
            """
        )
        con.execute("INSERT INTO META_DATA VALUES ('SCHEMA_VERSION', '1.2.0')")
        strings = [
            (1, "aclnnMatMul"),
            (2, "MatMulV2"),
            (3, "AI_CORE"),
            (4, "128,4096"),
            (5, "FP16"),
            (6, "ND"),
            (7, "NodeLaunch"),
            (8, "aclrtSynchronizeStream"),
            (9, "aten::item"),
            (10, "gc.collect"),
        ]
        con.executemany("INSERT INTO STRING_IDS VALUES (?, ?)", strings)
        # Two kernels separated by a 25 ms gap (0..100us and 25100..25200us)
        con.executemany(
            "INSERT INTO TASK VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (1, 0, 100_000, 0, 1, 1, 0, 3, 10, 0),
                (2, 25_100_000, 25_200_000, 0, 1, 2, 0, 3, 11, 0),
            ],
        )
        con.executemany(
            "INSERT INTO COMPUTE_TASK_INFO VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (1, 1, 2, 3, 20, 4, 5, 6),
                (2, 1, 2, 3, 20, 4, 5, 6),
            ],
        )
        # CANN_API with NodeLaunch + aclrtSynchronizeStream pairs -> ASCEND_LAUNCH_BLOCKING suspected
        con.executemany(
            "INSERT INTO CANN_API VALUES (?, ?, ?, ?, ?, ?)",
            [
                (0, 10_000, 0, 100, 10, 7),
                (10_000, 90_000, 0, 100, 10, 8),
                (25_080_000, 25_090_000, 0, 100, 11, 7),
                (25_095_000, 25_195_000, 0, 100, 11, 8),
            ],
        )
        # PYTORCH_API with explicit Python GC freeze + aten::item
        con.executemany(
            "INSERT INTO PYTORCH_API VALUES (?, ?, ?, ?, ?)",
            [
                (5_000_000, 20_000_000, 100, 0, 10),
                (25_196_000, 25_200_000, 100, 0, 9),
            ],
        )
        con.commit()
    finally:
        con.close()


# ---------------------------------------------------------------------------
# 1. A-DFX-01: Bounded clock_coverage["gaps"] cap (MAX_CLOCK_GAPS = 64)
# ---------------------------------------------------------------------------
@pytest.mark.tier0
def test_a_dfx_01_clock_coverage_caps_gaps_at_64_and_emits_totals() -> None:
    big_obs = _make_unmapped_observation(500)
    cov = report_sections._clock_coverage(big_obs)
    assert len(cov["gaps"]) == 64
    assert cov["gaps_total_count"] == 501  # 500 event gaps + 1 window gap
    assert cov["gaps_truncated"] is True
    assert "clock_relation_unavailable" in cov["gap_codes"]
    assert "window_clock_relation_unavailable" in cov["gap_codes"]

    small_obs = _make_unmapped_observation(3)
    small_cov = report_sections._clock_coverage(small_obs)
    assert len(small_cov["gaps"]) == 4
    assert small_cov["gaps_total_count"] == 4
    assert small_cov["gaps_truncated"] is False


# ---------------------------------------------------------------------------
# 2. A-DFX-05: Wheel excludes **/AGENTS.md
# ---------------------------------------------------------------------------
@pytest.mark.tier0
def test_a_dfx_05_wheel_excludes_agents_md() -> None:
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    excludes = data["tool"]["hatch"]["build"]["targets"]["wheel"]["exclude"]
    assert "**/AGENTS.md" in excludes


# ---------------------------------------------------------------------------
# 3. A-DFX-06: cann_abi cache key + compiler fallback + lock timeout;
#              storage_locks Win11 1-byte growth + timeout_s;
#              native_capture_shm Win11 ctypes.CDLL(None) guard
# ---------------------------------------------------------------------------
@pytest.mark.tier1
@pytest.mark.skipif(sys.platform != "linux", reason="native CANN capture runs on Linux")
def test_a_dfx_06_cann_abi_cache_key_rpath_compiler_fallback_and_lock_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    inst_a = _write_cann_tree(tmp_path / "cann_a")
    inst_b = _write_cann_tree(tmp_path / "cann_b")
    src_bytes = b"int shim(void) { return 0; }"
    assert cann_abi.compute_shim_cache_key(inst_a, src_bytes) != cann_abi.compute_shim_cache_key(inst_b, src_bytes)
    compiler, log = _install_compiler_command(tmp_path, monkeypatch, name="clang", isolated=True)
    assert cann_abi.resolve_shim_compiler("gcc") == str(compiler)
    assert cann_abi.compute_shim_cache_key(inst_a, src_bytes, compiler="gcc") != (
        cann_abi.compute_shim_cache_key(inst_a, src_bytes, compiler=str(compiler))
    )

    cache = tmp_path / "cache"
    cache.mkdir()
    lock = cache / cann_abi._BUILD_LOCK_NAME
    assert cann_abi.SHIM_BUILD_LOCK_TIMEOUT_S == 60.0
    with _hold_os_lock(lock):
        start = time.monotonic()
        with pytest.raises(ProfilerLockTimeoutError, match=r"timed out.*cann_abi_build"):
            cann_abi.ensure_capture_shim_binary(inst_a, cache_root=cache, timeout_s=120.0, lock_timeout_s=0.08)
        assert 0.06 <= time.monotonic() - start < 1.0
        assert not log.exists()
        assert list(cache.glob("*.so")) == []

    timeouts: set[float] = set()
    lock_entry = storage_locks.exclusive_lock.__wrapped__.__code__
    previous_profile = sys.getprofile()

    def observe_lock(frame, event, _arg):
        if event == "call" and frame.f_code is lock_entry and frame.f_locals["path"] == lock:
            timeouts.add(frame.f_locals["timeout_s"])

    sys.setprofile(observe_lock)
    try:
        so_path = cann_abi.ensure_capture_shim_binary(inst_a, cache_root=cache, timeout_s=120.0)
    finally:
        sys.setprofile(previous_profile)
    assert timeouts == {60.0}
    assert so_path.is_file()
    assert so_path.read_bytes().startswith(b"\x7fELF")
    args, = log.read_text(encoding="utf-8").splitlines()
    assert f"-Wl,-rpath,{inst_a.libmspti_so.parent}:{inst_a.libascendcl_so.parent}" in args
    check = process.run_owned(process.ProcessSpec((
        sys.executable, "-I", "-S", "-c",
        "import ctypes, sys; print(ctypes.CDLL(sys.argv[1]).mindie_test_shim())", str(so_path),
    ), Deadline.from_timeout(3)))
    assert check.exit_code == 0, check.stderr
    assert check.stdout.strip() == b"17"


@pytest.mark.tier1
def test_a_dfx_06_storage_locks_win11_empty_file_growth_and_timeout(tmp_path: Path) -> None:
    empty_lock = tmp_path / "empty_direct.lock"
    empty_lock.write_bytes(b"")
    fd = os.open(str(empty_lock), os.O_RDWR)
    try:
        assert os.fstat(fd).st_size == 0
        assert storage_locks.try_lock_fd(fd) is True
        assert os.fstat(fd).st_size == (1 if os.name == "nt" else 0)
        storage_locks.unlock_fd(fd)
    finally:
        os.close(fd)
    assert empty_lock.read_bytes() == (b"\0" if os.name == "nt" else b"")

    with _hold_os_lock(empty_lock):
        start = time.monotonic()
        with (
            pytest.raises(ProfilerLockTimeoutError, match="empty_direct"),
            storage_locks.exclusive_lock(empty_lock, blocking=True, require_os=True, timeout_s=0.05),
        ):
            pytest.fail("must not enter the critical section during OS lock contention")
        assert 0.04 <= time.monotonic() - start < 1.0
        with storage_locks.exclusive_lock(empty_lock, blocking=False, require_os=True) as held:
            assert held is False
    with storage_locks.exclusive_lock(empty_lock, blocking=False, require_os=True) as held:
        assert held is True


@pytest.mark.tier1
def test_a_dfx_06_native_capture_shm_win11_cdll_none_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LD_PRELOAD", raising=False)
    repo = str(REPO_ROOT)
    script = f"""
import sys
sys.path.insert(0, {repo!r})
from pathlib import Path
from mindie_agent.profiler.capture.native_capture_shm import CaptureShmSession, mark_capture_step

path = Path(sys.argv[1])
with CaptureShmSession(path, create=True, unlink_on_close=True, exclusive_controller=True):
    print(mark_capture_step())
    print(mark_capture_step())
"""
    path = tmp_path / "win11.shm"
    monkeypatch.setenv("MINDIE_CAPTURE_SHM_PATH", str(path))
    result = process.run_owned(process.ProcessSpec(
        (sys.executable, "-I", "-c", script, str(path)), Deadline.from_timeout(3),
    ))
    assert result.exit_code == 0, result.stderr
    assert result.stdout.splitlines() == [b"False", b"False"]
    assert not path.exists()


# ---------------------------------------------------------------------------
# 4. A-INT-03: analyze.py extracts bounded host_events (DB & trace JSON) -> enrich_report
# ---------------------------------------------------------------------------
@pytest.mark.tier1
def test_a_int_03_analyze_extracts_host_events_from_db_and_trace_json(tmp_path: Path) -> None:
    # A. DB with CANN_API + PYTORCH_API
    db_dir = tmp_path / "db_run" / "rank_0" / "ASCEND_PROFILER_OUTPUT"
    db_dir.mkdir(parents=True)
    db_path = db_dir / "ascend_pytorch_profiler_0.db"
    _build_synthetic_host_db(db_path)

    db_report = analyze_profile(db_path, source="db", full_range=True)
    host_sync = db_report["advisor_rules"]["host_sync_and_gc_freezes"]
    assert host_sync["forced_sync_count"] >= 2
    assert host_sync["ascend_launch_blocking_suspected"] is True
    assert any(
        item["freeze_type"] == "explicit_python_gc_event"
        for item in host_sync["gc_freezes"]
    )

    # B. CSV + sibling trace_view.json
    csv_dir = tmp_path / "csv_run" / "rank_0" / "ASCEND_PROFILER_OUTPUT"
    csv_dir.mkdir(parents=True)
    csv_path = csv_dir / "kernel_details.csv"
    csv_path.write_text(
        "Name,Type,Accelerator Core,Start Time(us),Duration(us),Stream Id,Task Id\n"
        "aclnnMatMul,MatMulV2,AI_CORE,0.0,100.0,1,1\n"
        "aclnnRmsNorm,RmsNorm,AI_VECTOR_CORE,25100.0,100.0,1,2\n",
        encoding="utf-8",
    )
    trace_path = csv_dir / "trace_view.json"
    trace_path.write_text(
        json.dumps(
            {
                "traceEvents": [
                    {"name": "NodeLaunch", "cat": "CANN_API", "ph": "X", "ts": 0.0, "dur": 10.0, "pid": 1, "tid": 1},
                    {"name": "aclrtSynchronizeStream", "cat": "CANN_API", "ph": "X", "ts": 10.0, "dur": 80.0, "pid": 1, "tid": 1},
                    {"name": "gc.collect", "cat": "python_function", "ph": "X", "ts": 5000.0, "dur": 15000.0, "pid": 1, "tid": 1},
                    {"name": "NodeLaunch", "cat": "CANN_API", "ph": "X", "ts": 25080.0, "dur": 10.0, "pid": 1, "tid": 1},
                    {"name": "aclrtSynchronizeStream", "cat": "CANN_API", "ph": "X", "ts": 25095.0, "dur": 95.0, "pid": 1, "tid": 1},
                ]
            }
        ),
        encoding="utf-8",
    )
    csv_report = analyze_profile(csv_path, source="csv", full_range=True)
    csv_host_sync = csv_report["advisor_rules"]["host_sync_and_gc_freezes"]
    assert csv_host_sync["forced_sync_count"] >= 2
    assert csv_host_sync["ascend_launch_blocking_suspected"] is True
    assert any(
        item["freeze_type"] == "explicit_python_gc_event"
        for item in csv_host_sync["gc_freezes"]
    )


# ---------------------------------------------------------------------------
# 5. A-INT-07: advisor_rules uniform impact_ms + mutation_hint;
#              sim_bridge_observed forwards top-5 advisor_findings, anomaly_summary, pmu_summary
# ---------------------------------------------------------------------------
@pytest.mark.tier0
def test_a_int_07_advisor_rules_uniform_impact_ms_and_mutation_hint() -> None:
    events: list[dict[str, Any]] = [
        # AICPU fallback
        {"rank_id": "rank_0", "step": 1, "name": "aclnnNonZero", "op_type": "NonZero",
         "task_type": "AI_CPU", "stream_id": "1", "task_id": "1", "start_us": 0.0, "duration_us": 40.0,
         "is_aicpu": True, "input_dtypes": "BOOL"},
        # Cast/TransData storm (4 ops)
        {"rank_id": "rank_0", "step": 1, "name": "aclnnCast1", "op_type": "Cast",
         "task_type": "AI_VECTOR_CORE", "stream_id": "1", "task_id": "2", "start_us": 50.0, "duration_us": 15.0},
        {"rank_id": "rank_0", "step": 1, "name": "aclnnTransData1", "op_type": "TransData",
         "task_type": "AI_VECTOR_CORE", "stream_id": "1", "task_id": "3", "start_us": 70.0, "duration_us": 15.0},
        {"rank_id": "rank_0", "step": 1, "name": "aclnnCast2", "op_type": "Cast",
         "task_type": "AI_VECTOR_CORE", "stream_id": "1", "task_id": "4", "start_us": 90.0, "duration_us": 15.0},
        {"rank_id": "rank_0", "step": 1, "name": "aclnnTranspose1", "op_type": "Transpose",
         "task_type": "AI_VECTOR_CORE", "stream_id": "1", "task_id": "5", "start_us": 110.0, "duration_us": 15.0},
        # Alignment violation + MTE contention across streams 1 & 2
        {"rank_id": "rank_0", "step": 1, "name": "aclnnMatMul", "op_type": "MatMulV2",
         "task_type": "AI_CORE", "stream_id": "1", "task_id": "6", "start_us": 200.0, "duration_us": 60.0,
         "input_shapes": '"17,300;300,4096"', "input_dtypes": "FP16", "pmu": {"mte2_ratio": 0.65}},
        {"rank_id": "rank_0", "step": 1, "name": "hcom_allReduce_", "op_type": "hcom_allReduce_",
         "task_type": "COMMUNICATION", "stream_id": "2", "task_id": "7", "start_us": 210.0, "duration_us": 50.0,
         "is_comm": True, "size_bytes": 1500},
        # Fusible sequence: Add -> RmsNorm -> DynamicQuant
        {"rank_id": "rank_0", "step": 1, "name": "aclnnAdd", "op_type": "Add",
         "task_type": "AI_VECTOR_CORE", "stream_id": "3", "task_id": "8", "start_us": 400.0, "duration_us": 20.0},
        {"rank_id": "rank_0", "step": 1, "name": "aclnnRmsNorm", "op_type": "RmsNorm",
         "task_type": "AI_VECTOR_CORE", "stream_id": "3", "task_id": "9", "start_us": 422.0, "duration_us": 25.0},
        {"rank_id": "rank_0", "step": 1, "name": "aclnnDynamicQuant", "op_type": "DynamicQuant",
         "task_type": "AI_VECTOR_CORE", "stream_id": "3", "task_id": "10", "start_us": 450.0, "duration_us": 15.0},
        # Large gap (25 ms) for GC/dispatch freeze
        {"rank_id": "rank_0", "step": 1, "name": "aclnnAdd2", "op_type": "Add",
         "task_type": "AI_VECTOR_CORE", "stream_id": "3", "task_id": "11", "start_us": 25_500.0, "duration_us": 20.0},
    ]
    host_events = [
        {"rank_id": "rank_0", "step": 1, "name": "NodeLaunch", "start_us": 0.0, "duration_us": 5.0},
        {"rank_id": "rank_0", "step": 1, "name": "aclrtSynchronizeStream", "start_us": 5.0, "duration_us": 30.0},
        {"rank_id": "rank_0", "step": 1, "name": "NodeLaunch", "start_us": 200.0, "duration_us": 5.0},
        {"rank_id": "rank_0", "step": 1, "name": "aclrtSynchronizeStream", "start_us": 205.0, "duration_us": 30.0},
        {"rank_id": "rank_0", "step": 1, "name": "gc.collect", "domain": "gc", "start_us": 1000.0, "duration_us": 12000.0},
    ]

    result = advisor_rules.evaluate_advisor_rules(events=events, host_events=host_events, gc_gap_threshold_ms=10.0)
    buckets_to_check = [
        result["aicpu_and_cast_storms"]["matches"],
        result["alignment_and_mte_contention"]["alignment_violations"],
        result["alignment_and_mte_contention"]["mte_contention_windows"],
        result["host_sync_and_gc_freezes"]["sync_events"],
        result["host_sync_and_gc_freezes"]["gc_freezes"],
        result["fusible_operator_sequences"]["candidates"],
    ]
    for bucket in buckets_to_check:
        assert bucket, "expected every scanner bucket to produce at least one item"
        for item in bucket:
            assert isinstance(item.get("impact_ms"), float) and item["impact_ms"] >= 0.0, item
            hint = item.get("mutation_hint")
            assert isinstance(hint, str) and hint.strip(), item

    assert result["findings"]
    for finding in result["findings"]:
        assert isinstance(finding.get("impact_ms"), float) and finding["impact_ms"] >= 0.0, finding
        hint = finding.get("mutation_hint")
        assert isinstance(hint, str) and hint.strip(), finding


@pytest.mark.tier0
def test_a_int_07_sim_bridge_forwards_top5_advisor_anomaly_and_pmu_summary() -> None:
    # Verify ISO-02: zero mindie_agent imports in sim_bridge_observed.py
    tree = ast.parse((REPO_ROOT / "mindie_agent" / "profiler" / "sim_export" / "sim_bridge_observed.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(a.name.split(".", 1)[0] != "mindie_agent" for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".", 1)[0] != "mindie_agent"

    findings = [
        {
            "finding_type": f"advisor_rule_{i}",
            "severity": "high" if i % 2 == 0 else "medium",
            "confidence": "high",
            "summary": f"finding {i}",
            "evidence_ref": f"ref_{i}",
            "impact_ms": float(i) * 1.5,
            "mutation_hint": {"action": "optimize", "target": f"op_{i}"},
        }
        for i in range(1, 8)
    ]
    raw_capture = _complete_raw_capture("a3-8p", tp=8, dp=1)
    report = {
        "run_meta": raw_capture,
        "model_config": raw_capture["model_config"],
        "schema_version": "mindie-profile-summary/1",
        "step_accounting": {
            "device_busy_union_ms_p50": 12.0,
            "device_activity_sum_ms_p50": 14.0,
            "exposed_comm_ms_p50": 2.0,
            "device_uncovered_ms_p50": 1.0,
        },
        "advisor_rules": {"schema_version": "mindie-profile-advisor/1", "findings": findings},
        "enrichment": {
            "advisor_rules": {"schema_version": "mindie-profile-advisor/1", "findings": findings},
            "anomaly_discovery": {
                "wait_anchor": {"status": "detected", "finding_count": 2, "false_hotspot_count": 1},
                "aicpu_exposure": {"status": "detected", "aicpu_exposed_ratio": 0.12},
                "underfeed": {"status": "clean", "underfeed_bubble_ratio": 0.05},
            },
            "pmu_observations": {
                "schema_version": "mindie-pmu-observation/1",
                "status": "available",
                "bound_event_count": 42,
                "metrics": {"aic_mac_ratio": 0.68, "aic_mte2_ratio": 0.41},
            },
        },
    }
    with use_sim_export_services(_sim_export_services()):
        case = sim_bridge.export_sim_case(report)
    obs = case["runtime"]["metadata"]["observed_profile"]
    assert isinstance(obs.get("advisor_findings"), list)
    assert len(obs["advisor_findings"]) == 5
    impacts = [float(item["impact_ms"]) for item in obs["advisor_findings"]]
    assert impacts == sorted(impacts, reverse=True)
    assert impacts[0] == pytest.approx(10.5)
    assert isinstance(obs.get("anomaly_summary"), dict)
    assert obs["anomaly_summary"]["wait_anchor"]["status"] == "detected"
    assert obs["anomaly_summary"]["aicpu_exposure"]["status"] == "detected"
    assert isinstance(obs.get("pmu_summary"), dict)
    assert obs["pmu_summary"]["status"] == "available"


# ---------------------------------------------------------------------------
# 6. A-CAL-03: mindie-calibrated-fabric-profile/3 emits top-level sku & env_fingerprint_id
# ---------------------------------------------------------------------------
@pytest.mark.tier0
def test_a_cal_03_fabric_profile_emits_top_level_sku_and_env_fingerprint_id() -> None:
    plan = {
        "schema": "mindie-fabric-probe-plan/3",
        "world_size": 2,
        "ranks_per_node": 2,
        "sku": "Ascend910_9392",
        "env_fingerprint_id": "env-ascend910_9392-cann9.3-0123456789abcdef",
        "topology_label": "a3_hccs",
        "topology_source": "npu_smi_topo",
        "physical_verification": True,
        "sizes_bytes": [4096, 65536],
        "tiers": [{"tier": "intra_node_hccs", "ranks": [0, 1], "hops": 0, "rails": 1, "protocol": "hccl"}],
    }
    samples = [
        {
            "schema": "mindie-bench-observation/2",
            "tier": "intra_node_hccs",
            "op": "all_reduce",
            "bytes": sz,
            "latency_us": 10.0 + sz / 1000.0,
            "device_completion_us": 10.0 + sz / 1000.0,
            "validated": True,
            "qualified": True,
            "rank": rk,
            "group_size": 2,
            "group_ranks": [0, 1],
            "protocol": "hccl",
            "regime": "isolated",
            "timing_mode": "eager",
            "repeat_index": 0,
            "run_id": "r1",
            "sku": "Ascend910_9392",
            "env_fingerprint_id": "env-ascend910_9392-cann9.3-0123456789abcdef",
        }
        for sz in (4096, 65536)
        for rk in (0, 1)
    ]
    profile = fabric_probe_fit.fit_calibrated_fabric_profile(plan, samples)
    assert profile["schema"] == fabric_probe_fit.PROFILE_SCHEMA
    assert profile["sku"] == "Ascend910_9392"
    assert profile["env_fingerprint_id"] == "env-ascend910_9392-cann9.3-0123456789abcdef"

    # When omitted from plan, derive from samples
    plan_no_meta = {k: v for k, v in plan.items() if k not in {"sku", "env_fingerprint_id"}}
    profile_from_samples = fabric_probe_fit.fit_calibrated_fabric_profile(plan_no_meta, samples)
    assert profile_from_samples["sku"] == "Ascend910_9392"
    assert profile_from_samples["env_fingerprint_id"] == "env-ascend910_9392-cann9.3-0123456789abcdef"


# ---------------------------------------------------------------------------
# 7. A-CAL-04: static_bucket_key framework_name/version/commit isolation & back-compat
# ---------------------------------------------------------------------------
@pytest.mark.tier0
def test_a_cal_04_env_fingerprint_framework_fields_backcompat_and_non_colliding() -> None:
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    env_doc = golden["campaign_manifest_v1"]["version_fingerprint"]
    assert env_fingerprint.compute_env_fingerprint_id(env_doc) == env_doc["env_fingerprint_id"]

    # Explicit "absent" defaults match legacy bucket id
    absent_doc = {
        **env_doc,
        "framework_name": "absent",
        "framework_version": "absent",
        "framework_commit": "absent",
    }
    assert env_fingerprint.compute_env_fingerprint_id(absent_doc) == env_doc["env_fingerprint_id"]

    # MindIE-LLM, SGLang, and vllm-ascend must produce 3 distinct bucket IDs
    fp_mindie = {**env_doc, "framework_name": "MindIE-LLM", "framework_version": "2.0.RC1", "framework_commit": "aaaa1111"}
    fp_sglang = {**env_doc, "framework_name": "SGLang", "framework_version": "0.4.5", "framework_commit": "bbbb2222"}
    fp_vllm = {**env_doc, "framework_name": "vllm-ascend", "framework_version": "0.9.1", "framework_commit": "cccc3333"}

    ids = {
        env_fingerprint.compute_env_fingerprint_id(env_doc),
        env_fingerprint.compute_env_fingerprint_id(fp_mindie),
        env_fingerprint.compute_env_fingerprint_id(fp_sglang),
        env_fingerprint.compute_env_fingerprint_id(fp_vllm),
    }
    assert len(ids) == 4
    sbk = env_fingerprint.static_bucket_key(fp_mindie)
    assert sbk["framework_name"] == "MindIE-LLM"
    assert sbk["framework_version"] == "2.0.RC1"
    assert sbk["framework_commit"] == "aaaa1111"

    # Partial framework_name defaults version/commit to "absent"
    sbk_partial = env_fingerprint.static_bucket_key({**env_doc, "framework_name": "SGLang"})
    assert sbk_partial["framework_name"] == "SGLang"
    assert sbk_partial["framework_version"] == "absent"
    assert sbk_partial["framework_commit"] == "absent"


# ---------------------------------------------------------------------------
# 8. A-CAL-05: fabric_probe_script_template._check_physical_die decoupled from vllm_ascend
# ---------------------------------------------------------------------------
@pytest.mark.tier1
@pytest.mark.skipif(os.name == "nt", reason="requires a POSIX executable telemetry command")
def test_a_cal_05_fabric_probe_check_physical_die_decoupled_from_vllm_ascend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = fabric_probe.build_fabric_probe_plan(
        world_size=2,
        ranks_per_node=2,
        sizes=[4096],
        ops=["all_reduce"],
        topology={"tiers": [{"tier": "intra_node_hccs", "ranks": [0, 1]}]},
        warmup=1,
        iterations=2,
    )
    plan["allowed_phy_ids"] = [12, 13]
    script = fabric_probe.emit_fabric_probe_script(plan)["script"]
    ns: dict[str, Any] = {}
    exec(compile(script, "<fabric_probe_test>", "exec"), ns)
    check = ns["_check_physical_die"]
    usage_error = ns["ProfilerUsageError"]

    imported = {name for name in sys.modules if name.split(".", 1)[0] == "vllm_ascend"}
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "12,13")
    assert check(0, [12, 13]) == {"physical_id": 12, "allowed": True}
    assert check(1, [12, 13]) == {"physical_id": 13, "allowed": True}
    with pytest.raises(usage_error, match="allowed physical ids"):
        check(0, [0, 1])

    # Case B: npu-smi info -m maps Chip Logic ID -> Chip Phy-ID (e.g. dual-die A3)
    npu_smi_map = "\n".join(
        [
            "NPU ID  Chip ID  Chip Logic ID  Chip Phy-ID  Chip Name",
            "7       0        0              14           Ascend910",
            "7       1        1              15           Ascend910",
        ]
    )
    smi = _posix_executable(bin_dir, "npu-smi", f"""
[ "$*" = 'info -m' ] || exit 2
printf '%s\\n' {quote(npu_smi_map)}
""")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,1")
    assert check(1, [14, 15]) == {"physical_id": 15, "allowed": True}
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "14,15")
    assert check(1, [14, 15]) == {"physical_id": 15, "allowed": True}

    # Case C: Unset ASCEND_RT_VISIBLE_DEVICES still uses npu-smi info -m
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    assert check(0, [14, 15]) == {"physical_id": 14, "allowed": True}

    # Case D: Neither ASCEND_RT_VISIBLE_DEVICES nor npu-smi nor vllm_ascend -> fails closed
    smi.unlink()
    with pytest.raises(usage_error, match="allowed physical ids"):
        check(0, [12, 13])
    assert {name for name in sys.modules if name.split(".", 1)[0] == "vllm_ascend"} == imported


# ---------------------------------------------------------------------------
# 9. A-CAL-06: idle clock source honesty, validate_clock_band(require_live_clock=True),
#              p95_us + max_us, thermal_guard brackets, campaign_diff compat + --fail-on-regression
# ---------------------------------------------------------------------------
@pytest.mark.tier1
@pytest.mark.skipif(os.name == "nt", reason="requires a POSIX executable telemetry command")
def test_a_cal_06_idle_clock_label_and_validate_clock_band_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    mapping_out = "\n".join(
        [
            "NPU ID  Chip ID  Chip Logic ID  Chip Phy-ID  Chip Name",
            "7       1        15             15           Ascend910",
        ]
    )
    common_idle_dvfs = "\n".join(
        [
            "NPU ID : 7",
            "Chip Count : 2",
            "Chip ID : 1",
            "Aicore Usage Rate(%) : 0",
            "Aicore Freq(MHZ) : 1650",
            "Aicore curFreq(MHZ) : 800",
        ]
    )
    _posix_executable(tmp_path / "bin", "npu-smi", f"""
case "$*" in
    'info -m') printf '%s\\n' {quote(mapping_out)};;
    'info -t common -i 7') printf '%s\\n' {quote(common_idle_dvfs)};;
    *) exit 2;;
esac
""")
    monkeypatch.setenv("PATH", str(tmp_path / "bin"), prepend=os.pathsep)
    mhz, source = env_fingerprint.probe_observed_clock(physical_id=15, allow_npu_smi=True)
    assert mhz == pytest.approx(1650.0)
    assert source == "configured_freq_fallback"
    assert env_fingerprint.is_live_clock_source(source) is False

    # Fail-closed validate_clock_band when require_live_clock=True
    ok, reason = env_fingerprint.validate_clock_band(
        None, nominal_clock_mhz=1650.0, require_live_clock=True
    )
    assert ok is False
    assert reason is not None and "missing" in reason


@pytest.mark.tier0
def test_a_cal_06_timing_p95_runner_max_us_and_thermal_guard_brackets() -> None:
    # 1. MeasurementProtocol._mode_summary emits p95_us and stats_us["p95"]
    samples = [float(i) for i in range(1, 101)]
    summary = timing.MeasurementProtocol._mode_summary(
        [{"median_us": 50.5, "stream_saturated_qualified": None}],
        samples,
        [1.0],
        True,
    )
    assert "p95_us" in summary
    assert summary["p95_us"] == pytest.approx(95.05, rel=1e-3)
    assert summary["stats_us"]["p95"] == summary["p95_us"]
    assert summary["stats_us"]["max"] == pytest.approx(100.0)

    empty_summary = timing.MeasurementProtocol._mode_summary([], [], [], False)
    assert empty_summary["p95_us"] == 0.0
    assert empty_summary["stats_us"]["p95"] == 0.0

    assert summary["max_us"] == 100.0
    assert summary["p99_us"] < summary["max_us"]
    assert empty_summary["max_us"] == 0.0


@pytest.mark.live_npu
@pytest.mark.skipif(sys.platform != "linux", reason="requires the Linux Ascend runtime")
def test_a_cal_06_live_runner_p95_max_and_thermal_guard_brackets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch_npu = pytest.importorskip("torch_npu")
    torch = pytest.importorskip("torch")

    torch.npu.set_device("npu:0")
    case = _make_v2_case(acq="acq-cal06", shape={"tokens": 16, "width": 64}, residency="warm_l2")
    plan = _make_v2_plan([case], plan_id="cal06-plan")
    context = {"torch_npu": torch_npu, "device": {"ordinal": 0}, "l2_bytes": 1024 * 1024}
    protocol = timing.MeasurementProtocol(timing.TorchTimingRuntime(torch))
    fp = env_fingerprint.probe_env_fingerprint(
        sku="Ascend950DT_9582",
        soc_arch="A5",
        explicit_va_commit="va-cal06",
        observed_clock_mhz=1650.0,
        clock_source="npu-smi_cur_freq_mhz",
        environ={},
    )

    bin_dir = tmp_path / "bin"
    monkeypatch.setenv("PATH", str(bin_dir), prepend=os.pathsep)

    def run_with_clock_samples(name: str, before_mhz: int, after_mhz: int) -> dict:
        marker = tmp_path / f"{name}.first-sample"
        _posix_executable(bin_dir, "npu-smi", f"""
case "$*" in
    'info -m') printf '%s\\n' 'NPU ID  Chip ID  Chip Logic ID  Chip Phy-ID  Chip Name' '0 0 0 0 Ascend950DT';;
    'info -t common -i 0')
        if [ -f {quote(str(marker))} ]; then freq={after_mhz}; else freq={before_mhz}; : > {quote(str(marker))}; fi
        printf '%s\\n' 'Chip ID : 0' 'Aicore Usage Rate(%) : 85' 'Aicore Freq(MHZ) : 1650' \
            "Aicore curFreq(MHZ) : $freq" 'Temperature(C) : 61' 'Real-time Power(W) : 265'
        ;;
    *) exit 2;;
esac
""")
        return campaign_runner.run_campaign(
            plan,
            campaign_dir=tmp_path / name,
            env_fingerprint=fp,
            executor=OperatorExecutor(torch, context),
            protocol=protocol,
            l2_bytes=context["l2_bytes"],
            nominal_clock_mhz=1650.0,
            allow_npu_smi=True,
            physical_id=0,
        )

    m_healthy = run_with_clock_samples("camp_healthy", 1650, 1645)
    entry = m_healthy["cases"][0]
    assert entry["status"] == "ok", entry
    assert entry["timer_source"] == "torch.npu.Event(enable_timing=True)"
    store = campaign_store.CampaignStore(tmp_path / "camp_healthy")
    shard = store.bucket_dir(str(fp["env_fingerprint_id"])) / entry["run_shard"]
    durations = [
        row["duration_ms"] * 1000
        for line in shard.read_text(encoding="utf-8").splitlines()
        if (row := json.loads(line))["timing_mode"] == entry["timing_mode"]
    ]
    assert len(durations) >= 20
    p95 = quantiles(durations, n=100, method="inclusive")[94]
    assert entry["p95_us"] == pytest.approx(p95, abs=0.002)
    assert entry["max_us"] == pytest.approx(max(durations), abs=0.002)
    assert entry["stats_us"]["p95"] == entry["p95_us"]
    assert entry["stats_us"]["max"] == entry["max_us"]
    assert entry["qualified"] is True
    assert entry["thermal_guard"]["schema_version"] == "mindie-thermal-guard/1"
    assert entry["thermal_guard"]["status"] == "no_throttling_observed"

    m_throttled = run_with_clock_samples("camp_throttled", 1650, 800)
    t_entry = m_throttled["cases"][0]
    assert t_entry["thermal_guard"]["status"] == "throttled_observed"
    assert t_entry["qualified"] is False
    assert "thermal_guard_throttled" in t_entry["unqualified_reasons"]
