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
  * Pure CPU execution with isolated temp paths and zero live NPU contexts.
  * Zero mindie_agent imports in src/mindie_profiler/ (ISO-02).

[Timeouts & Locks]
  Runs in < 5 s with bounded synthetic fixtures and fake OS lock doubles.

[Side-Effect Policy]
  Writes only under pytest tmp_path.
"""

from __future__ import annotations

import ast
import errno
import json
import os
import sqlite3
import sys
import tomllib
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from mindie_agent.core import process
from mindie_agent.core.outcome import OutcomeState
from mindie_agent.integrations.profiler_adapter import _sim_export_services
from mindie_agent.profiler.analyze import advisor_rules, report_sections
from mindie_agent.profiler.analyze.accounting import account_window
from mindie_agent.profiler.analyze.analyze import analyze_profile
from mindie_agent.profiler.bench import (
    campaign_diff,
    campaign_runner,
    env_fingerprint,
    fabric_probe,
    fabric_probe_fit,
    timing,
)
from mindie_agent.profiler.bench.subgraph_runtime import OperatorExecutor
from mindie_agent.profiler.capture import cann_abi, native_capture_shm
from mindie_agent.profiler.sim_export import sim_bridge, use_sim_export_services
from mindie_agent.profiler.sources import _host_exec, storage_locks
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
    _CampaignProtocol,
    _make_v2_case,
    _make_v2_plan,
)
from tests.profiler.test_bench_operators import FakeBackend
from tests.profiler.test_sim_bridge_anti_two_skin import _complete_raw_capture

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_fake_cann_install(root: Path, *, version: str = "9.2.1") -> cann_abi.Cann9Installation:
    arch_dir = root / "aarch64-linux"
    return cann_abi.Cann9Installation(
        cann_root=root,
        arch_dir=arch_dir,
        arch="aarch64",
        version=version,
        major_version=9,
        minor_version=2,
        innerversion="V100R001C12",
        acl_include_dir=arch_dir / "include",
        mspti_include_dir=root / "tools" / "mspti" / "include",
        libascendcl_so=arch_dir / "lib64" / "libascendcl.so",
        libmsprofiler_so=arch_dir / "lib64" / "libmsprofiler.so",
        libmspti_so=root / "tools" / "mspti" / "lib64" / "libmspti.so",
        msprof_bin=root / "tools" / "profiler" / "bin" / "msprof",
    )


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
@pytest.mark.tier0
def test_a_dfx_06_cann_abi_cache_key_rpath_compiler_fallback_and_lock_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    inst_a = _make_fake_cann_install(tmp_path / "cann_a")
    inst_b = _make_fake_cann_install(tmp_path / "cann_b")
    src_bytes = b"int shim(void) { return 0; }"

    # rpath must enter cache key even when version/innerversion/arch/source match
    key_a = cann_abi.compute_shim_cache_key(inst_a, src_bytes)
    key_b = cann_abi.compute_shim_cache_key(inst_b, src_bytes)
    assert key_a != key_b

    # resolved compiler identity must enter cache key
    key_gcc = cann_abi.compute_shim_cache_key(inst_a, src_bytes, compiler="gcc")
    key_clang = cann_abi.compute_shim_cache_key(inst_a, src_bytes, compiler="clang")
    assert key_gcc != key_clang

    # ("gcc", "cc", "clang") fallback when gcc/cc absent
    def _fake_which(name: str) -> str | None:
        return "/usr/bin/clang" if name == "clang" else None

    monkeypatch.setattr(_host_exec, "which_native", _fake_which)
    assert cann_abi.resolve_shim_compiler("gcc") == "/usr/bin/clang"

    # Bounded lock timeout cap is 60.0s (and respected when caller gives timeout_s=120.0)
    assert getattr(cann_abi, "SHIM_BUILD_LOCK_TIMEOUT_S", None) == 60.0
    seen_timeouts: list[float] = []
    real_lock = cann_abi.exclusive_lock

    def _spy_lock(path: Any, *, blocking: bool = True, require_os: bool = False, timeout_s: float = 10.0) -> Any:
        if blocking:
            seen_timeouts.append(float(timeout_s))
        return real_lock(path, blocking=blocking, require_os=require_os, timeout_s=timeout_s)

    def _fake_run_compiler(spec: process.ProcessSpec) -> process.ProcessOutcome:
        out_path = Path(spec.argv[spec.argv.index("-o") + 1])
        out_path.write_bytes(b"\x7fELF-compiled")
        return process.ProcessOutcome(OutcomeState.SUCCEEDED, 0, b"", b"", False, False, False, False, 0.0)

    monkeypatch.setattr(cann_abi, "exclusive_lock", _spy_lock)
    monkeypatch.setattr(cann_abi, "run_owned", _fake_run_compiler)
    so_path = cann_abi.ensure_capture_shim_binary(
        inst_a, cache_root=tmp_path / "cache", timeout_s=120.0
    )
    assert so_path.is_file()
    assert seen_timeouts and seen_timeouts[-1] == 60.0


class _NtOsProxy:
    """Delegate all attributes to ``os`` except ``name == 'nt'`` without mutating global ``os``."""

    name = "nt"

    def __getattr__(self, item: str) -> Any:
        return getattr(os, item)


@pytest.mark.tier0
def test_a_dfx_06_storage_locks_win11_empty_file_growth_and_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    observed_sizes_at_lock: list[int] = []
    should_contend = [False]

    fake_msvcrt = ModuleType("msvcrt")
    fake_msvcrt.LK_LOCK = 1  # type: ignore[attr-defined]
    fake_msvcrt.LK_NBLCK = 2  # type: ignore[attr-defined]
    fake_msvcrt.LK_UNLCK = 3  # type: ignore[attr-defined]

    def _fake_locking(fd: int, mode: int, nbytes: int) -> None:
        if mode != fake_msvcrt.LK_UNLCK:  # type: ignore[attr-defined]
            size = os.fstat(fd).st_size
            observed_sizes_at_lock.append(size)
            assert size >= 1, f"Win11 msvcrt.locking called on empty 0-byte file (size={size})"
            if should_contend[0]:
                raise OSError(errno.EACCES, "Permission denied")

    fake_msvcrt.locking = _fake_locking  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "msvcrt", fake_msvcrt)
    monkeypatch.setattr(storage_locks, "os", _NtOsProxy())

    # Direct try_lock_fd on an externally created empty 0-byte file must grow to >= 1 byte first
    empty_lock = tmp_path / "empty_direct.lock"
    empty_lock.write_bytes(b"")
    fd = os.open(str(empty_lock), os.O_RDWR)
    try:
        assert storage_locks.try_lock_fd(fd) is True
        assert observed_sizes_at_lock[-1] >= 1
        storage_locks.unlock_fd(fd)
    finally:
        os.close(fd)

    # exclusive_lock with timeout_s raises ProfilerLockTimeoutError on contention
    should_contend[0] = True
    contended_lock = tmp_path / "win11_contended.lock"
    with (
        pytest.raises(ProfilerLockTimeoutError),
        storage_locks.exclusive_lock(contended_lock, blocking=True, require_os=True, timeout_s=0.05),
    ):
        pytest.fail("must not enter locked body on Win11 contention")


@pytest.mark.tier0
def test_a_dfx_06_native_capture_shm_win11_cdll_none_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MINDIE_CAPTURE_SHM_PATH", "/tmp/fake_win11.shm")
    monkeypatch.setattr(native_capture_shm, "_STEP_FN_RESOLVED", False)
    monkeypatch.setattr(native_capture_shm, "_STEP_FN", None)
    monkeypatch.setattr(native_capture_shm, "os", _NtOsProxy())

    def _win11_cdll(name: Any, *args: Any, **kwargs: Any) -> Any:
        if name is None:
            raise TypeError("expected string or bytes-like object, got 'NoneType'")
        raise OSError("unexpected")

    monkeypatch.setattr(native_capture_shm.ctypes, "CDLL", _win11_cdll)
    assert native_capture_shm.mark_capture_step() is False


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
@pytest.mark.tier0
def test_a_cal_05_fabric_probe_check_physical_die_decoupled_from_vllm_ascend(
    monkeypatch: pytest.MonkeyPatch,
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

    # Block vllm_ascend to simulate MindIE-LLM / SGLang / bare CANN host
    monkeypatch.setitem(sys.modules, "vllm_ascend", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "vllm_ascend.platform", None)  # type: ignore[arg-type]

    # Case A: ASCEND_RT_VISIBLE_DEVICES resolves physical die without vllm_ascend or npu-smi
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "12,13")
    unavailable = process.ProcessOutcome(OutcomeState.FAILED, 1, b"", b"no npu-smi",
                                         False, False, False, False, 0.0)
    monkeypatch.setattr(process, "run_owned", lambda _spec: unavailable)
    assert check(0, [12, 13]) == {"physical_id": 12, "allowed": True}
    assert check(1, [12, 13]) == {"physical_id": 13, "allowed": True}
    with pytest.raises(Exception, match="allowed physical ids"):
        check(0, [0, 1])

    # Case B: npu-smi info -m maps Chip Logic ID -> Chip Phy-ID (e.g. dual-die A3)
    npu_smi_map = "\n".join(
        [
            "NPU ID  Chip ID  Chip Logic ID  Chip Phy-ID  Chip Name",
            "7       0        0              14           Ascend910",
            "7       1        1              15           Ascend910",
        ]
    )
    def _mapped_smi(spec: process.ProcessSpec) -> process.ProcessOutcome:
        assert spec.argv == ("npu-smi", "info", "-m")
        return process.ProcessOutcome(OutcomeState.SUCCEEDED, 0, npu_smi_map.encode(), b"",
                                      False, False, False, False, 0.0)

    monkeypatch.setattr(process, "run_owned", _mapped_smi)
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,1")
    assert check(1, [14, 15]) == {"physical_id": 15, "allowed": True}
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "14,15")
    assert check(1, [14, 15]) == {"physical_id": 15, "allowed": True}

    # Case C: Unset ASCEND_RT_VISIBLE_DEVICES still uses npu-smi info -m
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    assert check(0, [14, 15]) == {"physical_id": 14, "allowed": True}

    # Case D: Neither ASCEND_RT_VISIBLE_DEVICES nor npu-smi nor vllm_ascend -> fails closed
    monkeypatch.setattr(process, "run_owned", lambda _spec: unavailable)
    with pytest.raises(Exception, match="allowed physical ids"):
        check(0, [12, 13])


# ---------------------------------------------------------------------------
# 9. A-CAL-06: idle clock source honesty, validate_clock_band(require_live_clock=True),
#              p95_us + max_us, thermal_guard brackets, campaign_diff compat + --fail-on-regression
# ---------------------------------------------------------------------------
@pytest.mark.tier0
def test_a_cal_06_idle_clock_label_and_validate_clock_band_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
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
    monkeypatch.setattr(
        env_fingerprint,
        "_bounded_run",
        lambda cmd, *, cwd=None: mapping_out if tuple(cmd) == ("npu-smi", "info", "-m") else common_idle_dvfs,
    )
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
def test_a_cal_06_timing_p95_runner_max_us_and_thermal_guard_brackets(tmp_path: Path) -> None:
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

    # 2. campaign_runner fixes stats_us["max"] = max_us (not p99_us) & wires thermal_guard brackets
    class _DistinctTailProtocol(_CampaignProtocol):
        def run(self, enqueue: Any, *, case_id: str = "case", **_kwargs: Any) -> dict[str, Any]:
            enqueue()
            return {
                "schema": "mindie-bench-timing/1",
                "case_id": case_id,
                "qualified": True,
                "timer_source": "torch.npu.Event(enable_timing=True)",
                "minimum_ms": 0.010,
                "median_ms": 0.020,
                "modes": {
                    "eager": {
                        "qualified": True,
                        "min_us": 10.0,
                        "minimum_us": 10.0,
                        "median_us": 20.0,
                        "p50_us": 20.0,
                        "p90_us": 40.0,
                        "p95_us": 45.0,
                        "p99_us": 50.0,
                        "max_us": 75.0,
                        "iqr_us": 5.0,
                        "cv_pct": 2.0,
                        "repeat_count": 10,
                        "trials": [{"repeats_us": [20.0]}],
                    }
                },
            }

    backend = FakeBackend()
    case = _make_v2_case(acq="acq-cal06", shape={"tokens": 16, "width": 64})
    plan = _make_v2_plan([case], plan_id="cal06-plan")
    fp = env_fingerprint.probe_env_fingerprint(
        sku="Ascend950DT_9582",
        soc_arch="A5",
        explicit_va_commit="va-cal06",
        observed_clock_mhz=1650.0,
        clock_source="npu-smi_cur_freq_mhz",
        environ={},
    )

    # Healthy thermal bracket
    healthy_reads = iter(
        [
            {"device_id": 0, "freq_mhz": 1650.0, "temp_c": 58.0, "power_w": 240.0},
            {"device_id": 0, "freq_mhz": 1645.0, "temp_c": 61.0, "power_w": 265.0},
        ]
    )
    m_healthy = campaign_runner.run_campaign(
        plan,
        campaign_dir=tmp_path / "camp_healthy",
        env_fingerprint=fp,
        executor=OperatorExecutor(backend.torch, backend.context()),
        protocol=_DistinctTailProtocol(),
        l2_bytes=1024,
        nominal_clock_mhz=1650.0,
        telemetry_probe=lambda _phy: next(healthy_reads, None),
    )
    entry = m_healthy["cases"][0]
    assert entry["p95_us"] == pytest.approx(45.0)
    assert entry["max_us"] == pytest.approx(75.0)
    assert entry["stats_us"]["p95"] == pytest.approx(45.0)
    assert entry["stats_us"]["max"] == pytest.approx(75.0)  # must NOT be p99_us (50.0)
    assert entry["qualified"] is True
    assert entry["thermal_guard"]["schema_version"] == "mindie-thermal-guard/1"
    assert entry["thermal_guard"]["status"] == "no_throttling_observed"

    # Throttled thermal bracket disqualifies the slice
    throttled_reads = iter(
        [
            {"device_id": 0, "freq_mhz": 1650.0, "temp_c": 70.0, "power_w": 300.0},
            {"device_id": 0, "freq_mhz": 800.0, "temp_c": 89.0, "power_w": 360.0},
        ]
    )
    m_throttled = campaign_runner.run_campaign(
        plan,
        campaign_dir=tmp_path / "camp_throttled",
        env_fingerprint=fp,
        executor=OperatorExecutor(backend.torch, backend.context()),
        protocol=_DistinctTailProtocol(),
        l2_bytes=1024,
        nominal_clock_mhz=1650.0,
        telemetry_probe=lambda _phy: next(throttled_reads, None),
    )
    t_entry = m_throttled["cases"][0]
    assert t_entry["thermal_guard"]["status"] == "throttled_observed"
    assert t_entry["qualified"] is False
    assert "thermal_guard_throttled" in t_entry["unqualified_reasons"]


@pytest.mark.tier1
def test_a_cal_06_campaign_diff_p95_sku_clock_compat_and_fail_on_regression(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    backend = FakeBackend()
    case = _make_v2_case(acq="acq-diff06", shape={"tokens": 16, "width": 64})
    plan = _make_v2_plan([case], plan_id="diff06-plan")
    camp_dir = tmp_path / "diff_store"

    def _seed(sku: str, va: str, lat: float, clock_mhz: float) -> str:
        fp = env_fingerprint.probe_env_fingerprint(
            sku=sku,
            soc_arch=env_fingerprint.infer_soc_arch(sku),
            explicit_va_commit=va,
            observed_clock_mhz=clock_mhz,
            clock_source="npu-smi_cur_freq_mhz",
            environ={},
        )
        campaign_runner.run_campaign(
            plan,
            campaign_dir=camp_dir,
            env_fingerprint=fp,
            executor=OperatorExecutor(backend.torch, backend.context()),
            protocol=_CampaignProtocol(repeat_us=lat),
            l2_bytes=1024,
            nominal_clock_mhz=clock_mhz,
        )
        return str(fp["env_fingerprint_id"])

    base_id = _seed("Ascend950DT_9582", "va-base", 40.0, 1650.0)
    cand_reg_id = _seed("Ascend950DT_9582", "va-reg", 55.0, 1650.0)
    cand_fast_id = _seed("Ascend950DT_9582", "va-fast", 30.0, 1650.0)
    cand_other_sku_id = _seed("Ascend910B4", "va-a2", 40.0, 1650.0)
    cand_drift_clk_id = _seed("Ascend950DT_9582", "va-lowclk", 40.0, 1200.0)

    # 1. p95_us and max_us surfaced in diff kernel rows
    diff_reg = campaign_diff.diff_buckets(camp_dir, base=base_id, cand=cand_reg_id)
    assert diff_reg["compared_count"] == 1
    k0 = diff_reg["kernels"][0]
    assert k0["base_p95_us"] is not None
    assert k0["cand_p95_us"] is not None
    assert k0["base_max_us"] is not None
    assert k0["cand_max_us"] is not None
    assert diff_reg["compatibility"]["compatible"] is True

    # 2. SKU mismatch flagged & skipped
    diff_sku = campaign_diff.diff_buckets(camp_dir, base=base_id, cand=cand_other_sku_id)
    assert diff_sku["compatibility"]["sku_compatible"] is False
    assert diff_sku["compatibility"]["compatible"] is False
    assert diff_sku["compared_count"] == 0
    assert diff_sku["skipped_incompatible_count"] == 1
    assert "sku_mismatch" in diff_sku["skipped_incompatible"][0]["reason"]

    # 3. Clock-band mismatch flagged & skipped
    diff_clk = campaign_diff.diff_buckets(camp_dir, base=base_id, cand=cand_drift_clk_id)
    assert diff_clk["compatibility"]["clock_band_compatible"] is False
    assert diff_clk["compatibility"]["compatible"] is False
    assert diff_clk["compared_count"] == 0
    assert diff_clk["skipped_incompatible_count"] == 1
    assert "clock_band_mismatch" in diff_clk["skipped_incompatible"][0]["reason"]

    # 4. --fail-on-regression exits 4 on regression, 0 on speedup, 0 when flag omitted
    rc_reg = campaign_diff.main(
        ["--campaign-dir", str(camp_dir), "--base", base_id, "--cand", cand_reg_id, "--fail-on-regression"]
    )
    capsys.readouterr()
    assert rc_reg == 4

    rc_fast = campaign_diff.main(
        ["--campaign-dir", str(camp_dir), "--base", base_id, "--cand", cand_fast_id, "--fail-on-regression"]
    )
    capsys.readouterr()
    assert rc_fast == 0

    rc_default = campaign_diff.main(
        ["--campaign-dir", str(camp_dir), "--base", base_id, "--cand", cand_reg_id]
    )
    capsys.readouterr()
    assert rc_default == 0
