# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock real-artifact & CLI tests for ``mindie profiler op-pipe`` (Slice 02 veto suite)."""

from __future__ import annotations

import json
import os
import sqlite3
import stat
import struct
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from mindie_agent.cli.main import main as mindie_main
from mindie_agent.contracts.kernel import Lane
from mindie_agent.contracts.op_pipe import (
    CYCLE_TIMER_24B_META_SCHEMA,
    OP_PIPE_RECEIPT_SCHEMA,
    OP_PIPE_SCHEMA,
    MetricValue,
    metric_from_number,
    metric_not_applicable,
    metric_unobserved,
)
from mindie_agent.profiler.analyze.cycle_ring import _ENGINE_COUNT, _HEADER, _SLOT, SYSTEM_CYCLE_HZ
from mindie_agent.profiler.op_pipe import (
    CycleFormatMismatchError,
    analyze_biu_db,
    analyze_biu_profile_dir,
    analyze_cycle_artifact,
    analyze_npu_rep,
    analyze_pipe_ablation_v2,
    collect_npu_compute,
    validate_pmu_correlation_scope,
)
from mindie_agent.profiler.sources.op_pipe_sources import CYCLE_TIMER_24B_STRUCT


def _write_biu_db(
    path: Path,
    rows: list[tuple[int, str, int, str, int | None, int, int | None]],
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    try:
        conn.execute(
            "CREATE TABLE BiuInstrStatus ("
            "group_id INTEGER, core_type TEXT, block_id INTEGER, instruction TEXT, "
            "timestamp INTEGER, duration INTEGER, checkpoint_info INTEGER)"
        )
        conn.executemany("INSERT INTO BiuInstrStatus VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
        conn.commit()
    finally:
        conn.close()
    return path


def _write_strict_biu_profile_dir(
    root: Path,
    *,
    db_rows: list[tuple[int, str, int, str, int, int, int | None]],
    trace_events: list[dict[str, object]],
    device: int = 0,
    cann_version: str = "9.3.0",
    hwts_freq_mhz: float = 1000.0,
) -> Path:
    dev_dir = root / f"device_{device}"
    _write_biu_db(dev_dir / "sqlite" / "biu_perf.db", db_rows)
    (dev_dir / f"info.json.{device}").write_text(
        json.dumps({"cannVersion": cann_version, "DeviceInfo": [{"id": device, "hwts_frequency": hwts_freq_mhz}]}),
        encoding="utf-8",
    )
    out_dir = root / "mindstudio_profiler_output"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "msprof_0.json").write_text(json.dumps(trace_events), encoding="utf-8")
    return root


def _build_valid_mcr1_32b_binary(*, capacity: int = 8) -> bytes:
    """Construct a real valid 96-lane MCR1 32B binary buffer."""
    chunks: list[bytes] = []
    for index in range(_ENGINE_COUNT):
        group = index // 3
        role = index % 3
        count = 2 if index == 0 else 0
        header = _HEADER.pack(
            b"MCR1",
            1,
            0,  # rank
            group,
            role,
            index,
            0,  # coarse mode
            capacity,
            count,
            0,  # dropped
            SYSTEM_CYCLE_HZ,
            7,  # launch_id
            1000,  # begin_tick
            5000,  # end_tick
        )
        slots = bytearray(capacity * _SLOT.size)
        if count == 2:
            _SLOT.pack_into(slots, 0, 1000, 3000, 0, 0, 0, 0)  # work
            _SLOT.pack_into(slots, _SLOT.size, 3000, 4000, 0, 1, 0, 1)  # wait
        chunks.append(header + bytes(slots))
    return b"".join(chunks)


def _build_24b_binary(records: list[tuple[int, int, int, int, int]]) -> bytes:
    return b"".join(CYCLE_TIMER_24B_STRUCT.pack(*row) for row in records)


@pytest.mark.tier0
def test_metric_value_enforces_four_explicit_states() -> None:
    pos = metric_from_number(
        "pipe.cube",
        0.75,
        source="biu_perf.db",
        tool_version="cann-9.3.0",
        raw_unit="ns",
        normalized_unit="ratio",
        sampling_scope="expected_lanes_complete",
    )
    assert pos.state == "value" and pos.value == 0.75

    zero = metric_from_number(
        "pipe.vec",
        0.0,
        source="biu_perf.db",
        tool_version="cann-9.3.0",
        raw_unit="ns",
        normalized_unit="ratio",
        sampling_scope="expected_lanes_complete",
    )
    assert zero.state == "measured_zero" and zero.value == 0.0

    unobs = metric_unobserved(
        "pipe.mte2",
        source="biu_perf.db",
        tool_version="cann-9.3.0",
        raw_unit="ns",
        normalized_unit="ratio",
        sampling_scope="partial_expected_lanes",
        missing_reason="missing_expected_lanes:0:aiv0",
    )
    assert unobs.state == "unobserved" and unobs.value is None

    na = metric_not_applicable(
        "ablation.mte1.delta_drop_us",
        source="pipe_ablation",
        tool_version="mindie-5pipe-ablation/2",
        raw_unit="us",
        normalized_unit="us",
        sampling_scope="per_pipe_ablation",
        missing_reason="mte1_not_ablatable_by_5pipe_macros",
    )
    assert na.state == "not_applicable" and na.value is None

    with pytest.raises(ValueError, match="measured_zero"):
        MetricValue(
            name="bad",
            state="value",
            value=0.0,
            source="s",
            tool_version="1",
            raw_unit="us",
            normalized_unit="us",
            sampling_scope="scope",
        )
    with pytest.raises(ValueError, match="value=None"):
        MetricValue(
            name="bad",
            state="unobserved",
            value=0.0,
            source="s",
            tool_version="1",
            raw_unit="us",
            normalized_unit="us",
            sampling_scope="scope",
            missing_reason="missing",
        )


@pytest.mark.tier1
def test_veto_biu_missing_expected_lane_strict_and_summary_modes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Slice 02 Veto #1: missing expected lane NEVER zero-fills occupancy and returns attribution_unknown (exit 3)."""
    prof_dir = _write_strict_biu_profile_dir(
        tmp_path / "PROF_strict",
        db_rows=[(0, "aic", 1, "CUBE", 1000, 400, None)],
        trace_events=[
            {"pid": 10, "tid": 0, "ph": "M", "name": "process_name", "args": {"name": "Biu Perf"}},
            {"pid": 10, "tid": 0, "ph": "M", "name": "process_labels", "args": {"labels": "NPU 0"}},
            {"pid": 10, "tid": 1, "ph": "M", "name": "thread_name", "args": {"name": "Group0-aic"}},
            {
                "pid": 10,
                "tid": 1,
                "ph": "X",
                "name": "CUBE",
                "ts": "10.000",
                "dur": 0.4,
                "args": {"Core Type": "aic", "Block Id": 1},
            },
        ],
    )

    # Complete when only 0:aic is expected:
    ok_res = analyze_biu_profile_dir(
        prof_dir,
        device=0,
        expected_lanes=(Lane(0, "aic"),),
        window_ns=(10_000, 11_000),
    )
    assert ok_res.verdict == "pass"
    assert ok_res.missing_expected_lanes == ()
    assert ok_res.pipes[0].occupancy.state == "value"
    assert ok_res.pipes[0].occupancy.value == pytest.approx(0.4)

    # Missing expected lane 0:aiv0 MUST fail strict attribution and leave complete occupancy unobserved:
    missing_res = analyze_biu_profile_dir(
        prof_dir,
        device=0,
        expected_lanes=(Lane(0, "aic"), Lane(0, "aiv0")),
        window_ns=(10_000, 11_000),
    )
    assert missing_res.verdict == "attribution_unknown"
    assert missing_res.status == "missing_expected_lanes"
    assert missing_res.missing_expected_lanes == ("0:aiv0",)
    assert missing_res.pipes[0].occupancy.state == "unobserved"
    assert missing_res.pipes[0].occupancy.value is None
    assert missing_res.pipes[0].observed_subset_occupancy is not None
    assert missing_res.pipes[0].observed_subset_occupancy.sampling_scope == "observed_biu_subset_only"

    # Also verify via CLI on bare --biu-db with --expected-lane:
    db_path = prof_dir / "device_0" / "sqlite" / "biu_perf.db"
    rc = mindie_main(
        [
            "profiler",
            "op-pipe",
            "--biu-db",
            str(db_path),
            "--expected-lane",
            "0:aic",
            "--expected-lane",
            "0:aiv0",
            "--json",
        ]
    )
    out = capsys.readouterr().out
    assert rc == 3, out
    payload = json.loads(out)
    assert payload["schema_version"] == OP_PIPE_SCHEMA
    assert payload["ok"] is False
    assert payload["verdict"] == "attribution_unknown"
    assert payload["biu_perf"]["missing_expected_lanes"] == ["0:aiv0"]
    assert payload["biu_perf"]["pipes"][0]["occupancy"]["state"] == "unobserved"
    assert payload["biu_perf"]["pipes"][0]["occupancy"]["value"] is None


@pytest.mark.tier1
def test_biu_rejects_global_task_id_only_pmu_correlation_and_row_cap(tmp_path: Path) -> None:
    db_path = _write_biu_db(
        tmp_path / "biu_perf.db",
        [
            (0, "aic", 0, "CUBE", 1000, 200, None),
            (0, "aic", 0, "MTE2", 1050, 250, None),
            (0, "aiv0", 1, "VEC", 1100, 150, None),
        ],
    )
    bad_pmu = validate_pmu_correlation_scope(["globalTaskId"])
    assert bad_pmu.ok is False and bad_pmu.global_task_id_only_rejected is True

    res_bad = analyze_biu_db(db_path, pmu_join_keys=["globalTaskId"])
    assert res_bad.verdict == "attribution_unknown"
    assert res_bad.status == "invalid_pmu_correlation"

    res_good = analyze_biu_db(
        db_path,
        expected_lanes=(Lane(0, "aic"), Lane(0, "aiv0")),
        pmu_join_keys=["worker", "capture_window", "device", "stream", "task_id", "order", "time_interval"],
    )
    assert res_good.verdict == "pass"
    assert res_good.pmu_correlation is not None and res_good.pmu_correlation.ok is True

    # Row limit overflow fails closed instead of silently truncating.
    overflow = analyze_biu_db(db_path, max_rows=2)
    assert overflow.verdict == "fail"
    assert "row_limit_exceeded" in overflow.error


@pytest.mark.tier1
def test_veto_cycle_ring_24b_vs_32b_strict_separation_and_confusion_rejection(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Slice 02 Veto #2: 24B cycle_timer.hpp and 32B MCR1 are strictly separated and confusion is rejected."""
    mcr1_bin = tmp_path / "ring_32b.bin"
    mcr1_bin.write_bytes(_build_valid_mcr1_32b_binary())

    timer_24b_bin = tmp_path / "timer_24b.bin"
    # Lane 0: WORK [100, 300), WAIT [300, 400), ASYNC [400, 700), plus 1 empty slot (records_per_lane=4).
    # Lane 1: WORK [100, 500), plus 3 empty slots.
    lane0_recs = [
        (100, 300, 0, 0, 0),  # WORK
        (300, 400, 0, 1, 0),  # WAIT
        (400, 700, 1, 2, 0),  # ASYNC (must remain async, never fabricated submit+drain!)
        (0, 0, 0, 0, 0),
    ]
    lane1_recs = [
        (100, 500, 0, 0, 1),
        (0, 0, 0, 0, 0),
        (0, 0, 0, 0, 0),
        (0, 0, 0, 0, 0),
    ]
    timer_24b_bin.write_bytes(_build_24b_binary(lane0_recs + lane1_recs))

    meta_path = tmp_path / "timer_24b_meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "schema": CYCLE_TIMER_24B_META_SCHEMA,
                "cycle_hz": SYSTEM_CYCLE_HZ,
                "rank": 0,
                "launch_id": 11,
                "records_per_lane": 4,
                "expected_lanes": [0, 1],
                "valid_counts_by_lane": {"0": 3, "1": 1},
                "dropped_counts_by_lane": {"0": 0, "1": 0},
            }
        ),
        encoding="utf-8",
    )

    # Positive 32B MCR1 decode:
    res_32 = analyze_cycle_artifact(mcr1_bin, cycle_format="mcr1_32b")
    assert res_32.format_kind == "mcr1_32b"
    assert res_32.verdict == "pass"
    assert res_32.truncation_verifiable is True

    # Positive 24B decode with sidecar:
    res_24 = analyze_cycle_artifact(timer_24b_bin, cycle_format="timer_24b", meta_path=meta_path)
    assert res_24.format_kind == "timer_24b"
    assert res_24.verdict == "pass"
    assert res_24.completeness == "complete"
    assert res_24.truncation_verifiable is True
    assert res_24.overflow_detected is False
    phase_by_id = {p.phase_id: p for p in res_24.phases}
    assert phase_by_id[1].async_ticks.value == 300
    assert phase_by_id[1].work_ticks.state == "measured_zero"
    assert res_24.aic_aiv_work_overlap_ticks.state == "not_applicable"

    # Confusion Veto A: 32B MCR1 binary fed to 24B decoder MUST FAIL!
    with pytest.raises(CycleFormatMismatchError, match="MCR1"):
        analyze_cycle_artifact(mcr1_bin, cycle_format="timer_24b")

    # Confusion Veto B: 24B binary fed to 32B decoder MUST FAIL!
    with pytest.raises(CycleFormatMismatchError, match="MCR1"):
        analyze_cycle_artifact(timer_24b_bin, cycle_format="mcr1_32b")

    # Confusion Veto C: Raw untyped 24B binary in auto mode WITHOUT sidecar MUST FAIL!
    with pytest.raises(CycleFormatMismatchError, match="format_mismatch"):
        analyze_cycle_artifact(timer_24b_bin, cycle_format="auto")

    # Confusion Veto D: 32B MCR1 binary in auto mode WITH 24B sidecar MUST FAIL!
    with pytest.raises(CycleFormatMismatchError, match="MCR1"):
        analyze_cycle_artifact(mcr1_bin, cycle_format="auto", meta_path=meta_path)

    # Confusion Veto E: Raw 32B slot records (96B = divisible by both 24 and 32!) fed to 24B decoder MUST FAIL!
    raw_32b_slots = tmp_path / "stripped_32b_slots.bin"
    raw_32b_slots.write_bytes(
        b"".join(
            struct.pack("<QQ4I", 10_000 + i * 500, 10_200 + i * 500, i, 2, 99, i)
            for i in range(3)
        )
    )
    with pytest.raises(CycleFormatMismatchError, match="format_mismatch"):
        analyze_cycle_artifact(raw_32b_slots, cycle_format="timer_24b")

    # Confusion Veto F: JSON cross-format mismatch (24B JSON -> mcr1_32b, MCR1 JSON -> timer_24b) MUST FAIL!
    json_24b = tmp_path / "timer_24b.json"
    json_24b.write_text(
        json.dumps([{"start_tick": 100, "end_tick": 200, "phase_id": 0, "kind_id": 0, "lane_id": 0}]),
        encoding="utf-8",
    )
    with pytest.raises(CycleFormatMismatchError, match="format_mismatch"):
        analyze_cycle_artifact(json_24b, cycle_format="mcr1_32b")

    json_hybrid = tmp_path / "hybrid.json"
    json_hybrid.write_text(
        json.dumps([{"start_tick": 100, "end_tick": 200, "phase_id": 0, "kind_id": 0, "lane_id": 0, "token": 1}]),
        encoding="utf-8",
    )
    with pytest.raises(CycleFormatMismatchError, match="32B MCR1"):
        analyze_cycle_artifact(json_hybrid, cycle_format="timer_24b")

    # CLI veto check for 32B binary passed to --cycle-format timer_24b --json:
    rc = mindie_main(["profiler", "op-pipe", "--cycle-ring", str(mcr1_bin), "--cycle-format", "timer_24b", "--json"])
    out = capsys.readouterr().out
    assert rc == 1
    err_doc = json.loads(out)
    assert err_doc["error_code"] == "OP_PIPE_SCHEMA_ERROR"

    # Missing expected lane on 24B timer -> attribution_unknown:
    missing_lane_res = analyze_cycle_artifact(timer_24b_bin, cycle_format="timer_24b", expected_lanes=(0, 1, 2))
    assert missing_lane_res.verdict == "attribution_unknown"
    assert missing_lane_res.missing_expected_lanes == (2,)
    assert missing_lane_res.truncation_verifiable is False

    # Overflow in 24B sidecar -> fail:
    overflow_meta = tmp_path / "overflow_meta.json"
    overflow_meta.write_text(
        json.dumps(
            {
                "schema": CYCLE_TIMER_24B_META_SCHEMA,
                "cycle_hz": SYSTEM_CYCLE_HZ,
                "rank": 0,
                "launch_id": 11,
                "records_per_lane": 4,
                "expected_lanes": [0, 1],
                "valid_counts_by_lane": {"0": 3, "1": 1},
                "dropped_counts_by_lane": {"0": 2, "1": 0},
            }
        ),
        encoding="utf-8",
    )
    ov_res = analyze_cycle_artifact(timer_24b_bin, cycle_format="timer_24b", meta_path=overflow_meta)
    assert ov_res.overflow_detected is True
    assert ov_res.verdict == "fail"


@pytest.mark.tier0
def test_pipe_ablation_preserves_signed_negative_deltas_and_forbids_additive_overlap(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ab_path = tmp_path / "ablation.json"
    ab_path.write_text(
        json.dumps(
            {
                "samples": [
                    {"pipe": "baseline", "median_us": 100.0, "samples_us": [99.0, 100.0, 101.0]},
                    {"pipe": "drop_mte2", "median_us": 60.0, "samples_us": [59.0, 60.0, 61.0]},
                    {"pipe": "drop_cube", "median_us": 115.0, "samples_us": [114.0, 115.0, 116.0]},
                    {"pipe": "drop_vec", "median_us": 100.0, "samples_us": [100.0, 100.0, 100.0]},
                ]
            }
        ),
        encoding="utf-8",
    )
    res = analyze_pipe_ablation_v2(ab_path)
    assert res.verdict == "pass"
    assert res.overlap_derivable_from_ablation is False
    by_pipe = {row.pipe: row for row in res.pipes}

    # Positive exposed drop:
    assert by_pipe["mte2"].delta_drop.value == pytest.approx(40.0)
    assert by_pipe["mte2"].slower_when_ablated is False

    # Signed negative drop (NEVER clamped to 0!):
    assert by_pipe["cube"].delta_drop.value == pytest.approx(-15.0)
    assert by_pipe["cube"].signed_delta_share.value == pytest.approx(-0.15)
    assert by_pipe["cube"].slower_when_ablated is True
    assert any(h.code == "NEGATIVE_ABLATION_DELTA" and h.bottleneck_pipe == "cube" for h in res.hints)

    # Exact measured zero:
    assert by_pipe["vec"].delta_drop.state == "measured_zero"
    assert by_pipe["vec"].delta_drop.value == 0.0

    # Non-ablatable MTE1 and unmeasured fixpipe/mte3 explicitly typed:
    assert [m.name for m in res.non_ablatable_pipes] == ["ablation.mte1.delta_drop_us"]
    assert res.non_ablatable_pipes[0].state == "not_applicable"
    unobs_names = {m.name for m in res.unobserved_pipes}
    assert unobs_names == {"ablation.fixpipe.delta_drop_us", "ablation.mte3.delta_drop_us"}
    assert all(m.state == "unobserved" and m.value is None for m in res.unobserved_pipes)

    # Verify CLI --output writes full report and emits bounded receipt without overlap_ratio:
    out_file = tmp_path / "ablation_report.json"
    rc = mindie_main(["profiler", "op-pipe", "--ablation-json", str(ab_path), "--output", str(out_file), "--json"])
    stdout_doc = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert stdout_doc["schema_version"] == OP_PIPE_RECEIPT_SCHEMA
    assert stdout_doc["output"] == str(out_file)
    assert stdout_doc["summary"]["overlap_derivable_from_ablation"] is False
    full_doc = json.loads(out_file.read_text(encoding="utf-8"))
    assert full_doc["schema_version"] == OP_PIPE_SCHEMA
    assert "overlap_ratio" not in full_doc["pipe_ablation"]


@pytest.mark.tier1
def test_npu_rep_unpacked_dir_isolates_subresults_and_normalizes_na_and_units(tmp_path: Path) -> None:
    rep_dir = tmp_path / "unpacked_rep"
    (rep_dir / "sub_0").mkdir(parents=True)
    (rep_dir / "sub_1").mkdir(parents=True)
    (rep_dir / "HardwareInfo.jsonl").write_text(json.dumps({"soc": "Ascend950DT_9582", "tool_version": "npu-compute-9.3"}) + "\n", encoding="utf-8")
    (rep_dir / "sub_0" / "PipeUtilization.csv").write_text(
        "Device Id,Op Name,Block Id,Sub Block Id,Core Type,mac_ratio,vec_util(%),mte2_ratio\n"
        "0,gemm_k0,0,0,AIC,0.75,0.0,NA\n",
        encoding="utf-8",
    )
    (rep_dir / "sub_0" / "PipeTrace.json").write_text(
        json.dumps({"displayTimeUnit": "us", "traceEvents": [{"name": "CUBE", "ph": "X", "ts": 1.0, "dur": 4.0}]}),
        encoding="utf-8",
    )
    (rep_dir / "sub_1" / "PipeUtilization.csv").write_text(
        "Device Id,Op Name,Block Id,Sub Block Id,Core Type,mac_ratio,vec_util(%)\n"
        "0,gemm_k1,1,0,AIV,NA,40.0\n",
        encoding="utf-8",
    )

    res = analyze_npu_rep(rep_dir)
    assert res.verdict == "pass"
    assert res.tool_version == "npu-compute-9.3"
    assert len(res.sub_results) == 2
    s0, s1 = res.sub_results
    assert s0.sub_result_id == "sub_0" and s0.kernel_name == "gemm_k0"
    assert s1.sub_result_id == "sub_1" and s1.kernel_name == "gemm_k1"
    assert s0.pipe_trace_events == 1 and s0.pipe_trace_unit == "us"

    m0 = {m.name: m for m in s0.metrics}
    assert m0["PipeUtilization.mac_ratio"].state == "value"
    assert m0["PipeUtilization.mac_ratio"].value == pytest.approx(0.75)
    assert m0["PipeUtilization.vec_util(%)"].state == "measured_zero"
    assert m0["PipeUtilization.vec_util(%)"].value == 0.0
    assert m0["PipeUtilization.vec_util(%)"].raw_unit == "percent"
    assert m0["PipeUtilization.vec_util(%)"].normalized_unit == "ratio"
    assert m0["PipeUtilization.mte2_ratio"].state == "unobserved"
    assert m0["PipeUtilization.mte2_ratio"].value is None

    m1 = {m.name: m for m in s1.metrics}
    assert m1["PipeUtilization.mac_ratio"].state == "unobserved"
    assert m1["PipeUtilization.vec_util(%)"].value == pytest.approx(0.40)


@pytest.mark.tier1
def test_collect_npu_compute_isolation_gates_and_real_executable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. Mixing --collect with read-only --biu-db MUST be rejected with exit code 2:
    rc_mix = mindie_main(
        [
            "profiler",
            "op-pipe",
            "--biu-db",
            str(tmp_path / "biu.db"),
            "--collect",
            "npu-compute",
            "--json",
            "--",
            "echo",
            "hi",
        ]
    )
    assert rc_mix == 2
    assert "cannot be combined" in json.loads(capsys.readouterr().out)["message"]

    # 2. Missing npu-compute on PATH -> tool_unavailable (exit 10), never silent fallback:
    empty_bin = tmp_path / "empty_bin"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", str(empty_bin))
    unavail = collect_npu_compute(["echo", "hi"], output_dir=tmp_path / "out_unavail")
    assert unavail.verdict == "tool_unavailable"
    assert unavail.status == "tool_unavailable"

    rc_unavail = mindie_main(
        ["profiler", "op-pipe", "--collect", "npu-compute", "--output-dir", str(tmp_path / "out_unavail"), "--json", "--", "echo", "hi"]
    )
    assert rc_unavail == 10
    assert json.loads(capsys.readouterr().out)["verdict"] == "tool_unavailable"

    # 3. Real executable script on PATH verifying both gate rejection (missing marker) and valid collection+unpack:
    tool_bin = tmp_path / "bin"
    tool_bin.mkdir()
    npu_compute_exe = tool_bin / "npu-compute"
    npu_compute_exe.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "if '--import' in args:\n"
        "    exp = pathlib.Path(args[args.index('--export') + 1]) / 'unpacked'\n"
        "    (exp / 'sub_0').mkdir(parents=True, exist_ok=True)\n"
        "    (exp / 'HardwareInfo.jsonl').write_text(json.dumps({'tool_version': 'npu-compute-test'}) + '\\n')\n"
        "    (exp / 'sub_0' / 'PipeUtilization.csv').write_text('Op Name,mac_ratio\\ntest_k,0.5\\n')\n"
        "    print(f'npu-compute: unpacked= {exp}')\n"
        "    sys.exit(0)\n"
        "if os.environ.get('TEST_OMIT_MARKER') == '1':\n"
        "    print('finished without marker')\n"
        "    sys.exit(0)\n"
        "rep = pathlib.Path.cwd() / 'kernel.npu-rep'\n"
        "rep.write_bytes(b'NPUREP')\n"
        "print(f'npu-compute: report= {rep}')\n",
        encoding="utf-8",
    )
    npu_compute_exe.chmod(npu_compute_exe.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{tool_bin}{os.pathsep}{os.environ.get('PATH', '')}")

    # Valid lease receipt required for active local collection (R48):
    lease_file = tmp_path / "lease.json"
    lease_file.write_text(
        json.dumps(
            {
                "schema_version": "mindie-lease-receipt/1",
                "lease_id": "lease-oppipe-01",
                "host": "local",
                "allowed_phy_ids": [0],
                "ascend_rt_visible_devices": "0",
                "fence_token": 1,
                "coordination_epoch": 1,
                "expires_at": "2099-01-01T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )

    # Missing report marker despite rc=0 MUST fail collection gate:
    monkeypatch.setenv("TEST_OMIT_MARKER", "1")
    bad_coll = collect_npu_compute(["./app"], output_dir=tmp_path / "coll_bad", lease_file=str(lease_file))
    assert bad_coll.verdict == "fail" and bad_coll.status == "missing_report_marker"

    # Valid collection + unpack + valid lease receipt:
    monkeypatch.delenv("TEST_OMIT_MARKER", raising=False)
    good_coll = collect_npu_compute(
        ["./app", "--target", "workload-arg"],
        metric_set="basic",
        sections=["PipeUtilization", "Roofline", "Communication"],
        output_dir=tmp_path / "coll_good",
        lease_file=str(lease_file),
    )
    assert good_coll.verdict == "pass"
    assert good_coll.lease_id == "lease-oppipe-01"
    assert good_coll.command == ("./app", "--target", "workload-arg")
    assert good_coll.sections == ("PipeUtilization", "Roofline", "Communication")
    assert good_coll.unpacked_analysis is not None
    assert good_coll.unpacked_analysis.sub_results[0].kernel_name == "test_k"


@pytest.mark.tier0
def test_biu_db_overlapping_blocks_on_same_expected_lane_not_double_counted(tmp_path: Path) -> None:
    """Overlapping block_id=0 and block_id=1 rows on 0:aic MUST union on canonical GROUP:CORE, never double-count."""
    db_path = _write_biu_db(
        tmp_path / "biu_overlap_blocks.db",
        [
            # Window spans 1000..2000 (1000 ticks).
            # block_id=0 [1000, 1400) and block_id=1 [1100, 1500) overlap -> union [1000, 1500) = 500 ticks.
            # block_id=1 [1600, 2000) adds 400 ticks -> total union = 900 ticks (NOT 400+400+400 = 1200!).
            (0, "aic", 0, "CUBE", 1000, 400, None),
            (0, "aic", 1, "CUBE", 1100, 400, None),
            (0, "aic", 1, "CUBE", 1600, 400, None),
        ],
    )
    res = analyze_biu_db(db_path, expected_lanes=(Lane(0, "aic"),))
    assert res.verdict == "pass"
    assert res.missing_expected_lanes == ()
    assert res.observed_lanes == ("0:aic",)
    cube = res.pipes[0]
    assert cube.pipe == "CUBE"
    assert cube.observed_lanes == ("0:aic",)
    assert cube.union_ticks == 900
    assert cube.occupancy.state == "value"
    assert cube.occupancy.value == pytest.approx(0.9)
    assert cube.occupancy.denominator == 1000


@pytest.mark.tier0
def test_cycle_24b_partial_dropped_counts_stays_unverifiable_and_partial(tmp_path: Path) -> None:
    """Partial per-lane dropped_counts_by_lane omitting lane 1 MUST NOT mark truncation_verifiable=True."""
    zero_slot = b"\x00" * 24
    # Real lane-strided 24B layout: 2 lanes x 4 records_per_lane = 8 slots.
    buf = (
        struct.pack("<QQHHI", 100, 300, 0, 0, 0)
        + zero_slot * 3
        + struct.pack("<QQHHI", 120, 320, 0, 0, 1)
        + zero_slot * 3
    )
    raw_path = tmp_path / "partial_drop.bin"
    raw_path.write_bytes(buf)

    meta_partial = tmp_path / "partial_drop.meta.json"
    meta_partial.write_text(
        json.dumps(
            {
                "schema": CYCLE_TIMER_24B_META_SCHEMA,
                "rank": 0,
                "launch_id": 1,
                "records_per_lane": 4,
                "cycle_hz": 50_000_000,
                "expected_lanes": [0, 1],
                "dropped_counts_by_lane": {"0": 0},
            }
        ),
        encoding="utf-8",
    )
    partial_res = analyze_cycle_artifact(raw_path, cycle_format="timer_24b", meta_path=meta_partial)
    assert partial_res.truncation_verifiable is False
    assert partial_res.completeness == "partial"
    assert any("partial_truncation_evidence" in lim for lim in partial_res.limitations)

    # Covering lane 0 via dropped_counts_by_lane and lane 1 via unsaturated valid_counts_by_lane IS verifiable:
    meta_covered = tmp_path / "covered.meta.json"
    meta_covered.write_text(
        json.dumps(
            {
                "schema": CYCLE_TIMER_24B_META_SCHEMA,
                "rank": 0,
                "launch_id": 1,
                "records_per_lane": 4,
                "cycle_hz": 50_000_000,
                "expected_lanes": [0, 1],
                "dropped_counts_by_lane": {"0": 0},
                "valid_counts_by_lane": {"0": 1, "1": 1},
            }
        ),
        encoding="utf-8",
    )
    covered_res = analyze_cycle_artifact(raw_path, cycle_format="timer_24b", meta_path=meta_covered)
    assert covered_res.truncation_verifiable is True
    assert covered_res.completeness == "complete"


@pytest.mark.tier0
def test_npu_compute_supports_all_13_cann_930_sections(tmp_path: Path) -> None:
    """All 13 hardware-verified CANN 9.3.0 npu-compute sections MUST be accepted by CLI/API and unpacked."""
    from mindie_agent.profiler.op_pipe import VALID_NPU_COMPUTE_SECTIONS

    expected_13 = {
        "ArithmeticUtilization",
        "Communication",
        "L2Cache",
        "Memory",
        "MemoryL0",
        "MemoryUB",
        "Occupancy",
        "Pipeline",
        "PipeUtilization",
        "PmSampling",
        "ResourceConflictRatio",
        "Roofline",
        "SourceCounter",
    }
    assert set(VALID_NPU_COMPUTE_SECTIONS) == expected_13

    unpacked = tmp_path / "unpacked_13"
    sub = unpacked / "sub_0"
    sub.mkdir(parents=True)
    (sub / "Roofline.csv").write_text("Op Name,ai_core_ops_per_byte\nroof_k,64.0\n", encoding="utf-8")
    (sub / "Communication.csv").write_text("Op Name,comm_bw_gb_s\nroof_k,210.5\n", encoding="utf-8")
    rep = analyze_npu_rep(unpacked)
    assert rep.verdict == "pass"
    names = {m.name for m in rep.sub_results[0].metrics}
    assert "Roofline.ai_core_ops_per_byte" in names
    assert "Communication.comm_bw_gb_s" in names


@pytest.mark.tier0
def test_npu_compute_real_cann93_unpacked_4state_and_product_provenance(tmp_path: Path) -> None:
    """Real CANN 9.3.0.P253 HardwareInfo.jsonl + CSVs preserve 4-state metrics, product, section, and SKU."""
    unpacked = tmp_path / "nc_unpack_cann93"
    sub = unpacked / "0_vec_add_kernel_0"
    sub.mkdir(parents=True)
    (unpacked / "HardwareInfo.jsonl").write_text(
        json.dumps(
            {
                "category": "Device Info",
                "Device Id": 0,
                "npu count": 1,
                "chip info": "Ascend950DT_9582 V120",
                "arch info": "3510",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (sub / "PipeUtilization.csv").write_text(
        "block_id,sub_block_id,aic_mac_ratio,aiv_vec_ratio,aiv_mte2_ratio,aiv_ub_to_gm_bw(GB/s)\n"
        "0,vector0,NA,0.000000,0.425000,NA\n",
        encoding="utf-8",
    )
    rep = analyze_npu_rep(unpacked)
    assert rep.verdict == "pass"
    assert rep.product == "Ascend950DT_9582 V120"
    assert rep.detected_sku == "Ascend950DT_9582"
    assert len(rep.sub_results) == 1
    sr = rep.sub_results[0]
    assert sr.core_type == "AIV"
    assert sr.device_id == "0"
    by_name = {m.name: m for m in sr.metrics}
    assert by_name["PipeUtilization.aic_mac_ratio"].state == "not_applicable"
    assert by_name["PipeUtilization.aic_mac_ratio"].product == "Ascend950DT_9582 V120"
    assert by_name["PipeUtilization.aic_mac_ratio"].section == "PipeUtilization"
    assert by_name["PipeUtilization.aiv_vec_ratio"].state == "measured_zero"
    assert by_name["PipeUtilization.aiv_vec_ratio"].value == 0.0
    assert by_name["PipeUtilization.aiv_mte2_ratio"].state == "value"
    assert by_name["PipeUtilization.aiv_mte2_ratio"].value == pytest.approx(0.425)
    assert by_name["PipeUtilization.aiv_ub_to_gm_bw(GB/s)"].state == "unobserved"
    assert by_name["PipeUtilization.aiv_ub_to_gm_bw(GB/s)"].raw_unit == "GB/s"


@pytest.mark.tier0
def test_npu_compute_stale_or_mismatched_report_rejected_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stale run_id, SKU, binary SHA-256, artifact SHA-256, or tampered .npu-rep MUST fail closed."""
    import hashlib
    import io
    import stat

    from mindie_agent.profiler.cli.main import main as profiler_main
    from mindie_agent.profiler.op_pipe import collect_npu_compute, read_npu_compute_provenance

    cann_root = tmp_path / "cann-9.3.0.P253"
    bin_dir = cann_root / "bin"
    info_dir = cann_root / "aarch64-linux"
    bin_dir.mkdir(parents=True)
    info_dir.mkdir(parents=True)
    (info_dir / "ascend_toolkit_install.info").write_text("version=9.3.0.P253\n", encoding="utf-8")

    fake_nc = bin_dir / "npu-compute"
    fake_nc.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "assert '--version' not in args, 'npu-compute does not support --version'\n"
        "if '--import' in args:\n"
        "    exp = Path(args[args.index('--export') + 1]) / 'unpacked_run'\n"
        "    sub = exp / '0_vec_k_0'\n"
        "    sub.mkdir(parents=True, exist_ok=True)\n"
        "    (exp / 'HardwareInfo.jsonl').write_text(json.dumps({'category':'Device Info','Device Id':0,'chip info':'Ascend950DT_9582 V120','arch info':'3510'}) + '\\n')\n"
        "    (sub / 'PipeUtilization.csv').write_text('block_id,sub_block_id,aic_mac_ratio,aiv_vec_ratio\\n0,vector0,NA,0.5\\n')\n"
        "    print(f'npu-compute: unpacked= {exp}')\n"
        "    sys.exit(0)\n"
        "rep = Path.cwd() / 'probe.npu-rep'\n"
        "rep.write_bytes(b'NPUREP-V1-PAYLOAD')\n"
        "print(f'npu-compute: report= {rep}')\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    fake_nc.chmod(fake_nc.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")

    bin_v1 = tmp_path / "kernel_v1.bin"
    bin_v1.write_bytes(b"ELF-KERNEL-V1")
    bin_v2 = tmp_path / "kernel_v2.bin"
    bin_v2.write_bytes(b"ELF-KERNEL-V2-REBUILT")
    sha_v1 = hashlib.sha256(bin_v1.read_bytes()).hexdigest()
    sha_v2 = hashlib.sha256(bin_v2.read_bytes()).hexdigest()
    art_v1 = "a" * 64
    art_v2 = "b" * 64

    lease_file = tmp_path / "stale_test_lease.json"
    lease_file.write_text(
        json.dumps(
            {
                "schema_version": "mindie-lease-receipt/1",
                "lease_id": "lease-stale-test-01",
                "host": "local",
                "allowed_phy_ids": [0],
                "ascend_rt_visible_devices": "0",
                "fence_token": 1,
                "coordination_epoch": 1,
                "expires_at": "2099-01-01T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "collect_out"
    coll = collect_npu_compute(
        (str(bin_v1),),
        sections=("PipeUtilization",),
        output_dir=out_dir,
        lease_file=str(lease_file),
        run_id="run-001",
        sku="Ascend950DT_9582",
        artifact_sha256=art_v1,
        binary_path=bin_v1,
    )
    assert coll.verdict == "pass"
    assert coll.tool_version == "npu-compute/cann-9.3.0.P253"
    assert coll.sku == "Ascend950DT_9582"
    assert coll.product == "Ascend950DT_9582 V120"
    assert coll.binary_sha256 == sha_v1
    assert coll.provenance_path is not None
    prov = read_npu_compute_provenance(Path(coll.provenance_path))
    assert prov.run_id == "run-001"
    assert prov.binary_sha256 == sha_v1

    rep_path = Path(str(coll.report_path))
    # Exact match passes.
    ok_res = analyze_npu_rep(
        rep_path,
        expected_run_id="run-001",
        expected_sku="Ascend950DT_9582",
        expected_artifact_sha256=art_v1,
        expected_binary_sha256=sha_v1,
    )
    assert ok_res.verdict == "pass" and ok_res.provenance_verified is True

    # Stale run_id -> fail closed.
    stale_run = analyze_npu_rep(rep_path, expected_run_id="run-002")
    assert stale_run.verdict == "fail" and stale_run.status == "stale_or_mismatched_report"
    assert stale_run.provenance_verified is False and stale_run.sub_results == ()

    # Wrong SKU -> fail closed.
    wrong_sku = analyze_npu_rep(rep_path, expected_sku="Ascend910_9382")
    assert wrong_sku.verdict == "fail" and wrong_sku.status == "stale_or_mismatched_report"

    # Rebuilt binary SHA-256 -> fail closed (NEVER cross-use old report for new binary!).
    rebuilt_bin = analyze_npu_rep(rep_path, expected_binary_sha256=sha_v2)
    assert rebuilt_bin.verdict == "fail" and rebuilt_bin.status == "stale_or_mismatched_report"

    # Wrong artifact SHA-256 -> fail closed.
    wrong_art = analyze_npu_rep(rep_path, expected_artifact_sha256=art_v2)
    assert wrong_art.verdict == "fail" and wrong_art.status == "stale_or_mismatched_report"

    # CLI rejects stale run_id with non-zero exit code.
    stdout_buf, stderr_buf = io.StringIO(), io.StringIO()
    rc = profiler_main(
        ["op-pipe", "--npu-rep", str(rep_path), "--run-id", "run-stale-999", "--json"],
        stdout=stdout_buf,
        stderr=stderr_buf,
    )
    assert rc != 0
    cli_doc = json.loads(stdout_buf.getvalue())
    assert cli_doc["verdict"] == "fail"
    assert cli_doc["status"] == "stale_or_mismatched_report"

    # Tampered .npu-rep file fails closed BEFORE unpacking.
    rep_path.write_bytes(b"TAMPERED-NPUREP-BYTES")
    tampered = analyze_npu_rep(rep_path, expected_run_id="run-001")
    assert tampered.verdict == "fail" and tampered.status == "stale_or_tampered_report"
    assert tampered.provenance_verified is False

    # Pre-unpack stale sidecar check MUST fail closed even on a host WITHOUT npu-compute installed!
    rep_path.write_bytes(b"NPUREP-V1-PAYLOAD")
    monkeypatch.setenv("PATH", "")
    offline_stale_run = analyze_npu_rep(rep_path, expected_run_id="run-offline-stale")
    assert offline_stale_run.verdict == "fail" and offline_stale_run.status == "stale_or_mismatched_report"
    assert offline_stale_run.provenance_verified is False

    offline_stale_bin = analyze_npu_rep(rep_path, expected_binary_sha256=sha_v2)
    assert offline_stale_bin.verdict == "fail" and offline_stale_bin.status == "stale_or_mismatched_report"

    offline_stale_art = analyze_npu_rep(rep_path, expected_artifact_sha256=art_v2)
    assert offline_stale_art.verdict == "fail" and offline_stale_art.status == "stale_or_mismatched_report"

    offline_stale_sku = analyze_npu_rep(rep_path, expected_sku="Ascend910_9382")
    assert offline_stale_sku.verdict == "fail" and offline_stale_sku.status == "stale_or_mismatched_report"


@pytest.mark.tier0
def test_verify_pmu_join_coherence_rejects_gtid_only_and_mismatches() -> None:
    """Record-level PMU join MUST reject globalTaskId-only joins and device/stream/kernel/time mismatches."""
    from mindie_agent.contracts.op_pipe import DispatchWindowRecord, PmuRecord
    from mindie_agent.profiler.op_pipe import verify_pmu_join_coherence

    dispatches = (
        DispatchWindowRecord(
            device_id=0,
            stream_id=7,
            kernel_name="vec_add_kernel",
            start_ns=1_000_000,
            end_ns=1_100_000,
            global_task_id="gtid-42",
            order=1,
        ),
    )

    # 1. globalTaskId-only record -> explicitly forbidden.
    gtid_only = verify_pmu_join_coherence((PmuRecord(global_task_id="gtid-42"),), dispatches)
    assert gtid_only.ok is False
    assert gtid_only.global_task_id_only_rejected is True
    assert any("pmu_global_task_id_only_forbidden" in r for r in gtid_only.reasons)

    # 2. Same globalTaskId but device/stream/kernel/timestamp mismatches -> rejected with explicit causes.
    bad_records = (
        PmuRecord(device_id=1, stream_id=7, kernel_name="vec_add_kernel", start_ns=1_010_000, end_ns=1_090_000, global_task_id="gtid-42"),
        PmuRecord(device_id=0, stream_id=9, kernel_name="vec_add_kernel", start_ns=1_010_000, end_ns=1_090_000, global_task_id="gtid-42"),
        PmuRecord(device_id=0, stream_id=7, kernel_name="other_kernel", start_ns=1_010_000, end_ns=1_090_000, global_task_id="gtid-42"),
        PmuRecord(device_id=0, stream_id=7, kernel_name="vec_add_kernel", start_ns=5_000_000, end_ns=5_100_000, global_task_id="gtid-42"),
    )
    mismatch_res = verify_pmu_join_coherence(bad_records, dispatches, max_timestamp_skew_ns=10_000)
    assert mismatch_res.ok is False
    assert mismatch_res.rejected_count == 4
    joined = "\n".join(mismatch_res.reasons)
    assert "device_mismatch" in joined
    assert "stream_mismatch" in joined
    assert "kernel_mismatch" in joined
    assert "timestamp_incoherent" in joined

    # 3. Conflicting non-None global_task_id on overlapping device/stream/kernel/window -> rejected!
    conflict_gtid = verify_pmu_join_coherence(
        (
            PmuRecord(
                device_id=0,
                stream_id=7,
                kernel_name="vec_add_kernel",
                start_ns=1_005_000,
                end_ns=1_095_000,
                global_task_id="gtid-999",
                order=1,
            ),
        ),
        dispatches,
    )
    assert conflict_gtid.ok is False
    assert conflict_gtid.matched_count == 0
    assert conflict_gtid.rejected_count == 1
    assert any("global_task_id_mismatch" in r for r in conflict_gtid.reasons)

    # 4. Coherent device/stream/kernel/timestamp/globalTaskId window -> accepted.
    good = verify_pmu_join_coherence(
        (
            PmuRecord(
                device_id=0,
                stream_id=7,
                kernel_name="vec_add_kernel",
                start_ns=1_005_000,
                end_ns=1_095_000,
                global_task_id="gtid-42",
                order=1,
            ),
        ),
        dispatches,
    )
    assert good.ok is True and good.matched_count == 1 and good.rejected_count == 0


def _write_valid_lease_file(path: Path, *, lease_id: str = "lease-r14-r48", expires_at: str = "2099-01-01T00:00:00Z") -> Path:
    path.write_text(
        json.dumps(
            {
                "schema_version": "mindie-lease-receipt/1",
                "lease_id": lease_id,
                "host": "local",
                "allowed_phy_ids": [0],
                "ascend_rt_visible_devices": "0",
                "fence_token": 7,
                "coordination_epoch": 1,
                "expires_at": expires_at,
            }
        ),
        encoding="utf-8",
    )
    return path


@pytest.mark.tier1
def test_r14_collect_npu_compute_rejects_stale_external_report_and_binary_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R14: fresh run dir, independent binary SHA verification, reject external/stale reports & unvalidated sidecars."""
    import hashlib

    tool_bin = tmp_path / "bin"
    tool_bin.mkdir()
    exec_sentinel = tmp_path / "ran_npu_compute.flag"
    stale_dir = tmp_path / "stale_outside"
    stale_dir.mkdir()
    stale_rep = stale_dir / "old_run.npu-rep"
    stale_rep.write_bytes(b"OLD-STALE-REPORT-BYTES")
    stale_prov = stale_dir / "old_run.npu-rep.provenance.json"
    stale_prov.write_text(json.dumps({"schema": "mindie-npu-compute-provenance/1", "tool_version": "old", "run_id": "old-run"}) + "\n", encoding="utf-8")
    stale_prov_before = stale_prov.read_text(encoding="utf-8")

    npu_compute_exe = tool_bin / "npu-compute"
    npu_compute_exe.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "if '--import' in args:\n"
        "    if os.environ.get('TEST_UNPACK_FAIL') == '1':\n"
        "        print('unpack error', file=sys.stderr)\n"
        "        sys.exit(3)\n"
        "    exp = pathlib.Path(args[args.index('--export') + 1]) / 'unpacked'\n"
        "    (exp / 'sub_0').mkdir(parents=True, exist_ok=True)\n"
        "    (exp / 'HardwareInfo.jsonl').write_text(json.dumps({'chip info': 'Ascend950DT_9582 V120', 'tool_version': 'npu-compute/cann-9.3.0'}) + '\\n')\n"
        "    (exp / 'sub_0' / 'PipeUtilization.csv').write_text('Op Name,mac_ratio\\nk_fresh,0.6\\n')\n"
        "    print(f'npu-compute: unpacked= {exp}')\n"
        "    sys.exit(0)\n"
        f"pathlib.Path({str(exec_sentinel)!r}).write_text('ran')\n"
        "mode = os.environ.get('TEST_REPORT_MODE', 'fresh')\n"
        "if mode == 'external':\n"
        f"    print('npu-compute: report= {stale_rep}')\n"
        "    sys.exit(0)\n"
        "if mode == 'symlink':\n"
        "    link = pathlib.Path.cwd() / 'linked.npu-rep'\n"
        f"    link.symlink_to({str(stale_rep)!r})\n"
        "    print(f'npu-compute: report= {link}')\n"
        "    sys.exit(0)\n"
        "rep = pathlib.Path.cwd() / 'fresh.npu-rep'\n"
        "rep.write_bytes(b'FRESH-NPUREP-BYTES')\n"
        "print(f'npu-compute: report= {rep}')\n",
        encoding="utf-8",
    )
    npu_compute_exe.chmod(npu_compute_exe.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{tool_bin}{os.pathsep}{os.environ.get('PATH', '')}")

    lease_file = _write_valid_lease_file(tmp_path / "lease_r14.json")
    bin_actual = tmp_path / "actual_kernel.bin"
    bin_actual.write_bytes(b"ACTUAL-BINARY-BYTES")
    actual_sha = hashlib.sha256(bin_actual.read_bytes()).hexdigest()
    wrong_sha = hashlib.sha256(b"DIFFERENT-EXPECTED-BYTES").hexdigest()

    # 1. Expected binary SHA contradicting actual executed binary MUST fail BEFORE running npu-compute!
    bad_sha_res = collect_npu_compute(
        (str(bin_actual),),
        output_dir=tmp_path / "out_bad_sha",
        lease_file=str(lease_file),
        binary_path=bin_actual,
        binary_sha256=wrong_sha,
    )
    assert bad_sha_res.verdict == "fail"
    assert bad_sha_res.status == "binary_sha256_mismatch"
    assert bad_sha_res.binary_sha256 == actual_sha
    assert bad_sha_res.provenance_path is None
    assert not exec_sentinel.exists(), "npu-compute must not execute when binary SHA mismatches"

    # 2. External pre-existing report path MUST be rejected AND its existing provenance MUST NOT be overwritten!
    monkeypatch.setenv("TEST_REPORT_MODE", "external")
    ext_res = collect_npu_compute(
        (str(bin_actual),),
        output_dir=tmp_path / "out_ext",
        lease_file=str(lease_file),
        run_id="new-run-relabel-attempt",
        binary_path=bin_actual,
        binary_sha256=actual_sha,
    )
    assert ext_res.verdict == "fail"
    assert ext_res.status == "stale_or_external_report_rejected"
    assert ext_res.provenance_path is None
    assert stale_prov.read_text(encoding="utf-8") == stale_prov_before

    # 3. Symlink inside fresh run dir pointing to pre-existing external report MUST be rejected!
    monkeypatch.setenv("TEST_REPORT_MODE", "symlink")
    sym_res = collect_npu_compute(
        (str(bin_actual),),
        output_dir=tmp_path / "out_sym",
        lease_file=str(lease_file),
        run_id="symlink-attempt",
        binary_path=bin_actual,
        binary_sha256=actual_sha,
    )
    assert sym_res.verdict == "fail"
    assert sym_res.status == "stale_or_external_report_rejected"
    assert sym_res.provenance_path is None

    # 4. Failed unpack/validation MUST NOT persist provenance sidecar!
    monkeypatch.setenv("TEST_REPORT_MODE", "fresh")
    monkeypatch.setenv("TEST_UNPACK_FAIL", "1")
    fail_unpack_res = collect_npu_compute(
        (str(bin_actual),),
        output_dir=tmp_path / "out_fail_unpack",
        lease_file=str(lease_file),
        run_id="fail-unpack-run",
        binary_path=bin_actual,
        binary_sha256=actual_sha,
    )
    assert fail_unpack_res.verdict == "fail"
    assert fail_unpack_res.provenance_path is None
    assert fail_unpack_res.report_path is not None
    assert not Path(f"{fail_unpack_res.report_path}.provenance.json").exists()

    # 5. Clean run writes into unique fresh run dir inside output_dir and persists provenance only after validation!
    monkeypatch.delenv("TEST_UNPACK_FAIL", raising=False)
    base_out = tmp_path / "out_fresh_multi"
    res1 = collect_npu_compute(
        (str(bin_actual),),
        output_dir=base_out,
        lease_file=str(lease_file),
        run_id="fresh-run-1",
        sku="Ascend950DT_9582",
        binary_path=bin_actual,
        binary_sha256=actual_sha,
    )
    res2 = collect_npu_compute(
        (str(bin_actual),),
        output_dir=base_out,
        lease_file=str(lease_file),
        run_id="fresh-run-2",
        sku="Ascend950DT_9582",
        binary_path=bin_actual,
        binary_sha256=actual_sha,
    )
    assert res1.verdict == "pass" and res2.verdict == "pass"
    assert res1.output_dir != res2.output_dir
    assert Path(str(res1.output_dir)).parent == base_out.resolve()
    assert Path(str(res1.report_path)).is_relative_to(Path(str(res1.output_dir)))
    assert res1.provenance_path is not None and Path(res1.provenance_path).is_file()

    # 6. R14 binary-command contradiction: binary_path=bin_actual with command=(bin_other,) MUST fail closed!
    bin_other = tmp_path / "other_kernel.bin"
    bin_other.write_bytes(b"OTHER-BINARY-BYTES")
    exec_sentinel.unlink(missing_ok=True)
    cmd_mismatch = collect_npu_compute(
        (str(bin_other),),
        output_dir=tmp_path / "out_cmd_mismatch",
        lease_file=str(lease_file),
        binary_path=bin_actual,
        binary_sha256=actual_sha,
    )
    assert cmd_mismatch.verdict == "fail"
    assert cmd_mismatch.status == "binary_command_mismatch"
    assert cmd_mismatch.provenance_path is None
    assert not exec_sentinel.exists()

    # 7. R14 unpack=False MUST NOT persist .provenance.json for unvalidated reports!
    no_unpack = collect_npu_compute(
        (str(bin_actual),),
        output_dir=tmp_path / "out_no_unpack",
        lease_file=str(lease_file),
        run_id="unpacked-disabled-run",
        unpack=False,
        binary_path=bin_actual,
        binary_sha256=actual_sha,
    )
    assert no_unpack.verdict == "pass"
    assert no_unpack.status == "collected_unverified"
    assert no_unpack.provenance_path is None
    assert "provenance_not_persisted_unpack_disabled" in no_unpack.limitations
    assert no_unpack.report_path is not None
    assert not Path(f"{no_unpack.report_path}.provenance.json").exists()


@pytest.mark.tier1
def test_r48_local_active_collect_requires_validated_lease_and_offline_stays_unrestricted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """R48: local active --collect MUST NEVER reach run_owned() without a verified current lease; offline stays open."""
    from mindie_agent.profiler.sources.errors import ProfilerUsageError

    tool_bin = tmp_path / "bin_r48"
    tool_bin.mkdir()
    ran_marker = tmp_path / "unleased_ran.flag"
    npu_compute_exe = tool_bin / "npu-compute"
    npu_compute_exe.write_text(
        f"#!{sys.executable}\n"
        "import json, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "if '--import' in args:\n"
        "    exp = pathlib.Path(args[args.index('--export') + 1]) / 'unpacked'\n"
        "    (exp / 'sub_0').mkdir(parents=True, exist_ok=True)\n"
        "    (exp / 'HardwareInfo.jsonl').write_text(json.dumps({'chip info': 'Ascend950DT_9582 V120'}) + '\\n')\n"
        "    (exp / 'sub_0' / 'PipeUtilization.csv').write_text('Op Name,mac_ratio\\nk_leased,0.7\\n')\n"
        "    print(f'npu-compute: unpacked= {exp}')\n"
        "    sys.exit(0)\n"
        f"pathlib.Path({str(ran_marker)!r}).write_text('RAN')\n"
        "rep = pathlib.Path.cwd() / 'ok.npu-rep'\n"
        "rep.write_bytes(b'NPUREP-LEASED')\n"
        "print(f'npu-compute: report= {rep}')\n",
        encoding="utf-8",
    )
    npu_compute_exe.chmod(npu_compute_exe.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{tool_bin}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.delenv("MINDIE_ACTIVE_LEASE_JSON", raising=False)
    monkeypatch.delenv("MINDIE_LEASE_RECEIPT", raising=False)

    # 1. Local CLI --collect with NO lease flags and NO outer lease env -> exit 2 BEFORE run_owned()!
    rc_unleased = mindie_main(
        [
            "profiler",
            "op-pipe",
            "--collect",
            "npu-compute",
            "--output-dir",
            str(tmp_path / "out_unleased"),
            "--json",
            "--",
            "echo",
            "hi",
        ]
    )
    assert rc_unleased == 2
    err_unleased = json.loads(capsys.readouterr().out)
    assert "lease" in err_unleased["message"].lower()
    assert not ran_marker.exists(), "unleased local CLI --collect must NEVER invoke run_owned()"

    # 2. Direct Python API collect_npu_compute with NO lease -> raises ProfilerUsageError BEFORE run_owned()!
    with pytest.raises(ProfilerUsageError, match="lease"):
        collect_npu_compute(["echo", "hi"], output_dir=tmp_path / "out_api_unleased")
    assert not ran_marker.exists()

    # 3. Standalone --devices 0 without lease receipt -> rejected with exit 2 BEFORE run_owned()!
    rc_standalone = mindie_main(
        [
            "profiler",
            "op-pipe",
            "--collect",
            "npu-compute",
            "--devices",
            "0",
            "--output-dir",
            str(tmp_path / "out_standalone"),
            "--json",
            "--",
            "echo",
            "hi",
        ]
    )
    assert rc_standalone == 2
    capsys.readouterr()
    assert not ran_marker.exists()

    # 4. Expired lease receipt -> rejected with exit 2 BEFORE run_owned()!
    expired_lease = _write_valid_lease_file(
        tmp_path / "expired_lease.json", lease_id="lease-expired", expires_at="2020-01-01T00:00:00Z"
    )
    rc_expired = mindie_main(
        [
            "profiler",
            "op-pipe",
            "--collect",
            "npu-compute",
            "--lease-file",
            str(expired_lease),
            "--output-dir",
            str(tmp_path / "out_expired"),
            "--json",
            "--",
            "echo",
            "hi",
        ]
    )
    assert rc_expired == 2
    assert "expired" in json.loads(capsys.readouterr().out)["message"].lower()
    assert not ran_marker.exists()

    # 5. Verified outer lease env context (MINDIE_ACTIVE_LEASE_JSON) allows local CLI --collect cleanly!
    valid_lease_path = _write_valid_lease_file(tmp_path / "valid_env_lease.json", lease_id="lease-env-json-01")
    monkeypatch.setenv("MINDIE_ACTIVE_LEASE_JSON", valid_lease_path.read_text(encoding="utf-8"))
    rc_env_json = mindie_main(
        [
            "profiler",
            "op-pipe",
            "--collect",
            "npu-compute",
            "--output-dir",
            str(tmp_path / "out_env_json"),
            "--json",
            "--",
            "echo",
            "hi",
        ]
    )
    assert rc_env_json == 0
    env_doc = json.loads(capsys.readouterr().out)
    assert env_doc["verdict"] == "pass"
    assert env_doc["collection"]["lease_id"] == "lease-env-json-01"
    assert ran_marker.exists()

    # 6. Verified outer lease env file path (MINDIE_LEASE_RECEIPT) also works cleanly!
    monkeypatch.delenv("MINDIE_ACTIVE_LEASE_JSON", raising=False)
    monkeypatch.setenv("MINDIE_LEASE_RECEIPT", str(valid_lease_path))
    rc_env_rcpt = mindie_main(
        [
            "profiler",
            "op-pipe",
            "--collect",
            "npu-compute",
            "--output-dir",
            str(tmp_path / "out_env_rcpt"),
            "--json",
            "--",
            "echo",
            "hi",
        ]
    )
    assert rc_env_rcpt == 0
    assert json.loads(capsys.readouterr().out)["collection"]["lease_id"] == "lease-env-json-01"

    # 6b. R48 outer visible-device conflict: outer ASCEND_RT_VISIBLE_DEVICES="0" MUST veto a lease for die 1!
    die1_lease = tmp_path / "die1_lease.json"
    die1_lease.write_text(
        json.dumps(
            {
                "schema_version": "mindie-lease-receipt/1",
                "lease_id": "lease-die-1",
                "host": "local",
                "allowed_phy_ids": [1],
                "ascend_rt_visible_devices": "1",
                "fence_token": 8,
                "coordination_epoch": 1,
                "expires_at": "2099-01-01T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv("MINDIE_ACTIVE_LEASE_JSON", raising=False)
    monkeypatch.delenv("MINDIE_LEASE_RECEIPT", raising=False)
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0")
    ran_marker.unlink(missing_ok=True)
    with pytest.raises(ProfilerUsageError, match="ASCEND_RT_VISIBLE_DEVICES"):
        collect_npu_compute(
            ["echo", "hi"],
            output_dir=tmp_path / "out_outer_die_conflict",
            lease_file=str(die1_lease),
        )
    assert not ran_marker.exists()
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("MINDIE_ALLOWED_PHY_IDS", "0")
    with pytest.raises(ProfilerUsageError, match="MINDIE_ALLOWED_PHY_IDS"):
        collect_npu_compute(
            ["echo", "hi"],
            output_dir=tmp_path / "out_outer_phy_conflict",
            lease_file=str(die1_lease),
        )
    assert not ran_marker.exists()
    monkeypatch.delenv("MINDIE_ALLOWED_PHY_IDS", raising=False)

    # 7. Offline read-only analysis stays 100% unrestricted WITHOUT any lease env or flags!
    monkeypatch.delenv("MINDIE_LEASE_RECEIPT", raising=False)
    ro_db = _write_biu_db(tmp_path / "ro_unleased.db", [(0, "aic", 0, "CUBE", 100, 50, None)])
    rc_ro = mindie_main(["profiler", "op-pipe", "--biu-db", str(ro_db), "--json"])
    assert rc_ro == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "pass"


@pytest.mark.tier1
def test_r2_04_op_pipe_collect_rejects_wrapper_arg_bypass_and_requires_load_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2-04: op-pipe --collect rejects wrapper unused-arg bypass and requires verified load_receipt for wrappers."""
    import hashlib

    tool_bin = tmp_path / "bin_r2_04"
    tool_bin.mkdir()
    ran_flag = tmp_path / "npu_compute_ran.flag"
    npu_compute_exe = tool_bin / "npu-compute"
    npu_compute_exe.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, subprocess, sys\n"
        "args = sys.argv[1:]\n"
        "if '--import' in args:\n"
        "    exp = pathlib.Path(args[args.index('--export') + 1]) / 'unpacked'\n"
        "    (exp / 'sub_0').mkdir(parents=True, exist_ok=True)\n"
        "    (exp / 'HardwareInfo.jsonl').write_text(json.dumps({'chip info': 'Ascend950DT_9582 V120', 'tool_version': 'npu-compute/cann-9.3.0'}) + '\\n')\n"
        "    (exp / 'sub_0' / 'PipeUtilization.csv').write_text('Op Name,mac_ratio\\nk_wrap,0.5\\n')\n"
        "    print(f'npu-compute: unpacked= {exp}')\n"
        "    sys.exit(0)\n"
        f"pathlib.Path({str(ran_flag)!r}).write_text('ran')\n"
        "if '--' in args:\n"
        "    child_cmd = args[args.index('--') + 1 :]\n"
        "    if child_cmd and os.path.basename(child_cmd[0]).startswith('python'):\n"
        "        rc = subprocess.run(child_cmd, check=False).returncode\n"
        "        if rc != 0:\n"
        "            sys.exit(rc)\n"
        "rep = pathlib.Path.cwd() / 'wrap.npu-rep'\n"
        "rep.write_bytes(b'FRESH-WRAP-NPUREP')\n"
        "print(f'npu-compute: report= {rep}')\n",
        encoding="utf-8",
    )
    npu_compute_exe.chmod(npu_compute_exe.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{tool_bin}{os.pathsep}{os.environ.get('PATH', '')}")

    lease_file = _write_valid_lease_file(tmp_path / "lease_r2_04.json")
    bin_a = tmp_path / "kernel_a.bin"
    bin_b = tmp_path / "kernel_b.bin"
    bin_a.write_bytes(b"IMAGE-A-BYTES")
    bin_b.write_bytes(b"IMAGE-B-BYTES")
    sha_a = hashlib.sha256(bin_a.read_bytes()).hexdigest()
    sha_b = hashlib.sha256(bin_b.read_bytes()).hexdigest()
    assert sha_a != sha_b

    # 1. Compiled wrapper passing bin_a as an argument without a load receipt MUST fail BEFORE running npu-compute!
    compiled_wrapper = tmp_path / "compiled_wrapper"
    compiled_wrapper.write_bytes(b"\x7fELF" + b"\x00" * 60)
    compiled_wrapper.chmod(0o755)
    res_compiled = collect_npu_compute(
        (str(compiled_wrapper), str(bin_a)),
        output_dir=tmp_path / "out_compiled",
        lease_file=str(lease_file),
        binary_path=bin_a,
        binary_sha256=sha_a,
    )
    assert res_compiled.verdict == "fail"
    assert res_compiled.status == "binary_command_mismatch"
    assert res_compiled.provenance_path is None
    assert not ran_flag.exists()

    # 2. Python wrapper receiving bin_a as unused arg (no receipt emitted) -> missing_wrapper_load_receipt!
    noop_wrapper = tmp_path / "noop_wrapper.py"
    noop_wrapper.write_text("import sys\n_unused = sys.argv[1]\n", encoding="utf-8")
    res_no_rcpt = collect_npu_compute(
        (sys.executable, str(noop_wrapper), str(bin_a)),
        output_dir=tmp_path / "out_no_rcpt",
        lease_file=str(lease_file),
        binary_path=bin_a,
        binary_sha256=sha_a,
    )
    assert res_no_rcpt.verdict == "fail"
    assert res_no_rcpt.status == "missing_wrapper_load_receipt"
    assert res_no_rcpt.provenance_path is None

    # 3. Python wrapper receiving bin_a as unused arg while loading bin_b -> wrapper_load_receipt_mismatch!
    swap_wrapper = tmp_path / "swap_wrapper.py"
    swap_wrapper.write_text(
        "import hashlib, json, os, pathlib\n"
        f"sha = hashlib.sha256(pathlib.Path({str(bin_b)!r}).read_bytes()).hexdigest()\n"
        "pathlib.Path(os.environ['MINDIE_LOAD_RECEIPT_OUT']).write_text(\n"
        "    json.dumps({'loaded_artifact_sha256': sha}), encoding='utf-8'\n"
        ")\n",
        encoding="utf-8",
    )
    res_swap = collect_npu_compute(
        (sys.executable, str(swap_wrapper), str(bin_a)),
        output_dir=tmp_path / "out_swap",
        lease_file=str(lease_file),
        binary_path=bin_a,
        binary_sha256=sha_a,
    )
    assert res_swap.verdict == "fail"
    assert res_swap.status == "wrapper_load_receipt_mismatch"
    assert res_swap.provenance_path is None

    # 4. Honest Python wrapper genuinely loading bin_a and writing measured receipt -> PASS!
    honest_wrapper = tmp_path / "honest_wrapper.py"
    honest_wrapper.write_text(
        "import hashlib, json, os, pathlib, sys\n"
        "sha = hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest()\n"
        "pathlib.Path(os.environ['MINDIE_LOAD_RECEIPT_OUT']).write_text(\n"
        "    json.dumps({'loaded_artifact_sha256': sha}), encoding='utf-8'\n"
        ")\n",
        encoding="utf-8",
    )
    res_ok = collect_npu_compute(
        (sys.executable, str(honest_wrapper), str(bin_a)),
        output_dir=tmp_path / "out_honest",
        lease_file=str(lease_file),
        binary_path=bin_a,
        binary_sha256=sha_a,
    )
    assert res_ok.verdict == "pass"
    assert res_ok.binary_sha256 == sha_a
    assert res_ok.provenance_path is not None and Path(res_ok.provenance_path).is_file()


@pytest.mark.tier1
def test_r2_31_local_collect_lease_binds_executing_host_container_and_epoch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2-31: local active --collect MUST reject receipts minted for another host, container, or stale epoch."""
    from mindie_agent.profiler.sources.errors import ProfilerUsageError

    tool_bin = tmp_path / "bin_r2_31"
    tool_bin.mkdir()
    ran_flag = tmp_path / "r2_31_ran.flag"
    npu_compute_exe = tool_bin / "npu-compute"
    npu_compute_exe.write_text(
        f"#!{sys.executable}\n"
        "import json, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "if '--import' in args:\n"
        "    exp = pathlib.Path(args[args.index('--export') + 1]) / 'unpacked'\n"
        "    (exp / 'sub_0').mkdir(parents=True, exist_ok=True)\n"
        "    (exp / 'HardwareInfo.jsonl').write_text(json.dumps({'chip info': 'Ascend950DT_9582 V120'}) + '\\n')\n"
        "    (exp / 'sub_0' / 'PipeUtilization.csv').write_text('Op Name,mac_ratio\\nk_ok,0.5\\n')\n"
        "    print(f'npu-compute: unpacked= {exp}')\n"
        "    sys.exit(0)\n"
        f"pathlib.Path({str(ran_flag)!r}).write_text('RAN')\n"
        "rep = pathlib.Path.cwd() / 'ok.npu-rep'\n"
        "rep.write_bytes(b'NPUREP-OK')\n"
        "print(f'npu-compute: report= {rep}')\n",
        encoding="utf-8",
    )
    npu_compute_exe.chmod(npu_compute_exe.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{tool_bin}{os.pathsep}{os.environ.get('PATH', '')}")

    def _write_lease(name: str, **overrides: object) -> Path:
        doc: dict[str, object] = {
            "schema_version": "mindie-lease-receipt/1",
            "lease_id": f"lease-{name}",
            "host": "a5-dev",
            "container": "vllm-ascend",
            "allowed_phy_ids": [0],
            "devices": [0],
            "ascend_rt_visible_devices": "0",
            "fence_token": 11,
            "coordination_epoch": "epoch-current",
            "expires_at": "2099-01-01T00:00:00Z",
        }
        doc.update(overrides)
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps(doc), encoding="utf-8")
        return p

    # 1. Wrong host (receipt minted for remote host while executing locally without matching MINDIE_TARGET_HOST) -> REJECTED!
    other_host_lease = _write_lease("other_host", host="other-host.example", container=None)
    monkeypatch.delenv("MINDIE_TARGET_HOST", raising=False)
    monkeypatch.delenv("MINDIE_TARGET_CONTAINER", raising=False)
    monkeypatch.delenv("MINDIE_COORDINATION_EPOCH", raising=False)
    with pytest.raises(ProfilerUsageError, match="does not match executing"):
        collect_npu_compute(["echo", "hi"], output_dir=tmp_path / "out_1", lease_file=str(other_host_lease))
    assert not ran_flag.exists()

    # 2. Wrong host vs explicit MINDIE_TARGET_HOST -> REJECTED!
    monkeypatch.setenv("MINDIE_TARGET_HOST", "a5-dev")
    monkeypatch.setenv("MINDIE_TARGET_CONTAINER", "vllm-ascend")
    monkeypatch.setenv("MINDIE_COORDINATION_EPOCH", "epoch-current")
    a3_lease = _write_lease("a3_host", host="a3-dev")
    with pytest.raises(ProfilerUsageError, match="does not match executing host"):
        collect_npu_compute(["echo", "hi"], output_dir=tmp_path / "out_2", lease_file=str(a3_lease))
    assert not ran_flag.exists()

    # 3. Wrong container vs explicit MINDIE_TARGET_CONTAINER -> REJECTED!
    wrong_ctr_lease = _write_lease("wrong_ctr", container="other-container")
    with pytest.raises(ProfilerUsageError, match="does not match executing container"):
        collect_npu_compute(["echo", "hi"], output_dir=tmp_path / "out_3", lease_file=str(wrong_ctr_lease))
    assert not ran_flag.exists()

    # 4. Stale coordination epoch vs MINDIE_COORDINATION_EPOCH -> REJECTED!
    stale_epoch_lease = _write_lease("stale_epoch", coordination_epoch="epoch-stale")
    with pytest.raises(ProfilerUsageError, match="MINDIE_COORDINATION_EPOCH"):
        collect_npu_compute(["echo", "hi"], output_dir=tmp_path / "out_4", lease_file=str(stale_epoch_lease))
    assert not ran_flag.exists()

    # 5. Matching host + container + coordination epoch -> ACCEPTED!
    valid_lease = _write_lease("matching")
    ok_res = collect_npu_compute(["echo", "hi"], output_dir=tmp_path / "out_5", lease_file=str(valid_lease))
    assert ok_res.verdict == "pass"
    assert ran_flag.exists()


@pytest.mark.tier0
def test_r2_14_s08a_live_fixtures_reject_synthetic_env_without_coordinator_grant(tmp_path: Path) -> None:
    """R2-14: s08a live helpers MUST NEVER fabricate synthetic fence_token=1 / 10-min expiry from loose env vars."""
    from tests.kernel.test_s08a_hw_tools_live_npu import (
        _resolve_live_collect_lease_file,
        _validate_fault_isolation_env_and_lease,
    )

    # 1. Bare MINDIE_LIVE_FAULT_LEASE_ID + MINDIE_LIVE_FAULT_COORD_EPOCH + ASCEND_RT_VISIBLE_DEVICES without real grant -> REJECTED!
    with pytest.raises(PermissionError, match="real coordinator-issued"):
        _validate_fault_isolation_env_and_lease(
            {
                "MINDIE_LIVE_NPU": "1",
                "MINDIE_LIVE_NPU_FAULT_ISOLATED": "1",
                "MINDIE_LIVE_FAULT_LEASE_ID": "lease-bare-unverified",
                "MINDIE_LIVE_FAULT_COORD_EPOCH": "42",
                "ASCEND_RT_VISIBLE_DEVICES": "0",
            }
        )

    # 2. Live op-pipe --collect lease helper with bare lease env vars (no real grant JSON) -> skips cleanly!
    with pytest.raises(pytest.skip.Exception, match="real coordinator-issued"):
        _resolve_live_collect_lease_file(
            tmp_path,
            env={
                "MINDIE_LIVE_NPU": "1",
                "MINDIE_LEASE_ID": "lease-bare",
                "MINDIE_FENCE_TOKEN": "7",
                "MINDIE_COORDINATION_EPOCH": "epoch-1",
                "ASCEND_RT_VISIBLE_DEVICES": "0",
            },
        )

    # 3. Complete coordinator-issued exclusive fault-isolated grant in MINDIE_ACTIVE_LEASE_JSON -> PASSES!
    real_grant = json.dumps(
        {
            "schema_version": "mindie-lease-receipt/1",
            "lease_id": "lease-real-grant-99",
            "host": "a5-dev",
            "host_alias": "a5-dev",
            "mode": "exclusive",
            "fault_isolated": True,
            "state": "active",
            "resources_released": False,
            "receipt_unconfirmed": False,
            "allowed_phy_ids": [0],
            "devices": [0],
            "ascend_rt_visible_devices": "0",
            "fence_token": 19,
            "coordination_epoch": "epoch-99",
            "expires_at": "2099-01-01T00:00:00Z",
        }
    )
    ov = _validate_fault_isolation_env_and_lease(
        {
            "MINDIE_LIVE_NPU": "1",
            "MINDIE_LIVE_NPU_FAULT_ISOLATED": "1",
            "MINDIE_ACTIVE_LEASE_JSON": real_grant,
            "MINDIE_COORDINATION_EPOCH": "epoch-99",
            "MINDIE_TARGET_HOST": "a5-dev",
            "ASCEND_RT_VISIBLE_DEVICES": "0",
        }
    )
    assert ov["lease_id"] == "lease-real-grant-99"
    assert ov["fence_token"] == 19
    assert ov["coordination_epoch"] == "epoch-99"

    # 4. Epoch mismatch against real grant -> REJECTED!
    with pytest.raises(PermissionError, match="coordination_epoch"):
        _validate_fault_isolation_env_and_lease(
            {
                "MINDIE_LIVE_NPU": "1",
                "MINDIE_LIVE_NPU_FAULT_ISOLATED": "1",
                "MINDIE_ACTIVE_LEASE_JSON": real_grant,
                "MINDIE_COORDINATION_EPOCH": "epoch-stale",
                "ASCEND_RT_VISIBLE_DEVICES": "0",
            }
        )


def _build_nested_op_pipe_receipt(sha: str, depth: int = 20) -> dict[str, object]:
    node: dict[str, object] = {"entry": "probe", "loaded_artifact_sha256": sha}
    for _ in range(depth):
        node = {"submissions": [node]}
    return node


def _install_fake_npu_compute_wrapper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tool_bin = tmp_path / "bin_rcpt"
    tool_bin.mkdir(exist_ok=True)
    npu_compute_exe = tool_bin / "npu-compute"
    npu_compute_exe.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, subprocess, sys\n"
        "args = sys.argv[1:]\n"
        "if '--import' in args:\n"
        "    exp = pathlib.Path(args[args.index('--export') + 1]) / 'unpacked'\n"
        "    (exp / 'sub_0').mkdir(parents=True, exist_ok=True)\n"
        "    (exp / 'HardwareInfo.jsonl').write_text(json.dumps({'chip info': 'Ascend950DT_9582 V120', 'tool_version': 'npu-compute/cann-9.3.0'}) + '\\n')\n"
        "    (exp / 'sub_0' / 'PipeUtilization.csv').write_text('Op Name,mac_ratio\\nk_wrap,0.5\\n')\n"
        "    print(f'npu-compute: unpacked= {exp}')\n"
        "    sys.exit(0)\n"
        "if '--' in args:\n"
        "    child_cmd = args[args.index('--') + 1 :]\n"
        "    if child_cmd and os.path.basename(child_cmd[0]).startswith('python'):\n"
        "        rc = subprocess.run(child_cmd, check=False).returncode\n"
        "        if rc != 0:\n"
        "            sys.exit(rc)\n"
        "rep = pathlib.Path.cwd() / 'wrap.npu-rep'\n"
        "rep.write_bytes(b'FRESH-WRAP-NPUREP')\n"
        "print(f'npu-compute: report= {rep}')\n",
        encoding="utf-8",
    )
    npu_compute_exe.chmod(npu_compute_exe.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{tool_bin}{os.pathsep}{os.environ.get('PATH', '')}")


@pytest.mark.tier1
@pytest.mark.parametrize(
    ("case_id", "payload_factory", "expected_err"),
    [
        (
            "partial_submissions",
            lambda sha: {"submissions": [{"entry": "probe", "loaded_artifact_sha256": sha}, {"entry": "k_rogue"}]},
            "submissions item missing loaded_artifact_sha256",
        ),
        (
            "partial_top_level_list",
            lambda sha: [{"entry": "probe", "loaded_artifact_sha256": sha}, {"entry": "k_rogue"}],
            "list item missing loaded_artifact_sha256",
        ),
        (
            "partial_kernels_map",
            lambda sha: {"kernels": {"probe": {"loaded_artifact_sha256": sha}, "k_rogue": {"hits": 1}}},
            "kernels entry missing loaded_artifact_sha256",
        ),
        (
            "root_sha_with_unattributed_submission",
            lambda sha: {"loaded_artifact_sha256": sha, "submissions": [{"entry": "k_rogue"}]},
            "submissions item missing loaded_artifact_sha256",
        ),
        (
            "root_sha_with_unattributed_dispatch_slice",
            lambda sha: {
                "loaded_artifact_sha256": sha,
                "kernels": {
                    "probe": {
                        "loaded_artifact_sha256s": [sha],
                        "dispatch_slices": [
                            {"entry": "probe", "loaded_artifact_sha256": sha},
                            {"entry": "k_rogue", "loaded_artifact_sha256": None},
                        ],
                    }
                },
            },
            "dispatch_slices item missing loaded_artifact_sha256",
        ),
        (
            "root_sha_with_empty_submissions",
            lambda sha: {"loaded_artifact_sha256": sha, "submissions": []},
            "submissions must be non-empty",
        ),
        (
            "root_sha_with_empty_sha_list",
            lambda sha: {"loaded_artifact_sha256": sha, "loaded_artifact_sha256s": []},
            "loaded_artifact_sha256s must be non-empty",
        ),
        (
            "root_sha_with_empty_kernels",
            lambda sha: {"loaded_artifact_sha256": sha, "kernels": {}},
            "kernels must be non-empty",
        ),
        (
            "root_sha_with_empty_dispatch_slices",
            lambda sha: {"loaded_artifact_sha256": sha, "dispatch_slices": []},
            "dispatch_slices must be non-empty",
        ),
        (
            "nonzero_unattributed_runtime_exec_hits",
            lambda sha: {
                "loaded_artifact_sha256": sha,
                "kernels": {"probe": {"unattributed_runtime_exec_hits": 1, "loaded_artifact_sha256s": [sha]}},
            },
            "unattributed_runtime_exec_hits=1",
        ),
        (
            "excessive_nesting_depth",
            _build_nested_op_pipe_receipt,
            "maximum nesting depth",
        ),
    ],
)
def test_r2_04_op_pipe_load_receipt_rejects_partial_attribution_and_empty_collections(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case_id: str,
    payload_factory: Callable[[str], object],
    expected_err: str,
) -> None:
    """R2-04: op-pipe --collect rejects wrapper load receipts with unattributed leaves or empty collections."""
    import hashlib

    _install_fake_npu_compute_wrapper(tmp_path, monkeypatch)
    lease_file = _write_valid_lease_file(tmp_path / f"lease_{case_id}.json")
    bin_a = tmp_path / f"{case_id}.bin"
    bin_a.write_bytes(b"IMAGE-A-BYTES")
    sha_a = hashlib.sha256(bin_a.read_bytes()).hexdigest()
    receipt_json = json.dumps(payload_factory(sha_a))

    wrapper = tmp_path / f"wrapper_{case_id}.py"
    wrapper.write_text(
        "import os, pathlib\n"
        f"pathlib.Path(os.environ['MINDIE_LOAD_RECEIPT_OUT']).write_text({receipt_json!r}, encoding='utf-8')\n",
        encoding="utf-8",
    )
    res = collect_npu_compute(
        (sys.executable, str(wrapper), str(bin_a)),
        output_dir=tmp_path / f"out_{case_id}",
        lease_file=str(lease_file),
        binary_path=bin_a,
        binary_sha256=sha_a,
    )
    assert res.verdict == "fail"
    assert res.status == "wrapper_load_receipt_mismatch"
    assert res.provenance_path is None
    assert expected_err in res.error


@pytest.mark.tier1
def test_r2_04_op_pipe_load_receipt_accepts_fully_attributed_nested_kernel_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2-04: op-pipe --collect accepts a fully attributed nested mindie.kernel-hit-receipt/1 payload."""
    import hashlib

    _install_fake_npu_compute_wrapper(tmp_path, monkeypatch)
    lease_file = _write_valid_lease_file(tmp_path / "lease_nested_ok.json")
    bin_a = tmp_path / "nested_ok.bin"
    bin_a.write_bytes(b"IMAGE-A-BYTES")
    sha_a = hashlib.sha256(bin_a.read_bytes()).hexdigest()
    nested_payload = json.dumps(
        {
            "schema": "mindie.kernel-hit-receipt/1",
            "loaded_artifact_sha256": sha_a,
            "loaded_artifact_sha256s": [sha_a],
            "kernels": {
                "probe_k": {
                    "unattributed_runtime_exec_hits": 0,
                    "loaded_artifact_sha256s": [sha_a],
                    "entries": ["probe"],
                    "submissions": [{"entry": "probe", "loaded_artifact_sha256": sha_a}],
                    "dispatch_slices": [{"entry": "probe", "loaded_artifact_sha256": sha_a, "hits": 1}],
                }
            },
        }
    )

    wrapper = tmp_path / "wrapper_nested_ok.py"
    wrapper.write_text(
        "import os, pathlib\n"
        f"pathlib.Path(os.environ['MINDIE_LOAD_RECEIPT_OUT']).write_text({nested_payload!r}, encoding='utf-8')\n",
        encoding="utf-8",
    )
    res = collect_npu_compute(
        (sys.executable, str(wrapper), str(bin_a)),
        output_dir=tmp_path / "out_nested_ok",
        lease_file=str(lease_file),
        binary_path=bin_a,
        binary_sha256=sha_a,
    )
    assert res.verdict == "pass"
    assert res.binary_sha256 == sha_a
    assert res.provenance_path is not None and Path(res.provenance_path).is_file()
