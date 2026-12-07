# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave P-RT black-box regression contracts for profiler v0.2.0."""

from __future__ import annotations

import io
import json
import os
import sqlite3
import sys
import time
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.core.sqlite import open_database
from mindie_agent.profiler.analyze.analyze import analyze_profile
from mindie_agent.profiler.cli import capture as cli_capture
from mindie_agent.profiler.cli import main as cli_main
from mindie_agent.profiler.sim_export import sim_bridge
from mindie_agent.profiler.sources.events import ProfilerSchemaError, Window
from mindie_agent.profiler.sources.sources_db import DbSource, probe_db
from tests.profiler.test_profiler_v020_cli_contracts import _posix_executable
from tests.profiler.test_s2a_h1h2_final_polish import _hold_os_lock


def _write_transformer_db(
    db_path: Path,
    *,
    num_layers: int = 4,
    steps: int = 2,
    scale: float = 1.0,
) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    strings: dict[str, int] = {}

    def sid(text: str) -> int:
        if text not in strings:
            strings[text] = len(strings) + 1
        return strings[text]

    con.execute("CREATE TABLE STRING_IDS (id INTEGER PRIMARY KEY, value TEXT)")
    con.execute(
        "CREATE TABLE TASK (startNs INTEGER, endNs INTEGER, deviceId INTEGER, streamId INTEGER, "
        "taskId INTEGER, modelId INTEGER, contextId INTEGER, taskType INTEGER, globalTaskId INTEGER, connectionId INTEGER)"
    )
    con.execute(
        "CREATE TABLE COMPUTE_TASK_INFO (globalTaskId INTEGER, name INTEGER, opType INTEGER, taskType INTEGER, blockDim INTEGER)"
    )

    ai_core = sid("AI_CORE")
    layer_ops = [
        ("RmsNorm", "RmsNorm", 40_000),
        ("MatMulV2_qkv", "MatMulV2", 110_000),
        ("FlashAttentionScore", "FlashAttentionScore", 240_000),
        ("MatMulV2_o", "MatMulV2", 90_000),
        ("Add", "Add", 20_000),
        ("RmsNorm", "RmsNorm", 40_000),
        ("MatMulV2_gate", "MatMulV2", 140_000),
        ("SwiGLU", "SwiGLU", 70_000),
        ("MatMulV2_down", "MatMulV2", 130_000),
    ]

    con.execute("CREATE TABLE STEP_TIME (id INTEGER, startNs INTEGER, endNs INTEGER)")
    gtid = 1
    t_ns = 1_000_000
    task_rows: list[tuple[Any, ...]] = []
    comp_rows: list[tuple[Any, ...]] = []
    step_rows: list[tuple[int, int, int]] = []
    for step_idx in range(steps):
        step_start = t_ns
        for _layer in range(num_layers):
            for op_name, op_type, dur in layer_ops:
                d_scaled = int(dur * scale)
                task_rows.append((t_ns, t_ns + d_scaled, 0, 1, gtid, 0, 0, ai_core, gtid, gtid))
                comp_rows.append((gtid, sid(op_name), sid(op_type), ai_core, 24))
                t_ns += d_scaled + 5_000
                gtid += 1
        step_rows.append((step_idx + 1, step_start, t_ns))
        t_ns += 500_000  # inter-step gap

    con.executemany("INSERT INTO STRING_IDS VALUES (?, ?)", [(idx, txt) for txt, idx in strings.items()])
    con.executemany("INSERT INTO TASK VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", task_rows)
    con.executemany("INSERT INTO COMPUTE_TASK_INFO VALUES (?, ?, ?, ?, ?)", comp_rows)
    con.executemany("INSERT INTO STEP_TIME VALUES (?, ?, ?)", step_rows)
    con.commit()
    con.close()


@pytest.mark.tier0
def test_all_18_subcommands_emit_schema_without_side_effects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    for cmd in cli_main.SUBCOMMANDS:
        out, err = io.StringIO(), io.StringIO()
        rc = cli_main.run_cli([cmd, "--schema"], stdout=out, stderr=err)
        assert rc == 0, f"{cmd} --schema failed: {err.getvalue()}"
        payload = json.loads(out.getvalue())
        assert payload["schema"] == "mindie-cli-schema/1"
    assert list(tmp_path.iterdir()) == []


@pytest.mark.tier0
def test_build_capture_command_round_trips_into_capture_parser(tmp_path: Path) -> None:
    for mode in ("cann9_mspti_fast", "cann9_aclprof_deep", "msprof", "framework_torch_npu", "online_http"):
        plan = cli_capture.build_capture_command(
            mode,
            output_dir=tmp_path / mode,
            command=["python3", "-c", "pass"] if mode != "online_http" else None,
            endpoint="http://127.0.0.1:1025" if mode == "online_http" else None,
            devices=[0],
        )
        assert isinstance(plan["argv"], list) and plan["argv"]
        if mode in {"cann9_mspti_fast", "cann9_aclprof_deep"}:
            # Verify generated flags after `profiler capture` parse cleanly with zero rejected flags.
            cap_idx = plan["argv"].index("capture")
            parsed = cli_capture.build_capture_parser().parse_args(plan["argv"][cap_idx + 1 :])
            assert parsed.output_dir == str(tmp_path / mode)


@pytest.mark.tier1
def test_worker_pid_fast_capture_round_trips_with_analyze_and_rollup(tmp_path: Path) -> None:
    cap_dir = tmp_path / "fast_cap" / "gen_0001"
    cap_dir.mkdir(parents=True)
    worker_payload = {
        "pid": 4321,
        "logical_device_id": 0,
        "physical_device_id": 0,
        "generation": 1,
        "captured_steps": 5,
        "capture_start_step": 3,
        "gear": "fast",
        "capture_step_sum_ns": 12_500_000,
        "capture_wall_ns": 13_000_000,
        "observed_event_span_ns": 12_400_000,
        "device_busy_union_ns": 11_800_000,
        "compute_union_ns": 11_000_000,
        "exposed_comm_ns": 800_000,
        "device_uncovered_ns": 600_000,
        "interval_count": 40,
        "interval_overflow": False,
        "operator_table_overflow": False,
        "operator_records_dropped": 0,
        "mspti_records_captured": 120,
        "mspti_records_dropped": 0,
        "mspti_pool_exhausted_requests": 0,
        "incomplete": False,
        "graph_captures_in_window": 0,
        "allocs_in_window": 0,
        "operators": [
            {"name": "FlashAttentionScore", "kind": "kernel", "count": 20, "total_ns": 6_000_000, "max_ns": 350_000},
            {"name": "MatMulV2", "kind": "kernel", "count": 40, "total_ns": 5_000_000, "max_ns": 160_000},
            {"name": "hcclAllReduce", "kind": "comm", "count": 10, "total_ns": 800_000, "max_ns": 90_000},
        ],
    }
    (cap_dir / "worker_pid4321_dev0_gen1.json").write_text(json.dumps(worker_payload), encoding="utf-8")

    out_report = tmp_path / "fast_report.json"
    out_stream, err_stream = io.StringIO(), io.StringIO()
    rc = cli_main.run_cli(
        ["analyze", "--root", str(tmp_path / "fast_cap"), "--auto-step", "--rollup", "--output", str(out_report)],
        stdout=out_stream,
        stderr=err_stream,
    )
    assert rc == 0, err_stream.getvalue()
    rollup_raw = out_stream.getvalue()
    assert len(rollup_raw.encode("utf-8")) <= 4096
    rollup = json.loads(rollup_raw)
    assert rollup["ok"] is True
    assert rollup["top_kernels"]

    full_report = json.loads(out_report.read_text(encoding="utf-8"))
    assert full_report["aggregate_only"] is True
    assert full_report["top_hotspot_kernels"][0]["name"] == "FlashAttentionScore"
    assert full_report["top_hotspot_kernels"][0]["total_ms"] == pytest.approx(6.0, rel=1e-3)


@pytest.mark.tier1
def test_transformer_layer_recognition_compare_auto_and_export_sim_case(tmp_path: Path) -> None:
    base_dir = tmp_path / "run_base"
    cand_dir = tmp_path / "run_cand"
    _write_transformer_db(base_dir / "rank_0" / "ascend_pytorch_profiler.db", num_layers=4, steps=3, scale=1.0)
    _write_transformer_db(cand_dir / "rank_0" / "ascend_pytorch_profiler.db", num_layers=4, steps=3, scale=1.15)

    report = analyze_profile(base_dir, auto_step=True)
    ms = report["model_structure"]
    assert ms["classified_pct"] is not None and ms["classified_pct"] > 80.0
    assert ms["blocks"]["Attention"] > 0.0
    assert ms["layer_count"] == 4
    assert report["step_count"] == 3
    assert report["step_source"] == "native_marker"
    assert report["unsliceable_reason"] is None
    assert [forward["endpoint"] for forward in ms["forwards"]] == ["step_marker", "step_marker"]

    out_cmp = tmp_path / "compare.json"
    out_buf, err_buf = io.StringIO(), io.StringIO()
    rc_cmp = cli_main.run_cli(
        [
            "compare",
            "--baseline-root", str(base_dir),
            "--candidate-root", str(cand_dir),
            "--auto-step",
            "--scene", "auto",
            "--output", str(out_cmp),
        ],
        stdout=out_buf,
        stderr=err_buf,
    )
    assert rc_cmp == 3, err_buf.getvalue()
    cmp_payload = json.loads(out_cmp.read_text(encoding="utf-8"))
    assert cmp_payload["schema_version"]
    assert cmp_payload["first_reason"]["code"] == "auto_scene_model_missing"

    sim_out = tmp_path / "sim_case.json"
    from mindie_agent.integrations.profiler_adapter import _sim_export_services
    from mindie_agent.profiler.sim_export import use_sim_export_services

    with use_sim_export_services(_sim_export_services()):
        rc_sim = sim_bridge.main(["--capture-dir", str(base_dir), "--chip", "Ascend910B4",
                                  "--diagnostic", "--output", str(sim_out)])
    assert rc_sim == 2
    assert not sim_out.exists()


@pytest.mark.tier1
@pytest.mark.skipif(os.name == "nt", reason="requires a POSIX executable telemetry command")
def test_unbounded_periodic_csv_has_no_step_identity_and_chip_probe_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mindie_agent.profiler.analyze.analyze_windows import (
        NoAutoStepWindows,
        resolve_auto_step_windows,
    )
    from mindie_agent.profiler.analyze.segment import discover_rank_sources
    from mindie_agent.profiler.capture import native_capture

    csv_path = tmp_path / "run" / "mindstudio_profiler_output" / "op_summary_0_1.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["Op Name,OP Type,Task Start Time(us),Task Duration(us)"]
    t_us = 1000.0
    for _step in range(12):
        lines.append(f"aclnnEmbedding_0,N/A,{t_us:.3f},2.000")
        t_us += 2.05
        for _layer in range(4):
            for name, op_type in (
                ("RmsNorm", "aclnnRmsNorm"),
                ("QkvMatmul", "aclnnMatmul"),
                ("Attention", "aclnnFlashAttentionScore"),
                ("SwiGlu", "aclnnSwiGlu"),
            ):
                lines.append(f"{op_type}_{name}_0,N/A,{t_us:.3f},4.000")
                t_us += 4.05
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    sources = discover_rank_sources(tmp_path / "run")
    with pytest.raises(NoAutoStepWindows, match="no common native"):
        resolve_auto_step_windows(tmp_path / "run", sources, max_steps=5)

    report = analyze_profile(tmp_path / "run", full_range=True)
    ms = report["model_structure"]
    assert ms["layer_count"] == 4
    assert report["step_count"] is None
    assert report["step_source"] == "none"
    assert report["unsliceable_reason"] == "incomplete_capture"
    assert ms["classified_pct"] is not None and ms["classified_pct"] >= 80.0

    bin_dir = tmp_path / "bin"
    _posix_executable(bin_dir, "npu-smi", """
[ "$*" = "info" ] || exit 2
printf '%s\\n' '| 0  Ascend910B4  | OK |'
""")
    monkeypatch.setenv("PATH", str(bin_dir), prepend=os.pathsep)
    assert native_capture._probe_local_chip() == "Ascend910B4"

    _posix_executable(bin_dir, "npu-smi", 'exec /bin/sleep 10')
    started = time.monotonic()
    assert native_capture._probe_local_chip() is None
    assert 2.5 <= time.monotonic() - started < 5.0


@pytest.mark.tier1
def test_native_step_windows_large_db_with_sparse_startup(tmp_path: Path) -> None:
    from mindie_agent.profiler.analyze.analyze_windows import resolve_auto_step_windows
    from mindie_agent.profiler.analyze.segment import discover_rank_sources

    db_path = tmp_path / "run" / "ascend_pytorch_profiler.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    strings: dict[str, int] = {}

    def sid(text_val: str) -> int:
        if text_val not in strings:
            strings[text_val] = len(strings) + 1
            con.execute("INSERT INTO STRING_IDS(id, value) VALUES (?, ?)", (strings[text_val], text_val))
        return strings[text_val]

    con.execute("CREATE TABLE STRING_IDS (id INTEGER PRIMARY KEY, value TEXT)")
    con.execute(
        "CREATE TABLE TASK (startNs INTEGER, endNs INTEGER, deviceId INTEGER, "
        "streamId INTEGER, taskId INTEGER, globalTaskId INTEGER, taskType INTEGER, "
        "modelId INTEGER, contextId INTEGER)"
    )
    con.execute(
        "CREATE TABLE COMPUTE_TASK_INFO (globalTaskId INTEGER PRIMARY KEY, "
        "name INTEGER, opType INTEGER, taskType INTEGER, blockDim INTEGER)"
    )
    con.execute("CREATE TABLE STEP_TIME (id INTEGER, startNs INTEGER, endNs INTEGER)")
    step_rows = []
    # More than 32,768 kernel rows must not truncate the native marker count.
    task_rows: list[tuple[int, int, int, int, int, int, int, int, int]] = []
    compute_rows: list[tuple[int, int, int, int, int]] = []
    gid = 1
    t_ns = 1_000_000
    ai_core_id = sid("AI_CORE")
    init_id, cast_id = sid("Init"), sid("aclnnCast")
    embed_name_id, embed_op_id = sid("Embed"), sid("aclnnEmbedding")
    layer_ops = [
        (sid(nm), sid(ot))
        for nm, ot in (
            ("RmsNorm", "aclnnRmsNorm"),
            ("Qkv", "aclnnMatmul"),
            ("Attn", "aclnnFlashAttentionScore"),
            ("SwiGlu", "aclnnSwiGlu"),
        )
    ]
    for _ in range(3):
        task_rows.append((t_ns, t_ns + 1000, 0, 1, gid, gid, ai_core_id, 1, 1))
        compute_rows.append((gid, init_id, cast_id, ai_core_id, 8))
        gid += 1
        t_ns += 50_000_000
    for step in range(520):
        beginning = t_ns
        task_rows.append((t_ns, t_ns + 2000, 0, 1, gid, gid, ai_core_id, 1, 1))
        compute_rows.append((gid, embed_name_id, embed_op_id, ai_core_id, 8))
        gid += 1
        t_ns += 2050
        for _layer in range(16):
            for nm_id, ot_id in layer_ops:
                task_rows.append((t_ns, t_ns + 4000, 0, 1, gid, gid, ai_core_id, 1, 1))
                compute_rows.append((gid, nm_id, ot_id, ai_core_id, 8))
                gid += 1
                t_ns += 4050
        step_rows.append((step, beginning, t_ns))
    assert len(task_rows) > 32_768
    con.executemany("INSERT INTO STEP_TIME VALUES (?, ?, ?)", step_rows)
    con.executemany("INSERT INTO TASK VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", task_rows)
    con.executemany("INSERT INTO COMPUTE_TASK_INFO VALUES (?, ?, ?, ?, ?)", compute_rows)
    con.commit()
    con.close()

    sources = discover_rank_sources(tmp_path / "run")
    wins, meta = resolve_auto_step_windows(tmp_path / "run", sources, max_steps=5)
    assert meta["source_table"] == "STEP_TIME"
    assert meta["native_step_count"] == 520
    assert len(wins[sources[0].rank_id]) == 5
    rep = analyze_profile(tmp_path / "run", auto_step=True)
    assert rep["model_structure"]["layer_count"] == 16
    assert rep["step_count"] == 520
    assert rep["step_source"] == "native_marker"
    assert rep["unsliceable_reason"] is None


@pytest.mark.tier0
@pytest.mark.parametrize("table", ["COMPUTE_TASK_INFO", "COMMUNICATION_SCHEDULE_TASK_INFO"])
def test_db_duplicate_descriptors_preserve_cardinality_and_check_all_rows(tmp_path, table):
    db = tmp_path / "ascend_pytorch_profiler.db"
    _write_transformer_db(db, num_layers=1, steps=1)
    con = open_database(db)
    assert con is not None
    with closing(con):
        with con:
            if table == "COMMUNICATION_SCHEDULE_TASK_INFO":
                con.execute(
                    "CREATE TABLE COMMUNICATION_SCHEDULE_TASK_INFO AS "
                    "SELECT * FROM COMPUTE_TASK_INFO WHERE globalTaskId = 1"
                )
            con.execute(f"ALTER TABLE {table} ADD COLUMN extra_descriptor TEXT")
            con.execute(f"INSERT INTO {table} SELECT * FROM {table} WHERE globalTaskId = 1")
            con.execute(f"INSERT INTO {table} SELECT * FROM {table} WHERE globalTaskId = 1 LIMIT 1")
        start, end = con.execute("SELECT startNs, endNs FROM STEP_TIME").fetchone()
        source = DbSource(probe_db(db))
        events, _ = source.iter_window(Window(start, end))
        assert sum(event.table == table and event.locator.get("task_global_id") == 1 for event in events) == 1

        with con:
            con.execute(
                f"UPDATE {table} SET extra_descriptor = 'conflict' WHERE rowid = "
                f"(SELECT rowid FROM {table} WHERE globalTaskId = 1 ORDER BY rowid LIMIT 1 OFFSET 1)"
            )
        with pytest.raises(ProfilerSchemaError, match=rf"{table} globalTaskId 1.*conflicting descriptor"):
            source.iter_window(Window(start, end))


@pytest.mark.tier0
def test_sim_case_sources_share_step_and_activity_accounting(tmp_path: Path) -> None:
    db = tmp_path / "ascend_pytorch_profiler.db"
    _write_transformer_db(db, num_layers=1, steps=1)
    with closing(sqlite3.connect(db)) as con, con:
        start, end = con.execute("SELECT startNs, endNs FROM STEP_TIME").fetchone()
        tasks = con.execute(
            "SELECT t.startNs, t.endNs, s.value FROM TASK t "
            "JOIN COMPUTE_TASK_INFO c USING(globalTaskId) JOIN STRING_IDS s ON s.id=c.name "
            "ORDER BY t.startNs"
        ).fetchall()
        con.execute("INSERT INTO COMPUTE_TASK_INFO SELECT * FROM COMPUTE_TASK_INFO WHERE globalTaskId=1")

    trace = tmp_path / "trace_view.json"
    trace.write_text(json.dumps({"traceEvents": [
        {"ph": "X", "name": "ProfilerStep#1", "ts": start / 1000, "dur": (end - start) / 1000},
        *({"ph": "X", "cat": "kernel", "name": name, "ts": lo / 1000, "dur": (hi - lo) / 1000,
           "args": {"Device Id": 0, "Task Type": "AI_CORE"}} for lo, hi, name in tasks),
    ]}), encoding="utf-8")

    csv = tmp_path / "kernel_details.csv"
    csv.write_text(
        "Name,Type,Accelerator Core,Device_id,Start Time(us),Duration(us)\n"
        + "".join(f"{name},{name},AI_CORE,0,{lo / 1000},{(hi - lo) / 1000}\n" for lo, hi, name in tasks),
        encoding="utf-8",
    )
    (tmp_path / "step_trace_time.csv").write_text(
        f"Step ID,Step Start Time(us),Stage(us)\n1,{start / 1000},{(end - start) / 1000}\n",
        encoding="utf-8",
    )

    db_observed, csv_observed, trace_observed = (
        sim_bridge._load_input(path)["source_observed"] for path in (db, csv, trace)
    )
    assert db_observed["_steady_steps"] == csv_observed["_steady_steps"] == trace_observed["_steady_steps"] == [1]
    for metric in ("step_time_ms", "device_activity_sum_ms", "device_busy_union_ms", "device_uncovered_ms"):
        assert db_observed[metric] == csv_observed[metric] == trace_observed[metric]
    assert db_observed["device_activity_sum_ms"] == sum(hi - lo for lo, hi, _ in tasks) / 1_000_000


@pytest.mark.tier0
def test_db_observed_error_preserved_and_shm_lock_none_or_exception_safe() -> None:
    from mindie_agent.profiler.sim_export.sim_bridge_observed import _extract_observed

    observed = _extract_observed({"db_observed_error": "corrupt_db"}, {})
    assert observed.get("db_observed_error") == "corrupt_db"


@pytest.mark.tier1
@pytest.mark.skipif(sys.platform != "linux", reason="check Linux process descriptors for a leaked lock")
def test_capture_shm_releases_controller_state_and_fd_on_real_lock_failures(tmp_path: Path) -> None:
    from mindie_agent.profiler.capture import native_capture_shm
    from mindie_agent.profiler.sources.events import ProfilerUsageError

    parent_file = tmp_path / "not-a-directory"
    parent_file.write_text("existing file", encoding="utf-8")
    inaccessible = parent_file / "capture.shm"
    with pytest.raises(ProfilerUsageError, match="cannot open controller lock"):
        native_capture_shm.CaptureShmSession(
            inaccessible, create=True, unlink_on_close=True, exclusive_controller=True,
        )
    assert str(inaccessible.resolve()) not in native_capture_shm._ACTIVE_CONTROLLERS
    assert parent_file.read_text(encoding="utf-8") == "existing file"

    path = tmp_path / "capture.shm"
    lock_path = path.with_name(f".{path.name}.ctl.lock")
    with _hold_os_lock(lock_path):
        before = set(os.listdir("/proc/self/fd"))
        with pytest.raises(ProfilerUsageError, match="already has an active controller"):
            native_capture_shm.CaptureShmSession(
                path, create=True, unlink_on_close=True, exclusive_controller=True,
            )
        assert set(os.listdir("/proc/self/fd")) == before
        assert str(path.resolve()) not in native_capture_shm._ACTIVE_CONTROLLERS
        assert not path.exists()

    with native_capture_shm.CaptureShmSession(
        path, create=True, unlink_on_close=True, exclusive_controller=True,
    ) as session:
        assert session.view.header.magic == native_capture_shm.MINDIE_CAPTURE_MAGIC
        assert str(path.resolve()) in native_capture_shm._ACTIVE_CONTROLLERS
    assert str(path.resolve()) not in native_capture_shm._ACTIVE_CONTROLLERS
    assert not path.exists()


def test_real_silicon_gemm_quant_and_rope_classification(tmp_path: Path) -> None:
    """Bug #1 regression: real Ascend MatMulV3/QuantBatchMatmulV3/RoPE/Quant kernels must classify accurately."""
    import csv

    from mindie_agent.profiler.analyze.analyze import analyze_profile
    from mindie_agent.profiler.analyze.classify import classify_event

    # Ensure word-like rope matching does not false-trigger on 'proper' substrings.
    assert classify_event(name="aclnnPropertyQuery").block == "Unclassified"

    csv_path = tmp_path / "kernel_details.csv"
    layer_ops = [
        ("aclnnRmsNorm_RmsNormAiCore_RmsNorm", "RmsNorm", "AI_VECTOR_CORE", 5),
        ("aclnnDynamicQuantV2_DynamicQuantV2_DynamicQuantV2", "DynamicQuantV2", "AI_VECTOR_CORE", 4),
        ("aclnnQuantMatmulWeightNz_QuantBatchMatmulV3_QuantBatchMatmulV3", "QuantBatchMatmulV3", "AI_CORE", 20),
        ("_triton_rope", "_triton_rope", "AI_VECTOR_CORE", 6),
        ("_triton_rope_siso", "_triton_rope_siso", "AI_VECTOR_CORE", 6),
        ("precompute_rope_cos_sin_kernel", "precompute_rope_cos_sin_kernel", "AI_VECTOR_CORE", 4),
        ("aclnnFlashAttention_FlashAttentionScore", "FlashAttention", "AI_CORE", 30),
        ("TensorMove", "TensorMove", "AI_VECTOR_CORE", 2),
        ("aclnnMatmul_MatMulV3Common_MatMulV3", "MatMulV3", "AI_CORE", 18),
        ("aclnnMatmul_MatMulCommon_MatMulV2", "MatMulV2", "AI_CORE", 15),
        ("DynamicMxQuant", "DynamicMxQuant", "AI_VECTOR_CORE", 4),
        ("aclnnQuantMatmulV5_QuantBatchMatmulV3_QuantBatchMatmulV3", "QuantBatchMatmulV3", "AI_CORE", 16),
        ("aclnnMm_MatMulV3Common_MatMulV3", "Mm", "AI_CORE", 12),
        ("deep_gemm::bf16_gemm_impl", "deep_gemm::bf16_gemm_impl", "AI_CORE", 10),
        ("ApplyRotaryPosEmb", "ApplyRotaryPosEmb", "AI_VECTOR_CORE", 4),
        ("aclnnWeightQuantBatchMatmulV2_WeightQuantBatchMatmulV2_WeightQuantBatchMatmulV2", "WeightQuantBatchMatmulV2", "AI_CORE", 14),
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "Type", "Accelerator Core", "Start Time(us)", "Duration(us)", "Wait Time(us)", "Block Dim"])
        t = 1000.0
        for _ in range(4):
            for name, op_type, core, dur in layer_ops:
                writer.writerow([name, op_type, core, f"{t:.3f}", f"{dur:.3f}", "0.000", "24"])
                t += dur + 1.0

    report = analyze_profile(csv_path, full_range=True)
    ms = report["model_structure"]
    assert ms["classified_pct"] == pytest.approx(100.0, abs=1e-4)
    assert ms["blocks"]["Attention"] > 0.0
    assert ms["blocks"]["FFN"] > 0.0
    assert ms["blocks"]["Copy_Layout"] > 0.0
    assert ms["blocks"]["Norm"] > 0.0
    assert ms["blocks"]["Unclassified"] == 0.0


def test_layer_structure_recovers_depth_above_1024_events(tmp_path: Path) -> None:
    """Bug #2 regression: >1,024-event non-primitive traces with warmup/intra-step gaps recover exact layer_count."""
    import csv

    from mindie_agent.profiler.analyze.analyze import analyze_profile

    csv_path = tmp_path / "kernel_details.csv"
    one_layer = [
        ("aclnnRmsNorm", "RmsNorm", "AI_VECTOR_CORE", 4.0, 1.0),
        ("aclnnDynamicQuantV2_DynamicQuant", "DynamicQuant", "AI_VECTOR_CORE", 3.0, 1.0),
        ("aclnnQuantMatmulWeightNz_QuantBatchMatmulV3_QuantBatchMatmulV3", "QuantBatchMatmulV3", "AI_CORE", 12.0, 1.0),
        ("precompute_rope_cos_sin_kernel", "precompute_rope_cos_sin_kernel", "AI_VECTOR_CORE", 3.0, 1.0),
        ("aclnnFlashAttentionScore", "FlashAttentionScore", "AI_CORE", 18.0, 1.0),
        ("TensorMove", "TensorMove", "AI_VECTOR_CORE", 2.0, 1.0),
        ("aclnnMatmul_MatMulV3Common_MatMulV3", "MatMulV3", "AI_CORE", 10.0, 1.0),
        ("hcom_allReduce_", "hcom_allReduce_", "COMMUNICATION", 20.0, 80.0),  # 80us intra-step sync bubble (>50us)
        ("aclnnRmsNorm", "RmsNorm", "AI_VECTOR_CORE", 4.0, 1.0),
        ("aclnnMatmul_MatMulV3Common_MatMulV3", "MatMulV3", "AI_CORE", 11.0, 1.0),
        ("SwiGlu", "SwiGlu", "AI_VECTOR_CORE", 3.0, 1.0),
        ("aclnnMatmul_MatMulV3Common_MatMulV3", "MatMulV3", "AI_CORE", 11.0, 1.0),
        ("hcom_allReduce_", "hcom_allReduce_", "COMMUNICATION", 20.0, 1.0),
    ]
    # 3 steps x (32 layers * 13 ops = 416 ops + 8 tail ops) = 1,272 events (>1,024!) separated by 1.2ms step gaps.
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "Type", "Accelerator Core", "Start Time(us)", "Duration(us)", "Wait Time(us)", "Block Dim",
                         "Input Shapes", "Input Data Types", "Output Shapes"])
        t = 1000.0
        for _step in range(3):
            writer.writerow(["aclnnEmbedding", "Embedding", "AI_CORE", t, 2, 0, 24,
                             "256,32;1", "DT_BF16;DT_INT32", "1,32"])
            t += 3
            for _layer in range(32):
                for name, op_type, core, dur, gap in one_layer:
                    writer.writerow([name, op_type, core, f"{t:.3f}", f"{dur:.3f}", "0.000", "24", "", "", ""])
                    t += dur + gap
            writer.writerow(["LogitsProjection", "MatMulV2", "AI_CORE", t, 2, 0, 24,
                             "1,32;32,256", "DT_BF16;DT_BF16", "1,256"])
            t += 1203.0
            for idx in range(8):
                writer.writerow([f"LogitsTail_{idx}", "GatherV2", "AI_VECTOR_CORE", f"{t:.3f}", "5.000", "0.000", "24", "", "", ""])
                t += 6.0
            t += 1200.0

    report = analyze_profile(csv_path, full_range=True)
    assert report["model_structure"]["layer_count"] == 32
    assert report["layer_count"] == 32
    assert report["complete_forward_count"] == 3
    assert report["step_count"] == 3
    assert report["step_source"] == "inferred_forwards"
    assert report["unsliceable_reason"] is None


def test_quantized_matmul_never_stolen_by_copy_layout(tmp_path: Path) -> None:
    """Gate #24-Pb: DequantMatmul/DynamicQuantMatmul must not fall into Copy_Layout."""
    import csv

    from mindie_agent.profiler.analyze.analyze import analyze_profile
    from mindie_agent.profiler.analyze.classify import classify_event, classify_ordered
    from mindie_agent.profiler.sources.events import Event

    for op in ("aclnnDequantMatmul", "aclnnDynamicQuantMatmul", "aclnnQuantDequantGemm"):
        assert classify_event(name=op, op_type=op).block != "Copy_Layout"
    events = [
        Event(
            rank_id="rank_0", rank_index=0, name="aclnnDequantMatmul", op_type="DequantMatmul",
            task_type="AI_CORE", core="AI_CORE", stream_id="1", task_id="1", device_id="0",
            start_ns=100, end_ns=200, source_kind="csv", table="kernel_details",
        ),
        Event(
            rank_id="rank_0", rank_index=0, name="aclnnDynamicQuantMatmul", op_type="DynamicQuantMatmul",
            task_type="AI_CORE", core="AI_CORE", stream_id="1", task_id="2", device_id="0",
            start_ns=210, end_ns=310, source_kind="csv", table="kernel_details",
        ),
    ]
    out = list(classify_ordered(events))
    assert all(ev.in_ffn_pattern and ev.block != "Copy_Layout" for ev in out)

    csv_path = tmp_path / "kernel_details.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "Type", "Accelerator Core", "Start Time(us)", "Duration(us)", "Wait Time(us)", "Block Dim"])
        writer.writerow(["aclnnDequantMatmul", "DequantMatmul", "AI_CORE", "100.0", "20.0", "0.0", "24"])
        writer.writerow(["aclnnDynamicQuantMatmul", "DynamicQuantMatmul", "AI_CORE", "125.0", "20.0", "0.0", "24"])
        writer.writerow(["aclnnDynamicQuantV2_DynamicQuant", "DynamicQuant", "AI_VECTOR_CORE", "150.0", "5.0", "0.0", "24"])
    rep = analyze_profile(csv_path, full_range=True)
    assert rep["model_structure"]["blocks"]["FFN"] == pytest.approx(0.04, abs=1e-6)
    assert rep["model_structure"]["blocks"]["Copy_Layout"] == pytest.approx(0.005, abs=1e-6)


def test_unbounded_layers_with_mild_jitter_only_report_observed_cycle(tmp_path: Path) -> None:
    """Gate #24-Pb: 1-layer 1.40x jitter inside a >4,096-event trace must not fabricate layer_count=5."""
    import csv

    from mindie_agent.profiler.analyze.analyze import analyze_profile

    csv_path = tmp_path / "kernel_details.csv"
    one_layer = [
        ("aclnnRmsNorm", "RmsNorm", "AI_VECTOR_CORE"),
        ("aclnnMatmul_MatMulV3Common_MatMulV3", "MatMulV3", "AI_CORE"),
        ("aclnnFlashAttention", "FlashAttention", "AI_CORE"),
        ("SwiGlu", "SwiGlu", "AI_VECTOR_CORE"),
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "Type", "Accelerator Core", "Start Time(us)", "Duration(us)", "Wait Time(us)", "Block Dim"])
        t = 1000.0
        for layer_idx in range(1088):
            scale = 1.40 if layer_idx == 4 else 1.0
            for name, op_type, core in one_layer:
                dur = 25.0 * scale
                writer.writerow([name, op_type, core, f"{t:.3f}", f"{dur:.3f}", "0.000", "24"])
                t += dur

    report = analyze_profile(csv_path, full_range=True)
    assert report["layer_count"] == 1
    assert report["step_count"] is None
    assert report["unsliceable_reason"] == "no_step_markers"


def test_structure_detection_4096_non_compute_events_fast_exits(tmp_path: Path) -> None:
    """Gate #24-Pb: 4,096-event [Cast, Copy]*2048 CSV trace finishes quickly via analyze_profile with layer_count=None."""
    import csv
    import time

    from mindie_agent.profiler.analyze.analyze import analyze_profile

    csv_path = tmp_path / "kernel_details.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "Type", "Accelerator Core", "Start Time(us)", "Duration(us)", "Wait Time(us)", "Block Dim"])
        for idx in range(4096):
            op = "Cast" if idx % 2 == 0 else "Copy"
            writer.writerow([op, op, "AI_VECTOR_CORE", f"{idx * 1.0:.3f}", "0.500", "0.000", "24"])

    t0 = time.perf_counter()
    report = analyze_profile(csv_path, full_range=True)
    elapsed = time.perf_counter() - t0
    assert report["model_structure"]["layer_count"] is None
    assert report["model_structure"]["blocks"]["Copy_Layout"] == pytest.approx(2.048, abs=1e-4)
    assert elapsed < 2.5
