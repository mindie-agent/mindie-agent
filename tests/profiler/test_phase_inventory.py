# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Read real SQLite tables through the profiler entrypoint without exporting any raw artifacts."""

from __future__ import annotations

import hashlib
import json
from contextlib import closing
from pathlib import Path

import pytest
from mindie_agent.cli.main import main
from mindie_agent.core.sqlite import open_database
from mindie_agent.profiler import (
    ProfilerQueryError,
    ProfilerSchemaError,
    ProfilerUsageError,
    inventory_phases,
)


def _scheduler_db(path: Path, table: str) -> None:
    labels = (
        "_prepare_prefill_inputs_kernel", "execute_context_2(512)_generation_0(0)",
        "execute_17_context_1(sq16sk16sqsq256sqsk256)_generation_1(sq1sk10sqsq1sqsk10)",
        "execute_context_0(0)_generation_4(16)", "execute_context_0(0)_generation_4(16)",
        "execute_context_0(0)_generation_1(4)", "execute_context_0(0)_generation_0(0)",
    )
    with closing(open_database(path)) as con, con:
        con.execute("CREATE TABLE STRING_IDS(id INTEGER PRIMARY KEY, value TEXT)")
        con.execute(f"CREATE TABLE {table}(startNs INTEGER, endNs INTEGER, name)")
        for index, label in enumerate(labels):
            con.execute("INSERT INTO STRING_IDS VALUES (?, ?)", (index, label))
            con.execute(f"INSERT INTO {table} VALUES (?, ?, ?)",
                        (index * 100, (index + 1) * 100, index if index % 2 else label))
        # A phase-only scan must not join the rest of the DB.
        con.execute("CREATE TABLE TASK_PMU_INFO(unrelated)")


@pytest.mark.parametrize("table", ["PYTORCH_API", "MSTX_EVENTS"])
def test_phase_inventory_separates_load_from_work(tmp_path: Path, capsys: pytest.CaptureFixture[str], table: str) -> None:
    db = tmp_path / "msprof_rank0.db"
    _scheduler_db(db, table)
    before = hashlib.sha256(db.read_bytes()).digest()
    assert main(["profiler", "inventory", "--root", str(tmp_path), "--phases", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)["payload"]
    assert report["mode"] == "phases" and report["rank_count"] == 1
    assert "profiler analyze --decode-requests DIR" in report["decode_hint"]
    assert "profile-requests.json" in report["decode_hint"] and "clock-pairs.json" in report["decode_hint"]
    rank, = report["ranks"]
    assert rank["basis"] == "scheduled_batch" and rank["source_table"] == table
    assert rank["count"] == 5
    intervals = rank["intervals"]
    assert [(r["workload"], r["load"], r["count"]) for r in intervals] == [
        ("prefill", "ramp_up", 1), ("mixed_pd", "ramp_up", 1), ("decode", "stable", 2),
        ("decode", "drain", 1),
    ]
    assert intervals[1]["prefill_tokens"] == 16 and intervals[1]["decode_requests"] == 1
    assert [r["steady_decode_candidate"] for r in intervals] == [False, False, True, False]
    assert (intervals[2]["start_ns"], intervals[2]["end_ns"]) == (300, 500)
    assert hashlib.sha256(db.read_bytes()).digest() == before
    assert not list(tmp_path.rglob("*.csv"))


def test_smaller_wave_and_long_remote_preview(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    db = tmp_path / "msprof_rank0.db"
    _scheduler_db(db, "MSTX_EVENTS")
    with closing(open_database(db)) as con, con:
        # A fresh wave has a smaller steady batch than both the previous wave
        # and its own prefill. Then P+D work alternates with generation.
        labels = [
            "execute_context_6(1024)_generation_0(0)",
            *(["execute_context_0(0)_generation_2(8)"] * 3),
            *(["execute_context_1(64)_generation_1(4)", "execute_context_0(0)_generation_2(8)"] * 50),
        ]
        con.executemany("INSERT INTO MSTX_EVENTS VALUES (?, ?, ?)",
                        [(i * 100, (i + 1) * 100, label) for i, label in enumerate(labels, 10)])
    monkeypatch.setenv("MINDIE_PROFILER_MAX_RETURN_BYTES", "4096")
    cmd = ["profiler", "inventory", "--root", str(db), "--phases"]
    assert main(cmd) == 0
    raw = capsys.readouterr().out
    summary = json.loads(raw)
    assert len(raw.encode()) <= 4096 and "--output" in summary["hint"]
    assert summary["interval_count"] == 106 and summary["steady_decode_intervals"] == 2
    assert "--decode-requests" in summary["decode_hint"]
    best, = (row for row in summary["phase_preview"] if row["steady_decode_candidate"])
    assert best["decode_requests"] == 2 and best["count"] == 3 and best["basis"] == "scheduled_batch"
    output = tmp_path / "all.json"
    assert main([*cmd, "--output", str(output), "--json"]) == 0
    receipt = json.loads(capsys.readouterr().out)["payload"]
    assert receipt["phase_preview"] == summary["phase_preview"]
    intervals = json.loads(output.read_text())["ranks"][0]["intervals"]
    assert len(intervals) == 106 and intervals[4]["load"] == "ramp_up"
    assert intervals[5]["load"] == "stable" and intervals[5]["count"] == 3


def test_projection_never_invents_mixed_batches_from_non_batch_names(tmp_path: Path) -> None:
    db = tmp_path / "msprof_rank0.db"
    with closing(open_database(db)) as con, con:
        con.execute("CREATE TABLE PYTORCH_API(startNs, endNs, name)")
        con.executemany("INSERT INTO PYTORCH_API VALUES (1, 20, ?)", [
            ("_prepare_prefill_inputs_kernel",), ("_prepare_decode_inputs_kernel",),
            ("execute_context_0(1)_generation_3(1)",), ("prefix_execute_context_1(1)_generation_1(1)",),
        ])
    result = inventory_phases(db)
    assert result["ranks"][0]["intervals"] == []
    assert "decode_hint" not in result
    assert result["limitations"][0]["code"] == "no_scheduler_or_complete_primary"


def test_invalid_phase_scopes_stop_before_measurement(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = tmp_path / "msprof_rank0.db"
    _scheduler_db(db, "MSTX_EVENTS")
    with pytest.raises(ProfilerQueryError, match="max-rows"):
        inventory_phases(db, max_rows=1)
    for args in (["--max-rows", "5"], ["--decode-requests", str(tmp_path)], ["--phases", "--verify-bundles"]):
        assert main(["profiler", "inventory", "--root", str(db), *args]) == 2
        assert "--phases" in "".join(capsys.readouterr())
    with closing(open_database(db)) as con, con:
        con.execute("INSERT INTO MSTX_EVENTS VALUES(150, 160, 'execute_context_0(0)_generation_1(1)')")
    with pytest.raises(ProfilerSchemaError, match="Overlapping"):
        inventory_phases(db)


def test_multiple_rank_timing_requires_explicit_scope(tmp_path: Path) -> None:
    for rank in ("rank_0", "rank_1"):
        directory = tmp_path / rank
        directory.mkdir()
        _scheduler_db(directory / "msprof_1.db", "PYTORCH_API")
    report = inventory_phases(tmp_path)
    assert report["rank_count"] == 2
    with pytest.raises(ProfilerUsageError, match="one --rank"):
        inventory_phases(tmp_path, decode_requests=tmp_path)
    assert inventory_phases(tmp_path, ranks=["1"])["rank_count"] == 1


def test_db_only_export_reuses_complete_artifacts(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = tmp_path / "rank_0_ascend_pt"
    (root / "PROF_001").mkdir(parents=True)
    output = root / "ASCEND_PROFILER_OUTPUT"
    output.mkdir()
    db = output / "ascend_pytorch_profiler_0.db"
    _scheduler_db(db, "PYTORCH_API")
    before = db.stat()
    assert main(["profiler", "export-raw", "--root", str(root), "--db-only", "--cpu-only"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["offline_exported_dirs"] == [] and result["db_dir_count"] == 1 and result["csv_dir_count"] == 0
    assert db.stat().st_mtime_ns == before.st_mtime_ns


def test_raw_only_phase_inventory_does_not_start_vendor_tools(tmp_path: Path) -> None:
    raw = tmp_path / "rank_0_ascend_pt" / "PROF_001"
    raw.mkdir(parents=True)
    with pytest.raises(ProfilerUsageError):
        inventory_phases(tmp_path)
    assert list(raw.parent.iterdir()) == [raw]
