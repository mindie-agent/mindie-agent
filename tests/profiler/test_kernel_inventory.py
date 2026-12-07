# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Reuse real A3/A5 export excerpts; never submit a hardware workload."""
import csv
import json
import shutil
import sqlite3
import tarfile
from pathlib import Path, PureWindowsPath

import pytest

from mindie_agent.profiler.abi.kernel_inventory import (
    _capture,
    _event,
    build_inventory,
    csv_rows,
)
from mindie_agent.profiler.analyze.analyze import analyze_profile
from mindie_agent.profiler.sources.events import ProfilerUsageError, Window

FIXTURES = Path(__file__).parent / "fixtures" / "kernel_inventory"


def _context():
    return {"hardware_key": "Ascend910_9362", "environment_key": "real-a3-excerpt",
            "capture_group": "real-a3-excerpt", "split": "unassigned"}


def test_fast_worker_file_and_directory_ingest_preserve_capture_aggregates(tmp_path):
    worker = tmp_path / "worker_pid123_dev0_gen7.json"
    worker.write_text(json.dumps({
        "observed_event_span_ns": 50_000,
        "device_busy_union_ns": 30_000,
        "exposed_comm_ns": 0,
        "device_uncovered_ns": 20_000,
        "interval_count": 3,
        "mspti_records_dropped": 1,
        "operators": [
            {"kind": "kernel", "name": "FlashAttention", "op_type": "FlashAttention",
             "total_ns": 20_000, "max_ns": 12_000, "count": 2},
            {"kind": "kernel", "name": "RmsNorm", "op_type": "RmsNorm",
             "total_ns": 10_000, "max_ns": 10_000, "count": 1},
        ],
    }), encoding="utf-8")
    for root in (worker, tmp_path):
        report = analyze_profile(root, auto_step=True)
        assert report["aggregate_only"] is True
        assert report["layer_count"] is None
        window, = report["window_accounting"]
        assert window["rank_id"] == "dev0_pid123_gen7"
        assert window["event_count"] == 3
        assert window["device_busy_union_ms"] == pytest.approx(0.03)
        assert window["device_uncovered_ms"] == pytest.approx(0.02)
        assert {row["code"] for row in report["degradation_reasons"]} == {"capture_records_dropped"}
        top, norm = report["top_hotspot_kernels"]
        assert top["name"] == top["kernel_name"] == "FlashAttention"
        assert top["total_ms"] == top["measured_device_ms_total"] == pytest.approx(0.02)
        assert top["measured_device_ms_p50"] is None
        assert norm["semantic_block"] == "Norm"
        with pytest.raises(ProfilerUsageError, match="whole-capture aggregates"):
            analyze_profile(root, windows=[Window(0, 20_000)])
        with pytest.raises(ProfilerUsageError, match="source"):
            analyze_profile(root, full_range=True, source="db")


def test_real_export_columns_keep_multi_input_shapes_and_distinct_dtypes():
    with (FIXTURES / "a3_kernel_details.csv").open() as stream:
        row = next(r for r in csv_rows(stream) if r["type"] == "Index")
    first = _event(row, _context(), "capture")
    assert first[3]["input_shapes"] == "8;1;1;8192"
    assert first[3]["input_dtypes"] == "INT32;INT64;INT64;INT64"
    changed = _event({**row, "input_dtypes": "INT64;INT64;INT64;INT64"}, _context(), "capture")
    assert first[0] != changed[0]
    with (FIXTURES / "a5_op_summary.csv").open() as stream:
        a5 = next(csv_rows(stream))
    assert a5["duration_us"] == "3.186"
    assert a5["type"] == "Fill"
    assert a5["core"] == "AI_VECTOR_CORE"


def test_copied_csv_archive_and_second_import_do_not_duplicate_measurements(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    first = source / "kernel_details.csv"
    shutil.copyfile(FIXTURES / "a3_kernel_details.csv", first)
    shutil.copyfile(first, source / "copy_kernel_details.csv")
    with tarfile.open(source / "captured.tgz", "w:gz") as archive:
        archive.add(first, arcname="raw/kernel_details.csv")
    manifest = {"roots": [str(source)], "contexts": [{"prefix": str(source), "context": _context()}]}
    output = tmp_path / "inventory"
    result = build_inventory(manifest, output)
    assert result["calls"] == 32
    assert result["raw_rows"] == 96
    assert result["duplicate_rows"] == 64
    assert not result["failures"]
    again = build_inventory(manifest, output)
    assert again["calls"] == 32
    assert again["duplicate_rows"] == 64
    assert again["source_actions"] == {"completed": 0, "reused": 3}
    with sqlite3.connect(output / "kernels.sqlite") as connection:
        assert connection.execute("SELECT SUM(calls) FROM costs").fetchone()[0] == 32


def test_missing_metadata_and_heldout_are_in_inventory_but_not_cost_candidates(tmp_path):
    source = tmp_path / "kernel_details.csv"
    shutil.copyfile(FIXTURES / "a3_kernel_details.csv", source)
    result = build_inventory({"roots": [str(source)]}, tmp_path / "unknown")
    assert result["cost_variants"] == 0
    assert result["gap_reasons"]["missing_hardware_key"] > 0
    result = build_inventory({"roots": [str(source)], "contexts": [
        {"prefix": str(tmp_path), "context": {**_context(), "split": "heldout"}}
    ]}, tmp_path / "heldout")
    assert result["cost_variants"] == 0
    assert result["gap_reasons"]["heldout_not_for_calibration"] > 0


def test_corrected_context_reclassifies_existing_observations_without_double_counting(tmp_path):
    source = tmp_path / "kernel_details.csv"
    shutil.copyfile(FIXTURES / "a3_kernel_details.csv", source)
    output = tmp_path / "inventory"
    unknown = build_inventory({"roots": [str(source)]}, output)
    corrected = build_inventory({"roots": [str(source)], "contexts": [
        {"prefix": str(tmp_path), "context": _context()}
    ]}, output)
    assert corrected["calls"] == unknown["calls"] == 32
    assert corrected["cost_variants"] > 0
    assert "missing_hardware_key" not in corrected["gap_reasons"]


def test_profile_cell_paths_keep_equal_helper_shapes_in_separate_capture_conditions(tmp_path):
    root = tmp_path / "raw"
    for cell in ("prof_p4096_c1", "prof_p16384_c1"):
        target = root / cell / "kernel_details.csv"
        target.parent.mkdir(parents=True)
        shutil.copyfile(FIXTURES / "a3_kernel_details.csv", target)
    result = build_inventory({"roots": [str(root)], "contexts": [
        {"prefix": str(root), "context": _context()}
    ]}, tmp_path / "inventory")
    assert result["calls"] == 64
    assert result["duplicate_rows"] == 0


def test_windows_capture_cells_keep_real_occurrences_separate_from_archive_copies():
    with (FIXTURES / "a3_kernel_details.csv").open() as stream:
        row = next(csv_rows(stream))
    paths = [PureWindowsPath("C:/captures/raw") / cell / "kernel_details.csv"
             for cell in ("prof_p4096_c1", "prof_p16384_c1")]
    captures = [_capture(path, "", _context()) for path in paths]
    assert _event(row, _context(), captures[0])[0] != _event(row, _context(), captures[1])[0]
    assert captures[0] == _capture(paths[0], "raw/prof_p4096_c1/kernel_details.csv", _context())


def test_retained_pp4_task_time_export_keeps_observations_and_missing_signatures(tmp_path):
    source = tmp_path / "s0-task_time.csv"
    shutil.copyfile(FIXTURES / "a5_task_time.csv", source)
    with source.open() as stream:
        first = next(csv_rows(stream))
    assert first["duration_us"] == "5.248"
    assert first["core"] == "MEMCPY_ASYNC"
    result = build_inventory({"roots": [str(source)], "contexts": [
        {"prefix": str(tmp_path), "context": _context()}
    ]}, tmp_path / "inventory")
    assert result["calls"] == 32
    assert result["cost_variants"] == 0
    assert result["gap_reasons"]["memory_task_use_existing_transfer_model"] > 0


def _copied_capture(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    first = source / "a_kernel_details.csv"
    second = source / "b_kernel_details.csv"
    shutil.copyfile(FIXTURES / "a3_kernel_details.csv", first)
    shutil.copyfile(first, second)
    manifest = {"roots": [str(source)], "contexts": [
        {"prefix": str(source), "context": _context()}]}
    return first, second, manifest


def _change_first_duration(path, value):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    column = next(field for field in fields if "Duration" in field)
    rows[0][column] = value
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def test_replacing_one_copy_retains_occurrences_still_present_in_an_unchanged_copy(tmp_path):
    first, _, manifest = _copied_capture(tmp_path)
    output = tmp_path / "incremental"
    before = build_inventory(manifest, output)
    assert before["calls"] == 32
    _change_first_duration(first, "999.125")
    incremental = build_inventory(manifest, output)
    fresh = build_inventory(manifest, tmp_path / "fresh")
    # One updated occurrence and its original are both present across the two
    # current files; the remaining 31 observations are still duplicate copies.
    assert fresh["calls"] == 33
    assert incremental["calls"] == fresh["calls"]
    with sqlite3.connect(output / "kernels.sqlite") as connection:
        assert connection.execute("SELECT SUM(calls) FROM costs").fetchone()[0] == 33


def test_failed_replacement_does_not_invalidate_a_successful_duplicate_source(tmp_path):
    first, _, manifest = _copied_capture(tmp_path)
    output = tmp_path / "incremental"
    assert build_inventory(manifest, output)["calls"] == 32
    _change_first_duration(first, "malformed")
    failed = build_inventory(manifest, output)
    assert len(failed["failures"]) == 1
    assert failed["source_status"]["failed"] == 1
    assert failed["calls"] == 32
    # Repairing the failed copy restores source completeness, not 32 extra
    # measurements. Raw events also retain a usable source for catalogue reads.
    shutil.copyfile(FIXTURES / "a3_kernel_details.csv", first)
    repaired = build_inventory(manifest, output)
    assert not repaired["failures"]
    assert repaired["calls"] == 32
    with sqlite3.connect(output / "kernels.sqlite") as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM events e JOIN sources s ON s.id=e.source "
            "WHERE s.status!='completed'").fetchone()[0] == 0


def test_replaced_archive_drops_removed_members_without_retaining_old_costs(tmp_path):
    archive_path = tmp_path / "capture.tgz"
    fixture = FIXTURES / "a3_kernel_details.csv"
    members = ["prof_p4096_c1/kernel_details.csv", "prof_p16384_c1/kernel_details.csv"]
    with tarfile.open(archive_path, "w:gz") as archive:
        for member in members:
            archive.add(fixture, arcname=member)
    manifest = {"roots": [str(archive_path)], "contexts": [
        {"prefix": str(tmp_path), "context": _context()}]}
    output = tmp_path / "incremental"
    assert build_inventory(manifest, output)["calls"] == 64
    with tarfile.open(archive_path, "w:gz") as archive:
        archive.add(fixture, arcname=members[0])
    incremental = build_inventory(manifest, output)
    fresh = build_inventory(manifest, tmp_path / "fresh")
    assert fresh["calls"] == 32
    assert incremental["calls"] == fresh["calls"]


def test_failed_new_source_removes_flushed_partial_occurrences(tmp_path):
    with (FIXTURES / "a3_kernel_details.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    duration = next(field for field in fields if "Duration" in field)
    source = tmp_path / "kernel_details.csv"
    with source.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        # Repeated captured records cross a committed import batch. An invalid
        # final record must not leave partial observations in catalogue reads.
        for _ in range(129):
            writer.writerows(rows)
        writer.writerow({**rows[0], duration: "malformed"})
    output = tmp_path / "inventory"
    result = build_inventory({"roots": [str(source)]}, output)
    assert len(result["failures"]) == 1
    assert result["calls"] == 0
    with sqlite3.connect(output / "kernels.sqlite") as connection:
        assert connection.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 0


def test_legacy_catalogue_migration_rereads_unchanged_copy_outside_current_roots(tmp_path):
    first, second, manifest = _copied_capture(tmp_path)
    output = tmp_path / "inventory"
    assert build_inventory(manifest, output)["calls"] == 32
    # The original schema recorded only the first copy in events.source.
    # Removing copy memberships reproduces that retained on-disk schema.
    with sqlite3.connect(output / "kernels.sqlite") as connection:
        connection.execute("DROP TABLE IF EXISTS event_sources")
    _change_first_duration(first, "999.125")
    narrowed = {**manifest, "roots": [str(first)]}
    migrated = build_inventory(narrowed, output)
    assert not migrated["failures"]
    assert migrated["calls"] == 33
    with sqlite3.connect(output / "kernels.sqlite") as connection:
        assert connection.execute(
            "SELECT COUNT(*) FROM events e JOIN sources s ON s.id=e.source "
            "WHERE s.path=?", (str(second.resolve()),)).fetchone()[0] > 0



def test_bug94_kernels_cli_emits_pure_json_stdout_and_progress_to_stderr(tmp_path, capsys):
    """BUG-94: `profiler kernels --root ... --output-dir ... --json` keeps stdout pure JSON while sending progress to stderr."""
    from mindie_agent.profiler.cli import main as profiler_cli

    root = tmp_path / "capture"
    root.mkdir()
    src_csv = FIXTURES / "a3_kernel_details.csv"
    dst_csv = root / "kernel_details.csv"
    dst_csv.write_bytes(src_csv.read_bytes())

    out_dir = tmp_path / "out_inv"
    rc = profiler_cli.run_cli(["kernels", "--root", str(root), "--output-dir", str(out_dir), "--json"])
    captured = capsys.readouterr()
    assert rc == 0
    assert "inventory 1/1" in captured.err
    assert "inventory 1/1" not in captured.out
    parsed = json.loads(captured.out)
    assert isinstance(parsed, dict)
    assert parsed["source_files"] == 1
