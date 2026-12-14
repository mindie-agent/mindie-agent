# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise archived capture identity and rank admission."""

import hashlib
import json
from pathlib import Path

import pytest
from mindie_agent.profiler.analyze.segment import discover_rank_sources, resolve_capture
from mindie_agent.profiler.cli import main
from mindie_agent.profiler.sources.capture_bundle import bind_rank_file, read_capture_evidence
from mindie_agent.profiler.sources.errors import ProfilerSchemaError, ProfilerUsageError

pytestmark = pytest.mark.tier1

HEADER = "Device_id,Name,Type,Accelerator Core,Start Time(us),Duration(us)\n"


def _write_rank(path: Path, device: int) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (HEADER + f"{device},MatMul,MatMul,AI_CORE,10,2\n").encode()
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def test_capture_root_rank_directory_and_direct_file_share_identity(tmp_path):
    rank = tmp_path / "rank_0" / "ASCEND_PROFILER_OUTPUT"
    path = rank / "kernel_details.csv"
    digest = _write_rank(path, 4)
    (tmp_path / "capture_meta.json").write_text(json.dumps({
        "capture_id": "original_capture", "model": "Qwen3-4B", "devices": [4],
        "parallel_strategy": {"tp": 1, "dp": 1, "ep": True},
        "profiled_requests": [{"usage": {"prompt_tokens": 120, "completion_tokens": 12}, "tpot_ms": 2.5}],
        "kernel_csvs": [{"file": path.name, "physical_device_ids": [4], "sha256": digest}],
    }), encoding="utf-8")
    bundles = [resolve_capture(location, ranks=["0"]) for location in (tmp_path, rank.parent, path)]
    assert all(bundle.evidence.root == tmp_path for bundle in bundles)
    assert all(bundle.ranks[0].physical_device == 4 for bundle in bundles)
    evidence = bundles[0].evidence
    assert evidence.launch.ep_enabled is True
    assert evidence.launch.ep is None
    assert evidence.requests[0].requests[0].prompt_tokens == 120
    assert evidence.references[0].path == "capture_meta.json"
    assert evidence.references[0].sha256 == hashlib.sha256((tmp_path / "capture_meta.json").read_bytes()).hexdigest()


def test_flat_rank_files_and_wrong_rank_refuse_before_output(tmp_path, capsys):
    first = tmp_path / "kernel_details_rank0.csv"
    _write_rank(first, 0)
    _write_rank(tmp_path / "kernel_details_rank1.csv", 1)
    assert [row.rank_index for row in discover_rank_sources(tmp_path)] == [0, 1]
    output = tmp_path / "report.json"
    assert main(["analyze", "--root", str(first), "--rank", "99", "--full-range", "--output", str(output)]) == 2
    assert "rank '99' not found" in capsys.readouterr().err
    assert not output.exists()


def test_numbered_file_conflicting_directory_rank_is_rejected(tmp_path):
    path = tmp_path / "rank_0" / "kernel_details_rank1.csv"
    _write_rank(path, 1)
    with pytest.raises(ProfilerUsageError, match="file and directory rank disagree"):
        resolve_capture(path)


def test_physical_device_binding_and_digest_fail_closed(tmp_path):
    path = tmp_path / "kernel_details_rank0.csv"
    digest = _write_rank(path, 2)
    metadata = {"capture_id": "capture", "devices": [4],
                "kernel_csvs": [{"file": path.name, "physical_device_ids": [4], "sha256": digest}]}
    (tmp_path / "capture_meta.json").write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ProfilerSchemaError, match="CSV device disagrees"):
        resolve_capture(path)
    _write_rank(path, 4)
    with pytest.raises(ProfilerSchemaError, match="digest disagrees"):
        resolve_capture(path)


def test_relative_rank_paths_keep_same_basename_distinct(tmp_path):
    files = [tmp_path / f"rank_{rank}" / "kernel_details.csv" for rank in range(2)]
    for rank, path in enumerate(files):
        _write_rank(path, rank)
    paths = [path.relative_to(tmp_path).as_posix() for path in files]
    (tmp_path / "capture_manifest.json").write_text(json.dumps({
        "kernel_csvs": paths, "parallel": {"tp": 2, "dp": 1},
    }), encoding="utf-8")
    capture = read_capture_evidence(tmp_path)
    assert [bind_rank_file(path, capture)[1].filename for path in files] == paths
    assert (capture.launch.tp, capture.launch.dp) == (2, 1)


@pytest.mark.parametrize("image_size", [224, "224x224", "336x336"])
def test_saved_physical_devices_and_xlite_launch_take_precedence(tmp_path, image_size):
    path = tmp_path / "kernel_details_rank0.csv"
    _write_rank(path, 4)
    (tmp_path / "capture_meta.json").write_text(json.dumps({
        "devices": [6, 7],
        "kernel_csvs": {path.name: {"physical_device_ids": [4]}},
        "batch_profile": {"image_size": image_size},
        "features": {"aclgraph_mode": "XLITE_GRAPH"},
        "serve_argv": ["vllm", "serve", "--enforce-eager", "--additional-config",
                       '{"xlite_graph_config":{"enabled":true}}'],
    }), encoding="utf-8")
    capture = resolve_capture(path)
    assert capture.ranks[0].physical_device == 4
    assert capture.evidence.batch.image_size == int(str(image_size).partition("x")[0])
    assert capture.evidence.launch.graph_mode == "xlite_graph"


def test_manifest_binds_request_timings_and_replica_coordinates(tmp_path):
    path = tmp_path / "kernel_details_rank0.csv"
    digest = _write_rank(path, 5)
    (tmp_path / "capture_manifest.json").write_text(json.dumps({
        "capture_id": "rank_capture", "sku": "Ascend950DT_9582", "devices": [5],
        "wall_s": 5.5, "weight_init": "dummy_real_silicon_e2e",
        "config_source": {"path": "/capture/checkpoints/Qwen3-32B_w8a8c8"},
        "exported_rank_coordinates": [{"file": path.name, "dp": 1, "tp": 0, "source_sha256": digest}],
        "result": {
            "argv": ["vllm", "serve", "/capture/checkpoints/Qwen3-32B_w8a8c8",
                     "--tensor-parallel-size=1", "--data-parallel-size", "2", "--enable-expert-parallel",
                     "--compilation-config", '{"cudagraph_mode":"PIECEWISE"}'],
            "dummy_c8_scales": {"count": 64},
            "profiled": [{"concurrency": 1, "results": [
                {"usage": {"prompt_tokens": 478, "completion_tokens": 36}, "ttft_ms": 5, "tpot_ms": 2, "e2e_ms": 75},
            ]}],
        },
    }), encoding="utf-8")
    bundle = resolve_capture(path, ranks=["0"])
    rank, = bundle.ranks
    assert (rank.rank_index, rank.replica, rank.local_rank, rank.physical_device) == (0, 1, 0, 5)
    capture = bundle.evidence
    assert capture.model == "Qwen3-32B_w8a8c8"
    assert capture.elapsed_s == 5.5
    assert capture.launch.graph_mode == "piecewise"
    assert (capture.launch.tp, capture.launch.dp, capture.launch.ep) == (1, 2, None)
    assert capture.launch.quantization == "W8A8C8"
    assert capture.quantization_initialization == "dummy_c8_scales"
    request, = capture.requests[0].requests
    assert (request.prompt_tokens, request.completion_tokens, request.ttft_ms, request.tpot_ms) == (478, 36, 5, 2)
    assert "/capture/checkpoints/" not in repr(capture)


@pytest.mark.parametrize(("name", "contents", "diagnostic"), [
    ("communication_matrix.json", "{}", "sampled communication matrix"),
    ("unlabelled.csv", "Transport,Bandwidth(GB/s)\nUB,60\n", "bandwidth summary CSV"),
    ("msprof_op_pipe_timeline_01_trace.json", "[]", "pipe timeline"),
])
def test_auxiliary_exports_are_distinguished(tmp_path, name, contents, diagnostic):
    path = tmp_path / name
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(ProfilerUsageError, match=diagnostic):
        resolve_capture(path)


def test_real_database_is_admitted():
    path = Path(__file__).parent / "fixtures" / "structure_module" / "capture.db"
    bundle = resolve_capture(path, source="db")
    assert bundle.ranks[0].kind == "db"


def test_malformed_capture_metadata_is_not_treated_as_missing(tmp_path):
    (tmp_path / "capture_meta.json").write_text("{", encoding="utf-8")
    with pytest.raises(ProfilerSchemaError, match="invalid capture metadata JSON"):
        read_capture_evidence(tmp_path)



def test_large_ascend_csv_queries_disjoint_windows_within_budget(tmp_path):
    from time import perf_counter

    from mindie_agent.profiler.sources.events import Window
    from mindie_agent.profiler.sources.sources_csv import CsvSource, probe_csv

    source = Path(__file__).with_name("fixtures") / "trace_structure" / "pipeline" / "kernel_details.csv"
    header, template = source.read_text(encoding="utf-8").splitlines()[:2]
    fields = template.split(",", 10)
    path = tmp_path / "kernel_details.csv"
    with path.open("w", encoding="utf-8") as handle:
        handle.write(header + "\n")
        for index in range(86_000):
            fields[8] = str(index * 10)
            handle.write(",".join(fields) + "\n")

    windows = [Window(index * 10_000_000, (index + 1) * 10_000_000) for index in range(86)]
    reader = CsvSource(probe_csv(path), rank_id="rank_0", rank_index=0)
    started = perf_counter()
    result = reader.scan_windows(windows, lambda *_: None, max_rows=86_000, timeout_s=5)
    assert perf_counter() - started < 5
    assert [stats.rows_selected for stats in result] == [1000] * 86
    assert {stats.rows_read for stats in result} == {86_000}
    assert [stats.bad_rows for stats in result] == [0] * 86
    assert [stats.pmu_bound_rows for stats in result] == [1000] * 86


def test_csv_scan_preserves_pmu_counts_after_evidence_limit(tmp_path):
    from mindie_agent.profiler.sources.events import Window
    from mindie_agent.profiler.sources.sources_csv import CsvSource, probe_csv

    capture = tmp_path / "kernel_details.csv"
    capture.write_text(
        "Name,Type,Accelerator Core,Start Time(us),Duration(us),Wait Time(us),aicore_time(us),aic_mac_ratio\n"
        "MatMul,MatMul,AI_CORE,10.001,2.001,1.250000,1.250,0.5\n"
        "MatMul,MatMul,AI_CORE,20.005,6.005,0.123456,2.5,0\n"
        "MatMul,MatMul,AI_CORE,30,3,-0.1,,0.1\n"
        "MatMul,MatMul,AI_CORE,40,3,,NaN,\n"
        "Host,Host,AI_CPU,50,3,0,10,0.3\n",
        encoding="utf-8",
    )
    source = CsvSource(probe_csv(capture), rank_id="rank_0", rank_index=0)
    selected = []
    stats, = source.scan_windows(
        [Window(0, 60_000)], lambda _, event: selected.append(event), max_rows=5, timeout_s=5,
        retain_evidence=lambda: not selected,
    )
    assert (stats.rows_read, stats.rows_selected, stats.bad_rows) == (5, 5, 0)
    assert (stats.pmu_bound_rows, stats.pmu_rows) == (3, 5)
    assert stats.wait_bound_rows == 3
    assert [event.wait_status for event in selected] == ["bound", "bound", "invalid_value", "absent", "bound"]
    assert [event.pmu_status for event in selected] == ["bound", "bound", "bound", "absent", "not_applicable"]
    first = selected[0]
    assert (first.start_ns, first.end_ns, first.locator["csv_line"]) == (10_001, 12_002, 2)
    assert first.wait_ns == 1250
    assert first.pmu_map() == {"aic_total_time": 1250.0, "aic_mac_ratio": 0.5}
    assert first.pmu_provenance["export_resolution"] == {"aic_total_time": 1.0, "aic_mac_ratio": 0.1}



def test_idle_dp_rank_auto_step_reports_zero_complete_forwards(tmp_path):
    from mindie_agent.profiler.analyze.analyze import analyze_profile

    source = Path(__file__).parents[1] / "sim" / "reconciliation" / "fixtures" / "real_a3_idle_dp_rank0.csv"
    path = tmp_path / "kernel_details_rank0.csv"
    path.write_bytes(source.read_bytes())
    report = analyze_profile(path, auto_step=True)

    assert report["step_count"] == 0
    assert report["complete_forward_count"] == 0
    assert report["unsliceable_reason"] == "no_complete_layer"
    assert report["window_provenance"]["selection_basis"] == "no_complete_layer"
    assert report["degraded"] is True
    assert any(item["code"] == "no_complete_layer" for item in report["degradation_reasons"])
