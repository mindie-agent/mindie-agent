# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


import hashlib
import json
from pathlib import Path

import pytest
from mindie_agent.profiler.analyze.analyze_windows import resolve_auto_step_windows
from mindie_agent.profiler.analyze.collective_readiness import read_collective_readiness
from mindie_agent.profiler.analyze.segment import discover_rank_sources
from mindie_agent.profiler.sim_export.sim_bridge import _verify_archive_rank
from mindie_agent.profiler.sim_export.sim_bridge_observed import _source_observed_profile
from mindie_agent.profiler.sources.capture_bundle import bind_rank_file, read_capture_evidence
from mindie_agent.profiler.sources.errors import ProfilerSchemaError, ProfilerUsageError

KERNEL_HEADER = "Device_id,Name,Type,Accelerator Core,Start Time(us),Duration(us),Wait Time(us)\n"
COLLECTIVE = "hcom_allReduce_AicpuKernel_503_0_1"


def _write_rank(path, device, *, start=10, duration=10):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        KERNEL_HEADER + f"{device},{COLLECTIVE},hcom_allReduce,COMMUNICATION,{start},{duration},1\n"
        f"{device},MatMul,MatMul,AI_CORE,{start + 5},10,0\n",
        encoding="utf-8",
    )
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_sidecar(path, start, duration):
    operation = {"Communication Time Info": {
        "Start Timestamp(us)": start, "Elapse Time(ms)": duration / 1000, "Wait Time(ms)": 0.001,
    }}
    path.write_text(json.dumps({"step": {"collective": {f"{COLLECTIVE}@tp": operation}, "p2p": {}}}), encoding="utf-8")


@pytest.fixture
def tp4_capture(tmp_path):
    paths, entries = [], []
    for rank in range(4):
        path = tmp_path / f"rank{rank}" / "ASCEND_PROFILER_OUTPUT" / "kernel_details.csv"
        start, duration = 10 + rank * 50, 10 + rank
        digest = _write_rank(path, rank, start=start, duration=duration)
        path.with_name("step_trace_time.csv").write_text(
            f"Step,Stage(us),start_us\n0,30,{start - 5}\n", encoding="utf-8",
        )
        _write_sidecar(path.with_name("communication.json"), start, duration)
        paths.append(path)
        entries.append({
            "file": path.relative_to(tmp_path).as_posix(), "physical_device_ids": [rank],
            "sha256": digest, "tp": rank, "dp": 0,
        })
    metadata = {"devices": [0, 1, 2, 3], "parallel_strategy": {"tp": 4, "dp": 1}, "kernel_csvs": entries}
    (tmp_path / "capture_meta.json").write_text(json.dumps(metadata), encoding="utf-8")
    return tmp_path, paths, metadata


def test_xray28_nested_rank_declarations_bind_and_verify_without_collision(tp4_capture):
    root, paths, archive = tp4_capture
    evidence = read_capture_evidence(root)
    declared = {item.relative_path: item for item in evidence.ranks}
    assert set(declared) == {path.relative_to(root).as_posix() for path in paths}
    sources = discover_rank_sources(root, source="csv")
    assert [Path(source.csv_path) for source in sources] == paths
    assert evidence.launch.tp == 4
    for device, (path, source) in enumerate(zip(paths, sources, strict=True)):
        declaration = declared[path.relative_to(root).as_posix()]
        assert bind_rank_file(path, evidence) == (device, declaration)
        _verify_archive_rank(source, archive, _source_observed_profile(source), root=root)


def test_xray28_root_file_is_not_bound_to_nested_manifest_entry(tp4_capture):
    root, paths, _ = tp4_capture
    path = root / "kernel_details.csv"
    path.write_bytes(paths[0].read_bytes())
    assert bind_rank_file(path, read_capture_evidence(root)) == (0, None)


@pytest.mark.parametrize(("device", "duration", "diagnostic"), [(1, 10, "device"), (0, 12, "digest")])
def test_xray28_bind_rank_rejects_wrong_device_or_digest(tp4_capture, device, duration, diagnostic):
    root, paths, _ = tp4_capture
    _write_rank(paths[0], device, duration=duration)
    with pytest.raises(ProfilerSchemaError, match=f"CSV {diagnostic} disagrees"):
        bind_rank_file(paths[0], read_capture_evidence(root))


@pytest.mark.parametrize(("device", "duration", "diagnostic"), [(1, 10, "device IDs"), (0, 12, "digest")])
def test_xray28_verify_archive_rank_rejects_wrong_device_or_digest(tp4_capture, device, duration, diagnostic):
    root, paths, archive = tp4_capture
    source = discover_rank_sources(root, source="csv")[0]
    _write_rank(paths[0], device, duration=duration)
    observed = _source_observed_profile(source)
    with pytest.raises(ProfilerUsageError, match=f"{diagnostic} .*disagrees? with capture metadata"):
        _verify_archive_rank(source, archive, observed, root=root)


def test_xray28_verifier_refuses_conflicting_legacy_flat_entries(tp4_capture):
    root, _, archive = tp4_capture
    source = discover_rank_sources(root, source="csv")[0]
    entries = [{**row, "file": "kernel_details.csv"} for row in archive["kernel_csvs"][:2]]
    archive = {**archive, "kernel_csvs": entries}
    (root / "capture_meta.json").write_text(json.dumps(archive), encoding="utf-8")
    saved = json.loads((root / "capture_meta.json").read_text(encoding="utf-8"))
    with pytest.raises(ProfilerUsageError, match="ambiguous rank entry in capture metadata"):
        _verify_archive_rank(source, saved, _source_observed_profile(source), root=root)


def test_collective_readiness_deduplicates_identical_sidecars_and_rejects_conflicts(tmp_path):
    rank = tmp_path / "rank0"
    output = rank / "ASCEND_PROFILER_OUTPUT"
    _write_rank(output / "kernel_details.csv", 0)
    nested = output / "communication.json"
    duplicate = rank / "communication.json"
    _write_sidecar(nested, 10, 10)
    duplicate.write_bytes(nested.read_bytes())

    report = read_collective_readiness(tmp_path, source="csv")

    assert report["status"] == "observed"
    rank_facts, = report["communication"]["ranks"].values()
    assert rank_facts["operation_count"] == 1
    assert rank_facts["collective_counts"] == {"allreduce": 1}

    _write_sidecar(duplicate, 10, 11)
    with pytest.raises(ProfilerSchemaError, match="conflicting communication.json sidecars"):
        read_collective_readiness(tmp_path, source="csv")


def test_parallel_auto_step_windows_keep_rank_local_windows_and_provenance(tp4_capture):
    root, _, _ = tp4_capture
    sources = discover_rank_sources(root, source="csv")

    serial = resolve_auto_step_windows(root, sources, jobs=1)
    parallel = resolve_auto_step_windows(root, sources, jobs=4)

    assert serial == parallel
    windows, _ = serial
    assert len(windows) == 4
    for index, source in enumerate(sources):
        window, = windows[source.rank_id]
        assert (window.step, window.start_ns, window.end_ns) == (0, (5 + index * 50) * 1000, (35 + index * 50) * 1000)


def test_parallel_collective_readiness_preserves_rank_and_operation_facts(tp4_capture):
    root, _, _ = tp4_capture

    serial = read_collective_readiness(root, source="csv", jobs=1)
    parallel = read_collective_readiness(root, source="csv", jobs=4)

    assert serial == parallel
    assert parallel["status"] == "observed"
    ranks = parallel["communication"]["ranks"]
    assert len(ranks) == 4
    for index, source in enumerate(discover_rank_sources(root, source="csv")):
        facts = ranks[source.rank_id]
        assert facts["operation_count"] == 1
        assert facts["collective_counts"] == {"allreduce": 1}
        assert facts["first_by_kind"]["allreduce"]["duration_ns"] == (10 + index) * 1000
