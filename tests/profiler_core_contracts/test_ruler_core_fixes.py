# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


import sqlite3
import sys

import pytest
from mindie_agent.profiler.analyze.advisor_rules import _estimate_tensor_bytes
from mindie_agent.profiler.analyze.analyze_windows import format_missing_window_error
from mindie_agent.profiler.sim_export.sim_bridge_observed import _capture_launch_declarations
from mindie_agent.profiler.sources.errors import ProfilerSchemaError

DENSE_CONFIG = {
    "hidden_size": 8, "num_hidden_layers": 2, "vocab_size": 16,
    "intermediate_size": 16, "num_attention_heads": 2, "num_key_value_heads": 1,
}


@pytest.mark.parametrize(("dtypes", "expected"), [([], [None]), (["BF16"], [24])])
def test_advisor_tensor_estimate_requires_dtype(dtypes, expected):
    assert _estimate_tensor_bytes([[3, 4]], dtypes) == expected


def test_capture_launch_declarations_use_command_when_json_is_absent():
    facts = {"runtime_origins": {}}
    _capture_launch_declarations({"cmd": "vllm serve example --no-enable-prefix-caching"}, facts)
    assert facts == {
        "enable_prefix_caching": False,
        "runtime_origins": {"enable_prefix_caching": "launch_script:--no-enable-prefix-caching"},
    }


def test_missing_window_diagnostic_raises_on_corrupt_sqlite(tmp_path):
    path = tmp_path / "capture.db"
    path.write_bytes(b"NOT A VALID SQLITE DATABASE!!!")
    with pytest.raises(ProfilerSchemaError, match="not a database"):
        format_missing_window_error(path)


def test_missing_window_diagnostic_gives_commands_for_empty_sqlite(tmp_path):
    path = tmp_path / "capture.db"
    sqlite3.connect(path).close()

    message = format_missing_window_error(path)

    assert "No native STEP_TIME / ProfilerStep# markers" in message
    assert f"mindie profiler analyze --root {path} --full-range" in message
    assert f"mindie profiler analyze --root {path} --window START:END --unit us" in message


_HOLD_RETENTION_LOCK = """
import fcntl
import sys
from pathlib import Path

with open(sys.argv[1], "r+b") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    Path(sys.argv[2]).touch()
    sys.stdin.buffer.read(1)
"""


def test_verify_archive_rank_merges_flat_filename_across_kernel_csvs_and_rank_coordinates(tmp_path):
    import hashlib

    from mindie_agent.profiler.analyze.segment import RankSource
    from mindie_agent.profiler.sim_export.sim_bridge import _verify_archive_rank

    csv_path = tmp_path / "kernel_details.csv"
    csv_path.write_text(
        "Device_id,Name,Type,Accelerator Core,Start Time(us),Duration(us)\n0,MatMulV3,MatMul,AI_CORE,10,5\n",
        encoding="utf-8",
    )
    digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    source = RankSource(
        rank_id="rank_0", rank_index=0, rank_dir=str(tmp_path), kind="csv", db_path=None, csv_path=str(csv_path),
    )
    archive = {
        "kernel_csvs": [{"file": "kernel_details.csv", "physical_device_ids": [0]}],
        "exported_rank_coordinates": [{"file": "kernel_details.csv", "dp": 0, "tp": 0, "sha256": digest}],
    }
    _verify_archive_rank(source, archive, {"device_ids": ["0"]}, root=tmp_path)


def test_capture_provenance_degrades_cleanly_on_corrupt_sidecars_and_reads_mode_key(tmp_path):
    from mindie_agent.profiler.analyze.analyze import _capture_provenance, analyze_profile
    from mindie_agent.profiler.analyze.segment import RankSource
    from mindie_agent.profiler.sources.capture_bundle import capture_mode_from_metadata

    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "corrupt.db").write_bytes(b"NOT A SQLITE DB")
    (raw / "trace_view.json").write_text(
        '[{"name": "AI Core Freq Die 0", "ph": "C", "ts": "100.0", "args": {"MHz": 1650}}]',
        encoding="utf-8",
    )
    csv_path = raw / "kernel_details.csv"
    csv_path.write_text(
        "Device_id,Name,Type,Accelerator Core,Start Time(us),Duration(us)\n"
        "0,MatMulV3,MatMul,AI_CORE,100,25\n",
        encoding="utf-8",
    )
    report = analyze_profile(raw, source="csv", full_range=True)
    assert report["dvfs"]["status"] == "observed"
    assert report["observed_aicore_freq_mhz"] == 1650.0
    assert report["dvfs"]["source"] == "trace_aicore_freq"

    # Corrupt capture_meta.json + corrupt sidecar DB must degrade cleanly in _capture_provenance.
    corrupt_root = tmp_path / "corrupt_meta_dir"
    corrupt_root.mkdir()
    (corrupt_root / "capture_meta.json").write_text("{corrupt json", encoding="utf-8")
    corrupt_db = corrupt_root / "ascend_pytorch_profiler_0.db"
    corrupt_db.write_bytes(b"NOT A SQLITE DB")
    corrupt_src = RankSource(
        rank_id="rank_0", rank_index=0, rank_dir=str(corrupt_root), kind="csv",
        csv_path=str(csv_path), db_path=str(corrupt_db),
    )
    dvfs, prov_mode, _ = _capture_provenance(corrupt_root, (corrupt_src,))
    assert dvfs.status == "observed" and dvfs.observed_aicore_freq_mhz == 1650.0
    assert prov_mode.canonical_mode == "unobserved"

    mode = capture_mode_from_metadata({"mode": "FULL_AND_PIECEWISE"})
    assert mode.canonical_mode == "full_and_piecewise"
    assert mode.raw_mode == "FULL_AND_PIECEWISE"
    assert mode.source == "mode"


def test_dvfs_full_trace_scan_finds_tail_counter_past_128_mib(tmp_path):
    from mindie_agent.profiler.analyze.dvfs_provenance import extract_dvfs_evidence

    trace_path = tmp_path / "trace_view.json"
    pad_chunk = b" " * (1024 * 1024)
    with trace_path.open("wb") as handle:
        handle.write(b"[")
        for _ in range(130):
            handle.write(pad_chunk)
        handle.write(b'{"name": "AI Core Freq Die 0", "ph": "C", "ts": "900.0", "args": {"MHz": 1650}}]')

    dvfs = extract_dvfs_evidence(tmp_path, trace_paths=(trace_path,))
    assert dvfs.status == "observed"
    assert dvfs.observed_aicore_freq_mhz == 1650.0
    assert dvfs.source == "trace_aicore_freq"
    assert dvfs.samples[0].die_id == 0


def test_dvfs_never_back_calculates_from_pmu_columns_in_csv_only_bundle(tmp_path):
    from mindie_agent.contracts.capture_evidence import DvfsEvidence
    from mindie_agent.profiler.analyze.analyze import analyze_profile
    from mindie_agent.profiler.analyze.dvfs_provenance import extract_dvfs_evidence

    csv_path = tmp_path / "kernel_details.csv"
    lines = ["Device_id,Name,Type,Accelerator Core,Start Time(us),Duration(us),Block Num,aicore_time(us),aic_total_cycles"]
    for idx in range(10):
        lines.append(f"0,MatMulV3,MatMul,AI_CORE,{40000 + idx * 120},92.0,32,90.0,4752000")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    dvfs = extract_dvfs_evidence(tmp_path)
    assert dvfs == DvfsEvidence("unobserved", unobserved_reason="no_aicore_freq_evidence")

    report = analyze_profile(tmp_path, source="csv", full_range=True)
    assert report["dvfs"]["status"] == "unobserved"
    assert report["dvfs"]["unobserved_reason"] == "no_aicore_freq_evidence"
    assert report["observed_aicore_freq_mhz"] is None
    assert report["pipe_utilization_present"] is True


def test_dvfs_extracts_direct_aicore_freq_json_sidecar(tmp_path):
    import gzip

    from mindie_agent.profiler.analyze.analyze import analyze_profile
    from mindie_agent.profiler.analyze.dvfs_provenance import extract_dvfs_evidence

    out = tmp_path / "ASCEND_PROFILER_OUTPUT"
    timeline = out / "timeline"
    timeline.mkdir(parents=True)
    (out / "kernel_details.csv").write_text(
        "Device_id,Name,Type,Accelerator Core,Start Time(us),Duration(us)\n"
        "0,MatMulV3,MatMul,AI_CORE,100,25\n",
        encoding="utf-8",
    )
    (timeline / "aicore_freq_0.json").write_text(
        '[{"name": "AI Core Freq Die 0", "ph": "C", "ts": 1000.0, "args": {"MHz": 1650}}]\n',
        encoding="utf-8",
    )
    report = analyze_profile(tmp_path, source="csv", full_range=True)
    assert report["dvfs"]["status"] == "observed"
    assert report["dvfs"]["source"] == "trace_aicore_freq"
    assert report["observed_aicore_freq_mhz"] == 1650.0

    gz_dir = tmp_path / "gz_sidecar"
    gz_dir.mkdir()
    (gz_dir / "aicore_freq.json.gz").write_bytes(
        gzip.compress(b'{"samples": [{"timestamp_ns": 5000, "freq_mhz": 1580.0, "die_id": 1}]}')
    )
    dvfs_gz = extract_dvfs_evidence(gz_dir)
    assert dvfs_gz.status == "observed"
    assert dvfs_gz.source == "trace_aicore_freq"
    assert dvfs_gz.observed_aicore_freq_mhz == 1580.0
    assert dvfs_gz.samples[0].die_id == 1


def test_profiler_adapter_exposes_typed_dvfs_and_capture_mode_lazily(tmp_path):
    from mindie_agent.contracts.capture_evidence import CaptureModeProvenance, DvfsEvidence
    from mindie_agent.core.outcome import Deadline
    from mindie_agent.core.process import ProcessSpec, run_owned
    from mindie_agent.integrations.profiler_adapter import (
        analyze_trace_for_calibration,
        extract_capture_provenance,
        report_capture_provenance,
    )

    lazy_check = run_owned(ProcessSpec(
        (sys.executable, "-B", "-c",
         "import sys, mindie_agent.integrations.profiler_adapter; "
         "assert 'mindie_agent.profiler' not in sys.modules"),
        Deadline.from_timeout(15.0),
    ))
    assert lazy_check.exit_code == 0, lazy_check.stderr

    (tmp_path / "capture_meta.json").write_text(
        '{"capture_id": "adapter_test", "observed_aicore_freq_mhz": 1650, '
        '"features": {"aclgraph_mode": "FULL_AND_PIECEWISE"}}',
        encoding="utf-8",
    )
    csv_path = tmp_path / "kernel_details.csv"
    csv_path.write_text(
        "Device_id,Name,Type,Accelerator Core,Start Time(us),Duration(us),aicore_time(us),aic_total_cycles\n"
        "0,MatMulV3,MatMul,AI_CORE,100,25,24,100000\n",
        encoding="utf-8",
    )
    dvfs, mode, pipe = extract_capture_provenance(tmp_path, csv_paths=(csv_path,))
    assert isinstance(dvfs, DvfsEvidence) and dvfs.observed_aicore_freq_mhz == 1650.0
    assert isinstance(mode, CaptureModeProvenance) and mode.canonical_mode == "full_and_piecewise"
    assert pipe is True

    report = analyze_trace_for_calibration(tmp_path, timeout_s=10.0, selection="full_range")
    proj_dvfs, proj_mode, proj_pipe = report_capture_provenance(report)
    assert proj_dvfs.status == "observed" and proj_dvfs.observed_aicore_freq_mhz == 1650.0
    assert proj_mode.canonical_mode == "full_and_piecewise"
    assert proj_pipe is True
