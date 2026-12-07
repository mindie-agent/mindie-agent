# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


import gzip
import json
import math
from contextlib import closing
from dataclasses import replace

import pytest
from mindie_agent.contracts import wire
from mindie_agent.contracts.capture_evidence import (
    CaptureEvidence,
    CaptureModeProvenance,
    DvfsEvidence,
    ObservedClockSample,
    RankDeclaration,
    canonicalize_capture_mode,
)
from mindie_agent.contracts.codec import CodecError
from mindie_agent.contracts.ir.trace import (
    ClockDomainSpec,
    ProfileCompareResult,
    StepDecomposition,
    TraceSummary,
    TraceWindowSpec,
)
from mindie_agent.core.sqlite import open_database
from mindie_agent.integrations.profiler_adapter import _sim_export_services
from mindie_agent.profiler.analyze.analyze import analyze_profile
from mindie_agent.profiler.analyze.dvfs_provenance import (
    detect_pipe_utilization_present,
    extract_dvfs_evidence,
)
from mindie_agent.profiler.sim_export import use_sim_export_services
from mindie_agent.profiler.sim_export.sim_bridge import export_sim_case
from mindie_agent.profiler.sources.capture_bundle import (
    capture_mode_from_metadata,
    read_capture_evidence,
)

CLOCK_SAMPLE = ObservedClockSample(1_001, 1550.0, 0, "trace_aicore_freq")
NO_CLOCK_REASON = "no_aicore_freq_evidence"
DIGEST = "1" * 64
KERNEL_COLUMNS = "Device_id,Name,Type,Accelerator Core,Start Time(us),Duration(us)"


def test_observed_clock_sample_retains_source_and_coordinates():
    assert (CLOCK_SAMPLE.timestamp_ns, CLOCK_SAMPLE.freq_mhz, CLOCK_SAMPLE.die_id, CLOCK_SAMPLE.source) == (
        1_001, 1550.0, 0, "trace_aicore_freq",
    )


@pytest.mark.parametrize(("field", "value"), [
    ("timestamp_ns", -1), ("timestamp_ns", True),
    ("freq_mhz", 0.0), ("freq_mhz", -1.0), ("freq_mhz", math.nan), ("freq_mhz", math.inf),
    ("die_id", -1), ("die_id", True), ("source", "configured_clock"), ("source", "pmu_saturated"),
])
def test_observed_clock_sample_rejects_invalid_measurements(field, value):
    message = "clock source" if field == "source" else field
    with pytest.raises(ValueError, match=message):
        replace(CLOCK_SAMPLE, **{field: value})


def test_dvfs_observed_and_unobserved_contracts():
    observed = DvfsEvidence("observed", 1550.0, "trace_aicore_freq", (CLOCK_SAMPLE,))
    assert observed.samples == (CLOCK_SAMPLE,)
    assert observed.unobserved_reason is None
    unobserved = DvfsEvidence("unobserved", unobserved_reason=NO_CLOCK_REASON)
    assert unobserved.observed_aicore_freq_mhz is None
    assert unobserved.samples == ()


@pytest.mark.parametrize("value", [None, 0, -1, True, math.nan, math.inf])
def test_observed_dvfs_requires_finite_positive_frequency(value):
    with pytest.raises(ValueError, match="finite positive frequency"):
        DvfsEvidence("observed", value, "capture_meta")


@pytest.mark.parametrize(("override", "message"), [
    ({"source": ""}, "requires a source"),
    ({"source": None}, "requires a source"),
    ({"unobserved_reason": ""}, "cannot have an unobserved reason"),
])
def test_observed_dvfs_requires_source_and_no_unobserved_reason(override, message):
    fields = {"observed_aicore_freq_mhz": 1650.0, "source": "capture_meta"}
    with pytest.raises(ValueError, match=message):
        DvfsEvidence("observed", **(fields | override))


@pytest.mark.parametrize(("override", "message"), [
    ({"observed_aicore_freq_mhz": 1650.0}, "cannot have a frequency or samples"),
    ({"samples": (CLOCK_SAMPLE,)}, "cannot have a frequency or samples"),
    ({"unobserved_reason": ""}, "requires a reason"),
    ({"unobserved_reason": None}, "requires a reason"),
    ({"status": "configured"}, "invalid DVFS status"),
])
def test_dvfs_rejects_invalid_unobserved_evidence(override, message):
    fields = {"status": "unobserved", "unobserved_reason": NO_CLOCK_REASON}
    with pytest.raises(ValueError, match=message):
        DvfsEvidence(**(fields | override))


@pytest.mark.parametrize("canonical", [
    "eager", "piecewise", "decode_only_graph_capture", "full_and_piecewise", "full", "xlite_graph", "unobserved",
])
def test_capture_mode_provenance_keeps_all_canonical_modes(canonical):
    raw = canonical.upper()
    assert canonicalize_capture_mode(raw) == canonical
    assert CaptureModeProvenance(canonical, raw, "capture_meta").canonical_mode == canonical


@pytest.mark.parametrize("alias", ["FULL_DECODE", "DECODE_ONLY"])
def test_neutral_decode_only_capture_aliases(alias):
    assert canonicalize_capture_mode(alias) == "decode_only_graph_capture"


def test_unknown_capture_mode_has_no_canonical_representation():
    assert canonicalize_capture_mode("unknown-mode") is None
    with pytest.raises(ValueError, match="invalid canonical capture mode"):
        CaptureModeProvenance("unknown-mode")


@pytest.mark.parametrize("raw", ["FULL_DECODE_ONLY", "full_decode_only"])
def test_vendor_flag_is_accepted_at_profiler_boundary(raw):
    assert canonicalize_capture_mode(raw) is None
    with pytest.raises(ValueError, match="invalid canonical capture mode"):
        CaptureModeProvenance(raw)

    mode = capture_mode_from_metadata({"capture_mode": raw})
    assert mode == CaptureModeProvenance("decode_only_graph_capture", raw, "capture_mode")


def test_decode_only_capture_mode_from_saved_argv():
    mode = capture_mode_from_metadata({}, argv=[
        "vllm", "serve", "model", "--compilation-config", '{"cudagraph_mode":"FULL_DECODE_ONLY"}',
    ])
    assert mode == CaptureModeProvenance(
        "decode_only_graph_capture", "FULL_DECODE_ONLY", "--compilation-config.cudagraph_mode",
    )


def test_additive_capture_fields_preserve_legacy_positional_construction(tmp_path):
    legacy_rank = RankDeclaration("kernel_details.csv", (0,), 0, 0, DIGEST)
    assert legacy_rank.relative_path is None
    assert (legacy_rank.devices, legacy_rank.replica, legacy_rank.local_rank, legacy_rank.sha256) == (
        (0,), 0, 0, DIGEST,
    )
    legacy = CaptureEvidence(
        tmp_path, "capture", "Qwen3", "qwen3", DIGEST, "checkpoint", "real", None,
        None, "Atlas A3", "8.5", 1800, 2.0, "decode", (0,), (legacy_rank,),
        None, None, (), (), True,
    )
    assert legacy.ranks == (legacy_rank,)
    assert legacy.confirmed_stream_exhaustion is True
    assert (legacy.driver_version, legacy.dvfs, legacy.capture_mode, legacy.pipe_utilization_present,
            legacy.release_receipt_path) == (None, None, None, None, None)
    relative_path = "rank0/ASCEND_PROFILER_OUTPUT/kernel_details.csv"
    receipt = "release_receipt.json"
    (tmp_path / receipt).write_text("{}", encoding="utf-8")
    (tmp_path / "capture_meta.json").write_text(json.dumps({
        "driver_version": "25.5",
        "observed_aicore_freq_mhz": 1650,
        "capture_mode": "FULL_AND_PIECEWISE",
        "pipe_utilization_present": True,
        "release_receipt_path": receipt,
        "kernel_csvs": [{"file": relative_path, "physical_device_ids": [0]}],
    }), encoding="utf-8")
    evidence = read_capture_evidence(tmp_path)
    assert evidence.ranks[0].relative_path == relative_path
    assert evidence.driver_version == "25.5"
    assert evidence.dvfs.observed_aicore_freq_mhz == 1650.0
    assert evidence.capture_mode.canonical_mode == "full_and_piecewise"
    assert evidence.pipe_utilization_present is True
    assert evidence.release_receipt_path == receipt


@pytest.fixture
def decomposition():
    clock = ClockDomainSpec("device", "ns", 1.0, 0, None)
    window = TraceWindowSpec("step-1", 1, 0, 10_000, clock)
    return StepDecomposition(
        rank_id=0, step=1, window=window, wall_us=10.0, busy_union_us=8.0, compute_us=6.0,
        comm_total_us=2.0, exposed_comm_us=1.0, exposed_aicpu_us=0.0, host_dispatch_gap_us=1.0,
        internal_bubble_us=1.0, largest_bubble_us=1.0, kernel_count=2, comm_event_count=1,
        aicpu_event_count=0, layers=(),
    )


def test_step_decomposition_checks_busy_union_against_wall(decomposition):
    assert decomposition.busy_union_us < decomposition.wall_us
    assert replace(decomposition, busy_union_us=10.0).busy_union_us == decomposition.wall_us
    with pytest.raises(ValueError, match="busy_union_us must be <= wall_us"):
        replace(decomposition, busy_union_us=10.000002)


@pytest.mark.parametrize("value", [-0.1, math.nan])
@pytest.mark.parametrize("field", [
    "wall_us", "busy_union_us", "compute_us", "comm_total_us", "exposed_comm_us", "exposed_aicpu_us",
    "host_dispatch_gap_us", "internal_bubble_us", "largest_bubble_us",
])
def test_step_decomposition_rejects_invalid_durations(decomposition, field, value):
    with pytest.raises(ValueError, match=field):
        replace(decomposition, **{field: value})


def test_trace_summary_enforces_frequency_and_dvfs_status_consistency():
    summary = TraceSummary(
        capture_id="capture", source_uri="kernel_details.csv", source_sha256=DIGEST,
        sku=None, chip_arch=None, stage=None, ranks=(0,), steady_steps=(), step_decompositions=(),
        median_step_wall_us=None, median_busy_union_us=None, median_exposed_comm_us=None,
        median_host_gap_us=None, median_aicpu_us=None, median_underfeed_ratio=None,
        median_aicpu_exposed_ratio=None, top_kernels=(), comm_events=(), summary_digest=DIGEST,
        dvfs_status="observed", observed_aicore_freq_mhz=1650.0,
    )
    assert summary.observed_aicore_freq_mhz == 1650.0
    unobserved = replace(summary, dvfs_status="unobserved", observed_aicore_freq_mhz=None)
    assert unobserved.observed_aicore_freq_mhz is None
    with pytest.raises(ValueError, match="unobserved DVFS status cannot carry a frequency"):
        replace(summary, dvfs_status="unobserved")
    with pytest.raises(ValueError, match="observed DVFS status requires a frequency"):
        replace(summary, observed_aicore_freq_mhz=None)
    with pytest.raises(ValueError, match="observed_aicore_freq_mhz"):
        replace(summary, observed_aicore_freq_mhz=math.nan)


def test_profile_compare_result_records_integrity_violations():
    result = ProfileCompareResult(
        "base", "candidate", DIGEST, DIGEST, (0,), (1,), True, "native step", (),
        "not_comparable", "failed", ("busy exceeds span",),
    )
    assert result.report_integrity == "failed"
    assert result.integrity_violations == ("busy exceeds span",)
    with pytest.raises(ValueError, match="invalid report_integrity"):
        replace(result, report_integrity="passed")


def _profile_wire(**provenance):
    return wire.canonical_bytes({
        "schema_version": wire.PROFILE_SUMMARY.identity,
        "window_accounting": [{"step": 1}],
        "top_hotspot_kernels": [],
        **provenance,
    })


@pytest.mark.parametrize("clock", [
    {"observed_aicore_freq_mhz": 1650, "dvfs": {"status": "observed", "observed_aicore_freq_mhz": 1500}},
    {"dvfs": {"status": "observed", "observed_aicore_freq_mhz": 1650}},
])
@pytest.mark.parametrize("mode", ["full_and_piecewise", {"canonical_mode": "full_and_piecewise"}])
def test_profile_wire_reads_clock_and_capture_mode(clock, mode):
    summary = wire.read_profile_summary(_profile_wire(**clock, capture_mode=mode))
    assert summary.observed_aicore_freq_mhz == 1650.0
    assert summary.capture_mode == "full_and_piecewise"


@pytest.mark.parametrize(("provenance", "field"), [
    ({"observed_aicore_freq_mhz": -1}, "observed_aicore_freq_mhz"),
    ({"dvfs": {"status": "observed", "observed_aicore_freq_mhz": True}}, "dvfs.observed_aicore_freq_mhz"),
    ({"capture_mode": ""}, "capture_mode"),
    ({"capture_mode": {"canonical_mode": 123}}, "capture_mode.canonical_mode"),
])
def test_profile_wire_rejects_invalid_provenance(provenance, field):
    with pytest.raises(CodecError, match=field):
        wire.read_profile_summary(_profile_wire(**provenance))


def _bench_wire(metrics):
    return wire.canonical_bytes({
        "schema": wire.BENCH_OBSERVATION.identity,
        "env_fingerprint": dict.fromkeys(wire.BENCH_ENV_STATIC_KEYS, "observed"),
        "aic_metrics": metrics,
    })


def test_bench_wire_reads_aic_metrics():
    assert wire.read_bench_observation(_bench_wire("PipeUtilization")).aic_metrics == "PipeUtilization"


@pytest.mark.parametrize("metrics", ["", ["PipeUtilization"], 42])
def test_bench_wire_rejects_invalid_aic_metrics(metrics):
    with pytest.raises(CodecError, match="aic_metrics"):
        wire.read_bench_observation(_bench_wire(metrics))


def _write_kernel(root, *, pmu=False):
    path = root / "kernel_details.csv"
    columns = KERNEL_COLUMNS
    row = "0,MatMul,MatMul,AI_CORE,10,25"
    if pmu:
        columns += ",aicore_time(us),aic_total_cycles,Block Num"
        row += ",20,528000,16"
    path.write_text(f"{columns}\n{row}\n", encoding="utf-8")
    return path


def _write_trace(root, compressed):
    events = [
        {"name": "AI Core Freq", "ph": "C", "ts": 1, "args": {"MHz": 1540}},
        {"name": "AI Core Freq Die 0", "ph": "C", "ts": 2, "args": {"MHz": 1550}},
        {"name": "AICORE_FREQ", "ph": "C", "ts": 3, "args": {"AICORE_FREQ": 1560}},
    ]
    payload = json.dumps({"traceEvents": events}).encode()
    if compressed:
        (root / "trace_view.json.gz").write_bytes(gzip.compress(payload))
    else:
        (root / "trace_view.json").write_bytes(payload)


def _write_smi(root, *, current):
    configured = "Aicore Freq(MHZ)             : 1800\n"
    reading = "Aicore Cur Freq(MHZ)         : 1500\n"
    (root / "npu_smi_precheck.txt").write_text(
        "NPU ID                      : 0\nChip Count                  : 1\n"
        "Chip ID                     : 0\n" + configured + (reading if current else ""),
        encoding="utf-8",
    )


@pytest.mark.parametrize("compressed", [False, True], ids=["json", "gzip"])
def test_dvfs_trace_counters_take_priority_over_other_sources(tmp_path, compressed):
    _write_kernel(tmp_path, pmu=True)
    db = _write_clock_db(tmp_path)
    (tmp_path / "capture_meta.json").write_text('{"observed_aicore_freq_mhz": 1700}', encoding="utf-8")
    _write_smi(tmp_path, current=True)
    _write_trace(tmp_path, compressed)

    dvfs = extract_dvfs_evidence(tmp_path, db_paths=[db])

    assert (dvfs.status, dvfs.source, dvfs.observed_aicore_freq_mhz) == ("observed", "trace_aicore_freq", 1550.0)
    assert dvfs.samples == (
        ObservedClockSample(1000, 1540.0),
        ObservedClockSample(2000, 1550.0, 0),
        ObservedClockSample(3000, 1560.0),
    )


def _write_clock_db(root):
    path = root / "capture.db"
    conn = open_database(path)
    assert conn is not None
    with closing(conn), conn:
        conn.execute("CREATE TABLE AICORE_FREQ(timestamp_ns INTEGER, freq_mhz REAL, die_id INTEGER)")
        conn.execute("INSERT INTO AICORE_FREQ VALUES (12345, 1600.5, 1)")
    return path


def test_dvfs_sqlite_counter_takes_priority_over_saved_clock(tmp_path):
    db = _write_clock_db(tmp_path)
    _write_kernel(tmp_path, pmu=True)
    (tmp_path / "capture_meta.json").write_text('{"observed_aicore_freq_mhz": 1700}', encoding="utf-8")
    _write_smi(tmp_path, current=True)

    dvfs = extract_dvfs_evidence(tmp_path, db_paths=[db])

    assert dvfs == DvfsEvidence(
        "observed", 1600.5, "db_aicore_freq", (ObservedClockSample(12345, 1600.5, 1, "db_aicore_freq"),),
    )


@pytest.mark.parametrize("clock", [{"observed_aicore_freq_mhz": 1700}, {"clock_start": 1700}])
def test_dvfs_capture_metadata_takes_priority_over_smi(tmp_path, clock):
    _write_kernel(tmp_path, pmu=True)
    (tmp_path / "capture_meta.json").write_text(json.dumps(clock), encoding="utf-8")
    _write_smi(tmp_path, current=True)

    dvfs = extract_dvfs_evidence(tmp_path, evidence=read_capture_evidence(tmp_path))

    assert (dvfs.status, dvfs.source, dvfs.observed_aicore_freq_mhz) == ("observed", "capture_meta", 1700.0)


def test_dvfs_ignores_idle_npu_smi_precheck_clock(tmp_path):
    _write_kernel(tmp_path, pmu=True)
    _write_smi(tmp_path, current=True)

    dvfs = extract_dvfs_evidence(tmp_path)

    assert dvfs == DvfsEvidence("unobserved", unobserved_reason=NO_CLOCK_REASON)
    bad_source: dict[str, object] = {"source": "npu_smi"}
    with pytest.raises(ValueError, match="invalid clock source"):
        ObservedClockSample(0, 100.0, **bad_source)


def test_dvfs_stays_unobserved_for_csv_only_bundle_with_pmu_columns(tmp_path):
    kernel = _write_kernel(tmp_path, pmu=True)
    _write_smi(tmp_path, current=False)

    assert detect_pipe_utilization_present([kernel]) is True
    assert extract_dvfs_evidence(tmp_path) == DvfsEvidence(
        "unobserved", unobserved_reason=NO_CLOCK_REASON,
    )


@pytest.mark.parametrize("configured_only", [False, True], ids=["no-evidence", "configured-frequency"])
def test_dvfs_remains_unobserved_without_a_measured_clock(tmp_path, configured_only):
    _write_kernel(tmp_path)
    if configured_only:
        _write_smi(tmp_path, current=False)
    assert extract_dvfs_evidence(tmp_path) == DvfsEvidence(
        "unobserved", unobserved_reason=NO_CLOCK_REASON,
    )


@pytest.mark.parametrize(("extra_columns", "expected"), [
    ("", False),
    (",aicore_time(us)", False),
    (",aicore_time(us),aic_total_cycles", True),
    (",aicore_time(us),aic_mac_time(us)", True),
])
def test_detect_pipe_utilization_requires_active_time_and_counter(tmp_path, extra_columns, expected):
    kernel = tmp_path / "kernel_details.csv"
    kernel.write_text(f"{KERNEL_COLUMNS}{extra_columns}\n", encoding="utf-8")
    assert detect_pipe_utilization_present([kernel]) is expected


def test_analyze_profile_publishes_capture_provenance(tmp_path):
    _write_kernel(tmp_path, pmu=True)
    _write_trace(tmp_path, compressed=False)
    (tmp_path / "capture_meta.json").write_text(json.dumps({
        "capture_mode": "FULL_AND_PIECEWISE", "observed_aicore_freq_mhz": 1650,
    }), encoding="utf-8")

    report = analyze_profile(tmp_path, source="csv", full_range=True)

    assert report["schema_version"] == "mindie-profile-summary/1"
    assert report["dvfs"]["status"] == "observed"
    assert report["dvfs"]["source"] == "trace_aicore_freq"
    assert report["dvfs"]["observed_aicore_freq_mhz"] == report["observed_aicore_freq_mhz"] == 1550.0
    assert report["capture_mode"]["canonical_mode"] == "full_and_piecewise"
    assert report["pipe_utilization_present"] is True


@pytest.mark.parametrize("observed", [True, False], ids=["observed", "unobserved"])
def test_export_sim_case_keeps_capture_mode_and_only_emits_observed_clock(tmp_path, observed):
    _write_kernel(tmp_path)
    metadata = {
        "capture_mode": "FULL_AND_PIECEWISE",
        "framework": "vllm-ascend",
        "quantization": "BF16",
        "serve_argv": [
            "vllm", "serve", "Qwen/Qwen3-8B", "--compilation-config",
            '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[1,4,8]}',
        ],
        "parallelism": dict.fromkeys(("tp", "dp", "ep", "pp", "cp", "pcp"), 1),
        "workload": {"batch_size": 1, "seq_len": 128, "decode_steps": 8, "prefix_len": 0, "phase": "decode"},
        "runtime": {
            "max_num_seqs": 1, "max_num_batched_tokens": 512, "max_model_len": 4096,
            "kv_block_size": 128, "kv_cache_dtype": "bf16", "enable_chunked_prefill": False,
        },
    }
    if observed:
        metadata["observed_aicore_freq_mhz"] = 1650
    (tmp_path / "capture_meta.json").write_text(json.dumps(metadata), encoding="utf-8")

    with use_sim_export_services(_sim_export_services()):
        case = export_sim_case(tmp_path, model="qwen3-8b", chip="a3")

    if observed:
        assert case["machine"]["observed_aicore_freq_mhz"] == 1650.0
    else:
        assert "observed_aicore_freq_mhz" not in case["machine"]
    runtime_metadata = case["runtime"]["metadata"]
    for section in ("observed_profile", "profiler_provenance"):
        assert runtime_metadata[section]["capture_mode"]["canonical_mode"] == "full_and_piecewise"
        assert runtime_metadata[section]["dvfs"]["status"] == ("observed" if observed else "unobserved")
