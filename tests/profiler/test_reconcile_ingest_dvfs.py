# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import ast
import csv
import gzip
import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

import pytest
from mindie_agent.contracts.reconciliation import (
    ClockIntervalSample,
    DvfsEstimate,
    ExpectedHardwareProfile,
    ExpectedKernelSpec,
    ExpectedStepPlan,
    ExpectedStepSummary,
    ObservedKernelPMU,
    ObservedKernelRecord,
    ObservedStepAccounting,
    ObservedStepBundle,
    ObservedStepSelection,
    ObservedTraceStep,
)
from mindie_agent.integrations import reconciliation_bridge
from mindie_agent.profiler.reconcile import dvfs, ingest
from mindie_agent.profiler.reconcile.classify import union_ns
from mindie_agent.profiler.reconcile.law5_and_waterfall import build_waterfall, exposed_buckets
from mindie_agent.sim.reconciliation import ruler as legacy_ruler
from mindie_agent.sim.reconciliation.contracts import CaptureAccounting, ProfilerCapture

_ROOT = Path(__file__).resolve().parents[2]
_ACCOUNTING = ObservedStepAccounting(0, 0, 0, 0, 0)
_HARDWARE = ExpectedHardwareProfile(
    "test-sku", "hardware-digest", aic_count=2, aiv_count=4, nominal_clock_mhz=1800,
)


def _bundle(*rows: ObservedKernelRecord, **kwargs) -> ObservedStepBundle:
    return ObservedStepBundle("capture://test", "capture-digest", "model", 0, "aclgraph_full", rows, _ACCOUNTING, **kwargs)


def _write_kernel_details(path: Path, device: int, duration: str) -> None:
    opener = gzip.open if path.suffix == ".gz" else Path.open
    with opener(path, "wt", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow((
            "Name", "Type", "Accelerator Core", "Time", "Task Start Time(us)", "Duration(us)", "Wait Time(ns)",
            "Block Dim", "Mix Block Num", "Input Shapes", "Input Data Types", "Input Formats",
            "Output Shapes", "Output Data Types", "Output Formats", "Device ID", "Stream ID", "Task ID",
            "Iteration ID", "Step Phase", "Query Tokens", "Model ID", "aic_total_cycles", "aicore_time(us)",
            "aiv_total_cycles", "aiv_time(us)", "mac_ratio",
        ))
        writer.writerow((
            "hcom_allGather_", "HcomAllGather", "AI_VECTOR_CORE", "static", "1796060422655799.061", duration,
            "1.5", "2", "4", '"2,4"', "FLOAT16", "ND", '"4,4"', "FLOAT16", "ND",
            device, "7", "9", "step-1", "decode", "2", "4294967295", "70000", "20", "2000", "2", "0.5",
        ))


@pytest.mark.parametrize("filename", ["kernel_details.csv", "kernel_details.csv.gz", "op_summary_1.csv"])
def test_csv_parity_and_communication(tmp_path, filename):
    path, peer = tmp_path / filename, tmp_path / "peer.csv"
    _write_kernel_details(path, 0, "23.4335")
    _write_kernel_details(peer, 1, "24.5225")
    (tmp_path / "communication.json").write_text(json.dumps({
        "step1": {"collective": {"hcom_allGather_@group": {
            "Communication Time Info": {"Start Timestamp(us)": "1796060422655799.061"},
            "Communication Bandwidth Info": {"HCCS": {"Transit Size(MB)": "0.000123"}, "LOCAL": {"Transit Size(MB)": 8}},
        }}},
    }))
    (tmp_path / "trace_view.json").write_text(
        '{"traceEvents":[{"name":"hcom_allGather_","ph":"X","ts":1796060422655799.061,'
        '"args":{"count":8,"data_type":"FLOAT16","rank_size":3}}]}',
    )
    ranks = (path, peer)
    row, = ingest.read_kernel_details(path, rank_csvs=ranks)
    bridged, = reconciliation_bridge.read_kernel_details(path, rank_csvs=ranks)
    assert asdict(row) == asdict(bridged)
    assert (row.start_ns, row.duration_ns, row.wait_us) == (1796060422655799061, 23434, 0.002)
    assert (row.input_shapes, row.input_dtypes, row.input_formats) == (((2, 4),), ("FLOAT16",), ("ND",))
    assert (row.output_shapes, row.output_dtypes, row.output_formats) == ("4,4", ("FLOAT16",), ("ND",))
    assert row.pmu is not None
    assert (row.pmu.blocks, row.pmu.mix_blocks, row.pmu.aic_total_cycles, row.pmu.aiv_total_cycles) == (2, 4, 70000, 2000)
    assert row.pmu.counters[-1] == ("mac_ratio", "0.5")
    assert row.step == ObservedTraceStep("step-1", "decode", 2)
    assert (row.wire_bytes, row.payload_bytes, row.payload_is_shard) == (123, 48, False)
    assert row.rank_durations_us == (23.434, 24.522)
    assert row == ObservedKernelRecord(
        "hcom_allGather_", "HcomAllGather", "AIV", 1796060422655799061, 23.434,
        wait_us=0.002, input_shapes=((2, 4),), family="collective", wire_bytes=123,
        payload_bytes=48, collective_kind="allgather", rank_durations_us=(23.434, 24.522),
        pmu=ObservedKernelPMU(
            2, 4, 70000, 20.0, 2000, 2.0,
            (("aic_total_cycles", "70000"), ("aicore_time(us)", "20"),
             ("aiv_total_cycles", "2000"), ("aiv_time(us)", "2"), ("mac_ratio", "0.5")),
            "AI_VECTOR_CORE",
        ),
        input_dtypes=("FLOAT16",), input_formats=("ND",), output_shapes="4,4",
        output_dtypes=("FLOAT16",), output_formats=("ND",), device_id=0, stream_id=7, task_id=9,
        source_filename=filename, source_row_index=0, step=ObservedTraceStep("step-1", "decode", 2),
        duration_ns=23434, rank_csv_evidence=True, graph_model_id="4294967295",
        supporting_capture_sha256s=tuple(
            sha256(source.read_bytes()).hexdigest()
            for source in (tmp_path / "communication.json", tmp_path / "trace_view.json", peer)
        ),
    )
    (tmp_path / "trace_view.json").unlink()
    fallback, = ingest.read_kernel_details(path, rank_csvs=())
    assert fallback.payload_bytes == 32
    assert fallback.wire_bytes == 123


@pytest.mark.tier0
def test_production_ast_has_no_sim_imports():
    for module in (ingest, dvfs):
        path = _ROOT / Path(*module.__name__.split(".")).with_suffix(".py")
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                imported = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                imported = [f"{node.module}.{alias.name}" for alias in node.names]
            else:
                continue
            assert not any(name == "mindie_agent.sim" or name.startswith("mindie_agent.sim.") for name in imported)


def test_runner_selection_matches_real_capture():
    path = _ROOT / "tests/sim/reconciliation/fixtures/real_ep_dsv32_3l.csv"
    rows = ingest.read_kernel_details(path, rank_csvs=())
    legacy = ProfilerCapture("capture://test", "capture-digest", "model", 0, "aclgraph_full", rows,
                             CaptureAccounting(0, 0, 0, 0, 0))
    windows = ingest.runner_iteration_windows(rows)
    assert windows == ((0, 104, 104, 1, None), (104, 208, 208, 1, None))
    assert ingest.runner_structure_markers(rows, windows) == ()
    position = next(row for row in rows[windows[1].start:] if row.name == "_prepare_pos_seq_lens_kernel")
    assert position.step is not None
    assert position.step.phase == "decode"
    selection = ingest.select_steady_decode_step(_bundle(*rows), expected_layers=3)
    with legacy_ruler.use_reconciliation_runtime(None):
        reconciliation_bridge.install_reconciliation_runtime()
        assert asdict(selection) == asdict(legacy_ruler.select_steady_decode_step(legacy, expected_layers=3))
    assert selection == ObservedStepSelection(
        "selected", selected_step_index=1, candidate_count=1, row_indices=tuple(range(104, 208)),
        start_ns=1796060422681850160, end_ns=1796060422688439589, layer_count=3,
        device_op_count=104, forward_device_span_ms=3.651147, forward_device_busy_ms=3.604587,
        inter_kernel_gap_ms=0.04656, step_post_forward_ms=0.120478,
        observed_batch_size=1, observed_query_tokens=1,
    )
    assert ingest.select_steady_decode_step(_bundle(*rows), output_tokens=2).reason == "short_output"


@pytest.mark.tier0
def test_canonical_runner_markers_and_native_steps():
    rows = tuple(ObservedKernelRecord(name, kind, "AIV", i * 1000, 0.5, input_shapes=((1,),))
                 for i, (name, kind) in enumerate((
                     (ingest.PREFILL_INPUTS, ""), (ingest.STEP_POSITIONS, ""), (ingest.STEP_POST_UPDATE, ""),
                     (ingest.STEP_POSITIONS, ""), (ingest.STEP_POST_UPDATE, ""),
                     ("argmax", "ArgMaxV2"), ("scatter", "IndexPutV2"), ("readback", "Index"),
                 )))
    windows = ingest.runner_iteration_windows(rows)
    assert windows == (ingest.RunnerIteration(0, 3, 3, 1, "prefill"), ingest.RunnerIteration(3, 8, 5, 1, None))
    annotated = ingest.annotate_runner_steps(rows)
    assert annotated[0].step == ObservedTraceStep("0", "prefill", bounds_ns=(0, 2500), inferred=True)
    assert annotated[3].step == ObservedTraceStep("3000", "decode", bounds_ns=(3000, 4500), inferred=True)
    assert ingest.proposal_publication_stop(rows, 5, 8) == 8
    assert ingest.runner_structure_markers(rows, windows) == ((5, 5000, 5500),)
    native = ObservedTraceStep("native", "decode", 1)
    assert ingest.runner_iteration_windows(tuple(replace(row, step=native) for row in rows[:2])) == (
        ingest.RunnerIteration(0, 2, 2, None, "decode"),
    )


def test_device_rows_restrict_capture_and_seal_ledger(tmp_path):
    wrapper = ObservedKernelRecord("hcom_allReduce", "HcomAllReduce", "HCCL", 1000, 1.0,
                                   collective_kind="allreduce", payload_bytes=96, wire_bytes=32)
    child = replace(wrapper, name="aivkernel", payload_bytes=None, wire_bytes=None)
    wait = ObservedKernelRecord("Notify_Wait", "", None, 2000, 0.5, event_gen=3)
    sdma = ObservedKernelRecord("SDMA", "", None, 2500, 0.5, family="sdma")
    bundle = _bundle(wrapper, child, wait, sdma, clock_samples=(ClockIntervalSample(0, 1800), ClockIntervalSample(3000, 900)))
    device, ledger = ingest.capture_device_rows(bundle)
    assert device == (replace(child, payload_bytes=96, wire_bytes=32), sdma)
    assert [record.record_kind for record in ledger] == ["hccl_wrapper", "event_wait", "sdma"]
    assert ledger[1].event_gen == 3
    assert ingest.capture_device_rows(replace(bundle, non_kernel_records=ledger)) == (device, ledger)
    restricted = ingest.restrict_capture(replace(bundle, non_kernel_records=ledger), bundle.kernels)
    assert restricted.accounting == ObservedStepAccounting(2, 1.5, 1.5, 1, 0.5)
    assert restricted.clock_samples == bundle.clock_samples[:1]
    assert restricted.trace_origin_ns == 1000
    assert ingest.restrict_capture(restricted, ()).accounting == _ACCOUNTING

    assert ingest.seal_ledger(ledger, None, 10_000) == (ledger, None)
    records, sidecar = ingest.seal_ledger(ledger, tmp_path, 0)
    assert records == ()
    assert sidecar is not None
    assert sidecar.sha256 == "6e72c209e3ded4652d791240c9e83f881e728aa061841276184bedbc5d7f3932"
    assert sidecar.filename == f"non-kernel-ledger-{sidecar.sha256}.json"
    assert sidecar.record_counts == (("event_wait", 1), ("hccl_wrapper", 1), ("sdma", 1))
    spill = tmp_path / sidecar.filename
    assert json.loads(spill.read_bytes())["records"] == [asdict(record) for record in ledger]
    assert ingest.seal_ledger(ledger, None, spill.stat().st_size) == (ledger, None)
    with pytest.raises(ValueError, match="sidecar_directory_required"):
        ingest.seal_ledger(ledger, None, 0)
    with pytest.raises(ValueError, match="invalid_budget"):
        ingest.seal_ledger(ledger, tmp_path, -1)


def test_trace_causality_clock_and_region(tmp_path):
    path = tmp_path / "trace_view.json"
    events = [
        {"name": "AICORE_FREQ", "ph": "C", "ts": 9, "args": {"frequency_mhz": 1800}},
        {"name": "AI Core Freq Die 0", "ph": "C", "ts": 12, "args": {"MHz": 900.5}},
        {"name": "AICORE_FREQ", "ph": "C", "ts": 12, "args": {"rank": 1, "MHz": 800}},
        {"name": "NotifyWait", "ph": "X", "ts": 10, "dur": 0.5, "args": {"task_id": 4, "parent_edge_id": "edge"}},
        {"name": "matmul", "ph": "X", "ts": 10, "args": {"semantic_region_id": "layer.1"}},
    ]
    path.write_text(json.dumps({"traceEvents": events}))
    row = ObservedKernelRecord("matmul", "", "AIC", 10000, 2.0)
    bundle = _bundle(row)
    enriched = ingest.read_trace_causality(path, bundle)
    assert enriched.clock_samples == (ClockIntervalSample(9000, 1800), ClockIntervalSample(12000, 900.5))
    assert enriched.kernels == (replace(row, region_id="layer.1"),)
    wait, = enriched.non_kernel_records
    assert (wait.start_ns, wait.duration_ns, wait.task_id, wait.parent_edge_id) == (10000, 500, 4, "edge")
    assert ingest.read_trace_causality(path, replace(bundle, clock_samples=enriched.clock_samples[:1])).clock_samples == enriched.clock_samples[:1]
    path.write_text(json.dumps([events[-1], {**events[-1], "args": {"semantic_region_id": "layer.2"}}]))
    with pytest.raises(ValueError, match="ambiguous_trace_region"):
        ingest.associate_trace_regions(path, bundle.kernels)


@pytest.mark.tier0
def test_decode_accounting_parity_and_errors():
    row = {
        "observed_event_span_ms": "12.5", "device_busy_union_ms": 10, "device_activity_sum_ms": 11,
        "exposed_comm_ms": 2, "device_uncovered_ms": 2.5, "host_dispatch_gap_ms": None,
        "largest_internal_bubble_ms": 0.5, "underfeed_bubble_ratio": 0.2, "exposed_aicpu_ms": 0.5,
        "aicpu_exposed_ratio": 0.05, "block_union_ms": {"vector": 1, "cube": 2},
    }
    accounting = ingest.decode_accounting(row)
    assert accounting == reconciliation_bridge.decode_accounting(row) == ObservedStepAccounting(
        12500, 10000, 11000, 2000, 2500, None, 500, 0.2, 500, 0.05, (("cube", 2000), ("vector", 1000)),
    )
    assert accounting.block_union_us == (("cube", 2000), ("vector", 1000))
    with pytest.raises(ValueError, match="invalid_profiler_accounting:device_uncovered_ms"):
        ingest.decode_accounting({**row, "device_uncovered_ms": -1})


@pytest.mark.tier0
def test_estimate_timestamped_and_fail_closed():
    bundle = _bundle(trace_origin_ns=2000, clock_samples=(
        ClockIntervalSample(3000, 900), ClockIntervalSample(2000, 1800),
        ClockIntervalSample(1000, 1400), ClockIntervalSample(2000, 1800),
    ))
    assert dvfs.estimate_dvfs(replace(_HARDWARE, calibration_clock_mhz=1500), bundle) == DvfsEstimate(
        "timestamped", 1800, 1500, (ClockIntervalSample(0, 1800), ClockIntervalSample(1000, 900)), "AICORE_FREQ",
    )
    with pytest.raises(ValueError, match="missing_hardware_nominal_clock"):
        dvfs.estimate_dvfs(replace(_HARDWARE, nominal_clock_mhz=0), bundle)
    with pytest.raises(ValueError, match="conflicting_aicore_freq_timestamp"):
        dvfs.estimate_dvfs(_HARDWARE, replace(bundle, clock_samples=(*bundle.clock_samples, ClockIntervalSample(3000, 1200))))
    with pytest.raises(ValueError, match="aicore_freq_missing_capture_start"):
        dvfs.estimate_dvfs(_HARDWARE, replace(bundle, clock_samples=bundle.clock_samples[:1]))
    with pytest.raises(ValueError, match="mhz must be finite and positive"):
        ClockIntervalSample(0, float("nan"))


@pytest.mark.tier0
def test_estimate_pmu_envelope_and_nominal_fallback():
    def record(start: int, mhz: int, *, blocks: int = 2, elapsed: int = 20) -> ObservedKernelRecord:
        pmu = ObservedKernelPMU(blocks=blocks, aic_total_cycles=blocks * elapsed * mhz, aicore_time_us=elapsed)
        return ObservedKernelRecord("matmul", "", "AIC", start, float(elapsed), pmu=pmu)

    ignored = (record(0, 3000, blocks=1), record(0, 3000, elapsed=19))
    samples = tuple(record(10_000, 1000 + i * 100) for i in range(20))
    bundle = _bundle(*ignored, record(0, 1800), *samples, record(1_010_001, 900))
    estimate = dvfs.estimate_dvfs(_HARDWARE, bundle)
    assert estimate.dvfs_estimation_mode == "pmu_saturated_envelope"
    assert estimate.provenance == "saturated kernel_details.csv PMU"
    assert estimate.intervals == (ClockIntervalSample(0, 1800), ClockIntervalSample(10_000, 2800),
                                  ClockIntervalSample(1_010_001, 900))
    fallback = dvfs.estimate_dvfs(_HARDWARE, _bundle(*ignored))
    assert (fallback.dvfs_estimation_mode, fallback.intervals) == ("nominal_fallback", (ClockIntervalSample(0, 1800),))


_TIMED = DvfsEstimate("timestamped", 1800, 1800, (ClockIntervalSample(0, 1800), ClockIntervalSample(600, 900)), "AICORE_FREQ")


@pytest.mark.tier0
def test_clock_work_and_replay():
    for pipe in ("aic", "aiv", "aiv_vec", "l2", "die:0:vector", "die:1:ub_read", "reg_load", "pipe_scalar"):
        assert dvfs.integrate_clock_work(_TIMED, 100, 1000, pipe=pipe) == 1600
    for pipe in ("hbm", "die:1:link", "aicpu"):
        assert dvfs.integrate_clock_work(_TIMED, 100, 1000, pipe=pipe) == 1100
    with pytest.raises(ValueError, match="invalid_dvfs_work_span"):
        dvfs.integrate_clock_work(_TIMED, -1, 10, pipe="hbm")
    assert dvfs.integrate_clock_work_ratio(_TIMED, 100, 1500, clock_sensitive_ratio=0.5, reference_mhz=1800) == 2350
    assert dvfs.integrate_clock_work_ratio(_TIMED, 100, 1500, clock_sensitive_ratio=0, reference_mhz=1800) == 1600

    rates, horizons = [], []
    def advance(horizon):
        horizons.append(horizon)
        return horizon is None

    dvfs.advance_clock_intervals(_TIMED, {"die:0:cube": 12, "hbm": 8}, set_rates=rates.append, advance_until_ns=advance)
    assert rates == [{"die:0:cube": 12}, {"die:0:cube": 6}]
    assert horizons == [600, None]
    with pytest.raises(ValueError, match="dvfs_replay_incomplete"):
        dvfs.advance_clock_intervals(_TIMED, {}, set_rates=rates.append, advance_until_ns=lambda _: False)


@pytest.mark.tier0
def test_clock_work_respects_fixed_then_sensitive_segment_order():
    estimate = replace(_TIMED, intervals=(ClockIntervalSample(0, 900), ClockIntervalSample(10, 1800)))
    assert dvfs.integrate_clock_work_ratio(
        estimate, 0, 20.0, clock_sensitive_ratio=0.5, reference_mhz=1800,
    ) == 20.0
    assert dvfs.integrate_clock_work_ratio(
        estimate, 0, 20.0, clock_sensitive_ratio=0.5, reference_mhz=1800,
        segments=((False, 10.0), (True, 10.0)),
    ) == 20.0
    assert dvfs.integrate_clock_work_ratio(
        estimate, 0, 20.0, clock_sensitive_ratio=0.5, reference_mhz=1800,
        segments=((True, 10.0), (False, 10.0)),
    ) == 25.0


def _plan() -> ExpectedStepPlan:
    def kernel(symbol, start, duration, ratio, bound, core, *predecessors):
        return ExpectedKernelSpec(
            (0, 0, start, symbol), symbol, symbol, core, start / 1000, duration / 1000, duration / 2000,
            start, start + duration, duration, 0.5, 0.5, bound, clock_sensitive_ratio=ratio,
            causal_predecessors=tuple(row.occurrence_key for row in predecessors),
        )

    cube = kernel("cube", 0, 1000, 1, "aic", "AIC")
    vector = kernel("vector", 1250, 250, 1, "aiv", "AIV", cube)
    kernels = (
        cube,
        kernel("launch", 50, 20, 0, "launch", "LAUNCH"),
        kernel("hbm", 1100, 200, 0, "hbm", "AIV", cube),
        vector,
        kernel("link", 1550, 100, 0, "link", "HCCL", vector),
    )
    return ExpectedStepPlan(
        "receipt", "physical", "model", 0, _HARDWARE,
        ExpectedStepSummary(1.65, 1650, idle_or_wait_ns=50, exposed_cube_us=1.0, exposed_vector_us=0.25,
                            exposed_hbm_us=0.2, exposed_comm_us=0.1, exposed_aicpu_us=0.03, exposed_host_bubble_us=0.02),
        kernels, (),
    )


@pytest.mark.tier0
@pytest.mark.parametrize(
    ("segments", "expected_ns"),
    ((((True, 10.0), (False, 10.0)), 25), (((False, 10.0), (True, 10.0)), 20)),
)
def test_piecewise_plan_respects_explicit_clock_segment_order(
    segments: tuple[tuple[bool, float], ...], expected_ns: int,
) -> None:
    plan = _plan()
    cube = replace(
        plan.kernels[0], end_ns=20, duration_ns=20, duration_us=0.02, l_star_us=0.01,
        clock_sensitive_ratio=0.5, clock_segments=segments,
    )
    plan = replace(plan, kernels=(cube,), summary=ExpectedStepSummary(0.02, 20, exposed_cube_us=0.02))
    estimate = replace(_TIMED, intervals=(ClockIntervalSample(0, 900), ClockIntervalSample(10, 1800)))

    replayed = dvfs.apply_piecewise_dvfs(plan, estimate)

    assert replayed.kernels[0].interval_ns == (0, expected_ns)
    assert replayed.summary.step_span_ns == expected_ns
    assert replayed.summary.step_conservation_err_ns == 0


@pytest.mark.tier0
def test_piecewise_plan_causal_shift_and_conservation():
    plan = _plan()
    transformed = dvfs.apply_piecewise_dvfs(plan, _TIMED)
    assert [kernel.interval_ns for kernel in transformed.kernels] == [
        (0, 1400), (50, 70), (1400, 1600), (1400, 1900), (1900, 2000),
    ]
    assert [kernel.duration_ns for kernel in transformed.kernels] == [1400, 20, 200, 500, 100]
    assert [kernel.l_star_us for kernel in transformed.kernels] == [0.7, 0.01, 0.1, 0.25, 0.05]
    assert all(kernel.l_star_us <= kernel.duration_us for kernel in transformed.kernels)
    summary = transformed.summary
    assert summary.exposed_cube_us == 1.4
    assert summary.exposed_vector_us == 0.5
    assert (summary.exposed_hbm_us, summary.exposed_comm_us, summary.exposed_aicpu_us,
            summary.exposed_host_bubble_us) == (0, 0.1, 0, 0)
    assert summary.idle_or_wait_ns == 0
    assert (summary.step_span_us, summary.step_span_ns, summary.step_conservation_err_ns) == (2.0, 2000, 0)
    assert transformed.hardware.observed_clock_mhz == pytest.approx((600 * 1800 + 1400 * 900) / 2000)
    assert plan.kernels[0].duration_ns == 1000
    observed = replace(plan, hardware=replace(plan.hardware, observed_clock_mhz=900))
    constant = replace(_TIMED, intervals=(ClockIntervalSample(0, 900),))
    assert dvfs.apply_piecewise_dvfs(observed, constant) is observed
    assert dvfs.apply_piecewise_dvfs(plan, constant).kernels[0].duration_ns == 2000


@pytest.mark.tier0
def test_piecewise_clock_at_reference_is_exact_identity():
    plan = _plan()
    constant = replace(_TIMED, intervals=(ClockIntervalSample(0, 1800), ClockIntervalSample(600, 1800)))
    assert dvfs.apply_piecewise_dvfs(plan, constant) is plan
    for ratio in (0, 0.13, 0.5, 1):
        assert dvfs.integrate_clock_work_ratio(
            constant, 599, 1033.725, clock_sensitive_ratio=ratio, reference_mhz=1800,
        ) == 599 + 1033.725


@pytest.mark.tier0
def test_overlapping_kernel_integrates_clock_from_its_own_start():
    plan = _plan()
    cube, _, _, vector, _ = plan.kernels
    vector = replace(vector, start_ns=500, end_ns=750, start_us=0.5, clock_sensitive_ratio=0.5,
                     causal_predecessors=())
    transformed = dvfs.apply_piecewise_dvfs(replace(plan, kernels=(cube, vector)), _TIMED)
    # The fixed work advances to 625 ns, so all 125 ns of sensitive work run at half rate.
    assert transformed.kernels[1].interval_ns == (500, 875)
    assert transformed.kernels[1].duration_ns == 375



@pytest.mark.parametrize(("task_type", "core_type"), (("AI_VECTOR_CORE", "AIV"), ("MIX_AIV", "MIX")))
def test_csv_task_type_supplies_core_type_and_raw_pmu_label(tmp_path, task_type, core_type):
    path = tmp_path / "kernel_details.csv"
    path.write_text(
        "Name,Type,Task Type,Task Start Time(us),Duration(us)\n"
        f"aclnnAdd,Add,{task_type},0,1\n",
        encoding="utf-8",
    )
    row, = ingest.read_kernel_details(path, rank_csvs=())
    assert row.core_type == core_type
    assert row.pmu is not None
    assert row.pmu.raw_core_type == task_type


@pytest.mark.parametrize("value", (True, False))
def test_trace_clock_and_accounting_reject_booleans(value):
    with pytest.raises(ValueError, match="^invalid_aicore_freq$"):
        dvfs._trace_clock_mhz("AICORE_FREQ", "C", {"MHz": value})
    with pytest.raises(ValueError, match="^invalid_profiler_accounting:observed_event_span_ms$"):
        ingest.decode_accounting({"observed_event_span_ms": value})


@pytest.mark.parametrize(
    ("start", "duration", "ratio", "reference"),
    (
        (-1, 0, 1, 1800), (0, -1, 1, 1800), (0, 1, -0.1, 1800), (0, 0, 1.1, 1800),
        (0, float("inf"), 0, 1800), (0, 0, float("nan"), 1800), (0, 0, True, 1800),
        (0, 0, 0, False), (0, 0, 0, 0), (0, 0, 0, float("inf")),
    ),
)
def test_clock_work_validates_before_early_return(start, duration, ratio, reference):
    with pytest.raises(ValueError, match="^invalid_dvfs_work_span$"):
        dvfs.integrate_clock_work_ratio(_TIMED, start, duration, clock_sensitive_ratio=ratio, reference_mhz=reference)


_SLOW_CLOCK = replace(_TIMED, intervals=(ClockIntervalSample(0, 900),))


@pytest.mark.tier0
@pytest.mark.parametrize(("mhz", "cube_end", "span", "idle"), ((900, 20, 20, 0), (3600, 5, 14, 7)))
def test_independent_kernel_keeps_its_release_time(mhz, cube_end, span, idle):
    plan = _plan()
    cube, _, copy, _, _ = plan.kernels
    cube = replace(cube, end_ns=10, duration_ns=10, duration_us=0.010)
    copy = replace(copy, start_ns=12, end_ns=14, duration_ns=2, start_us=0.012, duration_us=0.002,
                   causal_predecessors=())
    plan = replace(
        plan, kernels=(cube, copy),
        summary=ExpectedStepSummary(0.014, 14, 2, exposed_cube_us=0.010, exposed_hbm_us=0.002),
    )
    estimate = replace(_TIMED, intervals=(ClockIntervalSample(0, mhz),))
    replayed = dvfs.apply_piecewise_dvfs(plan, estimate)
    assert [kernel.interval_ns for kernel in replayed.kernels] == [(0, cube_end), (12, 14)]
    assert (replayed.summary.step_span_ns, replayed.summary.idle_or_wait_ns) == (span, idle)
    waterfall = build_waterfall(plan.summary, replayed.summary, _ACCOUNTING, replayed.kernels, (), ())
    assert waterfall.integer_conservation_ns == 0


@pytest.mark.tier0
def test_back_to_back_kernels_retime_without_gaps_at_double_clock():
    plan = _plan()
    cube = plan.kernels[0]
    kernels = tuple(
        replace(cube, occurrence_key=(0, 0, i, "cube"), start_ns=i * 1000, end_ns=(i + 1) * 1000, start_us=i,
                causal_predecessors=((0, 0, i - 1, "cube"),) if i else ())
        for i in range(5)
    )
    plan = replace(
        plan, kernels=kernels, hardware=replace(plan.hardware, observed_clock_mhz=900),
        summary=ExpectedStepSummary(5, 5000, exposed_cube_us=5),
    )
    fast_clock = replace(_TIMED, intervals=(ClockIntervalSample(0, 1800),))
    replayed = dvfs.apply_piecewise_dvfs(plan, fast_clock)
    assert [kernel.interval_ns for kernel in replayed.kernels] == [
        (0, 500), (500, 1000), (1000, 1500), (1500, 2000), (2000, 2500),
    ]


@pytest.mark.tier0
def test_parallel_kernels_retime_from_latest_completion_at_half_clock():
    plan = _plan()
    cube, _, _, vector, _ = plan.kernels
    parallel = replace(vector, start_ns=0, end_ns=1500, start_us=0, duration_ns=1500, duration_us=1.5,
                       clock_sensitive_ratio=0, causal_predecessors=())
    following = replace(cube, occurrence_key=(0, 0, 1500, "cube"), start_ns=1500, end_ns=1600, start_us=1.5,
                        duration_ns=100, duration_us=0.1, l_star_us=0.05,
                        causal_predecessors=(cube.occurrence_key, parallel.occurrence_key))
    plan = replace(
        plan, kernels=(cube, parallel, following),
        summary=ExpectedStepSummary(1.6, 1600, exposed_cube_us=1.1, exposed_vector_us=0.5),
    )
    replayed = dvfs.apply_piecewise_dvfs(plan, _SLOW_CLOCK)
    assert [kernel.interval_ns for kernel in replayed.kernels] == [(0, 2000), (0, 1500), (2000, 2200)]


@pytest.mark.parametrize(("conservation_error", "recorded_error"), ((0, 0), (75, 75), (75, 0)))
def test_l2_retiming_preserves_uncovered_time_and_existing_error(conservation_error, recorded_error):
    plan = _plan()
    kernel = replace(plan.kernels[0], bound_type="l2")
    plan = replace(
        plan, kernels=(kernel,),
        summary=ExpectedStepSummary(1.2, 1200, 200 - conservation_error, recorded_error, exposed_hbm_us=1),
    )
    replayed = dvfs.apply_piecewise_dvfs(plan, _SLOW_CLOCK)
    assert replayed.kernels[0].duration_ns == 2000
    assert replayed.kernels[0].l_star_us == 1
    summary = replayed.summary
    assert summary.exposed_hbm_us == 2
    assert summary.step_span_ns == 2200
    assert summary.step_span_ns - union_ns([row.interval_ns for row in replayed.kernels]) == 200
    assert summary.step_conservation_err_ns == conservation_error
    assert summary.idle_or_wait_ns == 200
    assert sum(round(us * 1000) for us in exposed_buckets(summary).values()) + summary.idle_or_wait_ns == summary.step_span_ns
    waterfall = build_waterfall(plan.summary, summary, _ACCOUNTING, replayed.kernels, (), ())
    assert ("INTEGER_CONSERVATION_BREACH" in waterfall.flags) == bool(conservation_error)


def test_parallel_and_nested_intervals_retime_independently():
    plan = _plan()
    cube, _, hbm, vector, link = plan.kernels
    vector = replace(vector, start_ns=0, end_ns=1500, duration_ns=1500, causal_predecessors=())
    hbm = replace(hbm, start_ns=300, end_ns=500, causal_predecessors=())
    link = replace(link, start_ns=1500, end_ns=1600)
    plan = replace(
        plan, kernels=(cube, vector, hbm, link),
        summary=ExpectedStepSummary(1.6, 1600, exposed_cube_us=1.0, exposed_vector_us=0.5, exposed_comm_us=0.1),
    )
    outcome = dvfs.apply_piecewise_dvfs(plan, _SLOW_CLOCK)
    assert outcome == dvfs.apply_piecewise_dvfs(replace(plan, kernels=(vector, cube, link, hbm)), _SLOW_CLOCK)
    assert [kernel.interval_ns for kernel in outcome.kernels] == [
        (0, 2000), (0, 3000), (300, 500), (3000, 3100),
    ]
    assert [kernel.l_star_us for kernel in outcome.kernels] == [1.0, 0.25, 0.1, 0.05]
    assert (outcome.summary.exposed_cube_us, outcome.summary.exposed_vector_us) == (2.0, 1.0)
    assert outcome.summary.step_span_ns == 3100
    assert outcome.summary.idle_or_wait_ns == 0
