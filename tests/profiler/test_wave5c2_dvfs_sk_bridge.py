# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import csv
import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest
from mindie_agent.contracts.reconciliation import (
    ClockIntervalSample,
    DvfsEstimate,
    ExpectedHardwareProfile,
    ExpectedKernelSpec,
    ExpectedStepPlan,
    ExpectedStepSummary,
    ObservedStepAccounting,
    ObservedStepBundle,
    ObservedStepSelection,
    RaggedRowGeometryWitness,
    RawSignedInterval,
    ReconciliationBoundType,
    ReconciliationCoreType,
)
from mindie_agent.core.io import sha256_file
from mindie_agent.integrations import reconciliation_bridge as bridge
from mindie_agent.profiler.reconcile import classify, dvfs, engine, ingest
from mindie_agent.sim import api
from mindie_agent.sim.observations.captures import CaptureCaseMetadata
from mindie_agent.sim.reconciliation import ruler

_CLOCK = 1600
_HARDWARE = ExpectedHardwareProfile("Ascend950DT_9582", "hardware", nominal_clock_mhz=_CLOCK)


def _estimate(*samples: tuple[int, float]) -> DvfsEstimate:
    return DvfsEstimate("timestamped", _CLOCK, _CLOCK, tuple(ClockIntervalSample(*sample) for sample in samples), "test")


def _kernel(
    name: str, start: int, end: int, bound: ReconciliationBoundType = "aic", core: ReconciliationCoreType = "AIC",
) -> ExpectedKernelSpec:
    duration = end - start
    return ExpectedKernelSpec(
        (0, 0, start, name), name, "matrix", core, start / 1000, duration / 1000, duration / 1000,
        start, end, duration, 0.5, 0.5, bound, clock_sensitive_ratio=float(bound == "aic"),
    )


@pytest.mark.parametrize(("start", "retimed_start"), ((1000, 1000), (300, 800)))
def test_retiming_uses_absolute_release_and_predecessor_completion(start: int, retimed_start: int) -> None:
    first = _kernel("k0", 0, 400)
    following = replace(_kernel("k1", start, start + 200), causal_predecessors=(first.occurrence_key,))
    a, b = dvfs._retime_kernels((following, first), _estimate((0, 800)), _CLOCK)
    assert a.interval_ns == (0, 800)
    assert b.interval_ns == (retimed_start, retimed_start + 400)


def test_retiming_includes_fifo_arbitration_and_explicit_release() -> None:
    first = replace(_kernel("fifo", 0, 400), stream_id=2, device_id=0)
    contender = _kernel("arbiter", 10, 450)
    last = replace(_kernel("consumer", 500, 600), stream_id=2, device_id=0, release_ns=900,
                   arbitration_predecessors=(contender.occurrence_key,))
    rows = dvfs._retime_kernels((first, contender, last), _estimate((0, 800)), _CLOCK)
    assert [row.interval_ns for row in rows] == [(0, 800), (10, 890), (900, 1100)]
    early = replace(last, release_ns=200, arbitration_predecessors=())
    assert dvfs._retime_kernels((first, early), _estimate((0, 800)), _CLOCK)[1].start_ns == 800
    explicit = replace(early, stream_id=-1, fifo_predecessors=(contender.occurrence_key,))
    assert dvfs._retime_kernels((contender, explicit), _estimate((0, 800)), _CLOCK)[1].start_ns == 890


def test_hbm_crossover_updates_bound_and_waterfall_at_piecewise_clock() -> None:
    hbm = _kernel("hbm", 0, 1000, "hbm")
    plan = ExpectedStepPlan(
        "receipt", "plan", "model", 0, _HARDWARE, ExpectedStepSummary(1, 1000, exposed_hbm_us=1), (hbm,), (),
    )
    retimed = dvfs.apply_piecewise_dvfs(plan, _estimate((0, 400)))
    assert retimed.kernels[0].interval_ns == (0, 2000)
    assert retimed.kernels[0].bound_type == "aic"
    assert (retimed.summary.exposed_cube_us, retimed.summary.exposed_hbm_us, retimed.summary.idle_or_wait_ns) == (2, 0, 0)
    # The first 200 ticks provide 100 ns of calibrated compute, leaving 400 ns at quarter speed.
    piecewise = dvfs.apply_piecewise_dvfs(plan, _estimate((0, 800), (200, 400)))
    assert piecewise.kernels[0].interval_ns == (0, 1800)
    memory_bound = dvfs.apply_piecewise_dvfs(plan, _estimate((0, 800), (200, 1600)))
    assert memory_bound.kernels[0].bound_type == "hbm"
    assert memory_bound.kernels[0].interval_ns == (0, 1000)


def test_retime_uses_least_attainable_integer_tick() -> None:
    kernel = _kernel("tiny", 0, 1)
    estimate = _estimate((0, 4000))
    assert dvfs._retime_kernels((kernel,), estimate, _CLOCK)[0].interval_ns == (0, 1)
    assert dvfs._retime_kernels((replace(kernel, start_ns=10**18, end_ns=10**18 + 1),),
                              estimate, _CLOCK)[0].interval_ns == (10**18, 10**18 + 1)


@pytest.mark.parametrize(("interval", "reason"), (
    (RawSignedInterval(0, -1, 0), "invalid_bounds"),
    (RawSignedInterval(4, 3, 0), "invalid_bounds"),
    (RawSignedInterval(0, 1, 7), "invalid_owner"),
    (RawSignedInterval(0, 1, -1), "invalid_owner"),
    (RawSignedInterval(0, 1, True), "requires_signed_integers"),
))
def test_waterfall_rejects_raw_signed_interval_before_owner_decode(interval: RawSignedInterval, reason: str) -> None:
    with pytest.raises(ValueError, match=f"raw_interval_{reason}"):
        dvfs._waterfall_bins(0, 10, (interval,))


def test_waterfall_partitions_markers_by_the_six_owner_priorities_and_idle() -> None:
    intervals = tuple(RawSignedInterval(10 + owner, 16, owner) for owner in range(6))
    intervals += tuple(RawSignedInterval(16 + owner, 17 + owner, owner) for owner in range(6))
    assert dvfs._waterfall_bins(9, 24, intervals) == {
        "comm": 7, "aicpu": 1, "cube": 1, "vector": 1, "hbm": 1, "host_bubble": 1, "idle_or_wait": 3,
    }


@pytest.mark.parametrize(("sku", "raw_core", "core"), (
    ("Ascend950DT_9582", "MIX_AIC", "MIX"),
    ("Ascend950DT_9582", "AI_VECTOR_CORE", "AIV"),
    ("Ascend910_9362", "MIX_AIC", "MIX"),
    ("Ascend910_9362", "AI_VECTOR_CORE", "AIV"),
))
def test_superkernel_csv_receipt_admits_verified_mixed_and_vector_launches(
    tmp_path: Path, sku: str, raw_core: str, core: ReconciliationCoreType,
) -> None:
    name = "sk_12_MatMulV3_AddRmsNormBias" if core == "MIX" else "sk_19_Scatter"
    path = tmp_path / "kernel_details.csv"
    path.write_text(
        "Name,Type,Task Type,Task Start Time(us),Duration(us),SuperKernel Region ID,SuperKernel ABI Symbol,"
        "Compiler Revision,Compiler Receipt SHA256,DCCI After Kernel End\n"
        f"{name},{name},{raw_core},0,1,layer0,{name},compiler-pin,{'a' * 64},.*\n",
        encoding="utf-8",
    )
    row, = ingest.read_kernel_details(path, rank_csvs=())
    receipt = classify.superkernel_evidence(row)
    assert row.family == "super_kernel" and row.core_type == core
    assert receipt is not None and receipt.dcci_after_kernel_end == (".*",)
    bundle = ObservedStepBundle("capture://sk", "sha", "body", 0, "aclgraph_full", (row,),
                                ObservedStepAccounting(1, 1, 1, 0, 0))
    kernel = replace(_kernel(name, 0, 1000, core=core), superkernel_admission=receipt)
    plan = ExpectedStepPlan("receipt", "plan", "body", 0, replace(_HARDWARE, sku_id=sku),
                            ExpectedStepSummary(1), (kernel,), ())
    selection = ObservedStepSelection("selected", row_indices=(0,))
    report = engine.reconcile_four_layer(plan, bundle, scope="body", step_selection=selection, include_scorecard_3d=False)
    assert [op.match_status for op in report.layer1_ops] == ["matched"]
    assert ingest.select_steady_decode_step(bundle).reason == "missing_step_markers"

    with pytest.raises(engine.ReconciliationCapabilityGap, match="no matching physical region") as missing:
        engine.reconcile_four_layer(replace(plan, kernels=()), bundle, scope="body", step_selection=selection)
    assert missing.value.code == "reconciliation_superkernel_unmodeled"
    unverified = replace(bundle, kernels=(replace(row, superkernel_admission=None),))
    with pytest.raises(engine.ReconciliationCapabilityGap, match="missing or invalid compiler receipt"):
        engine.reconcile_four_layer(plan, unverified, scope="body", step_selection=selection)
    forged = replace(row, superkernel_admission=replace(receipt, abi_symbol="different"))
    assert classify.superkernel_evidence(forged) is None


def _row_witness(widths: tuple[int, ...], padded_batch: int, trailing: int = 0) -> RaggedRowGeometryWitness:
    ids = tuple(f"req-{i}" for i in range(len(widths)))
    pad_rows = padded_batch - len(widths)
    stride = max(widths)
    offsets = [0]
    for width in (*widths, *((stride,) * pad_rows)):
        offsets.append(offsets[-1] + width)
    valid = sum(widths)
    mask = (True,) * valid + (False,) * (offsets[-1] - valid + trailing)
    return RaggedRowGeometryWitness(
        ids, len(widths), padded_batch, "launch-key", (*ids, *((None,) * pad_rows)),
        tuple(offsets), (*range(128, 128 + len(widths)), *((0,) * pad_rows)),
        mask, widths, len(mask) - valid,
    )


@pytest.mark.parametrize(("live", "physical", "width"), ((3, 4, 1), (7, 8, 1), (31, 32, 1),
                                                         (15, 128, 8), (3, 16, 4), (3, 20, 5)))
def test_padded_aclgraph_geometry_is_bound_to_rank_step_and_capture(live: int, physical: int, width: int) -> None:
    geometry = _row_witness((width,) * live, physical // width)
    selection = ObservedStepSelection(
        "selected", selected_step_index=5, observed_batch_size=live, observed_query_tokens=physical,
    )
    record = json.loads(json.dumps(dict(asdict(geometry), rank=2, capture_sha256="digest", step_index=5)))
    assert bridge._rank_step_geometry([record], 1, "digest", selection) is None
    assert bridge._rank_step_geometry([record], 2, "different", selection) is None
    assert bridge._rank_step_geometry([record], 2, "digest", replace(selection, selected_step_index=6)) is None
    assert bridge._rank_step_geometry([record], 2, "digest", selection) == geometry
    assert bridge._capture_row_geometry(replace(selection, ragged_row_geometry=geometry), "aclgraph_full_decode") == geometry
    with pytest.raises(ValueError, match="missing_profiled_row_geometry_evidence"):
        bridge._capture_row_geometry(selection, "aclgraph_full_decode")


def test_divisible_geometry_uses_ids_offsets_and_masks() -> None:
    uniform = _row_witness((2, 2), 2)
    ragged = _row_witness((1, 3), 2, trailing=0)
    selection = ObservedStepSelection("selected", observed_batch_size=2, observed_query_tokens=4)
    assert bridge._capture_row_geometry(replace(selection, ragged_row_geometry=uniform), "aclgraph_full_decode") == uniform
    assert bridge._capture_row_geometry(replace(selection, ragged_row_geometry=ragged), "eager") == ragged
    assert uniform.offsets == (0, 2, 4) and ragged.offsets == (0, 1, 4)
    with pytest.raises(ValueError, match="missing_profiled_row_geometry_evidence"):
        bridge._capture_row_geometry(selection, "eager")
    with pytest.raises(ValueError, match="full_capture_requires_uniform_width"):
        bridge._capture_row_geometry(replace(selection, ragged_row_geometry=ragged), "aclgraph_full_decode")
    with pytest.raises(ValueError, match="ragged_row_invalid_owners"):
        replace(ragged, row_owners=("req-0", "req-0"))
    with pytest.raises(ValueError, match="ragged_row_width_mask_mismatch"):
        replace(ragged, valid_mask=(True, True, False, True))
    with pytest.raises(ValueError, match="ragged_row_invalid_offsets"):
        replace(ragged, offsets=(0, 5, 4))
    with pytest.raises(ValueError, match="ragged_row_padding_mismatch"):
        replace(_row_witness((1, 1), 2, trailing=1), padding=0)


@pytest.mark.parametrize(("widths", "padded", "mode", "spec_k"), (
    ((1,) * 3, 4, "aclgraph_full_decode", 0),
    ((1,) * 7, 8, "aclgraph_full_decode", 0),
    ((1,) * 31, 32, "aclgraph_full_decode", 0),
    ((8,) * 15, 16, "aclgraph_full_decode", 7),
    ((4,) * 3, 4, "aclgraph_full_decode", 3),
    ((5,) * 3, 4, "aclgraph_full_decode", 4),
    ((2, 2), 2, "eager", 0),
    ((1, 3), 2, "eager", 0),
))
def test_capture_prediction_compiles_distinct_physical_and_live_geometry(
    tmp_path: Path, widths: tuple[int, ...], padded: int, mode: str, spec_k: int,
) -> None:
    geometry = _row_witness(widths, padded)
    count = len(geometry.valid_mask)
    path = tmp_path / "kernel_details.csv"
    ops = (
        ("Embedding", "16,8;3", "3,8"), ("RmsNorm", f"{count},8", f"{count},8"),
        ("FusedInferAttentionScore", "", ""), ("SwiGlu", "", ""), ("MatMulV3", "3,8;8,16", "3,16"),
    )
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("Name", "Type", "Task Type", "Task Start Time(us)", "Duration(us)",
                         "Input Shapes", "Input Dtypes", "Output Shapes", "Iteration ID", "Phase"))
        for i, (name, inputs, output) in enumerate(ops):
            writer.writerow((name, name, "AI_VECTOR_CORE", i, 0.5, inputs, "BF16;INT32", output, 0, "decode"))
    (tmp_path / "capture_meta.json").write_text(json.dumps({
        "kernel_csvs": [{"file": path.name, "active_batch_size": len(widths), "sha256": sha256_file(path)}],
        "profiled_requests": [{"usage": {"prompt_tokens": 128, "completion_tokens": 32}}],
        "ragged_row_geometry": [dict(asdict(geometry), rank=0, capture_sha256=sha256_file(path), step_index=0)],
    }), encoding="utf-8")
    case = CaptureCaseMetadata("case", path, model_key="qwen3-8b", num_layers=1, ep=1,
                               execution_slice=mode, hardware="Ascend950DT_9582", spec_k=spec_k,
                               spec_method="ngram" if spec_k else None, observed_acceptance_length=2.0 if spec_k else None)

    with ruler.use_reconciliation_runtime(None):
        bridge.install_reconciliation_runtime()
        evaluation = ruler.evaluate_capture_case(case, prediction_api=api, dvfs_replay_mode="piecewise")
    assert evaluation.reason is None
    assert evaluation.selection is not None and evaluation.selection.ragged_row_geometry == geometry
    assert evaluation.report is not None and "capture_window_query_token_mismatch" not in evaluation.report.regression_flags
