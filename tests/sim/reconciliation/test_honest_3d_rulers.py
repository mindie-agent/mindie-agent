# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Reconciliation derives its measurements from PMU counters and device timelines."""

import csv
import json
from dataclasses import replace

import pytest
from mindie_agent.profiler.reconcile.classify import classify_observed_pmu_bottleneck
from mindie_agent.profiler.reconcile.engine import (
    reconcile_four_layer as engine_reconcile_four_layer,
)
from mindie_agent.profiler.reconcile.ingest import read_kernel_details
from mindie_agent.profiler.reconcile.layers import reconcile_layers
from mindie_agent.profiler.reconcile.op_align import (
    compare_op,
    extra_op,
)
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir import ResolvedAbiCapability, VectorNormKernelSpec
from mindie_agent.sim.ir.origin_receipt import (
    EvaluatedKernelReceipt,
    EvaluatedOriginReceipt,
    MemoryCapacityReceipt,
    StepSummaryMetrics,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalKernelPlan, SemanticRegion
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric
from mindie_agent.sim.reconciliation import (
    CaptureAccounting,
    ObservedKernel,
    ProfilerCapture,
    project_expected_step_plan,
    project_observed_step_bundle,
)
from mindie_agent.sim.reconciliation.contracts import KernelPMU
from mindie_agent.sim.reconciliation.projection import _project_hardware, project_expected_kernel
from mindie_agent.sim.schema.json_wire import json_payload

pytestmark = pytest.mark.tier0


@pytest.fixture
def prediction():
    hw = resolve_hardware_env("Ascend910_9382", mode="disabled")
    key = (0, 0, 0, "norm")
    abi = ResolvedAbiCapability("rms_norm", "aclnnRmsNorm", True, EMPTY_SLOT, "aclnn", "auto_default", EMPTY_SLOT)
    op = PhysicalKernelOp(key, ("norm",), "norm", abi, (), (), VectorNormKernelSpec(),
                          0, EMPTY_SLOT, 0, "eager", (), ())
    kernel = EvaluatedKernelReceipt(
        occurrence_key=key, aclnn_symbol="aclnnRmsNorm", family="norm", stream_id=0, core_type="MIX",
        start_us=0, duration_us=8, l_star_us=1, gap_vs_l_star_us=7, compute_ops=0,
        hbm_read_bytes=16, hbm_write_bytes=0, hbm_total_bytes=16, link_bytes=0,
        mfu=0, mbu=0, link_util=0, bound_type="hbm", start_ns=0, end_ns=8000,
    )
    return kernel, op, hw


def test_matched_and_extra_kernels_record_measured_fixpipe_and_blocks(tmp_path, prediction):
    path = tmp_path / "kernel_details.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow((
            "Name", "Type", "Accelerator Core", "Start Time(us)", "Duration(us)",
            "Block Dim", "Mix Block Num", "AIC_FIXPIPE_RATIO", "aic_mac_ratio", "aiv_mte2_ratio",
        ))
        writer.writerow(("aclnnRmsNorm", "RmsNorm", "MIX_AIC", 0, 10, 32, 64, 0.58, 0.1, 0.51))
    observed, = read_kernel_details(path, rank_csvs=())
    assert observed.pmu.raw_core_type == "MIX_AIC"

    diff = compare_op(project_expected_kernel(prediction[0], prediction[1]), observed, "region", _project_hardware(prediction[2]))
    assert diff.pred_bound_type == "hbm"
    assert diff.obs_dominant_pipe == "aic_fixpipe"
    assert diff.obs_bound_type == "fixpipe"
    assert diff.pipe_bottleneck_match is False
    assert (diff.obs_block_num, diff.obs_mix_block_num) == (32, 64)
    assert (diff.pred_duration_us, diff.obs_duration_us, diff.ape_pct, diff.signed_bias_pct) == (8, 10, 20, -20)
    pred, op, hw = prediction
    assert compare_op(project_expected_kernel(replace(pred, bound_type="aic"), op), observed, "region", _project_hardware(hw)).pipe_bottleneck_match is True

    extra = extra_op(observed, "region")
    assert (extra.obs_dominant_pipe, extra.obs_bound_type) == ("aic_fixpipe", "fixpipe")
    assert (extra.obs_block_num, extra.obs_mix_block_num, extra.pipe_bottleneck_match) == (32, 64, None)

    # The same serialized fields are available to both matched and extra consumers.
    serialized = json.loads(json.dumps(json_payload((diff, extra))))
    for row, match in zip(serialized, (False, None), strict=True):
        assert {key: row[key] for key in (
            "obs_dominant_pipe", "obs_bound_type", "obs_block_num", "obs_mix_block_num", "pipe_bottleneck_match",
        )} == {
            "obs_dominant_pipe": "aic_fixpipe", "obs_bound_type": "fixpipe",
            "obs_block_num": 32, "obs_mix_block_num": 64, "pipe_bottleneck_match": match,
        }


@pytest.mark.parametrize("pmu", (
    None,
    KernelPMU(blocks=32, counters=(("aic_total_cycles", "7400"),)),
    KernelPMU(counters=(("aic_mac_ratio", "NaN"), ("mte2_ratio", "-0.01"),
                        ("aiv_vec_ratio", "inf"), ("aic_fixpipe_ratio", ""), ("aiv_scalar_ratio", "N/A"))),
))
def test_unmeasured_pipe_fields_stay_absent(pmu, prediction):
    pred, op, hw = prediction
    observed = ObservedKernel("aclnnRmsNorm", "RmsNorm", "MIX", 0, 5, pmu=pmu)
    for bound in ("hbm", "launch"):
        diff = compare_op(project_expected_kernel(replace(pred, bound_type=bound), op), observed, "region", _project_hardware(hw))
        assert (diff.obs_dominant_pipe, diff.obs_bound_type, diff.pipe_bottleneck_match) == (None, None, None)
        assert diff.obs_block_num == (pmu.blocks if pmu else None)


@pytest.mark.parametrize(("counters", "core_type", "duration", "expected"), (
    ((("MAC_RATIO", "0.55"), ("mte2_ratio", "0.52")), "AIC", 10, ("aic_mac", "aic")),
    ((("mac_ratio", "0.20"), ("mte2_ratio", "0.52")), "AIC", 10, ("aic_mte2", "hbm")),
    ((("vec_ratio", "0.35"), ("mte2_ratio", "0.81")), "AIV", 10, ("aiv_mte2", "hbm")),
    ((("vec_ratio", "0.85"), ("mte2_ratio", "0.52")), "AIV", 10, ("aiv_vec", "aiv")),
    ((("mte1_ratio", "0.50"),), "AIC", 10, ("aic_mte1", "aic")),
    ((("fixpipe_ratio", "0.67"),), "MIX", 10, ("aic_fixpipe", "fixpipe")),
    ((("mte3_ratio", "0.75"),), "AIV", 10, ("aiv_mte3", "hbm")),
    ((("scalar_ratio", "0.88"),), "AIV", 10, ("aiv_scalar", "aiv")),
    ((("aiv_vec_ratio", "0.15"),), "AIV", 5, ("aiv_vec", "aiv")),
    ((("aic_mac_ratio", "0.14"),), "AIC", 6, ("launch_or_prologue", "launch")),
    ((("aic_mac_ratio", "0.00"),), "AIC", 7, ("low_util_or_sync", "launch")),
    ((("aic_fixpipe_ratio", "0.60"), ("aic_mac_ratio", "0.60")), "MIX", 10, ("aic_mac", "aic")),
))
def test_pipe_aliases_utilization_threshold_and_tie_order(counters, core_type, duration, expected):
    row = ObservedKernel("kernel", "", core_type, 0, duration, pmu=KernelPMU(counters=counters))
    assert classify_observed_pmu_bottleneck(row) == expected


def test_legacy_csv_retains_pipe_ratios_without_other_optional_columns(tmp_path, prediction):
    path = tmp_path / "kernel_details.csv"
    path.write_text(
        "Name,Type,Accelerator Core,Start Time(us),Duration(us),vec_ratio,mte2_ratio\n"
        "aclnnRmsNorm,RmsNorm,AI_VECTOR_CORE,0,10,0.45,0.72\n",
        encoding="utf-8",
    )
    row, = read_kernel_details(path, rank_csvs=())
    pred, op, hw = prediction
    diff = compare_op(project_expected_kernel(pred, op), row, "region", _project_hardware(hw))
    assert (diff.obs_dominant_pipe, diff.obs_bound_type, diff.pipe_bottleneck_match) == ("aiv_mte2", "hbm", True)


@pytest.mark.parametrize(("core", "kind", "bound"), (
    ("AIV", "allreduce", "link"), ("HCCL", None, "link"), ("AICPU", None, "aicpu"),
))
def test_collective_and_aicpu_identity_takes_precedence_over_pipes(core, kind, bound):
    observed = ObservedKernel("device", "", core, 0, 1, collective_kind=kind)
    assert classify_observed_pmu_bottleneck(observed) == ("comm_or_aicpu", bound)
    observed = replace(observed, pmu=KernelPMU(counters=(("aiv_vec_ratio", "0.95"),)))
    assert classify_observed_pmu_bottleneck(observed) == ("comm_or_aicpu", bound)


@pytest.fixture
def overlapping_kernels():
    return tuple(
        ObservedKernel(name, kind, core, start, (stop - start) / 1000, family=family,
                       collective_kind=collective, stream_id=stream, duration_ns=stop - start, region_id="region")
        for name, kind, core, start, stop, stream, family, collective in (
            ("aclnnRmsNorm", "RmsNorm", "MIX", 0, 10000, 0, "norm", None),
            ("Cast", "Cast", "AIV", 5000, 12000, 1, "elementwise", None),
            ("hcom_allReduce", "HcomAllReduce", "HCCL", 8500, 15500, 3, "collective", "allreduce"),
            ("AivKernel", "hcom_allReduce__0", "HCCL", 9000, 15000, 2, "collective", "allreduce"),
            ("Gelu", "Gelu", "AIV", 20000, 23000, 1, "elementwise", None),
            ("hcom_aicpu_schedule", "HCCL_AICPU_Sched", "AICPU", 30000, 34000, 3, "hccl_aicpu_schedule", None),
        )
    )


def _assert_clean_busy_times(diff, *, subtotal_us):
    assert diff.obs_subtotal_us == subtotal_us
    assert diff.obs_busy_union_us == 18
    assert diff.obs_wall_span_us == 23
    assert diff.obs_overlap_saved_us == 8
    assert diff.obs_compute_busy_us == 15
    assert diff.obs_comm_busy_us == 6


def test_layer_union_cleans_shadow_and_async_dispatch_and_keeps_legacy_sum(prediction, overlapping_kernels):
    pred, op, hw = prediction
    matched = compare_op(project_expected_kernel(pred, op), overlapping_kernels[0], "region", _project_hardware(hw))
    missing = compare_op(project_expected_kernel(pred, op), None, "missing", _project_hardware(hw))
    extras = tuple(extra_op(row, "region") for row in overlapping_kernels[1:])
    owners = dict.fromkeys(range(len(overlapping_kernels)), "region")
    diff, absent = reconcile_layers((matched, *extras, missing), {}, overlapping_kernels, owners)

    _assert_clean_busy_times(diff, subtotal_us=37)
    assert diff.matched_count == 1
    assert diff.obs_kernel_count == len(overlapping_kernels)
    assert diff.pred_subtotal_us == 8
    assert diff.subtotal_ape_pct == pytest.approx(29 / 37 * 100)
    assert absent.obs_subtotal_us == 0
    assert (absent.obs_busy_union_us, absent.obs_wall_span_us, absent.obs_overlap_saved_us,
            absent.obs_compute_busy_us, absent.obs_comm_busy_us) == (None, None, None, None, None)


def test_layer_union_keeps_collective_outside_shadow_tolerance(overlapping_kernels):
    wrapper = replace(overlapping_kernels[2], start_ns=8499)
    child = overlapping_kernels[3]
    diff, = reconcile_layers((extra_op(wrapper, "region"), extra_op(child, "region")),
                             {}, (wrapper, child), {0: "region", 1: "region"})
    assert diff.obs_comm_busy_us == 7.0
    assert diff.obs_overlap_saved_us == 6.0


def test_layer_union_recognizes_shadow_signatures_without_preclassified_collective_kind(overlapping_kernels):
    rows = tuple(replace(row, collective_kind=None) for row in overlapping_kernels[2:4])
    diff, = reconcile_layers(tuple(extra_op(row, "region") for row in rows), {}, rows, {0: "region", 1: "region"})
    assert diff.obs_subtotal_us == 13
    assert diff.obs_comm_busy_us == 6
    assert diff.obs_overlap_saved_us == 0


def test_four_layer_report_uses_observed_intervals_and_serializes_busy_times(prediction, overlapping_kernels):
    pred, op, hw = prediction
    region = SemanticRegion("region", "norm_residual", "target", 0, 0, ("norm",))
    plan = PhysicalKernelPlan("graph", hw, "stack", "rewrite", ((0, (op,)),), (region,), ())
    summary = StepSummaryMetrics(
        step_span_us=8, l_star_step_us=1, overlap_efficiency=0, mfu=0, mbu=0, link_util=0,
        effective_tokens_per_step=1, tpot_ms=Metric.unobserved(), ttft_ms=Metric.unobserved(),
        goodput_prefill_tps_per_die=0, goodput_decode_tps_per_die=0, exposed_hbm_us=8, step_span_ns=8000,
    )
    budget = int(hw.installed_hbm_bytes * hw.usable_hbm_ratio)
    receipt = EvaluatedOriginReceipt(
        plan.physical_plan_sha256, hw, "model", (pred,),
        MemoryCapacityReceipt(hw.installed_hbm_bytes, budget, 0, 0, 0, 0, 0, budget, True),
        summary, Metric.unobserved(),
    )
    digest = "1" * 64
    capture = ProfilerCapture(f"capture://test/model/{digest}", digest, "model", 0, "eager",
                              overlapping_kernels, CaptureAccounting(23, 18, 26, 3, 5))
    expected = project_expected_step_plan(receipt, plan, rank=capture.rank, scope="model", fit_capture_uris=())
    observed = project_observed_step_bundle(capture)
    report = engine_reconcile_four_layer(expected, observed, scope="model")
    diff, = report.layer2_regions
    _assert_clean_busy_times(diff, subtotal_us=26.0)
    row, = json.loads(json.dumps(json_payload(report)))["layer2_regions"]
    assert (row["obs_busy_union_us"], row["obs_wall_span_us"], row["obs_overlap_saved_us"],
            row["obs_compute_busy_us"], row["obs_comm_busy_us"]) == (18, 23, 8, 15, 6)


def test_cross_region_hccl_shadow_does_not_wipe_matched_region() -> None:
    """P0 regression: ±500ns AivKernel shadow in unmapped_extra must not wipe matched comm region."""
    from mindie_agent.contracts.reconciliation import Layer1OpDiff

    wrapper = ObservedKernel(
        "hcom_allReduce", "hcom_allReduce", "HCCL", 9000, 6.0, 0.0, None,
        family="allreduce", collective_kind="allreduce", region_id="layer0_comm", duration_ns=6000,
    )
    child = ObservedKernel(
        "AivKernel", "hcom_allReduce__0", "HCCL", 9100, 6.0, 0.0, None,
        family="allreduce", collective_kind="allreduce", region_id="unmapped_extra", duration_ns=6000,
    )
    launch = ObservedKernel(
        "launch_marker", "LAUNCH", "LAUNCH", 0, 5.0, 0.0, None,
        family="launch", region_id="layer0_comm", duration_ns=5000,
    )
    zero_marker = ObservedKernel(
        "zero_marker", "EVENT", "AIV", 0, 0.0, 0.0, None,
        family="elementwise", region_id="layer0_comm", duration_ns=0,
    )
    op = Layer1OpDiff(
        (0, 0, 0, "s0.l0.ar"), "layer0_comm", "allreduce", "HcclAllreduce", "hcom_allReduce",
        "hcom_allReduce", "matched", pred_core_type="HCCL", obs_core_type="HCCL",
        pred_duration_us=6.0, obs_duration_us=6.0, pred_duration_ns=6000, obs_duration_ns=6000,
        communication=True,
    )
    extra = Layer1OpDiff(
        None, "unmapped_extra", "allreduce", None, "AivKernel", "hcom_allReduce__0",
        "extra_in_silicon", obs_core_type="HCCL", obs_duration_us=6.0, obs_duration_ns=6000,
        communication=True,
    )
    diffs = {
        d.region_id: d
        for d in reconcile_layers((op, extra), {}, (wrapper, child, launch, zero_marker), {0: "layer0_comm", 1: "unmapped_extra", 2: "layer0_comm", 3: "layer0_comm"})
    }
    assert diffs["layer0_comm"].obs_comm_busy_us == 6.0
    assert diffs["layer0_comm"].obs_compute_busy_us == 0.0
    assert diffs["layer0_comm"].obs_busy_union_us == 6.0
    assert diffs["layer0_comm"].obs_wall_span_us == 6.0
    assert diffs["unmapped_extra"].obs_comm_busy_us == 0.0
    assert diffs["unmapped_extra"].obs_busy_union_us == 0.0
