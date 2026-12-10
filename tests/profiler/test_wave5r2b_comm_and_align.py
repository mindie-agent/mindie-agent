# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from dataclasses import replace

import pytest
from mindie_agent.contracts.reconciliation import (
    AmbiguousObservedBatchGeometry,
    ClockIntervalSample,
    ExpectedCollectiveGeometry,
    ExpectedHardwareProfile,
    ExpectedKernelSpec,
    ExpectedStepPlan,
    ExpectedStepSummary,
    ExpectedTensorLayout,
    ObservedKernelRecord,
    ObservedStepAccounting,
    ObservedStepBundle,
    ObservedStepSelection,
    ObservedTraceStep,
    Qwen4ExpSyncEvidence,
)
from mindie_agent.profiler.reconcile.classify import (
    classify_observed_kernel_signature,
    hccl_wrapper_pairs,
)
from mindie_agent.profiler.reconcile.comm_and_host import comm_diffs
from mindie_agent.profiler.reconcile.engine import reconcile_four_layer
from mindie_agent.profiler.reconcile.ingest import (
    capture_device_rows,
    extract_observed_body_rows,
    read_kernel_details,
    restrict_capture,
    select_steady_decode_step,
)
from mindie_agent.profiler.reconcile.op_align import (
    _compatible_core,
    align_kernels_entailed,
    compare_op,
)
from mindie_agent.profiler.sources.comm_normalize import (
    DEFAULT_HCCL_SHADOW_TOLERANCE_NS,
    decompose_cross_rank_entry_skew,
    parse_hccl_wrapper_identity,
    strip_hccl_aicpu_schedule_rows,
)

pytestmark = pytest.mark.tier0
_HW = ExpectedHardwareProfile("test-sku", "hw", nominal_clock_mhz=1000)
_LANE = {"capture_window_id": "graph", "device_id": 0, "stream_id": 7}


def _pred(index=0, symbol="aclnnRmsNorm", *, family="norm", core="AIV", start=0, duration=1000, **evidence):
    return ExpectedKernelSpec(
        (0, 0, 0, str(index)), symbol, family, core, start / 1000, duration / 1000, 0,
        start, start + duration, duration, 0, 0, "aiv", **evidence,
    )


def _row(name="RmsNorm", start=0, duration=1000, *, op_type=None, **evidence):
    return ObservedKernelRecord(
        name, op_type or name, "AIV", start, duration / 1000, duration_ns=duration, **evidence,
    )


def _bundle(*rows, **evidence):
    return ObservedStepBundle(
        "capture://step", "digest", "model", 0, "eager", rows, ObservedStepAccounting(0, 0, 0, 0, 0), **evidence,
    )


def _plan(*kernels, duration=1000):
    return ExpectedStepPlan(
        "receipt", "plan", "model", 0, _HW,
        ExpectedStepSummary(duration / 1000, duration, exposed_vector_us=duration / 1000), kernels, (),
    )


def _align(predicted, observed):
    return align_kernels_entailed(predicted, observed, dict.fromkeys(row.occurrence_key for row in predicted))


@pytest.mark.parametrize("name", (
    "allreduceAicpuKernel", "allgatherAicpuKernel", "reduce_scatterAicpuKernel",
    "alltoallAicpuKernel", "alltoallvAicpuKernel", "sendAicpuKernel",
    "receiveAicpuKernel", "broadcastAicpuKernel", "HcclLaunchAicpuKernel",
))
def test_scheduler_classifies_as_non_kernel(name):
    assert classify_observed_kernel_signature(name, "AI_CPU") == ("hccl_aicpu_schedule", None)


def test_collective_alignment_accepts_aicpu_and_hccl_core_types():
    assert _compatible_core("HCCL", "AICPU", collective=True)
    assert _compatible_core("AICPU", "HCCL", collective=True)
    assert not _compatible_core("HCCL", "AICPU", collective=False)
    assert not _compatible_core("AICPU", "HCCL", collective=False)
    pred_hccl = _pred(
        0, "HcclAllGather", family="allgather", core="HCCL", start=0, duration=40_000,
        spec_kind="collective", device_kernel_expansion=("hcom_allGather_AicpuKernel",),
        collective=ExpectedCollectiveGeometry("allgather", "tp", "d2d_intra_node", 4),
    )
    obs_aicpu = replace(
        _row("hcom_allGather_AicpuKernel_503_1_0", 0, 42_000, op_type="HcclAllGather"),
        core_type="AICPU", family="collective", collective_kind="allgather",
    )
    assert _align((pred_hccl,), (obs_aicpu,)).pairs == {0: 0}
    pred_aicpu = replace(pred_hccl, core_type="AICPU")
    obs_hccl = replace(obs_aicpu, core_type="HCCL")
    assert _align((pred_aicpu,), (obs_hccl,)).pairs == {0: 0}


def test_scheduler_shadow_cannot_expand_step_or_break_waterfall():
    scheduler = _row("allreduceAicpuKernel", 1000, 20_000, family="hccl_aicpu_schedule", **_LANE)
    first, second = _row("RmsNorm", 2000, 4000), _row("RmsNorm", 8500, 2500)
    bundle = _bundle(
        scheduler, first, second,
        clock_samples=tuple(ClockIntervalSample(t, 1000) for t in (0, 1200, 2050, 10_000, 11_000, 23_000)),
    )
    device, (shadow,) = strip_hccl_aicpu_schedule_rows(bundle.kernels, bundle.capture_sha256, bundle.rank)
    assert device == (first, second)
    assert (shadow.record_kind, shadow.start_ns, shadow.duration_ns, shadow.capture_window_id) == (
        "hccl_aicpu_schedule", 1000, 20_000, "graph",
    )
    restricted = restrict_capture(bundle, bundle.kernels)
    assert restricted.kernels == device
    assert restricted.trace_origin_ns == 2000
    assert restricted.accounting == ObservedStepAccounting(9, 6.5, 6.5, 0, 2.5)
    assert restricted.non_kernel_records == (shadow,)
    assert restricted.clock_samples == bundle.clock_samples[1:4]
    plan = _plan(_pred(duration=4000), _pred(1, start=4000, duration=2500), duration=6500)
    selection = ObservedStepSelection("selected", row_indices=(0, 1, 2))
    report = reconcile_four_layer(plan, bundle, scope="model", step_selection=selection)
    assert report.non_kernel_records == (shadow,)
    assert report.waterfall.waterfall_residual_ns == 0
    assert "WATERFALL_CONSERVATION_BREACH" not in report.regression_flags
    assert report.layer4_host_bubble.obs_wall_span_us == 9


def test_restrict_capture_uses_only_device_intervals_for_wall_span():
    launch = replace(_row("launch", duration=100), core_type="LAUNCH")
    kernel = _row(start=100, duration=100)
    bundle = _bundle(launch, kernel, clock_samples=(ClockIntervalSample(0, 1000),))
    restricted = restrict_capture(bundle, bundle.kernels)
    assert restricted.accounting == ObservedStepAccounting(0.1, 0.1, 0.1, 0, 0)
    assert restricted.trace_origin_ns == 100
    report = reconcile_four_layer(
        _plan(_pred(duration=100), duration=100), bundle, scope="model",
        step_selection=ObservedStepSelection("selected", row_indices=(0, 1)),
    )
    assert report.waterfall.waterfall_residual_ns == 0

    shadow = _row("allreduceAicpuKernel", 500, 100, family="hccl_aicpu_schedule")
    for row, record_kinds in ((launch, []), (shadow, ["hccl_aicpu_schedule"])):
        restricted = restrict_capture(bundle, (row,))
        assert restricted.kernels == (row,)
        assert restricted.accounting == ObservedStepAccounting(0, 0, 0, 0, 0)
        assert restricted.trace_origin_ns == 0
        assert restricted.clock_samples == ()
        assert [record.record_kind for record in restricted.non_kernel_records] == record_kinds


@pytest.mark.parametrize(("wait", "preserved_wait"), ((0, 42.0), (3.0, 3.0), (None, 42.0)))
def test_wrapper_join_at_shared_500_ns_tolerance(wait, preserved_wait):
    wrapper = _row(
        "hcom_allReduce__503_390_6", 1000, 2000, wait_us=42, wire_bytes=4096, payload_bytes=2048,
        payload_is_shard=True, rank_durations_us=(2.0, 1.8), rank_csv_evidence=True,
        supporting_capture_sha256s=("wrapper",), task_id=4, **_LANE,
    )
    child = _row(
        "AivKernel", 1500, 2000, op_type="HcclAllReduce", wait_us=wait,
        supporting_capture_sha256s=("child",), capture_window_id="graph", device_id=0, stream_id=8, task_id=5,
    )
    assert DEFAULT_HCCL_SHADOW_TOLERANCE_NS == 500
    assert hccl_wrapper_pairs((wrapper, child)) == ({0: 1}, set())
    assert hccl_wrapper_pairs((wrapper, replace(child, start_ns=1501))) == ({}, set())
    (merged,), (record,) = capture_device_rows(_bundle(wrapper, child))
    assert merged.interval_ns == child.interval_ns
    assert (merged.hccl_group_name, merged.hccl_op_seq, merged.wait_us) == ("503", 390, preserved_wait)
    assert (merged.wire_bytes, merged.payload_bytes, merged.payload_is_shard) == (4096, 2048, True)
    assert merged.supporting_capture_sha256s == ("child", "wrapper")
    assert merged.rank_durations_us == (2.0, 1.8)
    assert merged.rank_csv_evidence
    assert record.record_kind == "hccl_wrapper"
    pred = _pred(symbol="HcclAllReduce", family="collective", task_id=4, **_LANE)
    assert _align((pred,), (merged,)).certifications == {0: "anchor_certified"}


def test_pairing_uses_child_hccl_identity_for_concurrent_groups():
    first = _row("hcom_allReduce__503_390_6")
    second = _row("hcom_allReduce__182_390_6")
    children = tuple(_row("AivKernel", op_type=row.name) for row in (second, first))
    assert hccl_wrapper_pairs((first, second, *children)) == ({0: 3, 1: 2}, set())
    device, _ = capture_device_rows(_bundle(first, second, *children))
    assert [row.hccl_group_name for row in device] == ["182", "503"]


def test_wrapper_join_preserves_identity_from_child_kernel_type():
    wrapper = _row("hcom_allReduce", 1000, 2000)
    child = _row("AivKernel", 1500, 2000, op_type="hcom_allReduce__503_390_6")
    assert hccl_wrapper_pairs((wrapper, child)) == ({0: 1}, set())
    (merged,), _ = capture_device_rows(_bundle(wrapper, child))
    assert (merged.hccl_group_name, merged.hccl_op_seq) == ("503", 390)


@pytest.mark.parametrize("name", ("hcom_allGather__097_112_2", "hcom_allGather_AicpuKernel_097_112_2"))
def test_standalone_wrappers_retain_group_identity(name):
    assert parse_hccl_wrapper_identity(name) == ("097", 112)
    assert classify_observed_kernel_signature(name, "AI_CPU") == ("collective", "allgather")
    (row,), ledger = capture_device_rows(_bundle(_row(name)))
    assert not ledger
    assert (row.hccl_group_name, row.hccl_op_seq) == ("097", 112)


def test_rank_entry_skew_is_not_charged_to_fabric_bandwidth():
    rank_durations = (9568.0, 17.64)
    assert decompose_cross_rank_entry_skew(9568, rank_durations) == (17.64, 9550.36)
    assert decompose_cross_rank_entry_skew(42, (float("nan"), 1)) == (42, 0.0)
    group = ExpectedCollectiveGeometry("allreduce", "tp", "d2d_intra_node", 2)
    pred = _pred(symbol="HcclAllReduce", family="collective", core="HCCL", spec_kind="collective",
                 collective=group, link_bytes=4096)
    row = _row("hcom_allReduce_503_390_6", duration=9_568_000, family="collective",
               wire_bytes=4096, collective_kind="allreduce", rank_durations_us=rank_durations)
    diff, = comm_diffs((pred,), (row,), {0: 0}, _HW, 9568)
    assert (diff.obs_total_comm_us, diff.obs_exposed_comm_us) == (9568, 9568)
    assert (diff.wire_est_us, diff.entry_skew_us) == (17.64, 9550.36)
    assert diff.obs_eff_busbw_gbps == pytest.approx(4096 / 17_640)


def _decode_rows(norm_shape=(1, 2048), other_shape=None):
    cases = [
        ("Embedding", ((8192, 2048), (1,))),
        ("PadV3", ((2048,),)),
        ("MaskedFill", ((2048,),)),
        ("Index", ((2048,),)),
        ("hcom_allGather_097_112_2", ((8192, 2048),)),
        ("GatherV2", ((8192, 2048), (1,))),
        ("RmsNorm", (norm_shape,)),
    ]
    if other_shape is not None:
        cases.append(("AddRmsNormBias", (other_shape,)))
    cases += [("FusedInferAttentionScoreV2", ((1, 2048),)), ("SwiGlu", ((1, 2048),))]
    return tuple(
        _row(name, index * 1000, 500, input_shapes=shapes, step=ObservedTraceStep("decode-0", "decode"))
        for index, (name, shapes) in enumerate(cases)
    )


def test_steady_decode_uses_backbone_entry_after_vocab_padding():
    rows = _decode_rows()
    selection = select_steady_decode_step(_bundle(*rows), expected_layers=1)
    assert selection.status == "selected"
    assert selection.observed_query_tokens == 1
    assert selection.observed_batch_size == 1


def test_query_norm_uses_dim_zero_and_rejects_conflicting_entry_anchors():
    assert extract_observed_body_rows(_decode_rows(norm_shape=(3, 32, 128))) == 3
    rows = _decode_rows(norm_shape=(3, 32, 128), other_shape=(4, 2048))
    with pytest.raises(AmbiguousObservedBatchGeometry) as ambiguity:
        extract_observed_body_rows(rows)
    assert ambiguity.value.body_rows == (3, 4)
    selection = select_steady_decode_step(_bundle(*rows), expected_layers=1)
    assert (selection.status, selection.reason) == ("unavailable", "ambiguous_observed_batch_geometry")


def test_embedding_fallback_requires_no_vocab_padding_pattern():
    embed = _row("Embedding", input_shapes=((8192, 2048), (3, 2)))
    assert extract_observed_body_rows((embed,)) == 6
    assert extract_observed_body_rows((embed, _row("PadV3"))) is None
    explicit = replace(embed, step=ObservedTraceStep("s", "decode", 4))
    assert extract_observed_body_rows((explicit,)) == 4


def test_unrelated_allgather_preserves_embedding_fallback():
    embed = _row("Embedding", input_shapes=((8192, 2048), (2,)))
    gather = _row("hcom_allGather", 1000, collective_kind="allgather", input_shapes=((2, 2048),))
    mixer = _row("FusedInferAttentionScoreV2", 3000)
    assert extract_observed_body_rows((embed, gather, mixer)) == 2
    assert extract_observed_body_rows((embed, replace(gather, input_shapes=None), mixer)) == 2
    assert extract_observed_body_rows((embed, replace(gather, input_shapes=((4, 2048),)), mixer)) is None
    assert extract_observed_body_rows((embed, replace(gather, output_shapes="4,2048"), mixer)) is None


def test_unexpanded_allgather_and_unrelated_gatherv2_preserve_embedding_rows():
    embed = _row("Embedding", input_shapes=((8192, 2048), (2,)))
    gather = _row("AllGather", 1000, input_shapes=((2, 2048),), output_shapes="2,2048")
    unrelated = _row("GatherV2", 2000, input_shapes=((4, 64), (1,)))
    assert extract_observed_body_rows((embed, gather, unrelated)) == 2


def test_gatherv2_after_embedding_allgather_requires_expanded_source_rows():
    embed = _row("Embedding", input_shapes=((8192, 2048), (2,)))
    gather = _row("hcom_allGather", 1000, collective_kind="allgather", input_shapes=((2, 2048),))
    for shapes in (None, ((2, 2048), (1,)), ((8192,), (1,))):
        unrelated = _row("GatherV2", 2000, input_shapes=shapes)
        assert extract_observed_body_rows((embed, gather, unrelated)) == 2

    vocab_slice = _row("GatherV2", 2000, input_shapes=((8192, 2048), (1,)))
    assert extract_observed_body_rows((embed, gather, vocab_slice)) is None
    unrelated_width = replace(vocab_slice, input_shapes=((4, 64), (1,)))
    assert extract_observed_body_rows((embed, gather, unrelated_width)) == 2
    unexpanded = replace(gather, output_shapes="2,2048")
    assert extract_observed_body_rows((embed, unexpanded, vocab_slice)) == 2
    expanded = replace(gather, output_shapes="8192,2048")
    assert extract_observed_body_rows((embed, expanded, vocab_slice)) is None
    pad = _row("PadV3", input_shapes=((2048,),))
    assert extract_observed_body_rows((embed, pad, expanded, vocab_slice)) is None


def test_all_histories_certification_with_and_without_tied_scores():
    p = _pred()
    rows = (_row(duration=10), _row(start=10, duration=11))
    tied = _align((p,), rows)
    assert not tied.inconsistent
    assert tied.pairs == {0: 0}
    assert tied.certifications == {0: "ambiguous_alternative"}
    assert _align((p,), rows[:1]).certifications == {0: "anchor_certified"}
    stronger = _align((p,), (rows[0], replace(rows[1], name="aclnnRmsNorm")))
    assert stronger.pairs == {0: 1}
    assert stronger.certifications == {0: "diagnostic_best_fit"}
    fuzzy = replace(rows[1], name="AddRmsNorm", kernel_type="AddRmsNorm", family="norm")
    assert _align((p,), (rows[0], fuzzy)).certifications == {0: "diagnostic_best_fit"}
    two_pred = _align((p, replace(p, occurrence_key=(0, 0, 0, "second"))), rows[:1])
    assert set(two_pred.certifications.values()) == {"ambiguous_alternative", "unmatched"}


@pytest.mark.parametrize("anchor", ({"parent_edge_id": "parent"}, {"correlation_id": "correlation"}, {"task_id": 12, **_LANE}))
def test_explicit_anchor_certifies_the_bound_occurrence(anchor):
    result = _align((_pred(**anchor),), (_row(), _row(start=1000, **anchor)))
    assert result.pairs == {0: 1}
    assert result.certifications == {0: "anchor_certified"}
    report = reconcile_four_layer(
        _plan(_pred(**anchor)), _bundle(_row(), _row(start=1000, **anchor)), scope="model",
        step_selection=ObservedStepSelection("selected", row_indices=(0, 1)),
    )
    assert report.layer1_ops[0].alignment_certification == "anchor_certified"
    assert report.layer1_ops[0].match_status == "matched"


def test_conflicting_hard_evidence_is_reported_and_retains_qwen4exp_sync():
    pred = (_pred(parent_edge_id="first", **_LANE), _pred(1, start=1000, parent_edge_id="second", **_LANE))
    rows = (_row(parent_edge_id="second", **_LANE), _row(start=1000, parent_edge_id="first", **_LANE))
    outcome = _align(pred, rows)
    assert outcome.inconsistent and outcome.pairs == {} and outcome.admissible_count == 0
    assert set(outcome.certifications.values()) == {"inconsistent_capture_evidence"}
    sync = Qwen4ExpSyncEvidence(True, True, 128, "7", "event", True, 0, 0)
    report = reconcile_four_layer(
        _plan(*pred, duration=2000), _bundle(*rows, qwen4_exp_sync=sync), scope="model",
        step_selection=ObservedStepSelection("selected", row_indices=(0, 1)),
    )
    assert report.alignment_inconsistent
    assert report.qwen4_exp_sync == sync
    assert [op.match_status for op in report.layer1_ops] == ["missing_in_silicon"] * 2 + ["extra_in_silicon"] * 2
    assert {op.alignment_certification for op in report.layer1_ops} == {"inconsistent_capture_evidence"}
    assert report.overall_step_ape_pct is None
    assert not report.accuracy_gate.passed


def test_anchor_collision_and_incompatible_target():
    pred = (_pred(parent_edge_id="same"), _pred(1, parent_edge_id="same"))
    assert _align(pred, (_row(parent_edge_id="same"),)).inconsistent
    assert _align(pred[:1], (_row("Add", parent_edge_id="same"),)).inconsistent
    pred_with_shape = replace(pred[0], inputs=(ExpectedTensorLayout((2, 2048), (2, 2048), "ND", "bf16"),))
    assert _align((pred_with_shape,), (_row(parent_edge_id="same", input_shapes=((1, 2048),)),)).inconsistent


@pytest.mark.parametrize("anchor", ({}, {"task_id": 0}, {"parent_edge_id": "first"}))
def test_fifo_certification_considers_smaller_maximal_histories(anchor):
    predicted = (_pred(**_LANE, **anchor), _pred(1, start=1000, **_LANE))
    observed = (_row(**_LANE, **anchor), _row(start=1000, **_LANE))
    outcome = _align(predicted, observed)
    assert not outcome.inconsistent
    assert outcome.pairs == {0: 0, 1: 1}
    certification = "anchor_certified" if anchor else "diagnostic_best_fit"
    assert outcome.certifications == dict.fromkeys(range(2), certification)


@pytest.mark.parametrize("hccl_order", (False, True))
def test_crossing_edge_blocks_certification_without_sharing_an_endpoint(hccl_order):
    if hccl_order:
        kinds = ("allreduce", "allgather", "allreduce")
        predicted = tuple(
            _pred(i, symbol, family="collective", start=i * 1000, hccl_group_name="503", **_LANE)
            for i, symbol in enumerate(("HcclAllReduce", "HcclAllGather", "HcclAllReduce"))
        )
        observed = tuple(
            _row(f"hcom_{kind}", i * 1000, family="collective", collective_kind=kind,
                 hccl_group_name="503", hccl_op_seq=i, **_LANE)
            for i, kind in enumerate(kinds)
        )
    else:
        predicted = (_pred(**_LANE), _pred(1, "aclnnRelu", family="activation", start=1000, **_LANE),
                     _pred(2, start=2000, **_LANE))
        observed = (_row(**_LANE), _row("Relu", 1000, **_LANE), _row(start=2000, **_LANE))
    outcome = _align(predicted, observed)
    assert not outcome.inconsistent
    assert outcome.pairs == {0: 0, 1: 1, 2: 2}
    assert outcome.certifications == dict.fromkeys(range(3), "diagnostic_best_fit")


def test_static_task_conflict_rejects_candidate_and_cannot_be_overridden_by_parent():
    pred = _pred(task_id=7, **_LANE)
    row = _row(task_id=8, **_LANE)
    for anchor in ("", "parent"):
        outcome = _align((replace(pred, parent_edge_id=anchor),), (replace(row, parent_edge_id=anchor),))
        assert outcome.inconsistent and outcome.pairs == {}
        assert outcome.certifications == {0: "inconsistent_capture_evidence"}

    unknown = replace(row, start_ns=1000, task_id=-1)
    assert _align((pred,), (row, unknown)).pairs == {0: 1}
    assert _align((replace(pred, task_id=-1), replace(pred, occurrence_key=(0, 0, 0, "1"))), (row,)).pairs == {0: 0}
    assert not _align((pred,), (_row("Relu", task_id=8, **_LANE),)).inconsistent
    wrapped = replace(row, hccl_wrapper_capture_binding=("graph", 7, 7))
    assert _align((pred,), (wrapped,)).certifications == {0: "anchor_certified"}


@pytest.mark.parametrize(("operation", "kind"), (("Dispatch", "mc2_dispatch"), ("Combine", "mc2_combine")))
def test_mc2_v2_v3_matches_only_core_leading_geometry(tmp_path, operation, kind):
    path = tmp_path / "kernel_details.csv"
    fields = ["2,2048", "2,8", "8"] + [""] * 9
    path.write_text(
        "Name,Type,Accelerator Core,Start Time(ns),Duration(ns),Input Shapes\n"
        f'MoeDistribute{operation}V3,MoeDistribute{operation}V3,AI_VECTOR_CORE,0,1000,"{";".join(fields)}"\n'
    )
    row, = read_kernel_details(path, rank_csvs=())
    inputs = tuple(ExpectedTensorLayout(shape, shape, "ND", dtype) for shape, dtype in (
        ((2, 2048), "bf16"), ((2, 8), "int32"),
    ))
    pred = _pred(symbol=f"aclnnMoeDistribute{operation}V2", family="moe_transport", inputs=inputs)
    assert row.input_shapes is not None and len(row.input_shapes) == 12
    assert row.collective_kind == kind
    assert _align((pred,), (row,)).pairs == {0: 0}
    assert compare_op(pred, row, "body", _HW).abi_diff == ()
    wrong = replace(row, input_shapes=((1, 2048), *row.input_shapes[1:]))
    assert _align((pred,), (wrong,)).pairs == {}


def test_hccl_sequence_orders_within_group_only():
    def pred(i, group, **evidence):
        return _pred(i, "HcclAllReduce", family="collective", hccl_group_name=group, start=i * 1000, **evidence)

    def row(i, group, seq):
        return _row("hcom_allReduce", i * 1000, family="collective", collective_kind="allreduce",
                    hccl_group_name=group, hccl_op_seq=seq)

    predicted = (pred(0, "503"), pred(1, "182"), pred(2, "503"))
    observed = (row(0, "503", 391), row(1, "503", 390), row(2, "182", 1))
    outcome = _align(predicted, observed)
    assert outcome.pairs == {0: 1, 1: 2, 2: 0}
    assert outcome.certifications == {0: "diagnostic_best_fit", 1: "anchor_certified", 2: "diagnostic_best_fit"}
    assert _align((pred(0, "503", hccl_op_seq=391),), observed).pairs == {0: 0}


@pytest.mark.parametrize("boundary", ({"stream_id": 8}, {"capture_window_id": "generation-2"}, {"device_id": 1}))
def test_fifo_never_orders_across_stream_capture_or_device(boundary):
    other = {**_LANE, **boundary}
    pred = (_pred(**_LANE), _pred(1, symbol="aclnnAddRmsNorm", start=1000, **other))
    rows = (_row("AddRmsNorm", **other), _row(start=1000, **_LANE))
    assert _align(pred, rows).pairs == {0: 1, 1: 0}


def test_conflicting_fifo_and_hccl_orders_require_a_smaller_maximum():
    predicted = tuple(
        _pred(i, "HcclAllReduce", family="collective", hccl_group_name="503", start=i * 1000, **_LANE)
        for i in range(2)
    )
    observed = tuple(
        _row("hcom_allReduce", i * 1000, family="collective", collective_kind="allreduce",
             hccl_group_name="503", hccl_op_seq=10 - i, **_LANE)
        for i in range(2)
    )
    outcome = _align(predicted, observed)
    assert not outcome.inconsistent
    assert len(outcome.pairs) == 1
    assert set(outcome.certifications.values()) == {"ambiguous_alternative", "unmatched"}


def test_fifo_band_preserves_tied_alternatives_when_a_row_is_skipped():
    predicted = (_pred(**_LANE), _pred(1, "aclnnAddRmsNorm", start=2000, **_LANE))
    observed = (_row(**_LANE), _row(start=1000, **_LANE), _row("AddRmsNorm", 2000, **_LANE))
    outcome = _align(predicted, observed)
    assert len(outcome.pairs) == 2
    assert outcome.certifications == {0: "ambiguous_alternative", 1: "anchor_certified"}
