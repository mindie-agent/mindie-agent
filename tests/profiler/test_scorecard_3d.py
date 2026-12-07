# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Contract and numerical parity tests for calibration scorecards."""

import ast
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent.contracts.reconciliation import (
    RECONCILIATION_REPORT_SCHEMA_V3,
    Layer1OpDiff,
    Layer4HostBubbleDiff,
    ReconciliationReport,
    ScorecardFamilyRow,
)
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.profiler.compare import scorecard_3d as scorecard


def test_scorecard_import_isolation():
    source_path = Path(scorecard.__file__)
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            imports.add(node.module)
    assert "mindie_agent.contracts.reconciliation" in imports
    assert all(
        name == "mindie_agent.contracts.reconciliation" or name.split(".")[0] in sys.stdlib_module_names
        for name in imports
    )


@pytest.mark.parametrize(
    ("bounds", "pipes"),
    [
        ("hbm dram l2 mte2 memory kv_read weight_read", {"aic_mte2", "aiv_mte2", "aiv_mte3"}),
        ("aic cube mac compute mmad", {"aic_mac", "aic_mte1", "aic_fixpipe"}),
        ("fixpipe aic_fixpipe", {"aic_fixpipe"}),
        ("aiv vector vec sfu alu reduce", {"aiv_vec", "aiv_scalar"}),
        ("launch prologue sync barrier floor", {"launch_or_prologue", "low_util_or_sync"}),
        ("link comm hccl aicpu", {"comm_or_aicpu"}),
    ],
)
def test_predicted_bound_vocabulary(bounds, pipes):
    for bound in bounds.split():
        actual = scorecard.map_pred_bound_to_pmu_bucket(f" {bound.upper()}\t")
        assert isinstance(actual, frozenset)
        assert actual == pipes


def test_predicted_bound_unknown_and_empty():
    assert scorecard.map_pred_bound_to_pmu_bucket(" Host_DMA ") == frozenset({"host_dma"})
    assert scorecard.map_pred_bound_to_pmu_bucket(" \t") == frozenset()


def test_score_samples_numerical_parity():
    sample = scorecard.ScorecardSample
    samples = [
        sample(900, 1000, 1050, 20, 20, "AIC", "aic_mte1"),
        sample(2400, 2000, 2101, 18, 20, "hbm", "aiv_vec"),
        sample(1500, 1000, float("inf"), 22, 20, "aic", "no_pmu"),
        sample(1000, 1000, 1050.01, 17, 20, "vector", ""),
        sample(3500, 5000, float("nan"), 99, 0, None, "aiv_vec"),
        sample(100, 0, 100, 3, 3, "hbm", "aiv_mte2"),
        sample(float("inf"), 100, 200, 3, 3, "hbm", "aiv_mte2"),
        sample(100, float("nan")),
    ]
    expected = ScorecardFamilyRow(
        label="matrix", sample_count=5, total_obs_ms=10.0,
        p50_ape_pct=20.0, p90_ape_pct=30.0,
        weighted_abs_err_pct=25.0, weighted_signed_err_pct=-7.0, plus_minus_cancel_pct=18.0,
        l_star_gt_obs_breaches=2, block_num_exact_pct=25.0, block_num_within10_pct=75.0,
        pipe_bottleneck_match_pct=50.0,
    )
    assert scorecard.score_samples(samples, "matrix") == expected
    assert scorecard.score_samples(samples, "matrix", include_total_obs_ms=False) == replace(
        expected, total_obs_ms=0.0,
    )


def test_score_samples_missing_evidence_and_duration_floor():
    sample = scorecard.ScorecardSample
    assert scorecard.score_samples([sample(float("nan"), 1), sample(1, -1)], "empty") == ScorecardFamilyRow(
        label="empty", sample_count=0,
    )
    assert scorecard.score_samples([sample(-1e-10, 1e-10, pred_block_num=4)], "tiny") == ScorecardFamilyRow(
        label="tiny", sample_count=1, p50_ape_pct=200.0, p90_ape_pct=200.0,
        weighted_abs_err_pct=20.0, weighted_signed_err_pct=-20.0, plus_minus_cancel_pct=0.0,
    )


@pytest.mark.parametrize("field", ["pred_us", "obs_us"])
def test_score_samples_skips_boolean_durations(field):
    sample = replace(scorecard.ScorecardSample(0.5, 0.5), **{field: True})
    assert scorecard.score_samples([sample], "empty") == ScorecardFamilyRow("empty", 0)


@pytest.mark.parametrize("field", ["pred_block_num", "obs_block_num"])
def test_score_samples_skips_boolean_block_numbers(field):
    sample = scorecard.ScorecardSample(0.5, 0.5, pred_block_num=1, obs_block_num=1)
    summary = scorecard.score_samples([replace(sample, **{field: True})], "matrix")
    assert summary.sample_count == 1
    assert summary.block_num_exact_pct is summary.block_num_within10_pct is None


def test_score_samples_skips_boolean_l_star_and_whitespace_bound():
    sample = scorecard.ScorecardSample
    summary = scorecard.score_samples([
        sample(0.5, 0.5, True, pred_bound_type=" \t", obs_dominant_pipe="aic_mac"),
        sample(0.5, 0.5, 1.0, pred_bound_type=" AIC ", obs_dominant_pipe="aic_mac"),
    ], "matrix")
    assert summary.sample_count == 2
    assert summary.l_star_gt_obs_breaches == 1
    assert summary.pipe_bottleneck_match_pct == 100.0


def _report(*ops: Layer1OpDiff) -> ReconciliationReport:
    return ReconciliationReport(
        schema_version=RECONCILIATION_REPORT_SCHEMA_V3,
        receipt_sha256="", physical_plan_sha256="", hardware_env_sha256="", scope="model",
        sku_id="A5", driver_version=None, capture_uri="", capture_sha256="", disjoint_from_fit_lineage=True,
        layer1_ops=ops, layer2_regions=(), layer3_comms=(),
        layer4_host_bubble=Layer4HostBubbleDiff(
            capture_mode=None, pred_step_span_us=0, obs_wall_span_us=0, pred_device_busy_union_us=0,
            obs_device_busy_union_us=0, pred_exposed_host_bubble_us=0, obs_exposed_host_bubble_us=0,
            obs_largest_internal_bubble_us=None, obs_underfeed_bubble_ratio=None, obs_exposed_aicpu_us=None,
            obs_median_wait_time_us=None, pred_eager_over_aclgraph_speedup=None, obs_eager_over_aclgraph_speedup=None,
            suspected_driver_wait_bias=False, pred_host_dispatch_work_us=0, obs_host_dispatch_gap_us=None,
        ),
        overall_step_ape_pct=None, overall_step_signed_bias_pct=None, overall_op_mape_pct=None,
        overall_op_p90_ape_pct=None, regression_flags=(),
    )


def test_score_reconciliation_reports():
    op = Layer1OpDiff(
        occurrence_key=None, semantic_region="", family="matrix", pred_aclnn_symbol="Matmul",
        obs_kernel_name="matmul", obs_kernel_type=None, match_status="matched",
        pred_duration_us=900, obs_duration_us=1000, pred_bound_type="aic", obs_dominant_pipe="aic_mac",
        pred_block_num=16, obs_block_num=16,
    )
    reports = [
        _report(op, replace(op, match_status="missing_in_silicon"), replace(op, pred_duration_us=0)),
        _report(
            replace(op, obs_duration_us=2000, obs_dominant_pipe="no_pmu", obs_block_num=None),
            replace(op, family="", obs_duration_us=4000, obs_dominant_pipe=None, obs_block_num=None),
            replace(op, obs_duration_us=float("inf")),
            replace(op, obs_duration_us=-5),
            replace(op, obs_duration_us=None),
            replace(op, pred_duration_us=True),
            replace(op, obs_duration_us=True),
        ),
    ]
    report = scorecard.score_reconciliation_reports(reports, top_k=None, source_label="capture")
    assert report.schema_version == "mindie-profiler.scorecard-3d/1"
    assert report.source_label == "capture"
    assert report.real_pmu_ops == 1
    assert report.prior_fallback_ops == 0
    unknown, matrix = report.families
    assert (unknown.label, unknown.sample_count, unknown.total_obs_ms) == ("unknown", 1, 4.0)
    assert unknown.block_num_exact_pct is None
    assert unknown.pipe_bottleneck_match_pct is None
    assert (matrix.label, matrix.sample_count, matrix.total_obs_ms) == ("matrix", 2, 3.0)
    assert matrix.block_num_exact_pct == matrix.pipe_bottleneck_match_pct == 100.0
    assert scorecard.score_reconciliation_reports(reports, top_k=1).families == (unknown,)
    assert scorecard.score_reconciliation_reports(reports, top_k=0).real_pmu_ops == 1


@pytest.mark.parametrize("top_k", [-1, True, 1.5, "2"])
def test_scorecard_rejects_invalid_top_k(top_k):
    with pytest.raises(ValueError, match="^top_k_must_be_non_negative_int$"):
        scorecard.score_reconciliation_reports([], top_k=top_k)
    with pytest.raises(ValueError, match="^top_k_must_be_non_negative_int$"):
        scorecard.score_rescore_payload({}, top_k=top_k)


def _payload(sku, *ops):
    return {
        "device_observations": [{"report": None}, {"report": {"sku_id": sku, "layer1_ops": ops}}],
    }


def _matched_op(**fields):
    return {
        "match_status": "matched", "family": "collective", "obs_kernel_name": "hcom_allreduce__7_8_9",
        "pred_duration_us": 900, "obs_duration_us": 1000, "pred_bound_type": "hccl",
        "pred_block_num": 16, **fields,
    }


def test_score_rescore_uses_real_evidence():
    payload = _payload(
        "Ascend950",
        _matched_op(obs_dominant_pipe="comm_or_aicpu", obs_block_num=16),
        _matched_op(obs_dominant_pipe="no_pmu", obs_block_num=14),
        _matched_op(obs_dominant_pipe="aic_mac", family="matrix", obs_duration_us=200),
        _matched_op(obs_dominant_pipe="aic_mac", match_status="extra_in_silicon"),
        _matched_op(obs_dominant_pipe="aic_mac", pred_duration_us=0),
    )
    report = scorecard.score_rescore_payload(payload, top_k=1, source_label="rescore")
    assert report.source_label == "rescore"
    assert (report.real_pmu_ops, report.prior_fallback_ops) == (2, 0)
    row, = report.families
    assert row.label == "collective"
    assert row.sample_count == 2
    assert row.block_num_exact_pct == row.block_num_within10_pct == 50.0
    assert row.pipe_bottleneck_match_pct == 100.0


def test_score_rescore_rejects_boolean_numbers():
    payload = _payload(
        "A5",
        _matched_op(pred_duration_us=True),
        _matched_op(obs_duration_us=True),
        _matched_op(obs_duration_us=0.5, pred_l_star_us=True, pred_block_num=True, obs_block_num=1),
        _matched_op(pred_block_num=1, obs_block_num=True),
    )
    row, = scorecard.score_rescore_payload(payload).families
    assert row.sample_count == 2
    assert row.l_star_gt_obs_breaches == 0
    assert row.block_num_exact_pct is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [("  +.5e2\t", 50.0), ("32.", 32.0), (32, 32.0), (-0.25, -0.25)],
)
def test_number_accepts_finite_numbers_and_decimal_text(value, expected):
    parsed = scorecard._number(value)
    assert type(parsed) is float and parsed == expected


@pytest.mark.parametrize(
    "value", [None, True, "", " \t", "NaN", "-inf", "bad", "1e999", float("nan"), float("inf")],
)
def test_number_rejects_missing_malformed_and_nonfinite_values(value):
    assert scorecard._number(value) is None


@pytest.mark.parametrize("value", [32, 32.0, "32", " 32.0 ", "3.2e1"])
def test_block_num_accepts_integral_values(value):
    parsed = scorecard._block_num(value)
    assert type(parsed) is int and parsed == 32


@pytest.mark.parametrize(
    "value", [None, True, 3.7, "3.7", "", "NaN", "inf", float("nan"), float("inf")],
)
def test_block_num_rejects_fractional_and_invalid_values(value):
    assert scorecard._block_num(value) is None


def _write_l1_priors(tmp_path, rows):
    l1_dir = tmp_path / "l1_by_family"
    l1_dir.mkdir()
    (l1_dir / "collective.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8",
    )


@pytest.mark.parametrize(
    ("sku_id", "bucket"),
    [
        ("Ascend950", "A5"), ("A5-standard", "A5"),
        ("Ascend9362", "A3"), ("Ascend9382", "A3"), ("A3-standard", "A3"),
        ("Ascend910B", "A2"), ("A2-standard", "A2"), ("unclassified", "OTHER"),
    ],
)
def test_score_rescore_uses_modal_prior_for_missing_pipe(tmp_path, sku_id, bucket):
    base = {"sku": bucket, "nm": "hcom_allreduce"}
    _write_l1_priors(tmp_path, [
        {**base, "obs_dominant_pipe": "comm_or_aicpu", "bn": 32, "n_obs": 7},
        {**base, "obs_dominant_pipe": "aic_mac", "bn": 16, "n_obs": 6},
        {**base, "obs_dominant_pipe": "comm_or_aicpu", "bn": 16, "n_obs": 5},
        {**base, "obs_dominant_pipe": "aic_mac", "bn": 32},
        {**base, "obs_dominant_pipe": "aic_mac", "bn": 32},
        {**base, "obs_dominant_pipe": "aic_mac", "bn": 32},
        {**base, "sku": "A3" if bucket == "A2" else "A2", "obs_dominant_pipe": "aiv_vec", "bn": 4, "n_obs": 50},
    ])
    payload = _payload(
        sku_id,
        _matched_op(obs_kernel_name="hcom_allreduce___7_8_9"),
        _matched_op(obs_dominant_pipe="", obs_block_num=14),
        _matched_op(obs_dominant_pipe="no_pmu"),
        _matched_op(obs_dominant_pipe="aic_mac"),
        _matched_op(obs_kernel_name="hcom_other_1_2_3"),
    )
    without_prior = scorecard.score_rescore_payload(payload)
    assert (without_prior.real_pmu_ops, without_prior.prior_fallback_ops) == (1, 0)
    assert without_prior.families[0].pipe_bottleneck_match_pct == 0.0
    assert without_prior.families[0].block_num_exact_pct == 0.0
    with_prior = scorecard.score_rescore_payload(payload, truth_dir=tmp_path)
    assert (with_prior.real_pmu_ops, with_prior.prior_fallback_ops) == (1, 3)
    assert with_prior.families[0].pipe_bottleneck_match_pct == 66.7
    assert with_prior.families[0].block_num_exact_pct == 50.0


def test_score_rescore_defaults_missing_prior_weight_and_can_use_block_num_without_pmu(tmp_path):
    base = {"sku": "Ascend950", "nm": "hcom_allreduce"}
    _write_l1_priors(tmp_path, [
        {**base, "obs_dominant_pipe": "comm_or_aicpu", "bn": 32, "n_obs": 1},
        {**base, "obs_dominant_pipe": "no_pmu", "bn": 16},
        {**base, "obs_dominant_pipe": "no_pmu", "bn": 16},
    ])
    result = scorecard.score_rescore_payload(_payload("A5", _matched_op()), truth_dir=tmp_path)
    assert (result.real_pmu_ops, result.prior_fallback_ops) == (0, 1)
    row, = result.families
    assert row.pipe_bottleneck_match_pct is None
    assert row.block_num_exact_pct == 100.0


@pytest.mark.parametrize("is_file", [False, True])
def test_score_rescore_requires_l1_directory_when_loading_priors(tmp_path, is_file):
    l1_dir = tmp_path / "l1_by_family"
    if is_file:
        l1_dir.touch()
    with pytest.raises(FileNotFoundError, match="^missing_l1_truth_dir:") as error:
        scorecard.score_rescore_payload(_payload("A5", _matched_op()), truth_dir=tmp_path)
    assert str(error.value) == f"missing_l1_truth_dir:{l1_dir}"


def test_score_rescore_skips_priors_with_no_positive_observation_weight(tmp_path):
    base = {"sku": "A5", "nm": "hcom_allreduce", "obs_dominant_pipe": "comm_or_aicpu", "bn": 16}
    _write_l1_priors(tmp_path, [{**base, "n_obs": weight} for weight in (None, 0, -1, True, "NaN")])
    result = scorecard.score_rescore_payload(_payload("A5", _matched_op()), truth_dir=tmp_path)
    row, = result.families
    assert row.pipe_bottleneck_match_pct is row.block_num_exact_pct is None


@pytest.mark.parametrize(
    ("name", "expected"),
    [("hcom_allreduce_", "hcom_allreduce"), ("hcom_allreduce___1_2_3", "hcom_allreduce"),
     ("hcom_", "hcom"), ("matmul__1_2_3", "matmul__1_2_3")],
)
def test_hcom_kernel_key(name, expected):
    assert scorecard._kernel_key(name) == expected


def test_profiler_scorecard_exports_are_lazy():
    script = """
import sys

import mindie_agent.profiler as profiler

module_name = "mindie_agent.profiler.compare.scorecard_3d"
assert module_name not in sys.modules
from mindie_agent.profiler import score_samples

module = sys.modules[module_name]
assert score_samples is module.score_samples
from mindie_agent.profiler import compare

assert set(compare.__all__) <= set(profiler.__all__)
for name in compare.__all__:
    assert getattr(profiler, name) is getattr(compare, name) is getattr(module, name)
assert not any(name == "mindie_agent.sim" or name.startswith("mindie_agent.sim.") for name in sys.modules)
"""
    result = run_owned(ProcessSpec(argv=(sys.executable, "-c", script), deadline=Deadline.from_timeout(10)))
    assert result.exit_code == 0, result.stderr.decode()


def test_score_l1_refuses_frequency_normalization():
    with pytest.raises(ValueError, match="^freq_normalized_disabled_physical_distortion$"):
        scorecard.score_l1_truth([], [], family="matrix", freq_normalized=True)


def test_score_l1_composite_keys_and_unseen_shapes():
    base = {
        "sku": "A5", "nm": "matmul", "ish": "32,128", "idt": "bf16", "ifm": "ND",
        "is_graph": False, "bn": 32, "mbn": 32, "extra_ctx": {"transpose": False, "layout": "ND"},
    }
    obs = {"dur_p50_us": 1000, "obs_dominant_pipe": "aic_mac"}
    truth = [
        {**base, **obs, "split": "calib_train"},
        {**base, **obs, "split": "holdout_val"},
        {**base, **obs, "split": "holdout_val", "ish": "64,128"},
        {**base, **obs, "split": "other_train_split", "ish": "96,128"},
        {**base, **obs, "split": "holdout_val", "ish": "96,128"},
        {**base, **obs, "split": "holdout_val", "op_state": "dynamic"},
        {**base, **obs, "split": "other_train_split", "ish": "192,128"},
    ]
    pred = {**base, "op_state": "static", "pred_l_star_us": 1100, "pred_block_num": 32, "pred_bound_type": "aic"}
    unmatched = {**pred, "ish": "256,128", "pred_duration_us": 1000}
    predictions = [
        {**pred, "split": "holdout_val", "extra_ctx": {"layout": "ND", "transpose": False}, "pred_duration_us": 1200},
        {**pred, "is_graph": True, "pred_duration_us": 900},
        {**pred, "split": "holdout_val", "ish": "64,128", "pred_duration_us": 1400},
        {**pred, "split": "holdout_val", "ish": "96,128", "pred_duration_us": 1300},
        {**pred, "split": "holdout_val", "op_state": "dynamic", "pred_duration_us": 1600},
        {**pred, "ish": "192,128", "pred_duration_us": 1100},
        unmatched,
        unmatched,
    ]
    result = scorecard.score_l1_truth(truth, predictions, family="matrix")
    assert (result.family, result.truth_rows_total, result.matched_truth_rows, result.unmatched_preds) == (
        "matrix", 7, 7, 2,
    )
    assert (result.calib_train.label, result.calib_train.sample_count, result.calib_train.p50_ape_pct) == (
        "calib_train", 2, 10.0,
    )
    assert result.calib_train.l_star_gt_obs_breaches == 2
    assert result.calib_train.block_num_exact_pct == result.calib_train.pipe_bottleneck_match_pct == 100.0
    assert (result.holdout_val.label, result.holdout_val.sample_count, result.holdout_val.p50_ape_pct) == (
        "holdout_val", 5, 30.0,
    )
    strict = result.holdout_unseen_shape_strict
    assert (strict.label, strict.sample_count, strict.p50_ape_pct) == ("holdout_unseen_shape_strict", 2, 40.0)
    assert strict.total_obs_ms == 0.0


@pytest.mark.parametrize(
    ("pred_duration", "obs_duration"),
    [(None, 10), ("NaN", 10), (10, None), (10, ""), (10, 0), (10, -1), (10, float("inf"))],
)
def test_l1_counts_only_matches_with_scoreable_durations(pred_duration, obs_duration):
    truth = [{"nm": "valid", "dur_p50_us": 10}, {"nm": "invalid", "dur_p50_us": obs_duration}]
    predictions = [{"nm": "valid", "pred_duration_us": 10}, {"nm": "invalid", "pred_duration_us": pred_duration}]
    result = scorecard.score_l1_truth(truth, predictions, family="matrix")
    assert result.truth_rows_total == 2
    assert result.matched_truth_rows == result.calib_train.sample_count == 1
    assert result.unmatched_preds == 0


def test_l1_skips_joined_rows_without_duration_fields():
    truth = [{"nm": "missing_prediction", "dur_p50_us": 10}, {"nm": "missing_observation"}]
    predictions = [{"nm": "missing_prediction"}, {"nm": "missing_observation", "pred_duration_us": 10}]
    result = scorecard.score_l1_truth(truth, predictions, family="matrix")
    assert result.matched_truth_rows == result.calib_train.sample_count == 0


def test_l1_key_fields_and_defaults():
    row = {
        "sku": "A5", "nm": "matmul", "ish": "32,128", "idt": "bf16", "ifm": "ND", "op_state": "dynamic",
        "is_graph": True, "bn": 32, "mbn": 16, "extra_ctx": {"b": 2, "a": 1}, "split": "holdout_val",
    }
    assert scorecard._l1_composite_key(row) == (
        "A5", "matmul", "32,128", "bf16", "ND", "dynamic", True, 32, 16, '{"a": 1, "b": 2}', "holdout_val",
    )
    assert scorecard._l1_composite_key({}) == ("", "", "", "", "", "static", None, None, None, "", "")
    assert scorecard._l1_composite_key({"extra_ctx": None})[-2] == "None"
    assert scorecard._l1_shape_sig(row) == ("A5", "matmul", "32,128", "bf16", "ND", "dynamic")
    assert scorecard._l1_shape_sig({"ish": 32}) == ("", "", "32", "", "", "static")


def test_summarize_l2_filters_and_selects_diverse_samples():
    base = {
        "subgraph_kind": "attention", "layer_type": "decoder", "sku": "Ascend950-A5", "mode": "decode_only_graph_capture",
        "model_key": "DeepSeek-B", "quant": "bf16", "kv_dtype": "bf16", "split": "calib_train", "reps": 10,
        "n_kernels": 5, "n_streams": 3, "n_comm": 1, "wall_span_us": 100, "busy_union_us": 90, "busy_ratio": 0.9,
        "compute_busy_us": 80, "comm_busy_us": 20, "overlap_saved_us": 10, "max_gap_us": 4, "freq_mhz": 1650,
        "bundle": "primary", "op_seq": ["matmul", "allreduce"],
    }
    prefill = {**base, "model_key": "DeepSeek-A", "bundle": "prefill", "layer_type": "prefill", "split": "holdout_val"}
    del prefill["compute_busy_us"]
    rows = [
        base,
        prefill,
        {**base, "model_key": "DeepSeek-A", "bundle": "decoder"},
        {**base, "reps": 12, "model_key": "DeepSeek-C", "bundle": "highest_reps"},
        {**base, "reps": 11, "model_key": "DeepSeek-C", "bundle": "duplicate", "mode": "eager"},
        {**base, "reps": 100, "bundle": "other_sku", "sku": "A2"},
        {**base, "reps": 100, "bundle": "other_kind", "subgraph_kind": "moe"},
        {**base, "reps": 100, "bundle": "other_model", "model_key": "Qwen"},
    ]
    filters = {"kind": "attention", "sku": "950-a5", "model": "SEEK"}
    result = scorecard.summarize_l2_subgraphs(rows, **filters)
    assert (result.total_records, result.filtered_records) == (8, 5)
    assert result.by_subgraph_kind == (("attention", 7), ("moe", 1))
    assert result.by_layer_type == (("decoder", 7), ("prefill", 1))
    assert result.by_sku == (("Ascend950-A5", 7), ("A2", 1))
    assert result.by_split == (("calib_train", 7), ("holdout_val", 1))
    assert [sample.bundle for sample in result.samples] == ["highest_reps", "decoder", "prefill", "primary"]
    assert result.samples[-2].compute_busy_us == 90.0
    assert result.samples[-1] == scorecard.L2SubgraphSample(
        "attention", "decoder", "Ascend950-A5", "decode_only_graph_capture", "DeepSeek-B", "bf16", "bf16", "calib_train",
        10, 5, 3, 1, 100.0, 90.0, 0.9, 80.0, 20.0, 10.0, 4.0, 1650.0, "primary", ("matmul", "allreduce"),
    )
    limited = scorecard.summarize_l2_subgraphs(rows, sample_limit=2, **filters)
    assert limited.samples == result.samples[:2]
    assert scorecard.summarize_l2_subgraphs(rows, kind="moe", sample_limit=0).samples == ()
    assert scorecard.summarize_l2_subgraphs(rows, kind="ATTENTION").filtered_records == 0


@pytest.mark.parametrize("sample_limit", [-1, True, 1.5, None, "2"])
def test_l2_rejects_invalid_sample_limit(sample_limit):
    with pytest.raises(ValueError, match="^sample_limit_must_be_non_negative_int$"):
        scorecard.summarize_l2_subgraphs([], sample_limit=sample_limit)


def test_l2_handles_sparse_rows_in_filters_and_grouping():
    sparse = {"reps": 2, "bundle": "sparse"}
    explicit_nulls = {"sku": None, "subgraph_kind": None, "model_key": None, "layer_type": None}
    complete = {"sku": "A5", "subgraph_kind": "attention", "model_key": "Model", "layer_type": "decode"}
    rows = [sparse, explicit_nulls, complete]
    for filters in ({"kind": "attention"}, {"sku": "A5"}, {"model": "model"}):
        assert scorecard.summarize_l2_subgraphs(rows, **filters).filtered_records == 1
    summary = scorecard.summarize_l2_subgraphs(rows)
    assert summary.filtered_records == 3
    assert summary.by_subgraph_kind == (("", 2), ("attention", 1))
    assert summary.by_layer_type == (("", 2), ("decode", 1))
    assert summary.by_sku == (("", 2), ("A5", 1))
    assert [sample.bundle for sample in summary.samples] == ["sparse", ""]


@pytest.mark.parametrize(("compute_busy", "expected"), [(None, 90.0), (0.0, 0.0)])
def test_l2_falls_back_to_busy_union_for_null_compute_busy(compute_busy, expected):
    result = scorecard.summarize_l2_subgraphs([{"busy_union_us": 90, "compute_busy_us": compute_busy}])
    sample, = result.samples
    assert sample.busy_union_us == 90.0
    assert sample.compute_busy_us == expected


def test_summarize_l3_groups_and_per_sku_medians():
    piecewise = ["decode_only_graph_capture", "piecewise"]
    eager = ["decode_only_graph_capture", "eager"]
    rows = [
        {
            "mode_group": "Model-A/A5/first", "sku": "A3", "modes": piecewise, "tokens_exact_match": True,
            "pw_minus_full_step_wall_us": 10, "pw_minus_full_host_bubble_us": -2,
            "pw_minus_full_comm_skew_us": 8, "pw_minus_full_overhead_per_layer_us": 5,
            "pw_minus_full_bubble_per_layer_us": 500, "pw_over_full_compute_busy_ratio": 0.5,
            "pw_over_full_npu_busy_ratio": 5,
            "eager_minus_full_step_wall_us": 80, "eager_minus_full_host_bubble_us": 12,
            "eager_minus_full_overhead_per_kernel_us": 3, "eager_over_full_compute_busy_ratio": 1,
        },
        {
            "mode_group": "Model-B/A5/second", "modes": piecewise, "tokens_exact_match": True,
            "pw_minus_full_step_wall_us": 30, "pw_minus_full_host_bubble_us": 10,
            "pw_minus_full_bubble_per_layer_us": 15, "pw_over_full_npu_busy_ratio": 0.75,
        },
        {
            "mode_group": "unspecified", "sku": "A2", "modes": piecewise, "tokens_exact_match": False,
            "pw_minus_full_step_wall_us": 90, "pw_minus_full_host_bubble_us": -20,
            "pw_minus_full_comm_skew_us": 6, "pw_minus_full_overhead_per_layer_us": 2,
            "pw_over_full_compute_busy_ratio": 0.5,
        },
        {
            "mode_group": "Model-A/A3/first", "modes": eager, "mode_combo": "ignored", "tokens_exact_match": False,
            "eager_minus_full_step_wall_us": 40, "eager_minus_full_host_bubble_us": 20,
            "eager_minus_full_comm_skew_us": -6, "eager_minus_full_overhead_per_kernel_us": 3,
            "eager_minus_full_bubble_per_kernel_us": 300, "eager_over_full_compute_busy_ratio": 0.75,
            "eager_over_full_npu_busy_ratio": 7.5,
        },
        {
            "sku": "A3", "mode_combo": "decode_only_graph_capture+eager", "tokens_exact_match": False,
            "eager_minus_full_step_wall_us": 60, "eager_minus_full_host_bubble_us": 0,
            "eager_minus_full_bubble_per_kernel_us": 7, "eager_over_full_npu_busy_ratio": 0.5,
        },
        {"modes": ["eager", 1], "tokens_exact_match": False, "eager_minus_full_step_wall_us": 100},
    ]
    result = scorecard.summarize_l3_mode_pairs(rows)
    assert result.total_groups == 6
    assert result.by_mode_combo == (
        ("decode_only_graph_capture+piecewise", 3), ("decode_only_graph_capture+eager", 2), ("eager+1", 1),
    )
    assert result.tokens_exact_match_counts == ((False, 4), (True, 2))
    assert result.piecewise_vs_full == (
        scorecard.L3ModeComparisonRow("A2", "piecewise_vs_full", 1, 90, -20, 6, 2, 0.5),
        scorecard.L3ModeComparisonRow("A5", "piecewise_vs_full", 2, 20, 4, 4, 10, 0.625),
    )
    assert result.eager_vs_full == (
        scorecard.L3ModeComparisonRow("A3", "eager_vs_full", 2, 50, 10, -3, 5, 0.625),
        scorecard.L3ModeComparisonRow("A5", "eager_vs_full", 1, 80, 12, 0, 3, 1),
    )
    assert scorecard.summarize_l3_mode_pairs([]) == scorecard.L3ModePairSummary(0, (), (), (), ())


@pytest.mark.parametrize(
    ("mode", "unit", "comparison"), [("pw", "layer", "piecewise_vs_full"), ("eager", "kernel", "eager_vs_full")],
)
def test_l3_filters_invalid_gap_and_falls_back_for_null_metrics_and_empty_sku(mode, unit, comparison):
    delta = f"{mode}_minus_full"
    gap_key = f"{delta}_host_bubble_us"
    base = {"mode_group": "model//capture", "sku": "A5"}
    rows = [
        {**base, gap_key: gap} for gap in (None, "NaN", "", "bad")
    ] + [
        {
            **base, gap_key: "0", f"{delta}_step_wall_us": None, f"{delta}_comm_skew_us": "bad",
            f"{delta}_overhead_per_{unit}_us": None, f"{delta}_bubble_per_{unit}_us": "8",
            f"{mode}_over_full_compute_busy_ratio": None, f"{mode}_over_full_npu_busy_ratio": "0.5",
        },
        {
            **base, gap_key: 2, f"{delta}_overhead_per_{unit}_us": 0, f"{delta}_bubble_per_{unit}_us": 80,
            f"{mode}_over_full_compute_busy_ratio": 0, f"{mode}_over_full_npu_busy_ratio": 5,
        },
    ]
    summary = scorecard.summarize_l3_mode_pairs(rows)
    assert summary.total_groups == 6
    assert getattr(summary, comparison) == (scorecard.L3ModeComparisonRow("A5", comparison, 2, 0, 1, 0, 4, 0.25),)


def test_format_scorecard_table_keeps_alignment_and_missing_pmu():
    report = scorecard.score_rescore_payload(_payload(
        "A5", _matched_op(obs_dominant_pipe="comm_or_aicpu", pred_l_star_us=1100),
        _matched_op(family="matrix", obs_duration_us=500),
    ))
    table = scorecard.format_scorecard_table(report)
    assert table.isascii()
    header, collective, matrix = table.splitlines()
    assert header.split() == ["family", "obs_ms", "n", "P50%", "w_abs%", "w_sgn%", "cancel%", "L*>Obs", "7pipe%"]
    assert collective.split() == ["collective", "1.0", "1", "10.00", "10.00", "-10.00", "0.00", "1", "100.0"]
    assert matrix.split() == ["matrix", "0.5", "1", "80.00", "80.00", "+80.00", "0.00", "0", "-"]
    assert len(header) == len(collective) == len(matrix)
