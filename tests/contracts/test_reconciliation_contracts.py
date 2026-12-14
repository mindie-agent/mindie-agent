# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Contract tests for the shared prediction and capture vocabulary."""

import ast
import sys
from dataclasses import FrozenInstanceError, fields, replace
from math import inf, nan, nextafter, sqrt
from pathlib import Path
from typing import Literal, get_args

import pytest
from mindie_agent import contracts
from mindie_agent.contracts import reconciliation as recon
from mindie_agent.contracts.capture_evidence import CaptureEvidence

pytestmark = pytest.mark.tier0


@pytest.fixture(scope="module")
def source_tree() -> ast.Module:
    return ast.parse(Path(recon.__file__).read_text(encoding="utf-8"))


def test_imports_are_stdlib_or_approved_sibling_contracts(source_tree: ast.Module) -> None:
    sibling_modules: set[str] = set()
    for node in ast.walk(source_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in sys.stdlib_module_names, alias.name
        elif isinstance(node, ast.ImportFrom):
            assert node.module is not None
            if node.level:
                assert node.level == 1
                sibling_modules.add(node.module)
            else:
                assert node.module.split(".")[0] in sys.stdlib_module_names, node.module
    assert sibling_modules == {"abi_signatures", "cann_op_taxonomy", "capture_evidence", "ir.hardware", "ir.types"}


def test_public_contracts_are_reexported(source_tree: ast.Module) -> None:
    names = set()
    for node in source_tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            names.add(node.name)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, ast.Assign):
            names.update(target.id for target in node.targets if isinstance(target, ast.Name))

    for name in names:
        if not name.startswith("_"):
            assert contracts.__all__.count(name) == 1, name
            assert getattr(contracts, name) is getattr(recon, name)


@pytest.fixture
def expected_kernel() -> recon.ExpectedKernelSpec:
    return recon.ExpectedKernelSpec(
        occurrence_key=(0, 0, 0, "matmul"),
        aclnn_symbol="aclnnMatmul",
        family="matrix",
        core_type="AIC",
        start_us=2.125,
        duration_us=4.875,
        l_star_us=3.0,
        start_ns=2100,
        end_ns=7000,
        duration_ns=4900,
        mfu=0.6,
        mbu=0.5,
        bound_type="aic",
        pred_block_num=20,
        pred_mix_block_num=40,
    )


@pytest.mark.parametrize(
    "schema", [recon.RECONCILIATION_REPORT_SCHEMA_V2, recon.RECONCILIATION_REPORT_SCHEMA_V3]
)
def test_core_records_are_frozen_and_slotted(
    expected_kernel: recon.ExpectedKernelSpec,
    schema: Literal[
        "mindie-sim.reconciliation-report/2", "mindie-profiler.reconciliation-report/3"
    ],
    tmp_path: Path,
) -> None:
    hardware = recon.ExpectedHardwareProfile("Ascend910B4", "a" * 64)
    plan = recon.ExpectedStepPlan(
        "b" * 64,
        "c" * 64,
        "model",
        0,
        hardware,
        recon.ExpectedStepSummary(6.0),
        (expected_kernel,),
        (),
    )
    clocks = (recon.ClockIntervalSample(0, 1500.0), recon.ClockIntervalSample(2000, 1400.0))
    dvfs = recon.DvfsEstimate("timestamped", 1500.0, 1450.0, clocks, "trace")
    kernel = recon.ObservedKernelRecord("matmul", "MatMul", "AIC", 100, 5.0)
    step = recon.ObservedStepSelection("selected", selected_step_index=2)
    evidence = CaptureEvidence(tmp_path, capture_id="decode")
    event = recon.ObservedNonKernelRecord(
        "event_wait", "wait", "decode", 0, 0, 1, 2, 3, "edge", 0, 100
    )
    capture = recon.ObservedStepBundle(
        "file:///capture",
        "d" * 64,
        "model",
        0,
        "eager",
        (kernel,),
        recon.ObservedStepAccounting(6.0, 5.0, 5.0, 0.0, 1.0),
        clock_samples=clocks,
        non_kernel_records=(event,),
        step_selection=step,
        capture_evidence=evidence,
    )
    op = recon.Layer1OpDiff(
        expected_kernel.occurrence_key,
        "matmul",
        "matrix",
        expected_kernel.aclnn_symbol,
        kernel.name,
        kernel.kernel_type,
        "matched",
        pred_block_num=expected_kernel.pred_block_num,
        pred_mix_block_num=expected_kernel.pred_mix_block_num,
    )
    host = recon.Layer4HostBubbleDiff(
        capture_mode=capture.capture_mode,
        pred_step_span_us=6.0,
        obs_wall_span_us=6.0,
        pred_device_busy_union_us=4.0,
        obs_device_busy_union_us=5.0,
        pred_exposed_host_bubble_us=2.0,
        obs_exposed_host_bubble_us=1.0,
        obs_largest_internal_bubble_us=None,
        obs_underfeed_bubble_ratio=None,
        obs_exposed_aicpu_us=None,
        obs_median_wait_time_us=None,
        pred_eager_over_aclgraph_speedup=None,
        obs_eager_over_aclgraph_speedup=None,
        suspected_driver_wait_bias=False,
        pred_host_dispatch_work_us=4.0,
        obs_host_dispatch_gap_us=3.0,
    )
    scorecard = recon.Scorecard3DReport(
        families=(recon.ScorecardFamilyRow("matrix", 1),), real_pmu_ops=1
    )
    report = recon.ReconciliationReport(
        schema_version=schema,
        receipt_sha256=plan.receipt_sha256,
        physical_plan_sha256=plan.physical_plan_sha256,
        hardware_env_sha256=hardware.hardware_env_sha256,
        scope=plan.scope,
        sku_id=hardware.sku_id,
        driver_version=None,
        capture_uri=capture.capture_uri,
        capture_sha256=capture.capture_sha256,
        disjoint_from_fit_lineage=True,
        layer1_ops=(op,),
        layer2_regions=(),
        layer3_comms=(),
        layer4_host_bubble=host,
        overall_step_ape_pct=0.0,
        overall_step_signed_bias_pct=0.0,
        overall_op_mape_pct=None,
        overall_op_p90_ape_pct=None,
        regression_flags=(),
        dvfs=dvfs,
        non_kernel_records=capture.non_kernel_records,
        decode_step_selection=capture.step_selection,
        scorecard_3d=scorecard,
    )

    for record in (plan, expected_kernel, capture, scorecard, report, dvfs):
        assert not hasattr(record, "__dict__")
        first_field = fields(record)[0].name
        with pytest.raises(FrozenInstanceError):
            setattr(record, first_field, getattr(record, first_field))

    assert capture.capture_evidence is evidence
    assert report.decode_step_selection is step
    assert report.non_kernel_records == (event,)
    assert report.dvfs is dvfs
    assert report.layer1_ops[0].pred_block_num == 20
    assert report.layer1_ops[0].pred_mix_block_num == 40
    assert report.scorecard_3d is scorecard
    assert scorecard.schema_version == recon.SCORECARD_3D_SCHEMA_V1
    assert (host.pred_host_service_us, host.obs_host_service_us) == (2.0, 1.0)


@pytest.mark.parametrize("start_ns", [-1, False, 1.5, nan])
def test_clock_sample_rejects_invalid_start(start_ns: int) -> None:
    with pytest.raises(ValueError, match="start_ns"):
        recon.ClockIntervalSample(start_ns, 1500.0)


@pytest.mark.parametrize("mhz", [-1.0, 0.0, nan, inf, True])
def test_clock_sample_rejects_invalid_frequency(mhz: float) -> None:
    with pytest.raises(ValueError, match="mhz"):
        recon.ClockIntervalSample(0, mhz)


@pytest.mark.parametrize("starts_ns", [(), (1,), (0, 10, 5), (0, 10, 10)])
def test_dvfs_requires_zero_origin_and_strictly_increasing_intervals(
    starts_ns: tuple[int, ...],
) -> None:
    intervals = tuple(recon.ClockIntervalSample(start, 1500.0) for start in starts_ns)
    with pytest.raises(ValueError, match="invalid_dvfs_intervals"):
        recon.DvfsEstimate("timestamped", 1500.0, 1500.0, intervals, "trace")


@pytest.mark.parametrize(
    "nominal_mhz, calibration_mhz", [(0.0, 1500.0), (1500.0, -1.0), (nan, 1500.0), (1500.0, inf)]
)
def test_dvfs_rejects_invalid_reference_frequencies(
    nominal_mhz: float, calibration_mhz: float
) -> None:
    with pytest.raises(ValueError, match="invalid_dvfs_intervals"):
        recon.DvfsEstimate(
            "timestamped",
            nominal_mhz,
            calibration_mhz,
            (recon.ClockIntervalSample(0, 1500.0),),
            "trace",
        )


@pytest.mark.parametrize("ratio", [-0.1, 1.1, nan, inf, -inf])
def test_expected_kernel_rejects_invalid_clock_sensitive_ratio(
    expected_kernel: recon.ExpectedKernelSpec,
    ratio: float,
) -> None:
    with pytest.raises(ValueError, match="clock_sensitive_ratio"):
        replace(expected_kernel, clock_sensitive_ratio=ratio)


def test_expected_kernel_accepts_clock_sensitive_ratio_bounds(
    expected_kernel: recon.ExpectedKernelSpec,
) -> None:
    assert expected_kernel.clock_sensitive_ratio == 0.0
    assert replace(expected_kernel, clock_sensitive_ratio=1.0).clock_sensitive_ratio == 1.0


@pytest.mark.parametrize("field", ["aic_count", "aiv_count"])
@pytest.mark.parametrize("count", [-1, True])
def test_hardware_rejects_invalid_core_counts(field: str, count: int) -> None:
    with pytest.raises(ValueError, match="core counts"):
        recon.ExpectedHardwareProfile("Ascend910B4", "a" * 64, **{field: count})


@pytest.mark.parametrize(
    "field, value",
    [
        ("nominal_clock_mhz", -1.0),
        ("calibration_clock_mhz", nan),
        ("observed_clock_mhz", 0.0),
        ("observed_clock_mhz", inf),
        ("hbm_read_gbps", -1.0),
        ("hbm_write_gbps", nan),
        ("hbm_write_gbps", 0.0),
        ("hbm_rw_alpha", nan),
        ("hbm_rw_alpha", 2.1),
        ("link_bw_gbps_by_tier", (("d2d_intra_node", 0.0),)),
        ("link_bw_gbps_by_tier", (("d2d_intra_node", inf),)),
    ],
)
def test_hardware_rejects_invalid_clocks_and_bandwidths(
    field: str,
    value: float | tuple[tuple[str, float], ...],
) -> None:
    with pytest.raises(ValueError, match="clock|bandwidth|hbm_rw_alpha"):
        recon.ExpectedHardwareProfile("Ascend910B4", "a" * 64, **{field: value})


def test_expected_interval_precedence(expected_kernel: recon.ExpectedKernelSpec) -> None:
    assert expected_kernel.interval_ns == (2100, 7000)
    legacy = replace(expected_kernel, end_ns=2100, duration_ns=4800)
    assert legacy.interval_ns == (2125, 6925)
    assert replace(legacy, end_ns=0, duration_ns=0).interval_ns == (2125, 7000)


def test_observed_interval_precedence() -> None:
    row = recon.ObservedKernelRecord("matmul", "MatMul", "AIC", 2125, 4.875, duration_ns=4800)
    assert row.interval_ns == (2125, 6925)
    assert replace(row, duration_ns=None).interval_ns == (2125, 7000)
    assert replace(row, duration_ns=0).interval_ns == (2125, 2125)


@pytest.mark.parametrize(
    "mode, expected",
    [
        ("aclgraph_full", "aclgraph_full_decode"),
        ("aclgraph_full_decode", "aclgraph_full_decode"),
        ("aclgraph_piecewise", "aclgraph_piecewise"),
        ("eager", "eager"),
        (None, None),
    ],
)
def test_execution_slice_mapping(
    mode: recon.ReconciliationCaptureMode | None,
    expected: recon.ReconciliationExecutionSlice | None,
) -> None:
    assert recon.execution_slice_for_capture_mode(mode) == expected
    assert recon.EXECUTION_SLICE_LABELS.keys() == set(get_args(recon.ReconciliationExecutionSlice))


def test_shared_kernel_vocabularies() -> None:
    assert frozenset(get_args(recon.ObservedKernelFamily)) == recon.OBSERVED_KERNEL_FAMILIES
    assert recon.PMU_PIPES == (
        ("aic_mac", "mac_ratio", "aic"),
        ("aic_mte1", "mte1_ratio", "aic"),
        ("aic_mte2", "mte2_ratio", "hbm"),
        ("aic_fixpipe", "fixpipe_ratio", "fixpipe"),
        ("aiv_vec", "vec_ratio", "aiv"),
        ("aiv_mte2", "mte2_ratio", "hbm"),
        ("aiv_mte3", "mte3_ratio", "hbm"),
        ("aiv_scalar", "scalar_ratio", "aiv"),
    )


@pytest.mark.parametrize("name", ("IndexAdd", "IndexPut", "IndexAddV2", "IndexPutV2", "aclnnIndexPutImpl_IndexPutV2_IndexPutV2"))
def test_index_update_kernel_signatures_are_elementwise(name: str) -> None:
    assert recon.classify_observed_kernel_signature(name, "") == ("elementwise", None)


def test_law5_band_c_micro_op_cutoff() -> None:
    policy = recon.Law5TolerancePolicy("C")
    assert (policy.median_ape_pct, policy.p90_ape_pct) == (12.0, 18.0)
    assert policy.absolute_tolerance_us(19.999) == 1.5
    assert policy.absolute_tolerance_us(20.0) == 0.0

    with pytest.raises(ValueError, match="unknown_law5_volatility_band"):
        recon.Law5TolerancePolicy("D")


@pytest.mark.parametrize("observed_us", [0.0, -1.0, nan, inf])
def test_law5_rejects_invalid_durations(observed_us: float) -> None:
    with pytest.raises(ValueError, match="law5_observed_duration_must_be_finite_and_positive"):
        recon.Law5TolerancePolicy("C").absolute_tolerance_us(observed_us)


def test_effective_ape_with_zero_observed_duration() -> None:
    policy = recon.Law5TolerancePolicy("B")
    assert recon.effective_ape_pct(0.0, 0.0, policy) == (0.0, 0.0)
    with pytest.raises(ValueError, match="^law5_duration_invalid$"):
        recon.effective_ape_pct(1.0, 0.0, policy)


def test_five_bucket_parity_requires_each_bucket_once() -> None:
    shares = tuple((bucket, 20.0) for bucket in recon.LAW5_BUCKETS)
    parity = recon.FiveBucketShareParity(shares, shares, "pass")

    with pytest.raises(ValueError, match="law5_expected_five_distinct_buckets"):
        replace(parity, predicted_share_pct=shares[:-1])
    with pytest.raises(ValueError, match="law5_expected_five_distinct_buckets"):
        replace(parity, observed_share_pct=shares[:-1] + shares[:1])


@pytest.mark.parametrize("share", [-1.0, 101.0, nan, inf])
def test_five_bucket_parity_rejects_invalid_shares(share: float) -> None:
    shares = tuple((bucket, 20.0) for bucket in recon.LAW5_BUCKETS)
    with pytest.raises(ValueError, match="law5_invalid_bucket_share"):
        recon.FiveBucketShareParity(shares, (("cube", share), *shares[1:]), "fail")


def test_law5_counterfactual_and_benchmark_invariants() -> None:
    delta = recon.CounterfactualDeltaVerdict("capture-pair", -10.0, -9.0, "pass")
    benchmark = recon.Law5BenchmarkVerdict(
        "decode",
        "model",
        recon.Law5TolerancePolicy("B"),
        1,
        5.0,
        5.0,
        "pass",
        counterfactual_deltas=(delta,),
    )

    with pytest.raises(ValueError, match="law5_counterfactual_deltas_must_be_finite"):
        replace(delta, observed_delta_us=nan)
    with pytest.raises(ValueError, match="law5_sample_count_must_be_non_negative_int"):
        replace(benchmark, sample_count=True)
    with pytest.raises(ValueError, match="law5_ape_must_be_finite_and_non_negative"):
        replace(benchmark, mape_pct=-1.0)
    with pytest.raises(ValueError, match="unknown_law5_verdict_status"):
        replace(benchmark, status="unknown")


def test_law5_nested_verdicts_reject_unknown_status() -> None:
    shares = tuple((bucket, 20.0) for bucket in recon.LAW5_BUCKETS)
    ordering = (("direct",), ("relayed",))
    for verdict in (
        recon.FiveBucketShareParity(shares, shares, "pass"),
        recon.CounterfactualDeltaVerdict("capture-pair", -10.0, -9.0, "pass"),
        recon.TopologyRankVerdict(ordering, ordering, "pass"),
    ):
        with pytest.raises(ValueError, match="^unknown_law5_verdict_status:unknown$"):
            replace(verdict, status="unknown")


@pytest.mark.parametrize("tau", [-1.01, 1.01, nan, inf, True, "0"])
def test_law5_topology_rejects_invalid_kendall_tau(tau: float) -> None:
    with pytest.raises(ValueError, match="^law5_kendall_tau_out_of_range$"):
        recon.TopologyRankVerdict((("direct",),), (("direct",),), "fail", tau)


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"tier": "unknown"}, "unknown_accuracy_tier:unknown"),
        ({"threshold_pct": 6}, "accuracy_gate_threshold_does_not_match_tier"),
        ({"threshold_pct": True}, "accuracy_gate_threshold_does_not_match_tier"),
        ({"passed": 1}, "accuracy_gate_passed_must_be_bool"),
        ({"status": "unknown"}, "unknown_accuracy_gate_status:unknown"),
        ({"status": "unmeasurable", "measured_mape_pct": None, "passed": True},
         "unmeasurable_accuracy_gate_requires_no_mape_and_failed_status"),
        ({"status": "unmeasurable"}, "unmeasurable_accuracy_gate_requires_no_mape_and_failed_status"),
    ],
)
def test_accuracy_gate_rejects_invalid_configuration(overrides: dict[str, object], error: str) -> None:
    gate = recon.AccuracyGateSummary("tier1_single_op_2pct", 2, 1.0)
    with pytest.raises(ValueError, match=f"^{error}$"):
        replace(gate, **overrides)


@pytest.mark.parametrize("mape", [None, -1.0, nan, inf, True, "1.5"])
def test_measured_accuracy_gate_requires_nonnegative_finite_mape(mape: float | None) -> None:
    with pytest.raises(ValueError, match="^measured_accuracy_gate_requires_finite_non_negative_mape$"):
        recon.AccuracyGateSummary("tier1_single_op_2pct", 2, mape)


@pytest.mark.parametrize("tau", [-1.01, 1.01, nan, inf, False, "0"])
def test_accuracy_gate_rejects_invalid_kendall_tau(tau: float) -> None:
    with pytest.raises(ValueError, match="^accuracy_gate_kendall_tau_out_of_range$"):
        recon.AccuracyGateSummary("tier3_blind_ood_12pct", 12, None, tau, status="unmeasurable")


def test_accuracy_gate_accepts_valid_measurement_and_unmeasurable_status() -> None:
    gate = recon.AccuracyGateSummary("tier2_in_domain_step_6pct", 6, 0.0, -1.0, passed=True)
    assert gate.passed
    gate = recon.AccuracyGateSummary("tier3_blind_ood_12pct", 12, None, 1.0, status="unmeasurable")
    assert gate.measured_mape_pct is None and not gate.passed


def test_law5_thresholds_match_the_accuracy_tiers() -> None:
    assert recon.ACCURACY_TIER_THRESHOLDS == {
        "tier1_single_op_2pct": 2,
        "tier2_in_domain_step_6pct": 6,
        "tier3_blind_ood_12pct": 12,
    }
    assert recon.MIN_KENDALL_TAU_B == 0.80


def test_law5_limit_is_inclusive_and_allows_rounding_at_the_cutoff() -> None:
    assert recon.within_law5_limit(1.0, 2.0)
    assert recon.within_law5_limit(2.0, 2.0)
    assert recon.within_law5_limit(nextafter(2.0, inf), 2.0)
    assert not recon.within_law5_limit(2.000001, 2.0)
    assert not recon.within_law5_limit(nextafter(0.0, inf), 0.0)


@pytest.mark.parametrize(
    ("predicted", "observed", "expected"),
    [
        ((), (), None),
        ((1,), (2,), None),
        ((1, 1), (1, 2), None),
        ((1, 2), (1, 1), None),
        ((1, 2), (2, 1), -1.0),
        ((1, 1, 2), (1, 2, 3), 2 / sqrt(6)),
        ((1, 2, 3), (1, 1, 2), 2 / sqrt(6)),
        ((2, 1, 3, 1), (3, 1, 2, 1), 0.6),
        ((1, 1, 2, 3), (1, 2, 2, 3), 0.8),
        ((1, 2, 3, 4), (2, 4, 1, 3), 0.0),
    ],
)
def test_kendall_tau_b_handles_exact_ties_and_undefined_rankings(predicted, observed, expected) -> None:
    assert recon.kendall_tau_b(predicted, observed) == expected


def test_kendall_tau_b_ranks_a_large_cohort_with_ties() -> None:
    predicted = tuple(rank for rank in range(10_000) for _ in range(2))
    assert recon.kendall_tau_b(predicted, predicted[::-1]) == -1.0


@pytest.mark.parametrize(
    ("predicted", "observed"),
    [((1,), (1, 2)), ((1, 2), (1,)), ((nan,), (1,)), ((1,), (inf,)), ((-inf,), (1,)),
     ((True,), (1,)), ((1,), ("1",))],
)
def test_kendall_tau_b_rejects_invalid_rankings(predicted, observed) -> None:
    with pytest.raises(ValueError, match="^law5_invalid_ranking_cohort$"):
        recon.kendall_tau_b(predicted, observed)


@pytest.mark.parametrize(
    ("tier", "threshold"),
    [("tier1_single_op_2pct", 2), ("tier2_in_domain_step_6pct", 6), ("tier3_blind_ood_12pct", 12)],
)
def test_grade_law5_summary_grades_mape_at_each_tier_and_tau_at_the_cutoff(tier, threshold) -> None:
    ranking = ((1, 2), (2, 1), (3, 3), (4, 4), (5, 5))
    mape = nextafter(threshold, inf)
    assert recon.grade_law5_summary(tier, mape, ranking=ranking) == recon.AccuracyGateSummary(
        tier, threshold, mape, 0.8, passed=True,
    )
    assert not recon.grade_law5_summary(tier, threshold + 0.1, ranking=ranking).passed


def test_grade_law5_summary_respects_rank_requirements_and_missing_mape() -> None:
    tier1 = "tier1_single_op_2pct"
    tier3 = "tier3_blind_ood_12pct"
    reversed_ranking = ((1, 2), (2, 1))
    assert recon.grade_law5_summary(tier1, 1.0).passed
    assert recon.grade_law5_summary(tier1, 1.0, ranking=reversed_ranking).passed
    assert not recon.grade_law5_summary(tier1, 1.0, ranking=reversed_ranking, require_ranking=True).passed
    assert not recon.grade_law5_summary(tier3, 1.0, ranking=reversed_ranking).passed
    assert not recon.grade_law5_summary(tier3, 1.0, ranking=((1, 1),)).passed
    assert recon.grade_law5_summary(tier3, None, ranking=reversed_ranking) == recon.AccuracyGateSummary(
        tier3, 12, None, -1.0, status="unmeasurable",
    )
    with pytest.raises(ValueError, match="^law5_invalid_ranking_cohort$"):
        recon.grade_law5_summary(tier3, None, ranking=((1, nan),))


def test_dvfs_rejects_unknown_mode() -> None:
    clocks = (recon.ClockIntervalSample(0, 1500.0),)
    with pytest.raises(ValueError, match="^unknown_dvfs_mode:unknown$"):
        recon.DvfsEstimate("unknown", 1500.0, 1450.0, clocks, "trace")


@pytest.mark.parametrize("field", ["sample_count", "l_star_gt_obs_breaches"])
@pytest.mark.parametrize("value", [-1, 1.0, True])
def test_scorecard_family_requires_nonnegative_integer_counts(field: str, value: object) -> None:
    with pytest.raises(ValueError, match=f"^{field}_must_be_non_negative_int$"):
        replace(recon.ScorecardFamilyRow("matrix", 1), **{field: value})


@pytest.mark.parametrize(
    "field", ["total_obs_ms", "p50_ape_pct", "p90_ape_pct", "weighted_abs_err_pct", "plus_minus_cancel_pct"],
)
@pytest.mark.parametrize("value", [-1.0, nan, inf, False, "0"])
def test_scorecard_family_requires_nonnegative_finite_metrics(field: str, value: object) -> None:
    with pytest.raises(ValueError, match=f"^{field}_must_be_finite_and_non_negative$"):
        replace(recon.ScorecardFamilyRow("matrix", 1), **{field: value})


@pytest.mark.parametrize("value", [nan, inf, True, "0"])
def test_scorecard_family_requires_finite_signed_error(value: float) -> None:
    with pytest.raises(ValueError, match="^weighted_signed_err_pct_must_be_finite$"):
        recon.ScorecardFamilyRow("matrix", 1, weighted_signed_err_pct=value)


@pytest.mark.parametrize("field", ["block_num_exact_pct", "block_num_within10_pct", "pipe_bottleneck_match_pct"])
@pytest.mark.parametrize("value", [-0.01, 100.01, nan, inf, True, "50"])
def test_scorecard_family_requires_percentages_in_range(field: str, value: object) -> None:
    with pytest.raises(ValueError, match=f"^{field}_must_be_finite_and_between_0_and_100$"):
        replace(recon.ScorecardFamilyRow("matrix", 1), **{field: value})


def test_scorecard_report_rejects_unknown_schema() -> None:
    with pytest.raises(ValueError, match="^unknown_scorecard_3d_schema_version:unknown$"):
        recon.Scorecard3DReport(schema_version="unknown")


@pytest.mark.parametrize("field", ["real_pmu_ops", "prior_fallback_ops"])
@pytest.mark.parametrize("value", [-1, 1.0, False])
def test_scorecard_report_requires_nonnegative_integer_counts(field: str, value: object) -> None:
    with pytest.raises(ValueError, match=f"^{field}_must_be_non_negative_int$"):
        replace(recon.Scorecard3DReport(), **{field: value})


def test_waterfall_passes_without_flags() -> None:
    waterfall = recon.ReconciliationWaterfall(1, 2, 3, 4, 5, 6, 7, 8, 0, 0, ())
    assert waterfall.passed
    assert not replace(waterfall, flags=("WATERFALL_CONSERVATION_BREACH",)).passed
