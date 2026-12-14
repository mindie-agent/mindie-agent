# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Require independent origin replays for K3.1 cache alternatives."""


import pytest
from mindie_agent.sim.export.action_plan import build_comparison_plan
from mindie_agent.sim.public.origin import origin_exposed_clocks
from mindie_agent.sim.public.reporting import build_export_bundle
from scripts.dev.kimi_k31_ordered_oracle import _ORACLE
from tests.sim.runtime.test_k31_exposed_clocks import (
    BF16_CASE,
    archive_entries,
    assert_additive,
    evaluate_capture,
)

_GAIN_BASELINE = "V4C-A3-9382-KIMIK31-13L-BF16-SWEEP-RC1-BS1-CTX4K"
_GAIN_CANDIDATE = "V4C-A3-9382-KIMIK31-13L-BF16-KVC8-TP4EP4-DCP4-MSO-FC1-RC1-BSPD1-CTX4K"

pytestmark = [
    pytest.mark.case_timeout(120),
    pytest.mark.skipif(not _ORACLE.is_file(), reason="requires the sealed U133 archive"),
]


@pytest.fixture(scope="module")
def baseline():
    return evaluate_capture(BF16_CASE)


def test_bf16_to_c8_action_is_a_pair_of_independent_origin_replays(baseline):
    case, step = baseline
    candidate_case, candidate_step = evaluate_capture(BF16_CASE, c8_counterfactual=True)
    before = build_export_bundle(case, step_eval=step)
    after = build_export_bundle(candidate_case, step_eval=candidate_step)
    plan = build_comparison_plan(before, after)
    replay = plan.counterfactual
    assert replay is not None
    assert replay.baseline.receipt_sha256 == step.evaluated_origin.receipt_sha256
    assert replay.candidate.receipt_sha256 == candidate_step.evaluated_origin.receipt_sha256
    assert replay.baseline.receipt_sha256 != replay.candidate.receipt_sha256
    assert replay.baseline.physical_plan_sha256 != replay.candidate.physical_plan_sha256
    assert replay.baseline.kv_cache_dtypes == ("bf16",)
    assert replay.candidate.kv_cache_dtypes == ("int8",)
    assert replay.candidate.kv_cache_bytes < replay.baseline.kv_cache_bytes
    assert replay.saved_ns == replay.baseline.clocks.wall_ns - replay.candidate.clocks.wall_ns
    assert replay.saved_ns == sum(amount for _, amount in replay.saved_ns_by_category)
    assert plan.waterfall.before_step_ns - plan.waterfall.after_step_ns == replay.saved_ns
    assert plan.waterfall.reconciliation_error_ns == 0
    cache_action, = plan.verified_actions
    assert cache_action.action_id == "kv_cache"
    assert cache_action.replays == replay
    assert cache_action.saved_ns == replay.saved_ns


def test_bf16_to_c8_archived_deployment_gain():
    baseline_case, baseline = evaluate_capture(_GAIN_BASELINE)
    candidate_case, candidate = evaluate_capture(_GAIN_CANDIDATE)
    plan = build_comparison_plan(
        build_export_bundle(baseline_case, step_eval=baseline),
        build_export_bundle(candidate_case, step_eval=candidate),
    )
    replay = plan.counterfactual
    assert replay is not None
    for side, step in ((replay.baseline, baseline), (replay.candidate, candidate)):
        clocks = origin_exposed_clocks(step)
        assert_additive(clocks)
        assert side.clocks.wall_ns == clocks.wall_ns == step.evaluated_origin.summary.step_span_ns
        assert side.receipt_sha256 == step.evaluated_origin.receipt_sha256
    assert replay.baseline.physical_plan_sha256 != replay.candidate.physical_plan_sha256
    assert replay.baseline.receipt_sha256 != replay.candidate.receipt_sha256
    assert replay.saved_ns == sum(saved for _, saved in replay.saved_ns_by_category)
    assert replay.baseline.kv_cache_dtypes == ("bf16",)
    assert replay.candidate.kv_cache_dtypes == ("int8",)

    entries = archive_entries()
    before_observed = entries[_GAIN_BASELINE]["receipt_timing"]["obs_fwd_ms"]
    after_observed = entries[_GAIN_CANDIDATE]["receipt_timing"]["obs_fwd_ms"]
    observed_saved_ms = before_observed - after_observed
    predicted_saved_ms = replay.saved_ns / 1_000_000
    assert observed_saved_ms > 0
    relative_error = abs(predicted_saved_ms - observed_saved_ms) / observed_saved_ms
    assert relative_error <= 0.02, (
        f"replay {predicted_saved_ms:.6f} ms, silicon {observed_saved_ms:.6f} ms, "
        f"relative gain error {relative_error:.4%}"
    )
