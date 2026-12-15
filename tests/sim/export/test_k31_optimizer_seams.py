# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Require independent origin replays for BF16 vs INT8 KV-cache alternatives."""
from __future__ import annotations

from collections import defaultdict

import pytest
from _helpers import build_origin_replay_clocks, evaluate_clean_step, with_replay_clocks
from mindie_agent.sim.export.action_plan import build_comparison_plan
from mindie_agent.sim.prediction.runtime.exposed_clocks import AdditiveClocks

pytestmark = [
    pytest.mark.tier0,
    pytest.mark.case_timeout(120),
]


def _assert_additive(clocks: AdditiveClocks) -> None:
    intervals: dict[str, list[tuple[int, int]]] = defaultdict(list)
    assigned: dict[str, int] = defaultdict(int)
    for row in clocks.occurrences:
        assert type(row.exclusive_ns) is type(row.exposed_ns) is int
        assert 0 <= row.exclusive_ns <= row.interval.end_ns - row.interval.start_ns
        assert 0 <= row.exposed_ns <= row.interval.end_ns - row.interval.start_ns
        if row.interval.lane:
            intervals[row.interval.lane].append((row.interval.start_ns, row.interval.end_ns))
            assigned[row.interval.lane] += row.exclusive_ns
    assert sum(row.exposed_ns for row in clocks.occurrences) == clocks.wall_ns
    assert sum(item.duration_ns for item in clocks.exposed_ns_by_category) == clocks.wall_ns
    assert sum(item.duration_ns for item in clocks.exclusive_ns_by_category) == sum(assigned.values())
    assert {item.lane: item.busy_ns for item in clocks.lane_busy_ns} == assigned
    for lane, segments in intervals.items():
        previous_end = clocks.start_ns
        union = 0
        for start, end in sorted(segments):
            union += max(0, end - max(start, previous_end))
            previous_end = max(previous_end, end)
        assert assigned[lane] == union


@pytest.fixture(scope="module")
def bf16_baseline():
    return evaluate_clean_step(
        "qwen3-32b",
        "Ascend910_9382",
        layers=2,
        tp=4,
        quant="bf16",
        kv_cache_dtype="bf16",
        graph_capture="full_decode_only",
        prompt_tokens=4096,
        output_tokens=64,
        concurrency=8,
        enrich=True,
    )


def test_bf16_to_c8_action_is_a_pair_of_independent_origin_replays(bf16_baseline) -> None:
    candidate = evaluate_clean_step(
        "qwen3-32b",
        "Ascend910_9382",
        layers=2,
        tp=4,
        quant="bf16",
        kv_cache_dtype="int8",
        graph_capture="full_decode_only",
        prompt_tokens=4096,
        output_tokens=64,
        concurrency=8,
        enrich=True,
    )
    before = with_replay_clocks(bf16_baseline.bundle, bf16_baseline.compiled)
    after = with_replay_clocks(candidate.bundle, candidate.compiled)
    plan = build_comparison_plan(before, after)
    replay = plan.counterfactual
    assert replay is not None
    assert replay.baseline.receipt_sha256 == bf16_baseline.evaluated_origin.receipt_sha256
    assert replay.candidate.receipt_sha256 == candidate.evaluated_origin.receipt_sha256
    assert replay.baseline.receipt_sha256 != replay.candidate.receipt_sha256
    assert replay.baseline.physical_plan_sha256 != replay.candidate.physical_plan_sha256
    assert replay.baseline.kv_cache_dtypes == ("bf16",)
    assert replay.candidate.kv_cache_dtypes == ("int8",)
    assert replay.candidate.kv_cache_bytes < replay.baseline.kv_cache_bytes
    assert replay.saved_ns == replay.baseline.clocks.wall_ns - replay.candidate.clocks.wall_ns
    assert replay.saved_ns > 0
    assert replay.saved_ns == sum(amount for _, amount in replay.saved_ns_by_category)
    assert plan.waterfall.before_step_ns - plan.waterfall.after_step_ns == replay.saved_ns
    assert plan.waterfall.reconciliation_error_ns == 0
    cache_action, = plan.verified_actions
    assert cache_action.action_id == "kv_cache"
    assert cache_action.replays == replay
    assert cache_action.saved_ns == replay.saved_ns


@pytest.mark.parametrize("sku", ("Ascend910_9362", "Ascend910_9382"))
def test_bf16_to_c8_deployment_gain_conserves_additive_clocks(sku: str) -> None:
    baseline = evaluate_clean_step(
        "qwen3-32b",
        sku,
        layers=2,
        tp=4,
        quant="bf16",
        kv_cache_dtype="bf16",
        graph_capture="full_decode_only",
        prompt_tokens=4096,
        output_tokens=64,
        concurrency=8,
        enrich=True,
    )
    candidate = evaluate_clean_step(
        "qwen3-32b",
        sku,
        layers=2,
        tp=4,
        quant="bf16",
        kv_cache_dtype="int8",
        graph_capture="full_decode_only",
        prompt_tokens=4096,
        output_tokens=64,
        concurrency=8,
        enrich=True,
    )
    before = with_replay_clocks(baseline.bundle, baseline.compiled)
    after = with_replay_clocks(candidate.bundle, candidate.compiled)
    plan = build_comparison_plan(before, after)
    replay = plan.counterfactual
    assert replay is not None
    for side, step in ((replay.baseline, baseline), (replay.candidate, candidate)):
        replayed = build_origin_replay_clocks(step.compiled)
        _assert_additive(replayed.clocks)
        assert side.clocks.wall_ns == replayed.clocks.wall_ns == step.evaluated_origin.summary.step_span_ns
        assert side.receipt_sha256 == step.evaluated_origin.receipt_sha256
    assert replay.baseline.physical_plan_sha256 != replay.candidate.physical_plan_sha256
    assert replay.baseline.receipt_sha256 != replay.candidate.receipt_sha256
    assert replay.saved_ns == sum(saved for _, saved in replay.saved_ns_by_category)
    assert replay.saved_ns > 0
    assert replay.baseline.kv_cache_dtypes == ("bf16",)
    assert replay.candidate.kv_cache_dtypes == ("int8",)
    assert replay.candidate.kv_cache_bytes * 2 == replay.baseline.kv_cache_bytes
