# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Reconcile whole-step integer clocks against real U133 workloads."""

from collections import defaultdict
from dataclasses import replace
from functools import lru_cache

import pytest
from _support.clean_step import clean_origin_exposed_clocks as origin_exposed_clocks
from _support.clean_step import compose_clean_case as compose_case
from _support.clean_step import evaluate_clean_step as evaluate_step
from mindie_agent.sim.hub.spine import (
    CanonicalOriginSpine,
    _iteration_step_request,
    project_origin_step,
)
from mindie_agent.sim.ir.origin_receipt import CohortIterationPlan
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.runtime.exposed_clocks import (
    AdditiveClocks,
    ClockInterval,
    ExposedClocks,
)
from mindie_agent.sim.schema.step import OriginStepEvaluation
from mindie_agent.sim.schema.workload import IterationPlan, RequestView
from scripts.dev.kimi_k31_ordered_oracle import (
    _ORACLE,
    _positive_input,
    _stack,
    bind_capture_runtime,
    load_oracle,
)

BF16_CASE = "V4C-EXP-A3-KIMIK31-13L-BF16-FC1-DP1TP4EP4-RC1-BSPD1-CTX4K"
C8_CASE = "V4C-EXP-A3-KIMIK31-13L-BF16-C8KV-MSO-FC1-SHDP-DP1TP4EP4-RC1-BSPD1-CTX4K"
MXFP_CASE = "V4-A5-KIMIK31-13L-W4A8MXFP-RC1__ts_clean"
DSPARK_CASE = "V4B-A5-KIMIK31-13L-W4A8MXFP-RECOVERSSM-DSPARK-MRV2-RC1__ts_clean"
_A5_DCP_CASE = "V4B-A5-KIMIK31-13L-W4A8MXFP-KVC8-DCP2-NIGHTLY__BSPD1_ctx4k"
_A3_PREVIEW_CASE = "V4C-A3-9382-KIMIK31-13L-BF16-DSPARK-PREVIEW-TP4EP4-FC1-RC1-BSPD1-CTX128K"
_A3_DP_MSO_CASE = "V4C-A3-9382-KIMIK31-13L-BF16-KVC8-DP2TP2-SHDP-MSO-FC1-RC1-BSPD4-CTX4K"

pytestmark = pytest.mark.skipif(not _ORACLE.is_file(), reason="requires the sealed U133 archive")


@lru_cache(maxsize=1)
def archive_entries():
    return {entry["case_id"]: entry for entry in load_oracle(_ORACLE)}


@lru_cache(maxsize=4)
def evaluate_capture(case_id, *, c8_counterfactual=False, context_offset=0, runner_replay=False):
    entry = archive_entries()[case_id]
    meta = entry["capture_meta"]
    options, request = _positive_input(entry, meta, {})
    if c8_counterfactual:
        c8_entry = archive_entries()[C8_CASE]
        c8_options, _ = _positive_input(c8_entry, c8_entry["capture_meta"], {})
        options.update({name: c8_options[name] for name in ("kv_cache_dtype", "indexer_kv_dtype")})
    if runner_replay:
        options["recover_ssm"] = False
    pin = _stack(entry, meta)
    case = bind_capture_runtime(compose_case(entry["model_key"], entry["hw_sku"], options=options), meta, pin)
    if runner_replay:
        case = replace(
            case,
            runtime=replace(
                case.runtime,
                stack_context=replace(case.runtime.stack_context, model_runner_v2=Slot.of(True)),
            ),
        )
    request = replace(request, context=request.context + context_offset)
    if runner_replay:
        plans = tuple(
            (replica, IterationPlan((RequestView.create(
                f"request:{replica}", request.tokens, request.context, True, "decode",
                draft_proposal_tokens=options["mtp_proposal_tokens"],
                draft_advanced_tokens=2, draft_acceptance_resolved=True,
                state_slot=Slot.of(0), state_generation=context_offset, state_version=context_offset,
            ),), iteration=context_offset))
            for replica in range(options["dp"])
        )
        cohort = CohortIterationPlan("decode", 0, plans, tuple((die.rank, die.rank) for die in case.machine.dies),
                                     state_version=context_offset)
        spine = CanonicalOriginSpine(case)
        request = _iteration_step_request(cohort, request.admission_mode).value
        plan = spine._compile_iteration(cohort, request.admission_mode).value
        step = project_origin_step(
            case, request, None, plan, spine.evaluate(plan, request.scope),
            executable=(), primitive_table=spine.primitive_table.value_or(None),
        )
    else:
        step = evaluate_step(case, request)
    assert isinstance(step, OriginStepEvaluation)
    return case, step


def assert_additive(clocks: AdditiveClocks) -> None:
    intervals = defaultdict(list)
    assigned = defaultdict(int)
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


@pytest.mark.parametrize("case_id", (BF16_CASE, C8_CASE, MXFP_CASE))
@pytest.mark.case_timeout(120)
def test_u133_origin_clocks_conserve_wall_and_every_lane(case_id):
    _, step = evaluate_capture(case_id)
    clocks = origin_exposed_clocks(step)
    assert clocks.wall_ns == step.evaluated_origin.summary.step_span_ns
    assert len([row for row in clocks.occurrences if row.interval.lane]) >= len(step.evaluated_origin.kernels)
    assert_additive(clocks)


@pytest.mark.case_timeout(120)
def test_a5_dcp_prolog_keeps_target_graph_captured():
    _, step = evaluate_capture(_A5_DCP_CASE)
    capture = step.evaluated_origin.step_capture_summary.value
    assert capture.capture_mode == "aclgraph_full"
    assert capture.graph_replay_count == 1
    prologs = [kernel for kernel in step.evaluated_origin.kernels
               if kernel.implementation_id == "ascend_mla_prolog_v4"]
    assert prologs
    assert all(kernel.capture_lineage.value.capture.graph_capturable for kernel in prologs)


@pytest.mark.case_timeout(120)
def test_a3_preview_uses_captured_width_and_recurrent_kda():
    case, step = evaluate_capture(_A3_PREVIEW_CASE)
    assert not case.runtime.recover_ssm
    assert step.evaluated_origin.step_capture_summary.value.capture_bucket.value == 7
    silicon = archive_entries()[_A3_PREVIEW_CASE]["trace"]["occurrences"]
    recurrent = [row for row in step.evaluated_origin.kernels
                 if row.abi_invocation.present and row.abi_invocation.value.symbol == "aclnnRecurrentKda"]
    assert len(recurrent) == sum(row["type"] == "RecurrentKda" for row in silicon) == 10


@pytest.mark.case_timeout(120)
def test_a3_dp_mso_uses_captured_bucket_and_routed_stage_waits():
    _, step = evaluate_capture(_A3_DP_MSO_CASE)
    assert step.evaluated_origin.step_capture_summary.value.capture_bucket.value == 4
    by_id = {kernel.occurrence_key[-1]: kernel for kernel in dict(step.physical_plan.kernels_by_rank)[0]}
    assert "s0.l1.router" in by_id["s0.l1.shared.gate_up"].control_deps
    assert "s0.l1.expert_act" in by_id["s0.l1.shared.situ.gate_slice"].control_deps
    assert "s0.l1.expert_down" in by_id["s0.l1.shared.down"].control_deps
    grouped = by_id["s0.l1.expert_up"].spec.grouped.value
    assert sum(rows > 0 for rows in grouped.group_rows) == 9


def test_nested_intervals_and_equal_endpoints_have_deterministic_owners():
    intervals = (
        ClockInterval("outer", "stream", "compute", 1, 11),
        ClockInterval("inner", "stream", "copy", 3, 8),
        ClockInterval("another", "stream", "copy", 3, 8),
        ClockInterval("off_lane", "other", "copy", 7, 12),
    )
    clocks = ExposedClocks.attribute(intervals, start_ns=0, terminal_ns=13)
    owners = {row.interval.occurrence: (row.exclusive_ns, row.exposed_ns) for row in clocks.occurrences}
    assert owners == {
        "outer": (5, 6), "inner": (0, 0), "another": (5, 0), "off_lane": (5, 5),
        "wall-gap:0": (0, 1), "wall-gap:12": (0, 1),
    }
    assert_additive(clocks)


@pytest.mark.case_timeout(120)
def test_dspark_snapshot_event_precedes_next_submit_and_descriptor_issue():
    _, previous = evaluate_capture(DSPARK_CASE, runner_replay=True)
    _, following = evaluate_capture(DSPARK_CASE, context_offset=1, runner_replay=True)
    arrival = max(kernel.start_ns for kernel in previous.evaluated_origin.kernels if kernel.family == "acceptance")
    result = origin_exposed_clocks(following, previous=previous, host_arrival_ns=arrival)
    wait = result.wait
    assert wait.host_arrival_ns < wait.producer_end_ns < wait.event_ready_ns
    assert wait.event_ready_ns <= wait.host_submit_ns <= wait.device_issue_ns
    assert next(item.duration_ns for item in result.clocks.exposed_ns_by_category
                if item.category == "cross_step_wait") == wait.event_ready_ns - wait.host_arrival_ns
    assert_additive(result.clocks)
