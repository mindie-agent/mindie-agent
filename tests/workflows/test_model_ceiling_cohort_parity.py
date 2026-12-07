# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Full-depth cohort replay parity on catalog decoder architectures."""

from dataclasses import replace

import pytest
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.hub import evaluator
from mindie_agent.sim.hub import spine as origin
from mindie_agent.sim.hub.roofline import dram_service
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.origin_receipt import CohortIterationPlan
from mindie_agent.sim.prediction.execution.layer_runs import discover_layer_cohorts
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.schema.report import US_PER_MS
from mindie_agent.sim.schema.step import NS_PER_MS, StepRequest
from mindie_agent.sim.schema.workload import IterationPlan, RequestView
from mindie_agent.sim.sweep.workload_eval import StratifiedWorkloadEvaluator

CATALOG_DEPTHS = (
    ("qwen3-8b", 36),
    ("qwen3-32b", 64),
    ("qwen3-30b-a3b", 48),
    ("qwen3.5-27b", 64),
    ("deepseek-v3.2", 61),
    ("kimi-k3.1", 93),
    ("qwen3.8-flash-next", 48),
)


def _literal_span(spine, physical):
    kernels = tuple(kernel for _, group in physical.kernels_by_rank for kernel in group)
    replay = spine._submit_independent(physical, kernels, primitive_table=spine._replay_primitive_table(physical))
    try:
        return max(map(evaluator.event_time, replay.completion.values()))
    finally:
        replay.engine.close()


def _check_literal_receipt(spine, physical):
    kernels = tuple(kernel for _, group in physical.kernels_by_rank for kernel in group)
    replay = spine._submit_independent(physical, kernels, primitive_table=spine._replay_primitive_table(physical))
    try:
        literal_span = max(map(evaluator.event_time, replay.completion.values()))
        literal_work = {}
        for key, (_, _, source) in replay.events.items():
            stats = replay.traffic.get(key)
            service = stats.settle(source)[1] if stats is not None else dram_service(source)
            work = source.total_work
            literal_work[replay.occurrences[key].occurrence_key] = (
                service.read_bytes, service.write_bytes, service.l2_hit_bytes,
                work.aic_flops, work.aiv_ops_by_dtype, work.hccl_bytes,
            )
    finally:
        replay.engine.close()
    receipt = spine.evaluate(physical, reuse_periodic_lowering=True)
    assert receipt.summary.step_span_us == pytest.approx(literal_span * US_PER_MS, abs=0.001)
    assert {
        row.occurrence_key: (
            row.hbm_read_bytes, row.hbm_write_bytes, row.l2_hit_bytes,
            row.issued_work.value.aic_flops, row.issued_work.value.aiv_ops_by_dtype,
            row.issued_work.value.hccl_bytes,
        ) for row in receipt.kernels
    } == literal_work
    return literal_span


# Include the full 93-layer literal timeline twice per phase.
@pytest.mark.case_timeout(120)
@pytest.mark.parametrize(("model", "layers"), CATALOG_DEPTHS, ids=[name for name, _ in CATALOG_DEPTHS])
@pytest.mark.parametrize("phase", ("decode", "prefill"))
def test_full_depth_step_and_workload_spans_match_literal_replay(model, layers, phase):
    case = compose_case(
        model, "Ascend950DT_9582", tp=1, dp=1, ep=1, pp=1, parallel="fixed",
        prompt_tokens=128, output_tokens=32, max_num_seqs=1,
    )
    spine = CanonicalOriginSpine(parse_case(case))
    assert spine.case.model.layers == layers
    tokens, context = (1, 128) if phase == "decode" else (128, 0)
    step = StepRequest(phase, tokens=tokens, context=context, scope="model")
    environment = spine.resolve_environment(step)
    invocation = spine.resolve_invocation(step, environment=environment)
    physical = spine.compile_physical_plan(invocation.program, invocation)
    literal_step = _check_literal_receipt(spine, physical)
    assert max(spine._measure_step_spans(step).value.values()) == pytest.approx(literal_step, rel=1e-9)
    assert spine.measure_step_span_ms(step) == round(literal_step * NS_PER_MS) / NS_PER_MS

    views = (RequestView.create("request", tokens, context, True, phase, prompt_tokens=128),)
    cohort = CohortIterationPlan("screen", 0, ((0, IterationPlan(views)),), ((0, 0),))
    serving_plan = spine._compile_iteration(cohort).value
    literal_iteration = _check_literal_receipt(spine, serving_plan)
    assert max(spine._measure_iteration_spans(cohort).value.values()) == pytest.approx(
        literal_iteration, rel=1e-9, abs=1e-12,
    )
    assert StratifiedWorkloadEvaluator(spine.case, spine=spine).measure(((0, views),)) == pytest.approx(
        literal_iteration, rel=1e-9, abs=1e-12,
    )


@pytest.mark.parametrize("mixed", (False, True))
def test_uniform_decode_rows_have_identical_attention_work_and_timing(mixed):
    case = compose_case(
        "qwen3-8b", "Ascend950DT_9582", layers=4, prompt_tokens=256, output_tokens=32,
        max_num_seqs=100,
    )
    spine = CanonicalOriginSpine(parse_case(case))
    workload_evaluator = StratifiedWorkloadEvaluator(spine.case, spine=spine)
    (_, shared), = workload_evaluator.uniform_decode_views((0,), 99, 256, 0)
    assert all(view is shared[0] for view in shared)
    literal = tuple(replace(view, request_id=f"decode:0:{index}") for index, view in enumerate(shared))
    suffix = (RequestView.create("prefill:0:0", 128, 0, True, "prefill"),) if mixed else ()

    def replay(views):
        cohort = CohortIterationPlan("screen", 0, ((0, IterationPlan(views + suffix)),), ((0, 0),))
        physical = spine._compile_iteration(cohort).value
        kernels = tuple(kernel for _, group in physical.kernels_by_rank for kernel in group)
        replay = spine._submit_independent(physical, kernels, primitive_table=spine._replay_primitive_table(physical))
        try:
            return max(map(evaluator.event_time, replay.completion.values())), tuple(
                source.total_work for _, _, source in replay.events.values() if source.family == "attention"
            )
        finally:
            replay.engine.close()

    expected_span, expected_work = replay(literal)
    assert expected_work
    assert replay(shared) == (expected_span, expected_work)


def test_fold_admission_requires_a_serial_physical_stream_and_projectable_residency():
    case = compose_case("qwen3-8b", "Ascend950DT_9582", layers=4, prompt_tokens=128, output_tokens=32)
    spine = CanonicalOriginSpine(parse_case(case))
    step = StepRequest("prefill", tokens=128, scope="model")
    environment = spine.resolve_environment(step)
    invocation = spine.resolve_invocation(step, environment=environment)
    physical = spine.compile_physical_plan(invocation.program, invocation)
    (_, kernels), = physical.kernels_by_rank
    table = spine._replay_primitive_table(physical)
    lower = origin.PeriodicLeafLowering(spine.lower_kernel, spine.leaf_registry)
    folded = origin._serial_cohort_spans(physical, spine.case, kernels, lower, table)
    assert tuple(folded.value) == (0,)
    # A distinct stream has its own FIFO. The optimized replay must prove the
    # physical cut independently of the catalog's unchanged layer plans.
    split = (*kernels[:2], replace(kernels[2], stream_id=1, data_deps=(), control_deps=()), *kernels[3:])
    assert not origin._serial_cohort_spans(physical, spine.case, split, lower, table).present
    decode = spine.resolve_invocation(StepRequest("decode", context=128, scope="model"))
    live = spine.compile_physical_plan(decode.program, decode)
    (_, live_kernels), = live.kernels_by_rank
    assert not origin._serial_cohort_spans(live, spine.case, live_kernels, lower, table).present


def test_serial_tensor_parallel_probe_matches_full_depth_without_a_fold_witness():
    case = compose_case(
        "qwen3-32b", "Ascend950DT_9582", tp=2, dp=1, ep=1, pp=1, parallel="fixed",
        prompt_tokens=4096, output_tokens=32, max_num_seqs=1,
    )
    spine = CanonicalOriginSpine(parse_case(case))
    step = StepRequest("prefill", tokens=4096, scope="model")
    depths = []

    def measure(sample, times, repeat, structure):
        depths.append(sample.case.model.layers)
        return sample._measure_step_spans(step, times, repeat, structure)

    assert not spine._measure_periodic(measure).present
    assert depths == []
    env = spine.resolve_environment(step)
    invocation = spine.resolve_invocation(step, environment=env)
    plan = spine.compile_physical_plan(invocation.program, invocation)
    literal = _literal_span(spine, plan)
    assert spine._measure_step_spans(step).value == {0: pytest.approx(literal, rel=1e-9)}
    assert invocation.base.case.model.layers == 64


@pytest.mark.parametrize("phase", ("prefill", "decode"))
def test_pipeline_probe_preserves_each_stage_and_matches_literal_replay(phase):
    spine = CanonicalOriginSpine(parse_case(compose_case(
        "qwen3-32b", "Ascend950DT_9582", pp=2, tp=1, dp=1, ep=1, parallel="fixed",
        pp_layer_partition=(32, 32), prompt_tokens=256, output_tokens=16,
    )))
    tokens, context = (256, 0) if phase == "prefill" else (1, 256)
    partitions = []

    def measure(sample, times, repeat, structure):
        partitions.append(sample.case.runtime.pp_layer_partition)
        return sample._measure_step_spans(step, times, repeat, structure)

    for offset in (0, 32):
        step = StepRequest(phase, tokens=tokens + (offset if phase == "prefill" else 0),
                           context=context + (offset if phase == "decode" else 0), scope="model")
        partitions.clear()
        assert not spine._measure_periodic(measure).present
        assert partitions == []
        env = spine.resolve_environment(step)
        invocation = spine.resolve_invocation(step, environment=env)
        plan = spine.compile_physical_plan(invocation.program, invocation)
        assert invocation.base.case.runtime.pp_layer_partition.value == (32, 32)
        assert spine._measure_step_spans(step).value == {0: pytest.approx(_literal_span(spine, plan), rel=1e-9)}


def test_kimi_pattern_repeats_but_cross_block_residuals_keep_full_depth():
    spine = CanonicalOriginSpine(parse_case(compose_case("kimi-k3.1", "Ascend950DT_9582")))
    cohorts = discover_layer_cohorts(spine.case)
    assert any(cohort.count > 1 for cohort in cohorts.cohorts)
    step = StepRequest("decode", context=128, scope="model")
    assert spine._measure_periodic(
        lambda sample, times, repeat, structure: sample._measure_step_spans(step, times, repeat, structure),
    ).present is False


def test_repeating_layers_do_not_admit_periodic_replay_without_a_fold_witness():
    case = parse_case(compose_case("qwen3-8b", "Ascend950DT_9582", layers=4))
    spine = CanonicalOriginSpine(case)
    assert any(cohort.count > 1 for cohort in discover_layer_cohorts(spine.case).cohorts)

    def measure(*_args):
        pytest.fail("Periodic replay requires a boundary-state isomorphism witness")

    assert not spine._measure_periodic(measure).present


@pytest.mark.parametrize("contexts", ((128, 128), (128, 384)))
def test_parallel_decode_preserves_distinct_replica_geometry(contexts):
    case = compose_case(
        "qwen3-8b", "Ascend950DT_9582", layers=4, dp=2, tp=1, ep=1, pp=1, parallel="fixed",
        prompt_tokens=384, output_tokens=32,
    )
    spine = CanonicalOriginSpine(parse_case(case))
    views = tuple((replica, (RequestView.create(f"r{replica}", 1, context, True, "decode"),))
                  for replica, context in enumerate(contexts))
    cohort = CohortIterationPlan(
        "screen", 0, tuple((replica, IterationPlan(batch)) for replica, batch in views), ((0, 0), (1, 1)),
    )
    plan = spine._compile_iteration(cohort).value
    measured = StratifiedWorkloadEvaluator(spine.case, spine=spine).measure(views)
    assert measured == pytest.approx(_literal_span(spine, plan), rel=1e-9, abs=1e-12)
    receipt = spine.evaluate(plan, reuse_periodic_lowering=True)
    assert receipt.summary.step_span_us == pytest.approx(measured * US_PER_MS, abs=0.001)
    attention_work = {
        row.occurrence_key[0]: row.compute_ops
        for row in receipt.kernels if row.family == "attention"
    }
    assert tuple(sorted(attention_work)) == (0, 1)
    assert (attention_work[0] == attention_work[1]) == (contexts[0] == contexts[1])
