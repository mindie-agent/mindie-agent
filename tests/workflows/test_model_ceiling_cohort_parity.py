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
from mindie_agent.sim.frontend.driver import compile_iteration_step, compile_logical_step
from mindie_agent.sim.hub import evaluator
from mindie_agent.sim.hub import spine as origin
from mindie_agent.sim.hub.roofline import dram_service
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.execution.layer_runs import discover_layer_cohorts
from mindie_agent.sim.resolve import ResolvedScenario, resolve_scenario, resolve_step
from mindie_agent.sim.resolve.deployment import resolve_deployment
from mindie_agent.sim.schema.report import US_PER_MS
from mindie_agent.sim.schema.runtime_contracts import Case
from mindie_agent.sim.schema.workload import IterationPlan, RequestView
from mindie_agent.sim.spec import (
    UNSET,
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    ParallelSpec,
    PrefillRequest,
    SimulationSpec,
    WorkloadSpec,
)


def _compose_scenario(
    model: str,
    sku: str,
    *,
    tp: int = 1,
    dp: int = 1,
    ep: int = 1,
    pp: int = 1,
    layers: int | None = None,
    pp_layer_partition: tuple[int, ...] | None = None,
    prompt_tokens: int = 128,
    output_tokens: int = 32,
    max_num_seqs: int | None = None,
) -> tuple[ResolvedScenario, Case]:
    num_devices = max(tp * dp * pp, ep * pp, 1)
    spec = SimulationSpec(
        model=model,
        hardware=HardwareTarget(sku=sku, num_devices=num_devices),
        parallel=ParallelSpec(
            tp=tp,
            dp=dp,
            ep=ep,
            pp=pp,
            pp_layer_partition=pp_layer_partition if pp_layer_partition is not None else UNSET,
        ),
        workload=WorkloadSpec(
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            max_num_seqs=max_num_seqs if max_num_seqs is not None else UNSET,
        ),
        expert=ExpertOverrides(layers=layers if layers is not None else UNSET),
        admission_tier="counterfactual_hypothesis" if layers is not None else "structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    case = resolve_deployment(scenario).as_case()
    partition = pp_layer_partition if pp_layer_partition is not None else scenario.parallel.pp_layer_partition
    expected_partition = Slot.of(partition) if pp > 1 else Slot.empty()
    assert case.runtime.pp_layer_partition == expected_partition
    return scenario, case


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


def _literal_evidence(spine, physical):
    kernels = tuple(kernel for _, group in physical.kernels_by_rank for kernel in group)
    replay = spine._submit_independent(physical, kernels, primitive_table=spine._replay_primitive_table(physical))
    try:
        literal_span = max(map(evaluator.event_time, replay.completion.values()))
        literal_work = {}
        for key, (_, _, source) in replay.events.items():
            stats = replay.traffic.get(key)
            service = stats.settle(source)[1] if stats is not None else dram_service(source)
            work = source.total_work
            # A private store allocates a fresh L2 line. It uses cache bandwidth
            # but cannot count as a reuse hit on data that already existed.
            allocated = stats.allocated_write_bytes if stats is not None else 0
            assert 0 <= allocated <= service.l2_hit_bytes
            literal_work[replay.occurrences[key].occurrence_key] = (
                service.read_bytes, service.write_bytes, service.l2_hit_bytes - allocated,
                work.aic_flops, work.aiv_ops_by_dtype, work.hccl_bytes,
            )
    finally:
        replay.engine.close()
    return literal_span, literal_work, len(kernels)


def _check_literal_receipt(spine, physical, reference):
    literal_span, literal_work, kernel_count = reference
    receipt = spine.evaluate(physical, reuse_periodic_lowering=True)
    assert receipt.summary.step_span_us == pytest.approx(literal_span * US_PER_MS, abs=0.001)
    assert len(receipt.kernels) == len(literal_work) == kernel_count
    assert {
        row.occurrence_key: (
            row.hbm_read_bytes, row.hbm_write_bytes, row.l2_hit_bytes,
            row.issued_work.value.aic_flops, row.issued_work.value.aiv_ops_by_dtype,
            row.issued_work.value.hccl_bytes,
        ) for row in receipt.kernels
    } == literal_work
    return receipt.summary.step_span_us


# Both public paths must reproduce the same full-depth independent timeline.
@pytest.mark.case_timeout(360)  # Full-depth paired literal and workload replay on ARM.
@pytest.mark.parametrize(("model", "layers"), CATALOG_DEPTHS, ids=[name for name, _ in CATALOG_DEPTHS])
@pytest.mark.parametrize("phase", ("decode", "prefill"))
def test_full_depth_step_and_workload_spans_match_literal_replay(model, layers, phase):
    scenario, case = _compose_scenario(
        model, "Ascend950DT_9582", tp=1, dp=1, ep=1, pp=1,
        prompt_tokens=128, output_tokens=32, max_num_seqs=1,
    )
    spine = CanonicalOriginSpine(case)
    assert spine.case.model.layers == layers
    tokens, context = (1, 128) if phase == "decode" else (128, 0)
    req = DecodeRequest(bs=1, ctx=128) if phase == "decode" else PrefillRequest(bs=1, prompt_len=128)
    resolved_step = resolve_step(scenario, req)
    step_plan = compile_logical_step(resolved_step).physical_plan
    reference = _literal_evidence(spine, step_plan)
    assert reference[0] > 0
    step_span_us = _check_literal_receipt(spine, step_plan, reference)

    views = (RequestView.create("request", tokens, context, True, phase, prompt_tokens=128),)
    serving_plan = compile_iteration_step(resolved_step, {0: IterationPlan(views)}).physical_plan
    # Request identities and envelope digests differ. A single full request
    # must still select exactly the same kernels, traffic and issued work.
    assert serving_plan.kernels_by_rank == step_plan.kernels_by_rank
    serving_span_us = _check_literal_receipt(spine, serving_plan, reference)
    assert serving_span_us == pytest.approx(step_span_us, rel=1e-9, abs=1e-12 * US_PER_MS)


@pytest.mark.parametrize("mixed", (False, True))
def test_uniform_decode_rows_have_identical_attention_work_and_timing(mixed):
    scenario, case = _compose_scenario(
        "qwen3-8b", "Ascend950DT_9582", layers=4, prompt_tokens=256, output_tokens=32,
        max_num_seqs=100,
    )
    spine = CanonicalOriginSpine(case)
    shared_view = RequestView.create("decode:shared", 1, 256, True, "decode", prompt_tokens=256)
    shared = (shared_view,) * 99
    assert all(view is shared[0] for view in shared)
    literal = tuple(replace(view, request_id=f"decode:0:{index}") for index, view in enumerate(shared))
    suffix = (RequestView.create("prefill:0:0", 128, 0, True, "prefill"),) if mixed else ()
    resolved_step = resolve_step(scenario, DecodeRequest(bs=len(shared), ctx=256))

    def replay(views):
        physical = compile_iteration_step(resolved_step, {0: IterationPlan(views + suffix)}).physical_plan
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
    scenario, case = _compose_scenario("qwen3-8b", "Ascend950DT_9582", layers=4, prompt_tokens=128, output_tokens=32)
    spine = CanonicalOriginSpine(case)
    physical = compile_logical_step(resolve_step(scenario, PrefillRequest(bs=1, prompt_len=128))).physical_plan
    (_, kernels), = physical.kernels_by_rank
    table = spine._replay_primitive_table(physical)
    lower = origin.PeriodicLeafLowering(spine.lower_kernel, spine.leaf_registry)
    folded = origin._serial_cohort_spans(physical, spine.case, kernels, lower, table)
    assert tuple(folded.value) == (0,)
    # A distinct stream has its own FIFO. The optimized replay must prove the
    # physical cut independently of the catalog's unchanged layer plans.
    split = (*kernels[:2], replace(kernels[2], stream_id=1, data_deps=(), control_deps=()), *kernels[3:])
    assert not origin._serial_cohort_spans(physical, spine.case, split, lower, table).present
    live = compile_logical_step(resolve_step(scenario, DecodeRequest(bs=1, ctx=128))).physical_plan
    (_, live_kernels), = live.kernels_by_rank
    assert not origin._serial_cohort_spans(live, spine.case, live_kernels, lower, table).present


def test_serial_tensor_parallel_probe_matches_full_depth_without_a_fold_witness():
    scenario, case = _compose_scenario(
        "qwen3-32b", "Ascend950DT_9582", tp=2, dp=1, ep=1, pp=1,
        prompt_tokens=4096, output_tokens=32, max_num_seqs=1,
    )
    spine = CanonicalOriginSpine(case)
    depths = []

    def measure(sample, times, repeat, structure):
        depths.append(sample.case.model.layers)
        return (sample, times, repeat, structure)

    assert not spine._measure_periodic(measure).present
    assert depths == []
    compiled = compile_logical_step(resolve_step(scenario, PrefillRequest(bs=1, prompt_len=4096)))
    plan = compiled.physical_plan
    literal = _literal_span(spine, plan)
    receipt = spine.evaluate(plan, reuse_periodic_lowering=True)
    assert receipt.summary.step_span_us == pytest.approx(literal * US_PER_MS, abs=0.001)
    assert compiled.build_result.deployment.contract.model.layers == 64


@pytest.mark.parametrize(
    ("phase", "length"),
    [pytest.param(phase, length, id=phase if length == 256 else f"{phase}-{length}")
     for phase in ("prefill", "decode") for length in (256, 288)],
)
@pytest.mark.case_timeout(180)  # Replay the full PP schedules with and without folding.
def test_pipeline_probe_preserves_each_stage_and_matches_literal_replay(phase, length):
    scenario, case = _compose_scenario(
        "qwen3-32b", "Ascend950DT_9582", pp=2, tp=1, dp=1, ep=1,
        pp_layer_partition=(32, 32), prompt_tokens=256, output_tokens=16,
    )
    spine = CanonicalOriginSpine(case)
    partitions = []

    def measure(sample, times, repeat, structure):
        partitions.append(sample.case.runtime.pp_layer_partition)
        return (sample, times, repeat, structure)

    req = PrefillRequest(bs=1, prompt_len=length) if phase == "prefill" else DecodeRequest(bs=1, ctx=length)
    assert not spine._measure_periodic(measure).present
    assert partitions == []
    plan = compile_logical_step(resolve_step(scenario, req)).physical_plan
    assert scenario.parallel.pp_layer_partition == (32, 32)
    span_us = spine.evaluate(plan, reuse_periodic_lowering=True).summary.step_span_us
    assert span_us == pytest.approx(_literal_span(spine, plan) * US_PER_MS, abs=0.001)


def test_kimi_pattern_repeats_but_cross_block_residuals_keep_full_depth():
    _, case = _compose_scenario("kimi-k3.1", "Ascend950DT_9582")
    spine = CanonicalOriginSpine(case)
    cohorts = discover_layer_cohorts(spine.case)
    assert any(cohort.count > 1 for cohort in cohorts.cohorts)
    assert spine._measure_periodic(
        lambda sample, times, repeat, structure: (sample, times, repeat, structure),
    ).present is False


def test_repeating_layers_do_not_admit_periodic_replay_without_a_fold_witness():
    _, case = _compose_scenario("qwen3-8b", "Ascend950DT_9582", layers=4)
    spine = CanonicalOriginSpine(case)
    assert any(cohort.count > 1 for cohort in discover_layer_cohorts(spine.case).cohorts)

    def measure(*_args):
        pytest.fail("Periodic replay requires a boundary-state isomorphism witness")

    assert not spine._measure_periodic(measure).present


@pytest.mark.parametrize("contexts", ((128, 128), (128, 384)))
def test_parallel_decode_preserves_distinct_replica_geometry(contexts):
    scenario, case = _compose_scenario(
        "qwen3-8b", "Ascend950DT_9582", layers=4, dp=2, tp=1, ep=1, pp=1,
        prompt_tokens=384, output_tokens=32,
    )
    spine = CanonicalOriginSpine(case)
    views = tuple((replica, (RequestView.create(f"r{replica}", 1, context, True, "decode"),))
                  for replica, context in enumerate(contexts))
    resolved_step = resolve_step(scenario, DecodeRequest(bs=1, ctx=max(contexts)))
    plan = compile_iteration_step(
        resolved_step,
        {replica: IterationPlan(batch) for replica, batch in views},
    ).physical_plan
    literal_ms = _literal_span(spine, plan)
    receipt = spine.evaluate(plan, reuse_periodic_lowering=True)
    assert receipt.summary.step_span_us == pytest.approx(literal_ms * US_PER_MS, abs=0.001)
    attention_work = {
        row.occurrence_key[0]: row.compute_ops
        for row in receipt.kernels if row.family in ("attention", "gqa")
    }
    assert tuple(sorted(attention_work)) == (0, 1)
    assert (attention_work[0] == attention_work[1]) == (contexts[0] == contexts[1])
