# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""End-to-end engine replays for a typed structural probe. No measured workload data."""

from dataclasses import replace
from functools import lru_cache
from typing import Literal

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.hub.evaluator import evaluate_recorded_plan
from mindie_agent.sim.ir.bindings import ModelingError
from mindie_agent.sim.ir.logical_graph import LogicalModelGraph
from mindie_agent.sim.ir.op_semantics import DTypeCode
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.modeling import (
    ModelingExecution,
    ModelingReplay,
    OptimizationKind,
    OptimizationTrial,
    build_modeling_report,
    capture_execution,
)
from mindie_agent.sim.modeling.opportunity_engine import search_optimizations
from tests.sim.modeling._helpers import (
    build_modeling_spec,
    compile_modeling_step,
    make_step_workload,
)


@lru_cache(maxsize=8)
def _compile(
    capture: str = "none", *, context: int = 16, tp: int = 1, hardware: str = "A5", tokens: int = 1,
    hccl_mode: Literal["AIV", "CCU_SCHED", "AI_CPU"] | None = None,
) -> tuple[LogicalModelGraph, PhysicalKernelPlan]:
    probe = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
    spec = build_modeling_spec(
        "qwen3-32b",
        hardware,
        layers=1,
        tp=tp,
        quant="bf16",
        capture=capture,
        admission_mode=probe,
    )
    if hccl_mode is not None:
        spec = spec.with_env(hccl_op_expansion_mode=hccl_mode)
    request = make_step_workload("decode" if tokens == 1 else "prefill", batch=1, tokens=tokens, context=context)
    compiled = compile_modeling_step(spec, request)
    return compiled.logical_graph, compiled.physical_plan


def _run(plan: PhysicalKernelPlan) -> ModelingExecution:
    receipt, engine, table = evaluate_recorded_plan(plan, scope="model")
    try:
        execution = capture_execution(engine, primitive_table=table)
    finally:
        engine.close()
    assert receipt.summary.step_span_ns == execution.trace.span_ns
    assert plan.physical_plan_sha256 == execution.trace.physical_plan_sha256
    return execution


def test_recompiled_graph_replay() -> None:
    graph, plan = _compile()
    other_graph, modified = _compile("full")
    trial = OptimizationTrial(OptimizationKind.ACL_GRAPH, modified, other_graph)
    context = ModelingReplay(plan, graph, "model", (trial,))
    original = _run(plan)
    report = build_modeling_report(original, replay=Slot.of(context))
    expected = _run(modified)
    assert report.optimization_candidates == report.optimization_evaluated == 1
    assert report.t_sim_ns == original.trace.span_ns
    assert bool(report.optimization_opportunities) == (expected.trace.span_ns < original.trace.span_ns)
    for item in report.optimization_opportunities:
        assert item.kind == OptimizationKind.ACL_GRAPH
        assert item.kernel_ids
        assert item.after_ns == expected.trace.span_ns
        assert item.delta_ms == (report.t_sim_ns - item.after_ns) / 1e6
    assert report.optimization_opportunities


def test_different_request_or_baseline_is_not_a_speedup() -> None:
    graph, plan = _compile()
    other_graph, modified = _compile("full", context=17)
    trial = OptimizationTrial(OptimizationKind.ACL_GRAPH, modified, other_graph)
    context = ModelingReplay(plan, graph, "model", (trial,))
    execution = _run(plan)
    with pytest.raises(ModelingError, match="trial_workload_mismatch"):
        search_optimizations(execution, context)
    with pytest.raises(ModelingError, match="baseline_execution_mismatch"):
        search_optimizations(execution, ModelingReplay(modified, other_graph, "model"))
    with pytest.raises(ModelingError, match="baseline_graph_mismatch"):
        replace(context, logical_graph=other_graph)
    with pytest.raises(ModelingError, match="positive_trial_budget"):
        replace(context, max_trials=0)


def test_resident_pair_removes_only_actual_dram_and_preserves_unrelated_work() -> None:
    graph, plan = _compile(tp=2)
    original = _run(plan)
    first, second = plan.kernels_by_rank[0][1][:2]
    assert second.input_ports[0].producer_op_id == first.occurrence_key[-1]
    pair = {first.occurrence_key, second.occurrence_key}
    cached = build_modeling_report(original, replay=Slot.of(ModelingReplay(plan, graph, "model")))
    assert cached.fusion_candidates == cached.fusion_evaluated == 1
    assert not cached.fusion_opportunities
    # Exercise the same legal SSA edge against a separately sealed direct-
    # DRAM program. Both the baseline and candidate retain that policy.
    sealed = tuple(
        (leaf.program.occurrence_key, replace(leaf.program, hbm_bus_policy="l2_bypass"))
        for leaf in original.trace.leaves if leaf.program.occurrence_key in pair
    )
    direct = replace(plan, sealed_leaf_programs=sealed)
    recorded = _run(direct)
    replay = ModelingReplay(direct, graph, "model", max_trials=1)
    report = build_modeling_report(recorded, replay=Slot.of(replay))
    opportunity, = report.fusion_opportunities
    assert opportunity.before_ns == recorded.trace.span_ns > opportunity.after_ns > 0
    assert opportunity.proof.eliminated_intermediate_hbm_bytes == 2 * first.output_ports[0].physical_bytes
    assert opportunity.launches_saved == 1
    assert {pool for pool, _, _ in opportunity.proof.pool_peaks} == {"ub", "l1", "l0a", "l0b", "l0c"}
    assert opportunity.proof.ub_peak_bytes >= first.output_ports[0].physical_bytes
    assert opportunity.difficulty == "K1"
    assert all(used <= budget for _, used, budget in opportunity.proof.pool_peaks)
    with pytest.raises(ModelingError, match="unproven_fusion"):
        replace(opportunity, after_ns=opportunity.before_ns)
    with pytest.raises(ModelingError, match="unproven_fusion"):
        replace(opportunity, proof=replace(opportunity.proof, ub_budget_bytes=0))
    assert recorded.trace.physical_plan_sha256 == direct.physical_plan_sha256
    assert build_modeling_report(recorded).attribution == report.attribution


def test_sram_spill_or_ambiguous_port_blocks_pair() -> None:
    graph, plan = _compile(tp=2)
    original = _run(plan)
    first, reader = plan.kernels_by_rank[0][1][:2]
    assert reader.input_ports[0].producer_op_id == first.occurrence_key[-1]
    writer = next(leaf.program for leaf in original.trace.leaves if leaf.program.occurrence_key == first.occurrence_key)
    limit = plan.hardware_env.microarch.value.ub_bytes
    oversize = replace(writer, memory_delta=replace(writer.memory_delta, ub_peak_bytes=limit))
    variant = replace(plan, sealed_leaf_programs=((first.occurrence_key, oversize),))
    execution = _run(variant)
    report = build_modeling_report(execution, replay=Slot.of(ModelingReplay(variant, graph, "model")))
    assert report.fusion_candidates == report.fusion_evaluated == 0
    assert not report.fusion_opportunities


@pytest.mark.parametrize("kind", ["collective", "matrix"])
def test_automatic_alternatives(kind: str) -> None:
    from mindie_agent.sim.modeling.opportunity_engine import local_optimization_trials

    graph, plan = _compile(tp=2, hccl_mode="AIV" if kind == "collective" else None)

    def baseline(op: PhysicalKernelOp) -> PhysicalKernelOp:
        if op.spec.kind != kind:
            return op
        if op.spec.kind == "collective":
            return replace(op, abi_binding=replace(op.abi_binding, hccl_expansion_mode=Slot.of("AI_CPU")))
        assert op.spec.kind == "matrix"
        return replace(op, spec=replace(op.spec, tile_n=1024, tile_k=64))

    source = replace(plan, kernels_by_rank=tuple(
        (replica, tuple(map(baseline, ops))) for replica, ops in plan.kernels_by_rank
    ))
    execution = _run(source)
    variants = local_optimization_trials(execution, source)
    context = ModelingReplay(source, graph, "model")
    opportunities = search_optimizations(execution, context).opportunities
    assert opportunities
    assert {item.kind for item in opportunities} == {
        OptimizationKind.AICPU if kind == "collective" else OptimizationKind.CORE_UTILIZATION,
    }
    for item in opportunities:
        variant, = [trial for trial in variants if trial.intervention == item.intervention]
        independent = _run(variant.apply(source))
        assert item.after_ns == independent.trace.span_ns < item.before_ns == execution.trace.span_ns
        before = {i.program.occurrence_key: i.program for i in execution.trace.leaves}
        after = {i.program.occurrence_key: i.program for i in independent.trace.leaves}
        for op in variant.kernels:
            old, new = before[op.occurrence_key], after[op.occurrence_key]
            assert new.emitted_ports == old.emitted_ports
            if kind == "collective":
                assert old.total_work.aicpu_ms > new.total_work.aicpu_ms
                assert new.total_work.hccl_bytes > 0
            else:
                assert old.double_buffer.value.active_cores < new.double_buffer.value.active_cores
    assert not search_optimizations(execution, replace(context, discover=False)).opportunities
    if kind == "collective":
        limit = build_modeling_report(execution, replay=Slot.of(replace(context, max_trials=1)))
        assert limit.optimization_candidates == len(variants) == 2
        assert limit.optimization_evaluated == 1


def test_deterministic_ssa_reuse_requires_end_to_end_saving() -> None:
    from mindie_agent.sim.ir.leaf_specs import vector_cast
    from mindie_agent.sim.ir.op_semantics import RoundingMode
    from mindie_agent.sim.modeling.opportunity_engine import (
        _share_conversions,
        local_optimization_trials,
    )

    graph, plan = _compile(tp=2, tokens=128, context=128)

    def redundant(op: PhysicalKernelOp) -> PhysicalKernelOp:
        if op.spec.kind != "vector_norm" or not op.spec.vector_terms.present:
            return op
        semantics = op.spec.vector_terms.value
        if len(semantics.terms) != 2 or semantics.terms[1].operation != "where":
            return op
        predicate, select = semantics.terms
        shape = select.iteration_shape
        fp32, bf16 = DTypeCode.FP32, DTypeCode.BF16
        first = vector_cast("a", "self", shape, bf16, fp32)
        second = vector_cast("b", "self", shape, bf16, fp32)
        terms = (
            predicate, first, second, replace(select, result="picked", dtype=fp32, operands=("predicate", "a", "b")),
            replace(select, result="masked", dtype=fp32, operands=("predicate", 0, "picked")),
            vector_cast("result", "masked", shape, fp32, bf16),
        )
        expanded = replace(semantics, terms=terms)
        trimmed = _share_conversions(expanded, cast=True)
        assert len(trimmed.terms) == len(expanded.terms) - 1
        assert trimmed.terms[2].operands == ("predicate", "a", "a")
        # Stochastic casts can produce different results on identical inputs.
        random = replace(first.conversion.value, rounding_mode=RoundingMode.RDNA_STOCHASTIC)
        stochastic = replace(expanded, terms=tuple(
            replace(term, conversion=Slot.of(random)) if term in (first, second) else term for term in terms
        ))
        assert _share_conversions(stochastic, cast=True) is stochastic
        # Python scalar equality conflates signed zeros and bools with ints.
        for left, right in ((0.0, -0.0), (True, 1)):
            literals = replace(expanded, terms=(
                predicate, replace(first, operands=(left,)), replace(second, operands=(right,)), *terms[3:],
            ))
            assert _share_conversions(literals, cast=True) is literals
        different = replace(second.conversion.value, rounding_mode=RoundingMode.RTZ)
        unequal = replace(expanded, terms=(
            predicate, first, replace(second, conversion=Slot.of(different)), *terms[3:],
        ))
        assert _share_conversions(unequal, cast=True) is unequal
        exported = replace(semantics.outputs[0][0], value="b")
        materialized = replace(expanded, outputs=((exported, semantics.outputs[0][1]),))
        assert _share_conversions(materialized, cast=True) is materialized
        return replace(op, spec=replace(op.spec, vector_terms=Slot.of(expanded)))

    source = replace(plan, kernels_by_rank=tuple(
        (replica, tuple(map(redundant, ops))) for replica, ops in plan.kernels_by_rank
    ))
    original = _run(source)
    variant, = local_optimization_trials(original, source)
    assert variant.intervention == "share_cast"
    alternative = _run(variant.apply(source))
    assert sum(entry.program.total_work.total_aiv_ops for entry in alternative.trace.leaves) < sum(
        entry.program.total_work.total_aiv_ops for entry in original.trace.leaves
    )
    opportunities = search_optimizations(original, ModelingReplay(source, graph, "model")).opportunities
    assert bool(opportunities) == (alternative.trace.span_ns < original.trace.span_ns)


def test_collective_substitution_needs_complete_matching_peers() -> None:
    from mindie_agent.sim.modeling.opportunity_engine import _collective_group_complete

    _, plan = _compile(tp=2)
    first = next(
        op for _, kernels in plan.kernels_by_rank for op in kernels
        if op.spec.kind == "collective" and op.hccl_group.present and len(op.hccl_group.value.ranks) == 2
    )
    ranks = first.hccl_group.value.ranks
    replica, stage, rank, name = first.occurrence_key
    peer = next(other for other in ranks if other != rank)
    second = replace(first, occurrence_key=(replica, stage, peer, name))
    assert first.spec.kind == "collective"
    assert _collective_group_complete([first], ranks, {rank}, 2)
    assert not _collective_group_complete([first], ranks, {rank}, 4)
    assert not _collective_group_complete([first], ranks, set(ranks), 2)
    assert _collective_group_complete([first, second], ranks, set(ranks), 2)
    assert not _collective_group_complete([first, second, second], ranks, set(ranks), 2)
    changed = replace(second, spec=replace(first.spec, payload_bytes=first.spec.payload_bytes + 1))
    assert not _collective_group_complete([first, changed], ranks, set(ranks), 2)
