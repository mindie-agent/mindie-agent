# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""G8d residency and fusion DRAM-elimination counterexamples on real SDK plans."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from functools import lru_cache

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.hub.evaluator import evaluate_recorded_plan, replay_resident_phases
from mindie_agent.sim.ir.bindings import ModelingError, PortName
from mindie_agent.sim.ir.logical_graph import LogicalModelGraph
from mindie_agent.sim.ir.modeling_contracts import FusedLeafProgram
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.modeling import (
    ModelingExecution,
    ModelingReplay,
    build_modeling_report,
    capture_execution,
)
from mindie_agent.sim.modeling.fusion_finder import (
    _discover,
    _resident_leaf,
    _transfer,
    replay_disjoint_fusions,
    search_fusions,
)
from mindie_agent.sim.prediction.runtime.engine_types import ExecutionError
from mindie_agent.sim.prediction.runtime.execution_trace import RecordedLeaf
from mindie_agent.sim.spec import DecodeRequest
from tests.sim.modeling._helpers import (
    build_modeling_spec,
    compile_modeling_step,
    make_step_workload,
)

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


@lru_cache(maxsize=6)
def _compile_qwen3(
    tp: int = 2, *, layers: int = 1, tokens: int = 1, context: int = 16,
) -> tuple[LogicalModelGraph, PhysicalKernelPlan]:
    spec = build_modeling_spec(
        "qwen3-32b", "A5", layers=layers, tp=tp, quant="bf16", capture="none", admission_mode=_PROBE,
    )
    req = make_step_workload("decode" if tokens == 1 else "prefill", batch=1, tokens=tokens, context=context)
    compiled = compile_modeling_step(spec, req)
    return compiled.logical_graph, compiled.physical_plan


@lru_cache(maxsize=4)
def _compile_qwen36(*, dp: int = 1, ep: int = 1) -> tuple[LogicalModelGraph, PhysicalKernelPlan]:
    spec = build_modeling_spec(
        "qwen3.6-35b-a3b",
        "Ascend950DT_9582",
        layers=1,
        tp=1,
        dp=dp,
        ep=ep,
        quant="w8a8_mxfp8",
        concurrency=dp,
        prompt_tokens=4096,
        output_tokens=128,
        moe_comm_mode="dynamic",
        installed_providers=("cann_ops_transformer",),
        fused_mc2=0,
        multistream_shared_expert=False,
        capture="full",
        stack_pin=StackReleasePin.ASCEND_NIGHTLY.value,
        admission_mode=_PROBE,
    )
    compiled = compile_modeling_step(spec, DecodeRequest(bs=1, ctx=4096))
    return compiled.logical_graph, compiled.physical_plan


def _run(plan: PhysicalKernelPlan) -> ModelingExecution:
    receipt, engine, table = evaluate_recorded_plan(plan, scope="model")
    try:
        execution = capture_execution(engine, primitive_table=table)
    finally:
        engine.close()
    assert receipt.summary.step_span_ns == execution.trace.span_ns
    return execution


def _total_dram(leaves: tuple[RecordedLeaf, ...]) -> int:
    return sum(leaf.dram_read_bytes + leaf.dram_write_bytes for leaf in leaves)


@lru_cache(maxsize=1)
def _direct_embedding_pair() -> tuple[LogicalModelGraph, PhysicalKernelPlan, ModelingExecution]:
    graph, plan = _compile_qwen3(tp=2)
    base = _run(plan)
    keys = {op.occurrence_key for op in plan.kernels_by_rank[0][1][:2]}
    direct = replace(plan, sealed_leaf_programs=tuple(
        (leaf.program.occurrence_key, replace(leaf.program, hbm_bus_policy="l2_bypass"))
        for leaf in base.trace.leaves if leaf.program.occurrence_key in keys
    ))
    return graph, direct, _run(direct)


def _with_l2_capacity(plan: PhysicalKernelPlan, l2_bytes: int) -> PhysicalKernelPlan:
    hw = replace(plan.hardware_env, microarch=plan.hardware_env.microarch.map(
        lambda m: replace(m, l2_bytes=l2_bytes, l2_effective_fraction=1.0),
    ))
    env = plan.execution_envelope.value
    placement = replace(env.placement_physics, dies=tuple(
        replace(d, l2_capacity_bytes=l2_bytes, raw_l2_bytes=l2_bytes) for d in env.placement_physics.dies
    ))
    return replace(plan, hardware_env=hw, execution_envelope=Slot.of(replace(env, placement_physics=placement)))


def _mutate_edge(
    plan: PhysicalKernelPlan, *, ub_resident: bool = False, nz_consumer: bool = False,
) -> PhysicalKernelPlan:
    ops = list(plan.kernels_by_rank[0][1])
    if ub_resident:
        ops[0] = replace(ops[0], output_ports=tuple(replace(p, onchip_ub_resident=True) for p in ops[0].output_ports))
        ops[1] = replace(ops[1], input_ports=tuple(
            replace(p, onchip_ub_resident=True) if p.port_name == "self" else p for p in ops[1].input_ports
        ))
    if nz_consumer:
        ops[1] = replace(ops[1], input_ports=tuple(
            replace(p, storage_format="NZ") if p.port_name == "self" else p for p in ops[1].input_ports
        ))
    return replace(plan, kernels_by_rank=((0, tuple(ops)),))


def test_already_ub_resident_edge_blocks_fusion_discovery() -> None:
    graph, direct, _ = _direct_embedding_pair()
    resident_plan = _mutate_edge(direct, ub_resident=True)
    report = build_modeling_report(_run(resident_plan), replay=Slot.of(ModelingReplay(resident_plan, graph, "model")))
    assert report.fusion_candidates == report.fusion_evaluated == 0 and not report.fusion_opportunities


@pytest.mark.parametrize("surface", ["search_fusions", "replay_disjoint_fusions"])
def test_zero_eliminable_dram_edge_not_credited_via_l2_displacement(surface: str) -> None:
    graph, base_plan = _compile_qwen36(dp=1, ep=1)
    # 12 KiB L2: gamma_shift:output is private L2 write (0 DRAM) + 100% L2 hit on norm1:gamma (0 DRAM),
    # while evicting unrelated embedding:output (4 KiB). Fusion must not credit 4 KiB to the edge.
    plan = _with_l2_capacity(base_plan, 12288)
    execution = _run(plan)
    by_key = {leaf.program.occurrence_key: leaf for leaf in execution.trace.leaves}
    assert by_key[(0, 0, 0, "s0.l0.norm1.gamma_shift")].dram_write_bytes == 0
    replay = ModelingReplay(plan, graph, "model")
    if surface == "search_fusions":
        assert not build_modeling_report(execution, replay=Slot.of(replay)).fusion_opportunities
    else:
        disjoint = replay_disjoint_fusions(execution, replay)
        assert not disjoint.present or disjoint.value.private_bytes == 0


def test_replay_resident_phases_rejects_already_ub_resident_edge() -> None:
    graph, direct, execution = _direct_embedding_pair()
    pair, = _discover(execution, ModelingReplay(direct, graph, "model"))
    with pytest.raises(ModelingError):
        replay_resident_phases(_mutate_edge(direct, ub_resident=True), (pair.program,))


def test_fanout_with_outside_consumer_blocks_fusion_discovery() -> None:
    graph, plan = _compile_qwen3(tp=1)
    ops = plan.kernels_by_rank[0][1]
    uses = Counter((p.producer_op_id, p.producer_port_name) for op in ops for p in op.input_ports if p.producer_op_id)
    emb_port = ops[0].output_ports[0].port_name
    assert uses["embedding", emb_port] == 2 and uses["s0.l0.qkv", "output"] >= 2
    base = _run(plan)
    names = {
        "embedding", "s0.l0.norm1", "s0.l0.norm2",
        "s0.l0.qkv", "s0.l0.q_norm", "s0.l0.k_norm", "s0.l0.kv_cache_store",
    }
    direct = replace(plan, sealed_leaf_programs=tuple(
        (leaf.program.occurrence_key, replace(leaf.program, hbm_bus_policy="l2_bypass"))
        for leaf in base.trace.leaves if leaf.program.occurrence_key[-1] in names
    ))
    result = search_fusions(_run(direct), ModelingReplay(direct, graph, "model"))
    assert result.candidates == result.evaluated == 0 and not result.opportunities


def test_replay_resident_phases_rejects_fanout_with_outside_consumer() -> None:
    _, plan = _compile_qwen3(tp=1)
    by_id = {op.occurrence_key[-1]: op for op in plan.kernels_by_rank[0][1]}
    writer, reader, outside = by_id["embedding"], by_id["s0.l0.norm1"], by_id["s0.l0.norm2"]
    emb_port = writer.output_ports[0].port_name
    assert any(p.producer_op_id == "embedding" and p.producer_port_name == emb_port for p in outside.input_ports)
    base = _run(plan)
    direct = replace(plan, sealed_leaf_programs=tuple(
        (leaf.program.occurrence_key, replace(leaf.program, hbm_bus_policy="l2_bypass"))
        for leaf in base.trace.leaves
        if leaf.program.occurrence_key in {writer.occurrence_key, reader.occurrence_key, outside.occurrence_key}
    ))
    leaves = {leaf.program.occurrence_key: leaf for leaf in _run(direct).trace.leaves}
    arch = direct.hardware_env.microarch.value
    store = _transfer(leaves[writer.occurrence_key].program, writer.output_ports[0], "write", arch)
    load = _transfer(leaves[reader.occurrence_key].program, reader.input_ports[0], "read", arch)
    assert store is not None and load is not None
    fused = FusedLeafProgram(
        _resident_leaf(leaves[writer.occurrence_key].program, store),
        _resident_leaf(leaves[reader.occurrence_key].program, load),
        PortName(emb_port), max(store.aligned, load.aligned), store.owners,
    )
    with pytest.raises(ModelingError):
        replay_resident_phases(direct, (fused,))


def test_rank_boundary_layout_mismatch_and_direct_sram_overflow_blocked() -> None:
    graph, direct, execution = _direct_embedding_pair()
    pair, = _discover(execution, ModelingReplay(direct, graph, "model"))
    arch = direct.hardware_env.microarch.value
    ops = direct.kernels_by_rank[0][1]
    leaves = {leaf.program.occurrence_key: leaf for leaf in execution.trace.leaves}
    allreduce_idx = next(i for i, op in enumerate(ops) if op.hccl_group.present)
    mask_op, allreduce_op = ops[allreduce_idx - 1], ops[allreduce_idx]
    assert allreduce_op.hccl_group.present
    store_m = _transfer(leaves[mask_op.occurrence_key].program, mask_op.output_ports[0], "write", arch)
    assert store_m is not None
    collective_pair = FusedLeafProgram(
        _resident_leaf(leaves[mask_op.occurrence_key].program, store_m),
        leaves[allreduce_op.occurrence_key].program, PortName(mask_op.output_ports[0].port_name), store_m.aligned, store_m.owners,
    )
    with pytest.raises(ModelingError, match="modeling_invalid_resident_pair"):
        replay_resident_phases(direct, (collective_pair,))
    graph_ep, plan_ep = _compile_qwen36(dp=2, ep=2)
    ep_pairs = _discover(_run(plan_ep), ModelingReplay(plan_ep, graph_ep, "model"))
    assert len(ep_pairs) == 2
    with pytest.raises(ModelingError, match="modeling_invalid_resident_pair"):
        replay_resident_phases(plan_ep, (replace(ep_pairs[0].program, consumer=ep_pairs[1].program.consumer),))
    plan_nz = _mutate_edge(direct, nz_consumer=True)
    assert not _discover(_run(plan_nz), ModelingReplay(plan_nz, graph, "model"))
    with pytest.raises(ExecutionError, match="allocation_exceeds_capacity"):
        replay_resident_phases(direct, (replace(pair.program, resident_bytes=arch.ub_bytes + 4096),))
    with pytest.raises(ExecutionError, match="allocation_exceeds_capacity"):
        replay_resident_phases(direct, (replace(pair.program, resident_bytes=arch.l1_bytes + 4096, l1_units=(0,)),))


def test_replay_resident_phases_rejects_layout_mismatch_nd_vs_nz() -> None:
    graph, direct, execution = _direct_embedding_pair()
    pair, = _discover(execution, ModelingReplay(direct, graph, "model"))
    with pytest.raises(ModelingError):
        replay_resident_phases(_mutate_edge(direct, nz_consumer=True), (pair.program,))


@pytest.mark.parametrize("pool", ["ub", "l1"])
def test_replay_resident_phases_rejects_sram_peak_plus_resident_overflow(pool: str) -> None:
    graph, direct, execution = _direct_embedding_pair()
    pair, = _discover(execution, ModelingReplay(direct, graph, "model"))
    arch = direct.hardware_env.microarch.value
    if pool == "ub":
        prod = replace(pair.program.producer, memory_delta=replace(pair.program.producer.memory_delta, ub_peak_bytes=arch.ub_bytes))
        overflow = replace(pair.program, producer=prod)
    else:
        prod = replace(pair.program.producer, memory_delta=replace(pair.program.producer.memory_delta, l1_peak_bytes=arch.l1_bytes))
        overflow = replace(pair.program, producer=prod, l1_units=(0,))
    with pytest.raises(ModelingError):
        replay_resident_phases(direct, (overflow,))


@pytest.mark.parametrize("mode", ["direct_decode_1l", "prefill_2l"])
def test_legal_replay_resident_phases_hbm_saving_bounded_by_intermediate_rw(mode: str) -> None:
    if mode == "direct_decode_1l":
        graph, plan, execution = _direct_embedding_pair()
    else:
        graph, plan = _compile_qwen3(tp=2, layers=2, tokens=16, context=16)
        execution = _run(plan)
    pair, = _discover(execution, ModelingReplay(plan, graph, "model"))
    by_key = {op.occurrence_key: op for _, ops in plan.kernels_by_rank for op in ops}
    first, second = by_key[pair.program.producer.occurrence_key], by_key[pair.program.consumer.occurrence_key]
    span, after_leaves = replay_resident_phases(plan, (pair.program,))
    assert 0 < span < execution.trace.span_ns
    before = {leaf.program.occurrence_key: leaf for leaf in execution.trace.leaves}
    after = {leaf.program.occurrence_key: leaf for leaf in after_leaves}
    total_saved = _total_dram(execution.trace.leaves) - _total_dram(after_leaves)
    local_saved = (
        before[first.occurrence_key].dram_write_bytes - after[first.occurrence_key].dram_write_bytes
        + before[second.occurrence_key].dram_read_bytes - after[second.occurrence_key].dram_read_bytes
    )
    assert 0 < total_saved == local_saved <= 2 * first.output_ports[0].physical_bytes
    assert after[first.occurrence_key].dram_read_bytes == before[first.occurrence_key].dram_read_bytes
    assert after[second.occurrence_key].dram_write_bytes == before[second.occurrence_key].dram_write_bytes


def test_replay_resident_phases_rejects_excess_hbm_reduction_stripping_weight_read() -> None:
    graph, direct, execution = _direct_embedding_pair()
    pair, = _discover(execution, ModelingReplay(direct, graph, "model"))
    stripped_prod = tuple(
        replace(stage, hbm_accesses=tuple(
            a for a in stage.hbm_accesses if not (a.operand_port.present and a.operand_port.value.value == "weight")
        ))
        for stage in pair.program.producer.stages
    )
    stripped_cons = tuple(
        replace(stage, hbm_accesses=tuple(
            a for a in stage.hbm_accesses
            if not (a.operand_port.present and a.operand_port.value.value in {"weight", "gamma"})
        ))
        for stage in pair.program.consumer.stages
    )
    bad_pair = replace(
        pair.program,
        producer=replace(pair.program.producer, stages=stripped_prod),
        consumer=replace(pair.program.consumer, stages=stripped_cons),
    )
    assert bad_pair != pair.program
    with pytest.raises(ModelingError):
        replay_resident_phases(direct, (bad_pair,))
