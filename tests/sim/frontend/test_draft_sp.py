# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Draft SP row ownership and per-layer context state on real compiled steps."""

from __future__ import annotations

from dataclasses import replace

import mindie_agent.sim as sim
import pytest
from mindie_agent.sim.ir.logical_graph import LogicalModelGraph
from mindie_agent.sim.ir.total_values import Slot

pytestmark = pytest.mark.tier0


def _dspark(*, eager: bool = False) -> sim.SimulationSpec:
    return sim.SimulationSpec(
        model="deepseek-v4.1-flash",
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, dp=1, ep=4, sp=True),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="w8a8", graph_capture="full", flashcomm1=True),
        speculation=sim.SpeculationSpec(
            method="dspark", proposal_tokens=4, acceptance_length=2.0, draft_enforce_eager=eager,
        ),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=16),
        expert=sim.ExpertOverrides(layers=4),
        admission_tier="structural_probe",
    )


def _compile(spec: sim.SimulationSpec, request: sim.DecodeRequest | sim.PrefillRequest) -> LogicalModelGraph:
    scenario = sim.resolve_scenario(spec, enforce_production_admission=False)
    compiled = sim.compile_step(sim.resolve_step(scenario, request))
    plan = compiled.physical_plan
    assert plan is not None
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    assert compiled.verified_program is not None
    return compiled.verified_program.graph


@pytest.mark.parametrize("eager", (False, True))
def test_dspark_shared_context_versions_and_uneven_query_shards(eager: bool) -> None:
    """Five queries need two local rows per TP rank, then a trim before the head."""
    graph = _compile(_dspark(eager=eager), sim.DecodeRequest(bs=1, ctx=512))
    ops = {op.op_id: op for op in graph.nodes_by_rank[0][1] if op.op_id.startswith("draft0.")}
    projected = ops["draft0.context_wkv_proj"]
    assert projected.data_deps == ("draft0.main_norm",)
    assert projected.logical_outputs[0].shape == (5, 3 * 512)
    assert any(op.capture.present for op in ops.values()) is not eager
    assert ops["draft0.sp_shard"].capture.present is not eager
    assert ops["draft0.sp_shard"].logical_outputs[0].shape == (2, 5120)
    previous: tuple[str, ...] = ()
    for idx in range(3):
        context = f"draft0.l{idx}"
        layer = f"draft0.s0.l{idx}"
        norm = ops[f"{context}.context_kv_norm"]
        rope = ops[f"{context}.context_rope"]
        store = ops[f"{context}.context_kv_store"]
        assert norm.data_deps == (projected.op_id,)
        assert norm.logical_outputs[0].shape == (5, 512)
        assert rope.data_deps == (norm.op_id,) and rope.capture.present is not eager
        assert store.data_deps == (rope.op_id,) and store.control_deps == previous
        previous = (store.op_id,)
        context_write, = store.state_aliases
        query_write, = ops[f"{layer}.kv_cache_store"].state_aliases
        assert context_write.input_state.state_id.value == f"draft.s0.l{idx}.local_window_kv"
        assert context_write.output_state == query_write.input_state
        assert (context_write.input_state.version, query_write.input_state.version, query_write.output_state.version) == (0, 1, 2)
        assert ops[f"{layer}.attention.sp_gather"].logical_outputs[0].shape == (8, 5120)
        assert ops[f"{layer}.attention.sp_gather_trim"].logical_outputs[0].shape == (5, 5120)
        assert ops[f"{layer}.output_reduce.reduce_scatter"].logical_outputs[0].shape == (2, 5120)
        assert ops[f"{layer}.router"].logical_inputs[0].shape == (2, 5120)
    assert ops["draft0.embedding"].control_deps == previous
    assert ops["draft0.sp_output_gather"].logical_outputs[0].shape == (8, 5120)
    trimmed = ops["draft0.sp_output_gather_trim"]
    assert trimmed.logical_outputs[0].shape == (5, 5120)
    assert trimmed.capture.present is not eager
    assert ops["draft0.final_norm"].data_deps == (trimmed.op_id,)


@pytest.mark.parametrize(("rows", "exit_suffix"), ((15, "sp_output_gather_trim"), (16, "sp_output_gather")))
def test_dspark_prefill_publishes_only_valid_gathered_rows(rows: int, exit_suffix: str) -> None:
    graph = _compile(_dspark(), sim.PrefillRequest(bs=1, prompt_len=rows))
    ops = {op.op_id: op for op in graph.nodes_by_rank[0][1] if op.op_id.startswith("draft_prefill.")}
    assert ops["draft_prefill.sp_shard"].logical_outputs[0].shape == (4, 5120)
    assert ops["draft_prefill.sp_output_gather"].logical_outputs[0].shape == (16, 5120)
    exit_op, = (op for op in ops.values() if op.is_component_exit)
    assert exit_op.op_id == f"draft_prefill.{exit_suffix}"
    assert exit_op.logical_outputs[0].shape == (rows, 5120)
    ready = [(key, shape) for key, _, _, name, shape in graph.published_outputs if name == "draft_ready"]
    assert ready == [((0, exit_op.op_id), (rows * 5120,))]


@pytest.mark.parametrize("batch", (4, 16))
def test_mtp_megamoe_shared_members_follow_sp_local_rows(batch: int) -> None:
    spec = sim.SimulationSpec(
        model="glm-5.3-flash",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(tp=2, dp=2, ep=4, sp=True, shared_expert_dp=True),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(
            quant="w8a8_mxfp8", kv_cache_dtype="bf16", graph_capture="full_decode_only",
            flashcomm1=True, fused_mc2=3, npugraph_ex=True, multistream_shared_expert=False,
        ),
        speculation=sim.SpeculationSpec(method="mtp", proposal_tokens=3, acceptance_length=2.0),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=16),
        expert=sim.ExpertOverrides(layers=4, n_routed_experts=64, num_experts_per_tok=8),
        admission_tier="structural_probe",
    )
    graph = _compile(spec, sim.DecodeRequest(bs=batch, ctx=4096))
    assert len(graph.nodes_by_rank) == 2
    local_rows = batch * (1 + 3) // 2
    for _, nodes in graph.nodes_by_rank:
        ops = {op.op_id: op for op in nodes}
        fused = ops["draft0.s0.l0.unpack"]
        assert fused.logical_attrs.enable_fused_mc2.value == 3
        assert fused.logical_outputs[0].shape == (local_rows, 4096)
        members = {member.op_id: member for member in fused.contraction_members}
        for name in ("gate_up", "swiglu", "down"):
            member = members[f"draft0.s0.l0.shared.{name}"]
            assert member.logical_inputs[0].shape[0] == member.logical_outputs[0].shape[0] == local_rows


def test_dspark_anchor_keeps_padded_tp_embedding_collective_consistent() -> None:
    """A seven-position DSpark query uses the eight-row capture bucket on TP4."""
    spec = _dspark()
    spec = replace(spec, speculation=replace(spec.speculation, proposal_tokens=7))
    sc = sim.resolve_scenario(spec, enforce_production_admission=False)
    aux = sc.model_spec.auxiliary.value
    draft = replace(aux.dspark.value, sample_from_anchor=Slot.of(True))
    aux = replace(aux, dspark=Slot.of(draft))
    sc = replace(sc, model_spec=replace(sc.model_spec, auxiliary=Slot.of(aux)))
    compiled = sim.compile_step(sim.resolve_step(sc, sim.DecodeRequest(bs=1, ctx=512)))
    assert compiled.physical_plan is not None and compiled.verified_program is not None
    compiled.physical_plan.validate_executable_abis()
    assert compiled.physical_plan.verify_work_conservation().value.is_clean
    ops = {n.op_id: n for n in compiled.verified_program.graph.nodes_by_rank[0][1]}
    assert ops["draft0.embedding"].logical_outputs[0].shape == (8, 5120)
    assert ops["draft0.embedding_allreduce"].logical_outputs[0].shape == (8, 5120)
    assert ops["draft0.s0.l0.attention.sp_gather_trim"].logical_outputs[0].shape == (7, 5120)
