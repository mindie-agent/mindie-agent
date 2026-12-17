# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""MoE dispatch consumes one TP shard and restores the layer's input partition."""
from __future__ import annotations

import mindie_agent.sim as sim
import pytest
from mindie_agent.sim.frontend.driver import build_logical_graph, compile_logical_step
from mindie_agent.sim.frontend.ffn_moe_comm import resolve_eplb_slot_geometry
from mindie_agent.sim.frontend.spmd import plan_spmd_sharding
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.prediction.collectives.moe_transport import resolve_ep_token_partition
from mindie_agent.sim.resolve.step import ResolvedStep
from mindie_agent.sim.schema.workload import RequestView
from mindie_agent.sim.spec.validation import MoeCommModeKind

pytestmark = pytest.mark.tier0


def _moe_step(
    bs: int, *, model: str = "gemma-4-26b-a4b", mode: MoeCommModeKind = "auto",
    fc1: bool = False, capture: tuple[int, ...] = (),
) -> ResolvedStep:
    spec = sim.SimulationSpec(
        model=model,
        hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=4),
        parallel=sim.ParallelSpec(dp=1, tp=2, ep=2, pp=2, sp=fc1),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="bf16", flashcomm1=fc1, force_eplb=True, moe_comm_mode=mode),
        expert=sim.ExpertOverrides(layers=6), admission_tier="counterfactual_hypothesis",
    )
    if capture:
        spec = spec.with_opt(graph_capture="full_decode_only", cudagraph_capture_sizes=capture)
    return sim.resolve_step(
        sim.resolve_scenario(spec, enforce_production_admission=False), sim.DecodeRequest(bs=bs, ctx=320),
    )


def _layer(nodes: tuple[LogicalOpNode, ...], layer: int) -> dict[str, LogicalOpNode]:
    return {n.op_id.removeprefix(f"s{n.stage}.l{layer}."): n for n in nodes if n.layer_idx == layer}


def test_a3_single_row_tp4_keeps_the_valid_fp32_router_lane_as_a_view() -> None:
    spec = sim.SimulationSpec(
        model="gemma-4-26b-a4b", hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, ep=4), env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="bf16"), expert=sim.ExpertOverrides(layers=1),
        admission_tier="structural_probe",
    )
    step = sim.resolve_step(sim.resolve_scenario(spec), sim.DecodeRequest(bs=1, ctx=512))
    compiled = compile_logical_step(step)
    layer = _layer(compiled.verified_program.graph.nodes_by_rank[0][1], 0)
    logits, view = layer["router"], layer["moe_sp_logits_view"]
    assert logits.logical_outputs[0].dtype == DTypeCode.FP32
    assert view.input_producers == ((0, logits.op_id, logits.logical_outputs[0].name),)
    # One item and four equal TP chunks need three tail rows, even
    # though the local output of the padded allocation is a one-row view.
    assert view.padding_plan.value.pad_after == 3
    assert view.padding_plan.value.local_valid_extent.value == 1
    assert view.logical_outputs[0].shape == (1, 128)
    assert view.logical_outputs[0].dtype == DTypeCode.FP32
    assert view.ports.alias_of.value == NodeId(logits.op_id)
    assert tuple(s.elements for s in view.sharding.shard_sizes) == (128, 0, 0, 0)
    assert all(k.occurrence_key[-1] != view.op_id for k in compiled.physical_plan.kernels_by_rank[0][1])


def test_a5_glm_pp2_router_padding_preserves_fp32_and_two_valid_rows() -> None:
    spec = sim.SimulationSpec(
        model="glm-5.3", hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=8),
        parallel=sim.ParallelSpec(tp=4, ep=4, pp=2, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="w8a8_mxfp8", kv_cache_dtype="bf16"),
        expert=sim.ExpertOverrides(layers=8), admission_tier="structural_probe",
    )
    scenario = sim.resolve_scenario(spec, enforce_production_admission=False)
    compiled = compile_logical_step(sim.resolve_step(scenario, sim.DecodeRequest(bs=2, ctx=1024)))
    layer = _layer(dict(compiled.verified_program.graph.nodes_by_rank)[0], 3)
    logits, view = layer["router"], layer["moe_sp_logits_view"]
    assert logits.logical_outputs[0].shape == (2, 256)
    assert logits.logical_outputs[0].dtype == DTypeCode.FP32
    assert view.padding_plan.value.pad_after == 2
    assert view.padding_plan.value.local_valid_extent.value == 1
    assert tuple(s.elements for s in view.sharding.shard_sizes) == (256, 256, 0, 0)
    assert view.ports.alias_of.value == NodeId(logits.op_id)
    assert view.logical_outputs[0].dtype == DTypeCode.FP32
    assert all(k.occurrence_key[-1] != view.op_id for k in dict(compiled.physical_plan.kernels_by_rank)[0])


def test_pp_mc2_gathers_combined_rows_in_the_local_stage_before_post_norm() -> None:
    step = _moe_step(2)
    plan = plan_spmd_sharding(step)
    assert plan.tp_comm_mode == "allreduce" and plan.flashcomm1_enabled and not plan.sp_enabled
    compiled = compile_logical_step(step)
    compiled.physical_plan.validate_executable_abis()
    (_, nodes), = compiled.verified_program.graph.nodes_by_rank
    assert sum(n.op_id.endswith(".moe_sp_gather") for n in nodes) == 6
    for layer in range(6):
        ops = _layer(nodes, layer)
        stage = ops["router"].stage
        group = (0, 1) if stage == 0 else (2, 3)
        shard, logits = ops["moe_sp_input_view"], ops["moe_sp_logits_view"]
        assert shard.sharding.group_ranks == logits.sharding.group_ranks == group
        assert shard.data_deps == (ops["pre_experts_norm"].op_id,)
        assert logits.data_deps == (ops["router"].op_id,)
        assert shard.logical_inputs[0].shape == (2, 2816)
        assert logits.logical_inputs[0].shape == (2, 128)
        assert logits.logical_outputs[0].shape == ops["select_expert_logits"].logical_inputs[0].shape == (1, 128)
        assert ops["dispatch"].execution.transport.value.mc2_phase.present
        assert shard.logical_outputs[0].shape == ops["dispatch"].logical_inputs[0].shape == (1, 2816)
        combine, gather, norm = ops["unpack"], ops["moe_sp_gather"], ops["post_experts_norm"]
        assert gather.semantic_kind == "allgather" and gather.sharding.group_ranks == group
        assert gather.input_producers == ((0, combine.op_id, combine.logical_outputs[0].name),)
        assert combine.logical_outputs[0].shape == gather.logical_inputs[0].shape == (1, 2816)
        assert gather.logical_outputs[0].shape == norm.logical_inputs[0].shape == (2, 2816)
        assert norm.input_producers == ((0, gather.op_id, gather.logical_outputs[0].name),)
        assert "moe_sp_trim" not in ops


@pytest.mark.parametrize("mode", ["mc2", "alltoall"])
@pytest.mark.parametrize(("bs", "valid"), [(1, (1, 0)), (3, (2, 1))])
def test_pp_moe_masks_the_partial_tp_shard_and_trims_the_gather(
    mode: MoeCommModeKind, bs: int, valid: tuple[int, int],
) -> None:
    step = _moe_step(bs, mode=mode)
    ops = _layer(build_logical_graph(step).nodes_by_rank[0][1], 5)
    local = (bs + 1) // 2
    for name, width in (("moe_sp_input_view", 2816), ("moe_sp_logits_view", 128)):
        shard = ops[name]
        assert shard.logical_inputs[0].shape == (bs, width)
        assert shard.logical_outputs[0].shape == (local, width)
        assert shard.padding_plan.value.pad_after == 1
        assert tuple((s.rank, s.elements) for s in shard.sharding.shard_sizes) == (
            (2, valid[0] * width), (3, valid[1] * width),
        )
    if mode == "alltoall":
        assert ops["combine"].semantic_kind == "alltoall"
        assert ops["unpack"].logical_inputs[0].shape == (local * 8, 2816)
    gather, trim = ops["moe_sp_gather"], ops["moe_sp_trim"]
    assert ops["unpack"].logical_outputs[0].shape == gather.logical_inputs[0].shape == (local, 2816)
    assert gather.logical_outputs[0].shape == (2 * local, 2816)
    assert trim.data_deps == (gather.op_id,) and trim.semantic_kind == "view"
    assert trim.logical_outputs[0].shape == (bs, 2816)
    assert ops["post_experts_norm"].data_deps == (trim.op_id,)


def test_mc2_capture_pads_only_the_short_local_tp_chunk() -> None:
    step = _moe_step(3, mode="mc2", capture=(8,))
    compiled = compile_logical_step(step)
    compiled.physical_plan.validate_executable_abis()
    ops = _layer(compiled.verified_program.graph.nodes_by_rank[0][1], 5)
    route = ops["expert_up"].execution.moe.routing_realization.value
    for name, width in (("moe_sp_input_view", 2816), ("moe_sp_logits_view", 128)):
        shard = ops[name]
        assert shard.padding_plan.value.local_valid_extent.value == 3
        assert shard.ports.target_layout.value.storage_shape.value == (4, width)
        assert shard.ports.materialization.value == "cat_zeros"
        assert shard.logical_inputs[1].shape == (1, width)
        cat, = (k for k in dict(compiled.physical_plan.kernels_by_rank)[2] if k.occurrence_key[-1] == shard.op_id)
        assert cat.abi_binding.aclnn_symbol == "aclnnCat"
        assert cat.abi_binding.device_kernel_expansion == ("ConcatD",)
        x, zero = cat.input_ports
        assert zero.producer_kind == "external_boundary" and not zero.producer_op_id
        assert x.logical_shape == (3, width) and zero.logical_shape == (1, width)
        assert x.dtype == zero.dtype == cat.output_ports[0].dtype == shard.logical_inputs[0].dtype
        assert cat.output_ports[0].logical_shape == (4, width)
    assert compiled.physical_plan.verify_work_conservation().value.is_clean
    assert route.source_valid_tokens == (3, 0)
    assert route.source_allocated_tokens == (4, 4)
    assert route.uniform_source_assignments == (24, 0)
    assert ops["moe_sp_gather"].logical_outputs[0].shape == (8, 2816)
    assert ops["moe_sp_trim"].logical_outputs[0].shape == (3, 2816)


@pytest.mark.parametrize("sku", ["Ascend910_9382", "Ascend950DT_9582"])
def test_mc2_large_local_shortfall_pads_fp32_router_logits_only_to_the_chunk(sku: str) -> None:
    spec = sim.SimulationSpec(
        model="gemma-4-26b-a4b", hardware=sim.HardwareTarget(sku=sku, num_devices=4),
        parallel=sim.ParallelSpec(tp=4, ep=4), env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="bf16", moe_comm_mode="mc2"),
        expert=sim.ExpertOverrides(layers=1), admission_tier="counterfactual_hypothesis",
    ).with_opt(graph_capture="full_decode_only", cudagraph_capture_sizes=(32,))
    scenario = sim.resolve_scenario(spec, enforce_production_admission=False)
    compiled = compile_logical_step(sim.resolve_step(scenario, sim.DecodeRequest(bs=1, ctx=512)))
    ops = _layer(compiled.verified_program.graph.nodes_by_rank[0][1], 0)
    view = ops["moe_sp_logits_view"]
    assert view.padding_plan.value.pad_after == 31
    assert view.ports.target_layout.value.storage_shape.value == (8, 128)
    pad, = (k for k in compiled.physical_plan.kernels_by_rank[0][1] if k.occurrence_key[-1] == view.op_id)
    assert pad.abi_binding.aclnn_symbol == "aclnnConstantPadNd"
    # The A5 manifest carries a single visible PadV3, A3 also records MemSet.
    expected = ("PadV3",) if sku == "Ascend950DT_9582" else ("MemSet", "PadV3")
    assert pad.abi_binding.device_kernel_expansion == expected
    assert pad.input_ports[0].producer_op_id == ops["router"].op_id
    assert pad.input_ports[0].dtype == pad.output_ports[0].dtype == DTypeCode.FP32
    assert pad.input_ports[0].logical_shape == (1, 128)
    assert pad.output_ports[0].logical_shape == (8, 128)


def test_pp_flashcomm1_keeps_local_rows_and_only_undoes_capture_padding() -> None:
    step = _moe_step(3, model="deepseek-v3.2", mode="mc2", fc1=True, capture=(8,))
    assert plan_spmd_sharding(step).tp_comm_mode == "flashcomm1_sp"
    compiled = compile_logical_step(step)
    compiled.physical_plan.validate_executable_abis()
    assert compiled.physical_plan.verify_work_conservation().value.is_clean
    ops = _layer(compiled.verified_program.graph.nodes_by_rank[0][1], 5)
    assert not any(name.startswith("moe_sp_") for name in ops)
    assert ops["sp_post_attn_reduce_scatter"].logical_outputs[0].shape == (2, 7168)
    for name, width in (("moe_input_pad", 7168), ("moe_logits_pad", 256)):
        pad = ops[name]
        assert pad.logical_inputs[0].shape == (2, width)
        assert pad.logical_outputs[0].shape == (4, width)
        assert pad.padding_plan.value.pad_after == 2
    logits_pad, = (
        k for k in dict(compiled.physical_plan.kernels_by_rank)[2]
        if k.occurrence_key[-1] == ops["moe_logits_pad"].op_id
    )
    assert logits_pad.abi_binding.aclnn_symbol == "aclnnConstantPadNd"
    assert logits_pad.abi_binding.device_kernel_expansion == ("MemSet", "PadV3")
    assert logits_pad.input_ports[0].producer_op_id == ops["router"].op_id
    assert logits_pad.input_ports[0].dtype == logits_pad.output_ports[0].dtype == DTypeCode.FP32
    assert logits_pad.input_ports[0].logical_shape == (2, 256)
    assert logits_pad.output_ports[0].logical_shape == (4, 256)
    assert ops["unpack"].logical_outputs[0].shape == (4, 7168)
    route = ops["expert_up"].execution.moe.routing_realization.value
    assert route.source_valid_tokens == (2, 1)
    assert route.source_allocated_tokens == (4, 4)
    assert route.uniform_source_assignments == (16, 8)
    trim = ops["moe_runner_trim"]
    assert trim.data_deps == (ops["unpack"].op_id,) and trim.logical_outputs[0].shape == (2, 7168)
    assert trim.op_id in ops["join"].data_deps


def test_skewed_dp_replica_uses_its_own_leading_tp_lane() -> None:
    partition = resolve_ep_token_partition(
        ep=4, dp=2, tp=2, replica=1, active_tokens=5, capture_padded_tokens=8,
        views_by_replica={
            0: (RequestView("r0", 1, 0, True, "prefill"),),
            1: (RequestView("r1", 5, 0, True, "prefill"),),
        },
    )
    assert partition.valid_rows_by_rank == (1, 0, 4, 1)
    assert partition.allocated_rows_by_rank == (1, 1, 4, 4)
    assert partition.global_valid_tokens == 6
    assert partition.local_allocated_tokens == partition.local_valid_tokens == 4


def test_nonzero_replica_owns_the_same_ep_rank_for_expert_weights_and_megamoe() -> None:
    spec = sim.SimulationSpec(
        model="qwen3.5-35b-a3b", hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(dp=2, tp=2, ep=4),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager", fused_mc2=2),
        expert=sim.ExpertOverrides(layers=2), admission_tier="counterfactual_hypothesis",
    )
    scenario = sim.resolve_scenario(spec, enforce_production_admission=False)
    step = sim.resolve_step(scenario, sim.DecodeRequest(bs=4, ctx=256))
    graph = build_logical_graph(step)
    plan = graph.deployment.contract.model.layer_plans[0]
    slots = resolve_eplb_slot_geometry(plan, scenario.parallel, 1, force_eplb_mode="off")
    per_owner = plan.num_experts // 4
    assert slots.local_expert_ids == tuple(range(2 * per_owner, 3 * per_owner))
    fused = _layer(dict(graph.nodes_by_rank)[1], 0)["unpack"]
    assert fused.semantic_kind == "megamoe"
    assert fused.execution.moe.megamoe_geometry.value.base.ep_rank.value == 2
