# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Carry HCCL buffer sizes through clean-sheet A5/A3 SPMD sharding and Spine lowering."""
from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent import sim
from mindie_agent.sim.catalog.obligation_deriver import (
    ObligationDerivationContext,
    bind_logical_boundary,
    derive_source_ledger,
)
from mindie_agent.sim.frontend.attn_gqa import build_gqa_attention_layer
from mindie_agent.sim.frontend.common import (
    ExplainAccumulator,
    LayerBuildContext,
    ReplicaBuildContext,
    build_capture_declaration,
    build_step_capture_intent,
    default_kv_pool_num_blocks,
    emit_embedding_node,
    emit_final_norm_and_lm_head,
    resolve_dtype_code,
)
from mindie_agent.sim.frontend.driver import compile_logical_step, evaluate_compiled_step
from mindie_agent.sim.frontend.ffn_moe import build_ffn_layer
from mindie_agent.sim.frontend.spmd import (
    emit_dp_to_ep_dispatch,
    emit_ep_to_dp_combine,
    emit_scoped_tp_boundary,
    emit_spmd_close_sp,
    emit_spmd_entry_scatter,
    emit_spmd_post_ffn,
    emit_spmd_pre_attn,
    emit_spmd_pre_ffn,
    plan_spmd_sharding,
)
from mindie_agent.sim.hub.spine import CanonicalOriginSpine, ResolvedStepEnvironment
from mindie_agent.sim.ir.bindings import DTypeCode, canonical_sha256
from mindie_agent.sim.ir.conservation import StepBoundary, admit_logical_graph
from mindie_agent.sim.ir.hub_contracts import ResolvedAbiCapability
from mindie_agent.sim.ir.leaf_specs import CollectiveKernelSpec
from mindie_agent.sim.ir.logical_graph import (
    LogicalModelGraph,
    LogicalOpNode,
    SpeculativeContract,
)
from mindie_agent.sim.ir.op_contracts import SequenceLengthPair
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.collectives.moe_transport import bind_moe_transport_logical
from mindie_agent.sim.resolve.deployment import deployment_primitives, resolve_deployment
from mindie_agent.sim.resolve.step import ResolvedStep, resolve_step_request
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.runtime_contracts import RuntimeShardingOverrides, Software
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue

pytestmark = pytest.mark.tier0


def _compile_and_evaluate_spmd_graph(
    step: ResolvedStep,
) -> tuple[ResolvedStepEnvironment, PhysicalKernelPlan, EvaluatedOriginReceipt]:
    """Build a multi-replica clean-sheet graph with SPMD boundaries, admit, compile, and evaluate."""
    spmd_plan = plan_spmd_sharding(step)
    deployment = resolve_deployment(step.scenario)
    step_request = resolve_step_request(step)
    all_seq = tuple(v.q_len + v.context for v in step.request_views if not v.padding)
    pool_blocks = default_kv_pool_num_blocks(step.scenario, all_seq, step.allocator_block_size)
    capture_intent = build_step_capture_intent(step)

    ranked_nodes: list[tuple[int, tuple[LogicalOpNode, ...]]] = []
    for replica, views in sorted(dict(step_request.requests_by_replica).items()):
        q_lens = tuple(v.q_len for v in views)
        ctx_lens = tuple(v.context for v in views)
        seq_lens = tuple(q + c for q, c in zip(q_lens, ctx_lens, strict=True))
        active_tokens = sum(q_lens)
        rctx = ReplicaBuildContext(
            scenario=step.scenario,
            step=step,
            runtime=deployment.runtime, machine=deployment.contract.hardware, request_views=dict(step_request.requests_by_replica),
            model=deployment.contract.model,
            replica=replica,
            stage=0,
            role="decode",
            views=views,
            request_ids=tuple(v.request_id for v in views),
            active_tokens=active_tokens,
            padded_tokens=max(active_tokens, step.padded_tokens),
            logit_rows=len(views),
            q_lens=q_lens,
            context_lens=ctx_lens,
            seq_lens=seq_lens,
            sequence_pairs=tuple(
                SequenceLengthPair(q, c) for q, c in zip(q_lens, seq_lens, strict=True)
            ),
            act_dtype=resolve_dtype_code(step.scenario.quant.activation_dtype, DTypeCode.BF16),
            kv_dtype=resolve_dtype_code(step.scenario.quant.kv_cache_dtype, DTypeCode.BF16),
            index_dtype=DTypeCode.BF16,
            block_size=step.allocator_block_size,
            kernel_block_size=step.kernel_block_size,
            kv_pool_num_blocks=pool_blocks,
            capture_intent=capture_intent,
            capture_decl=build_capture_declaration(step, active_tokens, -1),
        )
        explain = ExplainAccumulator()
        nodes: list[LogicalOpNode] = []
        emb, hidden = emit_embedding_node(rctx, explain)
        nodes.append(emb)
        if spmd_plan.sp_enabled:
            sc_nodes, hidden = emit_spmd_entry_scatter(
                rctx, hidden, prefix="entry", plan=spmd_plan, explain=explain,
            )
            nodes.extend(sc_nodes)
            pre_nodes, hidden = emit_spmd_pre_attn(
                rctx, hidden, layer_idx=0, prefix="s0.l0", plan=spmd_plan, explain=explain,
            )
            nodes.extend(pre_nodes)

        lctx = LayerBuildContext(rctx, 0, rctx.model.layer_plans[0], 0, "s0.l0")
        attn_nodes, attn_out = build_gqa_attention_layer(lctx, hidden, explain)
        nodes.extend(attn_nodes)
        if spmd_plan.scoped_domain("mlp").present:
            pre_mlp, mlp_in = emit_spmd_pre_ffn(
                lctx, attn_out, layer_idx=0, prefix="s0.l0", plan=spmd_plan, explain=explain,
            )
            post_mlp, attn_out = emit_spmd_post_ffn(
                lctx, mlp_in, layer_idx=0, prefix="s0.l0", plan=spmd_plan, explain=explain,
            )
            nodes.extend((*pre_mlp, *post_mlp))
        ffn_nodes, hidden_out = build_ffn_layer(lctx, attn_out, hidden, explain)
        nodes.extend(ffn_nodes)
        if spmd_plan.sp_enabled:
            post_sp, hidden_out = emit_spmd_post_ffn(
                lctx, hidden_out, layer_idx=0, prefix="s0.l0",
                plan=replace(spmd_plan, tp_comm_mode="flashcomm1_sp"), explain=explain,
            )
            close_sp, hidden_out = emit_spmd_close_sp(
                rctx, hidden_out, prefix="exit", plan=spmd_plan, explain=explain,
            )
            nodes.extend((*post_sp, *close_sp))
        if spmd_plan.scoped_domain("lm_head").present:
            lm_in, h_lm = emit_scoped_tp_boundary(
                rctx, hidden_out, scope="lm_head", direction="enter", layer_idx=-1,
                prefix="exit", plan=spmd_plan, explain=explain,
            )
            lm_out, hidden_out = emit_scoped_tp_boundary(
                rctx, h_lm, scope="lm_head", direction="exit", layer_idx=-1,
                prefix="exit", plan=spmd_plan, explain=explain,
            )
            nodes.extend((*lm_in, *lm_out))
        exit_nodes, _ = emit_final_norm_and_lm_head(rctx, hidden_out, explain)
        nodes.extend(exit_nodes)
        ranked_nodes.append((replica, tuple(nodes)))

    spine = CanonicalOriginSpine(
        deployment.as_case(), primitive_table=Slot.of(deployment_primitives(step.scenario)), resource_fusion=False,
    )
    env = spine.resolve_environment(step_request, scenario=deployment.contract)
    par = deployment.runtime.parallel
    placement = deployment.contract.hardware.validate_placement(par)
    groups: list[tuple[int, ...]] = []
    seen: set[int] = set()
    for rep in range(par.external_dp * par.dp):
        for stg in range(par.pp):
            for lane, rank in enumerate(placement.stage_ranks(rep, stg)):
                if rank not in seen:
                    grp = tuple(map(int, placement.ep_group_ranks(rep, stg, lane=lane)))
                    seen.update(grp)
                    groups.append(grp)
    topo = par.resolve_topology(
        sp=spmd_plan.sp_enabled,
        rank_table=tuple(groups),
        pp_layer_partition=step.scenario.parallel.pp_layer_partition,
    )
    req = step_request
    batch = sum(len(v) for v in dict(step_request.requests_by_replica).values())
    raw_graph = LogicalModelGraph(
        model_id=deployment.contract.model.name,
        checkpoint_quant=env.checkpoint_quant,
        parallel=topo,
        phase="decode",
        role="colocated",
        batch_size=batch,
        prompt_tokens=req.tokens,
        context_tokens=req.context,
        speculative=SpeculativeContract("none", 0, 1.0),
        nodes_by_rank=tuple(ranked_nodes),
        lowering_binding_sha256=canonical_sha256((
            req, env.quant_plan_digest, env.lowering_plan_digest, env.feature_plan,
        )),
    )
    boundary = StepBoundary(req.phase, req.tokens, req.context, batch, req.scope)
    src_ctx = replace(ObligationDerivationContext.from_runtime(deployment.runtime), sample_prefill_logits=True)
    ledger_req = replace(req, requests=(), requests_by_replica=tuple(sorted(dict(step_request.requests_by_replica).items())))
    ledger = derive_source_ledger(deployment.contract.model, env.checkpoint_quant, src_ctx, ledger_req, boundary)
    bound_graph = bind_logical_boundary(raw_graph, deployment.contract.model, src_ctx, ledger_req, boundary)
    verified = admit_logical_graph(bound_graph, ledger, materialized_boundary=True)
    physical_plan = spine.compile_logical_program(
        verified, environment=env, request=req, request_views=dict(step_request.requests_by_replica), resource_fusion=False,
    )
    physical_plan.validate_executable_abis()
    assert physical_plan.verify_work_conservation().value.is_clean
    receipt = spine.evaluate(physical_plan, req.scope)
    return env, physical_plan, receipt


@pytest.mark.parametrize(
    ("model", "num_devices", "parallel", "quant", "layers", "bs", "group_width", "axis", "use_spmd", "expected_kinds"),
    [
        (
            "qwen3-32b", 4, sim.ParallelSpec(tp=4, sp=True), "bf16", 1, 4, 4, "tp", True,
            {"allgather", "reduce_scatter", "allreduce"},
        ),
        (
            "qwen3-32b", 4, sim.ParallelSpec(tp=4, sp=True), "bf16", 1, 5, 4, "tp", True,
            {"allgather", "reduce_scatter", "allreduce"},
        ),
        (
            "qwen3-32b", 8, sim.ParallelSpec(tp=8, sp=True), "bf16", 1, 8, 8, "tp", True,
            {"allgather", "reduce_scatter", "allreduce"},
        ),
        (
            "deepseek-v3.2", 8, sim.ParallelSpec(tp=8, ep=8), "fp8", 4, 4, 8, "tp", False,
            {"allreduce"},
        ),
        (
            "qwen3-30b-a3b", 4, sim.ParallelSpec(dp=2, tp=2, ep=4), "bf16", 1, 4, 2, "tp", False,
            {"allreduce"},
        ),
        (
            "qwen3-32b", 4, sim.ParallelSpec(tp=1, dp=4, scoped_tp=(("mlp", 4),)), "bf16", 1, 8, 4, "local_tp", True,
            {"allgather", "reduce_scatter"},
        ),
    ],
)
def test_a5_model_step_counts_collective_buffers_and_wire_bytes(
    model: str,
    num_devices: int,
    parallel: sim.ParallelSpec,
    quant: str,
    layers: int,
    bs: int,
    group_width: int,
    axis: str,
    use_spmd: bool,
    expected_kinds: set[str],
) -> None:
    spec = sim.SimulationSpec(
        model=model,
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=num_devices),
        parallel=parallel,
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant=quant, graph_capture="eager"),
        expert=sim.ExpertOverrides(layers=layers),
        admission_tier="counterfactual_hypothesis",
    )
    step = sim.resolve_step(sim.resolve_scenario(spec), sim.DecodeRequest(bs=bs, ctx=16))
    if use_spmd:
        env, plan, receipt = _compile_and_evaluate_spmd_graph(step)
    else:
        compiled = evaluate_compiled_step(compile_logical_step(step))
        env = compiled.environment
        plan = compiled.physical_plan
        receipt = compiled.evaluated_origin.value
        plan.validate_executable_abis()
        assert plan.verify_work_conservation().value.is_clean

    evaluated = {kernel.occurrence_key: kernel for kernel in receipt.kernels}
    assert env.hardware.fabric.value.ranks_per_node == 8

    collectives = [
        (op, op.spec) for op in dict(plan.kernels_by_rank)[0]
        if isinstance(op.spec, CollectiveKernelSpec)
        and op.hccl_group.present
        and op.hccl_group.value.group_id.startswith(f"{axis}:")
        and op.spec.collective in {"allgather", "reduce_scatter", "allreduce"}
    ]
    assert expected_kinds <= {spec_i.collective for _, spec_i in collectives}

    for op, spec_i in collectives:
        kind = spec_i.collective
        group = op.hccl_group.value
        assert group.ranks == tuple(range(group_width))
        assert group.transport == "HCCS"
        assert group.fabric_tier == "d2d_intra_node"
        local_in, = op.inputs
        local_out, = op.outputs
        kernel = evaluated[op.occurrence_key]
        if kind == "allgather":
            assert local_out.payload_bytes == group_width * local_in.payload_bytes
            expected_wire = (group_width - 1) * local_in.payload_bytes
            assert spec_i.payload_bytes in {local_in.payload_bytes, expected_wire}
        elif kind == "reduce_scatter":
            padded_full_bytes = group_width * local_out.payload_bytes
            assert local_in.payload_bytes <= padded_full_bytes
            expected_wire = (group_width - 1) * local_out.payload_bytes
            assert spec_i.payload_bytes == padded_full_bytes
        else:
            assert local_in.payload_bytes == local_out.payload_bytes
            expected_wire = 2 * (group_width - 1) * (local_in.payload_bytes // group_width)
            assert spec_i.payload_bytes == local_in.payload_bytes
        assert kernel.link_bytes == expected_wire
        assert 0 <= kernel.l_star_us <= kernel.duration_us


def test_a3_ep_alltoall_and_mc2_transport_compile_and_evaluate() -> None:
    """Verify A3 MoE w8a8 EP dispatch/combine lowers to real HCCL AllToAll and MC2 ABIs."""
    a2a_spec = sim.SimulationSpec(
        model="qwen3-30b-a3b",
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=2, dp=2, ep=4),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="w8a8", graph_capture="eager", moe_comm_mode="alltoall", fused_mc2=0),
        expert=sim.ExpertOverrides(layers=1),
        admission_tier="counterfactual_hypothesis",
    )
    a2a_compiled = evaluate_compiled_step(
        compile_logical_step(sim.resolve_step(sim.resolve_scenario(a2a_spec), sim.DecodeRequest(bs=4, ctx=16)))
    )
    a2a_plan = a2a_compiled.physical_plan
    a2a_plan.validate_executable_abis()
    assert a2a_plan.verify_work_conservation().value.is_clean
    a2a_eval = {k.occurrence_key: k for k in a2a_compiled.evaluated_origin.value.kernels}
    for _, ops in a2a_plan.kernels_by_rank:
        by_id = {op.occurrence_key[-1]: op for op in ops}
        dispatch = by_id["s0.l0.dispatch"]
        combine = by_id["s0.l0.combine"]
        expert_up = by_id["s0.l0.expert_down_quant"]
        expert_down = by_id["s0.l0.expert_down"]
        assert dispatch.abi_binding.abi_id == "hcom_alltoall"
        assert combine.abi_binding.abi_id == "hcom_alltoall"
        assert expert_up.abi_binding.abi_id.startswith("aclnnGroupedMatmul")
        assert expert_down.abi_binding.abi_id.startswith("aclnnGroupedMatmul")
        assert a2a_eval[dispatch.occurrence_key].link_bytes > 0
        assert a2a_eval[combine.occurrence_key].link_bytes > 0
        assert 0 <= a2a_eval[dispatch.occurrence_key].l_star_us <= a2a_eval[dispatch.occurrence_key].duration_us

    mc2_spec = a2a_spec.with_opt(moe_comm_mode="mc2", fused_mc2=0)
    mc2_compiled = evaluate_compiled_step(
        compile_logical_step(sim.resolve_step(sim.resolve_scenario(mc2_spec), sim.DecodeRequest(bs=4, ctx=16)))
    )
    mc2_plan = mc2_compiled.physical_plan
    mc2_plan.validate_executable_abis()
    assert mc2_plan.verify_work_conservation().value.is_clean
    mc2_eval = {k.occurrence_key: k for k in mc2_compiled.evaluated_origin.value.kernels}
    mc2_by_id = {op.occurrence_key[-1]: op for op in dict(mc2_plan.kernels_by_rank)[0]}
    assert mc2_by_id["s0.l0.dispatch"].abi_binding.abi_id == "aclnnMoeDistributeDispatchV2"
    assert mc2_by_id["s0.l0.unpack"].abi_binding.abi_id == "aclnnMoeDistributeCombineV2"
    assert mc2_eval[mc2_by_id["s0.l0.dispatch"].occurrence_key].link_bytes > 0
    assert mc2_eval[mc2_by_id["s0.l0.unpack"].occurrence_key].link_bytes > 0


def test_moe_transport_binding_and_spmd_dp_ep_contracts() -> None:
    """Verify retained moe_transport ABI binding pairs cleanly with SPMD DP->EP transitions."""
    spec = sim.SimulationSpec(
        model="qwen3-30b-a3b",
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=2, dp=2, ep=4),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager", moe_comm_mode="alltoall", fused_mc2=0),
        expert=sim.ExpertOverrides(layers=1),
        admission_tier="counterfactual_hypothesis",
    )
    step = sim.resolve_step(sim.resolve_scenario(spec), sim.DecodeRequest(bs=2, ctx=16))
    plan = plan_spmd_sharding(step)
    deployment = resolve_deployment(step.scenario)
    step_request = resolve_step_request(step)
    views = dict(step_request.requests_by_replica)[0]
    q_lens = tuple(v.q_len for v in views)
    ctx_lens = tuple(v.context for v in views)
    seq_lens = tuple(q + c for q, c in zip(q_lens, ctx_lens, strict=True))
    rctx = ReplicaBuildContext(
        scenario=step.scenario, step=step, runtime=deployment.runtime, machine=deployment.contract.hardware, request_views=dict(step_request.requests_by_replica), model=deployment.contract.model, replica=0, stage=0,
        role="decode", views=views, request_ids=tuple(v.request_id for v in views),
        active_tokens=sum(q_lens), padded_tokens=max(sum(q_lens), step.padded_tokens), logit_rows=len(views),
        q_lens=q_lens, context_lens=ctx_lens, seq_lens=seq_lens,
        sequence_pairs=tuple(SequenceLengthPair(q, c) for q, c in zip(q_lens, seq_lens, strict=True)),
        act_dtype=DTypeCode.BF16, kv_dtype=DTypeCode.BF16, index_dtype=DTypeCode.BF16,
        block_size=step.allocator_block_size, kernel_block_size=step.kernel_block_size,
        kv_pool_num_blocks=default_kv_pool_num_blocks(step.scenario, seq_lens, step.allocator_block_size),
        capture_intent=build_step_capture_intent(step),
        capture_decl=build_capture_declaration(step, sum(q_lens), 0),
    )
    x = TensorValue("s0.l0.norm2", DTypeCode.BF16, TensorLayout.contiguous((2, rctx.model.hidden_size)), "output", layout_kind="ND")
    disp_nodes, x_disp = emit_dp_to_ep_dispatch(rctx, x, layer_idx=0, prefix="s0.l0", plan=plan)
    comb_nodes, x_comb = emit_ep_to_dp_combine(rctx, x_disp, layer_idx=0, prefix="s0.l0", plan=plan)
    assert disp_nodes[0].semantic_kind == "alltoall"
    assert comb_nodes[0].semantic_kind == "alltoall"
    assert x_comb.layout.shape == (2, rctx.model.hidden_size)

    abi = ResolvedAbiCapability(
        implementation_id="hcom_alltoall",
        aclnn_symbol="hcom_alltoall",
        abi_available=True,
        fallback_reason=EMPTY_SLOT,
        launch_path="hccl",
        binding_origin="stack_policy",
        comm_quant_mode=EMPTY_SLOT,
        abi_id="hcom_alltoall",
    )
    bound_none = bind_moe_transport_logical(disp_nodes[0], Software(), abi)
    assert bound_none.moe_dispatch_quantization == "none"
    assert bound_none.comm_quant_mode == "default"

    quant_abi = replace(abi, comm_quant_mode=Slot.of(1))
    quant_node = replace(disp_nodes[0], quant=replace(disp_nodes[0].quant, comm_quant_mode=Slot.of("1")))
    quant_runtime = Software(sharding_overrides=RuntimeShardingOverrides(moe_dispatch_quantization="routed_expert"))
    bound_quant = bind_moe_transport_logical(quant_node, quant_runtime, quant_abi)
    assert bound_quant.moe_dispatch_quantization == "routed_expert"
    assert bound_quant.comm_quant_mode == 1

    with pytest.raises(ModelingError, match="moe_transport_quant_mode_mismatch"):
        bind_moe_transport_logical(quant_node, Software(), abi)


def test_local_tp_logits_gemm_emits_sharded_tensor_outputs_contract() -> None:
    """Verify scoped_tp lm_head boundaries compile with clean ABI and work conservation."""
    spec = sim.SimulationSpec(
        model="qwen3-32b",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(tp=1, dp=4, scoped_tp=(("lm_head", 4),)),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager"),
        expert=sim.ExpertOverrides(layers=1),
        admission_tier="counterfactual_hypothesis",
    )
    step = sim.resolve_step(sim.resolve_scenario(spec), sim.DecodeRequest(bs=8, ctx=16))
    _, plan, receipt = _compile_and_evaluate_spmd_graph(step)
    evaluated = {kernel.occurrence_key: kernel for kernel in receipt.kernels}
    ops_rank0 = dict(plan.kernels_by_rank)[0]
    local_colls = [
        (op, op.spec) for op in ops_rank0
        if isinstance(op.spec, CollectiveKernelSpec)
        and op.hccl_group.present
        and op.hccl_group.value.group_id == "local_tp:0,1,2,3"
    ]
    assert {spec_i.collective for _, spec_i in local_colls} == {"allgather", "reduce_scatter"}
    for op, _ in local_colls:
        k = evaluated[op.occurrence_key]
        assert k.link_bytes > 0
        assert 0 <= k.l_star_us <= k.duration_us
    assert any(op.occurrence_key[-1] == "lm_head" for op in ops_rank0)
