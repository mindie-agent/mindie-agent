# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock unit, conservation-admission, and real-spine tests for ``sim.frontend.spmd``."""
from __future__ import annotations

from dataclasses import replace
from typing import Literal

import mindie_agent.sim as sim
import pytest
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
from mindie_agent.sim.frontend.ffn_moe import build_ffn_layer
from mindie_agent.sim.frontend.spmd import (
    CP_WEIGHT_STREAM,
    emit_dcp_output_exchange_and_lse_merge,
    emit_dcp_query_exchange,
    emit_dcp_sharded_indexer_comm,
    emit_dp_to_ep_dispatch,
    emit_ep_to_dp_combine,
    emit_pcp_hidden_gather_restore,
    emit_pcp_kv_allgather,
    emit_pp_boundary,
    emit_scoped_tp_boundary,
    emit_spmd_close_sp,
    emit_spmd_entry_scatter,
    emit_spmd_post_attn,
    emit_spmd_post_ffn,
    emit_spmd_pre_attn,
    emit_spmd_pre_ffn,
    plan_spmd_sharding,
    sharded_fused_sort_eligible,
)
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DTypeCode, canonical_sha256
from mindie_agent.sim.ir.conservation import StepBoundary, admit_logical_graph
from mindie_agent.sim.ir.logical_graph import (
    LogicalModelGraph,
    LogicalOpNode,
    LogicalRole,
    SpeculativeContract,
)
from mindie_agent.sim.ir.op_contracts import SequenceLengthPair
from mindie_agent.sim.ir.provenance import EMPTY_PROVENANCE
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.resolve.deployment import (
    Deployment,
    deployment_primitives,
    resolve_deployment,
)
from mindie_agent.sim.resolve.step import ResolvedStep, resolve_step_request
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue

pytestmark = pytest.mark.tier0


def _make_replica_ctx(step: ResolvedStep, replica: int = 0) -> tuple[ReplicaBuildContext, Deployment]:
    deployment = resolve_deployment(step.scenario)
    step_request = resolve_step_request(step)
    views = dict(step_request.requests_by_replica)[replica]
    q_lens = tuple(v.q_len for v in views)
    ctx_lens = tuple(v.context for v in views)
    seq_lens = tuple(q + c for q, c in zip(q_lens, ctx_lens, strict=True))
    active_tokens = sum(q_lens)
    act_dtype = resolve_dtype_code(step.scenario.quant.activation_dtype, DTypeCode.BF16)
    kv_dtype = resolve_dtype_code(step.scenario.quant.kv_cache_dtype, DTypeCode.BF16)
    idx_dtype = resolve_dtype_code(step.scenario.quant.indexer_kv_dtype, DTypeCode.BF16)
    role: LogicalRole = "prefill" if step.phase == "prefill" else ("verify" if step.phase == "verify" else "decode")
    rctx = ReplicaBuildContext(
        scenario=step.scenario, step=step, runtime=deployment.runtime, machine=deployment.contract.hardware, request_views=dict(step_request.requests_by_replica), model=deployment.contract.model,
        replica=replica, stage=0, role=role, views=views,
        request_ids=tuple(v.request_id for v in views), active_tokens=active_tokens,
        padded_tokens=max(active_tokens, step.padded_tokens), logit_rows=max(1, len(views)),
        q_lens=q_lens, context_lens=ctx_lens, seq_lens=seq_lens,
        sequence_pairs=tuple(SequenceLengthPair(q, c) for q, c in zip(q_lens, seq_lens, strict=True)),
        act_dtype=act_dtype, kv_dtype=kv_dtype, index_dtype=idx_dtype,
        block_size=step.allocator_block_size, kernel_block_size=step.kernel_block_size,
        kv_pool_num_blocks=default_kv_pool_num_blocks(step.scenario, seq_lens, step.allocator_block_size),
        capture_intent=build_step_capture_intent(step),
        capture_decl=build_capture_declaration(step, active_tokens, -1),
    )
    return rctx, deployment


def _hidden_tensor(rows: int, cols: int, dtype: DTypeCode = DTypeCode.BF16, producer: str = "embedding") -> TensorValue:
    return TensorValue(producer, dtype, TensorLayout.contiguous((rows, cols)), "out", layout_kind="ND")


def _assert_no_hand_pad_or_memset(nodes: tuple[LogicalOpNode, ...]) -> None:
    forbidden = {"memset", "padv3", "constantpadnd", "pad", "fill"}
    for node in nodes:
        assert node.semantic_kind not in forbidden
        assert all(nk.value.lower() not in forbidden for nk in node.execution.lowering.native_kinds)
        assert node.provenance == EMPTY_PROVENANCE


def test_tp_standard_allreduce_and_hccl_expansion_mode() -> None:
    spec_aiv = sim.SimulationSpec(
        model="qwen3-32b",
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=4),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1", hccl_op_expansion_mode="AIV"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager"),
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="counterfactual_hypothesis",
    )
    step = sim.resolve_step(sim.resolve_scenario(spec_aiv), sim.DecodeRequest(bs=4, ctx=128))
    plan = plan_spmd_sharding(step)
    assert plan.tp == 4
    assert plan.tp_comm_mode == "allreduce"
    assert plan.sp_enabled is False
    assert not plan.sp_padding.present
    assert plan.hccl_op_expansion_mode == "AIV"

    rctx, _ = _make_replica_ctx(step)
    lctx = LayerBuildContext(rctx, 0, rctx.model.layer_plans[0], 0, "s0.l0")
    x = _hidden_tensor(4, rctx.model.hidden_size)
    explain = ExplainAccumulator()
    pre_nodes, pre_val = emit_spmd_pre_attn(lctx, x, layer_idx=0, prefix="s0.l0", plan=plan, explain=explain)
    assert pre_nodes == ()
    assert pre_val == x

    post_attn, attn_val = emit_spmd_post_attn(lctx, x, layer_idx=0, prefix="s0.l0", plan=plan, explain=explain)
    post_ffn, ffn_val = emit_spmd_post_ffn(lctx, attn_val, layer_idx=0, prefix="s0.l0", plan=plan, explain=explain)
    assert len(post_attn) == 1
    assert len(post_ffn) == 1
    assert post_attn[0].semantic_kind == "allreduce"
    assert post_ffn[0].semantic_kind == "allreduce"
    assert post_attn[0].sharding.group_ranks == (0, 1, 2, 3)
    assert post_attn[0].execution.transport.value.collective.value.hccl_expansion_mode.value == "AIV"
    assert ffn_val.layout.shape == (4, rctx.model.hidden_size)
    _assert_no_hand_pad_or_memset((*post_attn, *post_ffn))
    trace = explain.freeze()
    assert any(link.dst_id == "op:s0.l0.attn_allreduce" for link in trace.links)

    # Verify AI_CPU expansion propagation onto IR AICPU declaration.
    spec_aicpu = spec_aiv.with_env(hccl_op_expansion_mode="AI_CPU")
    step_aicpu = sim.resolve_step(sim.resolve_scenario(spec_aicpu), sim.DecodeRequest(bs=4, ctx=128))
    rctx_c, _ = _make_replica_ctx(step_aicpu)
    nodes_c, _ = emit_spmd_post_attn(rctx_c, x, layer_idx=0, prefix="s0.l0")
    assert nodes_c[0].execution.transport.value.collective.value.hccl_expansion_mode.value == "AICPU"


@pytest.mark.parametrize("mode_kwargs", [{"sp": True}, {"flashcomm1": True}])
def test_sp_and_flashcomm1_non_divisible_explicit_padding_no_memset(mode_kwargs: dict[str, bool]) -> None:
    par = sim.ParallelSpec(tp=4, sp=True) if mode_kwargs.get("sp") else sim.ParallelSpec(tp=4)
    opt = (
        sim.OptimizationSpec(quant="bf16", graph_capture="eager", flashcomm1=True)
        if mode_kwargs.get("flashcomm1")
        else sim.OptimizationSpec(quant="bf16", graph_capture="eager")
    )
    spec = sim.SimulationSpec(
        model="qwen3.5-27b",
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=par,
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=opt,
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="counterfactual_hypothesis",
    )
    # 5 tokens across TP=4 -> non-divisible! padded_extent=8, pad_after=3, local=2.
    step = sim.resolve_step(sim.resolve_scenario(spec), sim.DecodeRequest(bs=5, ctx=128))
    plan = plan_spmd_sharding(step)
    assert plan.sp_enabled is True
    assert plan.tp_comm_mode == "flashcomm1_sp"
    assert plan.sp_padding.present
    pad = plan.sp_padding.value
    assert (pad.valid_extent, pad.padded_extent, pad.pad_after, pad.alignment) == (5, 8, 3, 4)
    assert pad.local_padded_extent.value == 2

    rctx, _ = _make_replica_ctx(step)
    hidden = rctx.model.hidden_size
    x_full = _hidden_tensor(5, hidden)
    entry_nodes, x_sharded = emit_spmd_entry_scatter(rctx, x_full, prefix="entry", plan=plan)
    assert x_sharded.layout.shape == (2, hidden)
    assert entry_nodes[0].padding_plan.value == pad
    assert entry_nodes[0].ports.source_layout.value.shape.value == (8, hidden)
    assert entry_nodes[0].ports.output_layout.value.shape.value == (2, hidden)
    assert entry_nodes[0].ports.tensor_inputs[0].shape.value == (8, hidden)
    assert entry_nodes[0].ports.tensor_outputs[0].shape.value == (2, hidden)
    assert not entry_nodes[0].ports.input_shape.present
    assert not entry_nodes[0].ports.output_shape.present

    pre_attn, x_attn = emit_spmd_pre_attn(rctx, x_sharded, layer_idx=0, prefix="s0.l0", plan=plan)
    assert len(pre_attn) == 1
    assert pre_attn[0].semantic_kind == "allgather"
    assert pre_attn[0].padding_plan.value == pad
    assert x_attn.layout.shape == (5, hidden)

    post_attn, x_post_attn = emit_spmd_post_attn(rctx, x_attn, layer_idx=0, prefix="s0.l0", plan=plan)
    assert len(post_attn) == 1
    assert post_attn[0].semantic_kind == "reduce_scatter"
    assert post_attn[0].padding_plan.value == pad
    assert x_post_attn.layout.shape == (2, hidden)

    pre_ffn, x_ffn = emit_spmd_pre_ffn(rctx, x_post_attn, layer_idx=0, prefix="s0.l0", plan=plan)
    assert pre_ffn[0].semantic_kind == "allgather"
    assert x_ffn.layout.shape == (5, hidden)

    post_ffn, x_post_ffn = emit_spmd_post_ffn(rctx, x_ffn, layer_idx=0, prefix="s0.l0", plan=plan)
    assert post_ffn[0].semantic_kind == "reduce_scatter"
    assert x_post_ffn.layout.shape == (2, hidden)

    close_nodes, x_closed = emit_spmd_close_sp(rctx, x_post_ffn, prefix="exit", plan=plan)
    assert close_nodes[0].semantic_kind == "allgather"
    assert x_closed.layout.shape == (5, hidden)
    _assert_no_hand_pad_or_memset((*entry_nodes, *pre_attn, *post_attn, *pre_ffn, *post_ffn, *close_nodes))


def test_scoped_tp_fine_grained_attention_mlp_lm_head() -> None:
    spec = sim.SimulationSpec(
        model="qwen3-32b",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(
            tp=1, dp=4,
            scoped_tp=(("attention", 2), ("mlp", 4), ("lm_head", 4)),
        ),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager"),
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="counterfactual_hypothesis",
    )
    step = sim.resolve_step(sim.resolve_scenario(spec), sim.DecodeRequest(bs=8, ctx=128))
    plan = plan_spmd_sharding(step)
    assert plan.tp_width_for_scope("attention") == 2
    assert plan.tp_width_for_scope("dense_mlp") == 4
    assert plan.tp_width_for_scope("logits") == 4
    assert plan.scoped_domain("mlp").value.spans_dp is True
    assert plan.scoped_domain("mlp").value.groups == ((0, 1, 2, 3),)

    rctx, _ = _make_replica_ctx(step, replica=0)
    hidden = rctx.model.hidden_size
    x = _hidden_tensor(2, hidden)

    pre_a, xa = emit_spmd_pre_attn(rctx, x, layer_idx=0, prefix="s0.l0", plan=plan)
    assert pre_a[0].semantic_kind == "allgather"
    assert pre_a[0].sharding.group_axis.value.value == "local_tp"
    assert pre_a[0].sharding.local_tp_width.value == 2
    assert xa.layout.shape == (4, hidden)

    post_a, xa_out = emit_spmd_post_attn(rctx, xa, layer_idx=0, prefix="s0.l0", plan=plan)
    assert post_a[0].semantic_kind == "reduce_scatter"
    assert post_a[0].sharding.local_tp_width.value == 2
    assert xa_out.layout.shape == (2, hidden)

    pre_m, xm = emit_spmd_pre_ffn(rctx, xa_out, layer_idx=0, prefix="s0.l0", plan=plan)
    assert pre_m[0].semantic_kind == "allgather"
    assert pre_m[0].sharding.local_tp_width.value == 4
    assert xm.layout.shape == (8, hidden)

    post_m, xm_out = emit_spmd_post_ffn(rctx, xm, layer_idx=0, prefix="s0.l0", plan=plan)
    assert post_m[0].semantic_kind == "reduce_scatter"
    assert xm_out.layout.shape == (2, hidden)

    lm_in_nodes, x_lm = emit_scoped_tp_boundary(
        rctx, xm_out, scope="lm_head", direction="enter", layer_idx=-1, prefix="exit", plan=plan,
    )
    assert lm_in_nodes[0].semantic_kind == "allgather"
    assert x_lm.layout.shape == (8, hidden)
    _assert_no_hand_pad_or_memset((*pre_a, *post_a, *pre_m, *post_m, *lm_in_nodes))


@pytest.mark.parametrize(
    ("comm_mode", "fused_mc2", "hccl_mode", "expected_disp", "expected_comb", "expected_ir_exp", "expected_exec_core"),
    [
        ("allgather", 0, "AIV", "allgather", "reduce_scatter", Slot.of("AIV"), EMPTY_SLOT),
        ("alltoall", 0, "AIV", "alltoall", "alltoall", Slot.of("AIV"), EMPTY_SLOT),
        ("mc2", 2, "CCU_SCHED", "mc2_protocol", "mc2_protocol", EMPTY_SLOT, Slot.of("CCU_SCHED")),
    ],
)
def test_dp_to_ep_domain_transitions_and_hccl_expansion_mode(
    comm_mode: Literal["auto", "allgather", "alltoall", "mc2"],
    fused_mc2: int,
    hccl_mode: Literal["AIV", "AI_CPU", "CCU_SCHED", "CCU_MS", "SDMA", "HOST", "HOST_TS"],
    expected_disp: str,
    expected_comb: str,
    expected_ir_exp: Slot[Literal["AICPU", "AIV", "HOST"]],
    expected_exec_core: Slot[str],
) -> None:
    sku = "Ascend950DT_9582" if hccl_mode == "CCU_SCHED" else "Ascend910_9362"
    spec = sim.SimulationSpec(
        model="qwen3.5-35b-a3b",
        hardware=sim.HardwareTarget(sku=sku, num_devices=4),
        parallel=sim.ParallelSpec(tp=2, dp=2, ep=4),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly", hccl_op_expansion_mode=hccl_mode),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager", moe_comm_mode=comm_mode, fused_mc2=fused_mc2),
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="counterfactual_hypothesis",
    )
    step = sim.resolve_step(sim.resolve_scenario(spec), sim.DecodeRequest(bs=4, ctx=128))
    plan = plan_spmd_sharding(step)
    assert plan.dp_ep.ep_transport == comm_mode
    assert plan.dp_ep.ep_groups == ((0, 1, 2, 3),)
    assert plan.dp_ep.hccl_op_expansion_mode == hccl_mode

    rctx, _ = _make_replica_ctx(step, replica=0)
    moe_idx = next(i for i, lp in enumerate(rctx.model.layer_plans) if lp.ffn == "moe")
    x = _hidden_tensor(2, rctx.model.hidden_size)
    disp_nodes, x_disp = emit_dp_to_ep_dispatch(rctx, x, layer_idx=moe_idx, prefix=f"s0.l{moe_idx}", plan=plan)
    comb_nodes, x_comb = emit_ep_to_dp_combine(rctx, x_disp, layer_idx=moe_idx, prefix=f"s0.l{moe_idx}", plan=plan)

    assert disp_nodes[0].semantic_kind == expected_disp
    assert comb_nodes[0].semantic_kind == expected_comb
    assert disp_nodes[0].sharding.group_ranks == (0, 1, 2, 3)
    assert disp_nodes[0].logical_attrs.abi.value.moe_transport_kind.value == comm_mode
    assert disp_nodes[0].logical_attrs.abi.value.comm_stage.value == "dispatch"
    assert comb_nodes[0].logical_attrs.abi.value.comm_stage.value == "combine"
    coll_decl = disp_nodes[0].execution.transport.value.collective.value
    assert coll_decl.hccl_expansion_mode == expected_ir_exp
    assert disp_nodes[0].execution.lowering.execution_core == expected_exec_core
    assert x_comb.layout.shape[1] == rctx.model.hidden_size
    _assert_no_hand_pad_or_memset((*disp_nodes, *comb_nodes))


def test_pp_boundary_send_recv_and_micro_batch_stage_pairing() -> None:
    spec = sim.SimulationSpec(
        model="qwen3-32b",
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=8),
        parallel=sim.ParallelSpec(tp=2, pp=4, pp_layer_partition=(2, 2, 2, 2)),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager"),
        expert=sim.ExpertOverrides(layers=8),
        admission_tier="counterfactual_hypothesis",
    )
    step = sim.resolve_step(sim.resolve_scenario(spec), sim.DecodeRequest(bs=6, ctx=128))
    plan = plan_spmd_sharding(step, micro_batches=3)
    pp = plan.pp_schedule
    assert pp.pp == 4
    assert pp.stage_layer_ranges == ((0, 2), (2, 4), (4, 6), (6, 8))
    assert len(pp.boundary_pairs) == 3
    assert len(pp.micro_batch_schedule) == 9
    assert plan.stage_for_layer(0) == 0
    assert plan.stage_for_layer(5) == 2
    assert plan.is_stage_last_layer(1) is True
    assert plan.is_stage_first_layer(2) is True

    rctx, _ = _make_replica_ctx(step)
    x = _hidden_tensor(6, rctx.model.hidden_size)
    explain = ExplainAccumulator()

    # Paired send/recv across micro-batches 0..2 between stage 1 -> stage 2.
    all_nodes: list[LogicalOpNode] = []
    for mb in range(3):
        pair_nodes, out_val = emit_pp_boundary(
            rctx, x, stage_role="send_recv", prefix=f"pp.mb{mb}",
            src_stage=1, dst_stage=2, micro_batch_idx=mb, plan=plan, explain=explain,
        )
        assert len(pair_nodes) == 2
        send_n, recv_n = pair_nodes
        assert send_n.semantic_kind == "pp_p2p"
        assert recv_n.semantic_kind == "pp_p2p"
        assert send_n.sharding.collective.value == "send"
        assert recv_n.sharding.collective.value == "recv"
        assert send_n.stage == 1
        assert recv_n.stage == 2
        assert send_n.sharding.source_stage.value == 1
        assert send_n.sharding.destination_stage.value == 2
        assert send_n.sharding.collective_id == recv_n.sharding.collective_id
        assert recv_n.sharding.reverse_of_collective == send_n.sharding.collective_id
        assert recv_n.data_deps == (send_n.op_id,)
        assert send_n.sharding.group_ranks == (2, 4)
        assert out_val.layout.shape == x.layout.shape
        all_nodes.extend(pair_nodes)

    first_nodes, _ = emit_pp_boundary(rctx, x, stage_role="first", prefix="s0", plan=plan)
    last_nodes, _ = emit_pp_boundary(rctx, x, stage_role="last", prefix="s3", plan=plan)
    single_nodes, single_val = emit_pp_boundary(rctx, x, stage_role="single", prefix="noop", plan=plan)
    assert first_nodes[0].sharding.collective.value == "send"
    assert first_nodes[0].sharding.destination_stage.value == 1
    assert last_nodes[0].sharding.collective.value == "recv"
    assert last_nodes[0].sharding.source_stage.value == 2
    assert single_nodes == ()
    assert single_val == x
    _assert_no_hand_pad_or_memset(tuple(all_nodes))


def test_pcp_kv_allgather_o_proj_weight_sharding_and_restore() -> None:
    spec = sim.SimulationSpec(
        model="qwen3-32b",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(tp=2, pcp=2, pcp_o_proj_weight_sharding=True),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager"),
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="counterfactual_hypothesis",
    )
    # Non-divisible prompt length 15 across PCP=2 -> explicit padding plan (pad_after=1).
    step = sim.resolve_step(sim.resolve_scenario(spec), sim.PrefillRequest(bs=1, prompt_len=15))
    plan = plan_spmd_sharding(step)
    cp = plan.cp_plan
    assert cp.pcp == 2
    assert cp.pcp_active is True
    assert cp.pcp_o_proj_weight_sharding is True
    assert cp.runs_kv_allgather is True
    assert cp.pcp_padding_plan.present
    assert cp.pcp_padding_plan.value.pad_after == 1

    rctx, _ = _make_replica_ctx(step)
    hidden = rctx.model.hidden_size
    x_local = _hidden_tensor(8, hidden)

    layer = LayerBuildContext(rctx, 0, rctx.model.layer_plans[0], 0, "s0.l0")
    pre_nodes, _ = build_gqa_attention_layer(layer, _hidden_tensor(15, hidden), ExplainAccumulator())
    wt_nodes = [n for n in pre_nodes if n.op_id.endswith("pcp_o_proj_weight_allgather")]
    assert len(wt_nodes) == 1
    assert wt_nodes[0].stream == CP_WEIGHT_STREAM
    assert wt_nodes[0].sharding.enable_pcp_o_proj_weight_sharding.value is True
    projection, = (n for n in pre_nodes if n.op_id.endswith(".o_proj"))
    weight_view, = (
        n for n in pre_nodes if n.semantic_kind == "view" and n.op_id in projection.data_deps
        and n.data_deps == (wt_nodes[0].op_id,)
    )
    assert projection.input_producers[1][1] == weight_view.op_id
    width = (rctx.model.num_heads // 2) * rctx.model.head_dim
    assert wt_nodes[0].ports.tensor_inputs[0].shape.value == (hidden * width // 2,)
    assert projection.ports.tensor_inputs[1].shape.value == (hidden, width)

    kv_nodes, kv_full = emit_pcp_kv_allgather(
        x_local, cp_plan=cp, layer_idx=0, prefix="s0.l0", stage=0, role=rctx.role,
        requests=rctx.request_ids, replica=0, capture_intent=rctx.capture_intent,
    )
    assert kv_nodes[0].semantic_kind == "allgather"
    assert kv_nodes[0].sharding.group_axis.value.value == "pcp"
    assert kv_nodes[0].padding_plan.value.valid_extent == 15
    assert kv_nodes[0].padding_plan.value.padded_extent == 16
    assert kv_full.layout.shape == (15, hidden)

    rest_nodes, rest_val = emit_pcp_hidden_gather_restore(
        x_local, cp_plan=cp, layer_idx=0, prefix="s0.l0", stage=0, role=rctx.role,
        requests=rctx.request_ids, replica=0, capture_intent=rctx.capture_intent,
    )
    assert len(rest_nodes) == 2
    assert rest_nodes[1].sharding.pcp_restore.value is True
    assert rest_val.layout.shape == (15, hidden)
    _assert_no_hand_pad_or_memset((*pre_nodes, *kv_nodes, *rest_nodes))


def test_dcp_q_replicate_sharded_indexer_alltoall_and_lse_merge() -> None:
    base_spec = sim.SimulationSpec(
        model="deepseek-v3.2",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=8),
        parallel=sim.ParallelSpec(tp=4, pcp=2, dcp=8, dcp_q_replicate=False),
        env=sim.RuntimeEnv(stack="ideal_target"),
        opt=sim.OptimizationSpec(
            quant="bf16", graph_capture="eager", sfa_dcp_sharded_indexer=True,
        ),
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="counterfactual_hypothesis",
    )
    step = sim.resolve_step(sim.resolve_scenario(base_spec), sim.DecodeRequest(bs=4, ctx=2048))
    plan = plan_spmd_sharding(step)
    cp = plan.cp_plan
    assert cp.dcp == 8
    assert (cp.pcp_factor, cp.dcp_tp_gather, cp.dcp_dp_width) == (2, 4, 1)
    assert cp.dcp_active is True
    assert cp.runs_query_allgather is True
    assert cp.sfa_dcp_sharded_indexer is True
    assert cp.output_exchange_kind == "alltoall_then_pcp_allgather"
    assert cp.sharded_indexer_merge_kind == "sharded_fused_sort"
    assert sharded_fused_sort_eligible(world_size=8, topk=2048) is True

    rctx, _ = _make_replica_ctx(step)
    q_3d = TensorValue("q_b", DTypeCode.BF16, TensorLayout.contiguous((4, 32, 128)), "out", layout_kind="ND")

    # 1. Standard allgather Q vs alltoall Q vs dcp_q_replicate=True bypass.
    q_ag_nodes, q_ag_out = emit_dcp_query_exchange(
        q_3d, cp_plan=cp, layer_idx=0, prefix="s0.l0", stage=0, role=rctx.role,
        requests=rctx.request_ids, replica=0, capture_intent=rctx.capture_intent,
        exchange_mode="allgather",
    )
    assert len(q_ag_nodes) == 1
    assert q_ag_nodes[0].semantic_kind == "allgather"
    assert q_ag_nodes[0].sharding.group_axis.value.value == "dcp_tp"
    assert q_ag_out.layout.shape == (4, 128, 128)

    q_a2a_nodes, q_a2a_out = emit_dcp_query_exchange(
        q_3d, cp_plan=cp, layer_idx=0, prefix="s0.l0", stage=0, role=rctx.role,
        requests=rctx.request_ids, replica=0, capture_intent=rctx.capture_intent,
        exchange_mode="alltoall",
    )
    assert q_a2a_nodes[0].semantic_kind == "alltoall"
    assert q_a2a_out.layout.shape == (4, 32, 128)

    rep_spec = base_spec.with_parallel(dcp_q_replicate=True)
    rep_step = sim.resolve_step(sim.resolve_scenario(rep_spec), sim.DecodeRequest(bs=4, ctx=2048))
    rep_plan = plan_spmd_sharding(rep_step)
    assert rep_plan.cp_plan.dcp_q_replicate is True
    assert rep_plan.cp_plan.runs_query_allgather is False
    q_rep_nodes, q_rep_out = emit_dcp_query_exchange(
        q_3d, cp_plan=rep_plan.cp_plan, layer_idx=0, prefix="s0.l0", stage=0, role=rctx.role,
        requests=rctx.request_ids, replica=0, capture_intent=rctx.capture_intent,
    )
    assert q_rep_nodes == ()
    assert q_rep_out == q_3d

    # 2. Sharded indexer candidate AllGather + fused sort vs replicated remap.
    cand = TensorValue("indexer", DTypeCode.INT32, TensorLayout.contiguous((4, 2048)), "sparse_indices", layout_kind="ND")
    idx_nodes, _ = emit_dcp_sharded_indexer_comm(
        cand, cp_plan=cp, topk=2048, layer_idx=0, prefix="s0.l0", stage=0, role=rctx.role,
        requests=rctx.request_ids, replica=0, capture_intent=rctx.capture_intent,
    )
    assert any(n.semantic_kind == "allgather" for n in idx_nodes)
    assert idx_nodes[-1].execution.lowering.kernel.value.value == "_merge_candidates"

    unsharded_spec = base_spec.with_opt(sfa_dcp_sharded_indexer=False)
    unsharded_plan = plan_spmd_sharding(sim.resolve_step(sim.resolve_scenario(unsharded_spec), sim.DecodeRequest(bs=4, ctx=2048)))
    remap_nodes, _ = emit_dcp_sharded_indexer_comm(
        cand, cp_plan=unsharded_plan.cp_plan, topk=2048, layer_idx=0, prefix="s0.l0", stage=0,
        role=rctx.role, requests=rctx.request_ids, replica=0, capture_intent=rctx.capture_intent,
    )
    assert len(remap_nodes) == 1
    assert remap_nodes[0].execution.lowering.kernel.value.value == "_remap_sort"

    # 3. Output pack -> alltoall -> pcp allgather -> LSE merge.
    heads = 32 * cp.dcp_tp_gather
    attn_3d = TensorValue("attn", DTypeCode.BF16, TensorLayout.contiguous((4, heads, 512)), "out", layout_kind="ND")
    lse = TensorValue("attn", DTypeCode.FP32, TensorLayout.contiguous((4, heads)), "lse", layout_kind="ND")
    merge_nodes, merged_val = emit_dcp_output_exchange_and_lse_merge(
        attn_3d, lse=lse, cp_plan=cp, local_heads=32, layer_idx=0, prefix="s0.l0", stage=0, role=rctx.role,
        requests=rctx.request_ids, replica=0, capture_intent=rctx.capture_intent,
    )
    kinds = [n.semantic_kind for n in merge_nodes]
    assert kinds == ["elementwise", "alltoall", "allgather", "attention_merge"]
    merge_op = merge_nodes[-1]
    assert merge_op.execution.kernels.value.dcp_lse_merge.value.partitions == 8
    assert merged_val.layout.shape == (4, 32, 512)
    _assert_no_hand_pad_or_memset((*q_ag_nodes, *q_a2a_nodes, *idx_nodes, *remap_nodes, *merge_nodes))


def test_spmd_non_divisible_sp_and_pp_graphs_pass_independent_conservation_admission() -> None:
    """Assemble full logical graphs with SP non-divisible padding and PP Send/Recv and admit via ir/conservation.py."""
    # Case A: Non-divisible SP (bs=5, tp=4) end-to-end independent admission + real Spine compile.
    spec_sp = sim.SimulationSpec(
        model="qwen3-32b",
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, sp=True),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager"),
        expert=sim.ExpertOverrides(layers=1),
        admission_tier="counterfactual_hypothesis",
    )
    step_sp = sim.resolve_step(sim.resolve_scenario(spec_sp), sim.DecodeRequest(bs=5, ctx=128))
    plan_sp = plan_spmd_sharding(step_sp)
    rctx, deployment = _make_replica_ctx(step_sp)
    request_sp = resolve_step_request(step_sp)
    explain = ExplainAccumulator()

    nodes: list[LogicalOpNode] = []
    embed_node, hidden = emit_embedding_node(rctx, explain)
    nodes.append(embed_node)
    sc_nodes, hidden_sp = emit_spmd_entry_scatter(rctx, hidden, prefix="entry", plan=plan_sp, explain=explain)
    nodes.extend(sc_nodes)
    pre_nodes, hidden_full = emit_spmd_pre_attn(rctx, hidden_sp, layer_idx=0, prefix="s0.l0", plan=plan_sp, explain=explain)
    nodes.extend(pre_nodes)
    lctx = LayerBuildContext(rctx, 0, rctx.model.layer_plans[0], 0, "s0.l0")
    attn_nodes, attn_out = build_gqa_attention_layer(lctx, hidden_full, explain)
    nodes.extend(attn_nodes)
    ffn_nodes, hidden_after_ffn = build_ffn_layer(lctx, attn_out, hidden_full, explain)
    nodes.extend(ffn_nodes)
    exit_nodes, _ = emit_final_norm_and_lm_head(rctx, hidden_after_ffn, explain)
    nodes.extend(exit_nodes)
    _assert_no_hand_pad_or_memset(tuple(nodes))

    spine = CanonicalOriginSpine(deployment.as_case(), primitive_table=Slot.of(deployment_primitives(step_sp.scenario)), resource_fusion=False)
    env = spine.resolve_environment(request_sp, scenario=deployment.contract)
    par = deployment.runtime.parallel
    placement = deployment.contract.hardware.validate_placement(par)
    rank_groups: list[tuple[int, ...]] = []
    seen_ranks: set[int] = set()
    for rep in range(par.external_dp * par.dp):
        for stg in range(par.pp):
            for lane, rank in enumerate(placement.stage_ranks(rep, stg)):
                if rank not in seen_ranks:
                    grp = tuple(map(int, placement.ep_group_ranks(rep, stg, lane=lane)))
                    seen_ranks.update(grp)
                    rank_groups.append(grp)
    topo = par.resolve_topology(
        sp=True, rank_table=tuple(rank_groups), pp_layer_partition=step_sp.scenario.parallel.pp_layer_partition,
    )
    req = request_sp
    raw_graph = LogicalModelGraph(
        model_id=deployment.contract.model.name, checkpoint_quant=env.checkpoint_quant, parallel=topo,
        phase="decode", role="colocated", batch_size=5, prompt_tokens=req.tokens, context_tokens=req.context,
        speculative=SpeculativeContract("none", 0, 1.0),
        nodes_by_rank=((0, tuple(nodes)),),
        lowering_binding_sha256=canonical_sha256((req, env.quant_plan_digest, env.lowering_plan_digest, env.feature_plan)),
    )
    src_boundary = StepBoundary(req.phase, req.tokens, req.context, 5, req.scope)
    src_ctx = replace(ObligationDerivationContext.from_runtime(deployment.runtime), sample_prefill_logits=True)
    ledger_req = replace(req, requests=(), requests_by_replica=tuple(sorted(dict(request_sp.requests_by_replica).items())))
    ledger = derive_source_ledger(deployment.contract.model, env.checkpoint_quant, src_ctx, ledger_req, src_boundary)
    bound_graph = bind_logical_boundary(raw_graph, deployment.contract.model, src_ctx, ledger_req, src_boundary)
    verified = admit_logical_graph(bound_graph, ledger, materialized_boundary=True)
    assert len(verified.witness_sha256) == 64

    physical_plan = spine.compile_logical_program(
        verified, environment=env, request=req, request_views=dict(request_sp.requests_by_replica), resource_fusion=False,
    )
    physical_plan.validate_executable_abis()
    assert physical_plan.verify_work_conservation().value.is_clean

    # Case B: PP=2 stage boundary Send/Recv admitted through ir/conservation.py.
    spec_pp = sim.SimulationSpec(
        model="qwen3-32b",
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=2, pp=2, pp_layer_partition=(1, 1)),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager"),
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="counterfactual_hypothesis",
    )
    step_pp = sim.resolve_step(sim.resolve_scenario(spec_pp), sim.DecodeRequest(bs=2, ctx=128))
    plan_pp = plan_spmd_sharding(step_pp)
    rctx_pp, deployment_pp = _make_replica_ctx(step_pp)
    request_pp = resolve_step_request(step_pp)
    pp_nodes: list[LogicalOpNode] = []
    emb_pp, h_pp = emit_embedding_node(rctx_pp, ExplainAccumulator())
    pp_nodes.append(emb_pp)
    for idx, lp in enumerate(rctx_pp.model.layer_plans):
        stg = plan_pp.stage_for_layer(idx)
        lc = LayerBuildContext(rctx_pp, idx, lp, stg, f"s{stg}.l{idx}")
        a_ns, a_out = build_gqa_attention_layer(lc, h_pp, ExplainAccumulator())
        f_ns, h_pp = build_ffn_layer(lc, a_out, h_pp, ExplainAccumulator())
        pp_nodes.extend((*a_ns, *f_ns))
        if plan_pp.is_stage_last_layer(idx):
            p2p_ns, h_pp = emit_pp_boundary(
                lc, h_pp, stage_role="send_recv", prefix=f"s{stg}.boundary",
                src_stage=stg, dst_stage=stg + 1, plan=plan_pp,
            )
            pp_nodes.extend(p2p_ns)
    ex_pp, _ = emit_final_norm_and_lm_head(replace(rctx_pp, stage=1), h_pp, ExplainAccumulator())
    pp_nodes.extend(ex_pp)

    spine_pp = CanonicalOriginSpine(deployment_pp.as_case(), primitive_table=Slot.of(deployment_primitives(step_pp.scenario)), resource_fusion=False)
    env_pp = spine_pp.resolve_environment(request_pp, scenario=deployment_pp.contract)
    par_pp = deployment_pp.runtime.parallel
    pl_pp = deployment_pp.contract.hardware.validate_placement(par_pp)
    pp_groups: list[tuple[int, ...]] = []
    seen_pp: set[int] = set()
    for rep in range(par_pp.external_dp * par_pp.dp):
        for stg in range(par_pp.pp):
            for lane, rank in enumerate(pl_pp.stage_ranks(rep, stg)):
                if rank not in seen_pp:
                    grp = tuple(map(int, pl_pp.ep_group_ranks(rep, stg, lane=lane)))
                    seen_pp.update(grp)
                    pp_groups.append(grp)
    topo_pp = par_pp.resolve_topology(sp=False, rank_table=tuple(pp_groups), pp_layer_partition=(1, 1))
    req_pp = request_pp
    graph_pp = LogicalModelGraph(
        model_id=deployment_pp.contract.model.name, checkpoint_quant=env_pp.checkpoint_quant, parallel=topo_pp,
        phase="decode", role="colocated", batch_size=2, prompt_tokens=req_pp.tokens, context_tokens=req_pp.context,
        speculative=SpeculativeContract("none", 0, 1.0),
        nodes_by_rank=((0, tuple(pp_nodes)),),
        lowering_binding_sha256=canonical_sha256((req_pp, env_pp.quant_plan_digest, env_pp.lowering_plan_digest, env_pp.feature_plan)),
    )
    bd_pp = StepBoundary(req_pp.phase, req_pp.tokens, req_pp.context, 2, req_pp.scope)
    sc_pp = replace(ObligationDerivationContext.from_runtime(deployment_pp.runtime), sample_prefill_logits=True)
    lr_pp = replace(req_pp, requests=(), requests_by_replica=tuple(sorted(dict(request_pp.requests_by_replica).items())))
    ledger_pp = derive_source_ledger(deployment_pp.contract.model, env_pp.checkpoint_quant, sc_pp, lr_pp, bd_pp)
    bound_pp = bind_logical_boundary(graph_pp, deployment_pp.contract.model, sc_pp, lr_pp, bd_pp)
    verified_pp = admit_logical_graph(bound_pp, ledger_pp, materialized_boundary=True)
    assert len(verified_pp.witness_sha256) == 64
    assert sum(1 for n in pp_nodes if n.semantic_kind == "pp_p2p") == 2
    plan_pp_phys = spine_pp.compile_logical_program(
        verified_pp, environment=env_pp, request=req_pp, request_views=dict(request_pp.requests_by_replica), resource_fusion=False,
    )
    plan_pp_phys.validate_executable_abis()
    assert plan_pp_phys.verify_work_conservation().value.is_clean


@pytest.mark.parametrize(
    ("model", "tp", "ep", "opt_fc1", "par_sp", "expected_mode", "expect_hcom", "forbid_hcom"),
    [
        ("qwen3-32b", 4, 1, True, None, "allreduce", {"hcom_allReduce"}, {"hcom_reduceScatter"}),
        ("qwen3-32b", 4, 1, None, True, "allreduce", {"hcom_allReduce"}, {"hcom_reduceScatter"}),
        ("gemma-4-31b", 4, 1, True, None, "allreduce", {"hcom_allReduce"}, {"hcom_reduceScatter"}),
        ("gemma-4-31b", 4, 1, None, True, "allreduce", {"hcom_allReduce"}, {"hcom_reduceScatter"}),
        ("qwen3-30b-a3b", 4, 4, None, True, "allreduce", {"hcom_allReduce"}, {"hcom_reduceScatter"}),
        ("qwen3-30b-a3b", 4, 1, True, None, "allreduce", {"hcom_allReduce"}, {"hcom_reduceScatter"}),
        ("qwen3.5-27b", 2, 1, True, None, "flashcomm1_sp", {"hcom_allGather", "hcom_reduceScatter"}, set()),
        ("qwen3.6-35b-a3b", 4, 4, None, None, "flashcomm1_sp", {"hcom_allGather", "hcom_reduceScatter"}, set()),
        ("qwen3.6-35b-a3b", 4, 1, None, None, "allreduce", {"hcom_allReduce"}, {"hcom_reduceScatter"}),
        ("step-3.5-flash", 4, 4, None, None, "flashcomm1_sp", {"hcom_allGather", "hcom_reduceScatter"}, set()),
        ("step-3.7-flash", 4, 4, None, None, "flashcomm1_sp", {"hcom_allGather", "hcom_reduceScatter"}, set()),
    ],
)
def test_sp_flashcomm1_trigger_alignment_dense_moe_and_ep(
    model: str,
    tp: int,
    ep: int,
    opt_fc1: bool | None,
    par_sp: bool | None,
    expected_mode: str,
    expect_hcom: set[str],
    forbid_hcom: set[str],
) -> None:
    """Verify FlashComm1/SP vs TP AllReduce triggers across Dense, pure-GQA MoE, and hybrid/Gemma MoE."""
    par = sim.ParallelSpec(tp=tp, ep=ep) if par_sp is None else sim.ParallelSpec(tp=tp, ep=ep, sp=par_sp)
    opt = (
        sim.OptimizationSpec(quant="bf16", graph_capture="full_decode_only", flashcomm1=opt_fc1)
        if opt_fc1 is not None
        else sim.OptimizationSpec(quant="bf16", graph_capture="full_decode_only")
    )
    spec = sim.SimulationSpec(
        model=model,
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=tp),
        parallel=par,
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=opt,
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="counterfactual_hypothesis",
    )
    # Use bs=1 on qwen3.5-27b tp=2 to also exercise non-divisible SP allgather into gamma_shift norm.
    bs = 1 if model == "qwen3.5-27b" else tp
    step = sim.resolve_step(sim.resolve_scenario(spec), sim.DecodeRequest(bs=bs, ctx=128))
    plan = plan_spmd_sharding(step)
    assert plan.tp_comm_mode == expected_mode
    compiled = sim.compile_step(step)
    assert compiled.physical_plan is not None
    hcom_abis = {
        k.abi_binding.abi_id
        for k in compiled.physical_plan.kernels_by_rank[0][1]
        if k.abi_binding.abi_id.startswith("hcom_")
    }
    assert expect_hcom <= hcom_abis
    assert not (forbid_hcom & hcom_abis)
    assert sim.predict(compiled).span_ns > 0


def test_dcp_flashcomm1_decode_on_hybrid_kda_mla_skips_2d_query_allgather() -> None:
    """DCP + FlashComm1 decode on hybrid KDA+MLA gathers only 3D MLA query heads, never 2D hidden states."""
    spec = sim.SimulationSpec(
        model="kimi-k3.1",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=8),
        parallel=sim.ParallelSpec(tp=8, ep=8, dcp=8),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(
            quant="bf16", kv_cache_dtype="fp8_e4m3", graph_capture="full_decode_only", flashcomm1=True,
        ),
        expert=sim.ExpertOverrides(layers=4),
        admission_tier="counterfactual_hypothesis",
    )
    step = sim.resolve_step(sim.resolve_scenario(spec), sim.DecodeRequest(bs=4, ctx=1024))
    compiled = sim.compile_step(step)
    assert compiled.verified_program is not None
    gathers = [
        n for _, ns in compiled.verified_program.graph.nodes_by_rank[:1] for n in ns
        if n.op_id.endswith(".dcp_query_allgather")
    ]
    # KDA layers L0..L2 gather nothing. L3 packs 512 latent + 64 rotary
    # channels in head-major order before the DCP gather.
    assert [n.op_id for n in gathers] == ["s0.l3.dcp_query_allgather"]
    (gather,) = gathers
    assert [t.shape for t in gather.logical_inputs] == [(12, 4, 512 + 64)]
    assert [t.shape for t in gather.logical_outputs] == [(96, 4, 512 + 64)]
    assert sim.predict(compiled).span_ns > 0


def test_spmd_bailing_padded_vocab_lmhead_tp4_and_flashcomm1_overrides() -> None:
    """Verify odd-vocab logits_gather conservation, LMHEADTP4 alias/ranks, and FlashComm1/eager rules."""
    # 1. Odd-vocab bailing-v3 (vocab=151851, tp=8 -> eff_vocab=151872) logits_gather passes ABI & conservation.
    #    Eager feature_track disables default SP; shipping --enforce-eager (graph_capture="eager") retains flashcomm1_sp.
    spec_b = sim.SimulationSpec(
        model="bailing-v3",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=8),
        parallel=sim.ParallelSpec(tp=8, ep=8),
        opt=sim.OptimizationSpec(feature_track="eager", fused_mc2=0),
        expert=sim.ExpertOverrides(layers=1),
        admission_tier="counterfactual_hypothesis",
    )
    step_b = sim.resolve_step(sim.resolve_scenario(spec_b, enforce_production_admission=False), sim.DecodeRequest(bs=2, ctx=128))
    assert plan_spmd_sharding(step_b).tp_comm_mode == "allreduce"
    spec_b_cap = sim.SimulationSpec(
        model="bailing-v3",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=8),
        parallel=sim.ParallelSpec(tp=8, ep=8),
        opt=sim.OptimizationSpec(graph_capture="eager", fused_mc2=0),
        expert=sim.ExpertOverrides(layers=1),
        admission_tier="counterfactual_hypothesis",
    )
    step_b_cap = sim.resolve_step(sim.resolve_scenario(spec_b_cap, enforce_production_admission=False), sim.DecodeRequest(bs=2, ctx=128))
    assert plan_spmd_sharding(step_b_cap).tp_comm_mode == "flashcomm1_sp"
    comp_b = sim.compile_step(step_b)
    assert comp_b.physical_plan is not None
    lg_k = next(k for k in comp_b.physical_plan.kernels_by_rank[0][1] if "logits_gather" in k.source_logical_ids)
    assert lg_k.abi_binding.abi_id == "hcom_allGather"
    assert lg_k.outputs[0].logical_shape == (2, 151851)
    assert lg_k.outputs[0].physical_shape == (2, 151872)

    # 2. LMHEADTP4 scoped_tp alias ("lmhead") compiles across all 4 DP ranks.
    spec_lm = sim.SimulationSpec(
        model="qwen3.6-35b-a3b",
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=1, dp=4, ep=4, scoped_tp=(("lmhead", 4),)),
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="counterfactual_hypothesis",
    )
    step_lm = sim.resolve_step(sim.resolve_scenario(spec_lm, enforce_production_admission=False), sim.DecodeRequest(bs=4, ctx=128))
    plan_lm = plan_spmd_sharding(step_lm)
    assert plan_lm.scoped_domain("lmhead").present
    assert plan_lm.scoped_domain("lmhead").value.scope == "lm_head"
    comp_lm = sim.compile_step(step_lm)
    assert comp_lm.physical_plan is not None
    assert [r for r, _ in comp_lm.physical_plan.kernels_by_rank] == [0, 1, 2, 3]

    # 3. Explicit flashcomm1=True overrides sp=False on Dense GDN.
    spec_fc1 = sim.SimulationSpec(
        model="qwen3.5-27b",
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=2),
        parallel=sim.ParallelSpec(tp=2, sp=False),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="full_decode_only", flashcomm1=True),
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="counterfactual_hypothesis",
    )
    plan_fc1 = plan_spmd_sharding(sim.resolve_step(sim.resolve_scenario(spec_fc1, enforce_production_admission=False), sim.DecodeRequest(bs=2, ctx=128)))
    assert plan_fc1.tp_comm_mode == "flashcomm1_sp" and plan_fc1.sp_enabled and plan_fc1.flashcomm1_enabled


def test_w2d_eager_sp_attnres_narrow_bridge_kv_and_force_eplb_mso() -> None:
    """Verify shipping --enforce-eager retains SP, AttnRes bs<tp narrow, bridge KV/DCP, and force_eplb+MSO."""
    # 1. Shipping graph_capture="eager" on MoE retains flashcomm1_sp + padded AG view on bs < tp (Kimi-K3 AttnRes).
    spec_k = sim.SimulationSpec(
        model="kimi-k3",
        hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, ep=4),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager"),
        expert=sim.ExpertOverrides(layers=4),
        admission_tier="counterfactual_hypothesis",
    )
    step_k = sim.resolve_step(sim.resolve_scenario(spec_k, enforce_production_admission=False), sim.DecodeRequest(bs=1, ctx=256))
    assert plan_spmd_sharding(step_k).tp_comm_mode == "flashcomm1_sp"
    deployment_k = resolve_deployment(step_k.scenario)
    assert not deployment_k.runtime.stack_context.raw_eager
    assert "sequence_parallel" in deployment_k.runtime.kernels
    comp_k = sim.compile_step(step_k)
    assert comp_k.physical_plan is not None
    assert sim.predict(comp_k).span_ns > 0

    # 2. deployment propagates opt.kv_cache_dtype to model.kv_dtype and keeps unset sfa_dcp_sharded_indexer EMPTY.
    spec_dcp = sim.SimulationSpec(
        model="kimi-k3.1",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, ep=4, dcp=4),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="w4a8_mxfp", kv_cache_dtype="fp8_e4m3"),
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="counterfactual_hypothesis",
    )
    resolved_dcp = sim.resolve_step(sim.resolve_scenario(spec_dcp, enforce_production_admission=False), sim.DecodeRequest(bs=1, ctx=512))
    deployment_dcp = resolve_deployment(resolved_dcp.scenario)
    assert deployment_dcp.contract.model.kv_dtype == "fp8_e4m3"
    assert not deployment_dcp.runtime.sharding_overrides.enable_sfa_dcp_sharded_indexer.present

    # 3. force_eplb + multistream_shared_expert keeps effective_fused_mc2=0 so MSO is not stripped.
    spec_mso = sim.SimulationSpec(
        model="minimax-m3.1",
        hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=4),
        parallel=sim.ParallelSpec(dp=2, tp=2, ep=4, shared_expert_dp=True),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="w8a8", multistream_shared_expert=True, force_eplb=True, flashcomm1=True),
        expert=sim.ExpertOverrides(layers=4),
        admission_tier="counterfactual_hypothesis",
    )
    scen_mso = sim.resolve_scenario(spec_mso, enforce_production_admission=False)
    assert scen_mso.moe_comm.effective_fused_mc2 == 0
    assert scen_mso.moe_comm.multistream_shared_expert is True
    assert scen_mso.moe_comm.moe_comm_mode == "mc2"

    # 4. deployment forwards opt.enable_super_kernel into stack_options requested/effective mechanisms.
    spec_sk = sim.SimulationSpec(
        model="glm-5.2",
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, ep=4),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="w8a8", enable_super_kernel=True, npugraph_ex=True),
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="counterfactual_hypothesis",
    )
    resolved_sk = sim.resolve_step(sim.resolve_scenario(spec_sk, enforce_production_admission=False), sim.DecodeRequest(bs=2, ctx=256))
    deployment_sk = resolve_deployment(resolved_sk.scenario)
    assert ("enable_super_kernel", True) in deployment_sk.contract.stack_options.requested_mechanisms
    assert ("enable_super_kernel", True) in deployment_sk.contract.stack_options.effective_mechanisms


def test_w2e_sp_entry_local_view_deferred_sp_moe_only_sp_and_scoped_aliases() -> None:
    """Verify zero-HCCL SP entry shard, deferred_sp_layer, moe_only_sp default, and scoped_tp aliases."""
    # 1. Stage-entry SP shard is local SSA view (zero hcom_reduceScatter_ on Kimi-K3 13L).
    spec_k = sim.SimulationSpec(
        model="kimi-k3", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=2),
        parallel=sim.ParallelSpec(tp=2, ep=2, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="full_decode_only", flashcomm1=False),
        expert=sim.ExpertOverrides(layers=4), admission_tier="counterfactual_hypothesis",
    )
    step_k = sim.resolve_step(sim.resolve_scenario(spec_k, enforce_production_admission=False), sim.DecodeRequest(bs=2, ctx=256))
    comp_k = sim.compile_step(step_k)
    assert comp_k.physical_plan is not None
    rs_k = [k for k in comp_k.physical_plan.kernels_by_rank[0][1] if k.abi_binding.abi_id == "hcom_reduceScatter"]
    assert not any("sp_entry_scatter" in s for k in rs_k for s in k.source_logical_ids)
    assert len(rs_k) == 8  # 4 layers * (post_attn + post_ffn), zero entry RS

    # 2. Deferred SP on dense-prefix MoE (DSV32 4L BSPD1): layers 0..2 keep TP AR, l3 enters SP at output.
    spec_dsv = sim.SimulationSpec(
        model="deepseek-v3.2", hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, ep=4, sp=True),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="w8a8c8", kv_cache_dtype="int8", graph_capture="full_decode_only", flashcomm1=True),
        expert=sim.ExpertOverrides(layers=4), admission_tier="counterfactual_hypothesis",
    )
    step_dsv = sim.resolve_step(sim.resolve_scenario(spec_dsv, enforce_production_admission=False), sim.DecodeRequest(bs=1, ctx=512))
    plan_dsv = plan_spmd_sharding(step_dsv)
    assert plan_dsv.deferred_sp_layer == 3
    comp_dsv = sim.compile_step(step_dsv)
    assert comp_dsv.physical_plan is not None
    hcoms_dsv = [k.abi_binding.abi_id for k in comp_dsv.physical_plan.kernels_by_rank[0][1] if k.abi_binding.abi_id.startswith("hcom_")]
    assert hcoms_dsv.count("hcom_allReduce") == 7  # 1 embed + 3 dense layers * 2
    assert hcoms_dsv.count("hcom_reduceScatter") == 2  # l3 post_attn + shared.sp_scatter
    assert hcoms_dsv.count("hcom_allGather") == 3  # l3 shared.sp_gather + sp_close + logits_gather

    # 3. sp=False, flashcomm1=False on MoE (Q30B TP2 EP2) activates moe_only_sp (+4 hcom_allGather).
    spec_q30 = sim.SimulationSpec(
        model="qwen3-30b-a3b", hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=2),
        parallel=sim.ParallelSpec(tp=2, ep=2, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="full_decode_only", flashcomm1=False),
        expert=sim.ExpertOverrides(layers=4), admission_tier="counterfactual_hypothesis",
    )
    step_q30 = sim.resolve_step(sim.resolve_scenario(spec_q30, enforce_production_admission=False), sim.DecodeRequest(bs=4, ctx=256))
    plan_q30 = plan_spmd_sharding(step_q30)
    assert not plan_q30.sp_enabled and plan_q30.flashcomm1_enabled and plan_q30.tp_comm_mode == "allreduce"
    comp_q30 = sim.compile_step(step_q30)
    assert comp_q30.physical_plan is not None
    ag_q30 = sum(1 for k in comp_q30.physical_plan.kernels_by_rank[0][1] if k.abi_binding.abi_id == "hcom_allGather")
    assert ag_q30 == 5  # 4 moe_sp_gather + 1 logits_gather

    # 4. embedding_tensor_parallel_size / lmhead_tensor_parallel_size aliases map to embedding / lm_head.
    spec_sc = sim.SimulationSpec(
        model="glm-5.3-flash", hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(
            tp=1, dp=4, ep=4,
            scoped_tp=(("embedding_tensor_parallel_size", 4), ("lmhead_tensor_parallel_size", 4)),
        ),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        expert=sim.ExpertOverrides(layers=2), admission_tier="counterfactual_hypothesis",
    )
    plan_sc = plan_spmd_sharding(sim.resolve_step(sim.resolve_scenario(spec_sc, enforce_production_admission=False), sim.DecodeRequest(bs=1, ctx=256)))
    assert plan_sc.scoped_domain("embedding").present and plan_sc.scoped_domain("embedding").value.width == 4
    assert plan_sc.scoped_domain("lm_head").present and plan_sc.scoped_domain("lm_head").value.width == 4


def test_w2f_spmd_cp_sharded_indexer_default_pcp_decode_kv_gather_and_superkernel_deferred_sp() -> None:
    """Verify declared sharded DCP indexer default, PCP-only decode kv_gather flag, and superkernel deferred-SP guard."""
    # 1. kimi-k3.1 declares sharded DCP indexer when opt.sfa_dcp_sharded_indexer is unset; explicit False overrides.
    spec_k = sim.SimulationSpec(
        model="kimi-k3.1", hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(tp=2, pcp=2, dcp=2, ep=4),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="full_decode_only"),
        expert=sim.ExpertOverrides(layers=4), admission_tier="counterfactual_hypothesis",
    )
    cp_k_auto = plan_spmd_sharding(sim.resolve_step(sim.resolve_scenario(spec_k, enforce_production_admission=False), sim.DecodeRequest(bs=4, ctx=1024))).cp_plan
    assert cp_k_auto.sfa_dcp_sharded_indexer is True
    cp_k_off = plan_spmd_sharding(sim.resolve_step(sim.resolve_scenario(spec_k.with_opt(sfa_dcp_sharded_indexer=False), enforce_production_admission=False), sim.DecodeRequest(bs=4, ctx=1024))).cp_plan
    assert cp_k_off.sfa_dcp_sharded_indexer is False

    # 2. PCP-only decode (pcp=2, dcp=1) activates runs_kv_allgather for KV replication across PCP ranks.
    spec_pcp = sim.SimulationSpec(
        model="qwen4-35b-a3b", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=2, pcp=2, ep=4),
        opt=sim.OptimizationSpec(quant="w8a8_dynamic", flashcomm1=True),
        expert=sim.ExpertOverrides(layers=4), admission_tier="counterfactual_hypothesis",
    )
    cp_pcp = plan_spmd_sharding(sim.resolve_step(sim.resolve_scenario(spec_pcp, enforce_production_admission=False), sim.DecodeRequest(bs=8, ctx=4096))).cp_plan
    assert cp_pcp.runs_kv_allgather is True

    # 3. enable_super_kernel disables deferred_sp_layer on dense-prefix MoE (aligned with W_REF/body.py:906).
    spec_sk = sim.SimulationSpec(
        model="deepseek-v3.2", hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, ep=4, sp=True),
        opt=sim.OptimizationSpec(quant="w8a8_dynamic", enable_super_kernel=True, flashcomm1=True),
        expert=sim.ExpertOverrides(layers=4), admission_tier="counterfactual_hypothesis",
    )
    assert plan_spmd_sharding(sim.resolve_step(sim.resolve_scenario(spec_sk, enforce_production_admission=False), sim.DecodeRequest(bs=1, ctx=512))).deferred_sp_layer == 0


def test_w2h_sp_padding_materialization_and_lmhead_local_tp_alltoall() -> None:
    """Verify hub/lowering SP PadV3+MemSet materialization and scoped_tp embedding/lmhead alltoall."""
    # 1. Non-divisible SP (bs=1, tp=2, pcp=2) materializes aclnnConstantPadNd (MemSet+PadV3)
    #    for entry SP shard and every padded SP ReduceScatter while preserving clean work conservation.
    spec_pcp = sim.SimulationSpec(
        model="kimi-k3.1", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=2, pcp=2, ep=4, sp=True),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager", flashcomm1=True),
        expert=sim.ExpertOverrides(layers=2, n_routed_experts=32, num_experts_per_tok=16),
        admission_tier="counterfactual_hypothesis",
    )
    step_pcp = sim.resolve_step(
        sim.resolve_scenario(spec_pcp, enforce_production_admission=False), sim.DecodeRequest(bs=1, ctx=512),
    )
    comp_pcp = sim.compile_step(step_pcp)
    assert comp_pcp.physical_plan is not None
    comp_pcp.physical_plan.validate_executable_abis()
    assert comp_pcp.physical_plan.verify_work_conservation().value.is_clean
    r0_pcp = {k.occurrence_key[-1]: k for k in comp_pcp.physical_plan.kernels_by_rank[0][1]}
    assert r0_pcp["entry.sp_entry_scatter"].abi_binding.aclnn_symbol == "aclnnConstantPadNd"
    assert r0_pcp["entry.sp_entry_scatter"].abi_binding.device_kernel_expansion == ("MemSet", "PadV3")
    for rs_id in ("s0.l0.sp_post_attn_reduce_scatter", "s0.l0.sp_post_ffn_reduce_scatter", "s0.l1.sp_post_attn_reduce_scatter"):
        pad_k = r0_pcp[f"{rs_id}.pad"]
        assert pad_k.abi_binding.aclnn_symbol == "aclnnConstantPadNd"
        assert pad_k.abi_binding.device_kernel_expansion == ("MemSet", "PadV3")
        assert r0_pcp[rs_id].inputs[0].logical_shape[0] == 2
    assert r0_pcp["s0.l1.shared.sp_scatter.pad"].abi_binding.device_kernel_expansion == ("MemSet", "PadV3")

    # 2. scoped_tp embedding_tensor_parallel_size / lmhead_tensor_parallel_size fires fine-grained
    #    vocab embedding and lm_head local-TP (hcom_allGather + hcom_alltoall) with clean conservation.
    spec_lm = sim.SimulationSpec(
        model="glm-5.3-flash", hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=4),
        parallel=sim.ParallelSpec(
            tp=1, dp=4, ep=4,
            scoped_tp=(("embedding_tensor_parallel_size", 4), ("lmhead_tensor_parallel_size", 4)),
        ),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="full_decode_only"),
        expert=sim.ExpertOverrides(layers=2), admission_tier="counterfactual_hypothesis",
    )
    step_lm = sim.resolve_step(
        sim.resolve_scenario(spec_lm, enforce_production_admission=False), sim.DecodeRequest(bs=1, ctx=256),
    )
    comp_lm = sim.compile_step(step_lm)
    assert comp_lm.physical_plan is not None
    comp_lm.physical_plan.validate_executable_abis()
    assert comp_lm.physical_plan.verify_work_conservation().value.is_clean
    r0_lm = {k.occurrence_key[-1]: k for k in comp_lm.physical_plan.kernels_by_rank[0][1]}
    assert r0_lm["embedding_pad"].abi_binding.aclnn_symbol == "aclnnConstantPadNd"
    assert {"MemSet", "PadV3"}.issubset(r0_lm["embedding_pad"].abi_binding.device_kernel_expansion)
    assert r0_lm["embedding_vocab_gather"].abi_binding.device_kernel_expansion == ("hcom_allGather_",)
    assert r0_lm["embedding_vocab_scatter"].abi_binding.device_kernel_expansion == ("hcom_reduceScatter_",)
    assert r0_lm["logits_hidden_gather"].abi_binding.device_kernel_expansion == ("hcom_allGather_",)
    assert r0_lm["logits_vocab_gather"].abi_binding.device_kernel_expansion == ("hcom_alltoall_",)

    # 3. Composed lmhead_tensor_parallel_size x tp > 1 emits both local-TP alltoall and outer TP allgather.
    spec_comp = sim.SimulationSpec(
        model="glm-5.3-flash", hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=4),
        parallel=sim.ParallelSpec(
            tp=2, dp=2, ep=4,
            scoped_tp=(("embedding_tensor_parallel_size", 2), ("lmhead_tensor_parallel_size", 2)),
        ),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager"),
        expert=sim.ExpertOverrides(layers=1), admission_tier="counterfactual_hypothesis",
    )
    step_comp = sim.resolve_step(
        sim.resolve_scenario(spec_comp, enforce_production_admission=False), sim.DecodeRequest(bs=2, ctx=256),
    )
    comp_c = sim.compile_step(step_comp)
    assert comp_c.physical_plan is not None
    assert comp_c.physical_plan.verify_work_conservation().value.is_clean
    r0_c = {k.occurrence_key[-1]: k for k in comp_c.physical_plan.kernels_by_rank[0][1]}
    assert r0_c["logits_vocab_gather"].abi_binding.device_kernel_expansion == ("hcom_alltoall_",)
    assert r0_c["logits_gather"].abi_binding.device_kernel_expansion == ("hcom_allGather_",)
