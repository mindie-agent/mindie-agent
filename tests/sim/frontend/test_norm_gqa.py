# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock unit, conservation, and real-Engine smoke tests for ``norm_residual`` and ``attn_gqa``.

Covers:
1. ``norm_residual``: RMSNorm, AddRmsNorm, AddRmsNormQuant (static/dynamic INT8, FP8, MXFP8, MXFP4),
   GemmaRmsNorm (1+w + sandwich norm + layer_scalar), QK-Norm (per-head / full-hidden / weightless V-Norm),
   Hyper-Connections (HC ``HcPre``/``HcPost``), and TGR (low-rank gated residual, zero redundant norms/Fill).
2. ``attn_gqa``: All 5 orthogonal GQA/SWA architectural families (``gqa_dense``, ``minimax``, ``gemma4``,
   ``swa_csa2``, ``stepfun`` + QFA), SWA ``step_access_footprint`` strict upper bound and pool-size
   decoupling, Shared-KV consumer reuse, 5-port ``kv_cache_store`` physical lowering, real SSA RoPE
   edges, independent ``ir/conservation.py`` admission, and real ``Engine`` end-to-end execution.
"""
from __future__ import annotations

from dataclasses import fields, replace

import mindie_agent.sim as sim
import pytest
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.frontend.attn_gqa import (
    SharedKvSource,
    build_gqa_attention_layer,
    effective_attention_kv_lens,
    resolve_gqa_traits,
)
from mindie_agent.sim.frontend.common import (
    ExplainAccumulator,
    LayerBuildContext,
    ReplicaBuildContext,
    build_capture_declaration,
    build_step_capture_intent,
    resolve_dtype_code,
)
from mindie_agent.sim.frontend.driver import build_logical_graph
from mindie_agent.sim.frontend.norm_residual import (
    AttnResState,
    NormResidualContext,
    QuantActivationPolicy,
    build_post_norm_residual_ops,
    build_pre_norm_ops,
    emit_post_norm_residual,
    emit_pre_norm,
    emit_qk_norm,
    emit_quant_activation,
    make_norm_context,
    resolve_norm_traits,
    resolve_quant_activation_policy,
)
from mindie_agent.sim.frontend.spmd import emit_spmd_post_attn
from mindie_agent.sim.ir.bindings import BufferName, DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec
from mindie_agent.sim.ir.logical_graph import (
    EventId,
    LogicalOpNode,
    PortFourLayerGeometry,
    StateHandleId,
    StreamId,
    TransactionId,
)
from mindie_agent.sim.ir.provenance import EMPTY_PROVENANCE
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.resolve.deployment import resolve_deployment
from mindie_agent.sim.resolve.step import resolve_step_request
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model_types import LayerPlan, LayerSequence
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue


def _make_layer_context(
    model_name: str,
    *,
    layer_idx: int = 0,
    bs: int = 2,
    ctx_len: int = 2048,
    tp: int = 4,
    quant: str = "bf16",
    kv_cache_dtype: str = "auto",
    kv_pool_num_blocks: int = 256,
    sku: str = "Ascend910_9362",
    layers_override: int | None = None,
    plan_override: LayerPlan | None = None,
    sp: bool = False,
) -> tuple[LayerBuildContext, TensorValue, ExplainAccumulator]:
    expert = sim.ExpertOverrides(layers=layers_override) if layers_override is not None else sim.ExpertOverrides()
    spec = sim.SimulationSpec(
        model=model_name,
        hardware=sim.HardwareTarget(sku=sku, num_devices=tp),
        parallel=sim.ParallelSpec(tp=tp, sp=True) if sp else sim.ParallelSpec(tp=tp),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant=quant, kv_cache_dtype=kv_cache_dtype),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=64),
        expert=expert,
        admission_tier="counterfactual_hypothesis",
    )
    scen = sim.resolve_scenario(spec)
    step = sim.resolve_step(scen, sim.DecodeRequest(bs=bs, ctx=ctx_len))
    deployment = resolve_deployment(step.scenario)
    step_request = resolve_step_request(step)
    views = dict(step_request.requests_by_replica)[0]
    q_lens = tuple(v.q_len for v in views)
    ctx_lens = tuple(v.context for v in views)
    seq_lens = tuple(q + c for q, c in zip(q_lens, ctx_lens, strict=True))
    tokens = sum(q_lens)
    act_dt = resolve_dtype_code(scen.quant.activation_dtype, DTypeCode.BF16)
    kv_dt = resolve_dtype_code(scen.quant.kv_cache_dtype, DTypeCode.BF16)
    idx_dt = resolve_dtype_code(scen.quant.indexer_kv_dtype, DTypeCode.BF16)
    from mindie_agent.sim.ir.op_contracts import SequenceLengthPair

    rctx = ReplicaBuildContext(
        scenario=scen,
        step=step,
        runtime=deployment.runtime, machine=deployment.contract.hardware, request_views=dict(step_request.requests_by_replica),
        model=deployment.contract.model,
        replica=0,
        stage=0,
        role="decode",
        views=views,
        request_ids=tuple(v.request_id for v in views),
        active_tokens=tokens,
        padded_tokens=max(tokens, step.padded_tokens),
        logit_rows=len(views),
        q_lens=q_lens,
        context_lens=ctx_lens,
        seq_lens=seq_lens,
        sequence_pairs=tuple(SequenceLengthPair(q, c) for q, c in zip(q_lens, seq_lens, strict=True)),
        act_dtype=act_dt,
        kv_dtype=kv_dt,
        index_dtype=idx_dt,
        block_size=step.allocator_block_size,
        kernel_block_size=step.kernel_block_size,
        kv_pool_num_blocks=kv_pool_num_blocks,
        capture_intent=build_step_capture_intent(step),
        capture_decl=build_capture_declaration(step, tokens, -1),
    )
    plan = plan_override if plan_override is not None else deployment.contract.model.layer_plans[layer_idx]
    lctx = LayerBuildContext(replica_ctx=rctx, layer_idx=layer_idx, plan=plan, stage=0, prefix=f"s0.l{layer_idx}")
    hidden = TensorValue(
        producer="s0.embed",
        dtype=act_dt,
        layout=TensorLayout.contiguous((tokens, deployment.contract.model.hidden_size)),
        output="output",
        layout_kind="ND",
    )
    return lctx, hidden, ExplainAccumulator()


def _find_node(nodes: tuple[LogicalOpNode, ...], suffix: str) -> LogicalOpNode:
    for node in nodes:
        if node.op_id.endswith(suffix):
            return node
    raise AssertionError(f"missing_node:{suffix}:in={[n.op_id for n in nodes]}")


def _find_port_geom(node: LogicalOpNode, port_name: str) -> PortFourLayerGeometry:
    target = PortName(port_name)
    for entry in node.port_geometries:
        if entry.port == target:
            return entry
    raise AssertionError(f"missing_port_geometry:{node.op_id}:{port_name}")


def test_gqa_consumes_attn_res_normalized_port_once() -> None:
    """The prepared hidden_states port directly feeds QKV, including quantized projections."""
    base, hidden, explain = _make_layer_context("qwen3-32b", layers_override=1, quant="w8a8_dynamic")
    plan = replace(base.plan, residual_block_size=4)
    model = replace(base.replica_ctx.model, layer_plans=LayerSequence((plan,)))
    ctx = replace(base, plan=plan, replica_ctx=replace(base.replica_ctx, model=model))
    state = AttnResState.start(ctx.replica_ctx, hidden)
    prefix, prepared = state.prepare(ctx, explain)
    nodes, output = build_gqa_attention_layer(replace(ctx, attention_input_normalized=True), prepared, explain)
    assert prefix.op_id == "s0.l0.attention.attn_res_fwd"
    assert prepared.output == "hidden_states"
    assert all(n.op_id not in {prefix.op_id, "s0.l0.norm1"} for n in nodes)
    quant = _find_node(nodes, ".qkv_quant")
    assert quant.input_producers == ((0, prefix.op_id, "hidden_states"),)
    assert _find_node(nodes, ".qkv").data_deps == (quant.op_id,)
    assert output.producer == "s0.l0.attn_allreduce"
    assert output.layout.shape == hidden.layout.shape


def test_gqa_sandwich_norm_uses_reduce_scatter_result() -> None:
    """A post-attention norm inherits the shard from the real SP output projection."""
    ctx, hidden, explain = _make_layer_context("qwen3.5-27b", layer_idx=3, layers_override=4, bs=5, sp=True)

    def emit_post(projected: TensorValue) -> tuple[tuple[LogicalOpNode, ...], TensorValue]:
        return emit_spmd_post_attn(ctx, projected, layer_idx=ctx.layer_idx, prefix=ctx.prefix, explain=explain)

    plan = replace(ctx.plan, has_sandwich_norm=True)
    nodes, output = build_gqa_attention_layer(replace(ctx, plan=plan, attention_post=Slot.of(emit_post)), hidden, explain)
    proj = _find_node(nodes, ".o_proj")
    scatter = _find_node(nodes, ".sp_post_attn_reduce_scatter")
    post = _find_node(nodes, ".post_attn_norm")
    assert scatter.data_deps == (proj.op_id,)
    assert scatter.op_id in post.data_deps
    assert (0, scatter.op_id, scatter.logical_outputs[0].name) in post.input_producers
    assert post.logical_inputs[0].shape == post.logical_outputs[0].shape == (2, ctx.replica_ctx.model.hidden_size)
    assert output.producer == post.op_id and output.layout.shape == post.logical_outputs[0].shape
    assert not any(n.op_id.endswith(".attn_allreduce") for n in nodes)


@pytest.mark.parametrize(
    ("model", "ep", "layer", "projection", "uses_attn_res"),
    [
        ("qwen3.5-27b", 1, 0, "gdn_o", False),
        ("qwen3.5-27b", 1, 3, "o_proj", False),
        ("deepseek-v3.2", 4, 0, "o_proj", False),
        ("kimi-k3", 4, 0, "kda_o", True),
        ("kimi-k3", 4, 3, "o_proj", True),
    ],
)
def test_sp_attention_consumes_sharded_norm_and_reduces_projection(
    model: str, ep: int, layer: int, projection: str, uses_attn_res: bool,
) -> None:
    """Check local normalization, unpadding and direct reduction on all attention paths."""
    spec = sim.SimulationSpec(
        model=model, hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, ep=ep, sp=True),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager", flashcomm1=True, enable_super_kernel=True),
        expert=sim.ExpertOverrides(layers=4), admission_tier="counterfactual_hypothesis",
    )
    scenario = sim.resolve_scenario(spec, enforce_production_admission=False)
    result = build_logical_graph(sim.resolve_step(scenario, sim.DecodeRequest(bs=5, ctx=128)))
    nodes = dict(result.nodes_by_rank)[0]
    prefix = f"s0.l{layer}."
    by_name = {node.op_id.removeprefix(prefix): node for node in nodes if node.op_id.startswith(prefix)}
    assert "attn_allreduce" not in by_name
    assert all(n.node_id != f"op:{prefix}attn_allreduce" for n in result.explain_trace.nodes)
    if uses_attn_res:
        assert "norm1" not in by_name
        norm = by_name["attention.attn_res_fwd"]
        assert norm.logical_outputs[0].name == "hidden_states"
    else:
        norm = by_name["norm1"]
    hidden = scenario.model_spec.hidden_size
    assert norm.logical_outputs[0].shape == (2, hidden)
    gather = by_name["sp_pre_attn_allgather"]
    assert gather.input_producers == ((0, norm.op_id, norm.logical_outputs[0].name),)
    assert gather.logical_outputs[0].shape == (8, hidden)
    view = by_name["sp_pre_attn_view"]
    assert view.data_deps == (gather.op_id,)
    assert view.logical_outputs[0].shape == (5, hidden)
    assert any(view.op_id in node.data_deps for node in by_name.values())
    proj = by_name[projection]
    reduce = by_name["sp_post_attn_reduce_scatter"]
    assert reduce.input_producers == ((0, proj.op_id, proj.logical_outputs[0].name),)
    assert reduce.logical_outputs[0].shape == (2, hidden)
    assert reduce.padding_plan.value.valid_extent == 5
    expected = (norm.op_id, gather.op_id, view.op_id, proj.op_id, reduce.op_id)
    assert tuple(n.op_id for n in nodes if n.op_id in expected) == expected


@pytest.mark.parametrize(
    ("sku", "quant", "index_producer"),
    [
        ("Ascend910_9362", "bf16", "candidate_sort_cast"),
        ("Ascend950DT_9582", "hf_fp8_block", "candidate_sort_ids"),
    ],
)
def test_dcp_candidate_consumers_bind_named_producer_outputs(sku: str, quant: str, index_producer: str) -> None:
    """The two sort passes must preserve score and index ports across the optional cast."""
    spec = sim.SimulationSpec(
        model="deepseek-v3.2", hardware=sim.HardwareTarget(sku=sku, num_devices=4),
        parallel=sim.ParallelSpec(tp=4, ep=4, dcp=2),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant=quant, mlapo=False, sfa_dcp_sharded_indexer=True),
        expert=sim.ExpertOverrides(layers=1), admission_tier="counterfactual_hypothesis",
    )
    scenario = sim.resolve_scenario(spec, enforce_production_admission=False)
    step = sim.resolve_step(scenario, sim.DecodeRequest(bs=2, ctx=4096))
    nodes = dict(build_logical_graph(step).nodes_by_rank)[0]
    by_name = {n.op_id.removeprefix("s0.l0."): n for n in nodes}
    prepare = by_name["candidate_sort_prepare"]
    assert prepare.logical_inputs == by_name["indexer"].logical_outputs
    gather = by_name["candidate_gather_scores"]
    assert gather.input_producers == (
        (0, prepare.op_id, "values"), (1, by_name[index_producer].op_id, "indices"),
    )
    for name in ("candidate_sort_ids", "candidate_gather_scores", "candidate_sort_scores", "candidate_gather_ids", "candidate_pack"):
        consumer = by_name[name]
        for index, producer_id, port in consumer.input_producers:
            producer = by_name[producer_id.removeprefix("s0.l0.")]
            assert consumer.logical_inputs[index] == next(out for out in producer.logical_outputs if out.name == port)


def test_norm_rmsnorm_and_add_rmsnorm() -> None:
    """Standard RMSNorm and fused AddRmsNorm emit clean SSA nodes with zero spurious Fill."""
    lctx, hidden, explain = _make_layer_context("qwen3-32b", layer_idx=0, layers_override=2)
    pre_nodes, normed = build_pre_norm_ops(lctx, hidden, explain, role="attention")
    assert len(pre_nodes) == 1
    assert pre_nodes[0].op_id == "s0.l0.norm1"
    assert pre_nodes[0].semantic_kind == "rmsnorm"
    assert pre_nodes[0].provenance == EMPTY_PROVENANCE
    assert not any(n.semantic_kind == "fill" for n in pre_nodes)

    branch_out = TensorValue(
        producer="s0.l0.attn_allreduce",
        dtype=hidden.dtype,
        layout=hidden.layout,
        output="output",
        layout_kind="ND",
    )
    post_nodes, fused_normed = build_post_norm_residual_ops(
        lctx, hidden, branch_out, explain, role="attention", fuse_next_norm=True,
    )
    assert len(post_nodes) == 1
    assert post_nodes[0].op_id == "s0.l0.norm2"
    assert post_nodes[0].semantic_kind == "add_rmsnorm"
    assert fused_normed.layout.shape == hidden.layout.shape
    assert len(post_nodes[0].logical_outputs) == 2
    assert post_nodes[0].logical_outputs[1].name == "residual"


@pytest.mark.parametrize(
    ("policy", "expected_native", "expected_dtype", "expected_scale_dtype"),
    [
        (QuantActivationPolicy.static_int8(), "AddRmsNormQuant", DTypeCode.INT8, DTypeCode.FP32),
        (QuantActivationPolicy.dynamic_int8(), "AddRmsNormDynamicQuant", DTypeCode.INT8, DTypeCode.FP32),
        (QuantActivationPolicy.dynamic_fp8(), "AddRmsNormDynamicQuant", DTypeCode.FP8_E4M3, DTypeCode.FP32),
        (QuantActivationPolicy.dynamic_mxfp8(), "AddRmsNormDynamicMxQuant", DTypeCode.FP8_E4M3, DTypeCode.FP8_E8M0),
        (QuantActivationPolicy.dynamic_mxfp4(), "AddRmsNormDynamicMxQuant", DTypeCode.FP4_E2M1, DTypeCode.FP8_E8M0),
    ],
)
def test_norm_add_rmsnorm_quant_and_standalone_quant_modes(
    policy: QuantActivationPolicy,
    expected_native: str,
    expected_dtype: DTypeCode,
    expected_scale_dtype: DTypeCode,
) -> None:
    """Fused AddRmsNormQuant and standalone activation quant cover INT8/FP8/MXFP8/MXFP4."""
    lctx, hidden, explain = _make_layer_context("qwen3-32b", layer_idx=0, layers_override=2)
    branch_out = replace(hidden, producer="s0.l0.o_proj")
    nodes, payload = build_post_norm_residual_ops(
        lctx, hidden, branch_out, explain,
        role="attention", fuse_next_norm=True, fuse_next_quant=True, quant_policy=policy,
    )
    assert len(nodes) == 1
    node = nodes[0]
    assert node.semantic_kind == "add_rmsnorm_quant"
    assert node.execution.lowering.native_kind.value.value == expected_native
    assert payload.dtype == expected_dtype
    assert payload.output == node.logical_outputs[0].name == "payload"
    assert node.ports.primary_output.value.value == payload.output
    assert node.ports.tensor_outputs[0].port.value == payload.output
    scale_specs = [out for out in node.logical_outputs if out.name == "activation_scales"]
    assert len(scale_specs) == 1
    assert scale_specs[0].dtype == expected_scale_dtype

    builder = LogicalGraphBuilder(
        prefix=lctx.prefix, layer_idx=0, role="decode", stage=0, requests=lctx.replica_ctx.request_ids, replica=0,
    )
    nctx = make_norm_context(builder, lctx, explain, quant_policy=policy)
    pair = emit_quant_activation(nctx, hidden, layer_idx=0, role="proj", prefix=lctx.prefix)
    assert pair.payload.dtype == expected_dtype
    assert pair.scale.dtype == expected_scale_dtype
    q_nodes = list(builder.emit_logical_nodes())
    assert q_nodes[0].op_id == "s0.l0.proj_quant"
    assert q_nodes[0].semantic_kind == "quantize"

    disabled_ctx = make_norm_context(builder, lctx, explain, quant_policy=QuantActivationPolicy.disabled())
    assert resolve_quant_activation_policy(lctx.replica_ctx.scenario).enabled is False
    with pytest.raises(ModelingError, match="emit_quant_activation_policy_disabled"):
        emit_quant_activation(disabled_ctx, hidden, layer_idx=0, role="bad", prefix=lctx.prefix)


def test_norm_gemma_unit_offset_sandwich_and_layer_scalar() -> None:
    """Gemma unit-offset norm (1+w), 4-norm sandwich, and layer_scalar emit strictly from traits."""
    lctx_m3, hidden_m3, exp_m3 = _make_layer_context("minimax-m3", layer_idx=0, layers_override=4)
    traits_m3 = resolve_norm_traits(lctx_m3.plan, lctx_m3.replica_ctx.model)
    assert traits_m3.is_gemma_unit_offset is True
    m3_nodes, _ = build_pre_norm_ops(lctx_m3, hidden_m3, exp_m3, role="attention")
    assert m3_nodes[0].execution.lowering.native_kind.value.value == "GemmaRmsNorm"
    assert m3_nodes[0].execution.lowering.rms_norm_source_class.value == "GemmaRMSNorm"
    assert m3_nodes[0].execution.pointwise.norm_weight_offset.value == 1.0
    assert m3_nodes[0].execution.lowering.native_implementation.value.abi_id.value == cann_symbols.GemmaRmsNorm

    lctx_g4, hidden_g4, exp_g4 = _make_layer_context("gemma-4-31b", layer_idx=0, layers_override=6)
    traits_g4 = resolve_norm_traits(lctx_g4.plan, lctx_g4.replica_ctx.model)
    assert traits_g4.has_sandwich_norm is True
    assert traits_g4.has_layer_scalar is True
    assert traits_g4.has_v_norm is True

    attn_branch = replace(hidden_g4, producer="s0.l0.o_proj")
    post_attn_nodes, after_attn = build_post_norm_residual_ops(lctx_g4, hidden_g4, attn_branch, exp_g4, role="attention")
    assert [n.op_id for n in post_attn_nodes] == ["s0.l0.post_attn_norm", "s0.l0.attention_residual_add"]

    pre_ffn_nodes, _ = build_pre_norm_ops(lctx_g4, after_attn, exp_g4, role="ffn")
    assert [n.op_id for n in pre_ffn_nodes] == ["s0.l0.pre_ffn_norm"]

    ffn_branch = replace(hidden_g4, producer="s0.l0.down")
    post_ffn_nodes, _ = build_post_norm_residual_ops(lctx_g4, after_attn, ffn_branch, exp_g4, role="ffn")
    assert [n.op_id for n in post_ffn_nodes] == [
        "s0.l0.post_ffn_norm",
        "s0.l0.ffn_residual_add",
        "s0.l0.layer_scalar",
    ]


def test_norm_qk_norm_per_head_full_hidden_and_weightless_v_norm() -> None:
    """Per-head QK-Norm, full-hidden TP QK-Norm, weightless V-Norm, and disabled QK-Norm."""
    lctx_m2, hidden_m2, exp_m2 = _make_layer_context("minimax-m2", layer_idx=0, layers_override=2)
    builder = LogicalGraphBuilder(
        prefix="s0.l0", layer_idx=0, role="decode", stage=0, requests=lctx_m2.replica_ctx.request_ids, replica=0,
    )
    nctx = make_norm_context(builder, lctx_m2, exp_m2)
    assert nctx.traits.qk_norm is True
    assert nctx.traits.qk_norm_full_hidden is True
    q3 = TensorValue("s0.l0.qkv", hidden_m2.dtype, TensorLayout.contiguous((2, 12, 128)), "output", "ND")
    k3 = TensorValue("s0.l0.qkv", hidden_m2.dtype, TensorLayout.contiguous((2, 2, 128)), "output", "ND")
    v3 = TensorValue("s0.l0.qkv", hidden_m2.dtype, TensorLayout.contiguous((2, 2, 128)), "output", "ND")
    emit_qk_norm(nctx, q3, k3, layer_idx=0, prefix="s0.l0", v_3d=v3, qkv_packed=hidden_m2)
    nodes = list(builder.emit_logical_nodes())
    assert [n.op_id for n in nodes] == [
        "s0.l0.qk_local_stats",
        "s0.l0.qk_stats_allreduce",
        "s0.l0.q_norm",
        "s0.l0.k_norm",
    ]
    assert "s0.l0.qk_stats_allreduce" in nodes[2].control_deps
    assert nodes[2].execution.pointwise.reduction_width.value == 128

    lctx_llama, hidden_llama, exp_llama = _make_layer_context("llama-3.1-8b", layer_idx=0, layers_override=2)
    b_ll = LogicalGraphBuilder(
        prefix="s0.l0", layer_idx=0, role="decode", stage=0, requests=lctx_llama.replica_ctx.request_ids, replica=0,
    )
    nctx_ll = make_norm_context(b_ll, lctx_llama, exp_llama)
    q_ll = TensorValue("s0.l0.qkv", hidden_llama.dtype, TensorLayout.contiguous((2, 8, 128)), "output", "ND")
    k_ll = TensorValue("s0.l0.qkv", hidden_llama.dtype, TensorLayout.contiguous((2, 2, 128)), "output", "ND")
    q_out, k_out, _ = emit_qk_norm(nctx_ll, q_ll, k_ll, layer_idx=0, prefix="s0.l0")
    assert q_out == q_ll
    assert k_out == k_ll
    assert len(b_ll.emit_logical_nodes()) == 0


def test_norm_hyper_connections_hc_and_tgr_no_spurious_norm_or_fill() -> None:
    """HC emits HcPre/HcPost + norm1; TGR fuses norm into hc_norm with zero redundant norm1 or Fill."""
    base_lctx, hidden, _ = _make_layer_context("qwen3-32b", layer_idx=0, layers_override=2)
    tokens, hdim = hidden.layout.shape

    # 1. Hyper-Connections (HC: hc_mult=4, hc_lowrank=0)
    hc_plan = replace(base_lctx.plan, hyper_connections=True, hc_mult=4, hc_lowrank=0, hc_sinkhorn_iters=20)
    hc_lctx = replace(base_lctx, plan=hc_plan)
    hc_exp = ExplainAccumulator()
    b_hc = LogicalGraphBuilder(
        prefix="s0.l0", layer_idx=0, role="decode", stage=0, requests=base_lctx.replica_ctx.request_ids, replica=0,
    )
    hc_ctx = make_norm_context(b_hc, hc_lctx, hc_exp)
    assert hc_ctx.traits.residual_mode == "hc"
    pre_hc = emit_pre_norm(hc_ctx, hidden, layer_idx=0, role="attention", prefix="s0.l0")
    assert pre_hc.layout.shape == (tokens, hdim)
    merged_hc = emit_post_norm_residual(hc_ctx, hidden, pre_hc, layer_idx=0, role="attention", prefix="s0.l0")
    assert merged_hc.layout.shape == (tokens, 4 * hdim)
    hc_nodes = list(b_hc.emit_logical_nodes())
    hc_ids = [n.op_id for n in hc_nodes]
    assert "s0.l0.attention.hc_project" in hc_ids
    assert "s0.l0.attention.hc_affine" in hc_ids
    assert "s0.l0.attention.hc_sinkhorn" in hc_ids
    assert "s0.l0.attention.hc_mix" in hc_ids
    assert "s0.l0.norm1" in hc_ids
    assert "s0.l0.attention.hc_post" in hc_ids
    assert not any(n.semantic_kind == "fill" for n in hc_nodes)
    assert all(n.provenance == EMPTY_PROVENANCE for n in hc_nodes)

    # 2. TGR (Token-wise Gated Residual: hc_mult=4, hc_lowrank=320)
    tgr_plan = replace(base_lctx.plan, hyper_connections=True, hc_mult=4, hc_lowrank=320)
    tgr_lctx = replace(base_lctx, plan=tgr_plan)
    tgr_exp = ExplainAccumulator()
    b_tgr = LogicalGraphBuilder(
        prefix="s0.l0", layer_idx=0, role="decode", stage=0, requests=base_lctx.replica_ctx.request_ids, replica=0,
    )
    tgr_ctx = make_norm_context(b_tgr, tgr_lctx, tgr_exp)
    assert tgr_ctx.traits.residual_mode == "tgr"
    pre_tgr = emit_pre_norm(tgr_ctx, hidden, layer_idx=0, role="attention", prefix="s0.l0")
    assert pre_tgr.layout.shape == (tokens, hdim)
    merged_tgr = emit_post_norm_residual(tgr_ctx, hidden, pre_tgr, layer_idx=0, role="attention", prefix="s0.l0")
    assert merged_tgr.layout.shape == (tokens, 4 * hdim)
    tgr_nodes = list(b_tgr.emit_logical_nodes())
    tgr_ids = [n.op_id for n in tgr_nodes]
    assert "s0.l0.attention.hc_norm" in tgr_ids
    assert "s0.l0.attention.hc_down_inject" in tgr_ids
    assert "s0.l0.attention.hc_silu" in tgr_ids
    assert "s0.l0.attention.hc_up" in tgr_ids
    assert "s0.l0.attention.hc_gate_mix" in tgr_ids
    assert "s0.l0.attention.hc_post" in tgr_ids
    # Strictly zero redundant standalone norm1 and zero spurious Fill kernels!
    assert "s0.l0.norm1" not in tgr_ids
    assert not any(n.semantic_kind == "fill" for n in tgr_nodes)


def test_gqa_five_families_orthogonal_structures_and_qfa() -> None:
    """All 5 orthogonal GQA/SWA families emit exact trait-driven SSA graphs without model-name checks."""
    # Family 1: gqa_dense (Qwen3-32B)
    lctx_dense, hid_dense, exp_dense = _make_layer_context("qwen3-32b", layer_idx=0, layers_override=2)
    traits_dense = resolve_gqa_traits(lctx_dense)
    assert traits_dense.family == "gqa_dense"
    dense_nodes, _ = build_gqa_attention_layer(lctx_dense, hid_dense, exp_dense)
    kv_store = _find_node(dense_nodes, ".kv_cache_store")
    assert tuple(p.port.value for p in kv_store.ports.kv_ports) == ("key", "value")
    assert kv_store.execution.attention.kv_layout.value == "ND"
    assert len(kv_store.state_aliases) == 2
    assert {a.input_state.state_id.value for a in kv_store.state_aliases} == {"s0.l0.kv_k", "s0.l0.kv_v"}
    assert all(a.input_state.version == 0 and a.output_state.version == 1 for a in kv_store.state_aliases)
    rope_node = _find_node(dense_nodes, ".rope")
    assert _find_port_geom(rope_node, "cos").geometry.abi_physical_view.rank == 4
    assert all(n.provenance == EMPTY_PROVENANCE for n in dense_nodes)

    # Family 2: minimax (MiniMax-M3 L3 block-MSA sparse indexer + Gemma norm)
    lctx_mm, hid_mm, exp_mm = _make_layer_context("minimax-m3", layer_idx=3, layers_override=4)
    traits_mm = resolve_gqa_traits(lctx_mm)
    assert traits_mm.family == "minimax"
    assert traits_mm.indexer_mode == "block_msa"
    mm_nodes, _ = build_gqa_attention_layer(lctx_mm, hid_mm, exp_mm)
    idx_node = _find_node(mm_nodes, ".index_scores")
    assert idx_node.execution.lowering.native_kind.value.value == cann_symbols.MsaIndexScore
    assert idx_node.logical_outputs[0].dtype == DTypeCode.INT32
    assert _find_node(mm_nodes, ".norm1").execution.lowering.native_kind.value.value == "GemmaRmsNorm"

    # Family 3: gemma4 (Gemma-4-31B L0 SWA + V-Norm + Sandwich, L5 k_eq_v)
    lctx_g0, hid_g0, exp_g0 = _make_layer_context("gemma-4-31b", layer_idx=0, layers_override=6)
    assert resolve_gqa_traits(lctx_g0).family == "gemma4"
    g0_nodes, _ = build_gqa_attention_layer(lctx_g0, hid_g0, exp_g0)
    assert _find_node(g0_nodes, ".v_norm").execution.pointwise.norm_has_weight.value is False
    assert _find_node(g0_nodes, ".post_attn_norm").semantic_kind == "rmsnorm"

    lctx_g5, hid_g5, exp_g5 = _make_layer_context("gemma-4-31b", layer_idx=5, layers_override=6)
    traits_g5 = resolve_gqa_traits(lctx_g5)
    assert traits_g5.family == "gemma4"
    assert traits_g5.k_eq_v is True
    g5_nodes, _ = build_gqa_attention_layer(lctx_g5, hid_g5, exp_g5)
    qkv_g5 = _find_node(g5_nodes, ".qkv")
    assert qkv_g5.logical_outputs[0].shape == (2, traits_g5.q_cols + traits_g5.k_cols)
    assert len(_find_node(g5_nodes, ".kv_cache_store").ports.kv_ports) == 2

    # Family 4: swa_csa2 (orthogonal SWA window=512 + CSA2 sparse indexer topk=256)
    csa2_plan = replace(
        lctx_dense.plan, window=512, indexer=True, indexer_kind="", index_heads=4, index_dim=64, index_topk=256,
    )
    lctx_csa2 = replace(lctx_dense, plan=csa2_plan)
    traits_csa2 = resolve_gqa_traits(lctx_csa2)
    assert traits_csa2.family == "swa_csa2"
    assert traits_csa2.indexer_mode == "csa2"
    csa2_nodes, _ = build_gqa_attention_layer(lctx_csa2, hid_dense, ExplainAccumulator())
    csa2_attn = _find_node(csa2_nodes, ".attn")
    assert "s0.l0.indexer" in csa2_attn.data_deps
    assert _find_port_geom(csa2_attn, "kv_cache_k").geometry.step_access_footprint.active_tokens == 512

    # Family 5: stepfun (Step-5 L3 region_csa + separate headwise g_proj + MXFP8 QFA)
    lctx_s3, hid_s3, exp_s3 = _make_layer_context("step-5-preview", layer_idx=3, layers_override=4)
    traits_s3 = resolve_gqa_traits(lctx_s3)
    assert traits_s3.family == "stepfun"
    assert traits_s3.indexer_mode == "region_csa"
    assert traits_s3.q_gate_separate is True
    s3_nodes, _ = build_gqa_attention_layer(lctx_s3, hid_s3, exp_s3)
    assert _find_node(s3_nodes, ".g_proj").logical_outputs[0].shape == (2, traits_s3.local_q_heads)
    assert _find_node(s3_nodes, ".index_scores").semantic_kind == "indexer"
    assert _find_node(s3_nodes, ".index_cache_store").logical_attrs.state_obligation_planes == ("dsa_index", "conv")

    # QFA (MXFP8 QFA on StepFun / GQA)
    lctx_qfa, hid_qfa, exp_qfa = _make_layer_context(
        "step-3.5-flash", layer_idx=0, layers_override=2, kv_cache_dtype="bf16",
    )
    qfa_scen = replace(
        lctx_qfa.replica_ctx.scenario,
        quant=replace(lctx_qfa.replica_ctx.scenario.quant, kv_cache_dtype="mxfp8"),
    )
    lctx_qfa = replace(lctx_qfa, replica_ctx=replace(lctx_qfa.replica_ctx, scenario=qfa_scen, kv_dtype=DTypeCode.FP8_E4M3))
    traits_qfa = resolve_gqa_traits(lctx_qfa)
    assert traits_qfa.family == "stepfun"
    assert traits_qfa.fa_quant_mode == "mxfp8_qfa"
    assert traits_qfa.kv_store_layout == "ND"
    assert traits_qfa.kv_attn_layout == "PA_NZ"
    qfa_nodes, _ = build_gqa_attention_layer(lctx_qfa, hid_qfa, exp_qfa)
    assert _find_node(qfa_nodes, ".q_qfa_quant").semantic_kind == "quantize"
    qfa_attn = _find_node(qfa_nodes, ".attn")
    assert qfa_attn.logical_attrs.fa_quant_mode.value == "mxfp8_qfa"
    assert qfa_attn.execution.attention.attention_contract.value.geometry.variant == "gqa_mxfp8_qfa"
    assert qfa_attn.execution.attention.attention_contract.value.geometry.kv_layout == "PA_NZ"
    assert qfa_attn.execution.attention.kv_layout.value == "PA_NZ"


def test_swa_step_access_footprint_upper_bound_and_pool_invariance() -> None:
    """SWA strictly clamps ``step_access_footprint`` to ``min(seq_len, sliding_window)`` across 1x/2x/4x pools."""
    assert effective_attention_kv_lens((2049, 500, 4096), sliding_window=1024) == (1024, 500, 1024)
    assert effective_attention_kv_lens((2049, 500), sliding_window=1024, index_topk=256) == (256, 256)

    footprints: list[tuple[int, int]] = []
    pool_blocks_seen: list[int] = []
    for num_blocks in (128, 256, 512):
        lctx, hid, exp = _make_layer_context(
            "gemma-4-31b", layer_idx=0, bs=2, ctx_len=2048, layers_override=6, kv_pool_num_blocks=num_blocks,
        )
        nodes, _ = build_gqa_attention_layer(lctx, hid, exp)
        attn = _find_node(nodes, ".attn")
        k_geom = _find_port_geom(attn, "kv_cache_k").geometry
        v_geom = _find_port_geom(attn, "kv_cache_v").geometry
        # seq_lens=(2049, 2049), sliding_window=1024 -> active_tokens MUST be 2 * 1024 = 2048!
        assert k_geom.step_access_footprint.active_tokens == 2048
        assert v_geom.step_access_footprint.active_tokens == 2048
        assert k_geom.allocated_storage.num_blocks.value == num_blocks
        assert k_geom.abi_physical_view.rank == 4
        footprints.append((k_geom.step_access_footprint.active_tokens, k_geom.step_access_footprint.active_blocks.value))
        pool_blocks_seen.append(k_geom.allocated_storage.num_blocks.value)

    assert pool_blocks_seen == [128, 256, 512]
    assert footprints[0] == footprints[1] == footprints[2]


def test_shared_kv_consumer_reuses_owner_pool_and_real_rope_ssa_edges() -> None:
    """Shared-KV consumer emits Q-only path, zero ``kv_cache_store``, and real SSA RoPE/KV edges."""
    lctx0, hid0, exp0 = _make_layer_context("gemma-4-31b", layer_idx=0, layers_override=6)
    nodes0, out0 = build_gqa_attention_layer(lctx0, hid0, exp0)
    kv_store0 = _find_node(nodes0, ".kv_cache_store")
    kv_handle0 = TensorValue(
        producer=kv_store0.op_id,
        dtype=lctx0.replica_ctx.kv_dtype,
        layout=TensorLayout.contiguous(kv_store0.logical_outputs[0].shape),
        output=kv_store0.logical_outputs[0].name,
        layout_kind="ND",
    )
    shared_source = SharedKvSource(
        owner_layer_idx=0,
        k_pool_id=BufferName("s0.l0.kv_k_pool"),
        v_pool_id=BufferName("s0.l0.kv_v_pool"),
        k_state_id=StateHandleId("s0.l0.kv_k"),
        v_state_id=StateHandleId("s0.l0.kv_v"),
        kv_handle=Slot.of(kv_handle0),
    )

    plan1 = replace(lctx0.plan, index=1, kv_owner_layer_id=0)
    lctx1 = LayerBuildContext(replica_ctx=lctx0.replica_ctx, layer_idx=1, plan=plan1, stage=0, prefix="s0.l1")
    traits1 = resolve_gqa_traits(lctx1)
    assert traits1.is_shared_kv_consumer is True
    assert traits1.shared_kv_owner_layer == 0

    cos_val = TensorValue("s0.step_rope_cos", hid0.dtype, TensorLayout.contiguous((2, traits1.rope_dim)), "cos", "ND")
    sin_val = TensorValue("s0.step_rope_sin", hid0.dtype, TensorLayout.contiguous((2, traits1.rope_dim)), "sin", "ND")
    exp1 = ExplainAccumulator()
    nodes1, _ = build_gqa_attention_layer(
        lctx1, out0, exp1, shared_kv_sources={0: shared_source}, rope_sincos=(cos_val, sin_val),
    )
    ids1 = {n.op_id for n in nodes1}
    assert "s0.l1.q_proj" in ids1
    assert "s0.l1.qkv" not in ids1
    assert "s0.l1.kv_cache_store" not in ids1
    assert "s0.l1.k_norm" not in ids1
    assert "s0.l1.v_norm" not in ids1
    assert all(not n.state_aliases for n in nodes1)

    rope1 = _find_node(nodes1, ".rope")
    assert "s0.step_rope_cos" in rope1.data_deps
    assert "s0.step_rope_sin" in rope1.data_deps

    attn1 = _find_node(nodes1, ".attn")
    assert attn1.semantic_kind == "gqa"
    assert kv_store0.op_id in attn1.data_deps
    assert _find_port_geom(attn1, "kv_cache_k").geometry.allocated_storage.pool_id.value == BufferName("s0.l0.kv_k_pool")
    assert _find_port_geom(attn1, "kv_cache_v").geometry.allocated_storage.pool_id.value == BufferName("s0.l0.kv_v_pool")


@pytest.mark.parametrize(
    ("model_name", "layers", "expected_op_suffix", "expected_abi_substring"),
    [
        ("qwen3-32b", 2, ".rope", "split_qkv_rmsnorm_rope"),
        ("llama-3.1-8b", 2, ".kv_cache_store", "npu_scatter_pa_kv_cache"),
        ("minimax-m3", 4, ".index_scores", "MsaIndexScore"),
        ("step-5-preview", 4, ".g_proj", "Matmul"),
    ],
)
def test_real_engine_e2e_gqa_families_conservation_and_five_port_kv_store(
    model_name: str,
    layers: int,
    expected_op_suffix: str,
    expected_abi_substring: str,
) -> None:
    """Independent ``ir/conservation.py`` admission + 5-port KV lowering + real ``Engine`` replay."""
    spec = sim.SimulationSpec(
        model=model_name,
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=4),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="full_decode_only"),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=64),
        expert=sim.ExpertOverrides(layers=layers),
        admission_tier="counterfactual_hypothesis",
    )
    scen = sim.resolve_scenario(spec)
    step = sim.resolve_step(scen, sim.DecodeRequest(bs=2, ctx=2048))
    compiled = sim.compile_step(step)
    assert compiled.verified_program is not None
    assert compiled.physical_plan is not None

    logical_nodes = tuple(n for _, ns in compiled.verified_program.graph.nodes_by_rank for n in ns)
    assert all(n.provenance == EMPTY_PROVENANCE for n in logical_nodes)

    rank0_kernels = compiled.physical_plan.kernels_by_rank[0][1]
    kv_store_k = next(k for k in rank0_kernels if k.source_logical_ids and k.source_logical_ids[0] == "s0.l0.kv_cache_store")
    assert tuple(p.port_name for p in kv_store_k.input_ports) == (
        "key",
        "value",
        "key_cache",
        "value_cache",
        "slot_mapping",
    )
    matched = [
        k for k in rank0_kernels
        if k.source_logical_ids and k.source_logical_ids[0].endswith(expected_op_suffix)
    ]
    assert len(matched) >= 1
    assert expected_abi_substring in matched[0].abi_binding.abi_id

    pred = sim.predict(step)
    assert pred.span_ns > 0
    assert pred.span_ms == pytest.approx(pred.span_ns / 1_000_000.0)
    assert pred.evaluated_origin is not None
    assert len(pred.evaluated_origin.kernels) == sum(len(ks) for _, ks in compiled.physical_plan.kernels_by_rank)
    assert NodeId("s0.l0.attn").value in {n.op_id for n in logical_nodes}


def test_static_gamma_edges_attn_res_and_hc_final_collapse() -> None:
    """Verify ``GAMMA_SOURCE`` static-gamma edge recognition, ``AttnResFwd``, and HC/TGR final collapse."""
    from mindie_agent.sim.catalog.implementation_evidence import GAMMA_SOURCE
    from mindie_agent.sim.modeling.static_gamma import _edges

    # 1. Static-gamma edge recognition on fused AddRmsNorm (unit-offset gamma_shift -> add_rmsnorm)
    lctx, hid, exp = _make_layer_context("qwen3.8-27b", sku="Ascend950DT_9582", layer_idx=3, layers_override=4)
    b = LogicalGraphBuilder(prefix="s0.l3", layer_idx=3, role="decode", stage=0, requests=("r0", "r1"), replica=0)
    nc = make_norm_context(b, lctx, exp)
    a = b.matmul(hid, weight_shape=(lctx.replica_ctx.model.hidden_size, lctx.replica_ctx.model.hidden_size), transpose_b=True, name="o_proj")
    r = b.matmul(hid, weight_shape=(lctx.replica_ctx.model.hidden_size, lctx.replica_ctx.model.hidden_size), transpose_b=True, name="res_src")
    emit_pre_norm(nc, a, layer_idx=3, role="ffn", prefix="s0.l3", residual=r)
    nodes = list(b.emit_logical_nodes())
    shift = _find_node(tuple(nodes), ".norm2.gamma_shift")
    assert shift.execution.lowering.native_source.value == GAMMA_SOURCE
    assert _edges(tuple(nodes)) == {"s0.l3.norm2": "s0.l3.norm2.gamma_shift"}

    # 2. AttnResFwd emits attention/ffn/final prefix ops binding attn_res/mlp_res/output_attn_res weights.
    ar_plan = replace(lctx.plan, residual_block_size=4, hyper_connections=False)
    ar_ctx = replace(lctx, plan=ar_plan)
    ar_nodes, _ = build_pre_norm_ops(ar_ctx, hid, ExplainAccumulator(), role="attention")
    ar_op = _find_node(ar_nodes, ".attention.attn_res_fwd")
    assert ar_op.execution.lowering.native_kind.value.value == "AttnResFwd"
    assert ar_op.source_boundary == "kernel"
    fin_nodes, _ = build_pre_norm_ops(ar_ctx, hid, ExplainAccumulator(), role="final")
    assert any(n.op_id.endswith(".final.attn_res_fwd") for n in fin_nodes)
    assert any(n.op_id.endswith(".final_norm") for n in fin_nodes)

    # 3. HC & TGR final collapse heads bind hc_head_* symbols cleanly.
    hc_plan = replace(lctx.plan, hyper_connections=True, hc_mult=4, hc_lowrank=0, residual_block_size=0)
    hc_fin, _ = build_pre_norm_ops(replace(lctx, plan=hc_plan), hid, ExplainAccumulator(), role="final")
    assert {"s0.l3.hc_head_proj", "s0.l3.hc_head_sigmoid", "s0.l3.hc_head_mix", "s0.l3.final_norm"} <= {n.op_id for n in hc_fin}
    tgr_plan = replace(lctx.plan, hyper_connections=True, hc_mult=4, hc_lowrank=64, residual_block_size=0)
    tgr_fin, _ = build_pre_norm_ops(replace(lctx, plan=tgr_plan), hid, ExplainAccumulator(), role="final")
    assert {"s0.l3.final.hc_head_norm", "s0.l3.final.hc_head_down", "s0.l3.final.hc_head_up", "s0.l3.final.hc_head_mix"} <= {n.op_id for n in tgr_fin}


def test_gemma4_v_norm_order_slices_minimax_m2_rope_and_qsa_gbsa_metadata() -> None:
    """Verify Gemma4 V-Norm order + 2D slice realizations, MiniMax-M2 fused RoPE, and QSA GBSA metadata."""
    # 1. Both Gemma4 paths index full-width coefficient rows, including proportional RoPE.
    for ly in (0, 5):
        lctx_g, hid_g, exp_g = _make_layer_context("gemma-4-31b", sku="Ascend950DT_9582", layer_idx=ly, layers_override=6)
        g_nodes, _ = build_gqa_attention_layer(lctx_g, hid_g, exp_g)
        suffixes = [n.op_id.removeprefix(f"s0.l{ly}.") for n in g_nodes]
        order = ["q_norm", "k_norm", "rope", "v_norm", "kv_cache_store"]
        assert sorted(order, key=suffixes.index) == order
        rope_node = _find_node(g_nodes, ".rope")
        assert rope_node.execution.lowering.kernel.value.value == "_triton_rope"
        assert rope_node.execution.lowering.native_kind.value.value == "_triton_rope"
        assert rope_node.execution.attention.rotary_dim.value == (512 if ly == 5 else 256)
        for stem, pname in ((".q_norm", "query"), (".k_norm", "key"), (".v_norm", "value")):
            reals = _find_node(g_nodes, stem).ports.affine_realizations
            assert len(reals) == 1 and reals[0].port_name == pname and reals[0].intent == "slice"

    # 2. MiniMax-M2 full-hidden QK-Norm fused into _apply_global_rmsnorm_kernel
    lctx_m2, hid_m2, exp_m2 = _make_layer_context("minimax-m2", sku="Ascend950DT_9582", layer_idx=0, layers_override=2)
    m2_nodes, _ = build_gqa_attention_layer(lctx_m2, hid_m2, exp_m2)
    m2_rope = _find_node(m2_nodes, ".rope")
    assert m2_rope.execution.lowering.kernel.value.value == "_apply_global_rmsnorm_kernel"
    assert m2_rope.data_deps == ("s0.l0.qk_local_stats", "s0.l0.qk_stats_allreduce")

    # 3. QSA/GBSA (qwen3.8-flash-next L3): single fused index_wq (no index_wk) + uniform vs mixed-q_len gbsa_metadata
    lctx_qsa, hid_qsa, exp_qsa = _make_layer_context("qwen3.8-flash-next", layer_idx=3, layers_override=4, bs=2, ctx_len=512)
    assert resolve_gqa_traits(lctx_qsa).indexer_mode == "qsa_pooled"
    uni_nodes, _ = build_gqa_attention_layer(lctx_qsa, hid_qsa, exp_qsa)
    uni_ids = {n.op_id for n in uni_nodes}
    assert "s0.l3.index_wq" in uni_ids and "s0.l3.index_wk" not in uni_ids
    assert "s0.l3.gbsa_metadata" not in uni_ids

    mixed_rctx = replace(lctx_qsa.replica_ctx, q_lens=(1, 2), active_tokens=3, seq_lens=(513, 514))
    mixed_hid = TensorValue("input", hid_qsa.dtype, TensorLayout.contiguous((3, lctx_qsa.replica_ctx.model.hidden_size)), "hidden", "ND")
    mixed_nodes, _ = build_gqa_attention_layer(replace(lctx_qsa, replica_ctx=mixed_rctx), mixed_hid, ExplainAccumulator())
    meta = _find_node(mixed_nodes, ".gbsa_metadata")
    assert meta.execution.lowering.native_kind.value.value == cann_symbols.GenericBlockSparseAttentionMetadata
    assert meta.execution.lowering.execution_core.value == "aicpu"


def test_cross_gen_kv_scatter_and_tnd_prefill_e2e() -> None:
    """Verify A3/A5 INT8 NZ scatter, A5 MXFP8 QFA scatter, and Arch22 fresh prefill TND layout."""
    for sku, kv_dt, expected_kv_abi in (
        ("Ascend910_9362", "int8", "aclnnScatterPaKvCache"),
        ("Ascend950DT_9582", "int8", "aclnnScatterPaKvCache"),
        ("Ascend950DT_9582", "mxfp8", "_C_ascend.npu_scatter_pa_kv_cache"),
    ):
        spec = sim.SimulationSpec(
            model="qwen3-32b", hardware=sim.HardwareTarget(sku=sku, num_devices=4), parallel=sim.ParallelSpec(tp=4),
            opt=sim.OptimizationSpec(quant="bf16", kv_cache_dtype=kv_dt, graph_capture="full_decode_only"),
            expert=sim.ExpertOverrides(layers=2), admission_tier="structural_probe",
        )
        comp = sim.compile_step(sim.resolve_step(sim.resolve_scenario(spec, enforce_production_admission=False), sim.DecodeRequest(bs=2, ctx=512)))
        assert comp.physical_plan is not None
        ks = {k.occurrence_key[-1]: k for k in comp.physical_plan.kernels_by_rank[0][1]}
        assert ks["s0.l0.kv_cache_store"].abi_binding.abi_id == expected_kv_abi

    # Fresh prefill uses TND layout (unpaged), decode uses PA_BBND
    pf_spec = sim.SimulationSpec(
        model="qwen3-32b", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4), parallel=sim.ParallelSpec(tp=4),
        opt=sim.OptimizationSpec(quant="bf16"), expert=sim.ExpertOverrides(layers=2), admission_tier="structural_probe",
    )
    pf_scen = sim.resolve_scenario(pf_spec, enforce_production_admission=False)
    pf_comp = sim.compile_step(sim.resolve_step(pf_scen, sim.PrefillRequest(bs=1, prompt_len=512)))
    assert pf_comp.physical_plan is not None
    pf_attn = next(k for k in pf_comp.physical_plan.kernels_by_rank[0][1] if k.occurrence_key[-1] == "s0.l0.attn")
    assert isinstance(pf_attn.spec, AttentionKernelSpec)
    assert pf_attn.spec.kv_layout == "TND" and not pf_attn.spec.paged.present


def test_minimax_prepare_gbsa_split_qkv_rope_and_curated_gqa_quant() -> None:
    """Verify MiniMax fused prepare+GBSA, GLM/StepFun split-QKV RoPE, and curated GQA quant alignment."""
    def _compile_layer_kernels(
        model: str, sku: str, tp: int, quant: str, layers: int, layer_idx: int, *, prefill: bool = False,
    ) -> dict[str, tuple[str, tuple[str, ...]]]:
        spec = sim.SimulationSpec(
            model=model, hardware=sim.HardwareTarget(sku=sku, num_devices=tp), parallel=sim.ParallelSpec(tp=tp),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
            opt=sim.OptimizationSpec(quant=quant, graph_capture="full_decode_only"),
            workload=sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=64),
            expert=sim.ExpertOverrides(layers=layers), admission_tier="counterfactual_hypothesis",
        )
        req = sim.PrefillRequest(bs=1, prompt_len=2048) if prefill else sim.DecodeRequest(bs=4, ctx=2048)
        step = sim.resolve_step(sim.resolve_scenario(spec), req)
        comp = sim.compile_step(step)
        assert comp.physical_plan is not None
        pred = sim.predict(step)
        assert pred.span_ns > 0
        pfx = f"s0.l{layer_idx}."
        return {
            k.source_logical_ids[0].removeprefix(pfx): (
                k.abi_binding.aclnn_symbol,
                k.abi_binding.device_kernel_expansion,
            )
            for k in comp.physical_plan.kernels_by_rank[0][1]
            if k.source_logical_ids and k.source_logical_ids[0].startswith(pfx)
        }

    # 1. MiniMax M3 (L0 dense vs L3 block-MSA) & MiniMax M3.1-Flash (L0 block-MSA)
    mm3_l0 = _compile_layer_kernels("minimax-m3", "Ascend910_9362", 8, "w8a8", 4, 0)
    assert mm3_l0["q_norm"][0] == cann_symbols.GemmaRmsNorm
    assert "kv_cache_store" in mm3_l0

    for mname, layers, sparse_idx in (("minimax-m3", 4, 3), ("minimax-m3.1-flash", 2, 0)):
        ks = _compile_layer_kernels(mname, "Ascend910_9362", 8, "w8a8", layers, sparse_idx)
        assert ks["rope"][0] == "_minimax_qknorm_rope_cache_kernel"
        assert ks["index_scores"][0] == cann_symbols.MsaIndexScore
        assert ks["gbsa_metadata"][0] == cann_symbols.GenericBlockSparseAttentionMetadata
        assert ks["attn"][1] == ("GenericBlockSparseAttention",)
        assert ks["qkv"][1] == ("QuantBatchMatmulV3",) and ks["o_proj"][1] == ("QuantBatchMatmulV3",)
        assert "q_norm" not in ks and "k_norm" not in ks and "kv_cache_store" not in ks and "index_cache_store" not in ks
        assert not any("Slice" in exp for _, exp in ks.values())

    # 2. GLM-4.5 & Step-3.5-Flash fused split_qkv_rmsnorm_rope (A3 1D vs A5 SIMT), zero Slice
    for mname, sku, quant, expect_rope in (
        ("glm-4.5", "Ascend910_9362", "bf16", "split_qkv_rmsnorm_rope_kernel"),
        ("glm-4.5", "Ascend950DT_9582", "bf16", "split_qkv_rmsnorm_rope_simt_kernel"),
        ("step-3.5-flash", "Ascend910_9362", "w8a8_dynamic", "split_qkv_rmsnorm_rope_kernel"),
        ("step-3.5-flash", "Ascend950DT_9582", "mxfp8", "split_qkv_rmsnorm_rope_simt_kernel"),
    ):
        ks = _compile_layer_kernels(mname, sku, 8, quant, 2, 0)
        assert ks["rope"][0] == expect_rope
        assert "q_norm" not in ks and "k_norm" not in ks
        assert not any("Slice" in exp for _, exp in ks.values())
        if mname == "step-3.5-flash":
            assert "rope.q_norm.gamma_shift" in ks and "rope.k_norm.gamma_shift" in ks

    # 3. Step-5-Preview (decode & prefill: BF16 attn exclusion + single shared indexer MXFP8 quant + GBSA)
    for is_prefill in (False, True):
        s5 = _compile_layer_kernels("step-5-preview", "Ascend950DT_9582", 8, "mxfp8", 4, 3, prefill=is_prefill)
        assert s5["rope"][0] == "split_qkv_rmsnorm_rope_simt_kernel"
        assert s5["qkv"][0] == cann_symbols.Matmul and s5["g_proj"][0] == cann_symbols.Matmul and s5["o_proj"][0] == cann_symbols.Matmul
        assert "qkv_quant" not in s5 and "g_proj_quant" not in s5 and "o_proj_quant" not in s5
        assert "index_wq_quant" in s5 and "index_wk_quant" not in s5 and "index_wz_quant" not in s5
        assert s5["gbsa_metadata"][0] == cann_symbols.GenericBlockSparseAttentionMetadata
        assert s5["attn"][1] == ("GenericBlockSparseAttention",)
        assert not any(
            "Slice" in exp
            for op_name, (_, exp) in s5.items()
            if not any(tok in op_name for tok in ("swiglu", "expert", "shared"))
        )

    # 4. Qwen3-32B (W8A8 & W8A8C8 -> DynamicQuant + QuantBatchMatmulV3) vs Step-3.7-Flash (BF16 attn exclusion)
    for q_tok in ("w8a8", "w8a8c8"):
        q3 = _compile_layer_kernels("qwen3-32b", "Ascend910_9362", 4, q_tok, 2, 0)
        assert q3["qkv_quant"][1] == ("DynamicQuant",) and q3["qkv"][1] == ("QuantBatchMatmulV3",)
        assert q3["o_proj_quant"][1] == ("DynamicQuant",) and q3["o_proj"][1] == ("QuantBatchMatmulV3",)
        assert q3["rope"][0] == "split_qkv_rmsnorm_rope_kernel"

    s37 = _compile_layer_kernels("step-3.7-flash", "Ascend910_9362", 8, "w8a8_dynamic", 2, 0)
    assert s37["qkv"][1] == ("MatMulV2",) and s37["g_proj"][1] == ("MatMulV2",) and s37["o_proj"][1] == ("MatMulV2",)
    assert "qkv_quant" not in s37 and "g_proj_quant" not in s37 and "o_proj_quant" not in s37
    assert s37["rope"][0] == "split_qkv_rmsnorm_rope_kernel"


def test_gqa_mxfp8_qfa_gbsa_reuse_step5_guard_and_float_exclusions() -> None:
    """Regression coverage for mxfp8_qfa KV quant, GBSA reuse/threshold, Step-5 guard, and GQA exclusions."""
    # 1. mxfp8_qfa via model_spec.quant kv_dtype="mxfp8" compiles without attention ABI mismatch.
    spec_mx = sim.SimulationSpec(
        model="qwen3.5-397b-a17b",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=8),
        parallel=sim.ParallelSpec(tp=8, ep=8),
        opt=sim.OptimizationSpec(quant="w4a8"),
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="counterfactual_hypothesis",
    )
    sc_mx = sim.resolve_scenario(spec_mx, enforce_production_admission=False)
    mq = sc_mx.model_spec.quant.value
    sc_mx_kv = replace(sc_mx, model_spec=replace(sc_mx.model_spec, quant=Slot.of(replace(mq, kv_dtype="mxfp8"))))
    comp_mx = sim.compile_step(sim.resolve_step(sc_mx_kv, sim.DecodeRequest(bs=2, ctx=256)))
    assert comp_mx.physical_plan is not None
    assert sim.predict(comp_mx).span_ns > 0

    # 2. block_msa decode reuses GBSA metadata across layers (1 emission across 4 layers)
    #    and qsa_pooled prefill <= 24576 omits GBSA metadata.
    spec_mm = sim.SimulationSpec(
        model="minimax-m3.1-flash",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, ep=4),
        expert=sim.ExpertOverrides(layers=4),
        admission_tier="counterfactual_hypothesis",
    )
    comp_mm = sim.compile_step(sim.resolve_step(sim.resolve_scenario(spec_mm, enforce_production_admission=False), sim.DecodeRequest(bs=2, ctx=4096)))
    assert comp_mm.physical_plan is not None
    gbsa_cnt = sum(
        1 for k in comp_mm.physical_plan.kernels_by_rank[0][1]
        if any("GenericBlockSparseAttentionMetadata" in d for d in k.abi_binding.device_kernel_expansion)
    )
    assert gbsa_cnt == 1

    lctx_qsa, _, exp_qsa = _make_layer_context(
        "qwen3.8-flash-next", sku="Ascend950DT_9582", tp=4, layer_idx=3, layers_override=4, bs=1, ctx_len=4096,
    )
    qsa_pre_step = sim.resolve_step(lctx_qsa.replica_ctx.scenario, sim.PrefillRequest(bs=1, prompt_len=4096))
    qsa_pre_rctx = replace(
        lctx_qsa.replica_ctx, step=qsa_pre_step, role="prefill", active_tokens=4096, padded_tokens=4096,
        q_lens=(4096,), context_lens=(0,), seq_lens=(4096,),
    )
    hid_qsa = TensorValue(
        producer="s0.l2.ffn_residual_add", dtype=qsa_pre_rctx.act_dtype,
        layout=TensorLayout.contiguous((4096, qsa_pre_rctx.model.hidden_size)), output="output", layout_kind="ND",
    )
    qsa_nodes, _ = build_gqa_attention_layer(replace(lctx_qsa, replica_ctx=qsa_pre_rctx), hid_qsa, exp_qsa)
    assert not any(n.op_id.endswith(".gbsa_metadata") for n in qsa_nodes)

    # 3. Step-5 region_csa guard raises ModelingError when local_kv_heads > 1.
    spec_s5 = sim.SimulationSpec(
        model="step-5-preview",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=2),
        parallel=sim.ParallelSpec(tp=2, ep=2),
        expert=sim.ExpertOverrides(layers=4),
        admission_tier="counterfactual_hypothesis",
    )
    with pytest.raises(ModelingError, match="step5_region_csa_requires_single_local_kv_head"):
        sim.compile_step(sim.resolve_step(sim.resolve_scenario(spec_s5, enforce_production_admission=False), sim.DecodeRequest(bs=2, ctx=256)))

    # 4. GQA honors scenario.model_spec.quant exclusions=("attn",) -> dense Matmul, never QuantBatchMatmulV3.
    spec_ex = sim.SimulationSpec(
        model="qwen3-32b",
        hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=4),
        parallel=sim.ParallelSpec(tp=4),
        opt=sim.OptimizationSpec(quant="w8a8"),
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="counterfactual_hypothesis",
    )
    sc_ex = sim.resolve_scenario(spec_ex, enforce_production_admission=False)
    sc_ex = replace(sc_ex, model_spec=replace(sc_ex.model_spec, quant=Slot.of(replace(sc_ex.model_spec.quant.value, exclusions=("attn",)))))
    comp_ex = sim.compile_step(sim.resolve_step(sc_ex, sim.DecodeRequest(bs=2, ctx=256)))
    assert comp_ex.physical_plan is not None
    attn_devs = {
        d
        for k in comp_ex.physical_plan.kernels_by_rank[0][1]
        if any(oid.endswith((".qkv", ".q_proj", ".o_proj")) for oid in k.source_logical_ids)
        for d in k.abi_binding.device_kernel_expansion
    }
    assert attn_devs and "QuantBatchMatmulV3" not in attn_devs


def test_w2d_gqa_mrope_triton_rope_fia_3d_and_msa_shapes() -> None:
    """Verify split_qkv_rmsnorm_mrope, nightly _triton_rope, 3D FIA query, and MsaIndexScore block topk."""
    # 1. Qwen3.6 A5 packed-gate GQA fuses into split_qkv_rmsnorm_mrope_kernel with 3D FIA query.
    spec_q36 = sim.SimulationSpec(
        model="qwen3.6-35b-a3b",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=1),
        parallel=sim.ParallelSpec(tp=1, ep=1),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="hf_fp8_block", graph_capture="full_decode_only"),
        expert=sim.ExpertOverrides(layers=4),
        admission_tier="counterfactual_hypothesis",
    )
    comp_q36 = sim.compile_step(sim.resolve_step(sim.resolve_scenario(spec_q36, enforce_production_admission=False), sim.DecodeRequest(bs=4, ctx=512)))
    assert comp_q36.physical_plan is not None
    ks_q36 = {k.source_logical_ids[0]: k for k in comp_q36.physical_plan.kernels_by_rank[0][1] if k.source_logical_ids}
    assert ks_q36["s0.l3.rope"].abi_binding.abi_id == "split_qkv_rmsnorm_mrope_kernel"
    assert ks_q36["s0.l3.attn"].inputs[0].logical_shape == (4, 16, 256)
    assert sim.predict(comp_q36).span_ns > 0

    # 2. Qwen3-30B-A3B nightly keeps QK-norm + _triton_rope unfused, rc1 uses split_qkv_rmsnorm_rope with 3D FIA.
    for pin, expect_rope in (("nightly", "_triton_rope"), ("rc1", "split_qkv_rmsnorm_rope_kernel")):
        spec_q30 = sim.SimulationSpec(
            model="qwen3-30b-a3b",
            hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=2),
            parallel=sim.ParallelSpec(tp=2, ep=2),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin=pin),
            opt=sim.OptimizationSpec(quant="bf16", graph_capture="full_decode_only"),
            expert=sim.ExpertOverrides(layers=1),
            admission_tier="counterfactual_hypothesis",
        )
        comp_q30 = sim.compile_step(sim.resolve_step(sim.resolve_scenario(spec_q30, enforce_production_admission=False), sim.DecodeRequest(bs=4, ctx=512)))
        assert comp_q30.physical_plan is not None
        ks_q30 = {k.source_logical_ids[0]: k for k in comp_q30.physical_plan.kernels_by_rank[0][1] if k.source_logical_ids}
        assert ks_q30["s0.l0.rope"].abi_binding.abi_id == expect_rope
        assert ks_q30["s0.l0.attn"].inputs[0].logical_shape == (4, 16, 128)
        assert ks_q30["s0.l0.attn"].outputs[0].logical_shape == (4, 16, 128)
        assert sim.predict(comp_q30).span_ns > 0

    # 3. MiniMax-M3.1 block_msa MsaIndexScore uses 3D q=(4,2,128) and candidate_topk_blocks=16 output (2,4,16).
    spec_mm = sim.SimulationSpec(
        model="minimax-m3.1",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(dp=2, tp=2, ep=4),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="mxfp8", fused_mc2=2, graph_capture="full_decode_only"),
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="counterfactual_hypothesis",
    )
    comp_mm = sim.compile_step(sim.resolve_step(sim.resolve_scenario(spec_mm, enforce_production_admission=False), sim.DecodeRequest(bs=4, ctx=2048)))
    assert comp_mm.physical_plan is not None
    ks_mm = {k.source_logical_ids[0]: k for k in comp_mm.physical_plan.kernels_by_rank[0][1] if k.source_logical_ids}
    msa = ks_mm["s0.l0.index_scores"]
    assert msa.abi_binding.aclnn_symbol == cann_symbols.MsaIndexScore
    assert msa.inputs[0].logical_shape == (4, 2, 128)
    assert msa.outputs[0].logical_shape == (2, 4, 16)
    assert ks_mm["s0.l0.gbsa_metadata"].inputs[0].logical_shape == (2, 4, 16)
    assert sim.predict(comp_mm).span_ns > 0


def test_w2e_qsa_index_scores_step5_region_csa_mxfp8_qfa_and_oproj_order() -> None:
    """Verify Qwen4 qsa_pooled LightningIndexerV2, Step-5 region_csa, Qwen3.5 QFA k_scale_scatter, and o_proj input order."""
    # 1. Qwen4 qsa_pooled index_scores produces clean 3D index_q_view + aclnnLightningIndexerV2 contract.
    for model_id, sku in (("qwen4-35b-a3b", "Ascend950DT_9582"), ("qwen3.8-flash-next", "Ascend910_9362")):
        lctx_q4, hid_q4, exp_q4 = _make_layer_context(model_id, sku=sku, tp=4, layer_idx=3, layers_override=4, bs=4, ctx_len=512)
        q4_nodes, _ = build_gqa_attention_layer(lctx_q4, hid_q4, exp_q4)
        idx_score = _find_node(q4_nodes, ".index_scores")
        assert idx_score.execution.lowering.native_kind.value.value == cann_symbols.LightningIndexerV2
        assert idx_score.ports.tensor_inputs[0].shape.value == (4, lctx_q4.plan.index_heads, lctx_q4.plan.index_dim)
        assert any(n.op_id.endswith(".index_q_view") and n.semantic_kind == "view" for n in q4_nodes)

    # 2. Step-5-Preview A5 emits _update_decode + IndexerRegionScore + index_weights_fp32 (Cast).
    spec_s5 = sim.SimulationSpec(
        model="step-5-preview", hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, ep=4, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="full_decode_only", flashcomm1=False),
        expert=sim.ExpertOverrides(layers=4), admission_tier="counterfactual_hypothesis",
    )
    comp_s5 = sim.compile_step(sim.resolve_step(sim.resolve_scenario(spec_s5, enforce_production_admission=False), sim.DecodeRequest(bs=4, ctx=512)))
    assert comp_s5.physical_plan is not None
    abis_s5 = {k.abi_binding.abi_id for k in comp_s5.physical_plan.kernels_by_rank[0][1]}
    assert "_update_decode" in abis_s5 and "IndexerRegionScore" in abis_s5
    assert sim.predict(comp_s5).span_ns > 0

    # 3. Qwen3.5-397B mxfp8_qfa emits k_mxfp8_quant + v_mxfp8_inv_scale/v_mxfp8_quant + k_scale_scatter (ScatterNdUpdateSk).
    spec_q35 = sim.SimulationSpec(
        model="qwen3.5-397b-a17b", hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, ep=4, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="w4a8_mxfp", kv_cache_dtype="mxfp8", graph_capture="full_decode_only", flashcomm1=False),
        expert=sim.ExpertOverrides(layers=4), admission_tier="counterfactual_hypothesis",
    )
    comp_q35 = sim.compile_step(sim.resolve_step(sim.resolve_scenario(spec_q35, enforce_production_admission=False), sim.DecodeRequest(bs=4, ctx=512)))
    assert comp_q35.physical_plan is not None
    abis_q35 = {k.abi_binding.abi_id for k in comp_q35.physical_plan.kernels_by_rank[0][1]}
    assert "ScatterNdUpdateSk" in abis_q35
    assert sim.predict(comp_q35).span_ns > 0

    # 4. All Gemma-4 layers bind Triton RoPE. o_proj takes the activation before its weight.
    spec_g4 = sim.SimulationSpec(
        model="gemma-4-31b", hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=4),
        parallel=sim.ParallelSpec(tp=4),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="full_decode_only"),
        expert=sim.ExpertOverrides(layers=6), admission_tier="counterfactual_hypothesis",
    )
    comp_g4 = sim.compile_step(sim.resolve_step(sim.resolve_scenario(spec_g4, enforce_production_admission=False), sim.DecodeRequest(bs=1, ctx=512)))
    assert comp_g4.physical_plan is not None
    ropes = [k for k in comp_g4.physical_plan.kernels_by_rank[0][1] if k.abi_binding.abi_id == "_triton_rope"]
    assert [k.occurrence_key[-1] for k in ropes] == [f"s0.l{layer}.rope" for layer in range(6)]
    assert all(k.abi_binding.device_kernel_expansion == ("_triton_rope",) for k in ropes)
    o_proj_k = next(k for k in comp_g4.physical_plan.kernels_by_rank[0][1] if any("l0.o_proj" in s for s in k.source_logical_ids))
    assert not o_proj_k.inputs[0].name.endswith(".weight")


def test_w2f_qwen4_index_q_view_sel_topk_minimax_m31_qkv_and_pcp_kv_gather() -> None:
    """Verify Qwen4 contiguous index_q_view + sel_topk=512, MiniMax-M3.1 fused 4992 QKV, and GQA PCP decode kv_gather."""
    # 1. Qwen4 BF16 TP4 & Qwen3.8-flash-next W4A8 compile+predict cleanly (no invalid_bit_affine_geometry) with sel_topk=512.
    for model_id, quant in (("qwen4-35b-a3b", "bf16"), ("qwen3.8-flash-next", "w4a8_dynamic")):
        spec_q4 = sim.SimulationSpec(
            model=model_id, hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
            parallel=sim.ParallelSpec(tp=4, ep=4),
            opt=sim.OptimizationSpec(quant=quant, graph_capture="full_decode_only"),
            expert=sim.ExpertOverrides(layers=4), admission_tier="counterfactual_hypothesis",
        )
        comp_q4 = sim.compile_step(sim.resolve_step(sim.resolve_scenario(spec_q4, enforce_production_admission=False), sim.DecodeRequest(bs=16, ctx=4096)))
        assert comp_q4.physical_plan is not None
        idx_k = next(k for k in comp_q4.physical_plan.kernels_by_rank[0][1] if any(s.endswith(".index_scores") for s in k.source_logical_ids))
        assert tuple(idx_k.inputs[0].logical_shape) == (16, 4, 128)
        assert tuple(idx_k.outputs[0].logical_shape) == (16, 512)
        assert sim.predict(comp_q4).span_ns > 0

    # 2. MiniMax-M3.1 W8A8 TP2 BSPD4 fuses index_q+index_k into QKV (4,6144->4,4992) with zero separate index GEMMs.
    spec_mm = sim.SimulationSpec(
        model="minimax-m3.1", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=2),
        parallel=sim.ParallelSpec(tp=2, ep=2),
        opt=sim.OptimizationSpec(quant="w8a8_dynamic", graph_capture="full_decode_only"),
        expert=sim.ExpertOverrides(layers=2), admission_tier="counterfactual_hypothesis",
    )
    comp_mm = sim.compile_step(sim.resolve_step(sim.resolve_scenario(spec_mm, enforce_production_admission=False), sim.DecodeRequest(bs=4, ctx=32768)))
    assert comp_mm.physical_plan is not None
    ks_mm = comp_mm.physical_plan.kernels_by_rank[0][1]
    qkv_k = next(k for k in ks_mm if any(s.endswith("l0.qkv") for s in k.source_logical_ids))
    assert tuple(qkv_k.outputs[0].logical_shape) == (4, 4992)
    assert not any(any(s.endswith((".index_wq", ".index_wk")) for s in k.source_logical_ids) for k in ks_mm)
    msa_k = next(k for k in ks_mm if any(s.endswith("l0.index_scores") for s in k.source_logical_ids))
    assert msa_k.abi_binding.abi_id == "MsaIndexScore"
    assert tuple(msa_k.inputs[0].logical_shape) == (4, 2, 128)
    assert tuple(msa_k.outputs[0].logical_shape) == (2, 4, 16)
    assert sim.predict(comp_mm).span_ns > 0

    # 3. Qwen4 PCP2 decode emits kv_gather hcom_allGather on GQA layers.
    spec_pcp = sim.SimulationSpec(
        model="qwen4-35b-a3b", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=2, pcp=2, ep=4),
        opt=sim.OptimizationSpec(quant="w8a8_dynamic", flashcomm1=True, graph_capture="full_decode_only"),
        expert=sim.ExpertOverrides(layers=4), admission_tier="counterfactual_hypothesis",
    )
    comp_pcp = sim.compile_step(sim.resolve_step(sim.resolve_scenario(spec_pcp, enforce_production_admission=False), sim.DecodeRequest(bs=16, ctx=4096)))
    assert comp_pcp.physical_plan is not None
    kv_ags = [k for k in comp_pcp.physical_plan.kernels_by_rank[0][1] if any(s.endswith(".kv_gather") for s in k.source_logical_ids)]
    assert len(kv_ags) == 1 and kv_ags[0].abi_binding.abi_id == "hcom_allGather"
    assert sim.predict(comp_pcp).span_ns > 0


def test_single_pass_zero_kernel_control_and_policy_norm_unit_offset() -> None:
    """Structural control ops auto-receive launch_count=0 and unit-offset lowering follows SpNormMechanismPolicy."""
    assert "node_patches" not in {f.name for f in fields(NormResidualContext)}
    lctx, _hid, _exp = _make_layer_context("qwen3.8-27b", sku="Ascend950DT_9582", layer_idx=0, layers_override=2)
    b = LogicalGraphBuilder(
        prefix="s0.l0", layer_idx=0, role="decode", stage=0, requests=lctx.replica_ctx.request_ids, replica=0,
    )
    ev = b.record_event(EventId("sync_ev"), stream_id=StreamId("main"))
    b.declare_state(StateHandleId("dummy_state"), "kv_latent")
    sp_v = b.begin_state_transaction(TransactionId("tx_sync"), StateHandleId("dummy_state"))
    emitted = b.emit_logical_nodes()
    ev_node = next(n for n in emitted if n.op_id == ev.value)
    pub_node = next(n for n in emitted if n.op_id == sp_v.value)
    assert ev_node.execution.lowering.launch_count == Slot.of(0)
    assert pub_node.execution.lowering.launch_count == Slot.of(0)

    m3_lctx, m3_hid, m3_exp = _make_layer_context("minimax-m3", sku="Ascend950DT_9582", layer_idx=0, layers_override=2)
    m3_nodes, _ = build_pre_norm_ops(m3_lctx, m3_hid, m3_exp, role="attention")
    assert any(n.semantic_kind == "elementwise" and n.execution.lowering.native_source.present for n in m3_nodes)
