# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock tests for the clean-sheet L5 linear/recurrent attention micro-capsule.

Covers:
* GDN (Gated DeltaNet) Prefill (A5 chunked CANN + A3 5-stage Triton chunked),
  Decode (recurrent), Verify (multi-token + transactional ``recover_ssm``),
  and hybrid GDN structural traits (``norm_unit_offset``, ``interleaved`` layout);
* KDA (Kimi Delta Attention) Prefill, Decode, Verify (``_kda_recoverssm_verify_kernel``
  rollback transaction), unpacked vs packed QKV, low-rank decay, full-rank vs
  low-rank output gate, and in-kernel vs pre-kernel beta gating;
* CausalConv1d Prefill (``varlen``) vs Decode/Verify (``incremental`` rolling update)
  with four-layer ``conv_state`` & ``ssm_state`` pool-vs-active-slot decoupling;
* Independent ``ir/conservation.py`` admission & negative tamper rejection,
  IR provenance purity, and real backend ``Engine`` execution.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from math import prod

import pytest
from mindie_agent import sim
from mindie_agent.sim.agent.api import CompiledStep
from mindie_agent.sim.catalog.checkpoint_reader import (
    lookup_curated_checkpoint,
    quant_spec_from_checkpoint_map,
)
from mindie_agent.sim.catalog.obligation_deriver import (
    ObligationDerivationContext,
    bind_logical_boundary,
    derive_source_ledger,
)
from mindie_agent.sim.catalog.quant import parse_quant_recipe
from mindie_agent.sim.frontend.attn_linear import (
    build_gdn_attention_layer,
    build_linear_attention_layer,
    conv_state_four_layer_geometry,
    recurrent_state_four_layer_geometry,
)
from mindie_agent.sim.frontend.common import (
    ExplainAccumulator,
    LayerBuildContext,
    ReplicaBuildContext,
    build_capture_declaration,
)
from mindie_agent.sim.frontend.driver import _build_parallel_topology, build_logical_graph
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DTypeCode, ModelingError
from mindie_agent.sim.ir.conservation import StepBoundary, verify_state_and_event_invariants
from mindie_agent.sim.ir.logical_graph import (
    LogicalModelGraph,
    LogicalOpNode,
    SpeculativeContract,
)
from mindie_agent.sim.ir.op_contracts import SequenceLengthPair
from mindie_agent.sim.ir.op_semantics import NormPointwiseSemantics
from mindie_agent.sim.ir.provenance import EMPTY_PROVENANCE
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.resolve.deployment import deployment_primitives
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue
from mindie_agent.sim.spec.types import DecodeRequest, PrefillRequest, VerifyRequest


def _rank0_nodes(compiled: CompiledStep) -> tuple[LogicalOpNode, ...]:
    vp = compiled.verified_program
    assert vp is not None
    for rank, nodes in vp.graph.nodes_by_rank:
        if rank == 0:
            return nodes
    raise AssertionError("rank 0 missing from verified_program.graph")


def _find_node(nodes: tuple[LogicalOpNode, ...], op_id: str) -> LogicalOpNode:
    for node in nodes:
        if node.op_id == op_id:
            return node
    raise AssertionError(f"missing expected logical op {op_id!r}")


def _kda_missing_l0_bindings(
    model: str,
    req: PrefillRequest | DecodeRequest | VerifyRequest,
    *,
    speculation: sim.SpeculationSpec | None = None,
) -> tuple[tuple[LogicalOpNode, ...], list[str]]:
    """Build logical graph & verify zero missing Layer-0 linear/KDA/conv/ssm obligations."""
    spec = sim.SimulationSpec(
        model=model,
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=8),
        parallel=sim.ParallelSpec(tp=8, ep=8),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(graph_capture="eager", fused_mc2=0),
        speculation=speculation if speculation is not None else sim.SpeculationSpec(),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=64),
        admission_tier="counterfactual_hypothesis",
        expert=sim.ExpertOverrides(layers=1),
    )
    sc = sim.resolve_scenario(spec, enforce_production_admission=False)
    st = sim.resolve_step(sc, req)
    res = build_logical_graph(st)
    built_graph = res
    spine = CanonicalOriginSpine(built_graph.deployment, primitive_table=Slot.of(deployment_primitives(built_graph.step.scenario)), resource_fusion=False)
    env = spine.resolve_environment(built_graph.request, scenario=built_graph.deployment.contract)
    sp = st.scenario.speculation
    spec_contract = (
        SpeculativeContract("mtp", sp.proposal_tokens, sp.expected_acceptance_length)
        if sp.method == "mtp" and sp.proposal_tokens > 0
        else SpeculativeContract("none", 0, 1.0)
    )
    g = LogicalModelGraph(
        model_id=built_graph.deployment.contract.model.name,
        checkpoint_quant=env.checkpoint_quant,
        parallel=_build_parallel_topology(built_graph.deployment, env),
        phase="prefill" if st.phase == "prefill" else "decode",
        role="colocated",
        batch_size=req.bs,
        prompt_tokens=built_graph.request.tokens,
        context_tokens=built_graph.request.context,
        speculative=spec_contract,
        nodes_by_rank=res.nodes_by_rank,
    )
    verify_state_and_event_invariants(g)
    src_boundary = StepBoundary(
        built_graph.request.phase, built_graph.request.tokens, built_graph.request.context, req.bs, built_graph.request.scope,
    )
    src_ctx = replace(ObligationDerivationContext.from_runtime(built_graph.deployment.runtime), sample_prefill_logits=True)
    ledger_req = replace(built_graph.request, requests=(), requests_by_replica=tuple(sorted(dict(built_graph.request.requests_by_replica).items())))
    ledger = derive_source_ledger(built_graph.deployment.contract.model, env.checkpoint_quant, src_ctx, ledger_req, src_boundary)
    packed = {
        (r, n.op_id): tuple(p.port for p in n.ports.packed_projection_slices)
        for r, ns in g.nodes_by_rank
        for n in ns
        if n.ports.packed_projection_slices
    }
    bound = bind_logical_boundary(g, built_graph.deployment.contract.model, src_ctx, ledger_req, src_boundary, packed_projection_ports=packed)
    ext = [a.binding for _, rns in bound.nodes_by_rank for n in rns for a in n.source_bindings]
    miss_l0_linear = [
        f"{m.consumer_role}:{m.source_id}"
        for m in (Counter(ledger.input_bindings) - Counter(ext)).elements()
        if m.consumer_replica == 0
        and m.consumer_layer_exec_idx == Slot.of(0)
        and (
            m.consumer_role.startswith(("kda", "linear", "short_conv", "recurrent", "conv", "ssm"))
            or "kda" in str(m.source_id)
            or "conv" in str(m.source_id)
            or "A_log" in str(m.source_id)
            or "dt_bias" in str(m.source_id)
        )
    ]
    rank0 = next(ns for r, ns in res.nodes_by_rank if r == 0)
    return rank0, miss_l0_linear


@pytest.mark.parametrize("sku", ["Ascend950DT_9582", "Ascend910_9362"])
def test_linear_gdn_prefill_decode_verify_a5_and_a3_real_engine(sku: str) -> None:
    """GDN Prefill, Decode, and Verify MTP rollback compile & run on real Engine on both A5 and A3."""
    base = sim.SimulationSpec(
        model="qwen3.5-35b-a3b",
        hardware=sim.HardwareTarget(sku=sku, num_devices=4),
        parallel=sim.ParallelSpec(tp=4, ep=4),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(graph_capture="eager", fused_mc2=0),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=64),
        admission_tier="counterfactual_hypothesis",
        expert=sim.ExpertOverrides(layers=4),
    )
    sc = sim.resolve_scenario(base, enforce_production_admission=False)

    # 1. Prefill: A5 single-op chunked GDN vs A3 5-stage Triton chunked GDN + CausalConv1d varlen.
    pre_compiled = sim.compile_step(sim.resolve_step(sc, sim.PrefillRequest(bs=2, prompt_len=256)))
    pre_res = sim.predict(pre_compiled)
    assert pre_res.span_ns > 0.0
    pre_nodes = _rank0_nodes(pre_compiled)
    conv_pre = _find_node(pre_nodes, "s0.l0.short_convolution")
    assert conv_pre.semantic_kind == "causal_conv1d_fn"
    assert conv_pre.execution.kernels.value.recurrent.value.variant == "causal_conv_prefill"
    assert conv_pre.execution.kernels.value.recurrent.value.causal_conv.value.mode == "varlen"
    gdn_pre = _find_node(pre_nodes, "s0.l0.gdn")
    recurrent = gdn_pre.execution.kernels.value.recurrent.value
    chunk = 64 if sku == "Ascend910_9362" else 32
    assert recurrent.variant == f"gdn_prefill_chunk{chunk}"
    assert recurrent.gdn.value.chunk_size == recurrent.gdn.value.bt == chunk
    if sku == "Ascend910_9362":
        op_ids = {n.op_id for n in pre_nodes}
        assert {
            "s0.l0.chunk_products", "s0.l0.triangular_solve", "s0.l0.wy_transform",
            "s0.l0.gdn", "s0.l0.gdn_output",
        } <= op_ids
    else:
        assert gdn_pre.execution.kernels.value.packed_gdn_prefill_inputs == Slot.of(True)

    # 2. Decode: recurrent GDN + CausalConv1d incremental rolling update + in-place state versioning.
    dec_compiled = sim.compile_step(sim.resolve_step(sc, sim.DecodeRequest(bs=4, ctx=512)))
    dec_res = sim.predict(dec_compiled)
    assert dec_res.span_ns > 0.0
    dec_nodes = _rank0_nodes(dec_compiled)
    conv_dec = _find_node(dec_nodes, "s0.l0.short_convolution")
    assert conv_dec.semantic_kind == "short_convolution"
    assert conv_dec.execution.kernels.value.recurrent.value.variant == "causal_conv_update"
    assert conv_dec.execution.kernels.value.recurrent.value.causal_conv.value.rolling_update is True
    assert conv_dec.execution.lowering.native_implementation.value.abi_id == Slot.of("aclnnCausalConv1d")
    assert dec_compiled.physical_plan is not None
    dec_conv_kernel = next(
        k for k in dec_compiled.physical_plan.kernels_by_rank[0][1]
        if k.occurrence_key[-1] == "s0.l0.short_convolution"
    )
    assert dec_conv_kernel.abi_binding.aclnn_symbol == "aclnnCausalConv1d"
    assert len(conv_dec.state_aliases) == 1
    assert conv_dec.state_aliases[0].input_state.version == 0
    assert conv_dec.state_aliases[0].output_state.version == 1
    gdn_dec = _find_node(dec_nodes, "s0.l0.gdn")
    assert gdn_dec.execution.kernels.value.recurrent.value.variant == "gdn_decode"
    assert len(gdn_dec.state_aliases) == 1
    assert gdn_dec.state_aliases[0].output_state.version == 1

    # 3. Verify MTP: transactional conv_tx + ssm_tx rollback + executable recover_ssm on real Engine.
    mtp_spec = replace(base, speculation=sim.SpeculationSpec(method="mtp", proposal_tokens=3))
    sc_mtp = sim.resolve_scenario(mtp_spec, enforce_production_admission=False)
    ver_compiled = sim.compile_step(
        sim.resolve_step(sc_mtp, sim.VerifyRequest(bs=4, ctx=512, proposal_tokens=3, accepted_tokens=2)),
    )
    ver_res = sim.predict(ver_compiled)
    assert ver_res.span_ns > dec_res.span_ns
    ver_nodes = _rank0_nodes(ver_compiled)
    ver_ids = {n.op_id for n in ver_nodes}
    assert {
        "s0.l0.conv_tx_begin", "s0.l0.short_convolution", "s0.l0.conv_tx_rollback",
        "s0.l0.ssm_tx_begin", "s0.l0.gdn", "s0.l0.ssm_tx_rollback", "s0.l0.recover_ssm",
    } <= ver_ids
    conv_rb = _find_node(ver_nodes, "s0.l0.conv_tx_rollback")
    ssm_rb = _find_node(ver_nodes, "s0.l0.ssm_tx_rollback")
    assert conv_rb.state_transactions[0].action == "rollback"
    assert ssm_rb.state_transactions[0].action == "rollback"
    assert conv_rb.state_transactions[0].accepted_tokens == Slot.of(8)
    assert ssm_rb.state_transactions[0].accepted_tokens == Slot.of(8)


def test_linear_gdn_hybrid_traits_interleaved_and_unit_offset() -> None:
    """Verify dense-FFN GDN end-to-end and hybrid GDN traits (norm_unit_offset=False, interleaved layout)."""
    # 1. End-to-end dense-FFN GDN (qwen3.5-27b, norm_unit_offset=True).
    spec = sim.SimulationSpec(
        model="qwen3.5-27b",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, ep=1),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(graph_capture="eager", fused_mc2=0),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=64),
        admission_tier="counterfactual_hypothesis",
        expert=sim.ExpertOverrides(layers=4),
    )
    sc = sim.resolve_scenario(spec, enforce_production_admission=False)
    dec_c = sim.compile_step(sim.resolve_step(sc, sim.DecodeRequest(bs=4, ctx=512)))
    assert sim.predict(dec_c).span_ns > 0.0
    nodes_27b = _rank0_nodes(dec_c)
    norm1_27b = _find_node(nodes_27b, "s0.l0.norm1")
    assert isinstance(norm1_27b.semantics.value, NormPointwiseSemantics)
    gamma_shift_27b = _find_node(nodes_27b, "s0.l0.norm1.gamma_shift")
    assert gamma_shift_27b.op_id in norm1_27b.data_deps

    # 2. Direct hybrid GDN (qwen4-35b-a3b: norm_unit_offset=False) + interleaved QKVZ/BA layout.
    q4_spec = sim.SimulationSpec(
        model="qwen4-35b-a3b",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, ep=4),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(graph_capture="eager", fused_mc2=0),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=64),
        admission_tier="counterfactual_hypothesis",
    )
    q4_sc = sim.resolve_scenario(q4_spec, enforce_production_admission=False)
    q4_step = sim.resolve_step(q4_sc, sim.DecodeRequest(bs=4, ctx=512))
    q4_res = build_logical_graph(q4_step)
    q4_l0 = next(ns for r, ns in q4_res.nodes_by_rank if r == 0)
    hc_norm_q4 = _find_node(q4_l0, "s0.l0.attention.hc_norm")
    assert isinstance(hc_norm_q4.semantics.value, NormPointwiseSemantics)
    assert _find_node(q4_l0, "s0.l1.gdn_qkvz").logical_inputs[0].shape[-1] == q4_sc.model_spec.hidden_size

    # Exercise interleaved gdn_layout via build_gdn_attention_layer directly (zero model-name branching).
    built_graph = q4_res
    base_plan = built_graph.deployment.contract.model.layer_plans[0]
    interleaved_plan = replace(base_plan, gdn_layout="interleaved", norm_unit_offset=False)
    views = dict(built_graph.request.requests_by_replica)[0]
    q_lens = tuple(v.q_len for v in views)
    ctx_lens = tuple(v.context for v in views)
    seq_lens = tuple(v.q_len + v.context for v in views)
    active_tokens = sum(q_lens)
    rctx = ReplicaBuildContext(
        scenario=q4_sc, step=q4_step, runtime=built_graph.deployment.runtime, machine=built_graph.deployment.contract.hardware, request_views=dict(built_graph.request.requests_by_replica), model=built_graph.deployment.contract.model, replica=0,
        stage=0, role="decode", views=views, request_ids=tuple(v.request_id for v in views),
        active_tokens=active_tokens, padded_tokens=active_tokens, logit_rows=len(views),
        q_lens=q_lens, context_lens=ctx_lens, seq_lens=seq_lens,
        sequence_pairs=tuple(SequenceLengthPair(q, k) for q, k in zip(q_lens, seq_lens, strict=True)),
        act_dtype=DTypeCode.BF16, kv_dtype=DTypeCode.BF16, index_dtype=DTypeCode.INT32,
        block_size=128, kernel_block_size=128, kv_pool_num_blocks=q4_res.kv_pool_num_blocks,
        capture_intent=q4_res.capture_intent, capture_decl=build_capture_declaration(q4_step, active_tokens, 0),
    )
    ctx = LayerBuildContext(replica_ctx=rctx, layer_idx=0, plan=interleaved_plan, stage=0, prefix="s0.l0")
    hidden = TensorValue("entry", DTypeCode.BF16, TensorLayout.contiguous((active_tokens, rctx.model.hidden_size)))
    explain = ExplainAccumulator()
    nodes, out_val = build_gdn_attention_layer(ctx, hidden, explain)
    gdn_node = _find_node(nodes, "s0.l0.gdn")
    assert gdn_node.execution.kernels.value.recurrent.value.gdn.value.qkvz_ba_reshape is True
    assert out_val.layout.shape == (active_tokens, rctx.model.hidden_size)
    assert all(n.provenance == EMPTY_PROVENANCE for n in nodes)


@pytest.mark.parametrize("sku", ["Ascend950DT_9582", "Ascend910_9362"])
def test_linear_kda_prefill_decode_a5_and_a3_real_engine(sku: str) -> None:
    """KDA Prefill (kda_chunk_prefill) & Decode (kda_recurrent_decode) pass conservation & real Engine on A5 & A3."""
    spec = sim.SimulationSpec(
        model="bailing-v3",
        hardware=sim.HardwareTarget(sku=sku, num_devices=8),
        parallel=sim.ParallelSpec(tp=8, ep=8),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(graph_capture="eager", fused_mc2=0),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=64),
        admission_tier="counterfactual_hypothesis",
        expert=sim.ExpertOverrides(layers=1),
    )
    sc = sim.resolve_scenario(spec, enforce_production_admission=False)

    # 1. KDA Prefill
    pre_c = sim.compile_step(sim.resolve_step(sc, sim.PrefillRequest(bs=2, prompt_len=256)))
    pre_r = sim.predict(pre_c)
    assert pre_r.span_ns > 0.0
    pre_nodes = _rank0_nodes(pre_c)
    scan_pre = _find_node(pre_nodes, "s0.l0.recurrent_scan0")
    assert scan_pre.execution.recurrent.recurrent_attention_kind == Slot.of("kda")
    assert scan_pre.execution.kernels.value.recurrent.value.variant == "kda_chunk_prefill"
    assert scan_pre.execution.lowering.native_implementation.value.abi_id == Slot.of("fla_npu_stable.npu_chunk_kda_fwd")
    pre_op_ids = {n.op_id for n in pre_nodes}
    assert pre_op_ids >= {
        "s0.l0.kda_q", "s0.l0.kda_k", "s0.l0.kda_v", "s0.l0.kda_b",
        "s0.l0.kda_f_a", "s0.l0.kda_f_b", "s0.l0.kda_g", "s0.l0.linear_beta_sigmoid",
        "s0.l0.delta_gates", "s0.l0.short_convolution", "s0.l0.recurrent_scan0",
        "s0.l0.linear_output_norm_gate", "s0.l0.kda_o",
    }
    assert {"s0.l0.attn_allreduce", "s0.l0.sp_post_attn_reduce_scatter"} & pre_op_ids

    # 2. KDA Decode
    dec_c = sim.compile_step(sim.resolve_step(sc, sim.DecodeRequest(bs=4, ctx=512)))
    dec_r = sim.predict(dec_c)
    assert dec_r.span_ns > 0.0
    dec_nodes = _rank0_nodes(dec_c)
    scan_dec = _find_node(dec_nodes, "s0.l0.recurrent_scan0")
    assert scan_dec.execution.kernels.value.recurrent.value.variant == "kda_recurrent_decode"
    assert scan_dec.execution.lowering.native_implementation.value.abi_id == Slot.of("RecurrentKda")
    ssm_geom = scan_dec.port_geometries[0].geometry
    assert ssm_geom.allocated_storage.pool_dims[0] == 64
    assert ssm_geom.step_access_footprint.accessed_dims[0] == 4
    assert ssm_geom.step_access_footprint.access_mode == "read_write"


def test_linear_kda_packed_lowrank_gate_and_beta_in_kernel_obligations() -> None:
    """Packed KDA (kimi-k3) & low-rank output gate + beta-in-kernel KDA (glm-5.3-flash) satisfy 100% KDA obligations."""
    k3_nodes, k3_miss = _kda_missing_l0_bindings("kimi-k3", sim.DecodeRequest(bs=4, ctx=512))
    assert k3_miss == [], f"Unexpected missing KDA L0 bindings on kimi-k3: {k3_miss}"
    k3_ids = {n.op_id for n in k3_nodes}
    assert {
        "s0.l0.linear_qkvbfg_a", "s0.l0.kda_f_b", "s0.l0.linear_beta_sigmoid",
        "s0.l0.recurrent_scan0", "s0.l0.kda_o",
    } <= k3_ids
    assert "s0.l0.kda_q" not in k3_ids
    assert "s0.l0.norm1" not in k3_ids
    assert "s0.l0.delta_gates" not in k3_ids
    assert _find_node(k3_nodes, "s0.l0.recurrent_scan0").execution.kernels.value.recurrent.value.kda.value.safe_gate is True

    glm_nodes, glm_miss = _kda_missing_l0_bindings("glm-5.3-flash", sim.PrefillRequest(bs=2, prompt_len=256))
    assert glm_miss == [], f"Unexpected missing KDA L0 bindings on glm-5.3-flash: {glm_miss}"
    glm_ids = {n.op_id for n in glm_nodes}
    assert {"s0.l0.linear_qkvbfg_a", "s0.l0.kda_g_b", "s0.l0.kda_f_b", "s0.l0.recurrent_scan0", "s0.l0.kda_o"} <= glm_ids
    assert "s0.l0.kda_g" not in glm_ids
    assert "s0.l0.linear_beta_sigmoid" not in glm_ids
    assert _find_node(glm_nodes, "s0.l0.recurrent_scan0").execution.kernels.value.recurrent.value.kda.value.use_beta_sigmoid is True


def test_linear_kda_verify_recover_ssm_transaction_and_conservation() -> None:
    """KDA verify emits paired conv/ssm rollback transactions + _kda_recoverssm_verify_kernel & rejects tampered state."""
    nodes, miss_l0 = _kda_missing_l0_bindings(
        "bailing-v3",
        sim.VerifyRequest(bs=4, ctx=512, proposal_tokens=3, accepted_tokens=2),
        speculation=sim.SpeculationSpec(method="mtp", proposal_tokens=3, recover_ssm=True),
    )
    assert miss_l0 == [], f"Unexpected missing KDA L0 bindings on verify: {miss_l0}"
    op_ids = {n.op_id for n in nodes}
    assert {
        "s0.l0.conv_tx_begin", "s0.l0.short_convolution", "s0.l0.conv_tx_rollback",
        "s0.l0.ssm_tx_begin", "s0.l0.recurrent_scan0", "s0.l0.ssm_tx_rollback", "s0.l0.recover_ssm",
    } <= op_ids
    rec_node = _find_node(nodes, "s0.l0.recover_ssm")
    assert rec_node.semantic_kind == "recover_ssm"
    assert rec_node.execution.recurrent.recover_ssm == Slot.of(True)
    assert rec_node.execution.recurrent.recurrent_attention_kind == Slot.of("kda")
    nat = rec_node.execution.lowering.native_implementation.value
    assert nat.abi_id == Slot.of("_kda_recoverssm_verify_kernel")
    assert tuple(p.port.value for p in nat.inputs) == ("q", "k", "v", "raw_g", "raw_beta", "state")
    assert tuple(p.port.value for p in nat.outputs) == ("out",)

    # Negative conservation test: dropping ssm_tx_rollback MUST be rejected by ir/conservation.py!
    tampered_nodes = tuple(n for n in nodes if n.op_id != "s0.l0.ssm_tx_rollback")
    sc = sim.resolve_scenario(sim.SimulationSpec(
        model="bailing-v3", hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=8),
        parallel=sim.ParallelSpec(tp=8, ep=8), env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(graph_capture="eager", fused_mc2=0),
        speculation=sim.SpeculationSpec(method="mtp", proposal_tokens=3, recover_ssm=True),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=64),
        admission_tier="counterfactual_hypothesis", expert=sim.ExpertOverrides(layers=1),
    ), enforce_production_admission=False)
    res = build_logical_graph(sim.resolve_step(sc, sim.VerifyRequest(bs=4, ctx=512, proposal_tokens=3, accepted_tokens=2)))
    built_graph = res
    spine = CanonicalOriginSpine(built_graph.deployment, primitive_table=Slot.of(deployment_primitives(built_graph.step.scenario)), resource_fusion=False)
    env = spine.resolve_environment(built_graph.request, scenario=built_graph.deployment.contract)
    tampered_graph = LogicalModelGraph(
        model_id=built_graph.deployment.contract.model.name, checkpoint_quant=env.checkpoint_quant,
        parallel=_build_parallel_topology(built_graph.deployment, env), phase="decode", role="colocated",
        batch_size=4, prompt_tokens=16, context_tokens=512,
        speculative=SpeculativeContract("mtp", 3, 2.5),
        nodes_by_rank=((0, tampered_nodes),),
    )
    with pytest.raises(ModelingError):
        verify_state_and_event_invariants(tampered_graph)


@pytest.mark.parametrize(("model", "tp", "layers"), [("qwen3.5-35b-a3b", 4, 4), ("bailing-v3", 8, 1)])
def test_linear_causal_conv1d_and_ssm_pool_vs_active_slot_decoupling(model: str, tp: int, layers: int) -> None:
    """Growing resident conv/ssm pool slots keeps active step footprint and Engine span_ns invariant."""
    def _run(max_num_seqs: int, bs: int) -> tuple[CompiledStep, float]:
        spec = sim.SimulationSpec(
            model=model,
            hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=tp),
            parallel=sim.ParallelSpec(tp=tp, ep=tp),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
            opt=sim.OptimizationSpec(graph_capture="eager", fused_mc2=0),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=max_num_seqs),
            admission_tier="counterfactual_hypothesis",
            expert=sim.ExpertOverrides(layers=layers),
        )
        sc = sim.resolve_scenario(spec, enforce_production_admission=False)
        compiled = sim.compile_step(sim.resolve_step(sc, sim.DecodeRequest(bs=bs, ctx=512)))
        return compiled, sim.predict(compiled).span_ns

    c_64, span_64 = _run(max_num_seqs=64, bs=4)
    c_256, span_256 = _run(max_num_seqs=256, bs=4)
    c_bs16, span_bs16 = _run(max_num_seqs=256, bs=16)

    conv_64 = _find_node(_rank0_nodes(c_64), "s0.l0.short_convolution").port_geometries[0].geometry
    conv_256 = _find_node(_rank0_nodes(c_256), "s0.l0.short_convolution").port_geometries[0].geometry
    conv_bs16 = _find_node(_rank0_nodes(c_bs16), "s0.l0.short_convolution").port_geometries[0].geometry

    # Pool capacity grows 64 -> 256 while active per-step footprint and Engine span_ns stay invariant!
    assert conv_64.allocated_storage.pool_dims[0] == 64
    assert conv_256.allocated_storage.pool_dims[0] == 256
    assert conv_256.abi_physical_view.view_dims[0] == 256
    assert conv_256.abi_physical_view.aliases_full_pool is True
    assert conv_64.step_access_footprint.accessed_dims == conv_256.step_access_footprint.accessed_dims
    assert prod(conv_64.step_access_footprint.accessed_dims) == prod(conv_256.step_access_footprint.accessed_dims)
    assert span_64 == span_256

    # Growing active batch 4 -> 16 strictly increases active footprint AND Engine span_ns!
    assert conv_bs16.step_access_footprint.accessed_dims[0] == 16
    assert prod(conv_bs16.step_access_footprint.accessed_dims) > prod(conv_256.step_access_footprint.accessed_dims)
    assert span_bs16 > span_256

    # Direct helper checks for conv_state and recurrent_state four-layer geometry constructors.
    g_conv = conv_state_four_layer_geometry(
        q_lens=(1, 1), context_lens=(128, 256), pool_slots=128, history_slots=3,
        channels=2048, dtype=DTypeCode.BF16, phase="decode",
    )
    g_ssm = recurrent_state_four_layer_geometry(
        q_lens=(1, 1), context_lens=(128, 256), pool_slots=128, local_heads=8,
        dk=128, dv=128, dtype=DTypeCode.FP32, phase="decode",
    )
    assert g_conv.allocated_storage.pool_dims == (128, 3, 2048)
    assert g_conv.step_access_footprint.accessed_dims == (2, 3, 2048)
    assert g_ssm.allocated_storage.pool_dims == (128, 8, 128, 128)
    assert g_ssm.step_access_footprint.accessed_dims == (2, 8, 128, 128)


def test_linear_zero_forbidden_copy_ops_and_ir_provenance_purity() -> None:
    """Verify AG023 zero hand-emitted copy/slice ops and EMPTY_PROVENANCE across GDN and KDA graphs."""
    forbidden = {"Slice", "ViewCopy", "InplaceCopy", "TensorMove"}
    for model, tp, layers in (("qwen3.5-35b-a3b", 4, 4), ("bailing-v3", 8, 1)):
        spec = sim.SimulationSpec(
            model=model,
            hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=tp),
            parallel=sim.ParallelSpec(tp=tp, ep=tp),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
            opt=sim.OptimizationSpec(graph_capture="eager", fused_mc2=0),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=64),
            admission_tier="counterfactual_hypothesis",
            expert=sim.ExpertOverrides(layers=layers),
        )
        sc = sim.resolve_scenario(spec, enforce_production_admission=False)
        compiled = sim.compile_step(sim.resolve_step(sc, sim.DecodeRequest(bs=4, ctx=512)))
        nodes = _rank0_nodes(compiled)
        assert not any(n.semantic_kind in forbidden for n in nodes)
        assert all(n.provenance == EMPTY_PROVENANCE for n in nodes)
    assert callable(build_linear_attention_layer)


@pytest.mark.parametrize(("model_name", "hidden_size"), [("qwen3.8-flash-next", 2560), ("qwen4-35b-a3b", 2048)])
def test_linear_tgr_multilayer_k_dimension_matches_hidden_size(model_name: str, hidden_size: int) -> None:
    """TGR multi-stream layers collapse 4*H back to H via attention pre-mix before GDN projections."""
    spec = sim.SimulationSpec(
        model=model_name,
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, ep=4),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(graph_capture="eager", fused_mc2=0),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=64),
        admission_tier="counterfactual_hypothesis",
        expert=sim.ExpertOverrides(layers=4),
    )
    sc = sim.resolve_scenario(spec, enforce_production_admission=False)
    res = build_logical_graph(sim.resolve_step(sc, sim.DecodeRequest(bs=4, ctx=512)))
    nodes = next(ns for r, ns in res.nodes_by_rank if r == 0)
    for layer_idx in (0, 1, 2):
        assert _find_node(nodes, f"s0.l{layer_idx}.attention.hc_gate_mix").logical_outputs[0].shape[-1] == hidden_size
        assert _find_node(nodes, f"s0.l{layer_idx}.gdn_qkvz").logical_inputs[0].shape == (4, hidden_size)


def test_linear_fused_gated_rmsnorm_triton_and_gdn_gating_symbols() -> None:
    """GDN emits fused `_layer_norm_fwd_1pass_kernel_npu` + `fused_gdn_gating_kernel`; KDA emits `layer_norm_gated_fwd_kernel`."""
    for model_name, tp, ep, expected_norm, expect_gdn_gating in (
        ("qwen3.5-27b", 4, 1, "_layer_norm_fwd_1pass_kernel_npu", True),
        ("kimi-k3.1", 4, 4, "layer_norm_gated_fwd_kernel", False),
    ):
        spec = sim.SimulationSpec(
            model=model_name,
            hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=tp),
            parallel=sim.ParallelSpec(tp=tp, ep=ep),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
            opt=sim.OptimizationSpec(graph_capture="eager", fused_mc2=0),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=64),
            admission_tier="counterfactual_hypothesis",
            expert=sim.ExpertOverrides(layers=2),
        )
        sc = sim.resolve_scenario(spec, enforce_production_admission=False)
        compiled = sim.compile_step(sim.resolve_step(sc, sim.DecodeRequest(bs=4, ctx=512)))
        nodes = _rank0_nodes(compiled)
        norm_gate = _find_node(nodes, "s0.l0.linear_output_norm_gate")
        assert norm_gate.semantic_kind == "gated_rmsnorm"
        assert norm_gate.execution.pointwise.gate_present == Slot.of(True)
        assert norm_gate.execution.lowering.native_kinds[0].value == expected_norm
        assert norm_gate.execution.recurrent.recurrent_attention_kind == Slot.of("gdn" if expect_gdn_gating else "kda")
        assert not any(n.op_id.endswith((".gdn_output_gate", ".kda_output_gate")) for n in nodes)
        assert compiled.physical_plan is not None
        phys_impls = {k.occurrence_key[-1]: k.abi_binding.implementation_id for k in compiled.physical_plan.kernels_by_rank[0][1]}
        phys_syms = {k.occurrence_key[-1]: k.abi_binding.aclnn_symbol for k in compiled.physical_plan.kernels_by_rank[0][1]}
        assert phys_impls["s0.l0.linear_output_norm_gate"] == "_layer_norm_fwd_1pass_kernel_npu"
        assert phys_syms["s0.l0.linear_output_norm_gate"] in {"_layer_norm_fwd_1pass_kernel_npu", "layer_norm_gated_fwd_kernel"}
        if expect_gdn_gating:
            assert not any(n.op_id.endswith(".delta_gates") for n in nodes)
            assert "Sigmoid" not in phys_syms.values()
            pre_compiled = sim.compile_step(sim.resolve_step(sc, sim.PrefillRequest(bs=2, prompt_len=128)))
            pre_nodes = _rank0_nodes(pre_compiled)
            gating = _find_node(pre_nodes, "s0.l0.delta_gates")
            assert gating.semantic_kind == "gdn_gating"
            assert gating.execution.lowering.native_kind.value.value == "fused_gdn_gating_kernel"
            assert pre_compiled.physical_plan is not None
            pre_syms = {k.occurrence_key[-1]: k.abi_binding.aclnn_symbol for k in pre_compiled.physical_plan.kernels_by_rank[0][1]}
            assert pre_syms["s0.l0.delta_gates"] == "fused_gdn_gating_kernel"


def test_linear_float_exclusions_preserved_under_quant_opt() -> None:
    """Float-excluded GDN/KDA projections stay dense even when opt.quant is also specified."""
    qwen_q = quant_spec_from_checkpoint_map(lookup_curated_checkpoint("Eco-Tech/Qwen3.6-35B-A3B-w8a8").value)
    qwen_sc = sim.resolve_scenario(
        sim.SimulationSpec(
            model="qwen3.6-35b-a3b",
            hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
            parallel=sim.ParallelSpec(tp=4, ep=4),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
            opt=sim.OptimizationSpec(quant="w8a8", graph_capture="eager", fused_mc2=0),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=64),
            admission_tier="counterfactual_hypothesis",
            expert=sim.ExpertOverrides(layers=2),
        ),
        enforce_production_admission=False,
    )
    qwen_sc = replace(qwen_sc, model_spec=replace(qwen_sc.model_spec, quant=Slot.of(qwen_q)))
    qwen_nodes = _rank0_nodes(sim.compile_step(sim.resolve_step(qwen_sc, sim.DecodeRequest(bs=4, ctx=512))))
    assert not any(n.op_id.endswith((".gdn_qkvz_quant", ".gdn_ba_quant", ".gdn_o_quant")) for n in qwen_nodes)

    kimi_q = quant_spec_from_checkpoint_map(lookup_curated_checkpoint("Eco-Tech/Kimi-K3.1-Pro-w4a8").value)
    kimi_sc = sim.resolve_scenario(
        sim.SimulationSpec(
            model="kimi-k3.1",
            hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
            parallel=sim.ParallelSpec(tp=4, ep=4),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
            opt=sim.OptimizationSpec(quant="w4a8", graph_capture="eager", fused_mc2=0),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=64),
            admission_tier="counterfactual_hypothesis",
            expert=sim.ExpertOverrides(layers=2),
        ),
        enforce_production_admission=False,
    )
    kimi_sc = replace(kimi_sc, model_spec=replace(kimi_sc.model_spec, quant=Slot.of(kimi_q)))
    kimi_nodes = _rank0_nodes(sim.compile_step(sim.resolve_step(kimi_sc, sim.DecodeRequest(bs=4, ctx=512))))
    assert any(n.op_id == "s0.l0.linear_qkv.quantize" for n in kimi_nodes)
    assert _find_node(kimi_nodes, "s0.l0.linear_bfg").stream == "kda_bfg"
    assert not any(n.op_id.endswith((".kda_b_quant", ".kda_f_a_quant", ".kda_f_b_quant", ".kda_g_quant", ".kda_o_quant")) for n in kimi_nodes)


@pytest.mark.parametrize(
    ("model", "sku", "quant", "exp_quant_sym", "exp_bfg_sym"),
    [
        ("kimi-k3", "Ascend910_9362", "w4a8_dynamic", "DynamicQuant", "MatMulV2"),
        ("kimi-k3.1", "Ascend950DT_9582", "w4a8_mxfp", "DynamicMxQuant", "MatMulV3"),
    ],
)
def test_kda_mixed_dual_stream_fork_join_a3_w4a8_and_a5_w4a8mxfp(
    model: str, sku: str, quant: str, exp_quant_sym: str, exp_bfg_sym: str,
) -> None:
    """Mixed KDA forks BFG + FP32 beta sigmoid + AsStrided onto kda_bfg and joins at scan."""
    sc = sim.resolve_scenario(
        sim.SimulationSpec(
            model=model,
            hardware=sim.HardwareTarget(sku=sku, num_devices=4),
            parallel=sim.ParallelSpec(tp=4, ep=4),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
            opt=sim.OptimizationSpec(quant=quant, kv_cache_dtype="bf16", graph_capture="full_decode_only"),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=64),
            admission_tier="structural_probe",
            expert=sim.ExpertOverrides(layers=2),
        ),
        enforce_production_admission=False,
    )
    comp = sim.compile_step(sim.resolve_step(sc, sim.DecodeRequest(bs=4, ctx=512)))
    assert sim.predict(comp).span_ns > 0.0
    assert comp.physical_plan is not None
    kernels = dict(comp.physical_plan.kernels_by_rank)[0]
    by_id = {k.occurrence_key[-1]: k for k in kernels}
    assert exp_quant_sym in by_id["s0.l0.linear_qkv.quantize"].abi_binding.device_kernel_expansion
    assert "QuantBatchMatmulV3" in by_id["s0.l0.linear_qkv"].abi_binding.device_kernel_expansion
    bfg_k = by_id["s0.l0.linear_bfg"]
    assert exp_bfg_sym in bfg_k.abi_binding.device_kernel_expansion
    assert bfg_k.stream_id != 0
    sig_k = by_id["s0.l0.linear_beta_sigmoid"]
    assert sig_k.stream_id == bfg_k.stream_id
    assert sig_k.input_ports[0].dtype == DTypeCode.FP32
    assert sig_k.output_ports[0].dtype == DTypeCode.FP32
    as_k = by_id["s0.l0.kda_decay_contiguous.affine.before.output.0"]
    assert as_k.abi_binding.device_kernel_expansion == ("AsStrided",)
    assert as_k.stream_id == bfg_k.stream_id
    assert sig_k.stream_overlap.present
    assert any(w.event_id.endswith(".linear_qkv.quantize") for w in sig_k.stream_overlap.value.wait_events)
    assert "s0.l0.linear_beta_sigmoid" in as_k.control_deps
    assert "s0.l0.norm1" not in by_id
    assert "s0.l0.delta_gates" not in by_id


def test_gdn_fused_prepare_kernel_and_curated_w8a8_dense_projections() -> None:
    """Nightly multi-row GDN emits fused_gdn_prepare_kernel and keeps curated W8A8 GDN projections dense."""
    def _compile_qwen38(pin: str, bs: int) -> tuple[LogicalOpNode, ...]:
        sc = sim.resolve_scenario(
            sim.SimulationSpec(
                model="qwen3.8-2.4t-a95b",
                hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=8),
                parallel=sim.ParallelSpec(tp=8, ep=8),
                env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin=pin),
                opt=sim.OptimizationSpec(quant="w8a8_dynamic", graph_capture="full_decode_only"),
                workload=sim.WorkloadSpec(block_size=128, max_num_seqs=64),
                admission_tier="structural_probe",
                expert=sim.ExpertOverrides(layers=4, n_routed_experts=16),
            ),
            enforce_production_admission=False,
        )
        comp = sim.compile_step(sim.resolve_step(sc, sim.DecodeRequest(bs=bs, ctx=512)))
        assert comp.physical_plan is not None
        ks = dict(comp.physical_plan.kernels_by_rank)[0]
        gdn_prep_count = sum(1 for k in ks if "fused_gdn_prepare_kernel" in k.abi_binding.device_kernel_expansion)
        expected = 3 if (pin == "nightly" and bs > 1) else 0
        assert gdn_prep_count == expected
        for layer in range(3):
            for proj in ("gdn_qkvz", "gdn_ba", "gdn_o"):
                k = next(op for op in ks if op.occurrence_key[-1] == f"s0.l{layer}.{proj}")
                assert k.abi_binding.device_kernel_expansion == ("MatMulV2",)
        return _rank0_nodes(comp)

    nightly_bs4 = _compile_qwen38("nightly", 4)
    assert sum(1 for n in nightly_bs4 if n.op_id.endswith(".fused_gdn_prepare")) == 3
    _compile_qwen38("nightly", 1)
    _compile_qwen38("rc1", 4)


@pytest.mark.parametrize(("model", "tp", "layers", "expect_no_norm1"), [("kimi-k3", 4, 2, True), ("bailing-v3", 8, 1, False)])
def test_kda_beta_sigmoid_fp32_and_no_decode_delta_gates_or_dup_norm1(
    model: str, tp: int, layers: int, expect_no_norm1: bool,
) -> None:
    """KDA decode emits FP32 beta Sigmoid, zero decode delta_gates, and skips norm1 on AttnRes layers."""
    sc = sim.resolve_scenario(
        sim.SimulationSpec(
            model=model,
            hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=tp),
            parallel=sim.ParallelSpec(tp=tp, ep=tp),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
            opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager", fused_mc2=0),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=64),
            admission_tier="counterfactual_hypothesis",
            expert=sim.ExpertOverrides(layers=layers),
        ),
        enforce_production_admission=False,
    )
    comp = sim.compile_step(sim.resolve_step(sc, sim.DecodeRequest(bs=4, ctx=512)))
    assert comp.physical_plan is not None
    ks = dict(comp.physical_plan.kernels_by_rank)[0]
    by_id = {k.occurrence_key[-1]: k for k in ks}
    sig_k = by_id["s0.l0.linear_beta_sigmoid"]
    assert sig_k.abi_binding.device_kernel_expansion == ("Sigmoid",)
    assert sig_k.input_ports[0].dtype == DTypeCode.FP32
    assert sig_k.output_ports[0].dtype == DTypeCode.FP32
    assert not any(oid.endswith(".delta_gates") for oid in by_id)
    assert ("s0.l0.norm1" in by_id) is (not expect_no_norm1)
    assert ("s0.l0.linear_qkvbfg_a" in by_id) is expect_no_norm1


@pytest.mark.parametrize(
    ("model", "sku", "tp", "bs", "exp_out", "exp_qkv", "exp_o_in"),
    [
        ("qwen3.6-35b-a3b", "Ascend910_9382", 4, 16, (16, 8, 128), ((16, 4, 128), (16, 4, 128), (16, 8, 128)), (16, 1024)),
        ("qwen3.8-2.4t-a95b", "Ascend950DT_9582", 2, 4, (4, 64, 128), ((4, 8, 128), (4, 8, 128), (4, 64, 128)), (4, 8192)),
    ],
)
def test_gdn_fla_decode_3d_output_packed_qkv_and_output_proj_port_order(
    model: str, sku: str, tp: int, bs: int,
    exp_out: tuple[int, int, int], exp_qkv: tuple[tuple[int, int, int], ...], exp_o_in: tuple[int, int],
) -> None:
    """Pinned Ascend GDN decode binds 3D RecurrentGatedDeltaRuleV2 packed views and keeps gdn_o x before weight."""
    sc = sim.resolve_scenario(
        sim.SimulationSpec(
            model=model,
            hardware=sim.HardwareTarget(sku=sku, num_devices=tp),
            parallel=sim.ParallelSpec(tp=tp),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
            opt=sim.OptimizationSpec(quant="w8a8_dynamic", graph_capture="full_decode_only"),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=64),
            admission_tier="structural_probe",
            expert=sim.ExpertOverrides(layers=2, n_routed_experts=16),
        ),
        enforce_production_admission=False,
    )
    comp = sim.compile_step(sim.resolve_step(sc, sim.DecodeRequest(bs=bs, ctx=1024)))
    assert sim.predict(comp).span_ns > 0.0
    assert comp.physical_plan is not None
    by_id = {k.occurrence_key[-1]: k for k in dict(comp.physical_plan.kernels_by_rank)[0]}
    gdn_k = by_id["s0.l0.gdn"]
    assert gdn_k.abi_binding.aclnn_symbol == "aclnnRecurrentGatedDeltaRuleV2"
    assert gdn_k.output_ports[0].physical_shape == exp_out
    q_p, k_p, v_p = gdn_k.input_ports[0], gdn_k.input_ports[1], gdn_k.input_ports[2]
    assert (q_p.physical_shape, k_p.physical_shape, v_p.physical_shape) == exp_qkv
    assert {q_p.producer_op_id, k_p.producer_op_id, v_p.producer_op_id} == {"s0.l0.short_convolution"}
    assert {q_p.producer_port_name, k_p.producer_port_name, v_p.producer_port_name} == {"output"}
    assert gdn_k.input_ports[3].physical_shape == (bs, exp_out[1])
    assert gdn_k.input_ports[7].physical_shape == (bs, exp_out[1])
    gdn_o_k = by_id["s0.l0.gdn_o"]
    assert gdn_o_k.input_ports[0].port_name != "weight"
    assert gdn_o_k.input_ports[0].physical_shape == exp_o_in
    assert gdn_o_k.input_ports[1].port_name == "weight"


def test_kimi_k3_explicit_preset_w4a8_merges_curated_bf16_kda_and_preserves_port_order() -> None:
    """Explicit-preset W4A8 with kda.q/k/v exclusions merges curated BF16 KDA and orders kda_o x before weight."""
    base_q = parse_quant_recipe("w4a8_dynamic").spec
    qspec = replace(
        base_q,
        exclusions=(*base_q.exclusions, "kda.q", "kda.k", "kda.v"),
        source=(("quant_method", "w4a8"), ("recipe_source", "explicit_preset")),
    )
    sc = sim.resolve_scenario(
        sim.SimulationSpec(
            model="kimi-k3",
            hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=4),
            parallel=sim.ParallelSpec(tp=2, dp=2, ep=4),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
            opt=sim.OptimizationSpec(quant_spec=qspec, graph_capture="full_decode_only"),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=64),
            admission_tier="structural_probe",
            expert=sim.ExpertOverrides(layers=2),
        ),
        enforce_production_admission=False,
    )
    comp = sim.compile_step(sim.resolve_step(sc, sim.DecodeRequest(bs=1, ctx=4096)))
    assert sim.predict(comp).span_ns > 0.0
    assert comp.physical_plan is not None
    by_id = {k.occurrence_key[-1]: k for k in dict(comp.physical_plan.kernels_by_rank)[0]}
    assert by_id["s0.l0.linear_qkvbfg_a"].abi_binding.device_kernel_expansion == ("MatMulV2",)
    assert by_id["s0.l0.kda_f_b"].abi_binding.device_kernel_expansion == ("MatMulV2",)
    assert by_id["s0.l0.kda_o"].abi_binding.device_kernel_expansion == ("MatMulV2",)
    assert not any(oid.startswith("s0.l0.") and oid.endswith(("_quant", ".quantize")) and ("kda" in oid or "linear_" in oid) for oid in by_id)
    assert by_id["s0.l0.kda_o"].input_ports[0].port_name != "weight"
    assert by_id["s0.l0.kda_o"].input_ports[0].physical_shape == (1, 6144)
    assert by_id["s0.l0.kda_o"].input_ports[1].port_name == "weight"


@pytest.mark.parametrize("via_checkpoint", [False, True])
def test_gdn_curated_linear_attn_raw_rules_avoid_scalar_float_pollution(via_checkpoint: bool) -> None:
    """Curated GDN checkpoints resolve linear_attn.in_proj_qkvz W8A8 despite scalar A_log/conv1d FLOAT rules."""
    sc = sim.resolve_scenario(
        sim.SimulationSpec(
            model="qwen3-next-80b-a3b",
            hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=4),
            parallel=sim.ParallelSpec(tp=1, dp=4),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
            opt=sim.OptimizationSpec(quant="w8a8_dynamic", graph_capture="full_decode_only"),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=64),
            admission_tier="structural_probe",
            expert=sim.ExpertOverrides(layers=2),
        ),
        enforce_production_admission=False,
    )
    if via_checkpoint:
        ckpt_q = quant_spec_from_checkpoint_map(lookup_curated_checkpoint("Eco-Tech/Qwen3-Next-80B-A3B-Instruct-w8a8-mtp").value)
        sc = replace(sc, model_spec=replace(sc.model_spec, quant=Slot.of(ckpt_q)))
    comp = sim.compile_step(sim.resolve_step(sc, sim.DecodeRequest(bs=2, ctx=4096)))
    assert sim.predict(comp).span_ns > 0.0
    assert comp.physical_plan is not None
    by_id = {k.occurrence_key[-1]: k for k in dict(comp.physical_plan.kernels_by_rank)[0]}
    assert by_id["s0.l0.gdn_qkvz_quant"].abi_binding.device_kernel_expansion == ("DynamicQuant",)
    assert by_id["s0.l0.gdn_qkvz"].abi_binding.device_kernel_expansion == ("QuantBatchMatmulV3",)
    assert by_id["s0.l0.gdn_ba"].abi_binding.device_kernel_expansion == ("MatMulV2",)
    assert by_id["s0.l0.gdn_o"].abi_binding.device_kernel_expansion == ("MatMulV2",)
    assert by_id["s0.l0.gdn_o"].input_ports[0].physical_shape == (2, 4096)
    assert by_id["s0.l0.gdn_o"].input_ports[1].port_name == "weight"


def test_w2g_kda_recoverssm_skips_kda_bfg_beta_sigmoid_and_normal_keeps_single_branch() -> None:
    """RECOVERSSM speculative KDA skips Slice+Cast+Sigmoid on kda_bfg; normal decode chains decay after sigmoid."""
    # 1. Kimi-K3.1 A5 W4A8MXFP RECOVERSSM DSPARK -> kda_bfg stream emits only linear_bfg + kda_decay_contiguous.
    rec_spec = sim.SimulationSpec(
        model="kimi-k3.1", hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(tp=1, dp=4, ep=4),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="v0.34.0rc1"),
        opt=sim.OptimizationSpec(quant="w4a8_mxfp", kv_cache_dtype="bf16", graph_capture="full_decode_only"),
        speculation=sim.SpeculationSpec(method="dspark", proposal_tokens=3, acceptance_length=2.5, recover_ssm=True),
        expert=sim.ExpertOverrides(layers=4, n_routed_experts=64, num_experts_per_tok=16),
        admission_tier="structural_probe",
    )
    rec_comp = sim.compile_step(sim.resolve_step(sim.resolve_scenario(rec_spec, enforce_production_admission=False), sim.DecodeRequest(bs=1, ctx=528)))
    assert rec_comp.physical_plan is not None
    rec_comp.physical_plan.validate_executable_abis()
    rec_s1 = [op for op in rec_comp.physical_plan.kernels_by_rank[0][1] if op.stream_id == 1]
    assert len(rec_s1) == 6
    assert not any(op.abi_binding.aclnn_symbol in {"aclnnSigmoid", "aclnnCast"} for op in rec_s1)

    # 2. Non-spec Kimi-K3.1 A5 W4A8MXFP decode chains kda_decay_contiguous after linear_beta_sigmoid and preserves linear_qkv.quantize wait.
    norm_spec = sim.SimulationSpec(
        model="kimi-k3.1", hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=2),
        parallel=sim.ParallelSpec(tp=2, dp=1, ep=2),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="v0.34.0rc1"),
        opt=sim.OptimizationSpec(quant="w4a8_mxfp", kv_cache_dtype="bf16", graph_capture="full_decode_only"),
        expert=sim.ExpertOverrides(layers=4, n_routed_experts=64, num_experts_per_tok=16),
        admission_tier="structural_probe",
    )
    norm_comp = sim.compile_step(sim.resolve_step(sim.resolve_scenario(norm_spec, enforce_production_admission=False), sim.DecodeRequest(bs=4, ctx=528)))
    assert norm_comp.physical_plan is not None
    norm_ops = norm_comp.physical_plan.kernels_by_rank[0][1]
    decay_op = next(op for op in norm_ops if op.occurrence_key[-1].startswith("s0.l0.kda_decay_contiguous"))
    assert "s0.l0.linear_beta_sigmoid" in decay_op.control_deps
    assert "s0.l0.linear_qkv.quantize" in decay_op.control_deps
