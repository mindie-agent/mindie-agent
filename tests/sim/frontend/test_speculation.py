# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock unit and real-Engine tests for the speculative decoding capsule.

Covers MTP (GQA+MoE, MLA+DSA, dual_normalized, cyclic_nextn), EAGLE/EAGLE3
(``fc`` fusion, ``d2t`` vocab expansion, ``draft_max_model_len``, guarded
synthetic GQA draft), DFlash/DSpark (parallel non-causal block head, context-KV
bank, Markov refinement, independent ``draft_enforce_eager``), and transactional
state commit/rollback + unpaired rollback rejection in ``ir/conservation.py``.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Literal

import mindie_agent.sim as sim
import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.sim.catalog.companion_drafts import COMPANION_DRAFTS
from mindie_agent.sim.frontend.common import (
    ExplainAccumulator,
    LayerBuildContext,
    ReplicaBuildContext,
    build_capture_declaration,
)
from mindie_agent.sim.frontend.speculation import (
    align_verify_capture_bucket,
    build_synthetic_eagle3_gqa_draft,
    cap_draft_context_len,
    emit_conv_with_verify_transaction,
    emit_kv_cache_with_verify_transaction,
    emit_recurrent_with_verify_transaction,
    emit_speculative_accept_and_draft,
    resolve_acceptance_length,
    resolve_effective_draft_spec,
    resolve_speculation_plan,
    should_emit_kv_verify_transaction,
    should_emit_verify_rollback,
)
from mindie_agent.sim.frontend.step_boundary import emit_vocab_embedding
from mindie_agent.sim.ir.bindings import BufferName, DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.conservation import verify_state_and_event_invariants
from mindie_agent.sim.ir.leaf_specs import CausalConvParams, GdnParams, KdaParams
from mindie_agent.sim.ir.logical_graph import (
    CaptureIntentSpec,
    LogicalOpNode,
    PortFourLayerGeometry,
    StateAliasSpec,
    StateHandleId,
    StateTransactionOp,
    StateVersionRef,
    TransactionId,
)
from mindie_agent.sim.ir.op_contracts import ControlEdgeRecord, SequenceLengthPair
from mindie_agent.sim.ir.op_enums import StateObligationPlane
from mindie_agent.sim.ir.op_semantics import LinearSemantics
from mindie_agent.sim.ir.tensor_geometry import paged_kv_four_layer_geometry
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.resolve.deployment import resolve_deployment
from mindie_agent.sim.resolve.step import resolve_step_request
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model_types import (
    REAL_CHECKPOINT_PROVENANCE,
    AuxiliarySpec,
    DraftSpec,
    LayerSequence,
)
from mindie_agent.sim.schema.workload import SYNTHETIC_EAGLE3_GQA_PROVENANCE
from mindie_agent.sim.spec.types import ExpertOverrides
from tests.profiler.live_npu_bench_support import require_live_npu, visible_live_phy_ids
from tests.sim._support.modes import live_npu_enabled


def _collect_nodes(
    nodes_by_rank: tuple[tuple[int, tuple[LogicalOpNode, ...]], ...],
) -> tuple[LogicalOpNode, ...]:
    return tuple(node for _, rank_nodes in nodes_by_rank for node in rank_nodes)


def _build_replica_ctx(
    scenario: sim.ResolvedScenario,
    request: sim.DecodeRequest | sim.VerifyRequest,
    *,
    bridge_scenario: sim.ResolvedScenario | None = None,
) -> tuple[sim.ResolvedStep, ReplicaBuildContext]:
    step = sim.resolve_step(scenario, request)
    bridge_step = step if bridge_scenario is None else sim.resolve_step(bridge_scenario, request)
    deployment = resolve_deployment(bridge_step.scenario)
    step_request = resolve_step_request(bridge_step)
    views = step.request_views
    q_lens = tuple(v.verify_query_len if step.phase == "verify" else v.q_len for v in views)
    ctx_lens = tuple(v.context for v in views)
    seq_lens = tuple(q + c for q, c in zip(q_lens, ctx_lens, strict=True))
    active_tokens = sum(q_lens)
    return step, ReplicaBuildContext(
        scenario=scenario,
        step=step,
        runtime=deployment.runtime, machine=deployment.contract.hardware, request_views=dict(step_request.requests_by_replica),
        model=scenario.model_spec,
        replica=0,
        stage=0,
        role="decode",
        views=views,
        request_ids=tuple(v.request_id for v in views),
        active_tokens=active_tokens,
        padded_tokens=max(active_tokens, step.padded_tokens),
        logit_rows=sum(v.verify_query_len for v in views),
        q_lens=q_lens,
        context_lens=ctx_lens,
        seq_lens=seq_lens,
        sequence_pairs=tuple(
            SequenceLengthPair(query=q, context=c) for q, c in zip(q_lens, seq_lens, strict=True)
        ),
        act_dtype=DTypeCode.BF16,
        kv_dtype=DTypeCode.BF16,
        index_dtype=DTypeCode.BF16,
        block_size=step.allocator_block_size,
        kernel_block_size=step.kernel_block_size,
        kv_pool_num_blocks=256,
        capture_intent=CaptureIntentSpec(capture_mode="eager"),
        capture_decl=build_capture_declaration(step, active_tokens, -1),
    )


def _attach_companion(
    scenario: sim.ResolvedScenario,
    draft_key: str,
    slot_kind: str,
) -> sim.ResolvedScenario:
    bound = COMPANION_DRAFTS[draft_key].bind(scenario.model_spec, draft_key)
    if slot_kind == "mtp":
        aux = AuxiliarySpec(mtp=Slot.of(bound))
    elif slot_kind == "dflash":
        aux = AuxiliarySpec(mtp=Slot.of(bound), dspark=Slot.of(bound))
    else:
        aux = AuxiliarySpec(dspark=Slot.of(bound))
    return replace(scenario, model_spec=replace(scenario.model_spec, auxiliary=Slot.of(aux)))


@pytest.mark.parametrize("fine_grained", (False, True))
def test_embedding_control_edges_belong_only_to_the_entry(fine_grained: bool) -> None:
    scoped = (("embedding_tensor_parallel_size", 4), ("lmhead_tensor_parallel_size", 4)) if fine_grained else ()
    spec = sim.SimulationSpec(
        model="glm-5.3-flash",
        hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=4),
        parallel=sim.ParallelSpec(tp=1, dp=4, ep=4, shared_expert_dp=True, scoped_tp=scoped),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="w8a8", graph_capture="full_decode_only", force_eplb=True),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=64),
        expert=ExpertOverrides(layers=4),
        admission_tier="structural_probe",
    )
    _, ctx = _build_replica_ctx(sim.resolve_scenario(spec), sim.DecodeRequest(bs=2, ctx=1024))
    tokens, context = NodeId("token_ready"), NodeId("context_ready")
    nodes, hidden = emit_vocab_embedding(
        ctx, ExplainAccumulator(), control_deps=(tokens, context, tokens), prefix="draft0",
    )
    entry = nodes[0]
    assert entry.op_id == ("draft0.embedding_pad" if fine_grained else "draft0.embedding")
    assert entry.data_deps == ()
    assert entry.control_deps == (tokens.value, context.value)
    assert entry.ports.control_edges.value == (ControlEdgeRecord(tokens), ControlEdgeRecord(context))
    assert all(not node.control_deps and not node.ports.control_edges.present for node in nodes[1:])
    if fine_grained:
        embedding = next(node for node in nodes if node.op_id == "draft0.embedding")
        assert embedding.data_deps == ("draft0.embedding_vocab_gather",)
    assert hidden.layout.shape == (2, ctx.model.hidden_size)


def test_mtp_gdn_moe_verify_rollback_and_real_engine() -> None:
    """MTP verify on GDN+GQA+MoE emits target SSM rollback + 3 MTP draft steps and predicts."""
    spec = sim.SimulationSpec(
        model="qwen3.5-35b-a3b",
        hardware=sim.HardwareTarget(sku="Ascend910_9599", num_devices=1),
        parallel=sim.ParallelSpec(tp=1, ep=1),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="full_decode_only"),
        speculation=sim.SpeculationSpec(method="mtp", proposal_tokens=3),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=16),
        expert=ExpertOverrides(layers=4),
        admission_tier="counterfactual_hypothesis",
    )
    scenario = sim.resolve_scenario(spec)
    assert scenario.speculation.recover_ssm is True
    step = sim.resolve_step(
        scenario,
        sim.VerifyRequest(bs=2, ctx=1024, proposal_tokens=3, accepted_tokens=2),
    )
    assert step.phase == "verify"
    assert step.verify_width == 4

    compiled = sim.compile_step(step)
    assert compiled.verified_program is not None
    assert compiled.physical_plan is not None
    receipt = verify_state_and_event_invariants(compiled.verified_program.graph)
    assert receipt.transactions_rolled_back > 0
    assert receipt.state_aliases_verified > 0

    nodes = _collect_nodes(compiled.verified_program.graph.nodes_by_rank)
    op_ids = {n.op_id for n in nodes}
    assert "accept" in op_ids
    assert any(n.semantic_kind == "recover_ssm" for n in nodes)
    for step_idx in range(3):
        assert f"draft{step_idx}.embed" in op_ids
        assert f"draft{step_idx}.eh_norm" not in op_ids
        assert f"draft{step_idx}.eh_proj" in op_ids
        assert f"draft{step_idx}.s0.l0.kv_cache_store" in op_ids
        assert f"draft{step_idx}.s0.l0.router" in op_ids
    assert "draft2.proposals" in op_ids

    pred = sim.predict(compiled)
    assert pred.span_ns > 0
    assert pred.span_ms == pytest.approx(pred.span_ns / 1_000_000.0)
    assert len(pred.realized_execution_sha256) == 64


@pytest.mark.parametrize(
    ("pool", "compress", "expected_planes"),
    (
        (4, True, ("kv_k", "kv_v", "dsa_index", "conv")),
        (4, False, ("kv_k", "kv_v", "dsa_index")),
        (1, True, ("kv_k", "kv_v", "dsa_index")),
    ),
)
def test_draft_gqa_store_and_router_contracts_at_emission(
    pool: int, compress: bool, expected_planes: tuple[StateObligationPlane, ...],
) -> None:
    """Exercise the direct producer across two visits to an owner and one to a sharing layer."""
    spec = sim.SimulationSpec(
        model="qwen3.5-35b-a3b",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=1),
        parallel=sim.ParallelSpec(tp=1, ep=1),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager"),
        speculation=sim.SpeculationSpec(method="mtp", proposal_tokens=3),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=16),
        expert=ExpertOverrides(layers=4),
        admission_tier="counterfactual_hypothesis",
    )
    _, ctx = _build_replica_ctx(
        sim.resolve_scenario(spec),
        sim.VerifyRequest(bs=2, ctx=1024, proposal_tokens=3, accepted_tokens=2),
    )
    model = ctx.model
    draft = model.auxiliary.value.mtp.value
    owner = replace(
        draft.layer_plans[0], indexer=True, indexer_type="full", owns_index_k=True, index_k_owner_layer_id=0,
        index_kpool=pool, index_kpool_compress=compress, num_experts=8, top_k=2,
    )
    shared = replace(
        owner, index=1, native_layer_id=1, kv_owner_layer_id=1, indexer_type="shared",
        owns_index_k=False, num_experts=1, top_k=1,
    )
    draft = replace(
        draft, layers=2, execution_mode="cyclic_nextn", activation_dtype="fp16",
        layer_plans=LayerSequence.from_layers((owner, shared)),
    )
    model = replace(model, auxiliary=Slot.of(AuxiliarySpec(mtp=Slot.of(draft))))
    scenario = replace(ctx.scenario, model_spec=model, quant=replace(ctx.scenario.quant, kv_cache_dtype="mxfp8"))
    ctx = replace(ctx, model=model, scenario=scenario)
    logits = LogicalGraphBuilder().input(
        "logits", (ctx.logit_rows, model.vocab_size), ctx.act_dtype, producer=NodeId("lm_head"), port=PortName("logits"),
    )
    nodes = emit_speculative_accept_and_draft(ctx, logits, ExplainAccumulator())
    by_id = {n.op_id: n for n in nodes}
    stores = [n for n in nodes if n.semantic_kind == "cache_store"]
    assert [n.layer_idx for n in stores] == [0, 1, 0]
    assert [n.logical_attrs.state_obligation_planes for n in stores] == [expected_planes, ("kv_k", "kv_v"), expected_planes]
    for step, store in enumerate(stores):
        prefix = f"draft{step}.s0.l{store.layer_idx}"
        assert store.op_id == f"{prefix}.kv_cache_store"
        assert tuple(a.input_state.version for a in store.state_aliases) == (step // 2, step // 2)
        assert tuple(g.port.value for g in store.ports.kv_ports) == ("key", "value")
        assert all(g.dtype == DTypeCode.FP8_E4M3 for g in store.ports.kv_ports)
        assert store.execution.memory.cache_source_residency.value == "unresolved"
        assert store.ports.input_bindings.present
        assert by_id[f"{prefix}.attn"].logical_attrs.fa_quant_mode.value == "mxfp8_qfa"
        router = by_id[f"{prefix}.router"]
        assert by_id[f"{prefix}.moe_gating_topk"].data_deps == (router.op_id,)
        assert by_id[f"{prefix}.qkv"].semantic_kind == "gemm"
        rows = ctx.logit_rows if step == 0 else len(ctx.views)
        assert router.execution.token_work.expected_rows.value == rows
        if store.layer_idx == 1:
            assert router.semantic_kind == "gemm"
            assert not router.logical_attrs.linear_role.present
            continue
        assert router.semantic_kind == router.execution.lowering.semantic_family.value.value == "router"
        assert router.logical_attrs.linear_role.value.value == "moe.router"
        assert router.logical_attrs.program_kind.value == router.execution.lowering.program_kind.value == "matmul"
        assert router.quant.linear_method.value == "dense"
        assert router.quant.weight_layout.value == "ND"
        assert not router.ports.layout_b.present
        assert router.quant.input_dtype.value == router.quant.weight_dtype.value == DTypeCode.FP16
        assert router.quant.compute_dtype.value == router.logical_outputs[0].dtype == DTypeCode.FP16
        assert router.logical_outputs[0].shape == (rows, owner.num_experts)
        assert isinstance(router.semantics.value, LinearSemantics)
        assert router.semantics.value.weight_quant.storage_dtype == DTypeCode.FP16


def test_mtp_mla_dsa_observed_acceptance_and_bucket_alignment() -> None:
    """MTP on MLA+DSA covers draft KV/DSA states, observed_acceptance_length, and bucket stride."""
    assert align_verify_capture_bucket(8, 3, (4, 8, 12, 16)) == 12
    assert align_verify_capture_bucket(7, 3, (4, 8)) == 9
    assert align_verify_capture_bucket(8, 3, (4, 8, 12), enforce_eager=True) == 0
    assert cap_draft_context_len(1024, 4, 256) == 252
    assert cap_draft_context_len(1024, 4, 0) == 1024

    spec = sim.SimulationSpec(
        model="deepseek-v3.2",
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=1),
        parallel=sim.ParallelSpec(tp=1, ep=1),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="full_decode_only"),
        speculation=sim.SpeculationSpec(
            method="mtp",
            proposal_tokens=2,
            acceptance_length=1.9,
            observed_acceptance_length=2.7,
        ),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=16),
        expert=ExpertOverrides(layers=4),
        admission_tier="counterfactual_hypothesis",
    )
    scenario = sim.resolve_scenario(spec)
    step, rctx = _build_replica_ctx(
        scenario,
        sim.VerifyRequest(bs=2, ctx=1024, proposal_tokens=2, accepted_tokens=1),
    )
    assert resolve_acceptance_length(rctx) == pytest.approx(2.7)
    plan = resolve_speculation_plan(rctx, draft=resolve_effective_draft_spec(rctx))
    assert plan.archetype == "mtp"
    assert plan.verify_width == 3
    assert plan.accepted_total == 2
    assert plan.full_acceptance is False

    compiled = sim.compile_step(step)
    assert compiled.verified_program is not None
    verify_state_and_event_invariants(compiled.verified_program.graph)
    nodes = _collect_nodes(compiled.verified_program.graph.nodes_by_rank)
    op_ids = {n.op_id for n in nodes}
    for step_idx in range(2):
        assert f"draft{step_idx}.s0.l0.kv_cache_store" in op_ids
        assert f"draft{step_idx}.s0.l0.index_cache_store" in op_ids
        assert f"draft{step_idx}.s0.l0.indexer" in op_ids
        assert f"draft{step_idx}.s0.l0.attn" in op_ids
    assert "draft1.proposals" in op_ids

    pred = sim.predict(compiled)
    assert pred.span_ns > 0


def test_eagle3_fc_d2t_vocab_expansion_and_draft_max_model_len() -> None:
    """EAGLE3 emits fc fusion, GQA draft steps, FP32 d2t expansion, and caps draft context."""
    draft_key = "angelslim/qwen3-32b_eagle3"
    spec = sim.SimulationSpec(
        model="qwen3-32b",
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=1),
        parallel=sim.ParallelSpec(tp=1, ep=1),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="full_decode_only"),
        speculation=sim.SpeculationSpec(
            method="eagle3",
            proposal_tokens=3,
            draft_model=draft_key,
            draft_max_model_len=256,
        ),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=16),
        expert=ExpertOverrides(layers=2),
        admission_tier="counterfactual_hypothesis",
    )
    scenario = _attach_companion(sim.resolve_scenario(spec), draft_key, "mtp")
    step = sim.resolve_step(scenario, sim.DecodeRequest(bs=2, ctx=1024))
    compiled = sim.compile_step(step)
    assert compiled.verified_program is not None
    verify_state_and_event_invariants(compiled.verified_program.graph)

    nodes = _collect_nodes(compiled.verified_program.graph.nodes_by_rank)
    by_id = {n.op_id: n for n in nodes}
    assert "draft0.fc" in by_id
    assert "draft1.step_norm" in by_id
    assert "draft2.step_norm" in by_id
    prop_node = by_id["draft2.proposals"]
    assert prop_node.execution.speculation.draft_vocab_size == Slot.of(32000)
    assert prop_node.logical_outputs[0].dtype is DTypeCode.FP32
    assert prop_node.logical_outputs[0].shape == (2, scenario.model_spec.vocab_size)

    assert compiled.physical_plan is not None
    kernels = {k.occurrence_key[-1]: k for k in dict(compiled.physical_plan.kernels_by_rank)[0]}
    for step_idx in range(3):
        attn_node = by_id[f"draft{step_idx}.s0.l0.attn"]
        assert attn_node.execution.attention.kv_lora_rank.value_or(0) == 0
        draft_kernel = kernels[attn_node.op_id]
        assert draft_kernel.abi_binding.implementation_id == "fused_infer_attention_score"
        assert not draft_kernel.logical_attrs.abi.value.is_mla.value_or(False)
        seqs = attn_node.execution.attention.sequences
        assert len(seqs) == 2
        assert all(pair.context <= 256 for pair in seqs)

    pred = sim.predict(compiled)
    assert pred.span_ns > 0


def test_synthetic_eagle3_gqa_draft_tier_guard_and_counterfactual_compile() -> None:
    """allow_synthetic_gqa_draft is rejected in certified_shipping and compiles in counterfactual."""
    cert_spec = sim.SimulationSpec(
        model="qwen3-32b",
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=1),
        parallel=sim.ParallelSpec(tp=1, ep=1),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="full_decode_only"),
        speculation=sim.SpeculationSpec(
            method="eagle3",
            proposal_tokens=2,
            allow_synthetic_gqa_draft=True,
        ),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=4096, max_num_seqs=16),
        admission_tier="certified_shipping",
    )
    bridge_base_sc = sim.resolve_scenario(
        sim.SimulationSpec(
            model="qwen3-32b",
            hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=1),
            parallel=sim.ParallelSpec(tp=1, ep=1),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
            opt=sim.OptimizationSpec(quant="bf16", graph_capture="full_decode_only"),
            workload=sim.WorkloadSpec(block_size=128, max_model_len=4096, max_num_seqs=16),
            expert=ExpertOverrides(layers=2),
            admission_tier="counterfactual_hypothesis",
        )
    )
    cert_scenario = sim.resolve_scenario(cert_spec)
    _, cert_rctx = _build_replica_ctx(cert_scenario, sim.DecodeRequest(bs=2, ctx=512), bridge_scenario=bridge_base_sc)
    with pytest.raises(ModelingError, match="synthetic_gqa_draft_forbidden_in_certified_shipping"):
        resolve_effective_draft_spec(cert_rctx)

    cf_spec = sim.SimulationSpec(
        model="qwen3-32b",
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=1),
        parallel=sim.ParallelSpec(tp=1, ep=1),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="full_decode_only"),
        speculation=sim.SpeculationSpec(
            method="eagle3",
            proposal_tokens=2,
            allow_synthetic_gqa_draft=True,
            draft_max_model_len=1024,
        ),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=4096, max_num_seqs=16),
        expert=ExpertOverrides(layers=2),
        admission_tier="counterfactual_hypothesis",
    )
    cf_scenario = sim.resolve_scenario(cf_spec)
    _, cf_rctx = _build_replica_ctx(cf_scenario, sim.DecodeRequest(bs=2, ctx=512), bridge_scenario=bridge_base_sc)
    synth = resolve_effective_draft_spec(cf_rctx)
    assert synth is not None
    assert synth.is_synthetic is True
    assert synth.draft_provenance == SYNTHETIC_EAGLE3_GQA_PROVENANCE
    assert synth.max_position_embeddings == 1024

    synth_scenario = replace(
        cf_scenario,
        model_spec=replace(cf_scenario.model_spec, auxiliary=Slot.of(AuxiliarySpec(mtp=Slot.of(synth)))),
    )
    _, synth_rctx = _build_replica_ctx(synth_scenario, sim.DecodeRequest(bs=2, ctx=512), bridge_scenario=bridge_base_sc)
    dummy_b = LogicalGraphBuilder(prefix="", layer_idx=-1, role="decode", stage=0, requests=synth_rctx.request_ids)
    dummy_logits = dummy_b.matmul(
        dummy_b.input("h", (synth_rctx.logit_rows, synth_scenario.model_spec.hidden_size), DTypeCode.BF16),
        weight_shape=(synth_scenario.model_spec.vocab_size, synth_scenario.model_spec.hidden_size),
        transpose_b=True,
        name="lm_head",
    )
    prefix_nodes = dummy_b.emit_logical_nodes(stage=0, requests=synth_rctx.request_ids, layer_idx=-1, phase="decode")
    draft_nodes = emit_speculative_accept_and_draft(synth_rctx, dummy_logits, ExplainAccumulator())
    draft_ids = {n.op_id for n in draft_nodes}
    assert "accept" in draft_ids
    assert "draft0.fc" in draft_ids
    assert "draft1.proposals" in draft_ids
    base_compiled = sim.compile_step(sim.resolve_step(bridge_base_sc, sim.DecodeRequest(bs=2, ctx=512)))
    assert base_compiled.verified_program is not None
    verify_state_and_event_invariants(
        replace(base_compiled.verified_program.graph, nodes_by_rank=((0, (*prefix_nodes, *draft_nodes)),)),
    )

    # Simulation-mode runtime bridge also independently forbids synthetic drafts.
    with pytest.raises(ModelingError, match="scenario_synthetic_draft_requires_policy_opt_in"):
        sim.compile_step(sim.resolve_step(synth_scenario, sim.DecodeRequest(bs=2, ctx=512)))


def _dflash_scenario() -> sim.ResolvedScenario:
    dflash_key = "z-lab/qwen3.6-35b-a3b-dflash"
    dflash_spec = sim.SimulationSpec(
        model="qwen3.6-35b-a3b",
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=1),
        parallel=sim.ParallelSpec(tp=1, ep=1),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="full_decode_only"),
        speculation=sim.SpeculationSpec(
            method="dflash",
            proposal_tokens=4,
            draft_model=dflash_key,
            draft_enforce_eager=True,
        ),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=16),
        expert=ExpertOverrides(layers=4),
        admission_tier="counterfactual_hypothesis",
    )
    return _attach_companion(sim.resolve_scenario(dflash_spec), dflash_key, "dflash")


def test_dflash_prefill_prepares_context_without_proposing_a_query_block() -> None:
    step = sim.resolve_step(_dflash_scenario(), sim.PrefillRequest(bs=2, prompt_len=16))
    compiled = sim.compile_step(step)
    assert compiled.verified_program is not None
    graph = compiled.verified_program.graph
    draft = [n for n in _collect_nodes(graph.nodes_by_rank) if n.role == "draft"]
    assert draft and draft[0].logical_inputs[0].shape[0] == 32
    assert all(n.semantic_kind not in {"embedding", "acceptance", "attention"} for n in draft)
    assert draft[-1].logical_attrs.barrier_role == Slot.of("draft_ready")
    assert draft[-1].control_deps == (draft[-2].op_id,)
    assert (draft[-1].logical_outputs[0].shape, draft[-1].logical_outputs[0].logical_bytes) == ((0,), 0)
    assert any(port == "draft_ready" for _, _, _, port, _ in graph.published_outputs)
    assert sim.predict(compiled).span_ns > 0


def test_dflash_and_dspark_parallel_block_draft_and_draft_enforce_eager() -> None:
    """DFlash & DSpark emit parallel block head, Markov chain, and independent draft_enforce_eager."""
    dflash_sc = _dflash_scenario()
    dflash_step = sim.resolve_step(dflash_sc, sim.DecodeRequest(bs=2, ctx=1024))
    dflash_compiled = sim.compile_step(dflash_step)
    assert dflash_compiled.verified_program is not None
    verify_state_and_event_invariants(dflash_compiled.verified_program.graph)

    dflash_nodes = _collect_nodes(dflash_compiled.verified_program.graph.nodes_by_rank)
    draft_nodes = [n for n in dflash_nodes if n.role == "draft"]
    target_nodes = [n for n in dflash_nodes if n.role != "draft" and n.layer_idx >= 0]
    assert len(draft_nodes) > 0
    assert all(n.capture_intent.present and n.capture_intent.value.capture_mode == "eager" for n in draft_nodes)
    assert all(not n.capture.present for n in draft_nodes)
    assert any(n.capture_intent.present and n.capture_intent.value.capture_mode != "eager" for n in target_nodes)

    dflash_by_id = {n.op_id: n for n in draft_nodes}
    assert "draft0.context_features" in dflash_by_id
    assert "draft0.query_embedding" not in dflash_by_id
    embedding = dflash_by_id["draft0.embedding"]
    assert embedding.data_deps == ()
    assert embedding.control_deps == ("draft0.main_norm",)
    assert "draft0.proposals" in dflash_by_id
    assert "draft1.proposals" not in dflash_by_id
    assert dflash_by_id["draft0.proposals"].logical_outputs[0].shape == (8, dflash_sc.model_spec.vocab_size)
    assert sim.predict(dflash_compiled).span_ns > 0

    dspark_key = "inferact/kimi-k3.1-pro-dspark"
    dspark_spec = sim.SimulationSpec(
        model="qwen3-32b",
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=1),
        parallel=sim.ParallelSpec(tp=1, ep=1),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="full_decode_only"),
        speculation=sim.SpeculationSpec(
            method="dspark",
            proposal_tokens=4,
            draft_model=dspark_key,
            draft_enforce_eager=True,
        ),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=16),
        expert=ExpertOverrides(layers=2),
        admission_tier="counterfactual_hypothesis",
    )
    dspark_sc = _attach_companion(sim.resolve_scenario(dspark_spec), dspark_key, "dspark")
    dspark_step = sim.resolve_step(dspark_sc, sim.DecodeRequest(bs=2, ctx=1024))
    dspark_compiled = sim.compile_step(dspark_step)
    assert dspark_compiled.verified_program is not None
    verify_state_and_event_invariants(dspark_compiled.verified_program.graph)

    dspark_ids = {n.op_id for n in _collect_nodes(dspark_compiled.verified_program.graph.nodes_by_rank)}
    assert "draft0.context_kv_bank" in dspark_ids
    assert "draft0.markov_lookup_0" in dspark_ids
    assert "draft0.markov_gemm_0" in dspark_ids
    assert "draft0.proposals" in dspark_ids
    assert sim.predict(dspark_compiled).span_ns > 0


@pytest.mark.parametrize(
    ("accepted_tokens", "commit_on_full", "expected_commits", "expected_rollbacks"),
    [
        (2, True, 0, 5),
        (3, True, 5, 0),
    ],
)
def test_verify_state_transactions_kv_gdn_kda_conv_commit_and_rollback(
    accepted_tokens: int,
    commit_on_full: bool,
    expected_commits: int,
    expected_rollbacks: int,
) -> None:
    """KV (GQA), GDN, KDA, and Conv verify transactions pass ir/conservation commit & rollback."""
    spec = sim.SimulationSpec(
        model="qwen3.5-35b-a3b",
        hardware=sim.HardwareTarget(sku="Ascend910_9599", num_devices=1),
        parallel=sim.ParallelSpec(tp=1, ep=1),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager"),
        speculation=sim.SpeculationSpec(method="mtp", proposal_tokens=3),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=16),
        expert=ExpertOverrides(layers=4),
        admission_tier="counterfactual_hypothesis",
    )
    scenario = sim.resolve_scenario(spec)
    step, rctx = _build_replica_ctx(
        scenario,
        sim.VerifyRequest(bs=2, ctx=512, proposal_tokens=3, accepted_tokens=accepted_tokens),
    )
    base_compiled = sim.compile_step(step)
    assert base_compiled.verified_program is not None
    base_graph = base_compiled.verified_program.graph
    lctx = LayerBuildContext(replica_ctx=rctx, layer_idx=0, stage=0, plan=scenario.model_spec.layer_plans[0], prefix="s0.l0")
    assert should_emit_verify_rollback(lctx) is True
    assert should_emit_kv_verify_transaction(lctx) is True

    explain = ExplainAccumulator()
    b0 = LogicalGraphBuilder(prefix="s0.l0", layer_idx=0, role=rctx.role, stage=0, requests=rctx.request_ids)
    x_in = b0.input("x", (rctx.active_tokens, 64), DTypeCode.BF16)
    gdn_sid = StateHandleId("s0.l0.gdn_ssm")
    conv_sid = StateHandleId("s0.l0.conv")
    kv_k_sid = StateHandleId("s0.l0.kv_k")
    kv_v_sid = StateHandleId("s0.l0.kv_v")
    state_planes: tuple[tuple[StateHandleId, StateObligationPlane], ...] = (
        (gdn_sid, "ssm"), (conv_sid, "conv"), (kv_k_sid, "kv_k"), (kv_v_sid, "kv_v"),
    )
    for sid, plane in state_planes:
        b0.declare_state(sid, plane, initial_version=0, native_layer_id=Slot.of(0))

    conv_out, conv_close = emit_conv_with_verify_transaction(
        b0, lctx, x_in,
        conv_state_id=conv_sid,
        conv_pool_id=BufferName("l0.conv_pool"),
        conv_params=CausalConvParams(channels=64, kernel_width=4, has_bias=False, activation="silu"),
        state_dtype=DTypeCode.BF16,
        explain=explain,
        commit_on_full_accept=commit_on_full,
    )
    gdn_out = emit_recurrent_with_verify_transaction(
        b0, lctx, conv_out,
        ssm_state_id=gdn_sid,
        ssm_pool_id=BufferName("l0.gdn_pool"),
        gdn_params=GdnParams(hq=4, hk=4, hv=4, dk=16, dv=16),
        state_dtype=DTypeCode.FP32,
        extra_inputs=(),
        explain=explain,
        commit_on_full_accept=commit_on_full,
    )
    kv_geom = paged_kv_four_layer_geometry(
        seq_lens=rctx.q_lens, num_blocks=64, block_size=128, kv_heads=2, head_dim=32,
        dtype=DTypeCode.BF16, access_mode="write", pool_id=Slot.of(BufferName("l0.kv_k")),
    )
    _, kv_closes = emit_kv_cache_with_verify_transaction(
        b0, lctx, gdn_out,
        state_ids=(kv_k_sid, kv_v_sid),
        pool_ids=(BufferName("l0.kv_k"), BufferName("l0.kv_v")),
        cache_kind="gqa",
        kv_plane_count=2,
        kv_layout="PA_BBND",
        port_geometries=(
            PortFourLayerGeometry(PortName("kv_cache_k"), "inout", kv_geom),
            PortFourLayerGeometry(PortName("kv_cache_v"), "inout", kv_geom),
        ),
        explain=explain,
        control_deps=(conv_close, NodeId(gdn_out.producer)),
        commit_on_full_accept=commit_on_full,
    )
    l0_sink = b0.matmul(gdn_out, weight_shape=(64, 64), transpose_b=True, control_deps=kv_closes, name="sink")
    nodes0 = list(b0.emit_logical_nodes(stage=0, requests=rctx.request_ids, layer_idx=0, phase="verify"))

    lctx1 = LayerBuildContext(replica_ctx=rctx, layer_idx=1, stage=0, plan=scenario.model_spec.layer_plans[1], prefix="s0.l1")
    b1 = LogicalGraphBuilder(prefix="s0.l1", layer_idx=1, role=rctx.role, stage=0, requests=rctx.request_ids)
    kda_sid = StateHandleId("s0.l1.kda_ssm")
    b1.declare_state(kda_sid, "ssm", initial_version=0, native_layer_id=Slot.of(1))
    l1_in = b1.input("x", l0_sink.layout.shape, DTypeCode.BF16, producer=NodeId(l0_sink.producer), port=PortName(str(l0_sink.output)))
    kda_out = emit_recurrent_with_verify_transaction(
        b1, lctx1, l1_in,
        ssm_state_id=kda_sid,
        ssm_pool_id=BufferName("l1.kda_pool"),
        gdn_params=GdnParams(hq=4, hk=4, hv=4, dk=16, dv=16),
        kda_params=KdaParams(heads=4, key_heads=4, dk=16, dv=16),
        state_dtype=DTypeCode.FP32,
        extra_inputs=(),
        explain=explain,
        commit_on_full_accept=commit_on_full,
    )
    b1.matmul(b1.reshape(kda_out, (rctx.active_tokens, 64)), weight_shape=(64, 64), transpose_b=True, name="sink")
    nodes1 = list(b1.emit_logical_nodes(stage=0, requests=rctx.request_ids, layer_idx=1, phase="verify"))

    nodes = [*nodes0, *nodes1]
    graph = replace(base_graph, nodes_by_rank=((0, tuple(nodes)),))
    receipt = verify_state_and_event_invariants(graph)
    assert receipt.transactions_committed == expected_commits
    assert receipt.transactions_rolled_back == expected_rollbacks
    assert receipt.state_aliases_verified == 5


def test_conservation_rejects_unpaired_rollback_unclosed_begin_and_untransacted_alias() -> None:
    """Both SSA builder and ir/conservation.py reject unpaired rollback, unclosed begin, and bad alias."""
    spec = sim.SimulationSpec(
        model="qwen3-32b",
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=1),
        parallel=sim.ParallelSpec(tp=1, ep=1),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager"),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=4096, max_num_seqs=16),
        expert=ExpertOverrides(layers=1),
        admission_tier="counterfactual_hypothesis",
    )
    base_compiled = sim.compile_step(sim.resolve_step(sim.resolve_scenario(spec), sim.DecodeRequest(bs=1, ctx=128)))
    assert base_compiled.verified_program is not None
    base_graph = base_compiled.verified_program.graph
    sid = StateHandleId("s0.l0.kv_k")
    tx_id = TransactionId("s0.l0.bad_tx")

    # Builder-level guard rejects unpaired rollback immediately.
    b0 = LogicalGraphBuilder(prefix="s0.l0", layer_idx=0, role="decode", stage=0, requests=("r0",))
    b0.declare_state(sid, "kv_k", initial_version=0, native_layer_id=Slot.of(0))
    with pytest.raises(ModelingError, match="ssa_state_tx_unpaired_rollback"):
        b0.rollback_state_transaction(tx_id, sid, accepted_tokens=Slot.of(1), name="bad_rb")

    # Conservation-level guard independently rejects raw unpaired rollback node.
    raw_rb_node = LogicalOpNode(
        op_id="s0.l0.raw_unpaired_rb",
        semantic_kind="state_publish",
        layer_idx=0,
        role="decode",
        logical_inputs=(),
        logical_outputs=(),
        data_deps=(),
        control_deps=(),
        quant_role="none",
        stage=0,
        requests=("r0",),
        state_transactions=(
            StateTransactionOp(
                transaction_id=tx_id,
                action="rollback",
                state_id=sid,
                plane="kv_k",
                checkpoint_version=0,
                active_version=1,
                replica=0,
                accepted_tokens=Slot.of(1),
            ),
        ),
    )
    g1 = replace(base_graph, nodes_by_rank=((0, (raw_rb_node,)),))
    with pytest.raises(ModelingError, match="unpaired_state_transaction_rollback"):
        verify_state_and_event_invariants(g1)

    # Unclosed begin without commit or rollback.
    b2 = LogicalGraphBuilder(prefix="s0.l0", layer_idx=0, role="decode", stage=0, requests=("r0",))
    b2.declare_state(sid, "kv_k", initial_version=0, native_layer_id=Slot.of(0))
    bg_id = b2.begin_state_transaction(tx_id, sid, name="open_begin")
    b2.matmul(b2.input("x", (2, 16), DTypeCode.BF16), weight_shape=(16, 16), transpose_b=True, control_deps=(bg_id,), name="sink")
    g2 = replace(base_graph, nodes_by_rank=((0, b2.emit_logical_nodes(stage=0, requests=("r0",), layer_idx=0, phase="verify")),))
    with pytest.raises(ModelingError, match="unclosed_state_transaction"):
        verify_state_and_event_invariants(g2)

    # State alias referencing an unopened transaction_id is rejected by both builder and conservation.
    b3 = LogicalGraphBuilder(prefix="s0.l0", layer_idx=0, role="decode", stage=0, requests=("r0",))
    b3.declare_state(sid, "kv_k", initial_version=0, native_layer_id=Slot.of(0))
    with pytest.raises(ModelingError, match="ssa_state_alias_unopened_tx"):
        b3.advance_state_alias(
            sid, alias_kind="paged_slot_scatter", backing_pool_id=Slot.of(BufferName("l0.kv_k")), transaction_id=Slot.of(tx_id),
        )
    raw_bad_alias_node = LogicalOpNode(
        op_id="s0.l0.raw_bad_alias",
        semantic_kind="cache_store",
        layer_idx=0,
        role="decode",
        logical_inputs=(),
        logical_outputs=(),
        data_deps=(),
        control_deps=(),
        quant_role="none",
        stage=0,
        requests=("r0",),
        state_aliases=(
            StateAliasSpec(
                input_state=StateVersionRef(sid, "kv_k", 0, Slot.of(0)),
                output_state=StateVersionRef(sid, "kv_k", 1, Slot.of(0)),
                alias_kind="paged_slot_scatter",
                backing_pool_id=Slot.of(BufferName("l0.kv_k")),
                transaction_id=Slot.of(tx_id),
            ),
        ),
    )
    g3 = replace(base_graph, nodes_by_rank=((0, (raw_bad_alias_node,)),))
    with pytest.raises(ModelingError, match="state_alias_unopened_transaction"):
        verify_state_and_event_invariants(g3)


def test_mtp_dual_normalized_and_cyclic_nextn_draft_modes() -> None:
    """MTP dual_normalized head and cyclic_nextn rotating layers pass conservation and real Engine."""
    spec = sim.SimulationSpec(
        model="qwen3-32b",
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=1),
        parallel=sim.ParallelSpec(tp=1, ep=1),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager"),
        speculation=sim.SpeculationSpec(method="mtp", proposal_tokens=3),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=4096, max_num_seqs=16),
        expert=ExpertOverrides(layers=2),
        admission_tier="counterfactual_hypothesis",
    )
    base_sc = sim.resolve_scenario(spec)
    base_draft = build_synthetic_eagle3_gqa_draft(base_sc.model_spec)
    lp0 = base_draft.layer_plans[0]
    lp1 = replace(lp0, index=1, native_layer_id=1, kv_owner_layer_id=1)
    cyclic_draft: DraftSpec = replace(
        base_draft,
        kind="mtp",
        layers=2,
        input_mode="dual_normalized",
        execution_mode="cyclic_nextn",
        layer_plans=LayerSequence.from_layers((lp0, lp1)),
        is_synthetic=False,
        draft_provenance=REAL_CHECKPOINT_PROVENANCE,
    )
    cyclic_draft.validate()
    sc = replace(
        base_sc,
        model_spec=replace(base_sc.model_spec, auxiliary=Slot.of(AuxiliarySpec(mtp=Slot.of(cyclic_draft)))),
    )
    step = sim.resolve_step(sc, sim.DecodeRequest(bs=2, ctx=256))
    compiled = sim.compile_step(step)
    assert compiled.verified_program is not None
    verify_state_and_event_invariants(compiled.verified_program.graph)

    nodes = _collect_nodes(compiled.verified_program.graph.nodes_by_rank)
    op_ids = {n.op_id for n in nodes}
    assert "draft0.embed_proj" in op_ids
    assert "draft0.hidden_proj" in op_ids
    assert "draft0.s0.l0.attn" in op_ids
    assert "draft1.s0.l1.attn" in op_ids
    assert "draft2.s0.l0.attn" in op_ids
    assert "draft2.proposals" in op_ids
    assert sim.predict(compiled).span_ns > 0

    # Verify direct emit_speculative_accept_and_draft returns empty tuple when method == "none".
    none_spec = sim.SimulationSpec(
        model="qwen3-32b",
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=1),
        parallel=sim.ParallelSpec(tp=1, ep=1),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager"),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=4096, max_num_seqs=16),
        expert=ExpertOverrides(layers=2),
        admission_tier="counterfactual_hypothesis",
    )
    _, none_rctx = _build_replica_ctx(sim.resolve_scenario(none_spec), sim.DecodeRequest(bs=1, ctx=128))
    dummy_b = LogicalGraphBuilder(prefix="", layer_idx=-1, role="decode", stage=0, requests=("r0",))
    dummy_logits = dummy_b.input("logits", (1, 151936), DTypeCode.BF16)
    assert emit_speculative_accept_and_draft(none_rctx, dummy_logits, ExplainAccumulator()) == ()


@pytest.mark.parametrize(
    ("model", "sku", "pin", "method", "proposal_tokens", "expected_op"),
    [
        ("deepseek-v3.2", "Ascend910_9362", "rc1", "mtp", 1, "draft0.proposals"),
        ("qwen3-next", "Ascend910_9362", "rc1", "mtp", 1, "draft0.proposals"),
        ("glm-5.2", "Ascend910_9362", "rc1", "mtp", 1, "draft0.proposals"),
        ("qwen3.8-2.4t-a95b", "Ascend950DT_9582", "nightly", "mtp", 1, "draft0.proposals"),
        ("kimi-k3.1", "Ascend950DT_9582", "nightly", "dspark", 3, "draft0.lm_head"),
    ],
)
def test_draft_proposals_and_dspark_lm_head_select_hidden_no_duplicate_affine_port(
    model: str,
    sku: str,
    pin: str,
    method: Literal["mtp", "dspark"],
    proposal_tokens: int,
    expected_op: str,
) -> None:
    """Narrowing draft final_norm rows into lm_head/proposals never raises affine_consumer_port_not_unique."""
    spec = sim.SimulationSpec(
        model=model,
        hardware=sim.HardwareTarget(sku=sku, num_devices=1),
        parallel=sim.ParallelSpec(tp=1, ep=1),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin=pin),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="full_decode_only"),
        speculation=sim.SpeculationSpec(method=method, proposal_tokens=proposal_tokens),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=16),
        expert=ExpertOverrides(layers=2),
        admission_tier="counterfactual_hypothesis",
    )
    step = sim.resolve_step(
        sim.resolve_scenario(spec),
        sim.VerifyRequest(bs=2, ctx=1024, proposal_tokens=proposal_tokens, accepted_tokens=1),
    )
    compiled = sim.compile_step(step)
    assert compiled.verified_program is not None
    verify_state_and_event_invariants(compiled.verified_program.graph)
    nodes = _collect_nodes(compiled.verified_program.graph.nodes_by_rank)
    op_ids = {n.op_id for n in nodes}
    assert "draft0.select_hidden" in op_ids
    assert expected_op in op_ids
    assert "draft0.proposals" in op_ids
    assert sim.predict(compiled).span_ns > 0


def test_w2c_draft_mla_c8kv_sfa_tbmm_and_eagle3_companion() -> None:
    """Draft MLA C8KV (glm-5.2/5.3-flash), DSA SFA+TBMM (dsv3.2), and minimax-m2 eagle3 companion."""
    for model, attn_op, expected_sym in (
        ("glm-5.2", "draft0.s0.l0.attn", "aclnnKvQuantSparseFlashAttention"),
        ("glm-5.3-flash", "draft0.s0.l0.latent_attention0", "aclnnKvQuantSparseFlashAttentionVllm"),
    ):
        spec = sim.SimulationSpec(
            model=model, hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
            parallel=sim.ParallelSpec(tp=2, dp=2, ep=4, sp=False),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
            opt=sim.OptimizationSpec(quant="w4a8c8", kv_cache_dtype="int8"),
            speculation=sim.SpeculationSpec(method="mtp", proposal_tokens=1),
            expert=ExpertOverrides(layers=1), admission_tier="structural_probe",
        )
        compiled = sim.compile_step(sim.resolve_step(sim.resolve_scenario(spec, enforce_production_admission=False), sim.DecodeRequest(bs=1, ctx=1024)))
        assert compiled.physical_plan is not None
        compiled.physical_plan.validate_executable_abis()
        by_id = {op.occurrence_key[-1]: op.abi_binding.aclnn_symbol for op in compiled.physical_plan.kernels_by_rank[0][1]}
        assert by_id[attn_op] == expected_sym
        assert sim.predict(compiled).span_ns > 0

    dsv32_spec = sim.SimulationSpec(
        model="deepseek-v3.2", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=2, dp=2, ep=4, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="w4a8", kv_cache_dtype="bf16", fused_mc2=1),
        speculation=sim.SpeculationSpec(method="mtp", proposal_tokens=3),
        expert=ExpertOverrides(layers=1), admission_tier="structural_probe",
    )
    dsv32_comp = sim.compile_step(sim.resolve_step(sim.resolve_scenario(dsv32_spec, enforce_production_admission=False), sim.VerifyRequest(bs=1, ctx=1024, proposal_tokens=3, accepted_tokens=2)))
    assert dsv32_comp.physical_plan is not None
    dsv32_comp.physical_plan.validate_executable_abis()
    ops0 = dsv32_comp.physical_plan.kernels_by_rank[0][1]
    by_id = {op.occurrence_key[-1]: op.abi_binding.aclnn_symbol for op in ops0}
    assert by_id["draft0.s0.l0.attn"] == "aclnnSparseFlashAttentionVllm"
    assert by_id["draft0.s0.l0.q_absorb"] == "torch_npu.npu_transpose_batchmatmul"
    assert by_id["draft0.s0.l0.v_expand"] == "torch_npu.npu_transpose_batchmatmul"
    draft_idx = next(op for op in ops0 if op.occurrence_key[-1] == "draft0.s0.l0.indexer")
    assert draft_idx.output_ports[0].logical_shape == (4, 1, 2048)

    # minimax-m2 eagle3 resolves real companion draft spec.
    mm_spec = sim.SimulationSpec(
        model="minimax-m2", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, dp=1, ep=4, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="bf16"),
        speculation=sim.SpeculationSpec(method="eagle3", proposal_tokens=3, draft_model="thoughtworks/minimax-m2.5-eagle3"),
        expert=ExpertOverrides(layers=1), admission_tier="structural_probe",
    )
    mm_base = sim.resolve_scenario(replace(mm_spec, speculation=sim.SpeculationSpec()), enforce_production_admission=False)
    _, mm_rctx = _build_replica_ctx(sim.resolve_scenario(mm_spec, enforce_production_admission=False), sim.DecodeRequest(bs=1, ctx=512), bridge_scenario=mm_base)
    resolved = resolve_effective_draft_spec(mm_rctx)
    assert resolved is not None and resolved.hidden_size == 3072


def test_w2c_speculation_ngp_dspark_swa_and_archetype_mismatch() -> None:
    """Verify paired_sfa_draft_swa_requires_separate_unsharded_cache & speculative_contract_method_archetype_mismatch."""
    swa_spec = sim.SimulationSpec(
        model="kimi-k3.1", hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(tp=2, dp=2, ep=4, dcp=1, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="w4a8_mxfp", kv_cache_dtype="fp8"),
        speculation=sim.SpeculationSpec(method="dspark", proposal_tokens=3, draft_model="inferact/kimi-k3.1-pro-dspark"),
        expert=ExpertOverrides(layers=4), admission_tier="structural_probe",
    )
    swa_step = sim.resolve_step(sim.resolve_scenario(swa_spec, enforce_production_admission=False), sim.VerifyRequest(bs=1, ctx=1024, proposal_tokens=3, accepted_tokens=2))
    with pytest.raises(ModelingError, match="paired_sfa_draft_swa_requires_separate_unsharded_cache"):
        sim.compile_step(swa_step)

    mtp_spec = sim.SimulationSpec(
        model="deepseek-v4.1-flash", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=2, dp=2, ep=4, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="bf16", kv_cache_dtype="bf16"),
        speculation=sim.SpeculationSpec(method="mtp", proposal_tokens=1),
        expert=ExpertOverrides(layers=1), admission_tier="structural_probe",
    )
    mtp_step = sim.resolve_step(sim.resolve_scenario(mtp_spec, enforce_production_admission=False), sim.VerifyRequest(bs=1, ctx=1024, proposal_tokens=1, accepted_tokens=1))
    with pytest.raises(ModelingError, match="speculative_contract_method_archetype_mismatch"):
        sim.compile_step(mtp_step)


def test_w2e_mtp_eh_norm_gate_and_quantized_draft_parity() -> None:
    """Verify normalized_concat retains _fused_eh_norm_kernel while concat DSV32 W4A8 quantizes draft MLA+MoE."""
    # 1. GLM-5.3-Flash uses input_mode='normalized_concat' -> emits _fused_eh_norm_kernel.
    g53_spec = sim.SimulationSpec(
        model="glm-5.3-flash", hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(tp=2, dp=2, ep=4, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="w8a8_mxfp8", kv_cache_dtype="int8"),
        speculation=sim.SpeculationSpec(method="mtp", proposal_tokens=1),
        expert=ExpertOverrides(layers=4), admission_tier="structural_probe",
    )
    g53_comp = sim.compile_step(sim.resolve_step(sim.resolve_scenario(g53_spec, enforce_production_admission=False), sim.DecodeRequest(bs=2, ctx=512)))
    assert g53_comp.physical_plan is not None
    g53_comp.physical_plan.validate_executable_abis()
    g53_syms = {op.occurrence_key[-1]: op.abi_binding.aclnn_symbol for op in g53_comp.physical_plan.kernels_by_rank[0][1]}
    assert g53_syms["draft0.eh_norm"] == "_fused_eh_norm_kernel"

    # 2. DeepSeek-V3.2 W4A8 MTP uses input_mode='concat' (no _fused_eh_norm_kernel) and quantizes draft MLA+MoE.
    dsv32_spec = sim.SimulationSpec(
        model="deepseek-v3.2", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=2, dp=2, ep=4, sp=False),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="w4a8", kv_cache_dtype="bf16", fused_mc2=1),
        speculation=sim.SpeculationSpec(method="mtp", proposal_tokens=3),
        expert=ExpertOverrides(layers=4), admission_tier="structural_probe",
    )
    dsv32_comp = sim.compile_step(sim.resolve_step(sim.resolve_scenario(dsv32_spec, enforce_production_admission=False), sim.VerifyRequest(bs=2, ctx=512, proposal_tokens=3, accepted_tokens=2)))
    assert dsv32_comp.physical_plan is not None
    dsv32_comp.physical_plan.validate_executable_abis()
    dsv32_syms = {op.occurrence_key[-1]: op.abi_binding.aclnn_symbol for op in dsv32_comp.physical_plan.kernels_by_rank[0][1]}
    assert "draft0.eh_norm" not in dsv32_syms
    assert dsv32_syms["draft0.s0.l0.qkv_a_proj"] == "aclnnQuantMatmulV5"
    assert dsv32_syms["draft0.s0.l0.q_b"] == "aclnnQuantMatmulV5"
    assert dsv32_syms["draft0.s0.l0.o_proj"] == "aclnnQuantMatmulV5"
    for step in range(3):
        prefix = f"draft{step}.s0.l0."
        # Dispatch supplies per-token scales. The fused first GMM quantizes
        # SwiGLU's result directly for the second GMM in each MTP step.
        chain = [symbol for name, symbol in dsv32_syms.items() if name.startswith(prefix)
                 and symbol.startswith(("aclnnMoeDistribute", "aclnnGroupedMatmul"))]
        assert chain == [
            symbols.MoeDistributeDispatchV2, symbols.GroupedMatmulSwigluQuantV2,
            symbols.GroupedMatmulV4, symbols.MoeDistributeCombineV2,
        ]
        assert prefix + "expert_up_quant" not in dsv32_syms


def test_w2g_glm52_mtp1_captured_accept_and_a5_dsv32_fp8_spec3_qsfa() -> None:
    """Verify captured MTP1 accept preserves verify logit_rows supply and A5 FP8 SPEC3 uses KvQuantSparseFlashAttentionVllm."""
    # 1. GLM-5.2 MTP1 BSPD4 with cudagraph_capture_sizes=(1, 2, 8, 32) preserves 8-row (32B) accept supply.
    glm52_spec = sim.SimulationSpec(
        model="glm-5.2", hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=4),
        parallel=sim.ParallelSpec(
            tp=2, dp=2, ep=4, sp=True, shared_expert_dp=True,
            scoped_tp=(("embedding_tensor_parallel_size", 2), ("lmhead_tensor_parallel_size", 2)),
        ),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="v0.34.0rc1@f76408ca"),
        opt=sim.OptimizationSpec(
            quant="w8a8c8", kv_cache_dtype="int8", graph_capture="full_decode_only",
            cudagraph_capture_sizes=(1, 2, 8, 32), flashcomm1=True, mlapo=True,
            npugraph_ex=True, enable_super_kernel=True, multistream_shared_expert=True, force_eplb=True,
        ),
        speculation=sim.SpeculationSpec(method="mtp", proposal_tokens=1, acceptance_length=1.5),
        expert=ExpertOverrides(layers=2, n_routed_experts=64, num_experts_per_tok=8),
        admission_tier="structural_probe",
    )
    glm52_comp = sim.compile_step(sim.resolve_step(sim.resolve_scenario(glm52_spec, enforce_production_admission=False), sim.DecodeRequest(bs=4, ctx=4108)))
    assert glm52_comp.physical_plan is not None
    glm52_comp.physical_plan.validate_executable_abis()
    assert sim.predict(glm52_comp).span_ns > 0
    accept_op = next(op for op in glm52_comp.physical_plan.kernels_by_rank[0][1] if op.occurrence_key[-1] == "accept")
    assert accept_op.output_ports[0].logical_shape == (8, 1)
    assert accept_op.output_ports[0].payload_bytes == 32

    # 2. DeepSeek-V3.2 A5 FP8KV SPEC3 binds all 4 target + 3 draft attention ops to KvQuantSparseFlashAttentionVllm.
    dsv32_a5 = sim.SimulationSpec(
        model="deepseek-v3.2", hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(tp=1, dp=4, ep=4),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="fp8", kv_cache_dtype="fp8_e4m3", graph_capture="full_decode_only"),
        speculation=sim.SpeculationSpec(method="mtp", proposal_tokens=3, acceptance_length=2.5),
        expert=ExpertOverrides(layers=4, n_routed_experts=256, num_experts_per_tok=8),
        admission_tier="structural_probe",
    )
    dsv32_comp = sim.compile_step(sim.resolve_step(sim.resolve_scenario(dsv32_a5, enforce_production_admission=False), sim.DecodeRequest(bs=1, ctx=332)))
    assert dsv32_comp.physical_plan is not None
    dsv32_comp.physical_plan.validate_executable_abis()
    ops0 = dsv32_comp.physical_plan.kernels_by_rank[0][1]
    assert sum(1 for op in ops0 if op.abi_binding.aclnn_symbol == "aclnnKvQuantSparseFlashAttentionVllm") == 7
    assert sum(1 for op in ops0 if op.abi_binding.aclnn_symbol == "aclnnFusedInferAttentionScore") == 0


@pytest.mark.parametrize(("anchor", "width"), [(Slot.empty(), 6), (Slot.of(True), 5), (Slot.of(False), 6)])
def test_shared_kv_dspark_query_width(anchor: Slot[bool], width: int) -> None:
    """Query rows follow anchor sampling while KV context consumes all verified positions."""
    spec = sim.SimulationSpec(
        model="deepseek-v4.1-flash",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=8),
        parallel=sim.ParallelSpec(tp=1, dp=8, ep=8),
        speculation=sim.SpeculationSpec(method="dspark", proposal_tokens=5),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=16),
        admission_tier="counterfactual_hypothesis",
    )
    sc = sim.resolve_scenario(spec)
    aux = sc.model_spec.auxiliary.value
    draft = replace(aux.dspark.value, sample_from_anchor=anchor)
    assert draft.uses_block_vocab_embedding
    sc = replace(sc, model_spec=replace(sc.model_spec, auxiliary=Slot.of(replace(aux, dspark=Slot.of(draft)))))
    step, ctx = _build_replica_ctx(sc, sim.VerifyRequest(bs=2, ctx=1024, proposal_tokens=5, accepted_tokens=3))
    assert step.verify_width == 6
    builder = LogicalGraphBuilder(prefix="", layer_idx=-1, role="decode", stage=0, requests=ctx.request_ids)
    logits = builder.matmul(
        builder.input("h", (ctx.logit_rows, sc.model_spec.hidden_size), DTypeCode.BF16),
        weight_shape=(sc.model_spec.vocab_size, sc.model_spec.hidden_size), transpose_b=True, name="lm_head",
    )
    nodes = {n.op_id: n for n in emit_speculative_accept_and_draft(ctx, logits, ExplainAccumulator())}
    assert nodes["draft0.s0.l0.q_a"].logical_inputs[0].shape[0] == len(ctx.views) * width
    assert nodes["draft0.l0.context_kv_norm"].logical_inputs[0].shape[0] == len(ctx.views) * 6
    expected_head_rows = len(ctx.views) * (5 if anchor.value_or(False) else 1)
    assert nodes["draft0.lm_head"].logical_inputs[0].shape[0] == expected_head_rows
    for pos in range(5):
        assert nodes[f"draft0.markov_gemm_{pos}"].logical_inputs[0].shape[0] == len(ctx.views)
    base_rows = [node.logical_outputs[0].shape[0] for name, node in nodes.items() if name.startswith("draft0.markov_base_")]
    assert base_rows == ([len(ctx.views)] * 5 if anchor.value_or(False) else [])


@pytest.mark.parametrize("layers", [2, 4])
def test_shared_mx_dspark_physical_contracts(layers: int) -> None:
    """Exercise the verify and block passes with independent query and context widths."""
    spec = sim.SimulationSpec(
        model="deepseek-v4.1-flash",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=8),
        parallel=sim.ParallelSpec(tp=1, dp=8, ep=8),
        speculation=sim.SpeculationSpec(method="dspark", proposal_tokens=5, acceptance_length=4),
        opt=sim.OptimizationSpec(quant="mxfp8_mxfp4", kv_cache_dtype="fp8_e4m3",
                                 fused_mc2=3, graph_capture="full_decode_only",
                                 cudagraph_capture_sizes=(2, 10, 12), engram_cpu_offload=True),
        expert=ExpertOverrides(layers=layers),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=16),
        admission_tier="counterfactual_hypothesis",
    )
    sc = sim.resolve_scenario(spec)
    aux = sc.model_spec.auxiliary.value
    draft = replace(aux.dspark.value, sample_from_anchor=Slot.of(True), kv_dtype="fp8_e4m3")
    sc = replace(sc, model_spec=replace(sc.model_spec, auxiliary=Slot.of(replace(aux, dspark=Slot.of(draft)))))
    step = sim.resolve_step(sc, sim.VerifyRequest(bs=2, ctx=1024, proposal_tokens=5, accepted_tokens=3))
    compiled = sim.compile_step(step)
    compiled.physical_plan.validate_executable_abis()
    for _, kernels in compiled.physical_plan.kernels_by_rank:
        ops = {k.occurrence_key[-1]: k for k in kernels}
        names = list(ops)
        assert names.index("s0.l0.unpack") < names.index("s0.l1.engram_apply") < names.index("s0.l1.attention.hc_mix")
        assert sum(k.abi_binding.aclnn_symbol == "aclnnMegaMoe" for k in kernels) == layers + 3
        for prefix, depth, rows, top_k, experts in (("s0", layers, 12, 6, 384), ("draft0.s0", 3, 10, 3, 128)):
            for index in range(depth):
                base = f"{prefix}.l{index}"
                moe = ops[f"{base}.unpack"]
                assert (moe.spec.tokens, moe.spec.top_k, moe.spec.fused_mc2_mode) == (rows, top_k, 3)
                route = moe.spec.routing.value
                assert (route.num_logical_experts, route.global_routed_tokens) == (experts, rows * 8 * top_k)
                weights = {p.port_name: p.dtype for p in moe.input_ports}
                for suffix in ("1", "2"):
                    assert weights["weight" + suffix] == DTypeCode.FP4_E2M1
                    assert weights["shared_weight" + suffix] == DTypeCode.FP8_E4M3
                assert f"{base}.join" not in ops and f"{base}.o_proj" not in ops
                assert f"{base}.wo_a" in ops and f"{base}.wo_b" in ops
                assert ops[f"{base}.attn"].spec.query_tokens == rows
                assert ops[f"{base}.attn"].spec.kv_dtype == DTypeCode.FP8_E4M3
        for i in range(5):
            for role, symbol in (("nan", "aclnnNeTensor"), ("mask", "aclnnInplaceMaskedFillScalar"),
                                 ("argmax", "aclnnArgMax")):
                assert ops[f"draft0.markov_{role}_{i}"].abi_binding.aclnn_symbol == symbol
        for name in ("context_features", "context_wkv_proj"):
            assert ops[f"draft0.{name}"].abi_binding.aclnn_symbol == "aclnnQuantMatmulV5"
    for _, nodes in compiled.verified_program.graph.nodes_by_rank:
        graph = {n.op_id: n for n in nodes}
        for name in ("context_features", "context_wkv_proj"):
            # RMSNorm may fuse with dynamic MX quantization.
            projection = graph[f"draft0.{name}"]
            quant = graph[projection.data_deps[0]]
            assert any(o.shape[0] == 12 and o.dtype == DTypeCode.FP8_E4M3 for o in quant.logical_outputs)
            assert any(o.dtype == DTypeCode.FP8_E8M0 for o in quant.logical_outputs)
        for i in range(1, 5):
            assert f"draft0.markov_argmax_{i - 1}" in graph[f"draft0.markov_lookup_{i}"].data_deps
        states = [(a.input_state.state_id.value, a.input_state.version, a.output_state.version)
                  for node in nodes if node.op_id.startswith("draft0.") for a in node.state_aliases]
        assert states == [(f"draft.s0.l{i}.local_window_kv", v, v + 1) for v in range(2) for i in range(3)]


@pytest.mark.live_npu
@pytest.mark.case_timeout(60)
@pytest.mark.skipif(not live_npu_enabled(), reason="requires an assigned live NPU")
def test_live_block_markov_sampling_depends_on_previous_token() -> None:
    """A NaN must not win the first position or influence the next lookup."""
    visible_live_phy_ids()
    torch, _ = require_live_npu()
    device = torch.device("npu", torch.npu.current_device())
    scores = torch.tensor([[float("nan"), 2, 1], [1, 0, 2]], dtype=torch.bfloat16, device=device)
    bias = torch.tensor([[0, 0, 0], [0, 0, 3], [3, 0, 0]], dtype=torch.bfloat16, device=device)
    token = torch.zeros(2, device=device, dtype=torch.int64)
    selected = []
    for position in range(2):
        logits = (scores if position == 0 else torch.zeros_like(scores)) + bias.index_select(0, token)
        token = logits.masked_fill(torch.ne(logits, logits), torch.finfo(logits.dtype).min).argmax(dim=-1)
        selected.append(token)
    assert torch.stack(selected, dim=1).cpu().tolist() == [[1, 2], [2, 0]]
