# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock tests for L5 frontend step_boundary, driver assembly, and post-lowering capture audit."""
from __future__ import annotations

from dataclasses import replace

import mindie_agent.sim as sim
import pytest
from mindie_agent.sim.frontend import (
    assemble_multi_step_repeat,
    build_iteration_graph,
    build_logical_graph,
    compile_iteration_step,
    compile_logical_step,
    emit_boundary_state_commit,
    emit_boundary_state_prepare,
    emit_cross_stream_handoff,
    emit_engram_lookback_prepare,
    emit_explicit_buffer_fill,
    emit_kv_slot_mapping_prepare,
    emit_logits_and_sampling_exit,
    emit_rope_position_prepare,
    emit_step_embedding,
    emit_step_sync_barrier,
    evaluate_compiled_step,
    lookup_triton_boundary_template,
    plan_layer_group_folding,
    resolve_capsule_registry,
    verify_step_boundary_ownership,
)
from mindie_agent.sim.frontend.common import (
    ExplainAccumulator,
    ReplicaBuildContext,
    build_capture_declaration,
    build_step_capture_intent,
)
from mindie_agent.sim.frontend.norm_residual import AttnResState
from mindie_agent.sim.ir.bindings import BufferName, DTypeCode, NodeId, PortName, canonical_sha256
from mindie_agent.sim.ir.conservation import verify_state_and_event_invariants
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.logical_graph import (
    EventId,
    LogicalModelGraph,
    LogicalOpNode,
    ParallelTopology,
    SpeculativeContract,
    StateHandleId,
    StreamId,
    TensorSpec,
    TransactionId,
)
from mindie_agent.sim.ir.op_contracts import SequenceLengthPair
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
from mindie_agent.sim.ir.op_semantics import NormPointwiseSemantics
from mindie_agent.sim.ir.provenance import EMPTY_PROVENANCE
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.resolve.deployment import resolve_deployment
from mindie_agent.sim.resolve.step import resolve_step_request
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model_types import LayerSequence
from mindie_agent.sim.schema.tensors import TensorValue
from mindie_agent.sim.schema.workload import IterationPlan, RequestView


def _make_replica_ctx(step: sim.ResolvedStep) -> ReplicaBuildContext:
    deployment = resolve_deployment(step.scenario)
    step_request = resolve_step_request(step)
    views = dict(step_request.requests_by_replica)[0]
    q_lens = tuple(v.q_len for v in views)
    ctx_lens = tuple(v.context for v in views)
    seq_lens = tuple(q + c for q, c in zip(q_lens, ctx_lens, strict=True))
    tokens = sum(q_lens)
    return ReplicaBuildContext(
        scenario=step.scenario,
        step=step,
        runtime=deployment.runtime, machine=deployment.contract.hardware, request_views=dict(step_request.requests_by_replica),
        model=deployment.contract.model,
        replica=0,
        stage=0,
        role="prefill" if step.phase == "prefill" else "decode",
        views=views,
        request_ids=tuple(v.request_id for v in views),
        active_tokens=tokens,
        padded_tokens=max(tokens, step.padded_tokens),
        logit_rows=len(views),
        q_lens=q_lens,
        context_lens=ctx_lens,
        seq_lens=seq_lens,
        sequence_pairs=tuple(SequenceLengthPair(q, c) for q, c in zip(q_lens, seq_lens, strict=True)),
        act_dtype=DTypeCode.BF16,
        kv_dtype=DTypeCode.BF16,
        index_dtype=DTypeCode.BF16,
        block_size=step.allocator_block_size,
        kernel_block_size=step.kernel_block_size,
        kv_pool_num_blocks=64,
        capture_intent=build_step_capture_intent(step),
        capture_decl=build_capture_declaration(step, tokens, -1),
    )


def _qwen_spec(
    *,
    graph_capture: str = "full_decode_only",
    layers: int = 4,
    tp: int = 2,
    dp: int = 1,
    pp: int = 1,
) -> sim.SimulationSpec:
    return sim.SimulationSpec(
        model="qwen3-32b",
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=tp * dp * pp),
        parallel=sim.ParallelSpec(tp=tp, dp=dp, pp=pp),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture=graph_capture),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=64),
        expert=sim.ExpertOverrides(layers=layers),
        admission_tier="counterfactual_hypothesis",
    )


def test_step_boundary_data_producers_ssa_edges_and_triton_abi() -> None:
    """Data producers ground in triton_kv_mtp.py and wire real SSA data edges with zero self-cert."""
    scen = sim.resolve_scenario(_qwen_spec(layers=2))
    step = sim.resolve_step(scen, sim.DecodeRequest(bs=4, ctx=256))
    rctx = _make_replica_ctx(step)
    explain = ExplainAccumulator()

    # 1. Token embedding producer
    embed_node, hidden = emit_step_embedding(rctx, explain)
    assert embed_node.op_id == "embedding"
    assert embed_node.semantic_kind == "embedding"
    assert hidden.producer == "embedding"
    assert hidden.layout.shape == (rctx.active_tokens, rctx.model.hidden_size)

    # 2. RoPE position + 4D cos/sin table producer grounded in _prepare_pos_seq_lens_kernel
    rope_out = emit_rope_position_prepare(rctx, explain, multimodal=False, emit_sincos_table=True)
    assert rope_out.abi_id == "_prepare_pos_seq_lens_kernel"
    assert lookup_triton_boundary_template(rope_out.abi_id).ecosystem == "triton"
    assert rope_out.seq_lens.present is True
    assert rope_out.cos.present is True
    assert rope_out.sin.present is True
    sincos_node = rope_out.nodes[-1]
    assert sincos_node.semantic_kind == "rotary"
    assert rope_out.positions.producer in sincos_node.data_deps
    cos_geom = next(g.geometry for g in sincos_node.port_geometries if g.port == PortName("cos"))
    assert cos_geom.abi_physical_view.rank == 4
    assert cos_geom.abi_physical_view.view_dims[1:3] == (1, 1)

    # Multimodal RoPE positions use _prepare_rope_positions_kernel
    mm_rope = emit_rope_position_prepare(rctx, explain, multimodal=True, emit_sincos_table=False)
    assert mm_rope.abi_id == "_prepare_rope_positions_kernel"
    assert mm_rope.seq_lens.present is False

    # 3. Paged KV slot_mapping producer consumes positions via real SSA data edge
    slot_nodes, slot_val = emit_kv_slot_mapping_prepare(rctx, rope_out.positions, explain)
    assert len(slot_nodes) == 1
    assert rope_out.positions.producer in slot_nodes[0].data_deps
    assert any(prod == rope_out.positions.producer for _, prod, _ in slot_nodes[0].input_producers)
    assert slot_val.layout.shape == (rctx.active_tokens,)

    # 4. LM head + categorical sampling index exit consumes logits via real SSA data edge
    logits_out = emit_logits_and_sampling_exit(rctx, hidden, explain, emit_sampling_index=True)
    assert logits_out.sampled_tokens.present is True
    by_id = {n.op_id: n for n in logits_out.nodes}
    assert by_id["lm_head"].is_component_exit is True
    assert "lm_head" in by_id["sample_prepare_mass"].data_deps
    assert "sample_prepare_mass" in by_id["sample_tokens"].data_deps
    assert by_id["sample_tokens"].is_component_exit is True

    # 5. Engram lookback producer fails on non-engram model and succeeds on engram model
    with pytest.raises(ModelingError, match="engram_lookback_requires_model_engram_spec"):
        emit_engram_lookback_prepare(rctx, explain)

    engram_spec = sim.SimulationSpec(
        model="deepseek-v4.1-flash",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(tp=1, dp=4, ep=4),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager"),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=4096, max_num_seqs=32),
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="counterfactual_hypothesis",
    )
    engram_step = sim.resolve_step(sim.resolve_scenario(engram_spec), sim.DecodeRequest(bs=4, ctx=256))
    engram_rctx = _make_replica_ctx(engram_step)
    lookback_out = emit_engram_lookback_prepare(engram_rctx, explain)
    assert lookback_out.abi_id == "_gather_lookback_kernel"
    assert lookback_out.req_ids.producer in lookback_out.nodes[-1].data_deps
    assert lookback_out.lookback.layout.shape == (len(engram_rctx.views), lookback_out.depth)

    all_nodes = (embed_node, *rope_out.nodes, *slot_nodes, *logits_out.nodes, *lookback_out.nodes)
    verify_step_boundary_ownership(all_nodes)
    assert all(n.provenance == EMPTY_PROVENANCE for n in all_nodes)
    assert all(n.source_bindings == () for n in all_nodes)


def _assert_exit_inputs(node: LogicalOpNode, *sources: tuple[str, str]) -> None:
    assert node.data_deps == tuple(producer for producer, _ in sources)
    assert node.input_producers == tuple((idx, producer, port) for idx, (producer, port) in enumerate(sources))
    assert tuple((b.producer.value, b.port.value) for b in node.ports.input_bindings.value) == sources
    assert tuple((g.producer.value.value, g.producer_port.value.value) for g in node.ports.tensor_inputs) == sources
    assert tuple((g.shape.value, g.dtype.value) for g in node.ports.tensor_inputs) == tuple(
        (spec.shape, spec.dtype) for spec in node.logical_inputs
    )


def _hc_exit_input(lowrank: int) -> tuple[ReplicaBuildContext, TensorValue]:
    step = sim.resolve_step(sim.resolve_scenario(_qwen_spec(layers=1, tp=1)), sim.DecodeRequest(bs=4, ctx=128))
    ctx = _make_replica_ctx(step)
    layer = replace(ctx.model.layer_plans[0], hyper_connections=True, hc_mult=4, hc_lowrank=lowrank)
    ctx = replace(ctx, model=replace(ctx.model, layer_plans=LayerSequence.from_layers((layer,))))
    streams = LogicalGraphBuilder().input(
        "hidden", (ctx.active_tokens, layer.hc_mult * ctx.model.hidden_size), ctx.act_dtype,
        producer=NodeId("s0.l0.ffn.hc_post"), port=PortName("streams"),
    )
    return ctx, streams


def test_tgr_exit_emits_ordered_silu_group_and_real_logits_edge() -> None:
    ctx, streams = _hc_exit_input(lowrank=64)
    explain = ExplainAccumulator()
    out = emit_logits_and_sampling_exit(ctx, streams, explain)
    ids = tuple(f"final.hc_head_{stem}" for stem in ("norm", "down", "silu", "up", "mix"))
    assert tuple(n.op_id for n in out.nodes) == (*ids, "lm_head")
    norm, down, silu, up, mix, lm = out.nodes
    (group,) = norm.execution.lowering.structure_subgraphs
    assert (group.key, group.role.value, group.block.value) == ("final.hc_pre", "hc_pre", "head")
    assert tuple(m.value for m in group.member_ids) == ids
    assert ctx.capture_decl.present
    for node in out.nodes[:-1]:
        assert node.execution.lowering.structure_subgraphs == (group,)
        assert node.capture == ctx.capture_decl
    assert isinstance(norm.semantics.value, NormPointwiseSemantics)
    assert norm.semantics.value.gamma_offset == norm.execution.pointwise.norm_weight_offset.value == 1.0
    assert norm.execution.pointwise.norm_eps.value == ctx.model.norm_eps
    assert norm.execution.pointwise.reduction_width.value == ctx.model.hidden_size
    assert norm.execution.pointwise.hc_mult.value == mix.execution.pointwise.hc_mult.value == 4
    assert tuple(n.execution.pointwise.hc_role.value for n in (down, silu, up, mix)) == (
        "lowrank_head_down", "lowrank_silu", "lowrank_head_up", "gate_mix",
    )
    assert silu.semantic_kind == "activation"
    assert down.logical_outputs[0].shape == silu.logical_outputs[0].shape == (ctx.active_tokens, 64)
    assert up.logical_outputs[0].shape == norm.logical_outputs[0].shape == streams.layout.shape
    assert mix.logical_outputs[0].shape == (ctx.active_tokens, ctx.model.hidden_size)
    _assert_exit_inputs(norm, (streams.producer, "streams"))
    for source, consumer in ((norm, down), (down, silu), (silu, up), (mix, lm)):
        _assert_exit_inputs(consumer, (source.op_id, source.logical_outputs[0].name))
    _assert_exit_inputs(mix, (norm.op_id, "output"), (up.op_id, "output"))
    assert {n.node_id for n in explain.freeze().nodes} == {f"op:{mix.op_id}", "op:lm_head"}


def test_learned_mhc_exit_emits_fp32_weights_before_residual() -> None:
    ctx, streams = _hc_exit_input(lowrank=0)
    out = emit_logits_and_sampling_exit(ctx, streams, ExplainAccumulator())
    assert tuple(n.op_id for n in out.nodes) == (
        "hc_head_proj", "hc_head_sigmoid", "hc_head_mix", "final_norm", "lm_head",
    )
    proj, sigmoid, mix, norm, _ = out.nodes
    assert proj.quant.weight_dtype.value == proj.quant.compute_dtype.value == DTypeCode.FP32
    assert proj.execution.pointwise.hc_mult.value == mix.execution.pointwise.hc_mult.value == 4
    assert sigmoid.execution.pointwise.hc_role.value == "final_collapse_sigmoid"
    assert mix.execution.pointwise.hc_role.value == "final_collapse_mix"
    assert tuple(g.port.value for g in mix.ports.tensor_inputs) == ("weights", "x")
    assert tuple(s.dtype for s in mix.logical_inputs) == (DTypeCode.FP32, ctx.act_dtype)
    assert tuple(s.shape for s in mix.logical_inputs) == ((ctx.active_tokens, 4), streams.layout.shape)
    assert mix.logical_outputs[0].dtype == ctx.act_dtype
    _assert_exit_inputs(mix, (sigmoid.op_id, sigmoid.logical_outputs[0].name), (streams.producer, "streams"))
    _assert_exit_inputs(norm, (mix.op_id, "output"))


def test_attn_res_exit_consumes_native_hidden_states_once() -> None:
    step = sim.resolve_step(sim.resolve_scenario(_qwen_spec(layers=1, tp=1)), sim.DecodeRequest(bs=2, ctx=128))
    ctx = _make_replica_ctx(step)
    layer = replace(ctx.model.layer_plans[0], residual_block_size=2)
    ctx = replace(ctx, model=replace(ctx.model, layer_plans=LayerSequence.from_layers((layer,))))
    explain = ExplainAccumulator()
    _, hidden = emit_step_embedding(ctx, explain)
    final, native_hidden = AttnResState.start(ctx, hidden).final(ctx, explain)
    assert final.semantic_kind == "attn_res_prefix"
    assert native_hidden.output == "hidden_states"
    out = emit_logits_and_sampling_exit(ctx, native_hidden, explain)
    assert tuple(n.op_id for n in (final, *out.nodes)) == ("final.attn_res_fwd", "final_norm", "lm_head")
    _assert_exit_inputs(out.nodes[0], (final.op_id, "hidden_states"))


def test_engram_hash_table_views_preserve_offsets_strides_and_capture() -> None:
    spec = sim.SimulationSpec(
        model="deepseek-v4.1-flash", hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=1),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="w8a8", graph_capture="full"),
        expert=sim.ExpertOverrides(layers=16), admission_tier="structural_probe",
    )
    scenario = sim.resolve_scenario(spec, enforce_production_admission=False)
    graph = build_logical_graph(sim.resolve_step(scenario, sim.DecodeRequest(bs=3, ctx=512)), scope="body")
    nodes = graph.nodes_by_rank[0][1]
    (grid,) = (n for n in nodes if n.semantic_kind == "engram_query")
    rows, tables, columns = grid.logical_outputs[0].shape
    aliases = [n for n in nodes if n.ports.alias_of == Slot.of(NodeId(grid.op_id))]
    assert tables == len(aliases) == 2
    assert rows >= 3 and grid.capture_intent == Slot.of(graph.capture_intent)
    for index, node in enumerate(aliases):
        assert node.capture_intent == grid.capture_intent
        assert node.data_deps == (grid.op_id,) and node.semantic_kind == "view"
        assert not node.ports.materialized.value and node.execution.lowering.launch_count.value == 0
        (table,) = node.ports.tensor_outputs
        assert table.shape.value == (rows, columns)
        layout = table.layout.value
        assert layout.storage_shape.value == (rows, tables, columns)
        assert layout.strides == (tables * columns, 1)
        assert layout.offset == index * columns
        assert any(n.semantic_kind == "engram_ids" and n.data_deps == (node.op_id,) for n in nodes)


def test_step_boundary_state_effects_sync_events_and_no_abi_companion_duplication() -> None:
    """State Fill/transactions and cross-stream events pass conservation; MemSet/PadV3 are forbidden."""
    scen = sim.resolve_scenario(_qwen_spec(layers=2))
    step = sim.resolve_step(scen, sim.DecodeRequest(bs=2, ctx=128))
    rctx = _make_replica_ctx(step)
    explain = ExplainAccumulator()

    # 1. Explicit state transaction: begin -> Fill state alias -> commit, verified by ir/conservation.py
    sid = StateHandleId("step.ssm_scratch")
    tx_id = TransactionId("step.boundary_tx")
    handle = emit_boundary_state_prepare(
        rctx, state_id=sid, plane="ssm", transaction_id=tx_id, initial_version=0, explain=explain,
    )
    assert handle.begin_node.present is True
    assert handle.begin_node_id.present is True
    fill_node, fill_id = emit_explicit_buffer_fill(
        rctx, name="init_ssm_scratch", target_shape=(2, 64), dtype=DTypeCode.FP32,
        state_id=sid, plane="ssm", initial_version=0,
        backing_pool_id=Slot.of(BufferName("ssm_scratch_pool")),
        transaction_id=Slot.of(tx_id), control_deps=(handle.begin_node_id.value,), explain=explain,
    )
    commit_node, commit_id = emit_boundary_state_commit(
        rctx, handle, action="commit", active_version=1, accepted_tokens=Slot.of(2),
        control_deps=(fill_id,), explain=explain,
    )

    # 2. Pure sync barrier + paired cross-stream event handoff (zero tensors!)
    bar_node, bar_id = emit_step_sync_barrier(
        rctx, barrier_role="input_ready", control_deps=(commit_id,), explain=explain,
    )
    handoff = emit_cross_stream_handoff(
        rctx, event_id=EventId("step_handoff_ev"),
        src_stream=StreamId("main"), dst_stream=StreamId("aux_comm"),
        src_control_deps=(bar_id,), explain=explain,
    )
    assert handoff.record_node.logical_inputs == ()
    assert handoff.record_node.logical_outputs == ()
    assert handoff.wait_node.logical_inputs == ()
    assert handoff.wait_node.logical_outputs == ()
    assert bar_node.logical_inputs == ()
    assert bar_node.logical_outputs == ()

    boundary_nodes = (handle.begin_node.value, fill_node, commit_node, bar_node, handoff.record_node, handoff.wait_node)
    verify_step_boundary_ownership(boundary_nodes)

    compiled_ref = compile_logical_step(step)
    graph = LogicalModelGraph(
        model_id="qwen3-32b", checkpoint_quant=compiled_ref.environment.checkpoint_quant,
        parallel=ParallelTopology(1, 1, 1, 1, False),
        phase="decode", role="colocated", batch_size=2, prompt_tokens=1, context_tokens=128,
        speculative=SpeculativeContract("none", 0, 1.0), nodes_by_rank=((0, boundary_nodes),),
    )
    receipt = verify_state_and_event_invariants(graph)
    assert receipt.state_handles_verified == 1
    assert receipt.state_aliases_verified == 1
    assert receipt.transactions_committed == 1
    assert receipt.cross_stream_event_pairs == 1

    # 3. Anti-duplication guards: forbid MemSet / PadV3 / ConstantPadNd in frontend
    for forbidden in ("MemSet", "PadV3", "ConstantPadNd"):
        with pytest.raises(ModelingError, match="forbidden_frontend_abi_companion"):
            emit_explicit_buffer_fill(rctx, name=forbidden, target_shape=(4, 16), dtype=DTypeCode.BF16)
    bad_companion = LogicalOpNode(
        op_id="bad_pad", semantic_kind="fill", layer_idx=-1, role="decode",
        logical_inputs=(), logical_outputs=(TensorSpec("out", (4,), DTypeCode.BF16, 8),),
        data_deps=(), control_deps=(), quant_role="fill",
        execution=OpExecutionContract(lowering=OpLoweringContract(native_kind=Slot.of(SymbolName("PadV3")))),
    )
    with pytest.raises(ModelingError, match="step_boundary_duplicated_abi_companion"):
        verify_step_boundary_ownership((bad_companion,))

    with pytest.raises(ModelingError, match="step_boundary_handoff_requires_distinct_streams"):
        emit_cross_stream_handoff(
            rctx, event_id=EventId("bad_same"), src_stream=StreamId("main"), dst_stream=StreamId("main"),
        )


def test_driver_phases_dp_pp_iteration_repeat_and_layer_group_folding() -> None:
    """Driver assembles prefill/decode/denoise, DP/PP, IterationPlan, repeat, and layer folding."""
    reg = resolve_capsule_registry()
    assert isinstance(reg.norm_residual_available, bool)
    assert isinstance(reg.spmd_available, bool)
    assert isinstance(reg.diffusion_available, bool)

    # 1. Layer-group folding: homogeneous Qwen3 collapses to 1 group; hybrid dense+MoE collapses to 2 groups
    scen_dp = sim.resolve_scenario(_qwen_spec(graph_capture="eager", layers=4, tp=2, dp=2))
    folding_qwen = plan_layer_group_folding(scen_dp.model_spec, scen_dp.parallel.pp_layer_partition)
    assert folding_qwen.total_layers == 4
    assert folding_qwen.unique_group_count == 1
    assert folding_qwen.groups[0].repeat_count == 4

    dsv_spec = sim.SimulationSpec(
        model="deepseek-v3.2",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=16),
        parallel=sim.ParallelSpec(tp=8, dp=2, ep=16),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(kv_cache_dtype="bf16", fused_mc2=2, mlapo=True),
        workload=sim.WorkloadSpec(block_size=256, max_model_len=32768, max_num_seqs=128),
        expert=sim.ExpertOverrides(layers=5),
        admission_tier="counterfactual_hypothesis",
    )
    dsv_scen = sim.resolve_scenario(dsv_spec)
    folding_dsv = plan_layer_group_folding(dsv_scen.model_spec, dsv_scen.parallel.pp_layer_partition)
    assert folding_dsv.total_layers == 5
    assert folding_dsv.unique_group_count == 2

    # 2. Multi-replica DP + IterationPlan assembly + full compile
    dec_step = sim.resolve_step(scen_dp, sim.DecodeRequest(bs=4, ctx=256))
    plans = {
        0: IterationPlan(
            requests=(
                RequestView.create("iter_r0_0", q_len=1, context=256, samples=True, phase="decode"),
                RequestView.create("iter_r0_1", q_len=1, context=512, samples=True, phase="decode"),
            ),
            iteration=3,
        ),
        1: IterationPlan(
            requests=(
                RequestView.create("iter_r1_0", q_len=1, context=128, samples=True, phase="decode"),
                RequestView.create("iter_r1_1", q_len=1, context=384, samples=True, phase="decode"),
            ),
            iteration=3,
        ),
    }
    iter_built = build_iteration_graph(dec_step, plans)
    assert len(iter_built.nodes_by_rank) == 2
    assert iter_built.layer_group_schedule.unique_group_count == 1
    iter_compiled = compile_iteration_step(dec_step, plans)
    assert len(iter_compiled.physical_plan.kernels_by_rank) == 2

    # 3. Prefill + Denoise phases + Multi-step repeat caching
    pre_step = sim.resolve_step(scen_dp, sim.PrefillRequest(bs=2, prompt_len=256))
    den_step = sim.resolve_step(scen_dp, sim.DenoiseRequest(bs=1, latent_tokens=128, cfg_scale_factor=2))
    den_built = build_logical_graph(den_step)
    assert any(n.role == "denoise" for _, ns in den_built.nodes_by_rank for n in ns)
    assert all(n.semantic_kind != "cache_store" for _, ns in den_built.nodes_by_rank for n in ns)

    repeat_plan = assemble_multi_step_repeat(
        (pre_step, dec_step, dec_step),
        repeat_counts=(1, 4, 8),
    )
    assert repeat_plan.total_effective_steps == 13
    assert repeat_plan.unique_built_steps == 2
    assert repeat_plan.entries[1].build_result is repeat_plan.entries[2].build_result

    # 4. Pipeline-parallel PP=2 stage transition emits pp_p2p handoff
    scen_pp = sim.resolve_scenario(_qwen_spec(graph_capture="eager", layers=4, tp=2, pp=2))
    pp_step = sim.resolve_step(scen_pp, sim.DecodeRequest(bs=2, ctx=128))
    pp_built = build_logical_graph(pp_step)
    pp_nodes = tuple(n for _, ns in pp_built.nodes_by_rank for n in ns)
    assert any(n.semantic_kind == "pp_p2p" for n in pp_nodes)


def test_post_lowering_capture_audit_and_detached_causal_explain() -> None:
    """Post-lowering capture audit verifies full/piecewise/eager segments & detached explain purity."""
    scen_eager = sim.resolve_scenario(_qwen_spec(graph_capture="eager", layers=4, tp=2))
    scen_full = sim.resolve_scenario(_qwen_spec(graph_capture="full_decode_only", layers=4, tp=2))
    scen_pw = sim.resolve_scenario(_qwen_spec(graph_capture="piecewise", layers=4, tp=2))

    step_eager = sim.resolve_step(scen_eager, sim.DecodeRequest(bs=4, ctx=256))
    step_full_dec = sim.resolve_step(scen_full, sim.DecodeRequest(bs=4, ctx=256))
    step_full_pre = sim.resolve_step(scen_full, sim.PrefillRequest(bs=1, prompt_len=256))
    step_pw_dec = sim.resolve_step(scen_pw, sim.DecodeRequest(bs=4, ctx=256))

    c_eager = compile_logical_step(step_eager)
    c_full_dec = compile_logical_step(step_full_dec)
    c_full_pre = compile_logical_step(step_full_pre)
    c_pw_dec = compile_logical_step(step_pw_dec)

    # Builder declares unverified intent only; verification is strictly post-lowering
    assert c_full_dec.build_result.capture_intent.verification_state == "unverified_frontend_intent"
    assert c_eager.capture_audit.present is True
    assert c_full_dec.capture_audit.present is True
    assert c_full_pre.capture_audit.present is True
    assert c_pw_dec.capture_audit.present is True

    a_eager = c_eager.capture_audit.value
    a_full_dec = c_full_dec.capture_audit.value
    a_full_pre = c_full_pre.capture_audit.value
    a_pw_dec = c_pw_dec.capture_audit.value

    assert a_eager.effective_scope == "none"
    assert a_eager.captured_segment_count == 0
    assert a_eager.captured_kernel_count == 0
    assert a_eager.eager_kernel_count == a_eager.total_kernel_count
    assert c_eager.physical_plan.capture_segments == ()

    assert a_full_pre.effective_scope == "none"
    assert a_full_pre.captured_segment_count == 0
    assert a_full_pre.captured_kernel_count == 0

    assert a_full_dec.effective_scope == "full"
    assert a_full_dec.captured_segment_count >= 1
    assert a_full_dec.captured_kernel_count > 0
    assert a_full_dec.eager_kernel_count >= 1
    assert len(c_full_dec.physical_plan.capture_segments) == a_full_dec.captured_kernel_count

    assert a_pw_dec.effective_scope == "piecewise"
    assert a_pw_dec.captured_segment_count > a_full_dec.captured_segment_count
    assert a_pw_dec.captured_kernel_count > 0
    assert a_pw_dec.eager_kernel_count > a_full_dec.eager_kernel_count

    # Real Engine replay succeeds on audited full-capture physical plan
    evaluated = evaluate_compiled_step(c_full_dec)
    assert evaluated.span_ns > 0

    # Detached 4-stage CompiledExplainTrace & L6 CausalExplainMap preserve EMPTY_PROVENANCE
    ctrace = c_full_dec.compiled_explain_trace
    fwd_cap = ctrace.forward_from_spec("opt.graph_capture")
    assert any(n.node_id == "policy:capture_audit" for n in fwd_cap["policy_decision"])
    assert len(fwd_cap["physical_kernel"]) == a_full_dec.captured_kernel_count
    first_kernel = fwd_cap["physical_kernel"][0]
    assert len(ctrace.logical_ops_for_kernel(first_kernel.node_id)) >= 1

    all_logical = tuple(n for _, ns in c_full_dec.verified_program.graph.nodes_by_rank for n in ns)
    assert all(n.provenance == EMPTY_PROVENANCE for n in all_logical)
    plan_sha = canonical_sha256(c_full_dec.physical_plan)

    agent_compiled = sim.compile_step(step_full_dec)
    assert agent_compiled.explain_map is not None
    assert len(agent_compiled.explain_map.forward_from_spec("opt.graph_capture").physical_kernels) > 0
    assert canonical_sha256(c_full_dec.physical_plan) == plan_sha


def test_glm52_lmh2_mtp1_logits_vocab_and_tp_gather_abi_clean() -> None:
    """GLM-5.2 LMH2 (tp=2, dp=2, lmhead_tp=2) with MTP1 + capture bucket preserves (8, 77440) -> (8, 154880)."""
    from mindie_agent.sim.prediction.values.typed import produced_values_logical

    spec = sim.SimulationSpec(
        model="glm-5.2",
        hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=4),
        parallel=sim.ParallelSpec(
            tp=2, dp=2, ep=4, shared_expert_dp=True,
            scoped_tp=(("embedding_tensor_parallel_size", 2), ("lmhead_tensor_parallel_size", 2)),
        ),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(
            quant="w4a8c8", kv_cache_dtype="int8",
            graph_capture="full_decode_only", cudagraph_capture_sizes=(1, 2, 8, 32),
            flashcomm1=True, fused_mc2=0, mlapo=True, multistream_shared_expert=True,
            force_eplb=True, npugraph_ex=True, enable_super_kernel=True,
        ),
        speculation=sim.SpeculationSpec(method="deepseek_mtp", proposal_tokens=1),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=32768, max_num_seqs=64),
        expert=sim.ExpertOverrides(layers=4),
        admission_tier="structural_probe",
    )
    scen = sim.resolve_scenario(spec)

    # Decode bs=4 with MTP1 (verify_width=2 -> logit_rows=8) inside bucket=8 (active_rows=4, physical_rows=8):
    # logits_vocab_gather must keep logical_shape=[8, 77440] so logits_gather gathers (8, 77440) -> (8, 154880).
    dec_step = sim.resolve_step(scen, sim.DecodeRequest(bs=4, ctx=4096))
    dec_compiled = compile_logical_step(dec_step)
    dec_compiled.physical_plan.validate_executable_abis()
    r0_nodes = {n.op_id: n for n in dec_compiled.verified_program.graph.nodes_by_rank[0][1]}
    assert "logits_vocab_gather" in r0_nodes and "logits_gather" in r0_nodes
    vg_val = produced_values_logical(r0_nodes["logits_vocab_gather"])[0]
    lg_val = produced_values_logical(r0_nodes["logits_gather"])[0]
    assert vg_val.logical_shape == (8, 77440)
    assert lg_val.logical_shape == (8, 154880)

    # Prefill with fg=2 must materialize select_hidden before logits_hidden_gather so ABI shapes match.
    pre_step = sim.resolve_step(scen, sim.PrefillRequest(bs=2, prompt_len=256))
    pre_compiled = compile_logical_step(pre_step)
    pre_compiled.physical_plan.validate_executable_abis()
    pre_ids = {n.op_id for n in pre_compiled.verified_program.graph.nodes_by_rank[0][1]}
    assert "select_hidden" in pre_ids
    assert "logits_hidden_gather" in pre_ids
    assert "logits_vocab_gather" in pre_ids


def test_local_tp_lmhead_alltoall_gating_and_capture_layout_invariance() -> None:
    """Genuine LOCALTP4 emits logits_vocab_gather alltoall cleanly; standard DP2/TP2 emits zero vocab alltoall."""
    local_tp4_spec = sim.SimulationSpec(
        model="glm-5.3-flash",
        hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=4),
        parallel=sim.ParallelSpec(
            tp=1, dp=4, ep=4, shared_expert_dp=True,
            scoped_tp=(("embedding_tensor_parallel_size", 4), ("lmhead_tensor_parallel_size", 4)),
        ),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="w8a8", graph_capture="full_decode_only", force_eplb=True),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=64),
        expert=sim.ExpertOverrides(layers=4),
        admission_tier="structural_probe",
    )
    ltp_compiled = compile_logical_step(sim.resolve_step(sim.resolve_scenario(local_tp4_spec), sim.DecodeRequest(bs=2, ctx=1024)))
    ltp_compiled.physical_plan.validate_executable_abis()
    ltp_nodes = {n.op_id: n for n in ltp_compiled.verified_program.graph.nodes_by_rank[0][1]}
    assert "logits_vocab_gather" in ltp_nodes
    assert ltp_nodes["logits_vocab_gather"].ports.output_layout.present
    assert "logits_gather" not in ltp_nodes

    plain_tp2_spec = sim.SimulationSpec(
        model="glm-5.2",
        hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=4),
        parallel=sim.ParallelSpec(tp=2, dp=2, ep=4, shared_expert_dp=True),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="w8a8", graph_capture="full_decode_only", flashcomm1=True, force_eplb=True),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=64),
        expert=sim.ExpertOverrides(layers=4),
        admission_tier="structural_probe",
    )
    plain_compiled = compile_logical_step(sim.resolve_step(sim.resolve_scenario(plain_tp2_spec), sim.DecodeRequest(bs=2, ctx=1024)))
    plain_compiled.physical_plan.validate_executable_abis()
    plain_ids = {n.op_id for n in plain_compiled.verified_program.graph.nodes_by_rank[0][1]}
    assert "logits_gather" in plain_ids
    assert "logits_vocab_gather" not in plain_ids
