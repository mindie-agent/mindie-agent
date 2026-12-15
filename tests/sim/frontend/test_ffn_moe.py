# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock end-to-end tests for L5 Dense FFN, Routed MoE, MC2, MSO, and EPLB capsule.

Covers every orthogonal mechanism in ``ffn_moe.py`` and ``ffn_moe_comm.py``
through independent ``ir/conservation.py`` admission, real ``hub/spine`` ABI
lowering, and real ``prediction/runtime/Engine`` execution (ZH006/ZH009).
"""
from __future__ import annotations

from dataclasses import replace

import mindie_agent.sim as sim
import pytest
from mindie_agent.sim.agent.api import CompiledStep, StepPrediction
from mindie_agent.sim.frontend.common import (
    ExplainAccumulator,
    LayerBuildContext,
    ReplicaBuildContext,
    build_capture_declaration,
    build_step_capture_intent,
)
from mindie_agent.sim.frontend.ffn_moe import build_ffn_layer
from mindie_agent.sim.frontend.ffn_moe_comm import (
    resolve_eplb_slot_geometry,
    resolve_moe_transport_decision,
)
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.resolve.runtime_bridge import bridge_step_to_runtime


def _logical_nodes(compiled: CompiledStep) -> tuple[LogicalOpNode, ...]:
    assert compiled.verified_program is not None
    return tuple(node for _, rank_nodes in compiled.verified_program.graph.nodes_by_rank for node in rank_nodes)


def _physical_kernels(compiled: CompiledStep) -> tuple[PhysicalKernelOp, ...]:
    assert compiled.physical_plan is not None
    return tuple(k for _, ks in compiled.physical_plan.kernels_by_rank for k in ks)


def _compile_and_predict(
    spec: sim.SimulationSpec,
    request: sim.DecodeRequest | sim.PrefillRequest | sim.VerifyRequest,
) -> tuple[CompiledStep, StepPrediction]:
    scenario = sim.resolve_scenario(spec, enforce_production_admission=False)
    step = sim.resolve_step(scenario, request)
    compiled = sim.compile_step(step)
    pred = sim.predict(compiled)
    assert compiled.verified_program is not None
    assert compiled.physical_plan is not None
    assert pred.span_ns > 0
    assert pred.realized_execution_sha256 == compiled.realized_execution_sha256
    return compiled, pred


@pytest.mark.parametrize(
    ("sku", "pin", "quant", "expect_quant_node", "expect_mm_sym"),
    [
        ("Ascend910_9362", "rc1", "bf16", False, "aclnnMatmul"),
        ("Ascend910_9362", "rc1", "fp16", False, "aclnnMatmul"),
        ("Ascend910_9362", "rc1", "w8a8", True, "aclnnQuantMatmulV5"),
        ("Ascend910_9362", "rc1", "w4a8", True, "aclnnQuantMatmulV5"),
        ("Ascend950DT_9582", "nightly", "mxfp4", True, "aclnnQuantMatmulV5"),
        ("Ascend950DT_9582", "nightly", "fp8", True, "aclnnQuantMatmulV5"),
    ],
)
def test_dense_ffn_quantization_paths_a3_and_a5(
    sku: str,
    pin: str,
    quant: str,
    expect_quant_node: bool,
    expect_mm_sym: str,
) -> None:
    """Dense SwiGLU MLP across BF16/FP16/W8A8/W4A8/MXFP4/FP8 on A3 and A5."""
    spec = sim.SimulationSpec(
        model="qwen3-32b",
        hardware=sim.HardwareTarget(sku=sku, num_devices=2),
        parallel=sim.ParallelSpec(tp=2),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin=pin),
        opt=sim.OptimizationSpec(quant=quant, graph_capture="eager"),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="counterfactual_hypothesis",
    )
    compiled, pred = _compile_and_predict(spec, sim.DecodeRequest(bs=4, ctx=256))
    nodes = _logical_nodes(compiled)
    kernels = _physical_kernels(compiled)
    assert pred.span_ns > 0

    ffn_gate_up = [n for n in nodes if n.op_id.endswith(".gate_up")]
    ffn_down = [n for n in nodes if n.op_id.endswith(".down")]
    assert len(ffn_gate_up) == 2
    assert len(ffn_down) == 2
    assert all(n.execution.moe.ffn_category.text_or("") == "dense_mlp" for n in ffn_gate_up)
    assert any(n.op_id.endswith(".ffn_allreduce") for n in nodes)

    has_ffn_quant = any(
        n.op_id.endswith(".gate_up_quant")
        or (n.op_id.endswith(".norm2") and n.semantic_kind == "add_rmsnorm_quant")
        for n in nodes
    )
    assert has_ffn_quant is expect_quant_node

    ffn_kernel_syms = {
        k.abi_binding.aclnn_symbol
        for k in kernels
        if k.occurrence_key[3].endswith(".gate_up") or k.occurrence_key[3].endswith(".down")
    }
    assert expect_mm_sym in ffn_kernel_syms
    assert any(k.abi_binding.aclnn_symbol == "aclnnSwiGlu" for k in kernels)


def test_dense_ffn_clipped_swiglu_real_engine() -> None:
    """Dense & MoE Clipped SwiGLU (swigluoai / swiglu_limit > 0) binds aclnnClippedSwiglu."""
    spec = sim.SimulationSpec(
        model="minimax-m3",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=2),
        parallel=sim.ParallelSpec(tp=2, ep=1),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager"),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="counterfactual_hypothesis",
    )
    compiled, pred = _compile_and_predict(spec, sim.DecodeRequest(bs=4, ctx=256))
    assert pred.span_ns > 0
    kernels = _physical_kernels(compiled)
    syms = {k.abi_binding.aclnn_symbol for k in kernels}
    assert {"aclnnClamp", "aclnnSigmoid", "aclnnMuls", "aclnnAdds"} <= syms


def test_dense_ffn_geglu_merged_and_split_gate_up() -> None:
    """Merged GeGLU (aclnnGeGlu) and split dense_gate + dense_up (GeGLU & SwiGLU)."""
    spec = sim.SimulationSpec(
        model="qwen3-32b",
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=2),
        parallel=sim.ParallelSpec(tp=2),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager"),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
        expert=sim.ExpertOverrides(layers=1),
        admission_tier="counterfactual_hypothesis",
    )
    scenario = sim.resolve_scenario(spec, enforce_production_admission=False)
    step = sim.resolve_step(scenario, sim.DecodeRequest(bs=4, ctx=256))
    bridge = bridge_step_to_runtime(step)
    model = bridge.case.model
    base_plan = model.layer_plans[0]
    views = bridge.request_views[0]
    cap_intent = build_step_capture_intent(step)
    rctx = ReplicaBuildContext(
        scenario=scenario,
        step=step,
        bundle=bridge,
        model=model,
        replica=0,
        stage=0,
        role="decode",
        views=views,
        request_ids=tuple(v.request_id for v in views),
        active_tokens=4,
        padded_tokens=4,
        logit_rows=4,
        q_lens=(1, 1, 1, 1),
        context_lens=(256, 256, 256, 256),
        seq_lens=(257, 257, 257, 257),
        sequence_pairs=(),
        act_dtype=DTypeCode.BF16,
        kv_dtype=DTypeCode.BF16,
        index_dtype=DTypeCode.BF16,
        block_size=128,
        kernel_block_size=128,
        kv_pool_num_blocks=64,
        capture_intent=cap_intent,
        capture_decl=build_capture_declaration(step, 4, 0),
    )

    def _run_layer(plan_override: object, *, split: bool) -> tuple[LogicalOpNode, ...]:
        seed = LogicalGraphBuilder(prefix="s0.l0", layer_idx=0, role="decode", stage=0, requests=rctx.request_ids)
        hidden = seed.input("h", (4, model.hidden_size), DTypeCode.BF16, producer=NodeId("s0.l0.o_proj"), port=PortName("out"))
        residual = seed.input("r", (4, model.hidden_size), DTypeCode.BF16, producer=NodeId("s0.l0.norm1"), port=PortName("residual"))
        assert isinstance(plan_override, type(base_plan))
        ctx = LayerBuildContext(replica_ctx=rctx, layer_idx=0, plan=plan_override, stage=0, prefix="s0.l0")
        nodes, _ = build_ffn_layer(ctx, hidden, residual, ExplainAccumulator(), split_dense_gate_up=split)
        return nodes

    geglu_plan = replace(base_plan, ffn_activation="geglu")
    merged_geglu = _run_layer(geglu_plan, split=False)
    geglu_ops = [n for n in merged_geglu if n.semantic_kind == "geglu"]
    assert len(geglu_ops) == 1
    assert tuple(o.name for o in geglu_ops[0].logical_outputs) == ("out", "out_gelu")
    assert any(n.op_id == "s0.l0.gate_up" for n in merged_geglu)

    split_geglu = _run_layer(replace(base_plan, ffn_activation="gelu_tanh"), split=True)
    split_ids = {n.op_id for n in split_geglu}
    assert "s0.l0.dense_gate" in split_ids
    assert "s0.l0.dense_up" in split_ids
    assert "s0.l0.ffn_act_gelu" in split_ids
    assert "s0.l0.ffn_act" in split_ids
    assert "s0.l0.gate_up" not in split_ids

    split_swiglu = _run_layer(base_plan, split=True)
    assert any(n.op_id == "s0.l0.dense_gate" for n in split_swiglu)
    assert any(n.op_id == "s0.l0.dense_up" for n in split_swiglu)
    assert any(n.op_id == "s0.l0.ffn_act" and n.semantic_kind == "mul" for n in split_swiglu)

    # MXFP8 dense quantization contract emission (A5 DynamicMxQuant + E8M0 scale + QuantMatmulV5)
    spec_mx8 = sim.SimulationSpec(
        model="qwen3-32b",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=2),
        parallel=sim.ParallelSpec(tp=2),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="mxfp8", graph_capture="eager"),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
        expert=sim.ExpertOverrides(layers=1),
        admission_tier="counterfactual_hypothesis",
    )
    sc_mx8 = sim.resolve_scenario(spec_mx8, enforce_production_admission=False)
    st_mx8 = sim.resolve_step(sc_mx8, sim.DecodeRequest(bs=4, ctx=256))
    b_mx8 = bridge_step_to_runtime(st_mx8)
    rctx_mx8 = ReplicaBuildContext(
        scenario=sc_mx8, step=st_mx8, bundle=b_mx8, model=b_mx8.case.model, replica=0, stage=0,
        role="decode", views=b_mx8.request_views[0], request_ids=tuple(v.request_id for v in b_mx8.request_views[0]),
        active_tokens=4, padded_tokens=4, logit_rows=4, q_lens=(1, 1, 1, 1),
        context_lens=(256, 256, 256, 256), seq_lens=(257, 257, 257, 257), sequence_pairs=(),
        act_dtype=DTypeCode.BF16, kv_dtype=DTypeCode.BF16, index_dtype=DTypeCode.BF16,
        block_size=128, kernel_block_size=128, kv_pool_num_blocks=64,
        capture_intent=build_step_capture_intent(st_mx8), capture_decl=build_capture_declaration(st_mx8, 4, 0),
    )
    seed_mx8 = LogicalGraphBuilder(prefix="s0.l0", layer_idx=0, role="decode", stage=0, requests=rctx_mx8.request_ids)
    h_mx8 = seed_mx8.input("h", (4, b_mx8.case.model.hidden_size), DTypeCode.BF16, producer=NodeId("s0.l0.o_proj"), port=PortName("out"))
    r_mx8 = seed_mx8.input("r", (4, b_mx8.case.model.hidden_size), DTypeCode.BF16, producer=NodeId("s0.l0.norm1"), port=PortName("residual"))
    ctx_mx8 = LayerBuildContext(replica_ctx=rctx_mx8, layer_idx=0, plan=b_mx8.case.model.layer_plans[0], stage=0, prefix="s0.l0")
    mx8_nodes, _ = build_ffn_layer(ctx_mx8, h_mx8, r_mx8, ExplainAccumulator())
    mx8_q = next(n for n in mx8_nodes if n.op_id == "s0.l0.gate_up_quant")
    mx8_mm = next(n for n in mx8_nodes if n.op_id == "s0.l0.gate_up")
    assert mx8_q.logical_attrs.native_kind.value.value == "DynamicMxQuant"
    assert mx8_mm.quant.weight_dtype.value == DTypeCode.FP8_E4M3
    assert mx8_mm.quant.weight_scale_format.value == DTypeCode.FP8_E8M0
    assert mx8_mm.quant.linear_method.value == "mx_fp8"


def test_routed_moe_routing_variants_and_local_ep1() -> None:
    """Softmax local EP=1 routing (MoeInitRoutingV3 + MoeTokenUnpermute) and DeepSeek noaux_tc group routing."""
    softmax_spec = sim.SimulationSpec(
        model="qwen3-30b-a3b",
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=2),
        parallel=sim.ParallelSpec(tp=2, ep=1),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager"),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="counterfactual_hypothesis",
    )
    compiled_sm, _ = _compile_and_predict(softmax_spec, sim.DecodeRequest(bs=4, ctx=256))
    sm_nodes = _logical_nodes(compiled_sm)
    sm_kernels = _physical_kernels(compiled_sm)
    gating_sm = [n for n in sm_nodes if n.op_id.endswith(".moe_gating_topk")]
    assert len(gating_sm) == 2
    assert gating_sm[0].execution.kernels.value.routing.value.norm_type == "softmax"
    assert gating_sm[0].execution.kernels.value.routing.value.has_correction_bias is False
    assert any(k.abi_binding.aclnn_symbol == "aclnnMoeInitRoutingV3" for k in sm_kernels)
    assert any(k.abi_binding.aclnn_symbol == "aclnnMoeTokenUnpermute" for k in sm_kernels)
    assert any(k.abi_binding.aclnn_symbol == "aclnnGroupedMatmulV4" for k in sm_kernels)

    noaux_spec = sim.SimulationSpec(
        model="deepseek-v3",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(dp=4, tp=1, ep=4),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager", fused_mc2=0),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
        expert=sim.ExpertOverrides(layers=4),
        admission_tier="counterfactual_hypothesis",
    )
    compiled_ds, _ = _compile_and_predict(noaux_spec, sim.DecodeRequest(bs=4, ctx=256))
    ds_nodes = _logical_nodes(compiled_ds)
    gating_ds = [n for n in ds_nodes if n.op_id.endswith(".moe_gating_topk")]
    assert len(gating_ds) >= 1
    rt_spec = gating_ds[0].execution.kernels.value.routing.value
    assert rt_spec.norm_type == "noaux_tc"
    assert rt_spec.has_correction_bias is True
    assert rt_spec.group_count == 8
    assert rt_spec.group_topk == 4


@pytest.mark.parametrize(
    ("comm_mode", "expect_disp_sym", "expect_comb_sym"),
    [
        ("allgather", "HcclAllGather", "HcclReduceScatter"),
        ("alltoall", "HcclAlltoAll", "HcclAlltoAll"),
        ("alltoallv", "HcclAlltoAllV", "HcclAlltoAllV"),
    ],
)
def test_moe_comm_allgather_alltoall_alltoallv(
    comm_mode: str,
    expect_disp_sym: str,
    expect_comb_sym: str,
) -> None:
    """EP communication modes: AllGather+ReduceScatter, AllToAll, and AllToAllV through real Engine."""
    spec = sim.SimulationSpec(
        model="qwen3-30b-a3b",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(dp=4, tp=1, ep=4),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(
            quant="bf16",
            graph_capture="eager",
            fused_mc2=0,
            moe_comm_mode=comm_mode,  # type: ignore[arg-type]
        ),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="counterfactual_hypothesis",
    )
    compiled, _ = _compile_and_predict(spec, sim.DecodeRequest(bs=4, ctx=256))
    kernels = _physical_kernels(compiled)
    syms = {k.abi_binding.aclnn_symbol for k in kernels}
    assert expect_disp_sym in syms
    assert expect_comb_sym in syms
    assert "aclnnGroupedMatmulV4" in syms
    if comm_mode == "allgather":
        assert "aclnnMoeInitRoutingV3" in syms
        assert "aclnnMoeTokenUnpermute" in syms


def test_moe_mc2_levels_1_2_3_arch_policy_and_downgrade_dedup() -> None:
    """MC2 level 1 (A3 V2 vs A5 V3), level 2/3 downgrade SHA dedup, and true level 3 shared fusion."""
    # Level 1 staged MC2 on A3 -> MoeDistributeDispatchV2 / CombineV2
    spec_a3 = sim.SimulationSpec(
        model="qwen3-30b-a3b",
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(dp=4, tp=1, ep=4),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager", fused_mc2=1),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="counterfactual_hypothesis",
    )
    c_a3, _ = _compile_and_predict(spec_a3, sim.DecodeRequest(bs=4, ctx=256))
    a3_syms = {k.abi_binding.aclnn_symbol for k in _physical_kernels(c_a3)}
    assert "aclnnMoeDistributeDispatchV2" in a3_syms
    assert "aclnnMoeDistributeCombineV2" in a3_syms

    # Level 1 staged MC2 on A5 -> MoeDistributeDispatchV3 / CombineV3
    spec_a5 = sim.SimulationSpec(
        model="qwen3-30b-a3b",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(dp=4, tp=1, ep=4),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager", fused_mc2=1),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="counterfactual_hypothesis",
    )
    c_a5, _ = _compile_and_predict(spec_a5, sim.DecodeRequest(bs=4, ctx=256))
    a5_syms = {k.abi_binding.aclnn_symbol for k in _physical_kernels(c_a5)}
    assert "aclnnMoeDistributeDispatchV3" in a5_syms
    assert "aclnnMoeDistributeCombineV3" in a5_syms

    # Level 3 -> 2 downgrade on gated shared expert MUST produce identical realized_execution_sha256
    base_gated = dict(
        model="qwen3.5-35b-a3b",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, ep=4),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="counterfactual_hypothesis",
    )
    spec_mc2_2 = sim.SimulationSpec(**base_gated, opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager", fused_mc2=2))  # type: ignore[arg-type]
    spec_mc2_3 = sim.SimulationSpec(**base_gated, opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager", fused_mc2=3))  # type: ignore[arg-type]
    c_mc2_2, p_mc2_2 = _compile_and_predict(spec_mc2_2, sim.DecodeRequest(bs=4, ctx=256))
    c_mc2_3, p_mc2_3 = _compile_and_predict(spec_mc2_3, sim.DecodeRequest(bs=4, ctx=256))
    assert spec_mc2_2.spec_digest != spec_mc2_3.spec_digest
    assert c_mc2_2.realized_execution_sha256 == c_mc2_3.realized_execution_sha256
    assert p_mc2_2.span_ns == p_mc2_3.span_ns
    assert any(k.abi_binding.aclnn_symbol == "aclnnMegaMoe" for k in _physical_kernels(c_mc2_2))

    # True Level 3 fused shared expert on A5 MXFP4 with ungated shared expert (DeepSeek-V3)
    spec_lvl3 = sim.SimulationSpec(
        model="deepseek-v3",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(dp=4, tp=1, ep=4),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="mxfp4", graph_capture="eager", fused_mc2=3),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
        expert=sim.ExpertOverrides(layers=4),
        admission_tier="counterfactual_hypothesis",
    )
    c_lvl3, _ = _compile_and_predict(spec_lvl3, sim.DecodeRequest(bs=4, ctx=256))
    lvl3_nodes = _logical_nodes(c_lvl3)
    mega_nodes = [n for n in lvl3_nodes if n.semantic_kind == "megamoe"]
    assert len(mega_nodes) >= 1
    assert all(n.logical_attrs.enable_fused_mc2.value == 3 for n in mega_nodes)
    assert all(n.logical_attrs.shared_experts_per_rank.value == 1 for n in mega_nodes)
    # Shared expert is fused inside MegaMoE on MoE layer -> zero separate shared_gate_up nodes
    assert not any(n.op_id.endswith(".shared_gate_up") for n in lvl3_nodes)
    assert any(k.abi_binding.aclnn_symbol == "aclnnMegaMoe" for k in _physical_kernels(c_lvl3))


def test_moe_prefill_mc2_phase_gating() -> None:
    """prefill_mc2=False falls back to non-MC2 EP transport during prefill; prefill_mc2=True activates MC2."""
    common_args = dict(
        model="qwen3-30b-a3b",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(dp=4, tp=1, ep=4),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="counterfactual_hypothesis",
    )
    spec_off = sim.SimulationSpec(
        **common_args,  # type: ignore[arg-type]
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager", fused_mc2=2, prefill_mc2=False),
    )
    spec_on = sim.SimulationSpec(
        **common_args,  # type: ignore[arg-type]
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager", fused_mc2=2, prefill_mc2=True),
    )
    c_off, _ = _compile_and_predict(spec_off, sim.PrefillRequest(bs=4, prompt_len=64))
    c_on, _ = _compile_and_predict(spec_on, sim.PrefillRequest(bs=4, prompt_len=64))

    off_syms = {k.abi_binding.aclnn_symbol for k in _physical_kernels(c_off)}
    on_syms = {k.abi_binding.aclnn_symbol for k in _physical_kernels(c_on)}
    assert "HcclAlltoAll" in off_syms
    assert "aclnnMegaMoe" not in off_syms
    assert "aclnnMegaMoe" in on_syms
    assert c_off.realized_execution_sha256 != c_on.realized_execution_sha256


@pytest.mark.parametrize(
    ("sku", "pin", "quant"),
    [
        ("Ascend910_9362", "rc1", "w8a8"),
        ("Ascend910_9362", "rc1", "w4a8"),
        ("Ascend950DT_9582", "nightly", "mxfp4"),
        ("Ascend950DT_9582", "nightly", "fp8"),
    ],
)
def test_moe_quantized_grouped_matmul_paths(sku: str, pin: str, quant: str) -> None:
    """Quantized routed MoE GroupedMatmul (W8A8/W4A8 on A3; MXFP4/FP8 on A5) through real Engine."""
    spec = sim.SimulationSpec(
        model="qwen3-30b-a3b",
        hardware=sim.HardwareTarget(sku=sku, num_devices=4),
        parallel=sim.ParallelSpec(dp=4, tp=1, ep=4),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin=pin),
        opt=sim.OptimizationSpec(quant=quant, graph_capture="eager", fused_mc2=1),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="counterfactual_hypothesis",
    )
    compiled, _ = _compile_and_predict(spec, sim.DecodeRequest(bs=4, ctx=256))
    nodes = _logical_nodes(compiled)
    kernels = _physical_kernels(compiled)
    # Staged MC2 dispatches INT8/MXFP8 directly for w8a8/w4a8/mxfp4; fp8 (non-MX) emits expert_up_quant.
    if quant == "fp8":
        assert any(n.op_id.endswith(".expert_up_quant") for n in nodes)
    else:
        assert any(n.op_id.endswith(".dispatch") and n.quant.dispatch_quant_mode.text_or("none") != "none" for n in nodes)
    assert any(n.op_id.endswith(".expert_down_quant") for n in nodes)
    assert any(k.abi_binding.aclnn_symbol == "aclnnGroupedMatmulV4" for k in kernels)


def test_shared_expert_mso_dual_stream_events_and_shared_expert_dp() -> None:
    """MSO dual-stream record/wait pairing passes conservation; shared_expert_dp toggles TP sharding & AllReduce."""
    base_kw = dict(
        model="qwen3.5-35b-a3b",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager", fused_mc2=0, multistream_shared_expert=True),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="counterfactual_hypothesis",
    )
    spec_tp_shared = sim.SimulationSpec(**base_kw, parallel=sim.ParallelSpec(tp=4, ep=4, shared_expert_dp=False))  # type: ignore[arg-type]
    spec_dp_shared = sim.SimulationSpec(**base_kw, parallel=sim.ParallelSpec(tp=4, ep=4, shared_expert_dp=True))  # type: ignore[arg-type]

    c_tp, _ = _compile_and_predict(spec_tp_shared, sim.DecodeRequest(bs=4, ctx=256))
    c_dp, _ = _compile_and_predict(spec_dp_shared, sim.DecodeRequest(bs=4, ctx=256))

    tp_nodes = _logical_nodes(c_tp)
    dp_nodes = _logical_nodes(c_dp)

    # Strict MSO canonical dual-stream lowering: stream 0 (main) + stream 1 (compute_shared_expert) with event links
    assert c_tp.physical_plan is not None
    tp_r0_ks = c_tp.physical_plan.kernels_by_rank[0][1]
    assert {k.stream_id for k in tp_r0_ks} == {0, 1}
    assert any(k.stream_overlap.present and k.stream_overlap.value.stream_domain == "compute_shared_expert" for k in tp_r0_ks)
    sig_ids = {ev.event_id for k in tp_r0_ks if k.stream_overlap.present for ev in k.stream_overlap.value.signal_events}
    wait_ids = {ev.event_id for k in tp_r0_ks if k.stream_overlap.present for ev in k.stream_overlap.value.wait_events}
    assert sig_ids and sig_ids == wait_ids

    # shared_expert_dp=False shards shared.gate_up across TP and emits SP gather/scatter on shared_stream under default flashcomm1_sp
    tp_sh_up = next(n for n in tp_nodes if n.op_id.endswith(".shared.gate_up"))
    dp_sh_up = next(n for n in dp_nodes if n.op_id.endswith(".shared.gate_up"))
    assert tp_sh_up.stream == "shared_stream"
    assert tp_sh_up.execution.moe.ffn_category.text_or("") == "shared_expert"
    assert dp_sh_up.logical_outputs[0].shape[-1] == 4 * tp_sh_up.logical_outputs[0].shape[-1]
    assert any(n.op_id.endswith(".shared.sp_gather") and n.stream == "shared_stream" for n in tp_nodes)
    assert any(n.op_id.endswith(".shared.sp_scatter") and n.stream == "shared_stream" for n in tp_nodes)
    assert not any(n.op_id.endswith((".shared.allreduce", ".shared.sp_gather", ".shared.sp_scatter")) for n in dp_nodes)
    assert c_tp.realized_execution_sha256 != c_dp.realized_execution_sha256


def test_eplb_redundant_experts_and_force_eplb() -> None:
    """EPLB redundant_experts_per_rank expands physical slots; force_eplb binds source_force_eplb policy."""
    spec_redundant = sim.SimulationSpec(
        model="qwen3-30b-a3b",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(dp=4, tp=1, ep=4, redundant_experts_per_rank=2),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager", fused_mc2=1),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="counterfactual_hypothesis",
    )
    c_red, _ = _compile_and_predict(spec_redundant, sim.DecodeRequest(bs=4, ctx=256))
    red_nodes = _logical_nodes(c_red)
    up_node = next(n for n in red_nodes if n.op_id.endswith(".expert_up"))
    rt = up_node.execution.moe.routing_realization.value
    # qwen3-30b-a3b has 128 logical experts -> EP=4 base 32/rank + 2 redundant = 34/rank (136 physical)
    assert rt.num_logical_experts == 128
    assert rt.num_physical_experts == 136
    assert rt.redundant_slots == 8
    assert len(rt.per_expert_token_counts) == 34
    assert sum(rt.per_expert_token_counts) == rt.local_received_tokens

    spec_force = sim.SimulationSpec(
        model="qwen3-30b-a3b",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(dp=4, tp=1, ep=4, redundant_experts_per_rank=1),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager", fused_mc2=1, force_eplb=True),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="counterfactual_hypothesis",
    )
    sc_force = sim.resolve_scenario(spec_force, enforce_production_admission=False)
    assert sc_force.moe_comm.force_eplb_mode != "off"
    c_force, _ = _compile_and_predict(spec_force, sim.DecodeRequest(bs=4, ctx=256))
    force_nodes = _logical_nodes(c_force)
    force_up = next(n for n in force_nodes if n.op_id.endswith(".expert_up"))
    force_rt = force_up.execution.moe.routing_realization.value
    assert force_rt.routing_policy == "source_force_eplb"
    assert force_rt.num_physical_experts == 132
    assert force_rt.redundant_slots == 4
    assert sum(force_rt.per_expert_token_counts) == force_rt.local_received_tokens

    # Direct slot geometry & A2 local routing contract verification
    eplb = resolve_eplb_slot_geometry(
        sc_force.model_spec.layer_plans[0], sc_force.parallel, replica=0, force_eplb_mode=sc_force.moe_comm.force_eplb_mode,
    )
    assert eplb.logical_experts == 128
    assert eplb.physical_experts == 132
    assert eplb.total_redundant_slots == 4
    assert eplb.local_physical_experts == 33
    assert eplb.force_eplb_active is True

    sc_a2 = sim.resolve_scenario(
        sim.SimulationSpec(
            model="qwen3-30b-a3b",
            hardware=sim.HardwareTarget(sku="Ascend910B4", num_devices=1),
            parallel=sim.ParallelSpec(tp=1, ep=1),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
            opt=sim.OptimizationSpec(quant="bf16", graph_capture="eager"),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=16),
            expert=sim.ExpertOverrides(layers=1),
            admission_tier="counterfactual_hypothesis",
        ),
        enforce_production_admission=False,
    )
    st_a2 = sim.resolve_step(sc_a2, sim.DecodeRequest(bs=2, ctx=128))
    b_a2 = bridge_step_to_runtime(st_a2)
    rctx_a2 = ReplicaBuildContext(
        scenario=sc_a2, step=st_a2, bundle=b_a2, model=b_a2.case.model, replica=0, stage=0,
        role="decode", views=b_a2.request_views[0], request_ids=tuple(v.request_id for v in b_a2.request_views[0]),
        active_tokens=2, padded_tokens=2, logit_rows=2, q_lens=(1, 1), context_lens=(128, 128),
        seq_lens=(129, 129), sequence_pairs=(), act_dtype=DTypeCode.BF16, kv_dtype=DTypeCode.BF16,
        index_dtype=DTypeCode.BF16, block_size=128, kernel_block_size=128, kv_pool_num_blocks=64,
        capture_intent=build_step_capture_intent(st_a2), capture_decl=build_capture_declaration(st_a2, 2, 0),
    )
    ctx_a2 = LayerBuildContext(replica_ctx=rctx_a2, layer_idx=0, plan=b_a2.case.model.layer_plans[0], stage=0, prefix="s0.l0")
    eplb_a2 = resolve_eplb_slot_geometry(ctx_a2.plan, sc_a2.parallel, 0, force_eplb_mode="off")
    dec_a2 = resolve_moe_transport_decision(ctx_a2, eplb_a2, routed_weight_tag="bf16", routed_is_mx=False, has_shared=False)
    assert dec_a2.mode == "local"
    assert dec_a2.use_v2_local_routing is True


def test_w2b_moe_mc2_v2_capacity_int32_pad_and_a5_v3_dispatch() -> None:
    """Regression: 1A grouped-int32 skip double quant, 1B Arch22 idle EP rank, 2A MC2 V2 capacity, 2B A5 V3."""
    from mindie_agent.sim.frontend.driver import compile_iteration_step
    from mindie_agent.sim.schema.workload import IterationPlan, RequestView

    # 1A: minimax-m3.1 A3 W8A8 with MC2 staged & AllToAll must not double-quantize INT8 dispatch output
    for comm_mode in (None, "alltoall"):
        opt = sim.OptimizationSpec(
            quant="w8a8", graph_capture="full", fused_mc2=0,
            **({"moe_comm_mode": comm_mode} if comm_mode is not None else {}),  # type: ignore[arg-type]
        )
        spec_m31 = sim.SimulationSpec(
            model="minimax-m3.1-flash", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=8),
            parallel=sim.ParallelSpec(tp=1, dp=8, ep=8), env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
            opt=opt, workload=sim.WorkloadSpec(block_size=128, max_num_seqs=64),
            expert=sim.ExpertOverrides(layers=4), admission_tier="counterfactual_hypothesis",
        )
        c_m31, _ = _compile_and_predict(spec_m31, sim.DecodeRequest(bs=4, ctx=256))
        assert not any(n.op_id.endswith(".expert_up_quant") for n in _logical_nodes(c_m31))
        assert any(k.abi_binding.aclnn_symbol == "aclnnDequantSwigluQuant" for k in _physical_kernels(c_m31))

    # 1B: Arch22 MC2 dispatch on idle/padding EP rank retains non-local EP rank domain
    spec_pad = sim.SimulationSpec(
        model="deepseek-v2-lite", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=2, dp=2, ep=4), env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="full", fused_mc2=1),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=64),
        expert=sim.ExpertOverrides(layers=2), admission_tier="counterfactual_hypothesis",
    )
    sc_pad = sim.resolve_scenario(spec_pad, enforce_production_admission=False)
    st_pad = sim.resolve_step(sc_pad, sim.DecodeRequest(bs=1, ctx=256))
    c_pad = compile_iteration_step(st_pad, {
        0: IterationPlan((RequestView("r0", 1, 256, True, "decode", padding=False),), 0),
        1: IterationPlan((RequestView("pad1", 1, 0, True, "decode", padding=True),), 0),
    })
    assert len(c_pad.physical_plan.kernels_by_rank) == 2

    # 2A: MC2 V2 physical buffer capacity (ep * bs_local * min(local_exp, top_k)) separated from active rows
    spec_v2 = sim.SimulationSpec(
        model="deepseek-v3.2", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, dp=1, ep=4), env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="w8a8", graph_capture="full", fused_mc2=1),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=64),
        expert=sim.ExpertOverrides(layers=4), admission_tier="counterfactual_hypothesis",
    )
    c_v2, _ = _compile_and_predict(spec_v2, sim.DecodeRequest(bs=4, ctx=256))
    l3_ks = {k.occurrence_key[3]: k for k in _physical_kernels(c_v2) if k.occurrence_key[3].startswith("s0.l3.")}
    assert l3_ks["s0.l3.dispatch"].output_ports[0].physical_shape == (32, 7168)
    assert l3_ks["s0.l3.dispatch"].output_ports[0].logical_shape[0] < 32
    assert l3_ks["s0.l3.expert_down_quant"].abi_binding.aclnn_symbol == "aclnnGroupedMatmulSwigluQuant"
    assert l3_ks["s0.l3.expert_down_quant"].input_ports[0].physical_shape == (32, 7168)
    assert l3_ks["s0.l3.expert_down_quant"].output_ports[0].physical_shape == (32, 2048)
    assert l3_ks["s0.l3.expert_down"].input_ports[0].physical_shape == (32, 2048)
    assert l3_ks["s0.l3.expert_down"].output_ports[0].physical_shape == (32, 7168)
    assert l3_ks["s0.l3.unpack"].input_ports[0].physical_shape == (32, 7168)

    # 2B: A5 default MoE decode selects MoeDistributeDispatchV3/CombineV3 instead of HcclAlltoAll
    spec_v3 = sim.SimulationSpec(
        model="minimax-m2", hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=8),
        parallel=sim.ParallelSpec(tp=1, dp=8, ep=8), env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="full"),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=64),
        expert=sim.ExpertOverrides(layers=2), admission_tier="counterfactual_hypothesis",
    )
    c_v3, _ = _compile_and_predict(spec_v3, sim.DecodeRequest(bs=4, ctx=256))
    v3_syms = {k.abi_binding.aclnn_symbol for k in _physical_kernels(c_v3)}
    assert {"aclnnMoeDistributeDispatchV3", "aclnnMoeDistributeCombineV3"} <= v3_syms
    assert "HcclAlltoAll" not in v3_syms


def test_w2c_moe_fusion_ports_static_quant_tgr_and_glm53() -> None:
    """Regression: W8A8/W4A8 GroupedMatmulSwigluQuant(V2), router/MoeGatingTopK(Hash) ports, AscendQuantV2, TGR, glm-5.3."""
    # 1. W4A8 routed fusion -> GroupedMatmulSwigluQuantV2 + router MatMulV3(fp32) + MoeGatingTopK(in=2, out=3)
    spec_w4 = sim.SimulationSpec(
        model="deepseek-v3.2", hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=4),
        parallel=sim.ParallelSpec(tp=2, dp=2, ep=4), env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="w4a8", graph_capture="eager", fused_mc2=0),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
        expert=sim.ExpertOverrides(layers=4), admission_tier="counterfactual_hypothesis",
    )
    c_w4, _ = _compile_and_predict(spec_w4, sim.DecodeRequest(bs=4, ctx=256))
    l3_w4 = {k.occurrence_key[3]: k for k in _physical_kernels(c_w4) if k.occurrence_key[3].startswith("s0.l3.")}
    assert l3_w4["s0.l3.router"].abi_binding.aclnn_symbol == "aclnnMm"
    assert l3_w4["s0.l3.router"].abi_binding.device_kernel_expansion == ("MatMulV3",)
    assert l3_w4["s0.l3.router"].output_ports[0].dtype == DTypeCode.FP32
    assert l3_w4["s0.l3.moe_gating_topk"].abi_binding.aclnn_symbol == "aclnnMoeGatingTopK"
    assert len(l3_w4["s0.l3.moe_gating_topk"].input_ports) == 2
    assert len(l3_w4["s0.l3.moe_gating_topk"].output_ports) == 3
    assert l3_w4["s0.l3.expert_down_quant"].abi_binding.aclnn_symbol == "aclnnGroupedMatmulSwigluQuantV2"
    assert "s0.l3.expert_swiglu" not in l3_w4

    # 2. Static W8A8 -> AscendQuantV2
    spec_st = sim.SimulationSpec(
        model="qwen3-32b", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, dp=1, ep=1), env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="w8a8_static", graph_capture="eager"),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
        expert=sim.ExpertOverrides(layers=2), admission_tier="counterfactual_hypothesis",
    )
    c_st, _ = _compile_and_predict(spec_st, sim.DecodeRequest(bs=4, ctx=256))
    st_exps = {exp for k in _physical_kernels(c_st) for exp in k.abi_binding.device_kernel_expansion}
    assert "AscendQuantV2" in st_exps

    # 3. glm-5.3-flash EP=16 W8A8: routed GroupedMatmulSwigluQuant + shared INT32 DequantSwigluQuant
    spec_glm = sim.SimulationSpec(
        model="glm-5.3-flash", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=16),
        parallel=sim.ParallelSpec(tp=1, dp=16, ep=16), env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="w8a8", graph_capture="eager", fused_mc2=0),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
        expert=sim.ExpertOverrides(layers=4), admission_tier="counterfactual_hypothesis",
    )
    c_glm, _ = _compile_and_predict(spec_glm, sim.DecodeRequest(bs=4, ctx=256))
    glm_syms = {k.abi_binding.aclnn_symbol for k in _physical_kernels(c_glm)}
    assert "aclnnDequantSwigluQuant" in glm_syms
    assert "aclnnGroupedMatmulSwigluQuant" in glm_syms

    # 4. sqrtsoftplus hash router (deepseek-v4.1) emits MoeGatingTopKHash
    spec_d41 = sim.SimulationSpec(
        model="deepseek-v4.1", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=2, dp=2, ep=4), env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="w8a8", graph_capture="eager", fused_mc2=0),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
        expert=sim.ExpertOverrides(layers=1), admission_tier="counterfactual_hypothesis",
    )
    sc_d41 = sim.resolve_scenario(spec_d41, enforce_production_admission=False)
    st_d41 = sim.resolve_step(sc_d41, sim.DecodeRequest(bs=4, ctx=256))
    b_d41 = bridge_step_to_runtime(st_d41)
    m_d41 = b_d41.case.model
    rctx_d41 = ReplicaBuildContext(
        scenario=sc_d41, step=st_d41, bundle=b_d41, model=m_d41, replica=0, stage=0,
        role="decode", views=b_d41.request_views[0], request_ids=tuple(v.request_id for v in b_d41.request_views[0]),
        active_tokens=2, padded_tokens=2, logit_rows=2, q_lens=(1, 1), context_lens=(256, 256),
        seq_lens=(257, 257), sequence_pairs=(), act_dtype=DTypeCode.BF16, kv_dtype=DTypeCode.BF16,
        index_dtype=DTypeCode.BF16, block_size=128, kernel_block_size=128, kv_pool_num_blocks=64,
        capture_intent=build_step_capture_intent(st_d41), capture_decl=build_capture_declaration(st_d41, 2, 0),
    )
    ctx_d41 = LayerBuildContext(replica_ctx=rctx_d41, plan=m_d41.layer_plans[0], layer_idx=0, stage=0, prefix="s0.l0")
    tb = LogicalGraphBuilder(prefix="s0.l0", layer_idx=0, role="decode", stage=0, requests=rctx_d41.request_ids, replica=0)
    h_in = tb.input("h", (2, m_d41.hidden_size), DTypeCode.BF16, producer=NodeId("s0.l0.attn_out"))
    r_in = tb.input("r", (2, m_d41.hidden_size), DTypeCode.BF16, producer=NodeId("s0.l0.res_in"))
    d41_nodes, _ = build_ffn_layer(ctx_d41, h_in, r_in, ExplainAccumulator())
    gating_d41 = next(n for n in d41_nodes if n.op_id == "s0.l0.moe_gating_topk")
    assert gating_d41.execution.lowering.native_kind.value.value == "aclnnMoeGatingTopKHash"
    assert gating_d41.execution.lowering.native_implementation.value.abi_id.value == "aclnnMoeGatingTopKHash"

    # 5. TGR FFN pre-norm consumes hidden_in (attn_allreduce) when not already merged into attention.hc_post
    tgr_plan = replace(m_d41.layer_plans[0], ffn="dense", num_experts=0, hyper_connections=True, hc_lowrank=4)
    ctx_tgr = LayerBuildContext(replica_ctx=rctx_d41, plan=tgr_plan, layer_idx=0, stage=0, prefix="s0.l0")
    tb2 = LogicalGraphBuilder(prefix="s0.l0", layer_idx=0, role="decode", stage=0, requests=rctx_d41.request_ids, replica=0)
    attn_ar = tb2.input("attn_ar", (2, m_d41.hidden_size), DTypeCode.BF16, producer=NodeId("s0.l0.attn_allreduce"))
    hc_state = tb2.input("hc_state", (2, 4, m_d41.hidden_size), DTypeCode.BF16, producer=NodeId("s0.l0.prev_hc"))
    tgr_nodes, _ = build_ffn_layer(ctx_tgr, attn_ar, hc_state, ExplainAccumulator())
    assert any("s0.l0.attn_allreduce" in n.data_deps for n in tgr_nodes)


def test_w2c_hub_shared_int32_boundary_and_a5_fp8_megamoe_l3_downgrade() -> None:
    """Verify shared INT32 SwiGLU boundary + A5 FP8 MegaMoE L3 downgrade/conservation + NGP#18."""
    from mindie_agent.sim.hub.lowering.ssa_ops import swiglu_boundary_logical
    from mindie_agent.sim.ir.op_extended_contracts import MatrixExecutionDeclaration
    from mindie_agent.sim.ir.total_values import Slot
    from mindie_agent.sim.schema.common import ModelingError

    # 1. ssa_ops._INT32_GATE_OUTPUT aligns with MatrixOutputContract ("int32_quant_matmul_without_epilogue")
    b = LogicalGraphBuilder(prefix="s0.l0", layer_idx=0, role="decode", stage=0, requests=("r0",), replica=0)
    x_in = b.input("x", (4, 128), DTypeCode.INT8, producer=NodeId("s0.l0.norm2"))
    b.matmul(x_in, weight_shape=(256, 128), transpose_b=True, output_dtype=Slot.of(DTypeCode.INT32), name="shared.gate_up")
    base_node = b.nodes[0]
    gate_node = replace(
        base_node,
        execution=replace(
            base_node.execution,
            matrix=Slot.of(MatrixExecutionDeclaration(matrix_output_contract=Slot.of("int32_quant_matmul_without_epilogue"))),
            moe=replace(base_node.execution.moe, ffn_category=Slot.of("shared_expert"), ffn_role=Slot.of("gate_up")),
        ),
    )
    assert swiglu_boundary_logical(gate_node) == Slot.of("shared_accumulator")

    # 2. A5 deepseek-v3.2 fp8 / hf_fp8_block MegaMoE L3 SPEC3 & SPEC7 downgrade cleanly to V3 unfused
    for quant, prop_k in (("fp8", 3), ("hf_fp8_block", 7)):
        spec = sim.SimulationSpec(
            model="deepseek-v3.2",
            hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
            parallel=sim.ParallelSpec(tp=1, dp=4, ep=4, sp=False),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly-main@a28bbccfd"),
            opt=sim.OptimizationSpec(
                quant=quant, fused_mc2=3, kv_cache_dtype="fp8_e4m3", force_eplb=True,
                graph_capture="full_decode_only", flashcomm1=False, multistream_shared_expert=False,
                cudagraph_capture_sizes=(1, 2, 4, 8, 16),
            ),
            workload=sim.WorkloadSpec(max_model_len=4096, max_num_seqs=16, max_num_batched_tokens=2048),
            speculation=sim.SpeculationSpec(method="mtp", proposal_tokens=prop_k, recover_ssm=False),
            expert=sim.ExpertOverrides(layers=4, n_routed_experts=256, num_experts_per_tok=8),
            admission_tier="structural_probe",
        )
        compiled, pred = _compile_and_predict(spec, sim.DecodeRequest(bs=1, ctx=332))
        assert pred.span_ns > 0
        assert compiled.physical_plan is not None
        assert compiled.physical_plan.feature_plan.value.moe.enable_fused_mc2 == 0
        syms = {k.abi_binding.aclnn_symbol for k in _physical_kernels(compiled)}
        assert {"aclnnMoeDistributeDispatchV3", "aclnnGroupedMatmulV4", "aclnnMoeDistributeCombineV3"} <= syms
        assert "aclnnMegaMoe" not in syms

    # 3. NGP#18 stays strict for A5 w8a8_dynamic MegaMoE L3
    ngp18_spec = sim.SimulationSpec(
        model="deepseek-v3.2",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, dp=1, ep=4),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly-main@a28bbccfd"),
        opt=sim.OptimizationSpec(quant="w8a8_dynamic", fused_mc2=3, mlapo=False),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
        expert=sim.ExpertOverrides(layers=4),
        admission_tier="structural_probe",
    )
    with pytest.raises(ModelingError, match="NGP#18:a5_w8a8_dynamic_megamoe_level3_unsupported"):
        _compile_and_predict(ngp18_spec, sim.DecodeRequest(bs=1, ctx=256))


def test_w2d_pcp2_w4a4laos_shared_dequant_situ_mso_and_dispatch_rows() -> None:
    """Zero-mock end-to-end regressions for W2d MoE/FFN fixes."""
    from collections import Counter

    # 1. Kimi-K3.1 PCP2 bs=1 tp=2: AttnRes dense gate_up aligns M with sp_pre_ffn_allgather
    c_pcp, p_pcp = _compile_and_predict(
        sim.SimulationSpec(
            model="kimi-k3.1", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
            parallel=sim.ParallelSpec(tp=2, dp=1, ep=2, pcp=2),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
            opt=sim.OptimizationSpec(graph_capture="full_decode_only", flashcomm1=True),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
            expert=sim.ExpertOverrides(layers=2), admission_tier="counterfactual_hypothesis",
        ),
        sim.DecodeRequest(bs=1, ctx=256),
    )
    assert p_pcp.span_ns > 0 and _physical_kernels(c_pcp)

    # 2. Qwen3-32B W4A4LAOS (w4a4_dynamic): hydrated linear_method + per-channel weight_block=()
    c_w44, p_w44 = _compile_and_predict(
        sim.SimulationSpec(
            model="qwen3-32b", hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=4),
            parallel=sim.ParallelSpec(tp=4, dp=1, ep=1),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
            opt=sim.OptimizationSpec(quant="w4a4_dynamic", graph_capture="full_decode_only", flashcomm1=True),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
            expert=sim.ExpertOverrides(layers=2), admission_tier="counterfactual_hypothesis",
        ),
        sim.DecodeRequest(bs=1, ctx=4096),
    )
    assert p_w44.span_ns > 0
    assert any(k.abi_binding.aclnn_symbol == "aclnnQuantMatmulV5" for k in _physical_kernels(c_w44))

    # 3. DSV3.2 W8A8 (3 dense + 1 MoE): shared INT32 gate_up -> DequantSwigluQuant
    c_ds, _ = _compile_and_predict(
        sim.SimulationSpec(
            model="deepseek-v3.2", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
            parallel=sim.ParallelSpec(tp=1, dp=4, ep=4),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
            opt=sim.OptimizationSpec(quant="w8a8", graph_capture="full_decode_only", fused_mc2=2),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
            expert=sim.ExpertOverrides(layers=4), admission_tier="counterfactual_hypothesis",
        ),
        sim.DecodeRequest(bs=4, ctx=256),
    )
    assert c_ds.physical_plan is not None
    r0_ds = dict(c_ds.physical_plan.kernels_by_rank)[0]
    ds_exp = Counter(e for k in r0_ds for e in k.abi_binding.device_kernel_expansion)
    assert ds_exp["DequantSwigluQuant"] == 1
    assert ds_exp["SwiGlu"] == 3
    sh_up = next(k for k in r0_ds if k.occurrence_key[3] == "s0.l3.shared.gate_up")
    assert sh_up.output_ports[0].dtype == DTypeCode.INT32

    # 4. Kimi-K3 SiTU: A5 MXFP -> GroupedMatmulSituQuant; A3 W4A8 -> GroupedMatmulSituQuantMsd + DequantSituQuant
    c_ka5, _ = _compile_and_predict(
        sim.SimulationSpec(
            model="kimi-k3", hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
            parallel=sim.ParallelSpec(tp=1, dp=4, ep=4),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
            opt=sim.OptimizationSpec(quant="w4a8_mxfp", graph_capture="full_decode_only"),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
            expert=sim.ExpertOverrides(layers=2), admission_tier="counterfactual_hypothesis",
        ),
        sim.DecodeRequest(bs=1, ctx=528),
    )
    assert c_ka5.physical_plan is not None
    ka5_exp = Counter(e for k in dict(c_ka5.physical_plan.kernels_by_rank)[0] for e in k.abi_binding.device_kernel_expansion)
    assert ka5_exp["GroupedMatmulSituQuant"] == 1 and ka5_exp["SwiGlu"] == 0

    c_ka3, _ = _compile_and_predict(
        sim.SimulationSpec(
            model="kimi-k3", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
            parallel=sim.ParallelSpec(tp=4, dp=1, ep=4),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
            opt=sim.OptimizationSpec(quant="w4a8_dynamic", graph_capture="full_decode_only"),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
            expert=sim.ExpertOverrides(layers=2), admission_tier="counterfactual_hypothesis",
        ),
        sim.DecodeRequest(bs=4, ctx=256),
    )
    assert c_ka3.physical_plan is not None
    ka3_exp = Counter(e for k in dict(c_ka3.physical_plan.kernels_by_rank)[0] for e in k.abi_binding.device_kernel_expansion)
    assert ka3_exp["GroupedMatmulSituQuantMsd"] == 1
    assert ka3_exp["DequantSituQuant"] == 2
    assert ka3_exp["SwiGlu"] == 0 and ka3_exp["Tanh"] == 0

    # 5. MiniMax-M3.1 W8A8 & MiniMax-M3 BF16 MSO secondary stream ops
    c_mm31, _ = _compile_and_predict(
        sim.SimulationSpec(
            model="minimax-m3.1", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
            parallel=sim.ParallelSpec(tp=2, dp=2, ep=4, shared_expert_dp=True),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
            opt=sim.OptimizationSpec(
                quant="w8a8", graph_capture="full_decode_only", flashcomm1=True,
                multistream_shared_expert=True, moe_comm_mode="mc2",
            ),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
            expert=sim.ExpertOverrides(layers=4), admission_tier="counterfactual_hypothesis",
        ),
        sim.DecodeRequest(bs=32, ctx=4096),
    )
    assert c_mm31.physical_plan is not None
    mm31_sec = Counter(
        e for k in dict(c_mm31.physical_plan.kernels_by_rank)[0]
        if k.stream_id != 0 for e in k.abi_binding.device_kernel_expansion
    )
    assert mm31_sec["DynamicQuant"] == 1
    assert mm31_sec["QuantBatchMatmulV3"] == 2
    assert mm31_sec["DequantSwigluQuant"] == 1
    assert mm31_sec["ClippedSwiglu"] == 0
    assert mm31_sec["MatMulV2"] == 0

    # 6. Qwen3-30B-A3B TP4 EP4 FC1 DispatchV2 sharded rows + GLM-5 SP shared gather/scatter
    for bs, expected_rows in ((4, 1), (16, 4)):
        c_q30, _ = _compile_and_predict(
            sim.SimulationSpec(
                model="qwen3-30b-a3b", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
                parallel=sim.ParallelSpec(tp=4, dp=1, ep=4),
                env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
                opt=sim.OptimizationSpec(graph_capture="full_decode_only", flashcomm1=True),
                workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
                expert=sim.ExpertOverrides(layers=1), admission_tier="counterfactual_hypothesis",
            ),
            sim.DecodeRequest(bs=bs, ctx=256),
        )
        assert c_q30.physical_plan is not None
        r0_q30 = dict(c_q30.physical_plan.kernels_by_rank)[0]
        disp = next(k for k in r0_q30 if k.occurrence_key[3] == "s0.l0.dispatch")
        assert disp.input_ports[0].logical_shape == (expected_rows, 2048)
        assert any(k.occurrence_key[3] == "s0.l0.moe_sp_gather" for k in r0_q30)

    c_g5, _ = _compile_and_predict(
        sim.SimulationSpec(
            model="glm-5", hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=4),
            parallel=sim.ParallelSpec(tp=2, dp=2, ep=4),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
            opt=sim.OptimizationSpec(quant="w8a8_dynamic", graph_capture="full_decode_only", flashcomm1=True),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
            expert=sim.ExpertOverrides(layers=4), admission_tier="counterfactual_hypothesis",
        ),
        sim.DecodeRequest(bs=8, ctx=4096),
    )
    assert c_g5.physical_plan is not None
    g5_ids = {k.occurrence_key[3] for k in dict(c_g5.physical_plan.kernels_by_rank)[0]}
    assert {"s0.l3.shared.sp_gather", "s0.l3.shared.swiglu", "s0.l3.shared.sp_scatter"} <= g5_ids
    assert "s0.l3.shared.allreduce" not in g5_ids


def test_w2e_situ_mx_dp2_eagle3_mso_curated_quant_and_sp_trim() -> None:
    """Zero-mock regressions for W2e SiTU MXFP, DP2+EAGLE3 SP, SiTU capacity, curated quant, and SP trim."""
    # 1. Kimi-K3.1 A5 W4A8MXFP dense MLP SituMxQuant conservation + curated MXFP8 gate_up/latent
    c_k31, p_k31 = _compile_and_predict(
        sim.SimulationSpec(
            model="kimi-k3.1", hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=8),
            parallel=sim.ParallelSpec(tp=2, dp=4, ep=8),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
            opt=sim.OptimizationSpec(quant="w4a8_mxfp"),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
            expert=sim.ExpertOverrides(layers=2), admission_tier="counterfactual_hypothesis",
        ),
        sim.DecodeRequest(bs=4, ctx=256),
    )
    assert p_k31.span_ns > 0 and c_k31.physical_plan is not None
    k31_r0 = {k.occurrence_key[3]: k.abi_binding.aclnn_symbol for k in dict(c_k31.physical_plan.kernels_by_rank)[0]}
    assert k31_r0["s0.l0.down_quant"] == "_C_ascend.situ_mx_quant"
    assert k31_r0["s0.l1.shared.down_quant"] == "_C_ascend.situ_mx_quant"
    assert k31_r0["s0.l1.latent_down_quant"] == "aclnnDynamicMxQuant"

    # 2. MiniMax-M2.5 DP2+TP2+EAGLE3 verify: unpack rows match moe_sp_gather input
    c_mm25, p_mm25 = _compile_and_predict(
        sim.SimulationSpec(
            model="minimax-m2.5", hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=4),
            parallel=sim.ParallelSpec(tp=2, dp=2, ep=4),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
            opt=sim.OptimizationSpec(quant="w8a8", flashcomm1=True),
            speculation=sim.SpeculationSpec(method="eagle3"),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
            expert=sim.ExpertOverrides(layers=2), admission_tier="counterfactual_hypothesis",
        ),
        sim.VerifyRequest(bs=4, ctx=256, proposal_tokens=1),
    )
    assert p_mm25.span_ns > 0 and c_mm25.physical_plan is not None
    mm25_r0 = {k.occurrence_key[3]: k for k in dict(c_mm25.physical_plan.kernels_by_rank)[0]}
    assert mm25_r0["s0.l0.moe_gating_topk"].outputs[0].logical_shape == (4, 8)
    assert mm25_r0["s0.l0.unpack"].outputs[0].logical_shape == (4, 3072)
    assert mm25_r0["s0.l0.moe_sp_gather"].outputs[0].logical_shape == (8, 3072)

    # 3. Kimi-K3.1 BF16 staged MC2: eager SiTU Slice/Cast/elementwise run at MC2 capacity rows
    c_situ, _ = _compile_and_predict(
        sim.SimulationSpec(
            model="kimi-k3.1", hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=8),
            parallel=sim.ParallelSpec(tp=8, ep=8),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
            opt=sim.OptimizationSpec(quant="bf16", flashcomm1=True),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
            expert=sim.ExpertOverrides(layers=2), admission_tier="counterfactual_hypothesis",
        ),
        sim.DecodeRequest(bs=16, ctx=256),
    )
    assert c_situ.physical_plan is not None
    situ_r0 = dict(c_situ.physical_plan.kernels_by_rank)[0]
    disp_cap = next(k for k in situ_r0 if k.occurrence_key[3] == "s0.l1.dispatch").outputs[0].physical_shape[0]
    swi_rows = {k.outputs[0].logical_shape[0] for k in situ_r0 if k.occurrence_key[3].startswith("s0.l1.expert_swiglu")}
    assert disp_cap > 39 and swi_rows == {disp_cap}

    # 4. Qwen3.8 A5 W8A8_DYNAMIC curated float shared_expert -> MatMul + SwiGlu (not DequantSwigluQuant)
    c_q38, _ = _compile_and_predict(
        sim.SimulationSpec(
            model="qwen3.8-2.4t-a95b", hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
            parallel=sim.ParallelSpec(tp=4, ep=4),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
            opt=sim.OptimizationSpec(quant="w8a8_dynamic"),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
            expert=sim.ExpertOverrides(layers=2), admission_tier="counterfactual_hypothesis",
        ),
        sim.DecodeRequest(bs=4, ctx=256),
    )
    assert c_q38.physical_plan is not None
    q38_r0 = {k.occurrence_key[3]: k.abi_binding.aclnn_symbol for k in dict(c_q38.physical_plan.kernels_by_rank)[0]}
    assert q38_r0["s0.l0.shared.gate_up"] == "aclnnMatmul"
    assert q38_r0["s0.l0.shared.swiglu"] == "aclnnSwiGlu"
    assert q38_r0["s0.l0.shared.down"] == "aclnnMatmul"

    # 5. GLM-5 DP2+TP2 FC1 BSPD1: shared.sp_trim keeps DynamicQuant at (1, 6144) before pad+scatter
    c_g5_bs1, _ = _compile_and_predict(
        sim.SimulationSpec(
            model="glm-5", hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=4),
            parallel=sim.ParallelSpec(tp=2, dp=2, ep=4),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
            opt=sim.OptimizationSpec(quant="w8a8", flashcomm1=True),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
            expert=sim.ExpertOverrides(layers=4), admission_tier="counterfactual_hypothesis",
        ),
        sim.DecodeRequest(bs=1, ctx=256),
    )
    assert c_g5_bs1.physical_plan is not None
    g5_r0 = {k.occurrence_key[3]: k for k in dict(c_g5_bs1.physical_plan.kernels_by_rank)[0]}
    assert g5_r0["s0.l3.shared.gate_up_quant"].outputs[0].logical_shape == (1, 6144)
    assert g5_r0["s0.l3.shared.sp_scatter.pad"].outputs[0].logical_shape == (2, 6144)
    assert g5_r0["s0.l3.shared.sp_scatter"].outputs[0].logical_shape == (1, 6144)

    # 6. Qwen3-30B-A3B TP2 EP2 BSPD1 & MiniMax-M2 A5 HFFP8 post-router SP
    c_q30_bs1, _ = _compile_and_predict(
        sim.SimulationSpec(
            model="qwen3-30b-a3b", hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=2),
            parallel=sim.ParallelSpec(tp=2, ep=2),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
            opt=sim.OptimizationSpec(quant="bf16"),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
            expert=sim.ExpertOverrides(layers=2), admission_tier="counterfactual_hypothesis",
        ),
        sim.DecodeRequest(bs=1, ctx=256),
    )
    assert c_q30_bs1.physical_plan is not None
    assert any(k.occurrence_key[3] == "s0.l0.moe_sp_gather" for k in dict(c_q30_bs1.physical_plan.kernels_by_rank)[0])

    # 7. FFN activation quantize stamps expected_rows (prevents graph capture row shrink)
    c_q32, _ = _compile_and_predict(
        sim.SimulationSpec(
            model="qwen3-32b", hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=2),
            parallel=sim.ParallelSpec(tp=2),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
            opt=sim.OptimizationSpec(quant="w8a8", graph_capture="full_decode_only"),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
            expert=sim.ExpertOverrides(layers=1), admission_tier="counterfactual_hypothesis",
        ),
        sim.DecodeRequest(bs=4, ctx=256),
    )
    ffn_q = [n for n in _logical_nodes(c_q32) if n.op_id.endswith((".gate_up_quant", ".down_quant")) and n.semantic_kind == "quantize"]
    assert ffn_q and all(n.execution.token_work.expected_rows.present for n in ffn_q)


def test_w2f_situ_slice_mxfp_quant_spec_megamoe_fp8_block_and_sp_decode() -> None:
    """Zero-mock regressions for W2f SiTU Slice shapes, A5 latent RmsNormDynamicMxQuant, opt.quant_spec, MegaMoE, FP8 block quant, and EAGLE3 decode SP."""
    from mindie_agent.sim.frontend.driver import compile_iteration_step
    from mindie_agent.sim.schema.model_types import QuantSpec
    from mindie_agent.sim.schema.workload import IterationPlan, RequestView

    # 1. Kimi-K3.1 BF16 SiTU Slice preserves 2*inter physical input width (6144->3072 routed, 1536->768 shared)
    c_situ, p_situ = _compile_and_predict(
        sim.SimulationSpec(
            model="kimi-k3.1", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=8),
            parallel=sim.ParallelSpec(tp=8, dp=1, ep=8),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
            opt=sim.OptimizationSpec(quant="bf16", graph_capture="full_decode_only"),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=16),
            expert=sim.ExpertOverrides(layers=2), admission_tier="counterfactual_hypothesis",
        ),
        sim.DecodeRequest(bs=4, ctx=256),
    )
    assert p_situ.span_ns > 0 and c_situ.physical_plan is not None
    situ_r0 = dict(c_situ.physical_plan.kernels_by_rank)[0]
    routed_slices = [k for k in situ_r0 if "s0.l1.expert_swiglu." in k.occurrence_key[3] and "Slice" in k.abi_binding.device_kernel_expansion]
    shared_slices = [k for k in situ_r0 if "s0.l1.shared.swiglu." in k.occurrence_key[3] and "Slice" in k.abi_binding.device_kernel_expansion]
    assert len(routed_slices) == 2 and all(k.input_ports[0].physical_shape[-1] == 6144 and k.output_ports[0].logical_shape[-1] == 3072 for k in routed_slices)
    assert len(shared_slices) == 2 and all(k.input_ports[0].physical_shape[-1] == 1536 and k.output_ports[0].logical_shape[-1] == 768 for k in shared_slices)

    # 2A. Kimi-K3 A5 W4A8MXFP fuses post-latent RmsNorm + DynamicMxQuant -> RmsNormDynamicMxQuant
    c_mx, p_mx = _compile_and_predict(
        sim.SimulationSpec(
            model="kimi-k3", hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
            parallel=sim.ParallelSpec(tp=1, dp=4, ep=4),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
            opt=sim.OptimizationSpec(quant="w4a8_mxfp", graph_capture="full_decode_only"),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
            expert=sim.ExpertOverrides(layers=2), admission_tier="counterfactual_hypothesis",
        ),
        sim.DecodeRequest(bs=1, ctx=256),
    )
    assert p_mx.span_ns > 0 and c_mx.physical_plan is not None
    mx_r0 = {k.occurrence_key[3]: k for k in dict(c_mx.physical_plan.kernels_by_rank)[0]}
    assert "RmsNormDynamicMxQuant" in mx_r0["s0.l1.latent_norm"].abi_binding.device_kernel_expansion
    assert "s0.l1.latent_up_quant" not in mx_r0

    # 2B. Explicit opt.quant_spec exclusions take precedence over model default quant
    qspec_excl = QuantSpec(
        name="W8A8_DYNAMIC+W4A8_DYNAMIC",
        weight_format="int8", activation_format="int8",
        expert_weight_format="int4",
        exclusions=("dense_mlp.gate_up", "dense_mlp.down"),
    )
    c_qs, p_qs = _compile_and_predict(
        sim.SimulationSpec(
            model="kimi-k3", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
            parallel=sim.ParallelSpec(tp=4, dp=1, ep=4),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
            opt=sim.OptimizationSpec(quant_spec=qspec_excl, graph_capture="full_decode_only"),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
            expert=sim.ExpertOverrides(layers=2), admission_tier="counterfactual_hypothesis",
        ),
        sim.DecodeRequest(bs=4, ctx=256),
    )
    assert p_qs.span_ns > 0 and c_qs.physical_plan is not None
    qs_r0 = {k.occurrence_key[3]: k for k in dict(c_qs.physical_plan.kernels_by_rank)[0]}
    assert "QuantBatchMatmulV3" not in qs_r0["s0.l0.gate_up"].abi_binding.device_kernel_expansion
    assert "QuantBatchMatmulV3" not in qs_r0["s0.l0.down"].abi_binding.device_kernel_expansion
    assert "GroupedMatmulSituQuantMsd" in qs_r0["s0.l1.expert_down_quant"].abi_binding.device_kernel_expansion

    # 3. A3 DSV3.2 W8A8 MegaMoE L2 (bs=1, dp=4, ep=4, force_eplb=True): MegaMoe enabled + BF16->FP32 MatMulV3 router (no Cast)
    c_mm, p_mm = _compile_and_predict(
        sim.SimulationSpec(
            model="deepseek-v3.2", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
            parallel=sim.ParallelSpec(tp=1, dp=4, ep=4),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
            opt=sim.OptimizationSpec(quant="w8a8_dynamic", fused_mc2=2, force_eplb=True, graph_capture="full_decode_only"),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=16),
            expert=sim.ExpertOverrides(layers=4), admission_tier="counterfactual_hypothesis",
        ),
        sim.DecodeRequest(bs=1, ctx=320),
    )
    assert p_mm.span_ns > 0 and c_mm.physical_plan is not None
    mm_r0 = {k.occurrence_key[3]: k for k in dict(c_mm.physical_plan.kernels_by_rank)[0]}
    assert mm_r0["s0.l3.unpack"].abi_binding.device_kernel_expansion == ("MegaMoe",)
    assert mm_r0["s0.l3.router"].abi_binding.device_kernel_expansion == ("MatMulV3",)
    assert mm_r0["s0.l3.router"].input_ports[0].dtype == DTypeCode.BF16
    assert mm_r0["s0.l3.router"].output_ports[0].dtype == DTypeCode.FP32
    assert "s0.l3.router_cast" not in mm_r0

    # 4. A5 DSV3.2 FP8 alltoall: block-128 scale conservation + DynamicBlockQuant (closes C11 scale_bytes_deficit)
    c_fp8, p_fp8 = _compile_and_predict(
        sim.SimulationSpec(
            model="deepseek-v3.2", hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
            parallel=sim.ParallelSpec(tp=1, dp=4, ep=4),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
            opt=sim.OptimizationSpec(quant="fp8", moe_comm_mode="alltoall", graph_capture="full_decode_only"),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=16),
            expert=sim.ExpertOverrides(layers=4), admission_tier="counterfactual_hypothesis",
        ),
        sim.DecodeRequest(bs=1, ctx=320),
    )
    assert p_fp8.span_ns > 0 and c_fp8.physical_plan is not None
    fp8_r0 = {k.occurrence_key[3]: k for k in dict(c_fp8.physical_plan.kernels_by_rank)[0]}
    for q_id in ("s0.l3.pack_quant", "s0.l3.expert_down_quant", "s0.l3.shared.gate_up_quant", "s0.l3.shared.down_quant"):
        assert fp8_r0[q_id].abi_binding.aclnn_symbol == "aclnnDynamicBlockQuantV2"

    # 5. MiniMax-M2.5 DP2+TP2 EAGLE3 decode with draft_proposal_tokens>0 (#275): consistent unpack/gather across ranks
    sc_e3 = sim.resolve_scenario(
        sim.SimulationSpec(
            model="minimax-m2.5", hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=4),
            parallel=sim.ParallelSpec(tp=2, dp=2, ep=4),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
            opt=sim.OptimizationSpec(quant="w8a8", flashcomm1=True),
            speculation=sim.SpeculationSpec(method="eagle3"),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32),
            expert=sim.ExpertOverrides(layers=2), admission_tier="counterfactual_hypothesis",
        ),
        enforce_production_admission=False,
    )
    st_e3 = sim.resolve_step(sc_e3, sim.DecodeRequest(bs=4, ctx=256))
    c_e3 = compile_iteration_step(st_e3, {
        0: IterationPlan(tuple(RequestView(f"r0_{i}", 1, 256, True, "decode", draft_proposal_tokens=3) for i in range(2)), 0),
        1: IterationPlan(tuple(RequestView(f"r1_{i}", 1, 256, True, "decode", draft_proposal_tokens=3) for i in range(1)), 0),
    })
    assert c_e3.physical_plan is not None
    for _, r_ks in c_e3.physical_plan.kernels_by_rank:
        by_op = {k.occurrence_key[3]: k for k in r_ks}
        assert by_op["s0.l0.unpack"].outputs[0].logical_shape == (4, 3072)
        assert by_op["s0.l0.moe_sp_gather"].outputs[0].logical_shape == (8, 3072)


def test_w2i_minimax_m31_dequant_swiglu_qwen35_mxnorm_and_gemma4_shapes() -> None:
    """Zero-mock regressions for MiniMax-M3.1 DequantSwigluQuant/AddRmsNormDynamicQuant, Qwen3.5 MX norm fusion, and Gemma-4 shapes."""
    from collections import Counter

    # 1. MiniMax-M3.1 A3 W8A8 explicit preset: shared+routed DequantSwigluQuant, dense AddRmsNormDynamicQuant, MSA norm1 unfused
    c_mm, p_mm = _compile_and_predict(
        sim.SimulationSpec(
            model="minimax-m3.1", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=8),
            parallel=sim.ParallelSpec(dp=8, tp=1, ep=8),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
            opt=sim.OptimizationSpec(quant="w8a8", graph_capture="full"),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=64),
            expert=sim.ExpertOverrides(layers=5), admission_tier="counterfactual_hypothesis",
        ),
        sim.DecodeRequest(bs=16, ctx=2048),
    )
    assert p_mm.span_ns > 0 and c_mm.physical_plan is not None
    mm_exp = Counter(e for k in dict(c_mm.physical_plan.kernels_by_rank)[0] for e in k.abi_binding.device_kernel_expansion)
    assert mm_exp["DequantSwigluQuant"] == 4
    assert mm_exp["ClippedSwiglu"] == 3
    assert mm_exp["QuantBatchMatmulV3"] == 20
    assert mm_exp["AddRmsNormDynamicQuant"] == 3
    assert mm_exp["AddRmsNorm"] == 7

    # 1b. MiniMax-M3.1-Flash A5 W8A8 expands swigluoai into ClipByValueV2 chain (no shared DequantSwigluQuant on A5)
    c_mm_a5, p_mm_a5 = _compile_and_predict(
        sim.SimulationSpec(
            model="minimax-m3.1-flash", hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=8),
            parallel=sim.ParallelSpec(dp=1, tp=8, ep=8),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
            opt=sim.OptimizationSpec(quant="w8a8", graph_capture="full"),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=64),
            expert=sim.ExpertOverrides(layers=5), admission_tier="counterfactual_hypothesis",
        ),
        sim.DecodeRequest(bs=16, ctx=2048),
    )
    assert p_mm_a5.span_ns > 0 and c_mm_a5.physical_plan is not None
    mm_a5_exp = Counter(e for k in dict(c_mm_a5.physical_plan.kernels_by_rank)[0] for e in k.abi_binding.device_kernel_expansion)
    assert mm_a5_exp["DequantSwigluQuant"] == 0
    assert mm_a5_exp["ClipByValueV2"] == 14
    assert mm_a5_exp["QuantBatchMatmulV3"] == 20

    # 2. Qwen3.5-397B-A17B A5 W4A8_MXFP unit-offset full-attention norm1 fuses to AddRmsNormDynamicMxQuant + gamma_shift
    c_q35, p_q35 = _compile_and_predict(
        sim.SimulationSpec(
            model="qwen3.5-397b-a17b", hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=8),
            parallel=sim.ParallelSpec(dp=8, tp=1, ep=8),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
            opt=sim.OptimizationSpec(quant="w4a8_mxfp", graph_capture="full"),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=64),
            expert=sim.ExpertOverrides(layers=4), admission_tier="counterfactual_hypothesis",
        ),
        sim.DecodeRequest(bs=16, ctx=2048),
    )
    assert p_q35.span_ns > 0 and c_q35.physical_plan is not None
    q35_exp = Counter(e for k in dict(c_q35.physical_plan.kernels_by_rank)[0] for e in k.abi_binding.device_kernel_expansion)
    assert q35_exp["AddRmsNormDynamicMxQuant"] == 1
    assert q35_exp["AddRmsNorm"] == 7

    # 3. Gemma-4-26B-A4B MC2 staged GeGLU Slice runs at capacity rows (32,1408)->(32,704) & Index declares (128,) scale input
    c_g4, p_g4 = _compile_and_predict(
        sim.SimulationSpec(
            model="gemma-4-26b-a4b", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
            parallel=sim.ParallelSpec(dp=1, tp=4, ep=4),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
            opt=sim.OptimizationSpec(quant="bf16", graph_capture="full"),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=64),
            expert=sim.ExpertOverrides(layers=2), admission_tier="counterfactual_hypothesis",
        ),
        sim.DecodeRequest(bs=1, ctx=4096),
    )
    assert p_g4.span_ns > 0 and c_g4.physical_plan is not None
    g4_r0 = dict(c_g4.physical_plan.kernels_by_rank)[0]
    g4_slices = [k for k in g4_r0 if "s0.l0.expert_swiglu" in k.occurrence_key[3] and "Slice" in k.abi_binding.device_kernel_expansion]
    assert len(g4_slices) == 2
    assert all(k.inputs[0].physical_shape == (32, 1408) and k.outputs[0].physical_shape == (32, 704) for k in g4_slices)
    g4_gelu = next(k for k in g4_r0 if k.occurrence_key[3] == "s0.l0.expert_swiglu_gelu")
    assert g4_gelu.inputs[0].physical_shape == (32, 704) and g4_gelu.outputs[0].physical_shape == (32, 704)
    idx_node = next(n for n in _logical_nodes(c_g4) if n.op_id == "s0.l0.router_gather_expert_scale")
    assert idx_node.logical_inputs[0].shape == (128,)
    assert idx_node.logical_outputs[0].shape == (1, 8)


def test_w2j_gemma4_geglu_mc2_capacity_and_q30b_sp_shard_pad() -> None:
    """Zero-mock regressions for Gemma-4 MC2 GeGLU group_rows sum and Qwen3-30B moe_sp_shard pad."""
    # 1. Gemma-4-26B-A4B MC2 staged (force_eplb) keeps active group_rows sum while publishing capacity rows.
    for quant in ("bf16", "w8a8_dynamic"):
        c_g4, p_g4 = _compile_and_predict(
            sim.SimulationSpec(
                model="gemma-4-26b-a4b",
                hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
                parallel=sim.ParallelSpec(dp=2, tp=2, ep=4),
                env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
                opt=sim.OptimizationSpec(quant=quant, flashcomm1=True, force_eplb=True),
                workload=sim.WorkloadSpec(block_size=128, max_num_seqs=64),
                expert=sim.ExpertOverrides(layers=2),
                admission_tier="counterfactual_hypothesis",
            ),
            sim.DecodeRequest(bs=4, ctx=4096),
        )
        assert p_g4.span_ns > 0 and c_g4.physical_plan is not None
        c_g4.physical_plan.validate_executable_abis()
        assert c_g4.physical_plan.verify_work_conservation().value.is_clean
        up_node = next(n for n in _logical_nodes(c_g4) if n.op_id == "s0.l0.expert_up")
        down_node = next(n for n in _logical_nodes(c_g4) if n.op_id == "s0.l0.expert_down")
        assert up_node.execution.matrix.present and down_node.execution.matrix.present
        assert up_node.execution.matrix.value.matrix_capacity_rows.value == 64
        assert down_node.execution.matrix.value.matrix_capacity_rows.value == 64
        down_k = next(k for k in dict(c_g4.physical_plan.kernels_by_rank)[0] if k.occurrence_key[3] == "s0.l0.expert_down")
        assert isinstance(down_k.spec, sim.ir.leaf_specs.MatrixKernelSpec) and down_k.spec.grouped.present
        assert sum(down_k.spec.grouped.value.group_rows) == down_node.execution.matrix.value.matrix_shape.value[0] == 16

    # 2. Qwen3-30B-A3B flashcomm1 moe_sp_shard with bs % tp != 0 (bs=2, tp=4) publishes root_storage_shape=(4, hidden)
    #    and expands cleanly to ("MemSet", "PadV3") without vector_pad_source_outside_output.
    for bs in (1, 2, 3):
        c_q30, p_q30 = _compile_and_predict(
            sim.SimulationSpec(
                model="qwen3-30b-a3b",
                hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
                parallel=sim.ParallelSpec(dp=1, tp=4, ep=4, sp=True),
                env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
                opt=sim.OptimizationSpec(quant="w8a8_dynamic", flashcomm1=True),
                workload=sim.WorkloadSpec(block_size=128, max_num_seqs=64),
                expert=sim.ExpertOverrides(layers=2),
                admission_tier="counterfactual_hypothesis",
            ),
            sim.DecodeRequest(bs=bs, ctx=4096),
        )
        assert p_q30.span_ns > 0 and c_q30.physical_plan is not None
        c_q30.physical_plan.validate_executable_abis()
        assert c_q30.physical_plan.verify_work_conservation().value.is_clean
        shard_n = next(n for n in _logical_nodes(c_q30) if n.op_id == "s0.l0.moe_sp_shard")
        assert shard_n.ports.target_layout.present
        assert shard_n.ports.target_layout.value.storage_shape.value == (4, 2048)
        assert shard_n.logical_attrs.root_storage_shape.value == (4, 2048)
        shard_k = next(k for k in dict(c_q30.physical_plan.kernels_by_rank)[0] if k.occurrence_key[3] == "s0.l0.moe_sp_shard")
        assert shard_k.abi_binding.device_kernel_expansion == ("MemSet", "PadV3")


def test_w2j_a3_bf16_force_eplb_no_spurious_dfc_and_step_models_no_muls_add() -> None:
    """Zero-mock regressions: force_eplb A3 BF16 stays staged MC2 (no DFC); supports_torch_compile=False skips muls_add."""
    from collections import Counter

    # 1. A3 BF16 force_eplb without explicit fused_mc2 uses MoeDistributeDispatchV2/CombineV2, NOT DispatchFFNCombineBF16.
    for model in ("glm-4.5", "qwen3-30b-a3b"):
        c_eplb, p_eplb = _compile_and_predict(
            sim.SimulationSpec(
                model=model,
                hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=8),
                parallel=sim.ParallelSpec(dp=2, tp=4, ep=8),
                env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
                opt=sim.OptimizationSpec(quant="bf16", force_eplb=True),
                workload=sim.WorkloadSpec(block_size=128, max_num_seqs=64),
                expert=sim.ExpertOverrides(layers=4),
                admission_tier="counterfactual_hypothesis",
            ),
            sim.DecodeRequest(bs=16, ctx=1024),
        )
        assert p_eplb.span_ns > 0 and c_eplb.physical_plan is not None
        eplb_c = Counter(e for k in dict(c_eplb.physical_plan.kernels_by_rank)[0] for e in k.abi_binding.device_kernel_expansion)
        assert eplb_c["DispatchFFNCombineBF16"] == 0
        assert eplb_c["MoeDistributeDispatchV2"] >= 1 and eplb_c["MoeDistributeCombineV2"] >= 1

        c_exp, p_exp = _compile_and_predict(
            sim.SimulationSpec(
                model=model,
                hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=8),
                parallel=sim.ParallelSpec(dp=2, tp=4, ep=8),
                env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
                opt=sim.OptimizationSpec(quant="bf16", fused_mc2=1),
                workload=sim.WorkloadSpec(block_size=128, max_num_seqs=64),
                expert=sim.ExpertOverrides(layers=4),
                admission_tier="counterfactual_hypothesis",
            ),
            sim.DecodeRequest(bs=16, ctx=1024),
        )
        assert p_exp.span_ns > 0 and c_exp.physical_plan is not None
        exp_c = Counter(e for k in dict(c_exp.physical_plan.kernels_by_rank)[0] for e in k.abi_binding.device_kernel_expansion)
        assert exp_c["DispatchFFNCombineBF16"] >= 1

    # 2. Models with supports_torch_compile=False (step-3.5-flash, step-5-preview) emit Add, never muls_add_kernel.
    for model in ("step-3.5-flash", "step-5-preview"):
        c_st, p_st = _compile_and_predict(
            sim.SimulationSpec(
                model=model,
                hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=8),
                parallel=sim.ParallelSpec(dp=2, tp=4, ep=8),
                env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
                opt=sim.OptimizationSpec(quant="bf16"),
                workload=sim.WorkloadSpec(block_size=128, max_num_seqs=64),
                expert=sim.ExpertOverrides(layers=6),
                admission_tier="counterfactual_hypothesis",
            ),
            sim.DecodeRequest(bs=8, ctx=512),
        )
        assert p_st.span_ns > 0 and c_st.physical_plan is not None
        st_c = Counter(e for k in dict(c_st.physical_plan.kernels_by_rank)[0] for e in k.abi_binding.device_kernel_expansion)
        assert st_c["muls_add_kernel"] == 0
        assert st_c["Add"] >= 12


def test_w2j_a5_gating_elided_logits_gather_live_producer() -> None:
    """Zero-mock regression: A5 allgather gating native_call tracks live router producer when logits_gather is elided."""
    c_ag, p_ag = _compile_and_predict(
        sim.SimulationSpec(
            model="qwen3-30b-a3b",
            hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
            parallel=sim.ParallelSpec(dp=1, tp=4, ep=4),
            env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
            opt=sim.OptimizationSpec(quant="bf16", moe_comm_mode="allgather"),
            workload=sim.WorkloadSpec(block_size=128, max_num_seqs=4096, max_num_batched_tokens=8192),
            expert=sim.ExpertOverrides(layers=1),
            admission_tier="counterfactual_hypothesis",
        ),
        sim.DecodeRequest(bs=4096, ctx=128),
    )
    assert p_ag.span_ns > 0 and c_ag.physical_plan is not None
    c_ag.physical_plan.validate_executable_abis()
    gating_n = next(n for n in _logical_nodes(c_ag) if n.op_id == "s0.l0.moe_gating_topk")
    assert gating_n.data_deps == ("s0.l0.router",)
    assert gating_n.execution.lowering.native_call.present
    assert gating_n.execution.lowering.native_call.value.inputs[0].producer.value.value == "s0.l0.router"
    assert gating_n.execution.lowering.native_call.value.inputs[0].shape.value[0] == 4096
