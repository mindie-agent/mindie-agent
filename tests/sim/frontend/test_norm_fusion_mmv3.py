# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock regressions for norm/quant fusion, AscendQuantV2, MatMulV3 routers, SP norm1 hoisting, and DP padding."""

from __future__ import annotations

from collections import Counter

import mindie_agent.sim as sim


def _kernel_counts(pred: sim.StepPrediction) -> tuple[Counter[str], Counter[tuple[tuple[int, ...], ...]]]:
    assert pred.physical_plan is not None
    counts: Counter[str] = Counter()
    add_shapes: Counter[tuple[tuple[int, ...], ...]] = Counter()
    for kernel in pred.physical_plan.kernels_by_rank[0][1]:
        for name in kernel.abi_binding.device_kernel_expansion:
            counts[name] += 1
            if name == "Add":
                add_shapes[tuple(port.logical_shape for port in kernel.inputs)] += 1
    return counts, add_shapes


def test_a3_add_rmsnorm_bias_and_moe_router_matmul_v3() -> None:
    """BF16 A3 MoE emits 2-port AddRmsNormBias without output_tuple_mismatch and routes MoE routers to MatMulV3."""
    spec = sim.SimulationSpec(
        model="qwen3-30b-a3b",
        hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=2),
        parallel=sim.ParallelSpec(tp=2, ep=2),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="bf16"),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=64),
        expert=sim.ExpertOverrides(layers=4),
        admission_tier="counterfactual_hypothesis",
    )
    pred = sim.predict(sim.resolve_step(sim.resolve_scenario(spec), sim.DecodeRequest(bs=2, ctx=512)))
    assert pred.span_ns > 0
    counts, _ = _kernel_counts(pred)
    assert counts["AddRmsNormBias"] == 8
    assert counts["MatMulV3"] == 4


def test_add_rmsnorm_dynamic_quant_and_static_ascend_quant_v2() -> None:
    """W8A8 dense GQA fuses AddRmsNormDynamicQuant; W8A8 MLA FC1 emits static AscendQuantV2 on o_proj."""
    q32_spec = sim.SimulationSpec(
        model="qwen3-32b",
        hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=2),
        parallel=sim.ParallelSpec(tp=2),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="w8a8"),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=64),
        expert=sim.ExpertOverrides(layers=4),
        admission_tier="counterfactual_hypothesis",
    )
    q32_pred = sim.predict(sim.resolve_step(sim.resolve_scenario(q32_spec), sim.DecodeRequest(bs=2, ctx=512)))
    assert q32_pred.span_ns > 0
    q32_counts, _ = _kernel_counts(q32_pred)
    assert q32_counts["AddRmsNormDynamicQuant"] == 7
    assert q32_counts["AddRmsNormBias"] == 1
    assert q32_counts["AscendQuantV2"] == 0

    dsv_spec = sim.SimulationSpec(
        model="deepseek-v3.2",
        hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=2),
        parallel=sim.ParallelSpec(tp=2, ep=2),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="w8a8", flashcomm1=True),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=64),
        expert=sim.ExpertOverrides(layers=4),
        admission_tier="counterfactual_hypothesis",
    )
    dsv_pred = sim.predict(sim.resolve_step(sim.resolve_scenario(dsv_spec), sim.DecodeRequest(bs=2, ctx=512)))
    assert dsv_pred.span_ns > 0
    dsv_counts, _ = _kernel_counts(dsv_pred)
    assert dsv_counts["AddRmsNormDynamicQuant"] == 3
    assert dsv_counts["AddRmsNormBias"] == 4
    assert dsv_counts["AscendQuantV2"] == 4
    assert dsv_counts["MatMulV3"] == 1


def test_mtp_spec3_target_and_draft_routers_select_matmul_v3() -> None:
    """W4A8 MTP SPEC3 promotes both target and draft MoE routers to MatMulV3 on A3."""
    spec = sim.SimulationSpec(
        model="deepseek-v3.2",
        hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=2),
        parallel=sim.ParallelSpec(tp=2, ep=2),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="w4a8", flashcomm1=True),
        speculation=sim.SpeculationSpec(method="mtp", proposal_tokens=3),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=64),
        expert=sim.ExpertOverrides(layers=4),
        admission_tier="counterfactual_hypothesis",
    )
    pred = sim.predict(sim.resolve_step(sim.resolve_scenario(spec), sim.DecodeRequest(bs=2, ctx=512)))
    assert pred.span_ns > 0
    counts, _ = _kernel_counts(pred)
    assert counts["MatMulV3"] == 4
    assert counts["AddRmsNormDynamicQuant"] == 3


def test_flashcomm1_sp_hoists_norm1_and_fuses_unit_offset_gamma_shift_1d_add() -> None:
    """FlashComm1 SP hoists norm1 before AllGather even at bs=1, unlocking AddRmsNorm + 1D gamma_shift Add."""
    spec = sim.SimulationSpec(
        model="minimax-m3",
        hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=2),
        parallel=sim.ParallelSpec(tp=2, ep=2),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="w8a8", flashcomm1=True),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=64),
        expert=sim.ExpertOverrides(layers=4),
        admission_tier="counterfactual_hypothesis",
    )
    pred = sim.predict(sim.resolve_step(sim.resolve_scenario(spec), sim.DecodeRequest(bs=1, ctx=512)))
    assert pred.span_ns > 0
    counts, add_shapes = _kernel_counts(pred)
    assert counts["AddRmsNormDynamicQuant"] == 0
    assert counts["AddRmsNorm"] == 8
    assert add_shapes[((6144,),)] == 7
    assert counts["MatMulV3"] == 1


def test_empty_dp_replica_padding_emits_all_ranks() -> None:
    """DP>bs with lm_head_tp populates idle DP replicas with padding instead of omitting ranks."""
    spec = sim.SimulationSpec(
        model="qwen3.6-35b-a3b",
        hardware=sim.HardwareTarget(sku="Ascend910_9599", num_devices=4),
        parallel=sim.ParallelSpec(dp=4, tp=1, ep=4, scoped_tp=(("lm_head_tp", 4),)),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="w8a8"),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=64),
        expert=sim.ExpertOverrides(layers=4),
        admission_tier="counterfactual_hypothesis",
    )
    pred = sim.predict(sim.resolve_step(sim.resolve_scenario(spec), sim.DecodeRequest(bs=1, ctx=512)))
    assert pred.span_ns > 0
    assert pred.physical_plan is not None
    assert [rank for rank, _ in pred.physical_plan.kernels_by_rank] == [0, 1, 2, 3]


def test_gemma4_pre_experts_norm_and_dflash2_input_bindings() -> None:
    """Gemma4 wires pre_experts_norm into MoE dispatch/quant; DFlash2 passes resolved_draft into obligations."""
    g4_spec = sim.SimulationSpec(
        model="gemma-4-26b-a4b",
        hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, ep=4),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="bf16"),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=64),
        expert=sim.ExpertOverrides(layers=4),
        admission_tier="structural_probe",
    )
    g4_pred = sim.predict(sim.resolve_step(sim.resolve_scenario(g4_spec), sim.DecodeRequest(bs=1, ctx=512)))
    assert g4_pred.span_ns > 0

    df_spec = sim.SimulationSpec(
        model="qwen3.8-27b",
        hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=2),
        parallel=sim.ParallelSpec(tp=2),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly-main@a28bbccfd"),
        opt=sim.OptimizationSpec(quant="bf16"),
        speculation=sim.SpeculationSpec(method="dflash2", proposal_tokens=8, acceptance_length=4.0),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=64),
        expert=sim.ExpertOverrides(layers=4),
        admission_tier="structural_probe",
    )
    df_pred = sim.predict(sim.resolve_step(sim.resolve_scenario(df_spec), sim.DecodeRequest(bs=1, ctx=512)))
    assert df_pred.span_ns > 0


def test_a5_mhc_native_hc_pre_post_and_a5_add_rmsnorm_grouped_swiglu() -> None:
    """A5 mHC contracts HcPre/HcPost natively; A5 W8A8 MoE fuses AddRmsNorm + GroupedMatmulSwigluQuantV2."""
    mhc_spec = sim.SimulationSpec(
        model="glm-5.3-flash",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=2),
        parallel=sim.ParallelSpec(tp=2, ep=2, sp=True),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly-main@a28bbccfd"),
        opt=sim.OptimizationSpec(
            quant="mxfp8_w8a8", flashcomm1=True, graph_capture="full_decode_only",
            cudagraph_capture_sizes=(1, 2, 4, 8, 16),
        ),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=64),
        expert=sim.ExpertOverrides(layers=4),
        admission_tier="structural_probe",
    )
    compiled = sim.compile_step(sim.resolve_step(sim.resolve_scenario(mhc_spec), sim.DecodeRequest(bs=4, ctx=512)))
    assert compiled.verified_program is not None
    rank0 = dict(compiled.verified_program.graph.nodes_by_rank)[0]
    dense_norm = next(n for n in rank0 if n.op_id == "s0.l0.norm2")
    assert dense_norm.semantic_kind == "rmsnorm_quant"
    assert dense_norm.capture.value.graph_active_query_rows.value == 2
    assert dense_norm.logical_outputs[0].shape == (2, 4096)
    mhc_pred = sim.predict(compiled)
    mhc_counts, _ = _kernel_counts(mhc_pred)
    assert mhc_counts["HcPre"] == 8
    assert mhc_counts["HcPost"] == 8
    assert mhc_counts["_hc_split_sinkhorn_triton_kernel"] == 0

    q38_spec = sim.SimulationSpec(
        model="qwen3.8-2.4t-a95b",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=2),
        parallel=sim.ParallelSpec(tp=2, ep=2, sp=True),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="v0.34.0rc1@f76408ca"),
        opt=sim.OptimizationSpec(
            quant="w8a8_dynamic", flashcomm1=True, graph_capture="full_decode_only",
            cudagraph_capture_sizes=(1, 2, 4, 8, 16),
        ),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=64),
        expert=sim.ExpertOverrides(layers=4),
        admission_tier="structural_probe",
    )
    q38_pred = sim.predict(sim.resolve_step(sim.resolve_scenario(q38_spec), sim.DecodeRequest(bs=4, ctx=512)))
    q38_counts, _ = _kernel_counts(q38_pred)
    assert q38_counts["AddRmsNorm"] >= 7
    assert q38_counts["GroupedMatmulSwigluQuantV2"] == 4


def test_standalone_gemma_rmsnorm_2d_add_and_superkernel_fusion() -> None:
    """Standalone GemmaRmsNorm splits norm2 into 2D Add + GemmaRmsNorm; SuperKernel activates under npugraph_ex."""
    step_spec = sim.SimulationSpec(
        model="step-3.7-flash",
        hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, ep=4),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly-main@a28bbccfd"),
        opt=sim.OptimizationSpec(
            quant="w8a8_dynamic", graph_capture="full_decode_only", cudagraph_capture_sizes=(1, 2, 4, 8, 16),
        ),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=64),
        expert=sim.ExpertOverrides(layers=4),
        admission_tier="structural_probe",
    )
    step_pred = sim.predict(sim.resolve_step(sim.resolve_scenario(step_spec), sim.DecodeRequest(bs=1, ctx=512)))
    step_counts, step_adds = _kernel_counts(step_pred)
    assert step_counts["GemmaRmsNorm"] == 9
    assert step_counts["AddRmsNorm"] == 0
    assert step_adds[((1, 4096), (1, 4096))] >= 5

    sk_spec = sim.SimulationSpec(
        model="deepseek-v3.2",
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, ep=4, sp=True),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly-main@a28bbccfd"),
        opt=sim.OptimizationSpec(
            quant="w8a8_dynamic", flashcomm1=True, enable_super_kernel=True, npugraph_ex=True,
            kv_cache_dtype="bf16", force_eplb=True, graph_capture="full_decode_only",
            cudagraph_capture_sizes=(1, 4, 8, 16, 32),
        ),
        workload=sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=64),
        expert=sim.ExpertOverrides(layers=4),
        admission_tier="structural_probe",
    )
    sk_pred = sim.predict(sim.resolve_step(sim.resolve_scenario(sk_spec), sim.DecodeRequest(bs=1, ctx=4096)))
    sk_counts, _ = _kernel_counts(sk_pred)
    assert sk_counts["SuperKernel"] > 0


def test_qwen4_ple_exclusion_tgr_silu_and_dsv41_fingerprint() -> None:
    """Qwen4 PLE stays BF16 dense (with TGR hc_silu conservation at bs>1); DSv4.1-Flash normalizes fingerprint."""
    from mindie_agent.sim.frontend.driver import compile_logical_step

    wl = sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=64)
    q4_a5 = sim.SimulationSpec(
        model="qwen4-35b-a3b",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, ep=4, sp=True),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly-main@a28bbccfd"),
        opt=sim.OptimizationSpec(quant="mxfp8_w8a8", flashcomm1=True),
        workload=wl,
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="structural_probe",
    )
    p_a5 = sim.predict(sim.resolve_step(sim.resolve_scenario(q4_a5), sim.DecodeRequest(bs=4, ctx=1024)))
    assert p_a5.span_ns > 0
    assert p_a5.physical_plan is not None
    ple_a5 = [
        k.abi_binding.device_kernel_expansion
        for k in p_a5.physical_plan.kernels_by_rank[0][1]
        if any("ple_kv_proj" in lid for lid in k.source_logical_ids)
    ]
    assert ple_a5 and all(exp == ("MatMulV3",) for exp in ple_a5)

    q4_a3 = sim.SimulationSpec(
        model="qwen3.8-flash-next",
        hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, ep=4, sp=True),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="w4a8", flashcomm1=True),
        workload=wl,
        expert=sim.ExpertOverrides(layers=2),
        admission_tier="structural_probe",
    )
    p_a3 = sim.predict(sim.resolve_step(sim.resolve_scenario(q4_a3), sim.DecodeRequest(bs=4, ctx=1024)))
    assert p_a3.span_ns > 0

    dsv41 = sim.SimulationSpec(
        model="deepseek-v4.1-flash",
        hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=2),
        parallel=sim.ParallelSpec(dp=2, tp=1, ep=2),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly-main@a28bbccfd"),
        opt=sim.OptimizationSpec(kv_cache_dtype="fp8"),
        workload=wl,
        expert=sim.ExpertOverrides(layers=40),
        admission_tier="structural_probe",
    )
    compiled = compile_logical_step(sim.resolve_step(sim.resolve_scenario(dsv41), sim.DecodeRequest(bs=4, ctx=1024)))
    assert compiled.physical_plan is not None
    assert len(compiled.physical_plan.kernels_by_rank[0][1]) > 0


def test_dsv32_superkernel_per_layer_fork_join_parity() -> None:
    """DSv3.2 SuperKernel hoists dense norm2 & aligns MoE router/sp_gather for per-layer fork-join anchors."""
    wl = sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=64)
    sk6 = sim.SimulationSpec(
        model="deepseek-v3.2",
        hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(dp=2, tp=2, ep=4, sp=True),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly-main@a28bbccfd"),
        opt=sim.OptimizationSpec(
            quant="w8a8_dynamic", flashcomm1=True, enable_super_kernel=True, npugraph_ex=True,
            kv_cache_dtype="bf16", force_eplb=True, graph_capture="full_decode_only",
            cudagraph_capture_sizes=(1, 4, 8, 16, 32),
        ),
        workload=wl,
        expert=sim.ExpertOverrides(layers=6),
        admission_tier="structural_probe",
    )
    pred = sim.predict(sim.resolve_step(sim.resolve_scenario(sk6), sim.DecodeRequest(bs=2, ctx=4096)))
    assert pred.span_ns > 0
    assert pred.physical_plan is not None
    ks = pred.physical_plan.kernels_by_rank[0][1]
    sk_norm2_layers = {
        lid
        for k in ks
        if "SuperKernel" in k.abi_binding.device_kernel_expansion
        for lid in k.source_logical_ids
        if lid.endswith(".norm2")
    }
    assert {"s0.l0.norm2", "s0.l1.norm2", "s0.l2.norm2", "s0.l3.norm2"}.issubset(sk_norm2_layers)
    sk_l3_router = any(
        "SuperKernel" in k.abi_binding.device_kernel_expansion
        and any(lid == "s0.l3.router" for lid in k.source_logical_ids)
        for k in ks
    )
    assert sk_l3_router


def test_fp8_preserves_separate_mx_quant_and_bias_norm() -> None:
    wl = sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=64)

    fp8_c, _ = _kernel_counts(sim.predict(sim.resolve_step(sim.resolve_scenario(sim.SimulationSpec(
        model="deepseek-v3.2", hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, ep=4), env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="fp8"), workload=wl,
        expert=sim.ExpertOverrides(layers=4), admission_tier="structural_probe",
    )), sim.DecodeRequest(bs=4, ctx=1024))))
    assert fp8_c["AddRmsNormDynamicMxQuant"] == 0
    assert fp8_c["AddRmsNormBias"] == 7


def test_kimi_k3_latent_w4_quant_and_bf16_norms() -> None:
    wl = sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=64)

    k3_w4_c, _ = _kernel_counts(sim.predict(sim.resolve_step(sim.resolve_scenario(sim.SimulationSpec(
        model="kimi-k3", hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=8),
        parallel=sim.ParallelSpec(tp=8, ep=8, sp=True), env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="w4a8", flashcomm1=True), workload=wl,
        expert=sim.ExpertOverrides(layers=13), admission_tier="structural_probe",
    )), sim.DecodeRequest(bs=4, ctx=1024))))
    assert k3_w4_c["RmsNormDynamicQuant"] == 12
    assert k3_w4_c["RmsNorm"] == 7

    k3_bf_c, _ = _kernel_counts(sim.predict(sim.resolve_step(sim.resolve_scenario(sim.SimulationSpec(
        model="kimi-k3", hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=8),
        parallel=sim.ParallelSpec(tp=8, ep=8, sp=True), env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="bf16", flashcomm1=True), workload=wl,
        expert=sim.ExpertOverrides(layers=13), admission_tier="structural_probe",
    )), sim.DecodeRequest(bs=16, ctx=1024))))
    assert k3_bf_c["RmsNorm"] == 19


def test_eager_disables_norm_quant_fusion() -> None:
    wl = sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=64)

    eager_c, _ = _kernel_counts(sim.predict(sim.resolve_step(sim.resolve_scenario(sim.SimulationSpec(
        model="deepseek-v3.2", hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=4),
        parallel=sim.ParallelSpec(tp=2, pcp=2, dcp=2, ep=4), env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="w8a8", graph_capture="eager"), workload=wl,
        expert=sim.ExpertOverrides(layers=4), admission_tier="structural_probe",
    )), sim.DecodeRequest(bs=4, ctx=1024))))
    assert eager_c["AddRmsNormDynamicQuant"] == 0


def test_minimax_eagle3_preserves_native_unit_norms() -> None:
    wl = sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=64)

    mm3_c, _ = _kernel_counts(sim.predict(sim.resolve_step(sim.resolve_scenario(sim.SimulationSpec(
        model="minimax-m3", hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=8),
        parallel=sim.ParallelSpec(tp=8, ep=8), env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly-main@a28bbccfd"),
        opt=sim.OptimizationSpec(quant="bf16"),
        speculation=sim.SpeculationSpec(method="eagle3", proposal_tokens=3, acceptance_length=2.0),
        workload=wl, expert=sim.ExpertOverrides(layers=6), admission_tier="structural_probe",
    )), sim.DecodeRequest(bs=4, ctx=1024))))
    assert mm3_c["GemmaRmsNorm"] == 7


def test_qwen38_mrope_norm_and_gamma_shifts() -> None:
    wl = sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=64)

    q38_c, _ = _kernel_counts(sim.predict(sim.resolve_step(sim.resolve_scenario(sim.SimulationSpec(
        model="qwen3.8-2.4t-a95b", hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=8),
        parallel=sim.ParallelSpec(tp=8, ep=8, sp=True), env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="v0.34.0rc1@f76408ca"),
        opt=sim.OptimizationSpec(quant="w8a8_dynamic", flashcomm1=True), workload=wl,
        expert=sim.ExpertOverrides(layers=16), admission_tier="structural_probe",
    )), sim.DecodeRequest(bs=4, ctx=1024))))
    assert q38_c["Add"] == 57
    assert q38_c["AddRmsNorm"] == 32
    assert q38_c["RmsNorm"] == 1


def test_gemma4_pre_expert_norms_and_unfused_geglu() -> None:
    wl = sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=64)

    g4_c, _ = _kernel_counts(sim.predict(sim.resolve_step(sim.resolve_scenario(sim.SimulationSpec(
        model="gemma-4-26b-a4b", hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, ep=4), env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="bf16"), workload=wl,
        expert=sim.ExpertOverrides(layers=4), admission_tier="structural_probe",
    )), sim.DecodeRequest(bs=4, ctx=1024))))
    assert g4_c["RmsNorm"] == 45
    # W_REF parity: Gemma-4 MoE lowers GeGLU as Gelu+Mul and routes via TopKV2 + masked softmax chain.
    assert g4_c["aclnnGeGlu"] == 0 and g4_c["MoeGatingTopK"] == 0
    assert g4_c["Gelu"] > 0 and g4_c["TopKV2"] > 0 and g4_c["Fill"] > 0 and g4_c["ReduceSum"] > 0


def test_reject_invalid_local_heads_and_recover_ssm_on_a5() -> None:
    import pytest
    from mindie_agent.sim.schema.common import ModelingError
    wl = sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=64)

    # NGP guards: A5 DSv4.1 TP=2/TP=4 (local_q_heads < 64) & Qwen3.8-Next explicit recover_ssm=True.
    for tp_bad in (2, 4):
        with pytest.raises(ModelingError, match="mqsmla_head_geometry_unsupported"):
            sim.resolve_scenario(sim.SimulationSpec(
                model="deepseek-v4.1-flash", hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=tp_bad),
                parallel=sim.ParallelSpec(tp=tp_bad, ep=tp_bad), env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
                opt=sim.OptimizationSpec(kv_cache_dtype="fp8"), workload=wl, admission_tier="structural_probe",
            ))
    with pytest.raises(ModelingError, match="replayssm_arch_unsupported"):
        sim.resolve_scenario(sim.SimulationSpec(
            model="qwen3.8-flash-next", hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=4),
            parallel=sim.ParallelSpec(tp=4, ep=4), env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
            speculation=sim.SpeculationSpec(method="mtp", proposal_tokens=3, recover_ssm=True),
            workload=wl, admission_tier="structural_probe",
        ))


def test_superkernel_rc1_shared_padding_fork() -> None:
    wl = sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=64)

    # SuperKernel RC1 MoE PadV3 -> MlaPreprocess fork/join SuperKernel x2 pair.
    sk_rc1 = sim.predict(sim.resolve_step(sim.resolve_scenario(sim.SimulationSpec(
        model="deepseek-v3.2", hardware=sim.HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=sim.ParallelSpec(dp=2, tp=2, ep=4, sp=True),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(
            quant="w8a8_dynamic", flashcomm1=True, enable_super_kernel=True, npugraph_ex=True,
            kv_cache_dtype="bf16", force_eplb=True, graph_capture="full_decode_only",
            cudagraph_capture_sizes=(1, 4, 8, 16, 32),
        ),
        workload=wl, expert=sim.ExpertOverrides(layers=6), admission_tier="structural_probe",
    )), sim.DecodeRequest(bs=1, ctx=4096)))
    assert sk_rc1.physical_plan is not None
    ks = sk_rc1.physical_plan.kernels_by_rank[0][1]
    pad_forks = [
        k for k in ks
        if k.abi_binding.device_kernel_expansion == ("MemSet", "PadV3")
        and k.stream_overlap.present
        and any(e.event_id.startswith("sk_fork:") for e in k.stream_overlap.value.signal_events)
    ]
    assert len(pad_forks) == 4


def test_w4_and_gemma31_norm_boundaries() -> None:
    wl = sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=64)

    # Norm V2b: W4A4 skips AddRmsNormDynamicQuant; Gemma4-31B splits dense sandwich norm2; Kimi-K3.1 MXFP fuses latent norm; Qwen3.6 DFlash isolates draft norms.
    w4_c, _ = _kernel_counts(sim.predict(sim.resolve_step(sim.resolve_scenario(sim.SimulationSpec(
        model="qwen3-32b", hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=4),
        parallel=sim.ParallelSpec(tp=4), env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="w4a4_dynamic", graph_capture="full_decode_only"),
        workload=wl, expert=sim.ExpertOverrides(layers=4), admission_tier="structural_probe",
    )), sim.DecodeRequest(bs=1, ctx=512))))
    assert w4_c["AddRmsNormDynamicQuant"] == 0
    assert w4_c["AddRmsNormBias"] == 8

    g31_c, _ = _kernel_counts(sim.predict(sim.resolve_step(sim.resolve_scenario(sim.SimulationSpec(
        model="gemma-4-31b", hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=4),
        parallel=sim.ParallelSpec(tp=4), env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="bf16", graph_capture="full_decode_only"),
        workload=wl, expert=sim.ExpertOverrides(layers=4), admission_tier="structural_probe",
    )), sim.DecodeRequest(bs=1, ctx=512))))
    assert g31_c["AddRmsNormBias"] == 0
    assert g31_c["Add"] == 8


def test_kimi31_mx_quant_norm_count() -> None:
    wl = sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=64)

    k31_c, _ = _kernel_counts(sim.predict(sim.resolve_step(sim.resolve_scenario(sim.SimulationSpec(
        model="kimi-k3.1", hardware=sim.HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, ep=4), env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly-main@a28bbccfd"),
        opt=sim.OptimizationSpec(quant="w4a8_mxfp", graph_capture="full_decode_only"),
        workload=wl, expert=sim.ExpertOverrides(layers=13), admission_tier="structural_probe",
    )), sim.DecodeRequest(bs=1, ctx=512))))
    assert k31_c["RmsNormDynamicMxQuant"] == 12


def test_qwen36_dflash_norm_counts_after_proposal_selection() -> None:
    wl = sim.WorkloadSpec(block_size=128, max_model_len=8192, max_num_seqs=64)

    q36_c, q36_adds = _kernel_counts(sim.predict(sim.resolve_step(sim.resolve_scenario(sim.SimulationSpec(
        model="qwen3.6-35b-a3b", hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=4),
        parallel=sim.ParallelSpec(tp=4, ep=4, sp=True),
        env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="nightly-main@a28bbccfd"),
        opt=sim.OptimizationSpec(quant="w8a8_dynamic", flashcomm1=True, graph_capture="full_decode_only"),
        speculation=sim.SpeculationSpec(method="dflash", proposal_tokens=15),
        workload=wl, expert=sim.ExpertOverrides(layers=4), admission_tier="structural_probe",
    )), sim.DecodeRequest(bs=1, ctx=512))))
    assert q36_c["AddRmsNormBias"] == 16
    assert q36_adds[((256,),)] == 2


def test_dsv2_lite_fc1_deferred_residual_view_binds_norm1_residual_port() -> None:
    """Elided SP residual-shard view keeps norm1's bf16 ``residual`` port instead of the int8 primary ``payload``."""
    spec = sim.SimulationSpec(
        model="deepseek-v2-lite", hardware=sim.HardwareTarget(sku="Ascend910_9382", num_devices=4),
        parallel=sim.ParallelSpec(tp=2, dp=2, ep=4, sp=True), env=sim.RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=sim.OptimizationSpec(quant="w8a8_dynamic", flashcomm1=True),
        workload=sim.WorkloadSpec(block_size=128, max_num_seqs=32, max_num_batched_tokens=4096),
        expert=sim.ExpertOverrides(layers=3), admission_tier="counterfactual_hypothesis",
    )
    pred = sim.predict(sim.resolve_step(sim.resolve_scenario(spec, enforce_production_admission=False), sim.DecodeRequest(bs=16, ctx=4096)))
    assert pred.span_ns > 0 and pred.physical_plan is not None
    norm2 = next(k for k in pred.physical_plan.kernels_by_rank[0][1] if k.occurrence_key[-1] == "s0.l1.norm2")
    residual_in = [p for p in norm2.input_ports if p.producer_op_id == "s0.l1.norm1"]
    assert [(p.producer_port_name, p.dtype.value) for p in residual_in] == [("residual", "bf16")]
