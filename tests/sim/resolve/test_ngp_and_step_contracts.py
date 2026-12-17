# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Targeted regression tests for spec/resolve/NGP/ABI/step contracts."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from mindie_agent.sim.agent import compile_step
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.resolve.step import resolve_step_request
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.spec import (
    DecodeRequest,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    RuntimeEnv,
    SimulationSpec,
    SpeculationSpec,
    WorkloadSpec,
    from_launch,
)
from mindie_agent.sim.spec.codec import spec_from_dict, spec_to_dict
from mindie_agent.sim.spec.diagnostics import SimDiagnosticError


def test_empty_cudagraph_capture_sizes_valid_and_disables_capture() -> None:
    """Empty cudagraph_capture_sizes=[]/() is valid and forces eager capture without pp_layer_partition error."""
    hw = HardwareTarget(sku="Ascend910_9382", num_devices=4)
    cli_spec, _ = from_launch(
        ["vllm", "serve", "kimi-k3.1", "--compilation-config", '{"cudagraph_capture_sizes": []}'],
        hardware=hw,
        admission_tier="structural_probe",
    )
    assert cli_spec.opt.cudagraph_capture_sizes == ()

    json_spec, _ = from_launch(
        {"model": "kimi-k3.1", "cudagraph_capture_sizes": []},
        hardware=hw,
        admission_tier="structural_probe",
    )
    assert json_spec.opt.cudagraph_capture_sizes == ()

    scenario = resolve_scenario(
        cli_spec.with_parallel(tp=2, pcp=2, ep=4).with_expert(layers=4),
    )
    assert scenario.capture.capture_mode == "eager"
    assert scenario.capture.decode_capture_buckets == ()
    assert any(n.rule_id == "CAPTURE_EMPTY_SIZES_EAGER" for n in scenario.receipt.normalizations)

    step = resolve_step(scenario, DecodeRequest(bs=1, ctx=512))
    assert step.capture_bucket == 0
    assert step.padded_tokens == 1


def test_quant_recipe_aliases_dsv4_fp8_and_modelopt_mxfp8() -> None:
    """HF deepseek_v4_fp8 and modelopt_mxfp8 recipes validate and normalize cleanly on A5."""
    dsv4 = resolve_scenario(
        SimulationSpec(
            model="deepseek-v4.1-flash",
            hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=8),
            parallel=ParallelSpec(tp=1, dp=8, ep=8),
            opt=OptimizationSpec(quant="deepseek_v4_fp8", kv_cache_dtype="fp8_e4m3"),
            admission_tier="structural_probe",
        ).with_expert(layers=4)
    )
    assert dsv4.quant.quant_method == "mxfp8_mxfp4"
    assert dsv4.quant.expert_weight_dtype == "mxfp4"
    assert any(n.rule_id == "QUANT_RECIPE_ALIAS" for n in dsv4.receipt.normalizations)

    mopt = resolve_scenario(
        SimulationSpec(
            model="qwen3-32b",
            hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=2),
            parallel=ParallelSpec(tp=2),
            opt=OptimizationSpec(quant="modelopt_mxfp8"),
            admission_tier="structural_probe",
        ).with_expert(layers=4)
    )
    assert mopt.quant.quant_method == "mxfp8"
    assert mopt.quant.weight_dtype == "mxfp8"
    compiled = compile_step(resolve_step(mopt, DecodeRequest(bs=4, ctx=512)))
    assert compiled.physical_plan is not None
    assert len(compiled.physical_plan.kernels_by_rank[0][1]) > 0


def test_ngp_w4a16_fgtp_recoverssm_recompute_and_ngp17() -> None:
    """All resolver-level NGP contracts emit their canonical rejection codes/messages."""
    # 1. W4A16 emits model_quant_method_unsupported:w4a16
    for model_key, layers in (("gemma-4-31b", 6), ("qwen3-0.6b", 4)):
        spec = SimulationSpec(
            model=model_key,
            hardware=HardwareTarget(sku="Ascend910_9362", num_devices=2),
            parallel=ParallelSpec(tp=2),
            opt=OptimizationSpec(quant="w4a16"),
            admission_tier="structural_probe",
        ).with_expert(layers=layers)
        with pytest.raises(ModelingError, match="model_quant_method_unsupported:w4a16"):
            resolve_scenario(spec)

    # 2. FGTP DP divisibility emits fine_grained_tp_not_divisor_of_stage
    fgtp_div = SimulationSpec(
        model="kimi-k3.1",
        hardware=HardwareTarget(sku="Ascend910_9382", num_devices=3),
        parallel=ParallelSpec(dp=3, scoped_tp=(("lmhead_tp", 2),)),
        admission_tier="structural_probe",
    ).with_expert(layers=13)
    with pytest.raises(SimDiagnosticError, match="fine_grained_tp_not_divisor_of_stage"):
        resolve_scenario(fgtp_div)

    # 3. GDN recover_ssm + AscendStoreConnector (memcache) rejected with kv_connector error
    rec_memcache = SimulationSpec(
        model="qwen3.6-35b-a3b",
        hardware=HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=ParallelSpec(tp=4, ep=4, sp=True),
        opt=OptimizationSpec(quant="w8a8_dynamic", flashcomm1=True, force_eplb=True),
        speculation=SpeculationSpec(method="ngram", proposal_tokens=3, recover_ssm=True),
        workload=WorkloadSpec(pd_kv_transfer="AscendStoreConnector", prefix_cache=True),
        admission_tier="structural_probe",
    ).with_expert(layers=4)
    with pytest.raises(ModelingError, match="kv_connector"):
        resolve_scenario(rec_memcache)

    # 4. recompute_scheduler_enable=True in colocated / PD-mixed mode rejected
    recomp_spec, _ = from_launch(
        {"model": "qwen3.6-35b-a3b", "tp": 4, "ep": 4, "recompute_scheduler_enable": True},
        hardware=HardwareTarget(sku="Ascend910_9382", num_devices=4),
        admission_tier="structural_probe",
    )
    assert recomp_spec.workload.recompute_scheduler_enable is True
    assert spec_from_dict(spec_to_dict(recomp_spec)).workload.recompute_scheduler_enable is True
    with pytest.raises(ModelingError, match="recompute_scheduler_enable_requires_pd_decode"):
        resolve_scenario(recomp_spec.with_parallel(tp=4, ep=4).with_expert(layers=4))

    # 5. Body FGTP (oproj/mlp tp=4) in colocated graph mode requires recompute_scheduler_enable=true
    fgtp_body = SimulationSpec(
        model="qwen3.8-2.4t-a95b",
        hardware=HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=ParallelSpec(
            dp=4,
            tp=1,
            ep=4,
            shared_expert_dp=True,
            scoped_tp=(("o_proj_tp", 4), ("mlp_tp", 4), ("lmhead_tp", 4), ("embed_tp", 4)),
        ),
        opt=OptimizationSpec(quant="w8a8_dynamic", force_eplb=True),
        admission_tier="structural_probe",
    ).with_expert(layers=4, n_routed_experts=64)
    with pytest.raises(ModelingError, match="recompute_scheduler_enable=true"):
        resolve_scenario(fgtp_body)

    # 6. NGP#17: RC1 TP8 sharded shared expert lastdim=160 not multiple of 64
    ngp17 = SimulationSpec(
        model="qwen3.8-flash-next",
        hardware=HardwareTarget(sku="Ascend910_9362", num_devices=8),
        parallel=ParallelSpec(tp=8, ep=8, sp=True),
        env=RuntimeEnv(stack="vllm_ascend", stack_pin="rc1"),
        opt=OptimizationSpec(quant="w8a8_dynamic", flashcomm1=True),
        admission_tier="structural_probe",
    ).with_expert(layers=4, n_routed_experts=64)
    with pytest.raises(ModelingError, match="NGP#17"):
        resolve_scenario(ngp17)


def test_gdn_vs_kda_gated_rmsnorm_abi_symbols() -> None:
    """GDN linear_output_norm_gate binds _layer_norm_fwd_1pass_kernel_npu while KDA binds layer_norm_gated_fwd_kernel."""
    gdn_scen = resolve_scenario(
        SimulationSpec(
            model="qwen3.6-35b-a3b",
            hardware=HardwareTarget(sku="Ascend910_9362", num_devices=4),
            parallel=ParallelSpec(tp=4, ep=4),
            opt=OptimizationSpec(quant="w8a8_dynamic"),
            admission_tier="structural_probe",
        ).with_expert(layers=4)
    )
    gdn_plan = compile_step(resolve_step(gdn_scen, DecodeRequest(bs=1, ctx=1024)))
    assert gdn_plan.physical_plan is not None
    gdn_syms = [
        k.abi_binding.aclnn_symbol
        for r, ks in gdn_plan.physical_plan.kernels_by_rank
        if r == 0
        for k in ks
        if "linear_output_norm_gate" in k.occurrence_key[3]
    ]
    assert gdn_syms and all(sym == "_layer_norm_fwd_1pass_kernel_npu" for sym in gdn_syms)

    kda_scen = resolve_scenario(
        SimulationSpec(
            model="glm-5.3-flash",
            hardware=HardwareTarget(sku="Ascend910_9382", num_devices=4),
            parallel=ParallelSpec(tp=4, ep=4),
            opt=OptimizationSpec(quant="w8a8_dynamic"),
            admission_tier="structural_probe",
        ).with_expert(layers=4)
    )
    kda_plan = compile_step(resolve_step(kda_scen, DecodeRequest(bs=1, ctx=1024)))
    assert kda_plan.physical_plan is not None
    kda_syms = [
        k.abi_binding.aclnn_symbol
        for r, ks in kda_plan.physical_plan.kernels_by_rank
        if r == 0
        for k in ks
        if "linear_output_norm_gate" in k.occurrence_key[3]
    ]
    assert kda_syms and all(sym == "layer_norm_gated_fwd_kernel" for sym in kda_syms)


def test_explicit_capture_sizes_dp_replica_batch_and_eagle3_companion() -> None:
    """Explicit capture sizes pad tokens, DP>1 scalar bs replicates per DP rank, and h=3072 EAGLE3 binds."""
    scen = resolve_scenario(
        SimulationSpec(
            model="glm-5",
            hardware=HardwareTarget(sku="Ascend910_9382", num_devices=4),
            parallel=ParallelSpec(tp=2, dp=2, ep=4, sp=True),
            opt=OptimizationSpec(quant="w8a8_dynamic", flashcomm1=True, cudagraph_capture_sizes=(2, 4, 8)),
            admission_tier="structural_probe",
        ).with_expert(layers=4)
    )
    assert scen.capture.decode_capture_buckets == (2, 4, 8)
    step1 = resolve_step(scen, DecodeRequest(bs=1, ctx=4096))
    assert step1.padded_tokens == 2 and step1.capture_bucket == 2

    step4 = resolve_step(scen, DecodeRequest(bs=4, ctx=4096))
    step_request = resolve_step_request(step4)
    assert {r: len(vs) for r, vs in dict(step_request.requests_by_replica).items()} == {0: 4, 1: 4}
    assert step_request.sequences == (4, 4)

    mm = resolve_scenario(
        SimulationSpec(
            model="minimax-m2",
            hardware=HardwareTarget(sku="Ascend910_9382", num_devices=4),
            parallel=ParallelSpec(tp=4, ep=4),
            opt=OptimizationSpec(quant="bf16"),
            speculation=SpeculationSpec(method="eagle3", proposal_tokens=3),
            admission_tier="structural_probe",
        ).with_expert(layers=4)
    )
    mm_compiled = compile_step(resolve_step(mm, DecodeRequest(bs=1, ctx=1024)))
    assert mm_compiled.physical_plan is not None
    assert len(mm_compiled.physical_plan.kernels_by_rank[0][1]) > 0


def test_b6_unified_model_resolution_and_unsupported_combinations(tmp_path: Path) -> None:
    """Builtin, HF path/dir, with_model(dict), builtin+with_model_config, and ExpertOverrides share one entry point."""
    hf_cfg: dict[str, object] = {
        "architectures": ["Qwen3MoeForCausalLM"],
        "model_type": "qwen3_moe",
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "moe_intermediate_size": 768,
        "num_attention_heads": 32,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "num_experts": 128,
        "num_experts_per_tok": 4,
        "num_hidden_layers": 2,
        "decoder_sparse_step": 1,
        "norm_topk_prob": True,
        "rms_norm_eps": 1e-6,
        "vocab_size": 151936,
        "max_position_embeddings": 40960,
        "torch_dtype": "bfloat16",
    }
    model_dir = tmp_path / "qwen3_custom"
    model_dir.mkdir()
    cfg_path = model_dir / "config.json"
    cfg_path.write_text(json.dumps(hf_cfg), encoding="utf-8")

    base = SimulationSpec(
        model="qwen3-30b-a3b",
        hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=ParallelSpec(tp=4, ep=4),
        opt=OptimizationSpec(quant="bf16", graph_capture="eager"),
        workload=WorkloadSpec(block_size=128, max_num_seqs=64),
        admission_tier="structural_probe",
    )
    for label, spec in (
        ("with_model_config", base.with_model_config(hf_cfg)),
        ("with_model_config_ascend_quant", base.with_model_config(hf_cfg).with_opt(quant="ascend")),
        ("with_model_dict", base.with_model(hf_cfg)),
        ("hf_file_path", base.with_model(str(cfg_path))),
        ("hf_dir_path", base.with_model(str(model_dir))),
        ("expert_overrides", base.with_expert(layers=2, num_experts_per_tok=4)),
    ):
        sc = resolve_scenario(spec)
        assert sc.model_spec.layers == 2, label
        assert sc.model_spec.top_k == 4, label
        assert all(lp.top_k == 4 for lp in sc.model_spec.layer_plans), label

    # Inline model_config + ExpertOverrides compose authoritatively.
    inline_exp = resolve_scenario(base.with_model(hf_cfg).with_expert(layers=3, num_experts_per_tok=2))
    assert inline_exp.model_spec.layers == 3
    assert inline_exp.model_spec.top_k == 2
    from mindie_agent.sim.resolve.deployment import resolve_deployment

    kv_abis = resolve_deployment(inline_exp).contract.quant_plan.kv_cache_abi
    assert [entry.native_layer for entry in kv_abis] == [0, 1, 2]
    assert len({entry.producer_key for entry in kv_abis}) == 3

    # Dense -> MoE promotion via ExpertOverrides works when n_routed_experts & num_experts_per_tok are provided.
    dense_base = SimulationSpec(
        model="qwen3-32b",
        hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=ParallelSpec(tp=4, ep=4),
        opt=OptimizationSpec(quant="bf16", graph_capture="eager"),
        admission_tier="structural_probe",
    )
    promoted = resolve_scenario(
        dense_base.with_expert(layers=2, promote_dense_to_moe=True, n_routed_experts=16, num_experts_per_tok=2)
    )
    assert promoted.model_traits.is_moe is True
    assert promoted.model_spec.num_experts == 16
    assert promoted.model_spec.top_k == 2

    # Identical HF path + inline model_config succeeds; conflicting combinations raise SimDiagnosticError.
    same_path_inline = resolve_scenario(base.with_model(str(cfg_path)).with_model_config(hf_cfg))
    assert same_path_inline.model_spec.layers == 2
    assert same_path_inline.model_spec.top_k == 4

    with pytest.raises(SimDiagnosticError) as conflict_exc:
        resolve_scenario(
            base.with_model(str(cfg_path)).with_model_config({**hf_cfg, "num_hidden_layers": 99})
        )
    assert conflict_exc.value.code == "SIM_RESOLVE_MODEL_CONFLICT"

    with pytest.raises(SimDiagnosticError) as dense_moe_exc:
        resolve_scenario(dense_base.with_expert(n_routed_experts=8))
    assert dense_moe_exc.value.code == "SIM_RESOLVE_EXPERT_OVERRIDE_UNSUPPORTED"

    with pytest.raises(SimDiagnosticError) as promote_missing_exc:
        resolve_scenario(dense_base.with_expert(promote_dense_to_moe=True))
    assert promote_missing_exc.value.code == "SIM_RESOLVE_EXPERT_OVERRIDE_UNSUPPORTED"

    with pytest.raises(SimDiagnosticError) as moe_promote_exc:
        resolve_scenario(base.with_expert(promote_dense_to_moe=True, n_routed_experts=64, num_experts_per_tok=4))
    assert moe_promote_exc.value.code == "SIM_RESOLVE_EXPERT_OVERRIDE_UNSUPPORTED"

    with pytest.raises(SimDiagnosticError) as topk_exc:
        resolve_scenario(base.with_expert(n_routed_experts=4))
    assert topk_exc.value.code == "SIM_RESOLVE_EXPERT_OVERRIDE_INVALID"

    with pytest.raises(SimDiagnosticError) as bad_inline_exc:
        resolve_scenario(base.with_model({"model_type": "unknown_arch_xyz", "hidden_size": 1024}))
    assert bad_inline_exc.value.code == "SIM_RESOLVE_MODEL_CONFIG_INVALID"

    with pytest.raises(SimDiagnosticError) as unknown_str_exc:
        resolve_scenario(base.with_model("qwen3_moe"))
    assert unknown_str_exc.value.code == "SIM_RESOLVE_MODEL_UNKNOWN"
