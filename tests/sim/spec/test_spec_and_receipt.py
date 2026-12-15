# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Unit and counterexample tests for L0 ``mindie_agent.sim.spec`` contracts."""
from __future__ import annotations

import pytest
from mindie_agent.sim.schema.workload import RequestView as CanonicalRequestView
from mindie_agent.sim.spec import (
    UNSET,
    DecodeRequest,
    DenoiseRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    PrefillRequest,
    ProfilerEvidence,
    ProfilerSequenceEvidence,
    ProfilerStepEvidence,
    RequestView,
    RuntimeEnv,
    SimDiagnosticError,
    SimulationSpec,
    VerifyRequest,
    WorkloadSpec,
    from_launch,
    is_set,
    is_unset,
    resolve_or,
    unknown_field_error,
)


def _base_spec() -> SimulationSpec:
    return SimulationSpec(
        model="qwen3-32b",
        hardware=HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=ParallelSpec(tp=4),
    )


def test_unset_distinguishes_false_and_zero_and_changes_digest() -> None:
    assert is_unset(UNSET) is True
    assert is_set(UNSET) is False
    assert is_unset(False) is False
    assert is_set(False) is True
    assert is_unset(0) is False
    assert is_set(0) is True
    assert resolve_or(UNSET, True) is True
    assert resolve_or(False, True) is False
    assert resolve_or(0, 2) == 0

    spec_unset = _base_spec()
    spec_mc2_zero = spec_unset.with_opt(fused_mc2=0)
    spec_mlapo_false = spec_unset.with_opt(mlapo=False)
    spec_buff_zero = spec_unset.with_env(hccl_buffsize_mib=0)

    assert spec_unset.opt.fused_mc2 is UNSET
    assert spec_mc2_zero.opt.fused_mc2 == 0
    assert spec_mlapo_false.opt.mlapo is False
    assert spec_buff_zero.env.hccl_buffsize_mib == 0

    digests = {
        spec_unset.spec_digest,
        spec_mc2_zero.spec_digest,
        spec_mlapo_false.spec_digest,
        spec_buff_zero.spec_digest,
    }
    assert len(digests) == 4
    assert len(spec_unset.spec_digest) == 64


def test_chainable_with_modifiers_preserve_immutability_and_reset_to_unset() -> None:
    base = _base_spec()
    modified = (
        base.with_hardware(num_devices=8, ranks_per_node=16)
        .with_parallel(tp=8, scoped_tp={"lm_head": 4}, pcp_o_proj_weight_sharding=True)
        .with_env(
            stack="vllm_ascend",
            stack_pin="nightly",
            hccl_op_expansion_mode="AIV",
            hccl_buffsize_mib=512,
            task_queue_level=2,
        )
        .with_opt(quant="w8a8", fused_mc2=2, graph_capture="full_decode_only")
        .with_speculation(method="mtp", proposal_tokens=3, recover_ssm=True)
        .with_workload(prompt_tokens=4096, output_tokens=512, block_size=128, tpot_slo_ms=40.0, ttft_slo_ms=1200.0)
    )

    assert base.hardware.num_devices == 4
    assert base.parallel.tp == 4
    assert base.opt.quant is UNSET

    assert modified.hardware.num_devices == 8
    assert modified.hardware.ranks_per_node == 16
    assert modified.parallel.tp == 8
    assert modified.parallel.scoped_tp == (("lm_head", 4),)
    assert modified.env.hccl_op_expansion_mode == "AIV"
    assert modified.env.task_queue_level == 2
    assert modified.opt.fused_mc2 == 2
    assert modified.speculation.proposal_tokens == 3
    assert modified.workload.tpot_slo_ms == 40.0
    assert modified.workload.ttft_slo_ms == 1200.0

    reset = modified.with_opt(fused_mc2=UNSET)
    assert reset.opt.fused_mc2 is UNSET
    assert reset.opt.quant == "w8a8"
    assert reset.spec_digest != modified.spec_digest


def test_diagnostic_error_legacy_redirects_and_close_match_typos() -> None:
    err_expansion = unknown_field_error("expansion_mode", ("hccl_op_expansion_mode", "stack"), section="env")
    assert err_expansion.code == "SIM_SPEC_RETIRED_FIELD_NAME"
    assert err_expansion.field_path == "env.expansion_mode"
    assert "env.hccl_op_expansion_mode" in err_expansion.suggested_fix

    err_scoped = unknown_field_error("finegrained_tp_config", ("scoped_tp", "tp"), section="parallel")
    assert err_scoped.code == "SIM_SPEC_RETIRED_FIELD_NAME"
    assert "parallel.scoped_tp" in err_scoped.suggested_fix

    err_tpot = unknown_field_error("tpot_ms", ("tpot_slo_ms", "ttft_slo_ms"), section="workload")
    assert err_tpot.code == "SIM_SPEC_RETIRED_FIELD_NAME"
    assert "workload.tpot_slo_ms" in err_tpot.suggested_fix

    err_typo = unknown_field_error("fused_mc", ("fused_mc2", "quant", "mlapo"), section="opt")
    assert err_typo.code == "SIM_SPEC_UNKNOWN_FIELD"
    assert err_typo.field_path == "opt.fused_mc"
    assert "opt.fused_mc2" in err_typo.suggested_fix
    payload = err_typo.to_dict()
    assert payload["code"] == "SIM_SPEC_UNKNOWN_FIELD"
    assert payload["field_path"] == "opt.fused_mc"


def test_admission_guard_blocks_probe_counterfactual_and_masquerading() -> None:
    shipping = _base_spec().with_workload(prompt_tokens=2048, max_model_len=8192)
    shipping.validate_admission_for_production()

    with pytest.raises(SimDiagnosticError) as probe_exc:
        shipping.with_admission_tier("structural_probe").validate_admission_for_production()
    assert probe_exc.value.code == "SIM_SPEC_ADMISSION_REJECTED"

    with pytest.raises(SimDiagnosticError) as cf_exc:
        shipping.with_admission_tier("counterfactual_hypothesis").validate_admission_for_production()
    assert cf_exc.value.code == "SIM_SPEC_ADMISSION_REJECTED"

    with pytest.raises(SimDiagnosticError) as expert_exc:
        shipping.with_expert(layers=2).validate_admission_for_production()
    assert expert_exc.value.code == "SIM_SPEC_ADMISSION_REJECTED"

    with pytest.raises(SimDiagnosticError) as zero_startup_exc:
        shipping.with_expert(collective_startup_mode="zero").validate_admission_for_production()
    assert zero_startup_exc.value.code == "SIM_SPEC_ADMISSION_REJECTED"

    with pytest.raises(SimDiagnosticError) as synth_exc:
        shipping.with_speculation(allow_synthetic_gqa_draft=True).validate_admission_for_production()
    assert synth_exc.value.code == "SIM_SPEC_ADMISSION_REJECTED"

    with pytest.raises(SimDiagnosticError) as track_exc:
        shipping.with_opt(feature_track="target").validate_admission_for_production()
    assert track_exc.value.code == "SIM_SPEC_ADMISSION_REJECTED"

    leaky_evidence = ProfilerEvidence(
        source_kind="msprof",
        no_forward_latency_leakage=False,
        steps=(
            ProfilerStepEvidence(
                step_id="s0",
                phase="decode",
                sequences=(ProfilerSequenceEvidence(request_id="r0", prompt_tokens=128),),
            ),
        ),
    )
    with pytest.raises(SimDiagnosticError) as leak_exc:
        shipping.with_profiler_evidence(leaky_evidence).validate_admission_for_production()
    assert leak_exc.value.code == "SIM_SPEC_ADMISSION_REJECTED"

    with pytest.raises(SimDiagnosticError) as cap_exc:
        shipping.with_workload(prompt_tokens=16384, max_model_len=8192).validate_admission_for_production()
    assert cap_exc.value.code == "SIM_SPEC_CAPACITY_EXCEEDED"


def test_from_launch_shell_argv_json_zero_exec_and_unconsumed_flags() -> None:
    shell_cmd = """
    # Static vLLM-Ascend launch script
    export HCCL_OP_EXPANSION_MODE=AIV
    export VLLM_ASCEND_ENABLE_FUSED_MC2=3
    export HCCL_BUFFSIZE=512
    export CUSTOM_UNCONSUMED_ENV=abc
    vllm serve qwen3.5-35b-a3b \\
      --tensor-parallel-size 4 \\
      --enable-expert-parallel \\
      --block-size 128 \\
      --enforce-eager \\
      --additional-config '{"finegrained_tp_config":{"lm_head":2},"multistream_overlap_shared_expert":true}' \\
      --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3}' \\
      --trust-remote-code \\
      --api-key super-secret-token \\
      --host 192.0.2.10 --port 8000 \\
      --unknown-experimental-flag foo
    """
    spec, receipt = from_launch(shell_cmd, hardware=HardwareTarget(sku="Ascend910_9362", num_devices=4))

    assert spec.model == "qwen3.5-35b-a3b"
    assert spec.parallel.tp == 4
    assert spec.parallel.ep == 4
    assert spec.parallel.scoped_tp == (("lm_head", 2),)
    assert spec.env.hccl_op_expansion_mode == "AIV"
    assert spec.env.hccl_buffsize_mib == 512
    assert spec.opt.fused_mc2 == 3
    assert spec.opt.graph_capture == "eager"
    assert spec.opt.multistream_shared_expert is True
    assert spec.speculation.method == "mtp"
    assert spec.speculation.proposal_tokens == 3
    assert receipt.spec_digest == spec.spec_digest
    assert receipt.has_normalizations is True
    assert receipt.has_unconsumed_unknowns is True

    norm_rules = {entry.rule_id for entry in receipt.normalizations}
    assert "LAUNCH_ENFORCE_EAGER" in norm_rules
    assert "LAUNCH_SCOPED_TP_ALIAS" in norm_rules
    assert "LAUNCH_SPEC_METHOD_ALIAS" in norm_rules
    assert "LAUNCH_DERIVE_EP" in norm_rules

    by_flag = {entry.flag: entry for entry in receipt.unconsumed_flags}
    assert by_flag["--api-key"].raw_value == "[REDACTED]"
    assert by_flag["--api-key"].category == "operational"
    assert by_flag["--host"].category == "routing"
    assert by_flag["--unknown-experimental-flag"].category == "unknown"
    assert by_flag["CUSTOM_UNCONSUMED_ENV"].source_kind == "env"

    # Zero-execution guard: reject shell command substitution without executing.
    with pytest.raises(SimDiagnosticError) as dyn_exc:
        from_launch("vllm serve $(touch /tmp/should_never_run) --tp 4")
    assert dyn_exc.value.code == "SIM_LAUNCH_DYNAMIC_SHELL_FORBIDDEN"

    # Argv + overrides + legacy key rejection.
    argv_spec, _ = from_launch(
        ["vllm", "serve", "qwen3-32b", "-tp", "4", "--max-model-len", "8192"],
        hardware="Ascend910_9362",
        overrides={"opt.quant": "w8a8", "workload": {"tpot_slo_ms": 50.0}},
    )
    assert argv_spec.opt.quant == "w8a8"
    assert argv_spec.workload.tpot_slo_ms == 50.0

    with pytest.raises(SimDiagnosticError) as legacy_override_exc:
        from_launch(
            {"model": "qwen3-32b", "tensor_parallel_size": 4, "mystery_json_key": 7},
            hardware="Ascend910_9362",
            overrides={"workload": {"tpot_ms": 50.0}},
        )
    assert legacy_override_exc.value.code == "SIM_SPEC_RETIRED_FIELD_NAME"
    assert "workload.tpot_slo_ms" in legacy_override_exc.value.suggested_fix


def test_dynamic_request_contracts_and_canonical_request_view_identity() -> None:
    assert RequestView is CanonicalRequestView
    dec = DecodeRequest(bs=16, ctx=4096)
    assert dec.bs == 16
    assert dec.ctx == 4096
    assert dec.batch_size == 16
    assert dec.context_len == 4096

    pre = PrefillRequest(bs=2, prompt_len=2048, prefix_len=512, chunk_tokens=1024)
    assert pre.bs == 2
    assert pre.batch_size == 2

    ver = VerifyRequest(bs=8, ctx=4096, proposal_tokens=3, accepted_tokens=2)
    assert ver.verify_width == 4

    den = DenoiseRequest(bs=2, latent_tokens=4096, step_index=0, total_steps=20, cfg_scale_factor=2)
    assert den.batch_size == 2

    with pytest.raises(SimDiagnosticError):
        VerifyRequest(bs=4, ctx=1024, proposal_tokens=2, accepted_tokens=3)

    with pytest.raises(SimDiagnosticError):
        OptimizationSpec(fused_mc2=4)

    with pytest.raises(SimDiagnosticError):
        RuntimeEnv(task_queue_level=True)  # type: ignore[arg-type]

    with pytest.raises(SimDiagnosticError):
        ExpertOverrides(n_routed_experts=8, num_experts_per_tok=16)

    with pytest.raises(SimDiagnosticError):
        WorkloadSpec(prompt_tokens=128, prefix_tokens=256)

    # PD separation roles and full expert/env/opt override coverage.
    for role in ("prefill", "decode", "unified", "pd_prefill", "pd_decode", "colocated", "diffusion"):
        w = WorkloadSpec(role=role, ttft_slo_ms=500.0, tpot_slo_ms=25.0)
        assert w.role == role

    spec_over, _ = from_launch(
        ["vllm", "serve", "hunyuan-video-dit", "-tp", "4"],
        hardware="Ascend910_9362",
        overrides={
            "env.hccl_algorithms": {"allreduce": "ring"},
            "env.allocator_settings": {"max_split_size_mb": "512"},
            "opt.feature_track": "shipping",
            "workload.role": "prefill",
            "expert.diffusion_options": {"infer_steps": "30", "cfg_branches": "2"},
            "expert.fabric_overrides": {"hccs_gbps": 392.0},
            "expert.collective_startup_mode": "calibrated",
            "expert.matrix_compute_policy": "native",
        },
    )
    assert spec_over.workload.role == "prefill"
    assert spec_over.env.hccl_algorithms == (("allreduce", "ring"),)
    assert spec_over.opt.feature_track == "shipping"
    assert spec_over.expert.diffusion_options == (("cfg_branches", "2"), ("infer_steps", "30"))
    assert spec_over.expert.fabric_overrides == (("hccs_gbps", 392.0),)


def test_spec_aliases_structured_quant_inline_hf_and_invalid_quant_rejection() -> None:
    from mindie_agent.sim.spec.types import InlineModelConfig, SpeculationSpec

    # Speculative method aliases normalize directly on SpeculationSpec & with_speculation.
    for alias in ("qwen3_5_mtp", "deepseek_mtp"):
        sp = SpeculationSpec(method=alias, proposal_tokens=2)  # type: ignore[arg-type]
        assert sp.method == "mtp"
        base = SimulationSpec(model="deepseek-v3", hardware=HardwareTarget(sku="Ascend910_9362", num_devices=8))
        updated = base.with_speculation(method=alias, proposal_tokens=1)  # type: ignore[arg-type]
        assert updated.speculation.method == "mtp"

    # Structured QuantSpec dict via with_opt preserves float_exclusions & affects spec_digest.
    base = SimulationSpec(model="glm-5.3-flash", hardware=HardwareTarget(sku="Ascend910_9382", num_devices=8))
    q_a = {
        "name": "W8A8_DYNAMIC",
        "weight_format": "int8",
        "activation_format": "int8",
        "expert_weight_format": "int8",
        "float_exclusions": ["lm_head", "attn.q_proj"],
    }
    q_b = {**q_a, "float_exclusions": ["lm_head", "attn.q_proj", "moe.router"]}
    spec_a = base.with_opt(quant=q_a, cudagraph_capture_sizes=(1, 2, 4), enable_super_kernel=True, mix_placement=True)
    spec_b = base.with_opt(quant=q_b, cudagraph_capture_sizes=(1, 2, 4), enable_super_kernel=True, mix_placement=True)
    assert spec_a.opt.quant == "w8a8_dynamic"
    assert spec_a.opt.quant_spec is not UNSET
    assert spec_a.opt.quant_spec.exclusions == ("lm_head", "attn.q_proj")
    assert spec_b.opt.quant_spec is not UNSET
    assert spec_b.opt.quant_spec.exclusions == ("lm_head", "attn.q_proj", "moe.router")
    assert spec_a.spec_digest != spec_b.spec_digest
    assert spec_a.opt.cudagraph_capture_sizes == (1, 2, 4)
    assert spec_a.opt.enable_super_kernel is True
    assert spec_a.opt.mix_placement is True

    # Inline HF config dict via with_model & InlineModelConfig.
    hf_cfg = {"architectures": ["Qwen4ExpForConditionalGeneration"], "model_type": "qwen4_exp", "hidden_size": 2048}
    inline = InlineModelConfig.from_mapping(hf_cfg)
    assert inline.name == "qwen4_exp"
    spec_hf = base.with_model(hf_cfg)
    assert spec_hf.model == "qwen4_exp"
    assert spec_hf.model_config == inline
    assert spec_hf.spec_digest != base.with_model("qwen4_exp").spec_digest

    # Unknown quant recipes fail closed with invalid_quant_override diagnostic.
    for bad_q in ("w8a8_mix", "hf_mxfp4", "ctmxfp4"):
        with pytest.raises(SimDiagnosticError, match=f"invalid_quant_override:{bad_q}"):
            OptimizationSpec(quant=bad_q)

