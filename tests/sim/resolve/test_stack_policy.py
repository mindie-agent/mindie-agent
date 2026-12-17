# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Comprehensive L2 stack policy matrix, deterministic solver, and runtime bridge tests."""
from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.catalog.loading import load_model
from mindie_agent.sim.hub.hardware_env import resolve_runtime_env_semantics
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.op_enums import DeviceArch, ExecutorMode
from mindie_agent.sim.prediction.sharding.routing import SourceForceEplb, select_realization
from mindie_agent.sim.resolve import (
    ApplicabilityDomain,
    CaptureBucketContext,
    DraftMc2Context,
    GdnPrefillContext,
    MixedPhaseFiaContext,
    MlaPrologContext,
    QkvNormRopeContext,
    SpeculationContext,
    UnitOffsetNormContext,
    classify_stack_release,
    compare_stack_policy_bundles,
    modes,
    resolve_scenario,
    resolve_stack_policy_bundle,
    resolve_step,
)
from mindie_agent.sim.resolve.deployment import resolve_deployment
from mindie_agent.sim.resolve.modes import StackFramework
from mindie_agent.sim.resolve.stack_rules import (
    ADMISSION_CONSTRAINT_RULES,
    COMM_CAPABILITY_RULES,
    PROVIDER_CAPABILITY_RULES,
    QUANT_CAPABILITY_RULES,
    STACK_PROFILE_RULES,
    STRUCTURAL_FAMILY_CAPABILITY_RULES,
    TRAIT_IMPLEMENTATION_RULES,
    lookup_admission_rule,
    lookup_comm_rules,
    lookup_provider_rule,
    lookup_quant_rule,
    lookup_structural_family_rule,
    lookup_trait_rules,
    resolve_stack_profile,
)
from mindie_agent.sim.resolve.stack_solvers import (
    JointOffloadAndEplbConstraints,
    MoeCommSelectorInputs,
    classify_structural_family,
    extract_model_traits,
    mega_moe_model_eligible,
    resolve_qwen4_exp_length_sync,
    solve_block_geometry,
    solve_capture_plan,
    solve_force_eplb_plan,
    solve_moe_comm_and_overlap,
    solve_parallel_topology,
    solve_speculation_geometry,
    uncompressed_index_topk,
    validate_mc2_mso_eplb_offload_joint,
    validate_sparse_kv_offload,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import RequestView
from mindie_agent.sim.spec import (
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    RuntimeEnv,
    SimDiagnosticError,
    SimulationSpec,
    SpeculationSpec,
    WorkloadSpec,
)

_A2 = "Ascend910B4"
_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


def test_all_five_stacks_registered_with_opensource_provenance() -> None:
    expected_stacks = {"vllm_ascend", "qwen4_a5", "diffusion_native", "ideal_target", "raw_eager"}
    registered = {stack_id for stack_id, _ in STACK_PROFILE_RULES}
    assert registered == expected_stacks

    for stack_id in expected_stacks:
        rc1 = resolve_stack_profile(stack_id, "rc1")
        nightly = resolve_stack_profile(stack_id, "nightly")
        assert rc1.stack_id == stack_id and rc1.track == "rc1" and rc1.source_ref
        assert nightly.stack_id == stack_id and nightly.track == "nightly" and nightly.source_ref
        # Hyphenated aliases normalize identically.
        assert resolve_stack_profile(stack_id.replace("_", "-"), "rc1") == rc1

    for trait in TRAIT_IMPLEMENTATION_RULES:
        assert trait.source_ref.partition(":")[1]
    for quant in QUANT_CAPABILITY_RULES:
        assert quant.source_ref.partition(":")[1]
    for comm in COMM_CAPABILITY_RULES:
        assert comm.source_ref.partition(":")[1]
    for family in STRUCTURAL_FAMILY_CAPABILITY_RULES:
        assert family.source_ref.partition(":")[1]
    for provider in PROVIDER_CAPABILITY_RULES:
        assert provider.source_ref.partition(":")[1]
    for constraint in ADMISSION_CONSTRAINT_RULES:
        assert constraint.source_ref.partition(":")[1]

    assert lookup_provider_rule("kda") is not None
    assert lookup_admission_rule("P-22:sparse_kv_offload_requires_uncompressed_index_topk") is not None
    mx = lookup_quant_rule("mxfp8")
    assert mx is not None and mx.requires_a5_isa is True
    assert lookup_comm_rules("megamoe_shared", "A5", track="nightly")
    assert not lookup_comm_rules("megamoe_shared", "A5", track="rc1")


@pytest.mark.parametrize("stack", ["vllm_ascend", "qwen4_a5"])
@pytest.mark.parametrize("pin", ["rc1", "nightly"])
def test_a5_hccl_stack_policy_and_explicit_overrides(stack: str, pin: str) -> None:
    spec = SimulationSpec(
        model="qwen3.8-flash-next",
        hardware=HardwareTarget(_A5, 4),
        parallel=ParallelSpec(tp=4, ep=4),
        env=RuntimeEnv(stack=stack, stack_pin=pin),
        admission_tier="structural_probe",
    )
    profile = resolve_stack_profile(stack, pin)
    assert profile.default_hccl_mode(DeviceArch.A5.value) == ExecutorMode.AI_CPU.value
    if stack == StackFramework.VLLM_ASCEND.value:
        assert profile.default_hccl_mode(DeviceArch.A3.value) == ExecutorMode.AIV.value
    else:
        with pytest.raises(SimDiagnosticError, match="HCCL"):
            profile.default_hccl_mode(DeviceArch.A3.value)
    for variant, expected, origin in (
        (spec, "AI_CPU", "stack_policy"),
        (spec.with_env(hccl_op_expansion_mode="AIV"), "AIV", "env_explicit"),
        (spec.with_env(hccl_op_expansion_mode="CCU_SCHED"), "CCU_SCHED", "env_explicit"),
        (spec.with_env(hccl_op_expansion_mode="AI_CPU"), "AI_CPU", "env_explicit"),
    ):
        scenario = resolve_scenario(variant)
        assert scenario.moe_comm.hccl_op_expansion_mode == expected
        case = resolve_deployment(scenario).as_case()
        env = resolve_runtime_env_semantics(case.runtime, case.machine.arch_family)
        assert env.hccl_op_expansion_mode == expected
        assert env.hccl_op_expansion_origin == origin


def test_rc1_vs_nightly_strict_isolation_and_stack_specific_policies() -> None:
    rc1 = resolve_stack_profile("vllm_ascend", "v0.19.0rc1")
    nightly = resolve_stack_profile("vllm_ascend", "main")
    assert rc1.supports_megamoe_shared_fusion is False and nightly.supports_megamoe_shared_fusion is True
    assert rc1.supports_npugraph_ex is False and nightly.supports_npugraph_ex is True
    assert rc1.supports_sfa_dcp_sharded_indexer is False and nightly.supports_sfa_dcp_sharded_indexer is True
    assert rc1.supports_kv_trace is False and nightly.supports_kv_trace is True
    assert rc1.supports_super_kernel is False and nightly.supports_super_kernel is True
    assert rc1.supports_paired_sfa_qkv_iproj_tp is True and nightly.supports_paired_sfa_qkv_iproj_tp is False
    assert rc1.unprefixed_recurrent_embedding is True and nightly.unprefixed_recurrent_embedding is False

    # Nightly-only compressed CSA2 trait is invisible on RC1.
    assert not lookup_trait_rules("attention", "mla_csa2_c4", "A5", track="rc1")
    assert lookup_trait_rules("attention", "mla_csa2_c4", "A5", track="nightly")

    # On ungated shared-expert MoE + A5, v0.19 RC1 downgrades fused_mc2=3 -> 2 and npugraph_ex -> False.
    base = SimulationSpec(
        model="deepseek-v3.2",
        hardware=HardwareTarget(_A5, 16),
        parallel=ParallelSpec(tp=8, dp=2, ep=16),
        opt=OptimizationSpec(fused_mc2=3, npugraph_ex=True, sfa_dcp_sharded_indexer=True),
    )
    scen_rc1 = resolve_scenario(base.with_env(stack="vllm_ascend", stack_pin="v0.19.0rc1"))
    scen_nightly = resolve_scenario(base.with_env(stack="vllm_ascend", stack_pin="nightly"))
    assert scen_rc1.moe_comm.effective_fused_mc2 == 2
    assert scen_rc1.capture.npugraph_ex is False
    assert scen_rc1.stack_policy_bundle.capture.supports_npugraph_ex is False
    assert scen_rc1.stack_policy_bundle.release_manifest.release_pin == "v0.19.0rc1"
    image = base.with_env(stack="vllm_ascend", stack_pin="v0.34.0rc1@f76408ca")
    current = resolve_scenario(image)
    assert current.stack_policy_bundle.capture.supports_npugraph_ex is True
    assert current.capture.npugraph_ex and not current.capture.super_kernel
    assert current.moe_comm.effective_fused_mc2 == 2
    for hw in (HardwareTarget("Ascend910_9382", 16), image.hardware):
        opt = OptimizationSpec(npugraph_ex=True, enable_super_kernel=True)
        enabled = resolve_scenario(replace(image, hardware=hw, opt=opt))
        assert enabled.stack_policy_bundle.capture.supports_super_kernel
        assert enabled.capture.npugraph_ex and enabled.capture.super_kernel
        for disabled in (replace(opt, graph_capture="eager"), replace(opt, npugraph_ex=False)):
            cap = resolve_scenario(replace(image, hardware=hw, opt=disabled)).capture
            assert not cap.npugraph_ex and not cap.super_kernel
    assert scen_rc1.moe_comm.sfa_dcp_sharded_indexer is False
    assert scen_nightly.moe_comm.effective_fused_mc2 == 3
    assert scen_nightly.capture.npugraph_ex is True
    assert scen_nightly.moe_comm.sfa_dcp_sharded_indexer is True

    # qwen4_a5 enforces A5-only hardware admission.
    with pytest.raises(SimDiagnosticError) as exc:
        resolve_scenario(
            SimulationSpec(
                model="qwen3.8-flash-next",
                hardware=HardwareTarget(_A3, 4),
                parallel=ParallelSpec(tp=4, ep=4),
                env=RuntimeEnv(stack="qwen4_a5", stack_pin="nightly"),
                admission_tier="structural_probe",
            )
        )
    assert exc.value.code == "SIM_RESOLVE_STACK_ARCH_UNSUPPORTED"

    q4_a5 = resolve_scenario(
        SimulationSpec(
            model="qwen3.8-flash-next",
            hardware=HardwareTarget(_A5, 4),
            parallel=ParallelSpec(tp=4, ep=4),
            env=RuntimeEnv(stack="qwen4_a5", stack_pin="nightly"),
            admission_tier="structural_probe",
        )
    )
    assert q4_a5.stack_profile.stack_id == "qwen4_a5"
    assert q4_a5.moe_comm.hccl_op_expansion_mode == ExecutorMode.AI_CPU.value

    # raw_eager disables graph capture, torch_compile, npugraph_ex, and fused_mc2 with explicit normalizations.
    eager_scen = resolve_scenario(
        SimulationSpec(
            model="qwen3-30b-a3b",
            hardware=HardwareTarget(_A3, 4),
            parallel=ParallelSpec(tp=4, ep=4),
            env=RuntimeEnv(stack="raw_eager"),
            opt=OptimizationSpec(graph_capture="full_decode_only", fused_mc2=2, npugraph_ex=True),
            admission_tier="structural_probe",
        )
    )
    assert eager_scen.capture.capture_mode == "eager"
    assert eager_scen.capture.torch_compile is False
    assert eager_scen.capture.npugraph_ex is False
    assert eager_scen.moe_comm.effective_fused_mc2 == 0
    norm_ids = {n.rule_id for n in eager_scen.receipt.normalizations}
    assert {"RAW_EAGER_CAPTURE_DISABLED", "RAW_EAGER_MC2_DISABLED"} <= norm_ids

    # ideal_target & diffusion_native bridge rewrite tracks and domains cleanly.
    ideal_scen = resolve_scenario(
        SimulationSpec(
            model="qwen3-32b",
            hardware=HardwareTarget(_A5, 4),
            parallel=ParallelSpec(tp=4),
            env=RuntimeEnv(stack="ideal_target", stack_pin="nightly"),
            admission_tier="counterfactual_hypothesis",
        )
    )
    assert ideal_scen.capture.capture_mode == "full_and_piecewise"
    ideal_lp = resolve_deployment(ideal_scen).contract.lowering_plan
    assert "synthesized_target" in ideal_lp.allowed_rewrite_classes
    assert "kernel_new" in ideal_lp.allowed_rewrite_tracks

    diff_profile = resolve_stack_profile("diffusion_native", "rc1")
    assert diff_profile.supported_domains == frozenset({"diffusion"})
    assert diff_profile.default_graph_capture == "full"
    assert lookup_trait_rules("diffusion", "dit_denoise", "A5")
    assert not lookup_trait_rules("diffusion", "dit_sparse_rainfusion", "A5")
    assert lookup_trait_rules("diffusion", "dit_sparse_rainfusion", "A3")


@pytest.mark.parametrize(
    ("model_key", "expected_family"),
    (
        ("qwen3-32b", "gqa_dense"),
        ("minimax-m3", "gqa_blockmax_moe"),
        ("gemma-4-31b", "gqa_sliding_shared_kv"),
        ("deepseek-v4-flash-0731", "mla_compressed_csa2"),
        ("step-5-preview", "gqa_region_csa"),
        ("qwen3.5-35b-a3b", "gdn_gqa_hybrid"),
        ("qwen3.8-flash-next", "gdn_qsa_ple_hc"),
        ("deepseek-v3.2", "mla_dsa"),
        ("kimi-k3.1", "kda_mla"),
    ),
)
def test_nine_llm_families_and_diffusion_structural_trait_classification(
    model_key: str,
    expected_family: str,
) -> None:
    model = load_model(model_key)
    family_key = classify_structural_family(model)
    assert family_key == expected_family
    rule = lookup_structural_family_rule(family_key)
    assert rule is not None and rule.source_ref
    for attn_trait in rule.attention_traits:
        assert lookup_trait_rules("attention", attn_trait, "A5")
    assert lookup_structural_family_rule("diffusion_dit") is not None


def test_p22_sparse_kv_offload_rejections_and_positive_admission() -> None:
    # QSA-only (no HF uncompressed index_topk) -> P-22 rejection via resolve_scenario.
    with pytest.raises(ModelingError, match="P-22:sparse_kv_offload_requires_uncompressed_index_topk"):
        resolve_scenario(
            SimulationSpec(
                model="qwen3.8-flash-next",
                hardware=HardwareTarget(_A3, 4),
                parallel=ParallelSpec(tp=4, ep=4),
                opt=OptimizationSpec(sparse_kv_offload=True),
                speculation=SpeculationSpec(method="mtp", proposal_tokens=3),
                admission_tier="structural_probe",
            )
        )

    # Compressed C4 index -> uncompressed_index_topk == 0 -> P-22 rejection.
    compressed = load_model("deepseek-v4-flash-0731")
    assert uncompressed_index_topk(compressed) == 0
    with pytest.raises(ModelingError, match="P-22:sparse_kv_offload_requires_uncompressed_index_topk"):
        validate_sparse_kv_offload(compressed, "A3", sparse_kv_offload=True)

    # Uncompressed HF index_topk=2048 on A3 -> accepted; on A5 -> P-22:sparse_kv_offload_a2_a3_only.
    uncompressed = load_model("glm-5.3")
    assert uncompressed_index_topk(uncompressed) == 2048
    assert validate_sparse_kv_offload(uncompressed, "A3", sparse_kv_offload=True, kv_cache_dtype="bf16") == 2048
    with pytest.raises(ModelingError, match="P-22:sparse_kv_offload_a2_a3_only"):
        validate_sparse_kv_offload(uncompressed, "A5", sparse_kv_offload=True)
    with pytest.raises(ModelingError, match="P-22:sparse_kv_offload_forbids_packed_sfa_cache"):
        validate_sparse_kv_offload(uncompressed, "A3", sparse_kv_offload=True, kv_cache_dtype="int8")

    # PCP/DCP/PP > 1 rejected with P-22.
    topo, _, _ = solve_parallel_topology(ParallelSpec(tp=2, pcp=2), 4, uncompressed)
    with pytest.raises(ModelingError, match="P-22:sparse_kv_offload_requires_pcp_dcp_pp_1"):
        validate_sparse_kv_offload(uncompressed, "A3", sparse_kv_offload=True, parallel=topo)


def test_qwen4_exp_length_sync_policy_and_spine_passthrough() -> None:
    model = load_model("qwen3.8-flash-next")
    mtp_dec = resolve_qwen4_exp_length_sync(
        model, hardware="a3", speculator_class="AscendMTPSpeculator", pcp=1, dcp=1, eligible_builders=True,
    )
    assert mtp_dec.applies is True and mtp_dec.can_skip_cpu_length_sync is True
    assert mtp_dec.init_sync_required is True and mtp_dec.steady_branch == "steady_eligible_no_copy_skip"

    ngram_dec = resolve_qwen4_exp_length_sync(
        model, hardware="a3", speculator_class="NgramGPUSpeculator", pcp=1, dcp=1, eligible_builders=True,
    )
    assert ngram_dec.applies is True and ngram_dec.can_skip_cpu_length_sync is False
    assert ngram_dec.init_sync_required is False and ngram_dec.steady_branch == "steady_copy_plus_wait"

    # Disqualified under PCP > 1 or pp_exact_count_override.
    pcp_dec = resolve_qwen4_exp_length_sync(
        model, hardware="a3", speculator_class="AscendMTPSpeculator", pcp=2, dcp=1, eligible_builders=True,
    )
    assert pcp_dec.can_skip_cpu_length_sync is False and pcp_dec.steady_branch == "steady_copy_plus_wait"

    # Non-PLE model does not apply.
    other = load_model("qwen3.5-35b-a3b")
    assert resolve_qwen4_exp_length_sync(
        other, hardware="a3", speculator_class="AscendMTPSpeculator", pcp=1, dcp=1, eligible_builders=True,
    ).applies is False

    # End-to-end deployment -> CanonicalOriginSpine.resolve_environment passthrough.
    scen = resolve_scenario(
        SimulationSpec(
            model="qwen3.8-flash-next",
            hardware=HardwareTarget(_A3, 4),
            parallel=ParallelSpec(tp=4, ep=4),
            opt=OptimizationSpec(sparse_kv_offload=False, force_eplb=True),
            speculation=SpeculationSpec(method="mtp", proposal_tokens=3, acceptance_length=2.0),
            admission_tier="structural_probe",
        )
    )
    deployment = resolve_deployment(scen)
    case = deployment.as_case()
    sc = deployment.contract
    req = StepRequest(
        "decode", scope="model",
        requests=(RequestView("r", 4, 256, True, "decode", draft_proposal_tokens=3),),
        admission_mode=_PROBE,
    )
    sync = CanonicalOriginSpine(case).resolve_environment(req, scenario=sc).qwen4_exp_length_sync.value
    assert sync.effective_selector is True and sync.init_sync_required is True and sync.steady_copy_and_wait is False


def test_force_eplb_communicators_transports_and_joint_mc2_mso_offload_constraints() -> None:
    moe = load_model("qwen3-30b-a3b")
    traits = extract_model_traits(moe)

    # A3 PP=2 + force_eplb -> dp_ep + mc2 transport.
    topo_pp2, _, _ = solve_parallel_topology(ParallelSpec(dp=1, tp=2, ep=2, pp=2), 4, moe)
    fp_pp2 = solve_force_eplb_plan("A3", traits, topo_pp2, OptimizationSpec(force_eplb=True), num_experts=moe.num_experts)
    assert fp_pp2.enabled and fp_pp2.mode == "dp_ep" and fp_pp2.transport == "mc2"
    assert fp_pp2.native_protocol_kind == "arch22_v2_caller"

    # A5 mc2_tp sets token_partition_kind and arch35_fullmesh.
    topo_a5_tp, _, _ = solve_parallel_topology(ParallelSpec(dp=1, tp=4, ep=4), 4, moe)
    fp_a5 = solve_force_eplb_plan("A5", traits, topo_a5_tp, OptimizationSpec(force_eplb=True), num_experts=moe.num_experts)
    assert fp_a5.mode == "mc2_tp" and fp_a5.native_protocol_kind == "arch35_fullmesh"
    assert fp_a5.token_partition_kind == "ascend_mc2_tp_slice"

    # A2 with ep < 16 auto-selects allgather transport.
    topo_a2, _, _ = solve_parallel_topology(ParallelSpec(dp=4, tp=1, ep=4), 4, moe)
    fp_a2 = solve_force_eplb_plan("A2", traits, topo_a2, OptimizationSpec(force_eplb=True), num_experts=moe.num_experts)
    assert fp_a2.mode == "dp_ep" and fp_a2.transport == "allgather" and fp_a2.kernel_source_kind == "ascend_allgather_force_eplb"

    # Incompatible communicator (ep=1) raises ModelingError.
    topo_bad, _, _ = solve_parallel_topology(ParallelSpec(dp=1, tp=2, ep=1, pp=2), 4, moe)
    with pytest.raises(ModelingError, match="force_eplb_requires_compatible_communicator"):
        solve_force_eplb_plan("A3", traits, topo_bad, OptimizationSpec(force_eplb=True))

    # Runtime bridge propagates explicit allgather/alltoall descriptors directly to select_realization.
    for transport in ("allgather", "alltoall"):
        scen = resolve_scenario(
            SimulationSpec(
                model="qwen3-30b-a3b",
                hardware=HardwareTarget(_A3, 2),
                parallel=ParallelSpec(dp=2, tp=1, ep=2),
                opt=OptimizationSpec(force_eplb=True, graph_capture="eager", moe_comm_mode=transport),
                expert=ExpertOverrides(layers=1),
                admission_tier="structural_probe",
            )
        )
        case = resolve_deployment(scen).as_case()
        routing = select_realization(case.runtime, case.model.layer_plans[0], phase="decode", tokens=2, valid_tokens=2)
        assert isinstance(routing, SourceForceEplb) and routing.transport == routing.caller_mode == transport

    # Joint MC2 / MSO / EPLB / mix_placement / expert_offload constraints (config_solver.py:790-843).
    assert mega_moe_model_eligible(hidden_size=4096, moe_intermediate_size=1024, ep_world=8, num_experts=128, top_k=8, quant_method="w8a8") is True
    assert mega_moe_model_eligible(hidden_size=4096, moe_intermediate_size=1024, ep_world=128, num_experts=128, top_k=8, quant_method="w8a8") is False

    topo_ep2, _, _ = solve_parallel_topology(ParallelSpec(dp=2, tp=1, ep=2), 2, moe)
    with pytest.raises(ModelingError, match="force_eplb_mutually_exclusive_with_dynamic_eplb"):
        validate_mc2_mso_eplb_offload_joint(
            arch_family="A3", parallel=topo_ep2, effective_fused_mc2=0, multistream_shared_expert=False,
            force_eplb=True, num_experts=128, joint=JointOffloadAndEplbConstraints(dynamic_eplb=True),
        )
    with pytest.raises(ModelingError, match="fused_mc2_mutually_exclusive_with_hierarchy_comm"):
        validate_mc2_mso_eplb_offload_joint(
            arch_family="A3", parallel=topo_ep2, effective_fused_mc2=1, multistream_shared_expert=False,
            force_eplb=False, num_experts=128, joint=JointOffloadAndEplbConstraints(mc2_comm_alg="hierarchy"),
        )
    with pytest.raises(ModelingError, match="mc2_comm_alg_fullmesh_v2_requires_a3"):
        validate_mc2_mso_eplb_offload_joint(
            arch_family="A5", parallel=topo_ep2, effective_fused_mc2=0, multistream_shared_expert=False,
            force_eplb=False, num_experts=128, joint=JointOffloadAndEplbConstraints(mc2_comm_alg="fullmesh_v2"),
        )
    with pytest.raises(ModelingError, match="mix_placement_forbids_shared_expert_dp_and_mso"):
        validate_mc2_mso_eplb_offload_joint(
            arch_family="A5", parallel=topo_ep2, effective_fused_mc2=0, multistream_shared_expert=True,
            force_eplb=False, num_experts=128, joint=JointOffloadAndEplbConstraints(mix_placement=True),
        )
    topo_1, _, _ = solve_parallel_topology(ParallelSpec(tp=1, dp=1, ep=1), 1, moe)
    with pytest.raises(ModelingError, match="expert_offload_requires_a5"):
        validate_mc2_mso_eplb_offload_joint(
            arch_family="A3", parallel=topo_1, effective_fused_mc2=0, multistream_shared_expert=False,
            force_eplb=False, num_experts=128, joint=JointOffloadAndEplbConstraints(expert_offload_enabled=True, num_device_experts=8),
        )
    with pytest.raises(ModelingError, match="expert_offload_requires_single_rank_parallel"):
        validate_mc2_mso_eplb_offload_joint(
            arch_family="A5", parallel=topo_ep2, effective_fused_mc2=0, multistream_shared_expert=False,
            force_eplb=False, num_experts=128, joint=JointOffloadAndEplbConstraints(expert_offload_enabled=True, num_device_experts=8),
        )
    # Valid A5 single-rank expert offload passes cleanly.
    validate_mc2_mso_eplb_offload_joint(
        arch_family="A5", parallel=topo_1, effective_fused_mc2=0, multistream_shared_expert=False,
        force_eplb=False, num_experts=128, joint=JointOffloadAndEplbConstraints(expert_offload_enabled=True, num_device_experts=8),
    )

    # solve_moe_comm_and_overlap integrates joint validation directly.
    topo_shdp, _, _ = solve_parallel_topology(ParallelSpec(dp=2, tp=1, ep=2, shared_expert_dp=True), 2, moe)
    with pytest.raises(ModelingError, match="mix_placement_forbids_shared_expert_dp_and_mso"):
        solve_moe_comm_and_overlap(
            traits, OptimizationSpec(fused_mc2=0), topo_shdp, RuntimeEnv(),
            resolve_stack_profile("vllm_ascend", "nightly"), "A5",
            joint=JointOffloadAndEplbConstraints(mix_placement=True), num_experts=moe.num_experts,
        )


def test_block_size_separation_and_speculative_capture_verify_width() -> None:
    profile = resolve_stack_profile("vllm_ascend", "nightly")
    ds_traits = extract_model_traits(load_model("deepseek-v3.2"))
    geom, _, norms = solve_block_geometry(ds_traits, WorkloadSpec(block_size=256), profile, proposal_tokens=0)
    assert geom.allocator_block_size == 256 and geom.kernel_block_size == 128 and geom.sub_blocks_per_manager_block == 2
    assert any(n.rule_id == "BLOCK_INDEX_KERNEL_SPLIT" for n in norms)

    k31_model = load_model("kimi-k3.1")
    k31_traits = extract_model_traits(k31_model)
    paired_geom, _, paired_norms = solve_block_geometry(k31_traits, WorkloadSpec(), profile, proposal_tokens=2)
    assert paired_geom.allocator_block_size == 256 and paired_geom.kernel_block_size == 128
    assert any(n.rule_id == "BLOCK_PAIRED_SFA_MANAGER_LIFT" for n in paired_norms)

    # Physical paired_sfa recurrent-page sizing scales with TP and KV dtype when ModelSpec is provided.
    for tp, expected_block in ((8, 768), (4, 1536), (2, 2944)):
        topo, _, _ = solve_parallel_topology(ParallelSpec(tp=tp, dp=1, ep=tp), tp, k31_model)
        phys_geom, _, _ = solve_block_geometry(
            k31_traits, WorkloadSpec(), profile, proposal_tokens=3,
            model=k31_model, parallel=topo, kv_cache_dtype="bf16", recover_ssm=True,
        )
        assert phys_geom.allocator_block_size == expected_block
        assert phys_geom.kernel_block_size == 128
        assert phys_geom.sub_blocks_per_manager_block == expected_block // 128
    topo_tp8, _, _ = solve_parallel_topology(ParallelSpec(tp=8, dp=1, ep=8), 8, k31_model)
    fp8_geom, _, _ = solve_block_geometry(
        k31_traits, WorkloadSpec(), profile, proposal_tokens=3,
        model=k31_model, parallel=topo_tp8, kv_cache_dtype="fp8_e4m3", recover_ssm=True,
    )
    assert fp8_geom.allocator_block_size > 768 and fp8_geom.allocator_block_size % 128 == 0

    # Layer slicing must preserve index_k_owner_layer_id == -1 on KDA layers and index ownership on MLA layers.
    k31_sliced = resolve_scenario(
        SimulationSpec(
            model="kimi-k3.1",
            hardware=HardwareTarget(_A5, 8),
            parallel=ParallelSpec(tp=8, dp=1, ep=8),
            env=RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
            expert=ExpertOverrides(layers=13),
            admission_tier="counterfactual_hypothesis",
        ),
        enforce_production_admission=False,
    )
    assert k31_sliced.block_geometry.allocator_block_size == 768
    for plan in k31_sliced.model_spec.layer_plans:
        if plan.attention == "kda":
            assert plan.index_k_owner_layer_id == -1
        else:
            assert plan.index_k_owner_layer_id == plan.index

    # Explicit index kernel block size 64 divides 256 into 4 sub-blocks.
    custom_geom, _, _ = solve_block_geometry(
        ds_traits, WorkloadSpec(block_size=256), profile, proposal_tokens=0, explicit_index_kernel_block_size=64,
    )
    assert custom_geom.kernel_block_size == 64 and custom_geom.sub_blocks_per_manager_block == 4

    # Capture bucket scaling for MTP, EAGLE3, and DFlash verify widths.
    for method, proposals in (("mtp", 3), ("eagle3", 4), ("dflash", 7)):
        spec_geom, _, _ = solve_speculation_geometry(
            ds_traits, SpeculationSpec(method=method, proposal_tokens=proposals), profile,
        )
        assert spec_geom.verify_width == 1 + proposals
        cap, _, _ = solve_capture_plan(
            OptimizationSpec(graph_capture="full_decode_only"),
            WorkloadSpec(max_num_seqs=32),
            profile,
            spec_geom.verify_width,
        )
        assert all(bucket % (1 + proposals) == 0 for bucket in cap.decode_capture_buckets)
        assert 32 * (1 + proposals) in cap.decode_capture_buckets

    # Static resolve_step integration confirms decode step respects capture bucket & block split.
    scen = resolve_scenario(
        SimulationSpec(
            model="deepseek-v3.2",
            hardware=HardwareTarget(_A5, 16),
            parallel=ParallelSpec(tp=8, dp=2, ep=16),
            env=RuntimeEnv(stack="vllm_ascend", stack_pin="nightly"),
            speculation=SpeculationSpec(method="dflash", proposal_tokens=3),
            workload=WorkloadSpec(block_size=256, max_num_seqs=64),
        )
    )
    step = resolve_step(scen, DecodeRequest(bs=3, ctx=4096))
    assert step.verify_width == 4 and step.capture_bucket == 16
    assert step.allocator_block_size == 256 and step.kernel_block_size == 128


def test_stack_policy_bundle_versioned_selection_and_error_guards() -> None:
    """Versioned StackPolicyBundle resolves cleanly by (framework, release, applicability_domain)."""
    assert classify_stack_release("v0.34.0rc1@f76408ca") == "rc1"
    assert classify_stack_release("nightly-main@a28bbccfd") == "nightly"
    assert classify_stack_release("0.19.1rc2.dev4080+g90f2e7b91") == "mounted_dev"
    assert classify_stack_release("qwen4-35b-a3b@cd01a021") == "qwen4_preview"

    rc1_a5 = resolve_stack_policy_bundle("vllm_ascend", "v0.34.0rc1@f76408ca", ApplicabilityDomain("llm", "A5"))
    nightly_a5 = resolve_stack_policy_bundle("vllm-ascend", "nightly-main@a28bbccfd", ApplicabilityDomain("llm", "A5"))
    mounted_a3 = resolve_stack_policy_bundle("vllm_ascend", "0.19.1rc2.dev4080+g90f2e7b91", ApplicabilityDomain("llm", "A3"))
    q4_a5 = resolve_stack_policy_bundle("qwen4_a5", "qwen4-35b-a3b@cd01a021", ApplicabilityDomain("llm", "A5"))
    diff_a3 = resolve_stack_policy_bundle("diffusion_native", "rc1", ApplicabilityDomain("diffusion", "A3"))
    eager_a2 = resolve_stack_policy_bundle("raw_eager", "rc1", ApplicabilityDomain("llm", "A2"))
    ideal_vlm = resolve_stack_policy_bundle("ideal_target", "rc1", ApplicabilityDomain("vlm", "A5"))

    assert rc1_a5.policy_key.framework == "vllm_ascend"
    assert rc1_a5.policy_key.release == "rc1"
    assert nightly_a5.release_pin == "nightly-main@a28bbccfd"
    assert mounted_a3.release_manifest.head_commit == "90f2e7b9114a0708b1b5e559a8d10e472aaac88c"
    assert len(mounted_a3.release_manifest.file_anchors) == 3
    assert q4_a5.release == "qwen4_preview"
    assert diff_a3.applicability_domain.workload_domain == "diffusion"
    assert not eager_a2.attention.allows_optional_fusions
    assert ideal_vlm.moe.shared_swiglu_alignment_policy == "allow_unaligned"

    with pytest.raises(SimDiagnosticError, match="SIM_RESOLVE_UNKNOWN_STACK"):
        resolve_stack_policy_bundle("unknown_engine", "rc1", ApplicabilityDomain("llm", "A5"))
    with pytest.raises(SimDiagnosticError, match="SIM_RESOLVE_STACK_ARCH_UNSUPPORTED"):
        resolve_stack_policy_bundle("qwen4_a5", "nightly", ApplicabilityDomain("llm", "A3"))
    with pytest.raises(SimDiagnosticError, match="SIM_RESOLVE_STACK_ARCH_UNSUPPORTED"):
        resolve_stack_policy_bundle("qwen4_a5", "rc1", ApplicabilityDomain("llm", "A2"))
    with pytest.raises(SimDiagnosticError, match="SIM_RESOLVE_STACK_DOMAIN_UNSUPPORTED"):
        resolve_stack_policy_bundle("vllm_ascend", "rc1", ApplicabilityDomain("diffusion", "A3"))
    with pytest.raises(SimDiagnosticError, match="SIM_RESOLVE_STACK_DOMAIN_UNSUPPORTED"):
        resolve_stack_policy_bundle("diffusion_native", "rc1", ApplicabilityDomain("llm", "A3"))


def test_stack_policy_bundle_direct_reuse_and_bidirectional_diff() -> None:
    """Newer releases freeze/reuse identical mechanism objects & functions and keep bidirectional diff."""
    rc1_a5 = resolve_stack_policy_bundle("vllm_ascend", "rc1", ApplicabilityDomain("llm", "A5"))
    nightly_a5 = resolve_stack_policy_bundle("vllm_ascend", "nightly", ApplicabilityDomain("llm", "A5"))
    mounted_a5 = resolve_stack_policy_bundle("vllm_ascend", "0.19.1rc2.dev4080+g90f2e7b91", ApplicabilityDomain("llm", "A5"))

    # Unchanged mechanisms are literally identical frozen objects (direct object reuse).
    assert nightly_a5.sp_norm is rc1_a5.sp_norm
    assert nightly_a5.speculation is rc1_a5.speculation
    assert nightly_a5.quant_cache is rc1_a5.quant_cache
    assert mounted_a5.base_policy_key == nightly_a5.policy_key
    assert mounted_a5.overridden_mechanisms == ()
    assert mounted_a5.attention is nightly_a5.attention
    assert mounted_a5.mla is nightly_a5.mla
    assert mounted_a5.moe is nightly_a5.moe
    assert mounted_a5.linear is nightly_a5.linear

    # Identical source/semantics function bindings are reused verbatim across RC1 and Nightly.
    assert nightly_a5.attention.select_qkv_norm_rope_mode is rc1_a5.attention.select_qkv_norm_rope_mode
    assert nightly_a5.mla.select_prolog_mode is rc1_a5.mla.select_prolog_mode
    assert nightly_a5.moe.select_moe_comm_mode is rc1_a5.moe.select_moe_comm_mode
    assert nightly_a5.moe.select_draft_mc2_eligible is rc1_a5.moe.select_draft_mc2_eligible
    assert nightly_a5.linear.select_gdn_prefill_strategy is rc1_a5.linear.select_gdn_prefill_strategy
    assert nightly_a5.capture.select_capture_bucket is rc1_a5.capture.select_capture_bucket
    assert nightly_a5.moe.select_shared_swiglu_fused is not rc1_a5.moe.select_shared_swiglu_fused

    # Bidirectional diff is symmetric and covers only real mechanism changes.
    assert compare_stack_policy_bundles(rc1_a5, rc1_a5) == ()
    assert compare_stack_policy_bundles(nightly_a5, mounted_a5) == ()
    fwd = compare_stack_policy_bundles(rc1_a5, nightly_a5)
    rev = compare_stack_policy_bundles(nightly_a5, rc1_a5)
    assert len(fwd) == len(rev) > 0
    fwd_map = {(d.mechanism, d.field_name): (d.lhs_value, d.rhs_value) for d in fwd}
    rev_map = {(d.mechanism, d.field_name): (d.lhs_value, d.rhs_value) for d in rev}
    for key, (lhs_val, rhs_val) in fwd_map.items():
        assert rev_map[key] == (rhs_val, lhs_val)
    assert fwd_map[("moe", "shared_swiglu_alignment_policy")] == ("strict_reject_unaligned", "disable_on_unaligned")
    assert fwd_map[("mla", "allows_nope_decode_prolog_v4")] == ("False", "True")
    assert fwd_map[("linear", "supports_fused_gdn_prepare")] == ("False", "True")


def test_stack_policy_bundle_typed_mechanism_functions() -> None:
    """All 8 mechanism policies execute deterministically without external arch/track branching."""
    rc1_a5 = resolve_stack_policy_bundle("vllm_ascend", "rc1", ApplicabilityDomain("llm", "A5"))
    nightly_a5 = resolve_stack_policy_bundle("vllm_ascend", "nightly", ApplicabilityDomain("llm", "A5"))
    nightly_a3 = resolve_stack_policy_bundle("vllm_ascend", "nightly", ApplicabilityDomain("llm", "A3"))
    rc1_a2 = resolve_stack_policy_bundle("vllm_ascend", "rc1", ApplicabilityDomain("llm", "A2"))
    eager_a3 = resolve_stack_policy_bundle("raw_eager", "rc1", ApplicabilityDomain("llm", "A3"))
    ideal_a5 = resolve_stack_policy_bundle("ideal_target", "rc1", ApplicabilityDomain("llm", "A5"))

    # 1. Attention / GQA
    qkv_ctx = QkvNormRopeContext(
        has_qk_norm=True,
        is_shared_kv_consumer=False,
        k_eq_v=False,
        has_v_norm=False,
        qk_norm_full_hidden=False,
        gemma_swigluoai_norm=False,
        mrope_qkv_kernel=False,
        pure_full_rope_gqa=True,
        torch_compile=True,
    )
    rc1_a3 = resolve_stack_policy_bundle("vllm_ascend", "rc1", ApplicabilityDomain("llm", "A3"))
    assert rc1_a5.attention.select_qkv_norm_rope_mode(rc1_a5.attention, qkv_ctx) == "fused_simt"
    assert rc1_a3.attention.select_qkv_norm_rope_mode(rc1_a3.attention, qkv_ctx) == "fused_1d"
    assert nightly_a5.attention.select_qkv_norm_rope_mode(nightly_a5.attention, qkv_ctx) == "unfused_triton"
    assert nightly_a5.attention.select_qkv_norm_rope_mode(
        nightly_a5.attention, replace(qkv_ctx, pure_full_rope_gqa=False),
    ) == "fused_simt"
    assert eager_a3.attention.select_qkv_norm_rope_mode(eager_a3.attention, qkv_ctx) == "unfused_triton"
    fia_ctx = MixedPhaseFiaContext(
        "colocated", modes.CacheKind.DENSE, False, modes.AttentionQuant.NONE, modes.CaptureMode.NONE, 2,
    )
    assert nightly_a5.attention.select_mixed_phase_fia_split(nightly_a5.attention, fia_ctx) is True
    assert nightly_a3.attention.select_mixed_phase_fia_split(nightly_a3.attention, fia_ctx) is False
    select_split = nightly_a5.attention.select_mixed_phase_fia_split
    assert select_split(nightly_a5.attention, replace(fia_ctx, fa_quant_mode=modes.AttentionQuant.INT8_C8))
    for unsplit in (
        replace(fia_ctx, uses_gbsa=True),
        replace(fia_ctx, fa_quant_mode=modes.AttentionQuant.MXFP8_QFA),
        replace(fia_ctx, capture_scope_mixed=modes.CaptureMode.FULL),
        replace(fia_ctx, distinct_phase_count=1),
    ):
        assert not select_split(nightly_a5.attention, unsplit)

    # 2. MLA prolog
    mla_ctx = MlaPrologContext(
        explicit_mlapo_opt=None,
        mlapo_enabled=True,
        is_latent_dense_mla=True,
        is_turboquant=False,
        mla_qkv_a_gate_fused=False,
        shape_eligible=True,
        act_dtype_bf16=True,
        active_tokens=16,
        is_decode_like=True,
        is_sparse=False,
        mla_do_rope=False,
        is_fp8_block=False,
        is_mxfp8=False,
        is_static_w8a8=False,
        is_dynamic_w8a8=False,
        is_w4a8_or_w4a16=False,
        weight_quant_int8=False,
        can_bf16_prolog=True,
        kv_dtype_kind="bf16",
        pcp=1,
        deployment_role="colocated",
    )
    assert rc1_a5.mla.select_prolog_mode(rc1_a5.mla, mla_ctx) == "decomposed"
    assert nightly_a5.mla.select_prolog_mode(nightly_a5.mla, mla_ctx) == "prolog_v4"
    assert nightly_a3.mla.select_prolog_mode(nightly_a3.mla, replace(mla_ctx, mla_do_rope=True)) == "mlapo"
    assert nightly_a3.mla.select_prolog_mode(
        nightly_a3.mla, replace(mla_ctx, mla_do_rope=True, active_tokens=2048),
    ) == "prolog_v3"
    assert rc1_a2.mla.select_prolog_mode(rc1_a2.mla, mla_ctx) == "decomposed"

    # 3. MoE: shared swiglu alignment + draft MC2 + comm selector
    with pytest.raises(ModelingError, match="NGP#17"):
        rc1_a5.moe.select_shared_swiglu_fused(rc1_a5.moe, 48)
    assert nightly_a5.moe.select_shared_swiglu_fused(nightly_a5.moe, 48) is False
    assert nightly_a5.moe.select_shared_swiglu_fused(nightly_a5.moe, 64) is True
    assert ideal_a5.moe.select_shared_swiglu_fused(ideal_a5.moe, 48) is True

    draft_ctx = DraftMc2Context(
        is_raw_eager=False,
        explicit_comm_mode="auto",
        mc_comm_mode="auto",
        runtime_moe_recipe="standard",
        sharding_comm_mode="auto",
        dynamic_comm_disabled=False,
        dp=1,
        ep=8,
        tp=8,
        num_experts=64,
        draft_tokens=128,
    )
    assert nightly_a5.moe.select_draft_mc2_eligible(nightly_a5.moe, draft_ctx) is True
    assert rc1_a2.moe.select_draft_mc2_eligible(rc1_a2.moe, replace(draft_ctx, ep=4)) is False
    assert rc1_a2.moe.select_draft_mc2_eligible(rc1_a2.moe, draft_ctx) is True
    assert nightly_a5.moe.select_moe_comm_mode(
        nightly_a5.moe,
        MoeCommSelectorInputs("A5", 8, 1, 8, 8, 8, 16, (64, 128), 128),
    ).comm_type == "mc2"

    # 4. Linear / SP-Norm / Speculation / Capture
    assert nightly_a3.linear.select_gdn_prefill_strategy(
        nightly_a3.linear, GdnPrefillContext(True, False, 1, True, True),
    ) == "chunked_5stage"
    assert nightly_a5.linear.select_gdn_prefill_strategy(
        nightly_a5.linear, GdnPrefillContext(True, False, 1, True, True),
    ) == "packed_head_first"
    unit_ctx = UnitOffsetNormContext(False, False, True, True, False)
    assert nightly_a5.sp_norm.select_unit_offset_action(nightly_a5.sp_norm, unit_ctx) == "gamma_shift"
    assert nightly_a5.sp_norm.select_unit_offset_action(nightly_a5.sp_norm, replace(unit_ctx, fp32_residual=True)) == "gemma_native"
    assert nightly_a3.sp_norm.select_unit_offset_action(nightly_a3.sp_norm, unit_ctx) == "gemma_native"
    assert rc1_a5.speculation.resolve_recover_ssm(
        rc1_a5.speculation, SpeculationContext(True, "mtp", 2, None),
    ) is True
    assert eager_a3.speculation.resolve_recover_ssm(
        eager_a3.speculation, SpeculationContext(True, "mtp", 2, None),
    ) is False
    assert rc1_a5.speculation.resolve_recover_ssm(
        rc1_a5.speculation, SpeculationContext(True, "eagle3", 2, None),
    ) is False
    assert rc1_a5.capture.select_capture_bucket(
        CaptureBucketContext("full_decode_only", "decode", 5, (1, 4, 8), (64,)),
    ) == (8, 8)
