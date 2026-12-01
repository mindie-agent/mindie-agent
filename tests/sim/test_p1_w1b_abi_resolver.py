# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave 1b ABI decisions over the frozen planner inputs and sealed catalogs."""

from dataclasses import replace

import pytest
from mindie_agent.sim.hub.abi_resolver import DefaultAbiCapabilityResolver, load_cann_abi_snapshot
from mindie_agent.sim.ir.hub_contracts import (
    AbiCapabilityResolver,
    LayerQuantBinding,
    PrimitiveTableBinding,
    ResolvedHardwareEnv,
    StackBindingPolicy,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.schema.stack import RecipeLoweringBinding, StackLoweringPlan
from mindie_agent.sim.stacks.registry import stack_binding_policy


@pytest.fixture(scope="module")
def snapshots():
    providers = frozenset({"catlass", "fla_npu", "mindie_sd"})
    return {arch: load_cann_abi_snapshot(arch, installed_providers=providers) for arch in ("A2", "A3", "A5")}


@pytest.fixture
def resolve(snapshots):
    resolver: AbiCapabilityResolver = DefaultAbiCapabilityResolver()

    def bind(
        kind,
        *,
        arch="A5",
        role="decode",
        layout="ND",
        dtype="bf16",
        weight="bf16",
        policy=None,
        snapshot=None,
        providers=None,
        **attrs,
    ):
        op = LogicalOpNode(
            "layer.0.op", kind, 0, role, (), (), (), (), "attention", tuple(attrs.items())
        )
        primitive = PrimitiveTableBinding("disabled", "sku", "", (), ())
        hw = ResolvedHardwareEnv("sku", arch, 1, 1 << 36, 0.9, (), (), 1, (), primitive)
        quant = LayerQuantBinding(0, "bf16", "bf16", weight, "bf16", dtype, "stack_default")
        return resolver.resolve_abi(
            logical_op=op,
            hw=hw,
            cann_abi_snapshot=snapshot or (load_cann_abi_snapshot(arch, installed_providers=providers) if providers else snapshots[arch]),
            stack_policy=policy or StackBindingPolicy("vllm-ascend", "decode", "colocated"),
            quant_binding=quant,
            requested_layout=layout,
        )

    return bind


@pytest.mark.parametrize("arch,version", [("A2", 2), ("A3", 2), ("A5", 3)])
def test_sealed_snapshot_uses_exact_shipping_symbols(snapshots, arch, version):
    snapshot = snapshots[arch]
    assert snapshot.soc_arch == arch
    assert snapshot.cann_version.raw_version == "9.3.0"
    assert f"cann_abi_matrix_{arch.lower()}.json#sha256=" in snapshot.source_ref
    assert len(snapshot.source_ref.rsplit("=", 1)[1]) == 64
    assert f"aclnnMoeDistributeDispatchV{version}" in snapshot.available_symbols
    assert ("aclnnFlashMla" in snapshot.available_symbols) == (arch == "A5")
    assert ("aclnnMoeDistributeDispatchV2" in {row.symbol_or_kernel for row in snapshot.entries}) == (arch != "A5")
    # The v2 matrix records this wrapper as unprobed even with MindIE-SD installed.
    assert "aclnnAdaLayerNormV2" not in snapshot.available_symbols


def test_raw_eager_keeps_caller_pins_even_when_unverified(resolve):
    plan = StackLoweringPlan(
        "raw-eager", "eager", (RecipeLoweringBinding("rmsnorm", "analytical"),)
    )
    policy = stack_binding_policy(
        plan,
        phase="decode",
        role="colocated",
        caller_pins=(("lowerings.rmsnorm", "mindie_sd_adalayernorm"),),
    )
    assert policy.stack_bindings == ()
    result = resolve("rmsnorm", policy=policy, providers=frozenset({"fla_npu"}))
    assert result.implementation_id == "mindie_sd_adalayernorm"
    assert result.aclnn_symbol == "aclnnAdaLayerNormV2"
    assert result.binding_origin == "caller"
    assert not result.abi_available
    assert "caller_pin_unverified" in result.fallback_reason

    pinned = replace(
        policy, caller_pins=((*policy.caller_pins, ("layer.0.op", "aclnnGemmaRmsNorm")))
    )
    result = resolve("rmsnorm", policy=pinned)
    assert result.abi_available and result.binding_origin == "caller"
    assert result.aclnn_symbol == "aclnnGemmaRmsNorm"
    assert result.fallback_reason is None

    unpinned = replace(
        policy, caller_pins=(), stack_bindings=(("attention", "fused_infer_attention_score"),)
    )
    result = resolve("attention", policy=unpinned)
    assert result.launch_path == "torch_composite"
    assert "raw-eager:stack_defaults_disabled" in result.fallback_reason


def test_stack_policy_phase_token_domain_and_fallback(resolve, snapshots):
    plan = StackLoweringPlan(
        "vllm-ascend",
        "shipping",
        (
            RecipeLoweringBinding(
                "attention", "fused_infer_attention_score", phase="decode", max_query_tokens=1
            ),
            RecipeLoweringBinding("attention", "another_prefill_implementation", phase="prefill"),
        ),
    )
    policy = stack_binding_policy(plan, phase="decode", role="pd_decode", max_query_tokens=1)
    result = resolve("attention", policy=policy)
    assert result.binding_origin == "stack_policy" and result.abi_available
    assert result.fallback_reason is None
    assert (
        stack_binding_policy(
            plan, phase="decode", role="pd_decode", max_query_tokens=2
        ).stack_bindings
        == ()
    )

    snapshot = replace(snapshots["A5"], available_symbols=frozenset())
    result = resolve("attention", policy=policy, snapshot=snapshot)
    assert result.binding_origin == "auto_default" and not result.abi_available
    assert result.fallback_reason.split(" -> ") == [
        "fused_infer_attention_score:stack_binding_unavailable_or_ineligible",
        "fused_infer_attention_score:symbol_unavailable:aclnnFusedInferAttentionScore",
        "attention_composite",
    ]
    assert (
        "snapshot_arch_mismatch:A3!=A5"
        in resolve("attention", snapshot=snapshots["A3"]).fallback_reason
    )


@pytest.mark.parametrize("phase", ["prefill", "decode", "mixed"])
def test_packed_v41_mqsmla_is_admitted_for_each_span(resolve, phase):
    result = resolve("dsa", role=phase, layout="PACKED_LATENT", local_q_heads=16)
    assert result.implementation_id == "aclnn_mixed_quant_sparse_flash_mla"
    assert result.abi_available and result.fallback_reason is None
    for invalid in ({"arch": "A3"}, {"local_q_heads": 7}, {"kv_heads": 2}, {"head_dim": 256}):
        rejected = resolve("dsa", role=phase, layout="PACKED_LATENT", **invalid)
        assert not rejected.abi_available
        assert "requires_a5_packed_latent_geometry" in rejected.fallback_reason
    assert resolve("dsa").aclnn_symbol == "aclnnSparseFlashMla"


@pytest.mark.parametrize(
    "role,ratio,query,layout",
    [
        ("prefill", 8, 128, "tnd"),
        ("mixed", 8, 10, "n2tgd"),
        ("decode", 8, 10, "n2tgd"),
        ("decode", 9, 9, "tnd"),
    ],
)
def test_mxfp8_qfa_role_and_inclusive_q_scale_layout(
    resolve, snapshots, role, ratio, query, layout
):
    symbol = "cann_ops_transformer.ops.quant_flash_attn"
    facts = dict(
        role=role, fa_quant_mode="mxfp8_qfa", local_gqa_ratio=ratio, max_query_tokens=query
    )
    missing = resolve("attention", **facts)
    assert not missing.abi_available and missing.launch_path == "torch_composite"
    assert f"qfa_mxfp8_{layout}:symbol_unavailable:{symbol}" in missing.fallback_reason
    supplied = load_cann_abi_snapshot("A5", "26.2.rc1", installed_providers=frozenset({"cann_ops_transformer"}))
    available = resolve("attention", snapshot=supplied, **facts)
    assert available.implementation_id == f"qfa_mxfp8_{layout}"
    assert available.abi_available and available.aclnn_symbol == "aclnnQuantFlashAttn"
    assert available.fallback_reason is None


def test_cached_c8_gqa_gathers_nz_before_bf16_fia(resolve):
    facts = dict(arch="A3", fa_quant_mode="int8_c8", role="prefill", layout="NZ")
    result = resolve("attention", prefix_tokens=8192, **facts)
    assert result.implementation_id == "gqa_int8_nz_gather_bf16_fia"
    assert result.aclnn_symbol == "aclnnFusedInferAttentionScore"
    assert (
        resolve("attention", prefix_tokens=0, **facts).implementation_id
        == "fused_infer_attention_score"
    )


def test_mrv2_flashmla_eligibility_and_symbol_fallback(resolve, snapshots):
    facts = dict(mrv2=True, local_q_heads=8, page_size=128, kv_lora_rank=512, rope_dim=64)
    native = resolve("paged_mla", layout="PA_BBND", **facts)
    assert native.implementation_id == "flash_mla_tnd_pa_bbnd_ntd"
    assert native.aclnn_symbol == "aclnnFlashMla" and native.abi_available
    old_arch = resolve("paged_mla", arch="A3", layout="PA_BBND", **facts)
    nz = resolve("paged_mla", layout="NZ", **facts)
    assert all(
        item.abi_available and "ineligible_arch_layout_or_geometry" in item.fallback_reason
        for item in (old_arch, nz)
    )
    without_flash = replace(
        snapshots["A5"], available_symbols=snapshots["A5"].available_symbols - {"aclnnFlashMla"}
    )
    fallback = resolve("paged_mla", layout="PA_BBND", snapshot=without_flash, **facts)
    assert fallback.aclnn_symbol == "aclnnFusedInferAttentionScore"
    assert fallback.fallback_reason.endswith(
        "symbol_unavailable:aclnnFlashMla -> fused_infer_attention_score"
    )


@pytest.mark.parametrize("arch", ["A2", "A3", "A5"])
def test_gdn_prefill_wrapper_uses_arch_and_fla_capability(resolve, arch):
    native = resolve("gdn", arch=arch, role="prefill", local_k_heads=2, local_v_heads=8)
    assert native.abi_available
    assert native.launch_path == ("aclnn" if arch == "A5" else "fla_npu")
    assert native.implementation_id == (
        "gdn_prefill_arch35" if arch == "A5" else "gdn_prefill_fla_chunk64_external_qk_kv"
    )
    assert (
        "ineligible_chunk64"
        in resolve("gdn", arch=arch, role="prefill", key_dim=64).fallback_reason
    )
    assert resolve("gdn", arch=arch).aclnn_symbol == "aclnnRecurrentGatedDeltaRule"
    if arch != "A5":
        assert (
            "fla_npu_unavailable"
            in resolve("gdn", arch=arch, role="prefill", fla_npu_available=False).fallback_reason
        )


def test_kda_beta_contract_depends_on_caller_not_projection_mix(resolve):
    kimi = resolve("kda", kda_caller="kimi", mixed_projections=False)
    glm = resolve("kda", kda_caller="glm", mixed_projections=True)
    assert kimi.aclnn_symbol == glm.aclnn_symbol == "aclnnRecurrentKda"
    assert kimi.implementation_id == "kda_recurrent_fp32_preprocessed_beta"
    assert glm.implementation_id == "kda_recurrent_raw_beta"
    assert resolve("kda", role="prefill").launch_path == "fla_npu"


@pytest.mark.parametrize(
    "arch,ep,experts,topk", [("A2", 4, 128, 8), ("A2", 16, 512, 8), ("A5", 4, 128, 8)]
)
def test_moe_allgather_routes_prepare_and_finalize(resolve, arch, ep, experts, topk):
    facts = dict(arch=arch, ep=ep, num_experts=experts, top_k=topk, num_tokens=1024)
    assert resolve("moe_transport", **facts).implementation_id == "moe_allgather_dp_pcp"
    assert (
        resolve("moe_transport", comm_stage="combine", **facts).implementation_id
        == "moe_reduce_scatter_dp_pcp"
    )
    sp = resolve(
        "moe_transport", sp=True, moe_comm_method="allgather", **{**facts, "num_tokens": 8}
    )
    assert sp.implementation_id == "moe_allgather_ep_sp" and sp.launch_path == "hccl"


@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
def test_arch22_float_dispatch_and_optional_megamoe(resolve, dtype):
    facts = dict(arch="A3", ep=4, num_experts=128, num_tokens=8, dtype=dtype)
    ordinary = resolve("moe_transport", **facts)
    assert ordinary.aclnn_symbol == "aclnnMoeDistributeDispatchV2" and ordinary.comm_quant_mode == 0
    fused = resolve(
        "moe_transport",
        enable_fused_mc2=2,
        providers=frozenset({"cann_ops_transformer"}),
        megamoe_geometry_eligible=True,
        **facts,
    )
    assert fused.launch_path == "megamoe" and fused.fused_mc2_mode == 2 and fused.abi_available
    assert fused.aclnn_symbol == "aclnnMegaMoe"
    absent = resolve("moe_transport", enable_fused_mc2=2, megamoe_geometry_eligible=True, **facts)
    assert absent.fused_mc2_mode == 0 and absent.aclnn_symbol == ordinary.aclnn_symbol
    assert "optional_package_unavailable" in absent.fallback_reason
    ineligible = resolve("moe_transport", enable_fused_mc2=2, providers=frozenset({"cann_ops_transformer"}), **facts)
    assert "ineligible_arch_or_geometry" in ineligible.fallback_reason


def test_missing_megamoe_package_does_not_expand_ordinary_mc2_capacity(resolve):
    result = resolve(
        "moe_transport",
        ep=8,
        top_k=2,
        num_tokens=257,
        enable_fused_mc2=2,
        max_num_batched_tokens=2048,
        megamoe_geometry_eligible=True,
    )
    assert result.implementation_id == "alltoall" and result.fused_mc2_mode == 0
    assert "optional_package_unavailable" in result.fallback_reason


@pytest.mark.parametrize(
    "arch,algorithm,version",
    [("A2", "hierarchy", 2), ("A3", "fullmesh_v2", 2), ("A5", "default", 3)],
)
def test_mc2_alg_and_direction_quantization(resolve, arch, algorithm, version):
    facts = dict(arch=arch, ep=16, num_experts=256, num_tokens=32, mc2_comm_alg=algorithm)
    dispatch = resolve(
        "mc2_dispatch", gate_up_activation="mxfp4" if arch == "A5" else "int8", **facts
    )
    assert dispatch.aclnn_symbol == f"aclnnMoeDistributeDispatchV{version}"
    assert dispatch.mc2_comm_alg == algorithm
    assert dispatch.comm_quant_mode == (4 if arch == "A5" else 2)
    model = resolve("mc2_combine", model_comm_quant_mode=4, **facts)
    per_call = resolve("mc2_combine", model_comm_quant_mode=4, comm_quant_mode=2, **facts)
    override = resolve(
        "mc2_combine",
        model_comm_quant_mode=4,
        comm_quant_mode=2,
        comm_quant_mode_override=0,
        **facts,
    )
    assert model.aclnn_symbol == f"aclnnMoeDistributeCombineV{version}"
    assert model.mc2_comm_alg == algorithm
    assert (model.comm_quant_mode, per_call.comm_quant_mode, override.comm_quant_mode) == (4, 2, 0)


@pytest.mark.parametrize("arch", ["A2", "A3", "A5"])
def test_grouped_moe_router_collective_and_vector_dispatch(resolve, arch):
    router = resolve("moe_routing", arch=arch, router_score="softmax", norm_type=0)
    assert router.aclnn_symbol == "aclnnMoeGatingTopK" and router.abi_available
    assert resolve("grouped_moe", arch=arch).aclnn_symbol == "aclnnGroupedMatmulV4"
    assert resolve("ring_attention_update", arch=arch).aclnn_symbol == "aclnnRingAttentionUpdate"
    a2av = resolve("alltoallv", arch=arch, comm_quant_mode=4)
    assert a2av.abi_available and a2av.launch_path == "hccl" and a2av.comm_quant_mode == 4
    assert resolve("eagle_ffn", arch=arch).abi_available == (arch == "A5")


@pytest.mark.parametrize(
    "arch,dtype,weight,symbol",
    [
        ("A2", "int8", "int4", "aclnnGroupedMatmulSwigluQuantV2"),
        ("A3", "int8", "int8", "aclnnGroupedMatmulSwigluQuantV2"),
        ("A5", "mxfp4", "mxfp4", "aclnnGroupedMatmulSwigluQuantWeightNzV2"),
    ],
)
def test_grouped_swiglu_quant_filters_operand_and_layout_contract(
    resolve, arch, dtype, weight, symbol
):
    facts = dict(arch=arch, dtype=dtype, weight=weight, fuse_swiglu_quant=True)
    native = resolve("grouped_moe", layout="FRACTAL_NZ", **facts)
    assert native.aclnn_symbol == symbol and native.abi_available
    fallback = resolve("grouped_moe", layout="ND", **facts)
    assert fallback.aclnn_symbol == "aclnnGroupedMatmulV4"
    assert "ineligible_dtype_or_layout" in fallback.fallback_reason
    assert (
        resolve("grouped_moe", arch=arch, layout="NZ", catlass_grouped_gemm=True).launch_path
        == "catlass"
    )
