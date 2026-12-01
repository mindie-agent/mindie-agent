# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Feature precedence, legality and sealed ABI verification contracts."""

from collections import Counter
from dataclasses import replace

import pytest
from mindie_agent.sim.backends.abi_registry import default_sku_for_arch, load_abi_snapshots
from mindie_agent.sim.feature_mechanisms import (
    VLLM_ASCEND_MANIFEST_PATH,
    load_runtime_stack_manifest,
)
from mindie_agent.sim.hub.abi_resolver import DefaultAbiCapabilityResolver, load_cann_abi_snapshot
from mindie_agent.sim.hub.feature_resolver import FeatureMechanismResolver, FeatureRequestOptions
from mindie_agent.sim.ir import ResolvedWeightQuant
from mindie_agent.sim.ir.feature_plan import FineGrainedTpConfig, ServingAndOffloadFeatureConfig
from mindie_agent.sim.ir.hub_contracts import (
    LayerQuantBinding,
    PrimitiveTableBinding,
    ResolvedHardwareEnv,
    StackBindingPolicy,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, ParallelTopology
from mindie_agent.sim.schema.abi import AbiQueryKey, OperandPortSig
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.stacks.registry import load_manifest_stack
from mindie_agent.sim.stacks.vllm_ascend.profiles import (
    load_vllm_ascend_manifest,
    resolve_manifest_bindings,
)

pytestmark = pytest.mark.tier0


def test_deepseek_catalog_candidates_are_sealed_and_unavailable():
    catalogs = load_abi_snapshots()
    common = {"deepgemm_ascend": 31, "deepep_ascend": 13, "deepselect": 2, "tilekernels": 3}
    for arch, expected in (
        ("A3", common), ("A5", {**common, "flash_mla_ascend": 4, "deepinfer": 4}),
    ):
        rows = tuple(entry for entry in catalogs[arch].entries if entry.optional_provider_pkg in expected)
        assert Counter(entry.optional_provider_pkg for entry in rows) == expected
        assert all(not entry.available_on_device and not entry.verified_cann_versions for entry in rows)
        assert all(not entry.device_kernel_expansion and not entry.probe_signature_sha256 for entry in rows)
    assert not any(entry.optional_provider_pkg in {"flash_mla_ascend", "deepinfer", "deepjit"}
                   for entry in catalogs["A3"].entries)


def _hardware(arch):
    sku = default_sku_for_arch(arch)
    return ResolvedHardwareEnv(sku, arch, 1, 1 << 36, 0.9, (), (), 1, (),
                               PrimitiveTableBinding("disabled", sku, "", (), ()))


_QUANT = LayerQuantBinding(0, "int8", "int8", "int8", "bf16", "int8", "stack_default")
_MODEL = ModelSpec("example", 1, 4096, 32, 128, 8192, 32768, num_experts=128, top_k=8, moe_intermediate_size=2048)


def _features(request, *, arch="A3", stack="vllm-ascend", topology=None, model=_MODEL, role="pd_decode"):
    return FeatureMechanismResolver().resolve(
        hw=_hardware(arch), weight_quant=ResolvedWeightQuant(model.name, None, (_QUANT,)),
        abi_snapshot=load_cann_abi_snapshot(arch), stack_policy=StackBindingPolicy(stack, "decode", role),
        request=request, model=model, topology=topology or ParallelTopology(1, 1, 1, 1, False),
    )


def test_typed_feature_precedence_and_prefix_alignment():
    topology = ParallelTopology(4, 1, 4, 1, False)
    request = FeatureRequestOptions(sp=False, env_enable_flashcomm1=True, enable_prefix_caching=True,
                                    exclude_optimizations=frozenset({"gmm_swiglu_quant_fusion"}))
    plan = _features(request, topology=topology)
    assert not plan.parallel.sp_enabled
    assert "gmm_swiglu_quant_fusion" in plan.disabled_feature_ids
    assert plan.serving.enable_prefix_caching and plan.speculative.mamba_cache_mode == "align"
    with pytest.raises(ModelingError, match="conflicting_feature_request:sequence_parallel"):
        _features(replace(request, sp=True, exclude_optimizations=frozenset({"sequence_parallel"})), topology=topology)
    assert load_vllm_ascend_manifest()["manifest_revision"].startswith("0744daa")


def test_v2_stack_manifest_binding_reaches_both_feature_paths():
    path = VLLM_ASCEND_MANIFEST_PATH
    assert load_manifest_stack(path).capabilities().stack_id == "vllm-ascend"
    profile = load_runtime_stack_manifest(path)
    hits = resolve_manifest_bindings("shipping", _MODEL, "A5", phase="decode", capabilities={"has_gqa": True})
    binding = next(binding for binding in hits if binding.mechanism_id == "qkv_norm_rope_fusion")
    assert binding in profile.bindings
    assert binding.lowering_pass_id == "qkv_norm_rope_triton"
    assert dict(binding.options)["binding_id"] == "qkv_norm_rope_triton"
    assert "qkv_norm_rope" in _features(FeatureRequestOptions(), arch="A5").fusions.enabled_passes


@pytest.mark.parametrize(
    "rule, options, topology, arch",
    [
        ("MX-01", FeatureRequestOptions(enable_dbo=True), None, "A3"),
        ("MX-02", FeatureRequestOptions(sp=True, quantized_allreduce_dtype="int8"), ParallelTopology(4, 1, 4, 1, False), "A2"),
        ("MX-03", FeatureRequestOptions(sp=True), None, "A3"),
        ("MX-04", FeatureRequestOptions(enable_fused_mc2=1, multistream_overlap_shared_expert=True), ParallelTopology(2, 1, 2, 1, False), "A3"),
        ("MX-05", FeatureRequestOptions(enable_fused_mc2=3), None, "A2"),
        ("MX-06", FeatureRequestOptions(enable_mlapo=True), None, "A3"),
        ("MX-07", FeatureRequestOptions(finegrained_tp=FineGrainedTpConfig(oproj_tp=2)), None, "A3"),
        ("MX-08", FeatureRequestOptions(sparse_kv_offload=True), None, "A5"),
        ("MX-09", FeatureRequestOptions(), ParallelTopology(2, 1, 1, 1, False, dcp=2), "A3"),
        ("MX-10", FeatureRequestOptions(wy_cube_speculative_verify=True), None, "A3"),
        ("MX-11", FeatureRequestOptions(force_eplb_mode="sp_mc2"), None, "A3"),
        ("MX-12", FeatureRequestOptions(eplb_mode="dynamic"), None, "A3"),
        ("MX-13", FeatureRequestOptions(quantized_allreduce_dtype="mxfp8"), None, "A3"),
        ("MX-15", FeatureRequestOptions(enable_kv_nz=True), None, "A3"),
    ],
)
def test_explicit_incompatible_features_reject(rule, options, topology, arch):
    with pytest.raises(ModelingError, match=rule):
        _features(options, topology=topology, arch=arch)
    plan = _features(replace(options, allow_rejected_plan=True), topology=topology, arch=arch)
    assert any(state.reason.startswith(rule) for state in plan.rejected_features)


def test_capture_downgrade_and_raw_eager_defaults():
    request = FeatureRequestOptions(graph_capture_mode="FULL_DECODE_ONLY", enable_npugraph_ex=True,
                                    breakable_cudagraph=True, serving=ServingAndOffloadFeatureConfig())
    with pytest.raises(ModelingError, match="MX-14"):
        _features(request, stack="raw-eager")
    plan = _features(request, topology=ParallelTopology(1, 1, 1, 1, False, kvpp_group_size=2))
    assert plan.capture.capture_mode == "PIECEWISE" and not plan.capture.enable_npugraph_ex
    eager = _features(FeatureRequestOptions(), stack="raw-eager")
    assert eager.capture.raw_eager_baseline and not eager.fusions.resource_fusion


def test_qfa_joint_io_and_release_provider():
    hw = _hardware("A5")
    provider = frozenset({"cann_ops_transformer"})
    abi_id = "cann_ops_transformer.ops.quant_flash_attn"
    operands = (
        OperandPortSig("q", "fp8_e4m3fn", "TND", False, (8, 8, 128), "mx_fp8", (32,), "fp8_e8m0", ()),
        *(OperandPortSig(role, "fp8_e4m3fn", "PA_NZ", False, (2, 1, 4, 512, 32), "mx_fp8", (32,), "fp8_e8m0", ())
          for role in ("k", "v")),
        OperandPortSig("q_descale", "fp8_e8m0", "N2TGD", False, (1, 4, 8, 2, 2), "none", (), "none", ()),
        *(OperandPortSig(role, "fp8_e8m0", "PA_NZ", False, (2, 1, 2, 512, 2), "none", (), "none", ())
          for role in ("k_descale", "v_descale")),
        OperandPortSig("block_table", "int32", "ND", False, (1, 2), "none", (), "none", ()),
    )
    output = OperandPortSig("attn_out", "bf16", "TND", False, (8, 8, 128), "none", (), "none", ())
    query = AbiQueryKey(
        soc_arch="A5", sku_id=hw.canonical_sku, abi_id=abi_id,
        graph_motif="attention", model_scope="target", draft_quant_mode="none",
        pr_track="shipping", operands=operands, outputs=(output,), rank_placement="local",
        world_size=1, comm_group_id="none", comm_domain_width=1, comm_dtype="none",
        reduction_kind="none", activation_kind="none", activation_params=(), has_bias=False,
        has_active_mask=False, dispatch_quant_mode=0, shared_experts_per_rank=0, top_k=0,
        moe_expert_num=0, qk_rope_head_dim=0, mla_variant="none", sfa_dcp_active=False,
        pcp_size=1, kv_cache_dtype="mxfp8", has_kpool_indexer=False, dcp_size=1,
        is_act_and_mul=False, enabled_stack_passes=frozenset(), stack_or_cann_version="26.2.rc1",
    )
    op = LogicalOpNode("attn", "attention", 0, "decode", (), (), (), (), "attention",
                       (("fa_quant_mode", "mxfp8_qfa"), ("local_gqa_ratio", 8), ("max_query_tokens", 8)))

    def bind(invocation, release="26.2.rc1", providers=provider):
        return DefaultAbiCapabilityResolver().resolve_abi(
            logical_op=op, hw=hw, cann_abi_snapshot=load_cann_abi_snapshot("A5", release, installed_providers=providers),
            stack_policy=StackBindingPolicy("vllm-ascend", "decode", "colocated"), quant_binding=_QUANT,
            requested_layout="PA_NZ", abi_query=invocation,
        )

    admitted = bind(query)
    assert admitted.abi_available and admitted.abi_id == abi_id
    assert admitted.abi_verification_basis == "verified_shipping"
    assert admitted.aclnn_symbol == "aclnnQuantFlashAttn"
    assert admitted.device_kernel_expansion == ("QuantFlashAttn",)
    wrong_layout = replace(operands[3], layout="ND")
    rejected = bind(replace(query, operands=(*operands[:3], wrong_layout, *operands[4:])))
    assert not rejected.abi_available and "rejected_dtype" in rejected.fallback_reason
    rejected = bind(replace(query, outputs=(replace(output, dtype="fp32"),)))
    assert not rejected.abi_available and "output_tuple_mismatch" in rejected.fallback_reason
    assert not bind(query, providers=frozenset()).abi_available
    assert not bind(query, release="9.2").abi_available
