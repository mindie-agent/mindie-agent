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

import ast
from collections import Counter
from ctypes import sizeof
from dataclasses import replace
from math import inf, nextafter
from pathlib import Path

import pytest
from mindie_agent.contracts.cann_abi import parse_cann_version
from mindie_agent.contracts.ir.types import MeshAxis
from mindie_agent.sim.backends.abi_registry import default_sku_for_arch, load_abi_snapshots
from mindie_agent.sim.hub.abi_resolver import (
    DefaultAbiCapabilityResolver,
    load_cann_abi_snapshot,
    mqsmla_heads_supported,
    resolve_abi_registry,
)
from mindie_agent.sim.hub.feature_resolver import FeatureMechanismResolver, FeatureRequestOptions
from mindie_agent.sim.hub.lowering.values import ordered_edges
from mindie_agent.sim.ir import ResolvedWeightQuant, cache_abi, linear_sharding
from mindie_agent.sim.ir.bindings import DTypeCode, RuntimeEnvSemantics
from mindie_agent.sim.ir.cache_abi import CacheStateABI
from mindie_agent.sim.ir.domain_types import AbiPinBinding, KernelId, StackBindingEntry
from mindie_agent.sim.ir.feature_plan import ServingAndOffloadFeatureConfig
from mindie_agent.sim.ir.hub_contracts import (
    LayerQuantBinding,
    PrimitiveTableBinding,
    ResolvedHardwareEnv,
    StackBindingPolicy,
)
from mindie_agent.sim.ir.linear_sharding import LinearShardingPlan
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, ParallelTopology, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    OpPortContract,
    OpShardingContract,
    SequenceParallelDeclaration,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot
from mindie_agent.sim.prediction.runtime.contracts import (
    EngineObserver,
    MsimObsRecord,
    MsimSyncKind,
    SettledFrontier,
    SyncKind,
)
from mindie_agent.sim.resolve.stack_rules import (
    TRAIT_IMPLEMENTATION_RULES,
    VLLM_ASCEND_RC1_PROFILE,
    lookup_trait_rules,
    resolve_stack_profile,
)
from mindie_agent.sim.schema import parallel as schema_parallel
from mindie_agent.sim.schema.abi import AbiQueryKey, OperandPortSig
from mindie_agent.sim.schema.common import ModelingError, UnmodeledCapabilityError
from mindie_agent.sim.schema.export_format import (
    EXPOSED_BUCKET_MAP,
    plan_artifact_set,
    resolve_dual_output_paths,
)
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.operators import StateEffect
from mindie_agent.sim.schema.overrides import Override
from mindie_agent.sim.schema.report import StepKpiReceipt
from scripts.ci.check_sim_decouple import ESSENCE, check_ag021, module_findings
from tests.sim.hub._fixtures import KV_QUANT_FP8


def _mqsmla_query(
    *,
    soc_arch: str = "A5",
    sku_id: str = "Ascend950DT_9582",
    pr_track: str = "shipping",
    quant_mode: str | None = KV_QUANT_FP8,
    active_q: int = 1,
    heads: int = 128,
    batch: int = 1,
    compressed_cache: bool = True,
    topk_present: bool = False,
    topk: int = 0,
    head_dim: int = 512,
    page_size: int = 64,
    pages: int = 8,
) -> AbiQueryKey:
    version = load_cann_abi_snapshot(soc_arch).cann_version.raw_version
    is_dsl = quant_mode is None
    abi_id = "tilelang_dsl.mixed_quant_sparse_flash_mla" if is_dsl else "aclnnMixedQuantSparseFlashMla"
    motif = "mixed_quant_sparse_flash_mla_dsl" if is_dsl else "mixed_quant_sparse_flash_mla"
    if is_dsl:
        ori = OperandPortSig.create("ori_kv", "fp8_e4m3fn", "PA_BBND", False, (pages, page_size, 1, 544), "packed_kv_544", (64,), "bf16", ())
        cmp_kv = OperandPortSig.create("cmp_kv", "fp4_e2m1", "PA_BBND", False, (pages, page_size, 1, 320), "packed_kv_320", (64,), "bf16", ())
    else:
        kv_bytes = 584 if quant_mode == "mxfp8" else 608
        qmode = f"packed_kv_{kv_bytes}"
        ori = OperandPortSig.create("ori_kv", "fp8_e4m3fn", "PA_BBND", False, (pages, page_size, 1, kv_bytes), qmode, (64,), "bf16", ())
        cmp_kv = OperandPortSig.create("cmp_kv", "fp8_e4m3fn", "PA_BBND", False, (pages, page_size, 1, kv_bytes), qmode, (64,), "bf16", ())
    bt = OperandPortSig.create("ori_block_table", "int32", "ND", False, (batch, pages), "none", (), "none", ())
    sqo = OperandPortSig.create("seqused_ori_kv", "int32", "ND", False, (batch,), "none", (), "none", ())
    snk = OperandPortSig.create("sinks", "fp32", "ND", False, (heads,), "dense", (), "none", ())
    meta = OperandPortSig.create("metadata", "int32", "ND", False, (16,), "none", (), "none", ())
    tail = [ori]
    if compressed_cache:
        tail.append(cmp_kv)
        if topk_present and topk > 0:
            tail.append(OperandPortSig.create("cmp_sparse_indices", "int32", "ND", False, (active_q, 1, topk), "none", (), "none", ()))
        tail.extend((bt, OperandPortSig.create("cmp_block_table", "int32", "ND", False, (batch, pages), "none", (), "none", ()), sqo))
        tail.append(OperandPortSig.create("seqused_cmp_kv", "int32", "ND", False, (batch,), "none", (), "none", ()))
        tail.extend((snk, meta))
    else:
        tail.extend((bt, sqo, snk, meta))
    operands = (OperandPortSig.create("q", "bf16", "ND", False, (active_q, heads, head_dim), "dense", (), "none", ()), *tail)
    outputs = (OperandPortSig.create("attn_out", "bf16", "ND", False, (active_q, heads, head_dim), "none", (), "none", ()),)
    return AbiQueryKey.create(
        soc_arch=soc_arch,
        sku_id=sku_id,
        abi_id=abi_id,
        graph_motif=motif,
        model_scope="target",
        draft_quant_mode="none",
        pr_track=pr_track,
        operands=operands,
        outputs=outputs,
        rank_placement="local",
        world_size=1,
        comm_group_id="none",
        comm_domain_width=1,
        comm_dtype="none",
        reduction_kind="none",
        activation_kind="none",
        activation_params=(),
        has_bias=False,
        has_active_mask=False,
        dispatch_quant_mode=-1,
        shared_experts_per_rank=0,
        top_k=0,
        moe_expert_num=0,
        qk_rope_head_dim=64,
        mla_variant="latent_mla",
        sfa_dcp_active=False,
        pcp_size=1,
        kv_cache_dtype="fp8_e4m3",
        has_kpool_indexer=False,
        dcp_size=1,
        is_act_and_mul=False,
        enabled_stack_passes=frozenset(),
        stack_or_cann_version=version,
    )

pytestmark = pytest.mark.tier0


@pytest.mark.parametrize("recipe", ("hc_mix", "hc_post_mix"))
def test_mhc_sequence_parallel_input_remains_a_data_edge(recipe):
    shape = (8, 32)
    tensor = TensorSpec("x", shape, DTypeCode.BF16, 8 * 32 * 2)
    shard_node = LogicalOpNode(
        "shard", "barrier", 0, "decode", (tensor,), (tensor,), (), (), "barrier",
        sharding=OpShardingContract(sequence_parallel=Slot.of(SequenceParallelDeclaration(True))),
        ports=OpPortContract(materialization=Slot.of("view")),
    )
    mix_node = replace(shard_node, op_id="mix", semantic_kind="mhc", quant_role="mhc", data_deps=(shard_node.op_id,))
    assert ordered_edges(mix_node, {shard_node.op_id: shard_node}) == ((shard_node.op_id,), ())


def test_deepseek_catalog_candidates_are_sealed_and_unavailable():
    catalogs = load_abi_snapshots()
    common = {"deepgemm_ascend": 31, "deepep_ascend": 13, "deepselect": 2, "tilekernels": 3}
    for arch, expected in (
        ("A3", common), ("A5", {**common, "flash_mla_ascend": 4, "deepinfer": 4}),
    ):
        rows = tuple(entry for entry in catalogs[arch].entries if entry.optional_provider_pkg.value_or("") in expected)
        assert Counter(entry.optional_provider_pkg.value for entry in rows) == expected
        assert all(not entry.available_on_device and not entry.verified_cann_versions for entry in rows)
        assert all(not entry.device_kernel_expansion and entry.probe_signature_sha256 for entry in rows)
    assert not any(entry.optional_provider_pkg.value_or("") in {"flash_mla_ascend", "deepinfer", "deepjit"}
                   for entry in catalogs["A3"].entries)


def _hardware(arch):
    sku = default_sku_for_arch(arch)
    return ResolvedHardwareEnv(sku, arch, 1, 1 << 36, 0.9, (), (), 1, (),
                               PrimitiveTableBinding("disabled", sku, "", (), ()))


_QUANT = LayerQuantBinding(0, "int8", "int8", "int8", "bf16", DTypeCode.INT8, "stack_default")
_MODEL = ModelSpec("example", 1, 4096, 32, 128, 8192, 32768, num_experts=128, top_k=8, moe_intermediate_size=2048)


def _features(request, *, arch="A3", stack="vllm-ascend", topology=None, model=_MODEL, role="pd_decode"):
    return FeatureMechanismResolver().resolve(
        hw=_hardware(arch), weight_quant=ResolvedWeightQuant(model.name, Slot(), (_QUANT,)),
        abi_snapshot=load_cann_abi_snapshot(arch), stack_policy=StackBindingPolicy(stack, "decode", role),
        request=request, model=Slot.of(model), topology=topology or ParallelTopology(1, 1, 1, 1, False),
    )


def test_typed_feature_precedence_and_prefix_alignment():
    topology = ParallelTopology(4, 1, 4, 1, False)
    request = FeatureRequestOptions(sp=Override.of(False), env_enable_flashcomm1=Override.of(True), enable_prefix_caching=Override.of(True),
                                    exclude_optimizations=frozenset({"gmm_swiglu_quant_fusion"}))
    plan = _features(request, topology=topology)
    assert not plan.parallel.sp_enabled
    assert "gmm_swiglu_quant_fusion" in plan.disabled_feature_ids
    assert plan.serving.enable_prefix_caching and plan.speculative.mamba_cache_mode == "align"
    with pytest.raises(ModelingError, match="conflicting_feature_request:sequence_parallel"):
        _features(replace(request, sp=Override.of(True), exclude_optimizations=frozenset({"sequence_parallel"})), topology=topology)
    assert VLLM_ASCEND_RC1_PROFILE.stack_id == "vllm_ascend"


@pytest.mark.parametrize("ep", [4, 8])
def test_flashcomm1_tp1_does_not_request_sequence_parallel(ep):
    request = FeatureRequestOptions(env_enable_flashcomm1=Override.of(True))
    plan = _features(request, topology=ParallelTopology(1, ep, ep, 1, False))
    assert not plan.parallel.sp_enabled
    assert not plan.essence.sequence_parallel.enabled
    assert not plan.rejected_features


@pytest.mark.parametrize(("ep", "pp"), [(2, 1), (2, 2)])
def test_flashcomm1_rejects_invalid_tp_mesh(ep, pp):
    request = FeatureRequestOptions(env_enable_flashcomm1=Override.of(True))
    with pytest.raises(ModelingError, match="MX-03"):
        _features(request, topology=ParallelTopology(4, 1, ep, pp, False))


@pytest.mark.parametrize(("tp", "admitted"), [(4, False), (2, True), (1, True)])
def test_a5_mqsmla_ngp15_local_head_domain(tp, admitted):
    heads = 128 // tp
    assert mqsmla_heads_supported(heads) is admitted
    query = _mqsmla_query(
        quant_mode=KV_QUANT_FP8, active_q=1, heads=heads, batch=1,
        compressed_cache=True, topk_present=True, topk=128,
    )
    verdict = resolve_abi_registry().verify(query)
    assert (verdict.status == "admitted_shipping") is admitted
    if not admitted:
        assert "mqsmla_local_q_heads=32:requires_n1_ge_64" in verdict.rejection_reason


@pytest.mark.parametrize(("arch", "symbol"), [
    ("A5", "KvCompressEpilogV2"),
    ("A5", "SwigluGroupQuant"),
    ("A5", "GroupedMatmulSituQuant"),
    ("A5", "SituMxQuant"),
    ("A5", "aclnnRmsNormDynamicMxQuant"),
    ("A3", "MlaPreprocess"),
    ("A3", "aclnnMoeGatingTopKHash"),
    ("A5", "aclnnMoeGatingTopKHash"),
    ("A5", "_scatter_k_scale_kernel"),
    ("A5", "fused_gdn_prepare_kernel"),
    ("A5", "fused_qkvzba_split_reshape_cat_kernel"),
    ("A5", "ScatterNdUpdateSk"),
])
def test_wave_b_c_u65_catalog_seals(arch, symbol):
    registry = resolve_abi_registry()
    (row,) = registry.lookup(symbol, arch)
    assert row.dtype_tuple and len(row.dtype_tuple) == len(row.allowed_output_tuples)
    assert row.probe_signature_sha256 and row.source_ref.source_sha256
    assert row.symbol_or_kernel in load_cann_abi_snapshot(arch).available_symbols


def test_kv_compressor_abi_pin_precedence():
    source = _mqsmla_query(
        quant_mode=KV_QUANT_FP8, active_q=1, heads=64, batch=1,
        compressed_cache=True, topk_present=True, topk=128,
    )
    cache = OperandPortSig.create("cache", "uint8", "ND", False, (1, 128, 1, 584), "none", (), "none", ())
    values = OperandPortSig.create("x", "bf16", "ND", False, (1, 512), "dense", (), "none", ())
    slots = OperandPortSig.create("slot_mapping", "int32", "ND", False, (1,), "none", (), "none", ())
    v1, v2 = "aclnnKvCompressEpilog", "KvCompressEpilogV2"
    query = replace(source, abi_id=v2, operands=(cache, values, slots), outputs=(cache,),
                    graph_motif="kv_compress_epilog", has_kpool_indexer=False)
    op = LogicalOpNode("s0.l0.compress", "kv_compress", 0, "decode", (), (), (), (), "kv_compress_epilog")
    policy = StackBindingPolicy("vllm-ascend", "decode", "colocated")

    def bind(*, stack_pin="", caller_pin=""):
        return DefaultAbiCapabilityResolver().resolve_abi(
            logical_op=op, hw=_hardware("A5"), cann_abi_snapshot=load_cann_abi_snapshot("A5"),
            stack_policy=replace(
                policy,
                stack_bindings=(StackBindingEntry(op.op_id, KernelId(stack_pin)),) if stack_pin else (),
                caller_pins=(AbiPinBinding(op.op_id, KernelId(caller_pin)),) if caller_pin else (),
            ),
            quant_binding=_QUANT, requested_layout="ND", abi_query=Slot.of(query),
        )

    automatic = bind()
    stack = bind(stack_pin=v1)
    caller = bind(stack_pin=v1, caller_pin=v2)
    assert (automatic.abi_id, automatic.binding_origin) == (v2, "auto_default")
    assert (stack.abi_id, stack.binding_origin) == (v1, "stack_policy")
    assert (caller.abi_id, caller.binding_origin) == (v2, "caller")
    with pytest.raises(UnmodeledCapabilityError, match="caller_abi_unavailable"):
        bind(stack_pin=v1, caller_pin="unavailable")


def test_v2_stack_manifest_binding_reaches_both_feature_paths():
    profile = resolve_stack_profile("vllm-ascend", "v0.34.0-rc1")
    assert profile.stack_id == "vllm_ascend"
    assert TRAIT_IMPLEMENTATION_RULES
    rules = lookup_trait_rules("attention", "gqa", "A5", track=profile.track)
    assert rules
    assert "qkv_norm_rope" in _features(FeatureRequestOptions(), arch="A5").fusions.enabled_passes


@pytest.mark.parametrize(
    "rule, options, topology, arch",
    [
        ("MX-01", FeatureRequestOptions(dual_batch_overlap=Override.of(True)), None, "A3"),
        ("MX-02", FeatureRequestOptions(sp=Override.of(True), quantized_allreduce_dtype=Override.of("int8")), ParallelTopology(4, 1, 4, 1, False), "A2"),
        ("MX-03", FeatureRequestOptions(sp=Override.of(True)), None, "A3"),
        ("MX-04", FeatureRequestOptions(enable_fused_mc2=Override.of(1), multistream_overlap_shared_expert=Override.of(True)), ParallelTopology(2, 1, 2, 1, False), "A3"),
        ("MX-05", FeatureRequestOptions(enable_fused_mc2=Override.of(3)), None, "A2"),
        ("MX-06", FeatureRequestOptions(enable_mlapo=Override.of(True)), None, "A3"),
        ("MX-07", FeatureRequestOptions(linear_sharding=LinearShardingPlan((("attention_output", 2),))), None, "A3"),
        ("MX-08", FeatureRequestOptions(sparse_kv_offload=Override.of(True)), None, "A5"),
        ("MX-09", FeatureRequestOptions(), ParallelTopology(2, 1, 1, 1, False, dcp=2), "A3"),
        ("MX-10", FeatureRequestOptions(wy_cube_speculative_verify=Override.of(True)), None, "A3"),
        ("MX-11", FeatureRequestOptions(force_eplb_mode="sp_mc2"), None, "A3"),
        ("MX-12", FeatureRequestOptions(eplb_mode="dynamic"), None, "A3"),
        ("MX-13", FeatureRequestOptions(quantized_allreduce_dtype=Override.of("mxfp8")), None, "A3"),
        ("MX-15", FeatureRequestOptions(enable_kv_nz=Override.of(True)), None, "A3"),
    ],
)
def test_explicit_incompatible_features_reject(rule, options, topology, arch):
    with pytest.raises(ModelingError, match=rule):
        _features(options, topology=topology, arch=arch)
    plan = _features(replace(options, allow_rejected_plan=True), topology=topology, arch=arch)
    assert any(state.reason.startswith(rule) for state in plan.rejected_features)


def test_capture_downgrade_and_raw_eager_defaults():
    request = FeatureRequestOptions(graph_capture_mode=Override.of("FULL_DECODE_ONLY"), enable_npugraph_ex=Override.of(True),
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
        OperandPortSig.create("q", "fp8_e4m3fn", "TND", False, (8, 8, 128), "mx_fp8", (32,), "fp8_e8m0", ()),
        *(OperandPortSig.create(role, "fp8_e4m3fn", "PA_NZ", False, (2, 1, 4, 512, 32), "mx_fp8", (32,), "fp8_e8m0", ())
          for role in ("k", "v")),
        OperandPortSig.create("q_descale", "fp8_e8m0", "N2TGD", False, (1, 4, 8, 2, 2), "none", (), "none", ()),
        *(OperandPortSig.create(role, "fp8_e8m0", "PA_NZ", False, (2, 1, 2, 512, 2), "none", (), "none", ())
          for role in ("k_descale", "v_descale")),
        OperandPortSig.create("block_table", "int32", "ND", False, (1, 2), "none", (), "none", ()),
    )
    output = OperandPortSig.create("attn_out", "bf16", "TND", False, (8, 8, 128), "none", (), "none", ())
    query = AbiQueryKey.create(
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

    def bind(invocation, release="26.2.rc1", providers=provider, caller_pins=(), snapshot_providers=None):
        runtime_env = RuntimeEnvSemantics(parse_cann_version(release), installed_providers=providers)
        return DefaultAbiCapabilityResolver().resolve_abi(
            logical_op=op, hw=replace(hw, runtime_env=Slot.of(runtime_env)),
            cann_abi_snapshot=load_cann_abi_snapshot(
                "A5", release, installed_providers=providers if snapshot_providers is None else snapshot_providers,
            ),
            stack_policy=StackBindingPolicy("vllm-ascend", "decode", "colocated",
                                            tuple(AbiPinBinding(selector, KernelId(pin)) for selector, pin in caller_pins)), quant_binding=_QUANT,
            requested_layout="PA_NZ", abi_query=EMPTY_SLOT if invocation is None else Slot.of(invocation),
        )

    admitted = bind(query)
    assert admitted.abi_available and admitted.abi_id == abi_id
    assert admitted.abi_verification_basis == "verified_shipping"
    assert admitted.aclnn_symbol == "aclnnQuantFlashAttn"
    assert admitted.device_kernel_expansion == ("QuantFlashAttn",)
    wrong_layout = replace(operands[3], layout="ND")
    with pytest.raises(UnmodeledCapabilityError, match="rejected_dtype"):
        bind(replace(query, operands=(*operands[:3], wrong_layout, *operands[4:])))
    with pytest.raises(UnmodeledCapabilityError, match="output_tuple_mismatch"):
        bind(replace(query, outputs=(replace(output, dtype="fp32"),)))
    with pytest.raises(UnmodeledCapabilityError, match="executable_abi_unavailable"):
        bind(query, providers=frozenset())
    with pytest.raises(UnmodeledCapabilityError, match="executable_abi_unavailable"):
        bind(query, providers=frozenset(), snapshot_providers=provider)
    with pytest.raises(UnmodeledCapabilityError, match="executable_abi_unavailable"):
        bind(query, release="9.2")
    pins = (("attn", abi_id),)
    assert bind(query, caller_pins=pins).binding_origin == "caller"
    with pytest.raises(UnmodeledCapabilityError, match="caller_abi_unavailable.*symbol_unavailable"):
        bind(query, providers=frozenset(), caller_pins=pins)
    with pytest.raises(UnmodeledCapabilityError, match="caller_abi_unavailable.*caller_abi_query_required"):
        bind(None, caller_pins=pins)


def test_ag021_rejects_discarded_essence_reads():
    essence = ast.parse("class EngineFeatureEssenceIR:\n    microbatch: int\n    capture: int")
    evaluated = """
from mindie_agent.contracts.ir.capability import CapabilityGap
from mindie_agent.sim.ir.feature_plan import EngineFeatureEssenceIR
from mindie_agent.sim.prediction.execution import evaluate_plan

def evaluate_policy(policy: EngineFeatureEssenceIR):
    ignored = policy.capture
    return evaluate_plan(policy.microbatch)
"""
    physics = Path("mindie_agent/sim/hub/evaluator.py")
    dispatch = Path("mindie_agent/sim/prediction/execution/__init__.py")
    modules = {
        ESSENCE: essence,
        physics: ast.parse(evaluated),
        dispatch: ast.parse("def evaluate_plan(microbatches):\n    return 2 * microbatches"),
    }
    findings = tuple(check_ag021(modules))
    assert [(item.rule, item.line) for item in findings] == [("AG021", 3)]
    assert "capture" in findings[0].message
    guarded = evaluated.replace(
        "    ignored = policy.capture",
        '''    if policy.capture:
        return CapabilityGap("capture", "unsupported", "simulation", "sim_core", "", "capture", "unsupported")''',
    )
    assert tuple(check_ag021({**modules, physics: ast.parse(guarded)})) == ()
    mutated = guarded.replace("evaluate_plan(policy.microbatch)", "evaluate_plan(1)")
    findings = tuple(check_ag021({**modules, physics: ast.parse(mutated)}))
    assert [(item.rule, item.line) for item in findings] == [("AG021", 2)]
    assert "microbatch" in findings[0].message


def test_decouple_keeps_provenance_and_expires_cutover_exemption():
    tree = ast.parse("""
from mindie_agent.sim.schema.datapath import SourceRef as Upstream
ref = Upstream("vllm_ascend", "main", "vllm_ascend/file.py")
ENABLE = "enable_dbo"
""")
    path = Path("mindie_agent/sim/schema/case.py")
    ordered = frozenset({path})
    for phase in ("b1_core", "b2_spine"):
        assert tuple(module_findings(path, tree, phase, ordered)) == ()
    findings = tuple(module_findings(path, tree, "b4_strict", ordered))
    assert [(finding.line, finding.message) for finding in findings] == [(4, "vendor symbol enable_dbo")]
    abi_path = Path("mindie_agent/sim/schema/abi.py")
    provenance = ast.parse('vllm_ascend_track = "merged"\nvllm_ascend_ref = "main"')
    assert len(tuple(module_findings(abi_path, provenance, "b4_strict"))) == 2
    assert len(tuple(module_findings(path, provenance, "b4_strict"))) == 2


def test_decouple_metadata_exceptions_require_declarations():
    catalog_path = Path("mindie_agent/sim/catalog/implementation_evidence.py")
    catalog = ast.parse("""
CITATION = SourceEvidenceSpec("vllm-project/vllm-ascend/ops.py")
ROWS = {"recipe": _s("ffn", "role", "vllm-ascend", (), "vllm-ascend/recipe.py", "existing")}
if SourceEvidenceSpec("vllm-ascend").reference:
    pass
""")
    assert [(item.line, item.message) for item in module_findings(catalog_path, catalog, "b4_strict")] == [
        (3, "vendor symbol vllm-ascend"),
        (4, "vendor symbol vllm-ascend"),
    ]

    abi_path = Path("mindie_agent/sim/hub/abi_resolver.py")
    abi = ast.parse("""
ABI_SYMBOLS = {"dispatch": "aclnnMoeDistributeDispatchV2", "stack": "deepep"}
if symbol == "aclnnMoeDistributeDispatchV2":
    pass
""")
    assert [(item.line, item.message) for item in module_findings(abi_path, abi, "b4_strict")] == [
        (2, "vendor symbol deepep"),
        (3, "vendor symbol aclnnMoeDistributeDispatchV2"),
    ]


def test_native_observation_ring_layout_and_sync_values():
    record = MsimObsRecord()
    record.pred_task_id = (1 << 64) - 1
    record.phase = 2
    record.ping_pong_slot = 11
    record.sync_kind = SyncKind.BARRIER
    assert sizeof(MsimObsRecord) == 64
    assert len(MsimObsRecord._fields_) == 14
    assert MsimObsRecord.work_done.offset == 40
    assert MsimObsRecord.sync_kind.offset == 63
    assert bytes(record)[32:40] == b"\xff" * 8
    assert bytes(record)[62:] == bytes((0xB2, 6))
    assert MsimSyncKind is SyncKind
    assert tuple(SyncKind) == tuple(range(7))
    now = 0.123456789123
    frontier = SettledFrontier(now, Slot.of(nextafter(now, inf)), 0, ())
    assert frontier.next_release_ms.value > frontier.now_ms
    assert int(frontier.next_release_ms.value * 1_000_000) == int(frontier.now_ms * 1_000_000)
    class Observer(EngineObserver):
        pass

    assert Observer().on_obs_batch((record,)) is None


def test_frozen_sharding_and_state_abi_have_single_owners():
    assert schema_parallel.MeshAxis is MeshAxis
    assert schema_parallel.AxisPartition is linear_sharding.AxisPartition
    assert schema_parallel.TensorShardingSpec is linear_sharding.TensorShardingSpec
    assert schema_parallel.ReshardAction is linear_sharding.ReshardAction
    assert schema_parallel.derive_reshard is linear_sharding.derive_reshard
    assert StateEffect is cache_abi.StateEffect
    assert CacheStateABI is cache_abi.CacheStateABI


def test_artifact_destinations_guard_symlink_and_inode_aliases(tmp_path):
    directory = tmp_path / "deliverables"
    directory.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(directory, target_is_directory=True)
    out = directory / "report.xlsx"
    with pytest.raises(ValueError, match="ARTIFACT_PATH_COLLISION"):
        plan_artifact_set({"xlsx_en": out, "xlsx_zh": alias / out.name}, out_dir=Override.of(directory))
    out.touch()
    hardlink = directory / "copy.xlsx"
    hardlink.hardlink_to(out)
    with pytest.raises(ValueError, match="ARTIFACT_PATH_COLLISION"):
        plan_artifact_set({"xlsx_en": out, "xlsx_zh": hardlink}, out_dir=Override.of(directory))
    plan = plan_artifact_set(dict(resolve_dual_output_paths(out)), out_dir=Override.of(directory))
    assert plan.atomicity_scope == "generation_atomic"
    assert plan.manifest_pointer_path == directory / "latest_manifest.json"
    assert set(dict(plan.destinations)) == {"xlsx_en", "xlsx_zh", "xlsx_compat"}


def test_step_conservation_counts_host_and_idle_separately():
    assert EXPOSED_BUCKET_MAP["hccs_sw"] == EXPOSED_BUCKET_MAP["ub_k8"] == "comm"
    assert EXPOSED_BUCKET_MAP["stars"] == "host_bubble"
    assert "idle_or_wait_ns" not in EXPOSED_BUCKET_MAP
    receipt = StepKpiReceipt(
        step_span_ns=140, idle_or_wait_ns=40, step_l_star_ns=100, step_conservation_err_ns=0,
        waterfall_residual_ns=Metric.present(100), allocated_dies=2, used_dies=2,
        exposed_cube_ns=50, exposed_vector_ns=0, exposed_hbm_ns=0, exposed_comm_ns=25,
        exposed_aicpu_ns=0, exposed_host_bubble_ns=25,
    )
    assert receipt.exposed_host_bubble_us == 0.025
    with pytest.raises(ModelingError, match="step_kpi_exposed_time_does_not_conserve_span"):
        replace(receipt, idle_or_wait_ns=65)


def test_ag021_skips_schema_version_and_init_false_and_tracks_methods_and_gap_calls():
    essence = ast.parse("""
from dataclasses import field
class EngineFeatureEssenceIR:
    schema_version: str = "2"
    derived: int = field(init=False, default=0)
    sharding: int = 1
    capture: int = 1
    diffusion: int = 1
    unconsumed: int = 1
""")
    consumer = ast.parse("""
from mindie_agent.contracts.ir.capability import CapabilityGap, FrameworkCapabilityGap
from mindie_agent.sim.ir.feature_plan import EngineFeatureEssenceIR

class SpineLowerer:
    def lower_kernel(self, mode):
        return mode

    def compile_policy(self, policy: EngineFeatureEssenceIR):
        gaps = []
        self.lower_kernel(policy.sharding)
        if policy.capture:
            gaps.append(CapabilityGap("capture", "unsupported", "simulation", "sim_core", "", "capture", "unsupported"))
        if policy.diffusion:
            gap = FrameworkCapabilityGap("diffusion", "unsupported", "simulation", "sim_core", "", "diffusion", "unsupported")
            gaps.append(gap)
        ignored = policy.unconsumed
        return gaps
""")
    modules = {
        ESSENCE: essence,
        Path("mindie_agent/sim/hub/spine.py"): consumer,
    }
    findings = tuple(check_ag021(modules))
    assert [(item.rule, item.message) for item in findings] == [
        ("AG021", "unconsumed lacks a physics consumer or typed CapabilityGap"),
    ]


def test_decouple_allows_aclnn_symbol_and_bans_vendor_aclnn_kernels():
    allowed = ast.parse('aclnn_symbol: str = ""\nfield_name = "aclnn_symbol"\n')
    for rel in ("ir/bindings.py", "ir/leaf_linkage.py", "ir/origin_receipt.py"):
        assert tuple(module_findings(Path("mindie_agent/sim") / rel, allowed, "b4_strict")) == ()
    banned = ast.parse('KERNELS = ("aclnnMatmul", "aclnnQuantMatmulV5", "aclnnFusedInferAttentionScoreV3")\n')
    findings = tuple(module_findings(Path("mindie_agent/sim/ir/bindings.py"), banned, "b4_strict"))
    assert [finding.message for finding in findings] == [
        "vendor symbol aclnnMatmul",
        "vendor symbol aclnnQuantMatmulV5",
        "vendor symbol aclnnFusedInferAttentionScoreV3",
    ]


def test_ag021_rejects_str_lower_and_non_physics_formatter_build_bypass():
    essence = ast.parse("""
class EngineFeatureEssenceIR:
    sharding: int = 1
    fusions: str = "x"
    diffusion: int = 1
""")
    hub_consumer = ast.parse("""
from mindie_agent.sim.ir.feature_plan import EngineFeatureEssenceIR

class SpineLowerer:
    def lower(self, mode):
        return mode

    def compile_policy(self, policy: EngineFeatureEssenceIR):
        _ = str(policy.fusions).lower()
        _ = policy.fusions.lower()
        return self.lower(policy.sharding)
""")
    export_consumer = ast.parse("""
from mindie_agent.sim.ir.feature_plan import EngineFeatureEssenceIR

class Formatter:
    def build(self, x):
        return x

def render(policy: EngineFeatureEssenceIR):
    return Formatter().build(policy.diffusion)
""")
    modules = {
        ESSENCE: essence,
        Path("mindie_agent/sim/hub/spine.py"): hub_consumer,
        Path("mindie_agent/sim/export/fmt2.py"): export_consumer,
    }
    findings = tuple(check_ag021(modules))
    assert [(item.rule, item.message) for item in findings] == [
        ("AG021", "fusions lacks a physics consumer or typed CapabilityGap"),
        ("AG021", "diffusion lacks a physics consumer or typed CapabilityGap"),
    ]


def test_hub_abi_package_loc_cap_layer3_acyclicity_and_facade_parity():
    """Verify hub/abi_resolver facade + hub/abi/*.py honor LOC cap, Layer-3 DAG, and API parity."""
    from mindie_agent.sim.hub import abi_resolver

    hub_dir = Path("mindie_agent/sim/hub")
    abi_files = [hub_dir / "abi_resolver.py", *sorted((hub_dir / "abi").glob("*.py"))]
    assert len(abi_files) >= 10
    for path in abi_files:
        line_count = len(path.read_text(encoding="utf-8").splitlines())
        assert line_count <= 700, f"{path} exceeds 700 LOC hard cap ({line_count})"

    forbidden_prefixes = (
        "mindie_agent.sim.prediction",
        "mindie_agent.sim.hub.lowering",
        "mindie_agent.sim.hub.spine",
        "mindie_agent.sim.hub.evaluator",
        "mindie_agent.sim.rewrite",
        "mindie_agent.sim.optimization",
        "mindie_agent.sim.export",
        "mindie_agent.sim.agent",
    )
    internal_edges: dict[str, set[str]] = {}
    for path in abi_files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        mod_name = path.stem if path.parent.name == "abi" else "abi_resolver"
        edges = internal_edges.setdefault(mod_name, set())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                for forbidden in forbidden_prefixes:
                    assert not mod.startswith(forbidden), f"{path} has forbidden import {mod}"
                if node.level > 0 and path.parent.name == "abi":
                    if mod:
                        edges.add(mod.split(".")[0])
                    else:
                        for alias in node.names:
                            if (hub_dir / "abi" / f"{alias.name}.py").exists():
                                edges.add(alias.name)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    for forbidden in forbidden_prefixes:
                        assert not alias.name.startswith(forbidden), f"{path} has forbidden import {alias.name}"

    visiting: set[str] = set()
    visited: set[str] = set()

    def dfs(node_name: str) -> None:
        if node_name in visited:
            return
        assert node_name not in visiting, f"Circular import cycle in hub/abi at {node_name}"
        visiting.add(node_name)
        for nxt in internal_edges.get(node_name, ()):
            dfs(nxt)
        visiting.remove(node_name)
        visited.add(node_name)

    for name in internal_edges:
        dfs(name)

    required_exports = (
        "AbiCallContext", "AbiCompileKey", "AbiDescriptor", "DCCI_AFTER_KERNEL_END",
        "DefaultAbiCapabilityResolver", "NEG_ABI_ID", "ProbedAbiRegistry",
        "SHARED_SWIGLU_GATE_RECIPE", "SHARED_SWIGLU_RECIPE", "SPEC", "SUPERKERNEL_FAMILY",
        "SourceLogicalAbi", "SuperKernelAbiBinding", "SuperKernelCore", "SwiGluBoundary",
        "_Abi", "_CATALOG_IMPLEMENTATIONS", "_Call", "_DECLARED_TRITON_ABIS", "_GROUPED_SWIGLU_RECIPE",
        "_KNOWN_ABIS", "_OBSERVED_ABIS", "_OFFLOAD_EXCHANGE", "_OFFLOAD_GATHER", "_OFFLOAD_SPARSE_KV",
        "_OFFLOAD_SPARSE_MOE", "_RECURRENT_ABIS", "_SWAP_BLOCKS", "_binding_for", "_candidates",
        "_deferred_primitive", "_is_dcci_primitive", "_is_superkernel_primitive", "_release",
        "_shared_int32_matmul", "binding_for", "gdn_chunk64_supported", "grouped_swiglu_abi",
        "is_shipping_abi_available", "load_abi_spec", "load_cann_abi_snapshot",
        "mqsmla_heads_supported", "release_for", "resolve_abi_registry", "select_candidates",
        "shared_swiglu_fused_width", "superkernel_capability_gap", "superkernel_dcci_floor",
    )
    for symbol in required_exports:
        assert symbol in vars(abi_resolver), f"abi_resolver facade missing re-export {symbol}"

    assert not (hub_dir / "abi" / "query_ports.py").exists(), "legacy query_ports.py must stay removed"
    for mod_path in sorted((hub_dir / "abi").glob("*.py")):
        text = mod_path.read_text(encoding="utf-8")
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
                priv = [a.name for a in node.names if a.name.startswith("_") and not a.name.startswith("__")]
                assert not priv, f"{mod_path.name} has forbidden sibling private import(s): {priv}"
        reads = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Attribute) and node.attr in {"source_recipe", "legacy_tag"}
        ]
        assert not reads, f"{mod_path.name} must have zero source_recipe/legacy_tag attribute reads: {len(reads)}"
        assert "source_recipe" not in text, f"{mod_path.name} must have zero source_recipe references"
        assert "temp_legacy" not in text, f"{mod_path.name} must have zero temp_legacy references"
        assert "legacy_tag" not in text, f"{mod_path.name} must have zero legacy_tag references"
    manifest_text = (hub_dir.parent / "_data" / "abi" / "abi_schema_manifest.json").read_text(encoding="utf-8")
    assert "temp_legacy" not in manifest_text, "abi_schema_manifest.json must have zero temp_legacy references"
    assert "legacy_tag" not in manifest_text, "abi_schema_manifest.json must have zero legacy_tag references"
    contracts_text = (hub_dir.parent / "ir" / "op_domain_contracts.py").read_text(encoding="utf-8")
    assert "source_recipe" not in contracts_text, "op_domain_contracts.py must have zero source_recipe references"


def test_declarative_abi_spec_fail_closed_validation(tmp_path: Path):
    """Verify load_abi_spec() rejects unknown descriptors, phases, and predicate ops fail-closed."""
    import copy
    import json

    from mindie_agent.sim.hub.abi.spec_loader import load_abi_spec
    from mindie_agent.sim.schema.common import ModelingError

    manifest_path = Path("mindie_agent/sim/_data/abi/abi_schema_manifest.json")
    base_doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    spec = load_abi_spec()
    assert len(spec.descriptors) >= 280
    assert set(spec.candidate_rules) >= {"pre_observed", "post_observed", "families", "moe", "grouped_moe", "qfa", "mla", "gdn_prefill"}
    assert "temp_legacy" not in spec.candidate_rules
    assert "temp_legacy_recipes" not in spec.tables

    bad_emit = copy.deepcopy(base_doc)
    bad_emit["resolver_spec"]["candidate_rules"]["moe"].append({"emit": ["nonexistent_abi_desc_id"]})
    p_emit = tmp_path / "bad_emit.json"
    p_emit.write_text(json.dumps(bad_emit), encoding="utf-8")
    with pytest.raises(ModelingError, match="abi_spec_unknown_emit"):
        load_abi_spec(p_emit)

    bad_phase = copy.deepcopy(base_doc)
    bad_phase["resolver_spec"]["candidate_rules"]["families"].append({"run_phase": "nonexistent_phase"})
    p_phase = tmp_path / "bad_phase.json"
    p_phase.write_text(json.dumps(bad_phase), encoding="utf-8")
    with pytest.raises(ModelingError, match="abi_spec_unknown_phase"):
        load_abi_spec(p_phase)

    bad_op = copy.deepcopy(base_doc)
    bad_op["resolver_spec"]["candidate_rules"]["qfa"].append({"when": {"f": "arch", "op": "regex_magic", "v": "A5"}, "emit": ["qfa_tnd"]})
    p_op = tmp_path / "bad_op.json"
    p_op.write_text(json.dumps(bad_op), encoding="utf-8")
    with pytest.raises(ModelingError, match="abi_spec_invalid_predicate_op"):
        load_abi_spec(p_op)


def test_declarative_group1_group2_pure_structural_dispatch():
    """Verify all Group 1+2 pure-structural rules resolve via typed attributes only."""
    from mindie_agent.sim.hub.abi import AbiCallContext, select_candidates
    from mindie_agent.sim.ir.bindings import PortName, SymbolName
    from mindie_agent.sim.ir.logical_graph import LogicalOpAttributes, TensorSpec
    from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry
    from mindie_agent.sim.ir.op_execution_contracts import (
        OpAttentionContract,
        OpExecutionContract,
        OpPointwiseContract,
        OpRecurrentContract,
    )

    policy = StackBindingPolicy("vllm-ascend", "0.10", (), ())

    def run(sk, *, arch="A3", nk="", attrs=None, ex=None, ports=None, ins=(), query=None):
        la = attrs or LogicalOpAttributes()
        if nk:
            la = replace(la, native_kind=Slot.of(SymbolName(nk)))
        op = LogicalOpNode(
            "s0.l0.test", sk, 0, "decode", ins, (), (), (), "none",
            logical_attrs=la, execution=ex or OpExecutionContract(), ports=ports or OpPortContract(),
        )
        call = AbiCallContext(op, arch, _QUANT, "ND", policy, EMPTY_SLOT, frozenset(), 24)
        cands, _rej = select_candidates(call, Slot.of(query) if query else EMPTY_SLOT)
        return [c.symbol for c in cands]

    assert run("indexer_quant_cache", nk="aclnnIndexerQuantCache") == ["aclnnIndexerQuantCache"]
    assert run("elementwise", nk="Add") == ["aclnnAdd"]
    assert run("elementwise", nk="aclnnInplaceMaskedFillScalar") == ["aclnnInplaceMaskedFillScalar"]
    assert run("elementwise", nk="Mul") == ["aclnnMul"]
    assert run("elementwise", nk="l2norm_fwd") == ["l2norm_fwd_kernel2_loop"]

    base_q = _mqsmla_query(
        quant_mode=KV_QUANT_FP8, active_q=1, heads=64, batch=1,
        compressed_cache=True, topk_present=True, topk=128, page_size=128, pages=1,
    )
    q_int8 = replace(base_q, soc_arch="A3", abi_id="", kv_cache_dtype="int8")
    q_bf16 = replace(base_q, soc_arch="A5", abi_id="", kv_cache_dtype="bf16")
    ex_rope = OpExecutionContract(attention=OpAttentionContract(rotary_dim=Slot.of(64)))
    assert run("elementwise", arch="A3", ex=ex_rope, query=q_int8) == ["InterleaveRope"]
    assert run("elementwise", arch="A5", ex=ex_rope, query=q_bf16) == ["torch_npu.npu_rotary_mul"]
    assert run("elementwise", arch="A3", query=q_int8) == []

    for role, expected_sym in (
        ("inverse_rms", "hc_inv_rms"), ("affine", "hc_affine"), ("sinkhorn", "hc_sinkhorn"),
        ("pre_mix", "_hc_combine_kernel"), ("post_mix", "_C_ascend.npu_hc_post"),
        ("combine", "_hc_combine_kernel"), ("gate_mix", "_hc_gate_mix_kernel"),
        ("final_collapse_mix", "_hc_combine_final_kernel"), ("final_collapse_sigmoid", "aclnnSigmoid"),
    ):
        assert run("mhc", ex=OpExecutionContract(pointwise=OpPointwiseContract(hc_role=Slot.of(role)))) == [expected_sym]
    assert run("mhc", ex=OpExecutionContract(pointwise=OpPointwiseContract(hc_mult=Slot.of(4)))) == ["aclnnMean"]

    assert run("elementwise", ex=OpExecutionContract(pointwise=OpPointwiseContract(vocab_mask=Slot.of(True)))) == [
        "aclnnInplaceMaskedFillScalar"
    ]
    ports_cb = OpPortContract(tensor_outputs=(TensorGeometry(port=PortName("candidate_lengths")),))
    assert run("elementwise", ports=ports_cb) == ["_prepare_indexer_indices_kernel"]
    assert run("elementwise", ex=OpExecutionContract(recurrent=OpRecurrentContract(dk=Slot.of(128)))) == [
        "kda_gate_fwd_kernel"
    ]
    t = TensorSpec("x", (1, 16), DTypeCode.BF16, 32)
    assert run("recurrent_local", ins=(t,)) == ["recompute_w_u_fwd_kernel"]
    assert run("recurrent_local", ins=(t, t)) == [
        "chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra", "chunk_scaled_dot_kkt_fwd_kernel"
    ]
    assert run("indexer_quant_cache", attrs=LogicalOpAttributes(cache_store_kind=Slot.of("region_summary_dual"))) == [
        "_update_decode"
    ]



