# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from collections.abc import Iterator
from dataclasses import replace

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.sim.backends.abi_registry import (
    default_abi_registry,
    register_abi_snapshot,
    registered_soc_archs,
    unregister_abi_snapshot,
)
from mindie_agent.sim.frontend.common import (
    ExplainAccumulator,
    LayerBuildContext,
    build_step_capture_intent,
)
from mindie_agent.sim.frontend.driver import _make_replica_context
from mindie_agent.sim.frontend.ffn_moe import build_ffn_layer
from mindie_agent.sim.hub.abi_resolver import (
    load_cann_abi_snapshot,
    mqsmla_heads_supported,
    resolve_abi_registry,
)
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    DTypePeakEntry,
    PortName,
    ResolvedAbiCapability,
    ResolvedHardwareEnv,
    ResourceKey,
)
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    CausalConvParams,
    DiffusionKernelSpec,
    DiffusionNormRopeParams,
    LeafKernelSpec,
    MatrixKernelSpec,
    MlaParams,
    MlaPrologParams,
    PagedAttentionParams,
    RecurrentKernelSpec,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import OpPortContract
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry
from mindie_agent.sim.ir.op_enums import KernelFamily
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.model_catalog import load_model
from mindie_agent.sim.prediction.operators.causal_conv.leaf import CAUSAL_CONV_DESCRIPTOR
from mindie_agent.sim.prediction.operators.diffusion.leaf import DIFFUSION_DESCRIPTOR
from mindie_agent.sim.prediction.operators.mla.leaf import MLA_DESCRIPTOR
from mindie_agent.sim.prediction.operators.mla_prolog.leaf import MLA_PROLOG_LEAF
from mindie_agent.sim.prediction.operators.moe_transport.leaf import project_native_dispatch_ports
from mindie_agent.sim.prediction.operators.mx_quant_matrix import MX_QUANT_MATRIX_DESCRIPTOR
from mindie_agent.sim.prediction.operators.paged_mla.paged_mla_dispatch import PAGED_MLA_LEAF
from mindie_agent.sim.prediction.operators.rotary import ROTARY_DESCRIPTOR
from mindie_agent.sim.prediction.operators.triton import TritonKernel
from mindie_agent.sim.prediction.operators.triton.profiles import triton_program_for_op
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.resolve.deployment import resolve_deployment
from mindie_agent.sim.resolve.step import resolve_step_request
from mindie_agent.sim.schema.abi import AbiCatalogSnapshot, AbiQueryKey, OperandPortSig
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.physical_mechanisms import DAV_2201_PRESET
from mindie_agent.sim.schema.scenario_geometry import resolve_layer_geometry
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue
from mindie_agent.sim.spec import (
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    SimulationSpec,
)
from mindie_agent.sim.spec import (
    ParallelSpec as SpecParallelSpec,
)
from scripts.ci.check_sim_abi_leaf_closure import triton_witness

pytestmark = pytest.mark.tier0

_ARCH = "A6-PREREQ"
_SKU = "extension-phase-d"


@pytest.fixture
def extension_catalog() -> Iterator[AbiCatalogSnapshot]:
    source = default_abi_registry().get_snapshot("A5")
    entries = tuple(
        replace(entry, device_arch=_ARCH)
        for entry in source.entries
        if entry.abi_id in {
            symbols.ClippedSwiglu, symbols.FusedInferAttentionScore, symbols.MlaPrologV3WeightNz,
            symbols.CausalConv1d, symbols.FlashMla, symbols.QuantMatmulV5, symbols.GroupedMatmulSwigluQuantV2,
            symbols.MixedQuantSparseFlashMla,
        }
    )
    catalog = AbiCatalogSnapshot.create(_ARCH, _SKU, source.stack_or_cann_version, entries,
                                        schema_version=source.schema_version)
    register_abi_snapshot(catalog)
    try:
        yield catalog
    finally:
        unregister_abi_snapshot(_ARCH)


@pytest.fixture
def hardware(extension_catalog: AbiCatalogSnapshot) -> tuple[ResolvedHardwareEnv, ResolvedHardwareEnv]:
    legacy = resolve_hardware_env("Ascend950DT_9582")
    return legacy, replace(legacy, soc_arch=extension_catalog.device_arch, canonical_sku=extension_catalog.sku_id)


@pytest.mark.parametrize("sku", ("Ascend910_9362", "Ascend950DT_9582"))
@pytest.mark.parametrize(("model_key", "ffn"), (("qwen3-32b", "dense"), ("kimi-k3.1", "moe")))
def test_ordinary_ffn_routes_and_grounds_activation(extension_catalog, model_key, ffn, sku):
    assert _ARCH in registered_soc_archs()
    spec = SimulationSpec(
        model=model_key,
        hardware=HardwareTarget(sku=sku, num_devices=1),
        parallel=SpecParallelSpec(tp=1),
        expert=ExpertOverrides(layers=4),
        admission_tier="structural_probe",
    )
    step = resolve_step(resolve_scenario(spec, enforce_production_admission=False), DecodeRequest(bs=2, ctx=64))
    step_request = resolve_step_request(step)
    rctx = _make_replica_context(
        step, resolve_deployment(step.scenario), step_request, 0, dict(step_request.requests_by_replica)[0], kv_pool_num_blocks=64, capture_intent=build_step_capture_intent(step),
    )
    plan = next(layer for layer in rctx.model.layer_plans if layer.ffn == ffn)
    hidden_in = TensorValue("input", rctx.act_dtype, TensorLayout.contiguous((2, rctx.model.hidden_size)), output="out")
    swiglu_plan = replace(plan, ffn_activation="silu", swiglu_limit=0.0)
    clipped_plan = replace(plan, ffn_activation="swigluoai", swiglu_limit=7.0)

    swiglu_ops, _ = build_ffn_layer(
        LayerBuildContext(rctx, plan.index, swiglu_plan, 0, "ffn"), hidden_in, hidden_in, ExplainAccumulator(),
    )
    assert any(tuple(k.value for k in op.execution.lowering.native_kinds) == (symbols.SwiGlu,) for op in swiglu_ops)

    clipped_ops, _ = build_ffn_layer(
        LayerBuildContext(rctx, plan.index, clipped_plan, 0, "ffn"), hidden_in, hidden_in, ExplainAccumulator(),
    )
    clipped = [
        op for op in clipped_ops
        if tuple(k.value for k in op.execution.lowering.native_kinds) == (symbols.ClippedSwiglu,)
    ]
    stem = "ffn.expert_swiglu" if ffn == "moe" else "ffn.swiglu"
    if sku == "Ascend910_9362":
        assert any(op.op_id == stem for op in clipped)
    else:
        # Ascend 950 DeviceOperator.clipped_swiglu clamps the two slices
        # separately and computes gate * sigmoid(alpha * gate) * (up + beta).
        assert not clipped
        chain = [op for op in clipped_ops if op.op_id == stem or op.op_id.startswith(stem + ".")]
        assert [op.execution.lowering.aclnn_symbol.value.value for op in chain] == [
            symbols.Clamp, symbols.Clamp, symbols.Muls, symbols.Sigmoid, symbols.Mul, symbols.Adds, symbols.Mul,
        ]
        gate, up, scaled, sigmoid, gated, shifted, result = chain
        assert gate.data_deps == up.data_deps
        assert scaled.data_deps == (gate.op_id,) and sigmoid.data_deps == (scaled.op_id,)
        assert gated.data_deps == (gate.op_id, sigmoid.op_id)
        assert shifted.data_deps == (up.op_id,)
        assert result.data_deps == (gated.op_id, shifted.op_id)
    snapshot = load_cann_abi_snapshot(_ARCH)
    assert snapshot.manifest_sha256 == extension_catalog.payload_sha256
    assert symbols.ClippedSwiglu in snapshot.available_symbols
    with pytest.raises(ModelingError, match="abi_registry_arch_not_loaded:UNREGISTERED-ARCH"):
        load_cann_abi_snapshot("unregistered-arch")


def _logical(op_id: str, family: KernelFamily, shape: tuple[int, ...]) -> LogicalOpNode:
    tensor = TensorSpec("x", shape, DTypeCode.BF16, 2 * (shape[0] * shape[-1] if len(shape) >= 2 else shape[0]))
    return LogicalOpNode(
        op_id=op_id,
        semantic_kind=family,
        layer_idx=0,
        role="decode",
        logical_inputs=(tensor,),
        logical_outputs=(tensor,),
        data_deps=(),
        control_deps=(),
        quant_role=family,
        ports=OpPortContract(
            tensor_inputs=(TensorGeometry(port=PortName("x"), dtype=Slot.of(DTypeCode.BF16), shape=Slot.of(shape)),),
            output_shape=Slot.of(shape),
        ),
    )


def test_native_dispatch_ports_use_extension_architecture(extension_catalog):
    model = load_model("kimi-k3.1")
    layer = next(layer for layer in model.layer_plans if layer.ffn == "moe")
    geom = resolve_layer_geometry(model, ParallelSpec(), layer.index)
    node = _logical("dispatch", "moe_dispatch", (2, geom.hidden_size))
    projected = project_native_dispatch_ports(node, geom=geom, world_size=2, soc_arch=extension_catalog.device_arch)
    assert projected == project_native_dispatch_ports(node, geom=geom, world_size=2, soc_arch="A5")
    assert projected[0][0].shape == (2, geom.hidden_size)
    with pytest.raises(ModelingError, match="dispatch_ports_soc_arch_invalid"):
        project_native_dispatch_ports(node, geom=geom, world_size=2, soc_arch="invalid arch")


def _abi_query(
    *,
    soc_arch: str,
    sku_id: str,
    abi_id: str,
    graph_motif: str,
    operands: tuple[OperandPortSig, ...],
    outputs: tuple[OperandPortSig, ...],
    activation_kind: str,
    stack_or_cann_version: str,
    qk_rope_head_dim: int = 0,
) -> AbiQueryKey:
    return AbiQueryKey.create(
        soc_arch=soc_arch,
        sku_id=sku_id,
        abi_id=abi_id,
        graph_motif=graph_motif,
        model_scope="target",
        draft_quant_mode="none",
        pr_track="shipping",
        operands=operands,
        outputs=outputs,
        rank_placement="local",
        world_size=1,
        comm_group_id="none",
        comm_domain_width=1,
        comm_dtype="none",
        reduction_kind="none",
        activation_kind=activation_kind,
        activation_params=(),
        has_bias=False,
        has_active_mask=False,
        dispatch_quant_mode=0,
        shared_experts_per_rank=0,
        top_k=0,
        moe_expert_num=0,
        qk_rope_head_dim=qk_rope_head_dim,
        mla_variant="none",
        sfa_dcp_active=False,
        pcp_size=1,
        kv_cache_dtype="none",
        has_kpool_indexer=False,
        dcp_size=1,
        is_act_and_mul=False,
        enabled_stack_passes=frozenset(),
        stack_or_cann_version=stack_or_cann_version,
    )


def test_grouped_moe_probe_reaches_extension_catalog(extension_catalog):
    assert extension_catalog.device_arch in registered_soc_archs()
    registry = resolve_abi_registry()
    entries = registry.lookup(symbols.GroupedMatmulSwigluQuantV2, _ARCH)
    assert len(entries) == 1
    assert entries[0].device_arch == _ARCH
    bad_query = _abi_query(
        soc_arch=_ARCH,
        sku_id=_SKU,
        abi_id=symbols.GroupedMatmulSwigluQuantV2,
        graph_motif="gmm_swiglu_quant",
        operands=(
            OperandPortSig.create("x", "bf16", "ND", False, (16, 512), "dense", (), "none", ()),
            OperandPortSig.create("w", "bf16", "ND", False, (1, 512, 256), "dense", (), "none", ()),
        ),
        outputs=(OperandPortSig.create("y", "bf16", "ND", False, (16, 256), "dense", (), "none", ()),),
        activation_kind="swiglu",
        stack_or_cann_version=extension_catalog.stack_or_cann_version,
    )
    verdict = registry.verify(bad_query)
    assert verdict.status == "rejected_abi"
    assert verdict.probe_manifest_sha256 == extension_catalog.payload_sha256


def test_mqsmla_uses_extension_snapshot_for_query_and_verdict(extension_catalog):
    registry = resolve_abi_registry()
    assert mqsmla_heads_supported(64) is True
    assert mqsmla_heads_supported(32) is False
    query = _abi_query(
        soc_arch=_ARCH,
        sku_id=_SKU,
        abi_id=symbols.MixedQuantSparseFlashMla,
        graph_motif="mixed_quant_sparse_flash_mla",
        operands=(
            OperandPortSig.create("q", "bf16", "ND", False, (1, 64, 512), "dense", (), "none", ()),
            OperandPortSig.create("ori_kv", "fp8_e4m3fn", "PA_BBND", False, (1, 128, 1, 608), "packed_kv_608", (64,), "bf16", (1, 128, 1, 9)),
            OperandPortSig.create("cmp_kv", "fp8_e4m3fn", "PA_BBND", False, (1, 128, 1, 608), "packed_kv_608", (64,), "bf16", (1, 128, 1, 9)),
            OperandPortSig.create("cmp_sparse_indices", "int32", "ND", False, (1, 1, 64), "none", (), "none", ()),
            OperandPortSig.create("ori_block_table", "int32", "ND", False, (1, 1), "none", (), "none", ()),
            OperandPortSig.create("cmp_block_table", "int32", "ND", False, (1, 1), "none", (), "none", ()),
            OperandPortSig.create("seqused_ori_kv", "int32", "ND", False, (1,), "none", (), "none", ()),
            OperandPortSig.create("seqused_cmp_kv", "int32", "ND", False, (1,), "none", (), "none", ()),
            OperandPortSig.create("sinks", "fp32", "ND", False, (64,), "dense", (), "none", ()),
            OperandPortSig.create("metadata", "int32", "ND", False, (16,), "none", (), "none", ()),
        ),
        outputs=(OperandPortSig.create("attn_out", "bf16", "ND", False, (1, 64, 512), "dense", (), "none", ()),),
        activation_kind="none",
        stack_or_cann_version=extension_catalog.stack_or_cann_version,
        qk_rope_head_dim=64,
    )
    verdict = registry.verify(query)
    assert verdict.status == "admitted_shipping"
    assert verdict.probe_manifest_sha256 == extension_catalog.payload_sha256


def _physical(
    family: str, implementation: str, symbol: str, spec: LeafKernelSpec,
) -> PhysicalKernelOp:
    binding = ResolvedAbiCapability(implementation, symbol, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT)
    return PhysicalKernelOp(
        (0, 0, 0, family), (family,), family, binding, (), (), spec, 0, EMPTY_SLOT, 0, "eager", (), (),
    )


@pytest.mark.parametrize(("descriptor", "op", "incompatible_error"), (
    (
        CAUSAL_CONV_DESCRIPTOR,
        _physical("causal_conv", "causal_conv1d_arch35_fn", symbols.CausalConv1d,
                  RecurrentKernelSpec(variant="causal_conv_prefill", lengths=(4,), state_dtype=DTypeCode.BF16,
                                      causal_conv=Slot.of(CausalConvParams(128, 4, "varlen", state_history_slots=3)))),
        "causal_conv1d_arch35_fn_requires_arch35",
    ),
    (
        MLA_DESCRIPTOR,
        _physical("mla", "mla_decode", symbols.FusedInferAttentionScore,
                  AttentionKernelSpec(variant="mla_decode", num_q_heads=8, sequences=((1, 129),),
                                      kv_layout="BSND", mla=Slot.of(MlaParams(512)))),
        "",
    ),
    (
        MLA_PROLOG_LEAF,
        _physical("mla_prolog", "ascend_mla_prolog_v4", symbols.MlaPrologV4WeightNz,
                  AttentionKernelSpec(variant="mla_prolog", num_q_heads=8, sequences=((1, 129),),
                                      prolog=Slot.of(MlaPrologParams(7168, 1536, 512, 128, 64)))),
        "mla_prolog_abi_unsupported_on_arch",
    ),
    (
        MX_QUANT_MATRIX_DESCRIPTOR,
        _physical("mx_quant_matrix", symbols.QuantMatmulV5, symbols.QuantMatmulV5,
                  MatrixKernelSpec(m=16, k=128, n=128, dtype_a=DTypeCode.INT8, dtype_b=DTypeCode.INT8,
                                   compute_dtype=DTypeCode.INT8, weight_scale_format=DTypeCode.FP32,
                                   transpose_b=True)),
        "",
    ),
    (
        PAGED_MLA_LEAF,
        _physical("paged_mla", "flash_mla_tnd_pa_bbnd_ntd", symbols.FlashMla,
                  AttentionKernelSpec(variant="flash_mla", num_q_heads=8, sequences=((1, 129),),
                                      mla=Slot.of(MlaParams(512)), paged=Slot.of(PagedAttentionParams()))),
        "paged_mla_a5_implementation_required",
    ),
))
def test_native_leaves_inherit_datapath_physics(hardware, descriptor, op, incompatible_error):
    legacy, extension = hardware
    kernel = descriptor.kernel
    expected = kernel.build_program(op, legacy)
    assert expected.total_work.total_hbm_bytes > 0
    assert kernel.build_program(op, extension) == expected
    incompatible = replace(extension, arch_preset=DAV_2201_PRESET)
    if incompatible_error:
        with pytest.raises(ValueError, match=incompatible_error):
            kernel.build_program(op, incompatible)
    else:
        assert kernel.build_program(op, incompatible) != expected


def test_native_v3_bf16_projections_keep_same_geometry_on_equal_resources(hardware):
    # Arch22/35 kernel_mla_prolog_split_n_* share the four BF16 base tiles
    # for this shape. Switching only the ABI preset retains all hardware rates.
    legacy, extension = hardware
    op = _physical("mla_prolog", "ascend_mla_prolog_v3", symbols.MlaPrologV3WeightNz,
                   AttentionKernelSpec(variant="mla_prolog", num_q_heads=8, sequences=((1, 129),),
                                       prolog=Slot.of(MlaPrologParams(7168, 1536, 512, 128, 64))))
    kernel = MLA_PROLOG_LEAF.kernel
    expected = kernel.build_program(op, legacy)
    assert expected.total_work.total_aic_flops > 0
    assert kernel.build_program(op, extension) == expected
    assert kernel.build_program(op, replace(extension, arch_preset=DAV_2201_PRESET)) == expected


def test_diffusion_fusion_prices_extension_vector_precision(hardware):
    _, extension = hardware
    spec = DiffusionKernelSpec(
        variant="norm_rope_concat", dtype=DTypeCode.FP8_E4M3, output_dtype=DTypeCode.BF16,
        norm_rope=Slot.of(DiffusionNormRopeParams(1, 2, 64, 4, rope_axes=(32,))),
    )
    fused = _physical("diffusion", "mindie_sd_norm_rope_concat", "RmsNormRopeConcatFused", spec)
    with pytest.raises(ValueError, match=f"diffusion_vector_precision_unsupported:{_ARCH}:fp8_e4m3"):
        DIFFUSION_DESCRIPTOR.kernel.build_program(fused, extension)
    extension = replace(
        extension, vector_peak_entries=(*extension.vector_peak_entries, DTypePeakEntry(ResourceKey("fp8_e4m3"), 10.0)),
    )
    program = DIFFUSION_DESCRIPTOR.kernel.build_program(fused, extension)
    assert program == DIFFUSION_DESCRIPTOR.kernel.build_program(
        replace(fused, spec=replace(spec, dtype=DTypeCode.FP8_E4M3)), extension,
    )
    rotated = next(stage for stage in program.stages if stage.stage_id == "rotate_qk")
    assert rotated.work.aiv_ops_by_dtype == (("fp8_e4m3", 1536),)


def test_triton_fused_split_qkv_profiles_and_rejects_unmodeled_fusion(hardware):
    legacy, extension = hardware
    op, _ = triton_witness(TritonKernel.SPLIT_QKV)
    profile = triton_program_for_op(op)
    assert profile.grid_programs > 0
    kernel = ROTARY_DESCRIPTOR.kernel
    assert kernel.build_program(op, extension) == kernel.build_program(op, legacy)
    fused_binding = replace(op.abi_binding, device_kernel_expansion=("sk_split_qkv_norm_rope",))
    with pytest.raises(ModelingError, match="super_kernel_deferred_v0_2_1"):
        triton_program_for_op(replace(op, abi_binding=fused_binding))
