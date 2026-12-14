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
from mindie_agent.sim.hub.abi_resolver import load_cann_abi_snapshot, resolve_abi_registry
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    DTypePeakEntry,
    PortName,
    ResolvedAbiCapability,
    ResolvedHardwareEnv,
    ResourceKey,
)
from mindie_agent.sim.ir.domain_types import SymbolName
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
from mindie_agent.sim.ir.op_contracts import OpPortContract, OpQuantContract
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry
from mindie_agent.sim.ir.op_enums import KernelFamily
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.model_catalog import load_model
from mindie_agent.sim.prediction import feedforward
from mindie_agent.sim.prediction.frontend.moe_fusion_declarations import (
    _probe_grouped_moe_fusion_status_logical,
)
from mindie_agent.sim.prediction.frontend.moe_native_calls import _LogicalDispatchPortView
from mindie_agent.sim.prediction.frontend.mqsmla_abi_declaration import (
    build_mqsmla_abi_query,
    verify_mqsmla_abi,
)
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
from mindie_agent.sim.schema.abi import AbiCatalogSnapshot
from mindie_agent.sim.schema.case import RuntimeStackContext, Software
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.physical_mechanisms import DAV_2201_PRESET
from mindie_agent.sim.schema.scenario import resolve_layer_geometry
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


@pytest.mark.parametrize(("model_key", "ffn"), (("qwen3-32b", "dense"), ("kimi-k3.1", "moe")))
def test_ordinary_ffn_routes_and_grounds_activation(extension_catalog, model_key, ffn):
    assert _ARCH in registered_soc_archs()
    runtime = Software(stack_context=RuntimeStackContext(target_arch=f" {_ARCH.lower()} "))
    model = load_model(model_key)
    plan = next(layer for layer in model.layer_plans if layer.ffn == ffn)
    lower = feedforward.dense_logical if ffn == "dense" else feedforward.alltoall_logical
    kwargs = dict(prefix="ffn", deps="input", stage=0, requests=("r0",), tokens=2, model=model,
                  parallel=ParallelSpec(), mode="decode")
    swiglu = replace(plan, ffn_activation="silu", swiglu_limit=0.0)
    expected, tail = lower(
        plan=swiglu, runtime=replace(runtime, stack_context=RuntimeStackContext(target_arch="A5")), **kwargs,
    )
    actual, actual_tail = lower(plan=swiglu, runtime=runtime, **kwargs)
    assert actual_tail == tail
    assert [(node.op_id, node.execution.lowering.resource_work) for node in actual] == [
        (node.op_id, node.execution.lowering.resource_work) for node in expected
    ]
    assert tail == expected[-1].op_id
    with pytest.raises(ModelingError, match="unsupported_activation_abi_arch"):
        lower(
            plan=swiglu,
            runtime=replace(runtime, stack_context=RuntimeStackContext(target_arch="unregistered-arch")),
            **kwargs,
        )

    ops, _ = lower(plan=replace(swiglu, swiglu_limit=7.0), runtime=runtime, **kwargs)
    clipped = [op for op in ops if op.execution.lowering.aclnn_symbol == Slot.of(SymbolName(symbols.ClippedSwiglu))]
    assert clipped and all(tuple(kind.value for kind in op.execution.lowering.native_kinds) == ("ClippedSwiglu",)
                           for op in clipped)
    if ffn == "moe":
        assert any(op.op_id.startswith("ffn.expert_act") for op in clipped)
    snapshot = load_cann_abi_snapshot(_ARCH)
    assert snapshot.manifest_sha256 == extension_catalog.payload_sha256
    assert symbols.ClippedSwiglu in snapshot.available_symbols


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
    op = _LogicalDispatchPortView(
        op_id=node.op_id, dtype="bf16", ports=node.ports, precision_abi=EMPTY_SLOT, quant=node.quant, execution=node.execution,
    )
    projected = project_native_dispatch_ports(op, geom=geom, world_size=2, soc_arch=extension_catalog.device_arch)
    assert projected == project_native_dispatch_ports(op, geom=geom, world_size=2, soc_arch="A5")
    assert projected[0][0].shape == (2, geom.hidden_size)
    with pytest.raises(ModelingError, match="dispatch_ports_soc_arch_invalid"):
        project_native_dispatch_ports(op, geom=geom, world_size=2, soc_arch="invalid arch")


def test_grouped_moe_probe_reaches_extension_catalog(extension_catalog):
    runtime = Software(stack_context=RuntimeStackContext(target_arch=_ARCH.lower()))
    gate = _logical("expert_gate", "grouped_gemm", (16, 512))
    activation = replace(gate, op_id="expert_act", semantic_kind="swiglu", quant_role="swiglu")
    quant = OpQuantContract(
        activation_format=Slot.of(DTypeCode.FP8_E4M3), weight_format=Slot.of(DTypeCode.FP8_E4M3),
        activation_scale_format=Slot.of(DTypeCode.FP8_E8M0), activation_group_size=Slot.of(32),
    )
    status, evidence = _probe_grouped_moe_fusion_status_logical(
        runtime=runtime, activation=activation, gate=gate, gate_quant=quant, down_quant=quant, latent=512,
        expert_width=256, local_experts=1, situ_mx_domain=False, abi_registry=resolve_abi_registry(),
    )
    assert extension_catalog.device_arch in registered_soc_archs()
    assert status == "fused_new_kernel_required"
    assert evidence == "probed_abi_rejected:probed_abi_rejected"


def test_mqsmla_uses_extension_snapshot_for_query_and_verdict(extension_catalog):
    geometry = dict(quant_mode=1, active_q=1, heads=16, batch=1, compressed_cache=False, topk_present=False)
    query = build_mqsmla_abi_query(soc_arch=f" {_ARCH.lower()} ", **geometry)
    assert (query.soc_arch, query.sku_id, query.stack_or_cann_version) == (
        _ARCH, _SKU, extension_catalog.stack_or_cann_version,
    )
    verdict = verify_mqsmla_abi(soc_arch=_ARCH, **geometry)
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
