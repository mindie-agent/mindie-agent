# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from dataclasses import replace
from math import prod
from typing import Literal

import pytest
from mindie_agent.contracts.abi_derivation import CaptureContext, derive_captured_abi_invocation
from mindie_agent.contracts.abi_registry import CANN_EXTENDED_OP_TEMPLATES
from mindie_agent.contracts.abi_signatures import DEFAULT_ABI_REGISTRY
from mindie_agent.contracts.ir.capability import CapabilityGap
from mindie_agent.sim.ir.abi_derivation import derive_modeled_abi_invocation
from mindie_agent.sim.ir.bindings import DTypeCode, ResolvedAbiCapability, parse_dtype_code
from mindie_agent.sim.ir.leaf_specs import (
    CacheCommitKernelSpec,
    CollectiveKernelSpec,
    LeafKernelSpec,
    MatrixKernelSpec,
    RotaryParams,
    VectorNormKernelSpec,
)
from mindie_agent.sim.ir.physical_plan import (
    HcclCommGroup,
    PhysicalKernelOp,
    PhysicalTensorLayout,
    parse_physical_storage_format,
)
from mindie_agent.sim.ir.total_values import Slot

pytestmark = pytest.mark.tier0
_VECTOR_SPEC = VectorNormKernelSpec(variant="elementwise_generic")


def _tensor(
    name: str,
    shape: tuple[int, ...],
    dtype: str | DTypeCode = DTypeCode.BF16,
    *,
    layout: str = "ND",
    physical: tuple[int, ...] | None = None,
) -> PhysicalTensorLayout:
    dtype_code = parse_dtype_code(dtype)
    element_bytes = {
        DTypeCode.BF16: 2, DTypeCode.INT8: 1, DTypeCode.INT32: 4,
        DTypeCode.INT64: 8, DTypeCode.FP32: 4, DTypeCode.FP8_E4M3: 1,
    }[dtype_code]
    physical = shape if physical is None else physical
    return PhysicalTensorLayout(name, shape, physical, parse_physical_storage_format(layout), dtype_code,
                                prod(shape) * element_bytes, prod(physical) * element_bytes)


def _op(
    symbol: str,
    inputs: tuple[PhysicalTensorLayout, ...] = (),
    outputs: tuple[PhysicalTensorLayout, ...] = (),
    *,
    spec: LeafKernelSpec = _VECTOR_SPEC,
    group: HcclCommGroup | None = None,
    abi_id: str = "",
    launch_path: Literal["hccl", "torch_npu", "triton"] = "torch_npu",
) -> PhysicalKernelOp:
    return PhysicalKernelOp(
        occurrence_key=(0, 0, 0, "test_occurrence"),
        source_logical_ids=("test_occurrence",),
        family=spec.kind,
        abi_binding=ResolvedAbiCapability(
            symbol, symbol, True, Slot(), launch_path, "caller", Slot(), abi_id=abi_id,
        ),
        inputs=inputs,
        outputs=outputs,
        spec=spec,
        workspace_bytes=0,
        hccl_group=Slot.of(group) if group is not None else Slot.empty(),
        stream_id=0,
        capture_mode="eager",
        data_deps=(),
        control_deps=(),
    )


@pytest.mark.parametrize("c0", [16, 32, 64])
def test_small_m_quantized_projection_preserves_sparse_slots_and_nz_tiles(c0):
    physical = (2, 4, 16, c0)
    width = 2 * c0
    op = _op(
        "QuantBatchMatmulV5",
        (_tensor("activation", (4, 64), "int8"),
         _tensor("weight", physical, "int8", layout="NZ"),
         _tensor("token_scale", (4,), "fp32"),
         _tensor("channel_scale", (width,), "fp32")),
        (_tensor("projection", (4, width)),),
        spec=MatrixKernelSpec(m=4, n=width, k=64, padded_m=16, transpose_b=False),
    )
    invocation = derive_modeled_abi_invocation(op, explicit_attrs={"group_size": 32}).invocation
    inputs = invocation.input_map()
    attrs = invocation.attr_map()
    assert invocation.status == "complete"
    assert inputs["x1_scale"].shape == (4,)
    assert inputs["x2_scale"].shape == (width,)
    assert inputs["x1_scale"].abi_index < inputs["x2_scale"].abi_index
    assert inputs["x2"].shape == (64, width)
    assert inputs["x2"].physical_shape == physical
    assert inputs["x2"].storage_format == f"FRACTAL_NZ(C0={c0}, phys={list(physical)})"
    assert tuple(attrs[dim].value for dim in ("m", "n", "k")) == (4, width, 64)
    assert attrs["transpose_b"].value is False
    assert attrs["quant_mode"].value == "pertoken_perchannel"
    missing_scale = derive_modeled_abi_invocation(replace(op, inputs=op.inputs[:-1])).invocation
    assert missing_scale.status == "partial_missing_shapes"
    assert missing_scale.missing_required_inputs == ("x2_scale",)


def test_explicit_logical_matrix_shape_survives_physical_padding():
    op = _op(
        "MatMul",
        (_tensor("x1", (3, 64), layout="NZ", physical=(4, 1, 16, 16)),
         _tensor("x2", (64, 48), layout="NZ", physical=(3, 4, 16, 16))),
        (_tensor("out", (3, 48), layout="NZ", physical=(3, 1, 16, 16)),),
    )
    invocation = derive_modeled_abi_invocation(op).invocation
    assert invocation.status == "complete"
    assert invocation.input_map()["x1"].shape == (3, 64)
    assert invocation.input_map()["x1"].physical_shape == (4, 1, 16, 16)
    assert invocation.attr_map()["m"].value == 3


def test_fp8_paged_cache_matches_capture_signature():
    fp8 = "FLOAT8_E4M3FN"
    inputs = (
        _tensor("x", (3, 2, 128), fp8),
        _tensor("cache", (32, 128, 2, 128), fp8, layout="PA_BSND"),
        _tensor("slot_mapping", (3,), "int32"),
    )
    op = _op("ScatterPaCache", inputs, (inputs[1],), spec=CacheCommitKernelSpec(cache_dtype=DTypeCode.FP8_E4M3))
    result = derive_modeled_abi_invocation(op)
    invocation = result.invocation
    captured = derive_captured_abi_invocation(
        name="ScatterPaCache",
        input_shapes="3,2,128;32,128,2,128;3",
        input_dtypes="FLOAT8_E4M3FN;FLOAT8_E4M3FN;INT32",
        input_formats="ND;PA_BSND;ND",
        output_shapes="32,128,2,128",
        output_dtypes=fp8,
        output_formats="PA_BSND",
    )
    assert invocation.status == "complete"
    assert invocation.source_origin == "modeled_sim"
    assert invocation.input_map()["cache"].provenance == "modeled"
    assert invocation.output_map()["cache"].dtype == "fp8_e4m3"
    assert invocation.output_map()["cache"].storage_format == "PA_BSND"
    assert invocation.signature_digest() == captured.signature_digest()
    assert not result.capability_gap.present


def test_wave14_named_optional_slots_and_context_attrs():
    op = _op(
        "split_qkv_rmsnorm_rope_kernel",
        (_tensor("qkv", (3, 512)), _tensor("q_weight", (128,)), _tensor("k_weight", (128,))),
        (_tensor("query", (3, 2, 128)), _tensor("key", (3, 1, 128)), _tensor("value", (3, 1, 128))),
        launch_path="triton",
    )
    unresolved = derive_modeled_abi_invocation(op).invocation
    assert unresolved.status == "partial_missing_attrs"
    assert unresolved.missing_required_attrs == ("epsilon",)
    invocation = derive_modeled_abi_invocation(op, context=CaptureContext(rms_norm_eps=1e-6)).invocation
    inputs = invocation.input_map()
    assert invocation.status == "complete"
    assert inputs["q_bias"].state == "absent"
    assert inputs["k_weight"].abi_index == inputs["q_bias"].abi_index + 1
    assert inputs["k_weight"].shape == (128,)
    assert invocation.attr_map()["epsilon"].value == 1e-6
    assert invocation.attr_map()["epsilon"].provenance == "derived_from_context"


def test_rope_typo_alias_backfills_rotary_metadata():
    query = _tensor("query", (3, 2, 128))
    key = _tensor("key", (3, 1, 128))
    op = _op(
        "RoepWithSinCosCacheAICore",
        (_tensor("positions", (3,), "int64"), query, key, _tensor("cos_sin_cache", (1024, 128))),
        (query, key),
        spec=VectorNormKernelSpec(variant="rotary_embedding", rotary=Slot.of(RotaryParams(128, 128, 2, 128))),
    )
    invocation = derive_modeled_abi_invocation(op, explicit_attrs={"cache_mode": 0}).invocation
    assert invocation.abi_id == derive_captured_abi_invocation(op_type="RopeWithSinCosCache").abi_id
    assert invocation.status == "complete"
    assert invocation.attr_map()["head_size"].value == 128
    assert invocation.attr_map()["is_neox_style"].value is True


def test_search_sorted_derives_output_width_and_requires_search_side():
    op = _op(
        "SearchSorted",
        (_tensor("sortedSequence", (32,)), _tensor("self", (3,))),
        (_tensor("out", (3,), "int32"),),
    )
    missing_side = derive_modeled_abi_invocation(op).invocation
    assert missing_side.status == "partial_missing_attrs"
    assert missing_side.missing_required_attrs == ("right",)
    invocation = derive_modeled_abi_invocation(op, explicit_attrs={"right": False}).invocation
    assert invocation.status == "complete"
    assert invocation.input_map()["sorter"].state == "absent"
    assert invocation.attr_map()["out_int32"].value is True


def test_grouped_matrix_tensor_lists_keep_members_in_shared_slot_order():
    symbol = "GroupedMatmulV4"
    abi_id = derive_captured_abi_invocation(op_type=symbol).abi_id
    op = _op(
        "grouped_projection_launcher",
        (_tensor("expert_input_0", (3, 32)), _tensor("expert_input_1", (5, 32)),
         _tensor("expert_weight_0", (32, 64)), _tensor("expert_weight_1", (32, 64))),
        (_tensor("expert_output_0", (3, 64)), _tensor("expert_output_1", (5, 64))),
        abi_id=abi_id,
        spec=MatrixKernelSpec(variant="grouped_gemm", m=8, n=64, k=32),
    )
    invocation = derive_modeled_abi_invocation(
        op,
        input_names=("x", "x", "weight", "weight"),
        output_names=("out", "out"),
        input_tensor_list_lengths={"x": 2, "weight": 2},
        output_tensor_list_lengths={"out": 2},
        explicit_attrs={"split_item": 0, "group_type": -1, "group_list_type": 0, "act_type": 0},
    ).invocation
    assert invocation.status == "complete"
    assert invocation.abi_id == abi_id
    assert invocation.symbol == "grouped_projection_launcher"
    activations = invocation.input_map()["x"]
    assert activations.state == "tensor_list"
    assert activations.provenance == "modeled"
    assert tuple((item.abi_index, item.shape, item.provenance) for item in activations.list_items) == (
        (0, (3, 32), "modeled"), (1, (5, 32), "modeled"),
    )
    assert tuple(item.shape for item in invocation.output_map()["out"].list_items) == ((3, 64), (5, 64))


@pytest.mark.parametrize(
    ("symbol", "abi_id", "direction", "peer_attr"),
    [("hcom_send_17", "HcclSend", "send", "dest_rank"),
     ("hcom_receive_17", "HcclRecv", "recv", "src_rank")],
)
def test_pipeline_point_to_point_uses_distinct_buffer_and_peer_slots(symbol, abi_id, direction, peer_attr):
    payload = _tensor("pipeline_payload", (3, 128))
    op = _op(
        symbol,
        (payload,) if direction == "send" else (),
        (payload,) if direction == "recv" else (),
        spec=CollectiveKernelSpec(collective=direction, comm_axis="pp", payload_bytes=payload.payload_bytes),
        group=HcclCommGroup("pipeline", (0, 4), "HCCS"),
        launch_path="hccl",
    )
    missing_peer = derive_modeled_abi_invocation(op).invocation
    assert missing_peer.missing_required_attrs == (peer_attr,)
    invocation = derive_modeled_abi_invocation(op, explicit_attrs={peer_attr: 1}).invocation
    assert invocation.abi_id == abi_id
    assert invocation.status == "complete"
    assert len(invocation.inputs) == int(direction == "send")
    assert len(invocation.outputs) == int(direction == "recv")
    attrs = invocation.attr_map()
    assert attrs["group"].value == "pipeline"
    assert attrs["world_size"].value == 2
    assert attrs["payload_bytes"].value == payload.payload_bytes
    assert attrs["count"].value == 384


@pytest.mark.parametrize("template", CANN_EXTENDED_OP_TEMPLATES, ids=lambda item: item.abi_id)
def test_extended_operator_templates_preserve_required_argument_inventory(template):
    invocation = derive_modeled_abi_invocation(_op(template.aliases[0] if template.aliases else template.abi_id)).invocation
    assert invocation.abi_id == template.abi_id
    assert invocation.ecosystem == template.ecosystem
    assert invocation.status != "complete"
    assert invocation.missing_required_inputs == tuple(
        slot.name for slot in (*template.inputs, *template.outputs) if not slot.optional
    )


@pytest.mark.parametrize(
    "symbol", ["DeepGEMM", "pto::flash_mla", "tilelang_dsl.mixed_quant_sparse_flash_mla",
               "LightningIndexer", "_engram_gate_kernel", "MoeDistributeDispatchV2"],
)
def test_cross_ecosystem_registry_resolution(symbol):
    invocation = derive_modeled_abi_invocation(_op(symbol)).invocation
    capture = derive_captured_abi_invocation(name=symbol, op_type=symbol)
    assert invocation.abi_id == capture.abi_id != ""
    assert invocation.ecosystem == capture.ecosystem
    assert invocation.missing_required_inputs == capture.missing_required_inputs
    assert len(DEFAULT_ABI_REGISTRY.all_templates()) >= 145


@pytest.mark.parametrize("symbol", ["sk_368_full_model_start_static_kernel_21", "SuperKernel"])
def test_superkernel_preserves_catalog_identity_and_instance_descriptors(symbol):
    tensor = _tensor("activation", (4, 128))
    result = derive_modeled_abi_invocation(_op(symbol, (tensor,), (tensor,)))
    invocation = result.invocation
    assert invocation.abi_id == "SuperKernel"
    assert invocation.status == "unknown_abi"
    assert invocation.inputs[0].shape == invocation.outputs[0].shape == tensor.logical_shape
    assert result.capability_gap.present
    assert result.capability_gap.value.gap_id == "super_kernel_deferred_v0_2_1"
    assert result.capability_gap.value.code == "SIM_CAPABILITY_GAP_V021"
    assert result.capability_gap.value.gap_scope == "simulation"
    reason = result.capability_gap.value.reason
    assert reason == "Unsupported capability: SuperKernel is not modeled in the current simulator"


@pytest.mark.parametrize("symbol", ["Load3D", "ascendc::NDDMA", "UpdatableGraph", "dcci", "SQ-CQ"])
def test_deferred_scope_blocks_simulation(symbol):
    result = derive_modeled_abi_invocation(_op(symbol))
    assert result.invocation.status == "unknown_abi"
    gap = result.capability_gap.value
    assert isinstance(gap, CapabilityGap)
    assert (gap.code, gap.gap_scope, gap.severity, gap.blocking_shipping) == (
        "SIM_CAPABILITY_GAP_V021", "simulation", "blocking", True,
    )
    assert gap.feature_or_knob != "SuperKernel"
    assert gap.reason == f"Unsupported capability: {gap.feature_or_knob} is not modeled in the current simulator"


@pytest.mark.parametrize(
    ("symbol", "family"),
    [("MatMulUnregisteredVariant", "GEMM_FFN"), ("unregistered_operation", None)],
)
def test_unknown_abi_retains_only_taxonomy_supported_family(symbol, family):
    result = derive_modeled_abi_invocation(_op(symbol))
    assert result.invocation.abi_id == ""
    assert result.invocation.status == "unknown_abi"
    assert result.invocation.cann_op_family == family
    assert result.invocation.family == (family or "unknown")
    assert not result.capability_gap.present
