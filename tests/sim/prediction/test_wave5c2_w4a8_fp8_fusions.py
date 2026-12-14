# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify executable ABI selection for quantized decode paths."""

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import api
from mindie_agent.sim.compose.structure_subgraphs import subgraph_contract
from mindie_agent.sim.ir.leaf_specs import SparseIndexerKernelSpec
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.step import OriginStepEvaluation, StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier1

A3 = "Ascend910_9382"
A5 = "Ascend950DT_9582"


@pytest.mark.parametrize(("sku", "model", "quant", "index_dtype", "indexer_symbol", "weight_dtype"), [
    (A3, "deepseek-v3.2", "w4a8", None, symbols.LightningIndexer, "bf16"),
    (A3, "deepseek-v3.2", "w8a8", None, symbols.LightningIndexer, "bf16"),
    (A3, "deepseek-v3.2", "w8a8", "int8", symbols.QuantLightningIndexerV2, "fp16"),
    (A5, "glm-5.3", "fp8", None, symbols.LightningIndexer, "bf16"),
    (A5, "deepseek-v3.2", "fp8", "fp8_e4m3", symbols.QuantLightningIndexerV2, "fp32"),
])
def test_indexed_float_cache_binds_sparse_attention(
    sku, model, quant, index_dtype, indexer_symbol, weight_dtype,
):
    case = api.compose_case(model, sku, options={
        "admission_mode": _PROBE,
        "layers": 4, "tp": 8, "ep": 8, "quant": quant, "indexer_kv_dtype": index_dtype,
    })
    result = api.evaluate_step(case, StepRequest("decode", 1, 512, 1, scope="model", admission_mode=_PROBE))
    assert isinstance(result, OriginStepEvaluation)
    result.physical_plan.validate_executable_abis()
    for _, kernels in result.physical_plan.kernels_by_rank:
        attention, = [
            op for op in kernels
            if op.occurrence_key[-1].startswith("s0.l0.latent_attention")
        ]
        assert attention.abi_binding.aclnn_symbol == symbols.SparseFlashAttentionVllm
        assert attention.abi_binding.abi_verification_basis in {"verified_shipping", "range_inferred_shipping"}
        indexer, = [op for op in kernels if op.abi_binding.aclnn_symbol == indexer_symbol
                    and op.occurrence_key[-1].startswith("s0.l0.")]
        assert indexer.abi_binding.abi_verification_basis == "verified_shipping"
        assert isinstance(indexer.spec, SparseIndexerKernelSpec)
        assert indexer.spec.head_weight_dtype == weight_dtype
        assert indexer.occurrence_key[-1] in attention.data_deps


def test_weight_only_kimi_uses_floating_absorption_and_expansion():
    options = {
        "admission_mode": _PROBE,
        "layers": 16, "dp": 1, "tp": 8, "ep": 8, "pp": 1,
        "prompt_tokens": 512, "output_tokens": 48, "concurrency": 1,
        "graph_capture_mode": "decode_only_graph_capture", "exclude_optimizations": ("mla_prolog_fusion",),
    }
    with pytest.raises(ModelingError, match=r"model_(quant_method|effective_quant)_unsupported:w4a16"):
        api.compose_case("kimi-k2.6", A5, options={**options, "quant": "w4a16"})
    case = api.compose_case("kimi-k2.6", A5, options={**options, "quant": "mxfp4_routed_only"})
    result = api.evaluate_step(case, StepRequest("decode", 1, 512, 1, scope="model", admission_mode=_PROBE))
    assert isinstance(result, OriginStepEvaluation)
    result.physical_plan.validate_executable_abis()
    for _, kernels in result.physical_plan.kernels_by_rank:
        operators = {op.occurrence_key[-1]: op for op in kernels}
        for projection in ("q_absorb", "v_expand"):
            operation = operators[f"s0.l0.{projection}"]
            assert operation.abi_binding.aclnn_symbol == "torch_npu.npu_transpose_batchmatmul"
            assert operation.abi_binding.abi_verification_basis == "verified_shipping"
            assert {port.dtype for port in operation.input_ports} == {"bf16"}


@pytest.mark.parametrize(("sku", "quant", "symbol"), [
    (A3, "w8a8", symbols.GroupedMatmulSwigluQuant),
    (A5, "mxfp8", symbols.GroupedMatmulSwigluQuantWeightNzV2),
])
def test_sealed_grouped_fusions_keep_one_kernel_boundary(sku, quant, symbol):
    case = api.compose_case("deepseek-v3.2", sku, options={
        "admission_mode": _PROBE,
        "layers": 4, "tp": 1, "dp": 4, "ep": 4, "num_devices": 4,
        "quant": quant, "moe_comm_mode": "mc2", "enable_force_eplb": True,
    })
    result = api.evaluate_step(case, StepRequest("decode", 1, 256, (4,) * 4, scope="model", admission_mode=_PROBE))
    assert isinstance(result, OriginStepEvaluation)
    result.physical_plan.validate_executable_abis()
    for _, kernels in result.physical_plan.kernels_by_rank:
        fused, = [op for op in kernels if op.occurrence_key[-1] == "s0.l3.expert_down.quantize"]
        assert fused.abi_binding.aclnn_symbol == symbol
        assert fused.abi_binding.abi_verification_basis == "verified_shipping"
        assert "s0.l3.expert_up" in fused.source_logical_ids
        assert "s0.l3.expert_act" in fused.source_logical_ids


@pytest.mark.parametrize(("weight", "width", "scale", "kind"), [
    ("int4", 7168, "fp32", "GroupedMatmulSwigluQuantV2"),
    ("int4", 20000, "fp32", None),
    ("int8", 7168, "fp32", "GroupedMatmulSwigluQuant"),
    ("int8", 7168, "fp16", None),
])
def test_a3_grouped_contract_probes_precision_and_width(weight, width, scale, kind):
    contract = subgraph_contract({
        "role": "grouped_gate_up_activation_quant",
        "arch_family": "A3",
        "tensor_view": {
            "input_dtype": "int8", "weight_dtype": weight, "output_dtype": "int8",
            "input_scale_dtype": "fp32", "output_scale_dtype": scale,
            "input_width": width, "intermediate_width": 2048, "local_experts": 64,
        },
    })
    assert (contract[1] if contract else None) == kind


def test_native_logical_norm_quant_mla_and_transforms_ssa_rewrites() -> None:
    from dataclasses import replace

    from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
    from mindie_agent.sim.ir.domain_types import ResourceKey, SymbolName
    from mindie_agent.sim.ir.feature_plan import CaptureSegmentKey
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
    from mindie_agent.sim.ir.op_contracts import (
        OpPortContract,
        OpQuantContract,
        PhysicalCaptureDeclaration,
    )
    from mindie_agent.sim.ir.op_domain_contracts import (
        LogicalMatrixGeometry,
        LogicalOpAttributes,
        TensorGeometry,
    )
    from mindie_agent.sim.ir.op_execution_contracts import (
        OpAttentionContract,
        OpExecutionContract,
        OpLoweringContract,
    )
    from mindie_agent.sim.ir.op_extended_contracts import MatrixExecutionDeclaration
    from mindie_agent.sim.ir.total_values import Slot
    from mindie_agent.sim.prediction.frontend.mla_resource_fusion import (
        lower_native_fusions_logical,
    )
    from mindie_agent.sim.prediction.frontend.norm_quant_rewrite import (
        norm_quant_logical,
        residual_norm_logical,
    )
    from mindie_agent.sim.prediction.structure_groups import _DeclaredSubgraph, _MlaPrologView
    from mindie_agent.sim.prediction.transforms import (
        activation_quantization_logical,
        insert_representations_logical,
        lower_implementations_logical,
        online_indexer_topk_logical,
    )
    from mindie_agent.sim.schema.case import Software

    # 1. Native SSA activation_quantization_logical (dynamic + static via closed quant_category)
    #    followed by norm_quant_logical and residual_norm_logical.
    prev = LogicalOpNode(
        op_id="s0.l0.prev", semantic_kind="gemm", layer_idx=0, role="decode",
        logical_inputs=(), logical_outputs=(TensorSpec("output", (4, 128), DTypeCode.BF16, 1024),),
        data_deps=(), control_deps=(), quant_role="gemm",
    )
    branch = LogicalOpNode(
        op_id="s0.l0.branch", semantic_kind="gemm", layer_idx=0, role="decode",
        logical_inputs=(), logical_outputs=(TensorSpec("output", (4, 128), DTypeCode.BF16, 1024),),
        data_deps=(), control_deps=(), quant_role="gemm",
    )
    res_add = LogicalOpNode(
        op_id="s0.l0.res_add", semantic_kind="elementwise", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("output", (4, 128), DTypeCode.BF16, 1024), TensorSpec("output", (4, 128), DTypeCode.BF16, 1024)),
        logical_outputs=(TensorSpec("output", (4, 128), DTypeCode.BF16, 1024),),
        data_deps=("s0.l0.prev", "s0.l0.branch"), control_deps=(), quant_role="residual",
        input_producers=((0, "s0.l0.prev", "output"), (1, "s0.l0.branch", "output")),
        execution=OpExecutionContract(lowering=OpLoweringContract(
            structure_role=Slot.of("residual"), native_kind=Slot.of(SymbolName("Add")),
        )),
    )
    norm = LogicalOpNode(
        op_id="s0.l0.norm1", semantic_kind="rmsnorm", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("output", (4, 128), DTypeCode.BF16, 1024),),
        logical_outputs=(TensorSpec("norm", (4, 128), DTypeCode.BF16, 1024),),
        data_deps=("s0.l0.res_add",), control_deps=(), quant_role="rmsnorm",
        input_producers=((0, "s0.l0.res_add", "output"),),
    )
    proj = LogicalOpNode(
        op_id="s0.l0.q_a", semantic_kind="gemm", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("norm", (4, 128), DTypeCode.BF16, 1024),),
        logical_outputs=(TensorSpec("output", (4, 64), DTypeCode.BF16, 512),),
        data_deps=("s0.l0.norm1",), control_deps=(), quant_role="gemm",
        input_producers=((0, "s0.l0.norm1", "norm"),),
        logical_attrs=LogicalOpAttributes(matrix_geometry=Slot.of(LogicalMatrixGeometry(4, 64, 128))),
        quant=OpQuantContract(
            activation_format=Slot.of(DTypeCode.INT8), input_format=Slot.of(DTypeCode.INT8),
            compute_format=Slot.of(DTypeCode.INT8), output_format=Slot.of(DTypeCode.BF16),
            activation_group_size=Slot.of(128), activation_scale_format=Slot.of(DTypeCode.FP32),
            activation_scale_shape=Slot.of((4,)), activation_scale_bytes=Slot.of(16.0),
        ),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(program_kind=Slot.of("matmul")),
            matrix=Slot.of(MatrixExecutionDeclaration(matrix_shape=Slot.of((4, 64, 128)), quant_category=Slot.of(ResourceKey("mla.q_a")))),
        ),
    )
    quantized = activation_quantization_logical((prev, branch, res_add, norm, proj), "bf16")
    q_by_id = {n.op_id: n for n in quantized}
    assert "s0.l0.q_a.quantize" in q_by_id
    assert q_by_id["s0.l0.q_a"].ports.activation_producer == Slot.of(NodeId("s0.l0.q_a.quantize"))

    # Static per-tensor quantization via closed quant_category (no .recipe required).
    static_q = activation_quantization_logical((prev, branch, res_add, norm, proj), "bf16", static_roles={"mla.q_a_proj"})
    sq_by_id = {n.op_id: n for n in static_q}
    assert sq_by_id["s0.l0.q_a.quantize"].source_boundary == "kernel"
    assert sq_by_id["s0.l0.q_a.quantize"].execution.lowering.native_kind == Slot.of(SymbolName("AscendQuantV2"))

    # Norm + Quant (+ absorbed Residual) -> add_rmsnorm_quant, and standalone residual_norm -> add_rmsnorm.
    fused_nq = norm_quant_logical(quantized, "bf16")
    nq_by_id = {n.op_id: n for n in fused_nq}
    assert nq_by_id["s0.l0.q_a.quantize"].semantic_kind == "add_rmsnorm_quant"
    assert "s0.l0.norm1" not in nq_by_id and "s0.l0.res_add" not in nq_by_id
    assert any(s.name == "residual" for s in nq_by_id["s0.l0.q_a.quantize"].logical_outputs)
    fused_res = residual_norm_logical((prev, branch, res_add, norm), "bf16")
    res_by_id = {n.op_id: n for n in fused_res}
    assert res_by_id["s0.l0.norm1"].semantic_kind == "add_rmsnorm"
    assert "s0.l0.res_add" not in res_by_id

    # 2. Native SSA online_indexer_topk_logical via ir.graph_rewriter.
    idx_score = LogicalOpNode(
        op_id="s0.l0.index_scores", semantic_kind="indexer", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("output", (4, 64), DTypeCode.BF16, 512),),
        logical_outputs=(TensorSpec("output", (4, 16), DTypeCode.FP32, 256),),
        data_deps=("s0.l0.q_a",), control_deps=(), quant_role="indexer",
        input_producers=((0, "s0.l0.q_a", "output"),),
        execution=OpExecutionContract(attention=OpAttentionContract(
            index_score_shards=Slot.of(1), index_context_partitions=Slot.of(1),
            index_candidate_filter=Slot.of(False), index_head_reduction=Slot.of("complete_local"),
        )),
    )
    idx_topk = LogicalOpNode(
        op_id="s0.l0.index_topk", semantic_kind="topk", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("output", (4, 16), DTypeCode.FP32, 256),),
        logical_outputs=(TensorSpec("output", (4, 8), DTypeCode.INT32, 128),),
        data_deps=("s0.l0.index_scores",), control_deps=(), quant_role="topk",
        input_producers=((0, "s0.l0.index_scores", "output"),),
    )
    idx_fused = online_indexer_topk_logical((proj, idx_score, idx_topk), "bf16")
    idx_by_id = {n.op_id: n for n in idx_fused}
    assert "s0.l0.index_scores" not in idx_by_id
    assert idx_by_id["s0.l0.index_topk"].semantic_kind == "indexer"
    assert idx_by_id["s0.l0.index_topk"].data_deps == ("s0.l0.q_a",)

    # 3. Native SSA insert_representations_logical + lower_implementations_logical.
    rt = Software(lowering_passes=("activation_quantization", "norm_quant", "residual_norm"), enable_torch_compile=True)
    rep_nodes, inserted = insert_representations_logical((prev, branch, res_add, norm, proj), rt, "bf16")
    assert inserted
    lowered_nodes = lower_implementations_logical(rep_nodes, rt, "bf16", resource_fusion=False, preactivated=True)
    assert {n.op_id: n for n in lowered_nodes}["s0.l0.q_a.quantize"].semantic_kind == "add_rmsnorm_quant"

    # 4. Native SSA lower_native_fusions_logical contracts MLA prolog & rejects mixed capture.
    group = _DeclaredSubgraph("s0.l0.mla_prolog", role=Slot.of("mla_prolog"), mla_prolog=Slot.of(_MlaPrologView(0, 0, "", "", (), "", "", "", False)))
    cap1 = PhysicalCaptureDeclaration(graph_captured=Slot.of(True), segment_ordinal=1, segment=Slot.of(CaptureSegmentKey("body", "body", 1)))
    cap2 = PhysicalCaptureDeclaration(graph_captured=Slot.of(True), segment_ordinal=2, segment=Slot.of(CaptureSegmentKey("body", "body", 2)))
    kv_norm = LogicalOpNode(
        op_id="s0.l0.kv_norm", semantic_kind="rmsnorm", layer_idx=0, role="decode",
        logical_inputs=(), logical_outputs=(TensorSpec("norm", (4, 64), DTypeCode.BF16, 512),),
        data_deps=(), control_deps=(), quant_role="rmsnorm", capture=Slot.of(cap1),
    )
    q_absorb = LogicalOpNode(
        op_id="s0.l0.q_absorb", semantic_kind="matmul", layer_idx=0, role="decode",
        logical_inputs=(), logical_outputs=(TensorSpec("output", (4, 64), DTypeCode.BF16, 512),),
        data_deps=(), control_deps=(), quant_role="matmul", capture=Slot.of(cap1),
        execution=OpExecutionContract(lowering=OpLoweringContract(structure_subgraph_memberships=(group,))),
    )
    kv_store = LogicalOpNode(
        op_id="s0.l0.kv_store", semantic_kind="cache_store", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("norm", (4, 64), DTypeCode.BF16, 512),),
        logical_outputs=(TensorSpec("output", (4, 64), DTypeCode.BF16, 512),),
        data_deps=("s0.l0.kv_norm",), control_deps=(), quant_role="cache_store",
        input_producers=((0, "s0.l0.kv_norm", "norm"),), capture=Slot.of(cap1),
        ports=OpPortContract(),
        execution=OpExecutionContract(lowering=OpLoweringContract(structure_subgraph_memberships=(group,), structure_subgraphs=(group,))),
    )
    q_geo = TensorGeometry(PortName("x"), Slot.of(DTypeCode.BF16), Slot.of((4, 64)), producer=Slot.of(NodeId("s0.l0.q_absorb")))
    kv_geo = TensorGeometry(
        PortName("kv_cache"), Slot.of(DTypeCode.BF16), Slot.of((1024, 576)),
        producer=Slot.of(NodeId("s0.l0.kv_store")), producer_port=Slot.of(PortName("kv_cache")),
    )
    qar_amax = LogicalOpNode(
        op_id="s0.l0.qar_amax", semantic_kind="vector", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("output", (4, 64), DTypeCode.BF16, 512),),
        logical_outputs=(TensorSpec("output", (4,), DTypeCode.FP32, 16),),
        data_deps=("s0.l0.q_absorb", "s0.l0.kv_store"), control_deps=(), quant_role="vector",
        input_producers=((0, "s0.l0.q_absorb", "output"),),
        ports=OpPortContract(tensor_inputs=(q_geo, kv_geo)),
        logical_attrs=LogicalOpAttributes(source_views=(q_geo,)),
    )
    fused_mla, rewired_qar = lower_native_fusions_logical((q_absorb, kv_norm, kv_store, qar_amax), Software(), {"roles": ["mla_prolog"]})
    assert fused_mla.semantic_kind == "native_fusion" and fused_mla.op_id == "s0.l0.mla_prolog.native"
    assert rewired_qar.ports.tensor_inputs[0].producer == Slot.of(NodeId("s0.l0.mla_prolog.native"))
    assert rewired_qar.ports.tensor_inputs[0].producer_port.present
    assert rewired_qar.ports.tensor_inputs[1].producer == Slot.of(NodeId("s0.l0.mla_prolog.native"))
    assert rewired_qar.ports.tensor_inputs[1].shape == Slot.of((1024, 576))
    assert rewired_qar.logical_attrs.source_views[0].producer == Slot.of(NodeId("s0.l0.mla_prolog.native"))
    with pytest.raises(ModelingError, match="^native_fusion_crosses_graph_capture_boundary$"):
        lower_native_fusions_logical((kv_norm, replace(kv_store, capture=Slot.of(cap2))), Software(), {"roles": ["mla_prolog"]})
