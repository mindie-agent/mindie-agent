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
from mindie_agent.sim.frontend import admit_and_compile_step
from mindie_agent.sim.ir.leaf_specs import SparseIndexerKernelSpec
from mindie_agent.sim.prediction.structure_subgraphs import subgraph_contract
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.spec import (
    UNSET,
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    SimulationSpec,
    WorkloadSpec,
)

pytestmark = pytest.mark.tier1

A3 = "Ascend910_9382"
A5 = "Ascend950DT_9582"


@pytest.mark.parametrize(("sku", "model", "quant", "index_dtype", "indexer_symbol", "weight_dtype"), [
    (A3, "deepseek-v3.2", "w4a8", None, symbols.LightningIndexer, "bf16"),
    (A3, "deepseek-v3.2", "w8a8", None, symbols.LightningIndexer, "bf16"),
    # A3 indexer_select_post_process casts weights to FP16 and dispatches
    # torch_npu.npu_quant_lightning_indexer. The FP8 A5 path uses V2.
    (A3, "deepseek-v3.2", "w8a8", "int8", symbols.InnerQuantLightningIndexer, "fp16"),
    (A5, "glm-5.3", "fp8", None, symbols.LightningIndexer, "bf16"),
    (A5, "deepseek-v3.2", "fp8", "fp8_e4m3", symbols.QuantLightningIndexerV2, "fp32"),
])
def test_indexed_float_cache_binds_sparse_attention(
    sku, model, quant, index_dtype, indexer_symbol, weight_dtype,
):
    spec = SimulationSpec(
        model=model,
        hardware=HardwareTarget(sku=sku, num_devices=8),
        parallel=ParallelSpec(tp=8, ep=8),
        opt=OptimizationSpec(
            quant=quant,
            indexer_kv_dtype=index_dtype if index_dtype is not None else UNSET,
        ),
        expert=ExpertOverrides(layers=4),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    compiled = admit_and_compile_step(resolve_step(scenario, DecodeRequest(bs=1, ctx=512)), evaluate=False)
    compiled.physical_plan.validate_executable_abis()
    for _, kernels in compiled.physical_plan.kernels_by_rank:
        attention, = [
            op for op in kernels
            if op.occurrence_key[-1] in {"s0.l0.latent_attention", "s0.l0.attn"}
        ]
        assert attention.abi_binding.aclnn_symbol in {symbols.SparseFlashAttentionVllm, symbols.FusedInferAttentionScore}
        assert attention.abi_binding.abi_verification_basis in {"verified_shipping", "range_inferred_shipping"}
        indexer, = [op for op in kernels if op.abi_binding.aclnn_symbol == indexer_symbol
                    and op.occurrence_key[-1].startswith("s0.l0.")]
        assert indexer.abi_binding.abi_verification_basis == "verified_shipping"
        assert isinstance(indexer.spec, SparseIndexerKernelSpec)
        assert indexer.spec.head_weight_dtype == weight_dtype
        assert indexer.occurrence_key[-1] in attention.data_deps


def test_weight_only_kimi_uses_floating_absorption_and_expansion():
    def _spec(quant: str) -> SimulationSpec:
        return SimulationSpec(
            model="kimi-k2.6",
            hardware=HardwareTarget(sku=A5, num_devices=8),
            parallel=ParallelSpec(dp=1, tp=8, ep=8, pp=1),
            opt=OptimizationSpec(quant=quant, graph_capture="full", mlapo=False),
            workload=WorkloadSpec(prompt_tokens=512, output_tokens=48, concurrency=1),
            expert=ExpertOverrides(layers=16),
            admission_tier="structural_probe",
        )

    with pytest.raises(ModelingError):
        resolve_scenario(_spec("w4a16"), enforce_production_admission=False)
    scenario = resolve_scenario(_spec("mxfp4_routed_only"), enforce_production_admission=False)
    compiled = admit_and_compile_step(resolve_step(scenario, DecodeRequest(bs=1, ctx=512)), evaluate=False)
    compiled.physical_plan.validate_executable_abis()
    for _, kernels in compiled.physical_plan.kernels_by_rank:
        operators = {op.occurrence_key[-1]: op for op in kernels}
        for projection in ("q_absorb", "v_expand"):
            operation = operators[f"s0.l0.{projection}"]
            assert operation.abi_binding.abi_verification_basis in {"verified_shipping", "range_inferred_shipping"}
            assert {port.dtype for port in operation.input_ports} == {"bf16"}


@pytest.mark.parametrize(("sku", "quant", "symbol"), [
    (A3, "w8a8", symbols.GroupedMatmulSwigluQuant),
    (A5, "mxfp8", symbols.GroupedMatmulSwigluQuantWeightNzV2),
])
def test_sealed_grouped_fusions_keep_one_kernel_boundary(sku, quant, symbol):
    spec = SimulationSpec(
        model="deepseek-v3.2",
        hardware=HardwareTarget(sku=sku, num_devices=4),
        parallel=ParallelSpec(tp=1, dp=4, ep=4),
        opt=OptimizationSpec(quant=quant, moe_comm_mode="mc2", force_eplb=True),
        expert=ExpertOverrides(layers=4),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    compiled = admit_and_compile_step(resolve_step(scenario, DecodeRequest(bs=16, ctx=256)), evaluate=False)
    compiled.physical_plan.validate_executable_abis()
    for _, kernels in compiled.physical_plan.kernels_by_rank:
        fused, = [op for op in kernels if op.occurrence_key[-1] == "s0.l3.expert_down_quant"]
        assert fused.abi_binding.aclnn_symbol == symbol
        assert fused.abi_binding.abi_verification_basis == "verified_shipping"
        assert "s0.l3.expert_up" in fused.source_logical_ids
        assert "s0.l3.expert_swiglu" in fused.source_logical_ids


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
    from mindie_agent.sim.ir.bindings import DTypeCode, NodeId
    from mindie_agent.sim.ir.domain_types import ResourceKey, SymbolName
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
    from mindie_agent.sim.ir.op_contracts import OpQuantContract
    from mindie_agent.sim.ir.op_domain_contracts import (
        LogicalMatrixGeometry,
        LogicalOpAttributes,
    )
    from mindie_agent.sim.ir.op_execution_contracts import (
        OpAttentionContract,
        OpExecutionContract,
        OpLoweringContract,
    )
    from mindie_agent.sim.ir.op_extended_contracts import MatrixExecutionDeclaration
    from mindie_agent.sim.ir.total_values import Slot
    from mindie_agent.sim.prediction.transforms import (
        activation_quantization_logical,
        insert_representations_logical,
        lower_implementations_logical,
        online_indexer_topk_logical,
    )
    from mindie_agent.sim.schema.runtime_contracts import Software

    # 1. Native SSA activation_quantization_logical (dynamic + static via closed quant_category).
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
    rt = Software(lowering_passes=("activation_quantization", "indexer_online_topk"), enable_torch_compile=True)
    rep_nodes, inserted = insert_representations_logical((prev, branch, res_add, norm, proj, idx_score, idx_topk), rt, "bf16")
    assert inserted
    lowered_nodes = lower_implementations_logical(rep_nodes, rt, "bf16", resource_fusion=False, preactivated=True)
    lowered_by_id = {n.op_id: n for n in lowered_nodes}
    assert "s0.l0.q_a.quantize" in lowered_by_id
    assert lowered_by_id["s0.l0.index_topk"].semantic_kind == "indexer"
