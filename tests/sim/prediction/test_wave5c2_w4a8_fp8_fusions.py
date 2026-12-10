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
    (A3, "deepseek-v3.2", "w4a8", None, symbols.QuantLightningIndexerV2, "fp16"),
    (A3, "deepseek-v3.2", "w8a8", None, symbols.QuantLightningIndexerV2, "fp16"),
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
        assert attention.abi_binding.aclnn_symbol == symbols.SparseFlashAttention
        assert attention.abi_binding.abi_verification_basis == "verified_shipping"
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
