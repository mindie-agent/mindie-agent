# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify fused sparse MLA projections and explicit dense TP collective selection."""

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import api
from mindie_agent.sim.ir.leaf_specs import MatrixKernelSpec
from mindie_agent.sim.schema.step import OriginStepEvaluation, StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier1

A3 = "Ascend910_9362"
A5 = "Ascend950DT_9582"


@pytest.mark.parametrize(("sku", "quant", "tp", "dp", "qkv_dtype", "qkv_symbol"), [
    (A3, "w4a8", 2, 2, "bf16", symbols.Matmul),
    (A3, "w8a8", 2, 2, "int8", "aclnnMlaPreprocess"),
    (A5, "mxfp8", 4, 1, "fp8_e4m3", "aclnnMlaPrologV4WeightNz"),
])
def test_sparse_mla_projections(
    sku: str, quant: str, tp: int, dp: int, qkv_dtype: str, qkv_symbol: str,
) -> None:
    case = api.compose_case("deepseek-v3.2", sku, options={
        "admission_mode": _PROBE,
        "layers": 4, "quant": quant, "tp": tp, "dp": dp, "ep": tp * dp, "sp": False,
        "graph_capture_mode": "decode_only_graph_capture",
    })
    result = api.evaluate_step(case, StepRequest("decode", 1, 512, (2,) * dp, scope="model", admission_mode=_PROBE))
    assert isinstance(result, OriginStepEvaluation)
    result.physical_plan.validate_executable_abis()
    for _, kernels in result.physical_plan.kernels_by_rank:
        by_id = {op.occurrence_key[-1]: op for op in kernels}
        for layer in case.model.layer_plans:
            prefix = f"s0.l{layer.index}."
            index = by_id[prefix + "k_weights_proj"]
            assert isinstance(index.spec, MatrixKernelSpec)
            assert (index.spec.k, index.spec.n) == (7168, 192)
            assert (index.spec.dtype_a, index.spec.dtype_b, index.spec.output_dtype) == ("bf16",) * 3
            assert index.abi_binding.aclnn_symbol == symbols.Matmul
            assert all(prefix + part not in by_id for part in ("q_a", "kv_a", "index_k", "index_weights"))
            if quant == "w4a8":
                qkv = by_id[prefix + "qkv_a_proj"]
                assert isinstance(qkv.spec, MatrixKernelSpec)
                assert (qkv.spec.k, qkv.spec.n) == (7168, 2112)
                assert (qkv.spec.dtype_a, qkv.spec.dtype_b, qkv.spec.output_dtype) == (
                    qkv_dtype, qkv_dtype, "bf16",
                )
                assert qkv.abi_binding.aclnn_symbol == qkv_symbol
                kv_slice = by_id[f"{prefix}kv_norm.affine.before.output.0"]
                assert kv_slice.abi_binding.device_kernel_expansion == ("Slice",)
                assert any(port.producer_op_id == prefix + "qkv_a_proj" for port in kv_slice.input_ports)
                operand, = (
                    port for port in by_id[prefix + "kv_norm"].input_ports
                    if port.producer_op_id == kv_slice.occurrence_key[-1]
                )
                assert operand.logical_shape[-1] == layer.kv_lora_rank
            else:
                prolog = by_id[prefix + "mla_prolog.native"]
                assert prolog.abi_binding.aclnn_symbol == qkv_symbol
            idx_slice = by_id[f"{prefix}index_norm.affine.before.output.0"]
            assert idx_slice.abi_binding.device_kernel_expansion == ("Slice",)
            assert any(port.producer_op_id == prefix + "k_weights_proj" for port in idx_slice.input_ports)
            idx_cast = by_id[f"{prefix}index_norm.affine.before.output.1"]
            assert idx_cast.abi_binding.device_kernel_expansion == ("Cast",)
            assert any(port.producer_op_id == idx_slice.occurrence_key[-1] for port in idx_cast.input_ports)
            idx_operand, = (
                port for port in by_id[prefix + "index_norm"].input_ports
                if port.producer_op_id == idx_cast.occurrence_key[-1]
            )
            assert idx_operand.logical_shape[-1] == layer.index_dim


@pytest.mark.parametrize("sp", [False, True])
def test_dense_tp_collectives_respect_explicit_sp(sp: bool) -> None:
    case = api.compose_case("qwen3.6-27b", A3, options={
        "admission_mode": _PROBE,
        "layers": 4, "quant": "w8a8", "dp": 1, "tp": 4, "ep": 1, "pp": 1,
        "sp": sp, "enable_flashcomm1": sp, "graph_capture_mode": "piecewise",
    })
    assert ("sequence_parallel" in case.runtime.kernels) is sp
    result = api.evaluate_step(case, StepRequest("decode", 1, 512, 1, scope="model", admission_mode=_PROBE))
    assert isinstance(result, OriginStepEvaluation)
    for _, kernels in result.physical_plan.kernels_by_rank:
        collectives = {
            op.abi_binding.aclnn_symbol
            for op in kernels if op.occurrence_key[-1].startswith("s0.l0.")
        }
        if sp:
            assert {"HcclAllGather", "HcclReduceScatter"} <= collectives
        else:
            assert "HcclAllreduce" in collectives
            assert collectives.isdisjoint({"HcclAllGather", "HcclReduceScatter"})
    if not sp:
        # Dense GDN with explicit FlashComm1 structurally enables SP even when sp=False (72f3d800).
        fc1_case = api.compose_case("qwen3.6-27b", A3, options={
            "admission_mode": _PROBE,
            "layers": 4, "quant": "w8a8", "dp": 1, "tp": 4, "ep": 1, "pp": 1,
            "sp": False, "enable_flashcomm1": True, "graph_capture_mode": "piecewise",
        })
        assert "sequence_parallel" in fc1_case.runtime.kernels
