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
    (A3, "w8a8", 2, 2, "int8", symbols.QuantMatmulV5),
    (A5, "mxfp8", 4, 1, "fp8_e4m3", symbols.QuantMatmulV5),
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
            qkv = by_id[prefix + "qkv_a_proj"]
            index = by_id[prefix + "k_weights_proj"]
            assert isinstance(qkv.spec, MatrixKernelSpec)
            assert isinstance(index.spec, MatrixKernelSpec)
            assert (qkv.spec.k, qkv.spec.n) == (7168, 2112)
            assert (index.spec.k, index.spec.n) == (7168, 192)
            assert (qkv.spec.dtype_a, qkv.spec.dtype_b, qkv.spec.output_dtype) == (
                qkv_dtype, qkv_dtype, "bf16",
            )
            assert (index.spec.dtype_a, index.spec.dtype_b, index.spec.output_dtype) == ("bf16",) * 3
            assert qkv.abi_binding.aclnn_symbol == qkv_symbol
            assert index.abi_binding.aclnn_symbol == symbols.Matmul
            assert all(prefix + part not in by_id for part in ("q_a", "kv_a", "index_k", "index_weights"))
            for consumer, slice_owner, producer, width in (
                ("kv_norm", "kv_norm", "qkv_a_proj", layer.kv_lora_rank),
                ("index_norm", "index_norm", "k_weights_proj", layer.index_dim),
                ("index_weights_fp16", "index_weights", "k_weights_proj", layer.index_heads),
            ):
                slice_id = f"{prefix}{slice_owner}.affine.before.output.0"
                slice_op = by_id[slice_id]
                assert slice_op.abi_binding.device_kernel_expansion == ("Slice",)
                assert any(port.producer_op_id == prefix + producer for port in slice_op.input_ports)
                operand, = (
                    port for port in by_id[prefix + consumer].input_ports
                    if port.producer_op_id == slice_id
                )
                assert operand.logical_shape[-1] == width


@pytest.mark.parametrize("sp", [False, True])
def test_dense_tp_collectives_respect_explicit_sp(sp: bool) -> None:
    case = api.compose_case("qwen3.6-27b", A3, options={
        "admission_mode": _PROBE,
        "layers": 4, "quant": "w8a8", "dp": 1, "tp": 4, "ep": 1, "pp": 1,
        "sp": sp, "enable_flashcomm1": True, "graph_capture_mode": "piecewise",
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
