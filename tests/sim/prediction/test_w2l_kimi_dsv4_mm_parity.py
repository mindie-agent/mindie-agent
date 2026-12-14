# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock parity tests for Wave I-2c frontend closures (MiniMax, Qwen3.8, DSV4, grouped int32)."""

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.prediction.frontend import grouped_int32_builders
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.step import StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3, _A5 = "Ascend910_9382", "Ascend950DT_9582"
pytestmark = pytest.mark.tier0


def _compile(model: str, sku: str, options: dict[str, object], *, tokens: int = 1, context: int = 4096, bs: int | tuple[int, ...] = 1):
    case = compose_case(model, sku, options={"admission_mode": _PROBE, **options})
    spine = CanonicalOriginSpine(case)
    inv = spine.resolve_invocation(StepRequest("decode", tokens, context, bs, scope="model", admission_mode=_PROBE))
    compiled = spine.compile_invocation(inv.program, inv)
    compiled.physical_plan.validate_executable_abis()
    receipt = compiled.physical_plan.verify_work_conservation().value
    assert receipt.is_clean, receipt.violations
    ops = {node.op_id: node for _, rank_nodes in inv.logical_graph.nodes_by_rank for node in rank_nodes}
    kernels = {k.occurrence_key[-1]: k for _, rank in compiled.physical_plan.kernels_by_rank for k in rank}
    return inv, ops, kernels


def test_norm_quant_msa_and_fp4_boundaries_preserve_dense_and_gemma4() -> None:
    _, _, mm_k = _compile("minimax-m3.1-flash", _A3, {"layers": 4, "quant": "w8a8", "tp": 2, "dp": 2, "ep": 4, "sp": False, "concurrency": 2}, bs=(1, 1))
    assert mm_k["s0.l1.norm1"].abi_binding.device_kernel_expansion == ("AddRmsNorm",)
    assert mm_k["s0.l1.qkv.quantize"].abi_binding.device_kernel_expansion == ("DynamicQuant",)
    assert mm_k["s0.l1.gate_up.quantize"].abi_binding.device_kernel_expansion == ("AddRmsNormDynamicQuant",)
    _, _, q_k = _compile("qwen3.8-27b", _A5, {"layers": 4, "quant": "w4a4_mxfp4", "tp": 2, "dp": 2, "sp": False, "concurrency": 2}, bs=(1, 1))
    assert q_k["s0.l1.norm2"].abi_binding.device_kernel_expansion == ("AddRmsNorm",)
    assert q_k["s0.l1.gate_up.quantize"].abi_binding.device_kernel_expansion == ("DynamicMxQuant",)
    _, _, g4_k = _compile("gemma-4-26b-a4b", _A5, {"layers": 4, "quant": "mxfp8", "tp": 2, "dp": 2, "sp": False, "concurrency": 2}, bs=(1, 1))
    assert any("RmsNormDynamicMxQuant" in k.abi_binding.device_kernel_expansion for k in g4_k.values())


def test_minimax_a5_mxfp8_megamoe_admits_swigluoai() -> None:
    _, _, kernels = _compile(
        "minimax-m3.1-flash", _A5,
        {"layers": 5, "quant": "mxfp8", "tp": 2, "dp": 2, "ep": 4, "sp": False, "concurrency": 2, "enable_fused_mc2": 2, "installed_providers": ["cann_ops_transformer"]},
        bs=(1, 1),
    )
    exps = [sym for k in kernels.values() for sym in k.abi_binding.device_kernel_expansion]
    assert exps.count("MegaMoe") >= 2 and "GroupedMatmul" not in exps and "MoeDistributeDispatchV3" not in exps


def test_grouped_int32_builders_lowers_bank_grouped_int8_with_int32_dtype() -> None:
    inv, _, _ = _compile("minimax-m3.1", _A3, {"layers": 4, "quant": "w8a8", "tp": 4, "dp": 1, "ep": 4}, tokens=4, context=512)
    l3_nodes = [node for node in inv.logical_graph.nodes_by_rank[0][1] if node.layer_idx == 3]
    lowered = {node.op_id: node for node in grouped_int32_builders._lower_logical(l3_nodes, {}, set())}
    assert lowered["s0.l3.expert_up"].logical_outputs[0].dtype.value == "int32"
    assert lowered["s0.l3.expert_act"].semantic_kind == "dequant_swiglu_quant"
    assert lowered["s0.l3.expert_act"].execution.lowering.native_kind.value.value == "DequantSwigluQuant"
    assert "s0.l3.expert_down.quantize" not in lowered


def test_dsv4_weighted_pool_omits_post_compressor_rotary_and_keeps_a3_index_scatter() -> None:
    _, ops, kernels = _compile("deepseek-v4-flash", _A3, {"layers": 4, "quant": "w8a8", "tp": 4, "dp": 1, "ep": 4}, context=4096)
    assert not ({"s0.l2.compress_rotary", "s0.l2.index_compress_rotary", "s0.l2.index_key_hadamard"} & set(ops))
    assert kernels["s0.l2.index_store"].abi_binding.device_kernel_expansion == ("ScatterNdUpdateSk",)
    assert kernels["s0.l2.index_scale_store"].abi_binding.device_kernel_expansion == ("ScatterNdUpdateSk",)
    _, v41_ops, v41_k = _compile("deepseek-v4.1-flash", _A3, {"layers": 4, "quant": "w8a8", "tp": 4, "dp": 1, "ep": 4}, context=4096)
    assert v41_k["s0.l2.compress_rotary"].abi_binding.device_kernel_expansion == ("InplacePartialRotaryMul",) and "s0.l2.compress_rotary" in v41_ops
