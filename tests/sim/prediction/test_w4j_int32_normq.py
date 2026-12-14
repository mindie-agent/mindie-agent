# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock parity tests for Wave I-4c A3 grouped int32 DequantSwigluQuant and RmsNormDynamicQuant."""

from __future__ import annotations

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.step import StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3, _A5 = "Ascend910_9382", "Ascend950DT_9582"
pytestmark = pytest.mark.tier0


def _compile(model: str, sku: str, options: dict[str, object], *, phase: str = "decode", tokens: int = 4, bs: int | tuple[int, ...] = 1):
    case = compose_case(model, sku, options={"admission_mode": _PROBE, **options})
    spine = CanonicalOriginSpine(case)
    inv = spine.resolve_invocation(StepRequest(phase, tokens, 512, bs, scope="model", admission_mode=_PROBE))
    compiled = spine.compile_invocation(inv.program, inv)
    compiled.physical_plan.validate_executable_abis()
    receipt = compiled.physical_plan.verify_work_conservation().value
    assert receipt.is_clean, receipt.violations
    ops = {op.op_id: op for op in compiled.logical_nodes[0][1]}
    kernels = {k.occurrence_key[-1]: k for k in compiled.physical_plan.kernels_by_rank[0][1]}
    return ops, kernels


def test_a3_swigluoai_moe_emits_grouped_int32_and_dequant_swiglu_quant() -> None:
    for model, opts, bs, tokens in (
        ("minimax-m3.1", {"layers": 4, "quant": "w8a8", "tp": 4, "dp": 1, "ep": 4}, 1, 4),
        ("minimax-m3.1", {"layers": 4, "quant": "w8a8", "tp": 2, "dp": 1, "ep": 2}, 1, 1),
        ("minimax-m3.1-flash", {"layers": 4, "quant": "w8a8", "tp": 2, "dp": 2, "ep": 4, "sp": False, "concurrency": 2}, (1, 1), 1),
    ):
        ops, kernels = _compile(model, _A3, opts, bs=bs, tokens=tokens)
        assert ops["s0.l3.expert_up"].logical_outputs[0].dtype == DTypeCode.INT32
        assert kernels["s0.l3.expert_up"].abi_binding.device_kernel_expansion == ("GroupedMatmul",)
        assert kernels["s0.l3.expert_act"].abi_binding.abi_id == "aclnnDequantSwigluQuant"
        assert kernels["s0.l3.expert_act"].abi_binding.device_kernel_expansion == ("DequantSwigluQuant",)
    # Plain silu MoE models keep GroupedMatmulSwigluQuant without int32 override.
    _, glm_kernels = _compile("glm-5.2", _A3, {"layers": 4, "quant": "w8a8", "tp": 2, "dp": 2, "ep": 4})
    assert glm_kernels["s0.l3.expert_down.quantize"].abi_binding.device_kernel_expansion == ("GroupedMatmulSwigluQuant",)


def test_a3_non_residual_int8_norm_quant_fuses_latent_and_v4_q_norm_only() -> None:
    _, kimi_k = _compile("kimi-k3", _A3, {"layers": 4, "quant": "w8a8", "tp": 4, "dp": 1, "ep": 4})
    kimi_rnq = [oid for oid, k in kimi_k.items() if k.abi_binding.device_kernel_expansion == ("RmsNormDynamicQuant",)]
    assert kimi_rnq == ["s0.l1.latent_up.quantize", "s0.l2.latent_up.quantize", "s0.l3.latent_up.quantize"]

    _, dsv4_k = _compile("deepseek-v4-flash", _A3, {"layers": 4, "quant": "w8a8", "tp": 2, "dp": 2, "ep": 4})
    dsv4_rnq = [oid for oid, k in dsv4_k.items() if k.abi_binding.device_kernel_expansion == ("RmsNormDynamicQuant",)]
    assert dsv4_rnq == [f"s0.l{i}.q_b.quantize" for i in range(4)]

    # Opaque dsa_v41_forward, layer-0 input norm, and A5 MXFP stay unfused.
    for model, sku, opts in (
        ("deepseek-v4.1-flash", _A3, {"layers": 4, "quant": "w8a8", "tp": 2, "dp": 2, "ep": 4}),
        ("qwen3-32b", _A3, {"layers": 4, "quant": "w8a8", "tp": 4, "dp": 1}),
        ("deepseek-v4-flash", _A5, {"layers": 4, "quant": "mxfp8", "tp": 2, "dp": 2, "ep": 4}),
    ):
        _, kernels = _compile(model, sku, opts)
        assert not any(
            k.abi_binding.device_kernel_expansion in {("RmsNormDynamicQuant",), ("RmsNormDynamicMxQuant",)}
            for k in kernels.values()
        ), (model, sku)
