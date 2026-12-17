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
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.spec.overrides import UNSET
from mindie_agent.sim.spec.requests import DecodeRequest, PrefillRequest
from mindie_agent.sim.spec.types import (
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    SimulationSpec,
)

_A3, _A5 = "Ascend910_9382", "Ascend950DT_9582"
pytestmark = pytest.mark.tier0


def _compile(
    model: str,
    sku: str,
    options: dict[str, object],
    *,
    phase: str = "decode",
    tokens: int = 4,
    bs: int | tuple[int, ...] = 1,
) -> tuple[dict[str, LogicalOpNode], dict[str, PhysicalKernelOp]]:
    tp, dp, ep = options.get("tp", 1), options.get("dp", 1), options.get("ep", 1)
    assert isinstance(tp, int) and isinstance(dp, int) and isinstance(ep, int)
    sp = options.get("sp")
    layers = options.get("layers")
    quant = options.get("quant")
    spec = SimulationSpec(
        model=model,
        hardware=HardwareTarget(sku=sku, num_devices=max(tp * dp, ep, 1)),
        parallel=ParallelSpec(tp=tp, dp=dp, ep=ep, sp=sp if isinstance(sp, bool) else UNSET),
        opt=OptimizationSpec(quant=quant if isinstance(quant, str) else UNSET),
        expert=ExpertOverrides(layers=layers if isinstance(layers, int) else UNSET),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    batch = sum(bs) if isinstance(bs, tuple) else max(bs, tokens)
    req = PrefillRequest(bs=1, prompt_len=tokens) if phase == "prefill" else DecodeRequest(bs=batch, ctx=512)
    step = resolve_step(scenario, req)
    compiled = compile_logical_step(step)
    compiled.physical_plan.validate_executable_abis()
    receipt = compiled.physical_plan.verify_work_conservation().value
    assert receipt.is_clean, receipt.violations
    ops = {op.op_id: op for op in compiled.verified_program.graph.nodes_by_rank[0][1]}
    kernels = {k.occurrence_key[-1]: k for k in compiled.physical_plan.kernels_by_rank[0][1]}
    return ops, kernels


def test_a3_swigluoai_moe_emits_grouped_int32_and_dequant_swiglu_quant() -> None:
    for model, opts, bs, tokens in (
        ("minimax-m3.1", {"layers": 4, "quant": "w8a8", "tp": 4, "dp": 1, "ep": 4}, 1, 4),
        ("minimax-m3.1", {"layers": 4, "quant": "w8a8", "tp": 2, "dp": 1, "ep": 2}, 1, 1),
        ("minimax-m3.1-flash", {"layers": 4, "quant": "w8a8", "tp": 2, "dp": 2, "ep": 4, "sp": False}, (1, 1), 1),
    ):
        ops, kernels = _compile(model, _A3, opts, bs=bs, tokens=tokens)
        assert ops["s0.l3.expert_up"].logical_outputs[0].dtype == DTypeCode.INT32
        assert kernels["s0.l3.expert_up"].abi_binding.device_kernel_expansion == ("GroupedMatmul",)
        assert kernels["s0.l3.expert_swiglu"].abi_binding.abi_id == "aclnnDequantSwigluQuant"
        assert kernels["s0.l3.expert_swiglu"].abi_binding.device_kernel_expansion == ("DequantSwigluQuant",)
    # Plain silu MoE models keep GroupedMatmulSwigluQuant without int32 override.
    _, glm_kernels = _compile("glm-5.2", _A3, {"layers": 4, "quant": "w8a8", "tp": 2, "dp": 2, "ep": 4})
    assert glm_kernels["s0.l3.expert_down_quant"].abi_binding.device_kernel_expansion == ("GroupedMatmulSwigluQuant",)


def test_a3_non_residual_int8_norm_quant_fuses_latent_and_v4_q_norm_only() -> None:
    _, kimi_k = _compile("kimi-k3", _A3, {"layers": 4, "quant": "w8a8", "tp": 4, "dp": 1, "ep": 4})
    kimi_rnq = [oid for oid, k in kimi_k.items() if k.abi_binding.device_kernel_expansion == ("RmsNormDynamicQuant",)]
    assert kimi_rnq == [kimi_k[f"s0.l{i}.latent_up"].input_ports[0].producer_op_id for i in (1, 2, 3)]

    # Static per-tensor W8A8 has no dynamic scale output. The dynamic
    # fusion pass must preserve its separate AscendQuantV2 boundary.
    options = {"layers": 4, "tp": 2, "dp": 2, "ep": 4}
    static, kernels = _compile("deepseek-v4-flash", _A3, {**options, "quant": "w8a8"})
    for layer in range(4):
        qb = kernels[f"s0.l{layer}.q_b"]
        quantizer = kernels[qb.input_ports[0].producer_op_id]
        assert quantizer.abi_binding.device_kernel_expansion == ("AscendQuantV2",)
        assert static[quantizer.occurrence_key[-1]].quant.activation_quant_mode.value == "static_per_tensor"
        assert [p.dtype for p in quantizer.output_ports] == [DTypeCode.INT8]
        assert quantizer.data_deps == (f"s0.l{layer}.q_norm",)
    assert not any(k.abi_binding.device_kernel_expansion == ("RmsNormDynamicQuant",) for k in kernels.values())

    # With dynamic per-token quantization, preserve both outputs of the
    # shared Q-B/indexer producer. Single-consumer projections can fuse.
    _, dynamic = _compile("deepseek-v4-flash", _A3, {**options, "quant": "w8a8_dynamic"})
    fused = {oid for oid, k in dynamic.items() if k.abi_binding.device_kernel_expansion == ("RmsNormDynamicQuant",)}
    assert fused == {dynamic[f"s0.l{i}.q_b"].input_ports[0].producer_op_id for i in (0, 1, 3)}
    for layer in range(4):
        payload, scales, _ = dynamic[f"s0.l{layer}.q_b"].input_ports
        assert payload.dtype == DTypeCode.INT8 and payload.logical_shape == (4, 1024)
        assert scales.dtype == DTypeCode.FP32 and scales.logical_shape == (4,)
        assert payload.producer_op_id == scales.producer_op_id
        if layer == 2:
            assert dynamic["s0.l2.index_q"].input_ports[:2] == (payload, scales)
            quantizer = dynamic[payload.producer_op_id]
            assert quantizer.abi_binding.device_kernel_expansion == ("DynamicQuant",)
            assert quantizer.data_deps == ("s0.l2.q_norm",)
        else:
            assert payload.producer_op_id in fused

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
