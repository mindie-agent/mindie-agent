# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock Wave I-4g parity tests for mixed shared_expert precision and moe_flashcomm1_only SP."""
from __future__ import annotations

import pytest
from mindie_agent.contracts.stage_e_admission import StackReleasePin
from mindie_agent.sim.catalog.checkpoint_reader import classify_tensor_categories
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.resolve import ResolvedScenario, resolve_scenario, resolve_step
from mindie_agent.sim.resolve.runtime_bridge import bridge_scenario_to_contracts
from mindie_agent.sim.spec.overrides import UNSET
from mindie_agent.sim.spec.requests import DecodeRequest
from mindie_agent.sim.spec.types import (
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    RuntimeEnv,
    SimulationSpec,
)

pytestmark = pytest.mark.tier0

_A3 = "Ascend910_9362"
_A3_9382 = "Ascend910_9382"
_RC1 = StackReleasePin.ASCEND_V0340RC1.value


def _resolve(model: str, sku: str, options: dict[str, object]) -> ResolvedScenario:
    tp = int(options.get("tp", 1)) if isinstance(options.get("tp"), int) else 1
    dp = int(options.get("dp", 1)) if isinstance(options.get("dp"), int) else 1
    ep = int(options.get("ep", 1)) if isinstance(options.get("ep"), int) else 1
    pp = int(options.get("pp", 1)) if isinstance(options.get("pp"), int) else 1
    sp = options.get("sp")
    flashcomm1 = options.get("enable_flashcomm1")
    layers = options.get("layers")
    quant = options.get("quant")
    stack_pin = options.get("stack_version")
    spec = SimulationSpec(
        model=model,
        hardware=HardwareTarget(sku=sku, num_devices=max(tp * dp * pp, ep * pp, 1)),
        parallel=ParallelSpec(tp=tp, dp=dp, ep=ep, pp=pp, sp=sp if isinstance(sp, bool) else UNSET),
        env=RuntimeEnv(stack="vllm-ascend", stack_pin=stack_pin if isinstance(stack_pin, str) else UNSET),
        opt=OptimizationSpec(
            quant=quant if isinstance(quant, str) else UNSET,
            flashcomm1=flashcomm1 if isinstance(flashcomm1, bool) else UNSET,
        ),
        expert=ExpertOverrides(layers=layers if isinstance(layers, int) else UNSET),
        admission_tier="structural_probe",
    )
    return resolve_scenario(spec, enforce_production_admission=False)


def _compile_layer_kernels(
    scenario: ResolvedScenario, *, layer: int, sequences: int, context: int = 512,
) -> dict[str, tuple[tuple[str, ...], tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]]:
    step = resolve_step(scenario, DecodeRequest(bs=sequences, ctx=context))
    compiled = compile_logical_step(step)
    plan = compiled.physical_plan
    plan.validate_executable_abis()
    prefix = f"s0.l{layer}."
    out: dict[str, tuple[tuple[str, ...], tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]] = {}
    for kernel in plan.kernels_by_rank[0][1]:
        op_id = str(kernel.occurrence_key[-1])
        if op_id.startswith(prefix):
            out[op_id[len(prefix):]] = (
                tuple(kernel.abi_binding.device_kernel_expansion),
                tuple(tuple(t.logical_shape) for t in kernel.inputs),
                tuple(tuple(t.logical_shape) for t in kernel.outputs),
                tuple(tuple(t.physical_shape) for t in kernel.outputs),
            )
    return out


def test_shared_expert_subcategories_classify_and_preserve_minimax_m31_float_down() -> None:
    assert classify_tensor_categories(
        "language_model.model.layers.3.block_sparse_moe.shared_experts.down_proj.weight",
        has_mla=False, has_kda=False,
    ) == ("shared_expert.down",)
    assert classify_tensor_categories(
        "language_model.model.layers.3.block_sparse_moe.shared_experts.gate_proj.weight",
        has_mla=False, has_kda=False,
    ) == ("shared_expert.gate",)
    assert classify_tensor_categories(
        "language_model.model.layers.3.block_sparse_moe.shared_experts.up_proj.weight",
        has_mla=False, has_kda=False,
    ) == ("shared_expert.up",)

    mm31 = _resolve("minimax-m3.1-flash", _A3_9382, {
        "layers": 4, "tp": 4, "dp": 1, "ep": 4, "pp": 1, "quant": "w8a8_dynamic",
        "sp": True, "enable_flashcomm1": True, "stack_version": _RC1,
    })
    quant = bridge_scenario_to_contracts(mm31)[0].model.quant.value
    assert quant.format_for("shared_expert") == "int8"
    assert quant.format_for("shared_expert.gate") == "int8"
    assert quant.format_for("shared_expert.up") == "int8"
    assert quant.format_for("shared_expert.down") == "bf16"
    assert quant.for_category("shared_expert.down").activation_format == "bf16"

    ops = _compile_layer_kernels(mm31, layer=3, sequences=16)
    assert ops["shared.gate_up"][0] == ("QuantBatchMatmulV3",)
    assert ops["shared.swiglu"][0] == ("ClippedSwiglu",)
    assert ops["shared.down"][0] == ("MatMulV2",)
    assert "shared.down.quantize" not in ops and "shared.down_quant" not in ops


def test_moe_flashcomm1_only_splits_routed_rows_and_keeps_shared_allreduce() -> None:
    q30b = _resolve("qwen3-30b-a3b", _A3_9382, {
        "layers": 2, "tp": 4, "dp": 1, "ep": 4, "pp": 1, "quant": "w8a8_dynamic",
        "sp": True, "enable_flashcomm1": True, "stack_version": _RC1,
    })
    q30b_16 = _compile_layer_kernels(q30b, layer=1, sequences=16)
    assert q30b_16["router"][1][0] == (4, 2048) and q30b_16["router"][2][0] == (4, 128)
    assert q30b_16["moe_gating_topk"][1][0] == (4, 128)
    assert q30b_16["moe_sp_gather"][0] == ("hcom_allGather_",)
    assert q30b_16["moe_sp_gather"][1][0] == (4, 2048) and q30b_16["moe_sp_gather"][2][0] == (16, 2048)

    q30b_1 = _compile_layer_kernels(q30b, layer=1, sequences=1)
    assert q30b_1["moe_sp_shard"][0] == ("MemSet", "PadV3")
    assert q30b_1["moe_sp_gather"][0] == ("hcom_allGather_",)
    assert q30b_1["moe_sp_gather"][2][0] == (4, 2048)

    glm45 = _resolve("glm-4.5", _A3, {
        "layers": 4, "tp": 2, "dp": 4, "ep": 8, "pp": 1, "quant": "bf16",
        "sp": True, "enable_flashcomm1": True, "stack_version": _RC1,
    })
    glm_ops = _compile_layer_kernels(glm45, layer=3, sequences=16)
    assert glm_ops["router"][1][0] == (16, 5120) and glm_ops["router"][2][0] == (16, 160)
    assert glm_ops["moe_gating_topk"][1][0] == (8, 160)
    assert glm_ops["dispatch"][1][0] == (8, 5120) and glm_ops["dispatch"][3][0] == (512, 5120)
    assert glm_ops["shared.allreduce"][0] == ("hcom_allReduce_",)
    assert "shared.sp_gather" not in glm_ops and "shared.sp_scatter" not in glm_ops
    assert glm_ops["moe_sp_gather"][0] == ("hcom_allGather_",)
    assert glm_ops["join"][1][:2] == ((16, 5120), (16, 5120))
