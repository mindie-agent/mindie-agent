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
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.catalog.checkpoint_reader import classify_tensor_categories
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.step import StepRequest

pytestmark = pytest.mark.tier0

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3 = "Ascend910_9362"
_A3_9382 = "Ascend910_9382"
_RC1 = StackReleasePin.ASCEND_V0340RC1.value


def _compile_layer_kernels(
    case_obj: Case, *, layer: int, sequences: int, context: int = 512,
) -> dict[str, tuple[tuple[str, ...], tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]]:
    spine = CanonicalOriginSpine(case_obj)
    req = StepRequest("decode", 1, context, sequences, scope="model", admission_mode=_PROBE)
    inv = spine.resolve_invocation(req)
    plan = spine.compile_physical_plan(inv.program, inv)
    plan.validate_executable_abis()
    prefix = f"s0.l{layer}."
    out: dict[str, tuple[tuple[str, ...], tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]] = {}
    for kernel in plan.kernels_by_rank[0][1]:
        op_id = str(kernel.occurrence_key[-1])
        if op_id.startswith(prefix):
            out[op_id[len(prefix):]] = (
                tuple(kernel.abi_binding.device_kernel_expansion),
                tuple(tuple(t.logical_shape) for t in kernel.inputs),
                tuple(tuple(t.logical_shape) for t in kernel.outputs),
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

    mm31 = compose_case("minimax-m3.1-flash", _A3_9382, options={
        "layers": 4, "tp": 4, "dp": 1, "ep": 4, "pp": 1, "quant": "w8a8_dynamic",
        "sp": True, "enable_flashcomm1": True, "stack_version": _RC1, "admission_mode": _PROBE,
    })
    quant = mm31.model.quant.value
    assert quant.format_for("shared_expert") == "int8"
    assert quant.format_for("shared_expert.gate") == "int8"
    assert quant.format_for("shared_expert.up") == "int8"
    assert quant.format_for("shared_expert.down") == "bf16"
    assert quant.for_category("shared_expert.down").activation_format == "bf16"

    ops = _compile_layer_kernels(mm31, layer=3, sequences=16)
    assert ops["shared.gate_up"][0] == ("QuantBatchMatmulV3",)
    assert ops["shared.swiglu"][0] == ("ClippedSwiglu",)
    assert ops["shared.down"][0] == ("MatMulV2",)
    assert "shared.down.quantize" not in ops


def test_moe_flashcomm1_only_splits_routed_rows_and_keeps_shared_allreduce() -> None:
    q30b = compose_case("qwen3-30b-a3b", _A3_9382, options={
        "layers": 2, "tp": 4, "dp": 1, "ep": 4, "pp": 1, "quant": "w8a8_dynamic",
        "sp": True, "enable_flashcomm1": True, "stack_version": _RC1, "admission_mode": _PROBE,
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

    glm45 = compose_case("glm-4.5", _A3, options={
        "layers": 4, "tp": 2, "dp": 4, "ep": 8, "pp": 1, "quant": "bf16",
        "sp": True, "enable_flashcomm1": True, "stack_version": _RC1, "admission_mode": _PROBE,
    })
    glm_ops = _compile_layer_kernels(glm45, layer=3, sequences=16)
    assert glm_ops["router"][1][0] == (16, 5120) and glm_ops["router"][2][0] == (16, 160)
    assert glm_ops["moe_gating_topk"][1][0] == (8, 160)
    assert glm_ops["dispatch"][1][0] == (8, 5120) and glm_ops["dispatch"][2][0] == (512, 5120)
    assert glm_ops["shared.tp"][0] == ("hcom_allReduce_",)
    assert "shared.sp_gather" not in glm_ops and "shared.sp_scatter" not in glm_ops
    assert glm_ops["moe_sp_gather"][0] == ("hcom_allGather_",)
    assert glm_ops["join"][1][:2] == ((16, 5120), (16, 5120))
