# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Zero-mock tests for MLA sibling ordering, C8KV rotary split, and QSA row stores."""
from __future__ import annotations

from collections import Counter

from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.public.api_support import compile_origin_step
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.public.values import DeclarationValue
from mindie_agent.sim.schema.step import StepRequest


def _eval_plan(
    model: str, sku: str, options: dict[str, DeclarationValue], *, sequences: int = 4,
) -> PhysicalKernelPlan:
    mode = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
    case = compose_case(model, sku, options={**options, "admission_mode": mode})
    request = StepRequest(
        phase="decode", tokens=1, sequences=sequences, context=4096, scope="model", admission_mode=mode,
    )
    _, _, _, plan = compile_origin_step(case, request)
    plan.validate_executable_abis()
    return plan


def test_mla_sibling_order_and_c8kv_rotary_split() -> None:
    dsv41 = _eval_plan("deepseek-v4.1-flash", "Ascend950DT_9582", {"tp": 1, "dp": 4, "ep": 4, "layers": 4, "quant": "w8a8_dynamic", "stack_version": "v0.34.0rc1@f76408ca"}, sequences=8)
    ops41 = [k.occurrence_key[3] for k in dsv41.kernels_by_rank[0][1]]
    assert ops41.index("s0.l0.kv_norm") < ops41.index("s0.l0.q_norm")
    assert ops41.index("s0.l0.kv_rotary") < ops41.index("s0.l0.q_rotary")

    dsv32 = _eval_plan("deepseek-v3.2", "Ascend910_9382", {"tp": 4, "dp": 1, "ep": 4, "layers": 4, "quant": "w8a8_dynamic", "stack_version": "nightly-main@a28bbccfd"})
    ops32 = [k.occurrence_key[3] for k in dsv32.kernels_by_rank[0][1]]
    assert ops32.index("s0.l0.index_norm.affine.before.output.0") < ops32.index("s0.l0.index_weights.affine.before.output.0")

    glm52 = _eval_plan("glm-5.2", "Ascend910_9362", {"tp": 4, "dp": 1, "ep": 4, "layers": 4, "quant": "w8a8c8", "kv_cache_dtype": "int8", "indexer_kv_dtype": "int8", "stack_version": "nightly-main@a28bbccfd"})
    ropes = [k for k in glm52.kernels_by_rank[0][1] if k.occurrence_key[3].startswith("s0.l0.") and "InterleaveRope" in k.abi_binding.device_kernel_expansion]
    assert [k.occurrence_key[3] for k in ropes] == ["s0.l0.q_rotary", "s0.l0.rotary"]
    assert [tuple(k.input_ports[0].logical_shape) for k in ropes] == [(4, 16, 1, 64), (4, 1, 1, 64)]
    assert [tuple(k.output_ports[0].logical_shape) for k in ropes] == [(4, 16, 1, 64), (4, 1, 1, 64)]


def test_qsa_four_plane_row_stores_capability_gated() -> None:
    rc1 = _eval_plan("qwen3.8-flash-next", "Ascend910_9362", {"tp": 4, "dp": 1, "ep": 4, "layers": 4, "quant": "bf16", "stack_version": "v0.34.0rc1@f76408ca"})
    trkc = _eval_plan("qwen4-35b-a3b", "Ascend910_9362", {"tp": 4, "dp": 1, "ep": 4, "layers": 4, "quant": "bf16", "stack_version": "qwen4-35b-a3b@cd01a021"})
    assert Counter(s for k in rc1.kernels_by_rank[0][1] for s in k.abi_binding.device_kernel_expansion)["_store_qsa_rows_kernel"] == 4
    assert Counter(s for k in trkc.kernels_by_rank[0][1] for s in k.abi_binding.device_kernel_expansion)["_store_qsa_rows_kernel"] == 2
