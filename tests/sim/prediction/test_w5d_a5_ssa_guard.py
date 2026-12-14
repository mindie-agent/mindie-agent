# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave I-5d regressions: A3 vs A5 ssa_vector launch ports and grouped dequant_swiglu_quant gate."""

from __future__ import annotations

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.physical_plan import _kernel_work_budget
from mindie_agent.sim.ir.subgraph_conservation import PrecisionTransition
from mindie_agent.sim.public.api_support import compile_origin_step
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.step import StepRequest

pytestmark = pytest.mark.tier0
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


def test_a3_kimi_ssa_mul_preserves_2d_while_a5_glm_flattens() -> None:
    a3_case = compose_case("kimi-k3.1", "Ascend910_9382", options={"admission_mode": _PROBE, "quant": "bf16", "layers": 4, "tp": 4, "ep": 4})
    _, _, _, a3_plan = compile_origin_step(a3_case, StepRequest("decode", admission_mode=_PROBE, tokens=1, sequences=4, context=64, scope="model"))
    a3_muls = [op for _, ops in a3_plan.kernels_by_rank for op in ops if op.abi_binding.implementation_id == "ssa_vector" and op.abi_binding.aclnn_symbol in {"aclnnMul", "aclnnMuls"}]
    assert a3_muls
    for op in a3_muls:
        lp_in, lp_out = op.abi_binding.project_launch_ports(op.input_ports, op.output_ports)
        assert lp_in[0].physical_shape == op.input_ports[0].physical_shape and len(lp_in[0].physical_shape) == 2
        assert lp_out[0].physical_shape == op.output_ports[0].physical_shape

    a5_case = compose_case("glm-5.3-flash", "Ascend950DT_9582", options={"admission_mode": _PROBE, "quant": "w8a8", "layers": 1})
    _, _, _, a5_plan = compile_origin_step(a5_case, StepRequest("decode", admission_mode=_PROBE, tokens=1, sequences=4, context=64, scope="body"))
    a5_ops = [op for _, ops in a5_plan.kernels_by_rank for op in ops if op.abi_binding.implementation_id == "ssa_vector" and op.abi_binding.aclnn_symbol in {"aclnnMul", "aclnnAdds"}]
    assert a5_ops
    for op in a5_ops:
        lp_in, _ = op.abi_binding.project_launch_ports(op.input_ports, op.output_ports)
        assert lp_in[0].physical_shape == (op.input_ports[0].physical_shape[0] * op.input_ports[0].physical_shape[1],)


def test_grouped_dequant_swiglu_quant_uses_group_rows_and_int32_transition() -> None:
    case = compose_case("minimax-m3.1", "Ascend910_9382", options={"admission_mode": _PROBE, "quant": "w8a8", "layers": 4, "tp": 4, "dp": 1, "ep": 4})
    _, _, _, plan = compile_origin_step(case, StepRequest("decode", admission_mode=_PROBE, tokens=4, sequences=1, context=512, scope="model"))
    assert plan.verify_work_conservation().value.is_clean
    act = next(k for _, ops in plan.kernels_by_rank for k in ops if k.occurrence_key[-1] == "s0.l3.expert_act")
    assert act.spec.grouped.present and act.spec.grouped.value.group_rows
    budget = _kernel_work_budget(act)
    assert budget.work[("vector_sfu", "fp32")] == act.spec.m * act.spec.n
    assert PrecisionTransition(DTypeCode.INT32, DTypeCode.INT8) in budget.transitions
