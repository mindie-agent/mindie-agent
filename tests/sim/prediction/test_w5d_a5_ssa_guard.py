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
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan, _kernel_work_budget
from mindie_agent.sim.ir.subgraph_conservation import PrecisionTransition
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.spec.requests import DecodeRequest
from mindie_agent.sim.spec.types import (
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    SimulationSpec,
)

pytestmark = pytest.mark.tier0


def _compile_plan(spec: SimulationSpec, *, bs: int, ctx: int) -> PhysicalKernelPlan:
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    compiled = compile_logical_step(resolve_step(scenario, DecodeRequest(bs=bs, ctx=ctx)))
    compiled.physical_plan.validate_executable_abis()
    return compiled.physical_plan


def test_a3_kimi_ssa_mul_preserves_2d_while_a5_glm_flattens() -> None:
    a3_plan = _compile_plan(
        SimulationSpec(
            model="kimi-k3.1",
            hardware=HardwareTarget(sku="Ascend910_9382", num_devices=4),
            parallel=ParallelSpec(tp=4, ep=4),
            opt=OptimizationSpec(quant="bf16"),
            expert=ExpertOverrides(layers=4),
            admission_tier="structural_probe",
        ),
        bs=4,
        ctx=64,
    )
    a3_muls = [
        op for _, ops in a3_plan.kernels_by_rank for op in ops
        if op.abi_binding.implementation_id == "ssa_vector" and op.abi_binding.aclnn_symbol in {"aclnnMul", "aclnnMuls"}
    ]
    assert a3_muls
    for op in a3_muls:
        lp_in, lp_out = op.abi_binding.project_launch_ports(op.input_ports, op.output_ports)
        assert lp_in[0].physical_shape == op.input_ports[0].physical_shape and len(lp_in[0].physical_shape) == 2
        assert lp_out[0].physical_shape == op.output_ports[0].physical_shape

    a5_plan = _compile_plan(
        SimulationSpec(
            model="glm-5.3-flash",
            hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=1),
            opt=OptimizationSpec(quant="w8a8"),
            expert=ExpertOverrides(layers=1),
            admission_tier="structural_probe",
        ),
        bs=4,
        ctx=64,
    )
    a5_ops = [
        op for _, ops in a5_plan.kernels_by_rank for op in ops
        if op.abi_binding.implementation_id == "ssa_vector" and op.abi_binding.aclnn_symbol in {"aclnnMul", "aclnnAdds"}
    ]
    assert a5_ops
    for op in a5_ops:
        lp_in, _ = op.abi_binding.project_launch_ports(op.input_ports, op.output_ports)
        assert lp_in[0].physical_shape == (op.input_ports[0].physical_shape[0] * op.input_ports[0].physical_shape[1],)


def test_grouped_dequant_swiglu_quant_uses_group_rows_and_int32_transition() -> None:
    plan = _compile_plan(
        SimulationSpec(
            model="minimax-m3.1",
            hardware=HardwareTarget(sku="Ascend910_9382", num_devices=4),
            parallel=ParallelSpec(tp=4, dp=1, ep=4),
            opt=OptimizationSpec(quant="w8a8"),
            expert=ExpertOverrides(layers=4),
            admission_tier="structural_probe",
        ),
        bs=4,
        ctx=512,
    )
    assert plan.verify_work_conservation().value.is_clean
    act = next(k for _, ops in plan.kernels_by_rank for k in ops if k.occurrence_key[-1] == "s0.l3.expert_swiglu")
    assert act.spec.grouped.present and act.spec.grouped.value.group_rows
    budget = _kernel_work_budget(act)
    rows = act.spec.grouped.value.group_rows
    scales, = (p for p in act.input_ports if p.port_name == "weight_scale")
    assert scales.dtype == DTypeCode.FP32 and scales.logical_shape == (len(rows), act.spec.n)
    assert act.output_ports[0].logical_shape == (sum(rows), act.spec.n // 2)
    assert budget.work[("vector_sfu", "fp32")] == sum(rows) * act.spec.n // 2
    assert PrecisionTransition(DTypeCode.INT32, DTypeCode.INT8) in budget.transitions
