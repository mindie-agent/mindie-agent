# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Validate Stage-E admission and native tensor broadcast on the assigned NPU."""

import os

import pytest
from _support.clean_step import compose_clean_case, evaluate_clean_step
from mindie_agent.contracts.abi_invocation import L1BackendKind
from mindie_agent.contracts.stage_e_admission import (
    STAGE_E_ACTIVE_SKUS,
    ProvenanceTier,
    SimulationAdmissionMode,
)
from mindie_agent.sim.frontend import admit_and_compile_step
from mindie_agent.sim.prediction.api import predict
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.spec import (
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    RuntimeEnv,
    SimulationSpec,
    WorkloadSpec,
)
from mindie_agent.sim.spec.diagnostics import SimDiagnosticError

pytestmark = [
    pytest.mark.live_npu,
    pytest.mark.case_timeout(29),
    pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU"),
]


def test_stage_e_foundation_on_live_sku():
    import torch
    import torch_npu

    torch_npu.npu.set_device(0)
    sku = torch_npu.npu.get_device_name(0)
    assert sku in STAGE_E_ACTIVE_SKUS
    lhs = torch.ones((2, 1), dtype=torch.float16, device="npu:0")
    rhs = torch.arange(4, dtype=torch.float16, device="npu:0").reshape(1, 4)
    expanded = lhs.expand(2, 4).contiguous()
    measured = (expanded + rhs).sum().item()
    torch_npu.npu.synchronize()
    assert measured == 20.0

    certified_expert_spec = SimulationSpec(
        model="qwen3-8b",
        hardware=HardwareTarget(sku=sku, num_devices=1),
        env=RuntimeEnv(stack="raw_eager"),
        opt=OptimizationSpec(quant="bf16", graph_capture="eager"),
        workload=WorkloadSpec(prompt_tokens=8, output_tokens=2),
        expert=ExpertOverrides(layers=1),
        admission_tier="certified_shipping",
    )
    with pytest.raises(SimDiagnosticError, match="SIM_SPEC_ADMISSION_REJECTED"):
        resolve_scenario(certified_expert_spec, enforce_production_admission=True)

    counterfactual_spec = SimulationSpec(
        model="qwen3-8b",
        hardware=HardwareTarget(sku=sku, num_devices=1),
        env=RuntimeEnv(stack="raw_eager"),
        opt=OptimizationSpec(quant="bf16", graph_capture="eager"),
        workload=WorkloadSpec(prompt_tokens=8, output_tokens=2),
        expert=ExpertOverrides(layers=1),
        admission_tier="counterfactual_hypothesis",
    )
    with pytest.raises(SimDiagnosticError, match="SIM_SPEC_ADMISSION_REJECTED"):
        resolve_scenario(counterfactual_spec, enforce_production_admission=True)
    scenario = resolve_scenario(counterfactual_spec, enforce_production_admission=False)
    compiled = admit_and_compile_step(resolve_step(scenario, DecodeRequest(bs=1, ctx=128)), evaluate=True)
    assert compiled.evaluated_origin.present
    assert 0 < compiled.evaluated_origin.value.summary.l_star_step_us <= compiled.evaluated_origin.value.summary.step_span_us

    case = compose_clean_case("qwen3-8b", sku, options={
        "layers": 1, "quant": "bf16", "raw_eager": True, "prompt_tokens": 8, "output_tokens": 2,
        "admission_tier": "counterfactual_hypothesis",
    })
    probe = StepRequest("decode", context=128, scope="model",
                        admission_mode=SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE)
    with pytest.raises(ModelingError, match="five_tuple_not_certified|stage_e_certified_request_conflicts_with_probe_case"):
        predict(case)
    sim_eval = evaluate_clean_step(case, probe)
    assert sim_eval.provenance_tier is ProvenanceTier.UNCERTIFIED_STRUCTURAL_PROBE
    ideal_case = compose_clean_case("qwen3-8b", sku, options={
        "layers": 1, "quant": "bf16", "runtime_stack": "ideal-target", "prompt_tokens": 8, "output_tokens": 2,
        "admission_tier": "counterfactual_hypothesis",
    })
    ideal_eval = evaluate_clean_step(ideal_case, probe)
    assert ideal_eval.provenance_tier is ProvenanceTier.THEORETICAL_UPPER_BOUND
    assert case.machine.sku == sku
    assert 0 < ideal_eval.evaluated_origin.summary.l_star_step_us <= ideal_eval.evaluated_origin.summary.step_span_us
    plan = sim_eval.physical_plan
    assert plan.hardware_env.canonical_sku == sku
    assert any(op.abi_binding.l1_backend is L1BackendKind.CANN_ACLNN
               for _, ops in plan.kernels_by_rank for op in ops if op.occurrence_key[-1].endswith(".qkv"))
