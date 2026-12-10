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
from mindie_agent.contracts.abi_invocation import L1BackendKind
from mindie_agent.contracts.stage_e_admission import (
    STAGE_E_ACTIVE_SKUS,
    ProvenanceTier,
    SimulationAdmissionMode,
)
from mindie_agent.sim.public.sdk import (
    compare_simulator_vs_modeler_headroom,
    compose_case,
    evaluate_service,
    evaluate_step,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.step import StepRequest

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

    case = compose_case("qwen3-8b", sku, options={
        "layers": 1, "quant": "bf16", "raw_eager": True, "prompt_tokens": 8, "output_tokens": 2,
    })
    with pytest.raises(ModelingError, match="five_tuple_not_certified"):
        evaluate_step(case, StepRequest("decode", context=128, scope="model"))
    probe = StepRequest("decode", context=128, scope="model",
                        admission_mode=SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE)
    with pytest.raises(ModelingError, match="five_tuple_not_certified"):
        evaluate_service(case)
    serving = evaluate_service(case, admission_mode=probe.admission_mode)
    assert serving.completed_requests == 1 and serving.emitted_tokens == 2
    report = compare_simulator_vs_modeler_headroom(case, probe)
    assert report.simulator_provenance_tier is ProvenanceTier.UNCERTIFIED_STRUCTURAL_PROBE
    assert report.modeler_provenance_tier is ProvenanceTier.THEORETICAL_UPPER_BOUND
    assert case.machine.sku == sku
    assert 0 < report.roofline_floor_us <= report.modeler_ideal_step_us
    plan = report.simulator_evaluation.physical_plan
    assert plan.hardware_env.canonical_sku == sku
    assert any(op.abi_binding.l1_backend is L1BackendKind.CANN_ACLNN
               for _, ops in plan.kernels_by_rank for op in ops if op.family == "qkv_projection")
