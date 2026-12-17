# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compare SDK modeling to independent ordinary execution of structural probes."""

from dataclasses import replace

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.hub.evaluator import evaluate_recorded_plan
from tests.sim.modeling._helpers import (
    build_modeling_spec,
    evaluate_modeling_spec,
    evaluate_step_spec,
    make_step_workload,
)


@pytest.mark.parametrize(("model", "hardware", "quant", "tp", "ep", "layers", "phase"), [
    ("qwen3-32b", "A3", "bf16", 2, 1, 1, "prefill"),
    ("qwen3-30b-a3b", "A5", "bf16", 2, 2, 1, "decode"),
    ("qwen3.5-27b", "A5", "bf16", 2, 1, 1, "decode"),
    ("qwen3-next-80b-a3b", "A5", "bf16", 2, 2, 1, "decode"),
    ("deepseek-v3.2", "A3", "w8a8", 4, 4, 4, "decode"),
    ("glm-5.1", "A5", "w8a8", 2, 1, 1, "decode"),
    ("kimi-k3.1", "A5", "mxfp8_mxfp4", 2, 2, 2, "decode"),
    ("minimax-m3", "A5", "bf16", 2, 1, 1, "decode"),
    ("llama-3.1-8b", "A3", "bf16", 1, 1, 1, "prefill"),
])
def test_modeling_preserves_ordinary_step(
    model: str, hardware: str, quant: str, tp: int, ep: int, layers: int, phase: str,
) -> None:
    mode = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
    spec = build_modeling_spec(
        model, hardware, layers=layers, tp=tp, ep=ep, quant=quant, admission_mode=mode,
    )
    request = make_step_workload(
        "prefill" if phase == "prefill" else "decode",
        batch=1,
        tokens=16 if phase == "prefill" else 1,
        context=16,
    )
    report = evaluate_modeling_spec(spec, request)
    step = evaluate_step_spec(spec, request)
    assert step.evaluated_origin.present
    reference = step.evaluated_origin.value
    assert report.physical_plan_sha256 == reference.physical_plan_sha256
    if report.origin_receipt_sha256 != reference.receipt_sha256:
        # Grant observation can disable the optional native acceleration path.
        # Preserve both real identities, and compare everything except its diagnostics.
        recorded, engine, _ = evaluate_recorded_plan(step.physical_plan, scope=step.compiled.build_result.request.scope)
        engine.close()
        assert report.origin_receipt_sha256 == recorded.receipt_sha256
        assert replace(
            recorded,
            kernels=tuple(
                replace(observed, native_disabled_reason=ordinary.native_disabled_reason)
                for observed, ordinary in zip(recorded.kernels, reference.kernels, strict=True)
            ),
            summary=replace(recorded.summary, native_disabled_reasons=reference.summary.native_disabled_reasons),
        ) == reference
    assert report.t_sim_ns == reference.summary.step_span_ns > 0
    assert sum(ns for _, ns in report.attribution.by_resource_ns) == report.t_sim_ns
    bounds = report.bounds
    assert bounds.scope == "fixed_issued_work"
    assert 0 < bounds.l_hw_global_ns <= bounds.l_arch_practical_ns <= report.t_sim_ns
    for row in bounds.resources:
        if row.hardware_ns:
            assert row.capacity_source == "sku"
            assert row.upper_evidence_ref.startswith(f"sku:{step.physical_plan.hardware_env.canonical_sku}:")
        else:
            assert row.capacity_source in {"software", "unproven"}
    assert bounds.gaps.total_ns == report.t_sim_ns - bounds.l_hw_global_ns
    assert report.fusion_evaluated == report.optimization_evaluated == 0
    assert not report.fusion_opportunities and not report.optimization_opportunities
