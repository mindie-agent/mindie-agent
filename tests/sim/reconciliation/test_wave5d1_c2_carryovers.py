# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regressions for the pipeline residual seam and descriptor-issue timing."""

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.profiler.reconcile.dvfs import apply_piecewise_dvfs
from mindie_agent.sim.frontend import admit_and_compile_step, build_logical_graph
from mindie_agent.sim.reconciliation import project_expected_step_plan
from mindie_agent.sim.reconciliation.contracts import (
    CaptureAccounting,
    ClockSample,
    DvfsEstimate,
    ObservedKernel,
    ProfilerCapture,
    TraceStep,
)
from mindie_agent.sim.reconciliation.ruler import compile_reconciliation_step
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.resolve.runtime_bridge import bridge_scenario_to_contracts
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.spec import (
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    RuntimeEnv,
    SimulationSpec,
)

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"


def _a3_pp2_step(*, raw_eager: bool):
    spec = SimulationSpec(
        model="qwen3-32b",
        hardware=HardwareTarget(sku=_A3, num_devices=4),
        parallel=ParallelSpec(pp=2, tp=2, sp=False),
        opt=OptimizationSpec(
            quant="w8a8",
            graph_capture="eager",
            feature_track="eager" if raw_eager else "shipping",
        ),
        env=RuntimeEnv(stack="vllm-ascend"),
        expert=ExpertOverrides(layers=2),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    return resolve_step(scenario, DecodeRequest(bs=2, ctx=512))


def test_w8a8_pp2_fused_residual_stages_partition_and_validate():
    step = _a3_pp2_step(raw_eager=False)
    build = build_logical_graph(step)
    ops = build.nodes_by_rank[0][1]
    stage0_ops = [op for op in ops if op.stage == 0 and op.layer_idx >= 0]
    stage1_ops = [op for op in ops if op.stage == 1 and op.layer_idx >= 0]
    assert stage0_ops and stage1_ops
    assert {op.layer_idx for op in stage0_ops} == {0}
    assert {op.layer_idx for op in stage1_ops} == {1}

    compiled = admit_and_compile_step(step, evaluate=False)
    compiled.physical_plan.validate_executable_abis()
    assert compiled.physical_plan.kernels_by_rank


def test_w8a8_pp2_raw_eager_stages_compile_and_validate():
    step = _a3_pp2_step(raw_eager=True)
    compiled = admit_and_compile_step(step, evaluate=True)
    compiled.physical_plan.validate_executable_abis()
    assert compiled.span_ns > 0


def test_piecewise_dvfs_preserves_the_physical_descriptor_issue_gap():
    spec = SimulationSpec(
        model="qwen3-8b",
        hardware=HardwareTarget(sku=_A5, num_devices=1),
        expert=ExpertOverrides(layers=2),
        admission_tier="structural_probe",
    )
    case, _, _, _ = bridge_scenario_to_contracts(resolve_scenario(spec, enforce_production_admission=False))
    request = StepRequest("prefill", 512, 0, scope="model", admission_mode=_PROBE)
    samples = (ClockSample(0, 825),)
    capture = ProfilerCapture(
        "capture://clock", "digest", "model", 0, "eager",
        (ObservedKernel("RmsNorm", "RmsNorm", "AIV", 0, 20,
                        step=TraceStep("0", phase="prefill", query_tokens=512)),),
        CaptureAccounting(20, 20, 20, 0, 0), clock_samples=samples,
    )
    plan, receipt, replay = compile_reconciliation_step(case, request, capture)
    expected = project_expected_step_plan(receipt, plan, rank=0, scope="model")
    estimate = DvfsEstimate(
        "timestamped", expected.hardware.nominal_clock_mhz, expected.hardware.calibration_clock_mhz, samples, "pmu",
    )
    piecewise = apply_piecewise_dvfs(expected, estimate)
    _, scalar = replay(plan, estimate)

    nominal_entry, = (row for row in receipt.kernels if row.occurrence_key[-1] == "s0.l0.rope")
    expected_entry, = (row for row in expected.kernels if row.occurrence_key[-1] == "s0.l0.rope")
    preds = tuple(pred[-1] for pred in expected_entry.causal_predecessors)
    assert preds
    nominal_by_key = {row.occurrence_key[-1]: row for row in receipt.kernels}
    nominal_gap = nominal_entry.start_ns - max(nominal_by_key[pred].end_ns for pred in preds)
    assert nominal_gap >= nominal_entry.descriptor_issue_ns > 0
    for kernels in (piecewise.kernels, scalar.kernels):
        by_key = {row.occurrence_key[-1]: row for row in kernels}
        gap = by_key["s0.l0.rope"].start_ns - max(by_key[pred].end_ns for pred in preds)
        assert gap == pytest.approx(nominal_gap, abs=1)
