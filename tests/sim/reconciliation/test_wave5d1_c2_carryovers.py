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
from mindie_agent.sim import api, target_graphs
from mindie_agent.sim.hub.lowering.types import node_link_bytes
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.reconciliation.contracts import (
    CaptureAccounting,
    ClockSample,
    DvfsEstimate,
    ObservedKernel,
    ProfilerCapture,
    TraceStep,
)
from mindie_agent.sim.reconciliation.ruler import compile_reconciliation_step
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.step import StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"


def _a3_pp2_case(*, raw_eager: bool):
    return api.compose_case(
        "qwen3-32b", _A3,
        options={
            "admission_mode": _PROBE,
            "pp": 2, "tp": 2, "quant": "w8a8", "layers": 2, "sp": False,
            "graph_capture_mode": "none", "raw_eager": raw_eager,
        },
    )


def test_w8a8_pp2_fused_residual_uses_two_closed_transfers():
    case = _a3_pp2_case(raw_eager=False)
    ops = target_graphs(case, phase="decode", tokens=1, sequences=2, context=512, scope="model")[0]
    hidden, residual = (op for op in ops if op.semantic_kind == "pp_p2p")
    assert hidden.op_id.endswith(".pp")
    assert ".residual_pp" in residual.op_id
    assert hidden.data_deps != residual.data_deps
    for send in (hidden, residual):
        assert send.stage == 0 and send.sharding.destination_stage.value == 1
        assert node_link_bytes(send) == 2 * case.model.hidden_size * dtype_bytes(send.logical_outputs[0].dtype) / case.runtime.parallel.tp
    gathers = tuple(f"{send.op_id}.tp_gather" for send in (hidden, residual))
    entry, = (op for op in ops if op.stage == 1 and op.data_deps == gathers)
    assert entry.semantic_kind == "add_rmsnorm_quant"

    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(StepRequest("decode", context=512, sequences=2, scope="model", admission_mode=_PROBE))
    plan = spine.compile_physical_plan(invocation.program, invocation)
    plan.validate_executable_abis()
    sender, = (op for _, kernels in plan.kernels_by_rank for op in kernels if op.occurrence_key[-1] == residual.op_id)
    assert tuple(port.producer_port_name for port in sender.input_ports) == ("residual",)
    receiver, = (op for _, kernels in plan.kernels_by_rank for op in kernels if op.occurrence_key[-1] == entry.op_id)
    assert tuple(port.producer_op_id for port in receiver.input_ports if port.producer_op_id in gathers) == gathers


def test_w8a8_pp2_raw_eager_transfers_the_added_state():
    case = _a3_pp2_case(raw_eager=True)
    ops = target_graphs(case, phase="decode", tokens=1, sequences=2, context=512, scope="model")[0]
    send, = (op for op in ops if op.semantic_kind == "pp_p2p")
    added, = (op for op in ops if op.op_id in send.data_deps)
    assert added.execution.lowering.structure_role.value == "residual" and added.execution.lowering.native_kind.value.value == "Add"


def test_piecewise_dvfs_preserves_the_physical_descriptor_issue_gap():
    case = api.compose_case("qwen3-8b", _A5, options={"admission_mode": _PROBE, "layers": 2})
    request = StepRequest("prefill", 512, 0, scope="model", admission_mode=_PROBE)
    samples = (ClockSample(0, 825),)
    capture = ProfilerCapture(
        "capture://clock", "digest", "model", 0, "eager",
        (ObservedKernel("RmsNorm", "RmsNorm", "AIV", 0, 20,
                        step=TraceStep("0", phase="prefill", query_tokens=512)),),
        CaptureAccounting(20, 20, 20, 0, 0), clock_samples=samples,
    )
    plan, receipt, replay = compile_reconciliation_step(case, request, capture)
    expected = api.project_expected_step_plan(receipt, plan, rank=0, scope="model")
    estimate = DvfsEstimate(
        "timestamped", expected.hardware.nominal_clock_mhz, expected.hardware.calibration_clock_mhz, samples, "pmu",
    )
    piecewise = apply_piecewise_dvfs(expected, estimate)
    _, scalar = replay(plan, estimate)

    nominal_entry, = (row for row in receipt.kernels if row.occurrence_key[-1] == "s0.l0.rope")
    expected_entry, = (row for row in expected.kernels if row.occurrence_key[-1] == "s0.l0.rope")
    preds = tuple(pred[-1] for pred in expected_entry.causal_predecessors)
    assert "s0.l0.qkv" in preds
    nominal_by_key = {row.occurrence_key[-1]: row for row in receipt.kernels}
    nominal_gap = nominal_entry.start_ns - max(nominal_by_key[pred].end_ns for pred in preds)
    assert nominal_gap >= nominal_entry.descriptor_issue_ns > 0
    for kernels in (piecewise.kernels, scalar.kernels):
        by_key = {row.occurrence_key[-1]: row for row in kernels}
        gap = by_key["s0.l0.rope"].start_ns - max(by_key[pred].end_ns for pred in preds)
        assert gap == pytest.approx(nominal_gap, abs=1)
