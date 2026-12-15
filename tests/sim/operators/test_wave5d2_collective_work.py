# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave 5D2 regressions for collective supply, arrival waits, and packed traffic."""

from dataclasses import replace
from math import ceil

import pytest
from _support.clean_step import compile_clean_step as compile_origin_step
from _support.clean_step import compose_clean_case as compose_case
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.hub.evaluator import build_typed_replay, leaf_occurrence
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.leaf_linkage import StreamOverlapContract, StreamWaitHandle
from mindie_agent.sim.ir.leaf_specs import CollectiveKernelSpec, VectorNormKernelSpec
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.operators.collectives import CollectiveLeaf
from mindie_agent.sim.schema.step import StepRequest
from tests.sim.operators.test_collectives_mc2_and_attention_roofline import (
    _check_single_kernel_step,
    _lower,
    _plan,
    _standalone,
)

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier0

_A5 = "Ascend950DT_9582"


def test_ccu_allreduce_from_vector_norm_spec_has_no_aiv_floor():
    hw = resolve_hardware_env(_A5)
    hw = replace(hw, vector_peak_entries=tuple(
        replace(peak, tflops=1e-7) if peak.dtype.value == "bf16" else peak
        for peak in hw.vector_peak_entries
    ))
    spec = VectorNormKernelSpec(rows=1, width=32, input_dtype=DTypeCode.BF16, output_dtype=DTypeCode.BF16)
    op = leaf_occurrence(
        _standalone(hw, "allreduce", "HcclAllReduce", spec, ranks=2), DefaultLeafFamilyRegistry(),
    )
    leaf = CollectiveLeaf().build_program(op, hw)
    # Each rank owns half of the 32-element reduction. CCU accounts for
    # that arithmetic independently of AIV work and vector throughput.
    assert sum(term.amount * runs for stage, runs in leaf.stage_runs() for term in stage.deliveries
               if term.counter_id == "hccl_reduce_elements") == spec.width // 2
    assert leaf.total_work.total_aiv_ops == 0
    assert all(stage.work.total_aiv_ops == 0 for stage, _ in leaf.stage_runs())
    row = _check_single_kernel_step(hw, op)
    assert row.vec_mfu == 0
    assert row.capture_lineage.value.theoretical_bound.compute_floor_us == 0


@pytest.mark.parametrize(("kind", "symbol", "arrival_ms"), (
    ("allreduce", "HcclAllReduce", 0.0),
    ("allreduce", "HcclAllReduce", 0.4),
    ("allreduce", "HcclAllReduce", 1.0),
    ("reduce_scatter", "HcclReduceScatter", 1.0),
    ("allgather", "HcclAllGather", 1.0),
))
def test_complete_communicator_waits_for_residual_declared_skew(kind, symbol, arrival_ms):
    hw = resolve_hardware_env(_A5)
    spec = CollectiveKernelSpec(collective=kind, payload_bytes=64)
    base = leaf_occurrence(_standalone(hw, kind, symbol, spec, ranks=2), DefaultLeafFamilyRegistry())

    def replay(skew_ns, second_arrival_ms):
        ranks = tuple(replace(
            base, occurrence_key=(rank, 0, rank, kind), spec=replace(spec, ready_time_skew_ns=skew_ns),
            stream_overlap=Slot.of(StreamOverlapContract(
                base.stream_id, "comm_hccl_tp_sp",
                wait_events=(StreamWaitHandle(f"arrival.{rank}", base.stream_id, "comm_hccl_tp_sp"),),
            )),
        ) for rank in range(2))
        plan = replace(_plan(hw, base), kernels_by_rank=tuple((rank, (op,)) for rank, op in enumerate(ranks)))
        return build_typed_replay(
            plan, ranks, _lower, external_events={"arrival.0": 0.0, "arrival.1": second_arrival_ms},
        ).kernels

    observed = replay(1_000_000, arrival_ms)
    baseline = replay(0, 1.0)
    assert [row.l_star_us for row in observed] == [row.l_star_us for row in baseline]
    envelope = hw.dispatch_envelope.value
    launch_skew_tol_ns = ceil((envelope.stream_event_ms + envelope.graph_task_issue_ms) * 1e6) + 50
    assert [row.end_ns for row in observed] == pytest.approx(
        [row.end_ns for row in baseline], abs=launch_skew_tol_ns if arrival_ms < 1.0 else 0,
    )


def test_deepseek_dcp_alltoall_includes_packed_lse_sideband():
    case = compose_case("deepseek-v3.2", _A5, options={
        "admission_mode": _PROBE,
        "quant": "bf16", "tp": 2, "dcp": 2, "layers": 1, "runtime_stack": "vllm_ascend",
    })
    step = StepRequest("decode", admission_mode=_PROBE, tokens=1, context=4096, sequences=1, scope="model")
    spine, _, _, plan = compile_origin_step(case, step)
    receipt = spine.evaluate(plan, step.scope)
    (row,) = (row for row in receipt.kernels if row.occurrence_key[3].endswith(".dcp_output_alltoall"))
    op = next(op for _, ops in plan.kernels_by_rank for op in ops if op.occurrence_key == row.occurrence_key)
    assert isinstance(op.spec, CollectiveKernelSpec)
    assert op.spec.payload_bytes == 131_584
    assert row.issued_work.value.hccl_bytes == 65_792
