# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""G8g independent counterexamples for EP transport, scale, padding, and mode conservation."""

from __future__ import annotations

from functools import lru_cache
from math import ceil

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.ir.comparison import ModelingComparison, WorkClass
from mindie_agent.sim.ir.modeling_contracts import Bottleneck, ModelingReport
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalKernelPlan
from mindie_agent.sim.modeling import ModelingExecution, build_modeling_report, check_bounds
from mindie_agent.sim.modeling.report_builder import record_plan_execution
from mindie_agent.sim.prediction.runtime.execution_trace import RecordedLeaf
from mindie_agent.sim.schema.workload import RequestView
from mindie_agent.sim.spec import DecodeRequest, SimulationSpec
from tests.sim.modeling._helpers import (
    build_modeling_spec,
    compare_modeling_specs,
    compile_modeling_step,
)

pytestmark = pytest.mark.tier0

_MODE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A5, _A3 = "Ascend950DT_9582", "A3"
_A5_MODEL, _A3_MODEL = "qwen3.6-35b-a3b", "qwen3-30b-a3b"
_H, _TOP_K, _EXPERTS = 2048, 8, 256
_FRAME_PAYLOAD, _FRAME_WIRE, _STATUS_REC = 480, 512, 32
_FABRIC_TAGS = ("switch_rail", "hccs_port", "nic_port", "hccl")


@lru_cache(maxsize=24)
def _a5_case(
    quant: str = "w8a8_mxfp8", batch: int = 1, comm: str = "dynamic",
    fused_mc2: int = 0, mso: bool = False, capture: str = "full", force_eplb: bool = False,
) -> SimulationSpec:
    return build_modeling_spec(
        _A5_MODEL,
        _A5,
        layers=1,
        tp=1,
        dp=2,
        ep=2,
        quant=quant,
        concurrency=max(2, 2 * batch),
        moe_comm_mode=comm,
        installed_providers=("cann_ops_transformer",),
        fused_mc2=fused_mc2,
        multistream_shared_expert=mso,
        capture=capture,
        force_eplb=True if force_eplb else None,
        stack_pin=StackReleasePin.ASCEND_NIGHTLY.value,
        admission_mode=_MODE,
    )


@lru_cache(maxsize=8)
def _a3_case(comm: str = "alltoall", quant: str = "w8a8") -> SimulationSpec:
    return build_modeling_spec(
        _A3_MODEL,
        _A3,
        layers=1,
        tp=4,
        dp=1,
        ep=4,
        quant=quant,
        moe_comm_mode=comm,
        fused_mc2=0,
        multistream_shared_expert=False,
        admission_mode=_MODE,
    )


def _decode_req(sequences: tuple[int, ...]) -> DecodeRequest:
    if len(sequences) <= 1:
        return DecodeRequest(bs=sum(sequences), ctx=64)
    views = tuple(
        RequestView(
            request_id=f"r{replica}_req{idx}",
            q_len=1,
            context=64,
            samples=True,
            phase="decode",
            mamba_block_table=(),
        )
        for replica, count in enumerate(sequences)
        for idx in range(count)
    )
    return DecodeRequest(bs=sum(sequences), ctx=64, request_views=views)


def _run(spec: SimulationSpec, request: DecodeRequest) -> tuple[PhysicalKernelPlan, ModelingExecution, ModelingReport]:
    compiled = compile_modeling_step(spec, request)
    plan = compiled.physical_plan
    receipt, execution = record_plan_execution(plan, compiled.compiled.build_result.request.scope)
    report = build_modeling_report(execution)
    assert report.t_sim_ns == receipt.summary.step_span_ns > 0
    assert check_bounds(execution, report.bounds)
    assert sum(ns for _, ns in report.attribution.by_resource_ns) == report.t_sim_ns
    assert report.bounds.gaps.total_ns == report.t_sim_ns - report.bounds.l_hw_global_ns
    assert 0 < report.bounds.l_hw_global_ns <= report.bounds.l_arch_practical_ns <= report.t_sim_ns
    return plan, execution, report


@lru_cache(maxsize=24)
def _run_a5(
    sequences: tuple[int, ...], *, quant: str = "w8a8_mxfp8", batch: int = 1, comm: str = "dynamic",
    fused_mc2: int = 0, mso: bool = False, capture: str = "full", force_eplb: bool = False,
) -> tuple[PhysicalKernelPlan, ModelingExecution, ModelingReport]:
    return _run(_a5_case(quant, batch, comm, fused_mc2, mso, capture, force_eplb), _decode_req(sequences))


@lru_cache(maxsize=8)
def _run_a3(
    sequences: tuple[int, ...], *, comm: str = "alltoall", quant: str = "w8a8",
) -> tuple[PhysicalKernelPlan, ModelingExecution, ModelingReport]:
    return _run(_a3_case(comm, quant), _decode_req(sequences))


@lru_cache(maxsize=2)
def _cmp_mc2_modes() -> ModelingComparison:
    return compare_modeling_specs(
        _a5_case(batch=4, comm="dynamic", fused_mc2=0, mso=False), _decode_req((4, 4)),
        alternatives=(
            ("fused_mc2", _a5_case(batch=4, comm="dynamic", fused_mc2=2, mso=False)),
            ("shared_stream", _a5_case(batch=4, comm="dynamic", fused_mc2=0, mso=True)),
        ),
        target_reduction_pct=10, local_fusion=False, local_trials=False,
    )


@lru_cache(maxsize=2)
def _cmp_alt_modes() -> ModelingComparison:
    return compare_modeling_specs(
        _a5_case(batch=4, comm="alltoall", fused_mc2=0, mso=False), _decode_req((4, 4)),
        alternatives=(("allgather", _a5_case(batch=4, comm="allgather", fused_mc2=0, mso=False, force_eplb=True)),),
        target_reduction_pct=10, local_fusion=False, local_trials=False,
    )


def _op_leaf(
    plan: PhysicalKernelPlan, execution: ModelingExecution, die: int, op_name: str,
) -> tuple[PhysicalKernelOp, RecordedLeaf]:
    op = next(k for _, rank in plan.kernels_by_rank for k in rank if k.occurrence_key[2] == die and k.occurrence_key[3] == op_name)
    leaf = next(item for item in execution.trace.leaves if item.program.occurrence_key == op.occurrence_key)
    return op, leaf


def _wire_tx_rx(leaf: RecordedLeaf) -> tuple[int, int]:
    tx = round(sum(t.amount for s in leaf.program.stages for t in s.work.extended if t.pipe == "hccl_tx"))
    rx = round(sum(t.amount for s in leaf.program.stages for t in s.work.extended if t.pipe == "hccl_rx"))
    return tx, rx


def _fabric_installed_ns(report: ModelingReport) -> int:
    return max(
        (r.installed_ns for r in report.bounds.resources if any(t in r.resource.value for t in _FABRIC_TAGS)),
        default=0,
    )


def _a5_framed_row_bytes(payload_bytes: int, scale_bytes: int, *, is_dispatch: bool) -> int:
    if is_dispatch:
        aligned = ((payload_bytes + scale_bytes + 31) // 32) * 32
        return ceil((aligned + 32) / _FRAME_PAYLOAD) * _FRAME_WIRE
    return ceil(payload_bytes / _FRAME_PAYLOAD) * _FRAME_WIRE


def test_ep_dispatch_combine_wire_and_quant_scale_conservation() -> None:
    mx_scale = _H // 32
    mx_disp_row = _a5_framed_row_bytes(_H, mx_scale, is_dispatch=True)
    mx_comb_row = _a5_framed_row_bytes(_H, 0, is_dispatch=False)
    bf16_disp_row = _a5_framed_row_bytes(2 * _H, 0, is_dispatch=True)
    bf16_comb_row = _a5_framed_row_bytes(2 * _H, 0, is_dispatch=False)
    status_bytes = (_EXPERTS // 2) * _STATUS_REC
    remote_b1 = 1 * _TOP_K // 2

    plan_mx, ex_mx, rep_mx = _run_a5((1, 1), quant="w8a8_mxfp8", batch=1)
    disp_op, disp_leaf = _op_leaf(plan_mx, ex_mx, 0, "s0.l0.dispatch")
    _, comb_leaf = _op_leaf(plan_mx, ex_mx, 0, "s0.l0.unpack")
    assert _wire_tx_rx(disp_leaf) == (remote_b1 * mx_disp_row + status_bytes,) * 2
    assert _wire_tx_rx(comb_leaf) == (remote_b1 * mx_comb_row,) * 2
    scale_port = next(p for p in disp_op.output_ports if p.port_name == "activation_scales")
    assert disp_op.spec.kind == "moe_dispatch"
    assert scale_port.payload_bytes == disp_op.spec.activation_scale_bytes == 10 * mx_scale

    plan_bf, ex_bf, rep_bf = _run_a5((1, 1), quant="bf16", batch=1)
    assert _wire_tx_rx(_op_leaf(plan_bf, ex_bf, 0, "s0.l0.dispatch")[1]) == (remote_b1 * bf16_disp_row + status_bytes,) * 2
    assert _wire_tx_rx(_op_leaf(plan_bf, ex_bf, 0, "s0.l0.unpack")[1]) == (remote_b1 * bf16_comb_row,) * 2
    assert _fabric_installed_ns(rep_bf) > _fabric_installed_ns(rep_mx) > 0

    # A3 W8A8 unframed AlltoAll (EP=4): Dispatch carries INT8+FP32 scale (2052B/row); Combine returns BF16 (4096B/row).
    plan_a3, ex_a3, rep_a3 = _run_a3((4,), comm="alltoall", quant="w8a8")
    _, d_a3 = _op_leaf(plan_a3, ex_a3, 0, "s0.l0.dispatch")
    _, c_a3 = _op_leaf(plan_a3, ex_a3, 0, "s0.l0.combine")
    assert _wire_tx_rx(d_a3) == (6 * (_H + 4), 6 * (_H + 4))
    assert _wire_tx_rx(c_a3) == (6 * (2 * _H), 6 * (2 * _H))
    assert d_a3.program.total_work.hccl_bytes == 6 * (_H + 4)
    assert c_a3.program.total_work.hccl_bytes == 6 * (2 * _H)
    assert d_a3.program.total_work.hbm_read_bytes == d_a3.program.total_work.hbm_write_bytes == 8 * (_H + 4)
    assert c_a3.program.total_work.hbm_read_bytes == c_a3.program.total_work.hbm_write_bytes == 8 * (2 * _H)
    assert _fabric_installed_ns(rep_a3) > 0


def test_active_experts_and_asymmetric_imbalance_in_bounds() -> None:
    plan1, ex1, rep1 = _run_a5((1, 1), batch=1)
    plan16, ex16, rep16 = _run_a5((16, 16), batch=16)
    plan_im, ex_im, rep_im = _run_a5((1, 16), batch=16)

    gmm1 = _op_leaf(plan1, ex1, 0, "s0.l0.expert_down")[0].spec
    gmm16 = _op_leaf(plan16, ex16, 0, "s0.l0.expert_down")[0].spec
    assert gmm1.kind == "matrix" and gmm16.kind == "matrix"
    assert gmm1.grouped.value.declared_active_banks == 10
    assert gmm16.grouped.value.declared_active_banks == 85
    assert rep1.bounds.l_hw_global_ns < rep_im.bounds.l_hw_global_ns < rep16.bounds.l_hw_global_ns
    assert _fabric_installed_ns(rep1) < _fabric_installed_ns(rep_im) < _fabric_installed_ns(rep16)
    assert dict(rep1.attribution.by_resource_ns)[Bottleneck.HBM_READ] < dict(rep16.attribution.by_resource_ns)[Bottleneck.HBM_READ]

    assert _wire_tx_rx(_op_leaf(plan_im, ex_im, 0, "s0.l0.dispatch")[1]) == (14_336, 167_936)
    assert _wire_tx_rx(_op_leaf(plan_im, ex_im, 1, "s0.l0.dispatch")[1]) == (167_936, 14_336)
    assert _wire_tx_rx(_op_leaf(plan_im, ex_im, 0, "s0.l0.unpack")[1]) == (163_840, 10_240)
    assert _wire_tx_rx(_op_leaf(plan_im, ex_im, 1, "s0.l0.unpack")[1]) == (10_240, 163_840)


def test_padded_tail_rows_capture_and_right_to_tp_in_bounds() -> None:
    # Capture pads three live rows to four. Check the affected resource
    # cuts directly, since a different pipe can set the global bound.
    plan_e, ex_e, rep_e = _run_a5((3, 3), batch=16, capture="none")
    plan_c, ex_c, rep_c = _run_a5((3, 3), batch=16, capture="full")
    eager, eager_leaf = _op_leaf(plan_e, ex_e, 0, "s0.l0.dispatch")
    captured, captured_leaf = _op_leaf(plan_c, ex_c, 0, "s0.l0.dispatch")
    # MC2 V3 reads the BF16 hidden row and the INT32 expert IDs for every
    # router row, including the padded tail. Only live slots are routed.
    for op, rows in ((eager, 3), (captured, 4)):
        hidden, ids = op.input_ports[:2]
        assert hidden.logical_shape == (rows, _H) and hidden.payload_bytes == rows * _H * 2
        assert ids.logical_shape == (rows, _TOP_K) and ids.payload_bytes == rows * _TOP_K * 4
    remote = 3 * _TOP_K // 2
    dispatch_bytes = remote * _a5_framed_row_bytes(_H, _H // 32, is_dispatch=True)
    status_bytes = _EXPERTS // 2 * _STATUS_REC
    assert _wire_tx_rx(eager_leaf) == _wire_tx_rx(captured_leaf) == (dispatch_bytes + status_bytes,) * 2
    d_delta = captured_leaf.program.total_work.hbm_read_bytes - eager_leaf.program.total_work.hbm_read_bytes
    assert d_delta == 2 * _H + 4 * _TOP_K
    assert _op_leaf(plan_c, ex_c, 0, "s0.l0.unpack")[1].program.total_work.hbm_write_bytes > _op_leaf(plan_e, ex_e, 0, "s0.l0.unpack")[1].program.total_work.hbm_write_bytes
    for execution, report in ((ex_c, rep_c), (ex_e, rep_e)):
        bounds = report.bounds
        assert check_bounds(execution, bounds)
        assert bounds.l_hw_global_ns == max(r.hardware_ns for r in bounds.resources)
    eager_rows = {r.row_name: r for r in rep_e.bounds.resources}
    capture_rows = {r.row_name: r for r in rep_c.bounds.resources}
    for die in (0, 1):
        for pipe in ("hbm_write", "mte3", "vector"):
            resource = f"die:{die}:{pipe}"
            assert capture_rows[resource].hardware_ns > eager_rows[resource].hardware_ns
        host = f"die:{die}:host_dispatch"
        assert capture_rows[host].installed_ns < eager_rows[host].installed_ns

    # right_to_tp padded tail rows (A3 TP=4 EP=4: tokens=4 vs tokens=5 padded to 8 doubles AlltoAll volume).
    _, ex_t4, rep_t4 = _run_a3((4,), comm="alltoall")
    _, ex_t5, rep_t5 = _run_a3((5,), comm="alltoall")
    t4_wire = sum(
        leaf.program.total_work.hccl_bytes for leaf in ex_t4.trace.leaves
        if leaf.program.occurrence_key[2] == 0 and leaf.program.occurrence_key[3] in {"s0.l0.dispatch", "s0.l0.combine"}
    )
    t5_wire = sum(
        leaf.program.total_work.hccl_bytes for leaf in ex_t5.trace.leaves
        if leaf.program.occurrence_key[2] == 0 and leaf.program.occurrence_key[3] in {"s0.l0.dispatch", "s0.l0.combine"}
    )
    assert t5_wire == 2 * t4_wire == 12 * (_H + 4) + 12 * (2 * _H)
    assert _fabric_installed_ns(rep_t5) > _fabric_installed_ns(rep_t4) > 0
    assert rep_t5.bounds.l_hw_global_ns > rep_t4.bounds.l_hw_global_ns


def test_shared_stream_and_fused_mc2_transport_conservation() -> None:
    cmp_res = _cmp_mc2_modes()
    steps = {"baseline": cmp_res.baseline, **{t.step.name: t.step for t in cmp_res.trials}}
    for step in steps.values():
        assert sum(ns for _, ns in step.by_resource_ns) == step.span_ns
        assert all(h.hccl_bytes == 0 for h in step.hotspots if h.work_class == WorkClass.VECTOR)

    base_s, mso_s = steps["baseline"], steps["shared_stream"]
    assert len(base_s.streams) == 1 and len(mso_s.streams) == 2
    assert mso_s.fixed_work_lower_ns == base_s.fixed_work_lower_ns
    assert mso_s.gaps.capacity_ns == base_s.gaps.capacity_ns
    # Changing launch order moves dependency stalls and contention without
    # changing any transmitted frame. Account for the signed wall-time delta.
    gain = next(t.decision.net_gain_ns.value for t in cmp_res.trials if t.step.name == "shared_stream")
    assert gain == base_s.span_ns - mso_s.span_ns == base_s.gaps.total_ns - mso_s.gaps.total_ns
    assert mso_s.gaps.contention_ns > base_s.gaps.contention_ns
    assert mso_s.gaps.dependency_ns != base_s.gaps.dependency_ns
    base_tr = {(h.symbol, h.dram_read_bytes, h.dram_write_bytes, h.hccl_bytes) for h in base_s.hotspots if h.work_class == WorkClass.TRANSPORT}
    mso_tr = {(h.symbol, h.dram_read_bytes, h.dram_write_bytes, h.hccl_bytes) for h in mso_s.hotspots if h.work_class == WorkClass.TRANSPORT}
    assert base_tr == mso_tr

    assert steps["fused_mc2"].mc2_modes == ((2, 2),)
    plan_f, ex_f, _ = _run_a5((4, 4), batch=4, comm="dynamic", fused_mc2=2)
    expected_wire = 16 * (_H + _H // 32) + 16 * (2 * _H)
    assert _wire_tx_rx(_op_leaf(plan_f, ex_f, 0, "s0.l0.unpack")[1]) == (expected_wire, expected_wire)


def test_allgather_and_alltoall_wire_and_hbm_conservation() -> None:
    cmp_res = _cmp_alt_modes()
    a2a_s, ag_s = cmp_res.baseline, cmp_res.trials[0].step
    for step in (a2a_s, ag_s):
        assert sum(ns for _, ns in step.by_resource_ns) == step.span_ns
        assert all(h.hccl_bytes == 0 for h in step.hotspots if h.work_class == WorkClass.VECTOR)

    expected_wire = 16 * (_H + _H // 32) + 16 * (2 * _H)
    a2a_tr = next(h for h in a2a_s.hotspots if h.work_class == WorkClass.TRANSPORT)
    assert a2a_tr.hccl_bytes == 2 * expected_wire
    assert a2a_tr.dram_read_bytes == a2a_tr.dram_write_bytes == 4 * expected_wire

    assert ag_s.mc2_modes == ()
    ag_by_sym = {h.symbol: h for h in ag_s.hotspots if h.work_class == WorkClass.TRANSPORT}
    assert set(ag_by_sym) == {"HcclAllGather", "HcclReduceScatter", "HcclLaunchAicpuKernel"}
    assert ag_by_sym["HcclLaunchAicpuKernel"].hccl_bytes == 0
    per_die_hidden, per_die_logits = 4 * 2 * _H, 4 * 4 * _EXPERTS
    assert ag_by_sym["HcclAllGather"].hccl_bytes == 2 * (per_die_hidden + per_die_logits)
    assert ag_by_sym["HcclAllGather"].dram_read_bytes == ag_by_sym["HcclAllGather"].dram_write_bytes == 2 * (per_die_hidden + per_die_logits)
    assert ag_by_sym["HcclReduceScatter"].hccl_bytes == 2 * per_die_hidden
    assert ag_by_sym["HcclReduceScatter"].dram_read_bytes == 2 * 2 * per_die_hidden
    assert ag_by_sym["HcclReduceScatter"].dram_write_bytes == 2 * per_die_hidden


def test_xfail_mc2_hccl_bytes_double_counts_tx_plus_rx() -> None:
    a2a_hccl = sum(h.hccl_bytes for h in _cmp_alt_modes().baseline.hotspots)
    mega_hccl = sum(h.hccl_bytes for h in _cmp_mc2_modes().trials[0].step.hotspots)
    assert mega_hccl == a2a_hccl == 2 * (16 * (_H + _H // 32) + 16 * (2 * _H))


def test_xfail_explicit_allgather_mode_hijacked_to_mc2() -> None:
    plan, _, _ = _run_a5((1, 1), quant="bf16", batch=1, comm="allgather", force_eplb=False)
    symbols = {op.abi_binding.aclnn_symbol for _, rank in plan.kernels_by_rank for op in rank}
    assert {"HcclAllGather", "HcclReduceScatter"} <= symbols
    assert "aclnnMoeDistributeDispatchV3" not in symbols


def test_xfail_a3_mc2_combine_overreads_capacity_allocation_and_wire_hbm() -> None:
    plan, execution, _ = _run_a3((1,), comm="mc2", quant="w8a8")
    comb_op, comb_leaf = _op_leaf(plan, execution, 0, "s0.l0.unpack")
    active_input_payload = sum(p.payload_bytes for p in comb_op.input_ports if not p.onchip_ub_resident)
    assert comb_leaf.program.total_work.hbm_read_bytes <= active_input_payload
