# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Vector tile traffic, AIV control service and fused Triton replay."""

from collections import Counter
from dataclasses import replace

import pytest
from _support.clean_step import compile_clean_step as compile_origin_step
from _support.clean_step import compose_clean_case as compose_case
from _support.clean_step import evaluate_clean_origin_step as evaluate_origin_step
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.hub.evaluator import _admit_output_ports, _bind_l2_reads, _residency_access
from mindie_agent.sim.hub.roofline import dram_service
from mindie_agent.sim.ir.leaf_linkage import StreamOverlapContract, StreamWaitHandle
from mindie_agent.sim.ir.leaf_specs import RecurrentKernelSpec, VectorNormKernelSpec, gdn_gate_work
from mindie_agent.sim.ir.origin_receipt import EvaluatedKernelReceipt
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.operators.vector.leaf import VECTOR_DESCRIPTOR
from mindie_agent.sim.prediction.runtime.l2_residency import AdmissionMemoryView
from mindie_agent.sim.schema.step import ReplayOptions, StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier0

_A5 = "Ascend950DT_9582"
_A3 = "Ascend910_9382"
_A2 = "Ascend910B4"


def _step(
    model: str, sku: str, request: StepRequest, *, tp: int, layers: int, quant: str = "bf16",
) -> tuple[PhysicalKernelPlan, tuple[EvaluatedKernelReceipt, ...]]:
    case = compose_case(model, sku, options={"admission_mode": _PROBE, "quant": quant, "tp": tp, "layers": layers})
    spine, _, _, plan = compile_origin_step(case, request)
    return plan, evaluate_origin_step(spine, plan, request, ReplayOptions()).kernels


def _kernel(plan: PhysicalKernelPlan, row: EvaluatedKernelReceipt) -> PhysicalKernelOp:
    return next(op for _, kernels in plan.kernels_by_rank for op in kernels if op.occurrence_key == row.occurrence_key)


@pytest.fixture(scope="module")
def qwen_prefill() -> tuple[PhysicalKernelPlan, tuple[EvaluatedKernelReceipt, ...]]:
    return _step("qwen3-32b", _A3, StepRequest("prefill", admission_mode=_PROBE, tokens=2048, scope="model"),
                 tp=2, layers=1, quant="w8a8")


@pytest.mark.parametrize(("name", "width"), (
    ("swiglu", 12800), ("down_quant", 12800), ("qkv_quant", 5120),
))
def test_vector_prefill_ping_pong(qwen_prefill, name, width) -> None:
    plan, receipts = qwen_prefill
    row = next(row for row in receipts if row.occurrence_key[2:] == (0, f"s0.l0.{name}"))
    op = _kernel(plan, row)
    assert isinstance(op.spec, VectorNormKernelSpec)
    assert (op.spec.rows, op.spec.width) == (2048, width)
    leaf = VECTOR_DESCRIPTOR.kernel.build_program(op, plan.hardware_env)
    assert leaf.execution_kind == "periodic_waves"
    wave, = leaf.tile_waves
    assert wave.slots_depth == 2
    assert leaf.memory_delta.ub_peak_bytes <= plan.hardware_env.microarch.value.ub_bytes
    assert wave.phases[0].phase_id == "ub_fill"
    assert wave.phases[-1].phase_id == "ub_drain"
    assert any(edge.iteration_lag for phase in wave.phases for edge in phase.sync_edges)
    service = dram_service(leaf)
    # Construction counts every input once. Evaluation can satisfy a subset
    # of those sectors from the preceding producer's private L2 allocation.
    assert service.read_bytes == leaf.memory_delta.hbm_read_bytes == sum(p.physical_bytes for p in op.input_ports)
    assert service.read_bytes == row.hbm_read_bytes + row.l2_hit_bytes
    assert service.write_bytes == leaf.memory_delta.hbm_write_bytes == row.hbm_write_bytes
    assert service.l2_hit_bytes == leaf.memory_delta.l2_hit_bytes == 0
    if name == "swiglu":
        assert row.l2_hit_bytes == 2048 * width * 4
    elif name in {"down_quant", "qkv_quant"}:
        # Standalone dynamic quant reads a bf16 producer plane; only the
        # still-resident tail of the producer's private L2 allocation hits.
        assert 0 < row.l2_hit_bytes < 2048 * width * 2
    else:
        assert row.l2_hit_bytes == 0
    assert sum(stage.work.total_aiv_ops * count for stage, count in leaf.stage_runs()) == pytest.approx(row.vector_ops)
    # The cold program's HBM floor includes hits that do not reach DRAM.
    assert 0 < row.l_star_us <= row.duration_us and row.bound_type == "aiv"


def test_vector_stage_scoped_wait_keeps_read_as_dag(qwen_prefill) -> None:
    plan, receipts = qwen_prefill
    row = next(row for row in receipts if row.family == "swiglu")
    op = _kernel(plan, row)
    stream = op.stream_overlap.value_or(StreamOverlapContract(op.stream_id, "compute_main"))
    wait = StreamWaitHandle("activation_ready", op.stream_id, "compute_main", wait_stage="read")
    op = replace(op, stream_overlap=Slot.of(replace(stream, wait_events=(wait,))))
    leaf = VECTOR_DESCRIPTOR.kernel.build_program(op, plan.hardware_env)
    assert (leaf.execution_kind, leaf.tile_waves) == ("dag", ())
    assert any(stage.stage_id == "read" for stage in leaf.stages)


def test_producer_backed_swiglu_scales_across_dag_and_waves() -> None:
    previous_floor = previous_duration = 0.0
    kinds = set()
    for batch in (16, 20, 24, 25):
        request = StepRequest("decode", admission_mode=_PROBE, tokens=1, context=1024, sequences=batch, scope="model")
        plan, receipts = _step("qwen3-32b", _A3, request, tp=2, layers=1, quant="w8a8")
        row = next(row for row in receipts if row.family == "swiglu" and row.occurrence_key[2] == 0)
        op = _kernel(plan, row)
        port, = op.input_ports
        assert port.producer_op_id and port.producer_port_name
        assert isinstance(op.spec, VectorNormKernelSpec) and op.spec.width == 12800
        kinds.add(VECTOR_DESCRIPTOR.kernel.build_program(op, plan.hardware_env).execution_kind)
        assert row.l2_hit_bytes == port.physical_bytes
        assert row.hbm_read_bytes == 0
        assert previous_floor < row.l_star_us <= row.duration_us
        assert previous_duration < row.duration_us
        previous_floor, previous_duration = row.l_star_us, row.duration_us
    assert kinds == {"dag", "periodic_waves"}


def test_wave_reads_follow_l2_eviction_and_retire_once(qwen_prefill) -> None:
    plan, receipts = qwen_prefill
    row = next(row for row in receipts if row.family == "swiglu" and row.occurrence_key[2] == 0)
    op = _kernel(plan, row)
    port, = op.input_ports
    die = op.occurrence_key[2]
    producer = next(item for rank, items in plan.kernels_by_rank for item in items
                    if rank == die and item.occurrence_key[-1] == port.producer_op_id)
    backing = f"0:0:{port.producer_op_id}:{port.producer_port_name}"
    hw = plan.hardware_env
    source = VECTOR_DESCRIPTOR.kernel.build_program(op, hw)
    view = AdmissionMemoryView({die: port.physical_bytes})

    input_users = Counter({(die, backing): 1})
    _admit_output_ports(producer, hw, view, input_users)
    warm = _bind_l2_reads(op, source, hw, Slot.of(view), input_users, {})
    assert input_users[die, backing] == 0
    assert dram_service(warm).l2_hit_bytes == warm.memory_delta.l2_hit_bytes == port.physical_bytes
    assert dram_service(warm).read_bytes == warm.memory_delta.hbm_read_bytes == 0

    input_users[die, backing] = 1
    _admit_output_ports(producer, hw, view, input_users)
    _residency_access(view, die, "other", port.physical_bytes,
                      sector_bytes=hw.microarch.value.l2_sector_bytes, pipe="mte2_aiv")
    cold = _bind_l2_reads(op, source, hw, Slot.of(view), input_users, {})
    assert input_users[die, backing] == 0
    assert cold is source
    assert dram_service(cold).read_bytes == port.physical_bytes


@pytest.mark.parametrize("sku", [_A5, _A3, _A2])
def test_vector_decode_executes_aiv_with_compulsory_floor(sku) -> None:
    request = StepRequest("decode", admission_mode=_PROBE, tokens=1, context=1024, sequences=4, scope="model")
    plan, receipts = _step("qwen3-32b", sku, request, tp=2, layers=1, quant="w8a8")
    for family in ("swiglu", "quantize", "add_rmsnorm_quant", "rotary"):
        row = next(row for row in receipts if row.family == family and row.occurrence_key[2] == 0)
        op = _kernel(plan, row)
        leaf = VECTOR_DESCRIPTOR.kernel.build_program(op, plan.hardware_env)
        assert isinstance(op.spec, VectorNormKernelSpec)
        if family == "rotary":
            # Fused split_qkv_rmsnorm_rope tiles one row per (token, local query head).
            assert op.spec.variant == "split_qkv_rmsnorm_rope"
            assert op.spec.num_heads == 64 // 2 and op.spec.rows == 4 * op.spec.num_heads
        else:
            assert op.spec.rows == 4
        assert row.core_type == "AIV" and row.bound_type in {"aiv", "launch"}
        assert leaf.floor.setup_ms == 0
        prologues = [stage for stage in leaf.stages if stage.stage_id == "aiv_prologue"]
        if family == "add_rmsnorm_quant" and sku == _A5:
            assert not prologues and leaf.execution_kind == "dag"
        elif family == "rotary" and not plan.hardware_env.microarch.value.simt_supported:
            assert not prologues and any(stage.stage_id == "tile_control" for stage in leaf.stages)
        else:
            assert len(prologues) == 1 and prologues[0].latency_ms > 0 and not prologues[0].work.extended
        if family == "add_rmsnorm_quant":
            assert sum(s.work.total_aiv_ops * n for s, n in leaf.stage_runs() if s.stage_id == "sfu") >= op.spec.rows * op.spec.width
        executed = Counter()
        declared = Counter()
        for stage, count in leaf.stage_runs():
            for term in stage.work.extended:
                executed[term.pipe, term.unit] += term.amount * count
        for term in leaf.total_work.extended:
            declared[term.pipe, term.unit] += term.amount
        assert dict(executed) == pytest.approx(dict(declared))
        assert 0 < row.l_star_us <= row.duration_us
        assert sum(stage.work.total_aiv_ops * count for stage, count in leaf.stage_runs()) == pytest.approx(row.vector_ops)


def test_vector_decode_control_orders_a2_a3_a5() -> None:
    request = StepRequest("decode", admission_mode=_PROBE, tokens=1, context=1024, sequences=4, scope="model")
    by_chip = [_step("qwen3-32b", sku, request, tp=2, layers=1, quant="w8a8")[1] for sku in (_A2, _A3, _A5)]
    for family in ("swiglu", "quantize"):
        a2, a3, a5 = (next(row.duration_us for row in receipts if row.family == family and row.occurrence_key[2] == 0)
                      for receipts in by_chip)
        assert a2 >= a3 >= a5


@pytest.mark.parametrize("sku", (_A5, _A3, _A2))
def test_gdn_gating_executes_a_full_masked_tile(sku) -> None:
    request = StepRequest("decode", admission_mode=_PROBE, tokens=1, context=1024, sequences=4, scope="model")
    plan, receipts = _step("qwen3.5-35b-a3b", sku, request, tp=1, layers=1)
    assert all(row.family != "gdn_gating" for row in receipts)
    row, = (row for row in receipts if row.family == "gdn")
    op = _kernel(plan, row)
    assert op.abi_binding.implementation_id == "ascend_gdn_decode"
    assert isinstance(op.spec, RecurrentKernelSpec)
    gdn = op.spec.gdn.value
    assert op.spec.fused_gdn_gate_ops == sum(gdn_gate_work(sum(op.spec.lengths) * gdn.hv, "bf16", "bf16", "bf16"))
    assert op.spec.fused_qk_l2norm_ops > 0
    assert row.core_type == "AIV" and 0 < row.l_star_us <= row.duration_us
    if sku != _A2:
        return
    # Verify unfused gdn_gating masked-tile physics on A2 prefill (decode fuses into ascend_gdn_decode).
    prefill_req = StepRequest("prefill", admission_mode=_PROBE, tokens=4, context=0, sequences=1, scope="model")
    prefill_plan, prefill_receipts = _step("qwen3.5-35b-a3b", sku, prefill_req, tp=1, layers=1)
    gating_row = next(r for r in prefill_receipts if r.family == "gdn_gating")
    gating_op = _kernel(prefill_plan, gating_row)
    leaf = VECTOR_DESCRIPTOR.kernel.build_program(gating_op, prefill_plan.hardware_env)
    assert gating_row.core_type == "AIV" and gating_row.bound_type == "aiv"
    assert any(stage.stage_id == "tile_control" for stage in leaf.stages)
    assert isinstance(gating_op.spec, VectorNormKernelSpec)
    # The fused launch writes g (FP32) and beta (BF16) even when the graph
    # exposes only beta as an output port.
    assert gating_row.hbm_write_bytes >= gating_op.spec.rows * gating_op.spec.width * (4 + 2)
    assert 8 <= gating_row.duration_us <= 18
    assert 0 < gating_row.l_star_us <= min(1.0, gating_row.duration_us)


def test_fused_qkv_rotary_vector_prefill_stays_bounded(qwen_prefill) -> None:
    _, receipts = qwen_prefill
    row = next(row for row in receipts if row.family == "rotary" and row.occurrence_key[2] == 0)
    assert 85 <= row.duration_us <= 115
    assert 0 < row.l_star_us <= row.duration_us
    assert row.bound_type == "aiv"


@pytest.mark.parametrize("tokens", (488, 512))
def test_fused_qkv_rotary_prefill_replays_both_qk_norms_and_rotation(tokens: int) -> None:
    plan, receipts = _step("qwen3.5-27b", _A5, StepRequest("prefill", admission_mode=_PROBE, tokens=tokens, scope="model"), tp=1, layers=4)
    row = next(row for row in receipts if row.implementation_id == "split_qkv_rmsnorm_mrope_kernel")
    op = _kernel(plan, row)
    leaf = VECTOR_DESCRIPTOR.kernel.build_program(op, plan.hardware_env)
    assert isinstance(op.spec, VectorNormKernelSpec)
    padded = replace(op, spec=replace(op.spec, rows=512))
    assert VECTOR_DESCRIPTOR.kernel.build_program(padded, plan.hardware_env).stages == leaf.stages
    names = {stage.stage_id for stage in leaf.stages}
    assert {"reduce", "sfu", "cast", "tile_control"} <= names
    assert row.l2_hit_bytes == op.input_ports[0].physical_bytes
    assert 20 <= row.duration_us <= 42
    assert 0 < row.l_star_us <= row.duration_us
    assert row.bound_type == "aiv"
