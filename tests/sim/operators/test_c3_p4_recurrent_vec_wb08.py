# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Offline white-box physics tests for WB-08 GDN recurrent and WB-10 vector ops."""

from __future__ import annotations

from math import ceil

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir import ResolvedAbiCapability
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.leaf_linkage import SpeculativeStepContract, TensorPortContract
from mindie_agent.sim.ir.leaf_specs import GdnParams, RecurrentKernelSpec, VectorNormKernelSpec
from mindie_agent.sim.ir.op_semantics import VectorSemantics, VectorTermBinding
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.recurrent.leaf import RECURRENT_DESCRIPTOR
from mindie_agent.sim.prediction.operators.vector.leaf import VECTOR_DESCRIPTOR
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program

pytestmark = pytest.mark.tier0

_A3_40 = "Ascend910_9362"
_A3_48 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"


def _gdn_op(
    lengths: tuple[int, ...], *, hv: int = 32, hk: int = 16, dk: int = 128, dv: int = 128,
    use_initial_state: bool = True, speculative: Slot[SpeculativeStepContract] = EMPTY_SLOT,
) -> PhysicalKernelOp:
    spec = RecurrentKernelSpec(
        variant="gdn_decode", lengths=lengths, dtype=DTypeCode.BF16, state_dtype=DTypeCode.FP32,
        speculative=speculative,
        gdn=Slot.of(GdnParams(hq=hk, hk=hk, hv=hv, dk=dk, dv=dv, use_initial_state=use_initial_state)),
    )
    abi = ResolvedAbiCapability(
        symbols.RecurrentGatedDeltaRule, symbols.RecurrentGatedDeltaRule, True,
        EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT,
    )
    return PhysicalKernelOp(
        (0, 0, 0, "s0.l0.gdn_decode"), ("s0.l0.gdn_decode",), "recurrent", abi,
        (), (), spec, 0, EMPTY_SLOT, 0, "eager", (), (),
    )


def _vec_op(
    impl: str, symbol: str, spec: VectorNormKernelSpec, *, family: str = "vector",
    inputs: tuple[TensorPortContract, ...] = (), outputs: tuple[TensorPortContract, ...] = (),
) -> PhysicalKernelOp:
    abi = ResolvedAbiCapability(impl, symbol, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT)
    return PhysicalKernelOp(
        (0, 0, 0, f"s0.l0.{family}"), (f"s0.l0.{family}",), family, abi,
        inputs, outputs, spec, 0, EMPTY_SLOT, 0, "eager", (), (),
    )


@pytest.mark.parametrize(("sku", "batch", "hv"), [
    (_A3_40, 1, 8), (_A3_48, 1, 16), (_A3_48, 1, 32), (_A3_48, 2, 32),
    (_A5, 1, 16), (_A5, 1, 32), (_A5, 2, 32),
])
def test_gdn_decode_err4_never_splits_v_tiles_across_cores_and_runs_two_serial_passes(
    sku: str, batch: int, hv: int,
) -> None:
    hw = resolve_hardware_env(sku)
    arch = hw.microarch.value
    op = _gdn_op((1,) * batch, hv=hv, hk=max(1, hv // 2), dk=128, dv=128)
    program = RECURRENT_DESCRIPTOR.kernel.build_program(op, hw)
    expected_aiv = min(arch.aiv_count, batch * hv)

    assert all("first_issue" not in stage.stage_id for stage in program.stages)
    assert all(stage.placement for stage in program.stages)
    max_owners = max(len(place.units) for stage in program.stages for place in stage.placement)
    assert max_owners == expected_aiv

    state_loads = [stage for stage in program.stages if stage.stage_id.endswith(".state_load")]
    assert len(state_loads) == ceil(batch * hv / arch.aiv_count) * 2
    assert {stage.stage_id.split(".")[-2] for stage in state_loads} == {"v0", "v1"}
    for load in state_loads:
        cap_pipes = {cap.pipe for cap in load.caps}
        assert {"mte2_aiv", "hbm_r"} <= cap_pipes

    computes = [stage for stage in program.stages if stage.stage_id.endswith(".compute")]
    assert all(any(cap.pipe == "aiv" for cap in stage.caps) for stage in computes)
    stores = [stage for stage in program.stages if stage.stage_id.endswith(".state_store")]
    assert all(any(cap.pipe == "mte3" for cap in stage.caps) for stage in stores)
    assert program.total_work.total_aiv_ops == op.spec.gdn_decode_work()
    assert 0 < program.memory_delta.ub_peak_bytes <= arch.ub_bytes
    assert lower_leaf_program(program, hw).program is not None


def test_gdn_decode_a3_and_a5_barriers_gama_beta_and_32k_ub_copy() -> None:
    op = _gdn_op((2,), hv=32, hk=16, dk=128, dv=128)
    hw_a3 = resolve_hardware_env(_A3_48)
    hw_a5 = resolve_hardware_env(_A5)

    prog_a3 = RECURRENT_DESCRIPTOR.kernel.build_program(op, hw_a3)
    prog_a5 = RECURRENT_DESCRIPTOR.kernel.build_program(op, hw_a5)

    a3_barrier_ms = hw_a3.primitive_band("P12_intracore_flag", "pipe_v_barrier_ns").value / 1_000_000
    a3_computes = [s for s in prog_a3.stages if s.stage_id.endswith(".compute")]
    assert len(a3_computes) == 4  # 2 v_tiles * 2 tokens
    assert all(s.latency_ms == pytest.approx(11 * a3_barrier_ms) for s in a3_computes)
    (gb_stage,) = [s for s in prog_a3.stages if s.stage_id.endswith(".gama_beta_load")]
    assert gb_stage.work.hbm_read_bytes == 32 * 2 * 32 * (4 + 2)

    a5_barrier_ms = (1_000_000_000 / hw_a5.microarch.value.clock_hz) / 1_000_000
    a5_computes = [s for s in prog_a5.stages if s.stage_id.endswith(".compute")]
    assert len(a5_computes) == 4
    assert all(s.latency_ms == pytest.approx(8 * a5_barrier_ms) for s in a5_computes)
    assert not any(s.stage_id.endswith(".gama_beta_load") for s in prog_a5.stages)

    ub_loads = [s for s in prog_a5.stages if s.stage_id.endswith(".state_ub_load")]
    ub_stores = [s for s in prog_a5.stages if s.stage_id.endswith(".state_ub_store")]
    assert len(ub_loads) == 2 and len(ub_stores) == 4
    expected_32k = 32 * 64 * 128 * 4
    for stage in (*ub_loads, *ub_stores):
        by_pipe = {term.pipe: term.amount for term in stage.work.extended}
        assert by_pipe == {"ub_read_bytes": expected_32k, "ub_write_bytes": expected_32k}
        assert {place.pipe for place in stage.placement} == {"ub_read_bytes", "ub_write_bytes"}
        assert {cap.pipe for cap in stage.caps} == {"ub_read_bytes", "ub_write_bytes"}


@pytest.mark.parametrize("sku", [_A3_48, _A5])
def test_gdn_decode_state_read_1x_and_write_tq_x_unconditional(sku: str) -> None:
    hw = resolve_hardware_env(sku)
    tq = 4
    hv, dk, dv = 16, 128, 128
    state_bytes = hv * dk * dv * 4

    plain_op = _gdn_op((tq,), hv=hv, hk=8, dk=dk, dv=dv, use_initial_state=False, speculative=EMPTY_SLOT)
    spec_op = _gdn_op(
        (tq,), hv=hv, hk=8, dk=dk, dv=dv, use_initial_state=True,
        speculative=Slot.of(SpeculativeStepContract(
            method="mtp", step_role="verify", num_speculative_tokens=3, verify_width=4,
            accepted_tokens_expected=2.0, transient_slots_per_req=4, rollback_slots_expected=2.0,
        )),
    )
    plain = RECURRENT_DESCRIPTOR.kernel.build_program(plain_op, hw)
    spec = RECURRENT_DESCRIPTOR.kernel.build_program(spec_op, hw)

    for program in (plain, spec):
        state_read = sum(s.work.hbm_read_bytes for s in program.stages if s.stage_id.endswith(".state_load"))
        state_write = sum(s.work.hbm_write_bytes for s in program.stages if s.stage_id.endswith(".state_store"))
        assert state_read == state_bytes
        assert state_write == tq * state_bytes
    assert plain.total_work.hbm_read_bytes == spec.total_work.hbm_read_bytes
    assert plain.total_work.hbm_write_bytes == spec.total_work.hbm_write_bytes


@pytest.mark.parametrize(("rows", "width", "expected_cores"), [
    (4, 4096, 1), (8, 4096, 2), (16, 4096, 4), (48, 4096, 12),
    (4, 5120, 2), (48, 5120, 16),
    (48, 2048, 6), (48, 7168, 24),
])
def test_a3_dynamic_quant_pack_before_split_fixes_core_overestimate(
    rows: int, width: int, expected_cores: int,
) -> None:
    hw = resolve_hardware_env(_A3_48)
    arch = hw.microarch.value
    spec = VectorNormKernelSpec(
        variant="quantize", rows=rows, width=width,
        input_dtype=DTypeCode.BF16, output_dtype=DTypeCode.INT8,
        quant_scale_plane="per_token_fp32",
    )
    op = _vec_op("torch_npu.npu_dynamic_quant", "torch_npu.npu_dynamic_quant", spec, family="quantize")
    program = VECTOR_DESCRIPTOR.kernel.build_program(op, hw)
    read_stages = [s for s, _ in program.stage_runs() if s.stage_id == "read"]
    expected_mte2_rate = arch.chip_pipe_rate("mte2_aiv", active_units=Slot.of(expected_cores)) / 1000
    assert read_stages and all(s.caps[0].max_rate == pytest.approx(expected_mte2_rate) for s in read_stages)

    # Grouped MoE DynamicQuant (with group_index / active_rows) must NOT use pack-before-split.
    grouped_spec = VectorNormKernelSpec(
        variant="quantize", rows=rows, width=width,
        input_dtype=DTypeCode.BF16, output_dtype=DTypeCode.INT8,
        quant_scale_plane="per_token_fp32", active_rows=Slot.of(float(rows)),
    )
    grouped_op = _vec_op("torch_npu.npu_dynamic_quant", "torch_npu.npu_dynamic_quant", grouped_spec, family="quantize")
    grouped = VECTOR_DESCRIPTOR.kernel.build_program(grouped_op, hw)
    alu_grouped = [s for s, _ in grouped.stage_runs() if s.stage_id == "alu"]
    alu_packed = [s for s, _ in program.stage_runs() if s.stage_id == "alu"]
    assert alu_grouped and alu_packed
    assert alu_grouped[0].caps[0].max_rate > alu_packed[0].caps[0].max_rate


@pytest.mark.parametrize(("sku", "rows", "width", "expected_cores"), [
    (_A3_48, 1, 2048, 8), (_A3_48, 1, 3072, 12),
    (_A5, 1, 2048, 8), (_A5, 1, 12800, 50),
])
def test_swiglu_512b_cache_line_cores_and_3cast_2sfu_8barrier(
    sku: str, rows: int, width: int, expected_cores: int,
) -> None:
    hw = resolve_hardware_env(sku)
    arch = hw.microarch.value
    n = rows * width
    spec = VectorNormKernelSpec(
        variant="swiglu", rows=rows, width=width,
        input_dtype=DTypeCode.BF16, output_dtype=DTypeCode.BF16,
    )
    op = _vec_op("swiglu", symbols.SwiGlu, spec, family="swiglu")
    program = VECTOR_DESCRIPTOR.kernel.build_program(op, hw)
    by_id = {stage.stage_id: stage for stage, _ in program.stage_runs()}

    assert by_id["read"].caps[0].max_rate == pytest.approx(
        arch.chip_pipe_rate("mte2_aiv", active_units=Slot.of(expected_cores)) / 1000,
    )
    assert by_id["alu"].work.total_aiv_ops == 3 * n
    assert by_id["sfu"].work.total_aiv_ops == 2 * n
    assert by_id["cast"].work.total_aiv_ops == 3 * n

    barrier = hw.primitive_band("P12_intracore_flag", "pipe_v_barrier_ns")
    barrier_ns = barrier.value if barrier.found else 1_000_000_000 / arch.clock_hz
    ub_latency = sum(stage.latency_ms * count for stage, count in program.stage_runs() if stage.stage_id == "ub_passes")
    assert ub_latency > 0.0
    assert ub_latency == pytest.approx(8 * barrier_ns / 1_000_000 * max(1, round(ub_latency / (8 * barrier_ns / 1_000_000))))


@pytest.mark.parametrize(("sku", "rows", "width", "expected_cores"), [
    (_A3_48, 1, 2048, 8), (_A3_48, 16, 4096, 48),
    (_A5, 1, 2048, 8), (_A5, 1, 10752, 42), (_A5, 16, 4096, 64),
])
def test_gelu_1d_512b_cores_and_5alu_2sfu_2cast(
    sku: str, rows: int, width: int, expected_cores: int,
) -> None:
    hw = resolve_hardware_env(sku)
    arch = hw.microarch.value
    n = rows * width
    spec = VectorNormKernelSpec(
        variant="pointwise_activation", rows=rows, width=width,
        input_dtype=DTypeCode.BF16, output_dtype=DTypeCode.BF16,
        gelu=Slot.of("gelu_tanh"),
    )
    op = _vec_op(symbols.Gelu, symbols.Gelu, spec, family="gelu")
    program = VECTOR_DESCRIPTOR.kernel.build_program(op, hw)
    by_id = {stage.stage_id: stage for stage, _ in program.stage_runs()}

    assert by_id["read"].caps[0].max_rate == pytest.approx(
        arch.chip_pipe_rate("mte2_aiv", active_units=Slot.of(expected_cores)) / 1000,
    )
    assert by_id["alu"].work.total_aiv_ops == 5 * n
    assert by_id["sfu"].work.total_aiv_ops == 2 * n
    assert by_id["cast"].work.total_aiv_ops == 2 * n

    # SSA GeLU path (e.g. Gemma-4 unfused GeGLU) also enforces 1D min(aiv, ceil(bytes / 512)).
    shape = (rows, width)
    port = TensorPortContract("x", "ND", DTypeCode.BF16, shape, shape, n * 2, n * 2)
    out_port = TensorPortContract("y", "ND", DTypeCode.BF16, shape, shape, n * 2, n * 2)
    ssa = VectorSemantics(
        ((PortName("x"), port),),
        (VectorTermBinding("y", "unary", "sigmoid", ("x",), shape, DTypeCode.BF16),),
        ((PortName("y"), out_port),),
    )
    ssa_spec = VectorNormKernelSpec(
        variant="pointwise_activation", rows=rows, width=width,
        input_dtype=DTypeCode.BF16, output_dtype=DTypeCode.BF16,
        vector_terms=Slot.of(ssa),
    )
    ssa_op = _vec_op("ssa_vector", symbols.Gelu, ssa_spec, family="gelu", inputs=(port,), outputs=(out_port,))
    ssa_prog = VECTOR_DESCRIPTOR.kernel.build_program(ssa_op, hw)
    stage_owners = [len(stage.placement[0].units) for stage, _ in ssa_prog.stage_runs() if stage.placement]
    assert stage_owners and all(count == expected_cores for count in stage_owners)


def test_a5_err5_add_rms_dynamic_quant_stays_serial_with_full_sfu() -> None:
    hw = resolve_hardware_env(_A5)
    rows, width = 8, 4096
    spec = VectorNormKernelSpec(
        variant="add_rmsnorm_quant", rows=rows, width=width,
        input_dtype=DTypeCode.BF16, output_dtype=DTypeCode.INT8,
        has_residual_add=True, quant_scale_plane="per_token_fp32",
    )
    op = _vec_op(symbols.AddRmsNormDynamicQuant, symbols.AddRmsNormDynamicQuantV2, spec, family="add_rmsnorm_quant")
    program = VECTOR_DESCRIPTOR.kernel.build_program(op, hw)
    assert program.execution_kind == "dag"
    sfu_ops = sum(s.work.total_aiv_ops * n for s, n in program.stage_runs() if s.stage_id == "sfu")
    assert sfu_ops >= rows * width
