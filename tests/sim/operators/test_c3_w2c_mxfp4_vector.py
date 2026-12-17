# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Offline white-box physics tests for Arch35 DynamicMxQuant FP4/NVFP4 tail-axis and A5 norm floor."""

from __future__ import annotations

from collections import Counter
from math import ceil
from typing import Literal

import pytest
from _support.clean_step import compile_clean_step as compile_origin_step
from _support.clean_step import compose_clean_case as compose_case
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.hub.evaluator import _typed_engine
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir import ResolvedAbiCapability, ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import DTypeCode, ModelingError
from mindie_agent.sim.ir.leaf_linkage import ScalePlane, TensorPortContract
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram
from mindie_agent.sim.ir.leaf_specs import VectorNormKernelSpec
from mindie_agent.sim.ir.op_domain_contracts import EMPTY_LOGICAL_OP_ATTRIBUTES, LogicalOpAttributes
from mindie_agent.sim.ir.op_enums import AccessDirection
from mindie_agent.sim.ir.op_extended_contracts import LogicalAbiDeclaration
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.vector.leaf import VECTOR_DESCRIPTOR, _mx_grid
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.schema.common import align_up
from mindie_agent.sim.schema.step import StepRequest

pytestmark = pytest.mark.tier0

_A5 = "Ascend950DT_9582"
_A3_40 = "Ascend910_9362"
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


@pytest.fixture(scope="module")
def hw_a5() -> ResolvedHardwareEnv:
    return resolve_hardware_env(_A5)


@pytest.fixture(scope="module")
def hw_a3() -> ResolvedHardwareEnv:
    return resolve_hardware_env(_A3_40)


def _mx_op(
    rows: int,
    width: int,
    *,
    input_dtype: DTypeCode = DTypeCode.BF16,
    output_dtype: DTypeCode = DTypeCode.FP4_E2M1,
    group_size: int = 32,
    mx_scale_alg: Literal["", "ceil", "floor"] = "",
    input_ports: tuple[TensorPortContract, ...] = (),
    output_ports: tuple[TensorPortContract, ...] = (),
) -> PhysicalKernelOp:
    spec = VectorNormKernelSpec(
        variant="quantize",
        rows=rows,
        width=width,
        input_dtype=input_dtype,
        output_dtype=output_dtype,
        quant_group_size=group_size,
        quant_scale_plane="e8m0_block1x32",
    )
    abi = ResolvedAbiCapability(
        symbols.DynamicMxQuant, symbols.DynamicMxQuant, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT,
    )
    logical_attrs = (
        LogicalOpAttributes(abi=Slot.of(LogicalAbiDeclaration(mx_scale_alg=Slot.of(mx_scale_alg))))
        if mx_scale_alg
        else EMPTY_LOGICAL_OP_ATTRIBUTES
    )
    return PhysicalKernelOp(
        (0, 0, 0, "s0.l0.mx_quant"), ("s0.l0.mx_quant",), "quantize", abi,
        (), (), spec, 0, EMPTY_SLOT, 0, "eager", (), (),
        input_ports=input_ports, output_ports=output_ports, logical_attrs=logical_attrs,
    )


def _vec_op(
    impl: str, symbol: str, spec: VectorNormKernelSpec, *,
    family: Literal["vector", "rmsnorm", "add_rmsnorm"] = "vector",
) -> PhysicalKernelOp:
    abi = ResolvedAbiCapability(impl, symbol, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT)
    return PhysicalKernelOp(
        (0, 0, 0, f"s0.l0.{family}"), (f"s0.l0.{family}",), family, abi,
        (), (), spec, 0, EMPTY_SLOT, 0, "eager", (), (),
    )


def _replay_ms(op: PhysicalKernelOp, program: LeafExecutionProgram, hw: ResolvedHardwareEnv) -> float:
    engine = _typed_engine(hw, (op,))
    lowered = lower_leaf_program(program, hw)
    done = lowered.start(engine, "w2c_mx_test", engine.submit("ready"))
    engine.advance()
    assert done.time is not None
    return done.time


@pytest.mark.parametrize(("rows", "width"), [
    (1, 2048), (1, 4096), (16, 4096), (3, 33), (5, 65),
])
def test_arch35_mxfp4_tail_axis_itemized_stages_bytes_and_placements(
    hw_a5: ResolvedHardwareEnv, rows: int, width: int,
) -> None:
    arch = hw_a5.microarch.value
    fp4_op = _mx_op(rows, width, output_dtype=DTypeCode.FP4_E2M1, group_size=32)
    fp8_op = _mx_op(rows, width, output_dtype=DTypeCode.FP8_E4M3, group_size=32)
    fp4_prog = VECTOR_DESCRIPTOR.kernel.build_program(fp4_op, hw_a5)
    fp8_prog = VECTOR_DESCRIPTOR.kernel.build_program(fp8_op, hw_a5)

    g_row = ceil(width / 32)
    expected_scale_bytes = rows * 2 * ceil(g_row / 2)
    expected_fp4_bytes = rows * ceil(width / 2)
    expected_fp8_bytes = rows * width
    expected_grid = _mx_grid(rows, width, arch.aiv_count, group_size=32, nvfp4=False)
    expected_owners = tuple(range(expected_grid.active))

    fp4_by_id = {stage.stage_id: stage for stage in fp4_prog.stages}
    fp8_by_id = {stage.stage_id: stage for stage in fp8_prog.stages}

    # Explicit itemized stages for FP4 vs FP8.
    assert {"aiv_prologue", "read", "mx_exp", "mx_absmax_reduce", "mx_scale", "mx_cast",
            "mx_fp4_pack", "mx_sync", "out_write", "scale_write"} <= set(fp4_by_id)
    assert "mx_scale_sfu" not in fp4_by_id
    assert "mx_fp4_pack" not in fp8_by_id

    # Exact payload and scale bytes.
    assert fp4_by_id["out_write"].hbm_accesses[0].logical_bytes == expected_fp4_bytes
    assert fp4_by_id["scale_write"].hbm_accesses[0].logical_bytes == expected_scale_bytes
    assert fp8_by_id["out_write"].hbm_accesses[0].logical_bytes == expected_fp8_bytes
    assert fp8_by_id["scale_write"].hbm_accesses[0].logical_bytes == expected_scale_bytes
    assert fp4_by_id["read"].hbm_accesses[0].logical_bytes == rows * width * 2

    # PipePlacement and sealed PrimitiveTable bindings (P01 / P04 / P07 / P09 / P12).
    assert fp4_by_id["read"].placement[0].pipe == "mte2_aiv"
    assert fp4_by_id["read"].placement[0].units == expected_owners
    assert fp4_by_id["read"].caps[0].max_rate == pytest.approx(
        arch.chip_pipe_rate("mte2_aiv", active_units=Slot.of(expected_grid.active)) / 1_000,
    )
    assert any(cap.pipe == "hbm_r" for cap in fp4_by_id["read"].caps)
    for write_id in ("out_write", "scale_write"):
        stage = fp4_by_id[write_id]
        assert stage.placement[0].pipe == "mte3"
        assert stage.placement[0].units == expected_owners
        cap_pipes = {cap.pipe for cap in stage.caps}
        assert {"mte3", "hbm_w"} <= cap_pipes
        p04_store = hw_a5.primitive_band("P04_mte3_store", "mte3_store_bytes_per_s_per_aiv").value
        mte3_cap = next(cap for cap in stage.caps if cap.pipe == "mte3")
        assert mte3_cap.max_rate == pytest.approx(p04_store * expected_grid.active / 1_000)
        assert stage.latency_ms > 0.0
    for compute_id in ("mx_exp", "mx_absmax_reduce", "mx_scale", "mx_cast", "mx_fp4_pack", "mx_sync"):
        assert fp4_by_id[compute_id].placement[0].pipe == "aiv"
        assert fp4_by_id[compute_id].placement[0].units == expected_owners
    assert fp4_by_id["mx_absmax_reduce"].work.total_aiv_ops == rows * width - rows * g_row
    assert fp4_by_id["mx_sync"].latency_ms > 0.0
    assert 0 < fp4_prog.memory_delta.ub_peak_bytes <= arch.ub_bytes
    assert 0 < fp8_prog.memory_delta.ub_peak_bytes <= arch.ub_bytes

    duration_us = _replay_ms(fp4_op, fp4_prog, hw_a5) * 1_000
    assert 0.0 < fp4_prog.lineage.theoretical_bound.l_star_us <= duration_us


@pytest.mark.parametrize("input_dtype", [DTypeCode.BF16, DTypeCode.FP16, DTypeCode.FP32])
@pytest.mark.parametrize("output_dtype", [DTypeCode.FP4_E2M1, DTypeCode.FP8_E4M3])
def test_arch35_mx_scale_alg_ceil_increases_compute_across_dtypes(
    hw_a5: ResolvedHardwareEnv, input_dtype: DTypeCode, output_dtype: DTypeCode,
) -> None:
    ocp = VECTOR_DESCRIPTOR.kernel.build_program(
        _mx_op(4, 2048, input_dtype=input_dtype, output_dtype=output_dtype, mx_scale_alg="floor"), hw_a5,
    )
    ceil_prog = VECTOR_DESCRIPTOR.kernel.build_program(
        _mx_op(4, 2048, input_dtype=input_dtype, output_dtype=output_dtype, mx_scale_alg="ceil"), hw_a5,
    )
    ocp_scale = next(stage for stage in ocp.stages if stage.stage_id == "mx_scale")
    ceil_scale = next(stage for stage in ceil_prog.stages if stage.stage_id == "mx_scale")
    assert ceil_scale.work.total_aiv_ops > ocp_scale.work.total_aiv_ops
    if input_dtype in {DTypeCode.BF16, DTypeCode.FP32}:
        assert ceil_prog.total_work.total_aiv_ops > ocp.total_work.total_aiv_ops
    else:
        # FP16 OCP converts every element to BF16 for 8-bit exponent extraction; ceil reduces FP16 directly.
        ocp_exp = next(stage for stage in ocp.stages if stage.stage_id == "mx_exp")
        ceil_exp = next(stage for stage in ceil_prog.stages if stage.stage_id == "mx_exp")
        assert ocp_exp.work.total_aiv_ops > ceil_exp.work.total_aiv_ops
    assert ceil_prog.total_work.hbm_read_bytes == ocp.total_work.hbm_read_bytes
    assert ceil_prog.total_work.hbm_write_bytes == ocp.total_work.hbm_write_bytes


@pytest.mark.parametrize(("rows", "width"), [
    (1, 2048), (16, 4096), (4, 520), (32, 528), (64, 520),
])
def test_arch35_nvfp4_group16_physics_grid_sfu_and_scale_bytes(
    hw_a5: ResolvedHardwareEnv, rows: int, width: int,
) -> None:
    arch = hw_a5.microarch.value
    nv_op = _mx_op(rows, width, input_dtype=DTypeCode.BF16, output_dtype=DTypeCode.FP4_E2M1, group_size=16)
    g32_op = _mx_op(rows, width, input_dtype=DTypeCode.BF16, output_dtype=DTypeCode.FP4_E2M1, group_size=32)
    nv_prog = VECTOR_DESCRIPTOR.kernel.build_program(nv_op, hw_a5)
    g32_prog = VECTOR_DESCRIPTOR.kernel.build_program(g32_op, hw_a5)

    g16_row = ceil(width / 16)
    expected_nv_scale = rows * 2 * ceil(g16_row / 2)
    expected_fp4_payload = rows * ceil(width / 2)
    nv_grid = _mx_grid(rows, width, arch.aiv_count, group_size=16, nvfp4=True)

    nv_by_id = {stage.stage_id: stage for stage in nv_prog.stages}
    assert {"read", "mx_exp", "mx_absmax_reduce", "mx_scale", "mx_scale_sfu",
            "mx_cast", "mx_fp4_pack", "mx_sync", "out_write", "scale_write"} <= set(nv_by_id)
    assert nv_by_id["out_write"].hbm_accesses[0].logical_bytes == expected_fp4_payload
    assert nv_by_id["scale_write"].hbm_accesses[0].logical_bytes == expected_nv_scale
    assert nv_by_id["scale_write"].hbm_accesses[0].logical_bytes > (
        next(s for s in g32_prog.stages if s.stage_id == "scale_write").hbm_accesses[0].logical_bytes
    )
    assert nv_by_id["mx_absmax_reduce"].work.total_aiv_ops == rows * width - rows * g16_row
    assert nv_by_id["mx_scale_sfu"].work.total_aiv_ops >= rows * g16_row
    assert nv_by_id["mx_scale_sfu"].placement[0].units == tuple(range(nv_grid.active))
    assert nv_by_id["mx_cast"].work.total_aiv_ops == 3 * rows * width + 3 * rows * g16_row
    assert 0 < nv_prog.memory_delta.ub_peak_bytes <= arch.ub_bytes

    duration_us = _replay_ms(nv_op, nv_prog, hw_a5) * 1_000
    assert 0.0 < nv_prog.lineage.theoretical_bound.l_star_us <= duration_us


def test_arch35_nvfp4_rejects_fp32_input(hw_a5: ResolvedHardwareEnv) -> None:
    bad_op = _mx_op(4, 256, input_dtype=DTypeCode.FP32, output_dtype=DTypeCode.FP4_E2M1, group_size=16)
    with pytest.raises(ModelingError, match="nvfp4_requires_half_or_bf16_input"):
        VECTOR_DESCRIPTOR.kernel.build_program(bad_op, hw_a5)


@pytest.mark.parametrize("group_size", [32, 16])
def test_arch35_mxfp4_large_prefill_periodic_waves_conserve_work_and_replay(
    hw_a5: ResolvedHardwareEnv, group_size: int,
) -> None:
    arch = hw_a5.microarch.value
    rows, width = 2048, 4096
    op = _mx_op(rows, width, input_dtype=DTypeCode.BF16, output_dtype=DTypeCode.FP4_E2M1, group_size=group_size)
    prog = VECTOR_DESCRIPTOR.kernel.build_program(op, hw_a5)

    assert prog.execution_kind == "periodic_waves"
    assert len(prog.tile_waves) == 1
    assert prog.tile_waves[0].slots_depth == 2
    assert 0 < prog.memory_delta.ub_peak_bytes <= arch.ub_bytes
    stage_ops = sum(stage.work.total_aiv_ops * count for stage, count in prog.stage_runs())
    assert stage_ops == pytest.approx(prog.total_work.total_aiv_ops)
    stage_hbm_w = sum(
        access.dram_service_bytes * count
        for stage, count in prog.stage_runs()
        for access in stage.hbm_accesses
        if access.direction == "write"
    )
    assert stage_hbm_w == prog.total_work.hbm_write_bytes
    duration_us = _replay_ms(op, prog, hw_a5) * 1_000
    assert 0.0 < prog.lineage.theoretical_bound.l_star_us <= duration_us


def test_compiled_qwen_w4a4_mxfp4_uses_arch35_tail_axis_physics() -> None:
    case = compose_case("qwen3.6-35b-a3b", _A5, options={
        "admission_mode": _PROBE, "quant": "w4a4_mxfp4", "layers": 1, "tp": 1, "dp": 2, "ep": 2,
        "stack_version": StackReleasePin.ASCEND_NIGHTLY.value, "graph_capture_mode": "full",
        "concurrency": 2, "prompt_tokens": 4096, "output_tokens": 8, "enable_fused_mc2": 0,
        "installed_providers": ["cann_ops_transformer"], "moe_comm_mode": "dynamic",
    })
    step = StepRequest("decode", 1, 4096, 1, scope="body", admission_mode=_PROBE)
    _, env, _, plan = compile_origin_step(case, step)
    hw = env.hardware
    arch = hw.microarch.value
    ops = {k.occurrence_key[-1]: k for k in plan.kernels_by_rank[0][1]}
    for name, width, expected_active in (("gdn_qkvz_quant", 2048, 8), ("gdn_o_quant", 4096, 16)):
        op = ops[f"s0.l0.{name}"]
        assert isinstance(op.spec, VectorNormKernelSpec)
        assert op.abi_binding.aclnn_symbol == symbols.DynamicMxQuant
        assert op.spec.output_dtype == DTypeCode.FP4_E2M1
        prog = VECTOR_DESCRIPTOR.kernel.build_program(op, hw)
        by_id = {stage.stage_id: stage for stage in prog.stages}
        assert "mx_fp4_pack" in by_id
        assert by_id["read"].placement[0].units == tuple(range(expected_active))
        assert by_id["out_write"].hbm_accesses[0].logical_bytes == width // 2
        assert by_id["scale_write"].hbm_accesses[0].logical_bytes == align_up(width // 32, 2)
        assert 0 < prog.memory_delta.ub_peak_bytes <= arch.ub_bytes


def test_a5_norm_floor_rms_prologue_and_a3_flat_stream_floor(
    hw_a5: ResolvedHardwareEnv, hw_a3: ResolvedHardwareEnv,
) -> None:
    floors_a5 = dict(hw_a5.microarch.value.invocation_floors_ms)
    assert floors_a5["norm"] == pytest.approx(0.001387)
    assert floors_a5["norm"] > floors_a5["vector"]

    # A5 torch_npu.npu_rms_norm uses the sealed norm invocation floor (1.387 us) and emits aiv_prologue.
    rms_spec = VectorNormKernelSpec(variant="rmsnorm", rows=1, width=2048)
    rms_op = _vec_op("torch_npu.npu_rms_norm", "torch_npu.npu_rms_norm", rms_spec, family="rmsnorm")
    rms_prog = VECTOR_DESCRIPTOR.kernel.build_program(rms_op, hw_a5)
    assert rms_prog.floor.minimum_ms == pytest.approx(floors_a5["norm"])
    prologues = [stage for stage in rms_prog.stages if stage.stage_id == "aiv_prologue"]
    assert len(prologues) == 1 and prologues[0].latency_ms > 0.0
    assert _replay_ms(rms_op, rms_prog, hw_a5) >= floors_a5["norm"]

    # A5 AddRmsNorm also receives the norm invocation floor.
    add_rms_spec = VectorNormKernelSpec(variant="add_rmsnorm", rows=1, width=2048, has_residual_add=True)
    add_rms_op = _vec_op(symbols.AddRmsNorm, symbols.AddRmsNorm, add_rms_spec, family="add_rmsnorm")
    add_rms_prog = VECTOR_DESCRIPTOR.kernel.build_program(add_rms_op, hw_a5)
    assert add_rms_prog.floor.minimum_ms == pytest.approx(floors_a5["norm"])

    # A3 _flat_stream preserves sealed P15 aiv_first_issue_ns (~1.73 us) rather than dropping to 0.0.
    kv_spec = VectorNormKernelSpec(
        variant="pointwise_alu", rows=1, width=128,
        input_dtype=DTypeCode.FP32, output_dtype=DTypeCode.FP32,
        kv_pointwise_kind=Slot.of("add_offset"),
    )
    kv_op = _vec_op(symbols.Add, symbols.Add, kv_spec, family="vector")
    kv_prog = VECTOR_DESCRIPTOR.kernel.build_program(kv_op, hw_a3)
    expected_a3_issue_ms = hw_a3.primitive_band("P15_rts_stars", "aiv_first_issue_ns").value / 1_000_000
    assert kv_prog.floor.minimum_ms == pytest.approx(expected_a3_issue_ms)
    assert kv_prog.floor.minimum_ms > 0.0


@pytest.mark.parametrize("dtype", [DTypeCode.FP8_E4M3, DTypeCode.FP4_E2M1])
@pytest.mark.parametrize(("payload_local", "scale_local"), [(False, False), (False, True), (True, False), (True, True)])
def test_mx_quant_writes_only_materialized_planes(
    hw_a5: ResolvedHardwareEnv, dtype: DTypeCode, payload_local: bool, scale_local: bool,
) -> None:
    rows, width = 3, 65
    size = rows * (width if dtype == DTypeCode.FP8_E4M3 else ceil(width / 2))
    # Three real 32-element groups use two E8M0 pairs per row. The same
    # scale plane is described by both payload metadata and an output port.
    plane = ScalePlane("e8m0_block1x32", DTypeCode.FP8_E8M0, "pair", (rows, 2, 2), rows * 4, 32)
    payload = TensorPortContract(
        "payload", "ND", dtype, (rows, width), (rows, width), size, size,
        scales=plane, producer_op_id="quant", onchip_ub_resident=payload_local,
    )
    scales = TensorPortContract(
        "activation_scales", "ND", DTypeCode.FP8_E8M0, plane.shape, plane.shape,
        plane.byte_count, plane.byte_count, producer_op_id="quant", onchip_ub_resident=scale_local,
    )
    op = _mx_op(rows, width, output_dtype=dtype, output_ports=(payload, scales))
    leaf = VECTOR_DESCRIPTOR.kernel.build_program(op, hw_a5)
    writes: Counter[str] = Counter()
    for stage in leaf.stages:
        for access in stage.hbm_accesses:
            if access.direction == AccessDirection.WRITE.value:
                writes[stage.stage_id] += access.logical_bytes
    assert writes["out_write"] == (0 if payload_local else size)
    assert writes["scale_write"] == (0 if scale_local else plane.byte_count)
    burst = hw_a5.microarch.value.hbm_burst_granule_bytes
    assert leaf.total_work.hbm_write_bytes == sum(align_up(n, burst) for n in writes.values())
    if not payload_local and not scale_local:
        implicit = _mx_op(rows, width, output_dtype=dtype, output_ports=(payload,))
        assert VECTOR_DESCRIPTOR.kernel.build_program(implicit, hw_a5).total_work == leaf.total_work
