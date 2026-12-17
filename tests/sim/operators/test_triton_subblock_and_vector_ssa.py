# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock tests for Triton over-UB subblock spill, buffer policy, and vector SSA/Triton dispatch."""

from __future__ import annotations

from dataclasses import replace
from math import ceil, prod

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.cann_abi import parse_cann_version
from mindie_agent.contracts.stage_e_admission import StackReleasePin
from mindie_agent.sim.hub.evaluator import _typed_engine, leaf_occurrence
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.lowering.kernel_spec import bind_triton_profile
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    ModelingError,
    ResolvedAbiCapability,
    ResolvedHardwareEnv,
    parse_dtype_code,
)
from mindie_agent.sim.ir.domain_types import SealedStackState
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    MoeRoutingKernelSpec,
    RecurrentKernelSpec,
    TritonDot,
    TritonProgramSpec,
    TritonProgramWork,
    TritonTransfer,
    VectorNormKernelSpec,
)
from mindie_agent.sim.ir.memory_ledger import LeafCapacityError
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalTensorLayout
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.attention import ATTENTION_LEAF_DESCRIPTOR
from mindie_agent.sim.prediction.operators.moe_routing.leaf import MOE_ROUTING_DESCRIPTOR
from mindie_agent.sim.prediction.operators.recurrent import RECURRENT_DESCRIPTOR
from mindie_agent.sim.prediction.operators.rotary import ROTARY_DESCRIPTOR
from mindie_agent.sim.prediction.operators.triton import (
    ATTENTION_TRITON_KERNELS,
    MOE_ROUTING_TRITON_KERNELS,
    RECURRENT_TRITON_KERNELS,
    ROTARY_TRITON_KERNELS,
    TRITON_BUFFER_FEATURE_FLAGS,
    VECTOR_TRITON_KERNELS,
    TritonKernel,
    evaluate_triton_program,
    profile_triton_kernel,
    resolve_triton_buffers,
    triton_program_for_op,
)
from mindie_agent.sim.prediction.operators.triton.profiles import RopeGeometry
from mindie_agent.sim.prediction.operators.vector import VECTOR_DESCRIPTOR
from mindie_agent.sim.prediction.runtime.leaf_lowering import lower_leaf_program
from mindie_agent.sim.schema.common import dtype_bytes
from scripts.ci.check_sim_abi_leaf_closure import triton_witness

pytestmark = pytest.mark.tier0

_SKUS = ("Ascend950DT_9582", "Ascend910_9382", "Ascend910B4")


@pytest.fixture(scope="module")
def hw_a5() -> ResolvedHardwareEnv:
    return resolve_hardware_env("Ascend950DT_9582")


def _tensor(name: str, shape: tuple[int, ...], dtype: str | DTypeCode = DTypeCode.BF16) -> PhysicalTensorLayout:
    code = parse_dtype_code(dtype)
    size = ceil(prod(shape) * dtype_bytes(code.value))
    return PhysicalTensorLayout(name, shape, shape, "ND", code, size, size)


def _port(layout: PhysicalTensorLayout) -> TensorPortContract:
    return TensorPortContract(
        layout.name, "ND", layout.dtype, layout.logical_shape, layout.physical_shape,
        layout.payload_bytes, layout.physical_bytes,
    )


def _vector_op(
    implementation: str,
    symbol: str,
    spec: VectorNormKernelSpec,
    *,
    family: str = "vector",
    inputs: tuple[PhysicalTensorLayout, ...] = (),
    outputs: tuple[PhysicalTensorLayout, ...] = (),
    launch: str = "aclnn",
    flags: frozenset[str] = frozenset(),
) -> PhysicalKernelOp:
    binding = ResolvedAbiCapability(
        implementation, symbol, True, EMPTY_SLOT, launch, "caller", EMPTY_SLOT,
        active_feature_flags=flags,
    )
    return PhysicalKernelOp(
        (0, 0, 0, f"vec.{implementation}"), (f"vec.{implementation}",), family, binding,
        inputs, outputs, spec, 0, EMPTY_SLOT, 0, "eager", (), (),
        input_ports=tuple(_port(item) for item in inputs),
        output_ports=tuple(_port(item) for item in outputs),
    )


def _replay_duration_ms(op: PhysicalKernelOp, program: LeafExecutionProgram, hw: ResolvedHardwareEnv) -> float:
    engine = _typed_engine(hw, (op,))
    lowered = lower_leaf_program(program, hw)
    done = lowered.start(engine, "triton_test", engine.submit("ready"))
    engine.advance()
    assert done.time is not None
    return done.time


@pytest.mark.parametrize("sku", _SKUS)
def test_triton_over_ub_subblocks_with_monotonic_spill_and_overhead(sku: str) -> None:
    hw = resolve_hardware_env(sku)
    arch = hw.microarch.value
    # Pure SIMD Triton programs receive full arch.ub_bytes (248 KiB on A5; no SIMT carveout).
    available = arch.ub_bytes
    base_work = TritonProgramWork(
        reads=(TritonTransfer(1, 4096),),
        writes=(TritonTransfer(1, 4096),),
        vector_ops=4096,
        ub_working_bytes=available,
    )
    fit = evaluate_triton_program(TritonProgramSpec("triton_subblock_test", 4, base_work), hw)
    assert fit.memory_delta.ub_peak_bytes == available
    assert fit.memory_delta.workspace_peak_bytes == 0
    assert not any("ub_spill" in stage.stage_id for stage, _ in fit.stage_runs())

    over_sizes = (available + 4096, 2 * available + 4096, 3 * available + 4096)
    programs = [
        evaluate_triton_program(
            TritonProgramSpec("triton_subblock_test", 4, replace(base_work, ub_working_bytes=size)),
            hw,
        )
        for size in over_sizes
    ]
    prev_mte2 = fit.total_work.mte2_aiv_bytes
    prev_mte3 = fit.total_work.mte3_bytes
    prev_hbm_r = fit.total_work.hbm_read_bytes
    prev_hbm_w = fit.total_work.hbm_write_bytes
    prev_ws = fit.memory_delta.workspace_peak_bytes
    prev_sched_ms = 0.0
    for size, prog in zip(over_sizes, programs, strict=True):
        assert prog.memory_delta.ub_peak_bytes == available
        stages = {stage.stage_id: stage for stage, _ in prog.stage_runs()}
        assert "wave0_ub_spill" in stages
        assert "wave0_ub_reload" in stages
        assert "wave0_ub_subblock_schedule" in stages
        sched_ms = stages["wave0_ub_subblock_schedule"].latency_ms
        assert prog.total_work.mte2_aiv_bytes > prev_mte2
        assert prog.total_work.mte3_bytes > prev_mte3
        assert prog.total_work.hbm_read_bytes > prev_hbm_r
        assert prog.total_work.hbm_write_bytes > prev_hbm_w
        assert prog.memory_delta.workspace_peak_bytes == (size - available) * 4 > prev_ws
        assert sched_ms > prev_sched_ms
        if "ub_read_bytes" in dict(arch.pipe_rates_per_s):
            ext = {(t.pipe, t.unit): t.amount for t in prog.total_work.extended}
            assert ext["ub_read_bytes", "bytes"] == (size - available) * 4
            assert ext["ub_write_bytes", "bytes"] == (size - available) * 4
        prev_mte2 = prog.total_work.mte2_aiv_bytes
        prev_mte3 = prog.total_work.mte3_bytes
        prev_hbm_r = prog.total_work.hbm_read_bytes
        prev_hbm_w = prog.total_work.hbm_write_bytes
        prev_ws = prog.memory_delta.workspace_peak_bytes
        prev_sched_ms = sched_ms

    # Hardware Cube L1/L0 capacity limits still fail closed with LeafCapacityError.
    huge_dot = TritonDot(1024, 1024, 1024, DTypeCode.BF16)
    with pytest.raises(LeafCapacityError, match="triton_dot_capacity_exceeded"):
        evaluate_triton_program(
            TritonProgramSpec("triton_dot_overflow", 1, TritonProgramWork(dots=(huge_dot,), ub_working_bytes=4096)),
            hw,
        )


def test_triton_under_ub_has_zero_subblock_overhead_exact_parity(hw_a5: ResolvedHardwareEnv) -> None:
    rope = profile_triton_kernel(TritonKernel.ROPE, RopeGeometry(4, 8, 2, 128, 64)).program
    split = profile_triton_kernel(TritonKernel.SPLIT_QKV, RopeGeometry(4, 8, 2, 128, 64)).program
    for spec in (rope, split):
        program = evaluate_triton_program(spec, hw_a5)
        stage_ids = {stage.stage_id for stage, _ in program.stage_runs()}
        assert not any(token in stage_id for stage_id in stage_ids for token in ("ub_spill", "ub_reload", "ub_subblock"))
        assert program.total_work.extended == ()
        assert program.memory_delta.workspace_peak_bytes == 0
        effective_buffers = resolve_triton_buffers(spec, hw_a5)
        expected_ub = spec.work.ub_working_bytes + (effective_buffers - 1) * spec.work.buffered_bytes
        assert program.memory_delta.ub_peak_bytes == expected_ub
        # Non-persistent STARS program waves execute sequentially per core without cross-wave ping-pong.
        assert all(wave.slots_depth == 1 for wave in program.tile_waves)


def test_triton_buffers_compiler_policy_controls_ub_and_wave_overlap(hw_a5: ResolvedHardwareEnv) -> None:
    arch = hw_a5.microarch.value
    available = arch.ub_bytes
    hw_a2 = resolve_hardware_env("Ascend910B4")
    grid = arch.aiv_count * 4
    work = TritonProgramWork(
        reads=(TritonTransfer(1, 32768),),
        writes=(TritonTransfer(1, 32768),),
        vector_ops=65536,
        ub_working_bytes=98304,
        buffered_bytes=65536,
    )
    spec_buf1 = TritonProgramSpec("triton_buf_policy_kernel", grid, work, buffers=1)
    spec_buf2 = TritonProgramSpec("triton_buf_policy_kernel", grid, work, buffers=2)

    # 1. triton-ascend@v3.6.0 enables depth-2 multibuffering by default on A5 CANN >= 9.0,
    #    while A2 honors spec.buffers unless upgraded by IDEAL_TARGET.
    assert resolve_triton_buffers(spec_buf1, hw_a5) == 2
    assert resolve_triton_buffers(spec_buf2, hw_a5) == 2
    assert resolve_triton_buffers(spec_buf1, hw_a2) == 1
    assert resolve_triton_buffers(spec_buf2, hw_a2) == 2

    # 2. Legacy CANN 8.5 clamps double-buffering down to single-buffer.
    hw_cann85 = replace(
        hw_a5,
        runtime_env=Slot.of(replace(hw_a5.runtime_env.value, cann_version=parse_cann_version("8.5"))),
    )
    assert resolve_triton_buffers(spec_buf2, hw_cann85) == 1
    prog_cann85 = evaluate_triton_program(spec_buf2, hw_cann85)
    prog_cann93 = evaluate_triton_program(spec_buf2, hw_a5)
    assert prog_cann85.memory_delta.ub_peak_bytes == work.ub_working_bytes
    assert prog_cann93.memory_delta.ub_peak_bytes == work.ub_working_bytes + work.buffered_bytes
    assert prog_cann85.tile_waves[0].slots_depth == 1
    assert prog_cann93.tile_waves[0].slots_depth == 1

    # 3. SealedStackState IDEAL_TARGET upgrades buffered A2 spec from 1 -> 2 slots;
    #    non-persistent waves remain serialized (slots_depth == 1).
    ideal_stack = SealedStackState(stack_revision=Slot.of(StackReleasePin.IDEAL_TARGET))
    assert resolve_triton_buffers(spec_buf1, hw_a2, stack=ideal_stack) == 2
    assert resolve_triton_buffers(spec_buf1, hw_a5, stack=ideal_stack) == 2
    prog_ideal = evaluate_triton_program(spec_buf1, hw_a5, stack=ideal_stack)
    assert prog_ideal.tile_waves[0].slots_depth == 1
    assert prog_ideal.memory_delta.ub_peak_bytes == work.ub_working_bytes + work.buffered_bytes

    # 4. Feature flags override explicitly and reject conflicting declarations.
    op_single = _vector_op(
        "triton_buf_policy_kernel", "triton_buf_policy_kernel", VectorNormKernelSpec(rows=grid, width=64),
        launch="triton", flags=frozenset({"triton_single_buffer"}),
    )
    op_double = replace(
        op_single, abi_binding=replace(op_single.abi_binding, active_feature_flags=frozenset({"triton_double_buffer"})),
    )
    op_conflict = replace(
        op_single,
        abi_binding=replace(
            op_single.abi_binding,
            active_feature_flags=frozenset({"triton_single_buffer", "triton_double_buffer"}),
        ),
    )
    assert resolve_triton_buffers(spec_buf2, hw_a5, op=op_single) == 1
    assert resolve_triton_buffers(spec_buf1, hw_a5, op=op_double) == 2
    with pytest.raises(ModelingError, match="triton_conflicting_buffer_policy"):
        resolve_triton_buffers(spec_buf1, hw_a5, op=op_conflict)

    # 5. Intra-program multibuffering does not invent phantom cross-wave overlap on non-persistent STARS grids.
    single_ms = _replay_duration_ms(op_single, prog_cann85, hw_a5)
    double_ms = _replay_duration_ms(op_double, prog_cann93, hw_a5)
    assert single_ms > 0.0
    assert double_ms == pytest.approx(single_ms)

    # 6. Over-UB multibuffering degrades 2 -> 1 with zero spill before subblock spilling single-buffer overflow.
    tight_work = replace(work, ub_working_bytes=available - 4096, buffered_bytes=32768)
    tight_single = evaluate_triton_program(TritonProgramSpec("tight_buf", 2, tight_work, buffers=1), hw_a5)
    tight_double = evaluate_triton_program(TritonProgramSpec("tight_buf", 2, tight_work, buffers=2), hw_a5)
    assert tight_single.memory_delta.workspace_peak_bytes == 0
    assert tight_double.memory_delta.workspace_peak_bytes == 0
    assert tight_double.memory_delta.ub_peak_bytes == tight_work.ub_working_bytes
    assert tight_double.total_work.mte3_bytes == tight_single.total_work.mte3_bytes

    over_work = replace(work, ub_working_bytes=available + 4096, buffered_bytes=32768)
    over_double = evaluate_triton_program(TritonProgramSpec("tight_buf", 2, over_work, buffers=2), hw_a5)
    assert over_double.memory_delta.ub_peak_bytes == available
    assert over_double.memory_delta.workspace_peak_bytes == 4096 * 2
    assert over_double.total_work.mte3_bytes > tight_single.total_work.mte3_bytes


def test_vector_leaf_evaluates_small_aclnn_ops_via_ssa_without_declared_work(hw_a5: ResolvedHardwareEnv) -> None:
    leaf = VECTOR_DESCRIPTOR.kernel
    shape = (4, 2048)
    n = prod(shape)
    x = _tensor("x", shape, DTypeCode.BF16)
    y = _tensor("y", shape, DTypeCode.BF16)
    out = _tensor("out", shape, DTypeCode.BF16)

    # Add: binary ALU via VectorSemantics SSA with zero declared_work.
    add_op = _vector_op(
        symbols.Add, symbols.Add,
        VectorNormKernelSpec(variant="pointwise_alu", rows=4, width=2048),
        inputs=(x, y), outputs=(out,),
    )
    add_prog = leaf.build_program(add_op, hw_a5)
    assert add_prog.total_work.total_aiv_ops == n
    assert add_prog.total_work.hbm_read_bytes == x.physical_bytes + y.physical_bytes
    assert add_prog.total_work.hbm_write_bytes == out.physical_bytes

    # Mul with broadcast operand (4, 2048) * (4, 1).
    scale = _tensor("scale", (4, 1), DTypeCode.BF16)
    mul_op = _vector_op(
        symbols.Mul, symbols.Mul,
        VectorNormKernelSpec(variant="pointwise_alu", rows=4, width=2048),
        inputs=(x, scale), outputs=(out,),
    )
    mul_prog = leaf.build_program(mul_op, hw_a5)
    assert mul_prog.total_work.total_aiv_ops == n
    assert mul_prog.total_work.hbm_read_bytes < x.physical_bytes + y.physical_bytes
    assert mul_prog.total_work.hbm_write_bytes == out.physical_bytes

    # Sigmoid: unary SFU via VectorSemantics SSA (slower P08 SFU service rate than P07 ALU).
    sig_op = _vector_op(
        symbols.Sigmoid, symbols.Sigmoid,
        VectorNormKernelSpec(variant="pointwise_activation", rows=4, width=2048),
        inputs=(x,), outputs=(out,),
    )
    sig_prog = leaf.build_program(sig_op, hw_a5)
    assert sig_prog.total_work.total_aiv_ops == n
    assert sig_prog.total_work.hbm_read_bytes == x.physical_bytes
    assert sig_prog.lineage.theoretical_bound.compute_floor_us > add_prog.lineage.theoretical_bound.compute_floor_us

    # IndexSelect: reads ONLY gathered rows + indices (never the entire 1024-row source table).
    table = _tensor("table", (1024, 2048), DTypeCode.BF16)
    indices = _tensor("indices", (4,), DTypeCode.INT32)
    idx_op = _vector_op(
        symbols.IndexSelect, symbols.IndexSelect,
        VectorNormKernelSpec(variant="indexed_gather", rows=4, width=2048),
        inputs=(table, indices), outputs=(out,),
    )
    idx_prog = leaf.build_program(idx_op, hw_a5)
    assert idx_prog.total_work.total_aiv_ops == 4
    assert idx_prog.total_work.hbm_read_bytes < table.physical_bytes // 100
    assert idx_prog.total_work.hbm_read_bytes >= out.physical_bytes + indices.physical_bytes
    assert idx_prog.total_work.hbm_write_bytes == out.physical_bytes

    # Fill / InplaceZero: write-only (zero HBM reads).
    fill_op = _vector_op(
        symbols.InplaceZero, symbols.InplaceZero,
        VectorNormKernelSpec(variant="tensor_fill", rows=4, width=2048),
        inputs=(), outputs=(out,),
    )
    fill_prog = leaf.build_program(fill_op, hw_a5)
    assert fill_prog.total_work.hbm_read_bytes == 0
    assert fill_prog.total_work.hbm_write_bytes == out.physical_bytes
    assert fill_prog.total_work.total_aiv_ops == n

    # Cast: BF16 -> FP32 via vector_cast SSA.
    out_fp32 = _tensor("out", shape, DTypeCode.FP32)
    cast_op = _vector_op(
        symbols.Cast, symbols.Cast,
        VectorNormKernelSpec(variant="cast", rows=4, width=2048, input_dtype=DTypeCode.BF16, output_dtype=DTypeCode.FP32),
        inputs=(x,), outputs=(out_fp32,),
    )
    cast_prog = leaf.build_program(cast_op, hw_a5)
    assert cast_prog.total_work.total_aiv_ops == n
    assert cast_prog.total_work.hbm_read_bytes == x.physical_bytes
    assert cast_prog.total_work.hbm_write_bytes == out_fp32.physical_bytes

    # Copy / Slice: lowers cleanly onto coupled AffineTransfer without declared_work.
    copy_op = _vector_op(
        symbols.InplaceCopy, symbols.InplaceCopy,
        VectorNormKernelSpec(variant="tensor_move", rows=4, width=2048),
        inputs=(x,), outputs=(out,),
    )
    copy_prog = leaf.build_program(copy_op, hw_a5)
    assert len(copy_prog.stages) == 1 and copy_prog.stages[0].stage_id == "transfer"
    assert copy_prog.total_work.hbm_read_bytes == x.physical_bytes
    assert copy_prog.total_work.hbm_write_bytes == out.physical_bytes


@pytest.mark.parametrize("kernel", sorted(VECTOR_TRITON_KERNELS, key=lambda item: item.value))
def test_vector_leaf_delegates_triton_program_and_seven_vector_triton_ops(
    hw_a5: ResolvedHardwareEnv, kernel: TritonKernel,
) -> None:
    op, _ = triton_witness(kernel)
    triton_spec = triton_program_for_op(op)
    expected = evaluate_triton_program(triton_spec, hw_a5, op=op)

    # 1. Pre-attached triton_program on VectorNormKernelSpec delegates cleanly.
    attached = replace(op, spec=replace(op.spec, triton_program=Slot.of(triton_spec)))
    via_attached = VECTOR_DESCRIPTOR.kernel.build_program(attached, hw_a5)
    assert via_attached == expected
    assert via_attached.tile_waves
    assert via_attached.total_work.hbm_read_bytes > 0
    assert via_attached.total_work.hbm_write_bytes > 0

    # 2. Unattached vector Triton op derives profile and matches evaluate_triton_program identically.
    via_unattached = VECTOR_DESCRIPTOR.kernel.build_program(op, hw_a5)
    assert via_unattached == expected

    # 3. Sub-Wave C2b retired the legacy 'triton' pseudo-family and transferred ownership to vector.
    registry = DefaultLeafFamilyRegistry()
    assert not registry.descriptor_for_family("triton").found
    assert kernel.value in VECTOR_DESCRIPTOR.owned_implementation_ids
    assert VECTOR_DESCRIPTOR.declared_feature_flags >= TRITON_BUFFER_FEATURE_FLAGS
    routed = leaf_occurrence(op, registry)
    assert routed.family == "vector"
    assert registry.lookup(routed) is VECTOR_DESCRIPTOR


def test_c2b_triton_domain_partition_owns_all_kernels_and_typed_domain_specs(
    hw_a5: ResolvedHardwareEnv,
) -> None:
    registry = DefaultLeafFamilyRegistry()
    assert not registry.descriptor_for_family("triton").found
    partitions = (
        ("vector", VECTOR_DESCRIPTOR, VECTOR_TRITON_KERNELS),
        ("rotary", ROTARY_DESCRIPTOR, ROTARY_TRITON_KERNELS),
        ("moe_routing", MOE_ROUTING_DESCRIPTOR, MOE_ROUTING_TRITON_KERNELS),
        ("attention", ATTENTION_LEAF_DESCRIPTOR, ATTENTION_TRITON_KERNELS),
        ("recurrent", RECURRENT_DESCRIPTOR, RECURRENT_TRITON_KERNELS),
    )
    covered: set[TritonKernel] = set()
    for family, descriptor, kernels in partitions:
        assert descriptor.supports_periodic_waves
        assert descriptor.declared_feature_flags >= TRITON_BUFFER_FEATURE_FLAGS
        for kernel in kernels:
            assert kernel not in covered
            covered.add(kernel)
            assert kernel.value in descriptor.owned_implementation_ids
            op, source = triton_witness(kernel)
            routed = leaf_occurrence(bind_triton_profile(op, source), registry)
            assert routed.family == family
            assert registry.lookup(routed).family_name == family
            program = registry.lookup(routed).kernel.build_program(routed, hw_a5)
            assert program.family == family
            assert program.tile_waves
            if kernel != TritonKernel.SPLIT_QKVZBA:
                unbound = leaf_occurrence(op, registry)
                assert registry.lookup(unbound).kernel.build_program(unbound, hw_a5) == program
    assert covered == set(TritonKernel)

    # Verify domain-typed specs carry triton_program directly without falling back to elementwise_generic.
    domain_spec_cases = (
        (TritonKernel.MAP_EXPERTS, MoeRoutingKernelSpec(tokens=17)),
        (TritonKernel.FUSED_MERGE, AttentionKernelSpec(query_tokens=3)),
        (TritonKernel.PREPARE_GDN, RecurrentKernelSpec(lengths=(3,))),
    )
    for kernel, domain_spec in domain_spec_cases:
        op, _ = triton_witness(kernel)
        routed = leaf_occurrence(op, registry)
        program_spec = triton_program_for_op(routed)
        typed_op = replace(routed, spec=replace(domain_spec, triton_program=Slot.of(program_spec)))
        program = registry.lookup(typed_op).kernel.build_program(typed_op, hw_a5)
        assert program == evaluate_triton_program(program_spec, hw_a5, op=typed_op)


def test_vector_small_aclnn_slices_fused_inputs_and_preserves_broadcasts(hw_a5: ResolvedHardwareEnv) -> None:
    leaf = VECTOR_DESCRIPTOR.kernel

    # 1. GLM-5.3-Flash linear_beta_sigmoid: fused QKVZBA input (244, 24896) BF16 -> output (244, 64) FP32.
    fused_qkvzba = _tensor("output", (244, 24896), DTypeCode.BF16)
    beta_out = _tensor("output", (244, 64), DTypeCode.FP32)
    sig_op = _vector_op(
        symbols.Sigmoid, symbols.Sigmoid,
        VectorNormKernelSpec(variant="pointwise_activation", rows=244, width=64, output_dtype=DTypeCode.FP32),
        family="sigmoid", inputs=(fused_qkvzba,), outputs=(beta_out,),
    )
    sig_prog = leaf.build_program(sig_op, hw_a5)
    expected_read = 244 * 64 * 2
    assert sig_prog.total_work.hbm_read_bytes == expected_read
    assert sig_prog.total_work.hbm_write_bytes == beta_out.physical_bytes
    assert sig_prog.memory_delta.ub_peak_bytes < fused_qkvzba.physical_bytes // 100

    # 2. Gemma-4-31b SwiGLU aclnnMul: one exact input (1, 21504) + one oversized fused input (1, 43008).
    exact_half = _tensor("gate", (1, 21504), DTypeCode.BF16)
    fused_gate_up = _tensor("gate_up", (1, 43008), DTypeCode.BF16)
    mul_out = _tensor("out", (1, 21504), DTypeCode.BF16)
    mul_op = _vector_op(
        symbols.Mul, symbols.Mul,
        VectorNormKernelSpec(variant="pointwise_alu", rows=1, width=21504),
        family="elementwise", inputs=(exact_half, fused_gate_up), outputs=(mul_out,),
    )
    mul_prog = leaf.build_program(mul_op, hw_a5)
    assert mul_prog.total_work.hbm_read_bytes == 2 * exact_half.physical_bytes
    assert mul_prog.total_work.hbm_write_bytes == mul_out.physical_bytes

    # 3. Smaller broadcast input (4, 1) -> (4, 2048) MUST NOT be inflated to output shape.
    full_in = _tensor("x", (4, 2048), DTypeCode.BF16)
    bcast_in = _tensor("scale", (4, 1), DTypeCode.BF16)
    bcast_out = _tensor("y", (4, 2048), DTypeCode.BF16)
    bcast_op = _vector_op(
        symbols.Mul, symbols.Mul,
        VectorNormKernelSpec(variant="pointwise_alu", rows=4, width=2048),
        family="elementwise", inputs=(full_in, bcast_in), outputs=(bcast_out,),
    )
    bcast_prog = leaf.build_program(bcast_op, hw_a5)
    read_logical = sum(
        access.logical_bytes
        for stage, count in bcast_prog.stage_runs()
        for access in stage.hbm_accesses
        if access.direction == "read"
        for _ in range(count)
    )
    assert read_logical == full_in.physical_bytes + bcast_in.physical_bytes
    assert bcast_prog.total_work.hbm_write_bytes == bcast_out.physical_bytes


def test_vector_gather_dtype_mismatch_and_one_port_index_select(hw_a5: ResolvedHardwareEnv) -> None:
    leaf = VECTOR_DESCRIPTOR.kernel

    # 1. aclnnGatherV2 with BF16 dependency input port and FP32 output port preserves full FP32 write width.
    dep_bf16 = _tensor("output", (64, 10240), DTypeCode.BF16)
    state_fp32 = _tensor("initial_state", (1, 48, 128, 128), DTypeCode.FP32)
    gather_op = _vector_op(
        symbols.GatherV2, symbols.GatherV2,
        VectorNormKernelSpec(
            variant="indexed_gather", rows=6144, width=128,
            input_dtype=DTypeCode.BF16, output_dtype=DTypeCode.FP32,
        ),
        family="state_gather", inputs=(dep_bf16,), outputs=(state_fp32,),
    )
    gather_prog = leaf.build_program(gather_op, hw_a5)
    assert gather_prog.total_work.hbm_write_bytes == state_fp32.physical_bytes
    assert gather_prog.total_work.hbm_read_bytes >= state_fp32.physical_bytes + 6144 * 4
    assert gather_prog.total_work.total_aiv_ops == 6144

    # 2. 1-port aclnnIndexSelect (select_hidden) synthesizes missing index read and AIV address ops.
    hidden_table = _tensor("norm", (256, 4096), DTypeCode.BF16)
    selected = _tensor("output", (1, 4096), DTypeCode.BF16)
    select_op = _vector_op(
        symbols.IndexSelect, symbols.IndexSelect,
        VectorNormKernelSpec(variant="tensor_select", rows=1, width=4096),
        family="tensor_select", inputs=(hidden_table,), outputs=(selected,),
    )
    select_prog = leaf.build_program(select_op, hw_a5)
    assert select_prog.total_work.total_aiv_ops == 1
    assert select_prog.total_work.hbm_read_bytes > selected.physical_bytes
    assert select_prog.total_work.hbm_read_bytes < hidden_table.physical_bytes // 100
    assert select_prog.total_work.hbm_write_bytes == selected.physical_bytes


def test_vector_two_port_inplace_copy_and_cat_pure_moves(hw_a5: ResolvedHardwareEnv) -> None:
    leaf = VECTOR_DESCRIPTOR.kernel

    # 1. 2-port aclnnInplaceCopy (dst_inplace, src): reads src ONCE (zero dst read), zero ALU.
    dst_inplace = _tensor("dst", (1, 64, 48, 128), DTypeCode.BF16)
    src = _tensor("src", (64, 48, 128), DTypeCode.BF16)
    out = _tensor("out", (64, 48, 128), DTypeCode.BF16)
    copy_op = _vector_op(
        symbols.InplaceCopy, symbols.InplaceCopy,
        VectorNormKernelSpec(variant="tensor_move", rows=3072, width=128),
        family="tensor_copy", inputs=(dst_inplace, src), outputs=(out,),
    )
    copy_prog = leaf.build_program(copy_op, hw_a5)
    assert copy_prog.total_work.total_aiv_ops == 0.0
    assert copy_prog.total_work.hbm_read_bytes == src.physical_bytes
    assert copy_prog.total_work.hbm_write_bytes == out.physical_bytes

    # 2. Pure-move aclnnCat (qkv_concatenate): zero ALU, exact port read/write bytes.
    q_part = _tensor("q", (64, 2048), DTypeCode.BF16)
    k_part = _tensor("k", (64, 2048), DTypeCode.BF16)
    v_part = _tensor("v", (64, 6144), DTypeCode.BF16)
    cat_out = _tensor("qkv", (655360,), DTypeCode.BF16)
    cat_op = _vector_op(
        symbols.Cat, symbols.Cat,
        VectorNormKernelSpec(variant="tensor_move", rows=1, width=655360),
        family="tensor_copy", inputs=(q_part, k_part, v_part), outputs=(cat_out,),
    )
    cat_prog = leaf.build_program(cat_op, hw_a5)
    assert cat_prog.total_work.total_aiv_ops == 0.0
    assert cat_prog.total_work.hbm_read_bytes == cat_out.physical_bytes
    assert cat_prog.total_work.hbm_write_bytes == cat_out.physical_bytes

    # 3. aclnnCat with family="tensor_materialization" (kv_c8_pack_concat): also zero ALU.
    kv_x = _tensor("x", (1, 512), DTypeCode.INT8)
    kv_z = _tensor("z", (1, 4), DTypeCode.FP32)
    kv_out = _tensor("out", (1, 528), DTypeCode.INT8)
    pack_op = _vector_op(
        symbols.Cat, symbols.Cat,
        VectorNormKernelSpec(
            variant="tensor_move", rows=1, width=528,
            input_dtype=DTypeCode.INT8, output_dtype=DTypeCode.INT8,
        ),
        family="tensor_materialization", inputs=(kv_x, kv_z), outputs=(kv_out,),
    )
    pack_prog = leaf.build_program(pack_op, hw_a5)
    assert pack_prog.total_work.total_aiv_ops == 0.0
    assert pack_prog.total_work.hbm_write_bytes >= kv_out.physical_bytes
