# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed launch bridges and directional operand identity for recurrent leaves."""

from dataclasses import replace
from math import prod
from typing import Literal

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    PortName,
    ResolvedAbiCapability,
    ResolvedHardwareEnv,
    parse_dtype_code,
)
from mindie_agent.sim.ir.leaf_linkage import SpeculativeStepContract, TensorPortContract
from mindie_agent.sim.ir.leaf_program import LeafExecutionProgram
from mindie_agent.sim.ir.leaf_specs import (
    CacheCommitKernelSpec,
    CausalConvParams,
    GdnParams,
    KdaParams,
    LeafKernelSpec,
    RecurrentKernelSpec,
    VectorNormKernelSpec,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalTensorLayout
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.causal_conv import CAUSAL_CONV_DESCRIPTOR
from mindie_agent.sim.prediction.operators.kda import KDA_DESCRIPTOR
from mindie_agent.sim.prediction.operators.linear_attention import LINEAR_ATTENTION_DESCRIPTOR
from mindie_agent.sim.prediction.operators.recurrent import RECURRENT_DESCRIPTOR
from mindie_agent.sim.prediction.operators.triton import TritonKernel
from mindie_agent.sim.prediction.operators.triton.profiles import (
    TritonLaunchGeometry,
    triton_program_for_op,
)
from mindie_agent.sim.schema.common import dtype_bytes

pytestmark = pytest.mark.tier0


@pytest.fixture(scope="module")
def hw() -> ResolvedHardwareEnv:
    return resolve_hardware_env("Ascend950DT_9582")


def _physical(
    family: str, implementation: str, symbol: str, spec: LeafKernelSpec,
    *, launch: str = "aclnn", inputs: tuple[PhysicalTensorLayout, ...] = (),
    outputs: tuple[PhysicalTensorLayout, ...] = (),
) -> PhysicalKernelOp:
    def port(layout: PhysicalTensorLayout) -> TensorPortContract:
        return TensorPortContract(
            layout.name, "ND", layout.dtype, layout.logical_shape, layout.physical_shape,
            layout.payload_bytes, layout.physical_bytes,
        )

    binding = ResolvedAbiCapability(implementation, symbol, True, EMPTY_SLOT, launch, "caller", EMPTY_SLOT)
    return PhysicalKernelOp(
        (0, 0, 0, family), (family,), family, binding, inputs, outputs, spec, 0, EMPTY_SLOT, 0, "eager", (), (),
        input_ports=tuple(map(port, inputs)), output_ports=tuple(map(port, outputs)),
    )


def _tensor(name: str, shape: tuple[int, ...], dtype: str | DTypeCode = DTypeCode.BF16) -> PhysicalTensorLayout:
    dtype_code = parse_dtype_code(dtype)
    size = int(prod(shape) * dtype_bytes(dtype_code.value))
    return PhysicalTensorLayout(name, shape, shape, "ND", dtype_code, size, size)


def _port_bytes(program: LeafExecutionProgram) -> dict[tuple[str, Slot[PortName]], int]:
    traffic: dict[tuple[str, Slot[PortName]], int] = {}
    for stage, repeats in program.stage_runs():
        for access in stage.hbm_accesses:
            key = access.direction, access.operand_port
            traffic[key] = traffic.get(key, 0) + access.logical_bytes * repeats
    return traffic


def test_triton_profile_accepts_default_and_bound_launch_geometry(hw: ResolvedHardwareEnv) -> None:
    kernel = TritonKernel.WRITE_OUTPUT
    op = _physical(
        "recurrent", kernel, kernel, VectorNormKernelSpec(variant="triton", rows=5, width=32),
        launch="triton", inputs=(_tensor("source", (5, 32)), _tensor("query_ends", (1,), "int32")),
        outputs=(_tensor("destination", (5, 32)),),
    )
    leaf = RECURRENT_DESCRIPTOR.kernel
    assert triton_program_for_op(op) == triton_program_for_op(op, TritonLaunchGeometry())
    tiled = triton_program_for_op(op, launch=TritonLaunchGeometry(rows_per_program=2))
    assert tiled.grid_programs == 3
    assert tiled.tail_work.present
    bound_op = replace(op, spec=VectorNormKernelSpec(variant="triton", rows=5, width=32, triton_program=Slot.of(tiled)))
    assert bound_op.kernel_sha256 != op.kernel_sha256
    for candidate in (op, bound_op):
        program = leaf.build_program(candidate, hw)
        assert program.implementation_id == kernel
        assert program.tile_waves
        assert _port_bytes(program)["write", EMPTY_SLOT] == 5 * 32 * 2


@pytest.mark.parametrize(("mode", "variant"), [
    ("varlen", "causal_conv_prefill"),
    ("incremental", "causal_conv_update"),
])
def test_causal_conv_binds_activation_weight_bias_and_state(
    hw: ResolvedHardwareEnv, mode: Literal["varlen", "incremental"],
    variant: Literal["causal_conv_prefill", "causal_conv_update"],
) -> None:
    channels, width = 192, 3
    activation = "x" if mode == "incremental" else "output"
    params = CausalConvParams(channels, width, mode, seq_lengths=(3, 1), state_history_slots=2)
    spec = RecurrentKernelSpec(
        variant=variant, lengths=params.seq_lengths, state_dtype=DTypeCode.BF16, causal_conv=Slot.of(params),
        has_initial_state=(True, False),
    )
    op = _physical(
        "causal_conv", "causal_conv1d_arch35_fn", symbols.CausalConv1d, spec,
        inputs=(_tensor("bias", (channels,)), _tensor("conv_states", (2, 2, channels)),
                _tensor(activation, (4, channels)), _tensor("weight", (width, channels))),
        outputs=(_tensor("conv_state", (2, 2, channels)), _tensor("y", (4, channels))),
    )
    program = CAUSAL_CONV_DESCRIPTOR.kernel.build_program(op, hw)
    row = channels * 2
    # Each of four token blocks loads its own filter. Fn additionally
    # snapshots the warm history and restarts the ring at token 1 and 2.
    fn = mode == "varlen"
    expected = {
        ("read", Slot.of(PortName(activation))): (7 if fn else 4) * row,
        ("read", Slot.of(PortName("weight"))): 4 * width * row,
        ("read", Slot.of(PortName("bias"))): 4 * row,
        ("read", Slot.of(PortName("conv_states"))): (2 if fn else 4) * row,
        ("write", Slot.of(PortName("y"))): 4 * row,
        ("write", Slot.of(PortName("conv_state"))): 4 * row,
    }
    if fn:
        expected["read", EMPTY_SLOT] = 3 * row
        expected["write", EMPTY_SLOT] = 2 * row
    assert _port_bytes(program) == expected
    assert program.total_work.l2_bytes == 3 * (width + 1) * row
    assert program.emitted_ports == op.output_ports
    missing_state_output = replace(op, output_ports=(op.output_ports[-1],))
    program = CAUSAL_CONV_DESCRIPTOR.kernel.build_program(missing_state_output, hw)
    assert _port_bytes(program)["write", EMPTY_SLOT] == (6 if fn else 4) * row


def test_causal_conv_verify_preserves_ring_and_publishes_output_state(hw: ResolvedHardwareEnv) -> None:
    step = SpeculativeStepContract("mtp", "target_verify", 2, 3, 2, 2, 1)
    spec = RecurrentKernelSpec(
        variant="causal_conv_update", lengths=(3, 3), state_dtype=DTypeCode.BF16,
        causal_conv=Slot.of(CausalConvParams(192, 3, has_bias=False, state_history_slots=4)),
        cache_indices=(Slot.of(0), Slot.of(-1)), speculative=Slot.of(step),
    )
    op = _physical(
        "causal_conv", "causal_conv1d_update", symbols.CausalConv1d, spec,
        inputs=(_tensor("conv_states", (2, 4, 192)),), outputs=(_tensor("conv_state", (2, 4, 192)),),
    )
    program = CAUSAL_CONV_DESCRIPTOR.kernel.build_program(op, hw)
    # Arch35 consumes only the two history entries. Three verify tokens
    # replace the dead ring slots directly, with four entries retained.
    assert all(s.stage_id != "state_reload" for s, _ in program.stage_runs())
    traffic = _port_bytes(program)
    assert traffic["read", Slot.of(PortName("conv_states"))] == 2 * 192 * 2
    assert traffic["write", Slot.of(PortName("conv_state"))] == 4 * 192 * 2


@pytest.mark.parametrize(("source", "dest"), [("cache", "packed"), ("packed", "cache")])
def test_causal_conv_state_copy_binds_each_copy_direction(
    hw: ResolvedHardwareEnv, source: str, dest: str,
) -> None:
    spec = CacheCommitKernelSpec(
        variant="conv_state_commit", state_plane="conv_state", tokens=2, row_bytes=64, dest_l2_resident=True,
    )
    op = _physical(
        "causal_conv", "triton_noncontiguous_conv_state_copy", "_copy_conv_state_kernel", spec, launch="triton",
        inputs=(_tensor("cache_indices", (2,), "int32"), _tensor(source, (2, 32))),
        outputs=(_tensor(dest, (2, 32)),),
    )
    program = CAUSAL_CONV_DESCRIPTOR.kernel.build_program(op, hw)
    assert _port_bytes(program) == {
        ("read", Slot.of(PortName(source))): 128,
        ("write", Slot.of(PortName(dest))): 128,
    }
    assert program.memory_delta.hbm_write_bytes == 0
    assert program.memory_delta.l2_hit_bytes >= 128


def test_kda_triton_inverse_binds_operands_and_keeps_dot_spills_unbound(hw: ResolvedHardwareEnv) -> None:
    kernel = "merge_16x16_to_64x64_inverse_kernel_kda"
    op = _physical(
        "kda", kernel, kernel,
        RecurrentKernelSpec(variant="kda_prepare", lengths=(33,), kda=Slot.of(KdaParams(1, 1, 128, 128))),
        launch="triton", inputs=(_tensor("a", (33, 64), "fp32"),), outputs=(_tensor("ai", (33, 64)),),
    )
    arch = replace(hw.microarch.value, has_ub_to_l1=False)
    program = KDA_DESCRIPTOR.kernel.build_program(op, replace(hw, microarch=Slot.of(arch)))
    traffic = _port_bytes(program)
    assert set(traffic) == {
        ("read", Slot.of(PortName("a"))), ("write", Slot.of(PortName("ai"))),
        ("read", EMPTY_SLOT), ("write", EMPTY_SLOT),
    }
    assert traffic["read", Slot.of(PortName("a"))] == 4 * (16 * 16 + 16 * 32 + 1 * 48)
    assert traffic["write", Slot.of(PortName("ai"))] * 2 == traffic["read", Slot.of(PortName("a"))]
    assert program.total_work.total_aic_flops > 0
    assert program.memory_delta.workspace_peak_bytes > 0


def test_kda_native_prefill_runs_prepare_state_and_finalize(hw: ResolvedHardwareEnv) -> None:
    op = _physical(
        "kda", "kda_chunk_fla", "fla_npu_stable::npu_chunk_kda_fwd",
        RecurrentKernelSpec(
            variant="kda_chunk_prefill", lengths=(65, 8), has_initial_state=(True, False),
            kda=Slot.of(KdaParams(2, 2, 128, 128)),
        ), launch="fla_npu",
    )
    program = KDA_DESCRIPTOR.kernel.build_program(op, hw)
    stages = {stage.stage_id for stage, _ in program.stage_runs()}
    assert {"causal_scores", "initial_state_and_snapshot", "publish_state", "finalize_output"} <= stages
    assert program.total_work.total_aic_flops > 0
    assert program.memory_delta.workspace_peak_bytes > 0


@pytest.mark.parametrize(("variant", "implementation", "symbol", "stage_id"), [
    ("gdn_prefill_chunk64", "gdn_prefill_arch35", symbols.ChunkGatedDeltaRuleArch35, "gram_and_qk"),
    ("gdn_decode", "ascend_gdn_decode", symbols.RecurrentGatedDeltaRule, "load_head_inputs"),
])
def test_linear_attention_schedules_native_gdn(
    hw: ResolvedHardwareEnv, variant: Literal["gdn_prefill_chunk64", "gdn_decode"],
    implementation: str, symbol: str, stage_id: str,
) -> None:
    spec = RecurrentKernelSpec(variant=variant, lengths=(2, 1), gdn=Slot.of(GdnParams(1, 1, 1, 128, 128)))
    op = _physical("linear_attention", implementation, symbol, spec)
    program = LINEAR_ATTENTION_DESCRIPTOR.kernel.build_program(op, hw)
    assert any(stage.stage_id == stage_id for stage, _ in program.stage_runs())
    assert program.tile_waves
    assert program.total_work.total_aiv_ops > 0
    assert program.memory_delta.hbm_write_bytes > 0


def test_linear_attention_derives_state_transfer_from_typed_spec_and_ignores_declared_work(hw: ResolvedHardwareEnv) -> None:
    kernel = "_gather_ssm_states_kernel"
    spec = VectorNormKernelSpec(rows=8, width=16, input_dtype=DTypeCode.FP32, output_dtype=DTypeCode.FP32)
    op = _physical("linear_attention", kernel, kernel, spec, launch="triton")
    clean = LINEAR_ATTENTION_DESCRIPTOR.kernel.build_program(op, hw)
    assert not hasattr(op, "declared_work")
    assert clean.total_work.mte2_aiv_bytes == 512.0
    assert clean.total_work.mte3_bytes == 512.0
    assert clean.lineage.theoretical_bound.hbm_floor_us > 0


def test_recurrent_prefill_keeps_wy_and_score_scratch_unbound(hw: ResolvedHardwareEnv) -> None:
    symbol = symbols.ChunkGatedDeltaRuleArch35
    spec = RecurrentKernelSpec(
        variant="gdn_prefill_chunk64", lengths=(2,), gdn=Slot.of(GdnParams(1, 1, 1, 32, 32)),
    )
    op = _physical(
        "recurrent", symbol, symbol, spec,
        inputs=(_tensor("x", (2, 32)),), outputs=(_tensor("y", (2, 32)),),
    )
    program = RECURRENT_DESCRIPTOR.kernel.build_program(op, hw)
    scratch = next(stage for stage in program.stages if stage.stage_id == "reload_chunk_intermediates")
    access, = scratch.hbm_accesses
    assert access.operand_port == EMPTY_SLOT
    assert access.hit_bytes == access.logical_bytes > 0
    assert access.dram_service_bytes == 0
    assert program.total_work.total_aic_flops > 0
