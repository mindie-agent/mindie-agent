# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed work and port contracts for the MC2, vector, and diffusion leaves."""

from dataclasses import replace

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir import ResolvedAbiCapability, ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import DTypeCode, DTypePeakEntry, PortName, ResourceKey
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_specs import (
    DiffusionKernelSpec,
    DiffusionNormRopeParams,
    LeafKernelSpec,
    MoeDispatchKernelSpec,
    VectorNormKernelSpec,
)
from mindie_agent.sim.ir.physical_plan import HcclCommGroup, PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.diffusion import DIFFUSION_DESCRIPTOR
from mindie_agent.sim.prediction.operators.mc2 import MC2_LEAF_DESCRIPTOR
from mindie_agent.sim.prediction.operators.mc2.leaf import Mc2ProtocolDeclaration, native_peer_bytes
from mindie_agent.sim.prediction.operators.vector import VECTOR_DESCRIPTOR

pytestmark = pytest.mark.tier0


@pytest.fixture(scope="module")
def hardware() -> ResolvedHardwareEnv:
    return resolve_hardware_env("Ascend950DT_9582")


def _op(family: str, implementation: str, symbol: str, spec: LeafKernelSpec) -> PhysicalKernelOp:
    binding = ResolvedAbiCapability(implementation, symbol, True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT)
    return PhysicalKernelOp(
        (0, 0, 0, family), (family,), family, binding, (), (), spec, 0, EMPTY_SLOT, 0, "eager", (), (),
    )


@pytest.mark.parametrize(
    ("reverse", "expected"),
    ((False, ((0, 576), (1088, 0))), (True, ((0, 1088), (576, 0)))),
)
def test_mc2_native_peer_bytes_preserve_direction_and_expert_counts(
    reverse: bool, expected: tuple[tuple[int, ...], ...],
) -> None:
    declaration = Mc2ProtocolDeclaration(
        "dispatch", 64, "bf16", 3, 4, 4, 2, source_tokens=Slot.of(3.0), top_k=Slot.of(1),
        route_matrix=((2, 1), (2, 1)), route_reverse=reverse,
    )
    # One 512-byte frame per routed row and two 32-byte status records per peer.
    assert native_peer_bytes(declaration) == expected


def test_mc2_tp_reduction_emits_canonical_precision(hardware: ResolvedHardwareEnv) -> None:
    spec = MoeDispatchKernelSpec(
        variant="mc2_matmul_all_reduce", stage="mc2_gemm", tokens=3, hidden_size=16,
        combine_dtype=DTypeCode.BF16,
    )
    op = _op("mc2_protocol", spec.variant, symbols.MatmulAllReduce, spec)
    tier = hardware.fabric.value.tier("d2d_intra_node").value
    group = HcclCommGroup(
        "tp:mc2_wave", (0, 1), "HCCS", fabric_tier="d2d_intra_node", link_semantics=tier.semantics,
        effective_rank_peak_gbps=tier.aggregate_physical_peak_gbps(2),
    )
    op = replace(
        op,
        abi_binding=replace(op.abi_binding, hccl_expansion_mode=Slot.of("AIV")),
        hccl_group=Slot.of(group),
        input_ports=(
            TensorPortContract("x1", "ND", DTypeCode.BF16, (3, 4), (3, 4), 24, 24),
            TensorPortContract("x2", "ND", DTypeCode.BF16, (4, 16), (4, 16), 128, 128),
        ),
        output_ports=(
            TensorPortContract("y", "ND", DTypeCode.BF16, (3, 16), (3, 16), 96, 96),
        ),
    )
    program = MC2_LEAF_DESCRIPTOR.kernel.build_program(op, hardware)
    stages = {stage.stage_id: stage for stage in program.stages}
    assert stages["matmul_0"].work.aic_flops == (("bf16", 384.0),)
    # AIV orchestrates an atomic GM reduction. Count 48 BF16 bytes on
    # the reduce-scatter half, with no extra vector arithmetic.
    assert not stages["comm_0"].work.aiv_ops_by_dtype
    reduced = sum(d.amount for d in stages["comm_0"].deliveries if d.counter_id == "hccl_reduce_elements")
    assert reduced == 3 * 16 // 2
    atomic = hardware.primitive_band("P04_mte3_store", "atomic_rmw_bytes_per_s").value / 1e3
    cap = next(c for c in stages["comm_0"].caps if c.pipe_name == "hbm_w")
    assert stages["comm_0"].work.hbm_write_bytes / cap.max_rate == pytest.approx(reduced * 2 / atomic)
    assert stages["comm_0"].work.hbm_write_bytes == 96
    ports = [term.fabric.value.port for term in stages["comm_0"].work.extended if term.fabric.present]
    assert ports and {port.direction for port in ports} == {"tx", "rx"}


def test_vector_add_rms_keeps_operand_and_gamma_reload_ports(hardware: ResolvedHardwareEnv) -> None:
    spec = VectorNormKernelSpec(variant="add_rmsnorm", rows=2, width=64)
    op = replace(
        _op("vector", symbols.AddRmsNorm, symbols.AddRmsNorm, spec),
        input_ports=(
            TensorPortContract("x1", "ND", DTypeCode.BF16, (2, 64), (2, 64), 256, 256),
            TensorPortContract("x2", "ND", DTypeCode.BF16, (2, 64), (2, 64), 256, 256),
            TensorPortContract("gamma", "ND", DTypeCode.BF16, (64,), (64,), 128, 128),
        ),
        output_ports=(
            TensorPortContract("y", "ND", DTypeCode.BF16, (2, 64), (2, 64), 256, 256),
            TensorPortContract("residual", "ND", DTypeCode.BF16, (2, 64), (2, 64), 256, 256),
            TensorPortContract("rstd", "ND", DTypeCode.FP32, (2,), (2,), 8, 8),
        ),
    )
    program = VECTOR_DESCRIPTOR.kernel.build_program(op, hardware)
    stages = {stage.stage_id: stage for stage in program.stages}
    assert tuple(access.operand_port.value for access in stages["read"].hbm_accesses) == (
        PortName("x1"), PortName("x2"), PortName("gamma"),
    )
    assert tuple(access.operand_port.value for access in stages["write"].hbm_accesses) == (
        PortName("y"), PortName("residual"), PortName("rstd"),
    )
    reload, = stages["parameter_reload"].hbm_accesses
    assert reload.operand_port == Slot.of(PortName("gamma"))
    assert (reload.hit_bytes, reload.miss_bytes, reload.l2_hits_on_copy_pipe) == (128, 0, True)
    assert program.useful_flops.status == "unobserved"


def test_vector_kv_affine_work_uses_canonical_precision(hardware: ResolvedHardwareEnv) -> None:
    spec = VectorNormKernelSpec(
        variant="pointwise_alu", rows=2, width=8,
        input_dtype=DTypeCode.FP32, output_dtype=DTypeCode.FP32,
        compute_dtype=DTypeCode.FP32, kv_pointwise_kind=Slot.of("add_offset"),
    )
    op = _op("vector", symbols.Add, symbols.Add, spec)
    program = VECTOR_DESCRIPTOR.kernel.build_program(op, hardware)
    assert program.total_work.aiv_ops_by_dtype == (("fp32", 16),)
    assert program.useful_flops.value == (("fp32", 16),)


def test_diffusion_norm_rope_uses_bound_ports_and_native_fp8_rate(hardware: ResolvedHardwareEnv) -> None:
    spec = DiffusionKernelSpec(
        variant="norm_rope_concat", dtype=DTypeCode.FP8_E4M3, output_dtype=DTypeCode.BF16,
        norm_rope=Slot.of(DiffusionNormRopeParams(1, 2, 64, 4, rope_axes=(32,))),
    )
    op = replace(
        _op("diffusion", "mindie_sd_norm_rope_concat", "RmsNormRopeConcatFused", spec),
        input_ports=(TensorPortContract("qkv", "ND", DTypeCode.FP8_E4M3, (4, 384), (4, 384), 1536, 1536),),
        output_ports=(TensorPortContract("qkv_out", "ND", DTypeCode.BF16, (4, 384), (4, 384), 3072, 3072),),
    )
    kernel = DIFFUSION_DESCRIPTOR.kernel
    with pytest.raises(ValueError, match="diffusion_vector_precision_unsupported:A5:fp8_e4m3"):
        kernel.build_program(op, hardware)
    hardware = replace(
        hardware, vector_peak_entries=(
            *hardware.vector_peak_entries, DTypePeakEntry(ResourceKey("fp8_e4m3"), 10.0),
        ),
    )
    program = kernel.build_program(op, hardware)
    rotation, = (stage for stage in program.stages if stage.stage_id == "rotate_qk")
    assert rotation.work.aiv_ops_by_dtype == (("fp8_e4m3", 1536),)
    assert program.emitted_ports == op.output_ports
    assert (program.total_work.hbm_read_bytes, program.total_work.hbm_write_bytes) == (1536, 3072)
