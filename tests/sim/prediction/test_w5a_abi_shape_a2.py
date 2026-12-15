# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Wave I-5 regressions: A2 a2_cann_index int64 embedding, A5 Mul/Add flatten, Dispatch 2D squeeze, Cast/Slice view."""

from __future__ import annotations

import pytest
from mindie_agent.sim.backends.abi_registry import default_abi_registry
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.ir.bindings import (
    DeclaredLaunchPort,
    DeclaredLaunchPortContract,
    DTypeCode,
    ResolvedAbiCapability,
)
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.total_values import EMPTY_SLOT
from mindie_agent.sim.prediction import superkernel_fusion as sk_mod
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.spec.requests import DecodeRequest
from mindie_agent.sim.spec.types import (
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    RuntimeEnv,
    SimulationSpec,
)

pytestmark = pytest.mark.tier0


def _port(name: str, shape: tuple[int, ...], dtype: DTypeCode = DTypeCode.BF16, fmt: str = "ND") -> TensorPortContract:
    return TensorPortContract(name, fmt, dtype, shape, shape, 0, 0)


def test_a2_cann_index_admits_int64_embedding_and_compiles_qwen3_on_a2() -> None:
    spec = SimulationSpec(
        model="qwen3-30b-a3b",
        hardware=HardwareTarget(sku="Ascend910B4", num_devices=1),
        env=RuntimeEnv(cann_version="9.3.0"),
        opt=OptimizationSpec(quant="w8a8"),
        expert=ExpertOverrides(layers=1),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    compiled = compile_logical_step(resolve_step(scenario, DecodeRequest(bs=4, ctx=64)))
    plan = compiled.physical_plan
    emb = [op for _, ops in plan.kernels_by_rank for op in ops if op.abi_binding.implementation_id == "embedding"]
    assert emb
    assert all(op.abi_binding.aclnn_symbol == "aclnnIndex" for op in emb)


def test_a5_mul_flat_handles_b1_broadcast_and_equal_2d_while_a3_unchanged() -> None:
    reg = default_abi_registry()
    a5_mul = next(e for e in reg.lookup("aclnnMul", "A5") if e.entry_id == "a5_cann_mul")
    a3_mul = next(e for e in reg.lookup("aclnnMul", "A3") if e.entry_id == "a3_cann_mul")
    assert a5_mul.launch_ports.present and a3_mul.launch_ports.present

    b1_in, b1_out = a5_mul.launch_ports.value.project((_port("x1", (8, 1)), _port("x2", (8, 2048))), (_port("y", (8, 2048)),))
    assert [p.physical_shape for p in b1_in] == [(8,), (8, 2048)]
    assert [p.physical_shape for p in b1_out] == [(8, 2048)]

    eq_in, eq_out = a5_mul.launch_ports.value.project((_port("x1", (4, 1536)), _port("x2", (4, 1536))), (_port("y", (4, 1536)),))
    assert [p.physical_shape for p in eq_in] == [(6144,), (6144,)]
    assert [p.physical_shape for p in eq_out] == [(4, 1536)]

    a3_in, a3_out = a3_mul.launch_ports.value.project((_port("x1", (8, 1)), _port("x2", (8, 2048))), (_port("y", (8, 2048)),))
    assert [p.physical_shape for p in a3_in] == [(8, 1), (8, 2048)]
    assert [p.physical_shape for p in a3_out] == [(8, 2048)]


def test_a5_ssa_vector_mul_and_adds_flatten_2d_inputs() -> None:
    spec = SimulationSpec(
        model="glm-5.3-flash",
        hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=1),
        opt=OptimizationSpec(quant="w8a8"),
        expert=ExpertOverrides(layers=1),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    compiled = compile_logical_step(resolve_step(scenario, DecodeRequest(bs=4, ctx=64)))
    plan = compiled.physical_plan
    ssa_ops = [
        op for _, ops in plan.kernels_by_rank for op in ops
        if op.abi_binding.implementation_id == "ssa_vector" and op.abi_binding.aclnn_symbol in {"aclnnMul", "aclnnAdds"}
    ]
    assert ssa_ops
    for op in ssa_ops:
        lp_in, lp_out = op.abi_binding.project_launch_ports(op.input_ports, op.output_ports)
        assert len(lp_in[0].physical_shape) == 1
        assert lp_in[0].physical_shape[0] == op.input_ports[0].physical_shape[0] * op.input_ports[0].physical_shape[1]
        assert lp_out[0].physical_shape == op.output_ports[0].physical_shape


def test_dispatch_v2_and_v3_squeeze_leading_singleton_to_2d() -> None:
    reg = default_abi_registry()
    for arch, sym in (("A2", "aclnnMoeDistributeDispatchV2"), ("A3", "aclnnMoeDistributeDispatchV2"), ("A5", "aclnnMoeDistributeDispatchV3")):
        entry = next(e for e in reg.lookup(sym, arch) if e.launch_ports.present)
        in3, out3 = entry.launch_ports.value.project((_port("x", (1, 4, 2048)),), (_port("expand_x", (128, 2048)),))
        assert in3[0].physical_shape == (4, 2048)
        assert out3[0].physical_shape == (128, 2048)
        in2, _ = entry.launch_ports.value.project((_port("x", (4, 2048)),), (_port("expand_x", (128, 2048)),))
        assert in2[0].physical_shape == (4, 2048)


def test_cast_uses_consumer_view_shape_and_preserves_input_dtype() -> None:
    reg = default_abi_registry()
    for arch in ("A2", "A3", "A5"):
        entry = next(e for e in reg.lookup("aclnnCast", arch) if e.launch_ports.present)
        lp_in, lp_out = entry.launch_ports.value.project(
            (_port("x", (1, 192), DTypeCode.FP32),), (_port("y", (1, 128), DTypeCode.BF16),),
        )
        assert lp_in[0].physical_shape == (1, 128)
        assert lp_in[0].dtype is DTypeCode.FP32
        assert lp_out[0].physical_shape == (1, 128)
        assert lp_out[0].dtype is DTypeCode.BF16

    affine_cast = ResolvedAbiCapability(
        "aclnnCast", "aclnnCast", True, EMPTY_SLOT, "aclnn", "auto_default", EMPTY_SLOT,
        device_kernel_expansion=("Cast",),
    )
    a_in, a_out = affine_cast.project_launch_ports(
        (_port("x", (1, 192), DTypeCode.FP32),), (_port("y", (1, 128), DTypeCode.BF16),),
    )
    assert a_in[0].physical_shape == (1, 128) and a_in[0].dtype is DTypeCode.FP32
    assert a_out[0].physical_shape == (1, 128) and a_out[0].dtype is DTypeCode.BF16


def test_slice_views_2d_input_as_3d_when_output_head_dim_divides_width() -> None:
    affine_slice = ResolvedAbiCapability(
        "aclnnInplaceCopy", "aclnnSlice", True, EMPTY_SLOT, "aclnn", "auto_default", EMPTY_SLOT,
        device_kernel_expansion=("Slice",),
    )
    s_in, s_out = affine_slice.project_launch_ports(
        (_port("self", (4, 1280)),), (_port("out", (4, 8, 128)),),
    )
    assert s_in[0].physical_shape == (4, 10, 128)
    assert s_out[0].physical_shape == (4, 8, 128)

    # Non-divisible or 2D->2D remains unchanged.
    keep_in, _ = affine_slice.project_launch_ports((_port("self", (4, 1300)),), (_port("out", (4, 8, 128)),))
    assert keep_in[0].physical_shape == (4, 1300)
    keep2_in, _ = affine_slice.project_launch_ports((_port("self", (4, 3072)),), (_port("out", (4, 1536)),))
    assert keep2_in[0].physical_shape == (4, 3072)


def test_superkernel_fusion_named_constants_and_contract_modes() -> None:
    assert sk_mod._COMM_PAIR_NORM_OFFSETS == (2, 3)
    assert sk_mod._MOE_OPROJ_LOOKAHEAD == 3
    assert sk_mod._PAIR_END_SCAN_WINDOW == 5
    contract = DeclaredLaunchPortContract(
        (DeclaredLaunchPort("x", "", "ND", "@in0_out_shape"),),
        (DeclaredLaunchPort("y", "", "ND", "@0"),),
    )
    ins, outs = contract.project((_port("x", (1, 160), DTypeCode.FP16),), (_port("y", (1, 128), DTypeCode.FP32),))
    assert ins[0].physical_shape == (1, 128) and ins[0].dtype is DTypeCode.FP16
    assert outs[0].physical_shape == (1, 128) and outs[0].dtype is DTypeCode.FP32
