# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Grouped MoE typed ABI, accounting, and Hub replay regressions."""

from dataclasses import replace
from math import isfinite

import pytest
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.hub.evaluator import evaluate_plan
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir import ResolvedAbiCapability
from mindie_agent.sim.ir.leaf_linkage import RoutingRealizationContract
from mindie_agent.sim.ir.leaf_specs import (
    GroupedMatrixParams,
    MatrixKernelSpec,
    MxQuantEpilogueParams,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.prediction.operators.grouped_moe import GROUPED_MOE_DESCRIPTOR
from mindie_agent.sim.schema.step import StepRequest

_FEATURE = "gmm_swiglu_quant_fusion"
_REGISTRY = DefaultLeafFamilyRegistry((GROUPED_MOE_DESCRIPTOR,))


def _kernel(dtype="bf16", *, fused=False, rows=(8, 0, 8), epilogue=None, group=None):
    if group is None:
        group = GroupedMatrixParams(group_rows=rows, allocated_rows=sum(rows), group_list_type="count")
    spec = MatrixKernelSpec(
        variant="grouped_swiglu_quant" if fused else "grouped_gemm", m=sum(rows), n=64, k=64,
        dtype_a=dtype, dtype_b=dtype, compute_dtype=dtype, grouped=group, mx_quant=epilogue,
        activation_scale_format="fp32" if dtype == "int8" else "",
        weight_scale_format="fp32" if dtype == "int8" else "",
    )
    binding = ResolvedAbiCapability(
        "grouped_matmul_swiglu_quant_v2" if fused else "grouped_gemm",
        "aclnnGroupedMatmulSwigluQuantV2" if fused else "aclnnGroupedMatmulV4",
        True, None, "aclnn", "stack_policy", None,
        active_feature_flags=frozenset({_FEATURE}) if fused else frozenset(),
    )
    return PhysicalKernelOp((0, 0, 0, "grouped"), ("grouped",), "grouped_moe", binding,
                            (), (), spec, 0, None, 0, "eager", (), ())


@pytest.fixture(scope="module")
def pipeline():
    case = compose_case("qwen3-32b", "A3", tp=2, layers=1, prompt_tokens=16, output_tokens=2)
    spine = CanonicalOriginSpine(case, leaf_registry=_REGISTRY)
    request = StepRequest("decode", context=16, scope="model")
    environment = spine.resolve_environment(request)
    graph = spine.build_logical_graph(request, environment)
    plan = spine.compile_physical_plan(graph, environment.hardware)
    return spine, graph, plan, spine._physical[plan.physical_plan_sha256]


def _evaluate(pipeline, kernel, hw):
    spine, graph, plan, execution = pipeline
    plan = replace(plan, hardware_env=hw, kernels_by_rank=((0, (kernel,)),))
    return evaluate_plan(plan, graph, execution.case, execution.rewritten, "model", primitives=spine.primitives,
                         primitive_table=spine.primitive_table, registry=_REGISTRY, lower=spine.lower_kernel).kernels[0]


@pytest.mark.parametrize(("sku", "dtype"), [
    ("Ascend910B4", "bf16"), ("Ascend910_9362", "fp16"), ("Ascend910_9362", "int8"),
    ("Ascend950DT_9582", "fp8"), ("Ascend950DT_9582", "mxfp4"),
])
def test_executed_grouped_matrix_conservation(pipeline, sku, dtype):
    hw = resolve_hardware_env(sku)
    kernel = _kernel(dtype)
    result = _evaluate(pipeline, kernel, hw)
    work = result.issued_work
    assert result.traffic_basis == "executed_leaf"
    assert result.useful_flops == 2 * 16 * 64 * 64
    assert work.total_aic_flops == 2 * 32 * 64 * 64
    assert result.vector_ops == result.link_util == result.link_bytes == 0
    assert result.hbm_write_bytes == work.fixpipe_bytes == 16 * 64 * 2
    assert result.hbm_read_bytes == work.hbm_read_bytes
    assert result.mfu == pytest.approx(result.useful_flops / (
        hw.native_cube_peak_tflops(work.aic_flops[0][0]) * 1e6 * result.duration_us))
    read_us = result.hbm_read_bytes / (hw.microarch.hbm_read_gbps * 1_000)
    write_us = result.hbm_write_bytes / (hw.microarch.hbm_write_gbps * 1_000)
    alpha = hw.microarch.hbm_rw_alpha
    assert result.read_mbu == pytest.approx(read_us / result.duration_us)
    assert result.write_mbu == pytest.approx(write_us / result.duration_us)
    assert result.mbu == pytest.approx(max(read_us + alpha * write_us, write_us + alpha * read_us) / result.duration_us)
    assert 0 < result.l_star_us <= result.duration_us
    assert all(isfinite(value) and 0 <= value <= 1 for value in (result.mfu, result.mbu, result.vec_mfu, result.link_util))


def test_pure_008_fusion_selects_executed_epilogue(pipeline):
    hw = resolve_hardware_env("Ascend910_9362")
    fused = _kernel("int8", fused=True, epilogue=MxQuantEpilogueParams(epilogue_activation="swiglu"))
    unfused = replace(fused, abi_binding=_kernel("int8").abi_binding)
    assert _REGISTRY.feature_owner(_FEATURE) is GROUPED_MOE_DESCRIPTOR
    on = _evaluate(pipeline, fused, hw)
    off = _evaluate(pipeline, unfused, hw)
    assert on.active_feature_flags == {_FEATURE}
    assert not off.active_feature_flags
    assert on.compute_ops == off.compute_ops
    assert on.vector_ops == 13 * 16 * 32
    assert on.issued_work.fixpipe_bytes == 16 * 64 * 4
    assert on.hbm_write_bytes == 16 * 64 * 4 + 16 * (32 + 4)
    assert on.hbm_read_bytes == off.hbm_read_bytes + 16 * 64 * 4
    assert on.vec_mfu == pytest.approx(on.vector_ops / (dict(hw.vector_peaks_tflops)["fp32"] * 1e6 * on.duration_us))
    assert on.l_star_us <= on.duration_us
    assert off.vector_ops == off.vec_mfu == 0


def test_ff_18_typed_routing_group_list_and_l2():
    hw = resolve_hardware_env("Ascend910_9362")
    routing = RoutingRealizationContract("experts", "uniform", 2, 6, 6, 0, 1, 544, 272, 272,
                                         (256, 0, 16), 2, 272, 272, 1.0)
    group = GroupedMatrixParams(routing=routing, group_list=(256, 256, 272), allocated_rows=320)
    op = _kernel(rows=(256, 0, 16), group=group)
    program = GROUPED_MOE_DESCRIPTOR.kernel.build_program(op, hw)
    miss_disabled = GROUPED_MOE_DESCRIPTOR.kernel.build_program(
        replace(op, spec=replace(op.spec, l2_weight_cache_disable=True)), hw)
    work = program.total_work
    weights_per_expert = 64 * 64 * 2
    assert work.hbm_read_bytes == 24 + 272 * 64 * 2 + 2 * weights_per_expert
    assert work.l2_bytes == weights_per_expert
    assert work.l2_bytes / (work.hbm_read_bytes + work.l2_bytes) == pytest.approx(8192 / 59416)
    assert miss_disabled.total_work.hbm_read_bytes == work.hbm_read_bytes + weights_per_expert
    assert miss_disabled.total_work.l2_bytes == 0
    assert program.emitted_ports[0].physical_shape == (320, 64)
    with pytest.raises(ValueError, match="group_list_routing_mismatch"):
        GROUPED_MOE_DESCRIPTOR.kernel.build_program(replace(
            op, spec=replace(op.spec, grouped=replace(group, group_list=(256, 257, 272)))), hw)


def test_mx_scale_pairs_and_l0c_to_ub():
    hw = resolve_hardware_env("Ascend950DT_9582")
    op = _kernel("mxfp4", fused=True, epilogue=MxQuantEpilogueParams(epilogue_quant_dtype="mxfp8"))
    op = replace(op, spec=replace(op.spec, k=96))
    program = GROUPED_MOE_DESCRIPTOR.kernel.build_program(op, hw)
    work = program.total_work
    assert program.emitted_ports[0].scale_shape == (16, 2)
    assert program.emitted_ports[0].scale_bytes == 32
    assert work.hbm_write_bytes == 16 * (32 + 2)
    assert work.fixpipe_bytes == 16 * 64 * 4
    assert work.hbm_read_bytes == 24 + 16 * (48 + 4) + 2 * 64 * (64 + 4)
    assert work.aic_flops == (("mxfp4", 2 * 32 * 64 * 128),)
    assert any(stage.stage_id == "fixpipe_to_ub" for stage in program.stages)


def test_empty_expert_bank_preserves_group_scan_only():
    hw = resolve_hardware_env("Ascend910_9362")
    program = GROUPED_MOE_DESCRIPTOR.kernel.build_program(_kernel(rows=(0, 0)), hw)
    assert program.total_work.hbm_read_bytes == 16
    assert program.total_work.total_aic_flops == program.total_work.fixpipe_bytes == 0
    assert program.total_work.hbm_write_bytes == 0
