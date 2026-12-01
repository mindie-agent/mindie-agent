# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Dense GEMM physics and typed dispatch regressions for H2-02 and FF-18."""

from dataclasses import replace
from math import isfinite

import pytest
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.hub.evaluator import evaluate_plan
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir import ResolvedAbiCapability, StridedColdSurfacePoint
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_specs import MatrixKernelSpec
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.prediction.operators.matrix import MATRIX_DESCRIPTOR
from mindie_agent.sim.schema.step import StepRequest

pytestmark = pytest.mark.tier0

_A2 = "Ascend910B4"
_A3 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"


def _op(spec, *, abi_id="aclnnMatmul", inputs=(), outputs=()):
    binding = ResolvedAbiCapability("matrix", "aclnnMatmul", True, None, "aclnn", "caller", None, abi_id=abi_id)
    return PhysicalKernelOp((0, 0, 0, "gemm"), ("gemm",), "matrix", binding, (), (), spec, 0,
                            None, 0, "eager", (), (), input_ports=inputs, output_ports=outputs)


@pytest.fixture(scope="module")
def compiled():
    registry = DefaultLeafFamilyRegistry((MATRIX_DESCRIPTOR,))
    spine = CanonicalOriginSpine(compose_case("qwen3-32b", "A3", layers=1, tp=1, dp=1, num_devices=1,
                                             prompt_tokens=16, output_tokens=2), leaf_registry=registry)
    request = StepRequest("decode", context=16, scope="model")
    env = spine.resolve_environment(request)
    graph = spine.build_logical_graph(request, env)
    plan = spine.compile_physical_plan(graph, env.hardware)
    step = spine._physical[plan.physical_plan_sha256]
    return spine, graph, plan, step, registry


def _evaluate(compiled, op, hw):
    spine, graph, plan, step, registry = compiled
    single = replace(plan, hardware_env=hw, kernels_by_rank=((0, (op,)),))
    return evaluate_plan(single, graph, step.case, step.rewritten, "model", primitives=spine.primitives,
                         primitive_table=spine.primitive_table, registry=registry, lower=spine.lower_kernel)


@pytest.mark.parametrize(("sku", "dtype", "precision"), [
    (_A2, "bf16", "bf16"), (_A2, "w8a8", "int8"), (_A3, "fp16", "fp16"),
    (_A3, "w8a8", "int8"), (_A5, "bf16", "bf16"), (_A5, "fp8", "fp8_e4m3"),
    (_A5, "mxfp4", "mxfp4"),
])
def test_registered_gemm_conserves_fine_grained_work(compiled, sku, dtype, precision):
    hw = resolve_hardware_env(sku)
    spec = MatrixKernelSpec(m=17, n=33, k=128, dtype_a=dtype, dtype_b=dtype, compute_dtype=dtype,
                            layout_b="ND", tile_m=16, tile_n=32, tile_k=64)
    op = _op(spec)
    program = MATRIX_DESCRIPTOR.kernel.build_program(op, hw)
    receipt, = _evaluate(compiled, op, hw).kernels
    work = program.total_work
    assert work.aic_flops == ((precision, 2 * 32 * 48 * 128),)
    assert receipt.compute_ops == work.total_aic_flops
    assert receipt.useful_flops == 2 * 17 * 33 * 128
    assert receipt.mfu == pytest.approx(receipt.useful_flops / hw.native_cube_peak_tflops(precision)
                                             / 1e6 / receipt.duration_us)
    assert receipt.vector_ops == receipt.vec_mfu == receipt.link_bytes == receipt.link_util == 0
    assert receipt.issued_work.fixpipe_bytes == work.fixpipe_bytes > 0
    assert receipt.hbm_read_bytes == program.memory_delta.hbm_read_bytes > 0
    assert receipt.hbm_write_bytes == program.memory_delta.hbm_write_bytes > 0
    arch = hw.microarch
    read = receipt.hbm_read_bytes / (arch.hbm_read_gbps * 1000 * receipt.duration_us)
    write = receipt.hbm_write_bytes / (arch.hbm_write_gbps * 1000 * receipt.duration_us)
    assert (receipt.read_mbu, receipt.write_mbu) == pytest.approx((read, write))
    assert receipt.mbu == pytest.approx(max(read, write) + arch.hbm_rw_alpha * min(read, write))
    assert 0 < program.lineage.theoretical_bound.l_star_us <= receipt.duration_us
    assert 0 < receipt.l_star_us <= receipt.duration_us
    assert all(isfinite(x) and 0 <= x <= 1 for x in (receipt.mfu, receipt.vec_mfu, receipt.mbu, receipt.link_util))


def test_h2_02_split_k_refills_fit_and_preserve_partials(compiled):
    hw = resolve_hardware_env(_A5)
    spec = MatrixKernelSpec(m=128, n=256, k=7168, tile_m=128, tile_n=256, tile_k=512, split_k=8)
    op = _op(spec)
    program = MATRIX_DESCRIPTOR.kernel.build_program(op, hw)
    delta = program.memory_delta
    arch = hw.microarch
    assert 0 < delta.l0a_peak_bytes <= arch.l0a_bytes
    assert 0 < delta.l0b_peak_bytes <= arch.l0b_bytes
    assert 0 < delta.l1_peak_bytes <= arch.l1_bytes
    assert 0 < delta.l0c_peak_bytes <= arch.l0c_bytes
    assert 0 < delta.ub_peak_bytes <= arch.ub_bytes
    assert all(alloc.size_bytes <= capacity for stage in program.stages for alloc in stage.allocations
               for pool, capacity in (("l0a", arch.l0a_bytes), ("l0b", arch.l0b_bytes)) if alloc.pool == pool)
    assert delta.workspace_peak_bytes == 128 * 256 * 8 * 4
    assert program.total_work.fixpipe_bytes == delta.workspace_peak_bytes
    assert program.total_work.aiv_ops_by_dtype == (("fp32", 8 * 128 * 256),)
    assert ("write_partials", "reduce_partials") in {(edge.src_stage, edge.dst_stage) for edge in program.sync_edges}
    receipt, = _evaluate(compiled, op, hw).kernels
    assert receipt.vector_ops == 8 * 128 * 256
    vector_peak = dict(hw.vector_peaks_tflops)["fp32"]
    assert receipt.vec_mfu == pytest.approx(receipt.vector_ops / (vector_peak * 1e6 * receipt.duration_us))
    assert receipt.l_star_us <= receipt.duration_us
    assert receipt.l2_hit_bytes >= delta.workspace_peak_bytes


def test_9382_cold_bypass_uses_burst_and_only_matching_surface():
    hw = resolve_hardware_env(_A3)
    band = hw.primitive_binding
    points = (StridedColdSurfacePoint(128, 6144, 295.65e9, True),
              StridedColdSurfacePoint(128, 6144, 907e9, False))
    hw = replace(hw, primitive_binding=replace(band, strided_cold_surface=points))
    spec = MatrixKernelSpec(m=1, n=6144, k=32, tile_n=128, dtype_a="w8a8", dtype_b="w8a8",
                            compute_dtype="w8a8", layout_b="ND", transpose_b=False, l2_weight_cache_disable=True)
    kernel = MATRIX_DESCRIPTOR.kernel
    bypass = kernel.build_program(_op(spec), hw)
    cached = kernel.build_program(_op(replace(spec, l2_weight_cache_disable=False)), hw)
    bypass_weight = bypass.stages[0].hbm_accesses[1]
    cached_weight = cached.stages[0].hbm_accesses[1]
    assert bypass_weight.l2_bypass and bypass_weight.hit_bytes == 0
    assert bypass_weight.sector_bytes == 128 and cached_weight.sector_bytes == 512
    assert bypass_weight.miss_bytes == 32 * 6144
    assert cached_weight.miss_bytes == 4 * bypass_weight.miss_bytes
    assert bypass.stages[0].caps[0].max_rate == pytest.approx(907e6)


def test_deepgemm_swizzle_and_native_mx_scales():
    hw = resolve_hardware_env(_A5)
    spec = MatrixKernelSpec(m=256, n=512, k=128, tile_m=64, tile_n=64, tile_k=64, layout_b="ND",
                            dtype_a="mxfp4", dtype_b="mxfp4", compute_dtype="mxfp4")
    a = TensorPortContract("a", "ND", "mxfp4", (256, 128), (256, 128), 16384, 16384,
                           scale_plane="e8m0_block1x32", scale_bytes=1024)
    program = MATRIX_DESCRIPTOR.kernel.build_program(_op(spec, abi_id="deepgemm_ascend.fp8_fp4_gemm_nt", inputs=(a,)), hw)
    a_read, b_read, a_scale, b_scale = program.stages[0].hbm_accesses
    assert a_read.hit_bytes / a_read.aligned_bytes == pytest.approx(7 / 8)
    assert b_read.hit_bytes / b_read.aligned_bytes == pytest.approx(3 / 4)
    assert (a_scale.miss_bytes, b_scale.miss_bytes) == (1024, 2048)
    assert program.total_work.total_aiv_ops == 0
    assert program.total_work.fixpipe_bytes == 256 * 512 * 2


def test_ff_18_real_lowering_routes_the_matrix_binding(compiled):
    spine, _, plan, _, registry = compiled
    op = next(op for _, ops in plan.kernels_by_rank for op in ops if op.spec.kind == "matrix")
    bound = replace(op, family="matrix")
    assert registry.lookup(bound) is MATRIX_DESCRIPTOR
    lowered = spine.lower_kernel(op, plan.hardware_env)
    assert lowered.source.emitted_ports == op.output_ports
    assert lowered.source.stream_overlap == op.stream_overlap
    assert lowered.source.lineage.implementation_id == op.abi_binding.implementation_id


def test_fp8_is_rejected_without_a_native_cube_peak():
    spec = MatrixKernelSpec(m=16, n=16, k=32, dtype_a="fp8", dtype_b="fp8", compute_dtype="fp8")
    with pytest.raises(ValueError, match="native_compute_mode_unsupported:matrix:fp8_e4m3"):
        MATRIX_DESCRIPTOR.kernel.build_program(_op(spec), resolve_hardware_env(_A3))
