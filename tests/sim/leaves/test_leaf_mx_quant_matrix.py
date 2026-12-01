# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


from dataclasses import replace
from math import isfinite

import pytest
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.hub.evaluator import evaluate_plan
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_specs import (
    GroupedMatrixParams,
    MatrixKernelSpec,
    MxQuantEpilogueParams,
)
from mindie_agent.sim.prediction.operators.mx_quant_matrix import MX_QUANT_MATRIX_DESCRIPTOR
from mindie_agent.sim.schema.step import StepRequest

pytestmark = pytest.mark.tier0


@pytest.fixture(scope="module")
def plan_context():
    case = compose_case("qwen3-32b", "A3", tp=1, layers=1, prompt_tokens=16, output_tokens=2)
    registry = DefaultLeafFamilyRegistry((MX_QUANT_MATRIX_DESCRIPTOR,))
    spine = CanonicalOriginSpine(case, leaf_registry=registry)
    request = StepRequest("decode", context=16, scope="model")
    environment = spine.resolve_environment(request)
    graph = spine.build_logical_graph(request, environment)
    plan = spine.compile_physical_plan(graph, environment.hardware)
    return spine, graph, plan, spine._physical[plan.physical_plan_sha256]


def occurrence(plan_context, spec, implementation):
    _, _, plan, _ = plan_context
    template = plan.kernels_by_rank[0][1][0]
    abi = replace(
        template.abi_binding, implementation_id=implementation, active_feature_flags=frozenset()
    )
    return replace(
        template,
        occurrence_key=(0, 0, 0, "mx_gemm"),
        source_logical_ids=(),
        abi_binding=abi,
        family="mx_quant_matrix",
        spec=spec,
        hccl_group=None,
        stream_id=0,
        stream_overlap=None,
        inputs=(),
        outputs=(),
        input_ports=(),
        output_ports=(),
        data_deps=(),
        control_deps=(),
        capture_mode="eager",
        capture_eligibility=None,
    )


def evaluate(plan_context, op, hw):
    spine, graph, plan, execution = plan_context
    plan = replace(plan, hardware_env=hw, kernels_by_rank=((0, (op,)),), persistent_buffers=())
    return evaluate_plan(
        plan,
        graph,
        execution.case,
        execution.rewritten,
        "model",
        primitives=spine.primitives,
        primitive_table=spine.primitive_table,
        registry=spine.leaf_registry,
        lower=spine.lower_kernel,
    )


def test_h1_5_11_nz_payload_and_h1_5_12_pair_padded_scales(plan_context):
    hw = resolve_hardware_env("Ascend950DT_9582")
    spec = MatrixKernelSpec(
        variant="mxfp4_gemm",
        m=16,
        n=17,
        k=1056,
        dtype_a="mxfp4",
        dtype_b="mxfp4",
        compute_dtype="mxfp4",
        layout_b="FRACTAL_NZ",
    )
    op = occurrence(plan_context, spec, "mxfp4_gemm")
    kernel = MX_QUANT_MATRIX_DESCRIPTOR.kernel
    nz = kernel.build_program(op, hw)
    nd_weight = TensorPortContract("weight", "ND", "mxfp4", (17, 1056), (17, 1056), 8976, 8976)
    nd = kernel.build_program(replace(op, input_ports=(nd_weight,)), hw)
    a, b = nz.stages[0].hbm_accesses
    assert a.logical_bytes == 16 * (528 + 34)
    assert b.logical_bytes == 32 * 1088 // 2 + 17 * 34
    assert nd.stages[0].hbm_accesses[1].logical_bytes == 17 * (528 + 34)
    assert nz.total_work.hbm_read_bytes > nd.total_work.hbm_read_bytes
    assert nz.total_work.total_aiv_ops == 0
    assert nz.total_work.fixpipe_bytes == 16 * 17 * 2
    assert nz.useful_flops == (("mxfp4", 2 * 16 * 17 * 1056),)
    assert nz.total_work.aic_flops == (("mxfp4", 2 * 16 * 32 * 1088),)


@pytest.mark.parametrize(
    ("sku", "dtype", "weight", "implementation"),
    [
        ("Ascend910B4", "bf16", "bf16", "ascend_prepared_mx32_matrix"),
        ("Ascend910B4", "w8a8", "int8", "ascend_w4a8_msd"),
        ("Ascend910_9362", "fp16", "fp16", "ascend_prepared_mx32_matrix"),
        ("Ascend910_9362", "int8", "int4", "ascend_w4a8_msd"),
        ("Ascend950DT_9582", "fp8", "fp8_e4m3", "ascend_prepared_mx32_matrix"),
        ("Ascend950DT_9582", "mxfp4", "mxfp4", "deepgemm_mx4"),
        ("Ascend950DT_9582", "mxfp8", "mxfp4", "deepgemm_mx8w4"),
    ],
)
def test_ff_18_typed_registry_replays_conserved_work(
    plan_context, sku, dtype, weight, implementation
):
    hw = resolve_hardware_env(sku)
    act = "int8" if dtype == "w8a8" else dtype
    spec = MatrixKernelSpec(m=31, n=64, k=128, dtype_a=act, dtype_b=weight, compute_dtype=dtype)
    op = occurrence(plan_context, spec, implementation)
    program = MX_QUANT_MATRIX_DESCRIPTOR.kernel.build_program(op, hw)
    (receipt,) = evaluate(plan_context, op, hw).kernels
    assert receipt.traffic_basis == "executed_leaf"
    assert receipt.issued_work == program.total_work
    assert receipt.compute_ops == 2 * 32 * 64 * 128
    assert receipt.useful_flops == 2 * 31 * 64 * 128
    assert receipt.hbm_read_bytes == program.memory_delta.hbm_read_bytes
    assert receipt.hbm_write_bytes == program.memory_delta.hbm_write_bytes
    assert receipt.issued_work.fixpipe_bytes == 31 * 64 * 2
    assert receipt.link_bytes == receipt.link_util == 0
    assert receipt.l_star_us <= receipt.duration_us
    assert program.lineage.theoretical_bound.l_star_us <= receipt.duration_us
    precision, _ = program.total_work.aic_flops[0]
    assert receipt.mfu == pytest.approx(
        receipt.useful_flops / (hw.native_cube_peak_tflops(precision) * 1e6 * receipt.duration_us)
    )
    assert receipt.vec_mfu == pytest.approx(
        program.total_work.vector_time_us(dict(hw.vector_peaks_tflops)) / receipt.duration_us
    )
    arch = hw.microarch
    assert receipt.read_mbu == pytest.approx(
        receipt.hbm_read_bytes / (arch.hbm_read_gbps * 1000 * receipt.duration_us)
    )
    assert receipt.write_mbu == pytest.approx(
        receipt.hbm_write_bytes / (arch.hbm_write_gbps * 1000 * receipt.duration_us)
    )
    assert all(
        isfinite(x) and 0 <= x <= 1
        for x in (
            receipt.mfu,
            receipt.vec_mfu,
            receipt.read_mbu,
            receipt.write_mbu,
            receipt.mbu,
            receipt.link_util,
        )
    )
    assert (
        receipt.vector_ops > 0 if weight == "int4" or dtype == "mxfp8" else receipt.vector_ops == 0
    )


def test_deepgemm_swizzle_and_grouped_gate_epilogue(plan_context):
    hw = resolve_hardware_env("Ascend950DT_9582")
    spec = MatrixKernelSpec(
        m=512, n=1024, k=128, dtype_a="mxfp8", dtype_b="mxfp8", compute_dtype="mxfp8"
    )
    op = occurrence(plan_context, spec, "deepgemm_mx8")
    kernel = MX_QUANT_MATRIX_DESCRIPTOR.kernel
    program = kernel.build_program(op, hw)
    assert (
        program.memory_delta.l2_hit_bytes
        / (program.memory_delta.l2_hit_bytes + program.memory_delta.l2_miss_bytes)
        == 0.8125
    )
    bypass = kernel.build_program(replace(op, spec=replace(spec, l2_weight_cache_disable=True)), hw)
    assert bypass.memory_delta.hbm_read_bytes > program.memory_delta.hbm_read_bytes
    assert bypass.memory_delta.l2_hit_bytes < program.memory_delta.l2_hit_bytes
    grouped = replace(
        spec,
        m=33,
        n=128,
        variant="gate_up_situ_mx",
        grouped=GroupedMatrixParams(group_list=(1, 1, 33)),
        mx_quant=MxQuantEpilogueParams(epilogue_activation="swiglu", epilogue_quant_dtype="mxfp4"),
    )
    gated = kernel.build_program(replace(op, spec=grouped), hw)
    assert gated.total_work.aiv_ops_by_dtype == (("fp32", 33 * 64 * 10),)
    assert gated.total_work.fixpipe_bytes == 33 * 128 * 2
    assert gated.emitted_ports[0].scale_shape == (33, 1, 2)
    assert gated.emitted_ports[0].scale_bytes == 66


def test_a3_rejects_mx_precision(plan_context):
    spec = MatrixKernelSpec(
        m=16, n=16, k=64, dtype_a="mxfp4", dtype_b="mxfp4", compute_dtype="mxfp4"
    )
    op = occurrence(plan_context, spec, "mxfp4_gemm")
    hw = resolve_hardware_env("Ascend910_9362")
    with pytest.raises(ValueError, match="native_compute_mode_unsupported:matrix:mxfp4"):
        MX_QUANT_MATRIX_DESCRIPTOR.kernel.build_program(op, hw)
