# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""FF-14 and FF-18 regression witnesses for typed DiT execution."""

from dataclasses import replace
from math import isfinite

import pytest
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.hub.evaluator import evaluate_plan
from mindie_agent.sim.hub.feature_resolver import FeatureRequestOptions
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir import ResolvedAbiCapability
from mindie_agent.sim.ir.feature_plan import DiffusionFeatureConfig
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_specs import (
    DiffusionBlockParams,
    DiffusionKernelSpec,
    DiffusionNormRopeParams,
    DiffusionSparseAttnParams,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.prediction.operators.diffusion.dit import DenoisingPlan
from mindie_agent.sim.prediction.operators.diffusion.registry import DIFFUSION_DESCRIPTOR
from mindie_agent.sim.schema.step import StepRequest


@pytest.fixture(scope="module")
def compiled():
    case = compose_case("hunyuan-video-dit", "Ascend950DT_9582", tp=1, layers=1, num_devices=1)
    registry = DefaultLeafFamilyRegistry((DIFFUSION_DESCRIPTOR,))
    request = StepRequest("denoise_step", tokens=32, scope="model")
    features = DiffusionFeatureConfig(infer_steps=3, sparse_attention_op="block_sparse",
                                      sparse_attention_block_size=16, sparse_attention_keep_blocks=2)
    spine = CanonicalOriginSpine(case, leaf_registry=registry, feature_options=FeatureRequestOptions(diffusion=features))
    environment = spine.resolve_environment(request)
    graph = spine.build_logical_graph(request, environment)
    plan = spine.compile_physical_plan(graph, environment.hardware)
    return spine, graph, plan, features


def _op(spec, implementation, *, available=True):
    abi = ResolvedAbiCapability(implementation, "test_diffusion", available, None, "aclnn", "caller", None)
    return PhysicalKernelOp((0, 0, 0, "diffusion"), ("diffusion",), "diffusion", abi,
                            (), (), spec, 0, None, 0, "eager", (), ())


def _evaluate(compiled, op, hw):
    spine, graph, plan, _ = compiled
    execution = spine._physical[plan.physical_plan_sha256]
    plan = replace(plan, hardware_env=hw, kernels_by_rank=((0, (op,)),))
    receipt = evaluate_plan(
        plan, graph, execution.case, execution.rewritten, "model",
        primitives=spine.primitives, primitive_table=spine.primitive_table,
        registry=spine.leaf_registry, lower=spine.lower_kernel,
    )
    assert receipt.summary.l_star_step_us <= receipt.summary.step_span_us
    kernel, = receipt.kernels
    assert kernel.traffic_basis == "executed_leaf"
    assert 0 < kernel.l_star_us <= kernel.duration_us
    for value in (kernel.mfu, kernel.vec_mfu, kernel.read_mbu, kernel.write_mbu, kernel.mbu):
        assert isfinite(value) and 0 <= value <= 1
    assert kernel.link_util == kernel.link_bytes == kernel.l2_hit_bytes == 0
    return kernel


def test_ff14_resolved_features_reach_graph_and_executed_sparse_leaf(compiled):
    spine, _, plan, features = compiled
    graph = spine._physical[plan.physical_plan_sha256].rewritten.target_graphs
    assert graph.plan.computed_steps == (0, 1, 2)
    (op,) = (op for _, ops in plan.kernels_by_rank for op in ops if op.spec.kind == "diffusion")
    assert op.spec.features == features
    assert (op.spec.variant, op.spec.sparse_attn.active_block_count) == ("block_sparse", 36)
    assert op.abi_binding.implementation_id == "block_sparse_composite"
    op = replace(op, data_deps=(), control_deps=())
    result = _evaluate(compiled, op, plan.hardware_env)
    assert result.compute_ops == (4 * 36 * 16**2 * op.spec.sparse_attn.batch_size
                                  * op.spec.sparse_attn.head_dim * op.spec.sparse_attn.num_heads)


@pytest.mark.parametrize("sku", ("Ascend910B4", "Ascend910_9382", "Ascend950DT_9582"))
@pytest.mark.parametrize("dtype", ("bf16", "fp16", "w8a8", "fp8", "mxfp4"))
def test_ff18_sparse_attention_traffic_precision_and_conservation(compiled, sku, dtype):
    hw = resolve_hardware_env(sku)
    spec = DiffusionKernelSpec(variant="eagle_bsa", dtype=dtype, cfg_branches=2, ulysses_degree=4, ring_degree=2,
        sparse_attn=DiffusionSparseAttnParams(1, 2, 16, 32, 64, 16, 16, 0.5, 4, 8, q_dtype=dtype, kv_dtype=dtype))
    op = _op(spec, "mindie_sd_eagle_bsa")
    program = DIFFUSION_DESCRIPTOR.kernel.build_program(op, hw)
    work = program.total_work
    assert (work.total_aic_flops, work.fixpipe_bytes) == (131_072, 12_288)
    element_bytes = {"bf16": 2, "fp16": 2, "w8a8": 1, "fp8": 1, "mxfp4": 17 / 32}[dtype]
    assert work.hbm_read_bytes == 5_120 * element_bytes + 32
    assert work.hbm_write_bytes == 2_048
    assert program.memory_delta.l2_miss_bytes == work.hbm_read_bytes + work.hbm_write_bytes
    assert program.memory_delta.l2_hit_bytes == 0
    assert program.sync_edges[-1].src_stage == "probability_value"
    kernel = _evaluate(compiled, op, hw)
    assert kernel.compute_ops == work.total_aic_flops
    assert kernel.vector_ops == work.total_aiv_ops
    assert kernel.issued_work.fixpipe_bytes == 12_288
    assert kernel.mfu == pytest.approx(sum(flops / (hw.native_cube_peak_tflops(mode) * 1e6)
                                            for mode, flops in work.aic_flops) / kernel.duration_us)
    assert kernel.vec_mfu == pytest.approx(work.vector_time_us(dict(hw.vector_peaks_tflops)) / kernel.duration_us)
    read = work.hbm_read_bytes / (hw.microarch.hbm_read_gbps * 1e3 * kernel.duration_us)
    write = work.hbm_write_bytes / (hw.microarch.hbm_write_gbps * 1e3 * kernel.duration_us)
    assert kernel.read_mbu == pytest.approx(read)
    assert kernel.write_mbu == pytest.approx(write)
    assert kernel.mbu == pytest.approx(max(read, write) + hw.microarch.hbm_rw_alpha * min(read, write))
    assert program.lineage.theoretical_bound.l_star_us == pytest.approx(kernel.l_star_us)


@pytest.mark.parametrize(("variant", "implementation", "expected"), (
    ("rainfusion_attention", "mindie_sd_rainfusion", 2_176),
    ("ada_bsa", "mindie_sd_ada_bsa", 2_048),
    ("eagle_qbsa", "mindie_sd_eagle_qbsa", 2_048),
))
def test_sparse_variants_preserve_output_abi(compiled, variant, implementation, expected):
    spec = DiffusionKernelSpec(variant=variant, sparse_attn=DiffusionSparseAttnParams(
        1, 2, 16, 32, 64, 16, 16, 0.5, 4, 8, kv_dtype="int8" if variant == "eagle_qbsa" else "bf16"))
    result = _evaluate(compiled, _op(spec, implementation), resolve_hardware_env("Ascend950DT_9582"))
    assert result.hbm_write_bytes == expected


@pytest.mark.parametrize(("variant", "params", "expected"), (
    ("adalayernorm", DiffusionBlockParams(8, 64), (0, 4_632, 1_280, 1_024, 0, 0)),
    ("laurel", DiffusionBlockParams(8, 64, laurel_rank=16), (32_768, 512, 5_120, 1_024, 2_560, 0)),
    ("eagle_ffn", DiffusionBlockParams(8, 64, intermediate_size=128), (262_144, 5_120, 35_840, 3_072, 6_144, 2_048)),
    ("quant_four_over_six_a5", DiffusionBlockParams(8, 96, quant_block_size=32), (0, 4_096, 1_536, 416, 0, 0)),
))
def test_block_dags_account_for_materialization(compiled, variant, params, expected):
    op = _op(DiffusionKernelSpec(variant=variant, block=params), f"mindie_sd_{variant}")
    hw = resolve_hardware_env("Ascend950DT_9582")
    program = DIFFUSION_DESCRIPTOR.kernel.build_program(op, hw)
    kernel = _evaluate(compiled, op, hw)
    assert (kernel.compute_ops, kernel.vector_ops, kernel.hbm_read_bytes, kernel.hbm_write_bytes,
            kernel.issued_work.fixpipe_bytes, program.memory_delta.workspace_peak_bytes) == expected


def test_norm_rope_uses_typed_port_storage_and_ub_residency(compiled):
    rope = DiffusionNormRopeParams(1, 2, 16, 8, 4, rope_axes=(4, 8))
    spec = DiffusionKernelSpec(variant="norm_rope_concat", norm_rope=rope)
    qkv = TensorPortContract("qkv", "ND", "bf16", (3, 12, 2, 16), (3, 16, 2, 16), 2304, 3072)
    resident = replace(qkv, port_name="rope", onchip_ub_resident=True)
    output = replace(qkv, port_name="out", scale_bytes=64)
    op = replace(_op(spec, "mindie_sd_norm_rope_concat"), input_ports=(qkv, resident), output_ports=(output,))
    hw = resolve_hardware_env("Ascend950DT_9582")
    program = DIFFUSION_DESCRIPTOR.kernel.build_program(op, hw)
    assert program.emitted_ports == (output,)
    kernel = _evaluate(compiled, op, hw)
    assert (kernel.hbm_read_bytes, kernel.hbm_write_bytes, kernel.vector_ops) == (3072, 3136, 4320)
    assert kernel.compute_ops == kernel.issued_work.fixpipe_bytes == 0


def test_ff14_typed_step_cache_and_sparse_geometry(compiled):
    spine, _, plan, features = compiled
    case = spine._physical[plan.physical_plan_sha256].case
    options = replace(features, infer_steps=8, dit_cache_method="step_cache", step_cache_interval=3,
                      teacache_warmup_steps=2, sparse_attention_op="rainfusion")
    schedule = DenoisingPlan.from_case(case, 32, features=options)
    assert schedule.computed_steps == (0, 1, 2, 5, 7)
    assert (schedule.sparse_block_size, schedule.sparse_keep_blocks) == (16, 2)
