# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""KDA operand placement, directional traffic, and typed replay regressions."""

from dataclasses import replace
from math import isfinite

import pytest
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.hub.evaluator import evaluate_plan
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.leaf_linkage import SpeculativeStepContract
from mindie_agent.sim.ir.leaf_specs import KdaParams, RecurrentKernelSpec
from mindie_agent.sim.prediction.operators.kda.kda_source import options
from mindie_agent.sim.prediction.operators.kda.leaf import KDA_DESCRIPTOR
from mindie_agent.sim.schema.model import LayerPlan
from mindie_agent.sim.schema.step import StepRequest

pytestmark = pytest.mark.tier0


@pytest.fixture(scope="module")
def pipeline():
    case = compose_case("qwen3-32b", "A3", tp=1, layers=1, prompt_tokens=16, output_tokens=2)
    registry = DefaultLeafFamilyRegistry((KDA_DESCRIPTOR,))
    spine = CanonicalOriginSpine(case, leaf_registry=registry)
    request = StepRequest("decode", context=16, scope="model")
    env = spine.resolve_environment(request)
    graph = spine.build_logical_graph(request, env)
    plan = spine.compile_physical_plan(graph, env.hardware)
    run = spine._physical[plan.physical_plan_sha256]
    return spine, graph, plan, run, registry


def _occurrence(plan, spec, implementation="kda_recurrent_raw_beta", features=()):
    op = plan.kernels_by_rank[0][1][0]
    abi = replace(op.abi_binding, implementation_id=implementation, aclnn_symbol="aclnnRecurrentKda",
                  active_feature_flags=frozenset(features))
    return replace(op, family="kda", spec=spec, abi_binding=abi, data_deps=(), control_deps=(),
                   hccl_group=None, input_ports=(), output_ports=())


def test_h1_2_11_homogeneous_kimi_reads_preprocessed_fp32_beta(pipeline):
    _, _, plan, _, registry = pipeline
    p = KdaParams(12, 12, 128, 128, caller_variant="glm", gate_dtype="bf16", beta_dtype="bf16",
                  use_gate_in_kernel=False, is_beta_headwise=True)
    spec = RecurrentKernelSpec(variant="kda_recurrent_decode", lengths=(1,), kda=p)
    glm = _occurrence(plan, spec)
    kimi = _occurrence(plan, replace(spec, kda=replace(p, caller_variant="kimi")),
                       "kda_recurrent_fp32_preprocessed_beta")
    glm_work, kimi_work = (registry.lookup(op).kernel.build_program(op, plan.hardware_env).total_work
                           for op in (glm, kimi))
    # One scalar beta per local head. GLM reads 24 B and applies 24 vector ops.
    qkv_gate_state = 12 * (4 * 128 * 2 + 128 * 128 * 4)
    assert glm_work.hbm_read_bytes == qkv_gate_state + 24
    assert kimi_work.hbm_read_bytes == qkv_gate_state + 48
    assert glm_work.total_aiv_ops - kimi_work.total_aiv_ops == 24
    assert kimi_work.hbm_write_bytes == 12 * (128 * 2 + 128 * 128 * 4)


@pytest.mark.parametrize("sku", ["Ascend910B4", "Ascend910_9362", "Ascend950DT_9582"])
@pytest.mark.parametrize("dtype", ["bf16", "fp16", "w8a8", "fp8", "mxfp4"])
def test_leaf_replay_conserves_directional_bytes_and_precision(pipeline, sku, dtype):
    spine, graph, plan, run, registry = pipeline
    hw = resolve_hardware_env(sku)
    p = KdaParams(2, 2, 16, 8, chunk_size=4, use_gate_in_kernel=False)
    spec = RecurrentKernelSpec(variant="kda_chunk_prefill", lengths=(5, 3), dtype=dtype,
                               kda=p, cache_indices=(3, -1), has_initial_state=(True, False))
    op = _occurrence(plan, spec, "kda_chunk_fla")
    program = registry.lookup(op).kernel.build_program(op, hw)
    physical = replace(plan, hardware_env=hw, kernels_by_rank=((0, (op,)),))
    receipt = evaluate_plan(physical, graph, run.case, run.rewritten, "model", primitives=spine.primitives,
                            primitive_table=spine.primitive_table, registry=registry, lower=spine.lower_kernel)
    kernel, = receipt.kernels
    precision = "fp16" if dtype == "fp16" else "bf16"
    # Sequence (4,1) and sequence (3) have 10 + 1 + 6 causal score pairs per head.
    cube = 4 * 34 * 16 + 4 * 16 * 16 * 8 + 2 * (16 * 16 + 34) * 8
    fixpipe = 2 * 34 * 4 + (16 * 8 + 6 * 16 * 8) * 4 + 16 * 8 * 4
    read = 16 * 16 * 4 + (2 * 16 * 16 * 2 + 16 * 16 * 4) + (34 * 4 + 16 * 24 * 2 + 16 * 4)
    read += 2 * 16 * 8 * 4 + 16 * 40 * 2 + 34 * 4 + 16 * 24 * 2
    write = 16 * 16 * 4 + 2 * 34 * 4 + 16 * 24 * 2 + 16 * 8 * 2 + 4 * 16 * 8 * 4
    vector = (16 - 6) * 16 + (2 * (34 - 16) + 16) * 24 + 16 * 8 + 6 * (2 * 16 + 2 * 16 * 8)
    assert program.total_work.aic_flops == ((precision, cube),)
    assert program.total_work.aiv_ops_by_dtype == (("fp32", vector),)
    assert program.total_work.fixpipe_bytes == kernel.issued_work.fixpipe_bytes == fixpipe
    assert (kernel.hbm_read_bytes, kernel.hbm_write_bytes, kernel.compute_ops, kernel.vector_ops) == (
        read, write, cube, vector,
    )
    assert (kernel.l2_hit_bytes, kernel.link_bytes, kernel.link_util, kernel.fabric_tier) == (0, 0, 0, "none")
    assert kernel.traffic_basis == "executed_leaf"
    assert 0 < program.lineage.theoretical_bound.l_star_us <= kernel.l_star_us <= kernel.duration_us
    assert receipt.summary.l_star_step_us <= receipt.summary.step_span_us
    assert kernel.mfu == pytest.approx(cube / (hw.native_cube_peak_tflops(precision) * 1e6 * kernel.duration_us))
    assert kernel.vec_mfu == pytest.approx(vector / (dict(hw.vector_peaks_tflops)["fp32"] * 1e6 * kernel.duration_us))
    r = read / (hw.microarch.hbm_read_gbps * 1000 * kernel.duration_us)
    w = write / (hw.microarch.hbm_write_gbps * 1000 * kernel.duration_us)
    assert (kernel.read_mbu, kernel.write_mbu) == pytest.approx((r, w))
    assert kernel.mbu == pytest.approx(max(r + hw.microarch.hbm_rw_alpha * w, w + hw.microarch.hbm_rw_alpha * r))
    assert all(isfinite(metric) and 0 <= metric <= 1 for metric in (kernel.mfu, kernel.vec_mfu, kernel.mbu))


def test_ff18_typed_linkage_and_rank_local_head_geometry(pipeline):
    _, _, plan, _, registry = pipeline
    p = KdaParams(2, 1, 16, 8, use_gate_in_kernel=False, is_beta_headwise=True)
    spec = RecurrentKernelSpec(variant="kda_recurrent_decode", lengths=(1, 3), kda=p,
                               cache_indices=(2, None), has_initial_state=(True, False))
    plain = _occurrence(plan, spec)
    fused = _occurrence(plan, spec, features=("kda_in_kernel_l2norm", "kda_pcp_head_sharding"))
    kernel = registry.lookup(fused).kernel
    before, after = (kernel.build_program(op, plan.hardware_env) for op in (plain, fused))
    assert after.total_work.total_aiv_ops - before.total_work.total_aiv_ops == 6 * 4 * 2 * 16
    assert after.total_work.hbm_read_bytes == before.total_work.hbm_read_bytes
    assert after.stream_overlap == fused.stream_overlap
    assert after.emitted_ports == fused.output_ports


def test_prepare_state_copy_and_zero_work_variants(pipeline):
    _, _, plan, _, registry = pipeline
    p = KdaParams(2, 2, 16, 8, use_gate_in_kernel=False)
    spec = RecurrentKernelSpec(variant="kda_prepare", lengths=(1,), kda=p)
    op = _occurrence(plan, spec, "vllm_ascend_kda_chunk_prepare_state")
    kernel = registry.lookup(op).kernel
    prepare = kernel.build_program(op, plan.hardware_env)
    assert prepare.total_work.aic_flops == (("bf16", 128),)
    assert prepare.total_work.fixpipe_bytes == 16
    state = replace(spec, variant="kda_state_gather_scatter", lengths=(3, 0, 5), state_dtype="bf16",
                    cache_indices=(0, 1, None), has_initial_state=(True, True, False))
    copy = kernel.build_program(replace(op, spec=state), plan.hardware_env)
    assert (copy.total_work.hbm_read_bytes, copy.total_work.hbm_write_bytes) == (512, 1024)
    empty = kernel.build_program(replace(op, spec=replace(spec, lengths=(0,))), plan.hardware_env)
    assert empty.stages == ()
    assert empty.lineage.theoretical_bound.l_star_us == 0


def test_h1_2_11_legacy_source_options_follow_caller_identity():
    plan = LayerPlan(0, attention="kda", packed_input_projection=True)
    kimi = options(plan, activation_dtype="bf16", caller_variant="kimi")
    glm = options(plan, activation_dtype="bf16", caller_variant="glm")
    assert (kimi["use_beta_sigmoid"], kimi["beta_dtype"]) == (False, "fp32")
    assert (glm["use_beta_sigmoid"], glm["beta_dtype"]) == (True, "bf16")


def test_wy_verify_preserves_fixpipe_and_compact_records(pipeline):
    _, _, plan, _, registry = pipeline
    p = KdaParams(2, 2, 16, 8, caller_variant="kimi", wy_cube_verify=True,
                  gate_dtype="bf16", beta_dtype="bf16", is_beta_headwise=True)
    verify = SpeculativeStepContract("dspark", "target_verify", 2, 3, 2, 3, 1,
                                     recover_ssm_enabled=True)
    spec = RecurrentKernelSpec(variant="kda_recurrent_decode", lengths=(1, 3), kda=p, speculative=verify)
    op = _occurrence(plan, spec, "kda_recurrent_fp32_preprocessed_beta")
    program = registry.lookup(op).kernel.build_program(op, plan.hardware_env)
    assert program.total_work.aic_flops == (("bf16", 4 * 6 * 16 * 8),)
    assert program.total_work.fixpipe_bytes == 2 * 6 * 8 * 4
    assert program.total_work.hbm_write_bytes == 8 * 8 * 2 + 2 * 16 * 8 * 4 + 6 * (4 * 8 + 2 * 16 * 2)
    assert "kda_recoverssm_shipping" not in registry.lookup(op).declared_feature_flags
