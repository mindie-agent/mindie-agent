# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Physical conservation and typed ABI regressions for the causal-conv leaf."""

from dataclasses import replace

import pytest
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.hub.evaluator import evaluate_plan
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.lowering import _kernel_spec
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir import ResolvedAbiCapability
from mindie_agent.sim.ir.leaf_linkage import SpeculativeStepContract, StreamOverlapContract
from mindie_agent.sim.ir.leaf_specs import (
    CacheCommitKernelSpec,
    CausalConvParams,
    RecurrentKernelSpec,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.prediction.operators.causal_conv.leaf import CAUSAL_CONV_DESCRIPTOR
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.step import StepRequest


@pytest.fixture(scope="module")
def pipeline():
    case = compose_case("qwen3-32b", "A3", layers=1, prompt_tokens=16, output_tokens=2)
    registry = DefaultLeafFamilyRegistry((CAUSAL_CONV_DESCRIPTOR,))
    spine = CanonicalOriginSpine(case, leaf_registry=registry)
    request = StepRequest("decode", context=16, scope="model")
    env = spine.resolve_environment(request)
    graph = spine.build_logical_graph(request, env)
    plan = spine.compile_physical_plan(graph, env.hardware)
    execution = spine._physical[plan.physical_plan_sha256]
    return spine, graph, plan, execution


def _op(spec, implementation="aclnnCausalConv1d"):
    return PhysicalKernelOp(
        (0, 0, 0, "causal_conv"), ("causal_conv",), "causal_conv",
        ResolvedAbiCapability(implementation, "aclnnCausalConv1d", True, None, "aclnn", "caller", None),
        (), (), spec, 0, None, 0, "eager", (), (),
    )


def _evaluate(pipeline, hw, op):
    spine, graph, plan, execution = pipeline
    plan = replace(plan, hardware_env=hw, kernels_by_rank=((0, (op,)),),
                   persistent_buffers=(), feature_plan=None)
    return evaluate_plan(plan, graph, execution.case, execution.rewritten, "subgraph",
                         primitives=spine.primitives, primitive_table=spine.primitive_table,
                         registry=spine.leaf_registry, lower=spine.lower_kernel)


@pytest.mark.parametrize("sku", ["Ascend910B4", "Ascend910_9362", "Ascend950DT_9581"])
@pytest.mark.parametrize(("dtype", "row_bytes"), [("bf16", 256), ("fp16", 256), ("w8a8", 128),
                                                ("fp8", 128), ("mxfp4", 68)])
def test_prefill_precision_and_directional_roofline(pipeline, sku, dtype, row_bytes):
    hw = resolve_hardware_env(sku)
    spec = RecurrentKernelSpec(
        variant="causal_conv_prefill", lengths=(19, 7, 2, 0), dtype=dtype, state_dtype="bf16",
        causal_conv=CausalConvParams(128, 4, "varlen", has_bias=True, state_history_slots=3, null_block_id=9),
        cache_indices=(4, 7, 9, 5), has_initial_state=(True, False, True, True),
    )
    op = _op(spec)
    source = pipeline[0].lower_kernel(op, hw).source
    evaluated = _evaluate(pipeline, hw, op)
    receipt, = evaluated.kernels
    read, write = (5 + 26) * row_bytes + 3 * 256, 26 * row_bytes + 6 * 256
    flops = 26 * 128 * (2 * 4 + 4)
    assert source.use_c11_wave_accel
    assert receipt.traffic_basis == "executed_leaf"
    assert receipt.issued_work == source.total_work
    assert source.total_work.aiv_ops_by_dtype == (("fp32", flops),)
    assert (receipt.vector_ops, receipt.hbm_read_bytes, receipt.hbm_write_bytes) == (flops, read, write)
    assert (source.total_work.mte2_aiv_bytes, source.total_work.mte3_bytes) == (read, write)
    assert (source.memory_delta.l2_hit_bytes, source.memory_delta.l2_miss_bytes) == (0, read + write)
    assert receipt.compute_ops == receipt.mfu == source.total_work.fixpipe_bytes == 0
    assert receipt.link_bytes == receipt.link_util == 0
    assert receipt.fabric_tier == "none"
    assert receipt.l2_hit_bytes == 0
    arch = hw.microarch
    read_us, write_us = read / (arch.hbm_read_gbps * 1000), write / (arch.hbm_write_gbps * 1000)
    hbm_us = max(read_us, write_us) + arch.hbm_rw_alpha * min(read_us, write_us)
    peaks = dict(hw.vector_peaks_tflops)
    vec_us = flops / (peaks.get("fp32", peaks["vector"]) * 1e6)
    assert receipt.vec_mfu == pytest.approx(vec_us / receipt.duration_us)
    assert receipt.read_mbu == pytest.approx(read_us / receipt.duration_us)
    assert receipt.write_mbu == pytest.approx(write_us / receipt.duration_us)
    assert receipt.mbu == pytest.approx(hbm_us / receipt.duration_us)
    assert receipt.l_star_us == pytest.approx(source.lineage.theoretical_bound.l_star_us)
    assert 0 < receipt.l_star_us <= receipt.duration_us
    assert evaluated.summary.l_star_step_us <= evaluated.summary.step_span_us


def test_h1_2_01_lowering_keeps_conv_and_ssm_dtypes_independent(pipeline):
    spine, graph, plan, _ = pipeline
    quant = graph.checkpoint_quant
    hw = plan.hardware_env
    op = OpSpec("conv", "short_convolution", "decode", 0, 0, (), *((2, 128),) * 4, dtype="fp16")
    abi = _op(RecurrentKernelSpec()).abi_binding
    for state_dtype, row_bytes in (("bf16", 256), ("fp32", 512)):
        cache = replace(quant.cache_state_abi, mamba_conv_state_dtype=state_dtype, mamba_ssm_state_dtype="fp32")
        graph = replace(graph, checkpoint_quant=replace(quant, cache_state_abi=cache))
        spec = _kernel_spec(op, {"kernel_width": 3, "seq_lengths": (1, 1), "has_initial_state": (True, False)},
                            graph, abi, ())
        source = spine.lower_kernel(_op(spec), hw).source
        assert spec.state_dtype == state_dtype
        assert source.memory_delta.hbm_read_bytes == 5 * 256 + 2 * row_bytes
        assert source.memory_delta.hbm_write_bytes == 2 * 256 + 4 * row_bytes


def test_ff_18_speculative_update_uses_typed_slots_and_writeback(pipeline):
    _, _, plan, _ = pipeline
    spec = RecurrentKernelSpec(
        variant="causal_conv_update", lengths=(4, 3, 1, 0), state_dtype="bf16",
        causal_conv=CausalConvParams(32, 4, has_bias=False, activation="none", state_history_slots=6),
        speculative=SpeculativeStepContract("mtp", "target_verify", 3, 4, 2.0, 4, 2.0),
        cache_indices=(1, -1, 2, 3), has_initial_state=(True, True, False, True),
    )
    op = replace(_op(spec, "ascend_causal_conv1d_update"), stream_overlap=StreamOverlapContract(0, "compute_main", aiv_core_partition=(0,)))
    receipt, = _evaluate(pipeline, plan.hardware_env, op).kernels
    assert (receipt.vector_ops, receipt.hbm_read_bytes, receipt.hbm_write_bytes) == (5 * 32 * 8, 12 * 64, 14 * 64)
    assert 0 < receipt.l_star_us <= receipt.duration_us
    cold, = _evaluate(pipeline, plan.hardware_env, replace(op, spec=replace(
        spec, causal_conv=replace(spec.causal_conv, write_state=False)))).kernels
    assert cold.hbm_write_bytes == 5 * 64
    empty, = _evaluate(pipeline, plan.hardware_env, replace(op, spec=replace(spec, cache_indices=(-1,) * 4))).kernels
    assert empty.vector_ops == empty.hbm_total_bytes == 0


@pytest.mark.parametrize(("sku", "l2_resident"), [("Ascend910_9362", False), ("Ascend950DT_9581", True)])
def test_conv_state_commit_l2_and_cast(pipeline, sku, l2_resident):
    spine, _, _, _ = pipeline
    hw = resolve_hardware_env(sku)
    op = _op(CacheCommitKernelSpec(variant="conv_state_commit", state_plane="conv_state", tokens=2,
                                   slot_count=3, row_bytes=64, source_dtype="fp32", cache_dtype="bf16",
                                   dest_l2_resident=l2_resident), "triton_noncontiguous_conv_state_copy")
    source = spine.lower_kernel(op, hw).source
    receipt, = _evaluate(pipeline, hw, op).kernels
    writes, hits = (0, 384) if l2_resident else (384, 0)
    assert (receipt.hbm_read_bytes, receipt.hbm_write_bytes, receipt.l2_hit_bytes) == (768, writes, hits)
    assert receipt.vector_ops == 192
    delta = source.memory_delta
    assert delta.l2_hit_bytes / (delta.l2_hit_bytes + delta.l2_miss_bytes) == pytest.approx(hits / 1152)
    assert 0 < receipt.l_star_us <= receipt.duration_us


def test_long_prefill_keeps_bounded_stage_count(pipeline):
    spine, _, plan, _ = pipeline
    spec = RecurrentKernelSpec(variant="causal_conv_prefill", lengths=(131_072, 1_024),
                               causal_conv=CausalConvParams(128, 4, "varlen", state_history_slots=3))
    op = _op(spec, "causal_conv1d_arch35_fn")
    source = spine.lower_kernel(op, plan.hardware_env).source
    assert len(tuple(source.stage_runs())) == 8
    receipt, = _evaluate(pipeline, plan.hardware_env, op).kernels
    assert receipt.vector_ops == (131_072 + 1_024) * 128 * 12
    assert 0 < receipt.l_star_us <= receipt.duration_us
