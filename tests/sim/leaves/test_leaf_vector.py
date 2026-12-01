# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Conservation and fusion regressions for the typed vector leaf."""

import math
from dataclasses import replace

import pytest
from mindie_agent.sim.catalog.ops import vector_op
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.hub.evaluator import evaluate_plan
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.leaf_specs import (
    DeepSelectTopKParams,
    DeepSelectWorkWitness,
    HyperConnKernelSpec,
    VectorNormKernelSpec,
)
from mindie_agent.sim.prediction.operators.vector.leaf import VECTOR_DESCRIPTOR
from mindie_agent.sim.prediction.operators.vector.transform_norm_quant import norm_quant
from mindie_agent.sim.schema.step import StepRequest

pytestmark = pytest.mark.tier0


@pytest.fixture(scope="module", params=("A2", "A3", "A5"))
def compiled(request):
    case = compose_case("qwen3-32b", request.param, layers=1, prompt_tokens=16, output_tokens=2)
    spine = CanonicalOriginSpine(case, leaf_registry=DefaultLeafFamilyRegistry((VECTOR_DESCRIPTOR,)))
    step = StepRequest("decode", context=16, scope="model")
    env = spine.resolve_environment(step)
    graph = spine.build_logical_graph(step, env)
    plan = spine.compile_physical_plan(graph, env.hardware)
    source = spine._physical[plan.physical_plan_sha256]
    op = next(op for _, ops in plan.kernels_by_rank for op in ops if op.family == "rmsnorm")
    return spine, source, plan, op


def _evaluate(compiled, spec, *, inputs=(), outputs=(), fixpipe=0, implementation=None):
    spine, source, plan, op = compiled
    rank = op.occurrence_key[2]
    op = replace(op, spec=spec, data_deps=(), control_deps=(), input_ports=inputs, output_ports=outputs,
                 capture_mode="eager", declared_work=ResourceWorkTerms(fixpipe_bytes=fixpipe),
                 abi_binding=replace(op.abi_binding, implementation_id=implementation or "rmsnorm_composite"))
    plan = replace(plan, kernels_by_rank=((rank, (op,)),))
    lowered = spine.lower_kernel(op, plan.hardware_env)
    receipt = evaluate_plan(plan, source.logical, source.case, source.rewritten, "model",
                            primitives=spine.primitives, primitive_table=spine.primitive_table,
                            registry=spine.leaf_registry, lower=spine.lower_kernel)
    kernel, = receipt.kernels
    # Compare on a common integer time base. Engine event subtraction can
    # introduce binary floating-point cancellation at the invocation floor.
    picoseconds_per_us = 1_000_000
    duration_ps = round(kernel.duration_us * picoseconds_per_us)
    assert 0 <= round(lowered.source.lineage.theoretical_bound.l_star_us * picoseconds_per_us) <= duration_ps
    assert 0 <= round(kernel.l_star_us * picoseconds_per_us) <= duration_ps
    assert 0 <= round(receipt.summary.l_star_step_us * picoseconds_per_us) <= round(
        receipt.summary.step_span_us * picoseconds_per_us
    )
    for value in (kernel.vec_mfu, kernel.mfu, kernel.mbu, kernel.read_mbu, kernel.write_mbu, kernel.link_util):
        assert math.isfinite(value) and 0 <= value <= 1
    assert kernel.traffic_basis == "executed_leaf"
    assert kernel.issued_work.total_aic_flops == kernel.mfu == 0
    assert kernel.link_bytes == kernel.link_util == kernel.l2_hit_bytes == 0
    return plan.hardware_env, lowered.source, kernel


@pytest.mark.parametrize("dtype", ("bf16", "fp16", "w8a8", "fp8", "mxfp4"))
def test_vector_leaf_conserves_directional_bytes_and_precision(compiled, dtype):
    spec = VectorNormKernelSpec(variant="add_rmsnorm_quant", rows=2, width=256, has_residual_add=True,
                                compute_dtype="fp32", output_dtype=dtype, quant_group_size=32,
                                quant_scale_plane="per_group_fp16" if dtype != "mxfp4" else "e8m0_block1x32")
    hw, program, kernel = _evaluate(compiled, spec, fixpipe=256)
    assert program.total_work.aiv_ops_by_dtype == (("fp32", 4_612),)
    assert kernel.issued_work.fixpipe_bytes == 256
    assert any(stage.work.fixpipe_bytes == 256 for stage in program.stages)
    assert kernel.hbm_read_bytes == 2_560
    payload = {"bf16": 1024, "fp16": 1024, "w8a8": 512, "fp8": 512, "mxfp4": 256}[dtype]
    logical_write = 1024 + payload + (16 if dtype == "mxfp4" else 32)
    burst = hw.microarch.hbm_burst_granule_bytes
    assert kernel.hbm_write_bytes == math.ceil(logical_write / burst) * burst + 256
    peaks = dict(hw.vector_peaks_tflops)
    assert kernel.vec_mfu == pytest.approx(4612 / (peaks.get("fp32", peaks["vector"]) * 1e6 * kernel.duration_us))
    read_us = kernel.hbm_read_bytes / (hw.microarch.hbm_read_gbps * 1000)
    write_us = kernel.hbm_write_bytes / (hw.microarch.hbm_write_gbps * 1000)
    alpha = hw.microarch.hbm_rw_alpha
    assert kernel.mbu == pytest.approx(max(read_us + alpha * write_us, write_us + alpha * read_us) / kernel.duration_us)


def test_fp32_residual_and_materialized_secondary_ports(compiled):
    spec = VectorNormKernelSpec(variant="add_rmsnorm_quant", rows=2, width=256, has_residual_add=True,
                                output_dtype="int8", quant_scale_plane="per_token_fp32")
    residual = TensorPortContract("residual", "ND", "fp32", (2, 256), (2, 256), 2048, 2048)
    payload = TensorPortContract("payload", "ND", "int8", (2, 256), (2, 256), 512, 512, scale_bytes=8)
    scales = TensorPortContract("activation_scales", "ND", "fp32", (2,), (2,), 8, 8)
    normalized = TensorPortContract("norm", "ND", "bf16", (2, 256), (2, 256), 1024, 1024)
    hw, program, kernel = _evaluate(compiled, spec, inputs=(residual,), outputs=(payload, scales, residual, normalized))
    assert program.emitted_ports == (payload, scales, residual, normalized)
    assert kernel.hbm_read_bytes == 3584
    burst = hw.microarch.hbm_burst_granule_bytes
    assert kernel.hbm_write_bytes == math.ceil((512 + 8 + 2048 + 1024) / burst) * burst


def test_deepselect_row_witness_and_output_modes(compiled):
    _, _, plan, _ = compiled
    params = DeepSelectTopKParams((16384, 16385), "unsorted", frozenset({"indices"}),
                                 DeepSelectWorkWitness(((128, 160),)))
    spec = VectorNormKernelSpec(variant="topk_sort", rows=2, width=16385, top_k=64,
                                deepselect_topk=params, compute_dtype="bf16")
    if plan.hardware_env.soc_arch != "A5":
        with pytest.raises(ValueError, match="deepselect_requires_a5"):
            _evaluate(compiled, spec, implementation="deepselect_topk_bf16")
        return
    _, program, kernel = _evaluate(compiled, spec, implementation="deepselect_topk_bf16")
    assert kernel.vector_ops == 16384 + 16385 + 128 + 160
    assert kernel.hbm_write_bytes == 512
    assert program.memory_delta.ub_peak_bytes == plan.hardware_env.microarch.ub_bytes


def _graph_op(op_id, family, deps=(), *, recipe=None, output=None):
    return vector_op(op_id=op_id, deps=deps, stage=0, layer=0, requests=(), elements=1024,
                     ops_per_element=1, dtype="bf16", family=family, phase="decode",
                     recipe=recipe or family, shape=(2, 512),
                     metadata=(("output_format", output),) if output else ())


def test_h1_7_08_plain_rmsnorm_does_not_fuse_int8_quant():
    norm = _graph_op("norm", "rmsnorm")
    quant = _graph_op("quant", "quantize", (norm.op_id,), output="int8")
    assert norm_quant((norm, quant), "bf16") == [norm, quant]


def test_pure_011_contraction_is_atomic_across_capture_boundaries():
    a, b = (_graph_op(op_id, "elementwise") for op_id in ("a", "b"))
    residual = _graph_op("add", "elementwise", ("a", "b"), recipe="residual_add")
    norm = _graph_op("norm", "rmsnorm", (residual.op_id,))
    quant = _graph_op("quant", "quantize", (norm.op_id,), output="int8")
    ops = [a, b, residual, norm, quant]
    split = {"add": (False, None), "norm": (True, 0), "quant": (True, 0)}
    assert norm_quant(ops, "bf16", capture_state=split) == ops
    fused = norm_quant(ops, "bf16", capture_state={**split, "add": split["norm"]})
    assert [(op.op_id, op.family) for op in fused] == [("a", "elementwise"), ("b", "elementwise"), ("quant", "add_rmsnorm_quant")]
    assert fused[-1].deps == ("a", "b")


def test_pure_011_compiled_rmsnorm_replay_keeps_device_work(compiled):
    spine, source, plan, op = compiled
    rank = op.occurrence_key[2]

    def evaluate(capture_mode):
        kernel = replace(op, capture_mode=capture_mode, data_deps=(), control_deps=())
        return evaluate_plan(
            replace(plan, kernels_by_rank=((rank, (kernel,)),)), source.logical, source.case,
            source.rewritten, "model", primitives=spine.primitives, primitive_table=spine.primitive_table,
            registry=spine.leaf_registry, lower=spine.lower_kernel,
        )

    eager = evaluate("eager")
    replay = evaluate("aclgraph_full")
    assert eager.kernels[0].traffic_basis == replay.kernels[0].traffic_basis == "executed_leaf"
    assert replay.kernels[0].issued_work == eager.kernels[0].issued_work
    assert replay.summary.step_span_us <= eager.summary.step_span_us
    assert replay.step_capture_summary.graph_replay_count == 1


def test_text_gated_residual_remains_owned_by_hyper_connections(compiled):
    _, _, plan, op = compiled
    assert VECTOR_DESCRIPTOR.family_name == "vector"
    assert "text_gated_residual_fusion" not in VECTOR_DESCRIPTOR.declared_feature_flags
    assert "add_rmsnorm_quant_materialize_all" not in VECTOR_DESCRIPTOR.declared_feature_flags
    foreign = replace(op, spec=HyperConnKernelSpec(variant="text_gated_residual"))
    with pytest.raises(ValueError, match="vector_leaf_binding_mismatch"):
        VECTOR_DESCRIPTOR.kernel.build_program(foreign, plan.hardware_env)
