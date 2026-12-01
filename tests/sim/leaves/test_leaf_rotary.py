# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""FF-18 rotary contracts and directional service conservation."""

from dataclasses import replace
from math import isfinite

import pytest
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.hub.evaluator import evaluate_plan
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.lowering import _kernel_spec
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.leaf_linkage import CaptureEligibility, StreamOverlapContract
from mindie_agent.sim.ir.leaf_specs import RotaryParams
from mindie_agent.sim.prediction.lowering import Builder
from mindie_agent.sim.prediction.mechanism import Geometry
from mindie_agent.sim.prediction.operators.recipe_book import recipe_book_from_mapping
from mindie_agent.sim.prediction.operators.rotary import leaf_descriptor
from mindie_agent.sim.prediction.operators.rotary.family_v41_rotary import declare
from mindie_agent.sim.schema.step import StepRequest


@pytest.fixture(scope="module")
def rotary_plan():
    registry = DefaultLeafFamilyRegistry((leaf_descriptor(),))
    spine = CanonicalOriginSpine(
        compose_case("qwen3-32b", "A3", tp=2, layers=1, prompt_tokens=16, output_tokens=2),
        leaf_registry=registry,
    )
    request = StepRequest("decode", context=16, scope="model")
    env = spine.resolve_environment(request)
    graph = spine.build_logical_graph(request, env)
    plan = spine.compile_physical_plan(graph, env.hardware)
    kernel = next(op for _, ops in plan.kernels_by_rank for op in ops if op.family == "rotary")
    return spine, graph, plan, kernel


def _evaluate(rotary_plan, kernel, hw):
    spine, graph, plan, _ = rotary_plan
    execution = spine._physical[plan.physical_plan_sha256]
    isolated = replace(kernel, data_deps=(), control_deps=())
    leaf_plan = replace(plan, hardware_env=hw, kernels_by_rank=((kernel.occurrence_key[2], (isolated,)),))
    receipt = evaluate_plan(
        leaf_plan, graph, execution.case, execution.rewritten, "model",
        primitives=spine.primitives, primitive_table=spine.primitive_table,
        registry=spine.leaf_registry, lower=spine.lower_kernel,
    )
    (result,) = receipt.kernels
    assert receipt.summary.l_star_step_us <= receipt.summary.step_span_us
    return result


@pytest.mark.parametrize("sku", ["Ascend910B4", "Ascend910_9382", "Ascend950DT_9582"])
@pytest.mark.parametrize(("dtype", "row_bytes"), [("bf16", 128), ("fp16", 128), ("w8a8", 64), ("fp8", 64), ("mxfp4", 34)])
def test_directional_roofline_across_topologies_and_storage_dtypes(rotary_plan, sku, dtype, row_bytes):
    _, _, _, base = rotary_plan
    hw = resolve_hardware_env(sku)
    precision = "fp16" if dtype == "fp16" else "fp32"
    spec = replace(base.spec, rows=128, width=64, num_heads=4, head_dim=64, input_dtype=dtype,
                   output_dtype=dtype, compute_dtype=precision, rotary=RotaryParams(64, 64, 4, 64))
    kernel = replace(base, spec=spec, stream_overlap=StreamOverlapContract(0, "compute_main", aiv_core_partition=(0,)))
    result = _evaluate(rotary_plan, kernel, hw)
    expected_ops = 3 * 128 * 64 + 32 * 32
    assert result.traffic_basis == "executed_leaf"
    assert result.vector_ops == expected_ops
    assert result.issued_work.aiv_ops_by_dtype == ((precision, expected_ops),)
    assert result.hbm_read_bytes == 128 * row_bytes + 2 * 32 * 64 * 4
    assert result.hbm_write_bytes == 128 * row_bytes
    assert result.compute_ops == result.mfu == result.issued_work.fixpipe_bytes == 0
    assert result.link_bytes == result.link_util == result.l2_hit_bytes == 0
    assert result.fabric_tier == "none"
    read_us = result.hbm_read_bytes / (hw.microarch.hbm_read_gbps * 1000)
    write_us = result.hbm_write_bytes / (hw.microarch.hbm_write_gbps * 1000)
    coupled_us = max(read_us, write_us) + hw.microarch.hbm_rw_alpha * min(read_us, write_us)
    vector_us = expected_ops / (dict(hw.vector_peaks_tflops)[precision] * 1e6)
    assert result.read_mbu == pytest.approx(read_us / result.duration_us)
    assert result.write_mbu == pytest.approx(write_us / result.duration_us)
    assert result.mbu == pytest.approx(coupled_us / result.duration_us)
    assert result.vec_mfu == pytest.approx(vector_us / result.duration_us)
    assert result.l_star_us >= max(read_us, write_us, vector_us)
    assert result.l_star_us <= result.duration_us
    assert all(isfinite(value) for value in (result.vec_mfu, result.mbu, result.link_util, result.l_star_us))


def test_ff18_inplace_slice_with_shared_coefficients_and_capture(rotary_plan):
    spine, _, _, base = rotary_plan
    capture = CaptureEligibility(True, "aclgraph_full", "device_kernel")
    overlap = StreamOverlapContract(1, "compute_main", aiv_core_partition=(1, 3, 5, 7))
    abi = replace(base.abi_binding, implementation_id="inplace_partial_rotary_mul", aclnn_symbol="aclnnInplacePartialRotaryMul")
    spec = replace(base.spec, variant="inplace_partial_rotary_mul", rows=16, width=512,
                   num_heads=8, head_dim=512, rotary=RotaryParams(64, 64, 8, 512, partial_inplace=True, interleaved=True))
    kernel = replace(base, abi_binding=abi, spec=spec, stream_id=1, stream_overlap=overlap,
                     capture_eligibility=capture, capture_mode="aclgraph_full")
    hw = resolve_hardware_env("Ascend950DT_9582")
    lowered = spine.lower_kernel(kernel, hw)
    program = lowered.source
    assert program.stream_overlap == overlap
    assert program.lineage.capture == capture
    assert program.emitted_ports == kernel.output_ports
    assert all(stage.placement[0].units[0] in overlap.aiv_core_partition for stage in program.stages)
    result = _evaluate(rotary_plan, kernel, hw)
    activation = 16 * 64 * 2
    coefficients = 2 * 2 * 64 * 4
    assert result.vector_ops == 16 * 64 * 7 // 2
    assert result.hbm_read_bytes == activation + coefficients
    assert result.hbm_write_bytes == activation
    assert result.l2_hit_bytes == coefficients
    assert program.memory_delta.l2_hit_bytes == coefficients
    assert result.issued_work.mte2_aiv_bytes == activation + 2 * coefficients
    assert result.issued_work.mte3_bytes == activation
    assert result.l2_hit_bytes / result.issued_work.mte2_aiv_bytes == pytest.approx(0.25)
    assert result.l_star_us == pytest.approx(program.lineage.theoretical_bound.l_star_us)
    assert result.l_star_us <= result.duration_us


def test_ff18_real_hub_binding_empty_and_invalid_geometry(rotary_plan):
    spine, _, plan, base = rotary_plan
    assert spine.leaf_registry.lookup(base).family_name == "rotary"
    assert _evaluate(rotary_plan, base, plan.hardware_env).traffic_basis == "executed_leaf"
    empty = spine.lower_kernel(replace(base, spec=replace(base.spec, rows=0)), plan.hardware_env).source
    assert not empty.stages
    assert empty.total_work.total_aiv_ops == empty.memory_delta.l2_miss_bytes == 0
    invalid = replace(base.spec, rotary=replace(base.spec.rotary, rotary_width=3))
    with pytest.raises(ValueError, match="rotary_invalid_token_head_geometry"):
        spine.lower_kernel(replace(base, spec=invalid), plan.hardware_env)


def test_ff18_v41_caller_keeps_q_kv_and_inverse_boundaries(rotary_plan):
    spine, graph, plan, base = rotary_plan
    model = spine.case.model
    builder = Builder("s0.l0", model.layer_plans[0], 0, (), model, "decode")
    for name, dep, heads in (("q_rotary", "q", 8), ("kv_rotary", "kv", 1),
                             ("output_inverse_rotary", "attention", 8)):
        declare(builder, name=name, deps=(dep,), tokens=1, heads=heads, head_dim=512,
                rotary_width=64, inverse=name == "output_inverse_rotary")
    assert [op.deps for op in builder.ops] == [("q",), ("kv",), ("attention",)]
    recipe_book = recipe_book_from_mapping({"lowerings": {"v41_rotary": {"implementation": "v41_partial_rotary"}}})
    hw = plan.hardware_env
    arch = hw.microarch
    geometry = Geometry(arch.aic_count, {"vector": arch.aiv_count}, {"ub": arch.ub_bytes})
    for op, heads in zip(builder.ops, (8, 1, 8), strict=True):
        assert op.source_boundary == "kernel"
        _, legacy = recipe_book.prepare(op, geometry)
        assert legacy.work.resources["mte3"] == heads * 64 * 2
        spec = _kernel_spec(op, dict(op.metadata), graph, base.abi_binding, ())
        assert spec.variant == "inplace_partial_rotary_mul"
        assert spec.rotary == RotaryParams(64, 64, heads, 512, partial_inplace=True, interleaved=True)
        issued = spine.lower_kernel(replace(base, spec=spec), hw).source.total_work
        assert issued.mte3_bytes == heads * 64 * 2
