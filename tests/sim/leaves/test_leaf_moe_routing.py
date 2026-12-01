# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""A3 replay and directional accounting regressions for the typed MoE routing leaf."""

from dataclasses import replace
from math import ceil, isfinite
from types import SimpleNamespace

import pytest
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.hub.evaluator import evaluate_plan
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.leaf_linkage import RoutingRealizationContract, TensorPortContract
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.leaf_specs import MoeRoutingKernelSpec
from mindie_agent.sim.prediction.operators.moe_routing import MOE_ROUTING_DESCRIPTOR
from mindie_agent.sim.prediction.operators.moe_routing.moe_gating_fusion import (
    _native_gating_dispatch,
)
from mindie_agent.sim.schema.step import StepRequest


@pytest.fixture(scope="module")
def pipeline():
    case = compose_case("qwen3-32b", "A3", tp=1, layers=1, prompt_tokens=16, output_tokens=2)
    registry = DefaultLeafFamilyRegistry((MOE_ROUTING_DESCRIPTOR,))
    spine = CanonicalOriginSpine(case, leaf_registry=registry)
    request = StepRequest("decode", context=16, scope="model")
    environment = spine.resolve_environment(request)
    graph = spine.build_logical_graph(request, environment)
    plan = spine.compile_physical_plan(graph, environment.hardware)
    return spine, graph, plan, spine._physical[plan.physical_plan_sha256]


def _evaluate(pipeline, spec, *, implementation="moe_gating_topk", symbol="aclnnMoeGatingTopK", hw=None, ports=()):
    spine, graph, plan, execution = pipeline
    hw = hw or plan.hardware_env
    rank, ops = plan.kernels_by_rank[0]
    first = ops[0]
    abi = replace(first.abi_binding, implementation_id=implementation, aclnn_symbol=symbol)
    op = replace(first, family="moe_routing", abi_binding=abi, spec=spec, output_ports=ports,
                 data_deps=(), control_deps=(), declared_work=ResourceWorkTerms(aiv_ops=1))
    plan = replace(plan, hardware_env=hw, kernels_by_rank=((rank, (op,)),))
    program = spine.lower_kernel(op, hw).source
    result = evaluate_plan(plan, graph, execution.case, execution.rewritten, "model", primitives=spine.primitives,
                           primitive_table=spine.primitive_table, registry=spine.leaf_registry, lower=spine.lower_kernel)
    receipt, = result.kernels
    assert receipt.traffic_basis == "executed_leaf"
    assert receipt.vector_ops == program.total_work.total_aiv_ops
    assert receipt.issued_work == program.total_work
    assert receipt.compute_ops == receipt.mfu == program.total_work.fixpipe_bytes == 0
    assert receipt.fabric_tier == "none"
    assert receipt.link_bytes == receipt.link_util == 0
    assert receipt.l2_hit_bytes == program.memory_delta.l2_hit_bytes
    assert receipt.l_star_us <= receipt.duration_us
    assert receipt.l_star_us == pytest.approx(program.lineage.theoretical_bound.l_star_us)
    assert result.summary.l_star_step_us <= result.summary.step_span_us
    assert all(isfinite(value) and 0 <= value <= 1 for value in
               (receipt.vec_mfu, receipt.mbu, receipt.read_mbu, receipt.write_mbu))
    assert program.emitted_ports == ports
    return program, receipt


def _burst(hw, *sizes):
    granule = hw.microarch.hbm_burst_granule_bytes
    return sum(ceil(size / granule) * granule for size in sizes)


@pytest.fixture(scope="module", params=("A2", "A3", "A5"))
def hardware(request):
    return resolve_hardware_env(request.param)


@pytest.mark.parametrize(("dtype", "row_bytes"), [("bf16", 256), ("fp16", 256), ("w8a8", 128),
                                                 ("fp8", 128), ("mxfp4", 68)])
def test_softmax_precision_and_roofline(pipeline, hardware, dtype, row_bytes):
    # H1-3-15. vLLM uses MoeGatingTopK with norm_type=0 on standard Ascend softmax routers.
    assert _native_gating_dispatch(SimpleNamespace(router_mode="softmax"), hash_table=False, noaux_tc=False) == (
        "aclnnMoeGatingTopK", 0,
    )
    tokens, experts, top_k = 65, 128, 8
    spec = MoeRoutingKernelSpec(variant="moe_gating_softmax_qwen", tokens=tokens, num_experts=experts,
                                top_k=top_k, dtype=dtype, renormalize=True)
    program, receipt = _evaluate(pipeline, spec, hw=hardware)
    reads = _burst(hardware, tokens * row_bytes)
    writes = _burst(hardware, tokens * top_k * 2, tokens * top_k * 4)
    assert receipt.aclnn_symbol == "aclnnMoeGatingTopK"
    assert receipt.l2_hit_bytes == 0
    assert receipt.hbm_read_bytes == program.memory_delta.hbm_read_bytes == reads
    assert receipt.hbm_write_bytes == program.memory_delta.hbm_write_bytes == writes
    ops = tokens * (5 * experts - 2 + 2 * top_k)
    assert receipt.vector_ops == ops
    fp32_peak = dict(hardware.vector_peaks_tflops)["fp32"]
    assert receipt.vec_mfu == pytest.approx(ops / (fp32_peak * 1e6 * receipt.duration_us))
    arch = hardware.microarch
    read_us = reads / (arch.hbm_read_gbps * 1e3)
    write_us = writes / (arch.hbm_write_gbps * 1e3)
    assert receipt.read_mbu == pytest.approx(read_us / receipt.duration_us)
    assert receipt.write_mbu == pytest.approx(write_us / receipt.duration_us)
    assert receipt.mbu == pytest.approx(max(read_us + arch.hbm_rw_alpha * write_us,
                                            write_us + arch.hbm_rw_alpha * read_us) / receipt.duration_us)


def _routing():
    return RoutingRealizationContract(
        "ep", "balanced", 2, 7, 8, 1, 2, 10, 5, 3, (2, 0, 1, 0), 2, 5.0, 7, 1.4,
    )


def test_pure_004_nondivisible_physical_expert_partition():
    routing = _routing()
    with pytest.raises(ValueError, match=r"experts_not_divisible_by_ep:7%2"):
        replace(routing, num_physical_experts=7, redundant_slots=0)
    assert routing.per_expert_token_counts == (2, 0, 1, 0)


@pytest.mark.parametrize(("quant_mode", "payload", "scales"), [
    ("none", 192, 0), ("dynamic_int8", 96, 4), ("dynamic_mxfp8", 96, 4), ("dynamic_mxfp4", 48, 4),
])
def test_pack_uses_local_routing_and_quantized_output_contract(pipeline, quant_mode, payload, scales):
    spec = MoeRoutingKernelSpec(variant="moe_init_routing_v3", routing=_routing(), tokens=5, hidden_size=96,
                                num_experts=8, top_k=2, quant_mode=quant_mode, expert_tokens_num_type="count")
    port = TensorPortContract("expanded_x", "ND", "bf16", (3, 96), (3, 96), 3 * payload, 3 * payload,
                              scale_bytes=3 * scales, quant_already_materialized=bool(scales))
    program, receipt = _evaluate(pipeline, spec, implementation="moe_init_routing_v3",
                                 symbol="aclnnMoeInitRoutingV3", ports=(port,))
    hw = pipeline[2].hardware_env
    assert receipt.hbm_read_bytes == _burst(hw, 10 * 4, 3 * 192)
    assert receipt.hbm_write_bytes == _burst(hw, 10 * 4, 4 * 4, 3 * payload, 3 * scales)
    assert ("quantize_rows" in {stage.stage_id for stage in program.stages}) == bool(scales)


def test_ff18_hash_and_group_selection_use_only_typed_inputs(pipeline):
    spec = MoeRoutingKernelSpec(tokens=4, num_experts=16, top_k=2, group_count=4, group_topk=2,
                                norm_type="sqrtsoftplus", has_correction_bias=True, routed_scaling_factor=2.0)
    hw = resolve_hardware_env("A5")
    grouped, _ = _evaluate(pipeline, spec, hw=hw)
    hashed, receipt = _evaluate(pipeline, replace(spec, selection_mode="hash"),
                                implementation="moe_gating_topk_hash", symbol="aclnnMoeGatingTopKHash", hw=hw)
    assert [stage.stage_id for stage in grouped.stages] == [
        "load", "score", "group_select", "expert_topk", "selected_weights", "store",
    ]
    assert [stage.stage_id for stage in hashed.stages] == ["load", "score", "selected_weights", "store"]
    assert receipt.hbm_read_bytes == _burst(hw, 4 * 16 * 2, 16 * 2, 4 * 4, 4 * 2 * 4)
    assert receipt.l2_hit_bytes == 3 * hw.microarch.l2_sector_bytes
    delta = hashed.memory_delta
    assert 0 < delta.l2_hit_bytes / (delta.l2_hit_bytes + delta.l2_miss_bytes) < 1


def test_group_list_and_weighted_unpermute(pipeline):
    group = MoeRoutingKernelSpec(variant="moe_group_list", routing=_routing())
    _, prefix = _evaluate(pipeline, group, implementation="expert_group_list_cumsum", symbol="aclnnCumsum")
    assert prefix.vector_ops == 3
    combine = MoeRoutingKernelSpec(variant="moe_unpermute_finalize", tokens=5, hidden_size=32, top_k=2)
    _, receipt = _evaluate(pipeline, combine, implementation="moe_unpermute_finalize",
                           symbol="aclnnMoeTokenUnpermute")
    assert receipt.vector_ops == 5 * 32 * 3
    hw = pipeline[2].hardware_env
    assert receipt.hbm_read_bytes == _burst(hw, 10 * 32 * 2, 10 * 4, 10 * 4)
    assert receipt.hbm_write_bytes == _burst(hw, 5 * 32 * 2)


def test_empty_routing_has_zero_work(pipeline):
    program, receipt = _evaluate(pipeline, MoeRoutingKernelSpec())
    assert program.stages == program.sync_edges == ()
    assert receipt.vector_ops == receipt.hbm_total_bytes == 0


def test_qwen_producer_emits_standard_softmax_symbol():
    case = compose_case("qwen3-30b-a3b", "A3", tp=1, ep=1, layers=1, prompt_tokens=16, output_tokens=2)
    spine = CanonicalOriginSpine(case, leaf_registry=DefaultLeafFamilyRegistry((MOE_ROUTING_DESCRIPTOR,)))
    request = StepRequest("decode", context=16, scope="model")
    environment = spine.resolve_environment(request)
    graph = spine.build_logical_graph(request, environment)
    plan = spine.compile_physical_plan(graph, environment.hardware)
    execution = spine._physical[plan.physical_plan_sha256]
    gate, = (op for rank in execution.rewritten.executable for op in rank.ops if op.recipe == "moe_gating_topk")
    params = dict(gate.metadata)
    assert (params["native_kind"], params["norm_type"]) == ("aclnnMoeGatingTopK", 0)
    assert (params["groups"], params["group_topk"]) == (1, 1)
