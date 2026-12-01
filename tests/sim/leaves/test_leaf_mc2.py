# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""MC2 leaf conservation through the canonical evaluator."""

from dataclasses import replace
from math import isfinite

import pytest
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.hub.evaluator import evaluate_plan
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.leaf_linkage import (
    RoutingRealizationContract,
    StreamOverlapContract,
    TokenRouteWitness,
)
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.leaf_specs import MoeDispatchKernelSpec
from mindie_agent.sim.ir.physical_plan import (
    HcclCommGroup,
    PersistentBufferSpec,
    PhysicalTensorLayout,
)
from mindie_agent.sim.prediction.operators.mc2 import MC2_LEAF_DESCRIPTOR
from mindie_agent.sim.schema.step import StepRequest


@pytest.fixture(scope="module")
def simulated():
    registry = DefaultLeafFamilyRegistry((MC2_LEAF_DESCRIPTOR,))
    spine = CanonicalOriginSpine(
        compose_case("qwen3-32b", "A3", layers=1, tp=2, prompt_tokens=16, output_tokens=2),
        leaf_registry=registry,
    )
    request = StepRequest("decode", context=16, scope="model")
    env = spine.resolve_environment(request)
    graph = spine.build_logical_graph(request, env)
    plan = spine.compile_physical_plan(graph, env.hardware)
    return spine, registry, env, graph, plan, spine._physical[plan.physical_plan_sha256]


def _routing():
    routes = (
        TokenRouteWitness(0, 0, 0, 0, 0, 0),
        TokenRouteWitness(0, 0, 1, 1, 0, 1),
        TokenRouteWitness(0, 1, 0, 1, 0, 2),
        TokenRouteWitness(1, 0, 0, 0, 0, 3),
    )
    return RoutingRealizationContract(
        "mc2", "skewed", 2, 2, 2, 0, 2, 4, 2, 2, (2,), 1, 2, 2, 1, ordered_routes=routes
    )


def _occurrence(plan, implementation, spec, *, arch="A3", providers=frozenset(), **bindings):
    rank, candidates = plan.kernels_by_rank[0]
    base = candidates[0]
    hw = plan.hardware_env
    hw = replace(
        hw, soc_arch=arch, runtime_env=replace(hw.runtime_env, installed_providers=providers)
    )
    tier = hw.fabric.tier("d2d_intra_node")
    group = HcclCommGroup(
        "ep:0,1",
        (0, 1),
        "HCCS",
        fabric_tier=tier.tier,
        link_semantics=tier.semantics,
        effective_rank_peak_gbps=tier.aggregate_physical_peak_gbps(2),
    )
    abi = replace(
        base.abi_binding,
        implementation_id=implementation,
        aclnn_symbol=implementation,
        abi_available=True,
        active_feature_flags=frozenset(),
        **bindings,
    )
    kernel = replace(
        base,
        occurrence_key=(0, 0, rank, "mc2-test"),
        family="mc2",
        spec=spec,
        inputs=(),
        outputs=(),
        input_ports=(),
        output_ports=(),
        abi_binding=abi,
        data_deps=(),
        control_deps=(),
        hccl_group=group,
        declared_work=ResourceWorkTerms(hccl_bytes=1),
        stream_overlap=StreamOverlapContract(0, "comm_hccl_ep_mc2"),
    )
    return hw, kernel


def _evaluate(simulated, hw, kernel, *, buffers=()):
    spine, registry, env, graph, plan, compiled = simulated
    plan = replace(
        plan, hardware_env=hw, kernels_by_rank=((0, (kernel,)),), persistent_buffers=buffers
    )
    result = evaluate_plan(
        plan,
        graph,
        compiled.case,
        compiled.rewritten,
        "model",
        primitives=spine.primitives,
        primitive_table=spine.primitive_table,
        registry=registry,
        lower=spine.lower_kernel,
    )
    (receipt,) = result.kernels
    assert receipt.traffic_basis == "executed_leaf"
    assert receipt.l_star_us <= receipt.duration_us + 1e-9
    for rate in (
        receipt.mfu,
        receipt.vec_mfu,
        receipt.read_mbu,
        receipt.write_mbu,
        receipt.link_util,
    ):
        assert isfinite(rate) and 0 <= rate <= 1
    return result, receipt


@pytest.mark.parametrize(
    ("arch", "dtype", "wire"), [("A2", "fp16", 2060), ("A3", "bf16", 2060), ("A5", "bf16", 2560)]
)
def test_dispatch_arch22_bf16_and_fullmesh(simulated, arch, dtype, wire):
    spine, _, _, _, plan, _ = simulated
    spec = MoeDispatchKernelSpec(
        routing=_routing(), tokens=2, hidden_size=1024, dtype=dtype, dispatch_dtype=dtype
    )
    impl = "mc2_dispatch_arch35" if arch == "A5" else "mc2_dispatch_arch22"
    hw, kernel = _occurrence(plan, impl, spec, arch=arch, comm_quant_mode=0)
    program = spine.lower_kernel(kernel, hw).source
    assert program.total_work.hccl_bytes == 2 * wire
    assert program.total_work.hbm_read_bytes == 4096 + 2 * wire
    assert program.total_work.hbm_write_bytes == 4096 + wire
    assert program.memory_delta.l2_hit_bytes == 0
    assert {edge.src_stage: edge.dst_stage for edge in program.sync_edges} == {
        "issue_done": "peer_transfer",
        "peer_transfer": "peer_arrival",
        "peer_arrival": "drain_done",
        "drain_done": "consumer_ready",
    }
    _, receipt = _evaluate(simulated, hw, kernel)
    assert receipt.link_bytes == 2 * wire
    assert receipt.hbm_read_bytes == program.total_work.hbm_read_bytes
    assert receipt.hbm_write_bytes == program.total_work.hbm_write_bytes
    assert receipt.read_mbu > 0 and receipt.write_mbu > 0 and receipt.link_util > 0


def test_allgather_and_hierarchy_follow_typed_bindings(simulated):
    spine, _, _, _, plan, _ = simulated
    spec = MoeDispatchKernelSpec(routing=_routing(), tokens=2, hidden_size=1024)
    hw, gather = _occurrence(plan, "moe_allgather_dp_pcp", spec, comm_quant_mode=0)
    _, receipt = _evaluate(simulated, hw, gather)
    assert receipt.link_bytes == 4096
    hw, dispatch = _occurrence(plan, "mc2_dispatch_arch22", spec, comm_quant_mode=0)
    full = spine.lower_kernel(dispatch, hw).source
    hierarchical = replace(
        dispatch, abi_binding=replace(dispatch.abi_binding, mc2_comm_alg="hierarchy")
    )
    hier = spine.lower_kernel(hierarchical, hw).source
    assert hier.stages[1].latency_ms > full.stages[1].latency_ms
    assert hier.total_work.hccl_bytes == full.total_work.hccl_bytes
    _evaluate(simulated, hw, hierarchical)


def test_a5_mxfp4_dispatch_and_mxfp8_combine(simulated):
    spine, _, _, _, plan, _ = simulated
    spec = MoeDispatchKernelSpec(
        routing=_routing(), tokens=2, hidden_size=1024, dispatch_dtype="mxfp4"
    )
    hw, dispatch = _occurrence(plan, "mc2_dispatch_arch35", spec, arch="A5", comm_quant_mode=4)
    _, dispatch_receipt = _evaluate(simulated, hw, dispatch)
    assert dispatch_receipt.link_bytes == 2048
    assert dispatch_receipt.vector_ops == 6144
    combine = replace(
        dispatch,
        abi_binding=replace(dispatch.abi_binding, implementation_id="mc2_combine_arch35"),
        spec=replace(spec, stage="combine", variant="mc2_combine"),
    )
    program = spine.lower_kernel(combine, hw).source
    assert program.total_work.hccl_bytes == 3072
    assert dict(program.total_work.aiv_ops_by_dtype)["fp32"] == 14336
    _, combine_receipt = _evaluate(simulated, hw, combine)
    assert combine_receipt.link_bytes == 3072
    assert combine_receipt.vec_mfu > 0


def test_megamoe_provider_fixpipe_and_persistent_accounting(simulated):
    spine, _, _, _, plan, _ = simulated
    spec = MoeDispatchKernelSpec(
        variant="megamoe_fused",
        stage="fused_dispatch_ffn_combine",
        routing=_routing(),
        tokens=2,
        hidden_size=1024,
        intermediate_size=256,
        symmetric_recv_buffer_bytes=8192,
    )
    hw, kernel = _occurrence(plan, "cann_megamoe_fusion", spec, fused_mc2_mode=2)
    with pytest.raises(ValueError, match="optional_package_unavailable"):
        spine.lower_kernel(kernel, hw)
    hw = replace(
        hw,
        runtime_env=replace(
            hw.runtime_env, installed_providers=frozenset({"cann_ops_transformer"})
        ),
    )
    work = spine.lower_kernel(kernel, hw).source.total_work
    assert work.aic_flops == (("bf16", 6 * 2 * 1024 * 256),)
    assert work.fixpipe_bytes == 2 * (2 * 256 + 1024) * 4
    assert work.hbm_read_bytes == 4096 + 3 * 1024 * 256 * 2
    assert work.hbm_write_bytes == 4096
    layout = PhysicalTensorLayout("symbuf", (8192,), (8192,), "ND", "uint8", 8192, 8192)
    buffer = PersistentBufferSpec("ep:0", "megamoe_symbuf", 0, layout)
    result, receipt = _evaluate(simulated, hw, kernel, buffers=(buffer,))
    baseline, _ = _evaluate(simulated, hw, kernel)
    assert result.memory.persistent_buffers_bytes - baseline.memory.persistent_buffers_bytes == 8192
    assert receipt.issued_work.fixpipe_bytes == work.fixpipe_bytes
    assert receipt.mfu > 0 and receipt.vec_mfu > 0
    assert spine.lower_kernel(kernel, hw).source.memory_delta.persistent_delta_bytes == 8192


def test_tp_mc2_overlap_preserves_stream_contract(simulated):
    spine, registry, _, _, plan, _ = simulated
    spec = MoeDispatchKernelSpec(
        stage="mc2_gemm", variant="mc2_all_gather_matmul", tokens=2, hidden_size=1024
    )
    hw, kernel = _occurrence(plan, "mc2_all_gather_matmul", spec, comm_quant_mode=0)
    stream = replace(kernel.stream_overlap, overlap_group_id="tp", aic_core_partition=(0,))
    work = ResourceWorkTerms(
        aic_flops=(("bf16", 8192),), hbm_read_bytes=4096, fixpipe_bytes=4096, hccl_bytes=4096
    )
    kernel = replace(
        kernel,
        stream_overlap=stream,
        declared_work=work,
        abi_binding=replace(kernel.abi_binding, active_feature_flags=frozenset({"tp_mc2_overlap"})),
    )
    assert registry.feature_owner("tp_mc2_overlap") is MC2_LEAF_DESCRIPTOR
    program = spine.lower_kernel(kernel, hw).source
    assert program.stream_overlap == stream
    _, receipt = _evaluate(simulated, hw, kernel)
    assert receipt.issued_work.fixpipe_bytes == 4096
    assert receipt.compute_ops == 8192


def test_a5_mixed_routed_and_shared_experts(simulated):
    spine, _, _, _, plan, _ = simulated
    a5 = CanonicalOriginSpine(
        compose_case("qwen3-32b", "A5", layers=1, tp=2, prompt_tokens=16, output_tokens=2)
    )
    a5_hw = a5.resolve_environment(StepRequest("decode", context=16, scope="model")).hardware
    spec = MoeDispatchKernelSpec(
        variant="megamoe_fused",
        stage="fused_dispatch_ffn_combine",
        routing=_routing(),
        tokens=2,
        hidden_size=1024,
        intermediate_size=256,
        dispatch_dtype="mxfp4",
    )
    hw, kernel = _occurrence(
        replace(plan, hardware_env=a5_hw),
        "cann_megamoe_fusion",
        spec,
        arch="A5",
        fused_mc2_mode=3,
        providers=frozenset({"cann_ops_transformer"}),
    )
    inputs = (
        PhysicalTensorLayout("hidden", (2, 1024), (2, 1024), "ND", "bf16", 4096, 4096),
        PhysicalTensorLayout(
            "routed_weight",
            (1, 1024, 768),
            (1, 1024, 768),
            "FRACTAL_NZ",
            "mxfp4",
            393216,
            417792,
            24576,
        ),
        PhysicalTensorLayout(
            "shared_weight",
            (1, 1024, 768),
            (1, 1024, 768),
            "FRACTAL_NZ",
            "mxfp8",
            786432,
            811008,
            24576,
        ),
    )
    kernel = replace(kernel, inputs=inputs)
    program = spine.lower_kernel(kernel, hw).source
    flops = 6 * 2 * 1024 * 256
    assert dict(program.total_work.aic_flops) == {"mxfp4": flops, "mxfp8": flops}
    assert program.total_work.hbm_read_bytes == sum(t.physical_bytes for t in inputs)
    _, receipt = _evaluate(simulated, hw, kernel)
    cube_us = sum(flops / (hw.native_cube_peak_tflops(dtype) * 1e6) for dtype in ("mxfp4", "mxfp8"))
    assert receipt.mfu == pytest.approx(cube_us / receipt.duration_us)
    with pytest.raises(ValueError, match="mc2_fused_ineligible_abi"):
        spine.lower_kernel(replace(kernel, spec=replace(spec, has_shared_expert_overlap=True)), hw)
