# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Typed collective leaf accounting and single-family replay."""

from dataclasses import replace
from math import isfinite

import pytest
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.hub.evaluator import evaluate_plan
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.leaf_specs import CollectiveKernelSpec
from mindie_agent.sim.ir.physical_plan import HcclCommGroup
from mindie_agent.sim.prediction.operators.collectives.leaf import COLLECTIVES_DESCRIPTOR
from mindie_agent.sim.schema.step import StepRequest


@pytest.fixture(scope="module", params=("A2", "A3", "A5"))
def pipeline(request):
    case = compose_case("qwen3-32b", request.param, tp=2, layers=1, prompt_tokens=16, output_tokens=2)
    registry = DefaultLeafFamilyRegistry((COLLECTIVES_DESCRIPTOR,))
    spine = CanonicalOriginSpine(case, leaf_registry=registry)
    step = StepRequest("decode", context=16, scope="model")
    environment = spine.resolve_environment(step)
    graph = spine.build_logical_graph(step, environment)
    plan = spine.compile_physical_plan(graph, environment.hardware)
    execution = spine._physical[plan.physical_plan_sha256]
    op = next(op for _, ops in plan.kernels_by_rank for op in ops if op.spec.kind == "collective")
    return spine, plan, execution, op


def _kernel(pipeline, spec, ranks=(0, 1, 2, 3), *, mode=None, tier_name=None):
    _, plan, _, op = pipeline
    fabric = plan.hardware_env.fabric
    tier = (fabric.tier(tier_name) if tier_name else fabric.resolve_tier_for_group(
        len(ranks), spans_packages=True, spans_nodes=False, spans_pods=False,
    ))
    group = HcclCommGroup("test", ranks, "HCCS", fabric_tier=tier.tier, link_semantics=tier.semantics,
                          effective_rank_peak_gbps=tier.aggregate_physical_peak_gbps(len(ranks)))
    return replace(op, family="collectives", spec=spec, hccl_group=group,
                   abi_binding=replace(op.abi_binding, implementation_id=spec.collective,
                                       hccl_expansion_mode=mode, active_feature_flags=frozenset()),
                   data_deps=(), control_deps=(), stream_overlap=None)


def _evaluate(pipeline, op, hw=None):
    spine, plan, execution, _ = pipeline
    plan = replace(plan, hardware_env=hw or plan.hardware_env, kernels_by_rank=((op.occurrence_key[2], (op,)),))
    result = evaluate_plan(
        plan, execution.logical, execution.case, replace(execution.rewritten, executable=()), "model",
        primitives=spine.primitives, primitive_table=spine.primitive_table,
        registry=spine.leaf_registry, lower=spine.lower_kernel,
    )
    receipt, = result.kernels
    return receipt


@pytest.mark.parametrize("dtype,block", [("bf16", 2), ("fp16", 2), ("w8a8", 1), ("fp8", 1), ("mxfp4", 17)])
@pytest.mark.parametrize("algorithm", ["ring", "fullmesh", "hd"])
def test_h203a_allreduce_conserves_work_at_each_precision(pipeline, dtype, block, algorithm):
    hw = pipeline[1].hardware_env
    payload = 4096 * block
    spec = CollectiveKernelSpec(collective="allreduce", payload_bytes=payload, dtype=dtype, algorithm=algorithm)
    op = _kernel(pipeline, spec)
    program = pipeline[0].lower_kernel(op, hw).source
    receipt = _evaluate(pipeline, op)
    issued = receipt.issued_work
    assert receipt.traffic_basis == "executed_leaf"
    assert issued.hccl_bytes == 3 * payload // 2
    assert (receipt.hbm_read_bytes, receipt.hbm_write_bytes) == (9 * payload // 4, 3 * payload // 2)
    assert (receipt.compute_ops, issued.fixpipe_bytes, receipt.l2_hit_bytes) == (0, 0, 0)
    expected_ops = 3072 * (32 if dtype == "mxfp4" else 1) if hw.soc_arch != "A5" else 0
    assert receipt.vector_ops == expected_ops
    precision = {"bf16": "bf16", "fp16": "fp16", "w8a8": "int8", "fp8": "fp32", "mxfp4": "fp32"}[dtype]
    assert issued.aiv_ops_by_dtype == (((precision, expected_ops),) if expected_ops else ())
    assert receipt.link_bytes == issued.hccl_bytes
    assert receipt.vec_mfu == pytest.approx(issued.vector_time_us(dict(hw.vector_peaks_tflops)) / receipt.duration_us)
    assert receipt.read_mbu == pytest.approx(receipt.hbm_read_bytes / (hw.microarch.hbm_read_gbps * 1000 * receipt.duration_us))
    assert receipt.write_mbu == pytest.approx(receipt.hbm_write_bytes / (hw.microarch.hbm_write_gbps * 1000 * receipt.duration_us))
    assert receipt.link_util == pytest.approx(issued.hccl_bytes / (op.hccl_group.effective_rank_peak_gbps * 1000 * receipt.duration_us))
    assert receipt.issued_work == program.total_work
    assert program.lineage.theoretical_bound.l_star_us <= receipt.duration_us
    assert receipt.l_star_us <= receipt.duration_us
    assert all(isfinite(value) and 0 <= value <= 1 for value in (
        receipt.mfu, receipt.vec_mfu, receipt.mbu, receipt.read_mbu, receipt.write_mbu, receipt.link_util,
    ))


def test_wire_matrix_charges_skew_and_direction(pipeline):
    spine, plan, _, _ = pipeline
    spec = CollectiveKernelSpec(collective="alltoallv", payload_matrix_bytes=((0, 128, 512), (32, 0, 0), (64, 0, 0)))
    op = _kernel(pipeline, spec, ranks=(0, 1, 2))
    leaf = spine.lower_kernel(op, plan.hardware_env).source
    receipt = _evaluate(pipeline, op)
    assert (leaf.total_work.hccl_bytes, receipt.hbm_read_bytes, receipt.hbm_write_bytes) == (640, 640, 96)
    tier = plan.hardware_env.fabric.tier(op.hccl_group.fabric_tier)
    demand = {"per_pair": 512, "shared": 736, "per_port": 640, "direct": 640}[tier.semantics]
    cut = demand / (tier.physical_peak_gbps * tier.rails * 1000)
    if tier.switch_capacity_gbps is not None:
        cut = max(cut, 736 / (tier.switch_capacity_gbps * 1000))
    assert leaf.lineage.theoretical_bound.link_floor_us == pytest.approx(cut)
    assert receipt.l_star_us <= receipt.duration_us
    with pytest.raises(ValueError, match="shape_mismatch"):
        spine.lower_kernel(replace(op, spec=replace(spec, payload_matrix_bytes=((0, 1), (1, 0)))), plan.hardware_env)


def test_s501_abi_executor_and_ep_buffer_are_typed(pipeline):
    spine, plan, _, _ = pipeline
    hw = plan.hardware_env
    spec = CollectiveKernelSpec(comm_axis="ep", algorithm="fullmesh", payload_bytes=16 << 20, hop_startup_us=1)
    op = _kernel(pipeline, spec)
    runtime = replace(hw.runtime_env, hccl_buffsize_mib=16, hccl_buffsize_ep_mib=1, hccl_op_expansion_mode="AIV")
    hw = replace(hw, runtime_env=runtime)
    aiv = spine.lower_kernel(op, hw).source
    mode = "CCU_SCHED" if hw.soc_arch == "A5" else "SDMA"
    alternate = spine.lower_kernel(replace(op, abi_binding=replace(op.abi_binding, hccl_expansion_mode=mode)), hw).source
    assert aiv.lineage.core_type == "AIV"
    assert alternate.lineage.core_type == ("HCCL" if mode == "CCU_SCHED" else "AICPU")
    assert aiv.total_work.total_aiv_ops > 0
    assert alternate.total_work.total_aiv_ops == 0
    assert alternate.total_work.mte2_aiv_bytes == alternate.total_work.mte3_bytes == 0
    inherited = spine.lower_kernel(op, replace(hw, runtime_env=replace(runtime, hccl_buffsize_ep_mib=None))).source
    assert aiv.total_work == inherited.total_work
    assert sum(s.latency_ms for s in aiv.stages) > sum(s.latency_ms for s in inherited.stages)


def test_ff18_descriptor_consumes_bound_features_and_output_ports(pipeline):
    spine, plan, _, _ = pipeline
    op = _kernel(pipeline, CollectiveKernelSpec(collective="allgather", dtype="w8a8", payload_bytes=768))
    feature = "pcp_w8a8_quantized_allgather"
    op = replace(op, abi_binding=replace(op.abi_binding, active_feature_flags=frozenset({feature})))
    leaf = spine.lower_kernel(op, plan.hardware_env).source
    receipt = _evaluate(pipeline, op)
    assert spine.leaf_registry.feature_owner(feature) is COLLECTIVES_DESCRIPTOR
    assert receipt.active_feature_flags == frozenset({feature})
    assert leaf.emitted_ports == op.output_ports
    assert (receipt.hbm_read_bytes, receipt.hbm_write_bytes, leaf.total_work.hccl_bytes) == (2304, 2304, 2304)


@pytest.mark.parametrize("collective,read,write", [("send", 8192, 0), ("recv", 0, 8192)])
def test_directional_p2p_uses_communicator_tier(pipeline, collective, read, write):
    hw = pipeline[1].hardware_env
    tier = hw.fabric.tier("d2d_inter_node")
    spec = CollectiveKernelSpec(collective=collective, algorithm="direct", payload_bytes=8192)
    op = _kernel(pipeline, spec, ranks=(0, hw.fabric.ranks_per_node), tier_name=tier.tier)
    op = replace(op, hccl_group=replace(op.hccl_group, transport="RoCE"))
    receipt = _evaluate(pipeline, op)
    assert receipt.fabric_tier == tier.tier
    assert (receipt.hbm_read_bytes, receipt.hbm_write_bytes, receipt.link_bytes) == (read, write, 8192)
    assert receipt.l_star_us <= receipt.duration_us
