# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Contract and full evaluator tests for the MoE transport leaf."""

from dataclasses import replace
from math import isfinite

import pytest
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.hub.evaluator import evaluate_plan
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.hub.leaf_registry import DefaultLeafFamilyRegistry
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir import ResolvedAbiCapability
from mindie_agent.sim.ir.leaf_linkage import (
    RoutingRealizationContract,
    TensorPortContract,
    TokenRouteWitness,
)
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.leaf_specs import MoeDispatchKernelSpec
from mindie_agent.sim.ir.physical_plan import HcclCommGroup, PhysicalKernelOp
from mindie_agent.sim.prediction.execution.cohort_launch import launch_native_cohort
from mindie_agent.sim.prediction.operators.moe_transport import MOE_TRANSPORT_DESCRIPTOR
from mindie_agent.sim.prediction.runtime.engine import Engine, Resource
from mindie_agent.sim.schema.step import StepRequest


@pytest.fixture(scope="module")
def spine_case():
    case = compose_case("qwen3-32b", "A3", tp=2, layers=1, prompt_tokens=16, output_tokens=2)
    registry = DefaultLeafFamilyRegistry((MOE_TRANSPORT_DESCRIPTOR,))
    spine = CanonicalOriginSpine(case, leaf_registry=registry)
    request = StepRequest("decode", context=16, scope="model")
    env = spine.resolve_environment(request)
    graph = spine.build_logical_graph(request, env)
    plan = spine.compile_physical_plan(graph, env.hardware)
    return spine, plan, spine._physical[plan.physical_plan_sha256]


def _routing():
    routes = (
        TokenRouteWitness(0, 0, 0, 1, 0, 0),
        TokenRouteWitness(0, 0, 1, 1, 1, 1),
        TokenRouteWitness(1, 0, 0, 0, 0, 2),
        TokenRouteWitness(1, 0, 1, 1, 2, 3),
    )
    return RoutingRealizationContract("route", "balanced", 2, 4, 4, 0, 2, 4, 1, 1, (1, 0), 1,
                                      2, 3, 1.5, ordered_routes=routes)


def _op(hw, *, variant="moe_alltoallv", stage="dispatch", dtype="w8a8", width=64,
        scale=4, transport="HCCS", features=frozenset(), cached=False):
    tier = hw.fabric.tier("d2d_intra_node")
    group = HcclCommGroup("ep:0,1", (0, 1), transport, fabric_tier=tier.tier,
                          link_semantics=tier.semantics, effective_rank_peak_gbps=tier.aggregate_physical_peak_gbps(2))
    impl = {"moe_alltoallv": "moe_transport_alltoallv", "moe_alltoall": "moe_transport_alltoall",
            "moe_allgather_dispatch": "moe_transport_allgather",
            "moe_reducescatter_combine": "moe_transport_reduce_scatter"}.get(variant, f"deepep_{stage}")
    abi = ResolvedAbiCapability(impl, impl, True, None, "hccl", "caller", None, active_feature_flags=features)
    spec = MoeDispatchKernelSpec(variant=variant, stage=stage, routing=_routing(), tokens=1, hidden_size=width,
                                dispatch_dtype=dtype, combine_dtype=dtype, activation_scale_bytes=scale)
    ports = (TensorPortContract("cached_handle", "ND", "int32", (1,), (1,), 4, 4),) if cached else ()
    return PhysicalKernelOp((0, 0, 0, "transport"), ("transport",), "moe_transport", abi, (), (), spec, 0,
                            group, 0, "eager", (), (), input_ports=ports,
                            declared_work=ResourceWorkTerms(hccl_bytes=1))


def _evaluate(spine_case, hw, op):
    spine, plan, execution = spine_case
    plan = replace(plan, hardware_env=hw, kernels_by_rank=((0, (op,)),))
    result = evaluate_plan(plan, execution.logical, execution.case, execution.rewritten, "model",
                           primitives=spine.primitives, primitive_table=spine.primitive_table,
                           registry=spine.leaf_registry, lower=spine.lower_kernel)
    receipt, = result.kernels
    assert receipt.traffic_basis == "executed_leaf"
    return receipt


@pytest.mark.parametrize("sku", ("Ascend910B4", "Ascend910_9382", "Ascend950DT_9582"))
@pytest.mark.parametrize(("dtype", "row", "scales"), (
    ("bf16", 128, 0), ("fp16", 128, 0), ("w8a8", 64, 4), ("fp8", 64, 4), ("mxfp4", 32, 2),
))
def test_alltoallv_histogram_scales_payload_and_directional_roofline(spine_case, sku, dtype, row, scales):
    hw = resolve_hardware_env(sku)
    op = _op(hw, dtype=dtype, scale=scales)
    program = MOE_TRANSPORT_DESCRIPTOR.kernel.build_program(op, hw)
    assert tuple(stage.stage_id for stage in program.stages) == (
        "expert_counts_allgather", *(("scales_alltoallv",) if scales else ()), "values_alltoallv",
    )
    receipt = _evaluate(spine_case, hw, op)
    assert receipt.issued_work == program.total_work
    assert receipt.issued_work.fixpipe_bytes == receipt.compute_ops == receipt.vector_ops == 0
    assert receipt.mfu == receipt.vec_mfu == receipt.l2_hit_bytes == 0
    assert (receipt.hbm_read_bytes, receipt.hbm_write_bytes, receipt.link_bytes) == (
        16 + 2 * (row + scales), 32 + row + scales, 16 + 2 * (row + scales),
    )
    read = receipt.hbm_read_bytes / (hw.microarch.hbm_read_gbps * 1000 * receipt.duration_us)
    write = receipt.hbm_write_bytes / (hw.microarch.hbm_write_gbps * 1000 * receipt.duration_us)
    assert (receipt.read_mbu, receipt.write_mbu) == pytest.approx((read, write))
    alpha = hw.microarch.hbm_rw_alpha
    assert receipt.mbu == pytest.approx(max(read + alpha * write, write + alpha * read))
    assert receipt.fabric_tier == op.hccl_group.fabric_tier
    assert receipt.link_util == pytest.approx(
        receipt.link_bytes / (op.hccl_group.effective_rank_peak_gbps * 1000 * receipt.duration_us),
    )
    assert all(isfinite(metric) and 0 <= metric <= 1 for metric in (receipt.mbu, receipt.link_util, receipt.vec_mfu))
    assert receipt.l_star_us <= receipt.duration_us


def test_alltoallv_combine_reverses_skewed_traffic(spine_case):
    hw = resolve_hardware_env("Ascend910_9382")
    op = _op(hw, stage="combine", dtype="bf16", scale=0)
    result = _evaluate(spine_case, hw, op)
    assert (result.hbm_read_bytes, result.hbm_write_bytes, result.link_bytes) == (128, 256, 256)
    assert result.l_star_us <= result.duration_us


@pytest.mark.parametrize(("variant", "stage", "written", "ops"), (
    ("moe_allgather_dispatch", "dispatch", 256, 0), ("moe_reducescatter_combine", "combine", 128, 64),
))
def test_fixed_collective_accounting(spine_case, variant, stage, written, ops):
    hw = resolve_hardware_env("Ascend910_9382")
    receipt = _evaluate(spine_case, hw, _op(hw, variant=variant, stage=stage, dtype="bf16", scale=0))
    assert receipt.hbm_read_bytes == (256 if ops else 128)
    assert receipt.hbm_write_bytes == written
    assert receipt.link_bytes == 128
    assert receipt.vector_ops == ops
    assert receipt.issued_work.aiv_ops_by_dtype == ((("bf16", ops),) if ops else ())
    assert receipt.l_star_us <= receipt.duration_us
    if ops:
        peak = dict(hw.vector_peaks_tflops)
        assert receipt.vec_mfu == pytest.approx(ops / (peak.get("bf16", peak["vector"]) * 1e6 * receipt.duration_us))


@pytest.mark.parametrize(("dtype", "scale", "cached", "payload"), (
    ("fp8", 224, False, 7488), ("fp8", 224, True, 7424),
    ("bf16", 0, False, 14432), ("bf16", 0, True, 14368),
))
def test_deepep_deduplicates_tokens_per_destination_and_preserves_queue_trace(spine_case, dtype, scale, cached, payload):
    hw = resolve_hardware_env("Ascend950DT_9582")
    op = _op(hw, variant="moe_deepep_normal", dtype=dtype, width=7168, scale=scale, transport="URMA", cached=cached)
    op = replace(op, spec=replace(op.spec, routing=replace(op.spec.routing, top_k=6)))
    program = MOE_TRANSPORT_DESCRIPTOR.kernel.build_program(op, hw)
    assert program.execution_kind == "native_peer"
    queue = program.native_peer.queue_trace
    entry, = queue.submissions
    assert (entry.payload_bytes, entry.wqebb_count, entry.reserved_wqebbs) == (payload, 2, 4)
    assert queue.completion_drains == ((1, 1),)
    assert tuple((edge.src_stage, edge.dst_stage) for edge in program.sync_edges) == (
        ("issue_done", "peer_arrival"), ("peer_arrival", "drain_done"), ("drain_done", "consumer_ready"),
    )
    receipt = _evaluate(spine_case, hw, op)
    assert (receipt.hbm_read_bytes, receipt.hbm_write_bytes, receipt.link_bytes) == (payload + 64, payload + 128, payload)
    assert receipt.l_star_us <= receipt.duration_us


def test_deepep_ubmem_combine_reduces_at_the_actual_expert_owner(spine_case):
    hw = resolve_hardware_env("Ascend950DT_9582")
    op = _op(hw, variant="moe_deepep_low_latency", stage="combine", dtype="bf16", scale=0)
    program = MOE_TRANSPORT_DESCRIPTOR.kernel.build_program(op, hw)
    assert program.native_peer.protocol_kind == "ubmem_peer"
    assert program.native_peer.queue_trace.completion_drains == ()
    assert program.total_work.total_aiv_ops == 0
    peer = replace(op, occurrence_key=(0, 0, 1, "transport"))
    assert MOE_TRANSPORT_DESCRIPTOR.kernel.build_program(peer, hw).total_work.aiv_ops_by_dtype == (("bf16", 128),)
    assert _evaluate(spine_case, hw, op).link_bytes == 160


def test_deepep_consumer_waits_for_the_sender_arrival(spine_case):
    spine, _, _ = spine_case
    hw = resolve_hardware_env("Ascend950DT_9582")
    op = _op(hw, variant="moe_deepep_normal", dtype="bf16", scale=0, transport="URMA")
    peer = replace(op, occurrence_key=(1, 0, 1, "transport"))
    engine = Engine((Resource("link", 1e8),))
    launches = []
    for rank, operation in enumerate((op, peer)):
        lowered = spine.lower_kernel(operation, hw)
        launches.append({
            "name": f"rank{rank}", "rank_index": rank,
            "ready": engine.submit(f"ready{rank}", release=rank),
            "program": lowered.program, "payload_packet_bytes": lowered.source.native_peer.chunk_bytes,
        })
    cohort = launch_native_cohort(engine, launches)
    engine.advance()
    sent = cohort["by_rank"][1]["phases"]["payload_exchange"].time
    assert cohort["directed_edges"] == 2
    assert cohort["parents"]["rank0"].time > sent >= 1


def test_force_eplb_is_derived_from_realized_routes_and_draft_uses_its_own_witness():
    hw = resolve_hardware_env("Ascend910_9382")
    op = _op(hw, features=frozenset({"force_eplb", "sequence_parallel"}))
    registry = DefaultLeafFamilyRegistry((MOE_TRANSPORT_DESCRIPTOR,))
    leaf = registry.lookup(op).kernel
    routing = replace(op.spec.routing, routing_policy="source_force_eplb", routing_sp_enabled=True, token_shards=2)
    target = replace(op, spec=replace(op.spec, routing=routing, is_sp_enabled=True))
    assert leaf.build_program(target, hw).total_work.hccl_bytes == 152
    draft = replace(target, spec=replace(target.spec, is_draft_model=True, routing=replace(
        target.spec.routing, routing_policy="balanced", routing_sp_enabled=False, token_shards=1, is_draft_layer=True,
    )))
    assert leaf.build_program(draft, hw).total_work == leaf.build_program(op, hw).total_work
    with pytest.raises(ValueError, match="draft_force_eplb_realization"):
        leaf.build_program(replace(target, spec=replace(target.spec, is_draft_model=True)), hw)


def test_ep1_payload_uses_typed_hidden_width_once_for_already_sharded_inputs():
    hw = resolve_hardware_env("Ascend910_9382")
    op = _op(hw, variant="moe_alltoall", dtype="bf16", scale=0)
    routing = RoutingRealizationContract("ep1", "balanced", 1, 2, 2, 0, 2, 2, 1, 2, (1, 1), 2, 2, 2, 1.0)
    program = MOE_TRANSPORT_DESCRIPTOR.kernel.build_program(
        replace(op, hccl_group=None, spec=replace(op.spec, routing=routing)), hw,
    )
    assert program.total_work.hbm_read_bytes == program.total_work.hbm_write_bytes == 256
    assert program.total_work.hccl_bytes == 0
