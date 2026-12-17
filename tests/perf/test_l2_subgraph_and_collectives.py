# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""L2 lowered model topology, observed transport floors, and Profiler plan compilation."""

from dataclasses import replace
from math import prod

import pytest
from mindie_agent.contracts.codec import CODEC
from mindie_agent.contracts.ir.spine import ExecutionPlan
from mindie_agent.profiler.bench.planner import BackendCapabilities, compile_gang, compile_wire_case
from mindie_agent.profiler.sources.errors import ProfilerUsageError
from mindie_agent.profiler.sources.sources_csv import CsvSource, probe_csv
from mindie_agent.sim.prediction.collectives.protocol import lower_collective
from mindie_agent.sim.prediction.collectives.topology import Topology
from mindie_agent.sim.prediction.network.peaks import occurrence_transport_bound_ms
from mindie_agent.sim.prediction.sharding.ports_geometry import resolve_op_comm_group_spec_logical
from tests.perf.conftest import DEEPSEEK, GDN, QWEN_DENSE, QWEN_MOE, ROOT

pytestmark = pytest.mark.tier0

QWEN_DENSE_A3 = replace(QWEN_DENSE, chip="Ascend910_9362")
# Compare typed operations in launch order. The next add-RMSNorm consumes the FFN residual.
QWEN_ATTENTION = "rmsnorm gemm/gqa.qkv rotary cache_store gqa gemm/gqa.output allreduce add_rmsnorm"
DENSE_FFN = "gemm/dense_mlp.gate_up swiglu gemm/dense_mlp.down allreduce"
ROUTED_EXPERTS = "grouped_gemm/moe.expert.up swiglu grouped_gemm/moe.expert.down"
MOE_FFN = (
    f"router/moe.router view view moe_gating_topk mc2_protocol {ROUTED_EXPERTS} "
    "mc2_protocol allgather view"
)
MLA_ATTENTION = (
    "rmsnorm mla_prolog mla gemm/mla.v_expand view gemm/mla.o allreduce add_rmsnorm"
)
GDN_ATTENTION = (
    "elementwise rmsnorm gemm/gdn.qkvz gemm/gdn.beta_alpha short_convolution "
    "view view view view view gdn gated_rmsnorm gemm/gdn.o allreduce elementwise add_rmsnorm"
)
GDN_FFN = (
    f"router/moe.router moe_gating_topk routing {ROUTED_EXPERTS} routing "
    "gemm/moe.shared.gate_up swiglu gemm/moe.shared.down router/moe.router sigmoid mul add allreduce"
)


@pytest.mark.parametrize(("workload", "expected_layer", "state_op"), [
    pytest.param(QWEN_DENSE_A3, QWEN_ATTENTION + " " + DENSE_FFN, None, id="qwen3-32b-a3"),
    pytest.param(QWEN_MOE, QWEN_ATTENTION + " " + MOE_FFN, None, id="qwen3-30b-a3b-a3"),
    pytest.param(DEEPSEEK, MLA_ATTENTION + " " + DENSE_FFN, None, id="deepseek-v3-a3"),
    pytest.param(replace(DEEPSEEK, model="deepseek-r1"), MLA_ATTENTION + " " + DENSE_FFN,
                 None, id="deepseek-r1-a3"),
    pytest.param(GDN, GDN_ATTENTION + " " + GDN_FFN, "gdn", id="qwen3.6-gdn-a5"),
])
def test_model_lowered_node_sequence_and_collective_bindings(workload, expected_layer,
                                                             state_op, perf):
    perf.scenario(workload)
    with perf.stage("decode/topology"):
        case, _, compiled, receipt, _ = workload.evaluate_step(phase="decode", tokens=1)
        nodes = dict(compiled.build_result.nodes_by_rank)[0]
        ids = {node.op_id for node in nodes}
        perf.check("unique_node_count", len(nodes), len(ids), culprit="topology: graph node identities")
        first_layer = [node for node in nodes if node.layer_idx == 0]
        actual = [
            f"{node.semantic_kind}/{role.value.value}" if role.present else node.semantic_kind
            for node in first_layer for role in (node.logical_attrs.linear_role,)
        ]
        expected = expected_layer.split()
        perf.check("layer0_operator_count", len(expected), len(actual), culprit="topology: s0.l0")
        for index, (want, got) in enumerate(zip(expected, actual, strict=True)):
            perf.check("ordered_operator", want, got, culprit=f"topology: s0.l0 node[{index}]/{want}")
        perf.check("empty_producers", [], [node.op_id for node in first_layer if not node.logical_outputs],
                   culprit="topology: SSA producers")
        if "gqa" in expected:
            # The split kernel owns both RMSNorms, rotary embedding and the unrotated V output.
            rotary, = (node for node in first_layer if node.semantic_kind == "rotary")
            perf.check("qk_norm_width", 128, rotary.execution.pointwise.reduction_width.value,
                       culprit="topology: fused QK normalization")
            perf.check("qkv_ports", ("query", "key", "value"), tuple(o.name for o in rotary.logical_outputs),
                       culprit="topology: split QKV")
        if "mla_prolog" in expected:
            prolog, = (node for node in first_layer if node.semantic_kind == "mla_prolog")
            outputs = {o.name: o.shape for o in prolog.logical_outputs}
            perf.check("absorbed_query", (workload.batch, 32, 512), outputs["query_out"],
                       culprit="topology: MLA folded query")
            perf.check("rotary_query", (workload.batch, 32, 64), outputs["query_rope_out"],
                       culprit="topology: MLA rotary query")
        if state_op is not None:
            recurrent = [node for node in nodes if node.semantic_kind == state_op]
            perf.check("recurrent_layers", list(range(workload.layers)), [node.layer_idx for node in recurrent],
                       culprit=f"topology: {state_op}")
    with perf.stage("decode/collective_group_sizes"):
        comm_count = 0
        for logical in nodes:
            if logical.semantic_kind not in {"allreduce", "allgather", "alltoall", "reduce_scatter"}:
                continue
            collective = f"comm: {logical.op_id} ({logical.semantic_kind})"
            axis_slot = logical.sharding.group_axis if logical.sharding.group_axis.present else logical.sharding.comm_axis
            axis = axis_slot.value.value if axis_slot.present else ""
            widths = {"tp": workload.tp, "ep": workload.ep, "etp": case.runtime.parallel.etp,
                      "dp": workload.dp}
            if axis in widths:
                _, actual_width = resolve_op_comm_group_spec_logical(logical, case.runtime.parallel)
                perf.check("group_size", widths[axis], actual_width, culprit=collective,
                           details={"axis": axis, "world_size": len(case.machine.dies)})
                comm_count += 1
        perf.check("checked_collectives", 0, comm_count, relation="gt", culprit="comm: lowered groups")
        perf.check("certified_node_count", 0, len(receipt.kernels), relation="gt", culprit="physical bound witness")
        for kernel in receipt.kernels:
            perf.check("l_star_us", kernel.duration_us, kernel.l_star_us, relation="le",
                       culprit=f"physical bound: {kernel.occurrence_key}")
            perf.check("physical_gap_us", kernel.duration_us - kernel.l_star_us, kernel.gap_vs_l_star_us,
                       relation="close", abs_tol=1e-6, culprit=f"physical bound: {kernel.occurrence_key}")


def test_observed_a5_tp2_allreduce_communication_floor(perf):
    workload = replace(GDN, model="qwen3.6-27b", batch=12)
    perf.scenario(workload)
    with perf.stage("decode/layer0/a5_hccl_capture"):
        capture = ROOT / "tests/profiler/fixtures/hccl/qwen36_tp2_c12_layer0.csv"
        events = tuple(CsvSource(probe_csv(capture), rank_id="0", rank_index=0).iter_events(strict=True))
        event = next(row for row in events if row.name == "hcom_allReduce__503_2_1")
        # The adjacent FFN HCOM envelope follows the 48 × 5120 BF16 output in this capture.
        case = workload.compose()
        topology = Topology(case.machine, case.runtime.parallel)
        payload = prod((48, 5120, 2))
        collective = lower_collective("allreduce", (0, 1), topology, payload, dtype="bf16")
        transport = collective.evaluated_transport_receipt(op_id=event.name)
        bound_ms = occurrence_transport_bound_ms(transport)[0]
        perf.check("observed_duration_ns", 39_713, event.duration_ns, culprit=event.name)
        perf.check("l_star_ns", event.duration_ns, bound_ms * 1e6, relation="le", culprit=event.name,
                   details={"payload_bytes": payload, "source": capture.name, "rank": 0})


def _collective_case(width, builder, payload, reversed_ranks):
    # Qwen TP activation shards, in either natural or explicitly ordered placement.
    world = tuple(range(16))
    order = tuple(reversed(range(width))) if reversed_ranks else ()
    node = {"node_id": "tp_reduce", "kind": "collective", "builder": builder, "dtype": "bf16",
            "shape": {"bytes": payload, "group_size": width}, "group": "tp"}
    return {"nodes": [node], "parallel": {"tp": width}, "group_ranks": order,
            "timed_boundary": {"include": ["tp_reduce"]}}, world, order


@pytest.mark.parametrize("width", [2, 4, 8, 16])
@pytest.mark.parametrize("builder", ["all_reduce", "all_gather"])
@pytest.mark.parametrize("reversed_ranks", [False, True], ids=["cosets", "explicit-order"])
def test_profiler_sixteen_collective_compilations(width, builder, reversed_ranks, perf):
    perf.scenario(replace(QWEN_MOE, tp=width, dp=16 // width, ep=1), "profiler.plan")
    with perf.stage(f"s1_joint/{builder}/tp{width}/world16"):
        case, world, order = _collective_case(width, builder, 2 * 2048 * 2, reversed_ranks)
        caps = BackendCapabilities(preserves_group_order=True)
        plan = compile_wire_case(case, len(world), stage="s1_joint", caps=caps)
        expected = (tuple(sorted(order)),) if order else tuple(
            world[i:i + width] for i in range(0, len(world), width))
        perf.check("execution_plan_type", ExecutionPlan, type(plan), culprit="profiler planner")
        perf.check("world_size", len(world), len(plan.world_ranks), culprit="profiler planner world")
        perf.check("case_ranks", tuple(rank for group in expected for rank in group), plan.case_ranks,
                   culprit="profiler planner case ranks")
        perf.check("timed_collective_partition", expected, tuple(leaf.member_ranks for leaf in plan.timed_leaves),
                   culprit="profiler planner timed leaves")
        groups = {group.id: group for group in plan.create_order}
        for leaf, binding in zip(plan.timed_leaves, plan.node_groups, strict=True):
            perf.check("group_size", width, len(groups[leaf.group_id].members), culprit=leaf.id)
            perf.check("semantic_rank_order", order or leaf.member_ranks, binding.semantic_rank_order,
                       culprit=leaf.id)
            perf.check("rendezvous", "same_stream_all_reduce", leaf.rendezvous, culprit=leaf.id)
            perf.check("timed_ops", ("tp_reduce",), leaf.timed_op_ids, culprit=leaf.id)
        gang = compile_gang((plan, plan), caps)
        perf.check("create_order_reused", plan.create_order, gang.create_order, culprit="gang group reuse")
        perf.check("deterministic_digest", CODEC.digest("execution-plan", plan),
                   CODEC.digest("execution-plan", compile_wire_case(case, len(world), stage="s1_joint", caps=caps)),
                   culprit="profiler planner execution identity")


def test_profiler_b2_timing_cut_and_cross_group_dependency(perf):
    perf.scenario(QWEN_MOE, "profiler.plan")
    with perf.stage("s1_joint/B2_timing_boundary"):
        case, _, _ = _collective_case(2, "all_reduce", 8192, False)
        cap = BackendCapabilities()
        first = case["nodes"][0]
        world_reduce = {**first, "node_id": "world_reduce", "group": "world"}
        case.update(nodes=[world_reduce, first], edges=[{"from": "world_reduce", "to": "tp_reduce", "kind": "data"}],
                    timing_mode="stream_saturated", iterations=4, warmup=0)
        plan = compile_wire_case(case, 4, stage="s1_joint", caps=cap)
        for leaf in plan.timed_leaves:
            perf.check("timed_boundary", ("tp_reduce",), leaf.timed_op_ids, culprit=leaf.id)
        perf.check("forwarded_timing_protocol", (("stream_saturated",), 0, 1, 4), (
            plan.timing.timing_modes, plan.timing.warmups, plan.timing.trials, plan.timing.repeats_per_trial,
        ), culprit="profiler planner timing ABI")
        case["nodes"][1] = {**first, "group_ranks": (2, 3)}
        case["edges"] = [{"from": "tp_reduce", "to": "world_reduce", "kind": "data"}]
        with pytest.raises(ProfilerUsageError) as captured:
            compile_wire_case(case, 4, stage="s1_joint", caps=cap)
        perf.check("cross_group_diagnosis", True, "bench_collective_cross_rank_dependency" in str(captured.value),
                   culprit="comm: tp_reduce→world_reduce")
