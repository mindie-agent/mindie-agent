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
from mindie_agent.sim import api
from mindie_agent.sim.prediction.collectives.protocol import lower_collective
from mindie_agent.sim.prediction.collectives.topology import Topology
from mindie_agent.sim.prediction.frontend.ports import resolve_op_comm_group_spec_logical
from mindie_agent.sim.prediction.network.peaks import occurrence_transport_bound_ms
from mindie_agent.sim.public.structure import export_structure
from mindie_agent.sim.schema.step import StepRequest
from tests.perf.conftest import DEEPSEEK, GDN, KIMI, QWEN_DENSE, QWEN_MOE, ROOT

pytestmark = pytest.mark.tier0

QWEN_ATTENTION = "norm1 qkv q_norm k_norm rope cache attention output tp_attn norm2"
DENSE_FFN = "gate_up swiglu down tp"
MOE_FFN = "router moe_gating_topk pack dispatch expert_up expert_act expert_down expert_reduce combine unpack"
MLA_ATTENTION = "norm1 q_a kv_a q_norm q_b kv_norm rotary kv_store q_absorb latent_attention_batch v_expand output output_reduce norm2"
KIMI_ATTENTION = "attention.attn_res_fwd linear_qkvbfg_a linear_decay_b short_convolution recurrent_scan0 linear_output_norm_gate linear_output linear_reduce ffn.attn_res_fwd"
KIMI_FFN = "gate_up situ.cast_in situ.gate_slice situ.gate_div situ.gate_tanh situ.gate_scale situ.sig_slice situ.gate_sigmoid situ.gate_mul situ.up_slice situ.up_div situ.up_tanh situ.up_scale situ.prod_mul situ down tp"
GDN_ATTENTION = "short_convolution delta_gates decode_q_l2norm decode_k_l2norm decode_recurrent_scan linear_output_norm_gate linear_output linear_reduce"


@pytest.mark.parametrize(("workload", "expected_layer", "state_family", "heads"), [
    pytest.param(QWEN_DENSE, QWEN_ATTENTION + " " + DENSE_FFN, None, None, id="qwen3-32b-a2"),
    pytest.param(QWEN_MOE, QWEN_ATTENTION + " " + MOE_FFN, None, None, id="qwen3-30b-a3b-a3"),
    pytest.param(DEEPSEEK, MLA_ATTENTION + " " + DENSE_FFN, None, None, id="deepseek-v3-a3"),
    pytest.param(replace(DEEPSEEK, model="deepseek-r1"), MLA_ATTENTION + " " + DENSE_FFN,
                 None, None, id="deepseek-r1-a3"),
    pytest.param(KIMI, KIMI_ATTENTION + " " + KIMI_FFN, "recurrent_scan", 24, id="kimi-k3-a5"),
    pytest.param(GDN, GDN_ATTENTION, "recurrent_vector", 16, id="qwen3.6-gdn-a5"),
])
def test_model_lowered_node_sequence_and_collective_bindings(workload, expected_layer,
                                                             state_family, heads, perf):
    perf.scenario(workload)
    case = workload.compose()
    with perf.stage("decode/topology"):
        structure = export_structure(case, phase="decode", tokens=1,
                                     context=workload.seq_len, sequences=workload.batch)
        nodes = structure["nodes"]
        ids = {node["node_id"] for node in nodes}
        perf.check("unique_node_count", len(nodes), len(ids), culprit="topology: graph node identities")
        prefix = "s0.l0."
        actual = [node["op_id"].removeprefix(prefix) for node in nodes if node["layer"] == 0]
        expected = expected_layer.split()
        if workload == GDN:
            actual = [name for name in actual if name in expected]
        perf.check("layer0_operator_count", len(expected), len(actual), culprit="topology: s0.l0")
        for index, (want, got) in enumerate(zip(expected, actual, strict=True)):
            perf.check("ordered_operator", want, got, culprit=f"topology: s0.l0 node[{index}]/{want}")
        # Each sparse graph dependency and subgraph member must resolve in the same graph.
        by_id = {node["node_id"]: node for node in nodes}
        for subgraph in structure["subgraphs"]:
            missing = sorted(set(subgraph["node_ids"]) - ids)
            perf.check("subgraph_missing_nodes", [], missing, culprit=subgraph["subgraph_id"])
        for index, node in enumerate(nodes):
            perf.check("dangling_dependencies", [], sorted(set(node["deps"]) - by_id.keys()),
                       culprit=f"topology: node[{index}]/{node['node_id']}")
        if heads is not None:
            recurrent = [node for node in nodes if node["family"] == state_family]
            perf.check("recurrent_node_count", workload.layers, len(recurrent),
                       culprit=f"topology: {state_family}")
            for node in recurrent:
                execution = node["operator"]["execution"]
                declared_heads = (
                    execution["kernels"]["recurrent"]["kda"]["heads"]
                    if state_family == "recurrent_scan" else execution["attention"]["heads"]
                )
                perf.check("heads", heads, declared_heads,
                           culprit=f"topology: {node['node_id']} recurrent state")
                perf.check("state_head_axis", heads, node["operator"]["local_shape"][1],
                           culprit=f"topology: {node['node_id']} state tensor")
    with perf.stage("decode/collective_group_sizes"):
        origin = api.evaluate_origin(case, request=StepRequest(
            "decode", tokens=1, context=workload.seq_len, sequences=workload.batch, scope="model"))
        metrics = origin.evaluation.occurrence_metrics
        comm_count = 0
        for row in origin.bundle.operators:
            if not row.logical_op.present or row.family not in {"allreduce", "allgather", "alltoall", "reduce_scatter"}:
                continue
            logical = row.logical_op.value
            collective = f"comm: {row.occurrence.op_id} ({row.family})"
            axis_slot = logical.sharding.group_axis if logical.sharding.group_axis.present else logical.sharding.comm_axis
            axis = axis_slot.value.value if axis_slot.present else ""
            widths = {"tp": workload.tp, "ep": workload.ep, "etp": case.runtime.parallel.etp,
                      "dp": workload.dp, "linear_sharding": case.runtime.parallel.linear_sharding.to_dict()}
            if axis in widths:
                _, actual = resolve_op_comm_group_spec_logical(logical, case.runtime.parallel)
                perf.check("group_size", widths[axis], actual, culprit=collective,
                           details={"axis": axis, "world_size": len(case.machine.dies)})
                comm_count += 1
        perf.check("checked_collectives", 0, comm_count, relation="gt", culprit="comm: lowered groups")
        bound_rows = [row for row in metrics if row.bound.lower_ns is not None]
        perf.check("certified_node_count", 0, len(bound_rows), relation="gt", culprit="physical bound witness")
        for row in bound_rows:
            perf.check("l_star_ns", row.duration_ns, row.bound.lower_ns, relation="le",
                       culprit=f"physical bound: {row.occurrence_id}")
            perf.check("physical_gap_ns", row.duration_ns - row.bound.lower_ns, row.bound.gap_ns,
                       culprit=f"physical bound: {row.occurrence_id}")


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
