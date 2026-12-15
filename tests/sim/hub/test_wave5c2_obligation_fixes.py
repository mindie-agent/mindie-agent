# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression controls for router operands, compressor state, and RecoverSSM exits."""

from collections import Counter
from dataclasses import replace

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.conservation import DeadObligationNodeError, admit_logical_graph
from mindie_agent.sim.ir.physical_plan import kernel_work_totals
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.schema.step import StepRequest
from tests.sim.hub._fixtures import compile_hub_step as compile_origin_step
from tests.sim.hub._fixtures import compose_hub_case

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


def test_unfused_minimax_router_binds_each_correction_bias() -> None:
    case = compose_hub_case("minimax-m3", "Ascend910_9362", options={
        "admission_mode": _PROBE,
        "language_model_only": True,
        "dp": 2, "tp": 2, "ep": 4, "quant": "w8a8", "layers": 16,
        "graph_capture_mode": "piecewise", "concurrency": 1,
        "prompt_tokens": 256, "output_tokens": 32,
    })
    invocation = CanonicalOriginSpine(case).resolve_invocation(StepRequest("decode", 1, 256, 1, admission_mode=_PROBE, scope="model"))
    expected = Counter(binding for binding in invocation.program.ledger.input_bindings
                       if binding.consumer_role == "router_correction_bias")
    assert expected
    actual = Counter()
    for _, nodes in invocation.logical_graph.nodes_by_rank:
        for node in nodes:
            for source in node.source_bindings:
                if source.binding.consumer_role == "router_correction_bias":
                    assert node.op_id.endswith((".router_correction_bias", ".moe_gating_topk"))
                    assert source.binding.consumer_port.value == "bias"
                    actual[source.binding] += 1
    assert actual == expected


def test_v41_only_pooled_owners_have_compressor_state() -> None:
    case = compose_hub_case("deepseek-v4.1-flash", "Ascend910_9362", options={
        "admission_mode": _PROBE,
        "dp": 4, "tp": 4, "ep": 16, "quant": "w8a8", "concurrency": 1,
        "graph_capture_mode": "decode_only_graph_capture", "prompt_tokens": 256, "output_tokens": 32,
    })
    invocation = CanonicalOriginSpine(case).resolve_invocation(StepRequest("decode", 1, 256, 1, admission_mode=_PROBE, scope="model"))
    ledger = invocation.program.ledger
    owners = {plan.index for plan in case.model.layer_plans if plan.owns_long_kv and plan.compress_ratio > 1}
    assert owners
    assert {row.consumer_layer_exec_idx.value for row in ledger.input_bindings
            if row.source_kind == "state_plane" and row.consumer_port.value == "conv"} == owners
    assert {row.owner_native_layer_id for row in ledger.state_transitions if row.plane_kind == "conv"} == owners
    nodes = {node.op_id: node for node in invocation.logical_graph.nodes_by_rank[0][1]}
    candidate = nodes["s0.l20.candidate_blocks"]
    ((index, producer_id, port),) = candidate.input_producers
    indices = candidate.logical_inputs[index]
    assert indices.dtype == "int32"
    assert any(output.name == port and output == indices for output in nodes[producer_id].logical_outputs)
    assert {output.name.rsplit(".", 1)[-1] for output in candidate.logical_outputs} == {"output", "candidate_lengths"}


def test_ngram_recover_ssm_publishes_model_state_after_acceptance() -> None:
    case = compose_hub_case("glm-5.3-flash", "Ascend950DT_9582", options={
        "admission_mode": _PROBE,
        "dp": 1, "tp": 1, "ep": 1, "quant": "mxfp8", "graph_capture_mode": "decode_only_graph_capture",
        "concurrency": 1, "prompt_tokens": 256, "output_tokens": 32,
        "spec_method": "ngram", "mtp_proposal_tokens": 3, "mtp_acceptance_length": 2.0,
    })
    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(StepRequest("decode", 4, 256, 1, admission_mode=_PROBE, scope="model"))
    graph = invocation.logical_graph
    ((replica, rank_nodes),) = graph.nodes_by_rank
    nodes = {node.op_id: node for node in rank_nodes}
    publications = {
        node.op_id for node in rank_nodes
        if node.execution.recurrent.state_contract == Slot.of("state_publish")
    }
    assert publications
    assert all(nodes[op_id].declares_component_exit for op_id in publications)
    assert all("s0.recover_ssm_commit" in (*nodes[op_id].data_deps, *nodes[op_id].control_deps)
               for op_id in publications)
    commit = nodes["s0.recover_ssm_commit"]
    assert {"s0.kda_compact_conv_state", "s0.kda_prepare_commit_plan"}.issubset((*commit.data_deps, *commit.control_deps))
    plan = nodes["s0.kda_prepare_commit_plan"]
    assert "accept" in (*plan.data_deps, *plan.control_deps)
    assert "token_commit" not in nodes
    physical = spine.compile_physical_plan(invocation.program, invocation)
    launch = next(kernel for _, kernels in physical.kernels_by_rank for kernel in kernels
                  if kernel.occurrence_key[-1] == commit.op_id)
    assert launch.spec.kind == "recurrent" and launch.spec.recover_ssm.value.num_layers > 1
    assert launch.spec.recover_commit_work() == kernel_work_totals(launch)[1]

    disconnected = tuple(replace(node, is_component_exit=False) if node.op_id in publications else node
                         for node in rank_nodes)
    with pytest.raises(DeadObligationNodeError, match=r"dead_obligation_nodes:.*s0\.kda_compact_conv_state"):
        admit_logical_graph(replace(graph, nodes_by_rank=((replica, disconnected),)),
                            invocation.program.ledger, materialized_boundary=True)


def test_unfused_mtp_draft_normalizes_weights_through_the_default_spine() -> None:
    case = compose_hub_case("deepseek-v3.2", "Ascend910_9362", options={
        "admission_mode": _PROBE,
        "dp": 4, "tp": 1, "ep": 4, "quant": "w8a8", "layers": 4,
        "graph_capture_mode": "decode_only_graph_capture", "concurrency": 8, "prompt_tokens": 512, "output_tokens": 32,
        "spec_method": "mtp", "mtp_proposal_tokens": 3, "mtp_acceptance_length": 2.0,
    })
    # Keep the shipping stack and exercise its unfused router path.
    case = replace(case, runtime=replace(case.runtime, kernels={**case.runtime.kernels, "moe_gating": False}))
    _, _, graph, plan = compile_origin_step(case, StepRequest("decode", 4, 512, 8, admission_mode=_PROBE, scope="model"))
    normalizers = {
        node.op_id: node for node in graph.nodes_by_rank[0][1]
        if node.role == "draft" and node.execution.moe.ffn_role == Slot.of("route_normalize")
    }
    expected = {f"draft{call}.s0.l0.route_normalize" for call in range(3)}
    assert set(normalizers) == expected
    assert all(len(node.logical_outputs[0].shape) == 2 for node in normalizers.values())
    bindings = {kernel.occurrence_key[-1]: kernel.abi_binding.aclnn_symbol for kernel in plan.kernels_by_rank[0][1]
                if kernel.occurrence_key[-1] in normalizers}
    assert bindings == dict.fromkeys(expected, "aclnnDiv")
