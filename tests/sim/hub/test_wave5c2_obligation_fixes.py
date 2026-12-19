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

import os
from collections import Counter
from dataclasses import replace

import pytest
from _support.clean_step import build_clean_spec
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.frontend.driver import admit_and_compile_step
from mindie_agent.sim.hub.abi_resolver import DefaultAbiCapabilityResolver
from mindie_agent.sim.hub.lowering.abi_query import build_abi_query
from mindie_agent.sim.hub.lowering.types import abi_port_list
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DirectedInputBinding, DTypeCode
from mindie_agent.sim.ir.conservation import DeadObligationNodeError, admit_logical_graph
from mindie_agent.sim.ir.physical_plan import kernel_work_totals
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.resolve.deployment import deployment_primitives
from mindie_agent.sim.schema.common import ModelingError, UnmodeledCapabilityError
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.spec import VerifyRequest
from tests.profiler.live_npu_bench_support import require_live_npu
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
    actual: Counter[DirectedInputBinding] = Counter()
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
    # QLI exports candidate blocks directly. The SSA preparation op consumes
    # the sparse index result and publishes top-k indices and lengths.
    producer = nodes["s0.l20.indexer"]
    sparse, blocks, lengths = producer.logical_outputs
    assert (sparse.name, blocks.name, lengths.name) == ("sparse_indices", "candidate_block_indices", "candidate_block_length")
    assert blocks.shape == (1, 1, case.model.layer_plans[20].candidate_topk_blocks)
    assert lengths.shape == (1, 1)
    assert sparse.dtype == blocks.dtype == lengths.dtype == DTypeCode.INT32
    candidate = nodes["s0.l20.prepare_indexer_indices"]
    ((index, producer_id, port),) = candidate.input_producers
    assert (producer_id, port) == (producer.op_id, sparse.name)
    indices = candidate.logical_inputs[index]
    assert indices.dtype == "int32"
    assert any(output.name == port and output == indices for output in nodes[producer_id].logical_outputs)
    assert {output.name.rsplit(".", 1)[-1] for output in candidate.logical_outputs} == {"output", "candidate_lengths"}


@pytest.mark.case_timeout(60)
def test_ngram_recover_ssm_publishes_model_state_after_acceptance() -> None:
    spec = build_clean_spec("glm-5.3-flash", "Ascend950DT_9582", options={
        "admission_mode": _PROBE,
        "dp": 1, "tp": 1, "ep": 1, "quant": "mxfp8", "graph_capture_mode": "decode_only_graph_capture",
        "concurrency": 1, "prompt_tokens": 256, "output_tokens": 32,
        "spec_method": "ngram", "mtp_proposal_tokens": 3, "mtp_acceptance_length": 2.0,
    })
    # A decode request would bypass verification. Use the actual n-gram
    # proposal and checkpoint policy, including the sampled base token.
    spec = replace(spec, speculation=replace(spec.speculation, method="ngram", recover_ssm=True))
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    step = resolve_step(scenario, VerifyRequest(bs=1, ctx=256, proposal_tokens=3))
    assert scenario.speculation.method == "ngram" and scenario.speculation.recover_ssm
    assert (step.phase, step.verify_width, step.active_tokens) == ("verify", 4, 4)
    compiled = admit_and_compile_step(step)
    graph, ledger = compiled.verified_program.graph, compiled.verified_program.ledger
    assert compiled.evaluated_origin.value.subgraph_conservation.value.is_clean
    ((replica, rank_nodes),) = graph.nodes_by_rank
    nodes = {node.op_id: node for node in rank_nodes}
    publications = {
        node.op_id for node in rank_nodes
        if node.execution.recurrent.state_contract == Slot.of("state_publish")
    }
    owners = {row.owner_native_layer_id for row in ledger.state_transitions if row.plane_kind == "ssm"}
    assert len(owners) == 34
    assert {nodes[name].layer_idx for name in publications} == owners
    assert len(publications) == len(owners)
    for name in publications:
        aliases = nodes[name].state_aliases
        assert {a.input_state.plane for a in aliases} == {"conv", "ssm"}
        assert all(a.input_state.native_layer_id.value == nodes[name].layer_idx and a.input_state.version == 0
                   and a.output_state == a.input_state.next_version() and not a.transaction_id.present for a in aliases)
    assert all(nodes[op_id].declares_component_exit for op_id in publications)
    assert all("s0.recover_ssm_commit" in (*nodes[op_id].data_deps, *nodes[op_id].control_deps)
               for op_id in publications)
    commit = nodes["s0.recover_ssm_commit"]
    assert {"s0.kda_compact_conv_state", "s0.kda_prepare_commit_plan"}.issubset((*commit.data_deps, *commit.control_deps))
    plan = nodes["s0.kda_prepare_commit_plan"]
    assert "accept" in (*plan.data_deps, *plan.control_deps)
    assert "token_commit" not in nodes
    physical = compiled.physical_plan
    assert physical.verify_work_conservation().value.is_clean
    launches = {k.occurrence_key[-1]: k for k in physical.kernels_by_rank[0][1]}
    chain = ("accept", plan.op_id, "s0.kda_compact_conv_state", commit.op_id)
    assert tuple(name for name in launches if name in chain) == chain
    assert all(launches[name].capture_mode == "eager" for name in chain)
    launch = launches[commit.op_id]
    assert launch.spec.kind == "recurrent" and launch.spec.recover_ssm.value.num_layers == len(owners)
    assert launch.spec.recover_commit_lengths() == (2,)
    assert launch.spec.recover_commit_work() == kernel_work_totals(launch)[1]
    assert launch.abi_binding.abi_verification_basis == "caller_unverified"
    correction, kg = launch.input_ports[1:3]
    # Commit reads accepted positions in token-major, all-layer record banks.
    accepted = sum(launch.spec.recover_commit_lengths())
    assert (correction.dtype, correction.logical_shape) == (DTypeCode.FP32, (accepted, len(owners), 64, 128))
    assert (kg.dtype, kg.logical_shape) == (DTypeCode.BF16, (accepted, len(owners), 64, 2, 128))
    record_bytes = 64 * (128 * 4 + 256 * 2)
    state_bytes = 64 * 128 * 128 * 4
    spine = CanonicalOriginSpine.from_deployment(compiled.build_result.deployment, deployment_primitives(scenario))
    replay = spine.lower_kernel(launch, physical.hardware_env).source
    assert any(stage.stage_id.startswith("replay_accepted_prefix.") for stage in replay.stages)
    assert replay.total_work.mte2_aiv_bytes == len(owners) * (state_bytes + 2 * record_bytes)
    assert replay.total_work.mte3_bytes == len(owners) * state_bytes
    assert spine.lower_kernel(launches[plan.op_id], physical.hardware_env).source.total_work.aiv_ops == 16
    for owner in owners:
        scan = launches[f"s0.l{owner}.recover_ssm"]
        assert scan.spec.kind == "recurrent" and scan.spec.speculative.value.step_role == "target_verify"
        assert scan.spec.recover_ssm.value.record_bytes_per_token == record_bytes
        verify = spine.lower_kernel(scan, physical.hardware_env).source
        # Raw key, precomputed normalized key and decay, correction and output.
        assert verify.total_work.mte3_bytes == 4 * (record_bytes + 2 * 64 * 128 * 2)

    env = compiled.environment
    # The caller packs each FP32 correction into two BF16 lanes.
    inputs = abi_port_list((t.name, t.dtype.value, t.shape) for t in commit.logical_inputs)
    outputs = abi_port_list((t.name, t.dtype.value, t.shape) for t in commit.logical_outputs)
    query = build_abi_query(commit, env.hardware, env.abi_snapshot, graph, EMPTY_SLOT, inputs, outputs, nodes).value
    assert (query.operands[1].dtype, query.operands[1].shape) == ("bf16", (*correction.logical_shape, 2))
    for wrong in (replace(query.operands[1], dtype="fp16"), replace(query.operands[1], shape=correction.logical_shape)):
        bad = replace(query, operands=(query.operands[0], wrong, *query.operands[2:]))
        with pytest.raises(UnmodeledCapabilityError, match="kda_commit_record_signature_unsupported"):
            DefaultAbiCapabilityResolver().resolve_abi(
                logical_op=commit, hw=env.hardware, cann_abi_snapshot=env.abi_snapshot, stack_policy=env.stack_policy,
                quant_binding=env.checkpoint_quant.layer_bindings[0], requested_layout="ND", abi_query=Slot.of(bad),
            )

    disconnected = tuple(
        replace(node, control_deps=(), ports=replace(node.ports, control_edges=EMPTY_SLOT))
        if node.op_id in publications else node for node in rank_nodes
    )
    with pytest.raises(DeadObligationNodeError, match=r"dead_obligation_nodes:.*s0\.kda_compact_conv_state"):
        admit_logical_graph(replace(graph, nodes_by_rank=((replica, disconnected),)), ledger, materialized_boundary=True)
    unowned = tuple(replace(n, state_aliases=(), is_component_exit=False) if n.op_id in publications else n for n in rank_nodes)
    with pytest.raises(ModelingError, match="invalid_logical_state_owner"):
        admit_logical_graph(replace(graph, nodes_by_rank=((replica, unowned),)), ledger, materialized_boundary=True)


@pytest.mark.live_npu
@pytest.mark.case_timeout(60)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
def test_live_kda_verify_writes_the_final_record_without_advancing_the_checkpoint() -> None:
    torch, torch_npu = require_live_npu()
    from vllm_ascend.ops.triton.kda.recoverssm import (
        allocate_kda_verify_caches,
        kda_recoverssm_verify,
    )

    device = torch.device("npu", torch_npu.npu.current_device())
    q = torch.ones((1, 4, 2, 128), device=device, dtype=torch.bfloat16)
    state = torch.zeros((2, 2, 128, 128), device=device, dtype=torch.float32)
    corrections = torch.full((1, 2, 4, 128), float("nan"), device=device, dtype=torch.float32)
    kg = torch.full((1, 2, 4, 256), float("nan"), device=device, dtype=q.dtype)
    decay, normalized = allocate_kda_verify_caches(kg)
    result = kda_recoverssm_verify(
        q, q, q, torch.zeros_like(q, dtype=torch.float32), torch.zeros(q.shape[:-1], device=device, dtype=q.dtype),
        torch.zeros(2, device=device), torch.zeros((2, 128), device=device), None, state, corrections, kg,
        torch.tensor([0, 4], device=device, dtype=torch.int32), torch.tensor([1], device=device, dtype=torch.int32),
        4, decay_cache=decay, normalized_key_cache=normalized, store_raw_gate=decay is None,
    )
    assert torch.isfinite(result).all().item() and torch.isfinite(corrections).all().item()
    assert torch.eq(corrections[:, :, 0], 0.5).all().item()
    assert torch.eq(kg[..., :128], 1).all().item() and not torch.count_nonzero(state).item()
    if decay is None:
        assert torch.eq(kg[..., 128:], 0).all().item()
    else:
        assert torch.isfinite(decay).all().item() and torch.isfinite(normalized).all().item()
        assert torch.isnan(kg[..., 128:]).all().item()


def test_unfused_mtp_draft_normalizes_weights_through_the_default_spine() -> None:
    case = compose_hub_case("deepseek-v3.2", "Ascend910_9362", options={
        "admission_mode": _PROBE,
        "dp": 4, "tp": 1, "ep": 4, "quant": "w8a8", "layers": 4,
        "graph_capture_mode": "decode_only_graph_capture", "concurrency": 8, "prompt_tokens": 512, "output_tokens": 32,
        "spec_method": "mtp", "mtp_proposal_tokens": 3, "mtp_acceptance_length": 2.0,
    })
    # Keep the shipping stack and exercise its unfused router path.
    case = replace(case, runtime=replace(case.runtime, kernels={**case.runtime.kernels, "moe_gating": False}))
    # Retain the resolved runtime override and the speculative request. Rebuilding
    # a plain decode spec from the case drops both before graph construction.
    spine = CanonicalOriginSpine(case)
    invocation = spine.resolve_invocation(StepRequest("verify", 4, 512, 8, admission_mode=_PROBE, scope="model"))
    graph = invocation.logical_graph
    assert (graph.speculative.method, graph.speculative.num_speculative_tokens) == ("mtp", 3)
    target, = (
        node for node in graph.nodes_by_rank[0][1]
        if node.role != "draft" and node.execution.moe.ffn_role == Slot.of("route_normalize")
    )
    plan = spine.compile_physical_plan(invocation.program, invocation)
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    target_div, = (k for k in plan.kernels_by_rank[0][1] if k.occurrence_key[-1] == target.op_id)
    assert target_div.abi_binding.aclnn_symbol == "aclnnDiv"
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
