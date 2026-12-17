# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""DeepSeek V4 cache publication and V4.1 caller regressions."""
from __future__ import annotations

import os
from collections import Counter
from dataclasses import replace

import pytest
from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.catalog.draft_spec import optional_draft_spec
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.conservation import (
    DSA_INDEX_CARRY,
    StateTransitionObligation,
    admit_logical_graph,
)
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.runtime.host_submission import is_zero_kernel_view
from mindie_agent.sim.resolve import resolve_step
from mindie_agent.sim.resolve.deployment import deployment_primitives
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.spec.requests import DecodeRequest
from tests.sim.prediction._helpers import (
    compile_pred_step,
    compose_pred_case,
    resolve_pred_invocation,
    resolve_pred_scenario,
)

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"
_V4 = "deepseek-v4-flash"
_V41 = "deepseek-v4.1-flash"


@pytest.mark.parametrize(("hardware", "quant"), [(_A3, "w8a8"), (_A5, "fp8")])
@pytest.mark.parametrize("context", [512, 515])
def test_v4_flash_index_publication(hardware: str, quant: str, context: int) -> None:
    scenario = resolve_pred_scenario(_V4, hardware, options={
        "layers": 8, "quant": quant, "prompt_tokens": context, "output_tokens": 8,
        "concurrency": 1, "admission_mode": _PROBE,
    })
    step = resolve_step(scenario, DecodeRequest(bs=1, ctx=context), state_version=7)
    compiled = compile_logical_step(step, scope="body")
    graph = compiled.verified_program.graph
    ledger = compiled.verified_program.ledger
    assert Counter(StateTransitionObligation(replica, *effect)
                   for (replica, _), *effect in graph.state_effects) == Counter(ledger.state_transitions)
    index_effects = tuple(effect for effect in graph.state_effects if effect[2] == "dsa_index")
    assert {effect[1] for effect in index_effects} == {2, 4, 6}
    ops = {op.op_id: op for op in graph.nodes_by_rank[0][1]}
    plan = compiled.physical_plan
    kernels = {kernel.occurrence_key[-1]: kernel for kernel in plan.kernels_by_rank[0][1]}
    spine = CanonicalOriginSpine.from_deployment(compiled.build_result.deployment, deployment_primitives(scenario))
    # The V4 cache spec declares 128 one-byte keys and a single scale per group.
    # A3 scatters the FP16 scale separately. A5 stores FP32 in the packed page.
    row_bytes = 128 + (2 if hardware == _A3 else 4)
    for (_, owner), native, resident, written, before, after in (
        (key, native, resident, written, before, after)
        for key, native, _, resident, written, before, after in index_effects
    ):
        assert (before, after) == (7, 8)
        op = ops[owner]
        if context == 512:
            assert (resident, written) == (128 * row_bytes, 0)
            if hardware == _A5:
                assert op.logical_attrs.cache_store_kind == Slot.of(DSA_INDEX_CARRY)
                assert is_zero_kernel_view(op)
                assert owner not in kernels
                assert op.execution.lowering.launch_count.value == op.logical_outputs[0].logical_bytes == 0
                (backing,) = (source.binding for source in op.source_bindings
                              if source.binding.plane_kind == "dsa_index")
                assert backing.source_id.value.endswith(f".layer{native}.dsa_index")
                assert backing.read_version == before
                continue
        else:
            assert written == row_bytes
        assert op.execution.attention.cache_kind == Slot.of("index_store")
        assert not is_zero_kernel_view(op)
        # A masked A3 slot is still read, but no CopyOut reaches HBM unless
        # the compression group publishes a row.
        stores = (kernels[owner],)
        if hardware == _A3:
            stores += (kernels[f"s0.l{native}.index_scale_store"],)
        writes = []
        for store in stores:
            slot, = (p for p in store.input_ports if p.port_name == "slot_mapping")
            assert slot.physical_bytes > 0
            leaf = spine.lower_kernel(store, plan.hardware_env).source
            assert leaf.total_work.mte2_aiv_bytes >= slot.physical_bytes
            writes.append(leaf.total_work.mte3_bytes)
        assert writes == ([128, 2] if hardware == _A3 else [132]) if written else writes == [0, 0]
        assert sum(writes) == written
    if context == 512:
        with pytest.raises(ModelingError, match="logical_obligation_bijection_mismatch:state_transitions"):
            admit_logical_graph(
                replace(graph, state_effects=tuple(effect for effect in graph.state_effects if effect[2] != "dsa_index")),
                ledger, materialized_boundary=True,
            )


def test_v41_serial_mtp_and_parallel_dspark_use_distinct_companions() -> None:
    options = {"admission_mode": _PROBE, "layers": 16}
    v4 = compose_pred_case(_V4, _A3, options=options)
    v41 = compose_pred_case(_V41, _A3, options=options)
    mtp = optional_draft_spec(v4.model, "mtp")
    with pytest.raises(ModelingError, match=r"^catalog_draft_mode_unavailable:mtp$"):
        optional_draft_spec(v41.model, "mtp")
    dspark = optional_draft_spec(v41.model, "dspark")
    assert (mtp.kind, mtp.verify_tokens, mtp.markov_rank) == ("mtp", 1, 0)
    assert dspark.kind == "dspark" and dspark.verify_tokens > 1 and dspark.markov_rank > 0
    assert not mtp.noncausal_query_block and dspark.noncausal_query_block


def test_v4_flash_hash_router_uses_full_vocabulary_table() -> None:
    case = compose_pred_case(_V4, _A3, options={
        "layers": 1, "quant": "w8a8", "prompt_tokens": 512, "output_tokens": 8,
        "concurrency": 1, "admission_mode": _PROBE,
    })
    invocation = resolve_pred_invocation(
        case,
        StepRequest("decode", 1, 512, 1, scope="body", admission_mode=_PROBE),
    )
    (router,) = (
        op for op in invocation.logical_graph.nodes_by_rank[0][1]
        if op.execution.lowering.native_call.present
        and op.execution.lowering.native_call.value.native_kinds == ("MoeGatingTopKHash",)
    )
    inputs = {operand.port.value: operand for operand in router.execution.lowering.native_call.value.inputs}
    assert inputs["input_ids"].shape.value == (1,)
    assert inputs["tid2eid"].shape.value == (case.model.vocab_size, case.model.layer_plans[0].top_k)


def test_v41_native_declarations_and_engram_batch_grid() -> None:
    case = compose_pred_case(_V41, _A3, options={
        "layers": 16, "quant": "w8a8", "prompt_tokens": 512, "output_tokens": 8,
        "concurrency": 1, "admission_mode": _PROBE,
    })
    runtime = case.runtime
    lowerings = runtime.kernels.get("lowerings", {})
    assert isinstance(lowerings, dict)
    runtime = replace(runtime, kernels={**runtime.kernels, "lowerings": {
        **lowerings, "mqsmla_attention": "cann_mixed_quant_sparse_flash_mla",
    }})
    _, _, graph, plan = compile_pred_step(
        replace(case, runtime=runtime),
        StepRequest("decode", 1, 512, 1, scope="body", admission_mode=_PROBE),
    )
    ops = graph.nodes_by_rank[0][1]
    calls = [op.execution.lowering.native_call.value for op in ops if op.execution.lowering.native_call.present]
    sparse = [op for op in ops if op.semantic_kind == "mla"]
    assert [op.layer_idx for op in sparse] == list(range(16))
    kernels = {op.occurrence_key[-1]: op for op in plan.kernels_by_rank[0][1]}
    for op in sparse:
        assert op.execution.attention.attention_contract.value.abi.value == cann_symbols.SparseFlashMla
        assert kernels[op.op_id].abi_binding.device_kernel_expansion == ("SparseFlashMla",)
        inputs = {g.port.value: g for g in op.ports.tensor_inputs}
        assert inputs["q"].producer.present and inputs["k"].producer.present
        assert any(g.port.value == "ori_kv" and g.direction == "input" for g in op.port_geometries)
    routers = [call for call in calls if call.native_kinds == ("MoeGatingTopKHash",)]
    assert len(routers) == 16
    assert all(call.inputs[0].port.value == "x" and call.inputs[0].producer.present for call in routers)
    assert all(call.abi_id == Slot.of(cann_symbols.MoeGatingTopKHash) for call in routers)
    (request_map,) = [op for op in ops if op.op_id.endswith(".engram_request_index")]
    (hash_grid,) = [op for op in ops if op.semantic_kind == "engram_query"]
    tables = [op for op in ops if op.semantic_kind == "view" and ".engram_query_t" in op.op_id]
    assert request_map.op_id in hash_grid.data_deps and request_map.execution.lowering.launch_count.value == 1
    assert hash_grid.logical_outputs[0].shape[:2] == (1, 2) and hash_grid.execution.lowering.launch_count.value == 1
    assert len(tables) == 2
    assert all(op.data_deps == (hash_grid.op_id,) and is_zero_kernel_view(op) for op in tables)


def test_engram_request_map_and_hash_bind_separate_physical_launches() -> None:
    case = compose_pred_case(_V41, _A3, options={
        "layers": 4, "quant": "w8a8", "concurrency": 4, "admission_mode": _PROBE,
    })
    _, _, _, plan = compile_pred_step(
        case, StepRequest("decode", 1, 512, 4, scope="body", admission_mode=_PROBE),
    )
    assert Counter(
        op.abi_binding.aclnn_symbol
        for _, kernels in plan.kernels_by_rank for op in kernels
        if op.abi_binding.aclnn_symbol in {"_engram_req_index_kernel", "_hash_ids_kernel"}
    ) == Counter({"_engram_req_index_kernel": 1, "_hash_ids_kernel": 1})


@pytest.mark.live_npu
@pytest.mark.case_timeout(60)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
def test_v41_engram_request_map_on_live_npu() -> None:
    import torch
    import torch_npu

    kernel_module = pytest.importorskip("vllm_ascend.ops.triton.engram_hash")
    torch_npu.npu.set_device(0)
    starts = torch.tensor([0, 2, 5], dtype=torch.int32, device="npu")
    request_ids = torch.empty(5, dtype=torch.int32, device="npu")
    kernel_module._engram_req_index_kernel[(1,)](starts, request_ids, 5, 2, starts.stride(0), BLOCK_T=32)
    assert request_ids.cpu().tolist() == [0, 0, 1, 1, 1]
