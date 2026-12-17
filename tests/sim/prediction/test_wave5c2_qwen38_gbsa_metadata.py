# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Lock flagship graph decode and the Qwen GBSA metadata ABI."""

from math import isfinite

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.sim.frontend.driver import (
    FrontendCompiledStep,
    admit_and_compile_step,
    compile_iteration_step,
    evaluate_compiled_step,
)
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.resolve.deployment import deployment_primitives
from mindie_agent.sim.schema.stack_contracts import compute_model_checkpoint_fingerprint
from mindie_agent.sim.schema.step import OriginStepEvaluation, OriginStepRow
from mindie_agent.sim.schema.workload import IterationPlan, RequestView
from mindie_agent.sim.spec.requests import DecodeRequest
from mindie_agent.sim.spec.types import (
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    SimulationSpec,
    WorkloadSpec,
)

_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"
_PROMPT_TOKENS = 512
_CONCURRENCY = 4
_GBSA_METADATA_WORDS = 1024


def _decode_step(
    model: str, hardware: str, quant: str, *, requests: tuple[RequestView, ...] = (),
) -> tuple[OriginStepEvaluation, FrontendCompiledStep]:
    spec = SimulationSpec(
        model=model,
        hardware=HardwareTarget(sku=hardware, num_devices=4),
        parallel=ParallelSpec(dp=1, tp=4, ep=4, pp=1),
        opt=OptimizationSpec(quant=quant, graph_capture="full_decode_only"),
        workload=WorkloadSpec(prompt_tokens=_PROMPT_TOKENS, output_tokens=32, concurrency=_CONCURRENCY),
        expert=ExpertOverrides(layers=4),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    if requests:
        step = resolve_step(scenario, DecodeRequest(bs=len(requests), ctx=_PROMPT_TOKENS))
        compiled = evaluate_compiled_step(compile_iteration_step(step, {0: IterationPlan(requests)}))
    else:
        step = resolve_step(scenario, DecodeRequest(bs=_CONCURRENCY, ctx=_PROMPT_TOKENS))
        compiled = admit_and_compile_step(step)
    built_graph = compiled.build_result
    case = built_graph.deployment.as_case()
    result = CanonicalOriginSpine.project_origin_step(
        case,
        built_graph.request,
        compiled.environment,
        compiled.physical_plan,
        compiled.evaluated_origin.value,
        primitive_table=deployment_primitives(built_graph.step.scenario),
        logical_nodes=compiled.verified_program.graph.nodes_by_rank,
    )
    assert result.five_tuple_key.value.model_checkpoint_fingerprint == compute_model_checkpoint_fingerprint(case.model)
    assert result.operators
    assert isfinite(result.span_ms) and result.span_ms > 0
    return result, compiled


@pytest.mark.parametrize(("hardware", "quant"), (
    (_A3, "w8a8"), (_A3, "w4a8"),
    (_A5, "mxfp8"), (_A5, "bf16"), (_A5, "w4a8_mxfp"),
))
def test_qwen38_flash_next_binds_gbsa_metadata(hardware: str, quant: str) -> None:
    # Uniform decode graph replay reuses host-prepared QSA metadata (no per-layer GBSA metadata op)
    # and runs a single fused QSA index_qk_proj (index_wq, no separate index_wk).
    decode_result, _ = _decode_step("qwen3.8-flash-next", hardware, quant)
    assert not [row for row in decode_result.operators if row.implementation == "gbsa_metadata"]
    op_ids = {row.occurrence.op_id for row in decode_result.operators}
    assert any(op_id.endswith(".index_wq") for op_id in op_ids)
    assert not any(op_id.endswith(".index_wk") for op_id in op_ids)

    # Non-uniform mixed-q_len decode retains the per-layer AI_CPU GBSA metadata fallback.
    mixed_requests = (
        RequestView(request_id="r0", phase="decode", q_len=1, context=_PROMPT_TOKENS, samples=1),
        RequestView(request_id="r1", phase="decode", q_len=2, context=_PROMPT_TOKENS, samples=1),
    )
    mixed_result, mixed_compiled = _decode_step("qwen3.8-flash-next", hardware, quant, requests=mixed_requests)
    logical_by_key = {
        (rep, node.op_id): node
        for rep, rank_nodes in mixed_compiled.verified_program.graph.nodes_by_rank
        for node in rank_nodes
    }
    metadata = [row for row in mixed_result.operators if row.implementation == "gbsa_metadata"]
    assert metadata
    for row in metadata:
        assert isinstance(row, OriginStepRow)
        abi = row.physical_kernel.abi_binding
        assert abi.aclnn_symbol == symbols.GenericBlockSparseAttentionMetadata
        assert abi.abi_available and abi.abi_verification_basis == "verified_shipping"

        logical_node = logical_by_key[row.occurrence.replica, row.occurrence.op_id]
        call = logical_node.execution.lowering.metadata_call.value
        assert tuple((port.port.value, port.dtype.value) for port in call.inputs) == (
            ("sparse_block_idx", "int32"), ("sparse_block_count", "int32"),
        )
        output, = call.outputs
        assert (output.port.value, output.dtype.value, output.shape.value) == (
            "metadata", "int32", (_GBSA_METADATA_WORDS,),
        )


@pytest.mark.parametrize("model", ("kimi-k3", "kimi-k3.1"))
@pytest.mark.parametrize(("hardware", "quant"), (
    (_A3, "w4a8"), (_A3, "w8a8"),
    (_A5, "mxfp8"), (_A5, "fp8"), (_A5, "w4a8_mxfp"),
))
def test_kimi_flagship_graph_decode(model: str, hardware: str, quant: str) -> None:
    _decode_step(model, hardware, quant)
