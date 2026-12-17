# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify GLM-5.3-Flash KeyPool and draft MLA decode ABI selection."""

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.sim.catalog.draft import draft_quant
from mindie_agent.sim.frontend.driver import admit_and_compile_step
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.resolve.deployment import deployment_primitives, resolve_deployment
from mindie_agent.sim.schema.step import OriginStepEvaluation
from mindie_agent.sim.spec.requests import DecodeRequest, VerifyRequest
from mindie_agent.sim.spec.types import (
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    SimulationSpec,
    SpeculationSpec,
    WorkloadSpec,
)

pytestmark = pytest.mark.tier1

PROMPT_TOKENS = 512
MTP_PROPOSALS = 3


@pytest.mark.parametrize(
    ("quant", "proposals", "batch"),
    [
        pytest.param("w8a8", MTP_PROPOSALS, 1, id="w8a8-mtp-b1"),
        pytest.param("w8a8", MTP_PROPOSALS, 4, id="w8a8-mtp-b4"),
        pytest.param("w8a8", 0, 8, id="w8a8-nospec-b8"),
        pytest.param("mxfp8", 0, 1, id="mxfp8-nospec-b1"),
    ],
)
def test_glm53_flash_decode_abis(quant: str, proposals: int, batch: int) -> None:
    spec = SimulationSpec(
        model="glm-5.3-flash",
        hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=8),
        parallel=ParallelSpec(dp=1, tp=8, ep=8, pp=1),
        opt=OptimizationSpec(quant=quant, graph_capture="full_decode_only"),
        speculation=SpeculationSpec(
            method="mtp" if proposals else "none",
            proposal_tokens=proposals,
        ),
        workload=WorkloadSpec(prompt_tokens=PROMPT_TOKENS, output_tokens=48, concurrency=batch),
        expert=ExpertOverrides(layers=16),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    query_tokens = 1 + proposals
    step_req = (
        VerifyRequest(bs=batch, ctx=PROMPT_TOKENS, proposal_tokens=proposals)
        if proposals
        else DecodeRequest(bs=batch, ctx=PROMPT_TOKENS)
    )
    compiled = admit_and_compile_step(resolve_step(scenario, step_req))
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
    assert isinstance(result, OriginStepEvaluation)
    result.physical_plan.validate_executable_abis()

    attention_suffix = "latent_attention_batch" if batch > 1 else "latent_attention0"
    nodes = dict(compiled.verified_program.graph.nodes_by_rank)
    for rank, kernels in result.physical_plan.kernels_by_rank:
        ops = {op.op_id: op for op in nodes[rank]}
        by_name = {op.occurrence_key[-1]: op for op in kernels}
        pool = by_name["s0.l3.cann_key_pool"]
        assert pool.abi_binding.aclnn_symbol == symbols.KeyPool
        assert pool.abi_binding.abi_verification_basis == "verified_shipping"
        hidden, state = pool.input_ports
        assert hidden.dtype == "bf16"
        assert hidden.logical_shape == (query_tokens * batch, case.model.hidden_size)
        assert state.dtype == "fp32"
        target = by_name["s0.l3.attn"]
        assert target.abi_binding.aclnn_symbol == symbols.SparseFlashMla
        assert target.abi_binding.abi_verification_basis == "verified_shipping"

        draft_attention = {name: op for name, op in by_name.items()
                           if name.startswith("draft") and name.endswith(attention_suffix)}
        assert draft_attention.keys() == {
            f"draft{step}.s0.l0.{attention_suffix}" for step in range(proposals)
        }
        for step in range(proposals):
            prefix = f"draft{step}.s0.l0."
            attention = draft_attention[prefix + attention_suffix]
            assert attention.abi_binding.aclnn_symbol == symbols.SparseFlashAttentionVllm
            # The NoPE caller uses precisely four operands. The resolver explicitly
            # classifies this tuple as range-inferred. K and V share the latent
            # cache, so the physical read set must contain it only once.
            assert attention.abi_binding.abi_verification_basis == "range_inferred_shipping"
            assert attention.abi_binding.device_kernel_expansion == ("SparseFlashAttentionVllm",)
            node = ops[prefix + attention_suffix]
            rows = batch * (query_tokens if step == 0 else 1)
            q, k, v, selected = node.ports.tensor_inputs
            assert tuple(p.port.value for p in (q, k, v, selected)) == ("q", "k", "v", "topk_indices")
            assert q.shape.value == (rows, 8, 512)
            assert q.dtype.value == k.dtype.value == v.dtype.value == DTypeCode.BF16
            assert k.shape.value == v.shape.value == (rows, 512)
            assert k.producer.value.value == v.producer.value.value == prefix + "kv_cache_store"
            assert selected.dtype.value == DTypeCode.INT32
            assert selected.shape.value == (rows, 2048 + 4 - 1)
            source = "draft1.s0.l0.compact_topk_indices" if step else prefix + "index_topk"
            assert selected.producer.value.value == source
            assert attention.data_deps.count(prefix + "kv_cache_store") == 1
            assert len(node.port_geometries) == 1
            assert [p.logical_shape for p in attention.input_ports] == [q.shape.value, k.shape.value, selected.shape.value]
            assert attention.output_ports[0].logical_shape == q.shape.value


def test_glm53_flash_mtp_draft_kv_is_bf16() -> None:
    spec = SimulationSpec(
        model="glm-5.3-flash",
        hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=8),
        parallel=ParallelSpec(dp=1, tp=8, ep=8, pp=1),
        opt=OptimizationSpec(quant="w8a8", graph_capture="full_decode_only"),
        speculation=SpeculationSpec(method="mtp", proposal_tokens=MTP_PROPOSALS),
        workload=WorkloadSpec(prompt_tokens=PROMPT_TOKENS, output_tokens=48, concurrency=1),
        expert=ExpertOverrides(layers=16),
        admission_tier="structural_probe",
    )
    case = resolve_deployment(resolve_scenario(spec, enforce_production_admission=False)).as_case()
    assert draft_quant(case.model, case.model.auxiliary.value.mtp.value).kv_dtype == "bf16"
