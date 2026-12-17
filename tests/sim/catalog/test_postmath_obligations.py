# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""PostMath closure regressions using catalog weights, operators and pool receipts."""

from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path
from typing import cast

import mindie_agent.sim as sim
import pytest
from mindie_agent.contracts.abi_registry.hccl_mc2 import DISPATCH_FFN_COMBINE
from mindie_agent.sim.catalog.cache_pools import evaluate_hybrid_pool_receipt
from mindie_agent.sim.catalog.draft_weights import require_model_quant
from mindie_agent.sim.catalog.engram import _lower_engram_logical
from mindie_agent.sim.catalog.implementation_evidence import operator_contract_wire
from mindie_agent.sim.catalog.loading import load_model
from mindie_agent.sim.catalog.media import _lower_media_logical
from mindie_agent.sim.catalog.ops import (
    HostStagingWork,
    _barrier_logical,
    _cache_store_logical,
    _comm_logical,
    _gemm_logical,
    _vector_logical,
    _with_host_staging_logical,
)
from mindie_agent.sim.catalog.parameter_obligations import parameter_consumer_roles
from mindie_agent.sim.catalog.projection_roles import _tag_parameter_node
from mindie_agent.sim.catalog.qwen4_exp import _lower_ple_logical
from mindie_agent.sim.catalog.subgraph_obligations import (
    _node_matrix_flops,
    _source_vector_arithmetic,
    freeze_pre_contraction_demand,
    source_output_address_runs,
)
from mindie_agent.sim.catalog.weights import stage_weight_decomposition
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import (
    CacheDtypeBinding,
    DTypeCode,
    LayerQuantBinding,
    OpFamilyId,
    PortName,
    ResolvedCheckpointQuant,
    SymbolName,
)
from mindie_agent.sim.ir.leaf_specs import AttentionKernelSpec, MlaPrologParams
from mindie_agent.sim.ir.logical_graph import (
    LogicalModelGraph,
    LogicalOpNode,
    ParallelTopology,
    SpeculativeContract,
    TensorSpec,
)
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_PORT_CONTRACT,
    EMPTY_OP_QUANT_CONTRACT,
    FusedExpertTransportGeometry,
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    MoeTransportGeometry,
    NativeCallDeclaration,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    EMPTY_OP_EXECUTION_CONTRACT,
    NativeAttentionContract,
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
    OpMoeContract,
    OpPointwiseContract,
    OpRecurrentContract,
    OpTokenWorkContract,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.capacity import Memory
from mindie_agent.sim.prediction.capacity.cache import _COMPONENT_POOL_MAP, _CohortBytes
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.resolve.deployment import resolve_deployment
from mindie_agent.sim.schema.common import (
    ModelingError,
    _elem_bits_for_dtype,
    _normalize_dtype,
    dtype_bytes,
)
from mindie_agent.sim.schema.model_types import LayerSequence
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.runtime_contracts import Software
from mindie_agent.sim.schema.workload import RequestView
from mindie_agent.sim.spec import (
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    SimulationSpec,
    SpeculationSpec,
    WorkloadSpec,
)
from mindie_agent.sim.spec import ParallelSpec as SpecParallelSpec

_GLM = "glm-5.3-flash"
_A5 = "Ascend950DT_9582"
_CACHE = CacheDtypeBinding(DTypeCode.BF16, EMPTY_SLOT, EMPTY_SLOT, DTypeCode.FP32, DTypeCode.BF16, False, "ND", "none")
_CONTEXT_128K = 128 * 1024
_SHARED = {"shared_gate", "shared_up", "shared_down"}
_ROUTED = {"expert_gate", "expert_up", "expert_down"}
_PROLOG_WEIGHTS = {"q_proj", "q_a", "q_a_norm", "q_b", "kv_a", "kv_a_norm", "kv_b", "wkv"}


@pytest.mark.parametrize(("cp", "dcp"), [(2, Slot.of(2)), (Slot.of(2), 2), (EMPTY_SLOT, 2)])
def test_context_widths_survive_resident_weight_placement(cp: int | Slot[int], dcp: int | Slot[int]) -> None:
    parallel = ParallelSpec(
        tp=2, pcp=2, cp=cp, dcp=dcp, expert_tp=Slot.of(1), expert_dp=Slot.of(2),
        rank_table=Slot.of(((0,), (1,))),
    )
    replaced = replace(parallel, tp=1)
    assert replaced.cp == replaced.dcp == 2
    assert replaced.cp_plan == "pcp_dcp"
    assert replaced.expert_tp == parallel.expert_tp
    assert replaced.expert_dp == parallel.expert_dp
    assert replaced.rank_table == parallel.rank_table
    assert replace(ParallelSpec(), tp=2).cp == 1

    model = load_model(_GLM)
    baseline = stage_weight_decomposition(model, parallel)
    pcp_placed = stage_weight_decomposition(model, parallel, enable_pcp_o_proj_weight_sharding=True)
    assert 0 < pcp_placed[0]["total_bytes"] < baseline[0]["total_bytes"]
    dcp_par = ParallelSpec(tp=2, cp=cp, dcp=2)
    replicated = stage_weight_decomposition(model, dcp_par, dcp_q_replicate=True)
    assert replicated[0]["total_bytes"] > stage_weight_decomposition(model, dcp_par)[0]["total_bytes"]
    moe = load_model("deepseek-v3.2")
    shared = stage_weight_decomposition(moe, dcp_par, enable_shared_expert_dp=True)
    assert shared[0]["total_bytes"] > stage_weight_decomposition(moe, dcp_par)[0]["total_bytes"]


@pytest.mark.parametrize("bad", [True, False, 0, -1, None, 2.0, "2", Slot.of(True), Slot.of(0), Slot.of("2")])
def test_context_widths_reject_invalid_values(bad: object) -> None:
    width = cast("int | Slot[int]", bad)
    with pytest.raises(ModelingError, match="^cp_invalid:"):
        ParallelSpec(cp=width)
    with pytest.raises(ModelingError, match="^dcp_invalid:"):
        ParallelSpec(dcp=width)


def test_context_widths_preserve_plan_checks() -> None:
    with pytest.raises(ModelingError, match="cp_dcp_conflict"):
        ParallelSpec(cp=2, dcp=Slot.of(1))
    with pytest.raises(ModelingError, match="cp_requires_dcp_plan"):
        ParallelSpec(cp=2, cp_plan="none")
    with pytest.raises(ModelingError, match="enable_dsa_cp_conflicts_with_plan"):
        ParallelSpec(tp=2, cp=2, enable_dsa_cp=True)
    with pytest.raises(ModelingError, match="dsa_cp_query_token_sp_requires_tp"):
        replace(ParallelSpec(tp=2, enable_dsa_cp=True), tp=1)


def test_turboquant_has_nominal_storage_bits() -> None:
    dtype = "turboquant_4bit_nc"
    assert _normalize_dtype("TurboQuant-4bit-NC", "test_dtype_invalid") == dtype
    assert dtype_bytes(dtype) == 0.5
    assert _elem_bits_for_dtype(dtype) == 4


def _finalize_logical_roles(nodes: tuple[LogicalOpNode, ...] | list[LogicalOpNode]) -> tuple[LogicalOpNode, ...]:
    out: list[LogicalOpNode] = []
    for node in nodes:
        kind = node.semantic_kind
        if node.execution.moe.megamoe_geometry.present:
            kind = "megamoe"
        elif (
            node.execution.attention.attention_contract.present
            and node.execution.attention.attention_contract.value.geometry.prolog.present
        ):
            kind = "mla_prolog"
        views = node.ports.source_views or node.logical_attrs.source_views
        if not views and node.execution.lowering.native_call.present:
            views = node.execution.lowering.native_call.value.inputs
        attrs = replace(
            node.logical_attrs,
            source_views=views,
            linear_role=(
                node.execution.lowering.linear_role
                if node.execution.lowering.linear_role.present else node.logical_attrs.linear_role
            ),
        )
        out.append(replace(node, semantic_kind=kind, logical_attrs=attrs))
    return tuple(out)


@pytest.mark.parametrize("absorbed", [False, True])
def test_prolog_claims_only_declared_input_norm(absorbed: bool) -> None:
    norm = TensorGeometry(PortName("input_norm_weight"), shape=Slot.of((64,)))
    attention = AttentionKernelSpec(
        variant="mla_prolog", query_tokens=1,
        prolog=Slot.of(MlaPrologParams(64, 32, 32, 16, 16)),
    )
    pre_norm = _barrier_logical(
        op_id="draft0.s0.l0.norm1", deps=(), stage=0, layer=0, requests=("r",),
        phase="draft", shape=(1, 64),
        execution=OpExecutionContract(lowering=OpLoweringContract(implementation=Slot.of("test_input"))),
    )
    prolog = _barrier_logical(
        op_id="draft0.s0.l0.mla_prolog_v3", deps=() if absorbed else (pre_norm.op_id,),
        stage=0, layer=0, requests=("r",), phase="draft",
        shape=(1, 64),
        execution=OpExecutionContract(
            attention=OpAttentionContract(attention_contract=Slot.of(NativeAttentionContract(
                SymbolName("MlaPrologV3"), attention,
            ))),
            lowering=OpLoweringContract(
                implementation=Slot.of("draft_context_mla_prolog_v3"),
                native_call=Slot.of(NativeCallDeclaration(
                    inputs=(norm,) if absorbed else (),
                )),
            ),
        ),
    )
    source = (prolog,) if absorbed else (pre_norm, prolog)
    nodes = _finalize_logical_roles(source)
    assert set(parameter_consumer_roles(nodes[-1])) >= _PROLOG_WEIGHTS
    assert tuple(node.op_id for node in nodes if "input_norm" in parameter_consumer_roles(node)) == (
        prolog.op_id if absorbed else pre_norm.op_id,
    )


@pytest.mark.parametrize(("shared_inter", "absorbed"), [(0, False), (8, False), (8, True)])
def test_megamoe_claims_shared_parameters_only_for_absorbed_branch(shared_inter: int, absorbed: bool) -> None:
    shared_views = (
        (
            TensorGeometry(PortName("shared_gate"), shape=Slot.of((64, shared_inter))),
            TensorGeometry(PortName("shared_up"), shape=Slot.of((64, shared_inter))),
            TensorGeometry(PortName("shared_down"), shape=Slot.of((shared_inter, 64))),
        )
        if absorbed and shared_inter > 0
        else ()
    )
    geo = FusedExpertTransportGeometry(
        base=MoeTransportGeometry(logical_rows=Slot.of(1), width=Slot.of(64), effective_enable_fused_mc2=Slot.of(3)),
        intermediate=32, routed_rows=2.0,
    )
    fused = _barrier_logical(
        op_id="s0.l0.join" if absorbed else "s0.l0.unpack", deps=(), stage=0, layer=0,
        requests=(), phase="decode", shape=(1, 64),
        ports=OpPortContract(source_views=shared_views),
        execution=OpExecutionContract(moe=OpMoeContract(megamoe_geometry=Slot.of(geo))),
    )
    sources: list[LogicalOpNode] = [fused]
    shared_up, shared_down = "s0.l0.shared.gate_up", "s0.l0.shared.down"
    if not absorbed:
        quant = require_model_quant(load_model(_GLM))
        sources.extend((
            _gemm_logical(
                op_id=shared_up, deps=(), stage=0, layer=0, requests=(),
                m=1, n=16, k=64, quant=quant, category="shared_expert", phase="decode",
                execution=OpExecutionContract(lowering=OpLoweringContract(linear_role=Slot.of(OpFamilyId("moe.shared.gate_up")))),
            ),
            _gemm_logical(
                op_id=shared_down, deps=(shared_up,), stage=0, layer=0, requests=(),
                m=1, n=64, k=8, quant=quant, category="shared_expert", phase="decode",
                execution=OpExecutionContract(lowering=OpLoweringContract(linear_role=Slot.of(OpFamilyId("moe.shared.down")))),
            ),
        ))
    nodes = _finalize_logical_roles(sources)
    roles = {node.op_id: set(parameter_consumer_roles(node)) for node in nodes}
    assert roles[fused.op_id] >= _ROUTED
    assert roles[fused.op_id] & _SHARED == (_SHARED if absorbed else set())
    assert {
        term: tuple(op_id for op_id, declared in roles.items() if term in declared) for term in _SHARED
    } == {
        "shared_gate": (fused.op_id if absorbed else shared_up,),
        "shared_up": (fused.op_id if absorbed else shared_up,),
        "shared_down": (fused.op_id if absorbed else shared_down,),
    }


def test_standard_tp_compile_step_retains_logits_and_conserves_work() -> None:
    spec = SimulationSpec(
        model="qwen3-32b",
        hardware=HardwareTarget(sku="Ascend910_9362", num_devices=2),
        parallel=SpecParallelSpec(tp=2),
        opt=OptimizationSpec(quant="bf16", graph_capture="eager"),
        expert=ExpertOverrides(layers=1),
        admission_tier="structural_probe",
    )
    step = resolve_step(resolve_scenario(spec), DecodeRequest(bs=1, ctx=128))
    compiled = sim.compile_step(step)
    assert compiled.verified_program is not None
    assert compiled.physical_plan is not None
    rank0_nodes = compiled.verified_program.graph.nodes_by_rank[0][1]
    by_id = {node.op_id: node for node in rank0_nodes}
    assert "final_norm" in by_id
    head = by_id["lm_head"]
    gather = by_id["logits_gather"]
    assert gather.semantic_kind == "allgather" and gather.data_deps == (head.op_id,)
    assert gather.sharding.group_axis.value.value == "tp"
    assert not head.is_component_exit and gather.is_component_exit


def test_c8_mla_128k_mtp_component_conservation() -> None:
    spec = SimulationSpec(
        model=_GLM,
        hardware=HardwareTarget(sku=_A5, num_devices=4),
        parallel=SpecParallelSpec(tp=4, ep=4),
        opt=OptimizationSpec(quant="w8a8", kv_cache_dtype="int8"),
        speculation=SpeculationSpec(method="mtp", proposal_tokens=1),
        workload=WorkloadSpec(prompt_tokens=_CONTEXT_128K - 16, output_tokens=16, max_model_len=_CONTEXT_128K),
        expert=ExpertOverrides(layers=4),
        admission_tier="structural_probe",
    )
    case = resolve_deployment(resolve_scenario(spec)).as_case()
    auxiliary = case.model.auxiliary.value
    draft = auxiliary.mtp.value
    recurrent = next(layer for layer in case.model.layer_plans if layer.attention == "kda")
    draft = replace(draft, layers=2, layer_plans=LayerSequence.from_layers((
        *draft.layer_plans, replace(recurrent, index=1, scope="draft"),
    )))
    model = replace(case.model, auxiliary=Slot.of(replace(auxiliary, mtp=Slot.of(draft))))
    memory = Memory(replace(case, model=model))
    assert model.quant.value.kv_dtype == "int8"
    batch, query = 2, 2
    stages, receipt = memory._projected_die_cache_pools(_CONTEXT_128K, batch, query)
    assert receipt is not None and receipt.contract.subsumed_draft_kv
    subsumed, = stages
    block = receipt.contract.normalized_block_size
    plain_receipt = evaluate_hybrid_pool_receipt(
        model, case.runtime.parallel, _CONTEXT_128K, num_requests=batch,
        runtime=Slot.of(case.runtime), draft_kind=Slot.of("none"), query_tokens=Slot.of(query),
    )
    assert not plain_receipt.contract.subsumed_draft_kv
    alloc, = memory._cache_component_breakdown(
        _CONTEXT_128K, padded=True, skip_covered=True, query_tokens=query, block_size_override=block,
    )
    valid, = memory._cache_component_breakdown(
        _CONTEXT_128K, padded=False, skip_covered=True, query_tokens=query, block_size_override=block,
    )
    c8_static, = memory.c8_static_channel_scale_by_stage
    separate = memory._assemble_stage_die_cache_pool(
        stage=0, b_int=batch, alloc_stage=alloc, valid_stage=valid, group_part=None,
        group_payload_b=0, group_meta_b=0, cohort_alloc=_CohortBytes(), cohort_valid=_CohortBytes(),
        hybrid_b=plain_receipt, hybrid_1=None, rank_base_per_req_b=0, c8_static_b=c8_static,
        hbm_ratio=1.0, proj_staging_b=0, pool_map=_COMPONENT_POOL_MAP,
    ).to_wire()
    for stage, pool in ((subsumed, receipt), (separate, plain_receipt)):
        components = stage["components_batch"]
        assert stage["kv_alloc"] >= stage["kv_valid"] > 0
        assert components["mla_kv"] > 0 and components["draft_state"] > 0
        assert ("draft_kv" in components) is not pool.contract.subsumed_draft_kv
        assert ("draft_kv" in stage["components_per_req"]) is not pool.contract.subsumed_draft_kv
        expected_total = (
            pool.total_pool_bytes_by_stage[0] + pool.outside_replay_bytes_by_stage[0]
            + components["draft_state"] + components.get("draft_kv", 0) + c8_static
        )
        assert sum(components.values()) == expected_total
    assert subsumed["components_batch"]["draft_state"] == separate["components_batch"]["draft_state"]


@pytest.mark.tier0
def test_b4_catalog_pure_ssa_builders_and_lowering_parity() -> None:
    model = load_model("deepseek-v4.1")
    quant = model.quant.value
    gemm_node = _gemm_logical(
        op_id="l0.q_proj", deps=("l0.norm",), stage=0, layer=0, requests=("r0",),
        m=4, n=128, k=64, quant=quant, category="attention", phase="decode", family="qkv_projection",
    )
    assert isinstance(gemm_node, LogicalOpNode)
    assert gemm_node.logical_attrs.matrix_geometry.present
    assert (gemm_node.logical_attrs.matrix_geometry.value.m, gemm_node.logical_attrs.matrix_geometry.value.n, gemm_node.logical_attrs.matrix_geometry.value.k) == (4, 128, 64)
    tagged_node = _tag_parameter_node(gemm_node, category="attention")
    assert tagged_node.execution.lowering.linear_role.present
    assert tagged_node.execution.token_work.parameter_id.present
    assert operator_contract_wire(tagged_node).get("parameter_id") == {
        "value": tagged_node.execution.token_work.parameter_id.value.value,
    }

    vec_node = _with_host_staging_logical(
        _vector_logical(op_id="l0.host", deps=(), stage=0, layer=0, requests=("r0",), shape=(4, 16), dtype="bf16", family="engram_rh2d", phase="decode"),
        host_read_bytes=512.0, host_vector_ops=16.0, transfer_bytes=256.0,
    )
    assert isinstance(vec_node.execution.lowering.resource_work.value, HostStagingWork)
    assert vec_node.execution.lowering.resource_work.value.host_read_bytes == 512.0
    comm_node = _comm_logical(
        op_id="l0.ar", deps=("l0.q_proj",), stage=0, layer=0, requests=("r0",),
        family="allreduce", phase="decode", shape=(4, 128), dtype="bf16",
        sharding=OpShardingContract(steps=Slot.of(2)),
    )
    assert comm_node.sharding.comm_group_size == Slot.of(2)
    assert _barrier_logical(op_id="l0.b", deps=(), stage=0, layer=0, requests=("r0",), phase="decode", shape=(4, 16)).semantic_kind == "barrier"
    cache_node = _cache_store_logical(op_id="l0.kv", deps=(), stage=0, layer=0, requests=("r0",), phase="decode", rows=4, row_bytes=64.0, dtype="bf16", kind="gqa")
    assert cache_node.execution.attention.cache_visible == Slot.of(True)

    engram_plan = next(p for p in model.layer_plans if p.index == model.engram.value.tables[0].layer_id)
    parallel = ParallelSpec(tp=2, ep=2)
    runtime = Software(parallel=parallel)
    views = (RequestView("r0", 4, 128, False, "prefill"),)
    eng_nodes, eng_last = _lower_engram_logical(
        prefix=f"prefill.l{engram_plan.index}", plan=engram_plan, stage=0, deps="in", model=model,
        parallel=parallel, quant=quant, mode="prefill", padded_tokens=4, views=views, runtime=runtime,
    )
    assert eng_nodes and eng_last == eng_nodes[-1].op_id
    assert all(isinstance(n, LogicalOpNode) for n in eng_nodes)

    ple_model = load_model("qwen4-exp")
    ple_plan = next(p for p in ple_model.layer_plans if p.index == ple_model.engram.value.tables[0].layer_id)
    ple_nodes, ple_last = _lower_ple_logical(
        prefix=f"prefill.l{ple_plan.index}", plan=ple_plan, stage=0, deps="in", model=ple_model,
        parallel=parallel, quant=ple_model.quant.value, mode="prefill", padded_tokens=4, views=views, runtime=Slot.of(runtime),
    )
    assert ple_nodes and ple_last == ple_nodes[-1].op_id
    assert all(isinstance(n, LogicalOpNode) for n in ple_nodes)

    media_model = load_model("qwen3.5-397b-a17b")
    m_pos, m_patch, _, m_nodes, m_last, _ = _lower_media_logical(
        model=media_model, runtime=runtime, parallel=parallel, quant=media_model.quant.value,
        mode="prefill", views=views, media_tokens_override=Slot.of(16),
    )
    assert m_pos == 16 and m_patch == 64 and m_last == m_nodes[-1].op_id
    assert m_nodes and all(isinstance(n, LogicalOpNode) for n in m_nodes)


@pytest.mark.tier0
def test_b4_subgraph_obligations_pure_logical_ir_predicates() -> None:
    def _node(
        op_id: str, kind: str, shape: tuple[int, ...], dtype: DTypeCode = DTypeCode.BF16, *,
        ports: OpPortContract = EMPTY_OP_PORT_CONTRACT, quant: OpQuantContract = EMPTY_OP_QUANT_CONTRACT,
        execution: OpExecutionContract = EMPTY_OP_EXECUTION_CONTRACT,
    ) -> LogicalOpNode:
        family = op_enums.parse_kernel_family(kind)
        return LogicalOpNode(
            op_id=op_id, semantic_kind=family, layer_idx=0, role="decode",
            logical_inputs=(), logical_outputs=(TensorSpec("output", shape, dtype, 0),),
            data_deps=(), control_deps=(), quant_role=family, ports=ports, quant=quant, execution=execution,
        )

    arch35_geo = FusedExpertTransportGeometry(
        base=MoeTransportGeometry(logical_rows=Slot.of(4), width=Slot.of(64), effective_enable_fused_mc2=Slot.of(2)),
        intermediate=128, routed_rows=8.0,
    )
    arch22_geo = replace(arch35_geo, base=replace(arch35_geo.base, physical_rows=Slot.of(8)))
    n35 = _node("m35", "grouped_gemm", (4, 64), execution=OpExecutionContract(
        lowering=OpLoweringContract(aclnn_symbol=Slot.of(SymbolName("aclnnMegaMoe"))),
        moe=OpMoeContract(megamoe_geometry=Slot.of(arch35_geo)),
        pointwise=OpPointwiseContract(activation=Slot.of("gelu")),
    ))
    n22 = _node("m22", "grouped_gemm", (4, 64), execution=OpExecutionContract(
        lowering=OpLoweringContract(aclnn_symbol=Slot.of(SymbolName(DISPATCH_FFN_COMBINE))),
        moe=OpMoeContract(megamoe_geometry=Slot.of(arch22_geo)),
        pointwise=OpPointwiseContract(activation=Slot.of("gelu")),
    ))
    assert _node_matrix_flops(n35, "grouped_gemm") == arch35_geo.projection_flops(64, ungated=True, mode_one=False)
    assert _node_matrix_flops(n22, "grouped_gemm") == arch22_geo.projection_flops(64, ungated=True, mode_one=True)
    assert _node_matrix_flops(n35, "grouped_gemm") != _node_matrix_flops(n22, "grouped_gemm")

    split_n = _node("sqkv", "rmsnorm", (4, 64), ports=OpPortContract(tensor_outputs=(
        TensorGeometry(PortName("query"), Slot.of(DTypeCode.BF16), Slot.of((4, 2, 32))),
        TensorGeometry(PortName("key"), Slot.of(DTypeCode.BF16), Slot.of((4, 2, 32))),
    )), execution=OpExecutionContract(
        lowering=OpLoweringContract(native_kind=Slot.of(SymbolName("split_qkv_rmsnorm_mrope_kernel"))),
        attention=OpAttentionContract(head_dim=Slot.of(32), rotary_dim=Slot.of(32)),
    ))
    sqkv_work = _source_vector_arithmetic(split_n, "bf16")
    assert sqkv_work is not None and sqkv_work[0] > 0 and sqkv_work[1] > 0 and sqkv_work[2] > 0

    dg_n = _node("dg", "elementwise", (4, 8, 16), execution=OpExecutionContract(recurrent=OpRecurrentContract(dk=Slot.of(16))))
    dg_work = _source_vector_arithmetic(dg_n, "bf16")
    assert dg_work is not None and dg_work[0] > 0 and dg_work[2] > 0

    dq_n = _node("dq", "quantize", (4, 64), quant=OpQuantContract(activation_group_size=Slot.of(32), activation_scale_format=Slot.of(DTypeCode.FP8_E8M0)))
    c8_n = _node("c8", "quantize", (4, 64), quant=OpQuantContract(activation_group_size=Slot.of(32), group_size=Slot.of(32), scale_dtype=Slot.of(DTypeCode.FP16)))
    dq_work = _source_vector_arithmetic(dq_n, "bf16")
    assert dq_work is not None and dq_work[0] > 0 and dq_work[1] > 0
    assert _source_vector_arithmetic(c8_n, "bf16") is None

    pad_n = _node("pad", "pad", (4, 64), ports=OpPortContract(
        input_shape=Slot.of((3, 64)), materialization=Slot.of("right_padding_then_shard_view"),
        target_layout=Slot.of(TensorLayoutDeclaration(storage_shape=Slot.of((8, 64)))),
    ))
    pad_work = _source_vector_arithmetic(pad_n, "bf16")
    assert pad_work is not None and pad_work[0] > 0

    rt_n = _node("rt", "topk", (4, 8), dtype=DTypeCode.FP32, ports=OpPortContract(tensor_inputs=(
        TensorGeometry(PortName("x"), Slot.of(DTypeCode.FP32), Slot.of((4, 64))),
    )), execution=OpExecutionContract(moe=OpMoeContract(router_topk_mode=Slot.of("expert_topk"))))
    rt_work = _source_vector_arithmetic(rt_n, "fp32")
    assert rt_work is not None and rt_work[3] > 0

    emb_roles: tuple[tuple[op_enums.EmbeddingRole, bool], ...] = (("vocab", True), ("markov", True), ("position", False), ("draft_query", False))
    for role, expected in emb_roles:
        emb_n = _node(f"e_{role}", "embedding", (4, 64), execution=OpExecutionContract(token_work=OpTokenWorkContract(embedding_role=Slot.of(role))))
        assert (_source_vector_arithmetic(emb_n, "bf16") is not None) is expected

    sig_n = _node("sig", "elementwise", (4, 64), execution=OpExecutionContract(pointwise=OpPointwiseContract(clipped_swiglu_stage=Slot.of("gate_sigmoid"))))
    cg_n = _node("cg", "elementwise", (4, 64), execution=OpExecutionContract(pointwise=OpPointwiseContract(clipped_swiglu_stage=Slot.of("clamp_gate"))))
    assert _source_vector_arithmetic(sig_n, "bf16") == (256, 0, 256, 0)
    assert _source_vector_arithmetic(cg_n, "bf16") is None

    ckpt_quant = ResolvedCheckpointQuant(
        model_id="b4-catalog-unit", curated_checkpoint_id=EMPTY_SLOT,
        layer_bindings=(LayerQuantBinding(0, "bf16", "bf16", "bf16", "bf16", DTypeCode.BF16, "stack_default"),),
        cache_state_abi=_CACHE,
    )
    graph = LogicalModelGraph(
        model_id="b4-catalog-unit", checkpoint_quant=ckpt_quant,
        parallel=ParallelTopology(tp=1, dp=1, ep=1, pp=1, sp=False),
        phase="decode", role="colocated", batch_size=4, prompt_tokens=0, context_tokens=64,
        speculative=SpeculativeContract("none", 0, 0.0), nodes_by_rank=((0, (sig_n,)),),
    )
    ledger = freeze_pre_contraction_demand(graph, ((0, (sig_n,)),), die_by_replica_stage={(0, 0): 0})
    assert len(ledger.entries) == 1 and ledger.entries[0].required_aiv_ops == 512
    runs = source_output_address_runs(sig_n, "output", (4, 64), "bf16", 512)
    assert len(runs) == 1 and (runs[0].base_byte, runs[0].rows, runs[0].row_bytes) == (0, 1, 512)


@pytest.mark.tier0
def test_b4_catalog_ssa_ast_invariants() -> None:
    root = Path(__file__).resolve().parents[3] / "mindie_agent" / "sim" / "catalog"
    files = (
        "attention_common.py", "engram.py", "implementation_evidence.py", "media.py",
        "ops.py", "projection_roles.py", "qwen4_exp.py", "subgraph_obligations.py",
    )
    pure_core_funcs = {
        "ops.py": {"_with_host_staging_logical", "_gemm_logical", "_vector_logical", "_comm_logical", "_barrier_logical", "_cache_store_logical"},
        "projection_roles.py": {"_tagged_parameter_execution", "_tag_parameter_node"},
        "engram.py": {"_engram_batch_hash_logical", "_lower_engram_table_logical", "_lower_engram_logical"},
        "qwen4_exp.py": {"_build_ple_table_lookup_logical", "_lower_ple_logical"},
        "media.py": {"_vision_gemm_logical", "_vision_allreduce_logical", "_vision_add_logical", "_vision_norm_logical", "_vision_flash_attention_logical", "_lower_vision_layer_attention_logical", "_lower_vision_layer_logical", "_lower_media_logical"},
        "subgraph_obligations.py": {"_attention_work_node", "_node_matrix_flops", "_normalization_work_node", "_node_rotary_arithmetic", "_node_vector_arithmetic", "_work_entry_node", "_operand_entries", "_node_scale_entries", "_node_precision_transitions", "_node_boundary_entries"},
    }
    for fname in files:
        tree = ast.parse((root / fname).read_text(encoding="utf-8"))
        upward = [
            node.module for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module
            and node.module.startswith(("mindie_agent.sim.prediction", "mindie_agent.sim.hub"))
        ]
        assert upward == []
        targets = pure_core_funcs.get(fname, set())
        by_name = {fn.name: fn for fn in tree.body if isinstance(fn, ast.FunctionDef)}
        assert targets <= by_name.keys()
        violations = [
            (name, type(sub).__name__)
            for name in sorted(targets)
            for sub in ast.walk(by_name[name])
            if (isinstance(sub, ast.Attribute) and sub.attr == "recipe")
            or (isinstance(sub, ast.keyword) and sub.arg == "recipe")
        ]
        assert violations == []
    sub_tree = ast.parse((root / "subgraph_obligations.py").read_text(encoding="utf-8"))
    recipe_funcs = [
        fn.name for fn in sub_tree.body
        if isinstance(fn, ast.FunctionDef)
        and any(isinstance(sub, ast.Attribute) and sub.attr == "recipe" for sub in ast.walk(fn))
    ]
    assert set(recipe_funcs) <= {"_lift_opspec_to_logical"}
